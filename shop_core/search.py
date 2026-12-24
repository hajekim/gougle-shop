"""Korean retail Hybrid RRF search engine and thread-safe TTL query embedding cache."""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any

from shop_data.generate_catalog import deterministic_embed_768

SKU_PATTERN = re.compile(r"\bSKU-[A-Z]+-\d{3}\b", re.IGNORECASE)
KOREAN_JOSA_SUFFIXES = (
    "에서", "으로", "까지", "부터", "이나", "보다", "처럼", "이랑", "하고",
    "은", "는", "이", "가", "을", "를", "의", "에", "도", "만", "로", "와", "과",
)

KOREAN_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("집들이", "선물", "선물세트", "기프트", "캔들", "디퓨저", "핸드크림"),
    ("핸디", "소형", "미니", "mini", "차량용", "초경량"),
    ("무선청소기", "청소기", "스틱청소기", "흡입력"),
    ("수분크림", "시카", "보습", "진정", "장벽"),
    ("핸드크림", "우디", "시트러스", "보습"),
    ("선크림", "자외선", "톤업", "spf"),
    ("리빙", "수납", "정리", "선반", "트롤리", "러그"),
    ("충전기", "맥세이프", "고속충전", "보조배터리", "허브", "독"),
    ("당일", "오늘", "픽업", "즉시"),
    ("민감", "저자극", "약산성", "무향"),
)

_SYNONYM_MAP: dict[str, set[str]] = {}
for _group in KOREAN_SYNONYM_GROUPS:
    for _term in _group:
        _SYNONYM_MAP.setdefault(_term, set()).update(_group)

VALID_SEARCH_MODES = frozenset({"keyword_only", "vector_only", "prefilter_vector", "hybrid_rrf"})


def normalize_korean_tokens(query: str) -> tuple[list[str], list[str], set[str]]:
    """Return (exact_sku_ids, core_tokens, expanded_synonym_tokens) for Korean retail queries."""
    sku_ids = [m.group(0).upper() for m in SKU_PATTERN.finditer(query)]
    cleaned = re.sub(r"[^\w가-힣-]+", " ", query.lower())
    raw_tokens = [t for t in cleaned.split() if len(t) >= 2]

    core_tokens: list[str] = []
    for tok in raw_tokens:
        core_tokens.append(tok)
        stripped = tok
        for suffix in KOREAN_JOSA_SUFFIXES:
            if len(stripped) > len(suffix) + 1 and stripped.endswith(suffix):
                stripped = stripped[: -len(suffix)]
                break
        if stripped != tok and len(stripped) >= 2:
            core_tokens.append(stripped)
        if len(stripped) >= 4:
            for anchor in _SYNONYM_MAP:
                if anchor in stripped and anchor != stripped:
                    core_tokens.append(anchor)

    dedup_core = list(dict.fromkeys(core_tokens))
    expanded: set[str] = set()
    for tok in dedup_core:
        for syn in _SYNONYM_MAP.get(tok, ()):
            if syn not in dedup_core:
                expanded.add(syn)
    return sku_ids, dedup_core, expanded


def score_lexical_product(
    query: str,
    product: dict[str, Any],
    *,
    doc_freq: dict[str, int] | None = None,
    corpus_size: int = 60,
) -> float:
    """Compute Korean retail BM25-lite + exact SKU/title/tag score."""
    sku_ids, core_tokens, expanded_tokens = normalize_korean_tokens(query)
    if not sku_ids and not core_tokens:
        return 0.0

    sku = str(product.get("sku_id", "")).upper()
    name = str(product.get("product_name", "")).lower()
    tags_text = " ".join(str(t).lower() for t in (product.get("tags") or []))
    desc = f"{product.get('description', '')} {product.get('specs_summary', '')}".lower()
    cat = f"{product.get('category_l1', '')} {product.get('category_l2', '')}".lower()

    score = 0.0
    if sku and sku in sku_ids:
        score += 100.0

    for tok in core_tokens:
        idf = 1.0
        if doc_freq is not None:
            df = doc_freq.get(tok, 0)
            idf = math.log(1.0 + (corpus_size - df + 0.5) / (df + 0.5))
        if tok in name:
            score += 4.5 * idf
        if tok in tags_text:
            score += 3.2 * idf
        if tok in cat:
            score += 2.0 * idf
        if tok in desc:
            score += 1.4 * idf

    for syn in expanded_tokens:
        if syn in name:
            score += 1.4
        elif syn in tags_text:
            score += 1.1
        elif syn in desc:
            score += 0.5

    if ("선물" in query or "집들이" in query) and product.get("gift_wrapping_available"):
        score += 1.2
    return round(score, 6)


def rank_lexical_products(query: str, products: list[dict[str, Any]]) -> list[tuple[str, float]]:
    """Rank candidate products lexically and return [(sku_id, score)] sorted descending."""
    _, core_tokens, _ = normalize_korean_tokens(query)
    corpus_size = max(1, len(products))
    doc_freq: dict[str, int] = {}
    for tok in core_tokens:
        doc_freq[tok] = sum(
            1
            for p in products
            if tok
            in (
                f"{p.get('product_name', '')} {' '.join(p.get('tags') or [])} "
                f"{p.get('description', '')} {p.get('specs_summary', '')}"
            ).lower()
        )
    scored: list[tuple[str, float]] = []
    for p in products:
        s = score_lexical_product(query, p, doc_freq=doc_freq, corpus_size=corpus_size)
        if s > 0.0:
            scored.append((str(p["sku_id"]), s))
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored


def rrf_fuse(
    *,
    lexical_ranking: list[str],
    vector_ranking: list[str],
    exact_sku_ids: list[str] | None = None,
    k: int = 60,
    lexical_weight: float = 0.45,
    vector_weight: float = 1.5,
) -> list[tuple[str, float]]:
    """Fuse lexical and dense vector rankings via Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    for rank, sku_id in enumerate(lexical_ranking, start=1):
        scores[sku_id] = scores.get(sku_id, 0.0) + lexical_weight / (k + rank)
    for rank, sku_id in enumerate(vector_ranking, start=1):
        scores[sku_id] = scores.get(sku_id, 0.0) + vector_weight / (k + rank)
    for sku_id in exact_sku_ids or []:
        scores[sku_id] = scores.get(sku_id, 0.0) + 1.0
    fused = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return [(sku, round(sc, 6)) for sku, sc in fused]


class QueryEmbeddingCache:
    """Thread-safe bounded TTL cache for query embeddings to cut repeated Vertex AI latency."""

    def __init__(self, max_size: int = 512, ttl_seconds: float = 900.0) -> None:
        self.max_size = max(16, int(max_size))
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, list[float]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> list[float] | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, vec = entry
            if now >= expires_at:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return vec

    def set(self, key: str, vector: list[float]) -> None:
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._store[key] = (expires_at, vector)
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self.hits = 0
            self.misses = 0


_EMBED_CACHE = QueryEmbeddingCache()
_GENAI_CLIENTS_LOCK = threading.Lock()
_GENAI_CLIENTS: dict[tuple[str, str], Any] = {}


def _get_genai_client(project_id: str, location: str) -> Any:
    key = (project_id, location)
    with _GENAI_CLIENTS_LOCK:
        client = _GENAI_CLIENTS.get(key)
        if client is None:
            from google import genai

            client = genai.Client(vertexai=True, project=project_id, location=location)
            _GENAI_CLIENTS[key] = client
        return client


def get_embedding_cache() -> QueryEmbeddingCache:
    return _EMBED_CACHE


def embed_query_cached(
    query: str,
    *,
    project_id: str,
    location: str | None = None,
    allow_deterministic_fallback: bool = True,
) -> list[float]:
    """Compute a 768d gemini-embedding-001 vector with cached genai.Client and TTL LRU cache."""
    embed_location = (location or os.environ.get("EMBEDDING_LOCATION", "").strip() or "asia-northeast3")
    normalized = " ".join(query.strip().lower().split())
    cache_key = f"{project_id}:{embed_location}:{normalized}"
    cached = _EMBED_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        from google.genai import types

        client = _get_genai_client(project_id, embed_location)
        resp = client.models.embed_content(
            model="gemini-embedding-001",
            contents=query,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        if resp.embeddings:
            vec = list(resp.embeddings[0].values)
            _EMBED_CACHE.set(cache_key, vec)
            return vec
    except Exception as exc:
        if not allow_deterministic_fallback:
            raise
        logging.getLogger(__name__).warning("Live embedding fallback to deterministic_embed_768: %s", exc)

    return deterministic_embed_768(query)
