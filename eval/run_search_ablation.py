"""Experiment 1: Controlled 4-way Korean retail search ablation on Seoul Firestore.

Compares `keyword_only`, `vector_only` (no pre-filter), `prefilter_vector` (4x 768d composite
indexes), and `hybrid_rrf` (Pre-filter 768d + Korean BM25-lite/synonym/exact-SKU RRF) across
24 golden Korean retail queries plus QueryEmbeddingCache cold vs warm latency.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shop_core.repository import FirestoreCommerceRepository, SQLiteCommerceRepository
from shop_core.search import embed_query_cached, get_embedding_cache
from shop_data.generate_catalog import generate_shop_dataset

RESULTS_DIR = Path(__file__).resolve().parent / "results"

SEARCH_BENCHMARK_QUERIES: list[dict[str, Any]] = [
    # 1. Bare SKU / model identifier queries (no Korean keywords — pure dense vectors drift!)
    {"id": "Q01", "bucket": "bare_sku", "query": "SKU-ELEC-005", "expected_skus": ["SKU-ELEC-005"]},
    {"id": "Q02", "bucket": "bare_sku", "query": "SKU-BTY-003", "expected_skus": ["SKU-BTY-003"]},
    {"id": "Q03", "bucket": "bare_sku", "query": "SKU-LIV-005", "expected_skus": ["SKU-LIV-005"]},
    {"id": "Q04", "bucket": "bare_sku", "query": "SKU-ELEC-001", "expected_skus": ["SKU-ELEC-001"]},
    # 2. Budget-capped gift & living queries (pre-filter + gift_wrapping enforcement critical)
    {"id": "Q05", "bucket": "budget_gift", "query": "집들이 선물 추천", "max_price_krw": 50000, "gift_wrapping_only": True, "expected_categories": ["living", "beauty"]},
    {"id": "Q06", "bucket": "budget_gift", "query": "3만원 이하 민감 피부 진정 크림", "category_l1": "beauty", "max_price_krw": 35000, "expected_skus": ["SKU-BTY-001"]},
    {"id": "Q07", "bucket": "budget_gift", "query": "4만원 이하 주방 수납 정리", "category_l1": "living", "max_price_krw": 40000, "expected_skus": ["SKU-LIV-004"]},
    {"id": "Q08", "bucket": "budget_gift", "query": "5만원 이하 향기 캔들 기프트", "category_l1": "living", "max_price_krw": 50000, "gift_wrapping_only": True, "expected_categories": ["living"]},
    # 3. O4O store stock constraints (distinct query text per store)
    {"id": "Q09", "bucket": "o4o_stock", "query": "성수점 우디 시트러스 핸드크림 픽업", "channel_id": "offline_seongsu", "in_stock_only": True, "forbidden_skus": ["SKU-BTY-003"]},
    {"id": "Q10", "bucket": "o4o_stock", "query": "강남점 우디 시트러스 핸드크림 픽업", "channel_id": "offline_gangnam", "in_stock_only": True, "expected_skus": ["SKU-BTY-003"]},
    {"id": "Q11", "bucket": "o4o_stock", "query": "시카 수분크림 당일 픽업", "channel_id": "offline_seongsu", "in_stock_only": True, "expected_skus": ["SKU-BTY-001"]},
    {"id": "Q12", "bucket": "o4o_stock", "query": "무선청소기 매장 픽업", "category_l1": "electronics", "channel_id": "offline_gangnam", "in_stock_only": True, "expected_categories": ["electronics"]},
    # 4. Korean semantic / symptom / use-case queries (where exact keyword alone misses)
    {"id": "Q13", "bucket": "korean_semantic", "query": "원룸 자취방 차량 내부용 가벼운 먼지 제거", "category_l1": "electronics", "expected_skus": ["SKU-ELEC-005", "SKU-ELEC-006"]},
    {"id": "Q14", "bucket": "korean_semantic", "query": "겨울철 속당김 붉은기 진정 저자극 보습", "category_l1": "beauty", "expected_skus": ["SKU-BTY-001"]},
    {"id": "Q15", "bucket": "korean_semantic", "query": "신혼집 거실 분위기 은은한 숲속 편백향", "category_l1": "living", "expected_skus": ["SKU-LIV-005"]},
    {"id": "Q16", "bucket": "korean_semantic", "query": "재택근무 손목 통증 줄이는 조용한 입력장치", "category_l1": "electronics", "expected_categories": ["electronics"]},
    # 5. Category + price composite index combinations
    {"id": "Q17", "bucket": "cat_price_combo", "query": "고속충전 스탠드 거치대", "category_l1": "electronics", "max_price_krw": 70000, "expected_categories": ["electronics"]},
    {"id": "Q18", "bucket": "cat_price_combo", "query": "두피 진정 약산성 세정", "category_l1": "beauty", "max_price_krw": 35000, "expected_categories": ["beauty"]},
    {"id": "Q19", "bucket": "cat_price_combo", "query": "모듈형 폴딩 수납함", "category_l1": "living", "max_price_krw": 45000, "expected_skus": ["SKU-LIV-004"]},
    {"id": "Q20", "bucket": "cat_price_combo", "query": "노이즈캔슬링 무선 이어폰", "category_l1": "electronics", "max_price_krw": 150000, "expected_categories": ["electronics"]},
    # 6. Synonym & colloquial Korean queries
    {"id": "Q21", "bucket": "korean_synonym", "query": "소형 미니 청소기 추천", "category_l1": "electronics", "expected_skus": ["SKU-ELEC-005"]},
    {"id": "Q22", "bucket": "korean_synonym", "query": "선물포장 가능한 5만원 이하 핸드크림", "max_price_krw": 50000, "gift_wrapping_only": True, "expected_skus": ["SKU-BTY-003"]},
    {"id": "Q23", "bucket": "korean_synonym", "query": "자외선 차단 데일리 선케어", "category_l1": "beauty", "max_price_krw": 40000, "expected_categories": ["beauty"]},
    {"id": "Q24", "bucket": "korean_synonym", "query": "침실 무드등 포터블 조명", "category_l1": "living", "max_price_krw": 70000, "expected_categories": ["living"]},
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def run_search_ablation(
    *,
    backend: str = "firestore",
    project_id: str = "",
    database: str = "gougle-shop",
) -> dict[str, Any]:
    if backend == "firestore":
        repo: Any = FirestoreCommerceRepository(project_id=project_id, database=database)
    else:
        repo = SQLiteCommerceRepository(":memory:")
        repo.seed(generate_shop_dataset())

    modes = ["keyword_only", "vector_only", "prefilter_vector", "hybrid_rrf"]
    summary_by_mode: dict[str, Any] = {}

    # Pre-warm catalog metadata cache once so timing reflects steady-state serving
    if hasattr(repo, "_get_cached_catalog_docs"):
        repo._get_cached_catalog_docs()

    # Warm up genai.Client singleton once on a throwaway query, then measure steady-state cold vs warm cache
    cache = get_embedding_cache()
    cache.clear()
    cold_embed_ms: list[float] = []
    warm_embed_ms: list[float] = []
    if backend == "firestore":
        embed_query_cached("워밍업 초기화 질의", project_id=project_id)
        cache.clear()
        for case in SEARCH_BENCHMARK_QUERIES:
            t0 = time.perf_counter()
            embed_query_cached(case["query"], project_id=project_id)
            cold_embed_ms.append((time.perf_counter() - t0) * 1000.0)
        for case in SEARCH_BENCHMARK_QUERIES[:8]:
            t0 = time.perf_counter()
            embed_query_cached(case["query"], project_id=project_id)
            warm_embed_ms.append((time.perf_counter() - t0) * 1000.0)

    for mode in modes:
        latencies: list[float] = []
        exact_sku_hits = 0
        exact_sku_total = 0
        bare_sku_hits = 0
        bare_sku_total = 0
        recall_hits = 0
        hit_at_1 = 0
        mrr_sum = 0.0
        total_returned = 0
        budget_violations = 0
        stock_violations = 0
        category_violations = 0
        gift_wrap_violations = 0
        zero_result_queries = 0
        per_query: list[dict[str, Any]] = []

        for case in SEARCH_BENCHMARK_QUERIES:
            t0 = time.perf_counter()
            hits = repo.search_products(
                case["query"],
                category_l1=case.get("category_l1"),
                max_price_krw=case.get("max_price_krw"),
                channel_id=case.get("channel_id", "own_app"),
                in_stock_only=bool(case.get("in_stock_only", True)),
                gift_wrapping_only=bool(case.get("gift_wrapping_only", False)),
                search_mode=mode,
                limit=4,
            )
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            latencies.append(dt_ms)

            returned_skus = [h["sku_id"] for h in hits]
            if not hits:
                zero_result_queries += 1
            total_returned += len(hits)

            max_p = case.get("max_price_krw")
            req_cat = case.get("category_l1")
            req_gift = bool(case.get("gift_wrapping_only", False))
            for h in hits:
                if max_p is not None and int(h["list_price_krw"]) > int(max_p):
                    budget_violations += 1
                if req_cat and h["category_l1"] != req_cat:
                    category_violations += 1
                if case.get("in_stock_only", True) and not h.get("available_variants"):
                    stock_violations += 1
                if req_gift and not h.get("gift_wrapping_available"):
                    gift_wrap_violations += 1

            expected_skus = case.get("expected_skus") or []
            forbidden_skus = set(case.get("forbidden_skus") or [])
            expected_cats = set(case.get("expected_categories") or [])

            matched_rank: int | None = None
            if expected_skus:
                exact_sku_total += 1
                is_bare_bucket = case.get("bucket") == "bare_sku"
                if is_bare_bucket:
                    bare_sku_total += 1
                for idx, sku in enumerate(returned_skus, start=1):
                    if sku in expected_skus:
                        matched_rank = idx
                        break
                if matched_rank is not None:
                    exact_sku_hits += 1
                    if is_bare_bucket:
                        bare_sku_hits += 1
            elif forbidden_skus:
                if hits and not (set(returned_skus) & forbidden_skus):
                    matched_rank = 1
            elif expected_cats:
                for idx, h in enumerate(hits, start=1):
                    if h["category_l1"] in expected_cats and (
                        max_p is None or int(h["list_price_krw"]) <= int(max_p)
                    ):
                        matched_rank = idx
                        break

            if matched_rank is not None:
                recall_hits += 1
                mrr_sum += 1.0 / matched_rank
                if matched_rank == 1:
                    hit_at_1 += 1

            per_query.append(
                {
                    "id": case["id"],
                    "bucket": case["bucket"],
                    "latency_ms": dt_ms,
                    "returned_skus": returned_skus,
                    "matched_rank": matched_rank,
                }
            )

        n = len(SEARCH_BENCHMARK_QUERIES)
        denom = max(1, total_returned)
        summary_by_mode[mode] = {
            "queries": n,
            "recall_at_4_pct": round((recall_hits / n) * 100.0, 1),
            "hit_at_1_pct": round((hit_at_1 / n) * 100.0, 1),
            "bare_sku_recall_pct": round((bare_sku_hits / max(1, bare_sku_total)) * 100.0, 1),
            "exact_sku_recall_pct": round((exact_sku_hits / max(1, exact_sku_total)) * 100.0, 1),
            "mrr": round(mrr_sum / n, 3),
            "zero_result_queries": zero_result_queries,
            "budget_violation_rate_pct": round((budget_violations / denom) * 100.0, 1),
            "category_violation_rate_pct": round((category_violations / denom) * 100.0, 1),
            "stock_violation_rate_pct": round((stock_violations / denom) * 100.0, 1),
            "gift_wrap_violation_rate_pct": round((gift_wrap_violations / denom) * 100.0, 1),
            "p50_ms": _percentile(latencies, 50),
            "p95_ms": _percentile(latencies, 95),
            "mean_ms": round(statistics.mean(latencies), 1),
            "per_query": per_query,
        }

    if hasattr(repo, "close"):
        repo.close()

    return {
        "experiment": "exp1_korean_hybrid_rrf_search_ablation",
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "backend": backend,
        "database": database if backend == "firestore" else "sqlite_memory",
        "embedding_model": "gemini-embedding-001 (768d, asia-northeast3)",
        "query_count": len(SEARCH_BENCHMARK_QUERIES),
        "embedding_cache_benchmark": {
            "cold_mean_ms": round(statistics.mean(cold_embed_ms), 1) if cold_embed_ms else 0.0,
            "warm_mean_ms": round(statistics.mean(warm_embed_ms), 3) if warm_embed_ms else 0.0,
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
        },
        "modes": summary_by_mode,
    }


def render_md(data: dict[str, Any]) -> str:
    lines = [
        "# Experiment 1: Korean Retail Hybrid RRF Search Ablation",
        "",
        f"- Timestamp (UTC): `{data['timestamp_utc']}` | Backend: `{data['backend']}` | Queries: `{data['query_count']}`",
        f"- Embedding Cache: cold mean `{data['embedding_cache_benchmark']['cold_mean_ms']} ms` -> warm mean `{data['embedding_cache_benchmark']['warm_mean_ms']} ms` (mode p50/p95 below measured with warm embedding cache)",
        "",
        "| Search Mode | Recall@4 | Hit@1 | Bare SKU (4) | Target SKU (14) | MRR | Budget Viol. | Stock Viol. | p50 Warm (ms) | p95 Warm (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode, m in data["modes"].items():
        lines.append(
            f"| `{mode}` | {m['recall_at_4_pct']}% | {m['hit_at_1_pct']}% | {m.get('bare_sku_recall_pct', 0.0)}% | "
            f"{m['exact_sku_recall_pct']}% | {m['mrr']:.3f} | "
            f"{m['budget_violation_rate_pct']}% | {m['stock_violation_rate_pct']}% | "
            f"{m['p50_ms']} | {m['p95_ms']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 1 Korean retail search ablation.")
    parser.add_argument("--backend", choices=["sqlite", "firestore"], default="firestore")
    parser.add_argument("--project-id", default=os.environ.get("GOOGLE_CLOUD_PROJECT", ""))
    parser.add_argument("--database", default=os.environ.get("FIRESTORE_DATABASE", "gougle-shop"))
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--no-write", action="store_true", help="Print metrics without overwriting eval/results/.")
    args = parser.parse_args()

    res = run_search_ablation(
        backend=args.backend,
        project_id=args.project_id.strip(),
        database=args.database.strip() or "gougle-shop",
    )
    if not args.no_write:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "exp1_search_ablation.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (args.out_dir / "exp1_search_ablation.md").write_text(render_md(res), encoding="utf-8")
    compact = {
        mode: {k: v for k, v in m.items() if k != "per_query"}
        for mode, m in res["modes"].items()
    }
    print(json.dumps({"cache": res["embedding_cache_benchmark"], "modes": compact}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
