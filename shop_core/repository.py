"""Dual CommerceRepository: zero-billing SQLite (local/CI) + Cloud Firestore (live 768d vector & ACID)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from shop_core.pricing import CartQuote, quote_cart
from shop_core.search import (
    VALID_SEARCH_MODES,
    embed_query_cached,
    normalize_korean_tokens,
    rank_lexical_products,
    rrf_fuse,
)
from shop_data.generate_catalog import ShopSeedDataset, deterministic_embed_768


def _utc_now_dt() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _utc_now() -> str:
    return _utc_now_dt().isoformat().replace("+00:00", "Z")


def _utc_after(seconds: int) -> str:
    return (_utc_now_dt() + timedelta(seconds=max(1, int(seconds)))).isoformat().replace("+00:00", "Z")


class CheckoutError(ValueError):
    """Raised on cart_hash mismatch, insufficient stock, or invalid coupon/state."""


class CommerceRepository(Protocol):
    """Shared B2C persistence & hybrid search interface (SQLite local <-> Firestore live)."""

    def search_products(
        self,
        query: str,
        *,
        category_l1: str | None = None,
        max_price_krw: int | None = None,
        channel_id: str | None = None,
        in_stock_only: bool = True,
        gift_wrapping_only: bool = False,
        search_mode: str = "hybrid_rrf",
        limit: int = 5,
    ) -> list[dict[str, Any]]: ...

    def list_products_by_price_band(
        self,
        *,
        min_price_krw: int,
        max_price_krw: int,
        exclude_sku_ids: set[str] | None = None,
        channel_id: str = "own_app",
        limit: int = 4,
    ) -> list[dict[str, Any]]: ...

    def get_product_detail(self, sku_id: str) -> dict[str, Any] | None: ...

    def get_product_reviews(self, sku_id: str, *, verified_only: bool = False) -> list[dict[str, Any]]: ...

    def get_customer(self, customer_id: str) -> dict[str, Any] | None: ...

    def list_available_coupons(self, customer_id: str) -> list[dict[str, Any]]: ...

    def get_coupon(self, coupon_code: str) -> dict[str, Any] | None: ...

    def get_cart_items(self, actor_id: str) -> list[dict[str, Any]]: ...

    def upsert_cart_item(self, actor_id: str, variant_id: str, quantity: int) -> list[dict[str, Any]]: ...

    def merge_guest_cart(self, guest_id: str, customer_id: str) -> list[dict[str, Any]]: ...

    def quote_actor_cart(
        self,
        actor_id: str,
        *,
        membership_tier: str,
        channel_id: str = "own_app",
        postal_code: str = "06134",
        coupon_code: str | None = None,
    ) -> tuple[list[dict[str, Any]], CartQuote]: ...

    def checkout_cart(
        self,
        *,
        customer_id: str,
        membership_tier: str,
        expected_cart_hash: str,
        idempotency_key: str,
        channel_id: str = "own_app",
        postal_code: str = "06134",
        coupon_code: str | None = None,
        auto_capture: bool = True,
        reservation_ttl_seconds: int = 900,
    ) -> dict[str, Any]: ...

    def apply_pg_webhook_event(
        self,
        *,
        event_id: str,
        order_id: str,
        event_type: str,
        pg_tx_id: str,
        amount_krw: int,
    ) -> dict[str, Any]: ...

    def expire_stale_reservations(self, *, now_utc: str | None = None) -> list[str]: ...

    def list_customer_orders(self, customer_id: str) -> list[dict[str, Any]]: ...

    def get_customer_order(self, customer_id: str, order_id: str) -> dict[str, Any] | None: ...

    def submit_return_request(
        self,
        *,
        customer_id: str,
        order_id: str,
        order_item_id: str,
        reason: str,
        is_recalled: bool,
        return_quote: dict[str, Any],
        resolution: str = "refund",
        restore_coupon_code: str | None = None,
    ) -> dict[str, Any]: ...

    def list_customer_return_requests(self, customer_id: str) -> list[dict[str, Any]]: ...


class SQLiteCommerceRepository:
    """Zero-billing thread-safe SQLite implementation with BEGIN IMMEDIATE ACID transactions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS products (
                    sku_id TEXT PRIMARY KEY,
                    product_name TEXT NOT NULL,
                    category_l1 TEXT NOT NULL,
                    category_l2 TEXT NOT NULL,
                    list_price_krw INTEGER NOT NULL,
                    price_version INTEGER NOT NULL,
                    tags_json TEXT NOT NULL,
                    description TEXT NOT NULL,
                    specs_summary TEXT NOT NULL,
                    shipping_badge TEXT NOT NULL,
                    gift_wrapping_available INTEGER NOT NULL,
                    monthly_sales_count INTEGER NOT NULL,
                    rating_avg REAL NOT NULL,
                    review_count INTEGER NOT NULL,
                    is_recalled INTEGER NOT NULL,
                    recall_notice_ref TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS variants (
                    variant_id TEXT PRIMARY KEY,
                    sku_id TEXT NOT NULL,
                    option_code TEXT NOT NULL,
                    option_name TEXT NOT NULL,
                    price_krw INTEGER NOT NULL,
                    price_version INTEGER NOT NULL,
                    stock_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reviews (
                    review_id TEXT PRIMARY KEY,
                    sku_id TEXT NOT NULL,
                    option_name TEXT NOT NULL,
                    author_alias TEXT NOT NULL,
                    verified_purchase INTEGER NOT NULL,
                    rating INTEGER NOT NULL,
                    helpful_count INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS customers (
                    customer_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    membership_tier TEXT NOT NULL,
                    default_postal_code TEXT NOT NULL,
                    default_region TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS coupons (
                    coupon_code TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS coupon_redemptions (
                    redemption_key TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    coupon_code TEXT NOT NULL,
                    order_id TEXT NOT NULL,
                    redeemed_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS carts (
                    actor_id TEXT NOT NULL,
                    variant_id TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    PRIMARY KEY (actor_id, variant_id)
                );
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (customer_id, idempotency_key)
                );
                CREATE TABLE IF NOT EXISTS return_requests (
                    return_id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    order_id TEXT NOT NULL,
                    order_item_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (customer_id, order_id, order_item_id)
                );
                CREATE TABLE IF NOT EXISTS pg_webhook_events (
                    event_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    processed_at TEXT NOT NULL
                );
                """
            )

    def seed(self, dataset: ShopSeedDataset) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for p in dataset.products:
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO products VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            p["sku_id"],
                            p["product_name"],
                            p["category_l1"],
                            p["category_l2"],
                            p["list_price_krw"],
                            p["price_version"],
                            json.dumps(p["tags"], ensure_ascii=False),
                            p["description"],
                            p.get("specs_summary", ""),
                            p.get("shipping_badge", ""),
                            1 if p.get("gift_wrapping_available") else 0,
                            int(p.get("monthly_sales_count", 0)),
                            p["rating_avg"],
                            p["review_count"],
                            1 if p["is_recalled"] else 0,
                            p["recall_notice_ref"],
                            json.dumps(p["embedding_768"]),
                        ),
                    )
                for v in dataset.variants:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO variants VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            v["variant_id"],
                            v["sku_id"],
                            v["option_code"],
                            v["option_name"],
                            v["price_krw"],
                            v["price_version"],
                            json.dumps(v["stock_by_channel"]),
                        ),
                    )
                for r in dataset.reviews:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            r["review_id"],
                            r["sku_id"],
                            r.get("option_name", "기본 옵션"),
                            r["author_alias"],
                            1 if r["verified_purchase"] else 0,
                            r["rating"],
                            int(r.get("helpful_count", 0)),
                            r["content"],
                            r["created_at"],
                        ),
                    )
                for c in dataset.customers:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO customers VALUES (?, ?, ?, ?, ?)",
                        (
                            c["customer_id"],
                            c["display_name"],
                            c["membership_tier"],
                            c["default_postal_code"],
                            c["default_region"],
                        ),
                    )
                for cp in dataset.coupons:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO coupons VALUES (?, ?)",
                        (cp["coupon_code"], json.dumps(cp, ensure_ascii=False)),
                    )
                for o in dataset.orders:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            o["order_id"],
                            o["customer_id"],
                            f"seed-{o['order_id']}",
                            o["status"],
                            json.dumps(o, ensure_ascii=False),
                            o["created_at"],
                        ),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _variants_for_sku(self, sku_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM variants WHERE sku_id = ? ORDER BY price_krw ASC, variant_id ASC",
            (sku_id,),
        ).fetchall()
        return [
            {
                "variant_id": r["variant_id"],
                "sku_id": r["sku_id"],
                "option_code": r["option_code"],
                "option_name": r["option_name"],
                "price_krw": r["price_krw"],
                "price_version": r["price_version"],
                "stock_by_channel": json.loads(r["stock_json"]),
            }
            for r in rows
        ]

    def search_products(
        self,
        query: str,
        *,
        category_l1: str | None = None,
        max_price_krw: int | None = None,
        channel_id: str | None = None,
        in_stock_only: bool = True,
        gift_wrapping_only: bool = False,
        search_mode: str = "hybrid_rrf",
        limit: int = 5,
        query_vector: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        if search_mode not in VALID_SEARCH_MODES:
            raise ValueError(f"Unsupported search_mode: {search_mode}")
        q_vec = np.asarray(query_vector or deterministic_embed_768(query), dtype=np.float32)
        exact_skus, _, _ = normalize_korean_tokens(query)
        apply_prefilter = search_mode != "vector_only"
        with self._lock:
            clauses = ["1=1"]
            params: list[Any] = []
            if apply_prefilter and category_l1:
                clauses.append("category_l1 = ?")
                params.append(category_l1.lower())
            if apply_prefilter and max_price_krw is not None:
                clauses.append("list_price_krw <= ?")
                params.append(int(max_price_krw))
            if apply_prefilter and gift_wrapping_only:
                clauses.append("gift_wrapping_available = 1")
            rows = self._conn.execute(
                f"SELECT * FROM products WHERE {' AND '.join(clauses)}", params
            ).fetchall()

            target_ch = channel_id or "own_app"
            candidates: dict[str, dict[str, Any]] = {}
            vector_scored: list[tuple[str, float]] = []
            for r in rows:
                v_list = self._variants_for_sku(r["sku_id"])
                avail_variants = [
                    v for v in v_list if int(v["stock_by_channel"].get(target_ch, 0)) > 0
                ]
                if apply_prefilter and in_stock_only and not avail_variants:
                    continue
                tags = json.loads(r["tags_json"])
                sku = str(r["sku_id"])
                candidates[sku] = {
                    "sku_id": sku,
                    "product_name": r["product_name"],
                    "category_l1": r["category_l1"],
                    "category_l2": r["category_l2"],
                    "list_price_krw": r["list_price_krw"],
                    "tags": tags,
                    "description": r["description"],
                    "specs_summary": r["specs_summary"],
                    "shipping_badge": r["shipping_badge"],
                    "gift_wrapping_available": bool(r["gift_wrapping_available"]),
                    "monthly_sales_count": r["monthly_sales_count"],
                    "rating_avg": r["rating_avg"],
                    "is_recalled": bool(r["is_recalled"]),
                    "available_variants": avail_variants,
                    "all_variants": v_list,
                }
                p_vec = np.asarray(json.loads(r["embedding_json"]), dtype=np.float32)
                vector_scored.append((sku, float(np.dot(q_vec, p_vec))))

        vector_scored.sort(key=lambda pair: (-pair[1], candidates[pair[0]]["list_price_krw"]))
        vector_ranking = [sku for sku, _ in vector_scored]

        if not query.strip() or query.strip() == "구오글":
            ordered = sorted(
                candidates.values(),
                key=lambda x: (-int(x["monthly_sales_count"]), int(x["list_price_krw"])),
            )
            return ordered[:limit]

        if search_mode in {"vector_only", "prefilter_vector"}:
            ranked_pairs = vector_scored
        elif search_mode == "keyword_only":
            ranked_pairs = rank_lexical_products(query, list(candidates.values()))
        else:
            lex_pairs = rank_lexical_products(query, list(candidates.values()))
            ranked_pairs = rrf_fuse(
                lexical_ranking=[sku for sku, _ in lex_pairs],
                vector_ranking=vector_ranking[: max(limit * 4, 20)],
                exact_sku_ids=[sku for sku in exact_skus if sku in candidates],
            )

        out: list[dict[str, Any]] = []
        for sku, score in ranked_pairs:
            if sku not in candidates:
                continue
            item = dict(candidates[sku])
            item["relevance_score"] = round(float(score), 6)
            item["search_mode"] = search_mode
            out.append(item)
            if len(out) >= limit:
                break
        return out

    def list_products_by_price_band(
        self,
        *,
        min_price_krw: int,
        max_price_krw: int,
        exclude_sku_ids: set[str] | None = None,
        channel_id: str = "own_app",
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        excluded = {s.upper() for s in (exclude_sku_ids or set())}
        with self._lock:
            rows = self._conn.execute("SELECT * FROM products WHERE is_recalled = 0").fetchall()
            matched: list[tuple[int, float, dict[str, Any]]] = []
            for r in rows:
                sku = str(r["sku_id"])
                if sku.upper() in excluded:
                    continue
                v_list = self._variants_for_sku(sku)
                avail_v = [
                    v
                    for v in v_list
                    if int(v["stock_by_channel"].get(channel_id, 0)) > 0
                    and min_price_krw <= int(v["price_krw"]) <= max_price_krw
                ]
                if not avail_v:
                    continue
                cheapest = avail_v[0]
                matched.append(
                    (
                        int(cheapest["price_krw"]),
                        -float(r["rating_avg"]),
                        {
                            "sku_id": sku,
                            "product_name": r["product_name"],
                            "category_l1": r["category_l1"],
                            "rating_avg": r["rating_avg"],
                            "gift_wrapping_available": bool(r["gift_wrapping_available"]),
                            "default_variant_id": cheapest["variant_id"],
                            "default_option_name": cheapest["option_name"],
                            "price_krw": int(cheapest["price_krw"]),
                            "channel_stock": int(cheapest["stock_by_channel"].get(channel_id, 0)),
                        },
                    )
                )
        matched.sort(key=lambda t: (t[0], t[1]))
        return [item for _, _, item in matched[:limit]]

    def get_product_detail(self, sku_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM products WHERE sku_id = ?", (sku_id,)).fetchone()
            if r is None:
                return None
            return {
                "sku_id": r["sku_id"],
                "product_name": r["product_name"],
                "category_l1": r["category_l1"],
                "category_l2": r["category_l2"],
                "list_price_krw": r["list_price_krw"],
                "price_version": r["price_version"],
                "tags": json.loads(r["tags_json"]),
                "description": r["description"],
                "specs_summary": r["specs_summary"],
                "shipping_badge": r["shipping_badge"],
                "gift_wrapping_available": bool(r["gift_wrapping_available"]),
                "monthly_sales_count": r["monthly_sales_count"],
                "rating_avg": r["rating_avg"],
                "is_recalled": bool(r["is_recalled"]),
                "recall_notice_ref": r["recall_notice_ref"],
                "variants": self._variants_for_sku(sku_id),
            }

    def get_product_reviews(self, sku_id: str, *, verified_only: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            sql = "SELECT * FROM reviews WHERE sku_id = ?"
            if verified_only:
                sql += " AND verified_purchase = 1"
            sql += " ORDER BY created_at DESC"
            rows = self._conn.execute(sql, (sku_id,)).fetchall()
            return [
                {
                    "review_id": r["review_id"],
                    "sku_id": r["sku_id"],
                    "option_name": r["option_name"],
                    "author_alias": r["author_alias"],
                    "verified_purchase": bool(r["verified_purchase"]),
                    "rating": r["rating"],
                    "helpful_count": r["helpful_count"],
                    "content": r["content"],
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    def get_customer(self, customer_id: str) -> dict[str, Any] | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM customers WHERE customer_id = ?", (customer_id,)
            ).fetchone()
            return dict(r) if r is not None else None

    def list_available_coupons(self, customer_id: str) -> list[dict[str, Any]]:
        with self._lock:
            used = {
                r["coupon_code"]
                for r in self._conn.execute(
                    "SELECT coupon_code FROM coupon_redemptions WHERE customer_id = ?",
                    (customer_id,),
                ).fetchall()
            }
            rows = self._conn.execute("SELECT payload_json FROM coupons ORDER BY coupon_code").fetchall()
            result: list[dict[str, Any]] = []
            for r in rows:
                cp = json.loads(r["payload_json"])
                if cp["coupon_code"] not in used:
                    result.append(cp)
            return result

    def get_coupon(self, coupon_code: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM coupons WHERE coupon_code = ?",
                (coupon_code,),
            ).fetchone()
            return json.loads(row["payload_json"]) if row is not None else None

    def get_cart_items(self, actor_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.variant_id, c.quantity, v.sku_id, v.option_name, v.price_krw,
                       v.price_version, v.stock_json, p.product_name, p.category_l1
                FROM carts c
                JOIN variants v ON c.variant_id = v.variant_id
                JOIN products p ON v.sku_id = p.sku_id
                WHERE c.actor_id = ?
                ORDER BY c.variant_id
                """,
                (actor_id,),
            ).fetchall()
            return [
                {
                    "variant_id": r["variant_id"],
                    "sku_id": r["sku_id"],
                    "product_name": r["product_name"],
                    "option_name": r["option_name"],
                    "category_l1": r["category_l1"],
                    "quantity": r["quantity"],
                    "unit_price_krw": r["price_krw"],
                    "price_version": r["price_version"],
                    "stock_by_channel": json.loads(r["stock_json"]),
                }
                for r in rows
            ]

    def upsert_cart_item(self, actor_id: str, variant_id: str, quantity: int) -> list[dict[str, Any]]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                v = self._conn.execute(
                    """
                    SELECT v.variant_id, p.is_recalled
                    FROM variants v
                    JOIN products p ON v.sku_id = p.sku_id
                    WHERE v.variant_id = ?
                    """,
                    (variant_id,),
                ).fetchone()
                if v is None:
                    raise CheckoutError(f"Unknown variant_id: {variant_id}")
                if quantity > 0 and int(v["is_recalled"]):
                    raise CheckoutError("자발적 리콜 대상 상품은 신규 구매가 중단되었습니다.")
                if quantity <= 0:
                    self._conn.execute(
                        "DELETE FROM carts WHERE actor_id = ? AND variant_id = ?",
                        (actor_id, variant_id),
                    )
                else:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO carts (actor_id, variant_id, quantity) VALUES (?, ?, ?)",
                        (actor_id, variant_id, int(quantity)),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return self.get_cart_items(actor_id)

    def merge_guest_cart(self, guest_id: str, customer_id: str) -> list[dict[str, Any]]:
        """Atomically merge guest (anon_*) cart items into authenticated customer cart."""
        if not guest_id or guest_id == customer_id:
            return self.get_cart_items(customer_id)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                guest_rows = self._conn.execute(
                    "SELECT variant_id, quantity FROM carts WHERE actor_id = ?", (guest_id,)
                ).fetchall()
                for row in guest_rows:
                    existing = self._conn.execute(
                        "SELECT quantity FROM carts WHERE actor_id = ? AND variant_id = ?",
                        (customer_id, row["variant_id"]),
                    ).fetchone()
                    new_qty = int(row["quantity"]) + (int(existing["quantity"]) if existing else 0)
                    self._conn.execute(
                        "INSERT OR REPLACE INTO carts (actor_id, variant_id, quantity) VALUES (?, ?, ?)",
                        (customer_id, row["variant_id"], new_qty),
                    )
                self._conn.execute("DELETE FROM carts WHERE actor_id = ?", (guest_id,))
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return self.get_cart_items(customer_id)

    def quote_actor_cart(
        self,
        actor_id: str,
        *,
        membership_tier: str,
        channel_id: str = "own_app",
        postal_code: str = "06134",
        coupon_code: str | None = None,
    ) -> tuple[list[dict[str, Any]], CartQuote]:
        items = self.get_cart_items(actor_id)
        coupons = self.list_available_coupons(actor_id)
        q = quote_cart(
            items=items,
            membership_tier=membership_tier,
            available_coupons=coupons,
            requested_coupon_code=coupon_code,
            channel_id=channel_id,
            postal_code=postal_code,
        )
        return items, q

    def update_variant_price(self, variant_id: str, new_price_krw: int) -> None:
        """Simulate a catalog price change (increments price_version to trigger cart_hash check)."""
        with self._lock:
            self._conn.execute(
                "UPDATE variants SET price_krw = ?, price_version = price_version + 1 WHERE variant_id = ?",
                (int(new_price_krw), variant_id),
            )

    def checkout_cart(
        self,
        *,
        customer_id: str,
        membership_tier: str,
        expected_cart_hash: str,
        idempotency_key: str,
        channel_id: str = "own_app",
        postal_code: str = "06134",
        coupon_code: str | None = None,
        auto_capture: bool = True,
        reservation_ttl_seconds: int = 900,
    ) -> dict[str, Any]:
        """ACID checkout: verifies cart_hash, prevents oversell & coupon double-spend, idempotent."""
        if not idempotency_key.strip():
            raise CheckoutError("Idempotency-Key is required for checkout.")

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                dup = self._conn.execute(
                    "SELECT payload_json FROM orders WHERE customer_id = ? AND idempotency_key = ?",
                    (customer_id, idempotency_key.strip()),
                ).fetchone()
                if dup is not None:
                    self._conn.execute("COMMIT")
                    return json.loads(dup["payload_json"])

                # 2. Load cart & recompute Zero-Trust quote inside transaction
                items = self.get_cart_items(customer_id)
                if not items:
                    raise CheckoutError("Cart is empty.")
                coupons = self.list_available_coupons(customer_id)
                q = quote_cart(
                    items=items,
                    membership_tier=membership_tier,
                    available_coupons=coupons,
                    requested_coupon_code=coupon_code,
                    channel_id=channel_id,
                    postal_code=postal_code,
                )
                if q.cart_hash != expected_cart_hash:
                    raise CheckoutError(
                        "Cart price, inventory, or coupon changed since confirmation (cart_hash mismatch)."
                    )

                # 3. Atomic recall block, inventory verification & decrement
                for item in items:
                    p_rec = self._conn.execute(
                        "SELECT is_recalled FROM products WHERE sku_id = ?",
                        (item["sku_id"],),
                    ).fetchone()
                    if p_rec is not None and int(p_rec["is_recalled"]):
                        raise CheckoutError(f"자발적 리콜 대상 상품({item['sku_id']})은 결제할 수 없습니다.")
                    v_row = self._conn.execute(
                        "SELECT stock_json FROM variants WHERE variant_id = ?",
                        (item["variant_id"],),
                    ).fetchone()
                    stock_map = json.loads(v_row["stock_json"])
                    avail = int(stock_map.get(channel_id, 0))
                    qty = int(item["quantity"])
                    if avail < qty:
                        raise CheckoutError(
                            f"Insufficient stock for {item['variant_id']} on {channel_id}: "
                            f"requested {qty}, available {avail}."
                        )
                    stock_map[channel_id] = avail - qty
                    self._conn.execute(
                        "UPDATE variants SET stock_json = ? WHERE variant_id = ?",
                        (json.dumps(stock_map), item["variant_id"]),
                    )

                order_id = f"ORD-{uuid.uuid4().hex[:10].upper()}"
                now = _utc_now()

                # 4. Atomic single-use coupon lock
                if q.coupon_code:
                    redemption_key = f"{customer_id}_{q.coupon_code}"
                    try:
                        self._conn.execute(
                            """
                            INSERT INTO coupon_redemptions
                            (redemption_key, customer_id, coupon_code, order_id, redeemed_at)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (redemption_key, customer_id, q.coupon_code, order_id, now),
                        )
                    except sqlite3.IntegrityError as exc:
                        raise CheckoutError(
                            f"Coupon {q.coupon_code} was already redeemed by {customer_id}."
                        ) from exc

                status = "PAID" if auto_capture else "RESERVED"
                order_payload = {
                    "order_id": order_id,
                    "customer_id": customer_id,
                    "channel_id": channel_id,
                    "postal_code": postal_code,
                    "status": status,
                    "payment_session_id": "" if auto_capture else f"PGS-{uuid.uuid4().hex[:10].upper()}",
                    "reservation_expires_at": "" if auto_capture else _utc_after(reservation_ttl_seconds),
                    "subtotal_krw": q.subtotal_krw,
                    "coupon_code": q.coupon_code,
                    "coupon_discount_krw": q.coupon_discount_krw,
                    "shipping_fee_krw": q.shipping_fee_krw,
                    "remote_surcharge_krw": q.remote_surcharge_krw,
                    "final_paid_krw": q.final_payable_krw,
                    "cart_hash": q.cart_hash,
                    "idempotency_key": idempotency_key.strip(),
                    "created_at": now,
                    "items": [
                        {
                            "order_item_id": f"OI-{uuid.uuid4().hex[:8].upper()}",
                            "variant_id": i["variant_id"],
                            "sku_id": i["sku_id"],
                            "category_l1": i.get("category_l1", ""),
                            "product_name": i["product_name"],
                            "option_name": i["option_name"],
                            "quantity": i["quantity"],
                            "unit_price_krw": i["unit_price_krw"],
                            "line_total_krw": int(i["unit_price_krw"]) * int(i["quantity"]),
                            "status": status,
                        }
                        for i in items
                    ],
                }
                self._conn.execute(
                    "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        order_id,
                        customer_id,
                        idempotency_key.strip(),
                        status,
                        json.dumps(order_payload, ensure_ascii=False),
                        now,
                    ),
                )
                self._conn.execute("DELETE FROM carts WHERE actor_id = ?", (customer_id,))
                self._conn.execute("COMMIT")
                return order_payload
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _restore_order_resources_sqlite(self, order: dict[str, Any]) -> None:
        channel_id = str(order.get("channel_id") or "own_app")
        for item in order.get("items") or []:
            v_row = self._conn.execute(
                "SELECT stock_json FROM variants WHERE variant_id = ?",
                (item["variant_id"],),
            ).fetchone()
            if v_row is None:
                continue
            stock_map = json.loads(v_row["stock_json"])
            stock_map[channel_id] = int(stock_map.get(channel_id, 0)) + int(item["quantity"])
            self._conn.execute(
                "UPDATE variants SET stock_json = ? WHERE variant_id = ?",
                (json.dumps(stock_map), item["variant_id"]),
            )
        if order.get("coupon_code"):
            self._conn.execute(
                "DELETE FROM coupon_redemptions WHERE redemption_key = ? AND customer_id = ?",
                (f"{order['customer_id']}_{order['coupon_code']}", order["customer_id"]),
            )

    def apply_pg_webhook_event(
        self,
        *,
        event_id: str,
        order_id: str,
        event_type: str,
        pg_tx_id: str,
        amount_krw: int,
    ) -> dict[str, Any]:
        """Idempotently process a signed PG webhook event inside a serialized ACID transaction."""
        valid_events = {"PAYMENT_APPROVED", "PAYMENT_FAILED", "PAYMENT_CANCELLED"}
        if event_type not in valid_events:
            raise CheckoutError(f"Unsupported PG webhook event_type: {event_type}")
        cleaned_event = event_id.strip()
        if not cleaned_event:
            raise CheckoutError("PG webhook event_id is required.")

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                dup = self._conn.execute(
                    "SELECT payload_json FROM pg_webhook_events WHERE event_id = ?",
                    (cleaned_event,),
                ).fetchone()
                if dup is not None:
                    self._conn.execute("COMMIT")
                    res = json.loads(dup["payload_json"])
                    res["idempotent_replay"] = True
                    return res

                row = self._conn.execute(
                    "SELECT payload_json FROM orders WHERE order_id = ?",
                    (order_id.strip(),),
                ).fetchone()
                if row is None:
                    raise CheckoutError(f"Unknown order_id: {order_id}")
                order = json.loads(row["payload_json"])
                if int(amount_krw) != int(order["final_paid_krw"]):
                    raise CheckoutError(
                        f"PG amount mismatch: expected {order['final_paid_krw']} KRW, got {amount_krw} KRW."
                    )

                now = _utc_now()
                late_refund_flag = False
                cur_status = str(order["status"])
                if cur_status == "PAID":
                    if event_type != "PAYMENT_APPROVED":
                        raise CheckoutError("Already PAID orders require return/refund workflow.")
                elif cur_status in {"SHIPPING", "DELIVERED", "PICKUP_READY"}:
                    raise CheckoutError("Order is already past payment capture; use return/refund workflow.")
                elif cur_status in {"EXPIRED", "CANCELLED"}:
                    if event_type == "PAYMENT_APPROVED":
                        late_refund_flag = True
                elif cur_status == "RESERVED":
                    exp = str(order.get("reservation_expires_at") or "")
                    if event_type == "PAYMENT_APPROVED":
                        if exp and exp <= now:
                            order["status"] = "EXPIRED"
                            order["pg_tx_id"] = pg_tx_id
                            order["expired_at"] = now
                            for it in order.get("items") or []:
                                it["status"] = "EXPIRED"
                            self._restore_order_resources_sqlite(order)
                            late_refund_flag = True
                        else:
                            order["status"] = "PAID"
                            order["pg_tx_id"] = pg_tx_id
                            order["paid_at"] = now
                            for it in order.get("items") or []:
                                it["status"] = "PAID"
                    else:
                        order["status"] = "CANCELLED"
                        order["pg_tx_id"] = pg_tx_id
                        order["cancelled_at"] = now
                        for it in order.get("items") or []:
                            it["status"] = "CANCELLED"
                        self._restore_order_resources_sqlite(order)

                    self._conn.execute(
                        "UPDATE orders SET status = ?, payload_json = ? WHERE order_id = ?",
                        (order["status"], json.dumps(order, ensure_ascii=False), order["order_id"]),
                    )

                result = {
                    "event_id": cleaned_event,
                    "order_id": order["order_id"],
                    "event_type": event_type,
                    "order_status": order["status"],
                    "late_webhook_requires_refund": late_refund_flag,
                    "idempotent_replay": False,
                    "processed_at": now,
                }
                self._conn.execute(
                    "INSERT INTO pg_webhook_events VALUES (?, ?, ?, ?, ?)",
                    (
                        cleaned_event,
                        order["order_id"],
                        event_type,
                        json.dumps(result, ensure_ascii=False),
                        now,
                    ),
                )
                self._conn.execute("COMMIT")
                return result
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def expire_stale_reservations(self, *, now_utc: str | None = None) -> list[str]:
        """Release inventory and coupon locks for RESERVED orders past reservation_expires_at."""
        effective_now = now_utc or _utc_now()
        expired_ids: list[str] = []
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT order_id, payload_json FROM orders WHERE status = 'RESERVED'"
                ).fetchall()
                for row in rows:
                    order = json.loads(row["payload_json"])
                    exp = str(order.get("reservation_expires_at") or "")
                    if not exp or exp > effective_now:
                        continue
                    order["status"] = "EXPIRED"
                    order["expired_at"] = effective_now
                    for it in order.get("items") or []:
                        it["status"] = "EXPIRED"
                    self._restore_order_resources_sqlite(order)
                    self._conn.execute(
                        "UPDATE orders SET status = 'EXPIRED', payload_json = ? WHERE order_id = ?",
                        (json.dumps(order, ensure_ascii=False), order["order_id"]),
                    )
                    expired_ids.append(order["order_id"])
                self._conn.execute("COMMIT")
                return expired_ids
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_customer_orders(self, customer_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM orders WHERE customer_id = ? ORDER BY created_at DESC",
                (customer_id,),
            ).fetchall()
            return [json.loads(r["payload_json"]) for r in rows]

    def get_customer_order(self, customer_id: str, order_id: str) -> dict[str, Any] | None:
        """Strictly scoped to customer_id to prevent BOLA/IDOR cross-customer access."""
        with self._lock:
            r = self._conn.execute(
                "SELECT payload_json FROM orders WHERE customer_id = ? AND order_id = ?",
                (customer_id, order_id),
            ).fetchone()
            return json.loads(r["payload_json"]) if r is not None else None

    def has_products(self) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM products LIMIT 1").fetchone()
            return row is not None

    def submit_return_request(
        self,
        *,
        customer_id: str,
        order_id: str,
        order_item_id: str,
        reason: str,
        is_recalled: bool,
        return_quote: dict[str, Any],
        resolution: str = "refund",
        restore_coupon_code: str | None = None,
    ) -> dict[str, Any]:
        """Idempotently record a customer-scoped return/recall request and unlock restored coupon."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    """
                    SELECT payload_json FROM return_requests
                    WHERE customer_id = ? AND order_id = ? AND order_item_id = ?
                    """,
                    (customer_id, order_id, order_item_id),
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return json.loads(existing["payload_json"])

                return_id = f"RET-{uuid.uuid4().hex[:10].upper()}"
                now = _utc_now()
                req_status = "RECEIVED" if (is_recalled or reason == "change_of_mind") else "PENDING_INSPECTION"
                coupon_unlocked = False
                if restore_coupon_code and return_quote.get("coupon_restored") and req_status == "RECEIVED":
                    cur = self._conn.execute(
                        "DELETE FROM coupon_redemptions WHERE redemption_key = ? AND customer_id = ?",
                        (f"{customer_id}_{restore_coupon_code}", customer_id),
                    )
                    coupon_unlocked = cur.rowcount > 0

                payload = {
                    "return_id": return_id,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "order_item_id": order_item_id,
                    "reason": reason,
                    "resolution": resolution,
                    "is_recalled": is_recalled,
                    "status": req_status,
                    "coupon_unlocked": coupon_unlocked,
                    "return_quote": return_quote,
                    "created_at": now,
                }
                self._conn.execute(
                    "INSERT INTO return_requests VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        return_id,
                        customer_id,
                        order_id,
                        order_item_id,
                        req_status,
                        json.dumps(payload, ensure_ascii=False),
                        now,
                    ),
                )
                self._conn.execute("COMMIT")
                return payload
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_customer_return_requests(self, customer_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM return_requests WHERE customer_id = ? ORDER BY created_at DESC",
                (customer_id,),
            ).fetchall()
            return [json.loads(r["payload_json"]) for r in rows]


class FirestoreCommerceRepository:
    """Live Google Cloud Firestore adapter (768d Pre-filter Vector Search + ACID transactions).

    Requires Firestore composite vector index on `products.embedding_768` (dimension=768, COSINE).
    Note: Firestore caps hot single-document writes at ~1 write/sec; scale flash-sale SKUs via
    distributed counters or Cloud SQL/Spanner.
    """

    def __init__(self, project_id: str, database: str = "(default)") -> None:
        from google.cloud import firestore

        if not project_id:
            raise ValueError("project_id is required for FirestoreCommerceRepository.")
        self.project_id = project_id
        self.db = firestore.Client(project=project_id, database=database)
        self._catalog_cache_lock = threading.Lock()
        self._catalog_cache_docs: list[dict[str, Any]] = []
        self._catalog_cache_expires_at = 0.0

    def _get_cached_catalog_docs(self) -> list[dict[str, Any]]:
        now = time.monotonic()
        with self._catalog_cache_lock:
            if self._catalog_cache_docs and now < self._catalog_cache_expires_at:
                return self._catalog_cache_docs
        docs: list[dict[str, Any]] = []
        for snap in self.db.collection("products").get():
            d = snap.to_dict() or {}
            if not d:
                continue
            d.pop("embedding_768", None)
            docs.append(d)
        with self._catalog_cache_lock:
            self._catalog_cache_docs = docs
            self._catalog_cache_expires_at = time.monotonic() + 60.0
        return docs

    def close(self) -> None:
        self.db.close()

    def _batch_variants_for_skus(self, sku_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        from google.cloud.firestore_v1.base_query import FieldFilter

        unique_skus = list(dict.fromkeys(s for s in sku_ids if s))
        grouped: dict[str, list[dict[str, Any]]] = {s: [] for s in unique_skus}
        for i in range(0, len(unique_skus), 30):
            chunk = unique_skus[i : i + 30]
            snaps = (
                self.db.collection("variants")
                .where(filter=FieldFilter("sku_id", "in", chunk))
                .get()
            )
            for vs in snaps:
                v = vs.to_dict() or {}
                sid = str(v.get("sku_id", ""))
                if sid in grouped:
                    grouped[sid].append(v)
        for sid in grouped:
            grouped[sid].sort(
                key=lambda x: (int(x.get("price_krw", 0)), str(x.get("variant_id", "")))
            )
        return grouped

    def _hydrate_firestore_product(
        self,
        doc: dict[str, Any],
        *,
        target_ch: str,
        in_stock_only: bool,
        variants_override: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        if variants_override is None:
            all_v = self._batch_variants_for_skus([str(doc["sku_id"])]).get(str(doc["sku_id"]), [])
        else:
            all_v = variants_override
        avail_v = [v for v in all_v if int((v.get("stock_by_channel") or {}).get(target_ch, 0)) > 0]
        if in_stock_only and not avail_v:
            return None
        hydrated = dict(doc)
        hydrated.pop("embedding_768", None)
        hydrated["available_variants"] = avail_v
        hydrated["all_variants"] = all_v
        return hydrated

    def search_products(
        self,
        query: str,
        *,
        category_l1: str | None = None,
        max_price_krw: int | None = None,
        channel_id: str | None = None,
        in_stock_only: bool = True,
        gift_wrapping_only: bool = False,
        search_mode: str = "hybrid_rrf",
        limit: int = 5,
        query_vector: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        from google.cloud.firestore_v1.base_query import FieldFilter
        from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
        from google.cloud.firestore_v1.vector import Vector

        if search_mode not in VALID_SEARCH_MODES:
            raise ValueError(f"Unsupported search_mode: {search_mode}")

        target_ch = channel_id or "own_app"
        apply_prefilter = search_mode != "vector_only"
        is_browse = not query.strip() or query.strip() == "구오글"

        if is_browse and query_vector is None:
            browse_docs = [
                doc
                for doc in self._get_cached_catalog_docs()
                if (not category_l1 or str(doc.get("category_l1", "")).lower() == category_l1.lower())
                and (max_price_krw is None or int(doc.get("list_price_krw", 0)) <= int(max_price_krw))
                and (not gift_wrapping_only or bool(doc.get("gift_wrapping_available")))
            ]
            browse_docs.sort(
                key=lambda x: (-int(x.get("monthly_sales_count", 0)), int(x.get("list_price_krw", 0)))
            )
            variants_by_sku = self._batch_variants_for_skus([str(d["sku_id"]) for d in browse_docs])
            results: list[dict[str, Any]] = []
            for doc in browse_docs:
                hydrated = self._hydrate_firestore_product(
                    doc,
                    target_ch=target_ch,
                    in_stock_only=in_stock_only,
                    variants_override=variants_by_sku.get(str(doc["sku_id"]), []),
                )
                if hydrated is not None:
                    results.append(hydrated)
                if len(results) >= limit:
                    break
            return results

        col = self.db.collection("products")
        docs_by_sku: dict[str, dict[str, Any]] = {}
        vector_ranking: list[str] = []

        if search_mode in {"vector_only", "prefilter_vector", "hybrid_rrf"}:
            q_vec_query: Any = col
            if apply_prefilter and category_l1:
                q_vec_query = q_vec_query.where(filter=FieldFilter("category_l1", "==", category_l1.lower()))
            if apply_prefilter and max_price_krw is not None:
                q_vec_query = q_vec_query.where(
                    filter=FieldFilter("list_price_krw", "<=", int(max_price_krw))
                )
            vec = query_vector or embed_query_cached(query, project_id=self.project_id)
            snaps = q_vec_query.find_nearest(
                vector_field="embedding_768",
                query_vector=Vector(vec),
                distance_measure=DistanceMeasure.COSINE,
                limit=max(limit * 3, 12),
                distance_result_field="vector_distance",
            ).get()
            for snap in snaps:
                doc = snap.to_dict() or {}
                if not doc:
                    continue
                if apply_prefilter and gift_wrapping_only and not doc.get("gift_wrapping_available"):
                    continue
                doc.pop("embedding_768", None)
                sku = str(doc["sku_id"])
                docs_by_sku[sku] = doc
                vector_ranking.append(sku)

        if search_mode in {"keyword_only", "hybrid_rrf"}:
            catalog_docs = self._get_cached_catalog_docs()
            filtered_catalog: list[dict[str, Any]] = []
            for doc in catalog_docs:
                if category_l1 and str(doc.get("category_l1", "")).lower() != category_l1.lower():
                    continue
                if max_price_krw is not None and int(doc.get("list_price_krw", 0)) > int(max_price_krw):
                    continue
                if gift_wrapping_only and not doc.get("gift_wrapping_available"):
                    continue
                sku = str(doc["sku_id"])
                docs_by_sku.setdefault(sku, doc)
                filtered_catalog.append(doc)
            lex_pairs = rank_lexical_products(query, filtered_catalog)
        else:
            lex_pairs = []

        exact_skus, _, _ = normalize_korean_tokens(query)
        if search_mode in {"vector_only", "prefilter_vector"}:
            ranked_pairs = [(sku, 1.0 / (idx + 1)) for idx, sku in enumerate(vector_ranking)]
        elif search_mode == "keyword_only":
            ranked_pairs = lex_pairs
        else:
            ranked_pairs = rrf_fuse(
                lexical_ranking=[sku for sku, _ in lex_pairs],
                vector_ranking=vector_ranking,
                exact_sku_ids=[sku for sku in exact_skus if sku in docs_by_sku],
            )

        out: list[dict[str, Any]] = []
        enforce_stock = in_stock_only and apply_prefilter
        candidate_pairs = [(sku, sc) for sku, sc in ranked_pairs[: max(limit * 3, 12)] if sku in docs_by_sku]
        variants_by_sku = self._batch_variants_for_skus([sku for sku, _ in candidate_pairs])
        for sku, score in candidate_pairs:
            doc = docs_by_sku[sku]
            hydrated = self._hydrate_firestore_product(
                doc,
                target_ch=target_ch,
                in_stock_only=enforce_stock,
                variants_override=variants_by_sku.get(sku, []),
            )
            if hydrated is None:
                continue
            hydrated["relevance_score"] = round(float(score), 6)
            hydrated["search_mode"] = search_mode
            out.append(hydrated)
            if len(out) >= limit:
                break
        return out

    def list_products_by_price_band(
        self,
        *,
        min_price_krw: int,
        max_price_krw: int,
        exclude_sku_ids: set[str] | None = None,
        channel_id: str = "own_app",
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        excluded = {s.upper() for s in (exclude_sku_ids or set())}
        catalog_docs = self._get_cached_catalog_docs()
        candidates = [
            d
            for d in catalog_docs
            if not d.get("is_recalled")
            and str(d.get("sku_id", "")).upper() not in excluded
            and int(d.get("list_price_krw", 0)) <= max_price_krw
        ]
        candidates.sort(key=lambda d: (abs(int(d.get("list_price_krw", 0)) - min_price_krw), -float(d.get("rating_avg", 0))))
        top_cands = candidates[:20]
        variants_by_sku = self._batch_variants_for_skus([str(d["sku_id"]) for d in top_cands])
        matched: list[tuple[int, float, dict[str, Any]]] = []
        for doc in top_cands:
            hydrated = self._hydrate_firestore_product(
                doc,
                target_ch=channel_id,
                in_stock_only=True,
                variants_override=variants_by_sku.get(str(doc["sku_id"]), []),
            )
            if hydrated is None:
                continue
            in_band = [
                v
                for v in hydrated["available_variants"]
                if min_price_krw <= int(v.get("price_krw", 0)) <= max_price_krw
            ]
            if not in_band:
                continue
            cheapest = in_band[0]
            matched.append(
                (
                    int(cheapest["price_krw"]),
                    -float(doc.get("rating_avg", 0)),
                    {
                        "sku_id": doc["sku_id"],
                        "product_name": doc["product_name"],
                        "category_l1": doc["category_l1"],
                        "rating_avg": doc["rating_avg"],
                        "gift_wrapping_available": bool(doc.get("gift_wrapping_available")),
                        "default_variant_id": cheapest["variant_id"],
                        "default_option_name": cheapest["option_name"],
                        "price_krw": int(cheapest["price_krw"]),
                        "channel_stock": int((cheapest.get("stock_by_channel") or {}).get(channel_id, 0)),
                    },
                )
            )
            if len(matched) >= limit * 2:
                break
        matched.sort(key=lambda t: (t[0], t[1]))
        return [item for _, _, item in matched[:limit]]

    def get_product_detail(self, sku_id: str) -> dict[str, Any] | None:
        from google.cloud.firestore_v1.base_query import FieldFilter

        snap = self.db.collection("products").document(sku_id).get()
        if not snap.exists:
            return None
        doc = snap.to_dict() or {}
        doc.pop("embedding_768", None)
        v_snaps = self.db.collection("variants").where(filter=FieldFilter("sku_id", "==", sku_id)).get()
        doc["variants"] = sorted(
            [vs.to_dict() for vs in v_snaps if vs.to_dict()],
            key=lambda x: (int(x.get("price_krw", 0)), str(x.get("variant_id", ""))),
        )
        return doc

    def get_product_reviews(self, sku_id: str, *, verified_only: bool = False) -> list[dict[str, Any]]:
        from google.cloud.firestore_v1.base_query import FieldFilter

        q: Any = self.db.collection("reviews").where(filter=FieldFilter("sku_id", "==", sku_id))
        if verified_only:
            q = q.where(filter=FieldFilter("verified_purchase", "==", True))
        items = [s.to_dict() for s in q.get() if s.to_dict()]
        items.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return items

    def get_customer(self, customer_id: str) -> dict[str, Any] | None:
        snap = self.db.collection("customers").document(customer_id).get()
        return snap.to_dict() if snap.exists else None

    def list_available_coupons(self, customer_id: str) -> list[dict[str, Any]]:
        from google.cloud.firestore_v1.base_query import FieldFilter

        used = {
            (s.to_dict() or {}).get("coupon_code")
            for s in self.db.collection("coupon_redemptions")
            .where(filter=FieldFilter("customer_id", "==", customer_id))
            .get()
        }
        all_coupons = [s.to_dict() for s in self.db.collection("coupons").get() if s.to_dict()]
        return [c for c in all_coupons if c.get("coupon_code") not in used]

    def get_coupon(self, coupon_code: str) -> dict[str, Any] | None:
        snap = self.db.collection("coupons").document(coupon_code).get()
        return snap.to_dict() if snap.exists else None

    def get_cart_items(self, actor_id: str) -> list[dict[str, Any]]:
        snap = self.db.collection("carts").document(actor_id).get()
        raw_map: dict[str, int] = (snap.to_dict() or {}).get("items", {}) if snap.exists else {}
        active = [(vid, int(qty)) for vid, qty in sorted(raw_map.items()) if int(qty) > 0]
        if not active:
            return []
        v_refs = [self.db.collection("variants").document(vid) for vid, _ in active]
        v_docs: dict[str, dict[str, Any]] = {}
        sku_ids: list[str] = []
        for v_snap in self.db.get_all(v_refs):
            if v_snap.exists:
                vd = v_snap.to_dict() or {}
                v_docs[v_snap.id] = vd
                sku_ids.append(str(vd.get("sku_id", "")))
        p_refs = [self.db.collection("products").document(sid) for sid in dict.fromkeys(sku_ids) if sid]
        p_docs: dict[str, dict[str, Any]] = {}
        if p_refs:
            for p_snap in self.db.get_all(p_refs):
                if p_snap.exists:
                    p_docs[p_snap.id] = p_snap.to_dict() or {}
        enriched: list[dict[str, Any]] = []
        for variant_id, qty in active:
            v = v_docs.get(variant_id)
            if not v:
                continue
            p = p_docs.get(str(v["sku_id"]), {})
            enriched.append(
                {
                    "variant_id": variant_id,
                    "sku_id": v["sku_id"],
                    "product_name": p.get("product_name", v["sku_id"]),
                    "option_name": v["option_name"],
                    "category_l1": p.get("category_l1", "living"),
                    "quantity": qty,
                    "unit_price_krw": int(v["price_krw"]),
                    "price_version": int(v.get("price_version", 1)),
                    "stock_by_channel": v.get("stock_by_channel", {}),
                }
            )
        return enriched

    def upsert_cart_item(self, actor_id: str, variant_id: str, quantity: int) -> list[dict[str, Any]]:
        from google.cloud import firestore

        v_ref = self.db.collection("variants").document(variant_id)
        v_snap = v_ref.get()
        if not v_snap.exists:
            raise CheckoutError(f"Unknown variant_id: {variant_id}")
        v_doc = v_snap.to_dict() or {}
        if quantity > 0:
            p_snap = self.db.collection("products").document(str(v_doc["sku_id"])).get()
            if p_snap.exists and bool((p_snap.to_dict() or {}).get("is_recalled")):
                raise CheckoutError("자발적 리콜 대상 상품은 신규 구매가 중단되었습니다.")

        cart_ref = self.db.collection("carts").document(actor_id)
        transaction = self.db.transaction()

        @firestore.transactional
        def _upsert_txn(txn: Any) -> None:
            snap = cart_ref.get(transaction=txn)
            items: dict[str, int] = dict((snap.to_dict() or {}).get("items", {})) if snap.exists else {}
            if quantity <= 0:
                items.pop(variant_id, None)
            else:
                items[variant_id] = int(quantity)
            txn.set(cart_ref, {"items": items, "updated_at": _utc_now()})

        _upsert_txn(transaction)
        return self.get_cart_items(actor_id)

    def merge_guest_cart(self, guest_id: str, customer_id: str) -> list[dict[str, Any]]:
        """Atomically merge guest (anon_*) cart into authenticated customer cart via Firestore transaction."""
        from google.cloud import firestore

        if not guest_id or guest_id == customer_id:
            return self.get_cart_items(customer_id)
        guest_ref = self.db.collection("carts").document(guest_id)
        cust_ref = self.db.collection("carts").document(customer_id)
        transaction = self.db.transaction()

        @firestore.transactional
        def _merge_txn(txn: Any) -> None:
            g_snap = guest_ref.get(transaction=txn)
            if not g_snap.exists:
                return
            c_snap = cust_ref.get(transaction=txn)
            g_items: dict[str, int] = (g_snap.to_dict() or {}).get("items", {})
            c_items: dict[str, int] = dict((c_snap.to_dict() or {}).get("items", {})) if c_snap.exists else {}
            for vid, qty in g_items.items():
                c_items[vid] = int(c_items.get(vid, 0)) + int(qty)
            txn.set(cust_ref, {"items": c_items, "updated_at": _utc_now()})
            txn.delete(guest_ref)

        _merge_txn(transaction)
        return self.get_cart_items(customer_id)

    def quote_actor_cart(
        self,
        actor_id: str,
        *,
        membership_tier: str,
        channel_id: str = "own_app",
        postal_code: str = "06134",
        coupon_code: str | None = None,
    ) -> tuple[list[dict[str, Any]], CartQuote]:
        items = self.get_cart_items(actor_id)
        coupons = self.list_available_coupons(actor_id)
        q = quote_cart(
            items=items,
            membership_tier=membership_tier,
            available_coupons=coupons,
            requested_coupon_code=coupon_code,
            channel_id=channel_id,
            postal_code=postal_code,
        )
        return items, q

    def checkout_cart(
        self,
        *,
        customer_id: str,
        membership_tier: str,
        expected_cart_hash: str,
        idempotency_key: str,
        channel_id: str = "own_app",
        postal_code: str = "06134",
        coupon_code: str | None = None,
        auto_capture: bool = True,
        reservation_ttl_seconds: int = 900,
    ) -> dict[str, Any]:
        from google.cloud import firestore

        cleaned_idem = idempotency_key.strip()
        if not cleaned_idem:
            raise CheckoutError("Idempotency-Key is required for checkout.")

        idem_digest = hashlib.sha256(cleaned_idem.encode("utf-8")).hexdigest()[:32]
        idem_ref = self.db.collection("idempotency_keys").document(f"{customer_id}_{idem_digest}")
        existing_idem = idem_ref.get()
        if existing_idem.exists:
            idem_doc = existing_idem.to_dict() or {}
            if idem_doc.get("customer_id") == customer_id:
                oid = str(idem_doc.get("order_id", ""))
                o_snap = self.db.collection("orders").document(oid).get()
                if o_snap.exists:
                    o_doc = o_snap.to_dict() or {}
                    if o_doc.get("customer_id") == customer_id:
                        return o_doc

        all_coupons = [s.to_dict() for s in self.db.collection("coupons").get() if s.to_dict()]
        cart_ref = self.db.collection("carts").document(customer_id)
        transaction = self.db.transaction()

        @firestore.transactional
        def _txn(txn: Any) -> dict[str, Any]:
            # Firestore requires all transaction reads before writes.
            idem_snap = idem_ref.get(transaction=txn)
            if idem_snap.exists:
                idem_doc = idem_snap.to_dict() or {}
                if idem_doc.get("customer_id") != customer_id:
                    raise CheckoutError("Idempotency key ownership conflict.")
                existing_oid = str(idem_doc.get("order_id", ""))
                existing_order_snap = self.db.collection("orders").document(existing_oid).get(transaction=txn)
                if existing_order_snap.exists:
                    existing_order = existing_order_snap.to_dict() or {}
                    if existing_order.get("customer_id") == customer_id:
                        return existing_order
                raise CheckoutError("Duplicate idempotency_key detected concurrently.")

            cart_snap = cart_ref.get(transaction=txn)
            raw_map: dict[str, int] = (cart_snap.to_dict() or {}).get("items", {}) if cart_snap.exists else {}
            active_entries = [(vid, int(qty)) for vid, qty in sorted(raw_map.items()) if int(qty) > 0]
            if not active_entries:
                raise CheckoutError("Cart is empty.")

            v_snaps: dict[str, tuple[Any, dict[str, Any]]] = {}
            sku_ids: set[str] = set()
            for vid, _ in active_entries:
                v_ref = self.db.collection("variants").document(vid)
                v_snap = v_ref.get(transaction=txn)
                if not v_snap.exists:
                    raise CheckoutError(f"Unknown variant_id in cart: {vid}")
                v_data = v_snap.to_dict() or {}
                v_snaps[vid] = (v_ref, v_data)
                sku_ids.add(str(v_data["sku_id"]))

            p_docs: dict[str, dict[str, Any]] = {}
            for sid in sorted(sku_ids):
                p_snap = self.db.collection("products").document(sid).get(transaction=txn)
                p_docs[sid] = p_snap.to_dict() or {} if p_snap.exists else {}

            available_coupons: list[dict[str, Any]] = []
            redemption_refs: dict[str, Any] = {}
            for cp in all_coupons:
                code = str(cp.get("coupon_code", ""))
                if not code:
                    continue
                r_ref = self.db.collection("coupon_redemptions").document(f"{customer_id}_{code}")
                redemption_refs[code] = r_ref
                if not r_ref.get(transaction=txn).exists:
                    available_coupons.append(cp)

            items: list[dict[str, Any]] = []
            v_updates: list[tuple[Any, dict[str, int]]] = []
            for vid, qty in active_entries:
                v_ref, v_data = v_snaps[vid]
                sid = str(v_data["sku_id"])
                p_data = p_docs.get(sid, {})
                if bool(p_data.get("is_recalled")):
                    raise CheckoutError(f"자발적 리콜 대상 상품({sid})은 결제할 수 없습니다.")
                stock_map = dict(v_data.get("stock_by_channel") or {})
                avail = int(stock_map.get(channel_id, 0))
                if avail < qty:
                    raise CheckoutError(
                        f"Insufficient stock for {vid} on {channel_id}: "
                        f"requested {qty}, available {avail}."
                    )
                stock_map[channel_id] = avail - qty
                v_updates.append((v_ref, stock_map))
                items.append(
                    {
                        "variant_id": vid,
                        "sku_id": sid,
                        "product_name": p_data.get("product_name", sid),
                        "option_name": v_data["option_name"],
                        "category_l1": p_data.get("category_l1", "living"),
                        "quantity": qty,
                        "unit_price_krw": int(v_data["price_krw"]),
                        "price_version": int(v_data.get("price_version", 1)),
                    }
                )

            q = quote_cart(
                items=items,
                membership_tier=membership_tier,
                available_coupons=available_coupons,
                requested_coupon_code=coupon_code,
                channel_id=channel_id,
                postal_code=postal_code,
            )
            if q.cart_hash != expected_cart_hash:
                raise CheckoutError(
                    "Cart price, inventory, or coupon changed since confirmation (cart_hash mismatch)."
                )

            order_id = f"ORD-{uuid.uuid4().hex[:10].upper()}"
            now = _utc_now()
            status = "PAID" if auto_capture else "RESERVED"
            order_payload = {
                "order_id": order_id,
                "customer_id": customer_id,
                "channel_id": channel_id,
                "postal_code": postal_code,
                "status": status,
                "payment_session_id": "" if auto_capture else f"PGS-{uuid.uuid4().hex[:10].upper()}",
                "reservation_expires_at": "" if auto_capture else _utc_after(reservation_ttl_seconds),
                "subtotal_krw": q.subtotal_krw,
                "coupon_code": q.coupon_code,
                "coupon_discount_krw": q.coupon_discount_krw,
                "shipping_fee_krw": q.shipping_fee_krw,
                "remote_surcharge_krw": q.remote_surcharge_krw,
                "final_paid_krw": q.final_payable_krw,
                "cart_hash": q.cart_hash,
                "idempotency_key": cleaned_idem,
                "created_at": now,
                "items": [
                    {
                        "order_item_id": f"OI-{uuid.uuid4().hex[:8].upper()}",
                        "variant_id": i["variant_id"],
                        "sku_id": i["sku_id"],
                        "category_l1": i.get("category_l1", ""),
                        "product_name": i["product_name"],
                        "option_name": i["option_name"],
                        "quantity": i["quantity"],
                        "unit_price_krw": i["unit_price_krw"],
                        "line_total_krw": int(i["unit_price_krw"]) * int(i["quantity"]),
                        "status": status,
                    }
                    for i in items
                ],
            }

            for v_ref, stock_map in v_updates:
                txn.update(v_ref, {"stock_by_channel": stock_map})
            if q.coupon_code:
                txn.create(
                    redemption_refs[q.coupon_code],
                    {
                        "customer_id": customer_id,
                        "coupon_code": q.coupon_code,
                        "order_id": order_id,
                        "redeemed_at": now,
                    },
                )
            txn.create(
                idem_ref,
                {
                    "customer_id": customer_id,
                    "idempotency_key": cleaned_idem,
                    "order_id": order_id,
                    "created_at": now,
                },
            )
            txn.create(self.db.collection("orders").document(order_id), order_payload)
            txn.delete(cart_ref)
            return order_payload

        return _txn(transaction)

    def apply_pg_webhook_event(
        self,
        *,
        event_id: str,
        order_id: str,
        event_type: str,
        pg_tx_id: str,
        amount_krw: int,
    ) -> dict[str, Any]:
        """Idempotently process a signed PG webhook event inside a Firestore ACID transaction."""
        from google.cloud import firestore

        valid_events = {"PAYMENT_APPROVED", "PAYMENT_FAILED", "PAYMENT_CANCELLED"}
        if event_type not in valid_events:
            raise CheckoutError(f"Unsupported PG webhook event_type: {event_type}")
        cleaned_event = event_id.strip()
        if not cleaned_event:
            raise CheckoutError("PG webhook event_id is required.")

        event_ref = self.db.collection("pg_webhook_events").document(cleaned_event)
        order_ref = self.db.collection("orders").document(order_id.strip())
        transaction = self.db.transaction()

        @firestore.transactional
        def _wh_txn(txn: Any) -> dict[str, Any]:
            ev_snap = event_ref.get(transaction=txn)
            if ev_snap.exists:
                existing = dict(ev_snap.to_dict() or {})
                existing["idempotent_replay"] = True
                return existing

            o_snap = order_ref.get(transaction=txn)
            if not o_snap.exists:
                raise CheckoutError(f"Unknown order_id: {order_id}")
            order = dict(o_snap.to_dict() or {})
            if int(amount_krw) != int(order["final_paid_krw"]):
                raise CheckoutError(
                    f"PG amount mismatch: expected {order['final_paid_krw']} KRW, got {amount_krw} KRW."
                )

            now = _utc_now()
            cur_status = str(order["status"])
            exp = str(order.get("reservation_expires_at") or "")
            will_restore = (
                cur_status == "RESERVED"
                and (
                    event_type in {"PAYMENT_FAILED", "PAYMENT_CANCELLED"}
                    or (event_type == "PAYMENT_APPROVED" and bool(exp) and exp <= now)
                )
            )
            variant_reads: list[tuple[Any, dict[str, Any], int]] = []
            redemption_ref = None
            redemption_exists = False
            channel_id = str(order.get("channel_id") or "own_app")
            if will_restore:
                for it in order.get("items") or []:
                    v_ref = self.db.collection("variants").document(str(it["variant_id"]))
                    v_snap = v_ref.get(transaction=txn)
                    if v_snap.exists:
                        variant_reads.append((v_ref, dict(v_snap.to_dict() or {}), int(it["quantity"])))
                if order.get("coupon_code"):
                    redemption_ref = self.db.collection("coupon_redemptions").document(
                        f"{order['customer_id']}_{order['coupon_code']}"
                    )
                    redemption_exists = redemption_ref.get(transaction=txn).exists

            late_refund_flag = False
            if cur_status == "PAID":
                if event_type != "PAYMENT_APPROVED":
                    raise CheckoutError("Already PAID orders require return/refund workflow.")
            elif cur_status in {"SHIPPING", "DELIVERED", "PICKUP_READY"}:
                raise CheckoutError("Order is already past payment capture; use return/refund workflow.")
            elif cur_status in {"EXPIRED", "CANCELLED"}:
                if event_type == "PAYMENT_APPROVED":
                    late_refund_flag = True
            elif cur_status == "RESERVED":
                if event_type == "PAYMENT_APPROVED" and not will_restore:
                    order["status"] = "PAID"
                    order["pg_tx_id"] = pg_tx_id
                    order["paid_at"] = now
                    for it in order.get("items") or []:
                        it["status"] = "PAID"
                else:
                    next_status = "EXPIRED" if event_type == "PAYMENT_APPROVED" else "CANCELLED"
                    late_refund_flag = event_type == "PAYMENT_APPROVED"
                    order["status"] = next_status
                    order["pg_tx_id"] = pg_tx_id
                    order["cancelled_at" if next_status == "CANCELLED" else "expired_at"] = now
                    for it in order.get("items") or []:
                        it["status"] = next_status
                    for v_ref, v_data, qty in variant_reads:
                        stock_map = dict(v_data.get("stock_by_channel") or {})
                        stock_map[channel_id] = int(stock_map.get(channel_id, 0)) + qty
                        txn.update(v_ref, {"stock_by_channel": stock_map})
                    if redemption_ref is not None and redemption_exists:
                        txn.delete(redemption_ref)
                txn.set(order_ref, order)

            result = {
                "event_id": cleaned_event,
                "order_id": order["order_id"],
                "event_type": event_type,
                "order_status": order["status"],
                "late_webhook_requires_refund": late_refund_flag,
                "idempotent_replay": False,
                "processed_at": now,
            }
            txn.create(event_ref, result)
            return result

        return _wh_txn(transaction)

    def expire_stale_reservations(self, *, now_utc: str | None = None) -> list[str]:
        """Release inventory and coupon locks for RESERVED Firestore orders past TTL."""
        from google.cloud import firestore
        from google.cloud.firestore_v1.base_query import FieldFilter

        effective_now = now_utc or _utc_now()
        snaps = (
            self.db.collection("orders")
            .where(filter=FieldFilter("status", "==", "RESERVED"))
            .get()
        )
        expired_ids: list[str] = []
        for snap in snaps:
            doc = snap.to_dict() or {}
            exp = str(doc.get("reservation_expires_at") or "")
            if not exp or exp > effective_now:
                continue
            oid = str(doc["order_id"])
            order_ref = self.db.collection("orders").document(oid)
            transaction = self.db.transaction()

            @firestore.transactional
            def _exp_txn(txn: Any) -> bool:
                o_snap = order_ref.get(transaction=txn)
                if not o_snap.exists:
                    return False
                order = dict(o_snap.to_dict() or {})
                if order.get("status") != "RESERVED":
                    return False
                cur_exp = str(order.get("reservation_expires_at") or "")
                if not cur_exp or cur_exp > effective_now:
                    return False
                channel_id = str(order.get("channel_id") or "own_app")
                variant_reads: list[tuple[Any, dict[str, Any], int]] = []
                for it in order.get("items") or []:
                    v_ref = self.db.collection("variants").document(str(it["variant_id"]))
                    v_snap = v_ref.get(transaction=txn)
                    if v_snap.exists:
                        variant_reads.append((v_ref, dict(v_snap.to_dict() or {}), int(it["quantity"])))
                redemption_ref = None
                redemption_exists = False
                if order.get("coupon_code"):
                    redemption_ref = self.db.collection("coupon_redemptions").document(
                        f"{order['customer_id']}_{order['coupon_code']}"
                    )
                    redemption_exists = redemption_ref.get(transaction=txn).exists

                order["status"] = "EXPIRED"
                order["expired_at"] = effective_now
                for it in order.get("items") or []:
                    it["status"] = "EXPIRED"
                for v_ref, v_data, qty in variant_reads:
                    stock_map = dict(v_data.get("stock_by_channel") or {})
                    stock_map[channel_id] = int(stock_map.get(channel_id, 0)) + qty
                    txn.update(v_ref, {"stock_by_channel": stock_map})
                if redemption_ref is not None and redemption_exists:
                    txn.delete(redemption_ref)
                txn.set(order_ref, order)
                return True

            if _exp_txn(transaction):
                expired_ids.append(oid)
        return expired_ids

    def list_customer_orders(self, customer_id: str) -> list[dict[str, Any]]:
        from google.cloud.firestore_v1.base_query import FieldFilter

        snaps = self.db.collection("orders").where(filter=FieldFilter("customer_id", "==", customer_id)).get()
        orders = [s.to_dict() for s in snaps if s.to_dict()]
        orders.sort(key=lambda o: o.get("created_at", ""), reverse=True)
        return orders

    def get_customer_order(self, customer_id: str, order_id: str) -> dict[str, Any] | None:
        snap = self.db.collection("orders").document(order_id).get()
        if not snap.exists:
            return None
        doc = snap.to_dict() or {}
        if doc.get("customer_id") != customer_id:
            return None
        return doc

    def submit_return_request(
        self,
        *,
        customer_id: str,
        order_id: str,
        order_item_id: str,
        reason: str,
        is_recalled: bool,
        return_quote: dict[str, Any],
        resolution: str = "refund",
        restore_coupon_code: str | None = None,
    ) -> dict[str, Any]:
        """Idempotently persist a customer-scoped return/recall request and unlock restored coupon."""
        from google.cloud import firestore

        doc_id = f"{customer_id}_{order_id}_{order_item_id}"
        req_ref = self.db.collection("return_requests").document(doc_id)
        redemption_ref = (
            self.db.collection("coupon_redemptions").document(f"{customer_id}_{restore_coupon_code}")
            if restore_coupon_code and return_quote.get("coupon_restored")
            else None
        )
        transaction = self.db.transaction()

        @firestore.transactional
        def _return_txn(txn: Any) -> dict[str, Any]:
            snap = req_ref.get(transaction=txn)
            if snap.exists:
                return snap.to_dict() or {}
            red_exists = redemption_ref.get(transaction=txn).exists if redemption_ref is not None else False
            return_id = f"RET-{uuid.uuid4().hex[:10].upper()}"
            now = _utc_now()
            req_status = "RECEIVED" if (is_recalled or reason == "change_of_mind") else "PENDING_INSPECTION"
            coupon_unlocked = False
            if redemption_ref is not None and req_status == "RECEIVED":
                if red_exists:
                    txn.delete(redemption_ref)
                    coupon_unlocked = True
            payload = {
                "return_id": return_id,
                "customer_id": customer_id,
                "order_id": order_id,
                "order_item_id": order_item_id,
                "reason": reason,
                "resolution": resolution,
                "is_recalled": is_recalled,
                "status": req_status,
                "coupon_unlocked": coupon_unlocked,
                "return_quote": return_quote,
                "created_at": now,
            }
            txn.create(req_ref, payload)
            return payload

        return _return_txn(transaction)

    def list_customer_return_requests(self, customer_id: str) -> list[dict[str, Any]]:
        from google.cloud.firestore_v1.base_query import FieldFilter

        snaps = (
            self.db.collection("return_requests")
            .where(filter=FieldFilter("customer_id", "==", customer_id))
            .get()
        )
        items = [s.to_dict() for s in snaps if s.to_dict()]
        items.sort(key=lambda r: r.get("created_at", ""), reverse=True)
        return items
