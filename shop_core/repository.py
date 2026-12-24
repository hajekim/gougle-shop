"""Dual CommerceRepository: zero-billing SQLite (local/CI) + Cloud Firestore (live 768d vector & ACID)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from shop_core.pricing import CartQuote, quote_cart
from shop_data.generate_catalog import ShopSeedDataset, deterministic_embed_768


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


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
        limit: int = 5,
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
    ) -> dict[str, Any]: ...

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
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        q_vec = np.asarray(deterministic_embed_768(query), dtype=np.float32)
        q_tokens = {t for t in query.lower().replace(",", " ").split() if len(t) >= 2}
        with self._lock:
            clauses = ["1=1"]
            params: list[Any] = []
            if category_l1:
                clauses.append("category_l1 = ?")
                params.append(category_l1.lower())
            if max_price_krw is not None:
                clauses.append("list_price_krw <= ?")
                params.append(int(max_price_krw))
            rows = self._conn.execute(
                f"SELECT * FROM products WHERE {' AND '.join(clauses)}", params
            ).fetchall()

            scored: list[tuple[float, dict[str, Any]]] = []
            target_ch = channel_id or "own_app"
            for r in rows:
                v_list = self._variants_for_sku(r["sku_id"])
                avail_variants = [
                    v for v in v_list if int(v["stock_by_channel"].get(target_ch, 0)) > 0
                ]
                if in_stock_only and not avail_variants:
                    continue
                p_vec = np.asarray(json.loads(r["embedding_json"]), dtype=np.float32)
                cos_sim = float(np.dot(q_vec, p_vec))
                tags = json.loads(r["tags_json"])
                haystack = f"{r['product_name']} {' '.join(tags)} {r['description']}".lower()
                lex_hits = sum(1 for tok in q_tokens if tok in haystack)
                score = cos_sim + 0.15 * lex_hits
                scored.append(
                    (
                        score,
                        {
                            "sku_id": r["sku_id"],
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
                            "relevance_score": round(score, 4),
                        },
                    )
                )
        scored.sort(key=lambda pair: (-pair[0], pair[1]["list_price_krw"]))
        return [item for _, item in scored[:limit]]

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
                    "SELECT variant_id FROM variants WHERE variant_id = ?", (variant_id,)
                ).fetchone()
                if v is None:
                    raise CheckoutError(f"Unknown variant_id: {variant_id}")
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

                # 3. Atomic inventory verification & decrement
                for item in items:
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

                # 5. Mock PG state machine: RESERVED -> PAID (when auto_capture=True)
                status = "PAID" if auto_capture else "RESERVED"
                order_payload = {
                    "order_id": order_id,
                    "customer_id": customer_id,
                    "channel_id": channel_id,
                    "postal_code": postal_code,
                    "status": status,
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
                    coupon_unlocked = cur.rowcount > 0 or True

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

    def search_products(
        self,
        query: str,
        *,
        category_l1: str | None = None,
        max_price_krw: int | None = None,
        channel_id: str | None = None,
        in_stock_only: bool = True,
        limit: int = 5,
        query_vector: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        from google.cloud.firestore_v1.base_query import FieldFilter
        from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
        from google.cloud.firestore_v1.vector import Vector

        col = self.db.collection("products")
        q: Any = col
        if category_l1:
            q = q.where(filter=FieldFilter("category_l1", "==", category_l1.lower()))
        if max_price_krw is not None:
            q = q.where(filter=FieldFilter("list_price_krw", "<=", int(max_price_krw)))

        is_browse = not query.strip() or query.strip() == "구오글"
        if is_browse and query_vector is None:
            snaps = q.limit(max(limit * 2, 24)).get()
        else:
            vec = query_vector
            if vec is None:
                try:
                    from google import genai
                    from google.genai import types

                    embed_location = (
                        os.environ.get("EMBEDDING_LOCATION", "").strip()
                        or "asia-northeast3"
                    )
                    client = genai.Client(vertexai=True, project=self.project_id, location=embed_location)
                    resp = client.models.embed_content(
                        model="gemini-embedding-001",
                        contents=query,
                        config=types.EmbedContentConfig(output_dimensionality=768),
                    )
                    if resp.embeddings:
                        vec = list(resp.embeddings[0].values)
                except Exception as exc:
                    logging.getLogger(__name__).warning("Live embedding fallback to deterministic_embed_768: %s", exc)
                    vec = None
            vec = vec or deterministic_embed_768(query)
            snaps = q.find_nearest(
                vector_field="embedding_768",
                query_vector=Vector(vec),
                distance_measure=DistanceMeasure.COSINE,
                limit=max(limit * 2, 10),
                distance_result_field="vector_distance",
            ).get()

        results: list[dict[str, Any]] = []
        target_ch = channel_id or "own_app"
        for snap in snaps:
            doc = snap.to_dict() or {}
            v_snaps = (
                self.db.collection("variants")
                .where(filter=FieldFilter("sku_id", "==", doc["sku_id"]))
                .get()
            )
            all_v = sorted(
                [vs.to_dict() for vs in v_snaps if vs.to_dict()],
                key=lambda x: (int(x.get("price_krw", 0)), str(x.get("variant_id", ""))),
            )
            avail_v = [v for v in all_v if int((v.get("stock_by_channel") or {}).get(target_ch, 0)) > 0]
            if in_stock_only and not avail_v:
                continue
            doc.pop("embedding_768", None)
            doc["available_variants"] = avail_v
            doc["all_variants"] = all_v
            results.append(doc)
            if len(results) >= limit:
                break
        return results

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
        enriched: list[dict[str, Any]] = []
        for variant_id, qty in sorted(raw_map.items()):
            if int(qty) <= 0:
                continue
            v_snap = self.db.collection("variants").document(variant_id).get()
            if not v_snap.exists:
                continue
            v = v_snap.to_dict() or {}
            p_snap = self.db.collection("products").document(v["sku_id"]).get()
            p = p_snap.to_dict() or {} if p_snap.exists else {}
            enriched.append(
                {
                    "variant_id": variant_id,
                    "sku_id": v["sku_id"],
                    "product_name": p.get("product_name", v["sku_id"]),
                    "option_name": v["option_name"],
                    "category_l1": p.get("category_l1", "living"),
                    "quantity": int(qty),
                    "unit_price_krw": int(v["price_krw"]),
                    "price_version": int(v.get("price_version", 1)),
                    "stock_by_channel": v.get("stock_by_channel", {}),
                }
            )
        return enriched

    def upsert_cart_item(self, actor_id: str, variant_id: str, quantity: int) -> list[dict[str, Any]]:
        v_snap = self.db.collection("variants").document(variant_id).get()
        if not v_snap.exists:
            raise CheckoutError(f"Unknown variant_id: {variant_id}")
        cart_ref = self.db.collection("carts").document(actor_id)
        snap = cart_ref.get()
        items: dict[str, int] = dict((snap.to_dict() or {}).get("items", {})) if snap.exists else {}
        if quantity <= 0:
            items.pop(variant_id, None)
        else:
            items[variant_id] = int(quantity)
        cart_ref.set({"items": items, "updated_at": _utc_now()})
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
