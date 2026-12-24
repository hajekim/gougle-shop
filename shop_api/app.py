"""FastAPI B2C Commerce REST + Typed SSE Generative UI Shopping Copilot.

Design invariants:
- Deterministic REST endpoints handle cart/quantity/coupon/checkout mutations directly (<50ms).
- `/api/chat/stream` streams Typed SSE events (`tool_status`, `ui_card`, `text_delta`, `done`) from LangGraph.
- Server-side HMAC session token strictly injects `customer_id` (BOLA/IDOR impossible).
- Per-IP/session rate limiter (429) and request body size cap (413) protect public Cloud Run.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from shop_agent.graph_agent import (
    resolve_fast_model_id,
    resolve_model_id,
    resolve_routing_mode,
    resolve_vertex_location,
    stream_shopping_turn,
)
from shop_agent.tools import CustomerPolicyStore, ShopToolContext
from shop_core.auth import (
    SessionIdentity,
    mint_session_token,
    validate_session_secret_for_runtime,
    verify_pg_webhook_signature,
    verify_session_token,
)
from shop_core.pricing import calculate_return_refund
from shop_core.repository import (
    CheckoutError,
    CommerceRepository,
    FirestoreCommerceRepository,
    SQLiteCommerceRepository,
)
from shop_data.generate_catalog import CHANNELS, DEMO_CUSTOMERS, generate_shop_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_REQUEST_BYTES = 32_768
DEFAULT_RATE_LIMIT_PER_MIN = 20


class BodySizeLimitMiddleware:
    """ASGI middleware enforcing MAX_REQUEST_BYTES on both Content-Length and chunked streams."""

    def __init__(self, app: Any, max_bytes: int = MAX_REQUEST_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers") or []}
        cl_raw = headers.get(b"content-length")
        if cl_raw is not None:
            try:
                if int(cl_raw.decode("ascii")) > self.max_bytes:
                    resp = JSONResponse(status_code=413, content={"detail": "Request payload too large."})
                    await resp(scope, receive, send)
                    return
            except ValueError:
                pass

        if scope.get("method", "GET").upper() not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        total = 0
        disconnected = False
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                disconnected = True
                break
            body = message.get("body", b"")
            if body:
                total += len(body)
                if total > self.max_bytes:
                    resp = JSONResponse(status_code=413, content={"detail": "Request payload too large."})
                    await resp(scope, receive, send)
                    return
                chunks.append(body)
            if not message.get("more_body", False):
                break
        if disconnected:
            return

        buffered = b"".join(chunks)
        sent = False

        async def _replay_receive() -> dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return await receive()

        await self.app(scope, _replay_receive, send)


def _extract_client_ip(request: Request) -> str:
    # Direct Cloud Run appends client IP at rightmost hop (1); behind Cloud External LB it appends <client>,<lb> (2).
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        hops = [h.strip() for h in xff.split(",") if h.strip()]
        if hops:
            raw_hops = os.environ.get("TRUSTED_PROXY_HOPS", "1").strip()
            trusted_hops = max(1, int(raw_hops)) if raw_hops.isdigit() else 1
            return hops[-min(len(hops), trusted_hops)]
    return request.client.host if request.client else "unknown"


def _resolve_rate_limit(override: int | None) -> int:
    if override is not None:
        return max(1, int(override))
    raw = os.environ.get("RATE_LIMIT_PER_MIN", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return DEFAULT_RATE_LIMIT_PER_MIN


class SlidingWindowRateLimiter:
    """Thread-safe bounded in-memory per-key sliding-window rate limiter with stale-key eviction."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60, max_keys: int = 4096) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def _evict_expired(self, cutoff: float) -> None:
        stale = [k for k, q in self._hits.items() if not q or q[-1] < cutoff]
        for k in stale:
            del self._hits[k]
        while len(self._hits) >= self.max_keys:
            oldest_key = next(iter(self._hits))
            del self._hits[oldest_key]

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._hits) >= self.max_keys and key not in self._hits:
                self._evict_expired(cutoff)
            bucket = self._hits[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                return False
            bucket.append(now)
            return True


class LoginRequest(BaseModel):
    customer_id: str = Field(..., min_length=3, max_length=32)
    merge_guest_cart: bool = True


class CartItemRequest(BaseModel):
    variant_id: str = Field(..., min_length=3, max_length=64)
    quantity: int = Field(..., ge=0, le=20)
    channel_id: str = "own_app"
    postal_code: str = "06134"
    coupon_code: str | None = None


class CheckoutRequest(BaseModel):
    expected_cart_hash: str = Field(..., min_length=8, max_length=64)
    idempotency_key: str = Field(..., min_length=4, max_length=128)
    channel_id: str = "own_app"
    postal_code: str = "06134"
    coupon_code: str | None = None
    auto_capture: bool = True
    reservation_ttl_seconds: int = Field(default=900, ge=10, le=3600)


class PgWebhookRequest(BaseModel):
    event_id: str = Field(..., min_length=4, max_length=128)
    order_id: str = Field(..., min_length=4, max_length=64)
    event_type: Literal["PAYMENT_APPROVED", "PAYMENT_FAILED", "PAYMENT_CANCELLED"]
    pg_tx_id: str = Field(..., min_length=3, max_length=128)
    amount_krw: int = Field(..., ge=0)


class DemoPgActionRequest(BaseModel):
    order_id: str = Field(..., min_length=4, max_length=64)
    action: Literal["approve", "cancel"] = "approve"


class ReturnQuoteRequest(BaseModel):
    order_id: str = Field(..., min_length=4, max_length=64)
    order_item_ids: list[str] = Field(..., min_length=1, max_length=10)
    reason: str = Field(default="change_of_mind", max_length=32)


class ReturnSubmitRequest(BaseModel):
    order_id: str = Field(..., min_length=4, max_length=64)
    order_item_id: str = Field(..., min_length=3, max_length=64)
    reason: Literal["change_of_mind", "recall", "defective", "wrong_item"] = "recall"
    resolution: Literal["refund", "exchange"] = "refund"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=600)
    channel_id: str = "own_app"
    postal_code: str = "06134"
    session_id: str = Field(default="default", max_length=64)


def _create_default_repo() -> CommerceRepository:
    backend = (os.environ.get("SHOP_BACKEND", "").strip() or "sqlite").lower()
    if backend == "firestore":
        project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
        database = os.environ.get("FIRESTORE_DATABASE", "").strip() or "(default)"
        return FirestoreCommerceRepository(project_id=project_id, database=database)
    db_path = os.environ.get("SHOP_SQLITE_PATH", "").strip() or ":memory:"
    repo = SQLiteCommerceRepository(db_path=db_path)
    if db_path == ":memory:" or not repo.has_products():
        repo.seed(generate_shop_dataset())
    return repo


def create_app(
    *,
    repo: CommerceRepository | None = None,
    policy_dir: str | Path | None = None,
    chat_rate_limit: int | None = None,
) -> FastAPI:
    backend = (os.environ.get("SHOP_BACKEND", "").strip() or "sqlite").lower()
    live_mode = os.environ.get("GUOGLESHOP_LIVE_MODE", "0").strip() == "1"
    validate_session_secret_for_runtime(backend=backend, live_mode=live_mode)

    app = FastAPI(title="GuogleShop B2C Shopping Agent API", version="0.3.0")
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_REQUEST_BYTES)
    cors_raw = os.environ.get("CORS_ALLOW_ORIGINS", "").strip()
    if cors_raw:
        allowed_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-Shop-Session", "X-PG-Signature", "X-Ops-Timestamp"],
        )

    store: CommerceRepository = repo if repo is not None else _create_default_repo()
    policies = CustomerPolicyStore(policy_dir or (REPO_ROOT / "okf_customer_bundle"))
    effective_limit = _resolve_rate_limit(chat_rate_limit)
    ip_limiter = SlidingWindowRateLimiter(max_requests=effective_limit, window_seconds=60)
    session_limiter = SlidingWindowRateLimiter(max_requests=effective_limit, window_seconds=60)
    browse_ip_limiter = SlidingWindowRateLimiter(max_requests=max(60, effective_limit * 3), window_seconds=60)
    auth_ip_limiter = SlidingWindowRateLimiter(max_requests=max(30, effective_limit * 2), window_seconds=60)

    app.state.repo = store
    app.state.policies = policies

    def _resolve_identity(x_shop_session: str | None) -> tuple[SessionIdentity, str | None]:
        if x_shop_session:
            try:
                return verify_session_token(x_shop_session), None
            except ValueError as exc:
                raise HTTPException(status_code=401, detail=str(exc)) from exc
        guest_id = f"anon_{uuid.uuid4().hex[:10]}"
        token = mint_session_token(guest_id, is_authenticated=False, membership_tier="guest")
        return SessionIdentity(actor_id=guest_id, is_authenticated=False, membership_tier="guest"), token

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        active_backend = os.environ.get("SHOP_BACKEND", "").strip() or "sqlite"
        persist_sessions = (
            os.environ.get("GUOGLESHOP_PERSIST_SESSIONS", "1").strip() != "0"
            and (active_backend == "firestore" or hasattr(store, "db"))
        )
        return {
            "status": "ok",
            "runtime": "langgraph",
            "backend": active_backend,
            "live_agent": os.environ.get("GUOGLESHOP_LIVE_MODE", "0").strip() == "1",
            "routing_mode": resolve_routing_mode(),
            "model": resolve_model_id(),
            "fast_model": resolve_fast_model_id(),
            "vertex_location": resolve_vertex_location(),
            "embedding_location": os.environ.get("EMBEDDING_LOCATION", "").strip() or "asia-northeast3",
            "search_mode": "hybrid_rrf",
            "streaming_mode": "sse_realtime",
            "session_store": "firestore_checkpoint" if persist_sessions else "memory_checkpoint",
        }

    @app.get("/api/catalog/meta")
    def catalog_meta() -> dict[str, Any]:
        return {
            "channels": CHANNELS,
            "demo_customers": DEMO_CUSTOMERS,
            "categories": ["electronics", "living", "beauty"],
        }

    @app.post("/api/auth/guest")
    def create_guest_session(request: Request) -> dict[str, Any]:
        if not auth_ip_limiter.allow(_extract_client_ip(request)):
            raise HTTPException(status_code=429, detail="요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.")
        guest_id = f"anon_{uuid.uuid4().hex[:10]}"
        token = mint_session_token(guest_id, is_authenticated=False, membership_tier="guest")
        return {
            "session_token": token,
            "actor_id": guest_id,
            "is_authenticated": False,
            "membership_tier": "guest",
            "default_postal_code": "06134",
        }

    @app.post("/api/auth/login")
    def login_demo_customer(
        req: LoginRequest,
        request: Request,
        x_shop_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if not auth_ip_limiter.allow(_extract_client_ip(request)):
            raise HTTPException(status_code=429, detail="요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.")
        cust = store.get_customer(req.customer_id.strip())
        if cust is None:
            raise HTTPException(status_code=404, detail="Customer not found.")
        merged_count = 0
        if req.merge_guest_cart and x_shop_session:
            try:
                prev = verify_session_token(x_shop_session)
                if not prev.is_authenticated and prev.actor_id.startswith("anon_"):
                    merged = store.merge_guest_cart(prev.actor_id, cust["customer_id"])
                    merged_count = len(merged)
            except ValueError as exc:
                logging.getLogger(__name__).warning("Ignoring invalid guest session during login merge: %s", exc)
        token = mint_session_token(
            cust["customer_id"],
            is_authenticated=True,
            membership_tier=cust["membership_tier"],
        )
        return {
            "session_token": token,
            "actor_id": cust["customer_id"],
            "display_name": cust["display_name"],
            "is_authenticated": True,
            "membership_tier": cust["membership_tier"],
            "default_postal_code": cust["default_postal_code"],
            "merged_cart_lines": merged_count,
        }

    @app.get("/api/products")
    def list_products(
        request: Request,
        q: str = "",
        category_l1: str | None = None,
        max_price_krw: int | None = None,
        channel_id: str = "own_app",
        in_stock_only: bool = False,
        limit: int = 24,
    ) -> dict[str, Any]:
        if not browse_ip_limiter.allow(_extract_client_ip(request)):
            raise HTTPException(status_code=429, detail="상품 검색 요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.")
        items = store.search_products(
            q or "구오글",
            category_l1=category_l1 or None,
            max_price_krw=max_price_krw,
            channel_id=channel_id,
            in_stock_only=in_stock_only,
            limit=max(1, min(limit, 60)),
        )
        return {"channel_id": channel_id, "count": len(items), "products": items}

    @app.get("/api/products/{sku_id}")
    def get_product(sku_id: str) -> dict[str, Any]:
        detail = store.get_product_detail(sku_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Product not found.")
        return detail

    @app.get("/api/products/{sku_id}/reviews")
    def get_reviews(sku_id: str, verified_only: bool = False) -> dict[str, Any]:
        return {"sku_id": sku_id, "reviews": store.get_product_reviews(sku_id, verified_only=verified_only)}

    @app.get("/api/cart")
    def get_cart(
        channel_id: str = "own_app",
        postal_code: str = "06134",
        coupon_code: str | None = None,
        x_shop_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        identity, new_token = _resolve_identity(x_shop_session)
        items, q = store.quote_actor_cart(
            identity.actor_id,
            membership_tier=identity.membership_tier,
            channel_id=channel_id,
            postal_code=postal_code,
            coupon_code=coupon_code or None,
        )
        coupons = store.list_available_coupons(identity.actor_id) if identity.is_authenticated else []
        return {
            "session_token": new_token,
            "actor_id": identity.actor_id,
            "is_authenticated": identity.is_authenticated,
            "membership_tier": identity.membership_tier,
            "items": items,
            "available_coupons": coupons,
            "quote": q.__dict__,
        }

    @app.post("/api/cart/items")
    def upsert_cart(
        req: CartItemRequest,
        x_shop_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        identity, new_token = _resolve_identity(x_shop_session)
        try:
            store.upsert_cart_item(identity.actor_id, req.variant_id, req.quantity)
        except CheckoutError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        items, q = store.quote_actor_cart(
            identity.actor_id,
            membership_tier=identity.membership_tier,
            channel_id=req.channel_id,
            postal_code=req.postal_code,
            coupon_code=req.coupon_code,
        )
        return {
            "session_token": new_token,
            "actor_id": identity.actor_id,
            "items": items,
            "quote": q.__dict__,
        }

    @app.post("/api/checkout")
    def checkout(
        req: CheckoutRequest,
        x_shop_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        identity, _ = _resolve_identity(x_shop_session)
        if not identity.is_authenticated:
            raise HTTPException(status_code=401, detail="결제는 로그인 후 진행할 수 있습니다.")
        try:
            order = store.checkout_cart(
                customer_id=identity.actor_id,
                membership_tier=identity.membership_tier,
                expected_cart_hash=req.expected_cart_hash,
                idempotency_key=req.idempotency_key,
                channel_id=req.channel_id,
                postal_code=req.postal_code,
                coupon_code=req.coupon_code,
                auto_capture=req.auto_capture,
                reservation_ttl_seconds=req.reservation_ttl_seconds,
            )
        except CheckoutError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"order": order}

    @app.post("/api/payments/webhook")
    async def pg_webhook(
        request: Request,
        x_pg_signature: str | None = Header(default=None),
    ) -> dict[str, Any]:
        raw_body = await request.body()
        if not verify_pg_webhook_signature(raw_body, x_pg_signature or ""):
            raise HTTPException(status_code=401, detail="Invalid PG webhook signature.")
        try:
            payload = PgWebhookRequest.model_validate_json(raw_body)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Malformed PG webhook payload: {exc}") from exc
        try:
            result = store.apply_pg_webhook_event(
                event_id=payload.event_id,
                order_id=payload.order_id,
                event_type=payload.event_type,
                pg_tx_id=payload.pg_tx_id,
                amount_krw=payload.amount_krw,
            )
        except CheckoutError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"webhook_result": result}

    @app.post("/api/payments/demo-complete")
    def demo_pg_complete(
        req: DemoPgActionRequest,
        x_shop_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        active_backend = (os.environ.get("SHOP_BACKEND", "").strip() or "sqlite").lower()
        allow_demo = os.environ.get("ALLOW_DEMO_PG_APPROVAL", "").strip() == "1"
        if active_backend == "firestore" and not allow_demo:
            raise HTTPException(
                status_code=403,
                detail="Demo PG self-approval is disabled in live backend; use signed /api/payments/webhook.",
            )
        identity, _ = _resolve_identity(x_shop_session)
        if not identity.is_authenticated:
            raise HTTPException(status_code=401, detail="로그인 후 결제 승인을 진행할 수 있습니다.")
        order = store.get_customer_order(identity.actor_id, req.order_id)
        if order is None:
            raise HTTPException(status_code=404, detail="Order not found for current customer.")
        event_type = "PAYMENT_APPROVED" if req.action == "approve" else "PAYMENT_CANCELLED"
        body_dict = {
            "event_id": f"EVT-{uuid.uuid4().hex[:10].upper()}",
            "order_id": order["order_id"],
            "event_type": event_type,
            "pg_tx_id": f"PG-{uuid.uuid4().hex[:10].upper()}",
            "amount_krw": int(order["final_paid_krw"]),
        }
        try:
            result = store.apply_pg_webhook_event(**body_dict)
        except CheckoutError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        updated = store.get_customer_order(identity.actor_id, req.order_id)
        return {"webhook_result": result, "order": updated}

    @app.post("/api/ops/expire-reservations")
    async def ops_expire_reservations(
        request: Request,
        x_pg_signature: str | None = Header(default=None),
        x_ops_timestamp: str | None = Header(default=None),
    ) -> dict[str, Any]:
        active_backend = (os.environ.get("SHOP_BACKEND", "").strip() or "sqlite").lower()
        raw_body = await request.body()
        ops_secret = os.environ.get("OPS_ADMIN_SECRET", "").strip() or None
        if x_ops_timestamp is not None:
            try:
                ts_int = int(x_ops_timestamp.strip())
            except ValueError as exc:
                raise HTTPException(status_code=401, detail="Invalid X-Ops-Timestamp header.") from exc
            if abs(int(time.time()) - ts_int) > 300:
                raise HTTPException(status_code=401, detail="Expired X-Ops-Timestamp window.")
            signed_payload = f"{ts_int}.".encode("ascii") + raw_body
            if not verify_pg_webhook_signature(signed_payload, x_pg_signature or "", secret=ops_secret):
                raise HTTPException(status_code=401, detail="Invalid ops HMAC signature.")
        elif active_backend == "firestore":
            raise HTTPException(status_code=401, detail="X-Ops-Timestamp header is required in live backend.")
        elif not verify_pg_webhook_signature(raw_body, x_pg_signature or "", secret=ops_secret):
            raise HTTPException(status_code=401, detail="Invalid ops HMAC signature.")
        expired_ids = store.expire_stale_reservations()
        return {"expired_order_ids": expired_ids, "expired_count": len(expired_ids)}

    @app.get("/api/orders")
    def list_orders(x_shop_session: str | None = Header(default=None)) -> dict[str, Any]:
        identity, _ = _resolve_identity(x_shop_session)
        if not identity.is_authenticated:
            raise HTTPException(status_code=401, detail="로그인 후 주문 내역을 조회할 수 있습니다.")
        return {"customer_id": identity.actor_id, "orders": store.list_customer_orders(identity.actor_id)}

    @app.get("/api/orders/{order_id}")
    def get_order(order_id: str, x_shop_session: str | None = Header(default=None)) -> dict[str, Any]:
        identity, _ = _resolve_identity(x_shop_session)
        if not identity.is_authenticated:
            raise HTTPException(status_code=401, detail="로그인 후 주문 내역을 조회할 수 있습니다.")
        order = store.get_customer_order(identity.actor_id, order_id)
        if order is None:
            raise HTTPException(status_code=404, detail="Order not found for current customer.")
        return {"order": order}

    def _enrich_order_items(order: dict[str, Any]) -> dict[str, Any]:
        enriched = []
        for it in order.get("items", []):
            if it.get("category_l1"):
                enriched.append(it)
            else:
                d = store.get_product_detail(it["sku_id"])
                enriched.append({**it, "category_l1": (d or {}).get("category_l1", "")})
        return {**order, "items": enriched}

    @app.post("/api/returns/quote")
    def quote_return(
        req: ReturnQuoteRequest,
        x_shop_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        identity, _ = _resolve_identity(x_shop_session)
        if not identity.is_authenticated:
            raise HTTPException(status_code=401, detail="로그인 후 반품 견적을 조회할 수 있습니다.")
        order = store.get_customer_order(identity.actor_id, req.order_id)
        if order is None:
            raise HTTPException(status_code=404, detail="Order not found for current customer.")
        selected = [i for i in order.get("items", []) if i["order_item_id"] in set(req.order_item_ids)]
        if not selected:
            raise HTTPException(status_code=400, detail="No matching order_item_ids found.")
        is_recalled = any(
            bool((store.get_product_detail(i["sku_id"]) or {}).get("is_recalled")) for i in selected
        )
        used_coupon = (
            store.get_coupon(str(order["coupon_code"]))
            if order.get("coupon_code")
            else None
        )
        prior_returns = [
            r for r in store.list_customer_return_requests(identity.actor_id)
            if r.get("order_id") == req.order_id and r.get("order_item_id") not in set(req.order_item_ids)
        ]
        prior_item_ids = [str(r["order_item_id"]) for r in prior_returns]
        prior_ship_deducted = sum(
            int((r.get("return_quote") or {}).get("return_shipping_deduction_krw", 0)) for r in prior_returns
        )
        prior_initial_clawed = any(
            bool((r.get("return_quote") or {}).get("initial_shipping_clawed_back", False))
            for r in prior_returns
        )
        prior_coupon_clawed = sum(
            int((r.get("return_quote") or {}).get("coupon_clawed_back_krw", 0)) for r in prior_returns
        )
        prior_refunded = sum(
            int((r.get("return_quote") or {}).get("net_refund_krw", 0)) for r in prior_returns
        )
        rq = calculate_return_refund(
            order=_enrich_order_items(order),
            return_item_ids=req.order_item_ids,
            reason=req.reason,
            is_recalled_sku=is_recalled,
            coupon=used_coupon,
            prior_returned_item_ids=prior_item_ids,
            prior_shipping_deducted_krw=prior_ship_deducted,
            prior_initial_shipping_clawed_back=prior_initial_clawed,
            prior_coupon_clawed_back_krw=prior_coupon_clawed,
            prior_refunded_krw=prior_refunded,
        )
        return {"order_id": req.order_id, "is_recalled": is_recalled, "return_quote": rq.__dict__}

    @app.post("/api/returns/request")
    def submit_return(
        req: ReturnSubmitRequest,
        x_shop_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
        identity, _ = _resolve_identity(x_shop_session)
        if not identity.is_authenticated:
            raise HTTPException(status_code=401, detail="로그인 후 반품·리콜 접수를 진행할 수 있습니다.")
        order = store.get_customer_order(identity.actor_id, req.order_id)
        if order is None:
            raise HTTPException(status_code=404, detail="Order not found for current customer.")
        if str(order.get("status", "")).upper() not in {"PAID", "DELIVERED"}:
            raise HTTPException(status_code=400, detail="배송 완료 또는 결제 확정 주문만 반품·리콜 접수가 가능합니다.")
        target = next(
            (i for i in order.get("items", []) if i["order_item_id"] == req.order_item_id),
            None,
        )
        if target is None:
            raise HTTPException(status_code=400, detail="No matching order_item_id found.")
        is_recalled = bool((store.get_product_detail(target["sku_id"]) or {}).get("is_recalled"))
        effective_reason = "recall" if is_recalled else ("change_of_mind" if req.reason == "recall" else req.reason)
        used_coupon = (
            store.get_coupon(str(order["coupon_code"]))
            if order.get("coupon_code")
            else None
        )
        prior_returns = [
            r for r in store.list_customer_return_requests(identity.actor_id)
            if r.get("order_id") == req.order_id and r.get("order_item_id") != req.order_item_id
        ]
        prior_item_ids = [str(r["order_item_id"]) for r in prior_returns]
        prior_ship_deducted = sum(
            int((r.get("return_quote") or {}).get("return_shipping_deduction_krw", 0)) for r in prior_returns
        )
        prior_initial_clawed = any(
            bool((r.get("return_quote") or {}).get("initial_shipping_clawed_back", False))
            for r in prior_returns
        )
        prior_coupon_clawed = sum(
            int((r.get("return_quote") or {}).get("coupon_clawed_back_krw", 0)) for r in prior_returns
        )
        prior_refunded = sum(
            int((r.get("return_quote") or {}).get("net_refund_krw", 0)) for r in prior_returns
        )
        rq = calculate_return_refund(
            order=_enrich_order_items(order),
            return_item_ids=[req.order_item_id],
            reason=effective_reason,
            is_recalled_sku=is_recalled,
            coupon=used_coupon,
            prior_returned_item_ids=prior_item_ids,
            prior_shipping_deducted_krw=prior_ship_deducted,
            prior_initial_shipping_clawed_back=prior_initial_clawed,
            prior_coupon_clawed_back_krw=prior_coupon_clawed,
            prior_refunded_krw=prior_refunded,
        )
        record = store.submit_return_request(
            customer_id=identity.actor_id,
            order_id=req.order_id,
            order_item_id=req.order_item_id,
            reason=effective_reason,
            resolution=req.resolution,
            is_recalled=is_recalled,
            return_quote=rq.__dict__,
            restore_coupon_code=str(order["coupon_code"]) if order.get("coupon_code") else None,
        )
        return {"return_request": record}

    @app.get("/api/returns")
    def list_returns(x_shop_session: str | None = Header(default=None)) -> dict[str, Any]:
        identity, _ = _resolve_identity(x_shop_session)
        if not identity.is_authenticated:
            raise HTTPException(status_code=401, detail="로그인 후 접수 내역을 조회할 수 있습니다.")
        return {
            "customer_id": identity.actor_id,
            "return_requests": store.list_customer_return_requests(identity.actor_id),
        }

    @app.post("/api/chat/stream")
    async def chat_stream(
        req: ChatRequest,
        request: Request,
        x_shop_session: str | None = Header(default=None),
    ) -> StreamingResponse:
        identity, new_token = _resolve_identity(x_shop_session)
        client_ip = _extract_client_ip(request)
        if not ip_limiter.allow(client_ip) or not session_limiter.allow(identity.actor_id):
            raise HTTPException(status_code=429, detail="요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.")

        ctx = ShopToolContext(
            repo=store,
            policy_store=policies,
            identity=identity,
            channel_id=req.channel_id,
            postal_code=req.postal_code,
        )

        allow_det_fallback = (
            os.environ.get("ALLOW_DETERMINISTIC_FALLBACK", "0" if (backend == "firestore" or live_mode) else "1").strip()
            == "1"
        )

        async def _event_gen() -> AsyncIterator[str]:
            if new_token:
                yield f"event: session\ndata: {json.dumps({'session_token': new_token, 'actor_id': identity.actor_id}, ensure_ascii=False)}\n\n"
            try:
                async for ev in stream_shopping_turn(
                    ctx,
                    req.message,
                    session_id=req.session_id,
                    allow_fallback=allow_det_fallback,
                ):
                    ev_name = ev["event"]
                    ev_data = ev["data"]
                    if ev_name == "done":
                        wire_done = {
                            "status": ev_data.get("status", "ok"),
                            "runtime": ev_data.get("runtime", "langgraph"),
                            "mode": ev_data.get("mode", "deterministic_local"),
                            "route_tier": ev_data.get("route_tier", "complex_cs_or_security"),
                            "routed_model": ev_data.get("routed_model", ""),
                            "session_store": ev_data.get("session_store", "memory_checkpoint"),
                            "first_feedback_ms": ev_data.get("first_feedback_ms", 0.0),
                            "ttft_ms": ev_data.get("ttft_ms", 0.0),
                            "total_ms": ev_data.get("total_ms", 0.0),
                        }
                        yield f"event: done\ndata: {json.dumps(wire_done, ensure_ascii=False)}\n\n"
                    else:
                        yield f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
            except Exception as exc:
                logging.getLogger(__name__).exception("Streaming error during chat turn: %s", exc)
                yield f"event: error\ndata: {json.dumps({'detail': '응답 생성 중 일시적인 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.'}, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    dist_dir = REPO_ROOT / "frontend" / "dist"
    if dist_dir.exists():
        resolved_dist = dist_dir.resolve()
        assets_dir = resolved_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/") or full_path == "api":
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            if full_path:
                target = (resolved_dist / full_path).resolve()
                if target.is_relative_to(resolved_dist) and target.is_file():
                    return FileResponse(str(target))
            return FileResponse(str(resolved_dist / "index.html"))

    return app


app = create_app()
