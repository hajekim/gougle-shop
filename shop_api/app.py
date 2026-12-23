"""FastAPI B2C Commerce REST + Typed SSE Generative UI Shopping Copilot.

Design invariants:
- Deterministic REST endpoints handle cart/quantity/coupon/checkout mutations directly (<50ms).
- `/api/chat/stream` streams Typed SSE events (`text_delta`, `ui_card`, `done`) from Google ADK.
- Server-side HMAC session token strictly injects `customer_id` (BOLA/IDOR impossible).
- Per-IP/session rate limiter (429) and request body size cap (413) protect public Cloud Run.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from shop_agent.adk_agent import run_shopping_turn
from shop_agent.tools import CustomerPolicyStore, ShopToolContext
from shop_core.auth import SessionIdentity, mint_session_token, verify_session_token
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


class SlidingWindowRateLimiter:
    """In-memory per-key sliding-window rate limiter to protect public Cloud Run endpoints."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        bucket = self._hits[key]
        cutoff = now - self.window_seconds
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


class ReturnQuoteRequest(BaseModel):
    order_id: str = Field(..., min_length=4, max_length=64)
    order_item_ids: list[str] = Field(..., min_length=1, max_length=10)
    reason: str = Field(default="change_of_mind", max_length=32)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=600)
    channel_id: str = "own_app"
    postal_code: str = "06134"
    session_id: str = Field(default="default", max_length=64)


def _create_default_repo() -> CommerceRepository:
    backend = os.environ.get("SHOP_BACKEND", "sqlite").strip().lower()
    if backend == "firestore":
        project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        database = os.environ.get("FIRESTORE_DATABASE", "(default)")
        return FirestoreCommerceRepository(project_id=project_id, database=database)
    db_path = os.environ.get("SHOP_SQLITE_PATH", ":memory:")
    repo = SQLiteCommerceRepository(db_path=db_path)
    repo.seed(generate_shop_dataset())
    return repo


def create_app(
    *,
    repo: CommerceRepository | None = None,
    policy_dir: str | Path | None = None,
    chat_rate_limit: int = 20,
) -> FastAPI:
    app = FastAPI(title="GuogleShop B2C Shopping Agent API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    store: CommerceRepository = repo if repo is not None else _create_default_repo()
    policies = CustomerPolicyStore(policy_dir or (REPO_ROOT / "okf_customer_bundle"))
    chat_limiter = SlidingWindowRateLimiter(max_requests=chat_rate_limit, window_seconds=60)

    app.state.repo = store
    app.state.policies = policies

    @app.middleware("http")
    async def body_size_guard(request: Request, call_next: Any) -> Any:
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > MAX_REQUEST_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Request payload too large."})
        return await call_next(request)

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
        return {
            "status": "ok",
            "backend": os.environ.get("SHOP_BACKEND", "sqlite"),
            "live_adk": os.environ.get("GUOGLESHOP_LIVE_MODE", "0") == "1",
        }

    @app.get("/api/catalog/meta")
    def catalog_meta() -> dict[str, Any]:
        return {
            "channels": CHANNELS,
            "demo_customers": DEMO_CUSTOMERS,
            "categories": ["electronics", "living", "beauty"],
        }

    @app.post("/api/auth/guest")
    def create_guest_session() -> dict[str, Any]:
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
        x_shop_session: str | None = Header(default=None),
    ) -> dict[str, Any]:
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
        q: str = "",
        category_l1: str | None = None,
        max_price_krw: int | None = None,
        channel_id: str = "own_app",
        in_stock_only: bool = False,
        limit: int = 24,
    ) -> dict[str, Any]:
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
                auto_capture=True,
            )
        except CheckoutError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"order": order}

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
        rq = calculate_return_refund(
            order=order,
            return_item_ids=req.order_item_ids,
            reason=req.reason,
            is_recalled_sku=is_recalled,
        )
        return {"order_id": req.order_id, "is_recalled": is_recalled, "return_quote": rq.__dict__}

    @app.post("/api/chat/stream")
    async def chat_stream(
        req: ChatRequest,
        request: Request,
        x_shop_session: str | None = Header(default=None),
    ) -> StreamingResponse:
        identity, new_token = _resolve_identity(x_shop_session)
        client_ip = request.client.host if request.client else "unknown"
        rate_key = f"{client_ip}:{identity.actor_id}"
        if not chat_limiter.allow(rate_key):
            raise HTTPException(status_code=429, detail="요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.")

        ctx = ShopToolContext(
            repo=store,
            policy_store=policies,
            identity=identity,
            channel_id=req.channel_id,
            postal_code=req.postal_code,
        )
        turn = await run_shopping_turn(ctx, req.message, session_id=req.session_id)

        async def _event_gen() -> AsyncIterator[str]:
            if new_token:
                yield f"event: session\ndata: {json.dumps({'session_token': new_token, 'actor_id': identity.actor_id}, ensure_ascii=False)}\n\n"
            for line in turn.reply_text.split("\n"):
                yield f"event: text_delta\ndata: {json.dumps({'text': line + chr(10)}, ensure_ascii=False)}\n\n"
            for card in turn.ui_events:
                yield f"event: ui_card\ndata: {json.dumps(card, ensure_ascii=False)}\n\n"
            yield f"event: done\ndata: {json.dumps({'status': 'ok', 'mode': turn.mode}, ensure_ascii=False)}\n\n"

        return StreamingResponse(_event_gen(), media_type="text/event-stream")

    dist_dir = REPO_ROOT / "frontend" / "dist"
    if dist_dir.exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            target = dist_dir / full_path
            if full_path and target.is_file():
                return FileResponse(str(target))
            return FileResponse(str(dist_dir / "index.html"))

    return app


app = create_app()
