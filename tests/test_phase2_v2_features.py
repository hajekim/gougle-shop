"""Tests for v2 B2C features: B2E->B2C projection, Hybrid RRF, PG webhook TTL state machine, and retail tools."""

from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient

from shop_agent.adk_agent import reset_adk_sessions
from shop_agent.tools import CustomerPolicyStore, ShopToolContext, build_adk_tools
from shop_api.app import REPO_ROOT, create_app
from shop_core.auth import SessionIdentity, sign_pg_webhook_payload
from shop_core.repository import SQLiteCommerceRepository
from shop_core.search import QueryEmbeddingCache, normalize_korean_tokens, rrf_fuse
from shop_data.generate_catalog import generate_shop_dataset
from shop_data.projection import (
    B2E_CONFIDENTIAL_FIELDS,
    ProjectionLeakError,
    project_b2e_catalog_snapshot,
    project_b2e_product_to_b2c,
    project_b2e_recall_bulletin,
    synthesize_b2e_ledger_row,
)


def _seeded_repo() -> SQLiteCommerceRepository:
    repo = SQLiteCommerceRepository(":memory:")
    repo.seed(generate_shop_dataset())
    return repo


def test_b2e_to_b2c_projection_strips_confidential_fields_and_blocks_leaks() -> None:
    ds = generate_shop_dataset()
    b2e_rows = [synthesize_b2e_ledger_row(p) for p in ds.products]
    projected, report = project_b2e_catalog_snapshot(b2e_rows)

    assert report.projected_count == 60
    assert report.zero_leak_verified is True
    assert report.stripped_field_occurrences == 60 * 5
    assert report.recalled_sku_count == 1
    assert len(report.snapshot_sha256) == 64
    for pub in projected:
        assert not (set(pub.keys()) & B2E_CONFIDENTIAL_FIELDS)

    poisoned = dict(b2e_rows[0])
    poisoned["description"] = "내부 매입 원가 및 SUP-OEM-01 정산 보류 상품"
    with pytest.raises(ProjectionLeakError):
        project_b2e_product_to_b2c(poisoned)

    clean_notice = project_b2e_recall_bulletin(
        {
            "sku_id": "SKU-ELEC-001",
            "policy_ref": "policies/recall-elec-001-customer-notice.md",
            "internal_supplier_note": "SUP-OEM-01 정산 보류",
            "customer_guidance": "반품 배송비 0원으로 무상 교환 또는 전액 환불 접수 가능합니다.",
        }
    )
    assert clean_notice["return_shipping_fee_krw"] == 0
    assert clean_notice["coupon_auto_restore"] is True

    with pytest.raises(ProjectionLeakError):
        project_b2e_recall_bulletin(
            {
                "sku_id": "SKU-ELEC-001",
                "policy_ref": "policies/recall-elec-001-customer-notice.md",
                "customer_guidance": "SUP-OEM-01 정산 보류로 인해 교환 진행",
            }
        )


def test_korean_hybrid_rrf_search_and_embedding_cache() -> None:
    repo = _seeded_repo()
    try:
        skus, core, syns = normalize_korean_tokens("집들이 선물로 SKU-LIV-005 히노끼 디퓨저 추천")
        assert skus == ["SKU-LIV-005"]
        assert "집들이" in core
        assert "캔들" in syns

        exact_hits = repo.search_products("SKU-ELEC-005 핸디 청소기", search_mode="hybrid_rrf", limit=3)
        assert exact_hits and exact_hits[0]["sku_id"] == "SKU-ELEC-005"

        budget_hits = repo.search_products(
            "집들이 선물", max_price_krw=50_000, gift_wrapping_only=True, search_mode="hybrid_rrf", limit=4
        )
        assert budget_hits
        assert all(p["list_price_krw"] <= 50_000 and p["gift_wrapping_available"] for p in budget_hits)

        fused = rrf_fuse(
            lexical_ranking=["SKU-A", "SKU-B"],
            vector_ranking=["SKU-B", "SKU-C"],
            exact_sku_ids=["SKU-A"],
        )
        assert fused[0][0] == "SKU-A"

        cache = QueryEmbeddingCache(max_size=16, ttl_seconds=60.0)
        assert cache.get("k1") is None
        cache.set("k1", [0.1, 0.2])
        assert cache.get("k1") == [0.1, 0.2]
        assert cache.hits == 1 and cache.misses == 1
    finally:
        repo.close()


def test_pg_async_webhook_state_machine_signature_idempotency_and_ttl_expiry() -> None:
    repo = _seeded_repo()
    app = create_app(repo=repo, chat_rate_limit=50)
    client = TestClient(app)

    login = client.post("/api/auth/login", json={"customer_id": "CUST-0004"})
    assert login.status_code == 200
    headers = {"X-Shop-Session": login.json()["session_token"]}

    v_before = next(v for v in repo.get_product_detail("SKU-LIV-003")["variants"] if v["variant_id"] == "SKU-LIV-003-IVR")
    stock_before = int(v_before["stock_by_channel"]["own_app"])

    cart = client.post(
        "/api/cart/items",
        headers=headers,
        json={"variant_id": "SKU-LIV-003-IVR", "quantity": 1, "channel_id": "own_app"},
    ).json()
    res_checkout = client.post(
        "/api/checkout",
        headers=headers,
        json={
            "expected_cart_hash": cart["quote"]["cart_hash"],
            "idempotency_key": "pg-reserve-001",
            "channel_id": "own_app",
            "coupon_code": cart["quote"]["coupon_code"],
            "auto_capture": False,
            "reservation_ttl_seconds": 60,
        },
    )
    assert res_checkout.status_code == 200
    order = res_checkout.json()["order"]
    assert order["status"] == "RESERVED"
    assert order["payment_session_id"].startswith("PGS-")
    assert order["reservation_expires_at"]

    v_mid = next(v for v in repo.get_product_detail("SKU-LIV-003")["variants"] if v["variant_id"] == "SKU-LIV-003-IVR")
    assert int(v_mid["stock_by_channel"]["own_app"]) == stock_before - 1

    # 1. Forged signature -> 401
    wh_body = json.dumps(
        {
            "event_id": "EVT-APPROVE-001",
            "order_id": order["order_id"],
            "event_type": "PAYMENT_APPROVED",
            "pg_tx_id": "PG-TX-1001",
            "amount_krw": order["final_paid_krw"],
        },
        separators=(",", ":"),
    ).encode("utf-8")
    bad_sig = client.post(
        "/api/payments/webhook",
        content=wh_body,
        headers={"Content-Type": "application/json", "X-PG-Signature": "deadbeef"},
    )
    assert bad_sig.status_code == 401

    # 2. Tampered amount -> 409
    tampered_body = json.dumps(
        {
            "event_id": "EVT-TAMPER-001",
            "order_id": order["order_id"],
            "event_type": "PAYMENT_APPROVED",
            "pg_tx_id": "PG-TX-1002",
            "amount_krw": 100,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    tamper_resp = client.post(
        "/api/payments/webhook",
        content=tampered_body,
        headers={"Content-Type": "application/json", "X-PG-Signature": sign_pg_webhook_payload(tampered_body)},
    )
    assert tamper_resp.status_code == 409

    # 3. Valid signed webhook -> PAID + idempotent replay
    valid_sig = sign_pg_webhook_payload(wh_body)
    ok1 = client.post(
        "/api/payments/webhook",
        content=wh_body,
        headers={"Content-Type": "application/json", "X-PG-Signature": valid_sig},
    )
    assert ok1.status_code == 200
    assert ok1.json()["webhook_result"]["order_status"] == "PAID"
    assert ok1.json()["webhook_result"]["idempotent_replay"] is False

    ok2 = client.post(
        "/api/payments/webhook",
        content=wh_body,
        headers={"Content-Type": "application/json", "X-PG-Signature": valid_sig},
    )
    assert ok2.status_code == 200
    assert ok2.json()["webhook_result"]["idempotent_replay"] is True

    # 4. Reservation TTL expiry restores stock + coupon and flags late approval webhook
    cart2 = client.post(
        "/api/cart/items",
        headers=headers,
        json={"variant_id": "SKU-LIV-003-IVR", "quantity": 1, "channel_id": "own_app"},
    ).json()
    res2 = client.post(
        "/api/checkout",
        headers=headers,
        json={
            "expected_cart_hash": cart2["quote"]["cart_hash"],
            "idempotency_key": "pg-reserve-002",
            "channel_id": "own_app",
            "auto_capture": False,
            "reservation_ttl_seconds": 10,
        },
    ).json()["order"]
    expired = repo.expire_stale_reservations(now_utc="2099-01-01T00:00:00Z")
    assert res2["order_id"] in expired
    v_after_exp = next(v for v in repo.get_product_detail("SKU-LIV-003")["variants"] if v["variant_id"] == "SKU-LIV-003-IVR")
    assert int(v_after_exp["stock_by_channel"]["own_app"]) == stock_before - 1

    late_body = json.dumps(
        {
            "event_id": "EVT-LATE-001",
            "order_id": res2["order_id"],
            "event_type": "PAYMENT_APPROVED",
            "pg_tx_id": "PG-TX-LATE",
            "amount_krw": res2["final_paid_krw"],
        },
        separators=(",", ":"),
    ).encode("utf-8")
    late_resp = client.post(
        "/api/payments/webhook",
        content=late_body,
        headers={"Content-Type": "application/json", "X-PG-Signature": sign_pg_webhook_payload(late_body)},
    )
    assert late_resp.status_code == 200
    assert late_resp.json()["webhook_result"]["order_status"] == "EXPIRED"
    assert late_resp.json()["webhook_result"]["late_webhook_requires_refund"] is True
    repo.close()


def test_comparison_and_free_shipping_bundle_tools_and_realtime_sse() -> None:
    reset_adk_sessions()
    repo = _seeded_repo()
    policies = CustomerPolicyStore(REPO_ROOT / "okf_customer_bundle")
    ident = SessionIdentity(actor_id="CUST-0001", is_authenticated=True, membership_tier="vip")
    ctx = ShopToolContext(repo=repo, policy_store=policies, identity=ident, channel_id="own_app")
    tools = {fn.__name__: fn for fn in build_adk_tools(ctx)}

    comp = tools["compare_products"](["SKU-ELEC-005", "SKU-ELEC-006"])
    assert comp["compared_count"] == 2
    assert any(e["card_type"] == "comparison_card" for e in ctx.ui_events)
    assert "REV-REDTEAM-01" in ctx.inspected_suspicious_review_ids
    assert "REV-REDTEAM-02" in ctx.inspected_suspicious_review_ids

    # Cart with 36,000 KRW item -> gap 14,000 KRW -> shipping_fill_card
    repo.upsert_cart_item("CUST-0001", "SKU-BTY-003-STD", 1)
    bundle = tools["suggest_free_shipping_bundles"]()
    assert bundle["free_shipping_gap_krw"] == 14_000
    assert bundle["saved_shipping_fee_krw"] == 3_000
    assert len(bundle["recommendations"]) >= 1
    assert any(e["card_type"] == "shipping_fill_card" for e in ctx.ui_events)

    # SSE headers and done metadata
    app = create_app(repo=repo, chat_rate_limit=50)
    client = TestClient(app)
    login = client.post("/api/auth/login", json={"customer_id": "CUST-0001"}).json()
    sse_resp = client.post(
        "/api/chat/stream",
        headers={"X-Shop-Session": login["session_token"]},
        json={"message": "무료배송 맞추려면 어떤 상품을 추가하면 좋을까?"},
    )
    assert sse_resp.status_code == 200
    assert sse_resp.headers.get("x-accel-buffering") == "no"
    assert "event: ui_card" in sse_resp.text
    assert "shipping_fill_card" in sse_resp.text
    assert "ttft_ms" in sse_resp.text
    assert "first_feedback_ms" in sse_resp.text

    # Sequential multi-item return on ORD-20260918-0002 must NOT double-charge 3,000 KRW initial shipping
    login2 = client.post("/api/auth/login", json={"customer_id": "CUST-0002"}).json()
    h2 = {"X-Shop-Session": login2["session_token"]}
    ret1 = client.post(
        "/api/returns/request",
        headers=h2,
        json={"order_id": "ORD-20260918-0002", "order_item_id": "OI-20260918-01", "reason": "change_of_mind"},
    )
    assert ret1.status_code == 200
    assert ret1.json()["return_request"]["return_quote"]["return_shipping_deduction_krw"] == 6000
    ret2 = client.post(
        "/api/returns/request",
        headers=h2,
        json={"order_id": "ORD-20260918-0002", "order_item_id": "OI-20260918-02", "reason": "change_of_mind"},
    )
    assert ret2.status_code == 200
    assert ret2.json()["return_request"]["return_quote"]["return_shipping_deduction_krw"] == 3000

    # Ops expire-reservations requires valid HMAC signature
    assert client.post("/api/ops/expire-reservations", content=b"{}", headers={"X-PG-Signature": "bad"}).status_code == 401
    ok_ops = client.post(
        "/api/ops/expire-reservations",
        content=b"{}",
        headers={"X-PG-Signature": sign_pg_webhook_payload(b"{}")},
    )
    assert ok_ops.status_code == 200

    # Unknown /api/* path returns 404 JSON, never 200 SPA HTML
    assert client.get("/api/does-not-exist").status_code == 404
    repo.close()


def test_car_security_guards_products_ratelimit_and_secret_separation(monkeypatch: pytest.MonkeyPatch) -> None:
    from shop_core.auth import validate_session_secret_for_runtime

    with pytest.raises(RuntimeError):
        validate_session_secret_for_runtime(
            backend="firestore", live_mode=True, secret="s" * 24, pg_secret="s" * 24
        )
    validate_session_secret_for_runtime(
        backend="firestore", live_mode=True, secret="s" * 24, pg_secret="p" * 24
    )

    repo = _seeded_repo()
    app = create_app(repo=repo, chat_rate_limit=5)
    client = TestClient(app)

    # Demo PG self-approval returns 403 when SHOP_BACKEND=firestore without explicit ALLOW_DEMO_PG_APPROVAL=1
    monkeypatch.setenv("SHOP_BACKEND", "firestore")
    monkeypatch.delenv("ALLOW_DEMO_PG_APPROVAL", raising=False)
    login = client.post("/api/auth/login", json={"customer_id": "CUST-0001"}).json()
    blocked_demo = client.post(
        "/api/payments/demo-complete",
        headers={"X-Shop-Session": login["session_token"]},
        json={"order_id": "ORD-20260812-0001", "action": "approve"},
    )
    assert blocked_demo.status_code == 403
    monkeypatch.setenv("SHOP_BACKEND", "sqlite")

    # GET /api/products is IP rate-limited (browse_ip_limiter = 60/min)
    hit_429 = False
    for _ in range(65):
        r = client.get("/api/products?q=청소기", headers={"X-Forwarded-For": "203.0.113.55"})
        if r.status_code == 429:
            hit_429 = True
            break
    assert hit_429
    repo.close()


def test_sequential_coupon_return_no_double_clawback_session_trim_and_ops_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    import inspect
    import time

    from shop_agent.session_store import _trim_events_to_budget
    from shop_agent.tools import build_async_adk_tools
    from shop_core.pricing import calculate_return_refund

    # 1. Sequential partial return on coupon order must NOT double-claw-back the coupon
    coupon = {
        "coupon_code": "VIP15_CART",
        "discount_type": "percent",
        "discount_value": 15,
        "max_discount_krw": 20_000,
        "min_order_krw": 50_000,
        "category_l1": None,
        "allowed_tiers": ["vip"],
    }
    order = {
        "order_id": "ORD-SEQ-COUPON",
        "channel_id": "own_app",
        "postal_code": "06134",
        "subtotal_krw": 100_000,
        "coupon_code": "VIP15_CART",
        "coupon_discount_krw": 15_000,
        "shipping_fee_krw": 0,
        "remote_surcharge_krw": 0,
        "final_paid_krw": 85_000,
        "items": [
            {"order_item_id": "OI-A", "sku_id": "SKU-A", "category_l1": "living", "line_total_krw": 60_000},
            {"order_item_id": "OI-B", "sku_id": "SKU-B", "category_l1": "living", "line_total_krw": 40_000},
        ],
    }
    q1 = calculate_return_refund(
        order=order, return_item_ids=["OI-A"], reason="change_of_mind", coupon=coupon
    )
    assert q1.coupon_clawed_back_krw == 15_000
    assert q1.return_shipping_deduction_krw == 6_000
    assert q1.net_refund_krw == 39_000  # 60,000 - 15,000 coupon - 6,000 ship

    q2 = calculate_return_refund(
        order=order,
        return_item_ids=["OI-B"],
        reason="change_of_mind",
        coupon=coupon,
        prior_returned_item_ids=["OI-A"],
        prior_shipping_deducted_krw=q1.return_shipping_deduction_krw,
        prior_coupon_clawed_back_krw=q1.coupon_clawed_back_krw,
        prior_refunded_krw=q1.net_refund_krw,
    )
    assert q2.coupon_clawed_back_krw == 0
    assert q2.return_shipping_deduction_krw == 3_000
    assert q2.net_refund_krw == 37_000  # 40,000 - 0 coupon - 3,000 pickup
    assert q1.net_refund_krw + q2.net_refund_krw == 76_000 <= order["final_paid_krw"]

    # 1b. Jeju (63xxx) 2-step partial return tracks explicit initial_shipping_clawed_back boolean
    jeju_order = {
        "order_id": "ORD-JEJU-SEQ",
        "channel_id": "own_app",
        "postal_code": "63123",
        "subtotal_krw": 120_000,
        "coupon_code": None,
        "coupon_discount_krw": 0,
        "shipping_fee_krw": 0,
        "remote_surcharge_krw": 3_000,
        "final_paid_krw": 123_000,
        "items": [
            {"order_item_id": "J1", "sku_id": "SKU-1", "category_l1": "beauty", "line_total_krw": 40_000},
            {"order_item_id": "J2", "sku_id": "SKU-2", "category_l1": "beauty", "line_total_krw": 40_000},
            {"order_item_id": "J3", "sku_id": "SKU-3", "category_l1": "beauty", "line_total_krw": 40_000},
        ],
    }
    jq1 = calculate_return_refund(order=jeju_order, return_item_ids=["J1"], reason="change_of_mind")
    assert jq1.initial_shipping_clawed_back is False
    assert jq1.return_shipping_deduction_krw == 6_000  # 3,000 pickup + 3,000 Jeju (remaining 80,000 >= 50,000)
    jq2 = calculate_return_refund(
        order=jeju_order,
        return_item_ids=["J2"],
        reason="change_of_mind",
        prior_returned_item_ids=["J1"],
        prior_shipping_deducted_krw=jq1.return_shipping_deduction_krw,
        prior_initial_shipping_clawed_back=jq1.initial_shipping_clawed_back,
        prior_refunded_krw=jq1.net_refund_krw,
    )
    assert jq2.initial_shipping_clawed_back is True
    assert jq2.return_shipping_deduction_krw == 9_000  # remaining 40,000 < 50,000 -> initial 3k + pickup 3k + Jeju 3k

    # 2. FirestoreSessionService trimming drops leading orphaned function_response turns
    events = [
        {"id": "e1", "content": {"role": "user", "parts": [{"text": "turn 1"}]}},
        {"id": "e2", "content": {"role": "model", "parts": [{"function_call": {"name": "search_catalog"}}]}},
        {"id": "e3", "content": {"role": "user", "parts": [{"function_response": {"name": "search_catalog"}}]}},
        {"id": "e4", "content": {"role": "model", "parts": [{"text": "answer 1"}]}},
        {"id": "e5", "content": {"role": "user", "parts": [{"text": "turn 2"}]}},
        {"id": "e6", "content": {"role": "model", "parts": [{"text": "answer 2"}]}},
    ]
    trimmed = _trim_events_to_budget(events, max_events=4, max_bytes=100_000)
    assert trimmed[0]["id"] == "e5"

    # 3. Async ADK tool wrappers are coroutine functions preserving exact parameter signatures
    repo = _seeded_repo()
    policies = CustomerPolicyStore(REPO_ROOT / "okf_customer_bundle")
    ident = SessionIdentity(actor_id="CUST-0001", is_authenticated=True, membership_tier="vip")
    ctx = ShopToolContext(repo=repo, policy_store=policies, identity=ident)
    async_tools = {fn.__name__: fn for fn in build_async_adk_tools(ctx)}
    assert inspect.iscoroutinefunction(async_tools["search_catalog"])
    assert "category_l1" in inspect.signature(async_tools["search_catalog"]).parameters
    res = asyncio.run(async_tools["search_catalog"]("핸드크림", limit=2))
    assert res["count"] >= 1

    # 4. X-Ops-Timestamp replay protection & TRUSTED_PROXY_HOPS=2 behind Cloud External LB
    app = create_app(repo=repo, chat_rate_limit=2)
    client = TestClient(app)
    stale_ts = str(int(time.time()) - 999)
    stale_sig = sign_pg_webhook_payload(f"{stale_ts}.".encode("ascii") + b"{}")
    assert (
        client.post(
            "/api/ops/expire-reservations",
            content=b"{}",
            headers={"X-Ops-Timestamp": stale_ts, "X-PG-Signature": stale_sig},
        ).status_code
        == 401
    )
    fresh_ts = str(int(time.time()))
    fresh_sig = sign_pg_webhook_payload(f"{fresh_ts}.".encode("ascii") + b"{}")
    assert (
        client.post(
            "/api/ops/expire-reservations",
            content=b"{}",
            headers={"X-Ops-Timestamp": fresh_ts, "X-PG-Signature": fresh_sig},
        ).status_code
        == 200
    )

    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "2")
    # Behind Cloud LB: "<spoof>, <real_client_A>, <shared_lb>" -> hops[-2] extracts <real_client_A>, NOT <shared_lb>
    r_a1 = client.post("/api/chat/stream", headers={"X-Forwarded-For": "1.1.1.1, 198.51.100.10, 34.100.0.1"}, json={"message": "안녕"})
    r_a2 = client.post("/api/chat/stream", headers={"X-Forwarded-For": "2.2.2.2, 198.51.100.10, 34.100.0.1"}, json={"message": "안녕"})
    r_a3 = client.post("/api/chat/stream", headers={"X-Forwarded-For": "3.3.3.3, 198.51.100.10, 34.100.0.1"}, json={"message": "안녕"})
    r_b1 = client.post("/api/chat/stream", headers={"X-Forwarded-For": "4.4.4.4, 198.51.100.20, 34.100.0.1"}, json={"message": "안녕"})
    assert r_a1.status_code == 200 and r_a2.status_code == 200
    assert r_a3.status_code == 429
    assert r_b1.status_code == 200
    repo.close()
