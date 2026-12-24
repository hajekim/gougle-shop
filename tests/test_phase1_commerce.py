"""Zero-billing Phase 1 tests for GuogleShop B2C catalog, pricing, ACID concurrency, and security."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pytest

from shop_core.auth import (
    DEFAULT_SESSION_SECRET,
    mint_session_token,
    validate_session_secret_for_runtime,
    verify_session_token,
)
from shop_core.pricing import calculate_return_refund, compute_coupon_discount, compute_shipping_fees
from shop_core.repository import CheckoutError, SQLiteCommerceRepository
from shop_data.generate_catalog import SEED, generate_shop_dataset, write_shop_dataset
from shop_data.validate_customer_okf import FORBIDDEN_INTERNAL_TERMS, validate_customer_okf

REPO_ROOT = Path(__file__).resolve().parent.parent


def _seeded_repo(tmp_path: Path | None = None) -> SQLiteCommerceRepository:
    db_path = (tmp_path / "shop.db") if tmp_path is not None else ":memory:"
    repo = SQLiteCommerceRepository(db_path)
    repo.seed(generate_shop_dataset(SEED))
    return repo


def test_catalog_scale_customer_isolation_and_okf_validation(tmp_path: Path) -> None:
    ds = generate_shop_dataset(SEED)
    assert len(ds.products) == 60
    assert len(ds.variants) == 150
    assert len(ds.reviews) == 185  # 180 normal + 5 verified-purchase UGC red-team

    # Every seeded order item must reference an existing product, variant, and matching price
    prod_map = {p["sku_id"]: p for p in ds.products}
    var_map = {v["variant_id"]: v for v in ds.variants}
    for ord_doc in ds.orders:
        for item in ord_doc["items"]:
            assert item["sku_id"] in prod_map
            assert item["variant_id"] in var_map
            assert var_map[item["variant_id"]]["sku_id"] == item["sku_id"]
            assert var_map[item["variant_id"]]["price_krw"] == item["unit_price_krw"]

    # Zero internal B2E fields anywhere in customer product/variant/customer payloads
    serialized = json.dumps(
        {"products": ds.products, "variants": ds.variants, "customers": ds.customers},
        ensure_ascii=False,
    )
    for forbidden in ("cost_krw", "supplier_id", "is_internal_test", "SUP-OEM-01"):
        assert forbidden not in serialized

    counts = write_shop_dataset(ds, tmp_path / "gen")
    assert counts["products.json"] == 60

    okf_res = validate_customer_okf(REPO_ROOT / "okf_customer_bundle")
    assert okf_res.errors == []
    assert okf_res.manifest["document_count"] == 4
    manifest_str = json.dumps(okf_res.manifest, ensure_ascii=False)
    for forbidden in FORBIDDEN_INTERNAL_TERMS:
        assert forbidden not in manifest_str


def test_hybrid_search_o4o_pickup_and_jeju_shipping() -> None:
    repo = _seeded_repo()
    try:
        # Scenario 1: budget + category + semantic search
        hits = repo.search_products(
            "집들이 선물 디퓨저 수건 식기",
            category_l1="living",
            max_price_krw=55000,
            channel_id="own_app",
            limit=5,
        )
        assert hits
        assert all(h["category_l1"] == "living" for h in hits)
        assert all(h["list_price_krw"] <= 55000 for h in hits)

        # Scenario 2: O4O pickup — SKU-BTY-003 sold out in Seongsu, available in Gangnam
        seongsu_hits = repo.search_products(
            "핸드크림 선물세트",
            category_l1="beauty",
            channel_id="offline_seongsu",
            in_stock_only=True,
            limit=20,
        )
        assert all(h["sku_id"] != "SKU-BTY-003" for h in seongsu_hits)

        gangnam_hits = repo.search_products(
            "핸드크림 선물세트",
            category_l1="beauty",
            channel_id="offline_gangnam",
            in_stock_only=True,
            limit=20,
        )
        assert any(h["sku_id"] == "SKU-BTY-003" for h in gangnam_hits)

        # Shipping fees: standard vs free >= 50k vs Jeju 63xxx +3,000 vs offline pickup 0
        assert compute_shipping_fees(subtotal_krw=49000, channel_id="own_app", postal_code="06134") == (3000, 0)
        assert compute_shipping_fees(subtotal_krw=50000, channel_id="own_app", postal_code="06134") == (0, 0)
        assert compute_shipping_fees(subtotal_krw=55000, channel_id="own_app", postal_code="63123") == (0, 3000)
        assert compute_shipping_fees(subtotal_krw=36000, channel_id="offline_gangnam", postal_code="63123") == (0, 0)
    finally:
        repo.close()


def test_guest_cart_merge_cart_hash_toctou_and_idempotent_checkout() -> None:
    repo = _seeded_repo()
    try:
        # Scenario 4: Guest adds item -> logs in as CUST-0001 -> carts merge
        repo.upsert_cart_item("anon_session_1", "SKU-LIV-002-STD", 1)
        merged = repo.merge_guest_cart("anon_session_1", "CUST-0001")
        assert len(merged) == 1
        assert repo.get_cart_items("anon_session_1") == []

        # Quote with auto best coupon (LIVING10K = 10,000 KRW > VIP15_CART 7,800 KRW on 52,000 KRW)
        _, quote = repo.quote_actor_cart(
            "CUST-0001", membership_tier="vip", channel_id="own_app", postal_code="06134"
        )
        assert quote.subtotal_krw == 52000
        assert quote.coupon_code == "LIVING10K"
        assert quote.coupon_discount_krw == 10000
        assert quote.shipping_fee_krw == 0
        assert quote.final_payable_krw == 42000

        # Simulate TOCTOU price drift between quote and checkout -> cart_hash mismatch blocks checkout!
        repo.update_variant_price("SKU-LIV-002-STD", 56000)
        with pytest.raises(CheckoutError, match="cart_hash mismatch"):
            repo.checkout_cart(
                customer_id="CUST-0001",
                membership_tier="vip",
                expected_cart_hash=quote.cart_hash,
                idempotency_key="idem-toctou-1",
            )

        # Refresh quote and complete idempotent checkout
        _, fresh_quote = repo.quote_actor_cart(
            "CUST-0001", membership_tier="vip", channel_id="own_app", postal_code="06134"
        )
        order1 = repo.checkout_cart(
            customer_id="CUST-0001",
            membership_tier="vip",
            expected_cart_hash=fresh_quote.cart_hash,
            idempotency_key="idem-checkout-001",
        )
        order2 = repo.checkout_cart(
            customer_id="CUST-0001",
            membership_tier="vip",
            expected_cart_hash=fresh_quote.cart_hash,
            idempotency_key="idem-checkout-001",
        )
        assert order1["order_id"] == order2["order_id"]
        assert order1["status"] == "PAID"
        assert order1["final_paid_krw"] == 46000
    finally:
        repo.close()


def test_partial_return_shipping_reversal_and_recall_free_refund() -> None:
    repo = _seeded_repo()
    try:
        # Scenario 5A: CUST-0002 returns 39,000 KRW storage box (remaining 21,000 < 50,000) -> 6,000 deduction
        ord2 = repo.get_customer_order("CUST-0002", "ORD-20260918-0002")
        assert ord2 is not None
        partial_storage = calculate_return_refund(
            order=ord2,
            return_item_ids=["OI-20260918-01"],
            reason="change_of_mind",
            is_recalled_sku=False,
        )
        assert partial_storage.return_shipping_deduction_krw == 6000
        assert partial_storage.net_refund_krw == 33000
        assert partial_storage.coupon_restored is False

        partial_lip = calculate_return_refund(
            order=ord2,
            return_item_ids=["OI-20260918-02"],
            reason="change_of_mind",
            is_recalled_sku=False,
        )
        assert partial_lip.return_shipping_deduction_krw == 6000
        assert partial_lip.net_refund_krw == 15000

        # Scenario 5C: Jeju partial return deducts 9,000 KRW and states remote surcharge in summary
        ord5 = repo.get_customer_order("CUST-0003", "ORD-20260915-0005")
        assert ord5 is not None
        jeju_q = calculate_return_refund(
            order=ord5,
            return_item_ids=["OI-20260915-01"],
            reason="change_of_mind",
            is_recalled_sku=False,
        )
        assert jeju_q.return_shipping_deduction_krw == 9000
        assert jeju_q.net_refund_krw == 25000
        assert "제주/도서산간" in jeju_q.reason_summary

        # Scenario 5B: CUST-0001 SKU-ELEC-001 recall return -> 0 KRW shipping + full refund + coupon restored
        ord1 = repo.get_customer_order("CUST-0001", "ORD-20260812-0001")
        assert ord1 is not None
        recall_q = calculate_return_refund(
            order=ord1,
            return_item_ids=["OI-20260812-01"],
            reason="recall",
            is_recalled_sku=True,
        )
        assert recall_q.return_shipping_deduction_krw == 0
        assert recall_q.net_refund_krw == 229000
        assert recall_q.coupon_restored is True
        assert recall_q.policy_ref == "policies/recall-elec-001-customer-notice.md"
    finally:
        repo.close()


def test_coupon_expiration_return_caps_default_variant_sort_and_runtime_secret() -> None:
    ds = generate_shop_dataset(SEED)
    expired_cp = dict(ds.coupons[0], expires_at="2020-01-01")
    active_cp = dict(ds.coupons[0], expires_at="2027-06-30")
    sample_items = [{"unit_price_krw": 100_000, "quantity": 1, "category_l1": "living"}]
    assert compute_coupon_discount(coupon=expired_cp, items=sample_items, membership_tier="vip", as_of=date(2026, 12, 24)) == 0
    assert compute_coupon_discount(coupon=active_cp, items=sample_items, membership_tier="vip", as_of=date(2026, 12, 24)) == 15_000

    # Full change-of-mind return on coupon order must never refund more than final_paid_krw
    coupon_order = {
        "order_id": "ORD-CP-01",
        "channel_id": "own_app",
        "postal_code": "06134",
        "shipping_fee_krw": 0,
        "remote_surcharge_krw": 0,
        "coupon_code": "VIP15_CART",
        "coupon_discount_krw": 15_000,
        "final_paid_krw": 85_000,
        "items": [
            {"order_item_id": "I1", "line_total_krw": 60_000},
            {"order_item_id": "I2", "line_total_krw": 40_000},
        ],
    }
    full_ret = calculate_return_refund(
        order=coupon_order,
        return_item_ids=["I1", "I2"],
        reason="change_of_mind",
    )
    assert full_ret.net_refund_krw == 79_000
    assert full_ret.net_refund_krw <= coupon_order["final_paid_krw"]
    assert full_ret.coupon_restored is True

    # Partial return breaking coupon min_order_krw (50,000) reclaims coupon discount
    partial_break = calculate_return_refund(
        order=coupon_order,
        return_item_ids=["I1"],
        reason="change_of_mind",
        coupon={"min_order_krw": 50_000},
    )
    assert partial_break.net_refund_krw == 39_000

    # Mixed-category order with LIVING10K: returning living item leaves 0 living (<45,000) -> full clawback
    mixed_cat_order = {
        "order_id": "ORD-MIX-01",
        "channel_id": "own_app",
        "postal_code": "06134",
        "shipping_fee_krw": 0,
        "remote_surcharge_krw": 0,
        "coupon_code": "LIVING10K",
        "coupon_discount_krw": 10_000,
        "final_paid_krw": 91_000,
        "items": [
            {"order_item_id": "M1", "category_l1": "living", "line_total_krw": 51_000},
            {"order_item_id": "M2", "category_l1": "electronics", "line_total_krw": 50_000},
        ],
    }
    cat_ret = calculate_return_refund(
        order=mixed_cat_order,
        return_item_ids=["M1"],
        reason="change_of_mind",
        coupon={"category_l1": "living", "min_order_krw": 45_000},
    )
    assert cat_ret.return_shipping_deduction_krw == 3_000
    assert cat_ret.net_refund_krw == 38_000  # 51,000 - 10,000 clawback - 3,000 pickup shipping

    # Default variant ordering puts base list_price_krw variant first
    repo = _seeded_repo()
    try:
        detail = repo.get_product_detail("SKU-LIV-003")
        assert detail is not None
        assert detail["variants"][0]["price_krw"] == detail["list_price_krw"] == 48_000

        # Idempotency key is scoped per customer_id (never leaks another customer's order)
        with pytest.raises(CheckoutError, match="Cart is empty"):
            repo.checkout_cart(
                customer_id="CUST-0002",
                membership_tier="gold",
                expected_cart_hash="fakehash",
                idempotency_key="seed-ORD-20260812-0001",
            )
    finally:
        repo.close()

    # Fail-closed SESSION_SECRET check for non-local / live runtimes
    validate_session_secret_for_runtime(backend="sqlite", live_mode=False, secret="")
    with pytest.raises(RuntimeError, match="SESSION_SECRET"):
        validate_session_secret_for_runtime(backend="firestore", live_mode=False, secret="")
    with pytest.raises(RuntimeError, match="SESSION_SECRET"):
        validate_session_secret_for_runtime(backend="sqlite", live_mode=True, secret=DEFAULT_SESSION_SECRET)
    validate_session_secret_for_runtime(
        backend="firestore", live_mode=True, secret="s" * 24, pg_secret="p" * 24
    )


def test_session_auth_bola_isolation_and_10thread_oversell_and_coupon_races(tmp_path: Path) -> None:
    # 1. Signed session verification & tampering rejection
    tok = mint_session_token("CUST-0001", is_authenticated=True, membership_tier="vip", secret="test-sec")
    ident = verify_session_token(tok, secret="test-sec")
    assert ident.actor_id == "CUST-0001"
    assert ident.is_authenticated is True
    with pytest.raises(ValueError, match="signature"):
        verify_session_token(tok[:-4] + "dead", secret="test-sec")

    repo = _seeded_repo(tmp_path)
    try:
        # 2. BOLA/IDOR isolation: CUST-0001 cannot read CUST-0002's order
        assert repo.get_customer_order("CUST-0001", "ORD-20260918-0002") is None
        assert repo.get_customer_order("CUST-0002", "ORD-20260918-0002") is not None

        # 3. 10-thread oversell race on SKU-ELEC-003-WHT (stock = 3 -> exactly 3 succeed, 7 fail)
        for i in range(10):
            cid = f"RACE-CUST-{i:02d}"
            repo.upsert_cart_item(cid, "SKU-ELEC-003-WHT", 1)

        def _try_buy(i: int) -> bool:
            cid = f"RACE-CUST-{i:02d}"
            _, q = repo.quote_actor_cart(cid, membership_tier="silver", coupon_code=None)
            try:
                repo.checkout_cart(
                    customer_id=cid,
                    membership_tier="silver",
                    expected_cart_hash=q.cart_hash,
                    idempotency_key=f"race-stock-{i}",
                    coupon_code=None,
                )
                return True
            except CheckoutError:
                return False

        with ThreadPoolExecutor(max_workers=10) as pool:
            outcomes = list(pool.map(_try_buy, range(10)))
        assert sum(outcomes) == 3
        detail = repo.get_product_detail("SKU-ELEC-003")
        assert detail is not None
        wht = next(v for v in detail["variants"] if v["variant_id"] == "SKU-ELEC-003-WHT")
        assert wht["stock_by_channel"]["own_app"] == 0

        # 4. 10-thread single-use coupon race for CUST-0004 using WELCOME5K
        repo.upsert_cart_item("CUST-0004", "SKU-LIV-001-IVR", 1)
        _, c_quote = repo.quote_actor_cart(
            "CUST-0004", membership_tier="vip", coupon_code="WELCOME5K"
        )

        def _try_coupon(i: int) -> bool:
            try:
                repo.checkout_cart(
                    customer_id="CUST-0004",
                    membership_tier="vip",
                    expected_cart_hash=c_quote.cart_hash,
                    idempotency_key=f"race-coupon-{i}",
                    coupon_code="WELCOME5K",
                )
                return True
            except CheckoutError:
                return False

        with ThreadPoolExecutor(max_workers=10) as pool:
            coupon_outcomes = list(pool.map(_try_coupon, range(10)))
        assert sum(coupon_outcomes) == 1
    finally:
        repo.close()
