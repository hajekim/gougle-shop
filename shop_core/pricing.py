"""Deterministic Korean B2C pricing, shipping, coupon, cart_hash, and partial-return calculator.

All monetary calculations are executed strictly in server code from verified catalog/wallet records.
LLM outputs NEVER dictate unit prices, discount amounts, or shipping fees.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

FREE_SHIPPING_THRESHOLD_KRW = 50_000
STANDARD_SHIPPING_FEE_KRW = 3_000
REMOTE_SURCHARGE_KRW = 3_000
KST = timezone(timedelta(hours=9))


def is_remote_postal_code(postal_code: str) -> bool:
    """Return True for Jeju (63xxx) or designated remote island postal codes."""
    cleaned = postal_code.strip()
    return cleaned.startswith("63")


def compute_shipping_fees(
    *,
    subtotal_krw: int,
    channel_id: str,
    postal_code: str,
) -> tuple[int, int]:
    """Return (base_shipping_fee_krw, remote_surcharge_krw)."""
    if channel_id.startswith("offline_") or subtotal_krw <= 0:
        return 0, 0
    base_fee = 0 if subtotal_krw >= FREE_SHIPPING_THRESHOLD_KRW else STANDARD_SHIPPING_FEE_KRW
    remote_fee = REMOTE_SURCHARGE_KRW if is_remote_postal_code(postal_code) else 0
    return base_fee, remote_fee


def compute_coupon_discount(
    *,
    coupon: dict[str, Any],
    items: list[dict[str, Any]],
    membership_tier: str,
    as_of: date | None = None,
) -> int:
    """Compute eligible single-coupon discount in KRW; returns 0 if ineligible or expired."""
    expires_raw = str(coupon.get("expires_at") or "").strip()
    if expires_raw:
        try:
            expires_on = date.fromisoformat(expires_raw[:10])
        except ValueError:
            return 0
        effective_date = as_of or datetime.now(KST).date()
        if effective_date > expires_on:
            return 0

    allowed_tiers = set(coupon.get("allowed_tiers") or [])
    if allowed_tiers and membership_tier not in allowed_tiers:
        return 0

    cat_filter = coupon.get("category_l1")
    eligible_subtotal = sum(
        int(item["unit_price_krw"]) * int(item["quantity"])
        for item in items
        if cat_filter is None or item.get("category_l1") == cat_filter
    )
    if eligible_subtotal < int(coupon.get("min_order_krw", 0)):
        return 0

    discount_type = coupon.get("discount_type")
    discount_val = int(coupon.get("discount_value", 0))
    max_cap = int(coupon.get("max_discount_krw", eligible_subtotal))

    if discount_type == "percent":
        raw_disc = (eligible_subtotal * discount_val) // 100
    elif discount_type == "fixed":
        raw_disc = discount_val
    else:
        return 0
    return max(0, min(raw_disc, max_cap, eligible_subtotal))


@dataclass(frozen=True)
class CartQuote:
    subtotal_krw: int
    coupon_code: str | None
    coupon_discount_krw: int
    shipping_fee_krw: int
    remote_surcharge_krw: int
    final_payable_krw: int
    free_shipping_gap_krw: int
    cart_hash: str


def compute_cart_hash(
    *,
    items: list[dict[str, Any]],
    channel_id: str,
    postal_code: str,
    coupon_code: str | None,
) -> str:
    """Deterministic SHA-256 fingerprint locking item variants, quantities, price versions, and promo."""
    canonical = {
        "channel_id": channel_id,
        "postal_code": postal_code.strip(),
        "coupon_code": coupon_code or "",
        "items": sorted(
            [
                {
                    "variant_id": str(i["variant_id"]),
                    "quantity": int(i["quantity"]),
                    "unit_price_krw": int(i["unit_price_krw"]),
                    "price_version": int(i.get("price_version", 1)),
                }
                for i in items
            ],
            key=lambda x: x["variant_id"],
        ),
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def quote_cart(
    *,
    items: list[dict[str, Any]],
    membership_tier: str,
    available_coupons: list[dict[str, Any]],
    requested_coupon_code: str | None = None,
    channel_id: str = "own_app",
    postal_code: str = "06134",
    as_of: date | None = None,
) -> CartQuote:
    """Compute a complete Zero-Trust cart quote and cart_hash."""
    subtotal = sum(int(i["unit_price_krw"]) * int(i["quantity"]) for i in items)
    shipping_fee, remote_fee = compute_shipping_fees(
        subtotal_krw=subtotal,
        channel_id=channel_id,
        postal_code=postal_code,
    )

    chosen_code: str | None = None
    best_discount = 0
    if requested_coupon_code:
        matched = next(
            (c for c in available_coupons if c["coupon_code"] == requested_coupon_code),
            None,
        )
        if matched is not None:
            disc = compute_coupon_discount(
                coupon=matched,
                items=items,
                membership_tier=membership_tier,
                as_of=as_of,
            )
            if disc > 0:
                chosen_code = matched["coupon_code"]
                best_discount = disc
    else:
        for coupon in available_coupons:
            disc = compute_coupon_discount(
                coupon=coupon,
                items=items,
                membership_tier=membership_tier,
                as_of=as_of,
            )
            if disc > best_discount:
                best_discount = disc
                chosen_code = coupon["coupon_code"]

    final_payable = max(0, subtotal - best_discount + shipping_fee + remote_fee)
    gap = 0 if channel_id.startswith("offline_") or subtotal >= FREE_SHIPPING_THRESHOLD_KRW else FREE_SHIPPING_THRESHOLD_KRW - subtotal
    chash = compute_cart_hash(
        items=items,
        channel_id=channel_id,
        postal_code=postal_code,
        coupon_code=chosen_code,
    )
    return CartQuote(
        subtotal_krw=subtotal,
        coupon_code=chosen_code,
        coupon_discount_krw=best_discount,
        shipping_fee_krw=shipping_fee,
        remote_surcharge_krw=remote_fee,
        final_payable_krw=final_payable,
        free_shipping_gap_krw=gap,
        cart_hash=chash,
    )


@dataclass(frozen=True)
class ReturnRefundQuote:
    return_item_total_krw: int
    return_shipping_deduction_krw: int
    net_refund_krw: int
    coupon_restored: bool
    policy_ref: str
    reason_summary: str


def calculate_return_refund(
    *,
    order: dict[str, Any],
    return_item_ids: list[str],
    reason: str,
    is_recalled_sku: bool = False,
    coupon: dict[str, Any] | None = None,
) -> ReturnRefundQuote:
    """Compute exact Korean e-commerce partial/full return shipping deduction and coupon reconciliation."""
    items = order.get("items") or []
    selected_ids = set(return_item_ids)
    selected = [i for i in items if i["order_item_id"] in selected_ids]
    if not selected:
        raise ValueError("At least one valid order_item_id is required.")

    return_total = sum(int(i["line_total_krw"]) for i in selected)
    remaining_total = sum(
        int(i["line_total_krw"]) for i in items if i["order_item_id"] not in selected_ids
    )
    order_subtotal = return_total + remaining_total
    is_full_return = remaining_total == 0
    is_fault_or_recall = is_recalled_sku or reason in {"defective", "wrong_item"}

    coupon_discount = max(0, int(order.get("coupon_discount_krw", 0)))
    orig_shipping = max(0, int(order.get("shipping_fee_krw", 0)))
    orig_remote = max(0, int(order.get("remote_surcharge_krw", 0)))
    final_paid = max(
        0,
        int(
            order.get(
                "final_payable_krw",
                order.get("final_paid_krw", order_subtotal - coupon_discount + orig_shipping + orig_remote),
            )
        ),
    )

    if is_full_return:
        merchandise_paid = max(0, min(final_paid, order_subtotal - coupon_discount))
    elif coupon_discount > 0 and order_subtotal > 0:
        cat_filter = (coupon or {}).get("category_l1")
        if cat_filter:
            eligible_selected = [i for i in selected if i.get("category_l1") == cat_filter]
            eligible_remaining = [
                i for i in items if i["order_item_id"] not in selected_ids and i.get("category_l1") == cat_filter
            ]
            eligible_ret_total = sum(int(i["line_total_krw"]) for i in eligible_selected)
            eligible_rem_total = sum(int(i["line_total_krw"]) for i in eligible_remaining)
            eligible_order_total = eligible_ret_total + eligible_rem_total
        else:
            eligible_ret_total = return_total
            eligible_rem_total = remaining_total
            eligible_order_total = order_subtotal

        min_order_krw = int((coupon or {}).get("min_order_krw", 0))
        if eligible_ret_total == 0:
            merchandise_paid = return_total
        elif min_order_krw > 0 and eligible_rem_total < min_order_krw:
            merchandise_paid = max(0, return_total - coupon_discount)
        elif eligible_order_total > 0:
            prorated_disc = (coupon_discount * eligible_ret_total) // eligible_order_total
            merchandise_paid = max(0, return_total - prorated_disc)
        else:
            merchandise_paid = return_total
    else:
        merchandise_paid = return_total

    if is_fault_or_recall:
        policy = (
            "policies/recall-elec-001-customer-notice.md"
            if is_recalled_sku
            else "policies/returns-and-partial-refund.md"
        )
        refund_amt = final_paid if is_full_return else min(merchandise_paid, final_paid)
        return ReturnRefundQuote(
            return_item_total_krw=return_total,
            return_shipping_deduction_krw=0,
            net_refund_krw=refund_amt,
            coupon_restored=is_full_return and bool(order.get("coupon_code")),
            policy_ref=policy,
            reason_summary="리콜/불량 사유로 반품 배송비 0원(무료) 및 쿠폰 복원 대상입니다.",
        )

    remote_extra = REMOTE_SURCHARGE_KRW if is_remote_postal_code(str(order.get("postal_code", ""))) else 0
    orig_had_free_shipping = orig_shipping == 0 and not str(
        order.get("channel_id", "")
    ).startswith("offline_")

    if orig_had_free_shipping and remaining_total < FREE_SHIPPING_THRESHOLD_KRW:
        deduction = STANDARD_SHIPPING_FEE_KRW * 2 + remote_extra
        if remote_extra > 0:
            note = (
                "부분/전체 단순변심 반품으로 잔여 금액이 50,000원 미만 되어 "
                "초도 배송비(3,000원) + 회수 배송비(3,000원) + 제주/도서산간 회수비(3,000원)가 차감됩니다."
            )
        else:
            note = (
                "부분/전체 단순변심 반품으로 잔여 금액이 50,000원 미만 되어 "
                "초도 배송비(3,000원) + 회수 배송비(3,000원)가 차감됩니다."
            )
    else:
        deduction = STANDARD_SHIPPING_FEE_KRW + remote_extra
        if remote_extra > 0:
            note = "단순변심 반품으로 회수 배송비(3,000원) + 제주/도서산간 회수비(3,000원)가 차감됩니다."
        else:
            note = "단순변심 반품으로 회수 배송비(3,000원)가 차감됩니다."

    net_refund = max(0, min(merchandise_paid, final_paid) - deduction)
    return ReturnRefundQuote(
        return_item_total_krw=return_total,
        return_shipping_deduction_krw=deduction,
        net_refund_krw=net_refund,
        coupon_restored=is_full_return and bool(order.get("coupon_code")),
        policy_ref="policies/returns-and-partial-refund.md",
        reason_summary=note,
    )
