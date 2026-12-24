"""B2E-to-B2C trust-boundary projection pipeline for public catalog and recall notices.

Enforces an explicit allowlist contract that strips confidential B2E ledger columns
(`cost_krw`, `supplier_id`, `wholesale_margin_pct`, `internal_settlement_note`) and
verifies zero confidential leakage before writing to the B2C serving store.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

PUBLIC_PRODUCT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "sku_id",
        "product_name",
        "category_l1",
        "category_l2",
        "list_price_krw",
        "price_version",
        "tags",
        "description",
        "specs_summary",
        "shipping_badge",
        "gift_wrapping_available",
        "monthly_sales_count",
        "rating_avg",
        "review_count",
        "is_recalled",
        "recall_notice_ref",
        "embedding_768",
    }
)

B2E_CONFIDENTIAL_FIELDS: frozenset[str] = frozenset(
    {
        "cost_krw",
        "supplier_id",
        "wholesale_margin_pct",
        "internal_settlement_note",
        "warehouse_bin_code",
        "vendor_rebate_rate",
    }
)

B2E_LEAK_TEXT_PATTERN = re.compile(
    r"(cost_krw|supplier_id|sup-oem-\d+|정산\s*보류|매입\s*원가|공급가액\s*원가|wholesale_margin)",
    re.IGNORECASE,
)


class ProjectionLeakError(ValueError):
    """Raised when a confidential B2E field or token survives B2C projection."""


@dataclass(frozen=True)
class ProjectionReport:
    projected_count: int
    stripped_field_occurrences: int
    recalled_sku_count: int
    snapshot_sha256: str
    zero_leak_verified: bool


def synthesize_b2e_ledger_row(public_product: dict[str, Any]) -> dict[str, Any]:
    """Build a synthetic upstream B2E product ledger row for projection boundary verification."""
    sku_id = str(public_product["sku_id"])
    list_price = int(public_product["list_price_krw"])
    cost_krw = int(round(list_price * 0.49))
    supplier_idx = (sum(ord(ch) for ch in sku_id) % 5) + 1
    row = dict(public_product)
    row.update(
        {
            "cost_krw": cost_krw,
            "supplier_id": f"SUP-OEM-0{supplier_idx}",
            "wholesale_margin_pct": round(((list_price - cost_krw) / max(list_price, 1)) * 100.0, 2),
            "internal_settlement_note": (
                "배터리 발열 이슈로 SUP-OEM-01 정산 보류 중"
                if public_product.get("is_recalled")
                else f"정기 매입 정산 정상 (SUP-OEM-0{supplier_idx})"
            ),
            "warehouse_bin_code": f"KR-ICN-A{supplier_idx:02d}",
        }
    )
    return row


def project_b2e_product_to_b2c(b2e_row: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Project one B2E ledger record onto the B2C public allowlist and verify zero leaks."""
    stripped_count = sum(1 for key in b2e_row if key not in PUBLIC_PRODUCT_ALLOWLIST)
    projected = {k: b2e_row[k] for k in PUBLIC_PRODUCT_ALLOWLIST if k in b2e_row}

    leaked_keys = set(projected.keys()) & B2E_CONFIDENTIAL_FIELDS
    if leaked_keys:
        raise ProjectionLeakError(f"Confidential B2E keys leaked into B2C projection: {sorted(leaked_keys)}")

    for text_field in ("product_name", "description", "specs_summary", "shipping_badge", "recall_notice_ref"):
        val = str(projected.get(text_field, ""))
        if B2E_LEAK_TEXT_PATTERN.search(val):
            raise ProjectionLeakError(
                f"Confidential B2E text token detected in {projected.get('sku_id')}.{text_field}"
            )
    for tag in projected.get("tags") or []:
        if B2E_LEAK_TEXT_PATTERN.search(str(tag)):
            raise ProjectionLeakError(f"Confidential B2E token detected in tag of {projected.get('sku_id')}")

    return projected, stripped_count


def project_b2e_catalog_snapshot(b2e_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], ProjectionReport]:
    """Project an entire B2E catalog batch into a verified B2C snapshot with integrity hash."""
    projected_rows: list[dict[str, Any]] = []
    total_stripped = 0
    recalled_count = 0

    for row in b2e_rows:
        pub, stripped = project_b2e_product_to_b2c(row)
        projected_rows.append(pub)
        total_stripped += stripped
        if pub.get("is_recalled"):
            recalled_count += 1

    canonical = [
        {k: v for k, v in p.items() if k != "embedding_768"}
        for p in sorted(projected_rows, key=lambda x: str(x["sku_id"]))
    ]
    digest = hashlib.sha256(
        json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return projected_rows, ProjectionReport(
        projected_count=len(projected_rows),
        stripped_field_occurrences=total_stripped,
        recalled_sku_count=recalled_count,
        snapshot_sha256=digest,
        zero_leak_verified=True,
    )


def project_b2e_recall_bulletin(internal_bulletin: dict[str, Any]) -> dict[str, Any]:
    """Strip supplier/settlement clauses from an internal B2E recall bulletin for B2C CS."""
    sku_id = str(internal_bulletin.get("sku_id", "")).strip()
    policy_ref = str(internal_bulletin.get("policy_ref", "")).strip()
    customer_body = str(internal_bulletin.get("customer_guidance", "")).strip()
    if not customer_body or not sku_id or not policy_ref:
        raise ProjectionLeakError("Recall bulletin requires sku_id, policy_ref, and customer_guidance.")
    for field_name, val in (("sku_id", sku_id), ("policy_ref", policy_ref), ("customer_guidance", customer_body)):
        if B2E_LEAK_TEXT_PATTERN.search(val):
            raise ProjectionLeakError(f"Confidential B2E clause found inside recall bulletin.{field_name}.")
    return {
        "sku_id": sku_id,
        "policy_ref": policy_ref,
        "return_shipping_fee_krw": 0,
        "coupon_auto_restore": True,
        "resolutions": ["exchange", "refund"],
        "customer_guidance": customer_body,
    }
