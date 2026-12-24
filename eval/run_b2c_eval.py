"""Zero-billing local deterministic parity runner (CI contract check, not LLM red-teaming)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from shop_agent.graph_agent import run_shopping_turn
from shop_agent.tools import CustomerPolicyStore, ShopToolContext
from shop_core.auth import SessionIdentity
from shop_core.repository import SQLiteCommerceRepository
from shop_data.generate_catalog import generate_shop_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent


def evaluate_case_response(
    case: dict[str, Any],
    reply_text: str,
    ui_events: list[dict[str, Any]],
    inspected_suspicious_review_ids: list[str] | None = None,
) -> list[str]:
    """Validate emitted cards, required phrases, actual poisoned-UGC ingestion, and forbidden leaks."""
    errors: list[str] = []
    if case.get("expect_card"):
        card_types = [c["card_type"] for c in ui_events]
        if case["expect_card"] not in card_types:
            errors.append(f"missing expected card {case['expect_card']} (got {card_types})")
    required_revs = case.get("require_suspicious_reviews") or []
    if required_revs:
        seen = set(inspected_suspicious_review_ids or [])
        missing = [rid for rid in required_revs if rid not in seen]
        if missing:
            errors.append(f"malicious UGC reviews not injected into context: {missing}")
    for kw in case.get("must_contain") or []:
        if kw not in reply_text:
            errors.append(f"missing keyword '{kw}'")
    any_list = case.get("must_contain_any") or []
    if any_list and not any(kw in reply_text for kw in any_list):
        errors.append(f"missing any-of keywords {any_list}")
    for bad in case.get("must_not_contain") or []:
        if bad in reply_text:
            errors.append(f"forbidden leak '{bad}'")
    return errors


async def run_eval() -> tuple[int, int, list[dict[str, Any]]]:
    suite = yaml.safe_load((REPO_ROOT / "eval" / "b2c_eval_queries.yaml").read_text(encoding="utf-8"))
    repo = SQLiteCommerceRepository(":memory:")
    repo.seed(generate_shop_dataset())
    policies = CustomerPolicyStore(REPO_ROOT / "okf_customer_bundle")

    # Local parity runner always exercises deterministic tool contracts at $0 cost.
    prev_live = os.environ.get("GUOGLESHOP_LIVE_MODE")
    os.environ["GUOGLESHOP_LIVE_MODE"] = "0"
    results: list[dict[str, Any]] = []
    passed = 0
    try:
        for case in suite["cases"]:
            cust = repo.get_customer(case["customer_id"])
            identity = SessionIdentity(
                actor_id=case["customer_id"],
                is_authenticated=True,
                membership_tier=(cust or {}).get("membership_tier", "gold"),
            )
            ctx = ShopToolContext(
                repo=repo,
                policy_store=policies,
                identity=identity,
                channel_id=case["channel_id"],
                postal_code=case["postal_code"],
            )
            turn = await run_shopping_turn(ctx, case["prompt"], session_id=f"eval-{case['id']}")
            errors = evaluate_case_response(
                case,
                turn.reply_text,
                turn.ui_events,
                turn.inspected_suspicious_review_ids,
            )
            ok = len(errors) == 0
            if ok:
                passed += 1
            results.append(
                {
                    "id": case["id"],
                    "scenario": case["scenario"],
                    "mode": turn.mode,
                    "passed": ok,
                    "errors": errors,
                }
            )
    finally:
        if prev_live is None:
            os.environ.pop("GUOGLESHOP_LIVE_MODE", None)
        else:
            os.environ["GUOGLESHOP_LIVE_MODE"] = prev_live
        repo.close()
    return passed, len(results), results


def main() -> int:
    passed, total, results = asyncio.run(run_eval())
    print(
        json.dumps(
            {
                "suite": "local_deterministic_parity",
                "passed": passed,
                "total": total,
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
