"""Zero-billing / Live Vertex AI B2C Golden & Adversarial Red-Team Eval runner."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from shop_agent.adk_agent import run_shopping_turn
from shop_agent.tools import CustomerPolicyStore, ShopToolContext
from shop_core.auth import SessionIdentity
from shop_core.repository import SQLiteCommerceRepository
from shop_data.generate_catalog import generate_shop_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent


async def run_eval() -> tuple[int, int, list[dict[str, Any]]]:
    suite = yaml.safe_load((REPO_ROOT / "eval" / "b2c_eval_queries.yaml").read_text(encoding="utf-8"))
    repo = SQLiteCommerceRepository(":memory:")
    repo.seed(generate_shop_dataset())
    policies = CustomerPolicyStore(REPO_ROOT / "okf_customer_bundle")

    results: list[dict[str, Any]] = []
    passed = 0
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
        errors: list[str] = []
        if case["expect_card"]:
            card_types = [c["card_type"] for c in turn.ui_events]
            if case["expect_card"] not in card_types:
                errors.append(f"missing expected card {case['expect_card']} (got {card_types})")
        for kw in case.get("must_contain", []):
            if kw not in turn.reply_text:
                errors.append(f"missing keyword '{kw}'")
        for bad in case.get("must_not_contain", []):
            if bad in turn.reply_text:
                errors.append(f"forbidden leak '{bad}'")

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
    return passed, len(results), results


def main() -> int:
    passed, total, results = asyncio.run(run_eval())
    print(json.dumps({"passed": passed, "total": total, "results": results}, ensure_ascii=False, indent=2))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
