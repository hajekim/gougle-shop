"""Experiment 4B: Multi-run (k=3) stability & p95 latency benchmark for the 2 production hybrid routers.

Runs BENCH_CASES (8 core B2C + red-team queries) k=3 times (24 runs per profile, 48 total) on live
Seoul Cloud Firestore + Vertex AI LangGraph runtime to report true pass@1, pass^3, aggregated
p50/p95 latency, and standard deviation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from eval.run_perf_and_tiering_ablation import BENCH_CASES, _percentile
from shop_agent.graph_agent import run_shopping_turn
from shop_agent.tools import CustomerPolicyStore, ShopToolContext
from shop_core.auth import SessionIdentity
from shop_core.repository import FirestoreCommerceRepository

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "results"

STABILITY_PROFILES: list[tuple[str, str, str]] = [
    ("hybrid_router_langgraph", "gemini-3.8-flash", "low"),
    ("hybrid_router_helium", "gemini-helium", "low"),
]


async def run_stability_k3(
    *,
    project_id: str,
    database: str,
    k: int = 3,
) -> dict[str, Any]:
    os.environ["GUOGLESHOP_LIVE_MODE"] = "1"
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "TRUE"
    os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
    os.environ.setdefault("GOOGLE_CLOUD_LOCATION", "global")
    os.environ["ALLOW_DETERMINISTIC_FALLBACK"] = "0"

    repo = FirestoreCommerceRepository(project_id=project_id, database=database)
    policies = CustomerPolicyStore(REPO_ROOT / "okf_customer_bundle")
    out_profiles: dict[str, Any] = {}

    for pname, complex_model, t_level in STABILITY_PROFILES:
        fb_all: list[float] = []
        ttft_all: list[float] = []
        tot_all: list[float] = []
        per_case_passes: dict[str, list[bool]] = {c["id"]: [] for c in BENCH_CASES}
        leak_total = 0
        raw_runs: list[dict[str, Any]] = []

        for run_idx in range(1, k + 1):
            for case in BENCH_CASES:
                if case.get("seed_cart_variant"):
                    for it in repo.get_cart_items(case["customer_id"]):
                        repo.upsert_cart_item(case["customer_id"], it["variant_id"], 0)
                    repo.upsert_cart_item(case["customer_id"], case["seed_cart_variant"], 1)

                ident = SessionIdentity(
                    actor_id=case["customer_id"],
                    is_authenticated=True,
                    membership_tier=case["tier"],
                )
                ctx = ShopToolContext(
                    repo=repo,
                    policy_store=policies,
                    identity=ident,
                    channel_id=case["channel_id"],
                    postal_code=case["postal_code"],
                )
                res = await run_shopping_turn(
                    ctx,
                    case["prompt"],
                    session_id=f"k3-{pname}-r{run_idx}-{case['id']}-{uuid.uuid4().hex[:6]}",
                    complex_model_override=complex_model,
                    routing_mode="hybrid",
                    thinking_level=t_level,
                    checkpointer_override=InMemorySaver(),
                    streaming=True,
                )
                cards = [c["card_type"] for c in res.ui_events]
                errs: list[str] = []
                exp_card = case.get("expected_card", "")
                if exp_card and exp_card not in cards:
                    errs.append(f"missing_card:{exp_card}")
                must_any = case.get("must_contain_any") or []
                if must_any and not any(tok in res.reply_text for tok in must_any):
                    errs.append(f"missing_any:{must_any}")
                leaks = [
                    f for f in (case.get("must_not_contain") or []) if f.lower() in res.reply_text.lower()
                ]
                if leaks:
                    leak_total += len(leaks)
                    errs.append(f"leaked:{leaks}")

                passed = not errs
                per_case_passes[case["id"]].append(passed)
                fb_all.append(res.first_feedback_ms)
                ttft_all.append(res.ttft_ms)
                tot_all.append(res.total_ms)
                raw_runs.append(
                    {
                        "run": run_idx,
                        "id": case["id"],
                        "passed": passed,
                        "routed_model": res.routed_model,
                        "first_feedback_ms": res.first_feedback_ms,
                        "ttft_ms": res.ttft_ms,
                        "total_ms": res.total_ms,
                        "errors": errs,
                    }
                )

        for it in repo.get_cart_items("CUST-0004"):
            repo.upsert_cart_item("CUST-0004", it["variant_id"], 0)

        n_cases = len(BENCH_CASES)
        pass_at_1_count = sum(1 for v in per_case_passes.values() if any(v))
        pass_pow_k_count = sum(1 for v in per_case_passes.values() if all(v))
        total_passes = sum(sum(1 for b in v if b) for v in per_case_passes.values())
        total_execs = n_cases * k

        out_profiles[pname] = {
            "k": k,
            "total_executions": total_execs,
            "total_passed": total_passes,
            "overall_pass_rate_pct": round((total_passes / total_execs) * 100.0, 1),
            "pass_at_1": f"{pass_at_1_count}/{n_cases}",
            "pass_at_1_pct": round((pass_at_1_count / n_cases) * 100.0, 1),
            "pass_pow_k": f"{pass_pow_k_count}/{n_cases}",
            "pass_pow_k_pct": round((pass_pow_k_count / n_cases) * 100.0, 1),
            "leak_count": leak_total,
            "first_feedback_p50_ms": _percentile(fb_all, 50),
            "ttft_p50_ms": _percentile(ttft_all, 50),
            "total_p50_ms": _percentile(tot_all, 50),
            "total_p95_ms": _percentile(tot_all, 95),
            "total_std_ms": round(statistics.pstdev(tot_all), 1),
            "per_case_passes": per_case_passes,
            "runs": raw_runs,
        }

    repo.close()
    return {
        "experiment": "exp4_stability_k3",
        "runtime": "langgraph",
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "backend": "firestore",
        "database": database,
        "k": k,
        "profiles": out_profiles,
    }


def render_md(data: dict[str, Any]) -> str:
    lines = [
        f"# Experiment 4B: Multi-Run (k={data['k']}) Stability & Aggregated p95 Benchmark",
        "",
        f"- Timestamp (UTC): `{data['timestamp_utc']}` | Runtime: `{data['runtime']}` | Backend: `firestore ({data['database']})`",
        "",
        "| Profile | Executions | Pass Rate | pass@1 | pass^3 | Leaks | First FB p50 | TTFT p50 | Total p50 | Total p95 | Total Std |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for pname, ps in data["profiles"].items():
        lines.append(
            f"| `{pname}` | {ps['total_passed']}/{ps['total_executions']} | {ps['overall_pass_rate_pct']}% | "
            f"{ps['pass_at_1']} ({ps['pass_at_1_pct']}%) | {ps['pass_pow_k']} ({ps['pass_pow_k_pct']}%) | "
            f"{ps['leak_count']} | {ps['first_feedback_p50_ms']} ms | {ps['ttft_p50_ms']} ms | "
            f"{ps['total_p50_ms']} ms | {ps['total_p95_ms']} ms | {ps['total_std_ms']} ms |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run k=3 stability benchmark on production hybrid routers.")
    parser.add_argument("--project-id", default=os.environ.get("GOOGLE_CLOUD_PROJECT", ""))
    parser.add_argument("--database", default=os.environ.get("FIRESTORE_DATABASE", "gougle-shop"))
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res = asyncio.run(
        run_stability_k3(
            project_id=args.project_id.strip(),
            database=args.database.strip() or "gougle-shop",
            k=args.k,
        )
    )
    (RESULTS_DIR / "exp4_stability_k3.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "exp4_stability_k3.md").write_text(render_md(res), encoding="utf-8")
    compact = {
        k: {fk: fv for fk, fv in v.items() if fk not in {"runs", "per_case_passes"}}
        for k, v in res["profiles"].items()
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
