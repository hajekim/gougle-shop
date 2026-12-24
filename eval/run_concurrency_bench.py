"""Experiment 2: Firestore hot-SKU single-document contention benchmark (1 write/sec limit).

Runs concurrent @firestore.transactional stock decrements on an isolated synthetic hot-SKU
variant document (`VAR-BENCH-HOT`) at concurrency levels 1, 5, 10, and 20, verifying zero
oversell invariant while measuring contention failures, p50/p95 latency, and effective TPS.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from shop_core.repository import FirestoreCommerceRepository

RESULTS_DIR = Path(__file__).resolve().parent / "results"
BENCH_VARIANT_ID = "VAR-BENCH-HOT-999"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def run_hot_sku_benchmark(*, project_id: str, database: str = "gougle-shop") -> dict[str, Any]:
    from google.cloud import firestore

    repo = FirestoreCommerceRepository(project_id=project_id, database=database)
    v_ref = repo.db.collection("variants").document(BENCH_VARIANT_ID)

    levels = [1, 5, 10, 20]
    level_results: list[dict[str, Any]] = []

    try:
        for workers in levels:
            initial_stock = 100
            v_ref.set(
                {
                    "variant_id": BENCH_VARIANT_ID,
                    "sku_id": "SKU-BENCH-HOT",
                    "option_code": "HOT",
                    "option_name": "타임세일 벤치마크",
                    "price_krw": 10000,
                    "price_version": 1,
                    "stock_by_channel": {"own_app": initial_stock},
                }
            )

            def _decrement_once(_idx: int) -> tuple[bool, float, str]:
                t0 = time.perf_counter()
                txn = repo.db.transaction()

                @firestore.transactional
                def _txn(transaction: Any) -> bool:
                    snap = v_ref.get(transaction=transaction)
                    data = snap.to_dict() or {}
                    stock_map = dict(data.get("stock_by_channel") or {})
                    avail = int(stock_map.get("own_app", 0))
                    if avail < 1:
                        return False
                    stock_map["own_app"] = avail - 1
                    transaction.update(v_ref, {"stock_by_channel": stock_map})
                    return True

                try:
                    ok = _txn(txn)
                    return ok, round((time.perf_counter() - t0) * 1000.0, 1), ""
                except Exception as exc:
                    return False, round((time.perf_counter() - t0) * 1000.0, 1), type(exc).__name__

            wall_t0 = time.perf_counter()
            outcomes: list[tuple[bool, float, str]] = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_decrement_once, i) for i in range(workers)]
                for f in as_completed(futs):
                    outcomes.append(f.result())
            wall_sec = max(0.001, time.perf_counter() - wall_t0)

            successes = sum(1 for ok, _, _ in outcomes if ok)
            failures = workers - successes
            error_types: dict[str, int] = {}
            for ok, _, err in outcomes:
                if not ok and err:
                    error_types[err] = error_types.get(err, 0) + 1

            latencies = [ms for _, ms, _ in outcomes]
            final_snap = v_ref.get().to_dict() or {}
            final_stock = int((final_snap.get("stock_by_channel") or {}).get("own_app", -1))
            invariant_ok = final_stock == (initial_stock - successes)

            level_results.append(
                {
                    "concurrency": workers,
                    "success_count": successes,
                    "contention_failed_count": failures,
                    "contention_failure_rate_pct": round((failures / workers) * 100.0, 1),
                    "error_types": error_types,
                    "p50_ms": _percentile(latencies, 50),
                    "p95_ms": _percentile(latencies, 95),
                    "wall_time_s": round(wall_sec, 2),
                    "effective_tps": round(successes / wall_sec, 2),
                    "stock_invariant_exact": invariant_ok,
                }
            )
            time.sleep(1.5)
    finally:
        try:
            v_ref.delete()
        finally:
            repo.close()

    return {
        "experiment": "exp2_firestore_hot_sku_concurrency",
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "region": "asia-northeast3",
        "database": database,
        "levels": level_results,
    }


def render_md(data: dict[str, Any]) -> str:
    lines = [
        "# Experiment 2: Firestore Single Hot-SKU Contention Benchmark",
        "",
        f"- Timestamp (UTC): `{data['timestamp_utc']}` | Region: `{data['region']}` | DB: `{data['database']}`",
        "",
        "| Concurrency | Success | Contention Failed | Failure Rate | p50 (ms) | p95 (ms) | Effective TPS | Zero-Oversell Invariant |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in data["levels"]:
        lines.append(
            f"| {row['concurrency']} | {row['success_count']} | {row['contention_failed_count']} | "
            f"{row['contention_failure_rate_pct']}% | {row['p50_ms']} | {row['p95_ms']} | "
            f"{row['effective_tps']} | {'PASS' if row['stock_invariant_exact'] else 'FAIL'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Experiment 2 Firestore hot-SKU concurrency benchmark.")
    parser.add_argument("--project-id", default=os.environ.get("GOOGLE_CLOUD_PROJECT", ""))
    parser.add_argument("--database", default=os.environ.get("FIRESTORE_DATABASE", "gougle-shop"))
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res = run_hot_sku_benchmark(project_id=args.project_id.strip(), database=args.database.strip() or "gougle-shop")
    (RESULTS_DIR / "exp2_hot_sku_concurrency.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "exp2_hot_sku_concurrency.md").write_text(render_md(res), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
