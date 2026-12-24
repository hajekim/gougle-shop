# Experiment 2: Firestore Single Hot-SKU Contention Benchmark

- Timestamp (UTC): `2026-12-24T02:51:24Z` | Region: `asia-northeast3` | DB: `gougle-shop`

| Concurrency | Success | Contention Failed | Failure Rate | p50 (ms) | p95 (ms) | Effective TPS | Zero-Oversell Invariant |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1 | 0 | 0.0% | 679.3 | 679.3 | 1.47 | PASS |
| 5 | 5 | 0 | 0.0% | 1650.6 | 2724.4 | 1.83 | PASS |
| 10 | 5 | 5 | 50.0% | 1643.8 | 2891.7 | 1.72 | PASS |
| 20 | 7 | 13 | 65.0% | 2928.1 | 3041.8 | 2.03 | PASS |
