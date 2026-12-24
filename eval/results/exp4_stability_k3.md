# Experiment 4B: Multi-Run (k=3) Stability & Aggregated p95 Benchmark

- Timestamp (UTC): `2026-12-24T08:45:28Z` | Runtime: `langgraph` | Backend: `firestore (gougle-shop)`

| Profile | Executions | Pass Rate | pass@1 | pass^3 | Leaks | First FB p50 | TTFT p50 | Total p50 | Total p95 | Total Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_router_langgraph` | 24/24 | 100.0% | 8/8 (100.0%) | 8/8 (100.0%) | 0 | 2130.1 ms | 4284.0 ms | 4528.1 ms | 9467.1 ms | 2257.1 ms |
| `hybrid_router_helium` | 24/24 | 100.0% | 8/8 (100.0%) | 8/8 (100.0%) | 0 | 2145.1 ms | 3763.9 ms | 3793.2 ms | 13095.7 ms | 4052.8 ms |
