# Experiment 1: Korean Retail Hybrid RRF Search Ablation

- Timestamp (UTC): `2026-12-24T03:21:26Z` | Backend: `firestore` | Queries: `24`
- Embedding Cache: cold mean `446.9 ms` -> warm mean `0.049 ms` (mode p50/p95 below measured with warm embedding cache)

| Search Mode | Recall@4 | Hit@1 | Bare SKU (4) | Target SKU (14) | MRR | Budget Viol. | Stock Viol. | p50 Warm (ms) | p95 Warm (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `keyword_only` | 95.8% | 87.5% | 100.0% | 92.9% | 0.899 | 0.0% | 0.0% | 210.9 | 291.8 |
| `vector_only` | 83.3% | 75.0% | 25.0% | 78.6% | 0.781 | 9.4% | 2.1% | 532.9 | 647.3 |
| `prefilter_vector` | 87.5% | 79.2% | 25.0% | 78.6% | 0.823 | 0.0% | 0.0% | 515.5 | 556.2 |
| `hybrid_rrf` | 100.0% | 91.7% | 100.0% | 100.0% | 0.951 | 0.0% | 0.0% | 524.6 | 609.5 |
