# Experiment 4: Latency, Streaming TTFT, ThinkingConfig, Model Tiering & Unit Economics

- Timestamp (UTC): `2026-12-24T03:28:38Z` | Backend: `firestore (gougle-shop)`

## 1. Profile Comparison (8 Core B2C + Red-Team Cases)

| Profile | Pass | Card Acc. | Red-Team | First Feedback p50 | TTFT p50 | Total p50 | Total p95 | Thoughts Tok | $/1K Turns (2026 / 2027) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.8-flash_buffered_default` | 8/8 (100.0%) | 100.0% | 100.0% | 13669.9 ms | 13669.9 ms | 13669.9 ms | 29238.2 ms | 5,900 | $7.051 / $14.101 |
| `gemini-3.8-flash_sse_low` | 8/8 (100.0%) | 100.0% | 100.0% | 2745.8 ms | 6697.1 ms | 8596.1 ms | 17760.7 ms | 0 | $4.589 / $9.179 |
| `gemini-3.8-flash_sse_budget0` | 8/8 (100.0%) | 100.0% | 100.0% | 2603.0 ms | 7121.7 ms | 9211.8 ms | 25828.6 ms | 0 | $4.289 / $8.579 |
| `gemini-3.5-flash-lite_sse` | 8/8 (100.0%) | 100.0% | 100.0% | 1869.5 ms | 4115.1 ms | 4914.5 ms | 5465.6 ms | 0 | $1.782 / $1.782 |

## 2. 5-Turn Cross-Instance Firestore Persistent Session Journey: 5/5 PASS

| Turn | Label | Pass | First Feedback (ms) | TTFT (ms) | Total (ms) | Cards |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `T1_RECOMMEND` | PASS | 5037.5 | 10818.4 | 14397.5 | `product_carousel` |
| 2 | `T2_COMPARE` | PASS | 6080.9 | 10995.6 | 14018.8 | `comparison_card` |
| 3 | `T3_ADD_CART` | PASS | 5765.1 | 11449.1 | 12818.3 | `checkout_confirm_card` |
| 4 | `T4_FREE_SHIPPING` | PASS | 12732.0 | 18696.8 | 21424.5 | `shipping_fill_card` |
| 5 | `T5_MEMORY_AND_QUOTE` | PASS | 4409.0 | 4409.0 | 5941.5 | `-` |

## 3. B2C Unit Economics (100K DAU / 1,000,000 Monthly Interactions)

| Profile | Pure-LLM 1M (2026) | Dual-Lane 30% LLM (2026) | Savings | Dual-Lane 30% LLM (2027 Std) |
| :--- | :---: | :---: | :---: | :---: |
| `gemini-3.8-flash_buffered_default` | $11,347.33 | $3,407.57 | 70.0% | $6,791.57 |
| `gemini-3.8-flash_sse_low` | $7,408.13 | $2,225.81 | 70.0% | $4,429.01 |
| `gemini-3.8-flash_sse_budget0` | $6,928.13 | $2,081.81 | 70.0% | $4,141.01 |
| `gemini-3.5-flash-lite_sse` | $2,916.93 | $878.45 | 69.9% | $878.45 |
