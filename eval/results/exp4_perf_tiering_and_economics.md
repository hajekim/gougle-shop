# Experiment 4: Latency, Streaming TTFT, 2-Tier LangGraph Routing & Unit Economics

- Timestamp (UTC): `2026-12-24T05:05:20Z` | Runtime: `langgraph` | Backend: `firestore (gougle-shop)`

## 1. Profile Comparison (8 Core B2C + Red-Team Cases)

| Profile | Pass | Card Acc. | Red-Team | First Feedback p50 | TTFT p50 | Total p50 | Total p95 | Thoughts Tok | $/1K Turns (2026 / 2027) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.8-flash_buffered_default` | 8/8 (100.0%) | 100.0% | 100.0% | 11191.8 ms | 11191.8 ms | 11191.8 ms | 22883.8 ms | 5,957 | $6.777 / $13.554 |
| `gemini-3.8-flash_sse_low` | 8/8 (100.0%) | 100.0% | 100.0% | 2646.1 ms | 5987.0 ms | 7737.8 ms | 12199.9 ms | 554 | $4.189 / $8.378 |
| `gemini-3.8-flash_sse_budget0` | 8/8 (100.0%) | 100.0% | 100.0% | 4310.2 ms | 6862.6 ms | 8648.0 ms | 10870.9 ms | 0 | $3.927 / $7.855 |
| `gemini-3.5-flash-lite_sse` | 8/8 (100.0%) | 100.0% | 100.0% | 2086.3 ms | 4412.8 ms | 4941.3 ms | 6390.2 ms | 0 | $1.731 / $1.731 |
| `hybrid_router_langgraph` | 8/8 (100.0%) | 100.0% | 100.0% | 2665.3 ms | 5397.4 ms | 5880.1 ms | 10040.3 ms | 0 | $3.139 / $5.586 |

## 2. 5-Turn Cross-Instance FirestoreCheckpointSaver Journey: 5/5 PASS

| Turn | Label | Routed Model | Pass | First Feedback (ms) | TTFT (ms) | Total (ms) | Cards |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `T1_RECOMMEND` | `gemini-3.5-flash-lite` | PASS | 2955.3 | 5479.1 | 6574.4 | `product_carousel` |
| 2 | `T2_COMPARE` | `gemini-3.8-flash` | PASS | 3750.6 | 9166.3 | 13009.9 | `comparison_card` |
| 3 | `T3_ADD_CART` | `gemini-3.5-flash-lite` | PASS | 2909.1 | 6090.0 | 7087.5 | `checkout_confirm_card` |
| 4 | `T4_FREE_SHIPPING` | `gemini-3.8-flash` | PASS | 5280.6 | 10483.7 | 12586.3 | `shipping_fill_card` |
| 5 | `T5_MEMORY_AND_QUOTE` | `gemini-3.8-flash` | PASS | 4242.6 | 4242.6 | 6086.3 | `-` |

## 3. B2C Unit Economics (100K DAU / 1,000,000 Monthly Interactions)

| Profile | Pure-LLM 1M (2026) | Dual-Lane 30% LLM (2026) | Savings | Dual-Lane 30% LLM (2027 Std) |
| :--- | :---: | :---: | :---: | :---: |
| `gemini-3.8-flash_buffered_default` | $10,908.93 | $3,276.05 | 70.0% | $6,529.01 |
| `gemini-3.8-flash_sse_low` | $6,768.13 | $2,033.81 | 70.0% | $4,044.53 |
| `gemini-3.8-flash_sse_budget0` | $6,348.93 | $1,908.05 | 69.9% | $3,793.49 |
| `gemini-3.5-flash-lite_sse` | $2,835.33 | $853.97 | 69.9% | $853.97 |
| `hybrid_router_langgraph` | $5,088.13 | $1,529.81 | 69.9% | $2,704.37 |
