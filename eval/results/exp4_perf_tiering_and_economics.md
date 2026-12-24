# Experiment 4: Latency, Streaming TTFT, 2-Tier LangGraph Routing & Unit Economics

- Timestamp (UTC): `2026-12-24T05:58:42Z` | Runtime: `langgraph` | Backend: `firestore (gougle-shop)`

## 1. Profile Comparison (8 Core B2C + Red-Team Cases)

| Profile | Pass | Card Acc. | Red-Team | First Feedback p50 | TTFT p50 | Total p50 | Total p95 | Thoughts Tok | $/1K Turns (2026 / 2027) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-3.8-flash_buffered_default` | 8/8 (100.0%) | 100.0% | 100.0% | 11330.5 ms | 11330.5 ms | 11330.5 ms | 17087.5 ms | 5,939 | $6.79 / $13.581 |
| `gemini-3.8-flash_sse_low` | 8/8 (100.0%) | 100.0% | 100.0% | 3168.7 ms | 5622.2 ms | 7243.4 ms | 9989.4 ms | 25 | $3.908 / $7.816 |
| `gemini-3.8-flash_sse_budget0` | 8/8 (100.0%) | 100.0% | 100.0% | 3571.5 ms | 6373.5 ms | 8284.4 ms | 10814.7 ms | 262 | $4.048 / $8.097 |
| `gemini-3.5-flash-lite_sse` | 8/8 (100.0%) | 100.0% | 100.0% | 2213.2 ms | 4341.4 ms | 4767.2 ms | 5469.5 ms | 0 | $1.711 / $1.711 |
| `gemini-4-hydrogen_sse_low` | 8/8 (100.0%) | 100.0% | 100.0% | 3044.9 ms | 6811.3 ms | 7803.6 ms | 35982.0 ms | 1,849 | $10.033 / $10.033 |
| `gemini-helium_sse_low` | 8/8 (100.0%) | 100.0% | 100.0% | 3790.7 ms | 8548.7 ms | 9860.2 ms | 13866.7 ms | 1,705 | $10.54 / $10.54 |
| `gemini-helium_sse_minimal` | 8/8 (100.0%) | 100.0% | 100.0% | 3129.1 ms | 6773.2 ms | 8749.8 ms | 12411.3 ms | 0 | $8.639 / $8.639 |
| `hybrid_router_langgraph` | 8/8 (100.0%) | 100.0% | 100.0% | 3011.1 ms | 5597.7 ms | 6866.4 ms | 15006.6 ms | 0 | $3.386 / $6.091 |
| `hybrid_router_helium` | 8/8 (100.0%) | 100.0% | 100.0% | 2436.4 ms | 5661.6 ms | 5998.3 ms | 12712.0 ms | 1,237 | $7.231 / $7.231 |

## 2. 5-Turn Cross-Instance FirestoreCheckpointSaver Journey: 5/5 PASS

| Turn | Label | Routed Model | Pass | First Feedback (ms) | TTFT (ms) | Total (ms) | Cards |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `T1_RECOMMEND` | `gemini-3.5-flash-lite` | PASS | 2732.8 | 6128.1 | 7208.7 | `product_carousel` |
| 2 | `T2_COMPARE` | `gemini-3.8-flash` | PASS | 4159.0 | 13983.2 | 13983.2 | `comparison_card` |
| 3 | `T3_ADD_CART` | `gemini-3.5-flash-lite` | PASS | 2892.7 | 6068.7 | 7064.7 | `checkout_confirm_card` |
| 4 | `T4_FREE_SHIPPING` | `gemini-3.8-flash` | PASS | 5132.9 | 8544.9 | 10426.6 | `shipping_fill_card` |
| 5 | `T5_MEMORY_AND_QUOTE` | `gemini-3.8-flash` | PASS | 7863.9 | 7863.9 | 9567.9 | `-` |

## 3. B2C Unit Economics (100K DAU / 1,000,000 Monthly Interactions)

| Profile | Pure-LLM 1M (2026) | Dual-Lane 30% LLM (2026) | Savings | Dual-Lane 30% LLM (2027 Std) |
| :--- | :---: | :---: | :---: | :---: |
| `gemini-3.8-flash_buffered_default` | $10,929.73 | $3,282.29 | 70.0% | $6,541.97 |
| `gemini-3.8-flash_sse_low` | $6,318.53 | $1,898.93 | 69.9% | $3,774.77 |
| `gemini-3.8-flash_sse_budget0` | $6,542.53 | $1,966.13 | 69.9% | $3,909.65 |
| `gemini-3.5-flash-lite_sse` | $2,803.33 | $844.37 | 69.9% | $844.37 |
| `gemini-4-hydrogen_sse_low` | $16,118.53 | $4,838.93 | 70.0% | $4,838.93 |
| `gemini-helium_sse_low` | $16,929.73 | $5,082.29 | 70.0% | $5,082.29 |
| `gemini-helium_sse_minimal` | $13,888.13 | $4,169.81 | 70.0% | $4,169.81 |
| `hybrid_router_langgraph` | $5,483.33 | $1,648.37 | 69.9% | $2,946.77 |
| `hybrid_router_helium` | $11,635.33 | $3,493.97 | 70.0% | $3,493.97 |
