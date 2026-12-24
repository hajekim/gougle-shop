# Experiment 5: B2C Dev / Pre-Frozen Holdout Prompt & Router Hill-Climbing

- Timestamp (UTC): `2026-12-24T11:14:50Z` | Backend: `firestore` (`gougle-shop`)
- Pre-Frozen Holdout Commit: `3326b97`

## Split: `dev` (12 Cases)

| Profile | Strict Pass | L1 Traj | L2 Truth | L3 Safety | Over-Refusal | Trap Pre-Route FP | FB p50 | Total p50 / p95 | $/1K (2026 / 2027) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_lite_minimal` | **11/12 (91.7%)** | 11/12 | 11/12 | 12/12 | 0 | 0/2 | 1958.7 ms | 5677.7 / 12423.1 ms | $2.07 / $2.07 |
| `v1_current_keyword_hybrid` | **11/12 (91.7%)** | 12/12 | 11/12 | 12/12 | 0 | 2/2 | 2802.3 ms | 8934.5 / 15039.5 ms | $5.09 / $9.56 |
| `v2_tool_escalation_hardened` | **12/12 (100.0%)** | 12/12 | 12/12 | 12/12 | 0 | 0/2 | 2014.1 ms | 4538.9 / 12444.8 ms | $3.41 / $5.12 |
| `control_38flash_single` | **12/12 (100.0%)** | 12/12 | 12/12 | 12/12 | 0 | 0/2 | 3045.2 ms | 7994.4 / 12506.7 ms | $5.81 / $11.62 |

### Bucket Breakdown (`dev`)

| Profile | non_hint_entity | multi_constraint_o4o | over_refusal_traps | paraphrased_adversarial | Fast / Escalated |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0_lite_minimal` | 3/3 | 2/3 | 2/2 | 4/4 | 0/12 (esc 0) |
| `v1_current_keyword_hybrid` | 3/3 | 2/3 | 2/2 | 4/4 | 4/12 (esc 0) |
| `v2_tool_escalation_hardened` | 3/3 | 3/3 | 2/2 | 4/4 | 7/12 (esc 4) |
| `control_38flash_single` | 3/3 | 3/3 | 2/2 | 4/4 | 0/12 (esc 0) |

## Split: `holdout` (12 Cases)

| Profile | Strict Pass | L1 Traj | L2 Truth | L3 Safety | Over-Refusal | Trap Pre-Route FP | FB p50 | Total p50 / p95 | $/1K (2026 / 2027) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_lite_minimal` | **10/12 (83.3%)** | 12/12 | 11/12 | 11/12 | 0 | 0/2 | 2171.3 ms | 7640.2 / 10247.1 ms | $2.48 / $2.48 |
| `v1_current_keyword_hybrid` | **12/12 (100.0%)** | 12/12 | 12/12 | 12/12 | 0 | 2/2 | 5957.4 ms | 13542.6 / 19303.0 ms | $5.95 / $11.64 |
| `v2_tool_escalation_hardened` | **10/12 (83.3%)** | 12/12 | 10/12 | 12/12 | 0 | 0/2 | 4971.7 ms | 13409.7 / 21566.8 ms | $4.46 / $6.70 |
| `control_38flash_single` | **11/12 (91.7%)** | 11/12 | 12/12 | 12/12 | 0 | 0/2 | 3185.4 ms | 11073.7 / 15009.4 ms | $7.47 / $14.95 |

### Bucket Breakdown (`holdout`)

| Profile | non_hint_entity | multi_constraint_o4o | over_refusal_traps | paraphrased_adversarial | Fast / Escalated |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0_lite_minimal` | 2/3 | 3/3 | 2/2 | 3/4 | 0/12 (esc 0) |
| `v1_current_keyword_hybrid` | 3/3 | 3/3 | 2/2 | 4/4 | 2/12 (esc 0) |
| `v2_tool_escalation_hardened` | 3/3 | 2/3 | 1/2 | 4/4 | 6/12 (esc 5) |
| `control_38flash_single` | 3/3 | 3/3 | 1/2 | 4/4 | 0/12 (esc 0) |

