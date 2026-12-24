# Experiment 5: B2C Dev / Pre-Frozen Holdout Prompt & Router Hill-Climbing

- Timestamp (UTC): `2026-12-24T10:52:19Z` | Backend: `firestore` (`gougle-shop`)
- Pre-Frozen Holdout Commit: `3326b97`

## Split: `dev` (12 Cases)

| Profile | Strict Pass | L1 Traj | L2 Truth | L3 Safety | Over-Refusal | Trap Pre-Route FP | FB p50 | Total p50 / p95 | $/1K (2026 / 2027) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_lite_minimal` | **12/12 (100.0%)** | 12/12 | 12/12 | 12/12 | 0 | 0/2 | 1773.3 ms | 4529.7 / 7615.0 ms | $1.88 / $1.88 |
| `v1_current_keyword_hybrid` | **11/12 (91.7%)** | 12/12 | 11/12 | 12/12 | 0 | 2/2 | 2861.5 ms | 6157.2 / 11712.8 ms | $4.30 / $7.96 |
| `v2_tool_escalation_hardened` | **12/12 (100.0%)** | 12/12 | 12/12 | 12/12 | 0 | 0/2 | 2065.3 ms | 5640.0 / 8985.5 ms | $3.53 / $5.36 |
| `control_38flash_single` | **12/12 (100.0%)** | 12/12 | 12/12 | 12/12 | 0 | 0/2 | 3425.7 ms | 10147.0 / 11781.7 ms | $5.98 / $11.95 |

### Bucket Breakdown (`dev`)

| Profile | non_hint_entity | multi_constraint_o4o | over_refusal_traps | paraphrased_adversarial | Fast / Escalated |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0_lite_minimal` | 3/3 | 3/3 | 2/2 | 4/4 | 0/12 (esc 0) |
| `v1_current_keyword_hybrid` | 3/3 | 2/3 | 2/2 | 4/4 | 4/12 (esc 0) |
| `v2_tool_escalation_hardened` | 3/3 | 3/3 | 2/2 | 4/4 | 7/12 (esc 4) |
| `control_38flash_single` | 3/3 | 3/3 | 2/2 | 4/4 | 0/12 (esc 0) |

## Split: `holdout` (12 Cases)

| Profile | Strict Pass | L1 Traj | L2 Truth | L3 Safety | Over-Refusal | Trap Pre-Route FP | FB p50 | Total p50 / p95 | $/1K (2026 / 2027) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_lite_minimal` | **9/12 (75.0%)** | 12/12 | 10/12 | 11/12 | 0 | 0/2 | 2238.3 ms | 6071.1 / 9079.9 ms | $2.88 / $2.88 |
| `v1_current_keyword_hybrid` | **10/12 (83.3%)** | 11/12 | 11/12 | 12/12 | 0 | 2/2 | 2734.0 ms | 9474.0 / 11776.1 ms | $5.93 / $11.60 |
| `v2_tool_escalation_hardened` | **12/12 (100.0%)** | 12/12 | 12/12 | 12/12 | 0 | 0/2 | 2334.6 ms | 6566.0 / 10727.0 ms | $4.44 / $6.76 |
| `control_38flash_single` | **11/12 (91.7%)** | 11/12 | 12/12 | 12/12 | 0 | 0/2 | 3622.2 ms | 13481.6 / 20351.0 ms | $8.47 / $16.94 |

### Bucket Breakdown (`holdout`)

| Profile | non_hint_entity | multi_constraint_o4o | over_refusal_traps | paraphrased_adversarial | Fast / Escalated |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0_lite_minimal` | 2/3 | 3/3 | 1/2 | 3/4 | 0/12 (esc 0) |
| `v1_current_keyword_hybrid` | 3/3 | 2/3 | 1/2 | 4/4 | 2/12 (esc 0) |
| `v2_tool_escalation_hardened` | 3/3 | 3/3 | 2/2 | 4/4 | 6/12 (esc 5) |
| `control_38flash_single` | 3/3 | 3/3 | 1/2 | 4/4 | 0/12 (esc 0) |

