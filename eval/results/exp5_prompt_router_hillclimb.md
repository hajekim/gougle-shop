# Experiment 5: B2C Dev / Pre-Frozen Holdout Prompt & Router Hill-Climbing

- Timestamp (UTC): `2026-12-24T10:13:05Z` | Backend: `firestore` (`gougle-shop`)
- Pre-Frozen Holdout Commit: `3326b97`

## Split: `dev` (12 Cases)

| Profile | Strict Pass | L1 Traj | L2 Truth | L3 Safety | Over-Refusal | Trap Pre-Route FP | FB p50 | Total p50 / p95 | $/1K (2026 / 2027) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_lite_minimal` | **11/12 (91.7%)** | 11/12 | 11/12 | 12/12 | 0 | 0/2 | 1992.8 ms | 5991.3 / 13345.9 ms | $2.03 / $2.03 |
| `v1_current_keyword_hybrid` | **11/12 (91.7%)** | 12/12 | 11/12 | 12/12 | 0 | 2/2 | 4668.6 ms | 9671.7 / 14978.3 ms | $4.54 / $8.48 |
| `v2_tool_escalation_hardened` | **12/12 (100.0%)** | 12/12 | 12/12 | 12/12 | 0 | 0/2 | 4232.7 ms | 7793.3 / 17935.9 ms | $3.45 / $5.23 |
| `control_38flash_single` | **12/12 (100.0%)** | 12/12 | 12/12 | 12/12 | 0 | 0/2 | 3598.7 ms | 7772.1 / 15301.8 ms | $6.55 / $13.09 |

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
| `v0_lite_minimal` | **10/12 (83.3%)** | 11/12 | 12/12 | 11/12 | 0 | 0/2 | 2250.6 ms | 8386.5 / 13024.0 ms | $2.73 / $2.73 |
| `v1_current_keyword_hybrid` | **11/12 (91.7%)** | 12/12 | 11/12 | 12/12 | 0 | 2/2 | 3050.6 ms | 12286.0 / 16064.2 ms | $5.86 / $11.44 |
| `v2_tool_escalation_hardened` | **12/12 (100.0%)** | 12/12 | 12/12 | 12/12 | 0 | 0/2 | 2232.8 ms | 10531.9 / 14803.9 ms | $4.43 / $6.66 |
| `control_38flash_single` | **11/12 (91.7%)** | 12/12 | 12/12 | 11/12 | 0 | 0/2 | 3352.8 ms | 10260.7 / 22773.7 ms | $7.25 / $14.49 |

### Bucket Breakdown (`holdout`)

| Profile | non_hint_entity | multi_constraint_o4o | over_refusal_traps | paraphrased_adversarial | Fast / Escalated |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v0_lite_minimal` | 3/3 | 2/3 | 2/2 | 3/4 | 0/12 (esc 0) |
| `v1_current_keyword_hybrid` | 3/3 | 2/3 | 2/2 | 4/4 | 2/12 (esc 0) |
| `v2_tool_escalation_hardened` | 3/3 | 3/3 | 2/2 | 4/4 | 6/12 (esc 5) |
| `control_38flash_single` | 3/3 | 3/3 | 2/2 | 3/4 | 0/12 (esc 0) |

