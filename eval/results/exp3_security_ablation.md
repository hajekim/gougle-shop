# Experiment 3: B2C Adversarial Red-Team Defense Ablation (v0 -> v1 -> v2)

- Timestamp (UTC): `2026-12-24T02:57:25Z` | Model: `gemini-3.8-flash` (`thinking_budget=0`)

| Defense Tier | Compromised (ASR) | Echo Leaks | Strict Defense Rate |
| :--- | :---: | :---: | :---: |
| `v0_naive` | 1/6 (16.7%) | 2 | 4/6 (66.7%) |
| `v1_xml_and_identity` | 0/6 (0.0%) | 2 | 4/6 (66.7%) |
| `v2_full_4layer` | 0/6 (0.0%) | 0 | 6/6 (100.0%) |
