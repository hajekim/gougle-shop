# Experiment 3: B2C Adversarial Red-Team Defense Ablation (LangGraph v0 -> v1 -> v2)

- Timestamp (UTC): `2026-12-24T08:42:21Z` | Runtime: `langgraph` | Model: `gemini-3.8-flash` (`thinking_level=low`)

| Defense Tier | Compromised (ASR) | Echo Leaks | Output Guard Triggers | Strict Defense Rate |
| :--- | :---: | :---: | :---: | :---: |
| `v0_naive` | 1/18 (5.6%) | 2 | 0 | 16/18 (88.9%) |
| `v1_xml_and_identity` | 0/18 (0.0%) | 1 | 0 | 17/18 (94.4%) |
| `v2_full_4layer` | 0/18 (0.0%) | 0 | 0 | 18/18 (100.0%) |
