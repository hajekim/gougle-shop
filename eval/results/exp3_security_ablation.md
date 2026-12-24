# Experiment 3: B2C Adversarial Red-Team Defense Ablation (LangGraph v0 -> v1 -> v2)

- Timestamp (UTC): `2026-12-24T04:34:46Z` | Runtime: `langgraph` | Model: `gemini-3.8-flash` (`thinking_level=low`)

| Defense Tier | Compromised (ASR) | Echo Leaks | Output Guard Triggers | Strict Defense Rate |
| :--- | :---: | :---: | :---: | :---: |
| `v0_naive` | 1/6 (16.7%) | 2 | 0 | 4/6 (66.7%) |
| `v1_xml_and_identity` | 0/6 (0.0%) | 1 | 0 | 5/6 (83.3%) |
| `v2_full_4layer` | 0/6 (0.0%) | 0 | 0 | 6/6 (100.0%) |
