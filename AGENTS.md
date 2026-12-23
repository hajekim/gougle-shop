# AGENTS.md — Coding Agent Guide for `gougle-shop`

## Architecture Overview
B2C Customer-Facing AI Shopping Agent for GuogleStore (companion to B2E `hajekim/gougle-store`):
- `shop_data/`: Deterministic 60-product / 140+ variant SKU / 185-review (incl. 5 UGC indirect prompt-injection reviews) generator (`generate_catalog.py`) and customer-only OKF v0.3 validator (`validate_customer_okf.py`).
- `okf_customer_bundle/`: Customer-facing policies only (`audience: customer`, zero internal `cost_krw`, `supplier_id`, or internal incident/draft docs).
- `shop_core/`: Zero-Trust deterministic Korean retail pricing/shipping/coupon/partial-return engine (`pricing.py`), HMAC-signed session auth (`auth.py` — prevents BOLA/IDOR), and dual `CommerceRepository` (`SQLiteCommerceRepository` for `$0` local/CI + `FirestoreCommerceRepository` for live 768-d pre-filtered vector search & ACID transactions).
- `tests/`: Zero-billing unit & concurrency stress tests (`test_phase1_commerce.py`).

## Commands
```bash
.venv/bin/python -m shop_data.generate_catalog --out-dir generated
.venv/bin/python -m shop_data.validate_customer_okf okf_customer_bundle --manifest-out generated/okf_customer_manifest.json
.venv/bin/python -m pytest tests/ -v
```

## Non-Negotiable Rules
1. Never expose B2E internal fields (`cost_krw`, `supplier_id`, `is_internal_test`, `SUP-OEM-01`, internal settlement hold) in customer schemas or prompts.
2. Never accept `customer_id` from LLM tool arguments; inject exclusively from verified session tokens (`shop_core/auth.py`).
3. Always recompute final prices, coupons, shipping fees, and `cart_hash` server-side inside ACID transactions.
4. Keep `gemini-embedding-001` at `output_dimensionality=768` (Firestore vector search max is 2,048).
