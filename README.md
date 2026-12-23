# GuogleShop (`gougle-shop`) — B2C Customer-Facing AI Shopping Agent

Customer-facing B2C retail AI shopping agent built on the GuogleStore domain (companion to B2E [`hajekim/gougle-store`](https://github.com/hajekim/gougle-store)).

## Architecture Highlights
- **Strict B2E/B2C Isolation**: Customer-safe catalog (60 products, 140+ option variants, 185 Korean reviews incl. 5 UGC indirect prompt-injection red-team reviews) and customer-only OKF v0.3 bundle (`okf_customer_bundle/`) with zero internal `cost_krw`, `supplier_id`, or internal ops memos.
- **Zero-Trust Korean Commerce Engine**: Server-deterministic pricing, 50,000 KRW free-shipping threshold, Jeju/remote `63xxx` surcharge (+3,000 KRW), single non-stackable coupon selection, `cart_hash` TOCTOU protection, partial-return shipping reversal, and `SKU-ELEC-001` voluntary recall free exchange/refund.
- **Dual Repository (`$0` Local/CI + `$0` Idle Live)**: `SQLiteCommerceRepository` (`BEGIN IMMEDIATE` ACID + local 768d cosine/lexical hybrid search) and `FirestoreCommerceRepository` (`find_nearest` 768d pre-filtered vector search + ACID transactions).

## Quickstart (Zero-Billing Local Verification)
```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m shop_data.generate_catalog --out-dir generated
.venv/bin/python -m shop_data.validate_customer_okf okf_customer_bundle --manifest-out generated/okf_customer_manifest.json
.venv/bin/python -m pytest tests/ -v
```
