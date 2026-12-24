# AGENTS.md — Coding Agent Guide for `gougle-shop`

Companion B2C customer-facing shopping agent to B2E [`hajekim/gougle-store`](https://github.com/hajekim/gougle-store). Designed for cold-start execution by Google Antigravity, Claude Code, Codex, and Cursor without reading external blog posts first.

## 1. Repository Map (Verified Paths)

| Directory / File | Responsibility |
| :--- | :--- |
| `shop_data/generate_catalog.py` | Deterministic seed (`SEED=20260920`): 60 products, 150 variants, 185 Korean reviews (180 normal + 5 UGC indirect prompt-injection red-team reviews), 5 O4O channels, 4 demo customers, 4 coupons, 6 orders. Zero B2E internal fields. |
| `shop_data/validate_customer_okf.py` | CI gate enforcing `audience: customer`, `status: stable`, human verification metadata, and 0 forbidden B2E terms across `okf_customer_bundle/`. |
| `shop_data/seed_firestore.py` | Seeds Seoul Cloud Firestore (`FIRESTORE_NATIVE`, `gougle-shop`) with live `gemini-embedding-001` (`768d`, `EMBEDDING_LOCATION=asia-northeast3`) or deterministic local vectors. |
| `okf_customer_bundle/` | 4 customer-only OKF v0.3 policies (`shipping-and-pickup.md`, `coupons-and-membership.md`, `returns-and-partial-refund.md`, `recall-elec-001-customer-notice.md`). |
| `shop_core/auth.py` | HMAC-SHA256 signed session tokens (`SessionIdentity`) + fail-closed `validate_session_secret_for_runtime()` for Firestore/live mode. |
| `shop_core/pricing.py` | Zero-Trust deterministic Korean retail pricing: 50,000 KRW free-shipping, Jeju `63xxx` +3,000 KRW, single non-stackable coupon with KST `expires_at`, SHA-256 `cart_hash`, partial/full return shipping reversal and coupon reconciliation capped at `final_paid_krw`. |
| `shop_core/repository.py` | Dual `CommerceRepository`: `SQLiteCommerceRepository` (`BEGIN IMMEDIATE` ACID + local hybrid search) and `FirestoreCommerceRepository` (4x `768d` pre-filtered vector indexes + `@firestore.transactional` cart/stock/coupon/idempotency isolation). |
| `shop_agent/tools.py` | `ShopToolContext` + 8 bound tools (`customer_id` injected server-side; zero checkout execution tool; `<untrusted_customer_review>` wrapping; `order_item_id`/`sku_id` return quoting; server-emitted `ui_card` payloads). |
| `shop_agent/adk_agent.py` | Google ADK runner (`GUOGLESHOP_MODEL=gemini-3.8-flash`, `VERTEX_LOCATION=global`) with persistent in-process `InMemorySessionService` for multi-turn + `$0` local deterministic parity mode. |
| `shop_api/app.py` | FastAPI REST + `/api/chat/stream` Typed SSE + `POST /api/returns/request` + `BodySizeLimitMiddleware` (headers & chunked streams >32KB -> `413`) + dual IP (`X-Forwarded-For`) & session sliding-window `429` rate limiter. |
| `frontend/` | React 19 + Vite 6 storefront (`src/App.jsx`, `src/ProductThumb.jsx`, `src/styles.css`) with per-attempt UUID checkout idempotency and recall intake button. |
| `eval/` | `b2c_eval_queries.yaml`, `$0` CI parity runner (`run_b2c_eval.py`), live Vertex AI + Cloud Run E2E runner (`run_b2c_live_eval.py`), and sanitized artifacts (`eval/results/`). |
| `tests/` | Unit, 10-thread ACID concurrency, BOLA `idempotency_key`, IP `429`, chunked `413`, coupon expiry/return cap, and SSE tests (`test_phase1_commerce.py`, `test_api_and_redteam.py`). |
| `Dockerfile` | Multi-stage `node:22-slim` + `python:3.13-slim` single container serving `frontend/dist` + FastAPI on port `8080`. |

## 2. Adoption Ladder (3 Levels)

1. **Level 1 — `$0` Local Verification & Development (No GCP Account)**
   ```bash
   uv venv --python 3.13 .venv
   uv pip install --python .venv/bin/python -e .
   .venv/bin/python -m shop_data.generate_catalog --out-dir generated
   .venv/bin/python -m shop_data.validate_customer_okf okf_customer_bundle --manifest-out generated/okf_customer_manifest.json
   .venv/bin/python -m pytest tests/ -v
   .venv/bin/python -m eval.run_b2c_eval
   (cd frontend && npm ci --no-audit --no-fund && npm run build)
   .venv/bin/uvicorn shop_api.app:app --host 127.0.0.1 --port 8080
   ```
2. **Level 2 — Live Vertex AI ADK Evaluation (`gemini-3.8-flash` on `global`)**
   ```bash
   cp -n .env.example .env
   set -euo pipefail
   set -a && source .env && set +a
   export GOOGLE_CLOUD_PROJECT="<PROJECT_ID>"
   export GUOGLESHOP_LIVE_MODE=1 SESSION_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
   .venv/bin/python -m eval.run_b2c_live_eval --suite live-adk --backend sqlite
   ```
3. **Level 3 — Seoul Firestore (`768d` 4x Vector Indexes) + `$0` Idle Cloud Run Deploy**
   - Keep `VERTEX_LOCATION=global` / `GOOGLE_CLOUD_LOCATION=global` for `gemini-3.8-flash`, and `EMBEDDING_LOCATION=asia-northeast3` for `gemini-embedding-001` (`768d`; `global` returns `404` for embeddings).
   - Provision the Seoul Firestore Native DB and all 4 composite vector indexes (`READY` before seeding/querying):
   ```bash
   gcloud firestore databases create --database=gougle-shop --location=asia-northeast3 --type=firestore-native --project="<PROJECT_ID>" --quiet
   gcloud firestore indexes composite create --database=gougle-shop --collection-group=products --query-scope=collection --project="<PROJECT_ID>" --quiet --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
   gcloud firestore indexes composite create --database=gougle-shop --collection-group=products --query-scope=collection --project="<PROJECT_ID>" --quiet --field-config=field-path=category_l1,order=ascending --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
   gcloud firestore indexes composite create --database=gougle-shop --collection-group=products --query-scope=collection --project="<PROJECT_ID>" --quiet --field-config=field-path=list_price_krw,order=ascending --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
   gcloud firestore indexes composite create --database=gougle-shop --collection-group=products --query-scope=collection --project="<PROJECT_ID>" --quiet --field-config=field-path=category_l1,order=ascending --field-config=field-path=list_price_krw,order=ascending --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
   gcloud firestore indexes composite list --database=gougle-shop --project="<PROJECT_ID>" --limit=20 --format="json(state,fields)" --quiet
   ```
   - Seed embeddings (`--location=asia-northeast3`) and inject a non-default `SESSION_SECRET` (>=16 chars) on Cloud Run (`--min-instances=0 --max-instances=2 --quiet`).

## 3. Non-Negotiable B2C Security & Domain Invariants

1. **Zero B2E Leakage**: Never introduce `cost_krw`, `supplier_id`, `SUP-OEM-01`, `is_internal_test`, or internal settlement-hold fields into `shop_data/`, `okf_customer_bundle/`, prompts, or API responses.
2. **Server-Side Identity & Scoped Idempotency**: Never add `customer_id` to LLM tool signatures. Scope all order lookups and checkout `idempotency_key` records strictly to `customer_id` (both SQLite and Firestore) to prevent BOLA/IDOR.
3. **Zero-Trust Monetary Engine**: Never let LLM text dictate prices, discounts, shipping fees, or refunds. Always verify `cart_hash`, stock, coupon expiration (`expires_at`), and `carts` inside ACID transactions (`BEGIN IMMEDIATE` / `@firestore.transactional`), and cap return refunds at `final_paid_krw`.
4. **Customer-in-the-Loop Execution**: Never register a checkout or return-submission execution tool in `build_adk_tools()`. Writes occur only via explicit REST actions (`POST /api/checkout`, `POST /api/returns/request`) triggered by user clicks.
5. **Edge & Runtime Fail-Closed**: Keep both IP and session rate-limit buckets (`429`), header + chunked body `32KB` enforcement (`413`), and fail-closed `SESSION_SECRET` checks for `firestore`/live runtimes.
6. **Public Hygiene**: Never commit real GCP project IDs, project numbers, personal Cloud Run URLs, or credentials. Keep `gemini-embedding-001` at `output_dimensionality=768` (Firestore max `2,048`).
