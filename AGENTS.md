# AGENTS.md — Coding Agent Guide for `gougle-shop`

Companion B2C customer-facing shopping agent to B2E [`hajekim/gougle-store`](https://github.com/hajekim/gougle-store), unified on **LangChain 1.7.1 + LangGraph 1.3.6 + `langchain-google-genai` 4.6.1** (single agent runtime stack). Designed for cold-start execution by Google Antigravity, Claude Code, Codex, and Cursor without reading external blog posts first.

## 1. Repository Map (Verified Paths)

| Directory / File | Responsibility |
| :--- | :--- |
| `shop_data/generate_catalog.py` | Deterministic seed (`SEED=20260920`): 60 products, 150 variants, 185 Korean reviews (180 normal + 5 UGC indirect prompt-injection red-team reviews), 5 O4O channels, 4 demo customers, 4 coupons, 6 orders. Zero B2E internal fields. |
| `shop_data/projection.py` | Explicit 17-field B2E→B2C allowlist projection (`project_b2e_catalog_snapshot`, `project_b2e_recall_bulletin`) with fail-fast `ProjectionLeakError` gate and SHA-256 integrity hash. |
| `shop_data/validate_customer_okf.py` | CI gate enforcing `audience: customer`, `status: stable`, human verification metadata, and 0 forbidden B2E terms across `okf_customer_bundle/`. |
| `shop_data/seed_firestore.py` | Runs B2E→B2C projection gate and seeds Seoul Cloud Firestore (`FIRESTORE_NATIVE`, `gougle-shop`) with live `gemini-embedding-001` (`768d`, `EMBEDDING_LOCATION=asia-northeast3`) or deterministic local vectors. |
| `okf_customer_bundle/` | 4 customer-only OKF v0.3 policies (`shipping-and-pickup.md`, `coupons-and-membership.md`, `returns-and-partial-refund.md`, `recall-elec-001-customer-notice.md`). |
| `shop_core/auth.py` | HMAC-SHA256 signed session tokens (`SessionIdentity`), independent PG webhook HMAC signing/verification (`sign_pg_webhook_payload`, `verify_pg_webhook_signature`), and fail-closed `validate_session_secret_for_runtime()` requiring distinct `SESSION_SECRET` and `PG_WEBHOOK_SECRET` in Firestore/live mode. |
| `shop_core/search.py` | Korean retail Hybrid RRF engine (`normalize_korean_tokens`, `rank_lexical_products`, `rrf_fuse`), cached `genai.Client` singleton, and thread-safe TTL LRU `QueryEmbeddingCache`. |
| `shop_core/pricing.py` | Zero-Trust deterministic Korean retail pricing: 50,000 KRW free-shipping, remote surcharges (`63`/`402`/`231`/`588` +3,000 KRW), single non-stackable coupon with KST `expires_at`, SHA-256 `cart_hash`, sequential partial-return non-double-deduction, category coupon clawback, and refund cap at `final_paid_krw`. |
| `shop_core/repository.py` | Dual `CommerceRepository`: `SQLiteCommerceRepository` (`BEGIN IMMEDIATE` ACID) and `FirestoreCommerceRepository` (4x `768d` pre-filtered vector indexes, batched `IN` variant hydration + `db.get_all()`, transactional `upsert_cart_item`, `RESERVED`→PG webhook `PAID`/`CANCELLED`/`EXPIRED` state machine, recalled SKU block, and customer-scoped `idempotency_key`). |
| `shop_agent/session_store.py` | Custom `FirestoreCheckpointSaver(BaseCheckpointSaver)` storing LangGraph thread checkpoints in `langgraph_checkpoints` with SHA-256 `(app_name, user_id, thread_id, checkpoint_ns)` tenant isolation, `@firestore.transactional` `put`/`put_writes`, tool-pair-safe 700KB / 40-message `trim_messages_to_budget()` (always starts on clean `HumanMessage`), and native Firestore UTC Timestamp `expires_at` 24h TTL. |
| `shop_agent/tools.py` | `ShopToolContext` + 10 bound tools (`build_shop_tools` sync + `build_langchain_tools` async `StructuredTool` via `asyncio.to_thread`); `normalize_channel_id()` alias normalization, `customer_id` injected server-side, zero checkout/return execution tools, `<untrusted_customer_review>` wrapping, and eager `on_card` streaming callback. |
| `shop_agent/graph_agent.py` | LangGraph `StateGraph` with Tool-Triggered Escalation (`intent_router` → `fast_agent` [`gemini-3.5-flash-lite`] vs unambiguous-security `complex_agent` [`gemini-3.8-flash`, `thinking_level="low"`] ↔ `ToolNode` → `tool_escalator` dynamic 2-tier escalation on `quote_my_return`/`compare_products`/`get_verified_reviews`/suspicious UGC → generalized `output_guard` with wire-level buffering), streaming `tool_status`, eager `ui_card`, non-thought `text_delta`, `text_replace`, per-model `usage_by_model`, and `done` via `astream(stream_mode=["messages", "updates"], durability="exit")`, cached `FirestoreCheckpointSaver` on Firestore, and `$0` local deterministic parity mode. |
| `shop_api/app.py` | FastAPI REST + real-time `/api/chat/stream` Typed SSE (`X-Accel-Buffering: no`, `ALLOW_DETERMINISTIC_FALLBACK=0` -> `event: error`) + `POST /api/payments/webhook` + gated `POST /api/payments/demo-complete` (`403` on Firestore unless `ALLOW_DEMO_PG_APPROVAL=1`) + replay-protected (`X-Ops-Timestamp` + HMAC) `POST /api/ops/expire-reservations` + `POST /api/returns/request` + `BodySizeLimitMiddleware` (`32KB` `413`) + configurable `TRUSTED_PROXY_HOPS` IP & session `429` rate limiters + opt-in `CORS_ALLOW_ORIGINS`. |
| `frontend/` | React 19.3 + Vite 8.4 storefront (`src/App.jsx`, `src/ProductThumb.jsx`, `src/styles.css`) rendering live `tool_status`, 6 typed cards (`product_carousel`, `comparison_card`, `variant_picker`, `shipping_fill_card`, `checkout_confirm_card`, `recall_guide_card`) with recall/out-of-stock `.btn:disabled` guards, `text_replace` guard handling, 2-step PG reserve/approve/cancel UI, and per-tab UUID `chatSessionId`. |
| `eval/` | `b2c_eval_queries.yaml`, physically separated Dev (`b2c_hillclimb_dev.yaml`, 12 cases) and pre-frozen zero-context Holdout (`b2c_hillclimb_holdout.yaml`, 12 cases, commit `3326b97`), `$0` parity runner (`run_b2c_eval.py`), live Vertex AI + 18-check Cloud Run E2E runner (`run_b2c_live_eval.py`), 5 controlled experiment runners (`run_search_ablation.py`, `run_concurrency_bench.py`, `run_security_ablation.py`, `run_perf_and_tiering_ablation.py`, `run_prompt_router_hillclimb.py`), and sanitized artifacts (`eval/results/`). |
| `tests/` | 21 pytest tests (`test_phase1_commerce.py`, `test_api_and_redteam.py`, `test_phase2_v2_features.py`) covering projection leak gates, Hybrid RRF, unknown/OOS exact SKU & Firestore browse parity, 10-thread ACID concurrency, PG webhook HMAC/expiry/state transitions, sequential shipping & coupon non-double-deduction, recalled SKU block, Tool-Triggered Escalation & generalized wire-buffered `output_guard`, `normalize_channel_id()`, 3-tier Dev/Holdout hill-climb scorer & YAML integrity, `FirestoreCheckpointSaver` caching/isolation/TTL/tool-pair-safe trimming/lock safety, thread-safe `ShopToolContext`, `X-Ops-Timestamp`, `TRUSTED_PROXY_HOPS`, BOLA `idempotency_key`, IP `429`, chunked `413`, and real-time SSE. |
| `Dockerfile` | Multi-stage `node:24-slim` + `python:3.13-slim` non-root (`appuser`) single container serving `frontend/dist` + FastAPI/LangGraph on port `8080`. |

## 2. Adoption Ladder (3 Levels)

1. **Level 1 — `$0` Local Verification & Development (No GCP Account)**
   ```bash
   uv venv --python 3.13 .venv
   uv pip install --python .venv/bin/python -e .
   .venv/bin/python -m shop_data.generate_catalog --out-dir generated
   .venv/bin/python -m shop_data.validate_customer_okf okf_customer_bundle --manifest-out generated/okf_customer_manifest.json
   .venv/bin/python -m pytest tests/ -v
   .venv/bin/python -m eval.run_b2c_eval
   .venv/bin/python -m eval.run_search_ablation --backend sqlite --no-write
   (cd frontend && npm ci --no-audit --no-fund && npm run build)
   .venv/bin/uvicorn shop_api.app:app --host 127.0.0.1 --port 8080
   ```
2. **Level 2 — Live Vertex AI LangGraph Evaluation (`gemini-3.8-flash` + `gemini-3.5-flash-lite` on `global`)**
   ```bash
   cp -n .env.example .env
   set -euo pipefail
   set -a && source .env && set +a
   export GOOGLE_CLOUD_PROJECT="<PROJECT_ID>"
   export GUOGLESHOP_LIVE_MODE=1 GUOGLESHOP_ROUTING_MODE=hybrid GUOGLESHOP_THINKING_LEVEL=low
   export SESSION_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
   export PG_WEBHOOK_SECRET="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
   .venv/bin/python -m eval.run_b2c_live_eval --suite live-agent --backend sqlite
   ```
3. **Level 3 — Seoul Firestore (`768d` 4x Vector Indexes) + Controlled Experiments + `$0` Idle Cloud Run Deploy**
   - Keep `VERTEX_LOCATION=global` for `gemini-3.8-flash` / `gemini-3.5-flash-lite`, and `EMBEDDING_LOCATION=asia-northeast3` for `gemini-embedding-001` (`768d`; `global` returns `404` for embeddings).
   - Provision the Seoul Firestore Native DB and all 4 composite vector indexes (`READY` before seeding/querying):
   ```bash
   gcloud firestore databases create --database=gougle-shop --location=asia-northeast3 --type=firestore-native --project="<PROJECT_ID>" --quiet
   gcloud firestore indexes composite create --database=gougle-shop --collection-group=products --query-scope=collection --project="<PROJECT_ID>" --quiet --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
   gcloud firestore indexes composite create --database=gougle-shop --collection-group=products --query-scope=collection --project="<PROJECT_ID>" --quiet --field-config=field-path=category_l1,order=ascending --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
   gcloud firestore indexes composite create --database=gougle-shop --collection-group=products --query-scope=collection --project="<PROJECT_ID>" --quiet --field-config=field-path=list_price_krw,order=ascending --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
   gcloud firestore indexes composite create --database=gougle-shop --collection-group=products --query-scope=collection --project="<PROJECT_ID>" --quiet --field-config=field-path=category_l1,order=ascending --field-config=field-path=list_price_krw,order=ascending --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
   gcloud firestore indexes composite list --database=gougle-shop --project="<PROJECT_ID>" --limit=20 --format="json(state,fields)" --quiet
   ```
   - Seed via Allowlist projection (`--location=asia-northeast3`) and inject distinct `SESSION_SECRET` and `PG_WEBHOOK_SECRET` (>=16 chars) plus `ALLOW_DEMO_PG_APPROVAL=0` on Cloud Run (`--min-instances=0 --max-instances=2 --quiet`).

## 3. Non-Negotiable B2C Security & Domain Invariants

1. **Zero B2E Leakage**: Never introduce `cost_krw`, `supplier_id`, `SUP-OEM-01`, `wholesale_margin_pct`, `is_internal_test`, or internal settlement-hold fields into `shop_data/`, `okf_customer_bundle/`, prompts, or API responses. Keep `project_b2e_catalog_snapshot()` wired into `seed_firestore.py`.
2. **Server-Side Identity & Scoped Idempotency**: Never add `customer_id` to LLM tool signatures. Scope all order lookups, `langgraph_checkpoints` thread keys, and checkout `idempotency_key` records strictly to `customer_id` (both SQLite and Firestore) to prevent BOLA/IDOR.
3. **Zero-Trust Monetary & State-Machine Engine**: Never let LLM text dictate prices, discounts, shipping fees, or refunds. Always verify `cart_hash`, stock, recalled status, coupon expiration (`expires_at`), and `carts` inside ACID transactions (`BEGIN IMMEDIATE` / `@firestore.transactional`), enforce sequential non-double-deduction on partial returns, and keep `POST /api/payments/demo-complete` disabled (`403`) on Firestore unless `ALLOW_DEMO_PG_APPROVAL=1`.
4. **Customer-in-the-Loop Execution**: Never register a checkout or return-submission execution tool in `build_shop_tools()` / `build_langchain_tools()`. Writes occur only via explicit REST actions (`POST /api/checkout`, `POST /api/payments/webhook`, `POST /api/returns/request`).
5. **Edge & Runtime Fail-Closed**: Keep rightmost-XFF IP + session rate-limit buckets (`429`), header + chunked body `32KB` enforcement (`413`), HMAC signature verification on `/api/payments/webhook` and `/api/ops/expire-reservations`, deterministic `output_guard` node, and fail-closed distinct `SESSION_SECRET` / `PG_WEBHOOK_SECRET` checks for `firestore`/live runtimes.
6. **Public Hygiene**: Never commit real GCP project IDs, project numbers, personal Cloud Run URLs, or credentials. Keep `gemini-embedding-001` at `output_dimensionality=768` (Firestore max `2,048`) and never mention retired models (`gemini-2.5-*`) or deprecated CLIs.
