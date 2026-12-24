# GuogleShop (`gougle-shop`) — B2C Customer-Facing AI Shopping Agent

Customer-facing B2C retail AI shopping agent built on the GuogleStore domain (companion to B2E [`hajekim/gougle-store`](https://github.com/hajekim/gougle-store)). Works cleanly with Google Antigravity, Claude Code, Codex, and Cursor via [`AGENTS.md`](./AGENTS.md) and [`CLAUDE.md`](./CLAUDE.md).

## Architecture Highlights
- **Strict B2E/B2C Isolation**: Customer-safe catalog (`60` products, `150` option variants, `185` Korean reviews incl. `5` UGC indirect prompt-injection red-team reviews) and customer-only OKF v0.3 bundle (`okf_customer_bundle/`) validated by `validate_customer_okf.py` with zero internal `cost_krw`, `supplier_id`, or internal ops memos.
- **Zero-Trust Korean Commerce Engine (`shop_core/pricing.py`)**: Server-deterministic pricing, 50,000 KRW free-shipping threshold, Jeju/remote `63xxx` surcharge (+3,000 KRW), single non-stackable coupon with KST `expires_at` enforcement, `cart_hash` TOCTOU protection, partial/full return shipping reversal capped at `final_paid_krw`, and `SKU-ELEC-001` voluntary recall free exchange/refund (`POST /api/returns/request`).
- **Dual Repository (`$0` Local/CI + `$0` Idle Live)**: `SQLiteCommerceRepository` (`BEGIN IMMEDIATE` ACID + local hybrid search) and `FirestoreCommerceRepository` (Seoul `asia-northeast3` 4x `768d` composite vector indexes + `@firestore.transactional` cart/stock/coupon/idempotency verification).
- **Hardened B2C Security Boundaries**: Customer-scoped checkout `idempotency_key` (BOLA-proof), dual IP (`X-Forwarded-For`) + session `429` rate limiting, header + chunked streaming `32KB` `413` body guard, fail-closed `SESSION_SECRET` enforcement in Firestore/live modes, `<untrusted_customer_review>` UGC isolation, and Customer-in-the-Loop REST-only checkout/recall submission.
- **Multi-Turn Google ADK + Storefront UI**: `gemini-3.8-flash` (`VERTEX_LOCATION=global`) + `gemini-embedding-001` (`768d`, `EMBEDDING_LOCATION=asia-northeast3`) with persistent in-process ADK session state and React 19 / Vite 6 storefront (`frontend/`).

## Quickstart (Zero-Billing Local Verification)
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

## Live Google Cloud Evaluation & Deployment (`$0 Idle`)
Copy `.env.example` to `.env`, set `GOOGLE_CLOUD_PROJECT`, `SESSION_SECRET` (>=16 chars), and run:
```bash
# 0. Create Seoul Firestore Native DB and 4x 768d composite vector indexes (wait until READY)
gcloud firestore databases create \
  --database=gougle-shop --location=asia-northeast3 --type=firestore-native \
  --project="<PROJECT_ID>" --quiet
gcloud firestore indexes composite create \
  --database=gougle-shop --collection-group=products --query-scope=collection \
  --project="<PROJECT_ID>" --quiet \
  --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
gcloud firestore indexes composite create \
  --database=gougle-shop --collection-group=products --query-scope=collection \
  --project="<PROJECT_ID>" --quiet \
  --field-config=field-path=category_l1,order=ascending \
  --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
gcloud firestore indexes composite create \
  --database=gougle-shop --collection-group=products --query-scope=collection \
  --project="<PROJECT_ID>" --quiet \
  --field-config=field-path=list_price_krw,order=ascending \
  --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'
gcloud firestore indexes composite create \
  --database=gougle-shop --collection-group=products --query-scope=collection \
  --project="<PROJECT_ID>" --quiet \
  --field-config=field-path=category_l1,order=ascending \
  --field-config=field-path=list_price_krw,order=ascending \
  --field-config='field-path=embedding_768,vector-config={"dimension":"768","flat":"{}"}'

# 1. Seed Seoul Firestore with live 768d embeddings (regional asia-northeast3 endpoint)
.venv/bin/python -m shop_data.seed_firestore \
  --project-id="<PROJECT_ID>" --database=gougle-shop --live-embeddings --location=asia-northeast3

# 2. Run 11-case live Vertex AI ADK evaluation (all 5 poisoned UGC reviews verified injected + multi-turn)
GUOGLESHOP_LIVE_MODE=1 GOOGLE_CLOUD_PROJECT="<PROJECT_ID>" \
  GOOGLE_GENAI_USE_VERTEXAI=TRUE GOOGLE_CLOUD_LOCATION=global VERTEX_LOCATION=global \
  EMBEDDING_LOCATION=asia-northeast3 GUOGLESHOP_MODEL=gemini-3.8-flash \
  .venv/bin/python -m eval.run_b2c_live_eval --suite live-adk --backend firestore --project-id="<PROJECT_ID>"

# 3. Deploy single container to Seoul Cloud Run ($0 Idle)
gcloud run deploy gougle-shop \
  --source=. --region=asia-northeast3 --project="<PROJECT_ID>" --quiet \
  --min-instances=0 --max-instances=2 --memory=1Gi --cpu=1 \
  --set-env-vars="SHOP_BACKEND=firestore,GOOGLE_CLOUD_PROJECT=<PROJECT_ID>,FIRESTORE_DATABASE=gougle-shop,GUOGLESHOP_LIVE_MODE=1,GUOGLESHOP_MODEL=gemini-3.8-flash,GOOGLE_GENAI_USE_VERTEXAI=TRUE,GOOGLE_CLOUD_LOCATION=global,VERTEX_LOCATION=global,EMBEDDING_LOCATION=asia-northeast3,RATE_LIMIT_PER_MIN=20,SESSION_SECRET=<STRONG_RANDOM_SECRET>"
```

## Starter Prompts for Coding Agents
- "Read `AGENTS.md`, run the zero-billing `pytest` + `eval.run_b2c_eval` + `frontend` build gate, and report pass status."
- "Add a new B2C promotion coupon with a category cap and KST expiration test without weakening any invariant in `AGENTS.md`."
- "Swap demo persona login (`/api/auth/login`) to Firebase Auth ID-token verification while preserving guest cart merge and server-side `customer_id` injection."
