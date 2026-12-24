# GuogleShop (`gougle-shop`) — Korean Retail B2C AI Shopping Agent

Customer-facing B2C retail AI shopping agent built on the GuogleStore domain (companion to B2E [`hajekim/gougle-store`](https://github.com/hajekim/gougle-store), unified on the same **LangChain 1.7 + LangGraph 1.3** stack). Designed for cold-start execution by Google Antigravity, Claude Code, Codex, and Cursor via [`AGENTS.md`](./AGENTS.md) and [`CLAUDE.md`](./CLAUDE.md).

## Architecture Highlights
- **Strict B2E→B2C Trust Boundary & Projection (`shop_data/projection.py`)**: Explicit 17-field public allowlist and fail-fast `ProjectionLeakError` gate wired directly into `seed_firestore.py`, stripping `300` confidential B2E ledger fields (`cost_krw`, `supplier_id`, `wholesale_margin_pct`, `internal_settlement_note`, `warehouse_bin_code`) across 60 SKUs plus customer-only OKF v0.3 policies (`okf_customer_bundle/`).
- **Korean Retail Hybrid RRF Search (`shop_core/search.py`, `shop_core/repository.py`)**: Combines Seoul Cloud Firestore 4x `768d` composite pre-filtered vector indexes (`gemini-embedding-001`, MRL `768d`) with Korean BM25-lite, josa stripping, retail synonym expansion, and exact-SKU anchoring via Reciprocal Rank Fusion (`k=60`), plus cached `genai.Client`, TTL LRU query embedding cache, and batched Firestore `IN` variant hydration (zero N+1 RPCs).
- **Zero-Trust Korean Commerce Engine (`shop_core/pricing.py`)**: Server-deterministic pricing, 50,000 KRW free-shipping threshold & add-on bundle recommendations (`shipping_fill_card`), remote surcharge (`63`/`402`/`231`/`588` +3,000 KRW), single non-stackable coupon with KST `expires_at`, SHA-256 `cart_hash` TOCTOU protection, sequential partial-return shipping & coupon non-double-deduction, and recalled `SKU-ELEC-001` purchase blocking + free recall intake (`POST /api/returns/request`).
- **2-Step Async PG Payment State Machine**: `RESERVED` (15m TTL inventory lock) → HMAC-SHA256 verified `/api/payments/webhook` (`PG_WEBHOOK_SECRET` distinct from `SESSION_SECRET`) → idempotent `PAID` / atomic stock & coupon restore on `CANCELLED`/`FAILED`/`EXPIRED` (`POST /api/ops/expire-reservations`). Demo self-approval (`POST /api/payments/demo-complete`) returns `403` in Firestore mode unless `ALLOW_DEMO_PG_APPROVAL=1`.
- **LangGraph Tool-Triggered Escalation, Real-Time SSE & Multi-Instance Checkpointer (`shop_agent/`)**: `intent_router` (zero hardcoded Korean query keywords; only unambiguous B2E/IDOR/price-override pre-check routes straight to `gemini-3.8-flash`, while all normal discovery/O4O/bundle turns enter `fast_agent` [`gemini-3.5-flash-lite`] at 0 extra LLM hops) → async ReAct `agent <-> tools` (`ToolNode` + `StructuredTool` via `asyncio.to_thread`, `normalize_channel_id()` defensive alias normalization, `MAX_TOOL_ROUNDS=5`, `recursion_limit=20`) → `tool_escalator` (dynamically escalates synthesis to `gemini-3.8-flash` `thinking_level="low"` when `quote_my_return`, `compare_products`, `get_verified_reviews`, or suspicious UGC reviews trigger) → generalized deterministic `output_guard` (wire-level buffering on security/poisoned-review turns), streaming `tool_status`, eager `ui_card`, and non-thought `text_delta` via `graph.astream(stream_mode=["messages", "updates"], durability="exit")`, backed by custom `FirestoreCheckpointSaver(BaseCheckpointSaver)` (`langgraph_checkpoints`, transactional writes, tool-pair-safe 700KB cap, 24h native UTC TTL).
- **Hardened B2C Edge & 4-Layer Security**: Customer-scoped `idempotency_key` (BOLA-proof), proxy-hop-aware `X-Forwarded-For` (`TRUSTED_PROXY_HOPS`) IP + session `429` rate limiting across chat/products/auth, header + chunked streaming `32KB` `413` body guard, fail-closed `SESSION_SECRET` / `PG_WEBHOOK_SECRET`, `<untrusted_customer_review>` UGC isolation (5 poisoned red-team reviews), and Customer-in-the-Loop REST-only checkout/recall submission.

## 6-Part Engineering Series (Korean)
1. [1편: B2E에서 B2C로, 신뢰 경계 절단과 카탈로그 프로젝션](https://haje.dev/guogleshop/01-projection/)
2. [2편: 한국어 리테일 Hybrid RRF 검색, 상품 비교 카드와 4방식 Ablation](https://haje.dev/guogleshop/02-search/)
3. [3편: Zero-Trust 가격, 부분반품, PG 비동기 상태 머신과 Firestore 핫 SKU 경합 테스트](https://haje.dev/guogleshop/03-transactions/)
4. [4편: LangGraph 2티어 라우팅, 실시간 SSE GenUI와 멀티 인스턴스 Firestore 체크포인터](https://haje.dev/guogleshop/04-streaming/)
5. [5편: 4중 보안 레드팀 Ablation, 2티어 모델 라우팅 최적화와 B2C 유닛 이코노믹스](https://haje.dev/guogleshop/05-redteam-perf/)
6. [6편: 서울 Cloud Run 서버리스 배포, 18항목 검증과 B2E+B2C 통합 리테일 AI 참조 아키텍처](https://haje.dev/guogleshop/06-architecture/)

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

## Live Google Cloud Evaluation, Controlled Experiments & Deployment (`$0 Idle`)
Copy `.env.example` to `.env`, set `GOOGLE_CLOUD_PROJECT`, and distinct strong `SESSION_SECRET` and `PG_WEBHOOK_SECRET` (>=16 chars):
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

# 1. Seed Seoul Firestore via B2E->B2C Allowlist projection + live 768d embeddings
.venv/bin/python -m shop_data.seed_firestore \
  --project-id="<PROJECT_ID>" --database=gougle-shop --live-embeddings --location=asia-northeast3

# 2. Run controlled live experiments (results saved under eval/results/)
.venv/bin/python -m eval.run_search_ablation --backend firestore --project-id="<PROJECT_ID>" --database=gougle-shop
.venv/bin/python -m eval.run_concurrency_bench --project-id="<PROJECT_ID>" --database=gougle-shop
.venv/bin/python -m eval.run_security_ablation --project-id="<PROJECT_ID>" --database=gougle-shop
.venv/bin/python -m eval.run_perf_and_tiering_ablation --project-id="<PROJECT_ID>" --database=gougle-shop
.venv/bin/python -m eval.run_prompt_router_hillclimb --split both --backend firestore --project-id="<PROJECT_ID>" --database=gougle-shop --out-json eval/results/exp5_prompt_router_hillclimb.json --out-md eval/results/exp5_prompt_router_hillclimb.md

# 3. Deploy single container to Seoul Cloud Run ($0 Idle, IAM-protected + Secret Manager)
gcloud run deploy gougle-shop \
  --source=. --region=asia-northeast3 --project="<PROJECT_ID>" --quiet \
  --min-instances=0 --max-instances=2 --memory=1Gi --cpu=1 --concurrency=40 --timeout=300 \
  --no-allow-unauthenticated \
  --set-env-vars="SHOP_BACKEND=firestore,GOOGLE_CLOUD_PROJECT=<PROJECT_ID>,FIRESTORE_DATABASE=gougle-shop,GUOGLESHOP_LIVE_MODE=1,GUOGLESHOP_ROUTING_MODE=hybrid,GUOGLESHOP_ROUTER_STRATEGY=tool_escalation,GUOGLESHOP_MODEL=gemini-3.8-flash,GUOGLESHOP_FAST_MODEL=gemini-3.5-flash-lite,GUOGLESHOP_THINKING_LEVEL=low,GOOGLE_GENAI_USE_VERTEXAI=TRUE,VERTEX_LOCATION=global,EMBEDDING_LOCATION=asia-northeast3,RATE_LIMIT_PER_MIN=20,TRUSTED_PROXY_HOPS=1,ALLOW_DEMO_PG_APPROVAL=0,ALLOW_DETERMINISTIC_FALLBACK=0" \
  --set-secrets="SESSION_SECRET=guogleshop-session-secret:latest,PG_WEBHOOK_SECRET=guogleshop-pg-webhook-secret:latest"
```

## Starter Prompts for Coding Agents
- "Read `AGENTS.md`, run the zero-billing `pytest` + `eval.run_b2c_eval` + `frontend` build gate, and report pass status."
- "Add a new B2C promotion coupon with a category cap and KST expiration test without weakening any invariant in `AGENTS.md`."
- "Swap demo persona login (`/api/auth/login`) to Identity Platform / Firebase Auth ID-token verification while preserving guest cart merge and server-side `customer_id` injection."
