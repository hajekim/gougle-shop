# Multi-stage single-container build for $0-Idle Cloud Run deployment
FROM node:22-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

COPY pyproject.toml README.md ./
COPY shop_core ./shop_core
COPY shop_data ./shop_data
COPY shop_agent ./shop_agent
COPY shop_api ./shop_api
COPY okf_customer_bundle ./okf_customer_bundle
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN pip install --no-cache-dir . && useradd -m -u 10001 appuser
USER appuser

EXPOSE 8080
CMD ["sh", "-c", "uvicorn shop_api.app:app --host 0.0.0.0 --port ${PORT:-8080}"]
