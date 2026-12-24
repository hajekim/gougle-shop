"""Signed session token helper enforcing server-side customer_id injection (BOLA/IDOR defense)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass

DEFAULT_SESSION_SECRET = "local-dev-session-secret-change-in-prod"
DEFAULT_PG_WEBHOOK_SECRET = "local-dev-pg-webhook-secret-change-in-prod"
SESSION_TTL_SECONDS = 86_400


@dataclass(frozen=True)
class SessionIdentity:
    actor_id: str
    is_authenticated: bool
    membership_tier: str


def _get_secret(secret: str | None = None) -> bytes:
    raw = (secret if secret is not None else os.environ.get("SESSION_SECRET", "")).strip()
    if not raw:
        raw = DEFAULT_SESSION_SECRET
    return raw.encode("utf-8")


def validate_session_secret_for_runtime(
    *,
    backend: str,
    live_mode: bool,
    secret: str | None = None,
    pg_secret: str | None = None,
) -> None:
    """Fail closed when non-local/live runtime uses weak, default, or shared secrets."""
    if backend != "firestore" and not live_mode:
        return
    raw = (secret if secret is not None else os.environ.get("SESSION_SECRET", "")).strip()
    if not raw or raw == DEFAULT_SESSION_SECRET or len(raw) < 16:
        raise RuntimeError(
            "SESSION_SECRET (>=16 chars, non-default) is required when "
            "SHOP_BACKEND=firestore or GUOGLESHOP_LIVE_MODE=1."
        )
    if backend == "firestore":
        raw_pg = (pg_secret if pg_secret is not None else os.environ.get("PG_WEBHOOK_SECRET", "")).strip()
        if not raw_pg or raw_pg == DEFAULT_PG_WEBHOOK_SECRET or len(raw_pg) < 16 or raw_pg == raw:
            raise RuntimeError(
                "PG_WEBHOOK_SECRET (>=16 chars, non-default, distinct from SESSION_SECRET) is required "
                "when SHOP_BACKEND=firestore."
            )


def mint_session_token(
    actor_id: str,
    *,
    is_authenticated: bool,
    membership_tier: str = "guest",
    ttl_seconds: int = SESSION_TTL_SECONDS,
    secret: str | None = None,
) -> str:
    """Create an HMAC-SHA256 signed session token bound to an actor_id (anon_* or CUST-*)."""
    payload = {
        "sub": actor_id,
        "auth": is_authenticated,
        "tier": membership_tier,
        "exp": int(time.time()) + ttl_seconds,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_get_secret(secret), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def _get_pg_webhook_secret(secret: str | None = None) -> bytes:
    raw = (secret if secret is not None else os.environ.get("PG_WEBHOOK_SECRET", "")).strip()
    if not raw:
        raw = DEFAULT_PG_WEBHOOK_SECRET
    return raw.encode("utf-8")


def sign_pg_webhook_payload(raw_body: bytes, *, secret: str | None = None) -> str:
    """Compute HMAC-SHA256 hex digest for PG webhook authenticity verification."""
    return hmac.new(_get_pg_webhook_secret(secret), raw_body, hashlib.sha256).hexdigest()


def verify_pg_webhook_signature(
    raw_body: bytes,
    signature: str,
    *,
    secret: str | None = None,
) -> bool:
    """Constant-time verification of X-PG-Signature HMAC-SHA256 header."""
    cleaned = signature.strip()
    if cleaned.startswith("sha256="):
        cleaned = cleaned[7:]
    if not cleaned:
        return False
    expected = sign_pg_webhook_payload(raw_body, secret=secret)
    return hmac.compare_digest(cleaned, expected)


def verify_session_token(token: str, *, secret: str | None = None) -> SessionIdentity:
    """Verify HMAC-SHA256 session token and return trusted SessionIdentity."""
    if not token or "." not in token:
        raise ValueError("Invalid session token format.")
    b64, sig = token.rsplit(".", 1)
    expected = hmac.new(_get_secret(secret), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        raise ValueError("Session token signature verification failed.")
    padded = b64 + "=" * (-len(b64) % 4)
    data = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
    if int(data.get("exp", 0)) < int(time.time()):
        raise ValueError("Session token has expired.")
    return SessionIdentity(
        actor_id=str(data["sub"]),
        is_authenticated=bool(data.get("auth", False)),
        membership_tier=str(data.get("tier", "guest")),
    )
