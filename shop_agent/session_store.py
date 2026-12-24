"""Persistent Firestore-backed ADK BaseSessionService for multi-instance Cloud Run scaling.

Uses transactional read-merge-write in `append_event`, native Firestore UTC Timestamp (`expires_at`)
for TTL auto-purge policies, and a hard serialized payload byte cap well under Firestore's 1 MiB limit.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from google.adk.events import Event
from google.adk.sessions import BaseSessionService, Session
from google.adk.sessions.base_session_service import GetSessionConfig, ListSessionsResponse

MAX_PERSISTED_EVENTS = 40
MAX_SESSION_DOC_BYTES = 700_000
SESSION_TTL_SECONDS = 86_400


def _session_doc_id(app_name: str, user_id: str, session_id: str) -> str:
    raw = f"{app_name}:{user_id}:{session_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def _is_clean_user_turn(ev: dict[str, Any]) -> bool:
    content = ev.get("content") or {}
    if content.get("role") != "user":
        return False
    for part in content.get("parts") or []:
        if isinstance(part, dict) and (part.get("function_response") or part.get("functionResponse")):
            return False
    return True


def _trim_events_to_budget(
    raw_events: list[dict[str, Any]],
    max_events: int,
    max_bytes: int,
    *,
    state_bytes: int = 0,
) -> list[dict[str, Any]]:
    trimmed = list(raw_events[-max_events:])
    # Never leave an orphaned function_response or model turn at index 0 (causes Vertex AI 400).
    while len(trimmed) > 1 and not _is_clean_user_turn(trimmed[0]):
        trimmed.pop(0)
    avail_bytes = max(8_192, max_bytes - max(0, state_bytes))
    while len(trimmed) > 2:
        encoded_len = len(json.dumps(trimmed, ensure_ascii=False).encode("utf-8"))
        if encoded_len <= avail_bytes:
            break
        trimmed.pop(0)
        while len(trimmed) > 1 and not _is_clean_user_turn(trimmed[0]):
            trimmed.pop(0)
    return trimmed


class FirestoreSessionService(BaseSessionService):
    """Stores ADK multi-turn sessions in Firestore `adk_sessions` scoped by (app, user_id, session_id)."""

    def __init__(
        self,
        db: Any,
        *,
        collection_name: str = "adk_sessions",
        max_events: int = MAX_PERSISTED_EVENTS,
        max_doc_bytes: int = MAX_SESSION_DOC_BYTES,
        ttl_seconds: int = SESSION_TTL_SECONDS,
    ) -> None:
        self._db = db
        self._collection_name = collection_name
        self._max_events = max(4, int(max_events))
        self._max_doc_bytes = max(32_768, int(max_doc_bytes))
        self._ttl_seconds = max(60, int(ttl_seconds))

    def _doc_ref(self, app_name: str, user_id: str, session_id: str) -> Any:
        return self._db.collection(self._collection_name).document(
            _session_doc_id(app_name, user_id, session_id)
        )

    def _build_payload(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        state: dict[str, Any],
        raw_events: list[dict[str, Any]],
        last_update_time: float,
    ) -> dict[str, Any]:
        state_json = json.dumps(state or {}, ensure_ascii=False)
        bounded = _trim_events_to_budget(
            raw_events,
            self._max_events,
            self._max_doc_bytes,
            state_bytes=len(state_json.encode("utf-8")),
        )
        now_dt = datetime.now(timezone.utc)
        exp_dt = now_dt + timedelta(seconds=self._ttl_seconds)
        return {
            "id": session_id,
            "app_name": app_name,
            "user_id": user_id,
            "state_json": state_json,
            "events_json": json.dumps(bounded, ensure_ascii=False),
            "last_update_time": float(last_update_time or now_dt.timestamp()),
            "expires_at": exp_dt,
            "expires_at_epoch": exp_dt.timestamp(),
        }

    def _serialize_session(self, session: Session) -> dict[str, Any]:
        raw_events = [
            ev.model_dump(mode="json", exclude_none=True)
            for ev in session.events[-self._max_events :]
            if not getattr(ev, "partial", False)
        ]
        return self._build_payload(
            app_name=session.app_name,
            user_id=session.user_id,
            session_id=session.id,
            state=session.state or {},
            raw_events=raw_events,
            last_update_time=float(session.last_update_time or time.time()),
        )

    def _deserialize_session(
        self,
        doc: dict[str, Any],
        config: GetSessionConfig | None = None,
    ) -> Session:
        raw_state = json.loads(doc.get("state_json") or "{}")
        raw_events = json.loads(doc.get("events_json") or "[]")
        events = [Event.model_validate(item) for item in raw_events]
        if config is not None:
            if config.num_recent_events is not None:
                events = events[-int(config.num_recent_events) :]
            if config.after_timestamp is not None:
                events = [ev for ev in events if ev.timestamp >= config.after_timestamp]
        return Session(
            id=str(doc["id"]),
            app_name=str(doc["app_name"]),
            user_id=str(doc["user_id"]),
            state=raw_state,
            events=events,
            last_update_time=float(doc.get("last_update_time", 0.0)),
        )

    async def create_session(
        self,
        *,
        app_name: str,
        user_id: str,
        state: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> Session:
        sid = (session_id or "").strip() or f"sess-{uuid.uuid4().hex[:12]}"
        session = Session(
            id=sid,
            app_name=app_name,
            user_id=user_id,
            state=dict(state or {}),
            events=[],
            last_update_time=time.time(),
        )
        payload = self._serialize_session(session)
        await asyncio.to_thread(self._doc_ref(app_name, user_id, sid).set, payload)
        return session

    async def get_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        config: GetSessionConfig | None = None,
    ) -> Session | None:
        snap = await asyncio.to_thread(self._doc_ref(app_name, user_id, session_id).get)
        if not snap.exists:
            return None
        doc = snap.to_dict() or {}
        if doc.get("user_id") != user_id or doc.get("app_name") != app_name:
            return None
        if float(doc.get("expires_at_epoch", 0.0)) < time.time():
            await self.delete_session(app_name=app_name, user_id=user_id, session_id=session_id)
            return None
        return self._deserialize_session(doc, config=config)

    async def list_sessions(
        self,
        *,
        app_name: str,
        user_id: str | None = None,
    ) -> ListSessionsResponse:
        from google.cloud.firestore_v1.base_query import FieldFilter

        def _query() -> list[dict[str, Any]]:
            q: Any = self._db.collection(self._collection_name).where(
                filter=FieldFilter("app_name", "==", app_name)
            )
            if user_id:
                q = q.where(filter=FieldFilter("user_id", "==", user_id))
            return [s.to_dict() for s in q.get() if s.to_dict()]

        docs = await asyncio.to_thread(_query)
        now = time.time()
        sessions = [
            Session(
                id=str(d["id"]),
                app_name=str(d["app_name"]),
                user_id=str(d["user_id"]),
                state=json.loads(d.get("state_json") or "{}"),
                events=[],
                last_update_time=float(d.get("last_update_time", 0.0)),
            )
            for d in docs
            if float(d.get("expires_at_epoch", 0.0)) >= now
        ]
        return ListSessionsResponse(sessions=sessions)

    async def delete_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
    ) -> None:
        await asyncio.to_thread(self._doc_ref(app_name, user_id, session_id).delete)

    async def append_event(self, session: Session, event: Event) -> Event:
        if getattr(event, "partial", False):
            return event
        event = await super().append_event(session, event)
        session.last_update_time = float(event.timestamp or time.time())
        if len(session.events) > self._max_events:
            session.events = session.events[-self._max_events :]
        dumped_event = event.model_dump(mode="json", exclude_none=True)
        state_delta = dict(event.actions.state_delta) if (event.actions and event.actions.state_delta) else {}
        doc_ref = self._doc_ref(session.app_name, session.user_id, session.id)

        def _commit_transactional() -> None:
            from google.cloud import firestore

            transaction = self._db.transaction()

            @firestore.transactional
            def _txn(txn: Any) -> None:
                snap = doc_ref.get(transaction=txn)
                if snap.exists:
                    prev = snap.to_dict() or {}
                    merged_state = json.loads(prev.get("state_json") or "{}")
                    if state_delta:
                        merged_state.update(state_delta)
                    prev_events = json.loads(prev.get("events_json") or "[]")
                    if not any(e.get("id") == dumped_event.get("id") for e in prev_events[-5:]):
                        prev_events.append(dumped_event)
                    payload = self._build_payload(
                        app_name=session.app_name,
                        user_id=session.user_id,
                        session_id=session.id,
                        state=merged_state,
                        raw_events=prev_events,
                        last_update_time=session.last_update_time,
                    )
                else:
                    payload = self._serialize_session(session)
                txn.set(doc_ref, payload)

            _txn(transaction)

        await asyncio.to_thread(_commit_transactional)
        return event
