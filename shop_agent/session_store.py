"""Persistent Firestore-backed LangGraph BaseCheckpointSaver for multi-instance Cloud Run scaling.

Uses transactional read-modify-write in `put` and `put_writes`, SHA-256 scoped document IDs
bound to `(app_name, user_id, thread_id, checkpoint_ns)` to prevent cross-customer checkpoint
access, tool-pair-safe 700KB message trimming, and native UTC Timestamp `expires_at` TTL fields.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import random
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, TypeVar

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    WRITES_IDX_MAP,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

MAX_PERSISTED_MESSAGES = 40
MAX_CHECKPOINT_DOC_BYTES = 700_000
CHECKPOINT_TTL_SECONDS = 86_400
DEFAULT_APP_NAME = "gougle_shop"
_T = TypeVar("_T")


def _is_firestore_contention_error(exc: Exception) -> bool:
    name = type(exc).__name__
    if name in {"Aborted", "ResourceExhausted", "DeadlineExceeded"}:
        return True
    msg = str(exc)
    return "StatusCode.ABORTED" in msg or "StatusCode.RESOURCE_EXHAUSTED" in msg or "cross-transaction contention" in msg.lower()


def _run_with_contention_retry(fn: Callable[[], _T], *, max_attempts: int = 5) -> _T:
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            if attempt + 1 >= max_attempts or not _is_firestore_contention_error(exc):
                raise
            delay = min(2.5, (0.25 * (2**attempt)) + random.uniform(0.05, 0.2))
            time.sleep(delay)
    raise RuntimeError("Unreachable retry exhaustion in FirestoreCheckpointSaver.")


def build_scoped_thread_id(app_name: str, user_id: str, session_id: str) -> str:
    """Build a deterministic thread identifier scoped to (app_name, user_id, session_id)."""
    return f"{app_name}:{user_id}:{session_id}"


def _checkpoint_doc_id(app_name: str, user_id: str, thread_id: str, checkpoint_ns: str = "") -> str:
    raw = f"{app_name}|{user_id}|{thread_id}|{checkpoint_ns}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def _is_human_message(msg: Any) -> bool:
    if isinstance(msg, HumanMessage):
        return True
    if isinstance(msg, BaseMessage):
        return msg.type == "human"
    if isinstance(msg, dict):
        return msg.get("type") == "human" or msg.get("role") == "user"
    return False


def _is_tool_message(msg: Any) -> bool:
    if isinstance(msg, ToolMessage):
        return True
    if isinstance(msg, BaseMessage):
        return msg.type == "tool"
    if isinstance(msg, dict):
        return msg.get("type") == "tool" or msg.get("role") == "tool"
    return False


def _drop_leading_non_human_turns(messages: list[Any]) -> list[Any]:
    """Ensure trimmed history starts on a clean HumanMessage without orphaned ToolMessages."""
    trimmed = list(messages)
    while len(trimmed) > 1 and not _is_human_message(trimmed[0]):
        trimmed.pop(0)
    while len(trimmed) > 1 and _is_tool_message(trimmed[1]):
        trimmed.pop(1)
    return trimmed


def _drop_oldest_complete_turn(messages: list[Any]) -> list[Any]:
    """Remove the oldest turn up to the next HumanMessage so AIMessage(tool_calls)/ToolMessage pairs stay intact."""
    if len(messages) <= 1:
        return list(messages)
    for idx in range(1, len(messages)):
        if _is_human_message(messages[idx]):
            return _drop_leading_non_human_turns(messages[idx:])
    return list(messages)


def _encoded_size_bytes(serde: SerializerProtocol, value: Any) -> int:
    _, raw = serde.dumps_typed(value)
    return len(base64.b64encode(raw))


def trim_messages_to_budget(
    messages: list[Any],
    max_messages: int,
    max_bytes: int,
    serde: SerializerProtocol,
    *,
    overhead_bytes: int = 0,
) -> list[Any]:
    """Trim oldest full turns to fit message count and 700KB Firestore byte caps safely."""
    if not messages:
        return []
    trimmed = list(messages)
    if len(trimmed) > max_messages:
        trimmed = _drop_leading_non_human_turns(trimmed[-max_messages:])
    else:
        trimmed = _drop_leading_non_human_turns(trimmed)

    avail_bytes = max(8_192, max_bytes - max(0, overhead_bytes))
    while len(trimmed) > 1 and _encoded_size_bytes(serde, trimmed) > avail_bytes:
        next_trimmed = _drop_oldest_complete_turn(trimmed)
        if len(next_trimmed) == len(trimmed):
            break
        trimmed = next_trimmed

    # Verify no AIMessage(tool_calls) was left without its preceding turn intact at index 0.
    while len(trimmed) > 1 and isinstance(trimmed[0], AIMessage):
        trimmed = _drop_leading_non_human_turns(trimmed[1:])
    return trimmed


def _extract_scope(config: RunnableConfig) -> tuple[str, str, str, str]:
    cfg = config.get("configurable") or {}
    thread_id = str(cfg["thread_id"])
    checkpoint_ns = str(cfg.get("checkpoint_ns", ""))
    app_name = str(cfg.get("app_name", DEFAULT_APP_NAME))
    user_id = str(cfg.get("user_id", ""))
    return app_name, user_id, thread_id, checkpoint_ns


def _b64_encode_typed(serde: SerializerProtocol, value: Any) -> tuple[str, str]:
    typ, raw = serde.dumps_typed(value)
    return typ, base64.b64encode(raw).decode("ascii")


def _b64_decode_typed(serde: SerializerProtocol, typ: str, blob_b64: str) -> Any:
    raw = base64.b64decode(blob_b64.encode("ascii")) if blob_b64 else b""
    return serde.loads_typed((typ, raw))


class FirestoreCheckpointSaver(BaseCheckpointSaver[str]):
    """Stores LangGraph checkpoints in Firestore `langgraph_checkpoints` with tenant isolation and TTL."""

    def __init__(
        self,
        db: Any,
        *,
        collection_name: str = "langgraph_checkpoints",
        max_messages: int = MAX_PERSISTED_MESSAGES,
        max_doc_bytes: int = MAX_CHECKPOINT_DOC_BYTES,
        ttl_seconds: int = CHECKPOINT_TTL_SECONDS,
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self._db = db
        self._collection_name = collection_name
        self._max_messages = max(4, int(max_messages))
        self._max_doc_bytes = max(32_768, int(max_doc_bytes))
        self._ttl_seconds = max(60, int(ttl_seconds))
        self._locks_guard = threading.Lock()
        self._doc_locks: dict[str, threading.Lock] = {}

    def _get_doc_lock(self, doc_id: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._doc_locks.get(doc_id)
            if lock is None:
                if len(self._doc_locks) > 2048:
                    evictable = [k for k, v in self._doc_locks.items() if not v.locked()]
                    for k in evictable[: max(1, len(evictable) // 2)]:
                        self._doc_locks.pop(k, None)
                lock = threading.Lock()
                self._doc_locks[doc_id] = lock
            return lock

    def _doc_ref(self, app_name: str, user_id: str, thread_id: str, checkpoint_ns: str = "") -> Any:
        return self._db.collection(self._collection_name).document(
            _checkpoint_doc_id(app_name, user_id, thread_id, checkpoint_ns)
        )

    def _prepare_checkpoint_for_storage(
        self,
        checkpoint: Checkpoint,
        meta_bytes: int,
    ) -> Checkpoint:
        cp_copy: dict[str, Any] = dict(checkpoint)
        ch_vals = dict(cp_copy.get("channel_values") or {})
        msgs = ch_vals.get("messages")
        if isinstance(msgs, list) and msgs:
            ch_vals["messages"] = trim_messages_to_budget(
                msgs,
                self._max_messages,
                self._max_doc_bytes,
                self.serde,
                overhead_bytes=meta_bytes + 16_384,
            )
        cp_copy["channel_values"] = ch_vals
        return cp_copy  # type: ignore[return-value]

    def _deserialize_doc(self, doc: dict[str, Any]) -> CheckpointTuple:
        thread_id = str(doc["thread_id"])
        checkpoint_ns = str(doc.get("checkpoint_ns", ""))
        checkpoint_id = str(doc["checkpoint_id"])
        parent_checkpoint_id = doc.get("parent_checkpoint_id")
        app_name = str(doc.get("app_name", DEFAULT_APP_NAME))
        user_id = str(doc.get("user_id", ""))

        checkpoint: Checkpoint = _b64_decode_typed(
            self.serde, str(doc["checkpoint_type"]), str(doc["checkpoint_blob"])
        )
        metadata: CheckpointMetadata = _b64_decode_typed(
            self.serde, str(doc["metadata_type"]), str(doc["metadata_blob"])
        )

        pending_writes: list[tuple[str, str, Any]] = []
        raw_writes = sorted(
            doc.get("pending_writes") or [],
            key=lambda w: (str(w.get("task_path", "")), str(w.get("task_id", "")), int(w.get("idx", 0))),
        )
        for item in raw_writes:
            if item.get("checkpoint_id") != checkpoint_id:
                continue
            val = _b64_decode_typed(self.serde, str(item["type"]), str(item["blob"]))
            pending_writes.append((str(item["task_id"]), str(item["channel"]), val))

        cfg: dict[str, Any] = {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint_id,
            "app_name": app_name,
        }
        if user_id:
            cfg["user_id"] = user_id

        parent_cfg: RunnableConfig | None = None
        if parent_checkpoint_id:
            parent_inner: dict[str, Any] = {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": str(parent_checkpoint_id),
                "app_name": app_name,
            }
            if user_id:
                parent_inner["user_id"] = user_id
            parent_cfg = {"configurable": parent_inner}

        return CheckpointTuple(
            config={"configurable": cfg},
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=parent_cfg,
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        app_name, user_id, thread_id, checkpoint_ns = _extract_scope(config)
        req_cp_id = get_checkpoint_id(config)
        doc_ref = self._doc_ref(app_name, user_id, thread_id, checkpoint_ns)
        snap = doc_ref.get()
        if not snap.exists:
            return None
        doc = snap.to_dict() or {}
        if doc.get("thread_id") != thread_id or doc.get("app_name") != app_name:
            return None
        if user_id and doc.get("user_id") != user_id:
            return None
        if float(doc.get("expires_at_epoch", 0.0)) < time.time():
            doc_ref.delete()
            return None
        if req_cp_id and str(doc.get("checkpoint_id", "")) != req_cp_id:
            return None
        return self._deserialize_doc(doc)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self.get_tuple, config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        if config is None:
            return
        tup = self.get_tuple(config)
        if tup is None:
            return
        if before is not None:
            before_id = get_checkpoint_id(before)
            if before_id and tup.checkpoint["id"] >= before_id:
                return
        if filter and not all(tup.metadata.get(k) == v for k, v in filter.items()):
            return
        if limit is not None and limit <= 0:
            return
        yield tup

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(lambda: list(self.list(config, filter=filter, before=before, limit=limit)))
        for item in items:
            yield item

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        del new_versions
        app_name, user_id, thread_id, checkpoint_ns = _extract_scope(config)
        parent_cp_id = config.get("configurable", {}).get("checkpoint_id")
        meta_obj = get_checkpoint_metadata(config, metadata)
        meta_type, meta_blob = _b64_encode_typed(self.serde, meta_obj)
        bounded_cp = self._prepare_checkpoint_for_storage(checkpoint, meta_bytes=len(meta_blob))
        cp_type, cp_blob = _b64_encode_typed(self.serde, bounded_cp)

        now_dt = datetime.now(timezone.utc)
        exp_dt = now_dt + timedelta(seconds=self._ttl_seconds)
        doc_id = _checkpoint_doc_id(app_name, user_id, thread_id, checkpoint_ns)
        doc_ref = self._db.collection(self._collection_name).document(doc_id)

        from google.cloud import firestore

        def _commit() -> None:
            transaction = self._db.transaction()

            @firestore.transactional
            def _txn(txn: Any) -> None:
                snap = doc_ref.get(transaction=txn)
                existing_writes: list[dict[str, Any]] = []
                if snap.exists:
                    prev = snap.to_dict() or {}
                    existing_writes = [
                        w for w in (prev.get("pending_writes") or []) if w.get("checkpoint_id") == checkpoint["id"]
                    ]
                payload = {
                    "thread_id": thread_id,
                    "user_id": user_id,
                    "app_name": app_name,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint["id"],
                    "parent_checkpoint_id": parent_cp_id,
                    "checkpoint_type": cp_type,
                    "checkpoint_blob": cp_blob,
                    "metadata_type": meta_type,
                    "metadata_blob": meta_blob,
                    "pending_writes": existing_writes,
                    "updated_at": now_dt.timestamp(),
                    "expires_at": exp_dt,
                    "expires_at_epoch": exp_dt.timestamp(),
                }
                txn.set(doc_ref, payload)

            _txn(transaction)

        with self._get_doc_lock(doc_id):
            _run_with_contention_retry(_commit)
        out_cfg: dict[str, Any] = {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint["id"],
            "app_name": app_name,
        }
        if user_id:
            out_cfg["user_id"] = user_id
        return {"configurable": out_cfg}

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(self.put, config, checkpoint, metadata, new_versions)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        app_name, user_id, thread_id, checkpoint_ns = _extract_scope(config)
        checkpoint_id = str(config.get("configurable", {}).get("checkpoint_id", ""))
        if not checkpoint_id:
            return
        doc_id = _checkpoint_doc_id(app_name, user_id, thread_id, checkpoint_ns)
        doc_ref = self._db.collection(self._collection_name).document(doc_id)

        encoded_entries: list[dict[str, Any]] = []
        for idx, (channel, value) in enumerate(writes):
            w_idx = WRITES_IDX_MAP.get(channel, idx)
            typ, blob = _b64_encode_typed(self.serde, value)
            encoded_entries.append(
                {
                    "checkpoint_id": checkpoint_id,
                    "task_id": task_id,
                    "idx": w_idx,
                    "channel": channel,
                    "type": typ,
                    "blob": blob,
                    "task_path": task_path,
                }
            )

        from google.cloud import firestore

        def _commit_writes() -> None:
            transaction = self._db.transaction()

            @firestore.transactional
            def _txn(txn: Any) -> None:
                snap = doc_ref.get(transaction=txn)
                if not snap.exists:
                    return
                doc = snap.to_dict() or {}
                if str(doc.get("checkpoint_id", "")) != checkpoint_id:
                    return
                existing = list(doc.get("pending_writes") or [])
                seen = {(w["task_id"], int(w["idx"])) for w in existing}
                merged = list(existing)
                for entry in encoded_entries:
                    key = (entry["task_id"], int(entry["idx"]))
                    if int(entry["idx"]) >= 0 and key in seen:
                        continue
                    merged = [w for w in merged if (w["task_id"], int(w["idx"])) != key]
                    merged.append(entry)
                    seen.add(key)
                if sum(len(str(w.get("blob", ""))) for w in merged) <= self._max_doc_bytes // 3:
                    txn.update(doc_ref, {"pending_writes": merged})

            _txn(transaction)

        with self._get_doc_lock(doc_id):
            _run_with_contention_retry(_commit_writes)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(self.put_writes, config, writes, task_id, task_path)

    def delete_thread(self, thread_id: str) -> None:
        from google.cloud.firestore_v1.base_query import FieldFilter

        snaps = self._db.collection(self._collection_name).where(
            filter=FieldFilter("thread_id", "==", thread_id)
        ).get()
        for snap in snaps:
            snap.reference.delete()

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self.delete_thread, thread_id)

    async def delete_scoped_session(self, *, app_name: str, user_id: str, session_id: str) -> None:
        """Delete a single tenant-scoped session checkpoint directly by document key."""
        thread_id = build_scoped_thread_id(app_name, user_id, session_id)
        await asyncio.to_thread(self._doc_ref(app_name, user_id, thread_id, "").delete)
