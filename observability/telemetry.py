"""SQLite telemetry and trace-context helpers for the retrieval pipeline.

The module deliberately stores metadata and usage numbers only.  Prompts,
queries, model responses, and credentials are never persisted.
"""
from __future__ import annotations

import contextlib
import contextvars
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class TraceContext:
    run_id: str
    tool_call_id: str
    tenant_id: str | None
    stage: str


_trace_context: contextvars.ContextVar[TraceContext | None] = contextvars.ContextVar(
    "baseline_trace_context", default=None
)


def new_run_id() -> str:
    return f"run_{uuid.uuid4().hex}"


def current_trace_headers() -> dict[str, str]:
    context = _trace_context.get()
    if context is None:
        return {}
    headers = {
        "X-Run-ID": context.run_id,
        "X-Tool-Call-ID": context.tool_call_id,
        "X-Stage": context.stage,
    }
    if context.tenant_id:
        headers["X-Tenant-ID"] = context.tenant_id
    return headers


class TelemetryStore:
    def __init__(self, database_path: str | Path, enabled: bool = True) -> None:
        self.database_path = Path(database_path)
        self.enabled = enabled
        if self.enabled:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS stage_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    tool_call_id TEXT NOT NULL,
                    tenant_id TEXT,
                    stage TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    timestamp_ms INTEGER NOT NULL,
                    latency_ms REAL,
                    status TEXT,
                    attributes_json TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    tool_call_id TEXT NOT NULL,
                    tenant_id TEXT,
                    stage TEXT NOT NULL,
                    provider TEXT,
                    model TEXT,
                    timestamp_ms INTEGER NOT NULL,
                    latency_ms REAL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    cached_tokens INTEGER,
                    reasoning_tokens INTEGER,
                    total_tokens INTEGER,
                    retry_index INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    usage_source TEXT NOT NULL,
                    error_type TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_stage_events_run ON stage_events(run_id, stage)"
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_llm_calls_run ON llm_calls(run_id, stage)")

    def record_stage(
        self, context: TraceContext, event_type: str, *, latency_ms: float | None = None,
        status: str | None = None, attributes_json: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO stage_events
                (run_id, tool_call_id, tenant_id, stage, event_type, timestamp_ms, latency_ms, status, attributes_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    context.run_id, context.tool_call_id, context.tenant_id, context.stage,
                    event_type, int(time.time() * 1000), latency_ms, status, attributes_json,
                ),
            )

    def record_llm_call(
        self, context: TraceContext, *, provider: str | None, model: str | None,
        latency_ms: float | None, usage: dict[str, Any] | None, retry_index: int = 0,
        status: str = "success", usage_source: str = "provider_reported", error_type: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        usage = usage or {}
        details = usage.get("prompt_tokens_details") or {}
        completion_details = usage.get("completion_tokens_details") or {}
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO llm_calls
                (run_id, tool_call_id, tenant_id, stage, provider, model, timestamp_ms, latency_ms,
                 input_tokens, output_tokens, cached_tokens, reasoning_tokens, total_tokens,
                 retry_index, status, usage_source, error_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    context.run_id, context.tool_call_id, context.tenant_id, context.stage,
                    provider, model, int(time.time() * 1000), latency_ms,
                    _as_int(usage.get("prompt_tokens")), _as_int(usage.get("completion_tokens")),
                    _as_int(details.get("cached_tokens")), _as_int(completion_details.get("reasoning_tokens")),
                    _as_int(usage.get("total_tokens")), retry_index, status, usage_source, error_type,
                ),
            )


@contextlib.contextmanager
def trace_stage(
    store: TelemetryStore, *, run_id: str, tool_call_id: str, tenant_id: str | None,
    stage: str, attributes_json: str | None = None,
) -> Iterator[TraceContext]:
    context = TraceContext(run_id=run_id, tool_call_id=tool_call_id, tenant_id=tenant_id, stage=stage)
    token = _trace_context.set(context)
    started = time.perf_counter()
    store.record_stage(context, "start", attributes_json=attributes_json)
    try:
        yield context
    except Exception:
        store.record_stage(context, "end", latency_ms=round((time.perf_counter() - started) * 1000, 3), status="failed")
        raise
    else:
        store.record_stage(context, "end", latency_ms=round((time.perf_counter() - started) * 1000, 3), status="success")
    finally:
        _trace_context.reset(token)


def current_trace_context() -> TraceContext | None:
    return _trace_context.get()


def _as_int(value: Any) -> int | None:
    return int(value) if isinstance(value, (int, float)) else None
