"""Direct model-response token accounting and stage timing.

Only counters and timings are stored. Prompts, responses, and credentials are
never persisted.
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
    stage: str


_trace_context: contextvars.ContextVar[TraceContext | None] = contextvars.ContextVar(
    "baseline_trace_context", default=None
)


def new_run_id() -> str:
    return f"run_{uuid.uuid4().hex}"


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
                CREATE TABLE IF NOT EXISTS direct_stage_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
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
                CREATE TABLE IF NOT EXISTS direct_token_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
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
                "CREATE INDEX IF NOT EXISTS idx_direct_stage_run ON direct_stage_events(run_id, stage)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_direct_tokens_run ON direct_token_usage(run_id, stage)"
            )

    def record_stage(
        self, context: TraceContext, event_type: str, *, latency_ms: float | None = None,
        status: str | None = None, attributes_json: str | None = None,
    ) -> None:
        if not self.enabled:
            return
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO direct_stage_events
                (run_id, stage, event_type, timestamp_ms, latency_ms, status, attributes_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    context.run_id, context.stage,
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
        input_tokens = _first_int(usage, "prompt_tokens", "input_tokens")
        output_tokens = _first_int(usage, "completion_tokens", "output_tokens")
        total_tokens = _first_int(usage, "total_tokens")
        if total_tokens is None and (input_tokens is not None or output_tokens is not None):
            total_tokens = (input_tokens or 0) + (output_tokens or 0)
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO direct_token_usage
                (run_id, stage, provider, model, timestamp_ms, latency_ms,
                 input_tokens, output_tokens, cached_tokens, reasoning_tokens, total_tokens,
                 retry_index, status, usage_source, error_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    context.run_id, context.stage,
                    provider, model, int(time.time() * 1000), latency_ms,
                    input_tokens, output_tokens,
                    _as_int(details.get("cached_tokens")), _as_int(completion_details.get("reasoning_tokens")),
                    total_tokens, retry_index, status, usage_source, error_type,
                ),
            )

    def usage_summary(self, run_id: str) -> dict[str, Any]:
        """Return direct provider-reported token totals for one retrieval run."""
        empty = {
            "source": "direct_provider_responses",
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "calls": 0,
            "unreported_calls": 0,
            "by_stage": [],
            "by_execution_backend": _usage_by_backend([]),
        }
        if not self.enabled:
            return {**empty, "enabled": False}
        query = """
            SELECT stage, provider, model, COUNT(*),
                   COALESCE(SUM(input_tokens), 0), COALESCE(SUM(output_tokens), 0),
                   COALESCE(SUM(total_tokens), 0),
                   SUM(CASE WHEN total_tokens IS NULL THEN 1 ELSE 0 END)
            FROM direct_token_usage WHERE run_id = ?
            GROUP BY stage, provider, model ORDER BY stage, provider, model
        """
        with self._connect() as connection:
            rows = connection.execute(query, (run_id,)).fetchall()
        by_stage = [
            {
                "stage": row[0],
                "provider": row[1],
                "model": row[2],
                "calls": row[3],
                "input_tokens": row[4],
                "output_tokens": row[5],
                "total_tokens": row[6],
                "unreported_calls": row[7],
                "execution_backend": classify_execution_backend(row[1]),
            }
            for row in rows
        ]
        return {
            "enabled": True,
            "source": "direct_provider_responses",
            "input_tokens": sum(item["input_tokens"] for item in by_stage),
            "output_tokens": sum(item["output_tokens"] for item in by_stage),
            "total_tokens": sum(item["total_tokens"] for item in by_stage),
            "calls": sum(item["calls"] for item in by_stage),
            "unreported_calls": sum(item["unreported_calls"] for item in by_stage),
            "by_stage": by_stage,
            "by_execution_backend": _usage_by_backend(by_stage),
        }


@contextlib.contextmanager
def trace_stage(
    store: TelemetryStore, *, run_id: str, stage: str, attributes_json: str | None = None,
) -> Iterator[TraceContext]:
    context = TraceContext(run_id=run_id, stage=stage)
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


def _first_int(values: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = _as_int(values.get(key))
        if value is not None:
            return value
    return None


def classify_execution_backend(provider: object) -> str:
    normalized = str(provider or "").strip().lower()
    if normalized in {"local", "ollama", "vllm", "transformers", "llama_cpp"}:
        return "local_model"
    return "closed_api"


def _usage_by_backend(records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    result = {
        "closed_api": {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "unreported_calls": 0,
        },
        "local_model": {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "unreported_calls": 0,
        },
    }
    for record in records:
        backend = str(record.get("execution_backend") or "closed_api")
        bucket = result.setdefault(backend, {})
        for key in ("calls", "input_tokens", "output_tokens", "total_tokens", "unreported_calls"):
            bucket[key] = int(bucket.get(key, 0)) + int(record.get(key, 0) or 0)
    return result
