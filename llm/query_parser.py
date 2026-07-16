from __future__ import annotations

import json
import urllib.error
import urllib.request
import time
from typing import Any

from core.config import Config
from core.models import QueryPlan
from observability.telemetry import TelemetryStore, current_trace_context, current_trace_headers


SYSTEM_PROMPT = """You parse academic paper search queries.
Return only valid JSON with this schema:
{
  "research_topic": "string",
  "methods": ["string"],
  "tasks": ["string"],
  "datasets": ["string"],
  "domains": ["string"],
  "time_range": "string or null",
  "venues": ["string"],
  "must_have_terms": ["string"],
  "nice_to_have_terms": ["string"],
  "search_queries": ["string"]
}
Generate 3-6 concise English academic search queries. Preserve technical terms.
Do not add explanations."""


def parse_query(query: str, config: Config) -> tuple[QueryPlan, dict[str, Any]]:
    if not config.deepseek_api_key:
        return QueryPlan.fallback(query), {"provider": "fallback", "reason": "DEEPSEEK_API_KEY not set"}

    payload = {
        "model": config.deepseek_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {config.deepseek_api_key}",
        "Content-Type": "application/json",
        **current_trace_headers(),
    }
    request = urllib.request.Request(
        f"{config.deepseek_base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=config.request_timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        data = json.loads(content)
        usage = body.get("usage", {})
        _record_direct_usage(config, usage, round((time.perf_counter() - started) * 1000, 3))
        return QueryPlan.from_dict(query, data), {"provider": "deepseek", "usage": usage}
    except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError) as exc:
        return QueryPlan.fallback(query), {"provider": "fallback", "reason": repr(exc)}


def _record_direct_usage(config: Config, usage: dict[str, Any], latency_ms: float) -> None:
    """Gateway mode records the call itself; direct mode records provider usage here."""
    context = current_trace_context()
    if context is None or config.llm_gateway_enabled:
        return
    TelemetryStore(config.telemetry_db, enabled=config.telemetry_enabled).record_llm_call(
        context, provider="deepseek", model=config.deepseek_model, latency_ms=latency_ms, usage=usage,
    )
