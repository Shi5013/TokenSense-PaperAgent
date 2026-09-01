from __future__ import annotations

import json
import urllib.error
import urllib.request
import time
from typing import Any

from core.config import Config
from core.models import QueryPlan
from observability.telemetry import TelemetryStore, current_trace_context


SYSTEM_PROMPT = """You parse academic paper search queries.
Return only valid JSON with this schema:
{
  "route": "direct|clarify|constrained|exploratory",
  "confidence": 0.0,
  "normalized_query": "string",
  "intent": "string",
  "hard_constraints": {
    "min_year": "integer or null",
    "max_year": "integer or null",
    "years": ["integer"],
    "authors": ["string"],
    "venues": ["string"],
    "min_citations": "integer or null",
    "excluded_terms": ["string"],
    "excluded_publication_types": ["string"],
    "open_access_only": false
  },
  "semantic_criteria": ["string"],
  "ambiguities": ["string"],
  "expansion_plan": {"enabled": false, "max_depth": 0, "max_queries": 4},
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
Do not weaken, silently drop, or invent constraints. Use clarify only for a key ambiguity.
Do not add explanations."""


def parse_query(
    query: str,
    config: Config,
    rule_signals: dict[str, Any] | None = None,
    fallback_route: str = "constrained",
) -> tuple[QueryPlan, dict[str, Any]]:
    if not config.deepseek_api_key:
        return QueryPlan.fallback(query, rule_signals, fallback_route), {
            "provider": "fallback",
            "reason": "DEEPSEEK_API_KEY not set",
        }

    payload = {
        "model": config.deepseek_model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {"original_query": query, "deterministic_rule_signals": rule_signals or {}},
                    ensure_ascii=False,
                ),
            },
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {config.deepseek_api_key}",
        "Content-Type": "application/json",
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
        return QueryPlan.from_dict(query, data, rule_signals), {
            "provider": "deepseek",
            "model": config.deepseek_model,
            "usage": usage,
        }
    except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError) as exc:
        _record_direct_usage(
            config,
            {},
            round((time.perf_counter() - started) * 1000, 3),
            status="failed",
            error_type=type(exc).__name__,
        )
        return QueryPlan.fallback(query, rule_signals, fallback_route), {
            "provider": "fallback",
            "reason": repr(exc),
        }


def _record_direct_usage(
    config: Config,
    usage: dict[str, Any],
    latency_ms: float,
    status: str = "success",
    error_type: str | None = None,
) -> None:
    """Read token counts directly from the model response."""
    context = current_trace_context()
    if context is None:
        return
    TelemetryStore(config.telemetry_db, enabled=config.telemetry_enabled).record_llm_call(
        context,
        provider="deepseek",
        model=config.deepseek_model,
        latency_ms=latency_ms,
        usage=usage,
        status=status,
        usage_source="provider_reported" if usage else "unavailable",
        error_type=error_type,
    )
