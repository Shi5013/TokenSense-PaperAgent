from __future__ import annotations

import json
import time
import urllib.error
import uuid
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Callable

from core.config import Config, PROJECT_ROOT, load_config
from core.models import Paper
from core.normalize import dedupe_papers
from core.render import write_outputs
from core.router import QueryRoute, RouteDecision, route_query
from llm.query_parser import parse_query
from observability.telemetry import TelemetryStore, new_run_id, trace_stage
from providers.openalex import search_openalex
from providers.semantic_scholar import search_semantic_scholar
from rerankers.rules import rerank_papers


Provider = Callable[[str, Config], list[Paper]]


def run_search(query: str, output_dir: Path | None = None) -> tuple[Path, dict]:
    config = load_config()
    started = time.time()
    run_id = new_run_id()
    tool_call_id = f"tool_{uuid.uuid4().hex}"
    store = TelemetryStore(config.telemetry_db, enabled=config.telemetry_enabled)
    with trace_stage(store, run_id=run_id, tool_call_id=tool_call_id, tenant_id=config.telemetry_tenant_id, stage="query_route"):
        decision = route_query(query) if config.router_enabled else RouteDecision(
            route=QueryRoute.CONSTRAINED,
            complexity_score=0.0,
            reasons=("router_disabled",),
        )
    with trace_stage(store, run_id=run_id, tool_call_id=tool_call_id, tenant_id=config.telemetry_tenant_id, stage="query_parse_expand"):
        plan, llm_metadata = _build_query_plan(query, config, decision)
    search_queries, search_config, active_providers = _execution_plan(config, plan.search_queries, query, decision)
    raw_papers: list[Paper] = []
    errors: list[dict[str, str]] = []
    call_metrics: list[dict[str, object]] = []
    api_calls = 0

    providers = [
        ("openalex", search_openalex),
        ("semantic_scholar", search_semantic_scholar),
    ]
    for search_query in search_queries:
        for provider_name, provider in providers:
            if provider_name not in active_providers:
                continue
            api_calls += 1
            call_started = time.time()
            try:
                with trace_stage(store, run_id=run_id, tool_call_id=tool_call_id, tenant_id=config.telemetry_tenant_id, stage="provider_search"):
                    provider_papers = provider(search_query, search_config)
                raw_papers.extend(provider_papers)
                call_metrics.append(
                    {
                        "provider": provider_name,
                        "query": search_query,
                        "elapsed_seconds": round(time.time() - call_started, 3),
                        "returned": len(provider_papers),
                    }
                )
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                elapsed = round(time.time() - call_started, 3)
                errors.append({"provider": provider_name, "query": search_query, "error": repr(exc)})
                call_metrics.append(
                    {
                        "provider": provider_name,
                        "query": search_query,
                        "elapsed_seconds": elapsed,
                        "returned": 0,
                        "error": repr(exc),
                    }
                )
            if config.provider_delay_seconds > 0:
                time.sleep(config.provider_delay_seconds)

    with trace_stage(store, run_id=run_id, tool_call_id=tool_call_id, tenant_id=config.telemetry_tenant_id, stage="candidate_dedup"):
        candidates = dedupe_papers(raw_papers)[: config.max_candidates]
    rerank_stage = "qwen_rerank" if config.reranker == "qwen" else "rule_rerank"
    with trace_stage(store, run_id=run_id, tool_call_id=tool_call_id, tenant_id=config.telemetry_tenant_id, stage=rerank_stage):
        ranked, rerank_metadata = rerank_papers(candidates, plan, config)
        ranked = ranked[: config.top_k]
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = PROJECT_ROOT / "outputs" / stamp
    metadata = {
        "run_id": run_id,
        "tool_call_id": tool_call_id,
        "telemetry_db": config.telemetry_db if config.telemetry_enabled else None,
        "api_calls": api_calls,
        "raw_candidates": len(raw_papers),
        "deduped_candidates": len(candidates),
        "returned": len(ranked),
        "elapsed_seconds": round(time.time() - started, 3),
        "llm": llm_metadata,
        "reranker": rerank_metadata,
        "routing": {
            "route": decision.route.value,
            "complexity_score": decision.complexity_score,
            "reasons": list(decision.reasons),
            "clarification_needed": decision.clarification_needed,
            "clarification_note": (
                "The query may be ambiguous; searched conservatively without blocking for user input."
                if decision.clarification_needed
                else None
            ),
            "search_queries": search_queries,
            "providers": list(active_providers),
            "per_query_limit": search_config.per_query_limit,
        },
        "call_metrics": call_metrics,
        "errors": errors,
    }
    with trace_stage(store, run_id=run_id, tool_call_id=tool_call_id, tenant_id=config.telemetry_tenant_id, stage="output_render"):
        write_outputs(output_dir, plan, ranked, metadata)
    return output_dir, metadata


def _build_query_plan(query: str, config: Config, decision: RouteDecision):
    if decision.route == QueryRoute.DIRECT:
        return QueryPlan.fallback(query), {"provider": "router_fallback", "reason": "direct route"}
    return parse_query(query, config)


def _execution_plan(
    config: Config,
    planned_queries: list[str],
    original_query: str,
    decision: RouteDecision,
) -> tuple[list[str], Config, tuple[str, ...]]:
    """Allocate query and provider budgets without changing provider implementations."""

    if "router_disabled" in decision.reasons:
        return (
            planned_queries[: config.max_search_queries],
            config,
            config.enabled_providers,
        )

    if decision.route == QueryRoute.DIRECT:
        enabled = tuple(config.enabled_providers[:1])
        return [original_query], replace(
            config,
            per_query_limit=config.direct_per_query_limit,
        ), enabled

    queries = _dedupe_queries([original_query, *planned_queries])
    if decision.route == QueryRoute.EXPLORATORY:
        return (
            queries[: config.exploratory_max_search_queries],
            replace(config, per_query_limit=config.exploratory_per_query_limit),
            config.enabled_providers,
        )

    # CLARIFY is non-blocking in this CLI baseline: surface the ambiguity in
    # metadata while using the constrained path to return useful results.
    return (
        queries[: config.constrained_max_search_queries],
        replace(config, per_query_limit=config.constrained_per_query_limit),
        config.enabled_providers,
    )


def _dedupe_queries(queries: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for query in queries:
        normalized = " ".join(query.split())
        if normalized and normalized.lower() not in seen:
            seen.add(normalized.lower())
            result.append(normalized)
    return result
