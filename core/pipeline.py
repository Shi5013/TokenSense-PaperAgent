from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Callable

from core.config import Config, PROJECT_ROOT, load_config
from core.constraints import apply_hard_constraints
from core.final_scoring import apply_final_scoring
from core.models import Paper, QueryPlan
from core.normalize import dedupe_papers
from core.render import write_outputs
from core.router import QueryRoute, RouteDecision, extract_rule_signals, route_query
from llm.query_parser import parse_query
from observability.telemetry import (
    TelemetryStore,
    classify_execution_backend,
    new_run_id,
    trace_stage,
)
from providers import (
    ProviderResult,
    resolve_openalex_works,
    search_core,
    search_openalex,
    search_pubmed,
    search_semantic_scholar,
    search_serpapi,
)
from rerankers.rules import rank_papers, rerank_papers


Provider = Callable[[str, Config], ProviderResult]
_PROVIDERS: dict[str, Provider] = {
    "openalex": search_openalex,
    "semantic_scholar": search_semantic_scholar,
    "core": search_core,
    "serpapi": search_serpapi,
    "pubmed": search_pubmed,
}
_GENERIC_PROVIDERS = ("openalex", "semantic_scholar")
_SUPPLEMENTAL_PROVIDERS = ("core", "serpapi")


def run_search(query: str, output_dir: Path | None = None) -> tuple[Path, dict]:
    config = load_config()
    started = time.time()
    run_id = new_run_id()
    store = TelemetryStore(config.telemetry_db, enabled=config.telemetry_enabled)
    warnings: list[str] = []

    with trace_stage(store, run_id=run_id, stage="query_route"):
        rule_signals = extract_rule_signals(query)
        rule_decision = (
            route_query(query, rule_signals)
            if config.router_enabled
            else RouteDecision(QueryRoute.CONSTRAINED, 0.0, ("router_disabled",))
        )
    with trace_stage(store, run_id=run_id, stage="query_parse_expand"):
        plan, llm_metadata = parse_query(
            query,
            config,
            rule_signals,
            fallback_route=rule_decision.route.value,
        )
        decision = _resolve_route(rule_decision, plan)
    if plan.conflicts:
        warnings.append(
            "Deterministic rules disagreed with model output: " + ", ".join(plan.conflicts)
        )

    search_queries, search_config = _execution_plan(config, plan.search_queries, query, decision)
    primary, supplemental = _select_providers(config, plan, decision)
    if not primary:
        warnings.append("No applicable paper provider is enabled for this query")
    raw_papers, call_metrics, errors, api_calls = _search_sources(
        search_queries, primary, search_config, store, run_id
    )

    primary_deduped = dedupe_papers(raw_papers)
    all_planned_queries = _dedupe_queries([*plan.search_queries, query])
    unused_queries = [item for item in all_planned_queries if item not in search_queries]
    remaining_query_slots = max(0, config.max_search_queries - len(search_queries))
    adaptive_queries = unused_queries[:remaining_query_slots]
    if (
        primary
        and adaptive_queries
        and len(primary_deduped) < config.supplemental_recall_threshold
        and api_calls < config.provider_max_calls
    ):
        extra_papers, extra_metrics, extra_errors, extra_calls = _search_sources(
            adaptive_queries,
            primary,
            replace(config, per_query_limit=config.constrained_per_query_limit),
            store,
            run_id,
            call_budget=max(0, config.provider_max_calls - api_calls),
        )
        search_queries.extend(adaptive_queries)
        raw_papers.extend(extra_papers)
        call_metrics.extend(extra_metrics)
        errors.extend(extra_errors)
        api_calls += extra_calls
        primary_deduped = dedupe_papers(raw_papers)
    use_supplemental = bool(supplemental) and (
        decision.route == QueryRoute.EXPLORATORY
        or len(primary_deduped) < config.supplemental_recall_threshold
        or plan.hard_constraints.get("open_access_only") is True
    )
    if use_supplemental:
        extra_papers, extra_metrics, extra_errors, extra_calls = _search_sources(
            search_queries,
            supplemental,
            search_config,
            store,
            run_id,
            call_budget=max(0, config.provider_max_calls - api_calls),
        )
        raw_papers.extend(extra_papers)
        call_metrics.extend(extra_metrics)
        errors.extend(extra_errors)
        api_calls += extra_calls

    with trace_stage(store, run_id=run_id, stage="candidate_dedup_filter"):
        deduped = dedupe_papers(raw_papers)
        filtered, rejected = apply_hard_constraints(deduped, plan)
        # Coarse relevance avoids truncating candidates by API arrival order.
        candidates = rank_papers(filtered, plan)[: config.max_candidates]

    rerank_stage = "qwen_rerank" if config.reranker == "qwen" else "rule_rerank"
    with trace_stage(store, run_id=run_id, stage=rerank_stage):
        ranked, rerank_metadata = rerank_papers(candidates, plan, config)
        ranked = ranked[: min(30, config.top_k)]
    with trace_stage(store, run_id=run_id, stage="final_scoring"):
        ranked, final_scoring_metadata = apply_final_scoring(
            ranked,
            venue_rankings_file=config.venue_rankings_file,
            venue_min_coverage=config.venue_min_coverage,
        )
    graph_neighbors: list[Paper] = []
    graph_expansion_metadata: dict[str, object] = {
        "enabled": config.graph_expand_enabled,
        "status": "not_needed",
        "seed_papers": min(len(ranked), config.graph_seed_count),
        "requested_reference_ids": 0,
        "resolved_neighbor_nodes": 0,
        "api_calls": 0,
    }
    if config.graph_expand_enabled and ranked:
        with trace_stage(store, run_id=run_id, stage="citation_graph_expand"):
            graph_neighbors, graph_expansion_metadata, graph_result = _expand_citation_graph(
                ranked,
                config,
                remaining_api_calls=max(0, config.provider_max_calls - api_calls),
            )
        api_calls += graph_result.api_calls
        if graph_result.api_calls or graph_result.cache_hits or graph_result.warnings:
            call_metrics.append(
                {
                    "provider": "openalex_graph",
                    "query": graph_result.request_query,
                    "compiled_query": graph_result.request_query,
                    "request_filters": graph_result.request_filters,
                    "elapsed_seconds": graph_expansion_metadata.get("elapsed_seconds", 0),
                    "returned": len(graph_result.papers),
                    "api_calls": graph_result.api_calls,
                    "cache_hits": graph_result.cache_hits,
                    "retries": graph_result.retries,
                    "warnings": graph_result.warnings,
                }
            )
    if final_scoring_metadata.get("venue_note"):
        warnings.append(str(final_scoring_metadata["venue_note"]))
    if rerank_metadata.get("status") == "fallback":
        warnings.append(str(rerank_metadata.get("reason") or "Reranker used fallback rules"))
    for metric in call_metrics:
        for provider_warning in metric.get("warnings", []):
            warnings.append(f"{metric.get('provider')}: {provider_warning}")

    token_usage = (
        store.usage_summary(run_id)
        if config.telemetry_enabled
        else _token_usage_from_metadata(llm_metadata, rerank_metadata)
    )
    token_usage["search_api_calls"] = api_calls
    token_usage["local_compute"] = {
        "model_calls": int(
            (token_usage.get("by_execution_backend") or {})
            .get("local_model", {})
            .get("calls", 0)
        ),
        "gpu_time_ms": 0,
        "peak_gpu_memory_bytes": 0,
        "note": "No local model backend is configured" if config.reranker != "local" else None,
    }
    if output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = PROJECT_ROOT / "outputs" / stamp
    metadata = {
        "run_id": run_id,
        "token_usage": token_usage,
        "api_calls": api_calls,
        "cache_hits": sum(int(item.get("cache_hits", 0)) for item in call_metrics),
        "raw_candidates": len(raw_papers),
        "deduped_candidates": len(deduped),
        "hard_constraint_rejections": len(rejected),
        "reranker_input_candidates": len(candidates),
        "returned": len(ranked),
        "graph_neighbor_nodes": len(graph_neighbors),
        "elapsed_seconds": round(time.time() - started, 3),
        "llm": llm_metadata,
        "reranker": rerank_metadata,
        "final_scoring": final_scoring_metadata,
        "graph_expansion": graph_expansion_metadata,
        "graph_neighbors": graph_neighbors,
        "routing": {
            "route": decision.route.value,
            "confidence": plan.confidence,
            "complexity_score": decision.complexity_score,
            "reasons": list(decision.reasons),
            "clarification_needed": decision.clarification_needed,
            "clarification_note": (
                "The query may be ambiguous; searched conservative branches without blocking."
                if decision.clarification_needed
                else None
            ),
            "search_queries": search_queries,
            "primary_providers": list(primary),
            "supplemental_providers": list(supplemental) if use_supplemental else [],
            "per_query_limit": search_config.per_query_limit,
        },
        "call_metrics": call_metrics,
        "errors": errors,
        "warnings": warnings,
    }
    with trace_stage(store, run_id=run_id, stage="output_render"):
        write_outputs(output_dir, plan, ranked, metadata)
    return output_dir, metadata


def _resolve_route(rule_decision: RouteDecision, plan: QueryPlan) -> RouteDecision:
    """Prefer a valid model decision, but prevent silent low-confidence under-routing."""
    if plan.used_fallback:
        return rule_decision
    try:
        model_route = QueryRoute(plan.route)
    except ValueError:
        model_route = QueryRoute.CONSTRAINED
    confidence = max(0.0, plan.confidence - 0.15 * len(plan.conflicts))
    reasons = [*rule_decision.reasons, f"model_route:{model_route.value}"]
    if plan.ambiguities:
        return RouteDecision(QueryRoute.CLARIFY, rule_decision.complexity_score, tuple(reasons), True)
    if model_route == QueryRoute.DIRECT and confidence < 0.7:
        reasons.append("low_confidence_under_route_prevented")
        model_route = QueryRoute.CONSTRAINED
    if (
        model_route == QueryRoute.DIRECT
        and rule_decision.route in {QueryRoute.CONSTRAINED, QueryRoute.EXPLORATORY}
        and rule_decision.complexity_score >= 0.2
    ):
        reasons.append("structural_under_route_prevented")
        model_route = rule_decision.route
    return RouteDecision(
        model_route,
        rule_decision.complexity_score,
        tuple(dict.fromkeys(reasons)),
        model_route == QueryRoute.CLARIFY,
    )


def _execution_plan(
    config: Config,
    planned_queries: list[str],
    original_query: str,
    decision: RouteDecision,
) -> tuple[list[str], Config]:
    if "router_disabled" in decision.reasons:
        return _dedupe_queries([*planned_queries, original_query])[: config.max_search_queries], config
    if decision.route == QueryRoute.DIRECT:
        queries = _dedupe_queries([*planned_queries, original_query])
        return (
            queries[: max(1, config.direct_max_search_queries)],
            replace(config, per_query_limit=config.direct_per_query_limit),
        )
    queries = _dedupe_queries([*planned_queries, original_query])
    if decision.route == QueryRoute.EXPLORATORY:
        return (
            queries[: config.exploratory_max_search_queries],
            replace(config, per_query_limit=config.exploratory_per_query_limit),
        )
    return (
        queries[: config.constrained_max_search_queries],
        replace(config, per_query_limit=config.constrained_per_query_limit),
    )


def _select_providers(
    config: Config,
    plan: QueryPlan,
    decision: RouteDecision,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    enabled = tuple(name for name in config.enabled_providers if name in _PROVIDERS)
    primary = [name for name in _GENERIC_PROVIDERS if name in enabled]
    biomedical = bool(plan.rule_signals.get("biomedical")) or any(
        term.lower() in {"biomedicine", "medicine", "clinical", "medical"}
        for term in plan.domains
    )
    if biomedical and "pubmed" in enabled:
        primary.append("pubmed")
    supplemental = [name for name in _SUPPLEMENTAL_PROVIDERS if name in enabled]
    if not primary:
        primary = [name for name in enabled if name not in supplemental and name != "pubmed"]
        if not primary and biomedical and "pubmed" in enabled:
            primary = ["pubmed"]
    if decision.route == QueryRoute.DIRECT:
        supplemental = [name for name in supplemental if name == "core"]
    return tuple(primary), tuple(supplemental)


def _search_sources(
    queries: list[str],
    provider_names: tuple[str, ...],
    config: Config,
    store: TelemetryStore,
    run_id: str,
    call_budget: int | None = None,
) -> tuple[list[Paper], list[dict[str, object]], list[dict[str, str]], int]:
    papers: list[Paper] = []
    metrics: list[dict[str, object]] = []
    errors: list[dict[str, str]] = []
    api_calls = 0
    scheduled_calls = 0
    serpapi_calls = 0
    budget = config.provider_max_calls if call_budget is None else call_budget
    for search_query in queries:
        selected: list[str] = []
        for provider_name in provider_names:
            call_cost = 2 if provider_name == "pubmed" else 1
            if scheduled_calls + call_cost > budget:
                break
            if provider_name == "serpapi" and serpapi_calls >= config.serpapi_max_calls:
                continue
            selected.append(provider_name)
            scheduled_calls += call_cost
            if provider_name == "serpapi":
                serpapi_calls += 1
        if not selected:
            break
        with ThreadPoolExecutor(max_workers=len(selected)) as executor:
            futures = {
                executor.submit(
                    _call_provider, provider_name, search_query, config, store, run_id
                ): provider_name
                for provider_name in selected
            }
            for future in as_completed(futures):
                provider_name = futures[future]
                try:
                    result, elapsed = future.result()
                    papers.extend(result.papers)
                    api_calls += result.api_calls
                    metrics.append(
                        {
                            "provider": provider_name,
                            "query": search_query,
                            "compiled_query": result.request_query or search_query,
                            "request_filters": result.request_filters,
                            "elapsed_seconds": elapsed,
                            "returned": len(result.papers),
                            "api_calls": result.api_calls,
                            "cache_hits": result.cache_hits,
                            "retries": result.retries,
                            "warnings": result.warnings,
                        }
                    )
                except Exception as exc:
                    error = {"provider": provider_name, "query": search_query, "error": repr(exc)}
                    errors.append(error)
                    metrics.append({**error, "returned": 0, "api_calls": 0, "cache_hits": 0})
        if config.provider_delay_seconds > 0:
            time.sleep(config.provider_delay_seconds)
    return papers, metrics, errors, api_calls


def _expand_citation_graph(
    ranked: list[Paper], config: Config, *, remaining_api_calls: int
) -> tuple[list[Paper], dict[str, object], ProviderResult]:
    started = time.perf_counter()
    seeds = ranked[: config.graph_seed_count]
    reference_counts = Counter(
        reference for paper in seeds for reference in paper.references if reference
    )
    ordered_ids = [
        reference
        for reference, _ in sorted(
            reference_counts.items(), key=lambda item: (-item[1], item[0])
        )[: config.graph_max_neighbor_nodes]
    ]
    if not ordered_ids or remaining_api_calls <= 0:
        empty = ProviderResult([], api_calls=0, request_query="[no OpenAlex references]")
        return [], {
            "enabled": True,
            "status": "no_reference_ids" if not ordered_ids else "api_budget_exhausted",
            "seed_papers": len(seeds),
            "requested_reference_ids": len(ordered_ids),
            "resolved_neighbor_nodes": 0,
            "api_calls": 0,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }, empty
    result = resolve_openalex_works(
        ordered_ids,
        config,
        max_results=config.graph_max_neighbor_nodes,
        max_api_calls=min(config.graph_max_api_calls, remaining_api_calls),
    )
    result_papers = dedupe_papers(result.papers)
    result_ids = {paper.canonical_id() for paper in ranked}
    neighbors = [paper for paper in result_papers if paper.canonical_id() not in result_ids]
    return neighbors, {
        "enabled": True,
        "status": "success" if neighbors else "no_neighbors_resolved",
        "seed_papers": len(seeds),
        "requested_reference_ids": len(ordered_ids),
        "resolved_neighbor_nodes": len(neighbors),
        "api_calls": result.api_calls,
        "cache_hits": result.cache_hits,
        "max_neighbor_nodes": config.graph_max_neighbor_nodes,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }, result


def _call_provider(
    provider_name: str,
    query: str,
    config: Config,
    store: TelemetryStore,
    run_id: str,
) -> tuple[ProviderResult, float]:
    started = time.perf_counter()
    with trace_stage(store, run_id=run_id, stage=f"provider_search:{provider_name}"):
        result = _PROVIDERS[provider_name](query, config)
    return result, round(time.perf_counter() - started, 3)


def _dedupe_queries(queries: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for query in queries:
        normalized = " ".join(query.split())
        if normalized and normalized.lower() not in seen:
            seen.add(normalized.lower())
            result.append(normalized)
    return result


def _token_usage_from_metadata(
    llm_metadata: dict[str, object],
    rerank_metadata: dict[str, object],
) -> dict[str, object]:
    """Keep direct token totals in JSON even when SQLite persistence is disabled."""
    records: list[dict[str, object]] = []
    llm_usage = llm_metadata.get("usage")
    if isinstance(llm_usage, dict):
        records.append(
            _usage_record(
                "query_parse_expand",
                str(llm_metadata.get("provider") or "unknown"),
                str(llm_metadata.get("model") or "unknown"),
                llm_usage,
            )
        )
    rerank_usage = rerank_metadata.get("usage")
    if isinstance(rerank_usage, dict):
        records.append(
            _usage_record(
                "qwen_rerank",
                "dashscope",
                str(rerank_metadata.get("model") or "unknown"),
                rerank_usage,
            )
        )
    return {
        "enabled": True,
        "persistence_enabled": False,
        "source": "direct_provider_responses",
        "input_tokens": sum(int(record["input_tokens"]) for record in records),
        "output_tokens": sum(int(record["output_tokens"]) for record in records),
        "total_tokens": sum(int(record["total_tokens"]) for record in records),
        "calls": len(records),
        "unreported_calls": sum(int(record["unreported_calls"]) for record in records),
        "by_stage": records,
        "by_execution_backend": _usage_by_execution_backend(records),
    }


def _usage_record(
    stage: str,
    provider: str,
    model: str,
    usage: dict[str, object],
) -> dict[str, object]:
    input_tokens = _usage_int(usage, "prompt_tokens", "input_tokens")
    output_tokens = _usage_int(usage, "completion_tokens", "output_tokens")
    total_tokens = _usage_int(usage, "total_tokens")
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens
    return {
        "stage": stage,
        "provider": provider,
        "model": model,
        "calls": 1,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "unreported_calls": 0 if total_tokens else 1,
        "execution_backend": classify_execution_backend(provider),
    }


def _usage_by_execution_backend(
    records: list[dict[str, object]],
) -> dict[str, dict[str, int]]:
    result = {
        backend: {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "unreported_calls": 0,
        }
        for backend in ("closed_api", "local_model")
    }
    for record in records:
        backend = str(record.get("execution_backend") or "closed_api")
        bucket = result.setdefault(backend, {})
        for key in ("calls", "input_tokens", "output_tokens", "total_tokens", "unreported_calls"):
            bucket[key] = int(bucket.get(key, 0)) + int(record.get(key, 0) or 0)
    return result


def _usage_int(values: dict[str, object], *keys: str) -> int:
    for key in keys:
        value = values.get(key)
        if isinstance(value, (int, float)):
            return max(0, int(value))
    return 0
