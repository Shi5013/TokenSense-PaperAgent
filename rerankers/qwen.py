"""DashScope Qwen text-rerank adapter for academic-paper candidates."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from core.config import Config
from core.models import Paper, QueryPlan
from observability.telemetry import TelemetryStore, current_trace_context


def rerank_with_qwen(
    papers: list[Paper], plan: QueryPlan, config: Config
) -> tuple[list[Paper] | None, dict[str, Any]]:
    """Return None on an unavailable/invalid API response so callers can fall back."""
    if not config.dashscope_api_key:
        return None, {"backend": "qwen", "status": "fallback", "reason": "DASHSCOPE_API_KEY not set"}
    candidates = papers[: config.qwen_rerank_input_limit]
    if not candidates:
        return [], {"backend": "qwen", "status": "success", "input_candidates": 0, "returned": 0}

    payload = {
        "model": config.qwen_rerank_model,
        "input": {
            "query": _academic_query(plan),
            "documents": [_paper_document(paper, config.qwen_rerank_document_max_chars) for paper in candidates],
        },
        "parameters": {"return_documents": True, "top_n": min(config.qwen_rerank_top_n, len(candidates))},
    }
    request = urllib.request.Request(
        config.qwen_rerank_base_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.dashscope_api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=config.request_timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        ranked = _apply_results(candidates, body)
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        if ranked is None:
            _record_usage(config, body.get("usage"), latency_ms, "failed", "InvalidResponse")
            return None, {"backend": "qwen", "status": "fallback", "reason": "Qwen response has no valid results"}
        _record_usage(config, body.get("usage"), latency_ms, "success")
        return ranked, {
            "backend": "qwen",
            "status": "success",
            "model": config.qwen_rerank_model,
            "input_candidates": len(candidates),
            "returned": len(ranked),
            "latency_ms": latency_ms,
            "usage": body.get("usage", {}),
        }
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        _record_usage(config, None, round((time.perf_counter() - started) * 1000, 3), "failed", type(exc).__name__)
        return None, {"backend": "qwen", "status": "fallback", "reason": repr(exc)}


def _academic_query(plan: QueryPlan) -> str:
    constraints = []
    if plan.methods:
        constraints.append(f"Methods: {', '.join(plan.methods)}")
    if plan.tasks:
        constraints.append(f"Tasks: {', '.join(plan.tasks)}")
    if plan.datasets:
        constraints.append(f"Datasets: {', '.join(plan.datasets)}")
    if plan.time_range:
        constraints.append(f"Time range: {plan.time_range}")
    if plan.venues:
        constraints.append(f"Venues: {', '.join(plan.venues)}")
    if plan.must_have_terms:
        constraints.append(f"Must include: {', '.join(plan.must_have_terms)}")
    if plan.semantic_criteria:
        constraints.append(f"Semantic criteria: {'; '.join(plan.semantic_criteria)}")
    suffix = "\n".join(constraints)
    return f"Academic paper retrieval request:\n{plan.original_query}" + (f"\nHard constraints:\n{suffix}" if suffix else "")


def _paper_document(paper: Paper, max_abstract_chars: int) -> str:
    abstract = " ".join(paper.abstract.split())[:max_abstract_chars]
    return "\n".join(
        [
            f"Title: {paper.title}",
            f"Abstract: {abstract or '[not available]'}",
            f"Year: {paper.year or '[unknown]'}",
            f"Venue: {paper.venue or '[unknown]'}",
            f"Citation count: {paper.citation_count or 0}",
        ]
    )


def _apply_results(candidates: list[Paper], body: dict[str, Any]) -> list[Paper] | None:
    results = (body.get("output") or {}).get("results")
    if not isinstance(results, list):
        return None
    ranked: list[Paper] = []
    seen: set[int] = set()
    for item in results:
        if not isinstance(item, dict) or not isinstance(item.get("index"), int):
            continue
        index = item["index"]
        if index < 0 or index >= len(candidates) or index in seen:
            continue
        seen.add(index)
        paper = candidates[index]
        score = item.get("relevance_score")
        if not isinstance(score, (int, float)):
            score = 0.0
        paper.score = float(score)
        paper.reranker_score = float(score)
        paper.score_breakdown = {"qwen_rerank": float(score)}
        paper.relevance_label = "qwen_reranked_candidate"
        ranked.append(paper)
    return ranked or None


def _record_usage(
    config: Config, usage: dict[str, Any] | None, latency_ms: float, status: str, error_type: str | None = None
) -> None:
    context = current_trace_context()
    if context is None:
        return
    TelemetryStore(config.telemetry_db, enabled=config.telemetry_enabled).record_llm_call(
        context, provider="dashscope", model=config.qwen_rerank_model, latency_ms=latency_ms,
        usage=usage, status=status,
        usage_source="provider_reported" if usage else "unavailable", error_type=error_type,
    )
