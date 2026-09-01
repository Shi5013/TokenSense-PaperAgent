from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.models import Paper, QueryPlan


RESULTS_FILENAME = "reranker_top30.json"
VISUALIZATION_FILENAME = "reranker_top30.html"
SCHEMA_VERSION = "1.1"


def write_outputs(
    output_dir: Path,
    query_plan: QueryPlan,
    papers: list[Paper],
    metadata: dict[str, Any],
) -> Path:
    """Write one canonical JSON and derive every human-facing view from it."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = build_payload(query_plan, papers, metadata)
    warnings = validate_payload(payload)
    payload["warnings"] = list(dict.fromkeys([*payload["warnings"], *warnings]))
    result_path = output_dir / RESULTS_FILENAME
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    from core.visualize import render_visualization

    render_visualization(result_path, output_dir / VISUALIZATION_FILENAME)
    return result_path


def build_payload(
    query_plan: QueryPlan,
    papers: list[Paper],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    graph = _build_graph(query_plan, papers, metadata)
    return {
        "schema_version": SCHEMA_VERSION,
        "schema_name": "reranker_top30.schema.json",
        "task": {
            "run_id": metadata.get("run_id"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "original_query": query_plan.original_query,
            "result_type": "weighted_final_top30",
        },
        "query_analysis": asdict(query_plan),
        "retrieval_summary": {
            key: metadata.get(key)
            for key in (
                "api_calls",
                "cache_hits",
                "raw_candidates",
                "deduped_candidates",
                "hard_constraint_rejections",
                "reranker_input_candidates",
                "returned",
                "graph_neighbor_nodes",
                "elapsed_seconds",
            )
        },
        "execution": {
            "routing": metadata.get("routing", {}),
            "query_parser": metadata.get("llm", {}),
            "reranker": metadata.get("reranker", {}),
            "final_scoring": metadata.get("final_scoring", {}),
            "graph_expansion": metadata.get("graph_expansion", {}),
            "provider_calls": metadata.get("call_metrics", []),
            "errors": metadata.get("errors", []),
        },
        "token_usage": metadata.get("token_usage", {}),
        "results": [paper_to_dict(paper, rank) for rank, paper in enumerate(papers, 1)],
        "graph": graph,
        "warnings": list(metadata.get("warnings", [])),
    }


def validate_payload(payload: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        warnings.append("schema_version is missing or unsupported")
    results = payload.get("results")
    if not isinstance(results, list):
        return [*warnings, "results must be an array"]
    if len(results) > 30:
        warnings.append("results contains more than Top-30")
    identifiers: set[str] = set()
    for expected_rank, result in enumerate(results, 1):
        if not isinstance(result, dict):
            warnings.append(f"result[{expected_rank}] is not an object")
            continue
        if result.get("rank") != expected_rank:
            warnings.append(f"rank mismatch at result[{expected_rank}]")
        identifier = result.get("canonical_id")
        if not identifier:
            warnings.append(f"result[{expected_rank}] has no canonical_id")
        elif identifier in identifiers:
            warnings.append(f"duplicate canonical_id: {identifier}")
        else:
            identifiers.add(identifier)
        score = result.get("reranker_score")
        if not isinstance(score, (int, float)) or not 0.0 <= score <= 1.0:
            warnings.append(f"result[{expected_rank}] reranker_score is outside [0,1]")
        final_score = result.get("final_score")
        if not isinstance(final_score, (int, float)) or not 0.0 <= final_score <= 1.0:
            warnings.append(f"result[{expected_rank}] final_score is outside [0,1]")

    graph = payload.get("graph") or {}
    node_ids = {
        node.get("id") for node in graph.get("nodes", []) if isinstance(node, dict) and node.get("id")
    }
    for edge in graph.get("edges", []):
        if edge.get("source") not in node_ids or edge.get("target") not in node_ids:
            warnings.append(f"graph edge has a missing endpoint: {edge.get('id', 'unknown')}")
    return warnings


def paper_to_dict(paper: Paper, rank: int) -> dict[str, Any]:
    data = asdict(paper)
    data["rank"] = rank
    data["canonical_id"] = paper.canonical_id()
    data["reranker_score"] = _bounded_score(paper.reranker_score)
    data["final_score"] = _bounded_score(
        paper.final_score if paper.final_score is not None else paper.score
    )
    data.pop("score", None)
    return data


def _build_graph(
    plan: QueryPlan,
    papers: list[Paper],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    query_id = f"query:{metadata.get('run_id') or 'current'}"
    nodes: dict[str, dict[str, Any]] = {
        query_id: {"id": query_id, "type": "Query", "label": plan.original_query}
    }
    edges: dict[str, dict[str, Any]] = {}
    graph_neighbors = [
        item for item in metadata.get("graph_neighbors", []) if isinstance(item, Paper)
    ]
    all_papers = [*papers, *graph_neighbors]
    openalex_to_canonical = {
        paper.external_ids.get("OpenAlex"): paper.canonical_id()
        for paper in all_papers
        if paper.external_ids.get("OpenAlex")
    }
    result_ids = {paper.canonical_id() for paper in papers}
    reranker_backend = str((metadata.get("reranker") or {}).get("backend") or "rules")
    for rank, paper in enumerate(papers, 1):
        paper_id = paper.canonical_id()
        nodes[paper_id] = {
            "id": paper_id,
            "type": "Paper",
            "label": paper.title,
            "rank": rank,
            "score": _bounded_score(paper.final_score),
            "final_score": _bounded_score(paper.final_score),
            "reranker_score": _bounded_score(paper.reranker_score),
            "year": paper.year,
            "url": paper.url,
            "is_result": True,
        }
        match_id = f"{query_id}|MATCHES|{paper_id}"
        edges[match_id] = {
            "id": match_id,
            "source": query_id,
            "target": paper_id,
            "type": "MATCHES",
            "provenance": reranker_backend,
            "confidence": _bounded_score(paper.reranker_score),
            "final_score": _bounded_score(paper.final_score),
        }
        for author in paper.authors[:5]:
            author_id = f"author:{_slug(author)}"
            nodes.setdefault(author_id, {"id": author_id, "type": "Author", "label": author})
            edge_id = f"{author_id}|AUTHOR_OF|{paper_id}"
            edges[edge_id] = {
                "id": edge_id,
                "source": author_id,
                "target": paper_id,
                "type": "AUTHOR_OF",
                "provenance": "source_api",
            }
        if paper.venue:
            venue_id = f"venue:{_slug(paper.venue)}"
            nodes.setdefault(
                venue_id, {"id": venue_id, "type": "Venue", "label": paper.venue}
            )
            edge_id = f"{paper_id}|PUBLISHED_IN|{venue_id}"
            edges[edge_id] = {
                "id": edge_id,
                "source": paper_id,
                "target": venue_id,
                "type": "PUBLISHED_IN",
                "provenance": "source_api",
            }
    for paper in graph_neighbors:
        paper_id = paper.canonical_id()
        nodes.setdefault(
            paper_id,
            {
                "id": paper_id,
                "type": "Paper",
                "label": paper.title,
                "rank": None,
                "score": None,
                "final_score": None,
                "reranker_score": None,
                "year": paper.year,
                "url": paper.url,
                "is_result": False,
                "citation_neighbor": True,
            },
        )
    for paper in all_papers:
        paper_id = paper.canonical_id()
        for reference in paper.references:
            target = openalex_to_canonical.get(reference)
            if target and target != paper_id:
                edge_id = f"{paper_id}|CITES|{target}"
                edges[edge_id] = {
                    "id": edge_id,
                    "source": paper_id,
                    "target": target,
                    "type": "CITES",
                    "provenance": "openalex",
                }
    edges.update(_similarity_edges(papers))
    edge_counts = Counter(edge["type"] for edge in edges.values())
    return {
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
        "summary": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "result_papers": len(result_ids),
            "citation_neighbors": len(graph_neighbors),
            "edge_types": dict(sorted(edge_counts.items())),
        },
    }


def _similarity_edges(papers: list[Paper]) -> dict[str, dict[str, Any]]:
    tokens = {paper.canonical_id(): _similarity_tokens(paper) for paper in papers}
    candidate_edges: dict[tuple[str, str], float] = {}
    for paper in papers:
        source = paper.canonical_id()
        scored: list[tuple[float, str]] = []
        for other in papers:
            target = other.canonical_id()
            if source == target:
                continue
            overlap = tokens[source].intersection(tokens[target])
            union = tokens[source].union(tokens[target])
            score = len(overlap) / len(union) if len(overlap) >= 2 and union else 0.0
            if score >= 0.08:
                scored.append((score, target))
        for score, target in sorted(scored, key=lambda item: (-item[0], item[1]))[:2]:
            pair = tuple(sorted((source, target)))
            candidate_edges[pair] = max(score, candidate_edges.get(pair, 0.0))
    result: dict[str, dict[str, Any]] = {}
    for (source, target), score in sorted(candidate_edges.items()):
        edge_id = f"{source}|SIMILAR_TO|{target}"
        result[edge_id] = {
            "id": edge_id,
            "source": source,
            "target": target,
            "type": "SIMILAR_TO",
            "provenance": "algorithmic",
            "algorithm": "token_jaccard_v1",
            "score": round(score, 6),
            "undirected": True,
        }
    return result


def _similarity_tokens(paper: Paper) -> set[str]:
    text = f"{paper.title} {paper.abstract[:1200]}".lower()
    return {
        token
        for token in re.findall(r"[a-z0-9\u4e00-\u9fff]+", text)
        if len(token) >= 3 and token not in _SIMILARITY_STOPWORDS
    }


_SIMILARITY_STOPWORDS = {
    "and", "are", "for", "from", "into", "large", "model", "models", "paper",
    "that", "the", "their", "this", "using", "with",
}


def _slug(text: str) -> str:
    normalized = "".join(char.lower() if char.isalnum() else "-" for char in text)
    return "-".join(part for part in normalized.split("-") if part)[:120]


def _bounded_score(value: object) -> float:
    try:
        return round(min(1.0, max(0.0, float(value))), 6)
    except (TypeError, ValueError):
        return 0.0
