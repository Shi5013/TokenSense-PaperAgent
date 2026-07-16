from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from core.models import Paper, QueryPlan


def write_outputs(
    output_dir: Path,
    query_plan: QueryPlan,
    papers: list[Paper],
    metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "query_plan": asdict(query_plan),
        "metadata": metadata,
        "results": [_paper_to_dict(paper) for paper in papers],
    }
    (output_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "results.md").write_text(_markdown(query_plan, papers, metadata), encoding="utf-8")


def _paper_to_dict(paper: Paper) -> dict[str, Any]:
    return asdict(paper)


def _markdown(plan: QueryPlan, papers: list[Paper], metadata: dict[str, Any]) -> str:
    lines = [
        f"# Paper Search Results",
        "",
        f"Query: `{plan.original_query}`",
        "",
        "## Query Plan",
        "",
        f"- Research topic: {plan.research_topic}",
        f"- Search queries: {', '.join(plan.search_queries)}",
        f"- Used fallback parser: {plan.used_fallback}",
        f"- Route: {metadata.get('routing', {}).get('route', 'not_recorded')}",
        f"- Route reasons: {', '.join(metadata.get('routing', {}).get('reasons', [])) or 'n/a'}",
        f"- Route complexity score: {metadata.get('routing', {}).get('complexity_score', 'n/a')}",
        f"- API calls: {metadata.get('api_calls')}",
        f"- Elapsed seconds: {metadata.get('elapsed_seconds')}",
        "",
        "## Top Papers",
        "",
        "| Rank | Score | Label | Year | Citations | Title | Source |",
        "|---:|---:|---|---:|---:|---|---|",
    ]
    for idx, paper in enumerate(papers, 1):
        title = _escape(paper.title)
        if paper.url:
            title = f"[{title}]({paper.url})"
        lines.append(
            f"| {idx} | {paper.score:.3f} | {paper.relevance_label} | "
            f"{paper.year or ''} | {paper.citation_count or 0} | {title} | {paper.source} |"
        )
    lines.extend(["", "## Notes", ""])
    for idx, paper in enumerate(papers, 1):
        authors = ", ".join(paper.authors[:5])
        lines.extend(
            [
                f"### {idx}. {paper.title}",
                "",
                f"- Authors: {authors}",
                f"- Venue: {paper.venue or ''}",
                f"- Source query: {paper.source_query}",
                f"- Score breakdown: {json.dumps(paper.score_breakdown, ensure_ascii=False)}",
                f"- Abstract: {(paper.abstract or '')[:700]}",
                "",
            ]
        )
    return "\n".join(lines)


def _escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")
