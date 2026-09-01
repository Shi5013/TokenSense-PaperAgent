from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import load_config
from core.final_scoring import apply_final_scoring
from core.models import Paper
from core.render import SCHEMA_VERSION, paper_to_dict, validate_payload
from core.visualize import render_visualization


def rescore_json(input_path: Path, output_path: Path) -> tuple[Path, Path]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("Input JSON has no results array")
    papers = [_paper_from_result(result) for result in raw_results if isinstance(result, dict)]
    config = load_config()
    ranked, scoring_metadata = apply_final_scoring(
        papers,
        venue_rankings_file=config.venue_rankings_file,
        venue_min_coverage=config.venue_min_coverage,
    )
    payload["schema_version"] = SCHEMA_VERSION
    payload["schema_name"] = "reranker_top30.schema.json"
    task = payload.setdefault("task", {})
    task["result_type"] = "weighted_final_top30"
    task["rescored_at"] = datetime.now(timezone.utc).isoformat()
    execution = payload.setdefault("execution", {})
    execution["final_scoring"] = scoring_metadata
    payload["results"] = [paper_to_dict(paper, rank) for rank, paper in enumerate(ranked, 1)]
    _update_graph(payload)
    previous_warnings = [str(item) for item in payload.get("warnings", [])]
    scoring_warnings = (
        [str(scoring_metadata["venue_note"])]
        if scoring_metadata.get("venue_note")
        else []
    )
    payload["warnings"] = []
    payload["warnings"] = list(
        dict.fromkeys([*previous_warnings, *scoring_warnings, *validate_payload(payload)])
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path = output_path.with_suffix(".html")
    render_visualization(output_path, html_path)
    return output_path, html_path


def _paper_from_result(result: dict[str, Any]) -> Paper:
    allowed = {
        name
        for name, dataclass_field in Paper.__dataclass_fields__.items()
        if dataclass_field.init
    }
    values = {name: value for name, value in result.items() if name in allowed}
    paper = Paper(**values)
    raw_relevance = result.get("reranker_score")
    if isinstance(raw_relevance, (int, float)):
        paper.reranker_score = float(raw_relevance)
        paper.score = float(raw_relevance)
    return paper


def _update_graph(payload: dict[str, Any]) -> None:
    results = payload.get("results") or []
    by_id = {result.get("canonical_id"): result for result in results}
    graph = payload.get("graph") or {}
    for node in graph.get("nodes", []):
        if not isinstance(node, dict) or node.get("type") != "Paper":
            continue
        result = by_id.get(node.get("id"))
        if result:
            node.update(
                {
                    "rank": result["rank"],
                    "score": result["final_score"],
                    "final_score": result["final_score"],
                    "reranker_score": result["reranker_score"],
                }
            )
    for edge in graph.get("edges", []):
        if not isinstance(edge, dict) or edge.get("type") != "MATCHES":
            continue
        result = by_id.get(edge.get("target"))
        if result:
            edge["confidence"] = result["reranker_score"]
            edge["final_score"] = result["final_score"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add weighted final scores to an existing reranker Top-30 JSON."
    )
    parser.add_argument("json_path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.json_path.with_name("weighted_top30.json")
    json_path, html_path = rescore_json(args.json_path, output)
    print(f"Wrote weighted JSON to {json_path}")
    print(f"Wrote visualization to {html_path}")


if __name__ == "__main__":
    main()
