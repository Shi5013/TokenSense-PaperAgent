from __future__ import annotations

import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

from core.models import Paper


BASE_WEIGHTS = {
    "relevance": 0.80,
    "recency": 0.08,
    "citation_impact": 0.08,
    "venue": 0.04,
}


def apply_final_scoring(
    papers: list[Paper],
    *,
    venue_rankings_file: str | Path,
    venue_min_coverage: float = 0.70,
    current_year: int | None = None,
) -> tuple[list[Paper], dict[str, Any]]:
    """Combine relevance, recency, citation impact, and venue quality."""
    year = current_year or datetime.now().year
    venue_lookup, venue_source = load_venue_rankings(venue_rankings_file)
    matched_ranks = [_match_venue(paper, venue_lookup) for paper in papers]
    mapped_scores = [float(rank["score"]) for rank in matched_ranks if rank is not None]
    rankable_venue_total = sum(_is_rankable_venue(paper) for paper in papers)
    coverage = (
        len(mapped_scores) / rankable_venue_total if rankable_venue_total else 0.0
    )
    venue_enabled = bool(rankable_venue_total) and coverage >= venue_min_coverage
    median_venue_score = statistics.median(mapped_scores) if mapped_scores else 0.0
    active_weights = dict(BASE_WEIGHTS)
    if not venue_enabled:
        active_weights["venue"] = 0.0
    weight_total = sum(active_weights.values()) or 1.0
    effective_weights = {
        name: value / weight_total for name, value in active_weights.items()
    }
    max_citations = max((max(0, paper.citation_count or 0) for paper in papers), default=0)
    venue_note = (
        None
        if venue_enabled
        else (
            f"Venue factor disabled: mapped {len(mapped_scores)}/{rankable_venue_total} "
            f"({coverage:.1%}), below the {venue_min_coverage:.1%} coverage threshold; "
            "R/T/C weights were renormalized."
        )
    )

    for paper, venue_rank in zip(papers, matched_ranks):
        relevance = _bounded(
            paper.reranker_score if paper.reranker_score is not None else paper.score
        )
        recency = _recency_score(paper.year, year)
        citation_impact = _citation_score(paper.citation_count, max_citations)
        venue_score = (
            float(venue_rank["score"])
            if venue_rank is not None
            else median_venue_score if venue_enabled else 0.0
        )
        venue_imputed = venue_enabled and venue_rank is None
        contributions = {
            "relevance": effective_weights["relevance"] * relevance,
            "recency": effective_weights["recency"] * recency,
            "citation_impact": effective_weights["citation_impact"] * citation_impact,
            "venue": effective_weights["venue"] * venue_score,
        }
        final_score = sum(contributions.values())
        paper.reranker_score = relevance
        paper.final_score = _bounded(final_score)
        paper.score = paper.final_score
        paper.venue_rank = (
            {**venue_rank, "imputed": False}
            if venue_rank is not None
            else {
                "scheme": None,
                "tier": None,
                "score": round(venue_score, 6) if venue_enabled else None,
                "matched_name": None,
                "imputed": venue_imputed,
            }
        )
        paper.score_breakdown = {
            "relevance_score": round(relevance, 6),
            "recency_score": round(recency, 6),
            "citation_impact_score": round(citation_impact, 6),
            "venue_score": round(venue_score, 6) if venue_enabled else None,
            "venue_mapped_score": round(float(venue_rank["score"]), 6)
            if venue_rank is not None
            else None,
            "venue_used_in_final_score": venue_enabled,
            "effective_weights": {
                name: round(value, 6) for name, value in effective_weights.items()
            },
            "weighted_contributions": {
                name: round(value, 6) for name, value in contributions.items()
            },
            "final_score": round(paper.final_score, 6),
        }

    ranked = sorted(
        papers,
        key=lambda paper: (
            paper.final_score or 0.0,
            paper.reranker_score or 0.0,
            paper.citation_count or 0,
        ),
        reverse=True,
    )
    return ranked, {
        "formula": "0.80*R + 0.08*T + 0.08*C + 0.04*V",
        "base_weights": BASE_WEIGHTS,
        "effective_weights": {
            name: round(value, 6) for name, value in effective_weights.items()
        },
        "relevance_source": "reranker_score",
        "recency_normalization": "exp(-0.1 * max(0, current_year - publication_year))",
        "citation_normalization": "candidate_set_log1p_max",
        "citation_reference_max": max_citations,
        "venue_rankings_file": str(venue_source),
        "venue_min_coverage": venue_min_coverage,
        "venue_mapped": len(mapped_scores),
        "venue_total": rankable_venue_total,
        "candidate_total": len(papers),
        "venue_coverage_denominator": "non_preprint_candidates_with_venue",
        "venue_coverage": round(coverage, 6),
        "venue_enabled": venue_enabled,
        "venue_missing_policy": "median_imputation" if venue_enabled else "disabled_and_weights_renormalized",
        "venue_note": venue_note,
        "current_year": year,
    }


def load_venue_rankings(path: str | Path) -> tuple[list[dict[str, Any]], Path]:
    source = Path(path)
    if not source.is_file():
        return [], source
    payload = json.loads(source.read_text(encoding="utf-8"))
    entries = payload.get("venues") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError("venue rankings file must contain a venues array")
    normalized: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("score"), (int, float)):
            continue
        score = _bounded(entry["score"])
        names = [entry.get("canonical_name"), *(entry.get("aliases") or [])]
        aliases = [_normalize_venue(str(name)) for name in names if name]
        issns = {
            _normalize_issn(str(value))
            for value in [entry.get("issn_l"), *(entry.get("issns") or [])]
            if value
        }
        source_ids = {
            _normalize_source_id(str(value))
            for value in entry.get("source_ids") or []
            if value
        }
        if aliases or issns or source_ids:
            normalized.append(
                {
                    **entry,
                    "score": score,
                    "normalized_aliases": aliases,
                    "normalized_issns": issns,
                    "normalized_source_ids": source_ids,
                }
            )
    return normalized, source


def _match_venue(paper: Paper, entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    venue = paper.venue
    normalized = _normalize_venue(venue or "")
    if normalized in {"arxiv", "arxiv org", "arxiv cornell university"}:
        return None
    paper_source_id = _normalize_source_id(paper.venue_id or "")
    paper_issns = {
        _normalize_issn(value)
        for value in [paper.venue_issn_l, *paper.venue_issns]
        if value
    }
    if not normalized and not paper_source_id and not paper_issns:
        return None
    for entry in entries:
        if paper_source_id and paper_source_id in entry["normalized_source_ids"]:
            return _venue_match(entry, paper, "source_id")
    for entry in entries:
        if paper_issns.intersection(entry["normalized_issns"]):
            return _venue_match(entry, paper, "issn")
    best: tuple[int, dict[str, Any], str] | None = None
    for entry in entries:
        for alias in entry["normalized_aliases"]:
            exact_or_year_suffix = normalized == alias or (
                normalized.startswith(alias + " ")
                and normalized[len(alias) + 1 :].replace(" ", "").isdigit()
            )
            if exact_or_year_suffix and (best is None or len(alias) > best[0]):
                best = (len(alias), entry, alias)
    if best is None:
        return None
    return _venue_match(best[1], paper, "name")


def _venue_match(entry: dict[str, Any], paper: Paper, basis: str) -> dict[str, Any]:
    return {
        "canonical_name": entry.get("canonical_name"),
        "scheme": entry.get("scheme"),
        "tier": entry.get("tier"),
        "score": float(entry["score"]),
        "matched_name": paper.venue,
        "match_basis": basis,
        "report_year": entry.get("report_year"),
        "categories": entry.get("categories") or [],
    }


def _is_rankable_venue(paper: Paper) -> bool:
    normalized = _normalize_venue(paper.venue or "")
    if normalized in {
        "arxiv",
        "arxiv org",
        "arxiv cornell university",
    }:
        return False
    return bool(normalized or paper.venue_id or paper.venue_issn_l or paper.venue_issns)


def _recency_score(publication_year: int | None, current_year: int) -> float:
    if publication_year is None:
        return 0.0
    return math.exp(-0.1 * max(0, current_year - publication_year))


def _citation_score(citation_count: int | None, max_citations: int) -> float:
    if citation_count is None or citation_count <= 0 or max_citations <= 0:
        return 0.0
    return math.log1p(citation_count) / math.log1p(max_citations)


def _normalize_venue(value: str) -> str:
    return " ".join(
        "".join(character.lower() if character.isalnum() else " " for character in value).split()
    )


def _normalize_issn(value: str) -> str:
    return "".join(character for character in value.upper() if character.isalnum())


def _normalize_source_id(value: str) -> str:
    return value.strip().lower().rstrip("/")


def _bounded(value: object) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
