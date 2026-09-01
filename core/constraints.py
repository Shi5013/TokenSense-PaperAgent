from __future__ import annotations

from core.models import Paper, QueryPlan


def apply_hard_constraints(papers: list[Paper], plan: QueryPlan) -> tuple[list[Paper], list[dict[str, str]]]:
    """Apply only explicit, machine-checkable constraints from the query plan."""
    kept: list[Paper] = []
    rejected: list[dict[str, str]] = []
    for paper in papers:
        reason = _rejection_reason(paper, plan.hard_constraints)
        if reason:
            rejected.append({"paper_id": paper.canonical_id(), "title": paper.title, "reason": reason})
        else:
            kept.append(paper)
    return kept, rejected


def _rejection_reason(paper: Paper, constraints: dict[str, object]) -> str | None:
    min_year = _as_int(constraints.get("min_year"))
    max_year = _as_int(constraints.get("max_year"))
    years = _as_int_set(constraints.get("years"))
    if min_year is not None and (paper.year is None or paper.year < min_year):
        return f"year<{min_year}"
    if max_year is not None and (paper.year is None or paper.year > max_year):
        return f"year>{max_year}"
    if years and paper.year not in years:
        return "year_not_allowed"

    venues = _as_text_list(constraints.get("venues"))
    if venues and not any(venue in (paper.venue or "").lower() for venue in venues):
        return "venue_mismatch"

    authors = _as_text_list(constraints.get("authors"))
    author_text = " ".join(paper.authors).lower()
    if authors and not any(author in author_text for author in authors):
        return "author_mismatch"

    min_citations = _as_int(constraints.get("min_citations"))
    if min_citations is not None and (paper.citation_count or 0) < min_citations:
        return f"citations<{min_citations}"

    if constraints.get("open_access_only") is True and paper.is_open_access is not True:
        return "not_open_access"

    publication_type = (paper.publication_type or "").lower()
    excluded_types = _as_text_list(constraints.get("excluded_publication_types"))
    if excluded_types and any(value in publication_type for value in excluded_types):
        return "excluded_publication_type"

    text = f"{paper.title} {paper.abstract} {paper.venue or ''}".lower()
    excluded_terms = _as_text_list(constraints.get("excluded_terms"))
    if excluded_terms and any(term in text for term in excluded_terms):
        return "excluded_term"
    return None


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _as_int_set(value: object) -> set[int]:
    if not isinstance(value, list):
        return set()
    return {number for item in value if (number := _as_int(item)) is not None}


def _as_text_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip().lower() for item in value if str(item).strip()]
