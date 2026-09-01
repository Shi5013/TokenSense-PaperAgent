from __future__ import annotations

import urllib.parse

from core.config import Config
from core.models import Paper
from providers.common import ProviderResult, fetch_json
from providers.query_utils import compile_keyword_query


_SELECT_FIELDS = "id,doi,title,display_name,publication_year,type,authorships,primary_location,best_oa_location,open_access,cited_by_count,abstract_inverted_index,ids,referenced_works"


def search_openalex(query: str, config: Config) -> ProviderResult:
    compiled = compile_keyword_query(query)
    raw_params = {
        "search": compiled.text,
        "per-page": str(config.per_query_limit),
        "select": _SELECT_FIELDS,
    }
    filters: list[str] = []
    if compiled.min_year is not None:
        filters.append(f"from_publication_date:{compiled.min_year}-01-01")
    if compiled.max_year is not None:
        filters.append(f"to_publication_date:{compiled.max_year}-12-31")
    if filters:
        raw_params["filter"] = ",".join(filters)
    if config.openalex_email:
        raw_params["mailto"] = config.openalex_email
    if config.openalex_api_key:
        raw_params["api_key"] = config.openalex_api_key
    params = urllib.parse.urlencode(raw_params)
    url = f"https://api.openalex.org/works?{params}"
    body, response = fetch_json(url, config)
    return ProviderResult(
        [_to_paper(item, query) for item in body.get("results", [])],
        api_calls=0 if response.cache_hit else 1,
        cache_hits=1 if response.cache_hit else 0,
        retries=response.retries,
        request_query=compiled.text,
        request_filters=compiled.filters(),
    )


def resolve_openalex_works(
    work_ids: list[str],
    config: Config,
    *,
    max_results: int,
    max_api_calls: int,
) -> ProviderResult:
    """Resolve a bounded set of OpenAlex reference IDs in batch."""
    normalized = list(
        dict.fromkeys(_id_suffix(value) for value in work_ids if _id_suffix(value))
    )[:max_results]
    papers: list[Paper] = []
    api_calls = cache_hits = retries = 0
    warnings: list[str] = []
    for start in range(0, len(normalized), 25):
        if api_calls + cache_hits >= max_api_calls:
            break
        chunk = normalized[start : start + 25]
        raw_params = {
            "filter": "openalex_id:" + "|".join(chunk),
            "per-page": str(len(chunk)),
            "select": _SELECT_FIELDS,
        }
        if config.openalex_email:
            raw_params["mailto"] = config.openalex_email
        if config.openalex_api_key:
            raw_params["api_key"] = config.openalex_api_key
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(raw_params)
        try:
            body, response = fetch_json(url, config)
        except Exception as exc:
            warnings.append(f"OpenAlex citation-neighbor resolution failed: {exc!r}")
            break
        papers.extend(
            _to_paper(item, "[bounded citation expansion]")
            for item in body.get("results", [])
        )
        api_calls += 0 if response.cache_hit else 1
        cache_hits += 1 if response.cache_hit else 0
        retries += response.retries
    return ProviderResult(
        papers,
        api_calls=api_calls,
        cache_hits=cache_hits,
        retries=retries,
        warnings=warnings,
        request_query="[OpenAlex reference IDs]",
        request_filters={"requested_ids": len(normalized)},
    )


def _to_paper(item: dict, source_query: str) -> Paper:
    location = item.get("primary_location") or {}
    best_oa = item.get("best_oa_location") or {}
    open_access = item.get("open_access") or {}
    source = location.get("source") or {}
    ids = item.get("ids") or {}
    return Paper(
        paper_id=str(item.get("id") or ""),
        title=item.get("title") or item.get("display_name") or "",
        abstract=_abstract_from_inverted_index(item.get("abstract_inverted_index")),
        authors=[
            (a.get("author") or {}).get("display_name", "")
            for a in item.get("authorships", [])
            if (a.get("author") or {}).get("display_name")
        ],
        year=item.get("publication_year"),
        venue=source.get("display_name"),
        citation_count=item.get("cited_by_count"),
        url=location.get("landing_page_url") or item.get("id"),
        doi=item.get("doi"),
        source="openalex",
        source_query=source_query,
        external_ids={"OpenAlex": str(item.get("id") or "")},
        publication_type=item.get("type"),
        venue_id=source.get("id"),
        venue_issn_l=source.get("issn_l"),
        venue_issns=[str(value) for value in source.get("issn", []) if value],
        venue_type=source.get("type"),
        pmid=_id_suffix(ids.get("pmid")),
        arxiv_id=_id_suffix(ids.get("arxiv")),
        is_open_access=open_access.get("is_oa"),
        full_text_url=best_oa.get("pdf_url") or best_oa.get("landing_page_url"),
        citation_counts={"openalex": item.get("cited_by_count") or 0},
        references=[str(value) for value in item.get("referenced_works", []) if value],
    )


def _abstract_from_inverted_index(index: dict | None) -> str:
    if not isinstance(index, dict):
        return ""
    positions: list[tuple[int, str]] = []
    for word, offsets in index.items():
        if isinstance(offsets, list):
            positions.extend((int(offset), word) for offset in offsets if isinstance(offset, int))
    return " ".join(word for _, word in sorted(positions))


def _id_suffix(value: object) -> str | None:
    if not value:
        return None
    return str(value).rstrip("/").rsplit("/", 1)[-1]
