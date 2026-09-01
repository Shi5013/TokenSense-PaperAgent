from __future__ import annotations

import threading
import time
import urllib.parse

from core.config import Config
from core.models import Paper
from providers.common import ProviderResult, fetch_json
from providers.query_utils import compile_keyword_query


FIELDS = ",".join(
    [
        "paperId",
        "externalIds",
        "url",
        "title",
        "abstract",
        "year",
        "venue",
        "citationCount",
        "authors",
        "publicationTypes",
        "publicationVenue",
        "referenceCount",
        "influentialCitationCount",
        "openAccessPdf",
    ]
)

_RATE_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0


def search_semantic_scholar(query: str, config: Config) -> ProviderResult:
    compiled = compile_keyword_query(query)
    raw_params = {
        "query": compiled.text,
        "limit": str(config.per_query_limit),
        "fields": FIELDS,
    }
    if compiled.min_year is not None or compiled.max_year is not None:
        if compiled.min_year == compiled.max_year:
            raw_params["year"] = str(compiled.min_year)
        else:
            raw_params["year"] = (
                f"{compiled.min_year or ''}-{compiled.max_year or ''}"
            )
    params = urllib.parse.urlencode(raw_params)
    url = f"https://api.semanticscholar.org/graph/v1/paper/search?{params}"
    headers = {}
    if config.semantic_scholar_api_key:
        headers["x-api-key"] = config.semantic_scholar_api_key
    _respect_rate_limit(config.semantic_scholar_min_interval_seconds)
    body, response = fetch_json(url, config, headers=headers)
    return ProviderResult(
        [_to_paper(item, query) for item in body.get("data", [])],
        api_calls=0 if response.cache_hit else 1,
        cache_hits=1 if response.cache_hit else 0,
        retries=response.retries,
        request_query=compiled.text,
        request_filters=compiled.filters(),
    )


def _to_paper(item: dict, source_query: str) -> Paper:
    external_ids = {str(k): str(v) for k, v in (item.get("externalIds") or {}).items() if v}
    publication_venue = item.get("publicationVenue") or {}
    if item.get("paperId"):
        external_ids["SemanticScholar"] = item["paperId"]
    return Paper(
        paper_id=str(item.get("paperId") or ""),
        title=item.get("title") or "",
        abstract=item.get("abstract") or "",
        authors=[a.get("name", "") for a in item.get("authors", []) if a.get("name")],
        year=item.get("year"),
        venue=item.get("venue") or publication_venue.get("name") or None,
        citation_count=item.get("citationCount"),
        url=item.get("url"),
        doi=external_ids.get("DOI"),
        source="semantic_scholar",
        source_query=source_query,
        external_ids=external_ids,
        publication_type=", ".join(item.get("publicationTypes") or []) or None,
        venue_id=(
            f"semantic_scholar:{publication_venue['id']}"
            if publication_venue.get("id")
            else None
        ),
        venue_type=publication_venue.get("type"),
        pmid=external_ids.get("PubMed"),
        arxiv_id=external_ids.get("ArXiv"),
        is_open_access=bool((item.get("openAccessPdf") or {}).get("url")),
        full_text_url=(item.get("openAccessPdf") or {}).get("url"),
        citation_counts={"semantic_scholar": item.get("citationCount") or 0},
    )


def _respect_rate_limit(min_interval_seconds: float) -> None:
    global _LAST_REQUEST_AT
    if min_interval_seconds <= 0:
        return
    with _RATE_LOCK:
        elapsed = time.monotonic() - _LAST_REQUEST_AT
        if elapsed < min_interval_seconds:
            time.sleep(min_interval_seconds - elapsed)
        _LAST_REQUEST_AT = time.monotonic()
