from __future__ import annotations

import re
import urllib.parse

from core.config import Config
from core.models import Paper
from providers.common import ProviderResult, fetch_json


def search_serpapi(query: str, config: Config) -> ProviderResult:
    if not config.serpapi_api_key:
        return ProviderResult([], api_calls=0, warnings=["SERPAPI_API_KEY not set"])
    params = urllib.parse.urlencode(
        {
            "engine": "google_scholar",
            "q": query,
            "num": str(min(20, config.per_query_limit)),
            "hl": "en",
            "api_key": config.serpapi_api_key,
        }
    )
    body, response = fetch_json(f"https://serpapi.com/search?{params}", config)
    if body.get("error"):
        raise ValueError(f"SerpAPI error: {body['error']}")
    papers = [_to_paper(item, query) for item in body.get("organic_results", []) if isinstance(item, dict)]
    return ProviderResult(
        papers,
        api_calls=0 if response.cache_hit else 1,
        cache_hits=1 if response.cache_hit else 0,
        retries=response.retries,
    )


def _to_paper(item: dict, source_query: str) -> Paper:
    publication = item.get("publication_info") or {}
    summary = publication.get("summary") or ""
    year_match = re.search(r"\b((?:19|20)\d{2})\b", summary)
    authors = [
        str(author.get("name"))
        for author in publication.get("authors") or []
        if isinstance(author, dict) and author.get("name")
    ]
    cited_by = ((item.get("inline_links") or {}).get("cited_by") or {}).get("total")
    resources = item.get("resources") or []
    pdf_url = next(
        (
            resource.get("link")
            for resource in resources
            if isinstance(resource, dict) and resource.get("file_format") == "PDF"
        ),
        None,
    )
    link = item.get("link")
    return Paper(
        paper_id=str(item.get("result_id") or ""),
        title=item.get("title") or "",
        abstract=item.get("snippet") or "",
        authors=authors,
        year=int(year_match.group(1)) if year_match else None,
        venue=_venue_from_summary(summary),
        citation_count=_as_int(cited_by),
        url=link,
        doi=_doi_from_text(str(link or "")),
        source="serpapi_google_scholar",
        source_query=source_query,
        external_ids={"GoogleScholar": str(item.get("result_id") or "")},
        is_open_access=True if pdf_url else None,
        full_text_url=pdf_url,
        citation_counts={"google_scholar": _as_int(cited_by) or 0},
    )


def _venue_from_summary(summary: str) -> str | None:
    parts = [part.strip() for part in summary.split(" - ") if part.strip()]
    return parts[-1] if len(parts) >= 2 else None


def _doi_from_text(text: str) -> str | None:
    match = re.search(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", text, re.I)
    return match.group(0).rstrip(".,)") if match else None


def _as_int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
