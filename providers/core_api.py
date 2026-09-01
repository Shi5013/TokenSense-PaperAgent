from __future__ import annotations

import urllib.parse

from core.config import Config
from core.models import Paper
from providers.common import ProviderResult, fetch_json


def search_core(query: str, config: Config) -> ProviderResult:
    if not config.core_api_key:
        return ProviderResult([], api_calls=0, warnings=["CORE_API_KEY not set"])
    params = urllib.parse.urlencode({"q": query, "limit": str(config.per_query_limit)})
    url = f"{config.core_base_url}/search/works?{params}"
    body, response = fetch_json(
        url,
        config,
        headers={"Authorization": f"Bearer {config.core_api_key}"},
    )
    papers = [_to_paper(item, query) for item in body.get("results", []) if isinstance(item, dict)]
    return ProviderResult(
        papers,
        api_calls=0 if response.cache_hit else 1,
        cache_hits=1 if response.cache_hit else 0,
        retries=response.retries,
    )


def _to_paper(item: dict, source_query: str) -> Paper:
    authors: list[str] = []
    for author in item.get("authors") or []:
        if isinstance(author, dict) and author.get("name"):
            authors.append(str(author["name"]))
        elif isinstance(author, str):
            authors.append(author)
    journals = item.get("journals") or []
    venue = journals[0].get("title") if journals and isinstance(journals[0], dict) else None
    links = item.get("links") or []
    landing_url = links[0].get("url") if links and isinstance(links[0], dict) else None
    full_text_urls = item.get("sourceFulltextUrls") or []
    return Paper(
        paper_id=str(item.get("id") or item.get("oai") or ""),
        title=item.get("title") or "",
        abstract=item.get("abstract") or "",
        authors=authors,
        year=_as_year(item.get("yearPublished") or item.get("publishedDate")),
        venue=venue or item.get("publisher") or None,
        citation_count=_as_int(item.get("citationCount")),
        url=landing_url or item.get("downloadUrl") or (full_text_urls[0] if full_text_urls else None),
        doi=str(item["doi"]) if item.get("doi") else None,
        source="core",
        source_query=source_query,
        external_ids={"CORE": str(item.get("id") or "")},
        publication_type=item.get("documentType"),
        is_open_access=True,
        full_text_url=item.get("downloadUrl") or (full_text_urls[0] if full_text_urls else None),
        citation_counts={"core": _as_int(item.get("citationCount")) or 0},
    )


def _as_year(value: object) -> int | None:
    if isinstance(value, int):
        return value
    text = str(value or "")
    return int(text[:4]) if len(text) >= 4 and text[:4].isdigit() else None


def _as_int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
