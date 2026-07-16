from __future__ import annotations

import json
import urllib.parse
import urllib.request

from core.config import Config
from core.models import Paper


def search_openalex(query: str, config: Config) -> list[Paper]:
    raw_params = {
        "search": query,
        "per-page": str(config.per_query_limit),
        "select": "id,doi,title,display_name,publication_year,authorships,primary_location,cited_by_count,abstract_inverted_index",
    }
    if config.openalex_email:
        raw_params["mailto"] = config.openalex_email
    if config.openalex_api_key:
        raw_params["api_key"] = config.openalex_api_key
    params = urllib.parse.urlencode(raw_params)
    url = f"https://api.openalex.org/works?{params}"
    request = urllib.request.Request(url, headers={"User-Agent": "paper-agent-baseline/0.1"})
    with urllib.request.urlopen(request, timeout=config.request_timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return [_to_paper(item, query) for item in body.get("results", [])]


def _to_paper(item: dict, source_query: str) -> Paper:
    location = item.get("primary_location") or {}
    source = location.get("source") or {}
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
    )


def _abstract_from_inverted_index(index: dict | None) -> str:
    if not isinstance(index, dict):
        return ""
    positions: list[tuple[int, str]] = []
    for word, offsets in index.items():
        if isinstance(offsets, list):
            positions.extend((int(offset), word) for offset in offsets if isinstance(offset, int))
    return " ".join(word for _, word in sorted(positions))
