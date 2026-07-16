from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request

from core.config import Config
from core.models import Paper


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
    ]
)


def search_semantic_scholar(query: str, config: Config) -> list[Paper]:
    params = urllib.parse.urlencode({"query": query, "limit": str(config.per_query_limit), "fields": FIELDS})
    url = f"https://api.semanticscholar.org/graph/v1/paper/search?{params}"
    headers = {"User-Agent": "paper-agent-baseline/0.1"}
    if config.semantic_scholar_api_key:
        headers["x-api-key"] = config.semantic_scholar_api_key
    request = urllib.request.Request(url, headers=headers)
    body = _open_with_rate_limit(request, config)
    return [_to_paper(item, query) for item in body.get("data", [])]


def _open_with_rate_limit(request: urllib.request.Request, config: Config) -> dict:
    last_error: urllib.error.HTTPError | None = None
    for attempt in range(config.semantic_scholar_max_retries + 1):
        if config.semantic_scholar_delay_seconds > 0:
            time.sleep(config.semantic_scholar_delay_seconds)
        try:
            with urllib.request.urlopen(request, timeout=config.request_timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code != 429 or attempt >= config.semantic_scholar_max_retries:
                raise
            retry_after = exc.headers.get("Retry-After")
            if retry_after and retry_after.isdigit():
                sleep_seconds = float(retry_after)
            else:
                sleep_seconds = config.semantic_scholar_delay_seconds * (2 ** (attempt + 1))
            time.sleep(max(1.0, sleep_seconds))
    assert last_error is not None
    raise last_error


def _to_paper(item: dict, source_query: str) -> Paper:
    external_ids = {str(k): str(v) for k, v in (item.get("externalIds") or {}).items() if v}
    if item.get("paperId"):
        external_ids["SemanticScholar"] = item["paperId"]
    return Paper(
        paper_id=str(item.get("paperId") or ""),
        title=item.get("title") or "",
        abstract=item.get("abstract") or "",
        authors=[a.get("name", "") for a in item.get("authors", []) if a.get("name")],
        year=item.get("year"),
        venue=item.get("venue") or None,
        citation_count=item.get("citationCount"),
        url=item.get("url"),
        doi=external_ids.get("DOI"),
        source="semantic_scholar",
        source_query=source_query,
        external_ids=external_ids,
    )
