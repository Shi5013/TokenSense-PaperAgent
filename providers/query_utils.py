from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class CompiledQuery:
    text: str
    min_year: int | None = None
    max_year: int | None = None

    def filters(self) -> dict[str, int]:
        values: dict[str, int] = {}
        if self.min_year is not None:
            values["min_year"] = self.min_year
        if self.max_year is not None:
            values["max_year"] = self.max_year
        return values


def compile_keyword_query(query: str, *, max_terms: int = 18) -> CompiledQuery:
    """Turn a natural-language request into a provider-safe keyword query.

    Search-provider filters are kept out of the lexical query. In particular,
    Semantic Scholar relevance search treats hyphenated terms poorly, so all
    hyphens are normalized to spaces here.
    """
    normalized = " ".join(query.replace("-", " ").split())
    min_year, max_year = _year_bounds(normalized)
    text = re.sub(r"\b(?:19|20)\d{2}\b", " ", normalized)
    text = re.sub(
        r"^\s*(?:find|show|search(?:\s+for)?|retrieve|list)\s+"
        r"(?:me\s+)?(?:academic\s+|relevant\s+)?(?:papers?|articles?|works?)\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:published\s+)?(?:since|after|before|until|between|from)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:about|focusing\s+on|focus(?:ed)?\s+on|related\s+to)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text, flags=re.UNICODE)
    tokens = [token for token in text.split() if token.lower() not in _SEARCH_STOPWORDS]
    deduped: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        key = token.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(token)
    compiled = " ".join(deduped[:max_terms]).strip()
    return CompiledQuery(compiled or normalized, min_year=min_year, max_year=max_year)


def _year_bounds(query: str) -> tuple[int | None, int | None]:
    years = [int(value) for value in re.findall(r"\b(?:19|20)\d{2}\b", query)]
    if not years:
        return None, None
    lowered = query.lower()
    if len(years) >= 2 and re.search(r"\b(?:between|from)\b|到|至|之间", lowered):
        return min(years), max(years)
    if re.search(r"\b(?:since|after|from)\b|以后|以来|之后", lowered):
        return min(years), None
    if re.search(r"\b(?:before|until)\b|以前|之前|截至", lowered):
        return None, max(years)
    return None, None


_SEARCH_STOPWORDS = {
    "a",
    "an",
    "and",
    "for",
    "in",
    "of",
    "on",
    "or",
    "paper",
    "papers",
    "published",
    "publication",
    "the",
    "to",
    "with",
}
