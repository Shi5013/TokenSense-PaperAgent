from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class QueryPlan:
    original_query: str
    research_topic: str
    methods: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    time_range: str | None = None
    venues: list[str] = field(default_factory=list)
    must_have_terms: list[str] = field(default_factory=list)
    nice_to_have_terms: list[str] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    used_fallback: bool = False

    @classmethod
    def from_dict(cls, original_query: str, data: dict[str, Any]) -> "QueryPlan":
        plan = cls(
            original_query=original_query,
            research_topic=_as_str(data.get("research_topic")) or original_query,
            methods=_as_str_list(data.get("methods")),
            tasks=_as_str_list(data.get("tasks")),
            datasets=_as_str_list(data.get("datasets")),
            domains=_as_str_list(data.get("domains")),
            time_range=_as_optional_str(data.get("time_range")),
            venues=_as_str_list(data.get("venues")),
            must_have_terms=_as_str_list(data.get("must_have_terms")),
            nice_to_have_terms=_as_str_list(data.get("nice_to_have_terms")),
            search_queries=_as_str_list(data.get("search_queries")),
        )
        plan.search_queries = normalize_queries(plan)
        return plan

    @classmethod
    def fallback(cls, original_query: str) -> "QueryPlan":
        topic = " ".join(original_query.split())
        terms = _fallback_terms(topic)
        plan = cls(
            original_query=original_query,
            research_topic=topic,
            must_have_terms=terms,
            search_queries=[
                " ".join(terms[:8]),
                " ".join(terms[:5]),
            ],
            used_fallback=True,
        )
        plan.search_queries = normalize_queries(plan)
        return plan

    def all_constraint_terms(self) -> list[str]:
        terms: list[str] = []
        terms.extend(self.must_have_terms)
        terms.extend(self.methods)
        terms.extend(self.tasks)
        terms.extend(self.datasets)
        terms.extend(self.venues)
        return _dedupe_keep_order([t for t in terms if t])


@dataclass
class Paper:
    paper_id: str
    title: str
    abstract: str
    authors: list[str]
    year: int | None
    venue: str | None
    citation_count: int | None
    url: str | None
    doi: str | None
    source: str
    source_query: str
    external_ids: dict[str, str] = field(default_factory=dict)
    score: float = 0.0
    score_breakdown: dict[str, float] = field(default_factory=dict)
    relevance_label: str = "low_confidence"

    def key(self) -> str:
        if self.doi:
            return f"doi:{self.doi.lower()}"
        if self.external_ids.get("SemanticScholar"):
            return f"s2:{self.external_ids['SemanticScholar']}"
        if self.paper_id:
            return f"id:{self.paper_id}"
        return f"title:{normalize_title(self.title)}"

    def merge(self, other: "Paper") -> "Paper":
        if not self.abstract and other.abstract:
            self.abstract = other.abstract
        if not self.authors and other.authors:
            self.authors = other.authors
        if self.year is None and other.year is not None:
            self.year = other.year
        if not self.venue and other.venue:
            self.venue = other.venue
        if self.citation_count is None or (
            other.citation_count is not None and other.citation_count > self.citation_count
        ):
            self.citation_count = other.citation_count
        if not self.url and other.url:
            self.url = other.url
        if not self.doi and other.doi:
            self.doi = other.doi
        self.external_ids.update(other.external_ids)
        if other.source not in self.source.split("+"):
            self.source = f"{self.source}+{other.source}"
        if other.source_query not in self.source_query.split(" | "):
            self.source_query = f"{self.source_query} | {other.source_query}"
        return self


def normalize_queries(plan: QueryPlan) -> list[str]:
    candidates = list(plan.search_queries)
    candidates.append(plan.research_topic)
    if plan.methods:
        candidates.append(" ".join([plan.research_topic, *plan.methods]))
    if plan.tasks:
        candidates.append(" ".join([plan.research_topic, *plan.tasks]))
    if plan.datasets:
        candidates.append(" ".join([plan.research_topic, *plan.datasets]))
    if plan.must_have_terms:
        candidates.append(" ".join([plan.research_topic, *plan.must_have_terms[:4]]))
    cleaned = [" ".join(q.split()) for q in candidates if q and len(q.split()) >= 2]
    return _dedupe_keep_order(cleaned)[:6] or [plan.original_query]


def normalize_title(title: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in title).split())


def _fallback_terms(text: str) -> list[str]:
    stop = {
        "find",
        "paper",
        "papers",
        "about",
        "using",
        "with",
        "and",
        "or",
        "the",
        "a",
        "an",
        "of",
        "for",
        "on",
        "in",
        "to",
    }
    return [w.strip(".,:;()[]{}").lower() for w in text.split() if len(w) > 2 and w.lower() not in stop][:10]


def _as_str(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _as_optional_str(value: Any) -> str | None:
    text = _as_str(value)
    return text or None


def _as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if str(v).strip()]


def _dedupe_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = value.lower()
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result
