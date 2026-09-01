from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class QueryPlan:
    original_query: str
    research_topic: str
    normalized_query: str = ""
    intent: str = "academic_search"
    route: str = "constrained"
    confidence: float = 0.0
    hard_constraints: dict[str, Any] = field(default_factory=dict)
    semantic_criteria: list[str] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)
    expansion_plan: dict[str, Any] = field(default_factory=dict)
    rule_signals: dict[str, Any] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)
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
    def from_dict(
        cls,
        original_query: str,
        data: dict[str, Any],
        rule_signals: dict[str, Any] | None = None,
    ) -> "QueryPlan":
        signals = rule_signals or {}
        model_constraints = _as_dict(data.get("hard_constraints"))
        hard_constraints, conflicts = _merge_constraints(signals, model_constraints)
        plan = cls(
            original_query=original_query,
            research_topic=_as_str(data.get("research_topic")) or original_query,
            normalized_query=_as_str(data.get("normalized_query")) or " ".join(original_query.split()),
            intent=_as_str(data.get("intent")) or "academic_search",
            route=_choice(data.get("route"), {"direct", "clarify", "constrained", "exploratory"}, "constrained"),
            confidence=_clamp_float(data.get("confidence")),
            hard_constraints=hard_constraints,
            semantic_criteria=_as_str_list(data.get("semantic_criteria")),
            ambiguities=_as_str_list(data.get("ambiguities")),
            expansion_plan=_as_dict(data.get("expansion_plan")),
            rule_signals=signals,
            conflicts=conflicts,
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
    def fallback(
        cls,
        original_query: str,
        rule_signals: dict[str, Any] | None = None,
        route: str = "constrained",
    ) -> "QueryPlan":
        topic = " ".join(original_query.split())
        terms = _fallback_terms(topic)
        signals = rule_signals or {}
        plan = cls(
            original_query=original_query,
            research_topic=topic,
            normalized_query=topic,
            route=route,
            confidence=0.5,
            hard_constraints={
                key: value
                for key, value in signals.items()
                if key not in {"biomedical", "ambiguities"}
            },
            semantic_criteria=[topic],
            ambiguities=_as_str_list(signals.get("ambiguities")),
            expansion_plan={"enabled": route == "exploratory", "max_depth": 1},
            rule_signals=signals,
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
    publication_type: str | None = None
    venue_id: str | None = None
    venue_issn_l: str | None = None
    venue_issns: list[str] = field(default_factory=list)
    venue_type: str | None = None
    pmid: str | None = None
    arxiv_id: str | None = None
    is_open_access: bool | None = None
    full_text_url: str | None = None
    citation_counts: dict[str, int] = field(default_factory=dict)
    matched_queries: list[str] = field(default_factory=list)
    source_records: list[dict[str, Any]] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    reranker_score: float | None = None
    final_score: float | None = None
    venue_rank: dict[str, Any] | None = None
    score: float = 0.0
    score_breakdown: dict[str, Any] = field(default_factory=dict)
    relevance_label: str = "low_confidence"

    def __post_init__(self) -> None:
        self.doi = normalize_doi(self.doi)
        if not self.pmid:
            self.pmid = self.external_ids.get("PubMed") or self.external_ids.get("PMID")
        if not self.arxiv_id:
            self.arxiv_id = self.external_ids.get("ArXiv") or self.external_ids.get("arXiv")
        if self.citation_count is not None and self.source not in self.citation_counts:
            self.citation_counts[self.source] = self.citation_count
        if self.source_query and self.source_query not in self.matched_queries:
            self.matched_queries.append(self.source_query)
        if not self.source_records:
            self.source_records.append(
                {
                    "source": self.source,
                    "source_id": self.paper_id,
                    "source_query": self.source_query,
                    "citation_count": self.citation_count,
                    "venue_id": self.venue_id,
                    "venue_issn_l": self.venue_issn_l,
                }
            )

    def identity_keys(self) -> list[str]:
        keys: list[str] = []
        if self.doi:
            keys.append(f"doi:{self.doi}")
        if self.pmid:
            keys.append(f"pmid:{self.pmid.lower()}")
        if self.arxiv_id:
            keys.append(f"arxiv:{self.arxiv_id.lower()}")
        title = normalize_title(self.title)
        first_author = normalize_title(self.authors[0]) if self.authors else ""
        if title:
            keys.append(f"title:{title}|year:{self.year or ''}|author:{first_author}")
            if not first_author:
                keys.append(f"title:{title}|year:{self.year or ''}")
        if not keys and self.paper_id:
            keys.append(f"{self.source}:{self.paper_id}")
        return keys

    def key(self) -> str:
        return self.identity_keys()[0]

    def canonical_id(self) -> str:
        return self.key()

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
        if not self.pmid and other.pmid:
            self.pmid = other.pmid
        if not self.arxiv_id and other.arxiv_id:
            self.arxiv_id = other.arxiv_id
        if self.is_open_access is not True and other.is_open_access is not None:
            self.is_open_access = other.is_open_access
        if not self.full_text_url and other.full_text_url:
            self.full_text_url = other.full_text_url
        if not self.publication_type and other.publication_type:
            self.publication_type = other.publication_type
        if not self.venue_id and other.venue_id:
            self.venue_id = other.venue_id
        if not self.venue_issn_l and other.venue_issn_l:
            self.venue_issn_l = other.venue_issn_l
        self.venue_issns = _dedupe_keep_order([*self.venue_issns, *other.venue_issns])
        if not self.venue_type and other.venue_type:
            self.venue_type = other.venue_type
        self.external_ids.update(other.external_ids)
        self.citation_counts.update(other.citation_counts)
        self.matched_queries = _dedupe_keep_order([*self.matched_queries, *other.matched_queries])
        self.source_records.extend(other.source_records)
        self.references = _dedupe_keep_order([*self.references, *other.references])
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


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    normalized = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
    return normalized or None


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


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _choice(value: Any, allowed: set[str], default: str) -> str:
    normalized = str(value).strip().lower()
    return normalized if normalized in allowed else default


def _clamp_float(value: Any) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _merge_constraints(
    rule_signals: dict[str, Any], model_constraints: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Keep deterministic signals when a model disagrees and expose the conflict."""
    merged = dict(model_constraints)
    conflicts: list[str] = []
    for key, value in rule_signals.items():
        if key in {"biomedical", "ambiguities"} or value in (None, [], {}, ""):
            continue
        if key in merged and merged[key] not in (None, [], {}, "") and merged[key] != value:
            conflicts.append(f"hard_constraints.{key}")
        merged[key] = value
    return merged, conflicts


def _dedupe_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = value.lower()
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result
