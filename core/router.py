from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class QueryRoute(str, Enum):
    DIRECT = "direct"
    CONSTRAINED = "constrained"
    EXPLORATORY = "exploratory"
    CLARIFY = "clarify"


@dataclass(frozen=True)
class RouteDecision:
    route: QueryRoute
    complexity_score: float
    reasons: tuple[str, ...]
    clarification_needed: bool = False


_EXPLORATORY_PATTERNS = (
    r"\bsurvey\b",
    r"\breview\b",
    r"\bstate[ -]of[ -]the[ -]art\b",
    r"\bliterature review\b",
    r"\bsystematic review\b",
    r"\bcompare\b",
    r"\bcomparison\b",
    r"\btrade[ -]?off\b",
    r"\bfuture directions?\b",
    r"\bresearch gaps?\b",
    r"\bchallenges?\b",
    r"综述|调研|对比|比较|现状|趋势|挑战|研究空白",
)

_CONSTRAINT_PATTERNS = (
    r"\b(?:19|20)\d{2}\b",
    r"\b(?:since|after|before|between|from)\b",
    r"\b(?:in|at|from|by)\s+(?:iclr|icml|neurips|acl|emnlp|aaai|cvpr|eccv|nature|science)\b",
    r"\b(?:exclude|excluding|without|not)\b",
    r"\b(?:author|authors|venue|conference|journal|dataset|benchmark|citation|cited)\b",
    r"\b(?:must|require|only)\b",
    r"(?:19|20)\d{2}年|以来|之后|之前|排除|作者|会议|期刊|数据集|基准|引用",
)

_AMBIGUOUS_TERMS = {
    "agents",
    "agent",
    "memory",
    "alignment",
    "safety",
    "reasoning",
    "ai",
    "llm",
    "模型",
    "智能体",
    "记忆",
    "对齐",
    "安全",
    "推理",
}

_KNOWN_VENUES = (
    "ACL", "EMNLP", "NAACL", "ICLR", "ICML", "NeurIPS", "AAAI", "IJCAI",
    "CVPR", "ECCV", "ICCV", "KDD", "SIGIR", "WWW", "Nature", "Science",
)

_BIOMEDICAL_PATTERNS = (
    r"\bpubmed\b|\bmedline\b|\bpmc\b",
    r"\bclinical\b|\bbiomedical\b|\bmedicine\b|\bmedical\b|\bdrug\b|\bpatient\b",
    r"生物医学|临床|医药|医学|药物|患者|疾病",
)


def extract_rule_signals(query: str) -> dict[str, object]:
    """Extract only high-confidence metadata constraints; never infer semantics."""
    normalized = " ".join(query.strip().split())
    lowered = normalized.lower()
    signals: dict[str, object] = {}

    years = [int(value) for value in re.findall(r"\b(?:19|20)\d{2}\b|(?:19|20)\d{2}(?=年)", lowered)]
    if years:
        if len(years) >= 2 and re.search(r"\bbetween\b|\bfrom\b|到|至|之间", lowered):
            signals["min_year"], signals["max_year"] = min(years), max(years)
        elif re.search(r"\b(?:after|since|from)\b|以后|以来|之后", lowered):
            signals["min_year"] = min(years)
        elif re.search(r"\b(?:before|until)\b|以前|之前|截至", lowered):
            signals["max_year"] = max(years)
        else:
            signals["years"] = sorted(set(years))

    venues = [venue for venue in _KNOWN_VENUES if re.search(rf"(?<!\w){re.escape(venue)}(?!\w)", normalized, re.I)]
    if venues:
        signals["venues"] = venues

    author_match = re.search(
        r"\b(?:papers?|works?|articles?)\s+by\s+([A-Z][\w.'-]+(?:\s+[A-Z][\w.'-]+){0,3})"
        r"|作者(?:是|为|：|:)?\s*([\u4e00-\u9fff]{2,8})",
        normalized,
    )
    if author_match:
        signals["authors"] = [next(value for value in author_match.groups() if value).strip()]

    citations = re.search(
        r"(?:at least|>=?|不少于|至少)\s*(\d+)\s*(?:citations?|引用)?|(?:citations?|引用)\s*(?:>=?|不少于|至少)\s*(\d+)",
        lowered,
    )
    if citations:
        signals["min_citations"] = int(next(value for value in citations.groups() if value))

    excluded: list[str] = []
    if re.search(r"\b(?:exclude|excluding|without)\s+(?:survey|review)s?\b|排除(?:综述|评论)|不要综述", lowered):
        excluded.extend(["survey", "review", "综述"])
        signals["excluded_publication_types"] = ["review"]
    exclusion_match = re.search(
        r"\b(?:exclude|excluding|without)\s+([^,;.]+?)(?:\s+papers?\b|$)|排除([^，。；]+)",
        lowered,
    )
    if exclusion_match:
        phrase = next((group for group in exclusion_match.groups() if group), "").strip()
        if phrase and len(phrase.split()) <= 8:
            excluded.append(phrase)
    if excluded:
        signals["excluded_terms"] = _dedupe(excluded)

    if re.search(r"\bopen[ -]access\b|开放获取", lowered):
        signals["open_access_only"] = True
    if any(re.search(pattern, lowered, re.I) for pattern in _BIOMEDICAL_PATTERNS):
        signals["biomedical"] = True

    tokens = re.findall(r"[\w-]+", lowered, flags=re.UNICODE)
    if _is_ambiguous(tokens):
        signals["ambiguities"] = [normalized]
    return signals


def route_query(query: str, rule_signals: dict[str, object] | None = None) -> RouteDecision:
    """Route a scholarly query with deterministic, inspectable lexical signals.

    The router is intentionally conservative: an ambiguous query is still searched
    through the constrained path by the caller, while metadata records that a UI may
    ask the user a clarification question.
    """

    normalized = " ".join(query.strip().split())
    lowered = normalized.lower()
    tokens = re.findall(r"[\w-]+", lowered, flags=re.UNICODE)
    reasons: list[str] = []
    score = 0.0

    token_count = len(tokens)
    if token_count >= 14:
        score += 0.25
        reasons.append("long_query")
    elif token_count >= 9:
        score += 0.15
        reasons.append("medium_length_query")

    constraint_hits = _matched_patterns(lowered, _CONSTRAINT_PATTERNS)
    signals = rule_signals if rule_signals is not None else extract_rule_signals(query)
    if constraint_hits:
        score += min(0.45, 0.18 * len(constraint_hits))
        reasons.append(f"hard_constraints:{len(constraint_hits)}")

    conjunction_count = len(re.findall(r"\b(?:and|or|while|but)\b|[,;；、]|以及|并且|同时|排除", lowered))
    if conjunction_count >= 2:
        score += 0.2
        reasons.append(f"multiple_clauses:{conjunction_count}")

    exploratory_hits = _matched_patterns(lowered, _EXPLORATORY_PATTERNS)
    if exploratory_hits:
        score += 0.35
        reasons.append("exploratory_intent")

    ambiguous = bool(signals.get("ambiguities")) or _is_ambiguous(tokens)
    if ambiguous:
        score += 0.2
        reasons.append("ambiguous_short_topic")

    score = min(1.0, round(score, 3))
    if ambiguous and not constraint_hits and not exploratory_hits:
        return RouteDecision(QueryRoute.CLARIFY, score, tuple(reasons), clarification_needed=True)
    # A large number of explicit filters makes a query constrained, not
    # exploratory. Escalate on complexity score alone only when it also has
    # multiple independent clauses; otherwise preserve precision-oriented
    # metadata filtering.
    if exploratory_hits:
        return RouteDecision(QueryRoute.EXPLORATORY, score, tuple(reasons))
    if constraint_hits or score >= 0.2:
        return RouteDecision(QueryRoute.CONSTRAINED, score, tuple(reasons))
    return RouteDecision(QueryRoute.DIRECT, score, tuple(reasons or ["single_topic_query"]))


def _matched_patterns(query: str, patterns: tuple[str, ...]) -> list[str]:
    return [pattern for pattern in patterns if re.search(pattern, query, flags=re.IGNORECASE)]


def _is_ambiguous(tokens: list[str]) -> bool:
    if not tokens or len(tokens) > 3:
        return False
    return any(token in _AMBIGUOUS_TERMS for token in tokens)


def _dedupe(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))
