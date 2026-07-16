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


def route_query(query: str) -> RouteDecision:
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

    ambiguous = _is_ambiguous(tokens)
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
    if exploratory_hits or (score >= 0.55 and conjunction_count >= 2):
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
