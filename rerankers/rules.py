from __future__ import annotations

import math
from datetime import datetime

from core.config import Config
from core.models import Paper, QueryPlan
from rerankers.qwen import rerank_with_qwen


def rank_papers(papers: list[Paper], plan: QueryPlan) -> list[Paper]:
    max_citations = max((p.citation_count or 0 for p in papers), default=0)
    for paper in papers:
        paper.score_breakdown = {
            "topic_match": _topic_match(paper, plan),
            "constraint_match": _constraint_match(paper, plan),
            "method_match": _method_match(paper, plan),
            "citation_score": _citation_score(paper, max_citations),
            "recency_score": _recency_score(paper),
            "source_agreement": _source_agreement(paper),
            "abstract_quality": _abstract_quality(paper),
        }
        paper.score = (
            0.30 * paper.score_breakdown["topic_match"]
            + 0.30 * paper.score_breakdown["constraint_match"]
            + 0.15 * paper.score_breakdown["method_match"]
            + 0.10 * paper.score_breakdown["citation_score"]
            + 0.10 * paper.score_breakdown["recency_score"]
            + 0.03 * paper.score_breakdown["source_agreement"]
            + 0.02 * paper.score_breakdown["abstract_quality"]
        )
        semantic_weight = 0.30 + 0.30 + 0.15
        paper.reranker_score = (
            0.30 * paper.score_breakdown["topic_match"]
            + 0.30 * paper.score_breakdown["constraint_match"]
            + 0.15 * paper.score_breakdown["method_match"]
        ) / semantic_weight
        paper.relevance_label = _label(paper.score)
    return sorted(papers, key=lambda p: p.score, reverse=True)


def rerank_papers(papers: list[Paper], plan: QueryPlan, config: Config) -> tuple[list[Paper], dict[str, object]]:
    """Choose the configured ranker, retaining rules as a reliable fallback."""
    if config.reranker == "qwen":
        ranked, metadata = rerank_with_qwen(papers, plan, config)
        if ranked is not None:
            return ranked, metadata
        fallback = rank_papers(papers, plan)
        metadata["fallback_backend"] = "rules"
        return fallback, metadata
    if config.reranker != "rules":
        return rank_papers(papers, plan), {
            "backend": "rules", "status": "fallback", "reason": f"unknown BASELINE_RERANKER={config.reranker!r}"
        }
    return rank_papers(papers, plan), {"backend": "rules", "status": "success", "input_candidates": len(papers)}


def _topic_match(paper: Paper, plan: QueryPlan) -> float:
    terms = _query_terms([plan.research_topic, *plan.nice_to_have_terms])
    if not terms:
        return 0.0
    title = paper.title.lower()
    text = f"{paper.title} {paper.abstract}".lower()
    hits = 0.0
    for term in terms:
        if term in title:
            hits += 1.5
        elif term in text:
            hits += 1.0
    return min(1.0, hits / max(3.0, len(terms)))


def _constraint_match(paper: Paper, plan: QueryPlan) -> float:
    phrases = _phrases(plan.all_constraint_terms())
    if not phrases:
        return 0.5
    text = f"{paper.title} {paper.abstract} {paper.venue or ''}".lower()
    hits = sum(1 for phrase in phrases if phrase in text)
    phrase_score = hits / max(1, len(phrases))
    token_terms = _query_terms(plan.all_constraint_terms())
    token_hits = sum(1 for term in token_terms if term in text)
    token_score = min(1.0, token_hits / max(1, min(len(token_terms), 8)))
    return 0.7 * phrase_score + 0.3 * token_score


def _method_match(paper: Paper, plan: QueryPlan) -> float:
    method_phrases = _phrases([*plan.methods, *plan.datasets])
    if not method_phrases:
        method_phrases = _phrases([term for term in plan.must_have_terms if len(term) <= 24])
    if not method_phrases:
        return 0.5
    text = f"{paper.title} {paper.abstract}".lower()
    hits = sum(1 for phrase in method_phrases if phrase in text)
    score = hits / max(1, len(method_phrases))
    if hits == 0 and method_phrases:
        return 0.0
    return score


def _citation_score(paper: Paper, max_citations: int) -> float:
    if not paper.citation_count or max_citations <= 0:
        return 0.0
    return math.log1p(paper.citation_count) / math.log1p(max_citations)


def _recency_score(paper: Paper) -> float:
    if not paper.year:
        return 0.0
    current_year = datetime.now().year
    age = max(0, current_year - paper.year)
    return max(0.0, 1.0 - age / 12.0)


def _source_agreement(paper: Paper) -> float:
    return 1.0 if "+" in paper.source else 0.5


def _abstract_quality(paper: Paper) -> float:
    if len(paper.abstract.split()) >= 40:
        return 1.0
    if paper.abstract:
        return 0.5
    return 0.0


def _label(score: float) -> str:
    if score >= 0.68:
        return "highly_relevant_candidate"
    if score >= 0.42:
        return "partially_relevant_candidate"
    return "low_confidence"


def _query_terms(values: list[str]) -> list[str]:
    stop = {
        "a",
        "an",
        "and",
        "are",
        "by",
        "for",
        "from",
        "in",
        "of",
        "on",
        "or",
        "paper",
        "papers",
        "research",
        "studies",
        "the",
        "to",
        "using",
        "with",
    }
    terms: list[str] = []
    for value in values:
        value = value.lower()
        if len(value.split()) > 1:
            terms.append(value)
        terms.extend(token.strip(".,:;()[]{}") for token in value.split())
    cleaned = [term for term in terms if len(term) > 2 and term not in stop]
    seen: set[str] = set()
    result: list[str] = []
    for term in cleaned:
        if term not in seen:
            seen.add(term)
            result.append(term)
    return result[:20]


def _phrases(values: list[str]) -> list[str]:
    phrases: list[str] = []
    for value in values:
        cleaned = " ".join(value.lower().split())
        if cleaned and len(cleaned) > 2:
            phrases.append(cleaned)
    seen: set[str] = set()
    result: list[str] = []
    for phrase in phrases:
        if phrase not in seen:
            seen.add(phrase)
            result.append(phrase)
    return result[:12]
