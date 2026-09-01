from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from core.config import load_config
from core.constraints import apply_hard_constraints
from core.final_scoring import apply_final_scoring
from core.models import Paper, QueryPlan
from core.normalize import dedupe_papers
from core.pipeline import _resolve_route, _token_usage_from_metadata, run_search
from core.router import QueryRoute, RouteDecision, extract_rule_signals, route_query
from observability.telemetry import TelemetryStore, TraceContext
from providers.common import ProviderResult
from providers.pubmed import _parse_pubmed_xml
from providers.query_utils import compile_keyword_query


def _paper(
    index: int,
    *,
    year: int = 2024,
    doi: str | None = None,
    source: str = "test",
    publication_type: str | None = None,
) -> Paper:
    return Paper(
        paper_id=f"p{index}",
        title=f"Graph memory paper {index}",
        abstract="Graph memory retrieval and updating for language model agents.",
        authors=["Ada Example"],
        year=year,
        venue="ACL",
        citation_count=index,
        url=f"https://example.test/{index}",
        doi=doi,
        source=source,
        source_query="graph memory",
        publication_type=publication_type,
    )


class FeatureTests(unittest.TestCase):
    def test_weighted_final_score_and_venue_coverage_policy(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rankings = Path(directory) / "venues.json"
            rankings.write_text(
                json.dumps(
                    {
                        "venues": [
                            {
                                "canonical_name": "ACL",
                                "scheme": "CCF",
                                "tier": "A",
                                "score": 1.0,
                                "aliases": ["ACL"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            papers = [_paper(10, year=2026), _paper(100, year=2024)]
            papers[0].reranker_score = 0.8
            papers[1].reranker_score = 0.7
            papers[1].venue = "Unknown Venue"
            ranked, metadata = apply_final_scoring(
                papers,
                venue_rankings_file=rankings,
                venue_min_coverage=0.7,
                current_year=2026,
            )
            disabled_venue_used = ranked[0].score_breakdown[
                "venue_used_in_final_score"
            ]
            _, enabled_metadata = apply_final_scoring(
                papers,
                venue_rankings_file=rankings,
                venue_min_coverage=0.5,
                current_year=2026,
            )
        self.assertFalse(metadata["venue_enabled"])
        self.assertAlmostEqual(0.833333, metadata["effective_weights"]["relevance"], places=6)
        self.assertIsNotNone(ranked[0].final_score)
        self.assertIn("citation_impact_score", ranked[0].score_breakdown)
        self.assertFalse(disabled_venue_used)
        self.assertTrue(enabled_metadata["venue_enabled"])
        self.assertEqual(0.04, enabled_metadata["effective_weights"]["venue"])
        self.assertTrue(papers[1].venue_rank["imputed"])

    def test_extracts_and_applies_explicit_constraints(self) -> None:
        query = "ACL papers after 2023 with at least 10 citations, excluding surveys"
        signals = extract_rule_signals(query)
        self.assertEqual(2023, signals["min_year"])
        self.assertEqual(10, signals["min_citations"])
        self.assertEqual(["ACL"], signals["venues"])
        plan = QueryPlan.fallback(query, signals, route="constrained")
        kept, rejected = apply_hard_constraints(
            [
                _paper(15),
                _paper(20, year=2022),
                _paper(30, publication_type="Review"),
            ],
            plan,
        )
        self.assertEqual(["p15"], [paper.paper_id for paper in kept])
        self.assertEqual(2, len(rejected))

    def test_dedupes_by_normalized_doi_and_preserves_source_counts(self) -> None:
        first = _paper(1, doi="https://doi.org/10.1000/Test", source="openalex")
        second = _paper(2, doi="10.1000/test", source="semantic_scholar")
        second.citation_count = 42
        second.citation_counts = {"semantic_scholar": 42}
        merged = dedupe_papers([first, second])
        self.assertEqual(1, len(merged))
        self.assertEqual("doi:10.1000/test", merged[0].canonical_id())
        self.assertEqual(42, merged[0].citation_count)
        self.assertEqual({"openalex": 1, "semantic_scholar": 42}, merged[0].citation_counts)

    def test_pubmed_parser_keeps_pmid_doi_and_abstract(self) -> None:
        xml = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation>
        <PMID>123</PMID><Article><Journal><JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue><Title>Journal</Title></Journal>
        <ArticleTitle>Clinical memory study</ArticleTitle><Abstract><AbstractText>Useful evidence.</AbstractText></Abstract>
        <AuthorList><Author><ForeName>Ada</ForeName><LastName>Example</LastName></Author></AuthorList>
        <PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList></Article>
        </MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/test</ArticleId><ArticleId IdType="pmc">PMC9</ArticleId></ArticleIdList></PubmedData>
        </PubmedArticle></PubmedArticleSet>"""
        papers = _parse_pubmed_xml(xml, "clinical memory")
        self.assertEqual(1, len(papers))
        self.assertEqual("123", papers[0].pmid)
        self.assertEqual("10.1/test", papers[0].doi)
        self.assertEqual("Useful evidence.", papers[0].abstract)
        self.assertTrue(papers[0].is_open_access)

    def test_direct_token_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = TelemetryStore(Path(directory) / "usage.sqlite3")
            context = TraceContext(run_id="run_test", stage="query_parse_expand")
            store.record_llm_call(
                context,
                provider="deepseek",
                model="test",
                latency_ms=1.0,
                usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            )
            summary = store.usage_summary("run_test")
        self.assertEqual(14, summary["total_tokens"])
        self.assertEqual(10, summary["input_tokens"])
        self.assertEqual("direct_provider_responses", summary["source"])

    def test_direct_token_summary_does_not_require_sqlite(self) -> None:
        summary = _token_usage_from_metadata(
            {
                "provider": "deepseek",
                "model": "chat",
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
            {"model": "reranker", "usage": {"total_tokens": 20}},
        )
        self.assertEqual(35, summary["total_tokens"])
        self.assertFalse(summary["persistence_enabled"])
        self.assertEqual(
            35, summary["by_execution_backend"]["closed_api"]["total_tokens"]
        )
        self.assertEqual(
            0, summary["by_execution_backend"]["local_model"]["total_tokens"]
        )

    def test_compiles_provider_safe_query_and_year_filter(self) -> None:
        compiled = compile_keyword_query(
            "Find papers published since 2023 about graph-based long-term memory for LLM agents"
        )
        self.assertEqual(2023, compiled.min_year)
        self.assertNotIn("2023", compiled.text)
        self.assertNotIn("-", compiled.text)
        self.assertIn("graph based long term memory", compiled.text.lower())

    def test_prevents_high_confidence_structural_under_route(self) -> None:
        query = (
            "Find papers published since 2023 about graph-based long-term memory for "
            "large language model agents, focusing on storage, updating, and retrieval"
        )
        rule_decision = route_query(query, extract_rule_signals(query))
        plan = QueryPlan.from_dict(
            query,
            {
                "route": "direct",
                "confidence": 0.9,
                "research_topic": "graph memory for LLM agents",
                "search_queries": ["graph memory LLM agents"],
            },
            extract_rule_signals(query),
        )
        decision = _resolve_route(rule_decision, plan)
        self.assertEqual(QueryRoute.CONSTRAINED, decision.route)
        self.assertIn("structural_under_route_prevented", decision.reasons)

    def test_matches_venue_by_issn_before_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            rankings = Path(directory) / "venues.json"
            rankings.write_text(
                json.dumps(
                    {
                        "venues": [
                            {
                                "canonical_name": "Canonical Journal",
                                "scheme": "JCR",
                                "tier": "Q1",
                                "score": 1.0,
                                "issn_l": "1234-5678",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            paper = _paper(5)
            paper.venue = "Provider-specific Journal Alias"
            paper.venue_issn_l = "12345678"
            paper.reranker_score = 0.8
            ranked, metadata = apply_final_scoring(
                [paper], venue_rankings_file=rankings, current_year=2026
            )
        self.assertTrue(metadata["venue_enabled"])
        self.assertEqual("issn", ranked[0].venue_rank["match_basis"])

    def test_pipeline_writes_top30_json_and_html(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = replace(
                load_config(),
                deepseek_api_key=None,
                enabled_providers=("openalex",),
                provider_delay_seconds=0,
                telemetry_db=str(root / "telemetry.sqlite3"),
                reranker="rules",
                top_k=30,
                max_candidates=40,
            )

            def fake_provider(query: str, unused_config) -> ProviderResult:
                return ProviderResult([*[_paper(index) for index in range(1, 36)], *[_paper(100 + index, year=2020) for index in range(5)]])

            with patch("core.pipeline.load_config", return_value=config), patch.dict(
                "core.pipeline._PROVIDERS", {"openalex": fake_provider}, clear=True
            ):
                output_dir, metadata = run_search(
                    "ACL graph memory papers after 2023", root / "result"
                )
            payload = json.loads((output_dir / "reranker_top30.json").read_text(encoding="utf-8"))
            self.assertEqual(30, len(payload["results"]))
            self.assertEqual(list(range(1, 31)), [item["rank"] for item in payload["results"]])
            self.assertEqual("1.1", payload["schema_version"])
            self.assertIn("final_score", payload["results"][0])
            self.assertIn("final_scoring", payload["execution"])
            self.assertTrue((output_dir / "reranker_top30.html").is_file())
            self.assertIn(
                "多关系论文图谱",
                (output_dir / "reranker_top30.html").read_text(encoding="utf-8"),
            )
            self.assertIn("SIMILAR_TO", payload["graph"]["summary"]["edge_types"])
            self.assertEqual(5, metadata["hard_constraint_rejections"])


if __name__ == "__main__":
    unittest.main()
