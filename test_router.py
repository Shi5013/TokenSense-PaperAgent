from __future__ import annotations

import unittest

from core.router import QueryRoute, route_query


class QueryRouterTests(unittest.TestCase):
    def test_routes_short_single_topic_to_direct(self) -> None:
        decision = route_query("retrieval augmented generation")
        self.assertEqual(decision.route, QueryRoute.DIRECT)

    def test_routes_explicit_constraints_to_constrained(self) -> None:
        decision = route_query("ACL papers after 2023 about retrieval augmented generation excluding surveys")
        self.assertEqual(decision.route, QueryRoute.CONSTRAINED)
        self.assertIn("hard_constraints", " ".join(decision.reasons))

    def test_routes_survey_request_to_exploratory(self) -> None:
        decision = route_query("survey and future directions of retrieval augmented generation")
        self.assertEqual(decision.route, QueryRoute.EXPLORATORY)

    def test_marks_short_ambiguous_topic_for_clarification(self) -> None:
        decision = route_query("agent memory")
        self.assertEqual(decision.route, QueryRoute.CLARIFY)
        self.assertTrue(decision.clarification_needed)


if __name__ == "__main__":
    unittest.main()
