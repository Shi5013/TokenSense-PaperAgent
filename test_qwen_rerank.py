from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from core.config import load_config
from core.models import Paper, QueryPlan
from rerankers.qwen import rerank_with_qwen


def _paper(title: str) -> Paper:
    return Paper(title, title, "A paper abstract about graph memory.", [], 2025, "ACL", 5, None, None, "test", "q")


class _Response:
    status = 200
    headers = {"Content-Type": "application/json"}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({"output": {"results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]}, "usage": {"total_tokens": 12}}).encode()


class QwenRerankTests(unittest.TestCase):
    @patch.dict("os.environ", {"DASHSCOPE_API_KEY": "test", "QWEN_RERANK_TOP_N": "2"}, clear=False)
    @patch("rerankers.qwen.urllib.request.urlopen", return_value=_Response())
    def test_maps_qwen_indexes_to_papers(self, mock_open):
        config = load_config()
        plan = QueryPlan.fallback("graph agent memory")
        ranked, metadata = rerank_with_qwen([_paper("first"), _paper("second")], plan, config)
        self.assertEqual("second", ranked[0].title)
        self.assertEqual("success", metadata["status"])
        payload = json.loads(mock_open.call_args.args[0].data.decode())
        self.assertIn("Academic paper retrieval request", payload["input"]["query"])
        self.assertIn("Title: first", payload["input"]["documents"][0])
