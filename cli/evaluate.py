from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.pipeline import run_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline on a JSONL query file.")
    parser.add_argument("--queries", default="eval_queries.jsonl")
    parser.add_argument("--output-dir", default="outputs/eval")
    args = parser.parse_args()

    query_path = Path(args.queries)
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for idx, line in enumerate(query_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        query = item["query"]
        out_dir, metadata = run_search(query, root / f"q{idx:02d}")
        summaries.append({"id": item.get("id", f"q{idx:02d}"), "query": query, "output_dir": str(out_dir), **metadata})
    (root / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote eval summary to {root / 'summary.json'}")


if __name__ == "__main__":
    main()
