from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.pipeline import run_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the academic paper search baseline.")
    parser.add_argument("--query", required=True, help="Natural language academic search query.")
    parser.add_argument(
        "--output-dir",
        help="Directory for reranker_top30.json and reranker_top30.html.",
    )
    args = parser.parse_args()
    output_dir, metadata = run_search(args.query, Path(args.output_dir) if args.output_dir else None)
    print(f"Wrote results to {output_dir}")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
