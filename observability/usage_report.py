"""Print per-stage token and latency totals from the baseline telemetry SQLite DB."""
from __future__ import annotations

import argparse
import sqlite3


def main() -> None:
    parser = argparse.ArgumentParser(description="Show PaperAgent token usage grouped by stage.")
    parser.add_argument("--db", default="telemetry.sqlite3")
    parser.add_argument("--run-id", help="Optional run ID; omit to report all runs.")
    args = parser.parse_args()
    where = "WHERE run_id = ?" if args.run_id else ""
    parameters = (args.run_id,) if args.run_id else ()
    query = f"""
        SELECT stage,
               COUNT(*) AS calls,
               COALESCE(SUM(input_tokens), 0) AS input_tokens,
               COALESCE(SUM(output_tokens), 0) AS output_tokens,
               COALESCE(SUM(total_tokens), 0) AS total_tokens,
               ROUND(COALESCE(SUM(latency_ms), 0), 1) AS llm_latency_ms
        FROM llm_calls
        {where}
        GROUP BY stage
        ORDER BY stage
    """
    with sqlite3.connect(args.db) as connection:
        rows = connection.execute(query, parameters).fetchall()
    print("stage\tcalls\tinput\toutput\ttotal\tllm_latency_ms")
    for row in rows:
        print("\t".join(str(value) for value in row))


if __name__ == "__main__":
    main()
