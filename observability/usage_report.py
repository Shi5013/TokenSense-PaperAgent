"""Print token counts read directly from model-provider responses."""
from __future__ import annotations

import argparse
import sqlite3

from observability.telemetry import TelemetryStore
from observability.telemetry import classify_execution_backend


def main() -> None:
    parser = argparse.ArgumentParser(description="Show PaperAgent token usage grouped by stage.")
    parser.add_argument("--db", default="telemetry.sqlite3")
    parser.add_argument("--run-id", help="Optional run ID; omit to report all runs.")
    args = parser.parse_args()
    TelemetryStore(args.db)
    where = "WHERE run_id = ?" if args.run_id else ""
    parameters = (args.run_id,) if args.run_id else ()
    query = f"""
        SELECT stage, provider, model,
               COUNT(*) AS calls,
               COALESCE(SUM(input_tokens), 0) AS input_tokens,
               COALESCE(SUM(output_tokens), 0) AS output_tokens,
               COALESCE(SUM(total_tokens), 0) AS total_tokens,
               ROUND(COALESCE(SUM(latency_ms), 0), 1) AS llm_latency_ms
        FROM direct_token_usage
        {where}
        GROUP BY stage, provider, model
        ORDER BY stage, provider, model
    """
    with sqlite3.connect(args.db) as connection:
        rows = connection.execute(query, parameters).fetchall()
    print("stage\tbackend\tprovider\tmodel\tcalls\tinput\toutput\ttotal\tllm_latency_ms")
    for row in rows:
        print(
            "\t".join(
                str(value)
                for value in (
                    row[0],
                    classify_execution_backend(row[1]),
                    row[1],
                    row[2],
                    *row[3:],
                )
            )
        )


if __name__ == "__main__":
    main()
