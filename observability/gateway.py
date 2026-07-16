"""A small OpenAI-compatible forwarding gateway with SQLite token accounting.

Run with: python3 gateway.py
The baseline then uses it when DEEPSEEK_BASE_URL=http://127.0.0.1:8765/v1.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from observability.telemetry import TelemetryStore, TraceContext


class GatewayHandler(BaseHTTPRequestHandler):
    server: "GatewayServer"

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_error(404, "Only /v1/chat/completions is supported")
            return
        content_length = int(self.headers.get("Content-Length", "0"))
        payload = self.rfile.read(content_length)
        context = TraceContext(
            run_id=self.headers.get("X-Run-ID", "ungrouped"),
            tool_call_id=self.headers.get("X-Tool-Call-ID", "ungrouped"),
            tenant_id=self.headers.get("X-Tenant-ID"),
            stage=self.headers.get("X-Stage", "unspecified"),
        )
        started = time.perf_counter()
        try:
            request = urllib.request.Request(
                f"{self.server.upstream_base_url}/chat/completions", data=payload,
                headers={
                    "Authorization": self.headers.get("Authorization", ""),
                    "Content-Type": "application/json",
                }, method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.server.timeout_seconds) as response:
                response_body = response.read()
                status_code = response.status
                content_type = response.headers.get("Content-Type", "application/json")
            body_json = json.loads(response_body.decode("utf-8"))
            model = body_json.get("model")
            self.server.store.record_llm_call(
                context, provider=self.server.provider, model=model,
                latency_ms=round((time.perf_counter() - started) * 1000, 3), usage=body_json.get("usage"),
            )
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            self.wfile.write(response_body)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            self.server.store.record_llm_call(
                context, provider=self.server.provider, model=None,
                latency_ms=round((time.perf_counter() - started) * 1000, 3), usage=None,
                status="failed", usage_source="unavailable", error_type=type(exc).__name__,
            )
            self.send_error(502, f"Upstream LLM request failed: {type(exc).__name__}")

    def log_message(self, format: str, *args: object) -> None:
        return  # Avoid emitting request metadata to stdout.


class GatewayServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], handler: type[GatewayHandler], *, upstream_base_url: str,
                 provider: str, database_path: str, timeout_seconds: float) -> None:
        super().__init__(address, handler)
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self.provider = provider
        self.store = TelemetryStore(database_path)
        self.timeout_seconds = timeout_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI-compatible token accounting gateway.")
    parser.add_argument("--host", default=os.getenv("LLM_GATEWAY_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("LLM_GATEWAY_PORT", "8765")))
    parser.add_argument("--upstream-base-url", default=os.getenv("LLM_GATEWAY_UPSTREAM_BASE_URL", "https://api.deepseek.com"))
    parser.add_argument("--provider", default=os.getenv("LLM_GATEWAY_PROVIDER", "deepseek"))
    parser.add_argument("--db", default=os.getenv("BASELINE_TELEMETRY_DB", "telemetry.sqlite3"))
    parser.add_argument("--timeout", type=float, default=float(os.getenv("BASELINE_REQUEST_TIMEOUT", "30")))
    args = parser.parse_args()
    server = GatewayServer((args.host, args.port), GatewayHandler, upstream_base_url=args.upstream_base_url,
                            provider=args.provider, database_path=args.db, timeout_seconds=args.timeout)
    print(f"Gateway listening on http://{args.host}:{args.port}/v1; upstream={args.upstream_base_url}")
    server.serve_forever()


if __name__ == "__main__":
    main()
