from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    deepseek_api_key: str | None
    deepseek_base_url: str
    deepseek_model: str
    semantic_scholar_api_key: str | None
    semantic_scholar_min_interval_seconds: float
    openalex_api_key: str | None
    openalex_email: str | None
    core_api_key: str | None
    core_base_url: str
    serpapi_api_key: str | None
    pubmed_api_key: str | None
    pubmed_email: str | None
    enabled_providers: tuple[str, ...]
    request_timeout: float
    provider_delay_seconds: float
    per_query_limit: int
    max_search_queries: int
    max_candidates: int
    supplemental_recall_threshold: int
    provider_max_retries: int
    provider_max_calls: int
    serpapi_max_calls: int
    cache_dir: str
    cache_ttl_seconds: int
    top_k: int
    router_enabled: bool
    direct_per_query_limit: int
    direct_max_search_queries: int
    constrained_per_query_limit: int
    constrained_max_search_queries: int
    exploratory_per_query_limit: int
    exploratory_max_search_queries: int
    telemetry_enabled: bool
    telemetry_db: str
    reranker: str
    dashscope_api_key: str | None
    qwen_rerank_base_url: str
    qwen_rerank_model: str
    qwen_rerank_input_limit: int
    qwen_rerank_top_n: int
    qwen_rerank_document_max_chars: int
    venue_rankings_file: str
    venue_min_coverage: float
    graph_expand_enabled: bool
    graph_seed_count: int
    graph_max_neighbor_nodes: int
    graph_max_api_calls: int


def load_config() -> Config:
    _load_local_env_file()
    return Config(
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY"),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        semantic_scholar_api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY"),
        semantic_scholar_min_interval_seconds=float(
            os.getenv("SEMANTIC_SCHOLAR_MIN_INTERVAL_SECONDS", "1.0")
        ),
        openalex_api_key=os.getenv("OPENALEX_API_KEY"),
        openalex_email=os.getenv("OPENALEX_EMAIL"),
        core_api_key=os.getenv("CORE_API_KEY"),
        core_base_url=os.getenv("CORE_BASE_URL", "https://api.core.ac.uk/v3").rstrip("/"),
        serpapi_api_key=os.getenv("SERPAPI_API_KEY"),
        pubmed_api_key=os.getenv("PUBMED_API_KEY"),
        pubmed_email=os.getenv("PUBMED_EMAIL"),
        enabled_providers=tuple(
            provider.strip()
            for provider in os.getenv(
                "BASELINE_PROVIDERS", "openalex,semantic_scholar,pubmed"
            ).split(",")
            if provider.strip()
        ),
        request_timeout=float(os.getenv("BASELINE_REQUEST_TIMEOUT", "30")),
        provider_delay_seconds=float(os.getenv("BASELINE_PROVIDER_DELAY_SECONDS", "0.2")),
        per_query_limit=int(os.getenv("BASELINE_PER_QUERY_LIMIT", "25")),
        max_search_queries=int(os.getenv("BASELINE_MAX_SEARCH_QUERIES", "4")),
        max_candidates=int(os.getenv("BASELINE_MAX_CANDIDATES", "120")),
        supplemental_recall_threshold=int(os.getenv("BASELINE_RECALL_THRESHOLD", "60")),
        provider_max_retries=int(os.getenv("BASELINE_PROVIDER_MAX_RETRIES", "2")),
        provider_max_calls=int(os.getenv("BASELINE_PROVIDER_MAX_CALLS", "24")),
        serpapi_max_calls=int(os.getenv("SERPAPI_MAX_CALLS", "2")),
        cache_dir=os.getenv("BASELINE_CACHE_DIR", str(PROJECT_ROOT / ".cache" / "api")),
        cache_ttl_seconds=int(os.getenv("BASELINE_CACHE_TTL_SECONDS", "86400")),
        top_k=int(os.getenv("BASELINE_TOP_K", "30")),
        router_enabled=os.getenv("BASELINE_ROUTER_ENABLED", "1").lower() not in {"0", "false", "no"},
        direct_per_query_limit=int(os.getenv("BASELINE_DIRECT_PER_QUERY_LIMIT", "20")),
        direct_max_search_queries=int(os.getenv("BASELINE_DIRECT_MAX_SEARCH_QUERIES", "1")),
        constrained_per_query_limit=int(os.getenv("BASELINE_CONSTRAINED_PER_QUERY_LIMIT", "20")),
        constrained_max_search_queries=int(os.getenv("BASELINE_CONSTRAINED_MAX_SEARCH_QUERIES", "3")),
        exploratory_per_query_limit=int(os.getenv("BASELINE_EXPLORATORY_PER_QUERY_LIMIT", "30")),
        exploratory_max_search_queries=int(
            os.getenv("BASELINE_EXPLORATORY_MAX_SEARCH_QUERIES", "4")
        ),
        telemetry_enabled=os.getenv("BASELINE_TELEMETRY_ENABLED", "1").lower() not in {"0", "false", "no"},
        telemetry_db=os.getenv("BASELINE_TELEMETRY_DB", str(PROJECT_ROOT / "telemetry.sqlite3")),
        reranker=os.getenv("BASELINE_RERANKER", "rules").lower(),
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
        qwen_rerank_base_url=os.getenv(
            "QWEN_RERANK_BASE_URL",
            "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
        ),
        qwen_rerank_model=os.getenv("QWEN_RERANK_MODEL", "qwen3-rerank"),
        qwen_rerank_input_limit=int(os.getenv("QWEN_RERANK_INPUT_LIMIT", "100")),
        qwen_rerank_top_n=int(os.getenv("QWEN_RERANK_TOP_N", "30")),
        qwen_rerank_document_max_chars=int(os.getenv("QWEN_RERANK_DOCUMENT_MAX_CHARS", "2400")),
        venue_rankings_file=os.getenv(
            "VENUE_RANKINGS_FILE",
            str(PROJECT_ROOT / "resources" / "venue_rankings.json"),
        ),
        venue_min_coverage=float(os.getenv("VENUE_MIN_COVERAGE", "0.70")),
        graph_expand_enabled=os.getenv("GRAPH_EXPAND_ENABLED", "1").lower()
        not in {"0", "false", "no"},
        graph_seed_count=int(os.getenv("GRAPH_SEED_COUNT", "10")),
        graph_max_neighbor_nodes=int(os.getenv("GRAPH_MAX_NEIGHBOR_NODES", "40")),
        graph_max_api_calls=int(os.getenv("GRAPH_MAX_API_CALLS", "2")),
    )


def _load_local_env_file() -> None:
    """Load the project-root .env without a third-party dependency.

    Existing process environment variables win, so deployment platforms can
    still inject secrets without modifying a file.
    """
    env_file = PROJECT_ROOT / ".env"
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key or key in os.environ:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value
