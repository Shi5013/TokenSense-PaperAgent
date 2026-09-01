from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.config import Config
from core.models import Paper


@dataclass
class ProviderResult:
    papers: list[Paper]
    api_calls: int = 1
    cache_hits: int = 0
    retries: int = 0
    warnings: list[str] = field(default_factory=list)
    request_query: str | None = None
    request_filters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HttpResult:
    body: bytes
    cache_hit: bool
    retries: int


def fetch_json(
    url: str,
    config: Config,
    *,
    headers: dict[str, str] | None = None,
) -> tuple[dict[str, Any], HttpResult]:
    result = fetch_bytes(url, config, headers=headers)
    payload = json.loads(result.body.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Provider returned a non-object JSON response")
    return payload, result


def fetch_bytes(
    url: str,
    config: Config,
    *,
    headers: dict[str, str] | None = None,
) -> HttpResult:
    request_headers = {"User-Agent": "TokenSense-PaperAgent/0.2", **(headers or {})}
    cache_path = _cache_path(config, url, request_headers)
    cached = _read_cache(cache_path, config.cache_ttl_seconds)
    if cached is not None:
        return HttpResult(cached, True, 0)

    last_error: Exception | None = None
    for attempt in range(config.provider_max_retries + 1):
        try:
            request = urllib.request.Request(url, headers=request_headers)
            with urllib.request.urlopen(request, timeout=config.request_timeout) as response:
                body = response.read()
            _write_cache(cache_path, body)
            return HttpResult(body, False, attempt)
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504} or attempt >= config.provider_max_retries:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
            time.sleep(min(8.0, max(0.5, delay)))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt >= config.provider_max_retries:
                raise
            time.sleep(min(8.0, max(0.5, 2**attempt)))
    assert last_error is not None
    raise last_error


def _cache_path(config: Config, url: str, headers: dict[str, str]) -> Path:
    authorization_scope = "authenticated" if any(
        key.lower() in {"authorization", "x-api-key"} and value for key, value in headers.items()
    ) else "anonymous"
    digest = hashlib.sha256(f"{url}|{authorization_scope}".encode("utf-8")).hexdigest()
    return Path(config.cache_dir) / f"{digest}.cache"


def _read_cache(path: Path, ttl_seconds: int) -> bytes | None:
    if ttl_seconds <= 0 or not path.is_file():
        return None
    try:
        if time.time() - path.stat().st_mtime > ttl_seconds:
            return None
        return path.read_bytes()
    except OSError:
        return None


def _write_cache(path: Path, body: bytes) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(body)
        temporary.replace(path)
    except OSError:
        return
