"""Academic search API providers."""

from providers.common import ProviderResult
from providers.core_api import search_core
from providers.openalex import resolve_openalex_works, search_openalex
from providers.pubmed import search_pubmed
from providers.semantic_scholar import search_semantic_scholar
from providers.serpapi import search_serpapi

__all__ = [
    "ProviderResult",
    "search_core",
    "search_openalex",
    "resolve_openalex_works",
    "search_pubmed",
    "search_semantic_scholar",
    "search_serpapi",
]
