from __future__ import annotations

import urllib.parse
import xml.etree.ElementTree as ET

from core.config import Config
from core.models import Paper
from providers.common import ProviderResult, fetch_bytes, fetch_json


_BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def search_pubmed(query: str, config: Config) -> ProviderResult:
    common = {"db": "pubmed", "tool": "TokenSense-PaperAgent"}
    if config.pubmed_api_key:
        common["api_key"] = config.pubmed_api_key
    if config.pubmed_email:
        common["email"] = config.pubmed_email
    search_params = urllib.parse.urlencode(
        {**common, "term": query, "retmax": str(config.per_query_limit), "retmode": "json"}
    )
    search_body, search_response = fetch_json(f"{_BASE_URL}/esearch.fcgi?{search_params}", config)
    ids = [str(value) for value in (search_body.get("esearchresult") or {}).get("idlist", []) if value]
    if not ids:
        return ProviderResult(
            [],
            api_calls=0 if search_response.cache_hit else 1,
            cache_hits=1 if search_response.cache_hit else 0,
            retries=search_response.retries,
        )
    fetch_params = urllib.parse.urlencode({**common, "id": ",".join(ids), "retmode": "xml"})
    fetch_response = fetch_bytes(f"{_BASE_URL}/efetch.fcgi?{fetch_params}", config)
    papers = _parse_pubmed_xml(fetch_response.body, query)
    return ProviderResult(
        papers,
        api_calls=int(not search_response.cache_hit) + int(not fetch_response.cache_hit),
        cache_hits=int(search_response.cache_hit) + int(fetch_response.cache_hit),
        retries=search_response.retries + fetch_response.retries,
    )


def _parse_pubmed_xml(body: bytes, source_query: str) -> list[Paper]:
    root = ET.fromstring(body)
    papers: list[Paper] = []
    for citation in root.findall(".//PubmedArticle"):
        medline = citation.find("MedlineCitation")
        article = citation.find(".//Article")
        if medline is None or article is None:
            continue
        pmid = _text(medline.find("PMID"))
        ids = {
            str(node.attrib.get("IdType", "")).lower(): _text(node)
            for node in citation.findall(".//ArticleId")
            if _text(node)
        }
        authors = []
        for author in article.findall(".//Author"):
            collective = _text(author.find("CollectiveName"))
            personal = " ".join(
                value
                for value in (_text(author.find("ForeName")), _text(author.find("LastName")))
                if value
            )
            if collective or personal:
                authors.append(collective or personal)
        abstract = " ".join(_all_text(node) for node in article.findall(".//AbstractText"))
        publication_types = [
            _text(node) for node in article.findall(".//PublicationType") if _text(node)
        ]
        pmc = ids.get("pmc")
        papers.append(
            Paper(
                paper_id=pmid,
                title=_all_text(article.find("ArticleTitle")),
                abstract=abstract,
                authors=authors,
                year=_publication_year(article),
                venue=_text(article.find(".//Journal/Title")),
                citation_count=None,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else None,
                doi=ids.get("doi"),
                source="pubmed",
                source_query=source_query,
                external_ids={key.upper(): value for key, value in ids.items()},
                publication_type=", ".join(publication_types) or None,
                pmid=pmid,
                is_open_access=True if pmc else None,
                full_text_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/" if pmc else None,
            )
        )
    return papers


def _publication_year(article: ET.Element) -> int | None:
    for path in (".//JournalIssue/PubDate/Year", ".//ArticleDate/Year"):
        value = _text(article.find(path))
        if value.isdigit():
            return int(value)
    medline_date = _text(article.find(".//JournalIssue/PubDate/MedlineDate"))
    return int(medline_date[:4]) if len(medline_date) >= 4 and medline_date[:4].isdigit() else None


def _text(node: ET.Element | None) -> str:
    return "" if node is None or node.text is None else node.text.strip()


def _all_text(node: ET.Element | None) -> str:
    return "" if node is None else " ".join("".join(node.itertext()).split())
