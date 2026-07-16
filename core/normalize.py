from __future__ import annotations

from core.models import Paper, normalize_title


def dedupe_papers(papers: list[Paper]) -> list[Paper]:
    by_key: dict[str, Paper] = {}
    title_index: dict[str, str] = {}
    for paper in papers:
        if not paper.title:
            continue
        key = paper.key()
        title_key = normalize_title(paper.title)
        existing_key = title_index.get(title_key)
        if existing_key and existing_key in by_key:
            by_key[existing_key].merge(paper)
            continue
        if key in by_key:
            by_key[key].merge(paper)
        else:
            by_key[key] = paper
            title_index[title_key] = key
    return list(by_key.values())
