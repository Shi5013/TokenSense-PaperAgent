from __future__ import annotations

from core.models import Paper


def dedupe_papers(papers: list[Paper]) -> list[Paper]:
    merged: list[Paper] = []
    for paper in papers:
        if not paper.title:
            continue
        keys = set(paper.identity_keys())
        matching_indexes = [
            index
            for index, existing in enumerate(merged)
            if keys.intersection(existing.identity_keys())
        ]
        if not matching_indexes:
            merged.append(paper)
            continue
        target = merged[matching_indexes[0]]
        target.merge(paper)
        for duplicate_index in reversed(matching_indexes[1:]):
            target.merge(merged.pop(duplicate_index))
    return merged
