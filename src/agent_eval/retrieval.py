"""Retrieval quality, scored against labelled document ids."""

from __future__ import annotations

from .models import Document, Score


def score_retrieval(relevant: list[str], retrieved: list[Document]) -> list[Score]:
    wanted = set(relevant)
    ranked = list(dict.fromkeys(doc.id for doc in retrieved))  # de-duplicated, order kept
    hits = [doc_id for doc_id in ranked if doc_id in wanted]

    if not wanted:  # the case says nothing should be retrieved
        value = 0.0 if ranked else 1.0
        recall = precision = mrr = value
    else:
        recall = len(hits) / len(wanted)
        precision = len(hits) / len(ranked) if ranked else 0.0
        mrr = 1 / (ranked.index(hits[0]) + 1) if hits else 0.0

    reason = f"expected {sorted(wanted)}, got {ranked}"
    return [
        Score(metric="retrieval_recall", value=recall, reason=reason),
        Score(metric="retrieval_precision", value=precision, reason=reason),
        Score(metric="retrieval_mrr", value=mrr, reason=reason),
    ]
