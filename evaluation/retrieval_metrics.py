"""Retrieval evaluation metrics: Recall@k and Mean Reciprocal Rank (MRR)."""


def first_hit_rank(hits, expected_document: str, expected_pages: set[int]) -> int | None:
    """Return the 1-based rank of the first hit matching the expected document and page(s), or None."""
    for hit in hits:
        if hit.chunk.document_name == expected_document and hit.chunk.page_number in expected_pages:
            return hit.rank
    return None


def summarize(ranks: list[int | None]) -> dict:
    """Compute Recall@1, Recall@3, Recall@5, and MRR over a list of first-hit ranks."""
    n = len(ranks)
    if n == 0:
        raise ValueError("no ranks to summarise")

    def recall_at(k: int) -> float:
        return round(sum(r is not None and r <= k for r in ranks) / n, 3)

    mrr = round(sum((1.0 / r) if r is not None else 0.0 for r in ranks) / n, 3)
    return {
        "recall@1": recall_at(1),
        "recall@3": recall_at(3),
        "recall@5": recall_at(5),
        "mrr": mrr,
        "n": n,
    }
