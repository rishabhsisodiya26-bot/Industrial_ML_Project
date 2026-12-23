import pytest

from evaluation.retrieval_metrics import first_hit_rank, summarize
from ingestion.chunking import Chunk
from retrieval.bm25_retriever import Hit


def _hit(doc: str, page: int, rank: int) -> Hit:
    c = Chunk(
        document_id=doc,
        document_name=doc,
        page_number=page,
        chunk_id=f"{doc}-p{page}-c1",
        document_type="test",
        extracted_text="sample text",
    )
    return Hit(c, 1.0, rank)


def test_first_hit_rank_found_and_missing():
    hits = [_hit("a.pdf", 1, 1), _hit("b.pdf", 4, 2), _hit("a.pdf", 5, 3)]
    assert first_hit_rank(hits, "b.pdf", {3, 4}) == 2
    assert first_hit_rank(hits, "a.pdf", {5}) == 3
    assert first_hit_rank(hits, "c.pdf", {1}) is None


def test_summarize_metrics():
    s = summarize([1, 2, 4, None])
    assert s["n"] == 4
    assert s["recall@1"] == 0.25
    assert s["recall@3"] == 0.5
    assert s["recall@5"] == 0.75
    assert s["mrr"] == pytest.approx(0.438, abs=1e-3)


def test_summarize_empty_raises():
    with pytest.raises(ValueError):
        summarize([])
