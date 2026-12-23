import pytest

from retrieval.bm25_retriever import BM25Retriever


def test_relevant_query_finds_correct_page(sample_chunks):
    hits = BM25Retriever(sample_chunks).search("bearing vibration temperature rise", top_k=3)
    assert hits and hits[0].chunk.page_number == 2 and hits[0].rank == 1


def test_irrelevant_query_returns_nothing(sample_chunks):
    assert BM25Retriever(sample_chunks).search("chocolate cake recipe", top_k=3) == []


def test_empty_query_and_empty_index(sample_chunks):
    assert BM25Retriever(sample_chunks).search("   ") == []
    assert BM25Retriever([]).search("bearing") == []


def test_metadata_filter(sample_chunks):
    hits = BM25Retriever(sample_chunks).search("inspection", top_k=5, filters={"page_number": 3})
    assert hits and all(h.chunk.page_number == 3 for h in hits)


def test_bad_top_k(sample_chunks):
    with pytest.raises(ValueError):
        BM25Retriever(sample_chunks).search("bearing", top_k=0)
