"""V0 baseline: plain BM25 keyword retrieval with optional metadata filters."""
import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from ingestion.chunking import Chunk

STOPWORDS = {"a", "an", "the", "is", "are", "of", "to", "in", "on", "and", "or", "for",
             "what", "which", "how", "does", "do", "with", "by", "be", "at", "it", "this"}
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


class BM25Retriever:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        # section title is indexed with the text so heading words can match
        corpus = [tokenize(f"{c.section or ''} {c.extracted_text}") for c in self.chunks]
        self._bm25 = BM25Okapi(corpus) if self.chunks else None

    def search(self, query: str, top_k: int = 5, filters: dict | None = None) -> list[Hit]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        tokens = tokenize(query)
        if not tokens or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokens)
        hits: list[Hit] = []
        for i in sorted(range(len(scores)), key=lambda j: -scores[j]):
            if scores[i] <= 0:
                break  # no keyword overlap: return nothing rather than noise
            chunk = self.chunks[i]
            if filters and any(getattr(chunk, k, None) != v for k, v in filters.items()):
                continue
            hits.append(Hit(chunk, float(scores[i]), len(hits) + 1))
            if len(hits) == top_k:
                break
        return hits
