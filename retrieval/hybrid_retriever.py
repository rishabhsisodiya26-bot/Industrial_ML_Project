"""V2 retrieval: BM25 + TF-IDF cosine fused with reciprocal rank fusion, plus metadata filters.
TF-IDF is lexical, NOT a neural embedding: no embedding model could be downloaded here."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from retrieval.bm25_retriever import BM25Retriever, Hit


class HybridRetriever:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.bm25 = BM25Retriever(self.chunks)
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english")
        self.M = self.vec.fit_transform([f"{c.section or ''} {c.extracted_text}" for c in self.chunks]) if self.chunks else None

    def search(self, query, top_k=5, filters=None, pool=20):
        if not self.chunks or top_k < 1:
            return []
        fused = {h.chunk.chunk_id: [h.chunk, 1 / (60 + h.rank)] for h in self.bm25.search(query, pool, filters)}
        sims = (self.M @ self.vec.transform([query]).T).toarray().ravel()
        rank = 0
        for i in np.argsort(-sims):
            c = self.chunks[i]
            if sims[i] <= 0 or rank >= pool:
                break
            if filters and any(getattr(c, k, None) != v for k, v in filters.items()):
                continue
            rank += 1
            fused.setdefault(c.chunk_id, [c, 0.0])[1] += 1 / (60 + rank)
        top = sorted(fused.values(), key=lambda v: -v[1])[:top_k]
        return [Hit(c, float(s), n) for n, (c, s) in enumerate(top, 1)]
