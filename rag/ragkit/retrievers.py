"""Retrievers behind one interface: build over chunks, search a query, save, load.

``search`` returns ``[(chunk_index, score), ...]`` best first.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from .config import RetrievalConfig


class Retriever:
    name = "base"

    def build(self, texts: list[str], progress=print) -> None:
        raise NotImplementedError

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    def load(self, path: Path) -> "Retriever":
        raise NotImplementedError


# ---------------------------------------------------------------------------
class TfidfRetriever(Retriever):
    name = "tfidf"

    def __init__(self, cfg):
        self.cfg = cfg

    def build(self, texts, progress=print):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(
            lowercase=True, stop_words="english", ngram_range=(1, self.cfg.ngram_max),
            sublinear_tf=self.cfg.sublinear_tf, min_df=self.cfg.min_df,
        )
        self.matrix = self.vec.fit_transform(texts)  # rows are L2-normalised
        progress(f"TF-IDF: {self.matrix.shape[0]} chunks x {self.matrix.shape[1]} terms")

    def search(self, query, k):
        scores = (self.matrix @ self.vec.transform([query]).T).toarray().ravel()
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "tfidf.pkl", "wb") as f:
            pickle.dump((self.vec, self.matrix), f)

    def load(self, path):
        with open(path / "tfidf.pkl", "rb") as f:
            self.vec, self.matrix = pickle.load(f)
        return self


# ---------------------------------------------------------------------------
class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, cfg):
        self.cfg = cfg

    @staticmethod
    def _tok(texts):
        import bm25s

        return bm25s.tokenize(texts, stopwords="en", show_progress=False)

    def build(self, texts, progress=print):
        import bm25s

        self.model = bm25s.BM25(k1=self.cfg.k1, b=self.cfg.b, method=self.cfg.variant)
        self.model.index(self._tok(texts), show_progress=False)
        self.n = len(texts)
        progress(f"BM25 ({self.cfg.variant}, k1={self.cfg.k1}, b={self.cfg.b}): {self.n} chunks")

    def search(self, query, k):
        k = min(k, self.n)
        q = self._tok([query])
        if not q.vocab:  # only stopwords / unknown words
            return []
        docs, scores = self.model.retrieve(q, k=k, show_progress=False)
        return [(int(d), float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "bm25"))
        (path / "bm25_meta.json").write_text(json.dumps({"n": self.n}))

    def load(self, path):
        import bm25s

        self.model = bm25s.BM25.load(str(path / "bm25"))
        self.n = json.loads((path / "bm25_meta.json").read_text())["n"]
        return self


# ---------------------------------------------------------------------------
class DenseRetriever(Retriever):
    """Sentence embeddings in a FAISS index (exact Flat or approximate HNSW).

    Vectors are L2-normalised, so inner product = cosine similarity.
    """

    name = "dense"

    def __init__(self, cfg, embedder=None):
        self.cfg = cfg
        self._embedder = embedder

    @property
    def embedder(self):
        if self._embedder is None:
            from .embeddings import Embedder

            self._embedder = Embedder(self.cfg.model, self.cfg.device, self.cfg.batch_size)
        return self._embedder

    def _new_index(self, dim: int):
        import faiss

        f = self.cfg.faiss
        if f.index_type == "flat":
            return faiss.IndexFlatIP(dim)
        index = faiss.IndexHNSWFlat(dim, f.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = f.ef_construction
        return index

    def build(self, texts, progress=print):
        emb = self.embedder
        truncated = emb.count_truncated(texts) if hasattr(emb, "count_truncated") else 0
        if truncated:
            progress(f"warning: {truncated}/{len(texts)} chunks are longer than {self.cfg.model} "
                     f"reads ({emb.max_tokens} tokens); their ends are ignored. Use smaller chunks "
                     "or a model with a longer limit.")
        progress(f"embedding {len(texts)} chunks with {self.cfg.model}")
        vecs = emb.embed_passages(texts, show_progress=False)
        self.index = self._new_index(vecs.shape[1])
        self.index.add(vecs)
        progress(f"FAISS {self.cfg.faiss.index_type}: {self.index.ntotal} vectors, dim {vecs.shape[1]}")

    def search(self, query, k):
        import faiss

        if isinstance(self.index, faiss.IndexHNSWFlat):
            self.index.hnsw.efSearch = max(self.cfg.faiss.ef_search, k)
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(self.embedder.embed_query(query), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def save(self, path):
        import faiss

        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "faiss.index"))

    def load(self, path):
        import faiss

        self.index = faiss.read_index(str(path / "faiss.index"))
        return self


# ---------------------------------------------------------------------------
class HybridRetriever(Retriever):
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (rrf_k + rank)."""

    name = "hybrid"

    def __init__(self, cfg: RetrievalConfig, embedder=None):
        self.cfg = cfg
        self.parts = [BM25Retriever(cfg.bm25), DenseRetriever(cfg.dense, embedder)]

    def build(self, texts, progress=print):
        for p in self.parts:
            p.build(texts, progress)

    def search(self, query, k):
        fused: dict[int, float] = {}
        for p in self.parts:
            for rank, (i, _) in enumerate(p.search(query, self.cfg.hybrid.candidates)):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.cfg.hybrid.rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]

    def save(self, path):
        for p in self.parts:
            p.save(path)

    def load(self, path):
        for p in self.parts:
            p.load(path)
        return self


def make_retriever(cfg: RetrievalConfig, embedder=None) -> Retriever:
    if cfg.method == "tfidf":
        return TfidfRetriever(cfg.tfidf)
    if cfg.method == "bm25":
        return BM25Retriever(cfg.bm25)
    if cfg.method == "dense":
        return DenseRetriever(cfg.dense, embedder)
    if cfg.method == "hybrid":
        return HybridRetriever(cfg, embedder)
    raise ValueError(cfg.method)
