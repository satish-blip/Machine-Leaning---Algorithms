"""The pipeline both front ends call: corpus -> chunks -> index -> search.

Each stage is cached on disk under a key made from the config fields it
depends on, so switching retriever in the UI reuses the chunks, and changing
only top-k or ef_search reuses the index.
"""
from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk, ChunkSet, chunk_documents, chunk_stats
from .config import RunConfig
from .documents import Document, load_documents, load_file, save_documents
from .retrievers import Retriever, make_retriever


def _say(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------
def corpus_path(cfg: RunConfig) -> Path:
    return cfg.path(cfg.data_dir) / "corpus" / f"{cfg.corpus.name}_{cfg.corpus_key()}.jsonl"


def build_corpus(cfg: RunConfig, progress=_say, force: bool = False) -> list[Document]:
    path = corpus_path(cfg)
    if path.exists() and not force:
        docs = load_documents(path)
        progress(f"corpus: {len(docs)} documents (cached {path.name})")
        return docs
    if cfg.corpus.source == "wiki":
        from .wiki import sample_articles

        cache = cfg.path(cfg.data_dir) / "wiki" / cfg.corpus.wiki.dump_date
        docs = sample_articles(cfg.corpus.wiki, cache, progress)
    else:
        if not cfg.corpus.files.paths:
            raise ValueError("corpus.source is 'files' but corpus.files.paths is empty")
        docs = [load_file(cfg.path(p)) for p in cfg.corpus.files.paths]
    save_documents(docs, path)
    words = sum(d.n_words for d in docs)
    progress(f"corpus: {len(docs)} documents, {words:,} words -> {path.name}")
    return docs


# ---------------------------------------------------------------------------
# chunks
# ---------------------------------------------------------------------------
def chunks_path(cfg: RunConfig) -> Path:
    return cfg.path(cfg.data_dir) / "chunks" / f"{cfg.chunks_key()}.jsonl"


def build_chunks(cfg: RunConfig, docs: list[Document] | None = None, progress=_say, force=False) -> ChunkSet:
    path = chunks_path(cfg)
    if path.exists() and not force:
        return ChunkSet.load(path)
    docs = docs if docs is not None else build_corpus(cfg, progress)
    cs = chunk_documents(docs, cfg.chunking)
    cs.save(path)
    progress(f"chunks ({cfg.chunking.strategy}): {chunk_stats(cs)}")
    return cs


# ---------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------
def index_path(cfg: RunConfig) -> Path:
    return cfg.path(cfg.index_dir) / f"{cfg.retrieval.method}_{cfg.index_key()}"


def build_index(cfg: RunConfig, progress=_say, force=False, embedder=None) -> tuple[ChunkSet, Retriever, dict]:
    """Build (or load) chunks and the retriever's index. Returns timings too."""
    t0 = time.perf_counter()
    docs = build_corpus(cfg, progress)
    t1 = time.perf_counter()
    cs = build_chunks(cfg, docs, progress)
    t2 = time.perf_counter()
    path = index_path(cfg)
    retriever = make_retriever(cfg.retrieval, embedder)
    if (path / "done.json").exists() and not force:
        retriever.load(path)
        progress(f"index: loaded {path.name}")
    else:
        if path.exists():
            shutil.rmtree(path)
        retriever.build([c.index_text for c in cs.chunks], progress)
        retriever.save(path)
        (path / "done.json").write_text(json.dumps({"chunks": len(cs.chunks), "config": cfg.model_dump(mode="json")}))
        progress(f"index: saved {path.name}")
    t3 = time.perf_counter()
    timings = {"corpus_s": round(t1 - t0, 2), "chunk_s": round(t2 - t1, 2), "index_s": round(t3 - t2, 2)}
    return cs, retriever, timings


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------
@dataclass
class Hit:
    rank: int
    score: float
    chunk: Chunk  # what matched (a child, for parent-child)
    returned: Chunk  # what is handed to the reader (the parent, for parent-child)


class Searcher:
    """Load once, query many times (the UI keeps one in its session)."""

    def __init__(self, cfg: RunConfig, progress=_say, embedder=None):
        self.cfg = cfg
        self.chunks, self.retriever, self.timings = build_index(cfg, progress, embedder=embedder)

    def search(self, query: str, k: int | None = None) -> list[Hit]:
        k = k or self.cfg.retrieval.top_k
        cs = self.chunks
        if not cs.parents:
            raw = self.retriever.search(query, k)
            return [Hit(r + 1, s, cs.chunks[i], cs.chunks[i]) for r, (i, s) in enumerate(raw)]
        # parent-child: fetch extra children, keep the best child per parent
        hits, seen = [], set()
        for i, s in self.retriever.search(query, k * 4):
            child = cs.chunks[i]
            if child.parent_id in seen:
                continue
            seen.add(child.parent_id)
            hits.append(Hit(len(hits) + 1, s, child, cs.resolve(child)))
            if len(hits) == k:
                break
        return hits

    def units(self) -> list[Chunk]:
        """The units a search can return (parents for parent-child)."""
        return list(self.chunks.parents.values()) if self.chunks.parents else self.chunks.chunks
