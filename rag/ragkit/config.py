"""Run configuration shared by the Streamlit UI and scripts/rag_check.py.

Every option the UI offers is a field here. A run is fully described by one
YAML file, so a UI run can be replayed from the terminal and give the same
result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

RAG_ROOT = Path(__file__).resolve().parents[1]


class WikiConfig(BaseModel):
    """Where Wikipedia articles come from and how many to sample."""

    # local: a multistream dump (+ its index) on disk.
    # remote: the same files on a mirror, read with HTTP range requests, so only
    #         the sampled articles are downloaded (plus the index, ~250 MB).
    # hf: a pre-processed Hugging Face dump (fallback; different date).
    backend: Literal["local", "remote", "hf"] = "remote"
    dump_date: str = "20211101"
    dump_path: str | None = None  # local *.xml.bz2 (multistream)
    index_path: str | None = None  # local *-multistream-index.txt.bz2
    mirror_url: str = "https://archive.org/download/enwiki-{date}"
    hf_dataset: str = "wikimedia/wikipedia"
    hf_config: str = "20231101.en"
    n_articles: int = Field(50, ge=1, le=100_000)
    seed: int = 42
    min_words: int = Field(200, ge=0)


class FilesConfig(BaseModel):
    """User-uploaded documents (PDF, TXT, MD)."""

    paths: list[str] = []


class CorpusConfig(BaseModel):
    source: Literal["wiki", "files"] = "wiki"
    name: str = "wiki_sample"
    wiki: WikiConfig = WikiConfig()
    files: FilesConfig = FilesConfig()


class ChunkingConfig(BaseModel):
    """All sizes are in words."""

    strategy: Literal["fixed", "section", "recursive", "parent_child"] = "fixed"
    size: int = Field(500, ge=10)
    overlap: int = Field(50, ge=0)
    # section-aware: one chunk per section; sections longer than `size` are
    # split with fixed windows; prefix each chunk with "Title > Section".
    add_heading_prefix: bool = True
    # recursive: separators tried in order until pieces fit in `size`.
    separators: list[str] = ["\n\n", "\n", ". ", " "]
    # parent-child (small-to-big): search small children, return the parent.
    child_size: int = Field(100, ge=5)
    child_overlap: int = Field(20, ge=0)

    @model_validator(mode="after")
    def _check_overlap(self) -> "ChunkingConfig":
        if self.overlap >= self.size:
            raise ValueError("overlap must be smaller than size")
        if self.child_overlap >= self.child_size:
            raise ValueError("child_overlap must be smaller than child_size")
        if self.strategy == "parent_child" and self.child_size >= self.size:
            raise ValueError("child_size must be smaller than the parent size")
        return self


class TfidfConfig(BaseModel):
    ngram_max: int = Field(1, ge=1, le=3)
    sublinear_tf: bool = True
    min_df: int = Field(1, ge=1)


class BM25Config(BaseModel):
    k1: float = 1.5
    b: float = 0.75
    variant: Literal["lucene", "robertson", "atire", "bm25l", "bm25+"] = "lucene"


class FaissConfig(BaseModel):
    index_type: Literal["hnsw", "flat"] = "hnsw"
    hnsw_m: int = Field(32, ge=4, le=128)
    ef_construction: int = Field(200, ge=8)
    ef_search: int = Field(64, ge=1)


class DenseConfig(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 32
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    faiss: FaissConfig = FaissConfig()


class HybridConfig(BaseModel):
    """Reciprocal rank fusion of BM25 and dense."""

    rrf_k: int = 60
    candidates: int = 50  # how many hits each retriever contributes


class RetrievalConfig(BaseModel):
    method: Literal["tfidf", "bm25", "dense", "hybrid"] = "bm25"
    top_k: int = Field(5, ge=1, le=100)
    tfidf: TfidfConfig = TfidfConfig()
    bm25: BM25Config = BM25Config()
    dense: DenseConfig = DenseConfig()
    hybrid: HybridConfig = HybridConfig()


class EvalConfig(BaseModel):
    # probe: a sentence taken from a chunk's text is the query (no LLM needed;
    #        favours lexical retrievers, use for quick checks).
    # ollama: a local LLM writes one paraphrased question per sampled passage.
    # file: your own JSONL of {"question", "doc_id", "answer_text"}.
    question_source: Literal["probe", "ollama", "file"] = "probe"
    n_questions: int = Field(100, ge=1)
    seed: int = 7
    ollama_model: str = "qwen2.5:7b"
    ollama_url: str = "http://localhost:11434"
    questions_file: str | None = None
    ks: list[int] = [1, 3, 5, 10]


class RunConfig(BaseModel):
    corpus: CorpusConfig = CorpusConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    eval: EvalConfig = EvalConfig()
    data_dir: str = "data"
    index_dir: str = "indexes"
    runs_dir: str = "runs"

    # ---- persistence -------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        with open(path) as f:
            return cls.model_validate(yaml.safe_load(f) or {})

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False))
        return path

    def with_overrides(self, overrides: list[str]) -> "RunConfig":
        """Apply CLI overrides like ``retrieval.method=dense``."""
        data = self.model_dump(mode="json")
        for item in overrides:
            key, _, raw = item.partition("=")
            if not _:
                raise ValueError(f"override must look like a.b=value, got {item!r}")
            node = data
            parts = key.split(".")
            for p in parts[:-1]:
                node = node[p]
            node[parts[-1]] = yaml.safe_load(raw)
        return RunConfig.model_validate(data)

    # ---- paths and cache keys ------------------------------------------
    def path(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else RAG_ROOT / p

    def corpus_key(self) -> str:
        return _digest(self.corpus.model_dump(mode="json"))

    def chunks_key(self) -> str:
        return _digest([self.corpus.model_dump(mode="json"), self.chunking.model_dump(mode="json")])

    def index_key(self) -> str:
        r = self.retrieval
        params = {"method": r.method}
        if r.method in ("tfidf",):
            params["tfidf"] = r.tfidf.model_dump()
        if r.method in ("bm25", "hybrid"):
            params["bm25"] = r.bm25.model_dump()
        if r.method in ("dense", "hybrid"):
            # ef_search is a search-time knob: changing it must not rebuild the index.
            params["dense"] = r.dense.model_dump(
                exclude={"batch_size": True, "device": True, "faiss": {"ef_search"}}
            )
        return _digest([self.chunks_key(), params])


def _digest(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]
