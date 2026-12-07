"""Local sentence-embedding models.

Models are downloaded once from Hugging Face (scripts/download_assets.py) and
loaded from the local cache afterwards; set HF_HUB_OFFLINE=1 to guarantee no
network access at run time.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class EmbeddingModel:
    name: str
    dim: int
    max_tokens: int  # longer inputs are truncated by the model
    query_prefix: str = ""
    passage_prefix: str = ""
    note: str = ""


_BGE_Q = "Represent this sentence for searching relevant passages: "

MODELS: dict[str, EmbeddingModel] = {m.name: m for m in [
    EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2", 384, 256, note="fastest, 22M params"),
    EmbeddingModel("sentence-transformers/multi-qa-MiniLM-L6-cos-v1", 384, 512, note="MiniLM tuned for QA search"),
    EmbeddingModel("BAAI/bge-small-en-v1.5", 384, 512, _BGE_Q, note="strong small default, 33M params"),
    EmbeddingModel("BAAI/bge-base-en-v1.5", 768, 512, _BGE_Q, note="better, about 3x slower than small"),
    EmbeddingModel("intfloat/e5-small-v2", 384, 512, "query: ", "passage: ", note="needs query/passage prefixes"),
    EmbeddingModel("intfloat/e5-base-v2", 768, 512, "query: ", "passage: ", note="the retriever FlashRAG uses"),
    EmbeddingModel("thenlper/gte-small", 384, 512, note="small, strong on BEIR"),
    EmbeddingModel("sentence-transformers/all-mpnet-base-v2", 768, 384, note="good general-purpose base model"),
]}


def model_info(name: str) -> EmbeddingModel:
    """Known models carry their prefixes; any other sentence-transformers model works without them."""
    return MODELS.get(name, EmbeddingModel(name, 0, 512, note="custom model"))


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=4)
def _load(name: str, device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device=device)


class Embedder:
    def __init__(self, name: str, device: str = "auto", batch_size: int = 32):
        self.info = model_info(name)
        self.model = _load(name, pick_device(device))
        self.batch_size = batch_size

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    @property
    def max_tokens(self) -> int:
        return int(self.model.max_seq_length)

    def _encode(self, texts: list[str], show_progress: bool) -> np.ndarray:
        vecs = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=show_progress, convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype="float32")

    def embed_passages(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        return self._encode([self.info.passage_prefix + t for t in texts], show_progress)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self.info.query_prefix + text], False)

    def count_truncated(self, texts: list[str]) -> int:
        """How many passages are longer than the model reads (the rest is ignored)."""
        tok = self.model.tokenizer
        limit = self.max_tokens
        return sum(len(tok(t, add_special_tokens=True)["input_ids"]) > limit for t in texts)
