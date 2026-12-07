import pytest

from ragkit.config import RetrievalConfig
from ragkit.retrievers import make_retriever

TEXTS = [
    "The Golden Gate Bridge opened in 1937 in San Francisco.",
    "Photosynthesis turns light into chemical energy in plants.",
    "Mount Everest is the highest mountain on Earth.",
    "Python is a programming language created by Guido van Rossum.",
]


@pytest.mark.parametrize("method", ["tfidf", "bm25", "dense", "hybrid"])
@pytest.mark.parametrize("index_type", ["flat", "hnsw"])
def test_finds_right_text_and_survives_save(method, index_type, fake_embedder, tmp_path):
    if method in ("tfidf", "bm25") and index_type == "hnsw":
        pytest.skip("index type only matters for dense")
    cfg = RetrievalConfig(method=method)
    cfg.dense.faiss.index_type = index_type
    r = make_retriever(cfg, fake_embedder)
    r.build(TEXTS, progress=lambda m: None)
    assert r.search("highest mountain Everest", 2)[0][0] == 2
    r.save(tmp_path)
    r2 = make_retriever(cfg, fake_embedder).load(tmp_path)
    assert r2.search("Guido programming language", 1)[0][0] == 3
    assert len(r2.search("bridge", 10)) <= len(TEXTS)
