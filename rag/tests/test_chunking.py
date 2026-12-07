import pytest

from ragkit.chunking import chunk_documents, ChunkSet
from ragkit.config import ChunkingConfig
from ragkit.documents import Document


def doc():
    intro = " ".join(f"intro{i}" for i in range(30))
    hist = "\n\n".join(" ".join(f"h{p}w{i}." for i in range(40)) for p in range(3))
    return Document.from_sections("d1", "Doc", [("Introduction", intro), ("History", hist)])


@pytest.mark.parametrize("strategy", ["fixed", "section", "recursive", "parent_child"])
def test_spans_match_text(strategy):
    d = doc()
    cs = chunk_documents([d], ChunkingConfig(strategy=strategy, size=50, overlap=10, child_size=15, child_overlap=3))
    assert cs.chunks
    for c in list(cs.chunks) + list(cs.parents.values()):
        assert d.text[c.start:c.end] == c.text
        assert c.n_words <= 50


def test_fixed_overlap():
    d = doc()
    cs = chunk_documents([d], ChunkingConfig(strategy="fixed", size=50, overlap=10))
    a, b = cs.chunks[0].text.split(), cs.chunks[1].text.split()
    assert a[-10:] == b[:10]


def test_section_chunks_stay_in_sections():
    d = doc()
    cs = chunk_documents([d], ChunkingConfig(strategy="section", size=500, overlap=50))
    assert [c.section for c in cs.chunks] == ["Introduction", "History"]
    assert cs.chunks[1].index_text.startswith("Doc > History\n")


def test_recursive_prefers_paragraphs():
    d = doc()
    cs = chunk_documents([d], ChunkingConfig(strategy="recursive", size=45, overlap=0))
    hist = [c for c in cs.chunks if c.section == "History"]
    assert all(c.text.startswith("h") and c.text.split()[0].endswith("w0.") for c in hist)


def test_parent_child_roundtrip(tmp_path):
    d = doc()
    cs = chunk_documents([d], ChunkingConfig(strategy="parent_child", size=50, overlap=0, child_size=10, child_overlap=0))
    assert cs.parents and all(c.parent_id in cs.parents for c in cs.chunks)
    for c in cs.chunks:
        p = cs.resolve(c)
        assert p.start <= c.start and c.end <= p.end
    cs.save(tmp_path / "c.jsonl")
    back = ChunkSet.load(tmp_path / "c.jsonl")
    assert len(back.chunks) == len(cs.chunks) and back.parents.keys() == cs.parents.keys()


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        ChunkingConfig(size=50, overlap=50)
