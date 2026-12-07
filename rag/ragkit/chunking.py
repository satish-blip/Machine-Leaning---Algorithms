"""Chunking strategies. All sizes are in words.

Every chunk keeps its character span in the source document (``start``,
``end``). Evaluation uses those spans, so chunkers of different sizes are
scored on the same questions.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import ChunkingConfig
from .documents import Document

_WORD = re.compile(r"\S+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    start: int
    end: int
    text: str
    index_text: str = ""  # what retrievers see; defaults to text
    parent_id: str | None = None  # parent-child: the parent this child returns

    def __post_init__(self):
        if not self.index_text:
            self.index_text = self.text

    @property
    def n_words(self) -> int:
        return len(self.text.split())


@dataclass
class ChunkSet:
    chunks: list[Chunk]  # what gets indexed
    parents: dict[str, Chunk] = field(default_factory=dict)  # parent-child only

    def resolve(self, chunk: Chunk) -> Chunk:
        """The text to hand back for a hit: the parent for a child, else itself."""
        return self.parents.get(chunk.parent_id, chunk) if chunk.parent_id else chunk

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for c in self.chunks:
                f.write(json.dumps({"kind": "chunk", **asdict(c)}, ensure_ascii=False) + "\n")
            for c in self.parents.values():
                f.write(json.dumps({"kind": "parent", **asdict(c)}, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: Path) -> "ChunkSet":
        chunks, parents = [], {}
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                kind = d.pop("kind")
                c = Chunk(**d)
                if kind == "parent":
                    parents[c.chunk_id] = c
                else:
                    chunks.append(c)
        return cls(chunks, parents)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _word_spans(text: str, lo: int = 0, hi: int | None = None) -> list[tuple[int, int]]:
    hi = len(text) if hi is None else hi
    return [(m.start() + lo, m.end() + lo) for m in _WORD.finditer(text[lo:hi])]


def _windows(spans: list[tuple[int, int]], size: int, overlap: int) -> list[tuple[int, int]]:
    """Character ranges of fixed word windows over ``spans``."""
    if not spans:
        return []
    step = size - overlap
    out = []
    for i in range(0, len(spans), step):
        window = spans[i:i + size]
        out.append((window[0][0], window[-1][1]))
        if i + size >= len(spans):
            break
    return out


def _section_at(doc: Document, pos: int) -> str:
    for s in doc.sections:
        if s.start <= pos < s.end:
            return s.heading
    return doc.sections[-1].heading if doc.sections else ""


def _make(doc: Document, n: int, start: int, end: int, *, section=None, prefix=False, tag="c", parent_id=None) -> Chunk:
    section = section if section is not None else _section_at(doc, start)
    text = doc.text[start:end]
    index_text = f"{doc.title} > {section}\n{text}" if prefix else text
    return Chunk(f"{doc.doc_id}#{tag}{n}", doc.doc_id, doc.title, section, start, end, text, index_text, parent_id)


# ---------------------------------------------------------------------------
# strategies
# ---------------------------------------------------------------------------
def fixed_chunks(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """Fixed windows of ``size`` words that overlap by ``overlap`` words."""
    return [_make(doc, i, s, e) for i, (s, e) in enumerate(_windows(_word_spans(doc.text), size, overlap))]


def section_chunks(doc: Document, size: int, overlap: int, prefix: bool) -> list[Chunk]:
    """One chunk per section; long sections fall back to fixed windows inside the section."""
    out = []
    sections = doc.sections or []
    if not sections:
        return fixed_chunks(doc, size, overlap)
    for sec in sections:
        for s, e in _windows(_word_spans(doc.text, sec.start, sec.end), size, overlap):
            out.append(_make(doc, len(out), s, e, section=sec.heading, prefix=prefix))
    return out


def _split_recursive(text: str, start: int, end: int, size: int, seps: list[str]) -> list[tuple[int, int]]:
    if len(text[start:end].split()) <= size:
        return [(start, end)]
    if not seps:
        return _windows(_word_spans(text, start, end), size, 0)
    sep, rest = seps[0], seps[1:]
    pieces, pos = [], start
    while pos < end:
        cut = text.find(sep, pos, end)
        nxt = end if cut == -1 else cut + len(sep)
        if text[pos:nxt].strip():
            pieces.append((pos, nxt))
        pos = nxt
    if len(pieces) <= 1:
        return _split_recursive(text, start, end, size, rest)
    out = []
    for s, e in pieces:
        out.extend(_split_recursive(text, s, e, size, rest))
    return out


def recursive_chunks(doc: Document, size: int, overlap: int, separators: list[str]) -> list[Chunk]:
    """Split on paragraphs, then lines, sentences, words, until pieces fit;
    then merge neighbouring pieces up to ``size`` words, carrying up to
    ``overlap`` words of trailing pieces into the next chunk."""
    pieces = _split_recursive(doc.text, 0, len(doc.text), size, list(separators))
    words = [len(doc.text[s:e].split()) for s, e in pieces]
    out, cur = [], []  # cur: indices into pieces
    for i, w in enumerate(words):
        if cur and sum(words[j] for j in cur) + w > size:
            out.append((pieces[cur[0]][0], pieces[cur[-1]][1]))
            carry, total = [], 0
            for j in reversed(cur):
                if total + words[j] > overlap:
                    break
                carry.insert(0, j)
                total += words[j]
            cur = carry if total + w <= size else []
        cur.append(i)
    if cur:
        out.append((pieces[cur[0]][0], pieces[cur[-1]][1]))
    chunks = []
    for s, e in out:
        # trim whitespace so spans start and end on text
        while s < e and doc.text[s].isspace():
            s += 1
        while e > s and doc.text[e - 1].isspace():
            e -= 1
        chunks.append(_make(doc, len(chunks), s, e))
    return chunks


def parent_child_chunks(doc: Document, cfg: ChunkingConfig) -> tuple[list[Chunk], list[Chunk]]:
    """Small-to-big: parents are ``size``-word windows; each is cut into
    ``child_size``-word children. Children are indexed, parents returned."""
    parents, children = [], []
    for pi, (ps, pe) in enumerate(_windows(_word_spans(doc.text), cfg.size, cfg.overlap)):
        parent = _make(doc, pi, ps, pe, tag="p")
        parents.append(parent)
        for s, e in _windows(_word_spans(doc.text, ps, pe), cfg.child_size, cfg.child_overlap):
            children.append(_make(doc, len(children), s, e, tag="c", parent_id=parent.chunk_id))
    return parents, children


def chunk_documents(docs: list[Document], cfg: ChunkingConfig) -> ChunkSet:
    chunks: list[Chunk] = []
    parents: dict[str, Chunk] = {}
    for doc in docs:
        if cfg.strategy == "fixed":
            chunks += fixed_chunks(doc, cfg.size, cfg.overlap)
        elif cfg.strategy == "section":
            chunks += section_chunks(doc, cfg.size, cfg.overlap, cfg.add_heading_prefix)
        elif cfg.strategy == "recursive":
            chunks += recursive_chunks(doc, cfg.size, cfg.overlap, cfg.separators)
        elif cfg.strategy == "parent_child":
            ps, cs = parent_child_chunks(doc, cfg)
            parents.update({p.chunk_id: p for p in ps})
            chunks += cs
        else:  # pragma: no cover - guarded by the config Literal
            raise ValueError(cfg.strategy)
    return ChunkSet(chunks, parents)


def chunk_stats(cs: ChunkSet) -> dict:
    import statistics

    n = [c.n_words for c in cs.chunks] or [0]
    out = {
        "chunks": len(cs.chunks),
        "words_mean": round(statistics.mean(n), 1),
        "words_min": min(n),
        "words_max": max(n),
    }
    if cs.parents:
        out["parents"] = len(cs.parents)
    return out
