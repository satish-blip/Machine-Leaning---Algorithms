import bz2
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragkit.config import RunConfig  # noqa: E402

TOPICS = {
    "Golden Gate Bridge": ("The Golden Gate Bridge is a suspension bridge spanning the strait in California. "
                           "Construction began in 1933 and the bridge opened in 1937 after four years of work. "
                           "Its towers are painted international orange so ships can see them in fog."),
    "Photosynthesis": ("Photosynthesis is the process plants use to turn light into chemical energy. "
                       "Chlorophyll in the chloroplasts absorbs mostly red and blue light. "
                       "The process releases oxygen as a by-product of splitting water molecules."),
    "Mount Everest": ("Mount Everest is the highest mountain above sea level on Earth. "
                      "It lies in the Mahalangur range of the Himalayas on the border of Nepal and China. "
                      "Tenzing Norgay and Edmund Hillary first reached the summit in 1953."),
    "Python (programming language)": ("Python is a high-level programming language created by Guido van Rossum. "
                                      "It was first released in 1991 and emphasises readable code. "
                                      "Indentation is part of the syntax and defines code blocks."),
}


def wikitext(title, lead):
    filler = " ".join(f"Additional sentence number {i} about {title} gives more context for testing." for i in range(25))
    return (f"{{{{Infobox thing|name={title}}}}}\n'''{title}''' {lead}<ref>A citation</ref>\n\n"
            f"== History ==\n{filler}\n\n[[File:Example.jpg|thumb|A picture caption]]\n"
            f"== Details ==\nMore about [[{title}|the subject]] here. {filler}\n\n"
            f"== References ==\n* Some reference\n")


def page_xml(pid, title, text, ns=0, redirect=False):
    red = '<redirect title="X" />' if redirect else ""
    return (f"<page><title>{title}</title><ns>{ns}</ns><id>{pid}</id>{red}"
            f"<revision><text>{text}</text></revision></page>\n")


@pytest.fixture
def fake_dump(tmp_path):
    """A tiny multistream dump: 2 pages per bz2 stream, with an index file."""
    from xml.sax.saxutils import escape

    pages = []
    pid = 10
    for title, lead in TOPICS.items():
        pages.append((pid, title, escape(wikitext(title, lead)), 0, False))
        pid += 1
    pages.append((pid, "Golden Gate (redirect)", "#REDIRECT [[Golden Gate Bridge]]", 0, True)); pid += 1
    pages.append((pid, "Category:Bridges", "category page", 14, False)); pid += 1
    dump, index_lines, offset = b"", [], 0
    for i in range(0, len(pages), 2):
        group = pages[i:i + 2]
        stream = bz2.compress("".join(page_xml(*p) for p in group).encode())
        for p in group:
            index_lines.append(f"{offset}:{p[0]}:{p[1]}")
        dump += stream
        offset += len(stream)
    dump_path = tmp_path / "dump.xml.bz2"
    dump_path.write_bytes(dump)
    index_path = tmp_path / "index.txt.bz2"
    index_path.write_bytes(bz2.compress(("\n".join(index_lines) + "\n").encode()))
    return dump_path, index_path


@pytest.fixture
def cfg(tmp_path, fake_dump):
    dump_path, index_path = fake_dump
    c = RunConfig()
    c = c.with_overrides([
        "corpus.wiki.backend=local", f"corpus.wiki.dump_path={dump_path}",
        f"corpus.wiki.index_path={index_path}", "corpus.wiki.n_articles=4",
        "corpus.wiki.min_words=50", f"data_dir={tmp_path / 'data'}",
        f"index_dir={tmp_path / 'idx'}", f"runs_dir={tmp_path / 'runs'}",
        "chunking.size=60", "chunking.overlap=10", "chunking.child_size=20", "chunking.child_overlap=5",
        "eval.n_questions=20",
    ])
    return c


class FakeEmbedder:
    """Hashed bag of words: deterministic, no model download."""

    max_tokens = 512
    dim = 256

    def _vec(self, text):
        v = np.zeros(self.dim, dtype="float32")
        for w in text.lower().split():
            v[int(hashlib.md5(w.strip(".,").encode()).hexdigest(), 16) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts, show_progress=False):
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)[None, :]

    def count_truncated(self, texts):
        return 0


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
