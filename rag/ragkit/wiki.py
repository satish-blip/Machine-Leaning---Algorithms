"""Random samples of English Wikipedia from a dated dump (default 2021-11-01).

Wikipedia publishes a *multistream* dump: the articles file is a chain of
independent bz2 streams of 100 pages each, plus an index file whose lines read
``byte_offset:page_id:title``. With the index we can jump straight to the
stream that holds any article, so a random sample needs only the index and
the few streams that contain the sampled pages. Over HTTP this uses range
requests, so the 20+ GB articles file is never downloaded in full.

Backends
--------
local   dump + index already on disk.
remote  dump + index on a mirror (default: archive.org). The index (~250 MB)
        is downloaded once and cached; article streams are range-requested.
hf      a pre-processed Hugging Face copy. Fallback only: different date,
        and section headings are not kept.
"""
from __future__ import annotations

import bisect
import bz2
import logging
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Iterator

from .config import WikiConfig
from .documents import Document

log = logging.getLogger(__name__)

# Titles in these namespaces are not articles.
_NON_ARTICLE = (
    "Wikipedia:", "WP:", "File:", "Image:", "Category:", "Template:", "Portal:",
    "Draft:", "Module:", "MediaWiki:", "Help:", "TimedText:", "Book:",
    "Special:", "User:", "Talk:",
)
_SKIP_SECTIONS = {
    "references", "external links", "see also", "further reading", "notes",
    "bibliography", "sources", "footnotes", "citations", "notes and references",
}
_HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.M)


def dump_names(date: str) -> tuple[str, str]:
    base = f"enwiki-{date}-pages-articles-multistream"
    return f"{base}.xml.bz2", f"{base}-index.txt.bz2"


# ---------------------------------------------------------------------------
# byte sources: local file or HTTP range requests
# ---------------------------------------------------------------------------
class _LocalBytes:
    def __init__(self, path: Path):
        self.path = path
        self.size = path.stat().st_size

    def read(self, start: int, end: int) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(start)
            return f.read(end - start)


class _RemoteBytes:
    def __init__(self, url: str):
        import requests

        self.url = url
        self.session = requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=60)
        head.raise_for_status()
        self.url = head.url  # follow archive.org redirects once
        if head.headers.get("Accept-Ranges", "bytes") == "none":
            raise RuntimeError(f"{url} does not support range requests")
        self.size = int(head.headers["Content-Length"])

    def read(self, start: int, end: int) -> bytes:
        r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
        r.raise_for_status()
        if r.status_code != 206:
            raise RuntimeError("mirror ignored the range request")
        return r.content


def _download(url: str, dest: Path, progress: Callable[[str], None]) -> Path:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done, next_report = 0, 0
        with open(tmp, "wb") as f:
            for block in r.iter_content(1 << 20):
                f.write(block)
                done += len(block)
                if done >= next_report:
                    pct = f"{100 * done / total:.0f}%" if total else f"{done >> 20} MB"
                    progress(f"downloading {dest.name}: {pct}")
                    next_report = done + (25 << 20)
    tmp.rename(dest)
    return dest


# ---------------------------------------------------------------------------
# index sampling
# ---------------------------------------------------------------------------
def sample_index(index_path: Path, k: int, seed: int) -> tuple[list[tuple[int, int, str]], list[int]]:
    """Reservoir-sample ``k`` article entries (offset, page_id, title) from the index.

    One pass over ~21M lines, O(k) memory, reproducible for a given seed. Also
    returns the sorted list of distinct stream offsets (~210K), which tells
    where each stream ends.
    """
    rng = random.Random(seed)
    reservoir: list[tuple[int, int, str]] = []
    stream_starts: list[int] = []
    seen = 0
    with bz2.open(index_path, "rt", encoding="utf-8") as f:
        for line in f:
            offset, page_id, title = line.rstrip("\n").split(":", 2)
            off = int(offset)
            if not stream_starts or stream_starts[-1] != off:
                stream_starts.append(off)
            if title.startswith(_NON_ARTICLE) or title.endswith("(disambiguation)"):
                continue
            seen += 1
            item = (off, int(page_id), title)
            if len(reservoir) < k:
                reservoir.append(item)
            else:
                j = rng.randrange(seen)
                if j < k:
                    reservoir[j] = item
    rng.shuffle(reservoir)
    return reservoir, stream_starts


def stream_end(stream_starts: list[int], offset: int, total_size: int) -> int:
    i = bisect.bisect_right(stream_starts, offset)
    return stream_starts[i] if i < len(stream_starts) else total_size


def _pages_in_stream(raw: bytes) -> Iterator[ET.Element]:
    xml = bz2.decompress(raw).decode("utf-8", errors="ignore")
    root = ET.fromstring(f"<pages>{xml}</pages>")
    yield from root.iter("page")


# ---------------------------------------------------------------------------
# wikitext -> clean sections
# ---------------------------------------------------------------------------
def _strip(wikitext: str) -> str:
    import mwparserfromhell

    text = re.sub(r"<ref[^>]*/>", "", wikitext)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"\{\|.*?\|\}", "", text, flags=re.S)  # tables
    code = mwparserfromhell.parse(text)
    for link in code.filter_wikilinks():
        if str(link.title).strip().lower().startswith(("file:", "image:", "category:")):
            try:
                code.remove(link)
            except ValueError:
                pass
    out = code.strip_code(normalize=True, collapse=True)
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def wikitext_to_sections(title: str, wikitext: str) -> list[tuple[str, str]]:
    parts: list[tuple[str, str]] = []
    pos, heading = 0, "Introduction"
    for m in _HEADING.finditer(wikitext):
        parts.append((heading, wikitext[pos:m.start()]))
        heading, pos = m.group(2).strip("= ").strip(), m.end()
    parts.append((heading, wikitext[pos:]))
    clean = []
    for h, body in parts:
        if h.lower() in _SKIP_SECTIONS:
            continue
        body = _strip(body)
        if body:
            clean.append((_strip(h) or h, body))
    return clean


def page_to_document(page: ET.Element, date: str) -> Document | None:
    if page.findtext("ns") != "0" or page.find("redirect") is not None:
        return None
    title = page.findtext("title") or ""
    text = page.findtext("revision/text") or ""
    if not text or text.lstrip().lower().startswith("#redirect"):
        return None
    if re.search(r"\{\{\s*(disambiguation|disambig|dab)\b", text, re.I):
        return None
    sections = wikitext_to_sections(title, text)
    page_id = page.findtext("id")
    return Document.from_sections(
        f"wiki:{page_id}", title, sections,
        {"source": f"enwiki-{date}", "page_id": int(page_id), "url": f"https://en.wikipedia.org/?curid={page_id}"},
    )


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------
def sample_articles(cfg: WikiConfig, cache_dir: Path, progress: Callable[[str], None] = log.info) -> list[Document]:
    """Return ``cfg.n_articles`` random articles of at least ``cfg.min_words`` words."""
    if cfg.backend == "hf":
        return _sample_hf(cfg, progress)

    dump_name, index_name = dump_names(cfg.dump_date)
    if cfg.backend == "local":
        if not (cfg.dump_path and cfg.index_path):
            raise ValueError("backend 'local' needs wiki.dump_path and wiki.index_path")
        index_path, source = Path(cfg.index_path), _LocalBytes(Path(cfg.dump_path))
    else:
        base = cfg.mirror_url.format(date=cfg.dump_date).rstrip("/")
        index_path = cache_dir / index_name
        if not index_path.exists():
            progress(f"fetching index {base}/{index_name} (one time, ~250 MB)")
            _download(f"{base}/{index_name}", index_path, progress)
        source = _RemoteBytes(f"{base}/{dump_name}")

    # Oversample: some picks turn out to be redirects, stubs or list pages.
    want = cfg.n_articles
    progress(f"sampling candidates from index (seed {cfg.seed})")
    candidates, stream_starts = sample_index(index_path, max(want * 4, want + 20), cfg.seed)

    docs: list[Document] = []
    stream_cache: dict[int, dict[int, ET.Element]] = {}
    for offset, page_id, title in candidates:
        if len(docs) >= want:
            break
        if offset not in stream_cache:
            raw = source.read(offset, stream_end(stream_starts, offset, source.size))
            stream_cache[offset] = {int(p.findtext("id")): p for p in _pages_in_stream(raw)}
        page = stream_cache[offset].get(page_id)
        doc = page_to_document(page, cfg.dump_date) if page is not None else None
        if doc is None or doc.n_words < cfg.min_words:
            continue
        docs.append(doc)
        progress(f"[{len(docs)}/{want}] {title} ({doc.n_words} words)")
    if len(docs) < want:
        progress(f"only {len(docs)} articles passed the filters; lower min_words for more")
    return docs


def _sample_hf(cfg: WikiConfig, progress) -> list[Document]:
    from datasets import load_dataset

    progress(f"streaming {cfg.hf_dataset} {cfg.hf_config} (fallback; not the {cfg.dump_date} dump)")
    ds = load_dataset(cfg.hf_dataset, cfg.hf_config, split="train", streaming=True)
    ds = ds.shuffle(seed=cfg.seed, buffer_size=10_000)
    docs = []
    for row in ds:
        if len(docs) >= cfg.n_articles:
            break
        if len(row["text"].split()) < cfg.min_words:
            continue
        docs.append(Document.from_sections(
            f"wiki:{row['id']}", row["title"], [("Text", row["text"])],
            {"source": f"{cfg.hf_dataset}:{cfg.hf_config}", "url": row.get("url")},
        ))
        progress(f"[{len(docs)}/{cfg.n_articles}] {row['title']}")
    return docs
