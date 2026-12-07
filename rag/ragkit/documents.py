"""Document model and loaders for user files."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Section:
    heading: str
    start: int  # character offsets into Document.text
    end: int


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    sections: list[Section] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_sections(cls, doc_id: str, title: str, parts: list[tuple[str, str]], meta=None) -> "Document":
        """Build a document from (heading, body) pairs, recording each section's span."""
        text, sections = "", []
        for heading, body in parts:
            body = body.strip()
            if not body:
                continue
            if text:
                text += "\n\n"
            start = len(text)
            text += body
            sections.append(Section(heading, start, len(text)))
        return cls(doc_id, title, text, sections, meta or {})

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "Document":
        d = json.loads(line)
        d["sections"] = [Section(**s) for s in d.get("sections", [])]
        return cls(**d)

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def save_documents(docs: list[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for d in docs:
            f.write(d.to_json() + "\n")


def load_documents(path: Path) -> list[Document]:
    with open(path) as f:
        return [Document.from_json(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# user files
# ---------------------------------------------------------------------------
def load_file(path: str | Path) -> Document:
    """Load a PDF, TXT or MD file. Markdown headings become sections."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        parts = [(f"Page {i + 1}", page.extract_text() or "") for i, page in enumerate(reader.pages)]
        return Document.from_sections(path.stem, path.stem, parts, {"path": str(path)})

    raw = path.read_text(errors="ignore")
    if suffix in (".md", ".markdown"):
        parts, heading, buf = [], "Introduction", []
        for line in raw.splitlines():
            if line.lstrip().startswith("#"):
                parts.append((heading, "\n".join(buf)))
                heading, buf = line.lstrip("# ").strip() or heading, []
            else:
                buf.append(line)
        parts.append((heading, "\n".join(buf)))
        return Document.from_sections(path.stem, path.stem, parts, {"path": str(path)})
    return Document.from_sections(path.stem, path.stem, [("Text", raw)], {"path": str(path)})
