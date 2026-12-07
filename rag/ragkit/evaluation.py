"""Retrieval-quality evaluation that is fair across chunkers.

Each test question carries its gold evidence as a character span in a source
document, not as a chunk id. A retrieved chunk is relevant when it overlaps
that span, so a 100-word chunker and a 500-word chunker are scored on the
same questions.

Metrics (k from cfg.eval.ks):
  hit@k        any of the top k overlaps the gold span
  recall@k     share of the gold span's characters covered by the top k
  precision@k  share of the top k's characters that are gold evidence
               (penalises chunks much larger than the evidence)
  mrr@10       1 / rank of the first relevant hit
  ndcg@10      binary relevance, ideal = all relevant units in the index
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from .config import RunConfig
from .documents import Document
from .pipeline import Searcher, _say, build_corpus

_SENT = re.compile(r"[^.!?\n]+[.!?]")


@dataclass
class Question:
    qid: str
    question: str
    doc_id: str
    start: int
    end: int
    source: str


# ---------------------------------------------------------------------------
# question sets
# ---------------------------------------------------------------------------
def questions_path(cfg: RunConfig) -> Path:
    e = cfg.eval
    tag = e.question_source + (f"_{e.ollama_model.replace(':', '-')}" if e.question_source == "ollama" else "")
    return cfg.path(cfg.data_dir) / "questions" / f"{cfg.corpus_key()}_{tag}_{e.n_questions}_{e.seed}.jsonl"


def _sentences(doc: Document, min_words=8, max_words=40):
    for m in _SENT.finditer(doc.text):
        n = len(m.group().split())
        if min_words <= n <= max_words:
            s = m.start() + (len(m.group()) - len(m.group().lstrip()))
            yield s, m.end()


def _probe_questions(docs: list[Document], n: int, seed: int) -> list[Question]:
    """Query = one sentence of a document; gold = that sentence. No LLM needed."""
    rng = random.Random(seed)
    pool = [(d, s, e) for d in docs for s, e in _sentences(d)]
    rng.shuffle(pool)
    return [Question(f"q{i}", d.text[s:e], d.doc_id, s, e, "probe") for i, (d, s, e) in enumerate(pool[:n])]


_QGEN_PROMPT = """You write test questions for a search engine.

Passage (from the Wikipedia article "{title}"):
\"\"\"{passage}\"\"\"

Write ONE question that this passage answers. Rules:
- A reader must be able to answer it from the passage alone.
- Paraphrase: do not copy phrases of 4 or more words from the passage.
- Name the subject explicitly (no "he", "it", "this article").
Reply with JSON only: {{"question": "...", "evidence": "<the exact sentence from the passage that answers it>"}}"""


def _ollama_questions(docs: list[Document], n: int, seed: int, model: str, url: str, progress) -> list[Question]:
    import requests

    rng = random.Random(seed)
    pool = [(d, s, e) for d in docs for s, e in _sentences(d)]
    rng.shuffle(pool)
    out: list[Question] = []
    for d, s, e in pool:
        if len(out) >= n:
            break
        # passage = the sampled sentence plus its neighbours, ~3 sentences
        prev = d.text.rfind(". ", max(0, s - 400), max(0, s - 2))
        ps = prev + 2 if prev != -1 else s
        nxt = d.text.find(". ", e, e + 400)
        pe = nxt + 1 if nxt != -1 else e
        passage = d.text[ps:pe]
        try:
            r = requests.post(f"{url}/api/generate", json={
                "model": model, "prompt": _QGEN_PROMPT.format(title=d.title, passage=passage),
                "format": "json", "stream": False, "options": {"temperature": 0.2, "seed": seed},
            }, timeout=180)
            r.raise_for_status()
            data = json.loads(r.json()["response"])
            q = str(data["question"]).strip()
        except Exception as exc:  # a bad generation should not stop the run
            progress(f"skipped one passage: {exc}")
            continue
        ev = str(data.get("evidence", "")).strip()
        at = d.text.find(ev, ps, pe) if ev else -1
        gs, ge = (at, at + len(ev)) if at != -1 else (ps, pe)
        out.append(Question(f"q{len(out)}", q, d.doc_id, gs, ge, f"ollama:{model}"))
        progress(f"[{len(out)}/{n}] {q}")
    return out


def _file_questions(path: Path, docs: list[Document]) -> list[Question]:
    """JSONL rows: {"question", "doc_id" or "title", "answer_text"} or explicit start/end."""
    by_id = {d.doc_id: d for d in docs}
    by_title = {d.title.lower(): d for d in docs}
    out = []
    for i, line in enumerate(open(path)):
        if not line.strip():
            continue
        row = json.loads(line)
        doc = by_id.get(row.get("doc_id", "")) or by_title.get(str(row.get("title", "")).lower())
        if doc is None:
            continue
        if "start" in row and "end" in row:
            s, e = int(row["start"]), int(row["end"])
        else:
            s = doc.text.find(row["answer_text"])
            if s == -1:
                continue
            e = s + len(row["answer_text"])
        out.append(Question(f"q{i}", row["question"], doc.doc_id, s, e, "file"))
    return out


def load_or_make_questions(cfg: RunConfig, docs: list[Document], progress=_say, force=False) -> list[Question]:
    path = questions_path(cfg)
    if path.exists() and not force:
        qs = [Question(**json.loads(l)) for l in open(path) if l.strip()]
        progress(f"questions: {len(qs)} (cached {path.name})")
        return qs
    e = cfg.eval
    if e.question_source == "probe":
        qs = _probe_questions(docs, e.n_questions, e.seed)
    elif e.question_source == "ollama":
        progress(f"writing {e.n_questions} questions with {e.ollama_model} via Ollama")
        qs = _ollama_questions(docs, e.n_questions, e.seed, e.ollama_model, e.ollama_url, progress)
    else:
        if not e.questions_file:
            raise ValueError("eval.questions_file is required for question_source=file")
        qs = _file_questions(cfg.path(e.questions_file), docs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for q in qs:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")
    progress(f"questions: {len(qs)} -> {path.name}")
    return qs


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def _overlap(a0, a1, b0, b1) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def _covered(spans: list[tuple[int, int]], s: int, e: int) -> int:
    """Characters of [s, e) covered by the union of spans."""
    clipped = sorted((max(a, s), min(b, e)) for a, b in spans if _overlap(a, b, s, e))
    total, cur_s, cur_e = 0, None, None
    for a, b in clipped:
        if cur_e is None or a > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = a, b
        else:
            cur_e = max(cur_e, b)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def score_question(q: Question, hits, units_for_doc, ks: list[int]) -> dict:
    """hits: list of (doc_id, start, end) best first."""
    rel = [d == q.doc_id and _overlap(s, e, q.start, q.end) > 0 for d, s, e in hits]
    gold_len = max(1, q.end - q.start)
    out = {}
    for k in ks:
        top = [(s, e) for (d, s, e) in hits[:k] if d == q.doc_id]
        out[f"hit@{k}"] = float(any(rel[:k]))
        out[f"recall@{k}"] = _covered(top, q.start, q.end) / gold_len
        retrieved_chars = sum(e - s for _, s, e in hits[:k]) or 1
        out[f"precision@{k}"] = _covered(top, q.start, q.end) / retrieved_chars
    first = next((i for i, r in enumerate(rel[:10]) if r), None)
    out["mrr@10"] = 0.0 if first is None else 1.0 / (first + 1)
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rel[:10]) if r)
    n_rel = sum(_overlap(u.start, u.end, q.start, q.end) > 0 for u in units_for_doc.get(q.doc_id, []))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, n_rel)))
    out["ndcg@10"] = dcg / idcg if idcg else 0.0
    return out


def evaluate(cfg: RunConfig, progress=_say, searcher: Searcher | None = None) -> dict:
    """Run the question set through the configured retriever and save a run record."""
    docs = build_corpus(cfg, progress)
    searcher = searcher or Searcher(cfg, progress)
    qs = load_or_make_questions(cfg, docs, progress)
    if not qs:
        raise RuntimeError("no test questions; check the question source settings")

    units_for_doc: dict[str, list] = {}
    for u in searcher.units():
        units_for_doc.setdefault(u.doc_id, []).append(u)

    k_max = max(max(cfg.eval.ks), 10)
    per_q, t0 = [], time.perf_counter()
    for i, q in enumerate(qs):
        hits = searcher.search(q.question, k_max)
        spans = [(h.returned.doc_id, h.returned.start, h.returned.end) for h in hits]
        m = score_question(q, spans, units_for_doc, cfg.eval.ks)
        m["qid"] = q.qid
        m["top1"] = hits[0].returned.chunk_id if hits else None
        per_q.append(m)
        if (i + 1) % 25 == 0 or i + 1 == len(qs):
            progress(f"evaluated {i + 1}/{len(qs)} questions")
    elapsed = time.perf_counter() - t0

    keys = [k for k in per_q[0] if k not in ("qid", "top1")]
    metrics = {k: round(sum(m[k] for m in per_q) / len(per_q), 4) for k in keys}
    metrics["ms_per_query"] = round(1000 * elapsed / len(qs), 2)

    from .chunking import chunk_stats

    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "label": f"{cfg.chunking.strategy} / {cfg.retrieval.method}"
                 + (f" / {cfg.retrieval.dense.model.split('/')[-1]}" if cfg.retrieval.method in ("dense", "hybrid") else ""),
        "n_questions": len(qs),
        "question_source": cfg.eval.question_source,
        "metrics": metrics,
        "chunks": chunk_stats(searcher.chunks),
        "timings": searcher.timings,
        "config": cfg.model_dump(mode="json"),
        "per_question": per_q,
    }
    runs = cfg.path(cfg.runs_dir)
    runs.mkdir(parents=True, exist_ok=True)
    name = f"{datetime.now():%Y%m%d-%H%M%S}_{cfg.chunking.strategy}_{cfg.retrieval.method}.json"
    (runs / name).write_text(json.dumps(record, indent=1))
    record["path"] = str(runs / name)
    progress("metrics: " + json.dumps(metrics))
    progress(f"run saved: {name}")
    return record


def load_runs(cfg: RunConfig) -> list[dict]:
    runs = []
    for p in sorted(cfg.path(cfg.runs_dir).glob("*.json"), reverse=True):
        try:
            r = json.loads(p.read_text())
            r["path"] = str(p)
            runs.append(r)
        except json.JSONDecodeError:
            continue
    return runs
