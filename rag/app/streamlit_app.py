"""Offline RAG workbench (retrieval stage).

    streamlit run app/streamlit_app.py

The sidebar holds every option of a run (it *is* a RunConfig). Run buttons
start scripts/rag_check.py on the saved config as a background job; Search
calls the same ragkit code in-process.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import jobs  # noqa: E402
from ragkit import pipeline  # noqa: E402
from ragkit.config import RunConfig  # noqa: E402
from ragkit.embeddings import MODELS  # noqa: E402

st.set_page_config(page_title="Offline RAG workbench", layout="wide")
DEFAULT_CONFIG = Path(os.environ.get("RAG_CONFIG", ROOT / "configs" / "default.yaml"))


# ---------------------------------------------------------------------------
# config <-> widget state. Widget keys are dotted config paths.
# ---------------------------------------------------------------------------
def flatten(d: dict, prefix="") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def unflatten(flat: dict) -> dict:
    out: dict = {}
    for k, v in flat.items():
        node = out
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return out


def load_into_state(cfg: RunConfig) -> None:
    for k, v in flatten(cfg.model_dump(mode="json")).items():
        st.session_state["cfg." + k] = v


if "cfg_loaded" not in st.session_state:
    load_into_state(RunConfig.load(DEFAULT_CONFIG) if DEFAULT_CONFIG.exists() else RunConfig())
    st.session_state.cfg_loaded = True
    st.session_state.jobs = []
else:
    # Streamlit drops the state of widgets that are not drawn in a run (e.g. the
    # Wikipedia fields while "My files" is selected). Re-assigning keeps them.
    for _k in [k for k in st.session_state if isinstance(k, str) and k.startswith("cfg.")]:
        st.session_state[_k] = st.session_state[_k]


def current_config() -> RunConfig:
    flat = {k[4:]: v for k, v in st.session_state.items() if isinstance(k, str) and k.startswith("cfg.")}
    return RunConfig.model_validate(unflatten(flat))


def rel(p: Path) -> str:
    """Path shown relative to rag/ when it lives there."""
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def K(path: str) -> str:
    return "cfg." + path


# ---------------------------------------------------------------------------
# sidebar: every option of a run
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Run settings")

    with st.expander("Config file", expanded=False):
        cfg_files = sorted(p.name for p in (ROOT / "configs").glob("*.yaml"))
        pick = st.selectbox("Load", cfg_files, index=cfg_files.index("default.yaml") if "default.yaml" in cfg_files else 0)
        if st.button("Load config"):
            load_into_state(RunConfig.load(ROOT / "configs" / pick))
            st.rerun()
        save_name = st.text_input("Save as", "my_run.yaml")
        if st.button("Save config"):
            try:
                p = current_config().save(ROOT / "configs" / save_name)
                st.success(f"saved configs/{p.name}")
            except Exception as e:
                st.error(str(e))

    st.subheader("1 · Corpus")
    st.radio("Source", ["wiki", "files"], key=K("corpus.source"), horizontal=True,
             format_func={"wiki": "Wikipedia sample", "files": "My files"}.get)
    st.text_input("Corpus name", key=K("corpus.name"))
    if st.session_state[K("corpus.source")] == "wiki":
        st.number_input("Number of articles", 1, 100_000, step=10, key=K("corpus.wiki.n_articles"))
        c1, c2 = st.columns(2)
        c1.number_input("Seed", 0, 10**9, key=K("corpus.wiki.seed"))
        c2.number_input("Min words", 0, 10_000, step=50, key=K("corpus.wiki.min_words"))
        with st.expander("Dump source"):
            st.selectbox("Backend", ["remote", "local", "hf"], key=K("corpus.wiki.backend"),
                         help="remote: mirror + range requests (only sampled articles are downloaded). "
                              "local: dump files on disk. hf: Hugging Face copy (different date).")
            st.text_input("Dump date", key=K("corpus.wiki.dump_date"))
            st.text_input("Mirror URL", key=K("corpus.wiki.mirror_url"))
            st.text_input("Local dump (.xml.bz2)", key=K("corpus.wiki.dump_path"))
            st.text_input("Local index (.txt.bz2)", key=K("corpus.wiki.index_path"))
            st.text_input("HF config (backend hf)", key=K("corpus.wiki.hf_config"))
    else:
        ups = st.file_uploader("Upload PDF, TXT or MD", type=["pdf", "txt", "md"], accept_multiple_files=True)
        if ups:
            up_dir = ROOT / "data" / "uploads"
            up_dir.mkdir(parents=True, exist_ok=True)
            paths = set(st.session_state[K("corpus.files.paths")] or [])
            for f in ups:
                (up_dir / f.name).write_bytes(f.getbuffer())
                paths.add(f"data/uploads/{f.name}")
            st.session_state[K("corpus.files.paths")] = sorted(paths)
        st.caption("\n".join(st.session_state[K("corpus.files.paths")] or ["no files yet"]))

    st.subheader("2 · Chunking")
    strategy = st.selectbox("Strategy", ["fixed", "section", "recursive", "parent_child"], key=K("chunking.strategy"),
                            format_func={"fixed": "Fixed words + overlap", "section": "Section-aware",
                                         "recursive": "Recursive splitting",
                                         "parent_child": "Parent-child (small-to-big)"}.get)
    size_label = "Parent size (words)" if strategy == "parent_child" else "Chunk size (words)"
    st.number_input(size_label, 10, 5000, step=25, key=K("chunking.size"))
    st.number_input("Overlap (words)", 0, 4999, step=10, key=K("chunking.overlap"))
    if strategy == "section":
        st.checkbox("Prefix 'Title > Section' for indexing", key=K("chunking.add_heading_prefix"))
    if strategy == "recursive":
        seps = st.text_input("Separators (JSON list, tried in order)",
                             json.dumps(st.session_state[K("chunking.separators")]))
        try:
            st.session_state[K("chunking.separators")] = json.loads(seps)
        except json.JSONDecodeError:
            st.warning("separators must be a JSON list")
    if strategy == "parent_child":
        st.number_input("Child size (words)", 5, 2000, step=10, key=K("chunking.child_size"))
        st.number_input("Child overlap (words)", 0, 1999, step=5, key=K("chunking.child_overlap"))

    st.subheader("3 · Retrieval")
    method = st.selectbox("Method", ["tfidf", "bm25", "dense", "hybrid"], key=K("retrieval.method"),
                          format_func={"tfidf": "TF-IDF", "bm25": "BM25", "dense": "Dense (FAISS)",
                                       "hybrid": "Hybrid (BM25 + dense, RRF)"}.get)
    st.slider("Top k", 1, 50, key=K("retrieval.top_k"))
    if method == "tfidf":
        st.slider("Max n-gram", 1, 3, key=K("retrieval.tfidf.ngram_max"))
        st.checkbox("Sublinear TF", key=K("retrieval.tfidf.sublinear_tf"))
    if method in ("bm25", "hybrid"):
        c1, c2 = st.columns(2)
        c1.number_input("BM25 k1", 0.0, 5.0, step=0.1, key=K("retrieval.bm25.k1"))
        c2.number_input("BM25 b", 0.0, 1.0, step=0.05, key=K("retrieval.bm25.b"))
        st.selectbox("BM25 variant", ["lucene", "robertson", "atire", "bm25l", "bm25+"], key=K("retrieval.bm25.variant"))
    if method in ("dense", "hybrid"):
        custom = st.text_input("Add any sentence-transformers model", "", placeholder="org/model-name")
        if custom and st.button("Use this model"):
            st.session_state[K("retrieval.dense.model")] = custom.strip()
        names = list(MODELS)
        if st.session_state[K("retrieval.dense.model")] not in names:
            names.append(st.session_state[K("retrieval.dense.model")])
        st.selectbox("Embedding model", names, key=K("retrieval.dense.model"),
                     format_func=lambda n: f"{n.split('/')[-1]} · {MODELS[n].note}" if n in MODELS else n)
        st.selectbox("Device", ["auto", "cpu", "mps", "cuda"], key=K("retrieval.dense.device"))
        st.selectbox("FAISS index", ["hnsw", "flat"], key=K("retrieval.dense.faiss.index_type"),
                     format_func={"hnsw": "HNSW (approximate, fast)", "flat": "Flat (exact)"}.get)
        if st.session_state[K("retrieval.dense.faiss.index_type")] == "hnsw":
            c1, c2, c3 = st.columns(3)
            c1.number_input("M", 4, 128, step=4, key=K("retrieval.dense.faiss.hnsw_m"))
            c2.number_input("efConstruction", 8, 2000, step=8, key=K("retrieval.dense.faiss.ef_construction"))
            c3.number_input("efSearch", 1, 2000, step=8, key=K("retrieval.dense.faiss.ef_search"))
    if method == "hybrid":
        c1, c2 = st.columns(2)
        c1.number_input("RRF k", 1, 1000, key=K("retrieval.hybrid.rrf_k"))
        c2.number_input("Candidates each", 5, 500, step=5, key=K("retrieval.hybrid.candidates"))

    st.subheader("4 · Evaluation")
    qsrc = st.selectbox("Test questions", ["probe", "ollama", "file"], key=K("eval.question_source"),
                        format_func={"probe": "Probe sentences (no LLM)", "ollama": "Generated by local LLM (Ollama)",
                                     "file": "My question file (JSONL)"}.get)
    c1, c2 = st.columns(2)
    c1.number_input("Questions", 1, 5000, step=10, key=K("eval.n_questions"))
    c2.number_input("Question seed", 0, 10**9, key=K("eval.seed"))
    if qsrc == "ollama":
        st.text_input("Ollama model", key=K("eval.ollama_model"))
        st.text_input("Ollama URL", key=K("eval.ollama_url"))
    if qsrc == "file":
        st.text_input("Questions file", key=K("eval.questions_file"))

try:
    cfg = current_config()
    cfg_error = None
except Exception as e:  # invalid combination, e.g. overlap >= size
    cfg, cfg_error = None, str(e)


# ---------------------------------------------------------------------------
# jobs panel
# ---------------------------------------------------------------------------
def run_button(label: str, subcommand: str, extra: list[str] | None = None, key: str | None = None):
    if st.button(label, type="primary", disabled=cfg is None, key=key or label):
        st.session_state.jobs.insert(0, jobs.start(label, subcommand, cfg, extra))
        st.rerun()


@st.fragment(run_every=1.0)
def jobs_panel(filter_sub: str | None = None):
    shown = [j for j in st.session_state.jobs if filter_sub is None or j.cmd[3] == filter_sub][:3]
    for j in shown:
        status = "running" if j.running else ("done" if j.returncode == 0 else f"failed ({j.returncode})")
        with st.expander(f"{j.name} · {status} · {j.elapsed:.0f}s", expanded=j.running or j.returncode != 0):
            st.code(j.log(60) or "(starting)", language="text")
            if j.running and st.button("Cancel", key=f"cancel-{j.log_path.name}"):
                j.cancel()


# ---------------------------------------------------------------------------
# main area
# ---------------------------------------------------------------------------
st.title("Offline RAG workbench · retrieval")
if cfg_error:
    st.error(f"Settings are not valid: {cfg_error}")
    st.stop()

tabs = st.tabs(["Corpus", "Chunks", "Index", "Search", "Evaluate", "Runs"])

with tabs[0]:
    st.caption(f"Corpus file: `{rel(pipeline.corpus_path(cfg))}`")
    c1, c2 = st.columns([1, 3])
    with c1:
        run_button("Sample corpus", "sample")
        if st.button("Re-sample (ignore cache)"):
            st.session_state.jobs.insert(0, jobs.start("Re-sample corpus", "sample", cfg, ["--refresh"]))
            st.rerun()
    with c2:
        jobs_panel("sample")
    path = pipeline.corpus_path(cfg)
    if path.exists():
        from ragkit.documents import load_documents

        docs = load_documents(path)
        st.metric("Documents", len(docs), help=f"{sum(d.n_words for d in docs):,} words in total")
        st.dataframe([{"title": d.title, "words": d.n_words, "sections": len(d.sections),
                       "url": d.meta.get("url", d.meta.get("path", ""))} for d in docs],
                     width="stretch", hide_index=True)
        pick = st.selectbox("Read an article", [d.title for d in docs])
        doc = next(d for d in docs if d.title == pick)
        for s in doc.sections:
            st.markdown(f"**{s.heading}**")
            st.write(doc.text[s.start:s.end])
    else:
        st.info("No sample for these settings yet. Press **Sample corpus**.")

with tabs[1]:
    from ragkit.chunking import chunk_stats

    if not pipeline.corpus_path(cfg).exists():
        st.info("Sample the corpus first.")
    else:
        if st.button("Chunk now", type="primary"):
            with st.spinner("chunking"):
                pipeline.build_chunks(cfg, progress=lambda m: None)
        cp = pipeline.chunks_path(cfg)
        if cp.exists():
            from ragkit.chunking import ChunkSet

            cs = ChunkSet.load(cp)
            stats = chunk_stats(cs)
            cols = st.columns(len(stats))
            for col, (k, v) in zip(cols, stats.items()):
                col.metric(k.replace("_", " "), v)
            if cfg.retrieval.method in ("dense", "hybrid"):
                from ragkit.embeddings import model_info

                limit = model_info(cfg.retrieval.dense.model).max_tokens
                approx = sum(c.n_words * 1.3 > limit for c in cs.chunks)
                if approx:
                    st.warning(f"About {approx} of {len(cs.chunks)} chunks exceed {limit} tokens, the most "
                               f"{cfg.retrieval.dense.model.split('/')[-1]} reads; the rest of each is ignored "
                               "by dense retrieval. Smaller chunks or parent-child avoid this.")
            st.bar_chart({"words per chunk": [c.n_words for c in cs.chunks]}, height=180)
            n = st.slider("Show chunk", 0, max(0, len(cs.chunks) - 1), 0)
            c = cs.chunks[n]
            st.markdown(f"**{c.chunk_id}** · {c.title} > {c.section} · {c.n_words} words")
            st.text(c.index_text)
            if c.parent_id:
                st.markdown(f"Returns parent **{c.parent_id}**:")
                st.text(cs.resolve(c).text)
        else:
            st.info("Press **Chunk now** to see chunks for these settings.")

with tabs[2]:
    ip = pipeline.index_path(cfg)
    st.caption(f"Index folder: `{rel(ip)}`")
    c1, c2 = st.columns([1, 3])
    with c1:
        run_button("Build index", "build")
        if st.button("Rebuild (ignore cache)"):
            st.session_state.jobs.insert(0, jobs.start("Rebuild index", "build", cfg, ["--refresh"]))
            st.rerun()
    with c2:
        jobs_panel("build")
    if (ip / "done.json").exists():
        st.success(f"Index ready: {json.loads((ip / 'done.json').read_text())['chunks']} chunks")
    else:
        st.info("No index for these settings yet. Press **Build index** (it also samples and chunks if needed).")

with tabs[3]:
    ip = pipeline.index_path(cfg)
    if not (ip / "done.json").exists():
        st.info("Build the index first (Index tab).")
    else:
        q = st.text_input("Query", placeholder="Ask about something in your corpus")
        key = (pipeline.index_path(cfg).name, cfg.retrieval.dense.faiss.ef_search)
        if q:
            if st.session_state.get("searcher_key") != key:
                with st.spinner("loading index"):
                    st.session_state.searcher = pipeline.Searcher(cfg, progress=lambda m: None)
                    st.session_state.searcher_key = key
            s = st.session_state.searcher
            import time

            t0 = time.perf_counter()
            hits = s.search(q, cfg.retrieval.top_k)
            st.caption(f"{len(hits)} results in {1000 * (time.perf_counter() - t0):.0f} ms · "
                       f"{cfg.chunking.strategy} / {cfg.retrieval.method}")
            for h in hits:
                with st.container(border=True):
                    st.markdown(f"**#{h.rank}** · score `{h.score:.4f}` · **{h.returned.title}** > {h.returned.section}"
                                f" · `{h.returned.chunk_id}`")
                    if h.chunk is not h.returned:
                        st.caption(f"matched child `{h.chunk.chunk_id}`: {h.chunk.text[:200]}…")
                    st.write(h.returned.text)

with tabs[4]:
    st.markdown("Scores retrieval for the current settings on a fixed question set. Gold evidence is a span of "
                "the source text, so different chunkers are compared on the same questions.")
    c1, c2 = st.columns([1, 3])
    with c1:
        run_button("Evaluate current settings", "eval")
        st.divider()
        strategies = st.multiselect("Grid: chunkers", ["fixed", "section", "recursive", "parent_child"],
                                    ["fixed", "section", "recursive", "parent_child"])
        methods = st.multiselect("Grid: retrievers", ["tfidf", "bm25", "dense", "hybrid"], ["tfidf", "bm25", "dense"])
        if st.button("Run grid", disabled=not (strategies and methods)):
            st.session_state.jobs.insert(0, jobs.start("Grid", "grid", cfg, [
                "--strategies", ",".join(strategies), "--methods", ",".join(methods)]))
            st.rerun()
    with c2:
        jobs_panel()
    from ragkit.evaluation import questions_path

    qp = questions_path(cfg)
    if qp.exists():
        with st.expander(f"Question set ({qp.name})"):
            rows = [json.loads(l) for l in open(qp) if l.strip()]
            st.dataframe([{"question": r["question"], "doc": r["doc_id"], "gold chars": r["end"] - r["start"]}
                          for r in rows], width="stretch", hide_index=True)

with tabs[5]:
    from ragkit.evaluation import load_runs

    runs = load_runs(cfg)
    if not runs:
        st.info("No evaluation runs yet.")
    else:
        metric_keys = [k for k in runs[0]["metrics"]]
        table = [{"time": r["time"], "run": r["label"], "questions": r["n_questions"],
                  "q source": r["question_source"], "chunks": r["chunks"]["chunks"],
                  "size": r["config"]["chunking"]["size"], "overlap": r["config"]["chunking"]["overlap"],
                  **r["metrics"]} for r in runs]
        st.dataframe(table, width="stretch", hide_index=True)
        metric = st.selectbox("Compare runs on", metric_keys, index=metric_keys.index("recall@5") if "recall@5" in metric_keys else 0)
        latest = {}
        for r in runs:  # newest first: keep the latest run per label
            latest.setdefault(r["label"], r["metrics"][metric])
        import pandas as pd

        st.bar_chart(pd.DataFrame({"run": list(latest), metric: list(latest.values())}),
                     x="run", y=metric, horizontal=True, height=60 + 32 * len(latest))
        pick = st.selectbox("Run details", [f"{r['time']} · {r['label']}" for r in runs])
        r = runs[[f"{x['time']} · {x['label']}" for x in runs].index(pick)]
        st.download_button("Download its config (replay with rag_check.py)",
                           data=RunConfig.model_validate(r["config"]).model_dump_json(indent=1),
                           file_name="run_config.json")
        st.json(r["metrics"])
