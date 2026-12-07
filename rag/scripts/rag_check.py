#!/usr/bin/env python
"""Standalone check script: runs the same pipeline as the Streamlit UI.

Examples
--------
  python scripts/rag_check.py sample  --config configs/default.yaml
  python scripts/rag_check.py build   --config configs/default.yaml --set retrieval.method=dense
  python scripts/rag_check.py search  --config configs/default.yaml "When was the bridge built?"
  python scripts/rag_check.py eval    --config configs/default.yaml
  python scripts/rag_check.py grid    --config configs/default.yaml \\
         --strategies fixed,section,recursive,parent_child --methods tfidf,bm25,dense,hybrid

The UI's Run buttons start this same script with the config it just saved,
so a UI result and a terminal result are the same run.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragkit.config import RunConfig  # noqa: E402
from ragkit import pipeline  # noqa: E402


def _cfg(args) -> RunConfig:
    cfg = RunConfig.load(args.config) if args.config else RunConfig()
    return cfg.with_overrides(args.set or [])


def cmd_sample(args):
    cfg = _cfg(args)
    docs = pipeline.build_corpus(cfg, force=args.refresh)
    for d in docs[:20]:
        print(f"  {d.title}  ({d.n_words} words, {len(d.sections)} sections)")
    if len(docs) > 20:
        print(f"  ... and {len(docs) - 20} more")


def cmd_chunk(args):
    from ragkit.chunking import chunk_stats

    cfg = _cfg(args)
    cs = pipeline.build_chunks(cfg, force=args.refresh)
    print(json.dumps(chunk_stats(cs)))
    for c in cs.chunks[: args.show]:
        print(f"\n--- {c.chunk_id}  [{c.section}]  {c.n_words} words\n{c.text[:400]}")


def cmd_build(args):
    cfg = _cfg(args)
    _, _, timings = pipeline.build_index(cfg, force=args.refresh)
    print(json.dumps({"timings": timings, "index": pipeline.index_path(cfg).name}))


def cmd_search(args):
    cfg = _cfg(args)
    s = pipeline.Searcher(cfg)
    hits = s.search(args.query, args.k)
    if args.json:
        print(json.dumps([{"rank": h.rank, "score": h.score, "chunk_id": h.returned.chunk_id,
                           "matched": h.chunk.chunk_id, "title": h.returned.title,
                           "section": h.returned.section, "text": h.returned.text} for h in hits]))
        return
    for h in hits:
        via = f" (matched {h.chunk.chunk_id})" if h.chunk is not h.returned else ""
        print(f"\n#{h.rank}  score {h.score:.4f}  {h.returned.title} > {h.returned.section}{via}")
        print(h.returned.text[:500])


def cmd_eval(args):
    from ragkit.evaluation import evaluate

    rec = evaluate(_cfg(args))
    print(json.dumps(rec["metrics"], indent=1))


def cmd_grid(args):
    """Every chunker x retriever combination on the same questions."""
    from ragkit.evaluation import evaluate

    base = _cfg(args)
    rows = []
    strategies = args.strategies.split(",")
    methods = args.methods.split(",")
    for strat, method in itertools.product(strategies, methods):
        print(f"\n=== {strat} / {method} ===", flush=True)
        cfg = base.with_overrides([f"chunking.strategy={strat}", f"retrieval.method={method}"])
        rec = evaluate(cfg)
        rows.append((strat, method, rec["metrics"]))
    keys = ["hit@1", "hit@5", "recall@5", "precision@5", "mrr@10", "ndcg@10", "ms_per_query"]
    print("\n" + " | ".join(["chunker", "retriever"] + keys))
    for strat, method, m in rows:
        print(" | ".join([strat, method] + [str(m.get(k, "")) for k in keys]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--config", "-c", default=None, help="YAML config (default: built-in defaults)")
        sp.add_argument("--set", "-s", action="append", metavar="KEY=VALUE",
                        help="override a config field, e.g. retrieval.top_k=10 (repeatable)")
        sp.set_defaults(fn=fn)
        return sp

    add("sample", cmd_sample, "sample the corpus (Wikipedia articles or your files)").add_argument(
        "--refresh", action="store_true", help="ignore the cached sample")
    sp = add("chunk", cmd_chunk, "chunk the corpus and print statistics")
    sp.add_argument("--refresh", action="store_true")
    sp.add_argument("--show", type=int, default=3, help="print the first N chunks")
    add("build", cmd_build, "build the retriever's index").add_argument("--refresh", action="store_true")
    sp = add("search", cmd_search, "search the index")
    sp.add_argument("query")
    sp.add_argument("-k", type=int, default=None)
    sp.add_argument("--json", action="store_true")
    add("eval", cmd_eval, "evaluate retrieval quality and save a run record")
    sp = add("grid", cmd_grid, "evaluate every chunker x retriever pair")
    sp.add_argument("--strategies", default="fixed,section,recursive,parent_child")
    sp.add_argument("--methods", default="tfidf,bm25,dense,hybrid")

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
