import json
import subprocess
import sys
from pathlib import Path

from ragkit import pipeline
from ragkit.evaluation import evaluate, score_question, Question

ROOT = Path(__file__).resolve().parents[1]


def test_search_each_strategy(cfg, fake_embedder):
    for strat in ["fixed", "section", "recursive", "parent_child"]:
        c = cfg.with_overrides([f"chunking.strategy={strat}", "retrieval.method=bm25"])
        s = pipeline.Searcher(c, progress=lambda m: None)
        hits = s.search("Tenzing Norgay Hillary summit", 3)
        assert hits[0].returned.title == "Mount Everest"
        if strat == "parent_child":
            assert hits[0].returned.chunk_id.split("#")[1].startswith("p")
            assert len({h.returned.chunk_id for h in hits}) == len(hits)


def test_eval_scores_and_saves(cfg, fake_embedder):
    s = pipeline.Searcher(cfg.with_overrides(["retrieval.method=dense"]), progress=lambda m: None,
                          embedder=fake_embedder)
    rec = evaluate(s.cfg, progress=lambda m: None, searcher=s)
    m = rec["metrics"]
    assert 0 <= m["recall@5"] <= 1 and m["hit@10"] >= m["hit@1"]
    assert Path(rec["path"]).exists()


def test_metric_definitions():
    q = Question("q", "?", "d", 100, 200, "probe")
    from types import SimpleNamespace as NS
    units = {"d": [NS(start=0, end=150), NS(start=150, end=300), NS(start=300, end=400)]}
    hits = [("d", 300, 400), ("d", 0, 150), ("x", 0, 10)]
    m = score_question(q, hits, units, [1, 2])
    assert m["hit@1"] == 0 and m["hit@2"] == 1
    assert m["recall@2"] == 0.5 and m["mrr@10"] == 0.5
    assert round(m["precision@2"], 3) == round(50 / 250, 3)


def test_cli_matches_library(cfg, tmp_path):
    """The check script and the library (what the UI calls) return the same ranking."""
    path = cfg.save(tmp_path / "run.yaml")
    out = subprocess.run([sys.executable, str(ROOT / "scripts/rag_check.py"), "search", "-c", str(path),
                          "--json", "photosynthesis chlorophyll light"], capture_output=True, text=True, check=True)
    cli = [h["chunk_id"] for h in json.loads(out.stdout.strip().splitlines()[-1])]
    lib = [h.returned.chunk_id for h in pipeline.Searcher(cfg, progress=lambda m: None).search(
        "photosynthesis chlorophyll light")]
    assert cli == lib
