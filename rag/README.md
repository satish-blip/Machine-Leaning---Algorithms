# Offline RAG: retrieval stage

A local retrieval workbench for the IIT Bombay RAG project. One Python package
(`ragkit/`) does the work; the Streamlit UI and the standalone check script
(`scripts/rag_check.py`) are two front ends on it, driven by the same YAML
config, so a run started in either gives the same results.

```
rag/
  ragkit/            config, wiki sampler, chunkers, retrievers, evaluation, pipeline
  app/               streamlit_app.py (UI) and jobs.py (Run buttons -> rag_check.py)
  scripts/           rag_check.py (CLI), download_assets.py (one-time downloads)
  configs/           default.yaml; the UI saves new configs here
  tests/             pytest suite, runs on a synthetic dump with no downloads
```

## Setup (once, needs internet)

```bash
cd rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_assets.py --models all       # embedding models (~1.5 GB for all 8)
python scripts/download_assets.py --wiki-index       # Wikipedia 20211101 index (~250 MB)
```

After that everything runs offline. `export HF_HUB_OFFLINE=1` makes sure no
model download is attempted.

## Use it

```bash
streamlit run app/streamlit_app.py
```

The sidebar holds every option. The tabs go in pipeline order:

| Tab | What it does |
| --- | --- |
| Corpus | **Sample corpus** samples N random Wikipedia articles (or loads your uploads) and lets you read them |
| Chunks | Chunks with the current strategy; shows counts, length chart and each chunk |
| Index | **Build index** for the chosen retriever (cached per corpus + chunker + retriever settings) |
| Search | Type a query, see the top-k chunks with scores |
| Evaluate | **Evaluate** the current settings, or **Run grid** over chunkers x retrievers |
| Runs | Every evaluation run, side by side, with a chart and downloadable config |

Run buttons start `rag_check.py` on the current settings as a background job
and stream its log; Cancel stops it.

The same from a terminal:

```bash
python scripts/rag_check.py sample -c configs/default.yaml --set corpus.wiki.n_articles=200
python scripts/rag_check.py build  -c configs/default.yaml --set retrieval.method=dense
python scripts/rag_check.py search -c configs/default.yaml "Who designed the bridge?"
python scripts/rag_check.py eval   -c configs/default.yaml
python scripts/rag_check.py grid   -c configs/default.yaml --methods tfidf,bm25,dense,hybrid
```

## Options

**Corpus.** Wikipedia dump of 2021-11-01, *number of articles* and *seed*
choose the sample, *min words* drops stubs. Sampling reads the dump's
multistream index and fetches only the 100-page blocks that hold the sampled
articles (HTTP range requests on the mirror, or seeks in a local file), so the
20 GB dump is never downloaded. Redirects, disambiguation pages, non-article
namespaces and the References / External links / See also sections are dropped;
section headings are kept. Backends: `remote` (default, archive.org mirror),
`local` (dump + index on disk), `hf` (Hugging Face copy, a later date, fallback).
Or switch the source to **My files** and upload PDF, TXT or MD.

**Chunking** (sizes in words):

| Strategy | Settings |
| --- | --- |
| Fixed words + overlap | size (default 500), overlap (default 50) |
| Section-aware | one chunk per section, long sections split by size/overlap; optional "Title > Section" prefix for indexing |
| Recursive splitting | splits on paragraphs, then lines, sentences, words until pieces fit, then merges up to size with overlap; separators editable |
| Parent-child (small-to-big) | parents of size/overlap words, children of child size/overlap; search matches children, returns the parent |

**Retrieval:** TF-IDF (n-grams, sublinear TF), BM25 (k1, b, variant), dense
(8 embedding models or any sentence-transformers name; FAISS **HNSW** with M,
efConstruction, efSearch, or exact Flat), hybrid (BM25 + dense with reciprocal
rank fusion), and **top k**.

Embedding models and how much text each reads (longer chunks are cut off):

| Model | Dim | Reads up to |
| --- | --- | --- |
| all-MiniLM-L6-v2 | 384 | 256 tokens |
| multi-qa-MiniLM-L6-cos-v1 | 384 | 512 |
| bge-small-en-v1.5 (default) | 384 | 512 |
| bge-base-en-v1.5 | 768 | 512 |
| e5-small-v2 / e5-base-v2 | 384 / 768 | 512 |
| gte-small | 384 | 512 |
| all-mpnet-base-v2 | 768 | 384 |

A 500-word chunk is roughly 650 tokens, so dense models read only the first
~380 to 400 words of it (MiniLM-L6 only ~200). The Chunks tab warns when this
happens; parent-child chunking avoids it, because the small children are what
gets embedded.

## How retrieval is scored

Each test question stores its gold evidence as a character span of a source
article. A retrieved chunk counts as relevant when it overlaps that span, so
chunkers of different sizes are scored on the same questions.

* Question sources: **probe** (a sentence from an article is the query; no LLM,
  favours word-matching retrievers), **ollama** (a local LLM writes a
  paraphrased question per passage; needs `ollama serve` and a pulled model),
  or **file** (your JSONL: `question`, `doc_id` or `title`, `answer_text`).
* Metrics: hit@k, recall@k (share of the gold span covered by the top k),
  precision@k (share of retrieved text that is gold evidence, which shows the
  cost of big chunks), MRR@10, nDCG@10, ms per query.

Each evaluation writes `runs/<time>_<chunker>_<retriever>.json` with the full
config, so any run can be replayed with `rag_check.py eval -c`.

## Tests

```bash
python -m pytest -q tests
```

The suite builds a small fake multistream dump and uses a hashing embedder, so
it needs no downloads. It covers the dump sampler, every chunker's spans, every
retriever (Flat and HNSW) including save/load, the metrics, and that the CLI
and the library return the same ranking.
