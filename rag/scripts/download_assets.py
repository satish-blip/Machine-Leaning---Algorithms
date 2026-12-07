#!/usr/bin/env python
"""One-time downloads so everything afterwards runs offline.

  python scripts/download_assets.py --models all          # every embedding model in the UI list
  python scripts/download_assets.py --models BAAI/bge-small-en-v1.5
  python scripts/download_assets.py --wiki-index           # Wikipedia 20211101 index (~250 MB)

After this, set HF_HUB_OFFLINE=1 to make sure nothing reaches the network.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragkit.config import RunConfig  # noqa: E402
from ragkit.embeddings import MODELS  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", default="BAAI/bge-small-en-v1.5",
                   help="comma-separated model names, or 'all'")
    p.add_argument("--wiki-index", action="store_true", help="also fetch the Wikipedia dump index")
    p.add_argument("--config", "-c", default=None)
    args = p.parse_args()

    from sentence_transformers import SentenceTransformer

    names = list(MODELS) if args.models == "all" else [m for m in args.models.split(",") if m]
    for name in names:
        print(f"model: {name}", flush=True)
        SentenceTransformer(name)

    if args.wiki_index:
        from ragkit.wiki import _download, dump_names

        cfg = RunConfig.load(args.config) if args.config else RunConfig()
        w = cfg.corpus.wiki
        _, index_name = dump_names(w.dump_date)
        dest = cfg.path(cfg.data_dir) / "wiki" / w.dump_date / index_name
        if dest.exists():
            print(f"index already at {dest}")
        else:
            base = w.mirror_url.format(date=w.dump_date).rstrip("/")
            _download(f"{base}/{index_name}", dest, print)
            print(f"index saved to {dest}")


if __name__ == "__main__":
    main()
