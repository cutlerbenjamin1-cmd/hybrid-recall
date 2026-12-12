#!/usr/bin/env python3
"""
Bring the docs database in step with a folder of documents (markdown, HTML, JSON, text, code).

    python scripts/ingest_docs.py --source ./corpus
    python scripts/ingest_docs.py --source ./corpus --dry-run     what a sync would change

New and changed files are re-chunked and files that are gone are dropped, so one database mirrors one
folder. Run scripts/embed_docs.py afterwards to give the new chunks their vectors.
"""

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tools import docs_index  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path(os.environ.get("DOCS_SOURCE_DIR", str(REPO / "corpus"))),
                    help="folder of documents (default: DOCS_SOURCE_DIR or ./corpus)")
    ap.add_argument("--db", type=Path, default=docs_index.DOCS_DB_PATH,
                    help="docs database (default: DOCS_DB_PATH or data/docs.db)")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1), help="processes for hashing and chunking")
    ap.add_argument("--dry-run", action="store_true", help="report what changed, write nothing")
    ap.add_argument("--force", action="store_true", help="accept that more than 5%% of the indexed documents are gone")
    args = ap.parse_args()
    return docs_index.sync(args.source, args.db, args.workers, args.dry_run, args.force)


if __name__ == "__main__":
    sys.exit(main())
