#!/usr/bin/env python3
"""
Drop the vectors that no chunk uses any more and renumber the docs index to match.

    python scripts/compact_docs.py --dry-run     how many vector rows a compaction would drop
    python scripts/compact_docs.py

A sync keeps the vector of every replaced or deleted chunk text, so that a text that comes back can
reuse it. Searches skip those rows, but they still take disk space and RAM. Stop the MCP server
first: it keeps the vector store open once a vector search has run, and the script refuses to touch
a store that is in use. The old database and store are kept in backups/docs_precompact_<time>/ next
to the vector store; delete that folder once searches look right.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import docs_index  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=docs_index.DOCS_DB_PATH,
                    help="docs database (default: DOCS_DB_PATH or data/docs.db)")
    ap.add_argument("--store", type=Path, default=docs_index.DOCS_VECTOR_DIR,
                    help="vector store folder (default: DOCS_VECTOR_DIR or data/docs_vectors)")
    ap.add_argument("--dry-run", action="store_true", help="report how many rows are unused, change nothing")
    args = ap.parse_args()
    return docs_index.compact(args.db, args.store, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
