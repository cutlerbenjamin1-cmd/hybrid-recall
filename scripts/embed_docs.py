#!/usr/bin/env python3
"""
Give every chunk text that has no vector yet one, from the embedding server.

    python scripts/embed_docs.py

Vectors are appended to data/docs_vectors/ in blocks, so an interrupted run resumes where it stopped.
The server has to pool on the last token (scripts/start_embeddings does); the run stops before writing
anything if it does not. Restart the MCP server afterwards so that searches see the new vectors.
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
    ap.add_argument("--url", default=docs_index.EMBED_SERVER_URL, help="embeddings endpoint (default: EMBED_SERVER_URL)")
    ap.add_argument("--batch", type=int, default=32, help="chunk texts per request")
    ap.add_argument("--in-flight", type=int, default=2,
                    help="requests sent at once (default: 2; a server on another machine may keep up with more)")
    args = ap.parse_args()
    return docs_index.embed_pending(args.db, args.store, args.url, args.batch, args.in_flight)


if __name__ == "__main__":
    sys.exit(main())
