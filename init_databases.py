#!/usr/bin/env python3
"""
Create an empty docs database so the tools run on a fresh clone.

The memory store is created on first write, so only the docs database needs setting up here.

Usage:
    python init_databases.py
"""

from tools import docs_index


def main() -> int:
    db = docs_index.DOCS_DB_PATH
    (db.parent / "logs").mkdir(parents=True, exist_ok=True)
    con = docs_index.open_db(db)
    docs = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    chunks = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    con.close()
    vectors = docs_index.store_meta(docs_index.DOCS_VECTOR_DIR).get("rows", 0)

    print(f"[init] {db} ready (documents={docs}, chunks={chunks}, vector rows={vectors})")
    print("[init] next: python scripts/ingest_docs.py --source <your_docs>")
    print("[init]       then start the embedding server and run python scripts/embed_docs.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
