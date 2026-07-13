#!/usr/bin/env python3
"""
Initialize an empty docs database so the tools run on a fresh clone.

Creates data/docs.db with the corpus schema (documents + chunks + FTS5 +
doc_embeddings). The knowledge graph (JSONL) and the memory store are created
lazily on first write, so only the docs DB needs setting up here.

Usage:
    python init_databases.py
"""

import os
import sqlite3
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA = REPO / "data"
DOCS_DB = Path(os.environ.get("DOCS_DB_PATH", str(DATA / "docs.db")))

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE,
    title TEXT,
    doc_type TEXT,
    source TEXT,
    hash TEXT,
    size_bytes INTEGER,
    chunk_count INTEGER DEFAULT 0,
    created_at REAL,
    pending_ingest BOOLEAN DEFAULT 1,
    structured_at REAL
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    chunk_idx INTEGER,
    content TEXT,
    context_header TEXT,
    token_count INTEGER,
    UNIQUE(doc_id, chunk_idx)
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content,
    context_header,
    content=chunks,
    content_rowid=id
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content, context_header)
    VALUES (new.id, new.content, new.context_header);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, context_header)
    VALUES ('delete', old.id, old.content, old.context_header);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, context_header)
    VALUES ('delete', old.id, old.content, old.context_header);
    INSERT INTO chunks_fts(rowid, content, context_header)
    VALUES (new.id, new.content, new.context_header);
END;

CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_docs_type ON documents(doc_type);
CREATE INDEX IF NOT EXISTS idx_docs_source ON documents(source);
CREATE INDEX IF NOT EXISTS idx_docs_hash ON documents(hash);

CREATE TABLE IF NOT EXISTS doc_embeddings (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL,
    model TEXT DEFAULT 'Qwen3-Embedding-4B',
    created_at REAL DEFAULT (unixepoch('now'))
);
CREATE INDEX IF NOT EXISTS idx_doc_embeddings_chunk ON doc_embeddings(chunk_id);
"""


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "logs").mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(DOCS_DB))
    conn.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")
    conn.executescript(SCHEMA)
    conn.commit()

    docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    emb = conn.execute("SELECT COUNT(*) FROM doc_embeddings").fetchone()[0]
    conn.close()

    print(f"[init] {DOCS_DB} ready (documents={docs}, chunks={chunks}, embeddings={emb})")
    print("[init] next: python scripts/ingest_docs.py --source <your_docs>")
    print("[init]       then start an embed server and run python scripts/embed_docs.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
