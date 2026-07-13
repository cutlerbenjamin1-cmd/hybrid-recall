#!/usr/bin/env python3
"""
Embed pending document chunks into docs.db.

Reads chunks that don't have an embedding yet, calls an OpenAI-compatible
embedding server (llama-server serving Qwen3-Embedding-4B, 2560-d, by default)
in batches with a few concurrent requests, and writes float32 vectors into the
doc_embeddings table. Idempotent: re-running only embeds what's missing.

The embedding dimension is whatever the server returns - just make sure the
same server (same model) is used here and at query time, so the vectors match.

Config (env or flags):
  EMBED_SERVER_URL   embedding endpoint (default http://127.0.0.1:8000/v1/embeddings)
  DOCS_DB_PATH       docs.db path (default <repo>/data/docs.db)

Usage:
  python scripts/embed_docs.py [--db PATH] [--batch-size 64] [--concurrency 4] [--limit N]
"""

import argparse
import os
import sqlite3
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = Path(os.environ.get("DOCS_DB_PATH", str(PROJECT_ROOT / "data" / "docs.db")))
EMBED_SERVER_URL = os.environ.get("EMBED_SERVER_URL", "http://127.0.0.1:8000/v1/embeddings")
EMBED_MODEL = os.environ.get("EMBED_MODEL_NAME", "qwen")
MAX_TEXT_LEN = int(os.environ.get("EMBED_MAX_TEXT_LEN", "3000"))
HTTP_TIMEOUT = float(os.environ.get("EMBED_SERVER_TIMEOUT", "120"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS doc_embeddings (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL,
    model TEXT DEFAULT 'Qwen3-Embedding-4B',
    created_at REAL DEFAULT (unixepoch('now'))
);
CREATE INDEX IF NOT EXISTS idx_doc_embeddings_chunk ON doc_embeddings(chunk_id);
"""


def pack_embedding(vec):
    """Pack a float vector into a little-endian float32 BLOB."""
    floats = [float(x) if x is not None else 0.0 for x in vec]
    return struct.pack(f"{len(floats)}f", *floats)


def fetch_pending(conn, limit, after_id):
    """Chunks with no embedding yet, id-ordered past a cursor."""
    return conn.execute(
        """
        SELECT c.id, c.content
        FROM chunks c
        LEFT JOIN doc_embeddings e ON c.id = e.chunk_id
        WHERE e.chunk_id IS NULL AND c.id > ?
        ORDER BY c.id
        LIMIT ?
        """,
        (after_id, limit),
    ).fetchall()


def embed_batch(session, texts):
    resp = session.post(
        EMBED_SERVER_URL,
        json={"input": texts, "model": EMBED_MODEL},
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()["data"]
    by_idx = {d.get("index", i): d["embedding"] for i, d in enumerate(data)}
    return [by_idx[i] for i in range(len(texts))]


def main():
    ap = argparse.ArgumentParser(description="Embed pending doc chunks into docs.db")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="Max chunks to embed this run")
    args = ap.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"[embed_docs] ERROR: docs.db not found at {db_path}. Run ingest_docs.py first.")
        return 1

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    conn.commit()

    total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    done = conn.execute("SELECT COUNT(*) FROM doc_embeddings").fetchone()[0]
    pending = total - done
    if args.limit:
        pending = min(pending, args.limit)
    print(
        f"[embed_docs] server={EMBED_SERVER_URL}  "
        f"chunks={total:,} embedded={done:,} pending={pending:,}"
    )
    if pending <= 0:
        print("[embed_docs] nothing to do.")
        conn.close()
        return 0

    session = requests.Session()
    try:
        probe = embed_batch(session, ["probe"])
        print(f"[embed_docs] embedding dim = {len(probe[0])}")
    except Exception as e:
        print(f"[embed_docs] ERROR: embed server unreachable at {EMBED_SERVER_URL}: {e}")
        conn.close()
        return 1

    start = time.time()
    processed = 0
    after_id = 0
    remaining = pending
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        while remaining > 0:
            grab = min(remaining, args.concurrency * args.batch_size)
            rows = fetch_pending(conn, grab, after_id)
            if not rows:
                break
            after_id = rows[-1][0]
            batches = [rows[i:i + args.batch_size] for i in range(0, len(rows), args.batch_size)]
            futures = {}
            for b in batches:
                texts = [(r[1] or " ")[:MAX_TEXT_LEN] for r in b]
                futures[pool.submit(embed_batch, session, texts)] = b
            write_rows = []
            for fut in as_completed(futures):
                b = futures[fut]
                try:
                    vecs = fut.result()
                except Exception as e:
                    print(f"\n[embed_docs] batch failed ({len(b)} chunks): {e}")
                    continue
                for (cid, _content), vec in zip(b, vecs):
                    write_rows.append((cid, pack_embedding(vec), "Qwen3-Embedding-4B"))
            if write_rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO doc_embeddings (chunk_id, embedding, model) VALUES (?, ?, ?)",
                    write_rows,
                )
                conn.commit()
                processed += len(write_rows)
                remaining -= len(write_rows)
            rate = processed / max(time.time() - start, 1e-6)
            sys.stdout.write(f"\r[embed_docs] {processed:,}/{pending:,} ({rate:.1f}/s)   ")
            sys.stdout.flush()

    conn.close()
    print(f"\n[embed_docs] done: embedded {processed:,} chunks in {time.time() - start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
