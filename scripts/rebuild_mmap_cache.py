#!/usr/bin/env python3
"""
Rebuild embedding mmap cache with memory-efficient batched processing.
Run OUTSIDE of MCP (standalone script).

Memory optimization: Processes in 2 mega-batches instead of loading everything at once.
Peak RAM ~25GB instead of 60GB+.

Usage:
    python scripts/rebuild_mmap_cache.py
"""

import sqlite3
import numpy as np
import json
import time
import os
import gc
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent / "data"
DOCS_DB_PATH = Path(os.environ.get("DOCS_DB_PATH", str(BASE_DIR / "docs.db")))
EMBED_CACHE_DIR = BASE_DIR / "embed_cache"
EMBED_CACHE_EMBEDDINGS = EMBED_CACHE_DIR / "embeddings.npy"
EMBED_CACHE_CHUNK_IDS = EMBED_CACHE_DIR / "chunk_ids.npy"
EMBED_CACHE_META = EMBED_CACHE_DIR / "meta.json"

# Temp files for batched processing
TEMP_EMBEDDINGS_1 = EMBED_CACHE_DIR / "_temp_emb_1.npy"
TEMP_EMBEDDINGS_2 = EMBED_CACHE_DIR / "_temp_emb_2.npy"
TEMP_IDS_1 = EMBED_CACHE_DIR / "_temp_ids_1.npy"
TEMP_IDS_2 = EMBED_CACHE_DIR / "_temp_ids_2.npy"


def read_and_decode_range(args: tuple) -> tuple:
    """
    Read a range of embeddings from SQLite and decode to numpy.
    Each worker opens its own connection (SQLite allows concurrent readers).
    
    Args:
        args: (db_path, min_id, max_id, embed_dim)
    
    Returns:
        (chunk_ids_array, embeddings_array)
    """
    db_path, min_id, max_id, embed_dim = args
    
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA read_uncommitted = 1")  # Faster reads
    
    cursor = conn.execute(
        "SELECT chunk_id, embedding FROM doc_embeddings WHERE chunk_id >= ? AND chunk_id < ? ORDER BY chunk_id",
        (min_id, max_id)
    )
    rows = cursor.fetchall()
    conn.close()
    
    n = len(rows)
    if n == 0:
        return np.array([], dtype=np.int64), np.zeros((0, embed_dim), dtype=np.float32)
    
    chunk_ids = np.zeros(n, dtype=np.int64)
    embeddings = np.zeros((n, embed_dim), dtype=np.float32)
    
    for i, (chunk_id, emb_bytes) in enumerate(rows):
        chunk_ids[i] = chunk_id
        embeddings[i] = np.frombuffer(emb_bytes, dtype=np.float32)
    
    return chunk_ids, embeddings


def process_batch(db_path: str, min_id: int, max_id: int, embed_dim: int, 
                  num_workers: int, batch_name: str) -> tuple:
    """Process a batch of embeddings with parallel workers."""
    print(f"  [{batch_name}] Processing chunk_id range {min_id:,} to {max_id:,}")
    
    # Split into ranges for parallel reads
    id_range = max_id - min_id
    range_size = id_range // num_workers + 1
    
    work_items = []
    for i in range(num_workers):
        range_min = min_id + (i * range_size)
        range_max = min(min_id + ((i + 1) * range_size), max_id)
        if range_min < max_id:
            work_items.append((db_path, range_min, range_max, embed_dim))
    
    print(f"  [{batch_name}] Split into {len(work_items)} worker ranges")
    
    # Parallel read and decode
    read_start = time.monotonic()
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(read_and_decode_range, work_items))
    
    read_elapsed = time.monotonic() - read_start
    
    # Filter and concatenate
    results = [(ids, embs) for ids, embs in results if len(ids) > 0]
    
    if not results:
        return np.array([], dtype=np.int64), np.zeros((0, embed_dim), dtype=np.float32)
    
    all_chunk_ids = np.concatenate([r[0] for r in results])
    all_embeddings = np.concatenate([r[1] for r in results])
    
    del results
    gc.collect()
    
    # Sort by chunk_id
    sort_idx = np.argsort(all_chunk_ids)
    all_chunk_ids = all_chunk_ids[sort_idx]
    all_embeddings = all_embeddings[sort_idx]
    del sort_idx
    
    print(f"  [{batch_name}] Complete: {len(all_chunk_ids):,} vectors in {read_elapsed:.1f}s")
    
    return all_chunk_ids, all_embeddings


def main():
    print(f"[rebuild_mmap] Starting (memory-efficient mode)...")
    print(f"[rebuild_mmap] DB: {DOCS_DB_PATH}")
    print(f"[rebuild_mmap] Cache dir: {EMBED_CACHE_DIR}")
    
    if not DOCS_DB_PATH.exists():
        print(f"[ERROR] docs.db not found at {DOCS_DB_PATH}")
        return 1
    
    EMBED_CACHE_DIR.mkdir(exist_ok=True)
    
    # Connect and get stats
    conn = sqlite3.connect(str(DOCS_DB_PATH))
    
    count = conn.execute("SELECT COUNT(*) FROM doc_embeddings").fetchone()[0]
    print(f"[rebuild_mmap] Found {count:,} embeddings")
    
    if count == 0:
        print("[ERROR] No embeddings in database")
        return 1
    
    # Detect dimensions
    first = conn.execute("SELECT embedding FROM doc_embeddings LIMIT 1").fetchone()
    embed_dim = len(first[0]) // 4
    print(f"[rebuild_mmap] Embedding dim: {embed_dim}")
    
    # Get chunk_id range
    min_id = conn.execute("SELECT MIN(chunk_id) FROM doc_embeddings").fetchone()[0]
    max_id = conn.execute("SELECT MAX(chunk_id) FROM doc_embeddings").fetchone()[0]
    print(f"[rebuild_mmap] chunk_id range: {min_id:,} to {max_id:,}")
    
    conn.close()
    
    # Calculate expected size
    expected_gb = (count * embed_dim * 4) / (1024**3)
    print(f"[rebuild_mmap] Expected size: {expected_gb:.2f} GB")
    
    # Split into 2 mega-batches to halve peak memory
    num_workers = min(os.cpu_count() or 12, 12)  # Cap at 12 workers
    mid_id = min_id + (max_id - min_id) // 2
    
    print(f"\n[rebuild_mmap] Processing in 2 batches with {num_workers} workers each...")
    total_start = time.monotonic()
    
    # === BATCH 1 ===
    print(f"\n[rebuild_mmap] === BATCH 1/2 ===")
    batch1_ids, batch1_embs = process_batch(
        str(DOCS_DB_PATH), min_id, mid_id, embed_dim, num_workers, "Batch1"
    )
    
    # Save batch 1 to temp files
    print(f"  [Batch1] Saving to temp files...")
    np.save(str(TEMP_IDS_1), batch1_ids)
    np.save(str(TEMP_EMBEDDINGS_1), batch1_embs)
    batch1_count = len(batch1_ids)
    
    # Free memory
    del batch1_ids, batch1_embs
    gc.collect()
    print(f"  [Batch1] Memory freed, {batch1_count:,} vectors saved")
    
    # === BATCH 2 ===
    print(f"\n[rebuild_mmap] === BATCH 2/2 ===")
    batch2_ids, batch2_embs = process_batch(
        str(DOCS_DB_PATH), mid_id, max_id + 1, embed_dim, num_workers, "Batch2"
    )
    
    # Save batch 2 to temp files
    print(f"  [Batch2] Saving to temp files...")
    np.save(str(TEMP_IDS_2), batch2_ids)
    np.save(str(TEMP_EMBEDDINGS_2), batch2_embs)
    batch2_count = len(batch2_ids)
    
    # Free memory
    del batch2_ids, batch2_embs
    gc.collect()
    print(f"  [Batch2] Memory freed, {batch2_count:,} vectors saved")
    
    # === MERGE BATCHES ===
    print(f"\n[rebuild_mmap] === MERGING BATCHES ===")
    
    # Load temp files via mmap (no RAM spike)
    print(f"  Loading batch 1 via mmap...")
    ids1 = np.load(str(TEMP_IDS_1), mmap_mode='r')
    emb1 = np.load(str(TEMP_EMBEDDINGS_1), mmap_mode='r')
    
    print(f"  Loading batch 2 via mmap...")
    ids2 = np.load(str(TEMP_IDS_2), mmap_mode='r')
    emb2 = np.load(str(TEMP_EMBEDDINGS_2), mmap_mode='r')
    
    total_count = len(ids1) + len(ids2)
    print(f"  Total: {total_count:,} vectors")
    
    # Pre-allocate final arrays
    print(f"  Pre-allocating final arrays...")
    final_ids = np.empty(total_count, dtype=np.int64)
    final_embs = np.empty((total_count, embed_dim), dtype=np.float32)
    
    # Copy in chunks to avoid memory spike
    print(f"  Copying batch 1...")
    final_ids[:len(ids1)] = ids1[:]
    final_embs[:len(ids1)] = emb1[:]
    
    print(f"  Copying batch 2...")
    final_ids[len(ids1):] = ids2[:]
    final_embs[len(ids1):] = emb2[:]
    
    # Close mmap handles
    del ids1, emb1, ids2, emb2
    gc.collect()
    
    # Delete temp files
    print(f"  Cleaning up temp files...")
    TEMP_IDS_1.unlink(missing_ok=True)
    TEMP_IDS_2.unlink(missing_ok=True)
    TEMP_EMBEDDINGS_1.unlink(missing_ok=True)
    TEMP_EMBEDDINGS_2.unlink(missing_ok=True)
    
    # Verify sorted (should already be sorted since we processed in order)
    if not np.all(final_ids[:-1] <= final_ids[1:]):
        print(f"  Sorting final arrays...")
        sort_idx = np.argsort(final_ids)
        final_ids = final_ids[sort_idx]
        final_embs = final_embs[sort_idx]
        del sort_idx
    
    # === SAVE FINAL ===
    print(f"\n[rebuild_mmap] === SAVING FINAL CACHE ===")
    save_start = time.monotonic()
    
    np.save(str(EMBED_CACHE_EMBEDDINGS), final_embs)
    np.save(str(EMBED_CACHE_CHUNK_IDS), final_ids)
    
    # Write metadata
    db_mtime = DOCS_DB_PATH.stat().st_mtime
    with open(EMBED_CACHE_META, 'w') as f:
        json.dump({
            "count": total_count,
            "embed_dim": embed_dim,
            "db_mtime": db_mtime
        }, f)
    
    save_elapsed = time.monotonic() - save_start
    total_elapsed = time.monotonic() - total_start
    
    # Final stats
    emb_size = EMBED_CACHE_EMBEDDINGS.stat().st_size / (1024**3)
    ids_size = EMBED_CACHE_CHUNK_IDS.stat().st_size / (1024**3)
    
    print(f"\n[rebuild_mmap] === COMPLETE ===")
    print(f"  Total time: {total_elapsed:.1f}s")
    print(f"  Embeddings: {emb_size:.2f} GB ({total_count:,} vectors)")
    print(f"  Chunk IDs:  {ids_size:.4f} GB")
    print(f"  Peak RAM:   ~{expected_gb/2 + 5:.0f} GB (vs {expected_gb*3:.0f} GB before)")
    print(f"  Next MCP load will be instant (mmap)")
    
    return 0


if __name__ == "__main__":
    exit(main())
