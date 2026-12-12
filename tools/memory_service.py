from __future__ import annotations

import asyncio
import aiofiles
import orjson as json
import math
import time
import socket
import traceback
import signal
import os
import sys
import argparse
import numpy as np
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from datetime import datetime, timezone

__version__ = "0.9.1"

# ============================================================
# CONFIGURATION
# ============================================================

HOST = "127.0.0.1"
# Default TCP port for the memory service (override with MEMORY_SERVICE_PORT,
# the same variable the client in tools/memory/engine.py reads)
PORT = int(os.getenv("MEMORY_SERVICE_PORT", "8767"))

# --- Auto-save / Flush Configuration ---
AUTO_SAVE_ENABLED = os.getenv("MEMORY_AUTO_SAVE_ENABLED", "true").lower() == "true"
AUTO_SAVE_INTERVAL_SECONDS = int(os.getenv("MEMORY_AUTO_SAVE_INTERVAL", "30"))  # Flush interval
MAX_DIRTY_OPS_BEFORE_FLUSH = int(os.getenv("MEMORY_MAX_DIRTY_OPS", "100"))  # Ops threshold
AUTO_SAVE_PATH = Path(os.getenv(
    "MEMORY_AUTO_SAVE_PATH",
    str(Path(__file__).resolve().parent.parent / "data" / "memory_autosave.json")
))

# --- Resource Limits Configuration ---
MAX_KEYS = int(os.getenv("MEMORY_MAX_KEYS", "50000"))
MAX_VALUE_BYTES = int(os.getenv("MEMORY_MAX_VALUE_SIZE", "10485760"))  # 10MB per entry
MAX_TOTAL_BYTES = int(os.getenv("MEMORY_MAX_TOTAL_SIZE", "1073741824"))  # 1GB total
ENABLE_LIMITS = os.getenv("MEMORY_ENABLE_LIMITS", "true").lower() == "true"

# ============================================================
# GLOBAL STATE
# ============================================================

_MEMORY: Dict[str, Any] = {}
_LOCK = asyncio.Lock()

# Shutdown flag
SHUTTING_DOWN = False

# Dirty tracking for auto-flush
DIRTY_OPS = 0  # Counter for write operations since last flush
_LAST_FLUSH_TIME: float = 0.0

# Approximate total bytes (tracked incrementally for efficiency)
_APPROX_TOTAL_BYTES: int = 0

# Server and task handles for graceful shutdown
_SERVER: Optional[asyncio.AbstractServer] = None
_AUTO_FLUSH_TASK: Optional[asyncio.Task] = None

# Startup time for uptime calculation
_START_TIME: float = time.time()

# Profile namespace registry (maps profile names to key prefixes)
PROFILE_NAMESPACES: Dict[str, str] = {
    "default": "",
    "user": "user:",
    "lesson": "lesson:",
    "rule": "rule:",
    "code": "code:",
    "context": "ctx:",
    "story": "story:",
    "episode": "episode:",
    "thinking": "thinking:",
}


# ============================================================
# EMBEDDING FUNCTIONS (imported from canonical location)
# ============================================================

# Ensure project root is in path for imports when run directly
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from tools.memory.qwen_client import (
    embed_text as _embed_text,
    embed_text_np as _embed_text_np,
    embed_text_batch as _embed_text_batch,
    embed_text_batch_np as _embed_text_batch_np,
    embed_long_text as _embed_long_text,
    embed_long_batch as _embed_long_batch,
    embed_long_text_async as _embed_long_text_async,
    embed_long_batch_async as _embed_long_batch_async,
    embed_query_async as _embed_query_async,
    EMBED_DIM,
)
from tools.memory.hybrid_index import HybridIndex

# Optional FAISS import for vector indexing
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False


# ============================================================
# HNSW VECTOR INDEX (Optional, for 100x+ speedup at scale)
# ============================================================

# Threshold: use index when we have more than this many vectors
INDEX_THRESHOLD = int(os.getenv("MEMORY_INDEX_THRESHOLD", "1000"))

# HNSW parameters
HNSW_M = 32  # Number of neighbors per layer (higher = better recall, more memory)
HNSW_EF_CONSTRUCTION = 200  # Build-time search depth (higher = better index quality)
HNSW_EF_SEARCH = 50  # Query-time search depth (higher = better recall, slower)


class HNSWIndex:
    """
    FAISS HNSW index wrapper for fast approximate nearest neighbor search.

    Uses Inner Product (IP) similarity since our vectors are pre-normalized,
    making IP equivalent to cosine similarity.

    Provides ~100,000x speedup for large datasets (50K+ vectors):
    - Linear scan: O(n * d) = 50K * 1024 = 51M float ops per search
    - HNSW search: O(log(n) * M * ef) ≈ 500 float ops per search
    """

    def __init__(self, dim: int = EMBED_DIM):
        self.dim = dim
        self.index: Optional[faiss.IndexHNSWFlat] = None
        self.key_to_idx: Dict[str, int] = {}  # key -> index position
        self.idx_to_key: List[str] = []  # index position -> key
        self.deleted_idxs: set = set()  # Track deleted indices for lazy rebuild (NOT keys!)
        self._rebuild_threshold = 0.2  # Rebuild when 20% of indices are deleted
        self._needs_rebuild = False  # Flag for deferred rebuild

    def _create_index(self) -> faiss.IndexHNSWFlat:
        """Create a new HNSW index with Inner Product similarity."""
        # IndexHNSWFlat with Inner Product (IP) - equivalent to cosine for normalized vectors
        index = faiss.IndexHNSWFlat(self.dim, HNSW_M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
        index.hnsw.efSearch = HNSW_EF_SEARCH
        return index

    def build_from_memory(self, memory: Dict[str, Any]) -> int:
        """
        Build index from all vectors in memory.
        Called on startup after loading from autosave.
        Returns count of indexed vectors.
        """
        self.index = self._create_index()
        self.key_to_idx.clear()
        self.idx_to_key.clear()
        self.deleted_idxs.clear()
        self._needs_rebuild = False

        vectors = []
        keys = []

        for key, rec in memory.items():
            if isinstance(rec, dict) and "embedding" in rec:
                emb = rec["embedding"]
                if isinstance(emb, list) and len(emb) == self.dim:
                    vectors.append(emb)
                    keys.append(key)

        if not vectors:
            return 0

        # Convert to numpy and add to index
        vectors_np = np.array(vectors, dtype=np.float32)
        self.index.add(vectors_np)

        # Build key mappings
        for i, key in enumerate(keys):
            self.key_to_idx[key] = i
            self.idx_to_key.append(key)

        return len(keys)

    def add(self, key: str, embedding: List[float]) -> bool:
        """Add a single vector to the index."""
        # Validate embedding dimension before touching index
        if len(embedding) != self.dim:
            _log_warn("INDEX", f"Dimension mismatch: got {len(embedding)}, expected {self.dim}, key={key}")
            return False

        if self.index is None:
            self.index = self._create_index()

        # If key already exists, mark old INDEX as deleted (not key!)
        if key in self.key_to_idx:
            old_idx = self.key_to_idx[key]
            self.deleted_idxs.add(old_idx)  # Mark old index position as deleted

        # Add to index
        vec = np.array([embedding], dtype=np.float32)
        self.index.add(vec)

        # Update mappings
        new_idx = len(self.idx_to_key)
        self.key_to_idx[key] = new_idx
        self.idx_to_key.append(key)

        # Check if we need to rebuild due to too many deletions
        self._maybe_rebuild()

        return True

    def remove(self, key: str) -> bool:
        """Mark a key as deleted (lazy deletion)."""
        if key not in self.key_to_idx:
            return False

        # Mark the index as deleted BEFORE removing from key_to_idx
        idx = self.key_to_idx[key]
        self.deleted_idxs.add(idx)
        del self.key_to_idx[key]

        self._maybe_rebuild()
        return True

    def _maybe_rebuild(self) -> None:
        """Rebuild index if too many deletions have accumulated."""
        if not self.idx_to_key:
            return

        deletion_ratio = len(self.deleted_idxs) / len(self.idx_to_key)
        if deletion_ratio >= self._rebuild_threshold:
            _log_info("INDEX", f"Rebuilding index due to {len(self.deleted_idxs)} deletions ({deletion_ratio:.1%})")
            # Will be rebuilt on next search or explicitly via rebuild()
            self._needs_rebuild = True

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Search for similar vectors.
        Returns list of (key, similarity) tuples.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # Ensure query is 2D float32
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)
        query_vec = query_vec.astype(np.float32)

        # Search with extra results to account for deleted indices
        search_k = min(top_k + len(self.deleted_idxs), self.index.ntotal)

        # FAISS search returns (distances, indices)
        # For Inner Product, higher = more similar
        similarities, indices = self.index.search(query_vec, search_k)

        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if idx < 0 or idx >= len(self.idx_to_key):
                continue

            # Skip deleted indices
            if idx in self.deleted_idxs:
                continue

            key = self.idx_to_key[idx]

            # Skip if key no longer maps to this index (was updated)
            # This is a backup check - deleted_idxs should handle this
            if self.key_to_idx.get(key) != idx:
                continue

            results.append((key, float(sim)))

            if len(results) >= top_k:
                break

        return results

    @property
    def size(self) -> int:
        """Return number of active (non-deleted) vectors."""
        return len(self.key_to_idx)

    def clear(self) -> None:
        """Clear the entire index."""
        self.index = None
        self.key_to_idx.clear()
        self.idx_to_key.clear()
        self.deleted_idxs.clear()
        self._needs_rebuild = False


# Global HNSW index instance (None if FAISS not available)
_VECTOR_INDEX: Optional[HNSWIndex] = None


def _get_vector_index() -> Optional[HNSWIndex]:
    """Get or create the global vector index."""
    global _VECTOR_INDEX
    if not FAISS_AVAILABLE:
        return None
    if _VECTOR_INDEX is None:
        _VECTOR_INDEX = HNSWIndex(EMBED_DIM)
    return _VECTOR_INDEX


def _should_use_index() -> bool:
    """Determine if we should use the HNSW index for search."""
    if not FAISS_AVAILABLE:
        return False

    # Count vectors in memory
    vector_count = sum(1 for rec in _MEMORY.values()
                       if isinstance(rec, dict) and "embedding" in rec)

    return vector_count >= INDEX_THRESHOLD


def _consume_index_rebuild() -> None:
    """Rebuild the HNSW index if lazy deletions crossed the threshold.

    _maybe_rebuild only sets a flag; without this, ghost vectors from
    updates/appends accumulate until restart. Must hold _LOCK.
    """
    idx = _VECTOR_INDEX
    if idx is not None and idx._needs_rebuild:
        start = time.time()
        count = idx.build_from_memory(_MEMORY)
        _log_info("INDEX", "Rebuilt HNSW index after deletion threshold",
                  vectors=count, duration_ms=f"{(time.time() - start)*1000:.1f}")


# Exact dense + BM25 index used by search_text/search_keys/search_vectors/search_hybrid.
_HYBRID = HybridIndex(EMBED_DIM)


def _hybrid_synced() -> HybridIndex:
    """Sync the hybrid index with _MEMORY before a read. Must hold _LOCK."""
    changed = _HYBRID.sync(_MEMORY)
    if changed > 100:
        _log_info("INDEX", "Hybrid index resynced", changed=changed, rows=len(_HYBRID))
    return _HYBRID


def _record_filter(tags: Any, prefix: Any, exclude_trash: Any) -> Optional[Callable[[str], bool]]:
    """Key predicate for tag/prefix/trash filters, or None when nothing is filtered. Must hold _LOCK."""
    prefix = prefix if isinstance(prefix, str) else ""
    tag_set = {t.lower() for t in tags if isinstance(t, str) and t} if isinstance(tags, list) else set()
    exclude_trash = bool(exclude_trash) and not prefix.startswith("trash:")
    if not (tag_set or prefix or exclude_trash):
        return None

    def pred(key: str) -> bool:
        if prefix and not key.startswith(prefix):
            return False
        if exclude_trash and key.startswith("trash:"):
            return False
        if tag_set:
            meta = (_MEMORY.get(key) or {}).get("meta") or {}
            if not tag_set <= {str(t).lower() for t in meta.get("tags") or []}:
                return False
        return True

    return pred


# ============================================================
# LOGGING HELPERS
# ============================================================

def _log(level: str, component: str, message: str, **kwargs):
    """Structured logging helper."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items()) if kwargs else ""
    print(f"[{timestamp}] [{level}] [{component}] {message} {extra}".strip())


def _log_info(component: str, message: str, **kwargs):
    _log("INFO", component, message, **kwargs)


def _log_error(component: str, message: str, **kwargs):
    _log("ERROR", component, message, **kwargs)


def _log_debug(component: str, message: str, **kwargs):
    _log("DEBUG", component, message, **kwargs)


def _log_warn(component: str, message: str, **kwargs):
    _log("WARN", component, message, **kwargs)


# ============================================================
# CORE HELPERS
# ============================================================

def _build_meta(key: str, text: str, tags: Optional[List[str]] = None) -> Dict[str, Any]:
    """Build metadata for a vector memory entry.

    Tags are auto-extracted from key prefix (e.g., 'learn:topic' -> ['learn'])
    and merged with any explicit tags provided.
    """
    text_val = text or ""
    category = "generic"

    # Auto-extract tags from key prefix (supports nested like 'code:file:')
    auto_tags = []
    if ":" in key:
        parts = key.split(":")
        # Take prefix parts as tags (e.g., 'code:file:foo' -> ['code', 'file'])
        for part in parts[:-1]:  # Exclude the actual key name
            if part and part not in auto_tags:
                auto_tags.append(part)

    # Determine category from first prefix
    if key.startswith("lesson:"):
        category = "lesson"
    elif key.startswith("learn:"):
        category = "learn"
    elif key.startswith("rule:"):
        category = "rule"
    elif key.startswith("code:file:"):
        category = "code-file"
    elif key.startswith("code:patch:"):
        category = "code-patch"
    elif key.startswith("ctx:"):
        category = "context"
    elif key.startswith("story:"):
        category = "story"
    elif key.startswith("user:"):
        category = "user-memory"
    elif key.startswith("pref:"):
        category = "preference"
    elif key.startswith("session:"):
        category = "session"
    elif key.startswith("project:"):
        category = "project"
    elif key.startswith("tmp:") or key.startswith("scratch:"):
        category = "temporary"

    # Merge auto-extracted tags with explicit tags
    final_tags = auto_tags[:]
    if tags:
        for tag in tags:
            if tag and tag not in final_tags:
                final_tags.append(tag)

    return {
        "category": category,
        "tags": final_tags,
        "created_at": time.time(),
        "length": len(text_val),
        "word_count": len(text_val.split()),
    }


def _cosine(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors using numpy."""
    if not a or not b or len(a) != len(b):
        return 0.0
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    dot = np.dot(a_arr, b_arr)
    mag_a = np.linalg.norm(a_arr) or 1.0
    mag_b = np.linalg.norm(b_arr) or 1.0
    return float(dot / (mag_a * mag_b))


def _cosine_with_normalized(query_vec: np.ndarray, stored_vec: List[float]) -> float:
    """
    Fast cosine similarity when stored_vec is already normalized (mag=1.0).
    Only computes dot product since stored embeddings are pre-normalized.
    """
    stored_arr = np.asarray(stored_vec, dtype=np.float64)
    return float(np.dot(query_vec, stored_arr))


def _format_recency(timestamp: float) -> str:
    """
    Format a timestamp as a human-readable relative time string.
    E.g., "3 minutes ago", "2 hours ago", "yesterday", "5 days ago"
    """
    if timestamp <= 0:
        return "unknown"

    now = time.time()
    delta = now - timestamp

    if delta < 0:
        return "in the future"
    elif delta < 60:
        return "just now"
    elif delta < 3600:  # < 1 hour
        minutes = int(delta / 60)
        return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
    elif delta < 86400:  # < 1 day
        hours = int(delta / 3600)
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    elif delta < 172800:  # < 2 days
        return "yesterday"
    elif delta < 604800:  # < 1 week
        days = int(delta / 86400)
        return f"{days} days ago"
    elif delta < 2592000:  # < 30 days
        weeks = int(delta / 604800)
        return f"{weeks} week{'s' if weeks != 1 else ''} ago"
    elif delta < 31536000:  # < 1 year
        months = int(delta / 2592000)
        return f"{months} month{'s' if months != 1 else ''} ago"
    else:
        years = int(delta / 31536000)
        return f"{years} year{'s' if years != 1 else ''} ago"


def _dump_all_unlocked() -> Dict[str, Any]:
    """Return a full copy of all stored records (must hold _LOCK)."""
    return dict(_MEMORY)


def _load_all_unlocked(data: Dict[str, Any]) -> bool:
    """Replace all stored records with provided dict (must hold _LOCK)."""
    global DIRTY_OPS, _APPROX_TOTAL_BYTES
    if not isinstance(data, dict):
        return False
    _MEMORY.clear()
    _APPROX_TOTAL_BYTES = 0
    for k, v in data.items():
        _MEMORY[k] = v
        _APPROX_TOTAL_BYTES += _estimate_size(v)
    DIRTY_OPS += 1
    return True


# ============================================================
# RESOURCE LIMITS
# ============================================================

def _estimate_size(obj: Any) -> int:
    """Estimate object size in bytes via JSON serialization."""
    try:
        return len(json.dumps(obj))
    except Exception:
        return 0


def _get_value_bytes(value: Any) -> int:
    """Get serialized size of a value."""
    try:
        return len(json.dumps(value))
    except Exception:
        return 0


def _make_resource_error(code: str, message: str) -> Dict[str, Any]:
    """Create a structured resource limit error."""
    return {
        "code": "resource_limit",
        "type": code,
        "message": message
    }


def _check_key_limit(is_new_key: bool) -> Optional[Dict[str, Any]]:
    """Check if adding a new key would exceed MAX_KEYS."""
    if not ENABLE_LIMITS:
        return None
    if is_new_key and len(_MEMORY) >= MAX_KEYS:
        return _make_resource_error(
            "too_many_keys",
            f"Key limit exceeded (max={MAX_KEYS}, current={len(_MEMORY)})"
        )
    return None


def _check_value_size(value: Any) -> Optional[Dict[str, Any]]:
    """Check if a value exceeds MAX_VALUE_BYTES."""
    if not ENABLE_LIMITS:
        return None
    value_bytes = _get_value_bytes(value)
    if value_bytes > MAX_VALUE_BYTES:
        return _make_resource_error(
            "value_too_large",
            f"Value size {value_bytes} bytes exceeds limit of {MAX_VALUE_BYTES} bytes"
        )
    return None


def _check_total_size(additional_bytes: int) -> Optional[Dict[str, Any]]:
    """Check if adding bytes would exceed MAX_TOTAL_BYTES."""
    if not ENABLE_LIMITS:
        return None
    projected_total = _APPROX_TOTAL_BYTES + additional_bytes
    if projected_total > MAX_TOTAL_BYTES:
        return _make_resource_error(
            "total_size_exceeded",
            f"Total memory {projected_total} bytes would exceed limit of {MAX_TOTAL_BYTES} bytes"
        )
    return None


def _validate_single_write(key: str, value: Any) -> Optional[Dict[str, Any]]:
    """
    Validate a single write operation against all resource limits.
    Returns error dict if validation fails, None if OK.
    Must be called while holding _LOCK.
    """
    is_new_key = key not in _MEMORY

    # Check key count limit
    error = _check_key_limit(is_new_key)
    if error:
        return error

    # Check value size limit
    error = _check_value_size(value)
    if error:
        return error

    # Check total size limit (only for new keys or size increases)
    new_size = _get_value_bytes(value)
    if is_new_key:
        error = _check_total_size(new_size)
        if error:
            return error
    else:
        # For updates, check the delta
        old_size = _get_value_bytes(_MEMORY.get(key))
        delta = new_size - old_size
        if delta > 0:
            error = _check_total_size(delta)
            if error:
                return error

    return None


def _validate_batch_write(items: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Validate a batch write operation against all resource limits.
    Checks ALL items as if they will all succeed.
    Returns error dict if validation fails, None if OK.
    Must be called while holding _LOCK.
    """
    if not ENABLE_LIMITS:
        return None

    # Count new keys and calculate total new bytes
    new_key_count = 0
    total_new_bytes = 0
    total_delta_bytes = 0

    for item in items:
        key = item.get("key")
        value = item.get("value")

        if not isinstance(key, str):
            return _make_resource_error("invalid_key", f"Invalid key type: {type(key)}")

        # Check individual value size
        value_bytes = _get_value_bytes(value)
        if value_bytes > MAX_VALUE_BYTES:
            return _make_resource_error(
                "value_too_large",
                f"Value for key '{key}' is {value_bytes} bytes, exceeds limit of {MAX_VALUE_BYTES}"
            )

        is_new = key not in _MEMORY
        if is_new:
            new_key_count += 1
            total_new_bytes += value_bytes
        else:
            old_size = _get_value_bytes(_MEMORY.get(key))
            total_delta_bytes += (value_bytes - old_size)

    # Check key count limit
    if len(_MEMORY) + new_key_count > MAX_KEYS:
        return _make_resource_error(
            "too_many_keys",
            f"Batch would create {new_key_count} new keys, exceeding limit "
            f"(current={len(_MEMORY)}, max={MAX_KEYS})"
        )

    # Check total size limit
    projected_total = _APPROX_TOTAL_BYTES + total_new_bytes + total_delta_bytes
    if projected_total > MAX_TOTAL_BYTES:
        return _make_resource_error(
            "total_size_exceeded",
            f"Batch would increase total to {projected_total} bytes, "
            f"exceeding limit of {MAX_TOTAL_BYTES}"
        )

    return None


# ============================================================
# ATOMIC WRITE HELPERS
# ============================================================

def _apply_single_write(key: str, value: Any) -> None:
    """
    Apply a single write to _MEMORY and update tracking.
    Must be called while holding _LOCK after validation passes.
    """
    global DIRTY_OPS, _APPROX_TOTAL_BYTES

    is_new = key not in _MEMORY
    new_size = _get_value_bytes(value)

    if is_new:
        _APPROX_TOTAL_BYTES += new_size
    else:
        old_size = _get_value_bytes(_MEMORY.get(key))
        _APPROX_TOTAL_BYTES += (new_size - old_size)

    _MEMORY[key] = value
    DIRTY_OPS += 1


def _apply_single_delete(key: str) -> bool:
    """
    Apply a single delete to _MEMORY and update tracking.
    Returns True if key existed.
    Must be called while holding _LOCK.
    """
    global DIRTY_OPS, _APPROX_TOTAL_BYTES

    if key not in _MEMORY:
        return False

    old_size = _get_value_bytes(_MEMORY[key])
    _APPROX_TOTAL_BYTES = max(0, _APPROX_TOTAL_BYTES - old_size)
    del _MEMORY[key]
    DIRTY_OPS += 1
    return True


def _apply_batch_write(items: List[Dict[str, Any]]) -> int:
    """
    Apply a batch write to _MEMORY atomically.
    Must be called while holding _LOCK after validation passes.
    Returns count of items written.
    """
    global DIRTY_OPS, _APPROX_TOTAL_BYTES

    count = 0
    for item in items:
        key = item["key"]
        value = item["value"]

        is_new = key not in _MEMORY
        new_size = _get_value_bytes(value)

        if is_new:
            _APPROX_TOTAL_BYTES += new_size
        else:
            old_size = _get_value_bytes(_MEMORY.get(key))
            _APPROX_TOTAL_BYTES += (new_size - old_size)

        _MEMORY[key] = value
        count += 1

    if count > 0:
        DIRTY_OPS += count

    return count


def _apply_batch_delete(keys: List[str]) -> List[str]:
    """
    Apply a batch delete to _MEMORY atomically.
    Must be called while holding _LOCK.
    Returns list of actually deleted keys.
    """
    global DIRTY_OPS, _APPROX_TOTAL_BYTES

    deleted = []
    for key in keys:
        if key in _MEMORY:
            old_size = _get_value_bytes(_MEMORY[key])
            _APPROX_TOTAL_BYTES = max(0, _APPROX_TOTAL_BYTES - old_size)
            del _MEMORY[key]
            deleted.append(key)

    if deleted:
        DIRTY_OPS += len(deleted)

    return deleted


# ============================================================
# AUTO-FLUSH / PERSISTENCE
# ============================================================

async def _flush_to_disk() -> bool:
    """
    Flush memory to disk atomically.
    Uses write-to-temp + rename pattern for crash safety.
    """
    global _LAST_FLUSH_TIME, DIRTY_OPS

    flush_start = time.time()

    try:
        async with _LOCK:
            if DIRTY_OPS == 0:
                _log_debug("FLUSH", "No dirty operations, skipping flush")
                return True
            data = _dump_all_unlocked()
            key_count = len(data)
            ops_to_flush = DIRTY_OPS

        # Ensure directory exists
        AUTO_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)

        # Atomic write: write to temp file, then rename
        temp_path = AUTO_SAVE_PATH.with_suffix('.tmp')
        payload = json.dumps(data)

        # Write to temp file asynchronously to avoid blocking the loop
        async with aiofiles.open(temp_path, 'wb') as f:
            await f.write(payload)
            await f.flush()
            await asyncio.to_thread(os.fsync, f.fileno())

        # Atomic rename
        os.replace(temp_path, AUTO_SAVE_PATH)

        # Update state after successful flush. Decrement by the flushed
        # snapshot count instead of zeroing: writes that landed while the
        # file was being written are not in this flush and must stay dirty,
        # otherwise the DIRTY_OPS == 0 short-circuit (auto-flush, force_save,
        # shutdown) would skip them forever.
        async with _LOCK:
            DIRTY_OPS = max(0, DIRTY_OPS - ops_to_flush)

        _LAST_FLUSH_TIME = time.time()
        flush_duration = _LAST_FLUSH_TIME - flush_start

        _log_info("FLUSH", "Flush completed successfully",
                  keys=key_count,
                  ops_flushed=ops_to_flush,
                  duration_ms=f"{flush_duration*1000:.1f}",
                  path=str(AUTO_SAVE_PATH))
        return True

    except Exception as e:
        _log_error("FLUSH", f"Flush failed: {e}")
        traceback.print_exc()

        # Clean up temp file if it exists
        try:
            temp_path = AUTO_SAVE_PATH.with_suffix('.tmp')
            if temp_path.exists():
                temp_path.unlink()
        except Exception:
            pass

        return False


async def auto_flush_task() -> None:
    """
    Background task that periodically flushes memory to disk.
    Runs while server is active, checks dirty ops and time interval.
    """
    global SHUTTING_DOWN

    _log_info("AUTO-FLUSH", "Starting auto-flush task",
              interval_seconds=AUTO_SAVE_INTERVAL_SECONDS,
              max_dirty_ops=MAX_DIRTY_OPS_BEFORE_FLUSH)

    while not SHUTTING_DOWN:
        try:
            # Sleep for the configured interval
            await asyncio.sleep(AUTO_SAVE_INTERVAL_SECONDS)

            if SHUTTING_DOWN:
                _log_info("AUTO-FLUSH", "Shutdown detected, exiting flush loop")
                break

            if not AUTO_SAVE_ENABLED:
                continue

            # Check if we have dirty operations to flush
            async with _LOCK:
                current_dirty_ops = DIRTY_OPS

            if current_dirty_ops > 0:
                _log_info("AUTO-FLUSH", "Triggering periodic flush",
                          dirty_ops=current_dirty_ops)
                success = await _flush_to_disk()
                if not success:
                    _log_error("AUTO-FLUSH", "Periodic flush failed, will retry next interval")
            else:
                _log_debug("AUTO-FLUSH", "No dirty operations, skipping flush")

        except asyncio.CancelledError:
            _log_info("AUTO-FLUSH", "Task cancelled")
            break
        except Exception as e:
            _log_error("AUTO-FLUSH", f"Unexpected error in flush loop: {e}")
            traceback.print_exc()
            # Continue running unless shutdown is requested
            if SHUTTING_DOWN:
                break

    _log_info("AUTO-FLUSH", "Auto-flush task exiting")


async def _maybe_flush_on_dirty_threshold() -> None:
    """
    Check if dirty ops exceed threshold and trigger immediate flush if so.
    Called after write operations.
    """
    if not AUTO_SAVE_ENABLED:
        return

    async with _LOCK:
        current_dirty = DIRTY_OPS

    if current_dirty >= MAX_DIRTY_OPS_BEFORE_FLUSH:
        _log_info("AUTO-FLUSH", "Dirty ops threshold reached, triggering immediate flush",
                  dirty_ops=current_dirty,
                  threshold=MAX_DIRTY_OPS_BEFORE_FLUSH)
        await _flush_to_disk()


async def load_from_autosave() -> bool:
    """Load memory from autosave file on startup."""
    global DIRTY_OPS, _APPROX_TOTAL_BYTES

    if not AUTO_SAVE_PATH.exists():
        _log_info("STARTUP", "No autosave file found, starting with empty memory",
                  path=str(AUTO_SAVE_PATH))
        return False

    try:
        _log_info("STARTUP", "Loading from autosave file", path=str(AUTO_SAVE_PATH))

        with open(AUTO_SAVE_PATH, 'rb') as f:
            data = json.loads(f.read())

        async with _LOCK:
            success = _load_all_unlocked(data)
            DIRTY_OPS = 0  # Just loaded, nothing dirty yet
            if success:
                hybrid_start = time.time()
                rows = _HYBRID.sync(_MEMORY)
                _log_info("STARTUP", f"Built hybrid index with {rows} rows",
                          duration_ms=f"{(time.time() - hybrid_start)*1000:.1f}")

        if success:
            _log_info("STARTUP", f"Restored {len(data)} keys from autosave",
                      keys=len(data),
                      approx_bytes=_APPROX_TOTAL_BYTES)

            # Build HNSW index if FAISS available and we have enough vectors
            if FAISS_AVAILABLE:
                idx = _get_vector_index()
                if idx is not None:
                    index_start = time.time()
                    indexed_count = idx.build_from_memory(_MEMORY)
                    index_duration = time.time() - index_start
                    if indexed_count > 0:
                        _log_info("STARTUP", f"Built HNSW index with {indexed_count} vectors",
                                  vectors=indexed_count,
                                  duration_ms=f"{index_duration*1000:.1f}")
                    else:
                        _log_info("STARTUP", "No vectors to index")
            else:
                _log_info("STARTUP", "FAISS not available, using linear scan for searches")

        return success

    except Exception as e:
        _log_error("STARTUP", f"Failed to load autosave: {e}")
        traceback.print_exc()
        return False


# ============================================================
# GRACEFUL SHUTDOWN
# ============================================================

async def graceful_shutdown() -> None:
    """Perform cleanup before shutdown."""
    global SHUTTING_DOWN

    SHUTTING_DOWN = True
    _log_info("SHUTDOWN", "Graceful shutdown initiated...")

    # Cancel auto-flush task
    if _AUTO_FLUSH_TASK is not None and not _AUTO_FLUSH_TASK.done():
        _log_info("SHUTDOWN", "Cancelling auto-flush task")
        _AUTO_FLUSH_TASK.cancel()
        try:
            await _AUTO_FLUSH_TASK
        except asyncio.CancelledError:
            pass

    # Close server
    if _SERVER is not None:
        _log_info("SHUTDOWN", "Closing server")
        _SERVER.close()
        try:
            await _SERVER.wait_closed()
        except Exception as e:
            _log_error("SHUTDOWN", f"Error closing server: {e}")

    # Final flush
    async with _LOCK:
        final_dirty_ops = DIRTY_OPS

    if final_dirty_ops > 0:
        _log_info("SHUTDOWN", f"Performing final flush ({final_dirty_ops} dirty ops)")
        success = await _flush_to_disk()
        if success:
            _log_info("SHUTDOWN", "Final flush completed successfully")
        else:
            _log_error("SHUTDOWN", "Final flush FAILED - data may be lost!")
    else:
        _log_info("SHUTDOWN", "No dirty operations, skipping final flush")

    # Clean up any temporary files
    try:
        temp_path = AUTO_SAVE_PATH.with_suffix('.tmp')
        if temp_path.exists():
            temp_path.unlink()
            _log_info("SHUTDOWN", "Cleaned up temporary file")
    except Exception as e:
        _log_warn("SHUTDOWN", f"Failed to clean up temp file: {e}")

    _log_info("SHUTDOWN", "Shutdown complete")


def _setup_signal_handlers(loop: asyncio.AbstractEventLoop) -> None:
    """Set up signal handlers for graceful shutdown.

    Uses loop.add_signal_handler on Unix, signal.signal on Windows.
    """
    import sys

    def signal_handler(sig):
        sig_name = signal.Signals(sig).name
        _log_info("SIGNAL", f"Received {sig_name}, initiating shutdown")

        global SHUTTING_DOWN
        SHUTTING_DOWN = True

        # Schedule graceful shutdown
        asyncio.ensure_future(graceful_shutdown(), loop=loop)

    if sys.platform == "win32":
        # Windows: use signal.signal() instead of loop.add_signal_handler()
        def win_handler(signum, frame):
            signal_handler(signum)

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, win_handler)
                _log_info("STARTUP", f"Registered Windows handler for {signal.Signals(sig).name}")
            except Exception as e:
                _log_warn("STARTUP", f"Could not register handler for {signal.Signals(sig).name}: {e}")
    else:
        # Unix: use loop.add_signal_handler()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, lambda s=sig: signal_handler(s))
                _log_info("STARTUP", f"Registered handler for {signal.Signals(sig).name}")
            except NotImplementedError:
                _log_warn("STARTUP", f"Could not register handler for {signal.Signals(sig).name} (not supported)")


# ============================================================
# REQUEST HANDLER
# ============================================================

async def _rewrite_record_text(
    key: str, old_meta: Optional[Dict[str, Any]], new_text: str, counter: str, tags: Optional[List[str]] = None
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Re-embed and store new_text as key's record; old_meta None creates it. Returns (value, error). Must hold _LOCK."""
    embedding = await _embed_long_text_async(new_text)
    if not embedding:
        return None, {"type": "embed_failed", "message": "Failed to generate embedding"}
    if old_meta is None:
        meta = _build_meta(key, new_text, tags)
        meta["updated_at"] = meta["created_at"]
        meta[counter] = 1
    else:
        meta = dict(old_meta)
        meta["length"] = len(new_text)
        meta["word_count"] = len(new_text.split())
        meta["updated_at"] = time.time()
        meta[counter] = int(old_meta.get(counter, 0)) + 1
        meta.setdefault("created_at", meta["updated_at"])
        defaults = _build_meta(key, "", None)
        meta.setdefault("category", defaults["category"])
        meta.setdefault("tags", defaults["tags"])
    value = {"text": new_text, "embedding": embedding, "meta": meta}
    error = _validate_single_write(key, value)
    if error:
        return None, error
    _apply_single_write(key, value)
    idx = _get_vector_index()
    if idx is not None:
        idx.add(key, embedding)
    return value, None


async def handle_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Handle a single TCP request."""
    peer = writer.get_extra_info("peername")
    request_start = time.time()

    # Disable Nagle for lower latency
    sock = writer.get_extra_info("socket")
    if sock is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass

    try:
        line = await reader.readline()
        if not line:
            writer.close()
            await writer.wait_closed()
            return

        try:
            request = json.loads(line.decode("utf-8"))
        except Exception as e:
            _log_error("REQUEST", f"Invalid JSON: {e}", peer=peer)
            resp = {"id": None, "result": None, "error": {"code": "parse_error", "message": str(e)}}
            await _send_response(writer, resp)
            return

        method = request.get("method")
        params = request.get("params", {}) or {}
        req_id = request.get("id")

        response: Dict[str, Any] = {"id": req_id, "result": None, "error": None}
        is_write_op = False

        try:
            # Pre-embed query text for read-only search methods BEFORE taking
            # the global lock. The embed is a network round-trip (up to ~30s
            # with retries when the embed server hangs); under the lock it
            # stalls every other request, and the sync variant would freeze
            # the whole event loop.
            query_arr: Optional[np.ndarray] = None
            if method in ("search_text", "search_keys", "search_hybrid", "find_similar_thoughts"):
                _q = params.get("query", "")
                if isinstance(_q, str) and _q.strip():
                    query_arr = np.asarray(await _embed_query_async(_q), dtype=np.float32)
            elif method == "init_conversation":
                _ctx = params.get("context", "")
                if isinstance(_ctx, str) and _ctx.strip():
                    query_arr = np.asarray(await _embed_query_async(_ctx), dtype=np.float32)

            async with _LOCK:
                # ==================== READ OPERATIONS ====================
                if method == "get":
                    key = params.get("key")
                    response["result"] = _MEMORY.get(key)
                    _log_debug("REQUEST", f"get key={key}", found=key in _MEMORY)

                elif method == "keys":
                    response["result"] = list(_MEMORY.keys())
                    _log_debug("REQUEST", "keys", count=len(_MEMORY))

                elif method == "get_vector":
                    key = params.get("key")
                    rec = _MEMORY.get(key)
                    emb = rec.get("embedding") if isinstance(rec, dict) else None
                    response["result"] = emb
                    _log_debug("REQUEST", f"get_vector key={key}", found=emb is not None)

                elif method == "get_record":
                    key = params.get("key")
                    response["result"] = _MEMORY.get(key)
                    _log_debug("REQUEST", f"get_record key={key}", found=key in _MEMORY)

                elif method == "list_with_previews":
                    # Efficient list operation - returns keys with preview/meta in single call
                    # Avoids N+1 queries from client doing keys() then get_record() per key
                    prefix = params.get("prefix", "") or ""
                    limit = max(1, min(int(params.get("limit", 100)), MAX_KEYS))
                    preview_chars = max(0, min(int(params.get("preview_chars", 200)), 1000))
                    sort_by = params.get("sort_by", "")  # "date" or "key", empty = insertion order
                    pred = _record_filter(params.get("tags"), prefix, params.get("exclude_trash", False))

                    items = []
                    for key, rec in _MEMORY.items():
                        if not isinstance(rec, dict) or "embedding" not in rec:
                            continue
                        if pred is not None and not pred(key):
                            continue
                        text = rec.get("text", "") or ""
                        items.append({
                            "key": key,
                            "preview": text[:preview_chars] if preview_chars > 0 else "",
                            "meta": rec.get("meta", {}) or {},
                        })

                    # Filter and sort before the limit so the right items survive it
                    if sort_by == "date":
                        items.sort(key=lambda x: x["meta"].get("created_at", 0), reverse=True)
                    elif sort_by == "key":
                        items.sort(key=lambda x: x["key"])

                    total = len(items)
                    items = items[:limit]

                    response["result"] = {"items": items, "truncated": total > limit, "total": total, "filtered": True}
                    _log_debug("REQUEST", "list_with_previews", prefix=prefix[:20], count=len(items), total=total, sort_by=sort_by)

                elif method == "dump_all":
                    response["result"] = _dump_all_unlocked()
                    _log_debug("REQUEST", "dump_all", keys=len(_MEMORY))

                elif method == "search_vectors":
                    query_vec = params.get("query_vec") or []
                    top_k = max(0, min(int(params.get("top_k", 5)), 10000))
                    idx = _hybrid_synced()
                    if len(query_vec) != idx.dim:
                        response["error"] = _make_resource_error(
                            "validation",
                            f"query_vec must have {idx.dim} dimensions, got {len(query_vec)}"
                        )
                    else:
                        scores = idx.search_dense(np.asarray(query_vec, dtype=np.float32), top_k)
                        response["result"] = scores
                        _log_debug("REQUEST", "search_vectors", top_k=top_k, results=len(scores))

                elif method == "search_text":
                    # Text-based semantic search - embeds query then searches
                    query = params.get("query", "")
                    top_k = max(0, min(int(params.get("top_k", 5)), 10000))
                    threshold = float(params.get("threshold", 0.0))
                    key_prefix = params.get("key_prefix", "") or ""

                    if not query or not query.strip():
                        response["error"] = _make_resource_error(
                            "validation",
                            "query must be a non-empty string"
                        )
                    else:
                        idx = _hybrid_synced()
                        pred = _record_filter(params.get("tags"), key_prefix, params.get("exclude_trash", True))
                        scores = []
                        for key, sim in idx.search_dense(query_arr, top_k, idx.mask(pred), threshold):
                            rec = _MEMORY.get(key) or {}
                            scores.append({
                                "key": key,
                                "similarity": sim,
                                "text": rec.get("text", ""),
                                "meta": rec.get("meta", {})
                            })
                        response["result"] = {"items": scores}
                        _log_debug("REQUEST", "search_text", query=query[:50], top_k=top_k, threshold=threshold, results=len(scores))

                elif method == "search_keys":
                    # Prefetch-only search - returns only keys and scores (no text/meta)
                    query = params.get("query", "")
                    top_k = max(0, min(int(params.get("top_k", 10)), 10000))
                    threshold = float(params.get("threshold", 0.0))
                    key_prefix = params.get("key_prefix", "") or ""
                    include_recency = params.get("include_recency", False)

                    if not query or not query.strip():
                        response["error"] = _make_resource_error(
                            "validation",
                            "query must be a non-empty string"
                        )
                    else:
                        idx = _hybrid_synced()
                        pred = _record_filter(params.get("tags"), key_prefix, params.get("exclude_trash", True))
                        scores = []
                        for key, sim in idx.search_dense(query_arr, top_k, idx.mask(pred), threshold):
                            item = {"key": key, "score": round(sim, 4)}
                            if include_recency:
                                meta = (_MEMORY.get(key) or {}).get("meta", {}) or {}
                                item["recency"] = _format_recency(meta.get("created_at", 0))
                            scores.append(item)
                        response["result"] = {"keys": scores}
                        _log_debug("REQUEST", "search_keys", results=len(scores))

                elif method == "search_hybrid":
                    # Every item carries its true cosine, so similarity thresholds still work for keyword-only hits
                    query = params.get("query", "")
                    n_dense = max(1, min(int(params.get("n_dense", 12)), 1000))
                    n_lex = max(0, min(int(params.get("n_lex", 12)), 1000))

                    if not query or not query.strip():
                        response["error"] = _make_resource_error(
                            "validation",
                            "query must be a non-empty string"
                        )
                    else:
                        idx = _hybrid_synced()
                        pred = _record_filter(params.get("tags"), params.get("prefix", "") or "",
                                              params.get("exclude_trash", True))
                        items = idx.search_hybrid(query_arr, query, n_dense, n_lex, idx.mask(pred))
                        for item in items:
                            rec = _MEMORY.get(item["key"]) or {}
                            item["text"] = rec.get("text", "")
                            item["meta"] = rec.get("meta", {})
                        response["result"] = {"items": items}
                        _log_debug("REQUEST", "search_hybrid", query=query[:50], results=len(items))

                # ==================== WRITE OPERATIONS (ATOMIC) ====================
                elif method == "set":
                    key = params.get("key")
                    value = params.get("value")

                    # Validate before mutating
                    error = _validate_single_write(key, value)
                    if error:
                        response["error"] = error
                        _log_warn("REQUEST", f"set rejected: {error['message']}", key=key)
                    else:
                        _apply_single_write(key, value)
                        # Keep the index in step: a raw set can overwrite a
                        # vector record (stale entry) or itself carry one.
                        idx = _get_vector_index()
                        if idx is not None:
                            emb = value.get("embedding") if isinstance(value, dict) else None
                            if isinstance(emb, list) and emb:
                                idx.add(key, emb)
                            elif key in idx.key_to_idx:
                                idx.remove(key)
                        response["result"] = True
                        is_write_op = True
                        _log_debug("REQUEST", f"set key={key}", size=_get_value_bytes(value))

                elif method == "upsert":
                    key = params.get("key")
                    text = params.get("text")
                    embedding = params.get("embedding")
                    allow_overwrite = params.get("allow_overwrite", True)
                    tags = params.get("tags")  # Optional explicit tags

                    # If embedding is provided, build the standard record shape; otherwise allow raw value
                    if embedding is not None:
                        meta = _build_meta(key, text or "", tags)
                        value = {"text": text, "embedding": embedding, "meta": meta}
                    else:
                        value = params.get("value") or text

                    # Validate before mutating
                    error = _validate_single_write(key, value)
                    if error:
                        response["error"] = error
                        _log_warn("REQUEST", f"upsert rejected: {error['message']}", key=key)
                    else:
                        existed = key in _MEMORY
                        if existed and not allow_overwrite:
                            response["error"] = {
                                "type": "already_exists",
                                "message": f"Key '{key}' already exists (overwrite not allowed)"
                            }
                            _log_warn("REQUEST", "upsert rejected: already exists", key=key)
                        else:
                            _apply_single_write(key, value)
                            # Update HNSW index if embedding was provided
                            if embedding is not None:
                                idx = _get_vector_index()
                                if idx is not None:
                                    idx.add(key, embedding)
                            else:
                                # Raw-value upsert over a vector record:
                                # drop the stale index entry.
                                idx = _get_vector_index()
                                if idx is not None and key in idx.key_to_idx:
                                    idx.remove(key)
                            response["result"] = {"overwritten": existed}
                            is_write_op = True
                            _log_debug("REQUEST", f"upsert key={key}",
                                       size=_get_value_bytes(value),
                                       overwritten=existed)

                elif method == "add":
                    # Convenience method: embed text then upsert (like ops.mem_add)
                    key = params.get("key")
                    text = params.get("text")
                    allow_overwrite = params.get("allow_overwrite", params.get("overwrite", False))
                    user_meta = params.get("metadata", {})
                    tags = params.get("tags")  # Optional explicit tags

                    if not key or not isinstance(key, str):
                        response["error"] = {"type": "validation", "message": "key must be a non-empty string"}
                    elif not text or not isinstance(text, str):
                        response["error"] = {"type": "validation", "message": "text must be a non-empty string"}
                    else:
                        # Embed the text (token-aware + async to keep the
                        # event loop responsive during multi-chunk embeds)
                        embedding = await _embed_long_text_async(text)
                        if not embedding:
                            response["error"] = {"type": "embed_failed", "message": "Failed to generate embedding"}
                        else:
                            # Build record with metadata (includes auto-extracted + explicit tags)
                            meta = _build_meta(key, text, tags)
                            if user_meta:
                                meta.update(user_meta)
                            value = {"text": text, "embedding": embedding, "meta": meta}

                            # Validate
                            error = _validate_single_write(key, value)
                            if error:
                                response["error"] = error
                                _log_warn("REQUEST", f"add rejected: {error['message']}", key=key)
                            else:
                                existed = key in _MEMORY
                                if existed and not allow_overwrite:
                                    response["error"] = {
                                        "type": "already_exists",
                                        "message": f"Key '{key}' already exists (overwrite not allowed)"
                                    }
                                else:
                                    _apply_single_write(key, value)
                                    idx = _get_vector_index()
                                    if idx is not None:
                                        idx.add(key, embedding)
                                    response["result"] = {"success": True, "key": key, "overwritten": existed}
                                    is_write_op = True
                                    _log_debug("REQUEST", f"add key={key}", size=len(text), overwritten=existed)

                elif method == "append":
                    # Server-side append: caller sends only the new fragment, server
                    # concatenates with existing text, re-embeds the combined result,
                    # and writes back atomically. Saves enormous LLM token cost on
                    # large rolling documents (timelines, session logs).
                    key = params.get("key")
                    text = params.get("text")
                    separator = params.get("separator", "\n\n")
                    create_if_missing = params.get("create_if_missing", True)
                    tags = params.get("tags")  # Only honored on create

                    if not key or not isinstance(key, str):
                        response["error"] = {"type": "validation", "message": "key must be a non-empty string"}
                    elif not isinstance(text, str) or not text:
                        response["error"] = {"type": "validation", "message": "text must be a non-empty string"}
                    elif not isinstance(separator, str):
                        response["error"] = {"type": "validation", "message": "separator must be a string"}
                    else:
                        existing = _MEMORY.get(key)
                        created = existing is None
                        if created and not create_if_missing:
                            response["error"] = {
                                "type": "not_found",
                                "message": f"Key '{key}' does not exist (create_if_missing=False)"
                            }
                        elif (not created) and (not isinstance(existing, dict) or "text" not in existing):
                            response["error"] = {
                                "type": "incompatible_record_type",
                                "message": f"Key '{key}' holds a raw value, not a vector record. Cannot append."
                            }
                        else:
                            # Build combined text
                            if created:
                                combined_text = text
                            else:
                                old_text = existing.get("text") or ""
                                # Skip separator if old_text is empty
                                combined_text = (old_text + separator + text) if old_text else text

                            # Re-embed combined text via the Qwen3-4B server. Long
                            # documents are chunked client-side (see
                            # qwen_client.embed_long_text_async) and fused via
                            # length-weighted mean of L2-normalized per-chunk
                            # vectors, which keeps a single append from blowing
                            # past the server's 7k-token per-slot hard cap.
                            # MUST stay await: a sync embed of a 50k-char doc
                            # would block the event loop for ~15s and starve
                            # the TCP accept loop, wedging the service.
                            embedding = await _embed_long_text_async(combined_text)
                            if not embedding:
                                response["error"] = {"type": "embed_failed", "message": "Failed to generate embedding"}
                            else:
                                # Build / update meta
                                if created:
                                    meta = _build_meta(key, combined_text, tags)
                                    meta["append_count"] = 1
                                    meta["updated_at"] = meta["created_at"]
                                else:
                                    old_meta = existing.get("meta") or {}
                                    meta = dict(old_meta)
                                    meta["length"] = len(combined_text)
                                    meta["word_count"] = len(combined_text.split())
                                    meta["updated_at"] = time.time()
                                    meta["append_count"] = int(old_meta.get("append_count", 0)) + 1
                                    if "created_at" not in meta:
                                        meta["created_at"] = meta["updated_at"]
                                    if "category" not in meta:
                                        meta["category"] = _build_meta(key, "", None)["category"]
                                    if "tags" not in meta:
                                        meta["tags"] = _build_meta(key, "", tags)["tags"]

                                value = {"text": combined_text, "embedding": embedding, "meta": meta}

                                error = _validate_single_write(key, value)
                                if error:
                                    response["error"] = error
                                    _log_warn("REQUEST", f"append rejected: {error['message']}", key=key)
                                else:
                                    _apply_single_write(key, value)
                                    idx = _get_vector_index()
                                    if idx is not None:
                                        idx.add(key, embedding)
                                    response["result"] = {
                                        "success": True,
                                        "key": key,
                                        "created": created,
                                        "appended_chars": len(text),
                                        "total_chars": len(combined_text),
                                        "total_bytes": _get_value_bytes(value),
                                        "append_count": meta["append_count"],
                                    }
                                    is_write_op = True
                                    _log_debug("REQUEST", f"append key={key}",
                                               appended=len(text),
                                               total=len(combined_text),
                                               count=meta["append_count"],
                                               created=created)

                elif method == "replace_section":
                    # In-place section replace using marker pair. Caller sends only
                    # the new content for the marked region; server re-embeds the
                    # full document and writes back. Default markers are HTML
                    # comments so they stay invisible in rendered markdown.
                    key = params.get("key")
                    start_marker = params.get("start_marker")
                    end_marker = params.get("end_marker")
                    new_content = params.get("new_content")
                    inclusive = bool(params.get("inclusive", False))
                    create_if_missing = bool(params.get("create_if_missing", False))

                    if not key or not isinstance(key, str):
                        response["error"] = {"type": "validation", "message": "key must be a non-empty string"}
                    elif not isinstance(start_marker, str) or not start_marker:
                        response["error"] = {"type": "validation", "message": "start_marker must be a non-empty string"}
                    elif not isinstance(end_marker, str) or not end_marker:
                        response["error"] = {"type": "validation", "message": "end_marker must be a non-empty string"}
                    elif start_marker == end_marker:
                        response["error"] = {"type": "validation", "message": "start_marker and end_marker must differ"}
                    elif not isinstance(new_content, str):
                        response["error"] = {"type": "validation", "message": "new_content must be a string"}
                    else:
                        existing = _MEMORY.get(key)
                        if existing is None:
                            response["error"] = {"type": "not_found", "message": f"Key '{key}' not found"}
                        elif not isinstance(existing, dict) or "text" not in existing:
                            response["error"] = {
                                "type": "incompatible_record_type",
                                "message": f"Key '{key}' holds a raw value, not a vector record. Cannot replace_section."
                            }
                        else:
                            old_text = existing.get("text") or ""
                            start_idx = old_text.find(start_marker)
                            section_created = False
                            replaced_bytes = 0

                            if start_idx == -1:
                                if create_if_missing:
                                    sep = "\n\n" if old_text else ""
                                    combined_text = old_text + sep + start_marker + new_content + end_marker
                                    section_created = True
                                else:
                                    response["error"] = {
                                        "type": "section_not_found",
                                        "message": f"start_marker '{start_marker}' not found in key '{key}'"
                                    }
                                    combined_text = None
                            else:
                                end_idx = old_text.find(end_marker, start_idx + len(start_marker))
                                if end_idx == -1:
                                    response["error"] = {
                                        "type": "section_unterminated",
                                        "message": f"end_marker '{end_marker}' not found after start_marker in key '{key}'"
                                    }
                                    combined_text = None
                                elif inclusive:
                                    replaced_bytes = (end_idx + len(end_marker)) - start_idx
                                    combined_text = old_text[:start_idx] + new_content + old_text[end_idx + len(end_marker):]
                                else:
                                    inner_start = start_idx + len(start_marker)
                                    replaced_bytes = end_idx - inner_start
                                    combined_text = old_text[:inner_start] + new_content + old_text[end_idx:]

                            if combined_text is not None:
                                embedding = await _embed_long_text_async(combined_text)
                                if not embedding:
                                    response["error"] = {"type": "embed_failed", "message": "Failed to generate embedding"}
                                else:
                                    old_meta = existing.get("meta") or {}
                                    meta = dict(old_meta)
                                    meta["length"] = len(combined_text)
                                    meta["word_count"] = len(combined_text.split())
                                    meta["updated_at"] = time.time()
                                    meta["section_edit_count"] = int(old_meta.get("section_edit_count", 0)) + 1
                                    if "created_at" not in meta:
                                        meta["created_at"] = meta["updated_at"]
                                    if "category" not in meta:
                                        meta["category"] = _build_meta(key, "", None)["category"]
                                    if "tags" not in meta:
                                        meta["tags"] = _build_meta(key, "", None)["tags"]

                                    value = {"text": combined_text, "embedding": embedding, "meta": meta}

                                    error = _validate_single_write(key, value)
                                    if error:
                                        response["error"] = error
                                        _log_warn("REQUEST", f"replace_section rejected: {error['message']}", key=key)
                                    else:
                                        _apply_single_write(key, value)
                                        idx = _get_vector_index()
                                        if idx is not None:
                                            idx.add(key, embedding)
                                        response["result"] = {
                                            "success": True,
                                            "key": key,
                                            "section_created": section_created,
                                            "replaced_bytes": replaced_bytes,
                                            "new_content_chars": len(new_content),
                                            "total_chars": len(combined_text),
                                            "total_bytes": _get_value_bytes(value),
                                            "section_edit_count": meta["section_edit_count"],
                                        }
                                        is_write_op = True
                                        _log_debug("REQUEST", f"replace_section key={key}",
                                                   replaced=replaced_bytes,
                                                   new=len(new_content),
                                                   total=len(combined_text),
                                                   created=section_created)

                elif method == "prepend":
                    key = params.get("key")
                    text = params.get("text")
                    separator = params.get("separator", "\n\n")
                    create_if_missing = params.get("create_if_missing", True)
                    existing = _MEMORY.get(key) if isinstance(key, str) else None

                    if not key or not isinstance(key, str):
                        response["error"] = {"type": "validation", "message": "key must be a non-empty string"}
                    elif not isinstance(text, str) or not text:
                        response["error"] = {"type": "validation", "message": "text must be a non-empty string"}
                    elif not isinstance(separator, str):
                        response["error"] = {"type": "validation", "message": "separator must be a string"}
                    elif existing is None and not create_if_missing:
                        response["error"] = {"type": "not_found", "message": f"Key '{key}' does not exist (create_if_missing=False)"}
                    elif existing is not None and (not isinstance(existing, dict) or "text" not in existing):
                        response["error"] = {"type": "incompatible_record_type", "message": f"Key '{key}' holds a raw value, not a vector record. Cannot prepend."}
                    else:
                        old_text = (existing.get("text") or "") if existing is not None else ""
                        combined_text = (text + separator + old_text) if old_text else text
                        old_meta = (existing.get("meta") or {}) if existing is not None else None
                        value, error = await _rewrite_record_text(key, old_meta, combined_text, "prepend_count", params.get("tags"))
                        if error:
                            response["error"] = error
                            _log_warn("REQUEST", f"prepend rejected: {error['message']}", key=key)
                        else:
                            response["result"] = {
                                "success": True,
                                "key": key,
                                "created": existing is None,
                                "prepended_chars": len(text),
                                "total_chars": len(combined_text),
                                "total_bytes": _get_value_bytes(value),
                                "prepend_count": value["meta"]["prepend_count"],
                            }
                            is_write_op = True
                            _log_debug("REQUEST", f"prepend key={key}", prepended=len(text), total=len(combined_text))

                elif method == "edit":
                    # Exact-text replacements: each old_text must match once unless replace_all; all-or-nothing.
                    key = params.get("key")
                    edits = params.get("edits")
                    existing = _MEMORY.get(key) if isinstance(key, str) else None

                    if not key or not isinstance(key, str):
                        response["error"] = {"type": "validation", "message": "key must be a non-empty string"}
                    elif not isinstance(edits, list) or not edits:
                        response["error"] = {"type": "validation", "message": "edits must be a non-empty list of {old_text, new_text, replace_all}"}
                    elif existing is None:
                        response["error"] = {"type": "not_found", "message": f"Key '{key}' not found"}
                    elif not isinstance(existing, dict) or "text" not in existing:
                        response["error"] = {"type": "incompatible_record_type", "message": f"Key '{key}' holds a raw value, not a vector record. Cannot edit."}
                    else:
                        original = existing.get("text") or ""
                        edited = original
                        replacements = 0
                        failure = None
                        for i, item in enumerate(edits):
                            old = item.get("old_text") if isinstance(item, dict) else None
                            new = item.get("new_text") if isinstance(item, dict) else None
                            if not isinstance(old, str) or not old or not isinstance(new, str):
                                failure = {"type": "validation", "message": f"edit {i}: needs a non-empty old_text and a new_text string", "edit_index": i}
                                break
                            count = edited.count(old)
                            if count == 0:
                                failure = {"type": "edit_not_found", "message": f"edit {i}: old_text not found (after the edits before it)", "edit_index": i}
                                break
                            if count > 1 and not item.get("replace_all"):
                                failure = {"type": "edit_ambiguous", "message": f"edit {i}: old_text matches {count} times; add context or set replace_all", "edit_index": i, "matches": count}
                                break
                            edited = edited.replace(old, new) if item.get("replace_all") else edited.replace(old, new, 1)
                            replacements += count if item.get("replace_all") else 1

                        if failure:
                            response["error"] = failure
                        elif not edited.strip():
                            response["error"] = {"type": "validation", "message": "the edits would leave the entry empty; use delete instead"}
                        elif edited == original:
                            response["result"] = {"success": True, "key": key, "changes_made": False, "total_chars": len(original)}
                        else:
                            value, error = await _rewrite_record_text(key, existing.get("meta") or {}, edited, "edit_count")
                            if error:
                                response["error"] = error
                                _log_warn("REQUEST", f"edit rejected: {error['message']}", key=key)
                            else:
                                response["result"] = {
                                    "success": True,
                                    "key": key,
                                    "changes_made": True,
                                    "edits_applied": len(edits),
                                    "replacements": replacements,
                                    "total_chars": len(edited),
                                    "total_bytes": _get_value_bytes(value),
                                    "edit_count": value["meta"]["edit_count"],
                                }
                                is_write_op = True
                                _log_debug("REQUEST", f"edit key={key}", edits=len(edits), total=len(edited))

                elif method == "set_vector":
                    key = params.get("key")
                    text = params.get("text")
                    embedding = params.get("embedding")
                    tags = params.get("tags")  # Optional explicit tags

                    meta = _build_meta(key, text, tags)
                    value = {"text": text, "embedding": embedding, "meta": meta}

                    # Validate before mutating
                    error = _validate_single_write(key, value)
                    if error:
                        response["error"] = error
                        _log_warn("REQUEST", f"set_vector rejected: {error['message']}", key=key)
                    else:
                        _apply_single_write(key, value)
                        # Update HNSW index if available
                        idx = _get_vector_index()
                        if idx is not None and embedding:
                            idx.add(key, embedding)
                        response["result"] = True
                        is_write_op = True
                        _log_debug("REQUEST", f"set_vector key={key}",
                                   text_len=len(text or ''),
                                   emb_len=len(embedding or []))

                elif method == "delete":
                    key = params.get("key")
                    existed = _apply_single_delete(key)
                    # Remove from HNSW index if it existed
                    if existed:
                        idx = _get_vector_index()
                        if idx is not None:
                            idx.remove(key)
                    response["result"] = existed
                    if existed:
                        is_write_op = True
                    _log_debug("REQUEST", f"delete key={key}", existed=existed)

                elif method == "load_all":
                    data = params.get("data")

                    # Validate data structure
                    if not isinstance(data, dict):
                        response["error"] = _make_resource_error(
                            "invalid_data",
                            "load_all requires a dict"
                        )
                        _log_warn("REQUEST", "load_all rejected: invalid data type")
                    else:
                        # Check limits for incoming data
                        if ENABLE_LIMITS and len(data) > MAX_KEYS:
                            response["error"] = _make_resource_error(
                                "too_many_keys",
                                f"load_all data has {len(data)} keys, exceeds limit of {MAX_KEYS}"
                            )
                            _log_warn("REQUEST", f"load_all rejected: too many keys ({len(data)})")
                        else:
                            loaded = _load_all_unlocked(data)
                            if loaded and FAISS_AVAILABLE:
                                # The index still describes the replaced
                                # dataset; rebuild it from the new one.
                                idx = _get_vector_index()
                                if idx is not None:
                                    rebuilt = idx.build_from_memory(_MEMORY)
                                    _log_info("REQUEST", "load_all rebuilt HNSW index", vectors=rebuilt)
                            response["result"] = loaded
                            is_write_op = True
                            _log_info("REQUEST", f"load_all completed", keys=len(data))

                # ==================== ATOMIC BATCH OPERATIONS ====================
                elif method == "atomic_rename":
                    old_key = params.get("old_key")
                    new_key = params.get("new_key")
                    overwrite = params.get("overwrite", False)

                    if old_key not in _MEMORY:
                        response["error"] = _make_resource_error(
                            "key_not_found",
                            f"Source key '{old_key}' not found"
                        )
                        _log_warn("REQUEST", f"atomic_rename rejected: source key not found",
                                  old_key=old_key)
                    elif not overwrite and new_key in _MEMORY:
                        response["error"] = _make_resource_error(
                            "key_exists",
                            f"Target key '{new_key}' already exists"
                        )
                        _log_warn("REQUEST", f"atomic_rename rejected: target exists",
                                  new_key=new_key)
                    else:
                        # Atomic rename: copy then delete
                        _MEMORY[new_key] = _MEMORY[old_key]
                        del _MEMORY[old_key]
                        # Keep HNSW mappings in step (same vector, new name);
                        # otherwise indexed search keeps serving the dead key.
                        idx = _get_vector_index()
                        if idx is not None:
                            if new_key in idx.key_to_idx:
                                idx.remove(new_key)
                            pos = idx.key_to_idx.pop(old_key, None)
                            if pos is not None:
                                idx.key_to_idx[new_key] = pos
                                idx.idx_to_key[pos] = new_key
                        global DIRTY_OPS
                        DIRTY_OPS += 1
                        response["result"] = True
                        is_write_op = True
                        _log_debug("REQUEST", f"atomic_rename",
                                   old_key=old_key, new_key=new_key)

                elif method == "atomic_swap":
                    key_a = params.get("key_a")
                    key_b = params.get("key_b")

                    if key_a not in _MEMORY or key_b not in _MEMORY:
                        response["error"] = _make_resource_error(
                            "key_not_found",
                            "Both keys must exist for swap"
                        )
                        _log_warn("REQUEST", f"atomic_swap rejected: key not found",
                                  key_a=key_a, key_b=key_b)
                    else:
                        _MEMORY[key_a], _MEMORY[key_b] = _MEMORY[key_b], _MEMORY[key_a]
                        # Swap HNSW mappings too, since the embeddings moved
                        # with the values.
                        idx = _get_vector_index()
                        if idx is not None:
                            pa = idx.key_to_idx.get(key_a)
                            pb = idx.key_to_idx.get(key_b)
                            if pa is not None and pb is not None:
                                idx.key_to_idx[key_a], idx.key_to_idx[key_b] = pb, pa
                                idx.idx_to_key[pa], idx.idx_to_key[pb] = key_b, key_a
                            elif pa is not None:
                                del idx.key_to_idx[key_a]
                                idx.key_to_idx[key_b] = pa
                                idx.idx_to_key[pa] = key_b
                            elif pb is not None:
                                del idx.key_to_idx[key_b]
                                idx.key_to_idx[key_a] = pb
                                idx.idx_to_key[pb] = key_a
                        DIRTY_OPS += 1
                        response["result"] = True
                        is_write_op = True
                        _log_debug("REQUEST", f"atomic_swap", key_a=key_a, key_b=key_b)

                elif method == "atomic_batch_set":
                    items = params.get("items", [])

                    # Validate item format first
                    for i, item in enumerate(items):
                        if not isinstance(item, dict) or "key" not in item or "value" not in item:
                            response["error"] = _make_resource_error(
                                "invalid_format",
                                f"Item {i} missing required 'key' or 'value' field"
                            )
                            break
                    else:
                        # Validate ALL items against resource limits
                        error = _validate_batch_write(items)
                        if error:
                            response["error"] = error
                            _log_warn("REQUEST", f"atomic_batch_set rejected: {error['message']}",
                                      item_count=len(items))
                        else:
                            # All validation passed - apply atomically
                            count = _apply_batch_write(items)
                            response["result"] = count
                            is_write_op = True
                            _log_debug("REQUEST", "atomic_batch_set", items_written=count)

                elif method == "atomic_batch_delete":
                    keys = params.get("keys", [])
                    deleted = _apply_batch_delete(keys)
                    # Remove deleted keys from HNSW index
                    if deleted:
                        idx = _get_vector_index()
                        if idx is not None:
                            for key in deleted:
                                idx.remove(key)
                    response["result"] = deleted
                    if deleted:
                        is_write_op = True
                    _log_debug("REQUEST", "atomic_batch_delete",
                               requested=len(keys), deleted=len(deleted))

                elif method == "batch_embed":
                    # Batch embed multiple texts at once
                    texts = params.get("texts", [])
                    if not texts:
                        response["result"] = []
                    elif not isinstance(texts, list):
                        response["error"] = _make_resource_error(
                            "invalid_format",
                            "'texts' must be a list of strings"
                        )
                    else:
                        embeddings = await _embed_long_batch_async(texts)
                        response["result"] = embeddings
                        _log_debug("REQUEST", "batch_embed", count=len(texts))

                elif method == "batch_set_vector":
                    # Set multiple vectors at once with auto-embedding
                    items = params.get("items", [])
                    # items: [{"key": str, "text": str, "embedding"?: list}, ...]

                    if not items:
                        response["result"] = {"written": 0, "errors": []}
                    else:
                        # Collect texts that need embedding
                        texts_to_embed = []
                        need_embedding_indices = []
                        for i, item in enumerate(items):
                            if "embedding" not in item or not item["embedding"]:
                                texts_to_embed.append(item.get("text", ""))
                                need_embedding_indices.append(i)

                        # Batch embed all texts at once (token-budget packed)
                        if texts_to_embed:
                            embeddings = await _embed_long_batch_async(texts_to_embed)
                            for idx, embedding in zip(need_embedding_indices, embeddings):
                                items[idx]["embedding"] = embedding

                        # Now write all items
                        written = 0
                        errors = []
                        idx = _get_vector_index()

                        for item in items:
                            key = item.get("key")
                            text = item.get("text", "")
                            embedding = item.get("embedding", [])

                            if not key:
                                errors.append({"key": None, "error": "missing key"})
                                continue

                            meta = _build_meta(key, text)
                            value = {"text": text, "embedding": embedding, "meta": meta}

                            error = _validate_single_write(key, value)
                            if error:
                                errors.append({"key": key, "error": error["message"]})
                            else:
                                _apply_single_write(key, value)
                                if idx is not None and embedding:
                                    idx.add(key, embedding)
                                written += 1

                        response["result"] = {"written": written, "errors": errors}
                        if written > 0:
                            is_write_op = True
                        _log_debug("REQUEST", "batch_set_vector",
                                   total=len(items), written=written, errors=len(errors))

                # ==================== THINKING SESSIONS ====================
                elif method == "record_thought":
                    # Record a thought in a sequential thinking session
                    thought = params.get("thought", "")
                    thought_number = int(params.get("thought_number", 1))
                    total_thoughts = int(params.get("total_thoughts", 1))
                    session_id = params.get("session_id", "")
                    branch_id = params.get("branch_id", "")
                    branch_from_thought = int(params.get("branch_from_thought", 0))

                    if not thought:
                        response["error"] = _make_resource_error(
                            "validation",
                            "thought content is required"
                        )
                    else:
                        # Generate session_id if not provided
                        if not session_id:
                            import uuid
                            session_id = str(uuid.uuid4())[:8]

                        # Build key
                        ts = time.time()
                        key = f"thinking:{session_id}:{thought_number:04d}"
                        if branch_id:
                            key = f"thinking:{session_id}:{branch_id}:{thought_number:04d}"

                        meta = {
                            "category": "thinking",
                            "created_at": ts,
                            "session_id": session_id,
                            "thought_number": thought_number,
                            "total_thoughts": total_thoughts,
                            "branch_id": branch_id,
                            "branch_from_thought": branch_from_thought,
                            "next_thought_needed": thought_number < total_thoughts,
                        }

                        embedding = await _embed_long_text_async(thought)
                        value = {"text": thought, "embedding": embedding, "meta": meta}

                        error = _validate_single_write(key, value)
                        if error:
                            response["error"] = error
                        else:
                            _apply_single_write(key, value)
                            idx = _get_vector_index()
                            if idx is not None:
                                idx.add(key, embedding)
                            response["result"] = {
                                "key": key,
                                "session_id": session_id,
                                "thought_number": thought_number,
                                "total_thoughts": total_thoughts,
                                "next_thought_needed": thought_number < total_thoughts,
                            }
                            is_write_op = True
                            _log_debug("REQUEST", "record_thought", session_id=session_id, thought_number=thought_number)

                elif method == "get_session_thoughts":
                    # Get all thoughts in a thinking session
                    session_id = params.get("session_id", "")
                    include_branches = params.get("include_branches", True)

                    if not session_id:
                        response["error"] = _make_resource_error(
                            "validation",
                            "session_id is required"
                        )
                    else:
                        thoughts = []
                        prefix = f"thinking:{session_id}:"

                        for key, rec in _MEMORY.items():
                            if not key.startswith(prefix):
                                continue
                            if not isinstance(rec, dict):
                                continue
                            meta = rec.get("meta", {})

                            # Skip branches if not requested
                            if not include_branches and meta.get("branch_id"):
                                continue

                            thoughts.append({
                                "key": key,
                                "thought": rec.get("text", ""),
                                "thought_number": meta.get("thought_number", 0),
                                "total_thoughts": meta.get("total_thoughts", 0),
                                "branch_id": meta.get("branch_id", ""),
                                "branch_from_thought": meta.get("branch_from_thought", 0),
                                "created_at": meta.get("created_at", 0),
                            })

                        # Sort by thought_number
                        thoughts.sort(key=lambda x: (x["branch_id"] or "", x["thought_number"]))
                        response["result"] = {
                            "session_id": session_id,
                            "thought_count": len(thoughts),
                            "thoughts": thoughts,
                        }
                        _log_debug("REQUEST", "get_session_thoughts", session_id=session_id, count=len(thoughts))

                elif method == "find_similar_thoughts":
                    # Search for similar thoughts across sessions
                    query = params.get("query", "")
                    session_id = params.get("session_id", "")  # optional - filter to one session
                    top_k = int(params.get("top_k", 5))
                    threshold = float(params.get("threshold", 0.3))

                    if not query:
                        response["error"] = _make_resource_error(
                            "validation",
                            "query is required"
                        )
                    else:
                        # query_arr was pre-embedded before the lock was taken
                        prefix = f"thinking:{session_id}:" if session_id else "thinking:"

                        scores = []
                        for key, rec in _MEMORY.items():
                            if not key.startswith(prefix):
                                continue
                            if not isinstance(rec, dict) or "embedding" not in rec:
                                continue
                            sim = _cosine_with_normalized(query_arr, rec["embedding"])
                            if sim >= threshold:
                                meta = rec.get("meta", {})
                                scores.append({
                                    "key": key,
                                    "similarity": round(sim, 4),
                                    "thought": rec.get("text", ""),
                                    "session_id": meta.get("session_id", ""),
                                    "thought_number": meta.get("thought_number", 0),
                                })

                        scores.sort(key=lambda x: x["similarity"], reverse=True)
                        response["result"] = {"thoughts": scores[:top_k]}
                        _log_debug("REQUEST", "find_similar_thoughts", results=len(scores[:top_k]))

                # ==================== EPISODIC MEMORY ====================
                elif method == "record_episode":
                    # Record an episode (actor/action/content) for tracking tool usage and workflow
                    actor = params.get("actor", "system")  # user, assistant, system, tool
                    action = params.get("action", "")  # e.g., implementation, decision, query, error
                    content = params.get("content", "")
                    context = params.get("context", "")  # optional grouping context
                    importance = params.get("importance", "low")  # low, medium, high, critical

                    if not action or not content:
                        response["error"] = _make_resource_error(
                            "validation",
                            "action and content are required for recording an episode"
                        )
                    else:
                        # Generate key with timestamp for uniqueness
                        ts = time.time()
                        key = f"episode:{int(ts * 1000)}:{actor}:{action}"

                        # Build episode record
                        meta = {
                            "category": "episode",
                            "created_at": ts,
                            "actor": actor,
                            "action": action,
                            "context": context,
                            "importance": importance,
                            "length": len(content),
                        }

                        # Embed the content for semantic search (token-aware, async)
                        embedding = await _embed_long_text_async(content)
                        value = {"text": content, "embedding": embedding, "meta": meta}

                        # Validate and write
                        error = _validate_single_write(key, value)
                        if error:
                            response["error"] = error
                            _log_warn("REQUEST", f"record_episode rejected: {error['message']}")
                        else:
                            _apply_single_write(key, value)
                            idx = _get_vector_index()
                            if idx is not None:
                                idx.add(key, embedding)
                            response["result"] = {
                                "key": key,
                                "actor": actor,
                                "action": action,
                                "timestamp": ts,
                            }
                            is_write_op = True
                            _log_debug("REQUEST", "record_episode", actor=actor, action=action)

                elif method == "get_episodes":
                    # Retrieve recent episodes, optionally filtered by actor/action/context
                    limit = int(params.get("limit", 20))
                    limit = max(1, min(limit, 1000))
                    actor_filter = params.get("actor", "")
                    action_filter = params.get("action", "")
                    context_filter = params.get("context", "")

                    episodes = []
                    for key, rec in _MEMORY.items():
                        if not key.startswith("episode:"):
                            continue
                        if not isinstance(rec, dict):
                            continue
                        meta = rec.get("meta", {})

                        # Apply filters
                        if actor_filter and meta.get("actor") != actor_filter:
                            continue
                        if action_filter and meta.get("action") != action_filter:
                            continue
                        if context_filter and meta.get("context") != context_filter:
                            continue

                        episodes.append({
                            "key": key,
                            "actor": meta.get("actor", ""),
                            "action": meta.get("action", ""),
                            "content": rec.get("text", ""),
                            "context": meta.get("context", ""),
                            "importance": meta.get("importance", "low"),
                            "created_at": meta.get("created_at", 0),
                            "recency": _format_recency(meta.get("created_at", 0)),
                        })

                    # Sort by timestamp descending (most recent first)
                    episodes.sort(key=lambda x: x["created_at"], reverse=True)
                    response["result"] = {"episodes": episodes[:limit]}
                    _log_debug("REQUEST", "get_episodes", count=len(episodes[:limit]))

                # ==================== HEALTH & STATS ====================
                elif method == "health":
                    # Lightweight health check endpoint
                    uptime = time.time() - _START_TIME
                    vector_count = sum(1 for rec in _MEMORY.values()
                                       if isinstance(rec, dict) and "embedding" in rec)

                    response["result"] = {
                        "status": "ok",
                        "mode": "faiss" if FAISS_AVAILABLE and _should_use_index() else "numpy",
                        "vector_count": vector_count,
                        "key_count": len(_MEMORY),
                        "uptime_seconds": round(uptime, 1),
                        "dirty_ops": DIRTY_OPS,
                        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
                    }
                    _log_debug("REQUEST", "health")

                elif method == "get_stats":
                    # Full stats endpoint with detailed information
                    uptime = time.time() - _START_TIME
                    vector_count = sum(1 for rec in _MEMORY.values()
                                       if isinstance(rec, dict) and "embedding" in rec)
                    idx = _get_vector_index()
                    index_size = idx.size if idx else 0

                    # Calculate category breakdown
                    category_counts: Dict[str, int] = {}
                    oldest_timestamp = float('inf')
                    newest_timestamp = 0.0
                    for key, rec in _MEMORY.items():
                        if isinstance(rec, dict):
                            meta = rec.get("meta", {})
                            cat = meta.get("category", "unknown")
                            category_counts[cat] = category_counts.get(cat, 0) + 1
                            created = meta.get("created_at", 0)
                            if created > 0:
                                oldest_timestamp = min(oldest_timestamp, created)
                                newest_timestamp = max(newest_timestamp, created)

                    # Format timestamps
                    oldest_str = datetime.fromtimestamp(oldest_timestamp).isoformat() if oldest_timestamp < float('inf') else None
                    newest_str = datetime.fromtimestamp(newest_timestamp).isoformat() if newest_timestamp > 0 else None

                    response["result"] = {
                        "status": "ok",
                        "version": __version__,
                        "mode": "faiss" if FAISS_AVAILABLE and _should_use_index() else "numpy",
                        "uptime_seconds": round(uptime, 1),
                        "key_count": len(_MEMORY),
                        "vector_count": vector_count,
                        "total_size_bytes": _APPROX_TOTAL_BYTES,
                        "dirty_ops": DIRTY_OPS,
                        "categories": category_counts,
                        "oldest_memory": oldest_str,
                        "newest_memory": newest_str,
                        "limits": {
                            "max_keys": MAX_KEYS,
                            "max_value_bytes": MAX_VALUE_BYTES,
                            "max_total_bytes": MAX_TOTAL_BYTES,
                            "enabled": ENABLE_LIMITS,
                        },
                        "utilization": {
                            "keys_pct": round(len(_MEMORY) / MAX_KEYS * 100, 2) if MAX_KEYS > 0 else 0,
                            "size_pct": round(_APPROX_TOTAL_BYTES / MAX_TOTAL_BYTES * 100, 2) if MAX_TOTAL_BYTES > 0 else 0,
                        },
                        "auto_save": {
                            "enabled": AUTO_SAVE_ENABLED,
                            "interval_seconds": AUTO_SAVE_INTERVAL_SECONDS,
                            "max_dirty_ops": MAX_DIRTY_OPS_BEFORE_FLUSH,
                            "last_flush": _LAST_FLUSH_TIME,
                        },
                        "index": {
                            "faiss_available": FAISS_AVAILABLE,
                            "index_threshold": INDEX_THRESHOLD,
                            "indexed_vectors": index_size,
                            "using_index": _should_use_index(),
                        },
                        "hybrid_index": _hybrid_synced().stats(),
                        "namespaces": PROFILE_NAMESPACES,
                    }
                    _log_debug("REQUEST", "get_stats")

                # ==================== MANUAL FLUSH ====================
                elif method == "force_save":
                    # Will handle after releasing lock
                    pass

                # ==================== CONVERSATION LIFECYCLE ====================
                elif method == "init_conversation":
                    # Unified conversation startup:
                    # 1. Check health
                    # 2. Search for relevant memories based on context
                    # 3. Record conversation start episode
                    # 4. Return health + relevant memories
                    context = params.get("context", "")
                    conversation_id = params.get("conversation_id", "")
                    max_memories = int(params.get("max_memories", 5))
                    max_memories = max(1, min(max_memories, 20))
                    threshold = float(params.get("threshold", 0.15))

                    # Health check
                    uptime = time.time() - _START_TIME
                    vector_count = sum(1 for rec in _MEMORY.values()
                                       if isinstance(rec, dict) and "embedding" in rec)

                    # Search for relevant memories if context provided
                    relevant_memories = []
                    if query_arr is not None:
                        # Use HNSW index for large datasets
                        if _should_use_index():
                            idx = _get_vector_index()
                            if idx is not None and idx.size > 0:
                                index_results = idx.search(query_arr, max_memories * 2)
                                for key, sim in index_results:
                                    if sim >= threshold and len(relevant_memories) < max_memories:
                                        rec = _MEMORY.get(key)
                                        if rec and isinstance(rec, dict):
                                            relevant_memories.append({
                                                "key": key,
                                                "text": rec.get("text", ""),
                                                "similarity": round(sim, 4),
                                                "meta": rec.get("meta", {})
                                            })

                        # Linear scan for small datasets or if index didn't return enough
                        if len(relevant_memories) < max_memories:
                            scores = []
                            for key, rec in _MEMORY.items():
                                if not isinstance(rec, dict) or "embedding" not in rec:
                                    continue
                                sim = _cosine_with_normalized(query_arr, rec["embedding"])
                                if sim >= threshold:
                                    scores.append((key, sim, rec))
                            scores.sort(key=lambda x: x[1], reverse=True)
                            for key, sim, rec in scores[:max_memories]:
                                if not any(m["key"] == key for m in relevant_memories):
                                    relevant_memories.append({
                                        "key": key,
                                        "text": rec.get("text", ""),
                                        "similarity": round(sim, 4),
                                        "meta": rec.get("meta", {})
                                    })
                            relevant_memories = relevant_memories[:max_memories]

                    # Record conversation start as episode
                    if conversation_id:
                        ts = time.time()
                        episode_key = f"episode:conversation_start:{conversation_id}"
                        episode_text = f"Started conversation with context: {context[:200] if context else 'no context'}"
                        episode_vec = await _embed_long_text_async(episode_text)
                        # Route through _apply_single_write: a raw _MEMORY
                        # assignment is invisible to DIRTY_OPS, so the flush
                        # machinery would never persist it.
                        _apply_single_write(episode_key, {
                            "text": episode_text,
                            "embedding": episode_vec,
                            "meta": {
                                "actor": "system",
                                "action": "conversation_start",
                                "context": context[:500] if context else "",
                                "conversation_id": conversation_id,
                                "importance": 0.3,
                                "created_at": ts
                            }
                        })
                        idx = _get_vector_index()
                        if idx is not None:
                            idx.add(episode_key, episode_vec)
                        is_write_op = True

                    response["result"] = {
                        "healthy": True,
                        "status": "ok",
                        "uptime_seconds": round(uptime, 2),
                        "memory_count": vector_count,
                        "conversation_id": conversation_id,
                        "relevant_memories": relevant_memories
                    }
                    _log_debug("REQUEST", "init_conversation", conversation_id=conversation_id,
                               memories_found=len(relevant_memories))

                elif method == "end_conversation":
                    # Unified conversation teardown:
                    # 1. Record conversation milestone/summary
                    # 2. Optionally store key learnings
                    # 3. Force save to disk
                    conversation_id = params.get("conversation_id", "")
                    summary = params.get("summary", "")
                    learnings = params.get("learnings", [])  # List of key learnings to store
                    force_save_requested = params.get("force_save", True)

                    stored_count = 0
                    ts = time.time()
                    idx = _get_vector_index()

                    # Record conversation end as episode
                    if conversation_id:
                        episode_key = f"episode:conversation_end:{conversation_id}"
                        episode_text = f"Ended conversation: {summary[:500] if summary else 'no summary'}"
                        episode_vec = await _embed_long_text_async(episode_text)
                        # Same accounting rationale as conversation_start.
                        _apply_single_write(episode_key, {
                            "text": episode_text,
                            "embedding": episode_vec,
                            "meta": {
                                "actor": "system",
                                "action": "conversation_end",
                                "summary": summary[:1000] if summary else "",
                                "conversation_id": conversation_id,
                                "importance": 0.4,
                                "created_at": ts
                            }
                        })
                        if idx is not None:
                            idx.add(episode_key, episode_vec)
                        stored_count += 1
                        is_write_op = True

                    # Store learnings as user memories
                    for i, learning in enumerate(learnings[:10]):  # Limit to 10 learnings
                        if not isinstance(learning, str) or not learning.strip():
                            continue
                        learning_key = f"user:learning:{conversation_id}:{i}" if conversation_id else f"user:learning:{int(ts)}:{i}"
                        learning_vec = await _embed_long_text_async(learning)
                        _apply_single_write(learning_key, {
                            "text": learning,
                            "embedding": learning_vec,
                            "meta": {
                                "source": "conversation_learning",
                                "conversation_id": conversation_id,
                                "created_at": ts
                            }
                        })
                        if idx is not None:
                            idx.add(learning_key, learning_vec)
                        stored_count += 1
                        is_write_op = True

                    response["result"] = {
                        "success": True,
                        "conversation_id": conversation_id,
                        "stored_count": stored_count,
                        "will_save": force_save_requested
                    }
                    _log_debug("REQUEST", "end_conversation", conversation_id=conversation_id,
                               stored=stored_count)

                    # Force save will happen after lock release if requested

                else:
                    response["error"] = _make_resource_error(
                        "unknown_method",
                        f"Unknown method '{method}'"
                    )
                    _log_warn("REQUEST", f"Unknown method: {method}")

                # Consume any pending lazy-deletion rebuild while we still
                # hold the lock (updates/appends ghost their old vectors).
                if is_write_op:
                    _consume_index_rebuild()

            # Handle force_save outside lock (it acquires lock internally)
            if method == "force_save":
                _log_info("REQUEST", "force_save requested")
                success = await _flush_to_disk()
                response["result"] = success
                if not success:
                    response["error"] = _make_resource_error("flush_failed", "Flush to disk failed")

            # Handle end_conversation force_save if requested
            if method == "end_conversation" and params.get("force_save", True):
                _log_info("REQUEST", "end_conversation force_save")
                await _flush_to_disk()

        except Exception as e:
            _log_error("REQUEST", f"Handler exception: {e}", method=method)
            traceback.print_exc()
            response["error"] = _make_resource_error("internal_error", str(e))

        await _send_response(writer, response)

        # Check if we should trigger immediate flush due to dirty threshold
        if is_write_op:
            await _maybe_flush_on_dirty_threshold()

        # Log request completion
        duration = time.time() - request_start
        if response.get("error"):
            _log_warn("REQUEST", f"Completed {method} with error",
                      duration_ms=f"{duration*1000:.1f}",
                      error=response["error"].get("message") if isinstance(response["error"], dict) else str(response["error"]))
        else:
            _log_debug("REQUEST", f"Completed {method}",
                       duration_ms=f"{duration*1000:.1f}")

    except Exception as e:
        _log_error("REQUEST", f"Request handler failed: {e}", peer=peer)
        traceback.print_exc()

    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass


async def _send_response(writer: asyncio.StreamWriter, resp: Dict[str, Any]) -> None:
    """Send JSON response to client."""
    try:
        data = json.dumps(resp) + b"\n"
        writer.write(data)
        await writer.drain()
    except Exception as e:
        _log_error("RESPONSE", f"Failed to send response: {e}")


# ============================================================
# STARTUP DIAGNOSTICS
# ============================================================

def _check_port_available(host: str, port: int) -> bool:
    """Check if the specified port is available for binding."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
            return True
    except OSError:
        return False


def _probe_numpy_blas() -> Dict[str, Any]:
    """Probe numpy configuration and BLAS backend."""
    result = {
        "numpy_version": np.__version__,
        "blas_available": False,
        "blas_info": None,
    }

    try:
        # Check for BLAS via numpy config
        config = np.__config__
        if hasattr(config, 'blas_info'):
            result["blas_info"] = str(config.blas_info)
            result["blas_available"] = bool(config.blas_info)
        elif hasattr(config, 'show'):
            # numpy 2.x uses show() method
            import io
            import contextlib
            f = io.StringIO()
            with contextlib.redirect_stdout(f):
                config.show()
            config_str = f.getvalue()
            result["blas_info"] = "detected" if "blas" in config_str.lower() else "not detected"
            result["blas_available"] = "blas" in config_str.lower()
    except Exception as e:
        result["blas_info"] = f"probe failed: {e}"

    return result


def _run_startup_diagnostics() -> Dict[str, Any]:
    """Run all startup diagnostics and return results."""
    diagnostics = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "checks": {},
    }

    # 1. Port availability check
    port_available = _check_port_available(HOST, PORT)
    diagnostics["checks"]["port"] = {
        "host": HOST,
        "port": PORT,
        "available": port_available,
        "status": "ok" if port_available else "ERROR: port in use",
    }
    if not port_available:
        _log_error("DIAG", f"Port {PORT} is already in use on {HOST}")

    # 2. Numpy/BLAS probe
    numpy_info = _probe_numpy_blas()
    diagnostics["checks"]["numpy"] = {
        "version": numpy_info["numpy_version"],
        "blas_available": numpy_info["blas_available"],
        "blas_info": numpy_info["blas_info"],
        "status": "ok",
    }
    _log_info("DIAG", f"NumPy {numpy_info['numpy_version']}, BLAS: {numpy_info['blas_available']}")

    # 3. FAISS availability
    diagnostics["checks"]["faiss"] = {
        "available": FAISS_AVAILABLE,
        "index_threshold": INDEX_THRESHOLD,
        "status": "ok" if FAISS_AVAILABLE else "warning: using linear scan",
    }
    if FAISS_AVAILABLE:
        _log_info("DIAG", f"FAISS available, index threshold: {INDEX_THRESHOLD} vectors")
    else:
        _log_warn("DIAG", "FAISS not available, using linear scan for vector search")

    # 4. Embedding dimension check
    try:
        test_embedding = _embed_text("test")
        embed_dim = len(test_embedding)
        diagnostics["checks"]["embeddings"] = {
            "dimension": embed_dim,
            "expected": EMBED_DIM,
            "status": "ok" if embed_dim == EMBED_DIM else f"ERROR: dimension mismatch",
        }
        if embed_dim != EMBED_DIM:
            _log_error("DIAG", f"Embedding dimension mismatch: got {embed_dim}, expected {EMBED_DIM}")
        else:
            _log_info("DIAG", f"Embeddings: {embed_dim}-dimensional")
    except Exception as e:
        diagnostics["checks"]["embeddings"] = {
            "status": f"ERROR: {e}",
        }
        _log_error("DIAG", f"Embedding probe failed: {e}")

    # 5. Autosave path check
    autosave_dir = AUTO_SAVE_PATH.parent
    dir_exists = autosave_dir.exists()
    dir_writable = os.access(autosave_dir, os.W_OK) if dir_exists else False
    diagnostics["checks"]["autosave"] = {
        "path": str(AUTO_SAVE_PATH),
        "directory_exists": dir_exists,
        "directory_writable": dir_writable,
        "status": "ok" if dir_writable else ("warning: will create" if not dir_exists else "ERROR: not writable"),
    }
    if not dir_exists:
        _log_info("DIAG", f"Autosave directory will be created: {autosave_dir}")
    elif not dir_writable:
        _log_error("DIAG", f"Autosave directory not writable: {autosave_dir}")

    # Overall status
    all_ok = all(
        c.get("status", "").startswith("ok") or c.get("status", "").startswith("warning")
        for c in diagnostics["checks"].values()
    )
    diagnostics["overall_status"] = "ok" if all_ok else "errors detected"

    return diagnostics


# ============================================================
# MAIN
# ============================================================

async def main() -> None:
    """Main entry point for the memory service.

    Standalone TCP backend for memory storage and retrieval. Clients (the MCP
    server and the re-embed scripts) talk to it over the socket protocol.
    """
    global _SERVER, _AUTO_FLUSH_TASK, SHUTTING_DOWN

    _log_info("STARTUP", "=" * 50)
    _log_info("STARTUP", "hybrid-recall Memory Service Starting")
    _log_info("STARTUP", "=" * 50)

    # Run startup diagnostics
    _log_info("STARTUP", "Running startup diagnostics...")
    diagnostics = _run_startup_diagnostics()
    if diagnostics["overall_status"] != "ok":
        _log_error("STARTUP", f"Diagnostics found issues: {diagnostics['overall_status']}")
    else:
        _log_info("STARTUP", "All diagnostics passed")

    _log_info("STARTUP", f"Host: {HOST}:{PORT}")
    _log_info("STARTUP", f"Auto-save: enabled={AUTO_SAVE_ENABLED}, interval={AUTO_SAVE_INTERVAL_SECONDS}s, dirty_threshold={MAX_DIRTY_OPS_BEFORE_FLUSH}")
    _log_info("STARTUP", f"Limits: enabled={ENABLE_LIMITS}, max_keys={MAX_KEYS}, max_value={MAX_VALUE_BYTES}, max_total={MAX_TOTAL_BYTES}")
    _log_info("STARTUP", f"Autosave path: {AUTO_SAVE_PATH}")
    _log_info("STARTUP", f"Namespaces: {list(PROFILE_NAMESPACES.keys())}")

    # Set up signal handlers
    loop = asyncio.get_running_loop()
    _setup_signal_handlers(loop)

    # Load autosave before accepting connections
    await load_from_autosave()

    # Create server with increased buffer limit for large requests (16MB)
    _SERVER = await asyncio.start_server(handle_request, HOST, PORT, limit=16 * 1024 * 1024)
    addr = _SERVER.sockets[0].getsockname() if _SERVER.sockets else (HOST, PORT)
    _log_info("STARTUP", f"Memory Service ready on {addr}")

    # Start auto-flush background task
    if AUTO_SAVE_ENABLED:
        _AUTO_FLUSH_TASK = asyncio.create_task(auto_flush_task())
        _log_info("STARTUP", "Auto-flush task started")

    _log_info("STARTUP", "Initialization complete, accepting connections")

    try:
        async with _SERVER:
            while not SHUTTING_DOWN:
                try:
                    await asyncio.sleep(1)  # Check shutdown flag periodically
                except asyncio.CancelledError:
                    break
    except asyncio.CancelledError:
        _log_info("MAIN", "Server loop cancelled")
    except Exception as e:
        _log_error("MAIN", f"Server error: {e}")
        traceback.print_exc()
    finally:
        if not SHUTTING_DOWN:
            await graceful_shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="hybrid-recall memory service - TCP backend for memory storage and retrieval",
        epilog="Listens on 127.0.0.1:MEMORY_SERVICE_PORT (default 8767); the MCP server reads the same variable. "
               "The store file is MEMORY_AUTO_SAVE_PATH (default data/memory_autosave.json).",
    )
    args = parser.parse_args()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        _log_info("MAIN", "Keyboard interrupt received")
    except Exception as e:
        _log_error("MAIN", f"Fatal error: {e}")
        traceback.print_exc()
        sys.exit(1)
