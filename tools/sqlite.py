import aiosqlite
import asyncio
import yaml
from pathlib import PurePath, Path
from pydantic import BaseModel, Field
import logging
import json
import time
import os
from datetime import datetime
import heapq
import numpy as np
import httpx
from concurrent.futures import ThreadPoolExecutor
import sys

# Import canonical embeddings (fallback only; primary path is _embed_sync below)
from tools.memory.qwen_client import embed_text_np, EMBED_DIM
from tools.config import EMBED_SERVER_URL, RERANKER_URL

# --------------------------------------------------------
# Embedding Server Configuration
# --------------------------------------------------------

EMBED_SERVER_TIMEOUT = 10.0  # seconds
RERANKER_TIMEOUT = 30.0  # seconds
# EMBED_SERVER_URL + RERANKER_URL come from tools.config (single source; localhost defaults, env-overridable)


def _embed_sync(text: str) -> list:
    """Sync HTTP call to embedding server."""
    with httpx.Client(timeout=EMBED_SERVER_TIMEOUT) as client:
        response = client.post(EMBED_SERVER_URL, json={"input": text})
        response.raise_for_status()
        data = response.json()
        return data["data"][0]["embedding"]


async def embed_query_async(text: str) -> np.ndarray:
    """
    Embed query text using the embedding server (Qwen3-Embedding-4B, 2560-d).

    IMPORTANT: Only returns 2560-d Qwen embeddings. No fallback to hash embeddings.
    Database must contain ONLY 2560-d embeddings.

    Returns L2-normalized 2560d vector as numpy array.
    Server returns pre-normalized vectors; this function re-normalizes defensively
    in case the server contract ever changes.

    Raises:
        RuntimeError: If embedding server is unavailable
    """
    import asyncio
    try:
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(None, _embed_sync, text)
        vec = np.array(embedding, dtype=np.float32)
        
        # L2 normalize for cosine similarity via dot product
        # Without normalization, dot product is magnitude-biased
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        
        return vec
    except Exception as e:
        # DO NOT fallback to hash embeddings - database must contain ONLY 2560-d
        logger.error(f"Embedding server unavailable ({type(e).__name__}). Cannot proceed without Qwen embeddings.")
        raise RuntimeError(f"Embedding server unavailable: {e}. Database requires 2560-d Qwen embeddings only.")

# --------------------------------------------------------
# Logging setup
# --------------------------------------------------------

logger = logging.getLogger(__name__)

# --------------------------------------------------------
# Constants for limits & behavior
# --------------------------------------------------------

# All databases live under /data relative to this file
BASE_DIR = (Path(__file__).resolve().parent.parent / "data").resolve()
BASE_DIR.mkdir(exist_ok=True)

# Resource limits
MAX_SQL_LENGTH = 10_000          # characters
MAX_RESULT_ROWS = 1_000          # rows returned from SELECT
MAX_DB_SIZE_BYTES = None  # No limit (was 50 MB)
CATALOG_TTL = 300  # seconds

READ_KEYWORDS = {"SELECT", "WITH", "PRAGMA", "EXPLAIN"}
WRITE_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "CREATE",
    "ALTER",
    "DROP",
    "REPLACE",
    "TRUNCATE",
    "VACUUM",
    "ATTACH",
    "DETACH"
}

# Import shared RAG config (thresholds, anti-magnet, RRF constants)
from tools.config import (
    RRF_K,
    SEMANTIC_THRESHOLD,
    MAGNET_PATH_PATTERNS,
    MAGNET_ALLOW_TRIGGERS,
    MAGNET_PENALTY,
    LEXICAL_GATE_MIN_RESULTS,
    LEXICAL_GATE_BOOSTED_THRESHOLD,
    query_has_magnet_triggers as _query_has_magnet_triggers,
    is_magnet_path as _is_magnet_path,
)


# --------------------------------------------------------
# FTS5 Query Escaping
# --------------------------------------------------------

def _escape_fts5(query: str, use_or: bool = True) -> str:
    """
    Escape special FTS5 characters for safe searching.
    
    FTS5 special chars: AND OR NOT NEAR ( ) * ^ " -
    Also problematic: . : / \\ @ # $ % & + = [ ] { } | < > ~
    
    Strategy: Quote tokens with special chars, join with OR for recall.
    
    Args:
        query: Search query string
        use_or: Join tokens with OR (default True for recall) vs AND (space)
    """
    if not query or not query.strip():
        return query
    
    # Replace internal quotes with spaces (can't escape inside FTS5)
    cleaned = query.replace('"', ' ').replace("'", ' ')
    
    # Split into tokens
    tokens = cleaned.split()
    if not tokens:
        return query
    
    escaped_parts = []
    for token in tokens:
        # Skip empty tokens
        if not token:
            continue
        
        # Check if token has special chars that need quoting
        special_chars = set('.-+:@#$%&=[]{}|<>~*/\\^()')
        needs_quoting = any(c in token for c in special_chars) or len(token.split()) > 1
        
        # FTS5 operators are case-sensitive (uppercase only): AND OR NOT NEAR
        # Always quote these to treat as search terms, not operators.
        # Users typing "not working" shouldn't accidentally trigger boolean NOT.
        # For explicit boolean search, use raw FTS5 query via docs_search.
        if token.upper() in ('AND', 'OR', 'NOT', 'NEAR'):
            escaped_parts.append(f'"{token}"')  # Quote to escape operator
        elif needs_quoting:
            # Quote the token
            escaped_parts.append(f'"{token}"')
        else:
            escaped_parts.append(token)
    
    # Use OR for better recall (finds docs with ANY term)
    # Use space (AND) for precision (requires ALL terms)
    joiner = ' OR ' if use_or else ' '
    return joiner.join(escaped_parts)

_CATALOG_CACHE: dict[str, tuple[float, dict]] = {}


# --------------------------------------------------------
# Connection pooling
# --------------------------------------------------------

class SQLitePool:
    def __init__(self, max_size: int = 5):
        self._pool: dict[str, aiosqlite.Connection] = {}
        self._max_size = max_size
        self._lock = asyncio.Lock()

    async def get(self, db_path: str) -> aiosqlite.Connection:
        async with self._lock:
            if db_path not in self._pool:
                if len(self._pool) >= self._max_size:
                    _, old_conn = self._pool.popitem()
                    await old_conn.close()
                conn = await aiosqlite.connect(db_path)
                await conn.execute("PRAGMA busy_timeout = 3000")
                self._pool[db_path] = conn
            return self._pool[db_path]

    async def close_all(self):
        async with self._lock:
            for conn in self._pool.values():
                await conn.close()
            self._pool.clear()


_SQLITE_POOL = SQLitePool()

# --------------------------------------------------------
# Metadata Model Structures
# --------------------------------------------------------

class TableMetadata(BaseModel):
    hidden: bool = Field(False, exclude=True)
    columns: dict[str, str] = {}
    model_config = {"extra": "allow"}


class QueryMetadata(BaseModel):
    sql: str
    title: str | None = None
    description: str | None = None
    write: bool | None = None
    hide_sql: bool = Field(False, exclude=True)
    model_config = {"extra": "allow"}


class DatabaseMetadata(BaseModel):
    title: str | None = None
    tables: dict[str, TableMetadata] = {}
    queries: dict[str, QueryMetadata] = {}
    model_config = {"extra": "allow"}


class RootMetadata(BaseModel):
    databases: dict[str, DatabaseMetadata] = {}
    model_config = {"extra": "allow"}


# --------------------------------------------------------
# Query sanitization & helpers
# --------------------------------------------------------

def _strip_sql_comments(sql: str) -> str:
    """Strip SQL comments to prevent write classifier bypass via /* SELECT */ DROP TABLE."""
    import re
    # Remove block comments (non-greedy to handle multiple)
    sql = re.sub(r'/\*.*?\*/', ' ', sql, flags=re.DOTALL)
    # Remove line comments
    sql = re.sub(r'--[^\n]*', ' ', sql)
    return sql.strip()


def _classify_sql(sql: str) -> str:
    import re
    stripped = _strip_sql_comments(sql).lstrip()
    if not stripped:
        return "UNKNOWN"
    first = stripped.split()[0].upper()
    if first in WRITE_KEYWORDS:
        return "WRITE"
    if first in READ_KEYWORDS:
        # CTE-led writes (WITH ... INSERT/UPDATE/DELETE/REPLACE) are valid
        # SQLite and must classify as WRITE, not READ-by-first-keyword.
        # Scan with string literals removed so quoted text can't false-positive.
        if first == "WITH":
            no_strings = re.sub(r"'(?:[^']|'')*'", " ", stripped)
            tokens = {t.upper() for t in re.findall(r"[A-Za-z_]+", no_strings)}
            if tokens & {"INSERT", "UPDATE", "DELETE", "REPLACE"}:
                return "WRITE"
        return "READ"
    return "UNKNOWN"


def _sanitize_sql(sql: str, write: bool) -> dict:
    """
    Basic SQL sanitization:
    - Non-empty
    - Single statement (no stacked queries)
    - Enforce write flag vs SQL type
    - Length limits
    - Detection of repetitive / looping patterns to prevent LLM meltdowns
    """
    result: dict = {"ok": True}

    if not sql or not sql.strip():
        return {"ok": False, "error": "SQL is empty"}

    sql_stripped = sql.strip()

    # Length check
    if len(sql_stripped) > MAX_SQL_LENGTH:
        return {
            "ok": False,
            "error": f"SQL exceeds maximum allowed length of {MAX_SQL_LENGTH} characters"
        }

    # --------------------------------------------------------
    # LLM MELTDOWN PROTECTION (Option 5)
    # Detect repetitive or looping SQL patterns
    # --------------------------------------------------------

    lowered = sql_stripped.lower()

    # Detect repeated identical tokens like "test test test test"
    tokens = lowered.split()
    if len(tokens) > 50:
        unique_ratio = len(set(tokens)) / len(tokens)
        if unique_ratio < 0.15:  # 85%+ tokens identical = meltdown
            return {
                "ok": False,
                "error": "SQL contains excessive repetition and appears malformed."
            }

    # Detect runaway repeated clauses like "select select select..."
    for keyword in ["select", "insert", "update", "delete", "values", "from"]:
        if lowered.count(keyword) > 20:
            return {
                "ok": False,
                "error": "SQL appears to contain runaway repeated clauses and was rejected."
            }

    # Detect suspicious repeated punctuation or patterns
    if lowered.count("(") > 200 or lowered.count(")") > 200:
        return {
            "ok": False,
            "error": "SQL contains excessive repeated structural elements."
        }

    # --------------------------------------------------------
    # ORIGINAL SINGLE-STATEMENT LOGIC
    # --------------------------------------------------------

    semicolons = sql_stripped.count(";")
    if semicolons > 1:
        return {
            "ok": False,
            "error": "Multiple SQL statements in a single call are not allowed"
        }
    if semicolons == 1 and not sql_stripped.endswith(";"):
        return {
            "ok": False,
            "error": "Semicolon is only allowed at the end of the SQL statement"
        }

    # We can safely trim trailing semicolon if present
    if sql_stripped.endswith(";"):
        sql_stripped = sql_stripped[:-1].strip()
        result["normalized_sql"] = sql_stripped
    else:
        result["normalized_sql"] = sql_stripped

    sql_type = _classify_sql(sql_stripped)
    result["sql_type"] = sql_type

    # Enforce write flag vs SQL type
    if not write and sql_type == "WRITE":
        return {
            "ok": False,
            "error": "Write-type SQL statement is not allowed when write=false",
            "sql_type": sql_type,
        }

    # Unclassifiable statements (ANALYZE, REINDEX, transaction control, ...)
    # are write-ish; require the write flag rather than waving them through.
    if not write and sql_type == "UNKNOWN":
        return {
            "ok": False,
            "error": "Statement could not be classified as read-only. "
                     "Set write=true to run it.",
            "sql_type": sql_type,
        }

    return result


def _classify_error(e: Exception) -> str:
    name = e.__class__.__name__
    if "OperationalError" in name:
        return "OperationalError"
    if "IntegrityError" in name:
        return "IntegrityError"
    if "ProgrammingError" in name:
        return "ProgrammingError"
    return name or "Error"


def _log_event(event_type: str, payload: dict) -> None:
    """
    Simple structured logging: write JSON blob with an event_type field.
    """
    data = {"event": event_type, **payload}
    try:
        logger.info(json.dumps(data))
    except Exception:
        # Fallback to plain logging if JSON somehow fails
        logger.info(f"{event_type}: {payload}")


def _check_db_size_limit(sqlite_file: str) -> dict | None:
    """
    Enforce max DB size for write operations.
    Returns error dict if limit exceeded, otherwise None.
    """
    if MAX_DB_SIZE_BYTES is None:
        return None  # No limit
    try:
        path = Path(sqlite_file)
        if path.exists():
            size = path.stat().st_size
            if size > MAX_DB_SIZE_BYTES:
                return {
                    "success": False,
                    "error": f"Database size {size} bytes exceeds limit of {MAX_DB_SIZE_BYTES} bytes",
                    "file": sqlite_file,
                }
    except Exception as e:
        # Size check failure should not crash query, just log
        _log_event("db_size_check_error", {"file": sqlite_file, "error": str(e)})
    return None


# --------------------------------------------------------
# Build Catalog 
# --------------------------------------------------------

async def _build_catalog(sqlite_file: str, metadata_text: str | None):
    metadata = RootMetadata(**yaml.safe_load(metadata_text)) if metadata_text else RootMetadata()
    catalog = RootMetadata()

    start = time.monotonic()
    _log_event("catalog_start", {"file": sqlite_file})

    # Pure filesystem open (no URI, no mode)
    conn = await _SQLITE_POOL.get(sqlite_file)

    cursor = await conn.execute("pragma database_list")
    dbs = await cursor.fetchall()

    for db_name, _, db_path in dbs:
        stem = PurePath(db_path).stem
        meta_db = metadata.databases.get(stem)

        db_out = DatabaseMetadata(
            title=meta_db.title if meta_db and meta_db.title else stem
        )

        cursor = await conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        rows = await cursor.fetchall()
        tables = [row[0] for row in rows if not row[0].startswith("sqlite_")]

        for table in tables:
            meta_table = meta_db.tables.get(table) if meta_db else None
            if meta_table and meta_table.hidden:
                continue

            t_out = TableMetadata()

            cursor = await conn.execute(f"pragma table_info({table})")
            cols = await cursor.fetchall()

            for col in cols:
                cname = col[1]
                desc = meta_table.columns.get(cname, "") if meta_table else ""
                t_out.columns[cname] = desc

            db_out.tables[table] = t_out

        catalog.databases[db_name] = db_out

    elapsed = time.monotonic() - start
    _log_event("catalog_complete", {"file": sqlite_file, "elapsed_sec": elapsed})

    return catalog.model_dump()


# --------------------------------------------------------
# SQL Runner (Exec)
# --------------------------------------------------------

async def _run_sql(sqlite_file: str, sql: str, params: dict | None, write: bool):

    # Sanitization & resource limits
    san = _sanitize_sql(sql, write)
    if not san["ok"]:
        _log_event("sql_rejected", {"file": sqlite_file, "reason": san["error"]})
        return {
            "success": False,
            "error": san["error"],
        }

    normalized_sql = san.get("normalized_sql", sql)
    sql_type = san.get("sql_type", "UNKNOWN")

    # Enforce DB size limit for write operations
    if sql_type == "WRITE":
        limit_err = _check_db_size_limit(sqlite_file)
        if limit_err is not None:
            _log_event("db_size_limit_hit", {"file": sqlite_file})
            return limit_err

    start = time.monotonic()
    _log_event(
        "sql_start",
        {
            "file": sqlite_file,
            "write": write,
            "sql_type": sql_type,
        },
    )

    # Always open with normal sqlite semantics (mode implied by SQL)
    try:
        conn = await _SQLITE_POOL.get(sqlite_file)
    except Exception as e:
        err_type = _classify_error(e)
        _log_event(
            "db_open_error",
            {"file": sqlite_file, "error": str(e), "error_type": err_type},
        )
        return {
            "success": False,
            "error": f"Could not open database: {str(e)}",
            "error_type": err_type,
            "file": sqlite_file,
        }

    conn.row_factory = aiosqlite.Row

    # reduce lock-related failures
    await conn.execute("PRAGMA busy_timeout = 3000")

    try:
        cursor = await conn.execute(normalized_sql, params or {})
    except Exception as e:
        err_type = _classify_error(e)
        _log_event(
            "sql_exec_error",
            {
                "file": sqlite_file,
                "sql_type": sql_type,
                "error": str(e),
                "error_type": err_type,
            },
        )
        return {
            "success": False,
            "error": f"SQL execution failed: {str(e)}",
            "error_type": err_type,
            "sql": normalized_sql,
        }

    # DDL or DML
    if cursor.description is None:
        await conn.commit()
        elapsed = time.monotonic() - start
        _log_event(
            "sql_write_complete",
            {
                "file": sqlite_file,
                "sql_type": sql_type,
                "rows_affected": cursor.rowcount,
                "elapsed_sec": elapsed,
            },
        )
        return {
            "success": True,
            "message": "Statement executed successfully",
            "rows_affected": cursor.rowcount,
            "sql_type": sql_type,
            "elapsed_sec": elapsed,
        }

    # SELECT (or DML with RETURNING, which also produces rows)
    columns = [c[0] for c in cursor.description]
    rows = await cursor.fetchall()

    # DML with RETURNING returns rows but still opened a transaction - without
    # this commit the write is silently rolled back and the pooled connection
    # is left mid-transaction.
    if getattr(conn, "in_transaction", False):
        await conn.commit()

    total_rows = len(rows)

    truncated = False
    if total_rows > MAX_RESULT_ROWS:
        rows = rows[:MAX_RESULT_ROWS]
        truncated = True

    elapsed = time.monotonic() - start
    _log_event(
        "sql_read_complete",
        {
            "file": sqlite_file,
            "sql_type": sql_type,
            "row_count": total_rows,
            "truncated": truncated,
            "elapsed_sec": elapsed,
        },
    )

    return {
        "success": True,
        "columns": columns,
        "rows": [
            [None if v is None else str(v) for v in row]
            for row in rows
        ],
        "row_count": total_rows,
        "truncated": truncated,
        "max_rows": MAX_RESULT_ROWS,
        "sql_type": sql_type,
        "elapsed_sec": elapsed,
    }



# --------------------------------------------------------
# Documentation Search (FTS5)
# --------------------------------------------------------

DOCS_DB_PATH = Path(os.environ.get("DOCS_DB_PATH", str(BASE_DIR / "docs.db")))  # docs + embeddings

# --------------------------------------------------------
# Embedding Cache (mmap-backed for instant load)
# --------------------------------------------------------

# Cache file paths (next to docs.db)
EMBED_CACHE_DIR = BASE_DIR / "embed_cache"
EMBED_CACHE_EMBEDDINGS = EMBED_CACHE_DIR / "embeddings.npy"
EMBED_CACHE_CHUNK_IDS = EMBED_CACHE_DIR / "chunk_ids.npy"
EMBED_CACHE_META = EMBED_CACHE_DIR / "meta.json"

_EMBEDDING_CACHE = {
    "loaded": False,
    "chunk_ids": None,      # np.array of chunk IDs
    "embeddings": None,     # np.array shape (N, dim) - mmap'd or in-memory
    "id_to_idx": None,      # dict mapping chunk_id -> array index
    "count": 0,
    "mmap": False           # True if using mmap'd arrays
}


def _get_db_embedding_count_sync() -> tuple[int, float]:
    """Sync helper to get embedding count and DB mtime."""
    import sqlite3
    if not DOCS_DB_PATH.exists():
        return 0, 0.0
    conn = sqlite3.connect(str(DOCS_DB_PATH))
    try:
        count = conn.execute("SELECT COUNT(*) FROM doc_embeddings").fetchone()[0]
        mtime = DOCS_DB_PATH.stat().st_mtime
        return count, mtime
    finally:
        conn.close()


def _is_cache_valid() -> bool:
    """Check if mmap cache exists and matches current DB state."""
    if not all(p.exists() for p in [EMBED_CACHE_EMBEDDINGS, EMBED_CACHE_CHUNK_IDS, EMBED_CACHE_META]):
        return False
    
    try:
        with open(EMBED_CACHE_META, 'r') as f:
            meta = json.load(f)
        
        db_count, _ = _get_db_embedding_count_sync()
        
        # Cache valid if embedding count matches (mtime check removed - 
        # WAL checkpoints and vacuums update mtime without changing embeddings)
        return meta.get("count") == db_count
    except Exception:
        return False


def _load_mmap_cache() -> bool:
    """Load embeddings via mmap (instant). Returns True on success."""
    global _EMBEDDING_CACHE
    
    try:
        start = time.monotonic()
        
        # mmap the arrays - OS pages in data on demand
        embeddings = np.load(str(EMBED_CACHE_EMBEDDINGS), mmap_mode='r')
        chunk_ids = np.load(str(EMBED_CACHE_CHUNK_IDS), mmap_mode='r')
        
        # Build id_to_idx mapping (this is fast, just integers)
        id_to_idx = {int(cid): idx for idx, cid in enumerate(chunk_ids)}
        
        _EMBEDDING_CACHE["chunk_ids"] = chunk_ids
        _EMBEDDING_CACHE["embeddings"] = embeddings
        _EMBEDDING_CACHE["id_to_idx"] = id_to_idx
        _EMBEDDING_CACHE["count"] = len(chunk_ids)
        _EMBEDDING_CACHE["loaded"] = True
        _EMBEDDING_CACHE["mmap"] = True
        
        elapsed = time.monotonic() - start
        gb_size = embeddings.nbytes / 1024**3
        logger.info(f"Embedding cache mmap'd: {len(chunk_ids):,} vectors ({gb_size:.2f}GB) in {elapsed:.3f}s")
        
        return True
    except Exception as e:
        logger.warning(f"Failed to load mmap cache: {e}")
        return False


def _load_embeddings_sync() -> tuple | None:
    """Sync SQLite load with parallel decode. Returns (count, embed_dim, chunk_ids, embeddings) or None."""
    import sqlite3
    
    conn = sqlite3.connect(str(DOCS_DB_PATH))
    try:
        count = conn.execute("SELECT COUNT(*) FROM doc_embeddings").fetchone()[0]
        if count == 0:
            return None
        
        # Detect embedding dimensions
        first = conn.execute("SELECT embedding FROM doc_embeddings LIMIT 1").fetchone()
        if not first:
            return None
        embed_dim = len(first[0]) // 4
        
        # Fetch all rows (single SQLite call)
        rows = conn.execute("SELECT chunk_id, embedding FROM doc_embeddings ORDER BY chunk_id").fetchall()
        
        # Pre-allocate arrays
        chunk_ids = np.zeros(count, dtype=np.int64)
        embeddings = np.zeros((count, embed_dim), dtype=np.float32)
        
        # Parallel decode with ThreadPool (numpy releases GIL for frombuffer)
        num_workers = min(12, os.cpu_count() or 4)
        
        def decode_chunk(args):
            """Decode a chunk of rows, return (start_idx, chunk_ids, embeddings)."""
            start_idx, chunk_rows = args
            n = len(chunk_rows)
            local_ids = np.zeros(n, dtype=np.int64)
            local_embs = np.zeros((n, embed_dim), dtype=np.float32)
            for i, (chunk_id, emb_bytes) in enumerate(chunk_rows):
                local_ids[i] = chunk_id
                local_embs[i] = np.frombuffer(emb_bytes, dtype=np.float32)
            return start_idx, local_ids, local_embs
        
        # Split rows into chunks for parallel processing
        chunk_size = max(1, len(rows) // num_workers)
        work_items = []
        for i in range(0, len(rows), chunk_size):
            work_items.append((i, rows[i:i + chunk_size]))
        
        # Parallel decode
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(decode_chunk, work_items))
        
        # Copy results into pre-allocated arrays
        for start_idx, local_ids, local_embs in results:
            n = len(local_ids)
            chunk_ids[start_idx:start_idx + n] = local_ids
            embeddings[start_idx:start_idx + n] = local_embs
        
        del rows  # Free tuple references
        return count, embed_dim, chunk_ids, embeddings
    finally:
        conn.close()


async def _load_embeddings_from_sqlite() -> bool:
    """Slow path: load all embeddings from SQLite, then export to mmap cache."""
    global _EMBEDDING_CACHE
    import asyncio
    
    try:
        logger.info("Loading embeddings from SQLite (slow path)...")
        start = time.monotonic()
        
        # Run sync SQLite in thread pool - one dispatch for entire operation
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, _load_embeddings_sync)
        
        if result is None:
            return False
        
        count, embed_dim, chunk_ids, embeddings = result
        
        load_elapsed = time.monotonic() - start
        logger.info(f"SQLite load complete: {count:,} vectors in {load_elapsed:.1f}s")
        
        # Build index
        id_to_idx = {int(cid): idx for idx, cid in enumerate(chunk_ids)}
        
        # Export to mmap cache for next time
        export_start = time.monotonic()
        EMBED_CACHE_DIR.mkdir(exist_ok=True)
        
        np.save(str(EMBED_CACHE_EMBEDDINGS), embeddings)
        np.save(str(EMBED_CACHE_CHUNK_IDS), chunk_ids)
        
        db_mtime = DOCS_DB_PATH.stat().st_mtime
        with open(EMBED_CACHE_META, 'w') as f:
            json.dump({"count": count, "embed_dim": embed_dim, "db_mtime": db_mtime}, f)
        
        export_elapsed = time.monotonic() - export_start
        logger.info(f"Exported mmap cache in {export_elapsed:.1f}s (next load will be instant)")
        
        # Store in cache
        _EMBEDDING_CACHE["chunk_ids"] = chunk_ids
        _EMBEDDING_CACHE["embeddings"] = embeddings
        _EMBEDDING_CACHE["id_to_idx"] = id_to_idx
        _EMBEDDING_CACHE["count"] = count
        _EMBEDDING_CACHE["loaded"] = True
        _EMBEDDING_CACHE["mmap"] = False
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to load embeddings from SQLite: {e}")
        return False


async def _load_embeddings_to_cache() -> bool:
    """
    Load embeddings - tries mmap cache first (instant), falls back to SQLite.
    
    mmap load: <1 second (OS pages data on demand)
    SQLite load: ~150 seconds for 1.3M embeddings
    """
    global _EMBEDDING_CACHE
    
    if _EMBEDDING_CACHE["loaded"]:
        return True
    
    if not DOCS_DB_PATH.exists():
        return False
    
    # Try mmap cache first (instant)
    if _is_cache_valid():
        if _load_mmap_cache():
            return True
    
    # Fall back to SQLite (slow, but exports cache for next time)
    return await _load_embeddings_from_sqlite()


def _invalidate_embedding_cache():
    """Clear cache (call after re-embedding)."""
    global _EMBEDDING_CACHE
    _EMBEDDING_CACHE = {
        "loaded": False,
        "chunk_ids": None,
        "embeddings": None,
        "id_to_idx": None,
        "count": 0,
        "mmap": False
    }
    
    # Also delete mmap cache files so they get regenerated
    for p in [EMBED_CACHE_EMBEDDINGS, EMBED_CACHE_CHUNK_IDS, EMBED_CACHE_META]:
        if p.exists():
            p.unlink()
            logger.info(f"Deleted stale cache: {p.name}")


async def _docs_search(
    query: str,
    doc_type: str | None = None,
    source: str | None = None,
    limit: int = 10,
    escape: bool = True
) -> dict:
    """
    Search ingested documentation using FTS5 full-text search.
    
    The docs.db contains ~4GB of ingested documentation including:
    - DevDocs exports (DOM, CSS, JS, Python, Rust, C++, etc.)
    - Harvested markdown (arxiv papers, github readmes, tutorials)
    - HTML documentation (API docs, guides)
    - Code examples and references
    
    Args:
        query: Search terms. By default, special chars are escaped and terms joined with OR.
        doc_type: Filter by type: devdocs, markdown, html, text, code
        source: Filter by source: devdocs:dom, arxiv, github, kv-cache, etc.
        limit: Max results (default 10, max 50)
        escape: Auto-escape query for safety (default True). Set False for raw FTS5 syntax:
                AND, OR, NOT, NEAR, "phrase", prefix*, column:term
    
    Returns:
        Matching chunks with context headers and document metadata.
    """
    if not DOCS_DB_PATH.exists():
        return {
            "success": False,
            "error": "docs.db not found. Run scripts/ingest_docs.py to create it.",
            "hint": "python scripts/ingest_docs.py"
        }
    
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    
    limit = min(max(1, limit), 50)  # Clamp to 1-50
    
    # Escape special FTS5 characters (unless raw mode requested)
    escaped_query = _escape_fts5(query) if escape else query
    
    try:
        conn = await _SQLITE_POOL.get(str(DOCS_DB_PATH))
        
        # Build FTS5 query with optional filters
        sql = """
            SELECT 
                c.content,
                c.context_header,
                c.token_count,
                d.path,
                d.title,
                d.doc_type,
                d.source,
                bm25(chunks_fts) as score
            FROM chunks_fts
            JOIN chunks c ON chunks_fts.rowid = c.id
            JOIN documents d ON c.doc_id = d.id
            WHERE chunks_fts MATCH ?
        """
        params = [escaped_query]
        
        if doc_type:
            sql += " AND d.doc_type = ?"
            params.append(doc_type)
        
        if source:
            sql += " AND d.source = ?"
            params.append(source)
        
        sql += " ORDER BY score LIMIT ?"
        params.append(limit)
        
        cursor = await conn.execute(sql, params)
        rows = await cursor.fetchall()
        
        results = []
        for row in rows:
            results.append({
                "content": row[0][:1000] + "..." if len(row[0]) > 1000 else row[0],
                "context": row[1],
                "tokens": row[2],
                "path": row[3],
                "title": row[4],
                "doc_type": row[5],
                "source": row[6],
                "score": round(row[7], 3)
            })
        
        # Get stats
        stats_cursor = await conn.execute(
            "SELECT COUNT(*) FROM documents"
        )
        doc_count = (await stats_cursor.fetchone())[0]
        
        return {
            "success": True,
            "query": query,
            "results": results,
            "count": len(results),
            "total_docs": doc_count,
            "filters": {"doc_type": doc_type, "source": source} if doc_type or source else None,
            "_hint": "For full document, use sqlite(command='docs_full', sql='path/from/result'). Do NOT use fs(read)."
        }
        
    except Exception as e:
        err_type = _classify_error(e)
        _log_event(
            "docs_search_error",
            {"query": query, "error": str(e), "error_type": err_type}
        )
        return {
            "success": False,
            "error": f"Search failed: {str(e)}",
            "error_type": err_type,
            "hint": "Check FTS5 syntax. Use quotes for phrases, * for prefix."
        }


# --------------------------------------------------------
# Full Document Retrieval
# --------------------------------------------------------

async def _docs_full(
    path: str,
    max_chunks: int = 50,
    offset: int = 0
) -> dict:
    """
    Retrieve full document content by path.
    
    Returns all chunks for a document, concatenated in order.
    Use this when you genuinely need the complete document,
    not just relevant sections.
    
    Args:
        path: Document path (exact match or LIKE pattern with %)
        max_chunks: Safety limit on chunks returned (default 50)
    
    Returns:
        Full document content with metadata.
    """
    if not DOCS_DB_PATH.exists():
        return {
            "success": False,
            "error": "docs.db not found"
        }
    
    if not path or not path.strip():
        return {"success": False, "error": "path is required"}
    
    max_chunks = min(max(1, max_chunks), 200)  # Clamp 1-200
    offset = max(0, offset)  # No negative offset
    
    try:
        conn = await _SQLITE_POOL.get(str(DOCS_DB_PATH))
        
        # Find the document
        if '%' in path:
            doc_cursor = await conn.execute(
                "SELECT id, path, title, doc_type, source FROM documents WHERE path LIKE ? LIMIT 1",
                [path]
            )
        else:
            doc_cursor = await conn.execute(
                "SELECT id, path, title, doc_type, source FROM documents WHERE path = ? LIMIT 1",
                [path]
            )
        
        doc_row = await doc_cursor.fetchone()
        if not doc_row:
            return {
                "success": False,
                "error": f"Document not found: {path}",
                "hint": "Use % as wildcard, e.g., '%embeddings-generation%'"
            }
        
        doc_id, doc_path, title, doc_type, source = doc_row
        
        # Get chunks with pagination
        chunk_cursor = await conn.execute(
            "SELECT content, context_header, token_count FROM chunks WHERE doc_id = ? ORDER BY chunk_idx LIMIT ? OFFSET ?",
            [doc_id, max_chunks, offset]
        )
        chunks = await chunk_cursor.fetchall()
        
        # Concatenate content
        full_content = "\n\n".join(chunk[0] for chunk in chunks)
        total_tokens = sum(chunk[2] or 0 for chunk in chunks)
        
        # Check if truncated
        count_cursor = await conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", [doc_id]
        )
        total_chunks = (await count_cursor.fetchone())[0]
        
        # Calculate pagination info
        end_offset = offset + len(chunks)
        has_more = end_offset < total_chunks
        
        return {
            "success": True,
            "path": doc_path,
            "title": title,
            "doc_type": doc_type,
            "source": source,
            "content": full_content,
            "chunks_returned": len(chunks),
            "chunks_total": total_chunks,
            "offset": offset,
            "next_offset": end_offset if has_more else None,
            "tokens": total_tokens,
            "has_more": has_more,
            "_hint": f"To continue, use offset={end_offset}" if has_more else None
        }
        
    except Exception as e:
        return {
            "success": False,
            "error": f"Failed to retrieve document: {str(e)}"
        }


# --------------------------------------------------------
# Docs Search In Document (Hybrid: FTS5 + Semantic within a specific doc)
# --------------------------------------------------------

async def _docs_search_in_doc(
    path: str,
    query: str,
    limit: int = 10,
    threshold: float = 0.3
) -> dict:
    """
    Hybrid search within a specific document (FTS5 + semantic with RRF fusion).
    
    Returns matching chunks with their positions, so you can
    use get_document(path, offset=chunk_idx) to read around them.
    
    Args:
        path: Document path (exact match or LIKE pattern with %)
        query: Search terms to find within the document
        limit: Max results (default 10)
        threshold: Semantic similarity threshold (default 0.3)
    
    Returns:
        Matching chunks with chunk_idx for pagination.
    """
    import time as _time
    start = _time.monotonic()
    
    if not DOCS_DB_PATH.exists():
        return {"success": False, "error": "docs.db not found"}
    
    if not path or not path.strip():
        return {"success": False, "error": "path is required"}
    
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    
    limit = min(max(1, limit), 50)
    fetch_limit = limit * 3
    
    try:
        conn = await _SQLITE_POOL.get(str(DOCS_DB_PATH))
        
        # Find the document
        doc_row = None
        if '%' in path:
            doc_cursor = await conn.execute(
                "SELECT id, path, title FROM documents WHERE path LIKE ? LIMIT 1",
                [path]
            )
            doc_row = await doc_cursor.fetchone()
        else:
            doc_cursor = await conn.execute(
                "SELECT id, path, title FROM documents WHERE path = ? LIMIT 1",
                [path]
            )
            doc_row = await doc_cursor.fetchone()
            
            if not doc_row and not path.endswith(('.md', '.txt', '.json', '.py', '.html')):
                doc_cursor = await conn.execute(
                    "SELECT id, path, title FROM documents WHERE path = ? LIMIT 1",
                    [path + '.md']
                )
                doc_row = await doc_cursor.fetchone()
            
            if not doc_row:
                doc_cursor = await conn.execute(
                    "SELECT id, path, title FROM documents WHERE path LIKE ? LIMIT 5",
                    [path + '%']
                )
                rows = await doc_cursor.fetchall()
                if len(rows) == 1:
                    doc_row = rows[0]
                elif len(rows) > 1:
                    return {
                        "success": False,
                        "error": f"Multiple documents match '{path}'",
                        "suggestions": [r[1] for r in rows]
                    }
        
        if not doc_row:
            return {"success": False, "error": f"Document not found: {path}"}
        
        doc_id, doc_path, title = doc_row
        
        # Get total chunks
        count_cursor = await conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", [doc_id]
        )
        total_chunks = (await count_cursor.fetchone())[0]
        
        # FTS5 Search
        escaped_query = _escape_fts5(query)
        fts_results = {}
        
        try:
            fts_cursor = await conn.execute(
                """
                SELECT c.id, c.chunk_idx, c.content, c.context_header, bm25(chunks_fts) as score
                FROM chunks_fts
                JOIN chunks c ON chunks_fts.rowid = c.id
                WHERE chunks_fts MATCH ? AND c.doc_id = ?
                ORDER BY score LIMIT ?
                """,
                [escaped_query, doc_id, fetch_limit]
            )
            for rank, row in enumerate(await fts_cursor.fetchall()):
                chunk_id, chunk_idx, content, header, score = row
                fts_results[chunk_id] = (rank, chunk_idx, content, header)
        except Exception as e:
            logger.warning(f"FTS5 search failed: {e}")
        
        # Semantic Search (using RAM cache)
        sem_results = {}
        try:
            # Load embeddings cache if not already loaded
            cache_ready = await _load_embeddings_to_cache()
            if cache_ready and _EMBEDDING_CACHE["count"] > 0:
                # Get chunk IDs for this document
                doc_chunks_cursor = await conn.execute(
                    "SELECT id FROM chunks WHERE doc_id = ?", [doc_id]
                )
                doc_chunk_ids = {row[0] for row in await doc_chunks_cursor.fetchall()}
                
                if doc_chunk_ids:
                    # Embed query
                    query_vec = await embed_query_async(query)
                    
                    # Find indices in cache that match our doc's chunks
                    cache_chunk_ids = _EMBEDDING_CACHE["chunk_ids"]
                    # Dict lookups per doc chunk, not a Python scan over all 2.2M
                    # cached ids (same optimization as _docs_semantic_search)
                    cache_id_to_idx = _EMBEDDING_CACHE["id_to_idx"]
                    doc_indices = sorted(cache_id_to_idx[cid] for cid in doc_chunk_ids if cid in cache_id_to_idx)
                    
                    if doc_indices:
                        # Get embeddings for just this doc's chunks
                        doc_embeddings = _EMBEDDING_CACHE["embeddings"][doc_indices]
                        similarities = np.dot(doc_embeddings, query_vec)
                        
                        # Get chunk metadata
                        chunk_meta_cursor = await conn.execute(
                            f"SELECT id, chunk_idx, content, context_header FROM chunks WHERE doc_id = ?",
                            [doc_id]
                        )
                        chunk_meta = {row[0]: (row[1], row[2], row[3]) for row in await chunk_meta_cursor.fetchall()}
                        
                        # Build scored list
                        scored = []
                        for idx, cache_idx in enumerate(doc_indices):
                            chunk_id = cache_chunk_ids[cache_idx]
                            sim = float(similarities[idx])
                            if sim >= threshold and chunk_id in chunk_meta:
                                chunk_idx, content, header = chunk_meta[chunk_id]
                                scored.append((sim, chunk_id, chunk_idx, content, header))
                        
                        scored.sort(key=lambda x: -x[0])
                        for rank, (sim, chunk_id, chunk_idx, content, header) in enumerate(scored[:fetch_limit]):
                            sem_results[chunk_id] = (rank, chunk_idx, content, header, sim)
        except Exception as e:
            logger.warning(f"Semantic search failed: {e}")
        
        # RRF Fusion
        rrf_scores = {}
        chunk_data = {}
        
        for chunk_id, (rank, chunk_idx, content, header) in fts_results.items():
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1.0 / (RRF_K + rank + 1)
            chunk_data[chunk_id] = (chunk_idx, content, header, ["fts"])
        
        for chunk_id, (rank, chunk_idx, content, header, sim) in sem_results.items():
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1.0 / (RRF_K + rank + 1)
            if chunk_id not in chunk_data:
                chunk_data[chunk_id] = (chunk_idx, content, header, ["sem"])
            else:
                chunk_data[chunk_id][3].append("sem") if "sem" not in chunk_data[chunk_id][3] else None
        
        sorted_chunks = sorted(rrf_scores.items(), key=lambda x: -x[1])[:limit]
        
        results = []
        for chunk_id, rrf_score in sorted_chunks:
            chunk_idx, content, header, sources = chunk_data.get(chunk_id, (0, "", "", []))
            sim = sem_results.get(chunk_id, (0, 0, "", "", 0.0))[4] if chunk_id in sem_results else None
            preview = content[:500] + "..." if len(content) > 500 else content
            result_item = {
                "chunk_id": chunk_id,
                "chunk_idx": chunk_idx,
                "preview": preview,
                "context_header": header,
                "rrf_score": round(rrf_score, 4),
                "sources": sources
            }
            if sim is not None:
                result_item["similarity"] = round(sim, 3)
            results.append(result_item)
        
        return {
            "success": True,
            "path": doc_path,
            "title": title,
            "query": query,
            "matches": results,
            "match_count": len(results),
            "total_chunks": total_chunks,
            "fts_matches": len(fts_results),
            "sem_matches": len(sem_results),
            "elapsed_sec": round(_time.monotonic() - start, 3),
            "_hint": "Use get_document(path, offset=chunk_idx) to read around a match" if results else "No matches found"
        }
        
    except Exception as e:
        return {"success": False, "error": f"Search failed: {str(e)}"}


# --------------------------------------------------------
# Docs Context (expand around a chunk)
# --------------------------------------------------------

async def _docs_context(
    chunk_id: int | None = None,
    before: int = 2,
    after: int = 2,
    path: str | None = None,
    chunk_idx: int | None = None
) -> dict:
    """
    Expand context around a specific chunk.

    When a search result says "as shown above..." but you can't see what's above,
    use this to get surrounding chunks from the same document.

    Lookup by either:
      - chunk_id: database primary key (from search_in_doc results)
      - path + chunk_idx: document path and chunk index
    """
    if not DOCS_DB_PATH.exists():
        return {"success": False, "error": "docs.db not found"}

    if not chunk_id and not (path and chunk_idx is not None):
        return {"success": False, "error": "Provide chunk_id, or path + chunk_idx"}

    before = min(max(0, before), 10)
    after = min(max(0, after), 10)

    try:
        conn = await _SQLITE_POOL.get(str(DOCS_DB_PATH))

        if chunk_id:
            # Lookup by primary key
            target_cursor = await conn.execute(
                """SELECT c.id, c.doc_id, c.chunk_idx, c.content, c.context_header,
                          d.path, d.title, d.doc_type, d.source
                   FROM chunks c
                   JOIN documents d ON c.doc_id = d.id
                   WHERE c.id = ?""",
                [chunk_id]
            )
        else:
            # Lookup by path + chunk_idx
            if '%' in path:
                target_cursor = await conn.execute(
                    """SELECT c.id, c.doc_id, c.chunk_idx, c.content, c.context_header,
                              d.path, d.title, d.doc_type, d.source
                       FROM chunks c
                       JOIN documents d ON c.doc_id = d.id
                       WHERE d.path LIKE ? AND c.chunk_idx = ?""",
                    [path, chunk_idx]
                )
            else:
                target_cursor = await conn.execute(
                    """SELECT c.id, c.doc_id, c.chunk_idx, c.content, c.context_header,
                              d.path, d.title, d.doc_type, d.source
                       FROM chunks c
                       JOIN documents d ON c.doc_id = d.id
                       WHERE d.path = ? AND c.chunk_idx = ?""",
                    [path, chunk_idx]
                )
        target_row = await target_cursor.fetchone()

        if not target_row:
            lookup = f"chunk_id={chunk_id}" if chunk_id else f"path={path}, chunk_idx={chunk_idx}"
            return {"success": False, "error": f"Chunk not found: {lookup}"}
        
        _, doc_id, target_idx, target_content, target_header, doc_path, title, doc_type, source = target_row
        
        min_idx = max(0, target_idx - before)
        max_idx = target_idx + after
        
        context_cursor = await conn.execute(
            """SELECT chunk_idx, content, context_header
               FROM chunks
               WHERE doc_id = ? AND chunk_idx >= ? AND chunk_idx <= ?
               ORDER BY chunk_idx""",
            [doc_id, min_idx, max_idx]
        )
        context_rows = await context_cursor.fetchall()
        
        count_cursor = await conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", [doc_id]
        )
        total_chunks = (await count_cursor.fetchone())[0]
        
        chunks = []
        for row in context_rows:
            idx, content, header = row
            position = idx - target_idx
            chunks.append({
                "position": position,
                "chunk_idx": idx,
                "content": content,
                "context_header": header,
                "is_target": position == 0
            })
        
        return {
            "success": True,
            "chunk_id": chunk_id,
            "doc_path": doc_path,
            "title": title,
            "doc_type": doc_type,
            "source": source,
            "target_chunk_idx": target_idx,
            "total_chunks_in_doc": total_chunks,
            "chunks": chunks,
            "_hint": f"Target chunk at position 0. Showing {min_idx} to {max_idx} of {total_chunks-1}."
        }
        
    except Exception as e:
        return {"success": False, "error": f"Context retrieval failed: {str(e)}"}


# --------------------------------------------------------
# Semantic Search (Embeddings)
# --------------------------------------------------------

# The database must contain ONLY 2560-d Qwen3-Embedding-4B vectors.
# Use scripts/embed_docs.py to populate the doc_embeddings table.


async def _docs_semantic_search(
    query: str,
    limit: int = 10,
    threshold: float = 0.3,  # Raised from 0.0 to filter low-quality matches
    doc_type: str | None = None,
    source: str | None = None,
    rebuild: bool = False
) -> dict:
    """
    Semantic search over docs.db using cosine similarity.
    
    Uses RAM-cached embeddings for fast vectorized search.
    First call loads ~2.5GB into RAM, subsequent calls are instant.
    
    Args:
        query: Search query text
        limit: Max results (1-50)
        threshold: Min similarity score (0.0-1.0)
        doc_type: Filter by document type
        source: Filter by source
        rebuild: Force reload cache
    
    Returns:
        Matching chunks ranked by cosine similarity.
    """
    if not DOCS_DB_PATH.exists():
        return {
            "success": False,
            "error": "docs.db not found. Run scripts/ingest_docs.py first."
        }
    
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    
    limit = min(max(1, limit), 50)  # Clamp 1-50
    threshold = max(0.0, min(1.0, threshold))  # Clamp 0-1
    
    start = time.monotonic()
    
    try:
        # Invalidate cache if requested
        if rebuild:
            _invalidate_embedding_cache()
        
        # Load embeddings into RAM cache (first call only)
        cache_ready = await _load_embeddings_to_cache()
        if not cache_ready:
            return {
                "success": False,
                "error": "No embeddings found. Run: python scripts/embed_docs.py",
                "hint": "Bulk embedding must be done via script before semantic search works."
            }
        
        cache_load_time = time.monotonic() - start
        
        # Embed query using embedding server (or fallback)
        query_vec = await embed_query_async(query)
        
        # Vectorized cosine similarity (embeddings are pre-normalized)
        # Single matrix multiply: (1, dim) @ (dim, N) = (1, N)
        similarities = np.dot(_EMBEDDING_CACHE["embeddings"], query_vec)
        
        # Apply filters if needed
        valid_mask = None
        conn = await _SQLITE_POOL.get(str(DOCS_DB_PATH))
        
        if doc_type or source:
            filter_parts = []
            filter_params = []
            if doc_type:
                filter_parts.append("d.doc_type = ?")
                filter_params.append(doc_type)
            if source:
                filter_parts.append("d.source = ?")
                filter_params.append(source)
            
            cursor = await conn.execute(
                f"SELECT c.id FROM chunks c JOIN documents d ON c.doc_id = d.id WHERE {' AND '.join(filter_parts)}",
                filter_params
            )
            valid_ids = {row[0] for row in await cursor.fetchall()}
            
            # OPTIMIZED: Build index array of valid chunks instead of O(N) boolean mask
            # This avoids 2.1M dict lookups when filtering
            id_to_idx = _EMBEDDING_CACHE["id_to_idx"]
            valid_indices = np.array(
                [id_to_idx[cid] for cid in valid_ids if cid in id_to_idx],
                dtype=np.int64
            )
            
            if len(valid_indices) == 0:
                # No matching chunks after filter
                similarities = np.full(len(similarities), -1.0)
            else:
                # Zero out all, then restore only valid
                all_sims = similarities.copy()
                similarities = np.full(len(similarities), -1.0)
                similarities[valid_indices] = all_sims[valid_indices]
        
        # Apply threshold
        if threshold > 0:
            similarities = np.where(similarities >= threshold, similarities, -1.0)
        
        # Get top-k indices using argpartition (O(N) vs O(N log N) for argsort)
        # Only valid similarities are > -1.0
        valid_count = np.sum(similarities > -1.0)
        if valid_count == 0:
            top_indices = []
        elif valid_count <= limit:
            # Fewer valid results than limit - just get all valid
            top_indices = np.where(similarities > -1.0)[0]
            top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]
        else:
            # Use argpartition for O(N) top-k selection
            top_indices = np.argpartition(similarities, -limit)[-limit:]
            # Sort the top-k by similarity descending
            top_indices = top_indices[np.argsort(similarities[top_indices])[::-1]]
        
        top_indices = list(top_indices)
        
        if not top_indices:
            return {
                "success": True,
                "query": query,
                "results": [],
                "count": 0,
                "embedded_chunks": _EMBEDDING_CACHE["count"],
                "elapsed_sec": round(time.monotonic() - start, 3),
                "_hint": "For full document, use sqlite(command='docs_full', sql='path/from/result'). Do NOT use fs(read)."
            }
        
        # Get chunk IDs and similarities for top results
        top_chunk_ids = [int(_EMBEDDING_CACHE["chunk_ids"][i]) for i in top_indices]
        sim_map = {int(_EMBEDDING_CACHE["chunk_ids"][i]): float(similarities[i]) for i in top_indices}
        
        # Fetch metadata for top chunks
        placeholders = ",".join("?" * len(top_chunk_ids))
        cursor = await conn.execute(
            f"""
            SELECT c.id, c.content, c.context_header, d.path, d.title, d.doc_type, d.source
            FROM chunks c
            JOIN documents d ON c.doc_id = d.id
            WHERE c.id IN ({placeholders})
            """,
            top_chunk_ids
        )
        
        rows = await cursor.fetchall()
        
        # Build results with similarity scores
        results = []
        for row in rows:
            chunk_id = row[0]
            content = row[1]
            results.append({
                "content": content[:1000] + "..." if len(content) > 1000 else content,
                "context": row[2],
                "path": row[3],
                "title": row[4],
                "doc_type": row[5],
                "source": row[6],
                "similarity": round(sim_map.get(chunk_id, 0), 4)
            })
        
        # Sort by similarity descending
        results.sort(key=lambda x: x["similarity"], reverse=True)
        
        elapsed = time.monotonic() - start
        _log_event("semantic_search_complete", {
            "query": query[:100],
            "results": len(results),
            "cache_load_sec": round(cache_load_time, 3),
            "elapsed_sec": round(elapsed, 3)
        })
        
        return {
            "success": True,
            "query": query,
            "results": results,
            "count": len(results),
            "embedded_chunks": _EMBEDDING_CACHE["count"],
            "elapsed_sec": round(elapsed, 3),
            "_hint": "For full document, use sqlite(command='docs_full', sql='path/from/result'). Do NOT use fs(read)."
        }
        
    except Exception as e:
        err_type = _classify_error(e)
        _log_event("semantic_search_error", {
            "query": query[:100],
            "error": str(e),
            "error_type": err_type
        })
        return {
            "success": False,
            "error": f"Semantic search failed: {str(e)}",
            "error_type": err_type
        }


async def _rerank_results(
    query: str,
    results: list,
    top_n: int = 10
) -> list:
    """
    Rerank results using BGE cross-encoder reranker.
    
    Args:
        query: Original search query
        results: List of result dicts with 'content' field
        top_n: Number of results to return after reranking
    
    Returns:
        Reranked results list, or original if reranker fails
    """
    if not results:
        return results
    
    # Extract content for reranking
    documents = []
    for r in results:
        content = r.get("content") or r.get("title") or ""
        documents.append(content[:1000])  # Limit doc length for reranker
    
    try:
        async with httpx.AsyncClient(timeout=RERANKER_TIMEOUT) as client:
            response = await client.post(
                RERANKER_URL,
                json={
                    "model": "reranker",
                    "query": query,
                    "documents": documents
                }
            )
            
            if response.status_code != 200:
                logger.warning(f"Reranker returned {response.status_code}, using original order")
                return results[:top_n]
            
            data = response.json()
            ranked = sorted(
                data.get("results", []),
                key=lambda x: x.get("relevance_score", 0),
                reverse=True
            )
            
            # Reorder results by reranker scores
            reranked = []
            for r in ranked[:top_n]:
                idx = r.get("index")
                if idx is not None and idx < len(results):
                    result = results[idx].copy()
                    result["rerank_score"] = round(r.get("relevance_score", 0), 4)
                    reranked.append(result)
            
            return reranked
            
    except Exception as e:
        logger.warning(f"Reranker unavailable ({e}), using original order")
        return results[:top_n]


async def _docs_hybrid_search(
    query: str,
    doc_type: str | None = None,
    source: str | None = None,
    limit: int = 10,
    threshold: float = SEMANTIC_THRESHOLD,
    rerank: bool = False,
    rerank_top_n: int = 20
) -> dict:
    """
    Hybrid search combining FTS5 keyword + semantic embeddings with RRF fusion.
    
    Runs both searches in parallel, merges via Reciprocal Rank Fusion.
    Optionally reranks with BGE cross-encoder for better precision.
    
    Reranking is OFF by default (optional add-on). Enable with rerank=True
    and a running reranker. retrieve() skips rerank to avoid double-reranking.
    
    Args:
        query: Search query text
        doc_type: Filter by document type
        source: Filter by source
        limit: Max results (default 10)
        threshold: Min similarity for semantic (default from config.SEMANTIC_THRESHOLD)
        rerank: Use cross-encoder reranker (default False, optional)
        rerank_top_n: Candidates to fetch before reranking (default 20)
    
    Returns:
        Merged results ranked by RRF score (and optionally rerank score).
    """
    import asyncio
    
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    
    start = time.monotonic()
    
    # Run both searches in parallel
    fts_task = _docs_search(
        query=query,
        doc_type=doc_type,
        source=source,
        limit=limit * 2  # Get more candidates for fusion
    )
    
    sem_task = _docs_semantic_search(
        query=query,
        doc_type=doc_type,
        source=source,
        limit=limit * 2,
        threshold=threshold
    )
    
    fts_result, sem_result = await asyncio.gather(fts_task, sem_task, return_exceptions=True)
    
    # Handle errors gracefully
    fts_results = []
    sem_results = []
    
    if isinstance(fts_result, dict) and fts_result.get("success"):
        fts_results = fts_result.get("results", [])
    
    if isinstance(sem_result, dict) and sem_result.get("success"):
        sem_results = sem_result.get("results", [])
    
    if not fts_results and not sem_results:
        return {
            "success": True,
            "query": query,
            "results": [],
            "stats": {
                "elapsed_sec": round(time.monotonic() - start, 3),
                "candidates": 0,
                "returned": 0
            }
        }
    
    # RRF Fusion: score = sum(1 / (k + rank)) for each source
    # FIXED: Each doc contributes only ONE RRF term per source (best rank wins)
    rrf_scores: dict[str, float] = {}  # path -> score
    result_map: dict[str, dict] = {}   # path -> result
    fts_seen: set[str] = set()  # Track paths already scored from FTS
    sem_seen: set[str] = set()  # Track paths already scored from semantic
    
    def content_key(r: dict) -> str:
        """Create unique key for deduplication based on path."""
        return r.get("path", "")
    
    # Score FTS results (first occurrence per path only)
    for rank, r in enumerate(fts_results):
        key = content_key(r)
        if not key or key in fts_seen:
            continue
        fts_seen.add(key)
        rrf_scores[key] = rrf_scores.get(key, 0) + 1.0 / (RRF_K + rank + 1)
        if key not in result_map:
            result_map[key] = r
        result_map[key]["fts_rank"] = rank + 1
    
    # Score semantic results (first occurrence per path only)
    for rank, r in enumerate(sem_results):
        key = content_key(r)
        if not key or key in sem_seen:
            continue
        sem_seen.add(key)
        rrf_scores[key] = rrf_scores.get(key, 0) + 1.0 / (RRF_K + rank + 1)
        if key not in result_map:
            result_map[key] = r
        result_map[key]["sem_rank"] = rank + 1
    
    # Anti-magnet policy: penalize magnet paths if query lacks LLM triggers
    allow_magnets = _query_has_magnet_triggers(query)
    magnet_penalized = 0
    
    if not allow_magnets:
        for key in rrf_scores:
            if _is_magnet_path(key):
                rrf_scores[key] *= MAGNET_PENALTY
                result_map[key]["_magnet_penalized"] = True
                magnet_penalized += 1
    
    # Lexical gate: if FTS returned too few results, we have weak lexical anchors
    # In that case, filter out low-confidence semantic-only results
    weak_lexical = len(fts_results) < LEXICAL_GATE_MIN_RESULTS
    
    # Sort by RRF score - fetch more candidates if reranking
    fusion_limit = rerank_top_n if rerank else limit
    sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
    
    results = []
    for key in sorted_keys[:fusion_limit]:
        r = result_map[key]
        
        # Lexical gate: skip semantic-only results with low similarity when FTS is weak
        if weak_lexical and not r.get("fts_rank"):
            sim = r.get("similarity", 0)
            if sim < LEXICAL_GATE_BOOSTED_THRESHOLD:
                continue
        
        r["rrf_score"] = round(rrf_scores[key], 4)
        # Mark source(s)
        sources = []
        if r.get("fts_rank"):
            sources.append(f"fts#{r['fts_rank']}")
        if r.get("sem_rank"):
            sources.append(f"sem#{r['sem_rank']}")
        r["match_sources"] = sources
        results.append(r)
    
    # Optional cross-encoder reranking
    reranked = False
    total_candidates = len(fts_results) + len(sem_results)
    logger.info(f"docs_hybrid: rerank={rerank}, results_count={len(results)}")
    if rerank and results:
        results = await _rerank_results(query, results, top_n=limit)
        reranked = len(results) > 0 and "rerank_score" in results[0]
        logger.info(f"docs_hybrid: after rerank, reranked={reranked}, first_keys={list(results[0].keys()) if results else []}")
    else:
        results = results[:limit]
    
    # Strip internal scoring/fusion fields - ordering communicates rank
    for r in results:
        for key in ("score", "fts_rank", "sem_rank", "rrf_score", "match_sources",
                     "rerank_score", "tokens", "similarity", "doc_type", "source",
                     "_magnet_penalized"):
            r.pop(key, None)
    
    return {
        "success": True,
        "query": query,
        "results": results,
        "stats": {
            "elapsed_sec": round(time.monotonic() - start, 3),
            "candidates": total_candidates,
            "returned": len(results)
        }
    }


# --------------------------------------------------------
# Conversation Search (archived transcripts)
# --------------------------------------------------------

CONV_DB_PATH = BASE_DIR / "conversations.db"

# Conversation embedding cache (separate from docs)
_CONV_EMBEDDING_CACHE = {
    "loaded": False,
    "chunk_ids": None,
    "embeddings": None,
    "id_to_idx": None,
    "count": 0
}


async def _load_conv_embeddings_to_cache() -> bool:
    """Load conversation embeddings into RAM."""
    global _CONV_EMBEDDING_CACHE
    
    if _CONV_EMBEDDING_CACHE["loaded"]:
        return True
    
    if not CONV_DB_PATH.exists():
        return False
    
    try:
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        
        cursor = await conn.execute("SELECT COUNT(*) FROM conversation_embeddings")
        count = (await cursor.fetchone())[0]
        
        if count == 0:
            return False
        
        # Detect embedding dimension from first row
        cursor = await conn.execute("SELECT embedding FROM conversation_embeddings LIMIT 1")
        first_row = await cursor.fetchone()
        if not first_row:
            return False
        embed_dim = len(first_row[0]) // 4  # 4 bytes per float32
        
        logger.info(f"Loading {count:,} conversation embeddings ({embed_dim}d) into RAM...")
        start = time.monotonic()
        
        chunk_ids = np.zeros(count, dtype=np.int64)
        embeddings = np.zeros((count, embed_dim), dtype=np.float32)
        id_to_idx = {}
        
        cursor = await conn.execute("SELECT chunk_id, embedding FROM conversation_embeddings ORDER BY chunk_id")
        idx = 0
        async for row in cursor:
            chunk_id, emb_bytes = row[0], row[1]
            chunk_ids[idx] = chunk_id
            embeddings[idx] = np.frombuffer(emb_bytes, dtype=np.float32)
            id_to_idx[chunk_id] = idx
            idx += 1
        
        _CONV_EMBEDDING_CACHE["chunk_ids"] = chunk_ids
        _CONV_EMBEDDING_CACHE["embeddings"] = embeddings
        _CONV_EMBEDDING_CACHE["id_to_idx"] = id_to_idx
        _CONV_EMBEDDING_CACHE["count"] = count
        _CONV_EMBEDDING_CACHE["loaded"] = True
        
        elapsed = time.monotonic() - start
        logger.info(f"Conversation cache loaded: {count:,} vectors in {elapsed:.1f}s")
        return True
        
    except Exception as e:
        logger.error(f"Failed to load conversation embedding cache: {e}")
        return False


async def _conv_search(
    query: str,
    session_id: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 10
) -> dict:
    """
    FTS5 search over archived conversations.
    
    Args:
        query: Search terms (FTS5 syntax)
        session_id: Filter by session (prefix match)
        date_from: Filter by timestamp >= (ISO format)
        date_to: Filter by timestamp <= (ISO format)
        limit: Max results (default 10, max 50)
    
    Note: no role filter - chunks span multi-message windows, so they have
    no single role (conversation_chunks has no role column).
    
    Returns:
        Matching conversation chunks with context.
    """
    if not CONV_DB_PATH.exists():
        return {
            "success": False,
            "error": "conversations.db not found. Run scripts/ingest_conversation.py --all"
        }
    
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    
    limit = min(max(1, limit), 50)
    
    # Escape special FTS5 characters
    escaped_query = _escape_fts5(query)
    
    try:
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        
        sql = """
            SELECT 
                c.id,
                c.content,
                c.context_header,
                c.token_count,
                c.start_msg_idx,
                c.end_msg_idx,
                s.session_id,
                s.first_timestamp,
                s.last_timestamp,
                s.project_dir,
                s.model,
                s.message_count,
                bm25(conversation_chunks_fts) as score
            FROM conversation_chunks_fts
            JOIN conversation_chunks c ON conversation_chunks_fts.rowid = c.id
            JOIN sessions s ON c.session_id = s.session_id
            WHERE conversation_chunks_fts MATCH ?
        """
        params = [escaped_query]
        
        if session_id:
            sql += " AND s.session_id LIKE ?"
            params.append(f"{session_id}%")
        
        if date_from:
            sql += " AND s.first_timestamp >= ?"
            params.append(date_from)
        
        if date_to:
            sql += " AND s.last_timestamp <= ?"
            params.append(date_to)
        
        sql += " ORDER BY score LIMIT ?"
        params.append(limit)
        
        cursor = await conn.execute(sql, params)
        rows = await cursor.fetchall()
        
        results = []
        for row in rows:
            chunk_id = row[0]
            content = row[1]
            start_msg, end_msg = row[4], row[5]
            total_msgs = row[11]
            
            results.append({
                "chunk_id": chunk_id,
                "content": content[:1500] + "..." if len(content) > 1500 else content,
                "context": row[2],
                "msg_range": f"{start_msg}-{end_msg}",
                "session_id": row[6][:12] + "...",
                "date": row[7][:10] if row[7] else None,
                "project": row[9].split("\\")[-1] if row[9] else None,
            })
        
        return {
            "success": True,
            "query": query,
            "results": results,
            "stats": {"returned": len(results)}
        }
        
    except Exception as e:
        return {"success": False, "error": f"Search failed: {e}", "query": query, "escaped": escaped_query}


async def _conv_semantic_search(
    query: str,
    session_id: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 10,
    threshold: float = 0.3
) -> dict:
    """
    Semantic search over archived conversations using embeddings.
    
    Args:
        query: Search query (natural language)
        session_id: Filter by session (prefix match)
        date_from: Filter by timestamp >= (ISO format)
        date_to: Filter by timestamp <= (ISO format)
        limit: Max results (default 10, max 50)
        threshold: Min similarity (0.0-1.0, default 0.3)
    
    Returns:
        Matching conversation chunks ranked by similarity.
    """
    if not CONV_DB_PATH.exists():
        return {
            "success": False,
            "error": "conversations.db not found. Run scripts/ingest_conversation.py --all"
        }
    
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    
    limit = min(max(1, limit), 50)
    threshold = max(0.0, min(1.0, threshold))
    
    start = time.monotonic()
    
    try:
        cache_ready = await _load_conv_embeddings_to_cache()
        if not cache_ready:
            return {
                "success": False,
                "error": "No conversation embeddings. Run scripts/embed_conversations.py"
            }
        
        # Embed query using embedding server (or fallback)
        query_vec = await embed_query_async(query)
        
        # Vectorized cosine similarity
        similarities = np.dot(_CONV_EMBEDDING_CACHE["embeddings"], query_vec)
        
        # Apply filters if needed
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        
        if session_id or date_from or date_to:
            filter_sql = "SELECT c.id FROM conversation_chunks c JOIN sessions s ON c.session_id = s.session_id WHERE 1=1"
            filter_params = []
            
            if session_id:
                filter_sql += " AND s.session_id LIKE ?"
                filter_params.append(f"{session_id}%")
            if date_from:
                filter_sql += " AND s.first_timestamp >= ?"
                filter_params.append(date_from)
            if date_to:
                filter_sql += " AND s.last_timestamp <= ?"
                filter_params.append(date_to)
            
            cursor = await conn.execute(filter_sql, filter_params)
            valid_ids = {row[0] for row in await cursor.fetchall()}
            
            valid_mask = np.array([
                cid in valid_ids for cid in _CONV_EMBEDDING_CACHE["chunk_ids"]
            ], dtype=bool)
            similarities = np.where(valid_mask, similarities, -1.0)
        
        # Apply threshold
        if threshold > 0:
            similarities = np.where(similarities >= threshold, similarities, -1.0)
        
        # Get top-k
        top_indices = np.argsort(similarities)[-limit:][::-1]
        top_indices = [i for i in top_indices if similarities[i] > -1.0]
        
        if not top_indices:
            return {
                "success": True,
                "query": query,
                "results": [],
                "count": 0
            }
        
        top_chunk_ids = [int(_CONV_EMBEDDING_CACHE["chunk_ids"][i]) for i in top_indices]
        sim_map = {int(_CONV_EMBEDDING_CACHE["chunk_ids"][i]): float(similarities[i]) for i in top_indices}
        
        # Fetch metadata with message_count for timeline
        placeholders = ",".join("?" * len(top_chunk_ids))
        cursor = await conn.execute(
            f"""
            SELECT c.id, c.content, c.context_header, c.start_msg_idx, c.end_msg_idx,
                   s.session_id, s.first_timestamp, s.project_dir, s.model, s.message_count
            FROM conversation_chunks c
            JOIN sessions s ON c.session_id = s.session_id
            WHERE c.id IN ({placeholders})
            """,
            top_chunk_ids
        )
        
        rows = await cursor.fetchall()
        
        results = []
        for row in rows:
            chunk_id = row[0]
            content = row[1]
            start_msg, end_msg = row[3], row[4]
            total_msgs = row[9]
            
            results.append({
                "chunk_id": chunk_id,
                "content": content[:1500] + "..." if len(content) > 1500 else content,
                "context": row[2],
                "msg_range": f"{start_msg}-{end_msg}",
                "session_id": row[5][:12] + "...",
                "date": row[6][:10] if row[6] else None,
                "project": row[7].split("\\")[-1] if row[7] else None,
                "_sim": sim_map.get(chunk_id, 0)
            })
        
        results.sort(key=lambda x: x.pop("_sim", 0), reverse=True)
        
        return {
            "success": True,
            "query": query,
            "results": results,
            "stats": {
                "elapsed_sec": round(time.monotonic() - start, 3),
                "returned": len(results)
            }
        }
        
    except Exception as e:
        return {"success": False, "error": f"Semantic search failed: {e}"}


# --------------------------------------------------------
# Utility commands
# --------------------------------------------------------

async def _list_databases() -> dict:
    """
    List all database files under BASE_DIR with basic metadata.
    """
    dbs = []
    for path in BASE_DIR.glob("*.db"):
        try:
            stat = path.stat()
            dbs.append(
                {
                    "name": path.name,
                    "path": str(path),
                    "size_bytes": stat.st_size,
                    "modified_ts": stat.st_mtime,
                }
            )
        except Exception as e:
            _log_event("list_databases_stat_error", {"file": str(path), "error": str(e)})

    return {"success": True, "databases": dbs}


async def _open_database(sqlite_file: str) -> dict:
    """
    Ensure a database file is present and reachable.
    This will create the file if it doesn't exist yet.
    """
    try:
        # just open and validate connection is usable
        conn = await _SQLITE_POOL.get(sqlite_file)
        await conn.execute("PRAGMA busy_timeout = 3000")
        await conn.execute("SELECT 1")
        _log_event("open_database_success", {"file": sqlite_file})
        return {"success": True, "file": sqlite_file}
    except Exception as e:
        err_type = _classify_error(e)
        _log_event(
            "open_database_error",
            {"file": sqlite_file, "error": str(e), "error_type": err_type},
        )
        return {
            "success": False,
            "error": f"Failed to open database: {str(e)}",
            "error_type": err_type,
            "file": sqlite_file,
        }


async def _health_check(sqlite_file: str) -> dict:
    """
    Basic health check:
    - PRAGMA integrity_check
    - sqlite_version
    - file size (if on disk)
    """
    try:
        conn = await _SQLITE_POOL.get(sqlite_file)
        await conn.execute("PRAGMA busy_timeout = 3000")

        cursor = await conn.execute("PRAGMA integrity_check")
        integrity_row = await cursor.fetchone()
        integrity = integrity_row[0] if integrity_row else "unknown"

        cursor = await conn.execute("SELECT sqlite_version()")
        version_row = await cursor.fetchone()
        sqlite_version = version_row[0] if version_row else "unknown"

        size_bytes = None
        try:
            path = Path(sqlite_file)
            if path.exists():
                size_bytes = path.stat().st_size
        except Exception as e:
            _log_event("health_check_size_error", {"file": sqlite_file, "error": str(e)})

        _log_event(
            "health_check",
            {
                "file": sqlite_file,
                "integrity": integrity,
                "sqlite_version": sqlite_version,
                "size_bytes": size_bytes,
            },
        )

        return {
            "success": True,
            "integrity": integrity,
            "sqlite_version": sqlite_version,
            "size_bytes": size_bytes,
            "file": sqlite_file,
        }
    except Exception as e:
        err_type = _classify_error(e)
        _log_event(
            "health_check_error",
            {"file": sqlite_file, "error": str(e), "error_type": err_type},
        )
        return {
            "success": False,
            "error": f"Health check failed: {str(e)}",
            "error_type": err_type,
            "file": sqlite_file,
        }


# --------------------------------------------------------
# Public Entry Point (Single Tool)
# --------------------------------------------------------

async def sqlite(command: str,
                 sqlite_file: str = "",
                 sql: str | None = None,
                 params: dict | None = None,
                 metadata_yaml: str | None = None,
                 write: bool = False):
    """
    SQLite database operations with specialized search commands.
    
    Generic commands (require sqlite_file):
        command="catalog"       → return schema
        command="exec"          → run SQL (read/write)
        command="list_databases"→ list known DB files
        command="open_database" → ensure a DB file is present and reachable
        command="health_check"  → integrity + version report
    
    Docs commands (use docs.db automatically, sqlite_file ignored):
        command="docs_search"          → FTS5 keyword search
        command="docs_semantic_search" → Embedding similarity search
        command="docs_hybrid"          → Both keyword + semantic with RRF fusion
        command="docs_full"            → Full document by path
    
    Conversation commands (use conversations.db automatically, sqlite_file ignored):
        command="conv_search"          → FTS5 keyword search
        command="conv_semantic_search" → Embedding similarity search  
        command="conv_hybrid"          → Both keyword + semantic with RRF fusion
        command="conv_list_sessions"   → List sessions with date/project/model metadata
        command="conv_session_summary" → Quick session overview (first/last substantive messages)
        command="conv_browse"          → Paginate through session messages (substantive_only filter)
        command="conv_context"         → Get surrounding chunks for context
    """

    _log_event(
        "sqlite_command_start",
        {
            "command": command,
            "sqlite_file_raw": sqlite_file,
            "write": write,
        },
    )

    # ============================================================
    # SPECIALIZED COMMANDS - Route BEFORE sqlite_file resolution
    # These use hardcoded DB paths and ignore sqlite_file param
    # ============================================================
    
    # --- DOCS COMMANDS (docs.db) ---
    if command == "docs_search":
        return await _docs_search(
            query=sql or "",
            doc_type=params.get("doc_type") if params else None,
            source=params.get("source") if params else None,
            limit=params.get("limit", 10) if params else 10
        )

    if command == "docs_semantic_search":
        return await _docs_semantic_search(
            query=sql or "",
            limit=params.get("limit", 10) if params else 10,
            threshold=params.get("threshold", 0.3) if params else 0.3,
            doc_type=params.get("doc_type") if params else None,
            source=params.get("source") if params else None,
            rebuild=params.get("rebuild", False) if params else False
        )

    if command == "docs_hybrid":
        logger.info(f"sqlite docs_hybrid: params={params}")
        return await _docs_hybrid_search(
            query=sql or "",
            doc_type=params.get("doc_type") if params else None,
            source=params.get("source") if params else None,
            limit=params.get("limit", 10) if params else 10,
            threshold=params.get("threshold", SEMANTIC_THRESHOLD) if params else SEMANTIC_THRESHOLD,
            rerank=params.get("rerank", True) if params else True,
            rerank_top_n=params.get("rerank_top_n", 20) if params else 20
        )

    if command == "docs_full":
        return await _docs_full(
            path=sql or "",
            max_chunks=params.get("max_chunks", 50) if params else 50,
            offset=params.get("offset", 0) if params else 0
        )

    if command == "docs_context":
        chunk_id = params.get("chunk_id") if params else None
        path = params.get("path") if params else None
        chunk_idx = params.get("chunk_idx") if params else None
        if not chunk_id and not (path and chunk_idx is not None):
            return {"success": False, "error": "chunk_id required, or path + chunk_idx"}
        return await _docs_context(
            chunk_id=int(chunk_id) if chunk_id else None,
            before=params.get("before", 2) if params else 2,
            after=params.get("after", 2) if params else 2,
            path=path,
            chunk_idx=int(chunk_idx) if chunk_idx is not None else None
        )

    if command == "docs_search_in_doc":
        query = params.get("query") if params else None
        if not query:
            return {"success": False, "error": "query required for docs_search_in_doc"}
        return await _docs_search_in_doc(
            path=sql or "",
            query=query,
            limit=params.get("limit", 10) if params else 10,
            threshold=params.get("threshold", 0.3) if params else 0.3
        )

    # --- CONVERSATION COMMANDS (conversations.db) ---
    if command == "conv_search":
        return await _conv_search(
            query=sql or "",
            session_id=params.get("session_id") if params else None,
            date_from=params.get("date_from") if params else None,
            date_to=params.get("date_to") if params else None,
            limit=params.get("limit", 10) if params else 10
        )

    if command == "conv_semantic_search":
        return await _conv_semantic_search(
            query=sql or "",
            session_id=params.get("session_id") if params else None,
            date_from=params.get("date_from") if params else None,
            date_to=params.get("date_to") if params else None,
            limit=params.get("limit", 10) if params else 10,
            threshold=params.get("threshold", 0.3) if params else 0.3
        )

    if command == "conv_hybrid":
        return await _conv_hybrid_search(
            query=sql or "",
            session_id=params.get("session_id") if params else None,
            date_from=params.get("date_from") if params else None,
            date_to=params.get("date_to") if params else None,
            limit=params.get("limit", 10) if params else 10,
            threshold=params.get("threshold", 0.3) if params else 0.3
        )

    if command == "conv_list_sessions":
        return await _conv_list_sessions(
            date_from=params.get("date_from") if params else None,
            date_to=params.get("date_to") if params else None,
            project=params.get("project") if params else None,
            limit=params.get("limit", 20) if params else 20
        )

    if command == "conv_session_summary":
        return await _conv_session_summary(
            session_id=params.get("session_id") if params else None
        )

    if command == "conv_browse":
        return await _conv_browse(
            session_id=params.get("session_id") if params else None,
            start_msg=params.get("start_msg", 0) if params else 0,
            count=params.get("count", 20) if params else 20,
            substantive_only=params.get("substantive_only", True) if params else True
        )

    if command == "conv_context":
        return await _conv_context(
            chunk_id=params.get("chunk_id") if params else None,
            before=params.get("before", 3) if params else 3,
            after=params.get("after", 3) if params else 3
        )

    if command == "list_databases":
        return await _list_databases()

    # ============================================================
    # GENERIC COMMANDS - Require sqlite_file
    # ============================================================
    
    if not sqlite_file:
        return {
            "success": False, 
            "error": f"Command '{command}' requires sqlite_file parameter. "
                     f"Specialized commands (docs_*, conv_*) don't need it."
        }

    # SPECIAL CASES THAT MUST NOT BE REWRITTEN
    if sqlite_file in (":memory:", "file::memory:?cache=shared"):
        resolved_path = sqlite_file
    else:
        # Accept absolute paths directly, relative paths resolve under BASE_DIR
        db_path = Path(sqlite_file)
        if not db_path.is_absolute():
            # Try filename only in BASE_DIR first (most common case)
            candidate = BASE_DIR / Path(sqlite_file).name
            if not candidate.exists():
                # Then try full relative path under BASE_DIR
                candidate = BASE_DIR / sqlite_file
            db_path = candidate
        db_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_path = str(db_path.resolve())

    sqlite_file = resolved_path

    # COMMAND ROUTING
    if command == "open_database":
        return await _open_database(sqlite_file)

    if command == "health_check":
        return await _health_check(sqlite_file)

    if command == "catalog":
        cached = _CATALOG_CACHE.get(sqlite_file)
        now = time.time()
        if cached and now - cached[0] < CATALOG_TTL:
            return {"success": True, "catalog": cached[1]}

        catalog = await _build_catalog(sqlite_file, metadata_yaml)
        _CATALOG_CACHE[sqlite_file] = (now, catalog)
        return {
            "success": True,
            "catalog": catalog
        }

    if command == "exec":
        if not sql:
            return {"success": False, "error": "sql is required"}
        return await _run_sql(sqlite_file, sql, params, write)

    _log_event(
        "unknown_command",
        {
            "command": command,
            "sqlite_file": sqlite_file,
        },
    )
    return {"success": False, "error": f"Unknown command '{command}'"}


# --------------------------------------------------------
# Conversation Hybrid Search (RRF Fusion)
# --------------------------------------------------------

async def _conv_hybrid_search(
    query: str,
    session_id: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 10,
    threshold: float = 0.3
) -> dict:
    """
    Hybrid search combining FTS5 keyword + semantic embeddings with RRF fusion.
    
    Runs both searches in parallel, merges via Reciprocal Rank Fusion.
    Better recall than either method alone.
    """
    import asyncio
    
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    
    start = time.monotonic()
    
    # Run both searches in parallel
    fts_task = _conv_search(
        query=query,
        session_id=session_id,
        date_from=date_from,
        date_to=date_to,
        limit=limit * 2  # Get more candidates for fusion
    )
    
    sem_task = _conv_semantic_search(
        query=query,
        session_id=session_id,
        date_from=date_from,
        date_to=date_to,
        limit=limit * 2,
        threshold=threshold
    )
    
    fts_result, sem_result = await asyncio.gather(fts_task, sem_task, return_exceptions=True)
    
    # Handle errors gracefully
    fts_results = []
    sem_results = []
    
    if isinstance(fts_result, dict) and fts_result.get("success"):
        fts_results = fts_result.get("results", [])
    
    if isinstance(sem_result, dict) and sem_result.get("success"):
        sem_results = sem_result.get("results", [])
    
    if not fts_results and not sem_results:
        return {
            "success": True,
            "query": query,
            "results": [],
            "stats": {
                "elapsed_sec": round(time.monotonic() - start, 3),
                "candidates": 0,
                "returned": 0
            }
        }
    
    # RRF Fusion: score = sum(1 / (k + rank)) for each source
    rrf_scores: dict[str, float] = {}  # content hash -> score
    result_map: dict[str, dict] = {}   # content hash -> result
    
    def content_key(r: dict) -> str:
        """Create unique key for deduplication."""
        return f"{r.get('session_id', '')}:{r.get('msg_range', '')}"
    
    # Score FTS results
    for rank, r in enumerate(fts_results):
        key = content_key(r)
        rrf_scores[key] = rrf_scores.get(key, 0) + 1.0 / (RRF_K + rank + 1)
        if key not in result_map:
            result_map[key] = r
    
    # Score semantic results
    for rank, r in enumerate(sem_results):
        key = content_key(r)
        rrf_scores[key] = rrf_scores.get(key, 0) + 1.0 / (RRF_K + rank + 1)
        if key not in result_map:
            result_map[key] = r
    
    # Sort by RRF score and take top limit
    total_candidates = len(fts_results) + len(sem_results)
    sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
    
    results = []
    for key in sorted_keys[:limit]:
        results.append(result_map[key])
    
    return {
        "success": True,
        "query": query,
        "results": results,
        "stats": {
            "elapsed_sec": round(time.monotonic() - start, 3),
            "candidates": total_candidates,
            "returned": len(results)
        }
    }


# --------------------------------------------------------
# Conversation Browse (Pagination)
# --------------------------------------------------------

async def _conv_browse(
    session_id: str | None = None,
    start_msg: int = 0,
    count: int = 20,
    substantive_only: bool = True
) -> dict:
    """
    Browse conversation messages with pagination.
    
    Args:
        session_id: Session to browse (required, can be prefix)
        start_msg: Starting message index (0-based)
        count: Number of messages to return (default 20, max 100)
        substantive_only: If True (default), skip empty/null/tool-only rows.
                          Set False to see all raw messages including tool calls.
    
    Returns:
        Messages with timeline position.
    """
    if not session_id:
        return {"success": False, "error": "session_id is required"}
    
    if not CONV_DB_PATH.exists():
        return {"success": False, "error": "conversations.db not found"}
    
    count = min(max(1, count), 100)  # Clamp 1-100
    start_msg = max(0, start_msg)
    
    try:
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        
        # Find session (prefix match)
        session_cursor = await conn.execute(
            "SELECT session_id, message_count, project_dir, model, first_timestamp "
            "FROM sessions WHERE session_id LIKE ? LIMIT 1",
            [f"{session_id}%"]
        )
        session_row = await session_cursor.fetchone()
        
        if not session_row:
            return {"success": False, "error": f"Session not found: {session_id}"}
        
        full_session_id, total_msgs, project, model, first_ts = session_row
        
        # Build query with optional substantive filter
        if substantive_only:
            sql = """
                SELECT msg_index, role, content, timestamp, is_tool_use, tool_name
                FROM messages
                WHERE session_id = ? AND msg_index >= ?
                    AND role IS NOT NULL
                    AND content IS NOT NULL AND content != ''
                    AND (is_tool_use = 0 OR is_tool_use IS NULL)
                ORDER BY msg_index
                LIMIT ?
            """
            params = [full_session_id, start_msg, count]
        else:
            sql = """
                SELECT msg_index, role, content, timestamp, is_tool_use, tool_name
                FROM messages
                WHERE session_id = ? AND msg_index >= ? AND msg_index < ?
                ORDER BY msg_index
            """
            params = [full_session_id, start_msg, start_msg + count]
        
        cursor = await conn.execute(sql, params)
        rows = await cursor.fetchall()
        
        messages = []
        last_msg_index = start_msg
        for row in rows:
            content = row[2]
            last_msg_index = row[0]
            messages.append({
                "msg_index": row[0],
                "role": row[1],
                "content": content[:2000] + "..." if len(content) > 2000 else content,
                "timestamp": row[3][:19] if row[3] else None,
                "is_tool": bool(row[4]),
                "tool_name": row[5]
            })
        
        # For substantive mode, check if there are more substantive messages after the last one returned
        if substantive_only and messages:
            more_cursor = await conn.execute(
                """
                SELECT 1 FROM messages
                WHERE session_id = ? AND msg_index > ?
                    AND role IS NOT NULL
                    AND content IS NOT NULL AND content != ''
                    AND (is_tool_use = 0 OR is_tool_use IS NULL)
                LIMIT 1
                """,
                [full_session_id, last_msg_index]
            )
            has_more = await more_cursor.fetchone() is not None
        else:
            end_idx = start_msg + len(messages) - 1 if messages else start_msg
            has_more = end_idx < total_msgs - 1
        
        first_idx = messages[0]["msg_index"] if messages else start_msg
        last_idx = messages[-1]["msg_index"] if messages else start_msg
        filter_note = " (substantive only)" if substantive_only else ""
        
        return {
            "success": True,
            "session_id": full_session_id[:12] + "...",
            "project": project.split("\\")[-1] if project else None,
            "model": model,
            "date": first_ts[:10] if first_ts else None,
            "messages": messages,
            "timeline": f"msgs {first_idx}-{last_idx} of {total_msgs}{filter_note}",
            "has_more": has_more,
            "_next_start": last_idx + 1 if has_more else None
        }
        
    except Exception as e:
        return {"success": False, "error": f"Browse failed: {e}"}


# --------------------------------------------------------
# Conversation Session Listing
# --------------------------------------------------------

async def _conv_list_sessions(
    date_from: str | None = None,
    date_to: str | None = None,
    project: str | None = None,
    limit: int = 20
) -> dict:
    """
    List conversation sessions with optional filters.
    
    Args:
        date_from: Filter sessions starting from this date (ISO format, e.g. '2026-03-01')
        date_to: Filter sessions up to this date (ISO format)
        project: Filter by project directory name (substring match)
        limit: Max results (default 20, max 100)
    
    Returns:
        List of sessions with metadata, sorted by date descending (most recent first).
    """
    if not CONV_DB_PATH.exists():
        return {"success": False, "error": "conversations.db not found"}
    
    limit = min(max(1, limit), 100)
    
    try:
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        
        sql = """
            SELECT session_id, first_timestamp, last_timestamp,
                   message_count, chunk_count, model, project_dir
            FROM sessions
            WHERE 1=1
        """
        params = []
        
        if date_from:
            sql += " AND first_timestamp >= ?"
            params.append(date_from)
        
        if date_to:
            sql += " AND first_timestamp <= ?"
            params.append(date_to + "T23:59:59" if len(date_to) == 10 else date_to)
        
        if project:
            sql += " AND project_dir LIKE ?"
            params.append(f"%{project}%")
        
        sql += " ORDER BY first_timestamp DESC LIMIT ?"
        params.append(limit)
        
        cursor = await conn.execute(sql, params)
        rows = await cursor.fetchall()
        
        # Get total count
        count_sql = "SELECT COUNT(*) FROM sessions WHERE 1=1"
        count_params = []
        if date_from:
            count_sql += " AND first_timestamp >= ?"
            count_params.append(date_from)
        if date_to:
            count_sql += " AND first_timestamp <= ?"
            count_params.append(date_to + "T23:59:59" if len(date_to) == 10 else date_to)
        if project:
            count_sql += " AND project_dir LIKE ?"
            count_params.append(f"%{project}%")
        
        count_cursor = await conn.execute(count_sql, count_params)
        total = (await count_cursor.fetchone())[0]
        
        sessions = []
        for row in rows:
            sid, first_ts, last_ts, msg_count, chunk_count, model, proj_dir = row
            
            # Compute duration
            duration = None
            if first_ts and last_ts:
                try:
                    t1 = datetime.fromisoformat(first_ts.replace("Z", "+00:00"))
                    t2 = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
                    delta = t2 - t1
                    total_mins = int(delta.total_seconds() / 60)
                    if total_mins >= 60:
                        hours = total_mins // 60
                        mins = total_mins % 60
                        duration = f"{hours}h {mins}m"
                    else:
                        duration = f"{total_mins}m"
                except (ValueError, TypeError):
                    pass
            
            sessions.append({
                "session_id": sid[:12] + "...",
                "date": first_ts[:10] if first_ts else None,
                "started": first_ts[:19] if first_ts else None,
                "ended": last_ts[:19] if last_ts else None,
                "duration": duration,
                "messages": msg_count,
                "chunks": chunk_count,
                "model": model,
                "project": proj_dir.split("\\")[-1] if proj_dir else None
            })
        
        return {
            "success": True,
            "sessions": sessions,
            "showing": len(sessions),
            "total": total
        }
        
    except Exception as e:
        return {"success": False, "error": f"List sessions failed: {e}"}


# --------------------------------------------------------
# Conversation Session Summary
# --------------------------------------------------------

async def _conv_session_summary(
    session_id: str | None = None
) -> dict:
    """
    Quick summary of a session: metadata + first user messages + last messages.
    
    Args:
        session_id: Session to summarize (required, prefix match)
    
    Returns:
        Session metadata, first 3 substantive user messages (what was requested),
        and last 3 substantive messages (where it ended up).
    """
    if not session_id:
        return {"success": False, "error": "session_id is required"}
    
    if not CONV_DB_PATH.exists():
        return {"success": False, "error": "conversations.db not found"}
    
    try:
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        
        # Find session (prefix match)
        session_cursor = await conn.execute(
            "SELECT session_id, message_count, chunk_count, project_dir, model, "
            "first_timestamp, last_timestamp "
            "FROM sessions WHERE session_id LIKE ? LIMIT 1",
            [f"{session_id}%"]
        )
        session_row = await session_cursor.fetchone()
        
        if not session_row:
            return {"success": False, "error": f"Session not found: {session_id}"}
        
        full_sid, msg_count, chunk_count, proj_dir, model, first_ts, last_ts = session_row
        
        # Compute duration
        duration = None
        if first_ts and last_ts:
            try:
                t1 = datetime.fromisoformat(first_ts.replace("Z", "+00:00"))
                t2 = datetime.fromisoformat(last_ts.replace("Z", "+00:00"))
                delta = t2 - t1
                total_mins = int(delta.total_seconds() / 60)
                if total_mins >= 60:
                    hours = total_mins // 60
                    mins = total_mins % 60
                    duration = f"{hours}h {mins}m"
                else:
                    duration = f"{total_mins}m"
            except (ValueError, TypeError):
                pass
        
        # First 3 substantive user messages ("what was requested")
        first_cursor = await conn.execute(
            """
            SELECT msg_index, role, content, timestamp
            FROM messages
            WHERE session_id = ? AND role = 'user'
                AND content IS NOT NULL AND content != '' AND length(content) > 5
            ORDER BY msg_index ASC
            LIMIT 3
            """,
            [full_sid]
        )
        first_rows = await first_cursor.fetchall()
        
        # Last 3 substantive messages from any role ("where it ended up")
        last_cursor = await conn.execute(
            """
            SELECT msg_index, role, content, timestamp
            FROM messages
            WHERE session_id = ? AND role IS NOT NULL
                AND content IS NOT NULL AND content != '' AND length(content) > 5
            ORDER BY msg_index DESC
            LIMIT 3
            """,
            [full_sid]
        )
        last_rows = await last_cursor.fetchall()
        last_rows = list(reversed(last_rows))  # Restore chronological order
        
        def format_msg(row):
            content = row[2]
            return {
                "msg_index": row[0],
                "role": row[1],
                "content": content[:500] + "..." if len(content) > 500 else content,
                "timestamp": row[3][:19] if row[3] else None
            }
        
        return {
            "success": True,
            "session_id": full_sid[:12] + "...",
            "date": first_ts[:10] if first_ts else None,
            "started": first_ts[:19] if first_ts else None,
            "ended": last_ts[:19] if last_ts else None,
            "duration": duration,
            "messages": msg_count,
            "chunks": chunk_count,
            "model": model,
            "project": proj_dir.split("\\")[-1] if proj_dir else None,
            "first_user_messages": [format_msg(r) for r in first_rows],
            "last_messages": [format_msg(r) for r in last_rows]
        }
        
    except Exception as e:
        return {"success": False, "error": f"Session summary failed: {e}"}


# --------------------------------------------------------
# Conversation Context Expansion
# --------------------------------------------------------

async def _conv_context(
    chunk_id: int | None = None,
    before: int = 3,
    after: int = 3
) -> dict:
    """
    Get surrounding chunks for context expansion.
    
    Args:
        chunk_id: Chunk ID to expand around
        before: Number of chunks before (default 3)
        after: Number of chunks after (default 3)
    
    Returns:
        Merged content from surrounding chunks with timeline position.
    """
    if chunk_id is None:
        return {"success": False, "error": "chunk_id is required"}
    
    if not CONV_DB_PATH.exists():
        return {"success": False, "error": "conversations.db not found"}
    
    before = min(max(0, before), 10)  # Clamp 0-10
    after = min(max(0, after), 10)
    
    try:
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        
        # Get the target chunk info
        cursor = await conn.execute(
            "SELECT session_id, chunk_idx FROM conversation_chunks WHERE id = ?",
            [chunk_id]
        )
        chunk_row = await cursor.fetchone()
        
        if not chunk_row:
            return {"success": False, "error": f"Chunk not found: {chunk_id}"}
        
        session_id, target_idx = chunk_row
        
        # Get session info
        session_cursor = await conn.execute(
            "SELECT message_count, chunk_count, project_dir, model "
            "FROM sessions WHERE session_id = ?",
            [session_id]
        )
        session_row = await session_cursor.fetchone()
        if not session_row:
            return {"success": False, "error": "Session not found"}
        
        total_msgs, total_chunks, project, model = session_row
        
        # Get surrounding chunks
        start_idx = max(0, target_idx - before)
        end_idx = target_idx + after
        
        cursor = await conn.execute(
            """
            SELECT id, chunk_idx, content, context_header, start_msg_idx, end_msg_idx
            FROM conversation_chunks
            WHERE session_id = ? AND chunk_idx >= ? AND chunk_idx <= ?
            ORDER BY chunk_idx
            """,
            [session_id, start_idx, end_idx]
        )
        rows = await cursor.fetchall()
        
        chunks = []
        merged_content = []
        first_msg_idx = None
        last_msg_idx = None
        
        for row in rows:
            cid, cidx, content, header, start_msg, end_msg = row
            is_target = (cid == chunk_id)
            
            chunks.append({
                "chunk_id": cid,
                "chunk_idx": cidx,
                "is_target": is_target,
                "msg_range": f"{start_msg}-{end_msg}",
                "preview": content[:200] + "..." if len(content) > 200 else content
            })
            
            # Build merged content with markers
            if is_target:
                merged_content.append(f"=== TARGET CHUNK {cidx} (msgs {start_msg}-{end_msg}) ===")
            else:
                merged_content.append(f"--- chunk {cidx} (msgs {start_msg}-{end_msg}) ---")
            merged_content.append(content)
            
            if first_msg_idx is None:
                first_msg_idx = start_msg
            last_msg_idx = end_msg
        
        return {
            "success": True,
            "session_id": session_id[:12] + "...",
            "project": project.split("\\")[-1] if project else None,
            "model": model,
            "target_chunk_id": chunk_id,
            "chunks": chunks,
            "merged_content": "\n\n".join(merged_content),
            "timeline": f"msgs {first_msg_idx}-{last_msg_idx} of {total_msgs}",
            "chunk_range": f"{start_idx}-{target_idx + after} of {total_chunks}"
        }
        
    except Exception as e:
        return {"success": False, "error": f"Context expansion failed: {e}"}


# --------------------------------------------------------
# Public API aliases for external imports
# --------------------------------------------------------

# These allow other modules to import without underscore prefix
docs_search = _docs_search
docs_semantic_search = _docs_semantic_search


# --------------------------------------------------------
# Pending Ingest Helpers (for structuring agent)
# --------------------------------------------------------

async def get_pending_docs(
    limit: int = 50,
    doc_type: str = None,
    source: str = None
) -> dict:
    """
    Get documents pending structuring (not yet processed by structuring agent).
    
    Args:
        limit: Max docs to return
        doc_type: Filter by type (markdown, json, etc.)
        source: Filter by source (arxiv, github, etc.)
    
    Returns:
        {"success": True, "docs": [{id, path, title, doc_type, source, chunk_count}, ...]}
    """
    db_path = BASE_DIR / "docs.db"
    if not db_path.exists():
        return {"success": False, "error": "docs.db not found"}
    
    query = """
        SELECT id, path, title, doc_type, source, chunk_count, created_at
        FROM documents 
        WHERE pending_ingest = 1
    """
    params = []
    
    if doc_type:
        query += " AND doc_type = ?"
        params.append(doc_type)
    if source:
        query += " AND source = ?"
        params.append(source)
    
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    
    try:
        conn = await _SQLITE_POOL.get(str(db_path))
        cursor = await conn.execute(query, params)
        rows = await cursor.fetchall()
        
        docs = [
            {
                "id": row[0],
                "path": row[1],
                "title": row[2],
                "doc_type": row[3],
                "source": row[4],
                "chunk_count": row[5],
                "created_at": row[6]
            }
            for row in rows
        ]
        
        return {"success": True, "docs": docs, "count": len(docs)}
        
    except Exception as e:
        return {"success": False, "error": str(e)}


async def mark_doc_structured(doc_id: int) -> dict:
    """
    Mark a document as structured (processed by structuring agent).
    
    Args:
        doc_id: Document ID to mark
    
    Returns:
        {"success": True} or {"success": False, "error": ...}
    """
    db_path = BASE_DIR / "docs.db"
    if not db_path.exists():
        return {"success": False, "error": "docs.db not found"}
    
    try:
        conn = await _SQLITE_POOL.get(str(db_path))
        cursor = await conn.execute(
            "UPDATE documents SET pending_ingest = 0, structured_at = ? WHERE id = ?",
            (time.time(), doc_id)
        )
        await conn.commit()
        
        if cursor.rowcount == 0:
            return {"success": False, "error": f"Document {doc_id} not found"}
        
        return {"success": True, "doc_id": doc_id}
        
    except Exception as e:
        return {"success": False, "error": str(e)}


async def mark_docs_structured(doc_ids: list) -> dict:
    """
    Mark multiple documents as structured (batch operation).
    
    Args:
        doc_ids: List of document IDs to mark
    
    Returns:
        {"success": True, "marked": N} or {"success": False, "error": ...}
    """
    db_path = BASE_DIR / "docs.db"
    if not db_path.exists():
        return {"success": False, "error": "docs.db not found"}
    
    if not doc_ids:
        return {"success": True, "marked": 0}
    
    try:
        conn = await _SQLITE_POOL.get(str(db_path))
        placeholders = ",".join("?" * len(doc_ids))
        cursor = await conn.execute(
            f"UPDATE documents SET pending_ingest = 0, structured_at = ? WHERE id IN ({placeholders})",
            [time.time()] + list(doc_ids)
        )
        await conn.commit()
        
        return {"success": True, "marked": cursor.rowcount}
        
    except Exception as e:
        return {"success": False, "error": str(e)}


async def get_pending_stats() -> dict:
    """
    Get statistics on pending vs processed documents.
    
    Returns:
        {"success": True, "pending": N, "processed": N, "total": N}
    """
    db_path = BASE_DIR / "docs.db"
    if not db_path.exists():
        return {"success": False, "error": "docs.db not found"}
    
    try:
        conn = await _SQLITE_POOL.get(str(db_path))
        
        cursor = await conn.execute(
            "SELECT pending_ingest, COUNT(*) FROM documents GROUP BY pending_ingest"
        )
        rows = await cursor.fetchall()
        
        stats = {"pending": 0, "processed": 0}
        for row in rows:
            if row[0] == 1:
                stats["pending"] = row[1]
            else:
                stats["processed"] = row[1]
        
        stats["total"] = stats["pending"] + stats["processed"]
        stats["success"] = True
        
        return stats
        
    except Exception as e:
        return {"success": False, "error": str(e)}
