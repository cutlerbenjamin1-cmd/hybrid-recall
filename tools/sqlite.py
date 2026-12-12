import aiosqlite
import asyncio
import yaml
from pathlib import PurePath, Path
from pydantic import BaseModel, Field
import logging
import json
import time
import os
import re
import math
import sqlite3
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta, timezone
import hashlib
import heapq
from itertools import zip_longest
import numpy as np
import httpx
from concurrent.futures import ThreadPoolExecutor
import sys

# Import canonical embeddings (fallback only; primary path is _embed_sync below)
from tools.memory.qwen_client import embed_text_np, EMBED_DIM, QUERY_INSTRUCTION
from tools.config import EMBED_SERVER_URL, RERANKER_URL

# --------------------------------------------------------
# Embedding Server Configuration
# --------------------------------------------------------

EMBED_SERVER_TIMEOUT = 10.0  # seconds
RERANKER_TIMEOUT = 30.0  # seconds
RERANK_FALLBACK_CHARS = 1000  # per-document cut for the retry when the reranker rejects whole chunks
HYBRID_BM25_WEIGHT = 1.0  # keyword and vector lists count the same in fusion: doubling the keyword list buried vector-only hits
DOCS_HYBRID_CHAR_BUDGET = 8000  # whole-chunk text returned by one docs hybrid search
DOCS_HYBRID_PREVIEW_CHARS = 300  # per result once the budget is used up
# EMBED_SERVER_URL + RERANKER_URL come from tools.config (single source; localhost defaults, env-overridable)


def _embed_sync(text: str) -> list:
    """Query vector from the embedding server; the stored vectors were embedded without the instruction."""
    with httpx.Client(timeout=EMBED_SERVER_TIMEOUT) as client:
        response = client.post(EMBED_SERVER_URL, json={"input": QUERY_INSTRUCTION + text})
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

# Words left out of OR keyword queries: they match nearly every chunk, cost seconds to score and add nothing.
_FTS_STOPWORDS = frozenset("""
a about after all also am an and any are as at be because been before being between both but by can could did do does
doing during each few for from had has have having how i if in into is it its just me more most my no nor not of on
only or other our out over own s same should so some such t than that the their them then there these they this those
through to too under until up very was we were what when where which while who whom whose why will with would you your
""".split())
_FTS_TRIM = ".,;:!?()[]{}<>"


def _escape_fts5(query: str, use_or: bool = True) -> str:
    """
    Build a safe FTS5 MATCH string from free text.

    Every token is quoted, so punctuation (? , ; ! and the FTS5 operators
    AND OR NOT NEAR) is never read as query syntax. With use_or, stop words
    are dropped unless nothing else is left.

    Args:
        query: Search query string
        use_or: Join tokens with OR (default True for recall) vs AND (space)
    """
    if not query or not query.strip():
        return query

    # A double quote cannot be escaped inside an FTS5 string; an apostrophe splits a word as the tokenizer does.
    cleaned = query.replace('"', ' ').replace("'", ' ')
    tokens = [t for t in cleaned.split() if any(c.isalnum() for c in t)]
    if not tokens:
        return '"' + ' '.join(cleaned.split()) + '"'
    if use_or:
        tokens = [t for t in tokens if t.strip(_FTS_TRIM).lower() not in _FTS_STOPWORDS] or tokens
    joiner = ' OR ' if use_or else ' '
    return joiner.join(f'"{t}"' for t in tokens)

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
# Documentation Search (keyword index + vector store + reranker)
# --------------------------------------------------------

DOCS_DB_PATH = Path(os.environ.get("DOCS_DB_PATH", str(BASE_DIR / "docs.db")))  # documents, 512-token chunks, FTS5 over body / heading path / source label
DOCS_VECTOR_DIR = Path(os.environ.get("DOCS_VECTOR_DIR", str(BASE_DIR / "docs_vectors")))  # vectors.f16 + signs.u64 + meta.json; a row is a chunks.vector_row
DOCS_BM25_WEIGHTS = "1.0, 3.0, 3.0"  # body, heading path, source label
DOCS_MAX_TERM_SHARE = 0.10  # query terms found in more chunks than this share are dropped from the keyword query
DOCS_HARD_TERM_SHARE = 0.30  # ... and above this share a term is never searched, even as a last resort
DOCS_MIN_TERM_CAP = 1000  # a term found in no more chunks than this is always kept: shares mean nothing in a small corpus
DOCS_MAX_QUERY_TERMS = 32  # distinct terms kept from a long query (the rarest ones)
DOCS_SCAN_QUERY_TERMS = 64  # distinct terms of a pasted paragraph that are looked at at all
DOCS_SHORTLIST = 1000  # sign-bit candidates rescored against the float16 vectors
DOCS_SEMANTIC_THRESHOLD = 0.0  # hybrid search leaves the cut to the reranker
DOCS_RERANK_POOL = 30  # chunks sent to the reranker by one hybrid search
DOCS_POOL_KEYWORD_SHARE = 2 / 3  # of that pool: 20 from the keyword list, 10 from the vector list
DOCS_FILTER_CACHE_SIZE = 8
DOCS_COUNT_MAX = 10_000  # the matches of a keyword search are counted up to here
DOCS_HIDDEN_FILE = "hidden_rows.npy"  # in DOCS_VECTOR_DIR: vector rows kept out of search results; a .json beside it says what they are
# Two hybrid candidates from different documents are one result when their vectors are this close and the shorter
# text shares this much of its wording (runs of four words) with the other ...
DOCS_COPY_COSINE, DOCS_COPY_OVERLAP = 0.97, 0.8
# ... or, for a second copy of a file, whose chunk boundaries drift, this much. A second copy has the same title
# and either the same top heading or a title that is a name of its own (long, with spaces), unlike 'index' or 'begin'.
DOCS_TWIN_COSINE, DOCS_TWIN_OVERLAP = 0.80, 0.5
DOCS_TWIN_TITLE_CHARS = 20
DOCS_PREVIEW_CHARS = 1000  # of a chunk in a docs_search result
DOCS_PREVIEW_LEAD = 200    # shown before a required phrase when the preview has to start inside the chunk
# A quoted phrase opens after a space or bracket and closes before one, so an inch mark (3.5" disk) does not start one.
_DOCS_PHRASE_RE = re.compile(r'(?<![^\s(\[{])"([^"]+)"(?![^\s.,;:!?)\]}])')
_DOCS_OPEN_QUOTE_RE = re.compile(r'(?<![^\s(\[{])"(?=\S)')
# The reranker refuses a query + chunk pair above 2,048 tokens; shorten in steps instead of cutting everything at once.
DOCS_RERANK_CUTS = (6000, 3500, RERANK_FALLBACK_CHARS)
_DOCS_COLUMNS = ("c.id, c.content, c.context_header, c.token_count, c.vector_row, "
                 "d.path, d.title, d.doc_type, d.source, c.chunk_idx")

_docs_conn_task = None
_docs_store = None
_docs_store_checked = False
_docs_term_counts: dict = {}
_docs_term_counts_hard: dict = {}
_docs_chunk_total = (0.0, 0)
_docs_doc_counts = (0.0, {})
_docs_filter_rows: dict = {}
_docs_hidden = None  # (mask over vector rows, the hidden rows) once read; False when there is no usable hide-list


class DocsVectorStore:
    """float16 vectors on disk (memory-mapped) with their sign bits in RAM."""

    def __init__(self, directory: Path):
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        self.rows, self.dim = int(meta["rows"]), int(meta["dim"])
        words = self.dim // 64
        self.vectors = np.memmap(directory / "vectors.f16", dtype=np.float16, mode="r", shape=(self.rows, self.dim))
        self.signs = np.fromfile(directory / "signs.u64", dtype=np.uint64, count=self.rows * words).reshape(self.rows, words)
        if len(self.signs) != self.rows:
            raise ValueError(f"signs.u64 holds {len(self.signs)} rows, meta.json says {self.rows}")
        self.pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))

    @staticmethod
    def pack(vectors: np.ndarray) -> np.ndarray:
        return np.packbits(vectors > 0, axis=1).view(np.uint64)

    def _distances(self, qbits: np.ndarray, signs: np.ndarray) -> np.ndarray:
        out = np.empty(len(signs), dtype=np.uint16)
        step = 32768

        def work(lo: int) -> None:
            np.bitwise_count(signs[lo:lo + step] ^ qbits).sum(axis=1, dtype=np.uint16, out=out[lo:lo + step])

        list(self.pool.map(work, range(0, len(signs), step)))
        return out

    def search(self, query: np.ndarray, k: int, rows=None, shortlist: int = DOCS_SHORTLIST, skip=None) -> tuple:
        """Best k rows by cosine: Hamming distance on sign bits picks the shortlist, the float16 vectors rank it.
        `rows` limits the search to those rows; `skip` (used when `rows` is None) leaves those rows out."""
        qbits = self.pack(query[None, :])
        hidden = 0
        if rows is None:
            dist = self._distances(qbits, self.signs)
            if skip is not None and len(skip):
                skip = skip[skip < self.rows]
                dist[skip] = np.iinfo(np.uint16).max  # further away than any real row
                hidden = len(skip)
        else:
            rows = rows[rows < self.rows]
            if len(rows) > self.rows // 4:
                dist = self._distances(qbits, self.signs)[rows]
            else:
                dist = self._distances(qbits, self.signs[rows])
        n = min(max(shortlist, k), len(dist) - hidden)
        if n <= 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        short = np.argpartition(dist, n - 1)[:n] if n < len(dist) else np.arange(len(dist))
        cand = np.sort(short if rows is None else rows[short])
        sims = np.asarray(self.vectors[cand], dtype=np.float32) @ query
        order = np.argsort(-sims)[:k]
        return cand[order].astype(np.int64), sims[order]

    def exact(self, query: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.vectors[rows], dtype=np.float32) @ query


async def _docs_open() -> aiosqlite.Connection:
    conn = await aiosqlite.connect(f"file:{DOCS_DB_PATH.as_posix()}?mode=ro", uri=True)
    await conn.execute("PRAGMA cache_size=-524288")
    await conn.execute("PRAGMA busy_timeout=3000")
    return conn


async def _docs_db() -> aiosqlite.Connection:
    """One read-only connection for the search path, opened on first use."""
    global _docs_conn_task
    if _docs_conn_task is None:
        _docs_conn_task = asyncio.ensure_future(_docs_open())
    return await _docs_conn_task


async def _docs_close() -> None:
    """Release the search connection and the vector store (before the event loop ends, or to pick up new vectors)."""
    global _docs_conn_task, _docs_store, _docs_store_checked, _docs_hidden
    if _docs_conn_task is not None:
        await (await _docs_conn_task).close()
        _docs_conn_task = None
    if _docs_store is not None:
        _docs_store.pool.shutdown(wait=False)
    _docs_store, _docs_store_checked, _docs_hidden = None, False, None
    _docs_filter_rows.clear()


async def _docs_vector_store():
    global _docs_store, _docs_store_checked
    if not _docs_store_checked:
        _docs_store_checked = True
        if (DOCS_VECTOR_DIR / "meta.json").exists():
            _docs_store = await asyncio.to_thread(DocsVectorStore, DOCS_VECTOR_DIR)
    return _docs_store


def _docs_store_fingerprint(directory: Path) -> str:
    with open(directory / "vectors.f16", "rb") as f:
        return hashlib.sha1(f.read(1 << 20)).hexdigest()


def _docs_read_hidden():
    """(mask over vector rows, the hidden rows, what the builder recorded) from the hide-list beside the vector
    store; None when there is no list or it was built for another set of vectors."""
    path = DOCS_VECTOR_DIR / DOCS_HIDDEN_FILE
    if not path.exists():
        return None
    try:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        total = int(json.loads((DOCS_VECTOR_DIR / "meta.json").read_text(encoding="utf-8"))["rows"])
        rows = np.load(path).astype(np.int64)
        if (info.get("fingerprint") != _docs_store_fingerprint(DOCS_VECTOR_DIR) or int(info["store_rows"]) > total
                or int(info["rows"]) != len(rows)):
            logger.warning(f"{path.name} does not belong to these vectors: nothing is hidden until it is rebuilt")
            return None
        rows = rows[rows < total]
        mask = np.zeros(total, dtype=bool)
        mask[rows] = True
        return mask, rows, info
    except Exception as e:
        logger.warning(f"{path.name} could not be read ({e}): nothing is hidden")
        return None


async def _docs_hidden_rows():
    """(mask over vector rows, the hidden rows, what the builder recorded), or None when nothing is hidden."""
    global _docs_hidden
    if _docs_hidden is None:
        _docs_hidden = await asyncio.to_thread(_docs_read_hidden) or False
    return _docs_hidden or None


def _docs_is_hidden(hidden, vector_row) -> bool:
    return hidden is not None and vector_row is not None and vector_row < len(hidden[0]) and bool(hidden[0][vector_row])


async def _docs_all(conn, sql: str, params) -> list:
    cursor = await conn.execute(sql, params)
    return await cursor.fetchall()


def _docs_filters(doc_type, source, alias: str = "d") -> tuple:
    sql, params = "", []
    if doc_type:
        sql += f" AND {alias}.doc_type = ?"
        params.append(doc_type)
    if source:
        sql += f" AND {alias}.source = ?"
        params.append(source)
    return sql, params


async def _docs_filter_is_most(conn, doc_type, source) -> bool:
    """True when the documents that pass the filters hold more than half of all chunks."""
    counts = await _docs_document_counts(conn)
    kept = sum(chunks for (s, t), (_, chunks) in counts.items() if (not source or s == source) and (not doc_type or t == doc_type))
    return kept * 2 > sum(chunks for _, chunks in counts.values())


async def _docs_filter_clause(conn, doc_type, source) -> tuple:
    """(SQL condition on a chunks_fts rowid, params) for the filters: the chunk belongs to a passing document. SQLite
    builds the set behind it for every statement, so a filter that keeps most of the corpus is put the other way round:
    not a chunk of the other documents."""
    where, params = _docs_filters(doc_type, source)
    if await _docs_filter_is_most(conn, doc_type, source):
        return (" AND +rowid NOT IN (SELECT c.id FROM documents d CROSS JOIN chunks c ON c.doc_id = d.id "
                f"WHERE NOT COALESCE(1 = 1{where}, 0))"), params
    return f" AND +rowid IN (SELECT c.id FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE 1 = 1{where})", params


async def _docs_document_counts(conn) -> dict:
    """{(source, doc_type): (documents, chunks)}, read again every ten minutes."""
    global _docs_doc_counts
    if time.monotonic() - _docs_doc_counts[0] > 600 or not _docs_doc_counts[1]:
        rows = await _docs_all(conn, "SELECT source, doc_type, COUNT(*), SUM(chunk_count) FROM documents GROUP BY source, doc_type", ())
        _docs_doc_counts = (time.monotonic(), {(r[0] or "", r[1] or ""): (r[2], r[3] or 0) for r in rows})
    return _docs_doc_counts[1]


async def _docs_filter_problem(doc_type, source) -> tuple:
    """(error, note): an error for a source or doc_type that no document has, a note for a pair that none has."""
    if not (doc_type or source) or not DOCS_DB_PATH.exists():
        return "", ""
    counts = await _docs_document_counts(await _docs_db())
    sources, types = sorted({s for s, _ in counts if s}), sorted({t for _, t in counts if t})
    unknown = []
    if source and source not in sources:
        unknown.append(f"Unknown source '{source}'. Sources: {', '.join(sources)}.")
    if doc_type and doc_type not in types:
        unknown.append(f"Unknown doc_type '{doc_type}'. Doc types: {', '.join(types)}.")
    if unknown:
        return " ".join(unknown), ""
    if source and doc_type and (source, doc_type) not in counts:
        return "", f"No document in source '{source}' has doc_type '{doc_type}'."
    return "", ""


async def _docs_total_chunks(conn) -> int:
    global _docs_chunk_total
    if time.monotonic() - _docs_chunk_total[0] > 600 or not _docs_chunk_total[1]:
        _docs_chunk_total = (time.monotonic(), (await _docs_all(conn, "SELECT COUNT(*) FROM chunks", ()))[0][0])
    return _docs_chunk_total[1]


async def _docs_stats() -> dict:
    """Shape of the docs corpus: documents and chunks per source and doc type, the vector store, the hide-list."""
    if not DOCS_DB_PATH.exists():
        return {"success": False, "error": f"{DOCS_DB_PATH.name} not found"}
    try:
        counts = await _docs_document_counts(await _docs_db())
        sources, doc_types = {}, {}
        for (source, doc_type), (documents, chunks) in counts.items():
            for group, name, label in ((sources, source, "source"), (doc_types, doc_type, "doc_type")):
                entry = group.setdefault(name, {label: name, "documents": 0, "chunks": 0})
                entry["documents"] += documents
                entry["chunks"] += chunks
        response = {
            "success": True,
            "index": DOCS_DB_PATH.name,
            "documents": sum(s["documents"] for s in sources.values()),
            "chunks": sum(s["chunks"] for s in sources.values()),
            "sources": sorted(sources.values(), key=lambda s: -s["chunks"]),
            "doc_types": sorted(doc_types.values(), key=lambda t: -t["chunks"]),
        }
        meta = DOCS_VECTOR_DIR / "meta.json"
        if meta.exists():
            response["vectors"] = json.loads(meta.read_text(encoding="utf-8"))
        hidden = await _docs_hidden_rows()
        if hidden:
            response["hidden"] = {"rows": len(hidden[1]), "label": hidden[2].get("label"), "built": hidden[2].get("built"),
                                  "note": "left out of docs searches unless params include_hidden is true"}
        response["_hint"] = "Search one part of the corpus with params {source, doc_type}."
        return response
    except Exception as e:
        return {"success": False, "error": f"Stats failed: {e}"}


async def _docs_term_matches(conn, term: str, limit: int) -> int:
    # Counting stops just past the limit: a very common term costs no more than a borderline one.
    return (await _docs_all(conn, "SELECT COUNT(*) FROM (SELECT 1 FROM chunks_fts WHERE chunks_fts MATCH ? LIMIT ?)",
                            (term, limit + 1)))[0][0]


def _docs_split_phrases(query: str) -> tuple:
    """The "quoted phrases" of a query as FTS5 strings, and the query without them."""
    phrases = [f'"{" ".join(text.split())}"' for text in _DOCS_PHRASE_RE.findall(query) if any(c.isalnum() for c in text)]
    return list(dict.fromkeys(phrases)), _DOCS_PHRASE_RE.sub(" ", query) if phrases else query


def _docs_unpaired_quote(query: str) -> bool:
    """True when a double quote opens a phrase that is never closed."""
    return bool(_DOCS_OPEN_QUOTE_RE.search(_DOCS_PHRASE_RE.sub(" ", query)))


async def _docs_match_expression(query: str, rare_phrases: bool = False) -> str:
    """Keyword query: every quoted phrase required, the other words joined by OR minus those found in more than
    DOCS_MAX_TERM_SHARE of all chunks; '' = skip the keyword stage. With rare_phrases, also '' when a quoted phrase is
    in more chunks than that: too common to be worth preferring."""
    return _docs_match_join(*await _docs_match_parts(query, rare_phrases))


def _docs_match_join(phrases: list, words: list) -> str:
    if not phrases:
        return " OR ".join(words)
    # The phrases decide what matches; repeated next to the other words, they let those words count in the ranking only.
    required = " AND ".join(phrases)
    return f"{required} AND ({' OR '.join(phrases + words)})" if words else required


async def _docs_match_parts(query: str, rare_phrases: bool = False) -> tuple:
    """(the quoted phrases as FTS5 strings, the other words kept) of _docs_match_expression; both empty = skip."""
    phrases, rest = _docs_split_phrases(query)
    terms = list(dict.fromkeys(_escape_fts5(rest).split(" OR ")))[:DOCS_SCAN_QUERY_TERMS]
    if phrases:
        terms = [t for t in terms if any(c.isalnum() for c in t)]
    conn = await _docs_db()
    total = await _docs_total_chunks(conn)
    cap = max(int(DOCS_MAX_TERM_SHARE * total), DOCS_MIN_TERM_CAP)
    hard = max(int(DOCS_HARD_TERM_SHARE * total), DOCS_MIN_TERM_CAP)
    if len(_docs_term_counts) > 100_000:
        _docs_term_counts.clear()
        _docs_term_counts_hard.clear()
    for term in terms + (phrases if rare_phrases else []):
        if term not in _docs_term_counts:
            _docs_term_counts[term] = await _docs_term_matches(conn, term, cap)
    if rare_phrases and any(_docs_term_counts[p] > cap for p in phrases):
        return [], []
    keep = [t for t in terms if _docs_term_counts[t] <= cap]
    if len(keep) < min(2, len(terms)) and not phrases:
        # Too few rare terms: keep the two rarest, but never one above the hard share.
        for term in terms:
            if _docs_term_counts[term] > cap and term not in _docs_term_counts_hard:
                _docs_term_counts_hard[term] = await _docs_term_matches(conn, term, hard)
        usable = [t for t in terms if _docs_term_counts_hard.get(t, _docs_term_counts[t]) <= hard]
        keep = sorted(usable, key=lambda t: _docs_term_counts_hard.get(t, _docs_term_counts[t]))[:2]
    if len(keep) > DOCS_MAX_QUERY_TERMS:
        keep = sorted(keep, key=_docs_term_counts.get)[:DOCS_MAX_QUERY_TERMS]
    return phrases, keep


async def _docs_keyword_rows(conn, match: str, doc_type, source, want: int, ranked: bool = True) -> list:
    """The first `want` chunks that match, best first; unranked: in index order, without a score."""
    clause, params = await _docs_filter_clause(conn, doc_type, source) if doc_type or source else ("", [])
    if not ranked:
        inner = f"SELECT rowid, NULL AS score FROM chunks_fts WHERE chunks_fts MATCH ?{clause} ORDER BY rowid LIMIT ?"
    elif not clause:
        # Ranking inside the FTS index first: joining every matching row before the sort costs 2-3x the time.
        inner = (f"SELECT rowid, rank AS score FROM chunks_fts WHERE chunks_fts MATCH ? "
                 f"AND rank MATCH 'bm25({DOCS_BM25_WEIGHTS})' ORDER BY rank LIMIT ?")
    else:
        # The filter becomes a set of chunk ids checked against each match (the + keeps it from driving the
        # query); only the matches that pass are scored. 2-37x faster than joining every match to its document.
        inner = (f"SELECT rowid, bm25(chunks_fts, {DOCS_BM25_WEIGHTS}) AS score FROM chunks_fts WHERE chunks_fts MATCH ?"
                 f"{clause} ORDER BY score LIMIT ?")
    return await _docs_all(conn, f"SELECT {_DOCS_COLUMNS}, f.score FROM ({inner}) f JOIN chunks c ON c.id = f.rowid "
                                 f"JOIN documents d ON d.id = c.doc_id ORDER BY {'f.score' if ranked else 'c.id'}", [match, *params, want])


def _docs_item(row, full_content: bool) -> dict:
    content = row[1]
    item = {
        "content": content if full_content or len(content) <= DOCS_PREVIEW_CHARS else content[:DOCS_PREVIEW_CHARS] + "...",
        "context": row[2],
        "tokens": row[3],
        "path": row[5],
        "title": row[6],
        "chunk_id": row[0],
        "chunk_idx": row[9],
        "doc_type": row[7],
        "source": row[8],
    }
    if full_content:
        item["_chunk_id"] = row[0]
        item["_vector_row"] = row[4]
    return item


async def _docs_show_phrases(conn, results: list, texts: dict, phrases: list) -> None:
    """Moves the preview of a cut chunk to where its text first holds a required phrase, when a phrase lies beyond
    the part shown. texts = the whole text of each cut chunk by chunk id."""
    marks, spans = ",".join("?" * len(texts)), {}
    for phrase in phrases:
        for chunk, at in await _docs_all(conn, "SELECT rowid, instr(highlight(chunks_fts, 0, char(1), ''), char(1)) "
                                               f"FROM chunks_fts WHERE chunks_fts MATCH ? AND rowid IN ({marks})", [phrase, *texts]):
            if at:  # 0 = the phrase is in the heading, not in the text
                first, last = spans.get(chunk, (at - 1, 0))
                spans[chunk] = (min(first, at - 1), max(last, at - 1 + len(phrase)))
    for item in results:
        text, (first, last) = texts.get(item["chunk_id"]), spans.get(item["chunk_id"], (0, 0))
        if last <= DOCS_PREVIEW_CHARS:
            continue
        begin = min(first - DOCS_PREVIEW_LEAD, len(text) - DOCS_PREVIEW_CHARS)
        if begin <= 0:
            continue
        space = text.find(" ", begin, begin + 40)
        begin = space + 1 if space != -1 else begin
        end = begin + DOCS_PREVIEW_CHARS
        item["content"] = "..." + text[begin:end] + ("..." if end < len(text) else "")


async def _docs_count_matches(conn, match: str, doc_type, source):
    """Chunks matching a keyword query, counted up to DOCS_COUNT_MAX ('10000+' beyond that)."""
    clause, params = await _docs_filter_clause(conn, doc_type, source) if doc_type or source else ("", [])
    found = (await _docs_all(conn, f"SELECT COUNT(*) FROM (SELECT 1 FROM chunks_fts WHERE chunks_fts MATCH ?{clause} LIMIT ?)",
                             [match, *params, DOCS_COUNT_MAX + 1]))[0][0]
    return found if found <= DOCS_COUNT_MAX else f"{DOCS_COUNT_MAX}+"


async def _docs_search(query: str, doc_type: str | None = None, source: str | None = None, limit: int = 10,
                       escape: bool = True, full_content: bool = False, count_matches: bool = False,
                       require_phrases: bool = False, include_hidden: bool = False) -> dict:
    """Keyword search over the docs corpus; chunks with identical text are returned once. Chunks that hold every
    "quoted phrase" come first, then the word matches; with require_phrases only those chunks are returned.
    count_matches adds total_matches: the chunks that match, before identical texts are merged. Chunks on the
    hide-list are left out unless include_hidden is set; `hidden` says how many of them would have been in the
    results. A preview is cut from the start of the chunk, or from just before a required phrase that lies further in
    (it then opens with "...")."""
    if not DOCS_DB_PATH.exists():
        return {"success": False, "error": f"{DOCS_DB_PATH.name} not found. Run scripts/ingest_docs.py to create it."}
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    limit = min(max(1, limit), 50)
    try:
        conn = await _docs_db()
        error, filter_note = await _docs_filter_problem(doc_type, source)
        if error:
            return {"success": False, "error": error}
        hidden = None if include_hidden else await _docs_hidden_rows()
        required, words = await _docs_match_parts(query, rare_phrases=not require_phrases) if escape else ([], [])
        match = _docs_match_join(required, words) if escape else query
        phrases = _docs_split_phrases(query)[0] if escape else []
        results, seen, want, total, first, left_out, texts = [], set(), limit + limit // 2 + 10, 0, None, 0, {}
        lead, common = [], []
        if hidden is not None:
            want *= 2  # room for the rows that get left out: a second, deeper query costs as much as the first
        if phrases and not require_phrases:
            # Preferred, not required: the chunks that hold the phrases lead, the matches of the words alone follow.
            first = await _docs_keyword_rows(conn, match, doc_type, source, want) if match else None
            match = await _docs_match_expression(query.replace('"', " "))
        elif required and require_phrases:
            cap = max(int(DOCS_MAX_TERM_SHARE * await _docs_total_chunks(conn)), DOCS_MIN_TERM_CAP)
            for phrase in required:
                parts = _escape_fts5(phrase[1:-1], use_or=False).split()
                for part in parts:
                    if part not in _docs_term_counts:
                        _docs_term_counts[part] = await _docs_term_matches(conn, part, cap)
                if all(_docs_term_counts[part] > cap for part in parts):  # a phrase is in no more chunks than its rarest word
                    if phrase not in _docs_term_counts:
                        _docs_term_counts[phrase] = await _docs_term_matches(conn, phrase, cap)
                    if _docs_term_counts[phrase] > cap:
                        common.append(phrase[1:-1])
            if common and len(common) == len(required):
                # Ranking every chunk that holds so common a phrase takes seconds (a rarer one would bound the work): the
                # chunks that also hold one of the other words are ranked, the rest follow in index order.
                match = " AND ".join(required)
                lead = await _docs_keyword_rows(conn, f"{match} AND ({' OR '.join(words)})", doc_type, source, want) if words else []
            else:
                common = []
        while match or first:
            rows = await _docs_keyword_rows(conn, match, doc_type, source, want, ranked=not common) if match else []
            total = len(rows) if len(rows) < want else None  # fewer than asked for: these are all the matches
            results, seen, left_out, texts = [], set(), 0, {}
            for row in (first or []) + lead + rows:
                key = row[4] if row[4] is not None else ("chunk", row[0])
                if key in seen:
                    continue
                seen.add(key)
                if _docs_is_hidden(hidden, row[4]):
                    left_out += len(results) < limit  # only those that would have been delivered
                    continue
                item = _docs_item(row, full_content)
                item["score"] = round(row[10], 3) if row[10] is not None else None
                results.append(item)
                if phrases and require_phrases and not full_content and len(row[1]) > DOCS_PREVIEW_CHARS:
                    texts[row[0]] = row[1]
            if len(results) >= limit or len(rows) < want or want >= 2000:
                break
            want *= 4
        results = results[:limit]
        texts = {r["chunk_id"]: texts[r["chunk_id"]] for r in results if r["chunk_id"] in texts}
        if texts:
            try:
                await _docs_show_phrases(conn, results, texts, phrases)
            except Exception as e:
                logger.warning(f"docs_search: previews not moved to the phrase ({e})")
        total_docs = (await _docs_all(conn, "SELECT COUNT(*) FROM documents", ()))[0][0]
        response = {"success": True, "query": query, "results": results, "count": len(results)}
        if count_matches:
            response["total_matches"] = total if total is not None else await _docs_count_matches(conn, match, doc_type, source)
        if left_out:
            response["hidden"] = left_out
        response.update({
            "total_docs": total_docs,
            "filters": {"doc_type": doc_type, "source": source} if doc_type or source else None,
            "_hint": "For full document, use sqlite(command='docs_full', sql='path/from/result'). Do NOT use fs(read).",
        })
        notes = [filter_note] if filter_note else []
        if first is not None:
            response["phrase_rows"] = len(first)
        elif phrases and require_phrases:
            response["required_phrases"] = [p[1:-1] for p in phrases]
            if not results and not left_out:
                notes.append(f"No chunk{' that passes the filters' if doc_type or source else ''} holds every quoted "
                             "phrase. Quotes make a phrase required: drop them to match the words separately.")
        if escape and _docs_unpaired_quote(query):
            notes.append("A double quote that does not close a phrase was ignored: its words are matched separately.")
        if common:
            quoted = ", ".join(f'"{phrase}"' for phrase in common)
            notes.append(f"{quoted} {'is' if len(common) == 1 else 'are'} in more than {DOCS_MAX_TERM_SHARE:.0%} of all chunks: "
                         + ("chunks that hold no other query word follow in index order, without a score." if words
                            else "results are in index order, without a score."))
        if left_out and not results:
            notes.append(f"Only {hidden[2].get('label') or 'hidden chunks'} match ({left_out} left out): pass include_hidden to see them.")
        if notes:
            response["note"] = " ".join(notes)
        return response
    except Exception as e:
        return {
            "success": False,
            "error": f"Search failed: {e}",
            "error_type": _classify_error(e),
            "hint": "Put a phrase in double quotes to require it; no other query syntax is interpreted.",
        }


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
            "error": "docs index not found"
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

async def _docs_find_document(conn, path: str):
    """(id, path, title), a list of candidate paths when several match, or None."""
    like = "%" in path
    rows = await _docs_all(conn, f"SELECT id, path, title FROM documents WHERE path {'LIKE' if like else '='} ? LIMIT 1", [path])
    if rows or like:
        return rows[0] if rows else None
    if not path.endswith((".md", ".txt", ".json", ".py", ".html")):
        rows = await _docs_all(conn, "SELECT id, path, title FROM documents WHERE path = ? LIMIT 1", [path + ".md"])
        if rows:
            return rows[0]
    rows = await _docs_all(conn, "SELECT id, path, title FROM documents WHERE path LIKE ? LIMIT 5", [path + "%"])
    if len(rows) == 1:
        return rows[0]
    return [r[1] for r in rows] if rows else None


async def _docs_search_in_doc(path: str, query: str, limit: int = 10, threshold: float = SEMANTIC_THRESHOLD) -> dict:
    """Keyword + vector search inside one document; matches carry chunk_idx for docs_full / docs_context."""
    start = time.monotonic()
    if not DOCS_DB_PATH.exists():
        return {"success": False, "error": f"{DOCS_DB_PATH.name} not found"}
    if not path or not path.strip():
        return {"success": False, "error": "path is required"}
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    limit = min(max(1, limit), 50)
    fetch = limit * 3
    try:
        conn = await _docs_db()
        doc = await _docs_find_document(conn, path)
        if isinstance(doc, list):
            return {"success": False, "error": f"Multiple documents match '{path}'", "suggestions": doc}
        if not doc:
            return {"success": False, "error": f"Document not found: {path}"}
        doc_id, doc_path, title = doc
        chunks = {r[0]: r for r in await _docs_all(
            conn, "SELECT id, chunk_idx, content, context_header, vector_row FROM chunks WHERE doc_id = ?", [doc_id])}
        if not chunks:
            return {"success": True, "path": doc_path, "title": title, "query": query, "matches": [], "match_count": 0,
                    "total_chunks": 0, "fts_matches": 0, "sem_matches": 0,
                    "elapsed_sec": round(time.monotonic() - start, 3), "_hint": "No matches found"}

        # A document's chunks hold one run of ids, which lets the keyword index skip every other document.
        found = await _docs_all(conn, f"""
            SELECT c.id FROM chunks_fts JOIN chunks c ON chunks_fts.rowid = c.id
            WHERE chunks_fts MATCH ? AND chunks_fts.rowid BETWEEN ? AND ? AND c.doc_id = ?
            ORDER BY bm25(chunks_fts, {DOCS_BM25_WEIGHTS}) LIMIT ?
        """, [_escape_fts5(query), min(chunks), max(chunks), doc_id, fetch])
        fts_rank = {r[0]: rank for rank, r in enumerate(found)}

        sem_rank, sims = {}, {}
        try:
            store = await _docs_vector_store()
            usable = [(cid, c[4]) for cid, c in chunks.items() if store is not None and c[4] is not None and c[4] < store.rows]
            if usable:
                query_vec = await embed_query_async(query)
                rows = np.array(sorted({row for _, row in usable}), dtype=np.int64)
                scored = dict(zip(rows.tolist(), (await asyncio.to_thread(store.exact, query_vec, rows)).tolist()))
                ranked = sorted(((scored[row], cid) for cid, row in usable if scored[row] >= threshold), reverse=True)
                for rank, (sim, cid) in enumerate(ranked[:fetch]):
                    sem_rank[cid], sims[cid] = rank, sim
        except Exception as e:
            logger.warning(f"docs_search_in_doc: vector side skipped ({e})")

        fused = {}
        for ranks in (fts_rank, sem_rank):
            for cid, rank in ranks.items():
                fused[cid] = fused.get(cid, 0) + 1.0 / (RRF_K + rank + 1)
        matches = []
        for cid in sorted(fused, key=fused.get, reverse=True)[:limit]:
            _, chunk_idx, content, header, _ = chunks[cid]
            match = {
                "chunk_id": cid,
                "chunk_idx": chunk_idx,
                "preview": content[:500] + "..." if len(content) > 500 else content,
                "context_header": header,
                "rrf_score": round(fused[cid], 4),
                "sources": [name for name, ranks in (("fts", fts_rank), ("sem", sem_rank)) if cid in ranks],
            }
            if cid in sims:
                match["similarity"] = round(sims[cid], 3)
            matches.append(match)
        return {
            "success": True,
            "path": doc_path,
            "title": title,
            "query": query,
            "matches": matches,
            "match_count": len(matches),
            "total_chunks": len(chunks),
            "fts_matches": len(fts_rank),
            "sem_matches": len(sem_rank),
            "elapsed_sec": round(time.monotonic() - start, 3),
            "_hint": ("Read around a match with docs_context (params chunk_id), or docs_full with offset=chunk_idx"
                      if matches else "No matches found"),
        }
    except Exception as e:
        return {"success": False, "error": f"Search failed: {e}"}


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
        return {"success": False, "error": "docs index not found"}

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
        
        target_id, doc_id, target_idx, target_content, target_header, doc_path, title, doc_type, source = target_row
        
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
            "chunk_id": target_id,
            "doc_path": doc_path,
            "title": title,
            "doc_type": doc_type,
            "source": source,
            "target_chunk_idx": target_idx,
            "total_chunks_in_doc": total_chunks,
            "chunks": chunks,
            "_hint": (f"Target chunk at position 0. Showing chunk_idx {chunks[0]['chunk_idx']} to {chunks[-1]['chunk_idx']}; "
                      f"the document has {total_chunks} chunks (chunk_idx 0 to {total_chunks - 1}).")
        }
        
    except Exception as e:
        return {"success": False, "error": f"Context retrieval failed: {str(e)}"}


# --------------------------------------------------------
# Semantic Search (Embeddings)
# --------------------------------------------------------


def _docs_keep_rows(key, value) -> None:
    if len(_docs_filter_rows) >= DOCS_FILTER_CACHE_SIZE:
        _docs_filter_rows.pop(next(iter(_docs_filter_rows)))
    _docs_filter_rows[key] = value


async def _docs_rows_passing(conn, doc_type, source, hidden=None) -> tuple:
    """(sorted vector rows of the chunks that pass the filters, None), or (None, sorted rows to leave out) when the
    filters keep most of the corpus: then only the rows that no passing chunk holds are read, not millions. The rows
    of the hide-list, when one is given, are left out either way."""
    found = _docs_filter_rows.get((doc_type, source))
    if found is None:
        where, params = _docs_filters(doc_type, source)
        if await _docs_filter_is_most(conn, doc_type, source):
            # CROSS JOIN keeps the documents as the outer loop: led by the vector_row index, SQLite reads every chunk.
            others = await _docs_all(conn, "SELECT DISTINCT c.vector_row FROM documents d CROSS JOIN chunks c ON c.doc_id = d.id "
                                           f"WHERE c.vector_row IS NOT NULL AND NOT COALESCE(1 = 1{where}, 0) AND NOT EXISTS ("
                                           "SELECT 1 FROM chunks c2 JOIN documents d2 ON d2.id = c2.doc_id WHERE c2.vector_row = "
                                           f"c.vector_row{_docs_filters(doc_type, source, 'd2')[0]})", params * 2)
            found = (False, np.sort(np.fromiter((r[0] for r in others), dtype=np.int64, count=len(others))))
        else:
            rows = await _docs_all(conn, "SELECT DISTINCT c.vector_row FROM chunks c JOIN documents d ON d.id = c.doc_id "
                                         f"WHERE c.vector_row IS NOT NULL{where}", params)
            found = (True, np.sort(np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))))
        _docs_keep_rows((doc_type, source), found)
    if hidden is not None:
        key = (doc_type, source, "shown")
        if key not in _docs_filter_rows:
            passing, rows = found
            if passing:
                inside = rows < len(hidden[0])
                rows = rows[~(inside & hidden[0][np.where(inside, rows, 0)])]
            else:
                rows = np.union1d(rows, hidden[1])
            _docs_keep_rows(key, (passing, rows))
        found = _docs_filter_rows[key]
    passing, rows = found
    return (rows, None) if passing else (None, rows)


async def _docs_chunks_of_rows(conn, rows: list, doc_type, source) -> dict:
    """vector row -> its first chunk that passes the filters."""
    where, params = _docs_filters(doc_type, source)
    marks = ",".join("?" * len(rows))
    found = await _docs_all(conn, f"SELECT {_DOCS_COLUMNS} FROM chunks c JOIN documents d ON d.id = c.doc_id "
                                  f"WHERE c.vector_row IN ({marks}){where} ORDER BY c.id", [*rows, *params])
    out = {}
    for row in found:
        out.setdefault(row[4], row)
    return out


async def _docs_semantic_search(query: str, limit: int = 10, threshold: float = SEMANTIC_THRESHOLD, doc_type: str | None = None,
                                source: str | None = None, rebuild: bool = False, full_content: bool = False,
                                include_hidden: bool = False) -> dict:
    """Vector search over the docs corpus: sign-bit shortlist in RAM, exact cosine on the float16 vectors. Chunks on
    the hide-list are left out unless include_hidden is set."""
    global _docs_store, _docs_store_checked, _docs_hidden
    if not DOCS_DB_PATH.exists():
        return {"success": False, "error": f"{DOCS_DB_PATH.name} not found. Run scripts/ingest_docs.py first."}
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    limit = min(max(1, limit), 50)
    threshold = max(0.0, min(1.0, threshold))
    start = time.monotonic()
    try:
        if rebuild:
            # Reopen the store, e.g. after an ingest appended rows.
            if _docs_store is not None:
                _docs_store.pool.shutdown(wait=False)
            _docs_store, _docs_store_checked, _docs_hidden = None, False, None
            _docs_filter_rows.clear()
        store = await _docs_vector_store()
        if store is None:
            return {"success": False, "error": f"No vector store in {DOCS_VECTOR_DIR}. Run scripts/ingest_docs.py."}
        error, filter_note = await _docs_filter_problem(doc_type, source)
        if error:
            return {"success": False, "error": error}
        query_vec = await embed_query_async(query)
        conn = await _docs_db()
        hidden = None if include_hidden else await _docs_hidden_rows()
        if doc_type or source:
            subset, skip = await _docs_rows_passing(conn, doc_type, source, hidden)
        else:
            subset, skip = None, hidden[1] if hidden is not None else None
        rows, sims = await asyncio.to_thread(store.search, query_vec, limit * 2 + 10, subset, DOCS_SHORTLIST, skip)
        best = float(sims[0]) if len(sims) else None
        keep = sims >= threshold
        rows, sims = rows[keep].tolist(), sims[keep].tolist()
        chunks = await _docs_chunks_of_rows(conn, rows, doc_type, source) if rows else {}
        results = []
        for row_id, sim in zip(rows, sims):
            if row_id in chunks and len(results) < limit:
                item = _docs_item(chunks[row_id], full_content)
                del item["tokens"]
                item["similarity"] = round(sim, 4)
                results.append(item)
        response = {
            "success": True,
            "query": query,
            "results": results,
            "count": len(results),
            "embedded_chunks": store.rows,
            "elapsed_sec": round(time.monotonic() - start, 3),
            "_hint": "For full document, use sqlite(command='docs_full', sql='path/from/result'). Do NOT use fs(read).",
        }
        if filter_note:
            response["note"] = filter_note
        elif not results and best is not None and threshold > 0:
            response["best_similarity"] = round(best, 4)
            response["note"] = f"No chunk reaches threshold {threshold:g}: the best similarity is {best:.3f}."
        return response
    except Exception as e:
        return {"success": False, "error": f"Semantic search failed: {e}", "error_type": _classify_error(e)}


def _source_label(path: str) -> str:
    """Folder names and file title of a document path as plain words: 'deepwiki > colinhacks zod > 09 Schema Types'."""
    parts = [p for p in re.split(r"[\\/]", path or "") if p]
    if parts:
        parts[-1] = parts[-1].rsplit(".", 1)[0]
    return " > ".join(re.sub(r"[_\-\s]+", " ", p).strip() for p in parts)


def _rerank_document(result: dict) -> str:
    """Reranker input: source label and heading path (without a repeated file title), then the whole chunk."""
    path = result.get("path") or ""
    stem = re.split(r"[\\/]", path)[-1].rsplit(".", 1)[0]
    headings = [h for h in (result.get("context") or "").split(" > ") if h]
    if headings and headings[0] == stem:
        headings = headings[1:]
    label = _source_label(path)
    header = label + "\n" + " > ".join(headings) if headings else label
    return f"{header}\n\n{result.get('content') or ''}"


async def _rerank_results(query: str, results: list, top_n: int = 10) -> tuple:
    """(results reordered by the cross-encoder reranker, ''), or (the given order cut to top_n, why reranking failed)."""
    if not results:
        return results, ""
    documents = [_rerank_document(r) for r in results]
    try:
        async with httpx.AsyncClient(timeout=RERANKER_TIMEOUT) as client:
            body = {"model": "reranker", "query": query, "documents": documents}
            response = await client.post(RERANKER_URL, json=body)
            for cut in DOCS_RERANK_CUTS:
                # One chunk too long for the reranker's context fails the whole request.
                if response.status_code == 200:
                    break
                if not any(len(d) > cut for d in body["documents"]):
                    continue
                logger.warning(f"Reranker returned {response.status_code}, retrying with documents cut to {cut} chars")
                body["documents"] = [d[:cut] for d in body["documents"]]
                response = await client.post(RERANKER_URL, json=body)
            if response.status_code != 200:
                logger.warning(f"Reranker returned {response.status_code}, using original order")
                return results[:top_n], f"HTTP {response.status_code}"
            ranked = sorted(response.json().get("results", []), key=lambda x: x.get("relevance_score", 0), reverse=True)
        reranked = []
        for r in ranked[:top_n]:
            idx = r.get("index")
            if idx is not None and idx < len(results):
                item = dict(results[idx])
                item["rerank_score"] = round(r.get("relevance_score", 0), 4)
                reranked.append(item)
        if not reranked:
            return results[:top_n], "empty answer"
        return reranked, ""
    except Exception as e:
        logger.warning(f"Reranker unavailable ({e}), using original order")
        return results[:top_n], f"{type(e).__name__}: {e}".rstrip(": ")


def _docs_chunk_key(r: dict):
    return r["_vector_row"] if r.get("_vector_row") is not None else ("chunk", r.get("_chunk_id"))


def _docs_word_runs(text: str) -> set:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + 4]) for i in range(max(1, len(words) - 3))}


def _docs_same_text(store, results: list) -> dict:
    """chunk key -> key of an earlier result that holds the same text in another document (see DOCS_COPY_COSINE)."""
    firsts, seen = [], set()
    for r in results:
        key = _docs_chunk_key(r)
        if isinstance(key, int) and key < store.rows and key not in seen:
            seen.add(key)
            firsts.append((key, r))
    if len(firsts) < 2:
        return {}
    rows = np.array([key for key, _ in firsts], dtype=np.int64)
    order = np.argsort(rows)
    vectors = np.empty((len(rows), store.dim), dtype=np.float32)
    vectors[order] = np.asarray(store.vectors[rows[order]], dtype=np.float32)
    sims = vectors @ vectors.T
    runs, same = {}, {}

    def overlap(i: int, j: int) -> float:
        for n in (i, j):
            if n not in runs:
                runs[n] = _docs_word_runs(firsts[n][1].get("content") or "")
        return len(runs[i] & runs[j]) / max(1, min(len(runs[i]), len(runs[j])))

    for j in range(1, len(firsts)):
        later = firsts[j][1]
        for i in range(j):
            earlier = firsts[i][1]
            if firsts[i][0] in same or earlier.get("path") == later.get("path"):
                continue
            title = earlier.get("title") or ""
            twin = title == later.get("title") and (
                (earlier.get("context") or "").split(" > ")[0] == (later.get("context") or "").split(" > ")[0]
                or (" " in title and len(title) >= DOCS_TWIN_TITLE_CHARS))
            if ((sims[i, j] >= DOCS_COPY_COSINE and overlap(i, j) >= DOCS_COPY_OVERLAP)
                    or (twin and sims[i, j] >= DOCS_TWIN_COSINE and overlap(i, j) >= DOCS_TWIN_OVERLAP)):
                same[firsts[j][0]] = firsts[i][0]
                break
    return same


def _docs_pool(query: str, fts_results: list, sem_results: list, size: int, rerank: bool, same: dict | None = None) -> list:
    """At most `size` chunks from the two lists, identical texts counted once. For the reranker: a fixed share from
    the top of each list, topped up from both in turn (a fused cut would pass on keyword hits only). Without a
    reranker: weighted reciprocal-rank fusion, the order that gets delivered. `same` maps a chunk to the earlier
    chunk that holds the same text: the two count as one, and the kept one lists the other's path in also_in."""
    same = same or {}
    items, lists = {}, []
    for field, results in (("fts_rank", fts_results), ("sem_rank", sem_results)):
        ranks = {}
        for r in results:
            own = _docs_chunk_key(r)
            key = same.get(own, own)
            item = items.setdefault(key, r)
            if key not in ranks:
                ranks[key] = item[field] = len(ranks) + 1
            if field == "sem_rank":
                item.setdefault("similarity", r.get("similarity", 0))
            if own != key and r.get("path") and r["path"] != item.get("path") and r["path"] not in item.setdefault("also_in", []):
                item["also_in"].append(r["path"])
        lists.append(list(ranks))

    if rerank:
        kw, vec = lists
        from_kw = round(size * DOCS_POOL_KEYWORD_SHARE)
        order = list(dict.fromkeys(kw[:from_kw] + vec[:size - from_kw]))
        taken = set(order)
        spare = (k for pair in zip_longest(kw[from_kw:], vec[size - from_kw:]) for k in pair if k is not None)
        order += [k for k in dict.fromkeys(spare) if k not in taken]
    else:
        penalise = not _query_has_magnet_triggers(query)

        def score(key) -> float:
            r = items[key]
            value = (HYBRID_BM25_WEIGHT / (RRF_K + r["fts_rank"]) if r.get("fts_rank") else 0) \
                + (1.0 / (RRF_K + r["sem_rank"]) if r.get("sem_rank") else 0)
            return value * (MAGNET_PENALTY if penalise and _is_magnet_path(r.get("path", "")) else 1.0)

        order = sorted(items, key=score, reverse=True)
    return [items[k] for k in order[:size]]


def _docs_arm_error(result) -> str:
    """'' for a search that worked, else what went wrong."""
    if isinstance(result, dict):
        return "" if result.get("success") else str(result.get("error") or "failed")
    return f"{type(result).__name__}: {result}"


async def _docs_hybrid_search(query: str, doc_type: str | None = None, source: str | None = None, limit: int = 10,
                              threshold: float = DOCS_SEMANTIC_THRESHOLD, rerank: bool = False,
                              rerank_top_n: int = DOCS_RERANK_POOL, include_hidden: bool = False) -> dict:
    """Keyword + vector search delivered as whole chunks up to DOCS_HYBRID_CHAR_BUDGET characters and short previews
    after that. rerank=True sends rerank_top_n chunks to the cross-encoder; without it the list is in RRF order. A part
    that fails is named in `degraded`. Chunks that hold a "quoted phrase" lead the keyword list; nothing is left out
    for lacking it. Chunks on the hide-list are left out unless include_hidden is set. Each result says which search
    found it (found_by) and carries its similarity when the vector search found it, its rerank_score when reranked."""
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}
    start = time.monotonic()
    try:
        error, filter_note = await _docs_filter_problem(doc_type, source)
    except Exception:
        error, filter_note = "", ""  # the two searches below say what is wrong with the index
    if error:
        return {"success": False, "error": error}
    depth = min(50, max(limit * 2, rerank_top_n if rerank else 0))
    fts_result, sem_result = await asyncio.gather(
        _docs_search(query=query, doc_type=doc_type, source=source, limit=depth, full_content=True,
                     include_hidden=include_hidden),
        _docs_semantic_search(query=query, doc_type=doc_type, source=source, limit=depth, threshold=threshold,
                              full_content=True, include_hidden=include_hidden),
        return_exceptions=True,
    )
    fts_error, sem_error = _docs_arm_error(fts_result), _docs_arm_error(sem_result)
    if fts_error and sem_error:
        return {"success": False, "error": f"Keyword search: {fts_error} | Vector search: {sem_error}"}
    degraded = []
    if fts_error:
        degraded.append(f"keyword search failed ({fts_error}): results come from the vector search alone")
    if sem_error:
        degraded.append(f"vector search failed ({sem_error}): results come from the keyword search alone")
    fts_results = [] if fts_error else fts_result.get("results", [])
    sem_results = [] if sem_error else sem_result.get("results", [])
    stats = {"elapsed_sec": 0.0, "candidates": len(fts_results) + len(sem_results), "returned": 0}

    results = []
    if fts_results or sem_results:
        same = {}
        try:
            store = await _docs_vector_store()
            if store is not None:
                same = await asyncio.to_thread(_docs_same_text, store, fts_results + sem_results)
        except Exception as e:
            logger.warning(f"docs_hybrid: copies not merged ({e})")
        if same:
            stats["copies_merged"] = len(same)
        pool = _docs_pool(query, fts_results, sem_results, rerank_top_n if rerank else limit, rerank, same)
        results = pool[:limit]
        if rerank:
            results, problem = await _rerank_results(query, pool, top_n=limit)
            if problem:
                # The pool lists the keyword hits first, so unranked it is not a fair order: deliver the fused one.
                results = _docs_pool(query, fts_results, sem_results, limit, rerank=False, same=same)
                degraded.append(f"reranker failed ({problem}): results are in fused keyword + vector order")

    used = 0
    for r in results:
        content = r.get("content") or ""
        allowance = max(DOCS_HYBRID_PREVIEW_CHARS, DOCS_HYBRID_CHAR_BUDGET - used)
        if len(content) > allowance:
            content = content[:allowance] + "..."
            r["content"] = content
        used += len(content)
        r["found_by"] = [name for name, rank in (("keyword", "fts_rank"), ("vector", "sem_rank")) if r.get(rank)]
        for field in ("score", "fts_rank", "sem_rank", "tokens", "doc_type", "source", "_chunk_id", "_vector_row"):
            r.pop(field, None)
    stats["elapsed_sec"], stats["returned"] = round(time.monotonic() - start, 3), len(results)
    if not fts_error and fts_result.get("hidden"):
        stats["hidden"] = fts_result["hidden"]
    response = {"success": True, "query": query}
    if degraded:
        response["degraded"] = degraded
    notes = [filter_note] if filter_note else []
    if not fts_error and fts_result.get("phrase_rows") == 0:
        notes.append(f"No chunk{' that passes the filters' if doc_type or source else ''} holds every quoted phrase: "
                     "the results match its words separately.")
    if _docs_unpaired_quote(query):
        notes.append("A double quote that does not close a phrase was ignored: its words are matched separately.")
    if not sem_error and not sem_results and sem_result.get("best_similarity") is not None:
        notes.append(f"threshold {threshold:g} removed every vector candidate (best similarity "
                     f"{sem_result['best_similarity']:.3f}): the results come from the keyword search alone.")
    if notes:
        response["note"] = " ".join(notes)
    response.update({"results": results, "stats": stats})
    return response


# --------------------------------------------------------
# Conversation Search (archived transcripts)
# --------------------------------------------------------

CONV_DB_PATH = BASE_DIR / "conversations.db"
CONV_COPIES_SHOWN = 5  # per result: other chunks holding the same text, or nearly, listed in also_in
CONV_NOTE_TERMS = 16   # query words checked one by one for matching nothing
# Hybrid fusion: this share of a candidate's score is its bm25 relative to the best keyword match, the rest its cosine
# stretched from the first value (0) to the second (1). Tuned on Qwen3-Embedding-4B last-token vectors: a query of
# unrelated words reaches a median 0.47 with its best chunk, a description of a passage 0.66.
CONV_FUSION_KEYWORD = 0.5
CONV_FUSION_COSINE = (0.4, 0.8)
_CONV_PERIOD_RE = re.compile(r"(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?")
# (archive signature, {chunk id: (session id, first, last message time)}, {chunk id: ids of the chunks with its text})
_conv_facts = None
_conv_facts_lock = asyncio.Lock()

# Conversation vectors in RAM (separate from docs), brought up to date by _load_conv_embeddings_to_cache
_CONV_EMBEDDING_CACHE = {
    "loaded": False,
    "chunk_ids": None,  # sorted
    "embeddings": None,
    "id_to_idx": None,
    "count": 0,
    "signature": None,
    "ingested": None,  # newest sessions.ingested_at when the vectors were last read
}
_conv_vectors_lock = asyncio.Lock()
_conv_word_runs: dict = {}  # chunk id -> its four-word runs, for the near-copy test; emptied when the archive changes


async def _conv_read_vectors(conn, chunk_ids=None) -> tuple:
    """(chunk ids, their stored vectors) in id order: all of them, or those of chunk_ids that have one."""
    found = []
    batches = [None] if chunk_ids is None else [chunk_ids[lo:lo + 500] for lo in range(0, len(chunk_ids), 500)]
    for part in batches:
        where = "" if part is None else f" WHERE chunk_id IN ({','.join('?' * len(part))})"
        cursor = await conn.execute(f"SELECT chunk_id, embedding FROM conversation_embeddings{where} ORDER BY chunk_id", part or ())
        async for chunk, blob in cursor:
            found.append((chunk, np.frombuffer(blob, dtype=np.float32)))
    found.sort(key=lambda row: row[0])
    ids = np.fromiter((row[0] for row in found), dtype=np.int64, count=len(found))
    return ids, (np.vstack([row[1] for row in found]) if found else None)


async def _load_conv_embeddings_to_cache() -> bool:
    """Conversation vectors in RAM, kept up to date: a cheap check per call; when the stored vectors changed, only the
    difference is read (rows added or removed, and the rows of sessions archived again, whose chunk ids get reused).
    A changed first vector (a full re-embed) is read whole. False when there are no vectors."""
    if not CONV_DB_PATH.exists():
        return False
    cache = _CONV_EMBEDDING_CACHE
    try:
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        cursor = await conn.execute(
            "SELECT COUNT(*), MAX(chunk_id), TOTAL(chunk_id), (SELECT MAX(ingested_at) FROM sessions), "
            "(SELECT embedding FROM conversation_embeddings ORDER BY chunk_id LIMIT 1) FROM conversation_embeddings")
        signature = tuple(await cursor.fetchone())
        if cache["loaded"] and cache["signature"] == signature:
            return True
        async with _conv_vectors_lock:
            if cache["loaded"] and cache["signature"] == signature:
                return True
            start, ingested = time.monotonic(), signature[3]
            if not signature[0]:
                cache.update(loaded=False, chunk_ids=None, embeddings=None, id_to_idx=None, count=0, signature=None)
                return False
            if not cache["loaded"] or cache["signature"][4] != signature[4]:
                ids, vectors = await _conv_read_vectors(conn)
                how = "all read"
            else:
                cursor = await conn.execute("SELECT chunk_id FROM conversation_embeddings")
                stored = np.array([row[0] for row in await cursor.fetchall()], dtype=np.int64)
                cursor = await conn.execute("SELECT c.id FROM conversation_chunks c JOIN sessions s ON s.session_id = c.session_id "
                                            "WHERE s.ingested_at > ?", [cache["ingested"] or 0])
                again = np.array([row[0] for row in await cursor.fetchall()], dtype=np.int64)
                old_ids = cache["chunk_ids"]
                keep = np.isin(old_ids, stored) & ~np.isin(old_ids, again)
                fresh_ids, fresh = await _conv_read_vectors(conn, np.setdiff1d(stored, old_ids[keep]).tolist())
                ids, vectors = old_ids[keep], cache["embeddings"][keep]
                if len(fresh_ids):
                    ids, vectors = np.concatenate([ids, fresh_ids]), np.concatenate([vectors, fresh])
                    order = np.argsort(ids, kind="stable")
                    ids, vectors = ids[order], vectors[order]
                how = f"{len(fresh_ids)} read, {int((~keep).sum())} dropped"
            cache.update(chunk_ids=ids, embeddings=vectors, id_to_idx={int(c): i for i, c in enumerate(ids)}, count=len(ids),
                         signature=signature, ingested=ingested, loaded=True)
            logger.info(f"Conversation vectors: {len(ids):,} in RAM ({how}, {time.monotonic() - start:.2f}s)")
            return True
    except Exception as e:
        logger.error(f"Failed to bring the conversation vectors up to date: {e}")
        return cache["loaded"]


async def _conv_near_copies(conn, chunks: list) -> dict:
    """chunk -> the first chunk before it in the list whose text it nearly repeats (not identically), told as docs
    hybrid search tells copies: vectors at DOCS_COPY_COSINE or closer and DOCS_COPY_OVERLAP of the shorter text's
    four-word runs shared. Chunks without a vector are never merged."""
    cache = _CONV_EMBEDDING_CACHE
    index = cache["id_to_idx"] or {}
    have = [c for c in dict.fromkeys(chunks) if c in index]
    if len(have) < 2:
        return {}
    vectors = cache["embeddings"][[index[c] for c in have]]
    close = sorted(zip(*np.nonzero(np.triu(vectors @ vectors.T >= DOCS_COPY_COSINE, 1))), key=lambda pair: (pair[1], pair[0]))
    if not close:
        return {}
    need = [have[k] for k in {int(k) for pair in close for k in pair} if have[k] not in _conv_word_runs]
    if need:
        if len(_conv_word_runs) > 20_000:
            _conv_word_runs.clear()
        cursor = await conn.execute(f"SELECT id, content FROM conversation_chunks WHERE id IN ({','.join('?' * len(need))})", need)
        for chunk, content in await cursor.fetchall():
            _conv_word_runs[chunk] = _docs_word_runs(content or "")
    same = {}
    for i, j in close:
        earlier, later = have[i], have[j]
        if later in same or earlier in same or earlier not in _conv_word_runs or later not in _conv_word_runs:
            continue
        a, b = _conv_word_runs[earlier], _conv_word_runs[later]
        if len(a & b) / max(1, min(len(a), len(b))) >= DOCS_COPY_OVERLAP:
            same[later] = earlier
    return same


def _conv_seconds(stamp) -> float | None:
    """An archive timestamp (ISO, UTC) as epoch seconds; None when there is none."""
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError):
        return None


def _conv_stamp(seconds: float) -> str:
    """Epoch seconds in the form the archive stores (UTC, milliseconds, Z), to compare with stored values."""
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _conv_local(when, day: bool = False) -> str | None:
    """An archive timestamp, or epoch seconds, as local time with its UTC offset; with `day` the local date alone."""
    seconds = when if isinstance(when, (int, float)) else _conv_seconds(when)
    if seconds is None:
        return None
    local = datetime.fromtimestamp(seconds, timezone.utc).astimezone()
    return local.strftime("%Y-%m-%d") if day else local.isoformat(timespec="seconds")


def _conv_moment(value, end: bool) -> float:
    """A date filter value as epoch seconds; local time unless it carries Z or an offset. A bare day, month or year is
    its first instant, or with `end` the first instant after it. A time given as `end` is itself included."""
    text = str(value).strip()
    period = _CONV_PERIOD_RE.fullmatch(text)
    if not period:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        return math.nextafter(moment, math.inf) if end else moment
    year, month, day = (int(part) if part else 0 for part in period.groups())
    moment = datetime(year, month or 1, day or 1)
    if end and day:
        moment += timedelta(days=1)
    elif end and month:
        moment = datetime(year + month // 12, month % 12 + 1, 1)
    elif end:
        moment = datetime(year + 1, 1, 1)
    return moment.timestamp()


def _conv_time_range(date_from, date_to) -> tuple:
    """(start, end, error) of a date filter in epoch seconds: start included, end not, None where open."""
    bounds = []
    for name, value, end in (("date_from", date_from, False), ("date_to", date_to, True)):
        try:
            bounds.append(_conv_moment(value, end) if value else None)
        except (ValueError, OverflowError, OSError):
            return None, None, (f"{name} '{value}' is not a date. Use YYYY-MM-DD (that whole day, local time), YYYY-MM, YYYY, "
                                "or a time such as 2026-10-11T19:30 (local unless it ends in Z or an offset).")
    if None not in bounds and bounds[0] >= bounds[1]:
        return None, None, f"date_from '{date_from}' is after date_to '{date_to}'."
    return bounds[0], bounds[1], ""


def _conv_read_facts() -> tuple:
    """Per chunk its session and the time of its first and last message; per text held by several chunks, their ids
    from the earliest on."""
    con = sqlite3.connect(CONV_DB_PATH.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        stamps = {}
        for session, index, stamp in con.execute("SELECT session_id, msg_index, timestamp FROM messages WHERE timestamp <> ''"):
            stamps.setdefault(session, []).append((index, stamp))
        for session, found in stamps.items():
            found.sort()
            stamps[session] = ([index for index, _ in found], [stamp for _, stamp in found])
        started = dict(con.execute("SELECT session_id, first_timestamp FROM sessions"))
        facts, texts = {}, {}
        for chunk, session, first, last, content in con.execute(
                "SELECT id, session_id, start_msg_idx, end_msg_idx, content FROM conversation_chunks"):
            indexes, values = stamps.get(session) or ((), ())
            lo, hi = bisect_left(indexes, first), bisect_right(indexes, last)
            if lo < hi:
                span = (_conv_seconds(min(values[lo:hi])), _conv_seconds(max(values[lo:hi])))
            else:
                # None of its messages carries a time: the last one before it stands in, else the next, else the session's start.
                span = (_conv_seconds(values[lo - 1] if lo else values[0] if values else started.get(session)),) * 2
            facts[chunk] = (session, *span)
            texts.setdefault(hashlib.blake2b(content.encode("utf-8", "surrogatepass"), digest_size=16).digest(), []).append(chunk)
    finally:
        con.close()
    copies = {}
    for chunks in texts.values():
        if len(chunks) > 1:
            chunks = tuple(sorted(chunks, key=lambda chunk: (facts[chunk][1] or 0.0, chunk)))
            copies.update(dict.fromkeys(chunks, chunks))
    return facts, copies


async def _conv_chunk_facts(conn) -> tuple:
    """(facts, copies) of the archive as it is now: read on first use, and again once a session has been archived."""
    global _conv_facts
    cursor = await conn.execute("SELECT (SELECT COUNT(*) FROM conversation_chunks), (SELECT MAX(id) FROM conversation_chunks), "
                                "(SELECT MAX(ingested_at) FROM sessions)")
    signature = tuple(await cursor.fetchone())
    async with _conv_facts_lock:
        if _conv_facts is None or _conv_facts[0] != signature:
            _conv_facts = (signature, *await asyncio.to_thread(_conv_read_facts))
            _conv_word_runs.clear()  # a session archived again reuses chunk ids for other text
    return _conv_facts[1], _conv_facts[2]


def _conv_filter(session_id, start, end):
    """A test for a chunk's facts: its session id begins with session_id and its messages overlap the time range. A
    chunk without a time is in no range."""
    prefix = (session_id or "").lower()

    def passes(fact) -> bool:
        session, first, last = fact
        if prefix and not session.lower().startswith(prefix):
            return False
        if start is None and end is None:
            return True
        return first is not None and (start is None or last >= start) and (end is None or first < end)

    return passes


async def _conv_pick(conn, ranked, facts: dict, copies: dict, passes, limit: int) -> tuple:
    """(the first `limit` chunk ids of a ranked sequence that pass the filters, one per text, {picked chunk: the
    later chunks that nearly repeat its text}). Identical texts count once, and so do near-copies (_conv_near_copies)."""
    ranked, picked, seen, near = iter(ranked), [], set(), {}
    while len(picked) < limit:
        before = len(picked)
        for chunk in ranked:
            fact = facts.get(chunk)
            if fact is None or not passes(fact):
                continue
            key = copies[chunk][0] if chunk in copies else chunk
            if key not in seen:
                seen.add(key)
                picked.append(chunk)
                if len(picked) >= limit:
                    break
        same = await _conv_near_copies(conn, picked) if len(picked) > before else {}
        if not same:
            break
        for later, earlier in same.items():
            near.setdefault(earlier, []).append(later)
        picked = [chunk for chunk in picked if chunk not in same]
    return picked, near


async def _conv_results(conn, picked: list, facts: dict, copies: dict, passes, keyed: bool, near: dict | None = None) -> list:
    """The picked chunks as results, in that order. A text that other chunks passing the filters also hold, or that
    `near` chunks nearly repeat, lists up to CONV_COPIES_SHOWN of them in also_in (also_in_count when there are more).
    keyed adds _key, the same for every chunk of one text."""
    if not picked:
        return []
    cursor = await conn.execute(
        "SELECT c.id, c.content, c.context_header, c.start_msg_idx, c.end_msg_idx, c.session_id, s.project_dir "
        "FROM conversation_chunks c LEFT JOIN sessions s ON s.session_id = c.session_id "
        f"WHERE c.id IN ({','.join('?' * len(picked))})", picked)
    rows = {row[0]: row for row in await cursor.fetchall()}
    results = []
    for chunk in picked:
        if chunk not in rows:
            continue
        _, content, header, start_msg, end_msg, session, project = rows[chunk]
        item = {
            "chunk_id": chunk,
            "content": content[:1500] + "..." if len(content) > 1500 else content,
            "context": header,
            "msg_range": f"{start_msg}-{end_msg}",
            "session_id": session[:12] + "...",
            "date": _conv_local(facts[chunk][1], day=True),
            "project": project.split("\\")[-1] if project else None,
        }
        others = [c for c in copies.get(chunk, ()) if c != chunk and passes(facts[c])] + (near or {}).get(chunk, [])
        if others:
            item["also_in"] = [{"session_id": facts[c][0][:12] + "...", "date": _conv_local(facts[c][1], day=True), "chunk_id": c}
                               for c in others[:CONV_COPIES_SHOWN]]
            if len(others) > CONV_COPIES_SHOWN:
                item["also_in_count"] = len(others)
        if keyed:
            item["_key"] = copies[chunk][0] if chunk in copies else chunk
        results.append(item)
    return results


async def _conv_unmatched_note(conn, match: str, facts: dict, passes, scope: str) -> str:
    """Names the query words that no chunk passing the filters holds; '' when every word is held, or there is one."""
    terms = list(dict.fromkeys(match.split(" OR ")))[:CONV_NOTE_TERMS]
    if len(terms) < 2:
        return ""
    missing, held = [], []
    for term in terms:
        # Without a filter one match settles it; with one, every match may have to be looked at.
        cursor = await conn.execute("SELECT rowid FROM conversation_chunks_fts WHERE conversation_chunks_fts MATCH ?"
                                    + ("" if scope else " LIMIT 1"), [term])
        found = any(chunk in facts and passes(facts[chunk]) for (chunk,) in await cursor.fetchall())
        (held if found else missing).append(term[1:-1])
    if not missing:
        return ""
    return f"No chunk{scope} holds: {', '.join(missing)}." + (f" Keyword matches rest on: {', '.join(held)}." if held else "")


async def _conv_search(
    query: str,
    session_id: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 10,
    keyed: bool = False
) -> dict:
    """
    FTS5 search over archived conversations: any of the query words, best match first.

    Args:
        query: Search terms
        session_id: Filter by session (prefix match)
        date_from: Chunks whose messages reach this time or later
        date_to: Chunks whose messages start at this time or earlier
        limit: Max results (default 10, max 50)

    The date filters go by the time of a chunk's own messages, not its session's. A bare day (YYYY-MM-DD), month or
    year means the whole of it in local time, so date_to includes the day it names; see _conv_time_range.

    Note: no role filter - chunks span multi-message windows, so they have
    no single role (conversation_chunks has no role column).

    Returns:
        Matching conversation chunks with context; `date` is the local day of the chunk's first message. Copies of a
        text (identical, or nearly: see _conv_near_copies) are one result with the others in also_in. `note` names
        query words that no chunk passing the filters holds.
    """
    if not CONV_DB_PATH.exists():
        return {
            "success": False,
            "error": "conversations.db not found. Run scripts/ingest_conversation.py --all"
        }

    if not query or not query.strip():
        return {"success": False, "error": "query is required"}

    start, end, problem = _conv_time_range(date_from, date_to)
    if problem:
        return {"success": False, "error": problem}

    limit = min(max(1, limit), 50)

    # Escape special FTS5 characters
    escaped_query = _escape_fts5(query)

    try:
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        facts, copies = await _conv_chunk_facts(conn)
        passes = _conv_filter(session_id, start, end)

        await _load_conv_embeddings_to_cache()  # the near-copy test compares vectors
        # Every match in rank order, ids only: the filters and the merging of copies decide how far down it goes.
        cursor = await conn.execute(
            "SELECT rowid, bm25(conversation_chunks_fts) AS score FROM conversation_chunks_fts "
            "WHERE conversation_chunks_fts MATCH ? ORDER BY score, rowid", [escaped_query])
        scores = dict(await cursor.fetchall())
        picked, near = await _conv_pick(conn, scores, facts, copies, passes, limit)
        results = await _conv_results(conn, picked, facts, copies, passes, keyed, near)
        if keyed:
            for r in results:
                r["_bm25"] = scores[r["chunk_id"]]

        response = {
            "success": True,
            "query": query,
            "results": results,
            "stats": {"returned": len(results)}
        }
        scope = (" of this session" if session_id else "") + (" in this date range" if date_from or date_to else "")
        note = await _conv_unmatched_note(conn, escaped_query, facts, passes, scope)
        if note:
            response["note"] = note
        return response

    except Exception as e:
        return {"success": False, "error": f"Search failed: {e}", "query": query, "escaped": escaped_query}


async def _conv_semantic_search(
    query: str,
    session_id: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 10,
    threshold: float = SEMANTIC_THRESHOLD,
    keyed: bool = False
) -> dict:
    """
    Semantic search over archived conversations using embeddings.

    Args:
        query: Search query (natural language)
        session_id: Filter by session (prefix match)
        date_from: Chunks whose messages reach this time or later (as in _conv_search)
        date_to: Chunks whose messages start at this time or earlier (as in _conv_search)
        limit: Max results (default 10, max 50)
        threshold: Min similarity (0.0-1.0, default config.SEMANTIC_THRESHOLD)

    Returns:
        Matching conversation chunks ranked by similarity, each with its similarity; copies (identical or nearly)
        are one result with the others in also_in. When no chunk reaches the threshold, best_similarity and a note
        say how close the best one came.
    """
    if not CONV_DB_PATH.exists():
        return {
            "success": False,
            "error": "conversations.db not found. Run scripts/ingest_conversation.py --all"
        }

    if not query or not query.strip():
        return {"success": False, "error": "query is required"}

    range_start, range_end, problem = _conv_time_range(date_from, date_to)
    if problem:
        return {"success": False, "error": problem}

    limit = min(max(1, limit), 50)
    threshold = max(0.0, min(1.0, threshold))

    start = time.monotonic()

    try:
        if not await _load_conv_embeddings_to_cache():
            return {
                "success": False,
                "error": "No conversation embeddings. Run scripts/embed_conversations.py"
            }

        query_vec = await embed_query_async(query)
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        facts, copies = await _conv_chunk_facts(conn)
        passes = _conv_filter(session_id, range_start, range_end)
        cache = _CONV_EMBEDDING_CACHE
        chunk_ids, index, similarities = cache["chunk_ids"], cache["id_to_idx"], cache["embeddings"] @ query_vec
        best = None

        def ranked():
            nonlocal best
            for i in np.argsort(-similarities, kind="stable"):
                chunk = int(chunk_ids[i])
                if chunk not in facts or not passes(facts[chunk]):
                    continue
                if best is None:
                    best = float(similarities[i])
                if threshold > 0 and similarities[i] < threshold:
                    return
                yield chunk

        picked, near = await _conv_pick(conn, ranked(), facts, copies, passes, limit)
        results = await _conv_results(conn, picked, facts, copies, passes, keyed, near)
        for r in results:
            r["similarity"] = round(float(similarities[index[r["chunk_id"]]]), 4)
        response = {
            "success": True,
            "query": query,
            "results": results,
            "stats": {
                "elapsed_sec": round(time.monotonic() - start, 3),
                "returned": len(results)
            }
        }
        if not results and best is not None and threshold > 0:
            response["best_similarity"] = round(best, 4)
            response["note"] = f"No chunk reaches threshold {threshold:g}: the best similarity is {best:.3f}."
        if keyed:
            response["_query_vec"] = query_vec
        return response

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
    
    Docs commands (use the docs index automatically, sqlite_file ignored):
        command="docs_search"          → FTS5 keyword search
        command="docs_semantic_search" → Embedding similarity search
        command="docs_hybrid"          → Both keyword + semantic with RRF fusion
        command="docs_full"            → Full document by path
        command="docs_stats"           → Documents and chunks per source and doc type
    
    Conversation commands (use conversations.db automatically, sqlite_file ignored):
        command="conv_search"          → FTS5 keyword search
        command="conv_semantic_search" → Embedding similarity search  
        command="conv_hybrid"          → Both keyword + semantic, scores fused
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
    
    # --- DOCS COMMANDS (DOCS_DB_PATH) ---
    if command == "docs_search":
        return await _docs_search(
            query=sql or "",
            doc_type=params.get("doc_type") if params else None,
            source=params.get("source") if params else None,
            limit=params.get("limit", 10) if params else 10,
            count_matches=True,
            require_phrases=True,
            include_hidden=bool(params.get("include_hidden")) if params else False
        )

    if command == "docs_semantic_search":
        return await _docs_semantic_search(
            query=sql or "",
            limit=params.get("limit", 10) if params else 10,
            threshold=params.get("threshold", SEMANTIC_THRESHOLD) if params else SEMANTIC_THRESHOLD,
            doc_type=params.get("doc_type") if params else None,
            source=params.get("source") if params else None,
            rebuild=params.get("rebuild", False) if params else False,
            include_hidden=bool(params.get("include_hidden")) if params else False
        )

    if command == "docs_hybrid":
        logger.info(f"sqlite docs_hybrid: params={params}")
        return await _docs_hybrid_search(
            query=sql or "",
            doc_type=params.get("doc_type") if params else None,
            source=params.get("source") if params else None,
            limit=params.get("limit", 10) if params else 10,
            threshold=params.get("threshold", DOCS_SEMANTIC_THRESHOLD) if params else DOCS_SEMANTIC_THRESHOLD,
            rerank=params.get("rerank", False) if params else False,
            rerank_top_n=params.get("rerank_top_n", DOCS_RERANK_POOL) if params else DOCS_RERANK_POOL,
            include_hidden=bool(params.get("include_hidden")) if params else False
        )

    if command == "docs_stats":
        return await _docs_stats()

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
            threshold=params.get("threshold", SEMANTIC_THRESHOLD) if params else SEMANTIC_THRESHOLD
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
            threshold=params.get("threshold", SEMANTIC_THRESHOLD) if params else SEMANTIC_THRESHOLD
        )

    if command == "conv_hybrid":
        return await _conv_hybrid_search(
            query=sql or "",
            session_id=params.get("session_id") if params else None,
            date_from=params.get("date_from") if params else None,
            date_to=params.get("date_to") if params else None,
            limit=params.get("limit", 10) if params else 10,
            threshold=params.get("threshold", SEMANTIC_THRESHOLD) if params else SEMANTIC_THRESHOLD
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
    threshold: float = SEMANTIC_THRESHOLD
) -> dict:
    """
    Keyword + vector search over archived conversations, run in parallel and fused by score: every candidate of either
    search gets CONV_FUSION_KEYWORD x its keyword score (bm25 relative to the best match) + the rest x its cosine
    stretched over CONV_FUSION_COSINE. Each result says which search found it (found_by) and carries its similarity.
    A search that fails is named in `degraded`, with what the results rest on instead. Filters, also_in and `note` as in
    _conv_search; copies found by the two searches (identical or nearly) are one result.
    """
    if not query or not query.strip():
        return {"success": False, "error": "query is required"}

    start = time.monotonic()
    limit = min(max(1, limit), 50)

    # Both searches with more candidates than asked for, so the fusion has something to weigh
    shared = dict(query=query, session_id=session_id, date_from=date_from, date_to=date_to, limit=limit * 2, keyed=True)
    fts_result, sem_result = await asyncio.gather(
        _conv_search(**shared),
        _conv_semantic_search(**shared, threshold=threshold),
        return_exceptions=True
    )

    fts_error, sem_error = _docs_arm_error(fts_result), _docs_arm_error(sem_result)
    if fts_error and sem_error:
        # A bad filter or a missing archive stops both the same way
        both = fts_error if fts_error == sem_error else f"Keyword search: {fts_error} | Vector search: {sem_error}"
        return {"success": False, "error": both}
    degraded = []
    if fts_error:
        degraded.append(f"keyword search failed ({fts_error}): results come from the vector search alone")
    if sem_error:
        degraded.append(f"vector search failed ({sem_error}): results come from the keyword search alone")
    fts_results = [] if fts_error else fts_result.get("results", [])
    sem_results = [] if sem_error else sem_result.get("results", [])
    query_vec = None if sem_error else sem_result.pop("_query_vec", None)

    results, same = [], {}
    if fts_results or sem_results:
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        same = await _conv_near_copies(conn, [r["chunk_id"] for r in fts_results + sem_results])
        bm25 = {r["chunk_id"]: r.pop("_bm25") for r in fts_results}
        unscored = [r["chunk_id"] for r in sem_results if r["chunk_id"] not in bm25]
        if unscored and fts_results:
            cursor = await conn.execute(
                "SELECT rowid, bm25(conversation_chunks_fts) FROM conversation_chunks_fts WHERE conversation_chunks_fts MATCH ? "
                f"AND rowid IN ({','.join('?' * len(unscored))})", [_escape_fts5(query), *unscored])
            bm25.update(await cursor.fetchall())
        best = bm25[fts_results[0]["chunk_id"]] if fts_results else 0.0  # bm25 is negative, the best match lowest

        # One entry per text: a chunk and its identical or near copies share the key of the first of them
        key_of = {r["chunk_id"]: r["_key"] for r in fts_results + sem_results}
        groups: dict = {}
        for name, found in (("keyword", fts_results), ("vector", sem_results)):
            for r in found:
                key = key_of[same.get(r["chunk_id"], r["chunk_id"])]
                if key not in groups:
                    groups[key] = (r, {name})
                    continue
                item, by = groups[key]
                by.add(name)
                if key_of[r["chunk_id"]] != key_of[item["chunk_id"]]:  # an identical text lists the same copies already
                    _conv_merge_copies(item, r)

        cache = _CONV_EMBEDDING_CACHE
        index, vectors = cache["id_to_idx"] or {}, cache["embeddings"]
        low, high = CONV_FUSION_COSINE
        scored = []
        for item, by in groups.values():
            chunk = item["chunk_id"]
            keyword = bm25[chunk] / best if best < 0 and chunk in bm25 else 0.0
            cosine = float(vectors[index[chunk]] @ query_vec) if query_vec is not None and chunk in index else None
            vector = min(1.0, max(0.0, (cosine - low) / (high - low))) if cosine is not None else 0.0
            item["found_by"] = [name for name in ("keyword", "vector") if name in by]
            if cosine is not None:
                item["similarity"] = round(cosine, 4)
            scored.append((CONV_FUSION_KEYWORD * keyword + (1 - CONV_FUSION_KEYWORD) * vector, item))
        scored.sort(key=lambda pair: -pair[0])  # stable: the keyword list's order breaks ties
        results = [item for _, item in scored[:limit]]
    for r in fts_results + sem_results:
        r.pop("_key", None)

    response = {"success": True, "query": query}
    if degraded:
        response["degraded"] = degraded
    notes = [fts_result["note"]] if not fts_error and fts_result.get("note") else []
    if not sem_error and not sem_results and sem_result.get("best_similarity") is not None:
        notes.append(f"threshold {threshold:g} removed every vector candidate (best similarity "
                     f"{sem_result['best_similarity']:.3f}): the results come from the keyword search alone.")
    if notes:
        response["note"] = " ".join(notes)
    stats = {"elapsed_sec": round(time.monotonic() - start, 3), "candidates": len(fts_results) + len(sem_results),
             "returned": len(results)}
    if same:
        stats["copies_merged"] = len(same)
    response.update({"results": results, "stats": stats})
    return response


def _conv_merge_copies(item: dict, other: dict) -> None:
    """Lists `other`, a copy of item's text found separately, and the copies it lists in item's also_in."""
    shown = item.get("also_in", [])
    have = {item["chunk_id"]} | {entry["chunk_id"] for entry in shown}
    extra = [{"session_id": other["session_id"], "date": other["date"], "chunk_id": other["chunk_id"]}] + other.get("also_in", [])
    added = [entry for entry in extra if entry["chunk_id"] not in have]
    if not added:
        return
    unshown = sum(entry["also_in_count"] - len(entry["also_in"]) for entry in (item, other) if "also_in_count" in entry)
    merged = shown + added
    item["also_in"] = merged[:CONV_COPIES_SHOWN]
    if len(merged) + unshown > CONV_COPIES_SHOWN:
        item["also_in_count"] = len(merged) + unshown
    else:
        item.pop("also_in_count", None)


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
                "timestamp": _conv_local(row[3]),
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
            "date": _conv_local(first_ts, day=True),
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
        date_from: Filter sessions starting from this date (e.g. '2026-03-01')
        date_to: Filter sessions starting up to this date, that day included
        Dates are local time and may be a day, a month, a year or a full time (see _conv_time_range).
        project: Filter by project directory name (substring match)
        limit: Max results (default 20, max 100)
    
    Returns:
        List of sessions with metadata, sorted by date descending (most recent first).
    """
    if not CONV_DB_PATH.exists():
        return {"success": False, "error": "conversations.db not found"}
    
    limit = min(max(1, limit), 100)
    
    start, end, problem = _conv_time_range(date_from, date_to)
    if problem:
        return {"success": False, "error": problem}
    
    try:
        conn = await _SQLITE_POOL.get(str(CONV_DB_PATH))
        
        sql = """
            SELECT session_id, first_timestamp, last_timestamp,
                   message_count, chunk_count, model, project_dir
            FROM sessions
            WHERE 1=1
        """
        params = []
        
        if start is not None:
            sql += " AND first_timestamp >= ?"
            params.append(_conv_stamp(start))
        
        if end is not None:
            sql += " AND first_timestamp < ?"
            params.append(_conv_stamp(end))
        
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
        if start is not None:
            count_sql += " AND first_timestamp >= ?"
            count_params.append(_conv_stamp(start))
        if end is not None:
            count_sql += " AND first_timestamp < ?"
            count_params.append(_conv_stamp(end))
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
                "date": _conv_local(first_ts, day=True),
                "started": _conv_local(first_ts),
                "ended": _conv_local(last_ts),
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
                "timestamp": _conv_local(row[3])
            }
        
        return {
            "success": True,
            "session_id": full_sid[:12] + "...",
            "date": _conv_local(first_ts, day=True),
            "started": _conv_local(first_ts),
            "ended": _conv_local(last_ts),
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
    db_path = DOCS_DB_PATH
    if not db_path.exists():
        return {"success": False, "error": "docs index not found"}
    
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
    db_path = DOCS_DB_PATH
    if not db_path.exists():
        return {"success": False, "error": "docs index not found"}
    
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
    db_path = DOCS_DB_PATH
    if not db_path.exists():
        return {"success": False, "error": "docs index not found"}
    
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
    db_path = DOCS_DB_PATH
    if not db_path.exists():
        return {"success": False, "error": "docs index not found"}
    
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
