#!/usr/bin/env python3
"""
Resource Docs SQL Ingestion Pipeline

Ingests ~4GB of documentation (markdown, HTML, JSON, text) into SQLite with FTS5.
Features:
- Streaming JSON parsing for large DevDocs files (ijson)
- HTML boilerplate removal (trafilatura)
- Context-enriched markdown chunking (header hierarchy injection)
- Progress bars for all stages (tqdm)
- Hash-based deduplication for incremental updates

Usage:
    python scripts/ingest_docs.py [--test] [--limit N]
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, List, Tuple

import ijson
import tiktoken
import trafilatura
from tqdm import tqdm

# ============================================================================
# Configuration
# ============================================================================

# This file lives at <repo>/scripts/ingest_docs.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Directory of raw documents to ingest. Override with DOCS_SOURCE_DIR env or --source.
RESOURCE_DOCS_PATH = Path(os.environ.get("DOCS_SOURCE_DIR", str(PROJECT_ROOT / "corpus")))
# docs.db location. Override with DOCS_DB_PATH env or --db.
DATABASE_PATH = Path(os.environ.get("DOCS_DB_PATH", str(PROJECT_ROOT / "data" / "docs.db")))

# File patterns to exclude
EXCLUDE_EXTENSIONS = {
    ".exe", ".dll", ".png", ".jpg", ".gif", ".ico", ".woff", ".woff2",
    ".ttf", ".eot", ".map", ".pyc", ".pyo", ".so", ".dylib",
    ".zip", ".tar", ".gz", ".rar", ".7z",
    ".mp3", ".mp4", ".wav", ".avi", ".mov",
    ".pdf",
}

# Directories to exclude entirely
EXCLUDE_DIRS = {
    "__pycache__",
    ".git",
    "node_modules",
    ".venv",
}

# Chunking settings
CHUNK_SIZE = 512  # tokens - paper-validated sweet spot for retrieval
CHUNK_OVERLAP = 50  # tokens - Jina paper showed overlap doesn't significantly help
MIN_CHUNK_SIZE = 50  # tokens

# Batch insert size
BATCH_SIZE = 1000

# ============================================================================
# Data Classes
# ============================================================================

@dataclass
class Chunk:
    content: str
    context_header: str
    token_count: int
    chunk_idx: int = 0


@dataclass
class ProcessingStats:
    files_processed: int = 0
    files_skipped: int = 0
    chunks_created: int = 0
    bytes_processed: int = 0
    errors: List[str] = field(default_factory=list)


# ============================================================================
# Tokenizer
# ============================================================================

_tokenizer = None

def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = tiktoken.get_encoding("cl100k_base")
    return _tokenizer


def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text))


# ============================================================================
# Database Setup
# ============================================================================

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
"""


def init_database(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


# ============================================================================
# File Walker
# ============================================================================

def should_exclude_file(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix in EXCLUDE_EXTENSIONS:
        return True
    for part in path.parts:
        if part in EXCLUDE_DIRS:
            return True
    return False


def detect_format(path: Path) -> Tuple[str, str]:
    suffix = path.suffix.lower()
    parts = path.parts
    
    if "devdocs_export" in parts and suffix == ".json":
        return "devdocs", "devdocs:" + path.stem
    
    if suffix == ".json":
        return "json", "json"
    
    if suffix in (".md", ".mdx"):
        if "arxiv" in path.stem.lower():
            return "markdown", "arxiv"
        if "github" in path.stem.lower():
            return "markdown", "github"
        for part in parts:
            if part in ("kv-cache", "embeddings", "rag", "long-context"):
                return "markdown", part
            if part == "harvested":
                idx = parts.index("harvested")
                if idx + 1 < len(parts) and parts[idx + 1] != path.name:
                    return "markdown", parts[idx + 1]
        return "markdown", "docs"
    
    if suffix in (".html", ".htm"):
        return "html", "html"
    
    if suffix in (".py", ".js", ".ts", ".tsx", ".jsx", ".c", ".cpp", ".h", ".rs", ".go"):
        return "code", "code:" + suffix[1:]
    
    if suffix in (".txt", ".text", ""):
        return "text", "text"
    
    if suffix in (".yml", ".yaml", ".toml", ".ini", ".cfg"):
        return "config", "config"
    
    return "unknown", "unknown"


def walk_files(root: Path, limit: Optional[int] = None) -> Iterator[Tuple[Path, str, str, int]]:
    count = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        
        for filename in filenames:
            if limit and count >= limit:
                return
            
            path = Path(dirpath) / filename
            
            if should_exclude_file(path):
                continue
            
            try:
                size = path.stat().st_size
                if size == 0:
                    continue
                
                doc_type, source = detect_format(path)
                if doc_type == "unknown":
                    continue
                
                yield path, doc_type, source, size
                count += 1
                
            except OSError:
                continue


# ============================================================================
# Parsers
# ============================================================================

def parse_devdocs_json(path: Path) -> Iterator[Chunk]:
    try:
        with open(path, "rb") as f:
            for entry in ijson.items(f, "entries.item"):
                text = entry.get("text", "")
                if not text or len(text.strip()) < 20:
                    continue
                
                entry_path = entry.get("path", "")
                context = "[" + path.stem + "] " + entry_path
                
                tokens = count_tokens(text)
                if tokens <= CHUNK_SIZE:
                    yield Chunk(
                        content=text.strip(),
                        context_header=context,
                        token_count=tokens
                    )
                else:
                    yield from chunk_text_fixed(text, context)
                    
    except Exception as e:
        raise RuntimeError("Failed to parse DevDocs JSON " + str(path) + ": " + str(e))


def parse_html(path: Path) -> Iterator[Chunk]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            html = f.read()
        
        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
            favor_precision=True,
            output_format="markdown"
        )
        
        if not text or len(text.strip()) < 20:
            return
        
        metadata = trafilatura.extract_metadata(html)
        title = metadata.title if metadata and metadata.title else path.stem
        
        yield from chunk_markdown(text, title)
        
    except Exception as e:
        raise RuntimeError("Failed to parse HTML " + str(path) + ": " + str(e))


def parse_markdown(path: Path) -> Iterator[Chunk]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        
        if len(content.strip()) < 20:
            return
        
        title = path.stem
        yield from chunk_markdown(content, title)
        
    except Exception as e:
        raise RuntimeError("Failed to parse markdown " + str(path) + ": " + str(e))


def parse_text(path: Path) -> Iterator[Chunk]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        
        if len(content.strip()) < 20:
            return
        
        context = "[" + path.stem + "]"
        yield from chunk_text_fixed(content, context)
        
    except Exception as e:
        raise RuntimeError("Failed to parse text " + str(path) + ": " + str(e))


def parse_code(path: Path) -> Iterator[Chunk]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        
        if len(content.strip()) < 20:
            return
        
        context = "[" + path.suffix[1:] + "] " + path.name
        
        tokens = count_tokens(content)
        if tokens <= CHUNK_SIZE * 2:
            yield Chunk(
                content=content,
                context_header=context,
                token_count=tokens
            )
        else:
            yield from chunk_text_fixed(content, context, chunk_size=CHUNK_SIZE * 2)
        
    except Exception as e:
        raise RuntimeError("Failed to parse code " + str(path) + ": " + str(e))


def parse_json(path: Path) -> Iterator[Chunk]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        
        if len(content.strip()) < 20:
            return
        
        context = "[json] " + path.stem
        
        try:
            data = json.loads(content)
            content = json.dumps(data, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
        
        yield from chunk_text_fixed(content, context)
        
    except Exception as e:
        raise RuntimeError("Failed to parse JSON " + str(path) + ": " + str(e))


# ============================================================================
# Chunking Strategies
# ============================================================================

def chunk_markdown(content: str, doc_title: str) -> Iterator[Chunk]:
    header_pattern = re.compile(r'^(#{1,6})\s+(.+)$', re.MULTILINE)
    
    hierarchy = {1: doc_title, 2: "", 3: "", 4: "", 5: "", 6: ""}
    
    parts = header_pattern.split(content)
    
    current_text = ""
    current_context = "# " + doc_title
    
    i = 0
    while i < len(parts):
        part = parts[i]
        
        if re.match(r'^#{1,6}$', part):
            if current_text.strip():
                yield from chunk_text_fixed(current_text.strip(), current_context)
            
            level = len(part)
            header_text = parts[i + 1] if i + 1 < len(parts) else ""
            
            hierarchy[level] = header_text.strip()
            for lvl in range(level + 1, 7):
                hierarchy[lvl] = ""
            
            context_parts = []
            for lvl in range(1, 7):
                if hierarchy[lvl]:
                    context_parts.append("#" * lvl + " " + hierarchy[lvl])
            current_context = " > ".join(context_parts) if context_parts else "# " + doc_title
            
            current_text = ""
            i += 2
        else:
            current_text += part
            i += 1
    
    if current_text.strip():
        yield from chunk_text_fixed(current_text.strip(), current_context)


def chunk_text_fixed(
    text: str,
    context: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> Iterator[Chunk]:
    enc = get_tokenizer()
    tokens = enc.encode(text)
    total = len(tokens)
    
    if total <= chunk_size:
        if total >= MIN_CHUNK_SIZE:
            yield Chunk(
                content=text.strip(),
                context_header=context,
                token_count=total
            )
        return
    
    start = 0
    chunk_idx = 0
    
    while start < total:
        end = min(start + chunk_size, total)
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens).strip()
        
        if len(chunk_tokens) >= MIN_CHUNK_SIZE:
            yield Chunk(
                content=chunk_text,
                context_header=context,
                token_count=len(chunk_tokens),
                chunk_idx=chunk_idx
            )
            chunk_idx += 1
        
        start = end - overlap if end < total else total


# ============================================================================
# Main Pipeline
# ============================================================================

PARSERS = {
    "devdocs": parse_devdocs_json,
    "html": parse_html,
    "markdown": parse_markdown,
    "text": parse_text,
    "code": parse_code,
    "json": parse_json,
    "config": parse_text,
}


def compute_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def process_file(
    conn: sqlite3.Connection,
    path: Path,
    doc_type: str,
    source: str,
    size: int,
    stats: ProcessingStats,
    root: Path
) -> int:
    content_hash = compute_hash(path)
    rel_path = str(path.relative_to(root))
    
    existing = conn.execute(
        "SELECT id, hash FROM documents WHERE path = ?",
        (rel_path,)
    ).fetchone()
    
    if existing and existing[1] == content_hash:
        stats.files_skipped += 1
        return 0
    
    if existing:
        conn.execute("DELETE FROM documents WHERE id = ?", (existing[0],))
    
    parser = PARSERS.get(doc_type)
    if not parser:
        stats.files_skipped += 1
        return 0
    
    try:
        chunks = list(parser(path))
    except Exception as e:
        stats.errors.append(str(path) + ": " + str(e))
        return 0
    
    if not chunks:
        stats.files_skipped += 1
        return 0
    
    title = path.stem[:200]
    cursor = conn.execute(
        """INSERT INTO documents (path, title, doc_type, source, hash, size_bytes, chunk_count, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (rel_path, title, doc_type, source, content_hash, size, len(chunks), time.time())
    )
    doc_id = cursor.lastrowid
    
    chunk_data = [
        (doc_id, i, c.content, c.context_header, c.token_count)
        for i, c in enumerate(chunks)
    ]
    conn.executemany(
        """INSERT INTO chunks (doc_id, chunk_idx, content, context_header, token_count)
           VALUES (?, ?, ?, ?, ?)""",
        chunk_data
    )
    
    stats.files_processed += 1
    stats.chunks_created += len(chunks)
    stats.bytes_processed += size
    
    return len(chunks)


def ingest(
    root: Path = RESOURCE_DOCS_PATH,
    db_path: Path = DATABASE_PATH,
    limit: Optional[int] = None,
    test_mode: bool = False
) -> ProcessingStats:
    print("")
    print("=" * 60)
    print("Resource Docs SQL Ingestion Pipeline")
    print("=" * 60)
    print("Source: " + str(root))
    print("Database: " + str(db_path))
    if limit:
        print("Limit: " + str(limit) + " files")
    if test_mode:
        print("TEST MODE - no changes will be committed")
    print("")
    
    print("Scanning files...")
    file_list = []
    total_bytes = 0
    for item in tqdm(walk_files(root, limit), desc="Scanning", unit="files"):
        file_list.append(item)
        total_bytes += item[3]
    
    total_files = len(file_list)
    size_mb = total_bytes / 1024 / 1024
    print("Found " + str(total_files) + " files (" + str(round(size_mb, 1)) + " MB)")
    print("")
    
    conn = init_database(db_path)
    stats = ProcessingStats()
    
    batch_count = 0
    
    with tqdm(
        total=total_bytes,
        desc="Processing",
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
    ) as pbar:
        
        for path, doc_type, source, size in file_list:
            try:
                process_file(conn, path, doc_type, source, size, stats, root)
                batch_count += 1
                
                if batch_count >= BATCH_SIZE:
                    if not test_mode:
                        conn.commit()
                    batch_count = 0
                
            except Exception as e:
                stats.errors.append(str(path) + ": " + str(e))
            
            pbar.update(size)
            pbar.set_postfix({
                "files": stats.files_processed,
                "chunks": stats.chunks_created,
                "errors": len(stats.errors)
            })
    
    if not test_mode:
        conn.commit()
    
    print("")
    print("Optimizing FTS index...")
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
    conn.commit()
    
    print("")
    print("=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)
    print("Files processed: " + str(stats.files_processed))
    print("Files skipped:   " + str(stats.files_skipped))
    print("Chunks created:  " + str(stats.chunks_created))
    print("Data processed:  " + str(round(stats.bytes_processed / 1024 / 1024, 1)) + " MB")
    
    if stats.errors:
        print("")
        print("Errors (" + str(len(stats.errors)) + "):")
        for err in stats.errors[:10]:
            print("  - " + err)
        if len(stats.errors) > 10:
            print("  ... and " + str(len(stats.errors) - 10) + " more")
    
    doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    db_size = db_path.stat().st_size / 1024 / 1024
    
    print("")
    print("Database Stats:")
    print("  Documents: " + str(doc_count))
    print("  Chunks:    " + str(chunk_count))
    print("  Size:      " + str(round(db_size, 1)) + " MB")
    
    conn.close()
    return stats


def main():
    parser = argparse.ArgumentParser(description="Ingest Resource Docs into SQLite")
    parser.add_argument("--test", action="store_true", help="Test mode - don't commit changes")
    parser.add_argument("--limit", type=int, help="Limit number of files to process")
    parser.add_argument("--db", type=str, default=str(DATABASE_PATH), help="Database path")
    parser.add_argument("--source", type=str, default=str(RESOURCE_DOCS_PATH), help="Source directory")
    
    args = parser.parse_args()
    
    stats = ingest(
        root=Path(args.source),
        db_path=Path(args.db),
        limit=args.limit,
        test_mode=args.test
    )
    
    sys.exit(0 if not stats.errors else 1)


if __name__ == "__main__":
    main()
