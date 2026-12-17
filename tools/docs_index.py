"""
Docs index: structure-aware chunker, database schema, corpus sync and the vector store writer.

tools/sqlite.py searches what this module builds: docs.db (documents, chunks, keyword index) and
docs_vectors/ (one vector per distinct chunk text).

    sync()            re-chunk new and changed files, drop removed ones
    embed_pending()   embed the chunk texts that have no vector yet
    compact()         drop the vectors no chunk uses any more and renumber the rest
"""

import base64
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from tools.config import EMBED_SERVER_URL
from tools.sqlite import (DOCS_DB_PATH, DOCS_HIDDEN_FILE, DOCS_VECTOR_DIR, DocsVectorStore, _docs_store_fingerprint,
                          _source_label)

CHUNK_TOKENS = 512
MIN_CHUNK_TOKENS = 100  # smaller pieces join a neighbour
MIN_TEXT_CHARS = 20  # a document with less text gets no chunks
STRUCTURED_TYPES = {"markdown", "html", "devdocs", "text"}  # chunked along headings; other types are cut at line ends
EMBED_BLOCK = 20_000  # vector rows written, then vouched for in meta.json, at a time
EMBED_RETRIES = 5
OPTIMIZE_ABOVE = 100_000  # changed chunks in one sync that make a full keyword-index merge worth its minutes
EOS_PIECE = "<|endoftext|>"
# Unrelated sentences: 0.23 against each other under last-token pooling, 0.59 under mean pooling (Qwen3-Embedding-4B Q8).
PROBES = (
    "Mitochondria are the organelles that produce most of the ATP a cell uses.",
    "The central bank left its benchmark interest rate unchanged on Thursday.",
    "Shape the dough into a tight ball and let it proof overnight in the fridge.",
    "A mutex guards the queue, so only one worker thread pops a job at a time.",
)
MAX_UNRELATED_COSINE = 0.4
SPACE_RE = re.compile(r"\s+")

EXCLUDE_EXTENSIONS = {
    ".exe", ".dll", ".png", ".jpg", ".gif", ".ico", ".woff", ".woff2",
    ".ttf", ".eot", ".map", ".pyc", ".pyo", ".so", ".dylib",
    ".zip", ".tar", ".gz", ".rar", ".7z",
    ".mp3", ".mp4", ".wav", ".avi", ".mov",
    ".pdf",
}
EXCLUDE_DIRS = {"__pycache__", ".git", "node_modules", ".venv"}
# A markdown or text file smaller than STUB_BYTES is indexed only when it holds STUB_MIN_WORDS words besides its
# headings: a page that is only a title would match its own name and say nothing. Larger files are always indexed.
STUB_BYTES = 400
STUB_MIN_WORDS = 3
STUB_TYPES = {"markdown", "text"}
HEADING_LINE_RE = re.compile(r"^(#{1,6})[ \t]+(.+)$", re.MULTILINE)
LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
WORD_RE = re.compile(r"[^\W\d_]{3,}")  # three or more letters in any script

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
    source_label TEXT,
    start_char INTEGER,
    end_char INTEGER,
    vector_row INTEGER,
    UNIQUE(doc_id, chunk_idx)
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    content, context_header, source_label,
    content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS bodies (hash BLOB PRIMARY KEY, vector_row INTEGER NOT NULL) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_vector_row ON chunks(vector_row);
CREATE INDEX IF NOT EXISTS idx_docs_type ON documents(doc_type);
CREATE INDEX IF NOT EXISTS idx_docs_source ON documents(source);
CREATE INDEX IF NOT EXISTS idx_docs_hash ON documents(hash);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content, context_header, source_label)
    VALUES (new.id, new.content, new.context_header, new.source_label);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, context_header, source_label)
    VALUES ('delete', old.id, old.content, old.context_header, old.source_label);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, context_header, source_label)
    VALUES ('delete', old.id, old.content, old.context_header, old.source_label);
    INSERT INTO chunks_fts(rowid, content, context_header, source_label)
    VALUES (new.id, new.content, new.context_header, new.source_label);
END;
"""


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

class _Encoding:
    """cl100k_base, loaded on first use so that only ingestion needs tiktoken installed."""

    _encoding = None

    def __getattr__(self, name):
        if _Encoding._encoding is None:
            import tiktoken
            _Encoding._encoding = tiktoken.get_encoding("cl100k_base")
        return getattr(_Encoding._encoding, name)


ENC = _Encoding()

FENCE_RE = re.compile(r"^[ \t]{0,3}(```|~~~)", re.MULTILINE)
BOUNDARY_RE = re.compile(r"\n\s*\n|(?<=[.!?])[\"')\]]*\s+")


def long_path(p) -> str:
    s = str(Path(p).resolve())
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def fence_spans(text: str) -> list:
    spans = []
    open_at = None
    for m in FENCE_RE.finditer(text):
        if open_at is None:
            open_at = m.start()
        else:
            line_end = text.find("\n", m.end())
            spans.append((open_at, len(text) if line_end < 0 else line_end))
            open_at = None
    if open_at is not None:
        spans.append((open_at, len(text)))
    return spans


def read_text(path) -> str:
    # No newline translation: chunk offsets are character positions in exactly this string.
    with open(long_path(path), "r", encoding="utf-8", errors="replace", newline="") as f:
        return f.read()


LINE_HEADING_RE = re.compile(r"(#{1,6})[ \t]+(.+)")
PAGE_MARK_RE = re.compile(r"#{1,6}[ \t]+Page[ \t]+\d+[ \t]*\r?\n?\Z", re.IGNORECASE)
FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n.*?\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
FRONT_MATTER_SCAN = 6000
# Wall-of-text conversions put a whole article on one line that starts with "# ".
MAX_HEADING_CHARS = 200
CONTINUATION = 7


@dataclass
class Chunk:
    start: int
    end: int
    tokens: int
    heading_path: str


def ntok(s: str) -> int:
    return len(ENC.encode(s, disallowed_special=()))


def trim(text: str, a: int, b: int) -> tuple:
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return a, b


def front_matter_end(text: str) -> int:
    m = FRONT_MATTER_RE.match(text[:FRONT_MATTER_SCAN])
    return m.end() if m else 0


def split_blocks(text: str, a: int, b: int, fences: list) -> list:
    """Return [start, end, kind, level, title]; blocks tile [first block, b)."""
    starts = []
    pending = [f for f in fences if f[1] > a]
    fi = 0
    pos = a
    current = None
    while pos < b:
        while fi < len(pending) and pending[fi][1] < pos:
            fi += 1
        if fi < len(pending) and pending[fi][0] <= pos:
            starts.append([pos, "code", 0, ""])
            pos = max(pos + 1, min(b, pending[fi][1] + 1))
            fi += 1
            current = None
            continue
        nl = text.find("\n", pos, b)
        line_end = b if nl < 0 else nl + 1
        line = text[pos:line_end]
        stripped = line.strip()
        if not stripped:
            current = None
        else:
            m = LINE_HEADING_RE.match(line) if len(stripped) <= MAX_HEADING_CHARS else None
            if m and not PAGE_MARK_RE.match(line):
                starts.append([pos, "heading", len(m.group(1)), m.group(2).strip()])
                current = None
            else:
                kind = "table" if stripped.startswith("|") else "para"
                if kind != current:
                    starts.append([pos, kind, 0, ""])
                    current = kind
        pos = line_end
    blocks = []
    for i, (s, kind, level, title) in enumerate(starts):
        e = starts[i + 1][0] if i + 1 < len(starts) else b
        blocks.append([s, e, kind, level, title])
    return blocks


def hard_split(text: str, a: int, b: int, cap: int):
    tokens = ENC.encode(text[a:b], disallowed_special=())
    parts = math.ceil(len(tokens) / cap)
    size = math.ceil(len(tokens) / parts)
    decoded, offsets = ENC.decode_with_offsets(tokens)
    cuts = [a]
    for i in range(size, len(tokens), size):
        cut = min(b, a + offsets[i])
        ws = max(text.rfind(" ", max(cuts[-1] + 1, cut - 200), cut), text.rfind("\n", max(cuts[-1] + 1, cut - 200), cut))
        cut = ws + 1 if ws > cuts[-1] else cut
        if cut > cuts[-1]:
            cuts.append(cut)
    cuts.append(b)
    for s, e in zip(cuts, cuts[1:]):
        if e > s:
            yield s, e, ntok(text[s:e])


def sized_units(text: str, a: int, b: int, kind: str, cap: int):
    """Yield (start, end, tokens) units no larger than cap that tile [a, b)."""
    total = ntok(text[a:b])
    if total <= cap:
        yield a, b, total
        return
    if kind in ("code", "table"):
        cuts = [m.end() for m in re.finditer(r"\n", text[a:b])]
    else:
        cuts = [m.end() for m in BOUNDARY_RE.finditer(text, a, b)]
        cuts = [c - a for c in cuts]
    bounds = [a] + [a + c for c in cuts if 0 < c < b - a] + [b]
    for s, e in zip(bounds, bounds[1:]):
        if e <= s:
            continue
        tok = ntok(text[s:e])
        if tok <= cap:
            yield s, e, tok
        else:
            yield from hard_split(text, s, e, cap)


def chunk_struct(text: str, title: str, cap: int, min_tokens: int):
    fences = fence_spans(text)
    blocks = split_blocks(text, front_matter_end(text), len(text), fences)
    levels = {1: title}

    def path() -> str:
        return " > ".join(levels[k] for k in sorted(levels) if levels[k])

    # piece = [start, end, tokens, level, heading_path, has_body]
    pieces = []
    section_head = None
    section_units = []

    def flush():
        nonlocal section_head, section_units
        total = sum(u[2] for u in section_units)
        target = total / max(1, math.ceil(total / cap))
        cur = section_head
        for s, e, tok in section_units:
            if cur is None or (cur[5] and (cur[2] + tok > cap or cur[2] >= target)):
                cur = [s, e, tok, CONTINUATION, path(), True]
                pieces.append(cur)
            else:
                cur[1], cur[2], cur[4], cur[5] = e, cur[2] + tok, path(), True
        section_head, section_units = None, []

    for s, e, kind, level, heading in blocks:
        if kind == "heading":
            flush()
            levels[level] = heading
            for deeper in [k for k in levels if k > level]:
                del levels[deeper]
            tok = ntok(text[s:e])
            last = pieces[-1] if pieces else None
            if last is not None and not last[5] and last[2] + tok <= cap:
                last[1], last[2], last[4] = e, last[2] + tok, path()
                section_head = last
            else:
                section_head = [s, e, tok, level, path(), False]
                pieces.append(section_head)
        else:
            section_units.extend(sized_units(text, s, e, kind, cap))
    flush()

    if min_tokens:
        soft_cap = int(cap * 1.2)
        i = 0
        while i < len(pieces):
            p = pieces[i]
            if p[2] >= min_tokens or len(pieces) == 1:
                i += 1
                continue
            nxt = pieces[i + 1] if i + 1 < len(pieces) else None
            prv = pieces[i - 1] if i > 0 else None
            fits_next = nxt is not None and p[2] + nxt[2] <= soft_cap
            fits_prev = prv is not None and p[2] + prv[2] <= soft_cap
            if fits_next and (nxt[3] >= p[3] or not fits_prev):
                nxt[0], nxt[2], nxt[3] = p[0], p[2] + nxt[2], min(p[3], nxt[3])
                if p[5]:
                    nxt[4] = p[4]
                nxt[5] = nxt[5] or p[5]
                del pieces[i]
            elif fits_prev:
                prv[1], prv[2], prv[5] = p[1], p[2] + prv[2], prv[5] or p[5]
                del pieces[i]
                i = max(i - 1, 0)
            else:
                i += 1

    for s, e, tok, _level, heading_path, _body in pieces:
        s, e = trim(text, s, e)
        if e > s:
            yield Chunk(s, e, tok, heading_path)


def chunk_lines(text: str, title: str, cap: int) -> list:
    """Code, config and JSON: cut at line ends and packed up to cap tokens."""
    pieces = []
    for s, e, tok in sized_units(text, 0, len(text), "code", cap):
        if pieces and pieces[-1][2] + tok <= cap:
            pieces[-1][1], pieces[-1][2] = e, pieces[-1][2] + tok
        else:
            pieces.append([s, e, tok])
    spans = [(*trim(text, s, e), tok) for s, e, tok in pieces]
    return [Chunk(s, e, tok, title) for s, e, tok in spans if e > s]


def chunk_text(text: str, title: str, doc_type: str) -> list:
    if doc_type in STRUCTURED_TYPES:
        return list(chunk_struct(text, title, CHUNK_TOKENS, MIN_CHUNK_TOKENS))
    return chunk_lines(text, title, CHUNK_TOKENS)


# ---------------------------------------------------------------------------
# Corpus files
# ---------------------------------------------------------------------------

def detect_format(path: Path) -> tuple:
    """(doc_type, source) of a file; doc_type 'unknown' is not indexed."""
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


def corpus_files(root: Path) -> dict:
    """Indexable files under root: normalised relative path -> (relative path, doc_type, source)."""
    base = Path(long_path(root))
    files = {}
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() in EXCLUDE_EXTENSIONS:
                continue
            doc_type, source = detect_format(path)
            if doc_type == "unknown":
                continue
            try:
                size = path.stat().st_size
                if size == 0 or (size < STUB_BYTES and doc_type in STUB_TYPES and is_stub(path)):
                    continue
            except OSError:
                continue
            rel = path.relative_to(base).as_posix()
            files[os.path.normpath(rel)] = (rel, doc_type, source)
    return files


def is_stub(path: Path) -> bool:
    """Fewer than STUB_MIN_WORDS words of three letters or more outside the heading lines, a link counting as its text."""
    body = LINK_RE.sub(r"\1", HEADING_LINE_RE.sub("", read_text(path)))
    return len(WORD_RE.findall(body)) < STUB_MIN_WORDS


def document_text(path: Path, doc_type: str) -> tuple:
    """(text to chunk, title) of one file; chunk offsets are character positions in that text."""
    title = path.stem
    if doc_type == "html":
        import trafilatura
        html = read_text(path)
        text = trafilatura.extract(html, include_comments=False, include_tables=True, favor_precision=True,
                                   output_format="markdown") or ""
        metadata = trafilatura.extract_metadata(html)
        return text, (metadata.title if metadata and metadata.title else title)
    if doc_type == "devdocs":
        import ijson
        sections = []
        with open(long_path(path), "rb") as f:
            for entry in ijson.items(f, "entries.item"):
                body = (entry.get("text") or "").strip()
                if len(body) >= MIN_TEXT_CHARS:
                    heading = (entry.get("path") or "").strip()
                    sections.append(f"# {heading}\n\n{body}" if heading else body)
        return "\n\n".join(sections), title
    text = read_text(path)
    if doc_type == "json":
        try:
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    return text, title


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

def require_current(con: sqlite3.Connection, path: Path) -> None:
    columns = {row[1] for row in con.execute("PRAGMA table_info(chunks)")}
    if columns and "vector_row" not in columns:
        con.close()
        raise SystemExit(f"{path} was built by hybrid-recall 0.1, whose chunks and vectors this version cannot use. "
                         "Delete it (and data/embed_cache), then run scripts/ingest_docs.py and scripts/embed_docs.py.")


def open_db(path: Path) -> sqlite3.Connection:
    """The docs database for writing, created or completed to the current schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=60)
    con.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")
    require_current(con, path)
    con.executescript(SCHEMA)
    con.commit()
    return con


def body_hash(body: str) -> bytes:
    """Identity of a chunk text for sharing one vector: whitespace runs and letter case do not count."""
    return hashlib.md5(SPACE_RE.sub(" ", body).strip().lower().encode("utf-8", "replace")).digest()


def _hash_file(job) -> tuple:
    root, rel = job
    with open(long_path(Path(root) / rel), "rb") as f:
        return rel, hashlib.sha256(f.read()).hexdigest()[:16]


def _chunk_file(job) -> tuple:
    """(relative path, file hash, size, title, chunks); the hash is None and the last item an error text on failure."""
    root, rel, doc_type = job
    try:
        full = Path(root) / rel
        with open(long_path(full), "rb") as f:
            raw = f.read()
        text, title = document_text(full, doc_type)
        chunks = []
        if len(text.strip()) >= MIN_TEXT_CHARS:
            for c in chunk_text(text, title, doc_type):
                body = text[c.start:c.end]
                chunks.append((c.start, c.end, c.tokens, c.heading_path, body, body_hash(body)))
        return rel, hashlib.sha256(raw).hexdigest()[:16], len(raw), title, chunks
    except Exception as err:
        return rel, None, 0, "", f"{type(err).__name__}: {err}"


def _run(fn, jobs: list, workers: int, chunksize: int):
    """fn over jobs, in worker processes once there is enough work to pay for starting them."""
    if workers <= 1 or len(jobs) < 4 * chunksize:
        yield from map(fn, jobs)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(fn, jobs, chunksize=chunksize)


def add_document(con, rel: str, doc_type: str, source: str, digest: str, size: int, title: str, chunks: list,
                 next_row: int) -> int:
    doc_id = con.execute(
        "INSERT INTO documents (path, title, doc_type, source, hash, size_bytes, chunk_count, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (os.path.normpath(rel), title[:200], doc_type, source, digest, size, len(chunks), time.time()),
    ).lastrowid
    label = _source_label(rel)
    rows = []
    for index, (start, end, tokens, heading_path, body, digest_of_body) in enumerate(chunks):
        known = con.execute("SELECT vector_row FROM bodies WHERE hash = ?", (digest_of_body,)).fetchone()
        if known is None:
            vector_row, next_row = next_row, next_row + 1
            con.execute("INSERT INTO bodies VALUES (?, ?)", (digest_of_body, vector_row))
        else:
            vector_row = known[0]
        rows.append((doc_id, index, body, heading_path, tokens, label, start, end, vector_row))
    con.executemany(
        "INSERT INTO chunks (doc_id, chunk_idx, content, context_header, token_count, source_label, start_char, "
        "end_char, vector_row) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    return next_row


def sync(root: Path, db_path: Path = DOCS_DB_PATH, workers: int = 1, dry_run: bool = False, force: bool = False) -> int:
    """Bring the database in step with the files under root. Returns a process exit code."""
    started = time.monotonic()
    if not root.is_dir():
        print(f"{root} is not a folder")
        return 1
    on_disk = corpus_files(root)
    if dry_run and not db_path.exists():
        print(f"{db_path} does not exist; a sync would add all {len(on_disk)} files")
        return 0
    if dry_run:
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        require_current(con, db_path)
    else:
        con = open_db(db_path)
    in_db = {path: (doc_id, digest) for doc_id, path, digest in con.execute("SELECT id, path, hash FROM documents")}
    removed = sorted(set(in_db) - set(on_disk))
    new = sorted(set(on_disk) - set(in_db))
    jobs = [(str(root), on_disk[p][0]) for p in on_disk if p in in_db]
    changed = sorted(os.path.normpath(rel) for rel, digest in _run(_hash_file, jobs, workers, 256)
                     if in_db[os.path.normpath(rel)][1] != digest)
    print(f"{len(on_disk)} files in {root}, {len(in_db)} documents in the database: "
          f"{len(new)} new, {len(changed)} changed, {len(removed)} removed ({time.monotonic() - started:.0f}s)", flush=True)
    for label, paths in (("new", new), ("changed", changed), ("removed", removed)):
        for path in paths[:5]:
            print(f"  {label}: {path}")
    if dry_run or not (new or changed or removed):
        con.close()
        return 0
    if len(removed) > max(50, len(in_db) // 20) and not force:
        print("more than 5% of the indexed documents are not under this folder; pass --force if that is intended")
        con.close()
        return 1

    before = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    dropped = 0
    for path in removed + changed:
        doc_id = in_db[path][0]
        dropped += con.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,)).rowcount
        con.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    con.commit()
    next_row = con.execute("SELECT COALESCE(MAX(vector_row), -1) + 1 FROM bodies").fetchone()[0]
    first_new_row, added, errors = next_row, 0, []
    jobs = [(str(root), *on_disk[p][:2]) for p in changed + new]
    for n, (rel, digest, size, title, chunks) in enumerate(_run(_chunk_file, jobs, workers, 16), 1):
        if digest is None:
            errors.append(f"{rel}: {chunks}")
        else:
            try:
                next_row = add_document(con, rel, *on_disk[os.path.normpath(rel)][1:], digest, size, title, chunks, next_row)
                added += len(chunks)
            except sqlite3.Error as err:
                errors.append(f"{rel}: {err}")
        if n % 1000 == 0:
            con.commit()
            print(f"  {n} of {len(jobs)} files, {added} chunks", flush=True)
    con.commit()
    if dropped + added > OPTIMIZE_ABOVE:
        con.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
        con.commit()
    after = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    con.close()
    print(f"chunks {before} -> {after} (-{dropped} +{added}); {next_row - first_new_row} new texts need vectors; "
          f"{len(errors)} errors; {time.monotonic() - started:.0f}s")
    for err in errors[:10]:
        print(f"  error: {err}")
    return 1 if errors else 0


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

class EmbedClient:
    """Batches of texts to an OpenAI-compatible embeddings endpoint; rows come back L2-normalised."""

    def __init__(self, url: str, batch: int = 32, in_flight: int = 2, timeout: float = 600.0):
        self.url, self.batch, self.in_flight = url, batch, in_flight
        self.http = httpx.Client(timeout=timeout)

    def embed_batch(self, texts: list) -> np.ndarray:
        body = {"input": texts, "model": "qwen", "encoding_format": "base64"}
        for attempt in range(EMBED_RETRIES):
            try:
                response = self.http.post(self.url, json=body)
                response.raise_for_status()
                rows = sorted(response.json()["data"], key=lambda d: d["index"])
                if len(rows) != len(texts):
                    raise RuntimeError(f"{len(rows)} vectors for {len(texts)} inputs")
                # A server that ignores encoding_format answers with plain lists of floats.
                return np.stack([np.frombuffer(base64.b64decode(row["embedding"]), dtype="<f4")
                                 if isinstance(row["embedding"], str) else np.asarray(row["embedding"], dtype=np.float32)
                                 for row in rows])
            except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as err:
                if attempt == EMBED_RETRIES - 1:
                    raise
                print(f"  request failed ({type(err).__name__}: {str(err)[:200]}); retry {attempt + 1}", flush=True)
                time.sleep(5 * (attempt + 1))

    def embed_all(self, texts: list, label: str = "") -> np.ndarray:
        spans = [texts[i:i + self.batch] for i in range(0, len(texts), self.batch)]
        parts, rows = [], 0
        started = reported = time.monotonic()
        with ThreadPoolExecutor(max_workers=self.in_flight) as pool:
            for part in pool.map(self.embed_batch, spans):
                parts.append(part)
                rows += len(part)
                if label and time.monotonic() - reported >= 60:
                    reported = time.monotonic()
                    print(f"  {label}: {rows} of {len(texts)} texts, {rows / (reported - started):.1f} per second", flush=True)
        out = np.concatenate(parts)
        return out / np.linalg.norm(out, axis=1, keepdims=True)


def check_server(client: EmbedClient) -> int:
    """Vector size of the server, after checking that it pools on an end-of-text final token."""
    try:
        response = client.http.post(client.url.split("/v1/", 1)[0] + "/tokenize", timeout=15,
                                    json={"content": PROBES[0], "add_special": True, "with_pieces": True})
        tokens = response.json().get("tokens") if response.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        tokens = None  # not a llama.cpp server; the pooling check below still applies
    if tokens and isinstance(tokens[-1], dict) and tokens[-1].get("piece") != EOS_PIECE:
        raise SystemExit(f"{client.url} ends its inputs with {tokens[-1].get('piece')!r}, not {EOS_PIECE}: last-token "
                         "pooling would read the wrong token. Use a current llama.cpp and the official Qwen3-Embedding GGUF.")
    vectors = client.embed_all(list(PROBES))
    unrelated = float((vectors @ vectors.T)[np.triu_indices(len(PROBES), 1)].mean())
    if unrelated > MAX_UNRELATED_COSINE:
        raise SystemExit(f"unrelated test sentences score {unrelated:.2f} against each other on {client.url}, which is "
                         "what mean pooling looks like. Start the embedding server with --pooling last.")
    return vectors.shape[1]


def store_meta(store: Path) -> dict:
    meta = store / "meta.json"
    return json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}


def write_meta(store: Path, rows: int, dim: int) -> None:
    tmp = store / "meta.json.tmp"
    tmp.write_text(json.dumps({"rows": rows, "dim": dim, "dtype": "float16", "model": "Qwen3-Embedding-4B",
                               "pooling": "last", "updated": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    os.replace(tmp, store / "meta.json")


def embed_pending(db_path: Path = DOCS_DB_PATH, store: Path = DOCS_VECTOR_DIR, url: str = EMBED_SERVER_URL,
                  batch: int = 32, in_flight: int = 2) -> int:
    """Embed every chunk text that has no vector yet and append it to the store. Returns a process exit code."""
    if not db_path.exists():
        print(f"{db_path} does not exist; run scripts/ingest_docs.py first")
        return 1
    con = open_db(db_path)
    try:
        meta = store_meta(store)
        have = int(meta.get("rows", 0))
        top = con.execute("SELECT COALESCE(MAX(vector_row), -1) FROM chunks").fetchone()[0]
        if top < have:
            print(f"nothing to embed: the store holds {have} rows, the highest row in use is {top}")
            return 0
        client = EmbedClient(url, batch, in_flight)
        dim = check_server(client)
        if meta and int(meta["dim"]) != dim:
            raise SystemExit(f"{url} returns {dim}-d vectors, the store holds {meta['dim']}-d ones")
        if dim % 64:
            raise SystemExit(f"{dim}-d vectors do not pack into 64-bit sign words")
        if not meta:
            store.mkdir(parents=True, exist_ok=True)
            for name in ("vectors.f16", "signs.u64"):
                (store / name).write_bytes(b"")
            write_meta(store, 0, dim)

        with open(store / "vectors.f16", "r+b") as vectors_out, open(store / "signs.u64", "r+b") as signs_out:
            # The server must reproduce vectors already in the store before anything is appended.
            known = sorted(con.execute("SELECT vector_row, content FROM chunks WHERE vector_row < ? GROUP BY vector_row "
                                       "ORDER BY vector_row DESC LIMIT 16", (have,)).fetchall())
            if known:
                stored = np.empty((len(known), dim), dtype=np.float32)
                for i, (row, _) in enumerate(known):
                    vectors_out.seek(row * dim * 2)
                    stored[i] = np.fromfile(vectors_out, dtype=np.float16, count=dim)
                norms = np.linalg.norm(stored, axis=1)
                fresh = client.embed_all([text for _, text in known])
                cos = ((fresh * stored).sum(axis=1) / np.where(norms > 0, norms, 1.0))[norms > 0]
                if len(cos):
                    print(f"agreement with stored vectors: cosine mean {cos.mean():.5f}, min {cos.min():.5f}", flush=True)
                    if cos.mean() < 0.99:
                        raise SystemExit(f"{url} does not reproduce the vectors already in the store: another model, "
                                         "quantisation or pooling. Nothing was written.")

            # Drop any tail a crashed run left beyond the rows meta.json vouches for.
            vectors_out.truncate(have * dim * 2)
            signs_out.truncate(have * dim // 8)
            vectors_out.seek(0, os.SEEK_END)
            signs_out.seek(0, os.SEEK_END)
            for start in range(have, top + 1, EMBED_BLOCK):
                stop = min(start + EMBED_BLOCK, top + 1)
                texts = dict(con.execute("SELECT vector_row, content FROM chunks WHERE vector_row >= ? AND vector_row < ? "
                                         "GROUP BY vector_row", (start, stop)))
                if len(texts) < stop - start:
                    # A row no chunk holds any more is written as zeros; forget its text so that a later copy of
                    # that text gets a row of its own instead of the zeros.
                    con.execute("DELETE FROM bodies WHERE vector_row >= ? AND vector_row < ? AND NOT EXISTS "
                                "(SELECT 1 FROM chunks WHERE chunks.vector_row = bodies.vector_row)", (start, stop))
                    con.commit()
                block = np.zeros((stop - start, dim), dtype=np.float16)
                rows = sorted(texts)
                if rows:
                    block[np.array(rows) - start] = client.embed_all(
                        [texts[r] for r in rows], f"rows {start}..{stop - 1}").astype(np.float16)
                block.tofile(vectors_out)
                DocsVectorStore.pack(block).tofile(signs_out)
                vectors_out.flush()
                signs_out.flush()
                write_meta(store, stop, dim)
                print(f"  rows {start}..{stop - 1}: {len(rows)} texts embedded", flush=True)
    finally:
        con.close()
    print(f"vector store {store} now holds {store_meta(store)['rows']} rows")
    return 0


# ---------------------------------------------------------------------------
# Compaction
# ---------------------------------------------------------------------------

def _size(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1000


def used_rows(con: sqlite3.Connection) -> np.ndarray:
    """Sorted vector rows that chunks hold."""
    cursor = con.execute("SELECT DISTINCT vector_row FROM chunks WHERE vector_row IS NOT NULL ORDER BY vector_row")
    parts = []
    while batch := cursor.fetchmany(500_000):
        parts.append(np.fromiter((r[0] for r in batch), dtype=np.int64, count=len(batch)))
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def store_in_use(store: Path):
    """True while another process has the store open (an MCP server maps it once a vector search has run), False
    when it is free, None where that cannot be told."""
    if os.name == "nt":
        # Windows refuses to rename a folder while a file in it is open or memory-mapped.
        probe = store.with_name(store.name + ".probe")
        try:
            os.replace(store, probe)
        except OSError:
            return True
        os.replace(probe, store)
        return False
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    target = str((store / "vectors.f16").resolve())
    for pid in os.listdir(proc):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(proc / pid / "maps", encoding="utf-8", errors="replace") as f:
                if any(line.rstrip("\n").endswith(target) for line in f):
                    return True
        except OSError:
            continue  # gone meanwhile, or another user's process
    return False


def write_compacted(store: Path, out: Path, have: int, dim: int, keep: np.ndarray) -> None:
    """Copy the kept rows of vectors.f16 and signs.u64 into `out`, then compare a sample with the originals."""
    old_vectors = np.memmap(store / "vectors.f16", dtype=np.float16, mode="r", shape=(have, dim))
    old_signs = np.memmap(store / "signs.u64", dtype=np.uint64, mode="r", shape=(have, dim // 64))
    new_vectors = new_signs = None
    try:
        with open(out / "vectors.f16", "wb") as vectors_out, open(out / "signs.u64", "wb") as signs_out:
            for lo in range(0, len(keep), 50_000):
                rows = keep[lo:lo + 50_000]
                np.ascontiguousarray(old_vectors[rows]).tofile(vectors_out)
                np.ascontiguousarray(old_signs[rows]).tofile(signs_out)
        sample = np.sort(np.random.default_rng(0).choice(len(keep), size=min(5000, len(keep)), replace=False))
        new_vectors = np.memmap(out / "vectors.f16", dtype=np.float16, mode="r", shape=(len(keep), dim))
        new_signs = np.memmap(out / "signs.u64", dtype=np.uint64, mode="r", shape=(len(keep), dim // 64))
        same = (np.array_equal(new_vectors[sample], old_vectors[keep[sample]])
                and np.array_equal(new_signs[sample], old_signs[keep[sample]]))
    finally:
        # Release every mapping: Windows refuses to move or delete a folder whose files are mapped.
        del old_vectors, old_signs, new_vectors, new_signs
    if not same:
        raise RuntimeError("the compacted store does not match the old one on the sampled rows")


def remap_hidden(store: Path, out: Path, have: int, keep: np.ndarray) -> str:
    """Carry the search's hide-list, if there is a valid one, over to the new row numbers."""
    path = store / DOCS_HIDDEN_FILE
    if not path.exists():
        return "no hide-list"
    try:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        rows = np.load(path).astype(np.int64)
        valid = (info.get("fingerprint") == _docs_store_fingerprint(store) and int(info["store_rows"]) <= have
                 and int(info["rows"]) == len(rows))
    except (OSError, ValueError, KeyError, TypeError) as err:
        return f"hide-list not carried over: it could not be read ({err})"
    if not valid:
        # Writing a fresh fingerprint would make search trust a list that belongs to other vectors.
        return "hide-list not carried over: it was built for other vectors, so searches ignored it already"
    at = np.searchsorted(keep, rows)
    found = (at < len(keep)) & (keep[np.minimum(at, len(keep) - 1)] == rows)
    info.update(rows=int(found.sum()), store_rows=len(keep), fingerprint=_docs_store_fingerprint(out),
                remapped=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(out / DOCS_HIDDEN_FILE, "wb") as f:
        np.save(f, at[found].astype(np.int32))
    (out / DOCS_HIDDEN_FILE).with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return f"hide-list {len(rows)} -> {int(found.sum())} rows"


def renumber(con: sqlite3.Connection, keep: np.ndarray) -> None:
    """Move chunks and bodies from their old vector rows to their positions in `keep`, in one transaction."""
    trigger = con.execute("SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = 'chunks_au'").fetchone()
    # sqlite3 does not open a transaction for DDL by itself; without this the trigger would not come back on a rollback.
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute("CREATE TEMP TABLE remap (old INTEGER PRIMARY KEY, new INTEGER NOT NULL)")
        con.executemany("INSERT INTO remap VALUES (?, ?)", zip(keep.tolist(), range(len(keep))))
        if trigger:
            # The update trigger would re-index the text of every chunk although only its vector row changes.
            con.execute("DROP TRIGGER chunks_au")
        con.execute("DELETE FROM bodies WHERE vector_row NOT IN (SELECT old FROM remap)")
        for table in ("chunks", "bodies"):
            con.execute(f"UPDATE {table} SET vector_row = (SELECT new FROM remap WHERE old = {table}.vector_row) "
                        "WHERE vector_row IN (SELECT old FROM remap WHERE new != old)")
        if trigger:
            con.execute(trigger[0])
        top, distinct = con.execute("SELECT COALESCE(MAX(vector_row), -1), COUNT(DISTINCT vector_row) FROM chunks").fetchone()
        # sync hands out MAX(bodies.vector_row) + 1 next: it has to be the first row after the compacted store.
        texts_top = con.execute("SELECT COALESCE(MAX(vector_row), -1) FROM bodies").fetchone()[0]
        if top != len(keep) - 1 or distinct != len(keep) or texts_top != len(keep) - 1:
            raise RuntimeError(f"renumbering check failed: chunks use rows up to {top} ({distinct} distinct), "
                               f"text hashes up to {texts_top}, expected {len(keep) - 1}")
        con.execute("DROP TABLE remap")
        con.commit()
    except BaseException:
        con.rollback()
        raise


def compact(db_path: Path = DOCS_DB_PATH, store: Path = DOCS_VECTOR_DIR, dry_run: bool = False) -> int:
    """Rewrite the vector store with only the rows chunks use and renumber the database to match. The old database
    and store are kept in backups/docs_precompact_<time>/ beside the store. Returns a process exit code."""
    started = time.monotonic()
    if not db_path.exists():
        print(f"{db_path} does not exist; nothing to compact")
        return 1
    meta = store_meta(store)
    if not meta:
        print(f"no vector store in {store}; nothing to compact")
        return 1
    have, dim = int(meta["rows"]), int(meta["dim"])
    tmp = store.with_name(store.name + ".compact")
    backups = store.parent / "backups"
    if tmp.exists():
        print(f"{tmp} is left from an interrupted compaction: read state.json in the newest "
              f"{backups / 'docs_precompact_*'} folder before running again")
        return 1
    if dry_run:
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        require_current(con, db_path)
    else:
        con = open_db(db_path)
    try:
        top = con.execute("SELECT COALESCE(MAX(vector_row), -1) FROM chunks").fetchone()[0]
        if top >= have:
            print(f"rows {have}..{top} have no vectors yet: run scripts/embed_docs.py first")
            return 1
        keep = used_rows(con)
        drop = have - len(keep)
        print(f"vector store {have} rows: {len(keep)} used, {drop} unused ({_size(drop * dim * 2)} on disk, "
              f"{_size(drop * dim / 8)} of sign bits in RAM)", flush=True)
        if dry_run or drop == 0:
            return 0
        if not len(keep):
            print(f"no chunk uses a vector: delete {store} instead and run scripts/embed_docs.py after the next ingest")
            return 1
        busy = store_in_use(store)
        if busy:
            print(f"{store} is in use: stop the MCP server (it keeps the store open once a vector search has run), "
                  "then run this again")
            return 1
        if busy is None:
            print("  this system cannot tell whether a server has the store open: make sure the MCP server is stopped")

        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup, n = backups / f"docs_precompact_{stamp}", 1
        while backup.exists():  # a second run within the same second
            backup, n = backups / f"docs_precompact_{stamp}_{n}", n + 1
        backup.mkdir(parents=True)
        state = {"store": str(store), "new_store": str(tmp), "db": str(db_path), "rows_before": have,
                 "rows_after": len(keep)}

        def step(name: str) -> None:
            state["step"] = name
            (backup / "state.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
            print(f"  {name} ({time.monotonic() - started:.0f}s)", flush=True)

        try:
            step("writing the compacted store")
            tmp.mkdir()
            write_compacted(store, tmp, have, dim, keep)
            print(f"  {remap_hidden(store, tmp, have, keep)}", flush=True)
            write_meta(tmp, len(keep), dim)
            step("backing up the database")
            copy = sqlite3.connect(str(backup / db_path.name))
            try:
                con.backup(copy)
            finally:
                copy.close()
            step("moving the old store into the backup folder")
            os.replace(store, backup / store.name)
        except BaseException as err:
            # Nothing has changed yet: the store is still in place and the database untouched.
            shutil.rmtree(tmp, ignore_errors=True)
            if not (backup / store.name).exists():
                shutil.rmtree(backup, ignore_errors=True)
            print(f"stopped, nothing changed: {type(err).__name__}: {err}")
            if isinstance(err, OSError):
                print("  (a server may have opened the store meanwhile: stop it and run this again)")
            if not isinstance(err, Exception):
                raise
            return 1

        step("renumbering the database (the old store is in the backup folder)")
        try:
            renumber(con, keep)
        except BaseException as err:
            os.replace(backup / store.name, store)
            shutil.rmtree(tmp, ignore_errors=True)
            step(f"stopped: renumbering failed and was rolled back; the old store is back in place ({err})")
            if not isinstance(err, Exception):
                raise
            return 1
        step("moving the new store in (the database is renumbered)")
        try:
            os.replace(tmp, store)
        except OSError as err:
            step(f"the database is renumbered but {tmp} could not be renamed to {store} ({err}): rename it by hand")
            return 1
        try:
            con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
        step("done")
    finally:
        con.close()
    print(f"compacted: {have} -> {len(keep)} rows in {time.monotonic() - started:.0f}s. The old database and store "
          f"are in {backup}: delete that folder once searches look right. Start the MCP server again.")
    return 0
