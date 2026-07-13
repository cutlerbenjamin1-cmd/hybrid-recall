-- hybrid-recall docs corpus schema (canonical DDL).
-- This is the full schema that init_databases.py builds programmatically,
-- kept here as a readable reference. schema_docs.sql holds the documents
-- table on its own. A fresh clone runs `python init_databases.py`; you do
-- not need to apply this by hand.

CREATE TABLE documents (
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

CREATE TABLE chunks (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    chunk_idx INTEGER,
    content TEXT,
    context_header TEXT,
    token_count INTEGER,
    UNIQUE(doc_id, chunk_idx)
);

-- Full-text index over chunk content (external-content FTS5 mirror of chunks).
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    content,
    context_header,
    content=chunks,
    content_rowid=id
);

-- Keep chunks_fts in sync with chunks.
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content, context_header)
    VALUES (new.id, new.content, new.context_header);
END;

CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, context_header)
    VALUES ('delete', old.id, old.content, old.context_header);
END;

CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, context_header)
    VALUES ('delete', old.id, old.content, old.context_header);
    INSERT INTO chunks_fts(rowid, content, context_header)
    VALUES (new.id, new.content, new.context_header);
END;

CREATE INDEX idx_chunks_doc ON chunks(doc_id);
CREATE INDEX idx_docs_type ON documents(doc_type);
CREATE INDEX idx_docs_source ON documents(source);
CREATE INDEX idx_docs_hash ON documents(hash);

-- One 2560-d Qwen3-Embedding-4B vector per chunk, stored as a float32 BLOB.
CREATE TABLE doc_embeddings (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    embedding BLOB NOT NULL,
    model TEXT DEFAULT 'Qwen3-Embedding-4B',
    created_at REAL DEFAULT (unixepoch('now'))
);
CREATE INDEX idx_doc_embeddings_chunk ON doc_embeddings(chunk_id);
