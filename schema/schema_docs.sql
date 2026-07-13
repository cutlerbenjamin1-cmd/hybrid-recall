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
CREATE INDEX idx_docs_type ON documents(doc_type);
CREATE INDEX idx_docs_source ON documents(source);
CREATE INDEX idx_docs_hash ON documents(hash);
