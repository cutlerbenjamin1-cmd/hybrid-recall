-- hybrid-recall docs corpus schema, as a readable reference.
-- tools/docs_index.py holds the copy that is executed; a fresh clone runs `python init_databases.py`
-- and you do not need to apply this by hand.
--
-- chunks.context_header is the heading path of the chunk, chunks.source_label the folder names and file
-- title as plain words. chunks.vector_row is the chunk's row in data/docs_vectors/ (vectors.f16, signs.u64);
-- chunks with the same text share one row, which bodies maps from the text's hash.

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
    source_label TEXT,
    start_char INTEGER,
    end_char INTEGER,
    vector_row INTEGER,
    UNIQUE(doc_id, chunk_idx)
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    content, context_header, source_label,
    content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TABLE bodies (hash BLOB PRIMARY KEY, vector_row INTEGER NOT NULL) WITHOUT ROWID;
CREATE INDEX idx_chunks_doc ON chunks(doc_id);
CREATE INDEX idx_chunks_vector_row ON chunks(vector_row);
CREATE INDEX idx_docs_type ON documents(doc_type);
CREATE INDEX idx_docs_source ON documents(source);
CREATE INDEX idx_docs_hash ON documents(hash);
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, content, context_header, source_label)
    VALUES (new.id, new.content, new.context_header, new.source_label);
END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, context_header, source_label)
    VALUES ('delete', old.id, old.content, old.context_header, old.source_label);
END;
CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, content, context_header, source_label)
    VALUES ('delete', old.id, old.content, old.context_header, old.source_label);
    INSERT INTO chunks_fts(rowid, content, context_header, source_label)
    VALUES (new.id, new.content, new.context_header, new.source_label);
END;
