# hybrid-recall

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A local, self-hosted retrieval stack exposed over the Model Context Protocol
(MCP). It gives an LLM three tools:

- **`sqlite`** - hybrid search over a document corpus you ingest: FTS5 keyword
  search plus semantic embeddings, fused with Reciprocal Rank Fusion, with an
  optional cross-encoder reranker on top.
- **`retrieve`** - one unified search across memory and docs, fused with RRF.
- **`memory`** - a key/value store for cross-session notes with hybrid
  (semantic + BM25 keyword) search (store / append / prepend / edit /
  replace-section / search / get / delete / list). `prepend` puts text on top
  of an entry and `edit` makes exact-text replacements inside it (each
  `old_text` must match once unless `replace_all`; one failing edit leaves the
  entry unchanged), so a long note never has to be fetched and stored back
  whole.

Everything runs on your machine. The only external dependency is an
OpenAI-compatible embedding server (a small `llama-server` process), and an
optional reranker. Nothing is sent to a third party.

## How it fits together

```
  MCP client (Claude Desktop, etc.)
        |  stdio (JSON-RPC)
        v
  server.py  ->  sqlite / retrieve / memory tools
        |                 |
        |                 +--> memory daemon (TCP :8767)
        +--> docs.db (documents, chunks, FTS5) + docs_vectors/ (one vector per chunk text)
                          |
                          v
             embedding server (llama-server :8000, Qwen3-Embedding-4B)
```

The docs corpus and memory embed through the same model, so a single
`llama-server` covers the whole stack.

## Requirements

- Python 3.10+
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server` on your PATH)
- A GPU is recommended for the embedding model (it runs on CPU too, slower)

## Quickstart

```bash
# 1. Install Python deps
pip install -r requirements.txt

# 2. Download the embedding model into ./models  (see models/README.md)
huggingface-cli download Qwen/Qwen3-Embedding-4B-GGUF \
  Qwen3-Embedding-4B-Q8_0.gguf --local-dir ./models

# 3. Start the embedding server (leave running in its own terminal)
scripts/start_embeddings.sh          # Windows: scripts\start_embeddings.bat

# 4. Start the memory daemon (needed for the memory + retrieve tools)
scripts/start_memory.sh              # Windows: scripts\start_memory.bat

# 5. Create the empty docs database
python init_databases.py

# 6. Ingest your documents (markdown, html, json, text, code)
python scripts/ingest_docs.py --source ./corpus     # ./corpus has sample docs

# 7. Embed the chunks (talks to the embedding server from step 3)
python scripts/embed_docs.py
```

Steps 6 and 7 are also how you keep the index current: run them again after the
folder changes. Only new and changed files are re-chunked, and only chunk texts
that have no vector yet are embedded. One database mirrors one folder, so files
that are gone from `--source` are dropped from the index (`--dry-run` shows what a
run would do). Restart the MCP server afterwards so it picks up the new vectors.

A sync keeps the vectors of replaced and deleted chunk texts, so a text that
comes back does not have to be embedded again. Searches skip those rows, but
they still take disk space and RAM. To drop them, stop the MCP server and run
`python scripts/compact_docs.py` (`--dry-run` says how many rows would go). On
Windows and Linux it refuses to run while a server has the store open. The old
database and store stay in `backups/docs_precompact_<time>/` next to the vector
store until you delete them.

Then point your MCP client at `server.py` (see `example_config.json`):

```json
{
  "mcpServers": {
    "hybrid-recall": {
      "command": "python",
      "args": ["/absolute/path/to/hybrid-recall/server.py"]
    }
  }
}
```

## Configuration

All settings have sane localhost defaults; override them with environment
variables (`.env.example` lists them all). Nothing reads a `.env` file: export
the variables in your shell, or set them in the `env` block of your MCP client
config (see `example_config.json`). The important ones:

| Variable | Default | Purpose |
|----------|---------|---------|
| `EMBED_SERVER_URL` | `http://127.0.0.1:8000/v1/embeddings` | embedding endpoint |
| `RERANKER_URL` | `http://127.0.0.1:8001/v1/rerank` | reranker (optional) |
| `RERANK_BY_DEFAULT` | off | `1` makes `rerank` default to true in every tool |
| `MEMORY_SERVICE_PORT` | `8767` | memory daemon port (read by both the daemon and the MCP server) |
| `DOCS_DB_PATH` | `./data/docs.db` | docs corpus DB |
| `DOCS_VECTOR_DIR` | `./data/docs_vectors` | docs vector store |
| `SQLITE_READ_ONLY` | off | `1` opens every database read-only and refuses `write=true` |
| `DOCS_LOW_RERANK` | `0.5` | reranked `docs_hybrid`: a best score below this adds a low-confidence note |
| `DOCS_SOURCE_DIR` | `./corpus` | folder that `ingest_docs.py` indexes |

To run the models on a different machine, point `EMBED_SERVER_URL` /
`RERANKER_URL` at that host. The tools do not care where the servers live.

## How the docs index works

- **Chunks** follow the document: headings, paragraphs, tables and code blocks
  are kept whole where they fit, up to 512 tokens, without overlap. Each chunk
  knows its heading path. Code, config and JSON files are cut at line ends.
- **Small files**: a markdown or text file under 400 bytes is indexed only if it
  has at least three words of three or more letters outside its heading lines
  (a link counts as its text), so a page that is only a title stays out. Any
  other file is indexed unless it is empty.
- **Keyword search** is FTS5 with stemming over the chunk text, its heading path
  and the file's folder and name; the last two count three times as much. In a
  large corpus, query words that occur in more than a tenth of all chunks are
  left out.
- **Vectors** are stored once per distinct chunk text as float16 on disk, with
  their sign bits in RAM. A search ranks every chunk by Hamming distance on the
  sign bits and rescores the best 1,000 against the real vectors, so 4 million
  chunks need 1.3 GB of RAM instead of 21 GB.
- **`docs_hybrid`** runs both searches and fuses them with RRF, both lists counted
  equally. With `rerank=true` the reranker reads 20 keyword and 10 vector
  candidates instead, each with its source and heading path in front of the whole
  chunk, and its order is the result.
- **Quoted phrases**: `docs_search` treats a `"quoted phrase"` as required and
  returns only chunks that hold those words in that order (matched by stem);
  `total_matches` says how many there are. `docs_hybrid` only prefers such
  chunks: they lead its keyword list, and nothing is dropped for lacking the
  phrase. In a large corpus, a required phrase found in more than a tenth of
  all chunks (`"of the"`) is not ranked: chunks that also hold another query
  word come first, and a `note` says so.
- **When a part fails** (no embedding server, no reranker), `docs_hybrid` still
  answers from what is left and names the failed part in a `degraded` field.
- **Folders**: every docs search takes `path_prefix` and then searches only the
  documents whose path starts with it, written as paths appear in results
  (`notes/2024`; `/` or `\`, any case). It is a plain string prefix: end it with
  a slash to stop at a folder name. A prefix that no path has is an error that
  lists the folders where the paths stop matching.
- **Literal phrases**: stemming lets `"filter_complex"` match "filtered
  complex". With `exact: true`, `docs_search` keeps only chunks that hold every
  quoted phrase as written (any case, whole words, any spacing, in the text or
  the heading path; a query without quotes is one phrase) and reports
  `literal_matches` next to `total_matches`. It reads the first 10,000 chunks
  that match by stem (`DOCS_EXACT_SCAN`); past that the count ends in `+` and
  the results come in index order.
- **Counts and batches**: `docs_search` with `limit: 0` returns only
  `total_matches` and the best match's path. `terms` (a list of up to 50, no
  `sql`) returns one row per term with its count and top path, so checking
  which of many names the corpus holds takes one call. `exact` and the filters
  apply to both.
- **Low confidence**: when `docs_hybrid` reranks and the best `rerank_score`
  is below 0.5 (`DOCS_LOW_RERANK`), a `note` says the corpus may hold nothing
  on the question. It is a hint: the results are unchanged, and off-topic
  look-alikes can score higher. 0.5 suits bge-reranker-v2-m3 (on a labelled
  set it flagged 13 of 21 questions the corpus could not answer and none of
  the 33 it could); another reranker needs its own value.
- **Results** carry `chunk_id` and `chunk_idx`, so `docs_context` can open the
  chunks around a hit. `docs_hybrid` also says which search found each result
  (`found_by`) and gives its `similarity` (when the vector search found it) and
  its `rerank_score` (when reranked). When `threshold` removes every vector
  hit, a `note` gives the best similarity reached. `docs_stats` lists
  the sources and doc types of the index; a `source` or `doc_type` filter that
  no document has is an error that lists the valid values. `docs_search` shows
  a long chunk as a 1,000-character preview, cut from its start or from just
  before a required phrase that lies further in.
- **Copies**: two `docs_hybrid` candidates from different files that hold the
  same text count as one result, and the kept one lists the other paths in
  `also_in`. "The same text" means vectors at 0.97 or closer with four fifths
  of the wording shared. For a second copy of a file, whose chunk boundaries
  drift, 0.80 and half are enough; a second copy is a file with the same name
  and either the same top heading or a name that is a title of its own (20
  characters or more, with spaces), unlike `index` or `README`.
- **Hide-list (optional)**: a `hidden_rows.npy` beside the vector store names
  vector rows that every search leaves out unless `include_hidden` is set. It
  is meant for chunks that match well and say nothing, such as reference
  lists. The `hidden_rows.json` next to it holds `rows` (how many),
  `store_rows`, `fingerprint` (SHA-1 of the first MiB of `vectors.f16`) and a
  `label` used in messages. Without the two files nothing is hidden.

## Reranking

Reranking is optional and off by default. Every search works without it and
falls back to the fused order if the reranker is not running. To enable it,
start the reranker (`scripts/start_reranker`) and pass `rerank=true` on a call,
or set `RERANK_BY_DEFAULT=1` to make it the default.
If you have the VRAM, do: on our labelled set it put clearly more of the answering
text at the top of the results (see [`benchmark.md`](benchmark.md)).

## Upgrading from 0.3

Nothing has to be rebuilt. With reranking on, `docs_hybrid` can now add a
"Low confidence" sentence to its `note`; set `DOCS_LOW_RERANK=-1000` to turn it
off. Results without the new options are unchanged.

## Upgrading from 0.2

Nothing has to be rebuilt. On the next `python scripts/ingest_docs.py`, markdown
and text files under 400 bytes that hold only a title leave the index and are
listed as removed. If they are more than 5% of your documents, the sync stops and
asks you to run it again with `--force`. After that, `python scripts/compact_docs.py`
drops the vectors those files and any replaced texts left behind.

## Upgrading from 0.1

0.2 cuts and embeds text differently, so a 0.1 index cannot be carried over:

1. Restart the embedding server with the current start script. It now runs
   `--pooling last`; 0.1 used mean pooling, and vectors from the two do not mix.
2. Delete `data/docs.db` and `data/embed_cache/`, then run quickstart steps 5 to 7.
3. Stop the memory daemon, run `python scripts/reembed_memory.py`, and start it
   again. Your notes stay as they are; only their vectors are replaced.

The knowledge graph tool (`kg`) and the graph part of `retrieve` are gone in
0.2. `data/knowledge_graph.jsonl` is no longer read.

## Notes

- The docs corpus and memory store are built from your own data. A fresh clone
  starts empty.
- Index-time and query-time embeddings must come from the same model, served the
  same way. If you switch embedding models or quantization, re-embed.
- The memory tool is a small TCP daemon (`scripts/start_memory`); the docs tools
  run in-process inside the MCP server.

## Benchmarks

The design choices here are backed by measurements: a labelled docs evaluation
(592 queries over 4 million chunks), recall suites, a fusion A/B, reranker and
embedding model bake-offs, and latency profiles. See [`benchmark.md`](benchmark.md).
Short version for the docs pipeline, against 0.1 with its search bugs already
fixed: the source document comes back first for 81% of questions instead of 67%,
and the share of the answering text inside the first 4,000 returned characters
rose from 52% to 84%.

## License

MIT. See `LICENSE`.
