# Models

hybrid-recall needs one model (embeddings) and, optionally, a second (reranker).
Both are served locally over HTTP by `llama-server` from
[llama.cpp](https://github.com/ggml-org/llama.cpp). Nothing is bundled - download
the GGUF files into this folder.

The whole stack talks to these over OpenAI-compatible HTTP, so you can point it at
any server (local or remote) via the `EMBED_SERVER_URL` / `RERANKER_URL` environment
variables.

## 1. Embedding model (required)

**Qwen3-Embedding-4B**, Q8_0 GGUF (~4.7 GB), 2560-dimensional, L2-normalized.

Download into this folder as `Qwen3-Embedding-4B-Q8_0.gguf`, e.g.:

```bash
huggingface-cli download Qwen/Qwen3-Embedding-4B-GGUF \
  Qwen3-Embedding-4B-Q8_0.gguf --local-dir ./models
```

Then start it (serves `http://127.0.0.1:8000`):

```bash
scripts/start_embeddings.sh        # Windows: scripts\start_embeddings.bat
```

Key flags (baked into the start script):
- `--embedding --pooling last` - **last-token pooling is required.** Qwen3-Embedding is
  trained to put the meaning of a text into its final end-of-text token. hybrid-recall's
  query instruction and similarity thresholds assume that, and vectors made with mean
  pooling (the 0.1 default) do not mix with it. `scripts/embed_docs.py` checks the server
  before it writes anything.
- `-ub 5120` - the physical micro-batch is the hard ceiling on a single input.
  It must be **>= `EMBED_MAX_TOKENS`** (default 4500) or the server returns
  `HTTP 500 "input too large"`. If you lower `-ub` for VRAM, lower
  `EMBED_MAX_TOKENS` to match.
- `-ngl 99` - full GPU offload. On CPU-only, use `-ngl 0` (slow).

You can use a smaller quant (Q6_K, Q5_K_M, Q4_K_M) to save VRAM; retrieval quality
degrades gracefully. **Whatever model you index with, you must also query with** -
the corpus vectors and the query vector have to come from the same model.

## 2. Reranker (optional, off by default)

**bge-reranker-v2-m3**, a cross-encoder. hybrid-recall runs fine without it;
reranking is opt-in per call (`rerank=true`) and every search degrades gracefully
to bi-encoder order when the reranker isn't running.

Download a GGUF (e.g. `bge-reranker-v2-m3-Q8_0.gguf`) into this folder, then:

```bash
scripts/start_reranker.sh          # Windows: scripts\start_reranker.bat
```

## API contract

Any server placed behind these URLs must speak:

**Embeddings** - `POST /v1/embeddings`
```
request:  {"input": "text" | ["text", ...], "model": "qwen"}
response: {"data": [{"embedding": [<2560 floats>], "index": 0}, ...]}
```
Vectors must be L2-normalized server-side (do not renormalize client-side). Stored texts are
sent as they are; search queries are sent with the instruction prefix
`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:`
in front (`QUERY_INSTRUCTION` in `tools/memory/qwen_client.py`). The server has to end every
input with the model's end-of-text token; `llama-server` does this for the official GGUF.

**Rerank** - `POST /v1/rerank`
```
request:  {"model": "reranker", "query": "text", "documents": ["text", ...]}
response: {"results": [{"index": 0, "relevance_score": <logit>}, ...]}
```
Scores are raw logits - sort descending, do not apply softmax.
