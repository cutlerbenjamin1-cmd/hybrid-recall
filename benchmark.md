# Benchmarks

These numbers come from developing the retrieval stack that `hybrid-recall`
packages. The pipeline here is the same one that produced them (Qwen3-Embedding-4B
bi-encoder + SQLite FTS5 + Reciprocal Rank Fusion + optional BGE cross-encoder
reranker); only the corpus differs. They are recorded here so the design choices
are defensible rather than folklore, and so you have a reference for what "working"
looks like before you tune your own instance.

Everything below is honest about its limits. The labeled recall suite is small
(32 hand-written queries) and runs against a personal memory store, not a giant
public IR benchmark. Read the caveats in each section before quoting a number.

Sections 1 to 7 date from the 0.1 design and were measured on that memory store
(which then also held a knowledge graph; that tool was removed in 0.2). Section 8
covers the docs pipeline as rebuilt for 0.2, measured on a labelled set of its own.

## TL;DR

- **0.2 docs pipeline** (section 8; 592 labelled queries over 4.16 million chunks):
  against 0.1 with its search bugs fixed, the source document is ranked first for
  **81% of questions instead of 67%**, and the share of the answering text inside the
  first 4,000 returned characters went **from 0.52 to 0.84**. The gain comes from
  structure-aware chunks, a tuned keyword index, last-token pooling, and from what
  is handed to the reranker.
- Switching memory/KG retrieval from deterministic hash embeddings to the
  Qwen3-4B bi-encoder plus a BGE cross-encoder reranker moved overall **MRR from
  0.36 to 0.77 (+114%)** on the same 32-query suite. Literal-title recall@1 went
  to a perfect 1.00.
- A 10-strategy fusion/gating sweep showed **plain cross-encoder reranking beats
  every "smart" fusion scheme** we tried (RRF blends, bi-top-1 protection, score
  blending). The reranker is opt-in per call; when it is off, results fall back to
  bi-encoder + RRF order.
- Reranker selection was a real bake-off: **BGE-reranker-v2-m3** won on
  quality-per-VRAM. A later rerun found the **Ettin** cross-encoder family matches
  it at a fraction of the size (ettin-68m: same MRR, 8x fewer params, 4x faster).
- Embedding selection was also a bake-off: **Qwen3-Embedding-4B** won outright;
  the best complementary second model added only ~3% and was not worth 2x cost.
- **Q4_K_M vs Q8_0** for the embedding model: rankings identical, ~1-2% similarity
  difference. Use the smaller quant unless you have VRAM to spare.

## Methodology and caveats

- **Recall suite:** 32 hand-written `(query, expected_key)` pairs over a
  ~1,300-record memory store, split into four difficulty bands:
  - **L1 literal** (12): the query is a phrase from the target's title.
  - **L2 paraphrase** (10): same content, different words.
  - **L3 conceptual** (7): same topic, zero shared vocabulary.
  - **L4 inferential** (3): requires generalization.
  Queries were written from key names and first-line snippets, not from document
  bodies, to avoid unconsciously rigging the test toward the embedding.
- **Metrics:** Recall@k (was the target in the top k), MRR (mean reciprocal rank
  of the first hit). The reranker bake-off additionally used graded relevance
  (0-3) with NDCG@k and P@1.
- **What this does and does not tell you:** the labeled suite of sections 1 to 7
  measures the memory semantic path. Do not read the memory numbers as a docs-corpus
  recall guarantee; the docs pipeline has its own labelled evaluation in section 8.
- **Small-n honesty:** with n=32, MRR differences under ~0.03 are noise. Where a
  result is inside that band, it is called out.
- **Gold-label noise:** some "failures" are label problems, not retrieval
  problems. Example: a query whose labeled target was `code:gguf-conversion`
  returned `learn:gguf-format` at rank 1 (similarity 0.85), arguably a better
  answer. True quality is probably a bit higher than the scores suggest.
- **Hardware** (matters for latency, not for recall): reranker bake-off ran on a
  GTX 750 Ti (2GB); production embed + rerank ran on a GTX 1080 Ti (11GB); the
  Ettin rerun and bulk re-embedding ran on an RTX 3090 (24GB). Latencies are warm
  unless noted. fp16 roughly halves the reranker latencies quoted at fp32.

## 1. Recall: why semantic + reranking

The original memory/KG store used 2048-d deterministic hash embeddings (a
TF-IDF-style feature-hashing scheme). They are fast and need no model, but they
cannot associate anything that is not present in surface form. The benchmark made
that ceiling concrete.

**Hash embeddings, baseline (32 queries):**

| band | n | R@1 | R@5 | R@10 | R@20 | MRR |
|------|---|-----|-----|------|------|-----|
| L1 literal      | 12 | 0.58 | 0.75 | 0.92 | 1.00 | 0.67 |
| L2 paraphrase   | 10 | 0.10 | 0.40 | 0.60 | 0.80 | 0.22 |
| L3 conceptual   | 7  | 0.14 | 0.14 | 0.14 | 0.14 | 0.15 |
| L4 inferential  | 3  | 0.00 | 0.00 | 0.33 | 0.33 | 0.06 |
| **ALL**         | 32 | **0.28** | 0.44 | 0.59 | 0.69 | **0.36** |

Two failure modes dominated: long documents with repeated tokens drowned out
short focused ones (no BM25-style length normalization), and anything needing
semantic generalization (L3/L4) scored near zero. A BM25L length-normalization
prototype lifted overall MRR to 0.44 and doubled L2 paraphrase recall, but L4
stayed at 0.06. Tuning a bag-of-hashes cannot buy generalization.

**Hash vs Qwen3-4B bi-encoder vs bi-encoder + BGE reranker** (same suite, R@1 by
band; final column is overall MRR):

| band | hash R@1 | Qwen bi R@1 | Qwen + rerank R@1 |
|------|----------|-------------|-------------------|
| L1 literal     | 0.58 | 0.33 | **1.00** |
| L2 paraphrase  | 0.10 | 0.60 | **0.80** |
| L3 conceptual  | 0.14 | 0.43 | **0.43** |
| L4 inferential | 0.00 | 0.33 | **0.33** |
| **ALL MRR**    | 0.36 | 0.55 | **0.77** |

**Hash to Qwen+rerank: MRR 0.36 to 0.77 (+114%).** The reranker's biggest job is
L1/L2: the bi-encoder alone actually *regresses* literal-title recall (0.58 to
0.33) because a longer, topically-adjacent record can sit closer in vector space
than the exact short target; the cross-encoder, which reads the actual
query-document pair, fixes it (to 1.00). L3/L4 are unchanged by reranking because
those targets have to be *in* the candidate set first, which is the bi-encoder's
job, not the reranker's.

## 2. Fusion and gating: plain reranking wins

Before settling on "rerank the bi-encoder top-k," we A/B tested 10 ways to combine
bi-encoder scores with the reranker. Overall R@1 and MRR:

| strategy | ALL R@1 | ALL MRR |
|----------|---------|---------|
| bi-encoder only            | 0.44 | 0.55 |
| **rerank only (shipped)**  | **0.75** | **0.77** |
| RRF (k=60)                 | 0.50 | 0.64 |
| RRF (k=10)                 | 0.56 | 0.69 |
| preserve bi-top-1 (0.60)   | 0.62 | 0.71 |
| blend (alpha=0.3)          | 0.66 | 0.73 |
| blend (alpha=0.5)          | 0.62 | 0.71 |
| blend (alpha=0.7)          | 0.53 | 0.64 |

Every "smart" strategy underperformed plain reranking. The reason is
counterintuitive: protecting the bi-encoder's top-1 also protects its *mistakes*.
The only blend that improved the hard L3 band (alpha=0.5: L3 R@1 0.43 to 0.57)
paid for it by tanking L1 (1.00 to 0.58), for a net MRR loss. The two L3
regressions under pure reranking are the unavoidable tax for fixing 8 of 12 L1
queries where the bi-encoder was badly wrong.

The lesson stuck: **do not add gating heuristics without A/B testing them.** Every
intuition here was wrong. RRF is still used to fuse *sources* (docs + memory, and
FTS5 + semantic within docs when the reranker is off) where it belongs; it just is not a substitute for
a cross-encoder on a single ranked list. RRF constant is `k=60`.

## 3. Reranker model selection

**Bake-off (16 graded queries, 0-3 relevance, hard negatives, on the 750 Ti):**

| model | NDCG@3 | P@1 | MRR | latency | notes |
|-------|--------|-----|-----|---------|-------|
| **BGE-reranker-v2-m3 Q4** | **0.942** | **0.938** | **1.000** | **476-536ms** | winner, 450 MiB VRAM |
| BGE-reranker-v2-m3 Q8     | 0.942 | 0.938 | 1.000 | 477ms | same quality, more VRAM |
| Qwen3-Reranker-4B Q4 (CPU)| 0.945 | 0.938 | -     | 1867ms | marginally better, 4x slower on CPU |
| mxbai-rerank-large (CPU)  | 0.926 | -     | -     | 2747ms | slower and worse |
| Jina-reranker-v3 Q4       | 0.603 | 0.667 | -     | 595ms  | weak |
| Qwen3-Reranker-0.6B Q4    | 0.575 | 0.500 | -     | ~400ms | too small (ranked "asyncio" #1 for a flash-attention query) |

BGE-reranker-v2-m3 Q4 won on quality-per-VRAM. Qwen3-Reranker-4B was 0.003 NDCG
better but only via CPU inference at 4x the latency. Q4 vs Q8 for BGE was a wash on
quality, so Q4 wins on footprint. Sub-0.6B rerankers were pattern-matchers that
failed on anything subtle.

**Known limitation:** cross-encoders here still mishandle negation ("without GPU"
can rank GPU-heavy docs high). Query rewriting is the mitigation, not the reranker.

**Ettin rerun (32-query memory suite, frozen bi-encoder top-20 so every model
scores identical inputs; RTX 3090, fp32):**

The bi-encoder top-20 sets the ceiling: 4 of 32 gold targets fall outside it, so
**no reranker can exceed R@1 = 0.875**. Bi-only baseline was R@1 0.44 / MRR 0.571.

| model | params | VRAM | median latency (20 docs) | R@1 | R@5 | MRR |
|-------|--------|------|--------------------------|-----|-----|-----|
| bge-reranker-v2-m3 | 568M | 2717 MB | 293ms | 0.688 | 0.719 | 0.709 |
| ettin-17m  | 17M   | 2455 MB | **19ms**  | 0.562 | 0.719 | 0.650 |
| ettin-32m  | 32M   | 2627 MB | 31ms  | 0.656 | 0.719 | 0.700 |
| **ettin-68m**  | 68M   | 2951 MB | 69ms  | 0.656 | 0.781 | **0.705** |
| ettin-150m | 149M  | 3665 MB | 136ms | 0.625 | 0.750 | 0.685 |
| **ettin-400m** | 395M  | 5487 MB | 337ms | 0.656 | 0.781 | **0.717** |
| ettin-1b   | 1028M | 9903 MB | 798ms | 0.625 | 0.813 | 0.697 |

Takeaways: **ettin-68m** matches BGE's MRR (0.705 vs 0.709) and beats its R@5, at
8x fewer parameters and 4x lower latency on the same GPU. **ettin-400m** is the
quality pick (MRR 0.717, and the only model to lift the hard L3 band). **ettin-1b
is a trap**: worse MRR than the 400m *and* BGE, at 2.7x the latency and 10 GB VRAM.
Bigger is not better here. With n=32 the MRR spread (0.685-0.717) is within noise;
the real, large, reproducible signal is the **efficiency** win, not a quality
difference. BGE-reranker-v2-m3 remains the shipped default because it is the most
common and easiest to serve; Ettin is a documented upgrade path if you want to
reclaim VRAM or latency.

## 4. Embedding model selection

**Shootout (52 test cases, 8 categories: hard negatives, synonyms, negation,
jargon, cross-domain, subtle technical, long-tail, typos; 10 models):**

| model | accuracy | notes |
|-------|----------|-------|
| **Qwen3-Embedding-4B Q8** | **87.5%** | best overall (shipped) |
| mxbai-embed-large  | 84.4% | best complement, but only +3.1% lift |
| Arctic (academic)  | 65.6% | broke on 8 cases |
| Nomic v2 MoE       | 50.0% | coin flip |
| Jina v4            | 18.8% | code-biased, weak for general text |
| Nemotron / DeepSeek| 6.2%  | broken (collapsed embeddings, near-zero margins) |

The exercise was specifically hunting for a *complementary* second embedder to
catch Qwen's blind spots via fusion. The best candidate added ~3%, which did not
justify doubling inference, storage, and complexity. **Qwen3-Embedding-4B solo is
the pick.** For context, Qwen3-Embedding-8B is #1 on the MTEB multilingual
leaderboard and the 4B sits just behind it, both Apache-2.0, both 2560-d, 32K
context.

The bi-encoder and reranker are deliberately from different lineages: Qwen3
(Alibaba, heavy multilingual training) as the recall stage, BGE-reranker-v2-m3
(trained on English retrieval benchmarks like MS MARCO / BEIR) as the precision
stage. Different training distributions means different blind spots, so the two
stages tend to cover each other's edge cases rather than share them.

## 5. Quantization: Q4 vs Q8

**Qwen3-Embedding (0.6B variant, 640K doc chunks + 4K conversation chunks, 10
queries):**

| aspect | Q4_K_M | Q8_0 |
|--------|--------|------|
| VRAM (weights) | ~396 MB | ~639 MB |
| avg similarity | baseline | +1-2% |
| result ranking | identical | identical |
| determinism    | exact | exact |

Across all 10 queries the top results and their order were identical; Q8 only
nudged the absolute similarity scores up 1-2%. Verdict: **Q4_K_M** saves ~240 MB
for no ranking change. Embeddings are fully deterministic (same input, same
vector), which is what makes a cached mmap index safe. The shipped default targets
the 4B at Q8_0 for maximum quality, but Q4/Q5/Q6 degrade gracefully; whatever quant
you index with, you must also query with.

## 6. Why hash embeddings were dropped from docs (kept for nothing)

An earlier analysis compared FTS5, hash, and Qwen embeddings for document search:

| method | exact match | typo tolerance | storage |
|--------|-------------|----------------|---------|
| FTS5 (BM25) | excellent | none | index only |
| hash        | worse than FTS5 | unreliable (~40%) | 4.4 GB |
| Qwen        | strong (semantic) | via semantics | 3.5 GB |

Hash and Qwen results had near-zero overlap, so RRF-fusing them gave no lift (RRF
rewards agreement). FTS5 already beat hash at exact matching. So the docs stack is
**FTS5 (keyword) + Qwen (semantic), fused with RRF**, and
hash embeddings were dropped entirely rather than carried as dead weight.

## 7. Latency profile

Warm, production pipeline (Qwen3-4B embed on GTX 1080 Ti, BGE rerank on same):

| operation | latency |
|-----------|---------|
| embed one query          | ~60 ms (single), ~52 ms/doc batched |
| bi-encoder top-20 over ~1,300 records | ~25 ms |
| BGE rerank 20 docs       | ~550 ms |
| end-to-end memory search + rerank | < 700 ms |
| hash bi-encoder scan (for comparison) | sub-1 ms/query |

Reranking is the dominant cost, which is exactly why it is opt-in per call rather
than always-on. The first docs query after startup also pays a one-time cost to read
the sign bits of the vector store into RAM (1.3 GB for 4 million chunks, a blink for
a small corpus); every query after that is warm.

## 8. The 0.2 docs pipeline

The docs pipeline was rebuilt for 0.2 against a labelled evaluation of its own, on
the corpus this project grew up with.

- **Corpus:** 214,000 markdown and text files (5.8 GB), 4.16 million chunks, 4.04
  million distinct chunk texts.
- **Queries:** 592, each tied to the document it was written from; 504 of them also
  to the exact passages that answer it. Every query exists as a question and as a
  rewording of it in other words.
- **Measures:** is the source document ranked first; is it in the top 10; and what
  share of all answer passages lies inside the first 4,000 (or 8,000) characters a
  search returns. The last one is what matters to an LLM caller: it is the text that
  actually reaches the context window.
- **Setup:** `docs_hybrid`, 10 results, reranker on (BGE-reranker-v2-m3). Intervals
  are 95% paired bootstrap intervals over queries.
- **Read the differences, not the levels.** The queries were written from the
  documents, which flatters every row, and this is one corpus of technical
  documentation. The search code measured is the 0.2 pipeline as first built;
  later query-time changes in this release (near-identical results merged into
  `also_in`, quoted phrases preferred) were not re-measured, and the default for
  `rerank` differs (off in this package).

### Old against new

377 of the queries have their document in both indexes (the 0.1 index was older and
lacks the newer files).

| pipeline | source first | in top 10 | answers in first 4,000 chars |
|----------|--------------|-----------|------------------------------|
| questions: 0.1 as released              | 0.538 | 0.782 | 0.215 |
| questions: 0.1 with its search bugs fixed | 0.674 | 0.886 | 0.523 |
| **questions: 0.2**                      | **0.812** | **0.976** | **0.842** |
| reworded: 0.1 with its search bugs fixed  | 0.607 | 0.822 | 0.422 |
| **reworded: 0.2**                       | **0.711** | **0.947** | **0.775** |

The bugs in 0.1 were real ones: a query containing `?`, `,`, `;` or `!` made the
keyword search fail, so question-shaped queries ran on vectors alone; results were
cut to 1,000 characters; and fusion kept one chunk per document, which by itself
cost 0.21 to 0.24 of the answer text.

### Where the gain comes from

Measured one change at a time, as the share of answer text inside the first 1,000
returned tokens (questions / reworded queries):

| change | effect |
|--------|--------|
| keyword index over body + heading path + source label, stemmed, weighted 1/3/3 (whole corpus) | +0.062 / +0.057 over plain FTS5 |
| reranker on top of keyword search (whole corpus, 20 candidates) | 0.747 to 0.836 / 0.591 to 0.700 |
| reranker reads the whole chunk instead of its first 1,000 characters | +0.127 |
| reranker input starts with source label and heading path | +0.023 / +0.058 |
| last-token pooling with a query instruction instead of mean pooling (vector search alone, 153,000 chunks) | 0.568 to 0.750 / 0.506 to 0.714 |

The new chunks and keyword index with the reranker, and no vectors at all, already
reach 0.814 / 0.971 / 0.836 on the 377 questions above. Vectors earn their place on
reworded queries, where the words of the query are not in the document.

Things that did **not** help after reranking, and are therefore not in the pipeline:
chunk overlap, returning neighbouring chunks, putting the heading path into the
embedded text, and 1,024-token chunks. 256-token chunks were 0.015 to 0.024 better
than 512 but need 1.6 to 1.7 times the vectors; 512 was the choice.

### What is handed to the reranker

All 592 queries on the whole index. The pool is what the reranker reads; it returns
the best 10.

| pool | source first | in top 10 | answers in 4,000 chars | in 8,000 chars |
|------|--------------|-----------|------------------------|----------------|
| questions: keyword top 20           | 0.821 | 0.970 | 0.830 | 0.874 |
| questions: 10 keyword + 10 vector   | 0.826 | 0.980 | 0.844 | 0.890 |
| **questions: 20 keyword + 10 vector** | 0.828 | 0.980 | 0.851 | 0.894 |
| questions: 30 keyword + 10 vector   | 0.826 | 0.978 | 0.849 | 0.897 |
| questions: keyword top 40           | 0.824 | 0.970 | 0.841 | 0.890 |
| reworded: keyword top 20            | 0.706 | 0.917 | 0.731 | 0.781 |
| reworded: 10 keyword + 10 vector    | 0.735 | 0.956 | 0.771 | 0.829 |
| **reworded: 20 keyword + 10 vector**  | 0.733 | 0.956 | 0.772 | 0.835 |
| reworded: 30 keyword + 10 vector    | 0.730 | 0.959 | 0.771 | 0.830 |
| reworded: keyword top 40            | 0.716 | 0.932 | 0.754 | 0.807 |

20 keyword + 10 vector against keyword top 20, per query: on reworded queries source
first +0.027 (+0.012 to +0.042), in top 10 +0.039 (+0.022 to +0.057), answers in
4,000 characters +0.047 (+0.027 to +0.068). On questions the top-10 and answer-text
gains are small but real (+0.010 and +0.019); source-first is not distinguishable
(+0.007, -0.003 to +0.017). A pool of 40 is no better than 30 on any measure.

The trap this table came out of: the first version cut the **RRF-fused** list to the
pool size. With the keyword list weighted 2 and `k = 60`, a keyword hit at rank r
scores 2/(60+r), which beats the best vector-only hit (1/61) for every r up to 61.
No vector-only chunk ever reached the reranker, and "hybrid" was keyword search with
extra steps. When a reranker follows, the fusion score only decides who gets
reranked, so the pool is now filled by quota and the reranker does the ordering.

### Without the reranker

This package leaves the reranker off unless a call asks for it, so the same 592
queries were run that way too (whole index, 10 results).

| search | source first | in top 10 | answers in 4,000 chars | in 8,000 chars |
|--------|--------------|-----------|------------------------|----------------|
| questions: keyword only          | 0.748 | 0.948 | 0.744 | 0.824 |
| questions: vectors only          | 0.659 | 0.927 | 0.647 | 0.733 |
| **questions: fused (shipped)**   | 0.742 | 0.971 | 0.760 | 0.839 |
| questions: with the reranker     | 0.828 | 0.980 | 0.851 | 0.894 |
| reworded: keyword only           | 0.598 | 0.877 | 0.583 | 0.684 |
| reworded: vectors only           | 0.601 | 0.902 | 0.579 | 0.676 |
| **reworded: fused (shipped)**    | 0.655 | 0.931 | 0.660 | 0.765 |
| reworded: with the reranker      | 0.733 | 0.956 | 0.772 | 0.835 |

Fusion is plain RRF (`k = 60`) over the top 20 of each list with both lists counted
equally. Counting the keyword list double was tried and was never better; it lost
reworded queries: in top 10 -0.032 (-0.049 to -0.017), answers in
8,000 characters -0.027 (-0.047 to -0.008). Going deeper than 20 per list or
interleaving the two lists did not help either. On reworded queries fusion beats
keyword search alone by +0.057 source-first and +0.073 answer text; on questions it
only adds +0.024 to the top-10 rate. The reranker then adds another 8 points of
source-first and 9 to 11 points of answer text on both forms, which is the case for
turning it on.

### Vector store

On 153,000 vectors: float16 gives the same rankings as float32. Ranking by Hamming
distance on the sign bits alone and keeping 100 candidates always contained the
exact top 10; the shipped shortlist is 1,000, rescored against the float16 vectors.
Cutting dimensions without rescoring lost 10 to 25% and is not used.

### Memory after the pooling change

Memory search shares the embedding server, so it moved to last-token pooling too.
From 1,040 past searches that were followed by opening one specific entry, vector
search alone now puts that entry in its top 10 for 52.3% instead of 39.6% (+0.127,
+0.099 to +0.156).

### Latency at this size

`docs_hybrid` with the reranker reading 30 whole chunks, 4.16 million chunks,
embedding server and reranker on a GTX 1080 Ti: median 2.5 to 3.0 s, 90th percentile
3.1 to 3.9 s. Almost all of it is the reranker.

## Reproducing this

The exact bench scripts are not shipped (they were tied to a private corpus and
label set), but the method is simple to rebuild:

1. Write 20-40 `(query, expected_key_or_path)` pairs over your own data. Spread
   them across literal / paraphrase / conceptual / inferential difficulty so you
   can see where the pipeline breaks, not just an average.
2. Score Recall@1/5/10 and MRR for: bi-encoder only, then bi-encoder + rerank
   (`rerank=true`). The gap is your reranker's value on *your* data.
3. Freeze the bi-encoder candidate set and score different reranker models on the
   identical inputs, so you are comparing rerankers and not retrieval noise.
4. Watch the ceiling: any gold target outside the bi-encoder top-k is unreachable
   by reranking. If recall is your problem, fix retrieval (embedding model, k,
   chunking), not the reranker.
