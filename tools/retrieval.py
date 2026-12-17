"""
Unified Retrieval Tool

Combines Memory and Docs search with reciprocal rank fusion.

Usage:
    result = await retrieve(
        query="transformer inference optimization",
        sources=["docs", "memory"],
        limit=10
    )
"""

import asyncio
import httpx
from typing import Dict, List, Any, Optional

# Internal imports - use actual module paths
from tools.sqlite import docs_search, docs_semantic_search
from tools.memory.ops import mem_search

# Configuration
MAX_RESULTS_PER_SOURCE = 20  # Before fusion
DEFAULT_FINAL_LIMIT = 10

# Reranker configuration (RERANKER_URL imported from tools.config; localhost default, env-overridable)
RERANKER_TIMEOUT = 30  # seconds
DEFAULT_RERANK_TOP_N = 20  # Candidates to fetch before reranking

# Import shared RAG config (thresholds, anti-magnet, RRF constants)
from tools.config import (
    RRF_K,
    RERANKER_URL,
    RERANK_BY_DEFAULT,
    SEMANTIC_THRESHOLD,
    MAGNET_PATH_PATTERNS,
    MAGNET_ALLOW_TRIGGERS,
    MAGNET_PENALTY,
    LEXICAL_GATE_MIN_RESULTS,
    LEXICAL_GATE_BOOSTED_THRESHOLD,
    query_has_magnet_triggers as _query_has_magnet_triggers,
    is_magnet_path as _is_magnet_path,
)


async def _fetch_docs_fts5(
    query: str,
    doc_type: str = None,
    doc_source: str = None,
    limit: int = MAX_RESULTS_PER_SOURCE
) -> List[Dict]:
    """Fetch from docs via FTS5."""
    result = await docs_search(
        query=query,
        doc_type=doc_type,
        source=doc_source,
        limit=limit
    )
    
    if not result.get("success"):
        return []
    
    return [
        {
            "source": "docs_fts5",
            "id": f"fts:{r.get('path')}",
            "title": r.get("title"),
            "content": r.get("content", "")[:500],
            "score": abs(r.get("score", 0)),  # FTS5 scores are negative
            "metadata": {
                "path": r.get("path"),
                "doc_type": r.get("doc_type"),
                "doc_source": r.get("source"),
                "context": r.get("context")
            }
        }
        for r in result.get("results", [])
    ]


async def _fetch_docs_semantic(
    query: str,
    doc_type: str = None,
    doc_source: str = None,
    limit: int = MAX_RESULTS_PER_SOURCE,
    threshold: float = SEMANTIC_THRESHOLD
) -> List[Dict]:
    """Fetch from docs via semantic search."""
    result = await docs_semantic_search(
        query=query,
        doc_type=doc_type,
        source=doc_source,
        limit=limit,
        threshold=threshold
    )
    
    if not result.get("success"):
        return []
    
    return [
        {
            "source": "docs_semantic",
            "id": f"sem:{r.get('path')}",
            "title": r.get("title"),
            "content": r.get("content", "")[:500],
            "score": r.get("similarity", 0),
            "metadata": {
                "path": r.get("path"),
                "doc_type": r.get("doc_type"),
                "doc_source": r.get("source"),
                "similarity": r.get("similarity")
            }
        }
        for r in result.get("results", [])
    ]


async def _fetch_memory(query: str, limit: int = MAX_RESULTS_PER_SOURCE) -> List[Dict]:
    """Fetch from memory service."""
    try:
        # Use ops.mem_search which returns 'items' not 'results'
        result = await mem_search(query=query, top_k=limit, summary=False)
        
        if not result.get("success"):
            return []
        
        return [
            {
                "source": "memory",
                "id": f"mem:{r.get('key')}",
                "title": r.get("key"),
                "content": (r.get("text") or r.get("preview") or "")[:500],
                "score": r.get("similarity", 0),
                "metadata": {
                    "key": r.get("key"),
                    "similarity": r.get("similarity")
                }
            }
            for r in result.get("items", [])
        ]
    except Exception as e:
        return []


async def _rerank_results(
    query: str,
    results: List[Dict],
    top_n: int = DEFAULT_FINAL_LIMIT
) -> List[Dict]:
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
        # Use content, falling back to title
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
                # Reranker failed, return original order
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
        # Reranker unavailable, return original order
        return results[:top_n]


def _normalize_path(path: str) -> str:
    """
    Normalize document path for deduplication.
    
    Handles:
    - harvested/foo.md vs foo.md -> foo.md
    - harvested/deepwiki_repos/vllm.md vs deepwiki_repos/vllm.md -> deepwiki_repos/vllm.md
    - Windows backslashes vs forward slashes
    """
    if not path:
        return path
    
    # Normalize slashes
    path = path.replace("\\", "/")
    
    # Strip common prefixes that cause duplicates
    prefixes_to_strip = [
        "harvested/",
        "Resource Docs/harvested/",
        "Resources/harvested/",
    ]
    
    for prefix in prefixes_to_strip:
        if path.startswith(prefix):
            path = path[len(prefix):]
            break
    
    return path


def _reciprocal_rank_fusion(
    results_by_source: Dict[str, List[Dict]],
    limit: int,
    query: str = "",
    apply_magnet_filter: bool = True,
    apply_lexical_gate: bool = True
) -> List[Dict]:
    """
    Merge results using Reciprocal Rank Fusion (RRF).
    
    RRF score = sum(1 / (k + rank_i)) across all sources
    
    This handles different score scales across sources gracefully.
    Each document contributes only ONE RRF term per source (best rank wins).
    
    Anti-magnet policy: If query doesn't contain LLM/prompt triggers,
    penalize paths from known "magnet" sources that attract generic queries.
    
    Lexical gate: If FTS5 returns few results, filter out low-confidence
    semantic-only results to prevent drift.
    """
    # Check if magnet docs should be allowed for this query
    allow_magnets = not apply_magnet_filter or _query_has_magnet_triggers(query)
    
    # Score each unique result by normalized ID (strip source prefix for dedup)
    id_scores: Dict[str, float] = {}
    id_to_result: Dict[str, Dict] = {}
    id_is_magnet: Dict[str, bool] = {}  # Track magnet status
    id_source_contributed: Dict[str, set] = {}  # Track which sources already contributed
    
    for source, results in results_by_source.items():
        for rank, result in enumerate(results):
            result_id = result.get("id", "")
            if not result_id:
                continue
            
            # Normalize ID for deduplication (same doc from fts5 and semantic)
            # Extract path from id like "fts:path/to/doc" or "sem:path/to/doc"
            raw_path = result_id.split(":", 1)[-1] if ":" in result_id else result_id
            norm_id = _normalize_path(raw_path)
            
            # Check if this is a magnet path
            is_magnet = _is_magnet_path(norm_id)
            
            # Initialize tracking for this doc if first time seeing it
            if norm_id not in id_scores:
                id_scores[norm_id] = 0
                id_to_result[norm_id] = result.copy()
                id_to_result[norm_id]["contributing_sources"] = []
                id_is_magnet[norm_id] = is_magnet
                id_source_contributed[norm_id] = set()
            
            # FIXED: Only count ONE RRF contribution per source per doc
            # Multiple chunks from same doc in same source should not inflate score
            if source in id_source_contributed[norm_id]:
                continue  # Already counted this doc from this source
            
            # RRF contribution from this source (first/best rank only)
            rrf_score = 1.0 / (RRF_K + rank + 1)
            id_scores[norm_id] += rrf_score
            id_source_contributed[norm_id].add(source)
            
            # Track which sources contributed
            id_to_result[norm_id]["contributing_sources"].append(source)
            
            # Merge metadata from multiple sources
            if "all_scores" not in id_to_result[norm_id]:
                id_to_result[norm_id]["all_scores"] = {}
            id_to_result[norm_id]["all_scores"][source] = result.get("score", 0)
    
    # Apply magnet penalty if triggers not present
    if not allow_magnets:
        for norm_id in id_scores:
            if id_is_magnet.get(norm_id, False):
                id_scores[norm_id] *= MAGNET_PENALTY
                id_to_result[norm_id]["_magnet_penalized"] = True
    
    # Lexical gate: if FTS5 returned few results, filter low-confidence semantic-only docs
    weak_lexical = False
    lexical_gated = 0
    if apply_lexical_gate and "docs_fts5" in results_by_source:
        fts_count = len(results_by_source.get("docs_fts5", []))
        weak_lexical = fts_count < LEXICAL_GATE_MIN_RESULTS
        
        if weak_lexical:
            # Filter out semantic-only results below boosted threshold
            for norm_id in list(id_scores.keys()):
                sources_contributed = id_source_contributed.get(norm_id, set())
                # Only semantic, no FTS anchor
                if "docs_semantic" in sources_contributed and "docs_fts5" not in sources_contributed:
                    sem_score = id_to_result[norm_id].get("all_scores", {}).get("docs_semantic", 0)
                    if sem_score < LEXICAL_GATE_BOOSTED_THRESHOLD:
                        del id_scores[norm_id]
                        del id_to_result[norm_id]
                        lexical_gated += 1
    
    # Sort by RRF score
    sorted_ids = sorted(id_scores.keys(), key=lambda x: id_scores[x], reverse=True)
    
    # Build final results
    fused = []
    for norm_id in sorted_ids[:limit]:
        result = id_to_result[norm_id]
        result["rrf_score"] = round(id_scores[norm_id], 4)
        if weak_lexical:
            result["_weak_lexical"] = True
        fused.append(result)
    
    return fused


# Compact mode settings
COMPACT_CONTENT_LENGTH = 200  # chars for content snippets
FULL_CONTENT_LENGTH = 500  # chars for full mode


async def retrieve(
    query: str,
    sources: List[str] = None,
    limit: int = DEFAULT_FINAL_LIMIT,
    semantic_threshold: float = SEMANTIC_THRESHOLD,
    doc_type: str = None,
    doc_source: str = None,
    compact: bool = True,
    rerank: bool = RERANK_BY_DEFAULT,
    rerank_top_n: int = DEFAULT_RERANK_TOP_N
) -> Dict[str, Any]:
    """
    Unified retrieval across Memory and Docs.
    
    Features:
    - Parallel multi-source fetch
    - Reciprocal rank fusion for ranking
    - Optional cross-encoder reranking (BGE-reranker-v2-m3)
    - Source attribution in results
    - Compact mode for lower token cost (default)
    
    Args:
        query: Search query
        sources: Sources to search ["docs", "memory"] (default: both)
        limit: Max results after fusion (default: 10)
        semantic_threshold: Min similarity for semantic search (default: config.SEMANTIC_THRESHOLD)
        doc_type: Filter docs by type (markdown, json, code, etc.)
        doc_source: Filter docs by source (github, arxiv, devdocs, etc.)
        compact: Low token mode - shorter snippets (default: True)
        rerank: Use cross-encoder reranking for better relevance (default: RERANK_BY_DEFAULT, off unless set)
        rerank_top_n: Candidates to fetch before reranking (default: 20)
    
    Returns:
        {
            "success": True,
            "query": "original query",
            "results": [{source, title, content, metadata}, ...],
            "stats": {elapsed_sec, candidates, returned}
        }
    """
    import time
    start_time = time.time()
    
    if sources is None:
        sources = ["docs", "memory"]
    
    # Normalize sources
    sources = [s.lower() for s in sources]
    
    results = {
        "success": True,
        "query": query,
        "results": [],
        "stats": {}
    }
    
    # Step 1: Parallel fetch from all sources
    fetch_tasks = []
    source_names = []
    
    if "docs" in sources:
        fetch_tasks.append(_fetch_docs_fts5(query, doc_type=doc_type, doc_source=doc_source))
        source_names.append("docs_fts5")
        
        fetch_tasks.append(_fetch_docs_semantic(
            query,
            doc_type=doc_type,
            doc_source=doc_source,
            threshold=semantic_threshold
        ))
        source_names.append("docs_semantic")
    
    if "memory" in sources:
        fetch_tasks.append(_fetch_memory(query))
        source_names.append("memory")
    
    # Execute in parallel
    if fetch_tasks:
        fetch_results = await asyncio.gather(*fetch_tasks, return_exceptions=True)
    else:
        fetch_results = []
    
    # Step 2: Collect results by source
    all_results = {}
    for name, result in zip(source_names, fetch_results):
        if isinstance(result, Exception):
            results["stats"][f"{name}_error"] = str(result)
            continue
        all_results[name] = result
        results["stats"][f"{name}_count"] = len(result)
    
    # Step 3: Reciprocal Rank Fusion
    # If reranking, fetch more candidates for reranker to work with
    fusion_limit = rerank_top_n if rerank else limit
    fused = _reciprocal_rank_fusion(all_results, fusion_limit, query=query)
    
    # Step 4: Optional cross-encoder reranking
    if rerank and fused:
        fused = await _rerank_results(query, fused, top_n=limit)
        results["stats"]["reranked"] = True
    else:
        results["stats"]["reranked"] = False
    
    # Step 5: Apply compact mode and strip output noise
    content_len = COMPACT_CONTENT_LENGTH if compact else FULL_CONTENT_LENGTH
    
    for r in fused:
        if r.get("content"):
            r["content"] = r["content"][:content_len]
        # Keep only essential metadata
        if "metadata" in r:
            r["metadata"] = {
                k: v for k, v in r["metadata"].items()
                if k in ("path", "key")
            }
        # Normalize source to broad category
        src = r.get("source", "")
        if src.startswith("docs"):
            r["source"] = "docs"
        # Strip internal scoring/fusion fields
        for key in ("contributing_sources", "all_scores", "rrf_score",
                     "rerank_score", "score", "_magnet_penalized", "_weak_lexical",
                     "id", "type"):
            r.pop(key, None)
    
    results["results"] = fused
    
    # Minimal stats
    total_candidates = sum(
        v for k, v in results["stats"].items()
        if k.endswith("_count") and isinstance(v, int)
    )
    results["stats"] = {
        "elapsed_sec": round(time.time() - start_time, 3),
        "candidates": total_candidates,
        "returned": len(fused)
    }
    
    return results
