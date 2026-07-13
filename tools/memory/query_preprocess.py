"""
query_preprocess.py - Query preprocessing for memory search

Normalizes, tokenizes, and expands search queries with synonyms.
Improves semantic recall for short queries and handles developer terminology.

Usage:
    from tools.memory.query_preprocess import preprocess_query
    
    normalized, length, expanded = preprocess_query("quick bugfix")
    # Returns: ("quick bugfix", "short", ["quick", "bugfix", "fast", "bug", "error", ...])
"""

from __future__ import annotations

from functools import lru_cache
import re
import unicodedata
from typing import Dict, List, Set, Tuple

# ============================================================
# Compiled Regex Patterns
# ============================================================

_FANCY_QUOTE_RE = re.compile(r'[\u2018\u2019\u201c\u201d]')
_WHITESPACE_RE = re.compile(r'\s+')
_CAMEL_CASE_RE = re.compile(r'([a-z])([A-Z])')
_SNAKE_CASE_RE = re.compile(r'_+')
_WORD_BOUNDARY_RE = re.compile(r'[^\w\s]+', re.UNICODE)

# ============================================================
# Stopwords (minimal set for developer context)
# ============================================================

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for",
    "from", "has", "he", "in", "is", "it", "its", "of", "on",
    "that", "the", "to", "was", "will", "with"
}

# ============================================================
# Synonym Dictionary (100+ groups from GPT5 analysis)
# ============================================================

SYNONYMS: Dict[str, List[str]] = {
    "fast": ["fast", "quick", "speedy", "low latency", "snappy", "responsive"],
    "slow": ["slow", "sluggish", "laggy", "high latency"],
    "performance": ["performance", "throughput", "efficiency", "optimized", "optimization"],
    "optimize": ["optimize", "tune", "improve", "streamline"],
    "bug": ["bug", "error", "issue", "defect", "problem", "fault", "glitch"],
    "crash": ["crash", "segfault", "segmentation fault", "abort", "core dump"],
    "exception": ["exception", "stack trace", "traceback", "runtime error"],
    "fail": ["fail", "failure", "failing", "broken"],
    "config": ["config", "configuration", "settings", "options", "params", "parameters"],
    "flag": ["flag", "switch", "option", "command line flag"],
    "env": ["env", "environment", "environment variable", "env var"],
    "path": ["path", "filepath", "file path", "directory path"],
    "folder": ["folder", "directory", "dir"],
    "file": ["file", "document", "doc"],
    "root": ["root", "base", "top level"],
    "repo": ["repo", "repository", "codebase"],
    "branch": ["branch", "feature branch", "topic branch"],
    "merge": ["merge", "integrate", "pull in"],
    "pull_request": ["pull request", "pr", "merge request", "mr"],
    "commit": ["commit", "changeset", "revision"],
    "rollback": ["rollback", "revert", "undo deployment"],
    "deploy": ["deploy", "release", "ship", "roll out"],
    "rollback_deploy": ["rollback deploy", "roll back", "roll back release"],
    "prod": ["production", "prod", "live", "live environment"],
    "staging": ["staging", "preprod", "pre production"],
    "dev_env": ["dev", "development", "local", "local environment"],
    "test": ["test", "unit test", "integration test", "functional test"],
    "ci": ["ci", "continuous integration", "build pipeline"],
    "cd": ["cd", "continuous deployment", "delivery pipeline"],
    "build": ["build", "compile", "make", "assemble"],
    "compile_error": ["compile error", "compiler error", "build error"],
    "link_error": ["link error", "linker error", "ld error"],
    "runtime": ["runtime", "execution time", "run time"],
    "latency": ["latency", "response time", "round trip time"],
    "throughput": ["throughput", "qps", "requests per second", "rps"],
    "timeout": ["timeout", "timed out", "request timeout"],
    "retry": ["retry", "retries", "attempts", "backoff"],
    "cache": ["cache", "caching", "memoize", "memoization"],
    "invalidate_cache": ["invalidate cache", "clear cache", "flush cache"],
    "auth": ["auth", "authentication", "login", "signin", "sign in"],
    "authz": ["authorization", "authz", "permissions", "access control"],
    "token": ["token", "access token", "bearer token", "jwt"],
    "session": ["session", "user session", "session id"],
    "api": ["api", "endpoint", "service api", "rest api"],
    "rest": ["rest", "restful", "http api"],
    "rpc": ["rpc", "remote procedure call"],
    "grpc": ["grpc", "g rpc"],
    "webhook": ["webhook", "callback url"],
    "url": ["url", "uri", "link"],
    "param": ["param", "parameter", "arg", "argument"],
    "query_param": ["query param", "query string parameter"],
    "header": ["header", "http header"],
    "body": ["body", "payload", "request body", "response body"],
    "status_code": ["status code", "http code", "http status"],
    "ok": ["ok", "success", "200"],
    "bad_request": ["bad request", "400", "invalid request"],
    "unauthorized": ["unauthorized", "401", "not authorized"],
    "forbidden": ["forbidden", "403"],
    "not_found": ["not found", "404", "missing resource"],
    "server_error": ["server error", "500", "internal server error"],
    "debug": ["debug", "troubleshoot", "diagnose", "investigate"],
    "log": ["log", "logging", "logfile", "log file"],
    "metric": ["metric", "counter", "gauge", "histogram"],
    "monitoring": ["monitoring", "observability", "telemetry"],
    "alert": ["alert", "alarm", "page"],
    "dashboard": ["dashboard", "grafana", "monitoring panel"],
    "feature_flag": ["feature flag", "feature toggle", "experiment flag"],
    "experiment": ["experiment", "ab test", "a b test"],
    "thread": ["thread", "worker thread"],
    "process": ["process", "os process"],
    "job": ["job", "task", "worker job"],
    "queue": ["queue", "message queue", "mq"],
    "topic": ["topic", "pubsub topic"],
    "producer": ["producer", "publisher"],
    "consumer": ["consumer", "subscriber"],
    "async": ["async", "asynchronous", "non blocking", "concurrent"],
    "sync": ["sync", "synchronous", "blocking"],
    "lock": ["lock", "mutex", "monitor"],
    "deadlock": ["deadlock", "livelock"],
    "race_condition": ["race condition", "race", "data race"],
    "thread_safe": ["thread safe", "reentrant", "concurrent safe"],
    "database": ["database", "db", "data store"],
    "table": ["table", "relation"],
    "row": ["row", "record"],
    "column": ["column", "field"],
    "index_db": ["index", "db index", "btree", "b tree"],
    "query_db": ["query", "sql query", "select statement"],
    "transaction": ["transaction", "tx"],
    "rollback_tx": ["rollback transaction", "abort transaction"],
    "cache_db": ["cache db", "redis cache", "in memory cache"],
    "primary_key": ["primary key", "pk"],
    "foreign_key": ["foreign key", "fk"],
    "schema": ["schema", "data model"],
    "migration": ["migration", "schema change", "db migration"],
    "orm": ["orm", "object relational mapper"],
    "timeout_db": ["db timeout", "query timeout"],
    "dns": ["dns", "domain name system"],
    "load_balancer": ["load balancer", "lb", "reverse proxy"],
    "proxy": ["proxy", "reverse proxy"],
    "service": ["service", "microservice", "daemon"],
    "worker": ["worker", "background worker", "job runner"],
    "cron": ["cron", "scheduled job", "periodic task"],
    "kubernetes": ["kubernetes", "k8s"],
    "container": ["container", "docker", "pod"],
    "node": ["node", "node machine", "server"],
    "host": ["host", "server"],
    "instance": ["instance", "vm", "virtual machine"],
    "autoscale": ["autoscale", "auto scale", "scale up", "scale down"],
    "horizontal_scale": ["horizontal scale", "scale out"],
    "vertical_scale": ["vertical scale", "scale up resources"],
    "throttle": ["throttle", "rate limit"],
    "rate_limit": ["rate limit", "qps limit", "rps limit"],
    "quota": ["quota", "usage limit"],
    "latency_slo": ["slo", "service level objective", "latency target"],
    "sla": ["sla", "service level agreement"],
    "reliability": ["reliability", "uptime", "availability"],
    "availability": ["availability", "uptime", "nine nines"],
    "resilience": ["resilience", "fault tolerance", "graceful degradation"],
    "retry_policy": ["retry policy", "backoff policy"],
    "circuit_breaker": ["circuit breaker", "trip breaker"],
    "feature": ["feature", "capability", "functionality"],
    "bugfix": ["bugfix", "patch", "hotfix"],
    "refactor": ["refactor", "clean up", "rewrite"],
    "deprecated": ["deprecated", "legacy", "old api"],
    "docs": ["docs", "documentation", "readme", "manual"],
    "guide": ["guide", "tutorial", "howto", "how to"],
    "example": ["example", "sample", "snippet"],
    "snippet": ["snippet", "code sample"],
    "api_ref": ["api reference", "reference docs"],
    "overview": ["overview", "introduction"],
    "changelog": ["changelog", "release notes"],
    "version": ["version", "release", "tag"],
    "semantic_versioning": ["semver", "semantic versioning"],
    "backward_compatible": ["backward compatible", "back compatible", "non breaking"],
    "breaking_change": ["breaking change", "incompatible change"],
    "feature_parity": ["feature parity", "parity"],
    "security": ["security", "secure", "hardening"],
    "vulnerability": ["vulnerability", "exploit", "cve"],
    "encryption": ["encryption", "crypto", "cryptography"],
    "tls": ["tls", "ssl"],
    "certificate": ["certificate", "cert"],
    "secret": ["secret", "credential", "password", "api key"],
    "masking": ["masking", "redaction", "sanitize", "sanitization"],
    "sanitize": ["sanitize", "validate", "escape"],
    "input_validation": ["input validation", "validation", "validate input"],
    "guardrail": ["guardrail", "safety check"],
    "guardrail": ["guardrail", "safety check"],
    
    # ============================================================
    # Extended Domain Synonyms (LLM / MCP)
    # ============================================================
    
    # LLM/ML Quantization
    "quantization": ["quantization", "quant", "quantize", "quantized", "q4", "q8", "q4_k_m", 
                     "q5_k_m", "q6_k", "iq4_xs", "int4", "int8", "4bit", "8bit"],
    "gguf": ["gguf", "ggml", "gguf format", "gguf model"],
    "safetensors": ["safetensors", "safe tensors", "st format"],
    "checkpoint": ["checkpoint", "ckpt", "weights", "model weights", "state dict"],
    
    # LLM/ML Inference
    "inference": ["inference", "generate", "generation", "completion", "predict", "decode", "sample"],
    "context_window": ["context", "ctx", "context window", "context length", "max tokens"],
    "kv_cache": ["kv cache", "kv-cache", "key-value cache", "attention cache"],
    "attention": ["attention", "self-attention", "multi-head attention", "mha", "mqa", "gqa"],
    "sampling": ["sampling", "temperature", "top_p", "top_k", "nucleus sampling"],
    "temperature": ["temperature", "temp", "randomness"],
    
    # LLM/ML Embeddings
    "embedding": ["embedding", "embeddings", "embed", "vector", "vectors", "dense vector"],
    "semantic": ["semantic", "semantic search", "semantic similarity", "meaning"],
    "similarity": ["similarity", "cosine similarity", "distance", "vector similarity"],
    
    # LLM/ML Training
    "finetune": ["finetune", "fine-tune", "fine tune", "finetuning", "ft"],
    "lora": ["lora", "low-rank adaptation", "lora adapter"],
    "qlora": ["qlora", "quantized lora", "4bit lora"],
    "adapter": ["adapter", "adapters", "lora adapter", "peft adapter"],
    "rlhf": ["rlhf", "reinforcement learning from human feedback", "human feedback"],
    "dpo": ["dpo", "direct preference optimization", "preference optimization"],
    
    # MCP Protocol
    "mcp": ["mcp", "model context protocol", "tool protocol", "mcp server"],
    "stdio": ["stdio", "standard input output", "stdin stdout", "stdio transport"],
    "sse": ["sse", "server-sent events", "event stream"],
    "transport": ["transport", "protocol transport", "stdio", "http", "websocket"],
    "mcp_tool": ["tool", "function", "capability", "action", "handler", "mcp tool"],
    "resource": ["resource", "context", "mcp resource", "data source"],
    "prompt_template": ["prompt template", "prompt", "template", "system prompt"],
    
    # Server features
    "launcher": ["launcher", "gradio", "ui", "frontend", "interface", "web ui"],
    "pipeline": ["pipeline", "flow", "chain", "workflow", "openwebui pipeline"],
    "memory_service": ["memory", "memory service", "store", "persist", "remember", "recall"],
    "knowledge_graph": ["knowledge graph", "kg", "entity graph", "graph", "relations", "entities"],
    "collab": ["collab", "collaboration", "message bus", "agent collaboration"],
    "thinking": ["thinking", "reasoning", "thought", "structured reasoning", "chain of thought"],
    "terminal": ["terminal", "shell", "command", "exec", "bash", "cmd", "cli"],
    "filesystem": ["filesystem", "fs", "file", "files", "directory", "folder"],
    
    # Code/Dev Async
    "coroutine": ["coroutine", "async function", "awaitable", "async def", "coro"],
    "promise": ["promise", "future", "deferred", "async result"],
    "callback": ["callback", "handler", "event handler", "listener", "hook"],
    
    # Hardware/GPU
    "vram": ["vram", "video ram", "gpu memory", "device memory"],
    "gpu": ["gpu", "graphics card", "cuda", "nvidia", "accelerator"],
    "cuda": ["cuda", "cuda toolkit", "nvidia cuda", "gpu compute"],
    
    # Model Types
    "model": ["model", "llm", "language model", "neural network", "transformer"],
    "transformer": ["transformer", "attention model", "decoder-only", "encoder-decoder"],
    
    # Performance
    "ttft": ["ttft", "time to first token", "first token latency"],
    "tps": ["tps", "tokens per second", "tokens/s", "generation speed"],
    "speedup": ["speedup", "acceleration", "faster", "performance gain"],
    
    # Speculative Decoding
    "speculative": ["speculative", "speculative decoding", "draft model", "lookahead"],
    "draft_model": ["draft model", "draft", "assistant model", "small model"],
    
    # Chat Formats  
    "chat_template": ["chat template", "prompt format", "message format", "chat format"],
    "system_message": ["system message", "system prompt", "system instruction"],
    "user_message": ["user message", "user prompt", "user input"],
    "assistant_message": ["assistant message", "assistant response", "model output"],
    
    # ============================================================
    # Extended CS/Dev Synonyms (GPT-derived concept mappings)
    # ============================================================
    
    # Abstraction & Design
    "abstraction": ["abstraction", "conceptualization", "generalization"],
    "aggregate": ["aggregate", "combine", "merge", "fold"],
    "alignment": ["alignment", "agreement", "consistency"],
    "annotation": ["annotation", "tag", "label"],
    "architecture": ["architecture", "design", "structure", "framework"],
    "boundary": ["boundary", "limit", "edge"],
    "coherence": ["coherence", "alignment", "consistency"],
    "combinator": ["combinator", "operator", "transformer"],
    "decomposition": ["decomposition", "breakdown", "segmentation"],
    "derivative": ["derivative", "variant", "offshoot"],
    "granularity": ["granularity", "detail level", "resolution"],
    "junction": ["junction", "connection", "join"],
    "notation": ["notation", "symbolism", "representation"],
    "projection": ["projection", "mapping", "transform"],
    "scope": ["scope", "range", "extent"],
    "segmentation": ["segmentation", "splitting", "partitioning"],
    
    # Data & State
    "atomic": ["atomic", "indivisible", "single step"],
    "deterministic": ["deterministic", "predictable", "fixed"],
    "encoding": ["encoding", "serialization", "conversion"],
    "enumeration": ["enumeration", "listing", "cataloging"],
    "immutable": ["immutable", "unchangeable", "fixed"],
    "marshalling": ["marshalling", "packing", "encoding"],
    "persistence": ["persistence", "durability", "retention"],
    "serialization": ["serialization", "encoding", "formatting"],
    "stateful": ["stateful", "persistent", "contextual"],
    "stateless": ["stateless", "transient", "ephemeral"],
    
    # Control Flow
    "constraint": ["constraint", "restriction", "rule"],
    "deduction": ["deduction", "inference", "derivation"],
    "directive": ["directive", "instruction", "command"],
    "dispatch": ["dispatch", "route", "send"],
    "filter": ["filter", "exclude", "sift"],
    "negation": ["negation", "inversion", "opposite"],
    "orchestration": ["orchestration", "coordination", "arrangement"],
    "override": ["override", "replace", "supersede"],
    "predicate": ["predicate", "condition", "rule"],
    "termination": ["termination", "end", "stop"],
    "transformation": ["transformation", "convert", "mutate"],
    "traversal": ["traversal", "walk", "iterate"],
    
    # System & Runtime
    "collision": ["collision", "clash", "overwrite"],
    "descriptor": ["descriptor", "metadata", "annotation"],
    "diffusion": ["diffusion", "spread", "propagation"],
    "expiry": ["expiry", "expiration", "timeout"],
    "introspection": ["introspection", "inspection", "analysis"],
    "lifecycle": ["lifecycle", "stages", "phases"],
    "manifest": ["manifest", "specification", "listing"],
    "middleware": ["middleware", "layer", "intermediary"],
    "parallelism": ["parallelism", "concurrency", "simultaneity"],
    "precision": ["precision", "accuracy", "exactness"],
    "probing": ["probing", "testing", "checking"],
    "provision": ["provision", "supply", "allocate"],
    "rotation": ["rotation", "cycling", "shifting"],
    "synchronization": ["synchronization", "coordination", "locking"],
    "telemetry": ["telemetry", "metrics", "reporting"],
    "vectorization": ["vectorization", "encoding", "embedding"],
    
    # Interfaces & Integration
    "binding": ["binding", "association", "link"],
    "interface": ["interface", "contract", "api"],
    "namespace": ["namespace", "scope", "domain"],
    "operand": ["operand", "value", "input"],
    "operator": ["operator", "function", "symbol"],
    "primitive": ["primitive", "basic type", "fundamental"],
    "registry": ["registry", "database", "directory"],
    "selector": ["selector", "matcher", "filter"],
    "specification": ["specification", "definition", "contract"],
    
    # Analysis & Reasoning
    "analysis": ["analysis", "study", "examination", "breakdown", "review"],
    "comparison": ["comparison", "difference", "contrast"],
    "decision": ["decision", "choice", "selection"],
    "definition": ["definition", "meaning", "description"],
    "discrepancy": ["discrepancy", "mismatch", "inconsistency"],
    "evaluation": ["evaluation", "assessment", "exam"],
    "explanation": ["explanation", "reasoning", "rationale"],
    "limitation": ["limitation", "constraint", "cap"],
    "resolution": ["resolution", "clarity", "detail"],
    "validation": ["validation", "check", "verification"],
}


# ============================================================
# Variant-to-Canonical Index
# ============================================================
# Variant-to-Canonical Index
# ============================================================

def _build_synonym_index(syn_dict: Dict[str, List[str]]) -> Dict[str, str]:
    """
    Build variant->canonical mapping for O(1) lookup.
    
    For each canonical term and its variants, map all variants
    (including the canonical term itself) to the canonical form.
    
    Args:
        syn_dict: Dictionary mapping canonical terms to variant lists
        
    Returns:
        Dictionary mapping each variant to its canonical term
    """
    index: Dict[str, str] = {}
    for canonical, variants in syn_dict.items():
        for variant in variants:
            # Normalize variant for matching
            norm_variant = variant.lower().strip()
            if norm_variant:
                index[norm_variant] = canonical
    return index


VAR_TO_CANON: Dict[str, str] = _build_synonym_index(SYNONYMS)


# ============================================================
# Normalization Functions
# ============================================================

def normalize_query(query: str) -> str:
    """
    Normalize query string for consistent processing.
    
    Applies:
    - Unicode NFC normalization
    - Lowercase conversion
    - Fancy quotes to simple quotes
    - Whitespace collapsing
    
    Args:
        query: Raw query string
        
    Returns:
        Normalized query string
    """
    if not query:
        return ""
    
    # Unicode normalization (NFC form)
    text = unicodedata.normalize('NFC', query)
    
    # Lowercase
    text = text.lower()
    
    # Fancy quotes to simple
    text = _FANCY_QUOTE_RE.sub("'", text)
    
    # Collapse whitespace
    text = _WHITESPACE_RE.sub(' ', text).strip()
    
    return text


def tokenize_query(text: str) -> List[str]:
    """
    Tokenize query text with camelCase and snake_case handling.
    
    Splits on whitespace and punctuation while preserving:
    - camelCase -> ["camel", "case"]
    - snake_case -> ["snake", "case"]
    - Code tokens (preserves alphanumeric)
    
    Args:
        text: Normalized query text
        
    Returns:
        List of tokens (lowercased)
    """
    if not text:
        return []
    
    # Handle camelCase: insert space before capitals
    text = _CAMEL_CASE_RE.sub(r'\1 \2', text)
    
    # Handle snake_case: replace underscores with spaces
    text = _SNAKE_CASE_RE.sub(' ', text)
    
    # Remove punctuation but keep word characters
    text = _WORD_BOUNDARY_RE.sub(' ', text)
    
    # Split and filter
    tokens = [t.strip().lower() for t in text.split() if t.strip()]
    
    return tokens


def classify_query_length(tokens: List[str]) -> str:
    """
    Classify query length for expansion strategy.
    
    Filters out stopwords before counting to get content token count.
    
    Args:
        tokens: List of query tokens
        
    Returns:
        One of: "short" (<=3), "medium" (4-10), "long" (>10)
    """
    # Filter stopwords for content token count
    content_tokens = [t for t in tokens if t not in STOPWORDS]
    count = len(content_tokens)
    
    if count <= 3:
        return "short"
    elif count <= 10:
        return "medium"
    else:
        return "long"


@lru_cache(maxsize=1024)
def _get_synonyms_for_term(term: str) -> List[str]:
    """
    Get synonyms for a term (cached for performance).
    
    Args:
        term: Query term (normalized)
        
    Returns:
        List of synonyms including the term itself
    """
    canonical = VAR_TO_CANON.get(term)
    if canonical and canonical in SYNONYMS:
        return SYNONYMS[canonical]
    return [term]


def expand_synonyms(tokens: List[str], query_length: str) -> List[str]:
    """
    Expand tokens with synonyms based on query length.
    
    Strategy:
    - short: Aggressive expansion (all synonyms)
    - medium: Moderate expansion (top 3 synonyms per term)
    - long: Minimal expansion (only canonical term)
    
    Args:
        tokens: List of query tokens
        query_length: Query length classification ("short", "medium", "long")
        
    Returns:
        Expanded token list with synonyms
    """
    if not tokens:
        return []
    
    expanded: List[str] = []
    seen: Set[str] = set()
    
    for token in tokens:
        # Always include original token
        if token not in seen:
            expanded.append(token)
            seen.add(token)
        
        # Skip stopwords for expansion
        if token in STOPWORDS:
            continue
        
        # Get synonyms
        synonyms = _get_synonyms_for_term(token)
        
        # Apply expansion strategy based on query length
        if query_length == "short":
            # Aggressive: add all synonyms
            for syn in synonyms:
                if syn != token and syn not in seen:
                    expanded.append(syn)
                    seen.add(syn)
        
        elif query_length == "medium":
            # Moderate: add top 3 synonyms
            count = 0
            for syn in synonyms:
                if syn != token and syn not in seen:
                    expanded.append(syn)
                    seen.add(syn)
                    count += 1
                    if count >= 3:
                        break
        
        # For "long" queries, no expansion (original tokens only)
    
    return expanded


# ============================================================
# Main Entry Point
# ============================================================

def preprocess_query(query: str) -> Tuple[str, str, List[str]]:
    """
    Preprocess a search query with normalization and synonym expansion.
    
    This is the main entry point used by ops.py and knowledge_graph.py.
    
    Args:
        query: Raw search query string
        
    Returns:
        Tuple of:
        - normalized_query: Cleaned query string
        - query_length: Length classification ("short", "medium", "long")
        - expanded_tokens: List of tokens with synonyms expanded
    
    Example:
        >>> preprocess_query("quick bugfix")
        ("quick bugfix", "short", ["quick", "bugfix", "fast", "speedy", ...])
    """
    # Step 1: Normalize
    normalized = normalize_query(query)
    
    # Step 2: Tokenize
    tokens = tokenize_query(normalized)
    
    # Step 3: Classify length
    length = classify_query_length(tokens)
    
    # Step 4: Expand with synonyms
    expanded = expand_synonyms(tokens, length)
    
    return normalized, length, expanded


# ============================================================
# Exports
# ============================================================

__all__ = [
    "preprocess_query",
    "normalize_query",
    "tokenize_query",
    "classify_query_length",
    "expand_synonyms",
    "SYNONYMS",
    "VAR_TO_CANON",
    "STOPWORDS",
]
