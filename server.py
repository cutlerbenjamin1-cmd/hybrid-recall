#!/usr/bin/env python3
"""
hybrid-recall MCP server (stdio transport).

Exposes four tools over the Model Context Protocol:
  - sqlite    : hybrid document-corpus search (FTS5 keyword + semantic + RRF)
  - retrieve  : unified KG + memory + docs retrieval with RRF fusion
  - memory    : semantic key/value memory (store / append / search / get / ...)
  - kg        : entity-relationship knowledge graph

Requires an OpenAI-compatible embedding server (Qwen3-Embedding-4B by default;
see .env.example). The memory and retrieve tools also need the memory service
daemon running (scripts/start_memory).
"""

import asyncio
import json
import logging
import os
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Make `import tools.X` work regardless of the current working directory.
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

DEBUG_MODE = os.getenv("HYBRID_RECALL_DEBUG", "").lower() in ("1", "true", "yes")


def log(msg: str) -> None:
    # MCP speaks JSON-RPC over stdout, so diagnostics must go to stderr.
    if DEBUG_MODE:
        print(f"[hybrid-recall] {msg}", file=sys.stderr, flush=True)


from mcp.server import Server, InitializationOptions, NotificationOptions
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

# SDK cancellation race fix (upstream #2416): cancel() and respond() race
# across tasks on the _completed flag. The assert in respond() crashes the
# server when a CancelledNotification arrives after the handler completes.
# Monkey-patch survives pip upgrades unlike editing site-packages directly.
from mcp.shared.session import RequestResponder as _RP
_original_respond = _RP.respond
async def _safe_respond(self, response):
    if self._completed:
        log(f"respond() skipped for request {self.request_id} - already completed (race with cancel)")
        return
    return await _original_respond(self, response)
_RP.respond = _safe_respond
_original_cancel = _RP.cancel
async def _safe_cancel(self):
    if hasattr(self, '_cancel_scope'):
        self._cancel_scope.cancel()
    if self._completed:
        log(f"cancel() skipped for request {self.request_id} - already responded")
        return
    return await _original_cancel(self)
_RP.cancel = _safe_cancel

# ======================================================
#                     TOOL IMPORTS
# ======================================================

from tools.sqlite import sqlite
from tools.retrieval import retrieve
from tools.memory import ops
import tools.knowledge_graph as knowledge_graph

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG if DEBUG_MODE else logging.INFO)

# Memory service daemon coordinates (client connects here for memory/retrieve).
MEMORY_SERVICE_HOST = os.getenv("MEMORY_SERVICE_HOST", "127.0.0.1")
MEMORY_SERVICE_PORT = int(os.getenv("MEMORY_SERVICE_PORT", "8767"))
MEMORY_SERVICE_TIMEOUT = 2.0

# ======================================================
#                 OUTPUT TRUNCATION
# ======================================================

# Hard output cap to prevent context blowout.
OUTPUT_MAX_CHARS = int(os.getenv("OUTPUT_MAX_CHARS", "15000"))

# Tools whose outputs bypass the OUTPUT_MAX_CHARS cap. Use sparingly.
TRUNCATION_EXEMPT_TOOLS = set()


def _truncate_content_field(content: str, max_chars: int) -> tuple:
    """
    Truncate a content/output string, keeping head and tail for context.
    Returns (truncated_content, was_truncated, trunc_info).
    trunc_info is None when not truncated, dict with offset details otherwise.
    """
    if len(content) <= max_chars:
        return content, False, None

    total = len(content)
    head_size = int(max_chars * 0.6)
    tail_size = max_chars - head_size - 150  # Room for marker with offset info

    head = content[:head_size]
    tail = content[-tail_size:] if tail_size > 0 else ""

    tail_start = total - tail_size if tail_size > 0 else total
    omitted = total - head_size - (tail_size if tail_size > 0 else 0)
    marker = (
        f"\n\n... [{omitted:,} chars omitted | "
        f"showing 0:{head_size:,} + {tail_start:,}:{total:,} | "
        f"resume offset {head_size}] ...\n\n"
    )

    trunc_info = {
        "head_end": head_size,
        "tail_start": tail_start,
        "total_chars": total,
        "chars_omitted": omitted,
    }
    return head + marker + tail, True, trunc_info


def _sanitize_surrogates(obj):
    """
    Recursively replace surrogate characters (U+D800-U+DFFF) that can't be encoded to UTF-8.
    These cause PydanticSerializationError when MCP tries to serialize responses.
    """
    if isinstance(obj, str):
        return obj.encode('utf-8', errors='surrogateescape').decode('utf-8', errors='replace')
    elif isinstance(obj, dict):
        return {k: _sanitize_surrogates(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_sanitize_surrogates(item) for item in obj]
    return obj


def _truncate_output(payload: dict, tool_name: str = "") -> dict:
    """
    Truncate output if JSON exceeds OUTPUT_MAX_CHARS, preserving valid JSON structure.

    Smart truncation:
    - For 'content' fields (file reads): truncate content, keep metadata
    - For 'output' fields: truncate output, keep status
    - Show head + tail, not just head

    Tools in TRUNCATION_EXEMPT_TOOLS bypass truncation entirely.
    """
    if tool_name in TRUNCATION_EXEMPT_TOOLS:
        return payload

    text = json.dumps(payload, ensure_ascii=False)
    if len(text) <= OUTPUT_MAX_CHARS:
        return payload

    actual_len = len(text)
    log(f"[WARN] Output truncated: {actual_len} -> ~{OUTPUT_MAX_CHARS} chars")

    content_fields = ["content", "output", "result", "data", "text"]
    max_field_chars = OUTPUT_MAX_CHARS - 500  # Leave room for metadata

    for field in content_fields:
        if field in payload and isinstance(payload[field], str):
            field_len = len(payload[field])
            if field_len > max_field_chars:
                truncated_content, was_truncated, trunc_info = _truncate_content_field(
                    payload[field], max_field_chars
                )
                if was_truncated:
                    payload = payload.copy()
                    payload[field] = truncated_content
                    payload["_truncated_field"] = field
                    payload["_original_field_size"] = field_len
                    if trunc_info:
                        payload["_truncation_resume_offset"] = trunc_info["head_end"]
                        payload["_truncation_gap"] = f"{trunc_info['head_end']}-{trunc_info['tail_start']}"

                    new_text = json.dumps(payload, ensure_ascii=False)
                    if len(new_text) <= OUTPUT_MAX_CHARS:
                        return payload

    # Fallback: aggressive truncation
    truncated_payload = {
        "success": payload.get("success", True),
        "truncated": True,
        "original_size": actual_len,
        "max_size": OUTPUT_MAX_CHARS,
    }

    for key in ["path", "action", "mode", "exit_code", "total_lines", "size", "query", "count", "_security"]:
        if key in payload:
            truncated_payload[key] = payload[key]

    # For list results (search, docs_hybrid, etc): fit as many as possible within budget
    if "results" in payload and isinstance(payload["results"], list) and len(payload["results"]) > 0:
        all_results = payload["results"]
        max_snippet = 300

        trimmed = []
        for r in all_results:
            if isinstance(r, dict):
                entry = {}
                for k, v in r.items():
                    if isinstance(v, str) and k in ("snippet", "title") and len(v) > max_snippet:
                        entry[k] = v[:max_snippet] + "..."
                    else:
                        entry[k] = v
                trimmed.append(entry)
            else:
                trimmed.append(r)

        envelope = truncated_payload.copy()
        envelope["results"] = []
        envelope["note"] = ""
        envelope_overhead = len(json.dumps(envelope, ensure_ascii=False))
        budget = OUTPUT_MAX_CHARS - envelope_overhead - 200

        fitted = []
        used = 0
        for r in trimmed:
            entry_size = len(json.dumps(r, ensure_ascii=False))
            if used + entry_size > budget:
                break
            fitted.append(r)
            used += entry_size

        truncated_payload["results"] = fitted
        total = len(all_results)
        shown = len(fitted)
        if shown < total:
            truncated_payload["note"] = f"{shown} of {total} results shown (trimmed to fit {OUTPUT_MAX_CHARS} char limit)."
        return truncated_payload

    truncated_payload["note"] = "Response too large. Use offset/limit for chunked reads."
    envelope_size = len(json.dumps(truncated_payload, ensure_ascii=False))
    available_chars = OUTPUT_MAX_CHARS - envelope_size - 100

    if available_chars > 500:
        for field in content_fields:
            if field in payload and isinstance(payload[field], str):
                preview, _, _ = _truncate_content_field(payload[field], available_chars)
                truncated_payload["preview"] = preview
                break

    return truncated_payload


# ======================================================
#                   MEMORY TOOL
# ======================================================

async def memory_unified(
    action: str,
    user_id: str = "default",
    message: str = "",
    key: str = "",
    query: str = "",
    limit: int = 10,
    summary: bool = True,
    sort_by: str = "",
    tags: list = None,
    prefix: str = "",
    rerank: bool = False,
    offset: int = 0,
    max_chars: int = 0,
    separator: str = "\n\n",
    create_if_missing: Optional[bool] = None,
    start_marker: str = "",
    end_marker: str = "",
    new_content: str = "",
    inclusive: bool = False,
) -> Dict[str, Any]:
    """Unified memory tool. Actions: store, append, replace_section, search, get, delete, list."""
    action = (action or "").lower().strip()

    if action == "store":
        if not key:
            return {"success": False, "error": "key required for store action"}
        if not message:
            return {"success": False, "error": "message required for store action"}
        return await ops.mem_add(key=key, text=message, overwrite=True, tags=tags)
    elif action == "append":
        if not key:
            return {"success": False, "error": "key required for append action"}
        if not message:
            return {"success": False, "error": "message required for append action (the new fragment to append)"}
        return await ops.mem_append(
            key=key,
            text=message,
            separator=separator,
            create_if_missing=True if create_if_missing is None else create_if_missing,
            tags=tags,
        )
    elif action == "replace_section":
        if not key:
            return {"success": False, "error": "key required for replace_section action"}
        if not start_marker or not end_marker:
            return {"success": False, "error": "start_marker and end_marker required for replace_section action"}
        content = new_content if new_content else message
        if not isinstance(content, str):
            return {"success": False, "error": "new_content (or message) required for replace_section action"}
        return await ops.mem_replace_section(
            key=key,
            start_marker=start_marker,
            end_marker=end_marker,
            new_content=content,
            inclusive=inclusive,
            create_if_missing=False if create_if_missing is None else create_if_missing,
        )
    elif action == "search":
        if not query:
            return {"success": False, "error": "query required for search action"}
        return await ops.mem_search(
            query=query, top_k=limit, summary=summary, tags=tags, prefix=prefix or "", rerank=bool(rerank),
        )
    elif action == "get":
        if not key:
            return {"success": False, "error": "key required for get action"}
        return await ops.mem_get(key=key, offset=offset, max_chars=max_chars)
    elif action == "delete":
        if not key:
            return {"success": False, "error": "key required for delete action"}
        return await ops.mem_delete(key=key)
    elif action == "list":
        prefix = prefix or ""
        return await ops.mem_list(
            prefix=prefix, limit=limit, sort_by=sort_by or "date", tags=tags,
            exclude_trash=not prefix.startswith("trash:"),
        )
    else:
        return {"success": False, "error": f"Unknown action: {action}. Valid: store, append, replace_section, search, get, delete, list"}


# ======================================================
#                      MCP SERVER
# ======================================================

server = Server("hybrid-recall")


class ToolRegistry:
    def __init__(self):
        self._tools: Dict[str, Dict[str, Any]] = {}

    def register(self, name: str, func: Callable, description: str, input_schema: Dict[str, Any]) -> None:
        self._tools[name] = {
            "function": func,
            "schema": Tool(name=name, description=description, inputSchema=input_schema),
        }

    def get_schemas(self) -> List[Tool]:
        return [t["schema"] for t in self._tools.values()]

    def get_dispatch_map(self) -> Dict[str, Callable]:
        return {name: t["function"] for name, t in self._tools.items()}

    def keys(self) -> List[str]:
        return list(self._tools.keys())

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: str) -> bool:
        return name in self._tools


_TOOL_REGISTRY = ToolRegistry()

# ======================================================
#                 TOOL REGISTRATION
# ======================================================

_TOOL_REGISTRY.register(
    name="sqlite",
    func=sqlite,
    description=(
        "SQLite database operations + document-corpus search. Commands: catalog, exec, list_databases, open_database, health_check, docs_search, docs_semantic_search, docs_hybrid, docs_full, docs_context, docs_search_in_doc. "
        "**docs_search**: FTS5 keyword search over the ingested docs corpus. Use for exact terms, API names, phrases. "
        "**docs_semantic_search**: Embedding similarity search over docs. Use for general queries. "
        "**docs_hybrid**: *PREFER THIS* Run both keyword + semantic with RRF fusion. Best recall. "
        "**docs_full**: Retrieve complete document by exact path. Use sql param with path from search results. Wildcard % optional for fuzzy match. "
        "**docs_context**: Expand around a chunk - params: {chunk_id, before, after}. "
        "**docs_search_in_doc**: Hybrid search within a specific document - params: {query, limit, threshold}. sql=path. Returns chunk positions. "
        "All docs search commands: query via 'sql' param. docs_* filters: {doc_type, source, limit, threshold}. "
        "docs_* results are pre-chunked - do NOT use file reads; run more searches or use docs_context/docs_full instead."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "command": {"type": "string", "enum": ["exec", "catalog", "list_databases", "open_database", "health_check", "docs_search", "docs_semantic_search", "docs_hybrid", "docs_full", "docs_context", "docs_search_in_doc"]},
            "sqlite_file": {"type": "string", "description": "Database path: absolute or relative (resolved under ./data/). Ignored for docs_* commands."},
            "sql": {"type": "string", "description": "SQL query, or search query for docs_search"},
            "params": {"type": "object", "description": "Query params or search filters: {doc_type, source, limit, threshold}"},
            "write": {"type": "boolean"}
        },
        "required": ["command"]
    }
)

_TOOL_REGISTRY.register(
    name="retrieve",
    func=retrieve,
    description=(
        "Unified retrieval across KG, Memory, and Docs with KG-powered query expansion. "
        "Use for conceptual queries where keyword search fails. "
        "Automatically expands query using KG domain knowledge (e.g., 'transformer optimization' -> includes KV cache, Flash Attention). "
        "Fuses results via reciprocal rank fusion. Returns results with source attribution. "
        "Default: compact=true (shorter snippets, ~500-800 tokens). Use compact=false for full content (~2000 tokens)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "sources": {
                "type": "array",
                "items": {"type": "string", "enum": ["kg", "docs", "memory"]},
                "description": "Sources to search (default: ['kg', 'docs', 'memory'])"
            },
            "limit": {"type": "integer", "description": "Max results (default: 10)"},
            "expand_query": {"type": "boolean", "description": "Use KG for query expansion (default: true)"},
            "semantic_threshold": {"type": "number", "description": "Min similarity for semantic search (default: 0.5)"},
            "doc_type": {"type": "string", "description": "Filter docs by type (markdown, json, code, etc.)"},
            "doc_source": {"type": "string", "description": "Filter docs by source (github, arxiv, devdocs, etc.)"},
            "compact": {"type": "boolean", "description": "Low token mode: shorter snippets (200 chars). Default: true. Set false for full content (500 chars)."},
            "rerank": {"type": "boolean", "description": "Use cross-encoder reranking for better relevance (default: false). Requires a running reranker."},
            "rerank_top_n": {"type": "integer", "description": "Candidates to fetch before reranking (default: 20). Only used if rerank=true."}
        },
        "required": ["query"]
    }
)

_TOOL_REGISTRY.register(
    name="memory",
    func=memory_unified,
    description=(
        "On session start: get session:latest + project:overview. "
        "Semantic memory for cross-session persistence. Returns {success, results/value}. "
        "Actions: store (save key+message, full overwrite), append (add fragment to existing key without rewriting it - server concatenates and re-embeds), "
        "replace_section (in-place edit of marker-bounded region inside an existing entry), "
        "search (semantic query), get (exact key), delete, list. "
        "RAM-backed with async disk persist - use liberally. "
        "Key conventions: session:latest (current state), project:overview (architecture), "
        "learn:<topic> (discoveries), pref:<area> (user prefs), todo:<item>, code:<ref>. "
        "For large rolling docs (timelines, session logs) use append instead of store - massive token savings. "
        "For in-place section edits inside a long doc, use replace_section with HTML-comment markers like '<!-- name:start -->'/'<!-- name:end -->'. "
        "Search is hybrid: semantic + keyword (BM25) candidates fused with RRF, so exact names and key words match well. "
        "rerank=true reorders results with the cross-encoder when a reranker is running. "
        "search/list accept tags and prefix filters, applied before the limit. list is newest-first by default. "
        "delete moves an entry to trash:<key>; trash is hidden from search/list unless prefix starts with 'trash:'; deleting a trash: key removes it for good. "
        "When encountering issues or problems search for related context. On milestones: store session:latest."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["store", "append", "replace_section", "search", "get", "delete", "list"],
                "description": "store=full overwrite, append=add fragment without rewrite, replace_section=in-place edit between markers, search=semantic query, get=exact key, delete=remove, list=all keys"
            },
            "key": {
                "type": "string",
                "description": "Storage key (e.g., 'learn:kg-patterns'). Required for store/append/replace_section/get/delete."
            },
            "message": {
                "type": "string",
                "description": "Content for store/append. For store: full content (overwrites). For append: only the new fragment to add. Markdown supported."
            },
            "separator": {
                "type": "string",
                "description": "For append: string inserted between existing text and new fragment. Default '\\n\\n'. Pass '' for butt-join."
            },
            "create_if_missing": {
                "type": "boolean",
                "description": "For append (default True) and replace_section (default False): if True, create the key/section when it doesn't exist instead of erroring."
            },
            "start_marker": {
                "type": "string",
                "description": "For replace_section: opening marker. Convention: '<!-- name:start -->' (HTML comment, invisible in rendered markdown)."
            },
            "end_marker": {
                "type": "string",
                "description": "For replace_section: closing marker. Convention: '<!-- name:end -->'. Must follow start_marker in the document."
            },
            "new_content": {
                "type": "string",
                "description": "For replace_section: replacement content for the region between markers. Falls back to 'message' if not provided."
            },
            "inclusive": {
                "type": "boolean",
                "description": "For replace_section: if False (default) preserve markers and replace only between them. If True, replace markers along with the content."
            },
            "query": {
                "type": "string",
                "description": "Semantic search query. Finds related content even with different wording."
            },
            "limit": {"type": "number", "description": "Max results for search/list. Default: 10."},
            "offset": {"type": "number", "description": "For get: starting char offset into stored text. Use with _next_offset from prior response to page through large entries."},
            "max_chars": {"type": "number", "description": "For get: max chars to return from offset. 0 = all remaining. Response includes _total_chars and _next_offset if more data exists."},
            "sort_by": {
                "type": "string",
                "enum": ["date", "key"],
                "description": "Sort order for list: 'date' (newest first, default) or 'key' (alphabetical)."
            },
            "prefix": {
                "type": "string",
                "description": "For search/list: only keys starting with this prefix (e.g. 'todo:'). Use 'trash:' to see deleted entries."
            },
            "rerank": {
                "type": "boolean",
                "description": "For search: reorder results with the cross-encoder reranker (default: false). Requires a running reranker; falls back to fused order with a rerank_error field if it is down."
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Tags for filtering (search/list) or storing. Auto-extracted from key prefix (learn:topic -> ['learn'])."
            },
            "user_id": {"type": "string", "description": "User namespace. Default: 'default'."}
        },
        "required": ["action"]
    }
)

_TOOL_REGISTRY.register(
    name="kg",
    func=knowledge_graph.knowledge_graph,
    description=(
        "Entity-relationship graph for structured facts. Use for entities with relationships - concepts, tools, people, patterns. Check here before semantic_search. "
        "For free-form text/learnings, use memory instead. "
        "Hybrid search (70% semantic + 30% keyword). Limits: 10K entities, 100 obs/entity. Audit log for destructive ops. "
        "Actions: create_entities, create_relations, add_observations, delete_entities, delete_relations, search, neighbors, stats, read, prune, remove_observation, update_entity, rename_entity, merge_entities, batch. "
        "IMPORTANT: Always specify entity_type when creating entities - omitting it defaults to 'unknown' which pollutes the graph. Knowledge graph is stored as JSONL."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["create_entities", "create_relations", "add_observations", "delete_entities", "delete_relations", "search", "neighbors", "stats", "read", "prune", "remove_observation", "update_entity", "rename_entity", "merge_entities", "batch"]},
            "entities": {"type": "array", "items": {"type": "object"}},
            "relations": {"type": "array", "items": {"type": "object"}},
            "entity_name": {"type": "string"},
            "names": {"type": "array", "items": {"type": "string"}},
            "observations": {"type": "array", "items": {"type": "string"}},
            "query": {"type": "string"},
            "depth": {"type": "integer", "minimum": 1, "maximum": 5},
            "limit": {"type": "integer", "minimum": 1},
            "mode": {"type": "string", "enum": ["hybrid", "semantic", "keyword"], "description": "Search mode: hybrid (default, 70% semantic + 30% keyword), semantic (embeddings only), keyword (substring only)"},
            "min_similarity": {"type": "number", "minimum": 0, "maximum": 1, "description": "Minimum semantic similarity threshold (default 0.25)"},
            "preprocess": {"type": "boolean", "description": "Expand synonyms in search query (default True)"},
            "max_age_days": {"type": "number", "description": "Prune: only entities older than this (default 30)"},
            "min_connections": {"type": "integer", "description": "Prune: only entities with <= this many connections (default 0)"},
            "dry_run": {"type": "boolean", "description": "Prune: if true, just report candidates (default true)"},
            "observation": {"type": "string", "description": "Single observation text for remove_observation"},
            "updates": {"type": "object", "description": "Fields to update: entity_type, description, aliases, parent_type"},
            "old_name": {"type": "string", "description": "Current entity name for rename_entity"},
            "new_name": {"type": "string", "description": "New entity name for rename_entity"},
            "source_entity": {"type": "string", "description": "Entity to merge from (will be deleted)"},
            "target": {"type": "string", "description": "Entity to merge into (will be kept)"},
            "operations": {"type": "array", "items": {"type": "object"}, "description": "List of operations for batch action. Each op needs 'op' key: {op: 'add_observations', entity_name: 'X', observations: [...]}, {op: 'create_relations', relations: [{from, to, relation_type}]}, {op: 'create_entities', entities: [...]}, {op: 'delete_entities', names: [...]}"}
        },
        "required": ["action"]
    }
)

TOOL_REGISTRY = _TOOL_REGISTRY.get_dispatch_map()


# ======================================================
#                 DISPATCH
# ======================================================

@server.list_tools()
async def list_tools():
    return _TOOL_REGISTRY.get_schemas()


async def run_tool(name: str, args: dict):
    if name not in TOOL_REGISTRY:
        return [TextContent(type="text", text=json.dumps({"success": False, "error": f"Unknown tool: {name}"}))]

    log(f"Running: {name} args={args}")
    start = time.time()
    try:
        result = await TOOL_REGISTRY[name](**args)
    except Exception as e:
        log(f"ERROR in {name}: {e}")
        return [TextContent(type="text", text=json.dumps({"success": False, "error": str(e)}))]

    log(f"Completed: {name} in {time.time() - start:.3f}s")
    payload = result if isinstance(result, dict) else {"success": True, "result": result}
    payload = _truncate_output(payload, tool_name=name)
    payload = _sanitize_surrogates(payload)
    return [TextContent(type="text", text=json.dumps(payload, ensure_ascii=False))]


@server.call_tool()
async def call_tool(name: str, args: dict):
    return await run_tool(name, args)


# ======================================================
#                 MEMORY SERVICE CHECK
# ======================================================

def check_memory_service() -> bool:
    try:
        with socket.create_connection((MEMORY_SERVICE_HOST, MEMORY_SERVICE_PORT), timeout=MEMORY_SERVICE_TIMEOUT):
            log(f"Memory service OK at {MEMORY_SERVICE_HOST}:{MEMORY_SERVICE_PORT}")
            return True
    except OSError:
        log(f"WARNING: memory service not running on {MEMORY_SERVICE_HOST}:{MEMORY_SERVICE_PORT}")
        return False


# ======================================================
#                       MAIN
# ======================================================

async def main():
    if not check_memory_service():
        log("The memory and retrieve tools need the memory daemon: run scripts/start_memory first.")

    capabilities = server.get_capabilities(NotificationOptions(), {})
    init = InitializationOptions(server_name="hybrid-recall", server_version="0.1.0", capabilities=capabilities)

    log("Starting stdio server...")
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, init)


def run():
    """Console-script entry point (see pyproject [project.scripts])."""
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log("Shutting down...")
    except Exception as e:
        err_path = os.path.join(tempfile.gettempdir(), "hybrid_recall_mcp_error.log")
        with open(err_path, "a", encoding="utf-8") as f:
            f.write(f"{time.ctime()}: {e}\n")
        raise


if __name__ == "__main__":
    run()
