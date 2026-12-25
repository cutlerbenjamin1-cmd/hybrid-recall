from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

# Import engine - adjust path as needed for your project structure
try:
    from tools.memory import engine as vec_memory
except ImportError:
    # Fallback for standalone testing
    import engine as vec_memory

# Query preprocessing (optional enhancement for synonym expansion)
try:
    from tools.memory.query_preprocess import preprocess_query
    QUERY_PREPROCESS_AVAILABLE = True
except ImportError:
    QUERY_PREPROCESS_AVAILABLE = False

# ============================================================
# Logging
# ============================================================

logger = logging.getLogger("memory.ops")


def _log_debug(msg: str, **kwargs):
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items())
    logger.debug(f"{msg} {extra}".strip())


def _log_warn(msg: str, **kwargs):
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items())
    logger.warning(f"{msg} {extra}".strip())


def _log_error(msg: str, **kwargs):
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items())
    logger.error(f"{msg} {extra}".strip())


# ============================================================
# Custom Exceptions (MCP/JSON-RPC 2.0 Compliant)
# ============================================================

# JSON-RPC 2.0 Standard Error Codes
JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603

# Server-defined error codes (-32000 to -32099)
MCP_RESOURCE_LIMIT = -32001
MCP_NOT_FOUND = -32002
MCP_VALIDATION = -32003
MCP_TIMEOUT = -32004
MCP_SERVICE = -32005


class MemoryError(Exception):
    """Base exception for memory operations."""
    
    # Default MCP error code (subclasses override)
    mcp_code: int = JSONRPC_INTERNAL_ERROR
    
    def __init__(self, message: str, operation: str = None, details: Dict[str, Any] = None):
        self.message = message
        self.operation = operation
        self.details = details or {}
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        parts = [self.message]
        if self.operation:
            parts.append(f"operation={self.operation}")
        if self.details:
            parts.append(f"details={self.details}")
        return " | ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to error dict for API responses."""
        return {
            "type": self.__class__.__name__.replace("Memory", "").lower().replace("error", ""),
            "message": self.message,
            **self.details
        }
    
    def to_mcp_error(self) -> Dict[str, Any]:
        """
        Convert exception to MCP/JSON-RPC 2.0 compliant error format.
        
        Format per JSON-RPC 2.0 spec:
        {
            "code": int,      # Standard or server-defined error code
            "message": str,   # Short description
            "data": {...}     # Optional additional data
        }
        """
        return {
            "code": self.mcp_code,
            "message": self.message,
            "data": {
                "operation": self.operation,
                **self.details
            }
        }


class MemoryResourceLimitError(MemoryError):
    """
    Raised when a memory operation fails due to resource limits.

    Attributes:
        limit_type: Type of limit hit ("max_keys", "max_value_size", "max_total_size")
        current: Current value (if available)
        limit: The limit that was exceeded
        keys_attempted: Number of keys in the failed operation
        bytes_attempted: Estimated bytes in the failed operation
    """
    mcp_code = MCP_RESOURCE_LIMIT
    
    def __init__(
        self,
        message: str,
        operation: str = None,
        limit_type: str = None,
        current: int = None,
        limit: int = None,
        keys_attempted: int = None,
        bytes_attempted: int = None,
    ):
        details = {}
        if limit_type:
            details["limit_type"] = limit_type
        if current is not None:
            details["current"] = current
        if limit is not None:
            details["limit"] = limit
        if keys_attempted is not None:
            details["keys_attempted"] = keys_attempted
        if bytes_attempted is not None:
            details["bytes_attempted"] = bytes_attempted

        super().__init__(message, operation, details)
        self.limit_type = limit_type
        self.current = current
        self.limit = limit
        self.keys_attempted = keys_attempted
        self.bytes_attempted = bytes_attempted

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "resource_limit",
            "message": self.message,
            "limit_type": self.limit_type,
            "current": self.current,
            "limit": self.limit,
            "keys_attempted": self.keys_attempted,
            "bytes_attempted": self.bytes_attempted,
        }


class MemoryNotFoundError(MemoryError):
    """Raised when a requested key does not exist."""
    mcp_code = MCP_NOT_FOUND
    
    def __init__(self, key: str, operation: str = None):
        super().__init__(f"Key not found: {key}", operation, {"key": key})
        self.key = key


class MemoryValidationError(MemoryError):
    """Raised when input validation fails."""
    mcp_code = MCP_VALIDATION


class MemoryTimeoutError(MemoryError):
    """Raised when an operation times out."""
    mcp_code = MCP_TIMEOUT
    
    def __init__(self, message: str, operation: str = None, timeout_seconds: float = None):
        details = {"timeout_seconds": timeout_seconds} if timeout_seconds else {}
        super().__init__(message, operation, details)
        self.timeout_seconds = timeout_seconds


class MemoryServiceError(MemoryError):
    """Raised when the memory service returns an unexpected error."""
    mcp_code = MCP_SERVICE


# ============================================================
# Configuration
# ============================================================

# Raised from 10s to 60s after the qwen4 migration: re-embedding a long
# append (~40-100k chars) now requires 3-8 serial chunk embeds against the
# Qwen3-4B server, each ~1-3s. 10s was tight under hash, actively broken
# under Qwen. Env-overridable for tests / impatient callers.
import os as _os
DEFAULT_TIMEOUT_SECONDS = float(_os.environ.get("MEMORY_OP_TIMEOUT", "60.0"))
DEFAULT_SEARCH_TOP_K = 5
DEFAULT_LIST_LIMIT = 100
MAX_BATCH_SIZE = 1000  # Prevent OOM from unbounded batch requests


# ============================================================
# Result Helpers
# ============================================================

def _make_result(
    success: bool,
    operation: str,
    error: Optional[Union[str, Dict[str, Any], MemoryError]] = None,
    **fields: Any,
) -> Dict[str, Any]:
    """
    Create a standardized result dictionary.

    Args:
        success: Whether the operation succeeded
        operation: Name of the operation
        error: Error information (string, dict, or exception)
        **fields: Additional fields to include in the result

    Returns:
        Standardized result dict with "success", "operation", and other fields
    """
    result: Dict[str, Any] = {
        "success": bool(success),
        "operation": operation,
    }

    if error is not None:
        if isinstance(error, MemoryError):
            result["error"] = error.to_dict()
        elif isinstance(error, dict):
            result["error"] = error
        else:
            result["error"] = {"type": "service", "message": str(error)}

    result.update(fields)
    return result


def _check_resource_limit_error(
    response: Dict[str, Any],
    operation: str,
    keys_attempted: int = None,
    bytes_attempted: int = None,
) -> None:
    """
    Check if response contains a resource limit error and raise if so.

    Args:
        response: Response dict from memory service
        operation: Operation name for error context
        keys_attempted: Number of keys attempted (for error details)
        bytes_attempted: Estimated bytes attempted (for error details)

    Raises:
        MemoryResourceLimitError: If response indicates a resource limit was hit
    """
    error = response.get("error")
    if not error:
        return

    # Handle both string and dict error formats
    if isinstance(error, dict):
        error_code = error.get("code") or error.get("type")
        error_message = error.get("message", str(error))
        limit_type = error.get("limit_type")
        current = error.get("current")
        limit = error.get("limit")
    else:
        error_str = str(error).lower()
        if "resource_limit" in error_str or "limit" in error_str:
            error_code = "resource_limit"
            error_message = str(error)
            limit_type = None
            current = None
            limit = None
        else:
            return  # Not a resource limit error

    if error_code == "resource_limit":
        raise MemoryResourceLimitError(
            message=error_message,
            operation=operation,
            limit_type=limit_type,
            current=current,
            limit=limit,
            keys_attempted=keys_attempted,
            bytes_attempted=bytes_attempted,
        )


async def _with_timeout(
    coro,
    timeout_seconds: Optional[float],
    operation: str,
) -> Any:
    """
    Run a coroutine with optional timeout.

    Args:
        coro: Coroutine to run
        timeout_seconds: Timeout in seconds (None = no timeout)
        operation: Operation name for error context

    Returns:
        Result of the coroutine

    Raises:
        MemoryTimeoutError: If operation times out
    """
    if timeout_seconds is None:
        return await coro

    try:
        return await asyncio.wait_for(coro, timeout=timeout_seconds)
    except asyncio.TimeoutError:
        raise MemoryTimeoutError(
            f"Operation timed out after {timeout_seconds}s",
            operation=operation,
            timeout_seconds=timeout_seconds,
        )


# ============================================================
# Core Memory Operations
# ============================================================

async def mem_add(
    key: str,
    text: str,
    overwrite: bool = False,
    meta: Optional[Dict[str, Any]] = None,
    tags: Optional[List[str]] = None,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Add a new vector memory entry.

    Embeds the text and stores it with the given key. If the key already exists
    and overwrite=False, returns an error without modifying the existing entry.

    Args:
        key: Unique identifier for the memory entry
        text: Text content to embed and store
        overwrite: If True, replace existing entry with same key
        meta: Optional metadata dict to store with the entry
        tags: Optional list of tags (auto-extracted from key prefix if not provided)
        timeout_seconds: Operation timeout (None = no timeout)

    Returns:
        {
            "success": True,
            "operation": "mem_add",
            "key": str,
            "overwritten": bool  # True if existing key was replaced
        }

        Or on error:
        {
            "success": False,
            "operation": "mem_add",
            "error": {"type": str, "message": str, ...}
        }

    Raises:
        MemoryResourceLimitError: If resource limits are exceeded
        MemoryTimeoutError: If operation times out
    """
    if not isinstance(key, str) or not key.strip():
        return _make_result(False, "mem_add", error={
            "type": "validation",
            "message": "key must be a non-empty string",
        })

    if not isinstance(text, str) or not text.strip():
        return _make_result(False, "mem_add", error={
            "type": "validation",
            "message": "text must be a non-empty string",
        })

    try:
        # Embed once, then upsert in a single TCP call to avoid extra round trips
        embed_resp = await _with_timeout(
            vec_memory.embed(text),
            timeout_seconds,
            "mem_add.embed"
        )
        if not embed_resp.get("success", False):
            return _make_result(False, "mem_add", error=embed_resp.get("error", "embed failed"), key=key)

        upsert_resp = await _with_timeout(
            vec_memory.memory_upsert_async(
                key,
                text,
                embed_resp["embedding"],
                allow_overwrite=overwrite,
                tags=tags,
            ),
            timeout_seconds,
            "mem_add.upsert"
        )

        if not upsert_resp.get("success", False):
            _check_resource_limit_error(upsert_resp, "mem_add", keys_attempted=1, bytes_attempted=len(text.encode('utf-8')))
            return _make_result(False, "mem_add", error=upsert_resp.get("error", "memory_upsert failed"), key=key)

        return _make_result(True, "mem_add", key=key, overwritten=upsert_resp.get("overwritten", False))

    except (MemoryResourceLimitError, MemoryTimeoutError):
        raise
    except Exception as e:
        _log_error("mem_add failed", key=key, error=str(e))
        return _make_result(False, "mem_add", error=str(e), key=key)


async def mem_append(
    key: str,
    text: str,
    separator: str = "\n\n",
    create_if_missing: bool = True,
    tags: Optional[List[str]] = None,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Append text to an existing vector memory entry without rewriting it.

    Server-side: reads the existing record, concatenates the new fragment with
    the configured separator, re-embeds the combined text, and writes back
    atomically. Caller only sends the new fragment, eliminating the token cost
    of re-emitting the existing payload on every update. Ideal for rolling
    timeline records and session logs that grow incrementally.

    Args:
        key: Memory key to append to
        text: New text fragment to append (only the delta, not the full content)
        separator: String inserted between existing text and new text. Default "\\n\\n"
            (markdown-friendly). Pass "" for butt-join, "\\n" for single newline.
        create_if_missing: If True (default) and key does not exist, create it
            with `text` as the initial content. If False, return not_found error.
        tags: Optional tags. Only honored when creating a new key.
        timeout_seconds: Operation timeout (None = no timeout)

    Returns on success:
        {
            "success": True, "operation": "mem_append", "key": str,
            "created": bool,            # True if key was newly created
            "appended_chars": int,      # length of the new fragment
            "total_chars": int,         # length of combined text after append
            "total_bytes": int,         # serialized record size
            "append_count": int         # number of appends to this key (incl. create)
        }

    Errors:
        not_found              key absent and create_if_missing=False
        incompatible_record_type  key exists but is not a vector record
        validation             bad input shape
        embed_failed           embedding routine returned empty
        resource_limit         combined record would exceed MAX_VALUE_BYTES

    Raises:
        MemoryResourceLimitError: If resource limits are exceeded
        MemoryTimeoutError: If operation times out
    """
    if not isinstance(key, str) or not key.strip():
        return _make_result(False, "mem_append", error={
            "type": "validation",
            "message": "key must be a non-empty string",
        })
    if not isinstance(text, str) or not text:
        return _make_result(False, "mem_append", error={
            "type": "validation",
            "message": "text must be a non-empty string",
        })
    if not isinstance(separator, str):
        return _make_result(False, "mem_append", error={
            "type": "validation",
            "message": "separator must be a string",
        })

    try:
        resp = await _with_timeout(
            vec_memory.memory_append_async(
                key=key,
                text=text,
                separator=separator,
                create_if_missing=create_if_missing,
                tags=tags,
            ),
            timeout_seconds,
            "mem_append",
        )
        if not resp.get("success", False):
            _check_resource_limit_error(
                resp,
                "mem_append",
                keys_attempted=1,
                bytes_attempted=len(text.encode("utf-8")),
            )
            return _make_result(False, "mem_append", error=resp.get("error", "append failed"), key=key)

        return _make_result(
            True,
            "mem_append",
            key=key,
            created=resp.get("created", False),
            appended_chars=resp.get("appended_chars", len(text)),
            total_chars=resp.get("total_chars", 0),
            total_bytes=resp.get("total_bytes", 0),
            append_count=resp.get("append_count", 1),
        )

    except (MemoryResourceLimitError, MemoryTimeoutError):
        raise
    except Exception as e:
        _log_error("mem_append failed", key=key, error=str(e))
        return _make_result(False, "mem_append", error=str(e), key=key)


async def mem_replace_section(
    key: str,
    start_marker: str,
    end_marker: str,
    new_content: str,
    inclusive: bool = False,
    create_if_missing: bool = False,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Replace the content of a marked section inside an existing memory entry.

    Locates the first occurrence of `start_marker` followed by the first
    `end_marker` after it, then replaces the region between them with
    `new_content`. Server re-embeds the full document and writes back. Caller
    only sends the new section content, not the surrounding document.

    Convention: use HTML comment markers like "<!-- watchlist:start -->" so
    they remain invisible in rendered markdown. Marker pairs must be unique
    within the document.

    Args:
        key: Memory key containing the document
        start_marker: Opening marker string (must be present in the document)
        end_marker: Closing marker string (must follow start_marker)
        new_content: Replacement content for the region between markers
        inclusive: If False (default), preserve the markers themselves and
            replace only the content between them. If True, replace the markers
            along with the content (effectively deleting them).
        create_if_missing: If True and the marker pair is not found, append a
            new "start_marker + new_content + end_marker" block to the end of
            the document. Default False - strict mode protects against typo'd
            markers silently corrupting the document.
        timeout_seconds: Operation timeout (None = no timeout)

    Returns on success:
        {
            "success": True, "operation": "mem_replace_section", "key": str,
            "section_created": bool,    # True if marker pair was appended (create_if_missing path)
            "replaced_bytes": int,      # bytes of old content that were replaced
            "new_content_chars": int,   # length of the new section content
            "total_chars": int,         # length of full document after edit
            "total_bytes": int,         # serialized record size
            "section_edit_count": int   # number of section edits to this key
        }

    Errors:
        not_found                 key absent
        incompatible_record_type  key holds a raw value, not a vector record
        section_not_found         start_marker not found and create_if_missing=False
        section_unterminated      start_marker found but no end_marker after it
        validation                bad input shape
        embed_failed              embedding routine returned empty
        resource_limit            combined record would exceed MAX_VALUE_BYTES

    Raises:
        MemoryResourceLimitError: If resource limits are exceeded
        MemoryTimeoutError: If operation times out
    """
    if not isinstance(key, str) or not key.strip():
        return _make_result(False, "mem_replace_section", error={
            "type": "validation",
            "message": "key must be a non-empty string",
        })
    if not isinstance(start_marker, str) or not start_marker:
        return _make_result(False, "mem_replace_section", error={
            "type": "validation",
            "message": "start_marker must be a non-empty string",
        })
    if not isinstance(end_marker, str) or not end_marker:
        return _make_result(False, "mem_replace_section", error={
            "type": "validation",
            "message": "end_marker must be a non-empty string",
        })
    if start_marker == end_marker:
        return _make_result(False, "mem_replace_section", error={
            "type": "validation",
            "message": "start_marker and end_marker must differ",
        })
    if not isinstance(new_content, str):
        return _make_result(False, "mem_replace_section", error={
            "type": "validation",
            "message": "new_content must be a string",
        })

    try:
        resp = await _with_timeout(
            vec_memory.memory_replace_section_async(
                key=key,
                start_marker=start_marker,
                end_marker=end_marker,
                new_content=new_content,
                inclusive=inclusive,
                create_if_missing=create_if_missing,
            ),
            timeout_seconds,
            "mem_replace_section",
        )
        if not resp.get("success", False):
            _check_resource_limit_error(
                resp,
                "mem_replace_section",
                keys_attempted=1,
                bytes_attempted=len(new_content.encode("utf-8")),
            )
            return _make_result(
                False,
                "mem_replace_section",
                error=resp.get("error", "replace_section failed"),
                key=key,
            )

        return _make_result(
            True,
            "mem_replace_section",
            key=key,
            section_created=resp.get("section_created", False),
            replaced_bytes=resp.get("replaced_bytes", 0),
            new_content_chars=resp.get("new_content_chars", len(new_content)),
            total_chars=resp.get("total_chars", 0),
            total_bytes=resp.get("total_bytes", 0),
            section_edit_count=resp.get("section_edit_count", 1),
        )

    except (MemoryResourceLimitError, MemoryTimeoutError):
        raise
    except Exception as e:
        _log_error("mem_replace_section failed", key=key, error=str(e))
        return _make_result(False, "mem_replace_section", error=str(e), key=key)


def _old_service_error(error: Any) -> Optional[Dict[str, Any]]:
    """An error naming the fix when the running memory service predates the action, else None."""
    # The service reports unknown methods with code resource_limit, so this must run before _check_resource_limit_error.
    if isinstance(error, dict) and error.get("type") == "unknown_method":
        return {
            "type": "unknown_method",
            "message": f"{error.get('message', 'Unknown method')}: the running memory service predates this action; "
                       "restart the memory service (tools/memory_service.py) to load it",
        }
    return None


async def mem_prepend(
    key: str,
    text: str,
    separator: str = "\n\n",
    create_if_missing: bool = True,
    tags: Optional[List[str]] = None,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Put text before an entry's existing text, server-side (the mirror of mem_append)."""
    if not isinstance(key, str) or not key.strip():
        return _make_result(False, "mem_prepend", error={"type": "validation", "message": "key must be a non-empty string"})
    if not isinstance(text, str) or not text:
        return _make_result(False, "mem_prepend", error={"type": "validation", "message": "text must be a non-empty string"})
    if not isinstance(separator, str):
        return _make_result(False, "mem_prepend", error={"type": "validation", "message": "separator must be a string"})

    try:
        resp = await _with_timeout(
            vec_memory.memory_prepend_async(
                key=key, text=text, separator=separator, create_if_missing=create_if_missing, tags=tags,
            ),
            timeout_seconds,
            "mem_prepend",
        )
        if not resp.get("success", False):
            outdated = _old_service_error(resp.get("error"))
            if outdated:
                return _make_result(False, "mem_prepend", error=outdated, key=key)
            _check_resource_limit_error(resp, "mem_prepend", keys_attempted=1, bytes_attempted=len(text.encode("utf-8")))
            return _make_result(False, "mem_prepend", error=resp.get("error", "prepend failed"), key=key)

        return _make_result(
            True,
            "mem_prepend",
            key=key,
            created=resp.get("created", False),
            prepended_chars=resp.get("prepended_chars", len(text)),
            total_chars=resp.get("total_chars", 0),
            total_bytes=resp.get("total_bytes", 0),
            prepend_count=resp.get("prepend_count", 1),
        )

    except (MemoryResourceLimitError, MemoryTimeoutError):
        raise
    except Exception as e:
        _log_error("mem_prepend failed", key=key, error=str(e))
        return _make_result(False, "mem_prepend", error=str(e), key=key)


async def mem_edit(
    key: str,
    edits: List[Dict[str, Any]],
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Exact-text replacements inside an entry, server-side: each old_text must match once unless replace_all; all-or-nothing."""
    if not isinstance(key, str) or not key.strip():
        return _make_result(False, "mem_edit", error={"type": "validation", "message": "key must be a non-empty string"})
    if not isinstance(edits, list) or not edits or not all(isinstance(e, dict) for e in edits):
        return _make_result(False, "mem_edit", error={"type": "validation", "message": "edits must be a non-empty list of {old_text, new_text, replace_all}"})

    try:
        resp = await _with_timeout(vec_memory.memory_edit_async(key=key, edits=edits), timeout_seconds, "mem_edit")
        if not resp.get("success", False):
            outdated = _old_service_error(resp.get("error"))
            if outdated:
                return _make_result(False, "mem_edit", error=outdated, key=key)
            new_bytes = sum(len(str(e.get("new_text", "")).encode("utf-8")) for e in edits)
            _check_resource_limit_error(resp, "mem_edit", keys_attempted=1, bytes_attempted=new_bytes)
            return _make_result(False, "mem_edit", error=resp.get("error", "edit failed"), key=key)

        fields = ("changes_made", "edits_applied", "replacements", "total_chars", "total_bytes", "edit_count")
        return _make_result(True, "mem_edit", key=key, **{f: resp[f] for f in fields if f in resp})

    except (MemoryResourceLimitError, MemoryTimeoutError):
        raise
    except Exception as e:
        _log_error("mem_edit failed", key=key, error=str(e))
        return _make_result(False, "mem_edit", error=str(e), key=key)


_GET_FIELDS_CHARS = 600  # mem_get's own fields and note, around text and meta


def _fit_json(text: str, budget: int) -> str:
    """The longest start of text whose JSON form is at most budget chars."""
    def size(end):
        return len(json.dumps(text[:end], ensure_ascii=False))

    if size(len(text)) <= budget:
        return text
    low, high = 1, max(1, min(len(text), budget))  # escaping only makes text longer
    while low < high:
        middle = (low + high + 1) // 2
        if size(middle) <= budget:
            low = middle
        else:
            high = middle - 1
    return text[:low]


async def mem_get(
    key: str,
    offset: int = 0,
    max_chars: int = 0,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    response_chars: int = 0,
) -> Dict[str, Any]:
    """
    Retrieve a vector memory entry by key, with optional character-range paging.

    Args:
        key: Key of the memory entry to retrieve
        offset: Starting character offset into the stored text (default 0)
        max_chars: Maximum characters to return (0 = all remaining from offset)
        timeout_seconds: Operation timeout (None = no timeout)
        response_chars: Size limit for the whole reply as JSON (0 = none). The MCP tool passes the
            server's output cap; a text cut for it comes with a _note.

    Returns on success:
        {
            "success": True, "operation": "mem_get", "key": str,
            "text": str, "meta": Optional[Dict],
            "_total_chars": int, "_offset": int, "_returned_chars": int,
            "_next_offset": Optional[int],  # present only if more data exists
            "_note": Optional[str]  # present only if response_chars cut the text
        }
    """
    if not isinstance(key, str) or not key.strip():
        return _make_result(False, "mem_get", error={
            "type": "validation",
            "message": "key must be a non-empty string",
        })

    try:
        get_resp = await _with_timeout(
            vec_memory.memory_get(key),
            timeout_seconds,
            "mem_get"
        )

        if not get_resp.get("success", False):
            error_msg = get_resp.get("error", "key not found")
            is_service_error = isinstance(error_msg, str) and error_msg.startswith("service error:")
            return _make_result(False, "mem_get", error={
                "type": "service" if is_service_error else "not_found",
                "message": str(error_msg),
                "key": key,
            }, key=key)

        full_text = get_resp.get("text")
        if not isinstance(full_text, str):
            full_text = ""
        total = len(full_text)

        try:
            start = max(0, int(offset or 0))
        except (TypeError, ValueError):
            start = 0
        if start > total:
            start = total

        try:
            requested_max = int(max_chars) if max_chars else 0
        except (TypeError, ValueError):
            requested_max = 0

        sliced = full_text[start:start + requested_max] if requested_max > 0 else full_text[start:]
        meta = get_resp.get("meta")
        wanted = len(sliced)
        if response_chars > 0 and sliced:
            around = len(json.dumps({"key": key, "meta": meta}, ensure_ascii=False, default=str)) + _GET_FIELDS_CHARS
            sliced = _fit_json(sliced, response_chars - around)
        end = start + len(sliced)

        extras = {
            "_total_chars": total,
            "_offset": start,
            "_returned_chars": len(sliced),
        }
        if end < total:
            extras["_next_offset"] = end
        if len(sliced) < wanted:
            extras["_note"] = (
                f"Only part of the entry fits one reply: this is {start}-{end} of {total} chars, read on with offset={end}. "
                "Never store this part under the same key, the rest would be lost; edit, append and prepend change an entry in place."
            )

        return _make_result(
            True, "mem_get",
            key=key,
            text=sliced,
            meta=meta,
            **extras,
        )

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_get failed", key=key, error=str(e))
        return _make_result(False, "mem_get", error=str(e), key=key)


RERANK_CAP = 40  # single-slot cross-encoder: rerank at most this many candidates, append the rest in fused order


async def _legacy_search_candidates(
    query: str,
    fetch_k: int,
    tags: Optional[List[str]],
    prefix: str,
    exclude_trash: bool,
    timeout_seconds: Optional[float],
) -> List[Dict[str, Any]]:
    """Dense-only candidates from a memory service that predates search_hybrid, filtered client-side."""
    resp = await _with_timeout(vec_memory.memory_search(query=query, top_k=fetch_k), timeout_seconds, "mem_search")
    if not resp.get("success", False):
        raise RuntimeError(resp.get("error", "memory_search failed"))
    tag_set = {t.lower() for t in tags or []}
    hide_trash = exclude_trash and not prefix.startswith("trash:")
    out = []
    for item in resp.get("results", []):
        key = item.get("key", "")
        if prefix and not key.startswith(prefix):
            continue
        if hide_trash and key.startswith("trash:"):
            continue
        if tag_set and not tag_set <= {str(t).lower() for t in (item.get("meta") or {}).get("tags", [])}:
            continue
        out.append(item)
    return out


async def mem_search(
    query: str,
    top_k: int = DEFAULT_SEARCH_TOP_K,
    summary: bool = True,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    preprocess: bool = False,
    tags: Optional[List[str]] = None,
    rerank: bool = False,
    prefix: str = "",
    exclude_trash: bool = True,
) -> Dict[str, Any]:
    """
    Hybrid search over memories: dense + BM25 candidates, filtered before ranking.

    Args:
        query: Search query text (embedded for the dense leg, tokenized for BM25)
        top_k: Maximum number of results to return
        summary: If True (default), return only keys/scores/previews (200 chars).
                 If False, return full text content.
        timeout_seconds: Operation timeout (None = no timeout)
        preprocess: If True, apply the legacy synonym expansion before searching.
                    Default False; it measurably hurts ranking with Qwen embeddings.
        tags: Optional list of tags to filter results (entry must have ALL specified tags).
        rerank: If True, reorder the top RERANK_CAP candidates with the cross-encoder
                (requires a running reranker; default False, optional). On failure the
                fused order is kept and the response carries rerank_error.
        prefix: Only keys starting with this prefix.
        exclude_trash: Hide trash: keys (default True) unless prefix starts with 'trash:'.

    Returns:
        {
            "success": True,
            "operation": "mem_search",
            "query": str,
            "items": [
                {
                    "key": str,
                    "similarity": float,  # true cosine, also for keyword-only hits
                    "bm25": float,  # only when the keyword leg matched
                    "rerank_score": float,  # only when reranked
                    "preview": str  # (summary=True) or "text": str (summary=False)
                },
                ...
            ],
            "truncated": bool,  # True if more candidates exist beyond top_k
            "candidates": int,
            "reranked": bool,
            "rerank_error": str  # only when rerank was requested and failed
        }

    Raises:
        MemoryTimeoutError: If operation times out
    """
    if not isinstance(query, str) or not query.strip():
        return _make_result(False, "mem_search", error={
            "type": "validation",
            "message": "query must be a non-empty string",
        })

    top_k = max(1, min(int(top_k), 1000))
    prefix = prefix or ""

    # Legacy synonym expansion: measured to hurt ranking with the Qwen embedder, so off by default.
    search_query = query
    if preprocess and QUERY_PREPROCESS_AVAILABLE:
        try:
            normalized_query, _, expanded_tokens = preprocess_query(query)
            search_query = " ".join(expanded_tokens) if expanded_tokens else normalized_query
        except Exception as e:
            _log_warn("Query preprocessing failed, using original", error=str(e))

    try:
        n_each = max(12, top_k * 2)
        hyb = await _with_timeout(
            vec_memory.search_hybrid_async(
                search_query, n_dense=n_each, n_lex=n_each, tags=tags, prefix=prefix, exclude_trash=exclude_trash,
            ),
            timeout_seconds,
            "mem_search",
        )
        if hyb.get("unsupported"):
            # Old service filters nothing server-side: widen the dense fetch when filters must be applied here.
            fetch_k = 1000 if (tags or prefix) else n_each * 2
            results = await _legacy_search_candidates(
                search_query, fetch_k, tags, prefix, exclude_trash, timeout_seconds,
            )
        elif not hyb.get("success", False):
            return _make_result(False, "mem_search", error=hyb.get("error", "search_hybrid failed"))
        else:
            results = hyb.get("items", [])

        reranked = False
        rerank_error: Optional[str] = None
        if rerank and results:
            head, tail = results[:RERANK_CAP], results[RERANK_CAP:]
            try:
                from tools.memory.qwen_client import rerank_async
                docs = [(r.get("key", "") + " \n " + (r.get("text") or ""))[:1200] for r in head]
                scored = await rerank_async(query, docs, top_k=None)
                order = list(dict.fromkeys(idx for idx, _ in scored if 0 <= idx < len(head)))
                for idx, score in scored:
                    if 0 <= idx < len(head):
                        head[idx]["rerank_score"] = score
                seen = set(order)
                head = [head[i] for i in order] + [r for i, r in enumerate(head) if i not in seen]
                reranked = True
            except Exception as e:
                rerank_error = str(e)[:300]
                _log_warn("rerank failed, keeping fused order", error=rerank_error)
            results = head + tail

        raw_items = results[:top_k]
        if summary:
            items = []
            for item in raw_items:
                text = item.get("text", "") or ""
                entry: Dict[str, Any] = {
                    "key": item.get("key", ""),
                    "similarity": round(float(item.get("similarity", 0.0)), 4),
                    "preview": text[:200] + ("..." if len(text) > 200 else ""),
                    "tags": (item.get("meta") or {}).get("tags", []),
                }
                if item.get("bm25"):
                    entry["bm25"] = item["bm25"]
                if "rerank_score" in item:
                    entry["rerank_score"] = round(float(item["rerank_score"]), 4)
                items.append(entry)
        else:
            items = raw_items

        extra = {"rerank_error": rerank_error} if rerank_error else {}
        return _make_result(
            True, "mem_search",
            query=query,
            items=items,
            truncated=len(results) > top_k,
            candidates=len(results),
            reranked=reranked,
            **extra,
        )

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_search failed", query=query[:50], error=str(e))
        return _make_result(False, "mem_search", error=str(e))


async def mem_delete(
    key: str,
    hard: bool = False,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Delete a memory entry by key.

    By default, performs a soft delete (moves to trash: prefix).
    With hard=True, permanently deletes the entry.

    Args:
        key: Key of the memory entry to delete
        hard: If True, permanently delete; if False, soft delete to trash
        timeout_seconds: Operation timeout (None = no timeout)

    Returns:
        {
            "success": True,
            "operation": "mem_delete",
            "key": str,
            "hard": bool,
            "deleted": bool  # True if key existed and was deleted
        }

    Raises:
        MemoryTimeoutError: If operation times out
    """
    if not isinstance(key, str) or not key.strip():
        return _make_result(False, "mem_delete", error={
            "type": "validation",
            "message": "key must be a non-empty string",
        })

    if key.startswith("trash:"):
        hard = True  # soft-deleting a trash entry would only nest it as trash:trash:...

    try:
        # FIXED: Use delete_async for exact key match instead of memory_clear(prefix=)
        # memory_clear uses prefix matching which causes silent data loss:
        #   Keys: "user:123", "user:1234"
        #   memory_clear(prefix="user:123") deletes BOTH keys!
        
        # First check if key exists
        record = await _with_timeout(
            vec_memory.get_record_async(key),
            timeout_seconds,
            "mem_delete.check"
        )
        
        if not isinstance(record, dict) or "embedding" not in record:
            # Key doesn't exist
            return _make_result(
                True, "mem_delete",
                key=key,
                hard=hard,
                deleted=False,
            )
        
        # Soft delete: move to trash first
        if not hard:
            text = record.get("text", "") or ""
            embedding = record.get("embedding", [])
            trash_key = f"trash:{key}"
            await _with_timeout(
                vec_memory.set_vector_async(trash_key, text, embedding),
                timeout_seconds,
                "mem_delete.trash"
            )
        
        # Now delete the exact key
        deleted = await _with_timeout(
            vec_memory.delete_async(key),
            timeout_seconds,
            "mem_delete"
        )

        return _make_result(
            True, "mem_delete",
            key=key,
            hard=hard,
            deleted=bool(deleted),
        )

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_delete failed", key=key, error=str(e))
        return _make_result(False, "mem_delete", error=str(e), key=key)


async def mem_list(
    prefix: str = "",
    limit: int = DEFAULT_LIST_LIMIT,
    sort_by: str = "",
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    tags: Optional[List[str]] = None,
    exclude_trash: bool = False,
) -> Dict[str, Any]:
    """
    List memory entries with optional prefix and tag filters.
    Filters run in the service before the limit; exclude_trash hides trash: keys unless prefix starts with trash:.

    Args:
        prefix: Only return keys starting with this prefix
        limit: Maximum number of entries to return
        sort_by: "date" (newest first), "key" (alphabetical), or "" (no sort)
        timeout_seconds: Operation timeout (None = no timeout)
        tags: Optional list of tags to filter results (entry must have ALL specified tags)

    Returns:
        {
            "success": True,
            "operation": "mem_list",
            "prefix": str,
            "results": [
                {
                    "key": str,
                    "meta": Optional[Dict],
                    "preview": str  # First 200 chars of text
                },
                ...
            ],
            "truncated": bool  # True if more results exist beyond limit
        }

    Raises:
        MemoryTimeoutError: If operation times out
    """
    limit = max(1, min(int(limit), 100000))
    prefix = prefix or ""

    try:
        list_resp = await _with_timeout(
            vec_memory.memory_list(prefix=prefix, limit=limit, sort_by=sort_by, tags=tags, exclude_trash=exclude_trash),
            timeout_seconds,
            "mem_list"
        )

        if not list_resp.get("success", False):
            return _make_result(False, "mem_list", error=list_resp.get("error", "memory_list failed"))

        results = list_resp.get("results", [])
        truncated = bool(list_resp.get("truncated", False))
        total = list_resp.get("total")

        if (tags or exclude_trash) and not list_resp.get("filtered"):
            # Service predates server-side filters: fetch all it allows and filter here.
            full = await _with_timeout(
                vec_memory.memory_list(prefix=prefix, limit=100000, sort_by=sort_by),
                timeout_seconds,
                "mem_list"
            )
            tag_set = {t.lower() for t in tags or []}
            hide_trash = exclude_trash and not prefix.startswith("trash:")
            results = [
                r for r in full.get("results", [])
                if not (hide_trash and r.get("key", "").startswith("trash:"))
                and tag_set <= {str(t).lower() for t in (r.get("meta") or {}).get("tags", [])}
            ]
            total = len(results)
            truncated = total > limit or bool(full.get("truncated", False))
            results = results[:limit]

        return _make_result(
            True, "mem_list",
            prefix=prefix,
            results=results,  # FIXED: consumers expect "results" not "items"
            truncated=truncated,
            total=total,
        )

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_list failed", prefix=prefix, error=str(e))
        return _make_result(False, "mem_list", error=str(e))


# ============================================================
# Batch Operations (Atomic)
# ============================================================

async def mem_batch_add(
    items: List[Dict[str, Any]],
    overwrite: bool = False,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 3,
) -> Dict[str, Any]:
    """
    Atomically add multiple memory entries in a single operation.

    All items are validated and embedded, then stored in a single atomic
    batch operation. If any item fails validation or the batch exceeds
    resource limits, NO items are stored.

    Args:
        items: List of dicts, each with:
            - key: str (required)
            - text: str (required)
            - meta: Optional[Dict]
        overwrite: If True, replace existing entries with same keys
        timeout_seconds: Operation timeout (None = no timeout)

    Returns:
        {
            "success": True,
            "operation": "mem_batch_add",
            "total": int,
            "stored": int,
            "keys": List[str]
        }

        Or on error:
        {
            "success": False,
            "operation": "mem_batch_add",
            "error": {
                "type": "resource_limit" | "validation" | "service",
                "message": str,
                "keys_attempted": int,
                "bytes_attempted": int,
                ...
            }
        }

    Raises:
        MemoryResourceLimitError: If resource limits are exceeded
        MemoryTimeoutError: If operation times out
    """
    if not items:
        return _make_result(True, "mem_batch_add", total=0, stored=0, keys=[])

    # FIXED: Check batch size limit to prevent OOM attacks
    if len(items) > MAX_BATCH_SIZE:
        return _make_result(False, "mem_batch_add", error={
            "type": "resource_limit",
            "message": f"Batch size {len(items)} exceeds maximum {MAX_BATCH_SIZE}",
            "limit_type": "max_batch_size",
            "current": len(items),
            "limit": MAX_BATCH_SIZE,
        })

    # Validate all items first
    validated_items = []
    total_bytes = 0

    for i, item in enumerate(items):
        key = item.get("key")
        text = item.get("text")

        if not isinstance(key, str) or not key.strip():
            return _make_result(False, "mem_batch_add", error={
                "type": "validation",
                "message": f"Item {i}: key must be a non-empty string",
                "item_index": i,
            })

        if not isinstance(text, str) or not text.strip():
            return _make_result(False, "mem_batch_add", error={
                "type": "validation",
                "message": f"Item {i}: text must be a non-empty string",
                "item_index": i,
                "key": key,
            })

        validated_items.append({
            "key": key.strip(),
            "text": text,
            "meta": item.get("meta"),
        })
        total_bytes += len(text.encode('utf-8'))

    try:
        # Check which keys already exist (if not overwriting)
        if not overwrite:
            all_keys = await _with_timeout(
                vec_memory.keys_async(),
                timeout_seconds,
                "mem_batch_add.keys"
            )
            existing = set(all_keys)
            conflicts = [item["key"] for item in validated_items if item["key"] in existing]

            if conflicts:
                return _make_result(False, "mem_batch_add", error={
                    "type": "already_exists",
                    "message": f"{len(conflicts)} key(s) already exist (use overwrite=True to replace)",
                    "conflicting_keys": conflicts[:10],  # Limit to first 10
                    "conflict_count": len(conflicts),
                })

        # Server-side batch embed + write (token-budget packed, long-text safe)
        batch_items = [{"key": item["key"], "text": item["text"]} for item in validated_items]
        result = await _with_timeout(
            vec_memory.batch_set_vector_async(batch_items),
            timeout_seconds,
            "mem_batch_add.batch_set_vector"
        )

        if isinstance(result, dict) and result.get("error"):
            err = result["error"]
            if isinstance(err, dict) and err.get("type") == "resource_limit":
                raise MemoryResourceLimitError(
                    message=err.get("message", "Resource limit exceeded"),
                    operation="mem_batch_add",
                    keys_attempted=len(validated_items),
                    bytes_attempted=total_bytes,
                )
            return _make_result(False, "mem_batch_add", error=err)

        set_count = result.get("written", 0) if isinstance(result, dict) else 0
        errors = result.get("errors", []) if isinstance(result, dict) else []

        if set_count == 0 and len(validated_items) > 0 and not errors:
            stats = await vec_memory.get_stats_async()
            raise MemoryResourceLimitError(
                message="Batch add failed - possible resource limit exceeded",
                operation="mem_batch_add",
                keys_attempted=len(validated_items),
                bytes_attempted=total_bytes,
                current=stats.get("total_keys") if stats else None,
                limit=stats.get("max_keys") if stats else None,
            )

        stored_keys = [item["key"] for item in validated_items[:set_count]]

        return _make_result(
            True, "mem_batch_add",
            total=len(validated_items),
            stored=set_count,
            keys=stored_keys,
        )

    except (MemoryResourceLimitError, MemoryTimeoutError):
        raise
    except Exception as e:
        _log_error("mem_batch_add failed", count=len(items), error=str(e))
        return _make_result(False, "mem_batch_add", error={
            "type": "service",
            "message": str(e),
            "keys_attempted": len(validated_items),
            "bytes_attempted": total_bytes,
        })


async def mem_batch_delete(
    keys: List[str],
    hard: bool = False,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 2,
) -> Dict[str, Any]:
    """
    Atomically delete multiple memory entries in a single operation.

    Args:
        keys: List of keys to delete
        hard: If True, permanently delete; if False, soft delete to trash
        timeout_seconds: Operation timeout (None = no timeout)

    Returns:
        {
            "success": True,
            "operation": "mem_batch_delete",
            "total": int,
            "deleted": int,
            "deleted_keys": List[str],
            "hard": bool
        }

    Raises:
        MemoryTimeoutError: If operation times out
    """
    if not keys:
        return _make_result(True, "mem_batch_delete", total=0, deleted=0, deleted_keys=[], hard=hard)

    # Validate keys
    valid_keys = []
    for key in keys:
        if isinstance(key, str) and key.strip():
            valid_keys.append(key.strip())

    if not valid_keys:
        return _make_result(False, "mem_batch_delete", error={
            "type": "validation",
            "message": "No valid keys provided",
        })

    try:
        # Use atomic batch delete
        deleted = await _with_timeout(
            vec_memory.atomic_batch_delete_async(valid_keys),
            timeout_seconds,
            "mem_batch_delete"
        )

        deleted_keys = deleted if isinstance(deleted, list) else []

        return _make_result(
            True, "mem_batch_delete",
            total=len(valid_keys),
            deleted=len(deleted_keys),
            deleted_keys=deleted_keys,
            hard=hard,
        )

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_batch_delete failed", count=len(keys), error=str(e))
        return _make_result(False, "mem_batch_delete", error=str(e), total=len(valid_keys))


# ============================================================
# Utility Operations
# ============================================================

async def mem_rename(
    old_key: str,
    new_key: str,
    overwrite: bool = False,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Atomically rename a memory entry.

    Args:
        old_key: Current key of the entry
        new_key: New key to rename to
        overwrite: If True, replace existing entry at new_key
        timeout_seconds: Operation timeout (None = no timeout)

    Returns:
        {
            "success": True,
            "operation": "mem_rename",
            "old_key": str,
            "new_key": str
        }

    Raises:
        MemoryTimeoutError: If operation times out
    """
    if not isinstance(old_key, str) or not old_key.strip():
        return _make_result(False, "mem_rename", error={
            "type": "validation",
            "message": "old_key must be a non-empty string",
        })

    if not isinstance(new_key, str) or not new_key.strip():
        return _make_result(False, "mem_rename", error={
            "type": "validation",
            "message": "new_key must be a non-empty string",
        })

    try:
        ok = await _with_timeout(
            vec_memory.atomic_rename_async(old_key, new_key, overwrite),
            timeout_seconds,
            "mem_rename"
        )

        if not ok:
            return _make_result(False, "mem_rename", error={
                "type": "not_found",
                "message": "Rename failed (source not found or target exists without overwrite)",
                "old_key": old_key,
                "new_key": new_key,
            })

        return _make_result(True, "mem_rename", old_key=old_key, new_key=new_key)

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_rename failed", old_key=old_key, new_key=new_key, error=str(e))
        return _make_result(False, "mem_rename", error=str(e), old_key=old_key, new_key=new_key)


async def mem_stats(
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Get memory service statistics and resource usage.

    Args:
        timeout_seconds: Operation timeout (None = no timeout)

    Returns:
        {
            "success": True,
            "operation": "mem_stats",
            "stats": {
                "total_keys": int,
                "max_keys": int,
                "total_bytes": int,
                "max_total_bytes": int,
                "max_value_bytes": int,
                ...
            }
        }

    Raises:
        MemoryTimeoutError: If operation times out
    """
    try:
        stats = await _with_timeout(
            vec_memory.get_stats_async(),
            timeout_seconds,
            "mem_stats"
        )

        if not stats:
            return _make_result(False, "mem_stats", error={
                "type": "service",
                "message": "Failed to get stats from memory service",
            })

        return _make_result(True, "mem_stats", stats=stats)

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_stats failed", error=str(e))
        return _make_result(False, "mem_stats", error=str(e))


async def mem_force_save(
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Force an immediate save of memory to disk.

    Useful before operations that might crash or for manual checkpointing.

    Args:
        timeout_seconds: Operation timeout (None = no timeout)

    Returns:
        {
            "success": True,
            "operation": "mem_force_save"
        }

    Raises:
        MemoryTimeoutError: If operation times out
    """
    try:
        ok = await _with_timeout(
            vec_memory.force_save_async(),
            timeout_seconds,
            "mem_force_save"
        )

        if not ok:
            return _make_result(False, "mem_force_save", error={
                "type": "service",
                "message": "Save failed",
            })

        return _make_result(True, "mem_force_save")

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_force_save failed", error=str(e))
        return _make_result(False, "mem_force_save", error=str(e))


async def mem_clear_prefix(
    prefix: str,
    hard: bool = False,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 2,
) -> Dict[str, Any]:
    """
    Delete all entries with keys starting with the given prefix.

    Args:
        prefix: Key prefix to match
        hard: If True, permanently delete; if False, soft delete to trash
        timeout_seconds: Operation timeout (None = no timeout)

    Returns:
        {
            "success": True,
            "operation": "mem_clear_prefix",
            "prefix": str,
            "cleared": List[str],
            "hard": bool
        }

    Raises:
        MemoryTimeoutError: If operation times out
    """
    if not isinstance(prefix, str):
        return _make_result(False, "mem_clear_prefix", error={
            "type": "validation",
            "message": "prefix must be a string",
        })

    try:
        clear_resp = await _with_timeout(
            vec_memory.memory_clear(prefix=prefix, hard=hard),
            timeout_seconds,
            "mem_clear_prefix"
        )

        if not clear_resp.get("success", False):
            return _make_result(False, "mem_clear_prefix", error=clear_resp.get("error", "clear failed"), prefix=prefix)

        return _make_result(
            True, "mem_clear_prefix",
            prefix=prefix,
            cleared=clear_resp.get("cleared", []),
            hard=bool(clear_resp.get("hard", hard)),
        )

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_clear_prefix failed", prefix=prefix, error=str(e))
        return _make_result(False, "mem_clear_prefix", error=str(e), prefix=prefix)


# ============================================================
# Health & Diagnostics Operations
# ============================================================

async def mem_health(
    timeout_seconds: Optional[float] = 2.0,
) -> Dict[str, Any]:
    """
    Lightweight health check for memory service.

    Args:
        timeout_seconds: Operation timeout (default 2s for health checks)

    Returns:
        {
            "success": True,
            "operation": "mem_health",
            "healthy": bool,
            "status": str,
            "memory_count": int,
            "uptime_seconds": float
        }
    """
    try:
        health_resp = await _with_timeout(
            vec_memory.health_async(),
            timeout_seconds,
            "mem_health"
        )

        if not health_resp.get("healthy", False):
            return _make_result(False, "mem_health", error=health_resp.get("error", "unhealthy"))

        return _make_result(
            True, "mem_health",
            healthy=True,
            status=health_resp.get("status", "ok"),
            memory_count=health_resp.get("memory_count", 0),
            uptime_seconds=health_resp.get("uptime_seconds", 0),
        )

    except MemoryTimeoutError:
        return _make_result(False, "mem_health", error="health check timeout", healthy=False)
    except Exception as e:
        _log_error("mem_health failed", error=str(e))
        return _make_result(False, "mem_health", error=str(e), healthy=False)


async def mem_search_keys(
    query: str,
    top_k: int = DEFAULT_SEARCH_TOP_K,
    threshold: float = 0.0,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Prefetch-only semantic search - returns only keys and scores.

    Useful for checking relevance before fetching full content,
    or for building custom retrieval pipelines.

    Args:
        query: Search query text (will be embedded)
        top_k: Maximum number of results to return
        threshold: Minimum similarity threshold (0.0 to 1.0)
        timeout_seconds: Operation timeout (None = no timeout)

    Returns:
        {
            "success": True,
            "operation": "mem_search_keys",
            "query": str,
            "items": [{"key": str, "similarity": float}, ...]
        }
    """
    if not isinstance(query, str) or not query.strip():
        return _make_result(False, "mem_search_keys", error={
            "type": "validation",
            "message": "query must be a non-empty string",
        })

    top_k = max(1, min(int(top_k), 1000))
    threshold = max(0.0, min(float(threshold), 1.0))

    try:
        search_resp = await _with_timeout(
            vec_memory.search_keys_async(query=query, top_k=top_k, threshold=threshold),
            timeout_seconds,
            "mem_search_keys"
        )

        if not search_resp.get("success", False):
            return _make_result(False, "mem_search_keys", error=search_resp.get("error", "search failed"))

        return _make_result(
            True, "mem_search_keys",
            query=query,
            items=search_resp.get("items", []),
        )

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_search_keys failed", query=query[:50], error=str(e))
        return _make_result(False, "mem_search_keys", error=str(e))


# ============================================================
# Episodic Memory Operations
# ============================================================

async def mem_record_episode(
    actor: str,
    action: str,
    content: str,
    context: Optional[str] = None,
    importance: float = 0.5,
    tags: Optional[List[str]] = None,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Record an episodic memory entry.

    Episodic memories capture events in actor-action-content format,
    enabling temporal queries and narrative reconstruction.

    Args:
        actor: Who performed the action (e.g., "user", "assistant", "system")
        action: What was done (e.g., "asked", "created", "modified")
        content: The content or result of the action
        context: Optional context for the action
        importance: Importance score 0.0-1.0 (default 0.5)
        tags: Optional list of tags for categorization
        timeout_seconds: Operation timeout

    Returns:
        {
            "success": True,
            "operation": "mem_record_episode",
            "key": str  # The generated episode key
        }
    """
    if not isinstance(actor, str) or not actor.strip():
        return _make_result(False, "mem_record_episode", error={
            "type": "validation",
            "message": "actor must be a non-empty string",
        })

    if not isinstance(action, str) or not action.strip():
        return _make_result(False, "mem_record_episode", error={
            "type": "validation",
            "message": "action must be a non-empty string",
        })

    if not isinstance(content, str) or not content.strip():
        return _make_result(False, "mem_record_episode", error={
            "type": "validation",
            "message": "content must be a non-empty string",
        })

    importance = max(0.0, min(float(importance), 1.0))

    try:
        resp = await _with_timeout(
            vec_memory.record_episode_async(
                actor=actor.strip(),
                action=action.strip(),
                content=content,
                context=context,
                importance=importance,
                tags=tags or []
            ),
            timeout_seconds,
            "mem_record_episode"
        )

        if not resp.get("success", False):
            return _make_result(False, "mem_record_episode", error=resp.get("error", "record failed"))

        return _make_result(True, "mem_record_episode", key=resp.get("key", ""))

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_record_episode failed", actor=actor, action=action, error=str(e))
        return _make_result(False, "mem_record_episode", error=str(e))


async def mem_get_episodes(
    actor: Optional[str] = None,
    action: Optional[str] = None,
    limit: int = 20,
    since_hours: Optional[float] = None,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Retrieve episodic memories with optional filtering.

    Args:
        actor: Filter by actor (optional)
        action: Filter by action (optional)
        limit: Maximum number of episodes to return
        since_hours: Only return episodes from the last N hours
        timeout_seconds: Operation timeout

    Returns:
        {
            "success": True,
            "operation": "mem_get_episodes",
            "episodes": [
                {
                    "key": str,
                    "actor": str,
                    "action": str,
                    "content": str,
                    "context": str | None,
                    "importance": float,
                    "tags": List[str],
                    "timestamp": float,
                    "recency": str
                },
                ...
            ]
        }
    """
    limit = max(1, min(int(limit), 1000))

    try:
        resp = await _with_timeout(
            vec_memory.get_episodes_async(
                actor=actor,
                action=action,
                limit=limit,
                since_hours=since_hours
            ),
            timeout_seconds,
            "mem_get_episodes"
        )

        if not resp.get("success", False):
            return _make_result(False, "mem_get_episodes", error=resp.get("error", "get failed"))

        return _make_result(True, "mem_get_episodes", episodes=resp.get("episodes", []))

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_get_episodes failed", error=str(e))
        return _make_result(False, "mem_get_episodes", error=str(e))


# ============================================================
# Sequential Thinking Operations
# ============================================================

async def mem_record_thought(
    session_id: str,
    thought: str,
    thought_number: int,
    total_thoughts: int,
    next_action: Optional[str] = None,
    is_revision: bool = False,
    revises_thought: Optional[int] = None,
    branch_from: Optional[int] = None,
    branch_id: Optional[str] = None,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Record a thought in a sequential thinking session.

    Supports branching and revision for complex reasoning chains.

    Args:
        session_id: Unique identifier for the thinking session
        thought: The thought content
        thought_number: Position in the thought sequence (1-indexed)
        total_thoughts: Expected total thoughts (can be updated)
        next_action: Optional description of what comes next
        is_revision: True if this revises a previous thought
        revises_thought: Which thought number this revises
        branch_from: Create a branch starting from this thought number
        branch_id: Identifier for this branch
        timeout_seconds: Operation timeout

    Returns:
        {
            "success": True,
            "operation": "mem_record_thought",
            "key": str  # The generated thought key
        }
    """
    if not isinstance(session_id, str) or not session_id.strip():
        return _make_result(False, "mem_record_thought", error={
            "type": "validation",
            "message": "session_id must be a non-empty string",
        })

    if not isinstance(thought, str) or not thought.strip():
        return _make_result(False, "mem_record_thought", error={
            "type": "validation",
            "message": "thought must be a non-empty string",
        })

    if thought_number < 1:
        return _make_result(False, "mem_record_thought", error={
            "type": "validation",
            "message": "thought_number must be >= 1",
        })

    try:
        resp = await _with_timeout(
            vec_memory.record_thought_async(
                session_id=session_id.strip(),
                thought=thought,
                thought_number=int(thought_number),
                total_thoughts=int(total_thoughts),
                next_action=next_action,
                is_revision=bool(is_revision),
                revises_thought=revises_thought,
                branch_from=branch_from,
                branch_id=branch_id
            ),
            timeout_seconds,
            "mem_record_thought"
        )

        if not resp.get("success", False):
            return _make_result(False, "mem_record_thought", error=resp.get("error", "record failed"))

        return _make_result(True, "mem_record_thought", key=resp.get("key", ""))

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_record_thought failed", session_id=session_id, error=str(e))
        return _make_result(False, "mem_record_thought", error=str(e))


async def mem_get_session_thoughts(
    session_id: str,
    branch_id: Optional[str] = None,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Retrieve all thoughts from a thinking session.

    Args:
        session_id: The thinking session identifier
        branch_id: Optional branch to filter by
        timeout_seconds: Operation timeout

    Returns:
        {
            "success": True,
            "operation": "mem_get_session_thoughts",
            "session_id": str,
            "thoughts": [
                {
                    "thought_number": int,
                    "thought": str,
                    "next_action": str | None,
                    "is_revision": bool,
                    "revises_thought": int | None,
                    "branch_id": str | None,
                    "timestamp": float
                },
                ...
            ]
        }
    """
    if not isinstance(session_id, str) or not session_id.strip():
        return _make_result(False, "mem_get_session_thoughts", error={
            "type": "validation",
            "message": "session_id must be a non-empty string",
        })

    try:
        resp = await _with_timeout(
            vec_memory.get_session_thoughts_async(
                session_id=session_id.strip(),
                branch_id=branch_id
            ),
            timeout_seconds,
            "mem_get_session_thoughts"
        )

        if not resp.get("success", False):
            return _make_result(False, "mem_get_session_thoughts", error=resp.get("error", "get failed"))

        return _make_result(
            True, "mem_get_session_thoughts",
            session_id=session_id,
            thoughts=resp.get("thoughts", [])
        )

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_get_session_thoughts failed", session_id=session_id, error=str(e))
        return _make_result(False, "mem_get_session_thoughts", error=str(e))


async def mem_find_similar_thoughts(
    query: str,
    top_k: int = 5,
    session_id: Optional[str] = None,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Find thoughts similar to a query across thinking sessions.

    Args:
        query: Search query text
        top_k: Maximum number of results
        session_id: Optional session to search within
        timeout_seconds: Operation timeout

    Returns:
        {
            "success": True,
            "operation": "mem_find_similar_thoughts",
            "query": str,
            "thoughts": [
                {
                    "session_id": str,
                    "thought_number": int,
                    "thought": str,
                    "similarity": float,
                    "timestamp": float
                },
                ...
            ]
        }
    """
    if not isinstance(query, str) or not query.strip():
        return _make_result(False, "mem_find_similar_thoughts", error={
            "type": "validation",
            "message": "query must be a non-empty string",
        })

    top_k = max(1, min(int(top_k), 100))

    try:
        resp = await _with_timeout(
            vec_memory.find_similar_thoughts_async(
                query=query,
                top_k=top_k,
                session_id=session_id
            ),
            timeout_seconds,
            "mem_find_similar_thoughts"
        )

        if not resp.get("success", False):
            return _make_result(False, "mem_find_similar_thoughts", error=resp.get("error", "search failed"))

        return _make_result(
            True, "mem_find_similar_thoughts",
            query=query,
            thoughts=resp.get("thoughts", [])
        )

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_find_similar_thoughts failed", query=query[:50], error=str(e))
        return _make_result(False, "mem_find_similar_thoughts", error=str(e))


# ============================================================
# Conversation Lifecycle Operations
# ============================================================

async def mem_init_conversation(
    context: str = "",
    conversation_id: str = "",
    max_memories: int = 5,
    threshold: float = 0.15,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    Initialize a conversation with the memory service.

    Performs a unified startup that:
    - Checks memory service health
    - Searches for relevant memories based on context
    - Optionally records the conversation start as an episode

    Args:
        context: Initial context/topic for memory search
        conversation_id: Unique ID for the conversation (if tracking)
        max_memories: Maximum relevant memories to return
        threshold: Minimum similarity threshold for memories
        timeout_seconds: Operation timeout

    Returns:
        {
            "success": True,
            "operation": "mem_init_conversation",
            "healthy": bool,
            "status": str,
            "uptime_seconds": float,
            "memory_count": int,
            "conversation_id": str,
            "relevant_memories": [{"key": str, "text": str, "similarity": float, "meta": dict}, ...]
        }
    """
    max_memories = max(1, min(int(max_memories), 20))
    threshold = max(0.0, min(float(threshold), 1.0))

    try:
        resp = await _with_timeout(
            vec_memory.init_conversation_async(
                context=context,
                conversation_id=conversation_id,
                max_memories=max_memories,
                threshold=threshold
            ),
            timeout_seconds,
            "mem_init_conversation"
        )

        if not resp.get("success", False):
            return _make_result(False, "mem_init_conversation",
                                error=resp.get("error", "init failed"),
                                healthy=False)

        return _make_result(
            True, "mem_init_conversation",
            healthy=resp.get("healthy", True),
            status=resp.get("status", "ok"),
            uptime_seconds=resp.get("uptime_seconds", 0),
            memory_count=resp.get("memory_count", 0),
            conversation_id=resp.get("conversation_id", ""),
            relevant_memories=resp.get("relevant_memories", [])
        )

    except MemoryTimeoutError:
        return _make_result(False, "mem_init_conversation",
                            error="init conversation timeout",
                            healthy=False)
    except Exception as e:
        _log_error("mem_init_conversation failed", error=str(e))
        return _make_result(False, "mem_init_conversation", error=str(e), healthy=False)


async def mem_end_conversation(
    conversation_id: str = "",
    summary: str = "",
    learnings: Optional[List[str]] = None,
    force_save: bool = True,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 2,
) -> Dict[str, Any]:
    """
    End a conversation and persist any learnings.

    Performs a unified teardown that:
    - Records the conversation end as an episode
    - Stores any key learnings as user memories
    - Optionally forces a save to disk

    Args:
        conversation_id: The conversation identifier
        summary: Summary of what was discussed/accomplished
        learnings: List of key learnings to store (max 10)
        force_save: Whether to force save to disk
        timeout_seconds: Operation timeout

    Returns:
        {
            "success": True,
            "operation": "mem_end_conversation",
            "conversation_id": str,
            "stored_count": int,
            "saved": bool
        }
    """
    # Validate learnings
    if learnings:
        learnings = [l for l in learnings[:10] if isinstance(l, str) and l.strip()]

    try:
        resp = await _with_timeout(
            vec_memory.end_conversation_async(
                conversation_id=conversation_id,
                summary=summary,
                learnings=learnings,
                force_save=force_save
            ),
            timeout_seconds,
            "mem_end_conversation"
        )

        if not resp.get("success", False):
            return _make_result(False, "mem_end_conversation",
                                error=resp.get("error", "end failed"))

        return _make_result(
            True, "mem_end_conversation",
            conversation_id=resp.get("conversation_id", ""),
            stored_count=resp.get("stored_count", 0),
            saved=resp.get("will_save", True)
        )

    except MemoryTimeoutError:
        raise
    except Exception as e:
        _log_error("mem_end_conversation failed", conversation_id=conversation_id, error=str(e))
        return _make_result(False, "mem_end_conversation", error=str(e))


# ============================================================
# Deprecated Operations (kept for backward compatibility)
# ============================================================

async def mem_update(
    key: str,
    text: str,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """
    DEPRECATED: Use mem_add(key, text, overwrite=True) instead.

    Update an existing memory entry. Fails if key does not exist.
    """
    _log_warn("mem_update is deprecated, use mem_add with overwrite=True")

    # Check existence first
    get_result = await mem_get(key, timeout_seconds=timeout_seconds)
    if not get_result.get("success"):
        return _make_result(False, "mem_update", error={
            "type": "not_found",
            "message": f"Key '{key}' not found",
            "key": key,
        })

    # Use mem_add with overwrite
    result = await mem_add(key, text, overwrite=True, timeout_seconds=timeout_seconds)
    result["operation"] = "mem_update"  # Preserve original operation name
    return result


async def mem_batch_update(
    items: List[Dict[str, Any]],
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 3,
) -> Dict[str, Any]:
    """
    DEPRECATED: Use mem_batch_add with overwrite=True instead.

    Batch update multiple entries. Each item must have existing key.
    """
    _log_warn("mem_batch_update is deprecated, use mem_batch_add with overwrite=True")

    # Validate items have keys that exist
    keys_to_check = [item.get("key") for item in items if item.get("key")]

    try:
        all_keys = await _with_timeout(
            vec_memory.keys_async(),
            timeout_seconds,
            "mem_batch_update.keys"
        )
        existing = set(all_keys)
        missing = [k for k in keys_to_check if k not in existing]

        if missing:
            return _make_result(False, "mem_batch_update", error={
                "type": "not_found",
                "message": f"{len(missing)} key(s) not found",
                "missing_keys": missing[:10],
            })

        result = await mem_batch_add(items, overwrite=True, timeout_seconds=timeout_seconds)
        result["operation"] = "mem_batch_update"
        return result

    except (MemoryResourceLimitError, MemoryTimeoutError):
        raise
    except Exception as e:
        return _make_result(False, "mem_batch_update", error=str(e))


# ============================================================
# Collection Operations (Optional - Import if Available)
# ============================================================

try:
    from tools.memory import memory_collections
    _COLLECTIONS_AVAILABLE = True
except ImportError:
    _COLLECTIONS_AVAILABLE = False


async def mem_collection_create(
    name: str,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Create a new collection."""
    if not _COLLECTIONS_AVAILABLE:
        return _make_result(False, "mem_collection_create", error={
            "type": "not_available",
            "message": "Collections module not available",
        })

    try:
        resp = await _with_timeout(
            memory_collections.collection_create(name),
            timeout_seconds,
            "mem_collection_create"
        )
        if not resp.get("success", False):
            return _make_result(False, "mem_collection_create", error=resp.get("error"), name=name)
        return _make_result(True, "mem_collection_create", name=name)
    except MemoryTimeoutError:
        raise
    except Exception as e:
        return _make_result(False, "mem_collection_create", error=str(e), name=name)


async def mem_collection_delete(
    name: str,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Delete a collection."""
    if not _COLLECTIONS_AVAILABLE:
        return _make_result(False, "mem_collection_delete", error={
            "type": "not_available",
            "message": "Collections module not available",
        })

    try:
        resp = await _with_timeout(
            memory_collections.collection_delete(name),
            timeout_seconds,
            "mem_collection_delete"
        )
        if not resp.get("success", False):
            return _make_result(False, "mem_collection_delete", error=resp.get("error"), name=name)
        return _make_result(True, "mem_collection_delete", name=name)
    except MemoryTimeoutError:
        raise
    except Exception as e:
        return _make_result(False, "mem_collection_delete", error=str(e), name=name)


async def mem_collection_list(
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """List all collections."""
    if not _COLLECTIONS_AVAILABLE:
        return _make_result(False, "mem_collection_list", error={
            "type": "not_available",
            "message": "Collections module not available",
        })

    try:
        resp = await _with_timeout(
            memory_collections.collection_list(),
            timeout_seconds,
            "mem_collection_list"
        )
        if not resp.get("success", False):
            return _make_result(False, "mem_collection_list", error=resp.get("error"))
        return _make_result(True, "mem_collection_list", collections=resp.get("collections", []))
    except MemoryTimeoutError:
        raise
    except Exception as e:
        return _make_result(False, "mem_collection_list", error=str(e))


async def mem_collection_add(
    name: str,
    key: str,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Add a key to a collection."""
    if not _COLLECTIONS_AVAILABLE:
        return _make_result(False, "mem_collection_add", error={
            "type": "not_available",
            "message": "Collections module not available",
        })

    try:
        resp = await _with_timeout(
            memory_collections.collection_add(name, key),
            timeout_seconds,
            "mem_collection_add"
        )
        if not resp.get("success", False):
            return _make_result(False, "mem_collection_add", error=resp.get("error"), name=name, key=key)
        return _make_result(True, "mem_collection_add", name=name, key=key)
    except MemoryTimeoutError:
        raise
    except Exception as e:
        return _make_result(False, "mem_collection_add", error=str(e), name=name, key=key)


async def mem_collection_remove(
    name: str,
    key: str,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Remove a key from a collection."""
    if not _COLLECTIONS_AVAILABLE:
        return _make_result(False, "mem_collection_remove", error={
            "type": "not_available",
            "message": "Collections module not available",
        })

    try:
        resp = await _with_timeout(
            memory_collections.collection_remove(name, key),
            timeout_seconds,
            "mem_collection_remove"
        )
        if not resp.get("success", False):
            return _make_result(False, "mem_collection_remove", error=resp.get("error"), name=name, key=key)
        return _make_result(True, "mem_collection_remove", name=name, key=key)
    except MemoryTimeoutError:
        raise
    except Exception as e:
        return _make_result(False, "mem_collection_remove", error=str(e), name=name, key=key)


async def mem_collection_keys(
    name: str,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Get all keys in a collection."""
    if not _COLLECTIONS_AVAILABLE:
        return _make_result(False, "mem_collection_keys", error={
            "type": "not_available",
            "message": "Collections module not available",
        })

    try:
        resp = await _with_timeout(
            memory_collections.collection_keys(name),
            timeout_seconds,
            "mem_collection_keys"
        )
        if not resp.get("success", False):
            return _make_result(False, "mem_collection_keys", error=resp.get("error"), name=name)
        return _make_result(True, "mem_collection_keys", name=name, keys=resp.get("keys", []))
    except MemoryTimeoutError:
        raise
    except Exception as e:
        return _make_result(False, "mem_collection_keys", error=str(e), name=name)


async def mem_collection_clear(
    name: str,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    """Clear all keys from a collection."""
    if not _COLLECTIONS_AVAILABLE:
        return _make_result(False, "mem_collection_clear", error={
            "type": "not_available",
            "message": "Collections module not available",
        })

    try:
        resp = await _with_timeout(
            memory_collections.collection_clear(name),
            timeout_seconds,
            "mem_collection_clear"
        )
        if not resp.get("success", False):
            return _make_result(False, "mem_collection_clear", error=resp.get("error"), name=name)
        return _make_result(True, "mem_collection_clear", name=name)
    except MemoryTimeoutError:
        raise
    except Exception as e:
        return _make_result(False, "mem_collection_clear", error=str(e), name=name)


# ============================================================
# Tool Registration
# ============================================================

# Core operations - the minimal API surface
CORE_OPS = {
    "mem.add": mem_add,
    "mem.append": mem_append,
    "mem.replace_section": mem_replace_section,
    "mem.get": mem_get,
    "mem.search": mem_search,
    "mem.delete": mem_delete,
    "mem.list": mem_list,
}

# Batch operations
BATCH_OPS = {
    "mem.batch_add": mem_batch_add,
    "mem.batch_delete": mem_batch_delete,
}

# Utility operations
UTIL_OPS = {
    "mem.rename": mem_rename,
    "mem.stats": mem_stats,
    "mem.force_save": mem_force_save,
    "mem.clear_prefix": mem_clear_prefix,
    "mem.health": mem_health,
    "mem.search_keys": mem_search_keys,
}

# Episodic memory operations
EPISODIC_OPS = {
    "mem.record_episode": mem_record_episode,
    "mem.get_episodes": mem_get_episodes,
}

# Sequential thinking operations
THINKING_OPS = {
    "mem.record_thought": mem_record_thought,
    "mem.get_session_thoughts": mem_get_session_thoughts,
    "mem.find_similar_thoughts": mem_find_similar_thoughts,
}

# Conversation lifecycle operations
LIFECYCLE_OPS = {
    "mem.init_conversation": mem_init_conversation,
    "mem.end_conversation": mem_end_conversation,
}

# Collection operations
COLLECTION_OPS = {
    "mem.collection_create": mem_collection_create,
    "mem.collection_delete": mem_collection_delete,
    "mem.collection_list": mem_collection_list,
    "mem.collection_add": mem_collection_add,
    "mem.collection_remove": mem_collection_remove,
    "mem.collection_keys": mem_collection_keys,
    "mem.collection_clear": mem_collection_clear,
}

# Deprecated operations (for backward compatibility)
DEPRECATED_OPS = {
    "mem.update": mem_update,
    "mem.batch_update": mem_batch_update,
}

# All operations
ALL_OPS = {**CORE_OPS, **BATCH_OPS, **UTIL_OPS, **EPISODIC_OPS, **THINKING_OPS, **LIFECYCLE_OPS, **COLLECTION_OPS, **DEPRECATED_OPS}


async def register_memory_ops_tools() -> None:
    """
    Register memory operations as MCP tools.

    Uses TOOL_REGISTRY if available in the server module.
    """
    try:
        from tools.server import TOOL_REGISTRY
    except ImportError:
        _log_warn("TOOL_REGISTRY not available, skipping tool registration")
        return

    for tool_id, tool_fn in ALL_OPS.items():
        TOOL_REGISTRY.setdefault(tool_id, tool_fn)

    _log_debug(f"Registered {len(ALL_OPS)} memory ops tools")


# ============================================================
# Exports
# ============================================================

__all__ = [
    # Exceptions
    "MemoryError",
    "MemoryResourceLimitError",
    "MemoryNotFoundError",
    "MemoryValidationError",
    "MemoryTimeoutError",
    "MemoryServiceError",

    # Core operations
    "mem_add",
    "mem_append",
    "mem_replace_section",
    "mem_get",
    "mem_search",
    "mem_delete",
    "mem_list",

    # Batch operations
    "mem_batch_add",
    "mem_batch_delete",

    # Utility operations
    "mem_rename",
    "mem_stats",
    "mem_force_save",
    "mem_clear_prefix",
    "mem_health",
    "mem_search_keys",

    # Episodic memory operations
    "mem_record_episode",
    "mem_get_episodes",

    # Sequential thinking operations
    "mem_record_thought",
    "mem_get_session_thoughts",
    "mem_find_similar_thoughts",

    # Conversation lifecycle operations
    "mem_init_conversation",
    "mem_end_conversation",

    # Collection operations
    "mem_collection_create",
    "mem_collection_delete",
    "mem_collection_list",
    "mem_collection_add",
    "mem_collection_remove",
    "mem_collection_keys",
    "mem_collection_clear",

    # Deprecated
    "mem_update",
    "mem_batch_update",

    # Registration
    "register_memory_ops_tools",

    # Op dictionaries
    "CORE_OPS",
    "BATCH_OPS",
    "UTIL_OPS",
    "EPISODIC_OPS",
    "THINKING_OPS",
    "LIFECYCLE_OPS",
    "COLLECTION_OPS",
    "ALL_OPS",
]
