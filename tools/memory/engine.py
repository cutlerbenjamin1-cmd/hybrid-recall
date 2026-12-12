"""
engine.py - HARDENED VERSION (v2.1)

Memory engine module with robust TCP client, connection pooling, and threading support.

=============================================================================
USAGE CONTEXT:
=============================================================================
This module provides BOTH synchronous and asynchronous APIs for the memory service.

SYNCHRONOUS API (for MCP and other sync callers):
- Uses persistent connections via `SyncConnectionPool`
- All sync functions run I/O in a background thread via `ThreadPoolExecutor`
- Safe to call from main thread without blocking event loops
- Functions: get(), set(), delete(), keys(), etc.

ASYNCHRONOUS API (for async callers):
- Uses async connection pool with `asyncio.open_connection()`
- Functions: get_async(), set_async(), delete_async(), keys_async(), etc.

For MCP servers that need to call from sync context but want non-blocking behavior,
use the sync API - it handles threading internally.
=============================================================================
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import orjson as json

# ============================================================
# Logging Setup
# ============================================================

logger = logging.getLogger("memory.engine")

if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [engine] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def _log_debug(msg: str, **kwargs):
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items())
    logger.debug(f"{msg} {extra}".strip())


def _log_info(msg: str, **kwargs):
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items())
    logger.info(f"{msg} {extra}".strip())


def _log_warn(msg: str, **kwargs):
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items())
    logger.warning(f"{msg} {extra}".strip())


def _log_error(msg: str, **kwargs):
    extra = " ".join(f"{k}={v}" for k, v in kwargs.items())
    logger.error(f"{msg} {extra}".strip())


# ============================================================
# Configuration
# ============================================================

MEMORY_SERVICE_HOST = os.getenv("MEMORY_SERVICE_HOST", "127.0.0.1")
# Default TCP port for the memory service (override with MEMORY_SERVICE_PORT)
MEMORY_SERVICE_PORT = int(os.getenv("MEMORY_SERVICE_PORT", "8767"))
# Raised from 5s to 60s after the qwen4 migration. A single mem_append on
# a long rolling document (~50k chars) now does 3-8 serial chunk embeds
# against the Qwen3-4B server, which can take 10-20s end to end. 5s per
# TCP read meant we'd hit MAX_RETRIES*5s=15s and return "Request timeout"
# even though the server was still processing correctly.
REQUEST_TIMEOUT = float(os.getenv("MEMORY_REQUEST_TIMEOUT", "60.0"))
CONNECT_TIMEOUT = float(os.getenv("MEMORY_CONNECT_TIMEOUT", "3.0"))
CONNECTION_POOL_SIZE = int(os.getenv("MEMORY_POOL_SIZE", "10"))
MAX_RETRIES = int(os.getenv("MEMORY_MAX_RETRIES", "2"))
THREAD_POOL_SIZE = int(os.getenv("MEMORY_THREAD_POOL_SIZE", "4"))

DELIMITER = b"\n"
MAX_RESPONSE_SIZE = 16 * 1024 * 1024  # 16MB - reduced from 100MB for safety


# ============================================================
# Custom Exceptions
# ============================================================

class MemoryServiceError(Exception):
    """Base exception for memory service errors."""
    def __init__(self, message: str, operation: str = None, key: str = None,
                 host: str = None, port: int = None):
        self.message = message
        self.operation = operation
        self.key = key
        self.host = host or MEMORY_SERVICE_HOST
        self.port = port or MEMORY_SERVICE_PORT
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        parts = [self.message]
        if self.operation:
            parts.append(f"operation={self.operation}")
        if self.key:
            parts.append(f"key={self.key}")
        parts.append(f"server={self.host}:{self.port}")
        return " | ".join(parts)


class ConnectionError(MemoryServiceError):
    pass


class TimeoutError(MemoryServiceError):
    pass


class ProtocolError(MemoryServiceError):
    pass


# ============================================================
# Embeddings (imported from canonical location)
# ============================================================

from tools.memory.qwen_client import (
    embed_long_text as _embed_text,
    embed_long_text_async as _embed_text_async,
    EMBED_DIM as DIM,
)


async def embed(text: str) -> Dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        return {"success": False, "error": "text must be a non-empty string"}
    embedding = await _embed_text_async(text)
    return {"success": True, "embedding": embedding}


def embed_sync(text: str) -> Dict[str, Any]:
    if not isinstance(text, str) or not text.strip():
        return {"success": False, "error": "text must be a non-empty string"}
    embedding = _embed_text(text)
    return {"success": True, "embedding": embedding}


# ============================================================
# Synchronous Connection Pool
# ============================================================

@dataclass
class PooledConnection:
    sock: socket.socket
    created_at: float
    last_used: float
    request_count: int = 0

    def is_healthy(self, max_age: float = 300.0) -> bool:
        if self.sock is None:
            return False
        if time.time() - self.created_at > max_age:
            return False
        try:
            self.sock.setblocking(False)
            try:
                data = self.sock.recv(1, socket.MSG_PEEK)
                if not data:
                    return False
            except BlockingIOError:
                pass
            except Exception:
                return False
            finally:
                self.sock.setblocking(True)
            return True
        except Exception:
            return False


class SyncConnectionPool:
    def __init__(
        self,
        host: str = MEMORY_SERVICE_HOST,
        port: int = MEMORY_SERVICE_PORT,
        max_size: int = CONNECTION_POOL_SIZE,
        connect_timeout: float = CONNECT_TIMEOUT,
        request_timeout: float = REQUEST_TIMEOUT,
        max_connection_age: float = 300.0,
    ):
        self.host = host
        self.port = port
        self.max_size = max_size
        self.connect_timeout = connect_timeout
        self.request_timeout = request_timeout
        self.max_connection_age = max_connection_age
        self._pool: deque[PooledConnection] = deque()
        self._lock = threading.Lock()
        self._active_count = 0
        self._closed = False
        self._stats = {
            "connections_created": 0,
            "connections_reused": 0,
            "connections_failed": 0,
            "requests_total": 0,
            "requests_failed": 0,
        }

    def _create_connection(self) -> PooledConnection:
        try:
            sock = socket.create_connection(
                (self.host, self.port),
                timeout=self.connect_timeout
            )
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.settimeout(self.request_timeout)
            self._stats["connections_created"] += 1
            return PooledConnection(
                sock=sock,
                created_at=time.time(),
                last_used=time.time(),
                request_count=0
            )
        except socket.timeout:
            self._stats["connections_failed"] += 1
            raise TimeoutError(f"Connection timeout after {self.connect_timeout}s",
                               host=self.host, port=self.port)
        except Exception as e:
            self._stats["connections_failed"] += 1
            raise ConnectionError(f"Failed to connect: {e}",
                                  host=self.host, port=self.port)

    def acquire(self) -> PooledConnection:
        if self._closed:
            raise ConnectionError("Connection pool is closed")
        with self._lock:
            while self._pool:
                conn = self._pool.popleft()
                if conn.is_healthy(self.max_connection_age):
                    conn.last_used = time.time()
                    self._stats["connections_reused"] += 1
                    return conn
                else:
                    self._close_connection(conn)
                    self._active_count = max(0, self._active_count - 1)
            if self._active_count < self.max_size:
                conn = self._create_connection()
                self._active_count += 1
                return conn
        time.sleep(0.01)
        return self.acquire()

    def release(self, conn: PooledConnection, reusable: bool = True):
        with self._lock:
            if self._closed or not reusable:
                self._close_connection(conn)
                self._active_count = max(0, self._active_count - 1)
            elif len(self._pool) < self.max_size and conn.is_healthy(self.max_connection_age):
                conn.last_used = time.time()
                conn.request_count += 1
                self._pool.append(conn)
            else:
                self._close_connection(conn)
                self._active_count = max(0, self._active_count - 1)

    def _close_connection(self, conn: PooledConnection):
        try:
            if conn.sock:
                conn.sock.close()
        except Exception:
            pass
        conn.sock = None

    def close_all(self):
        self._closed = True
        with self._lock:
            while self._pool:
                conn = self._pool.popleft()
                self._close_connection(conn)
            self._active_count = 0

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                **self._stats,
                "pool_size": len(self._pool),
                "active_connections": self._active_count,
                "max_size": self.max_size,
            }


# ============================================================
# Robust Read/Write Helpers
# ============================================================

def _recv_until_delimiter(sock: socket.socket, delimiter: bytes = DELIMITER,
                          max_size: int = MAX_RESPONSE_SIZE) -> bytes:
    buffer = bytearray()
    sock.settimeout(REQUEST_TIMEOUT)
    while True:
        try:
            chunk = sock.recv(65536)
            if not chunk:
                if buffer:
                    raise ProtocolError(f"Connection closed before delimiter, received {len(buffer)} bytes")
                raise ConnectionError("Connection closed by server")
            buffer.extend(chunk)
            delim_pos = buffer.find(delimiter)
            if delim_pos != -1:
                return bytes(buffer[:delim_pos])
            if len(buffer) > max_size:
                raise ProtocolError(f"Response exceeds max size ({len(buffer)} > {max_size})")
        except socket.timeout:
            raise TimeoutError(f"Read timeout after {REQUEST_TIMEOUT}s, received {len(buffer)} bytes")


def _send_request_raw(conn: PooledConnection, request: bytes) -> bytes:
    sock = conn.sock
    try:
        sock.sendall(request + DELIMITER)
        response = _recv_until_delimiter(sock)
        return response
    except (socket.timeout, socket.error) as e:
        raise ConnectionError(f"Socket error: {e}")


# ============================================================
# Synchronous Transport Layer
# ============================================================

_SYNC_POOL: Optional[SyncConnectionPool] = None
_SYNC_POOL_LOCK = threading.Lock()
_THREAD_POOL: Optional[ThreadPoolExecutor] = None
_THREAD_POOL_LOCK = threading.Lock()


def _get_sync_pool() -> SyncConnectionPool:
    global _SYNC_POOL
    with _SYNC_POOL_LOCK:
        if _SYNC_POOL is None or _SYNC_POOL._closed:
            _SYNC_POOL = SyncConnectionPool(
                host=MEMORY_SERVICE_HOST,
                port=MEMORY_SERVICE_PORT,
                max_size=CONNECTION_POOL_SIZE,
                connect_timeout=CONNECT_TIMEOUT,
                request_timeout=REQUEST_TIMEOUT,
            )
    return _SYNC_POOL


def _get_thread_pool() -> ThreadPoolExecutor:
    global _THREAD_POOL
    with _THREAD_POOL_LOCK:
        if _THREAD_POOL is None:
            _THREAD_POOL = ThreadPoolExecutor(
                max_workers=THREAD_POOL_SIZE,
                thread_name_prefix="memory_engine"
            )
    return _THREAD_POOL


def _send_request_sync_internal(op: str, payload: Dict[str, Any], retries: int = MAX_RETRIES) -> Dict[str, Any]:
    req = {
        "method": op,
        "params": payload,
        "id": int(time.time() * 1000),
    }
    request_bytes = json.dumps(req)
    pool = _get_sync_pool()
    last_error = None

    for attempt in range(retries + 1):
        conn = None
        reusable = True
        try:
            conn = pool.acquire()
            response_bytes = _send_request_raw(conn, request_bytes)
            try:
                resp = json.loads(response_bytes)
            except Exception as e:
                reusable = False
                raise ProtocolError(f"Invalid JSON response: {e}", operation=op)
            resp.setdefault("result", None)
            resp.setdefault("error", None)
            pool._stats["requests_total"] += 1
            return resp
        except (ConnectionError, TimeoutError, ProtocolError) as e:
            reusable = False
            last_error = e
            pool._stats["requests_failed"] += 1
            # Only log on final attempt (transient errors are expected)
            if attempt == retries:
                _log_warn(f"Request failed after {retries + 1} attempts",
                          operation=op, error=str(e))
            if attempt < retries:
                time.sleep(0.1 * (attempt + 1))
                continue
        except Exception as e:
            reusable = False
            last_error = e
            pool._stats["requests_failed"] += 1
            _log_error(f"Unexpected error", operation=op, error=str(e))
        finally:
            if conn:
                pool.release(conn, reusable)

    error_msg = str(last_error) if last_error else "Unknown error"
    return {
        "result": None,
        "error": {
            "code": "connection_error",
            "message": error_msg,
            "operation": op,
        }
    }


def _send_request(op: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Submit request to thread pool with hard timeout.

    Note: On timeout, the underlying thread may still be running (stuck on socket).
    We return an error immediately to avoid blocking the caller. The stuck thread
    will eventually timeout on socket level or be cleaned up on pool shutdown.
    """
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    pool = _get_thread_pool()
    future = pool.submit(_send_request_sync_internal, op, payload)

    try:
        return future.result(timeout=REQUEST_TIMEOUT * 2)
    except FuturesTimeoutError:
        # Don't block caller - return error immediately
        # The underlying thread will eventually timeout on socket level
        _log_warn(f"Thread pool request timeout", operation=op, timeout=REQUEST_TIMEOUT * 2)
        return {
            "result": None,
            "error": {
                "code": "thread_timeout",
                "message": f"Request timed out after {REQUEST_TIMEOUT * 2}s (thread pool)",
                "operation": op,
            }
        }


def _send_request_blocking(op: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    return _send_request_sync_internal(op, payload)


# ============================================================
# Async Transport Layer (Event Loop Safe) with Connection Pooling
# ============================================================

@dataclass
class AsyncPooledConnection:
    """A pooled async connection with metadata."""
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    created_at: float
    last_used: float
    request_count: int = 0

    def is_healthy(self, max_age: float = 300.0) -> bool:
        """Check if connection is still usable."""
        if self.writer is None or self.writer.is_closing():
            return False
        if time.time() - self.created_at > max_age:
            return False
        # Check if reader hit EOF (server closed)
        if self.reader.at_eof():
            return False
        # Check underlying socket with non-blocking peek
        sock = self.writer.get_extra_info('socket')
        if sock:
            try:
                sock.setblocking(False)
                try:
                    data = sock.recv(1, socket.MSG_PEEK)
                    if not data:  # Server closed connection
                        return False
                except BlockingIOError:
                    pass  # No data waiting = good
                except Exception:
                    return False
                finally:
                    sock.setblocking(True)
            except Exception:
                return False
        return True


class AsyncConnectionPool:
    """
    Async connection pool for memory service.

    Provides 3-5x latency reduction by reusing TCP connections instead of
    creating new ones for each request. Handles:
    - Connection health checks
    - Max pool size with backpressure
    - Event loop safety (recreates pool on loop change)
    - Graceful connection lifecycle
    """

    def __init__(
        self,
        host: str = MEMORY_SERVICE_HOST,
        port: int = MEMORY_SERVICE_PORT,
        max_size: int = CONNECTION_POOL_SIZE,
        connect_timeout: float = CONNECT_TIMEOUT,
        max_connection_age: float = 300.0,
    ):
        self.host = host
        self.port = port
        self.max_size = max_size
        self.connect_timeout = connect_timeout
        self.max_connection_age = max_connection_age

        self._pool: deque[AsyncPooledConnection] = deque()
        self._lock: Optional[asyncio.Lock] = None
        self._lock_loop_id: Optional[int] = None
        self._active_count = 0
        self._closed = False

        self._stats = {
            "connections_created": 0,
            "connections_reused": 0,
            "connections_failed": 0,
        }

    def _get_loop_id(self) -> int:
        try:
            return id(asyncio.get_running_loop())
        except RuntimeError:
            return 0

    async def _get_lock(self) -> asyncio.Lock:
        """Get or create lock for current event loop."""
        loop_id = self._get_loop_id()
        if self._lock is None or self._lock_loop_id != loop_id:
            # New event loop - reset pool state
            self._lock = asyncio.Lock()
            self._lock_loop_id = loop_id
            self._pool.clear()
            self._active_count = 0
        return self._lock

    async def _create_connection(self) -> AsyncPooledConnection:
        """Create a new TCP connection."""
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port, limit=MAX_RESPONSE_SIZE),
                timeout=self.connect_timeout
            )
            # Enable TCP_NODELAY for lower latency
            sock = writer.get_extra_info('socket')
            if sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)

            self._stats["connections_created"] += 1
            now = time.time()
            return AsyncPooledConnection(
                reader=reader,
                writer=writer,
                created_at=now,
                last_used=now,
                request_count=0
            )
        except asyncio.TimeoutError:
            self._stats["connections_failed"] += 1
            raise TimeoutError(f"Connection timeout to {self.host}:{self.port}")
        except Exception as e:
            self._stats["connections_failed"] += 1
            raise ConnectionError(f"Failed to connect: {e}")

    async def acquire(self) -> AsyncPooledConnection:
        """Acquire a connection from the pool."""
        if self._closed:
            raise ConnectionError("Connection pool is closed")

        lock = await self._get_lock()
        async with lock:
            # Try to get a healthy connection from pool
            while self._pool:
                conn = self._pool.popleft()
                if conn.is_healthy(self.max_connection_age):
                    conn.last_used = time.time()
                    self._stats["connections_reused"] += 1
                    return conn
                else:
                    # Close unhealthy connection
                    await self._close_connection(conn)
                    self._active_count = max(0, self._active_count - 1)

            # No healthy connections available, create new one if under limit
            if self._active_count < self.max_size:
                conn = await self._create_connection()
                self._active_count += 1
                return conn

        # Pool is at max capacity, wait a bit and retry
        await asyncio.sleep(0.01)
        return await self.acquire()

    async def release(self, conn: AsyncPooledConnection, reusable: bool = True):
        """Release a connection back to the pool."""
        lock = await self._get_lock()
        async with lock:
            if self._closed or not reusable:
                await self._close_connection(conn)
                self._active_count = max(0, self._active_count - 1)
            elif len(self._pool) < self.max_size and conn.is_healthy(self.max_connection_age):
                conn.last_used = time.time()
                conn.request_count += 1
                self._pool.append(conn)
            else:
                await self._close_connection(conn)
                self._active_count = max(0, self._active_count - 1)

    async def _close_connection(self, conn: AsyncPooledConnection):
        """Close a connection gracefully."""
        try:
            if conn.writer and not conn.writer.is_closing():
                conn.writer.close()
                await asyncio.wait_for(conn.writer.wait_closed(), timeout=1.0)
        except Exception:
            pass

    async def close_all(self):
        """Close all connections in the pool."""
        self._closed = True
        lock = await self._get_lock()
        async with lock:
            while self._pool:
                conn = self._pool.popleft()
                await self._close_connection(conn)
            self._active_count = 0

    def get_stats(self) -> Dict[str, Any]:
        """Get pool statistics."""
        return {
            **self._stats,
            "pool_size": len(self._pool),
            "active_connections": self._active_count,
            "max_size": self.max_size,
        }


# Global async connection pool
_ASYNC_POOL: Optional[AsyncConnectionPool] = None


def _get_async_pool() -> AsyncConnectionPool:
    """Get or create the global async connection pool."""
    global _ASYNC_POOL
    if _ASYNC_POOL is None or _ASYNC_POOL._closed:
        _ASYNC_POOL = AsyncConnectionPool(
            host=MEMORY_SERVICE_HOST,
            port=MEMORY_SERVICE_PORT,
            max_size=CONNECTION_POOL_SIZE,
            connect_timeout=CONNECT_TIMEOUT,
        )
    return _ASYNC_POOL


async def _send_request_async(op: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Async TCP request to memory service with connection pooling."""
    req = {
        "method": op,
        "params": payload,
        "id": int(time.time() * 1000),
    }

    pool = _get_async_pool()
    last_error = None

    for attempt in range(MAX_RETRIES + 1):
        conn = None
        reusable = True
        try:
            conn = await pool.acquire()

            data = json.dumps(req) + b"\n"
            conn.writer.write(data)
            await asyncio.wait_for(conn.writer.drain(), timeout=REQUEST_TIMEOUT)

            resp_bytes = await asyncio.wait_for(
                conn.reader.readline(),
                timeout=REQUEST_TIMEOUT
            )

            if not resp_bytes:
                reusable = False
                raise ConnectionError("Empty response from server")

            try:
                resp = json.loads(resp_bytes)
            except Exception as e:
                reusable = False
                raise ProtocolError(f"Invalid JSON: {e}", operation=op)

            resp.setdefault("result", None)
            resp.setdefault("error", None)
            return resp

        except asyncio.TimeoutError:
            reusable = False
            last_error = "Request timeout"
            # Only log on final attempt
            if attempt == MAX_RETRIES:
                _log_warn(f"Async request timeout after {MAX_RETRIES + 1} attempts", operation=op)
            if attempt < MAX_RETRIES:
                await asyncio.sleep(0.1 * (attempt + 1))
                continue

        except (ConnectionError, ProtocolError, OSError) as e:
            reusable = False
            last_error = str(e)
            # Only log on final attempt (transient connection errors are expected)
            if attempt == MAX_RETRIES:
                _log_warn(f"Async request failed after {MAX_RETRIES + 1} attempts",
                          operation=op, error=str(e))
            if attempt < MAX_RETRIES:
                await asyncio.sleep(0.1 * (attempt + 1))
                continue

        except Exception as e:
            reusable = False
            last_error = str(e)
            # Log unexpected errors immediately (not transient)
            # Skip logging during interpreter shutdown
            if not isinstance(e, (SystemExit, KeyboardInterrupt)):
                _log_error(f"Unexpected async error", operation=op, error=str(e))
            break

        finally:
            if conn:
                await pool.release(conn, reusable)

    return {"result": None, "error": last_error or "Max retries exceeded"}


# ============================================================
# Async Public API
# ============================================================

async def dump_all_async() -> Dict[str, Any]:
    resp = await _send_request_async("dump_all", {})
    result = resp.get("result")
    return result if isinstance(result, dict) else {}


async def load_all_async(data: Dict[str, Any]) -> bool:
    resp = await _send_request_async("load_all", {"data": data})
    return bool(resp.get("result"))


async def get_async(key: str) -> Any:
    resp = await _send_request_async("get", {"key": key})
    return resp.get("result")


async def set_async(key: str, value: Any) -> bool:
    resp = await _send_request_async("set", {"key": key, "value": value})
    if resp.get("error"):
        return False
    return bool(resp.get("result"))


async def delete_async(key: str) -> bool:
    resp = await _send_request_async("delete", {"key": key})
    return bool(resp.get("result"))


async def keys_async() -> List[str]:
    resp = await _send_request_async("keys", {})
    result = resp.get("result")
    return result if isinstance(result, list) else []


async def set_vector_async(key: str, text: str, embedding: List[float]) -> bool:
    payload = {"key": key, "text": text, "embedding": embedding}
    resp = await _send_request_async("set_vector", payload)
    if resp.get("error"):
        return False
    return bool(resp.get("result"))

async def memory_upsert_async(key: str, text: str, embedding: List[float], allow_overwrite: bool = True, tags: Optional[List[str]] = None) -> Dict[str, Any]:
    payload = {
        "key": key,
        "text": text,
        "embedding": embedding,
        "allow_overwrite": allow_overwrite,
    }
    if tags:
        payload["tags"] = tags
    resp = await _send_request_async("upsert", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {"success": True, "overwritten": bool(result.get("overwritten", False))}


async def memory_append_async(
    key: str,
    text: str,
    separator: str = "\n\n",
    create_if_missing: bool = True,
    tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    payload = {
        "key": key,
        "text": text,
        "separator": separator,
        "create_if_missing": create_if_missing,
    }
    if tags:
        payload["tags"] = tags
    resp = await _send_request_async("append", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {"success": True, **result}


async def memory_replace_section_async(
    key: str,
    start_marker: str,
    end_marker: str,
    new_content: str,
    inclusive: bool = False,
    create_if_missing: bool = False,
) -> Dict[str, Any]:
    payload = {
        "key": key,
        "start_marker": start_marker,
        "end_marker": end_marker,
        "new_content": new_content,
        "inclusive": inclusive,
        "create_if_missing": create_if_missing,
    }
    resp = await _send_request_async("replace_section", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {"success": True, **result}


async def memory_prepend_async(
    key: str,
    text: str,
    separator: str = "\n\n",
    create_if_missing: bool = True,
    tags: Optional[List[str]] = None,
) -> Dict[str, Any]:
    payload = {"key": key, "text": text, "separator": separator, "create_if_missing": create_if_missing}
    if tags:
        payload["tags"] = tags
    resp = await _send_request_async("prepend", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    return {"success": True, **(resp.get("result") or {})}


async def memory_edit_async(key: str, edits: List[Dict[str, Any]]) -> Dict[str, Any]:
    resp = await _send_request_async("edit", {"key": key, "edits": edits})
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    return {"success": True, **(resp.get("result") or {})}


async def get_vector_async(key: str) -> Optional[List[float]]:
    resp = await _send_request_async("get_vector", {"key": key})
    return resp.get("result")


async def get_record_async(key: str) -> Any:
    resp = await _send_request_async("get_record", {"key": key})
    return resp.get("result")


async def search_vectors_async(query_vec: List[float], top_k: int = 5) -> List[Tuple[str, float]]:
    payload = {"query_vec": query_vec, "top_k": int(top_k)}
    resp = await _send_request_async("search_vectors", payload)
    result = resp.get("result")
    return result if isinstance(result, list) else []


async def search_text_async(query: str, top_k: int = 5) -> Dict[str, Any]:
    """
    Text-based semantic search - returns results with text/meta inline.
    This avoids N+1 queries by returning all data in a single response.

    Returns:
        {"items": [{"key": str, "similarity": float, "text": str, "meta": dict}, ...]}
    """
    payload = {"query": query, "top_k": int(top_k)}
    resp = await _send_request_async("search_text", payload)
    result = resp.get("result")
    if isinstance(result, dict):
        return result
    return {"items": []}


async def get_stats_async() -> Dict[str, Any]:
    resp = await _send_request_async("get_stats", {})
    result = resp.get("result")
    return result if isinstance(result, dict) else {}


async def force_save_async() -> bool:
    resp = await _send_request_async("force_save", {})
    return bool(resp.get("result"))


async def atomic_rename_async(old_key: str, new_key: str, overwrite: bool = False) -> bool:
    resp = await _send_request_async("atomic_rename", {
        "old_key": old_key,
        "new_key": new_key,
        "overwrite": overwrite
    })
    if resp.get("error"):
        return False
    return bool(resp.get("result"))


async def batch_set_vector_async(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Server-side batch upsert with auto-embedding (token-budget packed).
    Items: [{"key": str, "text": str}, ...]. Server embeds via _embed_long_batch_async."""
    resp = await _send_request_async("batch_set_vector", {"items": items})
    return resp.get("result", resp)


async def atomic_batch_set_async(items: List[Dict[str, Any]]) -> int:
    resp = await _send_request_async("atomic_batch_set", {"items": items})
    if resp.get("error"):
        return 0
    return int(resp.get("result", 0))


async def atomic_batch_delete_async(keys: List[str]) -> List[str]:
    resp = await _send_request_async("atomic_batch_delete", {"keys": keys})
    result = resp.get("result")
    return result if isinstance(result, list) else []


async def health_async() -> Dict[str, Any]:
    """Lightweight health check for memory service."""
    resp = await _send_request_async("health", {})
    if resp.get("error"):
        return {"healthy": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {"healthy": True, **result}


async def search_keys_async(query: str, top_k: int = 5, threshold: float = 0.0) -> Dict[str, Any]:
    """
    Prefetch-only semantic search - returns only keys and scores.
    Useful for checking relevance before fetching full content.
    """
    payload = {"query": query, "top_k": int(top_k), "threshold": threshold}
    resp = await _send_request_async("search_keys", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    items = [
        {"key": k.get("key", ""), "similarity": float(k.get("score", 0.0)), **({"recency": k["recency"]} if "recency" in k else {})}
        for k in result.get("keys", []) if isinstance(k, dict)
    ]
    return {"success": True, "items": items}


async def search_hybrid_async(
    query: str,
    n_dense: int = 12,
    n_lex: int = 12,
    tags: Optional[List[str]] = None,
    prefix: str = "",
    exclude_trash: bool = True,
) -> Dict[str, Any]:
    """Dense + BM25 candidate union in RRF order. unsupported=True when the service predates search_hybrid."""
    payload: Dict[str, Any] = {
        "query": query, "n_dense": int(n_dense), "n_lex": int(n_lex),
        "prefix": prefix or "", "exclude_trash": bool(exclude_trash),
    }
    if tags:
        payload["tags"] = list(tags)
    resp = await _send_request_async("search_hybrid", payload)
    err = resp.get("error")
    if err:
        if isinstance(err, dict) and err.get("type") == "unknown_method":
            return {"success": False, "unsupported": True, "error": err}
        return {"success": False, "error": err}
    result = resp.get("result") or {}
    return {"success": True, "items": result.get("items", [])}


async def record_episode_async(
    actor: str,
    action: str,
    content: str,
    context: Optional[str] = None,
    importance: float = 0.5,
    tags: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Record an episodic memory entry."""
    payload = {
        "actor": actor,
        "action": action,
        "content": content,
        "context": context,
        "importance": importance,
        "tags": tags or []
    }
    resp = await _send_request_async("record_episode", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {"success": True, "key": result.get("key", "")}


async def get_episodes_async(
    actor: Optional[str] = None,
    action: Optional[str] = None,
    limit: int = 20,
    since_hours: Optional[float] = None
) -> Dict[str, Any]:
    """Retrieve episodic memories with optional filtering."""
    payload = {
        "actor": actor,
        "action": action,
        "limit": limit,
        "since_hours": since_hours
    }
    resp = await _send_request_async("get_episodes", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {"success": True, "episodes": result.get("episodes", [])}


async def record_thought_async(
    session_id: str,
    thought: str,
    thought_number: int,
    total_thoughts: int,
    next_action: Optional[str] = None,
    is_revision: bool = False,
    revises_thought: Optional[int] = None,
    branch_from: Optional[int] = None,
    branch_id: Optional[str] = None
) -> Dict[str, Any]:
    """Record a thought in a sequential thinking session."""
    payload = {
        "session_id": session_id,
        "thought": thought,
        "thought_number": thought_number,
        "total_thoughts": total_thoughts,
        "next_action": next_action,
        "is_revision": is_revision,
        "revises_thought": revises_thought,
        "branch_from": branch_from,
        "branch_id": branch_id
    }
    resp = await _send_request_async("record_thought", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {"success": True, "key": result.get("key", "")}


async def get_session_thoughts_async(
    session_id: str,
    branch_id: Optional[str] = None
) -> Dict[str, Any]:
    """Retrieve all thoughts from a thinking session."""
    payload = {"session_id": session_id, "branch_id": branch_id}
    resp = await _send_request_async("get_session_thoughts", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {"success": True, "thoughts": result.get("thoughts", [])}


async def find_similar_thoughts_async(
    query: str,
    top_k: int = 5,
    session_id: Optional[str] = None
) -> Dict[str, Any]:
    """Find thoughts similar to a query, optionally within a specific session."""
    payload = {"query": query, "top_k": top_k, "session_id": session_id}
    resp = await _send_request_async("find_similar_thoughts", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {"success": True, "thoughts": result.get("thoughts", [])}


# ============================================================
# Conversation Lifecycle
# ============================================================

async def init_conversation_async(
    context: str = "",
    conversation_id: str = "",
    max_memories: int = 5,
    threshold: float = 0.15
) -> Dict[str, Any]:
    """
    Initialize a conversation with the memory service.

    Performs health check, searches for relevant memories, and optionally
    records the conversation start as an episode.

    Args:
        context: Initial context/topic for memory search
        conversation_id: Unique ID for the conversation (if tracking)
        max_memories: Maximum relevant memories to return
        threshold: Minimum similarity threshold for memories

    Returns:
        {
            "success": True,
            "healthy": True,
            "status": str,
            "uptime_seconds": float,
            "memory_count": int,
            "conversation_id": str,
            "relevant_memories": [{"key": str, "text": str, "similarity": float, "meta": dict}, ...]
        }
    """
    payload = {
        "context": context,
        "conversation_id": conversation_id,
        "max_memories": max_memories,
        "threshold": threshold
    }
    resp = await _send_request_async("init_conversation", payload)
    if resp.get("error"):
        return {"success": False, "healthy": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {
        "success": True,
        "healthy": result.get("healthy", True),
        "status": result.get("status", "ok"),
        "uptime_seconds": result.get("uptime_seconds", 0),
        "memory_count": result.get("memory_count", 0),
        "conversation_id": result.get("conversation_id", ""),
        "relevant_memories": result.get("relevant_memories", [])
    }


async def end_conversation_async(
    conversation_id: str = "",
    summary: str = "",
    learnings: Optional[List[str]] = None,
    force_save: bool = True
) -> Dict[str, Any]:
    """
    End a conversation and persist any learnings.

    Records the conversation end as an episode, stores any learnings,
    and optionally forces a save to disk.

    Args:
        conversation_id: The conversation identifier
        summary: Summary of what was discussed/accomplished
        learnings: List of key learnings to store
        force_save: Whether to force save to disk

    Returns:
        {
            "success": True,
            "conversation_id": str,
            "stored_count": int,
            "will_save": bool
        }
    """
    payload = {
        "conversation_id": conversation_id,
        "summary": summary,
        "learnings": learnings or [],
        "force_save": force_save
    }
    resp = await _send_request_async("end_conversation", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {
        "success": True,
        "conversation_id": result.get("conversation_id", ""),
        "stored_count": result.get("stored_count", 0),
        "will_save": result.get("will_save", True)
    }


# ============================================================
# Sync Public API
# ============================================================

def dump_all() -> Dict[str, Any]:
    resp = _send_request("dump_all", {})
    result = resp.get("result")
    return result if isinstance(result, dict) else {}


def load_all(data: Dict[str, Any]) -> bool:
    resp = _send_request("load_all", {"data": data})
    return bool(resp.get("result"))


def get(key: str) -> Any:
    resp = _send_request("get", {"key": key})
    return resp.get("result")


def set(key: str, value: Any) -> bool:
    resp = _send_request("set", {"key": key, "value": value})
    if resp.get("error"):
        return False
    return bool(resp.get("result"))


def delete(key: str) -> bool:
    resp = _send_request("delete", {"key": key})
    return bool(resp.get("result"))


def keys() -> List[str]:
    resp = _send_request("keys", {})
    result = resp.get("result")
    return result if isinstance(result, list) else []


def set_vector(key: str, text: str, embedding: List[float]) -> bool:
    payload = {"key": key, "text": text, "embedding": embedding}
    resp = _send_request("set_vector", payload)
    if resp.get("error"):
        return False
    return bool(resp.get("result"))

def memory_upsert(key: str, text: str, embedding: List[float], allow_overwrite: bool = True) -> Dict[str, Any]:
    payload = {
        "key": key,
        "text": text,
        "embedding": embedding,
        "allow_overwrite": allow_overwrite,
    }
    resp = _send_request("upsert", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {"success": True, "overwritten": bool(result.get("overwritten", False))}


def get_vector(key: str) -> Optional[List[float]]:
    resp = _send_request("get_vector", {"key": key})
    return resp.get("result")


def get_record(key: str) -> Any:
    resp = _send_request("get_record", {"key": key})
    return resp.get("result")


def search_vectors(query_vec: List[float], top_k: int = 5) -> List[Tuple[str, float]]:
    payload = {"query_vec": query_vec, "top_k": int(top_k)}
    resp = _send_request("search_vectors", payload)
    result = resp.get("result")
    return result if isinstance(result, list) else []


def get_stats() -> Dict[str, Any]:
    resp = _send_request("get_stats", {})
    result = resp.get("result")
    return result if isinstance(result, dict) else {}


def force_save() -> bool:
    resp = _send_request("force_save", {})
    return bool(resp.get("result"))


def atomic_rename(old_key: str, new_key: str, overwrite: bool = False) -> bool:
    resp = _send_request("atomic_rename", {
        "old_key": old_key,
        "new_key": new_key,
        "overwrite": overwrite
    })
    if resp.get("error"):
        return False
    return bool(resp.get("result"))


def atomic_batch_set(items: List[Dict[str, Any]]) -> int:
    resp = _send_request("atomic_batch_set", {"items": items})
    if resp.get("error"):
        return 0
    return int(resp.get("result", 0))


def atomic_batch_delete(keys_list: List[str]) -> List[str]:
    resp = _send_request("atomic_batch_delete", {"keys": keys_list})
    result = resp.get("result")
    return result if isinstance(result, list) else []


def get_connection_stats() -> Dict[str, Any]:
    """Get connection pool statistics for both sync and async pools."""
    stats = {}
    try:
        sync_pool = _get_sync_pool()
        stats["sync"] = sync_pool.get_stats()
    except Exception as e:
        stats["sync"] = {"error": str(e)}

    try:
        async_pool = _get_async_pool()
        stats["async"] = async_pool.get_stats()
    except Exception as e:
        stats["async"] = {"error": str(e)}

    return stats


# ============================================================
# High-Level Async Vector API
# ============================================================

async def memory_set(key: str, text: str) -> Dict[str, Any]:
    embed_result = await embed(text)
    if not embed_result.get("success"):
        return {"success": False, "error": embed_result.get("error")}
    embedding = embed_result["embedding"]
    ok = await set_vector_async(key, text, embedding)
    if not ok:
        return {"success": False, "error": "failed to store vector"}
    return {"success": True}


async def memory_get(key: str) -> Dict[str, Any]:
    # Call _send_request_async directly so we can distinguish transport errors
    # (connection/timeout/serialization) from "key not found". get_record_async
    # discards the error field, so we can't use it here.
    resp = await _send_request_async("get_record", {"key": key})
    if resp.get("error"):
        return {"success": False, "error": f"service error: {resp['error']}"}
    record = resp.get("result")
    if not isinstance(record, dict):
        return {"success": False, "error": "key not found"}
    text = record.get("text")
    if text is None:
        return {"success": False, "error": "key not found"}
    return {
        "success": True,
        "text": text,
        "embedding": record.get("embedding"),
        "meta": record.get("meta"),
    }


async def memory_search(query: str, top_k: int = 5) -> Dict[str, Any]:
    """
    Semantic search over vector memories.

    Uses search_text_async which returns text/meta inline in a single TCP call,
    avoiding the N+1 query pattern of fetching each record separately.
    """
    if not isinstance(query, str) or not query.strip():
        return {"success": False, "error": "query must be a non-empty string"}

    # Single TCP call - server embeds query and returns results with text/meta inline
    search_result = await search_text_async(query, top_k)
    items = search_result.get("items", [])

    results = []
    for item in items:
        if not isinstance(item, dict):
            continue
        results.append({
            "key": item.get("key", ""),
            "similarity": float(item.get("similarity", 0)),
            "text": item.get("text", "") or "",
            "meta": item.get("meta", {}) or {},
        })

    return {"success": True, "results": results}


async def memory_exists(key: str) -> Dict[str, Any]:
    record = await get_record_async(key)
    exists = isinstance(record, dict) and "embedding" in record
    return {"success": True, "exists": bool(exists)}


async def list_with_previews_async(
    prefix: str = "",
    limit: int = 100,
    preview_chars: int = 200,
    sort_by: str = "",
    tags: Optional[List[str]] = None,
    exclude_trash: bool = False,
) -> Dict[str, Any]:
    """
    Efficient list operation - single TCP call returns keys with preview/meta.
    Replaces the N+1 pattern of keys() + get_record() per key.

    Args:
        sort_by: "date" (newest first), "key" (alphabetical), or "" (no sort)
    """
    payload: Dict[str, Any] = {"prefix": prefix, "limit": int(limit), "preview_chars": int(preview_chars), "sort_by": sort_by}
    if tags:
        payload["tags"] = list(tags)
    if exclude_trash:
        payload["exclude_trash"] = True
    resp = await _send_request_async("list_with_previews", payload)
    if resp.get("error"):
        return {"success": False, "error": resp.get("error")}
    result = resp.get("result") or {}
    return {
        "success": True,
        "results": result.get("items", []),
        "truncated": result.get("truncated", False),
        "total": result.get("total"),
        "filtered": bool(result.get("filtered", False)),
    }


async def memory_list(
    prefix: str = "",
    limit: int = 100,
    sort_by: str = "",
    tags: Optional[List[str]] = None,
    exclude_trash: bool = False,
) -> Dict[str, Any]:
    """List memory entries with optional prefix/tag/trash filters, applied server-side before the limit."""
    return await list_with_previews_async(
        prefix=prefix, limit=limit, preview_chars=200, sort_by=sort_by, tags=tags, exclude_trash=exclude_trash,
    )


async def memory_clear(prefix: str, hard: bool = False) -> Dict[str, Any]:
    all_keys = await keys_async()
    cleared: List[str] = []
    hard_delete = bool(hard or prefix.startswith("trash:"))
    for key in all_keys:
        if not key.startswith(prefix):
            continue
        record = await get_record_async(key)
        if not isinstance(record, dict) or "embedding" not in record:
            continue
        text = record.get("text", "") or ""
        embedding = record.get("embedding", [])
        await delete_async(key)
        cleared.append(key)
        if not hard_delete:
            trash_key = f"trash:{key}"
            await set_vector_async(trash_key, text, embedding)
    return {
        "success": True,
        "cleared": cleared,
        "hard": hard_delete,
    }


async def memory_rename(old_key: str, new_key: str, overwrite: bool = False) -> Dict[str, Any]:
    ok = await atomic_rename_async(old_key, new_key, overwrite)
    if not ok:
        return {"success": False, "error": "rename failed (source not found or target exists)"}
    return {"success": True}


# ============================================================
# Cleanup
# ============================================================

def _safe_log(msg: str):
    """Log message with guard for interpreter shutdown (streams may be closed)."""
    import sys
    # Check if stderr is still valid before logging (avoids logging module errors)
    if sys.stderr is None or sys.stderr.closed:
        return
    try:
        # Disable handlers that may have closed streams
        for handler in logger.handlers[:]:
            if hasattr(handler, 'stream') and handler.stream and handler.stream.closed:
                logger.removeHandler(handler)
        if logger.handlers:
            logger.info(msg)
    except (ValueError, OSError, AttributeError):
        # Stream closed during interpreter teardown - silently ignore
        pass


def shutdown():
    global _SYNC_POOL, _THREAD_POOL, _ASYNC_POOL

    # Close sync pool
    if _SYNC_POOL:
        _SYNC_POOL.close_all()
        _SYNC_POOL = None

    # Close async pool (mark as closed, connections will be cleaned up)
    if _ASYNC_POOL:
        _ASYNC_POOL._closed = True
        _ASYNC_POOL = None

    # Shutdown thread pool
    if _THREAD_POOL:
        try:
            _THREAD_POOL.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        _THREAD_POOL = None


import atexit
atexit.register(shutdown)
