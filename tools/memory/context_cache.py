from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, TypeVar, Union
import threading

# ============================================================
# Logging
# ============================================================

logger = logging.getLogger("memory.context_cache")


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
# Engine Protocol (for dependency injection)
# ============================================================

class EngineProtocol(Protocol):
    """Protocol defining the engine interface used by context cache."""

    async def get_async(self, key: str) -> Any: ...
    async def set_async(self, key: str, value: Any) -> bool: ...
    async def delete_async(self, key: str) -> bool: ...
    async def keys_async(self) -> List[str]: ...
    async def atomic_batch_set_async(self, items: List[Dict[str, Any]]) -> int: ...
    async def atomic_batch_delete_async(self, keys: List[str]) -> List[str]: ...

    # Sync versions (for fallback)
    def get(self, key: str) -> Any: ...
    def set(self, key: str, value: Any) -> bool: ...
    def delete(self, key: str) -> bool: ...
    def keys(self) -> List[str]: ...


# ============================================================
# Configuration
# ============================================================

DEFAULT_TIMEOUT_SECONDS = 5.0
SYNC_THREAD_POOL_SIZE = 2


# ============================================================
# Result Types
# ============================================================

@dataclass
class CacheResult:
    """Result of a cache operation."""
    success: bool
    value: Any = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {"success": self.success}
        if self.value is not None:
            result["value"] = self.value
        if self.error is not None:
            result["error"] = self.error
        return result


@dataclass
class BatchResult:
    """Result of a batch cache operation."""
    success: bool
    count: int = 0
    items: Optional[List[Any]] = None
    errors: Optional[List[Dict[str, Any]]] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {"success": self.success, "count": self.count}
        if self.items is not None:
            result["items"] = self.items
        if self.errors:
            result["errors"] = self.errors
        return result


# ============================================================
# Context Cache Class
# ============================================================

class ContextCache:
    """
    Async context cache with shared engine connection pool.

    Can be instantiated with a custom engine module for testing or
    to share a specific engine instance.
    """

    def __init__(self, engine_module: Optional[EngineProtocol] = None):
        """
        Initialize context cache.

        Args:
            engine_module: Optional engine module to use. If None, imports
                           the default engine module.
        """
        self._engine = engine_module
        self._engine_lock = asyncio.Lock()

    async def _get_engine(self) -> EngineProtocol:
        """Lazily import and return the engine module."""
        if self._engine is not None:
            return self._engine

        async with self._engine_lock:
            if self._engine is None:
                try:
                    from tools.memory import engine
                    self._engine = engine
                except ImportError:
                    # Fallback for standalone usage
                    import engine
                    self._engine = engine
            return self._engine

    async def get(
        self,
        key: str,
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ) -> Any:
        """
        Get a value from the cache.

        Args:
            key: Cache key
            timeout_seconds: Operation timeout (None = no timeout)

        Returns:
            The cached value, or None if not found
        """
        if not isinstance(key, str) or not key:
            return None

        try:
            engine = await self._get_engine()

            if timeout_seconds:
                return await asyncio.wait_for(
                    engine.get_async(key),
                    timeout=timeout_seconds
                )
            else:
                return await engine.get_async(key)

        except asyncio.TimeoutError:
            _log_warn("Cache get timeout", key=key, timeout=timeout_seconds)
            return None
        except Exception as e:
            _log_error("Cache get failed", key=key, error=str(e))
            return None

    async def set(
        self,
        key: str,
        value: Any,
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ) -> bool:
        """
        Set a value in the cache.

        Args:
            key: Cache key
            value: JSON-serializable value
            timeout_seconds: Operation timeout (None = no timeout)

        Returns:
            True on success, False on failure
        """
        if not isinstance(key, str) or not key:
            return False

        try:
            engine = await self._get_engine()

            if timeout_seconds:
                result = await asyncio.wait_for(
                    engine.set_async(key, value),
                    timeout=timeout_seconds
                )
            else:
                result = await engine.set_async(key, value)

            return bool(result)

        except asyncio.TimeoutError:
            _log_warn("Cache set timeout", key=key, timeout=timeout_seconds)
            return False
        except Exception as e:
            _log_error("Cache set failed", key=key, error=str(e))
            return False

    async def delete(
        self,
        key: str,
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ) -> bool:
        """
        Delete a key from the cache.

        Args:
            key: Cache key
            timeout_seconds: Operation timeout (None = no timeout)

        Returns:
            True if key existed and was deleted, False otherwise
        """
        if not isinstance(key, str) or not key:
            return False

        try:
            engine = await self._get_engine()

            if timeout_seconds:
                result = await asyncio.wait_for(
                    engine.delete_async(key),
                    timeout=timeout_seconds
                )
            else:
                result = await engine.delete_async(key)

            return bool(result)

        except asyncio.TimeoutError:
            _log_warn("Cache delete timeout", key=key, timeout=timeout_seconds)
            return False
        except Exception as e:
            _log_error("Cache delete failed", key=key, error=str(e))
            return False

    async def keys(
        self,
        prefix: str = "",
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ) -> List[str]:
        """
        Get all keys, optionally filtered by prefix.

        Args:
            prefix: Only return keys starting with this prefix
            timeout_seconds: Operation timeout (None = no timeout)

        Returns:
            List of matching keys
        """
        try:
            engine = await self._get_engine()

            if timeout_seconds:
                all_keys = await asyncio.wait_for(
                    engine.keys_async(),
                    timeout=timeout_seconds
                )
            else:
                all_keys = await engine.keys_async()

            if not all_keys:
                return []

            if prefix:
                return [k for k in all_keys if k.startswith(prefix)]

            return list(all_keys)

        except asyncio.TimeoutError:
            _log_warn("Cache keys timeout", prefix=prefix, timeout=timeout_seconds)
            return []
        except Exception as e:
            _log_error("Cache keys failed", prefix=prefix, error=str(e))
            return []

    async def exists(
        self,
        key: str,
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ) -> bool:
        """Check if a key exists in the cache."""
        value = await self.get(key, timeout_seconds=timeout_seconds)
        return value is not None

    async def batch_set(
        self,
        items: List[Dict[str, Any]],
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 2,
    ) -> BatchResult:
        """
        Atomically set multiple key-value pairs.

        Args:
            items: List of {"key": str, "value": Any} dicts
            timeout_seconds: Operation timeout (None = no timeout)

        Returns:
            BatchResult with count of items set
        """
        if not items:
            return BatchResult(success=True, count=0)

        # Validate items
        valid_items = []
        errors = []

        for i, item in enumerate(items):
            key = item.get("key")
            value = item.get("value")

            if not isinstance(key, str) or not key:
                errors.append({"index": i, "error": "invalid or missing key"})
                continue

            valid_items.append({"key": key, "value": value})

        if not valid_items:
            return BatchResult(success=False, count=0, errors=errors)

        try:
            engine = await self._get_engine()

            if timeout_seconds:
                count = await asyncio.wait_for(
                    engine.atomic_batch_set_async(valid_items),
                    timeout=timeout_seconds
                )
            else:
                count = await engine.atomic_batch_set_async(valid_items)

            return BatchResult(
                success=True,
                count=count,
                errors=errors if errors else None,
            )

        except asyncio.TimeoutError:
            _log_warn("Cache batch_set timeout", count=len(items), timeout=timeout_seconds)
            return BatchResult(success=False, count=0, errors=[{"error": "timeout"}])
        except Exception as e:
            _log_error("Cache batch_set failed", count=len(items), error=str(e))
            return BatchResult(success=False, count=0, errors=[{"error": str(e)}])

    async def batch_delete(
        self,
        keys: List[str],
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 2,
    ) -> BatchResult:
        """
        Atomically delete multiple keys.

        Args:
            keys: List of keys to delete
            timeout_seconds: Operation timeout (None = no timeout)

        Returns:
            BatchResult with list of deleted keys
        """
        if not keys:
            return BatchResult(success=True, count=0, items=[])

        # Filter valid keys
        valid_keys = [k for k in keys if isinstance(k, str) and k]
        invalid_count = len(keys) - len(valid_keys)

        errors = []
        if invalid_count > 0:
            errors.append({"error": f"{invalid_count} invalid keys skipped"})

        if not valid_keys:
            return BatchResult(success=False, count=0, items=[], errors=errors)

        try:
            engine = await self._get_engine()

            if timeout_seconds:
                deleted = await asyncio.wait_for(
                    engine.atomic_batch_delete_async(valid_keys),
                    timeout=timeout_seconds
                )
            else:
                deleted = await engine.atomic_batch_delete_async(valid_keys)

            deleted_list = deleted if isinstance(deleted, list) else []

            return BatchResult(
                success=True,
                count=len(deleted_list),
                items=deleted_list,
                errors=errors if errors else None,
            )

        except asyncio.TimeoutError:
            _log_warn("Cache batch_delete timeout", count=len(keys), timeout=timeout_seconds)
            return BatchResult(success=False, count=0, items=[], errors=[{"error": "timeout"}])
        except Exception as e:
            _log_error("Cache batch_delete failed", count=len(keys), error=str(e))
            return BatchResult(success=False, count=0, items=[], errors=[{"error": str(e)}])

    async def get_many(
        self,
        keys: List[str],
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 2,
    ) -> Dict[str, Any]:
        """
        Get multiple values at once.

        Args:
            keys: List of keys to get
            timeout_seconds: Total timeout for all gets

        Returns:
            Dict mapping keys to values (missing keys omitted)
        """
        if not keys:
            return {}

        results = {}

        # Use gather for parallel fetches
        async def get_one(key: str) -> tuple:
            value = await self.get(key, timeout_seconds=timeout_seconds / 2 if timeout_seconds else None)
            return (key, value)

        try:
            if timeout_seconds:
                tasks = [get_one(k) for k in keys if isinstance(k, str) and k]
                completed = await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=timeout_seconds
                )

                for result in completed:
                    if isinstance(result, tuple) and len(result) == 2:
                        key, value = result
                        if value is not None:
                            results[key] = value
            else:
                for key in keys:
                    if isinstance(key, str) and key:
                        value = await self.get(key, timeout_seconds=None)
                        if value is not None:
                            results[key] = value

        except asyncio.TimeoutError:
            _log_warn("Cache get_many timeout", count=len(keys), timeout=timeout_seconds)
        except Exception as e:
            _log_error("Cache get_many failed", count=len(keys), error=str(e))

        return results

    async def increment(
        self,
        key: str,
        amount: int = 1,
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ) -> Optional[int]:
        """
        Increment a numeric value.

        WARNING: RACE CONDITION
        -----------------------
        This method uses a get-modify-set pattern which is NOT atomic.
        If multiple clients call increment() simultaneously on the same key,
        increments may be lost. Example:
            - Client A reads value 5
            - Client B reads value 5
            - Client A writes 6
            - Client B writes 6 (should be 7)

        For use cases requiring atomic increments (e.g., rate limiting,
        request counting), consider:
            1. Single-writer patterns (only one task increments)
            2. Server-side atomic increment operation
            3. Accept eventual consistency for non-critical counters

        Current usage in this codebase is single-writer (chat turn counting),
        so this limitation is acceptable.

        Args:
            key: Cache key
            amount: Amount to increment (can be negative)
            timeout_seconds: Operation timeout

        Returns:
            New value, or None on failure
        """
        try:
            current = await self.get(key, timeout_seconds=timeout_seconds)

            if current is None:
                current = 0
            elif not isinstance(current, (int, float)):
                _log_warn("Cache increment: value is not numeric", key=key, type=type(current).__name__)
                return None

            new_value = int(current) + amount

            if await self.set(key, new_value, timeout_seconds=timeout_seconds):
                return new_value

            return None

        except Exception as e:
            _log_error("Cache increment failed", key=key, error=str(e))
            return None

    async def append_list(
        self,
        key: str,
        value: Any,
        max_length: int = 0,
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ) -> bool:
        """
        Append a value to a list stored at key.

        Args:
            key: Cache key
            value: Value to append
            max_length: If > 0, trim list to keep only last N items
            timeout_seconds: Operation timeout

        Returns:
            True on success
        """
        try:
            current = await self.get(key, timeout_seconds=timeout_seconds)

            if current is None:
                current = []
            elif not isinstance(current, list):
                _log_warn("Cache append_list: value is not a list", key=key, type=type(current).__name__)
                return False

            current.append(value)

            # Trim if needed
            if max_length > 0 and len(current) > max_length:
                current = current[-max_length:]

            return await self.set(key, current, timeout_seconds=timeout_seconds)

        except Exception as e:
            _log_error("Cache append_list failed", key=key, error=str(e))
            return False

    async def set_if_not_exists(
        self,
        key: str,
        value: Any,
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ) -> bool:
        """
        Set a value only if the key does not exist.

        Note: Not truly atomic without server-side support.

        Args:
            key: Cache key
            value: Value to set
            timeout_seconds: Operation timeout

        Returns:
            True if value was set, False if key already exists
        """
        try:
            existing = await self.get(key, timeout_seconds=timeout_seconds)
            if existing is not None:
                return False

            return await self.set(key, value, timeout_seconds=timeout_seconds)

        except Exception as e:
            _log_error("Cache set_if_not_exists failed", key=key, error=str(e))
            return False

    async def update(
        self,
        key: str,
        updates: Dict[str, Any],
        timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    ) -> bool:
        """
        Update fields in a dict value.

        Args:
            key: Cache key
            updates: Dict of fields to update
            timeout_seconds: Operation timeout

        Returns:
            True on success
        """
        try:
            current = await self.get(key, timeout_seconds=timeout_seconds)

            if current is None:
                current = {}
            elif not isinstance(current, dict):
                _log_warn("Cache update: value is not a dict", key=key, type=type(current).__name__)
                return False

            current.update(updates)
            return await self.set(key, current, timeout_seconds=timeout_seconds)

        except Exception as e:
            _log_error("Cache update failed", key=key, error=str(e))
            return False


# ============================================================
# Global Instance
# ============================================================

_DEFAULT_CACHE: Optional[ContextCache] = None
_CACHE_LOCK = threading.Lock()


def _get_default_cache() -> ContextCache:
    """Get or create the default cache instance."""
    global _DEFAULT_CACHE

    with _CACHE_LOCK:
        if _DEFAULT_CACHE is None:
            _DEFAULT_CACHE = ContextCache()
        return _DEFAULT_CACHE


def set_default_cache(cache: ContextCache) -> None:
    """Set the default cache instance (for testing or custom engine)."""
    global _DEFAULT_CACHE

    with _CACHE_LOCK:
        _DEFAULT_CACHE = cache


# ============================================================
# Async Module-Level API
# ============================================================

async def ctx_get(
    key: str,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Any:
    """Get a value from the cache."""
    cache = _get_default_cache()
    return await cache.get(key, timeout_seconds=timeout_seconds)


async def ctx_set(
    key: str,
    value: Any,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> bool:
    """Set a value in the cache."""
    cache = _get_default_cache()
    return await cache.set(key, value, timeout_seconds=timeout_seconds)


async def ctx_delete(
    key: str,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> bool:
    """Delete a key from the cache."""
    cache = _get_default_cache()
    return await cache.delete(key, timeout_seconds=timeout_seconds)


async def ctx_keys(
    prefix: str = "",
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> List[str]:
    """Get all keys with optional prefix filter."""
    cache = _get_default_cache()
    return await cache.keys(prefix=prefix, timeout_seconds=timeout_seconds)


async def ctx_exists(
    key: str,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> bool:
    """Check if a key exists."""
    cache = _get_default_cache()
    return await cache.exists(key, timeout_seconds=timeout_seconds)


async def ctx_batch_set(
    items: List[Dict[str, Any]],
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 2,
) -> Dict[str, Any]:
    """Batch set multiple key-value pairs."""
    cache = _get_default_cache()
    result = await cache.batch_set(items, timeout_seconds=timeout_seconds)
    return result.to_dict()


async def ctx_batch_delete(
    keys: List[str],
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 2,
) -> Dict[str, Any]:
    """Batch delete multiple keys."""
    cache = _get_default_cache()
    result = await cache.batch_delete(keys, timeout_seconds=timeout_seconds)
    return {"success": result.success, "deleted": result.items or [], "errors": result.errors or []}


async def ctx_get_many(
    keys: List[str],
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS * 2,
) -> Dict[str, Any]:
    """Get multiple values at once."""
    cache = _get_default_cache()
    values = await cache.get_many(keys, timeout_seconds=timeout_seconds)
    missing = [k for k in keys if isinstance(k, str) and k not in values]
    return {"success": True, "values": values, "missing": missing}


async def ctx_increment(
    key: str,
    amount: int = 1,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> Optional[int]:
    """Increment a numeric value."""
    cache = _get_default_cache()
    return await cache.increment(key, amount=amount, timeout_seconds=timeout_seconds)


async def ctx_append_list(
    key: str,
    value: Any,
    max_length: int = 0,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> bool:
    """Append a value to a list."""
    cache = _get_default_cache()
    return await cache.append_list(key, value, max_length=max_length, timeout_seconds=timeout_seconds)


async def ctx_set_if_not_exists(
    key: str,
    value: Any,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> bool:
    """Set a value only if key doesn't exist."""
    cache = _get_default_cache()
    return await cache.set_if_not_exists(key, value, timeout_seconds=timeout_seconds)


async def ctx_update(
    key: str,
    updates: Dict[str, Any],
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
) -> bool:
    """Update fields in a dict value."""
    cache = _get_default_cache()
    return await cache.update(key, updates, timeout_seconds=timeout_seconds)


# ============================================================
# Synchronous API (uses thread pool to avoid blocking)
# ============================================================

_SYNC_THREAD_POOL: Optional[ThreadPoolExecutor] = None
_SYNC_POOL_LOCK = threading.Lock()


def _get_sync_pool() -> ThreadPoolExecutor:
    """Get or create the sync thread pool."""
    global _SYNC_THREAD_POOL

    with _SYNC_POOL_LOCK:
        if _SYNC_THREAD_POOL is None:
            _SYNC_THREAD_POOL = ThreadPoolExecutor(
                max_workers=SYNC_THREAD_POOL_SIZE,
                thread_name_prefix="ctx_cache"
            )
        return _SYNC_THREAD_POOL


def _run_async(coro):
    """Run an async coroutine from sync code."""
    pool = _get_sync_pool()

    def runner():
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()

    future = pool.submit(runner)
    return future.result(timeout=DEFAULT_TIMEOUT_SECONDS * 3)


def ctx_get_sync(key: str) -> Any:
    """Synchronous version of ctx_get (non-blocking via thread pool)."""
    return _run_async(ctx_get(key))


def ctx_set_sync(key: str, value: Any) -> bool:
    """Synchronous version of ctx_set (non-blocking via thread pool)."""
    return _run_async(ctx_set(key, value))


def ctx_delete_sync(key: str) -> bool:
    """Synchronous version of ctx_delete (non-blocking via thread pool)."""
    return _run_async(ctx_delete(key))


def ctx_keys_sync(prefix: str = "") -> List[str]:
    """Synchronous version of ctx_keys (non-blocking via thread pool)."""
    return _run_async(ctx_keys(prefix))


def ctx_exists_sync(key: str) -> bool:
    """Synchronous version of ctx_exists (non-blocking via thread pool)."""
    return _run_async(ctx_exists(key))


# ============================================================
# Cleanup
# ============================================================

def shutdown():
    """Shutdown the cache and release resources."""
    global _SYNC_THREAD_POOL, _DEFAULT_CACHE

    with _SYNC_POOL_LOCK:
        if _SYNC_THREAD_POOL is not None:
            _SYNC_THREAD_POOL.shutdown(wait=True, cancel_futures=False)
            _SYNC_THREAD_POOL = None

    with _CACHE_LOCK:
        _DEFAULT_CACHE = None

    _log_debug("Context cache shutdown complete")


# Register cleanup
import atexit
atexit.register(shutdown)


# ============================================================
# Exports
# ============================================================

__all__ = [
    # Class
    "ContextCache",
    "CacheResult",
    "BatchResult",

    # Async API
    "ctx_get",
    "ctx_set",
    "ctx_delete",
    "ctx_keys",
    "ctx_exists",
    "ctx_batch_set",
    "ctx_batch_delete",
    "ctx_get_many",
    "ctx_increment",
    "ctx_append_list",
    "ctx_set_if_not_exists",
    "ctx_update",

    # Sync API
    "ctx_get_sync",
    "ctx_set_sync",
    "ctx_delete_sync",
    "ctx_keys_sync",
    "ctx_exists_sync",

    # Configuration
    "set_default_cache",
    "shutdown",
]
