"""Collections layer for unified memory system.

Collections are stored as a single JSON-like mapping under the
non-vector key `sys:collections` in the context cache. Each
collection maps to a list of vector-memory keys.

All membership existence checks go through the vector memory engine
so that collections never reference non-existent vector entries.
"""

from __future__ import annotations

from typing import Any, Dict, List

from tools.memory import engine as vec_memory
from . import context_cache


_COLLECTIONS_KEY = "sys:collections"


async def _load() -> Dict[str, List[str]]:
    """Load the collections mapping from the context cache.

    Structure:
        {
          "collection_name": ["key1", "key2", ...],
          ...
        }
    """
    data = await context_cache.ctx_get(_COLLECTIONS_KEY)
    if not isinstance(data, dict):
        return {}

    normalized: Dict[str, List[str]] = {}
    for name, keys in data.items():
        if isinstance(keys, list):
            normalized[name] = [str(k) for k in keys]
    return normalized


async def _save(data: Dict[str, List[str]]) -> None:
    """Persist the collections mapping back into the context cache."""
    await context_cache.ctx_set(_COLLECTIONS_KEY, data)


async def collection_create(name: str) -> Dict[str, Any]:
    data = await _load()
    if name in data:
        return {"success": False, "error": "collection already exists"}
    data[name] = []
    await _save(data)
    return {"success": True}


async def collection_delete(name: str) -> Dict[str, Any]:
    data = await _load()
    if name not in data:
        return {"success": False, "error": "collection not found"}
    del data[name]
    await _save(data)
    return {"success": True}


async def collection_list() -> Dict[str, Any]:
    data = await _load()
    return {"success": True, "collections": list(data.keys())}


async def collection_add(name: str, key: str) -> Dict[str, Any]:
    data = await _load()
    if name not in data:
        return {"success": False, "error": "collection not found"}

    # Validate that the key exists in vector memory.
    exists_resp = await vec_memory.memory_exists(key)
    if not exists_resp.get("success", False):
        return {
            "success": False,
            "error": exists_resp.get("error", "existence check failed"),
        }
    if not exists_resp.get("exists"):
        return {"success": False, "error": "key not found in vector memory"}

    if key not in data[name]:
        data[name].append(key)
        await _save(data)

    return {"success": True}


async def collection_remove(name: str, key: str) -> Dict[str, Any]:
    data = await _load()
    if name not in data:
        return {"success": False, "error": "collection not found"}

    if key in data[name]:
        data[name].remove(key)
        await _save(data)

    return {"success": True}


async def collection_keys(name: str) -> Dict[str, Any]:
    data = await _load()
    if name not in data:
        return {"success": False, "error": "collection not found"}
    return {"success": True, "keys": list(data[name])}


async def collection_clear(name: str) -> Dict[str, Any]:
    data = await _load()
    if name not in data:
        return {"success": False, "error": "collection not found"}
    data[name] = []
    await _save(data)
    return {"success": True}
