"""
Knowledge Graph Tool

Entity-relation-observation graph structure for structured memory.
Can query: "What depends on X?", "Who did Y?", "What is related to Z?"

Improvements over official MCP version:
1. Integrates with existing memory service (uses vector search for semantic queries)
2. JSONL storage with async I/O
3. Relation inference for implicit connections
4. Entity type hierarchy support
5. Observation timestamps and source tracking
6. Graph statistics and analytics
7. Semantic search using 2048-dim embeddings (hybrid mode combines semantic + keyword)
"""

import os
import json
import time
import asyncio
import tempfile
import aiofiles
import numpy as np
from typing import Dict, List, Any, Optional, Set
from dataclasses import dataclass, field
from pathlib import Path

# Shared logging
from tools.shared_logger import log_info, log_debug, log_error

# Import embeddings from memory module (Qwen3-4B client, 2560-d)
try:
    from tools.memory.qwen_client import (
        embed_text,
        embed_text_np,
        embed_long_text,
        embed_long_text_async,
        EMBED_DIM,
    )
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    EMBED_DIM = 2560

# Query preprocessing (optional enhancement for synonym expansion)
try:
    from tools.memory.query_preprocess import preprocess_query
    PREPROCESS_AVAILABLE = True
except ImportError:
    PREPROCESS_AVAILABLE = False

# Absolute path to the repo's data/ folder
_CLAUDE_KG_DEFAULT = str(Path(__file__).parent.parent / "data" / "knowledge_graph.jsonl")
DEFAULT_GRAPH_PATH = os.getenv("KNOWLEDGE_GRAPH_PATH", _CLAUDE_KG_DEFAULT)
MAX_ENTITIES = int(os.getenv("KG_MAX_ENTITIES", "10000"))
MAX_OBSERVATIONS_PER_ENTITY = int(os.getenv("KG_MAX_OBS_PER_ENTITY", "100"))

# Semantic search configuration
KG_SEMANTIC_WEIGHT = float(os.getenv("KG_SEMANTIC_WEIGHT", "0.7"))
KG_KEYWORD_WEIGHT = float(os.getenv("KG_KEYWORD_WEIGHT", "0.3"))
KG_MIN_SIMILARITY = float(os.getenv("KG_MIN_SIMILARITY", "0.25"))
KG_DEFAULT_SEARCH_MODE = os.getenv("KG_DEFAULT_SEARCH_MODE", "hybrid")

# Observation deduplication threshold (0.0-1.0, higher = stricter matching)
OBS_DEDUP_THRESHOLD = float(os.getenv("KG_OBS_DEDUP_THRESHOLD", "0.85"))


# =============================================================================
# Observation Similarity Helpers (for smart deduplication)
# =============================================================================

import re as _re

def _tokenize(text: str) -> Set[str]:
    """Extract lowercase alphanumeric tokens from text."""
    text = _re.sub(r"[^a-zA-Z0-9]+", " ", text.lower())
    return set(tok for tok in text.split() if len(tok) > 1)


def _jaccard_similarity(a: str, b: str) -> float:
    """
    Compute Jaccard similarity between two strings.
    |A ∩ B| / |A ∪ B|
    """
    tokens_a = _tokenize(a)
    tokens_b = _tokenize(b)
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union = tokens_a | tokens_b
    return len(intersection) / len(union) if union else 0.0


def _normalized_edit_distance(a: str, b: str) -> float:
    """
    Compute normalized Levenshtein distance (0.0 = identical, 1.0 = completely different).
    Uses simple DP implementation - fast enough for short observation strings.
    """
    a, b = a.lower().strip(), b.lower().strip()
    if a == b:
        return 0.0
    if not a or not b:
        return 1.0

    m, n = len(a), len(b)
    # Early exit for very different lengths
    if abs(m - n) > max(m, n) * 0.5:
        return 1.0

    # Standard Levenshtein DP
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i-1] == b[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])

    return dp[m][n] / max(m, n)


def _observation_similarity(a: str, b: str) -> float:
    """
    Compute similarity between two observations.
    Combines Jaccard (semantic overlap) and edit distance (structural similarity).
    Returns 0.0-1.0 (higher = more similar).
    """
    if not a or not b:
        return 0.0

    # Exact match
    if a.strip().lower() == b.strip().lower():
        return 1.0

    # Weighted combination: 60% Jaccard, 40% edit-based
    jaccard = _jaccard_similarity(a, b)
    edit_sim = 1.0 - _normalized_edit_distance(a, b)

    return 0.6 * jaccard + 0.4 * edit_sim


def _find_similar_observation(new_obs: str, existing_obs: List[str], threshold: float = None) -> Optional[str]:
    """
    Find if any existing observation is similar enough to be considered a duplicate.
    Returns the similar observation if found, None otherwise.
    """
    if threshold is None:
        threshold = OBS_DEDUP_THRESHOLD

    for existing in existing_obs:
        if _observation_similarity(new_obs, existing) >= threshold:
            return existing
    return None


# Audit log for destructive operations (merge, delete, rename)
_AUDIT_LOG_PATH = Path(__file__).parent.parent / "data" / "kg_audit.jsonl"


def _audit_log(action: str, details: Dict[str, Any], snapshot: Dict[str, Any] = None):
    """
    Log destructive KG operations with enough context to restore.
    
    Args:
        action: Operation name (merge_entities, delete_entities, rename_entity, etc.)
        details: Operation parameters (entity names, etc.)
        snapshot: Pre-operation state to enable restore:
            - For delete: full entity dict + relations
            - For merge: source entity dict + original relations
            - For rename: old name + relations with old name
    """
    import datetime
    entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "action": action,
        "details": details,
        "snapshot": snapshot,
    }
    try:
        with open(_AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        log_info("KG", f"audit: {action} - {details.get('entity_name') or details.get('names') or details.get('old_name') or details.get('source_entity')}")
    except Exception as e:
        log_error("KG", f"audit log failed: {e}")


def _snapshot_entity(entity, relations: List) -> Dict[str, Any]:
    """
    Create a restorable snapshot of an entity and its relations.
    Returns dict that can be passed to Entity.from_dict() and Relation.from_dict().
    """
    # Parse entity jsonl back to dict (cleanest serialization)
    entity_data = json.loads(entity.to_jsonl())
    
    # Find all relations involving this entity
    related_rels = []
    for rel in relations:
        if rel.from_entity == entity.name or rel.to_entity == entity.name:
            rel_data = json.loads(rel.to_jsonl())
            related_rels.append(rel_data)
    
    return {
        "entity": entity_data,
        "relations": related_rels,
        "relation_count": len(related_rels)
    }


def _get_entity_text(
    name: str,
    entity_type: str,
    observations: List[Any],
    description: Optional[str] = None,
    aliases: Optional[List[str]] = None,
) -> str:
    """Create searchable text from entity components.

    Returns the full name + type + description + aliases + all observation
    content. No length cap: the token-aware chunker in qwen_client handles
    oversized inputs. Matches the shape reembed_qwen.py used to generate
    the existing on-disk embeddings, so fresh entity embeds line up with
    historical ones.
    """
    parts: List[str] = [name, f"({entity_type})"]
    if description:
        parts.append(description)
    if aliases:
        parts.extend(aliases)
    for obs in observations:
        if hasattr(obs, "content"):
            parts.append(obs.content)
        elif isinstance(obs, dict):
            parts.append(obs.get("content", ""))
        elif isinstance(obs, str):
            parts.append(obs)
    return " ".join(p for p in parts if p)


def _cosine_sim(query_vec: np.ndarray, stored_vec: List[float]) -> float:
    """Cosine similarity (vectors are pre-normalized, so dot product)."""
    return float(np.dot(query_vec, stored_vec))


@dataclass
class Observation:
    """A single observation about an entity."""
    content: str
    source: str = "user"  # user, inferred, system
    timestamp: float = field(default_factory=time.time)


@dataclass
class Entity:
    """An entity in the knowledge graph."""
    name: str
    entity_type: str
    observations: List[Observation] = field(default_factory=list)
    embedding: Optional[List[float]] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    # New fields for enhanced KG
    aliases: List[str] = field(default_factory=list)  # Alternative names (coreference)
    parent_type: Optional[str] = None  # Type hierarchy (e.g., Function -> Code)
    description: Optional[str] = None  # Short summary, auto-generated or manual
    canonical: bool = True  # True if this is the canonical entity (vs variant)
    confidence: Optional[float] = None  # Computed by kg_entity_confidence.py (0.0-1.0)

    def to_jsonl(self) -> str:
        """Serialize to JSONL format."""
        data = {
            "type": "entity",
            "name": self.name,
            "entity_type": self.entity_type,
            "observations": [
                {"content": o.content, "source": o.source, "timestamp": o.timestamp}
                for o in self.observations
            ],
            "created_at": self.created_at,
            "updated_at": self.updated_at
        }
        if self.embedding:
            data["embedding"] = self.embedding
        # Only include new fields if non-default (keeps existing data compact)
        if self.aliases:
            data["aliases"] = self.aliases
        if self.parent_type:
            data["parent_type"] = self.parent_type
        if self.description:
            data["description"] = self.description
        if not self.canonical:
            data["canonical"] = False
        if self.confidence is not None:
            data["confidence"] = self.confidence
        return json.dumps(data)

    @classmethod
    def from_dict(cls, data: dict) -> "Entity":
        """Deserialize from dict."""
        observations = [
            Observation(
                content=o["content"],
                source=o.get("source", "user"),
                timestamp=o.get("timestamp", time.time())
            )
            for o in data.get("observations", [])
        ]
        return cls(
            name=data["name"],
            entity_type=data["entity_type"],
            observations=observations,
            embedding=data.get("embedding"),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
            # New fields with backwards-compatible defaults
            aliases=data.get("aliases", []),
            parent_type=data.get("parent_type"),
            description=data.get("description"),
            canonical=data.get("canonical", True),
            confidence=data.get("confidence"),
        )

    def compute_embedding(self) -> None:
        """Compute and store embedding for this entity (SYNC).

        Uses the token-aware long-text path because an entity's combined
        text (name + type + up to 100 observations) routinely exceeds the
        embed server's per-slot token cap on mature entities.

        Prefer compute_embedding_async() from any async context: this sync
        variant does multi-second blocking HTTP calls and will starve the
        event loop. Only used from KG.__init__ migration path, which runs
        at startup before any handlers are registered.
        """
        if EMBEDDINGS_AVAILABLE:
            text = _get_entity_text(
                self.name,
                self.entity_type,
                self.observations,
                description=self.description,
                aliases=self.aliases,
            )
            self.embedding = embed_long_text(text)

    async def compute_embedding_async(self) -> None:
        """Compute and store embedding for this entity (ASYNC).

        Use this from any async handler. Unlike the sync variant, multi-
        chunk embeds yield to the event loop between HTTP calls so other
        coroutines keep running during a long re-embed.
        """
        if EMBEDDINGS_AVAILABLE:
            text = _get_entity_text(
                self.name,
                self.entity_type,
                self.observations,
                description=self.description,
                aliases=self.aliases,
            )
            self.embedding = await embed_long_text_async(text)


@dataclass
class Relation:
    """A relation between two entities."""
    from_entity: str
    to_entity: str
    relation_type: str
    bidirectional: bool = False
    weight: float = 1.0  # Relation strength
    created_at: float = field(default_factory=time.time)
    # New fields for enhanced KG
    confidence: float = 1.0  # Certainty 0.0-1.0
    source: str = "user"  # Provenance: user/inferred/harvested/system

    def to_jsonl(self) -> str:
        """Serialize to JSONL format."""
        data = {
            "type": "relation",
            "from": self.from_entity,
            "to": self.to_entity,
            "relation_type": self.relation_type,
            "bidirectional": self.bidirectional,
            "weight": self.weight,
            "created_at": self.created_at
        }
        # Only include new fields if non-default
        if self.confidence != 1.0:
            data["confidence"] = self.confidence
        if self.source != "user":
            data["source"] = self.source
        return json.dumps(data)

    @classmethod
    def from_dict(cls, data: dict) -> "Relation":
        """Deserialize from dict."""
        return cls(
            from_entity=data["from"],
            to_entity=data["to"],
            relation_type=data["relation_type"],
            bidirectional=data.get("bidirectional", False),
            weight=data.get("weight", 1.0),
            created_at=data.get("created_at", time.time()),
            confidence=data.get("confidence", 1.0),
            source=data.get("source", "user"),
        )


class KnowledgeGraphManager:
    """Manages the knowledge graph with JSONL persistence."""

    def __init__(self, graph_path: str = DEFAULT_GRAPH_PATH):
        self.graph_path = Path(graph_path)
        self.entities: Dict[str, Entity] = {}
        self.relations: List[Relation] = []
        self._loaded = False
        self._dirty = False
        self._lock = asyncio.Lock()

    async def _ensure_loaded(self):
        """Load graph from disk if not already loaded."""
        if self._loaded:
            return

        async with self._lock:
            if self._loaded:  # Double-check after acquiring lock
                return

            self.graph_path.parent.mkdir(parents=True, exist_ok=True)

            if not self.graph_path.exists():
                self._loaded = True
                return

            try:
                async with aiofiles.open(self.graph_path, "r", encoding="utf-8") as f:
                    async for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                            if data.get("type") == "entity":
                                entity = Entity.from_dict(data)
                                self.entities[entity.name] = entity
                            elif data.get("type") == "relation":
                                self.relations.append(Relation.from_dict(data))
                        except json.JSONDecodeError:
                            continue  # Skip malformed lines
            except FileNotFoundError:
                pass

            # Migration: compute embeddings for entities without them
            if EMBEDDINGS_AVAILABLE:
                migration_needed = False
                for entity in self.entities.values():
                    if entity.embedding is None:
                        entity.compute_embedding()
                        migration_needed = True
                if migration_needed:
                    self._dirty = True

            self._loaded = True

    async def _save_graph(self):
        """
        Save graph to disk in JSONL format.
        
        Uses atomic write (temp file + os.replace) to prevent corruption
        if interrupted mid-write.
        """
        if not self._dirty:
            return

        async with self._lock:
            lines = []
            for entity in self.entities.values():
                lines.append(entity.to_jsonl())
            for relation in self.relations:
                lines.append(relation.to_jsonl())
            
            content = "\n".join(lines)
            graph_path = Path(self.graph_path)
            
            # Atomic write: write to temp file, fsync, then replace
            fd, tmp_path = tempfile.mkstemp(
                dir=str(graph_path.parent),
                prefix=graph_path.name,
                suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(content)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, self.graph_path)
            except Exception:
                # Clean up temp file on failure
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise

            self._dirty = False

    async def create_entities(self, entities: List[dict]) -> Dict[str, Any]:
        """Create new entities in the graph."""
        await self._ensure_loaded()

        if len(self.entities) + len(entities) > MAX_ENTITIES:
            return {"success": False, "error": f"Would exceed max entities ({MAX_ENTITIES})"}

        created = []
        skipped = []

        errors = []
        for e in entities:
            name = e.get("name", "").strip()
            entity_type = e.get("entity_type", e.get("entityType", "")).strip()
            observations = e.get("observations", [])

            if not name:
                errors.append("Entity missing 'name' field")
                continue

            # Enforce entity_type - reject 'unknown' or empty
            if not entity_type or entity_type.lower() == "unknown":
                errors.append(
                    f"REJECTED: Entity '{name}' requires explicit entity_type. "
                    f"Example: {{\"name\": \"{name}\", \"entity_type\": \"Concept\"}}. "
                    f"Valid types: Concept, Technique, Tool, Feature, Pattern, Function, Component, Model, Framework"
                )
                continue

            if name in self.entities:
                skipped.append(name)
                continue

            # Convert observation strings to Observation objects
            obs_list = []
            for obs in observations:
                if isinstance(obs, str):
                    obs_list.append(Observation(content=obs))
                elif isinstance(obs, dict):
                    obs_list.append(Observation(
                        content=obs.get("content", ""),
                        source=obs.get("source", "user"),
                        timestamp=obs.get("timestamp", time.time())
                    ))

            entity = Entity(name=name, entity_type=entity_type, observations=obs_list)
            # Compute embedding for new entity (async: keeps event loop free)
            await entity.compute_embedding_async()
            self.entities[name] = entity
            created.append(name)

        self._dirty = True
        await self._save_graph()

        if created:
            log_info("KG", f"create_entities: {len(created)} created", names=created[:5])
        if errors:
            log_error("KG", f"create_entities: {len(errors)} errors", first_error=errors[0][:80] if errors else None)

        return {
            "success": len(errors) == 0,
            "created": created,
            "skipped": skipped,
            "errors": errors if errors else None,
            "total_entities": len(self.entities)
        }

    async def create_relations(self, relations: List[dict]) -> Dict[str, Any]:
        """Create relations between entities."""
        await self._ensure_loaded()

        created = []
        errors = []

        for r in relations:
            from_entity = r.get("from", r.get("from_entity", "")).strip()
            to_entity = r.get("to", r.get("to_entity", "")).strip()
            relation_type = r.get("relation_type", r.get("relationType", "related_to"))
            bidirectional = r.get("bidirectional", False)
            weight = r.get("weight", 1.0)

            if not from_entity or not to_entity:
                errors.append(f"Missing from/to: {r}")
                continue

            # Check if entities exist (or auto-create)
            if from_entity not in self.entities:
                errors.append(f"Entity not found: {from_entity}")
                continue
            if to_entity not in self.entities:
                errors.append(f"Entity not found: {to_entity}")
                continue

            # Check for duplicate
            duplicate = any(
                rel.from_entity == from_entity and
                rel.to_entity == to_entity and
                rel.relation_type == relation_type
                for rel in self.relations
            )
            if duplicate:
                continue

            relation = Relation(
                from_entity=from_entity,
                to_entity=to_entity,
                relation_type=relation_type,
                bidirectional=bidirectional,
                weight=weight
            )
            self.relations.append(relation)
            created.append(f"{from_entity} --[{relation_type}]--> {to_entity}")

        self._dirty = True
        await self._save_graph()

        if created:
            log_info("KG", f"create_relations: {len(created)} created")
        if errors:
            log_error("KG", f"create_relations: {len(errors)} errors")

        return {
            "success": len(errors) == 0,
            "created": created,
            "errors": errors if errors else None,
            "total_relations": len(self.relations)
        }

    async def add_observations(self, entity_name: str, observations: List[str], source: str = "user") -> Dict[str, Any]:
        """Add observations to an entity."""
        await self._ensure_loaded()

        if entity_name not in self.entities:
            return {"success": False, "error": f"Entity not found: {entity_name}"}

        entity = self.entities[entity_name]

        if len(entity.observations) + len(observations) > MAX_OBSERVATIONS_PER_ENTITY:
            return {"success": False, "error": f"Would exceed max observations ({MAX_OBSERVATIONS_PER_ENTITY})"}

        # Add only new observations (smart deduplicate - catches near-duplicates)
        existing_texts = [o.content for o in entity.observations]
        added = []
        skipped_similar = []
        for obs in observations:
            # Check for similar existing observation (not just exact match)
            similar = _find_similar_observation(obs, existing_texts)
            if similar:
                skipped_similar.append({"new": obs, "similar_to": similar})
            else:
                entity.observations.append(Observation(content=obs, source=source))
                added.append(obs)
                existing_texts.append(obs)

        # Recompute embedding since content changed (async)
        await entity.compute_embedding_async()
        entity.updated_at = time.time()
        self._dirty = True
        await self._save_graph()

        result = {
            "success": True,
            "entity": entity_name,
            "added": added,
            "total_observations": len(entity.observations)
        }
        if skipped_similar:
            result["skipped_similar"] = skipped_similar
        return result

    async def delete_entities(self, names: List[str]) -> Dict[str, Any]:
        """Delete entities and their relations."""
        await self._ensure_loaded()

        # Snapshot entities BEFORE deletion for audit/restore
        snapshots = []
        for name in names:
            if name in self.entities:
                snapshots.append(_snapshot_entity(self.entities[name], self.relations))

        deleted = []
        name_set = set(names)

        for name in names:
            if name in self.entities:
                del self.entities[name]
                deleted.append(name)

        # Remove relations involving deleted entities
        self.relations = [
            r for r in self.relations
            if r.from_entity not in name_set and r.to_entity not in name_set
        ]

        self._dirty = True
        await self._save_graph()

        if deleted:
            log_info("KG", f"delete_entities: {len(deleted)} deleted", names=deleted[:5])
            # Audit log with snapshots for restore capability
            _audit_log("delete_entities", {"names": deleted}, {"entities": snapshots})

        return {
            "success": True,
            "deleted": deleted,
            "remaining_entities": len(self.entities)
        }

    async def delete_relations(self, relations: List[dict]) -> Dict[str, Any]:
        """Delete specific relations."""
        await self._ensure_loaded()

        deleted = 0
        for r in relations:
            from_entity = r.get("from", r.get("from_entity", ""))
            to_entity = r.get("to", r.get("to_entity", ""))
            relation_type = r.get("relation_type", r.get("relationType", ""))

            before = len(self.relations)
            self.relations = [
                rel for rel in self.relations
                if not (
                    rel.from_entity == from_entity and
                    rel.to_entity == to_entity and
                    rel.relation_type == relation_type
                )
            ]
            deleted += before - len(self.relations)

        self._dirty = True
        await self._save_graph()

        return {
            "success": True,
            "deleted_count": deleted,
            "remaining_relations": len(self.relations)
        }

    async def remove_observation(self, entity_name: str, observation: str) -> Dict[str, Any]:
        """Remove a specific observation from an entity."""
        await self._ensure_loaded()

        if entity_name not in self.entities:
            return {"success": False, "error": f"Entity not found: {entity_name}"}

        entity = self.entities[entity_name]
        original_count = len(entity.observations)
        
        # Find and remove matching observation
        entity.observations = [
            o for o in entity.observations
            if o.content != observation
        ]
        
        removed = original_count - len(entity.observations)
        
        if removed == 0:
            return {"success": False, "error": f"Observation not found in entity '{entity_name}'"}
        
        # Recompute embedding since content changed (async)
        await entity.compute_embedding_async()
        entity.updated_at = time.time()
        self._dirty = True
        await self._save_graph()

        # Audit log (lighter - just the removed observation, not full entity snapshot)
        _audit_log("remove_observation", {"entity_name": entity_name, "observation": observation})

        return {
            "success": True,
            "entity": entity_name,
            "removed": observation,
            "remaining_observations": len(entity.observations)
        }

    async def update_entity(self, entity_name: str, updates: dict) -> Dict[str, Any]:
        """
        Update entity fields (entity_type, description, aliases, parent_type).
        Does NOT update observations - use add_observations/remove_observation for that.
        """
        await self._ensure_loaded()

        if entity_name not in self.entities:
            return {"success": False, "error": f"Entity not found: {entity_name}"}

        entity = self.entities[entity_name]
        changed = []

        if "entity_type" in updates:
            new_type = updates["entity_type"].strip()
            if new_type and new_type.lower() != "unknown":
                entity.entity_type = new_type
                changed.append("entity_type")
            else:
                return {"success": False, "error": "entity_type cannot be empty or 'unknown'"}

        if "description" in updates:
            entity.description = updates["description"]
            changed.append("description")

        if "aliases" in updates:
            entity.aliases = updates["aliases"] if isinstance(updates["aliases"], list) else [updates["aliases"]]
            changed.append("aliases")

        if "parent_type" in updates:
            entity.parent_type = updates["parent_type"]
            changed.append("parent_type")

        if not changed:
            return {"success": False, "error": "No valid fields to update. Use: entity_type, description, aliases, parent_type"}

        entity.updated_at = time.time()
        # Recompute embedding if type changed (affects search text)
        if "entity_type" in changed:
            await entity.compute_embedding_async()
        
        self._dirty = True
        await self._save_graph()

        return {
            "success": True,
            "entity": entity_name,
            "updated_fields": changed
        }

    async def rename_entity(self, old_name: str, new_name: str) -> Dict[str, Any]:
        """Rename an entity and update all relations pointing to it."""
        await self._ensure_loaded()

        if old_name not in self.entities:
            return {"success": False, "error": f"Entity not found: {old_name}"}

        if new_name in self.entities:
            return {"success": False, "error": f"Entity already exists: {new_name}. Use merge_entities instead."}

        # Snapshot BEFORE rename for audit/restore
        snapshot = _snapshot_entity(self.entities[old_name], self.relations)

        # Move entity to new name
        entity = self.entities[old_name]
        entity.name = new_name
        entity.updated_at = time.time()
        
        # Add old name to aliases if not already there
        if old_name not in entity.aliases:
            entity.aliases.append(old_name)
        
        del self.entities[old_name]
        self.entities[new_name] = entity
        
        # Recompute embedding with new name (async)
        await entity.compute_embedding_async()

        # Update all relations
        relations_updated = 0
        for rel in self.relations:
            if rel.from_entity == old_name:
                rel.from_entity = new_name
                relations_updated += 1
            if rel.to_entity == old_name:
                rel.to_entity = new_name
                relations_updated += 1

        self._dirty = True
        await self._save_graph()

        # Audit log for restore capability
        _audit_log("rename_entity", {"old_name": old_name, "new_name": new_name}, snapshot)

        return {
            "success": True,
            "old_name": old_name,
            "new_name": new_name,
            "relations_updated": relations_updated
        }

    async def merge_entities(self, source_name: str, target_name: str) -> Dict[str, Any]:
        """
        Merge source entity into target entity.
        - Combines observations (deduped)
        - Redirects all relations from source to target
        - Adds source name to target's aliases
        - Deletes source entity
        """
        await self._ensure_loaded()

        if source_name not in self.entities:
            return {"success": False, "error": f"Source entity not found: {source_name}"}

        if target_name not in self.entities:
            return {"success": False, "error": f"Target entity not found: {target_name}"}

        # Snapshot source entity BEFORE merge for audit/restore
        source_snapshot = _snapshot_entity(self.entities[source_name], self.relations)

        source = self.entities[source_name]
        target = self.entities[target_name]

        # Merge observations (smart dedupe - catches near-duplicates)
        existing_texts = [o.content for o in target.observations]
        obs_added = 0
        obs_skipped = []
        for obs in source.observations:
            similar = _find_similar_observation(obs.content, existing_texts)
            if similar:
                obs_skipped.append({"skipped": obs.content, "similar_to": similar})
            else:
                target.observations.append(obs)
                existing_texts.append(obs.content)
                obs_added += 1

        # Merge aliases
        if source_name not in target.aliases:
            target.aliases.append(source_name)
        for alias in source.aliases:
            if alias not in target.aliases:
                target.aliases.append(alias)

        # Redirect relations
        relations_redirected = 0
        relations_to_remove = []
        for i, rel in enumerate(self.relations):
            # Skip self-referential relations that would result
            if rel.from_entity == source_name and rel.to_entity == target_name:
                relations_to_remove.append(i)
                continue
            if rel.from_entity == target_name and rel.to_entity == source_name:
                relations_to_remove.append(i)
                continue
                
            if rel.from_entity == source_name:
                rel.from_entity = target_name
                relations_redirected += 1
            if rel.to_entity == source_name:
                rel.to_entity = target_name
                relations_redirected += 1

        # Remove self-referential relations (reverse order to preserve indices)
        for i in reversed(relations_to_remove):
            del self.relations[i]

        # Delete source entity
        del self.entities[source_name]

        # Update target
        target.updated_at = time.time()
        await target.compute_embedding_async()

        self._dirty = True
        await self._save_graph()

        # Audit log for restore capability (source entity is gone, but snapshot has full state)
        _audit_log("merge_entities", {"source_entity": source_name, "target": target_name}, source_snapshot)

        result = {
            "success": True,
            "merged": source_name,
            "into": target_name,
            "observations_added": obs_added,
            "relations_redirected": relations_redirected,
            "total_entities": len(self.entities)
        }
        if obs_skipped:
            result["observations_skipped"] = obs_skipped
        return result

    async def batch(self, operations: List[dict]) -> Dict[str, Any]:
        """
        Execute multiple operations atomically.
        
        Operations format:
        [
            {"op": "add_observations", "entity_name": "X", "observations": [...]},
            {"op": "remove_observation", "entity_name": "X", "observation": "..."},
            {"op": "update_entity", "entity_name": "X", "updates": {...}},
            {"op": "rename_entity", "old_name": "X", "new_name": "Y"},
            {"op": "merge_entities", "source": "X", "target": "Y"},
            {"op": "create_entities", "entities": [...]},
            {"op": "create_relations", "relations": [...]},
            {"op": "delete_entities", "names": [...]},
            {"op": "delete_relations", "relations": [...]}
        ]
        
        All operations are executed in order. If any fails, subsequent ops still run.
        """
        await self._ensure_loaded()

        results = []
        success_count = 0
        error_count = 0

        for i, op_def in enumerate(operations):
            op = op_def.get("op", "").lower()
            try:
                if op == "add_observations":
                    r = await self.add_observations(
                        op_def.get("entity_name", ""),
                        op_def.get("observations", []),
                        op_def.get("source", "user")
                    )
                elif op == "remove_observation":
                    r = await self.remove_observation(
                        op_def.get("entity_name", ""),
                        op_def.get("observation", "")
                    )
                elif op == "update_entity":
                    r = await self.update_entity(
                        op_def.get("entity_name", ""),
                        op_def.get("updates", {})
                    )
                elif op == "rename_entity":
                    r = await self.rename_entity(
                        op_def.get("old_name", ""),
                        op_def.get("new_name", "")
                    )
                elif op == "merge_entities":
                    # Accept both "source_entity" (wrapper API) and "source" (legacy)
                    src = op_def.get("source_entity") or op_def.get("source") or ""
                    tgt = op_def.get("target") or ""
                    r = await self.merge_entities(src, tgt)
                elif op == "create_entities":
                    r = await self.create_entities(op_def.get("entities", []))
                elif op == "create_relations":
                    r = await self.create_relations(op_def.get("relations", []))
                elif op == "delete_entities":
                    r = await self.delete_entities(op_def.get("names", []))
                elif op == "delete_relations":
                    r = await self.delete_relations(op_def.get("relations", []))
                else:
                    r = {"success": False, "error": f"Unknown operation: {op}"}
                
                if r.get("success"):
                    success_count += 1
                else:
                    error_count += 1
                results.append({"op": op, "index": i, **r})
                
            except Exception as e:
                error_count += 1
                results.append({"op": op, "index": i, "success": False, "error": str(e)})

        return {
            "success": error_count == 0,
            "total_operations": len(operations),
            "succeeded": success_count,
            "failed": error_count,
            "results": results
        }

    async def search(self, query: str, limit: int = 10, 
                     mode: str = "hybrid", min_similarity: float = None,
                     preprocess: bool = True) -> Dict[str, Any]:
        """
        Search entities using semantic and/or keyword matching.
        
        Args:
            query: Search query string
            limit: Max results to return
            mode: "semantic", "keyword", or "hybrid" (default)
            min_similarity: Minimum semantic similarity threshold (default from config)
            preprocess: If True (default), apply query preprocessing (normalization,
                       synonym expansion) for enhanced matching. Set False for exact match.
        
        Returns:
            Matching entities with scores and related relations
        """
        await self._ensure_loaded()

        # Validate inputs
        if not query.strip():
            return {"success": True, "entities": [], "relations": [], "total_matches": 0, "mode": mode}

        if mode not in ("semantic", "keyword", "hybrid"):
            return {"success": False, "error": f"Invalid mode: {mode}. Use: semantic, keyword, hybrid"}

        if min_similarity is None:
            min_similarity = KG_MIN_SIMILARITY

        # Check if semantic search is available
        use_semantic = mode in ("semantic", "hybrid") and EMBEDDINGS_AVAILABLE
        if mode == "semantic" and not EMBEDDINGS_AVAILABLE:
            return {"success": False, "error": "Semantic search unavailable: embeddings module not loaded"}

        # Apply query preprocessing if enabled
        if preprocess and PREPROCESS_AVAILABLE:
            try:
                normalized_query, query_length, expanded_tokens = preprocess_query(query)
                search_query = " ".join(expanded_tokens) if expanded_tokens else normalized_query
                # For keyword matching, use expanded tokens as separate keywords
                keyword_tokens = set(expanded_tokens) if expanded_tokens else {normalized_query.lower()}
            except Exception:
                search_query = query
                keyword_tokens = {query.lower()}
        else:
            search_query = query
            keyword_tokens = {query.lower()}

        query_vec = embed_text_np(search_query) if use_semantic else None

        results = []
        for entity in self.entities.values():
            semantic_sim = 0.0
            keyword_score = 0

            # Semantic scoring
            if use_semantic and entity.embedding:
                semantic_sim = _cosine_sim(query_vec, entity.embedding)

            # Keyword scoring (enhanced with expanded tokens)
            if mode in ("keyword", "hybrid"):
                entity_name_lower = entity.name.lower()
                entity_type_lower = entity.entity_type.lower()
                
                for kw in keyword_tokens:
                    if kw in entity_name_lower:
                        keyword_score += 10
                    if kw in entity_type_lower:
                        keyword_score += 5
                    for obs in entity.observations:
                        if kw in obs.content.lower():
                            keyword_score += 1

            # Combined scoring based on mode
            if mode == "semantic":
                final_score = semantic_sim
                if semantic_sim < min_similarity:
                    continue
            elif mode == "keyword":
                final_score = float(keyword_score)
                if keyword_score == 0:
                    continue
            else:  # hybrid
                # Normalize keyword score (max typical is ~16)
                norm_keyword = min(keyword_score / 16.0, 1.0)
                final_score = (KG_SEMANTIC_WEIGHT * semantic_sim) + (KG_KEYWORD_WEIGHT * norm_keyword)
                # Include if either semantic or keyword matches
                if semantic_sim < min_similarity and keyword_score == 0:
                    continue

            results.append({
                "name": entity.name,
                "type": entity.entity_type,
                "observations": [o.content for o in entity.observations[:5]],
                "semantic_similarity": round(semantic_sim, 4),
                "keyword_score": keyword_score,
                "score": round(final_score, 4)
            })


        # Sort by score and limit
        results.sort(key=lambda x: x["score"], reverse=True)
        results = results[:limit]

        # Find relations between matching entities
        matching_names = {e["name"] for e in results}
        related_relations = [
            {
                "from": r.from_entity,
                "to": r.to_entity,
                "type": r.relation_type,
                "bidirectional": r.bidirectional,
                "confidence": r.confidence,
                "source": r.source
            }
            for r in self.relations
            if r.from_entity in matching_names or r.to_entity in matching_names
        ]

        log_debug("KG", f"search: query='{query[:50]}' mode={mode} matches={len(results)}")

        return {
            "success": True,
            "entities": results,
            "relations": related_relations[:20],
            "total_matches": len(results),
            "mode": mode,
            "embeddings_available": EMBEDDINGS_AVAILABLE
        }

    async def get_neighbors(self, entity_name: str, depth: int = 1) -> Dict[str, Any]:
        """Get entities connected to a given entity."""
        await self._ensure_loaded()

        if entity_name not in self.entities:
            return {"success": False, "error": f"Entity not found: {entity_name}"}

        visited: Set[str] = {entity_name}
        frontier: Set[str] = {entity_name}

        for _ in range(depth):
            new_frontier: Set[str] = set()
            for name in frontier:
                for rel in self.relations:
                    if rel.from_entity == name and rel.to_entity not in visited:
                        new_frontier.add(rel.to_entity)
                    if rel.to_entity == name and rel.bidirectional and rel.from_entity not in visited:
                        new_frontier.add(rel.from_entity)
            visited.update(new_frontier)
            frontier = new_frontier

        # Gather entity info
        neighbors = []
        for name in visited:
            if name == entity_name:
                continue
            entity = self.entities.get(name)
            if entity:
                neighbors.append({
                    "name": entity.name,
                    "type": entity.entity_type,
                    "observations": [o.content for o in entity.observations[:3]]
                })

        # Get relations between visited entities
        relations = [
            {
                "from": r.from_entity,
                "to": r.to_entity,
                "type": r.relation_type,
                "bidirectional": r.bidirectional,
                "confidence": r.confidence,
                "source": r.source
            }
            for r in self.relations
            if r.from_entity in visited and r.to_entity in visited
        ]

        return {
            "success": True,
            "entity": entity_name,
            "neighbors": neighbors,
            "relations": relations
        }

    async def get_stats(self) -> Dict[str, Any]:
        """Get graph statistics."""
        await self._ensure_loaded()

        # Count by type
        type_counts: Dict[str, int] = {}
        for entity in self.entities.values():
            type_counts[entity.entity_type] = type_counts.get(entity.entity_type, 0) + 1

        # Relation type counts
        relation_type_counts: Dict[str, int] = {}
        for rel in self.relations:
            relation_type_counts[rel.relation_type] = relation_type_counts.get(rel.relation_type, 0) + 1

        # Most connected entities
        connection_counts: Dict[str, int] = {}
        for rel in self.relations:
            connection_counts[rel.from_entity] = connection_counts.get(rel.from_entity, 0) + 1
            connection_counts[rel.to_entity] = connection_counts.get(rel.to_entity, 0) + 1

        most_connected = sorted(connection_counts.items(), key=lambda x: x[1], reverse=True)[:10]

        # Count entities with embeddings
        with_embeddings = sum(1 for e in self.entities.values() if e.embedding)

        return {
            "success": True,
            "total_entities": len(self.entities),
            "total_relations": len(self.relations),
            "entities_with_embeddings": with_embeddings,
            "entity_types": type_counts,
            "relation_types": relation_type_counts,
            "most_connected": [{"name": n, "connections": c} for n, c in most_connected],
            "semantic_search_available": EMBEDDINGS_AVAILABLE
        }

    async def read_graph(self, limit: int = 100) -> Dict[str, Any]:
        """Read the full graph (with optional limit)."""
        await self._ensure_loaded()

        entities = [
            {
                "name": e.name,
                "type": e.entity_type,
                "observations": [o.content for o in e.observations],
                "has_embedding": e.embedding is not None,
                "created_at": e.created_at
            }
            for e in list(self.entities.values())[:limit]
        ]

        relations = [
            {
                "from": r.from_entity,
                "to": r.to_entity,
                "type": r.relation_type,
                "bidirectional": r.bidirectional,
                "confidence": r.confidence,
                "source": r.source
            }
            for r in self.relations[:limit * 2]
        ]

        return {
            "success": True,
            "entities": entities,
            "relations": relations,
            "truncated": len(self.entities) > limit
        }

    async def prune(self, min_connections: int = 0, max_age_days: float = None, 
                    dry_run: bool = True) -> Dict[str, Any]:
        """
        Prune orphaned or stale entities.
        
        Args:
            min_connections: Only prune entities with <= this many connections (default 0 = orphans)
            max_age_days: Only prune entities older than this (default None = any age)
            dry_run: If True, just report candidates without deleting (default True)
        
        Returns:
            List of entities that would be/were pruned
        """
        await self._ensure_loaded()

        # Count connections per entity
        connection_counts: Dict[str, int] = {}
        for rel in self.relations:
            connection_counts[rel.from_entity] = connection_counts.get(rel.from_entity, 0) + 1
            connection_counts[rel.to_entity] = connection_counts.get(rel.to_entity, 0) + 1

        now = time.time()
        candidates = []

        for entity in self.entities.values():
            connections = connection_counts.get(entity.name, 0)
            if connections > min_connections:
                continue

            if max_age_days is not None:
                age_days = (now - entity.created_at) / 86400
                if age_days < max_age_days:
                    continue

            candidates.append({
                "name": entity.name,
                "type": entity.entity_type,
                "connections": connections,
                "age_days": round((now - entity.created_at) / 86400, 1)
            })

        if dry_run:
            return {
                "success": True,
                "dry_run": True,
                "candidates": candidates,
                "count": len(candidates)
            }

        # Actually delete
        names_to_delete = set(c["name"] for c in candidates)
        for name in names_to_delete:
            if name in self.entities:
                del self.entities[name]

        # Also remove relations referencing deleted entities
        self.relations = [
            rel for rel in self.relations
            if rel.from_entity not in names_to_delete and rel.to_entity not in names_to_delete
        ]

        self._dirty = True
        await self._save_graph()

        return {
            "success": True,
            "dry_run": False,
            "deleted": candidates,
            "count": len(candidates),
            "remaining_entities": len(self.entities)
        }


# Global manager instance
_KG_MANAGER: Optional[KnowledgeGraphManager] = None


def _get_manager() -> KnowledgeGraphManager:
    """Get or create the knowledge graph manager."""
    global _KG_MANAGER
    if _KG_MANAGER is None:
        _KG_MANAGER = KnowledgeGraphManager()
    return _KG_MANAGER


async def knowledge_graph(
    action: str,
    entities: Optional[List[dict]] = None,
    relations: Optional[List[dict]] = None,
    entity_name: str = "",
    names: Optional[List[str]] = None,
    observations: Optional[List[str]] = None,
    observation: str = "",  # Single observation for remove_observation
    updates: Optional[dict] = None,  # For update_entity
    old_name: str = "",  # For rename_entity
    new_name: str = "",  # For rename_entity
    source_entity: str = "",  # For merge_entities (renamed from 'source' to avoid conflict)
    target: str = "",  # For merge_entities
    operations: Optional[List[dict]] = None,  # For batch
    query: str = "",
    depth: int = 1,
    limit: int = 10,
    source: str = "user",
    mode: str = "hybrid",
    min_similarity: float = None,
    min_connections: int = 0,
    max_age_days: float = None,
    dry_run: bool = True,
    preprocess: bool = True,
) -> Dict[str, Any]:
    """
    Knowledge graph operations for structured entity-relation memory.

    Actions:
        create_entities - Create new entities (requires entities list)
        create_relations - Create relations between entities (requires relations list)
        add_observations - Add observations to entity (requires entity_name, observations)
        remove_observation - Remove single observation (requires entity_name, observation)
        update_entity - Update entity fields (requires entity_name, updates dict)
        rename_entity - Rename entity (requires old_name, new_name)
        merge_entities - Merge source into target (requires source_entity, target)
        delete_entities - Delete entities by name (requires names list)
        delete_relations - Delete specific relations (requires relations list)
        search - Search entities (query, limit, mode='hybrid'|'semantic'|'keyword', min_similarity)
        neighbors - Get entities connected to a given entity (requires entity_name)
        stats - Get graph statistics
        read - Read the full graph (with limit)
        prune - Remove orphaned/stale entities (min_connections, max_age_days, dry_run)
        batch - Execute multiple operations (requires operations list)

    Entity format: {name: str, entity_type: str, observations: [str]}
    Relation format: {from: str, to: str, relation_type: str, bidirectional?: bool}
    Updates format: {entity_type?: str, description?: str, aliases?: [str], parent_type?: str}
    Batch format: [{op: str, ...params}, ...]

    Search modes:
        - semantic: Uses embeddings for similarity (finds conceptually related entities)
        - keyword: Original substring matching
        - hybrid: Combines both (70% semantic + 30% keyword by default)

    Use for: tracking project components, people, concepts, dependencies, decisions.
    """
    action = action.lower().strip()
    manager = _get_manager()

    if action == "create_entities":
        if not entities:
            return {"success": False, "error": "entities list required"}
        return await manager.create_entities(entities)

    elif action == "create_relations":
        if not relations:
            return {"success": False, "error": "relations list required"}
        return await manager.create_relations(relations)

    elif action == "add_observations":
        if not entity_name:
            return {"success": False, "error": "entity_name required"}
        if not observations:
            return {"success": False, "error": "observations list required"}
        return await manager.add_observations(entity_name, observations, source)

    elif action == "remove_observation":
        if not entity_name:
            return {"success": False, "error": "entity_name required"}
        if not observation:
            return {"success": False, "error": "observation required"}
        return await manager.remove_observation(entity_name, observation)

    elif action == "update_entity":
        if not entity_name:
            return {"success": False, "error": "entity_name required"}
        if not updates:
            return {"success": False, "error": "updates dict required"}
        return await manager.update_entity(entity_name, updates)

    elif action == "rename_entity":
        if not old_name:
            return {"success": False, "error": "old_name required"}
        if not new_name:
            return {"success": False, "error": "new_name required"}
        return await manager.rename_entity(old_name, new_name)

    elif action == "merge_entities":
        if not source_entity:
            return {"success": False, "error": "source_entity required"}
        if not target:
            return {"success": False, "error": "target required"}
        return await manager.merge_entities(source_entity, target)

    elif action == "batch":
        if not operations:
            return {"success": False, "error": "operations list required"}
        return await manager.batch(operations)

    elif action == "delete_entities":
        if not names:
            return {"success": False, "error": "names list required"}
        return await manager.delete_entities(names)

    elif action == "delete_relations":
        if not relations:
            return {"success": False, "error": "relations list required"}
        return await manager.delete_relations(relations)

    elif action == "search":
        if not query:
            return {"success": False, "error": "query required"}
        return await manager.search(query, limit, mode, min_similarity, preprocess)

    elif action == "neighbors":
        if not entity_name:
            return {"success": False, "error": "entity_name required"}
        return await manager.get_neighbors(entity_name, depth)

    elif action == "stats":
        return await manager.get_stats()

    elif action == "read":
        return await manager.read_graph(limit)

    elif action == "prune":
        return await manager.prune(min_connections, max_age_days, dry_run)

    else:
        return {
            "success": False,
            "error": f"Unknown action: {action}. Valid: create_entities, create_relations, add_observations, remove_observation, update_entity, rename_entity, merge_entities, batch, delete_entities, delete_relations, search, neighbors, stats, read, prune"
        }
