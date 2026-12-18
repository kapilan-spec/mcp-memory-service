# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HydraDB-backed graph storage for memory associations.

Same public async interface as ``GraphStorage`` and ``MilvusGraphStorage``.
Memories stay on whatever backend the deployment already uses. This class only
stores association edges and entity links.

HydraDB speaks Bolt and a documented OpenCypher subset. It is not a Neo4j or
Neptune stand-in. Statements here stay inside that subset:

* auto-commit ``session.run`` only (no explicit transaction)
* caller-supplied non-negative integer node ids
* one directed relationship type per hop
* property projections, never ``RETURN *``
* no ``IN``, ``CONTAINS``, ``IS NULL``, or ``ENDS WITH``

Variable-length paths, ``as_of``, and store filters are applied while walking
one hop at a time, the same way ``MilvusGraphStorage`` walks its collection.
"""

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit, urlunsplit

from ..compat import _sanitize_log_value
from ..models.ontology import (
    get_aliases_for_entity,
    get_entity_aliases,
    is_symmetric_relationship,
    resolve_entity_alias,
    validate_relationship,
)
from .graph import _merge_entity_alias_rows, normalize_entity_id

logger = logging.getLogger(__name__)

_ID_MASK = (1 << 63) - 1
_UNWIND_BATCH = 1024
_ENTITY_REL_TYPE = "has_entity"
_ASSOC_LABEL = "ASSOCIATED"
_ENTITY_LABEL = "HAS_ENTITY"

# Shared RETURN list. Property projections only.
_EDGE_RETURN = (
    "a.hash AS source_hash, b.hash AS target_hash, "
    "r.similarity AS similarity, r.connection_types AS connection_types, "
    "r.metadata AS metadata, r.relationship_type AS relationship_type, "
    "r.created_at AS created_at, r.store AS store"
)
_ENTITY_RETURN = (
    "a.hash AS source_hash, b.name AS target_hash, "
    "r.similarity AS similarity, r.connection_types AS connection_types, "
    "r.metadata AS metadata, r.relationship_type AS relationship_type, "
    "r.created_at AS created_at, r.store AS store"
)


def _cypher(text: str) -> str:
    return text.strip()


CYPHER_UPSERT_MEMORY = _cypher(
    """
UNWIND $rows AS row
MERGE (n {id: row.id})
SET n:Memory, n.hash = row.hash, n.kind = row.kind
"""
)
CYPHER_UPSERT_ENTITY = _cypher(
    """
UNWIND $rows AS row
MERGE (n {id: row.id})
SET n:Entity, n.entity_id = row.entity_id, n.name = row.name, n.kind = row.kind
"""
)
CYPHER_MERGE_ASSOCIATED = _cypher(
    """
MERGE (a:Memory {id: $src_id})-[r:ASSOCIATED {id: $edge_id}]->(b:Memory {id: $dst_id})
SET r.similarity = $similarity, r.connection_types = $connection_types,
    r.metadata = $metadata, r.relationship_type = $relationship_type,
    r.created_at = $created_at, r.store = $store
"""
)
CYPHER_MERGE_ENTITY_EDGE = _cypher(
    """
MERGE (a:Memory {id: $src_id})-[r:HAS_ENTITY {id: $edge_id}]->(b:Entity {id: $dst_id})
SET r.similarity = $similarity, r.connection_types = $connection_types,
    r.metadata = $metadata, r.relationship_type = $relationship_type,
    r.created_at = $created_at, r.store = $store
"""
)
CYPHER_OUTGOING = _cypher(
    f"""
UNWIND $rows AS row
MATCH (a:Memory {{id: row.id}})-[r:{_ASSOC_LABEL}]->(b:Memory)
RETURN {_EDGE_RETURN}
"""
)
CYPHER_INCOMING = _cypher(
    f"""
UNWIND $rows AS row
MATCH (a:Memory)-[r:{_ASSOC_LABEL}]->(b:Memory {{id: row.id}})
RETURN {_EDGE_RETURN}
"""
)
CYPHER_ENTITY_FROM_MEMORY = _cypher(
    f"""
UNWIND $rows AS row
MATCH (a:Memory {{id: row.id}})-[r:{_ENTITY_LABEL}]->(b:Entity)
RETURN {_ENTITY_RETURN}
"""
)
CYPHER_ENTITY_TO = _cypher(
    f"""
UNWIND $rows AS row
MATCH (a:Memory)-[r:{_ENTITY_LABEL}]->(b:Entity {{id: row.id}})
RETURN {_ENTITY_RETURN}
"""
)
CYPHER_PAIR = _cypher(
    f"""
MATCH (a:Memory {{id: $src_id}})-[r:{_ASSOC_LABEL}]->(b:Memory {{id: $dst_id}})
RETURN {_EDGE_RETURN}
"""
)
CYPHER_PAIR_TYPED = _cypher(
    """
MATCH (a:Memory {id: $src_id})-[r:ASSOCIATED]->(b:Memory {id: $dst_id})
WHERE r.relationship_type = $relationship_type
RETURN r.relationship_type AS relationship_type
"""
)
CYPHER_DELETE_PAIR = _cypher(
    """
MATCH (a:Memory {id: $src_id})-[r:ASSOCIATED]->(b:Memory {id: $dst_id})
DELETE r
"""
)
CYPHER_DELETE_OUT = _cypher(
    """
UNWIND $rows AS row
MATCH (a:Memory {id: row.id})-[r:ASSOCIATED]->(b:Memory)
DELETE r
"""
)
CYPHER_DELETE_IN = _cypher(
    """
UNWIND $rows AS row
MATCH (a:Memory)-[r:ASSOCIATED]->(b:Memory {id: row.id})
DELETE r
"""
)
CYPHER_DELETE_ENTITY_OUT = _cypher(
    """
UNWIND $rows AS row
MATCH (a:Memory {id: row.id})-[r:HAS_ENTITY]->(b:Entity)
DELETE r
"""
)
CYPHER_DELETE_ENTITY_IN = _cypher(
    """
UNWIND $rows AS row
MATCH (a:Memory)-[r:HAS_ENTITY]->(b:Entity {id: row.id})
DELETE r
"""
)
CYPHER_COUNT_TYPE = _cypher(
    """
MATCH (a:Memory)-[r:ASSOCIATED]->(b:Memory)
WHERE r.relationship_type = $relationship_type
RETURN count(*) AS deleted
"""
)
CYPHER_DELETE_TYPE = _cypher(
    """
MATCH (a:Memory)-[r:ASSOCIATED]->(b:Memory)
WHERE r.relationship_type = $relationship_type
DELETE r
"""
)
CYPHER_COUNT_HAS_ENTITY = _cypher(
    """
MATCH (a:Memory)-[r:HAS_ENTITY]->(b:Entity)
RETURN count(*) AS deleted
"""
)
CYPHER_DELETE_HAS_ENTITY = _cypher(
    """
MATCH (a:Memory)-[r:HAS_ENTITY]->(b:Entity)
DELETE r
"""
)
CYPHER_SNAPSHOT_ASSOC = _cypher(
    """
MATCH (a:Memory)-[r:ASSOCIATED]->(b:Memory)
RETURN a.hash AS source_hash, b.hash AS target_hash,
    r.relationship_type AS relationship_type
"""
)
CYPHER_SNAPSHOT_ENTITY = _cypher(
    """
MATCH (a:Memory)-[r:HAS_ENTITY]->(b:Entity)
RETURN a.hash AS source_hash, b.name AS target_hash,
    r.relationship_type AS relationship_type
"""
)
CYPHER_ASSOC_OF_TYPE = _cypher(
    """
MATCH (a:Memory)-[r:ASSOCIATED]->(b:Memory)
WHERE r.relationship_type = $relationship_type
RETURN a.hash AS source_hash, b.hash AS target_hash
"""
)
CYPHER_ALL_ENTITY = _cypher(
    f"""
MATCH (a:Memory)-[r:{_ENTITY_LABEL}]->(b:Entity)
RETURN {_ENTITY_RETURN}
"""
)

ALL_CYPHER = (
    CYPHER_UPSERT_MEMORY,
    CYPHER_UPSERT_ENTITY,
    CYPHER_MERGE_ASSOCIATED,
    CYPHER_MERGE_ENTITY_EDGE,
    CYPHER_OUTGOING,
    CYPHER_INCOMING,
    CYPHER_ENTITY_FROM_MEMORY,
    CYPHER_ENTITY_TO,
    CYPHER_PAIR,
    CYPHER_PAIR_TYPED,
    CYPHER_DELETE_PAIR,
    CYPHER_DELETE_OUT,
    CYPHER_DELETE_IN,
    CYPHER_DELETE_ENTITY_OUT,
    CYPHER_DELETE_ENTITY_IN,
    CYPHER_COUNT_TYPE,
    CYPHER_DELETE_TYPE,
    CYPHER_COUNT_HAS_ENTITY,
    CYPHER_DELETE_HAS_ENTITY,
    CYPHER_SNAPSHOT_ASSOC,
    CYPHER_SNAPSHOT_ENTITY,
    CYPHER_ASSOC_OF_TYPE,
    CYPHER_ALL_ENTITY,
)


class HydraDBConnectionError(RuntimeError):
    """Driver or Bolt failure whose message has had secrets removed."""


def hydradb_node_id(key: str) -> int:
    """Map a string key to a non-negative 63-bit integer.

    HydraDB requires caller-supplied integer ids. The same key always maps to
    the same id, so MERGE can find the node again.
    """
    digest = hashlib.sha256(key.encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, "big") & _ID_MASK


def memory_node_id(memory_hash: str) -> int:
    """Integer id for a memory node. The original hash is stored on the node."""
    return hydradb_node_id(f"memory:{memory_hash}")


def entity_node_id(entity_name: str) -> int:
    """Integer id for an entity node, keyed by its normalized name."""
    canonical = resolve_entity_alias(entity_name or "")
    return hydradb_node_id(f"entity:{normalize_entity_id(canonical)}")


def _edge_id(source: str, target: str) -> int:
    return hydradb_node_id(f"edge:{source}\0{target}")


def _public_uri(uri: str) -> str:
    """Bolt URI safe to log: scheme, host, port, path. No userinfo or query."""
    parts = urlsplit(uri)
    host = parts.hostname or ""
    if not host:
        return _sanitize_log_value(uri.split("@")[-1])
    netloc = f"[{host}]" if ":" in host else host
    if parts.port:
        netloc = f"{netloc}:{parts.port}"
    cleaned = urlunsplit((parts.scheme, netloc, parts.path, "", ""))
    return _sanitize_log_value(cleaned)


def default_driver_factory(uri: str, auth: Optional[Tuple[str, str]]) -> Any:
    """Open an async Bolt driver. Imported here so the extra stays optional."""
    try:
        from neo4j import AsyncGraphDatabase
    except ImportError as exc:
        raise ImportError(
            "neo4j is required for HydraDBGraphStorage. "
            "Install with: pip install 'mcp-memory-service[hydradb]'"
        ) from exc
    if auth is None:
        return AsyncGraphDatabase.driver(uri)
    return AsyncGraphDatabase.driver(uri, auth=auth)


def _chunks(items: List[Any], size: int = _UNWIND_BATCH) -> List[List[Any]]:
    return [items[index:index + size] for index in range(0, len(items), size)]


def _parse_metadata(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _parse_connection_types(raw: Any) -> List[Any]:
    if isinstance(raw, list):
        return raw
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return [raw]
    return parsed if isinstance(parsed, list) else [raw]


def _as_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _normalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source_hash": row.get("source_hash") or "",
        "target_hash": row.get("target_hash") or "",
        "similarity": _as_float(row.get("similarity")),
        "connection_types": _parse_connection_types(row.get("connection_types")),
        "metadata": _parse_metadata(row.get("metadata")),
        "relationship_type": row.get("relationship_type") or "related",
        "created_at": _as_float(row.get("created_at")),
        "store": row.get("store") or "default",
    }


def _store_matches(row: Dict[str, Any], store: Optional[str]) -> bool:
    if store in (None, "all"):
        return True
    return row.get("store") == store


def _edge_valid_at_as_of(row: Dict[str, Any], as_of: float) -> bool:
    """True when the edge's valid_from/valid_until window contains ``as_of``.

    Edges with no window always pass. Unparseable bounds pass, matching
    ``GraphStorage.find_connected``.
    """
    meta = row.get("metadata") or {}
    if not isinstance(meta, dict):
        return True
    try:
        valid_from = meta.get("valid_from")
        valid_until = meta.get("valid_until")
        if valid_from is not None and float(valid_from) > as_of:
            return False
        if valid_until is not None and float(valid_until) < as_of:
            return False
    except (TypeError, ValueError):
        return True
    return True


def _row_visible(
    row: Dict[str, Any],
    relationship_types: Optional[List[str]],
    as_of: Optional[float],
    store: Optional[str],
) -> bool:
    if not row.get("source_hash") or not row.get("target_hash"):
        return False
    if not _store_matches(row, store):
        return False
    if relationship_types is not None:
        if row.get("relationship_type") not in relationship_types:
            return False
    if as_of is not None and not _edge_valid_at_as_of(row, as_of):
        return False
    return True


def _association_refused(
    source_hash: str,
    target_hash: str,
    similarity: float,
    relationship_type: str,
) -> bool:
    """Log and report that a write should be dropped before it hits Bolt."""
    if not source_hash or not target_hash:
        logger.error("Invalid hash provided (empty string)")
        return True
    if source_hash == target_hash:
        logger.warning(
            "Cannot create self-loop: %s", _sanitize_log_value(source_hash)
        )
        return True
    if isinstance(similarity, bool) or not isinstance(similarity, (int, float)):
        logger.error(
            "Invalid similarity score %s, must be in range [0.0, 1.0]",
            _sanitize_log_value(similarity),
        )
        return True
    if not (0.0 <= float(similarity) <= 1.0):
        logger.error(
            "Invalid similarity score %s, must be in range [0.0, 1.0]",
            _sanitize_log_value(similarity),
        )
        return True
    if not validate_relationship(relationship_type):
        logger.error(
            "Invalid relationship type: %s",
            _sanitize_log_value(relationship_type),
        )
        return True
    return False


def _steps_out(node: str, other: str, frontier: Set[str], visited: Set[str]) -> bool:
    return node in frontier and other not in visited


def _linked_unvisited(
    row: Dict[str, Any],
    frontier: Set[str],
    visited: Set[str],
    direction: str,
) -> Optional[Tuple[str, str]]:
    """Return ``(neighbor, parent)`` when this edge leaves the frontier."""
    source = row.get("source_hash") or ""
    target = row.get("target_hash") or ""
    if direction != "incoming" and _steps_out(source, target, frontier, visited):
        return target, source
    if direction != "outgoing" and _steps_out(target, source, frontier, visited):
        return source, target
    return None


def _adjacency(edges: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    adjacency: Dict[str, Set[str]] = {}
    for edge in edges:
        source = edge.get("source_hash")
        target = edge.get("target_hash")
        if source and target:
            adjacency.setdefault(source, set()).add(target)
    return adjacency


def _reachable(
    start: str, adjacency: Dict[str, Set[str]], max_hops: int
) -> List[Tuple[str, int]]:
    found: List[Tuple[str, int]] = []
    frontier = {start}
    visited = {start}
    for depth in range(1, max_hops + 1):
        nxt: Set[str] = set()
        for node in frontier:
            nxt |= adjacency.get(node, set())
        nxt -= visited
        if not nxt:
            break
        visited |= nxt
        if depth >= 2:
            found.extend((node, depth) for node in nxt)
        frontier = nxt
    return found


def _neighbors_of(edges: List[Dict[str, Any]], memory_hash: str) -> List[str]:
    neighbors: List[str] = []
    for edge in edges:
        source = edge.get("source_hash")
        target = edge.get("target_hash")
        if source == memory_hash and target:
            neighbors.append(target)
        elif target == memory_hash and source:
            neighbors.append(source)
    return neighbors


def _count_second_hop(
    edges: List[Dict[str, Any]],
    neighbor_counts: Dict[str, int],
    memory_hash: str,
) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for edge in edges:
        source = edge.get("source_hash")
        target = edge.get("target_hash")
        for near, far in ((source, target), (target, source)):
            if near in neighbor_counts and far and far != memory_hash:
                counts[far] = counts.get(far, 0) + neighbor_counts[near]
    return counts


def _dedupe_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Set[Tuple[str, str, str]] = set()
    unique: List[Dict[str, Any]] = []
    for row in rows:
        key = (
            row.get("source_hash") or "",
            row.get("target_hash") or "",
            row.get("relationship_type") or "",
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def _count_value(rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    try:
        return int(rows[0].get("deleted") or 0)
    except (TypeError, ValueError):
        return 0


def _memory_row(memory_hash: str) -> Dict[str, Any]:
    return {
        "id": memory_node_id(memory_hash),
        "hash": memory_hash,
        "kind": "memory",
    }


def _entity_row(entity_name: str) -> Dict[str, Any]:
    canonical = resolve_entity_alias(entity_name)
    return {
        "id": entity_node_id(canonical),
        "entity_id": normalize_entity_id(canonical),
        "name": canonical,
        "kind": "entity",
    }


def _entity_lookup_ids(entity_name: str) -> List[int]:
    forms = get_aliases_for_entity(entity_name) or [entity_name]
    if entity_name not in forms:
        forms = [entity_name, *forms]
    seen: Set[int] = set()
    ids: List[int] = []
    for form in forms:
        node = entity_node_id(form)
        if node in seen:
            continue
        seen.add(node)
        ids.append(node)
    return ids


class HydraDBGraphStorage:
    """Association and entity graph stored in HydraDB over Bolt.

    ``store`` is stamped on every edge this instance writes (default
    ``default``). A ``metadata["store"]`` string on an association overrides
    it for that edge. Named-store reads see only edges carrying that store.
    ``None`` and ``"all"`` are unscoped.
    """

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        token: str = "",
        database: str = "default",
        store: str = "default",
        driver_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.uri = uri
        self._token = token or ""
        self.database = database or "default"
        self.store = store or "default"
        self._driver_factory = driver_factory or default_driver_factory
        self._driver: Any = None
        logger.info(
            "Initialized HydraDBGraphStorage (uri=%s, database=%s)",
            _public_uri(self.uri),
            _sanitize_log_value(self.database),
        )

    def _auth(self) -> Optional[Tuple[str, str]]:
        if not self._token:
            return None
        return ("hydradb", self._token)

    def _safe_error(self, exc: BaseException) -> str:
        text = _sanitize_log_value(exc)
        if self._token:
            text = text.replace(self._token, "***")
        password = urlsplit(self.uri).password
        if password:
            text = text.replace(password, "***")
        return text

    async def initialize(self, create_if_missing: bool = True) -> None:
        """Open the Bolt driver.

        ``create_if_missing`` is accepted so callers can pass the same flag
        they pass to Milvus. HydraDB has no collection to create; node labels
        are set on the first write.
        """
        del create_if_missing
        try:
            driver = self._driver_factory(self.uri, self._auth())
            await _verify_driver(driver)
        except Exception as exc:
            raise HydraDBConnectionError(self._safe_error(exc)) from None
        self._driver = driver
        logger.info(
            "HydraDB Bolt driver ready (uri=%s, database=%s)",
            _public_uri(self.uri),
            _sanitize_log_value(self.database),
        )

    def _ensure_ready(self) -> bool:
        if self._driver is None:
            logger.error("HydraDBGraphStorage used before initialize()")
            return False
        return True

    async def _run(
        self, cypher: str, params: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        if self._driver is None:
            raise RuntimeError("HydraDB graph storage is not initialized")
        async with self._driver.session(database=self.database) as session:
            result = await session.run(cypher, params or {})
            data = result.data()
            if hasattr(data, "__await__"):
                data = await data
        return list(data or [])

    async def _unwind(self, cypher: str, node_ids: List[int]) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        payload = [{"id": value} for value in node_ids]
        for batch in _chunks(payload):
            rows.extend(await self._run(cypher, {"rows": batch}))
        return rows

    async def close(self) -> None:
        """Close the Bolt driver."""
        driver = self._driver
        self._driver = None
        if driver is None:
            return
        closer = getattr(driver, "close", None)
        if closer is not None:
            try:
                result = closer()
                if hasattr(result, "__await__"):
                    await result
            except Exception:
                logger.debug("Ignoring error during HydraDBGraphStorage close")
        logger.info("Closed HydraDBGraphStorage connection")

    def _write_store(self, metadata: Optional[Dict[str, Any]]) -> str:
        if isinstance(metadata, dict):
            raw = metadata.get("store")
            if isinstance(raw, str) and raw.strip() and raw.strip().lower() != "all":
                return raw.strip()
        return self.store

    async def _upsert_memories(self, hashes: List[str]) -> None:
        unique = {memory_node_id(value): _memory_row(value) for value in hashes}
        for batch in _chunks(list(unique.values())):
            await self._run(CYPHER_UPSERT_MEMORY, {"rows": batch})

    async def _merge_associated(
        self,
        source_hash: str,
        target_hash: str,
        similarity: float,
        connection_types: List[str],
        metadata: Dict[str, Any],
        relationship_type: str,
        created_at: float,
        store: str,
    ) -> None:
        params = {
            "src_id": memory_node_id(source_hash),
            "dst_id": memory_node_id(target_hash),
            "edge_id": _edge_id(source_hash, target_hash),
            "similarity": float(similarity),
            "connection_types": json.dumps(connection_types),
            "metadata": json.dumps(metadata or {}),
            "relationship_type": relationship_type,
            "created_at": float(created_at),
            "store": store,
        }
        await self._run(CYPHER_MERGE_ASSOCIATED, params)

    async def _write_association(
        self,
        source_hash: str,
        target_hash: str,
        similarity: float,
        connection_types: List[str],
        metadata: Optional[Dict[str, Any]],
        created_at: Optional[float],
        relationship_type: str,
    ) -> None:
        meta = metadata or {}
        stamp = created_at
        if stamp is None:
            stamp = datetime.now(timezone.utc).timestamp()
        store = self._write_store(meta)
        await self._upsert_memories([source_hash, target_hash])
        await self._merge_associated(
            source_hash, target_hash, similarity, connection_types,
            meta, relationship_type, float(stamp), store,
        )
        if is_symmetric_relationship(relationship_type):
            await self._merge_associated(
                target_hash, source_hash, similarity, connection_types,
                meta, relationship_type, float(stamp), store,
            )

    async def store_association(
        self,
        source_hash: str,
        target_hash: str,
        similarity: float,
        connection_types: List[str],
        metadata: Optional[Dict[str, Any]] = None,
        created_at: Optional[float] = None,
        relationship_type: str = "related",
    ) -> bool:
        """Store one association. Symmetric types also store the reverse edge."""
        if not self._ensure_ready():
            return False
        if _association_refused(
            source_hash, target_hash, similarity, relationship_type
        ):
            return False
        try:
            await self._write_association(
                source_hash, target_hash, similarity, connection_types,
                metadata, created_at, relationship_type,
            )
            return True
        except Exception as exc:
            logger.error(
                "Failed to store association: %s", self._safe_error(exc)
            )
            return False

    async def _directed_rows(
        self, direction: str, memory_ids: List[int], entity_ids: List[int]
    ) -> List[Dict[str, Any]]:
        raw: List[Dict[str, Any]] = []
        if direction != "incoming":
            raw.extend(await self._unwind(CYPHER_OUTGOING, memory_ids))
            raw.extend(await self._unwind(CYPHER_ENTITY_FROM_MEMORY, memory_ids))
        if direction != "outgoing":
            raw.extend(await self._unwind(CYPHER_INCOMING, memory_ids))
            raw.extend(await self._unwind(CYPHER_ENTITY_TO, entity_ids))
        return raw

    async def _edges_for(
        self,
        hashes: Set[str],
        direction: str,
        store: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not hashes:
            return []
        memory_ids = [memory_node_id(value) for value in hashes]
        entity_ids = [entity_node_id(value) for value in hashes]
        raw = await self._directed_rows(direction, memory_ids, entity_ids)
        rows = [_normalize_row(row) for row in raw]
        kept = [row for row in rows if _store_matches(row, store)]
        return _dedupe_rows(kept)

    async def _bfs(
        self,
        start_hash: str,
        max_hops: int,
        direction: str = "both",
        relationship_types: Optional[List[str]] = None,
        stop_at: Optional[str] = None,
        as_of: Optional[float] = None,
        store: Optional[str] = None,
    ) -> Tuple[List[Tuple[str, int]], Optional[Dict[str, str]]]:
        visited: Set[str] = {start_hash}
        frontier: Set[str] = {start_hash}
        result: List[Tuple[str, int]] = []
        parents: Optional[Dict[str, str]] = {} if stop_at else None
        rel_filter = relationship_types or None
        for depth in range(1, max_hops + 1):
            rows = await self._edges_for(frontier, direction, store)
            nxt, parents = _absorb_hop(
                rows, frontier, visited, direction, rel_filter, as_of, parents
            )
            for node in nxt:
                result.append((node, depth))
            if stop_at and stop_at in nxt:
                break
            frontier = nxt
            if not frontier:
                break
        return result, parents

    async def find_connected(
        self,
        memory_hash: str,
        max_hops: int = 2,
        relationship_type: Optional[str] = None,
        direction: str = "both",
        as_of: Optional[float] = None,
    ) -> List[Tuple[str, int]]:
        """Memories and entity names reachable within ``max_hops``."""
        if not self._ensure_ready():
            return []
        if not memory_hash:
            logger.error("Invalid memory hash (empty string)")
            return []
        if direction not in ("outgoing", "incoming", "both"):
            logger.error(
                "Invalid direction '%s', must be 'outgoing', 'incoming', or 'both'",
                _sanitize_log_value(direction),
            )
            return []
        try:
            rel_filter = (
                [relationship_type] if relationship_type is not None else None
            )
            result, _parents = await self._bfs(
                memory_hash,
                max_hops,
                direction=direction,
                relationship_types=rel_filter,
                as_of=as_of,
            )
            result.sort(key=lambda item: (item[1], item[0]))
            return result
        except Exception as exc:
            logger.error(
                "Failed to find connected memories: %s", self._safe_error(exc)
            )
            return []

    async def shortest_path(
        self,
        hash1: str,
        hash2: str,
        max_depth: int = 5,
        relationship_types: Optional[List[str]] = None,
    ) -> Optional[List[str]]:
        """Shortest directed path, walking outgoing edges only."""
        if not hash1 or not hash2:
            logger.error("Invalid hash provided (empty string)")
            return None
        if hash1 == hash2:
            return [hash1]
        if not self._ensure_ready():
            return None
        try:
            _reached, parents = await self._bfs(
                hash1,
                max_depth,
                direction="outgoing",
                relationship_types=(
                    list(relationship_types) if relationship_types else None
                ),
                stop_at=hash2,
            )
            return _rebuild_path(hash1, hash2, parents)
        except Exception as exc:
            logger.error("Failed to find shortest path: %s", self._safe_error(exc))
            return None

    async def get_subgraph(
        self,
        memory_hash: str,
        radius: int = 2,
        relationship_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Nodes and deduplicated edges within ``radius`` of ``memory_hash``."""
        if not self._ensure_ready():
            return {"nodes": [], "edges": []}
        if not memory_hash:
            logger.error("Invalid memory hash (empty string)")
            return {"nodes": [], "edges": []}
        try:
            connected = await self.find_connected(
                memory_hash, max_hops=radius, relationship_type=relationship_type
            )
            nodes = {memory_hash}
            nodes.update(item for item, _depth in connected)
            rows = await self._edges_for(nodes, "outgoing")
            rel_filter = (
                [relationship_type] if relationship_type is not None else None
            )
            edges = _subgraph_edges(rows, nodes, rel_filter)
            return {"nodes": list(nodes), "edges": edges}
        except Exception as exc:
            logger.error("Failed to extract subgraph: %s", self._safe_error(exc))
            return {"nodes": [], "edges": []}

    async def _pair_rows(
        self, source_hash: str, target_hash: str
    ) -> List[Dict[str, Any]]:
        raw = await self._run(
            CYPHER_PAIR,
            {
                "src_id": memory_node_id(source_hash),
                "dst_id": memory_node_id(target_hash),
            },
        )
        return [_normalize_row(row) for row in raw]

    async def get_association(
        self,
        source_hash: str,
        target_hash: str,
    ) -> Optional[Dict[str, Any]]:
        """One association between the two hashes, either direction."""
        if not self._ensure_ready():
            return None
        if not source_hash or not target_hash:
            logger.error("Invalid hash provided (empty string)")
            return None
        try:
            forward = await self._pair_rows(source_hash, target_hash)
            if forward:
                return _public_association(forward[0])
            backward = await self._pair_rows(target_hash, source_hash)
            if backward:
                return _public_association(backward[0])
            return None
        except Exception as exc:
            logger.error(
                "Failed to retrieve association: %s", self._safe_error(exc)
            )
            return None

    async def has_edge(
        self,
        source_hash: str,
        target_hash: str,
        relationship_type: str,
    ) -> bool:
        """Whether the exact directed, typed edge exists."""
        if not self._ensure_ready() or not source_hash or not target_hash:
            return False
        try:
            rows = await self._run(
                CYPHER_PAIR_TYPED,
                {
                    "src_id": memory_node_id(source_hash),
                    "dst_id": memory_node_id(target_hash),
                    "relationship_type": relationship_type,
                },
            )
            return bool(rows)
        except Exception as exc:
            logger.error("Failed to check association: %s", self._safe_error(exc))
            return False

    async def delete_association(self, source_hash: str, target_hash: str) -> bool:
        """Delete both directions. False when neither edge exists."""
        if not self._ensure_ready():
            return False
        if not source_hash or not target_hash:
            logger.error("Invalid hash provided (empty string)")
            return False
        try:
            return await self._delete_pair(source_hash, target_hash)
        except Exception as exc:
            logger.error(
                "Failed to delete association: %s", self._safe_error(exc)
            )
            return False

    async def _delete_pair(self, source_hash: str, target_hash: str) -> bool:
        forward = await self._pair_rows(source_hash, target_hash)
        backward = await self._pair_rows(target_hash, source_hash)
        if not forward and not backward:
            return False
        if forward:
            await self._run(
                CYPHER_DELETE_PAIR,
                {
                    "src_id": memory_node_id(source_hash),
                    "dst_id": memory_node_id(target_hash),
                },
            )
        if backward:
            await self._run(
                CYPHER_DELETE_PAIR,
                {
                    "src_id": memory_node_id(target_hash),
                    "dst_id": memory_node_id(source_hash),
                },
            )
        return True

    async def delete_edges_for_memories(self, memory_hashes: List[str]) -> None:
        """Delete every edge that touches ``memory_hashes``. Errors propagate."""
        if not self._ensure_ready():
            return
        hashes = [value for value in memory_hashes if value]
        if not hashes:
            return
        memory_ids = [memory_node_id(value) for value in hashes]
        await self._unwind(CYPHER_DELETE_OUT, memory_ids)
        await self._unwind(CYPHER_DELETE_IN, memory_ids)
        await self._unwind(CYPHER_DELETE_ENTITY_OUT, memory_ids)
        await self._unwind(
            CYPHER_DELETE_ENTITY_IN, [entity_node_id(value) for value in hashes]
        )

    async def get_edge_snapshot(self) -> List[Dict[str, str]]:
        """Every edge identity and type. Errors propagate."""
        if not self._ensure_ready():
            raise RuntimeError("HydraDB graph storage is not initialized")
        associated = await self._run(CYPHER_SNAPSHOT_ASSOC, {})
        entities = await self._run(CYPHER_SNAPSHOT_ENTITY, {})
        snapshot: List[Dict[str, str]] = []
        for row in list(associated) + list(entities):
            snapshot.append(
                {
                    "source_hash": row.get("source_hash") or "",
                    "target_hash": row.get("target_hash") or "",
                    "relationship_type": row.get("relationship_type") or "",
                }
            )
        return snapshot

    async def delete_edges_by_relationship_types(
        self, relationship_types: List[str]
    ) -> int:
        """Delete only the requested edge types. Errors propagate."""
        if not relationship_types:
            return 0
        if not self._ensure_ready():
            raise RuntimeError("HydraDB graph storage is not initialized")
        deleted = 0
        for relationship_type in relationship_types:
            deleted += await self._delete_one_type(relationship_type)
        return deleted

    async def _delete_one_type(self, relationship_type: str) -> int:
        if relationship_type == _ENTITY_REL_TYPE:
            counted = await self._run(CYPHER_COUNT_HAS_ENTITY, {})
            count = _count_value(counted)
            if count:
                await self._run(CYPHER_DELETE_HAS_ENTITY, {})
            return count
        counted = await self._run(
            CYPHER_COUNT_TYPE, {"relationship_type": relationship_type}
        )
        count = _count_value(counted)
        if count:
            await self._run(
                CYPHER_DELETE_TYPE, {"relationship_type": relationship_type}
            )
        return count

    async def _outgoing(self, memory_hash: str) -> List[Dict[str, Any]]:
        return await self._edges_for({memory_hash}, "outgoing")

    async def get_association_count(self, memory_hash: str) -> int:
        """Count direct outgoing edges, including entity links."""
        if not self._ensure_ready() or not memory_hash:
            return 0
        try:
            return len(await self._outgoing(memory_hash))
        except Exception as exc:
            logger.error(
                "Failed to count associations: %s", self._safe_error(exc)
            )
            return 0

    async def get_relationship_types(self, memory_hash: str) -> Dict[str, int]:
        """Count of each outgoing relationship type."""
        if not self._ensure_ready():
            return {}
        if not memory_hash:
            logger.error("Invalid memory hash (empty string)")
            return {}
        try:
            counts: Dict[str, int] = {}
            for row in await self._outgoing(memory_hash):
                kind = row.get("relationship_type") or "related"
                counts[kind] = counts.get(kind, 0) + 1
            return counts
        except Exception as exc:
            logger.error(
                "Failed to get relationship types: %s", self._safe_error(exc)
            )
            return {}

    async def get_incident_edges(
        self,
        memory_hashes: List[str],
        as_of: Optional[float] = None,
        exclude_types: Tuple[str, ...] = (),
    ) -> List[Dict[str, Any]]:
        """Memory-to-memory edges touching ``memory_hashes``.

        ``has_entity`` rows are left out. Unlike SQLite, this graph has no
        ``memories`` table, so ``embedding_pending`` rows are not filtered.
        Errors propagate: an empty list would read as "no relationships".
        """
        if not self._ensure_ready():
            raise RuntimeError("HydraDB graph storage is not initialized")
        excluded = {_ENTITY_REL_TYPE, *exclude_types}
        rows = await self._edges_for(set(memory_hashes), "both")
        edges: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for row in rows:
            kind = row.get("relationship_type") or "related"
            if kind in excluded:
                continue
            if as_of is not None and not _edge_valid_at_as_of(row, as_of):
                continue
            key = (row["source_hash"], row["target_hash"], kind)
            edges[key] = {
                "source": row["source_hash"],
                "target": row["target_hash"],
                "relationship_type": kind,
                "similarity": row.get("similarity"),
            }
        return list(edges.values())

    async def store_entity_link(
        self, memory_hash: str, entity_name: str, entity_type: str
    ) -> bool:
        """Store a memory to entity edge. Re-linking the same pair is a no-op write."""
        if not self._ensure_ready():
            return False
        if not memory_hash or not entity_name:
            return False
        canonical = resolve_entity_alias(entity_name)
        try:
            await self._upsert_memories([memory_hash])
            await self._run(CYPHER_UPSERT_ENTITY, {"rows": [_entity_row(canonical)]})
            created_at = datetime.now(timezone.utc).timestamp()
            await self._run(
                CYPHER_MERGE_ENTITY_EDGE,
                {
                    "src_id": memory_node_id(memory_hash),
                    "dst_id": entity_node_id(canonical),
                    "edge_id": _edge_id(memory_hash, canonical),
                    "similarity": 1.0,
                    "connection_types": json.dumps(["entity"]),
                    "metadata": json.dumps({"entity_type": entity_type}),
                    "relationship_type": _ENTITY_REL_TYPE,
                    "created_at": float(created_at),
                    "store": self.store,
                },
            )
            return True
        except Exception as exc:
            logger.error("Failed to store entity link: %s", self._safe_error(exc))
            return False

    async def _entity_rows(self, store: Optional[str]) -> List[Dict[str, Any]]:
        raw = await self._run(CYPHER_ALL_ENTITY, {})
        rows = [_normalize_row(row) for row in raw]
        return [row for row in rows if _store_matches(row, store)]

    async def list_entities(
        self, limit: int = 50, store: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Known entities with link count and last activity."""
        if not self._ensure_ready():
            return []
        try:
            rows = await self._entity_rows(store)
            return _group_entities(rows, limit)
        except Exception as exc:
            logger.error("Failed to list entities: %s", self._safe_error(exc))
            return []

    async def find_memories_by_entity(
        self, entity_name: str, limit: int = 20, store: Optional[str] = None
    ) -> List[str]:
        """Memory hashes linked to an entity, newest first."""
        if not self._ensure_ready() or not entity_name:
            return []
        try:
            raw = await self._unwind(
                CYPHER_ENTITY_TO, _entity_lookup_ids(entity_name)
            )
            rows = [_normalize_row(row) for row in raw]
            return _newest_sources(rows, store, limit)
        except Exception as exc:
            logger.error(
                "Failed to find memories by entity: %s", self._safe_error(exc)
            )
            return []

    async def get_entities_for_memory(
        self, memory_hash: str, store: Optional[str] = None
    ) -> List[str]:
        """Entity names linked to a memory hash."""
        if not self._ensure_ready() or not memory_hash:
            return []
        try:
            rows = await self._edges_for({memory_hash}, "outgoing", store)
            return _entity_names(rows)
        except Exception:
            return []

    async def get_entity_profile(
        self, entity_name: str, store: Optional[str] = None
    ) -> Dict[str, Any]:
        """Memory count, entity types, and last activity for one entity."""
        if not self._ensure_ready() or not entity_name:
            return {}
        try:
            raw = await self._unwind(
                CYPHER_ENTITY_TO, _entity_lookup_ids(entity_name)
            )
            rows = [
                row for row in (_normalize_row(item) for item in raw)
                if _store_matches(row, store)
            ]
            return _profile(entity_name, rows)
        except Exception as exc:
            logger.error(
                "Failed to get entity profile: %s", self._safe_error(exc)
            )
            return {}

    async def _edges_of_type(self, relationship_type: str) -> List[Dict[str, Any]]:
        if relationship_type == _ENTITY_REL_TYPE:
            raw = await self._run(CYPHER_ALL_ENTITY, {})
        else:
            raw = await self._run(
                CYPHER_ASSOC_OF_TYPE, {"relationship_type": relationship_type}
            )
        return [_normalize_row(row) for row in raw]

    async def transitive_closure(
        self,
        relationship_type: str,
        max_hops: int = 2,
    ) -> List[Tuple[str, str, int]]:
        """Pairs at distance 2 or more that have no direct edge of this type."""
        if not self._ensure_ready():
            return []
        max_hops = min(max(max_hops, 2), 4)
        try:
            edges = await self._edges_of_type(relationship_type)
            adjacency = _adjacency(edges)
            direct = {
                (edge["source_hash"], edge["target_hash"]) for edge in edges
            }
            results: List[Tuple[str, str, int]] = []
            for start in adjacency:
                for target, depth in _reachable(start, adjacency, max_hops):
                    if (start, target) not in direct:
                        results.append((start, target, depth))
            results.sort(key=lambda item: item[2])
            return results
        except Exception as exc:
            logger.error(
                "Failed transitive closure query: %s", self._safe_error(exc)
            )
            return []

    async def common_neighbors(
        self,
        memory_hash: str,
        min_shared: int = 1,
        store: Optional[str] = None,
    ) -> List[Tuple[str, int, int]]:
        """Memories that share neighbours with ``memory_hash``.

        Returns ``(candidate_hash, shared_count, source_degree)``, top 10,
        excluding the source and its direct neighbours.
        """
        if not self._ensure_ready() or not memory_hash:
            return []
        try:
            own = await self._edges_for({memory_hash}, "both", store)
            counts = _neighbor_counts(own, memory_hash)
            if not counts:
                return []
            second = await self._edges_for(set(counts), "both", store)
            return _rank_candidates(second, counts, memory_hash, min_shared)
        except Exception as exc:
            logger.error(
                "Failed common neighbors query: %s", self._safe_error(exc)
            )
            return []


def _absorb_hop(
    rows: List[Dict[str, Any]],
    frontier: Set[str],
    visited: Set[str],
    direction: str,
    relationship_types: Optional[List[str]],
    as_of: Optional[float],
    parents: Optional[Dict[str, str]],
) -> Tuple[Set[str], Optional[Dict[str, str]]]:
    nxt: Set[str] = set()
    for row in rows:
        if not _row_visible(row, relationship_types, as_of, None):
            continue
        linked = _linked_unvisited(row, frontier, visited, direction)
        if linked is None:
            continue
        neighbor, parent = linked
        visited.add(neighbor)
        nxt.add(neighbor)
        if parents is not None:
            parents[neighbor] = parent
    return nxt, parents


def _rebuild_path(
    hash1: str, hash2: str, parents: Optional[Dict[str, str]]
) -> Optional[List[str]]:
    if parents is None or hash2 not in parents and hash2 != hash1:
        return None
    hops = [hash2]
    current = hash2
    seen = {hash2}
    while current != hash1:
        parent = parents.get(current)
        if parent is None or parent in seen:
            return None
        hops.append(parent)
        seen.add(parent)
        current = parent
    hops.reverse()
    return hops


def _public_association(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "source_hash": row["source_hash"],
        "target_hash": row["target_hash"],
        "similarity": row["similarity"],
        "connection_types": row["connection_types"],
        "relationship_type": row["relationship_type"],
        "metadata": row["metadata"],
        "created_at": row["created_at"],
    }


def _subgraph_edges(
    rows: List[Dict[str, Any]],
    nodes: Set[str],
    relationship_types: Optional[List[str]],
) -> List[Dict[str, Any]]:
    edges: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()
    for row in rows:
        if not _row_visible(row, relationship_types, None, None):
            continue
        source = row["source_hash"]
        target = row["target_hash"]
        if target not in nodes or source not in nodes:
            continue
        key = tuple(sorted([source, target]))
        if key in seen:
            continue
        seen.add(key)
        edges.append(
            {
                "source": source,
                "target": target,
                "similarity": row["similarity"],
                "connection_types": row["connection_types"],
                "metadata": row["metadata"],
                "relationship_type": row["relationship_type"],
            }
        )
    return edges


def _alias_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "entity_name": row["target_hash"],
            "source_hash": row["source_hash"],
            "last_activity": row["created_at"],
        }
        for row in rows
        if row.get("target_hash")
    ]


def _plain_entity_groups(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        name = row.get("target_hash") or ""
        if not name:
            continue
        entry = grouped.get(name)
        if entry is None:
            grouped[name] = {
                "entity_name": name,
                "count": 1,
                "last_activity": row["created_at"],
            }
            continue
        entry["count"] += 1
        if row["created_at"] > entry["last_activity"]:
            entry["last_activity"] = row["created_at"]
    return list(grouped.values())


def _group_entities(rows: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    if get_entity_aliases():
        return _merge_entity_alias_rows(_alias_rows(rows), limit)
    ordered = sorted(
        _plain_entity_groups(rows), key=lambda item: item["count"], reverse=True
    )
    return ordered[:limit]


def _newest_sources(
    rows: List[Dict[str, Any]], store: Optional[str], limit: int
) -> List[str]:
    kept = [row for row in rows if _store_matches(row, store) and row["source_hash"]]
    kept.sort(key=lambda row: row["created_at"], reverse=True)
    ordered: List[str] = []
    for row in kept:
        source = row["source_hash"]
        if source not in ordered:
            ordered.append(source)
    return ordered[:limit]


def _entity_names(rows: List[Dict[str, Any]]) -> List[str]:
    names: List[str] = []
    for row in rows:
        if row.get("relationship_type") != _ENTITY_REL_TYPE:
            continue
        name = resolve_entity_alias(row.get("target_hash") or "")
        if name and name not in names:
            names.append(name)
    return names


def _neighbor_counts(edges: List[Dict[str, Any]], memory_hash: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for neighbor in _neighbors_of(edges, memory_hash):
        counts[neighbor] = counts.get(neighbor, 0) + 1
    return counts


def _rank_candidates(
    edges: List[Dict[str, Any]],
    counts: Dict[str, int],
    memory_hash: str,
    min_shared: int,
) -> List[Tuple[str, int, int]]:
    degree = sum(counts.values())
    shared = _count_second_hop(edges, counts, memory_hash)
    candidates = [
        (name, count, degree)
        for name, count in shared.items()
        if name not in counts and count >= min_shared
    ]
    candidates.sort(key=lambda item: item[1], reverse=True)
    return candidates[:10]


def _profile(entity_name: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    types: Set[str] = set()
    sources: Set[str] = set()
    last_activity = 0.0
    for row in rows:
        source = row.get("source_hash") or ""
        if source:
            sources.add(source)
        last_activity = max(last_activity, row.get("created_at") or 0.0)
        entity_type = row.get("metadata", {}).get("entity_type")
        if entity_type:
            types.add(entity_type)
    return {
        "entity_name": resolve_entity_alias(entity_name),
        "memory_count": len(sources),
        "entity_types": list(types),
        "last_activity": last_activity,
    }


async def _verify_driver(driver: Any) -> None:
    verify = getattr(driver, "verify_connectivity", None)
    if verify is None:
        return
    result = verify()
    if hasattr(result, "__await__"):
        await result


async def open_hydradb_graph() -> HydraDBGraphStorage:
    """Connect using ``MCP_HYDRADB_URI``, ``MCP_HYDRADB_TOKEN``, and database."""
    from ..config import HYDRADB_DATABASE, HYDRADB_TOKEN, HYDRADB_URI

    graph = HydraDBGraphStorage(
        uri=HYDRADB_URI,
        token=HYDRADB_TOKEN,
        database=HYDRADB_DATABASE,
    )
    await graph.initialize()
    return graph
