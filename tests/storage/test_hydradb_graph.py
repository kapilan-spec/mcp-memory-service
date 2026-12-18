"""Unit tests for the optional HydraDB graph backend.

The Bolt driver is replaced with an in-memory session fake. A live round trip
is skipped unless MCP_HYDRADB_LIVE_TEST=1.
"""

import importlib
import logging

import pytest

from mcp_memory_service.storage import hydradb_graph as hg
from mcp_memory_service.storage.hydradb_graph import (
    ALL_CYPHER,
    HydraDBConnectionError,
    HydraDBGraphStorage,
    hydradb_node_id,
)

_FORBIDDEN = (
    "RETURN *",
    "IS NULL",
    "ENDS WITH",
    "CONTAINS",
    "APOC",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
    "EXECUTE_WRITE",
    "BEGIN_TRANSACTION",
)


def _assert_cypher_subset(cypher: str) -> None:
    """Reject constructs HydraDB's OpenCypher subset does not run."""
    folded = f" {cypher.upper()} "
    for token in _FORBIDDEN:
        assert token not in folded
    assert " IN " not in folded
    assert "|:" not in cypher
    if "-[" in cypher:
        assert "]->" in cypher
        without_directed = cypher.replace("]->", "")
        assert "]-" not in without_directed


class _Memory:
    """Edges and nodes the fake Bolt session stores."""

    def __init__(self) -> None:
        self.nodes = {}
        self.edges = {}
        self.queries = []
        self.databases = []
        self.fail = None

    def apply(self, cypher: str, params: dict):
        self.queries.append(cypher)
        if cypher not in ALL_CYPHER:
            raise AssertionError(f"cypher not in allowlist: {cypher}")
        _assert_cypher_subset(cypher)
        if self.fail is not None:
            error = self.fail
            self.fail = None
            raise error
        return _HANDLERS[cypher](self, params)


def _remember_node(memory, row, label, **fields):
    memory.nodes[row["id"]] = {"label": label, **fields}


def _upsert_memory(memory, params):
    for row in params["rows"]:
        _remember_node(memory, row, "Memory", hash=row["hash"], kind=row["kind"])
    return []


def _upsert_entity(memory, params):
    for row in params["rows"]:
        _remember_node(
            memory, row, "Entity",
            name=row["name"], entity_id=row["entity_id"], kind=row["kind"],
        )
    return []


def _merge(memory, params, label, target_field):
    source = memory.nodes[params["src_id"]]
    target = memory.nodes[params["dst_id"]]
    memory.edges[(params["src_id"], params["dst_id"], label)] = {
        "source_hash": source["hash"],
        "target_hash": target[target_field],
        "similarity": params["similarity"],
        "connection_types": params["connection_types"],
        "metadata": params["metadata"],
        "relationship_type": params["relationship_type"],
        "created_at": params["created_at"],
        "store": params["store"],
    }
    return []


def _merge_associated(memory, params):
    return _merge(memory, params, "ASSOCIATED", "hash")


def _merge_entity(memory, params):
    return _merge(memory, params, "HAS_ENTITY", "name")


def _live(memory, key, edge):
    """Re-read endpoint properties, the way a node RETURN does."""
    row = dict(edge)
    source = memory.nodes.get(key[0], {})
    target = memory.nodes.get(key[1], {})
    if "hash" in source:
        row["source_hash"] = source["hash"]
    if key[2] == "ASSOCIATED" and "hash" in target:
        row["target_hash"] = target["hash"]
    elif key[2] == "HAS_ENTITY" and "name" in target:
        row["target_hash"] = target["name"]
    return row


def _rows(memory, label, end, ids):
    found = []
    for key, edge in memory.edges.items():
        node_id = key[0] if end == "src" else key[1]
        if key[2] == label and node_id in ids:
            found.append(_live(memory, key, edge))
    return found


def _id_set(params):
    return {row["id"] for row in params["rows"]}


def _outgoing(memory, params):
    return _rows(memory, "ASSOCIATED", "src", _id_set(params))


def _incoming(memory, params):
    return _rows(memory, "ASSOCIATED", "dst", _id_set(params))


def _entity_from(memory, params):
    return _rows(memory, "HAS_ENTITY", "src", _id_set(params))


def _entity_to(memory, params):
    return _rows(memory, "HAS_ENTITY", "dst", _id_set(params))


def _pair(memory, params):
    key = (params["src_id"], params["dst_id"], "ASSOCIATED")
    edge = memory.edges.get(key)
    return [_live(memory, key, edge)] if edge else []


def _pair_typed(memory, params):
    edge = memory.edges.get((params["src_id"], params["dst_id"], "ASSOCIATED"))
    if edge and edge["relationship_type"] == params["relationship_type"]:
        return [{"relationship_type": edge["relationship_type"]}]
    return []


def _delete_key(memory, src, dst, label):
    memory.edges.pop((src, dst, label), None)


def _delete_pair(memory, params):
    _delete_key(memory, params["src_id"], params["dst_id"], "ASSOCIATED")
    return []


def _delete_matching(memory, label, end, ids):
    doomed = [
        key for key in memory.edges
        if key[2] == label and key[0 if end == "src" else 1] in ids
    ]
    for key in doomed:
        del memory.edges[key]
    return []


def _delete_out(memory, params):
    return _delete_matching(memory, "ASSOCIATED", "src", _id_set(params))


def _delete_in(memory, params):
    return _delete_matching(memory, "ASSOCIATED", "dst", _id_set(params))


def _delete_entity_out(memory, params):
    return _delete_matching(memory, "HAS_ENTITY", "src", _id_set(params))


def _delete_entity_in(memory, params):
    return _delete_matching(memory, "HAS_ENTITY", "dst", _id_set(params))


def _assoc_edges(memory, relationship_type=None):
    edges = []
    for key, edge in memory.edges.items():
        if key[2] != "ASSOCIATED":
            continue
        if (
            relationship_type is not None
            and edge["relationship_type"] != relationship_type
        ):
            continue
        edges.append(edge)
    return edges


def _count_type(memory, params):
    return [{"deleted": len(_assoc_edges(memory, params["relationship_type"]))}]


def _delete_type(memory, params):
    doomed = [
        key for key, edge in memory.edges.items()
        if key[2] == "ASSOCIATED"
        and edge["relationship_type"] == params["relationship_type"]
    ]
    for key in doomed:
        del memory.edges[key]
    return []


def _count_entity(memory, params):
    del params
    return [{"deleted": sum(1 for key in memory.edges if key[2] == "HAS_ENTITY")}]


def _delete_entity(memory, params):
    del params
    doomed = [key for key in memory.edges if key[2] == "HAS_ENTITY"]
    for key in doomed:
        del memory.edges[key]
    return []


def _snapshot_assoc(memory, params):
    del params
    rows = []
    for key, edge in memory.edges.items():
        if key[2] != "ASSOCIATED":
            continue
        live = _live(memory, key, edge)
        rows.append(
            {
                "source_hash": live["source_hash"],
                "target_hash": live["target_hash"],
                "relationship_type": live["relationship_type"],
            }
        )
    return rows


def _snapshot_entity(memory, params):
    del params
    rows = []
    for key, edge in memory.edges.items():
        if key[2] != "HAS_ENTITY":
            continue
        live = _live(memory, key, edge)
        rows.append(
            {
                "source_hash": live["source_hash"],
                "target_hash": live["target_hash"],
                "relationship_type": live["relationship_type"],
            }
        )
    return rows


def _assoc_of_type(memory, params):
    rows = []
    for key, edge in memory.edges.items():
        if key[2] != "ASSOCIATED":
            continue
        if edge["relationship_type"] != params["relationship_type"]:
            continue
        live = _live(memory, key, edge)
        rows.append(
            {
                "source_hash": live["source_hash"],
                "target_hash": live["target_hash"],
            }
        )
    return rows


def _all_entity(memory, params):
    del params
    return [
        _live(memory, key, edge)
        for key, edge in memory.edges.items()
        if key[2] == "HAS_ENTITY"
    ]


_HANDLERS = {
    hg.CYPHER_UPSERT_MEMORY: _upsert_memory,
    hg.CYPHER_UPSERT_ENTITY: _upsert_entity,
    hg.CYPHER_MERGE_ASSOCIATED: _merge_associated,
    hg.CYPHER_MERGE_ENTITY_EDGE: _merge_entity,
    hg.CYPHER_OUTGOING: _outgoing,
    hg.CYPHER_INCOMING: _incoming,
    hg.CYPHER_ENTITY_FROM_MEMORY: _entity_from,
    hg.CYPHER_ENTITY_TO: _entity_to,
    hg.CYPHER_PAIR: _pair,
    hg.CYPHER_PAIR_TYPED: _pair_typed,
    hg.CYPHER_DELETE_PAIR: _delete_pair,
    hg.CYPHER_DELETE_OUT: _delete_out,
    hg.CYPHER_DELETE_IN: _delete_in,
    hg.CYPHER_DELETE_ENTITY_OUT: _delete_entity_out,
    hg.CYPHER_DELETE_ENTITY_IN: _delete_entity_in,
    hg.CYPHER_COUNT_TYPE: _count_type,
    hg.CYPHER_DELETE_TYPE: _delete_type,
    hg.CYPHER_COUNT_HAS_ENTITY: _count_entity,
    hg.CYPHER_DELETE_HAS_ENTITY: _delete_entity,
    hg.CYPHER_SNAPSHOT_ASSOC: _snapshot_assoc,
    hg.CYPHER_SNAPSHOT_ENTITY: _snapshot_entity,
    hg.CYPHER_ASSOC_OF_TYPE: _assoc_of_type,
    hg.CYPHER_ALL_ENTITY: _all_entity,
}


class _Result:
    def __init__(self, rows):
        self._rows = rows

    async def data(self):
        return self._rows


class _Session:
    def __init__(self, memory, database):
        self.memory = memory
        self.database = database

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def run(self, cypher, params=None):
        return _Result(self.memory.apply(cypher, params or {}))

    def begin_transaction(self, *args, **kwargs):
        raise AssertionError("explicit Bolt transactions are rejected by HydraDB")

    async def execute_write(self, *args, **kwargs):
        raise AssertionError("execute_write opens an explicit transaction")


class _Driver:
    def __init__(self, memory):
        self.memory = memory
        self.closed = False
        self.verified = False

    def session(self, database=None):
        self.memory.databases.append(database)
        return _Session(self.memory, database)

    async def verify_connectivity(self):
        self.verified = True

    async def close(self):
        self.closed = True


def _factory(memory):
    def factory(uri, auth):
        factory.calls.append((uri, auth))
        driver = _Driver(memory)
        factory.driver = driver
        return driver

    factory.calls = []
    factory.driver = None
    return factory


async def _open(factory, **kwargs):
    graph = HydraDBGraphStorage(driver_factory=factory, **kwargs)
    await graph.initialize()
    return graph


def _reload_graph_config():
    module = importlib.import_module("mcp_memory_service.config.graph")
    return importlib.reload(module)


def test_node_id_is_stable_non_negative_63_bit():
    first = hydradb_node_id("memory:abc")
    assert first == hydradb_node_id("memory:abc")
    assert first != hydradb_node_id("memory:abd")
    assert first != hydradb_node_id("entity:abc")
    assert 0 <= first < 2**63
    assert 0 <= hydradb_node_id("entity:" + "雪") < 2**63


def test_every_cypher_statement_stays_in_subset():
    assert ALL_CYPHER
    for statement in ALL_CYPHER:
        _assert_cypher_subset(statement)
        assert "RETURN *" not in statement
        assert "-[]-" not in statement


def test_backend_defaults_and_invalid_fallback(monkeypatch):
    monkeypatch.delenv("MCP_GRAPH_BACKEND", raising=False)
    monkeypatch.delenv("MCP_HYDRADB_URI", raising=False)
    monkeypatch.delenv("MCP_HYDRADB_TOKEN", raising=False)
    monkeypatch.delenv("MCP_HYDRADB_DATABASE", raising=False)
    config = _reload_graph_config()
    assert config.GRAPH_BACKEND == "default"
    assert config.HYDRADB_URI == "bolt://localhost:7687"
    assert config.HYDRADB_TOKEN == ""
    assert config.HYDRADB_DATABASE == "default"

    monkeypatch.setenv("MCP_GRAPH_BACKEND", "HydraDB")
    monkeypatch.setenv("MCP_HYDRADB_URI", "bolt://db:7687")
    monkeypatch.setenv("MCP_HYDRADB_TOKEN", "s3cret")
    monkeypatch.setenv("MCP_HYDRADB_DATABASE", "mem")
    config = _reload_graph_config()
    assert config.GRAPH_BACKEND == "hydradb"
    assert config.HYDRADB_URI == "bolt://db:7687"
    assert config.HYDRADB_TOKEN == "s3cret"
    assert config.HYDRADB_DATABASE == "mem"

    monkeypatch.setenv("MCP_GRAPH_BACKEND", "neptune")
    config = _reload_graph_config()
    assert config.GRAPH_BACKEND == "default"
    for name in (
        "MCP_GRAPH_BACKEND",
        "MCP_HYDRADB_URI",
        "MCP_HYDRADB_TOKEN",
        "MCP_HYDRADB_DATABASE",
    ):
        monkeypatch.delenv(name, raising=False)
    _reload_graph_config()


@pytest.mark.asyncio
async def test_driver_auth_database_and_secret_redaction(caplog):
    caplog.set_level(logging.INFO)
    memory = _Memory()
    factory = _factory(memory)
    uri = "bolt://hydradb:secret-token@127.0.0.1:7687"
    graph = await _open(
        factory, uri=uri, token="secret-token", database="mem"
    )
    assert factory.calls[0] == (uri, ("hydradb", "secret-token"))
    assert factory.driver.verified is True
    assert "secret-token" not in caplog.text
    assert "127.0.0.1:7687" in caplog.text
    assert await graph.store_association(
        "a", "b", 0.4, ["semantic"], created_at=1.0
    )
    assert "mem" in memory.databases

    memory.fail = RuntimeError("bolt rejected secret-token")
    stored = await graph.store_association("a", "b", 0.4, ["semantic"])
    assert stored is False
    assert "secret-token" not in caplog.text
    await graph.close()
    assert factory.driver.closed is True


@pytest.mark.asyncio
async def test_empty_token_sends_no_auth():
    memory = _Memory()
    factory = _factory(memory)
    await _open(factory, token="")
    assert factory.calls[0][1] is None


@pytest.mark.asyncio
async def test_initialize_failure_redacts_token():
    def factory(uri, auth):
        raise ImportError("neo4j missing, token secret-token")

    graph = HydraDBGraphStorage(token="secret-token", driver_factory=factory)
    with pytest.raises(HydraDBConnectionError) as caught:
        await graph.initialize()
    assert "secret-token" not in str(caught.value)
    assert await graph.store_association("a", "b", 0.2, ["semantic"]) is False


@pytest.mark.asyncio
async def test_association_crud_symmetry_and_types():
    memory = _Memory()
    graph = await _open(_factory(memory))
    assert await graph.store_association("", "b", 0.5, ["semantic"]) is False
    assert await graph.store_association("a", "a", 0.5, ["semantic"]) is False
    assert await graph.store_association("a", "b", 1.5, ["semantic"]) is False
    assert await graph.store_association("a", "b", True, ["semantic"]) is False
    assert await graph.store_association(
        "a", "b", 0.5, ["semantic"], relationship_type="not-a-type"
    ) is False
    assert memory.edges == {}

    assert await graph.store_association(
        "a", "b", 0.7, ["semantic", "temporal"],
        metadata={"note": "pair"}, created_at=50.0, relationship_type="causes",
    ) is True
    assert len(memory.edges) == 1
    assert await graph.has_edge("a", "b", "causes") is True
    assert await graph.has_edge("b", "a", "causes") is False
    got = await graph.get_association("b", "a")
    assert got["source_hash"] == "a"
    assert got["target_hash"] == "b"
    assert got["similarity"] == 0.7
    assert got["connection_types"] == ["semantic", "temporal"]
    assert got["metadata"] == {"note": "pair"}
    assert got["relationship_type"] == "causes"
    assert got["created_at"] == 50.0

    assert await graph.store_association(
        "a", "b", 0.9, ["semantic"], relationship_type="fixes", created_at=60.0
    ) is True
    assert await graph.has_edge("a", "b", "fixes") is True
    assert await graph.has_edge("a", "b", "causes") is False
    assert len(memory.edges) == 1

    assert await graph.store_association(
        "a", "c", 0.4, ["semantic"], relationship_type="related", created_at=70.0
    ) is True
    assert await graph.has_edge("a", "c", "related") is True
    assert await graph.has_edge("c", "a", "related") is True
    assert await graph.get_association_count("a") == 2
    assert await graph.get_relationship_types("a") == {"fixes": 1, "related": 1}

    assert await graph.delete_association("a", "c") is True
    assert await graph.get_association("a", "c") is None
    assert await graph.delete_association("a", "c") is False
    assert await graph.delete_association("a", "b") is True
    assert memory.edges == {}


@pytest.mark.asyncio
async def test_traversal_direction_as_of_path_and_closure():
    memory = _Memory()
    graph = await _open(_factory(memory))
    await graph.store_association(
        "a", "b", 0.8, ["causal"],
        metadata={"valid_from": 100, "valid_until": 200},
        relationship_type="causes", created_at=1.0,
    )
    await graph.store_association(
        "a", "c", 0.8, ["causal"], relationship_type="causes", created_at=2.0,
    )
    await graph.store_association(
        "b", "d", 0.8, ["causal"], relationship_type="causes", created_at=3.0,
    )

    outgoing = await graph.find_connected("a", max_hops=1, direction="outgoing")
    assert {item[0] for item in outgoing} == {"b", "c"}
    assert await graph.find_connected("a", max_hops=1, direction="incoming") == []
    incoming = await graph.find_connected("b", max_hops=1, direction="incoming")
    assert incoming == [("a", 1)]
    both = await graph.find_connected("b", max_hops=1, direction="both")
    assert {item[0] for item in both} == {"a", "d"}
    assert await graph.find_connected("a", direction="sideways") == []

    at_now = await graph.find_connected("a", max_hops=1, as_of=150)
    assert {item[0] for item in at_now} == {"b", "c"}
    before = await graph.find_connected("a", max_hops=1, as_of=50)
    assert before == [("c", 1)]
    after = await graph.find_connected("a", max_hops=1, as_of=250)
    assert after == [("c", 1)]

    typed = await graph.find_connected(
        "a", max_hops=2, relationship_type="causes", direction="outgoing"
    )
    assert ("d", 2) in typed

    assert await graph.shortest_path("a", "d") == ["a", "b", "d"]
    assert await graph.shortest_path("d", "a") is None
    assert await graph.shortest_path("a", "a") == ["a"]
    assert await graph.shortest_path(
        "a", "d", relationship_types=["related"]
    ) is None

    subgraph = await graph.get_subgraph("a", radius=2, relationship_type="causes")
    assert set(subgraph["nodes"]) == {"a", "b", "c", "d"}
    pairs = {
        tuple(sorted((edge["source"], edge["target"])))
        for edge in subgraph["edges"]
    }
    assert ("a", "b") in pairs
    assert ("b", "d") in pairs

    closure = await graph.transitive_closure("causes", max_hops=3)
    assert ("a", "d", 2) in closure
    await graph.store_association(
        "a", "d", 0.5, ["causal"], relationship_type="causes", created_at=4.0
    )
    closure = await graph.transitive_closure("causes", max_hops=3)
    assert ("a", "d", 2) not in closure

    cycle = _Memory()
    cycled = await _open(_factory(cycle))
    await cycled.store_association(
        "a", "b", 0.5, ["semantic"], relationship_type="related"
    )
    reached = await cycled.find_connected("a", max_hops=4)
    assert reached == [("b", 1)]


@pytest.mark.asyncio
async def test_common_neighbors_and_incident_edges():
    memory = _Memory()
    graph = await _open(_factory(memory), store="alpha")
    for source, target in (("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")):
        assert await graph.store_association(
            source, target, 0.5, ["semantic"], relationship_type="related"
        )
    found = await graph.common_neighbors("a")
    assert found == [("d", 8, 4)]
    assert await graph.common_neighbors("a", store="other") == []
    assert await graph.common_neighbors("a", store="all") == [("d", 8, 4)]

    await graph.store_entity_link("a", "Redis", "service")
    incident = await graph.get_incident_edges(["a"])
    assert incident
    assert all(edge["relationship_type"] != "has_entity" for edge in incident)
    await graph.store_association(
        "a", "later", 0.5, ["semantic"],
        metadata={"valid_from": 100, "valid_until": 200},
        relationship_type="follows", created_at=9,
    )
    hidden = await graph.get_incident_edges(["a"], as_of=0)
    assert all(edge["target"] != "later" for edge in hidden)
    shown = await graph.get_incident_edges(["a"], as_of=150)
    assert any(edge["target"] == "later" for edge in shown)


@pytest.mark.asyncio
async def test_entity_links_store_scope_and_maintenance():
    memory = _Memory()
    factory = _factory(memory)

    class _Stamp:
        def __init__(self, value):
            self.value = value

        def timestamp(self):
            return self.value

    class _Clock:
        def __init__(self):
            self.values = [10.0, 30.0]

        def now(self, tz=None):
            del tz
            return _Stamp(self.values.pop(0))

    clock = _Clock()
    # store_entity_link reads the class off the module at call time.
    import mcp_memory_service.storage.hydradb_graph as module
    original = module.datetime
    module.datetime = _Clock
    module.datetime.now = clock.now
    try:
        alpha = await _open(factory, store="alpha")
        beta = HydraDBGraphStorage(
            store="beta", driver_factory=factory, database="mem"
        )
        await beta.initialize()
        assert await alpha.store_entity_link("old", "Redis", "service") is True
        assert await alpha.store_entity_link("new", "redis", "cache") is True
    finally:
        module.datetime = original

    assert await alpha.find_memories_by_entity("Redis") == ["new", "old"]
    assert await alpha.find_memories_by_entity("Redis", store="alpha") == [
        "new", "old"
    ]
    assert await alpha.find_memories_by_entity("Redis", store="beta") == []
    assert await alpha.find_memories_by_entity("Redis", store="all") == [
        "new", "old"
    ]
    listed = await alpha.list_entities(store="alpha")
    assert listed[0]["entity_name"] == "redis"
    assert listed[0]["count"] == 2
    assert await alpha.list_entities(store="beta") == []
    profile = await alpha.get_entity_profile("REDIS", store="alpha")
    assert profile["memory_count"] == 2
    assert set(profile["entity_types"]) == {"service", "cache"}
    assert profile["last_activity"] == 30.0
    assert await alpha.get_entity_profile("Redis", store="beta") == {}
    names = await alpha.get_entities_for_memory("new", store="alpha")
    assert names == ["redis"]
    assert await alpha.get_entities_for_memory("new", store="beta") == []

    assert await beta.store_entity_link("other", "Postgres", "service") is True
    unscoped = await alpha.list_entities()
    assert {row["entity_name"] for row in unscoped} == {"redis", "Postgres"}
    assert await alpha.list_entities(store=None)
    beta_only = await alpha.list_entities(store="beta")
    assert [row["entity_name"] for row in beta_only] == ["Postgres"]

    assert await alpha.store_association(
        "p", "q", 0.2, ["semantic"],
        metadata={"store": "beta"}, relationship_type="supports", created_at=5,
    )
    stamped = [
        edge["store"]
        for edge in memory.edges.values()
        if edge["source_hash"] == "p"
    ]
    assert stamped == ["beta"]

    await alpha.store_association(
        "keep", "yes", 0.3, ["semantic"], relationship_type="supports", created_at=6,
    )
    await alpha.store_association(
        "drop", "yes", 0.3, ["semantic"], relationship_type="causes", created_at=7,
    )
    removed = await alpha.delete_edges_by_relationship_types(["causes"])
    assert removed == 1
    assert await alpha.has_edge("drop", "yes", "causes") is False
    assert await alpha.has_edge("keep", "yes", "supports") is True

    snapshot = await alpha.get_edge_snapshot()
    assert any(row["relationship_type"] == "has_entity" for row in snapshot)
    await alpha.delete_edges_for_memories(["old", "new", "other"])
    snapshot = await alpha.get_edge_snapshot()
    assert all(row["relationship_type"] != "has_entity" for row in snapshot)
    assert any(row["source_hash"] == "keep" for row in snapshot)

    bare = HydraDBGraphStorage(driver_factory=factory)
    with pytest.raises(RuntimeError):
        await bare.get_edge_snapshot()
    assert await bare.delete_edges_by_relationship_types([]) == 0
    with pytest.raises(RuntimeError):
        await bare.delete_edges_by_relationship_types(["related"])
    assert await bare.delete_edges_for_memories(["keep"]) is None


@pytest.mark.asyncio
async def test_get_graph_storage_wiring(monkeypatch):
    import mcp_memory_service.config as config
    import mcp_memory_service.server.handlers.graph as handlers

    monkeypatch.setattr(config, "GRAPH_BACKEND", "default")
    monkeypatch.setattr(handlers, "STORAGE_BACKEND", "cloudflare")
    assert await handlers.get_graph_storage() is None

    seen = {}

    class Fake:
        def __init__(self, uri, token, database, **kwargs):
            seen.update(uri=uri, token=token, database=database)

        async def initialize(self, create_if_missing=True):
            seen["ready"] = create_if_missing

    monkeypatch.setattr(config, "GRAPH_BACKEND", "hydradb")
    monkeypatch.setattr(config, "HYDRADB_URI", "bolt://db.internal:7687")
    monkeypatch.setattr(config, "HYDRADB_TOKEN", "secret-token")
    monkeypatch.setattr(config, "HYDRADB_DATABASE", "mem")
    monkeypatch.setattr(hg, "HydraDBGraphStorage", Fake)
    graph = await handlers.get_graph_storage()
    assert isinstance(graph, Fake)
    assert seen == {
        "uri": "bolt://db.internal:7687",
        "token": "secret-token",
        "database": "mem",
        "ready": True,
    }

    class Down:
        def __init__(self, *args, **kwargs):
            pass

        async def initialize(self, create_if_missing=True):
            raise HydraDBConnectionError("down")

    monkeypatch.setattr(hg, "HydraDBGraphStorage", Down)
    assert await handlers.get_graph_storage() is None


@pytest.mark.asyncio
async def test_consolidator_and_entity_rebuild_use_hydradb(monkeypatch):
    import mcp_memory_service.config as config
    from mcp_memory_service.consolidation.consolidator import (
        DreamInspiredConsolidator,
    )
    from mcp_memory_service.server.handlers.entity_rebuild import _open_graph

    monkeypatch.setattr(config, "GRAPH_BACKEND", "hydradb")

    async def fake_open():
        fake_open.calls += 1

        class Graph:
            async def close(self):
                fake_open.closed += 1

        return Graph()

    fake_open.calls = 0
    fake_open.closed = 0
    monkeypatch.setattr(hg, "open_hydradb_graph", fake_open)

    consolidator = DreamInspiredConsolidator.__new__(DreamInspiredConsolidator)
    consolidator.storage = object()
    consolidator.logger = logging.getLogger("hydradb-test")
    consolidator.graph_storage = None
    await consolidator._init_graph_storage()
    assert consolidator.graph_storage is not None
    assert fake_open.calls == 1

    async with _open_graph(object(), dry_run=True) as graph:
        assert graph is not None
    assert fake_open.closed == 1


@pytest.mark.asyncio
async def test_milvus_storage_uses_hydradb_when_configured(monkeypatch):
    import asyncio

    import mcp_memory_service.config as config
    from mcp_memory_service.storage.milvus import MilvusMemoryStorage

    monkeypatch.setattr(config, "GRAPH_BACKEND", "hydradb")

    async def fake_open():
        fake_open.calls += 1
        return "hydradb-graph"

    fake_open.calls = 0
    monkeypatch.setattr(hg, "open_hydradb_graph", fake_open)
    storage = MilvusMemoryStorage.__new__(MilvusMemoryStorage)
    storage._graph_storage = None
    storage._write_lock = asyncio.Lock()
    assert await storage._get_graph_storage() == "hydradb-graph"
    assert await storage._get_graph_storage() == "hydradb-graph"
    assert fake_open.calls == 1


@pytest.mark.asyncio
@pytest.mark.skipif(
    __import__("os").environ.get("MCP_HYDRADB_LIVE_TEST") != "1",
    reason="Set MCP_HYDRADB_LIVE_TEST=1 to run against a live HydraDB Bolt server",
)
async def test_live_bolt_roundtrip():
    graph = hg.open_hydradb_graph()
    # open_hydradb_graph is a coroutine.
    graph = await graph
    try:
        source = "hydradb-live-src"
        target = "hydradb-live-dst"
        assert await graph.store_association(
            source, target, 0.5, ["semantic"], relationship_type="related"
        )
        found = await graph.find_connected(source, max_hops=1)
        assert any(item[0] == target for item in found)
        assert await graph.delete_association(source, target)
    finally:
        await graph.close()
