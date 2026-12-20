"""MCP-level regression tests for weft_revise embedding/topic parity.

These tests drive the production FastMCP tool registry through a real MCP
client (streamable-HTTP transport over in-process ASGI, same harness as
test_prime_streamable_http.py). Only the resource lifespan is replaced so
testcontainers resources are not duplicated; schema validation and the tool
function itself are the production code paths.

The capturing embedding provider records the exact text of every provider
call and returns a unique vector per call, so the tests can assert which
composed text produced the vector that actually landed in the database:

* omitted ``new_topic`` inherits the predecessor's topic — the successor's
  vector must be composed from that inherited topic, matching the
  ``embed_text_for_memory(content, topic)`` contract its
  ``embed_composition_version`` stamp asserts (regression: the vector used
  to be composed content-only while the row kept the inherited topic);
* an explicit empty ``new_topic=[]`` clears the topic and embeds
  content-only — omission and explicit clear must stay distinct;
* an explicit topic list replaces it;
* a concurrent in-place topic change between the tool's pre-embed topic
  snapshot and its row lock must not leave a stale-topic vector on the
  successor row (the vector is recomposed against the stored topic, outside
  the write transaction);
* a concurrent supersede (another revise archived the target row first)
  surfaces revise_memory's "no longer active" error and writes nothing.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
import pytest
from fastmcp import Client
from fastmcp.client.transports.http import StreamableHttpTransport

from weft.cache import NullCache
from weft.config import WeftConfig
from weft.mcp.server import AppContext, mcp
from weft.models import MemoryCreate, MemorySource, MemoryType
from weft.revise import revise_memory
from weft.store import embed_text_for_memory, store_memory

_SEED_CONTENT = "Postgres 16 ships logical replication improvements"
_SEED_TOPIC = ["alpha", "beta"]
_REVISED_CONTENT = "Postgres 17 adds incremental backup support in pg_basebackup"
_STATIC_EMBEDDING = [0.5] * 768


class _CapturingEmbedding:
    """Record every provider call; return a unique vector per call.

    Call N (1-based) returns a vector of N repeated, so a vector stored in
    the database identifies exactly which composed text produced it. An
    optional async ``on_embed`` hook runs after the text is recorded — the
    race tests use it to land a concurrent write in the window between the
    tool's topic snapshot and its row lock.
    """

    provider_name = "capturing-fake"
    dimensions = 768

    def __init__(self):
        self.texts: list[str] = []
        self.on_embed = None

    async def embed(self, text: str) -> list[float]:
        self.texts.append(text)
        if self.on_embed is not None:
            await self.on_embed(text)
        marker = float(len(self.texts))
        return [marker] * self.dimensions

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(t) for t in texts]


def _vector_for_call(embedder: _CapturingEmbedding, call_number: int) -> list[float]:
    return [float(call_number)] * embedder.dimensions


def _parsed_vector(embedding_text: str) -> list[float]:
    return [float(part) for part in embedding_text.strip("[]").split(",")]


async def _seed_memory(pool, embedder, *, content: str, topic: list[str]):
    create = MemoryCreate(
        type=MemoryType.fact,
        content=content,
        topic=topic,
        source=MemorySource.conversation,
        confidence=0.8,
    )
    embedding = await embedder.embed(embed_text_for_memory(content, topic))
    return await store_memory(pool, create, embedding=embedding)


async def _stored_row(pool, memory_id: str):
    return await pool.fetchrow(
        "SELECT topic, status, embedding::text AS embedding_text, "
        "embed_composition_version FROM memories WHERE id = $1",
        memory_id,
    )


@pytest.fixture
async def ready_pool(pool):
    # Re-init pgvector codec on every pooled connection. The conftest's
    # ``init=`` callback fired BEFORE migrations created the vector type,
    # so codec-less connections reject list-shaped embeddings. (Same
    # workaround as tests/test_turn_append_tool.py.)
    from weft.db.connection import _pgvector_codec_init
    conns = [await pool.acquire() for _ in range(pool.get_size())]
    try:
        for c in conns:
            await _pgvector_codec_init(c)
    finally:
        for c in conns:
            await pool.release(c)
    return pool


@asynccontextmanager
async def _mcp_client(pool, embedder):
    """Real MCP client against the production ``mcp`` tool registry.

    Replaces only the resource lifespan (testcontainers pool + capturing
    embedding provider) — same pattern as test_prime_streamable_http.py.
    """
    app_context = AppContext(
        pool=pool, cache=NullCache(), embedding=embedder, config=WeftConfig(),
    )

    @asynccontextmanager
    async def test_lifespan(_server):
        yield app_context

    original_lifespan = mcp._lifespan
    mcp._lifespan = test_lifespan
    try:
        http_app = mcp.http_app(path="/mcp", transport="streamable-http")
        # Enter and exit in the calling test task — Streamable HTTP's AnyIO
        # cancel scope cannot be split across pytest fixture tasks.
        async with http_app.router.lifespan_context(http_app):

            def client_factory(**kwargs):
                return httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=http_app),
                    base_url="http://testserver",
                    headers=kwargs.get("headers"),
                    auth=kwargs.get("auth"),
                    follow_redirects=kwargs.get("follow_redirects", True),
                    timeout=kwargs.get("timeout"),
                )

            transport = StreamableHttpTransport(
                "http://testserver/mcp",
                httpx_client_factory=client_factory,
            )
            async with Client(transport, timeout=10) as client:
                yield client
    finally:
        mcp._lifespan = original_lifespan
        mcp._lifespan_result = None
        mcp._lifespan_result_set = False
        mcp._started.clear()


def _structured(result) -> dict:
    data = result.structured_content
    assert isinstance(data, dict), result
    return data


async def test_omitted_new_topic_embeds_inherited_topic(ready_pool):
    embedder = _CapturingEmbedding()
    seed_text = embed_text_for_memory(_SEED_CONTENT, _SEED_TOPIC)
    memory = await _seed_memory(
        ready_pool, embedder, content=_SEED_CONTENT, topic=_SEED_TOPIC,
    )
    expected_text = embed_text_for_memory(_REVISED_CONTENT, _SEED_TOPIC)

    async with _mcp_client(ready_pool, embedder) as client:
        result = await client.call_tool(
            "weft_revise",
            {"memory_id": memory.id, "new_content": _REVISED_CONTENT},
        )

    data = _structured(result)
    assert "error" not in data, data
    assert data["new"]["topic"] == _SEED_TOPIC
    assert data["superseded"]["id"] == memory.id

    successor = await _stored_row(ready_pool, data["new"]["id"])
    assert successor["topic"] == _SEED_TOPIC
    assert successor["status"] == "active"
    # The successor's vector is the composition WITH the inherited topic
    # (provider call 2), not the content-only composition of the old bug.
    assert _parsed_vector(successor["embedding_text"]) == pytest.approx(
        _vector_for_call(embedder, 2)
    )
    assert successor["embed_composition_version"] == 1

    # The predecessor is archived and the provider saw exactly two texts.
    predecessor = await _stored_row(ready_pool, memory.id)
    assert predecessor["status"] == "archived"
    assert embedder.texts == [seed_text, expected_text]


async def test_explicit_new_topic_replaces_and_embeds_new_tags(ready_pool):
    embedder = _CapturingEmbedding()
    seed_text = embed_text_for_memory(_SEED_CONTENT, _SEED_TOPIC)
    memory = await _seed_memory(
        ready_pool, embedder, content=_SEED_CONTENT, topic=_SEED_TOPIC,
    )
    expected_text = embed_text_for_memory(_REVISED_CONTENT, ["gamma"])

    async with _mcp_client(ready_pool, embedder) as client:
        result = await client.call_tool(
            "weft_revise",
            {
                "memory_id": memory.id,
                "new_content": _REVISED_CONTENT,
                "new_topic": ["gamma"],
            },
        )

    data = _structured(result)
    assert "error" not in data, data
    successor = await _stored_row(ready_pool, data["new"]["id"])
    assert successor["topic"] == ["gamma"]
    assert _parsed_vector(successor["embedding_text"]) == pytest.approx(
        _vector_for_call(embedder, 2)
    )
    assert embedder.texts == [seed_text, expected_text]


async def test_explicit_empty_new_topic_clears_and_embeds_content_only(ready_pool):
    embedder = _CapturingEmbedding()
    seed_text = embed_text_for_memory(_SEED_CONTENT, _SEED_TOPIC)
    memory = await _seed_memory(
        ready_pool, embedder, content=_SEED_CONTENT, topic=_SEED_TOPIC,
    )
    # Explicit empty topic: content-only composition (embed_text_for_memory
    # appends a single separator space with zero tags), distinct from omission.
    expected_text = embed_text_for_memory(_REVISED_CONTENT, [])

    async with _mcp_client(ready_pool, embedder) as client:
        result = await client.call_tool(
            "weft_revise",
            {
                "memory_id": memory.id,
                "new_content": _REVISED_CONTENT,
                "new_topic": [],
            },
        )

    data = _structured(result)
    assert "error" not in data, data
    assert data["new"]["topic"] == []
    successor = await _stored_row(ready_pool, data["new"]["id"])
    assert successor["topic"] == []
    assert _parsed_vector(successor["embedding_text"]) == pytest.approx(
        _vector_for_call(embedder, 2)
    )
    assert embedder.texts == [seed_text, expected_text]


async def test_concurrent_topic_change_recomposes_successor_vector(ready_pool):
    embedder = _CapturingEmbedding()
    seed_text = embed_text_for_memory(_SEED_CONTENT, _SEED_TOPIC)
    memory = await _seed_memory(ready_pool, embedder, content=_SEED_CONTENT, topic=_SEED_TOPIC)
    expected_snapshot_text = embed_text_for_memory(_REVISED_CONTENT, _SEED_TOPIC)
    expected_recomposed_text = embed_text_for_memory(_REVISED_CONTENT, ["delta"])

    async def land_in_place_topic_update(text: str) -> None:
        if text == expected_snapshot_text:
            # Concurrent writer: change the active row's topic in place after
            # the tool snapshotted it but before it takes the row lock.
            await ready_pool.execute(
                "UPDATE memories SET topic = $1 WHERE id = $2",
                ["delta"], memory.id,
            )

    # The hook attaches to the SAME embedder used for seeding, so provider
    # call numbering stays: seed=1, snapshot=2, recompose=3. The seed text
    # does not match expected_snapshot_text, so seeding never triggers it.
    embedder.on_embed = land_in_place_topic_update

    async with _mcp_client(ready_pool, embedder) as client:
        result = await client.call_tool(
            "weft_revise",
            {"memory_id": memory.id, "new_content": _REVISED_CONTENT},
        )

    data = _structured(result)
    assert "error" not in data, data
    successor = await _stored_row(ready_pool, data["new"]["id"])
    # revise_memory stored the fresher topic from the locked row.
    assert successor["topic"] == ["delta"]
    # The race guard recomposed the vector against the stored topic (provider
    # call 3); the stale snapshot composition (call 2) did not survive.
    assert _parsed_vector(successor["embedding_text"]) == pytest.approx(
        _vector_for_call(embedder, 3)
    )
    assert successor["embed_composition_version"] == 1
    assert embedder.texts == [
        seed_text, expected_snapshot_text, expected_recomposed_text,
    ]


async def test_concurrent_supersede_surfaces_no_longer_active_error(ready_pool):
    embedder = _CapturingEmbedding()
    memory = await _seed_memory(
        ready_pool, embedder, content=_SEED_CONTENT, topic=_SEED_TOPIC,
    )
    expected_snapshot_text = embed_text_for_memory(_REVISED_CONTENT, _SEED_TOPIC)

    async def revise_target_concurrently(text: str) -> None:
        if text == expected_snapshot_text:
            # Concurrent writer: supersede the target row between the tool's
            # snapshot and its row lock.
            await revise_memory(
                ready_pool, memory.id, "concurrent interloper revision",
                embedding=list(_STATIC_EMBEDDING),
            )

    embedder.on_embed = revise_target_concurrently

    async with _mcp_client(ready_pool, embedder) as client:
        result = await client.call_tool(
            "weft_revise",
            {"memory_id": memory.id, "new_content": _REVISED_CONTENT},
        )

    data = _structured(result)
    assert data["error"] == "Invalid input"
    assert "no longer active" in data["detail"]
    assert data["tool"] == "weft_revise"
    # The losing revise wrote nothing: the provider saw exactly the seed and
    # the snapshot embeds (calls 1-2) — no recompose call, because
    # revise_memory's supersede guard raised before the parity guard ran.
    assert embedder.texts == [
        embed_text_for_memory(_SEED_CONTENT, _SEED_TOPIC),
        expected_snapshot_text,
    ]
    rows = await ready_pool.fetch(
        "SELECT id, status FROM memories ORDER BY created_at, id"
    )
    assert [row["status"] for row in rows] == ["archived", "active"]
