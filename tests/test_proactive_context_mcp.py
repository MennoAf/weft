"""LT-weftpublic-0024 ordinary two-call MCP smoke: prime → focus, same client.

This is a delivery-dedup OBSERVATION test, not a selection-quality gate. It
drives the real MCP protocol (JSON-RPC over fastmcp's in-memory transport,
one client session) against the real registered tool implementations from
``weft.mcp.tools``: ``weft_prime`` followed by ``weft_focus`` — exactly the
two ordinary calls a client makes at session start — and reports whether any
memory source that prime already showed is delivered again by focus.

Harness constraints (per ticket criteria):

* Disposable test database — the function-scoped ``pool`` fixture from
  ``tests/conftest.py`` (fresh testcontainer Postgres, migrations, TRUNCATE
  before each test). The server lifespan under test is handed exactly that
  pool object; no DSN is read from configuration or the environment.
* Pinned local deterministic embeddings — a test-local bag-of-words hash
  embedder (stable across processes; no model download, no network).
* Synthetic rows only — two hand-seeded memories in a scratch project scope.
* No ``set_session_id`` tricks — the test never touches the
  ``weft_session_id`` contextvar. Whatever session identity the ordinary
  two-call flow derives at runtime is what gets observed.
* No runtime changes — the only substitution is the FastMCP lifespan on the
  real server instance (monkeypatched, restored after the test) so startup
  uses the fixture pool and deterministic embedder instead of a live
  database and an external provider. Tool implementations are untouched.
* No live DB, no external providers, no candidate tuning, no fixes: if the
  same source repeats, the test reports that and passes — the observation is
  the deliverable. Mechanical harness invariants (calls succeed, the fixture
  is visible to prime, focus returns its documented shape) are asserted.

What is asserted vs observed:

* Asserted: both protocol calls succeed; prime's ``handoff`` section shows
  the seeded handoff (proves the fixture is delivered); focus echoes its
  intent and returns its documented result shape.
* Observed (printed and attached to the pytest report, never asserted):
  the intersection of prime-shown memory ids with focus-delivered memory
  ids, focus's ``excluded_count``, whether the handoff content was re-delivered
  through focus's ``last_session_summary``, and the ``memory_access_log``
  rows (session_id, tool_name) recorded for the seeded memories.

Run:

    uv run pytest tests/test_proactive_context_mcp.py -v -s
"""

from __future__ import annotations

import hashlib
import math
import re
from contextlib import asynccontextmanager

import pytest
from fastmcp import Client

import weft.mcp  # noqa: F401 — imports weft.mcp.tools, registering tools on the server
import weft.mcp.server as weft_server
from tests.conftest import DEFAULT_TEST_USER_ID
from weft.auth import current_user_id
from weft.cache import NullCache
from weft.config import WeftConfig
from weft.models import MemoryCreate, MemorySource, MemoryType
from weft.mcp.server import AppContext
from weft.store import store_memory

PROJECT_ID = "proactive-context-smoke"

# Synthetic rows. Vocabulary of the handoff intentionally overlaps the focus
# intent so the deterministic embedder ranks the handoff far above the
# similarity threshold; the fact memory shares almost no vocabulary and is
# expected to stay silent.
HANDOFF_CONTENT = (
    "Scheduler lease tokens expire after one hour. Renew leases with the "
    "renewal endpoint before they lapse, or scheduled jobs stall."
)
UNRELATED_CONTENT = (
    "Redis cache uses LRU eviction with a 512MB ceiling; keyspace "
    "fragmentation is monitored weekly."
)
FOCUS_INTENT = "renew expiring scheduler lease tokens before the renewal window lapses"


class DeterministicEmbedder:
    """Local deterministic bag-of-words embedder — no network, no model files.

    Tokens are hashed with blake2b (stable across processes, unlike Python's
    salted ``hash()``) into 768 buckets, then L2-normalized so pgvector's
    cosine distance behaves like plain token-overlap similarity.
    """

    provider_name = "deterministic-test"
    dimensions = 768

    async def embed(self, text: str) -> list[float]:
        return self._vector(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        buckets = [0.0] * DeterministicEmbedder.dimensions
        for token in re.findall(r"[a-z0-9]{3,}", text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            buckets[
                int.from_bytes(digest, "big") % DeterministicEmbedder.dimensions
            ] += 1.0
        norm = math.sqrt(sum(value * value for value in buckets)) or 1.0
        return [value / norm for value in buckets]


@pytest.fixture(autouse=True)
def _pin_environment(monkeypatch):
    """Pin the local identity to the test user and disable side work.

    ``WEFT_USER_ID`` makes ``get_user_id()`` return the conftest default test
    user deterministically (and without writing a config file), so the
    server-side identity resolution — which under the real stdio server falls
    back to the installation identity — matches the rows seeded below.
    """
    monkeypatch.setenv("WEFT_USER_ID", DEFAULT_TEST_USER_ID)
    monkeypatch.delenv("WEFT_ENABLE_AUTO_CONSOLIDATION", raising=False)


@asynccontextmanager
async def _smoke_lifespan(pool):
    """Fixture lifespan mirroring the real stdio startup's identity binding.

    The real ``_lifespan_impl`` binds the local installation identity via
    ``current_user_id`` before serving (stdio has no HTTP middleware). This
    fixture lifespan does the same against the pinned test identity, then
    yields an ``AppContext`` wired to the disposable pool, NullCache, and the
    deterministic embedder. It never touches the session-id contextvar.

    Note the framework contract: the FastMCP framework invokes the lifespan
    with the server instance as its argument, so the asyncpg pool is bound
    through :func:`_make_smoke_lifespan`'s closure, not through parameters.
    """
    from weft.config.user_identity import get_user_id

    identity_token = None
    if current_user_id.get() is None:
        identity_token = current_user_id.set(get_user_id())
    app = AppContext(
        pool=pool,
        cache=NullCache(),
        embedding=DeterministicEmbedder(),
        config=WeftConfig(),
    )
    try:
        yield app
    finally:
        for task in list(app._background_tasks):
            task.cancel()
        if identity_token is not None:
            current_user_id.reset(identity_token)


def _make_smoke_lifespan(pool):
    """Bind the disposable pool into a lifespan closure for the real server."""

    async def lifespan(server):  # noqa: ARG001 — server arg is the framework contract
        async with _smoke_lifespan(pool) as app:
            yield app

    return asynccontextmanager(lifespan)


@pytest.fixture
async def smoke_server(pool, monkeypatch):
    """The real weft FastMCP server instance with the fixture lifespan.

    Only the lifespan is substituted; every registered tool implementation is
    the real production code path. ``_lifespan`` is a plain instance attribute
    on fastmcp 3.x, so monkeypatch restores the production lifespan after the
    test.
    """
    monkeypatch.setattr(weft_server.mcp, "_lifespan", _make_smoke_lifespan(pool))
    return weft_server.mcp


async def _seed_memory(
    pool, *, content: str, memory_type: MemoryType, embedding: list[float]
) -> str:
    """Insert one synthetic row owned by the pinned test user. Returns its id."""
    token = current_user_id.set(DEFAULT_TEST_USER_ID)
    try:
        memory = await store_memory(
            pool,
            MemoryCreate(
                type=memory_type,
                content=content,
                source=MemorySource.conversation,
                confidence=0.8,
                project_id=PROJECT_ID,
            ),
            embedding=embedding,
        )
    finally:
        current_user_id.reset(token)
    return memory.id


def _tool_payload(result) -> dict:
    """Unwrap a fastmcp CallToolResult into the tool's returned dict."""
    data = getattr(result, "data", None)
    if isinstance(data, dict):
        return data
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        inner = structured.get("result")
        if isinstance(inner, dict):
            return inner
        return structured
    raise AssertionError(f"Unexpected tool result payload: {result!r}")


def _primer_shown_ids(primer_result: dict) -> list[str]:
    """Memory ids prime actually displayed, extracted the way prime logs them.

    Reuses the runtime's own extraction so 'shown' means exactly what the
    delivery-dedup mechanism is fed.
    """
    from weft.mcp.tools import _extract_primer_memory_ids

    return _extract_primer_memory_ids(primer_result)


async def _access_log_rows(pool, memory_ids: list[str]) -> list[dict]:
    rows = await pool.fetch(
        """
        SELECT session_id, memory_id, tool_name, accessed_at
        FROM memory_access_log
        WHERE memory_id = ANY($1::text[])
        ORDER BY accessed_at
        """,
        memory_ids,
    )
    return [dict(row) for row in rows]


async def test_prime_then_focus_same_client_delivery_dedup_smoke(
    smoke_server, pool, request
):
    """Ordinary two-call MCP smoke: prime then focus on one client session.

    Asserts the harness invariants; reports (without asserting) whether any
    prime-shown source is delivered again by focus.
    """
    embedder = DeterministicEmbedder()

    handoff_id = await _seed_memory(
        pool,
        content=HANDOFF_CONTENT,
        memory_type=MemoryType.handoff,
        embedding=await embedder.embed(HANDOFF_CONTENT),
    )
    unrelated_id = await _seed_memory(
        pool,
        content=UNRELATED_CONTENT,
        memory_type=MemoryType.fact,
        embedding=await embedder.embed(UNRELATED_CONTENT),
    )
    seeded_ids = {handoff_id, unrelated_id}

    async with Client(smoke_server) as client:
        # Call 1 — ordinary session-start prime (default progressive disclosure).
        prime_payload = _tool_payload(
            await client.call_tool(
                "weft_prime",
                {"project_id": PROJECT_ID},
            )
        )
        # Call 2 — ordinary post-intent focus on the SAME client.
        focus_payload = _tool_payload(
            await client.call_tool(
                "weft_focus",
                {"intent": FOCUS_INTENT, "project_id": PROJECT_ID},
            )
        )

    # --- Mechanical harness invariants -----------------------------------

    # Both calls must return the documented shape, not a degraded/error body.
    assert isinstance(prime_payload, dict), type(prime_payload)
    assert not prime_payload.get("degraded"), prime_payload
    assert "error" not in prime_payload, prime_payload
    assert isinstance(focus_payload, dict), type(focus_payload)
    assert "error" not in focus_payload, focus_payload
    assert focus_payload.get("intent") == FOCUS_INTENT
    assert isinstance(focus_payload.get("excluded_count"), int)
    assert isinstance(focus_payload.get("focused_memories"), list)

    # The fixture must actually be visible to prime: the handoff section
    # shows the seeded handoff with full content.
    handoff_section = prime_payload.get("handoff") or []
    shown_handoff_ids = [
        item["id"]
        for item in handoff_section
        if isinstance(item, dict) and "id" in item
    ]
    assert handoff_id in shown_handoff_ids, (
        "Fixture check failed: the seeded handoff was not shown by prime. "
        f"handoff section: {handoff_section!r}"
    )
    assert handoff_section[0].get("content"), handoff_section

    # Prime itself must not confuse rows across scopes.
    shown_ids = _primer_shown_ids(prime_payload)
    assert set(shown_ids) <= seeded_ids, (shown_ids, seeded_ids)

    # --- Observation: delivery dedup --------------------------------------

    focus_delivered = focus_payload.get("focused_memories") or []
    delivered_ids = [entry["id"] for entry in focus_delivered]
    repeat_ids = [mid for mid in delivered_ids if mid in shown_ids]
    summary_redelivery = (
        focus_payload.get("last_session_summary") is not None
        and handoff_section[0].get("content") in focus_payload["last_session_summary"]
    )
    access_rows = await _access_log_rows(pool, sorted(seeded_ids))
    handoff_sessions = sorted(
        {row["session_id"] for row in access_rows if row["memory_id"] == handoff_id}
    )

    observation = {
        "prime_shown_ids": shown_ids,
        "focus_delivered_ids": delivered_ids,
        "repeat_shown_source_ids": repeat_ids,
        "focus_excluded_count": focus_payload.get("excluded_count"),
        "handoff_redelivered_via_last_session_summary": summary_redelivery,
        "memory_access_log_rows": [
            {
                "memory_id": row["memory_id"],
                "tool_name": row["tool_name"],
                "session_id": row["session_id"],
            }
            for row in access_rows
        ],
        "handoff_access_log_session_ids": handoff_sessions,
    }

    print("\n--- LT-weftpublic-0024 two-call MCP smoke observation ---")
    for key, value in observation.items():
        print(f"{key}: {value}")
    if repeat_ids:
        print(
            "OBSERVATION: prime-shown source(s) were delivered AGAIN by focus "
            f"on the same client session: {repeat_ids}"
        )
    else:
        print("OBSERVATION: no prime-shown source was repeated by focus.")
    print("--- end observation ---\n")

    # Attach to the pytest report so -v runs surface the observation.
    request.node.user_properties.append(("proactive_context_smoke", observation))
