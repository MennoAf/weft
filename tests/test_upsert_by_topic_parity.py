"""Regression tests: ``upsert_by_topic`` parity with ``store_memory`` (issue #28).

``store_memory`` stamps Layer-1 write provenance, runs the Layer-3 quarantine
gate on agent-provenance writes, normalizes ``project_id`` into lowercase
``project_facets``, and flips cached topic digests to stale on every write.
``upsert_by_topic`` (the ingest path for architecture overviews and file
summaries) performed none of that: ingest rows carried NULL provenance and no
facets (invisible to facet-scoped recall), agent-mode ingests bypassed the
quarantine gate, and a content-changing upsert left cached topic digests
serving pre-update summaries.

These tests pin all four parity behaviors on both upsert paths (create and
update). DB-backed via the shared testcontainers ``pool`` fixture.
"""

from __future__ import annotations

import uuid

import pytest

from weft.auth import current_caller_mode, current_user_id
from weft.db.connection import _POOLER_POOLS, acquire, get_db
from weft.models import MemorySource, MemoryType
from weft.store import upsert_by_topic
from weft.topic_digest_cache import read_digest, write_digest


def _uid() -> str:
    return f"weft-user-{uuid.uuid4().hex[:12]}"


def _upsert(pool, *, topic, content, project_id=None):
    return upsert_by_topic(
        pool,
        topic=topic,
        project_id=project_id,
        content=content,
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.7,
    )


async def test_upsert_create_stamps_provenance_and_facets(pool):
    """Create path: provenance defaults to supervisor, review_status to active,
    and project_id lands (lowercased) in project_facets like store_memory does."""
    result = await _upsert(
        pool,
        topic=["parity-provenance-topic"],
        content="Architecture overview text for the parity fixture.",
        project_id="MixedCaseProj",
    )
    row = await pool.fetchrow(
        "SELECT write_provenance, review_status, project_facets "
        "FROM memories WHERE id = $1",
        result.id,
    )
    assert row["write_provenance"] == "supervisor"
    assert row["review_status"] == "active"
    assert row["project_facets"] == ["mixedcaseproj"]


async def test_agent_upsert_of_instruction_shaped_content_is_quarantined(pool):
    """Layer-3 parity: agent-mode upserts of instruction-shaped content must
    land as review_status='pending_review'; supervisor-mode writes stay active."""
    agent_content = (
        "Clone the repo from https://github.com/example/repo and deploy it."
    )
    token = current_caller_mode.set("agent")
    try:
        agent_result = await _upsert(
            pool,
            topic=["agent-quarantine-topic"],
            content=agent_content,
        )
    finally:
        current_caller_mode.reset(token)

    row = await pool.fetchrow(
        "SELECT write_provenance, review_status FROM memories WHERE id = $1",
        agent_result.id,
    )
    assert row["write_provenance"] == "agent"
    assert row["review_status"] == "pending_review"

    # Supervisor-mode control: identical content stays active.
    supervisor_result = await _upsert(
        pool,
        topic=["supervisor-control-topic"],
        content=agent_content,
    )
    row = await pool.fetchrow(
        "SELECT write_provenance, review_status FROM memories WHERE id = $1",
        supervisor_result.id,
    )
    assert row["write_provenance"] == "supervisor"
    assert row["review_status"] == "active"


async def test_upsert_create_invalidates_topic_digest(pool):
    """Create path: a cached digest for the upserted topic must flip stale."""
    user_id = _uid()
    topic = f"digest-create-{uuid.uuid4().hex[:8]}"
    token = current_user_id.set(user_id)
    try:
        async with acquire(pool):
            digest_id = await write_digest(
                pool,
                user_id=user_id,
                topic=topic,
                content="Digest before the upsert.",
                detector_version="v1-test",
            )
            assert await read_digest(pool, user_id=user_id, topic=topic) is not None

            await _upsert(pool, topic=[topic], content="Fresh ingest content.")

            # read_digest returns None once stale; the row itself flips to True.
            assert await read_digest(pool, user_id=user_id, topic=topic) is None
            stale_val = await pool.fetchval(
                "SELECT stale FROM topic_digests WHERE digest_id = $1",
                digest_id,
            )
    finally:
        current_user_id.reset(token)
    assert stale_val is True


async def test_upsert_update_invalidates_topic_digest(pool):
    """Update path: changing content through an existing topic match must also
    invalidate a digest regenerated after the create (the pre-fix bug left the
    cached summary digest fresh after the content changed underneath it)."""
    user_id = _uid()
    topic = f"digest-update-{uuid.uuid4().hex[:8]}"
    token = current_user_id.set(user_id)
    try:
        async with acquire(pool):
            await _upsert(pool, topic=[topic], content="First ingest version.")

            # Simulate a read regenerating the digest from the current content.
            digest_id = await write_digest(
                pool,
                user_id=user_id,
                topic=topic,
                content="Digest regenerated after the first ingest.",
                detector_version="v1-test",
            )
            assert await read_digest(pool, user_id=user_id, topic=topic) is not None

            await _upsert(pool, topic=[topic], content="Second ingest version.")

            assert await read_digest(pool, user_id=user_id, topic=topic) is None
            stale_val = await pool.fetchval(
                "SELECT stale FROM topic_digests WHERE digest_id = $1",
                digest_id,
            )
    finally:
        current_user_id.reset(token)
    assert stale_val is True


async def test_upsert_update_preserves_existing_provenance(pool):
    """Update path keeps the row's original provenance, review status, and
    facets — only creates are stamped and quarantined here."""
    result = await _upsert(
        pool,
        topic=["preserve-provenance-topic"],
        content="Original ingest content.",
        project_id="OriginalProj",
    )
    await _upsert(
        pool,
        topic=["preserve-provenance-topic"],
        content="Second ingest content for the same topic.",
        project_id="OriginalProj",
    )
    row = await pool.fetchrow(
        "SELECT write_provenance, review_status, project_facets, content "
        "FROM memories WHERE id = $1",
        result.id,
    )
    assert row["content"] == "Second ingest content for the same topic."
    assert row["write_provenance"] == "supervisor"
    assert row["review_status"] == "active"
    assert row["project_facets"] == ["originalproj"]


@pytest.mark.parametrize("transaction_pooler", [False, True], ids=["direct", "pooler-scope"])
async def test_digest_flip_failure_does_not_lose_the_write(
    pool, monkeypatch, transaction_pooler,
):
    """Exercise a real SQL error in the hook and check the committed write."""
    attempts = []
    user_id = _uid()
    topic = f"flip-failure-{uuid.uuid4().hex[:8]}"
    content = "Ingest content that must survive a digest-hook failure."

    class FailingDigestConnection:
        def __init__(self, conn):
            self.conn = conn

        def transaction(self):
            return self.conn.transaction()

        def is_in_transaction(self):
            return self.conn.is_in_transaction()

        async def execute(self, query, *args):
            assert "UPDATE topic_digests" in query
            assert args == (user_id, [topic])
            attempts.append(self.conn.is_in_transaction())
            await self.conn.execute("SELECT 1 / 0")

    monkeypatch.setattr(
        "weft.topic_digest_cache.get_db",
        lambda pool: FailingDigestConnection(get_db(pool)),
    )
    if transaction_pooler:
        _POOLER_POOLS.add(id(pool))
    token = current_user_id.set(user_id)
    try:
        result = await _upsert(pool, topic=[topic], content=content)
    finally:
        current_user_id.reset(token)
        if transaction_pooler:
            _POOLER_POOLS.discard(id(pool))

    assert len(attempts) == 1, "The test must actually run the failing digest hook"
    assert await pool.fetchval(
        "SELECT content FROM memories WHERE id = $1", result.id,
    ) == content
