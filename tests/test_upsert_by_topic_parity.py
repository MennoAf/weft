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

from weft.auth import current_caller_mode, current_user_id
from weft.db.connection import acquire, get_db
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


async def test_digest_flip_failure_does_not_lose_the_write(pool, monkeypatch):
    """The invalidation hook is post-commit hygiene: a DB-level failure in the
    flip must never roll back (or lose) the memory write itself.

    The patched hook runs a real statement that makes Postgres abort the
    current transaction on the same connection. With the pre-fix in-transaction
    placement that abort silently turned the write's COMMIT into a ROLLBACK
    (asyncpg surfaces no error), so the memory row vanished while the caller
    saw success. With the post-commit placement the write is already durable
    and the swallowed failure costs only the flip.
    """

    async def _aborting_flip(pool, user_id, tags):
        conn = get_db(pool)
        await conn.execute("SELECT 1/0")
        raise AssertionError("SELECT 1/0 must raise before this line")

    monkeypatch.setattr(
        "weft.topic_digest_cache.mark_stale_for_tags", _aborting_flip
    )

    result = await _upsert(
        pool,
        topic=["flip-failure-topic"],
        content="Ingest content that must survive a digest-hook failure.",
    )

    row = await pool.fetchrow("SELECT id, content FROM memories WHERE id = $1", result.id)
    assert row is not None, (
        "A digest-flip failure must not roll back the memory write; the row "
        "must be durable after upsert_by_topic returns."
    )
    assert row["content"] == "Ingest content that must survive a digest-hook failure."
