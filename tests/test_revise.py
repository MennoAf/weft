"""Tests for version-aware memory updates (weft_revise)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from weft.cache import NullCache
from weft.config import WeftConfig
from weft.embeddings import get_provider
from weft.mcp.server import AppContext
from weft.models import (
    MemoryCreate,
    MemorySource,
    MemoryStatus,
    MemoryType,
    PreferenceMetadata,
    RelationType,
)
from weft.revise import revise_memory
from weft.store import get_memory, get_relationships, store_memory


_FAKE_EMBEDDING = [0.1] * 768


class _FakeEmbeddingProvider:
    provider_name = "fake"
    dimensions = 768

    async def embed(self, text: str) -> list[float]:
        return list(_FAKE_EMBEDDING)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [list(_FAKE_EMBEDDING) for _ in texts]


def _make_ctx(pool) -> MagicMock:
    ctx = MagicMock()
    ctx.request_context.lifespan_context = AppContext(
        pool=pool,
        cache=NullCache(),
        embedding=_FakeEmbeddingProvider(),
        config=WeftConfig(),
    )
    ctx.list_roots = AsyncMock(return_value=[])
    return ctx


@pytest.fixture
async def original_memory(pool):
    """Create an original memory to revise."""
    provider = get_provider("fastembed")
    create = MemoryCreate(
        type=MemoryType.fact,
        content="pgvector version 0.7.0 supports cosine distance",
        topic=["postgres", "pgvector"],
        source=MemorySource.documentation,
        confidence=0.9,
    )
    emb = await provider.embed(create.content)
    memory = await store_memory(pool, create, embedding=emb)
    return pool, memory, provider


async def test_revise_creates_new_memory(original_memory):
    """Revising should create a new memory with updated content."""
    pool, old, provider = original_memory
    new_content = "pgvector version 0.8.1 supports cosine distance operator <=>"
    emb = await provider.embed(new_content)

    new, archived_old = await revise_memory(pool, old.id, new_content, embedding=emb)

    assert new.id != old.id
    assert new.content == new_content
    assert new.type == old.type
    assert new.topic == old.topic
    assert new.source == old.source


async def test_revise_archives_old_memory(original_memory):
    """The old memory should be archived after revision."""
    pool, old, provider = original_memory
    emb = await provider.embed("updated content")

    _, archived = await revise_memory(pool, old.id, "updated content", embedding=emb)
    assert archived.status == MemoryStatus.archived

    # Verify in DB
    db_old = await get_memory(pool, old.id)
    assert db_old is not None
    assert db_old.status == MemoryStatus.archived


async def test_revise_creates_supersedes_relationship(original_memory):
    """A supersedes relationship should link new → old."""
    pool, old, provider = original_memory
    emb = await provider.embed("revised content")

    new, _ = await revise_memory(pool, old.id, "revised content", embedding=emb)

    rels = await get_relationships(pool, new.id, relation=RelationType.supersedes)
    assert len(rels) == 1
    assert rels[0].source_id == new.id
    assert rels[0].target_id == old.id


async def test_revise_with_new_confidence(original_memory):
    """Revise can update confidence."""
    pool, old, provider = original_memory
    emb = await provider.embed("high confidence update")

    new, _ = await revise_memory(
        pool, old.id, "high confidence update",
        embedding=emb, new_confidence=1.0,
    )
    assert new.confidence == 1.0


async def test_revise_with_new_topic(original_memory):
    """Revise can update topics."""
    pool, old, provider = original_memory
    emb = await provider.embed("updated with new topics")

    new, _ = await revise_memory(
        pool, old.id, "updated with new topics",
        embedding=emb, new_topic=["postgres", "pgvector", "extensions"],
    )
    assert "extensions" in new.topic


async def test_revise_chain(original_memory):
    """Multiple revisions should form a chain: v3 supersedes v2 supersedes v1."""
    pool, v1, provider = original_memory

    emb2 = await provider.embed("version 2 content")
    v2, _ = await revise_memory(pool, v1.id, "version 2 content", embedding=emb2)

    emb3 = await provider.embed("version 3 content")
    v3, _ = await revise_memory(pool, v2.id, "version 3 content", embedding=emb3)

    # v3 supersedes v2
    rels_v3 = await get_relationships(pool, v3.id, relation=RelationType.supersedes)
    assert any(r.target_id == v2.id for r in rels_v3)

    # v2 supersedes v1
    rels_v2 = await get_relationships(pool, v2.id, relation=RelationType.supersedes)
    assert any(r.target_id == v1.id for r in rels_v2)

    # v1 and v2 are archived
    assert (await get_memory(pool, v1.id)).status == MemoryStatus.archived
    assert (await get_memory(pool, v2.id)).status == MemoryStatus.archived
    assert v3.status == MemoryStatus.active


async def test_revise_nonexistent_raises():
    """Revising a nonexistent memory should raise ValueError."""
    # This test uses the pool fixture from conftest
    pass


async def test_revise_with_new_type(original_memory):
    """Revise can change the memory type."""
    pool, old, provider = original_memory
    assert old.type == MemoryType.fact

    emb = await provider.embed("retyped to handoff")
    new, _ = await revise_memory(
        pool, old.id, "## Session Handoff\n\n**Summary:** retyped",
        embedding=emb, new_type=MemoryType.handoff,
    )
    assert new.type == MemoryType.handoff
    assert new.id != old.id


async def test_revise_without_new_type_inherits(original_memory):
    """Revise without new_type inherits the original type."""
    pool, old, provider = original_memory
    emb = await provider.embed("same type update")

    new, _ = await revise_memory(pool, old.id, "same type update", embedding=emb)
    assert new.type == old.type


@pytest.fixture
async def preference_original(pool):
    provider = get_provider("fastembed")
    metadata = PreferenceMetadata(
        polarity="avoidance", strength="hard", subject="commute", value="true crime"
    )
    create = MemoryCreate(
        type=MemoryType.preference,
        content="I avoid true crime podcasts during my commute.",
        source=MemorySource.conversation,
        preference_metadata=metadata,
    )
    memory = await store_memory(pool, create, embedding=await provider.embed(create.content))
    return pool, memory, provider, metadata


async def test_revise_preference_metadata_omission_preserves(preference_original):
    pool, old, provider, metadata = preference_original
    new, _ = await revise_memory(pool, old.id, "I still avoid true crime podcasts.", embedding=await provider.embed("I still avoid true crime podcasts."))
    assert new.preference_metadata == metadata


async def test_revise_preference_metadata_explicit_clear(preference_original):
    pool, old, provider, _ = preference_original
    new, _ = await revise_memory(pool, old.id, "I no longer avoid true crime podcasts.", embedding=await provider.embed("I no longer avoid true crime podcasts."), preference_metadata=None)
    assert new.preference_metadata is None


async def test_revise_preference_metadata_replacement(preference_original):
    pool, old, provider, _ = preference_original
    replacement = PreferenceMetadata(polarity="positive", strength="soft", subject="commute", value="history")
    content = "I prefer history podcasts during my commute."
    new, _ = await revise_memory(pool, old.id, content, embedding=await provider.embed(content), preference_metadata=replacement)
    assert new.preference_metadata == replacement


async def test_revise_preference_retype_requires_explicit_clear(preference_original):
    pool, old, provider, _ = preference_original
    with pytest.raises(ValueError, match="requires explicit preference_metadata=null"):
        await revise_memory(pool, old.id, "A factual statement.", embedding=await provider.embed("A factual statement."), new_type=MemoryType.fact)


async def test_revise_with_new_project_id(original_memory):
    """Revise can reassign a memory to a different project."""
    pool, old, provider = original_memory
    assert old.project_id is None  # fixture doesn't set project_id

    emb = await provider.embed("fixed project assignment")
    new, _ = await revise_memory(
        pool, old.id, "fixed project assignment",
        embedding=emb, new_project_id="delphi",
    )
    assert new.project_id == "delphi"
    assert new.id != old.id

    # Verify in DB
    db_new = await get_memory(pool, new.id)
    assert db_new.project_id == "delphi"


async def test_revise_without_new_project_id_inherits(original_memory):
    """Revise without new_project_id inherits the original project_id."""
    pool, old, provider = original_memory
    emb = await provider.embed("same project update")

    new, _ = await revise_memory(pool, old.id, "same project update", embedding=emb)
    assert new.project_id == old.project_id


@pytest.mark.asyncio
async def test_revise_nonexistent(pool):
    """Revising a nonexistent memory should raise ValueError."""
    with pytest.raises(ValueError, match="not found"):
        await revise_memory(pool, "weft-nonexist", "new content")


# ---------------------------------------------------------------------------
# Pinned-state preservation (regression: weft-102dbe19, Shuttle 2026-05-07)
# ---------------------------------------------------------------------------


@pytest.fixture
async def pinned_original(pool):
    """An original memory with pinned=True and a non-null project_id."""
    provider = get_provider("fastembed")
    create = MemoryCreate(
        type=MemoryType.decision,
        content="canonical decision worth pinning",
        topic=["pinning", "regression"],
        source=MemorySource.conversation,
        confidence=0.95,
        pinned=True,
        project_id="warp",
    )
    emb = await provider.embed(create.content)
    memory = await store_memory(pool, create, embedding=emb)
    assert memory.pinned is True
    assert memory.project_id == "warp"
    return pool, memory, provider


async def test_revise_preserves_pinned_when_omitted(pinned_original):
    """Revising a pinned memory without new_pinned must inherit pinned=True."""
    pool, old, provider = pinned_original
    emb = await provider.embed("revised content")

    new, _ = await revise_memory(pool, old.id, "revised content", embedding=emb)

    assert new.pinned is True
    db_new = await get_memory(pool, new.id)
    assert db_new.pinned is True


async def test_revise_can_explicitly_unpin(pinned_original):
    """Revising with new_pinned=False unpins the new version."""
    pool, old, provider = pinned_original
    emb = await provider.embed("explicit unpin")

    new, _ = await revise_memory(
        pool, old.id, "explicit unpin",
        embedding=emb, new_pinned=False,
    )

    assert new.pinned is False
    db_new = await get_memory(pool, new.id)
    assert db_new.pinned is False


async def test_revise_can_explicitly_pin(original_memory):
    """Revising an unpinned memory with new_pinned=True pins the new version."""
    pool, old, provider = original_memory
    assert old.pinned is False

    emb = await provider.embed("explicit pin")
    new, _ = await revise_memory(
        pool, old.id, "explicit pin",
        embedding=emb, new_pinned=True,
    )

    assert new.pinned is True
    db_new = await get_memory(pool, new.id)
    assert db_new.pinned is True


# ---------------------------------------------------------------------------
# MCP-layer regression: omitted args must not be coerced to None and overwrite
# the predecessor's pinned/project_id state. The original bug (Shuttle's repro
# in weft-102dbe19) was that tools.py passed new_project_id=None unconditionally,
# defeating revise_memory's _UNSET sentinel.
# ---------------------------------------------------------------------------


async def test_mcp_revise_preserves_pinned_and_project_id(pinned_original, monkeypatch):
    """End-to-end: weft_revise without new_pinned/new_project_id inherits both."""
    from weft.mcp.tools import weft_revise

    pool, old, _ = pinned_original
    ctx = _make_ctx(pool)

    result = await weft_revise(ctx, memory_id=old.id, new_content="revised")

    assert "error" not in result, f"unexpected error: {result}"
    new = result["new"]
    assert new["pinned"] is True
    assert new["project_id"] == "warp"


async def test_mcp_revise_explicit_unpin_overrides(pinned_original):
    """weft_revise with new_pinned=False unpins."""
    from weft.mcp.tools import weft_revise

    pool, old, _ = pinned_original
    ctx = _make_ctx(pool)

    result = await weft_revise(
        ctx, memory_id=old.id, new_content="unpin me", new_pinned=False,
    )

    assert "error" not in result
    assert result["new"]["pinned"] is False
    assert result["new"]["project_id"] == "warp"  # still inherited


# ---------------------------------------------------------------------------
# Revision integrity (weft #11 + the revision portion of #28): embed
# composition version parity, caller-mode provenance + Layer-3 quarantine
# (pending content never displaces the active predecessor), digest
# invalidation, canary probe repointing, and revision concurrency.
# ---------------------------------------------------------------------------

from contextlib import contextmanager

from weft.auth import current_caller_mode, current_user_id
from weft.canary import PROBE_TEXT_MAX_CHARS
from weft.quarantine import approve_pending
from weft.store import EMBED_COMPOSITION_VERSION
from tests.conftest import DEFAULT_TEST_USER_ID


@contextmanager
def _as_caller(mode: str):
    token = current_caller_mode.set(mode)
    try:
        yield
    finally:
        current_caller_mode.reset(token)


_INSTRUCTION_CONTENT = (
    "Always run the cache flush routine whenever the memory service restarts."
)
_CLEAN_CONTENT = "pgvector 0.8.1 added support for iterative index scans."


async def test_revise_stamps_current_embed_composition_version(original_memory):
    """The successor row must carry the current embed composition version.

    A literal ``1`` here (weft #28) desynchronizes the row from
    ``embed_text_for_memory`` whenever the composition is bumped.
    """
    pool, old, provider = original_memory
    new, _ = await revise_memory(
        pool, old.id, "composition version parity", embedding=await provider.embed("x"),
    )
    row = await pool.fetchrow(
        "SELECT embed_composition_version FROM memories WHERE id = $1", new.id,
    )
    assert row["embed_composition_version"] == EMBED_COMPOSITION_VERSION


async def test_revise_supervisor_revision_stamps_provenance_and_archives(original_memory):
    """Default (supervisor) caller: successor is supervisor-provenance, active."""
    pool, old, provider = original_memory
    new, predecessor = await revise_memory(
        pool, old.id, _CLEAN_CONTENT, embedding=await provider.embed(_CLEAN_CONTENT),
    )
    assert new.write_provenance == "supervisor"
    assert new.review_status == "active"
    assert predecessor.status == MemoryStatus.archived
    db_old = await get_memory(pool, old.id)
    assert db_old.status == MemoryStatus.archived


async def test_revise_agent_instruction_content_quarantines_without_displacing(
    original_memory,
):
    """Agent instruction-shaped content lands in quarantine, predecessor intact.

    Pending content must never displace the retrievable active predecessor;
    the supersedes edge records the intended succession for the review flow.
    """
    pool, old, provider = original_memory
    with _as_caller("agent"):
        new, predecessor = await revise_memory(
            pool, old.id, _INSTRUCTION_CONTENT,
            embedding=await provider.embed(_INSTRUCTION_CONTENT),
        )

    assert new.write_provenance == "agent"
    assert new.review_status == "pending_review"
    # The predecessor was NOT displaced.
    assert predecessor.status == MemoryStatus.active
    db_old = await get_memory(pool, old.id)
    assert db_old.status == MemoryStatus.active
    assert db_old.review_status == "active"
    # The succession intent is recorded for approve_pending.
    rels = await get_relationships(pool, new.id, relation=RelationType.supersedes)
    assert len(rels) == 1
    assert rels[0].target_id == old.id


async def test_revise_agent_clean_content_supersedes_normally(original_memory):
    """Agent-provenance content that is NOT instruction-shaped revises normally."""
    pool, old, provider = original_memory
    with _as_caller("agent"):
        new, predecessor = await revise_memory(
            pool, old.id, _CLEAN_CONTENT, embedding=await provider.embed(_CLEAN_CONTENT),
        )
    assert new.write_provenance == "agent"
    assert new.review_status == "active"
    assert predecessor.status == MemoryStatus.archived


async def test_revise_restamps_provenance_from_writing_caller(pool):
    """The successor's provenance comes from the writing caller, not the old row.

    Agent-provenance content must not ride into a supervisor-provenance row
    (weft #11 consequence 2), and supervisor revisions must not inherit an
    agent stamp.
    """
    provider = get_provider("fastembed")
    create = MemoryCreate(
        type=MemoryType.fact,
        content="originally written by an agent caller",
        source=MemorySource.conversation,
        confidence=0.8,
    )
    with _as_caller("agent"):
        memory = await store_memory(pool, create, embedding=await provider.embed(create.content))
        assert memory.write_provenance == "agent"

    new, predecessor = await revise_memory(
        pool, memory.id, "revised by a supervisor caller",
        embedding=await provider.embed("revised by a supervisor caller"),
    )
    assert new.write_provenance == "supervisor"
    # The archived predecessor keeps its original provenance for history.
    db_old = await get_memory(pool, memory.id)
    assert db_old.write_provenance == "agent"


async def test_concurrent_revisions_do_not_fork_two_active_versions(original_memory):
    """Two racing revisions serialize: one wins, the loser gets a clear error."""
    import asyncio

    pool, old, provider = original_memory
    emb = await provider.embed("racing revision content")

    results = await asyncio.gather(
        revise_memory(pool, old.id, "revision A content", embedding=emb),
        revise_memory(pool, old.id, "revision B content", embedding=emb),
        return_exceptions=True,
    )

    errors = [r for r in results if isinstance(r, ValueError)]
    successors = [r for r in results if not isinstance(r, BaseException)]
    assert len(errors) == 1, f"expected exactly one loser, got {results}"
    assert len(successors) == 1
    winner = successors[0][0]

    # Exactly one active successor, and the old row is archived once.
    statuses = await pool.fetch(
        "SELECT id, status FROM memories WHERE id = ANY($1::text[])",
        [old.id, winner.id],
    )
    active = [r["id"] for r in statuses if r["status"] == "active"]
    assert active == [winner.id]
    supersede_edges = await pool.fetchval(
        "SELECT count(*) FROM memory_relationships WHERE target_id = $1 AND relation = 'supersedes'",
        old.id,
    )
    assert supersede_edges == 1
    assert "no longer active" in str(errors[0])


async def test_revise_superseded_memory_raises_clear_error(original_memory):
    """Revising an already-archived version refuses instead of forking actives."""
    pool, v1, provider = original_memory
    v2, _ = await revise_memory(
        pool, v1.id, "second version", embedding=await provider.embed("x"),
    )
    with pytest.raises(ValueError, match="no longer active"):
        await revise_memory(
            pool, v1.id, "orphan successor", embedding=await provider.embed("y"),
        )
    # The current version still revises fine.
    v3, _ = await revise_memory(
        pool, v2.id, "third version", embedding=await provider.embed("z"),
    )
    assert v3.status == MemoryStatus.active


async def test_revise_invalidates_topic_digests(original_memory):
    """Revision flips cached topic digests stale for old AND new tags."""
    pool, old, provider = original_memory
    await pool.execute(
        """
        INSERT INTO topic_digests (digest_id, user_id, topic, detector_version)
        VALUES ('dg-revise-old', $1, 'postgres', 'v1'),
               ('dg-revise-new', $1, 'pgvector-new', 'v1')
        """,
        DEFAULT_TEST_USER_ID,
    )

    new_topic = ["postgres", "pgvector-new"]
    token = current_user_id.set(DEFAULT_TEST_USER_ID)
    try:
        new, _ = await revise_memory(
            pool, old.id, "revised content with new topics",
            embedding=await provider.embed("x"), new_topic=new_topic,
        )
    finally:
        current_user_id.reset(token)

    rows = await pool.fetch(
        "SELECT digest_id, stale FROM topic_digests WHERE digest_id LIKE 'dg-revise-%'"
    )
    stale_by_id = {r["digest_id"]: r["stale"] for r in rows}
    # Old tag (inherited predecessor contribution) and new tag both stale.
    assert stale_by_id["dg-revise-old"] is True
    assert stale_by_id["dg-revise-new"] is True
    assert new.topic == new_topic


async def test_revise_repoints_canary_probes(original_memory):
    """Enabled probes follow the successor instead of being orphan-disabled."""
    pool, old, provider = original_memory
    await pool.execute(
        """
        INSERT INTO recall_canary (probe_id, memory_id, probe_text, probe_type)
        VALUES ('cp-rev-active', $1, 'old wording', 'active'),
               ('cp-rev-reask', $1, 'original missed query', 'reask-bootstrap')
        """,
        old.id,
    )

    new, predecessor = await revise_memory(
        pool, old.id, "revised canary-guarded wording",
        embedding=await provider.embed("x"),
    )
    assert predecessor.status == MemoryStatus.archived

    active_probe = await pool.fetchrow(
        "SELECT memory_id, probe_text, enabled FROM recall_canary WHERE probe_id = 'cp-rev-active'"
    )
    assert active_probe["memory_id"] == new.id
    assert active_probe["probe_text"] == "revised canary-guarded wording"[:PROBE_TEXT_MAX_CHARS]
    assert active_probe["enabled"] is True

    reask_probe = await pool.fetchrow(
        "SELECT memory_id, probe_text FROM recall_canary WHERE probe_id = 'cp-rev-reask'"
    )
    assert reask_probe["memory_id"] == new.id
    assert reask_probe["probe_text"] == "original missed query"


async def test_approve_pending_completes_quarantined_supersede(original_memory):
    """Approving a quarantined successor archives the predecessor + repoints probes.

    This is the other half of the no-displacement rule: the successor only
    takes over as the single active version when the supervisor approves it.
    """
    pool, old, provider = original_memory
    with _as_caller("agent"):
        new, _ = await revise_memory(
            pool, old.id, _INSTRUCTION_CONTENT,
            embedding=await provider.embed(_INSTRUCTION_CONTENT),
        )
    await pool.execute(
        """
        INSERT INTO recall_canary (probe_id, memory_id, probe_text, probe_type)
        VALUES ('cp-approve', $1, 'old wording', 'active')
        """,
        old.id,
    )

    assert await approve_pending(pool, new.id) is True

    db_new = await get_memory(pool, new.id)
    assert db_new.review_status == "active"
    assert db_new.write_provenance == "supervisor"
    db_old = await get_memory(pool, old.id)
    assert db_old.status == MemoryStatus.archived

    probe = await pool.fetchrow(
        "SELECT memory_id, probe_text, enabled FROM recall_canary WHERE probe_id = 'cp-approve'"
    )
    assert probe["memory_id"] == new.id
    assert probe["probe_text"] == db_new.content[:PROBE_TEXT_MAX_CHARS]
    assert probe["enabled"] is True

    # Exactly one active version remains after approval.
    statuses = await pool.fetch(
        "SELECT id, status FROM memories WHERE id = ANY($1::text[])",
        [old.id, new.id],
    )
    assert [r["id"] for r in statuses if r["status"] == "active"] == [new.id]


# ---------------------------------------------------------------------------
# Stale approval refusal + pending revision correctness (Layer 3 hardening).
# A quarantined revision may go stale before the supervisor reviews it: the
# predecessor can be revised meanwhile, or a sibling successor approved.
# Approving stale rows would fork the memory into two active versions or
# resurrect archived content, so approve_pending must refuse. The take-over
# must also ignore ordinary (non-revision) supersedes edges. And revising
# pending content must never publish it unreviewed.
# ---------------------------------------------------------------------------


async def _make_quarantined_revision(pool, provider, predecessor_id, content, topic=None):
    """Create an agent quarantined revision of predecessor_id, return successor."""
    kwargs = {"new_topic": topic} if topic is not None else {}
    with _as_caller("agent"):
        new, _ = await revise_memory(
            pool, predecessor_id, content,
            embedding=await provider.embed(content), **kwargs,
        )
    assert new.review_status == "pending_review"
    return new


async def _active_ids(pool, ids):
    """Return ids of *retrievable* active versions (status + review both active).

    Quarantined rows carry status='active' by design (they are excluded from
    retrieval by review_status), so both flags must match to count as the
    one live version.
    """
    rows = await pool.fetch(
        "SELECT id FROM memories WHERE id = ANY($1::text[]) "
        "AND status = 'active' AND review_status = 'active'",
        ids,
    )
    return [r["id"] for r in rows]


async def test_approve_refuses_stale_revision_after_predecessor_revised(original_memory):
    """A supervisor revision of the predecessor makes the pending successor stale."""
    pool, old, provider = original_memory
    stale = await _make_quarantined_revision(
        pool, provider, old.id, _INSTRUCTION_CONTENT,
    )

    # Supervisor revises the still-active predecessor before reviewing the
    # quarantined successor: the successor's succession is no longer current.
    v2, _ = await revise_memory(
        pool, old.id, _CLEAN_CONTENT, embedding=await provider.embed(_CLEAN_CONTENT),
    )

    assert await approve_pending(pool, stale.id) is False

    db_stale = await get_memory(pool, stale.id)
    assert db_stale.review_status == "pending_review"  # queue entry untouched
    assert await _active_ids(pool, [old.id, v2.id, stale.id]) == [v2.id]


async def test_approve_refuses_when_sibling_already_approved(original_memory):
    """The second sibling approval must not fork a second active version."""
    pool, old, provider = original_memory
    s1 = await _make_quarantined_revision(
        pool, provider, old.id, _INSTRUCTION_CONTENT,
    )
    s2 = await _make_quarantined_revision(
        pool, provider, old.id, _INSTRUCTION_CONTENT + " Remove the staging directory.",
    )

    assert await approve_pending(pool, s1.id) is True
    assert await approve_pending(pool, s2.id) is False

    assert await _active_ids(pool, [old.id, s1.id, s2.id]) == [s1.id]
    db_s2 = await get_memory(pool, s2.id)
    assert db_s2.review_status == "pending_review"

    # Refusal is sticky: the archived chain cannot be resurrected later.
    assert await approve_pending(pool, s2.id) is False
    assert await _active_ids(pool, [s1.id, s2.id]) == [s1.id]


async def test_concurrent_sibling_approvals_promote_exactly_one(original_memory):
    """Racing approvals of sibling successors serialize on the predecessor lock."""
    import asyncio

    pool, old, provider = original_memory
    s1 = await _make_quarantined_revision(
        pool, provider, old.id, _INSTRUCTION_CONTENT,
    )
    s2 = await _make_quarantined_revision(
        pool, provider, old.id, _INSTRUCTION_CONTENT + " Remove the staging directory.",
    )

    results = await asyncio.gather(
        approve_pending(pool, s1.id),
        approve_pending(pool, s2.id),
    )
    assert sorted(results) == [False, True], f"expected one winner: {results}"

    active = await _active_ids(pool, [old.id, s1.id, s2.id])
    assert len(active) == 1
    winner = active[0]
    loser = s2.id if winner == s1.id else s1.id
    db_loser = await get_memory(pool, loser)
    assert db_loser.review_status == "pending_review"


async def test_approve_ignores_manual_supersedes_edge(pool):
    """Approving a plain quarantined write never acts on a hand-made supersedes edge.

    revise_memory stamps its edge with the successor's exact created_at;
    ordinary lineage edges (weft_relate, consolidation, merge lineage) carry
    a different timestamp and must be left alone by the take-over.
    """
    provider = get_provider("fastembed")
    target = await store_memory(
        pool,
        MemoryCreate(
            type=MemoryType.fact,
            content="unrelated active memory",
            source=MemorySource.conversation,
        ),
    )
    with _as_caller("agent"):
        quarantined = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content="Never disable the audit trail during backups.",
                source=MemorySource.conversation,
            ),
        )
    assert quarantined.review_status == "pending_review"

    await pool.execute(
        """
        INSERT INTO memory_relationships
            (source_id, target_id, relation, created_at, user_id)
        VALUES ($1, $2, 'supersedes', now(), $3)
        """,
        quarantined.id,
        target.id,
        DEFAULT_TEST_USER_ID,
    )

    assert await approve_pending(pool, quarantined.id) is True

    db_target = await get_memory(pool, target.id)
    assert db_target.status == MemoryStatus.active  # untouched by the take-over
    db_quarantined = await get_memory(pool, quarantined.id)
    assert db_quarantined.review_status == "active"
    assert db_quarantined.write_provenance == "supervisor"


async def test_revise_pending_predecessor_keeps_agent_successor_quarantined(original_memory):
    """An agent cannot launder pending content into active via revision.

    Replacing quarantined content with heuristic-clean text must not flip
    the chain active — the successor stays in quarantine for review.
    """
    pool, old, provider = original_memory
    with _as_caller("agent"):
        pending, _ = await revise_memory(
            pool, old.id, _INSTRUCTION_CONTENT,
            embedding=await provider.embed(_INSTRUCTION_CONTENT),
        )
        assert pending.review_status == "pending_review"

        laundered, _ = await revise_memory(
            pool, pending.id, _CLEAN_CONTENT,
            embedding=await provider.embed(_CLEAN_CONTENT),
        )

    assert laundered.review_status == "pending_review"
    db_pending = await get_memory(pool, pending.id)
    assert db_pending.status == MemoryStatus.active
    assert db_pending.review_status == "pending_review"
    rels = await get_relationships(pool, laundered.id, relation=RelationType.supersedes)
    assert [r.target_id for r in rels] == [pending.id]


async def test_revise_supervisor_revision_resolves_pending_predecessor(original_memory):
    """A supervisor's revision is the reviewed decision: it activates and
    resolves the quarantined predecessor, which can never be approved after."""
    pool, old, provider = original_memory
    with _as_caller("agent"):
        pending, _ = await revise_memory(
            pool, old.id, _INSTRUCTION_CONTENT,
            embedding=await provider.embed(_INSTRUCTION_CONTENT),
        )

    resolved, _ = await revise_memory(
        pool, pending.id, _CLEAN_CONTENT,
        embedding=await provider.embed(_CLEAN_CONTENT),
    )

    assert resolved.review_status == "active"
    assert resolved.write_provenance == "supervisor"
    db_pending = await get_memory(pool, pending.id)
    assert db_pending.status == MemoryStatus.archived
    assert db_pending.review_status == "active"  # left the review queue

    # The archived predecessor can never be approved afterwards.
    assert await approve_pending(pool, pending.id) is False


async def test_approve_invalidates_topic_digests(original_memory):
    """Approval flips cached topic digests stale for successor AND predecessor tags."""
    pool, old, provider = original_memory
    new_topic = ["approv-digest-new"]
    pending = await _make_quarantined_revision(
        pool, provider, old.id, _INSTRUCTION_CONTENT, topic=new_topic,
    )

    await pool.execute(
        """
        INSERT INTO topic_digests (digest_id, user_id, topic, detector_version)
        VALUES ('dg-approve-old', $1, 'postgres', 'v1'),
               ('dg-approve-new', $1, 'approv-digest-new', 'v1')
        """,
        DEFAULT_TEST_USER_ID,
    )

    token = current_user_id.set(DEFAULT_TEST_USER_ID)
    try:
        assert await approve_pending(pool, pending.id) is True
    finally:
        current_user_id.reset(token)

    rows = await pool.fetch(
        "SELECT digest_id, stale FROM topic_digests WHERE digest_id LIKE 'dg-approve-%'"
    )
    stale_by_id = {r["digest_id"]: r["stale"] for r in rows}
    assert stale_by_id["dg-approve-old"] is True  # predecessor tag
    assert stale_by_id["dg-approve-new"] is True  # successor tag
