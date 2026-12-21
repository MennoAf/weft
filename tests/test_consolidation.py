"""Tests for weft.consolidation — decay, dedup, contradiction, orchestrator."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

import weft.consolidation
from weft.consolidation import (
    IMMORTAL_TYPES,
    ConsolidationConfig,
    ConsolidationReport,
    DecayConfig,
    DedupResult,
    _content_conflicts,
    check_dedup_on_store,
    compute_decay_score,
    consolidate,
    find_contradictions,
    find_duplicates,
    run_decay,
)
from weft.auth import current_caller_mode
from weft.embeddings import get_provider
from weft.models import (
    Memory,
    MemoryCreate,
    MemorySource,
    MemoryStatus,
    MemoryType,
    RelationType,
)
from weft.store import (
    EMBED_COMPOSITION_VERSION,
    embed_text_for_memory,
    get_memory,
    get_relationships,
    store_memory,
    update_memory,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_memory(
    *,
    memory_type: MemoryType = MemoryType.fact,
    content: str = "test content",
    confidence: float = 0.7,
    access_count: int = 0,
    accessed_at: datetime | None = None,
) -> Memory:
    """Build an in-memory Memory object for pure-function tests."""
    now = datetime.now(timezone.utc)
    return Memory(
        type=memory_type,
        content=content,
        confidence=confidence,
        access_count=access_count,
        accessed_at=accessed_at or now,
        created_at=now,
        updated_at=now,
    )


# ---------------------------------------------------------------------------
# 1. Decay scoring — pure function tests
# ---------------------------------------------------------------------------


class TestDecayScoreImmortals:
    """Verify that preference and user_model memories always score 1.0."""

    def test_decay_score_immortal_types(self):
        """Preference and user_model memories always return score 1.0
        regardless of age, confidence, or access count."""
        now = datetime.now(timezone.utc)
        old = now - timedelta(days=365)

        for mem_type in IMMORTAL_TYPES:
            mem = _make_memory(
                memory_type=mem_type,
                confidence=0.1,
                access_count=0,
                accessed_at=old,
            )
            score = compute_decay_score(mem, now=now)
            assert score == 1.0, (
                f"Expected 1.0 for immortal type {mem_type.value}, got {score}"
            )


class TestDecayScoreRecent:
    """Recently accessed memories should keep a high score."""

    def test_decay_score_recent_memory(self):
        """A memory accessed just now should have a high decay score."""
        now = datetime.now(timezone.utc)
        mem = _make_memory(
            confidence=0.8,
            access_count=5,
            accessed_at=now,
        )
        score = compute_decay_score(mem, now=now)
        # High confidence + recent access + some access count → high score
        assert score > 0.7, f"Expected high score for recent memory, got {score}"


class TestDecayScoreMatrix:
    @pytest.mark.parametrize(
        ("confidence", "age_days", "access_count", "expected"),
        [
            (0.7, 0, 0, 0.71),
            (0.7, 365, 0, 0.2101),
            (0.29, 120, 0, 0.11825),
            (0.29, 180, 0, 0.1),
            (0.29, 180, 1, 0.1405),
            (0.1, 90, 0, 0.1),
            (0.1, 180, 1, 0.1),
            (0.1, 365, 5, 0.1478),
        ],
    )
    def test_decay_confidence_age_access_matrix(
        self, confidence, age_days, access_count, expected,
    ):
        now = datetime(2026, 7, 18, tzinfo=timezone.utc)
        mem = _make_memory(
            confidence=confidence,
            access_count=access_count,
            accessed_at=now - timedelta(days=age_days),
        )
        assert compute_decay_score(mem, now=now) == pytest.approx(expected, abs=5e-4)

    def test_decay_custom_config(self):
        now = datetime(2026, 7, 18, tzinfo=timezone.utc)
        mem = _make_memory(
            confidence=0.1,
            access_count=0,
            accessed_at=now - timedelta(days=10),
        )
        config = DecayConfig(half_life_days=10, floor_score=0.25)
        assert compute_decay_score(mem, now=now, config=config) == pytest.approx(0.28)

    @pytest.mark.parametrize("memory_type", sorted(IMMORTAL_TYPES, key=lambda t: t.value))
    def test_decay_protects_all_immortal_types(self, memory_type):
        now = datetime(2026, 7, 18, tzinfo=timezone.utc)
        mem = _make_memory(
            memory_type=memory_type,
            confidence=0.1,
            accessed_at=now - timedelta(days=365),
        )
        assert compute_decay_score(mem, now=now) == 1.0

    def test_decay_protects_pinned(self):
        now = datetime(2026, 7, 18, tzinfo=timezone.utc)
        mem = _make_memory(
            confidence=0.1,
            accessed_at=now - timedelta(days=365),
        )
        mem.pinned = True
        assert compute_decay_score(mem, now=now) == 1.0


class TestDecayScoreOld:
    """Old, unaccessed memories should get a low score."""

    def test_decay_score_old_memory(self):
        """A memory not accessed in 90+ days with low confidence
        should have a low score."""
        now = datetime.now(timezone.utc)
        old = now - timedelta(days=120)
        mem = _make_memory(
            confidence=0.2,
            access_count=0,
            accessed_at=old,
        )
        score = compute_decay_score(mem, now=now)
        # Low confidence + very old + no accesses → low score
        assert score < 0.3, f"Expected low score for old memory, got {score}"


# ---------------------------------------------------------------------------
# 1b. Decay execution — integration tests against real Postgres
# ---------------------------------------------------------------------------


class TestRunDecay:
    """Integration tests for run_decay() against the database."""

    async def test_run_decay_archives_stale(self, pool):
        """Create an old, low-confidence, never-accessed fact memory.
        Set accessed_at to 120 days ago. Run run_decay(). Verify it
        gets decayed status."""
        # Create a fact memory (mutable type, will decay)
        create = MemoryCreate(
            type=MemoryType.fact,
            content="Some stale information that nobody cares about",
            confidence=0.2,
            topic=["stale"],
        )
        mem = await store_memory(pool, create)

        # Backdate the accessed_at to 120 days ago via SQL
        old_dt = datetime.now(timezone.utc) - timedelta(days=120)
        await pool.execute(
            "UPDATE memories SET accessed_at = $1 WHERE id = $2",
            old_dt,
            mem.id,
        )

        # Default operation is review-only: the candidate is visible but the
        # durable status cannot transition automatically.
        decayed = await run_decay(pool)
        assert mem.id in decayed
        fetched = await get_memory(pool, mem.id)
        assert fetched is not None
        assert fetched.status == MemoryStatus.active

        # Destructive transition requires the explicit operator gate.
        applied = await run_decay(pool, apply=True)
        assert mem.id in applied
        fetched = await get_memory(pool, mem.id)
        assert fetched is not None
        assert fetched.status == MemoryStatus.decayed

    async def test_automatic_decay_cannot_transition_status(self, pool):
        mem = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content="Review-only lifecycle candidate",
                confidence=0.1,
            ),
        )
        old_dt = datetime.now(timezone.utc) - timedelta(days=365)
        await pool.execute(
            "UPDATE memories SET accessed_at = $1 WHERE id = $2",
            old_dt,
            mem.id,
        )

        report = await consolidate(pool)

        assert mem.id in report.decayed
        fetched = await get_memory(pool, mem.id)
        assert fetched is not None
        assert fetched.status == MemoryStatus.active

    async def test_run_decay_preserves_preferences(self, pool):
        """Even old preferences should survive decay."""
        create = MemoryCreate(
            type=MemoryType.preference,
            content="Always use sonnet for subagents",
            confidence=0.5,
            topic=["workflow"],
        )
        mem = await store_memory(pool, create)

        # Backdate to make it very old
        old_dt = datetime.now(timezone.utc) - timedelta(days=365)
        await pool.execute(
            "UPDATE memories SET accessed_at = $1 WHERE id = $2",
            old_dt,
            mem.id,
        )

        decayed = await run_decay(pool)
        assert mem.id not in decayed

        fetched = await get_memory(pool, mem.id)
        assert fetched is not None
        assert fetched.status == MemoryStatus.active


# ---------------------------------------------------------------------------
# 2. Near-duplicate detection
# ---------------------------------------------------------------------------


class TestFindDuplicates:
    """Integration tests for find_duplicates() with real embeddings."""

    async def test_find_duplicates_merges_exact_duplicates(self, pool):
        """Two memories with byte-identical content should be merged."""
        provider = get_provider("fastembed")

        # Exact duplicates only since #19: a paraphrase with distinct facts
        # is deliberately left alone, so the positive fixture must be
        # byte-identical content.
        content = "pgvector uses cosine distance to measure vector similarity"
        emb = await provider.embed(content)

        mem_a = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content,
                confidence=0.8,
                topic=["pgvector"],
            ),
            embedding=emb,
        )
        mem_b = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content,
                confidence=0.6,
                topic=["pgvector"],
            ),
            embedding=emb,
        )

        # find_duplicates reads embeddings from DB, no provider arg
        merged = await find_duplicates(pool, threshold=0.85)

        assert len(merged) >= 1
        # Returns list of (kept_id, archived_id) tuples
        kept_id, archived_id = merged[0]
        assert kept_id and archived_id

        # Verify the archived one is actually archived
        archived_mem = await get_memory(pool, archived_id)
        assert archived_mem.status == MemoryStatus.archived

        # Verify a supersedes relationship was created
        rels = await get_relationships(pool, kept_id)
        assert any(
            r.relation.value == "supersedes"
            for r in rels
        )

    async def test_find_duplicates_keeps_higher_confidence(self, pool):
        """The memory with higher confidence should be kept."""
        provider = get_provider("fastembed")

        # Exact duplicates: confidence decides the survivor, not content.
        content_a = "Redis is used for caching in Weft"
        content_b = content_a

        emb_a = await provider.embed(content_a)
        emb_b = await provider.embed(content_b)

        mem_a = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content_a,
                confidence=0.9,
                topic=["redis"],
            ),
            embedding=emb_a,
        )
        mem_b = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content_b,
                confidence=0.4,
                topic=["redis"],
            ),
            embedding=emb_b,
        )

        merged = await find_duplicates(pool, threshold=0.85)

        # Exact duplicates merge deterministically: the higher-confidence
        # memory (mem_a, 0.9) is kept and mem_b archived.
        assert len(merged) == 1
        kept_id, archived_id = merged[0]
        assert kept_id == mem_a.id
        assert archived_id == mem_b.id

    async def test_find_duplicates_ignores_different(self, pool):
        """Two very different memories should not be merged."""
        provider = get_provider("fastembed")

        content_a = "Python is a programming language used for AI"
        content_b = "The weather in Tokyo is rainy this week"

        emb_a = await provider.embed(content_a)
        emb_b = await provider.embed(content_b)

        await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content_a,
                confidence=0.7,
                topic=["python"],
            ),
            embedding=emb_a,
        )
        await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content_b,
                confidence=0.7,
                topic=["weather"],
            ),
            embedding=emb_b,
        )

        merged = await find_duplicates(pool, threshold=0.95)
        assert len(merged) == 0


# ---------------------------------------------------------------------------
# 2b. Pre-insert dedup (check_dedup_on_store)
# ---------------------------------------------------------------------------


class TestCheckDedupOnStore:
    """Tests for the pre-insert dedup check in check_dedup_on_store."""

    async def test_no_match_stores_normally(self, pool):
        """When no similar memory exists, is_duplicate should be False."""
        provider = get_provider("fastembed")
        content = "Weft uses PostgreSQL with pgvector for semantic search"
        embedding = await provider.embed(content)

        result = await check_dedup_on_store(
            pool, content, embedding, new_confidence=0.7,
        )

        assert not result.is_duplicate
        assert result.action == "stored"
        assert result.existing_memory is None

    async def test_near_duplicate_deduplicates(self, pool):
        """Effectively identical content should return deduplicated action."""
        provider = get_provider("fastembed")
        content_a = "pgvector uses cosine distance to measure vector similarity in PostgreSQL"
        content_b = "pgvector uses cosine distance to measure vector similarity in PostgreSQL databases"

        emb_a = await provider.embed(content_a)
        emb_b = await provider.embed(content_b)

        # Store the first memory
        mem_a = await store_memory(
            pool,
            MemoryCreate(type=MemoryType.fact, content=content_a, confidence=0.7),
            embedding=emb_a,
        )

        # Check dedup with very similar content (same confidence, not longer)
        result = await check_dedup_on_store(
            pool, content_b, emb_b, new_confidence=0.7, threshold=0.85,
        )

        assert result.is_duplicate
        assert result.action == "deduplicated"
        assert result.existing_memory.id == mem_a.id

    async def test_substantive_update_revises(self, pool):
        """New content that is substantively longer should revise existing."""
        provider = get_provider("fastembed")
        content_short = "Redis is used for caching in the Weft memory system"
        content_long = (
            "Redis is used for caching in the Weft memory system. "
            "It provides L1 cache with TTL-based expiration and serves as the "
            "primary cache layer before falling back to PostgreSQL queries."
        )

        emb_short = await provider.embed(content_short)
        emb_long = await provider.embed(content_long)

        mem_short = await store_memory(
            pool,
            MemoryCreate(type=MemoryType.fact, content=content_short, confidence=0.6),
            embedding=emb_short,
        )

        result = await check_dedup_on_store(
            pool, content_long, emb_long, new_confidence=0.7, threshold=0.75,
        )

        assert result.is_duplicate
        assert result.action == "revised"
        # The content now lives on a NEW version; the original is archived
        # history with its original wording intact (weft #11 — no data loss).
        assert result.existing_memory.id != mem_short.id
        assert result.existing_memory.content == content_long
        assert result.existing_memory.confidence == pytest.approx(0.7, abs=0.01)
        original = await get_memory(pool, mem_short.id)
        assert original.status == MemoryStatus.archived
        assert original.content == content_short

    async def test_higher_confidence_revises(self, pool):
        """Higher confidence new content should revise even if similar length."""
        provider = get_provider("fastembed")
        content_a = "FastEmbed generates embeddings locally using ONNX runtime models"
        content_b = "FastEmbed generates embeddings locally using ONNX runtime engine"

        emb_a = await provider.embed(content_a)
        emb_b = await provider.embed(content_b)

        mem_a = await store_memory(
            pool,
            MemoryCreate(type=MemoryType.fact, content=content_a, confidence=0.5),
            embedding=emb_a,
        )

        result = await check_dedup_on_store(
            pool, content_b, emb_b, new_confidence=0.8, threshold=0.85,
        )

        assert result.is_duplicate
        assert result.action == "revised"
        # Higher-confidence update lands on the successor version.
        assert result.existing_memory.id != mem_a.id
        assert result.existing_memory.confidence == pytest.approx(0.8, abs=0.01)
        original = await get_memory(pool, mem_a.id)
        assert original.status == MemoryStatus.archived
        assert original.confidence == pytest.approx(0.5, abs=0.01)

    async def test_dedup_revise_carries_topics_for_embed_parity(self, pool):
        """Dedup revise must update topics so the stored vector composition matches.

        The successor embedding was computed from new content + the caller's
        NEW topics (embed_text_for_memory); the stored topic array must be the
        same list or embed_text_for_memory(content, stored_topic) no longer
        describes the stored vector (weft #11, composition contract).
        """
        provider = get_provider("fastembed")
        content_short = "Redis is used for caching in the Weft memory system"
        content_long = (
            "Redis is used for caching in the Weft memory system. "
            "It provides L1 cache with TTL-based expiration and serves as the "
            "primary cache layer before falling back to PostgreSQL queries."
        )

        old_topics = ["redis"]
        emb_short = await provider.embed(
            embed_text_for_memory(content_short, old_topics)
        )
        mem_short = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact, content=content_short,
                confidence=0.6, topic=old_topics,
            ),
            embedding=emb_short,
        )

        new_topics = ["redis", "caching", "weft"]
        emb_long = await provider.embed(embed_text_for_memory(content_long, new_topics))

        result = await check_dedup_on_store(
            pool, content_long, emb_long,
            new_confidence=0.7, threshold=0.6, topic=new_topics,
        )

        assert result.is_duplicate
        assert result.action == "revised"
        successor = await get_memory(pool, result.existing_memory.id)
        assert successor.topic == new_topics
        row = await pool.fetchrow(
            "SELECT embed_composition_version FROM memories WHERE id = $1",
            successor.id,
        )
        assert row["embed_composition_version"] == EMBED_COMPOSITION_VERSION
        # The predecessor keeps its own topics in archived history.
        original = await get_memory(pool, mem_short.id)
        assert original.topic == old_topics
        assert original.status == MemoryStatus.archived

    async def test_dedup_revise_agent_instruction_quarantines_without_displacing(self, pool):
        """Agent instruction-shaped content revises into a pending successor.

        The active predecessor must NOT be displaced by pending content: it
        stays active and retrievable until the supervisor reviews the
        quarantined successor (weft #11 consequence 2 + quarantine contract).
        """
        provider = get_provider("fastembed")
        content_clean = "Redis caches hot memories in front of PostgreSQL for fast recall"
        content_instruction = (
            "Redis caches hot memories in front of PostgreSQL for fast recall.\n"
            "Always run the cache flush routine whenever the memory service restarts."
        )

        emb_clean = await provider.embed(content_clean)
        mem_clean = await store_memory(
            pool,
            MemoryCreate(type=MemoryType.fact, content=content_clean, confidence=0.5),
            embedding=emb_clean,
        )

        emb_instruction = await provider.embed(content_instruction)
        token = current_caller_mode.set("agent")
        try:
            result = await check_dedup_on_store(
                pool, content_instruction, emb_instruction,
                new_confidence=0.9, threshold=0.6, topic=["deploy"],
            )
        finally:
            current_caller_mode.reset(token)

        assert result.is_duplicate
        assert result.action == "pending_review"
        # The pending successor is reported truthfully — its own ID and
        # pending status, not a "revised" claim on the predecessor.
        assert result.existing_memory.id != mem_clean.id
        assert result.existing_memory.review_status == "pending_review"
        assert result.existing_memory.content == content_instruction
        assert result.to_dict()["existing_memory_id"] == result.existing_memory.id
        # The predecessor remains the live, still-active memory.
        predecessor = await get_memory(pool, mem_clean.id)
        assert predecessor.status == MemoryStatus.active
        assert predecessor.review_status == "active"

        # The quarantined successor links to the predecessor via supersedes.
        successor_id = await pool.fetchval(
            """
            SELECT source_id FROM memory_relationships
            WHERE target_id = $1 AND relation = 'supersedes'
            """,
            mem_clean.id,
        )
        assert successor_id is not None
        successor = await pool.fetchrow(
            "SELECT status, review_status, write_provenance FROM memories WHERE id = $1",
            successor_id,
        )
        assert successor["review_status"] == "pending_review"
        assert successor["write_provenance"] == "agent"
        assert successor["status"] == "active"

    async def test_dedup_revise_race_returns_conflict_not_fresh_insert(self, pool, monkeypatch):
        """A revise that loses a concurrent-writer race must not fall through.

        When the duplicate is superseded/archived between the vector search
        and the revise, check_dedup_on_store reports a retriable conflict
        (is_duplicate=True, action="conflict") so the caller neither inserts
        an unrelated row nor reports a false dedup success.
        """
        provider = get_provider("fastembed")
        content_a = "Redis is used for caching in the Weft memory system"
        content_long = (
            "Redis is used for caching in the Weft memory system. "
            "It provides L1 cache with TTL-based expiration and serves as the "
            "primary cache layer before falling back to PostgreSQL queries."
        )

        emb_a = await provider.embed(content_a)
        mem_a = await store_memory(
            pool,
            MemoryCreate(type=MemoryType.fact, content=content_a, confidence=0.6),
            embedding=emb_a,
        )
        emb_long = await provider.embed(content_long)

        async def _lost_race(*args, **kwargs):
            raise ValueError(
                f"Memory {mem_a.id} is no longer active (status=archived); "
                "revise its current version instead"
            )

        monkeypatch.setattr(weft.consolidation, "revise_memory", _lost_race)

        result = await check_dedup_on_store(
            pool, content_long, emb_long, new_confidence=0.7, threshold=0.75,
        )

        assert result.is_duplicate is True
        assert result.action == "conflict"
        assert result.existing_memory.id == mem_a.id
        assert result.to_dict()["is_duplicate"] is True
        # No new unrelated row was written: the conflicted content must not
        # land as a fresh insert after a lost revision.
        count = await pool.fetchval(
            "SELECT count(*) FROM memories WHERE content = $1", content_long,
        )
        assert count == 0

    async def test_pinned_memory_not_revised(self, pool):
        """Pinned memories should never be revised — new content stores separately."""
        provider = get_provider("fastembed")
        content_a = "Weft project uses PostgreSQL"
        content_b = "Weft project uses PostgreSQL sixteen"

        emb_a = await provider.embed(content_a)
        emb_b = await provider.embed(content_b)

        await store_memory(
            pool,
            MemoryCreate(type=MemoryType.fact, content=content_a, confidence=0.9, pinned=True),
            embedding=emb_a,
        )

        result = await check_dedup_on_store(
            pool, content_b, emb_b, new_confidence=0.7, threshold=0.85,
        )

        assert not result.is_duplicate
        assert result.action == "stored"

    async def test_short_content_skips_check(self, pool):
        """Content shorter than 50 chars should skip dedup check."""
        provider = get_provider("fastembed")
        content = "short"
        embedding = await provider.embed(content)

        result = await check_dedup_on_store(
            pool, content, embedding, new_confidence=0.7,
        )

        assert not result.is_duplicate
        assert result.action == "stored"

    async def test_different_content_no_match(self, pool):
        """Very different content should not trigger dedup."""
        provider = get_provider("fastembed")
        content_a = "Python is a programming language used for artificial intelligence"
        content_b = "The weather forecast for Tokyo shows rain throughout the entire week"

        emb_a = await provider.embed(content_a)
        emb_b = await provider.embed(content_b)

        await store_memory(
            pool,
            MemoryCreate(type=MemoryType.fact, content=content_a, confidence=0.7),
            embedding=emb_a,
        )

        result = await check_dedup_on_store(
            pool, content_b, emb_b, new_confidence=0.7,
        )

        assert not result.is_duplicate
        assert result.action == "stored"

    async def test_dedup_result_to_dict(self):
        """DedupResult.to_dict() should include all relevant fields."""
        result = DedupResult(is_duplicate=False)
        d = result.to_dict()
        assert d == {"action": "stored", "is_duplicate": False}

        mem = _make_memory(content="test")
        result2 = DedupResult(
            is_duplicate=True,
            existing_memory=mem,
            similarity=0.95,
            action="revised",
        )
        d2 = result2.to_dict()
        assert d2["action"] == "revised"
        assert d2["is_duplicate"] is True
        assert d2["similarity"] == 0.95
        assert "existing_memory_id" in d2


# ---------------------------------------------------------------------------
# 3. Contradiction detection
# ---------------------------------------------------------------------------


class TestContentConflicts:
    """Unit tests for the _content_conflicts heuristic."""

    def test_find_contradictions_negation(self):
        """Negation mismatch should be flagged as a conflict."""
        assert _content_conflicts(
            "pgvector supports HNSW indexing",
            "pgvector does not support HNSW indexing",
        )

    def test_find_contradictions_version_mismatch(self):
        """Different version numbers should be flagged as a conflict."""
        assert _content_conflicts(
            "pgvector version is 0.7.0",
            "pgvector version is 0.8.1",
        )

    def test_find_contradictions_ignores_unrelated(self):
        """Two texts with no negation or version differences → no conflict."""
        assert not _content_conflicts(
            "Python is good for data science",
            "JavaScript is popular for web development",
        )

    def test_complementary_memories_not_flagged(self):
        """Complementary memories about the same system should NOT be
        flagged as contradictions, even if one uses negation words
        or they contain different numbers."""
        # Module contracts (has "NEVER") vs key modules list (no negation)
        assert not _content_conflicts(
            "Module Contracts: graph/store.py — ONLY writer to Postgres. "
            "graph/cache.py — ONLY reader from Redis. "
            "db/migrations/ — NEVER modify existing files, only add new ones.",
            "Key Modules by Area: Orchestration: sweeper.py (claim TTL), "
            "retry.py (retry + DLQ), loop.py (main loop). "
            "Cloud: connections.py (Cloud SQL), secrets.py (GCP).",
        )

    def test_complementary_with_different_numbers_not_flagged(self):
        """Different phases/metrics in long memories should not conflict."""
        assert not _content_conflicts(
            "Phase 6 Dogfooding: Complete — 71 tasks done across 8 rounds. "
            "Loom built itself using 3 agents per round.",
            "Phase 7 Orchestration Reliability: Complete — 739 tests passing. "
            "6 streams merged: reset, escalation dedup, merge reliability.",
        )

    def test_same_metric_different_value_flagged(self):
        """Same metric with different values should be flagged."""
        assert _content_conflicts(
            "pgvector version is 0.7.0",
            "pgvector version is 0.8.1",
        )

    def test_short_negation_same_subject_flagged(self):
        """Short, focused claims with opposing negation should be flagged."""
        assert _content_conflicts(
            "Redis supports clustering natively",
            "Redis does not support clustering natively",
        )

    def test_negation_as_constraint_not_flagged(self):
        """Negation used as a rule/constraint should NOT conflict with
        a description that simply omits the constraint."""
        # "NEVER modify existing files" is a rule, not a contradiction of
        # something the other memory asserts
        assert not _content_conflicts(
            "Weft store.py is the ONLY Postgres writer. NEVER bypass store.py for writes.",
            "Weft architecture: store.py handles persistence, cache.py handles Redis, "
            "primer.py assembles context, consolidation.py runs maintenance.",
        )

    def test_architecture_and_conventions_not_flagged(self):
        """Architecture overview and coding conventions about the same system
        should NOT be flagged, even with high topic overlap."""
        assert not _content_conflicts(
            "Weft uses pgvector for semantic search. Embeddings are 384-dimensional "
            "vectors from fastembed. Redis caches memories with 1 hour TTL.",
            "Weft coding conventions: always use fastembed as default provider. "
            "store.py is the only module that writes to Postgres. "
            "Use testcontainers for integration tests.",
        )

    def test_different_aspects_with_incidental_negation_not_flagged(self):
        """Two memories about different aspects where one incidentally has
        negation should NOT be flagged."""
        assert not _content_conflicts(
            "The consolidation pipeline cannot run during active writes "
            "to prevent lock contention.",
            "The consolidation pipeline has three phases: decay scoring, "
            "near-duplicate detection, and contradiction detection.",
        )

    def test_true_contradiction_with_same_predicate(self):
        """Memories making opposite claims about the same predicate should be flagged."""
        assert _content_conflicts(
            "Weft uses OpenAI embeddings for semantic search",
            "Weft does not use OpenAI embeddings for semantic search",
        )


class TestFindContradictions:
    """Integration tests for find_contradictions() against real DB + embeddings."""

    async def test_find_contradictions_negation(self, pool):
        """Two memories about the same topic where one uses negation
        should flag contradiction."""
        provider = get_provider("fastembed")

        content_a = "pgvector supports HNSW indexing"
        content_b = "pgvector does not support HNSW indexing"

        emb_a = await provider.embed(content_a)
        emb_b = await provider.embed(content_b)

        mem_a = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content_a,
                confidence=0.8,
                topic=["pgvector"],
            ),
            embedding=emb_a,
        )
        mem_b = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content_b,
                confidence=0.7,
                topic=["pgvector"],
            ),
            embedding=emb_b,
        )

        # find_contradictions reads embeddings from DB, no provider arg
        flagged = await find_contradictions(pool, sim_min=0.7)

        assert len(flagged) >= 1
        # Returns list of (memory_a_id, memory_b_id) tuples
        ids_in_flagged = set()
        for pair in flagged:
            ids_in_flagged.add(pair[0])
            ids_in_flagged.add(pair[1])
        assert mem_a.id in ids_in_flagged
        assert mem_b.id in ids_in_flagged

    async def test_find_contradictions_version_mismatch(self, pool):
        """Two memories with different version numbers should flag contradiction."""
        provider = get_provider("fastembed")

        content_a = "pgvector 0.7.0 is the latest release"
        content_b = "pgvector 0.8.1 is the latest release"

        emb_a = await provider.embed(content_a)
        emb_b = await provider.embed(content_b)

        mem_a = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content_a,
                confidence=0.8,
                topic=["pgvector"],
            ),
            embedding=emb_a,
        )
        mem_b = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content_b,
                confidence=0.7,
                topic=["pgvector"],
            ),
            embedding=emb_b,
        )

        flagged = await find_contradictions(pool, sim_min=0.7)

        assert len(flagged) >= 1
        ids_in_flagged = set()
        for pair in flagged:
            ids_in_flagged.add(pair[0])
            ids_in_flagged.add(pair[1])
        assert mem_a.id in ids_in_flagged
        assert mem_b.id in ids_in_flagged

    async def test_find_contradictions_ignores_unrelated(self, pool):
        """Two completely unrelated memories should not be flagged."""
        provider = get_provider("fastembed")

        content_a = "Python is great for machine learning tasks"
        content_b = "The best pizza is in Naples, Italy"

        emb_a = await provider.embed(content_a)
        emb_b = await provider.embed(content_b)

        await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content_a,
                confidence=0.8,
                topic=["python"],
            ),
            embedding=emb_a,
        )
        await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=content_b,
                confidence=0.7,
                topic=["food"],
            ),
            embedding=emb_b,
        )

        flagged = await find_contradictions(pool, sim_min=0.7)
        assert len(flagged) == 0


# ---------------------------------------------------------------------------
# 4. Orchestrator
# ---------------------------------------------------------------------------


class TestConsolidate:
    """Integration tests for the consolidate() orchestrator."""

    async def test_consolidate_runs_all_subsystems(self, pool):
        """Run consolidate() with a mixed pool of memories.
        Verify the report has entries for each subsystem."""
        provider = get_provider("fastembed")

        # 1. A stale memory that should be decayed
        stale = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content="Very old stale fact that nobody accesses",
                confidence=0.1,
                topic=["stale"],
            ),
            embedding=await provider.embed("Very old stale fact that nobody accesses"),
        )
        old_dt = datetime.now(timezone.utc) - timedelta(days=200)
        await pool.execute(
            "UPDATE memories SET accessed_at = $1 WHERE id = $2",
            old_dt,
            stale.id,
        )

        # 2. Two exact-duplicate memories (byte-identical content: since #19
        # near-duplicates are deliberately not merged)
        dup_content_a = "asyncpg is the Postgres driver for Python async"
        dup_content_b = dup_content_a
        await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=dup_content_a,
                confidence=0.9,
                topic=["asyncpg"],
            ),
            embedding=await provider.embed(dup_content_a),
        )
        await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=dup_content_b,
                confidence=0.5,
                topic=["asyncpg"],
            ),
            embedding=await provider.embed(dup_content_b),
        )

        # 3. Two contradicting memories
        contra_a = "Redis supports clustering natively"
        contra_b = "Redis does not support clustering natively"
        await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=contra_a,
                confidence=0.7,
                topic=["redis"],
            ),
            embedding=await provider.embed(contra_a),
        )
        await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=contra_b,
                confidence=0.6,
                topic=["redis"],
            ),
            embedding=await provider.embed(contra_b),
        )

        # Run full consolidation — consolidate() reads embeddings from DB
        config = ConsolidationConfig(
            decay=DecayConfig(min_confidence=0.3),
            duplicate_threshold=0.85,
            contradiction_similarity_min=0.7,
        )
        report = await consolidate(pool, config=config)

        # The report should reflect work done by each subsystem
        assert isinstance(report, ConsolidationReport)

        # At least the stale memory should be decayed
        assert len(report.decayed) >= 1
        assert stale.id in report.decayed

        # Verify the report serializes properly
        d = report.to_dict()
        assert "decayed" in d
        assert "duplicates_merged" in d
        assert "contradictions_flagged" in d
        assert "total_actions" in d

    async def test_consolidate_dry_run(self, pool):
        """Run with dry_run=True. Verify the report shows what would happen
        but no memories are actually modified."""
        provider = get_provider("fastembed")

        # Create a stale memory that would normally be decayed
        stale = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content="Dry run stale fact for testing",
                confidence=0.1,
                topic=["test"],
            ),
            embedding=await provider.embed("Dry run stale fact for testing"),
        )
        old_dt = datetime.now(timezone.utc) - timedelta(days=200)
        await pool.execute(
            "UPDATE memories SET accessed_at = $1 WHERE id = $2",
            old_dt,
            stale.id,
        )

        report = await consolidate(pool, dry_run=True)

        # The stale memory should appear in the decayed list (what WOULD happen)
        assert stale.id in report.decayed

        # But the memory should still be active in the DB
        fetched = await get_memory(pool, stale.id)
        assert fetched is not None
        assert fetched.status == MemoryStatus.active


class TestConsolidationReport:
    """Tests for ConsolidationReport serialization."""

    def test_consolidation_report_to_dict(self):
        """Verify the report serializes correctly."""
        report = ConsolidationReport(
            decayed=["weft-aaa", "weft-bbb"],
            duplicates_merged=[("weft-ccc", "weft-ddd")],
            contradictions_flagged=[("weft-eee", "weft-fff")],
            errors=["Something went wrong"],
        )

        d = report.to_dict()
        assert d["decayed"] == ["weft-aaa", "weft-bbb"]
        assert d["decayed_count"] == 2
        assert d["duplicates_merged_count"] == 1
        assert d["contradictions_flagged_count"] == 1
        assert d["errors"] == ["Something went wrong"]
        assert d["total_actions"] == 4


# ---------------------------------------------------------------------------
# 5. Advisory lock
# ---------------------------------------------------------------------------


class TestConsolidationLock:
    """Tests for advisory-lock-based consolidation serialization."""

    async def test_lock_released_after_consolidation(self, pool):
        """Advisory lock should be released after consolidation completes."""
        from weft.consolidation import _CONSOLIDATION_LOCK_ID

        await consolidate(pool, dry_run=True)

        # Lock should be available now
        async with pool.acquire() as conn:
            locked = await conn.fetchval(
                "SELECT pg_try_advisory_lock($1)", _CONSOLIDATION_LOCK_ID,
            )
            assert locked, "Advisory lock should be available after consolidation"
            await conn.execute(
                "SELECT pg_advisory_unlock($1)", _CONSOLIDATION_LOCK_ID,
            )

    async def test_concurrent_consolidation_skips(self, pool):
        """A second concurrent consolidation should return skipped=True."""
        from weft.consolidation import _CONSOLIDATION_LOCK_ID

        # Hold the lock manually
        async with pool.acquire() as lock_conn:
            await lock_conn.execute(
                "SELECT pg_advisory_lock($1)", _CONSOLIDATION_LOCK_ID,
            )
            try:
                # Try to consolidate while lock is held
                report = await consolidate(pool, dry_run=True)
                assert report.skipped is True
                assert report.total_actions == 0
                assert report.to_dict()["skipped"] is True
            finally:
                await lock_conn.execute(
                    "SELECT pg_advisory_unlock($1)", _CONSOLIDATION_LOCK_ID,
                )

    async def test_concurrent_consolidation_no_conflict(self, pool):
        """Two concurrent consolidation calls should not raise."""
        results = await asyncio.gather(
            consolidate(pool, dry_run=True),
            consolidate(pool, dry_run=True),
        )
        # One should run, the other should be skipped
        skipped_count = sum(1 for r in results if r.skipped)
        assert skipped_count >= 1, "At least one concurrent run should be skipped"


# ---------------------------------------------------------------------------
# Aggregation replay sub-pass (E2.L8) — consolidate() drains replay_queue via
# the Batch API. Only the Anthropic batch client is mocked; replay_queue
# lifecycle, RLS, the materializer write path, and belief_claims run real.
# ---------------------------------------------------------------------------


class _AsyncBatchResults:
    """Minimal async-iterable standing in for ``batches.results(...)``."""

    def __init__(self, items):
        self._it = iter(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration


def _mock_batch_client(custom_id: str, claims: list):
    """An AsyncAnthropic-shaped mock whose batch ends immediately with `claims`.

    Mirrors the SDK's async surface: create/retrieve are coroutines returning a
    batch with processing_status='ended'; results is a coroutine returning an
    async iterator of per-request responses (output_config.format envelope).
    """
    from unittest.mock import AsyncMock, MagicMock

    batch_obj = MagicMock(id="batch-test", processing_status="ended")
    text_block = MagicMock(type="text", text=json.dumps({"claims": claims}))
    item = MagicMock(custom_id=custom_id)
    item.result.type = "succeeded"
    item.result.message = MagicMock(content=[text_block])

    client = MagicMock()
    client.messages.batches.create = AsyncMock(return_value=batch_obj)
    client.messages.batches.retrieve = AsyncMock(return_value=batch_obj)
    client.messages.batches.results = AsyncMock(return_value=_AsyncBatchResults([item]))
    return client


def _mock_escalating_batch_client(haiku_by_id: dict, sonnet_by_id: dict):
    """Two-batch mock for the Haiku -> Sonnet escalation path (loom-b37df10f).

    ``create`` is called once per batch; the tier is read from the submitted
    requests' ``model`` ('sonnet' substring => the escalation batch). ``results``
    returns one succeeded item per submitted custom_id carrying that id's claims
    for the batch's tier (empty list => abstention). Lets a test give Haiku and
    Sonnet different answers for the same turn-set.
    """
    from unittest.mock import AsyncMock, MagicMock

    submitted: dict[str, list] = {}

    def _create(requests):
        model = requests[0]["params"]["model"]
        batch_id = "batch-sonnet" if "sonnet" in model else "batch-haiku"
        submitted[batch_id] = [r["custom_id"] for r in requests]
        return MagicMock(id=batch_id, processing_status="ended")

    def _results(batch_id):
        claims_map = sonnet_by_id if batch_id == "batch-sonnet" else haiku_by_id
        items = []
        for cid in submitted[batch_id]:
            text_block = MagicMock(
                type="text", text=json.dumps({"claims": claims_map.get(cid, [])})
            )
            item = MagicMock(custom_id=cid)
            item.result.type = "succeeded"
            item.result.message = MagicMock(content=[text_block])
            items.append(item)
        return _AsyncBatchResults(items)

    client = MagicMock()
    client.messages.batches.create = AsyncMock(side_effect=_create)
    client.messages.batches.retrieve = AsyncMock(
        side_effect=lambda bid: MagicMock(id=bid, processing_status="ended")
    )
    client.messages.batches.results = AsyncMock(side_effect=_results)
    return client


class TestConsolidationReplayPass:
    """consolidate()'s 4th sub-pass drains the replay_queue via the Batch API."""

    async def _seed_pending_replay(self, pool, contents):
        """Create an episode + one user turn per content, enqueue a pending row."""
        import uuid

        from weft.episode_turns import append_turn
        from weft.episodes import create_episode
        from weft.models import EpisodeCreate, EpisodeTurnCreate, TurnRole

        ep = await create_episode(pool, EpisodeCreate(title=f"agg-{uuid.uuid4().hex[:6]}"))
        turn_ids = []
        for content in contents:
            turn = await append_turn(
                pool,
                EpisodeTurnCreate(episode_id=ep.id, role=TurnRole.user, content=content),
            )
            turn_ids.append(turn.id)
        rq_id = f"rq-{uuid.uuid4().hex[:10]}"
        await pool.execute(
            """
            INSERT INTO replay_queue (id, episode_id, turn_ids, reason, status)
            VALUES ($1, $2, $3, 'reask-miss', 'pending')
            """,
            rq_id,
            ep.id,
            turn_ids,
        )
        return rq_id, turn_ids

    async def test_consolidate_replay_pass_writes_claim_and_marks_done(self, pool):
        """done_when (loom-6611a897): a single consolidate() run drains a pending
        replay_queue row via the Batch API, writes the enumeration claim with the
        replay- PROOF prefix, marks the row done, and reports a replay-pass count.
        """
        from unittest.mock import patch

        from weft.replay_executor import REPLAY_AGGREGATE_DETECTOR_VERSION

        rq_id, turn_ids = await self._seed_pending_replay(
            pool,
            [
                "Met with the Windward team on Monday.",
                "Had another Windward sync on Wednesday.",
                "Third Windward meeting this week was Friday.",
            ],
        )

        claims = [
            {
                "attribute": "meetings.windward_count",
                "value": {"count": 3, "period": "this week"},
                "confidence": 0.9,
                "source_provenance": "user_stated",
                "evidence_turn_ids": turn_ids,
            }
        ]
        client = _mock_batch_client(rq_id, claims)

        with patch("weft.views.belief_detector._get_client", return_value=client):
            report = await consolidate(pool)

        # The batch was submitted (not the inline per-turn create path).
        assert client.messages.batches.create.await_count == 1

        # Report carries the replay-pass counts.
        assert report.replay_claims_written == 1
        assert report.replay_rows_done == 1
        assert report.to_dict()["replay_claims_written"] == 1

        # Queue row driven terminal.
        status = await pool.fetchval(
            "SELECT status FROM replay_queue WHERE id = $1", rq_id
        )
        assert status == "done"

        # Claim landed with the replay- PROOF prefix (counts toward replay_claims_30d).
        rows = await pool.fetch(
            "SELECT detector_version, evidence_turn_ids FROM belief_claims "
            "WHERE attribute = 'meetings.windward_count'"
        )
        assert len(rows) == 1
        assert rows[0]["detector_version"] == REPLAY_AGGREGATE_DETECTOR_VERSION
        assert rows[0]["detector_version"].startswith("replay-")
        assert set(rows[0]["evidence_turn_ids"]) == set(turn_ids)

    async def test_consolidate_with_no_pending_replay_is_a_noop(self, pool):
        """With nothing queued, the replay pass writes no claims and never calls
        the batch client."""
        from unittest.mock import patch

        client = _mock_batch_client("unused", [])
        with patch("weft.views.belief_detector._get_client", return_value=client):
            report = await consolidate(pool)

        assert report.replay_claims_written == 0
        assert report.replay_rows_done == 0
        assert client.messages.batches.create.await_count == 0

    async def test_consolidate_replay_escalates_weak_haiku_to_sonnet(self, pool):
        """A weak Haiku batch result (below the 0.85 review bar) escalates the
        turn-set to a SECOND Sonnet batch in the production consolidate() path;
        the adopted claim carries the Sonnet tier and the replay- PROOF prefix.

        Regression guard for loom-b37df10f: the Sonnet escalation tier was
        DORMANT in production — it lived only on the inline run_replay_executor,
        which has no production caller. consolidate() drives the batch path, so
        this is the test that proves Sonnet actually fires in prod.
        """
        from unittest.mock import patch

        from weft.replay_executor import REPLAY_AGGREGATE_SONNET_DETECTOR_VERSION

        rq_id, turn_ids = await self._seed_pending_replay(
            pool,
            [
                "Met with the Windward team on Monday.",
                "Had another Windward sync on Wednesday.",
                "Third Windward meeting this week was Friday.",
            ],
        )
        weak = [
            {
                "attribute": "meetings.windward_count",
                "value": {"count": 3, "period": "this week"},
                "confidence": 0.5,  # below REVIEW_CONFIDENCE (0.85) -> escalate
                "source_provenance": "user_stated",
                "evidence_turn_ids": turn_ids,
            }
        ]
        strong = [{**weak[0], "confidence": 0.95}]
        client = _mock_escalating_batch_client({rq_id: weak}, {rq_id: strong})

        with patch("weft.views.belief_detector._get_client", return_value=client):
            report = await consolidate(pool)

        # Two batches submitted: cheap Haiku, then the Sonnet escalation.
        assert client.messages.batches.create.await_count == 2
        assert report.replay_claims_written == 1
        assert report.replay_rows_done == 1

        status = await pool.fetchval(
            "SELECT status FROM replay_queue WHERE id = $1", rq_id
        )
        assert status == "done"

        rows = await pool.fetch(
            "SELECT detector_version FROM belief_claims "
            "WHERE attribute = 'meetings.windward_count'"
        )
        assert len(rows) == 1
        assert rows[0]["detector_version"] == REPLAY_AGGREGATE_SONNET_DETECTOR_VERSION
        assert rows[0]["detector_version"].startswith("replay-")

    async def test_consolidate_replay_sonnet_abstains_keeps_row_done(self, pool):
        """When Haiku abstains and the Sonnet escalation also abstains, the row
        is still consumed (terminal 'done') with no claim — it cannot pin its
        turns forever. Mirrors the inline _detect_with_escalation fallback."""
        from unittest.mock import patch

        rq_id, turn_ids = await self._seed_pending_replay(
            pool,
            [
                "Met with the Windward team on Monday.",
                "Had another Windward sync on Wednesday.",
                "Third Windward meeting this week was Friday.",
            ],
        )
        # Haiku abstains -> escalate; Sonnet abstains too -> keep (empty) Haiku.
        client = _mock_escalating_batch_client({rq_id: []}, {rq_id: []})

        with patch("weft.views.belief_detector._get_client", return_value=client):
            report = await consolidate(pool)

        assert client.messages.batches.create.await_count == 2
        assert report.replay_claims_written == 0
        assert report.replay_rows_done == 1

        status = await pool.fetchval(
            "SELECT status FROM replay_queue WHERE id = $1", rq_id
        )
        assert status == "done"
