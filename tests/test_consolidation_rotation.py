"""Tests for consolidation scan coverage beyond fixed recent slices
(MennoAf/weft #10).

The decay, duplicate, and contradiction scans previously examined a fixed
newest-first slice (1000/1000/500 rows). With more eligible rows than the
slice, the oldest rows could never be examined. These tests pin the new
behavior:

* decay sweeps the entire eligible population in one call, walking immutable
  (created_at, id) keyset pages under a fixed sweep watermark, so working
  memory stays bounded per chunk and concurrent writes cannot shift rows
  across the page frontier mid-sweep;
* the duplicate and contradiction scans walk a rotating keyset window whose
  position is persisted per owner in weft_metadata, so older rows are
  covered by successive non-dry-run calls and per-call working memory stays
  bounded to the window. Each anchor's similarity search evaluates only its
  nearest neighbors, so anchor coverage is whole-corpus across successive
  calls — the scans do NOT guarantee that every qualifying pair is found;
* dry-run previews the next live window without persisting any progress: it
  neither advances the sweep nor disturbs an apply run's position, and a
  non-dry-run pass advances its window cursor only after completing
  successfully;
* scheduled runs on a raw pool without app.user_id never write relationships
  or archives (COV10-002): the bounded window completes read-only, the
  identity refusal is reported, and only the scheduled scope's scan position
  advances so the sweep does not stall before its later pages.

Windows are monkeypatched to small sizes so a handful of rows can exercise
multi-page sweeps quickly.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import asyncpg
import pytest

import weft.consolidation
from weft.auth import current_user_id
from weft.consolidation import (
    _DECAY_SCAN_WINDOW,
    _DEDUP_SCAN_WINDOW,
    _CONTRADICTION_SCAN_WINDOW,
    _ConsolidationIdentityError,
    _ScanCursor,
    _advance_scan_cursor,
    _fetch_scan_rows,
    _peek_scan_page,
    _scan_cursor_key,
    _scan_scope_id,
    find_contradictions,
    find_duplicates,
    run_decay,
)
from weft.db.connection import _pgvector_codec_init, register_pgvector_codec
from weft.embeddings import get_provider
from weft.models import MemoryCreate, MemoryStatus, MemoryType, RelationType
from weft.store import get_memory, get_relationships, store_memory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _clear_scan_cursors(pool) -> None:
    """Reset all pass cursors so each test starts a fresh sweep."""
    await pool.execute(
        "DELETE FROM weft_metadata WHERE key LIKE 'consolidation_scan_cursor%'"
    )


def _scheduled_dedup_cursor_key() -> str:
    """Cursor key used by these unauthenticated tests (scheduled scope)."""
    return _scan_cursor_key("duplicates", _scan_scope_id(None))


def _scheduled_contradiction_cursor_key() -> str:
    return _scan_cursor_key("contradictions", _scan_scope_id(None))


async def _store_fact(
    pool,
    content: str,
    *,
    confidence: float = 0.7,
    created_at: datetime | None = None,
    updated_at: datetime | None = None,
    accessed_at: datetime | None = None,
    embedding: list[float] | None = None,
):
    """Store one fact memory, optionally backdating scan/decay columns."""
    mem = await store_memory(
        pool,
        MemoryCreate(
            type=MemoryType.fact,
            content=content,
            confidence=confidence,
        ),
        embedding=embedding,
    )
    if created_at is not None:
        await pool.execute(
            "UPDATE memories SET created_at = $1 WHERE id = $2",
            created_at, mem.id,
        )
    if updated_at is not None:
        await pool.execute(
            "UPDATE memories SET updated_at = $1 WHERE id = $2",
            updated_at, mem.id,
        )
    if accessed_at is not None:
        await pool.execute(
            "UPDATE memories SET accessed_at = $1 WHERE id = $2",
            accessed_at, mem.id,
        )
    return mem


async def _set_owner(pool, memory_id: str, user_id: str) -> None:
    """Restamp a memory's owner (tests bypass RLS as the container superuser)."""
    await pool.execute(
        "UPDATE memories SET user_id = $1 WHERE id = $2", user_id, memory_id,
    )


async def _cursor_state(pool, key: str) -> dict:
    row = await pool.fetchrow("SELECT value FROM weft_metadata WHERE key = $1", key)
    if row is None:
        return {}
    value = row["value"]
    if isinstance(value, str):
        value = json.loads(value)
    return dict(value)


def _decay_eligible_fact(pool, content: str, *, minutes_ago: int):
    """Create a fact that run_decay always qualifies: stale + low confidence."""
    old = datetime.now(timezone.utc) - timedelta(days=120)
    staggered = old - timedelta(minutes=minutes_ago)
    return _store_fact(
        pool, content, confidence=0.2, updated_at=staggered, accessed_at=staggered,
    )


def _staggered(*, days_ago: int) -> datetime:
    """Deterministic created_at/updated_at so window membership is stable."""
    return datetime.now(timezone.utc) - timedelta(days=days_ago)


# ---------------------------------------------------------------------------
# 1. Decay full sweep
# ---------------------------------------------------------------------------


class TestDecayFullSweep:
    async def test_decay_sweep_reports_candidates_beyond_any_slice(self, pool, monkeypatch):
        """One run_decay call reports every qualifying candidate across the
        whole population — including rows an old newest-1000 slice would have
        missed — by walking multiple bounded (created_at, id) pages."""
        monkeypatch.setattr(weft.consolidation, "_DECAY_SCAN_WINDOW", 4)
        await _clear_scan_cursors(pool)

        eligible = []
        for i in range(6):
            mem = await _decay_eligible_fact(pool, f"Stale fact number {i}", minutes_ago=i)
            eligible.append(mem.id)
        fresh = []
        for i in range(3):
            fresh.append((await _store_fact(
                pool, f"Fresh high-confidence fact {i}", confidence=0.9,
            )).id)

        reported = await run_decay(pool)
        # 6 eligible rows with a page size of 4: one call walked more than
        # one page and still reported every candidate exactly once.
        assert sorted(reported) == sorted(eligible)
        assert not set(fresh) & set(reported)

    async def test_decay_small_corpus_reports_all_rows(self, pool):
        """Below the page size the sweep is a single page — the pre-change
        behavior for small corpora is unchanged."""
        await _clear_scan_cursors(pool)
        assert _DECAY_SCAN_WINDOW >= 1000  # default page size unchanged

        created = []
        for i in range(3):
            mem = await _decay_eligible_fact(pool, f"Stale note {i}", minutes_ago=i)
            created.append(mem.id)

        reported = await run_decay(pool)
        assert set(created) <= set(reported)

    async def test_decay_sweep_watermark_excludes_rows_created_after_it(self, pool):
        """The sweep's fixed created_at watermark makes each sweep finite:
        rows written after the watermark are invisible to it and wait for the
        next sweep instead of letting the keyset walk chase new writes."""
        await _clear_scan_cursors(pool)
        created = []
        for i in range(2):
            mem = await _store_fact(pool, f"Watermark fact {i}")
            created.append(mem.id)

        past = datetime.now(timezone.utc) - timedelta(minutes=1)
        rows = await _fetch_scan_rows(
            pool, cursor=None, limit=10, high_bound=past,
        )
        assert rows == []  # every row was created after the watermark

        future = datetime.now(timezone.utc) + timedelta(minutes=1)
        rows = await _fetch_scan_rows(
            pool, cursor=None, limit=10, high_bound=future,
        )
        assert {row["id"] for row in rows} == set(created)

    async def test_decay_review_gate_preserved_at_scale(self, pool, monkeypatch):
        """The review-only default is unchanged across the full sweep: status
        transitions only happen under the explicit apply=True operator gate."""
        monkeypatch.setattr(weft.consolidation, "_DECAY_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)

        mem = await _decay_eligible_fact(pool, "Stale under review gate", minutes_ago=0)

        reported = await run_decay(pool)
        assert mem.id in reported
        fetched = await get_memory(pool, mem.id)
        assert fetched.status == MemoryStatus.active

    async def test_decay_apply_archives_exactly_qualifying_rows(self, pool, monkeypatch):
        """apply=True completes the same bounded sweep in one call: every
        qualifying row transitions (including older ones the fixed slice used
        to miss) and nothing else is touched."""
        monkeypatch.setattr(weft.consolidation, "_DECAY_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)

        eligible = []
        for i in range(5):
            mem = await _decay_eligible_fact(pool, f"Apply sweep fact {i}", minutes_ago=i)
            eligible.append(mem.id)
        fresh = []
        for i in range(2):
            fresh.append((await _store_fact(
                pool, f"Fresh keeper fact {i}", confidence=0.9,
            )).id)

        applied = await run_decay(pool, apply=True)
        assert sorted(applied) == sorted(eligible)
        for memory_id in eligible:
            fetched = await get_memory(pool, memory_id)
            assert fetched.status == MemoryStatus.decayed
        for memory_id in fresh:
            fetched = await get_memory(pool, memory_id)
            assert fetched.status == MemoryStatus.active


# ---------------------------------------------------------------------------
# 2. Duplicate scan: preview then apply, rotation and pair coverage
# ---------------------------------------------------------------------------


class TestDuplicatesPreviewThenApply:
    async def test_dry_run_previews_window_without_writing_progress(
        self, pool, monkeypatch,
    ):
        """dry_run previews the next live window and persists nothing: the
        cursor key stays absent, statuses are untouched, and repeating the
        preview returns the same window."""
        monkeypatch.setattr(weft.consolidation, "_DEDUP_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")
        dup_a_content = "Redis is used for caching in Weft"
        # Byte-identical content since #19: only exact duplicates merge.
        dup_b_content = dup_a_content
        emb_a = await provider.embed(dup_a_content)
        emb_b = await provider.embed(dup_b_content)
        cursor_key = _scheduled_dedup_cursor_key()

        await _store_fact(
            pool, "The Eiffel Tower stands in Paris France",
            created_at=_staggered(days_ago=4), updated_at=_staggered(days_ago=4),
        )
        await _store_fact(
            pool, "Kubernetes orchestrates containerized workloads",
            created_at=_staggered(days_ago=3), updated_at=_staggered(days_ago=3),
        )
        dup_b = await _store_fact(
            pool, dup_b_content, confidence=0.5,
            created_at=_staggered(days_ago=2), updated_at=_staggered(days_ago=2),
            embedding=emb_b,
        )
        dup_a = await _store_fact(
            pool, dup_a_content, confidence=0.8,
            created_at=_staggered(days_ago=1), updated_at=_staggered(days_ago=1),
            embedding=emb_a,
        )

        first = await find_duplicates(pool, threshold=0.85, dry_run=True)
        assert first == []  # window 1 holds only the two unrelated fillers
        assert await _cursor_state(pool, cursor_key) == {}

        second = await find_duplicates(pool, threshold=0.85, dry_run=True)
        assert second == []  # same window: the preview did not advance
        assert await _cursor_state(pool, cursor_key) == {}
        for memory_id in (dup_a.id, dup_b.id):
            fetched = await get_memory(pool, memory_id)
            assert fetched.status == MemoryStatus.active

    async def test_preview_then_apply_advances_only_on_successful_pass(
        self, pool, monkeypatch,
    ):
        """The full contract: apply advances the cursor after completing;
        a following dry-run previews the very next live window (reporting
        the pair it would merge) while still writing nothing; the second
        apply then actually merges."""
        monkeypatch.setattr(weft.consolidation, "_DEDUP_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")
        dup_a_content = "Redis is used for caching in Weft"
        # Byte-identical content since #19: only exact duplicates merge.
        dup_b_content = dup_a_content
        emb_a = await provider.embed(dup_a_content)
        emb_b = await provider.embed(dup_b_content)
        cursor_key = _scheduled_dedup_cursor_key()

        f1 = await _store_fact(
            pool, "The Eiffel Tower stands in Paris France",
            created_at=_staggered(days_ago=4), updated_at=_staggered(days_ago=4),
        )
        f2 = await _store_fact(
            pool, "Kubernetes orchestrates containerized workloads",
            created_at=_staggered(days_ago=3), updated_at=_staggered(days_ago=3),
        )
        dup_b = await _store_fact(
            pool, dup_b_content, confidence=0.5,
            created_at=_staggered(days_ago=2), updated_at=_staggered(days_ago=2),
            embedding=emb_b,
        )
        dup_a = await _store_fact(
            pool, dup_a_content, confidence=0.8,
            created_at=_staggered(days_ago=1), updated_at=_staggered(days_ago=1),
            embedding=emb_a,
        )

        # Apply #1: window 1 (fillers only) — nothing merges, but the
        # completed pass records its sweep position.
        first = await find_duplicates(pool, threshold=0.85)
        assert first == []
        state = await _cursor_state(pool, cursor_key)
        assert state.get("after_id") == f2.id
        assert "after_created_at" in state
        assert "sweep_high" in state

        # Dry-run: previews window 2 — the pair is reported but nothing is
        # merged and the position is unchanged.
        memories, _, next_cursor, peeked_key = await _peek_scan_page(
            pool, pass_name="duplicates", window=2, with_embeddings=True,
        )
        assert peeked_key == cursor_key
        assert {m.id for m in memories} == {dup_a.id, dup_b.id}
        assert next_cursor is not None
        preview = await find_duplicates(pool, threshold=0.85, dry_run=True)
        assert preview == [(dup_a.id, dup_b.id)]
        for memory_id in (dup_a.id, dup_b.id):
            fetched = await get_memory(pool, memory_id)
            assert fetched.status == MemoryStatus.active
        assert await _cursor_state(pool, cursor_key) == state

        # Apply #2: the previewed window is processed and merged.
        second = await find_duplicates(pool, threshold=0.85)
        assert second == [(dup_a.id, dup_b.id)]
        archived = await get_memory(pool, dup_b.id)
        assert archived.status == MemoryStatus.archived
        kept = await get_memory(pool, dup_a.id)
        assert kept.status == MemoryStatus.active
        rels = await get_relationships(pool, dup_a.id)
        assert any(r.relation.value == "supersedes" for r in rels)
        advanced = await _cursor_state(pool, cursor_key)
        assert advanced.get("after_id") == dup_a.id


class TestDuplicatesRotation:
    async def test_old_duplicate_pair_found_by_rotated_window(self, pool, monkeypatch):
        """A near-duplicate pair positioned beyond the first window is merged
        by a later non-dry-run call — the pair no longer needs to sit inside
        the newest slice to be examined."""
        monkeypatch.setattr(weft.consolidation, "_DEDUP_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")

        dup_a_content = "Redis is used for caching in Weft"
        # Byte-identical content since #19: only exact duplicates merge.
        dup_b_content = dup_a_content
        emb_a = await provider.embed(dup_a_content)
        emb_b = await provider.embed(dup_b_content)

        # created_at order: fillers first, duplicate pair rows 3-4 — with
        # window=2 the pair is only anchored in the second window.
        await _store_fact(
            pool, "The Eiffel Tower stands in Paris France",
            created_at=_staggered(days_ago=7), updated_at=_staggered(days_ago=7),
        )
        await _store_fact(
            pool, "Kubernetes orchestrates containerized workloads",
            created_at=_staggered(days_ago=6), updated_at=_staggered(days_ago=6),
        )
        dup_b = await _store_fact(
            pool, dup_b_content, confidence=0.5,
            created_at=_staggered(days_ago=5), updated_at=_staggered(days_ago=5),
            embedding=emb_b,
        )
        dup_a = await _store_fact(
            pool, dup_a_content, confidence=0.8,
            created_at=_staggered(days_ago=4), updated_at=_staggered(days_ago=4),
            embedding=emb_a,
        )
        f3 = await _store_fact(
            pool, "Sourdough bread needs a starter culture",
            created_at=_staggered(days_ago=3), updated_at=_staggered(days_ago=3),
        )

        first = await find_duplicates(pool, threshold=0.85)
        assert first == []  # window 1: unrelated fillers only

        second = await find_duplicates(pool, threshold=0.85)
        found = {tuple(sorted(pair)) for pair in second}
        assert tuple(sorted((dup_a.id, dup_b.id))) in found

        # Sanity: unrelated fillers are never merged with anything.
        for kept, archived in first + second:
            assert {kept, archived} <= {dup_a.id, dup_b.id, f3.id}

    async def test_duplicate_pair_spanning_window_boundary_found(
        self, pool, monkeypatch,
    ):
        """A pair straddling the window boundary is still evaluated from the
        member anchoring inside the current window: that anchor's similarity
        search reaches its nearest neighbors across the whole corpus. This
        is the bounded nearest-neighbor path — not a guarantee that every
        qualifying pair anywhere is found."""
        monkeypatch.setattr(weft.consolidation, "_DEDUP_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")

        dup_a_content = "Redis is used for caching in Weft"
        # Byte-identical content since #19: only exact duplicates merge.
        dup_b_content = dup_a_content
        emb_a = await provider.embed(dup_a_content)
        emb_b = await provider.embed(dup_b_content)

        # dup_a closes window 1; dup_b opens window 2.
        await _store_fact(
            pool, "The Eiffel Tower stands in Paris France",
            created_at=_staggered(days_ago=7), updated_at=_staggered(days_ago=7),
        )
        dup_a = await _store_fact(
            pool, dup_a_content, confidence=0.8,
            created_at=_staggered(days_ago=6), updated_at=_staggered(days_ago=6),
            embedding=emb_a,
        )
        dup_b = await _store_fact(
            pool, dup_b_content, confidence=0.5,
            created_at=_staggered(days_ago=5), updated_at=_staggered(days_ago=5),
            embedding=emb_b,
        )

        found_first = await find_duplicates(pool, threshold=0.85, dry_run=True)
        found = {tuple(sorted(pair)) for pair in found_first}
        assert tuple(sorted((dup_a.id, dup_b.id))) in found

    async def test_dedup_apply_archives_across_rotated_windows(self, pool, monkeypatch):
        """Non-dry-run dedup keeps the per-run bound: the first call merges
        only the pair inside its window, later calls reach the rest, and each
        completed call advances the sweep position."""
        monkeypatch.setattr(weft.consolidation, "_DEDUP_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")
        cursor_key = _scheduled_dedup_cursor_key()

        emb_one = await provider.embed("Redis is used for caching in Weft")
        emb_two = await provider.embed("Redis is used for caching in Weft")
        filler = await _store_fact(
            pool, "The Eiffel Tower stands in Paris France",
            created_at=_staggered(days_ago=8), updated_at=_staggered(days_ago=8),
        )
        filler_two = await _store_fact(
            pool, "Kubernetes orchestrates containerized workloads",
            created_at=_staggered(days_ago=7), updated_at=_staggered(days_ago=7),
        )
        dup_b = await _store_fact(
            pool, "Redis is used for caching in Weft", confidence=0.5,
            created_at=_staggered(days_ago=6), updated_at=_staggered(days_ago=6),
            embedding=emb_two,
        )
        dup_a = await _store_fact(
            pool, "Redis is used for caching in Weft", confidence=0.8,
            created_at=_staggered(days_ago=5), updated_at=_staggered(days_ago=5),
            embedding=emb_one,
        )

        # Window 1 holds only the unrelated fillers: nothing merges, nothing
        # is archived — the per-run destructive footprint stays bounded.
        first = await find_duplicates(pool, threshold=0.85)
        assert first == []
        state = await _cursor_state(pool, cursor_key)
        assert state.get("after_id") == filler_two.id
        for memory_id in (filler.id, filler_two.id, dup_a.id, dup_b.id):
            fetched = await get_memory(pool, memory_id)
            assert fetched.status == MemoryStatus.active

        # Window 2 anchors the duplicate pair and merges it.
        second = await find_duplicates(pool, threshold=0.85)
        assert len(second) >= 1
        kept_id, archived_id = second[0]
        assert {kept_id, archived_id} == {dup_a.id, dup_b.id}
        archived = await get_memory(pool, archived_id)
        assert archived.status == MemoryStatus.archived
        rels = await get_relationships(pool, kept_id)
        assert any(r.relation.value == "supersedes" for r in rels)


# ---------------------------------------------------------------------------
# 3. Contradiction scan: preview then apply and rotation
# ---------------------------------------------------------------------------


class TestContradictionsRotation:
    async def test_old_contradicting_pair_found_by_rotated_window(
        self, pool, monkeypatch,
    ):
        """A contradicting pair beyond the first window is flagged by a later
        call instead of being permanently excluded. Dry-run previews the pair
        without writing the contradicts relationship; apply writes it and
        advances the sweep position only after completing."""
        monkeypatch.setattr(weft.consolidation, "_CONTRADICTION_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")
        cursor_key = _scheduled_contradiction_cursor_key()

        content_a = "pgvector supports HNSW indexing"
        content_b = "pgvector does not support HNSW indexing"
        emb_a = await provider.embed(content_a)
        emb_b = await provider.embed(content_b)

        # created_at order: fillers first, pair rows 3-4, trailing filler —
        # with window=2 the pair is only anchored in the second window.
        await _store_fact(
            pool, "The Eiffel Tower stands in Paris France",
            created_at=_staggered(days_ago=7), updated_at=_staggered(days_ago=7),
        )
        await _store_fact(
            pool, "Kubernetes orchestrates containerized workloads",
            created_at=_staggered(days_ago=6), updated_at=_staggered(days_ago=6),
        )
        mem_a = await _store_fact(
            pool, content_a,
            created_at=_staggered(days_ago=5), updated_at=_staggered(days_ago=5),
            embedding=emb_a,
        )
        mem_b = await _store_fact(
            pool, content_b,
            created_at=_staggered(days_ago=4), updated_at=_staggered(days_ago=4),
            embedding=emb_b,
        )
        await _store_fact(
            pool, "Sourdough bread needs a starter culture",
            created_at=_staggered(days_ago=3), updated_at=_staggered(days_ago=3),
        )

        # Apply #1: window 1 (fillers, no embeddings) — nothing flagged, but
        # the completed pass advances the position.
        first = await find_contradictions(pool, sim_min=0.7)
        assert first == []
        state = await _cursor_state(pool, cursor_key)
        assert "after_id" in state

        # Dry-run: previews window 2, flags the pair, writes no relationship
        # and leaves the position untouched.
        preview = await find_contradictions(pool, sim_min=0.7, dry_run=True)
        assert {frozenset(pair) for pair in preview} == {
            frozenset((mem_a.id, mem_b.id)),
        }
        rels = await get_relationships(
            pool, mem_a.id, relation=RelationType.contradicts,
        )
        assert rels == []
        assert await _cursor_state(pool, cursor_key) == state

        # Apply #2: the previewed window is processed and the relationship
        # is written.
        second = await find_contradictions(pool, sim_min=0.7)
        assert {frozenset(pair) for pair in second} == {
            frozenset((mem_a.id, mem_b.id)),
        }
        rels = await get_relationships(
            pool, mem_a.id, relation=RelationType.contradicts,
        )
        assert len(rels) >= 1

    async def test_contradiction_pair_spanning_window_boundary_found(
        self, pool, monkeypatch,
    ):
        """A pair straddling the window boundary is flagged from the member
        anchoring inside the current window: that anchor's nearest-neighbor
        search reaches across the corpus. Bounded nearest-neighbor recall —
        not a guarantee that every contradicting pair is found."""
        monkeypatch.setattr(weft.consolidation, "_CONTRADICTION_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")

        emb_a = await provider.embed("pgvector supports HNSW indexing")
        emb_b = await provider.embed("pgvector does not support HNSW indexing")
        # mem_a closes window 1; mem_b opens window 2.
        await _store_fact(
            pool, "The Eiffel Tower stands in Paris France",
            created_at=_staggered(days_ago=7), updated_at=_staggered(days_ago=7),
        )
        mem_a = await _store_fact(
            pool, "pgvector supports HNSW indexing",
            created_at=_staggered(days_ago=6), updated_at=_staggered(days_ago=6),
            embedding=emb_a,
        )
        mem_b = await _store_fact(
            pool, "pgvector does not support HNSW indexing",
            created_at=_staggered(days_ago=5), updated_at=_staggered(days_ago=5),
            embedding=emb_b,
        )

        flagged = await find_contradictions(pool, sim_min=0.7, dry_run=True)
        pair_ids = {frozenset(pair) for pair in flagged}
        assert frozenset((mem_a.id, mem_b.id)) in pair_ids


# ---------------------------------------------------------------------------
# 4. Bounded working set and cursor persistence
# ---------------------------------------------------------------------------


class TestBoundedWorkingSet:
    async def test_peek_bounds_window_and_manual_advance_rotates(self, pool, monkeypatch):
        """_peek_scan_page never returns more than the window, loads
        embeddings only for the rows it returns, and persists nothing; the
        window only advances when the caller records the returned cursor."""
        monkeypatch.setattr(weft.consolidation, "_DEDUP_SCAN_WINDOW", 3)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")
        now = datetime.now(timezone.utc)

        created = []
        for i in range(7):
            embedding = await provider.embed(f"Filler fact {i} about topic number {i}")
            mem = await _store_fact(
                pool,
                f"Filler fact {i} about topic number {i}",
                created_at=now - timedelta(minutes=100 - i),
                updated_at=now - timedelta(minutes=100 - i),
                embedding=embedding,
            )
            created.append(mem.id)
        cursor_key = _scheduled_dedup_cursor_key()

        monkey_window = 3
        seen: set[str] = set()
        for _ in range(4):
            memories, embeddings, next_cursor, peeked_key = await _peek_scan_page(
                pool, pass_name="duplicates",
                window=monkey_window, with_embeddings=True,
            )
            assert peeked_key == cursor_key
            assert len(memories) <= monkey_window
            assert len(embeddings) <= monkey_window
            assert set(embeddings) == {m.id for m in memories}
            # Newest-first processing order inside the window is preserved.
            updated = [m.updated_at for m in memories]
            assert updated == sorted(updated, reverse=True)
            seen |= {m.id for m in memories}
            await _advance_scan_cursor(pool, cursor_key, next_cursor)
            if len(seen) == len(created):
                break

        # The union of windows covers every row eventually.
        assert seen == set(created)
        # The final window was a short page: recording its (None) position
        # reset the sweep, ready for the next call to open a fresh one.
        assert await _cursor_state(pool, cursor_key) == {}

    async def test_page_without_embeddings_loads_no_vectors(self, pool):
        """A window fetched without embeddings never pulls vectors into
        memory (decay pages use this path)."""
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")
        now = datetime.now(timezone.utc)
        for i in range(2):
            embedding = await provider.embed(f"Vector-loaded fact {i}")
            await _store_fact(
                pool, f"Vector-loaded fact {i}",
                created_at=now - timedelta(minutes=10 - i),
                updated_at=now - timedelta(minutes=10 - i),
                embedding=embedding,
            )

        memories, embeddings, _, _ = await _peek_scan_page(
            pool, pass_name="duplicates", window=10,
        )
        assert len(memories) == 2
        assert embeddings == {}

    async def test_preview_persists_nothing_and_advance_persists_position(self, pool):
        """Peeking a full window records nothing; recording the returned
        cursor persists (after_created_at, after_id, sweep_high), and the
        next preview resumes from that position instead of rescanning."""
        await _clear_scan_cursors(pool)
        now = datetime.now(timezone.utc)
        for i in range(5):
            await _store_fact(
                pool, f"Cursor persistence fact {i}",
                created_at=now - timedelta(minutes=50 - i),
                updated_at=now - timedelta(minutes=50 - i),
            )
        cursor_key = _scheduled_dedup_cursor_key()

        memories, _, next_cursor, _ = await _peek_scan_page(
            pool, pass_name="duplicates", window=2,
        )
        assert len(memories) == 2
        first_window_ids = {m.id for m in memories}
        assert await _cursor_state(pool, cursor_key) == {}

        await _advance_scan_cursor(pool, cursor_key, next_cursor)
        state = await _cursor_state(pool, cursor_key)
        assert state.get("after_id") in first_window_ids
        assert "after_created_at" in state
        assert "sweep_high" in state

        resumed, _, _, _ = await _peek_scan_page(
            pool, pass_name="duplicates", window=2,
        )
        resumed_ids = {m.id for m in resumed}
        assert resumed_ids and not resumed_ids & first_window_ids


class TestScanCursorMetadata:
    def test_cursor_metadata_roundtrip(self):
        cursor = _ScanCursor(
            after_created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            after_id="abc-123",
            sweep_high=datetime(2026, 1, 2, tzinfo=timezone.utc),
        )
        restored = _ScanCursor.from_metadata(cursor.to_metadata())
        assert restored == cursor

    def test_invalid_cursor_metadata_resets_sweep(self):
        assert _ScanCursor.from_metadata({}) is None
        assert _ScanCursor.from_metadata({"after_id": "x"}) is None
        # A position outside its own sweep is corrupt: restart the sweep.
        corrupt = _ScanCursor(
            after_created_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
            after_id="x",
            sweep_high=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        assert _ScanCursor.from_metadata(corrupt.to_metadata()) is None


# ---------------------------------------------------------------------------
# 5. Owner isolation
# ---------------------------------------------------------------------------


class TestOwnerIsolation:
    def test_cursor_keys_are_namespaced_per_owner(self):
        """weft_metadata is service-visible (migration 23), so owner
        isolation of sweep positions is enforced by the key name: each
        owner's pass reads and writes only its own namespace, and the
        scheduled (no-owner) scope is distinct from every user scope."""
        a = _scan_cursor_key("duplicates", "user-a")
        b = _scan_cursor_key("duplicates", "user-b")
        scheduled = _scan_cursor_key("duplicates", _scan_scope_id(None))
        assert a != b != scheduled
        assert a.startswith("consolidation_scan_cursor.duplicates.")
        assert a.endswith("user-a")
        assert scheduled.endswith("__scheduled__")
        assert _scan_scope_id(None) == "__scheduled__"
        assert _scan_scope_id("user-a") == "user-a"

    async def test_owner_sweeps_have_independent_progress(self, pool, monkeypatch):
        """Two owners' sweeps never share a position: owner A's completed
        apply advances A's namespaced key only; owner B previews a fresh
        sweep from B's oldest rows, untouched by A's progress."""
        monkeypatch.setattr(weft.consolidation, "_DEDUP_SCAN_WINDOW", 1)
        await _clear_scan_cursors(pool)
        now = datetime.now(timezone.utc)

        a1 = await _store_fact(
            pool, "Owner A fact one",
            created_at=now - timedelta(days=4), updated_at=now - timedelta(days=4),
        )
        a2 = await _store_fact(
            pool, "Owner A fact two",
            created_at=now - timedelta(days=3), updated_at=now - timedelta(days=3),
        )
        b1 = await _store_fact(
            pool, "Owner B fact one",
            created_at=now - timedelta(days=2), updated_at=now - timedelta(days=2),
        )
        b2 = await _store_fact(
            pool, "Owner B fact two",
            created_at=now - timedelta(days=1), updated_at=now - timedelta(days=1),
        )
        for mem, owner in ((a1, "user-a"), (a2, "user-a"), (b1, "user-b"), (b2, "user-b")):
            await _set_owner(pool, mem.id, owner)

        key_a = _scan_cursor_key("duplicates", "user-a")
        key_b = _scan_cursor_key("duplicates", "user-b")

        # Owner A completes an apply pass: window [a1], position under A's key.
        token = current_user_id.set("user-a")
        try:
            merged = await find_duplicates(pool, threshold=0.95)
        finally:
            current_user_id.reset(token)
        assert merged == []
        state_a = await _cursor_state(pool, key_a)
        assert state_a.get("after_id") == a1.id
        assert await _cursor_state(pool, key_b) == {}

        # Owner B previews: fresh sweep from B's oldest row — A's progress is
        # invisible to B's namespace.
        memories, _, _, peeked_key = await _peek_scan_page(
            pool, pass_name="duplicates", window=1, user_id="user-b",
        )
        assert peeked_key == key_b
        assert [m.id for m in memories] == [b1.id]
        assert await _cursor_state(pool, key_b) == {}

        # Owner B completes an apply pass: B's position advances under B's
        # key while A's stays where A left it.
        token = current_user_id.set("user-b")
        try:
            merged = await find_duplicates(pool, threshold=0.95)
        finally:
            current_user_id.reset(token)
        assert merged == []
        state_b = await _cursor_state(pool, key_b)
        assert state_b.get("after_id") == b1.id
        assert (await _cursor_state(pool, key_a)).get("after_id") == a1.id

    async def test_owner_scan_scope_only_sees_own_rows(self, pool):
        """The owner filter mirrors store.list_memories: an owner's sweep
        window is drawn from their rows plus system-global rows, never
        another owner's rows."""
        await _clear_scan_cursors(pool)
        now = datetime.now(timezone.utc)
        a1 = await _store_fact(
            pool, "Scoped A one",
            created_at=now - timedelta(days=2), updated_at=now - timedelta(days=2),
        )
        b1 = await _store_fact(
            pool, "Scoped B one",
            created_at=now - timedelta(days=1), updated_at=now - timedelta(days=1),
        )
        await _set_owner(pool, a1.id, "user-a")
        await _set_owner(pool, b1.id, "user-b")

        rows = await _fetch_scan_rows(
            pool, cursor=None, limit=10,
            high_bound=now + timedelta(minutes=1), user_id="user-a",
        )
        assert {row["id"] for row in rows} == {a1.id}

        rows = await _fetch_scan_rows(
            pool, cursor=None, limit=10,
            high_bound=now + timedelta(minutes=1), user_id="user-b",
        )
        assert {row["id"] for row in rows} == {b1.id}


# ---------------------------------------------------------------------------
# 6. Scheduled runs without identity (COV10-002)
# ---------------------------------------------------------------------------


class TestScheduledNoIdentity:
    """A scheduled run on a raw pool (no session app.user_id) that hits a
    qualifying pair: it must never write relationships or archives, must
    report the identity refusal, and must advance only its scheduled scan
    progress so later pages are still reached instead of stalling."""

    async def _open_raw_pool(self, pg_container):
        """A pool with no session app.user_id — the scheduled-run posture
        (the `pool` fixture sets a session GUC on every acquire)."""
        dsn = pg_container.get_connection_url().replace("+psycopg2", "")

        async def _init(conn):
            await _pgvector_codec_init(conn)

        raw = await asyncpg.create_pool(dsn, min_size=1, max_size=2, init=_init)
        await register_pgvector_codec(raw)
        return raw

    async def test_scheduled_duplicate_scan_refuses_writes_but_advances(
        self, pool, pg_container, monkeypatch,
    ):
        """Qualifying duplicate pair in the first of several pages: the
        scheduled pass refuses the relationship and archive writes and
        reports the refusal, yet its scan position still advances so the
        next run reaches later pages. Authority is unchanged: an
        identity-ful pass merges the same pair afterwards."""
        monkeypatch.setattr(weft.consolidation, "_DEDUP_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")
        cursor_key = _scheduled_dedup_cursor_key()

        dup_a_content = "Redis is used for caching in Weft"
        # Byte-identical content since #19: only exact duplicates merge.
        dup_b_content = dup_a_content
        emb_a = await provider.embed(dup_a_content)
        emb_b = await provider.embed(dup_b_content)
        # created_at order: the pair occupies page 1, fillers pages 2+.
        dup_b = await _store_fact(
            pool, dup_b_content, confidence=0.5,
            created_at=_staggered(days_ago=5), updated_at=_staggered(days_ago=5),
            embedding=emb_b,
        )
        dup_a = await _store_fact(
            pool, dup_a_content, confidence=0.8,
            created_at=_staggered(days_ago=4), updated_at=_staggered(days_ago=4),
            embedding=emb_a,
        )
        f1 = await _store_fact(
            pool, "The Eiffel Tower stands in Paris France",
            created_at=_staggered(days_ago=3), updated_at=_staggered(days_ago=3),
        )
        f2 = await _store_fact(
            pool, "Kubernetes orchestrates containerized workloads",
            created_at=_staggered(days_ago=2), updated_at=_staggered(days_ago=2),
        )
        f3 = await _store_fact(
            pool, "Sourdough bread needs a starter culture",
            created_at=_staggered(days_ago=1), updated_at=_staggered(days_ago=1),
        )

        raw = await self._open_raw_pool(pg_container)
        try:
            # Page 1 holds the qualifying pair: the scheduled run has no
            # identity, so the pass refuses and reports.
            with pytest.raises(_ConsolidationIdentityError):
                await find_duplicates(raw, threshold=0.85)

            # Never wrote without identity: statuses and relationships
            # are untouched.
            for memory_id in (dup_a.id, dup_b.id, f1.id, f2.id, f3.id):
                fetched = await get_memory(pool, memory_id)
                assert fetched.status == MemoryStatus.active
            rel_count = await pool.fetchval(
                "SELECT count(*) FROM memory_relationships",
            )
            assert rel_count == 0

            # Reporting preserved, and only scan progress advanced past
            # page 1 — the sweep does not stall on the refused window.
            state = await _cursor_state(pool, cursor_key)
            assert state.get("after_id") == dup_a.id

            # Later pages are reached: the next scheduled run processes the
            # filler page without needing identity.
            second = await find_duplicates(raw, threshold=0.85)
            assert second == []
            state = await _cursor_state(pool, cursor_key)
            assert state.get("after_id") == f2.id
        finally:
            await raw.close()

        # No authority change: an identity-ful pass still merges the pair.
        token = current_user_id.set("test-user-default")
        try:
            merged = await find_duplicates(pool, threshold=0.85)
        finally:
            current_user_id.reset(token)
        assert merged == [(dup_a.id, dup_b.id)]
        archived = await get_memory(pool, dup_b.id)
        assert archived.status == MemoryStatus.archived
        rels = await get_relationships(pool, dup_a.id)
        assert any(r.relation.value == "supersedes" for r in rels)

    async def test_scheduled_contradiction_scan_refuses_writes_but_advances(
        self, pool, pg_container, monkeypatch,
    ):
        """Same contract for the contradiction scan: refusing pair writes
        must not stall the scheduled sweep before its later pages."""
        monkeypatch.setattr(weft.consolidation, "_CONTRADICTION_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")
        cursor_key = _scheduled_contradiction_cursor_key()

        emb_a = await provider.embed("pgvector supports HNSW indexing")
        emb_b = await provider.embed("pgvector does not support HNSW indexing")
        # The contradicting pair occupies page 1, fillers page 2.
        mem_b = await _store_fact(
            pool, "pgvector does not support HNSW indexing",
            created_at=_staggered(days_ago=5), updated_at=_staggered(days_ago=5),
            embedding=emb_b,
        )
        mem_a = await _store_fact(
            pool, "pgvector supports HNSW indexing",
            created_at=_staggered(days_ago=4), updated_at=_staggered(days_ago=4),
            embedding=emb_a,
        )
        f1 = await _store_fact(
            pool, "The Eiffel Tower stands in Paris France",
            created_at=_staggered(days_ago=3), updated_at=_staggered(days_ago=3),
        )
        f2 = await _store_fact(
            pool, "Kubernetes orchestrates containerized workloads",
            created_at=_staggered(days_ago=2), updated_at=_staggered(days_ago=2),
        )

        raw = await self._open_raw_pool(pg_container)
        try:
            with pytest.raises(_ConsolidationIdentityError):
                await find_contradictions(raw, sim_min=0.7)

            # No contradicts relationship without identity.
            rels = await get_relationships(
                pool, mem_a.id, relation=RelationType.contradicts,
            )
            assert rels == []

            # The refused page still advanced.
            state = await _cursor_state(pool, cursor_key)
            assert state.get("after_id") == mem_a.id

            # Later pages reached without identity.
            second = await find_contradictions(raw, sim_min=0.7)
            assert second == []
            state = await _cursor_state(pool, cursor_key)
            assert state.get("after_id") == f2.id
        finally:
            await raw.close()

    async def test_failed_scan_does_not_consume_pages(self, pool, monkeypatch):
        """Only a completed window consumes pages: a scan that fails for any
        other reason (here, vector search unavailable) leaves the sweep
        position untouched so the window is re-examined next run."""
        monkeypatch.setattr(weft.consolidation, "_DEDUP_SCAN_WINDOW", 2)
        await _clear_scan_cursors(pool)
        provider = get_provider("fastembed")
        cursor_key = _scheduled_dedup_cursor_key()

        emb_a = await provider.embed("Redis is used for caching in Weft")
        emb_b = await provider.embed("Redis is used for caching in Weft system")
        await _store_fact(
            pool, "Redis is used for caching in Weft system", confidence=0.5,
            created_at=_staggered(days_ago=2), updated_at=_staggered(days_ago=2),
            embedding=emb_b,
        )
        await _store_fact(
            pool, "Redis is used for caching in Weft", confidence=0.8,
            created_at=_staggered(days_ago=1), updated_at=_staggered(days_ago=1),
            embedding=emb_a,
        )

        async def _unavailable(*args, **kwargs):
            raise RuntimeError("vector search unavailable")

        monkeypatch.setattr(weft.consolidation, "search_by_vector", _unavailable)
        with pytest.raises(RuntimeError):
            await find_duplicates(pool, threshold=0.85)
        assert await _cursor_state(pool, cursor_key) == {}
