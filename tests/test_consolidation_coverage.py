"""Consolidation coverage of older memories beyond bounded recent scans (public #10).

These scale tests are written to run unchanged against the pre-fix baseline
(ef429f4) and against the fix: only public API is imported, and the known
historical scan limits (decay/dedup window 1000, contradiction window 500)
are hardcoded here rather than read from implementation constants. Tests
marked CONTRACT fail on the baseline — whose fixed newest-N slices permanently
shadow older rows — and pass on the fix.

The fix's contract, as exercised here:

* decay sweeps the entire eligible population in one call, walking
  (created_at ASC, id ASC) in bounded pages, so a candidate positioned beyond
  the newest-1000 slice is reported alongside recent ones;
* the duplicate and contradiction passes keep bounded per-call anchor windows
  that rotate so successive live calls cover successive aging slices, while
  each anchor's vector search scans the whole active corpus — so a pair only
  needs one member to take a turn as an anchor;
* dry-run previews are pure previews: they write no scan cursor, repeated
  previews return the same candidates, they show exactly what the next live
  call will process (no progress is made via previews), and they mutate
  nothing. Coverage is proven with live operations on the isolated test DB.

The seeded dataset is deterministic: per-test 1050 filler facts (confidence
0.7, no embedding) plus 10 planted rows — duplicate and contradiction pairs
straddling the newest-1000 / newest-500 windows, pairs placed entirely beyond
the newest rows, and two identical-score decay candidates differing only in
scan position. `created_at` and `updated_at` are both staged to distinct
values so window membership never depends on insert order or clock ties.
Embeddings are pure-Python axis/mix unit vectors (dimension 768) placing pair
cosines exactly: duplicates 0.97 (>= 0.95), contradictions 0.80 (inside the
[0.70, 0.99] band). No embedding model is invoked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest

from weft.consolidation import (
    consolidate,
    find_contradictions,
    find_duplicates,
    run_decay,
)
from weft.models import MemoryCreate, MemoryStatus, MemoryType
from weft.store import get_memory, list_memories, store_memory

# Known historical scan limits, kept as literals so this file also collects
# against the pre-fix baseline where no constants exist.
_DECAY_WINDOW = 1000
_CONTRA_WINDOW = 500

# Corpus exceeds the largest window by a fixed margin, so a single windowed
# scan cannot cover it and the beyond-window planted rows are exercised.
_FILLER_COUNT = _DECAY_WINDOW + 50
_EMBED_DIM = 768  # memories.embedding is vector(768) since migration 14

# Pair geometry: exact target cosines between planted pair members.
_DUP_COSINE = 0.97      # >= duplicate_threshold 0.95, < contradiction sim_max 0.99
_CONTRA_COSINE = 0.80   # inside [sim_min 0.70, sim_max 0.99], < dup threshold 0.95

_AGE_DAYS = 400  # planted "old" rows: beyond every window, ancient accessed_at

# Pair contents: no digits, and only the contradiction members use negation, so
# _content_conflicts fires exactly for the contradiction pairs.
_DUP_CONTENT = "Deployment runs on fly machines in the primary region"
_DUP2_CONTENT = "The api gateway serves traffic through regional edge nodes"
_CONTRA_ASSERT = "We run the scheduler on fly machines every night"
_CONTRA_NEGATED = "We do not run the scheduler on fly machines at night"
_CONTRA2_ASSERT = "Backup jobs write snapshots to the object store hourly"
_CONTRA2_NEGATED = "Backup jobs never write snapshots to the object store"
_DECAY_IN_CONTENT = "Quarterly billing export moved to the ledger service"
_DECAY_OUT_CONTENT = "Legacy cron jobs migrated off the analytics box"


def _axis(k: int) -> list[float]:
    """Unit vector along coordinate axis k."""
    v = [0.0] * _EMBED_DIM
    v[k] = 1.0
    return v


def _mix(base_axis: int, ortho_axis: int, cosine: float) -> list[float]:
    """Unit vector at exactly `cosine` similarity to _axis(base_axis)."""
    v = [0.0] * _EMBED_DIM
    v[base_axis] = cosine
    v[ortho_axis] = math.sqrt(1.0 - cosine * cosine)
    return v


@dataclass
class ScaleDataset:
    """Planted row ids and the population counts they imply."""

    dup_a: str        # recent duplicate member — anchored in the newest window
    dup_b: str        # old duplicate member — beyond every window (straddle)
    dup2_a: str       # both-beyond duplicate pair, keeper (confidence 0.8)
    dup2_b: str       # both-beyond duplicate pair, loser (confidence 0.5)
    contra_a: str     # recent contradiction member — anchored in newest-500
    contra_b: str     # old contradiction member — beyond every window
    contra2_a: str    # both-beyond contradiction pair, assert side
    contra2_b: str    # both-beyond contradiction pair, negated side
    decay_in: str     # decay candidate inside the newest-1000 window
    decay_out: str    # identical decay score, positioned beyond the window
    filler_ids: list[str]
    total_active: int


async def _seed_scale_dataset(pool) -> ScaleDataset:
    """Seed a deterministic active corpus staged across the scan windows.

    Both timestamps of every row are staged to distinct values: the three
    recent planted rows rank above all fillers, the seven old planted rows
    rank below all fillers — so window membership is independent of insert
    order and clock ties under any scan ordering on (created_at, updated_at).
    """
    base = datetime.now(timezone.utc)

    filler_ids = []
    for i in range(1, _FILLER_COUNT + 1):
        mem = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact,
                content=f"Routine ops note {i} from the weekly rotation",
                confidence=0.7,  # never a decay candidate (>= min_confidence)
            ),
        )
        filler_ids.append(mem.id)

    pairs = [
        # (key, content, confidence, embedding)
        ("dup_a", _DUP_CONTENT, 0.8, _axis(0)),
        ("dup_b", _DUP_CONTENT, 0.5, _mix(0, 1, _DUP_COSINE)),
        ("dup2_a", _DUP2_CONTENT, 0.8, _mix(2, 3, _DUP_COSINE)),
        ("dup2_b", _DUP2_CONTENT, 0.5, _axis(2)),
        ("contra_a", _CONTRA_ASSERT, 0.7, _axis(4)),
        ("contra_b", _CONTRA_NEGATED, 0.7, _mix(4, 5, _CONTRA_COSINE)),
        ("contra2_a", _CONTRA2_ASSERT, 0.7, _mix(6, 7, _CONTRA_COSINE)),
        ("contra2_b", _CONTRA2_NEGATED, 0.7, _axis(6)),
    ]
    ids: dict[str, str] = {}
    for key, content, confidence, embedding in pairs:
        mem = await store_memory(
            pool,
            MemoryCreate(type=MemoryType.fact, content=content, confidence=confidence),
            embedding=embedding,
        )
        ids[key] = mem.id

    # Decay candidates: identical scoring inputs (confidence 0.05, never
    # accessed, no embedding) — they differ only in scan-window position.
    for key, content in (("decay_in", _DECAY_IN_CONTENT), ("decay_out", _DECAY_OUT_CONTENT)):
        mem = await store_memory(
            pool,
            MemoryCreate(type=MemoryType.fact, content=content, confidence=0.05),
        )
        ids[key] = mem.id

    # Stage created_at and updated_at together so scan-window membership is
    # deterministic and no row can drift into a window via its insert clock.
    old_day = base - timedelta(days=_AGE_DAYS)
    timestamped: list[tuple[str, datetime]] = []
    for key, offset in (("dup_a", 1), ("contra_a", 2), ("decay_in", 3)):
        timestamped.append((ids[key], base - timedelta(seconds=offset)))
    for i, filler_id in enumerate(filler_ids, start=1):
        timestamped.append((filler_id, base - timedelta(minutes=i)))
    for offset, key in enumerate(
        ("dup_b", "dup2_a", "dup2_b", "contra_b", "contra2_a", "contra2_b", "decay_out"),
        start=1,
    ):
        timestamped.append((ids[key], old_day - timedelta(seconds=offset)))
    await pool.executemany(
        "UPDATE memories SET created_at = $2, updated_at = $2 WHERE id = $1",
        timestamped,
    )

    # Ancient accessed_at is what makes the decay candidates decay-worthy.
    await pool.executemany(
        "UPDATE memories SET accessed_at = $2 WHERE id = $1",
        [(ids["decay_in"], old_day), (ids["decay_out"], old_day)],
    )

    return ScaleDataset(
        dup_a=ids["dup_a"],
        dup_b=ids["dup_b"],
        dup2_a=ids["dup2_a"],
        dup2_b=ids["dup2_b"],
        contra_a=ids["contra_a"],
        contra_b=ids["contra_b"],
        contra2_a=ids["contra2_a"],
        contra2_b=ids["contra2_b"],
        decay_in=ids["decay_in"],
        decay_out=ids["decay_out"],
        filler_ids=filler_ids,
        total_active=len(filler_ids) + len(pairs) + 2,
    )


async def _relationship_exists(pool, relation: str, id_a: str, id_b: str) -> bool:
    return await pool.fetchval(
        "SELECT EXISTS ("
        "  SELECT 1 FROM memory_relationships WHERE relation = $1 AND ("
        "    (source_id = $2 AND target_id = $3)"
        "    OR (source_id = $3 AND target_id = $2)))",
        relation, id_a, id_b,
    )


class TestScaleDatasetPlacement:
    """Harness guard: prove the seeded dataset actually exercises the windows."""

    async def test_dataset_stages_planted_rows_across_scan_windows(self, pool):
        data = await _seed_scale_dataset(pool)

        active = await pool.fetchval(
            "SELECT count(*) FROM memories WHERE status = 'active'"
        )
        assert active == data.total_active > _DECAY_WINDOW

        newest_1000 = {
            m.id for m in await list_memories(pool, status=MemoryStatus.active, limit=_DECAY_WINDOW)
        }
        newest_500 = {
            m.id for m in await list_memories(pool, status=MemoryStatus.active, limit=_CONTRA_WINDOW)
        }

        # Anchored members sit at the very top of the aging order…
        assert {data.dup_a, data.contra_a, data.decay_in} <= newest_1000
        assert data.contra_a in newest_500
        assert len(newest_1000) == _DECAY_WINDOW

        # …while every planted old row is beyond both windows. Without this,
        # the coverage tests below could pass vacuously.
        old_ids = {
            data.dup_b, data.dup2_a, data.dup2_b,
            data.contra_b, data.contra2_a, data.contra2_b, data.decay_out,
        }
        assert old_ids.isdisjoint(newest_1000)
        assert old_ids.isdisjoint(newest_500)
        every_row = {
            m.id for m in await list_memories(pool, status=MemoryStatus.active, limit=2000)
        }
        assert old_ids <= every_row


class TestOldDecayBeyondScanWindow:
    """CONTRACT: one decay call covers candidates beyond the newest-1000 slice.

    Fails on the ef429f4 baseline, whose fixed newest-1000 review window
    permanently shadows older rows.
    """

    async def test_decay_full_sweep_covers_candidate_beyond_newest_1000(self, pool):
        data = await _seed_scale_dataset(pool)

        # One review call sweeps the entire eligible population in bounded
        # pages: the candidate positioned beyond the newest-1000 slice is
        # reported in the same pass as its identical recent twin. Exactly the
        # two planted candidates qualify — no filler becomes a false
        # candidate at scale.
        first = await run_decay(pool)
        assert data.decay_out in first
        assert set(first) == {data.decay_out, data.decay_in}

        # The operator gate transitions both in the same bounded sweep.
        applied = await run_decay(pool, apply=True)
        assert set(applied) == {data.decay_out, data.decay_in}
        assert (await get_memory(pool, data.decay_in)).status == MemoryStatus.decayed
        assert (await get_memory(pool, data.decay_out)).status == MemoryStatus.decayed


class TestDuplicatesBeyondScanWindow:
    """Duplicate coverage across and beyond the dedup anchor window."""

    async def test_pair_straddling_newest_1000_boundary_is_merged(self, pool):
        data = await _seed_scale_dataset(pool)

        merged = await find_duplicates(pool, threshold=0.95)
        # One member anchors inside a window and the whole-corpus vector
        # search finds the partner far outside it.
        assert (data.dup_a, data.dup_b) in merged
        assert (await get_memory(pool, data.dup_b)).status == MemoryStatus.archived
        assert (await get_memory(pool, data.dup_a)).status == MemoryStatus.active
        # supersedes is written keeper -> archived (higher confidence kept).
        assert await _relationship_exists(pool, "supersedes", data.dup_a, data.dup_b)
        # No filler was pulled into a merge at scale.
        assert await pool.fetchval(
            "SELECT count(*) FROM memories WHERE status = 'archived'"
            " AND content LIKE 'Routine ops note%'"
        ) == 0

    async def test_pair_entirely_beyond_newest_1000_is_merged(self, pool):
        """CONTRACT: old duplicate pairs merge even with no member anchored
        in the newest window. Fails on the ef429f4 baseline."""
        data = await _seed_scale_dataset(pool)

        merged = await find_duplicates(pool, threshold=0.95)
        # Keeper is deterministic: higher confidence wins regardless of scan order.
        assert (data.dup2_a, data.dup2_b) in merged
        assert (await get_memory(pool, data.dup2_b)).status == MemoryStatus.archived
        assert (await get_memory(pool, data.dup2_a)).status == MemoryStatus.active
        assert await _relationship_exists(pool, "supersedes", data.dup2_a, data.dup2_b)


class TestContradictionsBeyondScanWindow:
    """Contradiction coverage across and beyond the newest-500 anchor window."""

    async def test_pair_straddling_newest_500_boundary_is_flagged(self, pool):
        data = await _seed_scale_dataset(pool)

        flagged = {frozenset(pair) for pair in await find_contradictions(pool)}
        assert frozenset({data.contra_a, data.contra_b}) in flagged
        # Flagging writes a contradicts relationship and mutates no status.
        assert await _relationship_exists(
            pool, "contradicts", data.contra_a, data.contra_b
        )
        assert (await get_memory(pool, data.contra_a)).status == MemoryStatus.active
        assert (await get_memory(pool, data.contra_b)).status == MemoryStatus.active

    async def test_pair_entirely_beyond_newest_500_is_flagged(self, pool):
        """CONTRACT: old contradiction pairs are flagged even with no member
        anchored in the newest window. Fails on the ef429f4 baseline."""
        data = await _seed_scale_dataset(pool)

        flagged = {frozenset(pair) for pair in await find_contradictions(pool)}
        assert frozenset({data.contra2_a, data.contra2_b}) in flagged
        assert await _relationship_exists(
            pool, "contradicts", data.contra2_a, data.contra2_b
        )


class TestDryRunSafetyAtScale:
    """Dry-run previews write no cursor, repeat identically, show the next
    live page, and mutate nothing — coverage progress comes only from live
    operations on the isolated database."""

    async def test_repeated_previews_match_next_live_page_without_progressing(self, pool):
        data = await _seed_scale_dataset(pool)

        preview1 = await consolidate(pool, dry_run=True)
        preview2 = await consolidate(pool, dry_run=True)

        for report in (preview1, preview2):
            assert not report.skipped
            assert report.errors == []
            # Dry-run skips replay and access-log pruning entirely.
            assert report.access_logs_pruned == 0
            assert report.replay_rows_done == 0
            assert report.replay_claims_written == 0

        # Repeated previews are identical: a preview neither mutates nor
        # consumes rotation progress, so both show the same next live page.
        assert set(preview2.decayed) == set(preview1.decayed)
        assert set(preview2.duplicates_merged) == set(preview1.duplicates_merged)
        assert {
            frozenset(pair) for pair in preview2.contradictions_flagged
        } == {frozenset(pair) for pair in preview1.contradictions_flagged}

        # The previews mutated nothing.
        assert await pool.fetchval(
            "SELECT count(*) FROM memories WHERE status = 'active'"
        ) == data.total_active
        assert await pool.fetchval(
            "SELECT count(*) FROM memories WHERE status != 'active'"
        ) == 0
        assert await pool.fetchval("SELECT count(*) FROM memory_relationships") == 0

        # The next live call processes exactly the previewed page: had either
        # preview advanced the scan, this live call would report different
        # candidates. Coverage progress therefore comes only from live calls.
        live = await consolidate(pool)
        assert live.errors == []
        assert set(live.decayed) == set(preview1.decayed)
        assert set(live.duplicates_merged) == set(preview1.duplicates_merged)
        assert {
            frozenset(pair) for pair in live.contradictions_flagged
        } == {frozenset(pair) for pair in preview1.contradictions_flagged}

        # The live call — not the previews — produced the mutations, and
        # exactly what the preview listed: each previewed duplicate pair's
        # loser is now archived (keeper untouched, higher confidence kept),
        # and each previewed contradiction pair gained a contradicts row.
        for kept, archived in preview1.duplicates_merged:
            assert (await get_memory(pool, archived)).status == MemoryStatus.archived
            assert (await get_memory(pool, kept)).status == MemoryStatus.active
            assert await _relationship_exists(pool, "supersedes", kept, archived)
        for id_a, id_b in preview1.contradictions_flagged:
            assert await _relationship_exists(pool, "contradicts", id_a, id_b)
        # Decay remains review-only through consolidate: reported, not applied.
        for memory_id in live.decayed:
            assert (await get_memory(pool, memory_id)).status == MemoryStatus.active
        # No filler was pulled into any action at scale.
        assert await pool.fetchval(
            "SELECT count(*) FROM memories WHERE status = 'archived'"
            " AND content LIKE 'Routine ops note%'"
        ) == 0

    async def test_run_decay_dry_run_with_apply_is_rejected(self, pool):
        with pytest.raises(ValueError):
            await run_decay(pool, dry_run=True, apply=True)
