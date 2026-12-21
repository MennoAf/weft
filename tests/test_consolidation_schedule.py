"""Per-owner consolidation schedule gate.

Covers the schedule contract introduced with the per-owner gate:

- each owner has an isolated schedule (no shared global gate),
- failed / partial / lock-skipped attempts defer retries by a short backoff
  instead of the full interval,
- a fresh run-start marker blocks concurrent double runs, a stale one is
  taken over,
- a dry-run preview neither consumes the schedule nor writes a marker,
- the effective owner is resolved from ambient identity when no explicit
  user_id is passed.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from unittest.mock import AsyncMock

import weft.consolidation as consolidation
from weft.consolidation import (
    RUN_STATUS_COMPLETED,
    RUN_STATUS_FAILED,
    RUN_STATUS_LOCK_SKIPPED,
    RUN_STATUS_PARTIAL,
    RUN_STATUS_RUNNING,
    ConsolidationReport,
    consolidate_if_due,
    consolidation_schedule_key,
    should_consolidate,
)
from weft.store import get_metadata, set_metadata


async def _seed_schedule(pool, user_id: str, meta: dict) -> None:
    await set_metadata(pool, consolidation_schedule_key(user_id), meta)


def _backdated_meta(status: str, minutes_ago: float) -> dict:
    finished_at = (
        datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
    ).isoformat()
    return {
        "status": status,
        "started_at": finished_at,
        "finished_at": finished_at,
        "ran_at": finished_at,
        "memories_processed": 0,
    }


def _report(**overrides) -> ConsolidationReport:
    return ConsolidationReport(**overrides)


# --- Per-owner schedule isolation ---


async def test_owners_have_independent_schedules(pool):
    """One owner's recent completed run does not suppress another owner's."""
    await _seed_schedule(pool, "owner-a", _backdated_meta(RUN_STATUS_COMPLETED, 60))

    assert await should_consolidate(pool, user_id="owner-a") is False
    assert await should_consolidate(pool, user_id="owner-b") is True


async def test_run_for_one_owner_leaves_other_owner_due(pool):
    """consolidate_if_due records only the pass owner's schedule."""
    result = await consolidate_if_due(pool, user_id="owner-a")
    assert result["ran"] is True, f"Expected consolidation to run: {result}"

    assert await should_consolidate(pool, user_id="owner-a") is False
    assert await should_consolidate(pool, user_id="owner-b") is True


# --- Failed / partial / lock-skipped: backoff, not full cooldown ---


async def _failed_attempt(pool, monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("consolidation exploded")

    monkeypatch.setattr(consolidation, "consolidate", boom)
    return await consolidate_if_due(pool, user_id="retry-owner")


async def test_failed_attempt_records_failed_not_completed(pool, monkeypatch):
    """A crashed pass leaves a failed marker, not a completed one."""
    result = await _failed_attempt(pool, monkeypatch)

    assert result["ran"] is False
    assert "consolidation exploded" in result["skipped_reason"]
    meta = await get_metadata(pool, consolidation_schedule_key("retry-owner"))
    assert meta["status"] == RUN_STATUS_FAILED
    assert "finished_at" in meta


async def test_failed_attempt_retries_after_backoff(pool, monkeypatch):
    """A failed attempt is due again shortly — not after the full interval."""
    result = await _failed_attempt(pool, monkeypatch)
    assert result["ran"] is False

    # Inside the backoff window: not yet due.
    assert await should_consolidate(pool, user_id="retry-owner") is False

    # Backdate past the backoff (61 min << the 24h interval): due again.
    await _seed_schedule(
        pool, "retry-owner", _backdated_meta(RUN_STATUS_FAILED, minutes_ago=61),
    )
    assert await should_consolidate(pool, user_id="retry-owner") is True


async def test_partial_pass_retries_after_backoff(pool, monkeypatch):
    """A pass with subsystem errors is recorded partial and retried soon."""

    async def partial_run(*args, **kwargs):
        return _report(errors=["Decay failed: boom"])

    monkeypatch.setattr(consolidation, "consolidate", partial_run)
    result = await consolidate_if_due(pool, user_id="partial-owner")

    assert result["ran"] is True
    assert result["errors"] == ["Decay failed: boom"]
    meta = await get_metadata(pool, consolidation_schedule_key("partial-owner"))
    assert meta["status"] == RUN_STATUS_PARTIAL

    # Backdate past the backoff: due again despite the 24h interval.
    await _seed_schedule(
        pool, "partial-owner", _backdated_meta(RUN_STATUS_PARTIAL, minutes_ago=61),
    )
    assert await should_consolidate(pool, user_id="partial-owner") is True


async def test_lock_skipped_attempt_retries_after_backoff(pool, monkeypatch):
    """A lock-skipped pass is not recorded as a successful full-interval run."""

    async def lock_skipped_run(*args, **kwargs):
        return _report(skipped=True)

    monkeypatch.setattr(consolidation, "consolidate", lock_skipped_run)
    result = await consolidate_if_due(pool, user_id="lock-owner")

    # Nothing ran for this owner, so the result must not claim a run.
    assert result["ran"] is False
    assert "running" in result["skipped_reason"]
    meta = await get_metadata(pool, consolidation_schedule_key("lock-owner"))
    assert meta["status"] == RUN_STATUS_LOCK_SKIPPED

    # Backdate past the backoff: due again despite the 24h interval.
    await _seed_schedule(
        pool, "lock-owner", _backdated_meta(RUN_STATUS_LOCK_SKIPPED, minutes_ago=61),
    )
    assert await should_consolidate(pool, user_id="lock-owner") is True


# --- Concurrent double-run prevention ---


async def test_fresh_running_marker_blocks_second_call(pool, monkeypatch):
    """A fresh run-start marker makes concurrent triggers skip without work."""
    await set_metadata(pool, consolidation_schedule_key("live-owner"), {
        "status": RUN_STATUS_RUNNING,
        "started_at": datetime.now(timezone.utc).isoformat(),
    })

    sentinel = AsyncMock(return_value=_report())
    monkeypatch.setattr(consolidation, "consolidate", sentinel)

    result = await consolidate_if_due(pool, user_id="live-owner")

    assert result["ran"] is False
    assert "running" in result["skipped_reason"]
    sentinel.assert_not_awaited()


async def test_stale_running_marker_is_taken_over(pool, monkeypatch):
    """A crashed process's stale run-start marker does not wedge the gate."""
    stale_started = (
        datetime.now(timezone.utc) - timedelta(minutes=31)
    ).isoformat()
    await set_metadata(pool, consolidation_schedule_key("crashed-owner"), {
        "status": RUN_STATUS_RUNNING,
        "started_at": stale_started,
    })

    sentinel = AsyncMock(return_value=_report())
    monkeypatch.setattr(consolidation, "consolidate", sentinel)

    result = await consolidate_if_due(pool, user_id="crashed-owner")

    assert result["ran"] is True
    sentinel.assert_awaited_once()
    meta = await get_metadata(pool, consolidation_schedule_key("crashed-owner"))
    assert meta["status"] == RUN_STATUS_COMPLETED


async def test_concurrent_if_due_runs_exactly_once(pool):
    """Two same-owner triggers racing end-to-end: exactly one executes."""
    results = await asyncio.gather(
        consolidate_if_due(pool, user_id="race-owner"),
        consolidate_if_due(pool, user_id="race-owner"),
    )

    ran_count = sum(1 for r in results if r.get("ran"))
    assert ran_count == 1, f"Expected exactly one run: {results}"
    assert await should_consolidate(pool, user_id="race-owner") is False


# --- Preview (dry-run) behavior ---


async def test_dry_run_does_not_consume_schedule(pool, monkeypatch):
    """A preview runs read-only and leaves the owner's schedule untouched."""
    sentinel = AsyncMock(return_value=_report())
    monkeypatch.setattr(consolidation, "consolidate", sentinel)

    result = await consolidate_if_due(pool, user_id="preview-owner", dry_run=True)

    assert result["ran"] is True
    assert result["dry_run"] is True
    sentinel.assert_awaited_once()
    assert sentinel.await_args.kwargs.get("dry_run") is True

    # No run-start marker, no completed record: still due for the real pass.
    assert await get_metadata(pool, consolidation_schedule_key("preview-owner")) is None
    assert await should_consolidate(pool, user_id="preview-owner") is True


async def test_dry_run_skips_when_not_due(pool):
    """A preview still respects another owner-independent due check."""
    await _seed_schedule(pool, "preview-owner", _backdated_meta(RUN_STATUS_COMPLETED, 60))

    result = await consolidate_if_due(pool, user_id="preview-owner", dry_run=True)

    assert result["ran"] is False
    assert "recently" in result["skipped_reason"]


# --- Owner resolution ---


async def test_ambient_owner_resolved_when_user_id_omitted(pool, monkeypatch):
    """Without user_id, the schedule keys off the ambient effective owner."""
    monkeypatch.setenv("WEFT_USER_ID", "ambient-owner")

    result = await consolidate_if_due(pool)
    assert result["ran"] is True, f"Expected consolidation to run: {result}"

    meta = await get_metadata(pool, consolidation_schedule_key("ambient-owner"))
    assert meta is not None
    assert meta["status"] == RUN_STATUS_COMPLETED
    assert await should_consolidate(pool, user_id="ambient-owner") is False


async def test_explicit_user_id_overrides_ambient(pool, monkeypatch):
    """An explicit user_id schedules that owner, not the ambient one."""
    monkeypatch.setenv("WEFT_USER_ID", "ambient-owner")

    await _seed_schedule(pool, "explicit-owner", _backdated_meta(RUN_STATUS_COMPLETED, 60))

    result = await consolidate_if_due(pool, user_id="explicit-owner")
    assert result["ran"] is False
    assert "recently" in result["skipped_reason"]


# --- Malformed / legacy record shapes fail open ---


async def test_malformed_record_is_due(pool):
    """A record without usable timestamps can never wedge the gate."""
    await _seed_schedule(pool, "broken-owner", {"status": "completed", "finished_at": "not-a-timestamp"})
    assert await should_consolidate(pool, user_id="broken-owner") is True

    await _seed_schedule(pool, "broken-owner", {"status": "mystery"})
    assert await should_consolidate(pool, user_id="broken-owner") is True


async def test_legacy_ran_at_record_is_respected(pool):
    """Pre-gate records (ran_at only, no explicit status) keep the interval."""
    await _seed_schedule(
        pool, "legacy-owner",
        {"ran_at": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()},
    )
    assert await should_consolidate(pool, user_id="legacy-owner") is False

    await _seed_schedule(
        pool, "legacy-owner",
        {"ran_at": (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()},
    )
    assert await should_consolidate(pool, user_id="legacy-owner") is True


@pytest.mark.parametrize(
    ("status", "minutes_ago", "expected_due"),
    [
        (RUN_STATUS_COMPLETED, 23 * 60, False),
        (RUN_STATUS_COMPLETED, 25 * 60, True),
        (RUN_STATUS_FAILED, 30, False),
        (RUN_STATUS_FAILED, 61, True),
        (RUN_STATUS_PARTIAL, 30, False),
        (RUN_STATUS_PARTIAL, 61, True),
        (RUN_STATUS_LOCK_SKIPPED, 30, False),
        (RUN_STATUS_LOCK_SKIPPED, 61, True),
    ],
)
async def test_status_backoff_matrix(pool, status, minutes_ago, expected_due):
    """Completed waits the full interval; other outcomes only the backoff."""
    await _seed_schedule(pool, "matrix-owner", _backdated_meta(status, minutes_ago))
    assert await should_consolidate(pool, user_id="matrix-owner") is expected_due
