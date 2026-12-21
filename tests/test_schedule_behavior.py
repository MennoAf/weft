"""Consolidation scheduling behavior, exercised through the public API.

Covers ``consolidate_if_due`` / ``should_consolidate`` against real Postgres
metadata:

- a completed run suppresses only the owner that ran it, via ambient
  ``current_user_id`` contexts, and the suppression expires once the
  interval elapses,
- a crashed, partially failed, or advisory-lock-skipped run must not
  suppress the next attempt for the full interval.

Failure cases advance the clock to interval-hours-minus-one rather than
assuming an immediate retry: a short deliberate backoff after failure must
still yield a retry well before a completed run's suppression would expire.
These tests use only symbols present before the per-owner schedule keys, so
they collect unchanged against both the old and new scheduling code.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import weft.consolidation as consolidation
from weft.auth import current_user_id
from weft.consolidation import (
    _CONSOLIDATION_LOCK_ID,
    ConsolidationReport,
    consolidate_if_due,
    should_consolidate,
)


@asynccontextmanager
async def _as_owner(user_id: str):
    """Run the body inside one ``current_user_id`` context."""
    token = current_user_id.set(user_id)
    try:
        yield
    finally:
        current_user_id.reset(token)


class _ControlledDatetime(datetime):
    """``datetime`` stand-in whose ``now()`` reports the fake clock."""

    _clock: "_FakeClock | None" = None

    @classmethod
    def now(cls, tz=None):
        now = cls._clock._now
        return now if tz is None else now.astimezone(tz)


class _FakeClock:
    """Context manager pinning ``weft.consolidation``'s clock to a fake time.

    Both ``should_consolidate`` (elapsed check) and ``record_consolidation_run``
    (``ran_at`` stamp) read ``datetime.now`` from that module, so ``advance``
    moves the whole scheduling timeline deterministically.
    """

    def __init__(self, monkeypatch):
        self._monkeypatch = monkeypatch
        self._now = datetime.now(timezone.utc)

    def advance(self, **delta: float) -> None:
        self._now = self._now + timedelta(**delta)

    def __enter__(self) -> "_FakeClock":
        _ControlledDatetime._clock = self
        self._monkeypatch.setattr(consolidation, "datetime", _ControlledDatetime)
        return self

    def __exit__(self, *exc) -> bool:
        _ControlledDatetime._clock = None
        return False


# Failure cases advance the clock to interval-hours-minus-one: the fix may
# deliberately use a short backoff, so retry is never assumed to be immediate
# — only that it is possible again *before* a completed run's suppression
# would have expired.
_HOURS_BEFORE_INTERVAL = 23


async def test_current_user_id_contexts_scope_suppression(pool):
    """Ambient identities isolate suppression: owner A's run leaves B due."""
    async with _as_owner("ctx-owner-a"):
        result_a = await consolidate_if_due(pool)
        assert result_a["ran"] is True, f"expected a first run for owner A: {result_a}"
        assert await should_consolidate(pool) is False, (
            "own successful run must suppress the next attempt"
        )

    async with _as_owner("ctx-owner-b"):
        assert await should_consolidate(pool) is True, (
            "owner B must stay due after owner A's successful run"
        )
        result_b = await consolidate_if_due(pool)
        assert result_b["ran"] is True, (
            f"owner B must be able to run after owner A's success: {result_b}"
        )


async def test_crash_retries_within_interval_via_clock(pool, monkeypatch):
    """An exception mid-run leaves the schedule due again within the interval."""
    async with _as_owner("ctx-crash-owner"):
        async def boom(*args, **kwargs):
            raise RuntimeError("boom")

        with monkeypatch.context() as m:
            m.setattr(consolidation, "consolidate", boom)
            result = await consolidate_if_due(pool)
        assert result["ran"] is False
        assert "error" in result["skipped_reason"]

        with _FakeClock(monkeypatch) as clock:
            clock.advance(hours=_HOURS_BEFORE_INTERVAL)
            assert await should_consolidate(pool) is True, (
                "a crashed run must not suppress retry for the full interval"
            )
            retry = await consolidate_if_due(pool)
            assert retry["ran"] is True, f"expected a retry after crash: {retry}"


async def test_partial_failure_retries_within_interval_via_clock(pool, monkeypatch):
    """A run finishing with sub-pass errors stays due within the interval."""
    partial_report = ConsolidationReport(errors=["replay sub-pass failed"])

    async with _as_owner("ctx-partial-owner"):
        async def partial_run(*args, **kwargs):
            return partial_report

        with monkeypatch.context() as m:
            m.setattr(consolidation, "consolidate", partial_run)
            result = await consolidate_if_due(pool)
        assert result["ran"] is True
        assert result["errors"], "partial failure must be surfaced to the caller"

        with _FakeClock(monkeypatch) as clock:
            clock.advance(hours=_HOURS_BEFORE_INTERVAL)
            assert await should_consolidate(pool) is True, (
                "a partially failed run must not suppress retry for the full interval"
            )


async def test_real_advisory_lock_skip_retries_within_interval(pool, monkeypatch):
    """A run skipped by the real consolidation advisory lock (not a mock)
    must not suppress retry for the full interval."""
    async with pool.acquire() as holder:
        await holder.execute("SELECT pg_advisory_lock($1)", _CONSOLIDATION_LOCK_ID)
        try:
            async with _as_owner("ctx-lock-owner"):
                skipped = await consolidate_if_due(pool)
        finally:
            await holder.execute(
                "SELECT pg_advisory_unlock($1)", _CONSOLIDATION_LOCK_ID
            )
        assert skipped["ran"] is False, (
            f"a lock-held run must not claim it ran: {skipped}"
        )

        with _FakeClock(monkeypatch) as clock:
            clock.advance(hours=_HOURS_BEFORE_INTERVAL)
            assert await should_consolidate(pool) is True, (
                "a lock-skipped run must not suppress retry for the full interval"
            )
            retry = await consolidate_if_due(pool)
            assert retry["ran"] is True, f"expected a retry after lock skip: {retry}"


async def test_success_suppression_elapses_after_interval(pool, monkeypatch):
    """A completed run suppresses through the interval, then becomes due."""
    async with _as_owner("ctx-expiry-owner"):
        assert (await consolidate_if_due(pool))["ran"] is True
        with _FakeClock(monkeypatch) as clock:
            clock.advance(hours=23)
            assert await should_consolidate(pool) is False, (
                "suppression must still hold just inside the interval"
            )
            clock.advance(hours=2)
            assert await should_consolidate(pool) is True, (
                "suppression must end once the interval has fully elapsed"
            )
