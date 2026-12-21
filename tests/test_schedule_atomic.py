"""Atomic consolidation schedule claim and terminal-ownership guarantees.

Companion to the per-owner gate tests in test_consolidation_schedule.py; this
file covers the second-round #20 gaps:

- due-check + claim is atomic under a short row-lock transaction, with the
  refusal decided by a recheck against committed state (and first-ever
  claims serialized too),
- only the owning attempt can record its outcome — a racing skip can never
  overwrite a successful owner's cooldown,
- claim/outcome writes use dedicated raw pool connections and never disturb
  the ambient identity-bound connection (no pool starvation, no accidental
  join with a caller's transaction),
- the actually-global sub-passes (replay, pruning) follow their own
  deployment-wide gate instead of running on every owner's pass,
- failed / partial / lock-skipped attempts do not refresh the success health
  metric.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

import weft.consolidation as consolidation
from weft.auth import current_user_id
from weft.consolidation import (
    _GLOBAL_MAINTENANCE_KEY,
    _claim_global_maintenance_slot,
    _claim_schedule_slot,
    _record_attempt_outcome,
    _record_gate_outcome,
    RUN_STATUS_COMPLETED,
    RUN_STATUS_FAILED,
    RUN_STATUS_LOCK_SKIPPED,
    RUN_STATUS_PARTIAL,
    RUN_STATUS_RUNNING,
    ConsolidationReport,
    consolidate_if_due,
    consolidation_schedule_key,
    latest_consolidation_finished_at,
    record_consolidation_run,
    should_consolidate,
)
from weft.db.connection import _current_conn
from weft.store import get_metadata, set_metadata


def _report(**overrides) -> ConsolidationReport:
    return ConsolidationReport(**overrides)


def _completed_meta(minutes_ago: float) -> dict:
    finished_at = (
        datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
    ).isoformat()
    return {
        "status": RUN_STATUS_COMPLETED,
        "started_at": finished_at,
        "finished_at": finished_at,
        "ran_at": finished_at,
        "memories_processed": 0,
    }


def _running_meta(started_minutes_ago: float, attempt_id: str | None = None) -> dict:
    started_at = (
        datetime.now(timezone.utc) - timedelta(minutes=started_minutes_ago)
    ).isoformat()
    meta = {"status": RUN_STATUS_RUNNING, "started_at": started_at}
    if attempt_id is not None:
        meta["attempt_id"] = attempt_id
    return meta


async def _clear_schedule_rows(pool) -> None:
    await pool.execute(
        "DELETE FROM weft_metadata WHERE key LIKE $1 OR key = $2",
        "consolidation_schedule.%",
        _GLOBAL_MAINTENANCE_KEY,
    )


@pytest.fixture
async def clean_schedules(pool):
    await _clear_schedule_rows(pool)
    yield
    await _clear_schedule_rows(pool)


# --- Atomic claim: due-check + claim under the row lock ---


async def test_concurrent_claims_exactly_one_wins(pool, clean_schedules):
    """N concurrent claims on a stale record: exactly one claim wins."""
    await set_metadata(
        pool, consolidation_schedule_key("atomic-owner"), _completed_meta(25 * 60),
    )

    results = await asyncio.gather(*(
        _claim_schedule_slot(pool, owner="atomic-owner", interval_hours=24)
        for _ in range(6)
    ))

    claimed = [r for r in results if r[0]]
    assert len(claimed) == 1, f"exactly one claim must win: {results}"
    attempt_id = claimed[0][2]
    assert attempt_id

    refused_reasons = {r[1] for r in results if not r[0]}
    assert refused_reasons == {"another consolidation is running"}
    refused_ids = {r[2] for r in results if not r[0]}
    assert refused_ids == {None}

    meta = await get_metadata(pool, consolidation_schedule_key("atomic-owner"))
    assert meta["status"] == RUN_STATUS_RUNNING
    assert meta["attempt_id"] == attempt_id


async def test_concurrent_claims_on_absent_row_exactly_one_wins(pool, clean_schedules):
    """First-ever claims (no row yet) serialize via the placeholder guard."""
    results = await asyncio.gather(*(
        _claim_schedule_slot(pool, owner="fresh-owner", interval_hours=24)
        for _ in range(6)
    ))

    claimed = [r for r in results if r[0]]
    assert len(claimed) == 1, f"exactly one claim must win: {results}"
    meta = await get_metadata(pool, consolidation_schedule_key("fresh-owner"))
    assert meta["status"] == RUN_STATUS_RUNNING
    assert meta["attempt_id"] == claimed[0][2]


async def test_claim_recheck_refuses_on_committed_state(pool, clean_schedules):
    """A fresh running marker is refused at the recheck; the marker is unchanged."""
    seeded = _running_meta(started_minutes_ago=1.0, attempt_id="live-attempt")
    await set_metadata(pool, consolidation_schedule_key("live-owner"), seeded)

    claimed, reason, attempt_id = await _claim_schedule_slot(
        pool, owner="live-owner", interval_hours=24,
    )

    assert claimed is False
    assert reason == "another consolidation is running"
    assert attempt_id is None
    meta = await get_metadata(pool, consolidation_schedule_key("live-owner"))
    assert meta == seeded


async def test_claim_refusal_uses_gate_reasons(pool, clean_schedules):
    """Completed-recent and failed-backoff refusals surface their reasons."""
    await set_metadata(
        pool, consolidation_schedule_key("recent-owner"), _completed_meta(60),
    )
    claimed, reason, _ = await _claim_schedule_slot(
        pool, owner="recent-owner", interval_hours=24,
    )
    assert claimed is False
    assert "recently" in reason

    await set_metadata(pool, consolidation_schedule_key("recent-owner"), {
        "status": RUN_STATUS_FAILED,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "ran_at": datetime.now(timezone.utc).isoformat(),
    })
    claimed, reason, _ = await _claim_schedule_slot(
        pool, owner="recent-owner", interval_hours=24,
    )
    assert claimed is False
    assert "retrying after backoff" in reason


async def test_stale_running_marker_claim_takeover(pool, clean_schedules):
    """A crashed process's stale marker is taken over with a fresh attempt."""
    await set_metadata(
        pool,
        consolidation_schedule_key("crashed-owner"),
        _running_meta(started_minutes_ago=31, attempt_id="dead-attempt"),
    )

    claimed, reason, attempt_id = await _claim_schedule_slot(
        pool, owner="crashed-owner", interval_hours=24,
    )

    assert claimed is True
    assert reason == ""
    assert attempt_id and attempt_id != "dead-attempt"
    meta = await get_metadata(pool, consolidation_schedule_key("crashed-owner"))
    assert meta["attempt_id"] == attempt_id
    assert meta["status"] == RUN_STATUS_RUNNING


# --- Terminal ownership protection ---


async def test_foreign_attempt_cannot_terminalize(pool, clean_schedules):
    """An outcome from a non-owning attempt is refused and changes nothing."""
    await set_metadata(
        pool,
        consolidation_schedule_key("owning-owner"),
        _running_meta(started_minutes_ago=0.0, attempt_id="real-attempt"),
    )

    written = await _record_attempt_outcome(
        pool, owner="owning-owner", attempt_id="racing-skip",
        status=RUN_STATUS_LOCK_SKIPPED,
    )

    assert written is False
    meta = await get_metadata(pool, consolidation_schedule_key("owning-owner"))
    assert meta["attempt_id"] == "real-attempt"
    assert meta["status"] == RUN_STATUS_RUNNING


async def test_owning_attempt_terminalizes(pool, clean_schedules):
    """The owning attempt records its terminal outcome with its attempt id."""
    await set_metadata(
        pool,
        consolidation_schedule_key("finish-owner"),
        _running_meta(started_minutes_ago=2.0, attempt_id="mine"),
    )

    written = await _record_attempt_outcome(
        pool, owner="finish-owner", attempt_id="mine",
        status=RUN_STATUS_COMPLETED, memories_processed=7,
    )

    assert written is True
    meta = await get_metadata(pool, consolidation_schedule_key("finish-owner"))
    assert meta["status"] == RUN_STATUS_COMPLETED
    assert meta["memories_processed"] == 7
    assert "finished_at" in meta


async def test_completed_cooldown_survives_racing_skip(pool, clean_schedules):
    """The successful owner's cooldown cannot be overwritten by a racing skip.

    Layer 1: while a claim is live, a racing skip cannot even claim. Layer 2:
    its outcome write is refused (foreign attempt id). The completed record
    — and the full-interval suppression it carries — stays intact.
    """
    owner = "cooldown-owner"
    claimed, _, attempt_id = await _claim_schedule_slot(
        pool, owner=owner, interval_hours=24,
    )
    assert claimed is True

    # Racing skip attempt: refused at claim time (recheck sees the live marker).
    claimed2, reason2, attempt2 = await _claim_schedule_slot(
        pool, owner=owner, interval_hours=24,
    )
    assert claimed2 is False
    assert attempt2 is None
    assert "running" in reason2

    # Racing skip terminalize: refused at write time (foreign attempt id).
    written = await _record_attempt_outcome(
        pool, owner=owner, attempt_id="racing-skip-attempt",
        status=RUN_STATUS_LOCK_SKIPPED,
    )
    assert written is False

    # The real attempt completes.
    written = await _record_attempt_outcome(
        pool, owner=owner, attempt_id=attempt_id,
        status=RUN_STATUS_COMPLETED, memories_processed=5,
    )
    assert written is True

    # And a late racing skip still cannot downgrade the completed record.
    written = await _record_attempt_outcome(
        pool, owner=owner, attempt_id="racing-skip-attempt",
        status=RUN_STATUS_LOCK_SKIPPED,
    )
    assert written is False

    meta = await get_metadata(pool, consolidation_schedule_key(owner))
    assert meta["status"] == RUN_STATUS_COMPLETED
    assert meta["memories_processed"] == 5
    assert await should_consolidate(pool, user_id=owner) is False


# --- Global maintenance separation ---


async def test_global_maintenance_not_run_when_gate_recent(pool, clean_schedules, monkeypatch):
    """A recent global run keeps global maintenance off the owner's pass."""
    global_meta = _completed_meta(30)
    await set_metadata(pool, _GLOBAL_MAINTENANCE_KEY, global_meta)

    sentinel = AsyncMock(return_value=_report())
    monkeypatch.setattr(consolidation, "consolidate", sentinel)

    result = await consolidate_if_due(pool, user_id="glob-owner")

    assert result["ran"] is True
    assert sentinel.await_args.kwargs.get("include_global_maintenance") is False
    # The pass did not touch the global gate record.
    meta = await get_metadata(pool, _GLOBAL_MAINTENANCE_KEY)
    assert meta == global_meta


async def test_global_maintenance_runs_and_records_when_gate_due(pool, clean_schedules, monkeypatch):
    """With the global gate due, the owner's pass includes and records it."""
    sentinel = AsyncMock(return_value=_report(replay_rows_done=4, access_logs_pruned=2))
    monkeypatch.setattr(consolidation, "consolidate", sentinel)

    result = await consolidate_if_due(pool, user_id="glob-owner")

    assert result["ran"] is True
    assert sentinel.await_args.kwargs.get("include_global_maintenance") is True
    meta = await get_metadata(pool, _GLOBAL_MAINTENANCE_KEY)
    assert meta["status"] == RUN_STATUS_COMPLETED
    assert meta["memories_processed"] == 6


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        ("Decay failed: boom", RUN_STATUS_COMPLETED),
        ("Duplicate detection failed: boom", RUN_STATUS_COMPLETED),
        ("Aggregation replay failed: boom", RUN_STATUS_PARTIAL),
        ("Access log pruning failed: boom", RUN_STATUS_PARTIAL),
    ],
)
async def test_global_outcome_only_counts_global_errors(
    pool, clean_schedules, monkeypatch, error, expected_status,
):
    """Owner-scoped sub-pass failures don't fail the global gate; global ones do."""
    sentinel = AsyncMock(return_value=_report(errors=[error]))
    monkeypatch.setattr(consolidation, "consolidate", sentinel)

    result = await consolidate_if_due(pool, user_id="glob-owner")

    assert result["ran"] is True
    meta = await get_metadata(pool, _GLOBAL_MAINTENANCE_KEY)
    assert meta["status"] == expected_status


async def test_lock_skipped_pass_records_no_global_success(pool, clean_schedules, monkeypatch):
    """A pass skipped by the advisory lock must not claim global success.

    The global slot it held goes to lock_skipped (short backoff), so no
    completed record appears and the next global attempt is not due yet.
    """
    sentinel = AsyncMock(return_value=_report(skipped=True))
    monkeypatch.setattr(consolidation, "consolidate", sentinel)

    result = await consolidate_if_due(pool, user_id="glob-owner")

    assert result["ran"] is False
    meta = await get_metadata(pool, _GLOBAL_MAINTENANCE_KEY)
    assert meta is not None
    assert meta["status"] == RUN_STATUS_LOCK_SKIPPED
    assert "last_success_at" not in meta

    claimed, reason, _ = await _claim_global_maintenance_slot(pool, interval_hours=24)
    assert claimed is False
    assert "retrying after backoff" in reason


# --- Deterministic cross-owner race regressions (global gate) ---


async def test_concurrent_global_claims_exactly_one_wins(pool, clean_schedules):
    """The confirmed race: two owners reading the global gate as due.

    With the atomic claim, concurrent claimers serialize on the global row
    lock and exactly one wins; the rest are refused at the recheck, so no
    second pass can re-read the gate as due and double-execute global
    maintenance before the first terminalizes.
    """
    results = await asyncio.gather(*(
        _claim_global_maintenance_slot(pool, interval_hours=24)
        for _ in range(6)
    ))

    claimed = [r for r in results if r[0]]
    assert len(claimed) == 1, f"exactly one global claim must win: {results}"
    refused_reasons = {r[1] for r in results if not r[0]}
    assert refused_reasons == {"another consolidation is running"}
    meta = await get_metadata(pool, _GLOBAL_MAINTENANCE_KEY)
    assert meta["status"] == RUN_STATUS_RUNNING
    assert meta["attempt_id"] == claimed[0][2]


async def test_live_global_claim_excludes_other_owners_pass(pool, clean_schedules, monkeypatch):
    """While one owner holds the global slot, another owner's pass excludes it.

    Deterministic reproduction of the reported interleaving (owner B reads
    global due after owner A claimed but before A terminalizes): B's claim
    is refused at the recheck, B's pass runs owner work only, and the
    marker A holds is left untouched.
    """
    claimed, _, attempt_id = await _claim_global_maintenance_slot(
        pool, interval_hours=24,
    )
    assert claimed is True

    sentinel = AsyncMock(return_value=_report())
    monkeypatch.setattr(consolidation, "consolidate", sentinel)

    result = await consolidate_if_due(pool, user_id="glob-owner-b")

    # B still runs its owner pass — just without the global sub-passes.
    assert result["ran"] is True
    assert sentinel.await_args.kwargs.get("include_global_maintenance") is False

    meta = await get_metadata(pool, _GLOBAL_MAINTENANCE_KEY)
    assert meta["status"] == RUN_STATUS_RUNNING
    assert meta["attempt_id"] == attempt_id


async def test_global_outcome_guarded_by_attempt_ownership(pool, clean_schedules):
    """Only the global slot's owning attempt can terminalize it."""
    claimed, _, attempt_id = await _claim_global_maintenance_slot(
        pool, interval_hours=24,
    )
    assert claimed is True

    # A racing outcome from another owner's attempt is refused.
    written = await _record_gate_outcome(
        pool, key=_GLOBAL_MAINTENANCE_KEY, attempt_id="other-owner-attempt",
        status=RUN_STATUS_COMPLETED,
    )
    assert written is False

    # The owner lands its outcome — including the success stamp.
    written = await _record_gate_outcome(
        pool, key=_GLOBAL_MAINTENANCE_KEY, attempt_id=attempt_id,
        status=RUN_STATUS_COMPLETED, memories_processed=9,
    )
    assert written is True

    meta = await get_metadata(pool, _GLOBAL_MAINTENANCE_KEY)
    assert meta["status"] == RUN_STATUS_COMPLETED
    assert meta["memories_processed"] == 9
    assert "last_success_at" in meta

    # And a late racing outcome cannot downgrade the completed record.
    written = await _record_gate_outcome(
        pool, key=_GLOBAL_MAINTENANCE_KEY, attempt_id="other-owner-attempt",
        status=RUN_STATUS_LOCK_SKIPPED,
    )
    assert written is False
    meta = await get_metadata(pool, _GLOBAL_MAINTENANCE_KEY)
    assert meta["status"] == RUN_STATUS_COMPLETED


async def test_replay_and_pruning_skipped_when_gate_off(pool, monkeypatch):
    """include_global_maintenance=False skips both global subsystems for real."""
    replay_calls: list[bool] = []

    async def fake_replay(pool_, **kwargs):
        replay_calls.append(True)
        raise AssertionError("replay must not run when gated off")

    monkeypatch.setattr("weft.replay_executor.run_replay_executor_batch", fake_replay)

    report = await consolidation.consolidate(pool, include_global_maintenance=False)
    assert replay_calls == []
    assert report.replay_rows_done == 0
    assert report.access_logs_pruned == 0


# --- Success health metric ignores failures ---


async def test_health_metric_counts_only_completions(pool, clean_schedules):
    """latest_consolidation_finished_at reflects the last SUCCESS, not attempts."""
    success_at = datetime.now(timezone.utc) - timedelta(hours=2)
    await set_metadata(pool, consolidation_schedule_key("health-owner"), {
        "status": RUN_STATUS_COMPLETED,
        "finished_at": success_at.isoformat(),
        "ran_at": success_at.isoformat(),
    })

    latest = await latest_consolidation_finished_at(pool)
    assert latest == success_at

    # A failure two minutes ago must NOT refresh the success metric.
    failed_at = datetime.now(timezone.utc) - timedelta(minutes=2)
    await set_metadata(pool, consolidation_schedule_key("health-owner-2"), {
        "status": RUN_STATUS_FAILED,
        "finished_at": failed_at.isoformat(),
        "ran_at": failed_at.isoformat(),
    })
    await set_metadata(pool, consolidation_schedule_key("health-owner-3"), {
        "status": RUN_STATUS_PARTIAL,
        "finished_at": failed_at.isoformat(),
    })
    await set_metadata(pool, consolidation_schedule_key("health-owner-4"), {
        "status": RUN_STATUS_LOCK_SKIPPED,
        "finished_at": failed_at.isoformat(),
    })

    latest = await latest_consolidation_finished_at(pool)
    assert latest == success_at


async def test_health_metric_none_without_completions(pool, clean_schedules):
    """Only-failure deployments report no successful consolidation."""
    now_iso = datetime.now(timezone.utc).isoformat()
    await set_metadata(pool, consolidation_schedule_key("only-fail-owner"), {
        "status": RUN_STATUS_FAILED,
        "finished_at": now_iso,
        "ran_at": now_iso,
    })
    await set_metadata(pool, consolidation_schedule_key("only-fail-owner-2"), {
        "status": RUN_STATUS_RUNNING,
        "started_at": now_iso,
    })

    assert await latest_consolidation_finished_at(pool) is None


async def test_failed_attempt_does_not_move_health_metric(pool, clean_schedules, monkeypatch):
    """End-to-end: a crashed auto pass leaves the success metric untouched."""
    success_at = datetime.now(timezone.utc) - timedelta(hours=1)
    await set_metadata(pool, consolidation_schedule_key("crash-health-owner"), {
        "status": RUN_STATUS_COMPLETED,
        "finished_at": success_at.isoformat(),
        "ran_at": success_at.isoformat(),
    })

    async def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(consolidation, "consolidate", boom)
    result = await consolidate_if_due(pool, user_id="crash-failing-owner")
    assert result["ran"] is False
    assert "boom" in result["skipped_reason"]

    # The failed attempt is recorded on its own schedule, but the health
    # metric still shows the last successful completion.
    meta = await get_metadata(pool, consolidation_schedule_key("crash-failing-owner"))
    assert meta["status"] == RUN_STATUS_FAILED
    assert await latest_consolidation_finished_at(pool) == success_at


# --- Identity binding and connection hygiene ---


async def test_explicit_user_id_binds_pass_identity(pool, clean_schedules, monkeypatch):
    """An explicit user_id schedules AND executes as that owner — never a split scope."""
    captured: dict[str, str | None] = {}
    prior_token = current_user_id.set("ambient-owner")
    try:
        async def capture_identity(*args, **kwargs):
            captured["identity"] = current_user_id.get()
            return _report()

        monkeypatch.setattr(consolidation, "consolidate", capture_identity)

        result = await consolidate_if_due(pool, user_id="bound-owner")
        assert result["ran"] is True
        assert captured["identity"] == "bound-owner"
    finally:
        current_user_id.reset(prior_token)

    # The claim/outcome landed on the bound owner's schedule only.
    meta = await get_metadata(pool, consolidation_schedule_key("bound-owner"))
    assert meta is not None and meta["status"] == RUN_STATUS_COMPLETED
    assert await get_metadata(pool, consolidation_schedule_key("ambient-owner")) is None


async def test_ambient_identity_restored_after_pass(pool, clean_schedules, monkeypatch):
    """The identity binding is released when the scheduled pass finishes."""
    async def noop_pass(*args, **kwargs):
        return _report()

    monkeypatch.setattr(consolidation, "consolidate", noop_pass)
    prior_token = current_user_id.set("ambient-owner")
    try:
        await consolidate_if_due(pool, user_id="other-owner")
        assert current_user_id.get() == "ambient-owner"
    finally:
        current_user_id.reset(prior_token)


async def test_claim_leaves_ambient_connection_binding_alone(pool, clean_schedules):
    """Claims run on their own raw connection — never the identity-bound one.

    If the claim routed through acquire(), it would join the ambient bound
    connection (its transaction and row locks) or fail outright on a
    non-connection sentinel; either way this test fails.
    """
    sentinel = object()
    token = _current_conn.set(sentinel)
    try:
        claimed, _, attempt_id = await _claim_schedule_slot(
            pool, owner="binding-owner", interval_hours=24,
        )
        assert claimed is True
        assert attempt_id
        assert _current_conn.get() is sentinel
    finally:
        _current_conn.reset(token)


# --- last_success_at preservation ---


async def test_success_then_failure_preserves_last_success(pool, clean_schedules):
    """A failed attempt after a success keeps the success timestamp visible.

    The prior success must survive the running marker and the failed
    outcome — health surfaces must not conclude 'no consolidation ever
    succeeded' just because a retry crashed.
    """
    success_at = datetime.now(timezone.utc) - timedelta(hours=1)
    await set_metadata(pool, consolidation_schedule_key("success-owner"), {
        "status": RUN_STATUS_COMPLETED,
        "finished_at": success_at.isoformat(),
        "ran_at": success_at.isoformat(),
        "last_success_at": success_at.isoformat(),
    })

    claimed, _, attempt_id = await _claim_schedule_slot(
        pool, owner="success-owner", interval_hours=24,
    )
    assert claimed is False  # completed 1h ago — inside the interval
    meta = await get_metadata(pool, consolidation_schedule_key("success-owner"))
    assert meta["last_success_at"] == success_at.isoformat()

    # Force the slot due, then fail the attempt.
    await _clear_schedule_rows(pool)
    await set_metadata(pool, consolidation_schedule_key("success-owner"), {
        "status": RUN_STATUS_COMPLETED,
        "started_at": success_at.isoformat(),
        "finished_at": (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(),
        "ran_at": success_at.isoformat(),
        "last_success_at": success_at.isoformat(),
    })
    claimed, _, attempt_id = await _claim_schedule_slot(
        pool, owner="success-owner", interval_hours=24,
    )
    assert claimed is True

    # The running marker carries the prior success forward.
    meta = await get_metadata(pool, consolidation_schedule_key("success-owner"))
    assert meta["status"] == RUN_STATUS_RUNNING
    assert meta["last_success_at"] == success_at.isoformat()

    written = await _record_attempt_outcome(
        pool, owner="success-owner", attempt_id=attempt_id,
        status=RUN_STATUS_FAILED,
    )
    assert written is True

    # The failed outcome carries the success stamp, and the health metric
    # still reports the original success — not the failure.
    meta = await get_metadata(pool, consolidation_schedule_key("success-owner"))
    assert meta["status"] == RUN_STATUS_FAILED
    assert meta["last_success_at"] == success_at.isoformat()
    assert await latest_consolidation_finished_at(pool) == success_at


async def test_manual_record_preserves_last_success(pool, clean_schedules):
    """record_consolidation_run (manual/force path) preserves the success stamp."""
    owner = "manual-owner"
    success_at = datetime.now(timezone.utc) - timedelta(hours=2)
    await set_metadata(pool, consolidation_schedule_key(owner), {
        "status": RUN_STATUS_COMPLETED,
        "finished_at": success_at.isoformat(),
        "ran_at": success_at.isoformat(),
        "last_success_at": success_at.isoformat(),
    })

    await record_consolidation_run(pool, status=RUN_STATUS_RUNNING, user_id=owner)
    meta = await get_metadata(pool, consolidation_schedule_key(owner))
    assert meta["status"] == RUN_STATUS_RUNNING
    assert meta["last_success_at"] == success_at.isoformat()

    await record_consolidation_run(
        pool, status=RUN_STATUS_PARTIAL, memories_processed=1, user_id=owner,
    )
    meta = await get_metadata(pool, consolidation_schedule_key(owner))
    assert meta["status"] == RUN_STATUS_PARTIAL
    assert meta["last_success_at"] == success_at.isoformat()

    await record_consolidation_run(
        pool, status=RUN_STATUS_COMPLETED, memories_processed=3, user_id=owner,
    )
    meta = await get_metadata(pool, consolidation_schedule_key(owner))
    assert meta["status"] == RUN_STATUS_COMPLETED
    # A real completion moves the stamp forward to its own finish time.
    new_stamp = datetime.fromisoformat(meta["last_success_at"])
    assert new_stamp > success_at
    assert await latest_consolidation_finished_at(pool) == new_stamp
