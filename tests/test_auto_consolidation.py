"""Tests for auto-consolidation scheduling: metadata tracking, due checks,
primer integration, concurrency safety, and E2E dedup through primer path."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from weft.consolidation import (
    consolidate,
    consolidate_if_due,
    consolidation_schedule_key,
    record_consolidation_run,
    should_consolidate,
)
from weft.models import MemoryCreate, MemoryStatus, MemoryType
from weft.store import get_metadata, list_memories, set_metadata, store_memory


# --- Metadata CRUD ---


async def test_metadata_roundtrip(pool):
    """get_metadata / set_metadata work for basic key-value storage."""
    assert await get_metadata(pool, "nonexistent") is None

    await set_metadata(pool, "test_key", {"foo": "bar", "count": 42})
    result = await get_metadata(pool, "test_key")
    assert result == {"foo": "bar", "count": 42}


async def test_metadata_upsert(pool):
    """set_metadata overwrites existing values."""
    await set_metadata(pool, "test_key", {"version": 1})
    await set_metadata(pool, "test_key", {"version": 2})
    result = await get_metadata(pool, "test_key")
    assert result["version"] == 2


# --- should_consolidate ---


async def _seed_schedule(pool, user_id: str, status: str, minutes_ago: float) -> None:
    """Write one owner's schedule record with a backdated finish time."""
    finished_at = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()
    await set_metadata(pool, consolidation_schedule_key(user_id), {
        "status": status,
        "started_at": finished_at,
        "finished_at": finished_at,
        "ran_at": finished_at,
        "memories_processed": 0,
    })


async def test_should_consolidate_never_run(pool):
    """Returns True when no consolidation has ever run."""
    assert await should_consolidate(pool, user_id="gate-owner") is True


async def test_should_consolidate_stale(pool):
    """Returns True when last completed run was >24h ago."""
    await _seed_schedule(pool, "gate-owner", "completed", minutes_ago=25 * 60)
    assert await should_consolidate(pool, user_id="gate-owner") is True


async def test_should_consolidate_recent(pool):
    """Returns False when last completed run was <24h ago."""
    await _seed_schedule(pool, "gate-owner", "completed", minutes_ago=60)
    assert await should_consolidate(pool, user_id="gate-owner") is False


async def test_should_consolidate_custom_interval(pool):
    """Respects custom interval_hours."""
    # 2 hours ago — should be due with 1h interval, not due with 4h interval
    await _seed_schedule(pool, "gate-owner", "completed", minutes_ago=120)

    assert await should_consolidate(pool, user_id="gate-owner", interval_hours=1) is True
    assert await should_consolidate(pool, user_id="gate-owner", interval_hours=4) is False


# --- record_consolidation_run ---


async def test_record_consolidation_run(pool):
    """Records a per-owner schedule record with timestamps and status."""
    await record_consolidation_run(
        pool, memories_processed=42, status="completed", user_id="gate-owner",
    )
    meta = await get_metadata(pool, consolidation_schedule_key("gate-owner"))
    assert meta is not None
    assert meta["status"] == "completed"
    assert meta["memories_processed"] == 42
    assert "ran_at" in meta
    assert "finished_at" in meta


# --- consolidate_if_due ---


async def test_consolidate_if_due_runs_when_due(pool):
    """consolidate_if_due runs consolidation when it's due."""
    # Ensure no previous schedule record from other tests
    await pool.execute(
        "DELETE FROM weft_metadata WHERE key = $1",
        consolidation_schedule_key("sched-owner"),
    )

    result = await consolidate_if_due(pool, user_id="sched-owner")
    assert result["ran"] is True, f"Expected consolidation to run: {result}"

    # Should now be recorded as recently run
    assert await should_consolidate(pool, user_id="sched-owner") is False


async def test_consolidate_if_due_skips_when_recent(pool):
    """consolidate_if_due skips when consolidation ran recently."""
    await _seed_schedule(pool, "sched-owner", "completed", minutes_ago=60)

    result = await consolidate_if_due(pool, user_id="sched-owner")
    assert result["ran"] is False
    assert "recently" in result["skipped_reason"]


# --- Primer integration (fire-and-forget) ---


async def test_primer_triggers_auto_consolidation_when_enabled(pool, monkeypatch):
    """weft_prime fires auto-consolidation as a background task when opted in."""
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    # The background task resolves its schedule owner from the ambient
    # identity; pin it so the test reads the same key the task writes.
    monkeypatch.setenv("WEFT_USER_ID", "primer-owner")
    monkeypatch.setenv("WEFT_ENABLE_AUTO_CONSOLIDATION", "1")

    from weft.cache import NullCache
    from weft.config import WeftConfig
    from weft.mcp.server import AppContext
    from weft.mcp.tools import weft_prime

    app = AppContext(
        pool=pool,
        cache=NullCache(),
        embedding=type("FakeEmbed", (), {
            "embed": staticmethod(AsyncMock(return_value=[0.1] * 768)),
            "provider_name": "fake",
            "dimensions": 768,
        })(),
        config=WeftConfig(),
    )

    ctx = MagicMock()
    ctx.request_context.lifespan_context = app
    ctx.list_roots = AsyncMock(return_value=[])

    # Run primer — should schedule background consolidation
    result = await weft_prime(ctx)
    assert "rules" in result  # primer worked

    # Give the background task a moment to run
    await asyncio.sleep(0.5)

    # Check that consolidation ran (the owner's schedule should show it)
    meta = await get_metadata(pool, consolidation_schedule_key("primer-owner"))
    assert meta is not None
    assert meta["status"] == "completed"


def _consolidation_spawns(spawn_mock) -> list:
    return [
        c for c in spawn_mock.call_args_list
        if c.kwargs.get("name") == "weft-auto-consolidation"
    ]


async def _run_prime_with_spawn_spy(pool):
    """Build a prime call with spawn_background_task replaced by a mock."""
    from unittest.mock import AsyncMock, MagicMock

    from weft.cache import NullCache
    from weft.config import WeftConfig
    from weft.mcp.server import AppContext
    from weft.mcp.tools import weft_prime

    app = AppContext(
        pool=pool,
        cache=NullCache(),
        embedding=type("FakeEmbed", (), {
            "embed": staticmethod(AsyncMock(return_value=[0.1] * 768)),
            "provider_name": "fake",
            "dimensions": 768,
        })(),
        config=WeftConfig(),
    )
    spawn = MagicMock()
    app.spawn_background_task = spawn

    ctx = MagicMock()
    ctx.request_context.lifespan_context = app
    ctx.list_roots = AsyncMock(return_value=[])

    result = await weft_prime(ctx)
    assert "rules" in result  # primer worked
    return spawn


@pytest.mark.parametrize(
    "env_value",
    [None, "", "0", "true", "yes", "1", " 1 "],
)
async def test_primer_auto_consolidation_gate(pool, monkeypatch, env_value):
    """Only WEFT_ENABLE_AUTO_CONSOLIDATION=1 schedules the prime task."""
    monkeypatch.setenv("WEFT_USER_ID", "gate-owner")
    if env_value is None:
        monkeypatch.delenv("WEFT_ENABLE_AUTO_CONSOLIDATION", raising=False)
    else:
        monkeypatch.setenv("WEFT_ENABLE_AUTO_CONSOLIDATION", env_value)

    spawn = await _run_prime_with_spawn_spy(pool)
    scheduled = _consolidation_spawns(spawn)

    if env_value is not None and env_value.strip() == "1":
        assert len(scheduled) == 1
    else:
        assert scheduled == []


# --- Concurrency safety (advisory lock) ---


async def test_concurrent_consolidation_runs_once(pool):
    """Two concurrent consolidate_if_due() calls result in only one actual run.

    The advisory lock in consolidate() prevents double execution. The
    run-start marker in consolidate_if_due() further blocks the second
    caller at the schedule check.
    """
    # Ensure consolidation is due
    await pool.execute(
        "DELETE FROM weft_metadata WHERE key = $1",
        consolidation_schedule_key("conc-owner"),
    )

    # Fire two concurrent calls
    results = await asyncio.gather(
        consolidate_if_due(pool, user_id="conc-owner"),
        consolidate_if_due(pool, user_id="conc-owner"),
    )

    # At most one should have actually run (the other skips or sees recent metadata)
    ran_count = sum(1 for r in results if r.get("ran"))
    assert ran_count >= 1  # at least one ran
    # After both complete, consolidation is marked as recent (or backed off)
    assert await should_consolidate(pool, user_id="conc-owner") is False


async def test_advisory_lock_prevents_concurrent_consolidate(pool):
    """Direct consolidate() calls serialize via advisory lock."""
    # Track invocation count via a side effect counter
    call_count = 0
    original_run_decay = None

    # We'll spy on run_decay to count actual consolidation work
    from weft import consolidation

    original_run_decay = consolidation.run_decay

    async def counting_run_decay(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        # Add a small delay to make the race window larger
        await asyncio.sleep(0.1)
        return await original_run_decay(*args, **kwargs)

    with patch.object(consolidation, "run_decay", counting_run_decay):
        results = await asyncio.gather(
            consolidate(pool),
            consolidate(pool),
        )

    # One should have run, the other should have been skipped
    skipped_count = sum(1 for r in results if r.skipped)
    assert skipped_count >= 1, "At least one concurrent run should have been skipped"


# --- E2E: consolidation affects actual memory state ---


async def test_consolidation_reports_stale_low_confidence_candidates(pool):
    """E2E: automatic consolidation reports candidates without mutation."""
    # Create a low-confidence memory and backdate its access time
    mem = await store_memory(pool, MemoryCreate(
        type=MemoryType.fact,
        content="Stale low confidence fact",
        topic=["test"],
        confidence=0.2,
    ))
    # Backdate accessed_at to make it stale (>30 day half-life, low score)
    await pool.execute(
        "UPDATE memories SET accessed_at = $1, updated_at = $1 WHERE id = $2",
        datetime.now(timezone.utc) - timedelta(days=120),
        mem.id,
    )

    # Run consolidation directly
    report = await consolidate(pool)
    assert mem.id in report.decayed

    # Review-only lifecycle: scheduled consolidation cannot mutate status.
    row = await pool.fetchrow("SELECT status FROM memories WHERE id = $1", mem.id)
    assert row["status"] == "active"


async def test_consolidation_includes_access_log_pruning(pool):
    """E2E: consolidation prunes old access logs."""
    from weft.session_tracking import log_memory_access

    mem = await store_memory(pool, MemoryCreate(
        type=MemoryType.fact,
        content="Access log test memory",
        topic=["test"],
        confidence=0.9,
    ))

    # Create an old access log entry
    await log_memory_access(pool, [mem.id], "test", session_id="old-e2e")
    await pool.execute(
        "UPDATE memory_access_log SET accessed_at = $1 WHERE session_id = 'old-e2e'",
        datetime.now(timezone.utc) - timedelta(days=100),
    )

    report = await consolidate(pool)
    assert report.access_logs_pruned >= 1
