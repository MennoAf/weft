"""Pool replacement, background supervision, and health reporting."""

import asyncio
import json
from contextlib import asynccontextmanager, suppress
from unittest.mock import AsyncMock, Mock

import pytest

from weft import scheduler
from weft.config import DatabaseConfig, WeftConfig
from weft.mcp import server

pytestmark = pytest.mark.asyncio


class FakePool:
    def __init__(self, *, closed=False, ping_error=None):
        self.closed = closed
        self.ping_error = ping_error
        self.probed = asyncio.Event()
        self.close_calls = 0
        self.acquire_calls = 0

    def is_closed(self):
        return self.closed

    @asynccontextmanager
    async def acquire(self, *, timeout=None):
        self.acquire_calls += 1
        assert not self.closed
        yield self

    async def fetchval(self, query):
        assert query == "SELECT 1"
        self.probed.set()
        if self.ping_error:
            raise self.ping_error
        return 1

    async def close(self):
        self.close_calls += 1
        self.closed = True


def make_context(pool, **kwargs):
    return server.AppContext(
        pool=pool, cache=None, embedding=None,
        config=kwargs.pop("config", WeftConfig()), **kwargs,
    )


@asynccontextmanager
async def running(coro):
    task = asyncio.create_task(coro)
    try:
        yield task
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def test_alert_polling_uses_current_pool(monkeypatch):
    first, second = FakePool(), FakePool()
    ctx = make_context(first)
    seen = []
    polled_second = asyncio.Event()

    async def poll(pool, *, batch_size):
        seen.append(pool)
        if len(seen) == 1:
            ctx.pool = second
        else:
            polled_second.set()
        return []

    monkeypatch.setattr(scheduler, "poll_due_alerts", poll)
    async with running(scheduler.scheduler_loop(lambda: ctx.pool, interval=0)):
        await asyncio.wait_for(polled_second.wait(), timeout=2)
    assert seen[:2] == [first, second]


async def test_closed_pool_is_replaced_and_health_reports_in_flight_recovery(monkeypatch):
    old, replacement = FakePool(closed=True), FakePool()
    ctx = make_context(old)
    created_at = ctx.created_at
    started, release = asyncio.Event(), asyncio.Event()

    async def create(config):
        assert config is ctx.config
        started.set()
        await release.wait()
        return replacement

    monkeypatch.setattr(server, "create_pool", create)
    monkeypatch.setattr(server._app_ctx_ref, "ctx", ctx)
    async with running(server._pool_keepalive(ctx, interval=0)):
        await asyncio.wait_for(started.wait(), timeout=2)
        assert ctx.pool is old
        assert ctx.recovering is True
        response = await server.healthz(None)
        assert response.status_code == 503
        assert json.loads(response.body) == {"status": "recovering"}
        assert old.acquire_calls == 0
        release.set()
        await asyncio.wait_for(replacement.probed.wait(), timeout=2)
        assert ctx.pool is replacement
        assert ctx.created_at == created_at
        assert ctx.last_recreate_at >= created_at
        assert ctx.recreate_count == 1
        assert ctx.recovering is False
        assert old.close_calls == 1


async def test_failed_ping_on_open_pool_replaces_it(monkeypatch):
    old, replacement = FakePool(ping_error=RuntimeError("ping failed")), FakePool()
    ctx = make_context(old)
    factory = AsyncMock(return_value=replacement)
    monkeypatch.setattr(server, "create_pool", factory)
    async with running(server._pool_keepalive(ctx, interval=0)):
        await asyncio.wait_for(replacement.probed.wait(), timeout=2)
        assert ctx.pool is replacement
        assert ctx.recreate_count == 1
        assert old.probed.is_set()
        assert old.close_calls == 1
        factory.assert_awaited_once_with(ctx.config)


async def test_healthy_tick_does_not_replace_pool(monkeypatch):
    pool = FakePool()
    ctx = make_context(pool)
    factory = AsyncMock()
    monkeypatch.setattr(server, "create_pool", factory)
    async with running(server._pool_keepalive(ctx, interval=0)):
        await asyncio.wait_for(pool.probed.wait(), timeout=2)
        assert ctx.pool is pool
        assert ctx.recreate_count == 0
        assert ctx.last_recreate_at is None
        assert ctx.recovering is False
        factory.assert_not_awaited()


@pytest.mark.parametrize("setting", [None, "0", "invalid"])
async def test_failed_replacements_keep_retrying_without_positive_opt_in(monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv("WEFT_POOL_RECOVERY_EXIT_ATTEMPTS", raising=False)
    else:
        monkeypatch.setenv("WEFT_POOL_RECOVERY_EXIT_ATTEMPTS", setting)
    old, replacement = FakePool(closed=True), FakePool()
    ctx = make_context(old)
    factory = AsyncMock(side_effect=[ConnectionError()] * 7 + [replacement])
    process_exit = Mock(side_effect=AssertionError("unexpected process exit"))
    monkeypatch.setattr(server, "create_pool", factory)
    monkeypatch.setattr(server.os, "_exit", process_exit)

    async with running(server._pool_keepalive(ctx, interval=0)):
        await asyncio.wait_for(replacement.probed.wait(), timeout=2)
        assert ctx.pool is replacement
        assert ctx.recreate_count == 1
        assert ctx.recovering is False
        assert factory.await_count == 8
        process_exit.assert_not_called()


async def test_opt_in_exit_after_consecutive_failed_replacements(monkeypatch):
    class ProcessExit(BaseException):
        pass

    monkeypatch.setenv("WEFT_POOL_RECOVERY_EXIT_ATTEMPTS", "3")
    old = FakePool(closed=True)
    ctx = make_context(old)
    factory = AsyncMock(side_effect=ConnectionError)
    process_exit = Mock(side_effect=ProcessExit)
    monkeypatch.setattr(server, "create_pool", factory)
    monkeypatch.setattr(server.os, "_exit", process_exit)

    with pytest.raises(ProcessExit):
        await asyncio.wait_for(server._pool_keepalive(ctx, interval=0), timeout=2)
    process_exit.assert_called_once_with(1)
    assert factory.await_count == 3
    assert ctx.pool is old
    assert ctx.recreate_count == 0
    assert ctx.recovering is False


async def test_cancelled_replacement_clears_recovering(monkeypatch):
    ctx = make_context(FakePool(closed=True))
    started = asyncio.Event()

    async def create(config):
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(server, "create_pool", create)
    async with running(server._pool_keepalive(ctx, interval=0)) as task:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert ctx.recovering is True
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert ctx.recovering is False
    assert ctx.recreate_count == 0


async def test_supervisor_respawns_on_exception_not_clean_return():
    ctx = make_context(FakePool())
    worker = AsyncMock(side_effect=[RuntimeError("worker failed"), None])
    task = server._spawn_supervised(ctx, "worker", worker, restart_delay=0)
    assert task.get_name() == "supervised:worker"
    assert task in ctx._background_tasks
    await asyncio.wait_for(task, timeout=2)
    assert worker.await_count == 2
    assert task not in ctx._background_tasks


async def test_supervisor_runs_clean_worker_once():
    ctx = make_context(FakePool())
    worker = AsyncMock(return_value=None)
    task = server._spawn_supervised(ctx, "clean", worker, restart_delay=0)
    await asyncio.wait_for(task, timeout=2)
    worker.assert_awaited_once()


async def test_supervisor_does_not_restart_when_shutdown_begins_during_backoff():
    ctx = make_context(FakePool())
    failed = asyncio.Event()
    runs = 0

    async def worker():
        nonlocal runs
        runs += 1
        failed.set()
        raise RuntimeError("worker failed")

    task = server._spawn_supervised(ctx, "dying", worker, restart_delay=0.05)
    try:
        await asyncio.wait_for(failed.wait(), timeout=2)
        ctx.shutting_down = True
        await asyncio.wait_for(task, timeout=2)
        assert runs == 1
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


async def test_healthz_ok_with_healthy_pool(monkeypatch):
    ctx = make_context(FakePool())
    monkeypatch.setattr(server._app_ctx_ref, "ctx", ctx)
    response = await server.healthz(None)
    assert response.status_code == 200
    assert json.loads(response.body) == {"status": "ok"}


async def test_running_scheduler_polls_database_after_real_pool_swap(pool, pg_dsn, monkeypatch):
    ctx = make_context(pool, config=WeftConfig(database=DatabaseConfig(url=pg_dsn)))
    real_poll = scheduler.poll_due_alerts
    first_poll, replacement_poll = asyncio.Event(), asyncio.Event()
    resume_polling = asyncio.Event()

    async def observe_poll(current, *, batch_size):
        results = await real_poll(current, batch_size=batch_size)
        if current is pool:
            first_poll.set()
            await resume_polling.wait()
        else:
            replacement_poll.set()
        return results

    monkeypatch.setattr(scheduler, "poll_due_alerts", observe_poll)
    try:
        async with running(scheduler.scheduler_loop(lambda: ctx.pool, interval=0.01)):
            await asyncio.wait_for(first_poll.wait(), timeout=5)
            await pool.close()
            async with running(server._pool_keepalive(ctx, interval=0.01)):
                async with asyncio.timeout(5):
                    while ctx.pool is pool:
                        await asyncio.sleep(0.01)
                resume_polling.set()
                await asyncio.wait_for(replacement_poll.wait(), timeout=5)
                assert ctx.pool is not pool
                assert ctx.recreate_count == 1
    finally:
        if ctx.pool is not pool:
            await ctx.pool.close()
