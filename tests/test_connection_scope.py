"""Connection-scope regressions for public issue #24.

``acquire()`` currently wraps the entire yielded body in a Postgres
transaction (so ``SET LOCAL app.user_id`` survives the scope). Any long
await inside the scope — a slow provider call, a user confirmation wait —
then parks the backend in ``idle in transaction``, holding back vacuum
cleanup and pinning a snapshot for the whole wait. The fix must bind
``app.user_id`` WITHOUT keeping a transaction open across the yielded
body, and must RESET the session GUC on scope exit, including the
exception path.

Criteria proven here (assertions encode the post-fix target behavior):

1. Core measurement: with ``current_user_id`` set, enter ``acquire()``,
   ``await asyncio.sleep(2)`` as a delayed-provider stand-in; a separate
   raw connection sampling ``pg_stat_activity`` for that backend must
   never see ``idle in transaction`` during the await and must observe
   plain ``idle``. RED on the current implementation (transaction held
   across the body); GREEN once the fix lands.
2. ``app.user_id`` IS set inside the scope (``current_setting``
   readback). GREEN on both old (``SET LOCAL``) and new (session SET)
   code.
3. ``app.user_id`` is RESET on scope exit, normal and exception paths.
   Observed on the SAME physical connection across exit: asyncpg's pool
   runs a release reset (DISCARD ALL) that would erase a leak before any
   post-release probe could see it, so these hand ``acquire()`` a minimal
   pool wrapper around one real connection kept checked out. Only the
   pool wrapper is substituted — the backend, the connection, and the
   ``acquire()`` scope semantics are fully real. GREEN on old code
   (transaction-scoped ``SET LOCAL`` clears itself at commit/rollback);
   RED on a new implementation that forgets RESET.
4. Nested ``acquire()`` reuses the same connection and preserves the
   identity. GREEN on both.
5. Two concurrent acquires never see each other's identity. GREEN on
   both.
6. Caller atomicity is preserved: the caller's own transaction commits
   or rolls back inside the scope. GREEN on both.
7. Pool-boundary invariant: an identity-less acquire after a scoped one
   sees no user identity. GREEN on both (a session-level leak would be
   masked by the pool's release reset here — test 3 carries the
   discriminating weight).
8. Pooler-flagged pools (``_POOLER_POOLS``) keep the base transaction
   path: ``SET LOCAL`` inside a scope-spanning transaction, so ``idle in
   transaction`` during the await is the accepted trade-off there, and
   the scope still binds and clears the identity.

Reproducing on base: this file has no worktree-local dependencies — copy
it into a base (pre-fix) checkout and run it there. Base behavior equals
the pre-fix implementation described above: test 1 fails with all samples
showing ``idle in transaction``; the rest pass.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import asyncpg
import pytest

from weft.auth import current_user_id
from weft.db.connection import (
    _POOLER_POOLS,
    _is_pooler_dsn,
    acquire,
    get_db,
)

# Delayed-provider stand-in length required by the ticket measurement.
_HOLD_SECONDS = 2.0
_POLL_INTERVAL = 0.15

USER_A = "scope-user-a"
USER_B = "scope-user-b"

# current_setting('app.user_id', true) yields NULL (None through asyncpg)
# when the GUC is unset; treat empty string as unset too.
_UNSET = (None, "")

_STATES_IN_TRANSACTION = (
    "idle in transaction",
    "idle in transaction (aborted)",
)


async def _read_user_guc(conn: asyncpg.Connection) -> str | None:
    """Read back ``app.user_id`` on this physical connection."""
    return await conn.fetchval("SELECT current_setting('app.user_id', true)")


class _HeldConnectionPool:
    """Minimal pool stand-in handing out one real, never-reset connection.

    asyncpg's real pool runs its release reset (DISCARD ALL) the moment a
    connection is released, which would erase a leaked session-level
    ``app.user_id`` before any probe could observe it. To prove that
    ``acquire()`` itself RESETs the identity on scope exit (normal and
    exception paths), the same physical connection must stay checked out
    and be readable after the scope ends.
    """

    def __init__(self, conn: asyncpg.Connection) -> None:
        self._conn = conn

    @asynccontextmanager
    async def acquire(self, timeout: float | None = None):
        yield self._conn


@pytest.fixture
async def held_conn(pg_dsn):
    """One raw, real Postgres connection kept outside any pool reset."""
    conn = await asyncpg.connect(pg_dsn)
    yield conn
    await conn.close()


@pytest.fixture
async def bare_pool(pg_dsn):
    """Small pool WITHOUT conftest's setup callback (no session GUC preset).

    Used where the test must observe what a connection carries *without*
    the harness re-asserting ``SET app.user_id = 'test-user-default'`` on
    every pool acquire.
    """
    pool = await asyncpg.create_pool(pg_dsn, min_size=1, max_size=1)
    yield pool
    await pool.close()


async def test_scoped_connection_not_in_transaction_during_long_await(pool, pg_dsn):
    """Ticket core measurement: no open transaction while the scope awaits.

    With ``current_user_id`` set, enter ``acquire()`` and hold it across
    ``asyncio.sleep(2)`` (delayed-provider stand-in). A separate raw
    connection polls ``pg_stat_activity`` for the scoped backend: during
    the wait it must be plain ``idle`` — never ``idle in transaction``.
    """
    observer = await asyncpg.connect(pg_dsn)
    try:
        pid_holder: list[int] = []
        scope_done = asyncio.Event()

        async def hold_scope() -> None:
            token = current_user_id.set(USER_A)
            try:
                async with acquire(pool) as conn:
                    pid_holder.append(
                        await conn.fetchval("SELECT pg_backend_pid()")
                    )
                    await asyncio.sleep(_HOLD_SECONDS)
                    scope_done.set()
            finally:
                current_user_id.reset(token)

        async def poll_backend() -> list[tuple[str, bool]]:
            samples: list[tuple[str, bool]] = []
            while not scope_done.is_set():
                if pid_holder:
                    row = await observer.fetchrow(
                        """
                        SELECT state, xact_start IS NOT NULL AS in_xact
                          FROM pg_stat_activity
                         WHERE pid = $1
                        """,
                        pid_holder[0],
                    )
                    if row is not None:
                        samples.append((row["state"], row["in_xact"]))
                await asyncio.sleep(_POLL_INTERVAL)
            return samples

        _, samples = await asyncio.wait_for(
            asyncio.gather(hold_scope(), poll_backend()),
            timeout=_HOLD_SECONDS + 10.0,
        )

        assert samples, "poller never observed the scoped backend"
        assert len(samples) >= 3, (
            f"too few pg_stat_activity samples ({len(samples)}) to judge "
            "the wait window"
        )
        in_transaction = [s for s in samples if s[0] in _STATES_IN_TRANSACTION]
        assert not in_transaction, (
            "scoped backend sat in an open transaction during the await: "
            f"{in_transaction!r}"
        )
        assert any(state == "idle" for state, _ in samples), (
            f"no plain-idle sample observed during the await: {samples!r}"
        )
    finally:
        await observer.close()


async def test_app_user_id_is_set_inside_scope(pool):
    """The scope actually binds app.user_id (set_config readback)."""
    token = current_user_id.set(USER_A)
    try:
        async with acquire(pool) as conn:
            assert await _read_user_guc(conn) == USER_A, (
                "app.user_id must be visible on the scoped connection"
            )
    finally:
        current_user_id.reset(token)


async def test_scope_resets_user_identity_after_normal_exit(held_conn):
    """After a clean scope exit the same connection carries no identity."""
    held_pool = _HeldConnectionPool(held_conn)
    assert await _read_user_guc(held_conn) in _UNSET, "pre-state must be unset"

    token = current_user_id.set(USER_A)
    try:
        async with acquire(held_pool) as scoped:
            assert await _read_user_guc(scoped) == USER_A
    finally:
        current_user_id.reset(token)

    assert await _read_user_guc(held_conn) in _UNSET, (
        "app.user_id must be RESET on the connection after the scope exits"
    )
    assert get_db(held_pool) is held_pool, (
        "get_db() must fall back to the pool once the scope has exited"
    )


async def test_scope_resets_user_identity_after_exception_exit(held_conn):
    """An exception escaping the scope must still RESET the identity."""
    held_pool = _HeldConnectionPool(held_conn)
    assert await _read_user_guc(held_conn) in _UNSET, "pre-state must be unset"

    token = current_user_id.set(USER_A)
    try:
        with pytest.raises(RuntimeError):
            async with acquire(held_pool) as scoped:
                assert await _read_user_guc(scoped) == USER_A
                raise RuntimeError("boom inside scope")
    finally:
        current_user_id.reset(token)

    assert await _read_user_guc(held_conn) in _UNSET, (
        "app.user_id must be RESET even when the scope exits via exception"
    )
    # The connection is left usable for its next user.
    assert await held_conn.fetchval("SELECT 1") == 1


async def test_nested_acquire_reuses_connection_and_preserves_identity(pool):
    """Nested acquire() reuses the outer connection; inner exit keeps identity."""
    token = current_user_id.set(USER_A)
    try:
        async with acquire(pool) as outer:
            pid = await outer.fetchval("SELECT pg_backend_pid()")
            async with acquire(pool) as inner:
                assert inner is outer, "nested acquire() must reuse the connection"
                assert await _read_user_guc(inner) == USER_A, (
                    "identity must survive entering the nested scope"
                )
                assert await outer.fetchval("SELECT pg_backend_pid()") == pid
            # Inner scope exited — outer identity must be untouched.
            assert await _read_user_guc(outer) == USER_A, (
                "nested-scope exit must not wipe the outer scope's identity"
            )
            assert get_db(pool) is outer
    finally:
        current_user_id.reset(token)


async def test_concurrent_acquires_cannot_see_each_others_identity(pool):
    """Two overlapping acquires each bind (and only see) their own identity."""
    seen: dict[str, object] = {}

    async def hold_as(name: str, user: str) -> None:
        token = current_user_id.set(user)
        try:
            async with acquire(pool) as conn:
                seen[f"{name}_conn"] = conn
                seen[f"{name}_pid"] = await conn.fetchval(
                    "SELECT pg_backend_pid()"
                )
                seen[f"{name}_guc_start"] = await _read_user_guc(conn)
                await asyncio.sleep(0.4)
                seen[f"{name}_guc_end"] = await _read_user_guc(conn)
                seen[f"{name}_getdb"] = get_db(pool)
        finally:
            current_user_id.reset(token)

    await asyncio.gather(hold_as("a", USER_A), hold_as("b", USER_B))

    assert seen["a_conn"] is not seen["b_conn"], (
        "concurrent acquires must be handed distinct connections"
    )
    assert seen["a_pid"] != seen["b_pid"]
    assert seen["a_guc_start"] == USER_A and seen["a_guc_end"] == USER_A, (
        f"task A saw someone else's identity: {seen!r}"
    )
    assert seen["b_guc_start"] == USER_B and seen["b_guc_end"] == USER_B, (
        f"task B saw someone else's identity: {seen!r}"
    )
    assert seen["a_getdb"] is seen["a_conn"]
    assert seen["b_getdb"] is seen["b_conn"]


async def test_caller_transaction_commits_inside_scope(pool, pg_dsn):
    """A caller's own transaction inside the scope commits for real."""
    table = "scope_probe_commit"
    await pool.execute(f"CREATE TABLE {table} (id int primary key, label text)")
    observer = await asyncpg.connect(pg_dsn)
    try:
        async with acquire(pool) as conn:
            async with conn.transaction():
                await conn.execute(
                    f"INSERT INTO {table} VALUES (1, 'committed')"
                )

        count = await observer.fetchval(f"SELECT count(*) FROM {table}")
        assert count == 1, "caller's committed transaction must persist"
    finally:
        await observer.close()
        await pool.execute(f"DROP TABLE IF EXISTS {table}")


async def test_caller_transaction_rolls_back_inside_scope(pool, pg_dsn):
    """A caller's aborted transaction inside the scope rolls back cleanly."""
    table = "scope_probe_rollback"
    await pool.execute(f"CREATE TABLE {table} (id int primary key, label text)")
    observer = await asyncpg.connect(pg_dsn)
    try:
        async with acquire(pool) as conn:
            with pytest.raises(RuntimeError):
                async with conn.transaction():
                    await conn.execute(
                        f"INSERT INTO {table} VALUES (1, 'doomed')"
                    )
                    raise RuntimeError("caller abort")
            # The scope connection stays usable after the caller rollback.
            assert await conn.fetchval("SELECT 1") == 1

        count = await observer.fetchval(f"SELECT count(*) FROM {table}")
        assert count == 0, "caller's rolled-back transaction must not persist"
    finally:
        await observer.close()
        await pool.execute(f"DROP TABLE IF EXISTS {table}")


async def test_identity_less_acquire_after_scoped_acquire_sees_no_identity(
    bare_pool,
):
    """A scoped identity must not survive into a later identity-less scope."""
    assert current_user_id.get() is None, "test must start identity-less"

    token = current_user_id.set(USER_A)
    try:
        async with acquire(bare_pool) as scoped:
            assert await _read_user_guc(scoped) == USER_A
            scoped_pid = await scoped.fetchval("SELECT pg_backend_pid()")
    finally:
        current_user_id.reset(token)

    async with acquire(bare_pool) as next_conn:
        next_pid = await next_conn.fetchval("SELECT pg_backend_pid()")
        assert next_pid == scoped_pid, (
            "expected the same backend (max_size=1) for a deterministic probe"
        )
        assert await _read_user_guc(next_conn) in _UNSET, (
            "identity-less acquire must not inherit a previous scope's user"
        )


# --- Pooler-flagged pools keep the base transaction identity path ----------


def test_is_pooler_dsn_matches_pooler_shapes():
    """Pooler detection matches the DSN shapes create_pool already handles."""
    assert _is_pooler_dsn(
        "postgresql://x:y@aws-0-region.pooler.supabase.com:6543/postgres"
    )
    assert _is_pooler_dsn("postgresql://x:y@db.project.supabase.co:6543/postgres")
    assert not _is_pooler_dsn("postgresql://x:y@localhost:5432/weft")
    # Host-based, like the base statement_cache_size=0 detection: a pooler
    # host on 5432 (Supavisor session mode) also fronts a pooler process,
    # so it keeps the transaction path too — the safe direction.
    assert _is_pooler_dsn(
        "postgresql://x:y@aws-0-region.pooler.supabase.com:5432/postgres"
    )


async def test_pooler_flagged_pool_keeps_transaction_identity_path(pool, pg_dsn):
    """Regression: pooler-flagged pools take the transaction path.

    On a transaction-mode pooler a session-level SET may land on a different
    backend than the queries it must guard, so acquire() keeps the base
    behavior for pooler-flagged pools: ``SET LOCAL`` inside a transaction
    spanning the scope. The pg_stat_activity measurement therefore shows
    ``idle in transaction`` during a slow await — the accepted trade-off,
    matching base behavior on pooler connections.
    """
    _POOLER_POOLS.add(id(pool))
    observer = await asyncpg.connect(pg_dsn)
    try:
        pid_holder: list[int] = []
        scope_done = asyncio.Event()

        async def hold_scope() -> None:
            token = current_user_id.set(USER_A)
            try:
                async with acquire(pool) as conn:
                    assert await _read_user_guc(conn) == USER_A, (
                        "pooler path must still bind app.user_id"
                    )
                    pid_holder.append(
                        await conn.fetchval("SELECT pg_backend_pid()")
                    )
                    await asyncio.sleep(_HOLD_SECONDS)
                    scope_done.set()
            finally:
                current_user_id.reset(token)

        async def poll_backend() -> list[str]:
            samples: list[str] = []
            while not scope_done.is_set():
                if pid_holder:
                    state = await observer.fetchval(
                        "SELECT state FROM pg_stat_activity WHERE pid = $1",
                        pid_holder[0],
                    )
                    if state is not None:
                        samples.append(state)
                await asyncio.sleep(_POLL_INTERVAL)
            return samples

        _, samples = await asyncio.wait_for(
            asyncio.gather(hold_scope(), poll_backend()),
            timeout=_HOLD_SECONDS + 10.0,
        )

        assert samples, "poller never observed the scoped backend"
        in_transaction = [s for s in samples if s in _STATES_IN_TRANSACTION]
        assert in_transaction, (
            "pooler-flagged pool must keep the base transaction identity "
            f"path (expected idle-in-transaction samples, got {samples!r})"
        )
    finally:
        _POOLER_POOLS.discard(id(pool))
        await observer.close()


async def test_pooler_flagged_pool_clears_identity_after_scope(bare_pool):
    """A pooler scope's identity must not survive into a later scope.

    The transaction-local ``SET LOCAL`` clears at the transaction boundary;
    the next identity-less acquire on the same backend must see no user.
    """
    _POOLER_POOLS.add(id(bare_pool))
    token = current_user_id.set(USER_A)
    try:
        async with acquire(bare_pool) as scoped:
            assert await _read_user_guc(scoped) == USER_A
            scoped_pid = await scoped.fetchval("SELECT pg_backend_pid()")
    finally:
        current_user_id.reset(token)
        _POOLER_POOLS.discard(id(bare_pool))

    async with acquire(bare_pool) as next_conn:
        assert await next_conn.fetchval("SELECT pg_backend_pid()") == scoped_pid, (
            "expected the same backend (max_size=1) for a deterministic probe"
        )
        assert await _read_user_guc(next_conn) in _UNSET, (
            "identity-less acquire must not inherit a pooler scope's user"
        )
