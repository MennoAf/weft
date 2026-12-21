"""Write-count regressions for token ``last_used_at`` tracking.

Every ``lookup_token`` call currently rewrites ``weft_tokens.last_used_at``,
so each authenticated request pays a row UPDATE. Issue #23 throttles that
write to at most one per token per lag
window: repeated lookups of the same token inside the window must reuse
the row instead of rewriting it.

These tests measure the real write traffic against a real Postgres
(testcontainer) with two instruments:

* **Exact (primary): an AFTER UPDATE row trigger** on ``weft_tokens``
  appends one audit row per actually-updated row, committed with the
  UPDATE itself — no visibility lag at all. Row-level triggers do not
  fire for UPDATEs matching zero rows, so ``== 0`` deltas really mean
  "nothing was written", matching the row-count semantics of
  ``pg_stat_user_tables.n_tup_upd`` (verified on the pg16 container).
  The trigger is installed and dropped per test, so no other suite sees
  it.
* **Corroboration: a ``pg_stat_user_tables.n_tup_upd`` delta** read via
  the ``backend`` fixture, which keeps all credential traffic on a
  single Postgres backend. Postgres 15+ throttles automatic stats
  flushes and idle backends never flush; naive delta reads silently
  undercount (a naive read measured 1 for 10 real UPDATEs, and an
  immediate read right after backend exit raced the dying backend's
  forced flush). The read below therefore terminates the working
  backend — exit performs a forced flush — waits briefly for the
  exiting backend to finish, and reads on a fresh connection. Only a
  generous upper bound is asserted on this instrument; the exact
  assertions always use the audit count.

* The workload test issues N back-to-back lookups with no sleeps, which
  completes in microseconds: trivially inside any positive lag window, so
  the pass/fail boundary cannot flip on timing.
* "Lag elapsed" is simulated by backdating ``last_used_at`` in the DB by
  the lag constant (read from ``weft.credentials.LAST_USED_AT_BUMP_LAG``)
  plus an hour of margin — so the re-arm test has no wall-clock
  dependence and stays valid if the constant changes.

Expected numbers: the pre-fix code (one UPDATE per lookup) measures N
writes across the window and fails the workload bound (10 measured on
base); the fixed code measures <= 1. The remaining tests are behavioral
invariants that hold on both sides and must survive the fix:

1. workload write-count bound (discriminates base vs fix),
2. revocation immediacy despite throttle state,
3. expired tokens resolve to None and are never written,
4. unknown tokens resolve to None and are never written (probe
   resistance),
5. after the lag elapses the next lookup writes again,
6. ``TokenRow`` keeps its field contract.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import timedelta

import asyncpg
import pytest

from weft.credentials import (
    LAST_USED_AT_BUMP_LAG,
    TokenRow,
    issue_token,
    lookup_token,
    revoke_token,
)

# Back-to-back lookups in the workload measurement. All of them finish
# in microseconds — inside any positive lag window — so the measured
# count cannot flip between runs because of scheduling jitter.
N_WORKLOAD_LOOKUPS = 10

# How long to wait after terminating the working backend before reading
# pg_stat on a fresh connection: the dying backend's exit flush must
# land first, and an immediate read can race it (measured undercount).
_STAT_SETTLE_SECONDS = 0.5


class _TokenBackend:
    """All credential traffic on one Postgres backend + exact counters.

    ``issue_token`` / ``lookup_token`` / ``revoke_token`` only use
    ``fetchrow`` / ``execute``, which asyncpg connections provide with
    the same signatures, so the single connection plays the pool role
    and every UPDATE lands on one known backend.
    """

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._conn: asyncpg.Connection | None = None

    async def _ensure_conn(self) -> asyncpg.Connection:
        if self._conn is None:
            self._conn = await asyncpg.connect(self._dsn)
            # Match the shared pool fixture's session setup so writes
            # satisfy the standard NOT NULL + RLS contract.
            await self._conn.execute("SET app.user_id = 'test-user-default'")
        return self._conn

    async def execute(self, query: str, *args) -> str:
        conn = await self._ensure_conn()
        return await conn.execute(query, *args)

    async def fetchrow(self, query: str, *args):
        conn = await self._ensure_conn()
        return await conn.fetchrow(query, *args)

    async def fetchval(self, query: str, *args):
        conn = await self._ensure_conn()
        return await conn.fetchval(query, *args)

    async def audited_writes(self) -> int:
        """Exact rows UPDATEd in ``weft_tokens`` so far (trigger audit).

        The per-row audit rows are committed with the UPDATE itself, so
        this needs no stats flush and is race-free.
        """
        conn = await self._ensure_conn()
        count = await conn.fetchval("SELECT count(*) FROM token_write_audit")
        return int(count or 0)

    async def stat_updates(self) -> int:
        """``pg_stat_user_tables.n_tup_upd`` for ``weft_tokens``.

        Corroborating instrument only. Terminates the working backend
        (exit performs the forced pending-stats flush that automatic
        flushes cannot guarantee), waits out the exit, and reads on a
        fresh connection. The next credential call reconnects lazily.
        """
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
        await asyncio.sleep(_STAT_SETTLE_SECONDS)
        reader = await asyncpg.connect(self._dsn)
        try:
            count = await reader.fetchval(
                "SELECT n_tup_upd FROM pg_stat_user_tables "
                "WHERE relname = 'weft_tokens'"
            )
            return int(count or 0)
        finally:
            await reader.close()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None


_AUDIT_TABLE_SQL = "CREATE TABLE IF NOT EXISTS token_write_audit (token_hash text, at timestamptz DEFAULT now())"
_AUDIT_FN_SQL = """
CREATE OR REPLACE FUNCTION token_write_audit_fn() RETURNS trigger AS $$
BEGIN
    INSERT INTO token_write_audit (token_hash) VALUES (NEW.token_hash);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
"""


@pytest.fixture
async def backend(pool, pg_dsn):
    """Single-backend token session with per-row write auditing.

    ``pool`` ran migrations and truncated the tables for this test; the
    backend then provides the single Postgres connection all credential
    traffic flows through. An AFTER UPDATE row trigger on ``weft_tokens``
    records every actually-updated row into ``token_write_audit`` and is
    removed again on teardown so no other test suite sees it.
    """
    conn = await asyncpg.connect(pg_dsn)
    try:
        await conn.execute(_AUDIT_TABLE_SQL)
        await conn.execute(_AUDIT_FN_SQL)
        await conn.execute(
            "DROP TRIGGER IF EXISTS token_write_audit_trg ON weft_tokens"
        )
        await conn.execute(
            "CREATE TRIGGER token_write_audit_trg AFTER UPDATE ON weft_tokens "
            "FOR EACH ROW EXECUTE FUNCTION token_write_audit_fn()"
        )
    finally:
        await conn.close()

    b = _TokenBackend(pg_dsn)
    yield b
    await b.close()

    conn = await asyncpg.connect(pg_dsn)
    try:
        await conn.execute(
            "DROP TRIGGER IF EXISTS token_write_audit_trg ON weft_tokens"
        )
        await conn.execute("DROP TABLE IF EXISTS token_write_audit")
        await conn.execute("DROP FUNCTION IF EXISTS token_write_audit_fn()")
    finally:
        await conn.close()


async def _issue_token(backend) -> tuple[str, str]:
    """Mint a token for an isolated user; return (plaintext, token_hash)."""
    plaintext, row = await issue_token(
        backend, user_id=f"lastuse-{uuid.uuid4().hex[:12]}", caller_mode="agent"
    )
    return plaintext, row.token_hash


async def _db_last_used_at(backend, token_hash: str):
    """Read ``last_used_at`` straight from the table (ground truth)."""
    return await backend.fetchval(
        "SELECT last_used_at FROM weft_tokens WHERE token_hash = $1", token_hash
    )


@pytest.mark.asyncio
async def test_repeated_lookups_within_lag_window_write_at_most_once(backend):
    """The discriminating measurement: N lookups inside the lag window
    must produce at most one ``weft_tokens`` UPDATE (base code writes N)."""
    plaintext, token_hash = await _issue_token(backend)

    before_audit = await backend.audited_writes()
    before_stat = await backend.stat_updates()
    for _ in range(N_WORKLOAD_LOOKUPS):
        found = await lookup_token(backend, plaintext)
        assert found is not None, "throttling must never hide an active token"
    after_audit = await backend.audited_writes()
    after_stat = await backend.stat_updates()

    writes = after_audit - before_audit
    assert writes <= 1, (
        f"expected at most 1 weft_tokens UPDATE across "
        f"{N_WORKLOAD_LOOKUPS} back-to-back lookups within the lag "
        f"window, measured {writes} (pre-fix code writes once per lookup)"
    )
    # Corroborating pg_stat delta — generous upper bound only, since a
    # stats read can undercount if a flush races; the audit count above
    # is the exact instrument.
    assert after_stat - before_stat <= 1, (
        f"pg_stat_user_tables.n_tup_upd delta {after_stat - before_stat} "
        f"exceeds 1 within the lag window (audit counted {writes})"
    )
    # The single allowed write must actually persist a usable
    # last_used_at — operators rely on it to spot abandoned credentials.
    assert await _db_last_used_at(backend, token_hash) is not None, (
        "the within-window write never persisted last_used_at"
    )


@pytest.mark.asyncio
async def test_revoked_token_returns_none_despite_throttle_state(backend):
    """Revocation must take effect on the very next lookup, even when the
    throttle would otherwise skip the DB write for this token."""
    plaintext, token_hash = await _issue_token(backend)

    # Warm the throttle state with a successful lookup.
    assert await lookup_token(backend, plaintext) is not None

    assert await revoke_token(backend, token_hash) is True

    before = await backend.audited_writes()
    assert await lookup_token(backend, plaintext) is None
    assert await lookup_token(backend, plaintext) is None
    after = await backend.audited_writes()

    # A revoked row must never be rewritten by lookups.
    assert after - before == 0, (
        f"lookups of a revoked token rewrote the row "
        f"({after - before} UPDATEs; expected 0)"
    )


@pytest.mark.asyncio
async def test_expired_token_returns_none_and_writes_nothing(backend):
    """An expired token resolves to None and the row is never updated."""
    plaintext, _ = await issue_token(
        backend,
        user_id=f"lastuse-exp-{uuid.uuid4().hex[:12]}",
        caller_mode="agent",
        expires_in=timedelta(seconds=-1),
    )

    before = await backend.audited_writes()
    assert await lookup_token(backend, plaintext) is None
    after = await backend.audited_writes()

    assert after - before == 0, (
        f"expired-token lookup rewrote the row ({after - before} UPDATEs)"
    )


@pytest.mark.asyncio
async def test_unknown_token_returns_none_and_writes_nothing(backend):
    """Unknown tokens are indistinguishable from revoked/expired (None)
    and leave zero UPDATE traffic — a probe cannot learn anything."""
    unknown = [f"weft-{uuid.uuid4().hex}" for _ in range(5)]

    before = await backend.audited_writes()
    for token in unknown:
        assert await lookup_token(backend, token) is None
    after = await backend.audited_writes()

    assert after - before == 0, (
        f"unknown-token lookups changed rows ({after - before} UPDATEs)"
    )


@pytest.mark.asyncio
async def test_lookup_writes_again_after_lag_elapses(backend):
    """Once the lag window has elapsed, the next lookup must refresh
    last_used_at. The window is expired by backdating the row by the
    lag constant plus an hour of margin — read from
    ``LAST_USED_AT_BUMP_LAG`` — instead of sleeping, so the test does
    not depend on wall-clock time or the constant's current value."""
    plaintext, token_hash = await _issue_token(backend)

    # First lookup seeds the row.
    assert await lookup_token(backend, plaintext) is not None

    # Force the lag window to be long over.
    backdate = LAST_USED_AT_BUMP_LAG + timedelta(hours=1)
    await backend.execute(
        "UPDATE weft_tokens SET last_used_at = now() - $2::interval "
        "WHERE token_hash = $1",
        token_hash,
        backdate,
    )

    before = await backend.audited_writes()
    assert await lookup_token(backend, plaintext) is not None
    after = await backend.audited_writes()

    assert after - before >= 1, (
        f"lookup after the lag window elapsed wrote {after - before} rows; "
        f"expected the stale last_used_at to trigger a refresh (>= 1)"
    )
    persisted_at, db_now = await backend.fetchrow(
        "SELECT last_used_at, now() FROM weft_tokens WHERE token_hash = $1",
        token_hash,
    )
    assert persisted_at is not None and db_now is not None
    assert persisted_at > db_now - backdate, (
        "last_used_at was not refreshed past the backdated value"
    )


def test_token_row_fields_unchanged():
    """The credential contract keeps exactly these eight fields."""
    assert set(TokenRow.model_fields) == {
        "token_hash",
        "user_id",
        "caller_mode",
        "label",
        "created_at",
        "last_used_at",
        "expires_at",
        "revoked_at",
    }


@pytest.mark.asyncio
async def test_token_row_round_trip_preserves_fields(backend):
    """Issue → lookup returns the same identity fields the row was
    minted with; ``expires_at``/``revoked_at`` stay unset."""
    label = "lastuse-roundtrip"
    plaintext, issued = await issue_token(
        backend,
        user_id=f"lastuse-rt-{uuid.uuid4().hex[:12]}",
        caller_mode="supervisor",
        label=label,
    )

    found = await lookup_token(backend, plaintext)
    assert found is not None
    assert isinstance(found, TokenRow)
    assert found.token_hash == issued.token_hash
    assert found.user_id == issued.user_id
    assert found.caller_mode == issued.caller_mode
    assert found.label == label
    assert found.created_at == issued.created_at
    assert found.expires_at is None
    assert found.revoked_at is None


@pytest.mark.asyncio
async def test_lookup_succeeds_when_bump_fails(backend):
    """A failing last_used_at bump must never fail authentication: the
    fire-and-forget contract swallows the database error and lookup
    still returns the row (bug would surface as a raised exception)."""
    label = "lastuse-bump-failure"
    plaintext, issued = await issue_token(
        backend,
        user_id=f"lastuse-bf-{uuid.uuid4().hex[:12]}",
        caller_mode="supervisor",
        label=label,
    )

    class _FailingExecute:
        def __init__(self, real_pool):
            self._real = real_pool

        async def execute(self, *args, **kwargs):
            raise asyncpg.PostgresError("injected bump failure")

        def __getattr__(self, name):
            return getattr(self._real, name)

    failing_pool = _FailingExecute(backend)
    found = await lookup_token(failing_pool, plaintext)
    assert found is not None
    assert found.token_hash == issued.token_hash

    # The real pool is untouched: a normal lookup still works.
    found_again = await lookup_token(backend, plaintext)
    assert found_again is not None
