"""Database connection management."""

from __future__ import annotations

import inspect
import logging
import ssl
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import AsyncIterator, Callable, Union

import asyncpg

from weft.auth import current_user_id
from weft.config import WeftConfig

PoolGetter = Callable[[], asyncpg.Pool]

logger = logging.getLogger(__name__)

# Fallback used only for pools not created via create_pool (e.g. tests that
# construct a raw asyncpg pool). Bounds acquire() so a drained pool fails fast
# instead of blocking forever.
_DEFAULT_ACQUIRE_TIMEOUT = 10.0

# Per-pool acquire timeout, recorded at create_pool time and consumed by
# acquire(). Keyed by id(pool) because asyncpg.Pool uses __slots__ with no
# __dict__ or __weakref__ — it can neither carry a custom attribute nor be a
# WeakKeyDictionary key. create_pool always writes the entry before the pool is
# used, so a pool built here always reads its own configured value; the only
# stale case is a raw pool whose id collides with a closed pool's, which merely
# yields a different *bounded* timeout — never a hang. Entries are tiny
# (int -> float); a leak here is negligible for the once-per-process pool.
_ACQUIRE_TIMEOUTS: dict[int, float | None] = {}

# Pools whose DSN is a transaction-mode pooler (Supabase pooler: port 6543
# or *.pooler.supabase.com). A session-level SET there is not safe: the
# pooler may route each statement to a different backend, so an identity
# set on one connection would not guard the next query. Such pools keep
# the base identity path — SET LOCAL app.user_id inside a transaction that
# pins one backend for the whole scope. Keyed by id(pool) for the same
# __slots__ reason as _ACQUIRE_TIMEOUTS; a stale id collision can only
# misflag a direct pool toward the safe transaction path, never the reverse.
_POOLER_POOLS: set[int] = set()


def _is_pooler_dsn(dsn: str) -> bool:
    """True when the DSN targets a transaction-mode pooler.

    The same DSN shapes create_pool detects for statement_cache_size=0
    (Supabase Supavisor/PgBouncer: port 6543 or pooler.supabase.com host).
    """
    return ":6543/" in dsn or "pooler.supabase.com" in dsn


def _resolve_user_id() -> str | None:
    """Resolve the current user ID from the contextvar set by middleware."""
    return current_user_id.get()

# Connection contextvar: when set (inside acquire()), store functions use
# this connection instead of the pool.  This ensures all DB operations
# within an MCP tool call share a single connection with app.user_id bound
# (session-level SET, or SET LOCAL inside the scope's transaction on
# transaction-mode poolers), making RLS policies effective.
_current_conn: ContextVar[asyncpg.Connection | None] = ContextVar(
    "_current_conn", default=None,
)


def get_db(pool: asyncpg.Pool) -> Union[asyncpg.Pool, asyncpg.Connection]:
    """Return the RLS-scoped connection if inside acquire(), else the pool.

    Both asyncpg.Pool and asyncpg.Connection expose the same query
    interface (execute, fetch, fetchrow, fetchval), so callers work
    identically regardless of which is returned.

    When inside an acquire() context, the returned connection has
    app.user_id bound (session-level SET with guaranteed reset on direct
    connections, SET LOCAL inside the scope's transaction on
    transaction-mode poolers), so RLS policies filter correctly.  When
    outside (tests, CLI, background tasks), the pool is returned
    and queries run without user scoping — seeing only global rows.
    """
    conn = _current_conn.get(None)
    return conn if conn is not None else pool


_PGVECTOR_SCHEMAS = ("public", "extensions", "pg_catalog")


async def _pgvector_codec_init(conn: asyncpg.Connection) -> bool:
    """Resolve the installed vector type and register its codec on one connection.

    Pool initialization can happen before migrations create the pgvector
    extension. In that expected case, return ``False`` and let the explicit
    post-migration registration pass retry. Once the type exists, codec errors
    are not swallowed: callers need to see a broken connection setup.
    """
    await conn.execute("SET search_path TO public, extensions")
    row = await conn.fetchrow(
        """
        SELECT n.nspname AS schema_name
          FROM pg_type AS t
          JOIN pg_namespace AS n ON n.oid = t.typnamespace
         WHERE t.typname = 'vector'
           AND n.nspname = ANY($1::text[])
         ORDER BY array_position($1::text[], n.nspname)
         LIMIT 1
        """,
        list(_PGVECTOR_SCHEMAS),
    )
    if row is None:
        logger.warning(
            "pgvector codec registration deferred: vector type absent; search_path=%s",
            await conn.fetchval("SELECT current_setting('search_path')"),
        )
        return False
    schema = row["schema_name"]
    await conn.set_type_codec(
        "vector",
        encoder=lambda v: "[" + ",".join(str(x) for x in v) + "]",
        decoder=lambda s: [float(x) for x in s.strip("[]").split(",")],
        schema=schema,
        format="text",
    )
    logger.debug("pgvector codec registered (schema=%s)", schema)
    return True


async def pgvector_catalog_state(conn: asyncpg.Connection) -> dict[str, object]:
    """Return safe catalog and connection state useful for codec diagnostics."""
    row = await conn.fetchrow(
        """
        SELECT current_setting('search_path') AS search_path,
               t.oid::bigint AS vector_type_oid,
               n.nspname AS vector_schema,
               e.extversion AS extension_version,
               en.nspname AS extension_schema
          FROM (SELECT 1) AS anchor
          LEFT JOIN pg_type AS t ON t.typname = 'vector'
          LEFT JOIN pg_namespace AS n ON n.oid = t.typnamespace
          LEFT JOIN pg_extension AS e ON e.extname = 'vector'
          LEFT JOIN pg_namespace AS en ON en.oid = e.extnamespace
         WHERE n.nspname = ANY($1::text[]) OR t.oid IS NULL
         ORDER BY array_position($1::text[], n.nspname)
         LIMIT 1
        """,
        list(_PGVECTOR_SCHEMAS),
    )
    return {
        "search_path": row["search_path"] if row else None,
        "vector_type_oid": row["vector_type_oid"] if row else None,
        "vector_schema": row["vector_schema"] if row else None,
        "extension_present": bool(row and row["extension_version"]),
        "extension_version": row["extension_version"] if row else None,
        "extension_schema": row["extension_schema"] if row else None,
    }


async def register_pgvector_codec(pool: asyncpg.Pool) -> dict[str, object]:
    """Register the pgvector codec on every existing connection after migrations.

    Acquire all currently existing connections before initializing any of
    them. The init callback covers future connections; this pass repairs
    connections warmed before the extension existed. A missing type or failed
    codec registration is a hard post-migration error, not a warning-only pass.
    """
    connections: list[asyncpg.Connection] = []
    registered = 0
    try:
        for _ in range(pool.get_size()):
            connections.append(await pool.acquire())
        for conn in connections:
            if not await _pgvector_codec_init(conn):
                state = await pgvector_catalog_state(conn)
                raise RuntimeError(
                    "pgvector type missing during post-migration codec registration: "
                    f"{state!r}"
                )
            registered += 1
        state = await pgvector_catalog_state(connections[0]) if connections else {}
        return {
            "codec_registered": registered == len(connections) and bool(connections),
            "connections_checked": len(connections),
            "connections_registered": registered,
            "catalog": state,
        }
    finally:
        for conn in connections:
            await pool.release(conn)


async def create_pool(
    config: WeftConfig,
    *,
    connect_timeout: float | None = None,
) -> asyncpg.Pool:
    """Create an asyncpg connection pool from config.

    If the initial connection fails and the DSN points to Supabase, this
    attempts to restore (unpause) the project via the Management API before
    retrying — but ONLY when ``config.supabase_access_token`` is set. Supabase
    free-tier projects auto-pause after ~1 week idle; without this the first
    connection after a pause dies with a raw socket error. When no token is
    configured, a paused project yields a clear actionable error (dashboard
    link) instead of auto-restoring. See ``weft.supabase``.
    """
    dsn = config.database.url
    # asyncpg doesn't accept psycopg2 scheme from testcontainers
    if "+psycopg2" in dsn:
        dsn = dsn.replace("+psycopg2", "")
    kwargs: dict = {
        "min_size": config.database.pool_min_size,
        "max_size": config.database.pool_max_size,
        "init": _pgvector_codec_init,
    }
    # Pool-return safety for the session-level app.user_id acquire() sets on
    # direct connections: asyncpg's default release reset (Connection.reset →
    # get_reset_query) runs ``RESET ALL`` (plus pg_advisory_unlock_all /
    # CLOSE ALL / UNLISTEN *), clearing any identity that escaped acquire()'s
    # finally-reset.  Keep the default hook — overriding it would drop those
    # other reset statements.  Pooler-flagged pools use SET LOCAL, which
    # clears itself when the scope's transaction ends.
    if connect_timeout is not None:
        # asyncpg's timeout bounds initial pool connection establishment; it is
        # separate from command_timeout and Pool.acquire wait timeouts.
        kwargs["timeout"] = max(0.001, connect_timeout)
    # Per-query ceiling: a stuck query is cancelled instead of hanging forever
    # and holding its connection out of the pool.
    if config.database.command_timeout is not None:
        kwargs["command_timeout"] = config.database.command_timeout
    if config.database.statement_cache_size is not None:
        kwargs["statement_cache_size"] = config.database.statement_cache_size
    # Supabase pooler requires statement_cache_size=0 (no prepared statements)
    elif _is_pooler_dsn(dsn):
        kwargs["statement_cache_size"] = 0
    # cloud Postgres providers. Do not weaken TLS verification for pooler
    # compatibility: a public deployment must authenticate the database peer.
    # A deployment may provide the provider's CA bundle when it is not present
    # in the runtime image trust store.
    if "supabase.co" in dsn or "supabase.com" in dsn or "sslmode=require" in dsn:
        ca_cert = config.database.ca_cert
        if config.database.ca_cert_file:
            try:
                ca_cert = config.database.ca_cert_file.read_text(encoding="utf-8")
            except OSError as exc:
                raise ValueError(
                    f"Database CA certificate file is unreadable: {config.database.ca_cert_file}"
                ) from exc
        if ca_cert:
            try:
                ssl_context = ssl.create_default_context(
                    cadata=ca_cert,
                )
                # Python 3.13 enables VERIFY_X509_STRICT by default. The
                # documented Supabase prod-ca-2021 root predates RFC 5280's
                # required CA key-usage extension, so strict mode rejects the
                # otherwise valid chain. Keep CERT_REQUIRED and hostname
                # verification; relax only this compatibility check.
                if hasattr(ssl, "VERIFY_X509_STRICT"):
                    ssl_context.verify_flags &= ~ssl.VERIFY_X509_STRICT
                kwargs["ssl"] = ssl_context
            except ssl.SSLError as exc:
                raise ValueError(
                    "WEFT_DATABASE_CA_CERT is not a valid PEM certificate bundle"
                ) from exc
        else:
            kwargs["ssl"] = ssl.create_default_context()

    try:
        pool = await asyncpg.create_pool(dsn, **kwargs)
        _ACQUIRE_TIMEOUTS[id(pool)] = config.database.acquire_timeout
        if _is_pooler_dsn(dsn):
            _POOLER_POOLS.add(id(pool))
        return pool
    except (ConnectionRefusedError, OSError) as exc:
        # A paused Supabase project refuses connections at the socket layer,
        # which asyncpg propagates as ConnectionRefusedError / TimeoutError /
        # socket.gaierror — all OSError subclasses. Only intercept when the DSN
        # is Supabase; everything else re-raises unchanged.
        from weft.supabase import (
            extract_project_ref,
            is_supabase_dsn,
            restore_project,
            wait_for_restore,
        )

        if not is_supabase_dsn(dsn):
            raise

        project_ref = extract_project_ref(dsn)
        if not project_ref:
            raise ConnectionError(
                f"Connection to Supabase failed: {exc}\n"
                "Your Supabase project may be paused. Unpause it at "
                "https://supabase.com/dashboard"
            ) from exc

        token = config.supabase_access_token
        if not token:
            # No token → don't auto-restore (account-scoped token, opt-in only).
            # Still upgrade the cryptic socket error into an actionable message.
            raise ConnectionError(
                f"Connection to Supabase failed (project likely paused): {exc}\n\n"
                "To auto-restore, set SUPABASE_ACCESS_TOKEN in your environment.\n"
                "Generate one at: https://supabase.com/dashboard/account/tokens\n\n"
                f"Or manually unpause project '{project_ref}' at:\n"
                f"https://supabase.com/dashboard/project/{project_ref}"
            ) from exc

        logger.warning(
            "Connection to Supabase failed — attempting to restore paused "
            "project %s",
            project_ref,
        )
        restore_timeout = connect_timeout or 30.0
        restore_parameters = inspect.signature(restore_project).parameters
        if "timeout" in restore_parameters:
            restored = await restore_project(
                project_ref, token, timeout=restore_timeout
            )
        else:
            # Preserve compatibility with existing injected restore adapters;
            # their enclosing create_pool call remains bounded by the caller.
            restored = await restore_project(project_ref, token)
        if not restored:
            raise ConnectionError(
                f"Failed to restore Supabase project '{project_ref}'. "
                "Check your SUPABASE_ACCESS_TOKEN or restore manually at:\n"
                f"https://supabase.com/dashboard/project/{project_ref}"
            ) from exc

        logger.info(
            "Restore request accepted — waiting for project %s to come online…",
            project_ref,
        )
        ready = await wait_for_restore(
            project_ref,
            token,
            timeout=restore_timeout,
            poll_interval=min(5.0, restore_timeout),
        )
        if not ready:
            raise ConnectionError(
                f"Supabase project '{project_ref}' restore was accepted but the "
                f"database did not become available within {restore_timeout:.1f}s. Check status at:\n"
                f"https://supabase.com/dashboard/project/{project_ref}"
            ) from exc

        logger.info(
            "Supabase project %s is back online — retrying connection",
            project_ref,
        )
        pool = await asyncpg.create_pool(dsn, **kwargs)
        _ACQUIRE_TIMEOUTS[id(pool)] = config.database.acquire_timeout
        if _is_pooler_dsn(dsn):
            _POOLER_POOLS.add(id(pool))
        return pool


def _validate_user_id(user_id: str) -> bool:
    """Validate a user_id string for safe interpolation into SET LOCAL.

    SET is a utility command — doesn't support $1 parameterization.
    Allow alphanumerics, dashes (UUIDs), and underscores
    (sentinels like ``__system_global_zathras__``).
    """
    return user_id.replace("-", "").replace("_", "").isalnum()


async def set_user_context_value(conn: asyncpg.Connection, user_id: str) -> bool:
    """Set ``app.user_id`` on a connection from an explicit user_id string.

    Issues ``SET LOCAL app.user_id = ...`` inside the current transaction.
    SET LOCAL is transaction-scoped, so the setting is automatically
    cleared when the transaction ends — no pool leakage.

    Returns True if the GUC was set, False if the user_id was rejected
    as suspicious (non-alphanumeric characters outside dashes/underscores).

    This is the explicit-identity variant of :func:`set_user_context`,
    which resolves identity from the ``current_user_id`` ContextVar.
    Both share the same validation and SET LOCAL logic.
    """
    if not _validate_user_id(user_id):
        logger.warning("Rejecting suspicious user_id: %r", user_id)
        return False
    await conn.execute(f"SET LOCAL app.user_id = '{user_id}'")
    return True


async def set_user_context(conn: asyncpg.Connection) -> None:
    """Set ``app.user_id`` on a connection from the current contextvar.

    Issues ``SET LOCAL app.user_id = ...`` when a user_id is present.
    SET LOCAL is transaction-scoped, so the setting is automatically
    cleared when the transaction ends — no pool leakage.

    When user_id is None (unauthenticated), no SET LOCAL is issued.
    ``current_setting('app.user_id', true)`` then returns the empty
    string, which matches no row's user_id, so RLS policies expose
    only the SYSTEM_GLOBAL sentinel rows.
    """
    user_id = _resolve_user_id()
    if user_id is not None:
        await set_user_context_value(conn, user_id)


@asynccontextmanager
async def acquire(pool: asyncpg.Pool) -> AsyncIterator[asyncpg.Connection]:
    """Acquire a connection with user identity context.

    Wraps ``pool.acquire()`` and issues a session-level
    ``SET app.user_id`` when a user is authenticated.  Unlike
    ``SET LOCAL``, a session-level SET needs no open transaction, so slow
    work inside the scope (LLM calls, embedding calls, consolidation)
    does not hold an idle-in-transaction connection.  The GUC is reset
    when the scope exits (normal return, exception, or cancellation), and
    asyncpg's default pool-release reset (``RESET ALL``) clears it again
    before the connection reaches the next acquirer.

    On transaction-mode poolers (Supabase pooler DSNs — see
    ``_POOLER_POOLS``) a session-level SET is not safe: the pooler may
    route later statements to other backends.  Those pools keep the base
    path — ``SET LOCAL app.user_id`` inside a transaction spanning the
    scope — re-accepting the idle-in-transaction hold in exchange for a
    correct identity.

    Also sets the ``_current_conn`` contextvar so downstream code can call
    ``get_db(pool)`` to reuse this RLS-scoped connection.

    **Idempotent:** if already inside an ``acquire()`` context,
    yields the existing connection without re-acquiring.  This
    makes it safe for store functions that call ``acquire()``
    internally (e.g. ``revise_memory``, ``record_feedback``) —
    when called from a tool that already holds the scope, they
    just reuse it.

    Usage::

        async with acquire(pool) as conn:
            rows = await conn.fetch("SELECT * FROM memories")
            # RLS automatically filters by the current user
    """
    existing = _current_conn.get(None)
    if existing is not None:
        # Already inside an acquire() context — reuse the connection.
        yield existing
        return

    # Bound the wait for a free connection: when the pool is drained, block only
    # up to acquire_timeout, then raise asyncio.TimeoutError instead of hanging
    # indefinitely. Falls back to a safe default for pools not built via
    # create_pool (e.g. raw test pools).
    acquire_timeout = _ACQUIRE_TIMEOUTS.get(id(pool), _DEFAULT_ACQUIRE_TIMEOUT)
    async with pool.acquire(timeout=acquire_timeout) as conn:
        user_id = _resolve_user_id()
        if user_id is not None and not _validate_user_id(user_id):
            # Same rejection behavior as set_user_context_value: log and
            # yield the connection without any identity set, so RLS sees
            # only the SYSTEM_GLOBAL sentinel rows.
            logger.warning("Rejecting suspicious user_id: %r", user_id)
            user_id = None
        token = _current_conn.set(conn)
        user_set = False
        try:
            if user_id is not None and id(pool) in _POOLER_POOLS:
                # Transaction-mode pooler: a session-level SET may land on a
                # backend different from the queries it must guard, so keep
                # the base behavior — SET LOCAL inside a transaction that
                # pins one backend for the scope.  The idle-in-transaction
                # hold this function otherwise avoids is re-accepted here
                # in exchange for a correct identity.
                async with conn.transaction():
                    await conn.execute(f"SET LOCAL app.user_id = '{user_id}'")
                    yield conn
            else:
                if user_id is not None:
                    # Session-level SET — no transaction wrapper.  The identity
                    # applies to every statement in the scope, and callers' own
                    # ``conn.transaction()`` blocks stay independent: BEGIN and
                    # COMMIT do not touch session-level GUCs.
                    await conn.execute(f"SET app.user_id = '{user_id}'")
                    user_set = True
                yield conn
        finally:
            _current_conn.reset(token)
            if user_set:
                # Guaranteed reset on every exit path.  A failure here
                # (dead connection, timeout) is logged, not raised: the
                # body's exception must not be masked, and asyncpg's
                # pool-release reset — or connection termination when the
                # reset fails — handles the leftover GUC.
                try:
                    await conn.execute("RESET app.user_id")
                except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
                    logger.warning(
                        "Failed to RESET app.user_id on scope exit: %s", exc
                    )
