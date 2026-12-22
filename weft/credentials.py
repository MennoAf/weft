"""First-class bearer-token credentials backed by the ``weft_tokens`` table.

Phase 2.5 L2 — issuance, lookup, listing, and revocation for credentials
that bind ``caller_mode`` to the bearer token at mint time. Phase 2's
poisoning defense trusts the ``X-Weft-Caller-Mode`` request header at
the middleware boundary, which means an agent holding a valid token can
also claim ``caller_mode=supervisor`` and we believe it. L4 closes that
escalation by resolving caller mode from the token's row instead of the
header — this module is the authoritative source for those rows.

Token format: ``weft-<43 base64url chars>``. The prefix lets operators
grep logs and run leak-detection scanners; the 32-byte random suffix is
chosen with ``secrets.token_urlsafe(32)``. The plaintext is shown to the
caller exactly once at issuance and is never stored — only the SHA-256
hex digest goes to the database, so a database compromise can't be
replayed against the auth path.

Storage decisions in ``weft/db/migrations.py`` migration 40:

* PK on ``token_hash`` makes lookup an O(1) index hit.
* ``caller_mode`` is enum-checked at the DB layer (``supervisor`` /
  ``agent``). A buggy caller can't sneak a third value in.
* ``revoked_at`` and ``expires_at`` are nullable timestamps. Lookup
  filters both — a revoked or expired token is indistinguishable from
  ``None`` to the rest of the system.

Out of scope here: the legacy ``WEFT_API_KEY`` bootstrap (L3), the
middleware rewire that calls :func:`lookup_token` (L4), and the CLI /
MCP surfaces (L5 / L6).
"""

from __future__ import annotations

import hashlib
import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Literal

import asyncpg
from pydantic import BaseModel

from weft.schema import SYSTEM_GLOBAL_USER_ID

logger = logging.getLogger(__name__)


CallerMode = Literal["supervisor", "agent"]
_VALID_CALLER_MODES: frozenset[str] = frozenset({"supervisor", "agent"})

TOKEN_PREFIX = "weft-"
_TOKEN_RANDOM_BYTES = 32  # secrets.token_urlsafe(32) → 43 base64url chars

# Marker label for the row created by :func:`bootstrap_legacy_api_key`.
# Every lookup that resolves to a row with this label is using the
# pre-Phase-2.5 ``WEFT_API_KEY`` env-var path; we want operators to see
# that signal in production logs without flooding them.
LEGACY_ENV_KEY_LABEL = "legacy-env-key"
_LEGACY_WARN_INTERVAL_SECONDS = 3600  # once per process per hour
_legacy_last_warned_at: float | None = None

# The RLS bypass sentinel backfilled by migration 36 — the canonical value
# is ``weft.schema.SYSTEM_GLOBAL_USER_ID``. ``weft_tokens`` is service-role
# only (no RLS), so the credential helpers must refuse to act under this
# identity themselves: a token owned by the sentinel would authenticate a
# caller as system-wide, defeating the per-user boundaries the rest of the
# schema enforces.
SYSTEM_SENTINEL_USER_ID = SYSTEM_GLOBAL_USER_ID


def is_usable_owner_identity(user_id: str | None) -> bool:
    """True iff *user_id* names a real owner a credential may bind to.

    Fail-closed for the Phase-2.5 L6 self-only gate: a missing (None /
    empty) identity and the RLS system sentinel both return False, so
    MCP callers are refused instead of acting under an unusable owner.
    """
    return bool(user_id) and user_id != SYSTEM_SENTINEL_USER_ID


def _maybe_warn_legacy_env_key(row: TokenRow) -> None:
    """Emit a deprecation WARNING if *row* came from the legacy
    bootstrap path. Rate-limited once per process per hour so a
    chatty client doesn't drown the log."""
    if row.label != LEGACY_ENV_KEY_LABEL:
        return
    global _legacy_last_warned_at
    import time

    now_mono = time.monotonic()
    if (
        _legacy_last_warned_at is None
        or now_mono - _legacy_last_warned_at >= _LEGACY_WARN_INTERVAL_SECONDS
    ):
        _legacy_last_warned_at = now_mono
        logger.warning(
            "Legacy WEFT_API_KEY env-var auth still in use (user=%s). "
            "Mint per-client tokens via `weft tokens issue` and migrate "
            "before the env-var path is removed.",
            row.user_id,
        )


class TokenRow(BaseModel):
    """A row in ``weft_tokens``. Never carries the plaintext token —
    that's returned separately by :func:`issue_token` and discarded
    after the caller persists or hands it off."""

    token_hash: str
    user_id: str
    caller_mode: CallerMode
    label: str | None = None
    created_at: datetime
    last_used_at: datetime | None = None
    expires_at: datetime | None = None
    revoked_at: datetime | None = None

    model_config = {"frozen": True}

    def is_active(self, *, now: datetime | None = None) -> bool:
        """True iff the row would resolve via :func:`lookup_token`.

        Mirrors the SQL filter so callers (CLI listing, audits) can
        check status without re-querying. ``now`` is injectable for
        tests; production callers should leave it as None."""
        ts = now or datetime.now(timezone.utc)
        if self.revoked_at is not None:
            return False
        if self.expires_at is not None and self.expires_at <= ts:
            return False
        return True


def _hash_plaintext(plaintext: str) -> str:
    """SHA-256 hex digest of the plaintext token.

    Hex digest (not raw bytes) so the value round-trips through ``TEXT``
    columns without base64 encoding. Constant-time compare isn't needed
    here — we hash before lookup, so the DB does an exact-match index
    probe rather than a string compare against the plaintext."""
    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


def _mint_plaintext() -> str:
    """Generate a fresh ``weft-<random>`` token. 32 random bytes →
    256 bits of entropy → ~43 base64url chars after the prefix."""
    return f"{TOKEN_PREFIX}{secrets.token_urlsafe(_TOKEN_RANDOM_BYTES)}"


def _row_to_model(row: asyncpg.Record) -> TokenRow:
    return TokenRow(
        token_hash=row["token_hash"],
        user_id=row["user_id"],
        caller_mode=row["caller_mode"],
        label=row["label"],
        created_at=row["created_at"],
        last_used_at=row["last_used_at"],
        expires_at=row["expires_at"],
        revoked_at=row["revoked_at"],
    )


async def issue_token(
    pool: asyncpg.Pool,
    *,
    user_id: str,
    caller_mode: CallerMode,
    label: str | None = None,
    expires_in: timedelta | None = None,
) -> tuple[str, TokenRow]:
    """Mint a new bearer credential.

    Returns ``(plaintext, row)``. Plaintext is the **only** time the
    caller can see the unhashed token — hand it to the operator (or the
    container being provisioned) and forget it. ``row`` is what gets
    persisted; it's safe to log.

    Caller is responsible for storing the plaintext somewhere durable
    (1Password, env var, secret manager) before this function returns
    — there is no recovery path if it's lost."""
    if caller_mode not in _VALID_CALLER_MODES:
        # The DB CHECK would reject this anyway, but failing here gives a
        # clean Python-level error before we burn a round-trip.
        raise ValueError(
            f"caller_mode must be 'supervisor' or 'agent', got {caller_mode!r}"
        )
    if not user_id:
        raise ValueError("user_id is required")

    plaintext = _mint_plaintext()
    token_hash = _hash_plaintext(plaintext)
    expires_at = (
        datetime.now(timezone.utc) + expires_in if expires_in is not None else None
    )

    row = await pool.fetchrow(
        """
        INSERT INTO weft_tokens (
            token_hash, user_id, caller_mode, label, expires_at
        ) VALUES ($1, $2, $3, $4, $5)
        RETURNING token_hash, user_id, caller_mode, label,
                  created_at, last_used_at, expires_at, revoked_at
        """,
        token_hash,
        user_id,
        caller_mode,
        label,
        expires_at,
    )
    logger.info(
        "issued token user=%s caller_mode=%s label=%s expires_at=%s",
        user_id, caller_mode, label, expires_at,
    )
    return plaintext, _row_to_model(row)


# How stale ``last_used_at`` may get before a lookup refreshes it.
# ``last_used_at`` is an operator-audit artifact, never an auth input:
# the stored value may trail real usage by up to this lag, and nothing
# in the auth path consults it. In exchange, an authenticated request
# is a read-only SELECT in the common case — the per-request UPDATE
# this replaces issued a new row version on every call and serialized
# concurrent requests from the same token on row-lock contention
# (public issue #23: at sustained load that is ~87 row-versions/hour
# of churn plus autovacuum pressure).
LAST_USED_AT_BUMP_LAG = timedelta(seconds=300)


async def lookup_token(
    pool: asyncpg.Pool, plaintext_token: str
) -> TokenRow | None:
    """Resolve a bearer token to its row, or None.

    Returns None for: unknown hashes, revoked rows, and expired rows.
    Callers (the middleware) cannot tell the three cases apart — that's
    intentional, otherwise a probe could distinguish "this token never
    existed" from "this token existed but was revoked."

    Authentication itself is a read-only SELECT. ``last_used_at`` is
    refreshed only when the stored value is older than
    ``LAST_USED_AT_BUMP_LAG`` — see :func:`_maybe_bump_last_used_at` —
    so it stays accurate to within that lag: operator-audit quality,
    not per-request precision. Because the bump runs after the SELECT,
    the returned row shows ``last_used_at`` as of auth time; the very
    first lookup of a fresh token returns ``None`` even though its
    bump lands moments later. Consumers must treat the field as an
    audit artifact, not "last request time".

    The bump is fire-and-forget from the caller's perspective; if the
    write fails it doesn't fail the lookup."""
    if not plaintext_token:
        return None

    token_hash = _hash_plaintext(plaintext_token)
    row = await pool.fetchrow(
        """
        SELECT token_hash, user_id, caller_mode, label,
               created_at, last_used_at, expires_at, revoked_at
        FROM weft_tokens
        WHERE token_hash = $1
          AND revoked_at IS NULL
          AND (expires_at IS NULL OR expires_at > now())
        """,
        token_hash,
    )
    if row is None:
        return None
    model = _row_to_model(row)
    await _maybe_bump_last_used_at(pool, token_hash, model.last_used_at)
    _maybe_warn_legacy_env_key(model)
    return model


async def _maybe_bump_last_used_at(
    pool: asyncpg.Pool,
    token_hash: str,
    last_used_at: datetime | None,
) -> None:
    """Refresh ``last_used_at`` at most once per ``LAST_USED_AT_BUMP_LAG``.

    Operator-audit semantics: after this runs, the stored timestamp
    means "this token was used no earlier than now minus the lag" — a
    window, not an instant. Nothing reads the field for auth, so a
    few minutes of staleness costs nothing. The bound also assumes
    roughly synchronized app and database clocks; skew only shifts
    bump frequency, never the write bound, which the SQL WHERE
    clause enforces on database time.

    The staleness decision runs twice on purpose. The Python-side
    check — against the value the auth SELECT already read — skips
    the write entirely for the common case of a token used again
    inside the lag window. The UPDATE's WHERE clause then re-checks
    the same condition against *current* database state, so racing
    lookups from separate processes can all issue the statement yet
    only the first to win the row lock produces a new row version;
    the rest affect zero rows. Throttling lives in the database, not
    in any in-process cache, so it holds across restarts and across
    multiple server instances.

    Any database failure here is swallowed at DEBUG level: a missed
    audit bump must never fail an authentication."""
    if (
        last_used_at is not None
        and datetime.now(timezone.utc) - last_used_at < LAST_USED_AT_BUMP_LAG
    ):
        return
    try:
        await pool.execute(
            """
            UPDATE weft_tokens
            SET last_used_at = now()
            WHERE token_hash = $1
              AND revoked_at IS NULL
              AND (expires_at IS NULL OR expires_at > now())
              AND (last_used_at IS NULL
                   OR last_used_at < now() - $2::interval)
            """,
            token_hash,
            LAST_USED_AT_BUMP_LAG,
        )
    except asyncpg.PostgresError as exc:
        logger.debug(
            "last_used_at bump skipped for hash=%s…: %s",
            token_hash[:8], exc,
        )


async def revoke_token(
    pool: asyncpg.Pool,
    token_hash: str,
    *,
    owner_user_id: str | None = None,
) -> bool:
    """Revoke by token_hash. Idempotent: returns True the first time
    the row flips revoked_at, False on subsequent calls (already
    revoked) and on unknown hashes.

    The argument is the **hash**, not plaintext. CLI / MCP surfaces
    derive the hash from a label / partial match before calling here —
    we never want a revocation path that takes plaintext, because that
    would re-introduce the leak vector L1 was designed to close.

    ``owner_user_id`` — when set (the MCP self-only path), the UPDATE
    carries ``AND user_id = $2`` so the ownership check and the
    revoke flip happen in a single atomic statement. A caller can only
    revoke a row it owns; a foreign-owned hash is indistinguishable
    from unknown / already-revoked in the response (probe-resistance).
    ``None`` keeps the unrestricted operator path — the local
    ``weft tokens`` CLI is an admin surface and may revoke any hash.
    """
    if not token_hash:
        return False
    if owner_user_id is not None and not is_usable_owner_identity(owner_user_id):
        # Defensive: a caller that slipped past the MCP gate can't
        # launder a blank or sentinel owner into an unrestricted revoke.
        logger.warning(
            "revoke_token refused unusable owner_user_id=%r",
            owner_user_id,
        )
        return False

    if owner_user_id is not None:
        result = await pool.execute(
            """
            UPDATE weft_tokens
            SET revoked_at = now()
            WHERE token_hash = $1 AND user_id = $2 AND revoked_at IS NULL
            """,
            token_hash,
            owner_user_id,
        )
    else:
        result = await pool.execute(
            """
            UPDATE weft_tokens
            SET revoked_at = now()
            WHERE token_hash = $1 AND revoked_at IS NULL
            """,
            token_hash,
        )
    # asyncpg returns "UPDATE <rowcount>" — parse the count.
    _, _, count_str = result.partition(" ")
    try:
        flipped = int(count_str.strip()) > 0
    except ValueError:
        flipped = False
    if flipped:
        logger.info("revoked token hash=%s…", token_hash[:8])
    return flipped


async def list_tokens(
    pool: asyncpg.Pool,
    user_id: str,
    *,
    include_revoked: bool = False,
) -> list[TokenRow]:
    """List a user's tokens, newest first.

    Default omits revoked rows so the common path (``weft tokens list``)
    only shows live credentials. Pass ``include_revoked=True`` for
    audits / forensics — expired-but-not-revoked rows are always
    included so operators see what aged out."""
    if include_revoked:
        rows = await pool.fetch(
            """
            SELECT token_hash, user_id, caller_mode, label,
                   created_at, last_used_at, expires_at, revoked_at
            FROM weft_tokens
            WHERE user_id = $1
            ORDER BY created_at DESC
            """,
            user_id,
        )
    else:
        rows = await pool.fetch(
            """
            SELECT token_hash, user_id, caller_mode, label,
                   created_at, last_used_at, expires_at, revoked_at
            FROM weft_tokens
            WHERE user_id = $1 AND revoked_at IS NULL
            ORDER BY created_at DESC
            """,
            user_id,
        )
    return [_row_to_model(r) for r in rows]


async def bootstrap_legacy_api_key(
    pool: asyncpg.Pool,
    *,
    api_key: str | None,
    default_user_id: str | None,
) -> bool:
    """Insert a token row for the legacy ``WEFT_API_KEY`` env var.

    Phase 2.5's L4 will resolve every API-key auth through
    :func:`lookup_token`. For deployments that still hand the server its
    bearer credential via ``WEFT_API_KEY``, this bootstrap inserts a
    matching row at startup so existing clients keep working without
    operator intervention.

    Behaviour matrix:

    * ``api_key`` is None / empty → no-op, returns False. Local dev
      mode and OAuth-only deployments take this path.
    * ``api_key`` set but ``default_user_id`` is None → no-op, returns
      False. The row needs a ``user_id``, and the existing
      ``UserIdentityMiddleware`` already requires ``WEFT_DEFAULT_USER_ID``
      for API-key clients to be scoped to a user; without it bootstrap
      would create an unreachable row.
    * Hash already present in ``weft_tokens`` → no-op, returns False.
      Idempotent across restarts and across racing instances.
    * Hash missing → INSERT a row tagged ``(default_user_id,
      'supervisor', label='legacy-env-key')``, returns True.

    The deprecation warning fires from :func:`lookup_token`, not here —
    bootstrap itself is a one-line INFO log per cold start, not per
    request.
    """
    if not api_key:
        return False
    if not default_user_id:
        logger.warning(
            "WEFT_API_KEY is set but WEFT_DEFAULT_USER_ID is not — "
            "skipping legacy token bootstrap. API-key clients will "
            "continue using the HMAC-compare path until L4 ships."
        )
        return False

    token_hash = _hash_plaintext(api_key)
    # ON CONFLICT DO NOTHING is the race-safe idempotency primitive —
    # two server instances starting simultaneously can both call this
    # function and only one row will land.
    result = await pool.execute(
        """
        INSERT INTO weft_tokens (token_hash, user_id, caller_mode, label)
        VALUES ($1, $2, 'supervisor', $3)
        ON CONFLICT (token_hash) DO NOTHING
        """,
        token_hash,
        default_user_id,
        LEGACY_ENV_KEY_LABEL,
    )
    # asyncpg returns "INSERT <oid> <rowcount>" — the count is the last
    # token, not the first whitespace split.
    try:
        inserted = int(result.rsplit(" ", 1)[-1]) > 0
    except ValueError:
        inserted = False
    if inserted:
        logger.info(
            "bootstrapped legacy WEFT_API_KEY as token row "
            "(user=%s, label=%s)",
            default_user_id, LEGACY_ENV_KEY_LABEL,
        )
    return inserted
