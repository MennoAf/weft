"""Episode turns store — append-one writes, range queries, importance pruning.

Turn-tier dialogue trace lives under the existing episodes umbrella. Reads
and writes go through this module; the MCP `weft_turn_append` tool wraps
``append_turn`` and computes embeddings inline before insert (same pattern
as `weft_remember` → `store_memory`).

Design notes:

* ``append_turn`` is race-safe under concurrent inserts to the same
  ``episode_id``. We use a transaction-scoped Postgres advisory lock keyed
  to the episode_id to serialize concurrent appenders. The turn_index is
  computed inside the same transaction via
  ``(SELECT COALESCE(MAX(turn_index), -1) + 1 ...)`` so there's no read/write
  race. The advisory lock is per-transaction, so it auto-releases on commit
  or rollback. Cost is one cheap GUC call per append; no schema impact.
* All reads honor RLS — the caller's ``app.user_id`` GUC determines
  visibility. Service-side callers (graduation, benchmark adapters) set
  the GUC explicitly.

Spec: weft-d3a2ef78. Loom epic: loom-52ffc3a2.
"""

from __future__ import annotations

import logging
import math
import os
import time
import zlib
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, TYPE_CHECKING, Callable, Iterable, Literal, Mapping, Sequence

import asyncpg

from weft.db.connection import acquire, get_db
from weft.models import EpisodeTurn, EpisodeTurnCreate, TurnRole
from weft.replay import REPLAY_QUEUE_STALENESS_DAYS, REPLAY_QUEUE_STATUS_PENDING
from weft.tokens import estimate_tokens

# Retention thresholds imported from episodes to keep a single source of truth.
# Import deferred to module body (not top-level) to avoid a circular import:
# episodes imports episode_turns (list_turns), episode_turns must not import
# episodes at module load time. The constants are read at call time inside the
# function bodies, which is safe.
def _graduation_constants() -> tuple[float, int, int]:
    """Lazy import guard — returns (HIGH_THRESHOLD, TTL_DAYS, TTL_DAYS_NO_SCORE)."""
    from weft.episodes import (  # noqa: PLC0415
        GRADUATION_HIGH_IMPORTANCE_THRESHOLD,
        GRADUATION_TURN_TTL_DAYS,
        GRADUATION_TURN_TTL_DAYS_NO_SCORE,
    )
    return (
        GRADUATION_HIGH_IMPORTANCE_THRESHOLD,
        GRADUATION_TURN_TTL_DAYS,
        GRADUATION_TURN_TTL_DAYS_NO_SCORE,
    )

if TYPE_CHECKING:
    from weft.embeddings.base import EmbeddingProvider

logger = logging.getLogger(__name__)

# Single source of truth for the replay-in-flight retention guard, shared by all
# four prune paths so they can never drift apart (they had four identical copies).
# A turn is protected while a replay_queue row still references it AND that row is
# BOTH pending AND fresh (created within REPLAY_QUEUE_STALENESS_DAYS). The age
# bound is the defense-in-depth fix for weft-99cac4e5: a row orphaned in 'pending'
# (executor never ran, unwritable user_id, poison row) stops pinning its turns
# once stale, so graduated episodes past TTL can finally shed them. Constants are
# module-owned (not user input), so f-string interpolation here is injection-safe.
_REPLAY_PENDING_RETENTION_GUARD = f"""
          AND NOT EXISTS (
              SELECT 1 FROM replay_queue rq
              WHERE rq.status = '{REPLAY_QUEUE_STATUS_PENDING}'
                AND rq.created_at > now() - ('{REPLAY_QUEUE_STALENESS_DAYS} days')::interval
                AND episode_turns.id = ANY(rq.turn_ids)
          )"""

# Namespace for pg_advisory_xact_lock(int, int) — keeps episode_turns locks
# disjoint from any other module's advisory lock space. Both args are
# signed int32, so this constant must fit in 31 bits.
_TURN_APPEND_LOCK_NAMESPACE = 0x4554_5552  # 'ETUR'


def _positive_int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def turn_max_content_bytes() -> int:
    return _positive_int_env("WEFT_TURN_MAX_CONTENT_BYTES", 65536)


def turn_max_page_limit() -> int:
    return _positive_int_env("WEFT_TURN_MAX_PAGE_LIMIT", 200)


class TurnEventConflict(RuntimeError):
    """A replay reused an event ID with a different payload."""

    def __init__(self, event_id: str, reason: str):
        self.event_id = event_id
        self.reason = reason
        super().__init__(f"event_id {event_id!r}: {reason}")


class TurnContentTooLarge(ValueError):
    """Turn content exceeds the live UTF-8 byte cap."""

    def __init__(self, limit_bytes: int, actual_bytes: int):
        self.limit_bytes = limit_bytes
        self.actual_bytes = actual_bytes
        super().__init__(f"turn content is {actual_bytes} bytes (limit {limit_bytes})")


def checked_turn_content(content: str) -> bytes:
    data = content.encode("utf-8")
    limit = turn_max_content_bytes()
    if len(data) > limit:
        raise TurnContentTooLarge(limit, len(data))
    return data


async def append_turn(
    pool: asyncpg.Pool,
    create: EpisodeTurnCreate,
    *,
    embedding: list[float] | None = None,
) -> EpisodeTurn:
    """Append a turn and return the stored row (legacy store interface)."""
    turn, _ = await append_turn_ex(pool, create, embedding=embedding)
    return turn


async def append_turn_ex(
    pool: asyncpg.Pool,
    create: EpisodeTurnCreate,
    *,
    embedding: list[float] | None = None,
) -> tuple[EpisodeTurn, bool]:
    """Serialize appends per episode and report whether the event was replayed."""
    checked_turn_content(create.content)
    occurred_at = create.occurred_at or datetime.now(timezone.utc)
    token_count = estimate_tokens(create.content)

    # Reuse the request connection carrying SET LOCAL app.user_id under RLS.
    async with acquire(pool) as conn:
        async with conn.transaction():
            # Scope the advisory lock by hashing episode_id into a 32-bit int.
            # Collisions across episodes are harmless (just rare extra serialization);
            # within an episode, concurrent appenders queue on the same lock.
            lock_key = _episode_lock_key(create.episode_id)
            await conn.execute(
                "SELECT pg_advisory_xact_lock($1, $2)",
                _TURN_APPEND_LOCK_NAMESPACE,
                lock_key,
            )

            existing = await _find_event(conn, create)
            if existing is not None:
                return existing, True
            try:
                async with conn.transaction():
                    row = await _insert_turn(conn, create, occurred_at, token_count, embedding)
            except asyncpg.UniqueViolationError:
                # The savepoint leaves the outer transaction usable for the re-read.
                existing = await _find_event(conn, create)
                if existing is None:
                    raise
                return existing, True
            return _row_to_turn(row), False


async def _find_event(conn, create: EpisodeTurnCreate) -> EpisodeTurn | None:
    if create.event_id is None:
        return None
    row = await conn.fetchrow(
        "SELECT * FROM episode_turns WHERE episode_id = $1 AND event_id = $2",
        create.episode_id, create.event_id,
    )
    if row is None:
        return None
    for field, value in (
        ("content", create.content), ("role", create.role.value),
        ("source_session_id", create.source_session_id),
    ):
        if row[field] != value:
            raise TurnEventConflict(create.event_id, f"{field} differs from stored event")
    return _row_to_turn(row)


async def _insert_turn(
    conn: asyncpg.Connection,
    create: EpisodeTurnCreate,
    occurred_at: datetime,
    token_count: int,
    embedding: list[float] | None,
) -> asyncpg.Record:
    row = await conn.fetchrow(
        """
        INSERT INTO episode_turns (
            id, episode_id, turn_index, role, content, occurred_at,
            embedding, trace_id, source_session_id, token_count, event_id
        )
        SELECT $1, $2, COALESCE(MAX(turn_index), -1) + 1, $3, $4, $5,
               $6::vector, $7, $8, $9, $10
        FROM episode_turns WHERE episode_id = $2
        RETURNING *
        """,
        f"et-{_short_id()}", create.episode_id, create.role.value, create.content,
        occurred_at, embedding, create.trace_id, create.source_session_id,
        token_count, create.event_id,
    )
    if row is None:
        raise RuntimeError(f"append_turn returned no row for episode {create.episode_id}")
    return row


def _episode_lock_key(episode_id: str) -> int:
    """Stable 32-bit signed int derived from episode_id for advisory lock keying.

    Postgres pg_advisory_xact_lock(int, int) takes 32-bit signed ints, so we
    fold the hash to fit. Collisions between distinct episodes are harmless
    (concurrent appenders to different episodes that hash-collide will
    serialize unnecessarily, but correctness is preserved).
    """
    return zlib.crc32(episode_id.encode("utf-8")) & 0x7FFFFFFF


async def max_turn_index(pool: asyncpg.Pool, episode_id: str, user_id: str) -> int | None:
    """Highest index visible to this owner, or None for an empty episode."""
    return await get_db(pool).fetchval(
        "SELECT MAX(turn_index) FROM episode_turns WHERE episode_id = $1 AND user_id = $2",
        episode_id, user_id,
    )


async def list_turns_page(
    pool: asyncpg.Pool, *, episode_id: str, user_id: str, after_turn_index: int,
    snapshot_max_turn_index: int, limit: int,
) -> tuple[list[asyncpg.Record], bool]:
    """Read raw rows within the snapshot; the MCP serializer handles redaction."""
    rows = await get_db(pool).fetch(
        """
        SELECT id AS turn_id, turn_index, event_id, role, content,
               occurred_at, trace_id, source_session_id
        FROM episode_turns
        WHERE episode_id = $1 AND user_id = $2 AND turn_index > $3 AND turn_index <= $4
        ORDER BY turn_index ASC LIMIT $5
        """,
        episode_id, user_id, after_turn_index, snapshot_max_turn_index, limit + 1,
    )
    return rows[:limit], len(rows) > limit


async def get_turn(pool: asyncpg.Pool, turn_id: str) -> EpisodeTurn | None:
    """Fetch a single turn by ID."""
    row = await get_db(pool).fetchrow(
        "SELECT * FROM episode_turns WHERE id = $1", turn_id,
    )
    return _row_to_turn(row) if row else None


async def get_turns_by_ids(
    pool: asyncpg.Pool, turn_ids: list[str]
) -> list[EpisodeTurn]:
    """Fetch multiple turns by ID, preserving the order of ``turn_ids``.

    Ids that resolve to no row (deleted, or invisible under the current RLS
    context) are simply absent from the result. Used by the replay executor to
    hydrate a replay_queue row's ``turn_ids`` into EpisodeTurn objects.
    """
    if not turn_ids:
        return []
    rows = await get_db(pool).fetch(
        """
        SELECT * FROM episode_turns
        WHERE id = ANY($1::text[])
        ORDER BY array_position($1::text[], id)
        """,
        turn_ids,
    )
    return [_row_to_turn(r) for r in rows]


async def list_turns(
    pool: asyncpg.Pool,
    episode_id: str,
    *,
    limit: int = 200,
) -> list[EpisodeTurn]:
    """List all turns in an episode, ordered by turn_index ascending."""
    rows = await get_db(pool).fetch(
        """
        SELECT * FROM episode_turns
        WHERE episode_id = $1
        ORDER BY turn_index ASC
        LIMIT $2
        """,
        episode_id,
        limit,
    )
    return [_row_to_turn(r) for r in rows]


async def list_turns_in_range(
    pool: asyncpg.Pool,
    *,
    project_id: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = 200,
) -> list[EpisodeTurn]:
    """List turns within a time range, optionally scoped to a project.

    Joins through ``episodes`` for project scoping. The temporal range
    filter applies to ``occurred_at``, not ``created_at`` — turns may be
    backfilled with historical timestamps (e.g., Slack ingest, LongMemEval
    fixtures).
    """
    conditions: list[str] = []
    params: list = []
    idx = 1

    if since is not None:
        conditions.append(f"t.occurred_at >= ${idx}")
        params.append(since)
        idx += 1
    if until is not None:
        conditions.append(f"t.occurred_at <= ${idx}")
        params.append(until)
        idx += 1
    if project_id is not None:
        conditions.append(f"e.project_id = ${idx}")
        params.append(project_id)
        idx += 1

    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    join = "JOIN episodes e ON t.episode_id = e.id" if project_id else ""
    params.append(limit)

    query = f"""
        SELECT t.* FROM episode_turns t
        {join}
        {where}
        ORDER BY t.occurred_at ASC
        LIMIT ${idx}
    """
    rows = await get_db(pool).fetch(query, *params)
    return [_row_to_turn(r) for r in rows]


async def delete_turns_below_importance(
    pool: asyncpg.Pool,
    threshold: float,
    *,
    older_than_days: int = 30,
) -> int:
    """Prune low-importance turns whose owning episode graduated long enough ago.

    Used by graduation policy: high-importance turns persist indefinitely;
    mid/low-importance turns are dropped once their episode has been
    ``status = 'graduated'`` for more than ``older_than_days``. Turns whose
    score is NULL (Face offline) are NOT touched here — the age-only
    fallback policy lives in graduate_episode and runs as a separate
    statement.

    Returns the number of turns deleted.
    """
    if older_than_days <= 0:
        raise ValueError(
            f"ttl_days must be positive: older_than_days={older_than_days}"
        )
    result = await get_db(pool).execute(
        f"""
        DELETE FROM episode_turns
        WHERE importance_score IS NOT NULL
          AND importance_score < $1
          AND episode_id IN (
              SELECT id FROM episodes
              WHERE status = 'graduated'
                AND ended_at IS NOT NULL
                AND ended_at < now() - ($2 || ' days')::interval
          )
          AND NOT EXISTS (
              SELECT 1 FROM belief_claims bc
              WHERE bc.status IN ('active', 'superseded')
                AND episode_turns.id = ANY(bc.evidence_turn_ids)
          )
{_REPLAY_PENDING_RETENTION_GUARD}
        """,
        threshold,
        str(older_than_days),
    )
    return int(result.split()[-1])


async def delete_turns_for_graduated_episode(
    pool: asyncpg.Pool,
    *,
    older_than_days: int,
) -> int:
    """Age-only fallback prune. Drops ALL turns of episodes graduated
    longer than ``older_than_days`` ago, regardless of importance_score.

    Used when Face is offline (score IS NULL across the board) and the
    only signal is age. Graduation policy invokes this with a longer TTL
    than the importance-aware path.
    """
    if older_than_days <= 0:
        raise ValueError(
            f"ttl_days must be positive: older_than_days={older_than_days}"
        )
    result = await get_db(pool).execute(
        f"""
        DELETE FROM episode_turns
        WHERE episode_id IN (
            SELECT id FROM episodes
            WHERE status = 'graduated'
              AND ended_at IS NOT NULL
              AND ended_at < now() - ($1 || ' days')::interval
        )
          AND NOT EXISTS (
              SELECT 1 FROM belief_claims bc
              WHERE bc.status IN ('active', 'superseded')
                AND episode_turns.id = ANY(bc.evidence_turn_ids)
          )
{_REPLAY_PENDING_RETENTION_GUARD}
        """,
        str(older_than_days),
    )
    return int(result.split()[-1])


async def delete_turns_after_graduation(
    pool: asyncpg.Pool,
    *,
    high_threshold: float | None = None,
    ttl_days_scored: int | None = None,
    ttl_days_no_score: int | None = None,
) -> dict[str, int]:
    """Sweep turns whose episode has been graduated long enough.

    Two policies in one sweep:
    - Score-aware: turns whose episode graduated > ttl_days_scored ago AND
      importance_score < high_threshold are deleted.
    - Score-blind fallback (Face offline): turns whose episode graduated >
      ttl_days_no_score ago AND importance_score IS NULL are deleted.

    Turns whose importance_score >= high_threshold are RETAINED indefinitely
    regardless of age. Turns belonging to non-graduated episodes are ignored.

    Default values for threshold and TTLs come from the module-level constants
    in weft.episodes. Pass explicit values at the call site to override.

    Returns counts: {"scored_deleted": int, "no_score_deleted": int}.
    """
    _default_threshold, _default_ttl_scored, _default_ttl_no_score = _graduation_constants()
    if high_threshold is None:
        high_threshold = _default_threshold
    if ttl_days_scored is None:
        ttl_days_scored = _default_ttl_scored
    if ttl_days_no_score is None:
        ttl_days_no_score = _default_ttl_no_score

    if ttl_days_scored <= 0 or ttl_days_no_score <= 0:
        raise ValueError(
            f"ttl_days must be positive: scored={ttl_days_scored}, "
            f"no_score={ttl_days_no_score}"
        )

    db = get_db(pool)

    # Score-aware path: delete turns with a score below threshold whose
    # episode graduated long enough ago.  Turns anchored by an active or
    # superseded belief_claim are skipped — provenance-loss prevention
    # per docs/architecture/belief_view.md §6.4.
    scored_result = await db.execute(
        f"""
        DELETE FROM episode_turns
        WHERE importance_score IS NOT NULL
          AND importance_score < $1
          AND episode_id IN (
              SELECT id FROM episodes
              WHERE status = 'graduated'
                AND ended_at IS NOT NULL
                AND ended_at < now() - ($2 || ' days')::interval
          )
          AND NOT EXISTS (
              SELECT 1 FROM belief_claims bc
              WHERE bc.status IN ('active', 'superseded')
                AND episode_turns.id = ANY(bc.evidence_turn_ids)
          )
{_REPLAY_PENDING_RETENTION_GUARD}
        """,
        high_threshold,
        str(ttl_days_scored),
    )
    scored_deleted = int(scored_result.split()[-1])

    # Score-blind fallback: delete turns with NULL importance_score whose
    # episode graduated past the shorter no-score TTL.  Same prune-guard
    # applies — a NULL-score turn is still anchored if a belief_claim
    # references it.
    no_score_result = await db.execute(
        f"""
        DELETE FROM episode_turns
        WHERE importance_score IS NULL
          AND episode_id IN (
              SELECT id FROM episodes
              WHERE status = 'graduated'
                AND ended_at IS NOT NULL
                AND ended_at < now() - ($1 || ' days')::interval
          )
          AND NOT EXISTS (
              SELECT 1 FROM belief_claims bc
              WHERE bc.status IN ('active', 'superseded')
                AND episode_turns.id = ANY(bc.evidence_turn_ids)
          )
{_REPLAY_PENDING_RETENTION_GUARD}
        """,
        str(ttl_days_no_score),
    )
    no_score_deleted = int(no_score_result.split()[-1])

    return {"scored_deleted": scored_deleted, "no_score_deleted": no_score_deleted}


# --- Occurrence aggregation ---


@dataclass(frozen=True, slots=True)
class TurnOccurrence:
    """One distinct conversation occurrence represented by retrieved turns."""

    occurrence_id: str
    occurred_at: datetime
    turn_ids: tuple[str, ...]
    evidence: str


@dataclass(frozen=True, slots=True)
class OccurrenceSummary:
    """Distinct occurrence count plus auditable evidence."""

    count: int
    occurrences: tuple[TurnOccurrence, ...]


def summarize_occurrences(
    turns: Iterable[EpisodeTurn],
    *,
    basis: str = "distinct_conversations",
    max_evidence_chars: int = 240,
) -> OccurrenceSummary:
    """Group retrieved turns into distinct conversation occurrences.

    Product semantics are explicit:

    * ``distinct_conversations`` groups by ``episode_id``.
    * ``distinct_days`` groups by the UTC calendar date of ``occurred_at``.

    Multiple matching turns in one group count once, with the earliest
    matching timestamp and a bounded evidence excerpt. This is intentionally
    conservative; semantic clustering across separate conversations belongs
    in a later, explicitly scored layer.
    """
    if basis not in {"distinct_conversations", "distinct_days"}:
        raise ValueError(
            "basis must be 'distinct_conversations' or 'distinct_days'"
        )
    grouped: dict[str, list[EpisodeTurn]] = {}
    for turn in turns:
        key = (
            turn.episode_id
            if basis == "distinct_conversations"
            else turn.occurred_at.astimezone(timezone.utc).date().isoformat()
        )
        grouped.setdefault(key, []).append(turn)

    occurrences: list[TurnOccurrence] = []
    for occurrence_id, members in grouped.items():
        ordered = sorted(members, key=lambda turn: turn.occurred_at)
        evidence = " ".join(turn.content.strip() for turn in ordered if turn.content.strip())
        occurrences.append(
            TurnOccurrence(
                occurrence_id=occurrence_id,
                occurred_at=ordered[0].occurred_at,
                turn_ids=tuple(turn.id for turn in ordered),
                evidence=evidence[:max_evidence_chars],
            )
        )
    occurrences.sort(key=lambda occurrence: occurrence.occurred_at)
    return OccurrenceSummary(count=len(occurrences), occurrences=tuple(occurrences))


# --- Recall ---


# RRF "k" constant — a value of 60 is the standard from Cormack et al. and
# is what weft.store.search_hybrid uses. Same value here to keep behavior
# consistent across tiers.
_RRF_K = 60

RetrievalPolicySignal = Literal["baseline", "session_diverse"]


class RetrievalPolicyContractError(ValueError):
    """Stable failure for an invalid explicit retrieval policy contract."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(f"{code}: {message}")


class TurnRetrievalError(RuntimeError):
    """Structured SQL failure while retrieving turn evidence."""

    def __init__(self, phase: str, cause: BaseException):
        self.phase = phase
        self.code = f"{phase}_search_failed"
        self.cause_type = type(cause).__name__
        super().__init__(f"{self.code}: {self.cause_type}")


def validate_retrieval_policy_contract(
    *,
    retrieval_policy: RetrievalPolicySignal | None,
    top_k: int,
    result_limit: int | None,
    ordered_pool: Sequence[str] | None = None,
    ordered_session_pairs: Sequence[tuple[str, str]] | None = None,
    turn_session_map: Mapping[str, str] | None = None,
) -> None:
    """Validate the opt-in selector boundary without touching the database."""
    if retrieval_policy not in (None, "baseline", "session_diverse"):
        raise RetrievalPolicyContractError("unsupported_policy", "unknown retrieval policy")
    if retrieval_policy != "session_diverse":
        return
    if result_limit is None:
        raise RetrievalPolicyContractError("missing_result_limit", "session_diverse requires result_limit")
    if result_limit < top_k:
        raise RetrievalPolicyContractError("result_limit_below_top_k", "result_limit must be >= top_k")
    pool = list(ordered_pool or ())
    if ordered_session_pairs is not None:
        seen: set[str] = set()
        for turn_id, _session_id in ordered_session_pairs:
            if turn_id in seen:
                raise RetrievalPolicyContractError("duplicate_turn_id", f"duplicate turn ID: {turn_id}")
            seen.add(turn_id)
        mapping = dict(ordered_session_pairs)
    else:
        mapping = dict(turn_session_map or {})
    pool_set = set(pool)
    if len(pool_set) != len(pool):
        raise RetrievalPolicyContractError("duplicate_turn_id", "duplicate turn ID in ordered pool")
    missing = [turn_id for turn_id in pool if turn_id not in mapping]
    if missing:
        raise RetrievalPolicyContractError("incomplete_session_map", f"missing pool key: {missing[0]}")
    extra = sorted(set(mapping) - pool_set)
    if extra:
        raise RetrievalPolicyContractError("extra_mapping_key", f"mapping key outside pool: {extra[0]}")
    for turn_id in pool:
        if not isinstance(mapping[turn_id], str) or not mapping[turn_id].strip():
            raise RetrievalPolicyContractError("blank_session_id", f"blank session for turn: {turn_id}")


_SESSION_EXPANSION_SQL = {
    # Window turns → their source session and turn index.
    "window": """
        SELECT id, source_session_id, turn_index
          FROM episode_turns
         WHERE id = ANY($1::text[])
    """,
    # Sibling turns of the matched sessions, project-scoped.
    "session_project": """
        SELECT t.*
          FROM episode_turns t
          JOIN episodes e ON t.episode_id = e.id
         WHERE e.project_id = $1
           AND t.source_session_id = ANY($2::text[])
         ORDER BY t.source_session_id, t.turn_index, t.id
    """,
    # Sibling turns of the matched sessions, keyed on source_session_id only
    # (used when the caller did not scope the recall to a project).
    "session_global": """
        SELECT *
          FROM episode_turns
         WHERE source_session_id = ANY($1::text[])
         ORDER BY source_session_id, turn_index, id
    """,
}

_EXPANSION_MAX_SESSIONS = 3


def _select_session_siblings(
    window_ids: list[str],
    k: int,
    session_of: dict[str, str | None],
    index_of: dict[str, int],
    session_turns: dict[str, list[tuple[str, int]]],
) -> list[str]:
    """Deterministic additive sibling selection (pure; unit-testable).

    Matched sessions = up to ``_EXPANSION_MAX_SESSIONS`` sessions ranked by
    the best window position of their member turns. Sibling candidates are
    the matched sessions' turns not already in the window, ordered by
    (session priority, |turn_index − hit|, turn_index, id).
    """
    priority: dict[str, int] = {}
    hit_index: dict[str, int] = {}
    for pos, tid in enumerate(window_ids):
        sid = session_of.get(tid)
        if sid is None:
            continue
        if sid not in priority:
            priority[sid] = pos
            hit_index[sid] = index_of.get(tid, 0)
    matched = sorted(priority, key=lambda s: (priority[s], s))[:_EXPANSION_MAX_SESSIONS]
    window_set = set(window_ids)
    candidates = []
    for prio, sid in enumerate(matched):
        hit = hit_index.get(sid, 0)
        for tid, tidx in session_turns.get(sid, []):
            if tid in window_set:
                continue
            candidates.append((prio, abs(tidx - hit), tidx, tid))
    candidates.sort()
    return [c[3] for c in candidates[:k]]


async def _append_session_siblings(
    db,
    window: list,
    k: int,
    project_id: str | None,
) -> list:
    """Append up to ``k`` session-sibling turns after ``window`` (additive).

    The window order is untouched — siblings are appended after it, so the
    first ``len(window)`` entries are bit-identical to the caller's window.
    """
    if k <= 0 or not window:
        return list(window)
    ids = [t.id for t in window]
    wrows = await db.fetch(_SESSION_EXPANSION_SQL["window"], ids)
    session_of: dict[str, str | None] = {}
    index_of: dict[str, int] = {}
    for r in wrows:
        session_of[str(r["id"])] = (
            str(r["source_session_id"]) if r["source_session_id"] else None
        )
        index_of[str(r["id"])] = int(r["turn_index"])
    sessions = sorted({s for s in session_of.values() if s})
    if not sessions:
        return list(window)
    if project_id:
        srows = await db.fetch(
            _SESSION_EXPANSION_SQL["session_project"], project_id, sessions,
        )
    else:
        srows = await db.fetch(_SESSION_EXPANSION_SQL["session_global"], sessions)
    grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
    row_by_id: dict[str, Any] = {}
    for r in srows:
        tid = str(r["id"])
        grouped[str(r["source_session_id"])].append((tid, int(r["turn_index"])))
        row_by_id[tid] = r
    session_turns = {sid: sorted(v) for sid, v in grouped.items()}
    siblings = _select_session_siblings(ids, k, session_of, index_of, session_turns)
    if not siblings:
        return list(window)
    appended = [
        _row_to_turn(row_by_id[tid]) for tid in siblings if tid in row_by_id
    ]
    return list(window) + appended


async def recall_turns(
    pool: asyncpg.Pool,
    query: str,
    *,
    project_id: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    top_k: int = 20,
    embedding: list[float] | None = None,
    vector_weight: float = 0.5,
    keyword_weight: float = 0.5,
    episode_ids: list[str] | None = None,
    executor: asyncpg.Connection | None = None,
    as_of: datetime | None = None,
    diag_callback: "Callable[[list, list], None] | None" = None,
    raw_row_callback: "Callable[[list[dict[str, object]]], None] | None" = None,
    sql_diag_callback: "Callable[[dict[str, object]], None] | None" = None,
    candidate_sql_limit: int | None = None,
    fusion_candidate_limit: int | None = None,
    result_limit: int | None = None,
    use_stored_search_tsv: bool = False,
    retrieval_policy: RetrievalPolicySignal | None = None,
    turn_session_map: Mapping[str, str] | None = None,
    expansion_slots: int = 0,
) -> list[EpisodeTurn]:
    """Hybrid (vector + BM25) recall over episode_turns.

    Filters apply BEFORE scoring: ``project_id`` joins through ``episodes``,
    ``since`` / ``until`` constrain ``occurred_at``, ``episode_ids`` (when
    supplied) restricts the candidate pool to turns whose ``episode_id``
    is in the list — used by the hierarchical-descent path in
    :func:`recall_turns_hierarchical` to fan out from a top-K episode set.
    Vector similarity uses cosine distance against the inline embedding
    column; keyword scoring uses Postgres FTS with the historical inline
    ``to_tsvector('english', t.content)`` expression by default. The
    benchmark-only ``use_stored_search_tsv`` option uses the equivalent
    generated ``search_tsv`` column when the v51 schema/index is available.

    RRF fusion mirrors ``weft.store.search_hybrid`` so callers can reason
    about belief-tier and turn-tier results in the same rank space.

    Args:
        embedding: precomputed query embedding. If None, the caller is
            responsible for skipping vector search (we don't reach into
            the embedding provider from this layer to keep the store
            module dependency-free).
        episode_ids: optional list of episode ids; when non-empty, both
            halves filter ``t.episode_id = ANY($N)``. ``None`` (default)
            preserves the legacy unscoped behavior. An empty list short-
            circuits to ``[]`` since no candidate episode could match.
        executor: optional pre-acquired connection to run both vector and
            keyword halves on the SAME connection. When provided, queries
            execute through it instead of ``get_db(pool)`` (which may
            return a different connection for each ``fetch``). Used by
            the benchmark's diagnostic mode to inspect connection state
            on the 0-return path. When omitted (production callers),
            defaults to ``get_db(pool)`` as today.
        as_of: optional fixed timestamp for deterministic recency
            reranking. When provided, passed as ``now=as_of`` to
            ``rank_turns()``. When omitted (production), wall-clock time
            is used. Used by recall-only A/B runs for reproducibility.
        diag_callback: optional callback invoked with the raw vector and
            keyword candidate rows (each a list of asyncpg.Record in their
            natural SQL ordering) before RRF fusion. Used by the benchmark's
            miss-diagnostic path to log per-half rank of gold turns. Errors
            in the callback are silently swallowed — diagnostics must never
            break recall.
        raw_row_callback: optional benchmark-only callback invoked after fusion
            with a narrow, deterministic payload containing only ``turn_id``,
            the stored ``vector``, and zero-based fused ``rank``. This keeps
            raw vector capture out of ``EpisodeTurn`` and production return
            values. Callback errors are swallowed like diagnostic errors.
        candidate_sql_limit: optional raw SQL candidate width. Defaults to
            ``top_k * 3``. This changes only the vector/keyword LIMITs.
        fusion_candidate_limit: optional absent-half penalty width for RRF.
            Defaults to the SQL width for backward compatibility; benchmark
            experiments pass the baseline width explicitly when widening SQL.
        result_limit: optional number of fused/reranked turns to return.  This
            is a benchmark-only overfetch control: SQL candidate widths and
            RRF semantics are unchanged, while the caller may apply a second
            ranking or diversity policy before restoring its Reader cap.
            Defaults to ``top_k``.
        use_stored_search_tsv: benchmark-only opt-in to use the generated
            ``episode_turns.search_tsv`` column for keyword matching and
            ranking. The default keeps the inline ``to_tsvector`` SQL for
            production compatibility.
        expansion_slots: additive session-expansion slots (default 0 =
            today's behavior exactly). When > 0, the first ``result_limit``
            returns are bit-identical to the non-expanded funnel window and
            up to ``expansion_slots`` sibling turns from the same
            ``source_session_id`` are appended after the protected prefix
            (matched sessions capped at 3 by best window rank; siblings
            ordered by turn_index proximity to the session's best hit,
            then turn_index, then id; unfilled slots are padded with
            next-best query-ranked candidates). Returned length:
            ``result_limit + expansion_slots``.
    """
    validate_retrieval_policy_contract(
        retrieval_policy=retrieval_policy,
        top_k=top_k,
        result_limit=result_limit,
        turn_session_map=turn_session_map,
    )
    if episode_ids is not None and len(episode_ids) == 0:
        # Empty filter would produce ``ANY('{}'::text[])`` which matches
        # nothing — shortcut so callers (the hierarchical path on an
        # empty episode result) don't pay the round-trip.
        return []
    baseline_candidate_limit = top_k * 3
    candidate_limit = (
        baseline_candidate_limit
        if candidate_sql_limit is None
        else max(top_k, int(candidate_sql_limit))
    )
    fusion_limit = (
        candidate_limit
        if fusion_candidate_limit is None
        else max(top_k, int(fusion_candidate_limit))
    )
    sql_filter, params = _build_turn_filters(
        project_id=project_id, since=since, until=until,
        episode_ids=episode_ids,
    )

    # When an explicit executor (connection) is provided, use it directly
    # so both vector and keyword halves run on the SAME connection. This
    # is critical for diagnostics: a 0-return on connection A cannot be
    # diagnosed by a retry on connection B. When omitted, fall back to
    # get_db(pool) which returns the ContextVar connection (inside
    # acquire()) or the raw pool (outside).
    db = executor if executor is not None else get_db(pool)

    def _emit_sql_diag(
        *,
        phase: str,
        sql: str,
        started: float,
        status: str,
        row_count: int | None = None,
        error_type: str | None = None,
    ) -> None:
        if sql_diag_callback is None:
            return
        event: dict[str, object] = {
            "phase": phase,
            "status": status,
            "elapsed_ms": (time.perf_counter() - started) * 1000.0,
            "sql": sql.strip()[:8192],
            "query": query[:512],
            "candidate_limit": candidate_limit,
            "limit_parameter": len(params) + 2,
            "filter_sql": sql_filter.strip()[:4096],
            "filters": {
                "project_scoped": project_id is not None,
                "since_present": since is not None,
                "until_present": until is not None,
                "episode_ids_count": len(episode_ids) if episode_ids is not None else None,
            },
        }
        if row_count is not None:
            event["row_count"] = row_count
        if error_type is not None:
            event["error_type"] = error_type
        try:
            sql_diag_callback(event)
        except Exception:
            logger.warning(
                "turn recall SQL diagnostic callback failed; preserving retrieval result",
                exc_info=True,
            )

    # --- Vector half (skipped if embedding is None) ---
    vector_rows: list[asyncpg.Record] = []
    if embedding is not None:
        vector_sql = f"""
            SELECT candidates.*
              FROM (
                SELECT t.*, t.embedding <=> $1::vector AS _distance
                  FROM episode_turns t
                  {_join_episodes_if_needed(project_id)}
                  WHERE t.embedding IS NOT NULL
                    {sql_filter}
                  ORDER BY t.embedding <=> $1::vector
                  LIMIT ${len(params) + 2}
              ) AS candidates
              ORDER BY candidates._distance, candidates.id
        """
        started = time.perf_counter() if sql_diag_callback is not None else 0.0
        try:
            vector_rows = await db.fetch(vector_sql, embedding, *params, candidate_limit)
        except Exception as exc:
            _emit_sql_diag(
                phase="vector", sql=vector_sql, started=started,
                status="failed", error_type=type(exc).__name__,
            )
            raise TurnRetrievalError("vector", exc) from exc
        _emit_sql_diag(
            phase="vector", sql=vector_sql, started=started,
            status="ok", row_count=len(vector_rows),
        )

    # --- Keyword half ---
    # ``search_tsv`` is a generated column, so the opted-in expression is
    # equivalent to the historical inline form while allowing PostgreSQL to
    # use the benchmark snapshot's GIN index. Keep the default inline SQL for
    # production callers until the gated migration is universally applied.
    from weft.store import build_or_tsquery

    keyword_tsquery = build_or_tsquery(query) or ""
    keyword_vector = "t.search_tsv" if use_stored_search_tsv else "to_tsvector('english', t.content)"
    keyword_sql = f"""
        SELECT t.*
          FROM episode_turns t
          {_join_episodes_if_needed(project_id)}
          WHERE {keyword_vector} @@ to_tsquery('english', $1)
            {sql_filter}
          ORDER BY ts_rank({keyword_vector}, to_tsquery('english', $1)) DESC, t.id
          LIMIT ${len(params) + 2}
    """
    keyword_args = [keyword_tsquery, *params, candidate_limit]
    started = time.perf_counter() if sql_diag_callback is not None else 0.0
    try:
        keyword_rows = (
            await db.fetch(keyword_sql, *keyword_args)
            if keyword_tsquery
            else []
        )
    except Exception as exc:
        _emit_sql_diag(
            phase="keyword", sql=keyword_sql, started=started,
            status="failed", error_type=type(exc).__name__,
        )
        raise TurnRetrievalError("keyword", exc) from exc
    _emit_sql_diag(
        phase="keyword", sql=keyword_sql, started=started,
        status="ok", row_count=len(keyword_rows),
    )

    # Diagnostic callback: exposes the raw per-half candidate lists (with
    # their natural ordering) before RRF fusion. Used by the benchmark's
    # miss-diagnostic path to log where gold turns ranked in each half.
    if diag_callback is not None:
        try:
            diag_callback(vector_rows, keyword_rows)
        except Exception:
            logger.warning(
                "turn recall diagnostic callback failed; preserving retrieval result",
                exc_info=True,
            )

    # --- RRF fuse → rerank by usefulness × recency (P1.A3) ---
    fused = _rrf_fuse_turn_rows(
        vector_rows, keyword_rows,
        candidate_limit=fusion_limit,
        top_k=max(top_k, int(result_limit or top_k)),
        vector_weight=vector_weight,
        keyword_weight=keyword_weight,
    )
    # WEFT_TURN_RERANK_DISABLE=1 short-circuits back to RRF order.
    # Used by the P1.A5 warm-boost harness to A/B rerank-on vs rerank-off
    # on the same warmed dataset without needing a code revert.
    import os as _os
    if _os.environ.get("WEFT_TURN_RERANK_DISABLE") == "1":
        ranked_turns = [t for t, _ in fused]
    else:
        # Late import: relevance imports models, which we already loaded.
        # Done at call time to keep the store layer's import graph minimal.
        from weft.relevance import rank_turns
        ranked_turns = [s.turn for s in rank_turns(fused, now=as_of)]

    if retrieval_policy == "session_diverse":
        from weft.session_selection import select_session_diverse
        pool_ids = [turn.id for turn in ranked_turns[:result_limit]]
        validate_retrieval_policy_contract(
            retrieval_policy=retrieval_policy,
            top_k=top_k,
            result_limit=result_limit,
            ordered_pool=pool_ids,
            turn_session_map=turn_session_map,
        )
        ranked_turns = select_session_diverse(
            ranked_turns[:result_limit], top_k=top_k,
            session_by_id=turn_session_map or {}, id_of=lambda turn: turn.id,
        )

    if raw_row_callback is not None:
        # Capture only the representation probe's narrow contract.  The
        # EpisodeTurn model intentionally does not carry the stored vector,
        # and this callback is never used by ordinary callers.  Preserve the
        # first candidate-row representation for each turn: vector_rows are
        # ordered by vector distance and keyword_rows by FTS rank, while the
        # callback's rank is assigned below from the final fused/reranked order.
        vector_by_turn_id: dict[str, object] = {}
        for row in (*vector_rows, *keyword_rows):
            try:
                turn_id = str(row["id"])
                vector = row["embedding"]
            except (KeyError, IndexError):
                continue
            vector_by_turn_id.setdefault(turn_id, vector)

        raw_rows = [
            {
                "turn_id": turn.id,
                "vector": vector_by_turn_id.get(turn.id),
                "rank": rank,
            }
            for rank, turn in enumerate(ranked_turns)
        ]
        try:
            raw_row_callback(raw_rows)
        except Exception:
            logger.warning(
                "turn recall raw-row callback failed; preserving retrieval result",
                exc_info=True,
            )

    final_limit = int(result_limit or top_k)
    window = ranked_turns[:final_limit]
    if expansion_slots > 0 and window and db is not None:
        # Additive session expansion: the first ``final_limit`` entries are
        # bit-identical to the non-expanded funnel window (the protected
        # prefix pipeline above is untouched). Session siblings are appended
        # after the prefix, then unfilled slots are padded with next-best
        # query-ranked candidates taken from a SEPARATE wider fusion pass —
        # never from the prefix pipeline, whose recency rerank would
        # otherwise promote those candidates INTO the protected prefix.
        # Returned length: final_limit + expansion_slots (or all available
        # turns if the project is smaller).
        window = await _append_session_siblings(
            db, window, expansion_slots, project_id=project_id,
        )
        window_ids = {t.id for t in window}
        wider = _rrf_fuse_turn_rows(
            vector_rows, keyword_rows,
            candidate_limit=fusion_limit,
            top_k=max(top_k, int(result_limit or top_k)) + expansion_slots,
            vector_weight=vector_weight,
            keyword_weight=keyword_weight,
        )
        filler = [
            s.turn for s in rank_turns(wider, now=as_of)
            if s.turn.id not in window_ids
        ][:expansion_slots]
        expanded = window + filler
        expanded_ids = {t.id for t in expanded}
        filler_ids = {f.id for f in filler}
        ranked_turns = expanded + [
            t for t in ranked_turns
            if t.id not in expanded_ids and t.id not in filler_ids
        ]
        return ranked_turns[: final_limit + expansion_slots]
    return ranked_turns[:final_limit]


# --- Hierarchical descent: episodes → turns ---


async def recall_turns_hierarchical(
    pool: asyncpg.Pool,
    query: str,
    *,
    top_k_episodes: int = 10,
    top_k_turns: int = 20,
    embedder: "EmbeddingProvider | None" = None,
    embedding: list[float] | None = None,
    project_id: str | None = None,
    agent_id: str | None = None,
    user_id: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    use_stored_search_tsv: bool = False,
) -> list[EpisodeTurn]:
    """Hierarchical retrieval: rank episodes first, then descend to turns.

    Two-step:

    1. :func:`weft.episodes.recall_episodes` ranks the top-K episodes that
       match the query (cosine + ts_rank + RRF + 30d recency). This is the
       coarse filter — the episode title/summary embedding tends to
       summarize the conversation arc, which gives a lower-noise signal
       than searching every turn flat.
    2. :func:`recall_turns` runs scoped to ``episode_id IN (top_k_ids)``,
       which means the vector + BM25 scoring in step 2 only considers the
       relevant slice. The hybrid score for the surviving turns is what
       the caller sees back; we don't blend the episode-level score in.

    Fallback: when step 1 returns no episodes (empty embedding column,
    too-aggressive temporal filter, etc.), fall through to a flat
    ``recall_turns(query, ...)`` so the caller always gets a populated
    list. This keeps the hierarchical path strictly additive — turning
    the flag on can only ever match or beat the flat baseline on recall,
    not regress it on empty pools.

    Embedder degradation: when no ``embedding`` is provided and no
    ``embedder`` is given, both halves run keyword-only via the
    :func:`recall_episodes` and :func:`recall_turns` keyword fallbacks.

    Scoping (matches the dispatch site convention from the belief tier):

    * ``project_id`` flows into BOTH halves so cross-project context
      cannot bleed in.
    * ``since`` / ``until`` flows into BOTH halves; for episodes it
      filters ``started_at``, for turns it filters ``occurred_at`` —
      both are "when did this happen" axes so the temporal intent is
      preserved through the descent.
    * ``agent_id`` / ``user_id`` flows into the episode half only
      (matching :func:`weft.episodes.recall_episodes`'s scoping shape;
      the turn-tier RLS path uses the session GUC, not a query param).
    """
    # Late imports keep the module's import graph minimal at startup
    # (recall_episodes pulls in weft.relevance and weft.store, which
    # import models and embeddings indirectly).
    from weft.episodes import recall_episodes

    # Resolve query embedding once and share with both halves so we don't
    # pay the embed cost twice. Mirrors recall_both's approach.
    if embedding is None and embedder is not None:
        try:
            embedding = await embedder.embed(query)
        except Exception as exc:
            logger.warning(
                "recall_turns_hierarchical embed failed, "
                "halves will run keyword-only: %s", exc,
            )
            embedding = None

    episodes = await recall_episodes(
        pool, query,
        project_id=project_id,
        agent_id=agent_id,
        user_id=user_id,
        since=since,
        until=until,
        top_k_episodes=top_k_episodes,
        embedding=embedding,
    )

    if not episodes:
        # Fallback path: flat recall_turns so the caller gets something.
        # Only project_id / since / until propagate — agent_id / user_id
        # don't apply at the turn tier (see docstring).
        return await recall_turns(
            pool, query,
            project_id=project_id,
            since=since,
            until=until,
            top_k=top_k_turns,
            embedding=embedding,
            use_stored_search_tsv=use_stored_search_tsv,
        )

    episode_id_set = [e.id for e in episodes]
    return await recall_turns(
        pool, query,
        project_id=project_id,
        since=since,
        until=until,
        top_k=top_k_turns,
        embedding=embedding,
        episode_ids=episode_id_set,
        use_stored_search_tsv=use_stored_search_tsv,
    )


async def list_recent_turns(
    pool: asyncpg.Pool,
    *,
    project_id: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = 20,
    executor: asyncpg.Connection | None = None,
) -> list[EpisodeTurn]:
    """Time-ordered recent turns — used as a fallback when query has no
    keyword/vector signal (e.g., a temporal-anchor probe with anchor
    text that nothing matches semantically)."""
    sql_filter, params = _build_turn_filters(
        project_id=project_id, since=since, until=until,
        leading_args=0,
    )
    db = executor if executor is not None else get_db(pool)
    sql = f"""
        SELECT t.*
          FROM episode_turns t
          {_join_episodes_if_needed(project_id)}
          WHERE 1=1
            {sql_filter}
          ORDER BY t.occurred_at DESC
          LIMIT ${len(params) + 1}
    """
    rows = await db.fetch(sql, *params, limit)
    return [_row_to_turn(r) for r in rows]


# --- Helpers ---


def _join_episodes_if_needed(project_id: str | None) -> str:
    """Episodes JOIN only required for project scoping; cheaper to skip otherwise."""
    return "JOIN episodes e ON t.episode_id = e.id" if project_id is not None else ""


def _build_turn_filters(
    *,
    project_id: str | None,
    since: datetime | None,
    until: datetime | None,
    episode_ids: list[str] | None = None,
    leading_args: int = 1,
) -> tuple[str, list]:
    """Compose AND-joined WHERE fragments with correct parameter offsets.

    ``leading_args`` is the number of positional SQL arguments the caller
    binds before these filter params. Most turn-search callers bind one
    leading argument (embedding or query); time-ordered fallback callers bind
    none and must therefore start filters at ``$1``.
    """
    if leading_args < 0:
        raise ValueError("leading_args must be non-negative")
    fragments: list[str] = []
    params: list = []
    base = leading_args + 1
    if since is not None:
        fragments.append(f"AND t.occurred_at >= ${base + len(params)}")
        params.append(since)
    if until is not None:
        fragments.append(f"AND t.occurred_at <= ${base + len(params)}")
        params.append(until)
    if project_id is not None:
        fragments.append(f"AND e.project_id = ${base + len(params)}")
        params.append(project_id)
    if episode_ids is not None and len(episode_ids) > 0:
        # ANY($N::text[]) matches any element of the list. The cast is
        # explicit so asyncpg picks the right encoder when the list is
        # otherwise unbound (asyncpg has been known to misinfer when the
        # list mixes None / non-strings; episode IDs are always non-null
        # text so the cast is purely defensive).
        fragments.append(f"AND t.episode_id = ANY(${base + len(params)}::text[])")
        params.append(list(episode_ids))
    return (" ".join(fragments), params)


def _rrf_fuse_turn_rows(
    vector_rows: list[asyncpg.Record],
    keyword_rows: list[asyncpg.Record],
    *,
    candidate_limit: int,
    top_k: int,
    vector_weight: float,
    keyword_weight: float,
) -> list[tuple[EpisodeTurn, float]]:
    """Reciprocal Rank Fusion over two sorted candidate lists.

    Mirrors weft.store.search_hybrid's behavior: missing-from-half rows
    get an absent-rank penalty equal to candidate_limit + 1 so a turn that
    appears in only one half can still surface if its rank is high.

    Returns ``(turn, rrf_score)`` pairs in RRF-descending order, capped at
    ``top_k``. Caller may rerank within the returned window using
    :func:`weft.relevance.rank_turns` (which is what ``recall_turns`` does
    today). Returning the score keeps the rerank step honest — without
    it, downstream layers would have to recompute RRF or rerank against
    rank-position, both of which lose information.
    """
    vector_ranks: dict[str, int] = {
        r["id"]: i + 1 for i, r in enumerate(vector_rows)
    }
    keyword_ranks: dict[str, int] = {
        r["id"]: i + 1 for i, r in enumerate(keyword_rows)
    }
    all_rows: dict[str, asyncpg.Record] = {}
    for r in vector_rows:
        all_rows[r["id"]] = r
    for r in keyword_rows:
        all_rows.setdefault(r["id"], r)

    absent = candidate_limit + 1
    scores: dict[str, float] = {}
    for tid in all_rows:
        v = vector_ranks.get(tid, absent)
        k = keyword_ranks.get(tid, absent)
        scores[tid] = (
            vector_weight / (_RRF_K + v) + keyword_weight / (_RRF_K + k)
        )
    sorted_ids = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
    return [(_row_to_turn(all_rows[tid]), scores[tid]) for tid in sorted_ids]


def _short_id() -> str:
    """Generate a collision-resistant suffix for ``et-*`` IDs.

    The function name is retained for compatibility with benchmark ingest
    callers, but the full UUID hex value is used.  The previous 10-character
    truncation made collisions plausible during multi-million-turn benchmark
    materialization and could abort an otherwise healthy run.
    """
    import uuid
    return uuid.uuid4().hex


def _row_to_turn(row: asyncpg.Record) -> EpisodeTurn:
    # Boost-loop columns landed in v46 — read defensively so old fixtures
    # / pre-migration callers don't trip if a row predates the migration.
    def _opt(key: str, default):
        try:
            v = row[key]
        except (KeyError, IndexError):
            return default
        return default if v is None else v

    return EpisodeTurn(
        id=row["id"],
        episode_id=row["episode_id"],
        turn_index=row["turn_index"],
        role=TurnRole(row["role"]),
        content=row["content"],
        occurred_at=row["occurred_at"],
        trace_id=row["trace_id"],
        source_session_id=_opt("source_session_id", None),
        importance_score=row["importance_score"],
        token_count=row["token_count"],
        user_id=row["user_id"],
        created_at=row["created_at"],
        usefulness_score=float(_opt("usefulness_score", 0.7)),
        usefulness_count=int(_opt("usefulness_count", 0)),
        last_boosted_at=_opt("last_boosted_at", None),
    )
