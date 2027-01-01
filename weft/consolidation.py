"""Consolidation pipeline — maintenance for memory quality.

Subsystems:
1. Decay scoring: archive stale, low-value memories
2. Duplicate archival: archive byte-identical pairs surfaced by embedding
   similarity above the threshold (near-duplicates are left active — their
   distinct dates, numbers, or qualifiers are unique facts, not noise)
3. Contradiction detection: flag memories with conflicting content
4. Orchestrator: run all subsystems and produce a ConsolidationReport
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable, TypeVar
from datetime import datetime, timezone

import asyncpg

from weft.auth import current_user_id
from weft.config import RetrievalConfig
from weft.db.connection import _current_conn, _validate_user_id, acquire, get_db
from weft.models import (
    ContradictionWarning,
    Memory,
    MemoryStatus,
    MemoryType,
    RelationType,
)
from weft.revise import revise_memory
from weft.schema import SYSTEM_GLOBAL_USER_ID
from weft.store import (
    _row_to_memory,
    add_relationship,
    get_metadata,
    search_by_vector,
    set_metadata,
    update_memory,
)

logger = logging.getLogger(__name__)

_UNSET = object()  # sentinel: distinguish "not provided" from explicit None


class _ConsolidationIdentityError(RuntimeError):
    """A relationship mutation was refused because the owner identity is unusable."""


async def _require_relationship_identity(
    pool: asyncpg.Pool, operation: str,
) -> None:
    """Fail closed before relationship writes without an effective owner GUC."""
    user_id = await get_db(pool).fetchval(
        "SELECT nullif(current_setting('app.user_id', true), '')"
    )
    if isinstance(user_id, str) and user_id and _validate_user_id(user_id):
        return

    message = (
        f"{operation} relationship write skipped: "
        "app.user_id is missing or invalid"
    )
    logger.warning("consolidation.relationship_write_skipped: %s", message)
    raise _ConsolidationIdentityError(message)

# Types that should never be decayed
IMMORTAL_TYPES = frozenset({MemoryType.preference, MemoryType.user_model, MemoryType.decision})


@dataclass
class DecayConfig:
    """Configuration for the decay scoring system."""

    half_life_days: float = 30.0
    floor_score: float = 0.1
    min_confidence: float = 0.3


@dataclass
class ConsolidationConfig:
    """Configuration for the full consolidation pipeline."""

    decay: DecayConfig = field(default_factory=DecayConfig)
    duplicate_threshold: float = 0.95
    contradiction_similarity_min: float = 0.7
    contradiction_similarity_max: float = 0.99
    max_candidates: int = 100


@dataclass
class ConsolidationReport:
    """Results from a consolidation run."""

    decayed: list[str] = field(default_factory=list)
    duplicates_merged: list[tuple[str, str]] = field(default_factory=list)
    contradictions_flagged: list[tuple[str, str]] = field(default_factory=list)
    access_logs_pruned: int = 0
    # 4th sub-pass: aggregation replay (E2.L8). rows_done counts queued replay
    # rows driven terminal this run; claims_written counts enumeration beliefs
    # the replay detector wrote back.
    replay_rows_done: int = 0
    replay_claims_written: int = 0
    errors: list[str] = field(default_factory=list)
    skipped: bool = False

    @property
    def total_actions(self) -> int:
        return len(self.decayed) + len(self.duplicates_merged) + len(self.contradictions_flagged)

    def to_dict(self) -> dict:
        d = {
            "decayed_count": len(self.decayed),
            "decayed": self.decayed,
            "duplicates_merged_count": len(self.duplicates_merged),
            "duplicates_merged": [
                {"kept": k, "archived": a} for k, a in self.duplicates_merged
            ],
            "contradictions_flagged_count": len(self.contradictions_flagged),
            "contradictions_flagged": [
                {"memory_a": a, "memory_b": b}
                for a, b in self.contradictions_flagged
            ],
            "access_logs_pruned": self.access_logs_pruned,
            "replay_rows_done": self.replay_rows_done,
            "replay_claims_written": self.replay_claims_written,
            "total_actions": self.total_actions,
            "errors": self.errors,
        }
        if self.skipped:
            d["skipped"] = True
        return d


# --- Decay Scoring ---


def compute_decay_score(
    memory: Memory,
    *,
    now: datetime | None = None,
    config: DecayConfig | None = None,
) -> float:
    """Compute a decay score for a memory. Lower = more likely to be archived.

    Score combines: recency, access frequency, and confidence.
    Immortal types (preference, user_model) always return 1.0.
    """
    if memory.type in IMMORTAL_TYPES or memory.pinned:
        return 1.0

    cfg = config or DecayConfig()
    now = now or datetime.now(timezone.utc)

    accessed_at = memory.accessed_at
    if accessed_at.tzinfo is None:
        accessed_at = accessed_at.replace(tzinfo=timezone.utc)

    # Recency factor: exponential decay
    age_days = max(0.0, (now - accessed_at).total_seconds() / 86400)
    if cfg.half_life_days > 0:
        recency = math.pow(0.5, age_days / cfg.half_life_days)
    else:
        recency = 1.0

    # Frequency factor: log-scaled access count
    freq = min(1.0, math.log1p(memory.access_count) / math.log1p(20))

    # Combine: weighted average favoring recency
    score = (0.5 * recency) + (0.2 * freq) + (0.3 * memory.confidence)

    return max(cfg.floor_score, score)


async def run_decay(
    pool: asyncpg.Pool,
    *,
    config: DecayConfig | None = None,
    dry_run: bool = False,
    apply: bool = False,
    now: datetime | None = None,
) -> list[str]:
    """Preview memories whose decay scores reach the configured floor.

    The review sweeps the entire eligible population in one call, walking
    (created_at ASC, id ASC) in page-size chunks of ``_DECAY_SCAN_WINDOW``
    rows so working memory stays bounded. The sweep is bounded by a fixed
    high watermark on ``created_at`` captured at call start: rows written
    while the sweep runs are left to the next call instead of making the
    keyset walk chase its own tail, and because ``created_at`` is immutable,
    concurrent revises or archives — which bump ``updated_at`` — cannot move
    rows across the page frontier mid-sweep. Candidates among the oldest
    rows are reported in the same pass as recent ones instead of being
    permanently shadowed by the newest slice. Decay never loads embeddings
    and persists no scan position, so the sweep costs reads only.

    Automatic decay is review-only: qualifying IDs are reported but status is
    unchanged unless an operator-controlled caller explicitly passes
    ``apply=True``. ``dry_run=True`` always suppresses mutation and cannot be
    combined with ``apply=True``.
    """
    if dry_run and apply:
        raise ValueError("dry_run=True cannot be combined with apply=True")
    cfg = config or DecayConfig()
    now = now or datetime.now(timezone.utc)
    archived: list[str] = []

    sweep_high = datetime.now(timezone.utc)
    cursor: _ScanCursor | None = None
    while True:
        rows = await _fetch_scan_rows(
            pool, cursor=cursor, limit=_DECAY_SCAN_WINDOW,
            high_bound=sweep_high,
        )
        memories, _ = _scan_rows_to_memories(rows)
        for mem in memories:
            if mem.type in IMMORTAL_TYPES or mem.pinned:
                continue
            score = compute_decay_score(mem, now=now, config=cfg)
            if score <= cfg.floor_score and mem.confidence < cfg.min_confidence:
                if apply and not dry_run:
                    await update_memory(pool, mem.id, status=MemoryStatus.decayed)
                    logger.info("Operator-applied decay to memory %s (score=%.3f)", mem.id, score)
                else:
                    logger.debug("Decay review candidate %s (score=%.3f)", mem.id, score)
                archived.append(mem.id)
        if len(rows) < _DECAY_SCAN_WINDOW:
            break
        frontier = rows[-1]
        cursor = _ScanCursor(frontier["created_at"], frontier["id"], sweep_high)

    return archived


# --- Rotating scan windows (MennoAf/weft #10) ---

# Decay sweeps the whole eligible population in one call (review-only
# reads, no embeddings); ``_DECAY_SCAN_WINDOW`` is its page size, bounding
# working memory per chunk. The pair scans keep bounded per-call anchor
# windows that rotate via a persisted keyset cursor: each call's working
# set (rows in memory, embeddings fetched, anchor vector searches) stays
# exactly as bounded as the old fixed slices, successive calls cover
# successive aging slices so every eligible row eventually takes its turn
# as a scan anchor, and each anchor's similarity search evaluates its
# nearest neighbors across the whole active corpus (no Python all-pairs).
#
# Cursor discipline shared by both pair scans:
# * The keyset is (created_at ASC, id ASC). ``created_at`` is immutable, so
#   concurrent revises and archives — which bump ``updated_at`` — cannot
#   move rows across the frontier and skip or repeat them mid-sweep.
# * Every sweep carries a fixed ``sweep_high`` watermark on ``created_at``,
#   captured when the sweep opens. Steady new writes land above the
#   watermark and wait for the next sweep, so each sweep is stable and
#   finite.
# * The cursor is advanced only after a non-dry-run pass completes
#   successfully. ``dry_run=True`` previews the next live window — the very
#   window a non-dry-run pass would process next — and persists nothing, so
#   repeated reviews neither write progress nor disturb apply's position.
# * Scheduled runs without an owner identity never write: the window
#   completes read-only, the refusal is reported, and only the scan position
#   advances so the sweep does not stall before its later pages.
# * Cursor keys are namespaced by the effective owner identity. The
#   ``weft_metadata`` table is service-visible by policy (migration 23),
#   so per-owner sweep positions are isolated by the key name, not by RLS.
_DECAY_SCAN_WINDOW = 1000
_DEDUP_SCAN_WINDOW = 1000
_CONTRADICTION_SCAN_WINDOW = 500

# One metadata key per pass per owner so concurrent passes never
# read-modify-write the same JSON document.
_SCAN_CURSOR_PREFIX = "consolidation_scan_cursor"

# Cursor namespace for passes with no authenticated owner (scheduled
# background runs). Safe for a metadata key per _validate_user_id.
_SCAN_SCOPE_UNSPECIFIED = "__scheduled__"

# Columns needed to rebuild Memory objects via store._row_to_memory. The
# embedding column is appended only for the pair scans, so decay never
# loads vectors into working memory.
_MEMORY_SCAN_COLUMNS = (
    "id, type, topic, content, source, confidence, token_count,"
    " created_at, updated_at, accessed_at, access_count, project_id,"
    " agent_id, workspace_id, status, pinned, usefulness_score,"
    " usefulness_count, last_boosted_at, review_after, write_provenance,"
    " review_status, project_facets, preference_metadata"
)


@dataclass(frozen=True)
class _ScanCursor:
    """Keyset position of one consolidation scan sweep.

    The sweep has already examined every eligible row with
    ``created_at <= sweep_high`` that sorts at or before
    ``(after_created_at, after_id)`` in (created_at ASC, id ASC) order.
    ``sweep_high`` is the watermark the sweep was opened with; rows created
    after it belong to a later sweep, which keeps each sweep finite even
    under steady new writes.
    """

    after_created_at: datetime
    after_id: str
    sweep_high: datetime

    def to_metadata(self) -> dict:
        return {
            "after_created_at": self.after_created_at.isoformat(),
            "after_id": self.after_id,
            "sweep_high": self.sweep_high.isoformat(),
        }

    @classmethod
    def from_metadata(cls, meta: dict) -> _ScanCursor | None:
        try:
            after = datetime.fromisoformat(meta["after_created_at"])
            after_id = str(meta["after_id"])
            sweep_high = datetime.fromisoformat(meta["sweep_high"])
        except (KeyError, TypeError, ValueError):
            return None
        if after.tzinfo is None:
            after = after.replace(tzinfo=timezone.utc)
        if sweep_high.tzinfo is None:
            sweep_high = sweep_high.replace(tzinfo=timezone.utc)
        if after > sweep_high:
            return None  # position outside its own sweep: restart
        return cls(
            after_created_at=after, after_id=after_id, sweep_high=sweep_high,
        )


async def _load_scan_cursor(
    pool: asyncpg.Pool, cursor_key: str,
) -> _ScanCursor | None:
    """Read a pass's scan cursor; None means open a fresh sweep."""
    meta = await get_metadata(pool, cursor_key)
    if not meta:
        return None
    return _ScanCursor.from_metadata(meta)


async def _save_scan_cursor(
    pool: asyncpg.Pool, cursor_key: str, cursor: _ScanCursor | None,
) -> None:
    """Persist a pass's sweep position (best-effort).

    Called only after a non-dry-run pass has completed successfully: preview
    runs and failed passes never advance, so a crash leaves the previous
    position intact and the window is simply re-examined. Re-examining is
    safe — archived rows drop out of the scan and the contradiction
    relationship write is ON CONFLICT DO NOTHING.

    The write runs on the pass's own identity-bound connection
    (``find_duplicates``/``find_contradictions`` wrap the pass in
    ``acquire()``) and commits independently of the pass's per-merge
    transactions. A failed write must not fail an otherwise successful pass —
    the next run re-examines the same window.
    """
    try:
        await set_metadata(
            pool,
            cursor_key,
            cursor.to_metadata() if cursor is not None else {},
        )
    except Exception as exc:
        logger.warning(
            "Consolidation scan cursor write failed (%s): %s", cursor_key, exc,
        )


async def _fetch_scan_rows(
    pool: asyncpg.Pool,
    *,
    cursor: _ScanCursor | None,
    limit: int,
    high_bound: datetime,
    user_id: str | None = None,
    with_embeddings: bool = False,
) -> list[asyncpg.Record]:
    """Fetch one keyset page of scan-eligible rows.

    Rows are active, non-quarantined, created at or before ``high_bound``
    (the sweep's fixed watermark), ordered (created_at ASC, id ASC), and —
    when ``cursor`` is set — strictly after that keyset position. Scope
    mirrors ``store.list_memories`` defaults: when ``user_id`` is set,
    owner-scoped rows plus system-global rows plus rows in the caller's
    workspaces.
    """
    conditions = ["status = $1", "review_status = 'active'"]
    params: list = [MemoryStatus.active.value]
    idx = 2
    conditions.append(f"created_at <= ${idx}")
    params.append(high_bound)
    idx += 1
    if cursor is not None:
        conditions.append(f"(created_at, id) > (${idx}, ${idx + 1})")
        params.extend([cursor.after_created_at, cursor.after_id])
        idx += 2
    if user_id is not None:
        conditions.append(
            f"(user_id = ${idx} OR user_id = ${idx + 1} OR ("
            "workspace_id IS NOT NULL AND EXISTS ("
            "SELECT 1 FROM workspace_members wm "
            "WHERE wm.workspace_id = memories.workspace_id "
            f"AND wm.member_identity->>'user_id' = ${idx})))"
        )
        params.extend([user_id, SYSTEM_GLOBAL_USER_ID])
        idx += 2
    columns = _MEMORY_SCAN_COLUMNS
    if with_embeddings:
        columns += ", embedding"
    query = (
        f"SELECT {columns} FROM memories"
        f" WHERE {' AND '.join(conditions)}"
        " ORDER BY created_at ASC, id ASC"
        f" LIMIT ${idx}"
    )
    params.append(limit)
    return await get_db(pool).fetch(query, *params)


def _scan_rows_to_memories(
    rows: list[asyncpg.Record], with_embeddings: bool = False,
) -> tuple[list[Memory], dict[str, list[float]]]:
    """Convert a scan page to (memories newest-first, id->embedding map)."""
    memories = [_row_to_memory(row) for row in rows]
    memories.reverse()  # newest-first within the window (previous behavior)
    embeddings: dict[str, list[float]] = {}
    if with_embeddings:
        embeddings = {
            row["id"]: row["embedding"]
            for row in rows
            if row["embedding"] is not None
        }
    return memories, embeddings


def _scan_scope_id(user_id: str | None) -> str:
    """Resolve the cursor-key namespace for a pass's effective owner."""
    return user_id if user_id else _SCAN_SCOPE_UNSPECIFIED


def _scan_cursor_key(pass_name: str, scope_id: str) -> str:
    """Owner-namespaced metadata key for one pass's scan cursor.

    ``weft_metadata`` is service-visible (migration 23 gives it a permissive
    policy), so per-owner sweep positions are isolated by embedding the
    owner identity in the key rather than by row-level security: two owners'
    sweeps never share — or overwrite — each other's position.
    """
    return f"{_SCAN_CURSOR_PREFIX}.{pass_name}.{scope_id}"


async def _peek_scan_page(
    pool: asyncpg.Pool,
    *,
    pass_name: str,
    window: int,
    user_id: str | None = None,
    with_embeddings: bool = False,
) -> tuple[list[Memory], dict[str, list[float]], _ScanCursor | None, str]:
    """Preview the next live scan window for one consolidation pass.

    Pure read: nothing is persisted and no sweep position moves, so a
    dry-run review sees exactly the window a non-dry-run pass would process
    next and can be repeated freely.

    The window walks up to ``window`` eligible rows via keyset pagination
    over (created_at ASC, id ASC), continuing from the pass's persisted
    owner-scoped cursor and staying inside that sweep's fixed ``created_at``
    watermark — new writes during a sweep stay above the watermark and wait
    for the next sweep. When the preview exhausts a sweep (short page, or an
    empty page past the stored position), the next live window is the first
    window of a fresh sweep: the returned cursor describes that state — a
    full page yields the new sweep's frontier position, a short page yields
    ``None`` (the fresh sweep is already complete).

    Rows are returned newest-first within the window, preserving the
    processing order of the previous fixed slices.

    Returns ``(memories, embeddings, next_cursor, cursor_key)``. After a
    non-dry-run pass completes successfully, persist ``next_cursor`` under
    ``cursor_key`` via :func:`_advance_scan_cursor`.

    Pair coverage does not depend on window placement: the pair scans feed
    each anchor into ``search_by_vector``, which evaluates that anchor's
    nearest neighbors across the whole active corpus, so a pair is checked
    whenever either member anchors and the other falls inside that anchor's
    nearest-neighbor results.
    """
    scope_id = _scan_scope_id(user_id)
    cursor_key = _scan_cursor_key(pass_name, scope_id)
    cursor = await _load_scan_cursor(pool, cursor_key)
    sweep_high = (
        cursor.sweep_high if cursor is not None else datetime.now(timezone.utc)
    )
    rows = await _fetch_scan_rows(
        pool, cursor=cursor, limit=window, high_bound=sweep_high,
        user_id=user_id, with_embeddings=with_embeddings,
    )
    if cursor is not None and not rows:
        # The stored position is past this sweep's watermark: the sweep is
        # complete and the next live window opens a fresh sweep.
        sweep_high = datetime.now(timezone.utc)
        rows = await _fetch_scan_rows(
            pool, cursor=None, limit=window, high_bound=sweep_high,
            user_id=user_id, with_embeddings=with_embeddings,
        )

    if len(rows) == window:
        frontier = rows[-1]
        next_cursor = _ScanCursor(
            after_created_at=frontier["created_at"],
            after_id=frontier["id"],
            sweep_high=sweep_high,
        )
    else:
        # Short page: this window consumed the sweep's remaining rows.
        next_cursor = None

    memories, embeddings = _scan_rows_to_memories(
        rows, with_embeddings=with_embeddings,
    )
    return memories, embeddings, next_cursor, cursor_key


async def _advance_scan_cursor(
    pool: asyncpg.Pool, cursor_key: str, next_cursor: _ScanCursor | None,
) -> None:
    """Record a completed pass's sweep position (reset when the sweep ended)."""
    await _save_scan_cursor(pool, cursor_key, next_cursor)


def _duplicate_scope_compatible(a: Memory, b: Memory) -> bool:
    """True when a duplicate pair shares the same project/agent/workspace scope.

    Archiving one member hands active recall of the fact entirely to the
    surviving member, so any scope difference would silently narrow or shift
    who can still see it — even when the caller happens to see both rows.
    Exact equality per axis is deliberately stricter than caller visibility.
    Owner equality is enforced separately (the owner-filtered scan and
    similarity search, plus the write-time recheck, because Memory carries
    no user_id).
    """
    return (
        a.project_id == b.project_id
        and a.agent_id == b.agent_id
        and a.workspace_id == b.workspace_id
    )


async def _recheck_duplicate_pair(
    conn: asyncpg.Connection, *, first_id: str, second_id: str,
) -> tuple[str | None, dict[str, asyncpg.Record]]:
    """Re-verify a decided duplicate pair under row locks, just before writing.

    The pairing decision came from a scan snapshot; a concurrent revise,
    archive, or delete may have changed either row since. Both rows are
    locked (id order, so concurrent passes cannot deadlock) and re-read:
    the merge may proceed only while both rows are still active,
    byte-identical in content, and equally visible. Returns
    ``(None, rows)`` to proceed — ``rows`` maps id to the locked row — or
    ``(reason, {})`` when the merge must abort.
    """
    rows = await conn.fetch(
        "SELECT id, content, status, pinned, confidence, updated_at, user_id,"
        " project_id, agent_id, workspace_id FROM memories"
        " WHERE id = ANY($1::text[]) ORDER BY id FOR UPDATE",
        [first_id, second_id],
    )
    if len(rows) != 2:
        return "a pair member vanished", {}
    by_id = {row["id"]: row for row in rows}
    active = MemoryStatus.active.value
    if (
        by_id[first_id]["status"] != active
        or by_id[second_id]["status"] != active
    ):
        return "a pair member is no longer active", {}
    if by_id[first_id]["content"] != by_id[second_id]["content"]:
        return "contents no longer identical (concurrent edit)", {}
    for axis in ("user_id", "project_id", "agent_id", "workspace_id"):
        if by_id[first_id][axis] != by_id[second_id][axis]:
            return f"visibility differs on {axis}", {}
    return None, by_id


def _duplicate_direction(
    first: asyncpg.Record, second: asyncpg.Record,
) -> tuple[str, str] | None:
    """Pick (keep_id, archive_id) from two locked duplicate rows.

    Mirrors the decision-time rule — pinned wins, then higher confidence,
    then more recently updated — but from the fresh locked state, so a
    concurrent pin or confidence edit re-targets the survivor instead of
    trusting the scan snapshot. Two pinned duplicates are not merged:
    returns None.
    """
    if first["pinned"] and second["pinned"]:
        return None
    if first["pinned"] != second["pinned"]:
        keep_row, archive_row = (
            (first, second) if first["pinned"] else (second, first)
        )
    elif first["confidence"] > second["confidence"] or (
        first["confidence"] == second["confidence"]
        and first["updated_at"] >= second["updated_at"]
    ):
        keep_row, archive_row = first, second
    else:
        keep_row, archive_row = second, first
    return keep_row["id"], archive_row["id"]


async def _has_navigation_links(conn, memory_id: str) -> bool:
    # Entity and episode context only show active memories. Keep these rows
    # active rather than moving their links to a different historical record.
    return await conn.fetchval(
        """
        SELECT EXISTS (SELECT 1 FROM entity_mentions WHERE memory_id = $1)
            OR EXISTS (SELECT 1 FROM episode_memories WHERE memory_id = $1)
        """,
        memory_id,
    )


async def _commit_duplicate_merge(
    conn: asyncpg.Connection,
    *,
    first_id: str,
    second_id: str,
    uid: str | None,
) -> tuple[str, str] | None:
    """Archive one re-verified duplicate and record the supersedes relationship.

    One transaction: the write-time recheck, the survivor re-derivation, the
    archive UPDATE, and the relationship INSERT commit or roll back together.
    Archiving — never deleting — keeps the archived row itself intact so the
    supersedes relationship preserves discoverability of what was merged.
    Returns the committed (keep_id, archive_id), or None and writes nothing
    when the recheck aborts the merge, the survivor cannot be determined
    (both rows pinned), or the archive UPDATE's owner guard matches no row.
    """
    async with conn.transaction():
        reason, rows = await _recheck_duplicate_pair(
            conn, first_id=first_id, second_id=second_id,
        )
        if reason is not None:
            logger.info(
                "Duplicate merge aborted at write (%s / %s): %s",
                first_id, second_id, reason,
            )
            return None
        direction = _duplicate_direction(rows[first_id], rows[second_id])
        if direction is None:
            logger.info(
                "Duplicate merge aborted at write (%s / %s):"
                " both rows are pinned",
                first_id, second_id,
            )
            return None
        keep_id, archive_id = direction
        if await _has_navigation_links(conn, archive_id):
            return None
        if uid is not None:
            archived = await conn.fetchval(
                "UPDATE memories SET status = $1, updated_at = now()"
                " WHERE id = $2 AND (user_id = $3 OR user_id = $4)"
                " RETURNING id",
                MemoryStatus.archived.value,
                archive_id,
                uid,
                SYSTEM_GLOBAL_USER_ID,
            )
        else:
            archived = await conn.fetchval(
                "UPDATE memories SET status = $1, updated_at = now()"
                " WHERE id = $2 RETURNING id",
                MemoryStatus.archived.value,
                archive_id,
            )
        if archived is None:
            # The owner guard matched no row: nothing was archived, so no
            # relationship either.
            return None
        await conn.execute(
            """
            INSERT INTO memory_relationships
                (source_id, target_id, relation, created_at, user_id)
            VALUES ($1, $2, $3, now(), nullif(current_setting('app.user_id', true), ''))
            ON CONFLICT (source_id, target_id, relation) DO NOTHING
            """,
            keep_id,
            archive_id,
            RelationType.supersedes.value,
        )
        return keep_id, archive_id


# --- Duplicate Archival (conservative: exact content + same scope only) ---


async def _find_duplicates(
    pool: asyncpg.Pool,
    *,
    threshold: float = 0.95,
    dry_run: bool = False,
) -> list[tuple[str, str]]:
    """Find and archive exact-duplicate memories conservatively.

    Embedding similarity is only a candidate filter: a pair above
    ``threshold`` is merged only when both rows carry byte-identical
    content — no normalization, so near-duplicates with distinct dates,
    numbers, or qualifiers are left active with every unique fact intact —
    and match on every visibility axis. The project, agent, and workspace
    axes must be exactly equal on the pair; the owner axis is enforced by
    the owner-filtered scan and similarity search plus a write-time
    equality recheck.

    For a qualifying pair the higher-confidence row is kept (on a
    confidence tie, the more recent; pinned always wins), the other is
    archived — never deleted — and a supersedes relationship keeps the
    archived row discoverable. Just before the write, both rows are
    re-read under row locks: a concurrent revise, pin, archive, or delete
    between the scan snapshot and the write aborts that pair's merge or
    re-targets the survivor from the fresh locked state, instead of
    archiving a unique fact away.

    Anchors come from a rotating window of up to ``_DEDUP_SCAN_WINDOW`` rows
    per call (owner-scoped keyset cursor persisted in weft_metadata), so
    duplicate pairs among older rows surface as successive non-dry-run calls
    rotate the window. Each anchor's similarity search then evaluates its
    nearest neighbors (top-10) across the whole active corpus: a pair is
    checked whenever either member anchors and the other falls inside that
    anchor's nearest-neighbor results at or above the threshold. Anchor
    coverage is whole-corpus across successive calls, but pair recall is
    bounded by the nearest-neighbor limit — the scan does not guarantee
    that every qualifying pair is found.

    ``dry_run=True`` previews the next live window and persists no sweep
    progress; a non-dry-run pass advances the window cursor only after it
    completes successfully. Without an effective owner GUC (scheduled runs
    on a raw pool), every merge is refused: the bounded window still
    completes read-only, the refusal is reported
    (:class:`_ConsolidationIdentityError`), and only the scheduled scope's
    scan position advances so the sweep reaches its later pages instead of
    stalling on a window it cannot write.

    A would-be loser linked from an entity or episode stays active so it
    remains visible in that context. Returns (final_keeper_id, archived_id)
    tuples for this pass; stored supersedes edges retain the actual merge order.
    """
    keeper_by_archived: dict[str, str] = {}
    # Set when a write is refused for missing identity: the rest of the
    # bounded window completes read-only instead of failing the pass here.
    identity_refusal: str | None = None
    uid = current_user_id.get(None)
    scope = {"user_id": uid} if uid is not None else {}

    memories, embedding_map, next_cursor, cursor_key = await _peek_scan_page(
        pool, pass_name="duplicates", window=_DEDUP_SCAN_WINDOW,
        user_id=uid, with_embeddings=True,
    )

    for mem in memories:
        if mem.id in keeper_by_archived:
            continue

        embedding = embedding_map.get(mem.id)
        if not embedding:
            continue

        # Search for similar memories

        similar = await search_by_vector(
            pool, embedding, limit=10, threshold=threshold,
            status=MemoryStatus.active, **scope,
        )

        for result in similar:
            other = result.memory
            if other.id == mem.id or other.id in keeper_by_archived:
                continue
            if result.similarity >= threshold:
                # Pinned memories are always kept
                if mem.pinned and not other.pinned:
                    keep, archive = mem, other
                elif other.pinned and not mem.pinned:
                    keep, archive = other, mem
                elif mem.pinned and other.pinned:
                    continue  # don't merge two pinned memories
                elif mem.confidence > other.confidence or (
                    mem.confidence == other.confidence
                    and mem.updated_at >= other.updated_at
                ):
                    keep, archive = mem, other
                else:
                    keep, archive = other, mem

                # Conservative duplicate policy: a similarity hit is only a
                # candidate. Archiving is destructive, and pairs above the
                # threshold routinely carry unique facts — distinct dates,
                # numbers, qualifiers. Only byte-identical content in the
                # same project/agent/workspace scope qualifies as a true
                # duplicate; everything else stays active for review.
                if mem.content != other.content:
                    logger.debug(
                        "Skipped near-duplicate pair %s/%s: contents differ"
                        " (sim=%.3f)", mem.id, other.id, result.similarity,
                    )
                    continue
                if not _duplicate_scope_compatible(mem, other):
                    logger.debug(
                        "Skipped duplicate pair %s/%s: visibility scopes differ",
                        mem.id, other.id,
                    )
                    continue

                # Snapshot direction: advisory only in dry-run; the committed
                # merge re-derives the survivor from the locked rows.
                keep_id, archive_id = keep.id, archive.id
                if dry_run and await _has_navigation_links(get_db(pool), archive_id):
                    continue
                if not dry_run and identity_refusal is None:
                    try:
                        await _require_relationship_identity(pool, "duplicate")
                    except _ConsolidationIdentityError as exc:
                        # Scheduled/unauthenticated context: relationship and
                        # archive writes are refused (logged here). The rest
                        # of this bounded window still completes read-only
                        # instead of failing the pass and stalling the sweep
                        # before its later pages.
                        identity_refusal = str(exc)
                if not dry_run and identity_refusal is None:
                    uid = current_user_id.get(None)
                    async with acquire(pool) as conn:
                        committed = await _commit_duplicate_merge(
                            conn, first_id=keep.id, second_id=archive.id, uid=uid,
                        )
                    if committed is None:
                        continue
                    # The committed direction is re-derived from the locked
                    # rows, so a concurrent pin or confidence edit that
                    # re-targeted the survivor is what gets reported.
                    keep_id, archive_id = committed

                keeper_by_archived[archive_id] = keep_id
                logger.debug(
                    "Merged duplicate: kept %s, archived %s (sim=%.3f)",
                    keep_id, archive_id, result.similarity,
                )
                if archive_id == mem.id:
                    break  # Preview must stop using the archived anchor too.

    if not dry_run:
        if identity_refusal is not None:
            # The bounded window completed read-only after the refused
            # write. Reporting is preserved — the warning was logged at the
            # first refused write and the refusal below keeps consolidate()'s
            # "skipped" report — and only this scope's scan position
            # advances, so the scheduled sweep still reaches its later
            # pages. No writes, no authority change.
            await _advance_scan_cursor(pool, cursor_key, next_cursor)
            raise _ConsolidationIdentityError(identity_refusal)
        # The pass completed successfully: record its sweep position. The
        # advance commits independently of the pass's per-merge transactions;
        # a failed advance leaves the previous position, and the next run
        # re-examines the same window.
        await _advance_scan_cursor(pool, cursor_key, next_cursor)

    # A keeper can itself be archived later in this pass. Report the final
    # survivor without rewriting the stored supersedes history. Resolve newer
    # entries first, since neither endpoint of a merge was previously archived.
    final_keepers: dict[str, str] = {}
    for archive_id in reversed(keeper_by_archived):
        keep_id = keeper_by_archived[archive_id]
        final_keepers[archive_id] = final_keepers.get(keep_id, keep_id)
    return [(final_keepers[archive_id], archive_id) for archive_id in keeper_by_archived]


async def find_duplicates(
    pool: asyncpg.Pool,
    *,
    threshold: float = 0.95,
    dry_run: bool = False,
) -> list[tuple[str, str]]:
    """Archive exact-duplicate memories in the caller's identity scope.

    Conservative policy: only byte-identical pairs in the same visibility
    scope are merged; near-duplicates above the threshold stay active.
    """
    async with acquire(pool):
        return await _find_duplicates(pool, threshold=threshold, dry_run=dry_run)


# --- Contradiction Detection ---


async def _find_contradictions(
    pool: asyncpg.Pool,
    *,
    sim_min: float = 0.7,
    sim_max: float = 0.99,
    dry_run: bool = False,
) -> list[tuple[str, str]]:
    """Find memories that may contradict each other.

    Looks for memory pairs with moderate-to-high similarity (likely same topic)
    but potentially conflicting content (detected via heuristics).

    Anchors come from a rotating window of up to
    ``_CONTRADICTION_SCAN_WINDOW`` rows per call (owner-scoped keyset cursor
    persisted in weft_metadata), so contradicting pairs among older rows
    surface as successive non-dry-run calls rotate the window. Each anchor's
    similarity search then evaluates its nearest neighbors (top-20) across
    the whole active corpus: a pair is checked whenever either member anchors
    and the other falls inside that anchor's nearest-neighbor results at or
    above ``sim_min``. Anchor coverage is whole-corpus across successive
    calls, but pair recall is bounded by the nearest-neighbor limit — the
    scan does not guarantee that every contradicting pair is found.

    ``dry_run=True`` previews the next live window without writing
    relationships or sweep progress; a non-dry-run pass advances the window
    cursor only after it completes successfully. Without an effective owner
    GUC (scheduled runs on a raw pool), every relationship write is refused:
    the bounded window still completes read-only, the refusal is reported
    (:class:`_ConsolidationIdentityError`), and only the scheduled scope's
    scan position advances so the sweep reaches its later pages instead of
    stalling on a window it cannot write.

    Returns list of (memory_a_id, memory_b_id) tuples.
    """
    flagged: list[tuple[str, str]] = []
    checked_pairs: set[tuple[str, str]] = set()
    # Set when a write is refused for missing identity: the rest of the
    # bounded window completes read-only instead of failing the pass here.
    identity_refusal: str | None = None
    uid = current_user_id.get(None)
    scope = {"user_id": uid} if uid is not None else {}

    memories, embedding_map, next_cursor, cursor_key = await _peek_scan_page(
        pool, pass_name="contradictions", window=_CONTRADICTION_SCAN_WINDOW,
        user_id=uid, with_embeddings=True,
    )

    for mem in memories:
        embedding = embedding_map.get(mem.id)
        if not embedding:
            continue

        similar = await search_by_vector(
            pool, embedding, limit=20, threshold=sim_min,
            status=MemoryStatus.active, **scope,
        )

        for result in similar:
            other = result.memory
            if other.id == mem.id:
                continue

            # Normalize pair ordering to avoid checking both directions
            pair = tuple(sorted([mem.id, other.id]))
            if pair in checked_pairs:
                continue
            checked_pairs.add(pair)

            # Only check moderate similarity (not near-duplicates)
            if result.similarity > sim_max:
                continue

            if _content_conflicts(mem.content, other.content):
                if not dry_run and identity_refusal is None:
                    try:
                        await _require_relationship_identity(
                            pool, "contradiction",
                        )
                    except _ConsolidationIdentityError as exc:
                        # Scheduled/unauthenticated context: relationship
                        # writes are refused (logged here). The rest of this
                        # bounded window still completes read-only instead of
                        # failing the pass and stalling the sweep before its
                        # later pages.
                        identity_refusal = str(exc)
                if not dry_run and identity_refusal is None:
                    await add_relationship(
                        pool, mem.id, other.id, RelationType.contradicts,
                    )
                flagged.append((mem.id, other.id))
                logger.debug(
                    "Contradiction flagged: %s vs %s (sim=%.3f)",
                    mem.id, other.id, result.similarity,
                )

    if not dry_run:
        if identity_refusal is not None:
            # The bounded window completed read-only after the refused
            # write. Reporting is preserved (warning logged at the first
            # refused write; the refusal below keeps consolidate()'s
            # "skipped" report) and only this scope's scan position
            # advances, so the scheduled sweep still reaches its later
            # pages. No writes, no authority change.
            await _advance_scan_cursor(pool, cursor_key, next_cursor)
            raise _ConsolidationIdentityError(identity_refusal)
        # The pass completed successfully: record its sweep position. Under
        # an authenticated caller this joins the pass's own transaction, so
        # position and relationship writes commit (or roll back) together.
        await _advance_scan_cursor(pool, cursor_key, next_cursor)

    return flagged


async def find_contradictions(
    pool: asyncpg.Pool,
    *,
    sim_min: float = 0.7,
    sim_max: float = 0.99,
    dry_run: bool = False,
) -> list[tuple[str, str]]:
    """Find contradictions in the caller's identity scope."""
    async with acquire(pool):
        return await _find_contradictions(
            pool, sim_min=sim_min, sim_max=sim_max, dry_run=dry_run,
        )


_STOP_WORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "must", "can", "could",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "into", "through", "during", "before", "after", "above", "below",
    "and", "but", "or", "if", "then", "else", "when", "while",
    "that", "this", "these", "those", "it", "its",
    "i", "we", "you", "he", "she", "they", "me", "us",
})

_NEGATION_WORDS = frozenset({
    "not", "never", "no", "don't", "doesn't", "shouldn't",
    "cannot", "can't", "without", "won't", "isn't", "aren't",
})


def _content_words(text: str, exclude: frozenset[str] = frozenset()) -> set[str]:
    """Extract significant content words, excluding stop words and extras."""
    return set(text.lower().split()) - _STOP_WORDS - exclude


def _subject_overlap_ratio(content_a: str, content_b: str, exclude: frozenset[str] = frozenset()) -> float:
    """Ratio of shared content words to the smaller set's size.

    High ratio (>= 0.5) means both texts discuss the same specific subject.
    Low ratio means they cover different aspects of a broader topic.
    """
    a = _content_words(content_a, exclude)
    b = _content_words(content_b, exclude)
    smaller = min(len(a), len(b))
    if smaller == 0:
        return 0.0
    return len(a & b) / smaller


def _negated_phrases(text: str, window: int = 3) -> list[str]:
    """Extract phrases that follow negation words (the negated subject).

    Returns a list of lowercase phrases like "support hnsw indexing".
    """
    import re
    words = re.findall(r'[a-z0-9]+(?:\.[a-z0-9]+)*', text.lower())
    phrases: list[str] = []
    for i, w in enumerate(words):
        if w in _NEGATION_WORDS:
            phrase_words = words[i + 1: i + 1 + window]
            # Filter out stop words from the phrase to get the semantic core
            core = [pw for pw in phrase_words if pw not in _STOP_WORDS]
            if core:
                phrases.append(" ".join(core))
    return phrases


def _overlap_threshold(content_a: str, content_b: str) -> float:
    """Length-aware overlap threshold.

    Short memories (< 30 words) that overlap at 50% are likely about the
    same specific claim. Long memories about the same system will
    incidentally share many words without contradicting each other.
    """
    shorter = min(len(content_a.split()), len(content_b.split()))
    if shorter < 30:
        return 0.5
    if shorter < 60:
        return 0.65
    return 0.8


def _number_context(text: str, window: int = 2) -> dict[str, str]:
    """Map each number in text to its surrounding context words.

    Returns {"0.8.1": "pgvector version", "30": "half life days", ...}.
    """
    import re
    words = text.lower().split()
    contexts: dict[str, str] = {}
    for i, w in enumerate(words):
        nums = re.findall(r'\d+\.?\d*', w)
        for n in nums:
            ctx_words = []
            for j in range(max(0, i - window), i):
                if words[j] not in _STOP_WORDS:
                    ctx_words.append(words[j])
            contexts[n] = " ".join(ctx_words)
    return contexts


def _content_conflicts(content_a: str, content_b: str) -> bool:
    """Heuristic check for conflicting content.

    Two checks:
    1. Negation: one memory negates a phrase that the other asserts.
       We extract the *negated subject* and check if it appears in the
       other memory, not just whether negation words exist.
    2. Numbers: different numbers in similar surrounding context
       (e.g., "version 0.7" vs "version 0.8"), not just any number diff.

    Both checks require sufficient subject overlap, with the threshold
    scaling by content length to avoid false positives on long memories.
    """
    a_lower = content_a.lower()
    b_lower = content_b.lower()

    threshold = _overlap_threshold(a_lower, b_lower)

    # --- Negation check ---
    # Extract what each memory negates, then check if the negated
    # subject appears in the other memory's content.
    a_neg_phrases = _negated_phrases(a_lower)
    b_neg_phrases = _negated_phrases(b_lower)

    # Only flag if exactly one side uses negation (asymmetric)
    a_has_neg = len(a_neg_phrases) > 0
    b_has_neg = len(b_neg_phrases) > 0

    if a_has_neg != b_has_neg:
        # Check if the negated subject appears in the non-negated memory
        neg_phrases = a_neg_phrases if a_has_neg else b_neg_phrases
        other_text = b_lower if a_has_neg else a_lower

        for phrase in neg_phrases:
            phrase_words = set(phrase.split())
            other_words = _content_words(other_text)
            # The negated subject must overlap with the other memory's content.
            # Use prefix matching to handle conjugation (support/supports, use/uses).
            matched = sum(
                1 for pw in phrase_words
                if any(ow.startswith(pw) or pw.startswith(ow) for ow in other_words)
            )
            if phrase_words and matched >= len(phrase_words) * 0.6:
                if _subject_overlap_ratio(a_lower, b_lower, _NEGATION_WORDS) >= threshold:
                    return True

    # --- Version/number check ---
    # Only flag when numbers appear in similar surrounding context
    # (e.g., both say "version X" but with different X).

    a_num_ctx = _number_context(a_lower)
    b_num_ctx = _number_context(b_lower)

    if a_num_ctx and b_num_ctx:
        # Find numbers that differ but share context
        a_nums = set(a_num_ctx.keys())
        b_nums = set(b_num_ctx.keys())
        if a_nums != b_nums:
            # Check if any differing numbers share the same context
            for a_num, a_ctx in a_num_ctx.items():
                if a_num in b_nums or not a_ctx:
                    continue
                a_ctx_words = set(a_ctx.split())
                for b_num, b_ctx in b_num_ctx.items():
                    if b_num in a_nums or not b_ctx:
                        continue
                    b_ctx_words = set(b_ctx.split())
                    # Context words must overlap (same metric, different value)
                    if a_ctx_words and a_ctx_words & b_ctx_words:
                        exclude = frozenset(a_nums | b_nums)
                        if _subject_overlap_ratio(a_lower, b_lower, exclude) >= threshold:
                            return True

    return False


# --- Orchestrator ---

# Advisory lock ID for serializing consolidation runs across processes
_CONSOLIDATION_LOCK_ID = 839272  # distinct from migration lock (839271)


_T = TypeVar("_T")


@asynccontextmanager
async def _fresh_identity_scope(pool: asyncpg.Pool) -> AsyncIterator[asyncpg.Connection]:
    """Run one consolidation pass on a fresh owner-bound connection.

    Consolidation can be scheduled from an MCP handler that already has a
    connection bound in ``_current_conn``.  Clear only that inherited binding
    so acquire() opens a fresh identity-bound connection for this independent
    pass; the ambient current_user_id is intentionally preserved.
    """
    token = _current_conn.set(None)
    try:
        async with acquire(pool) as conn:
            yield conn
    finally:
        _current_conn.reset(token)


async def _run_identity_pass(
    pool: asyncpg.Pool,
    operation: Callable[[], Awaitable[_T]],
) -> _T:
    """Execute one owner-aware subsystem in its own transaction."""
    async with _fresh_identity_scope(pool):
        return await operation()


async def _run_replay_fresh(pool: asyncpg.Pool, replay_runner: Callable) -> _T:
    """Run replay without inheriting the caller's owner-bound connection."""
    token = _current_conn.set(None)
    try:
        return await replay_runner(pool)
    finally:
        _current_conn.reset(token)


async def consolidate(
    pool: asyncpg.Pool,
    *,
    config: ConsolidationConfig | None = None,
    dry_run: bool = False,
    include_global_maintenance: bool = True,
) -> ConsolidationReport:
    """Run the full consolidation pipeline.

    Order: decay → dedup → contradiction detection.
    Decay sweeps all eligible rows in one pass (page-bounded reads,
    review-only). Dedup and contradiction detection scan rotating aging
    windows (1000 and 500 anchors per run) instead of a fixed newest-first
    slice, so older memories are covered across successive non-dry-run
    runs. ``dry_run=True`` previews the next live windows and writes no
    sweep progress. Uses a Postgres advisory lock to prevent concurrent
    runs. ``include_global_maintenance=False`` skips the two deployment-global
    sub-passes (aggregation replay, access-log pruning) — used by the
    auto-scheduler, which gates them on their own global schedule instead of
    re-running them on every owner's pass. Returns a ConsolidationReport
    summarizing all actions taken.
    """
    cfg = config or ConsolidationConfig()
    report = ConsolidationReport()

    # The advisory lock must live on its own raw session.  It is deliberately
    # not an identity-scoped acquire() connection: this session performs only
    # pg_advisory_lock/unlock and must remain usable after any pass rollback.
    async with pool.acquire() as lock_conn:
        locked = await lock_conn.fetchval(
            "SELECT pg_try_advisory_lock($1)", _CONSOLIDATION_LOCK_ID,
        )
        if not locked:
            logger.info("Consolidation already running, skipping")
            report.skipped = True
            return report

        try:
            try:
                # Each pass owns a short transaction. Review-only lifecycle
                # policy remains unchanged: automatic decay reports candidates.
                report.decayed = await _run_identity_pass(
                    pool,
                    lambda: run_decay(
                        pool, config=cfg.decay, dry_run=dry_run, apply=False,
                    ),
                )
            except Exception as e:
                report.errors.append(f"Decay failed: {e}")
                logger.exception("Decay subsystem failed")

            try:
                report.duplicates_merged = await _run_identity_pass(
                    pool,
                    lambda: find_duplicates(
                        pool, threshold=cfg.duplicate_threshold, dry_run=dry_run,
                    ),
                )
            except _ConsolidationIdentityError as e:
                report.errors.append(f"Duplicate detection skipped: {e}")
                logger.warning("Duplicate detection skipped: %s", e)
            except Exception as e:
                report.errors.append(f"Duplicate detection failed: {e}")
                logger.exception("Duplicate detection subsystem failed")

            try:
                report.contradictions_flagged = await _run_identity_pass(
                    pool,
                    lambda: find_contradictions(
                        pool,
                        sim_min=cfg.contradiction_similarity_min,
                        sim_max=cfg.contradiction_similarity_max,
                        dry_run=dry_run,
                    ),
                )
            except _ConsolidationIdentityError as e:
                report.errors.append(f"Contradiction detection skipped: {e}")
                logger.warning("Contradiction detection skipped: %s", e)
            except Exception as e:
                report.errors.append(f"Contradiction detection failed: {e}")
                logger.exception("Contradiction detection subsystem failed")

            # Aggregation replay may hold a network wait for minutes. Never hold
            # an owner-bound _current_conn across it; replay's own sentinel
            # acquire() must get a fresh connection for its system reads.
            # Replay is deployment-global (system sentinel reads, per-row user
            # writes) — the scheduler gates it on the global-maintenance
            # schedule, not on each owner's pass.
            if not dry_run and include_global_maintenance:
                try:
                    from weft.replay_executor import run_replay_executor_batch

                    replay = await _run_replay_fresh(pool, run_replay_executor_batch)
                    report.replay_rows_done = replay.rows_done
                    report.replay_claims_written = replay.claims_written
                except Exception as e:
                    report.errors.append(f"Aggregation replay failed: {e}")
                    logger.exception("Aggregation replay subsystem failed")
        finally:
            await lock_conn.execute(
                "SELECT pg_advisory_unlock($1)", _CONSOLIDATION_LOCK_ID,
            )

    # Pruning runs outside the advisory lock — it's independent of
    # decay/dedup/contradiction and is idempotent if two runs race.
    # Like replay, it is deployment-global (raw pool connection, no identity
    # GUC) and follows the same global-maintenance gate.
    if include_global_maintenance:
        try:
            from weft.session_tracking import prune_old_access_logs

            if not dry_run:
                report.access_logs_pruned = await prune_old_access_logs(pool)
        except Exception as e:
            report.errors.append(f"Access log pruning failed: {e}")
            logger.warning("Access log pruning failed: %s", e)

    logger.info(
        "Consolidation complete: %d decayed, %d merged, %d contradictions, "
        "%d replay rows (%d claims)",
        len(report.decayed),
        len(report.duplicates_merged),
        len(report.contradictions_flagged),
        report.replay_rows_done,
        report.replay_claims_written,
    )

    return report


# --- Proactive check for weft_remember ---


_MIN_CONTENT_LENGTH_FOR_CONTRADICTION = 50

_DEFAULT_DEDUP_THRESHOLD = 0.92

# Cross-project two-tier thresholds — mirror ingest_pipeline.resolve_entities.
# Docstring there: "cosine ≥0.85: auto-merge/link, 0.6 ≤ cosine <0.85: candidate".
# Do NOT change these independently; they share semantics with entity resolution.
# Sourced from RetrievalConfig (single source of truth); the literal defaults
# live there. See weft/config RetrievalConfig.facet_{auto_merge,candidate}_threshold.
_FACET_AUTO_MERGE_THRESHOLD = RetrievalConfig().facet_auto_merge_threshold  # cross-project auto-merge: append facet
_FACET_CANDIDATE_THRESHOLD = RetrievalConfig().facet_candidate_threshold    # cross-project mid-tier: record for review


def _is_cross_project(
    existing_project_id: str | None,
    current_project: str | None,
) -> bool:
    """Return True only when both sides have an explicit project and they differ.

    Both-global (None/None), same-project, and mixed-global cases are treated as
    same-scope so the existing revise/deduplicate behavior is preserved.
    """
    if existing_project_id is None or current_project is None:
        return False
    return existing_project_id != current_project


@dataclass
class DedupResult:
    """Result of pre-insert duplicate check."""

    is_duplicate: bool
    existing_memory: Memory | None = None
    similarity: float = 0.0
    action: str = "stored"  # "stored" | "revised" | "deduplicated" | "facet_appended" | "merge_candidate" | "pending_review" | "conflict"

    def to_dict(self) -> dict:
        d: dict = {"action": self.action, "is_duplicate": self.is_duplicate}
        if self.existing_memory:
            d["existing_memory_id"] = self.existing_memory.id
            d["similarity"] = round(self.similarity, 4)
        return d


async def check_dedup_on_store(
    pool: asyncpg.Pool,
    content: str,
    embedding: list[float],
    new_confidence: float,
    *,
    memory_type: MemoryType | None = None,
    project_id: str | object = _UNSET,
    threshold: float = _DEFAULT_DEDUP_THRESHOLD,
    topic: list[str] | None = None,
) -> DedupResult:
    """Check for near-duplicate active memories before storing.

    L2 cross-project two-tier logic (loom-a7664166):
    Searches GLOBALLY (no project_id scope) so cross-project duplicates are found.

    For cross-project matches (existing.project_id != current project, both non-None):
      * sim >= _FACET_AUTO_MERGE_THRESHOLD (0.85) AND not pinned AND not contradictory:
        → append current project to existing belief's project_facets (idempotent),
          strengthen confidence; NO new row.  Action: "facet_appended"
      * _FACET_CANDIDATE_THRESHOLD (0.6) <= sim < 0.85:
        → signal to caller to store as pending_review merge candidate.
          Action: "merge_candidate"

    For same-scope matches (same project, both global, or either side is None):
      → backward-compatible revise / deduplicate logic at `threshold`.

    Contradiction gate (check_contradictions_on_store) still applies — a contradictory
    value for the same subject blocks auto-merge and falls through to new-row insert.

    All memory types reaching this function via weft_remember are "associative types"
    (belief/preference/fact-style); the ingest pipeline writes via store_memory directly
    and never calls this function.

    The same-scope "revise" action goes through the versioned supersede flow
    (:func:`weft.revise.revise_memory`), never an in-place overwrite: the
    predecessor is archived with its original wording, provenance and review
    status; the successor is stamped with the writing caller's provenance, the
    Layer-3 instruction-shape quarantine, the current embed composition
    version, and ``topic`` (pass the same list the ``embedding`` was computed
    from so ``embed_text_for_memory(content, topic)`` matches the stored
    vector; None inherits the predecessor's topics). A quarantined successor
    does not displace the active predecessor — it awaits supervisor review.

    Race and quarantine reporting: if the predecessor is superseded, archived,
    or deleted between the vector search and the revise, the result carries
    ``action="conflict"`` (``is_duplicate=True``) — a retriable conflict the
    caller must surface instead of storing a fresh unrelated row. A
    quarantined successor is reported with ``action="pending_review"`` and
    the pending row itself (its ID and ``review_status``), not the
    predecessor.

    Pinned memories are never revised or auto-merged — new content stores separately.
    Returns DedupResult with is_duplicate=False if no match found.
    """
    if len(content) < _MIN_CONTENT_LENGTH_FOR_CONTRADICTION:
        return DedupResult(is_duplicate=False)

    # Effective current project (for cross-project comparison)
    current_project: str | None = None if project_id is _UNSET else project_id  # type: ignore[assignment]

    # Search GLOBALLY — project_id intentionally excluded — so cross-project
    # near-duplicates are visible.  Use the lowest tier as the search floor.
    search_kwargs: dict = {}
    if memory_type is not None:
        search_kwargs["memory_type"] = memory_type

    similar = await search_by_vector(
        pool, embedding, limit=5, threshold=_FACET_CANDIDATE_THRESHOLD,
        status=MemoryStatus.active, **search_kwargs,
    )

    if not similar:
        return DedupResult(is_duplicate=False)

    best = similar[0]
    existing = best.memory
    sim = best.similarity

    if _is_cross_project(existing.project_id, current_project):
        # ── Cross-project two-tier resolution ─────────────────────────────────
        if sim >= _FACET_AUTO_MERGE_THRESHOLD:
            # Safety gate: never auto-merge into a pinned memory
            if existing.pinned:
                return DedupResult(is_duplicate=False)

            # Contradiction gate: conflicting values for the same subject must NOT merge
            if _content_conflicts(content, existing.content):
                logger.info(
                    "check_dedup: cross-project contradiction gate blocked auto-merge "
                    "of %s (sim=%.3f)", existing.id, sim,
                )
                return DedupResult(is_duplicate=False)

            # Auto-merge: append current project facet + strengthen confidence
            if current_project is not None:
                db = get_db(pool)
                _facet = current_project.lower()
                update_status = await db.execute(
                    """
                    UPDATE memories
                    SET project_facets = CASE
                            WHEN NOT ($1 = ANY(project_facets))
                                THEN array_append(project_facets, $1)
                            ELSE project_facets
                        END,
                        confidence = GREATEST(confidence, $2),
                        updated_at = now()
                    WHERE id = $3
                      AND (user_id IS NULL OR user_id = current_setting('app.user_id', true))
                    """,
                    _facet,
                    new_confidence,
                    existing.id,
                )
                # asyncpg returns 'UPDATE N' — if 0 rows matched, row belongs to
                # another user; fall back so the new memory stores normally.
                updated_count = int(update_status.split()[-1]) if update_status else 0
                if updated_count == 0:
                    logger.info(
                        "check_dedup: cross-project facet-append skipped for %s "
                        "(0 rows matched — possible user_id mismatch)",
                        existing.id,
                    )
                    return DedupResult(is_duplicate=False)
            logger.info(
                "check_dedup: cross-project facet-appended %s (project=%s, sim=%.3f)",
                existing.id, current_project, sim,
            )
            return DedupResult(
                is_duplicate=True,
                existing_memory=existing,
                similarity=sim,
                action="facet_appended",
            )

        # Mid-tier: signal caller to store the new memory with pending_review
        logger.info(
            "check_dedup: cross-project merge candidate %s (sim=%.3f)",
            existing.id, sim,
        )
        return DedupResult(
            is_duplicate=False,
            existing_memory=existing,
            similarity=sim,
            action="merge_candidate",
        )

    # ── Same-scope: backward-compatible revise / deduplicate ──────────────────
    if sim < threshold:
        return DedupResult(is_duplicate=False)

    # Never revise pinned memories — let the new one store separately
    if existing.pinned:
        return DedupResult(is_duplicate=False)

    # Decide: revise vs deduplicate
    new_is_substantive = (
        len(content) > len(existing.content) * 1.2
        or new_confidence > existing.confidence + 0.01
    )

    if new_is_substantive:
        # Revise via the versioned supersede flow: archive the predecessor
        # with its original wording and provenance, insert the successor with
        # the writing caller's provenance/quarantine stamp and the caller's
        # topic list (so the stored vector matches embed_text_for_memory).
        merged_confidence = max(existing.confidence, new_confidence)
        try:
            revised, _predecessor = await revise_memory(
                pool,
                existing.id,
                content,
                embedding=embedding,
                new_confidence=merged_confidence,
                new_topic=topic,
            )
        except ValueError as exc:
            # The row was superseded, archived, or deleted between the vector
            # search and the revise (race with a concurrent revision or
            # consolidation decay). Do NOT fall through to a fresh insert —
            # that would store an unrelated duplicate of content that belongs
            # on the current active version. Report a retriable conflict;
            # is_duplicate=True also keeps any caller from storing a new row.
            logger.info(
                "Pre-insert dedup: revise of %s lost a concurrent-writer race "
                "(%s); returning retriable conflict",
                existing.id, exc,
            )
            return DedupResult(
                is_duplicate=True,
                existing_memory=existing,
                similarity=sim,
                action="conflict",
            )
        if revised.review_status == "pending_review":
            # Quarantined successor: the content was written, but as a
            # pending row — the active predecessor was NOT displaced and
            # remains the retrievable memory until supervisor approval.
            # Report the pending row truthfully: its own ID and status,
            # not a "revised" action pointing at the predecessor.
            logger.info(
                "Pre-insert dedup: revision of %s quarantined as %s (sim=%.3f)",
                existing.id, revised.id, sim,
            )
            return DedupResult(
                is_duplicate=True,
                existing_memory=revised,
                similarity=sim,
                action="pending_review",
            )
        logger.info(
            "Pre-insert dedup: revised %s -> %s (sim=%.3f, new content %d chars)",
            existing.id, revised.id, sim, len(content),
        )
        return DedupResult(
            is_duplicate=True,
            existing_memory=revised,
            similarity=sim,
            action="revised",
        )
    else:
        # Effectively identical — return existing without insert
        logger.info(
            "Pre-insert dedup: deduplicated against %s (sim=%.3f)",
            existing.id, sim,
        )
        return DedupResult(
            is_duplicate=True,
            existing_memory=existing,
            similarity=sim,
            action="deduplicated",
        )


async def init_project_facets(
    pool: asyncpg.Pool,
    memory_id: str,
    project_id: str,
) -> None:
    """Initialize project_facets for a newly stored memory.

    Sets project_facets = ARRAY[project_id] when the column is still empty
    (its DB default is '{}').  Idempotent — no-op if already populated.

    Called from weft_remember after store_memory() for every project-scoped write
    so that L2 cross-project dedup can later find and facet-merge the belief.
    """
    db = get_db(pool)
    await db.execute(
        """
        UPDATE memories
        SET project_facets = ARRAY[$1::text]
        WHERE id = $2 AND project_facets = '{}'::text[]
        """,
        project_id.lower(),
        memory_id,
    )


async def check_contradictions_on_store(
    pool: asyncpg.Pool,
    memory_id: str,
    embedding: list[float],
    *,
    memory_type: MemoryType | None = None,
    project_id: str | object = _UNSET,
    sim_min: float = 0.8,
    sim_max: float = 0.99,
) -> list[dict]:
    """Check if a newly stored memory contradicts existing ones.

    Called from weft_remember when check_contradictions=True.
    Scoped by memory_type and project_id when provided.
    Returns list of contradiction warnings (dicts with ContradictionWarning fields).

    Short content (< 50 chars) is skipped to avoid false positives on noisy
    cosine similarity with short texts.
    """
    warnings: list[dict] = []

    # Get the new memory's content
    uid = current_user_id.get(None)
    db = get_db(pool)
    if uid is not None:
        new_row = await db.fetchrow(
            "SELECT content FROM memories WHERE id = $1 AND (user_id = $2 OR user_id = $3)",
            memory_id,
            uid,
            SYSTEM_GLOBAL_USER_ID,
        )
    else:
        new_row = await db.fetchrow("SELECT content FROM memories WHERE id = $1", memory_id)
    if not new_row:
        return warnings
    new_content = new_row["content"]

    # Short content guard — cosine similarity on short texts is noisy
    if len(new_content) < _MIN_CONTENT_LENGTH_FOR_CONTRADICTION:
        return warnings

    # Build search kwargs for type/project scoping
    search_kwargs: dict = {}
    if memory_type is not None:
        search_kwargs["memory_type"] = memory_type
    if project_id is not _UNSET:
        search_kwargs["project_id"] = project_id

    similar = await search_by_vector(
        pool, embedding, limit=10, threshold=sim_min, status=MemoryStatus.active,
        **search_kwargs,
    )

    for result in similar:
        other = result.memory
        if other.id == memory_id:
            continue
        if result.similarity > sim_max:
            continue

        if _content_conflicts(new_content, other.content):
            await add_relationship(pool, memory_id, other.id, RelationType.contradicts)
            preview = other.content[:100] + ("…" if len(other.content) > 100 else "")
            warning = ContradictionWarning(
                memory_id=other.id,
                content_preview=preview,
                similarity=round(result.similarity, 4),
            )
            warnings.append(warning.to_dict())

    return warnings


# --- Auto-consolidation scheduling ---

# Per-owner schedule gate. ``weft_metadata`` is service-visible (migration 23
# gives it a permissive policy), so each owner's schedule is isolated by
# embedding the owner identity in the key — the same convention as
# _scan_cursor_key. The pre-2026-12 global ``last_consolidation_run`` key is
# no longer read or written; the first post-upgrade trigger simply runs once
# (due by default), which is harmless.
#
# Claim protocol (atomic due-check + claim): the gate decision and the
# run-start marker are written inside ONE short transaction that takes the
# metadata row lock (SELECT ... FOR UPDATE, guarded by a placeholder INSERT
# so first-ever claims serialize too). A second concurrent claimer blocks on
# the row lock, then re-checks due-ness against the committed state — the
# recheck — and is refused with "another consolidation is running". Exactly
# one claim wins a due window, so the racing-skip path can never write at
# all, and a successful owner's cooldown cannot be overwritten by a skip.
# Transactions are 2-3 statements on a dedicated raw pool connection
# (deliberately NOT the identity-bound acquire() session) and are released
# before the pass itself runs, so no connection is held across consolidation
# work and the pool cannot starve.
#
# Terminal ownership: each claim stamps an attempt_id into the running
# marker; the attempt's outcome is recorded with a conditional UPDATE that
# matches that attempt_id, so only the owning attempt can terminalize the
# slot — a foreign or overwritten marker is left untouched and self-heals
# via stale-takeover.
#
# Global maintenance separation: of the four sub-passes, decay / duplicate
# detection / contradiction detection run through acquire() under the
# ambient owner identity (RLS-scoped — owner work), while aggregation
# replay (reads under the SYSTEM_GLOBAL_USER_ID sentinel, writes under each
# replay row's own user) and access-log pruning (raw pool connection, no
# identity GUC) are deployment-global. Global maintenance therefore has its
# own single schedule gate and rides along with an owner's pass only when
# that gate is due — it is not re-run on every owner's pass.
_SCHEDULE_KEY_PREFIX = "consolidation_schedule"
_DEFAULT_INTERVAL_HOURS = 24

# Single deployment-wide gate for the actually-global sub-passes (replay +
# pruning). Deliberately outside the ``consolidation_schedule.`` prefix so
# owner-schedule scans never pick it up.
_GLOBAL_MAINTENANCE_KEY = "consolidation_global_maintenance"

# Error prefixes consolidate() appends for the two global subsystems; the
# scheduler uses them to attribute global outcomes without re-running.
_GLOBAL_ERROR_PREFIXES = (
    "Aggregation replay failed:",
    "Access log pruning failed:",
)

# Schedule gate statuses. A completed run suppresses the next attempt for
# the full interval. Every other terminal outcome only defers the next
# attempt by the retry backoff, so a crashed, partial, or lock-contended
# pass retries soon without spinning on every trigger.
RUN_STATUS_RUNNING = "running"
RUN_STATUS_COMPLETED = "completed"
RUN_STATUS_FAILED = "failed"
RUN_STATUS_PARTIAL = "partial"
RUN_STATUS_LOCK_SKIPPED = "lock_skipped"
_RETRY_BACKOFF_STATUSES = frozenset({
    RUN_STATUS_FAILED,
    RUN_STATUS_PARTIAL,
    RUN_STATUS_LOCK_SKIPPED,
})
_RETRY_BACKOFF_MINUTES = 60

# A run-start marker older than this belongs to a process that died mid-run:
# the next attempt takes over instead of waiting on a run that never
# finishes.
_RUN_START_STALE_MINUTES = 30


def consolidation_schedule_key(user_id: str) -> str:
    """Owner-namespaced metadata key for one identity's schedule gate."""
    return f"{_SCHEDULE_KEY_PREFIX}.{user_id}"


def _resolve_schedule_owner(user_id: str | None) -> str:
    """Resolve the schedule owner: explicit id, else the effective caller."""
    if user_id:
        return user_id
    from weft.auth import resolve_caller_user_id

    return resolve_caller_user_id()


def _parse_ts(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


async def latest_consolidation_finished_at(pool: asyncpg.Pool) -> datetime | None:
    """Most recent SUCCESSFUL consolidation completion across all owners.

    Health and hygiene surfaces report one deployment-wide consolidation
    state. Schedules are per-owner and every attempt record carries
    ``last_success_at`` (stamped on completion, carried forward through
    later attempts), so the freshest such timestamp is when consolidation
    last succeeded for the deployment. Failed, partial, and lock-skipped
    attempts cannot refresh the metric; records without any success stamp
    (e.g. legacy shapes) count only when they are themselves ``completed``.
    """
    from weft.store import get_db

    rows = await get_db(pool).fetch(
        "SELECT value FROM weft_metadata WHERE key LIKE $1",
        f"{_SCHEDULE_KEY_PREFIX}.%",
    )
    latest: datetime | None = None
    for row in rows:
        value = _decode_metadata_value(row["value"])
        if value is None:
            continue
        success = _parse_ts(value.get("last_success_at"))
        if success is None and value.get("status") == RUN_STATUS_COMPLETED:
            success = _parse_ts(value.get("finished_at")) or _parse_ts(value.get("ran_at"))
        if success is not None and (latest is None or success > latest):
            latest = success
    return latest


def _schedule_decision(
    meta: dict | None,
    *,
    interval_hours: int,
    now: datetime,
) -> tuple[bool, str]:
    """Decide due/not-due from one owner's schedule record. Pure function.

    Fail-open: any record shape without a usable timestamp for its status is
    treated as due, so malformed or legacy markers can never wedge the gate.
    """
    if meta is None:
        return True, ""

    status = meta.get("status")
    if status == RUN_STATUS_RUNNING:
        started = _parse_ts(meta.get("started_at"))
        if started is None or (now - started).total_seconds() >= _RUN_START_STALE_MINUTES * 60:
            return True, ""
        return False, "another consolidation is running"

    if status in _RETRY_BACKOFF_STATUSES:
        finished = _parse_ts(meta.get("finished_at")) or _parse_ts(meta.get("ran_at"))
        if finished is None:
            return True, ""
        if (now - finished).total_seconds() < _RETRY_BACKOFF_MINUTES * 60:
            return False, f"consolidation attempt {status}; retrying after backoff"
        return True, ""

    # Completed — including legacy records that carry ran_at without an
    # explicit status.
    if status in (RUN_STATUS_COMPLETED, None):
        finished = _parse_ts(meta.get("finished_at")) or _parse_ts(meta.get("ran_at"))
        if finished is None:
            return True, ""
        if (now - finished).total_seconds() / 3600 < interval_hours:
            return False, "consolidation ran recently"
        return True, ""

    return True, ""


async def should_consolidate(
    pool: asyncpg.Pool,
    *,
    interval_hours: int = _DEFAULT_INTERVAL_HOURS,
    user_id: str | None = None,
) -> bool:
    """Check if consolidation is due for one owner's schedule."""
    from weft.store import get_metadata

    owner = _resolve_schedule_owner(user_id)
    meta = await get_metadata(pool, consolidation_schedule_key(owner))
    due, _ = _schedule_decision(
        meta, interval_hours=interval_hours, now=datetime.now(timezone.utc),
    )
    return due


async def record_consolidation_run(
    pool: asyncpg.Pool,
    *,
    memories_processed: int = 0,
    status: str = RUN_STATUS_COMPLETED,
    user_id: str | None = None,
) -> None:
    """Record one owner's consolidation attempt (manual/force paths).

    ``running`` writes a run-start marker so concurrent triggers skip and a
    crashed attempt is taken over once stale. Any terminal status records
    when the attempt finished, which is what the gate measures — a failed or
    partial attempt therefore never suppresses retries for the full interval.
    ``last_success_at`` is preserved across non-completed attempts so health
    surfaces keep reporting the last successful completion.

    The auto-scheduler does NOT use this helper: its claims and outcomes go
    through _claim_schedule_slot / _record_attempt_outcome, which are atomic
    and ownership-protected. This plain upsert stays for manual paths that
    bypass the gate by design (e.g. ``auto-consolidate --force``).
    """
    from weft.store import get_metadata, set_metadata

    owner = _resolve_schedule_owner(user_id)
    key = consolidation_schedule_key(owner)
    now_iso = datetime.now(timezone.utc).isoformat()
    prev = await get_metadata(pool, key)
    carried = (prev or {}).get("last_success_at")
    record = {
        "status": status,
        "started_at": now_iso,
        "memories_processed": memories_processed,
    }
    if status != RUN_STATUS_RUNNING:
        record["finished_at"] = now_iso
        record["ran_at"] = now_iso
    success_at = now_iso if status == RUN_STATUS_COMPLETED else carried
    if success_at:
        record["last_success_at"] = success_at
    await set_metadata(pool, key, record)


def _decode_metadata_value(value: object) -> dict | None:
    """Decode a raw weft_metadata JSONB cell (asyncpg may return str or dict)."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


async def _claim_gate_slot(
    pool: asyncpg.Pool,
    *,
    key: str,
    interval_hours: int,
) -> tuple[bool, str, str | None]:
    """Atomically check due-ness and claim a schedule slot for one gate key.

    Runs inside a short transaction on a dedicated raw pool connection:
    a placeholder INSERT serializes first-ever claims, ``SELECT ... FOR
    UPDATE`` takes the metadata row lock, and the due decision is re-checked
    against the committed row under that lock. Returns
    ``(claimed, refusal_reason, attempt_id)``. Used for both the per-owner
    schedule keys and the deployment-wide global-maintenance key — in both
    cases exactly one claim wins a due window, so a second passer can never
    re-read the gate as due and double-execute before the first terminalizes.
    """
    now = datetime.now(timezone.utc)
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                """INSERT INTO weft_metadata (key, value, updated_at)
                   VALUES ($1, '{"status": "__claim__"}'::jsonb, NOW())
                   ON CONFLICT (key) DO NOTHING""",
                key,
            )
            row = await conn.fetchrow(
                "SELECT value FROM weft_metadata WHERE key = $1 FOR UPDATE",
                key,
            )
            meta = _decode_metadata_value(row["value"]) if row is not None else None
            due, reason = _schedule_decision(
                meta, interval_hours=interval_hours, now=now,
            )
            if not due:
                if row is not None and meta is not None and meta.get("status") == "__claim__":
                    # We created the placeholder in this transaction and are
                    # refusing the claim — remove it so no stub record lingers.
                    await conn.execute("DELETE FROM weft_metadata WHERE key = $1", key)
                return False, reason, None
            attempt_id = uuid.uuid4().hex
            record = {
                "status": RUN_STATUS_RUNNING,
                "started_at": now.isoformat(),
                "attempt_id": attempt_id,
            }
            carried = (meta or {}).get("last_success_at")
            if carried:
                # Preserve the last successful completion across the new
                # attempt so health surfaces never lose the prior success.
                record["last_success_at"] = carried
            await conn.execute(
                """UPDATE weft_metadata
                   SET value = $2::jsonb, updated_at = NOW()
                   WHERE key = $1""",
                key,
                json.dumps(record),
            )
            return True, "", attempt_id


async def _claim_schedule_slot(
    pool: asyncpg.Pool,
    *,
    owner: str,
    interval_hours: int,
) -> tuple[bool, str, str | None]:
    """Atomically claim one owner's consolidation run slot."""
    return await _claim_gate_slot(
        pool, key=consolidation_schedule_key(owner), interval_hours=interval_hours,
    )


async def _claim_global_maintenance_slot(
    pool: asyncpg.Pool,
    *,
    interval_hours: int,
) -> tuple[bool, str, str | None]:
    """Atomically claim the deployment-wide global-maintenance slot.

    Same protocol as the per-owner claim: two owners racing past the old
    read-only gate both saw the global slot as due and could each execute
    the global sub-passes before either recorded. Claiming makes the slot
    busy under the row lock, so the second owner's pass runs without the
    global sub-passes instead.
    """
    return await _claim_gate_slot(
        pool, key=_GLOBAL_MAINTENANCE_KEY, interval_hours=interval_hours,
    )


async def _record_gate_outcome(
    pool: asyncpg.Pool,
    *,
    key: str,
    attempt_id: str,
    status: str,
    memories_processed: int = 0,
) -> bool:
    """Terminalize a claimed slot, but only if this attempt still owns it.

    One short transaction: ownership check and row lock in the SELECT, then
    the outcome write. ``completed`` stamps ``last_success_at`` with this
    finish; every other outcome carries the previous success timestamp
    forward, so a failed/partial/skipped attempt never erases the fact that
    consolidation last succeeded.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                """SELECT value FROM weft_metadata
                   WHERE key = $1 AND value->>'attempt_id' = $2
                   FOR UPDATE""",
                key, attempt_id,
            )
            if row is None:
                return False
            carried = (_decode_metadata_value(row["value"]) or {}).get("last_success_at")
            record = {
                "status": status,
                "started_at": now_iso,
                "finished_at": now_iso,
                "ran_at": now_iso,
                "memories_processed": memories_processed,
                "attempt_id": attempt_id,
            }
            success_at = now_iso if status == RUN_STATUS_COMPLETED else carried
            if success_at:
                record["last_success_at"] = success_at
            await conn.execute(
                """UPDATE weft_metadata
                   SET value = $2::jsonb, updated_at = NOW()
                   WHERE key = $1""",
                key,
                json.dumps(record),
            )
            return True


async def _record_attempt_outcome(
    pool: asyncpg.Pool,
    *,
    owner: str,
    attempt_id: str,
    status: str,
    memories_processed: int = 0,
) -> bool:
    """Terminalize one owner's claimed slot with attempt ownership protection."""
    return await _record_gate_outcome(
        pool,
        key=consolidation_schedule_key(owner),
        attempt_id=attempt_id,
        status=status,
        memories_processed=memories_processed,
    )


async def consolidate_if_due(
    pool: asyncpg.Pool,
    *,
    interval_hours: int = _DEFAULT_INTERVAL_HOURS,
    dry_run: bool = False,
    user_id: str | None = None,
) -> dict:
    """Run consolidation if the effective owner's schedule is due.

    The schedule owner is always the executing identity: an explicit
    ``user_id`` binds the whole pass to that owner (claim, sub-passes, and
    outcome), so an override can never schedule one owner while executing
    under another's scope. With no ``user_id``, the owner is the ambient
    identity.

    Returns a summary dict. Safe to call from background tasks —
    all exceptions are caught and logged. A preview (``dry_run=True``)
    neither consumes the schedule nor writes a run-start marker.
    """
    try:
        owner = _resolve_schedule_owner(user_id)
        # Bind the executing identity to the schedule owner. Owner-scoped
        # sub-passes (decay / dedup / contradictions) run through acquire(),
        # which binds the ambient contextvar as app.user_id on the pass's
        # connection — binding here keeps gate
        # and execution scope identical even when the caller passed an
        # explicit user_id or runs without any ambient identity.
        identity_token = None
        if current_user_id.get() != owner:
            identity_token = current_user_id.set(owner)
        try:
            return await _consolidate_if_due_bound(
                pool, owner=owner, interval_hours=interval_hours, dry_run=dry_run,
            )
        finally:
            if identity_token is not None:
                current_user_id.reset(identity_token)
    except Exception as e:
        logger.warning("Auto-consolidation failed: %s", e)
        return {"ran": False, "skipped_reason": f"error: {e}"}


async def _consolidate_if_due_bound(
    pool: asyncpg.Pool,
    *,
    owner: str,
    interval_hours: int,
    dry_run: bool,
) -> dict:
    """Run the due-checked pass for an already-resolved, identity-bound owner."""
    from weft.store import get_metadata

    if dry_run:
        # Preview: read-only due check, no claim, no schedule consumption.
        # The advisory lock inside consolidate() still serializes previews
        # against real runs.
        meta = await get_metadata(pool, consolidation_schedule_key(owner))
        due, skip_reason = _schedule_decision(
            meta, interval_hours=interval_hours, now=datetime.now(timezone.utc),
        )
        if not due:
            return {"ran": False, "skipped_reason": skip_reason}
        report = await consolidate(pool, dry_run=True)
        return {
            "ran": True,
            "dry_run": True,
            "decayed": len(report.decayed),
            "duplicates_merged": len(report.duplicates_merged),
            "contradictions_flagged": len(report.contradictions_flagged),
            "errors": report.errors,
        }

    # Atomic due-check + claim: one short transaction decides and writes the
    # run-start marker under the metadata row lock, so concurrent triggers
    # are refused at the recheck instead of double-claiming. A crashed
    # process's marker goes stale and is taken over after
    # _RUN_START_STALE_MINUTES.
    claimed, refusal_reason, attempt_id = await _claim_schedule_slot(
        pool, owner=owner, interval_hours=interval_hours,
    )
    if not claimed:
        return {"ran": False, "skipped_reason": refusal_reason}
    assert attempt_id is not None  # claimed claims always carry an attempt id

    # Claim the global-maintenance slot the same atomic way. Two owners
    # racing past a read-only check both used to see the global slot as due
    # and could each execute the global sub-passes before either recorded;
    # under the row lock the second claim is refused, so only this pass
    # includes them.
    global_claimed, _, global_attempt_id = await _claim_global_maintenance_slot(
        pool, interval_hours=interval_hours,
    )
    try:
        report = await consolidate(
            pool, dry_run=dry_run,
            include_global_maintenance=global_claimed,
        )
    except Exception:
        await _record_attempt_outcome(
            pool, owner=owner, attempt_id=attempt_id,
            status=RUN_STATUS_FAILED,
        )
        if global_claimed:
            # This attempt held the global slot and did not complete it:
            # record the failure so the gate backs off instead of wedging a
            # running marker until stale takeover.
            await _record_gate_outcome(
                pool, key=_GLOBAL_MAINTENANCE_KEY, attempt_id=global_attempt_id,
                status=RUN_STATUS_FAILED,
            )
        raise

    processed = len(report.decayed) + len(report.duplicates_merged) + len(report.contradictions_flagged)
    if getattr(report, "skipped", False):
        # Another process held the advisory lock: nothing ran for this
        # owner, so defer by the retry backoff, not the full interval.
        status = RUN_STATUS_LOCK_SKIPPED
    elif report.errors:
        # The pass finished but some subsystems failed — partial, so
        # retries are not blocked for the full interval.
        status = RUN_STATUS_PARTIAL
    else:
        status = RUN_STATUS_COMPLETED
    await _record_attempt_outcome(
        pool, owner=owner, attempt_id=attempt_id,
        status=status, memories_processed=processed,
    )

    if global_claimed:
        # This attempt owned the global slot. Lock-skipped passes record no
        # global success — the slot goes to lock_skipped (backoff) instead.
        # Only global-subsystem errors count against it; owner-scoped
        # failures are this owner's schedule problem.
        if getattr(report, "skipped", False):
            global_status = RUN_STATUS_LOCK_SKIPPED
        else:
            global_failed = any(
                error.startswith(prefix)
                for error in report.errors
                for prefix in _GLOBAL_ERROR_PREFIXES
            )
            global_status = RUN_STATUS_PARTIAL if global_failed else RUN_STATUS_COMPLETED
        await _record_gate_outcome(
            pool, key=_GLOBAL_MAINTENANCE_KEY, attempt_id=global_attempt_id,
            status=global_status,
            memories_processed=report.replay_rows_done + report.access_logs_pruned,
        )

    logger.info(
        "Auto-consolidation complete (%s, global=%s): %d decayed, %d merged, %d contradictions",
        status,
        global_claimed,
        len(report.decayed), len(report.duplicates_merged), len(report.contradictions_flagged),
    )
    if status == RUN_STATUS_LOCK_SKIPPED:
        # Nothing ran for this owner — another process held the lock.
        return {"ran": False, "skipped_reason": "another consolidation was running"}
    return {
        "ran": True,
        "decayed": len(report.decayed),
        "duplicates_merged": len(report.duplicates_merged),
        "contradictions_flagged": len(report.contradictions_flagged),
        "errors": report.errors,
    }


