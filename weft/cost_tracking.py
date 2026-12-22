"""Cost tracking — per-session and per-task token/cost recording.

Tracks API token usage and estimated costs for budgeting and governance.
Budget thresholds are stored as config and checked via check_budget().
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from fractions import Fraction
from math import isfinite
from typing import Any

import asyncpg
from pydantic import BaseModel, Field, PrivateAttr

from weft.db.connection import get_db
from weft.models import _now, _weft_id
from weft.schema import SYSTEM_GLOBAL_USER_ID

logger = logging.getLogger(__name__)


class CostEntryType(str, Enum):
    session = "session"
    task = "task"
    tool_call = "tool_call"
    # Tier-2 topic-digest synthesis (Haiku). One entry per FIRE (actual cost)
    # and per ABSTAIN (cost 0, projected + memory_count in metadata). Fire-rate
    # is a health metric for deterministic recall — see Weft weft-d58f7350.
    topic_synthesis = "topic_synthesis"


class CostEntry(BaseModel):
    """A single cost record — tokens used and estimated cost for an operation."""

    id: str = Field(default_factory=_weft_id)
    entry_type: CostEntryType = CostEntryType.session
    reference_id: str | None = None  # session_id, task_id, etc.
    model: str | None = None  # e.g. "claude-sonnet-4-20250514"
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    project_id: str | None = None
    agent_id: str | None = None
    user_id: str | None = None
    created_at: datetime = Field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        """Serialize for MCP tool responses."""
        d = self.model_dump(mode="json")
        d["entry_type"] = self.entry_type.value
        return d


class CostEntryCreate(BaseModel):
    """Input model for recording a cost entry."""

    entry_type: CostEntryType = CostEntryType.session
    reference_id: str | None = None
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    project_id: str | None = None
    agent_id: str | None = None


class CostSummary(BaseModel):
    """Aggregated cost summary over a time window."""

    total_entries: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    window_start: datetime | None = None
    window_end: datetime | None = None
    _decimal_total: Decimal | None = PrivateAttr(default=None)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class BudgetStatus(BaseModel):
    """Result of a budget check."""

    daily_limit_usd: float
    daily_spent_usd: float
    within_budget: bool
    pct_used: float  # 0.0 to 100.0+
    remaining_usd: float
    _exact_pct: Fraction | None = PrivateAttr(default=None)

    def crosses_threshold(self, threshold: float) -> bool:
        """Compare before rounding the percentage for the API."""
        if self._exact_pct is None or not isfinite(threshold):
            return self.pct_used >= threshold
        return self._exact_pct >= Fraction(str(threshold))

    def to_dict(self) -> dict[str, Any]:
        d = self.model_dump(mode="json")
        d["pct_used"] = round(self.pct_used, 2)
        d["daily_spent_usd"] = round(self.daily_spent_usd, 4)
        d["remaining_usd"] = round(self.remaining_usd, 4)
        return d


# ---------------------------------------------------------------------------
# Store layer
# ---------------------------------------------------------------------------


def _row_to_cost_entry(row: asyncpg.Record) -> CostEntry:
    """Convert a database row to a CostEntry model."""
    metadata = row["metadata"]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    return CostEntry(
        id=row["id"],
        entry_type=row["entry_type"],
        reference_id=row["reference_id"],
        model=row["model"],
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        total_tokens=row["total_tokens"],
        estimated_cost_usd=float(row["estimated_cost_usd"]),
        metadata=metadata or {},
        project_id=row["project_id"],
        agent_id=row["agent_id"],
        user_id=row["user_id"],
        created_at=row["created_at"],
    )


async def record_cost(
    pool: asyncpg.Pool, create: CostEntryCreate,
) -> CostEntry:
    """Insert a cost entry. Returns the created CostEntry."""
    entry_id = _weft_id()
    metadata_json = json.dumps(create.metadata)

    db = get_db(pool)
    row = await db.fetchrow(
        """
        INSERT INTO cost_entries (
            id, entry_type, reference_id, model,
            input_tokens, output_tokens, total_tokens, estimated_cost_usd,
            metadata, project_id, agent_id, user_id
        )
        VALUES (
            $1, $2, $3, $4,
            $5, $6, $7, $8,
            $9::jsonb, $10, $11,
            nullif(current_setting('app.user_id', true), '')
        )
        RETURNING *
        """,
        entry_id,
        create.entry_type.value,
        create.reference_id,
        create.model,
        create.input_tokens,
        create.output_tokens,
        create.total_tokens,
        create.estimated_cost_usd,
        metadata_json,
        create.project_id,
        create.agent_id,
    )
    return _row_to_cost_entry(row)


async def get_cost_summary(
    pool: asyncpg.Pool,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    entry_type: CostEntryType | None = None,
    project_id: str | None = None,
    user_id: str | None = None,
    scope_to_user: bool = False,
    _for_budget: bool = False,
) -> CostSummary:
    """Aggregate cost entries over a time window.

    User scoping: when ``scope_to_user`` is True the query adds an explicit
    ``(user_id = $user_id OR user_id = SYSTEM_GLOBAL)`` predicate, mirroring
    the migration-36 SELECT policy. This is defense-in-depth that does NOT
    rely on RLS — required when the caller is a system/scheduler context that
    may bypass RLS as the table owner (see the cost enforcement loop's
    per-owner fan-out, public weft issue #22). When ``scope_to_user`` is False
    (default) the behavior is unchanged: rows are filtered by RLS / the
    caller's app.user_id only — correct for an authenticated per-request
    caller. The sentinel (system-owned) entries are included on purpose: a
    scoped owner's budget must match what that owner's own request-path
    budget check sees.
    """
    clauses = []
    params: list[Any] = []
    idx = 1

    if since is not None:
        clauses.append(f"created_at >= ${idx}")
        params.append(since)
        idx += 1

    if until is not None:
        clauses.append(f"created_at <= ${idx}")
        params.append(until)
        idx += 1

    if entry_type is not None:
        clauses.append(f"entry_type = ${idx}")
        params.append(entry_type.value)
        idx += 1

    if project_id is not None:
        clauses.append(f"(project_id = ${idx} OR project_id IS NULL)")
        params.append(project_id)
        idx += 1

    if scope_to_user:
        clauses.append(
            f"(user_id = ${idx} OR user_id = '{SYSTEM_GLOBAL_USER_ID}')"
        )
        params.append(user_id)
        idx += 1

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    # REAL sums accumulate in float32. For budgets, sum the stored rows'
    # decimal representations instead; do not round the accumulated total.
    # This cannot recover precision already lost when a row was written.
    cost_expression = "estimated_cost_usd::text::numeric" if _for_budget else "estimated_cost_usd"
    db = get_db(pool)
    query = f"""
        SELECT
            count(*) as total_entries,
            coalesce(sum(input_tokens), 0) as total_input_tokens,
            coalesce(sum(output_tokens), 0) as total_output_tokens,
            coalesce(sum(total_tokens), 0) as total_tokens,
            coalesce(sum({cost_expression}), 0) as total_cost_usd,
            min(created_at) as window_start,
            max(created_at) as window_end
        FROM cost_entries
        {where}
        """
    if _for_budget:
        if db is pool:
            async with pool.acquire() as conn:
                row = await _fetch_budget_summary(conn, query, params)
        else:
            row = await _fetch_budget_summary(db, query, params)
    else:
        row = await db.fetchrow(query, *params)
    summary = CostSummary(
        total_entries=row["total_entries"],
        total_input_tokens=row["total_input_tokens"],
        total_output_tokens=row["total_output_tokens"],
        total_tokens=row["total_tokens"],
        total_cost_usd=float(row["total_cost_usd"]),
        window_start=row["window_start"],
        window_end=row["window_end"],
    )
    if _for_budget:
        summary._decimal_total = row["total_cost_usd"]
    return summary


async def _fetch_budget_summary(conn, query, params):
    # Pin PostgreSQL's shortest round-trip REAL rendering for this snapshot.
    # Restore the previous setting even inside a caller-owned transaction.
    async with conn.transaction():
        previous = await conn.fetchval("SHOW extra_float_digits")
        await conn.execute("SET LOCAL extra_float_digits = 1")
        row = await conn.fetchrow(query, *params)
        await conn.fetchval("SELECT set_config('extra_float_digits', $1, true)", previous)
        return row


async def check_budget(
    pool: asyncpg.Pool,
    daily_limit_usd: float,
    *,
    user_id: str | None = None,
    scope_to_user: bool = False,
) -> BudgetStatus:
    """Check today's spending against a daily budget limit.

    ``user_id`` / ``scope_to_user`` pass through to :func:`get_cost_summary`.
    Scheduler callers MUST set ``scope_to_user=True`` with an explicit owner
    (the enforcement loop's per-owner fan-out); without it, an unscoped
    background query sees only SYSTEM_GLOBAL rows under the migration-36
    policies and the budget reads ~$0.
    """
    today_start = datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0,
    )
    summary = await get_cost_summary(
        pool,
        since=today_start,
        user_id=user_id,
        scope_to_user=scope_to_user,
        _for_budget=True,
    )
    spent = summary.total_cost_usd
    decimal_spent = summary._decimal_total
    decimal_limit = Decimal(str(daily_limit_usd))
    exact_pct = None
    if decimal_spent is not None and decimal_spent.is_finite() and decimal_limit.is_finite():
        if decimal_limit > 0:
            exact_pct = Fraction(decimal_spent) * 100 / Fraction(decimal_limit)
            pct = float(decimal_spent * 100 / decimal_limit)
        else:
            exact_pct = Fraction(0)
            pct = 0.0
        within_budget = decimal_spent <= decimal_limit
        remaining = float(max(Decimal(0), decimal_limit - decimal_spent))
    else:
        pct = (spent / daily_limit_usd * 100) if daily_limit_usd > 0 else 0.0
        within_budget = spent <= daily_limit_usd
        remaining = max(0.0, daily_limit_usd - spent)

    status = BudgetStatus(
        daily_limit_usd=daily_limit_usd,
        daily_spent_usd=spent,
        within_budget=within_budget,
        pct_used=pct,
        remaining_usd=remaining,
    )
    status._exact_pct = exact_pct
    return status


@dataclass
class SpendTrend:
    """Daily-brief friendly spend snapshot: recent 7d vs prior 7d."""

    recent_total_usd: float
    prior_total_usd: float
    daily_avg_recent: float
    daily_avg_prior: float
    trend: str  # "improving ↓", "rising ↑", "stable →", or "insufficient data"
    today_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "recent_total_usd": round(self.recent_total_usd, 4),
            "prior_total_usd": round(self.prior_total_usd, 4),
            "daily_avg_recent": round(self.daily_avg_recent, 4),
            "daily_avg_prior": round(self.daily_avg_prior, 4),
            "trend": self.trend,
            "today_usd": round(self.today_usd, 4),
        }


async def get_spend_trend(
    pool: asyncpg.Pool,
    *,
    as_of: datetime | None = None,
    window_days: int = 7,
) -> SpendTrend:
    """7d-vs-prior-7d spend trend plus today's running total.

    Trend semantics here are inverted from mood/sleep — a higher number is
    *worse* (more $ burned), so an upward jump becomes "rising ↑" while a
    downward shift becomes "improving ↓".
    """
    if as_of is None:
        as_of = datetime.now(timezone.utc)
    today_start = as_of.replace(hour=0, minute=0, second=0, microsecond=0)
    recent_start = as_of - timedelta(days=window_days)
    prior_start = as_of - timedelta(days=window_days * 2)

    today_summary = await get_cost_summary(pool, since=today_start, until=as_of)
    recent_summary = await get_cost_summary(pool, since=recent_start, until=as_of)
    prior_summary = await get_cost_summary(pool, since=prior_start, until=recent_start)

    recent = recent_summary.total_cost_usd
    prior = prior_summary.total_cost_usd
    daily_recent = recent / window_days if window_days else 0.0
    daily_prior = prior / window_days if window_days else 0.0

    if recent_summary.total_entries == 0 and prior_summary.total_entries == 0:
        trend = "insufficient data"
    else:
        delta = daily_recent - daily_prior
        # 10% of prior daily avg, with a $0.50 floor so trivial bumps don't flap.
        threshold = max(0.5, abs(daily_prior) * 0.10)
        if delta > threshold:
            trend = "rising ↑"
        elif delta < -threshold:
            trend = "improving ↓"
        else:
            trend = "stable →"

    return SpendTrend(
        recent_total_usd=recent,
        prior_total_usd=prior,
        daily_avg_recent=daily_recent,
        daily_avg_prior=daily_prior,
        trend=trend,
        today_usd=today_summary.total_cost_usd,
    )


async def list_cost_entries(
    pool: asyncpg.Pool,
    *,
    entry_type: CostEntryType | None = None,
    reference_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[CostEntry]:
    """List cost entries, newest first."""
    clauses = []
    params: list[Any] = []
    idx = 1

    if entry_type is not None:
        clauses.append(f"entry_type = ${idx}")
        params.append(entry_type.value)
        idx += 1

    if reference_id is not None:
        clauses.append(f"reference_id = ${idx}")
        params.append(reference_id)
        idx += 1

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    rows = await get_db(pool).fetch(
        f"""
        SELECT * FROM cost_entries
        {where}
        ORDER BY created_at DESC
        LIMIT ${idx} OFFSET ${idx + 1}
        """,
        *params,
        limit,
        offset,
    )
    return [_row_to_cost_entry(r) for r in rows]
