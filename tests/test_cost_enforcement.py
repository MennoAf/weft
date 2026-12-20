"""Tests for the cost-to-autonomy/degradation enforcement feedback loop.

Covers:
  - autonomy override store + strictest-wins resolver
  - daily idempotency via cost_enforcement_state row
  - threshold ladder firing across multiple bands in one tick
  - cost_breach DegradationTriggerType evaluation
  - daily reset semantics
  - graceful disable when config off / no limit / no thresholds
  - federation invariant: NEVER baseline policy is never *escalated* by an override
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import asyncpg
import pytest

from weft.autonomy import (
    ActionPolicyCreate,
    AutonomyOverrideCreate,
    AutonomyTier,
    OverrideSource,
    create_override,
    create_policy,
    expire_overrides,
    get_active_overrides,
    get_effective_tier,
    get_tier_for_action,
)
from weft.config import CostEnforcementConfig, CostThreshold, CostThresholdLiteral
from weft.cost_enforcement import (
    EnforcementReport,
    _next_daily_reset,
    _resolve_configured_owner_ids,
    _run_enforcement_cycle,
    enforce_cost_thresholds,
)
from weft.cost_tracking import (
    CostEntryCreate,
    check_budget,
    record_cost,
)
from weft.schema import SYSTEM_GLOBAL_USER_ID
from weft.degradation import (
    _evaluate_condition,
    create_policy as create_deg_policy,
    get_active_policies,
    record_fire as record_deg_fire,
    update_degradation_state,
)
from weft.models import (
    DegradationAction,
    DegradationPolicy,
    DegradationPolicyCreate,
    DegradationTriggerType,
)


# =========================================================================
# Helpers
# =========================================================================


def _config(
    *,
    enabled: bool = True,
    daily_limit_usd: float = 10.0,
    owner_user_ids: list[str] | None = None,
    thresholds: list[CostThreshold] | None = None,
) -> CostEnforcementConfig:
    """Default config for enforcement tests — enabled, $10 limit, 3-band ladder."""
    if thresholds is None:
        thresholds = [
            CostThreshold(pct_used=50.0, notify=True),
            CostThreshold(
                pct_used=80.0,
                demote_actions=["send_message"],
                demote_to=CostThresholdLiteral.earned,
            ),
            CostThreshold(
                pct_used=100.0,
                demote_actions=["send_message"],
                demote_to=CostThresholdLiteral.never,
            ),
        ]
    return CostEnforcementConfig(
        enabled=enabled,
        daily_limit_usd=daily_limit_usd,
        owner_user_ids=owner_user_ids if owner_user_ids is not None else [],
        thresholds=thresholds,
    )


async def _spend(pool, dollars: float) -> None:
    """Record a cost entry contributing to today's spend."""
    await record_cost(
        pool,
        CostEntryCreate(estimated_cost_usd=dollars),
    )


# =========================================================================
# Autonomy override model + resolver
# =========================================================================


class TestAutonomyOverrides:
    @pytest.mark.asyncio
    async def test_create_override_persists(self, pool):
        ov = await create_override(
            pool,
            AutonomyOverrideCreate(
                action="send_message",
                effective_tier=AutonomyTier.earned,
                source=OverrideSource.manual,
                reason="manual lock for review",
                expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            ),
        )
        assert ov.id.startswith("weft-")
        assert ov.action == "send_message"
        assert ov.effective_tier == AutonomyTier.earned
        assert ov.source == OverrideSource.manual

    @pytest.mark.asyncio
    async def test_expires_at_must_be_future(self, pool):
        with pytest.raises(ValueError, match="expires_at"):
            await create_override(
                pool,
                AutonomyOverrideCreate(
                    action="send_message",
                    effective_tier=AutonomyTier.earned,
                    source=OverrideSource.manual,
                    expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
                ),
            )

    @pytest.mark.asyncio
    async def test_get_active_overrides_excludes_expired(self, pool):
        # Create one already-expired by manipulating directly; create_override
        # refuses past expires_at, so insert via SQL to seed an expired row.
        await pool.execute(
            """
            INSERT INTO autonomy_overrides
              (id, action, effective_tier, source, reason, expires_at, user_id)
            VALUES ('weft-expired', 'send_message', 'earned', 'manual', 'old',
                    now() - interval '1 hour',
                    nullif(current_setting('app.user_id', true), ''))
            """
        )
        await create_override(
            pool,
            AutonomyOverrideCreate(
                action="send_message",
                effective_tier=AutonomyTier.earned,
                source=OverrideSource.manual,
                expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            ),
        )
        active = await get_active_overrides(pool, action="send_message")
        ids = [o.id for o in active]
        assert "weft-expired" not in ids
        assert len(active) == 1

    @pytest.mark.asyncio
    async def test_resolver_uses_baseline_when_no_overrides(self, pool):
        await create_policy(
            pool,
            ActionPolicyCreate(action="ship_code", tier=AutonomyTier.always),
        )
        tier = await get_effective_tier(pool, "ship_code")
        assert tier == AutonomyTier.always

    @pytest.mark.asyncio
    async def test_resolver_strictest_override_wins(self, pool):
        await create_policy(
            pool,
            ActionPolicyCreate(action="send_message", tier=AutonomyTier.always),
        )
        # Two simultaneous overrides — earned and never. Never must win.
        expires = datetime.now(timezone.utc) + timedelta(hours=1)
        await create_override(
            pool,
            AutonomyOverrideCreate(
                action="send_message",
                effective_tier=AutonomyTier.earned,
                source=OverrideSource.cost_enforcement,
                expires_at=expires,
            ),
        )
        await create_override(
            pool,
            AutonomyOverrideCreate(
                action="send_message",
                effective_tier=AutonomyTier.never,
                source=OverrideSource.degradation_policy,
                expires_at=expires,
            ),
        )
        assert await get_effective_tier(pool, "send_message") == AutonomyTier.never

    @pytest.mark.asyncio
    async def test_override_cannot_escalate_baseline(self, pool):
        # Federation-safe invariant: if baseline says EARNED, an override
        # claiming ALWAYS cannot promote — circuit breakers may only restrict.
        await create_policy(
            pool,
            ActionPolicyCreate(action="risky_op", tier=AutonomyTier.earned),
        )
        await create_override(
            pool,
            AutonomyOverrideCreate(
                action="risky_op",
                effective_tier=AutonomyTier.always,
                source=OverrideSource.manual,
                expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            ),
        )
        assert await get_effective_tier(pool, "risky_op") == AutonomyTier.earned

    @pytest.mark.asyncio
    async def test_resolver_falls_back_to_earned_when_no_policy_or_override(
        self, pool,
    ):
        # No autonomy_policies row, no overrides — default is EARNED (asks).
        assert await get_effective_tier(pool, "unknown_action") == AutonomyTier.earned

    @pytest.mark.asyncio
    async def test_expire_overrides_deletes_only_past(self, pool):
        # One expired (seeded), one live.
        await pool.execute(
            """
            INSERT INTO autonomy_overrides
              (id, action, effective_tier, source, expires_at, user_id)
            VALUES ('weft-old', 'a', 'earned', 'manual',
                    now() - interval '2 days',
                    nullif(current_setting('app.user_id', true), ''))
            """
        )
        await create_override(
            pool,
            AutonomyOverrideCreate(
                action="a",
                effective_tier=AutonomyTier.earned,
                source=OverrideSource.manual,
                expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            ),
        )
        deleted = await expire_overrides(pool)
        assert deleted == 1
        # Live one survives
        rows = await pool.fetch("SELECT id FROM autonomy_overrides")
        assert len(rows) == 1


# =========================================================================
# DegradationTriggerType.cost_breach
# =========================================================================


class TestCostBreachTrigger:
    def test_cost_breach_fires_when_pct_meets_threshold(self):
        policy = DegradationPolicy(
            name="cb",
            trigger_type=DegradationTriggerType.cost_breach,
            condition={"pct_used": 90.0},
            action=DegradationAction.escalate,
        )
        result = _evaluate_condition(policy, {"cost_pct_used": 95.0})
        assert result is not None
        assert "95" in result

    def test_cost_breach_no_trigger_below_threshold(self):
        policy = DegradationPolicy(
            name="cb",
            trigger_type=DegradationTriggerType.cost_breach,
            condition={"pct_used": 90.0},
            action=DegradationAction.escalate,
        )
        assert _evaluate_condition(policy, {"cost_pct_used": 50.0}) is None

    def test_cost_breach_validation_requires_pct_used(self):
        with pytest.raises(ValueError, match="pct_used"):
            DegradationPolicyCreate(
                name="bad",
                trigger_type=DegradationTriggerType.cost_breach,
                condition={},
                action=DegradationAction.escalate,
            )


# =========================================================================
# enforce_cost_thresholds — main enforcement
# =========================================================================


class TestEnforceCostThresholds:
    @pytest.mark.asyncio
    async def test_disabled_returns_skipped(self, pool):
        report = await enforce_cost_thresholds(
            pool, config=CostEnforcementConfig(enabled=False),
        )
        assert report.skipped_reason == "disabled"
        assert report.actions == []

    @pytest.mark.asyncio
    async def test_no_limit_returns_skipped(self, pool):
        report = await enforce_cost_thresholds(
            pool, config=CostEnforcementConfig(enabled=True, daily_limit_usd=0),
        )
        assert report.skipped_reason == "no_limit"

    @pytest.mark.asyncio
    async def test_no_thresholds_returns_skipped(self, pool):
        report = await enforce_cost_thresholds(
            pool,
            config=CostEnforcementConfig(
                enabled=True, daily_limit_usd=10, thresholds=[],
            ),
        )
        assert report.skipped_reason == "no_thresholds"

    @pytest.mark.asyncio
    async def test_below_lowest_band_no_actions(self, pool):
        await _spend(pool, 1.0)  # 10% of $10 limit
        report = await enforce_cost_thresholds(pool, config=_config())
        assert report.actions == []
        assert report.threshold_band_active is None
        assert report.state_row_id is not None

    @pytest.mark.asyncio
    async def test_crossing_80_band_creates_override_for_send_message(self, pool):
        await create_policy(
            pool,
            ActionPolicyCreate(action="send_message", tier=AutonomyTier.always),
        )
        await _spend(pool, 8.5)  # 85% — crosses 50% and 80%
        report = await enforce_cost_thresholds(pool, config=_config())

        # Both 50% (no demote_actions) and 80% (demote_actions=[send_message])
        # bands fire. Only 80% creates an override.
        override_actions = [a for a in report.actions if a.action_type == "override_created"]
        assert len(override_actions) == 1
        assert override_actions[0].target == "send_message"
        assert override_actions[0].threshold_pct == 80.0

        tier = await get_effective_tier(pool, "send_message")
        assert tier == AutonomyTier.earned  # demoted from always

    @pytest.mark.asyncio
    async def test_idempotent_within_band(self, pool):
        await create_policy(
            pool,
            ActionPolicyCreate(action="send_message", tier=AutonomyTier.always),
        )
        await _spend(pool, 8.5)
        first = await enforce_cost_thresholds(pool, config=_config())
        assert len(first.actions) >= 1

        # Second tick at same spend: no new actions, but state row updates.
        second = await enforce_cost_thresholds(pool, config=_config())
        assert second.actions == []
        assert second.state_row_id == first.state_row_id

    @pytest.mark.asyncio
    async def test_crossing_100_after_already_at_80_fires_only_new_band(
        self, pool,
    ):
        await create_policy(
            pool,
            ActionPolicyCreate(action="send_message", tier=AutonomyTier.always),
        )
        await _spend(pool, 8.5)
        first = await enforce_cost_thresholds(pool, config=_config())
        first_override_count = len(
            [a for a in first.actions if a.action_type == "override_created"]
        )
        assert first_override_count == 1

        # Push past 100%
        await _spend(pool, 2.0)  # now 105%
        second = await enforce_cost_thresholds(pool, config=_config())
        new_overrides = [a for a in second.actions if a.action_type == "override_created"]
        assert len(new_overrides) == 1
        assert new_overrides[0].threshold_pct == 100.0

        # Strictest of the two stacked overrides wins.
        tier = await get_effective_tier(pool, "send_message")
        assert tier == AutonomyTier.never

    @pytest.mark.asyncio
    async def test_first_tick_above_top_band_fires_all_intermediate_bands(
        self, pool,
    ):
        await create_policy(
            pool,
            ActionPolicyCreate(action="send_message", tier=AutonomyTier.always),
        )
        await _spend(pool, 11.0)  # 110% — above all bands
        report = await enforce_cost_thresholds(pool, config=_config())

        override_pcts = sorted(
            a.threshold_pct
            for a in report.actions
            if a.action_type == "override_created"
        )
        # 50% has no demote_actions; 80% and 100% each create one override.
        assert override_pcts == [80.0, 100.0]

    @pytest.mark.asyncio
    async def test_wildcard_demote_targets_all_enabled_policies(self, pool):
        await create_policy(
            pool,
            ActionPolicyCreate(action="action_a", tier=AutonomyTier.always),
        )
        await create_policy(
            pool,
            ActionPolicyCreate(action="action_b", tier=AutonomyTier.always),
        )
        # Disabled policy must not be demoted.
        await create_policy(
            pool,
            ActionPolicyCreate(
                action="action_c", tier=AutonomyTier.always, enabled=False,
            ),
        )

        await _spend(pool, 8.5)
        cfg = _config(thresholds=[
            CostThreshold(
                pct_used=80.0,
                demote_actions=["*"],
                demote_to=CostThresholdLiteral.earned,
            ),
        ])
        report = await enforce_cost_thresholds(pool, config=cfg)
        targets = sorted(
            a.target for a in report.actions if a.action_type == "override_created"
        )
        assert targets == ["action_a", "action_b"]

    @pytest.mark.asyncio
    async def test_baseline_policies_never_demoted_by_enforcement(self, pool):
        # Federation invariant: enforcement never mutates the policy table.
        # Only autonomy_overrides are written. Calibration history stays clean.
        policy = await create_policy(
            pool,
            ActionPolicyCreate(action="send_message", tier=AutonomyTier.always),
        )
        await _spend(pool, 11.0)
        await enforce_cost_thresholds(pool, config=_config())

        baseline = await get_tier_for_action(pool, "send_message")
        assert baseline == AutonomyTier.always  # untouched

        # No calibration events recorded by enforcement
        events = await pool.fetch(
            "SELECT * FROM policy_calibration_events WHERE policy_id = $1",
            policy.id,
        )
        assert len(events) == 0

    @pytest.mark.asyncio
    async def test_cost_breach_degradation_policy_fires_when_band_crossed(
        self, pool,
    ):
        await create_deg_policy(
            pool,
            DegradationPolicyCreate(
                name="kill_switch",
                trigger_type=DegradationTriggerType.cost_breach,
                condition={"pct_used": 80.0},
                action=DegradationAction.escalate,
            ),
        )
        await _spend(pool, 8.5)
        report = await enforce_cost_thresholds(pool, config=_config())

        deg_fires = [a for a in report.actions if a.action_type == "degradation_fired"]
        assert len(deg_fires) >= 1
        assert any(f.metadata.get("policy_name") == "kill_switch" for f in deg_fires)

    @pytest.mark.asyncio
    async def test_overrides_expire_at_next_daily_reset(self, pool):
        await create_policy(
            pool,
            ActionPolicyCreate(action="send_message", tier=AutonomyTier.always),
        )
        await _spend(pool, 8.5)
        await enforce_cost_thresholds(pool, config=_config())

        rows = await pool.fetch(
            "SELECT expires_at FROM autonomy_overrides WHERE source = 'cost_enforcement'"
        )
        assert len(rows) >= 1
        # Expiration must be after now and at most 24h+ away
        expected = _next_daily_reset()
        for r in rows:
            assert r["expires_at"] == expected

    @pytest.mark.asyncio
    async def test_state_row_records_actions_log(self, pool):
        await create_policy(
            pool,
            ActionPolicyCreate(action="send_message", tier=AutonomyTier.always),
        )
        await _spend(pool, 8.5)
        report = await enforce_cost_thresholds(pool, config=_config())

        row = await pool.fetchrow(
            "SELECT actions_taken, max_threshold_fired_pct, last_pct_used "
            "FROM cost_enforcement_state WHERE id = $1",
            report.state_row_id,
        )
        import json
        actions = row["actions_taken"]
        if isinstance(actions, str):
            actions = json.loads(actions)
        assert isinstance(actions, list)
        assert len(actions) >= 1
        assert row["max_threshold_fired_pct"] == 80.0
        assert 84.0 <= float(row["last_pct_used"]) <= 86.0

    @pytest.mark.asyncio
    async def test_existing_override_from_other_source_not_disturbed(self, pool):
        # A manual lock pre-exists. Cost enforcement adds its own override
        # for the same action. Both should coexist; resolver picks strictest.
        await create_policy(
            pool,
            ActionPolicyCreate(action="send_message", tier=AutonomyTier.always),
        )
        manual = await create_override(
            pool,
            AutonomyOverrideCreate(
                action="send_message",
                effective_tier=AutonomyTier.never,
                source=OverrideSource.manual,
                reason="manual review hold",
                expires_at=datetime.now(timezone.utc) + timedelta(days=7),
            ),
        )
        await _spend(pool, 8.5)
        await enforce_cost_thresholds(pool, config=_config())

        # Both overrides survive
        active = await get_active_overrides(pool, action="send_message")
        sources = sorted(o.source.value for o in active)
        assert sources == ["cost_enforcement", "manual"]
        # Strictest still wins
        assert await get_effective_tier(pool, "send_message") == AutonomyTier.never

    @pytest.mark.asyncio
    async def test_skipped_band_when_higher_already_max(self, pool):
        # Backfill scenario: state row says we already fired at 100% earlier
        # today (say from a manual catch-up). A subsequent tick at 85% must
        # not "downgrade" the max — and must not re-fire 80%.
        await create_policy(
            pool,
            ActionPolicyCreate(action="send_message", tier=AutonomyTier.always),
        )
        # Seed state at max_threshold=100
        await pool.execute(
            """
            INSERT INTO cost_enforcement_state
              (id, state_date, user_id, max_threshold_fired_pct,
               daily_limit_usd, last_pct_used, actions_taken)
            VALUES ('weft-seed', CURRENT_DATE,
                    nullif(current_setting('app.user_id', true), ''),
                    100.0, 10.0, 105.0, '[]'::jsonb)
            """
        )
        await _spend(pool, 8.5)  # current spend lands at 80% band
        report = await enforce_cost_thresholds(pool, config=_config())
        assert report.actions == []  # already past this band today


# =========================================================================
# Per-owner enforcement scoping (public weft issue #22)
#
# The background loop runs get_db(pool) outside acquire(), so under the
# migration-36 RLS policies an unscoped query matches only SYSTEM_GLOBAL
# sentinel rows (check_budget aggregates ~$0, bands never fire) — unless the
# runtime role owns the tables, in which case RLS is silently bypassed and
# one owner's spend would be enforced against everyone. Neither branch can
# safely discover owners from the database, so the owner source is EXPLICIT
# operator configuration (CostEnforcementConfig.owner_user_ids; env
# WEFT_COST_ENFORCEMENT_OWNER_USER_IDS): the cycle fails visibly when none
# are configured and never treats the sentinel as an owner. Each configured
# owner gets one explicitly-scoped tick. These tests use a restricted
# (non-owner) role per tests/test_rls_pentest.py so RLS is actually
# enforced, plus the superuser pool to represent the RLS-bypassing
# scheduler role.
# =========================================================================

COST_OWNER_A = "cost-owner-aaa"
COST_OWNER_B = "cost-owner-bbb"

# Tables the per-owner tick reads/writes through its nested store calls.
_COST_SCOPING_TABLES = [
    "cost_entries",
    "cost_enforcement_state",
    "autonomy_policies",
    "autonomy_overrides",
    "degradation_policies",
]


@pytest.fixture
async def restricted_cost_pool(pool):
    """Scheduler-like runtime role: full DML on the enforcement tables,
    NOT the table owner, no session app.user_id set.

    Mirrors tests/test_rls_pentest.py's restricted_pool so RLS policies are
    actually enforced for every query the per-owner tick issues.
    """
    await pool.execute("""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'weft_app') THEN
                CREATE ROLE weft_app LOGIN PASSWORD 'weft_app_pass' NOSUPERUSER;
            END IF;
        END $$
    """)
    # Dedicated runtime role must have no memberships (SET ROLE escape path).
    memberships = await pool.fetch(
        "SELECT parent.rolname FROM pg_auth_members m "
        "JOIN pg_roles member ON member.oid = m.member "
        "JOIN pg_roles parent ON parent.oid = m.roleid "
        "WHERE member.rolname = 'weft_app'"
    )
    for membership in memberships:
        await pool.execute(
            f'REVOKE "{membership["rolname"]}" FROM weft_app'
        )
    await pool.execute("GRANT USAGE ON SCHEMA public TO weft_app")
    for table in _COST_SCOPING_TABLES:
        await pool.execute(
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON {table} TO weft_app"
        )
    await pool.execute("GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO weft_app")

    async with pool.acquire() as conn:
        host = conn._addr[0] if isinstance(conn._addr, tuple) else conn._addr
        port = conn._addr[1] if isinstance(conn._addr, tuple) else 5432
        db = conn._params.database

    dsn = f"postgresql://weft_app:weft_app_pass@{host}:{port}/{db}"
    restricted = await asyncpg.create_pool(dsn, min_size=1, max_size=3)
    yield restricted
    await restricted.close()


async def _seed_cost(pool_super, owner: str, dollars: float, entry_id: str) -> None:
    """Insert a cost entry with an explicit owner via the superuser pool."""
    await pool_super.execute(
        """
        INSERT INTO cost_entries (id, entry_type, estimated_cost_usd, user_id)
        VALUES ($1, 'session', $2, $3)
        """,
        entry_id,
        dollars,
        owner,
    )


async def _seed_policy(pool_super, owner: str, action: str) -> None:
    """Insert an enabled baseline policy for one owner (superuser pool)."""
    await pool_super.execute(
        """
        INSERT INTO autonomy_policies (id, action, tier, enabled, user_id)
        VALUES ($1, $2, 'always', true, $3)
        """,
        f"weft-pol-{owner}-{action}",
        action,
        owner,
    )


async def _seed_deg_policy(pool_super, owner: str, name: str) -> None:
    """Insert a cost_breach degradation policy owned by one owner.

    Seeded via the superuser pool with an explicit user_id: the tick's
    degradation policy read and record_fire UPDATE must match THIS owner
    only — via the GUC-bound RLS clauses under the restricted runtime
    role, and via the explicit user_id predicates when the runtime role
    bypasses RLS as table owner.
    """
    await pool_super.execute(
        """
        INSERT INTO degradation_policies
          (id, name, trigger_type, condition, action, status,
           cooldown_minutes, max_fires, user_id)
        VALUES ($1, $2, 'cost_breach', '{"pct_used": 80.0}'::jsonb,
                'escalate', 'active', 0, 10, $3)
        """,
        f"weft-deg-{owner}-{name}",
        name,
        owner,
    )


class TestPerOwnerEnforcementScoping:
    @pytest.mark.asyncio
    async def test_unscoped_budget_sees_only_sentinel_rows_under_rls(
        self, pool, restricted_cost_pool,
    ):
        # Regression anchor for the issue's premise: a scheduler connection
        # with no app.user_id must NOT mix user spend into the total — it
        # sees only SYSTEM_GLOBAL rows. The enforcement loop therefore
        # cannot rely on unscoped aggregates. The sentinel entry is seeded
        # via the superuser pool: a restricted role cannot write sentinel
        # rows (RLS WITH CHECK rejects them), only read them.
        await pool.execute(
            """
            INSERT INTO cost_entries (id, entry_type, estimated_cost_usd, user_id)
            VALUES ('weft-cost-sentinel', 'session', 5.0,
                    '__system_global_zathras__')
            """
        )
        status = await check_budget(restricted_cost_pool, 10.0)
        assert status.daily_spent_usd == pytest.approx(5.0)  # sentinel only

    @pytest.mark.asyncio
    async def test_configured_owner_resolution_skips_sentinel_and_dedups(self):
        cfg = _config(owner_user_ids=[
            COST_OWNER_A,
            f"  {COST_OWNER_B}  ",
            "",
            COST_OWNER_A,  # duplicate — first occurrence wins
            SYSTEM_GLOBAL_USER_ID,  # sentinel is never an owner
            "__system_global_zathras__",
        ])
        assert _resolve_configured_owner_ids(cfg) == [COST_OWNER_A, COST_OWNER_B]

    @pytest.mark.asyncio
    async def test_cycle_fails_visibly_without_configured_owners(
        self, pool, restricted_cost_pool, monkeypatch,
    ):
        # No trusted owner source -> the cycle must fail loudly, not
        # silently enforce nothing (or depend on RLS-bypassing reads) —
        # even when owner spend exists.
        monkeypatch.delenv("WEFT_DEFAULT_USER_ID", raising=False)
        await _seed_cost(pool, COST_OWNER_A, 8.5, "weft-cost-a0")
        with pytest.raises(ValueError, match="OWNER_USER_IDS"):
            await _run_enforcement_cycle(restricted_cost_pool, config=_config())
        # No state rows or overrides were written by the refused cycle.
        state_rows = await restricted_cost_pool.fetch(
            "SELECT 1 FROM cost_enforcement_state"
        )
        assert state_rows == []

    @pytest.mark.asyncio
    async def test_sentinel_only_owner_sources_fail_visibly(
        self, pool, restricted_cost_pool, monkeypatch,
    ):
        # The SYSTEM_GLOBAL sentinel is never an owner: a config that
        # "resolves" to only the sentinel (explicit list or env owner) is
        # no owners at all and must fail visibly.
        monkeypatch.delenv("WEFT_DEFAULT_USER_ID", raising=False)
        cfg = _config(owner_user_ids=[SYSTEM_GLOBAL_USER_ID])
        with pytest.raises(ValueError, match="no owners known"):
            await _run_enforcement_cycle(restricted_cost_pool, config=cfg)
        monkeypatch.setenv("WEFT_DEFAULT_USER_ID", SYSTEM_GLOBAL_USER_ID)
        with pytest.raises(ValueError, match="no owners known"):
            await _run_enforcement_cycle(restricted_cost_pool, config=_config())

    @pytest.mark.asyncio
    async def test_cycle_falls_back_to_weft_default_user_id_owner(
        self, pool, restricted_cost_pool, monkeypatch,
    ):
        # Existing trusted configured owner source: with no explicit list,
        # the cycle enforces the deployment owner from WEFT_DEFAULT_USER_ID
        # (the same source the recall-canary/board scheduler surfaces use).
        monkeypatch.setenv("WEFT_DEFAULT_USER_ID", COST_OWNER_B)
        await _seed_cost(pool, COST_OWNER_B, 8.5, "weft-cost-b0")
        await _seed_policy(pool, COST_OWNER_B, "send_message")

        reports = await _run_enforcement_cycle(
            restricted_cost_pool, config=_config(),
        )
        assert [r.owner_id for r in reports] == [COST_OWNER_B]
        assert reports[0].daily_spent_usd == pytest.approx(8.5)
        assert reports[0].threshold_band_active == 80.0
        overrides = await pool.fetch(
            "SELECT user_id FROM autonomy_overrides WHERE source = 'cost_enforcement'"
        )
        assert [r["user_id"] for r in overrides] == [COST_OWNER_B]

    def test_explicit_owner_list_takes_precedence_over_env(
        self, monkeypatch,
    ):
        monkeypatch.setenv("WEFT_DEFAULT_USER_ID", "env-default-owner")
        cfg = _config(owner_user_ids=[COST_OWNER_A])
        assert _resolve_configured_owner_ids(cfg) == [COST_OWNER_A]
        monkeypatch.delenv("WEFT_DEFAULT_USER_ID")
        assert _resolve_configured_owner_ids(
            _config(owner_user_ids=[])
        ) == []

    @pytest.mark.asyncio
    async def test_complete_cycle_on_restricted_role_with_two_configured_owners(
        self, pool, restricted_cost_pool,
    ):
        """Full _run_enforcement_cycle on the restricted (non-owner, RLS-
        enforced) role with two configured synthetic owners.

        Cycle 1: A ($8.50, 85%) crosses the 80% band -> own override +
        degradation fire; B ($1.00, 10%) gets only a posture state row.
        Cycle 2: idempotent — no new actions, same state row ids, override
        and fire counts unchanged.
        Cycle 3: update — B is pushed over the 80% band, so B fires its OWN
        override + degradation fire and B's state max updates 0 -> 80, while
        A's pass stays idempotent (no new override, max stays 80).
        """
        cfg = _config(owner_user_ids=[COST_OWNER_A, COST_OWNER_B])
        await _seed_cost(pool, COST_OWNER_A, 8.5, "weft-cost-c1a")
        await _seed_cost(pool, COST_OWNER_B, 1.0, "weft-cost-c1b")
        await _seed_policy(pool, COST_OWNER_A, "send_message")
        await _seed_policy(pool, COST_OWNER_B, "send_message")
        await _seed_deg_policy(pool, COST_OWNER_A, "a_kill_switch")
        await _seed_deg_policy(pool, COST_OWNER_B, "b_kill_switch")

        # --- Cycle 1: firing -------------------------------------------------
        reports = await _run_enforcement_cycle(restricted_cost_pool, config=cfg)
        by_owner = {r.owner_id: r for r in reports}
        assert set(by_owner) == {COST_OWNER_A, COST_OWNER_B}
        assert by_owner[COST_OWNER_A].daily_spent_usd == pytest.approx(8.5)
        assert by_owner[COST_OWNER_A].threshold_band_active == 80.0
        assert by_owner[COST_OWNER_B].daily_spent_usd == pytest.approx(1.0)
        assert by_owner[COST_OWNER_B].threshold_band_active is None
        assert by_owner[COST_OWNER_B].actions == []

        # overrides: exactly one, owned by A (state/override isolation)
        overrides = await pool.fetch(
            "SELECT user_id FROM autonomy_overrides WHERE source = 'cost_enforcement' "
            "ORDER BY created_at"
        )
        assert [r["user_id"] for r in overrides] == [COST_OWNER_A]
        # state rows: one per owner with per-owner max (isolation + posture)
        state = await pool.fetch(
            "SELECT user_id, id, max_threshold_fired_pct FROM cost_enforcement_state"
        )
        state_by_owner = {r["user_id"]: r for r in state}
        assert set(state_by_owner) == {COST_OWNER_A, COST_OWNER_B}
        assert state_by_owner[COST_OWNER_A]["max_threshold_fired_pct"] == 80.0
        assert state_by_owner[COST_OWNER_B]["max_threshold_fired_pct"] == 0.0
        # degradation downstream effects fire per owner only
        deg = await pool.fetch(
            "SELECT user_id, fire_count FROM degradation_policies ORDER BY user_id"
        )
        deg_by_owner = {r["user_id"]: r["fire_count"] for r in deg}
        assert deg_by_owner[COST_OWNER_A] >= 1  # A crossed the band
        assert deg_by_owner[COST_OWNER_B] == 0  # B below all bands

        # --- Cycle 2: idempotent ---------------------------------------------
        reports2 = await _run_enforcement_cycle(restricted_cost_pool, config=cfg)
        by_owner2 = {r.owner_id: r for r in reports2}
        assert by_owner2[COST_OWNER_A].actions == []
        assert by_owner2[COST_OWNER_B].actions == []
        assert by_owner2[COST_OWNER_A].state_row_id == by_owner[COST_OWNER_A].state_row_id
        assert by_owner2[COST_OWNER_B].state_row_id == by_owner[COST_OWNER_B].state_row_id
        overrides2 = await pool.fetch(
            "SELECT user_id FROM autonomy_overrides WHERE source = 'cost_enforcement'"
        )
        assert [r["user_id"] for r in overrides2] == [COST_OWNER_A]
        deg2 = await pool.fetch(
            "SELECT user_id, fire_count FROM degradation_policies ORDER BY user_id"
        )
        deg_by_owner2 = {r["user_id"]: r["fire_count"] for r in deg2}
        assert deg_by_owner2[COST_OWNER_A] == deg_by_owner[COST_OWNER_A]
        assert deg_by_owner2[COST_OWNER_B] == 0

        # --- Cycle 3: update — B crosses the band ----------------------------
        await _seed_cost(pool, COST_OWNER_B, 8.0, "weft-cost-c3b")  # B now $9.00 (90%)
        reports3 = await _run_enforcement_cycle(restricted_cost_pool, config=cfg)
        by_owner3 = {r.owner_id: r for r in reports3}
        # A stays idempotent at the same band
        assert by_owner3[COST_OWNER_A].actions == []
        assert by_owner3[COST_OWNER_A].threshold_band_active == 80.0
        # B fires its own 80% band pass
        b_actions = by_owner3[COST_OWNER_B].actions
        assert by_owner3[COST_OWNER_B].daily_spent_usd == pytest.approx(9.0)
        assert by_owner3[COST_OWNER_B].threshold_band_active == 80.0
        assert any(
            a.action_type == "override_created" and a.target == "send_message"
            for a in b_actions
        )
        assert any(a.action_type == "degradation_fired" for a in b_actions)

        overrides3 = await pool.fetch(
            "SELECT user_id FROM autonomy_overrides WHERE source = 'cost_enforcement' "
            "ORDER BY created_at"
        )
        assert [r["user_id"] for r in overrides3] == [COST_OWNER_A, COST_OWNER_B]
        state3 = await pool.fetch(
            "SELECT user_id, max_threshold_fired_pct, last_pct_used "
            "FROM cost_enforcement_state"
        )
        state3_by_owner = {r["user_id"]: r for r in state3}
        assert state3_by_owner[COST_OWNER_A]["max_threshold_fired_pct"] == 80.0
        assert state3_by_owner[COST_OWNER_B]["max_threshold_fired_pct"] == 80.0  # updated
        assert state3_by_owner[COST_OWNER_B]["last_pct_used"] == pytest.approx(90.0)
        deg3 = await pool.fetch(
            "SELECT user_id, fire_count FROM degradation_policies ORDER BY user_id"
        )
        deg_by_owner3 = {r["user_id"]: r["fire_count"] for r in deg3}
        assert deg_by_owner3[COST_OWNER_A] == deg_by_owner[COST_OWNER_A]
        assert deg_by_owner3[COST_OWNER_B] >= 1  # B's own policy fired now

    @pytest.mark.asyncio
    async def test_per_owner_tick_uses_owner_total_not_mixed_total(
        self, pool, restricted_cost_pool,
    ):
        # A: $8.50 (85% of the $10 limit) crossed the 80% band; B: $1.00 (10%)
        # crossed nothing. A mixed total would read 95% and demote BOTH.
        await _seed_cost(pool, COST_OWNER_A, 8.5, "weft-cost-a2")
        await _seed_cost(pool, COST_OWNER_B, 1.0, "weft-cost-b2")
        await _seed_policy(pool, COST_OWNER_A, "send_message")
        await _seed_policy(pool, COST_OWNER_B, "send_message")

        report_a = await enforce_cost_thresholds(
            restricted_cost_pool, config=_config(), user_id=COST_OWNER_A,
        )
        assert report_a.owner_id == COST_OWNER_A
        assert report_a.daily_spent_usd == pytest.approx(8.5)
        assert report_a.threshold_band_active == 80.0
        a_overrides = [
            a for a in report_a.actions if a.action_type == "override_created"
        ]
        assert len(a_overrides) == 1
        assert a_overrides[0].target == "send_message"

        report_b = await enforce_cost_thresholds(
            restricted_cost_pool, config=_config(), user_id=COST_OWNER_B,
        )
        assert report_b.owner_id == COST_OWNER_B
        assert report_b.daily_spent_usd == pytest.approx(1.0)
        assert report_b.threshold_band_active is None
        assert report_b.actions == []

    @pytest.mark.asyncio
    async def test_overrides_and_state_rows_stay_owner_isolated(
        self, pool, restricted_cost_pool,
    ):
        await _seed_cost(pool, COST_OWNER_A, 8.5, "weft-cost-a3")
        await _seed_cost(pool, COST_OWNER_B, 1.0, "weft-cost-b3")
        await _seed_policy(pool, COST_OWNER_A, "send_message")
        await _seed_policy(pool, COST_OWNER_B, "send_message")

        first_a = await enforce_cost_thresholds(
            restricted_cost_pool, config=_config(), user_id=COST_OWNER_A,
        )
        await enforce_cost_thresholds(
            restricted_cost_pool, config=_config(), user_id=COST_OWNER_B,
        )
        second_a = await enforce_cost_thresholds(
            restricted_cost_pool, config=_config(), user_id=COST_OWNER_A,
        )

        # Every enforcement override belongs to owner A; none to B.
        rows = await pool.fetch(
            "SELECT user_id, action FROM autonomy_overrides "
            "WHERE source = 'cost_enforcement'"
        )
        assert len(rows) == 1
        assert rows[0]["user_id"] == COST_OWNER_A
        assert rows[0]["action"] == "send_message"

        # One state row per owner for today — separate idempotency anchors.
        state_rows = await pool.fetch(
            "SELECT user_id, max_threshold_fired_pct FROM cost_enforcement_state"
        )
        by_owner = {r["user_id"]: r["max_threshold_fired_pct"] for r in state_rows}
        assert by_owner == {COST_OWNER_A: 80.0, COST_OWNER_B: 0.0}

        # Per-owner idempotency: A's second tick reuses A's state row and
        # fires nothing new; B's row is untouched.
        assert second_a.state_row_id == first_a.state_row_id
        assert second_a.actions == []

    @pytest.mark.asyncio
    async def test_explicit_predicates_isolate_when_rls_bypassed(self, pool):
        # The superuser pool stands in for a scheduler role that OWNS the
        # tables (RLS silently bypassed — the issue's dangerous branch).
        # Explicit owner predicates must still carry the tenant boundary.
        await _seed_cost(pool, COST_OWNER_A, 8.5, "weft-cost-a4")
        await _seed_cost(pool, COST_OWNER_B, 1.0, "weft-cost-b4")
        await _seed_policy(pool, COST_OWNER_A, "send_message")
        await _seed_policy(pool, COST_OWNER_B, "send_message")
        await _seed_deg_policy(pool, COST_OWNER_A, "a_kill_switch")
        await _seed_deg_policy(pool, COST_OWNER_B, "b_kill_switch")

        report_a = await enforce_cost_thresholds(
            pool, config=_config(), user_id=COST_OWNER_A,
        )
        assert report_a.daily_spent_usd == pytest.approx(8.5)
        assert report_a.threshold_band_active == 80.0

        report_b = await enforce_cost_thresholds(
            pool, config=_config(), user_id=COST_OWNER_B,
        )
        assert report_b.daily_spent_usd == pytest.approx(1.0)
        assert report_b.actions == []

        overrides = await pool.fetch(
            "SELECT user_id FROM autonomy_overrides WHERE source = 'cost_enforcement'"
        )
        assert [r["user_id"] for r in overrides] == [COST_OWNER_A]

        # Degradation fire counts never cross: A's 85% tick fires ONLY A's
        # policy even though B's cost_breach condition matches A's spend
        # and RLS is bypassed.
        a_fires = [
            a.target for a in report_a.actions
            if a.action_type == "degradation_fired"
        ]
        assert set(a_fires) == {f"weft-deg-{COST_OWNER_A}-a_kill_switch"}
        deg = await pool.fetch(
            "SELECT user_id, fire_count FROM degradation_policies ORDER BY user_id"
        )
        deg_by_owner = {r["user_id"]: r["fire_count"] for r in deg}
        assert deg_by_owner[COST_OWNER_A] >= 1
        assert deg_by_owner[COST_OWNER_B] == 0

    @pytest.mark.asyncio
    async def test_degradation_fire_counts_never_cross_when_rls_bypassed(self, pool):
        # Direct probe on the RLS-bypassing pool: update_degradation_state
        # and record_fire with an explicit owner read/fire ONLY that
        # owner's policies, so fire counts can never cross owners even
        # when the scheduler role owns the tables.
        a_id = f"weft-deg-{COST_OWNER_A}-direct"
        b_id = f"weft-deg-{COST_OWNER_B}-direct"
        await _seed_deg_policy(pool, COST_OWNER_A, "direct")
        await _seed_deg_policy(pool, COST_OWNER_B, "direct")

        # The eligible-read set per owner excludes the other owner's rows.
        a_view = {p.id for p in await get_active_policies(
            pool, user_id=COST_OWNER_A,
        )}
        b_view = {p.id for p in await get_active_policies(
            pool, user_id=COST_OWNER_B,
        )}
        assert a_id in a_view and b_id not in a_view
        assert b_id in b_view and a_id not in b_view

        # Owner A's evaluation fires exactly A's policy.
        triggered_a = await update_degradation_state(
            pool, metrics={"cost_pct_used": 99.0}, user_id=COST_OWNER_A,
        )
        assert [t["policy_id"] for t in triggered_a] == [a_id]

        # A hostile fire naming B's policy id with A's identity matches
        # zero rows — B's fire count stays untouched.
        assert await record_deg_fire(pool, b_id, user_id=COST_OWNER_A) is None

        # B's own evaluation fires exactly B's policy.
        triggered_b = await update_degradation_state(
            pool, metrics={"cost_pct_used": 99.0}, user_id=COST_OWNER_B,
        )
        assert [t["policy_id"] for t in triggered_b] == [b_id]

        counts = await pool.fetch(
            "SELECT user_id, fire_count FROM degradation_policies ORDER BY user_id"
        )
        assert {r["user_id"]: r["fire_count"] for r in counts} == {
            COST_OWNER_A: 1,
            COST_OWNER_B: 1,
        }

    @pytest.mark.asyncio
    async def test_cycle_fans_out_per_owner_on_bypassing_role(self, pool):
        # _run_enforcement_cycle on the RLS-bypassing scheduler pool with
        # both synthetic owners configured: each enforced against their own
        # total only.
        await _seed_cost(pool, COST_OWNER_A, 8.5, "weft-cost-a5")
        await _seed_cost(pool, COST_OWNER_B, 1.0, "weft-cost-b5")
        await _seed_policy(pool, COST_OWNER_A, "send_message")
        await _seed_policy(pool, COST_OWNER_B, "send_message")
        await _seed_deg_policy(pool, COST_OWNER_A, "a_kill_switch")
        await _seed_deg_policy(pool, COST_OWNER_B, "b_kill_switch")

        cfg = _config(owner_user_ids=[COST_OWNER_A, COST_OWNER_B])
        reports = await _run_enforcement_cycle(pool, config=cfg)
        by_owner = {r.owner_id: r for r in reports}
        assert set(by_owner) == {COST_OWNER_A, COST_OWNER_B}
        assert by_owner[COST_OWNER_A].threshold_band_active == 80.0
        assert by_owner[COST_OWNER_B].threshold_band_active is None

        # Fire counts never cross: A's pass fires ONLY A's policy (B's
        # cost_breach condition matches A's 85% spend, yet stays at 0)
        # and B's below-band pass fires nothing at all.
        a_targets = {
            a.target for a in by_owner[COST_OWNER_A].actions
            if a.action_type == "degradation_fired"
        }
        assert a_targets == {f"weft-deg-{COST_OWNER_A}-a_kill_switch"}
        assert not [
            a for a in by_owner[COST_OWNER_B].actions
            if a.action_type == "degradation_fired"
        ]
        deg = await pool.fetch(
            "SELECT user_id, fire_count FROM degradation_policies ORDER BY user_id"
        )
        deg_by_owner = {r["user_id"]: r["fire_count"] for r in deg}
        assert deg_by_owner[COST_OWNER_A] >= 1
        assert deg_by_owner[COST_OWNER_B] == 0

    @pytest.mark.asyncio
    async def test_cycle_failure_on_one_owner_does_not_block_the_other(
        self, pool, monkeypatch,
    ):
        # Alert isolation: an owner whose tick raises is logged and skipped;
        # the remaining owners still get their pass. Both owners cross the
        # 80% band so both ticks would create overrides if they ran.
        await _seed_cost(pool, COST_OWNER_A, 8.5, "weft-cost-a6")
        await _seed_cost(pool, COST_OWNER_B, 8.5, "weft-cost-b6")
        await _seed_policy(pool, COST_OWNER_B, "send_message")

        import weft.cost_enforcement as ce_module

        original = ce_module.enforce_cost_thresholds

        async def flaky_tick(pool, *, config, user_id=None, **kwargs):
            if user_id == COST_OWNER_A:
                raise RuntimeError("simulated per-owner failure")
            return await original(pool, config=config, user_id=user_id)

        monkeypatch.setattr(ce_module, "enforce_cost_thresholds", flaky_tick)

        cfg = _config(owner_user_ids=[COST_OWNER_A, COST_OWNER_B])
        reports = await _run_enforcement_cycle(pool, config=cfg)
        assert [r.owner_id for r in reports] == [COST_OWNER_B]
        assert reports[0].daily_spent_usd == pytest.approx(8.5)
        assert reports[0].threshold_band_active == 80.0

        # B's override was still created despite A's failure.
        overrides = await pool.fetch(
            "SELECT user_id FROM autonomy_overrides WHERE source = 'cost_enforcement'"
        )
        assert [r["user_id"] for r in overrides] == [COST_OWNER_B]

    @pytest.mark.asyncio
    async def test_configured_owner_without_spend_today_gets_posture_row_only(
        self, pool,
    ):
        # Configured owners are always ticked; an owner whose spend is
        # entirely from yesterday reads $0 today, crosses no band, fires
        # nothing, and gets only a posture state row.
        await _seed_cost(pool, COST_OWNER_A, 8.5, "weft-cost-a7")
        yesterday = datetime.now(timezone.utc) - timedelta(days=1)
        await pool.execute(
            """
            INSERT INTO cost_entries (id, entry_type, estimated_cost_usd,
                                      user_id, created_at)
            VALUES ('weft-cost-a7-old', 'session', 9.0, $1, $2)
            """,
            COST_OWNER_B,
            yesterday,
        )
        cfg = _config(owner_user_ids=[COST_OWNER_A, COST_OWNER_B])
        reports = await _run_enforcement_cycle(pool, config=cfg)
        by_owner = {r.owner_id: r for r in reports}
        assert set(by_owner) == {COST_OWNER_A, COST_OWNER_B}
        assert by_owner[COST_OWNER_A].threshold_band_active == 80.0
        assert by_owner[COST_OWNER_B].daily_spent_usd == pytest.approx(0.0)
        assert by_owner[COST_OWNER_B].threshold_band_active is None
        assert by_owner[COST_OWNER_B].actions == []
        state_rows = await pool.fetch(
            "SELECT user_id, max_threshold_fired_pct FROM cost_enforcement_state"
        )
        state_by_owner = {
            r["user_id"]: r["max_threshold_fired_pct"] for r in state_rows
        }
        assert state_by_owner == {COST_OWNER_A: 80.0, COST_OWNER_B: 0.0}
