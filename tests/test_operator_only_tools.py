"""Operator-only tool gate — regression tests for the issue #25 fix.

GitHub issue #25: agent-gating was per-handler and covered only the
``weft_token_*`` tools, quarantine approve/reject, and health-telemetry
detail. Every other control-plane write (autonomy tiers, calibration,
degradation policies, alerts, trigger lifecycle, workspace membership)
was callable by an agent-mode caller.

The fix adds a shared operator-only gate (``_operator_gate`` /
``is_operator_only_tool`` in ``weft.mcp.tools``) enforced in each handler
body BEFORE the first side effect, and honored by the delegating surface
``weft_board_act`` whose allowlist dispatches store-layer writes directly.

These tests are deliberately DB-free:

* The refusal path (agent mode) returns before any pool access, so a
  ``pool=None`` AppContext is safe there.
* The allowed path (supervisor mode) patches ``acquire`` and the
  store-layer function each handler imports at call time, so no database
  is needed to prove the gate does not block supervisors and the write
  still reaches its store function.
"""

from __future__ import annotations

from contextlib import ExitStack, asynccontextmanager, contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from weft.auth import current_caller_mode, current_user_id
from weft.cache import NullCache
from weft.config import WeftConfig
from weft.mcp.server import AppContext


class _FakeEmbedding:
    provider_name = "fake"
    dimensions = 768

    async def embed(self, text: str) -> list[float]:
        return [0.0] * 768

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 768 for _ in texts]


def _to_dict_mock() -> MagicMock:
    """Store-layer model stand-in whose ``to_dict`` yields a plain dict."""
    model = MagicMock()
    model.to_dict.return_value = {"fake": True}
    return model


@contextmanager
def _as_caller_mode(mode: str):
    tok = current_caller_mode.set(mode)
    try:
        yield
    finally:
        current_caller_mode.reset(tok)


@contextmanager
def _as_user(user_id: str):
    tok = current_user_id.set(user_id)
    try:
        yield
    finally:
        current_user_id.reset(tok)


@asynccontextmanager
async def _fake_acquire(pool):
    yield MagicMock()


def _make_ctx() -> MagicMock:
    app = AppContext(
        pool=None,  # refusal path must never touch the pool
        cache=NullCache(),
        embedding=_FakeEmbedding(),
        config=WeftConfig(),
    )
    ctx = MagicMock()
    ctx.request_context.lifespan_context = app
    ctx.list_roots = AsyncMock(return_value=[])
    return ctx


# The full operator-only write set. One entry per tool; the agent-refusal
# and supervisor-allowed tests run over exactly this list, so adding a
# tool to _OPERATOR_ONLY_TOOLS without tests fails the membership test,
# and a handler that loses its gate fails the refusal test here.
OPERATOR_ONLY_TOOL_CALLS = [
    ("weft_degradation_set", dict(name="pol", trigger_type="low_confidence", action="pause", condition={"threshold": 0.5})),
    ("weft_alert_create", dict(alert_type="follow_up", title="t", trigger_at="2026-01-01T00:00:00+00:00")),
    ("weft_alert_dismiss", dict(alert_id="weft-abc")),
    ("weft_alert_suppress", dict(alert_type="follow_up", dedup_key="k")),
    ("weft_alert_unsuppress", dict(alert_type="follow_up", dedup_key="k")),
    ("weft_autonomy_set", dict(action="deploy")),
    ("weft_autonomy_calibrate", dict(policy_id="weft-abc", new_tier="earned")),
    ("weft_calibrate", dict(action_category="deploy", action_description="d", outcome="approved")),
    ("weft_trigger_delete", dict(trigger_id="t1")),
    ("weft_trigger_fire", dict(trigger_id="t1")),
    ("weft_workspace_create", dict(name="ws")),
    ("weft_workspace_add_member", dict(workspace_id="w", user_id="u2")),
    ("weft_workspace_remove_member", dict(workspace_id="w", user_id="u2")),
]

# Store-layer function(s) each handler imports at call time, per tool.
# Patched in supervisor-mode tests so no database is required.
_STORE_PATCH_TARGETS = {
    "weft_degradation_set": ["weft.degradation.create_policy"],
    "weft_alert_create": ["weft.alerts.create_alert"],
    "weft_alert_dismiss": ["weft.alerts.dismiss_alert"],
    "weft_alert_suppress": ["weft.alert_dedup.suppress"],
    "weft_alert_unsuppress": ["weft.alert_dedup.clear_suppression"],
    "weft_autonomy_set": ["weft.autonomy.create_policy"],
    "weft_autonomy_calibrate": [
        "weft.autonomy.update_policy_tier",
        "weft.autonomy.list_calibration_events",
    ],
    "weft_calibrate": [
        "weft.calibration.record_calibration",
        "weft.calibration.evaluate_tier_change",
    ],
    "weft_trigger_delete": ["weft.triggers.delete_trigger"],
    "weft_trigger_fire": ["weft.triggers.record_fire"],
    "weft_workspace_create": ["weft.workspaces.create_workspace"],
    "weft_workspace_add_member": ["weft.workspaces.add_member"],
    "weft_workspace_remove_member": ["weft.workspaces.remove_member"],
}

# Handlers that resolve a project scope before the store call; an explicit
# non-UUID project_id short-circuits that resolution without touching
# config or roots.
_NEEDS_PROJECT_ID = {
    "weft_degradation_set", "weft_alert_create",
    "weft_autonomy_set", "weft_calibrate",
}


def _store_mock(module_path: str) -> AsyncMock:
    """AsyncMock matching the store function's observed return shape."""
    if module_path == "weft.autonomy.list_calibration_events":
        return AsyncMock(return_value=[])
    returns_model = module_path in {
        "weft.alerts.create_alert",
        "weft.alert_dedup.suppress",
        "weft.autonomy.create_policy",
        "weft.autonomy.update_policy_tier",
        "weft.calibration.record_calibration",
        "weft.degradation.create_policy",
        "weft.triggers.record_fire",
        "weft.workspaces.create_workspace",
        "weft.workspaces.add_member",
    }
    if returns_model:
        return AsyncMock(return_value=_to_dict_mock())
    return AsyncMock(return_value=True)


# --- Structural: the operator-only set itself -------------------------------


class TestOperatorOnlySet:
    def test_set_matches_documented_surface(self):
        """The gate set is exactly the 13 documented operator-only writes.

        Mirrors docs/operator-permissions.md; a tool added to or removed
        from the set must update both together.
        """
        from weft.mcp.tools import _OPERATOR_ONLY_TOOLS

        expected = {name for name, _ in OPERATOR_ONLY_TOOL_CALLS}
        assert set(_OPERATOR_ONLY_TOOLS) == expected

    @pytest.mark.parametrize("tool", [
        "weft_recall", "weft_remember", "weft_prime", "weft_board",
        "weft_board_act", "weft_tracker_create", "weft_tracker_update",
        "weft_tracker_close", "weft_relate", "weft_forget",
        "weft_behavior_add", "weft_behavior_delete", "weft_trigger_create",
        "weft_alert_list", "weft_autonomy_list", "weft_autonomy_check",
        "weft_degradation_list", "weft_degradation_check",
        "weft_workspace_list", "weft_token_issue",
    ])
    def test_agent_surface_and_reads_stay_open(self, tool: str):
        """Allowed agent functions and read-only tools are NOT operator-only.

        ``weft_token_*`` keep their own supervisor gate; they must not be
        folded into this set (avoids touching the PR29 token-gate path).
        """
        from weft.mcp.tools import is_operator_only_tool

        assert not is_operator_only_tool(tool)


# --- Agent mode: every operator-only write is refused ------------------------


class TestAgentModeRefusals:
    @pytest.mark.parametrize(("tool_name", "kwargs"), OPERATOR_ONLY_TOOL_CALLS)
    async def test_agent_caller_blocked_before_side_effect(
        self, tool_name: str, kwargs: dict
    ):
        """Each operator-only tool refuses agent-mode callers.

        The refusal must be the authorization error with the tool named —
        not an input-validation error — proving the gate runs before
        validation and before any store call.
        """
        import weft.mcp.tools as tools_mod

        handler = getattr(tools_mod, tool_name)
        ctx = _make_ctx()
        with _as_caller_mode("agent"):
            result = await handler(ctx, **kwargs)

        assert "error" in result
        assert "operator-only" in result["error"]
        assert result["tool"] == tool_name

    async def test_gate_fires_before_input_validation(self):
        """Even with invalid arguments the authorization error wins.

        Degradation_set given a bogus trigger_type returns the operator-only
        refusal, not 'Invalid input' — authorization precedes everything
        else in the handler.
        """
        from weft.mcp.tools import weft_degradation_set

        ctx = _make_ctx()
        with _as_caller_mode("agent"):
            result = await weft_degradation_set(
                ctx, name="pol", trigger_type="bogus", action="bogus",
            )
        assert "operator-only" in result["error"]
        assert result.get("error") != "Invalid input"


# --- Supervisor mode: the same tools still work ------------------------------


class TestSupervisorModeAllowed:
    @pytest.mark.parametrize(("tool_name", "kwargs"), OPERATOR_ONLY_TOOL_CALLS)
    async def test_supervisor_reaches_store_write(
        self, tool_name: str, kwargs: dict
    ):
        """With everything else equal, a supervisor call reaches the store
        layer exactly once and gets no gate error.

        The store function is patched, so this proves the gate does not
        block supervisors without needing a database.
        """
        import weft.mcp.tools as tools_mod

        handler = getattr(tools_mod, tool_name)
        targets = _STORE_PATCH_TARGETS[tool_name]
        mocks = {target: _store_mock(target) for target in targets}
        extra_kwargs = (
            {"project_id": "proj-x"} if tool_name in _NEEDS_PROJECT_ID else {}
        )

        ctx = _make_ctx()
        with ExitStack() as stack:
            stack.enter_context(_as_user("u-op"))
            stack.enter_context(_as_caller_mode("supervisor"))
            stack.enter_context(patch("weft.mcp.tools.acquire", _fake_acquire))
            for target, mock in mocks.items():
                stack.enter_context(patch(target, mock))
            result = await handler(ctx, **kwargs, **extra_kwargs)

        for target, mock in mocks.items():
            assert mock.await_count == 1, f"store call not reached: {target}"
        assert "operator-only" not in str(result.get("error", ""))


# --- Delegation surface: weft_board_act --------------------------------------


class TestBoardActDelegation:
    """``weft_board_act`` dispatches store-layer writes straight through its
    allowlist (weft.board.ACT_ALLOWLIST), bypassing the direct handlers —
    so it must apply the operator gate itself for operator-only delegated
    tools, while tracker triage stays agent-allowed."""

    _ITEM_FIELDS = dict(
        item_id="alert:weft-abc",
        source="alert",
        kind="alert",
        urgency_at_surface="overdue",
        age_days_at_surface=1.0,
        verb="dismiss",
    )

    @pytest.mark.parametrize("tool", [
        "weft_alert_dismiss", "weft_trigger_delete", "weft_trigger_fire",
    ])
    async def test_agent_cannot_delegate_operator_only_tool(self, tool: str):
        from weft.mcp.tools import weft_board_act

        ctx = _make_ctx()
        with _as_caller_mode("agent"):
            result = await weft_board_act(
                ctx, tool=tool, args={}, **self._ITEM_FIELDS,
            )

        assert "operator-only" in result["error"]
        assert result["tool"] == "weft_board_act"
        assert result["delegated_tool"] == tool

    async def test_agent_can_still_triage_trackers(self):
        """The agent toolset is preserved: tracker triage through board_act
        is unaffected by the gate."""
        from weft.mcp.tools import weft_board_act

        act_mock = AsyncMock(return_value={"result": {"closed": True}})
        ctx = _make_ctx()
        with patch("weft.mcp.tools.acquire", _fake_acquire), \
                patch("weft.board.act", act_mock), \
                _as_caller_mode("agent"):
            result = await weft_board_act(
                ctx,
                tool="weft_tracker_close",
                args={"tracker_id": "tr-1"},
                item_id="tracker:tr-1",
                source="tracker",
                kind="task",
                urgency_at_surface="due_soon",
                age_days_at_surface=2.0,
                verb="close",
            )

        assert act_mock.await_count == 1
        assert act_mock.await_args.kwargs["tool"] == "weft_tracker_close"
        assert "error" not in result

    @pytest.mark.parametrize("tool", [
        "weft_alert_dismiss", "weft_trigger_delete", "weft_trigger_fire",
    ])
    async def test_supervisor_can_delegate_operator_only_tool(self, tool: str):
        from weft.mcp.tools import weft_board_act

        act_mock = AsyncMock(return_value={"result": {"dismissed": True}})
        ctx = _make_ctx()
        with patch("weft.mcp.tools.acquire", _fake_acquire), \
                patch("weft.board.act", act_mock), \
                _as_caller_mode("supervisor"):
            result = await weft_board_act(
                ctx, tool=tool, args={}, **self._ITEM_FIELDS,
            )

        assert act_mock.await_count == 1
        assert act_mock.await_args.kwargs["tool"] == tool
        assert "error" not in result
