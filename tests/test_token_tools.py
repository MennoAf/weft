"""Tests for `weft_token_issue / weft_token_list / weft_token_revoke`
(Phase 2.5 / L6 — MCP surface for credential management).

The tools are supervisor-only AND self-only (public review #12): a
supervisor caller acts on its own authenticated identity and its own
token rows only, and identity resolution fails closed on a missing or
system-sentinel identity. Every test below either runs in the default
supervisor mode, explicitly sets ``current_caller_mode`` to ``'agent'``
and asserts the supervisor gate refuses the call, or exercises the
self-only / fail-closed gates.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest

from weft.auth import current_caller_mode, current_user_id
from weft.cache import NullCache
from weft.config import WeftConfig
from weft.credentials import SYSTEM_SENTINEL_USER_ID
from weft.mcp.server import AppContext


class _FakeEmbedding:
    provider_name = "fake"
    dimensions = 768

    async def embed(self, text: str) -> list[float]:
        return [0.0] * 768

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 768 for _ in texts]


def _make_ctx(app: AppContext) -> MagicMock:
    ctx = MagicMock()
    ctx.request_context.lifespan_context = app
    ctx.list_roots = AsyncMock(return_value=[])
    return ctx


@contextmanager
def _as_caller_mode(mode: str):
    tok = current_caller_mode.set(mode)
    try:
        yield
    finally:
        current_caller_mode.reset(tok)


@contextmanager
def _as_user(user_id: str | None):
    """Act as *user_id* for the duration of the block (None = unset).

    ``None`` simulates an unset request identity. The token tools must
    refuse it even when an installation identity is configured."""
    tok = current_user_id.set(user_id)
    try:
        yield
    finally:
        current_user_id.reset(tok)


@pytest.fixture(autouse=True)
def caller_identity():
    """Pin the caller's identity to the user_id these tests operate on.

    The token tools are self-only (public review #12): ``user_id``
    arguments must match the authenticated caller. Setting
    ``current_user_id`` here simulates the middleware binding. Tests needing a
    different caller wrap themselves in ``_as_user(...)``; the
    contextvar token discipline nests safely."""
    tok = current_user_id.set("u-mcp")
    yield
    current_user_id.reset(tok)


@pytest.fixture
def app(pool):
    return AppContext(
        pool=pool,
        cache=NullCache(),
        embedding=_FakeEmbedding(),
        config=WeftConfig(),
    )


@pytest.fixture
def ctx(app):
    return _make_ctx(app)


# --- Issue ----------------------------------------------------------------


class TestIssue:
    async def test_supervisor_can_mint_supervisor_token(self, ctx):
        from weft.mcp.tools import weft_token_issue

        result = await weft_token_issue(
            ctx,
            user_id="u-mcp",
            caller_mode="supervisor",
            label="face-2026",
        )
        assert result["token"].startswith("weft-")
        assert len(result["token_hash"]) == 64
        assert result["user_id"] == "u-mcp"
        assert result["caller_mode"] == "supervisor"
        assert result["label"] == "face-2026"
        assert result["expires_at"] is None
        assert "warning" in result

    async def test_supervisor_can_mint_agent_token_with_expiry(self, ctx):
        from weft.mcp.tools import weft_token_issue

        result = await weft_token_issue(
            ctx,
            user_id="u-mcp",
            caller_mode="agent",
            label="wick-runtime",
            expires_in="7d",
        )
        assert result["caller_mode"] == "agent"
        assert result["expires_at"] is not None

    async def test_agent_caller_blocked(self, ctx):
        from weft.mcp.tools import weft_token_issue

        with _as_caller_mode("agent"):
            result = await weft_token_issue(
                ctx, user_id="u-mcp", caller_mode="supervisor",
            )
        assert "error" in result
        assert "supervisor-only" in result["error"]
        assert result["tool"] == "weft_token_issue"

    async def test_invalid_expires_in_returns_input_error(self, ctx):
        from weft.mcp.tools import weft_token_issue

        result = await weft_token_issue(
            ctx,
            user_id="u-mcp",
            caller_mode="supervisor",
            expires_in="forever",
        )
        assert result.get("error") == "Invalid input"
        assert result["tool"] == "weft_token_issue"

    async def test_invalid_caller_mode_returns_input_error(self, ctx):
        """credentials.issue_token raises ValueError on bad caller_mode —
        the tool wraps that into the standard input-error envelope so the
        client gets a structured response rather than an exception."""
        from weft.mcp.tools import weft_token_issue

        result = await weft_token_issue(
            ctx, user_id="u-mcp", caller_mode="root",  # type: ignore[arg-type]
        )
        assert result.get("error") == "Invalid input"


# --- List -----------------------------------------------------------------


class TestList:
    async def test_list_returns_issued_tokens_newest_first(self, ctx):
        from weft.mcp.tools import weft_token_issue, weft_token_list

        await weft_token_issue(
            ctx, user_id="u-mcp", caller_mode="supervisor", label="first",
        )
        await weft_token_issue(
            ctx, user_id="u-mcp", caller_mode="agent", label="second",
        )
        result = await weft_token_list(ctx, user_id="u-mcp")

        assert result["count"] == 2
        labels = [t["label"] for t in result["tokens"]]
        assert labels == ["second", "first"]
        statuses = {t["status"] for t in result["tokens"]}
        assert statuses == {"active"}
        # token_hash is full-length so it can be passed to revoke
        assert all(len(t["token_hash"]) == 64 for t in result["tokens"])

    async def test_list_default_excludes_revoked(self, ctx):
        from weft.mcp.tools import (
            weft_token_issue, weft_token_list, weft_token_revoke,
        )

        issued = await weft_token_issue(
            ctx, user_id="u-mcp", caller_mode="agent", label="ephemeral",
        )
        await weft_token_revoke(ctx, token_hash=issued["token_hash"])

        result = await weft_token_list(ctx, user_id="u-mcp")
        assert result["count"] == 0

    async def test_list_include_revoked_surfaces_revoked(self, ctx):
        from weft.mcp.tools import (
            weft_token_issue, weft_token_list, weft_token_revoke,
        )

        issued = await weft_token_issue(
            ctx, user_id="u-mcp", caller_mode="agent", label="ephemeral",
        )
        await weft_token_revoke(ctx, token_hash=issued["token_hash"])

        result = await weft_token_list(ctx, user_id="u-mcp", include_revoked=True)
        assert result["count"] == 1
        assert result["tokens"][0]["status"] == "revoked"
        assert result["tokens"][0]["revoked_at"] is not None

    async def test_list_empty_when_no_tokens(self, ctx):
        from weft.mcp.tools import weft_token_list

        result = await weft_token_list(ctx, user_id="u-mcp")
        assert result == {"count": 0, "tokens": []}

    async def test_agent_caller_blocked(self, ctx):
        from weft.mcp.tools import weft_token_list

        with _as_caller_mode("agent"):
            result = await weft_token_list(ctx, user_id="u-mcp")
        assert "error" in result
        assert "supervisor-only" in result["error"]


# --- Revoke ---------------------------------------------------------------


class TestRevoke:
    async def test_revoke_flips_status(self, ctx):
        from weft.mcp.tools import (
            weft_token_issue, weft_token_list, weft_token_revoke,
        )

        issued = await weft_token_issue(
            ctx, user_id="u-mcp", caller_mode="supervisor",
        )
        result = await weft_token_revoke(ctx, token_hash=issued["token_hash"])
        assert result == {
            "token_hash": issued["token_hash"],
            "revoked": True,
            "detail": "Token revoked.",
        }

        # Second revoke is a no-op (idempotent)
        again = await weft_token_revoke(ctx, token_hash=issued["token_hash"])
        assert again["revoked"] is False
        assert "already revoked" in again["detail"]

    async def test_revoke_unknown_hash_reports_no_match(self, ctx):
        from weft.mcp.tools import weft_token_revoke

        result = await weft_token_revoke(ctx, token_hash="0" * 64)
        assert result["revoked"] is False
        assert "No live token matched" in result["detail"]

    async def test_revoke_rejects_short_hash(self, ctx):
        from weft.mcp.tools import weft_token_revoke

        result = await weft_token_revoke(ctx, token_hash="abc123")
        assert result.get("error") == "Invalid input"
        assert "64-char" in result["detail"]

    async def test_agent_caller_blocked(self, ctx):
        from weft.mcp.tools import weft_token_revoke

        with _as_caller_mode("agent"):
            result = await weft_token_revoke(ctx, token_hash="0" * 64)
        assert "error" in result
        assert "supervisor-only" in result["error"]


# --- Cross-tool round-trip ------------------------------------------------


async def test_round_trip_issue_then_list_then_revoke(ctx):
    """The trip an operator actually takes: mint → see it in list →
    revoke by the listed hash → it disappears from the live list."""
    from weft.mcp.tools import (
        weft_token_issue, weft_token_list, weft_token_revoke,
    )

    with _as_user("u-roundtrip"):
        issued = await weft_token_issue(
            ctx, user_id="u-roundtrip", caller_mode="agent", label="wick-1",
        )

        listed = await weft_token_list(ctx, user_id="u-roundtrip")
        listed_hashes = [t["token_hash"] for t in listed["tokens"]]
        assert issued["token_hash"] in listed_hashes

        revoked = await weft_token_revoke(ctx, token_hash=issued["token_hash"])
        assert revoked["revoked"] is True

        after = await weft_token_list(ctx, user_id="u-roundtrip")
        assert after["count"] == 0


# --- Public review #12: supervisor self-only ------------------------------


class TestSelfOnlyEnforcement:
    """A supervisor caller manages its own identity and its own token
    rows only. ``weft_tokens`` has no RLS, so these application-layer
    gates are the whole defense — regressions here re-open cross-user
    credential minting, listing, and revocation."""

    async def test_issue_for_other_user_blocked_and_nothing_minted(self, ctx):
        from weft.mcp.tools import weft_token_issue

        result = await weft_token_issue(
            ctx, user_id="u-victim", caller_mode="agent",
        )
        assert result["tool"] == "weft_token_issue"
        assert "self-only" in result["error"]
        assert "own" in result["error"]

        # Nothing landed under the foreign identity — the gate fires
        # before any row is written.
        app: AppContext = ctx.request_context.lifespan_context
        rows = await app.pool.fetch(
            "SELECT 1 FROM weft_tokens WHERE user_id = 'u-victim'"
        )
        assert rows == []

    async def test_issue_for_own_user_still_works(self, ctx):
        """The self-only gate must not lock the legitimate path: the
        fixture pins the caller to 'u-mcp', and issuing for 'u-mcp'
        succeeds."""
        from weft.mcp.tools import weft_token_issue

        result = await weft_token_issue(
            ctx, user_id="u-mcp", caller_mode="agent", label="self",
        )
        assert result["token"].startswith("weft-")
        assert result["user_id"] == "u-mcp"

    async def test_list_for_other_user_blocked(self, ctx):
        from weft.mcp.tools import weft_token_issue, weft_token_list

        # Another user's token exists in the table (minted by its owner).
        with _as_user("u-victim"):
            await weft_token_issue(
                ctx, user_id="u-victim", caller_mode="agent", label="secret",
            )

        result = await weft_token_list(ctx, user_id="u-victim")
        assert result["tool"] == "weft_token_list"
        assert "self-only" in result["error"]

    async def test_revoke_of_foreign_token_refused_and_row_survives(self, ctx):
        """Owner B's token can't be revoked by caller A — and the refusal
        is indistinguishable from an unknown hash (probe-resistance)."""
        from weft.credentials import lookup_token
        from weft.mcp.tools import weft_token_issue, weft_token_revoke

        with _as_user("u-victim"):
            issued = await weft_token_issue(
                ctx, user_id="u-victim", caller_mode="agent", label="theirs",
            )

        # Caller is u-mcp (fixture default) — foreign-owned hash.
        result = await weft_token_revoke(ctx, token_hash=issued["token_hash"])
        assert result["revoked"] is False

        # The row is still live and resolvable for its real owner.
        app: AppContext = ctx.request_context.lifespan_context
        found = await lookup_token(app.pool, issued["token"])
        assert found is not None
        assert found.user_id == "u-victim"

        # Same response as an unknown hash — no ownership oracle.
        unknown = await weft_token_revoke(ctx, token_hash="1" * 64)
        assert unknown["revoked"] is False
        assert unknown["detail"] == result["detail"]


# --- Public review #12: fail-closed identity ------------------------------


class TestFailClosedIdentity:
    """Missing/blank identities and the RLS system sentinel are refused
    before any row is touched — the tools never act under an unusable
    owner on a table with no RLS."""

    async def test_none_identity_blocks_issue_and_list(self, ctx, monkeypatch):
        from weft.mcp.tools import weft_token_issue, weft_token_list

        monkeypatch.setenv("WEFT_USER_ID", "u-mcp")
        with _as_user(None):
            issue = await weft_token_issue(ctx, user_id="u-mcp", caller_mode="agent")
            listing = await weft_token_list(ctx, user_id="u-mcp")
        for result in (issue, listing):
            assert result["tool"] in ("weft_token_issue", "weft_token_list")
            assert "could not resolve" in result["error"]
            assert "fail closed" in result["error"]

    async def test_blank_identity_blocks_revoke(self, ctx):
        from weft.mcp.tools import weft_token_revoke

        with _as_user(""):
            result = await weft_token_revoke(ctx, token_hash="2" * 64)
        assert result["tool"] == "weft_token_revoke"
        assert "could not resolve" in result["error"]
        assert "error" in result  # refusal envelope, not a success shape

    async def test_sentinel_identity_blocks_all_three_tools(self, ctx):
        from weft.mcp.tools import (
            weft_token_issue, weft_token_list, weft_token_revoke,
        )

        with _as_user(SYSTEM_SENTINEL_USER_ID):
            issue = await weft_token_issue(
                ctx, user_id=SYSTEM_SENTINEL_USER_ID, caller_mode="agent",
            )
            listing = await weft_token_list(ctx, user_id=SYSTEM_SENTINEL_USER_ID)
            revoke = await weft_token_revoke(ctx, token_hash="3" * 64)

        for result, tool in (
            (issue, "weft_token_issue"),
            (listing, "weft_token_list"),
            (revoke, "weft_token_revoke"),
        ):
            assert result["tool"] == tool
            assert "could not resolve" in result["error"]

    async def test_sentinel_identity_beats_self_only_match(self, ctx):
        """Fail-closed takes precedence: even a user_id argument that
        equals the caller's (sentinel) identity is refused, so the
        sentinel can never become a token owner via MCP."""
        from weft.mcp.tools import weft_token_issue

        with _as_user(SYSTEM_SENTINEL_USER_ID):
            result = await weft_token_issue(
                ctx, user_id=SYSTEM_SENTINEL_USER_ID, caller_mode="agent",
            )
        assert result["tool"] == "weft_token_issue"
        assert "could not resolve" in result["error"]

        app: AppContext = ctx.request_context.lifespan_context
        rows = await app.pool.fetch(
            "SELECT 1 FROM weft_tokens WHERE user_id = $1",
            SYSTEM_SENTINEL_USER_ID,
        )
        assert rows == []

    async def test_missing_request_identity_ignores_sentinel_env(self, ctx, monkeypatch):
        """An environment value cannot supply a missing request identity."""
        from weft.mcp.tools import weft_token_issue

        monkeypatch.setenv("WEFT_USER_ID", SYSTEM_SENTINEL_USER_ID)
        with _as_user(None):  # unset the middleware-level identity
            result = await weft_token_issue(
                ctx, user_id=SYSTEM_SENTINEL_USER_ID, caller_mode="agent",
            )
        assert result["tool"] == "weft_token_issue"
        assert "could not resolve" in result["error"]

    async def test_agent_gate_still_fires_before_identity_gate(
        self, ctx,
    ):
        """Agent callers are refused even when the request identity is missing."""
        from weft.mcp.tools import weft_token_issue

        with _as_user(None), _as_caller_mode("agent"):
            result = await weft_token_issue(
                ctx, user_id="u-mcp", caller_mode="supervisor",
            )
        assert "supervisor-only" in result["error"]
