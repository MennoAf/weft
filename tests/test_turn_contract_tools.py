"""Public MCP integration coverage for wick.weft.turn.contract.v1."""

import hashlib
from unittest.mock import AsyncMock

import pytest

from tests.test_turn_append_tool import _bind_caller_to_pool_owner, app, ctx  # noqa: F401
from weft.episodes import create_episode
from weft.mcp.tools import (
    weft_episode_reconcile, weft_turn_append, weft_turn_capability, weft_turn_list,
)
from weft.models import EpisodeCreate

pytestmark = pytest.mark.asyncio
VERSION = "wick.weft.turn.contract.v1"
PROJECT = "connector"


@pytest.fixture
async def episode_id(ctx):
    result = await weft_episode_reconcile(ctx, PROJECT, "discord:test:thread-1")
    assert result["created"] is True, result
    return result["episode_id"]


async def test_append_idempotency(ctx, pool, episode_id):
    params = dict(event_id="message-1", source_session_id="discord:test:thread-1", project_id=PROJECT)
    first = await weft_turn_append(ctx, episode_id, "user", "héllo", **params)
    replay = await weft_turn_append(ctx, episode_id, "user", "héllo", **params)
    assert first["turn_index"] == 0
    assert first["byte_length"] == 6
    assert first["digest"] == hashlib.sha256("héllo".encode()).hexdigest()
    assert first["event_id"] == "message-1"
    assert first["deduplicated"] is False
    assert replay == {**first, "deduplicated": True}
    for role, content, source in (
        ("user", "different", params["source_session_id"]),
        ("assistant", "héllo", params["source_session_id"]),
        ("user", "héllo", "different source"),
    ):
        conflict = await weft_turn_append(
            ctx, episode_id, role, content, **{**params, "source_session_id": source},
        )
        assert conflict["error"]["code"] == "payload_conflict"
    for index in (1, 2):
        legacy = await weft_turn_append(ctx, episode_id, "user", "without event")
        assert legacy["event_id"] is None
        assert legacy["deduplicated"] is False
        assert legacy["turn_index"] == index
    rows = await pool.fetch(
        "SELECT event_id FROM episode_turns WHERE episode_id = $1 ORDER BY turn_index", episode_id,
    )
    assert [row["event_id"] for row in rows] == ["message-1", None, None]


async def test_byte_limit_precedes_embedding_and_write(ctx, app, pool, episode_id, monkeypatch):
    monkeypatch.setenv("WEFT_TURN_MAX_CONTENT_BYTES", "5")
    embed = AsyncMock()
    monkeypatch.setattr(app.embedding, "embed", embed)
    result = await weft_turn_append(ctx, episode_id, "user", "ééé")
    assert result["error"]["code"] == "content_too_large"
    assert result["error"]["limit_bytes"] == 5
    assert result["error"]["actual_bytes"] == 6
    embed.assert_not_awaited()
    assert not await pool.fetchval("SELECT count(*) FROM episode_turns WHERE episode_id = $1", episode_id)


async def test_capability_handshake_and_live_caps(monkeypatch):
    monkeypatch.setenv("WEFT_TURN_MAX_CONTENT_BYTES", "0")
    monkeypatch.setenv("WEFT_TURN_MAX_PAGE_LIMIT", "bad")
    receipt = await weft_turn_capability(None, VERSION)
    assert receipt["contract_version"] == VERSION
    assert receipt["server_revision"].endswith("+migr79")
    assert receipt["max_content_bytes"] == 65536
    assert receipt["max_page_limit"] == 200
    assert receipt["max_content_characters"] is None
    assert receipt["max_request_body_bytes"] is None
    assert receipt["operations"] == ["episode_reconcile", "turn_append", "turn_list"]
    assert "UTF-8 bytes" in receipt["cap_units"]
    monkeypatch.setenv("WEFT_TURN_MAX_CONTENT_BYTES", "123")
    monkeypatch.setenv("WEFT_TURN_MAX_PAGE_LIMIT", "3")
    updated = await weft_turn_capability(None)
    assert (updated["max_content_bytes"], updated["max_page_limit"]) == (123, 3)
    assert (await weft_turn_capability(None, "other"))["error"]["code"] == "unknown_contract_version"


@pytest.mark.parametrize("legacy_project", [None, "", PROJECT])
async def test_snapshot_pages(ctx, pool, legacy_project):
    episode = await create_episode(pool, EpisodeCreate(title="Pagination", project_id=legacy_project))
    scope = legacy_project or "unscoped"
    original = [
        await weft_turn_append(ctx, episode.id, "user", str(index), event_id=f"event-{index}")
        for index in range(5)
    ]
    page = await weft_turn_list(ctx, scope, episode.id, limit=2)
    bound = page["snapshot_max_turn_index"]
    assert bound == 4
    assert page["next_after_turn_index"] == 1
    await weft_turn_append(ctx, episode.id, "assistant", "late arrival")
    turns = list(page["turns"])
    while page["next_after_turn_index"] is not None:
        page = await weft_turn_list(
            ctx, scope, episode.id, limit=2, after_turn_index=page["next_after_turn_index"],
            snapshot_max_turn_index=bound,
        )
        assert page["snapshot_max_turn_index"] == bound
        turns.extend(page["turns"])
    assert [turn["turn_index"] for turn in turns] == list(range(5))
    assert [turn["turn_id"] for turn in turns] == [turn["turn_id"] for turn in original]
    assert [turn["event_id"] for turn in turns] == [f"event-{index}" for index in range(5)]
    # Empty-string legacy rows use the sentinel, not an empty requested project.
    wrong_scope = "unscoped" if legacy_project == PROJECT else (legacy_project or "")
    assert (await weft_turn_list(ctx, wrong_scope, episode.id))["error"]["code"] == "scope_mismatch"


@pytest.mark.parametrize(("arg", "value", "code"), [
    ("limit", 0, "invalid_limit"), ("limit", 201, "invalid_limit"),
    ("limit", True, "invalid_limit"), ("after_turn_index", -1, "invalid_cursor"),
    ("after_turn_index", False, "invalid_cursor"), ("snapshot_max_turn_index", True, "invalid_cursor"),
    ("snapshot_max_turn_index", "1", "invalid_cursor"),
])
async def test_pagination_validation(arg, value, code, monkeypatch):
    monkeypatch.setenv("WEFT_TURN_MAX_PAGE_LIMIT", "200")
    result = await weft_turn_list(None, PROJECT, "unused", **{arg: value})
    assert result["error"]["code"] == code


async def test_mcp_pagination_rejects_values_before_coercion():
    from fastmcp import Client, FastMCP

    server = FastMCP("turn-pagination-validation")
    server.tool(weft_turn_list)
    async with Client(server) as client:
        for argument, expected in (
            ({"after_turn_index": True}, "invalid_cursor"),
            ({"snapshot_max_turn_index": "1"}, "invalid_cursor"),
            ({"limit": True}, "invalid_limit"),
        ):
            response = await client.call_tool(
                "weft_turn_list", {"project_id": PROJECT, "episode_id": "unused", **argument},
            )
            assert response.structured_content["error"]["code"] == expected


async def test_scope_and_reconcile_validation(ctx, episode_id):
    unknown = await weft_turn_list(ctx, PROJECT, "no-such-episode")
    assert unknown["error"]["code"] == "unknown_episode"
    for scope in ("wrong", "unscoped"):
        result = await weft_turn_list(ctx, scope, episode_id)
        assert result["error"]["code"] == "scope_mismatch"
    mismatch = await weft_turn_append(ctx, episode_id, "user", "wrong project", project_id="wrong")
    assert mismatch["error"]["code"] == "scope_mismatch"
    page = await weft_turn_list(ctx, PROJECT, episode_id)
    assert (page["turns"], page["snapshot_max_turn_index"]) == ([], 0)
    reserved = await weft_episode_reconcile(ctx, "unscoped", "discord:test:thread")
    assert reserved["error"] == "Invalid input"
    assert "reserved" in reserved["detail"]
    for source in ("  ", "x" * 501):
        assert (await weft_episode_reconcile(ctx, PROJECT, source))["error"] == "Invalid input"


class TestTurnListRedaction:
    async def test_default_raw_and_environment_override(self, ctx, pool, episode_id, monkeypatch):
        monkeypatch.delenv("WEFT_TURN_LIST_REDACT", raising=False)
        # Synthetic values exercising each independent matcher.
        content = (
            "token sk-" + "A1" * 13 + "\n"
            "postgresql://user:synthetic-password@localhost/db\n"
            "Bearer Z7Txb2Qj8dKV4PzLm0\n"
            'api_key="R5uX9wKs2Vq6pLm0"\n'
            "token=0123456789abcdef"
        )
        appended = await weft_turn_append(ctx, episode_id, "user", content)
        await weft_turn_append(ctx, episode_id, "assistant", "plain text")
        masked = await weft_turn_list(ctx, PROJECT, episode_id)
        assert masked["redaction_enabled"] is True
        assert masked["redacted_turn_count"] == 1
        text = masked["turns"][0]["content"]
        for tag in ("provider_token", "connection_string", "bearer_token", "keyword_entropy"):
            assert f"[REDACTED:{tag}]" in text
        assert "0123456789abcdef" in text
        assert masked["turns"][1]["content"] == "plain text"
        raw = await weft_turn_list(ctx, PROJECT, episode_id, redact=False)
        assert (raw["redaction_enabled"], raw["redacted_turn_count"]) == (False, 0)
        assert raw["turns"][0]["content"] == content
        monkeypatch.setenv("WEFT_TURN_LIST_REDACT", "off")
        assert await weft_turn_list(ctx, PROJECT, episode_id) == raw
        assert await weft_turn_list(ctx, PROJECT, episode_id, redact=True) == masked
        assert await pool.fetchval(
            "SELECT content FROM episode_turns WHERE id = $1", appended["turn_id"],
        ) == content
