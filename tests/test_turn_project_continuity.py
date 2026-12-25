"""Connector continuity across source sessions, projects, and callers."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.test_rls_pentest import USER_A, USER_B, restricted_pool  # noqa: F401
from weft.auth import current_user_id
from weft.cache import NullCache
from weft.config import WeftConfig
from weft.mcp.server import AppContext
from weft.mcp.tools import weft_episode_reconcile, weft_turn_append, weft_turn_list


@pytest.mark.asyncio
async def test_source_sessions_and_replays_stay_isolated(restricted_pool):
    ctx = MagicMock()
    embedding = MagicMock()
    embedding.embed = AsyncMock(return_value=None)
    ctx.request_context.lifespan_context = AppContext(
        pool=restricted_pool, cache=NullCache(), embedding=embedding, config=WeftConfig(),
    )
    token = current_user_id.set(USER_A)
    try:
        results = await asyncio.gather(*[
            weft_episode_reconcile(ctx, "project-a", "discord:thread-1") for _ in range(2)
        ])
        assert sorted(result["created"] for result in results) == [False, True]
        primary = results[0]["episode_id"]
        assert results[1]["episode_id"] == primary
        repeat = await weft_episode_reconcile(ctx, "project-a", "discord:thread-1")
        assert repeat == {**results[0], "created": False}
        secondary = await weft_episode_reconcile(ctx, "project-a", "discord:thread-2")
        sibling = await weft_episode_reconcile(ctx, "project-b", "discord:thread-1")
        scopes = [("project-a", primary), ("project-a", secondary["episode_id"]),
                  ("project-b", sibling["episode_id"])]
        assert len({episode_id for _, episode_id in scopes}) == 3
        turn_ids = set()
        for index, (project_id, episode_id) in enumerate(scopes):
            args = (ctx, episode_id, "user", f"unique turn {index}")
            options = dict(project_id=project_id, event_id="same-event-id")
            first, retry = await asyncio.gather(
                weft_turn_append(*args, **options), weft_turn_append(*args, **options),
            )
            assert sorted([first["deduplicated"], retry["deduplicated"]]) == [False, True]
            assert first["turn_id"] == retry["turn_id"]
            turn_ids.add(first["turn_id"])
            page = await weft_turn_list(ctx, project_id, episode_id)
            assert [row["content"] for row in page["turns"]] == [f"unique turn {index}"]
            assert page["turns"][0]["turn_id"] == first["turn_id"]
        assert len(turn_ids) == 3
        wrong_project = await weft_turn_list(ctx, "project-b", primary)
        assert wrong_project["error"]["code"] == "scope_mismatch"
    finally:
        current_user_id.reset(token)

    token = current_user_id.set(USER_B)
    try:
        other = await weft_episode_reconcile(ctx, "project-a", "discord:thread-1")
        assert other["created"] is True
        assert other["episode_id"] != primary
        invisible = await weft_turn_list(ctx, "project-a", primary)
        assert invisible["error"]["code"] == "unknown_episode"
        append = await weft_turn_append(ctx, primary, "user", "invisible", project_id="project-a")
        assert append["error"] == "Invalid input"
    finally:
        current_user_id.reset(token)
