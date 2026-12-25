"""Exercise the MCP create/append pairing with production-style RLS."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.test_rls_pentest import USER_A, restricted_pool  # noqa: F401
from weft.auth import current_user_id
from weft.cache import NullCache
from weft.config import WeftConfig
from weft.db.connection import acquire, get_db
from weft.mcp.server import AppContext
from weft.mcp.tools import weft_episode_create, weft_turn_append


@pytest.mark.asyncio
async def test_append_reuses_rls_scoped_connection(restricted_pool):
    ctx = MagicMock()
    ctx.list_roots = AsyncMock(return_value=[])
    ctx.request_context.lifespan_context = AppContext(
        pool=restricted_pool, cache=NullCache(), embedding=None, config=WeftConfig()
    )
    token = current_user_id.set(USER_A)
    try:
        episode = await weft_episode_create(ctx, title="Scoped append", project_id="repro")
        assert "error" not in episode, episode
        episode_id = episode["id"]
        assert await restricted_pool.fetchval(
            "SELECT id FROM episodes WHERE id = $1", episode_id
        ) is None

        for index, role in enumerate(("user", "assistant")):
            turn = await weft_turn_append(ctx, episode_id, role, f"Turn {index}")
            assert "error" not in turn, turn
            assert turn["episode_id"] == episode_id
            assert turn["turn_index"] == index

        async with acquire(restricted_pool):
            turns = await get_db(restricted_pool).fetch(
                "SELECT user_id, turn_index FROM episode_turns "
                "WHERE episode_id = $1 ORDER BY turn_index", episode_id
            )
        assert [(str(row["user_id"]), row["turn_index"]) for row in turns] == [
            (USER_A, 0), (USER_A, 1)
        ]
    finally:
        current_user_id.reset(token)
