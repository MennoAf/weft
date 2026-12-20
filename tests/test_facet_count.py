"""Regression tests for weft issue #16 — total_matches computed under a
different project scope than facet-boost face-mode results.

weft_recall must count under the same scope the search ran under:
- face mode counts under the facet-boost scope (no hard project wall), so
  cross-project beliefs that can appear in the results are counted;
- code/all modes keep the hard project wall (strict scope);
- user, source, and review filters keep applying to the count so
  total_matches cannot contradict the returned page.

Real PostgreSQL via the shared testcontainers ``pool`` fixture (skips when
Docker is unavailable). Embeddings are one constant vector, so cosine
similarity is 1.0 between every pair of rows: every seeded memory matches
at threshold 0.0, which makes the match universe exactly the seeded corpus
and the count assertions exact.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock

from tests.conftest import DEFAULT_TEST_USER_ID
from tests.test_mcp_tools import FakeEmbeddingProvider, _make_ctx

from weft.cache import NullCache
from weft.config import WeftConfig
from weft.mcp.server import AppContext
from weft.mcp.tools import ProjectResolution, weft_recall
from weft.models import MemoryCreate, MemorySource, MemoryType
from weft.store import count_by_vector, search_by_vector, store_memory

# Constant vector -> distance 0.0 between any two rows -> every seeded
# memory is above threshold 0.0 and the match universe is exact.
EMBEDDING = [0.1] * 768

CURRENT_PROJECT = "project-a"
OTHER_USER_ID = "facet-count-other-user"


def _app(pool) -> AppContext:
    """AppContext wired to the real DB pool + deterministic fake embeddings."""
    return AppContext(
        pool=pool,
        cache=NullCache(),
        embedding=FakeEmbeddingProvider(),
        config=WeftConfig(),
    )


def _pin_scope(monkeypatch) -> None:
    """Pin the resolved project scope deterministically (no cwd/roots drift)."""
    monkeypatch.setattr(
        "weft.mcp.tools._resolve_project_scope",
        AsyncMock(return_value=ProjectResolution(CURRENT_PROJECT, "configured")),
    )


async def _seed_cross_project_corpus(pool) -> dict[str, str]:
    """Seed the issue-#16 shape: rows in the current project, a cross-project
    belief whose facets include the current project, and an unrelated
    project's row. All rows are owned by the default test user."""
    specs = [
        ("a1", {"project_id": CURRENT_PROJECT}),
        ("a2", {"project_id": CURRENT_PROJECT}),
        (
            "shared",
            {
                "project_id": "project-b",
                "project_facets": [CURRENT_PROJECT, "project-b"],
            },
        ),
        ("stray", {"project_id": "project-c", "project_facets": ["project-c"]}),
    ]
    ids: dict[str, str] = {}
    for key, kwargs in specs:
        memory = await store_memory(
            pool,
            MemoryCreate(type=MemoryType.fact, content=f"facet count corpus {key}", **kwargs),
            embedding=EMBEDDING,
        )
        ids[key] = memory.id
    return ids


# ---------------------------------------------------------------------------
# weft_recall face mode: total_matches must cover the facet-boost scope
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["semantic", "hybrid"])
async def test_face_recall_counts_cross_project_facet_scope(mode, pool, monkeypatch):
    """Face mode surfaces cross-project facet beliefs, so total_matches must
    count the same facet-boost universe — not the hard-walled subset.

    Before the fix the count ran under the project wall (2 of 4 rows), which
    equaled the page size and suppressed total_matches/showing entirely even
    though cross-project beliefs were visible in the result universe.
    """
    ids = await _seed_cross_project_corpus(pool)
    _pin_scope(monkeypatch)
    ctx = _make_ctx(_app(pool))

    result = await weft_recall(
        ctx,
        query="facet count probe",
        mode=mode,
        retrieval_mode="face",
        limit=2,
        threshold=0.0,
        user_id=DEFAULT_TEST_USER_ID,
        tier="belief",
    )

    # Limited page: 2 of the 4 seeded rows.
    assert result["count"] == 2
    assert len(result["results"]) == 2
    assert {r["id"] for r in result["results"]} <= set(ids.values())
    # The count covers the full facet-boost universe: both project-a rows,
    # the project-b shared belief, and the project-c row (face mode has no
    # wall — all projects are in scope, facet overlap only boosts rank).
    assert result["total_matches"] == 4
    assert result["showing"] == "Showing 2 of 4 matches"


@pytest.mark.parametrize("retrieval_mode", ["code", "all"])
async def test_strict_modes_keep_hard_wall_in_count(retrieval_mode, pool, monkeypatch):
    """Catalog modes must keep the strict scope: the count stays under the
    hard project wall and does not leak into the facet-boost universe."""
    await _seed_cross_project_corpus(pool)
    _pin_scope(monkeypatch)
    ctx = _make_ctx(_app(pool))

    result = await weft_recall(
        ctx,
        query="facet count probe",
        mode="semantic",
        retrieval_mode=retrieval_mode,
        limit=1,
        threshold=0.0,
        user_id=DEFAULT_TEST_USER_ID,
        tier="belief",
    )

    # Strict scope: only the two project-a rows are in the universe.
    assert result["count"] == 1
    assert result["total_matches"] == 2
    assert result["showing"] == "Showing 1 of 2 matches"


# ---------------------------------------------------------------------------
# count_by_vector: mirrors search_by_vector's filter set
# ---------------------------------------------------------------------------


async def test_count_by_vector_mirrors_search_filters(pool):
    """With the face scope, count_by_vector counts exactly the universe
    search_by_vector draws from: the facet-boost scope drops the wall while
    user, source, and review filters keep applying."""
    from weft.auth import current_user_id
    from weft.db.connection import acquire

    own = await store_memory(
        pool,
        MemoryCreate(type=MemoryType.fact, content="fc own", project_id=CURRENT_PROJECT),
        embedding=EMBEDDING,
    )
    glob = await store_memory(
        pool,
        MemoryCreate(type=MemoryType.fact, content="fc global"),
        embedding=EMBEDDING,
    )
    shared = await store_memory(
        pool,
        MemoryCreate(
            type=MemoryType.fact,
            content="fc shared",
            project_id="project-b",
            project_facets=[CURRENT_PROJECT],
        ),
        embedding=EMBEDDING,
    )
    code_row = await store_memory(
        pool,
        MemoryCreate(
            type=MemoryType.fact,
            content="fc code source",
            project_id=CURRENT_PROJECT,
            source=MemorySource.code,
        ),
        embedding=EMBEDDING,
    )
    quarantined = await store_memory(
        pool,
        MemoryCreate(type=MemoryType.fact, content="fc quarantined", project_id=CURRENT_PROJECT),
        embedding=EMBEDDING,
    )
    await pool.execute(
        "UPDATE memories SET review_status = 'pending_review' WHERE id = $1",
        quarantined.id,
    )
    foreign_token = current_user_id.set(OTHER_USER_ID)
    try:
        async with acquire(pool):
            foreign = await store_memory(
                pool,
                MemoryCreate(
                    type=MemoryType.fact,
                    content="fc foreign",
                    project_id="project-b",
                    project_facets=[CURRENT_PROJECT],
                ),
                embedding=EMBEDDING,
            )
    finally:
        current_user_id.reset(foreign_token)

    # Face scope: wall dropped, user + review filters still apply. Counts
    # own + global + shared + code_row; the quarantined row (review filter)
    # and the other user's row (user filter) stay out.
    total = await count_by_vector(
        pool, EMBEDDING, threshold=0.0,
        facet_boost_project_id=CURRENT_PROJECT, user_id=DEFAULT_TEST_USER_ID,
    )
    assert total == 4

    # The source filter composes on top of the facet scope.
    total_conversation = await count_by_vector(
        pool, EMBEDDING, threshold=0.0,
        facet_boost_project_id=CURRENT_PROJECT, user_id=DEFAULT_TEST_USER_ID,
        sources=["conversation"],
    )
    assert total_conversation == 3

    # Parity: the count equals the search universe with the limit removed.
    seen = await search_by_vector(
        pool, EMBEDDING, limit=10, threshold=0.0,
        facet_boost_project_id=CURRENT_PROJECT, user_id=DEFAULT_TEST_USER_ID,
        sources=["conversation"],
    )
    assert {r.memory.id for r in seen} == {own.id, glob.id, shared.id}

    # Strict scope: the wall keeps cross-project rows out of the universe.
    strict = await count_by_vector(
        pool, EMBEDDING, threshold=0.0,
        project_id=CURRENT_PROJECT, user_id=DEFAULT_TEST_USER_ID,
        sources=["conversation"],
    )
    assert strict == 2

    # A different caller counts only their own universe.
    foreign_total = await count_by_vector(
        pool, EMBEDDING, threshold=0.0,
        facet_boost_project_id=CURRENT_PROJECT, user_id=OTHER_USER_ID,
    )
    assert foreign_total == 1
