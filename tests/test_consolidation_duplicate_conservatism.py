"""Regression tests for the conservative duplicate-archival policy (Weft #19).

The scheduled dedup pass used to archive either member of any pair above
the embedding-similarity threshold. #19 makes archival destructive only
for true duplicates:

- byte-identical content (no normalization) — near-duplicates carrying
  distinct dates, numbers, or qualifiers stay active;
- exactly equal visibility scope (project/agent/workspace; owner equality
  is enforced by the owner-filtered search and the write-time recheck);
- re-verified under row locks at write time, so a concurrent edit,
  archive, or delete between the scan snapshot and the write aborts the
  merge, and a concurrent pin re-targets the survivor — a unique fact is
  never archived away;
- dry-run previews only true duplicates and persists nothing;
- identity refusal (scheduled runs without an owner GUC) still blocks
  every write.

Remember-time dedup (``check_dedup_on_store``) is out of scope here.
"""

from __future__ import annotations

import asyncpg
import pytest

import weft.consolidation
from weft.consolidation import _ConsolidationIdentityError, find_duplicates
from weft.db.connection import _pgvector_codec_init
from weft.embeddings import get_provider
from weft.models import MemoryCreate, MemoryStatus, MemoryType
from weft.store import (
    get_memory,
    get_relationships,
    search_by_vector,
    store_memory,
)

_CANDIDATE_THRESHOLD = 0.85

_MEETING_MARCH_3 = "The quarterly review meeting is scheduled for March 3 at 10am"
_MEETING_MARCH_4 = "The quarterly review meeting is scheduled for March 4 at 10am"
_DEPLOY_WINDOW = "The deploy window for the billing service is Tuesday 09:00 UTC"


async def _store_fact(
    pool,
    content: str,
    embedding,
    *,
    confidence: float = 0.7,
    **scope,
):
    return await store_memory(
        pool,
        MemoryCreate(
            type=MemoryType.fact,
            content=content,
            confidence=confidence,
            **scope,
        ),
        embedding=embedding,
    )


async def _assert_pair_is_candidate(pool, embedding) -> None:
    """Prove the pair under test clears the pass's similarity gate.

    Without this, a skipped-pair assertion could pass vacuously because
    the pair never reached the threshold in the first place.
    """
    similar = await search_by_vector(
        pool, embedding, limit=10, threshold=_CANDIDATE_THRESHOLD,
        status=MemoryStatus.active,
    )
    assert len(similar) >= 2, "expected both pair members in the candidate set"
    assert min(result.similarity for result in similar) >= _CANDIDATE_THRESHOLD


async def _assert_no_relationship_rows(pool) -> None:
    count = await pool.fetchval("SELECT count(*) FROM memory_relationships")
    assert count == 0


def _mutate_after_similarity_search(
    monkeypatch, pool, sql: str, params: list,
) -> None:
    """Apply ``sql`` right after the pass's similarity search.

    This reproduces the race between the scan snapshot and the write-time
    recheck: the keep/archive decision is made from pre-mutation Memory
    objects, while the recheck under row locks must see the mutated rows.
    The real search runs against the real database — only the timing is
    injected.
    """
    real_search = weft.consolidation.search_by_vector

    async def search_then_mutate(*args, **kwargs):
        results = await real_search(*args, **kwargs)
        await pool.execute(sql, *params)
        return results

    monkeypatch.setattr(
        weft.consolidation, "search_by_vector", search_then_mutate,
    )


async def _create_workspace(pool, workspace_id: str) -> None:
    """Create a real workspace row: memories.workspace_id has an FK to it."""
    await pool.execute(
        "INSERT INTO workspaces (id, name, created_by)"
        " VALUES ($1, $2, 'test-user-default')"
        " ON CONFLICT (id) DO NOTHING",
        workspace_id,
        f"workspace {workspace_id}",
    )


@pytest.fixture
async def raw_no_identity_pool(pool, pg_dsn):
    """Disposable pool without the session app.user_id setup callback.

    Shares the migrated, truncated database of the ``pool`` fixture but
    leaves ``app.user_id`` empty on every connection — the scheduled-run
    identity state.
    """
    raw = await asyncpg.create_pool(
        pg_dsn, min_size=1, max_size=2, init=_pgvector_codec_init,
    )
    try:
        assert await raw.fetchval(
            "SELECT current_setting('app.user_id', true)",
        ) in (None, "")
        yield raw
    finally:
        await raw.close()


class TestConservativeDuplicatePolicy:
    """The pass merges only true duplicates and preserves unique facts."""

    async def test_near_duplicates_with_distinct_dates_are_not_merged(self, pool):
        """#19 headline: same meeting text with different dates is a pair of
        unique facts, not a duplicate — neither member is archived."""
        provider = get_provider("fastembed")
        high = await _store_fact(
            pool, _MEETING_MARCH_3, await provider.embed(_MEETING_MARCH_3),
            confidence=0.9,
        )
        low = await _store_fact(
            pool, _MEETING_MARCH_4, await provider.embed(_MEETING_MARCH_4),
            confidence=0.5,
        )

        # The pair genuinely clears the candidate gate; the skip happens at
        # the content-equality check, not because similarity missed.
        await _assert_pair_is_candidate(pool, await provider.embed(_MEETING_MARCH_3))

        merged = await find_duplicates(pool, threshold=_CANDIDATE_THRESHOLD)
        assert merged == []

        for memory_id in (high.id, low.id):
            fetched = await get_memory(pool, memory_id)
            assert fetched.status == MemoryStatus.active
        assert (await get_memory(pool, high.id)).content == _MEETING_MARCH_3
        assert (await get_memory(pool, low.id)).content == _MEETING_MARCH_4
        await _assert_no_relationship_rows(pool)

    async def test_whitespace_difference_is_not_a_duplicate(self, pool):
        """No lossy normalization: a trailing space is a content difference."""
        provider = get_provider("fastembed")
        clean = _DEPLOY_WINDOW
        padded = _DEPLOY_WINDOW + " "
        high = await _store_fact(
            pool, clean, await provider.embed(clean), confidence=0.9,
        )
        low = await _store_fact(
            pool, padded, await provider.embed(padded), confidence=0.5,
        )

        await _assert_pair_is_candidate(pool, await provider.embed(clean))

        merged = await find_duplicates(pool, threshold=_CANDIDATE_THRESHOLD)
        assert merged == []
        assert (await get_memory(pool, high.id)).status == MemoryStatus.active
        assert (await get_memory(pool, low.id)).status == MemoryStatus.active
        assert (await get_memory(pool, low.id)).content == padded

    async def test_exact_duplicate_is_archived_not_deleted(self, pool):
        """A true duplicate merges: the lower-confidence member is archived
        (row intact), kept discoverable via a supersedes relationship from
        the survivor."""
        provider = get_provider("fastembed")
        content = "Weft stores memories in Postgres with pgvector"
        embedding = await provider.embed(content)
        kept = await _store_fact(pool, content, embedding, confidence=0.9)
        archived = await _store_fact(pool, content, embedding, confidence=0.5)

        merged = await find_duplicates(pool, threshold=_CANDIDATE_THRESHOLD)
        assert merged == [(kept.id, archived.id)]

        survivor = await get_memory(pool, kept.id)
        assert survivor.status == MemoryStatus.active

        # Archive, not physical deletion: the archived row keeps its content
        # and is reachable through the relationship.
        loser = await get_memory(pool, archived.id)
        assert loser is not None
        assert loser.status == MemoryStatus.archived
        assert loser.content == content

        rels = await get_relationships(pool, kept.id)
        supersedes = [r for r in rels if r.relation.value == "supersedes"]
        assert len(supersedes) == 1
        assert supersedes[0].source_id == kept.id
        assert supersedes[0].target_id == archived.id

    @pytest.mark.parametrize(
        ("scope_field", "value_a", "value_b"),
        [
            ("project_id", "proj-alpha", "proj-beta"),
            ("agent_id", "agent-alpha", "agent-beta"),
            ("workspace_id", "ws-alpha", "ws-beta"),
        ],
    )
    async def test_scope_mismatch_blocks_merge(
        self, pool, scope_field, value_a, value_b,
    ):
        """Byte-identical content in different scopes is not merged: the
        surviving row must never narrow where the fact is visible."""
        await _create_workspace(pool, "ws-alpha")
        await _create_workspace(pool, "ws-beta")
        provider = get_provider("fastembed")
        content = "The incident postmortem is due Friday"
        embedding = await provider.embed(content)
        first = await _store_fact(
            pool, content, embedding, confidence=0.9,
            **{scope_field: value_a},
        )
        second = await _store_fact(
            pool, content, embedding, confidence=0.5,
            **{scope_field: value_b},
        )

        # Candidate pairs across scopes are still surfaced by the unscoped
        # similarity search; the scope gate is what refuses the merge.
        await _assert_pair_is_candidate(pool, embedding)

        merged = await find_duplicates(pool, threshold=_CANDIDATE_THRESHOLD)
        assert merged == []
        for memory_id in (first.id, second.id):
            assert (await get_memory(pool, memory_id)).status == MemoryStatus.active
        await _assert_no_relationship_rows(pool)

    async def test_dry_run_previews_only_true_duplicates(self, pool):
        """Dry-run previews the exact-duplicate merge only, persists nothing,
        and leaves every near-duplicate active."""
        provider = get_provider("fastembed")
        content = "The staging database was migrated to pgvector 0.7"
        embedding = await provider.embed(content)
        kept = await _store_fact(pool, content, embedding, confidence=0.9)
        archived = await _store_fact(pool, content, embedding, confidence=0.5)
        near_high = await _store_fact(
            pool, _MEETING_MARCH_3, await provider.embed(_MEETING_MARCH_3),
            confidence=0.9,
        )
        near_low = await _store_fact(
            pool, _MEETING_MARCH_4, await provider.embed(_MEETING_MARCH_4),
            confidence=0.5,
        )

        preview = await find_duplicates(
            pool, threshold=_CANDIDATE_THRESHOLD, dry_run=True,
        )
        assert preview == [(kept.id, archived.id)]

        for memory_id in (kept.id, archived.id, near_high.id, near_low.id):
            fetched = await get_memory(pool, memory_id)
            assert fetched.status == MemoryStatus.active
        await _assert_no_relationship_rows(pool)


class TestWriteTimeRecheck:
    """A concurrent change between snapshot and write must be honored.

    The recheck re-reads both rows under locks: destructive changes to
    either row abort the merge; a pin re-targets the survivor to the
    pinned row (the contents are identical, so no fact is lost either
    way). The committed direction reported by ``find_duplicates`` is the
    re-derived one, not the snapshot's.
    """

    @pytest.mark.parametrize(
        ("mutation_name", "mutation_sql"),
        [
            (
                "edited",
                "UPDATE memories SET content = 'The quarterly review meeting"
                " is scheduled for March 4 at 9am', updated_at = now()"
                " WHERE id = $1",
            ),
            (
                "archived",
                "UPDATE memories SET status = 'archived' WHERE id = $1",
            ),
            ("deleted", "DELETE FROM memories WHERE id = $1"),
        ],
    )
    async def test_concurrent_change_to_archive_candidate_aborts_merge(
        self, pool, monkeypatch, mutation_name, mutation_sql,
    ):
        """Whatever a concurrent writer does to the archive candidate, the
        pass must not archive a stale snapshot of it."""
        provider = get_provider("fastembed")
        content = "The backup job runs nightly at 02:00 UTC"
        embedding = await provider.embed(content)
        kept = await _store_fact(pool, content, embedding, confidence=0.9)
        loser = await _store_fact(pool, content, embedding, confidence=0.5)

        _mutate_after_similarity_search(
            monkeypatch, pool, mutation_sql, [loser.id],
        )

        merged = await find_duplicates(pool, threshold=_CANDIDATE_THRESHOLD)
        assert merged == []
        assert (await get_memory(pool, kept.id)).status == MemoryStatus.active
        await _assert_no_relationship_rows(pool)

        if mutation_name == "edited":
            # The unique fact the concurrent edit added survives intact.
            fetched = await get_memory(pool, loser.id)
            assert fetched.status == MemoryStatus.active
            assert "March 4 at 9am" in fetched.content
        elif mutation_name == "archived":
            # The concurrent writer archived it, not the consolidation pass.
            fetched = await get_memory(pool, loser.id)
            assert fetched.status == MemoryStatus.archived

    async def test_concurrent_pin_of_archive_candidate_retargets_survivor(
        self, pool, monkeypatch,
    ):
        """If the archive candidate becomes pinned between snapshot and
        write, the committed merge keeps the pinned row and archives its
        exact twin — and reports the re-derived direction, not the
        snapshot's."""
        provider = get_provider("fastembed")
        content = "The backup job runs nightly at 02:00 UTC"
        embedding = await provider.embed(content)
        unpinned = await _store_fact(pool, content, embedding, confidence=0.9)
        pinned = await _store_fact(pool, content, embedding, confidence=0.5)

        _mutate_after_similarity_search(
            monkeypatch, pool,
            "UPDATE memories SET pinned = true WHERE id = $1",
            [pinned.id],
        )

        merged = await find_duplicates(pool, threshold=_CANDIDATE_THRESHOLD)
        # The snapshot wanted to archive `pinned` (lower confidence); the
        # re-derived survivor is the pinned row instead.
        assert merged == [(pinned.id, unpinned.id)]

        survivor = await get_memory(pool, pinned.id)
        assert survivor.status == MemoryStatus.active
        assert survivor.pinned is True
        loser = await get_memory(pool, unpinned.id)
        assert loser.status == MemoryStatus.archived
        assert loser.content == content

        rels = await get_relationships(pool, pinned.id)
        supersedes = [r for r in rels if r.relation.value == "supersedes"]
        assert len(supersedes) == 1
        assert supersedes[0].source_id == pinned.id
        assert supersedes[0].target_id == unpinned.id

    async def test_concurrent_pin_of_both_members_aborts_merge(
        self, pool, monkeypatch,
    ):
        """Two pinned duplicates are never merged, even when both pins land
        between the snapshot and the write."""
        provider = get_provider("fastembed")
        content = "The finance report ships on the first business day"
        embedding = await provider.embed(content)
        first = await _store_fact(pool, content, embedding, confidence=0.9)
        second = await _store_fact(pool, content, embedding, confidence=0.5)

        _mutate_after_similarity_search(
            monkeypatch, pool,
            "UPDATE memories SET pinned = true WHERE id = ANY($1::text[])",
            [[first.id, second.id]],
        )

        merged = await find_duplicates(pool, threshold=_CANDIDATE_THRESHOLD)
        assert merged == []
        for memory_id in (first.id, second.id):
            fetched = await get_memory(pool, memory_id)
            assert fetched.status == MemoryStatus.active
            assert fetched.pinned is True
        await _assert_no_relationship_rows(pool)

    async def test_concurrent_edit_of_keep_candidate_aborts_merge(
        self, pool, monkeypatch,
    ):
        """If the survivor is edited concurrently, the pair is no longer a
        duplicate — archiving the untouched member would delete the only
        copy of the original content."""
        provider = get_provider("fastembed")
        content = "The API rate limit is 100 requests per minute"
        embedding = await provider.embed(content)
        kept = await _store_fact(pool, content, embedding, confidence=0.9)
        loser = await _store_fact(pool, content, embedding, confidence=0.5)

        _mutate_after_similarity_search(
            monkeypatch, pool,
            "UPDATE memories SET content = 'The API rate limit is now 500"
            " requests per minute', updated_at = now() WHERE id = $1",
            [kept.id],
        )

        merged = await find_duplicates(pool, threshold=_CANDIDATE_THRESHOLD)
        assert merged == []
        # Both rows keep their own distinct content, untouched.
        kept_after = await get_memory(pool, kept.id)
        assert kept_after.content.endswith("500 requests per minute")
        assert (await get_memory(pool, loser.id)).content == content
        for memory_id in (kept.id, loser.id):
            assert (await get_memory(pool, memory_id)).status == MemoryStatus.active
        await _assert_no_relationship_rows(pool)


class TestIdentityRefusalPreserved:
    async def test_scheduled_run_without_identity_refuses_and_writes_nothing(
        self, pool, raw_no_identity_pool,
    ):
        """A scheduled pass (no owner GUC) still refuses the merge, reports
        the refusal, and leaves both rows active and unrelated."""
        provider = get_provider("fastembed")
        content = "Grafana dashboards live under the observability folder"
        embedding = await provider.embed(content)
        high = await _store_fact(pool, content, embedding, confidence=0.9)
        low = await _store_fact(pool, content, embedding, confidence=0.5)

        with pytest.raises(_ConsolidationIdentityError):
            await find_duplicates(raw_no_identity_pool, threshold=_CANDIDATE_THRESHOLD)

        for memory_id in (high.id, low.id):
            fetched = await get_memory(pool, memory_id)
            assert fetched.status == MemoryStatus.active
        await _assert_no_relationship_rows(pool)
