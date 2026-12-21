"""Consolidation regressions: unique facts survive near-duplicate dedup at 0.98 cosine.

The synthetic 768-d vector pairs are model-free and deterministic (pure
arithmetic, orthogonalized so the pair cosine is exactly 0.98) — above the
default 0.95 merge threshold, so every pair here genuinely reaches
find_duplicates' candidate filter. The only thing that must keep each pair
alive is the content guard: the two contents differ in exactly one dimension
(date, number, negation, name, or an added detail), so byte-identical-content
merging must not fire and both facts stay active, discoverable via active
vector recall, and free of a supersedes relationship. A verbatim duplicate is
the positive control proving the candidate filter and merge path still fire,
and a dry run proves it persists nothing.
"""

from __future__ import annotations

import math

import pytest

from weft.consolidation import find_duplicates
from weft.models import (
    MemoryCreate,
    MemoryStatus,
    MemoryType,
    RelationType,
)
from weft.store import (
    get_memory,
    get_relationships,
    search_by_vector,
    store_memory,
)


_DIM = 768
_PAIR_COSINE = 0.98
_MERGE_THRESHOLD = 0.95  # find_duplicates' default


# --- model-free deterministic 768-d vectors ---------------------------------

def _pattern(seed: int, dim: int) -> list[float]:
    return [((i + 1) * seed % 1000) / 1000.0 - 0.5 for i in range(dim)]


def _unit(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in values))
    return [x / norm for x in values]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def make_pair_vectors(dim: int = _DIM, target: float = _PAIR_COSINE) -> tuple[list[float], list[float]]:
    """Two deterministic 768-d unit vectors with cosine exactly `target`."""
    a = _unit(_pattern(7, dim))
    noise = _unit(_pattern(13, dim))
    dot = _cosine(a, noise)
    perp = _unit([n - dot * x for x, n in zip(a, noise)])
    b = _unit([target * x + math.sqrt(1.0 - target * target) * p for x, p in zip(a, perp)])
    return a, b


_VA, _VB = make_pair_vectors()


# --- single-dimension content variants ---------------------------------------

_BASE_FACT = (
    "The Corvus beacon on ridge 12 reports hourly pings since the "
    "2026-02-09 refit; the Alder crew services it."
)

_CONTENT_VARIANTS = [
    pytest.param(
        _BASE_FACT,
        _BASE_FACT.replace("2026-02-09", "2026-03-09"),
        id="only-date",
    ),
    pytest.param(
        _BASE_FACT,
        _BASE_FACT.replace("ridge 12", "ridge 13"),
        id="only-number",
    ),
    pytest.param(
        _BASE_FACT,
        _BASE_FACT.replace("reports hourly pings", "does not report hourly pings"),
        id="only-negation",
    ),
    pytest.param(
        _BASE_FACT,
        _BASE_FACT.replace("Alder crew", "Basalt crew"),
        id="only-name",
    ),
    pytest.param(
        _BASE_FACT,
        _BASE_FACT + " It also logs every contact to the Chandeleur ledger.",
        id="only-added-detail",
    ),
]

_EXACT_FACT = "Launch pad 9 at Chandeleur is reserved for 2026-06-14 by the Halcyon survey crew."


# --- helpers ------------------------------------------------------------------

async def _store(pool, content: str, embedding: list[float], confidence: float, topic: str):
    return await store_memory(
        pool,
        MemoryCreate(
            type=MemoryType.fact,
            content=content,
            confidence=confidence,
            topic=[topic],
        ),
        embedding=embedding,
    )


async def _db_similarity(pool, id_a: str, id_b: str) -> float:
    """Cosine similarity between the two stored embeddings, as pgvector sees it."""
    return await pool.fetchval(
        "SELECT 1 - (a.embedding <=> b.embedding)"
        " FROM memories a, memories b WHERE a.id = $1 AND b.id = $2",
        id_a, id_b,
    )


async def _assert_active_pair_is_recallable(pool, mems) -> None:
    """Both memories stay active and surface via active vector recall."""
    for mem in mems:
        fetched = await get_memory(pool, mem.id)
        assert fetched.status == MemoryStatus.active
    for query_vector in (_VA, _VB):
        results = await search_by_vector(
            pool, query_vector, limit=10, threshold=0.9, status=MemoryStatus.active
        )
        found = {r.memory.id for r in results}
        expected = {m.id for m in mems}
        assert expected <= found, f"active recall missed {expected - found}"


async def _assert_no_supersedes(pool, a, b) -> None:
    """No supersedes relationship between the pair in either direction."""
    for source, target in ((a, b), (b, a)):
        rels = await get_relationships(pool, source.id)
        assert not any(
            r.relation == RelationType.supersedes and r.target_id == target.id
            for r in rels
        ), f"unexpected supersedes {source.id} -> {target.id}"


# --- regressions ----------------------------------------------------------------


class TestUniqueFactsAboveThresholdSurvive:
    """At cosine 0.98 the pair is a merge candidate; one unique change must keep both."""

    @pytest.mark.parametrize("content_a,content_b", _CONTENT_VARIANTS)
    async def test_single_change_keeps_both_facts(self, pool, content_a, content_b):
        a = await _store(pool, content_a, _VA, 0.8, "beacon-ops")
        b = await _store(pool, content_b, _VB, 0.8, "beacon-ops")

        # Premise: the vectors are distinct but the pair is above the merge
        # threshold, both in float64 and as stored/read by pgvector.
        sim = _cosine(_VA, _VB)
        assert 0.95 < sim < 1.0, f"vector premise broken: similarity={sim}"
        sim_db = await _db_similarity(pool, a.id, b.id)
        assert sim_db > 0.95, f"stored pair not a merge candidate: similarity={sim_db}"

        merged = await find_duplicates(pool)  # default threshold
        assert merged == [], f"unique facts were merged: {merged}"

        await _assert_active_pair_is_recallable(pool, [a, b])
        await _assert_no_supersedes(pool, a, b)


class TestExactDuplicateMerges:
    """Positive control: a verbatim duplicate above threshold still merges."""

    async def test_exact_duplicate_still_merges(self, pool):
        a = await _store(pool, _EXACT_FACT, _VA, 0.9, "chandeleur")
        b = await _store(pool, _EXACT_FACT, _VA, 0.6, "chandeleur")

        merged = await find_duplicates(pool)  # default threshold
        assert (a.id, b.id) in merged, f"exact duplicate pair not merged: {merged}"

        archived = await get_memory(pool, b.id)
        assert archived.status == MemoryStatus.archived
        kept = await get_memory(pool, a.id)
        assert kept.status == MemoryStatus.active

        rels = await get_relationships(pool, a.id)
        assert any(
            r.relation == RelationType.supersedes and r.target_id == b.id for r in rels
        )

        results = await search_by_vector(
            pool, _VA, limit=10, threshold=0.9, status=MemoryStatus.active
        )
        found = {r.memory.id for r in results}
        assert a.id in found
        assert b.id not in found


class TestDryRunPersistsNothing:
    """dry_run=True reports the duplicate but archives nothing and writes no supersedes."""

    async def test_dry_run_reports_but_persists_nothing(self, pool):
        a = await _store(pool, _EXACT_FACT, _VA, 0.9, "chandeleur")
        b = await _store(pool, _EXACT_FACT, _VA, 0.6, "chandeleur")

        merged = await find_duplicates(pool, dry_run=True)
        assert (a.id, b.id) in merged, f"dry run did not report the duplicate: {merged}"

        await _assert_active_pair_is_recallable(pool, [a, b])
        await _assert_no_supersedes(pool, a, b)
