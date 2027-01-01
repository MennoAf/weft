"""Consolidation preview and apply against equivalent synthetic seeds."""

from datetime import datetime, timedelta, timezone

import pytest

from weft.consolidation import consolidate
from weft.models import MemoryCreate, MemoryStatus, MemoryType, RelationType
from weft.store import get_memory, get_relationships, store_memory


EXACT = "The model railway opens at 08:00 on Thursdays."
PROJECT = "model-railway"


async def _seed(pool, order):
    rows = {}
    now = datetime.now(timezone.utc)
    for pos, name in enumerate(order):
        confidence, offset = {"weak": (0.6, 0.0), "middle": (0.8, 0.1), "strong": (0.9, 0.2)}[name]
        rows[name] = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType.fact, content=EXACT, project_id=PROJECT, confidence=confidence,
            ),
            embedding=[1.0, offset] + [0.0] * 766,
        )
        await pool.execute(
            "UPDATE memories SET created_at=$1, updated_at=$1 WHERE id=$2",
            now - timedelta(seconds=pos), rows[name].id,
        )
    for name, content, project in (
        ("changed", EXACT.replace("08:00", "09:00"), PROJECT),
        ("other_project", EXACT, "other-project"),
    ):
        rows[name] = await store_memory(
            pool, MemoryCreate(type=MemoryType.fact, content=content, project_id=project),
            embedding=[1.0, 0.3] + [0.0] * 766,
        )
    return rows


async def _snapshot(pool):
    return [
        await pool.fetch(f"SELECT to_jsonb(t) FROM {table} AS t ORDER BY to_jsonb(t)")
        for table in ("memories", "memory_relationships", "weft_metadata")
    ]


@pytest.mark.parametrize("order", [
    ("weak", "middle", "strong"),
    ("middle", "weak", "strong"),
    ("strong", "weak", "middle"),
])
async def test_preview_matches_apply_without_writing(pool, order):
    results = {}
    for dry_run in (True, False):
        rows = await _seed(pool, order)
        names = {row.id: name for name, row in rows.items()}
        before = await _snapshot(pool)
        report = await consolidate(pool, dry_run=dry_run, include_global_maintenance=False)
        assert not report.skipped and not report.errors, report.errors
        results[dry_run] = [(names[keep], names[archive]) for keep, archive in report.duplicates_merged]
        if dry_run:
            assert await _snapshot(pool) == before
            await pool.execute("TRUNCATE memories, memory_relationships, weft_metadata CASCADE")
        else:
            for name in ("strong", "changed", "other_project"):
                assert (await get_memory(pool, rows[name].id)).status == MemoryStatus.active
            for name in ("weak", "middle"):
                assert (await get_memory(pool, rows[name].id)).status == MemoryStatus.archived

            # The report points to the final keeper; the actual supersedes
            # edges preserve the order of the merges and may form a chain.
            pending = [rows["strong"].id]
            reached = set()
            while pending:
                rels = await get_relationships(pool, pending.pop())
                for rel in rels:
                    if rel.relation == RelationType.supersedes and rel.target_id not in reached:
                        reached.add(rel.target_id)
                        pending.append(rel.target_id)
            assert reached == {rows["weak"].id, rows["middle"].id}
    expected = [("strong", "middle"), ("strong", "weak")]
    assert sorted(results[True]) == sorted(results[False]) == expected, results


@pytest.mark.parametrize("navigation", ["entity", "episode"])
async def test_duplicate_with_navigation_link_stays_active(pool, navigation):
    from weft.entities import get_entity_memories, link_mention, store_entity
    from weft.episodes import add_memory_to_episode, create_episode, get_episode_memories
    from weft.models import EntityCreate, EpisodeCreate

    rows = await _seed(pool, ("strong", "weak", "middle"))
    weak_id = rows["weak"].id
    if navigation == "entity":
        entity = await store_entity(pool, EntityCreate(name="Station clock", project_id=PROJECT))
        assert await link_mention(pool, entity.id, weak_id)
    else:
        episode = await create_episode(pool, EpisodeCreate(title="Station visit", project_id=PROJECT))
        assert await add_memory_to_episode(pool, episode.id, weak_id)

    before = await _snapshot(pool)
    preview = await consolidate(pool, dry_run=True, include_global_maintenance=False)
    assert await _snapshot(pool) == before
    applied = await consolidate(pool, include_global_maintenance=False)
    assert not preview.errors and not applied.errors
    expected = [(rows["strong"].id, rows["middle"].id)]
    assert preview.duplicates_merged == applied.duplicates_merged == expected
    if navigation == "entity":
        linked, _ = await get_entity_memories(pool, entity.id)
    else:
        linked = await get_episode_memories(pool, episode.id)
    assert [mem.id for mem in linked] == [weak_id]
    assert (await get_memory(pool, weak_id)).status == MemoryStatus.active
