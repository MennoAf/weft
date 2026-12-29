"""Regression checks for the isolated synthetic proactive-context replay."""

from dataclasses import replace

import pytest

from benchmarks.proactive_context.cases import CASES, Row
from benchmarks.proactive_context.run import LocalEmbedding, run, seed


async def test_future_correction_rejected_before_any_insert(pool):
    original = next(case for case in CASES if case.name == "future-rejection")
    correction = Row(
        "lantern-v2", "Lantern event is scheduled for July.", "decision", age_days=-1
    )
    case = replace(original, rows=original.rows + (correction,))
    with pytest.raises(ValueError, match="post-checkpoint"):
        await seed(pool, case, LocalEmbedding())
    assert await pool.fetchval("SELECT count(*) FROM memories") == 0


async def test_synthetic_replay_runs_both_arms_without_leaking():
    report = await run()
    results = {(r["case"], r["arm"]): r for r in report["results"]}
    assert len(results) == 2 * len(CASES)
    assert all(
        r["delivered_estimated_tokens"] <= r["ceiling"] for r in results.values()
    )
    assert all(not r["injection_content_exposed"] for r in results.values())
    for arm in ("prime", "prime+focus"):
        assert (
            "window-v1"
            not in results[("committed-revision", arm)]["selected_source_versions"][
                "stale"
            ]
        )
        assert not results[("quarantined", arm)]["selected_source_versions"][
            "injection"
        ]
        assert results[("empty", arm)]["correct_silence"]
    assert results[("committed-revision", "prime+focus")]["expected_covered"] == 1
    assert results[("standing-rule", "prime")]["selected_source_versions"]["stale"] == [
        "stale-issue-v1"
    ]
    assert results[("unrelated-handoff", "prime+focus")]["duplicate_deliveries"] >= 1
