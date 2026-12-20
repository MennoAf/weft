"""#17: ingest embeddings must match the canonical embed composition.

``run_ingest`` stores the architecture overview and per-file summaries via
``upsert_by_topic`` with exact topic arrays; the stored vector must be the
embedding of ``embed_text_for_memory(content, stored_topics)`` — on INSERT and
on UPDATE. Regression for the pre-fix behavior where the raw overview/summary
text was embedded while the row was stamped ``embed_composition_version=1``
(content + topics), silently splitting the corpus into two disagreeing vector
representations.

Uses the real testcontainers Postgres fixture and a deterministic local
embedding stub (sha256 of the input text, 768 dims to match the column), so
assertions run on actual stored vectors with no network or model download.
"""

from __future__ import annotations

import hashlib
import os
import subprocess

import pytest

from weft.ingest import run_ingest
from weft.models import MemorySource, MemoryType
from weft.store import (
    EMBED_COMPOSITION_VERSION,
    embed_text_for_memory,
    upsert_by_topic,
)

_PROJECT = "embed-parity-project"

_GIT_ENV = {
    **{key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@test.com",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@test.com",
}

_SUMMARY_PREFIX = "summary for "


class _DeterministicEmbeddings:
    """Local embedding stub implementing the EmbeddingProvider protocol.

    Hashes the input text into a fixed 768-dim vector (the ``memories.embedding``
    column width). Identical text always yields identical vectors, so a stored
    vector can be compared directly against ``embed(expected_text)``.
    """

    @property
    def dimensions(self) -> int:
        return 768

    @property
    def provider_name(self) -> str:
        return "deterministic-test-stub"

    async def embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [
            (digest[i % len(digest)] / 255.0) * 2.0 - 1.0
            for i in range(self.dimensions)
        ]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(text) for text in texts]


async def _stored_vector(pool, memory_id: str) -> list[float]:
    """Read the stored pgvector back as floats (via ::text, float4 storage)."""
    raw = await pool.fetchval(
        "SELECT embedding::text FROM memories WHERE id = $1", memory_id
    )
    assert raw is not None, f"no stored embedding for memory {memory_id}"
    return [float(x) for x in raw.strip("[]").split(",")]


@pytest.fixture
def embeddings():
    return _DeterministicEmbeddings()


@pytest.fixture
def ingest_repo(tmp_path):
    """Git repo whose summarizable files pass run_ingest's filters."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "main.py").write_text("\n".join(f"# line {i}" for i in range(20)))
    (src / "utils.py").write_text("\n".join(f"# util {i}" for i in range(15)))
    (src / "__init__.py").write_text("")  # filtered out
    (tmp_path / "README.md").write_text("# Readme")  # filtered out (too short)

    subprocess.run(
        ["git", "init"], cwd=tmp_path, capture_output=True, env=_GIT_ENV, check=True,
    )
    subprocess.run(
        ["git", "add", "."], cwd=tmp_path, capture_output=True, env=_GIT_ENV, check=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=tmp_path, capture_output=True, env=_GIT_ENV, check=True,
    )
    return tmp_path


@pytest.fixture
def generated_texts(monkeypatch):
    """Pin run_ingest's LLM outputs so stored content is known without network.

    Returns the mutable text dict so a test can change the "second pass" text
    to exercise the upsert update path.
    """
    texts = {"overview": "First architecture overview"}

    async def fake_summarize(
        rel, content, client=None, generation_provider=None, config=None
    ):
        return f"{_SUMMARY_PREFIX}{rel}"

    async def fake_overview(
        tree, summaries, client=None, generation_provider=None, config=None
    ):
        return texts["overview"]

    monkeypatch.setattr("weft.ingest.summarize_file", fake_summarize)
    monkeypatch.setattr("weft.ingest.generate_architecture_overview", fake_overview)
    return texts


# --- Insert path ---


async def test_architecture_overview_vector_matches_stored_topics(
    pool, ingest_repo, embeddings, generated_texts
):
    await run_ingest(
        ingest_repo, _PROJECT, depth="full", pool=pool, embedding_provider=embeddings
    )

    rows = await pool.fetch(
        "SELECT * FROM memories WHERE type = 'architecture' AND project_id = $1",
        _PROJECT,
    )
    assert len(rows) == 1
    row = rows[0]
    # Exactly the topics run_ingest passes to upsert_by_topic.
    assert list(row["topic"]) == ["codebase-map", _PROJECT]
    assert row["embed_composition_version"] == EMBED_COMPOSITION_VERSION

    expected = await embeddings.embed(
        embed_text_for_memory(row["content"], list(row["topic"]))
    )
    stored = await _stored_vector(pool, row["id"])
    assert stored == pytest.approx(expected, abs=1e-5)


async def test_file_summary_vectors_match_stored_topics(
    pool, ingest_repo, embeddings, generated_texts
):
    await run_ingest(
        ingest_repo, _PROJECT, depth="full", pool=pool, embedding_provider=embeddings
    )

    rows = await pool.fetch(
        "SELECT * FROM memories WHERE type = 'fact' AND project_id = $1", _PROJECT
    )
    assert len(rows) == 2
    for row in rows:
        assert row["content"].startswith(_SUMMARY_PREFIX)
        rel = row["content"][len(_SUMMARY_PREFIX):]
        # Exactly the per-file topics run_ingest passes to upsert_by_topic.
        assert list(row["topic"]) == [f"file:{rel}", _PROJECT]
        assert row["embed_composition_version"] == EMBED_COMPOSITION_VERSION

        expected = await embeddings.embed(
            embed_text_for_memory(row["content"], list(row["topic"]))
        )
        stored = await _stored_vector(pool, row["id"])
        assert stored == pytest.approx(expected, abs=1e-5)


# --- Update path (second ingest upserts the same rows) ---


async def test_second_ingest_updates_vector_with_canonical_composition(
    pool, ingest_repo, embeddings, generated_texts
):
    await run_ingest(
        ingest_repo, _PROJECT, depth="full", pool=pool, embedding_provider=embeddings
    )
    generated_texts["overview"] = "Second architecture overview"
    await run_ingest(
        ingest_repo, _PROJECT, depth="full", pool=pool, embedding_provider=embeddings
    )

    rows = await pool.fetch(
        "SELECT * FROM memories WHERE type = 'architecture' AND project_id = $1",
        _PROJECT,
    )
    assert len(rows) == 1, "second ingest must upsert, not duplicate"
    row = rows[0]
    assert row["content"] == "Second architecture overview"
    assert list(row["topic"]) == ["codebase-map", _PROJECT]
    assert row["embed_composition_version"] == EMBED_COMPOSITION_VERSION

    # The stored vector must embed the UPDATED content composed with the SAME
    # stored topics — not the raw content, and not the first-pass text.
    expected = await embeddings.embed(
        embed_text_for_memory(row["content"], list(row["topic"]))
    )
    stored = await _stored_vector(pool, row["id"])
    assert stored == pytest.approx(expected, abs=1e-5)


# --- Missing-vector (embedding=None) update path ---


async def test_update_without_embedding_preserves_unchanged_vector(
    pool, embeddings
):
    topics = ["alpha", "beta"]
    first = await upsert_by_topic(
        pool,
        topic=topics,
        project_id=_PROJECT,
        content="stable content",
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.5,
        embedding=await embeddings.embed(
            embed_text_for_memory("stable content", topics)
        ),
    )
    before = await _stored_vector(pool, first.id)

    # Same content, same ordered topic, no fresh embedding: the stored vector
    # still matches the composition — it must be preserved, not nulled.
    updated = await upsert_by_topic(
        pool,
        topic=topics,
        project_id=_PROJECT,
        content="stable content",
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.9,
        embedding=None,
    )

    assert updated.id == first.id
    assert updated.confidence == pytest.approx(0.9)
    assert await _stored_vector(pool, updated.id) == before


async def test_update_without_embedding_nulls_stale_vector(pool, embeddings):
    topics = ["alpha", "beta"]
    first = await upsert_by_topic(
        pool,
        topic=topics,
        project_id=_PROJECT,
        content="old content",
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.5,
        embedding=await embeddings.embed(
            embed_text_for_memory("old content", topics)
        ),
    )

    # Content changed, no fresh embedding: keeping the old vector would make
    # it describe stale text — it must be NULLed instead.
    updated = await upsert_by_topic(
        pool,
        topic=topics,
        project_id=_PROJECT,
        content="new content",
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.9,
        embedding=None,
    )
    assert updated.id == first.id
    emb = await pool.fetchval(
        "SELECT embedding FROM memories WHERE id = $1", updated.id
    )
    assert emb is None, "stale vector must not survive a content change"

    # Ordered topic changed (same set, reversed order), content unchanged:
    # equally stale — the composition joins topics in stored order.
    await upsert_by_topic(
        pool,
        topic=["alpha", "beta"],
        project_id=_PROJECT,
        content="new content",
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.9,
        embedding=await embeddings.embed(
            embed_text_for_memory("new content", ["alpha", "beta"])
        ),
    )
    flipped = await upsert_by_topic(
        pool,
        topic=["beta", "alpha"],
        project_id=_PROJECT,
        content="new content",
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.9,
        embedding=None,
    )
    assert flipped.id == first.id
    emb = await pool.fetchval(
        "SELECT embedding FROM memories WHERE id = $1", flipped.id
    )
    assert emb is None, "stale vector must not survive an ordered-topic change"


async def test_nulled_stale_vector_is_recovered_by_null_backfill(
    pool, embeddings
):
    """A vector NULLed by the upsert is re-embedded from the canonical
    composition by the existing NULL-vector backfill (reembed_table)."""
    from weft.db.reembed import reembed_table

    topics = ["recover", "me"]
    first = await upsert_by_topic(
        pool,
        topic=topics,
        project_id=_PROJECT,
        content="original",
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.5,
        embedding=await embeddings.embed(
            embed_text_for_memory("original", topics)
        ),
    )
    await upsert_by_topic(
        pool,
        topic=topics,
        project_id=_PROJECT,
        content="revised content",
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.9,
        embedding=None,
    )
    emb = await pool.fetchval(
        "SELECT embedding FROM memories WHERE id = $1", first.id
    )
    assert emb is None

    recovered = await reembed_table(pool, "memories", embeddings)
    assert recovered >= 1

    expected = await embeddings.embed(
        embed_text_for_memory("revised content", topics)
    )
    stored = await _stored_vector(pool, first.id)
    assert stored == pytest.approx(expected, abs=1e-5)


# --- upsert_by_topic topic retention (store-level) ---


async def test_upsert_normalizes_set_equal_but_differently_ordered_topics(
    pool, embeddings
):
    """The update path must not retain a differently-ordered topic array.

    ``upsert_by_topic`` matches by topic *set* equality (``@>`` and ``<@``),
    so a row stored with the same set but a different order is still selected
    for update. The update must rewrite the stored array to exactly the passed
    topics; otherwise the stored vector — composed from the passed order —
    would disagree with the retained topics.
    """
    original = await upsert_by_topic(
        pool,
        topic=["beta", "alpha"],
        project_id=_PROJECT,
        content="original content",
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.5,
        embedding=await embeddings.embed(
            embed_text_for_memory("original content", ["beta", "alpha"])
        ),
    )

    updated = await upsert_by_topic(
        pool,
        topic=["alpha", "beta"],
        project_id=_PROJECT,
        content="updated content",
        memory_type=MemoryType.architecture,
        source=MemorySource.ingest,
        confidence=0.9,
        embedding=await embeddings.embed(
            embed_text_for_memory("updated content", ["alpha", "beta"])
        ),
    )

    assert updated.id == original.id, "same topic set must select the same row"
    count = await pool.fetchval(
        "SELECT count(*) FROM memories WHERE topic @> $1 AND topic <@ $1 "
        "AND project_id = $2",
        ["alpha", "beta"],
        _PROJECT,
    )
    assert count == 1

    row = await pool.fetchrow("SELECT * FROM memories WHERE id = $1", updated.id)
    assert list(row["topic"]) == ["alpha", "beta"]
    assert row["embed_composition_version"] == EMBED_COMPOSITION_VERSION

    expected = await embeddings.embed(
        embed_text_for_memory("updated content", ["alpha", "beta"])
    )
    stored = await _stored_vector(pool, updated.id)
    assert stored == pytest.approx(expected, abs=1e-5)
