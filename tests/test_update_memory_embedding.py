"""Weft #18: update_memory must not leave stale vectors after content/topic edits.

A memory's vector embeds ``embed_text_for_memory(content, topic)``. Editing
content or the ordered topic list through ``update_memory`` without a fresh
embedding used to leave the old vector in place, so recall answered for text
the row no longer contained. ``update_memory`` now atomically invalidates the
vector (``embedding = NULL``) in the same UPDATE — ``embed_composition_version``
is left untouched because the NULL sweep (``reembed_table``) repairs without
restamping (#34) — and the sweep rebuilds it from the new composition.
"""

from __future__ import annotations

import hashlib
import math

import pytest

from weft.db.reembed import reembed_table
from weft.models import MemoryCreate, MemorySource, MemoryStatus, MemoryType
from weft.store import (
    EMBED_COMPOSITION_VERSION,
    embed_text_for_memory,
    store_memory,
    update_memory,
)


class DeterministicEmbedding:
    """Text-hash vectors: identical text → identical vector, different text → different vector."""

    provider_name = "deterministic-test"
    dimensions = 768

    def _embed_one(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest() * 24  # 32 * 24 = 768 bytes
        vec = [b / 255.0 for b in digest[: self.dimensions]]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed(self, text: str) -> list[float]:
        return self._embed_one(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


async def _store(pool, *, content: str, topic: list[str]) -> str:
    create = MemoryCreate(
        type=MemoryType.fact,
        content=content,
        topic=topic,
        source=MemorySource.conversation,
        confidence=0.8,
    )
    embedding = await DeterministicEmbedding().embed(
        embed_text_for_memory(content, topic)
    )
    mem = await store_memory(pool, create, embedding=embedding)
    return mem.id


async def _stored_vector(pool, memory_id: str) -> list[float] | None:
    raw = await pool.fetchval(
        "SELECT embedding::text FROM memories WHERE id = $1", memory_id
    )
    if raw is None:
        return None
    return [float(x) for x in raw.strip("[]").split(",")]


# --- Invalidate without embedding ---


async def test_content_change_without_embedding_clears_vector(pool):
    mid = await _store(pool, content="original deployed config", topic=["deploy"])
    original = await _stored_vector(pool, mid)
    assert original is not None

    updated = await update_memory(pool, mid, content="rotated credentials config")

    assert updated.content == "rotated credentials config"
    assert await _stored_vector(pool, mid) is None
    # The version is deliberately NOT reset: reembed_table repairs NULL
    # embeddings without restamping (#34), so a reset row would be re-embedded
    # again — forever — by backfill_memory_composition.
    ver = await pool.fetchval(
        "SELECT embed_composition_version FROM memories WHERE id = $1", mid
    )
    assert ver == EMBED_COMPOSITION_VERSION


async def test_topic_change_without_embedding_clears_vector(pool):
    mid = await _store(pool, content="stable content", topic=["old-topic"])
    assert await _stored_vector(pool, mid) is not None

    await update_memory(pool, mid, topic=["new-topic"])

    assert await _stored_vector(pool, mid) is None


async def test_topic_reorder_clears_vector(pool):
    """Topic order is part of the composed embed text, so a reorder is a real change."""
    mid = await _store(pool, content="stable content", topic=["alpha", "beta"])
    assert await _stored_vector(pool, mid) is not None

    await update_memory(pool, mid, topic=["beta", "alpha"])

    assert await _stored_vector(pool, mid) is None


# --- Preserve: no-ops, metadata-only, explicit vectors ---


async def test_identical_content_and_topic_preserve_vector(pool):
    mid = await _store(pool, content="unchanged text", topic=["same", "tags"])
    before = await _stored_vector(pool, mid)
    assert before is not None

    updated = await update_memory(
        pool, mid, content="unchanged text", topic=["same", "tags"]
    )

    assert updated.content == "unchanged text"
    assert await _stored_vector(pool, mid) == before
    ver = await pool.fetchval(
        "SELECT embed_composition_version FROM memories WHERE id = $1", mid
    )
    assert ver == EMBED_COMPOSITION_VERSION


async def test_metadata_only_update_preserves_vector(pool):
    """Consolidation-style edits (status/confidence/pinned) never touch the vector."""
    mid = await _store(pool, content="metadata edit target", topic=["lifecycle"])
    before = await _stored_vector(pool, mid)
    assert before is not None

    await update_memory(
        pool, mid,
        confidence=0.5,
        status=MemoryStatus.decayed,
        pinned=True,
    )

    assert await _stored_vector(pool, mid) == before


async def test_explicit_embedding_survives_content_change(pool):
    """Callers that recompute the vector (weft_revise-style) keep full control."""
    mid = await _store(pool, content="old body", topic=["revise"])
    supplied = await DeterministicEmbedding().embed("explicitly supplied vector")

    updated = await update_memory(
        pool, mid, content="new body", embedding=supplied
    )

    assert updated.content == "new body"
    stored = await _stored_vector(pool, mid)
    assert stored is not None
    assert stored == pytest.approx(supplied, abs=1e-5)
    ver = await pool.fetchval(
        "SELECT embed_composition_version FROM memories WHERE id = $1", mid
    )
    assert ver == EMBED_COMPOSITION_VERSION


async def test_explicit_embedding_survives_topic_change(pool):
    mid = await _store(pool, content="stable body", topic=["before"])
    supplied = await DeterministicEmbedding().embed("explicit vector for new tags")

    await update_memory(pool, mid, topic=["after"], embedding=supplied)

    stored = await _stored_vector(pool, mid)
    assert stored is not None
    assert stored == pytest.approx(supplied, abs=1e-5)


async def test_update_missing_memory_returns_none(pool):
    assert await update_memory(pool, "weft-nonexistent", content="x") is None


# --- Real-Postgres recovery via reembed_table ---


async def test_reembed_table_repairs_cleared_vector(pool):
    """After invalidation, reembed_table restores a vector of the NEW composition."""
    mid = await _store(pool, content="pre-edit body", topic=["repair"])
    await update_memory(pool, mid, content="post-edit body")
    assert await _stored_vector(pool, mid) is None

    provider = DeterministicEmbedding()
    embedded = await reembed_table(pool, "memories", provider)

    assert embedded >= 1
    stored = await _stored_vector(pool, mid)
    assert stored is not None
    expected = await provider.embed(embed_text_for_memory("post-edit body", ["repair"]))
    assert stored == pytest.approx(expected, abs=1e-5)
