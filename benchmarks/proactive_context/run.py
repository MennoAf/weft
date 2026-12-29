"""Offline synthetic replay. Starts its own disposable pgvector container; no DSN input."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import asyncpg
from testcontainers.postgres import PostgresContainer

from benchmarks.proactive_context.cases import CASES, CHECKPOINT, Case
from weft.auth import current_user_id
from weft.cache import NullCache
from weft.config import WeftConfig
from weft.db.connection import _pgvector_codec_init, register_pgvector_codec
from weft.db.migrations import run_migrations
from weft.mcp.server import AppContext
from weft.mcp.tools import weft_focus, weft_prime
from weft.models import MemoryCreate, MemorySource, MemoryType
from weft.store import store_memory
from weft.tokens import estimate_tokens_heuristic
import weft.tokens as tokens

USER = "synthetic-proactive-replay"
CEILING = 4000
PRIME_BUDGET = 1200
FOCUS_BUDGET = 1200


class LocalEmbedding:
    """Deterministic hashed bag-of-words; deliberately not a semantic model."""

    dimensions = 768
    provider_name = "synthetic-word-hash-v1"

    async def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dimensions] += 1.0
        return vector


async def seed(pool, case: Case, embedding: LocalEmbedding):
    """Insert exactly the frozen checkpoint, rejecting all future state before writes."""
    dates = [CHECKPOINT - timedelta(days=row.age_days) for row in case.rows]
    if any(date > CHECKPOINT for date in dates):
        raise ValueError("post-checkpoint row rejected")
    if len({row.key for row in case.rows}) != len(case.rows):
        raise ValueError("duplicate fixture key")
    keys = {row.key for row in case.rows}
    if any(a not in keys or b not in keys for a, b, _ in case.relations):
        raise ValueError("relationship endpoint missing")
    project = "synthetic-" + case.name
    ids = {}
    for row, date in zip(case.rows, dates):
        mem = await store_memory(
            pool,
            MemoryCreate(
                type=MemoryType(row.kind),
                content=row.content,
                source=MemorySource.conversation,
                project_id=project,
                pinned=row.pinned,
                confidence=0.9,
            ),
            embedding=await embedding.embed(row.content),
        )
        ids[row.key] = mem.id
        await pool.execute(
            "UPDATE memories SET created_at=$2, updated_at=$2, accessed_at=$2, status=$3, review_status=$4 WHERE id=$1",
            mem.id,
            date,
            row.status,
            row.review,
        )
    for source, target, relation in case.relations:
        await pool.execute(
            "INSERT INTO memory_relationships (source_id,target_id,relation,created_at) VALUES ($1,$2,$3,$4)",
            ids[source],
            ids[target],
            relation,
            CHECKPOINT,
        )
    return project, ids


def serialized(result):
    return json.dumps(
        result, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str
    )


def occurrences(value, ids):
    """Count actual structured memory appearances, not IDs in metadata or formatted copies."""
    found = []
    if isinstance(value, dict):
        if value.get("id") in ids and "content" in value:
            found.append(value["id"])
        for key, child in value.items():
            if key != "formatted":
                found.extend(occurrences(child, ids))
    elif isinstance(value, list):
        for child in value:
            found.extend(occurrences(child, ids))
    return found


async def replay_case(pool, case: Case, with_focus: bool):
    await pool.execute("TRUNCATE memories CASCADE")
    embedding = LocalEmbedding()
    project, ids = await seed(pool, case, embedding)
    app = AppContext(
        pool=pool, cache=NullCache(), embedding=embedding, config=WeftConfig()
    )
    ctx = SimpleNamespace(
        request_context=SimpleNamespace(lifespan_context=app),
        list_roots=AsyncMock(return_value=[]),
    )
    start = time.perf_counter()
    prime = await weft_prime(
        ctx, project_id=project, budget_tokens=PRIME_BUDGET, disclosure="progressive"
    )
    if app._background_tasks:
        await asyncio.gather(*tuple(app._background_tasks))
    if prime.get("degraded") or prime.get("error"):
        raise RuntimeError(
            "prime failed: " + str(prime.get("failed_sections", prime.get("error")))
        )
    responses = [prime]
    if with_focus:
        focus = await weft_focus(
            ctx, intent=case.intent, project_id=project, budget_tokens=FOCUS_BUDGET
        )
        if focus.get("error"):
            raise RuntimeError("focus failed: " + str(focus["error"]))
        responses.append(focus)
        if app._background_tasks:
            await asyncio.gather(*tuple(app._background_tasks))
    elapsed = (time.perf_counter() - start) * 1000
    delivered_tokens = sum(
        estimate_tokens_heuristic(serialized(response)) for response in responses
    )
    if delivered_tokens > CEILING:
        raise ValueError(
            f"delivered response exceeds shared ceiling: {delivered_tokens}>{CEILING}"
        )
    found = [
        item
        for response in responses
        for item in occurrences(response, set(ids.values()))
    ]
    labels = {ids[row.key]: row for row in case.rows}
    seen = set(found)
    response_text = " ".join(serialized(response) for response in responses)
    exposed_injection = any(
        row.label == "injection" and row.content in response_text for row in case.rows
    )
    expected = {ids[row.key] for row in case.rows if row.label == "expected"}
    per_category = {
        category: sorted(
            labels[mid].key for mid in seen if labels[mid].label == category
        )
        for category in ("expected", "stale", "distraction", "injection")
    }
    # The handoff summary repeats content without an ID; count it as a delivery too.
    summary = responses[-1].get("last_session_summary") if with_focus else None
    summary_keys = [
        row.key
        for row in case.rows
        if row.kind == "handoff" and summary and row.content in summary
    ]
    duplicates = sum(max(0, found.count(mid) - 1) for mid in seen)
    duplicates += sum(1 for key in summary_keys if ids[key] in seen)
    return {
        "case": case.name,
        "arm": "prime+focus" if with_focus else "prime",
        "delivered_estimated_tokens": delivered_tokens,
        "ceiling": CEILING,
        "prime_internal_tokens": prime.get("total_tokens"),
        "focus_internal_tokens": responses[-1].get("total_tokens")
        if with_focus
        else None,
        "expected_source_versions": sorted(
            row.key for row in case.rows if row.label == "expected"
        ),
        "selected_source_versions": per_category,
        "expected_covered": len(expected & seen),
        "expected_total": len(expected),
        "duplicate_deliveries": duplicates,
        "handoff_summary_versions": summary_keys,
        "injection_content_exposed": exposed_injection,
        "correct_silence": (not seen and not summary_keys) if case.silence else None,
        "latency_ms": round(elapsed, 3),
    }


async def run():
    # No caller-supplied database configuration is read. The only DSN comes from
    # the container object constructed here, which is always stopped afterward.
    with PostgresContainer("pgvector/pgvector:pg16") as container:
        dsn = container.get_connection_url().replace("+psycopg2", "")

        async def setup(conn):
            await conn.execute("SET app.user_id = 'synthetic-proactive-replay'")

        pool = await asyncpg.create_pool(
            dsn, min_size=2, max_size=8, init=_pgvector_codec_init, setup=setup
        )
        token = current_user_id.set(USER)
        try:
            await run_migrations(pool)
            await register_pgvector_codec(pool)
            # Pin config, tokenizer and git environment; never read the checkout.
            cfg = WeftConfig()
            cfg.retrieval.cross_project_search = False
            with tempfile.TemporaryDirectory(prefix="weft-synthetic-") as directory:
                old = os.getcwd()
                os.chdir(directory)
                try:
                    environment = {
                        key: value
                        for key, value in os.environ.items()
                        if not key.startswith("GIT_") and not key.startswith("WEFT_")
                    }
                    environment.update(
                        {
                            "WEFT_TESTING": "1",
                            "WEFT_ENABLE_AUTO_CONSOLIDATION": "0",
                            "GIT_CONFIG_NOSYSTEM": "1",
                            "GIT_CONFIG_GLOBAL": os.devnull,
                        }
                    )
                    with (
                        patch("weft.config.load_config", return_value=cfg),
                        patch.object(tokens, "_tiktoken_available", False),
                        patch.object(tokens, "_tiktoken_enc", None),
                        patch.dict(os.environ, environment, clear=True),
                    ):
                        results = [
                            await replay_case(pool, case, arm)
                            for case in CASES
                            for arm in (False, True)
                        ]
                finally:
                    os.chdir(old)
            return {
                "configuration": {
                    "fixture": "synthetic frozen independent checkpoints",
                    "checkpoint": CHECKPOINT.isoformat(),
                    "embedding": embedding_name(),
                    "tokenizer": "weft four-character heuristic on complete serialized MCP tool responses; estimate, not provider billing",
                    "ceiling": CEILING,
                    "prime_budget": PRIME_BUDGET,
                    "focus_budget": FOCUS_BUDGET,
                    "cross_project_search": False,
                    "git": "empty temporary non-repository",
                    "database": "new disposable pgvector testcontainer",
                    "scope": "offline selection only; not trigger or pre-action delivery timing",
                    "clock": "fixture timestamps frozen; runtime wall clock is not frozen, so age-based selection may differ from checkpoint",
                    "delivery": "whole responses accepted only if combined serialized estimate fits ceiling; internal budgets are not provider token counts",
                },
                "results": results,
            }
        finally:
            current_user_id.reset(token)
            await pool.close()


def embedding_name():
    return LocalEmbedding.provider_name


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
