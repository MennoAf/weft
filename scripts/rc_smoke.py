#!/usr/bin/env python3
"""Run a bounded, provider-free RC smoke against disposable Docker services.

The script starts only Postgres/pgvector and Redis on a private Docker network.
It never uses the default ``weft`` Compose project, host ports, or named volumes.
The application probe runs inside the supplied RC image, so the smoke validates
the installed artifact rather than the source checkout.
"""

from __future__ import annotations

import argparse
from docker_smoke import DockerSmoke, SmokeError


def probe(lab: DockerSmoke, image: str, dsn: str, phase: str, sentinel: str) -> str:
    """Run one application probe inside the RC image on the private network."""
    code = r'''
import asyncio
import importlib.metadata
import sys

import asyncpg
import weft
from weft.auth import current_user_id
from weft.db.connection import acquire
from weft.db.migrations import MIGRATIONS, run_migrations
from weft.models import MemoryCreate, MemorySource, MemoryType
from weft.store import search_by_keyword, store_memory

DSN = sys.argv[1]
PHASE = sys.argv[2]
SENTINEL = sys.argv[3]
UID = "rc-smoke-user"

async def main():
    runtime = weft.__version__
    package = importlib.metadata.version("weft-memory")
    assert runtime == package, (runtime, package)
    pool = await asyncpg.create_pool(DSN, min_size=1, max_size=2)
    applied = await run_migrations(pool)
    if PHASE == "init":
        assert len(applied) == len(MIGRATIONS), (len(applied), len(MIGRATIONS))
        current_user_id.set(UID)
        async with acquire(pool):
            await store_memory(
                pool,
                MemoryCreate(
                    type=MemoryType.fact,
                    content=SENTINEL,
                    topic=["rc-smoke"],
                    source=MemorySource.conversation,
                    project_id="rc-smoke",
                ),
                embedding=None,
            )
        print(f"phase=init version={runtime} migrations={len(applied)} write=ok")
    else:
        assert len(applied) == 0, len(applied)
        current_user_id.set(UID)
        async with acquire(pool):
            results = await search_by_keyword(
                pool,
                SENTINEL,
                limit=5,
                project_id="rc-smoke",
                user_id=UID,
            )
        assert results, "sentinel was not recalled after restart"
        assert any(row.memory.content == SENTINEL for row in results)
        print(f"phase=verify version={runtime} migrations={len(applied)} recall=ok")
    await pool.close()

asyncio.run(main())
'''
    result = lab.docker(
        "run", "--rm", "--name", lab.container(f"probe-{phase}"), "--network", lab.network,
        "-e", f"WEFT_DATABASE_URL={dsn}",
        "-e", "WEFT_REDIS_URL=redis://rc-redis:6379",
        "-e", "WEFT_TESTING=1",
        image, "/app/.venv/bin/python", "-c", code, dsn, phase, sentinel,
        timeout=120,
    )
    return result.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="RC image containing the installed Weft artifact")
    parser.add_argument("--timeout", type=float, default=90.0, help="Readiness timeout in seconds")
    args = parser.parse_args()

    try:
        with DockerSmoke("weft-rc-smoke") as lab:
            postgres = lab.container("postgres")
            redis = lab.container("redis")
            dsn = f"postgresql://weft:weft_local@{postgres}:5432/weft"
            sentinel = f"Weft RC smoke sentinel {lab.suffix}"
            lab.docker(
                "run", "-d", "--name", postgres, "--network", lab.network,
                "-e", "POSTGRES_DB=weft", "-e", "POSTGRES_USER=weft",
                "-e", "POSTGRES_PASSWORD=weft_local", "pgvector/pgvector:pg16",
                timeout=120,
            )
            lab.docker(
                "run", "-d", "--name", redis, "--network", lab.network,
                "--network-alias", "rc-redis", "redis:7-alpine",
                "redis-server", "--appendonly", "yes", timeout=120,
            )
            ready = ["pg_isready", "-h", "127.0.0.1", "-U", "weft", "-d", "weft"]
            lab.wait_for(postgres, ready, args.timeout)
            lab.wait_for(redis, ["redis-cli", "ping"], args.timeout)
            print(probe(lab, args.image, dsn, "init", sentinel), end="")
            lab.docker("restart", postgres)
            lab.wait_for(postgres, ready, args.timeout)
            print(probe(lab, args.image, dsn, "verify", sentinel), end="")
    except SmokeError as exc:
        raise SystemExit(str(exc)) from None
    print("RC Docker smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
