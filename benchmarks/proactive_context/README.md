# Proactive context: synthetic baseline

This benchmark checks what the existing Weft startup and task-time context builders surface against synthetic project checkpoints. It does not change their behavior. The separate MCP smoke test checks whether a source shown at startup is delivered again on the next call from the same client.

The benchmark is about selection: useful, irrelevant, stale, and repeated context; correct silence; output size; and local execution time. It is not evidence that context reached an agent before it acted, or that these cases represent live usage. The synthetic fixtures can be shared; private session data and any future reports derived from it must stay outside Git and external providers. The runner takes no DSN; it creates and disposes of its own pgvector test container.

```sh
uv run python -m benchmarks.proactive_context.run
uv run pytest -q -s tests/test_proactive_context_replay.py tests/test_proactive_context_mcp.py
```

Docker and the `pgvector/pgvector:pg16` image are required. The runner uses a deterministic word-overlap embedder, disables cross-project search, and runs from a temporary non-repository directory. It measures the full serialized response size using Weft's token estimate, not provider billing. Fixture timestamps are frozen; age calculations still use the runtime clock. The two-call smoke prints its observations without requiring duplication to remain a feature.
