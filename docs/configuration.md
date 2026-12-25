# Configuration

Weft uses four-layer configuration with increasing precedence:

1. **Defaults** built into code
2. **TOML file** at `~/.weft/config.toml`
3. **Project YAML** at `.weft/config.yaml` in your project directory
4. **Environment variables** (highest precedence)

To inspect what's actually in effect: `weft config show` prints the resolved config plus the source of each value.

## Environment variables

| Variable | Description | Default |
|----------|-------------|---------|
| `WEFT_DATABASE_URL` | PostgreSQL connection string | `postgresql://weft:weft_local@localhost:5433/weft` |
| `WEFT_REDIS_URL` | Redis connection string | `redis://localhost:6380` |
| `WEFT_EMBEDDING_PROVIDER` | Embedding provider | `fastembed` |
| `WEFT_EMBEDDING_MODEL` | Embedding model | `BAAI/bge-small-en-v1.5` |
| `WEFT_EMBEDDING_DIMENSIONS` | Embedding vector width | `768` |
| `WEFT_LOG_LEVEL` | Log level | `INFO` |
| `WEFT_MIGRATION_MODE` | `apply` runs owner-managed DDL; `verify` performs a read-only exact migration-version check for restricted hosted runtimes | `apply` |
| `WEFT_API_KEY` | Hosted-server bearer (legacy — auto-bootstraps a token row at startup; see [authentication](user-identity.md)) | unset |
| `WEFT_DEFAULT_USER_ID` | UUID the legacy bootstrap row binds to. Required for the `weft_api_key` path and owner-scoped integrations such as Slack sync and the daily brief. The recall-canary scheduler discovers and audits owners independently. Also the trusted deployment-owner fallback for the scheduled cost enforcement cycle (see `WEFT_COST_ENFORCEMENT_OWNER_USER_IDS`). | unset |
| `WEFT_COST_ENFORCEMENT_OWNER_USER_IDS` | Comma-separated owner user IDs the scheduled cost enforcement cycle enforces (explicit operator-configured owner source; takes precedence over `WEFT_DEFAULT_USER_ID`). The SYSTEM_GLOBAL sentinel is never treated as an owner. When neither this nor `WEFT_DEFAULT_USER_ID` yields an owner, the cycle fails visibly and the loop disables itself with a logged error — it never silently enforces nothing. Owners are never discovered from the database (RLS makes a cross-user read invisible to a restricted runtime role and silently bypassing for a table-owner role). Limit: only spend recorded under configured owner IDs is enforced. | unset |
| `WEFT_OAUTH_ENABLED` | Enable Supabase JWT fallback when the bearer doesn't match a token row | `0` |
| `SUPABASE_JWT_AUDIENCE` | Expected `aud` claim when verifying Supabase JWTs (JWKS and HS256 modes; see [user identity](user-identity.md)) | `authenticated` |
| `WEFT_USER_ID` | Override the local user identity for this process | unset |
| `WEFT_CREDENTIAL_GUARD_ENABLED` | Flags new memory inserts containing credential-shaped text for supervisor review, regardless of caller mode. Set to `0`, `false`, `no`, or `off` (case-insensitive; surrounding whitespace ignored) to disable. This controls recall visibility only: it does not mask, reject, or prevent storage of secrets. Deduplication, merges, and other write paths may bypass the guard. Rotate any exposed credentials. | on |
| `WEFT_SESSION_IDLE_TIMEOUT` | Seconds of inactivity before a stateful MCP streamable-HTTP session is evicted. Unset/blank → `1800`; `0` disables eviction (sessions live until the client sends DELETE); malformed, negative, or non-finite values fail startup. Applied on HTTP launches before the app is built; stdio is unaffected and no hot reload — restart to change. | `1800` |
| `WEFT_POOL_RECOVERY_EXIT_ATTEMPTS` | Positive integer: exit with status 1 after this many consecutive failed database pool replacements. Only enable with a process supervisor that restarts Weft. Unset or invalid values keep retrying on the five-minute recovery interval. | unset |
| `WEFT_ENABLE_AUTO_CONSOLIDATION` | Opt-in: when set to exactly `1`, `weft_prime` schedules background consolidation as before. Otherwise the MCP server leaves consolidation to a scheduled `weft auto-consolidate` job run out-of-band (give the job the owner identity and database configuration it needs). | off |

When Supabase JWT verification is configured (`SUPABASE_JWKS_URL`, `SUPABASE_URL`, or `SUPABASE_JWT_SECRET`), Weft rejects tokens whose `aud` claim is missing or doesn't match `SUPABASE_JWT_AUDIENCE`. Supabase puts `aud: "authenticated"` on logged-in user access tokens (see the [JWT claims reference](https://supabase.com/docs/guides/auth/jwt-fields)), so the default accepts standard user tokens while tokens minted for other services on the same Supabase project are rejected. Override the variable only if your deployment mints tokens with a custom audience.

## Configurable keys

Set via `weft config set <key> <value>`:

```
project_name                    Project identifier
log_level                       Logging level
database.url                    PostgreSQL URL
database.pool_min_size          Connection pool minimum
database.pool_max_size          Connection pool maximum
redis.url                       Redis URL
embedding.provider              fastembed | openai | google
embedding.model                 Model name
embedding.dimensions            Vector dimensions
embedding.batch_size            Batch size for bulk embedding
retrieval.default_top_k         Default result count
retrieval.similarity_threshold  Minimum similarity for results
retrieval.context_budget_tokens Default token budget
decay.enabled                   Legacy configuration field; automatic destructive decay is disabled
decay.half_life_days            Review-score recency half-life in days
decay.floor_score               Minimum review score used to propose candidates
```

## Embedding providers

| Provider | Install | Notes |
|----------|---------|-------|
| `fastembed` | included | Local inference, no API key needed. Default: `BAAI/bge-small-en-v1.5` (384d). Best for getting started. |
| `openai` | included | Requires `OPENAI_API_KEY`. Default: `text-embedding-3-small` (768d). Recommended for production. |
| `google` | `pip install google-generativeai` | Requires `GOOGLE_API_KEY`. |

### Text-generation provider routing

LLM-powered features use the provider-neutral text-generation seam in
`weft.text_generation`. The default provider is `openai`, and models are
bring-your-own: no model is assumed for non-Anthropic providers. The provider
and logical role models can be configured without editing feature code:

```toml
[text_generation]
provider = "openai"
model = "your-model-id"          # one model for every role

[text_generation.models]          # optional per-role overrides
ingest_classifier = "another-model-id"
```

Environment variables override TOML values:

- `WEFT_TEXT_PROVIDER`
- `WEFT_TEXT_MODEL` (provider-level default for all roles)
- `WEFT_TEXT_MODEL_INGEST_CLASSIFIER`
- `WEFT_TEXT_MODEL_CODEBASE_SUMMARY`
- `WEFT_TEXT_MODEL_CODEBASE_ARCHITECTURE`
- `WEFT_TEXT_MODEL_QUARANTINE_REVIEW`
- `WEFT_TEXT_MODEL_BELIEF_DETECTOR`
- `WEFT_TEXT_MODEL_TOPIC_SYNTHESIS`
- `WEFT_TEXT_MODEL_REPLAY_AGGREGATE`

When a non-Anthropic provider has no model configured for a role, feature
code raises an actionable error naming the missing setting instead of
assuming a model name. The `anthropic` provider keeps its legacy Haiku
defaults for backward compatibility.

Provider adapters are opt-in and must preserve each feature's existing
bounded-call, parsing, and fail-closed behavior. Selecting an unregistered
provider fails explicitly; this is intentional until a provider has an
implemented adapter and role-specific quality/safety evidence.

The OpenAI text-generation adapter uses the Responses API and is available
through the optional `openai` extra. It reads `OPENAI_API_KEY`; the SDK client
uses bounded defaults of 30 seconds and two retries, configurable with
`WEFT_OPENAI_TEXT_TIMEOUT` and `WEFT_OPENAI_TEXT_RETRIES`. OpenAI's SDK owns
eligible transient retries (including 429 `slow_down` and 503 model overload),
so Weft does not add a second retry loop. Authentication, quota, billing, and
spend-limit failures are not retryable. Responses requests set `store = false`
and normalize `output_text`; structured output can be supplied through the
provider-neutral `GenerationRequest.response_format` field.

For example, to point the configurable roles at one OpenAI model after
installing the extra:

```bash
uv sync --extra openai
export OPENAI_API_KEY=...
export WEFT_TEXT_PROVIDER=openai
export WEFT_TEXT_MODEL=gpt-6-luna
```

Do not use this switch as production approval for quarantine review, belief
detection, topic synthesis, or replay aggregation. Those roles remain on the
validated default until provider-specific safety and quality benchmarks pass.

Switch providers with `weft config set text_generation.provider <name>`. Note that switching providers after data is ingested will leave existing embeddings in the old vector space until re-embedded — use the bundled `weft re-embed` workflow.

## Infrastructure

`docker-compose.weft.yml` (run via `weft up`) provides:

- **PostgreSQL 16** with pgvector extension on port 5433
- **Redis 7** with append-only persistence on port 6380

Both services include health checks. Data persists in named Docker volumes (`weft-postgres-data`, `weft-redis-data`) — these survive `weft down` and `docker compose down`. They're cleared only by `docker volume rm`.

If you want to run against externally-managed Postgres + Redis, set `WEFT_DATABASE_URL` and `WEFT_REDIS_URL` and skip `weft up`. Migrations still run automatically on first MCP-server boot if the database is reachable.

## Production deployment boundary

Production Fly deploys must come from a clean checkout at exactly one approved
remote tag matching `production-YYYY-MM-DD` (an optional suffix is allowed,
for example `production-2026-09-03-hotfix`). The tag must point to `HEAD` and
must resolve to the same commit on `origin`. A production tag may intentionally
lag `main` while an RC is being reviewed; a synchronized `main` is not itself
production approval. Do not deploy from an RC, benchmark, recovery, or dirty
development worktree.

To prepare an approved deployment ref, an operator should first review and
verify the candidate commit, create the production tag in the hosting system,
push the tag to `origin`, fetch it locally, and check out the tag in detached
HEAD mode. Tag creation and the deployment itself remain explicit operator
actions; this repository does not contain credentials or automate approval.

Run the guarded wrapper from the repository root while checked out at the
approved tag:

```bash
git fetch origin --tags
git checkout --detach production-YYYY-MM-DD
./scripts/deploy_production.sh
```

The guard requires the exact `weft-mcp` Fly app configuration, an approved tag
at `HEAD` that is also present on `origin`, rejects dirty or untracked deploy-ref
content, rejects generated benchmark data/snapshots/runs/results, rejects Git
blobs over GitHub's 100 MB limit, and confirms that the Dockerfile does not
copy benchmark content into the image. Internal benchmark source and RC work
belong on separate branches or worktrees and must never be the production deploy
ref. Leave production on the known-good recovery image until the RC has passed
review and a new production tag is explicitly approved.

## Production deploy: embedding provider

The MCP server resolves its embedding provider at boot. Set these variables on
the hosting environment **before** deploying, and keep them identical for the
lifetime of a corpus — vectors written under one provider/model/dimensions are
not comparable with vectors from another:

| Variable | Example | Notes |
|----------|---------|-------|
| `WEFT_EMBEDDING_PROVIDER` | `openai` | `fastembed` (default, no API key), `openai`, `google` |
| `WEFT_EMBEDDING_MODEL` | `text-embedding-3-small` | Must match the model that produced the stored vectors |
| `WEFT_EMBEDDING_DIMENSIONS` | `768` | Must match the width of the stored `vector` columns |

OpenAI example, matching a corpus embedded with `text-embedding-3-small` at 768
dimensions:

```bash
fly secrets set WEFT_EMBEDDING_PROVIDER=openai \
    WEFT_EMBEDDING_MODEL=text-embedding-3-small \
    WEFT_EMBEDDING_DIMENSIONS=768 \
    OPENAI_API_KEY=...
```

The image must include the provider's optional dependency. The shipped
`Dockerfile` installs every extra (`uv sync --no-dev --frozen --all-extras`),
so any built-in provider works out of the box; if you build your own image,
keep that flag — otherwise `WEFT_EMBEDDING_PROVIDER=openai` aborts startup with
`Embedding provider 'openai' is unavailable or unknown. Install the matching
optional dependency`.

At startup the server records the configured provider/model/dimensions as a
real row in `embedding_profiles` and points `embedding_profile_state` at it,
moving off the v75 `legacy` placeholder (the placeholder row is never
rewritten). If you boot **without** setting `WEFT_EMBEDDING_PROVIDER` while
the active profile is still the `legacy` placeholder, startup logs a loud
warning — treat it as a deploy blocker, not noise: the stored corpus may have
been embedded by a different provider, in which case vector recall degrades
until the environment matches the model that produced the vectors. Switching
providers after data exists requires a full re-embed (see `weft re-embed`).

### Bluegreen deploys with a Supabase session-mode pooler

If `DATABASE_URL` points at a Supabase **session-mode** pooler, the pooler
caps concurrent client sessions (observed in production: `EMAXCONNSESSION`
with pool size 15). A default bluegreen deploy starts the new machine while
the old machine still holds its pool, so the new machine cannot obtain
sessions and fails its health checks. Either deploy with

```bash
fly deploy --strategy=immediate
```

so the old machine is replaced instead of overlapped, or stop the old machine
first (`fly machine stop <machine-id>`) to free the session budget.
