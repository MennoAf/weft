# Rehearse a database upgrade and rollback

The **Two-version migration compatibility** CI job runs the same check you can run locally. Use a checkout of public Weft with the release history and tags, Python 3.10+, Git, and a running Docker daemon:

```sh
python3 scripts/migration_smoke.py \
  --fixture scripts/migration_fixtures/weft-1.0.0-to-1.0.1.json \
  --evidence /tmp/weft-migration-compatibility.json
```

The runner builds each published source tree separately using its own Dockerfile and lockfile. It verifies the release refs before building and records the resolved local image IDs; these are build evidence, not claims that rebuilds of the same commit are byte-identical. Docker may need registry and package access to build the artifacts. The rehearsal itself runs on an internal Docker network with no host ports, no provider credentials, and only synthetic data. The native dump stays inside disposable Postgres; it is never uploaded. The JSON evidence goes to stdout and to `--evidence` if supplied. CI uploads that JSON, including partial phase results on failure.

## First fixture: Weft 1.0.0 → 1.0.1

| Input | Value |
| --- | --- |
| Baseline | `899390c20783383cc3b530bd72759b536c3e3029` |
| Candidate | `v1.0.1`, peeled commit `02a4ad062ba2b18b81638b127c96bd201f4db51c` |
| Database | PostgreSQL 16 with pgvector, pinned by multi-platform image digest in the fixture |
| Owner operation | Each artifact’s `weft migrate`, using the disposable database owner |
| Runtime operation | Installed MCP runtime under the restricted role with `WEFT_MIGRATION_MODE=verify` |
| Ledger | v89 already present; exactly one v79 row added, with all previous rows unchanged |
| Rollback | `restore_required`; the old runtime rejects the upgraded ledger |

A matching schema head does not establish compatibility. Both releases report v89, but before apply the candidate rejects missing v79, and afterward the baseline rejects unknown v79. Restoring the pre-upgrade dump into a fresh database must recover the original turn without the post-upgrade event. That is the recovery boundary: this rollback does not retain writes made after the dump. See [disaster recovery](disaster-recovery.md) for operations outside this disposable exercise.

## Add a release pair

Copy the version 1 JSON fixture and supply `artifacts.baseline` and `artifacts.candidate` (each with a `ref` and full `commit`), `database` (digest-pinned image, database `name` and `owner`), and `ledger` (versions required at baseline and exact versions `added`). Set `pre_apply_rejection` when the candidate is expected to refuse before apply. Select the adapter module by name under `scripts/migration_fixtures/`.

Reuse the Weft adapter where its probes fit. A new adapter exports `Adapter(lab)` and supplies:

- `migrate(image, db)` to run owner apply and return the reported versions; `seed(image, db)` to install restricted grants and capture representative baseline data; and `ledger(db)` to return all persistent fields keyed by version.
- `startup(image, db, rejection=None)`, a context manager that starts the restricted runtime and proves readiness, or verifies a nonzero exit and the declared diagnostic. Stop the runtime on context exit.
- `legacy(runtime, seed)` and `upgraded(runtime, seed)` to check baseline data and upgraded behavior. Return only safe, synthetic evidence; fail by raising on any mismatch.
- `restored(runtime, seed, upgrade)` for `restore_required`. Set `rollback.rejection` and prove the old runtime works after restore and the post-upgrade data is absent. For `in_place`, implement `compatibility(runtime, seed, upgrade)` instead: the old runtime must start on the upgraded database and pass that probe without a restore.

Use `lab.container()` to track any additional containers, and bounded `lab.docker()` calls. Never add connection strings, credentials, raw subprocess output, or dump content to the evidence or to a `SmokeError` message. The runner stays unchanged when adding a fixture; pass the new fixture path locally or select it in the existing CI job.
