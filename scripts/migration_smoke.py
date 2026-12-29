#!/usr/bin/env python3
"""Exercise a versioned two-release migration fixture against disposable Postgres."""

import argparse
import importlib
import json
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from docker_smoke import DockerSmoke, SmokeError

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise SmokeError(message)


class Evidence:
    def __init__(self):
        self.data = {"evidence_version": 1, "status": "failed", "phases": {}}
        self.current = "fixture"

    @contextmanager
    def phase(self, name):
        self.current = name
        phase = self.data["phases"][name] = {"status": "failed"}
        started = time.monotonic()
        print(f"Migration smoke: {name}", file=sys.stderr, flush=True)
        try:
            yield phase
            phase["status"] = "passed"
        finally:
            phase["seconds"] = round(time.monotonic() - started, 3)


class MigrationLab(DockerSmoke):
    def __init__(self, fixture):
        super().__init__("migration-smoke", internal=True)
        self.fixture = fixture
        self.database = fixture["database"]["name"]
        self.owner = fixture["database"]["owner"]
        self.password = secrets.token_hex(20)
        self.postgres = self.container("postgres")

    def start_postgres(self):
        image = self.fixture["database"]["image"]
        self.docker("pull", image, timeout=120)
        self.docker(
            "run", "--pull=never", "-d", "--name", self.postgres, "--network", self.network,
            "-e", f"POSTGRES_DB={self.database}", "-e", f"POSTGRES_USER={self.owner}",
            "-e", f"POSTGRES_PASSWORD={self.password}", image,
        )
        # TCP skips the temporary socket-only server used by the image's init script.
        self.wait_for(self.postgres, ["pg_isready", "-h", "127.0.0.1", "-U", self.owner], 45)
        return self.image_id(image)

    def image_id(self, ref):
        image_id = self.docker("image", "inspect", "--format", "{{.Id}}", ref).stdout.strip()
        require(re.fullmatch(r"sha256:[0-9a-f]{64}", image_id), "Missing resolved image ID")
        return image_id

    def build(self, name, artifact):
        ref, commit = artifact["ref"], artifact["commit"]
        require(re.fullmatch(r"[0-9a-f]{40}", commit), "Artifact commit must be pinned")
        resolved = subprocess.run(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
            cwd=ROOT, text=True, capture_output=True, timeout=10,
        )
        require(resolved.returncode == 0 and resolved.stdout.strip() == commit,
                f"{name} ref does not resolve to its pinned commit")
        tag = f"{self.network}:{name}"
        self.image_tags.append(tag)
        # Archive only the pinned tree: never build from the invoking checkout.
        with tempfile.TemporaryFile() as archive:
            subprocess.run(["git", "archive", commit], cwd=ROOT, stdout=archive,
                           stderr=subprocess.PIPE, check=True, timeout=30)
            archive.seek(0)
            subprocess.run(
                ["docker", "build", "--label", f"org.opencontainers.image.revision={commit}",
                 "-t", tag, "-"], stdin=archive, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                check=True, timeout=240,
            )
        return self.image_id(tag)

    def dump(self):
        self.docker("exec", self.postgres, "pg_dump", "-U", self.owner, "-Fc",
                    "-f", "/tmp/pre-upgrade.dump", self.database, timeout=45)

    def restore(self):
        db = "migration_restored"
        self.docker("exec", self.postgres, "createdb", "-U", self.owner, "-T", "template0", db)
        self.docker("exec", self.postgres, "pg_restore", "--exit-on-error", "--single-transaction",
                    "-U", self.owner, "-d", db, "/tmp/pre-upgrade.dump", timeout=60)
        return db


def rehearse(lab, app, fixture, old, new, evidence):
    db = lab.database
    policy = fixture["rollback"]["policy"]
    expected_delta = sorted(fixture["ledger"]["added"])
    with evidence.phase("baseline") as phase:
        phase["owner_applied"] = app.migrate(old, db)
        seed = app.seed(old, db)
        before = app.ledger(db)
        phase["ledger_versions"] = sorted(before)
        require(sorted(phase["owner_applied"]) == sorted(before), "Baseline apply report differs from ledger")
        require(set(fixture["ledger"]["baseline_present"]) <= before.keys(), "Baseline ledger is missing required versions")
        require(not before.keys() & set(expected_delta), "Baseline ledger already includes candidate versions")
        with app.startup(old, db) as runtime:
            phase["startup"] = "ready"
            phase["legacy"] = app.legacy(runtime, seed)
    if policy == "restore_required":
        with evidence.phase("pre_upgrade_dump"):
            lab.dump()
    with evidence.phase("upgrade") as phase:
        rejection = fixture.get("pre_apply_rejection")
        if rejection is not None:
            with app.startup(new, db, rejection):
                phase["pre_apply_startup"] = {"outcome": "rejected", "diagnostic": rejection}
        phase["owner_applied"] = app.migrate(new, db)
        after = app.ledger(db)
        diff = phase["ledger_diff"] = {
            "added": sorted(after.keys() - before.keys()),
            "removed": sorted(before.keys() - after.keys()),
            "changed": sorted(k for k in before.keys() & after.keys() if before[k] != after[k]),
        }
        require(sorted(phase["owner_applied"]) == expected_delta, "Unexpected candidate apply report")
        require(diff == {"added": expected_delta, "removed": [], "changed": []}, "Unexpected ledger change")
        phase["repeat_owner_applied"] = app.migrate(new, db)
        require(phase["repeat_owner_applied"] == [] and app.ledger(db) == after, "Repeat apply changed the ledger")
    with evidence.phase("upgraded_behavior") as phase:
        with app.startup(new, db) as runtime:
            phase["startup"] = "ready"
            phase["legacy"] = app.legacy(runtime, seed)
            upgrade = phase["candidate_probe"] = app.upgraded(runtime, seed)
    with evidence.phase("rollback") as phase:
        if policy == "restore_required":
            rejection = fixture["rollback"]["rejection"]
            with app.startup(old, db, rejection):
                phase["upgraded_startup"] = {"outcome": "rejected", "diagnostic": rejection}
            restored = lab.restore()
            require(app.ledger(restored) == before, "Restored ledger differs from baseline")
            phase["restored_ledger_matches"] = True
            with app.startup(old, restored) as runtime:
                phase["restored_startup"] = "ready"
                phase["restore_probe"] = app.restored(runtime, seed, upgrade)
        else:
            with app.startup(old, db) as runtime:
                phase["upgraded_startup"] = {"outcome": "ready"}
                phase["compatibility_probe"] = app.compatibility(runtime, seed, upgrade)


def run(path, evidence):
    with evidence.phase("fixture"):
        fixture = json.loads(path.read_text())
        require(fixture["fixture_version"] == 1, "Unsupported fixture version")
        policy = fixture["rollback"]["policy"]
        require(policy in ("in_place", "restore_required"), "Unknown rollback policy")
        if policy == "restore_required":
            require(fixture["rollback"].get("rejection"), "Missing expected rollback rejection")
        database = fixture["database"]
        require(database["name"] != "migration_restored", "Database name reserved for restore")
        require(re.fullmatch(r"[\w./:-]+@sha256:[0-9a-f]{64}", database["image"]), "Database image must be digest-pinned")
        adapter = importlib.import_module(f"migration_fixtures.{fixture['adapter']}").Adapter
        evidence.data.update(fixture=fixture["name"], rollback_policy=policy, artifacts={})
    with MigrationLab(fixture) as lab:
        for name in ("baseline", "candidate"):
            artifact = fixture["artifacts"][name]
            with evidence.phase(f"build_{name}"):
                evidence.data["artifacts"][name] = {
                    "ref": artifact["ref"], "commit": artifact["commit"], "image_id": lab.build(name, artifact),
                }
        with evidence.phase("postgres"):
            evidence.data["postgres"] = {"ref": database["image"], "image_id": lab.start_postgres()}
        rehearse(lab, adapter(lab), fixture, evidence.data["artifacts"]["baseline"]["image_id"],
                 evidence.data["artifacts"]["candidate"]["image_id"], evidence)
        evidence.current = "cleanup"


def interrupted(signum, frame):
    raise SmokeError("Migration smoke interrupted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, help="Also write the report as a JSON file")
    args = parser.parse_args()
    evidence = Evidence()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGALRM, interrupted)
    # Leave time within the CI job for checkout, cleanup and evidence upload.
    signal.alarm(780)
    try:
        run(args.fixture, evidence)
        evidence.data["status"] = "passed"
    except SmokeError as exc:
        evidence.data["error"] = {"phase": evidence.current, "reason": str(exc)}
    except (Exception, KeyboardInterrupt) as exc:
        # Subprocess exceptions, raw logs and probe responses can contain credentials.
        evidence.data["error"] = {"phase": evidence.current, "reason": type(exc).__name__}
    report = json.dumps(evidence.data, indent=2)
    print(report)
    if args.evidence:
        args.evidence.write_text(report + "\n")
    return int(evidence.data["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
