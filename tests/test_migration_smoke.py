"""Exercise runner policy branches without building or starting Docker."""

from contextlib import contextmanager
from pathlib import Path

import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import migration_smoke

    yield migration_smoke


class App:
    def __init__(self, *, changed=False):
        self.rows = {}
        self.changed = changed
        self.startups = []

    def migrate(self, image, db):
        if image == "old":
            self.rows[89] = {"applied_at": "before"}
            return [89]
        if 79 in self.rows:
            return []
        self.rows[79] = {"applied_at": "after"}
        if self.changed:
            self.rows[89]["applied_at"] = "after"
        return [79]

    def seed(self, image, db):
        return {"turn_id": "legacy"}

    def ledger(self, db):
        return {version: row.copy() for version, row in self.rows.items()}

    @contextmanager
    def startup(self, image, db, rejection=None):
        self.startups.append((image, db, rejection))
        yield image

    def legacy(self, runtime, seed):
        return {"read": seed["turn_id"]}

    def upgraded(self, runtime, seed):
        return {"new_turn": "candidate"}

    def compatibility(self, runtime, seed, upgrade):
        assert runtime == "old" and upgrade["new_turn"] == "candidate"
        return self.legacy(runtime, seed)


class InPlaceLab:
    database = "upgraded-db"
    # No dump/restore methods: in-place success must not use them.


@pytest.fixture
def in_place():
    return {"rollback": {"policy": "in_place"}, "ledger": {"baseline_present": [89], "added": [79]}}


def test_in_place_runs_previous_runtime_and_compatibility_probe(runner, in_place):
    app = App()
    evidence = runner.Evidence()
    runner.rehearse(InPlaceLab(), app, in_place, "old", "new", evidence)
    assert app.startups[-1] == ("old", InPlaceLab.database, None)
    rollback = evidence.data["phases"]["rollback"]
    assert rollback["upgraded_startup"] == {"outcome": "ready"}
    assert rollback["compatibility_probe"] == {"read": "legacy"}


def test_row_mutation_fails_even_when_version_delta_matches(runner, in_place):
    evidence = runner.Evidence()
    with pytest.raises(runner.SmokeError, match="Unexpected ledger change"):
        runner.rehearse(InPlaceLab(), App(changed=True), in_place, "old", "new", evidence)
    assert evidence.data["phases"]["upgrade"]["ledger_diff"] == {"added": [79], "removed": [], "changed": [89]}
    assert "rollback" not in evidence.data["phases"]
