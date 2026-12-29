"""Weft fixture for the public two-version PostgreSQL migration rehearsal."""

from __future__ import annotations

import json
import re
import secrets
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from urllib.parse import quote

from docker_smoke import SmokeError


_PYTHON = "/app/.venv/bin/python"
_PROJECT = "fixture-weft-migration"
_OTHER_PROJECT = "fixture-weft-other-project"
_USER = "b351cc04-7a76-4542-845a-e988b5c04980"
_LEGACY_CONTENT = "Migration fixture: the periwinkle telescope is in the observatory."
_CANDIDATE_CONTENT = "Migration fixture: the apricot sextant arrived after the backup."
_SESSION = "fixture:weft:migration:candidate"
_EVENT = "fixture:weft:migration:turn-1"
_CONTRACT = "wick.weft.turn.contract.v1"
_REJECTION_RE = re.compile(
    r"(?:^|RuntimeError: )Database migration verification failed: "
    r"(?P<detail>(?:pending versions|unknown applied versions)=\[\d+(?:, \d+)*\])"
    r"\. Run owner-managed migrations before restarting Weft\.$",
    re.MULTILINE,
)

# Execute inside the runtime image: the real installed SDK, the real HTTP
# endpoint, no host ports, and no host Python dependency beyond the stdlib.
_MCP_CLIENT = """
import asyncio
import json
import os
import sys

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

async def main():
    request = json.load(sys.stdin)
    headers = {"Authorization": "Bearer " + os.environ["WEFT_API_KEY"]}
    async with httpx.AsyncClient(headers=headers, timeout=8, trust_env=False) as http:
        async with streamable_http_client("http://127.0.0.1:8000/mcp", http_client=http) as streams:
            async with ClientSession(*streams[:2]) as session:
                await session.initialize()
                if request is None:
                    result = await session.list_tools()
                    return {"ready": any(tool.name == "weft_episode_context" for tool in result.tools)}
                name, arguments = request
                result = await session.call_tool(name, arguments)
                if result.isError:
                    raise RuntimeError("MCP tool call failed")
                if result.structuredContent is not None:
                    return result.structuredContent
                return json.loads(result.content[0].text)

print(json.dumps(asyncio.run(main())))
"""


# Exercise the actual OpenAI client without credentials or an external service.
# This endpoint implements only the fixture's embedding dependency.
_RUNTIME_ENTRY = """
import json
import runpy
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Embeddings(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/embeddings":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        texts = request["input"]
        if isinstance(texts, str):
            texts = [texts]
        vector = [1.0] + [0.0] * (int(request["dimensions"]) - 1)
        body = json.dumps({
            "object": "list", "model": request["model"],
            "data": [{"object": "embedding", "index": i, "embedding": vector}
                     for i, _ in enumerate(texts)],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass

server = ThreadingHTTPServer(("127.0.0.1", 8001), Embeddings)
threading.Thread(target=server.serve_forever, daemon=True).start()
runpy.run_module("weft.mcp", run_name="__main__")
"""


@dataclass(frozen=True)
class _Runtime:
    container: str
    database: str


def _require(condition, message):
    if not condition:
        raise SmokeError(f"Weft fixture: {message}")


def _json(text, phase):
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        raise SmokeError(f"Weft fixture: invalid JSON in {phase}") from None


def _fixture_id(value):
    # Weft uses short prefixed IDs, rather than UUIDs, for episodes and turns.
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", value) is not None


def _error_code(result):
    error = result.get("error")
    return error.get("code") if isinstance(error, dict) else None


class Weft:
    def __init__(self, lab):
        self.lab = lab
        self._runtime_password = secrets.token_urlsafe(24)
        self._api_key = secrets.token_urlsafe(32)

    def _dsn(self, db, owner=False):
        role, password = (self.lab.owner, self.lab.password) if owner else ("weft_app", self._runtime_password)
        return f"postgresql://{role}:{quote(password, safe='')}@{self.lab.postgres}:5432/{quote(db, safe='')}"

    def _docker(self, phase, *args, timeout=30, input=None, allow_failure=False):
        try:
            result = self.lab.docker(*args, timeout=timeout, input=input, check=False)
        except (OSError, subprocess.SubprocessError, RuntimeError):
            raise SmokeError(f"Weft fixture: container command failed during {phase}") from None
        _require(allow_failure or result.returncode == 0, f"container command failed during {phase}")
        return result

    def migrate(self, image, db) -> list[int]:
        result = self._docker(
            "owner migration", "run", "--rm", "--name", self.lab.container("owner-migrate"),
            "--network", self.lab.network,
            "-e", f"WEFT_OWNER_DATABASE_URL={self._dsn(db, owner=True)}",
            # The release image runs from /app; the console script otherwise
            # starts with /app/.venv/bin (not /app) on its module search path.
            "-e", "PYTHONPATH=/app", image, "/app/.venv/bin/weft", "migrate", timeout=120,
        )
        reports = [line.strip() for line in result.stdout.splitlines()
                   if line.startswith(("Applied migration(s):", "Migrations up to date."))]
        _require(len(reports) == 1, "owner CLI did not report exactly one migration result")
        if reports == ["Migrations up to date."]:
            return []
        match = re.fullmatch(r"Applied migration\(s\): (\d+(?:, \d+)*)", reports[0])
        _require(match is not None, "owner CLI migration result has an unexpected format")
        versions = [int(version) for version in match[1].split(", ")]
        _require(versions == sorted(set(versions)), "owner CLI reported unordered or duplicate versions")
        return versions

    def _sql(self, db, statement, phase):
        result = self._docker(
            phase, "exec", "-i", self.lab.postgres,
            "psql", "-XqAt", "-v", "ON_ERROR_STOP=1", "-U", self.lab.owner, "-d", db,
            input=statement,
        )
        return _json(result.stdout, phase)

    def ledger(self, db) -> dict[int, dict]:
        # Select all persisted columns, not system columns that change on restore.
        rows = self._sql(db, """
            SELECT COALESCE(json_agg(m ORDER BY version), '[]'::json)
            FROM public.schema_migrations AS m;
        """, "migration ledger")
        _require(isinstance(rows, list) and all(isinstance(row, dict) and type(row.get("version")) is int
                                                 for row in rows), "migration ledger has unexpected rows")
        return {row["version"]: row for row in rows}

    def seed(self, image, db) -> dict:
        # Use the release's normal grant allowlist; do not grant blanket table
        # access or change it after the candidate migration or database restore.
        self._docker(
            "restricted role provisioning", "run", "--rm", "--name", self.lab.container("provision"),
            "--network", self.lab.network,
            "-e", f"WEFT_DATABASE_URL={self._dsn(db, owner=True)}",
            "-e", f"WEFT_LOCAL_RUNTIME_DB_PASSWORD={self._runtime_password}",
            image, _PYTHON, "-m", "weft.local_bootstrap", "provision",
        )
        # Populate the old schema without depending on the old append API.
        # The rehearsal verifies the record by reading it as the restricted runtime.
        return self._sql(db, f"""
            INSERT INTO public.episodes (id, title, user_id, project_id)
            VALUES ('ep-migration-legacy', 'Legacy migration fixture', '{_USER}', '{_PROJECT}');
            WITH seeded AS (
                INSERT INTO public.episode_turns (id, episode_id, turn_index, role, content, user_id, embedding)
                VALUES ('et-migration-legacy', 'ep-migration-legacy', 0, 'user', '{_LEGACY_CONTENT}', '{_USER}',
                        (ARRAY[1::real] || array_fill(0::real, ARRAY[767]))::vector)
                RETURNING episode_id, id AS turn_id, turn_index, content
            ) SELECT row_to_json(seeded) FROM seeded;
        """, "legacy seed")

    def _mcp(self, runtime, request, *, readiness=False):
        result = self._docker(
            "MCP readiness" if readiness else f"MCP {request[0]}",
            "exec", "-i", runtime.container, _PYTHON, "-c", _MCP_CLIENT,
            input=json.dumps(request), timeout=18, allow_failure=readiness,
        )
        if readiness and result.returncode != 0:
            return {"ready": False}
        value = _json(result.stdout, "MCP probe")
        _require(isinstance(value, dict), "MCP probe did not return an object")
        return value

    def _call(self, runtime, tool, **arguments):
        return self._mcp(runtime, (tool, arguments))

    @contextmanager
    def startup(self, image, db, rejection=None):
        name = self.lab.container("weft-runtime")
        runtime = _Runtime(name, db)
        try:
            self._docker(
                "runtime launch", "run", "-d", "--name", name, "--network", self.lab.network,
                "-e", f"WEFT_DATABASE_URL={self._dsn(db)}",
                "-e", "WEFT_MIGRATION_MODE=verify",
                "-e", f"WEFT_API_KEY={self._api_key}",
                "-e", f"WEFT_DEFAULT_USER_ID={_USER}",
                "-e", "WEFT_ENV=production", "-e", "WEFT_REDIS_URL=",
                "-e", "WEFT_EMBEDDING_PROVIDER=openai",
                "-e", "OPENAI_BASE_URL=http://127.0.0.1:8001/v1",
                "-e", "OPENAI_API_KEY=fixture-local-only",
                image, _PYTHON, "-c", _RUNTIME_ENTRY,
            )
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                state = self._docker(
                    "runtime state", "inspect", "--format", "{{json .State}}", name,
                )
                state = _json(state.stdout, "runtime state")
                if state["Status"] == "exited":
                    _require(rejection is not None and state["ExitCode"] != 0,
                             "runtime exited before MCP readiness")
                    logs = self._docker("runtime rejection", "logs", name)
                    matches = list(_REJECTION_RE.finditer(logs.stdout + "\n" + logs.stderr))
                    markers = {match["detail"] for match in matches}
                    full_markers = {match[0].removeprefix("RuntimeError: ") for match in matches}
                    _require(len(markers) == 1 and (rejection in markers or rejection in full_markers),
                             "runtime did not emit the exact expected migration rejection")
                    yield None
                    return
                if state["Status"] == "running" and self._mcp(runtime, None, readiness=True).get("ready") is True:
                    _require(rejection is None, "runtime reached MCP readiness despite expected rejection")
                    yield runtime
                    return
                time.sleep(0.5)
            raise SmokeError("Weft fixture: timed out awaiting MCP readiness or migration rejection")
        finally:
            removed = self._docker("runtime cleanup", "rm", "-fv", name, allow_failure=True)
            _require(removed.returncode == 0 or "No such container" in removed.stderr,
                     "runtime did not stop")

    def legacy(self, runtime, seed) -> dict:
        # Baseline has legacy append + turn recall, not the paginated connector.
        result = self._call(runtime, "weft_recall", query="periwinkle telescope observatory",
                            tier="turns", project_id=_PROJECT, limit=10)
        _require(result.get("tier") == "turns" and any(
            row.get("id") == seed["turn_id"] and row.get("episode_id") == seed["episode_id"]
            and row.get("turn_index") == seed["turn_index"] and row.get("content") == seed["content"]
            for row in result.get("turns", [])
        ), "legacy MCP recall did not return the original turn")
        return {"legacy_turn_read": True, "turn_id": seed["turn_id"], "turn_index": seed["turn_index"]}

    def upgraded(self, runtime, seed) -> dict:
        capability = self._call(runtime, "weft_turn_capability", contract_version=_CONTRACT)
        _require(capability.get("contract_version") == _CONTRACT, "candidate connector contract is unavailable")
        legacy = self._call(runtime, "weft_turn_list", project_id=_PROJECT, episode_id=seed["episode_id"])
        rows = legacy.get("turns", [])
        _require(len(rows) == 1 and rows[0].get("turn_id") == seed["turn_id"]
                 and rows[0].get("turn_index") == seed["turn_index"] and rows[0].get("content") == seed["content"]
                 and "event_id" in rows[0] and rows[0]["event_id"] is None,
                 "candidate did not preserve the legacy turn and nullable event identity")

        identity = {"project_id": _PROJECT, "source_session_id": _SESSION}
        episode = self._call(runtime, "weft_episode_reconcile", **identity)
        episode_id = episode.get("episode_id")
        _require(_fixture_id(episode_id) and episode_id != seed["episode_id"] and episode.get("created") is True,
                 "candidate did not create a connector episode")
        same_episode = self._call(runtime, "weft_episode_reconcile", **identity)
        _require(same_episode.get("episode_id") == episode_id and same_episode.get("created") is False,
                 "candidate connector episode reconciliation was not idempotent")

        arguments = {**identity, "episode_id": episode_id, "role": "assistant", "event_id": _EVENT,
                     "content": _CANDIDATE_CONTENT, "occurred_at": "2026-01-01T00:00:00Z"}
        first = self._call(runtime, "weft_turn_append", **arguments)
        replay = self._call(runtime, "weft_turn_append", **arguments)
        _require(first.get("deduplicated") is False and replay.get("deduplicated") is True
                 and _fixture_id(first.get("turn_id")) and type(first.get("turn_index")) is int
                 and first.get("episode_id") == episode_id and first.get("event_id") == _EVENT
                 and all(first.get(key) == replay.get(key) for key in
                         ("turn_id", "turn_index", "episode_id", "event_id", "occurred_at")),
                 "candidate connector did not deduplicate the same event")
        conflict = self._call(runtime, "weft_turn_append", **{**arguments, "content": "Different synthetic payload"})
        _require(_error_code(conflict) == "payload_conflict", "candidate accepted a conflicting event replay")

        denied_read = self._call(runtime, "weft_turn_list", project_id=_OTHER_PROJECT, episode_id=episode_id)
        denied_write = self._call(runtime, "weft_turn_append", **{**arguments, "project_id": _OTHER_PROJECT,
                                                               "event_id": "fixture:weft:migration:denied"})
        _require(_error_code(denied_read) == _error_code(denied_write) == "scope_mismatch"
                 and "turns" not in denied_read and "turn_id" not in denied_write,
                 "candidate did not deny cross-project connector access")
        listed = self._call(runtime, "weft_turn_list", project_id=_PROJECT, episode_id=episode_id)
        rows = listed.get("turns", [])
        _require(len(rows) == 1 and rows[0].get("turn_id") == first["turn_id"]
                 and rows[0].get("turn_index") == first["turn_index"] and rows[0].get("event_id") == _EVENT
                 and rows[0].get("content") == _CANDIDATE_CONTENT and listed.get("next_after_turn_index") is None,
                 "candidate connector did not persist exactly one matching turn")
        return {"legacy_turn_read": True, "contract_version": _CONTRACT, "episode_id": episode_id,
                "turn_id": first["turn_id"], "turn_index": first["turn_index"], "deduplicated": True,
                "payload_conflict": True, "cross_project_denied": True}

    def restored(self, runtime, seed, upgrade) -> dict:
        evidence = self.legacy(runtime, seed)
        episode_id, turn_id = upgrade.get("episode_id"), upgrade.get("turn_id")
        _require(_fixture_id(episode_id) and _fixture_id(turn_id), "candidate IDs missing for restore check")
        # Owner read-back disambiguates true absence from a successful RLS denial
        # or a legacy search which simply did not rank the candidate row.
        absent = self._sql(runtime.database, f"""
            SELECT json_build_object(
                'episode_absent', NOT EXISTS (SELECT 1 FROM public.episodes WHERE id = '{episode_id}'),
                'turn_absent', NOT EXISTS (SELECT 1 FROM public.episode_turns
                    WHERE id = '{turn_id}' OR episode_id = '{episode_id}')
            );
        """, "restore absence")
        _require(absent == {"episode_absent": True, "turn_absent": True},
                 "restored database still contains candidate fixture rows")
        return {**evidence, "candidate_episode_absent": True, "candidate_turn_absent": True}


Adapter = Weft
