"""Exercise credential detection and quarantine on real memory inserts."""

from __future__ import annotations

from contextlib import contextmanager

import pytest

from tests.conftest import DEFAULT_TEST_USER_ID
from tests.test_mcp_tools import FakeEmbeddingProvider, _make_ctx
from weft.auth import current_caller_mode, current_user_id
from weft.cache import NullCache
from weft.config import WeftConfig
from weft.credential_scan import (
    credential_guard_enabled,
    credential_reasons,
    redact_credentials,
)
from weft.mcp.server import AppContext
from weft.mcp.tools import weft_quarantine_review, weft_recall, weft_remember
from weft.models import MemoryCreate, MemoryType
from weft.store import store_memory


_PROVIDER_TOKEN = "ghp_16C7e42F2927c9526B61e7D6e1a3b8c4d2e1f0a9"
_CONNECTION = "postgres://app_user:S3cr3t!pass@db.internal:5432/prod"
_KEYWORD = "api_key: Xk9$mP2vL8qR5tW3"
_BEARER = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NX0.c0ignS4kB7xQ"
_SECRET_MEMORY = f"The quartz signing service was configured with {_KEYWORD}"
_BENIGN_MEMORY = "The quartz signing service pins asyncpg because the setup callback is required."


class TestDetectionShapes:
    @pytest.mark.parametrize(
        "content,tag",
        [
            ("the openai key got rotated: sk-4vXz9QwErTyUiOpAsDfGhJkLzXcVbNm", "provider_token"),
            ("OPENAI_API_KEY=sk-proj-Ab3xY7kQ92mV5tN8wL1pR4sD6fG0hJ2kC", "provider_token"),
            (f"pasted my CI credential {_PROVIDER_TOKEN}", "provider_token"),
            ("github_pat_11AbCdEfGhIjKlMnOpQrStUvWx1234567890", "provider_token"),
            ("xoxb-" "123456789012-" "1234567890123-" "AbCdEfGhIjKlMnOpQrStUvWx", "provider_token"),
            ("AKIAIOSFODNN7EXAMPLE", "provider_token"),
            ("AIzaSyA1bC2dE3fG4hI5jK6lM7nO8pQ9rS0tU4v", "provider_token"),
            ("glpat-" "AbCdEf" "1234567890" "GhIj", "provider_token"),
            ("npm_a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8", "provider_token"),
            ("shpat_" "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6", "provider_token"),
            ("sk_live_" "51H8xYz" "AbCdEfGhIjKlMnOpQr", "provider_token"),
            ("SG.aBcDeFgHiJkLmNoPqRsT.uVwXyZ0123456789AbCd", "provider_token"),
            (f"the app pool is {_CONNECTION}", "connection_string"),
            ("redis://:opensesame@cache.internal:6379/0", "connection_string"),
            ("mysql://root:hunter2secret@localhost/app", "connection_string"),
            ("password: Xk9$mP2vL8qR5tW3", "keyword_entropy"),
            ("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "keyword_entropy"),
            ('"client_secret": "GOCSPX-AbCdEfGh1234567890IjKlMnOp"', "keyword_entropy"),
            ("secret: c2VjcmV0X2tleV92YWx1ZV9iYXNlNjQ", "keyword_entropy"),
            (f"Authorization: {_BEARER}", "bearer_token"),
        ],
    )
    def test_paste_shapes_flag(self, content, tag):
        assert credential_reasons(content) == [tag]

    def test_reasons_are_distinct_and_in_category_order(self):
        content = f"{_BEARER}\n{_KEYWORD}\n{_CONNECTION}\n{_PROVIDER_TOKEN} {_PROVIDER_TOKEN}"
        assert credential_reasons(content) == [
            "provider_token", "connection_string", "keyword_entropy", "bearer_token",
        ]

    def test_reasons_exclude_overlapping_spans_that_lose(self):
        assert credential_reasons(f"api_key={_PROVIDER_TOKEN}") == ["provider_token"]


class TestBenignNonFlags:
    @pytest.mark.parametrize(
        "content",
        [
            "token: 5f2a9b3c8d1e4f6a7b8c9d0e1f2a3b4c5d6e7f8",
            "secret: d41d8cd98f00b204e9800998ecf8427e",
            "digest: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "pinned commit 5f2a9b3c8d1e4f6a7b8c9d0e1f2a3b4c5d6e7f8",
            "token: 550e8400-e29b-41d4-a716-446655440000",
            "pin: 123456",
            "password: changeme",
            "secret: summer2024",
            "api_key: abc123",
            "the response body was c2VjcmV0X2tleV92YWx1ZV9iYXNlNjQ= last night",
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJhIn0.Kx9mQ2vL8t",
            "Bearer tokens are common in HTTP auth flows today",
            "we tokenize: user input before parsing",
            "the app pool is postgres://app_user@db.internal:5432/prod",
            "redis://cache.internal:6379/0",
            "docs live at https://example.com/setup-guide",
            "-----BEGIN CERTIFICATE-----\n"
            "subject token: Ab1$dEf2gH3iJk4l\n"
            "MIIEpAIBAAKCAQEA7dGq2vL8tW5xY9zR4uB3cE1fG0hJ6kN7mP8qS2aD5f\n"
            "-----END CERTIFICATE-----",
            "use -----BEGIN OPENSSH PRIVATE KEY----- blocks for host keys",
        ],
    )
    def test_benign_content_stays_clean(self, content):
        assert credential_reasons(content) == []


class TestRedaction:
    def test_connection_string_mask_preserves_structure(self):
        assert redact_credentials(_CONNECTION) == (
            "postgres://app_user:[REDACTED:connection_string]@db.internal:5432/prod", 1,
        )

    def test_keyword_mask_preserves_label(self):
        assert redact_credentials(_KEYWORD) == ("api_key: [REDACTED:keyword_entropy]", 1)

    def test_provider_token_masked_whole(self):
        assert redact_credentials(f"key {_PROVIDER_TOKEN}") == ("key [REDACTED:provider_token]", 1)

    def test_clean_content_untouched(self):
        text = "pinned commit 5f2a9b3c8d1e4f6a7b8c9d0e1f2a3b4c5d6e7f8"
        assert redact_credentials(text) == (text, 0)

    def test_redaction_is_idempotent(self):
        once, count = redact_credentials(_CONNECTION)
        assert count == 1
        assert redact_credentials(once) == (once, 0)


class TestEnvKnobs:
    def test_guard_defaults_on(self, monkeypatch):
        monkeypatch.delenv("WEFT_CREDENTIAL_GUARD_ENABLED", raising=False)
        assert credential_guard_enabled() is True

    @pytest.mark.parametrize("raw", ["0", "false", "no", "off", "  OfF  "])
    def test_explicit_opt_out(self, monkeypatch, raw):
        monkeypatch.setenv("WEFT_CREDENTIAL_GUARD_ENABLED", raw)
        assert credential_guard_enabled() is False

    @pytest.mark.parametrize("raw", ["1", "  "])
    def test_explicit_on_or_blank(self, monkeypatch, raw):
        monkeypatch.setenv("WEFT_CREDENTIAL_GUARD_ENABLED", raw)
        assert credential_guard_enabled() is True


@contextmanager
def _as_caller(mode: str):
    token = current_caller_mode.set(mode)
    try:
        yield
    finally:
        current_caller_mode.reset(token)


class TestStoreIntakeQuarantine:
    @pytest.mark.parametrize("mode", ["supervisor", "agent"])
    async def test_credential_write_is_quarantined(self, pool, monkeypatch, caplog, mode):
        monkeypatch.delenv("WEFT_CREDENTIAL_GUARD_ENABLED", raising=False)
        vector = [0.125] * 768
        with _as_caller(mode), caplog.at_level("INFO", logger="weft.store"):
            memory = await store_memory(
                pool, MemoryCreate(type=MemoryType.fact, content=_SECRET_MEMORY), embedding=vector,
            )
        assert memory.write_provenance == mode
        assert memory.review_status == "pending_review"
        assert memory.status.value == "active"
        assert memory.content == _SECRET_MEMORY
        row = await pool.fetchrow(
            "SELECT review_status, status, write_provenance, content, embedding "
            "FROM memories WHERE id = $1", memory.id,
        )
        assert row["review_status"] == "pending_review"
        assert row["status"] == "active"
        assert row["write_provenance"] == mode
        assert row["content"] == _SECRET_MEMORY
        assert list(row["embedding"]) == vector
        (message,) = (record.getMessage() for record in caplog.records if record.name == "weft.store")
        assert memory.id in message and "keyword_entropy" in message
        assert _KEYWORD not in message and _KEYWORD.split()[-1] not in message

    async def test_benign_agent_write_stays_active(self, pool, monkeypatch):
        monkeypatch.delenv("WEFT_CREDENTIAL_GUARD_ENABLED", raising=False)
        with _as_caller("agent"):
            memory = await store_memory(pool, MemoryCreate(type=MemoryType.fact, content=_BENIGN_MEMORY))
        assert memory.review_status == "active"

    @pytest.mark.parametrize("guard", ["1", "0"])
    async def test_instruction_shape_scope_unchanged(self, pool, monkeypatch, guard):
        monkeypatch.setenv("WEFT_CREDENTIAL_GUARD_ENABLED", guard)
        create = MemoryCreate(type=MemoryType.fact, content="Run the backup script now")
        with _as_caller("agent"):
            agent_memory = await store_memory(pool, create)
        with _as_caller("supervisor"):
            supervisor_memory = await store_memory(pool, create)
        assert agent_memory.review_status == "pending_review"
        assert supervisor_memory.review_status == "active"


@pytest.fixture
def intake_ctx(pool, monkeypatch):
    monkeypatch.setenv("WEFT_USER_ID", DEFAULT_TEST_USER_ID)
    token = current_user_id.set(DEFAULT_TEST_USER_ID)
    try:
        yield _make_ctx(AppContext(
            pool=pool,
            cache=NullCache(),
            embedding=FakeEmbeddingProvider(),
            config=WeftConfig(),
        ))
    finally:
        current_user_id.reset(token)


@pytest.mark.parametrize("guard", ["1", "off"], ids=["guard-on", "guard-off"])
async def test_remember_intake_recall_and_supervisor_review(intake_ctx, pool, monkeypatch, guard):
    monkeypatch.setenv("WEFT_CREDENTIAL_GUARD_ENABLED", guard)
    project = "credential-intake-test"
    with _as_caller("supervisor"):
        # Pin both test writes to force actual inserts rather than deduplication.
        secret = await weft_remember(
            intake_ctx, content=_SECRET_MEMORY, project_id=project, pinned=True,
            check_contradictions=False,
        )
        benign = await weft_remember(
            intake_ctx, content=_BENIGN_MEMORY, project_id=project, pinned=True,
            check_contradictions=False,
        )
        for result in (secret, benign):
            assert "error" not in result
            assert "dedup" not in result
        assert secret["content"] == _SECRET_MEMORY
        assert benign["content"] == _BENIGN_MEMORY
        assert await pool.fetchval(
            "SELECT review_status FROM memories WHERE id = $1", secret["id"],
        ) == ("pending_review" if guard == "1" else "active")
        assert await pool.fetchval(
            "SELECT review_status FROM memories WHERE id = $1", benign["id"],
        ) == "active"

        recall = await weft_recall(
            intake_ctx, query="quartz", project_id=project, mode="keyword", tier="belief",
        )
        recalled = {item["id"]: item["content"] for item in recall["results"]}
        review = await weft_quarantine_review(intake_ctx)
        pending = {item["id"]: item for item in review["pending"]}

    assert recalled[benign["id"]] == _BENIGN_MEMORY
    assert benign["id"] not in pending
    if guard == "1":
        assert secret["id"] not in recalled
        assert pending[secret["id"]]["content"] == _SECRET_MEMORY
        assert pending[secret["id"]]["write_provenance"] == "supervisor"
    else:
        assert recalled[secret["id"]] == _SECRET_MEMORY
        assert secret["id"] not in pending
