"""Tests for weft.auth — JWT user identity extraction and contextvar."""

from __future__ import annotations

import time
from types import SimpleNamespace
from unittest.mock import patch

import jwt as pyjwt
import pytest

import weft.auth
from weft.auth import (
    _reset_auth,
    current_user_id,
    extract_user_id,
    extract_user_id_from_header,
    resolve_canary_user_id,
    resolve_caller_user_id,
)

# Shared test secret
_SECRET = "test-supabase-jwt-secret-32chars!"

# Audience enforced by weft.auth (Supabase user-token default).
_AUDIENCE = "authenticated"


def _make_jwt(
    sub: str | None = "test-user-uuid",
    exp: int | None = None,
    secret: str = _SECRET,
    algorithm: str = "HS256",
    **extra_claims,
) -> str:
    """Build a signed JWT for testing.

    Carries ``aud: "authenticated"`` by default — pass ``aud=...`` in
    extra_claims to override.
    """
    payload: dict = {"aud": _AUDIENCE}
    if sub is not None:
        payload["sub"] = sub
    if exp is not None:
        payload["exp"] = exp
    else:
        payload["exp"] = int(time.time()) + 3600  # 1 hour from now
    payload.update(extra_claims)
    return pyjwt.encode(payload, secret, algorithm=algorithm)


@pytest.fixture(autouse=True)
def _set_jwt_secret():
    """Ensure SUPABASE_JWT_SECRET is set for all tests (legacy HS256 mode)."""
    _reset_auth()  # clear cached auth mode from prior tests
    env = {
        "SUPABASE_JWT_SECRET": _SECRET,
        "SUPABASE_JWT_AUDIENCE": _AUDIENCE,
    }
    with patch.dict("os.environ", env):
        yield
    _reset_auth()  # clean up for next test module


# --- extract_user_id ---


class TestExtractUserId:
    def test_valid_jwt(self):
        token = _make_jwt(sub="user-abc-123")
        assert extract_user_id(token) == "user-abc-123"

    def test_expired_jwt(self):
        token = _make_jwt(exp=int(time.time()) - 100)
        assert extract_user_id(token) is None

    def test_wrong_secret(self):
        token = _make_jwt(secret="wrong-secret-entirely!!!!!")
        assert extract_user_id(token) is None

    def test_malformed_not_jwt(self):
        assert extract_user_id("not-a-jwt-at-all") is None

    def test_malformed_partial_jwt(self):
        assert extract_user_id("abc.def") is None

    def test_empty_string(self):
        assert extract_user_id("") is None

    def test_missing_sub_claim(self):
        payload = {"exp": int(time.time()) + 3600, "role": "anon"}
        token = pyjwt.encode(payload, _SECRET, algorithm="HS256")
        assert extract_user_id(token) is None

    def test_empty_sub_claim(self):
        token = _make_jwt(sub="")
        assert extract_user_id(token) is None

    def test_numeric_sub_rejected(self):
        payload = {"sub": 12345, "exp": int(time.time()) + 3600}
        token = pyjwt.encode(payload, _SECRET, algorithm="HS256")
        assert extract_user_id(token) is None

    def test_no_secret_configured(self):
        _reset_auth()
        with patch.dict("os.environ", {}, clear=True):
            token = _make_jwt()
            assert extract_user_id(token) is None

    def test_extra_claims_ignored(self):
        token = _make_jwt(
            sub="user-xyz", role="authenticated", email="user@example.com",
        )
        assert extract_user_id(token) == "user-xyz"


class TestJwtAudience:
    """Audience enforcement (public #21): both verification paths reject
    tokens whose ``aud`` is missing or belongs to another service on the
    same Supabase project."""

    def test_documented_audience_accepted(self):
        token = _make_jwt(sub="user-aud-ok", aud="authenticated")
        assert extract_user_id(token) == "user-aud-ok"

    def test_wrong_audience_rejected(self):
        token = _make_jwt(sub="user-aud-bad", aud="other-service")
        assert extract_user_id(token) is None

    def test_missing_audience_rejected(self):
        payload = {
            "sub": "user-no-aud",
            "exp": int(time.time()) + 3600,
        }
        token = pyjwt.encode(payload, _SECRET, algorithm="HS256")
        assert extract_user_id(token) is None

    def test_audience_override_env_var(self):
        """SUPABASE_JWT_AUDIENCE pins the expected audience — tokens for the
        configured audience are accepted, the default-audience token is not."""
        _reset_auth()
        env = {
            "SUPABASE_JWT_SECRET": _SECRET,
            "SUPABASE_JWT_AUDIENCE": "weft-custom",
        }
        with patch.dict("os.environ", env):
            accepted = _make_jwt(sub="user-custom-aud", aud="weft-custom")
            assert extract_user_id(accepted) == "user-custom-aud"

            rejected = _make_jwt(sub="user-default-aud", aud="authenticated")
            assert extract_user_id(rejected) is None


class _StubJWKClient:
    """Stand-in for PyJWKClient — serves a locally generated key, no network."""

    def __init__(self, public_key):
        self._public_key = public_key

    def get_signing_key_from_jwt(self, token):
        return SimpleNamespace(key=self._public_key)


class TestJwtAudienceJwks:
    """Audience enforcement on the JWKS (asymmetric) path — same rules as
    the legacy HS256 path (public #21)."""

    @pytest.fixture(autouse=True)
    def _jwks_mode(self, monkeypatch):
        from cryptography.hazmat.primitives.asymmetric import rsa

        private_key = rsa.generate_private_key(
            public_exponent=65537, key_size=2048,
        )
        public_key = private_key.public_key()
        self._rs256_signing_key = private_key
        _reset_auth()
        # JWKS option wins over the module fixture's SUPABASE_JWT_SECRET;
        # _init_auth resolves the audience exactly as in production.
        monkeypatch.setenv(
            "SUPABASE_JWKS_URL", "https://supabase.example/jwks.json",
        )
        weft.auth._init_auth()
        assert weft.auth._auth_mode == "jwks"
        monkeypatch.setattr(weft.auth, "_jwk_client", _StubJWKClient(public_key))
        yield
        _reset_auth()

    def test_documented_audience_accepted(self):
        token = pyjwt.encode(
            {
                "sub": "jwks-user-ok",
                "exp": int(time.time()) + 3600,
                "aud": _AUDIENCE,
            },
            self._rs256_signing_key,
            algorithm="RS256",
        )
        assert extract_user_id(token) == "jwks-user-ok"

    def test_wrong_audience_rejected(self):
        token = pyjwt.encode(
            {
                "sub": "jwks-user-bad",
                "exp": int(time.time()) + 3600,
                "aud": "other-service",
            },
            self._rs256_signing_key,
            algorithm="RS256",
        )
        assert extract_user_id(token) is None

    def test_missing_audience_rejected(self):
        token = pyjwt.encode(
            {"sub": "jwks-user-no-aud", "exp": int(time.time()) + 3600},
            self._rs256_signing_key,
            algorithm="RS256",
        )
        assert extract_user_id(token) is None


# --- extract_user_id_from_header ---


class TestExtractUserIdFromHeader:
    def test_valid_bearer(self):
        token = _make_jwt(sub="user-from-header")
        result = extract_user_id_from_header(f"Bearer {token}")
        assert result == "user-from-header"

    def test_none_header(self):
        assert extract_user_id_from_header(None) is None

    def test_empty_header(self):
        assert extract_user_id_from_header("") is None

    def test_wrong_scheme(self):
        token = _make_jwt()
        assert extract_user_id_from_header(f"Basic {token}") is None

    def test_bearer_no_token(self):
        assert extract_user_id_from_header("Bearer ") is None

    def test_bearer_only(self):
        assert extract_user_id_from_header("Bearer") is None

    def test_case_sensitive_bearer(self):
        token = _make_jwt()
        assert extract_user_id_from_header(f"bearer {token}") is None


# --- current_user_id contextvar ---


class TestContextVar:
    def test_default_is_none(self):
        assert current_user_id.get() is None

    def test_set_and_get(self):
        tok = current_user_id.set("user-ctx-test")
        try:
            assert current_user_id.get() == "user-ctx-test"
        finally:
            current_user_id.reset(tok)

    def test_reset_restores_default(self):
        tok = current_user_id.set("temporary")
        current_user_id.reset(tok)
        assert current_user_id.get() is None


class TestResolveCallerUserId:
    """resolve_caller_user_id() precedence: authenticated caller (contextvar)
    over installation id. This is the primitive that fixed the hosted recall
    scope bug (weft-6b7c05a8) — handlers must scope to the caller, not the
    server's install id."""

    def test_contextvar_wins_when_set(self):
        tok = current_user_id.set("caller-from-credential")
        try:
            assert resolve_caller_user_id() == "caller-from-credential"
        finally:
            current_user_id.reset(tok)

    def test_falls_back_to_installation_id_when_unset(self):
        assert current_user_id.get() is None
        with patch(
            "weft.config.user_identity.get_user_id", return_value="install-id"
        ):
            assert resolve_caller_user_id() == "install-id"

    def test_canary_owner_fallback_matches_scheduler(self, monkeypatch):
        monkeypatch.setenv("WEFT_DEFAULT_USER_ID", "deployment-owner")
        assert resolve_canary_user_id() == "deployment-owner"

    def test_canary_owner_matches_scheduler_for_authenticated_caller(self, monkeypatch):
        monkeypatch.setenv("WEFT_DEFAULT_USER_ID", "deployment-owner")
        tok = current_user_id.set("caller-from-credential")
        try:
            assert resolve_canary_user_id() == "deployment-owner"
        finally:
            current_user_id.reset(tok)

    def test_empty_contextvar_falls_back(self):
        # An empty string is not a valid identity — fall through, don't scope
        # every read to "".
        tok = current_user_id.set("")
        try:
            with patch(
                "weft.config.user_identity.get_user_id", return_value="install-id"
            ):
                assert resolve_caller_user_id() == "install-id"
        finally:
            current_user_id.reset(tok)
