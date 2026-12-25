"""Tests for MCP session idle eviction (WEFT_SESSION_IDLE_TIMEOUT).

Stateful streamable-HTTP sessions live until the client sends DELETE, so
abandoned sessions accumulate as a slow memory leak in long-running HTTP
deployments. The fix wraps the SDK session manager constructor to inject
session_idle_timeout, which fastmcp 3.x does not forward.
"""

from __future__ import annotations

import asyncio
import runpy
from unittest.mock import MagicMock

import httpx
import pytest
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

from weft.mcp.server import (
    _DEFAULT_SESSION_IDLE_TIMEOUT_SECONDS,
    _session_idle_timeout_seconds,
    enable_session_idle_eviction,
)


@pytest.fixture(autouse=True)
def _restore_session_manager_init():
    """Keep the constructor patch from leaking between tests."""
    original = StreamableHTTPSessionManager.__init__
    yield
    StreamableHTTPSessionManager.__init__ = original  # type: ignore[method-assign]


# --- Timeout resolution ---


def test_idle_timeout_defaults_to_30_minutes(monkeypatch):
    monkeypatch.delenv("WEFT_SESSION_IDLE_TIMEOUT", raising=False)
    assert (
        _session_idle_timeout_seconds() == _DEFAULT_SESSION_IDLE_TIMEOUT_SECONDS
    )


def test_idle_timeout_env_override(monkeypatch):
    monkeypatch.setenv("WEFT_SESSION_IDLE_TIMEOUT", "60")
    assert _session_idle_timeout_seconds() == 60.0


def test_idle_timeout_zero_disables_eviction(monkeypatch):
    monkeypatch.setenv("WEFT_SESSION_IDLE_TIMEOUT", "0")
    assert _session_idle_timeout_seconds() is None


@pytest.mark.parametrize("raw", ["abc", "-5", "nan", "inf", "-inf", "1e309"])
def test_idle_timeout_rejects_invalid(raw, monkeypatch):
    monkeypatch.setenv("WEFT_SESSION_IDLE_TIMEOUT", raw)
    with pytest.raises(ValueError):
        _session_idle_timeout_seconds()


# --- Constructor wiring ---


def _make_manager(**kwargs) -> StreamableHTTPSessionManager:
    return StreamableHTTPSessionManager(app=MagicMock(), **kwargs)


def test_enabled_patch_injects_default_timeout(monkeypatch):
    monkeypatch.delenv("WEFT_SESSION_IDLE_TIMEOUT", raising=False)
    enable_session_idle_eviction()
    assert _make_manager().session_idle_timeout == (
        _DEFAULT_SESSION_IDLE_TIMEOUT_SECONDS
    )


def test_enabled_patch_honors_env_override(monkeypatch):
    monkeypatch.setenv("WEFT_SESSION_IDLE_TIMEOUT", "45")
    enable_session_idle_eviction()
    assert _make_manager().session_idle_timeout == 45.0


def test_enabled_patch_preserves_explicit_timeout(monkeypatch):
    monkeypatch.delenv("WEFT_SESSION_IDLE_TIMEOUT", raising=False)
    enable_session_idle_eviction()
    assert _make_manager(session_idle_timeout=5).session_idle_timeout == 5


def test_disabled_leaves_constructor_untouched(monkeypatch):
    monkeypatch.setenv("WEFT_SESSION_IDLE_TIMEOUT", "0")
    enable_session_idle_eviction()
    assert _make_manager().session_idle_timeout is None


def test_enable_is_idempotent(monkeypatch):
    monkeypatch.delenv("WEFT_SESSION_IDLE_TIMEOUT", raising=False)
    enable_session_idle_eviction()
    enable_session_idle_eviction()
    assert _make_manager().session_idle_timeout == (
        _DEFAULT_SESSION_IDLE_TIMEOUT_SECONDS
    )


# --- Entrypoint wiring ---


def _run_entrypoint(monkeypatch):
    """Execute weft/mcp/__main__.py with mcp.run and the eviction hook stubbed."""
    import weft.mcp as weft_mcp
    import weft.mcp.server as server_module

    evictions: list[bool] = []
    runs: list[dict] = []

    monkeypatch.setattr(
        server_module,
        "enable_session_idle_eviction",
        lambda: evictions.append(True),
    )
    monkeypatch.setattr(weft_mcp.mcp, "run", lambda **kwargs: runs.append(kwargs))

    runpy.run_module("weft.mcp", run_name="__main__", alter_sys=True)
    return evictions, runs


def test_http_launch_enables_idle_eviction(monkeypatch):
    monkeypatch.setenv("WEFT_TRANSPORT", "http")
    monkeypatch.setenv("PORT", "8123")
    evictions, runs = _run_entrypoint(monkeypatch)
    assert evictions == [True]
    assert runs and runs[0]["transport"] == "http"


def test_stdio_launch_skips_idle_eviction(monkeypatch):
    monkeypatch.setenv("WEFT_TRANSPORT", "stdio")
    evictions, runs = _run_entrypoint(monkeypatch)
    assert evictions == []
    assert runs and runs[0]["transport"] == "stdio"


# --- Actual eviction behavior ---


async def test_idle_session_is_evicted():
    """A session abandoned past its idle deadline is removed from the manager.

    Without eviction the session task, transport, and memory streams stay
    alive until the process dies.
    """
    from fastmcp import FastMCP

    server = FastMCP("idle-eviction-test")
    manager = StreamableHTTPSessionManager(
        app=server._mcp_server,
        session_idle_timeout=0.5,
        json_response=True,
    )

    async def asgi_app(scope, receive, send):
        await manager.handle_request(scope, receive, send)

    initialize_request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "idle-test", "version": "0.0.0"},
        },
    }

    async with manager.run():
        transport = httpx.ASGITransport(app=asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/",
                json=initialize_request,
                headers={"Accept": "application/json, text/event-stream"},
            )
            assert response.status_code == 200
            session_id = response.headers["mcp-session-id"]
            assert session_id in manager._server_instances

            # Past the deadline the manager cancels the session task and
            # pops the transport from its registries.
            await asyncio.sleep(1.5)
            assert session_id not in manager._server_instances
            assert session_id not in manager._session_owners
