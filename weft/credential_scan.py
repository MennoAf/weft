"""Best-effort detection of credential-shaped literals for intake and masking."""

from __future__ import annotations

import math
import os
import re
from collections import Counter

_PROVIDER_TOKEN_RES = (
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-(?:proj|svcacct|admin|ant)-[A-Za-z0-9_-]{20,}"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{25,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bnpm_[A-Za-z0-9]{36}\b"),
    re.compile(r"\bshp(?:at|ss)_[A-Za-z0-9]{32}\b"),
    re.compile(r"\b(?:sk|rk)_live_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b"),
)
_CONNECTION_STRING_RE = re.compile(
    r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|"
    r"amqps?|mssql|sqlserver|oracle|clickhouse|ftp|sftp|smtps?)"
    r"://(?P<user>[^\s:/@]*):(?P<pass>[^\s/@\[\]]+)@",
    re.IGNORECASE,
)
_KEYWORD_RE = re.compile(
    r"(?P<label>[\w.\-]*(?:password|passwd|pwd|secret|token|"
    r"api[_-]?key|access[_-]?key|access[_-]?token|auth[_-]?token|"
    r"refresh[_-]?token|session[_-]?token|client[_-]?secret|"
    r"credential)[\w.\-]*)"
    r'\"?\s*(?:=>|=|:)\s*\"?'
    r"(?P<value>[^\s\"'`,;\[\]\\]{8,})",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"\bBearer\s+([A-Za-z0-9._~+/=-]{16,})", re.IGNORECASE)
_PEM_BLOCK_RE = re.compile(
    r"-{2,}\s*BEGIN [A-Z0-9 ]+-{2,}.*?(?:-{2,}\s*END [A-Z0-9 ]+-{2,}|\Z)",
    re.DOTALL,
)
_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_HEX_RE = re.compile(r"[0-9a-fA-F]+")
_ENTROPY_THRESHOLD = 3.25
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    probabilities = (count / len(value) for count in Counter(value).values())
    return -sum(p * math.log2(p) for p in probabilities)


def _is_benign_value(value: str) -> bool:
    """Keep everyday identifiers (UUIDs, hex digests, and numbers) visible."""
    return bool(_UUID_RE.fullmatch(value) or _HEX_RE.fullmatch(value) or value.isdigit())


def _looks_sensitive_value(value: str) -> bool:
    if len(value) < 8 or _is_benign_value(value):
        return False
    return (
        any(c.isalpha() for c in value)
        and any(not c.isalpha() for c in value)
        and _shannon_entropy(value) >= _ENTROPY_THRESHOLD
    )


def _scan(content: str) -> list[tuple[int, int, str]]:
    """Return non-overlapping (start, end, tag) spans, excluding PEM blocks."""
    pem_spans = [match.span() for match in _PEM_BLOCK_RE.finditer(content)]

    def in_pem(start: int, end: int) -> bool:
        return any(left <= start and end <= right for left, right in pem_spans)

    hits = []
    for pattern in _PROVIDER_TOKEN_RES:
        for match in pattern.finditer(content):
            if not in_pem(*match.span()):
                hits.append((*match.span(), "provider_token"))
    for match in _CONNECTION_STRING_RE.finditer(content):
        if not in_pem(*match.span()):
            hits.append((*match.span("pass"), "connection_string"))
    for pattern, group, tag in (
        (_KEYWORD_RE, "value", "keyword_entropy"), (_BEARER_RE, 1, "bearer_token"),
    ):
        for match in pattern.finditer(content):
            if not in_pem(*match.span()) and _looks_sensitive_value(match.group(group)):
                hits.append((*match.span(group), tag))

    # Leftmost span wins, then the longest at that start.
    hits.sort(key=lambda hit: (hit[0], -hit[1]))
    spans: list[tuple[int, int, str]] = []
    for start, end, tag in hits:
        if not spans or start >= spans[-1][1]:
            spans.append((start, end, tag))
    return spans


def credential_reasons(content: str) -> list[str]:
    """Return distinct tags for surviving spans, in stable category order."""
    tags = {tag for _, _, tag in _scan(content)}
    return [
        tag
        for tag in ("provider_token", "connection_string", "keyword_entropy", "bearer_token")
        if tag in tags
    ]


def redact_credentials(content: str) -> tuple[str, int]:
    """Return masked text and the number of credential-shaped spans masked."""
    spans = _scan(content)
    parts = []
    offset = 0
    for start, end, tag in spans:
        parts.extend((content[offset:start], f"[REDACTED:{tag}]"))
        offset = end
    parts.append(content[offset:])
    return "".join(parts), len(spans)


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw not in _FALSE_VALUES if raw else default


def credential_guard_enabled() -> bool:
    """Return the live flag for credential intake quarantine (default on)."""
    return _env_flag("WEFT_CREDENTIAL_GUARD_ENABLED", True)


def turn_list_redact_default() -> bool:
    """Return the live deployment default for turn-list response masking."""
    return _env_flag("WEFT_TURN_LIST_REDACT", True)
