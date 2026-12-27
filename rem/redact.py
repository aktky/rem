"""Deterministic redaction of credentials and private keys before indexing."""

from __future__ import annotations

import re

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # PEM / OpenSSH private keys
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED:PRIVATE_KEY]",
    ),
    # Anthropic / OpenAI / xAI / Groq / Perplexity style sk- keys
    (
        re.compile(r"\b(?:sk-ant-[A-Za-z0-9_-]{16,}|sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}|xai-[A-Za-z0-9_-]{20,})\b"),
        "[REDACTED:API_KEY]",
    ),
    # GitHub personal/fine-grained/app tokens
    (
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{24,})\b"),
        "[REDACTED:GITHUB_TOKEN]",
    ),
    # Google API keys
    (
        re.compile(r"\bAIza[0-9A-Za-z_-]{32,40}\b"),
        "[REDACTED:GOOGLE_KEY]",
    ),
    # Slack tokens
    (
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b"),
        "[REDACTED:SLACK_TOKEN]",
    ),
    # AWS access key IDs
    (
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "[REDACTED:AWS_KEY]",
    ),
    # Authorization: Bearer <token>
    (
        re.compile(r"(?i)(Authorization\s*:\s*Bearer\s+)[A-Za-z0-9._~+/=-]{16,}"),
        r"\1[REDACTED:BEARER]",
    ),
    # Embedded URL credentials https://user:password@host
    (
        re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:)([^@\s/]{6,})(@)"),
        r"\1[REDACTED:URL_SECRET]\3",
    ),
)


def redact_text(text: str) -> str:
    """Mask secret tokens in text while preserving surrounding technical context."""
    if not text:
        return ""
    out = text
    for pattern, replacement in _PATTERNS:
        out = pattern.sub(replacement, out)
    return out
