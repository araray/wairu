"""Mask transcript secrets before constructing a shareable archive."""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable
from pathlib import Path

from wairu.sessions.live_response import VisibleResponse

REDACTED = "[REDACTED]"
_LIST_LIMIT = 64 * 1024
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)"
)
_TOKEN = re.compile(
    r"(?<![\w-])(?:sk-|pk-|gsk_|key-|tok-|xai-|gh[pousr]_|github_pat_|xox[baprs]-|hf_|AIza)"
    r"[A-Za-z0-9_-]{12,}"
)
_BEARER = re.compile(r"(?i)(\bbearer\s+)[A-Za-z0-9._~+/=-]+")
_SECRET_LABEL = r"(?:[\w-]+[_-])?(?:api[_-]?key|token|secret|password)"
_SECRET_FIELD = re.compile(rf"(?i)(?<![\w-]){_SECRET_LABEL}$")
_ASSIGNMENT = re.compile(
    rf'''(?ix)(?<![\w-])(?P<label>{_SECRET_LABEL}["']?\s*[:=]\s*)'''
    r'''(?:"(?:[^"\\\r\n]|\\.)*"|'(?:[^'\\\r\n]|\\.)*'|[^\s,;}"'<>]+)'''
)


def redact_known_secrets(text: str) -> str:
    text = _PRIVATE_KEY.sub(REDACTED, text)
    text = _ASSIGNMENT.sub(r"\g<label>" + REDACTED, text)
    text = _BEARER.sub(r"\1" + REDACTED, text)
    return _TOKEN.sub(REDACTED, text)


def redact_receipt_payload(payload: dict) -> dict:
    """Mask fields and strings before quoting them for a paged JSON display."""
    from llmcore.bridge.redact import redact

    def clean_text(text: str) -> str:
        return redact_known_secrets(redact(text))

    def clean(value):
        if isinstance(value, str):
            return clean_text(value)
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            fields = {}
            for key, item in value.items():
                label = safe_key = clean_text(key)
                suffix = 2
                while safe_key in fields:
                    safe_key = f"{label} ({suffix})"
                    suffix += 1
                fields[safe_key] = REDACTED if _SECRET_FIELD.search(key) else clean(item)
            return fields
        return value

    return clean(payload)


def transcript_redactor(workspace: Path, rules: Path | None) -> Callable[..., str]:
    from llmcore.bridge.redact import redact

    # Absolute checkout paths can appear quoted in otherwise shareable prose.
    terms = {str(workspace)} if workspace != Path(workspace.anchor) else set()
    if rules is not None:
        fd = os.open(rules, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("Redaction list must be a regular file")
            raw = stream.read(_LIST_LIMIT + 1)
        if len(raw) > _LIST_LIMIT:
            raise ValueError("Redaction list must be at most 64 KiB")
        try:
            lines = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
        except UnicodeError:
            raise ValueError("Redaction list must use UTF-8") from None
        if len(lines) > 256 or any(len(line) > 4096 for line in lines):
            raise ValueError("Redaction list accepts up to 256 lines of at most 4,096 characters each")
        terms.update(lines)
    escaped = [re.escape(term) for term in sorted(terms, key=lambda term: (-len(term), term))]
    literals = re.compile("|".join(escaped)) if escaped else None

    def clean(text: str, *, assistant: bool) -> str:
        if assistant:
            text = VisibleResponse().feed(text)
        text = redact_known_secrets(text)
        if literals:
            text = literals.sub(REDACTED, text)
        return redact(text)

    return clean
