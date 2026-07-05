# src/wairu/project_context.py
"""
Project intelligence: WAIRU.md context loading (F3).

At session start (REPL and fly) Wairu looks for a project context file —
``WAIRU.md`` by default — in the working directory, walking up to the git
repository root (or the filesystem root when not inside a git repo).  The
nearest file wins.  Its content is injected into the system prompt as a
clearly delimited section, capped at a configurable size.

Everything here is best-effort: a missing/unreadable file, a disabled
config section, or any unexpected failure degrades to "no project
context" — never an error surfaced to the user.

Configured via ``[wairu.project]``::

    [wairu.project]
    enabled = true
    context_file = "WAIRU.md"
    max_chars = 8000
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_CONTEXT_FILE = "WAIRU.md"
DEFAULT_MAX_CHARS = 8000


@dataclass(frozen=True)
class ProjectContextConfig:
    """Settings for project context injection, from ``[wairu.project]``.

    Attributes:
        enabled: Master switch for the whole feature.
        context_file: Name of the project context file to look for.
        max_chars: Cap on injected characters; longer files are truncated
            with a marker. ``0`` disables the cap.
    """

    enabled: bool = True
    context_file: str = DEFAULT_CONTEXT_FILE
    max_chars: int = DEFAULT_MAX_CHARS

    @classmethod
    def from_config(cls, section: Optional[dict[str, Any]]) -> "ProjectContextConfig":
        """Build a config from a raw ``[wairu.project]`` dict (missing keys → defaults)."""
        if not isinstance(section, dict):
            section = {}
        try:
            max_chars = int(section.get("max_chars", DEFAULT_MAX_CHARS))
        except (TypeError, ValueError):
            max_chars = DEFAULT_MAX_CHARS
        context_file = str(section.get("context_file") or DEFAULT_CONTEXT_FILE).strip()
        return cls(
            enabled=bool(section.get("enabled", True)),
            context_file=context_file or DEFAULT_CONTEXT_FILE,
            max_chars=max(0, max_chars),
        )


def find_context_file(start_dir: Path, name: str = DEFAULT_CONTEXT_FILE) -> Optional[Path]:
    """Locate the nearest project context file, walking up from ``start_dir``.

    Checks ``start_dir`` first (nearest wins), then each parent.  The walk
    stops after the git repository root — the first directory containing
    ``.git`` — or at the filesystem root, whichever comes first, so a
    context file *above* an unrelated git repo is never picked up.

    Returns:
        The path to the context file, or ``None`` when not found.
    """
    try:
        current = Path(start_dir).resolve()
    except OSError:
        return None
    if current.is_file():
        current = current.parent
    while True:
        candidate = current / name
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            pass
        if (current / ".git").exists():
            return None  # git root reached without finding the file
        parent = current.parent
        if parent == current:
            return None  # filesystem root
        current = parent


def load_context_text(path: Path, max_chars: int = DEFAULT_MAX_CHARS) -> Optional[str]:
    """Read a context file, truncating to ``max_chars`` with a visible marker.

    Returns ``None`` for unreadable or empty files instead of raising.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as e:
        logger.debug("Project context file %s unreadable: %s", path, e)
        return None
    if not text:
        return None
    if max_chars > 0 and len(text) > max_chars:
        marker = (
            f"\n\n[... truncated at {max_chars} characters — "
            f"see {path.name} for the full text]"
        )
        text = text[:max_chars].rstrip() + marker
    return text


def build_project_context_block(
    cwd: Optional[Path] = None,
    config: ProjectContextConfig | dict[str, Any] | None = None,
) -> str:
    """Assemble the delimited project-context section for a system prompt.

    Returns ``""`` when the feature is disabled or when there is nothing
    to inject.  Never raises.

    Args:
        cwd: Directory to start from; defaults to the process working dir.
        config: A :class:`ProjectContextConfig` or the raw
            ``[wairu.project]`` dict (missing keys → defaults).
    """
    if not isinstance(config, ProjectContextConfig):
        config = ProjectContextConfig.from_config(config)
    if not config.enabled:
        return ""

    try:
        base = Path(cwd) if cwd is not None else Path.cwd()
    except OSError:
        return ""

    parts: list[str] = []
    try:
        found = find_context_file(base, config.context_file)
        if found is not None:
            text = load_context_text(found, config.max_chars)
            if text:
                parts.append(
                    f"--- Project context ({found.name}) ---\n"
                    f"{text}\n"
                    f"--- End project context ---"
                )
    except Exception as e:
        logger.debug("Project context file skipped: %s", e)

    return "\n\n".join(parts)


__all__ = [
    "DEFAULT_CONTEXT_FILE",
    "DEFAULT_MAX_CHARS",
    "ProjectContextConfig",
    "build_project_context_block",
    "find_context_file",
    "load_context_text",
]
