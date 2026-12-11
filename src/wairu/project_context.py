# src/wairu/project_context.py
"""
Project intelligence: WAIRU.md context loading + git awareness (F3).

At session start (REPL and fly) Wairu looks for a project context file —
``WAIRU.md`` by default — in the working directory, walking up to the git
repository root (or the filesystem root when not inside a git repo).  The
nearest file wins.  Its content is injected into the system prompt as a
clearly delimited section, capped at a configurable size, together with a
short "Repository state" block (current branch, dirty-file count, recent
commit subjects) when inside a git repository.

Everything here is best-effort: a missing/unreadable file, a disabled
config section, a non-git directory, missing git, or any unexpected
failure degrades to "no project context" — never an error surfaced to
the user.

Configured via ``[wairu.project]``::

    [wairu.project]
    enabled = true
    context_file = "WAIRU.md"
    max_chars = 8000
    git = true
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_CONTEXT_FILE = "WAIRU.md"
DEFAULT_MAX_CHARS = 8000
GIT_TIMEOUT_SECONDS = 2.0


@dataclass(frozen=True)
class ProjectContextConfig:
    """Settings for project context injection, from ``[wairu.project]``.

    Attributes:
        enabled: Master switch for the whole feature (context file + git).
        context_file: Name of the project context file to look for.
        max_chars: Cap on injected characters; longer files are truncated
            with a marker. ``0`` disables the cap.
        git: Include the "Repository state" git block (branch, dirty-file
            count, recent commits) alongside the context file.
    """

    enabled: bool = True
    context_file: str = DEFAULT_CONTEXT_FILE
    max_chars: int = DEFAULT_MAX_CHARS
    git: bool = True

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
            git=bool(section.get("git", True)),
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


# ---------------------------------------------------------------------------
# Git awareness
# ---------------------------------------------------------------------------


def _run_git(args: list[str], cwd: Path, timeout: float = GIT_TIMEOUT_SECONDS) -> Optional[str]:
    """Run one git command; return stripped stdout, or ``None`` on any failure."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug("git %s skipped: %s", args, e)
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def collect_git_state(cwd: Path, timeout: float = GIT_TIMEOUT_SECONDS) -> Optional[str]:
    """Best-effort snapshot of the repository state for prompt injection.

    Returns a short multi-line block — current branch, dirty-file count,
    and the last 5 commit subjects — or ``None`` when ``cwd`` is not
    inside a git work tree or git is unavailable.  Each subprocess call
    is bounded by ``timeout`` seconds.  Never raises.
    """
    inside = _run_git(["rev-parse", "--is-inside-work-tree"], cwd, timeout)
    if inside != "true":
        return None

    lines: list[str] = []
    branch = _run_git(["branch", "--show-current"], cwd, timeout)
    if branch:
        lines.append(f"Branch: {branch}")
    else:
        # Detached HEAD: fall back to a short commit id when one exists.
        head = _run_git(["rev-parse", "--short", "HEAD"], cwd, timeout)
        lines.append(f"Branch: (detached at {head})" if head else "Branch: (no commits yet)")

    status = _run_git(["status", "--porcelain"], cwd, timeout)
    if status is not None:
        dirty = sum(1 for line in status.splitlines() if line.strip())
        lines.append(f"Uncommitted changes: {dirty} file(s)")

    log = _run_git(["log", "-5", "--pretty=format:%s"], cwd, timeout)
    if log:
        lines.append("Recent commits:")
        lines.extend(f"  - {subject}" for subject in log.splitlines() if subject.strip())

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# WAIRU.md generation (`wairu init`)
# ---------------------------------------------------------------------------

# Markers that make a directory "look like a project" — the guard that keeps
# `wairu init` from dropping a WAIRU.md into, say, the user's home directory.
PROJECT_MARKERS = (
    ".git",
    "pyproject.toml",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "setup.py",
    "setup.cfg",
    "Makefile",
)

# Directories elided from the generated directory map.
_MAP_SKIP_DIRS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "env",
    "build",
    "dist",
    "target",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".idea",
    ".vscode",
}


@dataclass
class ProjectInfo:
    """Best-effort facts about a project, detected from its manifests."""

    name: str
    languages: list[str]
    tooling: list[str]
    test_command: Optional[str] = None
    lint_command: Optional[str] = None


def looks_like_project(root: Path) -> bool:
    """True when ``root`` contains a recognizable project marker."""
    try:
        return any((Path(root) / marker).exists() for marker in PROJECT_MARKERS)
    except OSError:
        return False


def _load_toml(path: Path) -> dict[str, Any]:
    try:
        import tomllib
    except ImportError:  # pragma: no cover - Python < 3.11
        import tomli as tomllib
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, ValueError):  # TOMLDecodeError is a ValueError
        return {}
    return data if isinstance(data, dict) else {}


def _load_json(path: Path) -> dict[str, Any]:
    import json

    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def detect_project_info(root: Path) -> ProjectInfo:
    """Detect project name, language(s), tooling, and test/lint commands.

    Purely heuristic and best-effort: unreadable or malformed manifests
    contribute nothing.  The directory name is the fallback project name.
    """
    root = Path(root)
    info = ProjectInfo(name=root.resolve().name, languages=[], tooling=[])

    pyproject = _load_toml(root / "pyproject.toml") if (root / "pyproject.toml").is_file() else {}
    if pyproject or (root / "setup.py").is_file() or (root / "setup.cfg").is_file():
        info.languages.append("Python")
        tool = pyproject.get("tool", {}) if isinstance(pyproject.get("tool"), dict) else {}
        if pyproject:
            info.tooling.append("pyproject.toml")
            project = pyproject.get("project", {})
            project = project if isinstance(project, dict) else {}
            poetry = tool.get("poetry", {})
            poetry = poetry if isinstance(poetry, dict) else {}
            name = project.get("name") or poetry.get("name")
            if isinstance(name, str) and name.strip():
                info.name = name.strip()
        else:
            info.tooling.append("setup.py/setup.cfg")
        blob = str(pyproject)
        if "pytest" in tool or "pytest" in blob or (root / "tests").is_dir():
            info.test_command = "pytest"
        if "ruff" in tool or "ruff" in blob:
            info.lint_command = "ruff check ."

    package_json = (
        _load_json(root / "package.json") if (root / "package.json").is_file() else {}
    )
    if package_json:
        language = "TypeScript" if (root / "tsconfig.json").is_file() else "JavaScript"
        info.languages.append(language)
        info.tooling.append("package.json")
        name = package_json.get("name")
        if isinstance(name, str) and name.strip() and info.name == root.resolve().name:
            info.name = name.strip()
        scripts = package_json.get("scripts")
        scripts = scripts if isinstance(scripts, dict) else {}
        if scripts.get("test") and "no test specified" not in str(scripts["test"]):
            info.test_command = info.test_command or "npm test"
        if scripts.get("lint"):
            info.lint_command = info.lint_command or "npm run lint"

    if (root / "Cargo.toml").is_file():
        info.languages.append("Rust")
        info.tooling.append("Cargo.toml")
        package = _load_toml(root / "Cargo.toml").get("package")
        cargo_name = package.get("name") if isinstance(package, dict) else None
        if isinstance(cargo_name, str) and cargo_name.strip() and info.name == root.resolve().name:
            info.name = cargo_name.strip()
        info.test_command = info.test_command or "cargo test"

    if (root / "go.mod").is_file():
        info.languages.append("Go")
        info.tooling.append("go.mod")
        info.test_command = info.test_command or "go test ./..."

    if (root / "Makefile").is_file():
        info.tooling.append("Makefile")

    return info


def _directory_map(root: Path, max_depth: int = 2, per_dir: int = 20) -> list[str]:
    """Shallow directory map (top ``max_depth`` levels), skipping noise dirs."""
    lines: list[str] = []

    def _walk(directory: Path, depth: int) -> None:
        try:
            entries = sorted(
                directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
            )
        except OSError:
            return
        shown = 0
        indent = "  " * (depth - 1)
        for entry in entries:
            name = entry.name
            if name.startswith(".") or name in _MAP_SKIP_DIRS or name.endswith(".egg-info"):
                continue
            if shown >= per_dir:
                lines.append(f"{indent}...")
                break
            shown += 1
            if entry.is_dir():
                lines.append(f"{indent}{name}/")
                if depth < max_depth:
                    _walk(entry, depth + 1)
            else:
                lines.append(f"{indent}{name}")

    _walk(Path(root), 1)
    return lines


def generate_wairu_md(root: Path) -> str:
    """Render the content of a starter WAIRU.md for ``root``."""
    root = Path(root)
    info = detect_project_info(root)
    tree = "\n".join(_directory_map(root)) or "(empty)"

    language = ", ".join(info.languages) if info.languages else "(not detected)"
    tooling = ", ".join(info.tooling) if info.tooling else "(not detected)"
    commands: list[str] = []
    if info.test_command:
        commands.append(f"- Test: `{info.test_command}`")
    if info.lint_command:
        commands.append(f"- Lint: `{info.lint_command}`")
    if not commands:
        commands.append("- TODO: document how to test and lint this project.")
    commands_block = "\n".join(commands)

    return f"""# {info.name}

> Project context for Wairu. This file is injected into every Wairu session
> started inside this project — keep it short and current.

## Overview

TODO: one paragraph on what this project does.

## Language & tooling

- Language: {language}
- Tooling: {tooling}

## Commands

{commands_block}

## Directory map

```
{tree}
```

## Conventions

<!-- Document the rules an agent must follow in this repo: coding style,
     commit message format, review expectations, files that must not be
     touched. -->

- TODO: add project conventions.
- Wairu keeps local session data (e.g. `/undo` snapshots) under `.wairu/` —
  keep that directory out of version control (gitignore it).
"""


def write_wairu_md(root: Path, name: str = DEFAULT_CONTEXT_FILE) -> Optional[Path]:
    """Generate ``name`` under ``root`` when missing; never overwrite.

    Returns:
        The created path, or ``None`` when the file already exists.

    Raises:
        OSError: when the file cannot be written.
    """
    target = Path(root) / name
    if target.exists():
        return None
    target.write_text(generate_wairu_md(Path(root)), encoding="utf-8")
    return target


@dataclass(frozen=True)
class ProjectContextSnapshot:
    prompt: str = ""
    binding: str = ""
    instructions: str = ""


def build_project_context_block(
    cwd: Optional[Path] = None,
    config: ProjectContextConfig | dict[str, Any] | None = None,
    *,
    include_context_file: bool = True,
) -> str:
    """Render the project snapshot for a fresh system prompt."""
    return capture_project_context(cwd, config, include_context_file=include_context_file).prompt


def capture_project_context(
    cwd: Optional[Path] = None,
    config: ProjectContextConfig | dict[str, Any] | None = None,
    *,
    include_context_file: bool = True,
) -> ProjectContextSnapshot:
    """Capture the project prompt and its stable replay binding together.

    Combines the nearest context file (if any) with the git "Repository
    state" block (if inside a git repo). The replay binding omits the
    informational count of changed files. Never raises.

    Args:
        cwd: Directory to start from; defaults to the process working dir.
        config: A :class:`ProjectContextConfig` or the raw
            ``[wairu.project]`` dict (missing keys → defaults).
    """
    if not isinstance(config, ProjectContextConfig):
        config = ProjectContextConfig.from_config(config)
    if not config.enabled:
        return ProjectContextSnapshot()

    try:
        base = Path(cwd) if cwd is not None else Path.cwd()
    except OSError:
        return ProjectContextSnapshot()

    parts: list[str] = []
    try:
        found = find_context_file(base, config.context_file) if include_context_file else None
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

    instructions = "\n\n".join(parts)
    binding = list(parts)
    if config.git:
        try:
            git_state = collect_git_state(base)
            if git_state:
                parts.append(
                    f"--- Repository state ---\n{git_state}\n--- End repository state ---"
                )
                stable_state = "\n".join(
                    line for line in git_state.splitlines() if not line.startswith("Uncommitted changes: ")
                )
                binding.append(f"--- Repository state ---\n{stable_state}\n--- End repository state ---")
        except Exception as e:
            logger.debug("Git context skipped: %s", e)

    return ProjectContextSnapshot("\n\n".join(parts), "\n\n".join(binding), instructions)


__all__ = [
    "DEFAULT_CONTEXT_FILE",
    "DEFAULT_MAX_CHARS",
    "GIT_TIMEOUT_SECONDS",
    "PROJECT_MARKERS",
    "ProjectContextConfig",
    "ProjectInfo",
    "build_project_context_block",
    "collect_git_state",
    "detect_project_info",
    "find_context_file",
    "generate_wairu_md",
    "load_context_text",
    "looks_like_project",
    "write_wairu_md",
]
