# src/wairu/plugins/builtin/files.py
"""Files Plugin — precise filesystem tools separate from the shell.

Provides the agent with read-only exploration and low-risk edit tools that
match what other coding agents (Claude Code, Codex, Hermes, OpenCode) offer:

* ``list_dir``   — list directory entries with type / size / mtime.
* ``glob``       — find files matching a glob pattern (recursive by default).
* ``grep``       — search file *contents* with regex, return matching lines.
* ``read_file_lines`` — paginated file read (offset/limit) for large files.
* ``patch_file`` — targeted find-and-replace edit with uniqueness guard.

Why a dedicated plugin (vs. just ``run_command``)?
--------------------------------------------------
``run_command`` is ``requires_approval=True`` / ``risk_level="high"`` because it
grants arbitrary shell execution.  Forcing the agent to shell out for basic
navigation means either (a) the agent is constantly blocked on approval
prompts, or (b) the user pre-approves ``run_command`` and loses all
granularity.  These read/edit tools are individually scoped and individually
approvable, which is the model every mature coding agent uses.

Security
--------
* ``read_file_lines`` / ``list_dir`` / ``glob`` / ``grep`` are read-only and
  default to ``risk_level="low"``.
* ``patch_file`` mutates a file; it is ``risk_level="medium"`` and requires
  approval.  It refuses to overwrite if ``old_string`` is not unique, so the
  agent can't accidentally clobber a sibling occurrence.
* All tools honour ``allowed_dirs`` for sandboxing when configured.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, ClassVar

from wairu.plugins.base import WairuPlugin, tool
from wairu.plugins.text_edits import (
    apply_text_edits,
    byte_revision,
    decode_editable,
    replace_unique_text,
    write_revision,
)
from wairu.plugins.workspace import resolve_workspace_path

logger = logging.getLogger(__name__)

# Safety defaults
_DEFAULT_MAX_READ: int = 1_000_000  # characters per read_file_lines call
_DEFAULT_MAX_GREP: int = 200  # max matching lines returned by grep
_DEFAULT_MAX_GREP_FILE_BYTES: int = 5_000_000  # skip files larger than this in grep
_DEFAULT_MAX_GLOB: int = 1_000  # max paths returned by glob


class FilesPlugin(WairuPlugin):
    """Built-in plugin for precise filesystem navigation and editing.

    Configuration (via ``[wairu.plugins.files]``)::

        allowed_dirs = []             # restrict to these dirs (empty = no restriction)
        max_read_size = 1000000       # max characters per read_file_lines
        max_grep_results = 200        # max matching lines from grep
        max_glob_results = 1000       # max paths from glob
    """

    name = "files"
    version = "1.0.0"
    description = "Precise filesystem navigation and editing tools"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["filesystem", "files", "builtin"]

    async def initialize(self) -> None:
        """Read configuration."""
        self.allowed_dirs: list[str] = self.config.get("allowed_dirs", [])
        self.max_read_size: int = int(self.config.get("max_read_size", _DEFAULT_MAX_READ))
        self.max_grep_results: int = int(self.config.get("max_grep_results", _DEFAULT_MAX_GREP))
        self.max_glob_results: int = int(self.config.get("max_glob_results", _DEFAULT_MAX_GLOB))
        self._initialized = True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve(self, path: str) -> Path:
        """Resolve and validate a path against allowed_dirs."""
        return resolve_workspace_path(path, self.allowed_dirs)

    @staticmethod
    def _entry_info(entry: Path) -> dict[str, Any]:
        """Build a compact stat dict for a directory entry."""
        try:
            stat = entry.lstat()
            return {
                "name": entry.name,
                "type": "link" if entry.is_symlink() else ("dir" if entry.is_dir() else "file"),
                "size": stat.st_size if entry.is_file() else 0,
                "modified": int(stat.st_mtime),
            }
        except OSError:
            return {"name": entry.name, "type": "unknown", "size": 0, "modified": 0}

    # ------------------------------------------------------------------
    # Read-only tools
    # ------------------------------------------------------------------

    @tool(
        description=(
            "List entries in a directory. Returns name, type (file/dir/link), "
            "size (bytes) and modified time for each entry. Use this to explore "
            "the project structure instead of shelling out to ls."
        ),
        risk_level="low",
        idempotent=True,
        owasp=["A01:2021-Broken Access Control"],
    )
    async def list_dir(
        self,
        path: str = ".",
        include_hidden: bool = False,
    ) -> dict[str, Any]:
        """List directory contents.

        Args:
            path: Directory to list (default: current working directory).
            include_hidden: Include dotfile entries when True.

        Returns:
            Dict with ``path`` and ``entries`` (list of {name, type, size, modified}).
        """
        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return {"error": str(exc)}

        if not resolved.exists():
            return {"error": f"Path not found: {path}"}
        if not resolved.is_dir():
            return {"error": f"Not a directory: {path}"}

        entries: list[dict[str, Any]] = []
        for child in sorted(resolved.iterdir(), key=lambda p: p.name):
            if not include_hidden and child.name.startswith("."):
                continue
            entries.append(self._entry_info(child))

        return {
            "path": str(resolved),
            "count": len(entries),
            "entries": entries,
        }

    @tool(
        description=(
            "Find files whose name matches a glob pattern (e.g. '**/*.py', "
            "'src/**/*.toml'). Recursive by default. Returns matching file paths."
        ),
        risk_level="low",
        idempotent=True,
        owasp=["A01:2021-Broken Access Control"],
    )
    async def glob(
        self,
        pattern: str,
        path: str = ".",
    ) -> dict[str, Any]:
        """Find files matching a glob pattern.

        Args:
            pattern: Glob pattern (supports ``**`` for recursion).
            path: Root directory to search from.

        Returns:
            Dict with ``pattern``, ``path``, ``count`` and ``matches`` (list of paths).
        """
        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return {"error": str(exc)}

        if not resolved.exists():
            return {"error": f"Path not found: {path}"}

        matches: list[str] = []
        seen: set[str] = set()
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            return {"error": "Glob pattern must be relative and stay under the search directory"}
        for found in resolved.glob(pattern):
            if self.allowed_dirs:
                try:
                    self._resolve(str(found))
                except (OSError, RuntimeError):
                    continue
            try:
                rel = str(found.relative_to(resolved)) if found != resolved else found.name
            except ValueError:
                rel = str(found)
            if rel in seen:
                continue
            seen.add(rel)
            matches.append(str(found))
            if len(matches) >= self.max_glob_results:
                truncated = True
                break
        else:
            truncated = False

        return {
            "pattern": pattern,
            "path": str(resolved),
            "count": len(matches),
            "matches": sorted(matches),
            "truncated": truncated if "truncated" in locals() else False,
        }

    @tool(
        description=(
            "Search file contents for a regex pattern and return matching lines "
            "with file paths and line numbers. Use this instead of shelling out "
            "to grep/rg. Searches text files recursively."
        ),
        risk_level="low",
        idempotent=True,
        owasp=["A01:2021-Broken Access Control"],
    )
    async def grep(
        self,
        pattern: str,
        path: str = ".",
        include: str = "*",
        max_results: int = 0,
    ) -> dict[str, Any]:
        """Search file contents with a regex.

        Args:
            pattern: Regular expression to search for.
            path: File or directory to search.
            include: Glob pattern to filter files (default: all files).
            max_results: Cap on number of matches (0 = use configured default).

        Returns:
            Dict with ``pattern``, ``count`` and ``matches``. Each match is
            ``{file, line, content}``.
        """
        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return {"error": str(exc)}

        if not resolved.exists():
            return {"error": f"Path not found: {path}"}

        try:
            regex = re.compile(pattern)
        except re.error as exc:
            return {"error": f"Invalid regex: {exc}"}

        if Path(include).is_absolute() or ".." in Path(include).parts:
            return {"error": "Include pattern must be relative and stay under the search directory"}
        cap = max_results if max_results > 0 else self.max_grep_results

        # Build the list of files to scan
        if resolved.is_file():
            files = [resolved]
        else:
            files = [
                p
                for p in resolved.rglob(include)
                if p.is_file()
                and not p.is_symlink()
                and ".git" not in p.parts
            ]

        matches: list[dict[str, Any]] = []
        files_searched = 0
        for file_path in files:
            try:
                if self.allowed_dirs:
                    file_path = self._resolve(str(file_path))
                if file_path.stat().st_size > _DEFAULT_MAX_GREP_FILE_BYTES:
                    continue
                files_searched += 1
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except (OSError, RuntimeError, UnicodeDecodeError):
                continue

            for lineno, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    matches.append(
                        {
                            "file": str(file_path),
                            "line": lineno,
                            "content": line[:500],
                        }
                    )
                    if len(matches) >= cap:
                        return {
                            "pattern": pattern,
                            "path": str(resolved),
                            "count": len(matches),
                            "files_searched": files_searched,
                            "matches": matches,
                            "truncated": True,
                        }

        return {
            "pattern": pattern,
            "path": str(resolved),
            "count": len(matches),
            "files_searched": files_searched,
            "matches": matches,
            "truncated": False,
        }

    @tool(
        description=(
            "Read a text file with optional line offset and limit. Returns lines "
            "numbered from 1. If the result is truncated, call again with its "
            "next_read arguments to continue on the same revision, including within a long line."
        ),
        risk_level="low",
        idempotent=True,
        owasp=["A01:2021-Broken Access Control"],
    )
    async def read_file_lines(
        self,
        path: str,
        offset: int = 1,
        limit: int = 500,
        column_offset: int = 0,
        expected_revision: str = "",
    ) -> dict[str, Any]:
        """Read a range of lines from a text file.

        Args:
            path: File to read.
            offset: 1-based line number to start from (default 1).
            limit: Maximum number of lines to return (default 500).
            column_offset: Zero-based Unicode character position in the first line.
            expected_revision: File byte revision from a previous read of this range.

        Returns:
            Dict with ``path``, ``offset``, ``limit``, ``total_lines`` and
            ``lines`` (list of ``"N|content"`` strings).
        """
        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return {"error": str(exc)}

        if not resolved.exists():
            return {"error": f"File not found: {path}"}
        if not resolved.is_file():
            return {"error": f"Not a file: {path}"}

        try:
            data = resolved.read_bytes()
        except OSError as exc:
            return {"error": f"Could not read file: {exc}"}

        revision = byte_revision(data)
        if expected_revision and revision != expected_revision:
            return {"error": "File revision changed. Start a new read to inspect the current file."}
        all_lines = data.decode("utf-8", errors="replace").splitlines()
        total = len(all_lines)

        if offset < 1:
            offset = 1
        if column_offset < 0 or (
            column_offset and (offset > total or column_offset > len(all_lines[offset - 1]))
        ):
            return {"error": "Column offset is outside the starting line."}
        last = min(total, offset + max(1, limit) - 1)
        remaining = self.max_read_size
        rendered = []
        next_read = None
        for number in range(offset, last + 1):
            line = all_lines[number - 1]
            prefix = f"{number}|"
            column = column_offset if number == offset else 0
            room = remaining - len(prefix)
            if len(line) - column > room:
                # Leave whole lines for the next page when possible. An oversized
                # first line must advance even when it is the only line requested.
                if not rendered:
                    if room <= 0:
                        return {"error": "Read budget cannot fit the line number and a character."}
                    rendered.append(prefix + line[column : column + room])
                    column += room
                next_read = {
                    "path": str(resolved),
                    "offset": number,
                    "limit": last - number + 1,
                    "column_offset": column,
                    "expected_revision": revision,
                }
                break
            rendered.append(prefix + line[column:])
            remaining -= len(rendered[-1])

        return {
            "path": str(resolved),
            "revision": revision,
            "offset": offset,
            "limit": limit,
            "total_lines": total,
            "lines": rendered,
            "truncated": next_read is not None,
            **({"column_offset": column_offset} if column_offset else {}),
            **({"next_read": next_read} if next_read else {}),
        }

    # ------------------------------------------------------------------
    # Edit tools
    # ------------------------------------------------------------------

    @tool(
        description=(
            "Apply a targeted find-and-replace edit to a file. The old_string "
            "must appear exactly once in the file (uniqueness guard). Creates "
            "the file if it does not exist when old_string is empty. Use this "
            "for precise edits instead of rewriting whole files."
        ),
        requires_approval=True,
        risk_level="medium",
        owasp=[
            "A01:2021-Broken Access Control",
            "A04:2021-Insecure Design",
        ],
    )
    async def patch_file(
        self,
        path: str,
        old_string: str,
        new_string: str,
        expected_revision: str = "",
    ) -> dict[str, Any]:
        """Apply a targeted find-and-replace edit to a file.

        Args:
            path: File to edit.
            old_string: Exact text to find. Must be unique in the file unless
                empty (in which case the file is created/overwritten with
                new_string).
            new_string: Text to replace it with.
            expected_revision: Optional revision from read_file_lines or "absent" for creation.

        Returns:
            Dict describing the result, including ``path`` and ``replaced`` count.
        """
        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return {"error": str(exc)}

        # Create-new path
        if not old_string:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            try:
                revision = write_revision(resolved, new_string.encode("utf-8"), expected_revision)
            except (OSError, ValueError) as exc:
                return {"error": str(exc)}
            return {
                "path": str(resolved),
                "created": True,
                "revision": revision,
                "replaced": 0,
                "size": len(new_string.encode("utf-8")),
            }

        if not resolved.exists():
            return {"error": f"File not found: {path}"}
        if not resolved.is_file():
            return {"error": f"Not a file: {path}"}

        try:
            content = decode_editable(resolved.read_bytes())
        except (OSError, ValueError) as exc:
            return {"error": f"Could not read file: {exc}"}

        new_content, occurrences = replace_unique_text(content, old_string, new_string)
        if occurrences == 0:
            return {
                "error": (
                    "old_string not found in file. Re-read the file to get the "
                    "exact current text before retrying."
                ),
                "path": str(resolved),
                "replaced": 0,
            }
        if occurrences > 1:
            return {
                "error": (
                    f"old_string appears {occurrences} times in the file — it must "
                    "be unique. Include more surrounding context to make it unique."
                ),
                "path": str(resolved),
                "occurrences": occurrences,
                "replaced": 0,
            }

        try:
            revision = write_revision(resolved, new_content.encode("utf-8"), expected_revision)
        except (OSError, ValueError) as exc:
            return {"error": str(exc)}
        return {
            "path": str(resolved),
            "created": False,
            "revision": revision,
            "replaced": 1,
            "size": len(new_content.encode("utf-8")),
        }

    @tool(
        description=(
            "Apply multiple find-and-replace edits to a single file in one "
            "call. Each edit must have 'old' (unique text to find) and 'new' "
            "(replacement). Edits apply in order. Use this for several "
            "non-overlapping changes to one file instead of many patch_file "
            "calls with approval round-trips."
        ),
        requires_approval=True,
        risk_level="medium",
        owasp=[
            "A01:2021-Broken Access Control",
            "A04:2021-Insecure Design",
        ],
    )
    async def edit_file(
        self,
        path: str,
        edits: list[dict[str, str]],
        expected_revision: str = "",
    ) -> dict[str, Any]:
        """Apply multiple find-and-replace edits to one file.

        Args:
            path: File to edit.
            edits: Ordered list of ``{old, new}`` mappings. Each ``old`` must
                be unique in the file at the point it is applied.
            expected_revision: Optional full-file revision from read_file_lines.

        Returns:
            Dict with ``path``, ``applied`` (count), ``failed`` (count),
            and optional ``errors``.
        """
        if not isinstance(edits, list) or not edits:
            return {"error": "edits must be a non-empty list of {old, new} objects"}

        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return {"error": str(exc)}
        if not resolved.exists() or not resolved.is_file():
            return {"error": f"File not found or not a file: {path}"}

        try:
            content = decode_editable(resolved.read_bytes())
        except (OSError, ValueError) as exc:
            return {"error": f"Could not read file: {exc}"}

        content, applied, errors = apply_text_edits(content, edits)

        if applied == 0:
            return {
                "path": str(resolved),
                "applied": 0,
                "failed": len(errors),
                "errors": errors,
            }

        try:
            revision = write_revision(resolved, content.encode("utf-8"), expected_revision)
        except (OSError, ValueError) as exc:
            return {"error": str(exc)}
        result: dict[str, Any] = {
            "path": str(resolved),
            "applied": applied,
            "revision": revision,
            "failed": len(errors),
            "size": len(content.encode("utf-8")),
        }
        if errors:
            result["errors"] = errors
        return result


__all__ = ["FilesPlugin"]
