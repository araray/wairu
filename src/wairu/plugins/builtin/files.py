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

import asyncio
import importlib.machinery
import importlib.util
import logging
import math
import os
import stat
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Event
from typing import Any, ClassVar, Literal

import regex
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from wairu.plugins.base import WairuPlugin, tool
from wairu.plugins.cpp_includes import CPP_FILE_SUFFIXES
from wairu.plugins.lexical_search import (
    GREP_CONTEXT_LIMIT,
    IgnoreRules,
    SearchBudget,
    SearchPage,
    SearchPageError,
    SearchSkip,
    discover_files,
    grep_line_matches,
    grouped_grep_page,
    inherited_ignore_rules,
    line_match,
    snapshot_text,
)
from wairu.plugins.line_reader import (
    LINE_BREAK_RE, MAX_TAIL_LINES, READ_FILE_RANGES_LIMIT, LinePageRequest, read_line_page, read_line_pages,
)
from wairu.plugins.patch_files import PatchDirectoryBusy, StalePatchTarget, write_revision_when_ready
from wairu.plugins.text_edits import (
    apply_text_edits,
    byte_revision,
    read_editable,
    rejected_edit_batch,
    replace_unique_text,
)
from wairu.plugins.workspace import (
    file_reference_dirs,
    missing_workspace_read_path,
    open_canonical_directory,
    resolve_workspace_path,
)

logger = logging.getLogger(__name__)

# Safety defaults
_DEFAULT_MAX_READ: int = 1_000_000  # characters per read_file_lines call
_DEFAULT_MAX_GREP: int = 200  # max matching lines returned by grep
_DEFAULT_MAX_GREP_FILE_BYTES: int = 5_000_000  # skip files larger than this in grep
_DEFAULT_MAX_GLOB: int = 1_000  # max paths returned by glob
DEFAULT_SEARCH_MATCH_BYTES = 64 * 1024
_SEARCH_SECONDS = 30.0
READ_FILE_RANGES = "read_file_ranges"
_RANGE_CHAR_LIMIT = 4096
_SYMBOL_SUGGESTIONS = ContextVar("symbol_suggestions", default=True)
_DEPENDENCY_DIRS = frozenset({
    ".venv", "venv", "node_modules", "__pycache__", ".tox", ".pytest_cache", ".mypy_cache", ".ruff_cache",
})
PRE_PAGE_GLOB_DESCRIPTION = (
    "Find files whose name matches a glob pattern (e.g. '**/*.py', "
    "'src/**/*.toml'). Recursive by default. Returns matching file paths."
)
PRE_PAGE_GREP_DESCRIPTION = (
    "Search file contents for a regex pattern and return matching lines "
    "with file paths and line numbers. Use this instead of shelling out "
    "to grep/rg. Searches text files recursively."
)
_SEARCH_PAGE_HELP = " Pass next_search to this tool for the next page when present."
PRE_IGNORE_GLOB_DESCRIPTION = PRE_PAGE_GLOB_DESCRIPTION + _SEARCH_PAGE_HELP
PRE_IGNORE_GREP_DESCRIPTION = PRE_PAGE_GREP_DESCRIPTION + _SEARCH_PAGE_HELP
_IGNORE_HELP = " Set include_ignored to false to apply project ignore files."
FILE_GLOB_DESCRIPTION = PRE_IGNORE_GLOB_DESCRIPTION + _IGNORE_HELP
_GLOB_KIND_HELP = ' Set kind="directory" to find directories or kind="any" for files and directories.'
FLAT_GREP_DESCRIPTION = PRE_IGNORE_GREP_DESCRIPTION + _IGNORE_HELP
_GROUPED_GREP_HELP = (
    ' Use view="grouped" for multiple matches to share file paths and revisions.'
    " To read a grouped hit, pass read_defaults to read_file_lines with path=file,"
    " expected_revision=revision, offset=line and column_offset=content_offset."
)
PRE_CONTEXT_GREP_DESCRIPTION = FLAT_GREP_DESCRIPTION + _GROUPED_GREP_HELP
GREP_CONTEXT_HELP = f" Set before and after (0–{GREP_CONTEXT_LIMIT} each) for surrounding numbered lines in the same result."
AGENT_GREP_DESCRIPTION = FLAT_GREP_DESCRIPTION + (
    ' Omit view for the compact "grouped" format, including when you plan to reread a hit.'
    " Grouped results share one path and revision per file. For read_file_lines, use read_defaults plus path=file,"
    " expected_revision=revision, offset=line and column_offset=content_offset."
    ' Set view="lines" when flat output is requested.'
)

REVISION_LINE_READER_DESCRIPTION = (
    "Read a text file with optional line offset and limit. Returns lines "
    "numbered from 1. If the result is truncated, call again with its "
    "next_read arguments to continue on the same revision, including within a long line."
)
FORWARD_LINE_READER_DESCRIPTION = (
    "Read numbered text lines. Limit each page with max_chars and continue the same revision with next_read."
)
PRE_ANCHORED_RANGE_DESCRIPTION = (
    "Read up to four independent source ranges in one call. Each range uses read_file_lines "
    "arguments with a 4096-character cap. Results stay in input order. Reuse next_read to continue."
)
ANCHORED_RANGE_DESCRIPTION = (
    "Read up to four bounded source ranges in request order. Use a unique literal `anchor` "
    "with `before` and `after` for context when the line number is unknown. A numbered range "
    "uses read_file_lines arguments. Reuse next_read to continue the pinned revision."
)
PRE_SYMBOL_RANGE_GUIDANCE = ANCHORED_RANGE_DESCRIPTION + (
    " A `symbol` reads one exact Python declaration by its case-sensitive short or qualified"
    " name, e.g. \"ToolDispatcher._execute_tool_round\"."
)
SYMBOL_RANGE_DESCRIPTION = (
    "Read known Python declarations with `symbol`: one exact case-sensitive short or qualified"
    " name, e.g. {\"path\":\"src/module.py\",\"symbol\":\"Class.method\"}. `symbol.start_line` and"
    " `symbol.end_line` describe the full selected declaration even if the page is truncated."
    " Use an `anchor` with `before`/`after` or a numbered range for other reads. Reuse next_read"
    " to continue the pinned revision."
)
ECMASCRIPT_SYMBOL_RANGE_DESCRIPTION = (
    "Read known Python, JavaScript and TypeScript declarations with `symbol`: one exact"
    " case-sensitive short or qualified name, e.g. {\"path\":\"src/module.py\",\"symbol\":\"Class.method\"}"
    " or {\"path\":\"src/app.tsx\",\"symbol\":\"UI.Panel.render\"}. `symbol.start_line` and"
    " `symbol.end_line` describe the full declaration span even if the page is truncated."
    " Use an `anchor` with `before`/`after` or a numbered range for other reads. Reuse next_read"
    " to continue the pinned revision."
)
CPP_SYMBOL_RANGE_DESCRIPTION = (
    "Read known Python, JavaScript, TypeScript and C++ declarations with `symbol`: one exact"
    " case-sensitive short or qualified name, e.g. {\"path\":\"src/module.py\",\"symbol\":\"Class.method\"},"
    " {\"path\":\"src/app.tsx\",\"symbol\":\"UI.Panel.render\"} or {\"path\":\"src/engine.cpp\",\"symbol\":\"namespace::function\"}."
    " C++ overloads stay ambiguous until `symbol` copies the exact selector from a symbol_ambiguous"
    " match (e.g. \"game::Board::step(int square) const\") together with that result's revision as"
    " expected_revision. `symbol.start_line` and `symbol.end_line` describe the full declaration span"
    " even if the page is truncated. Use an `anchor` with `before`/`after` or a numbered range for"
    " other reads. Reuse next_read to continue the pinned revision."
)
CPP_PYTHON_SYMBOL_RANGE_DESCRIPTION = (
    "Read known Python and C++ declarations with `symbol`: one exact case-sensitive short or"
    " qualified name, e.g. {\"path\":\"src/module.py\",\"symbol\":\"Class.method\"} or"
    " {\"path\":\"src/engine.cpp\",\"symbol\":\"namespace::function\"}. C++ overloads stay ambiguous"
    " until `symbol` copies the exact selector from a symbol_ambiguous match (e.g."
    " \"game::Board::step(int square) const\") together with that result's revision as"
    " expected_revision. `symbol.start_line` and `symbol.end_line` describe the full declaration"
    " span even if the page is truncated. Use an `anchor` with `before`/`after` or a numbered range"
    " for other reads. Reuse next_read to continue the pinned revision."
)
SYMBOL_PROPERTY_DESCRIPTION = (
    'One exact case-sensitive short or qualified declaration name, e.g. "UI.Panel.render".'
)
CPP_SYMBOL_PROPERTY_DESCRIPTION = (
    'One exact case-sensitive short or qualified declaration name, e.g. "UI.Panel.render" or'
    ' "namespace::function". C++ overloads are ambiguous; copy one exact selector (e.g.'
    ' "game::Board::step(int square) const") from the symbol_ambiguous matches as symbol.'
)
CPP_PYTHON_SYMBOL_PROPERTY_DESCRIPTION = (
    "Exact Python or C++ declaration name, e.g. Class.method or namespace::function. "
    "Copy a returned C++ overload selector to disambiguate."
)
_ECMASCRIPT_SUFFIXES = frozenset({
    ".js", ".jsx", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".tsx",
})
_ECMASCRIPT_LABELS = {
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "tsx": "TypeScript",
}
_SYMBOL_PARSE_BYTES = 512 * 1024


class _FileRange(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    path: str = Field(min_length=1, max_length=4096)
    offset: int = Field(default=1, ge=1)
    limit: int = Field(default=500, ge=1)
    column_offset: int = Field(default=0, ge=0)
    expected_revision: str = Field(default="", max_length=71)
    max_chars: int = Field(default=_RANGE_CHAR_LIMIT, ge=1, le=_RANGE_CHAR_LIMIT)
    tail_lines: int = Field(default=0, ge=0, le=MAX_TAIL_LINES)


def _tail_coordinates_match(offset: int, limit: int, column_offset: int, tail_lines: int) -> bool:
    return offset == 1 and column_offset == 0 and limit in (500, tail_lines)


class _AnchoredFileRange(_FileRange):
    anchor: str = Field(default="", max_length=256)
    before: int = Field(default=0, ge=0, le=GREP_CONTEXT_LIMIT)
    after: int = Field(default=0, ge=0, le=GREP_CONTEXT_LIMIT)


class _SymbolFileRange(_AnchoredFileRange):
    symbol: str = Field(default="", max_length=256)


def _reader_lines_for_ast_span(source: str, start_line: int, end_line: int) -> tuple[int, int]:
    """Map ast physical lines (CRLF/CR/LF) onto numbered-read lines.

    Numbered reads also split the Unicode and control separators that the ast
    parser treats as ordinary whitespace, so map both span ends by source
    offset instead of trusting the raw ast line numbers.
    """
    physical = reader_row = 1
    start = 1 if start_line == 1 else None
    end = 1
    for ending in LINE_BREAK_RE.finditer(source):
        if physical == end_line:
            end = reader_row
        if ending.group()[0] in "\r\n":
            physical += 1
            reader_row += 1
            if physical == start_line:
                start = reader_row
        else:
            reader_row += 1
    if start is None or physical <= end_line:
        if start is None:
            raise ValueError("line beyond end of source")
        end = reader_row
    return start, end


def _reader_rows_for_byte_span(payload: bytes, start_byte: int, end_byte: int) -> tuple[int, int]:
    """Map an exact source byte span onto numbered-read rows.

    Numbered reads split ``LINE_BREAK_RE`` boundaries (CRLF and the Unicode
    and control separators), so decode the byte prefixes and count those
    boundaries instead of trusting raw physical rows.  An exclusive end that
    lands after a line break points at the last occupied row.
    """
    start_prefix = payload[:start_byte].decode("utf-8")
    start = 1 + sum(1 for _ in LINE_BREAK_RE.finditer(start_prefix))
    end_prefix = payload[:end_byte].decode("utf-8")
    rows = 1
    last_break_end = 0
    for ending in LINE_BREAK_RE.finditer(end_prefix):
        rows += 1
        last_break_end = ending.end()
    if last_break_end and last_break_end == len(end_prefix):
        rows -= 1
    return start, rows


@contextmanager
def symbol_suggestion_scope(enabled: bool):
    """Keep the original missing-symbol behavior for earlier recorded turns."""
    token = _SYMBOL_SUGGESTIONS.set(enabled)
    try:
        yield
    finally:
        _SYMBOL_SUGGESTIONS.reset(token)


def _symbol_span(entry, span_for):
    try:
        start, end = span_for(entry)
    except ValueError:
        start = end = None
    result = {"qualified_name": entry.qualified_name, "start_line": start, "end_line": end}
    if (selector := getattr(entry, "selector", None)) and len(selector) <= 256:
        result["selector"] = selector
    return result


def _missing_symbol(entries, symbol, label, span_for, revision, budget):
    error = {"error": f"The {label} symbol {symbol!r} was not found.", "code": "symbol_not_found"}
    if not _SYMBOL_SUGGESTIONS.get():
        return error
    try:
        from semantiscan.analysis import suggest_declarations
    except ImportError:
        return error
    suggestions = []
    for entry in suggest_declarations(entries, symbol, checkpoint=budget.check):
        span = _symbol_span(entry, span_for)
        if span["start_line"] is not None:
            suggestions.append(span)
        budget.check()
    if suggestions:
        error.update(
            suggestions=suggestions, revision=revision,
            guidance="Retry with a suggested selector or qualified_name as symbol and this revision as expected_revision.",
        )
    return error


def _python_structure_available() -> bool:
    try:
        return importlib.util.find_spec("semantiscan") is not None
    except (ImportError, ValueError):
        return False


def _ecmascript_symbols_available() -> bool:
    """Whether the ECMAScript producer module and a grammar are importable.

    Resolves module specs without executing the producer module, so tool
    advertisement stays cheap and older Semantiscan releases without
    ``semantiscan.analysis.declarations`` keep the Python-only catalog even
    when tree-sitter grammars are installed.
    """
    try:
        if importlib.util.find_spec("tree_sitter") is None:
            return False
        if (importlib.util.find_spec("tree_sitter_javascript") is None
                and importlib.util.find_spec("tree_sitter_typescript") is None):
            return False
        parent_spec = importlib.util.find_spec("semantiscan")
        if parent_spec is None or not parent_spec.submodule_search_locations:
            return False
        analysis_spec = importlib.machinery.PathFinder.find_spec(
            "analysis", parent_spec.submodule_search_locations)
        if analysis_spec is None or not analysis_spec.submodule_search_locations:
            return False
        declarations_spec = importlib.machinery.PathFinder.find_spec(
            "declarations", analysis_spec.submodule_search_locations)
        return declarations_spec is not None
    except (ImportError, OSError, ValueError):
        return False


def _cpp_symbols_available() -> bool:
    """Whether the C++ producer module and the ``tree_sitter_cpp`` grammar exist.

    Resolves module specs without executing anything, mirroring
    :func:`_ecmascript_symbols_available`, so older Semantiscan releases
    without ``semantiscan.analysis.cpp_declarations`` keep the previous
    catalog even when the C++ grammar is installed.
    """
    try:
        if importlib.util.find_spec("tree_sitter") is None:
            return False
        if importlib.util.find_spec("tree_sitter_cpp") is None:
            return False
        parent_spec = importlib.util.find_spec("semantiscan")
        if parent_spec is None or not parent_spec.submodule_search_locations:
            return False
        analysis_spec = importlib.machinery.PathFinder.find_spec(
            "analysis", parent_spec.submodule_search_locations)
        if analysis_spec is None or not analysis_spec.submodule_search_locations:
            return False
        cpp_spec = importlib.machinery.PathFinder.find_spec(
            "cpp_declarations", analysis_spec.submodule_search_locations)
        return cpp_spec is not None
    except (ImportError, OSError, ValueError):
        return False


def _cpp_suffix_language(path: str) -> str | None:
    """Return ``"cpp"`` for known C++ suffixes, else *None*.

    Uses the producer's own ``cpp_language`` mapping when importable and the
    small fallback table otherwise, so a known C++ extension can still be
    routed to a ``symbol_parser_unavailable`` answer when the optional package
    is absent.
    """
    try:
        from semantiscan.analysis import cpp_language
    except (ImportError, OSError):
        return "cpp" if Path(path).suffix.lower() in CPP_FILE_SUFFIXES else None
    return "cpp" if cpp_language(path) == "cpp" else None


def file_range_parameters(*, anchored=True, symbol=False, symbol_description=""):
    model = _SymbolFileRange if symbol else (_AnchoredFileRange if anchored else _FileRange)
    schema = model.model_json_schema()
    if symbol_description:
        schema["properties"]["symbol"]["description"] = symbol_description
    return {"ranges": {
        "type": "array", "items": schema,
        "minItems": 1, "maxItems": READ_FILE_RANGES_LIMIT, "required": True,
    }}


class FilesPlugin(WairuPlugin):
    """Built-in plugin for precise filesystem navigation and editing.

    Configuration (via ``[wairu.plugins.files]``)::

        allowed_dirs = []             # restrict to these dirs (empty = no restriction)
        max_read_size = 1000000       # max characters per read_file_lines
        max_grep_results = 200        # max matching lines from grep
        max_glob_results = 1000       # max paths from glob
        max_search_match_bytes = 65536 # serialized matches per glob or grep page
        search_timeout_seconds = 30  # wall time allowed for a native search page
        batch_reads = false          # advertise read_file_ranges
    """

    name = "files"
    version = "1.0.0"
    description = "Precise filesystem navigation and editing tools"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["filesystem", "files", "builtin"]

    async def initialize(self) -> None:
        """Read configuration."""
        if type(self.config.get("batch_reads", False)) is not bool:
            raise ValueError("[wairu.plugins.files] batch_reads must be a boolean")
        self.allowed_dirs: list[str] = self.config.get("allowed_dirs", [])
        self.max_read_size: int = int(self.config.get("max_read_size", _DEFAULT_MAX_READ))
        self.max_grep_results: int = max(1, int(self.config.get("max_grep_results", _DEFAULT_MAX_GREP)))
        self.max_glob_results: int = max(1, int(self.config.get("max_glob_results", _DEFAULT_MAX_GLOB)))
        self.max_search_match_bytes = self.config.get("max_search_match_bytes", DEFAULT_SEARCH_MATCH_BYTES)
        if type(self.max_search_match_bytes) is not int or self.max_search_match_bytes <= 0:
            raise ValueError("max_search_match_bytes must be a positive integer")
        self.search_timeout = float(self.config.get("search_timeout_seconds", _SEARCH_SECONDS))
        if not math.isfinite(self.search_timeout) or self.search_timeout <= 0:
            raise ValueError("search_timeout_seconds must be a positive finite duration")
        self._initialized = True

    def _discover_tools(self):
        definitions = super()._discover_tools()
        if not self.config.get("batch_reads", False):
            return [definition for definition in definitions if definition.name != READ_FILE_RANGES]
        batch = next(definition for definition in definitions if definition.name == READ_FILE_RANGES)
        if _cpp_symbols_available():
            if _ecmascript_symbols_available():
                batch.parameters = file_range_parameters(
                    symbol=True, symbol_description=CPP_SYMBOL_PROPERTY_DESCRIPTION)
                batch.description = CPP_SYMBOL_RANGE_DESCRIPTION
            else:
                batch.parameters = file_range_parameters(
                    symbol=True, symbol_description=CPP_PYTHON_SYMBOL_PROPERTY_DESCRIPTION)
                batch.description = CPP_PYTHON_SYMBOL_RANGE_DESCRIPTION
        elif _ecmascript_symbols_available():
            batch.parameters = file_range_parameters(symbol=True, symbol_description=SYMBOL_PROPERTY_DESCRIPTION)
            batch.description = ECMASCRIPT_SYMBOL_RANGE_DESCRIPTION
        elif _python_structure_available():
            batch.parameters = file_range_parameters(symbol=True)
            batch.description = SYMBOL_RANGE_DESCRIPTION
        else:
            batch.parameters = file_range_parameters()
        return definitions

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve(self, path: str, *, write: bool = False) -> Path:
        """Resolve and validate a path against allowed_dirs."""
        if checkout := getattr(self, "worker_checkout", None):
            return checkout.resolve(path, self.allowed_dirs, write=write)
        return resolve_workspace_path(path, self.allowed_dirs, reference_dirs=() if write else file_reference_dirs.get())

    def _missing_read_path(self, path: str, *, label: str, kind: str | None = None) -> dict[str, Any]:
        resolve = None if self.config.get("_canonical_search") else self._resolve
        return missing_workspace_read_path(path, resolve, label=label, kind=kind)

    @staticmethod
    def _entry_info(directory: Path, name: str, handle: int | None) -> dict[str, Any]:
        """Build a compact stat dict for a directory entry."""
        try:
            info = os.stat(name, dir_fd=handle, follow_symlinks=False) if handle is not None else (directory / name).lstat()
            return {
                "name": name,
                "type": "link" if stat.S_ISLNK(info.st_mode) else ("dir" if stat.S_ISDIR(info.st_mode) else "file"),
                "size": info.st_size if stat.S_ISREG(info.st_mode) else 0,
                "modified": int(info.st_mtime),
            }
        except OSError:
            return {"name": name, "type": "unknown", "size": 0, "modified": 0}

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
        stop = Event()
        try:
            return await asyncio.to_thread(self._list_dir, path, include_hidden, stop)
        finally:
            stop.set()

    def _list_dir(self, path: str, include_hidden: bool, stop: Event) -> dict[str, Any]:
        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return {"error": str(exc)}

        if not resolved.exists():
            return self._missing_read_path(path, label="Path", kind="dir")
        if not resolved.is_dir():
            return {"error": f"Not a directory: {path}"}

        entries: list[dict[str, Any]] = []
        try:
            with open_canonical_directory(resolved) as handle:
                by_descriptor = (handle is not None and os.listdir in os.supports_fd
                                 and os.stat in os.supports_dir_fd and os.stat in os.supports_follow_symlinks)
                names = os.listdir(handle if by_descriptor else resolved)
                for name in sorted(names):
                    if stop.is_set():
                        raise asyncio.CancelledError
                    if include_hidden or not name.startswith("."):
                        entries.append(self._entry_info(resolved, name, handle if by_descriptor else None))
        except OSError as exc:
            return {"error": f"Could not list directory: {exc}"}

        return {
            "path": str(resolved),
            "count": len(entries),
            "entries": entries,
        }

    @tool(
        description=FILE_GLOB_DESCRIPTION + _GLOB_KIND_HELP,
        risk_level="low",
        idempotent=True,
        owasp=["A01:2021-Broken Access Control"],
    )
    async def glob(
        self,
        pattern: str,
        path: str = ".",
        max_results: int = 0,
        cursor: str = "",
        include_ignored: bool = True,
        include_dependencies: bool = True,
        kind: Literal["file", "directory", "any"] = "file",
    ) -> dict[str, Any]:
        """Find paths matching a glob pattern.

        Args:
            pattern: Glob pattern (supports ``**`` for recursion).
            path: Root directory to search from.
            max_results: Page size up to the configured ceiling (0 uses the ceiling).
            cursor: Continuation returned by a previous page.
            include_ignored: Search ignored paths as usual. False applies project ignore rules.
            include_dependencies: Include installed dependency and tool cache directories.
            kind: Match regular files, directories, or either. Defaults to files.

        Returns:
            Dict with ``pattern``, ``path``, ``count`` and ``matches`` (list of paths).
        """
        if kind not in ("file", "directory", "any"):
            return {"error": "Glob kind must be file, directory or any"}
        return await self._run_search(
            self._glob, pattern, path, max_results, cursor, include_ignored, include_dependencies, kind,
        )

    def _glob(self, pattern: str, path: str, max_results: int, cursor: str, include_ignored: bool,
              include_dependencies: bool, kind: str, budget: SearchBudget) -> dict[str, Any]:
        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return {"error": str(exc)}

        if not resolved.exists():
            return self._missing_read_path(path, label="Path", kind="dir")
        if not resolved.is_dir():
            return {"error": f"Not a directory: {path}"}

        parsed = Path(pattern)
        if not parsed.parts or parsed.anchor or ".." in parsed.parts:
            return {"error": "Glob pattern must be relative and stay under the search directory"}
        skipped = Counter()
        cap = min(max_results, self.max_glob_results) if max_results > 0 else self.max_glob_results
        query = {"pattern": pattern, "path": str(resolved)}
        if not include_ignored:
            query["include_ignored"] = False
        if not include_dependencies:
            query["include_dependencies"] = False
        if kind != "file":
            query["kind"] = kind
        page = SearchPage("glob", query, cursor, count_limit=cap, byte_limit=self.max_search_match_bytes)
        rules = None if include_ignored else self._ignore_rules(resolved, directory=True, budget=budget)
        paths = discover_files(
            resolved, parsed, recursive=len(parsed.parts) == 1, budget=budget, skipped=skipped, rules=rules,
            excluded_directories=frozenset() if include_dependencies else _DEPENDENCY_DIRS, kind=kind,
        ) if include_ignored or rules is not None else ()
        for found in paths:
            if not self._search_path_current(found):
                skipped["unavailable_file"] += 1
                continue
            try:
                if not page.add(str(found)):
                    break
            except UnicodeEncodeError:
                skipped["invalid_path_encoding"] += 1

        return {
            **query,
            **page.fields(max_results, sort_paths=True),
            **({"skipped": dict(skipped)} if skipped else {}),
        }

    @tool(
        description=PRE_CONTEXT_GREP_DESCRIPTION + GREP_CONTEXT_HELP,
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
        cursor: str = "",
        include_ignored: bool = True,
        view: Literal["lines", "grouped"] = "lines",
        include_dependencies: bool = True,
        before: int = 0,
        after: int = 0,
    ) -> dict[str, Any]:
        """Search file contents with a regex.

        Args:
            pattern: Regular expression to search for.
            path: File or directory to search.
            include: Glob pattern to filter files (default: all files).
            max_results: Match cap up to the configured ceiling (0 uses the ceiling).
            cursor: Continuation returned by a previous page.
            include_ignored: Search ignored paths as usual. False applies project ignore rules.
            view: Use grouped for a shared path and revision per file. The lines view returns flat matches.
            include_dependencies: Include installed dependency and tool cache directories.
            before: Include up to 24 lines of context before each match.
            after: Include up to 24 lines of context after each match.

        Returns:
            A page with flat ``matches`` or grouped ``files``, plus ``count``
            and ``next_search`` when more hits are available.
        """
        if view not in ("lines", "grouped"):
            return {"error": "Grep view must be 'lines' or 'grouped'.", "code": "invalid_args"}
        if any(type(count) is not int or not 0 <= count <= GREP_CONTEXT_LIMIT for count in (before, after)):
            return {"error": f"Grep before and after must be integers from 0 to {GREP_CONTEXT_LIMIT}.", "code": "invalid_args"}
        page = await self._run_search(self._grep, pattern, path, include, max_results, cursor, include_ignored,
                                      include_dependencies, before, after)
        return grouped_grep_page(page) if view == "grouped" and "matches" in page else page

    async def _run_search(self, operation, *args) -> dict[str, Any]:
        budget = SearchBudget(self.search_timeout)
        try:
            async with asyncio.timeout(self.search_timeout):
                return await asyncio.to_thread(operation, *args, budget)
        except TimeoutError:
            return {"error": "The search ran out of time. Narrow the path or pattern and retry.", "code": "search_timeout"}
        except SearchPageError as exc:
            return {"error": str(exc), "code": exc.code}
        finally:
            budget.stop.set()

    def _grep(self, pattern: str, path: str, include: str, max_results: int, cursor: str, include_ignored: bool,
              include_dependencies: bool, before: int, after: int, budget: SearchBudget) -> dict[str, Any]:
        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return {"error": str(exc)}
        if self.config.get("_canonical_search") and resolved != Path(path):
            return {"error": "The search directory changed since it was selected", "code": "search_root_changed"}

        if not resolved.exists():
            return self._missing_read_path(path, label="Path")

        try:
            pattern_regex = regex.compile(pattern, regex.VERSION0)
        except (regex.error, ValueError, OverflowError, RecursionError) as exc:
            return {"error": f"Invalid regex: {exc}"}

        parsed = Path(include or "*")
        if not parsed.parts or parsed.anchor or ".." in parsed.parts:
            return {"error": "Include pattern must be relative and stay under the search directory"}
        cap = min(max_results, self.max_grep_results) if max_results > 0 else self.max_grep_results
        skipped = Counter()
        directory = resolved.is_dir()
        if not directory and not resolved.is_file():
            return {"error": f"Search path is not a regular file or directory: {path}"}

        query = {"pattern": pattern, "path": str(resolved), "include": include or "*"}
        if not include_ignored:
            query["include_ignored"] = False
        if not include_dependencies:
            query["include_dependencies"] = False
        if before:
            query["before"] = before
        if after:
            query["after"] = after
        page = SearchPage("grep", query, cursor, count_limit=cap, byte_limit=self.max_search_match_bytes)
        rules = None if include_ignored else self._ignore_rules(resolved, directory=directory, budget=budget)
        if not include_ignored and rules is None:
            files = ()
        elif directory:
            files = discover_files(
                resolved, parsed, recursive=True, budget=budget, skipped=skipped, rules=rules,
                excluded_directories=frozenset() if include_dependencies else _DEPENDENCY_DIRS,
            )
        else:
            files = (resolved,)
        files_searched = 0
        pinned = getattr(getattr(self, "worker_checkout", None), "read_revision", None)
        for file_path in files:
            budget.check()
            try:
                str(file_path).encode("utf-8")
                if not self._search_path_current(file_path):
                    raise SearchSkip("unavailable_file")
                payload = snapshot_text(file_path, _DEFAULT_MAX_GREP_FILE_BYTES, budget.stop)
                revision = byte_revision(payload) if pinned else None
                if pinned and revision != pinned:
                    raise SearchSkip("admitted_revision_changed")
            except SearchSkip as exc:
                skipped[str(exc)] += 1
                continue
            except UnicodeEncodeError:
                skipped["invalid_path_encoding"] += 1
                continue
            except (OSError, RuntimeError):
                skipped["unavailable_file"] += 1
                continue

            files_searched += 1
            for lineno, line, found, context in grep_line_matches(payload, pattern_regex, budget, before, after):
                revision = revision or byte_revision(payload)
                hit = line_match(file_path, lineno, line, revision, found.start(), found.end())
                if context:
                    hit["context"] = context
                if not page.add(hit):
                    break
            if page.truncated:
                break

        return {
            "pattern": pattern,
            "path": str(resolved),
            "files_searched": files_searched,
            **page.fields(max_results),
            **({"skipped": dict(skipped)} if skipped else {}),
        }

    def _ignore_rules(self, path: Path, *, directory: bool, budget: SearchBudget) -> IgnoreRules | None:
        checkout = getattr(self, "worker_checkout", None)
        if getattr(checkout, "read_revision", None):
            # An accelerated single-file review has no sibling-file read grant.
            return IgnoreRules()
        roots = [Path(root).expanduser().resolve() for root in self.allowed_dirs]
        if checkout and getattr(checkout, "root", None):
            roots.append(checkout.root)
        elif not checkout:
            roots.extend(Path(root) for root in file_reference_dirs.get())
        scope = max((root for root in roots if path.is_relative_to(root)), key=lambda root: len(root.parts), default=None)
        if scope is None:
            cwd = Path.cwd().resolve()
            scope = cwd if path.is_relative_to(cwd) else path if directory else path.parent
        return inherited_ignore_rules(scope, path, directory=directory, budget=budget)

    def _search_path_current(self, path: Path) -> bool:
        try:
            if self.allowed_dirs or getattr(self, "worker_checkout", None):
                return self._resolve(str(path)) == path
            return path.resolve(strict=True) == path
        except (OSError, RuntimeError):
            return False

    @tool(
        description="Read numbered lines or tail_lines. Cap with max_chars and continue with next_read.",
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
        max_chars: int = 0,
        tail_lines: int = 0,
    ) -> dict[str, Any]:
        """Read a range of lines from a text file.

        Args:
            path: File to read.
            offset: 1-based line number to start from (default 1).
            limit: Maximum number of lines to return (default 500).
            column_offset: Zero-based Unicode character position in the first line.
            expected_revision: File byte revision from a previous read of this range.
            max_chars: Returned character cap including line prefixes. Zero uses the configured limit.
            tail_lines: Read this many rows from the end (1 to 10000). Leave offset and column_offset at their defaults.
                Leave limit at its default or set it to the same count.

        Returns:
            Dict with ``path``, ``offset``, ``limit``, ``total_lines`` and
            ``lines`` (list of ``"N|content"`` strings).
        """
        if type(max_chars) is not int or max_chars < 0:
            return {"error": "max_chars must be a nonnegative integer."}
        if type(tail_lines) is not int or not 0 <= tail_lines <= MAX_TAIL_LINES:
            return {"error": f"tail_lines must be an integer between 0 and {MAX_TAIL_LINES}."}
        if tail_lines and not _tail_coordinates_match(offset, limit, column_offset, tail_lines):
            return {"error": "With tail_lines, omit offset, limit and column_offset or set limit to the same count."}
        budget = min(max_chars, self.max_read_size) if max_chars else self.max_read_size
        stop = Event()
        try:
            scope = getattr(self, "worker_checkout", None)
            if scope is not None and getattr(scope, "git_source", None) is not None:
                page = await self._read_committed_line_page(
                    path, offset, limit, column_offset, expected_revision, budget, stop, tail_lines, scope.git_source,
                )
            else:
                page = await asyncio.to_thread(
                    self._read_line_page, path, offset, limit, column_offset, expected_revision, budget, stop, tail_lines,
                )
        finally:
            stop.set()
        if max_chars and page.get("next_read"):
            page["next_read"]["max_chars"] = max_chars
        return page

    async def _read_committed_line_page(self, path, offset, limit, column, expected, budget, stop, tail_lines, source):
        from wairu.sessions.workflow_git import read_review_git_blob

        try:
            resolved = self._resolve(path)
            revision = self._effective_line_revision(expected)
            if revision is None:
                return {"error": "This review requires its admitted file revision"}
            content = await read_review_git_blob(source, revision)
        except (OSError, ValueError) as exc:
            return {"error": str(exc)}
        page = await asyncio.to_thread(
            read_line_page, resolved, offset, limit, column, revision, budget, stop, tail_lines=tail_lines, content=content,
        )
        if "error" not in page:
            page["workflow_git"] = {key: source[key] for key in ("head", "blob")}
        return page

    @tool(
        description=ANCHORED_RANGE_DESCRIPTION,
        risk_level="low",
        idempotent=True,
    )
    async def read_file_ranges(self, ranges: list[dict[str, Any]]) -> dict[str, Any]:
        """Read independent bounded pages with the same grants as read_file_lines."""
        if not isinstance(ranges, list) or not 1 <= len(ranges) <= READ_FILE_RANGES_LIMIT:
            return {"error": "Supply one to four source ranges.", "code": "invalid_args"}
        requests = []
        for index, item in enumerate(ranges, 1):
            try:
                request = _SymbolFileRange.model_validate(item)
            except ValidationError:
                return {"error": f"Invalid read arguments at range {index}.", "code": "invalid_args"}
            if "\0" in request.path:
                return {"error": f"Invalid path at range {index}.", "code": "invalid_args"}
            if request.anchor and request.symbol:
                return {"error": f"Use either a symbol or an anchor at range {index}.", "code": "invalid_args"}
            if request.anchor:
                if (not request.anchor.strip() or "\0" in request.anchor or LINE_BREAK_RE.search(request.anchor)
                        or (request.offset, request.limit, request.column_offset, request.tail_lines) != (1, 500, 0, 0)):
                    return {"error": f"Use a single-line anchor with before and after at range {index}.",
                            "code": "invalid_args"}
            elif request.symbol:
                if (not request.symbol.strip() or request.symbol.strip() != request.symbol
                        or "\0" in request.symbol or LINE_BREAK_RE.search(request.symbol)
                        or (request.offset, request.limit, request.column_offset, request.tail_lines) != (1, 500, 0, 0)):
                    return {"error": f"Use an exact Python symbol name with before and after at range {index}.",
                            "code": "invalid_args"}
            elif request.before or request.after:
                return {"error": f"Context requires an anchor at range {index}.", "code": "invalid_args"}
            if request.tail_lines and not _tail_coordinates_match(
                request.offset, request.limit, request.column_offset, request.tail_lines,
            ):
                return {"error": f"With tail_lines at range {index}, omit offset, limit and column_offset "
                                 "or set limit to the same count.",
                        "code": "invalid_args"}
            requests.append(request)
        numbered, results = await asyncio.to_thread(self._group_numbered_ranges, requests)
        async with asyncio.TaskGroup() as group:
            scans = [group.create_task(self._read_numbered_ranges(path, members)) for path, members in numbered.items()]
            located = {index: group.create_task(self._read_file_range(request)) for index, request in enumerate(requests)
                       if request.anchor or request.symbol}
        for scan in scans:
            results.update(scan.result())
        results.update((index, task.result()) for index, task in located.items())
        pages = [results[index] for index in range(len(requests))]
        return {"results": self._coherent_range_pages(requests, pages)}

    def _group_numbered_ranges(self, requests):
        """Resolve each supplied path once, then share a scan among its aliases."""
        targets, groups, errors = {}, defaultdict(list), {}
        for index, request in enumerate(requests):
            if request.anchor or request.symbol:
                continue
            if request.path not in targets:
                targets[request.path] = self._line_target(request.path)
            target = targets[request.path]
            if isinstance(target, Path):
                groups[target].append((index, request))
            else:
                errors[index] = target
        return groups, errors

    async def _read_numbered_ranges(self, path, members):
        results, specifications = {}, []
        for index, request in members:
            expected = self._effective_line_revision(request.expected_revision)
            if expected is None:
                results[index] = {"error": "This review requires its admitted file revision"}
                continue
            specification = LinePageRequest(
                request.offset, request.limit, request.column_offset, expected,
                min(request.max_chars, self.max_read_size), request.tail_lines,
            )
            specifications.append((index, request.max_chars, specification))
        if not specifications:
            return results
        stop = Event()
        try:
            pages = await asyncio.to_thread(read_line_pages, path, [row[2] for row in specifications], stop)
        except OSError as exc:
            pages = [{"error": f"Could not read file: {exc}"} for _ in specifications]
        finally:
            stop.set()
        for (index, max_chars, _), page in zip(specifications, pages, strict=True):
            if continuation := page.get("next_read"):
                continuation["max_chars"] = max_chars
            results[index] = page
        return results

    @staticmethod
    def _coherent_range_pages(requests, pages):
        """Reject conflicting snapshots of one source, including separately located ranges."""
        revisions, resolved = defaultdict(set), defaultdict(set)
        for request, page in zip(requests, pages, strict=True):
            if "path" in page and "revision" in page and "error" not in page:
                revisions[page["path"]].add(page["revision"])
                resolved[request.path].add(page["path"])
        return [
            {"error": "The source changed during the batch. Read its ranges together again.", "code": "range_source_changed"}
            if len(revisions.get(page.get("path"), ())) > 1 or len(resolved.get(request.path, ())) > 1 else page
            for request, page in zip(requests, pages, strict=True)
        ]

    async def _read_file_range(self, request: _SymbolFileRange) -> dict[str, Any]:
        if request.symbol:
            position = await self._run_search(
                self._locate_file_symbol, request.path, request.symbol, request.expected_revision,
            )
            if "error" in position:
                return position
            offset = max(1, position["start_line"] - request.before)
            end = position["end_line"] + request.after
            page = await self.read_file_lines(
                request.path, offset=offset, limit=end - offset + 1,
                expected_revision=position["revision"], max_chars=request.max_chars,
            )
            if "error" in page:
                return page
            symbol_meta = {"qualified_name": position["qualified_name"],
                           "start_line": position["start_line"], "end_line": position["end_line"]}
            if position.get("selector"):
                symbol_meta["selector"] = position["selector"]
            return {**page, "symbol": symbol_meta}
        position = await self._run_search(self._locate_file_anchor, request.path, request.anchor, request.expected_revision)
        if "error" in position:
            return position
        line = position["line"]
        offset = max(1, line - request.before)
        page = await self.read_file_lines(
            request.path, offset=offset, limit=line - offset + 1 + request.after,
            expected_revision=position["revision"], max_chars=request.max_chars,
        )
        return page if "error" in page else {**page, "anchor_line": line}

    def _locate_file_symbol(self, path: str, symbol: str, expected_revision: str, budget: SearchBudget) -> dict[str, Any]:
        try:
            resolved = self._resolve(path)
            payload = snapshot_text(resolved, _SYMBOL_PARSE_BYTES, budget.stop)
        except FileNotFoundError as exc:
            hinted = self._missing_read_path(path, label="File", kind="file")
            if "error_code" not in hinted:
                return {"error": str(exc), "code": "symbol_source_unavailable"}
            return {**hinted, "code": "symbol_source_unavailable"}
        except SearchSkip as exc:
            return {"error": f"The source is unavailable for symbol lookup ({exc}).", "code": "symbol_source_unavailable"}
        except OSError as exc:
            return {"error": str(exc), "code": "symbol_source_unavailable"}
        revision = byte_revision(payload)
        pinned = getattr(getattr(self, "worker_checkout", None), "read_revision", None)
        if any(expected and expected != revision for expected in (expected_revision, pinned)):
            return {"error": "File revision changed. Start a new read to inspect the current file."}
        return self.locate_source_symbol(resolved, payload, symbol, revision, budget, requested_path=path)

    @staticmethod
    def locate_source_symbol(resolved: Path, payload: bytes, symbol: str, revision: str, budget: SearchBudget,
                             *, requested_path: str | None = None) -> dict[str, Any]:
        """Find a declaration in bytes already admitted by a workspace or Git reader."""
        if resolved.suffix in (".py", ".pyi"):
            return FilesPlugin._locate_python_file_symbol(resolved, payload, symbol, revision, budget)
        if _cpp_suffix_language(requested_path or str(resolved)) == "cpp":
            return FilesPlugin._locate_cpp_file_symbol(resolved, payload, symbol, revision, budget)
        return FilesPlugin._locate_ecmascript_file_symbol(resolved, payload, symbol, revision, budget)

    @staticmethod
    def _selected_symbol(entries, symbol: str, *, label: str, span_for, revision: str,
                         budget: SearchBudget, pin_ambiguity: bool = False) -> dict[str, Any]:
        """Shared match, ambiguity and not-found selection over declaration entries.

        ``span_for`` adapts an entry to reader rows; Python maps ast lines while
        ECMAScript and C++ map exact byte spans.  A failed map keeps the entry listed
        with ``None`` rows and never leaks source text.  C++ entries carry an
        optional overload ``selector``: the symbol argument may match the short
        name, qualified name or that selector exactly, and ambiguity matches
        expose it (bounded by the symbol length cap 256) so the exact overload can
        be reopened.  ``revision`` pins the ambiguity result for that reopen.
        """
        matches = [entry for entry in entries
                   if symbol in (entry.name, entry.qualified_name, getattr(entry, "selector", None))]
        if not matches:
            return _missing_symbol(entries, symbol, label, span_for, revision, budget)
        if len(matches) > 1:
            ambiguity = {"error": f"The {label} symbol {symbol!r} matches more than one declaration."
                                  " Retry with the exact qualified name or a returned overload selector.",
                         "code": "symbol_ambiguous", "matches": [_symbol_span(entry, span_for) for entry in matches[:4]]}
            if pin_ambiguity:
                ambiguity["revision"] = revision
            return ambiguity
        found = matches[0]
        try:
            start, end = span_for(found)
        except ValueError:
            return {"error": "The symbol span could not be mapped onto numbered lines. "
                             "Use a lexical or numbered read instead.",
                    "code": "symbol_span_unmapped"}
        selected = {"qualified_name": found.qualified_name, "start_line": start, "end_line": end}
        selector = getattr(found, "selector", None)
        if selector and len(selector) <= 256:
            selected["selector"] = selector
        return selected

    @staticmethod
    def _locate_python_file_symbol(
        resolved: Path, payload: bytes, symbol: str, revision: str, budget: SearchBudget,
    ) -> dict[str, Any]:
        try:
            source = payload.decode("utf-8-sig")
        except UnicodeDecodeError:
            return {"error": "The file is not valid UTF-8, so symbol lookup refused it.",
                    "code": "symbol_source_unavailable"}
        try:
            from semantiscan.analysis import extract_python_structure
        except (ImportError, OSError):
            return {"error": "Python symbol lookup requires the semantiscan package.",
                    "code": "symbol_parser_unavailable"}
        try:
            structure = extract_python_structure(source, str(resolved))
            entries = structure.symbols
        except (SyntaxError, RecursionError, MemoryError, ValueError):
            return {"error": "The Python source could not be parsed for symbol lookup.",
                    "code": "symbol_parse_failed"}
        if entries is None or structure.import_sites is None:
            return {"error": "The Python source could not be parsed for symbol lookup.",
                    "code": "symbol_parse_failed"}
        budget.check()
        selected = FilesPlugin._selected_symbol(
            entries, symbol, label="Python", revision=revision, budget=budget,
            span_for=lambda row: _reader_lines_for_ast_span(source, row.start_line, row.end_line),
        )
        return selected if "error" in selected else {**selected, "revision": revision}

    @staticmethod
    def _locate_cpp_file_symbol(
        resolved: Path, payload: bytes, symbol: str, revision: str, budget: SearchBudget,
    ) -> dict[str, Any]:
        try:
            # Imports through the public semantiscan.analysis parent package so
            # one warm import lock serves every worker.
            from semantiscan.analysis import extract_cpp_declarations
        except (ImportError, OSError):
            return {"error": "C++ symbol lookup requires the semantiscan package "
                             "with the tree-sitter-cpp grammar.",
                    "code": "symbol_parser_unavailable"}
        try:
            entries = extract_cpp_declarations(payload)
        except (ImportError, OSError):
            return {"error": "C++ symbol lookup requires its tree-sitter grammar package.",
                    "code": "symbol_parser_unavailable"}
        except (ValueError, RecursionError, MemoryError):
            return {"error": "The C++ source could not be parsed for symbol lookup.",
                    "code": "symbol_parse_failed"}
        budget.check()
        selected = FilesPlugin._selected_symbol(
            entries, symbol, label="C++", revision=revision, budget=budget, pin_ambiguity=True,
            span_for=lambda row: _reader_rows_for_byte_span(payload, row.start_byte, row.end_byte),
        )
        return selected if "error" in selected else {**selected, "revision": revision}

    @staticmethod
    def _locate_ecmascript_file_symbol(
        resolved: Path, payload: bytes, symbol: str, revision: str, budget: SearchBudget,
    ) -> dict[str, Any]:
        if resolved.suffix.lower() not in _ECMASCRIPT_SUFFIXES:
            return {"error": f"The requested file type has no named symbol parser: {resolved}",
                    "code": "symbol_language_unsupported"}
        try:
            # Both adapters import through the public semantiscan.analysis
            # parent package so one warm import lock serves every worker.
            from semantiscan.analysis import ecmascript_language, extract_ecmascript_declarations
        except (ImportError, OSError):
            return {"error": "Symbol lookup beyond Python requires the semantiscan package "
                             "with its tree-sitter grammars.",
                    "code": "symbol_parser_unavailable"}
        language = ecmascript_language(str(resolved))
        if language is None:
            return {"error": f"The requested file type has no named symbol parser: {resolved}",
                    "code": "symbol_language_unsupported"}
        label = _ECMASCRIPT_LABELS.get(language, language)
        try:
            entries = extract_ecmascript_declarations(payload, language=language)
        except (ImportError, OSError):
            return {"error": f"{label} symbol lookup requires its tree-sitter grammar package.",
                    "code": "symbol_parser_unavailable"}
        except (ValueError, RecursionError, MemoryError):
            return {"error": f"The {label} source could not be parsed for symbol lookup.",
                    "code": "symbol_parse_failed"}
        budget.check()
        selected = FilesPlugin._selected_symbol(
            entries, symbol, label=label, revision=revision, budget=budget,
            span_for=lambda row: _reader_rows_for_byte_span(payload, row.start_byte, row.end_byte),
        )
        return selected if "error" in selected else {**selected, "revision": revision}

    def _locate_file_anchor(self, path: str, anchor: str, expected_revision: str, budget: SearchBudget) -> dict[str, Any]:
        try:
            resolved = self._resolve(path)
            payload = snapshot_text(resolved, _DEFAULT_MAX_GREP_FILE_BYTES, budget.stop)
        except FileNotFoundError as exc:
            hinted = self._missing_read_path(path, label="File", kind="file")
            if "error_code" not in hinted:
                return {"error": str(exc), "code": "anchor_source_unavailable"}
            return {**hinted, "code": "anchor_source_unavailable"}
        except SearchSkip as exc:
            return {"error": f"The source is unavailable for anchor search ({exc}).", "code": "anchor_source_unavailable"}
        except OSError as exc:
            return {"error": str(exc), "code": "anchor_source_unavailable"}
        revision = byte_revision(payload)
        pinned = getattr(getattr(self, "worker_checkout", None), "read_revision", None)
        if any(expected and expected != revision for expected in (expected_revision, pinned)):
            return {"error": "File revision changed. Start a new read to inspect the current file."}
        source = payload.decode("utf-8", errors="replace")
        first = source.find(anchor)
        budget.check()
        if first < 0:
            return {"error": "The literal anchor was not found.", "code": "anchor_not_found"}
        line = 1 + sum(1 for _ in LINE_BREAK_RE.finditer(source, 0, first))
        second = source.find(anchor, first + 1)
        if second >= 0:
            following_line = line + sum(1 for _ in LINE_BREAK_RE.finditer(source, first, second))
            return {"error": "The literal anchor occurs more than once.", "code": "anchor_ambiguous",
                    "lines": [line, following_line], "revision": revision}
        return {"line": line, "revision": revision}

    def _read_line_page(
        self, path: str, offset: int, limit: int, column: int, expected: str, budget: int, stop: Event, tail_lines: int,
    ) -> dict[str, Any]:
        """Resolve the grant and open its target in the same worker that scans it."""
        resolved = self._line_target(path)
        if not isinstance(resolved, Path):
            return resolved
        expected = self._effective_line_revision(expected)
        if expected is None:
            return {"error": "This review requires its admitted file revision"}
        try:
            return read_line_page(
                resolved, offset, limit, column, expected, budget, stop, tail_lines=tail_lines,
                approved_revision=bool(getattr(getattr(self, "worker_checkout", None), "read_revision", None)),
            )
        except OSError as exc:
            return {"error": f"Could not read file: {exc}"}

    def _line_target(self, path: str) -> Path | dict[str, Any]:
        try:
            resolved = self._resolve(path)
        except PermissionError as exc:
            return {"error": str(exc)}

        if not resolved.exists():
            return self._missing_read_path(path, label="File", kind="file")
        if not resolved.is_file():
            return {"error": f"Not a file: {path}"}
        return resolved

    def _effective_line_revision(self, expected: str) -> str | None:
        if pinned := getattr(getattr(self, "worker_checkout", None), "read_revision", None):
            if expected and expected != pinned:
                return None
            return pinned
        return expected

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
            resolved = await asyncio.to_thread(self._resolve, path, write=True)
        except PermissionError as exc:
            return {"error": str(exc)}

        # Create-new path
        if not old_string:
            try:
                data = new_string.encode("utf-8")
                revision = await write_revision_when_ready(
                    resolved, data, expected_revision, create_parents=True,
                )
            except (PatchDirectoryBusy, StalePatchTarget) as exc:
                return exc.tool_result()
            except (OSError, ValueError) as exc:
                return {"error": str(exc)}
            return {
                "path": str(resolved),
                "created": True,
                "revision": revision,
                "replaced": 0,
                "size": len(data),
            }

        try:
            content, observed_revision = await asyncio.to_thread(read_editable, resolved, expected_revision)
        except FileNotFoundError:
            return {"error": f"File not found: {path}"}
        except IsADirectoryError:
            return {"error": f"Not a file: {path}"}
        except (OSError, ValueError) as exc:
            return {"error": f"Could not read file: {exc}"}

        new_content, occurrences = await asyncio.to_thread(replace_unique_text, content, old_string, new_string)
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
            data = new_content.encode("utf-8")
            revision = await write_revision_when_ready(resolved, data, observed_revision)
        except (PatchDirectoryBusy, StalePatchTarget) as exc:
            return exc.tool_result()
        except (OSError, ValueError) as exc:
            return {"error": str(exc)}
        return {
            "path": str(resolved),
            "created": False,
            "revision": revision,
            "replaced": 1,
            "size": len(data),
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
        atomic: bool = False,
    ) -> dict[str, Any]:
        """Apply multiple find-and-replace edits to one file.

        Args:
            path: File to edit.
            edits: Ordered list of ``{old, new}`` mappings. Each ``old`` must
                be unique in the file at the point it is applied.
            expected_revision: Optional full-file revision from read_file_lines.
            atomic: Require every replacement to apply before writing the file.

        Returns:
            Dict with ``path``, ``applied`` (count), ``failed`` (count),
            and optional ``errors``.
        """
        if not isinstance(edits, list) or not edits:
            return {"error": "edits must be a non-empty list of {old, new} objects"}

        try:
            resolved = await asyncio.to_thread(self._resolve, path, write=True)
        except PermissionError as exc:
            return {"error": str(exc)}
        try:
            content, observed_revision = await asyncio.to_thread(read_editable, resolved, expected_revision)
        except (FileNotFoundError, IsADirectoryError):
            return {"error": f"File not found or not a file: {path}"}
        except (OSError, ValueError) as exc:
            return {"error": f"Could not read file: {exc}"}

        rejected_anchors = [] if atomic else None
        content, applied, errors = await asyncio.to_thread(
            apply_text_edits, content, edits, rejected_anchors=rejected_anchors,
        )

        if atomic and errors:
            return {
                "path": str(resolved), "applied": 0, "failed": len(errors), "errors": errors,
                "error": rejected_edit_batch(errors, anchor_mismatch=bool(rejected_anchors)),
            }
        if applied == 0:
            return {
                "path": str(resolved),
                "applied": 0,
                "failed": len(errors),
                "errors": errors,
            }

        try:
            data = content.encode("utf-8")
            revision = await write_revision_when_ready(resolved, data, observed_revision)
        except (PatchDirectoryBusy, StalePatchTarget) as exc:
            return exc.tool_result()
        except (OSError, ValueError) as exc:
            return {"error": str(exc)}
        result: dict[str, Any] = {
            "path": str(resolved),
            "applied": applied,
            "revision": revision,
            "failed": len(errors),
            "size": len(data),
        }
        if errors:
            result["errors"] = errors
        return result


__all__ = ["FilesPlugin"]
