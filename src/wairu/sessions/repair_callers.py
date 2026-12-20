"""Verified Python caller excerpts for a scoped repair prompt."""

import ast
import re
from pathlib import Path, PurePosixPath

from wairu.plugins.code_dependencies import DependencyQuery, find_dependencies
from wairu.plugins.lexical_search import SearchBudget, SearchPageError, SearchSkip, snapshot_text
from wairu.plugins.text_edits import byte_revision
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.required_edits import valid_edit_paths
from wairu.sessions.session_redaction import redact_known_secrets

_MAX_IMPORTERS = 6
_MAX_CALLS_PER_FILE = 3
_MAX_FILE_BYTES = 1024 * 1024
_MAX_EXCERPT = 320
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
CALLER_READERS = frozenset({"grep", "read_file_lines"})


def repair_caller_seconds(protocol):
    seconds = (protocol or {}).get("repair_caller_search_seconds", 1.5)
    if type(seconds) not in (float, int) or not 0 <= seconds <= 15:
        raise ValueError("[wairu.protocol].repair_caller_search_seconds must be between 0 and 15 seconds.")
    return seconds


def read_repair_source(workspace, path, allowed_dirs, budget):
    budget.check()
    original = workspace / path
    if resolve_workspace_path(str(original), allowed_dirs) != original:
        raise SearchSkip("noncanonical_caller")
    return snapshot_text(original, _MAX_FILE_BYTES, budget.stop)


def repair_reads_admitted(scope, opening, files, readers=CALLER_READERS):
    approval = opening["headless_approval_policy"]
    return (files.get("enabled", True) is not False and readers <= set(scope)
            and readers <= set(approval["allowed_tools"])
            and approval.get("permission_mode") != "deny-all"
            and readers.isdisjoint(opening.get("headless_review_only", ())))


def effective_caller_files(files, persona_allow, hooks, readers=CALLER_READERS):
    if persona_allow is not None and not readers <= set(persona_allow):
        return {"enabled": False}
    if hooks and (hooks.has_pre_tool or hooks.has_post_tool):
        return {"enabled": False}
    return files or {}


def valid_caller_revisions(rows):
    return (isinstance(rows, list) and 1 <= len(rows) <= _MAX_IMPORTERS
            and all(isinstance(row, dict) and row.keys() == {"path", "revision"}
                    and isinstance(row["revision"], str) and _REVISION.fullmatch(row["revision"]) for row in rows)
            and valid_edit_paths([row["path"] for row in rows]))


def caller_sources_current(workspace, rows, allowed_dirs):
    budget = SearchBudget(1.5)
    try:
        return all(byte_revision(read_repair_source(Path(workspace), row["path"], allowed_dirs, budget)) == row["revision"]
                   for row in rows)
    except (OSError, RuntimeError, SearchSkip, SearchPageError):
        return False


def _dotted_name(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


def _aliases(nodes, import_lines, target):
    members, modules = set(), set()
    module_name = PurePosixPath(target).stem
    for node in nodes:
        if getattr(node, "lineno", None) not in import_lines:
            continue
        if isinstance(node, ast.ImportFrom):
            imported = (node.module or "").split(".")[-1]
            if imported == module_name or module_name == "__init__":
                members.update(alias.asname or alias.name for alias in node.names if alias.name != "*")
            else:
                modules.update(alias.asname or alias.name for alias in node.names if alias.name == module_name)
        elif isinstance(node, ast.Import):
            modules.update(alias.asname or alias.name for alias in node.names if alias.name.split(".")[-1] == module_name)
    return members, modules


def _call_rows(payload, import_lines, target, clean):
    # The dependency reader already restricted this source to supported numbered text.
    source = payload.decode("utf-8-sig")
    nodes = list(ast.walk(ast.parse(source)))
    members, modules = _aliases(nodes, import_lines, target)
    calls = []
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        name = _dotted_name(node.func)
        if name in members or any(name.startswith(module + ".") for module in modules):
            calls.append(node)

    def generator_argument(call):
        return any(isinstance(arg, ast.GeneratorExp) for arg in [*call.args, *(item.value for item in call.keywords)])

    rows = []
    for call in sorted(calls, key=lambda item: (not generator_argument(item), item.lineno, item.col_offset))[:_MAX_CALLS_PER_FILE]:
        text = ast.get_source_segment(source, call)
        if text:
            rows.append({"start_line": call.lineno, "end_line": call.end_lineno,
                         "excerpt": clean(text[:_MAX_EXCERPT]), "generator_argument": generator_argument(call),
                         **({"excerpt_truncated": True} if len(text) > _MAX_EXCERPT else {})})
    return rows


def repair_caller_context(workspace, target, allowed_dirs, seconds, *, clean):
    """Find candidate call expressions via scoped import edges and exact source snapshots."""
    if not seconds or PurePosixPath(target).suffix != ".py":
        return []
    root = Path(workspace)
    budget = SearchBudget(seconds)
    try:
        # Automatic discovery is confined to a workspace under the effective file grant.
        if resolve_workspace_path(str(root), allowed_dirs) != root:
            return []
        report = find_dependencies(root, root, [root], [root], DependencyQuery(target, "importers", 1),
                                   _MAX_IMPORTERS, budget, python_only=True, include_python_import_lines=True)
    except (OSError, RuntimeError, ImportError, SearchPageError):
        return []
    if report["status"] != "success" or report["dependency"]["resolved_file"] != target:
        return []

    candidates = {}
    for row in report["results"]:
        path = row["file_path"]
        if valid_edit_paths([path]) and redact_known_secrets(path) == path:
            candidates.setdefault((path, row["file_revision"]), set()).update(row["python_import_lines"])
    evidence = []
    for (path, revision), import_lines in candidates.items():
        try:
            data = read_repair_source(root, path, allowed_dirs, budget)
            if byte_revision(data) != revision:
                continue
            calls = _call_rows(data, import_lines, target, clean)
        except SearchPageError:
            break
        except (OSError, RuntimeError, SyntaxError, UnicodeError, SearchSkip):
            continue
        if calls:
            evidence.append({"path": path, "revision": revision, "calls": calls})
    return evidence
