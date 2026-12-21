# src/wairu/sessions/mutation_preview.py
"""
Diff previews for mutating file tools (F3).

Before a mutating file tool (``patch_file`` / ``edit_file`` from the files
plugin, ``write_file`` from the shell plugin) is approved, the dispatcher
computes what the tool WOULD write and renders a unified diff of the change.
The preview is surfaced to the approval flow (see
:class:`~wairu.sessions.tool_dispatch.ApprovalContext`) so the human sees
the exact edit — not just the raw arguments — before granting approval.

The preview mirrors each tool's own write logic WITHOUT side effects: it
never writes. A preview failure carries an ``error`` note. An invalid
all-or-nothing batch can be rejected before offering approval.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import stat
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Optional

from wairu.plugins.patch_files import PreparedFile
from wairu.plugins.text_edits import (
    EditReadLocation,
    StaleProposalRevision,
    apply_text_edits,
    byte_revision,
    canonical_file_revision,
    decode_editable,
    rejected_edit_batch,
    rejected_edit_locations,
    replace_unique_text,
)
from wairu.plugins.workspace import open_canonical_file, resolve_workspace_path

logger = logging.getLogger(__name__)

#: Tool names whose executions mutate a single target file and support
#: previews (and pre-image undo snapshots — see :mod:`wairu.sessions.undo`).
MUTATING_FILE_TOOLS: frozenset[str] = frozenset({"patch_file", "edit_file", "write_file"})

#: Files larger than this are not previewed (the diff would be unwieldy and
#: reading them on the approval path is wasteful).
_MAX_PREVIEW_BYTES = 2_000_000
_MAX_FEEDBACK_REPLACEMENTS = 8
_MAX_FEEDBACK_INPUT_CHARS = 8_192
_MAX_FEEDBACK_DIFF_BYTES = 2_048


@dataclass(frozen=True)
class MutationPreview:
    """What a mutating file tool is about to do to its target file.

    Attributes:
        path: Resolved target file path.
        is_creation: ``True`` when the target does not currently exist.
        diff: Unified diff of current vs. proposed content (``""`` when no
            textual diff could be computed — see ``error`` — or when the
            proposed content is identical).
        error: Why the preview could not produce a diff, if available.
        image_bytes: Total original and proposed bytes available for undo.
        rejected_batch: The preview verified that an all-or-nothing batch
            contains at least one failed replacement.
    """

    path: str
    is_creation: bool = False
    diff: str = ""
    error: Optional[str] = None
    revision: str | None = None
    proposed_revision: str | None = None
    failed_edits: int | None = None
    files: list[dict] | None = None
    proposed_text: str | None = field(default=None, repr=False, compare=False)
    image_bytes: int | None = field(default=None, repr=False, compare=False)
    rejected_batch: bool = False
    edit_locations: tuple[EditReadLocation, ...] = ()
    rejected_anchor: bool = False


def edit_rejection_reads(path: str, revision: str | None, locations: tuple[EditReadLocation, ...]) -> list[dict]:
    """Give an authorized reader bounded coordinates, never file contents."""
    reads = []
    for location in locations:
        entry = {
            "edit": location.edit, "basis": location.basis, "line": location.line, "column": location.column,
            "next_read": {
                "path": path, "offset": location.line, "column_offset": max(0, location.column - 80),
                "limit": 6, "max_chars": 2048, "expected_revision": revision,
            },
        }
        if location.line > 1:
            offset = max(1, location.line - 2)
            entry["before_read"] = {
                "path": path, "offset": offset, "column_offset": 0,
                "limit": location.line - offset, "max_chars": 768,
                "expected_revision": revision,
            }
        reads.append(entry)
    return reads


def edit_rejection_feedback(preview: MutationPreview, path: str) -> str:
    reads = edit_rejection_reads(path, preview.revision, preview.edit_locations)
    return (
        f"{preview.error}\nRead these candidate locations with read_file_lines. "
        "They are pinned to the file before the rejected batch. "
        "When a candidate line is not unique, first read its before_read window, "
        "identify the intended occurrence by that preceding context, and copy that "
        "unique context into both old and new using the pinned expected_revision. "
        "A surviving_anchor_line basis locates the context line, not the whole match.\n"
        f"{json.dumps(reads, ensure_ascii=True)}"
    )


def literal_replacement_diff(tool: str, arguments: dict[str, Any]) -> dict[str, Any] | None:
    """Summarize committed literal replacements using only their supplied text."""
    edits = arguments["edits"] if tool == "edit_file" else [
        {"old": arguments["old_string"], "new": arguments["new_string"]},
    ]
    remaining = _MAX_FEEDBACK_DIFF_BYTES
    excerpts = []
    omitted = max(0, len(edits) - _MAX_FEEDBACK_REPLACEMENTS)
    for index, edit in enumerate(edits[:_MAX_FEEDBACK_REPLACEMENTS], 1):
        old, new = edit["old"], edit.get("new", "")
        if old == new:
            continue
        if len(old) + len(new) > _MAX_FEEDBACK_INPUT_CHARS:
            omitted += 1
            continue
        diff = "\n".join(islice(difflib.unified_diff(old.splitlines(), new.splitlines(), n=0, lineterm=""), 2, None))
        size = len(json.dumps(diff))
        if not diff or size > remaining:
            omitted += 1
            continue
        excerpts.append({"replacement": index, "diff": diff})
        remaining -= size
    if excerpts or omitted:
        return {"excerpts": excerpts, "omitted_replacements": omitted}
    return None


def mutation_target_path(
    tool_name: str, arguments: dict[str, Any], *, definition: Any = None
) -> Optional[str]:
    """Resolved target path of a mutating file tool call, else ``None``.

    Args:
        tool_name: Tool name from the LLM call.
        arguments: The call's keyword arguments.

    Returns:
        The expanded/resolved path string for tools in
        :data:`MUTATING_FILE_TOOLS` with a usable ``path`` argument,
        ``None`` otherwise.
    """
    if tool_name not in MUTATING_FILE_TOOLS:
        return None
    raw = arguments.get("path")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        if getattr(definition, "execution_target", None) == "remote":
            return None
        owner = getattr(getattr(definition, "handler", None), "__self__", None)
        if getattr(owner, "worker_checkout", None):
            return str(owner._resolve(raw, write=True))
        roots = getattr(owner, "allowed_dirs", [])
        return str(resolve_workspace_path(raw, roots if isinstance(roots, list) else []))
    except (OSError, RuntimeError):
        return None


def compute_mutation_preview(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    definition: Any = None,
) -> Optional[MutationPreview]:
    """Compute the diff preview for a mutating file tool call.

    Args:
        tool_name: Tool name from the LLM call.
        arguments: The call's keyword arguments.

    Returns:
        A :class:`MutationPreview` for tools in :data:`MUTATING_FILE_TOOLS`
        (possibly diff-less with ``error`` set), or ``None`` for any other
        tool.  Never raises.
    """
    target = mutation_target_path(tool_name, arguments, definition=definition)
    if target is None:
        return None

    try:
        return _preview_for(tool_name, Path(target), arguments)
    except Exception as e:  # never let a preview failure block dispatch
        logger.debug("Mutation preview failed for %s(%s): %s", tool_name, target, e)
        return MutationPreview(path=target, error=f"preview unavailable: {e}")


def bind_mutation_revision(arguments: dict[str, Any], preview: MutationPreview) -> dict[str, Any]:
    """Use the reviewed canonical path and pre-image at the write boundary."""
    if preview.revision is None:
        raise ValueError("The file preview has no revision")
    requested = arguments.get("expected_revision")
    if requested and (not isinstance(requested, str) or canonical_file_revision(requested) != preview.revision):
        raise StaleProposalRevision(
            "Stale file revision: re-read the file before editing",
            arguments.get("path") if preview.revision != "absent" else None,
        )
    return {**arguments, "path": preview.path, "expected_revision": preview.revision}


def mutation_preview_is_current(tool_name: str, arguments: dict, definition: Any, preview: MutationPreview) -> bool:
    """Verify the reviewed target and its bounded pre-image before dispatch."""
    if mutation_target_path(tool_name, arguments, definition=definition) != preview.path:
        return False
    try:
        with open_canonical_file(Path(preview.path)) as source:
            metadata = os.fstat(source.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > _MAX_PREVIEW_BYTES:
                return False
            data = source.read(_MAX_PREVIEW_BYTES + 1)
            return len(data) <= _MAX_PREVIEW_BYTES and byte_revision(data) == preview.revision
    except FileNotFoundError:
        return preview.revision == "absent"
    except OSError:
        return False


def matches_mutation_revision(path: Path, expected: str, *, size: int | None = None) -> bool:
    """Check a stable regular file through its canonical, non-symlink path."""
    try:
        target = path.lstat()
        if not stat.S_ISREG(target.st_mode):
            return False
        with open_canonical_file(path) as source:
            before = os.fstat(source.fileno())
            if not os.path.samestat(target, before) or not stat.S_ISREG(before.st_mode):
                return False
            if size is not None and before.st_size != size:
                return False
            digest = hashlib.sha256()
            remaining = before.st_size
            while remaining:
                chunk = source.read(min(remaining, 1024 * 1024))
                if not chunk:
                    return False
                digest.update(chunk)
                remaining -= len(chunk)
            if source.read(1):
                return False
            revision = "sha256:" + digest.hexdigest()
            after = os.fstat(source.fileno())
        with open_canonical_file(path) as current:
            observed = os.fstat(current.fileno())
        stamps = {(info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                  for info in (before, after, observed)}
        return revision == expected and len(stamps) == 1
    except OSError:
        return False


def _preview_for(tool_name: str, target: Path, arguments: dict[str, Any]) -> MutationPreview:
    """Build the preview for one tool call (may raise; caller wraps)."""
    exists = False
    current: Optional[str] = None
    data = b""
    revision = "absent"
    try:
        with open_canonical_file(target) as source:
            metadata = os.fstat(source.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                return MutationPreview(path=str(target), error="target exists and is not a regular file")
            if metadata.st_size > _MAX_PREVIEW_BYTES:
                return MutationPreview(path=str(target), error="preview skipped: file larger than 2 MB")
            data = source.read(_MAX_PREVIEW_BYTES + 1)
    except FileNotFoundError:
        pass
    except OSError as e:
        return MutationPreview(path=str(target), error=f"could not read file: {e}")
    else:
        if len(data) > _MAX_PREVIEW_BYTES:
            return MutationPreview(path=str(target), error="preview skipped: file larger than 2 MB")
        exists = True
        revision = byte_revision(data)
        try:
            current = decode_editable(data)
        except ValueError as e:
            return MutationPreview(path=str(target), error=f"could not read file: {e}")

    failed_edits = None
    anchor_rejected = False
    if tool_name == "edit_file":
        edits = arguments.get("edits")
        if not isinstance(edits, list) or not edits or current is None:
            return MutationPreview(
                path=str(target),
                is_creation=not exists,
                revision=revision,
                error="edits require an existing file and a non-empty list",
            )
        rejected_anchors = [] if arguments.get("atomic") is True else None
        proposed, applied, errors = apply_text_edits(current, edits, rejected_anchors=rejected_anchors)
        failed_edits = len(errors)
        if errors and rejected_anchors is not None:
            return MutationPreview(
                path=str(target), revision=revision,
                error=rejected_edit_batch(errors, anchor_mismatch=bool(rejected_anchors)),
                failed_edits=failed_edits, rejected_batch=True,
                edit_locations=rejected_edit_locations(current, rejected_anchors),
                rejected_anchor=bool(rejected_anchors),
            )
        error = None if applied else "no edit applies cleanly (tool will fail)"
    else:
        proposed, error, anchor_rejected = _propose_content(tool_name, arguments, current)
    if error is not None:
        return MutationPreview(
            path=str(target), is_creation=not exists, error=error, revision=revision,
            rejected_anchor=anchor_rejected,
            edit_locations=rejected_edit_locations(current, [(0, arguments["old_string"])]) if anchor_rejected else (),
        )

    proposed_bytes = proposed.encode("utf-8")
    return MutationPreview(
        path=str(target),
        is_creation=not exists,
        diff=unified_diff_text(current, proposed, str(target)),
        revision=revision,
        proposed_revision=byte_revision(proposed_bytes),
        failed_edits=failed_edits,
        proposed_text=proposed,
        image_bytes=len(data) + len(proposed_bytes),
    )


def _propose_content(
    tool_name: str,
    arguments: dict[str, Any],
    current: Optional[str],
) -> tuple[str, Optional[str], bool]:
    """Compute the content the tool would write.

    Mirrors the tools' handlers (``FilesPlugin.patch_file`` /
    ``FilesPlugin.edit_file`` / ``ShellPlugin.write_file``) without writing.

    Returns:
        Proposed content, any refusal reason, and whether a literal anchor was rejected.
    """
    if tool_name == "write_file":
        content = arguments.get("content")
        if not isinstance(content, str):
            return "", "content argument missing or not a string", False
        return content, None, False

    if tool_name == "patch_file":
        old = arguments.get("old_string")
        new = arguments.get("new_string")
        if not isinstance(new, str):
            return "", "new_string argument missing or not a string", False
        if not old:  # empty/absent old_string → create/overwrite with new_string
            return new, None, False
        if not isinstance(old, str):
            return "", "old_string argument is not a string", False
        if current is None:
            return "", "file does not exist (tool will fail)", False
        proposed, occurrences = replace_unique_text(current, old, new)
        if occurrences == 0:
            return "", "old_string not found in file (tool will fail)", True
        if occurrences > 1:
            return "", f"old_string appears {occurrences} times (tool will fail)", True
        return proposed, None, False

    return "", f"no preview support for tool {tool_name!r}", False


def unified_diff_text(current: str | None, proposed: str | None, path: str, *, destination: str | None = None) -> str:
    """Unified diff between ``current`` and ``proposed`` file content.

    Args:
        current: Existing content, or ``None`` for a new file.
        proposed: Content after the mutation, or ``None`` for a deletion.
        path: File path used in the diff headers.
        destination: New file path when the patch moves it.

    Returns:
        Unified diff text (``"new file"`` header form for creations);
        ``""`` when nothing changes.
    """
    from_label = "/dev/null" if current is None else _diff_label("a", path)
    to_label = "/dev/null" if proposed is None else _diff_label("b", destination if destination is not None else path)
    old_lines = [] if current is None else current.splitlines(keepends=True)
    new_lines = [] if proposed is None else proposed.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=from_label,
            tofile=to_label,
        )
    )
    if not diff_lines:
        return ""
    header = ["new file\n"] if current is None else []
    return "".join(header + [_ensure_newline(line) for line in diff_lines])


def workspace_patch_diff(plan: tuple[PreparedFile, ...], workspace: Path) -> str:
    """Render the operation and exact changed lines for approval or undo."""
    def label(path: Path) -> str:
        name = str(path.relative_to(workspace)) if path.is_relative_to(workspace) else str(path)
        return name if name.isprintable() else json.dumps(name, ensure_ascii=True)

    def text(data: bytes | None) -> str | None:
        return data.decode("utf-8") if data is not None else None

    move_sources = {edit.move_to: edit for edit in plan if edit.move_to is not None}
    diffs = []
    for edit in plan:
        path = label(edit.path)
        if source := move_sources.get(edit.path):
            origin = label(source.path)
            changes = ""
            if source.before != edit.after:
                changes = unified_diff_text(text(source.before), text(edit.after), origin, destination=path)
            diffs.append(f"Move {origin} to {path}\n" + changes)
        elif edit.move_to is None:
            diff = unified_diff_text(text(edit.before), text(edit.after), path)
            action = "Remove" if edit.after is None else "Create"
            diffs.append(diff or f"{action} empty file {path}\n")
    return "\n".join(diffs)


def _diff_label(prefix: str, path: str) -> str:
    """Git-style ``a/…``/``b/…`` label without doubled slashes."""
    return f"{prefix}/{path.lstrip('/')}"


def _ensure_newline(line: str) -> str:
    """difflib omits the trailing newline on final lines without one."""
    return line if line.endswith("\n") else line + "\n"


__all__ = [
    "MUTATING_FILE_TOOLS",
    "MutationPreview",
    "bind_mutation_revision",
    "compute_mutation_preview",
    "mutation_target_path",
    "unified_diff_text",
]
