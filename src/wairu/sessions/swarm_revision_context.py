"""Retain worktree revision evidence beyond Darwin's rolling text history."""

from __future__ import annotations

import json
import re

from wairu.plugins.patch_files import PATCH_FILES
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_edit_evidence import EDIT_EVIDENCE_PHASES, _affected_images
from wairu.sessions.swarm_worktrees import WORKTREE_EDITS
from wairu.sessions.tool_outcomes import tool_error_summary

_REVISION = re.compile(r"sha256:[a-f0-9]{64}")
_CHANGED_READ = "File revision changed. Start a new read to inspect the current file."
_GUIDANCE = (
    "Recorded worktree observations. Reuse the exact revision as expected_revision for an owned edit. "
    "Use read_file_lines with the listed path, revision and line range if the exact excerpt is needed. "
    "Reuse already inspected evidence while it answers the task. A stale revision requires a fresh read. "
    "Only paths marked editable are candidates for writes. A failed draft check requires further repair."
)


def render_revision_context(sources, policy=None):
    guidance = (policy or {}).get("guidance", {}).get("text", _GUIDANCE)
    return guidance + "\n" + json.dumps(sources, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _relative_path(checkout, value):
    if not isinstance(value, str) or not value or "\x00" in value:
        return None
    absolute = checkout.root / value
    if not absolute.is_relative_to(checkout.root):
        return None
    path = absolute.relative_to(checkout.root)
    if not path.parts or any(part.lower() in {"..", ".git"} for part in path.parts):
        return None
    return path.as_posix()


def _read_pages(tool, result, payload):
    if tool == "read_file_lines" and result.get("file_page") is True:
        return (payload,)
    if tool == "read_file_ranges" and result.get("classify_source_ranges") is True:
        return payload["results"]
    return ()


def _observe_page(files, checkout, page, sequence, max_ranges):
    path = _relative_path(checkout, page.get("path"))
    revision = page.get("revision")
    if page.get("error") or not path or not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        return False
    previous = files.get(path)
    changed = previous is not None and previous["revision"] != revision
    current = (
        previous if previous and not changed else
        {"path": path, "editable": checkout.owns(checkout.root / path), "revision": revision, "reads": []}
    )
    lines = page["lines"]
    evidence = {
        "first_line": page["offset"], "rows": len(lines), "column_offset": page.get("column_offset", 0),
        "truncated": page["truncated"], "excerpt_sha256": contract_digest({"lines": lines}),
    }
    reads = [row for row in current["reads"] if any(row[key] != value for key, value in evidence.items())]
    current["reads"] = [*reads, {**evidence, "receipt": sequence}][-max_ranges:]
    files.pop(path, None)
    files[path] = current
    return changed


def _discard_stale(files, checkout, call, payload, *, range_index=None):
    if call["name"] == PATCH_FILES:
        paths = (file.get("path") for file in call["arguments"].get("files", ()) if isinstance(file, dict))
    elif call["name"] == "read_file_ranges":
        ranges = call["arguments"].get("ranges", ())
        selected = ranges if range_index is None else ranges[range_index:range_index + 1]
        paths = (file.get("path") for file in selected if isinstance(file, dict))
    else:
        paths = (payload.get("path") or call["arguments"].get("path"),)
    for value in paths:
        if path := _relative_path(checkout, value):
            files.pop(path, None)


def revision_context(receipts, step, operation, policy):
    """Build the briefing using only native observations settled before this request."""
    if not policy or operation not in EDIT_EVIDENCE_PHASES:
        return None
    from wairu.sessions.swarm_draft_checks import draft_check_at

    checkout = receipts.worker.checkout
    files = {}
    last_edit = None
    for ordinal, model in receipts.steps.items():
        if ordinal >= step:
            break
        for call in model["calls"]:
            key = receipts.call_key(ordinal, call["id"])
            settled = receipts.results.get(key, {})
            result = settled.get("result", {})
            payload = result.get("result")
            payload = payload if isinstance(payload, dict) else {}
            tool = call["name"]
            if tool_error_summary(result).get("error_code") == "stale_target" or (
                tool == "read_file_lines" and payload.get("error") == _CHANGED_READ
            ):
                _discard_stale(files, checkout, call, payload)
                last_edit = None
            if tool in WORKTREE_EDITS or tool == PATCH_FILES:
                proof = receipts.effects.get(key, {}).get("proof") or {}
                for image, observed in _affected_images(tool, proof, payload if result.get("success") else {}):
                    path = _relative_path(checkout, image["path"])
                    if not path or not checkout.owns(checkout.root / path):
                        continue
                    if observed and image["before"] == image["after"]:
                        continue
                    last_edit = None
                    files.pop(path, None)
                    if observed and isinstance(image["after"], str) and _REVISION.fullmatch(image["after"]):
                        files[path] = {
                            "path": path, "editable": True, "revision": image["after"], "reads": [],
                            "edit_receipt": receipts.result_sequences[key],
                        }
                        last_edit = ordinal, call["id"]
            elif settled.get("executed") is True and result.get("success") is True:
                for index, page in enumerate(_read_pages(tool, result, payload)):
                    if page.get("error") == _CHANGED_READ:
                        _discard_stale(files, checkout, call, page, range_index=index)
                        last_edit = None
                    if _observe_page(files, checkout, page, receipts.result_sequences[key], policy["max_ranges"]):
                        last_edit = None

    ordered = sorted(files.values(), key=lambda entry: entry["editable"])
    sources = {"files": ordered[-policy["max_paths"]:]}
    if last_edit is not None and (pin := receipts.worker.draft_check):
        ordinal, call_id = last_edit
        with receipts.journal.transaction() as db:
            check = draft_check_at(db, receipts.workspace, receipts.id, ordinal, call_id, pin)
        if check:
            sources["draft_check"] = check
    if sources["files"]:
        return {**sources, "content_sha256": contract_digest(render_revision_context(sources, policy))}
    return None
