"""Project recorded edit and read-back receipts into a bounded model briefing."""

from __future__ import annotations

import json
from pathlib import Path

from wairu.plugins.patch_files import PATCH_FILES
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_worktrees import WORKTREE_EDITS

EDIT_EVIDENCE_PHASES = frozenset({"cognitive.think", "cognitive.finalize"})


def render_edit_evidence(guidance, files):
    return guidance + "\n" + json.dumps(files, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def _affected_images(tool, proof, payload):
    if tool == PATCH_FILES:
        observed = {row["path"]: row for row in payload.get("files", ())}
        for image in proof.get("patch_files", {}).get("files", ()):
            row = observed.get(image["path"], {})
            yield image, row == {**image, "state": "after"}
    elif "path" in proof:
        yield proof, (
            payload.get("path") == proof["path"] and payload.get("revision") == proof["after"]
            and not proof.get("failed_edits")
        )


def _observe_read(edits, checkout, page, phase, sequence):
    if page.get("error") or "revision" not in page:
        return
    target = Path(page["path"])
    if not target.is_relative_to(checkout.root):
        return
    path = str(target.relative_to(checkout.root))
    if path not in edits:
        return
    change = edits[path]
    if page["revision"] != change["revision"]:
        del edits[path]
        return
    first, count = page["offset"], len(page["lines"])
    complete = first == 1 and count == page["total_lines"] and not (
        page.get("column_offset") or page.get("truncated")
    )
    prior = change.get("read")
    if complete or not (prior and prior["whole_file"]):
        change["read"] = {
            "phase": phase, "result_sequence": sequence, "first_line": first,
            "returned_rows": count, "column_offset": page.get("column_offset", 0),
            "truncated": page["truncated"], "whole_file": complete,
        }


def post_edit_evidence(receipts, step, operation, policy):
    """Use only the settled prefix. Replaying a request never rereads the disk."""
    if not policy or operation not in EDIT_EVIDENCE_PHASES:
        return None
    from wairu.plugins.builtin.files import READ_FILE_RANGES

    checkout = receipts.worker.checkout
    edits = {}
    for ordinal, model in receipts.steps.items():
        if ordinal >= step:
            break
        for call in model["calls"]:
            key = receipts.call_key(ordinal, call["id"])
            result = receipts.results.get(key, {}).get("result", {})
            payload = result.get("result")
            success = (
                result.get("success") is True and isinstance(payload, dict) and not payload.get("error")
            )
            tool = call["name"]
            if tool in WORKTREE_EDITS or tool == PATCH_FILES:
                proof = receipts.effects.get(key, {}).get("proof") or {}
                for image, observed in _affected_images(tool, proof, payload if success else {}):
                    target = checkout.root / image["path"]
                    if not checkout.owns(target):
                        continue
                    path = str(target.relative_to(checkout.root))
                    edits.pop(path, None)
                    if observed and image["before"] != image["after"]:
                        edits[path] = {
                            "path": path, "tool": tool, "previous_revision": image["before"],
                            "revision": image["after"], "write_phase": ordinal + 1,
                            "write_result_sequence": receipts.result_sequences[key],
                        }
            elif success and tool in {"read_file_lines", READ_FILE_RANGES}:
                pages = payload["results"] if tool == READ_FILE_RANGES else (payload,)
                for page in pages:
                    _observe_read(edits, checkout, page, ordinal + 1, receipts.result_sequences[key])

    if edits:
        files = list(edits.values())[-policy["max_paths"]:]
        text = render_edit_evidence(policy["guidance"]["text"], files)
        return {"files": files, "content_sha256": contract_digest(text)}
    return None
