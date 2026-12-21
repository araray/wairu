"""Carry authorized, unchanged native file reads into a verifier repair."""

import json
import re
from pathlib import Path
from uuid import UUID

from wairu.plugins.lexical_search import SearchBudget, SearchPageError, SearchSkip
from wairu.plugins.line_reader import complete_numbered_rows
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.repair_callers import effective_caller_files, read_repair_source, repair_reads_admitted
from wairu.sessions.required_edits import valid_edit_paths
from wairu.sessions.worktree_read_context import native_numbered_pages

READ_PLUGINS = {"read_file": "shell", "read_file_lines": "files", "read_file_ranges": "files"}
_MAX_PINS = 6
_MAX_BYTES = 16_384
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")


def saved_repair_read_settings(protocol, *, byte_override=None):
    limit = protocol.get("repair_saved_read_bytes", 6144) if byte_override is None else byte_override
    turns = protocol.get("repair_saved_read_turns", 3)
    if type(limit) is not int or not 0 <= limit <= _MAX_BYTES:
        raise ValueError(f"[wairu.protocol].repair_saved_read_bytes must be an integer from 0 to {_MAX_BYTES}.")
    if type(turns) is not int or not 1 <= turns <= 8:
        raise ValueError("[wairu.protocol].repair_saved_read_turns must be an integer from 1 to 8.")
    return limit, turns


def repair_reader_policies(plugins, persona_allow, hooks):
    return {tool: effective_caller_files((plugins or {}).get(plugin), persona_allow, hooks, {tool})
            for tool, plugin in READ_PLUGINS.items()}


def repair_read_scope(scope, focus):
    from wairu.sessions.repair_focus import focus_tools

    return set(scope) & focus_tools(focus) if focus else scope


def _read_allowed(row, scope, opening, policies):
    tool = row["tool"]
    if tool not in policies:
        return False
    config = policies[tool]
    return ((tool != "read_file_ranges" or config.get("batch_reads") is True)
            and row["characters"] <= int(config.get("max_read_size", _MAX_BYTES))
            and repair_reads_admitted(scope, opening, config, {tool}))


def valid_repair_read_pins(pins):
    if not isinstance(pins, list) or not 1 <= len(pins) <= _MAX_PINS:
        return False
    for row in pins:
        if (not isinstance(row, dict) or row.keys() != {"path", "revision", "tool", "turn_id", "result_at", "characters"}
                or not isinstance(row["tool"], str) or row["tool"] not in READ_PLUGINS
                or not isinstance(row["revision"], str) or not _REVISION.fullmatch(row["revision"])
                or type(row["characters"]) is not int or not 1 <= row["characters"] <= _MAX_BYTES
                or type(row["result_at"]) is not int or not 1 < row["result_at"] < 2**63
                or not isinstance(row["turn_id"], str) or len(row["turn_id"]) != 32):
            return False
        try:
            if UUID(row["turn_id"]).hex != row["turn_id"]:
                return False
        except ValueError:
            return False
    return valid_edit_paths([row["path"] for row in pins])


def _native_read_rows(turn, key):
    saved = turn.results[key]
    execution = saved["result"]
    tool = execution.get("tool_name")
    if (tool not in READ_PLUGINS or saved.get("executed") is not True or execution.get("success") is not True
            or saved.get("pending") is not None or "recovery" in execution):
        return
    proof = turn.effects.get(key, {}).get("proof") or {}
    payload = execution.get("result")
    if not isinstance(payload, dict):
        return
    coords = {"turn_id": turn.id, "result_at": turn.result_sequences[key], "tool": tool}
    if tool == "read_file":
        source = execution.get("local_text_observation") or {}
        if (set(proof) == {"local_whole_file_read"} and execution.get("local_text_read") is True
                and isinstance(content := payload.get("content"), str) and 0 < len(content) <= _MAX_BYTES):
            # Plain feedback may have normalized or clipped text. Reuse only an exact image.
            try:
                data = content.encode("utf-8")
            except UnicodeError:
                return
            if len(data) == payload.get("size") and byte_revision(data) == source.get("revision"):
                yield {**coords, **source, "characters": len(content)}, {"content": content}
        return
    if proof != {"local_read": True}:
        return
    root = Path(turn.workspace)
    for _, page in native_numbered_pages(saved):
        if not isinstance(page, dict) or (complete := complete_numbered_rows(page)) is None:
            continue
        first, lines = complete
        path = Path(page["path"])
        if path.is_relative_to(root):
            yield {**coords, "path": path.relative_to(root).as_posix(), "revision": page["revision"],
                   "characters": sum(map(len, lines))}, {"first_line": first, "lines": lines}


def previous_repair_reads(db, previous, ancestry, scope, policies):
    """Enumerate matching read receipts from the most recent settled sources first."""
    from wairu.sessions.coding_receipts import CodingReceipts

    if not any(_read_allowed({"tool": tool, "characters": 1}, scope, previous.opened, policies) for tool in READ_PLUGINS):
        return
    for source in ancestry:
        turn = previous
        if source["turn_id"] != previous.id:
            turn = CodingReceipts(previous.journal, previous.workspace, source["turn_id"])
            turn.load_in(db)
        if not turn.closed or turn.archived:
            continue
        for key in sorted(turn.results, key=turn.result_sequences.__getitem__, reverse=True):
            if turn.result_sequences[key] >= source["closed_at"]:
                continue
            for row, text in _native_read_rows(turn, key):
                if valid_repair_read_pins([row]) and _read_allowed(row, scope, turn.opened, policies):
                    yield row, text


def _read_current(workspace, row, policies, budget):
    try:
        data = read_repair_source(Path(workspace), row["path"], policies[row["tool"]].get("allowed_dirs", ()), budget)
        return byte_revision(data) == row["revision"]
    except (OSError, RuntimeError, SearchPageError, SearchSkip):
        return False


def saved_repair_reads_current(workspace, pins, scope, opening, policies):
    budget = SearchBudget(1.5)
    return all(_read_allowed(row, scope, opening, policies) and _read_current(workspace, row, policies, budget)
               for row in pins)


def prepare_saved_repair_reads(workspace, candidates, limit, policies, *, skip_paths, clean):
    budget = SearchBudget(1.5)
    rows, pins, checked = [], [], {}
    for pin, text in candidates:
        path = pin["path"]
        if path in skip_paths or clean(path) != path:
            continue
        content = text.get("content") if "content" in text else "\n".join(text["lines"])
        if clean(content) != content:
            continue
        row = {**pin, **text}
        if len(json.dumps([*rows, row], ensure_ascii=False).encode()) > limit:
            continue
        key = path, pin["revision"], pin["tool"]
        if key not in checked:
            checked[key] = _read_current(workspace, pin, policies, budget)
        if checked[key]:
            rows.append(row)
            pins.append(pin)
            skip_paths.add(path)
        if len(pins) == _MAX_PINS:
            break
    return rows, pins
