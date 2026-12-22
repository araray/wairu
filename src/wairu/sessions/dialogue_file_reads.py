"""Reopen verified numbered pages from settled turns in an admitted conversation."""

from collections import deque
from pathlib import Path
from uuid import UUID

from wairu.plugins.line_reader import numbered_page_handoff
from wairu.sessions.darwin_dialogue import _read_dialogue_in
from wairu.sessions.journal import contract_bytes
from wairu.sessions.saved_commands import approval_evidence_allowed
from wairu.sessions.saved_text_reads import valid_saved_text_source
from wairu.sessions.tool_inventory_receipts import _event_body


def _selected_reads(db, journal, workspace, parent, turn_id, engine, closing, selector, candidates):
    receipt, before = selector.get("receipt"), min(selector.get("before", closing), closing)
    selected = deque(maxlen=candidates + 1)

    def collect(sequence, tool, pages):
        if sequence < before and (receipt is None or sequence == receipt):
            selected.append((sequence, tool, pages))

    if engine == "darwin":
        from wairu.sessions.darwin_tool_receipts import (
            DarwinToolHistory,
            darwin_tool_calls_in,
            verify_darwin_read_checkpoint,
        )

        def observation(sequence, tool, payload):
            pages = enumerate(payload["results"], 1) if tool == "read_file_ranges" else [(None, payload)]
            collect(sequence, tool, tuple(pages))

        history = DarwinToolHistory(on_numbered_read=observation)
        darwin_tool_calls_in(db, journal, workspace, turn_id, parent=parent, closed=True, history=history)
        for sequence, tool, pages in reversed(selected):
            verify_darwin_read_checkpoint(db, turn_id, sequence)
            yield sequence, tool, pages
        return

    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.tool_inventory_receipts import _verified_projected_result
    from wairu.sessions.worktree_read_context import native_numbered_pages

    turn = CodingReceipts(journal, workspace, turn_id, parent=parent)
    turn.load_in(db)
    reads = []
    for step, proposal in turn.steps.items():
        for call in proposal["calls"]:
            key = turn.call_key(step, call["id"])
            saved = turn.results.get(key)
            if (saved and turn.effects.get(key, {}).get("proof") == {"local_read": True}
                    and (pages := native_numbered_pages(saved))):
                reads.append((turn.result_sequences[key], call["name"], (step, call, pages)))
    for sequence, tool, read in sorted(reads):
        collect(sequence, tool, read)
    for sequence, tool, (step, call, pages) in reversed(selected):
        event = db.execute("SELECT kind, body, digest FROM events WHERE stream=? AND seq=? AND kind='tool.result'",
                           (turn_id, sequence)).fetchone()
        if event is None:
            raise ValueError("The recorded file result is unavailable.")
        _event_body(event, label="tool result")
        _verified_projected_result(db, turn, step, call, sequence)
        yield sequence, tool, pages


def _visible_range(page, workspace, tool, index, client, allowed):
    if numbered_page_handoff(page) is None:
        return None
    path = Path(page["path"])
    if path == workspace or not path.is_relative_to(workspace):
        return None
    source = path.relative_to(workspace).as_posix()
    if (not valid_saved_text_source(source) or page["path"] != str(workspace / source)
            or not allowed(tool, source) or not approval_evidence_allowed(client, page["path"], page["revision"], page["lines"])):
        return None
    return {"path": source, "revision": page["revision"], "batch_index": index,
            "saved_first_line": page["offset"], "saved_last_line": page["offset"] + len(page["lines"]) - 1}


def _line_page(identity, source, selection, line, budget):
    first, last = identity["saved_first_line"], identity["saved_last_line"]
    line = first if line is None else line
    if not first <= line <= last:
        raise ValueError("Choose a line inside the saved file range.")
    start = line - first
    result = {**identity, **source, "first_line": line, "last_line": last, "next_line": last,
              "column_offset": selection.get("column_offset", 0) if not start else 0,
              "source_page_truncated": selection["truncated"], "lines": []}
    remaining = budget - len(contract_bytes(result))
    for row in selection["lines"][start:]:
        cost = len(contract_bytes(row)) + bool(result["lines"])
        if cost > remaining:
            break
        result["lines"].append(row)
        remaining -= cost
    if not result["lines"]:
        return {**source, "status": "line_too_large", "line": line, "byte_limit": budget}
    through = line + len(result["lines"]) - 1
    return {**result, "last_line": through, "next_line": through + 1 if through < last else None}


def lookup_file_reads(journal, workspace, parent, turn_id, selector, *, before_turn, lite_session, client, policy, allowed):
    if (not isinstance(selector, dict) or selector.keys() - {"receipt", "before", "batch_index", "line"}
            or any(type(value) is not int or not 1 <= value < 2**63 for value in selector.values())
            or ("receipt" not in selector and selector.keys() - {"before"})
            or ("receipt" in selector and "before" in selector)):
        raise ValueError("List file reads with file_reads={} or before. Open a receipt with optional batch_index and line.")
    try:
        turn_id = UUID(turn_id).hex
    except (TypeError, ValueError, AttributeError):
        raise ValueError("Use the full turn ID for saved file reads.") from None
    if before_turn is None or allowed is None:
        raise ValueError("Saved file reads require an admitted conversation and current file-read permission.")

    with journal.transaction() as db:
        db.execute("BEGIN")
        exchange = _read_dialogue_in(db, workspace, parent, limit=1, only_turn=turn_id,
                                     before_turn=before_turn, lite_session=lite_session)
        if not exchange:
            raise ValueError("Select a settled exchange from this conversation and workspace.")
        engine, closing = exchange[0]["engine"], exchange[0]["sequence"]
        for event in db.execute("SELECT kind, body, digest FROM events WHERE stream=? AND seq IN (1,?)",
                                (turn_id, closing)):
            _event_body(event, label="dialogue boundary")
        source = {"turn_id": turn_id, "engine": engine, "historical": True, "closing_sequence": closing}
        report = {**source, "reads": [], "next_before": closing}
        remaining = policy.bytes - len(contract_bytes(report))
        for count, (receipt, tool, pages) in enumerate(
            _selected_reads(db, journal, workspace, parent, turn_id, engine, closing, selector, policy.candidates)
        ):
            if count >= policy.candidates or len(report["reads"]) >= policy.limit:
                return report
            exact = "receipt" in selector
            ranges = []
            for index, page in pages:
                if exact and index != selector.get("batch_index"):
                    continue
                info = _visible_range(page, Path(workspace), tool, index, client, allowed)
                if info is None:
                    continue
                if exact:
                    return _line_page(info, {**source, "receipt": receipt, "tool": tool}, page,
                                      selector.get("line"), policy.bytes)
                ranges.append(info)
            if ranges:
                item = {"receipt": receipt, "tool": tool, "ranges": ranges}
                size = len(contract_bytes(item)) + bool(report["reads"])
                if size <= remaining:
                    report["reads"].append(item)
                    remaining -= size
                elif report["reads"]:
                    return report
            report["next_before"] = receipt
        if "receipt" in selector:
            raise ValueError("No accessible numbered file range at that receipt. List reads to find its original batch index.")
        return {**report, "next_before": None}
