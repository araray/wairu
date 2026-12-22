"""Read verified numbered pages from settled turns in a recorded conversation."""

import re
from collections import deque
from pathlib import Path
from uuid import UUID

from wairu.plugins.line_reader import complete_numbered_rows, numbered_page_handoff
from wairu.sessions.darwin_dialogue import _read_dialogue_in
from wairu.sessions.journal import UninitializedJournal, contract_bytes
from wairu.sessions.saved_commands import approval_evidence_allowed
from wairu.sessions.saved_text_reads import valid_saved_text_source
from wairu.sessions.tool_inventory_receipts import _event_body

_FILE_SELECTOR = re.compile(
    r"([0-9a-fA-F-]{32,36})#([1-9][0-9]{0,17})(?:\.([1-9][0-9]{0,8}))?:([1-9][0-9]{0,8})-([1-9][0-9]{0,8})"
)


def _selected_reads(db, journal, workspace, parent, turn_id, engine, closing, selector, candidates, *, wanted=None):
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
            if matching := tuple((index, page) for index, page in pages if wanted is None or wanted(page)):
                collect(sequence, tool, matching)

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
            if not saved or turn.effects.get(key, {}).get("proof") != {"local_read": True}:
                continue
            pages = native_numbered_pages(saved)
            if matching := tuple((index, page) for index, page in pages if wanted is None or wanted(page)):
                reads.append((turn.result_sequences[key], call["name"], (step, call, matching)))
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


def _turn_id(value):
    try:
        return UUID(value).hex
    except (TypeError, ValueError, AttributeError):
        raise ValueError("Use the full turn ID for saved file reads.") from None


def parse_file_read_selector(value):
    match = _FILE_SELECTOR.fullmatch(value)
    if match is None:
        raise ValueError("Use TURN#RECEIPT[.BATCH]:FIRST-LAST for a saved file range.")
    turn, receipt, batch, first, last = match.groups()
    return _turn_id(turn), int(receipt), int(batch) if batch else None, int(first), int(last)


def _file_read_selector(turn, receipt, batch, first, last):
    address = f"{turn}#{receipt}"
    if batch is not None:
        address += f".{batch}"
    return f"{address}:{first}-{last}"


def _complete_file_range(page, first=None, last=None):
    if (complete := complete_numbered_rows(page)) is None:
        return None
    start, rows = complete
    end = start + len(rows) - 1
    first, last = start if first is None else first, end if last is None else last
    if not start <= first <= last <= end:
        return None
    text = "".join(row.partition("|")[2] + "\n" for row in rows[first - start:last - start + 1])
    if len(text.splitlines()) != last - first + 1 or not text.strip():
        return None
    return first, last, text


def _operator_can_read(_tool, _path):
    """The local operator can inspect the journal within the selected conversation."""
    return True


def _verified_source(db, exchange):
    turn_id, closing = exchange["turn_id"], exchange["sequence"]
    for event in db.execute("SELECT kind, body, digest FROM events WHERE stream=? AND seq IN (1,?)",
                            (turn_id, closing)):
        _event_body(event, label="dialogue boundary")
    return {"turn_id": turn_id, "engine": exchange["engine"], "historical": True, "closing_sequence": closing}


def read_conversation_file_range(journal, workspace, parent, turn_id, receipt, batch_index, first, last, *,
                                 client, allowed, max_bytes):
    """Read complete retained rows for an explicitly selected conversation receipt."""
    turn_id = _turn_id(turn_id)
    if allowed is None:
        raise ValueError("A saved file grant requires current native file-read permission.")
    if not 1 <= first <= last:
        raise ValueError("Select an ordered file line range.")
    with journal.transaction() as db:
        db.execute("BEGIN")
        rows = _read_dialogue_in(db, workspace, parent, limit=1, only_turn=turn_id,
                                 all_native_sessions=True, source_addresses_only=True)
        if not rows:
            raise ValueError("Select a settled file read from this conversation and workspace.")
        source = _verified_source(db, rows[0])
        for sequence, tool, pages in _selected_reads(db, journal, workspace, parent, turn_id, source["engine"],
                                                     source["closing_sequence"], {"receipt": receipt}, 1):
            for index, page in pages:
                if index != batch_index:
                    continue
                info = _visible_range(page, Path(workspace), tool, index, client, allowed)
                if info is None:
                    break
                if (complete := _complete_file_range(page, first, last)) is None:
                    raise ValueError("Select complete file lines with visible text from this saved range.")
                _, _, text = complete
                if len(text.encode("utf-8")) > max_bytes:
                    raise ValueError("The selected file lines exceed the configured source byte allowance.")
                return text, {**source, "receipt": sequence, "tool": tool, "batch_index": index,
                              "path": info["path"], "revision": info["revision"], "first_line": first, "last_line": last}
    raise ValueError("No accessible numbered file range at that receipt and batch index.")


def inspect_conversation_file_read(journal, workspace, parent, selector, *, max_bytes, client=None):
    coordinates = parse_file_read_selector(selector)
    text, proof = read_conversation_file_range(journal, workspace, parent, *coordinates, client=client,
                                               allowed=_operator_can_read, max_bytes=max_bytes)
    return {**proof, "council_source": _file_read_selector(*coordinates),
            "lines": [{"number": number, "text": row} for number, row in enumerate(text.splitlines(), proof["first_line"])]}


def lookup_file_reads(journal, workspace, parent, turn_id, selector, *, before_turn, lite_session, client, policy, allowed):
    if (not isinstance(selector, dict) or selector.keys() - {"receipt", "before", "batch_index", "line"}
            or any(type(value) is not int or not 1 <= value < 2**63 for value in selector.values())
            or ("receipt" not in selector and selector.keys() - {"before"})
            or ("receipt" in selector and "before" in selector)):
        raise ValueError("List file reads with file_reads={} or before. Open a receipt with optional batch_index and line.")
    turn_id = _turn_id(turn_id)
    if before_turn is None or allowed is None:
        raise ValueError("Saved file reads require an admitted conversation and current file-read permission.")

    with journal.transaction() as db:
        db.execute("BEGIN")
        exchange = _read_dialogue_in(db, workspace, parent, limit=1, only_turn=turn_id,
                                     before_turn=before_turn, lite_session=lite_session, source_addresses_only=True)
        if not exchange:
            raise ValueError("Select a settled exchange from this conversation and workspace.")
        source = _verified_source(db, exchange[0])
        engine, closing = source["engine"], source["closing_sequence"]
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


def _possibly_read_path(db, exchange, target):
    """Filter the bounded history cheaply before replaying a candidate's journal."""
    key = (exchange["turn_id"], exchange["sequence"])
    if exchange["engine"] == "lite":
        return db.execute("""
            SELECT 1 FROM events WHERE stream=? AND seq<? AND kind='tool.result'
              AND json_extract(body,'$.result.tool_name') IN ('read_file_lines','read_file_ranges')
              AND (json_extract(body,'$.result.result.path')=? OR EXISTS (
                  SELECT 1 FROM json_each(body,'$.result.result.results')
                  WHERE json_extract(CASE WHEN type='object' THEN value END,'$.path')=?
              )) LIMIT 1
        """, (*key, target, target)).fetchone() is not None

    from wairu.sessions.darwin_read_observation import MAX_READ_OBSERVATION_BYTES
    from wairu.sessions.darwin_source_history import decode_read_payload

    rows = db.execute("""
        SELECT json_extract(body,'$.pending_read_observation.result.content') AS content,
               json_extract(body,'$.pending_read_observation.act.action.name') AS name
        FROM events WHERE stream=? AND seq<? AND kind='darwin.checkpoint'
          AND name IN ('read_file_lines','read_file_ranges')
    """, key)
    for content, name in rows:
        payload = (decode_read_payload(content)
                   if isinstance(content, str) and 0 < len(content) <= MAX_READ_OBSERVATION_BYTES else None)
        if payload is None:
            continue
        pages = payload.get("results") if name == "read_file_ranges" else [payload]
        if isinstance(pages, list) and any(isinstance(page, dict) and page.get("path") == target for page in pages):
            return True
    return False


def _newest_source_of_path(db, journal, workspace, parent, exchange, wanted, client, allowed, policy, *,
                           operator_view=False, line=None):
    source = _verified_source(db, exchange)
    reads = _selected_reads(db, journal, workspace, parent, source["turn_id"], source["engine"],
                            source["closing_sequence"], {}, policy.candidates, wanted=wanted)
    for count, (receipt, tool, pages) in enumerate(reads):
        if count >= policy.candidates:
            break
        ranges = []
        for index, page in pages:
            if (info := _visible_range(page, Path(workspace), tool, index, client, allowed)) is None:
                continue
            if operator_view:
                first, last, _ = _complete_file_range(page, line, line)
                info.update(council_source=_file_read_selector(source["turn_id"], receipt, index, first, last),
                            first_line=first, last_line=last)
            ranges.append(info)
        if ranges:
            return {**source, "receipt": receipt, "tool": tool, "ranges": ranges}
    return None


def find_dialogue_file_reads(journal, workspace, parent, selector, *, before_turn, lite_session, client, policy, allowed):
    """Find the most recent accessible numbered read of a path in each earlier turn."""
    if not before_turn or allowed is None:
        raise ValueError("Saved file reads require an admitted conversation and current file-read permission.")
    scope = {"before_turn": before_turn, "lite_session": lite_session, "source_addresses_only": True}
    return _find_file_reads(journal, workspace, parent, selector, scope=scope, client=client, policy=policy, allowed=allowed)


def find_conversation_file_reads(journal, workspace, parent, path, *, policy, line=None, before=None, client=None):
    selector = {"path": path}
    if line is not None:
        selector["line"] = line
    if before is not None:
        selector["before_turn"] = before
    scope = {"all_native_sessions": True, "source_addresses_only": True}
    return _find_file_reads(journal, workspace, parent, selector, scope=scope, client=client, policy=policy,
                            allowed=_operator_can_read, operator_view=True)


def _find_file_reads(journal, workspace, parent, selector, *, scope, client, policy, allowed, operator_view=False):
    path, line = selector.get("path"), selector.get("line")
    if (selector.keys() - {"path", "line", "before_turn"} or not valid_saved_text_source(path)
            or not path.isprintable() or "\\" in path or ":" in path or len(path) > 4096
            or ("line" in selector and (type(line) is not int or not 1 <= line < 2**53))):
        raise ValueError("Search with one exact workspace-relative file path, optional line and optional before_turn.")
    cursor = _turn_id(selector["before_turn"]) if "before_turn" in selector else None
    report = {"historical": True, "next_before_turn": None, "scanned": 0, "unavailable_turns": 0, "matches": []}
    if not any(allowed(tool, path) for tool in ("read_file_lines", "read_file_ranges")):
        return report
    target = str(Path(workspace) / path)

    def matches_path(page):
        if not isinstance(page, dict) or page.get("path") != target:
            return False
        if operator_view:
            return _complete_file_range(page, line, line) is not None
        if line is None:
            return True
        start, rows = page.get("offset"), page.get("lines")
        return type(start) is int and isinstance(rows, list) and start <= line < start + len(rows)

    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if cursor and not _read_dialogue_in(db, workspace, parent, limit=1, only_turn=cursor, **scope):
                raise ValueError("Select an earlier cursor from this conversation and workspace.")
            rows = _read_dialogue_in(db, workspace, parent, limit=policy.candidates + 1, older_than=cursor, **scope)
            for exchange in rows:
                if report["scanned"] >= policy.candidates or len(report["matches"]) >= policy.limit:
                    return report
                try:
                    match = (_newest_source_of_path(db, journal, workspace, parent, exchange, matches_path,
                                                    client, allowed, policy, operator_view=operator_view, line=line)
                             if _possibly_read_path(db, exchange, target) else None)
                except (ValueError, OSError):
                    match = None
                    report["unavailable_turns"] += 1
                updated = {**report, "scanned": report["scanned"] + 1, "next_before_turn": exchange["turn_id"]}
                if match:
                    page = {**updated, "matches": [*report["matches"], match]}
                    if len(contract_bytes(page)) <= policy.bytes:
                        updated = page
                    elif report["matches"]:
                        return report
                report = updated
    except (FileNotFoundError, UninitializedJournal):
        if cursor is not None:
            raise ValueError("Select an earlier cursor from this conversation and workspace.") from None
    return {**report, "next_before_turn": None}
