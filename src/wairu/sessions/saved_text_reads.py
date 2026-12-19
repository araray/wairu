"""Reopen text already sent from a trusted reader in the current recorded turn."""

import asyncio
import json
import re
from base64 import b64encode
from hashlib import sha256
from pathlib import PurePath, PurePosixPath

from wairu.plugins.base import ToolDefinition
from wairu.plugins.line_reader import READ_FILE_RANGES_LIMIT, compact_line_feedback, numbered_page_handoff
from wairu.plugins.text_edits import REVISIONED_TEXT_FEEDBACK
from wairu.sessions.journal import contract_bytes, contract_digest
from wairu.sessions.tool_artifacts import MODEL_RANGE_LIMIT

SAVED_TEXT_READ_TOOL = "read_saved_text"
SAVED_TEXT_NOTICE = "Use read_saved_text with a saved_text selector to reopen historical feedback from this turn."
SAVED_TEXT_ORIGIN_LABELS = {
    "context_cut_sequence": "cut", "context_retry_sequence": "retry", "feedback_offload_sequence": "offload",
    "feedback_compacted_sequence": "feedback cut",
}
SAVED_TEXT_READ_POLICY = 3
SAVED_NUMBERED_READ_POLICY = 4
SAVED_BATCH_READ_POLICY = 5
RETAIN_SAVED_TEXT_PAGES_POLICY = 6
SAVED_BATCH_PAGE_POLICY = 7
PARTIAL_SAVED_BATCH_POLICY = 8
SAVED_BATCH_BYTE_POLICY = 9
SEARCHABLE_FILE_FEEDBACK_POLICY = 2
COMPACT_FILE_FEEDBACK_POLICY = 3
ANCHORED_FILE_FEEDBACK_POLICY = 4
FOCUSED_FILE_FEEDBACK_POLICY = 5
_REQUIRED_FILE_FEEDBACK_POLICIES = (ANCHORED_FILE_FEEDBACK_POLICY, FOCUSED_FILE_FEEDBACK_POLICY)
FILE_FEEDBACK_REPEAT_WINDOW = 8
MAX_SAVED_TEXT_READS = 32
MAX_SAVED_TEXT_MATCH_CHARS = 128
MAX_SAVED_TEXT_MATCH_BYTES = 4 * MAX_SAVED_TEXT_MATCH_CHARS
RETAINED_SAVED_PAGE_BYTES = 4096
RETAINED_SAVED_PAGES = 8
DEFAULT_SAVED_TEXT_GUIDANCE_BYTES = 1024
MAX_SAVED_TEXT_GUIDANCE_BYTES = 4096
FILE_FEEDBACK_MIN_BYTES = 4096
FILE_FEEDBACK_EXCERPT_CHARS = 300
MAX_SOURCE_FOCUS_LINES = 4
_DIGEST = re.compile(r"[a-f0-9]{64}")
_IDENTIFIER = re.compile(r"\b[A-Za-z_]\w{2,127}\b", re.ASCII)
_QUOTED_IDENTIFIER = re.compile(r"`([A-Za-z_]\w{2,127})`", re.ASCII)


class _SavedTextAddressError(ValueError):
    """A fixed correction for an authorized archive's addressing arguments."""


def searchable_file_feedback(policy):
    """Whether the policy admits read_saved_text match seeking."""
    return type(policy) is int and policy in (
        SEARCHABLE_FILE_FEEDBACK_POLICY, COMPACT_FILE_FEEDBACK_POLICY, *_REQUIRED_FILE_FEEDBACK_POLICIES,
    )


def offload_file_feedback_from_config(section, *, required_edits=False):
    if not isinstance(section, dict) or "offload_file_feedback" not in section:
        return FOCUSED_FILE_FEEDBACK_POLICY if required_edits else False
    enabled = section["offload_file_feedback"]
    if type(enabled) is not bool:
        raise ValueError("wairu.protocol.offload_file_feedback must be a boolean")
    return COMPACT_FILE_FEEDBACK_POLICY if enabled else False


def saved_text_requires_selector_from_config(section):
    enabled = section.get("saved_text_requires_selector", True) if isinstance(section, dict) else True
    if type(enabled) is not bool:
        raise ValueError("wairu.protocol.saved_text_requires_selector must be a boolean")
    return enabled


def file_feedback_policy(opened):
    """Read the file feedback policy admitted by a recorded turn."""
    policy = opened.get("offload_file_feedback")
    if policy in _REQUIRED_FILE_FEEDBACK_POLICIES and not opened.get("required_edit_paths"):
        return None
    if policy is True or searchable_file_feedback(policy):
        return policy
    return None


def retains_whole_file_source(turn):
    return file_feedback_policy(turn.opened) is not None or saved_text_reads_enabled(turn.coding_rolling_policy)


def saved_grep_reads_enabled(turn):
    return (turn.coding_rolling_policy or {}).get("reopen_grep") is True


def saved_text_matches_enabled(turn):
    return (worker_saved_text_enabled(turn) or saved_grep_reads_enabled(turn)
            or searchable_file_feedback(file_feedback_policy(turn.opened)))


def worker_saved_text_enabled(turn):
    opened = getattr(turn, "opened", {})
    return "worker" in opened and (opened.get("compaction") or {}).get("rolling_reopen_text_reads") is True


def _coalesces_saved_text_pages(turn):
    if worker_saved_text_enabled(turn):
        return turn.opened["compaction"].get("rolling_coalesce_saved_text_pages") is True
    return (turn.coding_rolling_policy or {}).get("coalesce_saved_text_pages") is True


def _saved_text_address_hints(turn):
    if worker_saved_text_enabled(turn):
        return turn.opened["compaction"].get("rolling_saved_text_address_hints") is True
    return (turn.coding_rolling_policy or {}).get("saved_text_address_hints") is True


def _reopens_saved_numbered_lines(turn):
    return (turn.coding_rolling_policy or {}).get("reopen_numbered_lines") is True


def _numbered_address(read_again):
    first = read_again["offset"]
    return {"lines": [first, first + read_again["limit"] - 1]}


def _numbered_address_error(line, match, *, batch=False):
    if line is not None and match is not None:
        return _SavedTextAddressError("Choose one of line and match. Omit offset for numbered rows.")
    locator = "match" if match is not None else "line" if line is not None else None
    if locator is None:
        return _SavedTextAddressError("Use line or match with batch_index. Omit offset for numbered rows.")
    keep = f"ref, batch_index and {locator}" if batch else f"ref and {locator}"
    return _SavedTextAddressError(f"Retry with the same {keep}. Omit offset for numbered rows.")


def serving_file_feedback_enabled(turn):
    if worker_saved_text_enabled(turn):
        return turn.opened["compaction"].get("rolling_tokenizer_offload_feedback") is True
    return (turn.coding_rolling_policy or {}).get("tokenizer_offload_feedback") is True


def worker_saved_batch_reads_enabled(turn):
    return worker_saved_text_enabled(turn) and turn.opened["compaction"].get("rolling_reopen_batch_reads") is True


def saved_batch_pages_enabled(turn):
    return ((turn.coding_rolling_policy or {}).get("rolling_read_evidence") in (
                SAVED_BATCH_PAGE_POLICY, PARTIAL_SAVED_BATCH_POLICY, SAVED_BATCH_BYTE_POLICY,
            )
            or (worker_saved_batch_reads_enabled(turn)
                and turn.opened["compaction"].get("rolling_reopen_batch_pages") is True))


def partial_saved_batches_enabled(turn):
    return ((turn.coding_rolling_policy or {}).get("rolling_read_evidence") in (
                PARTIAL_SAVED_BATCH_POLICY, SAVED_BATCH_BYTE_POLICY,
            )
            or (worker_saved_batch_reads_enabled(turn)
                and turn.opened["compaction"].get("rolling_reopen_partial_batches") is True))


def saved_batch_bytes_enabled(turn):
    return ((turn.coding_rolling_policy or {}).get("rolling_read_evidence") == SAVED_BATCH_BYTE_POLICY
            or (worker_saved_batch_reads_enabled(turn)
                and turn.opened["compaction"].get("rolling_reopen_batch_bytes") is True))


def saved_batch_match_sources_enabled(turn):
    if worker_saved_text_enabled(turn):
        return turn.opened["compaction"].get("rolling_reopen_batch_match_sources") is True
    return (turn.coding_rolling_policy or {}).get("reopen_batch_match_sources") is True


def saved_text_root(turn):
    worktree = getattr(turn, "opened", {}).get("worker", {}).get("worktree")
    return worktree["path"] if worktree else turn.workspace


def saved_text_reads_enabled(policy):
    policy = policy or {}
    return policy.get("reopen_worker_reads") is True or policy.get("rolling_read_evidence") in (
        SAVED_TEXT_READ_POLICY, SAVED_NUMBERED_READ_POLICY, SAVED_BATCH_READ_POLICY, RETAIN_SAVED_TEXT_PAGES_POLICY,
        SAVED_BATCH_PAGE_POLICY, PARTIAL_SAVED_BATCH_POLICY, SAVED_BATCH_BYTE_POLICY,
    )


def saved_numbered_reads_enabled(policy):
    return (policy or {}).get("rolling_read_evidence") == SAVED_NUMBERED_READ_POLICY or saved_batch_reads_enabled(policy)


def saved_batch_reads_enabled(policy):
    return (policy or {}).get("rolling_read_evidence") in (
        SAVED_BATCH_READ_POLICY, RETAIN_SAVED_TEXT_PAGES_POLICY, SAVED_BATCH_PAGE_POLICY, PARTIAL_SAVED_BATCH_POLICY,
        SAVED_BATCH_BYTE_POLICY,
    )


def valid_saved_text_source(source):
    if not isinstance(source, str) or not source or "\0" in source:
        return False
    path = PurePosixPath(source)
    return bool(path.parts and not path.is_absolute() and ".." not in path.parts and path.as_posix() == source)


def _selector(turn, message_id, sequence):
    return contract_digest({"turn": turn.id, "message": message_id, "receipt": sequence, "kind": "saved_text"})[:32]


def _verified_result(turn, step, call_id):
    key = turn.call_key(step, call_id)
    saved = turn.results.get(key, {})
    execution = saved.get("result", {})
    name = execution.get("tool_name")
    whole = name == "read_file" and execution.get("local_text_read") is True
    numbered = (name == "read_file_lines" and execution.get("file_page") is True
                and (worker_saved_text_enabled(turn) or saved_numbered_reads_enabled(turn.coding_rolling_policy)))
    batch = (name == "read_file_ranges" and execution.get("compact_range_feedback") is True
             and (worker_saved_batch_reads_enabled(turn) or saved_batch_reads_enabled(turn.coding_rolling_policy)))
    grep = (name == "grep" and execution.get("local_grep_observation") is True
            and execution.get("success") is True and saved_grep_reads_enabled(turn))
    if saved.get("executed") is not True or not (whole or numbered or batch or grep):
        return None
    if _source_paths(turn, execution):
        return execution
    if batch and partial_saved_batches_enabled(turn) and _verified_batch_pages(turn, execution):
        return execution
    return None


def _source_paths(turn, execution):
    if "search_index_spans" in execution:
        return execution["local_search_sources"]
    if execution["tool_name"] == "grep":
        return _grep_source_paths(turn, execution["result"])
    if execution["tool_name"] != "read_file_ranges":
        source = execution.get("local_text_source")
        return (source,) if valid_saved_text_source(source) else ()

    sources = _batch_sources(turn, execution)
    return tuple(dict.fromkeys(sources)) if all(sources) else ()


def _grep_source_paths(turn, payload):
    """A raw grep page is available only with proof for every source it covers."""
    if not isinstance(payload, dict) or "error" in payload:
        return ()
    root = PurePath(saved_text_root(turn))
    rows = payload.get("files", payload.get("matches"))
    query = payload.get("path")
    if (not root.is_absolute() or not isinstance(rows, list) or not rows
            or not isinstance(query, str) or not (searched := PurePath(query)).is_relative_to(root)
            or query != str(searched) or ".." in searched.parts):
        return ()
    sources = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(path := row.get("file"), str):
            return ()
        if (("files" in payload and not isinstance(row.get("matches"), list))
                or ("context" in row and not isinstance(row["context"], list))):
            return ()
        revision = row.get("revision")
        target = PurePath(path)
        if (not isinstance(revision, str) or not revision.startswith("sha256:")
                or not _DIGEST.fullmatch(revision[7:]) or not target.is_relative_to(root)):
            return ()
        source = target.relative_to(root).as_posix()
        if not valid_saved_text_source(source) or path != str(root / source):
            return ()
        sources[source] = None
    return tuple(sources)


def _batch_sources(turn, execution):
    """Keep original positions, including holes for unproven sources."""
    root = PurePath(saved_text_root(turn))
    result = execution.get("result")
    pages = result.get("results") if isinstance(result, dict) else None
    if not root.is_absolute() or not isinstance(pages, list) or not 1 <= len(pages) <= READ_FILE_RANGES_LIMIT:
        return ()
    return tuple(_batch_source_path(root, page) for page in pages)


def _batch_source_path(root, page):
    if not isinstance(page, dict) or "error" in page:
        return None
    path, revision = page.get("path"), page.get("revision")
    if (not isinstance(path, str) or not isinstance(revision, str) or not revision.startswith("sha256:")
            or not _DIGEST.fullmatch(revision[7:]) or not isinstance(page.get("lines"), list)
            or not (target := PurePath(path)).is_relative_to(root)):
        return None
    source = target.relative_to(root).as_posix()
    return source if valid_saved_text_source(source) and path == str(root / source) else None


def _verified_batch_pages(turn, execution):
    sources = _batch_sources(turn, execution)
    if not sources:
        return {}
    pages = execution["result"]["results"]
    return {index: (source, proof) for index, (source, page) in enumerate(zip(sources, pages, strict=True), 1)
            if source and (proof := numbered_page_handoff(page)) is not None}


def _read_source_paths(turn, execution, batch_index):
    if execution["tool_name"] != "read_file_ranges" or not partial_saved_batches_enabled(turn):
        return _source_paths(turn, execution)
    if batch_index is not None:
        size = len(execution["result"]["results"])
        if type(batch_index) is not int or not 1 <= batch_index <= size:
            raise ValueError(f"Pass a batch index from 1 to {size}")
        pages = _verified_batch_pages(turn, execution)
        if batch_index not in pages:
            raise ValueError("This range has no verified saved page")
        return (pages[batch_index][0],)
    sources = _source_paths(turn, execution)
    if not sources:
        positions = ", ".join(map(str, _verified_batch_pages(turn, execution)))
        raise ValueError(f"Select a verified batch range by its original batch_index ({positions})")
    return sources


def covered_tool_results(turn, covered, *tool_names):
    """Link native feedback to the exact assistant occurrence and call arguments."""
    from llmcore.context.tool_feedback import response_tool_calls

    by_assistant = {body["request_id"]: (step, body) for step, body in turn.steps.items() if body.get("request_id")}
    active = {}
    for message in covered:
        if message.role == "assistant":
            active = {}
            if message.id not in by_assistant:
                continue
            step, proposal = by_assistant[message.id]
            declared = response_tool_calls({"message": {
                "tool_calls": message.tool_calls or message.metadata.get("tool_calls"),
            }}) or []
            calls = {call["id"]: call for call in declared}
            for call in proposal["calls"]:
                call_id = call["id"]
                function = calls.get(call_id, {}).get("function", {})
                name = call["name"]
                if name in tool_names and function.get("name") == name and json.loads(function["arguments"]) == call["arguments"]:
                    active[call_id] = (message.id, step, call)
        elif message.role == "tool":
            call_id = message.tool_call_id or message.metadata.get("tool_call_id")
            if entry := active.pop(call_id, None):
                yield message, *entry
        else:
            active = {}


def _saved_feedback(execution):
    from wairu.sessions.tool_dispatch import format_tool_result_content

    # Recorded native feedback uses journal key order, even in the live worker.
    return format_tool_result_content(json.loads(contract_bytes(execution)))


def exact_saved_numbered_feedback(turn, key, content):
    page = getattr(turn, "saved_text_pages", {}).get(key, {})
    return "first_line" in page and content == _saved_feedback(turn.results[key]["result"])


def _matches_compacted_page(turn, step, call_id, execution, content):
    page = execution.get("result")
    if execution["tool_name"] != "read_file_lines" or not isinstance(page, dict) or not isinstance(content, str):
        return False
    preflight = turn.compact_feedback.get(step, {})
    reactive = turn.settled_retry_feedback.get(step, {}).get("feedback", {})
    if content not in (preflight.get(call_id), reactive.get(call_id)):
        return False
    try:
        return content == compact_line_feedback(page)
    except (KeyError, TypeError, ValueError):
        return False


def matches_saved_file_feedback(turn, step, call_id, execution, content, *, full=None):
    if content == (full if full is not None else _saved_feedback(execution)):
        return True
    projection = turn.offloaded_feedback.get(step + 1, {})
    return (
        call_id in projection.get("saved_text_calls", ()) and content == projection["feedback"].get(call_id)
    ) or _matches_compacted_page(turn, step + 1, call_id, execution, content)


def match_saved_text_reads(turn, covered):
    """Bind covered native result messages to the original assistant and host receipt."""
    from wairu.sessions.saved_search_reads import (
        ARCHIVED_SEARCH_TOOLS,
        SEARCH_INDEX,
        saved_search_index,
        search_index_digest,
        settled_search_projection,
    )

    matched = {}
    for message, assistant, step, call in covered_tool_results(
        turn, covered, "read_file", "read_file_lines", "read_file_ranges", "grep", *ARCHIVED_SEARCH_TOOLS,
    ):
        call_id = call["id"]
        if call["name"] in ARCHIVED_SEARCH_TOOLS:
            if not (index := saved_search_index(turn, step, call_id)):
                continue
            key = turn.call_key(step, call_id)
            projection, _ = settled_search_projection(turn, step + 1, call_id)
            if message.content != projection and message.content != _saved_feedback(turn.results[key]["result"]):
                continue
            sequence = turn.result_sequences[key]
            matched[message.id] = {
                "kind": SEARCH_INDEX, "ref": _selector(turn, message.id, sequence), "source": message.id,
                "assistant": assistant, "step": step, "call_id": call_id, "receipt": sequence,
                "sha256": search_index_digest(index),
            }
            continue
        execution = _verified_result(turn, step, call_id)
        if execution is None:
            continue
        full = _saved_feedback(execution)
        if not matches_saved_file_feedback(turn, step, call_id, execution, message.content, full=full):
            continue
        sequence = turn.result_sequences[turn.call_key(step, call_id)]
        matched[message.id] = {
            "ref": _selector(turn, message.id, sequence), "source": message.id,
            "assistant": assistant, "step": step, "call_id": call_id, "receipt": sequence,
            "sha256": sha256(full.encode()).hexdigest(),
        }
    return matched


def _saved_page_identity(page, payload):
    # A selector authorizes reopening. The result and source receipt identify the page.
    digest = contract_digest({key: value for key, value in payload.items() if key != "ref"})
    return page["source_result_sequence"], digest


def _saved_page_quote_rows(text):
    for line in text.splitlines():
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(row, dict) and isinstance(row.get("source"), str):
            yield row


def retained_numbered_feedback(turn, covered, allowed, byte_limit, page_limit, *, prefix_ids=(), prefix_text=""):
    """Choose recent complete numbered results and detect a prefix that needs rebuilding."""
    from wairu.plugins.line_reader import numbered_page_handoff
    from wairu.sessions.worktree_read_context import native_numbered_pages

    latest = {
        page["path"]: page["revision"]
        for saved in turn.results.values() for _, page in native_numbered_pages(saved)
        if isinstance(page, dict) and isinstance(page.get("path"), str) and isinstance(page.get("revision"), str)
    }
    exact_prefix = {row["source"]: row["text"] for row in _saved_page_quote_rows(prefix_text)
                    if isinstance(row.get("text"), str)}
    eligible = list(covered_tool_results(turn, covered, "read_file_lines"))
    selected, previous, seen = set(), set(), set()
    path_allowed = {}
    for message, _, step, call in reversed(eligible):
        execution = _verified_result(turn, step, call["id"])
        if not execution or message.content != _saved_feedback(execution):
            continue
        page = execution["result"]
        if not numbered_page_handoff(page) or page["truncated"] or page.get("column_offset"):
            continue
        size = len(json.dumps(message.content, ensure_ascii=False).encode())
        if size > page_limit:
            continue
        if exact_prefix.get(message.id) == message.content:
            previous.add(message.id)
        if size > byte_limit or message.content in seen or page["revision"] != latest.get(page["path"]):
            continue
        path = execution["local_text_source"]
        if path not in path_allowed:
            path_allowed[path] = allowed("read_file_lines", path)
        if not path_allowed[path]:
            continue
        selected.add(message.id)
        seen.add(message.content)
        byte_limit -= size
    return frozenset(selected), previous != selected.intersection(prefix_ids)


def _exact_saved_page_quotes(turn, sources, text):
    quoted = {row["source"]: row["text"] for row in _saved_page_quote_rows(text) if isinstance(row.get("text"), str)}
    for message, _, step, call in covered_tool_results(turn, sources, SAVED_TEXT_READ_TOOL):
        key = turn.call_key(step, call["id"])
        page = turn.saved_text_pages.get(key)
        if page is None or quoted.get(message.id) != message.content:
            continue
        execution = turn.results[key]["result"]
        if message.content == _saved_feedback(execution):
            yield _saved_page_identity(page, execution["result"])


def quoted_saved_pages(turn, cut):
    """Find complete archive results in the exact handoff being offered to the model."""
    if not turn.saved_text_pages:
        return {}
    attempts = {body["request_id"]: step for step, body in turn.steps.items() if body.get("request_id")}
    pages = {}
    step = None
    for row in _saved_page_quote_rows(cut.get("text", "")):
        if row.get("role") == "assistant":
            step = attempts.get(row["source"])
        elif step is not None and isinstance(call_id := row.get("result_for"), str):
            key = turn.call_key(step, call_id)
            if (page := turn.saved_text_pages.get(key)) and row.get("text") == _saved_feedback(turn.results[key]["result"]):
                pages[page["source_result_sequence"]] = row["source"]
        else:
            step = None
    return pages


def retained_saved_text_pages(turn, covered, *, prefix_sources=(), prefix_text=""):
    """Carry a bounded set of exact, settled historical pages through later cuts."""
    if (not (worker_saved_text_enabled(turn)
             or (turn.coding_rolling_policy or {}).get("rolling_read_evidence") in (
                 RETAIN_SAVED_TEXT_PAGES_POLICY, SAVED_BATCH_PAGE_POLICY, PARTIAL_SAVED_BATCH_POLICY,
                 SAVED_BATCH_BYTE_POLICY,
             ))
            or not turn.saved_text_pages):
        return frozenset()
    candidates = list(covered_tool_results(turn, covered, SAVED_TEXT_READ_TOOL))
    coalesce = _coalesces_saved_text_pages(turn)
    selected = set()
    seen = set(_exact_saved_page_quotes(turn, prefix_sources, prefix_text)) if coalesce and prefix_text else set()
    remaining = RETAINED_SAVED_PAGE_BYTES
    for message, _, step, call in reversed(candidates):
        key = turn.call_key(step, call["id"])
        page = turn.saved_text_pages.get(key)
        if page is None:
            continue
        execution = turn.results[key]["result"]
        if message.content != _saved_feedback(execution):
            continue
        payload = execution["result"]
        if coalesce:
            span = _saved_page_identity(page, payload)
        else:
            # Grep match offsets can cover different filtered rows.
            selection = sha256(message.content.encode()).digest() if payload.get("scope") == "historical grep matches" else None
            span = (page["source_result_sequence"], page.get("batch_index"), payload.get("rank"), selection,
                    page["start"], page["end"], "first_line" in page)
        # Price the extra escaping when the stored native JSON becomes a quote.
        size = len(json.dumps(message.content, ensure_ascii=False).encode())
        if span in seen or size > remaining:
            continue
        selected.add(message.id)
        seen.add(span)
        remaining -= size
        if len(selected) == RETAINED_SAVED_PAGES:
            break
    return frozenset(selected)


def shorter_saved_numbered_page(turn, covered, removed, kept, allowed):
    """Find an already observed prefix of a numbered archive quote being shortened."""
    pages = {}
    for message, _, step, call in covered_tool_results(turn, covered, SAVED_TEXT_READ_TOOL):
        key = turn.call_key(step, call["id"])
        page = turn.saved_text_pages.get(key)
        if page is None or "first_line" not in page or message.id in kept:
            continue
        execution = turn.results[key]["result"]
        if message.content == _saved_feedback(execution):
            pages[message.id] = (page, execution["result"], len(json.dumps(message.content, ensure_ascii=False).encode()))
    if removed not in pages:
        return None
    receipt, original, size = pages.pop(removed)
    if original["scope"] != "historical numbered lines":
        return None
    origin = next((turn.results[key] for key, seq in turn.result_sequences.items()
                   if seq == receipt["source_result_sequence"]), None)
    if origin is None:
        return None
    source = _verified_result(turn, origin["step"], origin["result"]["call_id"])
    if source is None:
        return None
    batch = receipt.get("batch_index")
    name = source["tool_name"]
    try:
        paths = _read_source_paths(turn, source, batch)
    except ValueError:
        return None
    if not paths or not allowed(name, None) or not all(allowed(name, path) for path in paths):
        return None
    alternatives = (
        (candidate_size, message_id) for message_id, (page, payload, candidate_size) in pages.items()
        if (candidate_size < size and page["source_result_sequence"] == receipt["source_result_sequence"]
            and page.get("batch_index") == batch and page["first_line"] == receipt["first_line"]
            and payload["scope"] == original["scope"] and payload["column_offset"] == original["column_offset"]
            and len(payload["lines"]) < len(original["lines"])
            and payload["lines"] == original["lines"][:len(payload["lines"])])
    )
    return min(alternatives, key=lambda item: item[0], default=(0, None))[1]


def _source_focus(prompt, content, *, multiple=False):
    """Keep exact text at the strongest task identifier's source locations."""
    if not isinstance(prompt, str) or not isinstance(content, str):
        return None
    anchors = set(_QUOTED_IDENTIFIER.findall(prompt))
    anchors.update(name for name in _IDENTIFIER.findall(prompt) if "_" in name or re.search(r"[a-z][A-Z]", name))
    if not anchors:
        return None
    matches = [item for item in _IDENTIFIER.finditer(content) if item.group() in anchors]
    match = max(matches, key=lambda item: len(item.group()), default=None)
    if match is None:
        return None
    locations = [item.start() for item in matches if item.group() == match.group()]
    if len(locations) != 1 and not multiple:
        return None
    lines = {}
    for position in locations:
        line_start = content.rfind("\n", 0, position) + 1
        lines.setdefault(line_start, max(line_start, position - FILE_FEEDBACK_EXCERPT_CHARS))
        if len(lines) > MAX_SOURCE_FOCUS_LINES:
            return None
    starts = list(lines.values())
    budget = MODEL_RANGE_LIMIT // len(starts)
    windows = []
    for start, following in zip(starts, [*starts[1:], len(content)], strict=True):
        excerpt = content[start:min(following, start + budget)].encode()[:budget].decode("utf-8", errors="ignore")
        windows.append({"match": match.group(), "first_line": content.count("\n", 0, start) + 1, "text": excerpt})
    return {"focus": windows[0]} if len(windows) == 1 else {"focus_windows": windows}


def _batch_feedback_excerpt(turn, execution, selector, size):
    if not (serving_file_feedback_enabled(turn) and saved_batch_pages_enabled(turn)):
        return None
    verified = _verified_batch_pages(turn, execution)
    pages = execution["result"]["results"]
    unavailable = [index for index in range(1, len(pages) + 1) if index not in verified]
    if not verified or (unavailable and not partial_saved_batches_enabled(turn)):
        return None
    ranges = []
    for index, (path, proof) in verified.items():
        original = proof["read_again"]
        first = original["offset"]
        ranges.append({"batch_index": index, "path": path, "revision": original["expected_revision"],
                       "first_line": first, "last_line": first + original["limit"] - 1,
                       "column_offset": original["column_offset"], "truncated": "next_read" in proof,
                       "head": proof["row_head"]})
    instruction = "Use read_saved_text with the saved_text selector and the original batch_index. Pass line or match within that range."
    if saved_batch_bytes_enabled(turn):
        instruction += " Use batch_byte_offset for exact byte pages of the numbered rows."
    fields = {"saved_text": selector, "available_bytes": size, "ranges": ranges,
              "unavailable_batch_indices": unavailable, "instruction": instruction}
    return fields, tuple(dict.fromkeys(path for path, _ in verified.values()))


def offloaded_file_feedback(turn, step, call_id, *, serving=False):
    """Return the original feedback, excerpt and paths needed for its reader."""
    execution = _verified_result(turn, step - 1, call_id)
    if not execution:
        return None
    name = execution["tool_name"]
    numbered = (name == "read_file_lines" and serving and worker_saved_text_enabled(turn)
                and serving_file_feedback_enabled(turn))
    if name != "read_file" and not (numbered or (name == "read_file_ranges" and serving)):
        return None
    feedback = _saved_feedback(execution)
    full = feedback.encode("utf-8")
    if len(full) < FILE_FEEDBACK_MIN_BYTES:
        return None
    sequence = turn.result_sequences[turn.call_key(step - 1, call_id)]
    selector = _selector(turn, "file_feedback", sequence)
    if name == "read_file_ranges":
        excerpt = _batch_feedback_excerpt(turn, execution, selector, len(full))
        if excerpt is None:
            return None
        fields, paths = excerpt
        projected = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
        return (feedback, projected, paths) if len(projected.encode()) < len(full) else None
    path = execution["local_text_source"]
    policy = file_feedback_policy(turn.opened)
    if policy in _REQUIRED_FILE_FEEDBACK_POLICIES and path not in turn.opened["required_edit_paths"]:
        return None
    fields = {"path": path, "saved_text": selector, "available_bytes": len(full)}
    result = execution["result"]
    if result.get("feedback_format") == REVISIONED_TEXT_FEEDBACK:
        fields.update(revision=result["revision"], revision_status=result["revision_status"])
    focus = None
    if policy in _REQUIRED_FILE_FEEDBACK_POLICIES:
        focus = _source_focus(turn.opened.get("prompt"), result.get("content"),
                              multiple=policy == FOCUSED_FILE_FEEDBACK_POLICY)
        if focus is None:
            return None
    earlier = (_matching_file_result(turn, step, feedback, path)
               if policy in (COMPACT_FILE_FEEDBACK_POLICY, *_REQUIRED_FILE_FEEDBACK_POLICIES) else None)
    if earlier is not None:
        fields.update({
            "unchanged_since_result": earlier,
            "instruction": "The live read confirmed the same bytes as the earlier read of this file in this "
                           "turn. Use read_saved_text with the saved_text selector (pass match for a name or "
                           "fragment) or a narrow live line read for more context.",
        })
    elif focus is not None:
        fields.update(focus)
        notice = ("These excerpts start near occurrences of an identifier from the task. "
                  if "focus_windows" in focus else "This excerpt starts near an identifier from the task. ")
        fields["instruction"] = (notice + "Use read_saved_text with the saved_text selector "
                                 "or a narrow live line read for more context.")
    else:
        instruction = (
            "Use read_saved_text with the saved_text selector: pass match for a name or fragment, "
            "or use offset for exact ranges."
            if numbered or searchable_file_feedback(policy) else
            "Use read_saved_text with the saved_text selector to read the original feedback."
        )
        fields.update(head=feedback[:FILE_FEEDBACK_EXCERPT_CHARS], tail=feedback[-FILE_FEEDBACK_EXCERPT_CHARS:],
                      instruction=instruction)
    projected = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
    if len(projected.encode()) >= len(full):
        return None
    return feedback, projected, (path,)


def _matching_file_result(turn, step, feedback, path):
    """Return the receipt for the latest matching, already projected read."""
    for old_step in range(step - 1, max(0, step - FILE_FEEDBACK_REPEAT_WINDOW - 1), -1):
        for old_call in reversed(turn.offloaded_feedback.get(old_step, {}).get("saved_text_calls", ())):
            execution = _verified_result(turn, old_step - 1, old_call)
            if (execution is not None and execution.get("local_text_source") == path
                    and _saved_feedback(execution) == feedback):
                return turn.result_sequences[turn.call_key(old_step - 1, old_call)]
    return None


def active_saved_evidence_cut(turn, attempt=None):
    """Find the exact historical projection bound to the current model attempt."""
    if attempt is None:
        attempt = turn.provider_attempt or {}
    retry = getattr(turn, "context_retry", None) or {}
    active_retry = getattr(turn, "context_retry_active_handoff", None) or retry
    if ((active := active_retry.get("active_handoff"))
            and attempt.get("rolling_cut_sequence") == active_retry["sequence"]):
        return {**active, "sequence": active_retry["sequence"]}, "context_retry_sequence"
    inherited = attempt.get("context_handoff_sequence")
    history_retry = (getattr(turn, "context_retry_handoff", None) or {}) if inherited is not None else retry
    bound = attempt.get("context_retry_sequence") if inherited is None else inherited
    if (history_retry.get("handoff") and bound == history_retry["sequence"]
            and (worker_saved_text_enabled(turn) or {"saved_text_reads", "saved_commands"} & history_retry.keys())):
        return {**history_retry, "source_digest": history_retry["handoff"]["source_digest"]}, "context_retry_sequence"
    cut = turn.rolling_cut or {}
    return (cut if _projected_cut(attempt) == cut.get("sequence") else {}), "context_cut_sequence"


def has_saved_text_selector(turn, step, attempt):
    """Check the same receipt sources the reader can open after dispatch."""
    cut, _ = active_saved_evidence_cut(turn, attempt)
    if cut.get("saved_text_reads"):
        return True
    if any(number <= step and entry.get("saved_text_calls")
           and (turn.opened.get("offload_file_feedback") or entry.get("serving"))
           for number, entry in turn.offloaded_feedback.items()):
        return True
    from wairu.sessions.saved_search_reads import projected_search_refs

    current_retry = turn.context_retry or {}
    for number in turn.compact_feedback.keys() | turn.settled_retry_feedback.keys() | {step}:
        if number > step:
            continue
        retry = current_retry if current_retry.get("step") == number else turn.settled_retry_feedback.get(number, {})
        projection = {**turn.compact_feedback.get(number, {}), **retry.get("feedback", {})}
        # Feedback receipts validate these selectors against the original search.
        if any(projected_search_refs(content) for content in projection.values()):
            return True
    return False


def _saved_text_source(turn, ref):
    from wairu.sessions.saved_search_reads import SEARCH_INDEX, saved_search_index, saved_search_source

    cut, origin = active_saved_evidence_cut(turn)
    for entry in cut.get("saved_text_reads", ()):
        if entry["ref"] != ref:
            continue
        resolve = saved_search_index if entry.get("kind") == SEARCH_INDEX else _verified_result
        if source := resolve(turn, entry["step"], entry["call_id"]):
            return entry, source, {origin: cut["sequence"]}
    attempt = turn.provider_attempt or {}
    for step, projection in turn.offloaded_feedback.items():
        if (step > attempt.get("step", -1)
                or not (turn.opened.get("offload_file_feedback") or projection.get("serving"))):
            continue
        for call_id in projection.get("saved_text_calls", ()):
            receipt = turn.result_sequences[turn.call_key(step - 1, call_id)]
            if _selector(turn, "file_feedback", receipt) == ref:
                source = _verified_result(turn, step - 1, call_id)
                if source:
                    return ({"ref": ref, "receipt": receipt, "sha256": sha256(_saved_feedback(source).encode()).hexdigest()},
                            source, {"feedback_offload_sequence": projection["sequence"]})
    return saved_search_source(turn, ref, cut, origin)


def saved_text_prefix(text, refs):
    """Keep inherited quote rows in step with the new cut's saved selectors."""
    from wairu.sessions.handoff_summary import json_line

    if '"saved_text"' not in text:
        return text
    lines = []
    for line in text.split("\n"):
        if not refs and line.startswith(SAVED_TEXT_NOTICE):
            continue
        if line.startswith("{") and '"saved_text"' in line:
            quote = json.loads(line)
            source = quote.get("source")
            if "saved_text" in quote and (not isinstance(source, str) or refs.get(source) != quote["saved_text"]):
                del quote["saved_text"]
                if quote.keys() == {"source"}:
                    # The archive sometimes renders a pointer with no excerpt.
                    continue
                line = json_line(quote)
        lines.append(line)
    return "\n".join(lines)


def inherited_saved_text_roster(previous, cut):
    """Reconstruct the roster omitted by the older literal prefix appender."""
    if not previous or not (inherited := previous.get("saved_text_reads")):
        return None
    current = cut.get("saved_text_reads")
    text, prefix = cut.get("text"), previous.get("text")
    if (not isinstance(current, list) or not isinstance(inherited, list)
            or len(current) + len(inherited) > MAX_SAVED_TEXT_READS
            or not isinstance(text, str) or not isinstance(prefix, str) or not prefix):
        return None
    if "research_references" in cut:
        from wairu.sessions.research_handoff import strip_research_footer

        prefix = strip_research_footer(prefix)
    if not text.startswith(prefix + "\n\n"):
        return None
    original, extended = previous.get("source_ids"), cut.get("source_ids")
    if (not isinstance(original, list) or not isinstance(extended, list)
            or len(extended) <= len(original) or extended[:len(original)] != original
            or any(not isinstance(entry, dict) or not isinstance(entry.get("source"), str)
                   or entry["source"] in original for entry in current)):
        return None
    return [*inherited, *current]


def rendered_saved_text_refs(text):
    try:
        quotes = [json.loads(line) for line in text.split("\n") if line.startswith("{")]
    except (ValueError, RecursionError):
        return None
    return [(quote.get("source"), quote["saved_text"]) for quote in quotes
            if isinstance(quote, dict) and "saved_text" in quote]


def valid_saved_text_roster(turn, cut):
    from wairu.sessions.saved_search_reads import SEARCH_INDEX, saved_search_index, search_index_digest

    roster = cut.get("saved_text_reads")
    if not isinstance(roster, list) or len(roster) > MAX_SAVED_TEXT_READS:
        return False
    rendered = rendered_saved_text_refs(cut["text"])
    fields = {"ref", "source", "assistant", "step", "call_id", "receipt", "sha256"}
    positions = {source: index for index, source in enumerate(cut["source_ids"])}
    seen, last = set(), -1
    for entry in roster:
        search = isinstance(entry, dict) and entry.get("kind") == SEARCH_INDEX
        if (not isinstance(entry, dict) or entry.keys() != (fields | {"kind"} if search else fields)
                or not all(isinstance(entry[field], str) for field in ("ref", "source", "assistant", "call_id", "sha256"))
                or not _DIGEST.fullmatch(entry["sha256"])):
            return False
        source, assistant = positions.get(entry["source"]), positions.get(entry["assistant"])
        step, call_id, sequence = entry["step"], entry["call_id"], entry["receipt"]
        if (source is None or assistant is None or assistant >= source or source <= last
                or type(step) is not int or not 0 <= step < cut["step"] - 1
                or type(sequence) is not int or sequence in seen
                or turn.steps.get(step, {}).get("request_id") != entry["assistant"]
                or turn.result_sequences.get(turn.call_key(step, call_id)) != sequence
                or _selector(turn, entry["source"], sequence) != entry["ref"]):
            return False
        if search:
            index = saved_search_index(turn, step, call_id)
            if not index or search_index_digest(index) != entry["sha256"]:
                return False
        else:
            execution = _verified_result(turn, step, call_id)
            if not execution or (execution["tool_name"] == "grep"
                                 and sha256(_saved_feedback(execution).encode()).hexdigest() != entry["sha256"]):
                return False
        seen.add(sequence)
        last = source
    return rendered == [(entry["source"], entry["ref"]) for entry in roster]


def valid_retry_saved_text_roster(turn, body):
    if "saved_text_reads" not in body:
        return "published_handoff_tokens" not in body
    roster = body["saved_text_reads"]
    worker = worker_saved_text_enabled(turn)
    if not isinstance(roster, list) or (worker and bool(roster)) != ("published_handoff_tokens" in body):
        return False
    if worker and roster and (type(tokens := body["published_handoff_tokens"]) is not int or not 0 < tokens < 2**53):
        return False
    handoff = body.get("handoff")
    headless = turn.headless_context and saved_text_reads_enabled(turn.opened.get("headless_compaction"))
    return ((worker or headless) and isinstance(handoff, dict) and isinstance(handoff.get("text"), str)
            and isinstance(ids := handoff.get("source_ids"), list) and all(isinstance(source, str) for source in ids)
            and type(body.get("step")) is int and valid_saved_text_roster(turn, {
                **handoff, "step": body["step"], "saved_text_reads": roster,
            }))


def saved_text_page(text, offset, limit):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MODEL_RANGE_LIMIT:
        raise ValueError("Invalid saved text page offset or size")
    if offset > len(text):
        raise _SavedTextAddressError("Offset exceeds the saved byte range. Start at offset 0 or use the returned next_offset.")
    data = text[offset:offset + limit]
    try:
        content, encoding = data.decode(), "utf-8"
    except UnicodeDecodeError:
        content, encoding = b64encode(data).decode("ascii"), "base64"
    end = offset + len(data)
    return {"encoding": encoding, "data": content,
            "start": offset, "end": end, "next_offset": end if end < len(text) else None,
            "available_bytes": len(text)}


def _valid_saved_text_match(match):
    if not isinstance(match, str) or not 0 < len(match) <= MAX_SAVED_TEXT_MATCH_CHARS:
        return False
    if any(ord(character) < 0x20 for character in match):
        return False
    try:
        return len(match.encode("utf-8")) <= MAX_SAVED_TEXT_MATCH_BYTES
    except UnicodeEncodeError:
        return False


def _saved_text_match_page(text, offset, limit, match):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MODEL_RANGE_LIMIT:
        raise ValueError("Invalid saved text page offset or size")
    if offset > len(text):
        raise _SavedTextAddressError("Offset exceeds the saved byte range. Start at offset 0 or use the returned next_offset.")
    needle = match.encode("utf-8")
    if len(needle) > limit:
        raise ValueError("Saved text match exceeds the requested page size")
    start = text.find(needle, offset)
    if start < 0:
        return {"encoding": "utf-8", "data": "", "start": len(text), "end": len(text),
                "next_offset": None, "available_bytes": len(text),
                "match_start": None, "match_end": None}
    return {**saved_text_page(text, start, limit),
            "match_start": start, "match_end": start + len(needle)}


def _numbered_window(page, line, limit, match, *, batch_bytes=False):
    if type(limit) is not int or not 1 <= limit <= MODEL_RANGE_LIMIT:
        raise ValueError("Invalid saved numbered byte limit")
    first, rows = page.get("offset"), page.get("lines", [])
    if (type(first) is not int or not rows
            or any(not isinstance(row, str) or not row.startswith(f"{number}|")
                   for number, row in enumerate(rows, first))):
        raise ValueError("Invalid saved numbered page")
    last = first + len(rows) - 1
    bounds = {"saved_first_line": first, "saved_last_line": last}
    if match is not None:
        if not _valid_saved_text_match(match):
            raise ValueError("Invalid saved text match")
        needle = match.casefold()
        line = next((n for n, row in enumerate(rows, first) if needle in row.split("|", 1)[1].casefold()), None)
        if line is None:
            return {"error": "Literal not found in this saved page", **bounds}
    if type(line) is not int or not first <= line <= last:
        return {"error": "Pass an absolute file line inside the saved page", **bounds}
    index = line - first
    selected = []
    remaining = limit - 2  # JSON array brackets.
    for row in rows[index:]:
        size = len(json.dumps(row, ensure_ascii=False).encode()) + bool(selected)
        if size > remaining:
            break
        selected.append(row)
        remaining -= size
    if not selected:
        if batch_bytes:
            return {"error": "The saved line exceeds the byte limit. Increase limit or use batch_byte_offset.", **bounds}
        return {"error": "The saved line exceeds the byte limit. Increase limit or use byte paging.", **bounds}
    row_sizes = [len(row.encode()) + 1 for row in rows]
    stop = index + len(selected)
    return {
        "path": page["path"], "revision": page["revision"], "lines": selected,
        "first_line": line, "last_line": line + len(selected) - 1,
        "next_line": first + stop if stop < len(rows) else None,
        "column_offset": page.get("column_offset", 0) if index == 0 else 0,
        "source_page_truncated": page.get("truncated", False),
        "start": sum(row_sizes[:index]), "end": sum(row_sizes[:stop]), "available_bytes": sum(row_sizes),
    }


def _feedback_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _feedback_member_start(value, member):
    offset = 1
    for key in sorted(value):
        offset += len(_feedback_json(key)) + 1
        if key == member:
            return offset
        offset += len(_feedback_json(value[key])) + 1
    raise ValueError("Saved feedback is missing a required field")


def _batch_match_source(result, original, match_start, match_end, verified):
    """Map a raw byte match to a proved numbered row in compact batch JSON."""
    if match_start is None or not verified or _feedback_json(result) != original:
        return None
    offset = _feedback_member_start(result, "results") + 1  # Opening array bracket.
    for index, page in enumerate(result["results"], 1):
        end = offset + len(_feedback_json(page))
        if offset <= match_start < match_end <= end:
            if index not in verified:
                return None
            cursor = offset + _feedback_member_start(page, "lines") + 1
            for line, row in enumerate(page["lines"], page["offset"]):
                size = len(_feedback_json(row))
                begins = cursor + len(f"{line}|") + 1  # Opening JSON quote and numbered prefix.
                if begins <= match_start < match_end <= cursor + size - 1:
                    return {"batch_index": index, "path": page["path"], "revision": page["revision"], "line": line}
                cursor += size + 1
            return None
        offset = end + 1
    return None


def _saved_grep_matches(payload, match):
    """Render literal matches as complete source records with saved coordinates."""
    matches = {}
    grouped = "files" in payload
    for source in payload["files" if grouped else "matches"]:
        path, revision = source["file"], source["revision"]
        hits = source["matches"] if grouped else (source,)
        for row in (*hits, *source.get("context", ())):
            if not isinstance(row, dict) or not isinstance(content := row.get("content"), str):
                continue
            if match in content and type(line := row.get("line")) is int and line > 0:
                matches[path, revision, line, content] = {
                    "path": path, "revision": revision, "line": line, "content": content,
                }
    return b"".join(_feedback_json(row) + b"\n" for row in matches.values()), len(matches)


def _text_page(
    execution, entry, offset, limit, match=None, searchable=False, *, line=None, worker=False,
    batch_index=None, batch_pages=False, batch_byte_offset=None, batch_bytes=False, withheld_search_ranks=frozenset(),
    match_source_pages=None, numbered_lines=False,
):
    if "search_index_spans" in execution or "search_coordinates" in execution:
        if "search_index" in execution:
            scope, text, details = "historical code search index", execution["search_index"], {"hits": execution["hits"]}
        else:
            scope, text, details = "historical code search excerpt", execution["search_excerpt"], execution["search_coordinates"]
        payload = text.encode()
        if sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError("Saved search text differs from its recorded evidence")
        if any(argument is not None for argument in (match, line, batch_index, batch_byte_offset)):
            raise _SavedTextAddressError("Use offset and limit to read saved search evidence.")
        page = saved_text_page(payload, offset, limit)
        if withheld_search_ranks:
            from wairu.sessions.saved_search_reads import redact_search_index_page

            spans = execution.get("search_index_spans", ())
            if not withheld_search_ranks <= {rank for rank, _, _, _ in spans}:
                raise ValueError("Invalid withheld search ranks")
            page = redact_search_index_page(payload, page, spans, withheld_search_ranks)
        return {"ref": entry["ref"], "scope": scope, **details, **page}
    text = _saved_feedback(execution).encode()
    if sha256(text).hexdigest() != entry["sha256"]:
        raise ValueError("Saved text differs from its recorded feedback")
    if batch_byte_offset is not None:
        if not batch_bytes or batch_index is None:
            raise _SavedTextAddressError("Use batch_byte_offset only with a batch_index that supports byte paging.")
        if offset != 0 or line is not None or match is not None:
            raise _SavedTextAddressError("Use batch_byte_offset without offset, line or match.")
    if batch_index is not None:
        if not batch_pages or execution["tool_name"] != "read_file_ranges":
            raise _SavedTextAddressError("This reference does not support batch_index. Reopen it without a batch index.")
        pages = execution["result"]["results"]
        if type(batch_index) is not int or not 1 <= batch_index <= len(pages):
            raise ValueError(f"Pass a batch index from 1 to {len(pages)}")
        if offset != 0 or (line is not None and match is not None):
            raise _numbered_address_error(line, match, batch=True)
        page = pages[batch_index - 1]
        if batch_byte_offset is not None:
            payload = ("\n".join(page["lines"]) + "\n").encode()
            return {"ref": entry["ref"], "scope": "historical numbered range bytes", "batch_index": batch_index,
                    "path": page["path"], "revision": page["revision"],
                    "column_offset": page.get("column_offset", 0), "source_page_truncated": page["truncated"],
                    **saved_text_page(payload, batch_byte_offset, limit)}
        selected = _numbered_window(page, page["offset"] if line is None else line, limit, match, batch_bytes=batch_bytes)
        return {"ref": entry["ref"], "scope": "historical numbered lines", "batch_index": batch_index, **selected}
    if (execution["tool_name"] == "read_file_lines"
            and ((numbered_lines and line is not None) or (worker and (line is not None or match is not None)))):
        if offset != 0 or (line is not None and match is not None):
            raise _numbered_address_error(line, match)
        return {"ref": entry["ref"], "scope": "historical numbered lines",
                **_numbered_window(execution["result"], line, limit, match)}
    if line is not None:
        raise _SavedTextAddressError("This reference uses byte paging. Use offset and limit without line.")
    if match is not None:
        if not searchable:
            raise _SavedTextAddressError("This reference does not support match. Use offset and limit.")
        if not _valid_saved_text_match(match):
            raise ValueError("Invalid saved text match")
        if execution["tool_name"] == "grep":
            hits, count = _saved_grep_matches(execution["result"], match)
            return {"ref": entry["ref"], "scope": "historical grep matches", "match_count": count,
                    **saved_text_page(hits, offset, limit)}
        page = _saved_text_match_page(text, offset, limit, match)
        if match_source_pages:
            source = _batch_match_source(
                execution["result"], text, page["match_start"], page["match_end"], match_source_pages,
            )
            if source:
                page["match_source"] = source
        return {"ref": entry["ref"], "scope": f"historical {execution['tool_name']} feedback", **page}
    return {"ref": entry["ref"], "scope": f"historical {execution['tool_name']} feedback",
            **saved_text_page(text, offset, limit)}


def observe_saved_text_page(turn, body, sequence):
    """Derive a content-free link from the range admitted by the active cut."""
    execution = body["result"]
    if (execution.get("tool_name") != SAVED_TEXT_READ_TOOL or execution.get("success") is not True
            or body.get("executed") is not True or body.get("pending") is not None):
        return None
    step, call_id = body.get("step"), execution.get("call_id")
    attempt = turn.provider_attempt or {}
    if attempt.get("step") != step:
        return None
    arguments = next((call["arguments"] for call in turn.steps.get(step, {}).get("calls", ())
                      if call["name"] == SAVED_TEXT_READ_TOOL and call["id"] == call_id), {})
    found = _saved_text_source(turn, arguments.get("ref"))
    if found is None:
        return None
    entry, source, origin = found
    result = execution.get("result")
    withheld = result.get("withheld_ranks", []) if isinstance(result, dict) else []
    if (not isinstance(withheld, list) or len(withheld) > len(source.get("search_index_spans", ()))
            or any(type(rank) is not int for rank in withheld)):
        return None
    worker = worker_saved_text_enabled(turn)
    try:
        if partial_saved_batches_enabled(turn) and not _read_source_paths(turn, source, arguments.get("batch_index")):
            return None
        page = _text_page(source, entry, arguments.get("offset", 0), arguments.get("limit", 1024),
                          match=arguments.get("match"), line=arguments.get("line"), worker=worker,
                          searchable=saved_text_matches_enabled(turn),
                          batch_index=arguments.get("batch_index"), batch_pages=saved_batch_pages_enabled(turn),
                          batch_byte_offset=arguments.get("batch_byte_offset"), batch_bytes=saved_batch_bytes_enabled(turn),
                          withheld_search_ranks=frozenset(withheld),
                          match_source_pages=_match_source_pages(turn, source, arguments.get("match"), arguments.get("batch_index")),
                          numbered_lines=_reopens_saved_numbered_lines(turn))
    except ValueError:
        return None
    if page.get("error") or execution.get("result") != page:
        return None
    evidence = {**origin, "source_result_sequence": entry["receipt"],
                "result_sequence": sequence, "start": page["start"], "end": page["end"],
                "available_bytes": page["available_bytes"],
                **{key: page[key] for key in ("first_line", "last_line", "batch_index") if key in page}}
    if withheld:
        evidence.update(disclosed_bytes=page["disclosed_bytes"], withheld_hits=len(withheld))
    return evidence


def _match_source_pages(turn, execution, match, batch_index):
    if (match is not None and batch_index is None and execution["tool_name"] == "read_file_ranges"
            and saved_batch_match_sources_enabled(turn)):
        return _verified_batch_pages(turn, execution)
    return None


def _projected_cut(attempt):
    return attempt.get("rolling_cut_sequence", attempt.get("pressure_sequence"))


def format_saved_text_range(page):
    key = next(field for field in SAVED_TEXT_ORIGIN_LABELS if field in page)
    origin = f"{SAVED_TEXT_ORIGIN_LABELS[key]} #{page[key]}"
    span = (f"lines {page['first_line']:,}–{page['last_line']:,}" if "first_line" in page
            else f"bytes {page['start']:,}–{page['end']:,}")
    batch = f" · batch range {page['batch_index']}" if "batch_index" in page else ""
    withheld = (f" · withheld hits {page['withheld_hits']:,} · {page['disclosed_bytes']:,} bytes shown"
                if "withheld_hits" in page else "")
    return f"Historical {span}{batch}{withheld} · source #{page['source_result_sequence']} · {origin}"


def saved_text_pages_in(db, journal, workspace, turn_id, *, through=None):
    """Read verified range links from the same journal snapshot as the caller."""
    from wairu.sessions.coding_receipts import CodingReceipts

    turn = CodingReceipts(journal, workspace, turn_id)
    try:
        turn.load_in(db, through=through)
    except ValueError:
        return {}
    return {page["result_sequence"]: page for page in turn.saved_text_pages.values()}


def saved_text_tool_definition(handler, *, numbered=False, batches=False, file_feedback=False, searchable=False,
                               worker=False, batch_pages=False, partial_batches=False, batch_bytes=False, grep=False,
                               address_hints=False, numbered_lines=False):
    if worker:
        source = "read_file_lines or read_file_ranges" if batches else "read_file_lines"
    elif batches:
        source = "read_file, read_file_lines or read_file_ranges"
    elif numbered:
        source = "read_file or read_file_lines"
    else:
        source = "read_file"
    if grep:
        source += " or grep"
    selector_source = "this turn's history handoff or compact file feedback" if file_feedback else "this turn's handoff"
    description = f"Reopen bytes of historical {source} feedback using a saved_text selector from {selector_source}."
    if searchable:
        if worker and batches:
            description += " Pass match to search numbered lines without case or seek an exact literal in saved batch feedback."
        elif worker:
            description += " Pass match for a case-insensitive literal search of the saved lines."
        elif grep:
            description += (" Pass match for an exact literal. For grep it returns matching source rows as JSON lines "
                            "with saved path, line and revision.")
        else:
            description += " Pass match to seek the first literal occurrence in the saved feedback."
    properties = {
        "ref": {"type": "string", "pattern": "^[a-f0-9]{32}$", "maxLength": 32},
        "offset": {"type": "integer", "minimum": 0, "default": 0},
        "limit": {"type": "integer", "minimum": 1, "maximum": MODEL_RANGE_LIMIT, "default": 1024},
    }
    if searchable:
        properties["match"] = {
            "type": "string", "minLength": 1, "maxLength": MAX_SAVED_TEXT_MATCH_CHARS,
            "pattern": "^[^\\u0000-\\u001f]*$",
        }
    if worker or numbered_lines:
        numbered_example = "an absolute file line in a saved single-file page" if batches else "an absolute file line"
        description += f" Pass line for {numbered_example}. Limit is an encoded byte count."
        properties["line"] = {"type": "integer", "minimum": 1, "description": "Absolute file line inside the saved page."}
    if batch_pages:
        description += " Pass batch_index to reopen one range in the original batch order with optional line or match."
        properties["batch_index"] = {
            "type": "integer", "minimum": 1, "maximum": READ_FILE_RANGES_LIMIT,
            "description": "One-based position in the original read_file_ranges result.",
        }
        properties.setdefault("line", {"type": "integer", "minimum": 1,
                                       "description": "Absolute file line inside the selected batch range."})
        properties.setdefault("match", {
            "type": "string", "minLength": 1, "maxLength": MAX_SAVED_TEXT_MATCH_CHARS,
            "pattern": "^[^\\u0000-\\u001f]*$",
            "description": "Case-insensitive literal to find in the selected batch range.",
        })
    if batch_bytes:
        description += (" Failed ranges keep their positions. Pass batch_byte_offset with batch_index to page bytes"
                        " of one range's numbered rows, starting at 0. Whole-batch byte paging requires a fully verified batch.")
        properties["batch_byte_offset"] = {
            "type": "integer", "minimum": 0,
            "description": "Byte offset in the selected range. Follow next_offset. Omit offset, line and match.",
        }
    elif partial_batches:
        description += " Failed ranges keep their positions. Byte paging requires a fully verified batch."
    if address_hints and (worker or batch_pages):
        description += " For numbered rows choose line or match and omit offset. Continue with next_line as line."
    if numbered_lines:
        description += " For a single-file page pass line without offset or match. Continue with next_line as line."
    return ToolDefinition(
        name=SAVED_TEXT_READ_TOOL,
        description=description,
        parameters={"type": "object", "properties": properties,
                    "required": ["ref"], "additionalProperties": False},
        handler=handler, idempotent=True,
    )


async def saved_text_request_guidance(reader, tools, cut, limit, guidance=None):
    """Add a bounded cue to the request that actually carries the saved cut."""
    if (not limit or not (cut or {}).get("saved_text_reads") or not isinstance(reader, SavedTextReader)
            or not any(tool.name == SAVED_TEXT_READ_TOOL for tool in tools or ())):
        return guidance
    from wairu.sessions.turn_steering import MAX_GUIDANCE_BYTES

    available = MAX_GUIDANCE_BYTES - (len(guidance.encode()) + 2 if guidance else 0)
    cue = await asyncio.to_thread(reader.continuation_cue, cut, min(limit, available))
    if not cue:
        return guidance
    return f"{guidance}\n\n{cue}" if guidance else cue


class SavedTextReader:
    def __init__(self, turn, allowed):
        self.turn = turn
        self.allowed = allowed

    def definition(self):
        worker = worker_saved_text_enabled(self.turn)
        return saved_text_tool_definition(
            self.read, numbered=saved_numbered_reads_enabled(self.turn.coding_rolling_policy),
            batches=(worker_saved_batch_reads_enabled(self.turn) or saved_batch_reads_enabled(self.turn.coding_rolling_policy)),
            file_feedback=(file_feedback_policy(self.turn.opened) is not None
                           or serving_file_feedback_enabled(self.turn)),
            searchable=saved_text_matches_enabled(self.turn), worker=worker, grep=saved_grep_reads_enabled(self.turn),
            batch_pages=saved_batch_pages_enabled(self.turn), partial_batches=partial_saved_batches_enabled(self.turn),
            batch_bytes=saved_batch_bytes_enabled(self.turn),
            address_hints=_saved_text_address_hints(self.turn),
            numbered_lines=_reopens_saved_numbered_lines(self.turn),
        )

    def continuation_cue(self, cut, limit):
        header = ("Archived file results remain available. If the task needs missing evidence from an archived "
                  "read, call read_saved_text with its ref before answering. Use match where the tool supports it. "
                  "File names in the list are source labels.")
        already_quoted = {}
        if _coalesces_saved_text_pages(self.turn):
            already_quoted = quoted_saved_pages(self.turn, cut)
            header = ("Archived file results remain available. Use complete archived pages already returned by "
                      "read_saved_text. quoted_page names a complete handoff row. Open a ref only for missing "
                      "evidence. Use match for a missing literal, or continue from next_offset or next_line.")
        size = len(header.encode())
        if size >= limit:
            return ""
        rows = [header]
        address_hints = _saved_text_address_hints(self.turn)
        for item in reversed(cut["saved_text_reads"]):
            execution = _verified_result(self.turn, item["step"], item["call_id"])
            if execution is None or not self.allowed(execution["tool_name"], None):
                continue
            name = execution["tool_name"]
            row = {"ref": item["ref"], "from": name}
            if name == "read_file_ranges" and saved_batch_pages_enabled(self.turn):
                ranges = [{"batch_index": index, "path": path}
                          | (_numbered_address(proof["read_again"]) if address_hints else {})
                          for index, (path, proof) in _verified_batch_pages(self.turn, execution).items()
                          if self.allowed(name, path)]
                if not ranges:
                    continue
                if len(ranges) < len(execution["result"]["results"]):
                    if not partial_saved_batches_enabled(self.turn):
                        continue
                    row["indexed_only"] = True
                row["ranges"] = ranges
            else:
                paths = _source_paths(self.turn, execution)
                if not paths or not all(self.allowed(name, path) for path in paths):
                    continue
                row["paths"] = paths
                if (address_hints and name == "read_file_lines"
                        and (worker_saved_text_enabled(self.turn) or _reopens_saved_numbered_lines(self.turn))
                        and (proof := numbered_page_handoff(execution["result"]))):
                    row.update(_numbered_address(proof["read_again"]))
            if not row.get("indexed_only") and (quoted := already_quoted.get(item["receipt"])):
                row["quoted_page"] = quoted
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            length = len(line.encode()) + 1
            if address_hints and size + length > limit:
                row.pop("lines", None)
                for item_range in row.get("ranges", ()):
                    item_range.pop("lines", None)
                line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                length = len(line.encode()) + 1
            if size + length <= limit:
                size += length
                rows.append(line)
        return "\n".join(rows) if len(rows) > 1 else ""

    async def read(self, ref: str, offset: int = 0, limit: int = 1024, match: str | None = None,
                   line: int | None = None, batch_index: int | None = None, batch_byte_offset: int | None = None):
        found = _saved_text_source(self.turn, ref)
        if found is None:
            raise ValueError("Saved text selector is unavailable")
        entry, execution, origin = found
        if not self.allowed(execution["tool_name"], None):
            raise ValueError("Saved text selector is unavailable")
        name = execution["tool_name"]
        sources = _read_source_paths(self.turn, execution, batch_index)
        worker = worker_saved_text_enabled(self.turn)

        def page(withheld=frozenset()):
            try:
                return _text_page(execution, entry, offset, limit, match=match, line=line, worker=worker,
                                  searchable=saved_text_matches_enabled(self.turn),
                                  batch_index=batch_index, batch_pages=saved_batch_pages_enabled(self.turn),
                                  batch_byte_offset=batch_byte_offset, batch_bytes=saved_batch_bytes_enabled(self.turn),
                                  withheld_search_ranks=withheld,
                                  match_source_pages=_match_source_pages(self.turn, execution, match, batch_index),
                                  numbered_lines=_reopens_saved_numbered_lines(self.turn))
            except _SavedTextAddressError as exc:
                if not _saved_text_address_hints(self.turn):
                    raise
                return {"error": str(exc), "error_code": "invalid_args"}

        if spans := execution.get("search_index_spans"):
            def withheld_paths():
                return {source for source in sources if not self.allowed(name, source)}

            before = await asyncio.to_thread(withheld_paths)
            after = await asyncio.to_thread(withheld_paths)
            if not self.allowed(name, None) or _saved_text_source(self.turn, ref) != found:
                raise ValueError("Saved text access was withdrawn")
            withheld = before | after
            return page(frozenset(rank for rank, path, _, _ in spans if path in withheld))

        def allowed():
            return all(self.allowed(name, source) for source in sources)

        if not sources or not await asyncio.to_thread(allowed):
            raise ValueError("Saved text access was withdrawn")
        result = page()
        if not await asyncio.to_thread(allowed) or _saved_text_source(self.turn, ref) != (entry, execution, origin):
            raise ValueError("Saved text access was withdrawn")
        return result
