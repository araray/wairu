"""Redirect one decision when every proposed numbered read is already current."""

from __future__ import annotations

import hashlib
import os
import stat

from wairu.plugins.line_reader import complete_numbered_rows
from wairu.plugins.patch_files import MAX_FILES, PATCH_FILES
from wairu.plugins.text_edits import canonical_file_revision
from wairu.plugins.workspace import open_canonical_file
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_edit_evidence import _affected_images
from wairu.sessions.swarm_required_paths import pending_reserved_edit_paths
from wairu.sessions.swarm_revision_context import _REVISION, _read_pages, _relative_path
from wairu.sessions.swarm_worktrees import WORKTREE_EDITS, WORKTREE_SEARCHES
from wairu.sessions.tool_outcomes import EDIT_ANCHOR_MISMATCH

DIRECTIVE = (
    "All proposed numbered reads match saved pages at the current file revisions. "
    "Use the supplied excerpts for the next edit or answer. Read a different range for missing evidence. "
    "To explicitly refresh the same page, you may repeat the request once in this correction."
)
READERS = frozenset({"read_file_lines", "read_file_ranges"})
NUMBERED_MATCHING = "numbered_v1"
EDIT_ANCHOR_SOURCE = "darwin_anchor_source"
_PAGE_DEFAULTS = {"offset": 1, "limit": 500, "column_offset": 0, "max_chars": 0, "tail_lines": 0}
_OTHER_ARGUMENTS = frozenset({"path", "expected_revision", "anchor", "symbol", "before", "after"})


def read_redirect_rejection(detail=DIRECTIVE):
    from llmcore.agents.cognitive.hosted_replay import HostedProposalRejection

    try:
        return HostedProposalRejection(status="redundant_read", detail=detail)
    except ValueError:
        return None


def _requests(call):
    from wairu.plugins.builtin.files import READ_FILE_RANGES_LIMIT

    name, arguments = call["name"], call["arguments"]
    values = (arguments,) if name == "read_file_lines" else arguments.get("ranges")
    if not isinstance(values, (list, tuple)) or not values:
        return ()
    if len(values) > READ_FILE_RANGES_LIMIT:
        return ()
    if any(not isinstance(value, dict) or not isinstance(value.get("path"), str)
           or value.keys() - _PAGE_DEFAULTS.keys() - _OTHER_ARGUMENTS
           or any(value.get(key) for key in ("anchor", "symbol", "before", "after")) for value in values):
        return ()
    return tuple(values)


def _equivalent_reads(receipts):
    return receipts.worker.engine["read_redirect"].get("matching") == NUMBERED_MATCHING


def _request_key(checkout, arguments, equivalent):
    if not equivalent:
        return contract_digest({key: value for key, value in arguments.items() if key != "expected_revision"})
    path = _relative_path(checkout, arguments["path"])
    coordinates = {key: arguments.get(key, default) for key, default in _PAGE_DEFAULTS.items()}
    if not path or any(type(value) is not int or value < 0 for value in coordinates.values()):
        return None
    return contract_digest({"path": path, **coordinates})


def unapplied_anchor_rejection(receipts, step, call, *, saved=None):
    if call["name"] not in WORKTREE_EDITS and call["name"] != PATCH_FILES:
        return False
    key = receipts.call_key(step, call["id"])
    if saved is None:
        saved = receipts.results.get(key, {})
    result = saved.get("result", {})
    return (
        saved.get("executed") is False and saved.get("pending") is None
        and result.get("tool_name") == call["name"] and result.get("success") is False
        and result.get("error_code") == EDIT_ANCHOR_MISMATCH
        and key not in receipts.approvals and key not in receipts.requests and key not in receipts.effects
    )


def valid_edit_anchor_source(receipts, step, saved):
    policy = (receipts.worker.engine or {}).get("edit_correction_evidence", {})
    calls = receipts.steps.get(step, {}).get("calls", ())
    if not policy.get("anchor_windows") or len(calls) != 1:
        return False
    [call] = calls
    result = saved["result"]
    if result.get("call_id") != call["id"] or not unapplied_anchor_rejection(receipts, step, call, saved=saved):
        return False
    source = result[EDIT_ANCHOR_SOURCE]
    if not isinstance(source, dict) or source.keys() != {"path", "revision", "lines"}:
        return False
    checkout = receipts.worker.checkout
    path = source["path"]
    revision = source["revision"]
    lines = source["lines"]
    if (not checkout or not path or _relative_path(checkout, path) != path or not checkout.owns(checkout.root / path)
            or not isinstance(revision, str) or not _REVISION.fullmatch(revision)
            or not isinstance(lines, list) or not 1 <= len(lines) <= MAX_FILES
            or any(type(line) is not int or line < 1 for line in lines) or lines != sorted(set(lines))):
        return False
    arguments = call["arguments"]
    files = arguments.get("files") if call["name"] == PATCH_FILES else [arguments]
    target = checkout.root / path
    return isinstance(files, list) and any(
        (relative := _relative_path(checkout, file.get("path"))) is not None
        and checkout.root / relative == target
        and ((expected := file.get("expected_revision")) in (None, "")
             or (isinstance(expected, str) and canonical_file_revision(expected) == revision))
        for file in files if isinstance(file, dict)
    )


def _settled_edit_targets(receipts, ordinal, call, *, keep_unapplied=False):
    """Return known changed paths, or None when the effect scope is uncertain."""
    tool = call["name"]
    if tool not in WORKTREE_EDITS and tool != PATCH_FILES:
        return None
    key = receipts.call_key(ordinal, call["id"])
    saved = receipts.results.get(key, {})
    result = saved.get("result", {})
    if saved.get("pending") is not None or result.get("tool_name") != tool:
        return None
    effect = receipts.effects.get(key)
    if (key not in receipts.effects and key not in receipts.requests
            and saved.get("executed") is False and result.get("success") is False):
        if key not in receipts.approvals and (keep_unapplied or result.get("error_code") == EDIT_ANCHOR_MISMATCH):
            return set()
        approval = receipts.approvals.get(key, {})
        if keep_unapplied and approval.get("approved") is False and "source" not in approval:
            return set()
    payload = result.get("result")
    if (saved.get("executed") is not True or result.get("success") is not True or not isinstance(payload, dict)
            or payload.get("error") or (tool == PATCH_FILES and payload.get("status") != "applied")):
        return None
    images = list(_affected_images(tool, (effect or {}).get("proof") or {}, payload))
    checkout = receipts.worker.checkout
    if not images or any(not observed or not checkout.owns(checkout.root / image["path"])
                         for image, observed in images):
        return None
    return {_relative_path(checkout, image["path"]) for image, _ in images}


def _saved_pages(receipts, step, equivalent, *, for_edit=False, keep_unapplied=False):
    pages = {}
    checkout = receipts.worker.checkout
    binding = receipts.worker.engine or {}
    retain = for_edit or binding.get("retain_numbered_reads_after_edit")
    retain_reused_reads = retain or binding.get("max_fully_reused_read_batches")
    for ordinal, model in receipts.steps.items():
        if ordinal >= step:
            break
        for call in model["calls"]:
            tool = call["name"]
            if tool in WORKTREE_SEARCHES:
                continue
            if tool not in READERS:
                targets = _settled_edit_targets(receipts, ordinal, call, keep_unapplied=keep_unapplied) if retain else None
                if targets is None:
                    pages.clear()
                elif targets:
                    pages = {key: saved for key, saved in pages.items()
                             if _relative_path(checkout, saved[1]["path"]) not in targets}
                continue
            result_key = receipts.call_key(ordinal, call["id"])
            settled = receipts.results.get(result_key, {})
            result = settled.get("result", {})
            payload = result.get("result")
            if retain_reused_reads and settled.get("darwin_reused_read") and result.get("success") is True:
                continue
            if (settled.get("executed") is not True or result.get("success") is not True
                    or not isinstance(payload, dict)):
                pages.clear()
                continue
            observed = _read_pages(tool, result, payload)
            if for_edit:
                for index, page in enumerate(observed):
                    if complete_numbered_rows(page) is not None:
                        reference = receipts.result_sequences[result_key], index
                        pages[tool, reference] = reference, page
                continue
            requests = _requests(call)
            if len(requests) != len(observed):
                continue
            for index, (request, page) in enumerate(zip(requests, observed, strict=True)):
                selector = _request_key(checkout, request, equivalent)
                if selector is None:
                    continue
                key = tool, selector
                revision = page.get("revision")
                if (page.get("error") or not isinstance(revision, str) or not _REVISION.fullmatch(revision)
                        or not _relative_path(checkout, page.get("path"))):
                    pages.pop(key, None)
                else:
                    pages[key] = ((receipts.result_sequences[result_key], index), page)
    return pages


def _unchanged(checkout, request, page, roots, max_bytes, checked, *, write=False):
    try:
        path = checkout.resolve(request["path"], roots, write=write)
        if str(path) != page["path"]:
            return False
        if path not in checked:
            with open_canonical_file(path) as source:
                before = os.fstat(source.fileno())
                if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= max_bytes:
                    return False
                raw = source.read(before.st_size + 1)
                after = os.fstat(source.fileno())
            current = path.stat(follow_symlinks=False)
            version = before.st_size, before.st_mtime_ns, before.st_ctime_ns
            if (len(raw) != before.st_size or version != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)
                    or version != (current.st_size, current.st_mtime_ns, current.st_ctime_ns)
                    or not os.path.samestat(before, current)):
                return False
            checked[path] = "sha256:" + hashlib.sha256(raw).hexdigest()
        return checked[path] == page["revision"]
    except (OSError, RuntimeError, ValueError):
        return False


def find_read_redirect(receipts, step, calls, readers, max_bytes):
    """Match the entire group or leave it to the ordinary native dispatcher."""
    if not calls or not all(call["name"] in readers for call in calls):
        return None
    equivalent = _equivalent_reads(receipts)
    saved = _saved_pages(receipts, step, equivalent)
    references = []
    checked = {}
    checkout = receipts.worker.checkout
    for call in calls:
        tool = call["name"]
        requests = _requests(call)
        if not requests:
            return None
        for request in requests:
            selector = _request_key(checkout, request, equivalent)
            repeat = saved.get((tool, selector))
            if repeat is None and equivalent:
                alternate = "read_file_ranges" if tool == "read_file_lines" else "read_file_lines"
                other = saved.get((alternate, selector))
                if other and not other[1]["truncated"]:
                    repeat = other
            if repeat is None:
                return None
            reference, page = repeat
            if request.get("expected_revision") not in ("", None, page["revision"]) or not _unchanged(
                checkout, request, page, readers[tool], max_bytes, checked,
            ):
                return None
            if reference not in references:
                references.append(reference)
    return [list(reference) for reference in references]


def _covered_page(checkout, request, page):
    start, limit = request.get("offset", 1), request.get("limit", 500)
    if (
        type(start) is not int or start < 1 or type(limit) is not int or limit < 1
        or request.get("column_offset", 0) or request.get("tail_lines", 0)
        or page.get("column_offset") or page.get("tail_lines")
        or _relative_path(checkout, request["path"]) != _relative_path(checkout, page["path"])
        or request.get("expected_revision") not in ("", None, page["revision"])
    ):
        return None
    first = start - page["offset"]
    stop = first + min(limit, page["total_lines"] - start + 1)
    full_rows = len(page["lines"])
    if page["truncated"]:
        full_rows = min(full_rows, page["next_read"]["offset"] - page["offset"])
    if not 0 <= first < stop <= full_rows:
        return None
    return {
        "path": page["path"], "revision": page["revision"], "offset": start, "limit": limit,
        "total_lines": page["total_lines"], "lines": page["lines"][first:stop], "truncated": False,
    }


def _page_within_limit(call, request, page, read_limit):
    from wairu.plugins.builtin.files import _RANGE_CHAR_LIMIT

    default_cap = _RANGE_CHAR_LIMIT if call["name"] == "read_file_ranges" else 0
    requested = request.get("max_chars", default_cap)
    if type(requested) is not int or requested < 0:
        return False
    budget = min(requested, read_limit) if requested else read_limit
    return sum(map(len, page["lines"])) <= budget


def find_mixed_read_reuse(receipts, step, calls, readers, max_bytes, *, allow_full_batch=False):
    """Pin current numbered evidence for complete calls within a native batch."""
    if len(calls) < 2 or any(call["name"] not in readers for call in calls):
        return {}
    saved = sorted(_saved_pages(receipts, step, True).values(), key=lambda item: item[0], reverse=True)
    checked = {}
    leases = {}
    checkout = receipts.worker.checkout
    for call in calls:
        reader = readers[call["name"]]
        requests = _requests(call)
        references = []
        for request in requests:
            for ref, previous in saved:
                page = _covered_page(checkout, request, previous)
                if (
                    page is not None and _page_within_limit(call, request, page, reader.max_read_size)
                    and _unchanged(checkout, request, page, reader.allowed_dirs, max_bytes, checked)
                ):
                    references.append(list(ref))
                    break
        if references and len(references) == len(requests):
            leases[call["id"]] = references
    return leases if allow_full_batch or len(leases) < len(calls) else {}


def reused_numbered_pages(receipts, step, call, references):
    """Rebuild the exact slices using only previously settled read receipts."""
    requests = _requests(call) if call["name"] in READERS else ()
    if (
        not isinstance(references, list) or not requests or len(references) != len(requests)
        or any(not isinstance(ref, list) or len(ref) != 2
               or any(type(value) is not int or value < 0 for value in ref) for ref in references)
    ):
        raise ValueError("Invalid references for a reused Darwin read")
    saved = dict(_saved_pages(receipts, step, True).values())
    pages = []
    for request, ref in zip(requests, references, strict=True):
        previous = saved.get(tuple(ref))
        page = _covered_page(receipts.worker.checkout, request, previous) if previous else None
        if page is None:
            raise ValueError("Reused Darwin read is not covered by the saved source")
        pages.append(page)
    return pages


def reused_pages_current(receipts, call, pages, reader, max_bytes):
    if reader is None:
        return False
    checked = {}
    return all(
        _page_within_limit(call, request, page, reader.max_read_size)
        and _unchanged(receipts.worker.checkout, request, page, reader.allowed_dirs, max_bytes, checked)
        for request, page in zip(_requests(call), pages, strict=True)
    )


def redirect_pages(receipts, step, references, limit):
    """Derive the original bounded excerpts from journal receipts during replay."""
    if (not isinstance(references, list) or not references
            or any(not isinstance(ref, list) or len(ref) != 2
                   or any(type(value) is not int or value < 0 for value in ref) for ref in references)
            or len({tuple(ref) for ref in references}) != len(references)):
        raise ValueError("Invalid Darwin redirected read references")
    saved = dict(_saved_pages(receipts, step, _equivalent_reads(receipts)).values())
    result = []
    remaining = limit
    for ordinal, reference in enumerate(references):
        page = saved.get(tuple(reference))
        if page is None:
            raise ValueError("Darwin redirected read has no matching active page")
        text = "\n".join(page["lines"])
        size = min(len(text), remaining // (len(references) - ordinal))
        remaining -= size
        result.append({
            "receipt": reference[0], "range": reference[1], "revision": page["revision"],
            "path": _relative_path(receipts.worker.checkout, page["path"]),
            "offset": page["offset"], "column_offset": page.get("column_offset", 0),
            "excerpt": text[:size], "excerpt_clipped": size < len(text) or page["truncated"],
        })
    return result


def edit_correction_page(receipts, step, policy, *, verify_now=False, scoped=False):
    """Reuse one complete, owned numbered page on a reserved edit decision."""
    rejected = receipts.steps.get(step - 1, {}).get("darwin_reply", {}).get("proposal_rejection") or {}
    if not policy or (not scoped and not rejected.get("allowed_tools")):
        return None
    checkout = receipts.worker.checkout
    candidates = sorted(_saved_pages(receipts, step, True).values(), key=lambda item: item[0], reverse=True)
    for (sequence, index), page in candidates:
        lines = page["lines"]
        if not lines or page["truncated"] or page.get("column_offset", 0):
            continue
        if len("\n".join(lines)) > policy["excerpt_chars"]:
            continue
        path = _relative_path(checkout, page["path"])
        if not checkout.owns(checkout.root / path):
            continue
        if verify_now and not _unchanged(
            checkout, {"path": path}, page, [str(checkout.root)], policy["probe_bytes"], {}, write=True,
        ):
            return None
        return {
            "receipt": sequence, "range": index, "path": path, "revision": page["revision"],
            "first_line": page["offset"], "lines": lines,
        }
    return None


def _edit_window_candidates(receipts, step, policy, scoped):
    rejected = receipts.steps.get(step - 1, {}).get("darwin_reply", {}).get("proposal_rejection") or {}
    if not scoped and not rejected.get("allowed_tools"):
        return {}
    checkout = receipts.worker.checkout
    pending = pending_reserved_edit_paths(receipts)
    required = pending if pending is not None else checkout.required_edit_paths
    candidates = {}
    saved = _saved_pages(receipts, step, True, for_edit=True, keep_unapplied=policy.get("keep_unapplied", False))
    for (tool, _), (reference, page) in sorted(saved.items(), key=lambda item: item[1][0], reverse=True):
        path = _relative_path(checkout, page.get("path"))
        if not path or not checkout.owns(checkout.root / path) or (required and path not in required):
            continue
        if rows := complete_numbered_rows(page):
            first, lines = rows
            candidates[reference] = (tool, page, {
                "receipt": reference[0], "range": reference[1], "path": path, "revision": page["revision"],
                "first_line": first, "lines": lines,
            })
    if required:
        order = {path: index for index, path in enumerate(required)}
        return dict(sorted(candidates.items(), key=lambda item: order[item[1][2]["path"]]))
    return candidates


def _current_edit_window(receipts, candidate, policy, readers, checked):
    tool, page, source = candidate
    return tool in readers and _unchanged(
        receipts.worker.checkout, {"path": source["path"]}, page, readers[tool], policy["probe_bytes"], checked, write=True,
    )


def _edit_anchor_source(receipts, step, policy):
    if not policy.get("anchor_windows"):
        return None
    for prior in range(step - 1, -1, -1):
        phase = receipts.steps.get(prior, {})
        calls = phase.get("calls", ())
        if calls:
            if len(calls) != 1:
                break
            saved = receipts.results.get(receipts.call_key(prior, calls[0]["id"]), {})
            if EDIT_ANCHOR_SOURCE in saved.get("result", {}) and valid_edit_anchor_source(receipts, prior, saved):
                return saved["result"][EDIT_ANCHOR_SOURCE]
            break
        if (phase.get("darwin_input", {}).get("operation") not in {"cognitive.reflect", "cognitive.plan"}
                and not phase.get("darwin_reply", {}).get("proposal_rejection")):
            break
    return None


def _anchor_pages(receipts, policy, readers, checked, candidates, anchor):
    pages = [candidate for candidate in candidates.values()
             if candidate[2]["path"] == anchor["path"] and candidate[2]["revision"] == anchor["revision"]]
    matching = {}
    for line in anchor["lines"]:
        for candidate in pages:
            source = candidate[2]
            offset = line - source["first_line"]
            if 0 <= offset < len(source["lines"]) and _current_edit_window(receipts, candidate, policy, readers, checked):
                matching[line] = source
                break
    return matching


def _anchor_windows(pages, budget, limit):
    # Reserve the center rows first, then share remaining characters on context.
    centers = []
    for line, source in pages.items():
        size = len(source["lines"][line - source["first_line"]])
        if size <= budget:
            centers.append((line, source))
            budget -= size
            if len(centers) == limit:
                break
    windows = []
    for index, (line, source) in enumerate(centers):
        first, rows = source["first_line"], source["lines"]
        center = line - first
        start, stop = center, center + 1
        left = max(0, (centers[index - 1][0] + line) // 2 + 1 - first) if index else 0
        right = min(len(rows), (line + centers[index + 1][0]) // 2 + 1 - first) if index + 1 < len(centers) else len(rows)
        available = budget // (len(centers) - index)
        while True:
            before = len(rows[start - 1]) + 1 if start > left else available + 1
            after = len(rows[stop]) + 1 if stop < right else available + 1
            if before <= available and (center - start <= stop - center - 1 or after > available):
                start -= 1
                available -= before
                budget -= before
            elif after <= available:
                stop += 1
                available -= after
                budget -= after
            else:
                break
        windows.append({**source, "first_line": first + start, "lines": rows[start:stop]})
    return windows


def edit_correction_windows(receipts, step, policy, readers, *, scoped=False):
    """Share the excerpt allowance across current owned paths, retaining whole rows."""
    candidates = _edit_window_candidates(receipts, step, policy, scoped)
    selected, checked = {}, {}
    remaining = policy["excerpt_chars"]
    anchor = _edit_anchor_source(receipts, step, policy)
    anchored = _anchor_pages(receipts, policy, readers, checked, candidates, anchor) if anchor else {}
    if anchored:
        selected[anchor["path"]] = next(iter(anchored.values()))
    for candidate in candidates.values():
        if len(selected) == policy["max_paths"]:
            break
        source = candidate[2]
        if (source["path"] not in selected and any(len(row) <= remaining for row in source["lines"])
                and _current_edit_window(receipts, candidate, policy, readers, checked)):
            selected[source["path"]] = source
    windows = []
    for index, source in enumerate(selected.values()):
        share = remaining // (len(selected) - index)
        if anchored and source["path"] == anchor["path"]:
            focused = _anchor_windows(anchored, share, policy["anchor_windows"])
            if focused:
                windows.extend(focused)
                remaining -= sum(len("\n".join(window["lines"])) for window in focused)
                continue
        start = next((offset for offset, row in enumerate(source["lines"]) if len(row) <= share), None)
        if start is None:
            continue
        lines, used = [], 0
        for row in source["lines"][start:]:
            size = len(row) + bool(lines)
            if used + size > share:
                break
            lines.append(row)
            used += size
        windows.append({**source, "first_line": source["first_line"] + start, "lines": lines})
        remaining -= used
    return windows or None


def restore_edit_correction_windows(receipts, step, policy, record, *, scoped=False, readers=None):
    """Rebuild the sealed row slices, optionally rechecking every file before resend."""
    references = record.get("windows") if isinstance(record, dict) else None
    anchor = _edit_anchor_source(receipts, step, policy)
    extra_windows = policy["anchor_windows"] - 1 if anchor else 0
    if not isinstance(references, list) or not 1 <= len(references) <= policy["max_paths"] + extra_windows:
        raise ValueError("Invalid Darwin edit correction windows")
    candidates = _edit_window_candidates(receipts, step, policy, scoped)
    windows, paths, checked = [], {}, {}
    remaining = policy["excerpt_chars"]
    for reference in references:
        if (not isinstance(reference, dict) or reference.keys() != {"receipt", "range", "first_line", "rows"}
                or any(type(value) is not int or value < 0 for value in reference.values())):
            raise ValueError("Invalid references for a Darwin edit correction window")
        candidate = candidates.get((reference["receipt"], reference["range"]))
        if candidate is None:
            raise ValueError("The Darwin edit correction window has no matching saved page")
        source = candidate[2]
        path = source["path"]
        count = reference["rows"]
        start = reference["first_line"] - source["first_line"]
        if count < 1 or not 0 <= start < start + count <= len(source["lines"]):
            raise ValueError("The Darwin edit correction window exceeds its numbered page")
        lines = source["lines"][start:start + count]
        remaining -= len("\n".join(lines))
        if remaining < 0:
            raise ValueError("The Darwin edit correction windows exceed their recorded budget")
        if readers is not None and not _current_edit_window(receipts, candidate, policy, readers, checked):
            raise ValueError(f"The saved edit correction source changed or lost reader access: {path}")
        window = {**source, "first_line": reference["first_line"], "lines": lines}
        windows.append(window)
        paths.setdefault(path, []).append(window)
    if len(paths) > policy["max_paths"]:
        raise ValueError("The Darwin edit correction windows exceed their recorded path limit")
    for path, related in paths.items():
        if len(related) == 1:
            continue
        if not anchor or path != anchor["path"] or len(related) > policy["anchor_windows"]:
            raise ValueError("Repeated Darwin edit correction windows require a recorded anchor rejection")
        prior_end = 0
        for window in related:
            first = window["first_line"]
            end = first + len(window["lines"])
            if (first < prior_end or window["revision"] != anchor["revision"]
                    or not any(first <= line < end for line in anchor["lines"])):
                raise ValueError("A Darwin edit correction window overlaps or omits its recorded anchor")
            prior_end = end
    return windows
