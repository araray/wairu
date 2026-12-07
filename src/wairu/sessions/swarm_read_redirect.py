"""Redirect one decision when every proposed numbered read is already current."""

from __future__ import annotations

import hashlib
import os
import stat

from wairu.plugins.workspace import open_canonical_file
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_revision_context import _REVISION, _read_pages, _relative_path
from wairu.sessions.swarm_worktrees import WORKTREE_SEARCHES

DIRECTIVE = (
    "All proposed numbered reads match saved pages at the current file revisions. "
    "Use the supplied excerpts for the next edit or answer. Read a different range for missing evidence. "
    "To explicitly refresh the same page, you may repeat the request once in this correction."
)
READERS = frozenset({"read_file_lines", "read_file_ranges"})
NUMBERED_MATCHING = "numbered_v1"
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


def _saved_pages(receipts, step, equivalent):
    pages = {}
    for ordinal, model in receipts.steps.items():
        if ordinal >= step:
            break
        for call in model["calls"]:
            tool = call["name"]
            if tool in WORKTREE_SEARCHES:
                continue
            if tool not in READERS:
                pages.clear()
                continue
            result_key = receipts.call_key(ordinal, call["id"])
            settled = receipts.results.get(result_key, {})
            result = settled.get("result", {})
            payload = result.get("result")
            if (settled.get("executed") is not True or result.get("success") is not True
                    or not isinstance(payload, dict)):
                pages.clear()
                continue
            requests, observed = _requests(call), _read_pages(tool, result, payload)
            if len(requests) != len(observed):
                continue
            for index, (request, page) in enumerate(zip(requests, observed, strict=True)):
                selector = _request_key(receipts.worker.checkout, request, equivalent)
                if selector is None:
                    continue
                key = tool, selector
                revision = page.get("revision")
                if (page.get("error") or not isinstance(revision, str) or not _REVISION.fullmatch(revision)
                        or not _relative_path(receipts.worker.checkout, page.get("path"))):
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
