"""Keep the latest receipt-backed observation per managed path."""

from pathlib import PureWindowsPath
from types import SimpleNamespace

import pytest

from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_edit_evidence import post_edit_evidence, render_edit_evidence
from wairu.sessions.swarm_required_paths import (
    HOSTED_REQUIRED_PATH_PROGRESS,
    pending_reserved_edit_paths,
    worker_progress_paths,
)
from wairu.sessions.swarm_revision_context import render_revision_context, revision_context
from wairu.sessions.swarm_read_redirect import (
    EDIT_ANCHOR_SOURCE,
    NUMBERED_MATCHING,
    edit_correction_windows,
    find_mixed_read_reuse,
    find_read_redirect,
    redirect_pages,
    reused_numbered_pages,
    reused_pages_current,
    restore_edit_correction_windows,
    valid_edit_anchor_source,
)
from wairu.sessions.swarm_worktrees import WorkerCheckout


def test_edit_correction_windows_reuse_complete_rows_for_pending_files(tmp_path):
    data = {"first.txt": "x" * 100 + "\nfirst=old\nfirst=complete\n",
            "second.txt": "second=old\nsecond=ready\n", "finished.txt": "finished=yes\n"}
    checkout = WorkerCheckout(SimpleNamespace(check_worker_checkout=lambda _: None), {
        "path": str(tmp_path), "owned_paths": list(data),
    }, required_edit_paths=tuple(data))
    engine = {"apply_edit_tool_reserve": True, "reserve_until_required_paths_edited": True}
    turn = SimpleNamespace(
        worker=SimpleNamespace(checkout=checkout, engine=engine), steps={0: {"calls": []}},
        results={}, result_sequences={}, approvals={}, effects={}, requests={}, call_key=lambda step, call: (step, call),
        prior_required_edit_images=(({"path": str(tmp_path / "finished.txt"), "before": "absent",
                                      "after": byte_revision(data["finished.txt"].encode())}, ("prior", 1), 13),),
    )
    for index, (name, source) in enumerate(data.items(), 1):
        path = tmp_path / name
        path.write_text(source)
        lines = [f"{number}|{line}" for number, line in enumerate(source.splitlines(), 1)]
        revision = byte_revision(source.encode())
        page = {"path": str(path), "revision": revision, "offset": 1, "limit": 10,
                "total_lines": len(lines), "lines": lines, "truncated": name == "first.txt"}
        if page["truncated"]:
            page["lines"][-1] = "3|first"
            page["next_read"] = {"path": str(path), "expected_revision": revision,
                                 "offset": 3, "limit": 1, "column_offset": 5}
        arguments = {"path": name, "limit": 10}
        if name == "first.txt":
            arguments["anchor"] = "first=old"
        turn.steps[0]["calls"].append({"id": name, "name": "read_file_lines", "arguments": arguments})
        key = 0, name
        turn.results[key] = {"step": 0, "executed": True, "result": {
            "success": True, "tool_name": "read_file_lines", "result": page, "file_page": True,
        }}
        turn.result_sequences[key] = index

    policy = {"max_paths": 2, "excerpt_chars": 80, "probe_bytes": 1024}
    readers = {"read_file_lines": [str(tmp_path)]}
    assert edit_correction_windows(turn, 1, policy, readers) is None
    packet = edit_correction_windows(turn, 1, policy, readers, scoped=True)
    assert [(window["path"], window["first_line"], window["lines"]) for window in packet] == [
        ("first.txt", 2, ["2|first=old"]), ("second.txt", 1, ["1|second=old", "2|second=ready"]),
    ]
    record = {"windows": [{"receipt": source["receipt"], "range": source["range"],
                            "first_line": source["first_line"], "rows": len(source["lines"])} for source in packet]}
    assert restore_edit_correction_windows(turn, 1, policy, record, scoped=True, readers=readers) == packet
    (tmp_path / "first.txt").write_text("changed outside the worker\n")
    assert restore_edit_correction_windows(turn, 1, policy, record, scoped=True) == packet
    with pytest.raises(ValueError, match="source changed or lost reader access"):
        restore_edit_correction_windows(turn, 1, policy, record, scoped=True, readers=readers)
    [remaining] = edit_correction_windows(turn, 1, policy, readers, scoped=True)
    assert remaining == packet[1]
    with pytest.raises(ValueError, match="source changed or lost reader access"):
        restore_edit_correction_windows(turn, 1, policy, record, scoped=True, readers={})
    record["windows"][0]["rows"] = 2
    with pytest.raises(ValueError, match="exceeds its numbered page"):
        restore_edit_correction_windows(turn, 1, policy, record, scoped=True)

    (tmp_path / "first.txt").write_text(data["first.txt"])
    turn.steps[1] = {"calls": [{"id": "rejected", "name": "patch_file", "arguments": {"path": "first.txt"}}]}
    key = 1, "rejected"
    turn.results[key] = {"step": 1, "executed": False, "pending": None,
                         "result": {"tool_name": "patch_file", "success": False, "error_code": "denied"}}
    turn.result_sequences[key] = 4
    turn.approvals[key] = {"approved": False}
    assert edit_correction_windows(turn, 2, policy, readers, scoped=True) is None
    policy["keep_unapplied"] = True
    assert edit_correction_windows(turn, 2, policy, readers, scoped=True) == packet
    turn.requests[key] = {"review": True}
    assert edit_correction_windows(turn, 2, policy, readers, scoped=True) is None


def test_edit_correction_preserves_disjoint_anchor_windows_and_the_sibling_share(tmp_path):
    sources = {"target.txt": "".join(f"row-{line:02d}: original text\n" for line in range(1, 31)),
               "sibling.txt": "state=pending\n"}
    checkout = WorkerCheckout(SimpleNamespace(check_worker_checkout=lambda _: None), {
        "path": str(tmp_path), "owned_paths": list(sources),
    }, required_edit_paths=tuple(sources))
    policy = {"max_paths": 2, "anchor_windows": 2, "excerpt_chars": 160, "probe_bytes": 4096}
    turn = SimpleNamespace(worker=SimpleNamespace(checkout=checkout, engine={"edit_correction_evidence": policy}),
                           steps={0: {"calls": []}}, results={}, result_sequences={}, approvals={}, effects={},
                           requests={}, call_key=lambda step, call: (step, call))
    for sequence, (name, text) in enumerate(sources.items(), 3):
        (tmp_path / name).write_text(text)
        lines = [f"{line}|{value}" for line, value in enumerate(text.splitlines(), 1)]
        turn.steps[0]["calls"].append({"id": name, "name": "read_file_lines", "arguments": {"path": name}})
        turn.results[0, name] = {"executed": True, "result": {"success": True, "file_page": True, "result": {
            "path": str(tmp_path / name), "revision": byte_revision(text.encode()), "lines": lines,
            "offset": 1, "limit": 30, "total_lines": len(lines), "truncated": False,
        }}}
        turn.result_sequences[0, name] = sequence
    revision = byte_revision(sources["target.txt"].encode())
    turn.steps[1] = {"calls": [{"id": "rejected", "name": "patch_file", "arguments": {"path": "target.txt",
                                                                                  "expected_revision": revision}}]}
    saved = {"executed": False, "pending": None, "result": {
        "tool_name": "patch_file", "call_id": "rejected", "success": False, "error_code": "edit_anchor_mismatch",
        EDIT_ANCHOR_SOURCE: {"path": "target.txt", "revision": revision, "lines": [12, 27]},
    }}
    turn.results[1, "rejected"] = saved
    turn.steps[2] = {"calls": [], "darwin_input": {"operation": "cognitive.reflect"}}
    turn.steps[3] = {"calls": [], "darwin_input": {"operation": "cognitive.plan"}}
    readers = {"read_file_lines": [str(tmp_path)]}
    assert valid_edit_anchor_source(turn, 1, saved)
    packet = edit_correction_windows(turn, 4, policy, readers, scoped=True)
    assert [window["path"] for window in packet] == ["target.txt", "target.txt", "sibling.txt"]
    assert any(row.startswith("12|") for row in packet[0]["lines"])
    assert any(row.startswith("27|") for row in packet[1]["lines"])
    assert sum(len("\n".join(window["lines"])) for window in packet) <= policy["excerpt_chars"]
    assert [window["path"] for window in edit_correction_windows(turn, 4, {**policy, "max_paths": 1}, readers, scoped=True)] == [
        "target.txt", "target.txt",
    ]
    record = {"windows": [{"receipt": source["receipt"], "range": source["range"],
                           "first_line": source["first_line"], "rows": len(source["lines"])} for source in packet]}
    assert restore_edit_correction_windows(turn, 4, policy, record, scoped=True, readers=readers) == packet
    overlapping = {"windows": [record["windows"][0], record["windows"][0], record["windows"][2]]}
    with pytest.raises(ValueError, match="overlaps or omits"):
        restore_edit_correction_windows(turn, 4, policy, overlapping, scoped=True)

    (tmp_path / "target.txt").write_text("changed\n")
    assert edit_correction_windows(turn, 4, policy, readers, scoped=True) == [packet[2]]
    with pytest.raises(ValueError, match="source changed or lost reader access"):
        restore_edit_correction_windows(turn, 4, policy, record, scoped=True, readers=readers)
    saved["result"][EDIT_ANCHOR_SOURCE]["path"] = "sibling.txt"
    assert not valid_edit_anchor_source(turn, 1, saved)


def test_edit_anchor_source_accepts_windows_paths_with_different_spelling_case():
    root = PureWindowsPath("C:/repo/worker")
    revision = byte_revision(b"line\n")
    checkout = SimpleNamespace(root=root, owns=lambda path: path == root / "App/Source.py")
    call = {"id": "rejected", "name": "patch_file", "arguments": {
        "path": "app/source.py", "expected_revision": revision,
    }}
    receipts = SimpleNamespace(
        worker=SimpleNamespace(checkout=checkout, engine={"edit_correction_evidence": {"anchor_windows": 2}}),
        steps={0: {"calls": [call]}}, call_key=lambda step, call_id: (step, call_id), approvals={}, requests={}, effects={},
    )
    saved = {"executed": False, "pending": None, "result": {
        "tool_name": "patch_file", "call_id": "rejected", "success": False, "error_code": "edit_anchor_mismatch",
        EDIT_ANCHOR_SOURCE: {"path": "App/Source.py", "revision": revision, "lines": [1]},
    }}
    assert valid_edit_anchor_source(receipts, 0, saved)
    call["arguments"]["path"] = "C:/other/worker/App/Source.py"
    assert not valid_edit_anchor_source(receipts, 0, saved)


def test_named_darwin_edit_reserve_follows_net_approved_images(tmp_path):
    checkout = WorkerCheckout(None, {"path": str(tmp_path), "owned_paths": ["app"]},
                              required_edit_paths=("app/first.py", "app/second.py"))
    binding = {"apply_edit_tool_reserve": True, "reserve_until_required_paths_edited": True}
    before, after = byte_revision(b"before\n"), byte_revision(b"after\n")
    first = {"path": str(tmp_path / "app/first.py"), "before": before, "after": after}
    turn = SimpleNamespace(
        worker=SimpleNamespace(checkout=checkout, engine=binding),
        prior_required_edit_images=((first, ("prior", 1), 6),),
        results={}, result_sequences={}, approvals={}, effects={},
    )

    def add_edit(step, image, *, approved=True):
        turn.result_sequences[step] = step + 1
        turn.approvals[step] = {"approved": approved}
        turn.effects[step] = {"proof": image}
        turn.results[step] = {"step": step, "executed": True, "result": {
            "success": True, "tool_name": "patch_file", "result": {"revision": image["after"]},
        }}

    assert pending_reserved_edit_paths(turn) == ["app/second.py"]
    second = {**first, "path": str(tmp_path / "app/second.py")}
    add_edit(0, {**first, "path": str(tmp_path / "app/other.py")})
    add_edit(1, second, approved=False)
    assert pending_reserved_edit_paths(turn) == ["app/second.py"]
    add_edit(2, second)
    add_edit(3, {**first, "before": after, "after": before})
    assert pending_reserved_edit_paths(turn, before=2) == ["app/second.py"]
    assert pending_reserved_edit_paths(turn, before=3) == []
    assert pending_reserved_edit_paths(turn) == ["app/first.py"]
    binding.pop("reserve_until_required_paths_edited")
    assert pending_reserved_edit_paths(turn) is None


def test_existing_darwin_path_policy_keeps_its_original_completion_behavior(tmp_path):
    checkout = WorkerCheckout(None, {"path": str(tmp_path), "owned_paths": ["app"]})
    checkout.required_edit_paths = ("app/source.py", "app/test_source.py")
    worker = SimpleNamespace(checkout=checkout, required_edit_retry_turns=1, engine={"name": "darwin"})

    checkout.required_edit_path_progress = True
    assert worker_progress_paths(worker) == ()
    worker.engine = None
    assert worker_progress_paths(worker) == checkout.required_edit_paths
    worker.engine = {"name": "darwin"}
    checkout.required_edit_path_progress = HOSTED_REQUIRED_PATH_PROGRESS
    assert worker_progress_paths(worker) == checkout.required_edit_paths
    worker.required_edit_retry_turns = 0
    assert worker_progress_paths(worker) == ()


def test_post_edit_evidence_roots_ranges_and_supersession(tmp_path):
    checkout = WorkerCheckout(None, {"path": str(tmp_path), "owned_paths": ["app"]})
    turn = SimpleNamespace(
        worker=SimpleNamespace(checkout=checkout), steps={}, effects={}, results={}, result_sequences={},
        call_key=lambda step, call: (step, call),
    )

    def record(tool, payload, *, proof=None, success=True):
        step = len(turn.steps)
        turn.steps[step] = {"calls": [{"name": tool, "id": "call"}]}
        key = turn.call_key(step, "call")
        turn.results[key] = {"result": {"success": success, "result": payload}}
        turn.result_sequences[key] = step + 10
        if proof:
            turn.effects[key] = {"proof": proof}

    def page(path, revision, whole=True):
        return {
            "path": str(tmp_path / path), "revision": revision, "offset": 1,
            "lines": ["1|internal text", "2|second row"] if whole else ["1|internal text"],
            "total_lines": 2, "truncated": not whole,
        }

    def at(step, limit=8):
        policy = {"max_paths": limit, "guidance": {"text": guidance}} if limit else None
        return post_edit_evidence(turn, step, "cognitive.think", policy)

    guidance = "Test evidence guidance"
    old, new, newer = (byte_revision(data) for data in (b"old", b"new", b"newer"))
    images = [
        {"path": path, "before": old, "after": new, "mode": 0o644}
        for path in ("app/edit.py", "app/other.py", "outside.py")
    ]
    record("patch_files", {"files": [{**image, "state": "after"} for image in images]},
           proof={"patch_files": {"files": images}})
    record("read_file_ranges", {"results": [
        page("app/edit.py", new), page("app/other.py", new, whole=False), page("outside.py", new),
    ]})
    record("read_file_lines", page("app/edit.py", new, whole=False))
    [edit, other] = at(3)["files"]
    assert [edit["path"], other["path"]] == ["app/edit.py", "app/other.py"]
    assert edit["read"]["whole_file"] and edit["read"]["phase"] == 2
    assert other["read"]["truncated"] and not other["read"]["whole_file"]
    assert [value["path"] for value in at(3, 1)["files"]] == ["app/other.py"]
    assert at(3, 0) is None
    assert "internal text" not in render_edit_evidence(guidance, at(3)["files"])
    assert at(3)["content_sha256"] == contract_digest(render_edit_evidence(guidance, at(3)["files"]))

    record("patch_file", {}, success=False)
    assert at(4) == at(3)
    record("read_file_lines", page("app/edit.py", newer))
    assert at(5)["files"] == [other]
    path = str(tmp_path / "app/other.py")
    record("edit_file", {"path": path, "revision": newer}, proof={"path": path, "before": new, "after": newer})
    [latest] = at(6)["files"]
    assert latest["write_phase"] == 6 and latest["revision"] == newer and "read" not in latest
    record("patch_file", {"error": "effect unknown"}, success=False, proof={"path": path, "before": newer, "after": old})
    assert at(7) is None
    assert at(3)["files"] == [edit, other]


def test_revision_context_reuses_exact_range_receipts_and_discards_stale_revisions(tmp_path):
    checkout = WorkerCheckout(None, {"path": str(tmp_path), "owned_paths": ["src"]})
    turn = SimpleNamespace(
        worker=SimpleNamespace(checkout=checkout, draft_check=None), steps={}, effects={}, results={}, result_sequences={},
        call_key=lambda step, call: (step, call),
    )
    old, new = byte_revision(b"old"), byte_revision(b"new")

    def record(tool, path, payload, *, proof=None, error=None):
        offset = len(turn.steps)
        call = {"id": "call", "name": tool, "arguments": {"path": path}}
        turn.steps[offset] = {"calls": [call]}
        key = turn.call_key(offset, call["id"])
        flags = {"file_page": True} if tool == "read_file_lines" else {}
        turn.results[key] = {"executed": error is None, "result": {
            "tool_name": tool, "success": error is None, "result": payload, **flags,
            **({"error_code": error} if error else {}),
        }}
        turn.result_sequences[key] = offset + 20
        if proof:
            turn.effects[key] = {"proof": proof}

    def page(path, payload, *, first=1, revision=old):
        return {
            "path": str(tmp_path / path), "revision": revision, "offset": first,
            "lines": [f"{first}|{payload}"], "truncated": True,
        }

    policy = {"max_paths": 2, "max_ranges": 2}

    def at(offset, **overrides):
        return revision_context(turn, offset, "cognitive.think", {**policy, **overrides})

    path = "src/edit.py"
    record("read_file_lines", path, page(path, "first line"))
    record("read_file_lines", path, page(path, "second line", first=2))
    record("read_file_lines", path, page(path, "first line"))
    assert "repeated_read" not in at(3)
    duplicate = at(3, repeated_read_excerpt_chars=4)["repeated_read"]
    assert (duplicate["previous_receipt"], duplicate["receipt"], duplicate["revision"]) == (20, 22, old)
    assert duplicate["excerpt"] == "1|fi" and duplicate["excerpt_clipped"]
    record("read_file_lines", "README.md", page("README.md", "read only"))
    record("read_file_lines", "../foreign", page("../foreign", "out of scope"))
    first = at(5)
    assert [row["path"] for row in first["files"]] == ["README.md", path]
    public, editable = first["files"]
    assert not public["editable"] and editable["editable"]
    assert [row["receipt"] for row in editable["reads"]] == [21, 22]
    assert [row["first_line"] for row in editable["reads"]] == [2, 1]
    assert editable["reads"][1]["excerpt_sha256"] == contract_digest({"lines": ["1|first line"]})
    assert "first line" not in render_revision_context(first)
    [bounded] = at(5, max_paths=1, max_ranges=1)["files"]
    assert bounded["path"] == path and [row["receipt"] for row in bounded["reads"]] == [22]

    record("patch_file", path, {"path": str(tmp_path / path), "revision": new},
           proof={"path": str(tmp_path / path), "before": old, "after": new})
    changed = at(6)["files"][-1]
    assert changed["revision"] == new and changed["edit_receipt"] == 25 and changed["reads"] == []
    record("read_file_lines", path, page(path, "new source", revision=new))
    assert "repeated_read" not in at(7, repeated_read_excerpt_chars=4)
    record("patch_file", path, None, error="stale_target")
    assert [row["path"] for row in at(8)["files"]] == ["README.md"]
    assert at(5) == first


def test_redirect_leaves_changed_files_and_mixed_native_groups_for_execution(tmp_path):
    path = tmp_path / "edit.py"
    path.write_bytes(b"a=1\n")
    read = {"name": "read_file_lines", "id": "call", "arguments": {"path": "edit.py", "limit": 1}}
    key = 0, "call"
    checkout = WorkerCheckout(SimpleNamespace(check_worker_checkout=lambda _: None), {
        "path": str(tmp_path), "owned_paths": ["edit.py"],
    })
    turn = SimpleNamespace(
        worker=SimpleNamespace(checkout=checkout, engine={"read_redirect": {"matching": NUMBERED_MATCHING}}),
        steps={0: {"calls": [read]}},
        results={key: {"executed": True, "result": {"success": True, "file_page": True, "result": {
            "path": str(path), "revision": byte_revision(b"a=1\n"), "lines": ["1|a=1"], "offset": 1, "truncated": False,
        }}}}, result_sequences={key: 4}, call_key=lambda step, call: (step, call),
    )
    readers = {tool: [str(tmp_path)] for tool in ("read_file_lines", "read_file_ranges")}
    refs = find_read_redirect(turn, 1, [read], readers, 64)
    assert refs == [[4, 0]]
    [page] = redirect_pages(turn, 1, refs, 4)
    assert page["excerpt"] == "1|a=" and page["excerpt_clipped"]
    assert find_read_redirect(turn, 1, [read], readers, 3) is None
    assert find_read_redirect(turn, 1, [read, {"name": "patch_file"}], readers, 64) is None
    wider = {**read, "arguments": {"path": "edit.py", "limit": 2}}
    assert find_read_redirect(turn, 1, [read, wider], readers, 64) is None
    pinned = {**read, "arguments": {**read["arguments"], "expected_revision": byte_revision(b"a=1\n")}}
    assert find_read_redirect(turn, 1, [pinned], readers, 64) == refs
    cross = {"name": "read_file_ranges", "arguments": {"ranges": [{
        "path": str(path), "limit": 1, "offset": 1, "expected_revision": byte_revision(b"a=1\n"),
    }]}}
    assert find_read_redirect(turn, 1, [cross], readers, 64) == refs
    turn.results[key]["result"]["result"]["truncated"] = True
    assert find_read_redirect(turn, 1, [cross], readers, 64) is None
    turn.results[key]["result"]["result"]["truncated"] = False
    stale = {**read, "arguments": {**read["arguments"], "expected_revision": byte_revision(b"a=0\n")}}
    assert find_read_redirect(turn, 1, [stale], readers, 64) is None
    path.write_bytes(b"a=2\n")
    assert find_read_redirect(turn, 1, [read], readers, 64) is None
    assert redirect_pages(turn, 1, refs, 4) == [page]


def test_mixed_read_reuse_checks_file_revision_and_never_reuses_partial_rows(tmp_path):
    path = tmp_path / "source.txt"
    path.write_bytes(b"one\ntwo\nthree\n")
    checkout = WorkerCheckout(SimpleNamespace(check_worker_checkout=lambda _: None), {
        "path": str(tmp_path), "owned_paths": [path.name],
    })
    page = {
        "path": str(path), "revision": byte_revision(path.read_bytes()), "offset": 1, "limit": 3,
        "total_lines": 3, "lines": ["1|one", "2|two", "3|thr"], "truncated": True,
        "next_read": {"offset": 3, "column_offset": 3},
    }
    first = {"name": "read_file_lines", "id": "first", "arguments": {"path": path.name, "limit": 3}}
    turn = SimpleNamespace(
        worker=SimpleNamespace(checkout=checkout, engine={}), steps={0: {"calls": [first]}},
        results={(0, "first"): {"executed": True, "result": {"success": True, "file_page": True, "result": page}}},
        result_sequences={(0, "first"): 4}, call_key=lambda step, call: (step, call),
    )
    reader = SimpleNamespace(allowed_dirs=[str(tmp_path)], max_read_size=256)
    readers = {tool: reader for tool in ("read_file_lines", "read_file_ranges")}
    repeated = {"name": "read_file_ranges", "id": "cached", "arguments": {"ranges": [
        {"path": path.name, "offset": 2, "limit": 1},
        {"path": path.name, "offset": 1, "limit": 1},
    ]}}
    remaining = {"name": "read_file_lines", "id": "fresh", "arguments": {"path": path.name, "offset": 3, "limit": 1}}
    references = find_mixed_read_reuse(turn, 1, [repeated, remaining], readers, 256)
    assert references == {"cached": [[4, 0], [4, 0]]}
    pages = reused_numbered_pages(turn, 1, repeated, references["cached"])
    assert [(page["offset"], page["lines"]) for page in pages] == [(2, ["2|two"]), (1, ["1|one"])]
    assert all(not page["truncated"] and "next_read" not in page for page in pages)
    assert reused_pages_current(turn, repeated, pages, reader, 256)
    assert not reused_pages_current(turn, repeated, pages, reader, 3)
    assert find_mixed_read_reuse(turn, 1, [repeated, remaining], readers, 256, allow_full_batch=True) == references
    covered = {**remaining, "arguments": {"path": path.name, "offset": 2, "limit": 1}}
    assert find_mixed_read_reuse(turn, 1, [repeated, covered], readers, 256) == {}
    assert find_mixed_read_reuse(turn, 1, [repeated, covered], readers, 256, allow_full_batch=True) == {
        **references, "fresh": [[4, 0]],
    }
    reader.max_read_size = 4
    assert not reused_pages_current(turn, repeated, pages, reader, 256)
    reader.max_read_size = 256
    path.write_bytes(b"one\nsix\nthree\n")
    assert not reused_pages_current(turn, repeated, pages, reader, 256)
    assert find_mixed_read_reuse(turn, 1, [repeated, covered], readers, 256, allow_full_batch=True) == {}

def test_numbered_reuse_after_an_edit_keeps_only_confirmed_unmodified_paths(tmp_path):
    names = ("source.txt", "sibling.txt", "fresh.txt")
    for name in names:
        (tmp_path / name).write_text("original\n")
    checkout = WorkerCheckout(SimpleNamespace(check_worker_checkout=lambda _: None), {
        "path": str(tmp_path), "owned_paths": list(names),
    })
    revision = byte_revision(b"original\n")
    read_calls = [{"name": "read_file_lines", "id": name, "arguments": {"path": name, "limit": 1}}
                  for name in names]
    edit = {"name": "patch_files", "id": "edit", "arguments": {"files": []}}
    edit_key = 1, "edit"
    image = {"path": str(tmp_path / names[0]), "before": revision, "after": byte_revision(b"edited\n")}
    turn = SimpleNamespace(
        worker=SimpleNamespace(checkout=checkout, engine={"retain_numbered_reads_after_edit": True}),
        steps={0: {"calls": read_calls[:2]}, 1: {"calls": [edit]}},
        results={(0, name): {"executed": True, "result": {"success": True, "file_page": True, "result": {
            "path": str(tmp_path / name), "revision": revision, "offset": 1, "limit": 1,
            "total_lines": 1, "lines": ["1|original"], "truncated": False,
        }}} for name in names[:2]},
        result_sequences={(0, name): index for index, name in enumerate(names[:2], 4)},
        call_key=lambda step, call: (step, call),
        effects={edit_key: {"proof": {"patch_files": {"files": [image]}}}},
        approvals={}, requests={},
    )
    result = {"tool_name": "patch_files", "success": True,
              "result": {"status": "applied", "files": [{**image, "state": "after"}]}}
    turn.results[edit_key] = {"executed": True, "pending": None, "result": result}
    readers = {"read_file_lines": SimpleNamespace(max_read_size=256, allowed_dirs=[str(tmp_path)])}

    # An earlier revision can reappear on disk. A published patch still retires its path's earlier receipt.
    reusable = find_mixed_read_reuse(turn, 2, read_calls, readers, 256)
    assert reusable == {"sibling.txt": [[5, 0]]}
    [page] = reused_numbered_pages(turn, 2, read_calls[1], reusable["sibling.txt"])
    assert page["revision"] == revision and page["lines"] == ["1|original"]

    (tmp_path / names[1]).write_text("external change\n")
    assert find_mixed_read_reuse(turn, 2, read_calls, readers, 256) == {}
    (tmp_path / names[1]).write_text("original\n")
    result["result"]["status"] = "stopped"
    assert find_mixed_read_reuse(turn, 2, read_calls, readers, 256) == {}

    turn.effects.clear()
    turn.results[edit_key] = {"executed": False, "pending": None, "result": {
        "tool_name": "patch_files", "success": False, "error_code": "edit_anchor_mismatch",
    }}
    assert find_mixed_read_reuse(turn, 2, read_calls, readers, 256) == {"source.txt": [[4, 0]], "sibling.txt": [[5, 0]]}
    turn.approvals[edit_key] = {"approved": False}
    assert find_mixed_read_reuse(turn, 2, read_calls, readers, 256) == {}
    turn.approvals.clear()
    turn.worker.engine.clear()
    assert find_mixed_read_reuse(turn, 2, read_calls, readers, 256) == {}
