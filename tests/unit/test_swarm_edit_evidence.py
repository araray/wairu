"""Keep the latest receipt-backed observation per managed path."""

from types import SimpleNamespace

from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_edit_evidence import post_edit_evidence, render_edit_evidence
from wairu.sessions.swarm_worktrees import WorkerCheckout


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
