from types import SimpleNamespace

import pytest

from wairu.sessions.required_edits import prepare_edit_paths, required_edits_report


def test_required_edits_track_only_approved_native_net_changes(tmp_path):
    turn = SimpleNamespace(
        workspace=str(tmp_path), opened={"required_edit_paths": ["answer.py", "second.py"]},
        results={}, result_sequences={}, effects={}, approvals={},
    )

    def record(key, path, before, after, *, tool="patch_file", approved=True):
        turn.result_sequences[key] = len(turn.results) + 1
        turn.results[key] = {"executed": True, "result": {"tool_name": tool, "success": True, "result": {"revision": after}}}
        turn.approvals[key] = {"approved": approved}
        turn.effects[key] = {"proof": {"path": str(tmp_path / path), "before": before, "after": after}}

    record("shell", "answer.py", "original", "changed", tool="run_command")
    record("unapproved", "second.py", "original", "changed", approved=False)
    record("unrelated", "other.py", "original", "changed")
    record("edit", "answer.py", "original", "changed")
    assert required_edits_report(turn) == {
        "status": "missing", "missing": ["second.py"], "edits": [{"path": "answer.py", "result_sequence": 4}],
    }
    record("revert", "answer.py", "changed", "original")
    assert required_edits_report(turn) == {"status": "missing", "missing": ["answer.py", "second.py"], "edits": []}


def test_required_edit_paths_pin_the_checkout_and_normalize_aliases(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    assert prepare_edit_paths(workspace, ["./new.py"]) == ["new.py"]
    with pytest.raises(ValueError, match="within the current workspace"):
        prepare_edit_paths(workspace, ["../other.py"])
    with pytest.raises(ValueError, match="distinct"):
        prepare_edit_paths(workspace, ["new.py", "./new.py"])
