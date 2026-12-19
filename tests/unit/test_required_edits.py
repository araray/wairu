from types import SimpleNamespace

import pytest

from wairu.plugins.patch_files import MAX_BYTES
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.required_check import valid_checkpoints
from wairu.sessions.required_edits import (
    REQUIRED_EDIT_VERSION, checkpoint_edit_readiness, prepare_edit_paths, required_edit_completion, required_edits_report,
    valid_required_edit_completion,
)


def test_required_edits_track_only_approved_native_net_changes(tmp_path):
    turn = SimpleNamespace(
        workspace=str(tmp_path), opened={"required_edit_paths": ["answer.py", "second.py"]},
        results={}, result_sequences={}, effects={}, approvals={}, closed=None,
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


def test_checkpoint_readiness_is_limited_to_admitted_required_edits():
    checkpoint = {"after_rounds": 2, "command": "run smoke", "ready_edits": ["answer.py"], "require_ready": True}
    paths = ["answer.py", "other.py"]
    assert valid_checkpoints([checkpoint], 8, "run final", required_edit_paths=paths)
    assert not valid_checkpoints([checkpoint], 8, "run final")
    for invalid in ([], ["answer.py", "answer.py"], ["unrelated.py"], "answer.py", False):
        assert not valid_checkpoints([{**checkpoint, "ready_edits": invalid}], 8, "run final", required_edit_paths=paths)


def test_required_edit_completion_binds_live_images_to_the_settled_result(tmp_path):
    target = tmp_path / "answer.py"
    content = b"#" * (MAX_BYTES + 1)
    target.write_bytes(content)
    proof = {"path": str(target), "before": byte_revision(b"old"), "after": byte_revision(content)}
    result = {"tool_name": "write_file", "success": True, "result": {"revision": proof["after"], "size": len(content)}}
    turn = SimpleNamespace(
        workspace=str(tmp_path), closed=None,
        opened={"required_edit_paths": ["answer.py"], "required_edit_version": REQUIRED_EDIT_VERSION},
        results={"edit": {"executed": True, "result": result}},
        result_sequences={"edit": 8}, effects={"edit": {"proof": proof}}, approvals={"edit": {"approved": True}},
    )

    passed = required_edit_completion(turn)
    assert passed["required_edits"]["status"] == "passed"
    assert passed["required_edit_observations"] == [{"path": "answer.py", "result_sequence": 8, "state": "after"}]
    assert valid_required_edit_completion(turn, passed)
    ready = passed["required_edit_observations"]
    paths = ["answer.py"]
    assert checkpoint_edit_readiness(turn, paths, observe=True) == ready

    renamed = tmp_path / "replacement.py"
    target.rename(renamed)
    target.symlink_to(renamed)
    replaced = required_edit_completion(turn)
    assert replaced["required_edits"]["unconfirmed"] == ["answer.py"]
    assert replaced["required_edit_observations"] == [{"path": "answer.py", "result_sequence": 8, "state": "diverged"}]
    assert valid_required_edit_completion(turn, replaced)
    assert checkpoint_edit_readiness(turn, paths, observe=True) is None
    assert checkpoint_edit_readiness(turn, paths, observe=False, recorded=ready) == ready
    assert checkpoint_edit_readiness(turn, paths, observe=False, recorded=replaced["required_edit_observations"]) is None
    turn.result_sequences["edit"] += 1
    assert checkpoint_edit_readiness(turn, paths, observe=False, recorded=ready) is None
    turn.result_sequences["edit"] -= 1
    assert not valid_required_edit_completion(turn, {**replaced, "required_edits": passed["required_edits"]})
    replaced["required_edit_observations"][0]["result_sequence"] += 1
    assert not valid_required_edit_completion(turn, replaced)

    del turn.opened["required_edit_version"]
    historical = required_edit_completion(turn)
    assert historical == {"required_edits": passed["required_edits"]}
    assert valid_required_edit_completion(turn, historical)
