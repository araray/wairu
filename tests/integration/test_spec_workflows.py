"""Exercise a spec workflow through the installed Lite turn and its journal."""

import json
import sys
import threading
from pathlib import Path

import pytest

from benchmarks import replacement as fixture
from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("framework,action,target", [
    ("openspec", "propose", "openspec/changes/workflow-check/proposal.md"),
    ("speckit", "plan", "specs/001-workflow-check/plan.md"),
])
def test_headless_spec_authoring_fences_edits_and_can_reopen(tmp_path, framework, action, target):
    project = tmp_path / "project"
    project.mkdir()
    if framework == "openspec":
        (project / "openspec").mkdir()
        (project / "openspec/config.yaml").write_text("schema: spec-driven\n")
    else:
        (project / ".specify").mkdir()
        (project / ".specify/feature.json").write_text('{"feature_directory":"specs/001-workflow-check"}')
        (project / "specs/001-workflow-check").mkdir(parents=True)
        (project / "specs/001-workflow-check/spec.md").write_text("# Feature\n")

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            messages = body["messages"]
            names = {tool["function"]["name"] for tool in body.get("tools", ())}
            if pair := fixture.native_feedback(messages, "in-scope"):
                assert json.loads(pair[-1][1])["created"] is True, pair
                return "The specification artifact is written."
            assert "patch_file" in names and "run_command" not in names
            if pair := fixture.native_feedback(messages, "out-of-scope"):
                assert "outside the admitted spec workflow artifacts" in pair[-1][1], pair
                return "in-scope", "patch_file", {"path": target, "old_string": "",
                                                  "new_string": "# Workflow check\n", "expected_revision": "absent"}
            return "out-of-scope", "patch_file", {"path": "unrelated.txt", "old_string": "",
                                                 "new_string": "Forbidden\n", "expected_revision": "absent"}

    model = Model()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        cli = Path(sys.executable).with_name("wairu")
        launch = [*flags[:2], "spec", "run", framework, action, "Workflow check", "--provider", "deepseek",
                  "--model", fixture.MODEL, "--allow-tool", "patch_file", "--json"]
        code, expired, output, error = fixture.invoke(cli, launch, env, project, 45)
        assert code == 0 and not expired and not model.failures, (output, error, model.failures)
        result = json.loads(output)
        assert result["response"] == "The specification artifact is written."
        assert (project / target).read_text() == "# Workflow check\n"
        assert not (project / "unrelated.txt").exists()
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [opening] = journal.events(str(project), "coding", result["turn_id"], limit=1)
        scope = opening["body"]["spec_workflow_scope"]
        assert scope["directories"] == [Path(target).parent.as_posix()]
        total = len(model.requests)
        resumed = [*flags[:2], "--resume-turn", result["turn_id"], "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--allowed-tools", "patch_file", "--output-format", "json"]
        code, expired, output, error = fixture.invoke(cli, resumed, env, project, 45)
        assert code == 0 and not expired and not model.failures, (output, error, model.failures)
        assert json.loads(output)["response"] == result["response"]
        assert len(model.requests) == total
