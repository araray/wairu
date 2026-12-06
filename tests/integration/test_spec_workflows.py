"""Exercise a spec workflow through the installed Lite turn and its journal."""

import hashlib
import json
import shlex
import subprocess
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
            schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in body.get("tools", ())}
            if pair := fixture.native_feedback(messages, "in-scope"):
                assert json.loads(pair[-1][1])["created"] is True, pair
                return "The specification artifact is written."
            assert "patch_file" in schemas and "run_command" not in schemas
            assert "expected_revision" in schemas["patch_file"]["required"]
            revision_schema = schemas["patch_file"]["properties"]["expected_revision"]
            assert "read_file_lines" in revision_schema["description"] and "default" not in revision_schema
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
                  "--model", fixture.MODEL, "--allow-tool", "patch_file", "--allow-tool", "run_command", "--json"]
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
                   "--model", fixture.MODEL, "--allowed-tools", "patch_file,run_command", "--output-format", "json"]
        code, expired, output, error = fixture.invoke(cli, resumed, env, project, 45)
        assert code == 0 and not expired and not model.failures, (output, error, model.failures)
        assert json.loads(output)["response"] == result["response"]
        assert len(model.requests) == total


@pytest.mark.parametrize("framework,action,exit_code,drift,task_case", [
    ("openspec", "apply", 0, None, "complete"),
    ("speckit", "implement", 0, None, "partial"),
    ("openspec", "apply", 1, None, None),
    ("speckit", "implement", 0, "during", None),
    ("openspec", "apply", 0, "before_close", None),
    ("openspec", "apply", 0, None, "incomplete"),
    ("speckit", "implement", 0, None, "checklist_changed"),
])
def test_implementation_can_run_only_its_explicit_verifier(
    tmp_path, monkeypatch, framework, action, exit_code, drift, task_case,
):
    from wairu.specflow import SpecSettings, display_status, inspect_item, status

    project = tmp_path / "project"
    project.mkdir()
    if framework == "openspec":
        item = project / "openspec/changes/workflow-check"
        item.mkdir(parents=True)
        (project / "openspec/config.yaml").write_text("schema: spec-driven\n")
    else:
        item = project / "specs/001-workflow-check"
        item.mkdir(parents=True)
        (project / ".specify").mkdir()
        (project / ".specify/feature.json").write_text('{"feature_directory":"specs/001-workflow-check"}')
        (item / "spec.md").write_text("# Feature\n")
    tasks = item / "tasks.md"
    checked = "- [x] Run verification.\n"
    complete_only = task_case not in {"partial", "incomplete", "checklist_changed"}
    tasks.write_text(checked if complete_only else checked + "- [ ] Report another task.\n")
    app = project / "app.py"
    app.write_text("VALUE = 42\n")
    (project / "verify.py").write_text(
        "from pathlib import Path\nfrom app import VALUE\nassert VALUE == 42\n"
        "with Path('verified').open('a') as f:\n    f.write('checked\\n')\n"
        + ("Path('app.py').write_text('VALUE = 0\\n')\n" if drift == "during" else "")
        + f"raise SystemExit({exit_code})\n"
    )
    git_scope = framework == "openspec"
    if git_scope:
        (project / ".gitignore").write_text("verified\n")
        subprocess.run(["git", "init", "-q", str(project)], check=True)
        subprocess.run(["git", "-C", str(project), "add", "--", "app.py"], check=True)
    command = f"{shlex.quote(sys.executable)} -B verify.py"

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            messages = body["messages"]
            if pair := fixture.native_feedback(messages, "verification"):
                assert f"Exit code: {exit_code}" in pair[-1][1], pair
                if drift == "before_close":
                    app.write_text("VALUE = 0\n")
                return "Verification ran."
            schema = next(tool["function"]["parameters"] for tool in body.get("tools", ())
                          if tool["function"]["name"] == "run_command")
            assert schema["properties"]["command"]["enum"] == [command]
            assert schema["properties"]["timeout"]["enum"] == [5]
            assert schema["additionalProperties"] is False
            if len(self.requests) == 1:
                prompt = "\n".join(msg["content"] for msg in messages if isinstance(msg.get("content"), str))
                assert "update the checklist marks before running the final verifier" in prompt
                assert "check off only verified outcomes" not in prompt
                if task_case == "checklist_changed":
                    tasks.write_text(checked)
                return "wrong", "run_command", {"command": "touch forbidden", "timeout": 5}
            return "verification", "run_command", {"command": command, "timeout": 5}

    model = Model()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        config = Path(flags[1])
        config.write_text(config.read_text() + 'check_after_rounds=0\ncheck_checkpoint_command="touch forbidden"\n')
        if task_case in {"partial", "checklist_changed"}:
            with config.open("a") as stream:
                stream.write("\n[wairu.spec_workflows]\nrequire_complete_tasks=true\n")
        cli = Path(sys.executable).with_name("wairu")
        launch = [*flags[:2], "spec", "run", framework, action, "Verify the project", "--item", item.name,
                  "--provider", "deepseek", "--model", fixture.MODEL, "--allow-tool", "run_command",
                  "--require-check", command, "--check-timeout", "5", "--json"]
        if task_case in {"complete", "incomplete"}:
            launch += ["--require-complete-tasks"]
        elif task_case == "partial":
            launch += ["--allow-incomplete-tasks"]
        if not git_scope:
            launch += ["--check-path", "app.py", "--check-path", "verify.py"]
        code, expired, output, error = fixture.invoke(cli, launch, env, project, 45)
        strict_failed = task_case in {"incomplete", "checklist_changed"}
        expected_code = 9 if exit_code or drift or strict_failed else 0
        assert code == expected_code and not expired and not model.failures, (output, error, model.failures)
        result = json.loads(output)
        verdict = "failed" if exit_code else "passed"
        assert result["required_check"]["status"] == verdict
        revision_state = {None: "matched", "during": "changed_during_check", "before_close": "changed"}[drift]
        freshness = result["spec_verification"]
        assert freshness["status"] == ("unverified" if exit_code or drift else "verified")
        assert freshness["inputs_revision"] == ("unavailable" if exit_code else revision_state)
        assert freshness["tasks_revision"] == ("unavailable" if exit_code else "matched")
        completion = freshness["task_completion"]
        revision = hashlib.sha256(tasks.read_bytes()).hexdigest()
        assert completion["required"] == (strict_failed or task_case == "complete")
        assert completion["status"] == ("incomplete" if task_case == "partial" else task_case or "complete")
        assert completion["observed"]["completed"] == 1
        assert completion["observed"]["total"] == (2 if task_case in {"partial", "incomplete"} else 1)
        assert completion["observed"]["tasks_sha256"] == revision
        if strict_failed:
            assert b"Spec tasks" in error
        if drift:
            assert b"Spec completion unverified" in error
        assert result["required_check"]["verifier_only_run_command"] is True
        assert result["response"] == "Verification ran."
        assert not (project / "forbidden").exists()
        assert (project / "verified").read_text() == "checked\n"

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        events = journal.events(str(project), "coding", result["turn_id"])
        assert events[0]["body"]["spec_workflow_scope"]["required_check"] == command
        assert "check_after_rounds" not in events[0]["body"]
        assert any(event["body"].get("tool_rejection", {}).get("repair") for event in events)
        [observation] = [event for event in events if "spec_tasks_sha256" in event["body"]]
        assert observation["seq"] == result["required_check"]["result_sequence"]
        assert observation["body"]["spec_tasks_sha256"] == revision
        inputs = observation["body"]["spec_check_inputs"]
        assert (inputs["before"] != inputs["after"]) == (drift == "during")
        assert all(len(digest) == 64 for digest in inputs.values())
        assert events[-1]["body"]["spec_verification"] == freshness

        code, expired, output, error = fixture.invoke(
            cli, [*flags[:2], "spec", "status", "--framework", framework, "--json"], env, project, 30,
        )
        assert code == 0 and not expired, (output, error)
        [project_status] = json.loads(output)["projects"]
        [item_status] = project_status["items"]
        assert item_status["tasks"]["completed"] == 1
        assert item_status["verification"] == {
            **result["required_check"], "turn_id": result["turn_id"], "tasks_revision": "matched",
            "task_completion": completion,
            "tasks_sha256": revision, "checked_tasks_unverified": bool(exit_code or drift),
            "inputs_basis": "git_working_files" if git_scope else "selected_files",
            "inputs_revision": revision_state,
            "inputs_sha256": inputs["after"],
        }
        assert f"Last verifier · {verdict}" in display_status({"projects": [project_status]})
        assert ("Required checklist at turn close" in display_status({"projects": [project_status]})) == strict_failed

        total = len(model.requests)
        if drift == "before_close":
            app.write_text("VALUE = 42\n")
        resumed = [*flags[:2], "--resume-turn", result["turn_id"], "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--allowed-tools", "run_command", "--output-format", "json"]
        code, expired, output, error = fixture.invoke(cli, resumed, env, project, 45)
        assert code == expected_code and not expired and not model.failures, (output, error, model.failures)
        assert json.loads(output)["required_check"] == result["required_check"]
        assert json.loads(output)["spec_verification"] == freshness
        assert len(model.requests) == total
        assert (project / "verified").read_text() == "checked\n"

        monkeypatch.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
        if not drift:
            app.write_text("VALUE = -1\n")
            stale = inspect_item(project, SpecSettings(), framework, item.name)["items"][0]["verification"]
            assert stale["tasks_revision"] == "matched" and stale["inputs_revision"] == "changed"
            assert stale["checked_tasks_unverified"]
            app.write_text("VALUE = 42\n")
            if git_scope:
                (project / "new-source.py").write_text("VALUE = 0\n")
                extended = inspect_item(project, SpecSettings(), framework, item.name)["items"][0]["verification"]
                assert extended["inputs_revision"] == "changed"
        tasks.write_text("- [x] A different change to the checked task.\n")
        show = inspect_item(project, SpecSettings(), framework, item.name)
        assert show["items"][0]["verification"]["tasks_revision"] == "changed"
        terminal = display_status(status(project, SpecSettings(), framework))
        assert "tasks.md changed after the recorded check" in terminal
        assert "Checked tasks lack a passing receipt" in terminal
