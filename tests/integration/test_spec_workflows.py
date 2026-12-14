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


def incomplete_spec_close_fixture():
    """A saved passing check with a strict checklist still open."""
    return {
        "response": "The verifier finished.", "required_check": {"status": "passed", "exit_code": 0},
        "spec_verification": {
            "status": "verified", "inputs_revision": "matched", "tasks_revision": "matched",
            "inputs_sha256": "a" * 64, "tasks_sha256": "b" * 64,
            "task_completion": {"status": "incomplete", "required": True, "observed": {
                "total": 2, "completed": 1, "tasks_sha256": "b" * 64, "checklist_sha256": "c" * 64,
            }},
        },
    }


@pytest.mark.parametrize("backend", ["avui", "classic"])
def test_terminal_spec_verifier_preserves_approval_and_checklist_verdict(tmp_path, monkeypatch, backend):
    from wairu.cli.turn_watch import format_watch_record
    from wairu.host.service import HostService
    from wairu.repl.transcript import recorded_turn_rows
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.session_history import recorded_display_turns
    from wairu.sessions.turn_recovery import describe_recovery_phase, read_turn_recovery

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    if backend == "avui":
        pytest.importorskip("avui")
    project = tmp_path / "project"
    if backend == "avui":
        framework = "speckit"
        item = project / "specs/001-verified"
        item.mkdir(parents=True)
        (project / ".specify").mkdir()
        (project / ".specify/feature.json").write_text('{"feature_directory":"specs/001-verified"}')
        (item / "spec.md").write_text("# Verification\n")
        workflow = "/speckit.implement --item 001-verified"
    else:
        framework = "openspec"
        item = project / "openspec/changes/verify-terminal"
        item.mkdir(parents=True)
        (project / "openspec/config.yaml").write_text("schema: spec-driven\n")
        workflow = "/spec run openspec apply --item verify-terminal"
    (item / "tasks.md").write_text("- [x] T001 Verify\n" + ("- [ ] T002 Follow up\n" if backend == "classic" else ""))
    (project / "verify.py").write_text("from pathlib import Path\nwith Path('checked').open('a') as f: f.write('verified\\n')\n")
    command = f"{shlex.quote(sys.executable)} -B verify.py"

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            messages = body["messages"]
            if feedback := fixture.native_feedback(messages, "spec-check"):
                assert "Exit code: 0" in feedback[-1][1]
                return "The verifier finished."
            assert len(self.requests) == 1
            tools = {row["function"]["name"]: row["function"]["parameters"] for row in body["tools"]}
            assert tools["run_command"]["properties"]["command"]["enum"] == [command]
            assert tools["run_command"]["properties"]["timeout"]["enum"] == [5]
            assert tools["run_command"]["additionalProperties"] is False
            assert "unrelated-checkpoint" not in json.dumps(body)
            assert "unrelated-session-verifier" not in json.dumps(body)
            return "spec-check", "run_command", {"command": command, "timeout": 5}

    with fixture.serve(model := Model()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", NO_PROXY="127.0.0.1")
        with Path(flags[1]).open("a") as config:
            config.write('check_after_rounds=0\ncheck_checkpoint_command="touch unrelated-checkpoint"\n')
        cli = Path(sys.executable).with_name("wairu")
        profile = [str(cli), *flags[:2], "run", "--engine", "lite",
                   "--session", "owner", "--record-turns", "--provider", "deepseek", "--model", fixture.MODEL]
        profile += ["--tui-backend", "avui"] if backend == "avui" else ["--no-tui"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        display = b"Enter sends" if backend == "avui" else b"wairu [owner]"
        approval = b"/allow 1" if backend == "avui" else b"Approve run_command?"
        allow = b"/allow 1\r" if backend == "avui" else b"y\r"
        invoke = f"{workflow} --require-check {shlex.quote(command)} --check-path verify.py"
        invoke += " --check-timeout 5 --require-complete-tasks Check this implementation"
        with Peer(profile, env, project, 65, tmp_path / "terminal-start.log") as peer:
            peer.terminal(display)
            if backend == "classic":
                peer.send(b"/verify touch unrelated-session-verifier\r")
                peer.terminal(b"Required shell check for new turns")
            peer.send((invoke + "\r").encode())
            peer.terminal(approval)
            [opened] = journal.streams(str(project), "coding")
            turn = CodingReceipts(journal, str(project), opened["id"], parent="owner")
            turn.load()
            [request] = turn.status()["pending_approvals"]
            assert request["tool"] == "run_command" and not (project / "checked").exists()
            host = HostService(journal, str(project), read_only=True)
            waiting = host.call("session.transcript", {"turn_id": turn.id})
            assert waiting["turn_state"] == "open"
            assert all("spec_verification" not in row for row in waiting["records"])
            assert turn.opened["required_check_timeout"] == 5
            assert not {"checkpoints", "check_after_rounds", "check_checkpoint_command"} & turn.opened.keys()
            if backend == "avui":
                peer.kill()
            else:
                peer.send(allow)
                peer.terminal(b"1/2 checked", b"Spec tasks")
                peer.send(b"/verify\r")
                peer.terminal(b"Required shell check for new turns")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
        if backend == "avui":
            with Peer([*profile, "--resume-turn", turn.id], env, project, 65, tmp_path / "terminal-resume.log") as peer:
                peer.terminal(approval)
                assert len(model.requests) == 1
                peer.send(allow)
                peer.terminal(b"1/1 checked", b"Spec tasks")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0

    assert not model.failures and len(model.requests) == 2, model.failures
    assert (project / "checked").read_text() == "verified\n"
    assert not (project / "unrelated-session-verifier").exists()
    turn.load()
    assert turn.closed["required_check"]["status"] == "passed"
    [receipt] = [row for row in turn.results.values() if "spec_check_inputs" in row]
    assert receipt["spec_verifier_item_sha256"] and receipt["result"]["result"]["job_id"]
    verdict = turn.closed["spec_verification"]
    state = "complete" if backend == "avui" else "incomplete"
    assert verdict["status"] == "verified" and verdict["task_completion"]["status"] == state
    displayed = recorded_display_turns(journal, str(project), "owner", turn.opened["llmcore_session_id"])
    assert displayed[-1]["spec_verification"] == verdict
    rows = list(recorded_turn_rows(displayed[-1]))
    assert (rows[-1].get("kind") == "diagnostic") == (backend == "classic")
    summary = {
        "status": "verified", "inputs_revision": "matched", "tasks_revision": "matched",
        "task_completion": {"status": state, "required": True,
                            "observed": {"completed": 1, "total": 1 if backend == "avui" else 2}},
    }
    for method, field in (("session.transcript", "turn_id"), ("conversation.transcript", "anchor_turn_id")):
        page = host.call(method, {field: turn.id})
        [closed] = [row for row in page["records"] if row["kind"] == "turn.closed"]
        assert closed["spec_verification"] == summary
        assert closed["required_check"]["status"] == "passed"
    if backend == "avui":
        from avui.widgets import AgentTranscriptModel, TranscriptStatus

        from wairu.tui.turn_observer import TurnObserver

        observer = TurnObserver(None, str(project), turn.id)
        transcript = AgentTranscriptModel()
        finished = observer._append_record(transcript, closed, historical=True)
        assert transcript.block(finished).status == TranscriptStatus.COMPLETE
        incomplete = {**closed, "spec_verification": incomplete_spec_close_fixture()["spec_verification"]}
        failed = observer._append_record(transcript, incomplete, historical=True)
        assert transcript.block(failed).status == TranscriptStatus.FAILED
        assert transcript.blocks[-1].content == "Spec tasks · 1/2 checked · incomplete."
    recovery = read_turn_recovery(journal, str(project), turn.id)
    assert recovery["spec_verification"] == summary
    assert ("verification incomplete" in describe_recovery_phase(recovery)) == (backend == "classic")

    for args in (("status", "--framework", framework), ("show", framework, item.name)):
        code, expired, output, error = fixture.invoke(
            cli, [*flags[:2], "spec", *args, "--json"], env, project, 30,
        )
        assert code == 0 and not expired, (output, error)
        report = json.loads(output)
        report = report["projects"][0] if "projects" in report else report
        [item_status] = report["items"]
        check = item_status["verification"]
        assert check["turn_id"] == turn.id
        assert check["status"] == "passed"
        assert check["inputs_revision"] == check["tasks_revision"] == "matched"
        assert check["task_completion"] == verdict["task_completion"]

    code, expired, output, error = fixture.invoke(
        cli, [*flags[:2], "turn", "watch", turn.id, "--once", "--after", str(turn.tail), "--json"],
        env, project, 30,
    )
    assert code == 0 and not expired, (output, error)
    [watched] = map(json.loads, output.splitlines())
    assert watched["type"] == "watch.state" and watched["state"] == "closed"
    assert watched["completion"] == {
        "required_check": {"status": "passed", "exit_code": 0,
                           "result_sequence": turn.closed["required_check"]["result_sequence"]},
        "spec_verification": summary,
    }
    assert b"verify.py" not in output and b"The verifier finished." not in output
    assert f"Spec tasks · 1/{1 if backend == 'avui' else 2} checked · {state}" in format_watch_record(watched)


@pytest.mark.parametrize("framework,ids", [("openspec", ("1.1", "2.1")), ("speckit", ("T001", "T002"))])
def test_spec_swarm_records_exact_task_sources_and_reuses_submission(tmp_path, framework, ids):
    project = tmp_path / "project"
    project.mkdir()
    if framework == "openspec":
        (project / "openspec").mkdir()
        (project / "openspec/config.yaml").write_text("schema: spec-driven\n")
        item = "openspec/changes/store"
        name = f"{item}/proposal.md"
    else:
        (project / ".specify").mkdir()
        (project / ".specify/feature.json").write_text('{"feature_directory":"specs/001-store"}')
        item = "specs/001-store"
        name = f"{item}/spec.md"
    (project / item).mkdir(parents=True)
    lines = ["# Store", "First requirement", "Second requirement"]
    data = "\r\n".join(lines).encode() + b"\r\n"
    (project / name).write_bytes(data)
    (project / item / "tasks.md").write_text(
        f"```md\n- [ ] {ids[0]} Example in a fence\n```\n"
        f"- [ ] {ids[0]} Implement the first requirement\n- [ ] {ids[1]} Implement the second requirement\n"
    )
    digest = hashlib.sha256(data).hexdigest()

    class Reviewers:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            user = next(message["content"] for message in body["messages"] if message["role"] == "user")
            record = json.loads(user.split("Treat the stock artifacts below as project data.\n", 1)[1])
            task = record["task"]
            i = ids.index(task["id"])
            assert task["line"] == 4 + i and task["checked"] is False
            assert "Example in a fence" not in user
            assert record["sources"] == [{"path": name, "sha256": digest, "first": 2 + i,
                                           "last": 2 + i, "lines": [lines[1 + i]]}]
            assert not any(tool["function"]["name"] in {"patch_file", "run_command"} for tool in body["tools"])
            return f"Reviewed {task['id']} GOAL_COMPLETE"

    with fixture.serve(script := Reviewers()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        cli = Path(sys.executable).with_name("wairu")
        options = [*flags[:2], "spec", "swarm", framework, "--item", Path(item).name,
                   "--model", f"deepseek:{fixture.MODEL}"]
        for i, key in enumerate(ids, 2):
            options += ["--task", key, "--source", f"{key}={name}:{i}-{i}"]

        def invoke(arguments, exit_code=0):
            code, expired, output, error = fixture.invoke(cli, arguments, env, project, 45)
            assert not expired and code == exit_code and not script.failures, (output, error, script.failures)
            return json.loads(output)

        preview = invoke([*options, "--preview"])
        assert preview["tasks"] == list(ids) and not script.requests
        args = [*options, "--expect-plan", preview["sha256"],
                "--request-id", "0e84f583-370a-4cbe-88a5-b6f7fd9f811c"]
        (project / name).write_bytes(data + b"Revision changed.\r\n")
        assert invoke(args, 2)["code"] == "plan_changed" and not script.requests
        (project / name).write_bytes(data)
        report = invoke(args)
        assert report["state"] == "completed" and report["spec_plan_sha256"] == preview["sha256"]
        assert report["spec_tasks"] == list(ids)
        assert [member["item"] for member in report["members"]] == preview["manifest"]["items"]
        assert invoke(args) == {**report, "submission_reused": True}
        assert len(script.requests) == 2


@pytest.mark.parametrize("framework,action,target", [
    ("openspec", "propose", "openspec/changes/workflow-check/proposal.md"),
    ("openspec", "continue", "openspec/changes/workflow-check/contracts/v1/exchange.md"),
    ("speckit", "plan", "specs/001-workflow-check/plan.md"),
])
def test_headless_spec_authoring_fences_edits_and_can_reopen(tmp_path, framework, action, target):
    project = tmp_path / "project"
    project.mkdir()
    custom = action == "continue"
    rejected = "openspec/changes/workflow-check/readiness.md" if custom else "unrelated.txt"
    if custom:
        from tests.unit.test_specflow import write_custom_openspec

        write_custom_openspec(project)
    elif framework == "openspec":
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
            if custom:
                assert any("Contract template" in message.get("content", "") for message in messages)
            assert "expected_revision" in schemas["patch_file"]["required"]
            revision_schema = schemas["patch_file"]["properties"]["expected_revision"]
            assert "read_file_lines" in revision_schema["description"] and "default" not in revision_schema
            if pair := fixture.native_feedback(messages, "out-of-scope"):
                detail = "outside the selected OpenSpec artifact output" if custom else "outside the admitted spec workflow artifacts"
                assert detail in pair[-1][1], pair
                return "in-scope", "patch_file", {"path": target, "old_string": "",
                                                  "new_string": "# Workflow check\n", "expected_revision": "absent"}
            return "out-of-scope", "patch_file", {"path": rejected, "old_string": "",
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
        assert not (project / rejected).exists()
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [opening] = journal.events(str(project), "coding", result["turn_id"], limit=1)
        scope = opening["body"]["spec_workflow_scope"]
        if custom:
            assert not scope["directories"] and not scope["files"]
            assert scope["openspec_artifact"]["output"] == "contracts/**/*.md"
            code, expired, output, error = fixture.invoke(
                cli, [*flags[:2], "spec", "context", "openspec", "continue"], env, project, 25,
            )
            assert code == 0 and not expired, (output, error)
            assert json.loads(output)["custom_openspec"]["artifact"]["id"] == "readiness"
        else:
            assert scope["directories"] == [Path(target).parent.as_posix()]
        total = len(model.requests)
        resumed = [*flags[:2], "--resume-turn", result["turn_id"], "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--allowed-tools", "patch_file,run_command", "--output-format", "json"]
        code, expired, output, error = fixture.invoke(cli, resumed, env, project, 45)
        assert code == 0 and not expired and not model.failures, (output, error, model.failures)
        assert json.loads(output)["response"] == result["response"]
        assert len(model.requests) == total


def test_custom_openspec_rechecks_template_after_terminal_approval(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from tests.unit.test_specflow import write_custom_openspec

    monkeypatch.syspath_prepend(str(Path(fixture.__file__).parent))
    from replacement_interactive import Peer

    project = tmp_path / "project"
    item, schema = write_custom_openspec(project)
    target = f"{item}/contracts/exchange.md"

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            messages = body["messages"]
            if feedback := fixture.native_feedback(messages, "draft"):
                assert "schema, template or selector changed" in feedback[-1][1]
                return "The template changed. Start a new workflow."
            return "draft", "patch_file", {"path": target, "old_string": "", "new_string": "# Contract\n",
                                           "expected_revision": "absent"}

    model = Model()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["TERM"] = "xterm-256color"
        cli = [str(Path(sys.executable).with_name("wairu")), *flags[:2], "run", "--engine", "lite",
               "--session", "owner", "--record-turns", "--tui-backend", "avui"]
        with Peer(cli, env, project, 45, tmp_path / "stale-template.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/opsx:continue --item workflow-check Write the exchange contract.\r")
            peer.terminal(b"/allow 1")
            (project / schema / "templates/contract.md").write_text("# Updated contract template\n")
            peer.send(b"/allow 1\r")
            peer.terminal(b"The template changed. Start a new workflow.")
            peer.send(b"/quit --after-turn\r")
            assert peer.process.wait(timeout=10) == 0
        assert not model.failures and len(model.requests) == 2
        assert not (project / target).exists()
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [stream] = journal.streams(str(project), "coding")
        events = journal.replay(str(project), "coding", stream["id"])
        [decision] = [row for row in events if row["kind"] == "approval.decided"]
        assert decision["body"]["approved"] is True
        assert not any(row["kind"] == "effect.started" for row in events)


@pytest.mark.parametrize("track", [True, False], ids=["glob-trackers", "no-tracker"])
def test_custom_openspec_apply_uses_its_declared_trackers_and_verifier(tmp_path, track):
    from tests.unit.test_specflow import write, write_custom_openspec

    project = tmp_path / "project"
    item, schema = write_custom_openspec(project)
    schema_path = project / schema / "schema.yaml"
    requirements = "[contract, readiness]" if track else "[contract]"
    pattern = '"delivery/**/tasks.md"' if track else "null"
    schema_path.write_text(schema_path.read_text().replace("generates: readiness.md", f"generates: {pattern}" if track else "generates: readiness.md")
                           + f"apply:\n  requires: {requirements}\n  tracks: {pattern}\n  instruction: Verify the archive reader.\n")
    contract = f"{item}/contracts/archive.md"
    write(project, contract, "# Keep the archive readable\n")
    paths = [f"{item}/delivery/a/tasks.md", f"{item}/delivery/b/tasks.md"] if track else []
    unchecked, checked = "- [ ] Verify archived exchange\n", "- [x] Verify archived exchange\n"
    for path in paths:
        write(project, path, unchecked)
    write(project, "reader.py", "ROUND_TRIP = False\n")
    write(project, "verify.py", "from pathlib import Path\nfrom reader import ROUND_TRIP\nassert ROUND_TRIP\n"
          f"assert all(Path(path).read_text().startswith('- [x]') for path in {paths!r})\n"
          "with Path('verified').open('a') as stream:\n    stream.write('checked\\n')\n")
    command = f"{shlex.quote(sys.executable)} -B verify.py"

    def patch(call, path, old, new):
        return call, "patch_file", {"path": path, "old_string": old, "new_string": new,
                                    "expected_revision": "sha256:" + hashlib.sha256((project / path).read_bytes()).hexdigest()}

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            messages = body["messages"]
            if feedback := fixture.native_feedback(messages, "verified"):
                assert "Exit code: 0" in feedback[-1][1]
                return "The archive reader passed its verifier."
            if fixture.native_feedback(messages, "reader"):
                return "verified", "run_command", {"command": command, "timeout": 5}
            if feedback := fixture.native_feedback(messages, "rewrite-contract"):
                assert "Planning inputs are protected" in feedback[-1][1]
                return [patch("reader", "reader.py", "False", "True"),
                        *(patch(f"task-{index}", path, unchecked, checked) for index, path in enumerate(paths))]
            prompt = "\n".join(msg["content"] for msg in messages if isinstance(msg.get("content"), str))
            assert "Verify the archive reader" in prompt and all(path in prompt for path in paths)
            return patch("rewrite-contract", contract, "Keep", "Remove")

    model = Model()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        cli = Path(sys.executable).with_name("wairu")
        launch = [*flags[:2], "spec", "run", "openspec", "apply", "Apply the archive change", "--item", "workflow-check",
                  "--provider", "deepseek", "--model", fixture.MODEL, "--allow-tool", "run_command",
                  "--allow-tool", "patch_file", "--require-check", command, "--check-timeout", "5",
                  "--check-path", "reader.py", "--check-path", "verify.py", "--json"]
        if track:
            launch.append("--require-complete-tasks")
        code, expired, output, error = fixture.invoke(cli, launch, env, project, 65)
        assert code == 0 and not expired and not model.failures, (output, error, model.failures)
        result = json.loads(output)
        evidence = result["spec_verification"]
        assert evidence["status"] == "verified" and evidence["inputs_revision"] == "matched"
        assert evidence["task_paths"] == paths and evidence["tasks_revision"] == ("matched" if track else "not_tracked")
        if track:
            assert evidence["task_completion"]["status"] == "complete"
            assert evidence["task_completion"]["observed"]["completed"] == 2
        else:
            assert evidence["tasks_sha256"] is None and "task_completion" not in evidence
        assert (project / contract).read_text() == "# Keep the archive readable\n"
        assert (project / "verified").read_text() == "checked\n"
        attempts = len(model.requests)
        reopen = [*flags[:2], "--resume-turn", result["turn_id"], "--engine", "lite", "--provider", "deepseek",
                  "--model", fixture.MODEL, "--allowed-tools", "run_command,patch_file", "--output-format", "json"]
        code, expired, output, error = fixture.invoke(cli, reopen, env, project, 35)
        assert code == 0 and not expired and json.loads(output)["spec_verification"] == evidence, (output, error)
        assert len(model.requests) == attempts and (project / "verified").read_text() == "checked\n"

        def current_verification():
            status = [*flags[:2], "spec", "show", "openspec", "workflow-check", "--json"]
            code, expired, output, error = fixture.invoke(cli, status, env, project, 30)
            assert code == 0 and not expired, (output, error)
            return json.loads(output)["items"][0]["verification"]

        assert current_verification()["inputs_revision"] == "matched"
        if track:
            write(project, f"{item}/delivery/c/tasks.md", checked)
            stale = current_verification()
            assert stale["tasks_revision"] == "changed" and stale["checked_tasks_unverified"]
        write(project, contract, "# A changed archive contract\n")
        assert current_verification()["inputs_revision"] == "changed"


@pytest.mark.parametrize("framework,case", [
    ("openspec", "settled"), ("speckit", "restored"), ("openspec", "queued"),
    ("speckit", "lost-observations"), ("speckit", "opt-out"),
    ("speckit", "changed-item"), ("speckit", "unavailable-input"),
])
def test_spec_verifier_recovers_its_original_observations(tmp_path, framework, case):
    from wairu.sessions.process_jobs import JobError, ProcessJobs

    project = tmp_path / "project"
    git_scope = framework == "openspec"
    if git_scope:
        item, action = project / "openspec/changes/workflow-check", "apply"
        item.mkdir(parents=True)
        (project / "openspec/config.yaml").write_text("schema: spec-driven\n")
        (project / ".gitignore").write_text("checked\n")
        subprocess.run(["git", "init", "-q", str(project)], check=True)
    else:
        item, action = project / "specs/001-workflow-check", "implement"
        item.mkdir(parents=True)
        (project / ".specify").mkdir()
        (project / ".specify/feature.json").write_text('{"feature_directory":"specs/001-workflow-check"}')
        (item / "spec.md").write_text("# Feature\n")
    tasks = item / "tasks.md"
    tasks.write_text("- [x] Run verification.\n")
    (project / "app.py").write_text("VALUE = 42\n")
    (project / "verify.py").write_text(
        "from pathlib import Path\nfrom app import VALUE\nassert VALUE == 42\n"
        "with Path('checked').open('a') as marker: marker.write('checked\\n')\n"
        + ("Path('app.py').write_text('VALUE = 0\\n')\n" if case == "restored" else "")
    )
    command = shlex.join([sys.executable, "-B", "verify.py"])
    queued = case in ("queued", "changed-item")

    class Model:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            if feedback := fixture.native_feedback(body["messages"], "verify"):
                assert "Exit code: 0" in feedback[-1][1]
                return "Verification finished."
            return "verify", "run_command", {"command": command, "timeout": 5}

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add

async def interrupt(self, kind, command, **body):
    if kind == "tool.result" and "spec_check_inputs" in body and os.environ["FIXTURE_CUT"] == "exit":
        os._exit(76)
    await original(self, kind, command, **body)
    if kind == "effect.started" and "foreground_job" in (body["proof"] or {}) and os.environ["FIXTURE_CUT"] == "queued":
        os._exit(76)

CodingReceipts.add = interrupt
main()
"""
    with fixture.serve(model := Model()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["FIXTURE_CUT"] = "queued" if queued else "exit"
        profile = Path(flags[1])
        original = profile.read_text()
        if case == "opt-out":
            profile.write_text(original.replace("[wairu.protocol]", "[wairu.protocol]\nsupervise_required_check=false"))
        launch = [*flags[:2], "spec", "run", framework, action, "Verify", "--item", item.name,
                  "--provider", "deepseek", "--model", fixture.MODEL, "--allow-tool", "run_command",
                  "--require-check", command, "--check-timeout", "5", "--require-complete-tasks", "--json"]
        if not git_scope:
            launch += ["--check-path", "app.py", "--check-path", "verify.py"]
        if case == "unavailable-input":
            launch += ["--check-path", "missing.py"]
        code, expired, _, errors = fixture.invoke(sys.executable, ["-IB", "-c", cut, *launch], env, project, 60)
        assert (code, expired, len(model.requests)) == (76, False, 1), (errors, model.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [turn] = journal.streams(str(project), "coding")
        jobs = ProcessJobs(journal, project, f"headless-{turn['id']}")
        before = jobs.list()
        marker = project / "checked"
        assert marker.exists() is not queued
        if case == "queued":
            with pytest.raises(JobError, match="must stay attached"):
                jobs.detach(before[0]["id"])
        if case == "restored":
            app = project / "app.py"
            assert app.read_text() == "VALUE = 0\n"
            app.write_text("VALUE = 42\n")
        if case == "lost-observations":
            with jobs.journal.transaction(write=True) as db:
                db.execute("UPDATE local_jobs SET spec_verifier_observations=NULL WHERE id=?", (before[0]["id"],))
        if case == "changed-item":
            with jobs.journal.transaction(write=True) as db:
                db.execute("UPDATE local_jobs SET spec_verifier_item='{}' WHERE id=?", (before[0]["id"],))
        profile.write_text(original.replace(
            "[wairu.protocol]", "[wairu.protocol]\nsupervise_required_check=" + ("true" if case == "opt-out" else "false"),
        ))
        cli = Path(sys.executable).with_name("wairu")
        resume = [*flags[:2], "--resume-turn", turn["id"], "--engine", "lite", "--allowed-tools", "run_command",
                  "--output-format", "json"]
        code, expired, output, errors = fixture.invoke(cli, resume, env, project, 45)
        assert not expired and not model.failures, (errors, model.failures)
        result = json.loads(output)
        if case == "changed-item":
            assert not marker.exists()
        else:
            assert marker.read_text() == "checked\n"
        if case in ("opt-out", "lost-observations", "changed-item"):
            assert (code, result["state"], len(model.requests)) == (1, "outcome_unknown", 1), (result, errors)
            assert len(jobs.list()) == int(case != "opt-out")
            return
        revision = {"restored": "changed_during_check", "unavailable-input": "unavailable"}.get(case, "matched")
        assert code == (0 if revision == "matched" else 9), (result, errors)
        assert result["required_check"]["status"] == "passed"
        evidence = result["spec_verification"]
        assert evidence["inputs_revision"] == revision
        assert evidence["status"] == ("verified" if revision == "matched" else "unverified")
        assert evidence["tasks_revision"] == "matched" and evidence["task_completion"]["status"] == "complete"
        assert len(model.requests) == 2
        [started] = before
        [finished] = jobs.list()
        assert (started["id"], finished["state"]) == (finished["id"], "exited")
        assert started["state"] == ("queued" if queued else "exited")
        events = list(journal.replay(str(project), "coding", turn["id"]))
        [receipt] = [event["body"] for event in events if "spec_check_inputs" in event["body"]]
        assert "spec_verifier_item_sha256" in receipt and receipt["spec_tasks_sha256"] == hashlib.sha256(tasks.read_bytes()).hexdigest()
        rc, expired, output, errors = fixture.invoke(cli, resume, env, project, 35)
        assert not expired and (rc, json.loads(output)) == (code, result), errors
        assert len(model.requests) == 2 and marker.read_text() == "checked\n"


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
