"""Run real Wairu CLI processes over a layered Grimoire workflow and real files."""

import json
import os
import signal
import sys
from pathlib import Path

import pytest

import wairu

RITUAL = """\
id: team/update-note
steps:
  - id: verify
    wairu:
      tool: files.read_file_lines
      arguments:
        path: {step: patch, output: path}
        expected_revision: {step: patch, output: revision}
      exports: [text, revision]
  - id: patch
    wairu:
      tool: files.patch_file
      arguments:
        path: {step: left, output: path}
        old_string: original
        new_string: {input: replacement}
        expected_revision: {step: left, output: revision}
      when:
        value: {step: right, output: text}
        contains: READY
      exports: [path, revision]
  - id: left
    wairu:
      tool: files.read_file_lines
      arguments: {path: note.txt}
      exports: [path, revision, text]
  - id: right
    wairu:
      tool: files.read_file_lines
      arguments: {path: status.txt}
      exports: [text]
  - id: unnecessary
    wairu:
      tool: files.read_file_lines
      arguments: {path: missing.txt}
      when: false
"""

CLI = """\
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter
from wairu.sessions import workflows

record = JournalWriter.record
async def interrupt(self, command, kind, body, **kwargs):
    if kind == os.getenv("WORKFLOW_CUT") and body.get("step") == "patch":
        os.killpg(os.getpid(), signal.SIGKILL)
    await record(self, command, kind, body, **kwargs)

invoke = workflows.execute_tool
async def counted(tool, arguments):
    with open(os.environ["WORKFLOW_COUNTER"], "a") as stream:
        stream.write(tool.name + " " + os.path.basename(arguments["path"]) + "\\n")
    return await invoke(tool, arguments)

JournalWriter.record = interrupt
workflows.execute_tool = counted
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="qualifies recovery after real process loss")
def test_typed_ritual_replays_settled_reads_and_adopts_approved_post_image(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement import invoke

    root = tmp_path / "workspace"
    root.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    ritual = overlay / "rituals" / "update.ritual.yaml"
    ritual.write_text(RITUAL)
    config = tmp_path / "config.toml"
    config.write_text(f"[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
    note = root / "note.txt"
    status = root / "status.txt"
    note.write_text("original\n")
    status.write_text("READY\n")
    inputs = tmp_path / "inputs.json"
    inputs.write_text('{"replacement":"updated"}')
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    counter = tmp_path / "tool-invocations"
    env = {
        "HOME": str(home),
        "PATH": os.environ["PATH"],
        "NO_COLOR": "1",
        "PYTHONNOUSERSITE": "1",
        "WORKFLOW_COUNTER": str(counter),
        "PYTHONPATH": str(Path(wairu.__file__).resolve().parents[1]),
    }

    def cli(*args, exit_code=0, cut=None, workspace=root):
        child = {**env, **({"WORKFLOW_CUT": cut} if cut else {})}
        code, expired, stdout, stderr = invoke(
            harness, ["--config", str(config), "workflow", *args], child, workspace, 30
        )
        assert not expired and code == exit_code, (stdout + stderr).decode(errors="replace")
        return json.loads(stdout) if stdout else None

    options = ("team/update-note", "--inputs", str(inputs))
    plan = cli("plan", *options)
    assert [step["id"] for step in plan["steps"]] == [
        "left",
        "right",
        "unnecessary",
        "patch",
        "verify",
    ]
    assert plan["layer"] == "user" and not counter.exists()
    assert not (home / ".local/share/wairu/journal").exists()
    run = cli("open", *options, "--expect", plan["sha256"])["id"]
    cli("run", run, cut="step.approval_requested", exit_code=-signal.SIGKILL)
    assert counter.read_text().splitlines() == [
        "read_file_lines note.txt",
        "read_file_lines status.txt",
    ]
    status.write_text("WAIT\n")

    # The original graph and its input evidence survive overlay and source edits.
    ritual.unlink()
    pending = cli("run", run)
    assert pending["state"] == "awaiting_approval" and pending["plan"] == plan
    assert pending["steps"]["right"]["outputs"]["text"] == "READY"
    assert pending["steps"]["unnecessary"]["reason"] == "condition_false"
    patch = pending["steps"]["patch"]
    assert "+updated" in patch["request"]["diff"] and note.read_text() == "original\n"
    assert patch["request"]["proof"]["before"] == pending["steps"]["left"]["outputs"]["revision"]
    cli("decide", run, "0" * 64, "approve", exit_code=2)
    assert cli("decide", run, patch["approval"], "approve") == cli(
        "decide", run, patch["approval"], "approve"
    )
    cli("run", run, cut="step.finished", exit_code=-signal.SIGKILL)
    assert (
        note.read_text() == "updated\n" and cli("show", run)["steps"]["patch"]["state"] == "running"
    )
    completed = cli("run", run)
    assert (
        completed["state"] == "completed"
        and completed["steps"]["patch"]["recovery"] == "post_image_observed"
    )
    assert completed["steps"]["verify"]["outputs"]["text"] == "updated"
    assert cli("run", run) == completed
    assert counter.read_text().splitlines() == [
        "read_file_lines note.txt",
        "read_file_lines status.txt",
        "patch_file note.txt",
        "read_file_lines note.txt",
    ]

    # Denial settles this branch and prevents the dependent verifier from reading.
    note.write_text("original\n")
    status.write_text("READY\n")
    ritual.write_text(RITUAL)
    denied_id = cli("open", *options)["id"]
    denied_offer = cli("run", denied_id)["steps"]["patch"]["approval"]
    cli("decide", denied_id, denied_offer, "deny")
    partial = cli("run", denied_id, exit_code=1)
    assert partial["state"] == "partial" and partial["steps"]["patch"]["state"] == "denied"
    assert partial["steps"]["verify"]["reason"] == "dependency_unsatisfied"
    assert (
        counter.read_text().splitlines().count("patch_file note.txt") == 1
        and note.read_text() == "original\n"
    )
