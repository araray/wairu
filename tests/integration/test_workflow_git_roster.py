"""Replay a Git comparison after the host dies and its branch advances."""

import asyncio
import json
import os
import signal
import socket
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import wairu
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.unit.test_avui_app import run_terminal_case
from tests.unit.test_workflow_git import git, repo_history

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
WAIRU_IMPORT_ROOT = Path(wairu.__file__).resolve().parents[1]
RITUAL = """\
id: team/compare
steps:
  - id: changes
    wairu:
      tool: git.changed_files
      arguments: {base: {input: base}, head: {input: head}}
      exports: [files, base, head, omitted]
  - id: pages
    wairu:
      tool: files.read_file_lines
      for_each: {step: changes, output: files}
      arguments: {path: {item: true}}
      exports: [text]
      collect: [items]
"""
CLI = """\
import os
import signal
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter
from wairu.sessions.workflow_plan import GIT_CHANGED
from wairu.sessions.workflows import WorkflowTools

write = JournalWriter.record
invoke = WorkflowTools.invoke

async def record(self, command, kind, body, **kwargs):
    sequence = await write(self, command, kind, body, **kwargs)
    if kind == "step.started" and body.get("step") == "changes" and os.getenv("CUT_COMPARE"):
        os.killpg(os.getpid(), signal.SIGKILL)
    return sequence

async def observe(self, tool, args):
    if tool == GIT_CHANGED:
        with Path("comparisons").open("a") as out:
            out.write(args["head"] + "\\n")
    return await invoke(self, tool, args)

JournalWriter.record = record
WorkflowTools.invoke = observe
main()
"""


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="requires Linux socket and process cuts")
async def test_git_roster_replays_saved_commit_arguments_after_branch_advances(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    from replacement import invoke

    repo, home, viewer = (tmp_path / name for name in ("repo", "owner", "viewer"))
    home.mkdir()
    viewer.mkdir()
    root, base, head = repo_history(repo)
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "compare.ritual.yaml").write_text(RITUAL)
    config, inputs, harness = (tmp_path / name for name in ("config.toml", "inputs.json", "wairu"))
    config.write_text(f"[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
    inputs.write_text(json.dumps({"base": base, "head": head}))
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    command = [str(harness), "--config", str(config), "workflow"]
    env = {**os.environ, "HOME": str(home), "TERM": "xterm-256color", "PYTHONNOUSERSITE": "1",
           "PYTHONPATH": str(WAIRU_IMPORT_ROOT), "GIT_DIR": str(tmp_path / "unrelated")}

    async def cli(*args, status=0, cut=False):
        child = {**env, "CUT_COMPARE": "1" if cut else ""}
        code, expired, stdout, stderr = await asyncio.to_thread(invoke, harness, [*command[1:], *args], child, root, 30)
        assert not expired and code == status, (stdout + stderr).decode(errors="replace")
        return json.loads(stdout) if stdout else None

    preview = await cli("plan", "team/compare", "--inputs", str(inputs))
    assert preview["version"] == 9 and preview["inputs"]["head"] == head
    run = (await cli("open", "team/compare", "--inputs", str(inputs), "--expect", preview["sha256"]))["id"]
    await cli("run", run, cut=True, status=-signal.SIGKILL)
    started = (await cli("show", run))["steps"]["changes"]
    assert started["state"] == "running" and started["request"]["arguments"]["head"] == head
    assert not (root / "comparisons").exists()

    (root / "b.txt").write_text("new branch B\n")
    (root / "later.txt").write_text("only in the later commit\n")
    git(repo, "add", "src/b.txt", "src/later.txt")
    git(repo, "commit", "-qm", "Later branch head")
    assert git(repo, "rev-parse", "HEAD") != head

    recovered = await cli("run", run, status=1)
    outcomes = recovered["steps"]
    assert recovered["state"] == "partial"
    assert outcomes["changes"]["call_id"] == started["call_id"]
    assert outcomes["changes"]["outputs"]["files"] == ["a.txt", "b.txt"]
    assert outcomes["changes"]["collection"]["head"] == head
    assert outcomes["changes"]["recovery"] == "git_comparison_replayed"
    assert outcomes["pages:1"]["outputs"] == {"text": "head A"}
    assert outcomes["pages:2"]["reason"] == "mapped_revision_differs_from_git_head"
    assert "pages:3" not in outcomes
    assert (root / "comparisons").read_text().splitlines() == [head]
    assert (await cli("run", run, status=1))["through_seq"] == recovered["through_seq"]
    assert (root / "comparisons").read_text().splitlines() == [head]

    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(root, home, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, root) as client:
                graph = await client.workflow_view(run)
                summary = graph["steps"]["changes"]["git_roster"]
                assert summary["head"] == head and summary["omitted"]["deleted"] == 1
                assert graph["steps"]["pages"]["map_source"]["git"]["sha256"] == summary["sha256"]
                await asyncio.to_thread(
                    run_terminal_case,
                    [*command, "attach", run, "--socket", str(endpoint)], {**env, "HOME": str(viewer)},
                    [(b"Git head", b"\x11")], cwd=root, dimensions=(27, 110), line_input=False,
                )
