"""Drive discovered edits and deliverables through real workflow processes."""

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
from wairu.host.protocol import HostError
from wairu.sessions.journal import SessionJournal

BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
WAIRU_IMPORT_ROOT = Path(wairu.__file__).resolve().parents[1]

RITUAL = """\
id: team/mapping
steps:
  - id: discover
    wairu:
      tool: files.glob
      arguments: {path: docs, pattern: "*.md"}
      exports: [files]
  - id: repair
    wairu:
      tool: files.patch_file
      for_each: {step: discover, output: files}
      arguments: {path: {item: true}, old_string: Draft, new_string: Reviewed}
      exports: [revision]
      collect: [count, text]
  - id: deliver
    wairu:
      tool: artifacts.present
      for_each: {step: discover, output: files}
      arguments: {path: {item: true}}
      needs: [repair]
      exports: [artifact]
      collect: [items]
  - id: index
    wairu:
      tool: files.patch_file
      arguments:
        path: index.json
        old_string: Pending
        new_string: {step: repair, output: text}
      needs: [deliver]
"""

CLI = """\
import os
import signal
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter
from wairu.sessions.workflow_plan import PATCH
from wairu.sessions.workflows import WorkflowTools

write = JournalWriter.record
invoke = WorkflowTools.invoke

async def record(self, command, kind, body, **kwargs):
    if kind == "step.finished" and body.get("step") == os.getenv("MAPPING_CUT"):
        os.killpg(os.getpid(), signal.SIGKILL)
    return await write(self, command, kind, body, **kwargs)

async def observe(self, tool, args):
    if tool == PATCH:
        with Path("patches").open("a") as out:
            out.write(Path(args["path"]).name + "\\n")
    return await invoke(self, tool, args)

JournalWriter.record = record
WorkflowTools.invoke = observe
main()
"""


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials and process cuts")
async def test_map_recovers_each_effect_and_exposes_original_item_lineage(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(BENCHMARKS))
    from replacement import invoke

    root, home, viewer = (tmp_path / name for name in ("project", "owner", "viewer"))
    for directory in (root, home, viewer):
        directory.mkdir()
    docs = root / "docs"
    docs.mkdir()
    for name in ("b.md", "a.md"):
        (docs / name).write_text(f"Draft {name}\n")
    (root / "index.json").write_text("Pending\n")
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "map.ritual.yaml").write_text(RITUAL)
    config = tmp_path / "config.toml"
    config.write_text(f"[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    env = {**os.environ, "HOME": str(home), "TERM": "xterm-256color", "PYTHONNOUSERSITE": "1",
           "PYTHONPATH": str(WAIRU_IMPORT_ROOT)}
    command = [str(harness), "--config", str(config), "workflow"]

    async def cli(*args, cut=None):
        child = {**env, "MAPPING_CUT": cut or ""}
        status, expired, stdout, stderr = await asyncio.to_thread(invoke, harness, [*command[1:], *args], child, root, 30)
        assert not expired and status == (-signal.SIGKILL if cut else 0), (stdout + stderr).decode(errors="replace")
        return json.loads(stdout) if stdout else None

    preview = await cli("plan", "team/mapping", "--jobs", "3")
    assert preview["version"] == 8 and preview["maximum_mapped_calls"] == 32
    run = (await cli("open", "team/mapping", "--jobs", "3", "--expect", preview["sha256"]))["id"]
    first = (await cli("run", run))["steps"]
    assert first["repair"]["expansion"]["source"]["call_id"] == first["discover"]["call_id"]
    assert [first[s]["path"] for s in ("repair:1", "repair:2")] == ["docs/a.md", "docs/b.md"]
    (docs / "later.md").write_text("Draft later\n")

    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(root, home, endpoint) as process:
            async with ready_socket(process, endpoint, root) as host:
                graph = await host.workflow_view(run)
                assert [node["id"] for node in graph["plan"]["steps"]][:4] == ["discover", "repair", "repair:1", "repair:2"]
                assert graph["steps"]["repair:1"]["map_step"] == "repair"
                with pytest.raises(HostError) as wrong_item:
                    await host.workflow_approval(run, "repair:2", first["repair:1"]["approval"], review=True)
                assert wrong_item.value.error["code"] == "not_found"
                await asyncio.to_thread(
                    run_terminal_case,
                    [*command, "attach", run, "--socket", str(endpoint)], {**env, "HOME": str(viewer)},
                    [(b"Awaiting approval", b"\x1b[B\x1b[Ca"), (b"+Reviewed a.md", b"\t\r"),
                     (b"Approved repair:1", b"\x11")],
                    cwd=root, dimensions=(26, 85), line_input=False,
                )
                assert (await host.workflow_approval(run, "repair:1", first["repair:1"]["approval"]))["state"] == "approved"
                await host.decide_workflow(run, "repair:2", first["repair:2"]["approval"], approved=True)
                assert not (root / "patches").exists()
                await cli("run", run, cut="repair:2")
                interrupted = (await cli("show", run))["steps"]
                assert interrupted["repair:1"]["state"] == "succeeded" and interrupted["repair:2"]["state"] == "running"
                assert (root / "patches").read_text().splitlines() == ["a.md", "b.md"]

                advanced = (await cli("run", run))["steps"]
                assert advanced["repair:2"]["recovery"] == "post_image_observed"
                assert (root / "patches").read_text().splitlines() == ["a.md", "b.md"]
                assert advanced["repair"]["outputs"]["count"] == 2 and "repair:3" not in advanced
                for sid in ("deliver:1", "deliver:2"):
                    await host.decide_workflow(run, sid, advanced[sid]["approval"], approved=True)
                await cli("run", run, cut="deliver:1")
                assert (await host.artifacts("workflow", run))["artifacts"] == []
                (docs / "a.md").write_text("Different after publication\n")
                report = (await cli("run", run))["steps"]
                assert report["deliver:1"]["recovery"] == "snapshot_observed"
                catalog = (await host.artifacts("workflow", run))["artifacts"]
                assert [(row["map_step"], row["step"], row["item"]) for row in catalog] == [
                    ("deliver", "deliver:1", "docs/a.md"), ("deliver", "deliver:2", "docs/b.md"),
                ]
                row = catalog[0]
                _, raw = await host.open_artifact("workflow", run, row["artifact_id"], expected=row["sha256"])
                assert raw == b"Reviewed a.md\n"
                await host.decide_workflow(run, "index", report["index"]["approval"], approved=True)
                assert (await cli("run", run))["state"] == "completed"
                assert json.loads((root / "index.json").read_text()) == json.loads(report["repair"]["outputs"]["text"])
                assert (docs / "later.md").read_text() == "Draft later\n"
    journal = SessionJournal(home / ".local/share/wairu/journal")
    receipts = list(journal.replay(str(root), "workflow", run))
    assert [row["body"]["step"] for row in receipts if row["kind"] == "step.expanded"] == ["repair", "deliver"]
