"""Retrieve exact workflow deliverables across independent installed CLI processes."""

import base64
import hashlib
import json
import os
import signal
import sys
from pathlib import Path

import pytest

import wairu

RITUAL = """\
id: team/delivery
steps:
  - id: create
    wairu:
      tool: files.patch_file
      arguments: {path: report.md, old_string: Pending, new_string: '# Reviewed'}
      exports: [path, revision]
  - id: report
    wairu:
      tool: artifacts.present
      arguments:
        path: {step: create, output: path}
        expected_revision: {step: create, output: revision}
        label: Review report
      exports: [artifact, bytes, revision, media_type]
  - id: preview
    wairu:
      tool: artifacts.present
      arguments: {path: preview.png}
      exports: [artifact]
"""

CLI = """\
import os
import signal
import time
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

if os.getenv("ARTIFACT_EXPIRED"):
    now = time.time
    time.time = lambda: now() + 86401

record = JournalWriter.record
async def interrupt(self, command, kind, body, **kwargs):
    cut = os.getenv("ARTIFACT_CUT")
    if body.get("step") == "report" and cut == "after_publish" and kind == "step.finished":
        os.killpg(os.getpid(), signal.SIGKILL)
    await record(self, command, kind, body, **kwargs)
    if body.get("step") == "report" and cut == "before_publish" and kind == "step.started":
        os.killpg(os.getpid(), signal.SIGKILL)

JournalWriter.record = interrupt
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises secure source opens and process loss")
def test_workflow_delivers_approved_bytes_across_two_process_cuts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement import invoke

    root = tmp_path / "workspace"
    root.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "delivery.ritual.yaml").write_text(RITUAL)
    config = tmp_path / "config.toml"
    config.write_text(f"[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
    note = root / "report.md"
    original = "# Reviewed\n" + "findings\n" * 2500
    note.write_text(original.replace("# Reviewed", "Pending", 1))
    preview = root / "preview.png"
    preview.write_bytes(b"\x89PNG\r\n\x1a\npreview")
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)
    env = {
        "HOME": str(home),
        "PATH": os.environ["PATH"],
        "NO_COLOR": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(Path(wairu.__file__).resolve().parents[1]),
    }

    def cli(*args, status=0, cut=None, expire=False, workspace=root, group="workflow"):
        child = {**env, **({"ARTIFACT_CUT": cut} if cut else {})}
        if expire:
            child["ARTIFACT_EXPIRED"] = "1"
        code, timed_out, stdout, stderr = invoke(
            harness, ["--config", str(config), group, *args], child, workspace, 30
        )
        assert not timed_out and code == status, (stdout + stderr).decode(errors="replace")
        return json.loads(stdout) if stdout else None

    plan = cli("plan", "team/delivery")
    assert plan["version"] == 4 and not list(home.rglob("*.bin"))
    run = cli("open", "team/delivery", "--expect", plan["sha256"])["id"]
    pending = cli("run", run)["steps"]
    assert pending["report"]["state"] == "pending"
    assert pending["preview"]["request"]["media_type"] == "image/png"
    cli("output", run, pending["preview"]["call_id"], status=2)
    for step in ("create", "preview"):
        cli("decide", run, pending[step]["approval"], "approve")
    offered = cli("run", run)["steps"]
    report = offered["report"]
    expected = original.encode()
    expected_hash = hashlib.sha256(expected).hexdigest()
    assert report["state"] == "awaiting_approval"
    assert report["request"] == {
        "arguments": {
            "path": str(note),
            "label": "Review report",
            "expected_revision": f"sha256:{expected_hash}",
        },
        "size": len(expected),
        "media_type": "text/markdown",
    }
    artifact_id = report["call_id"]
    preview_id = offered["preview"]["outputs"]["artifact"]
    assert [row["artifact_id"] for row in cli("artifacts", run)["artifacts"]] == [preview_id]
    cli("decide", run, report["approval"], "approve")
    cli("run", run, cut="before_publish", status=-signal.SIGKILL)
    assert not list(home.rglob(f"{artifact_id}.bin"))
    cli("run", run, cut="after_publish", status=-signal.SIGKILL)
    [retained] = home.rglob(f"{artifact_id}.bin")
    assert retained.read_bytes() == expected and not retained.stat().st_mode & 0o077
    note.write_text("Replaced after publication.\n")
    assert [row["artifact_id"] for row in cli("artifacts", run)["artifacts"]] == [preview_id]
    settled = cli("run", run)
    assert settled["state"] == "completed"
    assert settled["steps"]["report"]["recovery"] == "snapshot_observed"
    assert settled["steps"]["report"]["outputs"]["artifact"] == artifact_id
    assert list(home.rglob(f"{artifact_id}.bin")) == [retained]

    [saved_preview] = home.rglob(f"{preview_id}.bin")
    saved_preview.unlink()
    rows = {row["step"]: row for row in cli("artifacts", run)["artifacts"]}
    assert {step: row["state"] for step, row in rows.items()} == {
        "preview": "missing",
        "report": "available",
    }
    assert rows["report"]["label"] == "Review report"
    for position, count in ((0, 16384), (16384, 16384)):
        result = cli("output", run, artifact_id, "--offset", str(position), "--limit", str(count))
        assert result["sha256"] == expected_hash
        assert base64.b64decode(result["base64"]) == expected[position : position + count]
    cli("output", run, preview_id, status=2)
    cli("output", run, artifact_id, status=2, workspace=other)
    cli("output", run, artifact_id, "--offset", str(len(expected)), status=2)
    retained.write_bytes(b"X" + expected[1:])
    assert any(row["state"] == "invalid" for row in cli("artifacts", run)["artifacts"])
    cli("output", run, artifact_id, status=2)
    cli("output", run, artifact_id, status=2, expire=True)
    assert all(row["state"] == "expired" for row in cli("artifacts", run, expire=True)["artifacts"])
    assert cli("clean-output", group="turn", expire=True)["removed_bytes"] == len(expected)
    assert not retained.exists()

    note.write_text("Pending\n")
    stale = cli("open", "team/delivery")["id"]
    approval = cli("run", stale)["steps"]["preview"]["approval"]
    cli("decide", stale, approval, "approve")
    preview.write_bytes(b"Different source")
    assert cli("run", stale)["steps"]["preview"]["reason"] == "approved_request_changed"
    assert not cli("artifacts", stale)["artifacts"]
