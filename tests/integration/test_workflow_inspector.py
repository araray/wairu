"""Qualify the installed workflow AVUI client over a real terminal and journal."""

import json
import os
import sys
from pathlib import Path

import pytest

import wairu

RITUAL = """\
id: team/terminal
steps:
  - id: change
    wairu:
      tool: files.patch_file
      arguments: {path: report.md, old_string: Draft, new_string: Review from the terminal}
      exports: [path, revision]
  - id: deliver
    wairu:
      tool: artifacts.present
      arguments:
        path: {step: change, output: path}
        expected_revision: {step: change, output: revision}
        label: Terminal report
      exports: [artifact]
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises AVUI over a real PTY")
def test_workflow_attach_reviews_exact_requests_and_previews_verified_bytes(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement import invoke

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outsider = tmp_path / "other-workspace"
    outsider.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "terminal.ritual.yaml").write_text(RITUAL)
    config = tmp_path / "config.toml"
    config.write_text(f"[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
    report = workspace / "report.md"
    report.write_text("Draft\n")
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\nfrom wairu.cli.main import main\nmain()\n")
    harness.chmod(0o700)
    env = {
        "HOME": str(home),
        "PATH": os.environ["PATH"],
        "TERM": "xterm-256color",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "NO_COLOR": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": str(Path(wairu.__file__).resolve().parents[1]),
    }
    options = ["--config", str(config), "workflow"]

    def cli(*args, status=0, cwd=workspace):
        code, expired, stdout, stderr = invoke(harness, [*options, *args], env, cwd, 30)
        assert not expired and code == status, (stdout + stderr).decode(errors="replace")
        return json.loads(stdout) if stdout else None

    def terminal(run, actions, width):
        run_terminal_case(
            [str(harness), *options, "attach", run],
            env,
            actions,
            cwd=workspace,
            dimensions=(28, width),
            line_input=False,
            visible=True,
        )

    run = cli("open", "team/terminal")["id"]
    offered = cli("run", run)
    assert offered["steps"]["change"]["state"] == "awaiting_approval"
    cli("attach", run, status=2, cwd=outsider)

    def offer_deliverable():
        assert report.read_text() == "Draft\n"
        assert cli("run", run)["steps"]["deliver"]["state"] == "awaiting_approval"
        return b"\x1b[B"

    def publish_deliverable():
        assert cli("run", run)["state"] == "completed"
        report.write_text("The source has changed.\n")
        return b""

    def remove_preview():
        [snapshot] = home.rglob("*.bin")
        assert snapshot.read_text() == "Review from the terminal\n"
        snapshot.unlink()
        return b"\x11"

    terminal(
        run,
        [
            (b"Awaiting approval", b"a"),
            (b"+Review from the terminal", b"\t\r"),
            (b"Approved change", offer_deliverable),
            (b"artifacts.present", b"a"),
            (b"Terminal report", b"\t\r"),
            (b"Approved deliver", publish_deliverable),
            (b"Completed", b"l"),
            (b"Review from the terminal", remove_preview),
        ],
        80,
    )
    terminal(
        run,
        [
            (b"Completed", b"\x1b[Bl"),
            (b"Retained deliverable is missing", b"\x11"),
        ],
        80,
    )
    assert cli("artifacts", run)["artifacts"][0]["state"] == "missing"

    report.write_text("Draft\n")
    other = cli("open", "team/terminal")["id"]
    approval = cli("run", other)["steps"]["change"]["approval"]

    def deny_elsewhere():
        assert cli("decide", other, approval, "deny")["steps"]["change"]["state"] == "denied"
        return b"\t\r"

    terminal(
        other,
        [
            (b"Awaiting approval", b"a"),
            (b"+Review from the terminal", deny_elsewhere),
            (b"The matching approval has already been decided", b"\x11"),
        ],
        72,
    )
    assert report.read_text() == "Draft\n"
    assert cli("show", other)["steps"]["change"]["state"] == "denied"
