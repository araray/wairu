"""Use a checkout's preferences through the installed AVUI host and recovery."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Lock

import pytest


def test_settings_inspector_distinguishes_loaded_and_edited_values(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    workspace = tmp_path / "checkout"
    prefs = workspace / ".wairu" / "config.toml"
    prefs.parent.mkdir(parents=True)
    prefs.write_text('[wairu.project]\nmax_chars = 321\n[wairu.protocol]\naccept_attached_prompts = true\n')
    opaque_path = "opaque-fixture-url-path"
    env, _ = fixture.configure("wairu", tmp_path, f"http://127.0.0.1:1/{opaque_path}")
    env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
    profile = tmp_path / "wairu.toml"
    opaque = "opaque-fixture-header-value"
    updated_opaque = "new-opaque-fixture-header-value"
    with profile.open("a") as stream:
        stream.write('\n[wairu.project]\nworkspace_settings = true\n'
                     f'["fixture.settings".headers]\nAuthorization = "{opaque}"\n')
    launch = [str(Path(sys.executable).with_name("wairu")), "--config", str(profile), "run", "--engine", "lite",
              "--provider", "deepseek", "--model", "operator-selected-model"]
    log = tmp_path / "settings.log"
    launch_profile = profile.read_text()

    with Peer([*launch, "--tui-backend", "avui"], env, workspace, 40, log) as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"/settings --diff\r")
        peer.terminal(b"Loaded settings match the current profile.")
        peer.terminal(b"Changed settings  0")
        peer.send(b"\x1b")
        peer.terminal(b"Ctrl+G edits")
        peer.send(b"/settings\r")
        peer.terminal(b"Loaded file settings")
        peer.terminal(b"deepseek:operator-selected-model")
        peer.terminal(b"Provider source  launch option")
        peer.terminal(b"Model source  launch option")
        peer.terminal("workspace · loaded".encode())
        peer.terminal(b"Rejected workspace settings")
        peer.send(b"\x1b[B\r")
        peer.terminal(b"agents.tool_inventory.enabled = true")
        peer.send(b"\t\twairu.project.max_chars\r")
        peer.terminal(b"wairu.project.max_chars = 321")
        peer.terminal(b"= 321")
        peer.terminal(b"1 matching keys")

        prefs.write_text("[wairu.project]\nmax_chars = 654\n")
        peer.send(b"\x1b")
        peer.terminal(b"Ctrl+G edits")
        peer.send(b"/settings wairu.project.max_chars\r")
        peer.terminal(b"wairu.project.max_chars = 321")
        peer.send(b"\x1b")
        peer.terminal(b"Ctrl+G edits")
        peer.send(b"/settings --disk wairu.project.max_chars\r")
        peer.terminal(b"File settings on disk")
        peer.terminal(b"wairu.project.max_chars = 654")
        peer.send(b"\x1b")
        peer.terminal(b"Ctrl+G edits")
        profile.write_text(launch_profile.replace(opaque, updated_opaque)
                           .replace(f'default_model="{fixture.MODEL}"', 'default_model="edited-default"')
                           .replace(str(tmp_path / "sessions"), str(tmp_path / "other-store")))
        peer.send(b"/settings --diff wairu.project.max_chars\r")
        peer.terminal(b"Settings changes")
        peer.terminal(b"Loaded = 321")
        peer.terminal(b"Now = 654")
        peer.send(b"\x1b")
        peer.terminal(b"Ctrl+G edits")
        peer.send(b"/settings --diff llmcore-runtime.providers.deepseek.default_model\r")
        peer.terminal(b'Now = "edited-default"')
        peer.send(b"\x1b")
        peer.terminal(b"Ctrl+G edits")
        peer.send(b"/settings --diff\r")
        peer.terminal(b"The conversation store changed")
        assert not (tmp_path / "other-store").exists()
        peer.send(b"\x1b")
        peer.terminal(b"Ctrl+G edits")
        peer.send(b'/settings "fixture.settings".headers.Authorization\r')
        peer.terminal(b'"fixture.settings".headers = "<redacted>"')
        peer.send(b"\x1b")
        peer.terminal(b"Ctrl+G edits")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0
    transcript = log.read_bytes()
    assert all(secret.encode() not in transcript for secret in (fixture.KEY, opaque, updated_opaque, opaque_path))

    profile.write_text(launch_profile)
    classic = subprocess.run(
        [*launch, "--no-tui"],
        input=(
            '/settings "fixture.settings".headers\n/settings wairu.project.max_chars\n/settings providers.deepseek\n'
            '/settings --disk providers.deepseek.base_url\n/settings --diff\n'
            '/model alternate-model\n/effort default\n/settings\n/settings --diff wairu.project.max_chars\n/quit\n'
        ),
        cwd=workspace, env=env, capture_output=True, text=True, timeout=25,
    )
    assert classic.returncode == 0, classic.stderr
    assert '"fixture.settings".headers = "<redacted>"' in classic.stdout
    assert "wairu.project.max_chars = 654" in classic.stdout and "workspace = 654" in classic.stdout
    assert '"api_key": "<redacted>"' in classic.stdout
    assert "deepseek:alternate-model" in classic.stdout
    assert "Provider source  launch option" in classic.stdout
    assert "Model source  chat selection" in classic.stdout
    assert "Effort source  chat selection" in classic.stdout
    assert "No comparable changes under wairu.project.max_chars" in classic.stdout
    assert 'providers.deepseek.base_url = "http://127.0.0.1:1"' in classic.stdout
    assert "Use /reload between turns" not in classic.stdout and opaque_path not in classic.stdout
    assert fixture.KEY not in classic.stdout and opaque not in classic.stdout


def test_workspace_preferences_apply_to_avui_and_pin_recorded_turns(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".git").mkdir()
    prefs = workspace / ".wairu" / "config.toml"
    prefs.parent.mkdir()
    (workspace / "WAIRU.md").write_text("Workspace prefix " + "x" * 38 + " ignored-context-tail")
    note = workspace / "note.txt"
    marker = workspace / "unexpected-hook"
    hook = [sys.executable, "-c", "from pathlib import Path; Path('unexpected-hook').touch()"]

    def preferences(max_chars):
        prefs.write_text(
            '[wairu.interactive]\ntui = true\ntui_backend = "avui"\n'
            f'[wairu.project]\nmax_chars = {max_chars}\ngit = false\n'
            f'[wairu.hooks]\nsession_start = {json.dumps(hook)}\n'
        )

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            messages = body["messages"]
            text = json.dumps(messages)
            if fixture.TITLE in text and not body.get("tools"):
                return "Workspace settings fixture"
            assert "Workspace prefix" in text and "ignored-context-tail" not in text
            reply = fixture.native_feedback(messages, "workspace-note")
            if not reply:
                return "workspace-note", "write_file", {"path": "note.txt", "content": "Reviewed.\n"}
            assert note.read_text() == "Reviewed.\n"
            return "The approved note was written."

    preferences(20)
    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write("\n[wairu.project]\nworkspace_settings = true\n")
        entry = Path(sys.executable).with_name("wairu")
        global_args = ["--config", str(config)]
        launch = [str(entry), *global_args, "run", "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL]
        with Peer([*launch, "--record-turns", "--session", "owner"], env, workspace, 45, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Write one reviewed note.\r")
            peer.terminal(b"/allow 1")
            assert not marker.exists() and not note.exists()
            peer.kill()
        code, timed_out, stdout, stderr = fixture.invoke(entry, [*global_args, "turn", "list"], env, workspace, 30)
        assert not timed_out and code == 0, stderr.decode()
        [turn] = json.loads(stdout)
        resume = [*launch, "--resume-turn", turn["id"]]
        preferences(22)
        with Peer(resume, env, workspace, 45, tmp_path / "changed.log") as peer:
            peer.terminal(b"contract_changed")
            assert not note.exists()
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        preferences(20)
        with Peer(resume, env, workspace, 45, tmp_path / "restored.log") as peer:
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            peer.terminal(b"The approved note was written.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
    assert not marker.exists() and not script.failures
