"""Save an operator route in AVUI and use it in a fresh CLI process."""

import sys
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.repl import startup_route
from wairu.repl.route_picker import RouteChoice
from wairu.sessions.journal import SessionJournal


def test_startup_route_is_scoped_to_the_config_profile_and_can_be_cleared(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr(startup_route, "default_journal", lambda: journal)
    profile = tmp_path / "profile.toml"
    other = tmp_path / "another.toml"
    selected = startup_route.StartupRoute(RouteChoice("openrouter", "example-team/a-model", None), "a" * 64)
    assert startup_route.read_startup_route(profile) is None
    assert not journal.path.exists()
    startup_route._write(profile, selected)
    startup_route._write(profile, selected)
    assert startup_route.read_startup_route(profile.parent / "." / profile.name) == selected
    assert startup_route.read_startup_route(other) is None
    startup_route._write(profile, None)
    startup_route._write(profile, None)
    assert startup_route.read_startup_route(profile) is None
    [stream] = journal.streams(startup_route._OWNER, startup_route._CATEGORY)
    assert stream["tail"] == 2


def test_installed_avui_saves_an_exact_route_and_effort_for_fresh_starts(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    fixture = Script()
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(
            TERM="xterm-256color",
            PROMPT_TOOLKIT_NO_CPR="1",
            TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"),
        )
        profile = tmp_path / "wairu.toml"
        configured_model = "deepseek-chat"
        chosen_model = "deepseek-v4-flash"
        profile.write_text(
            profile.read_text().replace(replacement.MODEL, configured_model)
            + f'\n[wairu]\ndefault_provider="deepseek"\ndefault_model="{configured_model}"\n'
        )
        original = profile.read_bytes()
        run = [str(entry), "--config", str(profile), "run"]
        with Peer([*run, "--engine", "lite", "--tui-backend", "avui"], env, tmp_path, 75, tmp_path / "save.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/model deepseek:{chosen_model} --effort max\r".encode())
            peer.terminal(b"Route selected")
            peer.send(b"/model default save\r")
            peer.terminal(b"Saved startup route")
            peer.terminal(f"deepseek:{chosen_model}".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert not fixture.requests and profile.read_bytes() == original

        workspace = tmp_path / "another-workspace"
        workspace.mkdir()

        def terminal(name, *args):
            return Peer([*run, *args], env, workspace, 60, tmp_path / f"{name}.log")

        def quit_peer(peer):
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        for label, flags in (
            ("explicit", ("--model", configured_model)),
            ("auto", ("--model", "auto")),
            ("session", ("--session", "another-conversation")),
        ):
            with terminal(label, "--engine", "lite", *flags) as peer:
                peer.terminal(b"wairu [")
                peer.send(b"/model show\r")
                peer.terminal(f"deepseek:{configured_model}".encode())
                peer.terminal(b"wairu [")
                quit_peer(peer)

        with terminal("engine", "--engine", "darwin") as peer:
            peer.terminal(b"Using the configured startup route")
            peer.terminal(b"Explicit reasoning effort requires /engine lite.")
            peer.terminal(b"wairu [")
            peer.send(b"/model show\r")
            peer.terminal(f"deepseek:{configured_model}".encode())
            peer.terminal(b"wairu [")
            quit_peer(peer)

        profile.write_bytes(original.replace(b"/v1", b"/changed/v1"))
        with terminal("changed", "--engine", "lite") as peer:
            peer.terminal(b"The saved provider configuration changed")
            peer.terminal(b"wairu [")
            quit_peer(peer)
        profile.write_bytes(original)
        assert not fixture.requests

        with terminal("saved", "--engine", "lite", "--record-turns") as peer:
            peer.terminal(b"wairu [")
            peer.send(b"/model show\r")
            peer.terminal(f"deepseek:{chosen_model}".encode())
            peer.terminal(b"effort max")
            peer.terminal(b"wairu [")
            peer.send(b"Reply with the fixture answer.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"wairu [")
            peer.send(b"/model default clear\r")
            peer.terminal(b"Cleared the saved startup route")
            peer.terminal(b"wairu [")
            peer.send(b"/model show\r")
            peer.terminal(f"deepseek:{chosen_model}".encode())
            peer.terminal(b"wairu [")
            quit_peer(peer)

        with terminal("cleared", "--engine", "lite") as peer:
            peer.terminal(b"wairu [")
            peer.send(b"/model show\r")
            peer.terminal(f"deepseek:{configured_model}".encode())
            peer.terminal(b"wairu [")
            quit_peer(peer)
    [request] = fixture.requests
    assert request["body"]["model"] == chosen_model
    assert request["body"]["reasoning_effort"] == "max" and request["body"]["thinking"] == {"type": "enabled"}
    assert not fixture.failures and profile.read_bytes() == original
