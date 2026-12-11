"""Exercise startup routes and recovery in the installed terminals."""

import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.repl import startup_route
from wairu.repl.route_picker import RouteChoice
from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("backend", ["classic", "avui"])
def test_installed_startup_shows_implicit_provider_model_before_dispatch(tmp_path, monkeypatch, backend):
    if backend == "avui":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    fixture = Script()
    model = "team/chat-default"
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text()
                           .replace('default_provider="deepseek"', 'default_provider="lab"')
                           .replace("[providers.deepseek]", '[providers.lab]\ntype="deepseek"')
                           .replace(f'default_model="{replacement.MODEL}"', f'default_model="{model}"'))
        launch = [str(entry), "--config", str(profile), "run", "--max-tool-rounds", "0"]
        launch += ["--no-tui"] if backend == "classic" else ["--tui-backend", "avui"]
        with Peer(launch, env, tmp_path, 50, tmp_path / f"{backend}.log") as peer:
            if backend == "classic":
                peer.terminal(f"Provider: lab | Model: {model}".encode())
                peer.terminal(b"wairu [")
            else:
                peer.terminal(b"Enter sends")
            peer.send(b"/model show\r")
            peer.terminal(b"Current route")
            peer.terminal(f"lab:{model}".encode())
            if backend == "classic":
                peer.terminal(b"wairu [")
            peer.send(b"/status\r")
            peer.terminal(b"Model route")
            peer.terminal(f"lab:{model}".encode())
            if backend == "classic":
                peer.terminal(b"wairu [")
            assert not fixture.requests
            peer.send(b"Check the configured model.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"wairu [" if backend == "classic" else b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    [request] = fixture.requests
    assert request["body"]["model"] == model and not fixture.failures


@pytest.mark.parametrize("entry_name,provider,pick_with_draft", [
    ("wairu-next", "deepseek", False), ("wairu", "deepseek", False),
    ("wairu-next", "openai", False), ("wairu-next", "openai", True),
], ids=["next-exact-route", "run-legacy-route", "degraded-with-exported-key", "degraded-draft-picker"])
def test_installed_next_defaults_to_recorded_avui_and_reopens_the_conversation(
    tmp_path, monkeypatch, entry_name, provider, pick_with_draft,
):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name(entry_name)
    if not entry.is_file():
        pytest.skip("Requires a Wairu package installed with its NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    fixture = Script()
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", WAIRU_NEXT_FIXTURE_KEY=replacement.KEY)
        profile = tmp_path / "wairu.toml"
        model = "deepseek-v4-flash"
        profile.write_text(
            profile.read_text().replace(f'api_key="{replacement.KEY}"', 'api_key_env_var="WAIRU_NEXT_FIXTURE_KEY"')
            + '\n[wairu.interactive]\ntui=false\nrecord_turns=false\n'
        )
        call = [str(entry), "--config", str(profile)]
        run_flags = ["run", "--record-turns", "--tui-backend", "avui"] if entry_name == "wairu" else []
        route = f"deepseek/{model}" if entry_name == "wairu" else f"deepseek:{model}"
        launch = [*call, *run_flags, "--model", route, "--effort", "max"]
        if provider == "openai":
            model = "gpt-6-luna"
            profile = Path(env["XDG_CONFIG_HOME"]) / "wairu/config.toml"
            profile.parent.mkdir(parents=True)
            profile.write_text(
                '[llmcore]\ndefault_provider="offline-startup"\n'
                f'[providers.openai]\nbase_url="{base}/v1"\ndefault_model="{model}"\nresponses_api="never"\n'
                '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
                f'path="{tmp_path / "sessions"}"\n[embedding]\nenabled=false\n'
            )
            env["OPENAI_API_KEY"] = replacement.KEY
            call = launch = [str(entry)]
        original = profile.read_bytes()
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        draft = b"Check the installed NEXT path."
        with Peer(launch, env, tmp_path, 65, tmp_path / "next.log") as peer:
            peer.terminal(b"Enter sends")
            if pick_with_draft:
                peer.send(draft + b"\r")
                peer.terminal(b"openai \xc2\xb7 environment")
                peer.send(b"\x1b")
                peer.terminal(b"Enter opens model picker")
                peer.send(b"\r")
                peer.terminal(b"openai \xc2\xb7 environment")
                peer.send(b"\x1b[B\r")
                peer.terminal(b":refresh lists")
                peer.send(b"\r")
                peer.terminal(b"Choose effort")
                peer.send(b"\r")
                peer.terminal(b"Route selected")
                assert not fixture.requests
                assert not journal.streams(str(tmp_path), "coding")
                peer.send(b"\r")
            else:
                if provider == "openai":
                    peer.send(f"/model openai/{model}\r".encode())
                    peer.terminal(b"Route selected")
                peer.send(draft + b"\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        [turn] = journal.streams(str(tmp_path), "coding")
        closed = [event["body"] for event in journal.replay(str(tmp_path), "coding", turn["id"])
                  if event["kind"] == "turn.closed"]
        assert len(closed) == 1 and closed[0]["response"] == "Wairu route verified."
        with Peer([*call, *run_flags, "--continue"], env, tmp_path, 65, tmp_path / "next-reopen.log") as peer:
            peer.terminal(b"Wairu route verified.")
            if entry_name == "wairu-next" and provider == "deepseek":
                scratch = b"Keep this unsent follow-up."
                peer.send(scratch)
                peer.terminal(scratch)
                peer.send(b"\x1b[1;3A")
                peer.terminal(draft)
                peer.send(b"\x1b[1;3B")
                peer.terminal(scratch)
                peer.send(b"\x7f" * len(scratch))
            peer.send(b"/model show\r")
            peer.terminal(f"{provider}:{model}".encode())
            if provider == "deepseek":
                peer.terminal(b"effort max")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    [request] = fixture.requests
    assert request["body"]["model"] == model
    assert request["body"]["messages"][-1]["content"] == draft.decode()
    if provider == "deepseek":
        assert request["body"]["reasoning_effort"] == "max"
    assert not fixture.failures and profile.read_bytes() == original
    assert replacement.KEY.encode() not in (tmp_path / "next.log").read_bytes()


def test_installed_next_headless_preserves_scoped_instructions_on_retry(tmp_path):
    from llmcore.api import LLMCore

    from wairu.sessions.tool_dispatch import supports_request_guidance

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file() or not supports_request_guidance(LLMCore):
        pytest.skip("Requires the installed NEXT launcher and llmcore workspace guidance")

    class ScopedRead(Script):
        def answer(self, body):
            if len(self.requests) == 1:
                return "read", "read_file_lines", {"path": "pkg/source.txt", "limit": 1}
            if len(self.requests) == 2:
                return replacement.HttpFailure(401, {"message": "fixture key rejected", "code": "invalid_api_key"})
            return "Verified the scoped instructions."

    fixture = ScopedRead()
    root_rules = tmp_path / "AGENTS.md"
    root_rules.write_text("Keep the original root rule.\n")
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "source.txt").write_text("Native tool evidence.\n")
    package_rules = package / "WAIRU.md"
    package_rules.write_text("Keep the original package rule.\n")
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        command = [str(entry), "--config", str(tmp_path / "wairu.toml")]

        def run(*args, expected=0):
            result = subprocess.run(
                [*command, *args], cwd=tmp_path, env=env, stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=30,
            )
            assert result.returncode == expected, (result.stdout, result.stderr)
            return result

        flags = ("--output-format", "json", "--allowed-tools", "read_file_lines")
        run(*flags, "--record-turn", "-p", "Read the package source.", expected=3)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        workspace = str(tmp_path.resolve())
        [turn] = journal.streams(workspace, "coding")
        events = journal.events(workspace, "coding", turn["id"])
        [opened] = [event["body"] for event in events if event["kind"] == "turn.opened"]
        [activated] = [event["body"] for event in events if event["kind"] == "instructions.activated"]
        assert [row["path"] for row in opened["workspace_instructions"]["sources"]] == ["AGENTS.md"]
        assert [row["path"] for row in activated["capture"]["sources"]] == ["pkg/WAIRU.md"]
        root_rules.write_text("Use the updated root rule.\n")
        package_rules.write_text("Use the updated package rule.\n")
        run("turn", "retry-provider", turn["id"], "--at", str(events[-1]["seq"]))
        outcome = run(*flags, "--resume-turn", turn["id"])
        assert json.loads(outcome.stdout)["response"] == "Verified the scoped instructions."
        run("-p", "Review the current root instructions.", "--max-tool-rounds", "0")

    origin, rejected, retried, fresh = (request["body"] for request in fixture.requests)
    assert rejected == retried and not fixture.failures
    transcript = json.dumps(retried["messages"])
    assert "Native tool evidence." in transcript and "Keep the original package rule." in transcript
    assert "Keep the original root rule." in transcript and "Use the updated" not in transcript
    assert "Keep the original root rule." in json.dumps(origin["messages"])
    assert "package rule" not in json.dumps(origin["messages"])
    assert "Use the updated root rule." in json.dumps(fresh["messages"])
    assert "package rule" not in json.dumps(fresh["messages"])


def test_installed_trace_capture_toggles_without_restarting(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    class CaptureScript(Script):
        def answer(self, body):
            return f"Trace fixture reply {len(self.requests)}."

    fixture = CaptureScript()
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env["TERM"] = "xterm-256color"
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text() + '\n[wairu.interactive]\ntrace_capture="metadata"\n')
        directory = Path(env["HOME"]) / ".local/share/wairu/journal/traces"
        command = [str(entry), "--config", str(profile)]
        with Peer(command, env, tmp_path, 65, tmp_path / "trace-capture.log") as peer:
            peer.terminal(b"Enter sends")
            assert not directory.exists()
            peer.send(b"/trace capture context\r")
            peer.terminal(b"Prepared context and HTTP timings")
            peer.send(b"Private prompt for the HTTP trace.\r")
            peer.terminal(b"Trace fixture reply 1.")
            peer.send(b"/trace timing latest\r")
            peer.terminal(b"Host model requests")
            peer.send(b"/trace context latest\r")
            peer.terminal(b"Context progression")
            peer.terminal(b"estimated tokens")
            peer.terminal(b"HTTP request 1")
            peer.send(b"/trace http latest\r")
            peer.terminal(b"HTTP exchanges")
            peer.terminal(b"HTTP 200")
            peer.send(b"/trace capture off\r")
            peer.terminal("Trace capture for the next turn · Off".encode())
            peer.send(b"Do this without a capture.\r")
            peer.terminal(b"Trace fixture reply 2.")
            peer.send(b"/trace capture default\r")
            peer.terminal("Trace capture for the next turn · Provider metadata · profile".encode())
            peer.send(b"Private prompt for the metadata trace.\r")
            peer.terminal(b"Trace fixture reply 3.")
            peer.send(b"/quit --after-turn\r")
            assert peer.process.wait(timeout=10) == 0
        assert len(list(directory.glob("*.jsonl"))) == 2
        with Peer([*command, "--continue"], env, tmp_path, 45, tmp_path / "trace-reopen.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/trace recent\r")
            peer.terminal(b"Recent traces for this conversation")
            peer.send(b"/trace metrics --recent\r")
            peer.terminal(b"2 of 2 captures read")
            peer.terminal(b"Observed timing distributions")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not fixture.failures and len(fixture.requests) == 3
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    paths = list(directory.glob("*.jsonl"))
    assert len(paths) == 2
    schemas = set()
    for path in paths:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        capture = path.read_text()
        assert "Private prompt" not in capture and replacement.KEY not in capture
        events = [json.loads(line) for line in capture.splitlines()]
        schemas.add(events[0]["schema"])
        assert not events[0].get("http_bodies")
        assert events[-1]["kind"] == "run.closed"
        assert any(event["kind"] == "provider.observation" for event in events)
        if events[0]["schema"] == "wairu.trace.v4":
            assert events[0]["context_comparison"]
            assert any(event.get("context_manifest") for event in events)
            assert any(event["kind"] == "provider.transport" for event in events)
        else:
            assert not events[0].get("context_comparison")
    assert schemas == {"wairu.trace.v3", "wairu.trace.v4"}


@pytest.mark.parametrize("form", ["colon", "slash", "split"])
def test_headless_explicit_route_uses_the_named_instance_and_keeps_the_namespace(tmp_path, form):
    fixture = Script()
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        profile = tmp_path / "wairu.toml"
        profile.write_text(
            profile.read_text().replace('[providers.deepseek]', '[providers.alt]\ntype="deepseek"')
            + f'\n[providers.fallback]\ntype="deepseek"\napi_key="{replacement.KEY}"\n'
            f'base_url="{base}/fallback/v1"\ndefault_model="deepseek-chat"\n'
            '[routing]\nenabled=true\ndefault_pool="other"\n'
            '[routing.pools.other]\ntargets=["deepseek:deepseek-chat#fallback"]\n'
        )
        command = [sys.executable, "-m", "wairu.cli.main", "--config", str(profile), "-p", "Reply with the fixture answer."]
        model = "example-team/a-model"
        if form == "split":
            flags = ["--provider", "alt", "--model", model]
        else:
            separator = ":" if form == "colon" else "/"
            flags = ["--model", f"alt{separator}{model}"]
        result = subprocess.run(
            [*command, *flags], cwd=tmp_path, env=env,
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20,
        )
        assert result.returncode == 0, result.stderr
        assert "Wairu route verified." in result.stdout

    [request] = fixture.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["body"]["model"] == model and not fixture.failures


def test_headless_never_guesses_a_destination_if_the_profile_reader_is_unavailable(tmp_path):
    fixture = Script()
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as config:
            config.write('\n[providers.review]\ntype="deepseek"\n'
                         f'base_url="{base}/review/v1"\napi_key="{replacement.KEY}"\n')
        result = subprocess.run(
            [sys.executable, "-B", "-c",
             "from llmcore.api import LLMCore; LLMCore.load_config = None; from wairu.cli.main import main; main()",
             "--config", str(profile), "-p", "Reply with the fixture answer.", "--model", "review:deepseek-chat"],
            cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30,
        )

    assert result.returncode == 1
    assert "Could not resolve the model prefix in the provider profile" in result.stderr
    assert not fixture.requests and not fixture.failures


@pytest.mark.parametrize("key_source", ["environment", "session"])
def test_classic_terminal_preserves_the_first_draft_through_model_setup(tmp_path, monkeypatch, key_source):
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    fixture = Script()
    authorization = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command == "POST":
                authorization.append(self.headers.get("Authorization"))
            return parsed

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   DBUS_SESSION_BUS_ADDRESS=f"unix:path={tmp_path / 'unused-bus'}")
        key, model = "fixture-classic-draft-key", "gpt-4.1-mini"
        if key_source == "environment":
            env["OPENAI_API_KEY"] = key
        profile = tmp_path / "wairu.toml"
        profile.write_text(
            '[wairu]\ndefault_provider="offline-startup"\n'
            '[llmcore]\ndefault_provider="offline-startup"\n'
            f'[providers.openai]\nbase_url="{base}/v1"\ndefault_model="{model}"\nresponses_api="never"\n'
            '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path="{tmp_path / "sessions"}"\n[embedding]\nenabled=false\n'
        )
        before = profile.read_bytes()
        command = [str(entry), "--config", str(profile), "run", "--no-tui"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        draft, log = b"Check the original draft.", tmp_path / "classic-setup.log"
        with Peer(command, env, tmp_path, 55, log) as peer:
            peer.terminal(b"wairu [")
            peer.send(draft + b"\r")
            peer.terminal(b"Choose a provider")
            peer.send(b"\r")
            peer.terminal(b"wairu [")
            peer.terminal(draft)
            assert not fixture.requests
            peer.send(b"\r")
            peer.terminal(b"Choose a provider")
            peer.send(b"openai\r")
            if key_source == "session":
                peer.terminal(b"API key for openai")
                peer.terminal(b"The system keyring is unavailable")
                peer.send(b"\r")
                peer.terminal(b"Enter session-only key for openai")
                peer.send(key.encode() + b"\r")
            peer.terminal(b"Choose a model on openai")
            peer.send(f"={model}\r".encode())
            peer.terminal(b"Draft restored. Press Enter to send.")
            peer.terminal(draft)
            assert not fixture.requests and not journal.streams(str(tmp_path), "coding")
            peer.send(b"\x01Please " + b"\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"wairu [")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    [request] = fixture.requests
    assert request["body"]["model"] == model
    assert request["body"]["messages"][-1]["content"] == (b"Please " + draft).decode()
    assert authorization == [f"Bearer {key}"] and not fixture.failures
    assert profile.read_bytes() == before and key.encode() not in log.read_bytes()


@pytest.mark.parametrize("selection", ["provider-default", "preferred-effort", "explicit-default", "split-flags"])
def test_installed_next_launch_flags_pin_the_provider_instance(tmp_path, monkeypatch, selection):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    fixture = Script()
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", WAIRU_NEXT_FIXTURE_KEY=replacement.KEY)
        profile = tmp_path / "wairu.toml"
        default_model = "deepseek-v4-flash"
        model = "example-team/a-model:tag" if selection == "split-flags" else default_model
        profile.write_text(
            profile.read_text().replace(replacement.MODEL, default_model)
            .replace('[providers.deepseek]', '[providers.alt]\ntype="deepseek"')
            .replace(f'api_key="{replacement.KEY}"', 'api_key_env_var="WAIRU_NEXT_FIXTURE_KEY"')
            + '\n[wairu]\ndefault_provider="deepseek"\ndefault_model="deepseek-chat"\n'
            f'\n[providers.fallback]\ntype="deepseek"\napi_key="{replacement.KEY}"\n'
            f'base_url="{base}/fallback/v1"\ndefault_model="deepseek-chat"\n'
            '[routing]\nenabled=true\ndefault_pool="other"\n'
            '[routing.pools.other]\ntargets=["deepseek:deepseek-chat#fallback"]\n'
        )
        flags = ["--provider", "alt"]
        if selection == "split-flags":
            flags += ["--model", model]
        if selection in {"preferred-effort", "explicit-default", "split-flags"}:
            profile.write_text(profile.read_text().replace(default_model, "deepseek-chat"))
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            scope = startup_route.session_provider_scope(SimpleNamespace(config_path=profile), "alt")
            monkeypatch.setattr(startup_route, "default_journal", lambda: journal)
            startup_route._write_provider_default(
                profile, "alt", startup_route.StartupRoute(RouteChoice("alt", default_model, "max"), scope),
            )
        if selection == "explicit-default":
            flags += ["--effort", "default"]
        with Peer([str(entry), "--config", str(profile), *flags], env, tmp_path, 50,
                  tmp_path / "provider-default.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/model show\r")
            peer.terminal(f"alt:{model}".encode())
            assert not fixture.requests
            peer.send(b"Reply using the selected provider default.\r")
            peer.terminal(b"Wairu route verified.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    [request] = fixture.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["body"]["model"] == model and not fixture.failures
    assert request["body"].get("reasoning_effort") == ("max" if selection == "preferred-effort" else None)


@pytest.mark.parametrize("selection", ["explicit", "named", "provider-default", "preferred-effort", "split-flags", "legacy"])
def test_headless_route_is_pinned_through_process_death(tmp_path, monkeypatch, selection):
    fixture = Script(use_tool=True)
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        profile = tmp_path / "wairu.toml"
        profile_model, instance_model = "deepseek-chat", "deepseek-v4-flash"
        profile_text = (
            profile.read_text().replace(replacement.MODEL, instance_model)
            .replace('[providers.deepseek]', '[providers.alt]\ntype="deepseek"')
            + f'\n[wairu]\ndefault_model="{profile_model}"\n'
        )
        if selection == "legacy":
            profile_text = profile_text.replace('default_provider="deepseek"', 'default_provider="alt"')
        key_variable = "WAIRU_HEADLESS_FIXTURE_KEY"
        if selection == "explicit":
            profile_text = profile_text.replace(f'api_key="{replacement.KEY}"', f'api_key_env_var="{key_variable}"')
            env.update({key_variable: replacement.KEY, "DBUS_SESSION_BUS_ADDRESS": f"unix:path={tmp_path / 'no-bus'}"})
        if selection == "split-flags":
            profile_text += (
                f'\n[providers.fallback]\ntype="deepseek"\nbase_url="{base}/fallback/v1"\n'
                f'api_key="{replacement.KEY}"\ndefault_model="alternate-model"\n'
                '\n[routing]\nenabled=true\ndefault_pool="review"\n'
                '[routing.pools.review]\ntargets=["deepseek:alternate-model#fallback"]\n'
            )
        profile.write_text(profile_text)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        model = {"legacy": profile_model, "split-flags": "example-team/a-model:tag"}.get(selection, instance_model)
        effort = "max" if selection in {"explicit", "named", "preferred-effort"} else None
        if selection == "named":
            scope = startup_route.session_provider_scope(SimpleNamespace(config_path=profile), "alt")
            monkeypatch.setattr(startup_route, "default_journal", lambda: journal)
            startup_route._write_named_route(
                profile, "deep", startup_route.StartupRoute(RouteChoice("alt", model, effort), scope),
            )
            route_flags = ("--route", "DEEP")
        elif selection == "explicit":
            route_flags = ("--model", f"alt:{model}", "--effort", effort)
        elif selection in {"provider-default", "preferred-effort"}:
            if effort is not None:
                scope = startup_route.session_provider_scope(SimpleNamespace(config_path=profile), "alt")
                monkeypatch.setattr(startup_route, "default_journal", lambda: journal)
                startup_route._write_provider_default(
                    profile, "alt", startup_route.StartupRoute(RouteChoice("alt", model, effort), scope),
                )
            route_flags = ("--provider", "alt")
        elif selection == "legacy":
            route_flags = ("--model", model)
        else:
            route_flags = ("--provider", "alt", "--model", model)
        (tmp_path / "source.txt").write_text("Fixture evidence.\n")
        crash_after_tool = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add

async def stop_after_tool(self, kind, *args, **kwargs):
    await add(self, kind, *args, **kwargs)
    if kind == 'tool.result':
        os._exit(86)

CodingReceipts.add = stop_after_tool
main()
"""

        def run(entry, *flags, output_format="json"):
            return subprocess.run(
                [sys.executable, *entry, "--config", str(profile), "--output-format", output_format, *flags],
                cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=25,
            )

        start = run(["-c", crash_after_tool], "--record-turn", "-p", "Read source.txt and report.", *route_flags)
        assert start.returncode == 86, start.stderr
        [entry] = journal.streams(str(tmp_path), "coding")
        from wairu.sessions.coding_receipts import CodingReceipts

        turn = CodingReceipts(journal, str(tmp_path), entry["id"])
        turn.load()
        expected_route = None if selection == "legacy" else {"provider": "alt", "model": model, "effort": effort}
        assert turn.status().get("headless_route") == expected_route
        assert len(turn.results) == 1 and not turn.closed and len(fixture.requests) == 1
        resume_flags = ("--provider", "alt") if selection == "legacy" else ()
        profile.write_text(profile_text.replace(profile_model, "changed-model") if selection == "legacy"
                           else profile_text.replace("/v1", "/other/v1"))
        changed = run(["-m", "wairu.cli.main"], "--resume-turn", turn.id, *resume_flags)
        refusal = json.loads(changed.stdout)
        assert changed.returncode == 1 and refusal["state"] == "contract_changed"
        if selection != "legacy":
            assert "Restore the original settings for alt before resuming this turn." in refusal["detail"]
        if selection == "named":
            stale = run(["-m", "wairu.cli.main"], "--route", "deep", "-p", "Do not send this.")
            assert stale.returncode == 1 and "The saved provider configuration changed" in stale.stderr
        assert len(fixture.requests) == 1

        profile.write_text(profile_text.replace(instance_model, profile_model)
                           if selection in {"provider-default", "split-flags"} else profile_text)
        if selection == "explicit":
            turn.load()
            tail = turn.tail
            del env[key_variable]
            command = ["-m", "wairu.cli.main"]
            missing = run(command, "--resume-turn", turn.id)
            assert missing.returncode == 3
            blocked = json.loads(missing.stdout)
            target = {"provider": "alt", "environment_variable": key_variable}
            assert blocked["state"] == "provider_credentials_required" and blocked["turn_id"] == turn.id
            assert blocked["credential_required"] == target and key_variable in blocked["detail"]
            assert "wairu auth add alt" in blocked["detail"]
            missing_stream = run(command, "--resume-turn", turn.id, output_format="jsonl")
            assert missing_stream.returncode == 3
            frames = [json.loads(row) for row in missing_stream.stdout.splitlines()]
            assert frames[-1]["type"] == "result" and frames[-1]["status"] == "provider_unavailable"
            assert {key: frames[-1][key] for key in blocked} == blocked
            assert not any(not frame["replayed"] for frame in frames if "replayed" in frame)
            assert replacement.KEY not in missing.stdout + missing_stream.stdout
            assert len(fixture.requests) == 1
            turn.load()
            assert turn.tail == tail and not turn.closed
            env[key_variable] = "fixture-rotated-headless-key"
        if selection == "split-flags":
            wrong_model = run(["-m", "wairu.cli.main"], "--resume-turn", turn.id, "--model", "different-model")
            assert wrong_model.returncode == 1 and json.loads(wrong_model.stdout)["state"] == "contract_changed"
            assert len(fixture.requests) == 1
        if selection == "named":
            startup_route._write_named_route(
                profile, "deep", startup_route.StartupRoute(RouteChoice("alt", "deepseek-chat"), scope),
            )
        if selection == "preferred-effort":
            startup_route._write_provider_default(profile, "alt", None)
        resumed = run(["-m", "wairu.cli.main"], "--resume-turn", turn.id, *resume_flags)
        assert resumed.returncode == 0, resumed.stderr
        assert json.loads(resumed.stdout)["response"] == "Wairu route verified."
        turn.load()
        assert len(turn.results) == 1 and turn.closed is not None

    assert len(fixture.requests) == 2 and not fixture.failures
    for request in fixture.requests:
        assert request["body"]["model"] == model
        if selection == "split-flags":
            assert request["path"] == "/v1/chat/completions"
        if effort is not None:
            assert request["body"]["reasoning_effort"] == effort
            assert request["body"]["thinking"] == {"type": "enabled"}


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


def test_session_route_is_scoped_and_saves_automatic_preference(tmp_path, monkeypatch):
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.setattr(startup_route, "default_journal", lambda: journal)
    profile, workspace, parent = tmp_path / "profile.toml", str(tmp_path), "recorded-session"
    args = (profile, workspace, parent)
    exact = startup_route.StartupRoute(RouteChoice("openrouter", "team/model", "high"), "a" * 64, listed_effort=True)
    choice = startup_route.SessionRoute(exact)
    assert startup_route.read_session_route(*args) is None and not journal.path.exists()
    startup_route.write_session_route(*args, choice)
    startup_route.write_session_route(*args, choice)
    assert startup_route.read_session_route(*args) == choice
    assert startup_route.read_session_route(profile, str(tmp_path / "elsewhere"), parent) is None
    assert startup_route.read_session_route(tmp_path / "other.toml", workspace, parent) is None
    assert startup_route.read_session_route(profile, workspace, "another-session") is None
    assert startup_route.read_recent_session_routes(*args) == [exact]
    assert startup_route.read_recent_session_routes(*args, excluding=exact.choice) == []
    assert startup_route.read_recent_session_routes(profile, workspace, "another-session") == []
    assert startup_route.read_startup_route(profile) is None
    bound = startup_route.SessionRoute(exact, credential_destination="b" * 64)
    startup_route.write_session_route(*args, bound)
    assert startup_route.read_session_route(*args) == bound
    assert startup_route.read_recent_session_routes(*args) == [exact]
    for enabled in (True, False):
        preference = startup_route.SessionRoute(automatic=enabled)
        startup_route.write_session_route(*args, preference)
        assert startup_route.read_session_route(*args) == preference
    [stream] = journal.streams(workspace, "session-route")
    assert stream["tail"] == 4


async def test_pending_turn_takes_precedence_over_the_conversation_route(tmp_path, monkeypatch):
    from wairu.repl.session import REPLSession
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    profile, parent = tmp_path / "profile.toml", "owner"
    workspace = str(tmp_path.resolve())
    journal = default_journal()
    startup_route.write_session_route(profile, workspace, parent, startup_route.SessionRoute(automatic=True))
    turn = {"workspace": workspace, "parent": parent, "category": "coding", "stream": "b" * 32}
    journal.append(**turn, expected_tail=0, command="open", kind="turn.opened", body={})
    session = REPLSession(config_path=profile, session_id=parent, record_turns=True, restore_session_route=True)
    assert await session._apply_session_route() is False
    assert session._router_enabled_override is None
    journal.append(**turn, expected_tail=1, command="closed", kind="turn.closed", body={})
    assert await session._apply_session_route() is False
    assert session._router_enabled_override is True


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
            peer.terminal(b"wairu [")
            peer.send(b"/model show\r")
            peer.terminal(f"deepseek:{chosen_model}".encode())
            peer.terminal(b"max")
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


def test_installed_avui_reuses_named_routes_across_workspaces(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    fixture = Script()
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        profile = tmp_path / "wairu.toml"
        original = profile.read_bytes().replace(replacement.MODEL.encode(), b"deepseek-chat")
        profile.write_bytes(original)
        command = [str(entry), "--config", str(profile)]
        interactive = [*command, "run", "--engine", "lite", "--tui-backend", "avui"]
        run = [*interactive, "--provider", "deepseek", "--model", "deepseek-chat"]

        with Peer(run, env, tmp_path, 65, tmp_path / "save-named.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/model deepseek:deepseek-v4-flash --effort max\r")
            peer.terminal(b"Route selected")
            peer.send(b"/model save Deep\r")
            peer.terminal(b"Saved route deep")
            peer.send(b"/model saved deep\r")
            peer.terminal(b"Use /model saved to list named routes.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert not fixture.requests and profile.read_bytes() == original

        workspace = tmp_path / "second-workspace"
        workspace.mkdir()
        with Peer([*interactive, "--route", "deep"], env, workspace, 45, tmp_path / "route-flag.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/model show\r")
            peer.terminal(b"Current route")
            peer.terminal(b"deepseek:deepseek-v4-flash")
            peer.terminal(b"effort max")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        with Peer(run, env, workspace, 65, tmp_path / "open-named.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/model saved\r")
            peer.terminal(b"deep \xc2\xb7 deepseek:deepseek-v4-flash \xc2\xb7 effort max")
            peer.send(b"\r")
            peer.terminal(b"Route selected")
            assert not fixture.requests
            peer.send(b"Reply with the fixture answer.\r")
            peer.terminal(b"Wairu route verified.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        profile.write_bytes(original.replace(b"/v1", b"/changed/v1"))
        with Peer(run, env, workspace, 65, tmp_path / "changed-named.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/model use deep\r")
            peer.terminal(b"The saved provider configuration changed")
            peer.send(b"/model show\r")
            peer.terminal(b"Current route")
            peer.terminal(b"deepseek:deepseek-chat")
            peer.send(b"/model forget deep\r")
            peer.terminal(b"Forgot saved route deep")
            peer.send(b"/model use deep\r")
            peer.terminal(b"No route saved under that name")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    [request] = fixture.requests
    assert request["body"]["model"] == "deepseek-v4-flash"
    assert request["body"]["reasoning_effort"] == "max" and not fixture.failures


def test_installed_conversation_uses_its_latest_explicit_route_after_reopen(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    model = Script()
    with replacement.serve(model) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        configured, chosen = "deepseek-chat", "deepseek-v4-flash"
        profile.write_text(profile.read_text().replace(replacement.MODEL, configured) +
                           '\n[providers.reviewed]\ntype="deepseek"\n'
                           f'base_url="{base}/reviewed/v1"\ndefault_model="{chosen}"\n'
                           f'api_key="{replacement.KEY}"\nthinking="disabled"\n'
                           f'\n[wairu]\ndefault_provider="deepseek"\ndefault_model="{configured}"\n')
        original = profile.read_bytes()
        run = [str(entry), "--config", str(profile), "run", "--engine", "lite"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        workspace = str(tmp_path.resolve())

        def terminal(label, *flags):
            return Peer([*run, *flags], env, tmp_path, 70, tmp_path / f"{label}.log")

        def quit_peer(peer):
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        def settled_turn(peer):
            [stream] = journal.streams(workspace, "coding", limit=1)
            deadline = time.monotonic() + 15
            while not any(row["kind"] == "turn.closed" for row in journal.replay(workspace, "coding", stream["id"])):
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(.02)
            return stream

        with terminal("original", "--record-turns", "--session", "owner") as peer:
            peer.terminal(b"wairu [")
            peer.send(b"Record the original route.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"wairu [")
            turn = settled_turn(peer)
            quit_peer(peer)

        with terminal("select", "--tui-backend", "avui", "--record-turns", "--session", "owner") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/model reviewed:{chosen} --effort max\r".encode())
            peer.terminal(b"Route selected")
            peer.terminal(f"reviewed:{chosen}".encode())
            peer.kill()

        with terminal("resume", "--resume", "owner", "--tui-backend", "avui") as peer:
            peer.terminal(b"Wairu route verified.")
            peer.send(b"/model show\r")
            peer.terminal(f"reviewed:{chosen} · effort max".encode())
            peer.send(b"/model back\r")
            peer.terminal(f"Route selected · deepseek:{configured} · effort default".encode())
            peer.send(b"/model recent\r")
            peer.terminal(b"Recent routes")
            peer.terminal(f"reviewed:{chosen} · effort max".encode())
            peer.send(b"\r")
            peer.terminal(f"Route selected · reviewed:{chosen} · effort max".encode())
            assert len(model.requests) == 1
            peer.send(b"Continue the review.\r")
            peer.terminal(b"Wairu route verified.")
            assert settled_turn(peer)["id"] != turn["id"]
            quit_peer(peer)

        for label, flags, expected, source in (
            ("named", ("--session", "owner"), f"reviewed:{chosen} · effort max", "saved conversation route"),
            ("override", ("--session", "owner", "--provider", "deepseek", "--model", configured),
             f"deepseek:{configured}", "launch option"),
            ("literal", ("--resume-turn", turn["id"]), f"deepseek:{configured}", "recorded turn"),
        ):
            with terminal(label, *flags) as peer:
                peer.terminal(b"wairu [")
                peer.send(b"/model show\r")
                peer.terminal(b"Current route")
                peer.terminal(b"wairu [")
                transcript = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", peer.log.read_text())
                assert f"Current route · {expected}" in transcript
                peer.send(b"/settings\r")
                peer.terminal(f"Provider source  {source}".encode())
                peer.terminal(f"Model source  {source}".encode())
                peer.terminal(b"wairu [")
                quit_peer(peer)

        profile.write_bytes(original.replace(b"/reviewed/v1", b"/moved/v1"))
        with terminal("changed", "--session", "owner", "--tui-backend", "avui") as peer:
            peer.terminal(b"The saved provider configuration changed")
            peer.send(b"This would go to the restored provider.\r")
            peer.terminal(b"Choose a provider")
            peer.send(b"\x1b")
            peer.terminal(b"Enter opens model picker")
            peer.send(b"\x01")
            quit_peer(peer)
        profile.write_bytes(original)

    first, second = model.requests
    assert first["body"]["model"] == configured and second["body"]["model"] == chosen
    assert second["path"] == "/reviewed/v1/chat/completions" and second["body"]["reasoning_effort"] == "max"
    assert "Record the original route." in [row["content"] for row in second["body"]["messages"]]
    assert not model.failures and profile.read_bytes() == original


@pytest.mark.parametrize("source", ["prompt", "dotenv"])
def test_installed_next_reopens_a_settled_conversation_on_a_new_provider(tmp_path, monkeypatch, source):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    opening = "Remember that the checked revision is orchid."
    followup = "Use the saved revision on the alternate route."

    class Handoff(Script):
        def answer(self, body):
            if body["messages"][-1]["content"] == opening:
                return "The revision was recorded."
            return "The original revision is orchid."

    script = Handoff()
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", OLD_PROVIDER_KEY="fixture-old-provider-key")
        key = "fixture-alternate-provider-key"
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"', 'api_key_env_var="OLD_PROVIDER_KEY"') + (
            f'\n[providers.openai]\nbase_url="{base}/alternate/v1"\n'
            'default_model="gpt-5.2"\nresponses_api="never"\n'
        ))
        command = [str(entry), "--config", str(profile)]
        with Peer([*command, "run", "--session", "owner"], env, tmp_path, 40, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(opening.encode() + b"\r")
            peer.terminal(b"The revision was recorded.")
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        del env["OLD_PROVIDER_KEY"]
        switch = ["--resume", "owner", "--model", "openai:gpt-5.2", "--effort", "high"]
        source_file = tmp_path / "chosen keys.env"
        unused = "fixture-ignored-provider-key"
        if source == "dotenv":
            source_file.write_text(f"CHOSEN_KEY={key}\nOPENAI_API_KEY={unused}\n")
        with Peer([*command, *switch], env, tmp_path, 40, tmp_path / "override.log") as peer:
            peer.terminal(b"The revision was recorded.")
            assert len(script.requests) == 1
            if source == "dotenv":
                peer.send(f'/auth session openai --env-file "{source_file}" --env-var CHOSEN_KEY\r'.encode())
            else:
                peer.send(b"/auth session openai\r")
                peer.terminal(b"Enter session-only key for openai")
                peer.send(key.encode() + b"\r")
            peer.terminal(b"Using openai:gpt-5.2")
            peer.send(followup.encode() + b"\r")
            peer.terminal(b"The original revision is orchid.")
            peer.terminal(b"turn 2")
            peer.send(b"/model save alternate\r")
            peer.terminal(b"Saved route alternate")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        env["OPENAI_API_KEY"] = key
        with Peer([*command, "--continue", "--route", "alternate"], env, tmp_path, 40, tmp_path / "named-route.log") as peer:
            peer.terminal(b"The original revision is orchid.")
            peer.send(b"/model show\r")
            peer.terminal("openai:gpt-5.2 · effort high".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not script.failures
    first, second = script.requests
    assert first["path"] == "/v1/chat/completions"
    assert second["path"] == "/alternate/v1/chat/completions"
    assert second["body"]["model"] == "gpt-5.2" and second["body"]["reasoning_effort"] == "high"
    log = (tmp_path / "override.log").read_bytes()
    assert key.encode() not in log and unused.encode() not in log
    history = [message["content"] for message in second["body"]["messages"] if message["role"] in {"user", "assistant"}]
    assert history == [opening, "The revision was recorded.", followup]


@pytest.mark.parametrize("selector,adapter,model,effort,terminal", [
    (("--continue",), "openai", "gpt-5.2", "high", ("--no-tui",)),
    (("--resume", "owner"), "deepseek", "deepseek-v4-flash", "max", ("--tui-backend", "avui")),
])
def test_named_dotenv_reopens_the_selected_route_after_a_settled_turn(
    tmp_path, monkeypatch, selector, adapter, model, effort, terminal,
):
    fullscreen = "avui" in terminal
    if fullscreen:
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    selected = "fixture-current-conversation-key"
    opening = "Keep this revision in the conversation."
    received = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed:
                received.append((self.path, self.headers.get("Authorization")))
            return parsed

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    script = Script()
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", SESSION_TEST_KEY=selected)
        profile = tmp_path / "wairu.toml"
        original = profile.read_text().replace(replacement.MODEL, "deepseek-chat") + (
            f'\n[providers.reviewed]\ntype="{adapter}"\nbase_url="{base}/selected/v1"\n'
            f'default_model="{model}"\napi_key_env_var="SESSION_TEST_KEY"\n'
        )
        if adapter == "deepseek":
            original += f'beta_base_url="{base}/beta"\n'
            changed = original.replace("/beta", "/moved-beta")
            diagnostic = b"saved provider destination changed"
        else:
            original += 'responses_api="never"\n'
            changed = original.replace("/selected/v1", "/moved/v1")
            diagnostic = b"different provider configuration"
        profile.write_text(original)
        run = ["--config", str(profile), "run"]
        with Peer([str(entry), *run, "--no-tui", "--session", "owner", "--model", "deepseek:deepseek-chat"],
                  env, tmp_path, 50, tmp_path / "initial.log") as peer:
            peer.terminal(b"wairu [owner]")
            peer.send(opening.encode() + b"\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"wairu [owner]")
            peer.send(f"/model reviewed:{model} --effort {effort}\r".encode())
            peer.terminal(b"Route selected")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        del env["SESSION_TEST_KEY"]
        keyfile = tmp_path / "private keys.env"
        keyfile.write_text(f"SELECTED={selected}\n")
        reopen = [*run, *terminal, *selector, "--key-from-dotenv"]
        checkpoint = list(received)
        profile.write_text(changed)
        code, expired, stdout, stderr = replacement.invoke(
            entry, [*reopen, str(tmp_path / "missing.env"), "SELECTED"], env, tmp_path, 20,
        )
        assert code and not expired and diagnostic in stdout + stderr
        assert received == checkpoint
        profile.write_text(original)

        with Peer([str(entry), *reopen, str(keyfile), "SELECTED"], env, tmp_path, 50,
                  tmp_path / "reopened.log") as peer:
            peer.terminal(b"Wairu route verified.")
            if not fullscreen:
                peer.terminal(b"wairu [owner]")
            assert received == checkpoint and len(script.requests) == 1
            peer.send(b"Use the previous revision on this route.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"turn 2" if fullscreen else b"wairu [owner]")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    first, second = script.requests
    assert (first["path"], f"Bearer {replacement.KEY}") in checkpoint
    new_requests = received[len(checkpoint):]
    assert all(auth == f"Bearer {selected}" and path.startswith("/selected/v1/") for path, auth in new_requests)
    assert [path for path, _ in new_requests if not path.endswith("/models")] == [second["path"]]
    assert second["path"] == "/selected/v1/chat/completions"
    assert second["body"]["model"] == model and second["body"]["reasoning_effort"] == effort
    assert opening in [message["content"] for message in second["body"]["messages"]]
    assert not script.failures and selected.encode() not in (tmp_path / "reopened.log").read_bytes()
