"""Add and use endpoint profiles through the installed operator commands."""

import json
import os
import shlex
import signal
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_openai_responses_recovery import responses_completion
from tests.integration.test_repl_route_picker import Script
from wairu import credentials
from wairu.config.provider_setup import _write_provider, parse_provider_setup
from wairu.repl.session import REPLSession


def test_provider_add_preserves_an_inline_table_and_rejects_collisions(tmp_path):
    profile = tmp_path / "profile.toml"
    original = b'# my profile\nproviders = { local = { type = "vllm" } } # keep this note\n'
    profile.write_bytes(original)
    profile.chmod(0o640)
    setup = parse_provider_setup(["trusted", "https://provider.example/v1", "team/model", "--no-key"])
    _, settings = _write_provider(profile, setup, [])
    updated = profile.read_text()
    assert "# my profile" in updated and "# keep this note" in updated
    assert tomllib.loads(updated) == {"providers": {"local": {"type": "vllm"}, "trusted": settings}}
    assert profile.stat().st_mode & 0o777 == 0o640
    for name in ("trusted", "local", "deepseek"):
        collision = parse_provider_setup([name, setup.url, setup.model])
        with pytest.raises(ValueError, match="already exists"):
            _write_provider(profile, collision, [])
    assert profile.read_text() == updated
    assert list(tmp_path.iterdir()) == [profile]


def test_concurrent_provider_adds_preserve_both_entries(tmp_path):
    profile = tmp_path / "new.toml"
    url = "https://provider.example/v1"
    setups = [parse_provider_setup([name, url, "group/chat"]) for name in ("east", "west")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(_write_provider, profile, setup, []) for setup in setups]
        for result in results:
            result.result()
    assert set(tomllib.loads(profile.read_text())["providers"]) == {"east", "west"}
    assert profile.stat().st_mode & 0o777 == 0o600
    assert list(tmp_path.iterdir()) == [profile]


async def test_provider_edit_preserves_other_settings_and_requires_a_key_choice(tmp_path, capsys):
    from wairu.repl.commands import REPLCommandHandler

    profile = tmp_path / "profile.toml"
    profile.write_text(
        '# keep this note\n[providers.gateway]\ntype = "vllm"\ntransport = "httpx"\n'
        'base_url = "https://old.example/v1" # original gateway\ndefault_model = "public/chat"\n'
        'wairu_auth = "key"\napi_key_env_var = "OLD_KEY"\nfallback_context_length = 4096\ntimeout = 99\n'
        '[providers.keep]\ntype = "deepseek"\n'
    )
    command = REPLCommandHandler(REPLSession(config_path=profile, enable_tui=False)).handle
    before = profile.read_bytes()
    await command("/provider edit gateway --url https://new.example/v1")
    assert "Choose the new endpoint's key source" in capsys.readouterr().out
    assert profile.read_bytes() == before
    await command("/provider edit keep --model newer")
    assert "Choose a gateway created with /provider add" in capsys.readouterr().out
    assert profile.read_bytes() == before

    await command(
        "/providers edit gateway --url https://new.example/v1 --model team/chat:2026 "
        "--protocol openai-responses --prompt-key --clear-context"
    )
    assert "Use /reload" in capsys.readouterr().out
    result = profile.read_text()
    assert "# keep this note" in result and "# original gateway" in result
    assert tomllib.loads(result)["providers"] == {
        "gateway": {
            "type": "vllm", "transport": "httpx", "base_url": "https://new.example/v1",
            "default_model": "team/chat:2026", "wairu_auth": "key", "api_key_env_var": "",
            "responses_api": "always", "timeout": 99,
        },
        "keep": {"type": "deepseek"},
    }
    with_inline_key = result.replace('wairu_auth = "key"', 'wairu_auth = "key"\napi_key = "fixture-inline-key"')
    profile.write_text(with_inline_key)
    await command("/provider edit gateway --url https://other.example/v1 --no-key")
    refusal = capsys.readouterr().out
    assert "Remove the inline API key" in refusal and "fixture-inline-key" not in refusal
    assert profile.read_text() == with_inline_key


async def test_provider_remove_is_scoped_to_managed_gateways_in_this_profile(tmp_path, capsys):
    from wairu.repl.commands import REPLCommandHandler

    profile = tmp_path / "profile.toml"
    original = '# keep this note\n[wairu]\nstream_responses = false\n'
    profile.write_text(original)
    profile.chmod(0o640)
    route = parse_provider_setup(["gateway", "https://relay.example/v1", "team/chat"])
    _write_provider(profile, route, [])
    before = profile.read_text()
    session = REPLSession(config_path=profile, provider="gateway", enable_tui=False)
    command = REPLCommandHandler(session).handle
    await command("/provider remove gateway")
    assert "before removing the active gateway" in capsys.readouterr().out
    await command("/provider remove openai")
    assert "Choose a gateway created with /provider add" in capsys.readouterr().out
    await command("/provider remove gateway --unknown")
    assert "Use /provider remove NAME [--apply]" in capsys.readouterr().out
    assert profile.read_text() == before

    session.provider = "ollama"
    await command("/providers remove gateway")
    assert "Removed provider gateway" in capsys.readouterr().out
    assert "# keep this note" in profile.read_text()
    assert tomllib.loads(profile.read_text()) == tomllib.loads(original)
    assert profile.stat().st_mode & 0o777 == 0o640
    assert list(tmp_path.iterdir()) == [profile]


def test_interactive_dotenv_key_stays_private_across_named_route_reopen(tmp_path, monkeypatch):
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    model = "team/chess"
    selected, ambient, unused = "fixture-launch-key", "fixture-ambient-key", "fixture-unused-key"
    received = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed:
                received.append((self.path, self.headers.get("Authorization")))
            return parsed

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(script := Script()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        workspace = tmp_path / "work"
        workspace.mkdir()
        profile = tmp_path / "wairu.toml"
        profile.write_text(
            f'[llmcore]\ndefault_provider="glm"\nprovider_warm_up_enabled=true\n'
            f'[providers.glm]\ntype="openrouter"\nbase_url="{base}/selected/v1"\ndefault_model="{model}"\n'
            'api_key_env_var="OPENROUTER_API_KEY"\n'
            '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path="{tmp_path / "sessions"}"\n[embedding]\nenabled=false\n'
        )
        (workspace / ".env").write_text(
            f'OPENROUTER_API_KEY={ambient}\nLLMCORE_PROVIDERS__GLM__BASE_URL={base}/ambient/v1\n'
        )
        keyfile = tmp_path / "provider keys.env"
        keyfile.write_text(f'OPENROUTER_API_KEY_NEW={selected}\nUNRELATED_PRIVATE={unused}\n')
        file_flags = ["--key-from-dotenv", str(keyfile), "OPENROUTER_API_KEY_NEW"]
        cmd = [str(entry), "--config", str(profile), "run", "--no-tui", "--max-tool-rounds", "0"]
        route = ["--model", f"glm:{model}"]

        for flags, environment, variable, message in (
            (route, {**env, "OPENROUTER_API_KEY": unused}, file_flags[-1], b"environment credential"),
            (route, env, "MISSING", b"missing or empty"),
            ([], env, file_flags[-1], b"requires --provider"),
        ):
            code, timed_out, stdout, stderr = replacement.invoke(
                cmd[0], [*cmd[1:], *flags, *file_flags[:-1], variable], environment, workspace, 20,
            )
            assert code and not timed_out and message in stdout + stderr
            assert all(secret.encode() not in stdout + stderr for secret in (selected, ambient, unused))
        assert not received

        with Peer([*cmd, "--session", "owner", *route, *file_flags], env, workspace, 50, tmp_path / "original.log") as peer:
            peer.terminal(b"wairu [owner]")
            assert not received
            peer.send(b"Remember the approved chess route.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/model save private\r")
            peer.terminal(b"Saved route private")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        with Peer([*cmd, "--resume", "owner", "--route", "private", *file_flags], env,
                  workspace, 50, tmp_path / "reopened.log") as peer:
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"wairu [owner]")
            assert len(script.requests) == 1
            peer.send(b"Confirm that the earlier message is available.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert len(script.requests) == 2 and not script.failures
    assert all(path.startswith("/selected/v1/") and auth == f"Bearer {selected}" for path, auth in received)
    assert all(request["body"]["model"] == model for request in script.requests)
    assert "Remember the approved chess route." in json.dumps(script.requests[-1]["body"])
    for path in [*tmp_path.glob("*.log"), *(tmp_path / "sessions").glob("*.json")]:
        assert all(secret.encode() not in path.read_bytes() for secret in (selected, ambient, unused))


@pytest.mark.parametrize("selector", ["--resume-turn", "--continue"])
def test_interactive_dotenv_resume_uses_pinned_provider_before_reading_key_file(tmp_path, monkeypatch, selector):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    model = "team/chess"
    key = "fixture-resume-provider-key"
    received = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed:
                received.append((self.path, self.headers.get("Authorization")))
            return parsed

    class Review(Script):
        def answer(self, body):
            assert body["model"] == model
            if len(self.requests) == 1:
                return "check-file", "read_file_lines", {"path": "review.txt", "offset": 1, "limit": 1}
            assert "original read evidence" in str(replacement.native_feedback(body["messages"], "check-file"))
            return "Recovered the exact file read."

    cut_after_read = """
import os
import signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add

async def cut(self, kind, command, **body):
    await original(self, kind, command, **body)
    if kind == "tool.result" and body["result"]["tool_name"] == "read_file_lines":
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = cut
next_main()
"""
    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "review.txt").write_text("original read evidence\n")
    with replacement.serve(script := Review()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        original = (
            f'[llmcore]\ndefault_provider="glm"\n[providers.glm]\ntype="openrouter"\n'
            f'base_url="{base}/bound/v1"\ndefault_model="{model}"\napi_key_env_var="OPENROUTER_API_KEY"\n'
            f'[storage.vector]\ntype=""\n[storage.session]\ntype="json"\npath="{tmp_path / "sessions"}"\n'
            '[embedding]\nenabled=false\n[wairu.protocol]\ntool_loop="coding"\nstream_tools=false\n'
        )
        profile.write_text(original)
        keyfile = tmp_path / "operator keys.env"
        keyfile.write_text(f"SELECTED_KEY={key}\n")
        source = ["--key-from-dotenv", str(keyfile), "SELECTED_KEY"]
        base_args = ["--config", str(profile), "run", "--no-tui"]
        interrupted = [sys.executable, "-c", cut_after_read, *base_args, "--session", "owner",
                       "--model", f"glm:{model}", *source]
        with Peer(interrupted, env, workspace, 45, tmp_path / "interrupted.log") as peer:
            peer.terminal(b"wairu [owner]")
            peer.send(b"Read review.txt and report its first line.\r")
            assert peer.process.wait(timeout=25) == -signal.SIGKILL

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
        assert turn.opened["interactive_key_route"]["provider"] == "glm"
        assert turn.closed is None and len(turn.results) == 1 and len(script.requests) == 1
        checkpoint = list(received)
        exact_turn = [*base_args, "--resume-turn", turn.id]
        resume = exact_turn if selector == "--resume-turn" else [*base_args, "--continue"]

        profile.write_text(original.replace("/bound/v1", "/changed/v1"))
        missing_source = ["--key-from-dotenv", str(tmp_path / "missing.env"), "SELECTED_KEY"]
        code, expired, stdout, stderr = replacement.invoke(entry, [*resume, *missing_source], env, workspace, 20)
        assert code and not expired and b"different provider configuration" in stdout + stderr
        assert received == checkpoint
        profile.write_text(original)

        code, expired, stdout, stderr = replacement.invoke(
            entry, [*exact_turn, "--model", f"glm:{model}", *missing_source], env, workspace, 20,
        )
        assert code and not expired and b"Omit route options" in stdout + stderr
        assert received == checkpoint

        with Peer([str(entry), *resume, *source], env, workspace, 60, tmp_path / "resumed.log") as peer:
            peer.terminal(b"Recovered the exact file read.")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    turn.load()
    assert turn.closed["response"] == "Recovered the exact file read."
    assert len(turn.results) == 1 and len(script.requests) == 2 and not script.failures
    assert all(path.startswith("/bound/v1/") and auth == f"Bearer {key}" for path, auth in received)
    assert all(key.encode() not in path.read_bytes() for path in tmp_path.glob("*.log"))


def test_headless_dotenv_key_is_bound_to_the_recorded_provider(tmp_path, monkeypatch):
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT launcher")
    model = "team/chess"
    key, ambient, unused = "fixture-named-key", "fixture-ambient-key", "fixture-unused-key"
    received = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed:
                received.append((self.path, self.headers.get("Authorization")))
            return parsed

    class ToolScript(Script):
        def answer(self, body):
            assert body["model"] == model
            assert all(secret not in json.dumps(body) for secret in (key, ambient, unused))
            if len(self.requests) == 1:
                check = (
                    "import os; assert not {'OPENROUTER_API_KEY', 'OPENROUTER_API_KEY_NEW', "
                    "'UNRELATED_PRIVATE_VALUE'} & os.environ.keys(); print('child clear')"
                )
                command = shlex.join([sys.executable, "-B", "-c", check])
                return "check", "run_command", {"command": command}
            assert "child clear" in str(replacement.native_feedback(body["messages"], "check"))
            return "Environment verified."

    # Stop after a durable shell result so resumption must prepare a second request.
    cut_after_tool = """
import os
import signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
original = CodingReceipts.add

async def cut(self, kind, key, **body):
    await original(self, kind, key, **body)
    if kind == "tool.result" and body["result"]["tool_name"] == "run_command":
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = cut
next_main()
"""
    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(script := ToolScript()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        workspace = tmp_path / "work"
        workspace.mkdir()
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().split("[providers.deepseek]")[0].replace(
            'default_provider="deepseek"', 'default_provider="openrouter"',
        ) + (
            f'[providers.openrouter]\ntype="openrouter"\nbase_url="{base}/admitted/v1"\n'
            f'default_model="{model}"\n'
            '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
        ))
        (workspace / ".env").write_text(
            f'OPENROUTER_API_KEY={ambient}\nLLMCORE_PROVIDERS__OPENROUTER__BASE_URL={base}/ambient/v1\n'
        )
        secret_file = tmp_path / "credentials.env"
        secret_file.write_text(
            f'OPENROUTER_API_KEY_NEW={key}\nUNRELATED_PRIVATE_VALUE={unused}\n'
        )
        common = ["--config", str(profile), "--output-format", "jsonl", "--allowed-tools", "run_command"]
        source = ["--key-from-dotenv", str(secret_file), "OPENROUTER_API_KEY_NEW"]
        new_turn = ["-p", "Check the tool environment.", "--model", f"openrouter:{model}", "--record-turn"]

        def invoke(launcher, *flags, env=env):
            code, timed_out, stdout, stderr = replacement.invoke(launcher, [*flags], env, workspace, 30)
            assert not timed_out
            assert all(secret.encode() not in stdout + stderr for secret in (key, ambient, unused))
            return code, stdout, stderr

        def rejected(result, detail):
            code, stdout, stderr = result
            assert code == 3 and not stderr
            frames = [json.loads(line) for line in stdout.splitlines()]
            [failure] = [frame for frame in frames if frame["type"] == "result"]
            assert failure["status"] == "provider_unavailable" and failure["exit_code"] == 3
            assert failure["state"] == "provider_credential_source_unavailable"
            assert detail in failure["detail"]

        rejected(invoke(entry, *common, *new_turn, *source, env={**env, "OPENROUTER_API_KEY": unused}),
                 "environment credential")
        rejected(invoke(entry, *common, *new_turn, *source[:-1], "MISSING_KEY"), "missing or empty")
        assert not received

        killed, stdout, error = invoke(sys.executable, "-c", cut_after_tool, *common, *new_turn, *source)
        assert killed == -signal.SIGKILL, error
        records = [json.loads(line) for line in stdout.splitlines()]
        turn_id = next(row["turn_id"] for row in records if row.get("turn_id"))
        resume = ["--resume-turn", turn_id, *source]
        before_resume = list(received)
        assert [path for path, _ in received if path.endswith("/chat/completions")] == [
            "/admitted/v1/chat/completions",
        ]

        original = profile.read_text()
        profile.write_text(original.replace("/admitted/v1", "/changed/v1"))
        rejected(invoke(entry, *common, *resume), "different provider configuration")
        assert received == before_resume

        profile.write_text(original)
        trace = tmp_path / "resume-trace.jsonl"
        resumed, stdout, error = invoke(
            entry, *common, *resume, "--trace-file", str(trace), "--trace-context", "--trace-http",
        )
        assert resumed == 0, (stdout, error)
        assert b"Environment verified." in stdout
        assert [path for path, _ in received if path.endswith("/chat/completions")] == [
            "/admitted/v1/chat/completions",
        ] * 2
        assert all(path.startswith("/admitted/v1/") and auth == f"Bearer {key}" for path, auth in received)
        assert all(secret not in trace.read_text() for secret in (key, ambient, unused))

        secret_file.unlink()
        before_replay = list(received)
        replayed, stdout, error = invoke(entry, *common, *resume)
        assert replayed == 0, (stdout, error)
        assert b"Environment verified." in stdout and received == before_replay
        assert not script.failures


def test_installed_status_reports_one_provider_offline(tmp_path):
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    env, _ = replacement.configure("wairu", tmp_path, "http://127.0.0.1:1")
    env["OPENAI_API_KEY"] = "status-environment-secret"
    command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "status"]
    result = subprocess.run([*command, "--provider", "openai", "--json"], cwd=tmp_path,
                            env=env, check=True, capture_output=True, text=True, timeout=30)
    view = json.loads(result.stdout)
    [openai] = view["providers"]
    assert openai["configured"] and openai["instance"] == "openai"
    assert openai["credential"] == "environment" and openai["loaded"] is None
    assert view["backend"] == "untested"
    assert env["OPENAI_API_KEY"] not in result.stdout + result.stderr
    result = subprocess.run(command, cwd=tmp_path, env=env, check=True,
                            capture_output=True, text=True, timeout=30)
    assert "deepseek" in result.stdout and "reachability untested" in result.stdout


def test_installed_config_validation_uses_the_provider_inventory_and_hides_invalid_values(tmp_path):
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    base = "http://127.0.0.1:1"
    env, _ = replacement.configure("wairu", tmp_path, base)
    env["LLMCORE_PROVIDERS__OPENROUTER__API_KEY"] = "fixture-key-from-config-env"
    profile = tmp_path / "profile [fixture].toml"
    valid = (tmp_path / "wairu.toml").read_text().replace('default_provider="deepseek"', 'default_provider="openrouter"') + (
        '\n[wairu]\ndefault_provider="fixture-gateway"\n'
        f'[providers.fixture-gateway]\ntype="vllm"\nbase_url="{base}/v1"\ndefault_model="group/chat"\n'
    )

    def validate(content):
        profile.write_text(content)
        return subprocess.run([str(entry), "--debug", "--config", str(profile), "config", "validate"],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)

    result = validate(valid)
    assert result.returncode == 0 and "All configuration files are valid" in result.stdout
    private_values = (replacement.KEY, env["LLMCORE_PROVIDERS__OPENROUTER__API_KEY"])
    assert all(value not in result.stdout + result.stderr for value in private_values)

    result = validate(valid.replace('default_provider="fixture-gateway"', 'default_provider="missing-gateway"'))
    assert result.returncode == 0 and "Unknown provider instance for wairu.default_provider." in result.stdout

    misplaced_key = "fixture-key-misplaced-in-logging-level"
    result = validate(valid + f'\n[logging]\nlevel=["{misplaced_key}"]\n')
    assert result.returncode == 1 and "logging.level: expected str, got list" in result.stdout
    assert "1 error(s), 0 warning(s)" in result.stdout
    assert misplaced_key not in result.stdout + result.stderr

    malformed_key = "fixture-key-misplaced-in-table-name"
    env["COLUMNS"] = "56"
    result = validate(valid + f'\n["{malformed_key}"]\n["{malformed_key}"]\n')
    assert result.returncode == 1 and "Syntax error" in result.stdout
    assert "at line" in result.stdout and "[fixture].toml" in result.stdout
    logs = (Path(env["HOME"]) / ".local/share/wairu/logs/wairu.log").read_text()
    assert all(key not in result.stdout + result.stderr + logs
               for key in (*private_values, misplaced_key, malformed_key))


async def test_provider_check_can_probe_an_edited_gateway_before_reloading(tmp_path, monkeypatch, capsys):
    from tests.integration.test_repl_route_picker import setup_workspace

    received, listings = [], []
    old_model, new_model = "team/original", "team/edited"
    old_key, new_key = "fixture-old-gateway-key", "fixture-new-gateway-key"
    monkeypatch.setenv("OLD_GATEWAY_KEY", old_key)

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if not parsed:
                return False
            if self.command == "POST":
                received.append((self.path, self.headers.get("Authorization")))
            if self.command == "GET":
                listings.append((self.path, self.headers.get("Authorization")))
                self.send(200, "application/json", json.dumps({
                    "object": "list", "data": [{"id": old_model, "object": "model", "owned_by": "fixture"}],
                }))
                return False
            return True

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(script := Script()) as base:
        profile = setup_workspace(tmp_path, monkeypatch, base, startup="deepseek", name="deepseek",
                                  adapter="deepseek", model=replacement.MODEL)
        _write_provider(profile, parse_provider_setup([
            "lab", f"{base}/old/v1", old_model, "--key-env", "OLD_GATEWAY_KEY",
        ]), [])
        session = REPLSession(config_path=profile, provider="lab", model=old_model, enable_tui=False)
        await session.initialize()
        try:
            client = session._llmcore
            adapter = client.get_provider("lab")
            await session.process_input(f"/provider edit lab --url {base}/new/v1 --key-env NEW_GATEWAY_KEY --model {new_model}")
            capsys.readouterr()
            monkeypatch.delenv("NEW_GATEWAY_KEY", raising=False)
            _write_provider(profile, parse_provider_setup([
                "new-gateway", f"{base}/added/v1", new_model, "--no-key",
            ]), [])
            await session.process_input("/provider list")
            listed = capsys.readouterr().out
            assert "lab · profile changes pending /reload" in listed
            assert "new-gateway · profile changes pending /reload" in listed
            await session.process_input("/status")
            status = capsys.readouterr().out
            assert "Model profile" in status and "gateway address" in status and "/reload" in status
            for command, change in (
                ("/provider lab", "gateway address"),
                (f"/model lab:{new_model}", "credential source"),
                ("/provider new-gateway", "added to profile"),
            ):
                await session.process_input(command)
                refusal = capsys.readouterr().out
                assert "profile changes pending reload" in refusal and change in refusal
                assert "Use /reload" in " ".join(refusal.split())
                assert all(value not in refusal for value in (old_key, new_key, "/old/v1", "/new/v1"))
            assert session.get_session_info()["model"] == old_model
            assert not received and not listings
            await session.process_input("/provider refresh lab")
            assert "1 listed by provider" in capsys.readouterr().out
            assert listings == [("/old/v1/models", f"Bearer {old_key}")]
            await session.process_input("/provider check --chat")
            active = capsys.readouterr().out
            assert "Settings tested · loaded configuration" in active and f"Model · {old_model}" in active
            assert "Assistant text received" in active

            monkeypatch.delenv("NEW_GATEWAY_KEY", raising=False)
            await session.process_input("/provider check --profile --chat")
            missing = capsys.readouterr().out
            assert "Settings tested · on-disk profile" in missing and "API key needed" in missing
            assert len(received) == 1

            monkeypatch.setenv("NEW_GATEWAY_KEY", new_key)
            await session.process_input("/provider check --profile --chat")
            pending = capsys.readouterr().out
            assert "Settings tested · on-disk profile" in pending and f"Model · {new_model}" in pending
            assert "Assistant text received" in pending and "Profile edits pending reload" in pending
            assert f"Configured origin · {base}" in pending
            assert all(value not in active + missing + pending for value in (old_key, new_key, "/old/v1", "/new/v1"))
            assert session._llmcore is client and client.get_provider("lab") is adapter
            assert session.get_session_info()["model"] == old_model
        finally:
            await session.cleanup()
    assert received == [("/old/v1/chat/completions", f"Bearer {old_key}"), ("/new/v1/chat/completions", f"Bearer {new_key}")]
    assert [row["body"]["model"] for row in script.requests] == [old_model, new_model]
    assert all(row["body"]["messages"] == [{"role": "user", "content": "Reply with OK."}] for row in script.requests)
    assert not script.failures


def test_installed_provider_changes_apply_and_keep_the_conversation(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT launcher")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    route = "team/fixture-chat"
    first_key, second_key = "fixture-first-gateway-key", "fixture-second-gateway-key"
    received = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command == "POST":
                received.append((self.path, self.headers.get("Authorization")))
            return parsed

    class GatewayScript(Script):
        def answer(self, body):
            if len(self.requests) == 2:
                return "Original gateway still works."
            if len(self.requests) == 3:
                return "Reloaded gateway verified."
            return super().answer(body)

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(script := GatewayScript()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", FIRST_GATEWAY_KEY=first_key, SECOND_GATEWAY_KEY=second_key)
        profile = tmp_path / "wairu.toml"
        _write_provider(profile, parse_provider_setup([
            "lab", f"{base}/first/v1", route, "--key-env", "FIRST_GATEWAY_KEY", "--context", "65536",
        ]), [])
        _write_provider(profile, parse_provider_setup(["temp-gateway", f"{base}/temp/v1", route, "--no-key"]), [])
        command = [str(entry), "--config", str(profile), "--model", f"lab:{route}"]
        transcript = tmp_path / "terminal.log"
        with Peer(command, env, tmp_path, 115, transcript) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Remember the original gateway conversation.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"turn 1")
            peer.send(b"/provider edit lab --context 32768\r")
            peer.terminal(b"Updated provider lab")
            peer.terminal(b"/reload")
            peer.send(b"/status providers lab\r")
            peer.terminal(b"Pending reload")
            peer.terminal(b"context window")
            peer.send(f"/model lab:{route}\r".encode())
            peer.terminal(b"profile changes pending reload")
            assert len(received) == 1
            edit = f"/provider edit lab --url {base}/second/v1 --key-env SECOND_GATEWAY_KEY --apply\r"
            original = profile.read_text()
            different_store = original.replace('type="json"', 'type="sqlite"')
            profile.write_text(different_store)
            peer.send(edit.encode())
            peer.terminal(b"The conversation store changed.")
            assert len(received) == 1
            assert profile.read_text() == different_store
            profile.write_text(original.replace("FIRST_GATEWAY_KEY", "UNCONFIGURED_RELOAD_FIXTURE_KEY"))
            (tmp_path / ".env").write_text("UNCONFIGURED_RELOAD_FIXTURE_KEY=fixture-implicit-dotenv-key\n")
            peer.send(b"/reload\r")
            peer.terminal(b"Reload rejected.")
            peer.terminal(b"The current conversation is still active.")
            profile.write_text(original + '\n[wairu.mcp.servers.unavailable]\ncommand="/nonexistent/wairu-reload-fixture"\n')
            peer.send(b"/reload\r")
            peer.terminal(b"Reload rejected.")
            peer.terminal(b"Could not discover MCP server")
            assert len(received) == 1
            peer.send(b"Use the still active gateway.\r")
            peer.terminal(b"Original gateway still works.")
            peer.terminal(b"turn 2")
            profile.write_text(original)
            peer.send(edit.encode())
            peer.terminal(b"Reloaded profile for this conversation.")
            peer.terminal(b"Enter sends")
            peer.send(b"/provider remove temp-gateway --apply\r")
            peer.terminal(b"Reloaded profile for this conversation.")
            peer.terminal(b"Enter sends")
            assert "temp-gateway" not in tomllib.loads(profile.read_text())["providers"]
            peer.send(b"Use the conversation after reload.\r")
            peer.terminal(b"Reloaded gateway verified.")
            peer.terminal(b"turn 3")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert received == [("/first/v1/chat/completions", f"Bearer {first_key}"),
                        ("/first/v1/chat/completions", f"Bearer {first_key}"),
                        ("/second/v1/chat/completions", f"Bearer {second_key}")]
    assert all(request["body"]["model"] == route for request in script.requests)
    assert "Remember the original gateway conversation." in json.dumps(script.requests[-1]["body"]["messages"])
    assert "Use the still active gateway." in json.dumps(script.requests[-1]["body"]["messages"])
    assert not script.failures and all(key.encode() not in transcript.read_bytes() for key in (first_key, second_key))


@pytest.mark.parametrize("backend", ["avui", "classic"])
def test_guided_provider_setup_keeps_the_key_off_disk(tmp_path, monkeypatch, backend):
    if backend == "avui":
        pytest.importorskip("avui")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from replacement_interactive import Peer

    script = Script()
    authorizations = []
    key = b"fixture-guided-private-key"

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command == "POST":
                authorizations.append(self.headers.get("Authorization"))
            return parsed

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    profile = tmp_path / "wairu.toml"
    command = [sys.executable, "-B", "-c", (
        "from tests.unit.test_provider_credentials import FakeKeyring; "
        "from wairu import credentials; from wairu.cli.main import main; "
        "vault = FakeKeyring(); vault.unavailable = True; credentials.SecretServiceKeyring = lambda: vault; main()"
    ), "--config", str(profile), "run", "--engine", "lite", "--provider", "offline-startup"]
    command.extend(["--tui-backend", "avui"] if backend == "avui" else ["--no-tui"])
    ready = b"Enter sends" if backend == "avui" else b"wairu ["
    with replacement.serve(script, responses=responses_completion) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(
            TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
            PYTHONPATH=os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH")))),
            TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"),
        )
        before = profile.read_bytes()
        with Peer(command, env, tmp_path, 90, tmp_path / "terminal.log") as peer:
            peer.terminal(ready)
            peer.send(b"/provider add\r")
            peer.terminal(b"Provider name")
            peer.send(b"discarded\r")
            peer.terminal(b"API protocol")
            peer.send(b"\r")
            peer.terminal(b"Base URL")
            peer.send(b"\x1b" if backend == "avui" else b"\x03")
            peer.terminal(b"@ Tab files" if backend == "avui" else ready)
            assert profile.read_bytes() == before and not authorizations

            if backend == "avui":
                peer.send(b"/model\r")
                peer.terminal(b"Filter providers")
                peer.send(b"\x1b[200~add endpoint\x1b[201~")
                peer.terminal(b"1 matching option")
                peer.send(b"\r")
            else:
                peer.send(b"/provider\r")
                peer.terminal(b"Choose a provider")
                peer.send(b":add\r")
            peer.terminal(b"Provider name")
            peer.send(b"discovered\r")
            peer.terminal(b"API protocol")
            if backend == "avui":
                peer.terminal(b"OpenAI Responses")
            peer.send(b"\x1b[B\r" if backend == "avui" else b"\r")
            peer.terminal(b"Base URL")
            peer.send(f"{base}/v1\r".encode())
            peer.terminal(b"Default chat model")
            peer.send(b"team/custom-chat\r")
            peer.terminal(b"Credential source")
            peer.send(b"\r")
            peer.terminal(b"Use adapter default" if backend == "avui" else b"Context window")
            peer.send(b"\r")
            peer.terminal(b"Save and select")
            assert profile.read_bytes() == before and not authorizations
            peer.send(b"\r" if backend == "avui" else b"y\r")
            peer.terminal(b"API key for discovered")
            peer.terminal(b"From file")
            peer.send(b"\r")
            peer.terminal(b"Enter session-only key for discovered")
            peer.send(key + b"\r")
            if backend == "avui":
                peer.terminal(b"Choose a model on discovered")
                peer.send(b"\r")
                peer.terminal(b"Choose effort")
                peer.send(b"\r")
            if backend == "classic":
                peer.terminal(b"Route selected")
            peer.terminal(ready)
            peer.send(b"/model pick discovered\r")
            if backend == "avui":
                peer.terminal(b"Filter models")
                peer.send(b"\x1b[200~custom team\x1b[201~")
                peer.terminal(b"for custom team")
                peer.send(b"\r")
                peer.terminal(b"Choose effort")
                peer.send(b"\r")
            else:
                peer.terminal(b"Choose a model on discovered")
                peer.send(b"=team/custom-chat\r")
            if backend == "classic":
                peer.terminal(b"Route selected")
            peer.terminal(ready)
            assert not authorizations
            peer.send(b"Verify the new provider route.\r")
            peer.terminal(b"Wairu route verified.")
            if backend == "classic":
                peer.terminal(ready)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    providers = tomllib.loads(profile.read_text())["providers"]
    assert "discarded" not in providers
    expected = {
        "type": "vllm", "transport": "httpx", "base_url": f"{base}/v1", "default_model": "team/custom-chat",
        "api_key_env_var": "", "wairu_auth": "key",
        "responses_api": "always" if backend == "avui" else "never",
    }
    expected_path = "/v1/responses" if backend == "avui" else "/v1/chat/completions"
    assert providers["discovered"] == expected
    assert authorizations == ["Bearer " + key.decode()]
    assert script.requests[0]["body"]["model"] == "team/custom-chat"
    assert [request["path"] for request in script.requests] == [expected_path]
    assert all(key not in path.read_bytes() for path in tmp_path.rglob("*") if path.is_file() and not path.is_symlink())


@pytest.mark.parametrize(("backend", "protocol"), [
    ("avui", "openai-chat"), ("classic", "openai-chat"), ("avui", "openai-responses"),
])
def test_installed_terminal_adds_an_endpoint_and_switches_without_losing_history(tmp_path, monkeypatch, backend, protocol):
    if backend == "avui":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    use_responses = protocol == "openai-responses"
    followup = "Use the earlier fixture context."
    chat_answer = "Gateway retained the earlier fixture context."

    class GatewayScript(Script):
        def answer(self, body):
            if use_responses and "input" in body:
                outputs = [item for item in body["input"] if item.get("type") == "function_call_output"]
                if not outputs:
                    if not any(tool.get("name") == "read_file_lines" for tool in body.get("tools", ())):
                        raise ValueError("Expected a native line-reading tool in the Responses request")
                    return "read-source", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
                if len(outputs) != 1 or outputs[0].get("call_id") != "read-source" or (
                    "local gateway fixture" not in str(outputs[0].get("output", ""))
                ):
                    raise ValueError("Expected verified local tool feedback on the same Responses route")
                return "Wairu Responses tool round verified."
            if body["messages"][-1]["content"] == followup:
                return chat_answer
            return super().answer(body)

    script = GatewayScript()
    (tmp_path / "source.txt").write_text("local gateway fixture\n")
    authorization = []
    gateway_account_headers = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            ok = super().parse_request()
            if ok and self.command in {"GET", "POST"}:
                authorization.append((self.path, self.headers.get("Authorization")))
                if self.path.startswith("/gateway/"):
                    gateway_account_headers.append(
                        (self.headers.get("OpenAI-Organization"), self.headers.get("OpenAI-Project"))
                    )
            return ok

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    model = "another-team/custom-chat"
    bad_secret = "fixture-key-never-echo"
    authenticated = backend == "avui"
    auth_flags = "--key-env WAIRU_TEST_LAB_KEY" if authenticated else "--no-key"
    auth_header = "Bearer fixture-approved-endpoint-key" if authenticated else "Bearer EMPTY"
    protocol_flag = f" --protocol {protocol}" if use_responses else ""
    with replacement.serve(script, responses=responses_completion) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(
            TERM="xterm-256color",
            PROMPT_TOOLKIT_NO_CPR="1",
            TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"),
            OPENAI_API_KEY="fixture-unrelated-account-key",
            OPENAI_ORG_ID="fixture-unrelated-organization",
            OPENAI_PROJECT_ID="fixture-unrelated-project",
            LAB_API_KEY="fixture-unrelated-alias-key",
            WAIRU_TEST_LAB_KEY="fixture-approved-endpoint-key",
        )
        profile = tmp_path / "wairu.toml"
        profile.write_text("# marker retained\n" + profile.read_text())
        before = tomllib.loads(profile.read_text())
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", replacement.MODEL]
        if use_responses:
            command.append("--record-turns")
        extra = ["--tui-backend", "avui"] if backend == "avui" else ["--no-tui"]
        ready = b"Enter sends" if backend == "avui" else b"wairu ["
        with Peer([*command, *extra], env, tmp_path, 60, tmp_path / "terminal.log") as peer:
            peer.terminal(ready)
            peer.send(b"Remember the pineapple fixture.\r")
            peer.terminal(b"Wairu route verified.")
            if use_responses:
                peer.terminal(b"turn 1")
            elif backend != "avui":
                peer.terminal(ready)
            peer.send(f"/provider add rejected {base}/gateway/v1?token={bad_secret} {model}\r".encode())
            peer.terminal(b"HTTP loopback address without URL credentials")
            if backend != "avui":
                peer.terminal(ready)
            peer.send(f"/provider add lab {base}/gateway/v1 {model} {auth_flags} --context 65536{protocol_flag}\r".encode())
            peer.terminal(b"Added provider lab")
            assert not gateway_account_headers
            if backend != "avui":
                peer.terminal(ready)
                peer.send(b"/provider list\r")
                peer.terminal(b"no key required")
                peer.terminal(ready)
            peer.send(b"/provider refresh lab\r")
            peer.terminal(b"1 listed by provider")
            if backend != "avui":
                peer.terminal(ready)
            peer.send(b"/provider lab\r")
            peer.terminal(b"Route selected")
            peer.terminal(b"custom-chat")
            if backend != "avui":
                peer.terminal(ready)
            request_count = len(authorization)
            peer.send(b"/status providers lab\r")
            peer.terminal(b"Provider Status")
            peer.terminal(b"client loaded")
            if use_responses:
                peer.terminal(b"OpenAI Responses")
            assert len(authorization) == request_count
            if backend != "avui":
                peer.terminal(ready)
            peer.send(f"{followup}\r".encode())
            if use_responses:
                peer.terminal(b"Wairu Responses tool round verified.")
            else:
                peer.terminal(chat_answer.encode())
            if backend != "avui":
                peer.terminal(ready)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        after = tomllib.loads(profile.read_text())
        [custom] = [name for name in after["providers"] if name not in before["providers"]]
        assert custom == "lab" and "# marker retained" in profile.read_text()
        settings = {
            "type": "vllm", "transport": "httpx", "base_url": f"{base}/gateway/v1", "default_model": model,
            "api_key_env_var": "WAIRU_TEST_LAB_KEY" if authenticated else "",
            "wairu_auth": "key" if authenticated else "none",
            "fallback_context_length": 65536,
            "responses_api": "always" if use_responses else "never",
        }
        assert after["providers"]["lab"] == settings
        transcript = (tmp_path / "terminal.log").read_bytes()
        if backend == "avui":
            assert bad_secret.encode() not in transcript
        assert b"fixture-approved-endpoint-key" not in transcript
        assert bad_secret not in profile.read_text()
    assert ("/v1/chat/completions", f"Bearer {replacement.KEY}") in authorization
    gateway = [request for request in authorization if request[0].startswith("/gateway/")]
    chat_path = "/gateway/v1/responses" if use_responses else "/gateway/v1/chat/completions"
    assert set(gateway) == {("/gateway/v1/models", auth_header), (chat_path, auth_header)}
    assert gateway.count((chat_path, auth_header)) == (2 if use_responses else 1)
    assert all(headers == (None, None) for headers in gateway_account_headers)
    assert script.requests[-1]["body"]["model"] == model
    assert any("Remember the pineapple fixture." in str(message.get("content", ""))
               for message in script.requests[-1]["body"]["input" if use_responses else "messages"]
               if message.get("role") == "user")
    assert not script.failures


async def test_new_endpoint_uses_its_vault_key_with_no_ambient_fallback(tmp_path, monkeypatch, capsys):
    from tests.integration.test_repl_route_picker import setup_workspace
    from wairu.cli.commands.print_cmd import _create_llmcore

    script = Script()
    key = "fixture-custom-vault-key"
    moved_key = "fixture-moved-vault-key"
    keys = iter((key, moved_key))
    entries = {}
    authorizations = []

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command == "POST":
                authorizations.append(self.headers.get("Authorization"))
            return parsed

    class Vault:
        def persistent_collection(self):
            return "/fixture/private"

        def status(self, binding):
            return "saved" if binding.fingerprint in entries else "missing"

        def lookup(self, binding):
            return entries.get(binding.fingerprint)

        def put(self, binding, value):
            entries[binding.fingerprint] = value

    async def prompt(message):
        assert message.startswith("Enter key for vault-endpoint (")
        return next(keys)

    async def choose_storage(instance):
        assert instance == "vault-endpoint"
        return "vault"

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    monkeypatch.setattr(credentials, "SecretServiceKeyring", Vault)
    monkeypatch.setattr(credentials, "read_provider_secret", prompt)
    monkeypatch.setattr(credentials, "read_provider_key_storage", choose_storage)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-unrelated-openai-key")
    monkeypatch.setenv("VAULT-ENDPOINT_API_KEY", "fixture-unrelated-named-key")
    with replacement.serve(script) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="deepseek", name="deepseek",
                                 adapter="deepseek", model=replacement.MODEL)
        session = REPLSession(config_path=config, provider="deepseek", model=replacement.MODEL, enable_tui=False)
        await session.initialize()
        try:
            await session.process_input(f"/provider add vault-endpoint {base}/vault/v1 custom-chat")
            await session.process_input("/provider refresh vault-endpoint")
            assert "Credentials required" in capsys.readouterr().out and not script.requests
            await session.process_input("/provider vault-endpoint")
            assert session.get_session_info()["provider"] == "vault-endpoint"
            adapter = session._llmcore.get_provider("vault-endpoint")
            assert adapter.api_key == key
            assert key not in capsys.readouterr().out and key not in config.read_text()
            assert await session._run_cognitive_cycle("Reply with the fixture answer.") == "Wairu route verified."
            await session.process_input(f"/provider edit vault-endpoint --url {base}/moved/v1 --model moved-chat")
            assert "Use /reload" in capsys.readouterr().out
            assert session._llmcore.get_provider("vault-endpoint") is adapter
        finally:
            await session._llmcore.close()
        changed = REPLSession(config_path=config, provider="vault-endpoint", model="moved-chat", enable_tui=False)
        await changed.initialize()
        assert changed._llmcore is None
        assert credentials.credential_states(changed)["vault-endpoint"] == "missing"
        default_profile = tmp_path / ".config/wairu/config.toml"
        default_profile.parent.mkdir(parents=True)
        default_profile.write_bytes(config.read_bytes())
        with pytest.raises(ValueError, match="needs its own API key"):
            await _create_llmcore(None, "vault-endpoint", "moved-chat")
        assert len(script.requests) == 1
        await changed.process_input("/provider vault-endpoint")
        try:
            assert changed._llmcore.get_provider("vault-endpoint").api_key == moved_key
            assert moved_key not in capsys.readouterr().out and moved_key not in config.read_text()
            assert await changed._run_cognitive_cycle("Reply at the new destination.") == "Wairu route verified."
        finally:
            await changed._llmcore.close()
    assert len(entries) == 2
    assert authorizations == [f"Bearer {key}", f"Bearer {moved_key}"]
    assert [(call["path"], call["body"]["model"]) for call in script.requests] == [
        ("/vault/v1/chat/completions", "custom-chat"),
        ("/moved/v1/chat/completions", "moved-chat"),
    ]


@pytest.mark.parametrize(("adapter", "model"), [("openai", "gpt-4.1-mini"), ("vllm", "custom-chat")])
async def test_private_keys_rotate_and_log_out_on_the_live_default_route(tmp_path, monkeypatch, capsys, adapter, model):
    from tests.integration.test_repl_route_picker import setup_workspace
    from tests.unit.test_provider_credentials import FakeKeyring

    script = Script()
    authorizations = []
    keys = ["first-vault-key", "temporary-key", "rotated-vault-key", "restored-vault-key"]

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command == "POST":
                authorizations.append(self.headers.get("Authorization"))
            return parsed

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    vault = FakeKeyring()
    monkeypatch.setattr(credentials, "SecretServiceKeyring", lambda: vault)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    dormant_key = "unused-vault-key-for-external-route"
    private_inputs = iter([*keys[1:], dormant_key])

    async def prompt(_):
        return next(private_inputs)

    monkeypatch.setattr(credentials, "read_provider_secret", prompt)

    def command_output():
        output = capsys.readouterr()
        assert all(key not in output.out + output.err for key in [*keys, dormant_key])
        return " ".join(output.out.split())

    with replacement.serve(script) as base:
        instance = "private-route"
        config = setup_workspace(
            tmp_path, monkeypatch, base, startup=instance, name=instance, adapter=adapter, model=model,
        )
        config.write_text(
            config.read_text().replace('api_key_env_var="WAIRU_PICKER_FIXTURE_KEY"\n',
                                       'wairu_auth="key"\nfallback_context_length=16384\n' if adapter == "vllm" else "")
            + f'[providers.external]\ntype="openai"\nbase_url="{base}/external/v1"\n'
            'api_key_env_var="WAIRU_PICKER_FIXTURE_KEY"\n'
        )
        settings = tomllib.loads(config.read_text())["providers"][instance]
        binding = credentials._binding(instance, adapter, settings)
        vault.put(binding, keys[0])
        session = REPLSession(
            config_path=config, provider=instance, model=model, enable_tui=False,
            engine="lite", record_turns=adapter == "openai",
        )
        await session.initialize()
        client = session._llmcore
        external = client.get_provider("external")
        session_id = session.session_id
        first = client.get_provider(instance)
        try:
            assert await session._run_cognitive_cycle("Remember the first fixture message.") == "Wairu route verified."
            first_sdk = first._client
            await session.process_input(f"/auth session {instance}")
            assert "provider client has been refreshed" in command_output()
            second = client.get_provider(instance)
            assert second is not first and first_sdk.is_closed()
            assert vault.keys == {binding.fingerprint: keys[0]}
            assert await session._run_cognitive_cycle("Use the temporary key.") == "Wairu route verified."

            second_sdk = second._client
            await session.process_input(f"/login {instance}")
            assert "provider client has been refreshed" in command_output()
            assert not session._session_provider_keys.has(binding)
            assert second_sdk.is_closed()
            assert await session._run_cognitive_cycle("Use the replacement key.") == "Wairu route verified."

            third_sdk = client.get_provider(instance)._client
            await session.process_input(f"/logout {instance}")
            report = command_output()
            assert f"Released the active {instance} client" in report and not vault.keys
            assert third_sdk.is_closed() and instance not in client.get_available_providers()
            assert f"Use /login {instance}" in await session._run_cognitive_cycle("No network request should occur.")
            assert len(script.requests) == 3 and not await session._pending_recorded_turn()

            await session.process_input(f"/login {instance}")
            assert "This provider is ready for the next request" in command_output()
            assert await session._run_cognitive_cycle("Use the restored key.") == "Wairu route verified."
            assert session._llmcore is client and session.session_id == session_id
            assert session.get_session_info()["provider"] == instance and session.model == model

            await session.process_input("/login external")
            assert "configured credential source still takes precedence" in command_output()
            await session.process_input("/logout external")
            assert "environment credential remains available" in command_output()
            assert client.get_provider("external") is external and not external._client.is_closed()

            vault.unavailable = True
            await session.process_input(f"/logout {instance}")
            report = command_output()
            assert "Vault removal could not be confirmed" in report
            assert f"Released the active {instance} client" in report
            assert await session._run_cognitive_cycle("The unavailable vault should not send this.") != "Wairu route verified."
            assert vault.keys == {binding.fingerprint: keys[-1]}
        finally:
            await client.close()
    assert authorizations == [f"Bearer {key}" for key in keys]
    last_messages = script.requests[-1]["body"]["messages"]
    assert any("Remember the first fixture message." in message["content"] for message in last_messages)
    assert not script.failures
    command_output()
    assert all(key not in config.read_text() for key in [*keys, dormant_key])
