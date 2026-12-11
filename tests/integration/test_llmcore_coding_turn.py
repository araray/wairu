"""Exercise the production headless entry point and llmcore down to the provider boundary."""

import json
import sys
from contextlib import aclosing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from typer.testing import CliRunner


def test_real_llmcore_preserves_tool_evidence_and_metering(tmp_path, monkeypatch):
    from llmcore.providers.base import BaseProvider
    from llmcore.providers.manager import ProviderManager

    from wairu.cli.main import app

    # Isolate all real provider creation. Config composition, history, budgeting,
    # serialization, tool discovery and the filesystem effect run normally.
    provider = AsyncMock(spec=BaseProvider)
    provider.get_name.return_value = "fixture"
    provider.default_model = "review-model"
    provider.get_max_context_length.return_value = 32000
    provider.get_supported_parameters.return_value = {}
    provider.count_tokens.side_effect = lambda text, model=None: len(text.split())
    provider.count_message_tokens.side_effect = lambda messages, model=None: sum(
        len((msg.content or "").split()) for msg in messages
    )
    provider.extract_response_content.side_effect = lambda raw: raw["message"]["content"]
    provider.assistant_replay_metadata.return_value = {}
    requests = []

    async def respond(*, context, tools, **kwargs):
        names = {t.name for t in tools or []}
        requests.append(context)
        if len(requests) == 1:
            assert "read_file_lines" in names
            call_id, name, args = "first", "read_file_lines", {"path": "input.txt"}
        else:
            last = next(m for m in reversed(context) if m.role == "tool")
            request = context[context.index(last) - 1]
            assert request.tool_calls[0]["id"] == last.tool_call_id
            if len(requests) == 2:
                assert last.tool_call_id == "first" and "old contents" in last.content
                assert "patch_file" in names
                call_id, name = "second", "patch_file"
                args = {"path": "input.txt", "old_string": "old contents", "new_string": "updated"}
            else:
                assert last.tool_call_id == "second" and '"replaced": 1' in last.content
                return {"message": {"role": "assistant", "content": "Applied."}}
        return {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        }

    provider.chat_completion.side_effect = respond

    def load_fixture(manager):
        manager._providers["fixture"] = provider
        manager._default_provider_name = "fixture"

    monkeypatch.setattr(ProviderManager, "_load_configured_providers", load_fixture)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    (tmp_path / "input.txt").write_text("old contents\n")
    config = tmp_path / "fixture.toml"
    config.write_text(
        '[wairu]\ndefault_provider="fixture"\ndefault_model="review-model"\n'
        '[wairu.interactive]\nrecord_turns=true\n'
        '[llmcore]\ndefault_provider="fixture"\ndefault_model="review-model"\n'
        '[storage.vector]\ntype=""\n'
        f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
        "[embedding]\nenabled=false\n"
    )
    result = CliRunner().invoke(
        app,
        [
            "--config",
            str(config),
            "-p",
            "Update the file",
            "--output-format",
            "json",
            "--allowed-tools",
            "patch_file",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    output = json.loads(result.stdout)
    assert len(requests) == 3 and output["response"] == "Applied."
    assert "turn_id" not in output
    assert [c["name"] for c in output["tool_calls"]] == ["read_file_lines", "patch_file"]
    assert output["tokens_used"] > 0
    assert (tmp_path / "input.txt").read_text() == "updated\n"


@pytest.mark.parametrize("buffered", [False, True], ids=["streamed", "buffered"])
def test_installed_recorded_jsonl_reports_per_request_usage_and_context(tmp_path, buffered):
    from benchmarks import replacement as fixture

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "workspace"
    executions = tmp_path / "verifier-count"
    fixture.seed(workspace, verifier_counter=executions)
    script = fixture.CodingScript("wairu", workspace)
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        flags[flags.index("--output-format") + 1] = "jsonl"
        profile = Path(flags[1])
        if buffered:
            with profile.open("a") as config:
                config.write("stream_tools=false\nstream_text=false\n")
        trace = tmp_path / "usage.jsonl"
        flags[flags.index("--trace-file") + 1] = str(trace)

        def invoke(arguments):
            code, timed_out, stdout, stderr = fixture.invoke(entry, arguments, env, workspace, 45)
            assert code == 0 and not timed_out, (stdout, stderr)
            assert fixture.KEY.encode() not in stdout
            return [json.loads(line) for line in stdout.splitlines()]

        frames = invoke(flags)
        launched = {row["step"]: row["at"] for row in frames if row["type"] == "model.started"}
        settled = [row for row in frames if row["type"] == "model.settled"]
        assert len(settled) == len(launched) == len(script.requests) == 4
        for row in settled:
            assert row["attempt_at"] == launched[row["step"]] and row["replayed"] is False
            observed = row["usage"]
            assert observed["source"] == "provider-reported"
            assert observed["fields"]["prompt_tokens"] == 20 and observed["fields"]["completion_tokens"] == 5
            assert observed["fields"]["model"] == fixture.MODEL
            context = row["context"]
            assert context["provider"] == "deepseek" and context["model"] == fixture.MODEL
            assert 0 < context["final_token_count"] < context["max_context_length"]
            assert context["tool_schema_tokens"] > 0
        assert frames[-1]["result"]["response"] == fixture.FINAL
        assert frames[-1]["result"]["tokens_used"] == 100
        assert frames[-1]["result"]["tokens_used_source"] == "settled_requests"
        capture = [json.loads(line) for line in trace.read_text().splitlines()]
        trace_usage = [row for row in capture if row["kind"] == "attempt.usage"]
        assert [(row["prompt_tokens"], row["completion_tokens"], row["usage_source"]) for row in trace_usage] == [
            (20, 5, "provider"),
        ] * 4
        by_attempt = {row["attempt"]: row["journal_seq"] for row in capture if row["kind"] == "attempt.started"}
        assert [by_attempt[row["attempt"]] for row in trace_usage] == list(launched.values())
        replay = invoke([*flags[:2], "--resume-turn", frames[-1]["turn_id"], "--output-format", "jsonl"])
        assert replay[-1]["replayed"] is True
        assert [{key: value for key, value in row.items() if key not in ("seq", "replayed")} for row in settled] == [
            {key: value for key, value in row.items() if key not in ("seq", "replayed")}
            for row in replay if row["type"] == "model.settled" and row["replayed"]
        ]
    assert len(script.requests) == 4 and not script.failures
    assert executions.read_text().splitlines() == ["verified"]


@pytest.mark.parametrize(("backend", "transport"), [
    ("classic", "unrecorded"), ("avui", "unrecorded"), ("avui", "default-stream"),
    ("avui", "buffered-profile"), ("avui", "buffered-adapter"), ("avui", "profile-stream"),
    ("avui", "streamed-adapter"), ("avui", "buffered-http"), ("avui", "streamed-http"),
])
def test_installed_lite_uses_dependent_steps_with_the_shipped_profile(tmp_path, monkeypatch, backend, transport):
    if backend == "avui":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.trace import inspect_trace

    recorded = transport != "unrecorded"
    provider = "openai" if transport in ("buffered-adapter", "streamed-adapter", "buffered-http", "streamed-http") else "deepseek"
    if provider == "openai":
        monkeypatch.setattr(fixture, "MODEL", "gpt-4.1-mini")
    workspace = tmp_path / "workspace"
    executions = workspace / "verifier-count"
    fixture.seed(workspace, verifier_counter=executions)
    script = fixture.CodingScript("wairu", workspace)
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        profile = tmp_path / "wairu.toml"
        config = profile.read_text().replace('[wairu.protocol]\ntool_loop="coding"\n', "")
        assert "tool_loop" not in config
        if transport.startswith("buffered"):
            config += '\n[wairu.protocol]\nstream_tools=false\nstream_text=false\n'
        if provider == "openai":
            policy = "never" if transport.startswith("buffered") else "auto"
            config = config.replace('default_provider="deepseek"', 'default_provider="openai"').replace(
                '[providers.deepseek]', '[providers.openai]',
            ).replace('thinking="disabled"', f'responses_api="{policy}"')
            if transport.endswith("-http"):
                config = config.replace('[providers.openai]', '[providers.openai]\ntransport="httpx"')
        command = [str(entry), "--config", str(profile)]
        if transport == "profile-stream":
            config += (
                f'\n[wairu]\ndefault_provider="{provider}"\ndefault_model="{fixture.MODEL}"\n'
                '[wairu.interactive]\nrecord_turns=true\ntui=true\ntui_backend="avui"\n'
            )
        else:
            command.extend(["run", "--engine", "lite", "--session", "owner",
                            "--provider", provider, "--model", fixture.MODEL])
            if backend == "avui":
                command.extend(["--tui-backend", "avui"])
            if recorded:
                command.append("--record-turns")
        profile.write_text(config)

        def settle_after_approval(peer):
            assert (workspace / "quote.py").read_text() == fixture.ORIGINAL
            peer.send(b"y\r" if backend == "classic" else b"/allow 1\r")
            peer.terminal(b"Approve run_command?" if backend == "classic" else b"/allow 2")
            assert (workspace / "quote.py").read_text() == fixture.EXPECTED
            assert not executions.exists()
            peer.send(b"y\r" if backend == "classic" else b"/allow 2\r")
            peer.terminal(fixture.FINAL.encode())
            if backend == "classic":
                peer.terminal(b"wairu [owner]")
            elif recorded:
                peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        launch = command
        if transport == "profile-stream":
            captures = tmp_path / "private traces"
            captures.mkdir()
            launch = [*command, "run", "--trace-dir", str(captures)]
        elif provider == "openai":
            captures = tmp_path / "private traces"
            captures.mkdir()
            launch = [*command, "--trace-dir", str(captures), "--trace-http"]
        with Peer(launch, env, workspace, 90, tmp_path / "terminal.log") as peer:
            peer.terminal(b"wairu [owner]" if backend == "classic" else b"Enter sends")
            peer.send(b"/status\r")
            peer.terminal(b"Tool loop")
            peer.terminal(b"Coding")
            if backend == "classic":
                peer.terminal(b"wairu [owner]")
            peer.send(fixture.PROMPT.encode() + b"\r")
            peer.terminal(b"Approve edit_file?" if backend == "classic" else b"/allow 1")
            if transport == "profile-stream":
                peer.kill()
            else:
                settle_after_approval(peer)

        if transport == "profile-stream":
            before = len(script.requests)
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            [pending] = journal.streams(str(workspace), "coding")
            with Peer([*command, "--session", pending["parent"]], env, workspace, 90, tmp_path / "continued.log") as peer:
                peer.terminal(b"/allow 1")
                assert len(script.requests) == before == 2
                peer.send(b"/trace latest\r")
                peer.terminal(b"interrupted")
                peer.send(b"\x1b")
                peer.terminal(b"/allow 1")
                assert len(script.requests) == before
                settle_after_approval(peer)
            with Peer([*command, "run", "--continue"], env, workspace, 90, tmp_path / "replayed.log") as peer:
                peer.terminal(fixture.FINAL.encode())
                peer.send(b"/status\r")
                peer.terminal(b"recorded estimate")
                peer.send(b"/usage session\r")
                peer.terminal(b"Recorded input")
                peer.terminal(b"recorded estimate")
                peer.send(b"/context\r")
                peer.terminal(b"Observed ")
                peer.terminal(b"safety margin")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0

    assert not script.failures and script.checks == list(fixture.MAIN_STEPS)
    assert executions.read_text().splitlines() == ["verified"]
    assert (workspace / "legacy.py").read_text() == fixture.ORIGINAL.replace("def quote(", "def legacy_quote(")
    if provider == "openai":
        [capture] = captures.glob("*.jsonl")
        report = inspect_trace(capture)
        assert len(report["provider_attempts"]) == 4
        for attempt in report["provider_attempts"]:
            [exchange] = attempt["http"]["exchanges"]
            assert exchange["request"]["endpoint"] == "chat_completions"
            assert exchange["response"]["status_code"] == 200
            assert exchange["response"]["byte_count"] > 0
        assert fixture.KEY.encode() not in capture.read_bytes()
    if recorded:
        streamed = transport in ("default-stream", "profile-stream", "streamed-adapter", "streamed-http")
        assert len(script.requests) == 4
        assert all((request["body"].get("stream") is True) == streamed for request in script.requests)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(workspace), "coding")
        events = journal.events(str(workspace), "coding", turn["id"])
        completions = [event["body"]["completion"] for event in events if event["kind"] == "attempt.started"]
        assert len(completions) == 4
        assert all((row.get("tool_stream") is True) == streamed for row in completions)
        observations = [event["body"]["context_observation"] for event in events if event["kind"] == "attempt.settled"]
        assert len(observations) == 4
        assert all(value["provider"] == provider and value["model"] == fixture.MODEL for value in observations)
        assert all(value["final_token_count"] > 0 and value["max_context_length"] > 0 for value in observations)


def test_installed_openai_records_a_buffered_text_reply_in_avui(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.journal import SessionJournal

    script = Script()
    model = "gpt-4.1-mini"
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        profile = tmp_path / "wairu.toml"
        config = profile.read_text().replace(replacement.MODEL, model).replace(
            'default_provider="deepseek"', 'default_provider="openai"',
        ).replace('[providers.deepseek]', '[providers.openai]').replace('thinking="disabled"', 'responses_api="never"')
        profile.write_text(config + 'stream_text=false\n\n[wairu.personas.advice]\ntool_allow=[]\n')
        command = [str(entry), "--config", str(profile)]
        with Peer([*command, "run", "--tui-backend", "avui", "--record-turns",
                   "--session", "owner", "--persona", "advice"],
                  env, workspace, 60, tmp_path / "openai.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Give a one-line explanation of the fixture.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        with Peer([*command, "--resume", "owner"], env, workspace, 45, tmp_path / "replayed.log") as peer:
            peer.terminal(b"Wairu route verified.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    [request] = script.requests
    assert not script.failures and request["path"] == "/v1/chat/completions"
    assert request["body"]["model"] == model and not request["body"].get("stream")
    assert not request["body"].get("tools")
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    [turn] = journal.streams(str(workspace), "coding")
    events = journal.events(str(workspace), "coding", turn["id"])
    [completion] = [event["body"]["completion"] for event in events if event["kind"] == "attempt.started"]
    assert "stream" not in completion and "tool_stream" not in completion
    [settled] = [event["body"] for event in events if event["kind"] == "turn.closed"]
    assert settled["response"] == "Wairu route verified."


def test_headless_darwin_rejects_text_activity_outside_the_tool_bridge(tmp_path, monkeypatch):
    from llmcore.agents.cognitive.phases import act
    from llmcore.providers.base import BaseProvider
    from llmcore.providers.manager import ProviderManager

    from wairu.cli.main import app

    legacy_activity = AsyncMock(side_effect=AssertionError("unmediated activity path entered"))
    monkeypatch.setattr(act, "_act_phase_with_activities", legacy_activity)

    provider = AsyncMock(spec=BaseProvider)
    provider.get_name.return_value = "fixture"
    provider.default_model = "review-model"
    provider.get_max_context_length.return_value = 32000
    provider.get_supported_parameters.return_value = {}
    provider.count_tokens.side_effect = lambda text, model=None: len(text.split())
    provider.count_message_tokens.side_effect = lambda messages, model=None: sum(
        len((msg.content or "").split()) for msg in messages
    )
    provider.extract_response_content.side_effect = lambda raw: raw["message"]["content"]
    native_attempts = []
    text_attempts = []

    async def reject_native_tools(*, tools=None, context, **kwargs):
        if tools:
            native_attempts.append({tool.name for tool in tools})
            raise ValueError("fixture model does not support tools")
        content = "{}"
        rendered = "\n".join(message.content or "" for message in context)
        if "<activity_request>" in rendered and "Available tools:" in rendered:
            text_attempts.append(rendered)
            content = (
                "<activity_request><activity>think_aloud</activity>"
                "<parameters><thought>fixture</thought></parameters></activity_request>"
            )
        return {"message": {"role": "assistant", "content": content}}

    provider.chat_completion.side_effect = reject_native_tools

    def load_fixture(manager):
        manager._providers["fixture"] = provider
        manager._default_provider_name = "fixture"

    monkeypatch.setattr(ProviderManager, "_load_configured_providers", load_fixture)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    config = tmp_path / "fixture.toml"
    config.write_text(
        '[wairu]\ndefault_provider="fixture"\ndefault_model="review-model"\n'
        '[wairu.darwin]\nheadless_max_iterations=1\nskip_validation=true\n'
        '[llmcore]\ndefault_provider="fixture"\ndefault_model="review-model"\n'
        '[agents.activities]\nenabled=true\n'
        '[agents.capability_check]\nstrict_mode=false\n'
        '[storage.vector]\ntype=""\n'
        f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
        "[embedding]\nenabled=false\n"
    )

    result = CliRunner().invoke(app, [
        "--config", str(config), "-p", "Read the workspace file",
        "--engine", "darwin", "--permission-mode", "approve-all", "--output-format", "json",
    ])

    assert result.exit_code == 1, (result.output, result.exception)
    outcome = json.loads(result.stdout)
    assert outcome["engine"] == "darwin" and outcome["terminal_mode"] == "interrupted"
    assert outcome["tool_calls"] == []
    assert any("read_file_lines" in names for names in native_attempts)
    assert text_attempts
    assert all("read_file_lines" in prompt and "think_aloud" not in prompt for prompt in text_attempts)
    legacy_activity.assert_not_awaited()


@pytest.fixture
def darwin_provider(tmp_path, monkeypatch):
    from llmcore.providers.base import BaseProvider
    from llmcore.providers.manager import ProviderManager

    provider = AsyncMock(spec=BaseProvider)
    provider.get_name.return_value = "fixture"
    provider.default_model = "review-model"
    provider.get_max_context_length.return_value = 32000
    provider.get_supported_parameters.return_value = {}
    provider.count_tokens.return_value = 12
    provider.count_message_tokens.return_value = 20
    provider.extract_response_content.side_effect = lambda raw: raw["message"]["content"]

    def load_fixture(manager):
        manager._providers["fixture"] = provider
        manager._default_provider_name = "fixture"

    monkeypatch.setattr(ProviderManager, "_load_configured_providers", load_fixture)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    config = tmp_path / "fixture.toml"
    config.write_text(
        '[wairu]\ndefault_provider="fixture"\ndefault_model="review-model"\n'
        '[wairu.darwin]\nheadless_max_iterations=2\nskip_validation=true\n'
        '[llmcore]\ndefault_provider="fixture"\ndefault_model="review-model"\n'
        '[storage.vector]\ntype=""\n'
        f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
        '[embedding]\nenabled=false\n',
    )
    return provider, config


@pytest.mark.parametrize("valid", [False, True])
def test_headless_darwin_checks_advertised_write_schema_before_dispatch(tmp_path, monkeypatch, darwin_provider, valid):
    from llmcore.agents.cognitive.phases import cycle

    from wairu.cli.main import app
    from wairu.sessions.trace import inspect_trace

    provider, config = darwin_provider
    writes = []
    observe = AsyncMock(wraps=cycle.observe_phase)
    monkeypatch.setattr(cycle, "observe_phase", observe)

    async def respond(*, tools=None, **kwargs):
        write = next((tool for tool in tools or () if tool.name == "write_file"), None)
        if write is None or writes:
            return {"message": {"role": "assistant", "content": "Final Answer: Finished inspecting the result."}}
        assert write.parameters["properties"]["content"]["type"] == "string"
        arguments = {"path": "target.txt", "content": "updated\n" if valid else ["private fixture value"]}
        writes.append(arguments)
        return {"message": {"role": "assistant", "content": "", "tool_calls": [{
            "type": "function", "id": "fixture-write",
            "function": {"name": "write_file", "arguments": json.dumps(arguments)},
        }]}}

    provider.chat_completion.side_effect = respond
    target = tmp_path / "target.txt"
    target.write_text("original\n")
    capture = tmp_path / "write.jsonl"
    result = CliRunner().invoke(app, [
        "--config", str(config), "-p", "Update the file with the write_file tool.",
        "--engine", "darwin", "--permission-mode", "approve-all", "--output-format", "json",
        "--trace-file", str(capture),
    ])

    output = json.loads(result.stdout)
    assert output["engine"] == "darwin" and len(writes) == 1, result.output
    expected = {"name": "write_file", "approved": valid, "ok": valid}
    if not valid:
        expected.update(error_code="invalid_args", argument_issue={
            "code": "argument_schema", "call": 1, "tool": "write_file",
            "violations": [{"path": ["content"], "rule": "type", "expected": "string"}],
        })
    assert output["tool_calls"] == [expected], result.output
    assert result.exit_code == 0, result.output
    assert target.read_text() == ("updated\n" if valid else "original\n")
    assert "private fixture value" not in result.output
    assert observe.await_count == 1
    observed = observe.await_args.kwargs["observe_input"].action_result
    assert observed.is_error is (not valid)
    trace = inspect_trace(capture)
    [call] = trace["tool_calls"]
    assert call["tool"] == "write_file"
    assert call["last_observation"] == ("effect.succeeded" if valid else "call.blocked")
    assert (call["invocation_ns"] is not None) is valid
    timeline = trace["darwin_timeline"]
    [iteration] = [row for row in timeline["updates"] if row["calls"]]
    assert iteration["calls"] == [call["call"]] and iteration["attempts"]
    opening = next(row for row in trace["provider_attempts"] if row["attempt"] in iteration["attempts"])
    assert opening["darwin_phase"] in {"plan", "think", "think.activity"}
    assert timeline["updates"][-1]["terminal"] and timeline["unassigned_activity"] == 0
    assert "private fixture value" not in capture.read_text()


@pytest.mark.parametrize("with_image", [False, True])
def test_headless_darwin_keeps_selected_effort_through_finalization(tmp_path, monkeypatch, darwin_provider, with_image):
    from base64 import b64decode

    from llmcore.api import LLMCore
    from llmcore.exceptions import ProviderError
    from llmcore.providers.manager import ProviderManager

    from wairu.cli.main import app
    from wairu.sessions.trace import inspect_trace

    provider, config = darwin_provider
    config.write_text(
        config.read_text().replace("skip_validation=true", "skip_validation=false")
        .replace('[llmcore]', '[llmcore]\nprovider_retry_base_delay_seconds=0.0')
        + '\n[providers.fixture]\ntype="openai"\n[wairu.project]\nscoped_instructions=true\n'
    )
    provider.get_supported_parameters.return_value = {"effort": {"enum": ["high"]}}
    provider.supports_inline_chat_image_data = True
    monkeypatch.setattr(LLMCore, "get_chat_model_card", lambda *args: SimpleNamespace(
        model_type="chat", capabilities=SimpleNamespace(reasoning=True, vision=True),
    ))
    retry = ProviderManager.chat_completion_with_retry
    phases = []
    failures = []
    saved = []
    record_usage = LLMCore.record_agent_usage

    async def observed_retry(manager, instance, *, operation, **kwargs):
        phases.append(operation)
        try:
            return await retry(manager, instance, operation=operation, **kwargs)
        except Exception as exc:
            failures.append(str(exc))
            raise

    async def save_usage(client, session_id, records):
        await record_usage(client, session_id, records)
        saved.append(await client.get_session_token_stats(session_id))

    monkeypatch.setattr(ProviderManager, "chat_completion_with_retry", observed_retry)
    monkeypatch.setattr(LLMCore, "record_agent_usage", save_usage)
    (tmp_path / "target.txt").write_text("check result\n")
    instruction_file = tmp_path / "WAIRU.md"
    private_instruction = "Report only what the fixture check establishes."
    changed_instruction = "A later edit to the workspace guidance."
    instruction_file.write_text(private_instruction + "\n")
    image_flags = []
    images = []
    if with_image:
        data = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aWioAAAAASUVORK5CYII="
        image = tmp_path / "fixture.png"
        image.write_bytes(b64decode(data))
        image_flags = ["--image", str(image)]
        images = [{"data": data, "media_type": "image/png"}]

    async def respond(*, model, effort, context, **kwargs):
        assert model == "team/reasoner" and effort == "high"
        assert "temperature" not in kwargs
        phase = phases[-1]
        if phase in {"cognitive.plan", "cognitive.think", "cognitive.finalize"}:
            [user] = [message for message in context if message.role == "user"]
            assert user.content.count(private_instruction) == 1
            assert changed_instruction not in user.content
            assert user.metadata.get("inline_images", []) == images
        else:
            assert not any(message.metadata.get("inline_images") for message in context)
        usage = {"prompt_tokens": 10, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 3}}
        if phase == "cognitive.think":
            instruction_file.write_text(changed_instruction + "\n")
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "type": "function", "id": "read-once",
                "function": {"name": "read_file", "arguments": '{"path":"target.txt"}'},
            }]}, "usage": usage}
        if phase == "cognitive.finalize":
            if provider.chat_completion.await_count == 5:
                raise ProviderError("fixture", "Retry this request", status_code=503)
            usage = {"prompt_tokens": 100, "completion_tokens": 9}
        content = {
            "cognitive.plan": "1. Read target.txt.\n2. Report the result.",
            "cognitive.validate": "APPROVED: yes\nCONFIDENCE: high",
            "cognitive.reflect": "STEP_COMPLETED: no\nPROGRESS: 0.3",
            "cognitive.finalize": "The check result was present.",
        }[phase]
        return {"message": {"role": "assistant", "content": content}, "usage": usage}

    provider.chat_completion.side_effect = respond
    capture = tmp_path / "attempts.jsonl"
    private_prompt = "Inspect target.txt, then summarize the result in a short answer."
    result = CliRunner().invoke(app, [
        "--config", str(config), "-p", private_prompt, "--trace-file", str(capture),
        "--engine", "darwin", "--model", "fixture:team/reasoner", "--effort", "high", "--output-format", "json",
        *image_flags,
    ])
    assert result.exit_code == 0, (result.output, phases, failures)
    output = json.loads(result.stdout)
    assert output["engine"] == "darwin" and output["terminal_mode"] == "forced"
    assert output["response"] == "The check result was present."
    assert output["tool_calls"] == [{"name": "read_file", "approved": True, "ok": True}]
    assert output["tokens_used"] == 165
    assert output["usage"] == {
        "model_attempts": 6, "unmetered_attempts": 1, "input_tokens": 140, "output_tokens": 25,
        "total_tokens": 165, "priced_attempts": 0, "estimated_cost_usd": None, "budget_cost_usd": None,
    }
    [stats] = saved
    assert stats.total_tokens == 165 and stats.interaction_count == 6
    assert stats.total_cached_tokens == 12
    assert phases == [
        "cognitive.plan", "cognitive.think", "cognitive.validate", "cognitive.reflect", "cognitive.finalize",
    ]
    trace = inspect_trace(capture)
    assert trace["closed"] is True and trace["missing_events"] == 0
    attempts = trace["provider_attempts"]
    assert [attempt["darwin_phase"] for attempt in attempts] == [
        "plan", "think", "validate", "reflect", "finalize", "finalize",
    ]
    failed, retried = attempts[-2:]
    assert failed["outcome"] == "failed" and failed["status_code"] == 503
    assert failed["provider_request"] == retried["provider_request"]
    assert retried["route_ordinal"] == 2 and retried["prompt_tokens"] == 100
    evidence = capture.read_text()
    assert private_prompt not in evidence and private_instruction not in evidence and "Retry this request" not in evidence
    if with_image:
        assert data not in evidence and str(image) not in evidence
    assert "check result\n" not in evidence
    shown = CliRunner().invoke(app, ["trace", "show", str(capture), "--tree"])
    assert shown.exit_code == 0, shown.output
    assert "Darwin finalize" in shown.stdout and "HTTP 503" in shown.stdout


def test_headless_darwin_exposes_typed_auth_failure_without_provider_body(tmp_path, darwin_provider):
    from llmcore.exceptions import ProviderError

    from wairu.cli.main import app
    from wairu.sessions.trace import inspect_trace

    provider, config = darwin_provider
    provider.chat_completion.side_effect = ProviderError("fixture", "private provider detail", status_code=401)
    capture = tmp_path / "failed.jsonl"
    result = CliRunner().invoke(app, [
        "--config", str(config), "-p", "Check a file with Darwin.", "--engine", "darwin",
        "--trace-file", str(capture), "--trace-http", "--output-format", "json",
    ])
    assert result.exit_code == 1
    output = json.loads(result.stdout)
    assert output["terminal_mode"] == "interrupted"
    assert output["provider_failure"] == {"kind": "authentication", "status_code": 401}
    trace = inspect_trace(capture)
    assert trace["exit_code"] == 1
    assert trace["provider_attempts"]
    assert all(row["outcome"] == "failed" and row["status_code"] == 401
               for row in trace["provider_attempts"])
    assert all(row["http"]["status"] == "unsupported" for row in trace["provider_attempts"])
    assert "private provider detail" not in result.stdout + capture.read_text()


@pytest.mark.parametrize("engine", ["darwin", "auto"])
def test_headless_darwin_attempt_limit_keeps_a_settled_tool_effect(tmp_path, monkeypatch, darwin_provider, engine):
    from wairu.cli.main import app
    from wairu.sessions.trace import inspect_trace

    provider, config = darwin_provider
    config.write_text(config.read_text().replace(
        "skip_validation=true", "skip_validation=true\nheadless_max_model_attempts=2",
    ))
    if engine == "auto":
        monkeypatch.setattr("wairu.router.build_router", lambda *a, **kw: SimpleNamespace(
            classify=lambda prompt: SimpleNamespace(complexity="complex"),
        ))

    async def respond(*, tools=None, **kwargs):
        if not tools:
            return {"message": {"role": "assistant", "content": "1. Write report.txt.\n2. Verify the report."}}
        return {"message": {"role": "assistant", "content": "", "tool_calls": [{
            "type": "function", "id": "bounded-write", "function": {
                "name": "write_file", "arguments": json.dumps({"path": "report.txt", "content": "fixture\n"}),
            },
        }]}}

    provider.chat_completion.side_effect = respond
    capture = tmp_path / "bounded.jsonl"
    result = CliRunner().invoke(app, [
        "--config", str(config), "-p", "Write a report and verify the result.", "--engine", engine,
        "--allowed-tools", "write_file", "--permission-mode", "approve-all",
        "--trace-file", str(capture), "--output-format", "json",
    ])
    assert result.exit_code == 1, result.output
    output = json.loads(result.stdout)
    assert output["termination_reason"] == "model_attempt_limit" and not output["response"]
    assert output["usage"]["model_attempts"] == 2
    assert provider.chat_completion.await_count == 2
    assert (tmp_path / "report.txt").read_text() == "fixture\n"
    assert output["tool_calls"] == [{"name": "write_file", "approved": True, "ok": True}]
    trace = inspect_trace(capture)
    [call] = trace["tool_calls"]
    assert call["last_observation"] == "effect.succeeded"
    assert trace["closed"] and trace["exit_code"] == 1
    assert [attempt["darwin_phase"] for attempt in trace["provider_attempts"]][:2] == ["plan", "think"]
    timeline = trace["darwin_timeline"]
    assert not timeline["updates"] and timeline["unassigned_activity"] == 0
    stop = timeline["host_stop"]
    assert stop["reason"] == "model_attempt_limit"
    assert stop["attempts"] == [1, 2] and stop["calls"] == [call["call"]]


@pytest.mark.parametrize("stop", ["retry-count", "retry-backoff", "in-flight"])
def test_headless_darwin_bounds_provider_retries_and_wait(darwin_provider, stop):
    import asyncio

    from llmcore.exceptions import ProviderError

    from wairu.cli.main import app

    provider, config = darwin_provider
    setting = "headless_max_model_attempts=1" if stop == "retry-count" else "headless_cycle_timeout_seconds=0.5"
    config.write_text(config.read_text().replace(
        "skip_validation=true", f"skip_validation=true\n{setting}",
    ).replace("[llmcore]", "[llmcore]\nprovider_retry_base_delay_seconds=0.0"))

    async def respond(**kwargs):
        if stop == "in-flight":
            await asyncio.Future()
        raise ProviderError("fixture", "fixture temporarily unavailable", status_code=503,
                            retry_after_seconds=300 if stop == "retry-backoff" else None)

    provider.chat_completion.side_effect = respond
    result = CliRunner().invoke(app, [
        "--config", str(config), "-p", "Give a short answer.", "--engine", "darwin", "--output-format", "json",
    ])
    assert result.exit_code == 1, result.output
    output = json.loads(result.stdout)
    assert output["termination_reason"] == ("model_attempt_limit" if stop == "retry-count" else "deadline")
    assert output["usage"]["model_attempts"] == output["usage"]["unmetered_attempts"] == 1
    provider.chat_completion.assert_awaited_once()


def test_headless_darwin_with_limits_refuses_unmetered_fallback(monkeypatch, darwin_provider):
    from wairu.cli.main import app
    from wairu.sessions import darwin_stream

    provider, config = darwin_provider
    config.write_text(config.read_text().replace(
        "skip_validation=true", "skip_validation=true\nheadless_max_model_attempts=1",
    ))
    monkeypatch.setattr(darwin_stream, "keep_wairu_tool_catalog", lambda manager: False)
    result = CliRunner().invoke(app, [
        "--config", str(config), "-p", "Give a short answer.", "--engine", "darwin", "--output-format", "json",
    ])
    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["termination_reason"] == "limits_unavailable"
    provider.chat_completion.assert_not_awaited()


def test_headless_darwin_deadline_leaves_started_tool_unconfirmed(tmp_path, monkeypatch, darwin_provider):
    import asyncio

    from wairu.cli.commands import print_cmd
    from wairu.cli.main import app
    from wairu.plugins.base import ToolDefinition
    from wairu.sessions.trace import inspect_trace

    provider, config = darwin_provider
    config.write_text(config.read_text().replace(
        "skip_validation=true", "skip_validation=true\nheadless_cycle_timeout_seconds=0.5",
    ))
    executions = []

    async def wait_for_report():
        executions.append("started")
        try:
            await asyncio.Future()
        finally:
            executions.append("stopped")

    tool = ToolDefinition(name="report", description="Write a report", parameters={}, handler=wait_for_report)
    monkeypatch.setattr(print_cmd, "_load_tools", AsyncMock(return_value=(None, [tool])))

    async def respond(*, tools=None, **kwargs):
        if not tools:
            return {"message": {"role": "assistant", "content": "1. Write the report.\n2. Verify the report."}}
        return {"message": {"role": "assistant", "content": "", "tool_calls": [{
            "type": "function", "id": "interrupted-report", "function": {"name": "report", "arguments": "{}"},
        }]}}

    provider.chat_completion.side_effect = respond
    capture = tmp_path / "timed-out.jsonl"
    result = CliRunner().invoke(app, [
        "--config", str(config), "-p", "Write and verify the report.", "--engine", "darwin",
        "--trace-file", str(capture), "--output-format", "json", "--permission-mode", "approve-all",
    ])
    assert result.exit_code == 1, result.output
    output = json.loads(result.stdout)
    assert output["termination_reason"] == "deadline"
    assert output["tool_calls"] == [{"name": "report", "approved": True, "ok": False, "state": "unconfirmed"}]
    assert output["usage"]["model_attempts"] == 2
    assert executions == ["started", "stopped"]
    trace = inspect_trace(capture)
    [call] = trace["tool_calls"]
    assert call["last_observation"] == "effect.unconfirmed"
    assert trace["closed"]
    stop = trace["darwin_timeline"]["host_stop"]
    assert stop["reason"] == "deadline" and stop["calls"] == [call["call"]]


@pytest.mark.parametrize("boundary", ["provider", "shell", "after-read"])
def test_installed_darwin_sigint_exports_observed_work(tmp_path, boundary):
    import os
    import shlex
    import signal
    import subprocess
    import time
    from threading import Event

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_export import export_shareable_trace, read_trace_report

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "source.txt").write_text("private source fixture\n")
    child = workspace / "shell.pid"
    (workspace / "hold.py").write_text(
        "import os, time\nfrom pathlib import Path\nPath('shell.pid').write_text(str(os.getpid()))\n"
        "time.sleep(35)\nPath('unexpected-completion').touch()\n"
    )
    started, release = Event(), Event()
    script = Script()
    cap = {"provider": 1, "shell": 2, "after-read": 3}[boundary]

    def answer(_body):
        number = len(script.requests)
        if number == cap and boundary != "shell":
            def wait():
                started.set()
                release.wait(25)
                return "Late response fixture"

            return wait
        if number == 1:
            return "1. Use the requested tool.\n2. Verify the result."
        if number == 2:
            if boundary == "shell":
                started.set()
                return "hold", "run_command", {"command": f"exec {shlex.quote(sys.executable)} -B hold.py"}
            return "read", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
        raise ValueError("SIGINT allowed an extra provider request")

    script.answer = answer
    capture = tmp_path / "interrupted.jsonl"
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(PYTHONDONTWRITEBYTECODE="1", NO_PROXY="127.0.0.1")
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace(replacement.MODEL, "gpt-4.1-mini").replace(
            'default_provider="deepseek"', 'default_provider="openai"',
        ).replace('[providers.deepseek]', '[providers.openai]\ntransport="httpx"')
            .replace('thinking="disabled"', 'responses_api="never"'))
        flags = ["--config", str(profile), "--engine", "darwin", "--output-format", "jsonl",
                 "--trace-file", str(capture), "--trace-http", "--allowed-tools", "run_command,read_file_lines",
                 "--permission-mode", "approve-all", "-p", "Check the fixture with the requested tool."]
        with subprocess.Popen([str(entry), *flags], env=env, cwd=workspace, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True) as owner:
            try:
                assert started.wait(20) and owner.poll() is None
                pid = None
                if boundary == "shell":
                    deadline = time.monotonic() + 10
                    while not child.is_file() or not child.read_text():
                        assert owner.poll() is None and time.monotonic() < deadline
                        time.sleep(0.02)
                    pid = int(child.read_text())
                owner.send_signal(signal.SIGINT)
                stdout, stderr = owner.communicate(timeout=12)
                assert owner.returncode == 130, (stdout, stderr)
                if pid is not None:
                    with pytest.raises(ProcessLookupError):
                        os.kill(pid, 0)
                    assert not (workspace / "unexpected-completion").exists()
            finally:
                release.set()
                if owner.poll() is None:
                    owner.kill()

    frames = [json.loads(line) for line in stdout.splitlines()]
    terminal = frames[-1]
    assert terminal["type"] == "result" and terminal["status"] == "interrupted"
    result = terminal["result"]
    assert result["termination_reason"] == "operator_interrupt"
    assert result["usage"]["model_attempts"] == len(script.requests) == cap
    assert result["usage"]["unmetered_attempts"] == (boundary != "shell")
    assert "private source fixture" not in stdout and "Late response fixture" not in stdout
    trace = inspect_trace(capture)
    assert trace["closed"] and trace["exit_code"] == 130
    stop = trace["darwin_timeline"]["host_stop"]
    assert stop["reason"] == "operator_interrupt" and stop["attempts"] == list(range(1, cap + 1))
    if boundary == "provider":
        assert not result["tool_calls"] and stop["calls"] == []
    else:
        [call] = trace["tool_calls"]
        [tool] = result["tool_calls"]
        [activity] = [row for row in frames if row["type"] == "tool.activity"]
        assert stop["calls"] == [call["call"]]
        if boundary == "shell":
            assert call["last_observation"] == "effect.unconfirmed" and tool["state"] == "unconfirmed"
            assert activity["status"] == "unconfirmed"
        else:
            assert call["last_observation"] == "effect.succeeded" and tool["ok"]
            assert activity["status"] == "success"
    exported = tmp_path / "shareable.jsonl"
    export_shareable_trace(capture, exported)
    assert read_trace_report(exported)["darwin_timeline"] == trace["darwin_timeline"]


@pytest.mark.parametrize(
    "mode", ["headless", "retained", "avui", "named-key", "instructions", "instructions-disabled", "instructions-auto"],
)
def test_installed_darwin_captures_native_http_and_context(tmp_path, monkeypatch, mode):
    if mode == "avui":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next" if mode == "instructions-auto" else "wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_bodies import inspect_http_body

    script = Script()
    reply = "Darwin transport verified."
    script.answer = lambda body: f"Final Answer: {reply}"
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    traces = workspace / "captures"
    traces.mkdir()
    prompt = (
        "First read the private Darwin fixture, then give a short answer."
        if mode == "instructions-auto" else "Give a short answer about this private Darwin fixture."
    )
    instruction_case = mode.startswith("instructions")
    if instruction_case:
        replacement.git(workspace, "init", "-q")
        (workspace / "AGENTS.md").write_text("Follow the fixture root instruction.\n")
        (workspace / "other").mkdir()
        (workspace / "other" / "AGENTS.md").write_text("This sibling rule is outside the launch scope.\n")
        workspace = workspace / "nested"
        workspace.mkdir()
        (workspace / "WAIRU.md").write_text("Follow the fixture nested instruction.\n")
        (workspace / "source.txt").write_text("Read evidence in the fixture.\n")

        def answer(_body):
            if len(script.requests) == 1:
                return "1. Read the target.\n2. Give a short answer."
            if len(script.requests) == 2:
                return "read-source", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
            return f"Final Answer: {reply}"

        script.answer = answer
    auth = []
    if mode == "named-key":
        class Handler(replacement.BaseHTTPRequestHandler):
            def parse_request(self):
                parsed = super().parse_request()
                if parsed:
                    auth.append((self.path, self.headers.get("Authorization")))
                return parsed

        monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace(
            replacement.MODEL, "gpt-4.1-mini",
        ).replace(
            'default_provider="deepseek"', 'default_provider="openai"',
        ).replace(
            '[providers.deepseek]', '[providers.openai]\ntransport="httpx"',
        ).replace('thinking="disabled"', 'responses_api="never"'))
        if mode in {"instructions", "instructions-disabled"}:
            enabled = "true" if mode == "instructions" else "false"
            profile.write_text(profile.read_text() + f"\n[wairu.project]\nscoped_instructions={enabled}\n")
        command = ["--config", str(profile)]
        capture_flags = ["--engine", "auto" if mode == "instructions-auto" else "darwin", "--trace-context", "--trace-http"]
        if mode == "named-key":
            profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"\n', "").replace(
                '/v1"', '/selected/v1"',
            ).replace('default_provider="openai"', 'default_provider="alternate"') + (
                f'\n[providers.alternate]\ntype="openai"\nbase_url="{endpoint}/alternate/v1"\n'
                'api_key="alternate-api-key"\ndefault_model="gpt-4.1-mini"\n'
            ))
            (workspace / ".env").write_text(f'OPENAI_API_KEY=ambient-key\nLLMCORE_PROVIDERS__OPENAI__BASE_URL={endpoint}/ambient/v1\n')
            key_file = tmp_path / "provider.env"
            key_file.write_text(f'DARWIN_KEY={replacement.KEY}\nUNRELATED=unused-value\n')
            command.extend(["--provider", "openai", "--model", "gpt-4.1-mini",
                            "--key-from-dotenv", str(key_file), "DARWIN_KEY"])
        if mode == "avui":
            profile.write_text(profile.read_text().replace('default_provider="openai"', 'default_provider="desk"')
                               .replace('[providers.openai]', '[providers.desk]\ntype="openai"'))
            interactive = [str(entry), *command, "run", "--tui-backend", "avui", "--no-record-turns",
                           "--session", "fixture-darwin"]
            with Peer([*interactive, "--trace-dir", str(traces), *capture_flags],
                      env, workspace, 60, tmp_path / "darwin.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(prompt.encode() + b"\r")
                peer.terminal(b"Private trace")
                peer.terminal(reply.encode())
                peer.terminal(b"tokens:", b"turn 1")
                peer.send(b"/usage last --attempts\r")
                peer.terminal(b"Darwin", b"desk:gpt-4.1-mini", b"completed")
                peer.send(b"/trace http latest\r")
                peer.terminal(b"HTTP exchanges", b"HTTP 200")
                peer.send(b"/trace latest\r")
                peer.terminal(b"Darwin iterations")
                peer.terminal(b"observed updates")
                peer.send(b"\x1b")
                peer.terminal(b"HTTP exchanges")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            count = len(script.requests)
            with Peer([*interactive, "--engine", "darwin"], env, workspace, 40, tmp_path / "reopened.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/usage last --attempts\r")
                peer.terminal(b"saved turn", b"desk:gpt-4.1-mini", b"completed")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            assert len(script.requests) == count
            [capture] = traces.glob("darwin-*.jsonl")
        else:
            capture = traces / "headless.jsonl"
            retention = ["--trace-http-bodies", "2"] if mode == "retained" else []
            code, timed_out, stdout, stderr = replacement.invoke(entry, [
                *command, "-p", prompt, "--output-format", "json", "--trace-file", str(capture),
                *capture_flags, *retention,
            ], env, workspace, 45)
            assert not timed_out and code == 0, (stdout, stderr)
            result = json.loads(stdout)
            assert result["response"] == reply
            if instruction_case:
                assert result["engine"] == "darwin"
                assert result["tool_calls"] == [{"name": "read_file_lines", "approved": True, "ok": True}]
            if mode == "named-key":
                assert auth and all(path.startswith("/selected/v1/") and value == f"Bearer {replacement.KEY}"
                                    for path, value in auth)
                assert all(r["body"]["model"] == "gpt-4.1-mini" for r in script.requests)
                assert all(value not in stdout + stderr for value in (replacement.KEY.encode(), b"ambient-key", b"unused-value"))

    report = inspect_trace(capture, include_context=True)
    assert report["closed"] and report["exit_code"] == 0 and report["missing_events"] == 0
    assert not script.failures and script.requests
    assert len(report["provider_attempts"]) == len(script.requests)
    timeline = report["darwin_timeline"]
    assert timeline["updates"][-1]["terminal"] and timeline["unassigned_activity"] == 0
    assert set(number for row in timeline["updates"] for number in row["attempts"]) == {
        row["attempt"] for row in report["provider_attempts"]
    }
    for attempt, request in zip(report["provider_attempts"], script.requests, strict=True):
        assert attempt["context"]["messages"]["total"] == len(request["body"]["messages"])
        assert attempt["context_manifest"]["messages"]["blocks"]
        [http] = attempt["http"]["exchanges"]
        assert http["request"]["endpoint"] == "chat_completions"
        assert http["response"]["status_code"] == 200
        assert http["response"]["byte_count"] > 0
    evidence = capture.read_bytes()
    assert prompt.encode() not in evidence and reply.encode() not in evidence and replacement.KEY.encode() not in evidence
    if instruction_case:
        root = "Follow the fixture root instruction."
        nested = "Follow the fixture nested instruction."
        wire = [str(row["body"]["messages"]) for row in script.requests]
        for request in wire:
            assert "This sibling rule" not in request
        for request in (wire[0], wire[1], wire[-1]):
            assert prompt in request
            if mode != "instructions-disabled":
                assert request.count(root) == request.count(nested) == 1
                assert request.index(root) < request.index(nested)
                assert "Current turn request follows." not in request
            else:
                assert root not in request and nested not in request
        assert root.encode() not in evidence and nested.encode() not in evidence

    if mode == "retained":
        monkeypatch.chdir(workspace)
        monkeypatch.setenv("HOME", env["HOME"])
        monkeypatch.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
        attempt = report["provider_attempts"][-1]
        [exchange] = attempt["http"]["exchanges"]
        saved = traces / "response.body"
        receipt = inspect_http_body(
            capture, str(len(report["provider_attempts"])), exchange["exchange"], "response", output=saved,
        )
        assert receipt["state"] == "complete"
        assert reply.encode() in saved.read_bytes() and replacement.KEY.encode() not in saved.read_bytes()
    else:
        assert "http_bodies" not in report


@pytest.mark.parametrize(("engine", "vision"), [("darwin", True), ("auto", True), ("darwin", False)])
def test_headless_darwin_preserves_required_image_on_native_requests(tmp_path, engine, vision):
    from base64 import b64decode

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.trace import inspect_trace

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "source.txt").write_text("Fixture file evidence.\n")
    image = workspace / "fixture.png"
    encoded = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aWioAAAAASUVORK5CYII="
    image.write_bytes(b64decode(encoded))
    prompt = "First read source.txt, then compare it with the attached screenshot."
    script = Script()

    def answer(_body):
        if len(script.requests) == 1:
            image.unlink()
            return "1. Read the target.\n2. Give the comparison."
        if len(script.requests) == 2:
            return "read-source", "read_file_lines", {"path": "source.txt", "offset": 1, "limit": 1}
        return "Final Answer: Reviewed the fixture evidence."

    script.answer = answer
    model = "gpt-4.1-mini" if vision else "gpt-3.5-turbo"
    capture = tmp_path / "trace.jsonl"
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        profile = tmp_path / "wairu.toml"
        profile.write_text(
            profile.read_text().replace(replacement.MODEL, model)
            .replace('default_provider="deepseek"', 'default_provider="openai"')
            .replace('[providers.deepseek]', '[providers.openai]\ntransport="httpx"')
            .replace('thinking="disabled"', 'responses_api="never"')
        )
        code, timeout, stdout, stderr = replacement.invoke(entry, [
            "--config", str(profile), "--engine", engine, "--image", str(image), "-p", prompt,
            "--output-format", "json", "--trace-file", str(capture), "--trace-http", "--trace-context",
        ], env, workspace, 45)
    assert not timeout and not script.failures, (stdout, stderr, script.failures)
    result = json.loads(stdout)
    report = inspect_trace(capture, include_context=True)
    assert result["engine"] == "darwin"
    assert report["closed"] and report["exit_code"] == code and report["missing_events"] == 0
    if not vision:
        assert code == 1 and result["termination_reason"] == "image_unavailable"
        assert result["response"] == "" and not result["tool_calls"] and not script.requests
        assert report["darwin_timeline"]["host_stop"]["reason"] == "image_unavailable"
        return
    assert code == 0, (stdout, stderr)
    assert result["tool_calls"] == [{"name": "read_file_lines", "approved": True, "ok": True}]
    assert result["response"] == "Reviewed the fixture evidence."
    phases_with_images = []
    for attempt, request in zip(report["provider_attempts"], script.requests, strict=True):
        images = [
            part["image_url"]["url"]
            for message in request["body"]["messages"] if isinstance(message["content"], list)
            for part in message["content"] if part["type"] == "image_url"
        ]
        if attempt["darwin_phase"] in {"plan", "think", "finalize"}:
            assert images == [f"data:image/png;base64,{encoded}"]
            assert prompt in json.dumps(request["body"]["messages"])
            phases_with_images.append(attempt["darwin_phase"])
        else:
            assert not images
    assert phases_with_images[0] == "plan" and phases_with_images.count("think") >= 2
    assert encoded not in capture.read_text() and str(image) not in capture.read_text()


def test_headless_darwin_rereads_native_edit_before_synthesis(tmp_path):
    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.trace import inspect_trace

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "status.txt"
    target.write_text("BEFORE\n")
    read = {"path": "status.txt", "offset": 1, "limit": 1}
    script = Script()

    def answer(_body):
        number = len(script.requests)
        if number == 1:
            return "1. Locate the file.\n2. Read it.\n3. Edit it.\n4. Verify the edit."
        if number == 2:
            return "locate", "list_dir", {"path": "."}
        if number in (3, 5):
            return f"read-{number}", "read_file_lines", read
        if number == 4:
            return "write", "patch_file", {"path": "status.txt", "old_string": "BEFORE", "new_string": "AFTER"}
        return "Verified AFTER."

    script.answer = answer
    capture = tmp_path / "trace.jsonl"
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text() + """
[agents.reflection]
mode = "on_failure"
[agents.convergence]
require_final_answer = true
finalize_when_remaining = 0
[wairu.darwin]
headless_max_iterations = 4
headless_max_model_attempts = 6
""")
        code, timeout, stdout, stderr = replacement.invoke(entry, [
            "--config", str(profile), "--engine", "darwin", "--allowed-tools", "patch_file",
            "--output-format", "json", "--trace-file", str(capture),
            "-p", "Read status.txt, write AFTER, then reread it.",
        ], env, workspace, 45)

    assert not timeout and not script.failures, (stdout, stderr, script.failures)
    result = json.loads(stdout)
    assert target.read_text() == "AFTER\n"
    assert [row["name"] for row in result["tool_calls"] if row["ok"]] == [
        "list_dir", "read_file_lines", "patch_file", "read_file_lines",
    ]
    assert code == 0 and result["response"] == "Verified AFTER."
    assert result["termination_reason"] == "synthesis_fallback"
    report = inspect_trace(capture)
    assert [row["darwin_phase"] for row in report["provider_attempts"]] == [
        "plan", "think", "think", "think", "think", "finalize",
    ]
    messages = script.requests[-1]["body"]["messages"]
    user = next(message["content"] for message in messages if message["role"] == "user")
    history, _ = json.JSONDecoder().raw_decode(user, user.index('{"recent_iterations":'))
    verification = history["recent_iterations"][-1]
    assert verification["action"]["name"] == "read_file_lines"
    assert "AFTER" in verification["tool_result"]["content"]


@pytest.mark.parametrize("case", ["passed", "denied", "failed", "inconsistent", "early", "no-shell"])
def test_headless_darwin_requires_the_native_terminal_shell_exit(tmp_path, case):
    import shlex

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.journal import contract_digest
    from wairu.sessions.trace import inspect_trace

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    ledger = tmp_path / "shell-calls"
    source = (
        "from pathlib import Path\n"
        f"with Path({str(ledger)!r}).open('a') as log: print(Path('candidate.txt').read_text().strip(), file=log)\n"
        "assert Path('candidate.txt').read_text() == 'AFTER\\n'\n"
    )
    if case == "failed":
        source += "raise SystemExit(7)\n"
    if case == "inconsistent":
        source += "print('1 failed, 1 passed in 0.01s')\n"
    command = f"{shlex.quote(sys.executable)} -B -c {shlex.quote(source)}"
    arguments = {"command": command, "timeout": 5, "output_tail_lines": 3}
    script = Script()

    def answer(_body):
        request = len(script.requests)
        if request == 1:
            return "1. Update the candidate.\n2. Report completion."
        if request == 2:
            return "edit", "patch_file", {"path": "candidate.txt", "old_string": "BEFORE", "new_string": "AFTER"}
        if case == "early":
            if request == 3:
                return "premature-check", "run_command", arguments
            if request == 4:
                return "STEP_COMPLETED: no\nPROGRESS: 0.3"
        return "Final Answer: The edit is complete and the check passed."

    script.answer = answer
    trace = tmp_path / "trace.jsonl"
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text() + """
[agents.reflection]
mode = "on_failure"
[agents.convergence]
require_final_answer = true
finalize_when_remaining = 0
[wairu.darwin]
headless_max_iterations = 5
headless_max_model_attempts = 5
""" + ('\n[wairu.plugins.shell]\npipefail = "invalid"\n' if case == "no-shell" else ""))
        allowed = "patch_file" if case == "denied" else "patch_file,run_command"
        code, timeout, stdout, stderr = replacement.invoke(entry, [
            "--config", str(profile), "--engine", "darwin", "--allowed-tools", allowed, "--trace-file", str(trace),
            "-p", "Edit the fixture and verify the candidate.", "--output-format", "jsonl",
            "--require-check", command, "--check-timeout", "5", "--check-tail-lines", "3",
        ], env, workspace, 45)
    assert not timeout and not script.failures, (stdout, stderr, script.failures)
    frames = [json.loads(line) for line in stdout.splitlines()]
    final = frames[-1]
    assert final["type"] == "result" and final["exit_code"] == code
    result = final["result"]
    report = result["required_check"]
    assert report["command_sha256"] == contract_digest({"command": command})
    assert report["timeout_seconds"] == 5 and report["output_tail_lines"] == 3
    if case == "no-shell":
        assert code == 1 and result["termination_reason"] == "verification_unavailable"
        assert report["status"] == "missing" and not script.requests and not ledger.exists()
        return
    assert target.read_text() == "AFTER\n"
    assert len(script.requests) == (5 if case == "early" else 3)
    if case == "denied":
        assert code == 9 and report["status"] == "denied" and not ledger.exists()
    else:
        assert ledger.read_text().splitlines() == ["AFTER"]
        assert report["status"] == (case if case in {"failed", "inconsistent"} else "passed")
        assert code == (0 if report["status"] == "passed" else 9)
        assert report["exit_code"] == (7 if case == "failed" else 0)
    if case == "inconsistent":
        assert report["test_summary_conflicts"] == ["pytest"]
    evidence = inspect_trace(trace)
    assert evidence["closed"] and evidence["exit_code"] == code
    assert evidence["darwin_timeline"]["updates"][-1]["calls"]
    assert evidence["darwin_timeline"]["unassigned_activity"] == 0


@pytest.mark.parametrize("case", ["disabled", "repair", "stale-pass", "model-limit", "repair-text"])
def test_headless_darwin_checkpoint_can_repair_before_the_terminal_check(tmp_path, case):
    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.trace import inspect_trace

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    original = "AFTER" if case == "stale-pass" else "BEFORE"
    target.write_text(original + "\n")
    ledger = tmp_path / "shell-calls"
    verifier = tmp_path / "verify.py"
    marker = "sk-fixtureOnlyNeverSendThisText"
    verifier.write_text(
        "from pathlib import Path\n"
        "value = Path('candidate.txt').read_text().strip()\n"
        f"with Path({str(ledger)!r}).open('a') as log: print(value, file=log)\n"
        "if value != 'AFTER':\n"
        f"    print('Candidate must contain AFTER. token={marker}')\n"
        "    raise SystemExit(7)\n"
    )
    script = Script()

    def answer(body):
        request = len(script.requests)
        if request == 1:
            return "1. Read the fixture.\n2. Repair it if diagnostics identify a change.\n3. Report completion."
        if request == 2:
            return "read", "read_file_lines", {"path": "candidate.txt", "offset": 1, "limit": 1}
        if request == 3 and any(
            "Wairu required-verifier checkpoint" in str(message.get("content", "")) for message in body["messages"]
        ):
            new = "WRONG" if case == "stale-pass" else "AFTER"
            arguments = {"path": "candidate.txt", "old_string": original, "new_string": new}
            if case == "repair-text":
                return f"Thought: Repair the fixture.\nAction: patch_file\n```json\n{json.dumps(arguments)}\n```\nExpected: Fixed."
            return "edit", "patch_file", arguments
        return "Final Answer: The candidate is ready."

    script.answer = answer
    trace = tmp_path / "trace.jsonl"
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text() + f"""
[agents.reflection]
mode = "on_failure"
[agents.convergence]
require_final_answer = true
finalize_when_remaining = 0
[wairu.darwin]
headless_max_iterations = 5
headless_max_model_attempts = {3 if case == 'model-limit' else 5}
headless_check_after_iterations = {0 if case == 'disabled' else 1}
headless_check_diagnostic_bytes = 128
""")
        code, timed_out, stdout, stderr = replacement.invoke(entry, [
            "--config", str(profile), "--engine", "darwin", "--allowed-tools", "patch_file,run_command",
            "--trace-file", str(trace), "--trace-http", "-p", "Check the candidate and make any repair needed.",
            "--output-format", "jsonl", "--require-check", f"{sys.executable} -B ../verify.py", "--check-timeout", "5",
        ], env, workspace, 45)
    assert not timed_out and not script.failures, (stdout, stderr, script.failures)
    assert marker.encode() not in stdout and marker not in json.dumps(script.requests)
    frames = [json.loads(line) for line in stdout.splitlines()]
    final = frames[-1]
    assert final["type"] == "result" and final["exit_code"] == code
    check = final["result"]["required_check"]
    checkpoints = [frame for frame in frames if frame["type"] == "check.checkpoint_result"]
    evidence = inspect_trace(trace)
    assert evidence["closed"] and evidence["exit_code"] == code
    assert evidence["darwin_timeline"]["unassigned_activity"] == 0
    if case in ("disabled", "model-limit"):
        assert not checkpoints and "checkpoint" not in check
        assert code == 9 and check["status"] == "failed" and check["exit_code"] == 7
        assert len(script.requests) == 3 and ledger.read_text().splitlines() == ["BEFORE"]
        return
    assert len(script.requests) == 4 and len(checkpoints) == 1
    assert checkpoints[0]["iteration"] == 1
    assert [len(update["calls"]) for update in evidence["darwin_timeline"]["updates"]] == [2, 1, 1]
    if case == "stale-pass":
        assert target.read_text() == "WRONG\n" and ledger.read_text().splitlines() == ["AFTER", "WRONG"]
        assert check["checkpoint"] == {"iteration": 1, "status": "passed", "exit_code": 0, "timed_out": False}
        assert code == 9 and check["status"] == "failed" and check["exit_code"] == 7
    else:
        assert target.read_text() == "AFTER\n" and ledger.read_text().splitlines() == ["BEFORE", "AFTER"]
        assert check["checkpoint"] == {"iteration": 1, "status": "failed", "exit_code": 7, "timed_out": False}
        assert code == 0 and check["status"] == "passed" and check["exit_code"] == 0
        assert "Candidate must contain AFTER. token=[REDACTED]" in json.dumps(script.requests[2])


@pytest.fixture
def darwin_without_tools(darwin_provider, monkeypatch):
    from llmcore.agents.tools import ToolManager

    from wairu.plugins.registry import PluginRegistry

    provider, config = darwin_provider
    monkeypatch.setattr(PluginRegistry, "get_all_tools", lambda self: [])
    load_defaults = Mock(wraps=ToolManager.load_default_tools)
    monkeypatch.setattr(ToolManager, "load_default_tools", lambda registry: load_defaults(registry))
    sent = []

    async def respond(*, tools=None, **kwargs):
        sent.append([tool.name for tool in tools or ()])
        return {
            "message": {"role": "assistant", "content": "Final Answer: Finished without tools."},
            "usage": {"prompt_tokens": 8, "completion_tokens": 2},
        }

    provider.chat_completion.side_effect = respond
    yield config
    assert sent and all(not tool_names for tool_names in sent)
    load_defaults.assert_not_called()


def test_headless_darwin_preserves_the_empty_host_catalog(darwin_without_tools):
    from wairu.cli.main import app

    result = CliRunner().invoke(app, [
        "--config", str(darwin_without_tools), "-p", "Give a short answer without tools.",
        "--engine", "darwin", "--output-format", "json",
    ])
    assert result.exit_code == 0, result.output
    output = json.loads(result.stdout)
    assert output["engine"] == "darwin" and output["response"] == "Finished without tools."
    assert output["tool_calls"] == []


async def test_bounded_fly_darwin_preserves_the_empty_host_catalog(darwin_without_tools):
    from llmcore.api import LLMCore

    from wairu.sessions.manager import AutonomousSession

    session = AutonomousSession(
        session_id="bounded-fly", goal="Give a short answer without tools.",
        provider="fixture", model="review-model", max_iterations=1, max_cost_usd=1.0,
        deadline=None, manager=SimpleNamespace(), execution_engine="darwin",
    )
    async with await LLMCore.create(config_file_path=str(darwin_without_tools)) as client:
        session._llmcore = client
        await session._init_darwin_manager()
        await session._register_darwin_plugin_tools()
        result = await session._run_darwin_iteration()
    assert result["engine"] == "darwin" and result["response"] == "Finished without tools.", result
    assert result["goal_complete"] is True and result["tools_executed"] == []
    assert result["usage"]["model_attempts"] > 0
    assert result["tokens_used"] == result["usage"]["model_attempts"] * 10


@pytest.mark.parametrize("streaming", [False, True], ids=["bounded", "streaming"])
@pytest.mark.parametrize("limit", ["cost_limit", "deadline"])
async def test_fly_darwin_stops_at_limits_and_preserves_settled_effects(
    tmp_path, monkeypatch, darwin_provider, streaming, limit,
):
    from llmcore.agents.cognitive.models import EnhancedAgentState
    from llmcore.agents.cognitive.phases import usage
    from llmcore.api import LLMCore
    from llmcore.providers.manager import ProviderManager

    from wairu.plugins.base import ToolDefinition
    from wairu.sessions.darwin_attempts import FlyDarwinAttempts
    from wairu.sessions.manager import AutonomousSession

    provider, config = darwin_provider
    config.write_text(config.read_text() + "\n[agents.convergence]\nfinalize_when_remaining=0\n")
    monkeypatch.setattr(usage, "_pricing_for", lambda *args: SimpleNamespace(get_cost=lambda **kwargs: 0.02))
    session = AutonomousSession(
        session_id="limited-fly", goal="Write the local report and summarize what was saved.",
        provider="fixture", model="review-model", max_iterations=3, max_cost_usd=0.01 if limit == "cost_limit" else 1.0,
        deadline=None, manager=SimpleNamespace(config_path=config), execution_engine="darwin",
    )
    storage = SimpleNamespace(checkpoint=AsyncMock())
    session._darwin_attempts = FlyDarwinAttempts(storage, tmp_path, session.session_id)
    target = tmp_path / "report.txt"
    phases = []
    write_count = []
    retry = ProviderManager.chat_completion_with_retry

    async def observed_retry(manager, instance, *, operation, **kwargs):
        phases.append(operation)
        return await retry(manager, instance, operation=operation, **kwargs)

    monkeypatch.setattr(ProviderManager, "chat_completion_with_retry", observed_retry)

    async def respond(**kwargs):
        phase = phases[-1]
        if phase == "cognitive.think":
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "type": "function", "id": "report", "function": {"name": "write_file", "arguments": "{}"},
            }]}, "usage": {"prompt_tokens": 10, "completion_tokens": 4}}
        content = {
            "cognitive.plan": "1. Write the report.\n2. Summarize what was saved.",
            "cognitive.validate": "APPROVED: yes\nCONFIDENCE: high",
        }[phase]
        return {"message": {"role": "assistant", "content": content}}

    async def write():
        write_count.append(1)
        target.write_text("verified local effect\n")
        session.deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
        return {"path": "report.txt", "written": True}

    provider.chat_completion.side_effect = respond
    tool = ToolDefinition(name="write_file", description="Write the test report", parameters={}, handler=write)
    session._plugin_registry = SimpleNamespace(get_all_tools=lambda: [tool])
    async with await LLMCore.create(config_file_path=str(config)) as client:
        session._llmcore = client
        await session._init_darwin_manager()
        await session._register_darwin_plugin_tools()
        if streaming:
            async with aclosing(session.run_darwin_streaming()) as stream:
                [result] = [row async for row in stream]
        else:
            result = await session.run_iteration()
        stats = await client.get_session_token_stats("fly-limited-fly")

    assert result["stop_reason"] == limit
    assert result["streaming"] is streaming
    assert not result["goal_complete"] and not result["needs_escalation"]
    assert result["tokens_used"] == stats.total_tokens == 14
    assert result["cost"] == session._total_cost == pytest.approx(0.02)
    assert result["usage"]["checkpointed_tokens"] == 14
    assert result["usage"]["checkpointed_cost_usd"] == pytest.approx(0.02)
    assert sum(row.kwargs["cost_usd"] for row in storage.checkpoint.await_args_list) == pytest.approx(0.02)
    assert "cognitive.reflect" not in phases and "cognitive.finalize" not in phases
    if limit == "deadline":
        assert write_count == [1] and target.read_text() == "verified local effect\n"
        [effect] = result["tools_executed"]
        assert effect["success"] and effect["result"] == {"path": "report.txt", "written": True}
        restored = EnhancedAgentState.from_resume_snapshot(result["darwin_state"]["resume_snapshot"])
        [settled] = [row for row in restored.recent_history_summaries() if row.get("tool_result")]
        assert settled["tool_result"]["execution_success"] is True
    else:
        assert write_count == [] and not target.exists() and result["tools_executed"] == []


@pytest.mark.parametrize("retrying", [False, True], ids=["in-flight", "retry-backoff"])
async def test_fly_darwin_deadline_bounds_provider_wait_and_retries(darwin_provider, retrying):
    import asyncio

    from llmcore.api import LLMCore
    from llmcore.exceptions import ProviderError

    from wairu.sessions.manager import AutonomousSession

    provider, config = darwin_provider
    session = AutonomousSession(
        session_id="deadline-fly", goal="Give a short answer.",
        provider="fixture", model="review-model", max_iterations=1, max_cost_usd=1.0,
        deadline=None, manager=SimpleNamespace(), execution_engine="darwin",
    )

    async def respond(**kwargs):
        if retrying:
            raise ProviderError("fixture", "Temporary failure", status_code=503, retry_after_seconds=300)
        await asyncio.Future()

    provider.chat_completion.side_effect = respond
    async with await LLMCore.create(config_file_path=str(config)) as client:
        session._llmcore = client
        await session._init_darwin_manager()
        session.deadline = datetime.now(timezone.utc) + timedelta(seconds=0.4)
        result = await asyncio.wait_for(session.run_iteration(), timeout=4)
    provider.chat_completion.assert_awaited_once()
    assert result["stop_reason"] == "deadline"
    assert result["usage"]["unmetered_attempts"] == 1 and not result["goal_complete"]


@pytest.mark.parametrize("fee", [None, 0.00023], ids=["estimate", "provider-fee"])
def test_installed_fly_recovers_budget_from_attempts_before_an_iteration_checkpoint(tmp_path, monkeypatch, fee):
    import subprocess
    from threading import Event

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")

    provider = "openrouter" if fee is not None else "openai"
    model = "z-ai/glm-5.3-flash" if fee is not None else "gpt-4.1-mini"
    if fee is not None:
        completion = replacement.completion

        def priced_completion(body, answer):
            content_type, raw = completion(body, answer)
            response = json.loads(raw)
            response["usage"]["cost"] = fee
            return content_type, json.dumps(response)

        monkeypatch.setattr(replacement, "completion", priced_completion)

    state = tmp_path / "fly.json"
    started, release = Event(), Event()
    script = Script()

    def answer(_body):
        if len(script.requests) == 2:
            def interrupted_response():
                started.set()
                release.wait(30)
                return "Private unfinished provider reply"

            return interrupted_response
        return "1. Inspect the source.\n2. Summarize the observations."

    script.answer = answer
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env["NO_PROXY"] = "127.0.0.1"
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace(replacement.MODEL, model).replace(
            'default_provider="deepseek"', f'default_provider="{provider}"',
        ).replace('[providers.deepseek]', f'[providers.{provider}]\ntransport="httpx"')
            .replace('thinking="disabled"', 'responses_api="never"') + (
            f'\n[autonomous.state]\npath={json.dumps(str(state))}\n'
        ))
        goal = "Private fixture prompt. " + "Inspect the fixture source. " * 8 + "Include the lavender ledger."
        launch = [str(entry), "--config", str(profile), "fly"]
        options = ["--provider", provider, "--model", model, "--max-iterations", "3", "--no-warm-up"]
        command = [*launch, goal, "--engine", "darwin", *options]

        def inspect_checkpoint(workspace=tmp_path):
            before = state.read_bytes()
            result = subprocess.run([*command[:3], "status", "--fly", "--json"], cwd=workspace, env=env,
                                    capture_output=True, text=True, timeout=12)
            assert result.returncode == 0, result.stderr
            assert "Private" not in result.stdout and state.read_bytes() == before
            assert len(script.requests) == 2
            return json.loads(result.stdout)

        with subprocess.Popen([*command, "--max-cost", "1"], cwd=tmp_path, env=env, start_new_session=True,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as owner:
            try:
                assert started.wait(18) and owner.poll() is None
                running = inspect_checkpoint()
                assert running["owner"] == "active" and running["status"] == "saved"
                assert running["model_attempts"]["recent"][-1]["outcome"] == "started"
                owner.kill()
                owner.communicate(timeout=8)
            finally:
                release.set()
                if owner.poll() is None:
                    owner.kill()
        saved_text = state.read_text()
        saved = json.loads(saved_text)
        checkpoint = saved["extra"]["darwin_model_attempts"]
        observed_cost, tokens = saved["total_cost_usd"], saved["total_tokens_used"]
        assert saved["iteration"] == 0 and observed_cost > 0 and tokens > 0
        assert (checkpoint["started"], checkpoint["unmetered"]) == (2, 1)
        assert [row["outcome"] for row in checkpoint["recent"]] == ["completed", "started"]
        first = checkpoint["recent"][0]
        if fee is None:
            assert first["cost"] == observed_cost
        else:
            assert first["reported_cost_usd"] == observed_cost == fee
            assert first["cost"] > 0 and first["cost"] != fee
        assert "Private fixture prompt" not in json.dumps(checkpoint)
        assert "Private unfinished provider reply" not in saved_text

        stopped = inspect_checkpoint()
        assert stopped["owner"] == "idle" and stopped["status"] == "saved"
        assert stopped["iteration"] == 0 and stopped["total_tokens_used"] == tokens
        assert stopped["budget_cost_usd"] == observed_cost
        assert stopped["model_attempts"]["without_usage"] == 1
        first_reported, last_reported = stopped["model_attempts"]["recent"]
        assert last_reported["outcome"] == "unconfirmed"
        assert first_reported["estimated_cost_usd"] == first["cost"]
        assert first_reported.get("reported_cost_usd") == fee
        foreign = tmp_path / "other"
        foreign.mkdir()
        wrong_workspace = inspect_checkpoint(foreign)
        assert wrong_workspace == {"schema": "wairu.fly.status.v1", "status": "other_workspace", "owner": "idle"}
        refused = subprocess.run([*command, "--resume"], cwd=foreign, env=env, capture_output=True, text=True, timeout=12)
        assert refused.returncode != 0 and "original workspace" in refused.stdout + refused.stderr
        assert len(script.requests) == 2 and state.read_text() == saved_text

        if fee is None:
            changed = goal.replace("Include", "Discard")
            assert goal[:200] == changed[:200]
            refused = subprocess.run(
                [*launch, changed, "--engine", "darwin", *options, "--resume", "--max-cost", str(observed_cost)],
                cwd=tmp_path, env=env,
                capture_output=True, text=True, timeout=12,
            )
            assert refused.returncode != 0 and "original goal" in refused.stdout + refused.stderr
            assert len(script.requests) == 2 and state.read_text() == saved_text
        digest = saved["extra"]["checkpoint_goal_digest"]
        assert digest not in json.dumps(stopped)

        def resume(limit, engine="darwin"):
            selected = [*launch, goal, "--engine", engine, *options]
            result = subprocess.run([*selected, "--resume", "--max-cost", str(limit)], cwd=tmp_path, env=env,
                                    capture_output=True, text=True, timeout=25)
            assert result.returncode == 0, (result.stdout, result.stderr)
            assert "Restored Darwin usage" in result.stdout and "Cost limit reached" in result.stdout

        resume(observed_cost, engine="auto")
        assert len(script.requests) == 2
        resume(observed_cost * 1.5)
        assert len(script.requests) == 3
        assert goal in json.dumps(script.requests[-1]["body"])

    resumed = json.loads(state.read_text())
    checkpoint = resumed["extra"]["darwin_model_attempts"]
    assert resumed["iteration"] == 1
    assert resumed["total_cost_usd"] == pytest.approx(2 * observed_cost)
    assert resumed["total_tokens_used"] == 2 * tokens
    assert (checkpoint["started"], checkpoint["unmetered"]) == (3, 1)
    assert resumed["extra"]["checkpoint_goal_digest"] == digest
    assert [row["outcome"] for row in checkpoint["recent"]] == ["completed", "unconfirmed", "completed"]
    assert not script.failures


@pytest.mark.parametrize("legacy", [False, True], ids=["scoped", "legacy"])
def test_installed_fly_keeps_concurrent_checkouts_independent(tmp_path, legacy):
    import subprocess
    from threading import Event

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    goal_a = "Inspect the first checkout."
    goal_b = "Inspect the second checkout."
    script = Script()
    held, release = Event(), Event()

    def answer(body):
        wire = json.dumps(body)
        if goal_a in wire:
            assert goal_b not in wire
            if not held.is_set():
                def block_first():
                    held.set()
                    release.wait(60)
                    return "Final Answer: First checkout finished."

                return block_first
            return "Final Answer: First checkout finished."
        assert goal_b in wire
        return "Final Answer: Second checkout finished."

    script.answer = answer
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env["NO_PROXY"] = "127.0.0.1"
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace(
            replacement.MODEL, "gpt-4.1-mini",
        ).replace(
            'default_provider="deepseek"', 'default_provider="openai"',
        ).replace(
            '[providers.deepseek]', '[providers.openai]\ntransport="httpx"',
        ).replace('thinking="disabled"', 'responses_api="never"'))
        legacy_path = Path(env["XDG_DATA_HOME"], "wairu", "state", "fly_state.json")
        if legacy:
            legacy_path.parent.mkdir(parents=True)
            legacy_path.write_text(json.dumps({
                "session_id": "legacy-fly",
                "goal_snapshot": {"description": goal_a},
                "extra": {"execution_engine": "darwin", "checkpoint_workspace": str(first)},
            }))
        base = [str(entry), "--config", str(profile)]
        goals_dir = Path(env["HOME"], ".local", "share", "wairu", "sessions", "goals")

        def fly(goal):
            return [*base, "fly", goal, "--engine", "darwin", "--max-iterations", "3", "--no-warm-up"]

        def run(command, workspace):
            return subprocess.run(command, cwd=workspace, env=env, capture_output=True, text=True, timeout=30)

        def status(workspace):
            result = run([*base, "status", "--fly", "--json"], workspace)
            assert result.returncode == 0, result.stderr
            return json.loads(result.stdout)

        active = [*fly(goal_a), *(["--resume"] if legacy else [])]
        with subprocess.Popen(active, cwd=first, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as owner:
            try:
                assert held.wait(20) and owner.poll() is None
                seen = status(first)
                assert seen["status"] == "saved" and seen["owner"] == "active"
                other_before = status(second)
                paths = list(legacy_path.parent.rglob("*.json"))
                [saved] = paths
                before = saved.read_bytes()
                [goals_a] = goals_dir.glob("*.json")
                goals_before = goals_a.read_bytes()
                duplicate = run(fly(goal_a), first)
                assert duplicate.returncode != 0 and "coordinator owns this stream" in duplicate.stdout
                other = run(fly(goal_b), second)
                assert other.returncode == 0, other.stdout + other.stderr
                assert other_before["status"] == "missing" and (saved == legacy_path) is legacy
                assert "Second checkout finished." in other.stdout and "First checkout finished." not in other.stdout
                assert owner.poll() is None and saved.read_bytes() == before
                assert goals_a.read_bytes() == goals_before
                [goals_b] = set(goals_dir.glob("*.json")) - {goals_a}
                assert [item["description"] for item in json.loads(goals_b.read_bytes())["goals"]] == [goal_b]
                assert status(second)["status"] == "missing"
            finally:
                if owner.poll() is None:
                    owner.kill()
                release.set()
                owner.communicate(timeout=10)

        stopped = status(first)
        assert stopped["status"] == "saved" and stopped["owner"] == "idle"
        recovered = run([*fly(goal_a), "--resume"], first)
        assert recovered.returncode == 0, recovered.stdout + recovered.stderr
        assert "First checkout finished." in recovered.stdout and "Second checkout finished." not in recovered.stdout
        assert not saved.exists() and status(first)["status"] == "missing"
        assert [item["description"] for item in json.loads(goals_a.read_bytes())["goals"]] == [goal_a]
        assert len([req for req in script.requests if goal_b in json.dumps(req["body"])]) >= 1
        assert not script.failures


@pytest.mark.parametrize("streaming", [True, False], ids=["streamed", "buffered"])
def test_installed_fly_replays_completed_answer_after_process_death(tmp_path, streaming):
    import stat
    import subprocess

    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")

    first = "Private fixture answer [bold] with literal brackets."
    last = "End of completed answer ✓"
    answer = "\n".join([first, *["An artifact is finished." for _ in range(100)], last])
    goal = "Complete the fixture. " + "Verify the outcome. " * 11 + "Original goal suffix."
    script = Script()
    script.answer = lambda _body: f"Final Answer: <think>Private reasoning</think>{answer}"
    state = tmp_path / "fly.json"
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env["NO_PROXY"] = "127.0.0.1"
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace(replacement.MODEL, "gpt-4.1-mini").replace(
            'default_provider="deepseek"', 'default_provider="openai"',
        ).replace('[providers.deepseek]', '[providers.openai]\ntransport="httpx"')
            .replace('thinking="disabled"', 'responses_api="never"') + (
            f'\n[autonomous.state]\npath={json.dumps(str(state))}\n'
            f'[wairu.darwin]\nstreaming={str(streaming).lower()}\n'
        ))
        base = ["--config", str(profile)]
        fly = ["fly", goal, "--engine", "darwin", "--max-iterations", "3", "--no-warm-up"]
        cut = """
import os
from wairu.cli.commands import fly
from wairu.cli.main import app

fly._display_completion = lambda *args, **kwargs: os._exit(86)
app()
"""

        def invoke(*args, cwd=tmp_path):
            return subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=30)

        crashed = invoke(sys.executable, "-c", cut, *base, *fly)
        assert crashed.returncode == 86, crashed.stdout + crashed.stderr
        requests = len(script.requests)
        assert requests > 0 and not script.failures
        assert all(request["body"]["model"] == "gpt-4.1-mini" for request in script.requests)
        checkpoint = state.read_bytes()
        saved = json.loads(checkpoint)
        assert saved["phase"] == "completion_ready"
        assert saved["extra"]["darwin_completion"]["answer"].endswith(answer)
        assert "Private reasoning" not in saved["extra"]["darwin_completion"]["answer"]
        assert stat.S_IMODE(state.stat().st_mode) == 0o600

        # A completion is local: recovery does not need the original key,
        # provider, or unused spend, and never publishes to another workspace.
        profile.write_text(profile.read_text().replace("api_key=", "unused_key="))
        status = invoke(str(entry), *base, "status", "--fly", "--json")
        assert status.returncode == 0, status.stderr
        public = json.loads(status.stdout)
        assert (public["phase"], public["stop_reason"]) == ("completion_ready", "goal_complete")
        assert public["budget_cost_usd"] == saved["total_cost_usd"] > 0
        assert "Private fixture" not in status.stdout and "End of completed answer" not in status.stdout
        foreign = tmp_path / "foreign"
        foreign.mkdir()
        wrong_goal = ["fly", goal.replace("Original", "Changed"), *fly[2:]]
        for refused, message in (
            (invoke(str(entry), *base, *fly), "completed answer pending"),
            (invoke(str(entry), *base, *wrong_goal, "--resume"), "original goal"),
            (invoke(str(entry), *base, *fly, "--resume", cwd=foreign), "original workspace"),
        ):
            assert refused.returncode != 0 and message in refused.stdout + refused.stderr
        assert state.read_bytes() == checkpoint

        recovered = invoke(str(entry), *base, *fly, "--resume", "--max-cost", "0")
        assert recovered.returncode == 0, (recovered.stdout, recovered.stderr)
        assert first in recovered.stdout and last in recovered.stdout
        assert "Recovered the completed Darwin answer" in recovered.stdout
        assert len(script.requests) == requests
        assert not state.exists()

        empty = invoke(str(entry), *base, *fly, "--resume")
        assert empty.returncode != 0 and "No Fly checkpoint is available" in empty.stdout + empty.stderr
        assert len(script.requests) == requests


@pytest.mark.parametrize("crash_point", ["during", "after", "post-image", "shell-exit", "earlier-effects"])
def test_fly_darwin_recovers_effect_checkpoint_after_process_death(tmp_path, monkeypatch, darwin_provider, crash_point):
    import os
    import shlex
    import stat
    import subprocess

    from wairu.cli.main import app
    from wairu.sessions.darwin_effects import DarwinEffectCheckpoint
    from wairu.sessions.journal import contract_digest

    provider, config = darwin_provider
    config.write_text(config.read_text() + '\n[providers.fixture]\ntype="openai"\ndefault_model="review-model"\n')
    goal = "Recover the local report."
    # Preserve coverage for an effect checkpoint written by an older Fly.
    goal_digest = contract_digest({"goal": goal}) if crash_point != "after" else ""
    state = tmp_path / "fly.json"
    config.write_text(config.read_text() + f"\n[autonomous.state]\npath={json.dumps(str(state))}\n")
    tool_name = "write_file"
    arguments = {"path": "effect-count", "content": "private fixture argument"}
    earlier = [
        {"path": f"earlier-{name}", "content": "private earlier fixture"}
        for name in ("a", "b")
    ] if crash_point == "earlier-effects" else []
    if crash_point == "shell-exit":
        tool_name = "run_command"
        (tmp_path / "command.py").write_text(
            'with open("effect-count", "a") as file:\n'
            '    file.write("one effect\\n")\n'
            'print("private output marker")\n'
            'raise SystemExit(7)\n'
        )
        arguments = {"command": shlex.join([sys.executable, "command.py", "private fixture argument"])}
    script = """
import asyncio
import json
import os
import sys
from pathlib import Path
from wairu.cli.commands.fly import _create_state_manager
from wairu.plugins.base import ToolDefinition
from wairu.plugins.builtin.shell import ShellPlugin
from wairu.sessions.darwin_effects import DarwinEffectCheckpoint, claim_fly_checkpoint
from wairu.sessions.darwin_stream import DarwinUsage, build_darwin_tool_handler
from wairu.sessions.mutation_preview import compute_mutation_preview

async def main():
    state = _create_state_manager(Path(sys.argv[1]), goal_digest=sys.argv[6] or None)
    effects = DarwinEffectCheckpoint(state, Path.cwd(), "recovered-fly")
    async def write(path, content):
        with Path(path).open("a") as file:
            file.write("one effect\\n")
        if sys.argv[2] in {"during", "earlier-effects"} and path == "effect-count":
            os._exit(86)
        return {"written": True, "revision": "sha256:" + "a" * 64}

    async def review(tool, arguments):
        return compute_mutation_preview(tool.name, arguments, definition=tool)

    async def exit_before_settlement(receipt, execution):
        assert execution["success"] and execution["result"]["written"]
        os._exit(86)

    observe_shell_exit = effects.observe_shell_exit

    async def exit_after_shell_receipt(receipt, payload):
        await observe_shell_exit(receipt, payload)
        os._exit(86)

    with claim_fly_checkpoint(state):
        await effects.initialize()
        if sys.argv[2] in {"post-image", "shell-exit"}:
            plugin = ShellPlugin({"allowed_dirs": [str(Path.cwd())]})
            await plugin.initialize()
            definition = next(tool for tool in plugin.get_tools() if tool.name == sys.argv[3])
            if sys.argv[2] == "shell-exit":
                effects.observe_shell_exit = exit_after_shell_receipt
            else:
                effects.settle = exit_before_settlement
        else:
            definition = ToolDefinition(name="write_file", description="Write local report", parameters={}, handler=write)
        handle = build_darwin_tool_handler(definition, approval=review)
        with DarwinUsage(effects=effects).track():
            earlier = json.loads(sys.argv[5])
            for prior in (*earlier, *earlier[:1]):
                await handle(**prior)
            await handle(**json.loads(sys.argv[4]))
        os._exit(86)

asyncio.run(main())
"""
    process = subprocess.run(
        [sys.executable, "-c", script, str(config), crash_point, tool_name,
         json.dumps(arguments), json.dumps(earlier), goal_digest],
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, cwd=tmp_path, capture_output=True, timeout=35,
    )
    assert process.returncode == 86, process.stderr.decode()
    saved = json.loads(state.read_text())
    assert saved["extra"].get("checkpoint_goal_digest", "") == goal_digest
    marker = saved["extra"]["darwin_effect"]
    assert marker["state"] == {"after": "succeeded", "shell-exit": "failed"}.get(crash_point, "started")
    archived = saved["extra"]["darwin_effect_history"]
    assert len(archived) == len(earlier) and all(row["state"] == "succeeded" for row in archived)
    if crash_point == "shell-exit":
        assert marker["evidence"] == {"exit_code": 7, "timed_out": False}
        assert "private output marker" not in state.read_text()
    assert ("file_edit" in marker) is (crash_point == "post-image")
    assert stat.S_IMODE(state.stat().st_mode) == 0o600
    assert "private fixture argument" not in state.read_text()
    assert "private earlier fixture" not in state.read_text()

    command = ["--config", str(config), "fly", goal, "--engine", "darwin",
               "--provider", "fixture", "--model", "review-model", "--max-iterations", "6" if earlier else "3",
               "--no-warm-up"]
    unresolved = crash_point in {"during", "earlier-effects"}
    before = state.read_bytes()
    status = CliRunner().invoke(app, [*command[:2], "status", "--fly", "--json"])
    assert status.exit_code == 0, status.output
    evidence = json.loads(status.output)["effects"]
    assert evidence["current"]["id"] == marker["id"] and evidence["current"]["state"] == marker["state"]
    assert evidence["archived_count"] == len(archived)
    assert marker["signature"] not in status.output and "file_edit" not in status.output
    assert state.read_bytes() == before
    provider.chat_completion.assert_not_awaited()
    if crash_point in {"during", "post-image"}:
        changed = [*command[:3], "Write a different report.", *command[4:]]
        flags = ["--skip-unknown-effect", marker["id"]] if unresolved else []
        refused = CliRunner().invoke(app, [*changed, "--resume", *flags])
        assert refused.exit_code != 0
        assert "original goal" in " ".join(refused.output.split())
        assert state.read_bytes() == before
        provider.chat_completion.assert_not_awaited()
    if unresolved:
        for flags in ([], ["--resume"], ["--resume", "--skip-unknown-effect", "e" * 32]):
            refused = CliRunner().invoke(app, [*command, *flags])
            assert refused.exit_code != 0 and marker["id"] in refused.output
            provider.chat_completion.assert_not_awaited()

    proposals = [*earlier, arguments]
    proposed = 0
    worked_from_receipt = []
    refused_invocations = []
    check = DarwinEffectCheckpoint.check

    def observe_check(checkpoint, name, arguments):
        try:
            check(checkpoint, name, arguments)
        except PermissionError:
            refused_invocations.append((name, arguments))
            raise

    monkeypatch.setattr(DarwinEffectCheckpoint, "check", observe_check)

    async def respond(*, context, tools=None, **kwargs):
        nonlocal proposed
        worked_from_receipt.extend(message.content for message in context if isinstance(message.content, str))
        if proposed < len(proposals) and any(tool.name == tool_name for tool in tools or []):
            proposed_arguments = proposals[proposed]
            proposed += 1
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "type": "function", "id": f"new-provider-call-id-{proposed}", "function": {
                    "name": tool_name,
                    "arguments": json.dumps(proposed_arguments),
                },
            }]}}
        return {"message": {"role": "assistant", "content": "Final Answer: Recovered the tool evidence."}}

    provider.chat_completion.side_effect = respond
    flags = ["--resume", *(["--skip-unknown-effect", marker["id"]] if unresolved else [])]
    recovered = CliRunner().invoke(app, [*command, *flags])
    assert recovered.exit_code == 0, recovered.output
    assert "Recovered the tool evidence." in recovered.output
    assert proposed == len(proposals)
    assert refused_invocations == [(tool_name, item) for item in proposals]
    assert all(any(row["id"] in message for message in worked_from_receipt) for row in [*archived, marker])
    assert any("This exact invocation was covered by Darwin recovery." in message for message in worked_from_receipt)
    if crash_point == "shell-exit":
        assert any("failed (exit_code=7" in message for message in worked_from_receipt)
    target = tmp_path / "effect-count"
    if crash_point == "post-image":
        assert target.read_text() == "private fixture argument"
        assert any("approved post-image observed" in message for message in worked_from_receipt)
    else:
        assert target.read_text() == "one effect\n"
    if earlier:
        assert (tmp_path / "earlier-a").read_text() == "one effect\n" * 2
        assert (tmp_path / "earlier-b").read_text() == "one effect\n"
        assert not state.exists()
        previous_requests = provider.chat_completion.await_count
        empty_resume = CliRunner().invoke(app, [*command, "--resume"])
        assert empty_resume.exit_code != 0 and "No Fly checkpoint is available" in empty_resume.output
        assert provider.chat_completion.await_count == previous_requests
