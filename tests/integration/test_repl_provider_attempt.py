"""Verify provider status and error guidance through the native Lite loop."""

import asyncio
import json
import os
import socket
import sqlite3
import subprocess
import sys
from base64 import b64decode
from contextlib import AsyncExitStack, contextmanager
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession

from benchmarks import replacement
from tests.integration.test_browser_companion import browser_bridge, browser_expect, open_browser, request
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_repl_route_picker import Script, setup_workspace
from wairu.repl.session import REPLSession
from wairu.repl.usage_stats import status_rows
from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("record", [False, True])
async def test_latest_provider_attempt_explains_a_rejected_route(tmp_path, monkeypatch, capsys, caplog, record):
    previous_model = "gpt-4.1-mini"
    refused_model = "gpt-4o-mini"
    private = "fixture-provider-echo-from-private-body"

    class RejectedRoute(Script):
        def answer(self, body):
            if body["model"] == refused_model:
                return replacement.HttpFailure(
                    401, {"message": private, "type": "invalid_request_error", "code": "invalid_api_key"},
                )
            return super().answer(body)

    script = RejectedRoute()
    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    with replacement.serve(script) as base:
        config = setup_workspace(tmp_path, monkeypatch, base, startup="working", name="working",
                                 adapter="openai", model=previous_model)
        config.write_text(config.read_text() + (
            f'[providers.refused]\ntype="openai"\nbase_url="{base}/refused/v1"\n'
            f'default_model="{refused_model}"\napi_key_env_var="WAIRU_PICKER_FIXTURE_KEY"\n'
        ))
        session = REPLSession(
            config_path=config, provider="working", model=previous_model,
            enable_tui=False, engine="lite", record_turns=record,
            trace_dir=trace_dir if record else None,
        )
        await session.initialize()
        try:
            assert not any(label.startswith("Last provider attempt") for label, _ in await status_rows(session))
            assert await session._chat("Verify the working route.")
            successful = dict(await status_rows(session))["Last provider attempt · this session"]
            assert successful.startswith(f"working:{previous_model} · returned · ")
            await session.process_input(f"/model refused:{refused_model}")

            assert not await session._chat("Verify the rejected route.")
            await session.process_input("/status providers refused")
            output = " ".join(capsys.readouterr().out.split())
            assert "HTTP 401" in output and "/login refused" in output and private not in output
            assert not any(private in row.getMessage() for row in caplog.records if row.name.startswith("wairu."))

            rows = dict(await status_rows(session))
            attempt = rows["Last provider attempt · this session"]
            assert attempt.startswith(f"refused:{refused_model} · failed · HTTP 401 · ")
            assert rows["Last saved chat route"] == f"working:{previous_model}"
            working = dict(await status_rows(session, "providers working"))
            assert working["Last provider attempt · this session"] == successful
            history = await status_rows(session, "attempts --limit 2")
            assert len(history) == 2
            assert history[0][1].startswith(f"refused:{refused_model} · failed · HTTP 401")
            assert history[1][1].startswith(f"working:{previous_model} · returned")
            assert all(row.endswith("UTC") for _, row in history) and private not in str(history)
            filtered = await status_rows(session, "attempts WORKING --limit 1")
            assert filtered == history[1:]
            with pytest.raises(ValueError, match="/status attempts"):
                await status_rows(session, "attempts --limit 51")
            assert len(script.requests) == 2 and not script.failures
            if record:
                assert await session._pending_recorded_turn()
                assert rows["Provider recovery"] == "Authentication rejected (HTTP 401) · /recovery"
                snapshot, _ = await session.turn_recovery.inspect()
                rejected = snapshot["credential_rejected"]
                assert rejected["provider"] == "refused" and rejected["source"] == "environment"
                assert rejected["environment_variable"] == "WAIRU_PICKER_FIXTURE_KEY" and not rejected.get("replaceable")
                await session.process_input("/recovery")
                report = " ".join(capsys.readouterr().out.split())
                assert "Replace WAIRU_PICKER_FIXTURE_KEY in the launch environment" in report and private not in report
                captured = [json.loads(line) for path in trace_dir.glob("*.jsonl")
                            for line in path.read_text().splitlines()]
                assert any(row.get("phase") == "finished" and row.get("status_code") == 401 for row in captured)
                assert private not in json.dumps(captured)
        finally:
            await session._llmcore.close()


def test_installed_avui_replaces_a_rejected_session_key_and_resends_the_recorded_request(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.coding_receipts import CodingReceipts

    sent = []
    rejected, replacement_key = "fixture-rejected-key", "fixture-replacement-key"

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed and self.command == "POST":
                sent.append(self.headers.get("Authorization"))
            return parsed

    class Rotate(Script):
        def answer(self, body):
            if sent[-1] == f"Bearer {rejected}":
                return replacement.HttpFailure(401, {"message": f"Invalid key {rejected}", "code": "invalid_api_key"})
            assert sent[-1] == f"Bearer {replacement_key}"
            return "The saved request succeeded."

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    with replacement.serve(script := Rotate()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", DBUS_SESSION_BUS_ADDRESS=f"unix:path={tmp_path / 'no-bus'}",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"\n', ""))
        original = profile.read_bytes()
        log = tmp_path / "rotation.log"
        command = [str(entry), "--config", str(profile), "run", "--session", "owner"]
        with Peer(command, env, tmp_path, 75, log) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/auth session deepseek\r")
            peer.terminal(b"Enter session-only key for deepseek")
            peer.send(rejected.encode() + b"\r")
            peer.terminal(b"Key available for deepseek")
            peer.send(b"Retry this exact request after updating credentials.\r")
            peer.terminal(b"HTTP 401")
            peer.send(b"/recovery pick\r")
            peer.terminal(b"Replace key for deepseek")
            peer.terminal(b"Provider rejected authentication")
            peer.send(b"\r")
            peer.terminal(b"Enter session-only key for deepseek")
            peer.send(replacement_key.encode() + b"\r")
            peer.terminal(b"The provider client has been refreshed")
            assert sent == [f"Bearer {rejected}"]
            peer.send(b"\x1b[B\r")
            peer.terminal(b"Authorize one resend")
            peer.send(b"\x1b[B\r")
            peer.terminal(b"Resend authorized")
            assert sent == [f"Bearer {rejected}"]
            peer.send(b"\x1b")
            peer.terminal(b"Enter sends")
            peer.send(b"/resume-turn\r")
            assert peer.terminal(b"The saved request succeeded.", b"provider_retry_changed") == b"The saved request succeeded."
            peer.send(b"/quit --after-turn\r")
            assert peer.process.wait(timeout=10) == 0
    assert sent == [f"Bearer {rejected}", f"Bearer {replacement_key}"]
    first, second = script.requests
    assert first["body"] == second["body"] and not script.failures
    assert profile.read_bytes() == original
    assert all(key.encode() not in log.read_bytes() for key in (rejected, replacement_key))
    journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
    [stream] = journal.streams(str(tmp_path), "coding")
    turn = CodingReceipts(journal, str(tmp_path), stream["id"], parent="owner")
    turn.load()
    assert turn.closed and turn.closed["response"] == "The saved request succeeded."


@contextmanager
def _strict_embedding_profile(profile):
    original = profile.read_bytes()
    strict = original.replace(
        b"[llmcore]\n",
        b"[llmcore]\nembedding_warm_up_enabled=true\nembedding_warm_up_strict=true\n"
        b'embedding_warm_up_models=["fixture-unavailable:embed"]\n',
        1,
    )
    assert strict != original
    profile.write_bytes(strict)
    try:
        yield
        assert profile.read_bytes() == strict
    finally:
        profile.write_bytes(original)


async def _browser_authorizes_timeout(tmp_path, entry, env, profile, turn):
    endpoint = tmp_path / "h.sock"
    path = f"api/turns/{turn.id}/provider-retry"
    host = [str(entry), "--config", str(profile), "host"]
    with local_host(tmp_path, env["HOME"], endpoint, command=host, env=env) as listener:
        async with ready_socket(listener, endpoint, tmp_path) as native, ClientSession() as session, AsyncExitStack() as tab:
            with browser_bridge(tmp_path, endpoint, "--control") as link:
                origin = {"Origin": link.url.rstrip("/")}
                view = await request(session, link, path)
                plain = view["reviews"]["plain"]
                with browser_bridge(tmp_path, endpoint) as reader:
                    state = await request(session, reader, path)
                    assert state["control"] is False and "reviews" not in state
                    await request(session, reader, path, method="POST", data=plain,
                                  headers={"Origin": reader.url.rstrip("/")}, status=403)
                await request(session, link, path, method="POST", data={**plain, "http_read_timeout": 8},
                              headers=origin, status=409)
                authorized = await request(session, link, path, method="POST", data=plain, headers=origin)
                review = (await request(session, link, path))["reviews"]["timeout"]
                assert review["at"] == authorized["sequence"]
                evaluate = await open_browser(tab, tmp_path, link)
                await browser_expect(evaluate, "document.querySelector('[data-view=recovery]').hidden === false")
                await asyncio.to_thread(evaluate, "document.querySelector('[data-view=recovery]').click()")
                await browser_expect(evaluate, "!!document.querySelector('#inspector input[type=number]')")
                await asyncio.to_thread(evaluate, "document.querySelector('#inspector input[type=number]').value = '8';"
                                                  "document.querySelector('#inspector .approval-actions button').click()")
                await browser_expect(evaluate, "document.querySelector('#inspector').innerText.includes('8s read timeout')")
                saved = await native.provider_retry_receipt(turn.id, at=review["at"], http_read_timeout=8)
                assert saved["sequence"] == authorized["sequence"] and saved["http_read_timeout"] == 8
            with browser_bridge(tmp_path, endpoint, "--control") as successor:
                headers = {"Origin": successor.url.rstrip("/")}
                recovered = await request(session, successor, path, method="POST",
                                          data={**review, "http_read_timeout": 8}, headers=headers)
                assert recovered == saved
                await request(session, successor, path, method="POST", data={**review, "http_read_timeout": 9},
                              headers=headers, status=409)


@pytest.mark.parametrize("surface", [
    "avui", "classic",
    pytest.param("attached", marks=pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")),
    pytest.param("browser", marks=pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")),
])
def test_installed_owner_resends_pinned_tool_feedback_with_a_longer_read_timeout(tmp_path, monkeypatch, surface):
    classic = surface != "avui"
    if surface != "classic":
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.coding_receipts import CodingReceipts

    class SlowFeedback(Script):
        def answer(self, body):
            feedback = [message for message in body["messages"] if message["role"] == "tool"]
            if not feedback:
                return ("read", "read_file_lines", {"path": "fixture.py", "offset": 1, "limit": 1})
            assert len(feedback) == 1 and "answer = 42" in feedback[0]["content"]

            def after_original_deadline():
                sleep(1.6)
                return "The saved file read confirms the answer."

            return after_original_deadline

    with replacement.serve(script := SlowFeedback()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        profile.write_text(
            profile.read_text().replace("deepseek", "vllm").replace('thinking="disabled"',
                'timeout=1\ntransport="httpx"\nfallback_context_length=32768')
            + "stream_tools=true\n",
        )
        original = profile.read_bytes()
        (tmp_path / "fixture.py").write_text("answer = 42\n")
        command = [str(entry), "--config", str(profile), "run", "--session", "owner",
                   "--engine", "lite", "--record-turns", "--provider", "vllm", "--model", "qwen4"]
        if classic:
            command.append("--no-tui")
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")

        # The PTY deadline includes process startup and all operator decisions.
        # The profile and recorded receipt exercise the actual HTTP deadlines.
        owner_timeout = 85
        with Peer(command, env, tmp_path, owner_timeout, tmp_path / "owner-retry.log") as peer:
            peer.terminal(b"wairu [owner]>" if classic else b"Enter sends")
            peer.send(b"Read fixture.py and report its answer.\r")
            peer.terminal(b"Provider read timed out.")
            peer.terminal(b"inspect the saved request.")
            peer.send(b"/model vllm:qwen4\r")
            peer.terminal(b"Use /recovery to inspect the saved turn.")
            [stream] = journal.streams(str(tmp_path), "coding")
            turn = CodingReceipts(journal, str(tmp_path), stream["id"], parent="owner")
            turn.load()
            assert turn.provider_retry_eligible and len(turn.results) == 1 and len(script.requests) == 2
            at = turn.tail
            if surface == "browser":
                with _strict_embedding_profile(profile):
                    asyncio.run(_browser_authorizes_timeout(tmp_path, entry, env, profile, turn))
                peer.send(b"/recovery\r")
            elif surface == "attached":
                socket_dir = tmp_path / "companion"
                socket_dir.mkdir(mode=0o700)
                endpoint = socket_dir / "host.sock"
                host = [str(entry), "--config", str(profile), "host"]
                attach = [str(entry), "turn", "attach", turn.id, "--socket", str(endpoint), "--conversation"]
                with _strict_embedding_profile(profile), local_host(tmp_path, env["HOME"], endpoint, command=host, env=env):
                    with Peer(attach, env, tmp_path, 30, tmp_path / "attached-retry.log", screen=True) as companion:
                        companion.terminal(b"watching conversation")
                        companion.send(b"/recovery\r")
                        companion.terminal(f"/retry-provider {at} authorizes".encode())
                        companion.send(f"/retry-provider {at}\r".encode())
                        companion.visible("Resend authorized")
                        turn.load()
                        authorization = turn.pending_provider_retry["sequence"]
                        at = turn.tail
                        attempt = f"/retry-provider {at} --retry-read-timeout"
                        companion.send(b"/recovery\r")
                        companion.terminal(f"{attempt} SECONDS".encode())
                        companion.send(f"{attempt} 0\r".encode())
                        companion.terminal(b"a positive whole number of seconds")
                        assert len(script.requests) == 2
                        companion.send(b"\x7f8\r")
                        companion.visible("8s read timeout")
                        turn.load()
                        assert turn.pending_provider_retry["sequence"] == authorization
                        updated_at = turn.tail
                        companion.send(f"{attempt} 9\r".encode())
                        companion.terminal(b"already has a different read timeout")
                        companion.send(b"\x7f8\r")
                        companion.visible("8s read timeout")
                        turn.load()
                        assert turn.tail == updated_at and len(script.requests) == 2
                        companion.send(b"\x11")
                        assert companion.process.wait(timeout=8) == 0
                peer.send(b"/recovery\r")
            elif classic:
                # Exercise the amendment path for an authorization already saved by the owner.
                peer.send(b"/recovery\r")
                peer.terminal(f"/retry-provider {at} authorizes".encode())
                peer.send(f"/retry-provider {at}\r".encode())
                peer.terminal(b"Resend authorized")
                turn.load()
                at = turn.tail
                peer.send(b"/recovery\r")
                peer.terminal(f"/retry-provider {at} --retry-read-timeout SECONDS".encode())
                peer.send(f"/retry-provider {at} --retry-read-timeout 8\r".encode())
            else:
                peer.send(b"/recovery pick\r")
                peer.terminal(b"Extend HTTP read timeout")
                peer.send(b"\x1b[B\r")
                peer.terminal(b"Read timeout in seconds")
                peer.send(b"0\r")
                peer.terminal(b"a positive whole number of seconds")
                assert len(script.requests) == 2
                peer.send(b"\x7f8\r")
                peer.terminal(b"Authorize resend with 8s read timeout")
                peer.send(b"\x1b[B\r")
            peer.terminal(b"Read timeout for this resend")
            assert len(script.requests) == 2 and profile.read_bytes() == original
            turn.load()
            assert turn.pending_provider_retry["http_read_timeout"] == 8 and len(turn.provider_retries) == 1
            if surface in ("attached", "browser"):
                peer.send(b"/resume-turn\r")
                peer.terminal(b"The saved file read confirms the answer.")
                peer.send(b"/quit\r")
            elif classic:
                peer.terminal(b"wairu [owner]>")
                peer.send(b"/quit\r")
            else:
                peer.send(b"\x1b")
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                peer.terminal(b"The saved file read confirms the answer.")
                peer.send(b"/quit --after-turn\r")
            assert peer.process.wait(timeout=8) == 0

        if surface == "classic":
            profile.write_bytes(original.replace(b"timeout=1\n", b"timeout=2\n"))
            with Peer(command, env, tmp_path, owner_timeout, tmp_path / "owner-retry-drift.log") as peer:
                peer.terminal(b"wairu [owner]>")
                peer.send(b"/resume-turn\r")
                peer.terminal(b"contract_changed")
                assert len(script.requests) == 2
                peer.send(b"/recovery\r")
                peer.terminal(b"Restore the recorded values and resume.")
                turn.load()
                assert turn.blocked["replay_changes"] == ["providers"]
                assert turn.pending_provider_retry["http_read_timeout"] == 8
                peer.terminal(b"wairu [owner]>")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=8) == 0

            profile.write_bytes(original)
            with Peer(command, env, tmp_path, owner_timeout, tmp_path / "owner-retry-restored.log") as peer:
                peer.terminal(b"wairu [owner]>")
                peer.send(b"/resume-turn\r")
                peer.terminal(b"The saved file read confirms the answer.")
                peer.terminal(b"wairu [owner]>")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=8) == 0

    assert len(script.requests) == 3 and script.requests[1] == script.requests[2] and not script.failures
    assert b"review switching models" not in (tmp_path / "owner-retry.log").read_bytes()
    turn.load()
    assert turn.closed and len(turn.results) == 1
    assert profile.read_bytes() == original


@pytest.mark.parametrize(("with_image", "classic"), [(False, False), (True, False), (True, True)],
                         ids=["text", "image", "classic-image"])
def test_installed_terminal_archives_a_refused_route_and_restores_the_draft(tmp_path, monkeypatch, with_image, classic):
    if not classic:
        pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.coding_receipts import CodingReceipts

    new_model = "gpt-4.1-mini"
    prompt = "Explain the validation boundary in this workspace."
    status = 401 if with_image else 404
    if with_image:
        from tests.integration.test_interactive_coding import QUEUED_IMAGE

        screenshot = tmp_path / "draft.png"
        screenshot.write_bytes(b64decode(QUEUED_IMAGE))

    class Refused(Script):
        def answer(self, body):
            assert body["messages"][-1]["content"] == prompt
            if with_image:
                content = body["messages"][-2]["content"]
                assert [part["image_url"]["url"] for part in content if part["type"] == "image_url"] == [
                    f"data:image/png;base64,{QUEUED_IMAGE}",
                ]
            if body["model"] != new_model:
                code = "invalid_api_key" if with_image else "model_not_found"
                return replacement.HttpFailure(status, {"message": "Fixture rejects the first route", "code": code})
            return "The draft reached the selected route."

    with replacement.serve(script := Refused()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", OPENAI_API_KEY="fixture-alternative-route-key",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        config = profile.read_text()
        initial_model = "gpt-4o-mini" if with_image else new_model
        if with_image:
            config = config.replace('default_provider="deepseek"', 'default_provider="openai"')
        profile.write_text(config + f'\n[providers.openai]\nbase_url="{base}/v1"\ndefault_model="{initial_model}"\n')
        command = [str(entry), "--config", str(profile), "run", "--session", "owner"]
        if classic:
            command.append("--no-tui")
        ready = b"wairu [owner]>" if classic else b"Enter sends"
        quit_command = b"/quit\r" if classic else b"/quit --after-turn\r"
        first = [*command, "--provider", "openai", "--model", initial_model] if classic else command
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        with Peer(first, env, tmp_path, 60, tmp_path / "restore-route.log") as peer:
            peer.terminal(ready)
            if with_image:
                peer.send(b"/image draft.png\r")
                peer.terminal(b"Attached draft.png" if classic else b"Image staged")
            peer.send(prompt.encode() + b"\r")
            rejected = b"provider rejected authentication" if classic else f"HTTP {status}".encode()
            assert peer.terminal(rejected, b"HTTP 400") == rejected, (
                script.failures, [(req["path"], tuple(req["body"])) for req in script.requests],
            )
            peer.terminal(b"review switching models for this prompt.")
            if with_image:
                screenshot.unlink()
            # Keep the original nested action covered in the AVUI image case.
            shortcut = classic or not with_image
            peer.send(b"/recovery route\r" if shortcut else b"/recovery pick\r")
            if classic:
                peer.terminal(b"Type draft to archive and choose another model")
            else:
                if shortcut:
                    peer.terminal(b"Review model change")
                else:
                    peer.terminal(b"Resume saved turn")
                    peer.send(b"\x1b[F\x1b[A\x1b[A\r")
                peer.terminal(b"and choose another model")
            [stream] = journal.streams(str(tmp_path), "coding")
            original = CodingReceipts(journal, str(tmp_path), stream["id"], parent="owner")
            original.load()
            assert original.archived is None and len(script.requests) == 1

            peer.send(b"draft\r" if classic else b"\x1b[F\r")
            peer.terminal(b"Choose a vision model for the draft" if with_image else b"Choose a provider")
            assert len(script.requests) == 1
            original.load()
            assert original.archived and not original.effects and not original.steps

            if classic:
                peer.send(f"openai:{new_model}\r".encode())
                peer.terminal(b"Choose reasoning effort")
                peer.send(b"default\r")
                peer.terminal(b"Original prompt restored with 1 image")
                peer.terminal(prompt.encode())
            elif with_image:
                peer.send(b"\x1b[F openai:" + new_model.encode())
            else:
                peer.send(b"openai environment")
                peer.terminal(b"1 matching provider")
                peer.send(b"\r")
                peer.terminal(b"Choose a model on openai")
            if not classic:
                peer.send(b"\r")
                peer.terminal(b"Choose effort")
                peer.send(b"\r")
                peer.terminal(b"Route selected")
            assert len(script.requests) == 1
            peer.send(b"\r")
            peer.terminal(b"The draft reached the selected route.")
            peer.send(quit_command)
            assert peer.process.wait(timeout=10) == 0

        from wairu.repl.recovery import TurnRecovery

        with monkeypatch.context() as local:
            local.chdir(tmp_path)
            local.setenv("HOME", env["HOME"])
            with pytest.raises(ValueError, match="No restorable draft"):
                asyncio.run(TurnRecovery(SimpleNamespace(session_id="another")).archived_draft(original.id))

        with Peer(command, env, tmp_path, 45, tmp_path / "recover-archived-text.log") as peer:
            peer.terminal(ready)
            peer.send(f"/recovery draft {original.id}\r".encode())
            peer.terminal(b"Original prompt restored with 1 image" if with_image else b"Original prompt restored")
            assert len(script.requests) == 2
            peer.send(b"\r")
            peer.terminal(b"The draft reached the selected route.")
            peer.send(quit_command)
            assert peer.process.wait(timeout=10) == 0
    assert len(script.requests) == 3 and not script.failures


def test_installed_classic_keeps_an_image_caption_until_a_vision_route_is_selected(tmp_path, monkeypatch):
    from tests.integration.test_interactive_coding import QUEUED_IMAGE

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    model = "gpt-4.1-mini"
    prompt = "Describe this screenshot."
    image = tmp_path / "screen detail.png"
    image.write_bytes(b64decode(QUEUED_IMAGE))

    class Vision(Script):
        def answer(self, body):
            assert body["model"] == model
            assert body["messages"][-1]["content"] == prompt
            actual = body["messages"][-2]["content"]
            assert [part["image_url"]["url"] for part in actual if part["type"] == "image_url"] == [
                f"data:image/png;base64,{QUEUED_IMAGE}",
            ]
            return "The screenshot reached the vision model."

    with replacement.serve(script := Vision()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", OPENAI_API_KEY="fixture-vision-key",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as stream:
            stream.write(f'\n[providers.openai]\nbase_url="{base}/v1"\ndefault_model="{model}"\n')
        command = [str(entry), "--config", str(profile), "run", "--no-tui", "--session", "owner",
                   "--provider", "deepseek", "--model", "deepseek-v4-pro"]
        with Peer(command, env, tmp_path, 45, tmp_path / "classic-vision.log") as peer:
            peer.terminal(b"wairu [owner]>")
            peer.send(f'/image "{image.name}" {prompt}\r'.encode())
            peer.terminal(b"Choose a vision model for the draft")
            image.unlink()
            peer.send(b"\r")
            peer.terminal(b"Images stay staged")
            peer.terminal(prompt.encode())
            assert not script.requests
            peer.send(b"\r")
            peer.terminal(b"Choose a vision model for the draft")
            peer.send(f"openai:{model}\r".encode())
            peer.terminal(b"Choose reasoning effort")
            peer.send(b"default\r")
            peer.terminal(b"Draft restored. Press Enter to send")
            peer.terminal(prompt.encode())
            assert not script.requests
            peer.send(b"\r")
            peer.terminal(b"The screenshot reached the vision model.")
            peer.send(b"/image\r")
            peer.terminal(b"No images staged")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        from wairu.sessions.coding_receipts import CodingReceipts

        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(tmp_path), "coding")
        turn = CodingReceipts(journal, str(tmp_path), stream["id"], parent="owner")
        turn.load()
        assert turn.closed and turn.opened["display_prompt"] == prompt
        assert turn.opened["options"]["require_attachments"] is True
        assert turn.opened["options"]["attachments"] == [{"media_type": "image/png", "data": QUEUED_IMAGE}]
    assert len(script.requests) == 1 and not script.failures


def test_installed_avui_reopens_a_failed_attempt_without_trace_capture(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    private = "fixture-provider-response-that-should-stay-private"

    class AccessDenied(Script):
        def answer(self, body):
            return replacement.HttpFailure(403, {"message": private, "type": "permission_error"})

    script = AccessDenied()
    log = tmp_path / "terminal.log"
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite",
                   "--tui-backend", "avui", "--provider", "deepseek", "--model", replacement.MODEL,
                   "--record-turns", "--session", "owner"]
        with Peer(command, env, tmp_path, 45, log) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Check this model access.\r")
            peer.terminal(b"HTTP 403")
            peer.terminal(b"model access.")
            peer.terminal(b"Use /recovery pick")
            peer.send(b"/status\r")
            peer.terminal(b"Last provider attempt")
            peer.terminal(f"deepseek:{replacement.MODEL} \u00b7 failed \u00b7 HTTP 403".encode())
            peer.kill()

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(tmp_path), "coding")
        recovery_command = [str(entry), "turn", "recovery", turn["id"], "--json"]
        snapshot = subprocess.run(recovery_command, env=env, cwd=tmp_path, check=True, timeout=15, capture_output=True)
        data = json.loads(snapshot.stdout)
        observed = data["provider_outcome"]
        [route] = observed["routes"]
        assert observed["failure"]["kind"] == "permission" and observed["failure"]["status_code"] == 403
        with journal.transaction() as db:
            raw = db.execute("SELECT result FROM coding_provider_outcomes WHERE turn_id=? AND attempt_seq=?",
                             (turn["id"], observed["attempt_sequence"])).fetchone()["result"]
        extensions = {"http_transfers", "dispatch_timing", "context_packing", "stream_activity", "native_input"}
        assert json.loads(raw) == {**{key: value for key, value in observed.items() if key not in {"failure", "routes"}},
                                   "routes": [{key: value for key, value in route.items() if key not in extensions}]}
        from llmcore.routing.context_manifest import AttemptContextPolicy

        if hasattr(AttemptContextPolicy, "capture_native_input"):
            body = script.requests[0]["body"]
            prepared = json.dumps({key: body[key] for key in ("messages", "tools", "response_format") if key in body},
                                  ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            assert route["native_input"] == {"version": 1, "exchange": 1, "input_bytes": len(prepared.encode()),
                                             "input_tokens": (len(prepared) + 3) // 4}
        assert observed["step"] == 0 and observed["attempt_sequence"] == data["recovery"]["attempt_sequence"]
        assert route["duration_ns"] >= 0
        assert {key: route[key] for key in ("instance", "model", "outcome", "status_code")} == {
            "instance": "deepseek", "model": replacement.MODEL, "outcome": "failed", "status_code": 403,
        }
        phases = route["phases"]
        assert phases[0] == {"phase": "resolved", "elapsed_ns": 0}
        assert phases[1]["phase"] == "adapter_entered"
        assert phases[-1] == {"phase": "finished", "elapsed_ns": route["duration_ns"]}
        elapsed = [phase["elapsed_ns"] for phase in phases]
        assert elapsed == sorted(elapsed)
        wire = route["http"]
        assert wire["state"] == "observed" and wire["missing"] == 0 and not wire["limited"]
        [exchange] = wire["exchanges"]
        assert exchange.keys() == {"exchange", "status_code", "outcome", "duration_ns"}
        assert exchange["exchange"] == 1 and exchange["status_code"] == 403 and exchange["outcome"] == "eof"
        assert exchange["duration_ns"] >= 0
        assert private.encode() not in snapshot.stdout

        history = subprocess.run([str(entry), "turn", "attempts", turn["id"], "--json"], env=env, cwd=tmp_path,
                                 check=True, timeout=15, capture_output=True)
        [request] = json.loads(history.stdout)["requests"]
        assert request["state"] == "unconfirmed" and request["provider_outcome"] == observed
        assert private.encode() not in history.stdout

        reopened = tmp_path / "reopened.log"
        with Peer(command, env, tmp_path, 45, reopened, screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/status\r")
            peer.terminal(b"Recorded provider outcome")
            peer.terminal(f"deepseek:{replacement.MODEL} \u00b7 failed \u00b7 HTTP 403".encode())
            peer.terminal("Model requests · 1 recorded · 1 unconfirmed".encode())
            peer.send(b"/status providers deepseek\r")
            peer.terminal(b"Last recorded provider attempt")
            peer.terminal(f"deepseek:{replacement.MODEL} \u00b7 failed \u00b7 HTTP 403".encode())
            peer.send(b"/status attempts deepseek --limit 1\r")
            peer.terminal(b"Provider Attempt History")
            peer.terminal(f"request #{observed['attempt_sequence']}".encode())
            peer.terminal(f"deepseek:{replacement.MODEL} \u00b7 failed \u00b7 HTTP 403".encode())
            peer.terminal(b"Wire #1 HTTP 403")
            peer.send(f"/status attempts --turn {turn['id']}\r".encode())
            peer.terminal(b"Recorded turn")
            peer.terminal(b"unconfirmed")
            peer.terminal(b"Provider denied access (HTTP 403)")
            peer.terminal(b"Wire #1 HTTP 403")
            peer.terminal(b"Provider phases: route resolved")
            if "native_input" in route:
                peer.terminal(b"tokens by character estimate")
            peer.send(b"\r")
            peer.terminal(f"Tools \u00b7 request #{observed['attempt_sequence']}".encode())
            peer.terminal(b"Attempt outcome")
            peer.send(b"\x1b")
            peer.terminal(b"Provider request history")
            peer.send(b"\x1b")
            peer.terminal(b"Enter sends")
            peer.send(b"/recovery\r")
            peer.terminal(b"Provider diagnosis")
            peer.terminal(f"observation \u00b7 request #{observed['attempt_sequence']}".encode())
            peer.terminal(b"Wire #1 HTTP 403")
            peer.send(b"/usage last\r")
            peer.visible(
                "Model request pending",
                "Model requests · 1 recorded · 1 unconfirmed",
                "No settled model usage observed yet",
            )
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert len(script.requests) == 1 and not script.failures
    assert private.encode() not in log.read_bytes() + reopened.read_bytes()


def test_installed_avui_shows_provider_retry_interval_live_and_after_restart(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    class Unavailable(Script):
        def answer(self, body):
            return replacement.HttpFailure(
                503, {"message": "private-service-details", "code": "service_unavailable"},
                headers={"Retry-After": "15", "x-should-retry": "false"},
            )

    script = Unavailable()
    with replacement.serve(script) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite",
                   "--tui-backend", "avui", "--provider", "deepseek", "--model", replacement.MODEL,
                   "--record-turns", "--session", "owner"]
        with Peer(command, env, tmp_path, 45, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Review the model route.\r")
            peer.terminal(b"HTTP 503")
            peer.terminal(b"15.00 s")
            peer.kill()

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(tmp_path), "coding")
        with Peer(command, env, tmp_path, 45, tmp_path / "reopened.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/status attempts --turn {turn['id']}\r".encode())
            peer.terminal(b"Provider diagnosis")
            peer.terminal(b"Provider service error (HTTP 503)")
            peer.terminal(b"15.00 s")
            peer.send(b"\x1b")
            peer.terminal(b"Enter sends")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert len(script.requests) == 1 and not script.failures
    assert all(b"private-service-details" not in (tmp_path / filename).read_bytes()
               for filename in ("first.log", "reopened.log"))


def test_installed_avui_keeps_http_boundaries_when_the_stream_is_killed(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    from tests.integration.test_guarded_coding_recovery import guarded_coding
    from wairu.sessions.journal import _is_contention
    from wairu.sessions.turn_recovery import read_turn_recovery

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu Next entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    received, allow_headers, release = Event(), Event(), Event()
    tail = b"data: [DONE]\n\n"
    partial = (
        b'data: {"id":"open-stream","object":"chat.completion.chunk","model":"deepseek-chat",'
        b'"choices":[{"index":0,"delta":{"content":"An unfinished fixture response."},"finish_reason":null}]}\n\n'
    )

    def respond(request, wire):
        received.set()
        if not allow_headers.wait(30):
            return
        request.send_response(200)
        request.send_header("Content-Type", "text/event-stream")
        request.send_header("Content-Length", str(len(partial) + len(tail)))
        request.end_headers()
        request.wfile.write(partial)
        request.wfile.flush()
        release.wait(30)

    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")

    def checkpoint(test):
        deadline = monotonic() + 20
        contention = None
        while monotonic() < deadline:
            try:
                report = read_turn_recovery(journal, workspace, parent="owner")
            except sqlite3.OperationalError as exc:
                if not _is_contention(exc):
                    raise
                contention = exc
                report = None
            if report:
                for route in report.get("provider_outcome", {}).get("routes", ()):
                    for exchange in route.get("http", {}).get("exchanges", ()):
                        if test(route, exchange):
                            return report, route, exchange
            sleep(0.025)
        if contention is not None:
            raise AssertionError("The held-stream checkpoint did not appear after journal contention") from contention
        pytest.fail("The HTTP checkpoint did not appear while the stream was held")

    with guarded_coding(tmp_path, "deepseek", "deepseek-chat", respond=respond) as harness:
        command = [str(entry), "--config", str(harness.config), "run", "--engine", "lite",
                   "--record-turns", "--tui-backend", "avui", "--session", "owner"]
        try:
            with Peer(command, harness.env, tmp_path, 60, tmp_path / "held-http.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"Check the held response.\r")
                assert received.wait(35), "The fixture did not receive the model request"
                _, route, exchange = checkpoint(lambda _, row: "status_code" not in row)
                assert route["outcome"] == "unconfirmed" and exchange == {"exchange": 1, "outcome": "unconfirmed"}
                assert [entry["phase"] for entry in route["phases"]][:2] == ["resolved", "adapter_entered"]
                allow_headers.set()
                active, route, exchange = checkpoint(lambda route, row: (
                    row.get("status_code") == 200 and route["phases"][-1]["phase"] == "stream_consumed"
                    and route.get("client_timing", {}).get("first_payload", {}).get("kinds") == ["text"]
                    and any(transfer["exchange"] == row["exchange"] and transfer.get("response_bytes") == len(partial)
                            for transfer in route.get("http_transfers", ()))
                ))
                assert active["coordinator_active"] and route["outcome"] == exchange["outcome"] == "unconfirmed"
                peer.kill()
        finally:
            allow_headers.set()
            release.set()
        result = harness.cli("turn", "recovery", active["turn_id"], "--json")
        assert not result["coordinator_active"] and result["recovery"]["retry_eligible"]
        assert result["provider_outcome"] == active["provider_outcome"]
        assert [entry["phase"] for entry in route["phases"]] == [
            "resolved", "adapter_entered", "stream_opened", "stream_consumed",
        ]
        assert "capture_open" not in json.dumps(result) and "An unfinished fixture response." not in json.dumps(result)
        assert len(harness.calls) == 1
