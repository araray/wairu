"""Verify that a native AVUI turn reuses its recorded cut after process loss."""

import inspect
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from threading import Event
from uuid import uuid4

import pytest

from tests.integration import test_interactive_handoff as conversation_fixture
from tests.integration.test_process_jobs import until
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.headless_compaction import (
    INTERACTIVE_COMPACTION_EVENT,
    INTERACTIVE_COMPACTION_SKIPPED,
)
from wairu.sessions.journal import SessionJournal
from wairu.sessions.turn_steering import queue_steering


@pytest.mark.parametrize(("available", "guarded", "active_offload"), [
    pytest.param(True, False, False, id="serving-cut"),
    pytest.param(False, False, False, id="local-fallback"),
    pytest.param(True, True, False, id="guarded-serving-cut"),
    pytest.param(True, False, True, id="serving-active-feedback"),
])
def test_avui_serving_tokenizer_recovers_the_saved_decision(tmp_path, monkeypatch, available, guarded, active_offload):
    from llmcore.context.native_input import measure_native_input

    from benchmarks import replacement as fixture

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "archived.txt"
    marker, active_marker = "ARCHIVED-SOURCE-147", "CURRENT-SOURCE-27"
    source.write_text("Earlier settled evidence.\n" * 72 + marker + "\n" + "Later settled evidence.\n" * 60)
    current_file = workspace / "current.txt"
    current_file.write_text(("Earlier current text. " * 530 + active_marker + " Later current text." * 240) if active_offload
                            else active_marker + "\n" + "More current evidence.\n" * 62)
    wanted = "current" if active_offload else "archived"
    prompt = f"Read both files and recover the exact {wanted} source marker."
    final = f"Recovered the exact {wanted} source marker."
    reserve = 500
    probes = []

    def count(body):
        return measure_native_input(body)[0] + 4600

    class Script(fixture.CodingScript):
        window = None
        refused = False

        def observe_window(self, body):
            if self.window is None:
                self.window = count(body) + reserve + 64
            return self.window

        def answer(self, body):
            messages = body["messages"]
            if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                return super().answer(body)
            step = len(self.checks)
            self.checks.append(step)
            if step == 0:
                return "archive", "read_file_ranges", {"ranges": [{"path": "archived.txt", "limit": 133}]}
            if step == 1:
                self.original = fixture.native_feedback(messages, "archive")[-1][1].encode()
                self.offset = self.original.index(marker.encode())
                assert count(body) < self.observe_window(body) - reserve
                if active_offload:
                    return "current", "read_file", {"path": "current.txt"}
                return "current", "read_file_ranges", {"ranges": [{"path": "current.txt", "limit": 63}]}
            if step == 2:
                current = fixture.native_feedback(messages, "current")[-1][1]
                assert sum(row["role"] == "user" and row.get("content") == prompt for row in messages) == 1
                if not available:
                    assert fixture.native_feedback(messages, "archive")[-1][1].encode() == self.original
                    return final
                if count(body) > self.window - reserve:
                    self.refused = True
                    return fixture.HttpFailure(400, {"code": "context_length_exceeded"})
                assert not fixture.native_feedback(messages, "archive")
                if active_offload:
                    assert active_marker not in current
                    return "saved", "read_saved_text", {"ref": json.loads(current)["saved_text"],
                                                       "offset": self.active_offset, "limit": len(active_marker)}
                assert active_marker in current
                [quote] = [row for message in messages for line in (message.get("content") or "").splitlines()
                           if line.startswith("{") and "saved_text" in (row := json.loads(line))]
                return "saved", "read_saved_text", {"ref": quote["saved_text"], "offset": self.offset, "limit": len(marker)}
            assert step == 3
            page = json.loads(fixture.native_feedback(messages, "saved")[-1][1])
            original = self.active_original if active_offload else self.original
            assert page["data"] == (active_marker if active_offload else marker)
            assert page["data"].encode() == original[page["start"]:page["end"]]
            return final

    script = Script("wairu", workspace)

    def tokenize(body):
        probes.append(body)
        current = fixture.native_feedback(body["messages"], "current")
        if not available and current:
            return fixture.HttpFailure(501, {"message": "Tokenization is unavailable"})
        if active_offload and current and active_marker in current[-1][1]:
            script.active_original = current[-1][1].encode()
            script.active_offset = script.active_original.index(active_marker.encode())
        return {"count": count(body), "max_model_len": script.observe_window(body)}

    decision_kind = ("feedback.offloaded" if active_offload else
                     "context.interactive_compacted" if available else "context.interactive_tokenizer_fallback")
    crash = f"""
import os
import signal
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def stop(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == {decision_kind!r} and kwargs.get('step') == 2:
        os.kill(os.getpid(), signal.SIGKILL)

CodingReceipts.add = stop
next_main()
"""
    with fixture.serve(script, tokenize=tokenize) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["TERM"] = "xterm-256color"
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        # Compare the measured prompt to the archived prompt sent after restart.
        with profile.open("a") as settings:
            settings.write('\n[providers.serving]\ntype="vllm"\ntransport="httpx"\n'
                           f'base_url="{endpoint}/v1"\ndefault_model="{fixture.MODEL}"\n'
                           'fallback_context_length=32768\nrendered_chat_tokenizer="auto"\n'
                           f'[context_management]\nreserved_response_tokens={reserve}\n'
                           '[wairu.plugins.files]\nbatch_reads=true\n'
                           '[wairu.compaction]\nkeep_recent=1\ninteractive_threshold_tokens=16000\n'
                           'interactive_reopen_text_reads=true\ninteractive_tokenizer="provider"\n'
                           'retire_recent_sources=false\ninteractive_retire_stale_sources=false\n')
        traces = workspace / "traces"
        traces.mkdir()
        command = [*flags[:2], "run", "--engine", "lite", "--tui-backend", "avui", "--trace-dir", str(traces), "--trace-context"]
        launch = [*command, "--record-turns", "--model", f"serving:{fixture.MODEL}"]
        if guarded:
            cards = tmp_path / "cards"
            cards.mkdir()
            (cards / "serving.json").write_text(json.dumps({
                "provider": "serving", "model_id": fixture.MODEL, "model_type": "chat",
                "context": {"max_input_tokens": 32768, "max_output_tokens": 2048},
                "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
            }))
            with profile.open("a") as settings:
                settings.write('auto="literal"\nreactive=true\n'
                               f'[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n')
            code, expired, output, error = fixture.invoke(
                entry, [*flags[:2], "budget", "create", "--usd", "1", "--max-output-tokens", "100"], env, workspace, 30,
            )
            assert code == 0 and not expired, error
            budget = json.loads(output)["budget_id"]
            launch.extend(("--budget", budget))
        with Peer([sys.executable, "-B", "-c", crash, *launch], env, workspace, 50, tmp_path / "before.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(prompt.encode() + b"\r")
            while peer.process.poll() is None and not script.refused and not script.failures:
                try:
                    peer.read("the saved tokenizer decision")
                except ValueError:
                    break  # EOF after the process cut.
            assert not script.refused and not script.failures, (script.refused, script.failures)
            assert peer.process.wait(timeout=5) == -signal.SIGKILL and script.checks == [0, 1]
        before_probes = len(probes)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(workspace), "coding")
        turn_id = turn["id"]
        source.write_text("The current working copy has different evidence.\n")
        updated = profile.read_text().replace('interactive_tokenizer="provider"', 'interactive_tokenizer="local"')
        resume = [str(entry), *command, "--resume-turn", turn_id]
        if active_offload:
            current_file.write_text("The current file was also replaced before resume.\n")
        if available and not guarded and not active_offload:
            redirected = fixture.CodingScript("wairu", workspace)
            redirected_probes = []

            def unexpected_tokenize(body):
                redirected_probes.append(body)
                return {"count": 1, "max_model_len": 4096}

            with fixture.serve(redirected, tokenize=unexpected_tokenize) as other:
                profile.write_text(updated.replace(endpoint, other))
                with Peer(resume, env, workspace, 35, tmp_path / "redirected.log") as peer:
                    peer.terminal(b"Resume with the original configuration", b"destination changed")
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=10) == 0
            assert not redirected.requests and not redirected_probes and script.checks == [0, 1]
        profile.write_text(updated)
        with Peer(resume, env, workspace, 50, tmp_path / "resumed.log") as peer:
            peer.terminal(final.encode())
            until(lambda: any(row["kind"] == "turn.closed" for row in journal.replay(str(workspace), "coding", turn_id)))
            peer.send(b"/context --recovery\r")
            evidence = (b"Serving feedback" if active_offload else
                        b"provider-rendered tokens" if available else b"Serving tokenizer fallback")
            peer.terminal(evidence)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        if guarded:
            code, expired, output, error = fixture.invoke(
                entry, [*flags[:2], "budget", "show", budget, "--attempts"], env, workspace, 30,
            )
            assert code == 0 and not expired, error
            attempts = json.loads(output)["attempts"]
            assert len(attempts) == len(script.checks) == 4 and {attempt["state"] for attempt in attempts} == {"settled"}
    assert script.checks == (list(range(4)) if available else list(range(3))) and not script.failures
    receipts = list(journal.replay(str(workspace), "coding", turn_id))
    assert not any(row["kind"] == "attempt.context_rejected" for row in receipts)
    [decision] = [row for row in receipts if row["kind"] == decision_kind and row["body"]["step"] == 2]
    measured = decision["body"]
    if available:
        [start] = [row for row in receipts if row["kind"] == "attempt.started" and row["body"]["step"] == 2]
        if active_offload:
            measurement = measured["serving"]
            assert start["body"]["rolling_cut_sequence"] == measurement["pressure_sequence"]
            assert measurement["before_tokens"] > measurement["context_window"] - reserve >= measurement["after_tokens"]
        else:
            measurement = measured
            assert start["body"]["rolling_cut_sequence"] == decision["seq"]
            assert measured["before_tokens"] > measured["watermark_tokens"] >= measured["after_tokens"]
        [measured_cut] = [probe for probe in probes[:before_probes]
                          if fixture.native_feedback(probe["messages"], "current") and count(probe) == measurement["after_tokens"]
                          and not fixture.native_feedback(probe["messages"], "archive")]
        [dispatched] = [item["body"] for item in script.requests if fixture.native_feedback(item["body"]["messages"], "current")
                        and not fixture.native_feedback(item["body"]["messages"], "saved")]
        assert dispatched["messages"] == measured_cut["messages"] and dispatched["tools"] == measured_cut["tools"]
    else:
        assert measured["reason"] == "unavailable" and len(probes) == before_probes


@pytest.mark.parametrize(("rolling", "local_window", "successive", "changed_resend"), [
    (False, False, False, False), (True, False, False, False), (False, True, False, False),
    (False, True, True, False), (True, False, False, True),
], ids=["first-cut", "after-rolling-cut", "local-window", "successive", "changed-resend"])
def test_avui_reopens_active_sources_after_a_definitive_context_retry(
    tmp_path, monkeypatch, rolling, local_window, successive, changed_resend,
):
    from benchmarks import replacement as fixture
    from wairu.sessions.coding_handoff import CATEGORY
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_ancestry import inspect_ancestry
    from wairu.sessions.trace_export import export_shareable_trace
    from wairu.sessions.trace_timeline import project_coding_timeline

    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    captures = workspace / "trace"
    captures.mkdir()
    archived = workspace / "archive.txt"
    marker = "original active source evidence"
    archived.write_text("Settled background.\n" * 70 + marker + "\n" + "More background.\n" * 70)
    (workspace / "companion.txt").write_text("The other source.\n")
    (workspace / "current.txt").write_text("Keep this active result unchanged.\n")
    if successive:
        (workspace / "large.txt").write_text("The next file has its own verification evidence.\n" * 140)
    prompt = "Read the two saved sources and use the current observation."
    final = "Reopened the original active source."
    scope = str(workspace)

    def quotes(messages):
        return [row for message in messages if message["role"] == "assistant"
                for line in (message.get("content") or "").splitlines() if line.startswith("{")
                and "saved_text" in (row := json.loads(line))]

    class Script(fixture.CodingScript):
        prior = None

        def answer(self, body):
            messages = body["messages"]
            if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                return super().answer(body)
            if self.prior:
                assert self.prior in [message["content"] for message in messages]
            step = len(self.checks)
            self.checks.append(step)
            if step == 0:
                return "archive", "read_file_ranges", {"ranges": [{"path": "archive.txt", "limit": 141},
                                                                    {"path": "companion.txt", "limit": 1}]}
            if step == 1:
                self.archive = fixture.native_feedback(messages, "archive")[-1][1].encode()
                self.offset = self.archive.index(marker.encode())
                return "current", "read_file_lines", {"path": "current.txt", "limit": 1}
            if step == 2 and not local_window:
                self.active = fixture.native_feedback(messages, "current")
                self.before = len(json.dumps(messages).encode())
                if rolling:
                    [earlier] = quotes(messages)
                    self.ref = earlier["saved_text"]
                return fixture.HttpFailure(400, {
                    "type": "BadRequestError", "param": "input_tokens", "code": 400,
                    "message": "This model's maximum context length is 6144 tokens. However, your prompt contains "
                               "6145 input tokens, which exceeds this limit even without any output tokens.",
                })
            if step == (2 if local_window else 3):
                self.after = len(json.dumps(messages).encode())
                assert self.after < self.before and fixture.native_feedback(messages, "current") == self.active
                assert sum(m["role"] == "user" and m["content"] == prompt for m in messages) == 1
                [quote] = quotes(messages)
                assert not rolling or quote["saved_text"] == self.ref
                if rolling:
                    assert quote["source_revision_superseded"] is True
                    assert quote["reread_paths"] == ["archive.txt", "companion.txt"]
                    assert "head" not in quote and "tail" not in quote
                self.ref = quote["saved_text"]
                return "saved", "read_saved_text", {"ref": self.ref, "offset": self.offset, "limit": 128}
            assert self.ref in {quote["saved_text"] for quote in quotes(messages)}
            if rolling and step == 5:
                pages = json.loads(fixture.native_feedback(messages, "live")[-1][1])["results"]
                assert [page["lines"] for page in pages] == [
                    ["1|Changed after the interrupted retry."],
                    ["1|Changed companion source."],
                ]
                return final
            if successive and step == 4:
                later = json.loads(fixture.native_feedback(messages, "later")[-1][1])
                assert later["path"].endswith("large.txt") and later["compacted"] and later["next_read"]["offset"] > 1
                return "saved-again", "read_saved_text", {"ref": self.ref, "offset": self.offset, "limit": len(marker)}
            if successive and step == 5:
                page = json.loads(fixture.native_feedback(messages, "saved-again")[-1][1])
                assert page["data"] == marker
                return final
            assert step == (3 if local_window else 4)
            page = json.loads(fixture.native_feedback(messages, "saved")[-1][1])
            assert page["data"].startswith(marker) and page["data"].encode() == self.archive[page["start"]:page["end"]]
            if rolling:
                return "live", "read_file_ranges", {
                    "ranges": [{"path": path, "limit": 1} for path in ("archive.txt", "companion.txt")],
                }
            if successive:
                return "later", "read_file_lines", {"path": "large.txt", "limit": 140}
            return final

    crash = """
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts

record = CodingReceipts.add
async def stop(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == 'context.retry.prepared':
        if '--resume-turn' not in sys.argv or (os.environ.get('WAIRU_TEST_SUCCESSIVE') and kwargs['step'] == 4):
            os._exit(74)
    if (os.environ.get('WAIRU_TEST_RETRY_FRESHNESS_CUT') and kind == 'attempt.started'
            and kwargs.get('context_retry_sequence') and kwargs.get('live_handoff_source_retirement')):
        os._exit(74)

CodingReceipts.add = stop
if os.environ.get('WAIRU_TEST_NATIVE_INPUT_WINDOW'):
    from llmcore.context.recovery import ContextRecovery, ContextRecoveryDispatch

    preflight = Path('native-preflight.json')
    native_check = ContextRecoveryDispatch.check

    def use_serving_window(self, body, **kwargs):
        active = next((row.get('tool_call_id') for row in reversed(body['messages']) if row['role'] == 'tool'), None)
        if active == 'current':
            if not preflight.exists():
                original = native_check(replace(self, policy=ContextRecovery()), body, **kwargs)
                window = original.input_tokens + original.reserved_tokens - 1
                preflight.write_text(json.dumps({'window': window, 'messages': body['messages']}))
            else:
                window = json.loads(preflight.read_text())['window']
            self = replace(self, context_window=window)
        return native_check(self, body, **kwargs)

    ContextRecoveryDispatch.check = use_serving_window
if os.environ.get('WAIRU_TEST_SUCCESSIVE'):
    from llmcore.memory import context_builder

    prepare = context_builder.build_context_payload
    preparation_window = Path('later-preparation-window')
    async def prepare_window(**kwargs):
        required = set(kwargs['required_tool_result_ids'])
        if any(row.id in required and row.tool_call_id == 'later' for row in kwargs['session'].messages):
            if not preparation_window.exists():
                full = await prepare(**kwargs)
                reserve = full.max_tokens_for_model - full.available_context_tokens
                preparation_window.write_text(str(full.mandatory_input_tokens + reserve - 1))
            kwargs['max_model_tokens'] = int(preparation_window.read_text())
        return await prepare(**kwargs)

    context_builder.build_context_payload = prepare_window
next_main()
"""
    script = Script("wairu", workspace)
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        watermark = 6000 if rolling else 64000
        with profile.open("a") as settings:
            if local_window:
                settings.write('direct_input_window_preflight=true\n')
                env["WAIRU_TEST_NATIVE_INPUT_WINDOW"] = "1"
            settings.write('\n[providers.retry-vllm]\ntype="vllm"\ntransport="httpx"\n'
                           f'base_url="{endpoint}/v1"\ndefault_model="{fixture.MODEL}"\nfallback_context_length=32768\n'
                           '\n[wairu.plugins.files]\nbatch_reads=true\n'
                           '\n[wairu.compaction]\nauto="literal"\nreactive=true\nkeep_recent=1\n'
                           f'interactive_threshold_bytes={watermark}\ninteractive_reopen_text_reads=true\n')
            if successive:
                settings.write('max_context_retries=2\n')
                env["WAIRU_TEST_SUCCESSIVE"] = "1"
        command = [*flags[:2], "run", "--engine", "lite", "--tui-backend", "avui",
                   "--trace-dir", str(captures), "--trace-context"]
        launch = [*command, "--record-turns", "--model", f"retry-vllm:{fixture.MODEL}"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        existing = None
        if rolling:
            store = tmp_path / "sessions"
            store.mkdir()
            transcript = conversation_fixture.conversation()
            (store / "owner.json").write_text(transcript.model_dump_json())
            monkeypatch.setattr(conversation_fixture, "default_journal", lambda: journal)
            existing = conversation_fixture._closed_turn(workspace, transcript.messages, "owner", "retry-vllm", fixture.MODEL).id
            handoff = [*flags[:2], "turn", "handoff", existing, "--session", "owner", "--keep-recent", "2"]
            code, expired, output, error = fixture.invoke(entry, handoff, env, workspace, 25)
            assert code == 0 and not expired, error.decode(errors="replace")
            draft = json.loads(output)
            script.prior = draft["text"]
            commit = fixture.invoke(entry, [*handoff, "--commit", draft["proposal"]], env, workspace, 25)
            assert commit[:2] == (0, False), commit[2:]
            launch.extend(("--session", "owner"))
        with Peer([sys.executable, "-B", "-c", crash, *launch], env, workspace, 55, tmp_path / "before.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(prompt.encode() + b"\r")
            try:
                while peer.process.poll() is None:
                    try:
                        peer.read("the recorded context retry")
                    except ValueError:
                        # The PTY reaches EOF as the crash barrier exits.
                        break
                exited = peer.process.wait(timeout=5)
            except (TimeoutError, subprocess.TimeoutExpired):
                [item] = [row for row in journal.streams(scope, "coding") if row["id"] != existing]
                failures = [row["body"].get("code") for row in journal.replay(scope, "coding", item["id"])
                            if row["kind"] == "context.retry.stopped"]
                pytest.fail(f"The retry was not saved before timeout. Stops: {failures}. Model steps: {script.checks}.")
            assert exited == 74, script.failures
        [before_capture] = captures.glob("*.jsonl")
        [item] = [row for row in journal.streams(scope, "coding") if row["id"] != existing]
        archived.write_text("Changed after the interrupted retry.\n")
        (workspace / "companion.txt").write_text("Changed companion source.\n")
        updated_profile = profile.read_text().replace(
            f"interactive_threshold_bytes={watermark}", "interactive_threshold_bytes=128000",
        )
        if local_window:
            before = json.loads((workspace / "native-preflight.json").read_text())["messages"]
            script.before = len(json.dumps(before).encode())
            script.active = fixture.native_feedback(before, "current")
            updated_profile = updated_profile.replace("direct_input_window_preflight=true", "direct_input_window_preflight=false")
        profile.write_text(updated_profile.replace("max_context_retries=2", "max_context_retries=1"))
        resume_entry = [sys.executable, "-B", "-c", crash] if local_window else [str(entry)]
        resume = [*resume_entry, *command, "--resume-turn", item["id"]]
        if changed_resend:
            cut_command = [sys.executable, "-B", "-c", crash, *resume[1:]]
            cut_env = {**env, "WAIRU_TEST_RETRY_FRESHNESS_CUT": "1"}
            with Peer(cut_command, cut_env, workspace, 30, tmp_path / "retry-admission.log") as peer:
                while peer.process.poll() is None:
                    try:
                        peer.read("the retry to reach model admission")
                    except ValueError:
                        break
                assert peer.process.wait(timeout=5) == 74, script.failures
            turn = CodingReceipts(journal, scope, item["id"], parent="owner")
            turn.load()
            admitted = turn.provider_attempt
            read_seq = turn.result_sequences[turn.call_key(0, "archive")]
            assert admitted["live_handoff_source_retirement"]["read_results"] == [read_seq]
            authorize = [*flags[:2], "turn", "retry-provider", turn.id, "--at", str(turn.tail)]
            code, expired, stdout, stderr = fixture.invoke(entry, authorize, env, workspace, 20)
            assert (code, expired) == (0, False), (stdout, stderr)
            new_content = "The same path has a newer revision.\n"
            archived.write_text(new_content)
            with Peer(resume, env, workspace, 30, tmp_path / "retry-refusal.log") as peer:
                peer.terminal(b"provider_retry_changed")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=8) == 0
            turn.load()
            assert turn.provider_attempt["replay_pin"] == admitted["replay_pin"]
            assert script.checks == [0, 1, 2] and not script.failures
            assert not turn.closed and archived.read_text() == new_content
            return
        prior_captures = {before_capture}
        if successive:
            with Peer(resume, env, workspace, 55, tmp_path / "second-refusal.log") as peer:
                while peer.process.poll() is None:
                    try:
                        peer.read("the later local context retry")
                    except ValueError:
                        break
                assert peer.process.wait(timeout=5) == 74, script.failures
            prior_captures = set(captures.glob("*.jsonl"))
        with Peer(resume, env, workspace, 55,
                  tmp_path / "resumed.log") as peer:
            peer.terminal(final.encode())
            until(lambda: any(row["kind"] == "turn.closed"
                              for row in journal.replay(scope, "coding", item["id"])))
            peer.send(b"/context --recovery\r")
            if local_window:
                peer.terminal(b"Local mandatory input" if successive else b"Local input window")
            if successive:
                peer.terminal(b"2 of 2 used")
                peer.terminal(b"shortened tool feedback")
            else:
                peer.terminal(b"shorter active history")
            [resumed_capture] = set(captures.glob("*.jsonl")) - prior_captures
            peer.send(f'/trace ancestry "{resumed_capture.relative_to(workspace)}" 1\r'.encode())
            peer.terminal(b"Active-turn history")
            peer.terminal(b"matched at adapter input")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        code, expired, output, error = fixture.invoke(entry, [*flags[:2], "trace", "ancestry", str(resumed_capture), "1"],
                                                       env, workspace, 25)
        assert code == 0 and not expired, error.decode(errors="replace")
        ancestry = json.loads(output)
    assert script.checks == list(range(6 if successive or rolling else 4 if local_window else 5)) and not script.failures
    rows = list(journal.replay(scope, "coding", item["id"]))
    retry, *later = [row for row in rows if row["kind"] == "context.retry.prepared"]
    if successive:
        [second] = later
        assert second["body"]["step"] == 4 and set(second["body"]["feedback"]) == {"later"}
        assert "active_handoff" not in second["body"]
        [replacement] = [row for row in rows if row["kind"] == "attempt.started"
                         and row["body"]["step"] == 4 and row["body"].get("context_retry_sequence") == second["seq"]]
        assert replacement["body"]["rolling_cut_sequence"] == retry["seq"]
    else:
        assert not later
    if local_window:
        rejected, *rest = [row["body"] for row in rows if row["kind"] == "attempt.context_rejected"]
        assert len(rest) == int(successive)
        assert rejected["request_not_sent"] is True
        proof = rejected["rejection"]
        assert proof["input_limit"] == proof["context_window"] - proof["reserved_tokens"]
        assert proof["input_tokens"] == proof["input_limit"] + 1
        assert rows[-1]["kind"] == "turn.closed"
    decision = retry["body"]["active_handoff"]
    [entry] = decision["saved_text_reads"]
    earlier = [row for row in rows if row["kind"] == INTERACTIVE_COMPACTION_EVENT and row["seq"] < retry["seq"]]
    assert bool(earlier) == rolling
    active = ancestry["active_history"]
    recovered_cut, *prior_cuts = active["cuts"]
    assert active["state"] == "matched_at_adapter_input" and active["history_coverage"] == "complete"
    assert recovered_cut == {
        "scope": "active", "source_turn": item["id"], "sequence": retry["seq"],
        "source_sequence": retry["body"]["rejection_sequence"], "projection": "literal",
        "covered_messages": len(decision["source_ids"]), "cause": "rejection",
    }
    assert active["adapter_input"]["end"] - active["adapter_input"]["start"] == len(decision["source_ids"])
    if rolling:
        [cut] = earlier
        assert decision["source_ids"] == cut["body"]["source_ids"]
        assert ancestry["state"] == "matched_at_adapter_input"
        assert ancestry["cuts"][0]["source_turn"] == existing
        [rolling_cut] = prior_cuts
        assert rolling_cut["sequence"] == cut["seq"] and rolling_cut["cause"] == "watermark"
        prior_report = inspect_ancestry(inspect_trace(before_capture, include_context=True), "3")
        assert prior_report["active_history"]["state"] == "matched_at_adapter_input"
        assert prior_report["active_history"]["cuts"] == [rolling_cut]
    else:
        assert ancestry["state"] == "no_handoff_evidence" and prior_cuts == []
    portable = tmp_path / "portable.jsonl"
    export_shareable_trace(resumed_capture, portable)
    assert all(value not in portable.read_text() for value in (
        "active_history_ancestry", "active_history_handoff", item["id"], decision["source_digest"], marker,
    ))
    assert len([event for stream in journal.streams(scope, CATEGORY)
                for event in journal.replay(scope, CATEGORY, stream["id"])]) == int(rolling)
    timeline, _, _ = project_coding_timeline(rows)
    assert timeline[retry["seq"]]["context_retry"] == {
        "projection": "active_history", "source_messages": len(decision["source_ids"]), "saved_text_read_count": 1,
    }
    [resumed] = [row for row in rows if row["kind"] == "attempt.started" and row["seq"] > retry["seq"]
                 and row["body"]["step"] == decision["step"]]
    assert timeline[resumed["seq"]]["rolling_cut_sequence"] == retry["seq"]
    if successive:
        assert timeline[replacement["seq"]]["rolling_cut_sequence"] == retry["seq"]
        assert timeline[replacement["seq"]]["context_retry_sequence"] == second["seq"]
    turn = CodingReceipts(journal, scope, item["id"], parent=item["parent"])
    turn.load()
    pages = list(turn.saved_text_pages.values())
    assert len(pages) == (2 if successive else 1)
    assert all(page["context_retry_sequence"] == retry["seq"] and page["source_result_sequence"] == entry["receipt"]
               for page in pages)
    (tmp_path / "retry-measurements.json").write_text(json.dumps({
        "before_bytes": script.before, "after_bytes": script.after, "prior_rolling_cut": rolling,
        "model_steps": len(script.checks), "saved_read_bytes": sum(page["end"] - page["start"] for page in pages),
        "active_ancestry_cuts": len(active["cuts"]), "inherited_ancestry_cuts": len(ancestry["cuts"]),
    }))


def test_reopened_approval_preserves_compaction_and_requires_a_fresh_edit_after_drift(tmp_path, monkeypatch):
    """Exercise the long-session replacement gate at a visible approval boundary."""
    from benchmarks import replacement as fixture

    from wairu.sessions.coding_handoff import CATEGORY, KIND

    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    counter = tmp_path / "verification-runs"
    fixture.seed(workspace, verifier_counter=counter)
    package = workspace / "pkg"
    package.mkdir()
    target = package / "quote.py"
    (workspace / "quote.py").rename(target)
    verifier = workspace / "verify.py"
    verifier.write_text(verifier.read_text().replace("from quote import", "from pkg.quote import"))
    root_rule = workspace / "AGENTS.md"
    nested_rule = package / "WAIRU.md"
    old_root = "Original root billing instructions."
    old_nested = "Original package discount instructions."
    new_root = "New root guidance for future work."
    new_nested = "New package guidance for future work."
    root_rule.write_text(old_root + "\n")
    nested_rule.write_text(old_nested + "\n")
    fixture.git(workspace, "add", "quote.py", "pkg", "verify.py", "AGENTS.md")
    author = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false")
    fixture.git(workspace, *author, "commit", "-qm", "Admit the original workspace generation")
    original_head = fixture.git(workspace, "rev-parse", "HEAD").strip()
    external_line = "# Preserve the owner's second-generation note.\n"
    seen = []
    check_command = "python3 -B verify.py"
    prior_marker = "omitted historical payload marker"
    transcript = conversation_fixture.conversation()
    old_tool = next(message for message in transcript.messages if message.role == "tool")
    old_tool.content += "\n" + "Earlier output.\n" * 600 + prior_marker + "\n" + "Later output.\n" * 600

    class Script(fixture.CodingScript):
        handoff = None

        def answer(self, body):
            messages = body["messages"]
            if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                return super().answer(body)
            step = len(seen)
            prompt = "\n".join(str(row.get("content", "")) for row in messages if row["role"] in {"system", "user"})
            assert self.handoff in [row["content"] for row in messages]
            assert prior_marker not in json.dumps(messages)
            assert old_root in prompt and new_root not in prompt and new_nested not in prompt
            if step:
                assert old_nested in prompt
            if step in (0, 2):
                if step == 2:
                    feedback = fixture.native_feedback(messages, "old-edit")
                    assert "[stale_target]" in feedback[-1][1]
                    assert target.read_text() == external_line + fixture.ORIGINAL
                reply = ("read-original" if step == 0 else "read-current", "read_file_lines", {"path": "pkg/quote.py"})
            elif step in (1, 3):
                reads = fixture.native_feedback(messages, "read-original" if step == 1 else "read-current")
                assert fixture.OLD in reads[-1][1]
                if step == 3:
                    assert external_line.strip() in reads[-1][1]
                reply = ("old-edit" if step == 1 else "new-edit", "patch_file",
                         {"path": "pkg/quote.py", "old_string": fixture.OLD, "new_string": fixture.NEW})
            elif step == 4:
                assert target.read_text() == external_line + fixture.EXPECTED
                assert '"replaced":1' in fixture.native_feedback(messages, "new-edit")[-1][1].replace(" ", "")
                assert not counter.exists()
                reply = ("check-current", "run_command", {"command": check_command})
            else:
                assert step == 5 and not body.get("tools")
                assert fixture.VERIFIED in fixture.native_feedback(messages, "check-current")[-1][1]
                reply = fixture.FINAL
            seen.append(step)
            return reply

    script = Script("wairu", workspace)
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + "\n[wairu.project]\nscoped_instructions=true\n")
        traces = tmp_path / "trace"
        traces.mkdir()
        store = tmp_path / "sessions"
        store.mkdir()
        (store / "owner.json").write_text(transcript.model_dump_json())
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        scope = str(workspace)
        monkeypatch.setattr(conversation_fixture, "default_journal", lambda: journal)
        previous = conversation_fixture._closed_turn(workspace, transcript.messages, "owner", "deepseek", fixture.MODEL)
        preview_args = [*flags[:2], "turn", "handoff", previous.id, "--session", "owner", "--keep-recent", "3"]
        code, timed_out, output, error = fixture.invoke(entry, preview_args, env, workspace, 25)
        assert code == 0 and not timed_out, (output, error)
        draft = json.loads(output)
        code, timed_out, output, error = fixture.invoke(entry, [*preview_args, "--commit", draft["proposal"]],
                                                        env, workspace, 25)
        assert code == 0 and not timed_out, (output, error)
        [stream] = journal.streams(scope, CATEGORY)
        [cut] = list(journal.replay(scope, CATEGORY, stream["id"]))
        assert cut["kind"] == KIND and cut["body"]["source_turn"] == previous.id
        script.handoff = cut["body"]["text"]
        assert prior_marker not in script.handoff
        command = [str(entry), *flags[:2], "run", "--engine", "lite", "--tui-backend", "avui",
                   "--trace-dir", str(traces), "--trace-context"]
        launch = [*command, "--record-turns", "--session", "owner", "--max-tool-rounds", "5",
                  "--require-check", check_command, "--reserve-check-round"]
        with Peer(launch, env, workspace, 60, tmp_path / "approval-before-drift.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(fixture.PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            [opened] = [row for row in journal.streams(scope, "coding") if row["id"] != previous.id]
            turn = CodingReceipts(journal, scope, opened["id"], parent="owner")
            turn.load()
            [original] = turn.pending_approval_requests()
            assert original["call_id"] == "old-edit" and seen == [0, 1]
            assert target.read_text() == fixture.ORIGINAL and not counter.exists()
            peer.kill()

        target.write_text(external_line + fixture.ORIGINAL)
        root_rule.write_text(new_root + "\n")
        nested_rule.write_text(new_nested + "\n")
        fixture.git(workspace, "add", "pkg", "AGENTS.md")
        fixture.git(workspace, *author, "commit", "-qm", "Introduce an external edit and revised instructions")
        current_head = fixture.git(workspace, "rev-parse", "HEAD").strip()
        assert current_head != original_head
        before_resume = fixture.snapshot(workspace)

        with Peer([*command, "--resume-turn", turn.id], env, workspace, 70,
                  tmp_path / "approval-after-drift.log") as peer:
            peer.terminal(b"/allow 2")
            turn.load()
            [replacement] = turn.pending_approval_requests()
            assert replacement["call_id"] == "new-edit" and replacement["request_id"] != original["request_id"]
            assert turn.requests[turn.call_key(1, "old-edit")] == original
            assert replacement["arguments_sha256"] == original["arguments_sha256"]
            assert replacement["file"]["before"] != original["file"]["before"]
            assert target.read_text() == external_line + fixture.ORIGINAL and seen == [0, 1, 2, 3]
            peer.send(b"/allow 1\r")
            peer.terminal(b"No matching pending decision")
            turn.load()
            assert list(turn.pending_approval_requests()) == [replacement]
            assert target.read_text() == external_line + fixture.ORIGINAL and seen == [0, 1, 2, 3]
            peer.send(b"\x7f2\r")
            peer.terminal(b"/allow 3")
            peer.send(b"/allow 3\r")
            peer.terminal(fixture.FINAL.encode())
            peer.terminal(b"Required shell check passed")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    events = list(journal.replay(scope, "coding", turn.id))
    effects = [row["body"]["call_id"] for row in events if row["kind"] == "effect.started"]
    assert effects == ["read-original", "read-current", "new-edit", "check-current"]
    assert [row["body"]["step"] for row in events if row["kind"] == "attempt.started"] == list(range(6))
    assert seen == list(range(6)) and not script.failures
    assert counter.read_text() == "verified\n" and target.read_text() == external_line + fixture.EXPECTED
    assert fixture.git(workspace, "rev-parse", "HEAD").strip() == current_head
    after_resume = fixture.snapshot(workspace)
    assert {path for path in before_resume.keys() | after_resume.keys()
            if before_resume.get(path) != after_resume.get(path)} == {"pkg/quote.py"}
    held_out = "from pkg.quote import quote; assert quote(7, 4, 11) == 0; assert quote(8, 3, 1) == 21"
    subprocess.run([sys.executable, "-B", "-c", held_out], cwd=workspace, env=env, check=True, capture_output=True)


@pytest.mark.parametrize("byte_trigger", [False, True], ids=["token-trigger", "byte-trigger"])
def test_installed_avui_reopens_an_oversized_conversation_handoff(tmp_path, monkeypatch, byte_trigger):
    from llmcore.context.history_handoff import MAX_HANDOFF_BYTES
    from llmcore.models import Message

    from wairu.sessions.coding_handoff import CATEGORY, HandoffSizeExceeded, _literal_extract
    from wairu.sessions.handoff_recovery import render_footer

    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    counter = tmp_path / "verification-runs"
    fixture.seed(workspace, verifier_counter=counter)
    (workspace / "quote.py").write_text(fixture.EXPECTED)
    prompt = "Recheck the verified checkout with python3 -B verify.py."
    verifier = "python3 -B verify.py"
    transcript = conversation_fixture.conversation()
    marker = "Old exact body marker."
    timestamp = transcript.messages[-2].timestamp
    for index in range(164):
        call_id = f"earlier-{index}"
        large_output = ("." * 520 + marker + "." * 550 if byte_trigger
                        else "é\t\\" * 450 + marker + " Archived data." * 55)
        transcript.messages[-2:-2] = [
            Message(id=f"call-{index}", role="assistant", content="", timestamp=timestamp, tool_calls=[{
                "id": call_id, "type": "function", "function": {"name": "read_file", "arguments": "{}"},
            }]),
            Message(id=f"result-{index}", role="tool", tool_call_id=call_id, timestamp=timestamp,
                    content=f"Archive {index}. {large_output}"),
        ]

    class Script(fixture.CodingScript):
        handoff = None

        def answer(self, body):
            messages = body["messages"]
            if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                return super().answer(body)
            try:
                assert self.handoff["text"] in [row["content"] for row in messages]
                assert marker not in json.dumps(messages)
                assert not fixture.native_feedback(messages, "earlier-0")
                step = len(self.checks)
                self.checks.append(step)
                if step == 0:
                    assert messages[-1]["role"] == "user" and messages[-1]["content"].endswith(prompt)
                    if byte_trigger:
                        assert len(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()) < 128000
                    return "exact-check", "run_command", {"command": verifier}
                assert step == 1 and fixture.VERIFIED in fixture.native_feedback(messages, "exact-check")[-1][1]
                return fixture.FINAL
            except AssertionError as error:
                raise ValueError(str(error)) from error

    crash = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_handoff import KIND
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def stop_after_publishing(self, command, kind, body, **kwargs):
    sequence = await record(self, command, kind, body, **kwargs)
    if kind == KIND:
        os._exit(75)
    return sequence

JournalWriter.record = stop_after_publishing
next_main()
"""
    script = Script("wairu", workspace)
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = Path(flags[1])
        pressure_limit = 'threshold=0.95\ninteractive_threshold_bytes=128000\n' if byte_trigger else 'threshold=0.01\n'
        profile.write_text(profile.read_text() + '\n[wairu.compaction]\nauto="literal"\nkeep_recent=2\n' + pressure_limit)
        store = tmp_path / "sessions"
        store.mkdir()
        (store / "owner.json").write_text(transcript.model_dump_json())
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        monkeypatch.setattr(conversation_fixture, "default_journal", lambda: journal)
        previous = conversation_fixture._closed_turn(workspace, transcript.messages, "owner", "deepseek",
                                                    fixture.MODEL, recovery=True)
        command = [*flags[:2], "run", "--engine", "lite", "--tui-backend", "avui"]
        launch = [*command, "--session", "owner", "--model", f"deepseek:{fixture.MODEL}", "--require-check", verifier]
        with Peer([sys.executable, "-B", "-c", crash, *launch], env, workspace, 50, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(prompt.encode() + b"\r")
            assert peer.process.wait(timeout=30) == 75, script.failures
        assert not script.requests and not counter.exists()
        [stream] = journal.streams(str(workspace), CATEGORY)
        [sealed] = list(journal.replay(str(workspace), CATEGORY, stream["id"]))
        handoff = script.handoff = sealed["body"]
        covered = transcript.messages[1:-2]
        footer = render_footer(handoff["recovery_footer"])
        with pytest.raises(HandoffSizeExceeded):
            _literal_extract(covered, MAX_HANDOFF_BYTES - len(footer.encode()), head_chars=160, tail_chars=256)
        assert handoff["source_ids"] == [message.id for message in covered]
        assert len(handoff["text"].encode()) <= MAX_HANDOFF_BYTES
        assert json.loads(handoff["text"].splitlines()[-1]) == handoff["recovery_footer"]
        constraint = json.loads(handoff["text"].splitlines()[2])
        assert constraint["text"] == covered[0].content
        assert handoff["source_turn"] == previous.id and handoff["recovery_footer"]["output"]

        turn_id = handoff["automatic"]["turn"]
        if byte_trigger:
            profile.write_text(profile.read_text().replace("interactive_threshold_bytes=128000\n", ""))
        with Peer([str(entry), *command, "--resume-turn", turn_id], env, workspace, 50, tmp_path / "resumed.log") as peer:
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            peer.terminal(fixture.FINAL.encode())
            peer.terminal(b"Required shell check passed")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        turn = CodingReceipts(journal, str(workspace), turn_id, parent="owner")
        turn.load()
        pressure = turn.context_pressure
        assert pressure["outcome"] == "compacted"
        assert pressure["handoff"]["sequence"] == sealed["seq"]
        if byte_trigger:
            assert pressure["before_tokens"] < pressure["watermark_tokens"]
            assert pressure["before_bytes"] > pressure["watermark_bytes"] == 128000 > pressure["after_bytes"]
            assert turn.opened["compaction"]["opening_threshold_bytes"] == 128000
            assert handoff["automatic"]["pressure"]["after_bytes"] == pressure["after_bytes"]
        else:
            assert pressure["before_tokens"] > pressure["after_tokens"]
            assert turn.opened["compaction"]["threshold"] == 0.01
        assert script.checks == [0, 1] and not script.failures
        assert counter.read_text() == "verified\n" and turn.closed["required_check"]["status"] == "passed"


@pytest.mark.parametrize(("reader", "mixed"), [
    ("read_file", False), ("read_file_lines", False), ("read_file_ranges", False), ("read_file_ranges", True),
    ("grep", False), ("read_file_lines", "absolute-line"),
], ids=["whole-file", "numbered-page", "batch-pages", "mixed-batch", "grep", "absolute-line"])
def test_installed_avui_reuses_a_cut_before_reserved_verification(tmp_path, monkeypatch, reader, mixed):
    from benchmarks.chess_observations import report_trial

    from llmcore.api import LLMCore

    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file() or "active_history_handoff" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("Requires the installed Wairu and llmcore active handoffs")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer, wairu_status

    workspace = tmp_path / "checkout"
    counter = tmp_path / "verification-runs"
    fixture.seed(workspace, verifier_counter=counter)
    guidance = "Scoped workspace instructions for this test."
    (workspace / "AGENTS.md").write_text(guidance + "\n")
    secret_middle = "Historical middle marker."
    historical = "Old evidence row. " * 210 + secret_middle + " Retired row." * 210
    batched = reader == "read_file_ranges"
    grep = reader == "grep"
    numbered = mixed == "absolute-line"
    mixed = mixed is True
    original_line = 52
    if numbered:
        rows = [f"History {index} " + "old context " * 7 for index in range(1, 95)]
        rows[original_line - 1] = secret_middle
        rows[original_line] += "longer context " * 12
        historical = "\n".join(rows) + "\n"
    if batched:
        historical = "Old evidence row. " * 102 + secret_middle + " Retired row." * 102
        (workspace / "other.txt").write_text("The other saved source page. " * 115)
    if grep:
        rows = [f"ARCHIVE-MATCH {number} " + "prior context " * 22 for number in range(26)]
        rows[13] += " " + secret_middle
        historical = "\n".join(rows) + "\n"
    (workspace / "history.txt").write_text(historical)
    correction = "Keep the existing per-item arithmetic rule."
    verifier = "python3 -B verify.py"
    watermark = 6 * 1024
    crash = """
import os
from wairu.cli.main import next_main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.headless_compaction import INTERACTIVE_COMPACTION_EVENT

original = CodingReceipts.add
async def stop_after_commit(self, kind, *args, **kwargs):
    await original(self, kind, *args, **kwargs)
    if kind == INTERACTIVE_COMPACTION_EVENT:
        os._exit(74)

CodingReceipts.add = stop_after_commit
next_main()
"""

    class Script(fixture.CodingScript):
        def __init__(self):
            super().__init__("wairu", workspace)
            self.admitted = Event()
            self.release = Event()
            self.prior = None
            self.cut = None
            self.archived = None

        def answer(self, body):
            try:
                return self._answer(body)
            except AssertionError as exc:
                raise ValueError(str(exc)) from exc

        def _answer(self, body):
            messages = body["messages"]
            if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                return super().answer(body)
            step = len(self.checks)
            if step == 0:
                assert messages[-1]["content"].endswith(f"\n\n{fixture.PROMPT}")
            else:
                assert sum(m["role"] == "user" and m["content"] == fixture.PROMPT for m in messages) == 1
            assert self.prior in [m["content"] for m in messages]
            assert guidance in messages[-1]["content"]
            self.checks.append(step)
            if step == 0:
                assert "read_saved_text" not in {tool["function"]["name"] for tool in body["tools"]}
                self.admitted.set()
                assert self.release.wait(15)
                if batched:
                    ranges = [{"path": "history.txt"}, {"path": "other.txt"}]
                    if mixed:
                        ranges.insert(0, {"path": "missing.txt"})
                    return "old-read", reader, {"ranges": ranges}
                if grep:
                    return "old-read", reader, {"path": "history.txt", "pattern": "ARCHIVE-MATCH", "view": "grouped"}
                return "old-read", reader, {"path": "history.txt"}
            assert correction in messages[-1]["content"]
            if step == 1:
                self.archived = fixture.native_feedback(messages, "old-read")[-1][1]
                assert secret_middle in self.archived
                return "current-edit", *self.steps[1]
            if step == 2:
                assert "read_saved_text" in {tool["function"]["name"] for tool in body["tools"]}
                assert not fixture.native_feedback(messages, "old-read")
                assert self.cut["text"] in [m["content"] for m in messages]
                assert secret_middle not in self.cut["text"]
                [reference] = self.cut["saved_text_reads"]
                assert "Use complete archived pages already returned" in messages[-1]["content"]
                [cue] = [json.loads(line) for line in messages[-1]["content"].splitlines() if line.startswith('{"ref":')]
                assert cue["ref"] == reference["ref"] and cue["from"] == reader
                assert secret_middle not in messages[-1]["content"]
                assert fixture.native_feedback(messages, "current-edit")[0] == ("call", self.steps[1][0])
                assert fixture.NEW in workspace.joinpath("quote.py").read_text()
                if mixed:
                    failed, saved, companion = json.loads(self.archived)["results"]
                    assert "error" in failed and secret_middle in saved["lines"][0] and companion["lines"]
                    return "saved-history", "read_saved_text", {
                        "ref": reference["ref"], "batch_index": 2, "batch_byte_offset": 0, "limit": 4096,
                    }
                if grep:
                    return "saved-history", "read_saved_text", {"ref": reference["ref"], "match": secret_middle, "limit": 1024}
                if numbered:
                    assert cue["lines"][0] <= original_line <= cue["lines"][1]
                    return "saved-history", "read_saved_text", {"ref": reference["ref"], "line": original_line, "limit": 120}
                offset = self.archived.encode().index(secret_middle.encode())
                return "saved-history", "read_saved_text", {"ref": reference["ref"], "offset": offset, "limit": 120}
            if step == 3:
                assert "Archived file results remain available" not in messages[-1]["content"]
                result = json.loads(fixture.native_feedback(messages, "saved-history")[-1][1])
                if mixed:
                    assert result["scope"] == "historical numbered range bytes" and result["batch_index"] == 2
                    assert result["data"] == f"1|{historical}\n" and result["next_offset"] is None
                elif grep:
                    hit = json.loads(result["data"])
                    assert hit["path"] == str(workspace / "history.txt") and hit["line"] == 14
                    assert secret_middle in hit["content"] and result["scope"] == "historical grep matches"
                elif numbered:
                    assert result["lines"] == [f"{original_line}|{secret_middle}"]
                    assert result["next_line"] == original_line + 1
                    assert result["scope"] == "historical numbered lines"
                else:
                    assert result["data"].startswith(secret_middle)
                    assert result["scope"] == f"historical {reader} feedback"
                assert (workspace / "history.txt").read_text() == "Current working copy.\n"
                [tool] = body["tools"]
                assert tool["function"]["name"] == "run_command"
                assert tool["function"]["parameters"]["properties"]["command"] == {"type": "string", "enum": [verifier]}
                return "exact-check", "run_command", {"command": verifier}
            assert step == 4 and not body.get("tools")
            assert fixture.VERIFIED in fixture.native_feedback(messages, "exact-check")[-1][1]
            return fixture.FINAL

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = Path(flags[1])
        batch_setting = "batch_reads=true\n" if batched else ""
        source_settings = "interactive_reopen_grep=true\n" if grep else ""
        # Keep this fixture's original handoff available after the working copy changes.
        settings = ('\n[wairu.project]\nscoped_instructions=true\n'
                    '\n[wairu.plugins.files]\nallowed_dirs=["."]\n'
                    f'{batch_setting}'
                    f'\n[wairu.compaction]\ninteractive_threshold_bytes={watermark}\nkeep_recent=1\n'
                    'interactive_reopen_text_reads=true\n'
                    f'{source_settings}retire_recent_sources=false\ninteractive_retire_stale_sources=false\n')
        profile.write_text(profile.read_text() + settings)
        traces = tmp_path / "trace"
        traces.mkdir()
        store = tmp_path / "sessions"
        store.mkdir()
        transcript = conversation_fixture.conversation()
        transcript.messages[1].content = fixture.PROMPT
        (store / "owner.json").write_text(transcript.model_dump_json())
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        monkeypatch.setattr(conversation_fixture, "default_journal", lambda: journal)
        earlier = conversation_fixture._closed_turn(workspace, transcript.messages, "owner", "deepseek", fixture.MODEL)
        handoff = [*flags[:2], "turn", "handoff", earlier.id, "--session", "owner", "--keep-recent", "2"]

        def cli(arguments):
            status, timeout, stdout, stderr = fixture.invoke(entry, arguments, env, workspace, 25)
            assert status == 0 and not timeout, (stderr, stdout)
            return json.loads(stdout)

        prior = cli(handoff)
        cli([*handoff, "--commit", prior["proposal"]])
        script.prior = prior["text"]
        command = [*flags[:2], "run", "--trace-dir", str(traces), "--trace-context", "--trace-http-bodies", "1440"]
        launch = [*command, "--session", "owner", "--provider", "deepseek", "--model", fixture.MODEL,
                  "--max-tool-rounds", "4", "--require-check", verifier, "--reserve-check-round"]
        with Peer([sys.executable, "-B", "-c", crash, *launch], env, workspace, 65, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(fixture.PROMPT.encode() + b"\r")
            assert script.admitted.wait(15), script.failures
            stream, = [item for item in journal.streams(str(workspace), "coding") if item["id"] != earlier.id]
            turn_id = stream["id"]
            queue_steering(journal, str(workspace), turn_id, uuid4().hex, None, correction)
            script.release.set()
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            assert peer.process.wait(timeout=20) == 74, script.failures
        receipts = CodingReceipts(journal, str(workspace), turn_id, parent="owner")
        receipts.load()
        script.cut = receipts.rolling_cut
        assert script.cut["step"] == 2
        assert script.cut["after_bytes"] < script.cut["watermark_bytes"] == watermark < script.cut["before_bytes"]
        assert receipts.rolling_skip["outcome"] == "no_eligible_cut" and receipts.rolling_skip["step"] == 1
        assert len(script.requests) == 2 and not counter.exists()
        assert receipts.provider_attempt["pressure_sequence"] == receipts.rolling_skip["sequence"]
        assert workspace.joinpath("quote.py").read_text() == fixture.EXPECTED

        # The restarted executable must use the admitted policy and exact command.
        profile.write_text(profile.read_text().replace(
            "[wairu.protocol]\n", "[wairu.protocol]\nsaved_text_requires_selector=false\n",
        ).replace(
            f"interactive_threshold_bytes={watermark}",
            "interactive_threshold_bytes=90000\ninteractive_coalesce_saved_text_pages=false",
        ).replace("keep_recent=1", "keep_recent=12").replace("interactive_reopen_grep=true", "interactive_reopen_grep=false"))
        if numbered:
            with profile.open("a") as config:
                config.write("interactive_reopen_numbered_lines=false\n")
        (workspace / "history.txt").write_text("Current working copy.\n")
        with Peer([str(entry), *command, "--resume-turn", turn_id], env, workspace, 55, tmp_path / "resumed.log") as peer:
            peer.terminal(b"/allow 2")
            assert not counter.exists()
            peer.send(b"/allow 2\r")
            peer.terminal(fixture.FINAL.encode())
            peer.send(b"/context --recovery\r")
            peer.terminal(b"estimated bytes")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        events = list(journal.replay(str(workspace), "coding", turn_id))
        cut, = [row for row in events if row["kind"] == INTERACTIVE_COMPACTION_EVENT and row["body"]["step"] == 2]
        assert cut["seq"] == script.cut["sequence"]
        start, = [row for row in events if row["kind"] == "attempt.started" and row["body"]["step"] == 2]
        assert start["body"]["pressure_sequence"] == cut["seq"] < start["seq"]
        assert start["body"]["rolling_cut_sequence"] == cut["seq"]
        if numbered:
            receipts.load()
            assert receipts.coding_rolling_policy["reopen_numbered_lines"] is True
            timeline = cli(["trace", "timeline", "--turn", turn_id])
            [model] = [item for item in timeline["events"] if item["kind"] == "attempt.started" and item["step"] == 3]
            [feedback] = [item for obs in model["observed_in"] for route in obs["routes"]
                          for item in route["prepared_feedback"]["selection"]]
            assert feedback["status"] == "matched"
            [span] = feedback["source_ranges"]
            assert span["path"] == "history.txt" and span["lines"] == [original_line, original_line]
            assert span["saved_text"]["locator"] == "line"
            assert secret_middle not in json.dumps(timeline)
        assert any(row["kind"] == INTERACTIVE_COMPACTION_SKIPPED for row in events)
        usage = wairu_status(entry, env, tmp_path, workspace, 20, "usage", turn_id, "--json")
        assert usage["required_check"]["status"] == "passed" and usage["interactive_compaction"]
        reports = [cli(["trace", "show", str(path)]) for path in traces.glob(f"{turn_id}-*.jsonl")]
        manifests = [attempt["context"] for report in reports for attempt in report["provider_attempts"]
                     if "active_history_handoff" in attempt.get("context", {})]
        assert manifests and all("history_handoff" in manifest for manifest in manifests)
        joined = report_trial(tmp_path, workspace, interactive=True, turn_id=turn_id)
        assert [capture["linked_attempts"] for capture in joined["captures"]] == [2, 3]
        assert all(capture["binding"] == "registered" for capture in joined["captures"])
        assert [request["start"]["step"] for request in joined["model_requests"]] == list(range(5))
        assert all(
            request["provider_attempts"][0]["request_text_candidates"][0]["wire_summary"]["message_count"] > 0
            for request in joined["model_requests"]
        )
        assert fixture.PROMPT not in json.dumps(joined)
        summary = report_trial(tmp_path, workspace, summary=True, interactive=True, turn_id=turn_id)
        assert summary["interactive_compaction"][0]["at"] == cut["seq"]
        assert summary["required_check"]["status"] == "passed"
        assert summary["verification_steps"][0]["calls"][0]["exit_code"] == 0
        removed = traces / f"{joined['captures'][0]['capture']}.jsonl"
        removed.rename(traces / "expired.jsonl")
        gap = report_trial(tmp_path, workspace, summary=True, interactive=True, turn_id=turn_id)
        assert gap["captures"][0]["state"] == "missing"
        assert gap["model_requests"] == summary["model_requests"]
        assert counter.read_text() == "verified\n"
        assert script.checks == [0, 1, 2, 3, 4] and not script.failures
