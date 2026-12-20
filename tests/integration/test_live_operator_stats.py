"""Inspect a live budgeted turn through its installed AVUI terminal."""

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from threading import Event, Lock

import pytest

from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger, format_usd


def _visible_transcript_report(peer, marker):
    while "Esc hides" in peer.screen.plain_text():
        peer.read("the report to move to the transcript")
    peer.visible(marker)


def test_buffered_terminal_usage_is_journaled_and_available_after_reopen(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.turn_usage import read_turn_usage

    class Model:
        def __init__(self):
            self.requests, self.failures = [], []
            self.lock = Lock()

        def answer(self, body):
            assert not body.get("stream") and not body.get("tools")
            return "Buffered reply saved."

    model = Model()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        base = [str(entry), *flags[:2], "run", "--no-tui", "--max-tool-rounds", "0"]
        with Peer([*base, "--session", "owner"], env, workspace, 40, tmp_path / "before.log") as peer:
            peer.terminal(b"wairu [owner]")
            peer.send(b"Reply briefly.\r")
            peer.terminal(b"Buffered reply saved.")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/usage recorded\r")
            peer.terminal(b"20 / 5 tokens")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [stream] = journal.streams(str(workspace), "coding")
        report = read_turn_usage(journal, str(workspace), stream["id"])
        [step] = report["steps"]
        assert step["source"] == "provider-reported"
        assert step["fields"]["prompt_tokens"] == 20 and step["fields"]["completion_tokens"] == 5
        assert step["fields"]["model"] == fixture.MODEL

        with Peer([*base, "--resume", "owner"], env, workspace, 40, tmp_path / "reopened.log") as peer:
            peer.terminal(b"Buffered reply saved.")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/usage recorded\r")
            peer.terminal(b"20 / 5 tokens")
            peer.terminal(b"wairu [owner]")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    assert len(model.requests) == 1 and not model.failures


def test_workspace_status_follows_a_headless_turn_through_process_loss_and_recovery(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    entered, release = Event(), Event()
    prompt = "Private task for the headless status fixture"

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            if len(self.requests) == 1:
                def pending():
                    entered.set()
                    if not release.wait(40):
                        raise ValueError("The headless test request was not released")
                    return "Response from the interrupted host."

                return pending
            assert len(self.requests) == 2 and prompt in json.dumps(body["messages"])
            return "Recovered the original task."

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        launch = ["--config", str(tmp_path / "wairu.toml")]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

        def status():
            code, expired, output, error = fixture.invoke(entry, ["status", "--workspace", "--json"], env, workspace, 20)
            assert code == 0 and not expired, error.decode(errors="replace")
            assert prompt.encode() not in output
            return json.loads(output)["headless"]

        headless = [*launch, "--engine", "lite", "--output-format", "jsonl"]
        owner_command = [str(entry), *headless, "--model", f"deepseek:{fixture.MODEL}", "--record-turn", "-p", prompt]
        with subprocess.Popen(owner_command, cwd=workspace, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as owner:
            try:
                assert entered.wait(20) and owner.poll() is None
                active = status()
                [running] = active["pending"]
                ident = running["turn_id"]
                assert (active["turns"], active["pending_turns"]) == (1, 1)
                assert running["phase"] == "provider" and running["coordinator_active"] is True
                assert running["command"] == f"wairu turn watch {ident}"
            finally:
                if owner.poll() is None:
                    owner.kill()
                owner.wait(timeout=10)
                release.set()

        receipts = list(journal.replay(str(workspace), "coding", ident))
        [interrupted] = status()["pending"]
        assert interrupted["status"] == "Provider reply unconfirmed" and interrupted["coordinator_active"] is False
        assert interrupted["command"] == f"wairu turn recovery {ident}"
        command = [str(entry), *launch, "run", "--engine", "lite", "--tui-backend", "avui"]
        with Peer(command, env, workspace, 45, tmp_path / "headless-status.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/status workspace\r")
            peer.terminal(b"Pending headless turns")
            peer.terminal(b"Provider reply unconfirmed")
            peer.terminal(b"wairu turn recovery")
            peer.send(f"/usage turn {ident[:12]}".encode())
            peer.terminal(f"{ident} · Recorded headless turn".encode())
            peer.send(b"\t\r")
            peer.terminal(b"Model requests")
            peer.terminal(b"1 unconfirmed")
            peer.send(f"/status attempts --turn {ident} --limit 1\r".encode())
            peer.terminal(b"Provider request history")
            peer.terminal(b"step 1")
            peer.terminal(b"unconfirmed")
            peer.send(b"\x1b")
            peer.terminal(b"Enter sends")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        assert len(model.requests) == 1 and list(journal.replay(str(workspace), "coding", ident)) == receipts

        code, expired, output, error = fixture.invoke(
            entry, [*headless, "--resume-turn", ident, "--retry-provider-at", str(interrupted["through_seq"])],
            env, workspace, 25,
        )
        assert code == 0 and not expired, (output, error, model.failures)
        latest = status()
        assert latest["pending_turns"] == 0 and latest["pending"] == []
        assert latest["latest"]["turn_id"] == ident and latest["latest"]["phase"] == "closed"
    assert len(model.requests) == 2 and not model.failures


def test_avui_status_and_usage_are_read_only_through_dispatch_approval_and_restart(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.turn_usage import read_turn_usage

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "quote.py"
    source.write_text(fixture.ORIGINAL)
    entered, release = Event(), Event()
    tool_id = "usage-fixture-edit"

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                def first_reply():
                    entered.set()
                    if not release.wait(30):
                        raise ValueError("The first reply was not released")
                    return (tool_id, *fixture.tool_steps("wairu")[1])

                return first_reply
            feedback = fixture.native_feedback(body["messages"], tool_id)
            if (len(self.requests) != 2 or len(feedback) != 2 or feedback[0] != ("call", "edit_file")
                    or feedback[1][0] != "reply" or feedback[1][2] or source.read_text() != fixture.EXPECTED):
                raise ValueError("The approved edit was not settled through native tool feedback")
            return "FIXTURE-TURN-DONE"

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as settings:
            settings.write(f'\n[routing.pools.diagnostics]\ntargets=["deepseek:{fixture.MODEL}"]\n')
        launch = ["--config", str(profile)]
        code, expired, output, error = fixture.invoke(
            entry, [*launch, "budget", "create", "--usd", "1", "--max-output-tokens", "768"], env, workspace, 20,
        )
        assert code == 0 and not expired, error.decode(errors="replace")
        budget = json.loads(output)["budget_id"]
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal"), str(workspace))

        def verify_budget_line(peer, *, waiting):
            balance = ledger.status(budget)
            assert (balance["held"] > 0) is waiting
            assert (balance["settled"] == 0) is waiting
            values = " · ".join(f"{format_usd(balance[key])} {key}" for key in ("available", "held", "settled"))
            if waiting:
                peer.visible("Usage", f"Workspace spending · USD · {values}",
                             "Workspace · Dispatched, awaiting receipt")
            else:
                peer.terminal(f"Workspace spending · USD · {values}".encode())

        command = [
            str(entry), *launch, "run", "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL,
            "--session", "owner", "--budget", budget, "--record-turns", "--tui-backend", "avui",
        ]
        with Peer(command, env, workspace, 65, tmp_path / "stats.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Please make the test change to quote.py.\r")
            try:
                assert entered.wait(20)
                peer.terminal(b"for model")
                peer.send(b"/status routes pool:diagnostics\r")
                peer.terminal(b"Route Health")
                peer.terminal(f"pool:diagnostics · deepseek:{fixture.MODEL}".encode())
                peer.send(b"/status attempts deepseek\r")
                peer.terminal(b"Current provider attempt")
                peer.terminal(f"deepseek:{fixture.MODEL}".encode())
                peer.terminal(b"No observed outcomes for deepseek", b"outcome unconfirmed")
                peer.send(b"/usage last\r")
                peer.visible(
                    "Usage", "Current recorded turn", "Model requests · 1 recorded · 1 in progress",
                    "No settled model usage observed yet", "Turn · Dispatched, awaiting receipt",
                )
                peer.send(b"/usage run\r")
                verify_budget_line(peer, waiting=True)
                assert len(model.requests) == 1 and source.read_text() == fixture.ORIGINAL
            finally:
                release.set()
            peer.terminal(b"edit_file")
            peer.terminal(b"/allow 1")
            peer.send(b"/s\r")
            peer.terminal("Activity · Waiting for approval · /allow 1 or /deny 1".encode())
            peer.send(b"/usage last\r")
            peer.visible("Usage", "Recorded input / output · 20 / 5 tokens · 25 total")
            peer.send(b"/usage run\r")
            verify_budget_line(peer, waiting=False)
            assert len(model.requests) == 1 and source.read_text() == fixture.ORIGINAL
            peer.kill()

        [turn] = ledger.journal.streams(str(workspace), "coding")
        balance = ledger.status(budget, attempts=True)
        draft = b"Check the result after the edit finishes."
        with Peer(command, env, workspace, 65, tmp_path / "resumed-stats.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(draft + b"\r")
            peer.terminal(b"Resume saved turn")
            peer.terminal(f"Turn {turn['id']} · review through #".encode())
            peer.terminal(b"Awaiting tool approval")
            peer.send(b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/usage last\r")
            peer.visible(
                "Usage", "Saved model steps · 1 record · 1 provider-reported",
                "Recorded input / output · 20 / 5 tokens · 25 total",
                f"Turn spending · USD · {format_usd(balance['settled'])} settled",
            )
            peer.send(b"/usage last --attempts\r")
            peer.visible(
                "Step 1",
                "Model usage · 20 in / 5 out · provider-reported",
                f"Budget settlement · {format_usd(balance['settled'])} USD",
            )
            assert ledger.status(budget, attempts=True) == balance
            assert len(model.requests) == 1 and source.read_text() == fixture.ORIGINAL
            peer.send(b"/allow 1\r")
            peer.terminal(b"FIXTURE-TURN-DONE")
            peer.terminal(draft)
            assert len(model.requests) == 2
            peer.send(b"\x01/usage last\r")
            peer.visible("Last recorded turn", "Saved model steps · 2 records · 2 provider-reported",
                         "40 / 10 tokens · 50 total")
            saved = read_turn_usage(ledger.journal, str(workspace), turn["id"])
            assert saved["closed"] is True
            wall = saved["wall_timing"]
            assert wall["covered_us"] > 0
            assert wall["covered_us"] + wall["outside_measured_windows_us"] == saved["journal_span_us"]
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert source.read_text() == fixture.EXPECTED and not model.failures and len(model.requests) == 2


def test_next_reports_failed_verification_through_the_repair_and_reports_the_passing_retry(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.sessions.coding_receipts import CodingReceipts

    workspace = tmp_path / "checkout"
    counter = tmp_path / "verifier-successes"
    fixture.seed(workspace, verifier_counter=counter)
    message = "fixture discount still incorrect"
    verifier = workspace / "verify.py"
    before = verifier.read_text().replace("assert quote(12, 3, 2) == 30", f"assert quote(12, 3, 2) == 30, {message!r}")
    verifier.write_text(before)
    finish, release = Event(), Event()
    read, edit, verify = fixture.tool_steps("wairu")
    calls = [("check-before", *verify), ("read-source", *read), ("repair", *edit), ("check-after", *verify)]

    class Model(fixture.CodingScript):
        def answer(self, body):
            index = len(self.requests) - 1
            if index > len(calls):
                raise ValueError("Unexpected request after the successful verifier")
            if index:
                previous, tool, _ = calls[index - 1]
                feedback = fixture.native_feedback(body["messages"], previous)
                if len(feedback) != 2 or feedback[0] != ("call", tool) or feedback[1][0] != "reply":
                    raise ValueError("Missing native feedback for the preceding tool")
                evidence = json.dumps(feedback[1][1])
                if index == 1 and message not in evidence:
                    raise ValueError("The repair did not receive the actual failed verifier output")
                if index == 2 and fixture.OLD not in evidence:
                    raise ValueError("The repair did not receive the original source")
                if index == 3 and (workspace / "quote.py").read_text() != fixture.EXPECTED:
                    raise ValueError("The retry started before the repair was applied")
                if index == 4 and fixture.VERIFIED not in evidence:
                    raise ValueError("The final answer did not receive the passing verifier output")
            if index < len(calls):
                return calls[index]

            def answer_after_status():
                finish.set()
                if not release.wait(20):
                    raise ValueError("The operator did not inspect the passing retry")
                return fixture.FINAL

            return answer_after_status

    model = Model("wairu", workspace)
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        command = [str(entry), *flags[:2], "run", "--session", "owner", "--require-check", verify[1]["command"]]
        with Peer(command, env, workspace, 60, tmp_path / "repair.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(fixture.PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            [stream] = journal.streams(str(workspace), "coding")
            turn = CodingReceipts(journal, str(workspace), stream["id"], parent="owner")
            turn.load()
            assert turn.status()["required_check"]["status"] == "pending"
            peer.send(b"/allow 1\r")
            peer.terminal(b"/allow 2")
            peer.send(b"/status\r")
            peer.visible("Session Status", "Required shell check · failed (exit 1)")
            peer.send(b"/allow 2\r")
            peer.terminal(b"/allow 3")
            peer.send(b"/usage last\r")
            peer.visible("Usage", "Required shell check · failed (exit 1)", "4 recorded · 1 awaiting approval · 1 failed")
            peer.send(b"/allow 3\r")
            try:
                peer.terminal(b"exit 0")
                assert finish.wait(10), (len(model.requests), model.failures)
                peer.send(b"/usage last\r")
                peer.visible("Usage", "Required shell check · passed (exit 0)")
                turn.load()
                live = turn.status()["required_check"]
                assert turn.closed is None and live["step"] == 3 and live["exit_code"] == 0
            finally:
                release.set()
            peer.terminal(fixture.FINAL.encode())
            _visible_transcript_report(peer, "Required shell check · passed (exit 0)")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        turn.load()
        assert turn.closed["required_check"] == live

    assert len(model.requests) == 5 and not model.failures
    assert verifier.read_text() == before and counter.read_text() == "verified\n"


@pytest.mark.parametrize("offload", [False, True], ids=["inline-feedback", "artifact-feedback"])
def test_installed_avui_follows_approved_shell_output_before_exit(tmp_path, monkeypatch, offload):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    release = tmp_path / "release"
    awaiting_inspection = Event()
    settle = Event()
    script = tmp_path / "check.py"
    private = "fixture-secret-in-check-output"
    script.write_text(
        "import sys, time\nfrom pathlib import Path\n"
        "print('x' * 17_000)\nprint('Live check stdout ready.', flush=True)\n"
        f"print('Live check stderr token={private}', file=sys.stderr, flush=True)\n"
        f"while not Path({str(release)!r}).exists():\n    time.sleep(0.02)\n"
        "print('Check finished.', flush=True)\n",
    )
    command = shlex.join([sys.executable, str(script)])

    class Model(fixture.CodingScript):
        def answer(self, body):
            if len(self.requests) == 1:
                return "check", "run_command", {"command": command, "timeout": 45}
            exchange = fixture.native_feedback(body["messages"], "check")
            assert exchange[0] == ("call", "run_command")
            content = exchange[1][1]
            assert "Check finished." in content
            if offload:
                assert len(content) < 1100 and "Use read_tool_output with artifact" in content
                return self.answer_after_inspection
            assert len(content) > 17000
            return "The approved check completed."

        def answer_after_inspection(self):
            awaiting_inspection.set()
            assert settle.wait(20), "The operator did not inspect the shell feedback"
            return "The approved check completed."

    model = Model("wairu", tmp_path)
    log = tmp_path / "live-shell.log"
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        if offload:
            with (tmp_path / "wairu.toml").open("a") as profile:
                profile.write("offload_shell_feedback=true\n")
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        launch = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--session", "owner"]
        with Peer(launch, env, tmp_path, 55, log, screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Run this approved check.\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/tools live\r")
            peer.terminal(b"No approved local shell command is running")
            try:
                peer.send(b"/allow 1\r")
                peer.terminal(b"shell command")
                peer.send(b"/tools live\r")
                peer.terminal(b"Live shell stdout")
                peer.terminal(b"earlier bytes omitted")
                peer.terminal(b"Live check stdout ready")
                if sys.platform == "linux":
                    peer.terminal(b"RSS sum")
                peer.send(b"\x1b[C")
                peer.terminal(b"token=[REDACTED")
                assert len(model.requests) == 1 and not release.exists()
            finally:
                release.touch()
            if sys.platform == "linux":
                peer.terminal(b"peak child RSS")
            peer.terminal(b"Preview ended")
            peer.send(b"\x1b")
            if offload:
                try:
                    peer.visible("Decision closed")
                    assert awaiting_inspection.wait(10), "The offloaded feedback did not reach the model request"
                    peer.send(b"/usage last\r")
                    peer.visible("Esc hides", "Usage", "Shell feedback offload")
                finally:
                    settle.set()
            peer.terminal(b"The approved check completed")
            if offload:
                _visible_transcript_report(peer, "Shell feedback offload")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert len(model.requests) == 2 and not model.failures
    assert private.encode() not in log.read_bytes()


@pytest.mark.parametrize(("boundary", "mode"), [
    ("attempt.settled", "drain"), ("turn.closed", "drain"), ("attempt.settled", "force"),
    ("attempt.settled", "timeout"), ("attempt.settled", "tools"), ("attempt.settled", "disabled"),
    ("attempt.settled", "redraft"),
])
def test_avui_quit_waits_for_a_final_answer_being_recorded(tmp_path, monkeypatch, boundary, mode):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.coding_receipts import CodingReceipts

    host = """
import asyncio
import sys
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

write = CodingReceipts.add
boundary = sys.argv.pop(1)
started = Path(sys.argv.pop(1))
ready = Path(sys.argv.pop(1))

async def wait_to_write(self, kind, key, **body):
    if kind == boundary:
        started.write_text(self.id)
        while not ready.exists():
            await asyncio.sleep(.01)
    return await write(self, kind, key, **body)

CodingReceipts.add = wait_to_write
main()
"""
    started, ready = tmp_path / "sealing", tmp_path / "allow-seal"
    model = Script()
    if mode == "redraft":
        completion = fixture.completion

        def clipped_answer(body, answer, **kwargs):
            content_type, payload = completion(body, answer, **kwargs)
            return content_type, payload.replace('"finish_reason": "stop"', '"finish_reason": "length"')

        monkeypatch.setattr(fixture, "completion", clipped_answer)
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        if mode in {"timeout", "disabled", "redraft"}:
            profile = Path(flags[1])
            settings = {
                "timeout": "[wairu.interactive]\nquit_reply_grace_seconds=0.75",
                "disabled": "[wairu.interactive]\nquit_reply_grace_seconds=0",
                "redraft": "stream_tools=true\nmax_output_tokens=128",
            }
            with profile.open("a") as file:
                file.write(settings[mode] + "\n")
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        command = [sys.executable, "-B", "-c", host, boundary, str(started), str(ready), *flags[:2],
                   "run", "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL, "--session", "owner",
                   "--record-turns", "--tui-backend", "avui", "--max-tool-rounds", "3" if mode == "tools" else "0"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        with Peer(command, env, tmp_path, 45, tmp_path / "quitting.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Reply with the fixture answer.\r")
            peer.terminal(b"Wairu route verified.")
            deadline = time.monotonic() + 5
            while not started.is_file():
                assert time.monotonic() < deadline, f"The reply did not reach {boundary}"
                time.sleep(.02)
            turn = CodingReceipts(journal, str(tmp_path), started.read_text(), parent="owner")
            peer.send(b"/quit\r")
            if mode not in {"tools", "disabled"}:
                label = b"Saving the completed turn" if boundary == "turn.closed" else b"Waiting for the final reply"
                peer.terminal(label)
                turn.load()
                assert turn.closed is None and peer.process.poll() is None
                if mode == "force":
                    peer.send(b"/quit\r")
                elif mode != "timeout":
                    ready.touch()
            assert peer.process.wait(timeout=10) == 0
        turn.load()
        if mode == "drain":
            assert turn.closed["response"] == "Wairu route verified."
        else:
            assert turn.closed is None
            if mode == "redraft":
                assert turn.inflight is None and turn.final_redraft[0] == 1
            else:
                assert turn.inflight == 0
    assert len(model.requests) == 1 and not model.failures


@pytest.mark.parametrize("cut", ["saved-reply", "settled-reply", "tool-request"])
def test_reopening_a_session_recovers_only_a_saved_terminal_answer(tmp_path, monkeypatch, cut):
    pytest.importorskip("avui")
    from llmcore.api import LLMCore

    if not hasattr(LLMCore, "get_saved_chat_completion"):
        pytest.skip("Requires llmcore saved completions")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.coding_receipts import CodingReceipts

    host = """
import os
import signal
import sys
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

write = CodingReceipts.add
boundary = sys.argv.pop(1)
marker = Path(sys.argv.pop(1))

async def cut_before_write(self, kind, key, **body):
    if kind == boundary:
        marker.write_text(self.id)
        os.kill(os.getpid(), signal.SIGKILL)
    return await write(self, kind, key, **body)

CodingReceipts.add = cut_before_write
main()
"""
    marker = tmp_path / "cut-turn"
    (tmp_path / "source.txt").write_text("A saved tool request must remain pending.\n")
    model = Script(use_tool=cut == "tool-request")
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        flags = ["--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                 "--model", fixture.MODEL, "--session", "owner", "--record-turns", "--tui-backend", "avui"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        boundary = "turn.closed" if cut == "settled-reply" else "attempt.settled"
        with Peer([sys.executable, "-B", "-c", host, boundary, str(marker), *flags],
                  env, tmp_path, 45, tmp_path / "interrupted.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Reply with the fixture answer.\r")
            assert peer.process.wait(timeout=30) == -signal.SIGKILL
        turn = CodingReceipts(journal, str(tmp_path), marker.read_text(), parent="owner")
        turn.load()
        assert len(model.requests) == 1 and turn.closed is None
        assert bool(turn.steps) is (cut == "settled-reply")
        entry = str(Path(sys.executable).with_name("wairu"))
        with Peer([entry, *flags], env, tmp_path, 45, tmp_path / "reopened.log") as peer:
            peer.terminal(b"Enter sends")
            if cut == "tool-request":
                peer.send(b"/recovery\r")
                peer.terminal(b"A saved reply matches the pending request.")
            else:
                peer.terminal(b"Recovering saved answer for")
                peer.terminal(b"Wairu route verified.")
            peer.send(b"/quit --after-turn\r")
            assert peer.process.wait(timeout=10) == 0
        turn.load()
        if cut == "tool-request":
            assert turn.closed is None and turn.inflight == 0 and not turn.effects and not turn.results
        else:
            assert turn.closed["response"] == "Wairu route verified."
            assert bool(turn.reconciled_attempts) is (cut == "saved-reply")
    assert len(model.requests) == 1 and not model.failures


def test_avui_latency_reads_recorded_attempts_after_restart(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.trace_timing import inspect_trace_timing

    model = Script()
    captures = tmp_path / "traces"
    captures.mkdir()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        command = [
            str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite",
            "--provider", "deepseek", "--model", "deepseek-v4-flash", "--effort", "max", "--session", "owner",
            "--record-turns", "--tui-backend", "avui", "--trace-dir", str(captures),
        ]
        with Peer(command, env, tmp_path, 45, tmp_path / "record.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Reply with the fixture answer.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        with Peer(command, env, tmp_path, 45, tmp_path / "latency.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/status latency deepseek\r")
            peer.terminal(b"Provider Latency")
            peer.terminal(b"1/1 returned")
            peer.terminal(b"1/1 returns timed")
            peer.terminal(b"First streamed text")
            peer.terminal(b"returns measured from dispatch")
            peer.send(b"/usage last\r")
            peer.visible("First streamed text · p50", "1/1 requests measured", "Last recorded turn")
            peer.send(b"/usage last --attempts\r")
            peer.visible("First streamed text", "from dispatch")
            peer.send(b"/model deepseek:deepseek-v4-pro --effort high\r")
            peer.terminal("oute selected · deepseek:deepseek-v4-pro".encode())
            peer.send(b"Repeat the fixture answer on the new route.\r")
            peer.terminal(b"Wairu route verified.")
            peer.terminal(b"turn 2")
            peer.send(b"/usage compare\r")
            peer.visible("Left turn", "Right serving routes · deepseek:deepseek-v4-pro", "First streamed text p50",
                         "Peak input per request · 20 (1/1) → 20 (1/1)")
            peer.send(b"/usage history --limit 1\r")
            peer.terminal(b"Turn history")
            peer.terminal(b"input 20 (1/1)")
            peer.terminal(b"/usage history --before")
            peer.send(b"/usage recorded\r")
            peer.terminal(b"2/2 records with a pinned setting")
            peer.terminal(b"requested max")
            peer.terminal(b"requested high")
            assert len(model.requests) == 2
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
    captured = list(captures.glob("*.jsonl"))
    assert len(captured) == 2
    for capture in captured:
        timing = inspect_trace_timing(capture)["categories"]
        assert 0 < timing["first_stream_text"]["wall_ns"] <= timing["model_request"]["wall_ns"]
    assert len(model.requests) == 2 and not model.failures
    assert [request["body"]["reasoning_effort"] for request in model.requests] == ["max", "high"]


def test_avui_usage_keeps_an_interrupted_spending_hold_after_switching_budgets(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    entered, release = Event(), Event()

    class HeldRequest:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            def wait_for_cut():
                entered.set()
                if not release.wait(35):
                    raise ValueError("The operator process was not interrupted")
                return "Released after the operator exited."
            return wait_for_cut

    model = HeldRequest()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal"), str(workspace))
        prior, current = ledger.create(10**9, 768), ledger.create(10**9, 768)
        command = [str(entry), "--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite",
                   "--provider", "deepseek", "--model", fixture.MODEL, "--session", "owner", "--record-turns",
                   "--tui-backend", "avui", "--budget"]
        with Peer([*command, prior], env, workspace, 55, tmp_path / "before.log", screen=True) as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Review the current change.\r")
            try:
                assert entered.wait(20)
                peer.send(b"/status\r")
                peer.visible("Session Status", "Current provider attempt", "Workspace spending · USD",
                             "Workspace · Dispatched, awaiting receipt")
                before = ledger.status(prior, attempts=True)
                assert before["holds"]["started"]["attempts"] == 1 and before["settled"] == 0
                peer.kill()
            finally:
                release.set()

        with Peer([*command, current], env, workspace, 55, tmp_path / "after.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/status\r")
            peer.terminal(current.encode())
            peer.terminal(f"Turn budget · {prior}".encode())
            peer.terminal(f"{format_usd(before['held'])} held".encode())
            peer.terminal(b"Turn \xc2\xb7 Dispatched, awaiting receipt")
            peer.send(b"/usage session\r")
            peer.terminal(b"Saved coding spending")
            peer.terminal(b"Saved coding \xc2\xb7 Dispatched, awaiting receipt")
            peer.terminal(b"Saved coding budget")
            peer.terminal(prior.encode())
            assert ledger.status(prior, attempts=True) == before and ledger.status(current)["held"] == 0
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert not model.failures and len(model.requests) == 1
