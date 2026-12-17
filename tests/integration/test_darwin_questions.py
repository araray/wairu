"""Recover a Darwin answer committed while its original terminal is offline."""

import asyncio
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from pathlib import Path
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_recorded_darwin import CLI, cut, invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.host.client import connect_host
from wairu.host.protocol import HostError
from wairu.sessions.darwin_recording import DARWIN_RECORDING
from wairu.sessions.journal import SessionJournal, UninitializedJournal

LONG_OPERATOR_ANSWER = "PRIVATE-FULL-ANSWER " + "A" * 3880 + " FULL-ANSWER-TAIL"


@pytest.mark.parametrize("guarded", [False, True], ids=["direct", "budgeted"])
def test_headless_darwin_keeps_an_operator_decision_through_later_tool_turns(tmp_path, guarded):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    for index in range(3):
        (workspace / f"source-{index}.txt").write_text(f"source proof {index}\n")
    request = {"questions": [
        {"id": "view", "question": "Which layout should the report use?",
         "choices": [{"id": "compact", "label": "Compact terminology"}, {"id": "wide", "label": "Wide terminology"}]},
        {"id": "note", "question": "What note belongs in the report?", "allow_text": True},
    ]}
    answer = {"answers": [{"id": "view", "answer": {"choice_id": "compact"}},
                          {"id": "note", "answer": {"text": LONG_OPERATOR_ANSWER}}]}
    provider, phases = Script(), []

    def reply(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            phases.append("plan")
            return "1. Ask the operator.\n2. Inspect the source.\n3. Write the report."
        if "ask" not in phases:
            phases.append("ask")
            return "report-decision", "ask_user_questions", request
        assert messages.count(LONG_OPERATOR_ANSWER) == 1, "The previous operator note left Darwin's context"
        reads = sum(phase.startswith("read") for phase in phases)
        if reads < 3:
            phases.append(f"read-{reads}")
            return f"read-{reads}", "read_file", {"path": f"source-{reads}.txt"}
        assert "Compact terminology" in messages, "The selected label left Darwin's context"
        if "write" not in phases:
            phases.append("write")
            return "write-report", "write_file", {"path": "report.txt", "content": f"Compact terminology\n{LONG_OPERATOR_ANSWER}\n"}
        phases.append("finish")
        return "Final Answer: The report uses the recorded operator decision."

    provider.answer = reply
    marker = tmp_path / "first-read-committed"
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

checkpoint = DarwinRecording.checkpoint
async def hold(self, *, extra, **kwargs):
    await checkpoint(self, extra=extra, **kwargs)
    if extra.get("iteration") == 2 and any(call["name"] == "read_file" for call in extra.get("tool_calls", ())):
        Path({str(marker)!r}).touch()
        await asyncio.Event().wait()

DarwinRecording.checkpoint = hold
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        budget_options = ()
        if guarded:
            from wairu.sessions.spending import BudgetLedger

            ledger = BudgetLedger(journal, str(workspace))
            budget = ledger.create(1_000_000_000, 256)
            budget_options = ("--budget", budget)
        submitted = False

        def stopped():
            nonlocal submitted
            if not submitted:
                with suppress(FileNotFoundError, UninitializedJournal):
                    for stream in journal.streams(str(workspace), DARWIN_RECORDING):
                        for event in journal.replay(str(workspace), DARWIN_RECORDING, stream["id"]):
                            if event["kind"] == "question.form.requested":
                                body = event["body"]
                                result = subprocess.run([*CLI, "--config", str(profile), "turn", "answer",
                                                         stream["id"], body["question_id"], "--at", str(event["seq"]),
                                                         "--answer-file", "-"], cwd=workspace, env=env, text=True,
                                                        input=json.dumps(answer), capture_output=True, timeout=15)
                                assert result.returncode == 0, result.stderr
                                submitted = True
            return marker.exists()

        args = ("--engine", "darwin", "--output-format", "jsonl")
        turn = cut(workspace, env, profile, (*args, *budget_options, "-p", "Write a report using my answers.", "--allow-questions",
                                             "--allowed-tools", "write_file"), stopped, cli=launcher)
        assert phases == ["plan", "ask", "read-0"]
        profile.write_text(profile.read_text() + "question_context_bytes = 0\n")
        resumed = invoke(workspace, env, profile, *args, "--resume-turn", turn, timeout=45)
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        assert "The report uses the recorded operator decision." in resumed.stdout
        assert "PRIVATE-FULL-ANSWER" not in resumed.stdout + resumed.stderr
        assert phases == ["plan", "ask", "read-0", "read-1", "read-2", "write", "finish"]
        assert (workspace / "report.txt").read_text() == f"Compact terminology\n{LONG_OPERATOR_ANSWER}\n"
        if guarded:
            attempts = ledger.status(budget, attempts=True)["attempts"]
            assert len(attempts) == len(phases) and all(attempt["state"] == "settled" for attempt in attempts)
        assert not provider.failures


@pytest.mark.parametrize("mode", ["live-choice", "offline-form", "offline-expiry", "paused-form"])
def test_headless_darwin_answers_its_original_question(tmp_path, mode):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    question = "PRIVATE-FIXTURE Which UI should be used?"
    item = {"question": question, "choices": [{"id": "three", "label": "3D"}, {"id": "flat", "label": "2D"}]}
    choice = {"choice_id": "three"}
    note = "PRIVATE-ANSWER " + "A" * 3900 + " ANSWER-TAIL-FIXTURE"
    form, expiry = mode.endswith("-form"), mode == "offline-expiry"
    pause = mode == "paused-form"
    tool = "ask_user_questions" if form else "ask_user_question"
    prefix = "question.form" if form else "question"
    spec = {"questions": [{"id": "ui", **item},
                          {"id": "note", "question": "What should the interface show?", "allow_text": True}]} if form else item
    answer = {"answers": [{"id": "ui", "answer": choice}, {"id": "note", "answer": {"text": note}}]} if form else choice
    provider, phases = Script(), []

    def reply(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            phases.append("plan")
            return "1. Ask the operator.\n2. Confirm the selection."
        if "propose" not in phases:
            names = {entry["function"]["name"] for entry in body["tools"]}
            assert {"ask_user_question", "ask_user_questions"} <= names
            assert "ask_user_in_background" not in names
            phases.append("propose")
            return "headless-choice", tool, {**spec, "timeout_seconds": 5 if expiry else 90}
        if expiry:
            assert "expired" in messages
        else:
            assert "answered" in messages and "choice_id" in messages and "three" in messages
        if form:
            assert note in messages
            assert messages.count(note) == 1
            assert "Recorded operator feedback for the original question" in messages
        if "You are a reflective AI agent" in messages:
            phases.append("reflect")
            return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
        phases.append("finish")
        return "Final Answer: The recorded question was handled."

    provider.answer = reply
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if form:
            profile.write_text(profile.read_text() + "\nheadless_share_questions = false\nheadless_question_poll_seconds = 0.05\n")
        if os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        args = ("--engine", "darwin", "--output-format", "jsonl")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        with subprocess.Popen(
            [*CLI, "--config", str(profile), *args, "-p", "Ask about the checkout.", "--allow-questions"],
            cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        ) as owner:
            try:
                deadline = time.monotonic() + 20
                while owner.poll() is None and time.monotonic() < deadline:
                    with suppress(FileNotFoundError, UninitializedJournal):
                        if streams := journal.streams(str(workspace), DARWIN_RECORDING):
                            turn = streams[0]["id"]
                            events = list(journal.replay(str(workspace), DARWIN_RECORDING, turn))
                            if events and events[-1]["kind"] == f"{prefix}.requested":
                                break
                    time.sleep(0.04)
                else:
                    owner.kill()
                    stdout, stderr = owner.communicate(timeout=5)
                    pytest.fail(stdout + stderr)
                if pause:
                    queued = invoke(workspace, env, profile, "turn", "pause", turn, "--at", str(events[-1]["seq"]))
                    assert queued.returncode == 0, queued.stdout + queued.stderr
                    pause_request = json.loads(queued.stdout)
                    initial, stderr = owner.communicate(timeout=20)
                    assert owner.returncode == 10, initial + stderr
                    final = json.loads(initial.splitlines()[-1])
                    assert final["status"] == "paused" and final["pause"]["command_id"] == pause_request["command_id"]
                elif mode != "live-choice":
                    owner.kill()
                    initial, _ = owner.communicate(timeout=5)
                before = len(provider.requests)

                def cli(*command, **kwargs):
                    return invoke(workspace, env, profile, *command, **kwargs)

                pending = cli("turn", "question", turn)
                assert pending.returncode == 0, pending.stderr
                request = json.loads(pending.stdout)
                assert request["state"] in (("pending", "expiring") if expiry else ("pending",))
                assert request["call_id"] == tool
                outside = invoke(tmp_path, env, profile, "turn", "question", turn)
                assert outside.returncode != 0 and question not in outside.stdout + outside.stderr

                command_id = uuid4().hex
                question_id, revision = request["question_id"], request["at"]
                if expiry:
                    time.sleep(max(0, request["deadline_ms"] / 1000 - time.time()) + 0.02)
                    rejected = cli("turn", "answer", turn, question_id, "--at", str(revision), "--choice", "three")
                    assert rejected.returncode != 0 and "deadline passed" in rejected.stderr
                elif form:
                    address = (*CLI, "--config", str(profile), "turn", "answer", turn, question_id, "--answer-file", "-")

                    async def check_local_only():
                        async with connect_host(workspace, command=(*CLI, "host"), env=env) as client:
                            assert await client.pending_question(turn, form=True) is None
                            with pytest.raises(HostError, match="No such shared question"):
                                await client.read_question(turn, question_id, form=True)

                    asyncio.run(check_local_only())

                    def submit(at, data=answer):
                        return subprocess.run([*address, "--command-id", command_id, "--at", str(at)], cwd=workspace,
                                              env=env, input=json.dumps(data), capture_output=True, text=True, timeout=20)

                    assert submit(revision - 1).returncode != 0
                    assert submit(revision, {"answers": []}).returncode != 0
                    accepted = submit(revision)
                    assert accepted.returncode == 0, accepted.stderr
                    assert json.loads(accepted.stdout)["state"] == "answered"
                    assert submit(revision).stdout == accepted.stdout
                    profile.write_text(profile.read_text().replace("0.05", "99"))
                if mode != "live-choice":
                    assert len(provider.requests) == before
                    resumed = cli(*args, "--resume-turn", turn)
                    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
                    output = initial + resumed.stdout
                else:
                    async def answer_from_companion():
                        host = {"command": (*CLI, "--config", str(profile), "host"), "env": env}
                        async with connect_host(workspace, read_only=True, **host) as client:
                            assert await client.pending_question(turn) == request
                            with pytest.raises(HostError, match="read-only"):
                                await client.answer_question(turn, question_id, command_id, at=revision, answer=answer)
                        async with connect_host(workspace, **host) as client:
                            accepted = await client.answer_question(turn, question_id, command_id, at=revision, answer=answer)
                            assert accepted["state"] == "answered"

                    asyncio.run(answer_from_companion())
                    output, stderr = owner.communicate(timeout=30)
                    assert owner.returncode == 0, output + stderr
            finally:
                if owner.poll() is None:
                    owner.kill()
                    owner.communicate(timeout=5)
        assert "The recorded question was handled." in output
        assert question not in output and "PRIVATE-ANSWER" not in output and "ANSWER-TAIL-FIXTURE" not in output
        frames = [json.loads(line) for line in output.splitlines()]
        starts = [frame for frame in frames if frame["type"] == f"{prefix}.requested"]
        assert len(starts) in ((1,) if mode == "live-choice" else (1, 2))
        assert all(frame["question_id"] == question_id and frame["at"] == revision for frame in starts)
        assert starts[-1]["replayed"] is (mode != "live-choice")
        assert all(frame["deadline_ms"] == request["deadline_ms"] for frame in starts)
        resolutions = [frame for frame in frames if frame["type"] == f"{prefix}.resolved"]
        assert len(resolutions) == 1
        assert resolutions[0]["state"] == ("expired" if expiry else "answered")
        assert resolutions[0]["replayed"] is form
        observed = cli("turn", "watch", turn, "--once", "--json")
        assert observed.returncode == 0, observed.stdout + observed.stderr
        assert question not in observed.stdout and "PRIVATE-ANSWER" not in observed.stdout
        assert question_id in observed.stdout
        if pause:
            assert "darwin.paused" in observed.stdout and "darwin.resumed" in observed.stdout
        events = list(journal.replay(str(workspace), DARWIN_RECORDING, turn))
        assert sum(event["kind"] == f"{prefix}.requested" for event in events) == 1
        assert sum(event["kind"] == f"{prefix}.resolved" for event in events) == 1
        assert phases.count("plan") == phases.count("propose") == phases.count("finish") == 1
        assert not provider.failures


def test_headless_darwin_requires_opt_in_for_questions(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    provider = Script()

    def reply(body):
        assert not any(entry["function"]["name"].startswith("ask_user_") for entry in body.get("tools", ()))
        if "strategic planning agent" in json.dumps(body["messages"]):
            return "1. Answer directly."
        return "Final Answer: No question needed."

    provider.answer = reply
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        result = invoke(workspace, env, profile, "--engine", "darwin", "--record-turn", "-p", "Answer directly.")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "No question needed." in result.stdout
        assert not provider.failures


@pytest.mark.parametrize("mode", ["choice", "form", "expiry", "mixed-choice", "mixed-form", "long-form", "guarded-long-form"])
def test_recorded_darwin_recovers_the_answer_without_asking_again(tmp_path, monkeypatch, mode):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    launcher = str(Path(sys.executable).with_name("wairu"))
    form, expiry = mode.endswith("form"), mode == "expiry"
    mixed = mode.startswith("mixed-")
    long_form = mode.endswith("long-form")
    guarded = mode == "guarded-long-form"
    tool = "ask_user_questions" if form else "ask_user_question"
    question = "Which delivery road should be used?"
    item = {"question": question, "choices": [{"id": "north", "label": "North route"}, {"id": "south", "label": "South route"}]}
    selection = {"choice_id": "north"}
    second = {"id": "label", "question": "Which label belongs on the parcel?", "allow_text": True}
    proposal = {"questions": [{"id": "route", **item}, second]} if form else item
    if expiry:
        proposal = {**proposal, "timeout_seconds": 5}
    note = LONG_OPERATOR_ANSWER if long_form else "PARCEL-FIXTURE"
    answer = {"answers": [{"id": "route", "answer": selection}, {"id": "label", "answer": {"text": note}}]} if form else selection
    provider = Script()
    proposed, observations = [], []

    def reply(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Ask for the route.\n2. Confirm the supplied answer."
        if not proposed:
            assert any(definition["function"]["name"] == tool for definition in body["tools"])
            proposed.append(tool)
            return "operator-choice", tool, proposal
        assert ("expired" if expiry else "north") in messages
        if form:
            assert note in messages, "The Darwin continuation lost operator answer text"
        if long_form:
            assert messages.count(note) == 1
        if "You are a reflective AI agent" in messages:
            observations.append("reflection")
            return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
        observations.append("decision")
        return "Final Answer: The recorded answer was used."

    provider.answer = reply
    sock = tmp_path / "host.sock"
    kind = "question.form" if form else "question"

    async def settle(hosts, turn_id, submit):
        # Reopening the stopped owner's journal uses the companion client's normal timeout.
        async with ready_socket(hosts[-1], sock, workspace, request_timeout=10) as client:
            assert client.hello["darwin_questions"] == 1
            request = await client.pending_question(turn_id, form=form)
            assert request["call_id"] == tool
            if long_form:
                assert request["iteration"] == 1 and request["native_call_id"] == "operator-choice"
            if mode == "form":
                assert "native_call_id" not in request
            address = (turn_id, request["question_id"])
            command = uuid4().hex
            if mixed:
                assert client.hello["question_conversation_mixed"] == 1
                for source in (anchor, turn_id):
                    assert await client.pending_question(source, conversation=True, include_darwin=True,
                                                         form=form) == request
                assert await client.pending_question(anchor, conversation=True, form=form) is None
                with pytest.raises(HostError) as foreign:
                    await client.pending_question(outside, conversation=True, include_darwin=True, form=form)
                assert foreign.value.error["code"] == "not_found"
            if expiry:
                await asyncio.sleep(max(0, request["deadline_ms"] / 1000 - time.time()) + 0.02)
                assert (await client.read_question(*address))["state"] == "expiring"
                with pytest.raises(HostError) as late:
                    await client.answer_question(*address, command, at=request["at"], answer=answer)
                assert late.value.error["code"] == "conflict"
                return address
            assert request["state"] == "pending"
            with pytest.raises(HostError) as stale:
                await client.answer_question(*address, command, at=request["at"] - 1, answer=answer, form=form)
            assert stale.value.error["code"] == "conflict"
            with pytest.raises(HostError):
                await client.answer_question(*address, command, at=request["at"],
                                             answer={"choice_id": "invalid"}, form=form)

        if (form or mixed) and not long_form:
            await asyncio.to_thread(submit, request["question_id"][:12])

        async with ready_socket(hosts[-1], sock, workspace, request_timeout=10) as client:
            if (form or mixed) and not long_form:
                receipt = await client.read_question(*address, form=form)
                command = receipt["command_id"]
            args = dict(turn_id=turn_id, question_id=request["question_id"], at=request["at"], command_id=command, answer=answer)
            method = f"{kind}.answer"
            receipt = await client.call(method, **args)
            assert receipt["state"] == "answered"
            assert await client.call(method, **args) == receipt
            assert await client.read_question(*address, form=form) == receipt
            with pytest.raises(HostError) as duplicate:
                await client.call(method, **{**args, "command_id": uuid4().hex})
            assert duplicate.value.error["code"] == "conflict"
            if mixed:
                assert await client.pending_question(anchor, conversation=True, include_darwin=True, form=form) is None
            return address

    async def read_only_scope(host, turn_id):
        async with ready_socket(host, sock, workspace) as client:
            request = await client.pending_question(anchor, conversation=True, include_darwin=True, form=form)
            assert request["turn_id"] == turn_id and question in request["question"]
            with pytest.raises(HostError, match="read-only"):
                await client.answer_question(turn_id, request["question_id"], uuid4().hex,
                                             at=request["at"], answer=answer, form=form)

    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_questions = true\nrepl_share_questions = true\n")
        if long_form:
            profile.write_text(profile.read_text().replace('mode = "on_failure"', 'mode = "always"'))
        if mode == "form":
            profile.write_text(profile.read_text() + "repl_exact_question_feedback = false\n")
        if mixed:
            from tests.unit.test_session_history import add_turn

            viewer_home = tmp_path / "viewer-home"
            viewer_home.mkdir()
            viewer_env = {**env, "HOME": str(viewer_home), **{
                f"XDG_{name}_HOME": str(viewer_home / name.casefold())
                for name in ("CONFIG", "DATA", "CACHE", "STATE")
            }}
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            anchor = add_turn(journal, "question-owner", "Prior Lite request.", "Prior Lite response.",
                              workspace=str(workspace))
            outside = add_turn(journal, "question-owner", "Foreign prior request.", "Foreign prior response.",
                               workspace=str(tmp_path))
        options = [launcher, "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "question-owner"]
        if guarded:
            from wairu.sessions.spending import BudgetLedger

            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            ledger = BudgetLedger(journal, str(workspace))
            budget = ledger.create(1_000_000_000, 256)
            options += ["--model", f"deepseek:{replacement.MODEL}", "--budget", budget]
        with Peer(options, env, workspace, 120, tmp_path / "original.log") as owner:
            owner.terminal(b"Enter sends")
            owner.send(b"Ask me about the delivery before reporting.\r")
            owner.terminal(question.encode())
            [turn] = [row for row in json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
                      if row.get("engine") == "darwin"]
            assert len(provider.requests) == 2 and not provider.failures
            owner.kill()
        if mode == "mixed-choice":
            with local_host(workspace, env["HOME"], sock, "--read-only", command=(launcher, "host"), env=env) as host:
                asyncio.run(read_only_scope(host, turn["id"]))
        with ExitStack() as stack:
            command = (launcher, "host")
            if mode == "mixed-form":
                from tests.integration.test_interactive_coding import _DROP_SUBMISSION_REPLY

                drop = _DROP_SUBMISSION_REPLY.replace('"turn.submit"', '"question.form.answer"')
                first_command = (sys.executable, "-c", drop, "host")
            else:
                first_command = command
            hosts = [stack.enter_context(local_host(workspace, env["HOME"], sock, command=first_command, env=env))]

            def submit(token):
                attach = [launcher, "turn", "attach", anchor if mixed else turn["id"], "--socket", str(sock)]
                if mixed:
                    attach += ["--conversation", "--include-darwin"]
                if mode == "mixed-choice":
                    attach = [launcher, "session", "browse", "--socket", str(sock), "--pending"]
                with Peer(attach, viewer_env if mixed else env, workspace, 80, tmp_path / "viewer.log") as viewer:
                    if mode == "mixed-choice":
                        viewer.terminal(b"Pending conversations")
                        viewer.terminal(b"Enter attaches")
                        viewer.send(b"\r")
                    viewer.terminal(question.encode())
                    if form:
                        viewer.send(f"/choose {token} route north\r".encode())
                        viewer.terminal(b"Draft answer saved")
                        viewer.send(f"/next {token}\r".encode())
                        viewer.terminal(b"label belongs on the parcel?")
                        viewer.send(f"/answer {token} label PARCEL-FIXTURE\r".encode())
                        viewer.terminal(b'Draft text: "PARCEL-FIXTURE"')
                        viewer.send(f"/submit {token}\r".encode())
                    else:
                        viewer.send(f"/choose {token} north\r".encode())
                    if mode == "mixed-form":
                        viewer.terminal(b"Answer reply unavailable")
                        assert hosts[-1].wait(timeout=5) == 97
                        hosts.append(stack.enter_context(
                            local_host(workspace, env["HOME"], sock, command=command, env=env),
                        ))
                        viewer.terminal(b"Mixed transcript connected")
                        viewer.send(b"\r")
                    viewer.terminal(b"Answer recorded")
                if mixed:
                    assert not (Path(viewer_env["XDG_DATA_HOME"]) / "wairu/journal").exists()

            address = asyncio.run(settle(hosts, turn["id"], submit))
            assert len(provider.requests) == 2
            if long_form:
                profile.write_text(profile.read_text() + "repl_exact_question_feedback = false\n")
            reopen = options
            if guarded:
                from tests.integration.test_repl_darwin_spending import wait_for

                reopen = [launcher, "--config", str(profile), "run", "--tui-backend", "avui", "--resume-turn", turn["id"]]
                retained = tmp_path / "reflection-reply-retained"
                cut_after_reflection = [sys.executable, "-c", f"""
from pathlib import Path
from threading import Event
from wairu.cli.main import main
from wairu.sessions.darwin_parent_spending import DarwinParentSpending

save = DarwinParentSpending._save

def save_then_hold(self, binding, key, proof):
    save(self, binding, key, proof)
    if binding["phase"] == "reflect":
        Path({str(retained)!r}).touch()
        Event().wait()

DarwinParentSpending._save = save_then_hold
main()
"""]
                with Peer([*cut_after_reflection, *reopen[1:]], env, workspace, 120, tmp_path / "reflect.log") as owner:
                    wait_for(owner, retained.exists)
                    assert len(provider.requests) == 3
                    owner.kill()
            with Peer(reopen, env, workspace, 120, tmp_path / "resumed.log") as owner:
                if not guarded:
                    owner.terminal(b"Enter sends")
                    owner.send(b"/resume-turn\r")
                assert owner.terminal(b"The recorded answer was used.", question.encode()) == b"The recorded answer was used."
            if expiry:
                async def check_expiry():
                    async with ready_socket(hosts[-1], sock, workspace) as client:
                        assert (await client.read_question(*address))["state"] == "expired"

                asyncio.run(check_expiry())
        assert proposed == [tool] and observations and not provider.failures
        if long_form:
            assert observations == ["reflection", "decision"]
            assert LONG_OPERATOR_ANSWER not in (tmp_path / "resumed.log").read_text(errors="replace")
        if guarded:
            attempts = ledger.status(budget, attempts=True)["attempts"]
            assert len(attempts) == len(provider.requests) == 4
            assert all(attempt["state"] == "settled" for attempt in attempts)


@pytest.mark.parametrize("surface", ["elicitation", "reopened-composer", "reopened-long-answer", "elicitation-long-answer"])
async def test_acp_darwin_answers_one_private_question(tmp_path, surface):
    acp = pytest.importorskip("acp")
    from tests.integration.test_acp_recorded import EditorClient, _initialize, _prompt
    from wairu.host.client import connect_host

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    launcher = str(Path(sys.executable).with_name("wairu"))
    provider = Script()
    question = "Which private delivery road should be used?"
    native_form = surface.startswith("elicitation")
    long_answer = surface.endswith("long-answer")
    inspect_source = long_answer and not native_form
    if inspect_source:
        (workspace / "route-policy.txt").write_text("ROUTE-POLICY-EVIDENCE\n")
    spec = ({"allow_text": True} if long_answer else
            {"choices": [{"id": "north", "label": "Northern route"}, {"id": "south", "label": "Southern route"}]})
    proposals, reads = [], []

    def reply(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Ask for the route.\n2. Confirm the supplied answer."
        if not proposals:
            proposals.append(True)
            return ("operator-route", "ask_user_question", {"question": question, **spec})
        if long_answer:
            assert messages.count(LONG_OPERATOR_ANSWER) == 1, "The Darwin continuation lost operator answer text"
        else:
            assert "choice_id" in messages and "north" in messages
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
        if inspect_source:
            if not reads:
                reads.append(True)
                return "read-route-policy", "read_file", {"path": "route-policy.txt"}
            assert "ROUTE-POLICY-EVIDENCE" in messages
        return "Final Answer: The private answer was used."

    provider.answer = reply
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        # Enable questions through the shared operator policy. The socket share defaults off.
        profile.write_text(profile.read_text().replace('[wairu.protocol]\n', '[wairu.protocol]\ninteractive_questions = true\n'))
        command = (launcher, "--config", str(profile), "acp", "--engine", "darwin")

        def launch(editor):
            return acp.spawn_agent_process(editor, *command, cwd=workspace, env=env, use_unstable_protocol=True)

        fields = {"q1_text": LONG_OPERATOR_ANSWER} if long_answer else {"q1": "north"}
        editor = EditorClient(workspace, form_reply={"action": "accept", "content": fields})
        async with launch(editor) as (connection, _):
            await _initialize(connection, forms=native_form)
            session = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            result = await _prompt(connection, session, "Ask for its private route and report.", timeout=80)
            assert result.stop_reason == "end_turn"
            if native_form:
                [(text, mode, scope)] = editor.elicitations
                assert text == question and scope["at"] > 1
                cards = [update for _, update in editor.updates if getattr(update, "tool_call_id", None) == mode.tool_call_id]
                assert [card.status for card in cards] == ["pending", "completed"]
            else:
                assert not editor.elicitations and len(provider.requests) == 2
                recovery = result.field_meta["wairu.dev/darwinRecovery"]
                pending = recovery["pending_question"]
                turn = recovery["turn_id"]
                async with connect_host(workspace, command=(launcher, "host"), env=env, read_only=False) as companion:
                    assert await companion.pending_question(turn) is None
                    assert await companion.pending_question(turn, conversation=True, include_darwin=True) is None
                    with pytest.raises(HostError) as private:
                        await companion.read_question(turn, pending["question_id"])
                    assert private.value.error["code"] == "not_found"

        if not native_form:
            editor = EditorClient(workspace)
            async with launch(editor) as (connection, _):
                await _initialize(connection)
                loaded = await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
                assert loaded.field_meta["wairu.dev/darwinRecovery"]["pending_question"] == pending
                token = pending["question_id"][:12]
                response = f"/answer {token} {LONG_OPERATOR_ANSWER}" if long_answer else f"/choose {token} north"
                result = await _prompt(connection, session, response, timeout=30)
                assert result.field_meta["wairu.dev/question"]["state"] == "answered" and len(provider.requests) == 2
                result = await _prompt(connection, session, "/resume", timeout=80)
                assert result.stop_reason == "end_turn"
        chunks = [update.content.text for _, update in editor.updates if update.session_update == "agent_message_chunk"]
        assert any("The private answer was used." in chunk for chunk in chunks)
        assert len(proposals) == 1 and not provider.failures
