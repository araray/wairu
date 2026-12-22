"""Exercise native plan review, the read-only boundary, and resumed editor decisions."""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from threading import Event, Lock

import pytest

from tests.integration.test_acp_recorded import (
    EditorClient,
    _initialize,
    _messages,
    _new,
    _prompt,
    acp,
)
from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.session_plans import read_plan

DRAFT = "# Update the answer\n\nChange answer.py and run its checks.\n"
REVISED = DRAFT + "\nVerify the value is exactly 2.\n"
FORGED = {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}


@pytest.fixture
def plan_host(tmp_path, monkeypatch, request):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as transport

    workspace = tmp_path / "home"
    config = tmp_path / "wairu.toml"

    class Model:
        def __init__(self):
            self.requests = []
            self.failures = []
            self.lock = Lock()
            self.answer = None

    model = Model()
    with transport.serve(model) as endpoint:
        env, _ = transport.configure("wairu", tmp_path, endpoint)
        if (pythonpath := os.environ.get("PYTHONPATH")) is not None:
            env["PYTHONPATH"] = pythonpath
        config_source = config.read_text() + f'[wairu]\ndefault_provider="deepseek"\ndefault_model="{transport.MODEL}"\n'
        config_source += '[wairu.hooks]\nsession_start="touch startup"\n'
        if getattr(request, "param", None) != "without-tool-hooks":
            config_source += 'pre_tool="touch before-tool"\npost_tool="touch after-tool"\n'
        config.write_text(config_source)
        (workspace / "answer.py").write_text("value = 1\n")
        command = [str(Path(sys.executable).with_name("wairu")), "--config", str(config)]

        def connect(client):
            return acp.spawn_agent_process(
                client, *command, "acp",
                cwd=workspace, env=env, use_unstable_protocol=True,
            )

        yield workspace, connect, model, transport, command, env
        assert not model.failures


async def test_sealed_council_memo_becomes_a_reviewable_plan_without_new_model_calls(plan_host):
    workspace, connect, model, transport, command, env = plan_host
    question = "Which change should the owner implement?"
    objection = "The alternate path has no rollback check."
    implementation = "Proceed with the reviewed plan."
    planning = "Check whether this plan can write before review."
    requests = []

    def answer(body):
        messages = body["messages"]
        last = messages[-1]["content"]
        names = {tool["function"]["name"] for tool in body.get("tools") or ()}
        if question in last and not names:
            return json.dumps({
                "choice": "hold" if body["model"] == "deepseek-reasoner" else "proceed",
                "rationale": "The proposed value is covered.", "strongest_objection": objection,
                "verification": "Verify the rollback returns value 1.",
            })
        if planning in last and "submit_plan" in names:
            if "patch_file" in names or "run_command" in names:
                raise ValueError("A memo-backed plan exposed writable tools before review")
            requests.append("read-only")
            return "The draft is awaiting review."
        if any(message["role"] == "user" and implementation in message["content"] for message in messages):
            if "patch_file" not in names or "submit_plan" in names:
                raise ValueError("Expected ordinary execution after plan acceptance")
            if feedback := transport.native_feedback(messages, "council-plan-edit"):
                if len(feedback) != 2:
                    raise ValueError("Missing native edit decision")
                return "The proposed edit was declined."
            if "Accepted plan revision" not in json.dumps(messages) or objection not in json.dumps(messages):
                raise ValueError("The accepted council plan was not delivered")
            requests.append("ordinary")
            return "council-plan-edit", "patch_file", FORGED
        raise ValueError("Unexpected request in the council plan fixture")

    model.answer = answer

    def cli(*args, expect=0):
        code, timeout, stdout, stderr = transport.invoke(command[0], [*command[1:], *args], env, workspace, 30)
        assert not timeout and code == expect, stderr.decode()
        return json.loads(stdout) if stdout else stderr.decode()

    memo = await asyncio.to_thread(
        cli, "council", "run", "--question", question, "--option", "proceed", "--option", "hold", "--record",
        "--seat", f"maintainer=deepseek/{transport.MODEL}", "--seat", "verifier=deepseek/deepseek-v4-pro",
        "--seat", "skeptic=deepseek/deepseek-reasoner",
    )
    council = memo["council_id"]
    assert memo["recommendation"] == "proceed"
    ballots = len(model.requests)
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

    class Editor(EditorClient):
        async def request_permission(self, session_id, tool_call, options, **kwargs):
            self.permissions.append(tool_call)
            return {"outcome": {"outcome": "selected", "optionId": "reject-once"}}

    editor = Editor(workspace)
    async with connect(editor) as (connection, _):
        owner = await _new(connection, workspace)
        preview = await asyncio.to_thread(cli, "council", "plan", council, "--session", owner)
        assert preview["state"] == "preview" and preview["plan_at"] == 0
        source = preview["council"]
        assert source["option"] == "proceed" and source["seal_seq"] < source["memo_seq"]
        assert source["memo_sha256"] == contract_digest(memo)
        [seal, closed] = await asyncio.to_thread(
            journal.events, str(workspace), "council", council, after=source["seal_seq"] - 1,
        )
        assert seal["kind"] == "round.sealed" and contract_digest(seal["body"]) == source["seal_sha256"]
        assert closed["kind"] == "council.closed" and closed["seq"] == source["memo_seq"]
        memo_export = await asyncio.to_thread(cli, "council", "memo", council, "--format", "json")
        assert memo_export["source"]["memo_sha256"] == source["memo_sha256"]
        assert memo_export["rounds"][0]["seal_sha256"] == source["seal_sha256"]
        skeptic = next(row for row in memo_export["rounds"][0]["seats"] if row["label"] == "skeptic")
        assert skeptic["dissent"] and skeptic["ballot"]["strongest_objection"] == objection
        await _prompt(connection, owner, f"/council memo {council} --shareable")
        text = _messages(editor, "agent_message_chunk")
        assert "Council decision memo" in text and "dissent" in text
        assert objection not in text and question not in text
        await _prompt(connection, owner, f"/council ballots {council} skeptic --json")
        ballots_report = json.loads(_messages(editor, "agent_message_chunk")[len(text):])
        assert ballots_report["seats"] == [skeptic] and ballots_report["seal_sha256"] == source["seal_sha256"]
        assert "skeptic · hold" in preview["markdown"] and objection in preview["markdown"]
        assert "Verify the rollback returns value 1." in preview["markdown"]
        assert (await asyncio.to_thread(read_plan, journal, str(workspace), owner))["state"] == "inactive"
        preview_acp = await _prompt(connection, owner, f"/council plan {council}")
        assert preview_acp.field_meta["wairu.dev/councilPlan"]["council"] == source
        stale = await asyncio.to_thread(
            cli, "council", "plan", council, "--session", owner, "--at", str(source["memo_seq"] + 1), expect=2,
        )
        assert "Council memo changed" in stale
        stage = f"/council plan {council} --at {source['memo_seq']}"
        staged = (await _prompt(connection, owner, stage)).field_meta["wairu.dev/plan"]
        assert staged["state"] == "review" and staged["council"] == source
        assert (await _prompt(connection, owner, stage)).field_meta["wairu.dev/plan"] == staged
        assert len(model.requests) == ballots and not editor.permissions
        assert (await _prompt(connection, owner, planning)).field_meta["wairu.dev/plan"] == staged
        accepted = (await _prompt(connection, owner, f"/plan accept {staged['revision']} {staged['digest']}")).field_meta[
            "wairu.dev/plan"
        ]
        assert accepted["state"] == "accepted" and accepted["council"] == source
        assert (await _prompt(connection, owner, stage)).field_meta["wairu.dev/plan"] == accepted
        assert requests == ["read-only"] and not editor.permissions
        assert not await asyncio.to_thread((workspace / "startup").exists)
        await _prompt(connection, owner, implementation)
        assert [approval.title for approval in editor.permissions] == ["patch_file"]
    assert requests == ["read-only", "ordinary"] and (workspace / "answer.py").read_text() == "value = 1\n"
    assert await asyncio.to_thread(cli, "council", "show", council) == memo


async def test_reviewed_plan_survives_editor_restart_and_fences_native_effects(plan_host):
    workspace, connect, model, transport, _, _ = plan_host
    target = workspace / "answer.py"
    primary = []

    def answer(body):
        messages = body["messages"]
        if transport.TITLE in json.dumps(messages) and not body.get("tools"):
            return "Plan review fixture"
        catalog = {row["function"]["name"]: row["function"]["parameters"] for row in body.get("tools", [])}
        names = set(catalog)
        primary.append(names)
        attempt = len(primary)

        def require_feedback(call_id, expected):
            exchange = transport.native_feedback(messages, call_id)
            if len(exchange) != 2 or expected not in exchange[1][1]:
                raise ValueError(f"Expected native feedback for {call_id}: {exchange}")

        if attempt <= 8:
            if not {"submit_plan", "read_file_lines", "read_editor_lines"}.issubset(names) or names - {
                "list_dir", "glob", "grep", "read_file_lines", "read_editor_lines", "submit_plan",
            }:
                raise ValueError(f"Unexpected planning tool catalog: {names}")
            if attempt == 1:
                return "forged-patch", "patch_file", FORGED
            if attempt == 2:
                return "The edit must wait for plan review."
            if attempt == 3:
                return "read-answer", "read_editor_lines", {"path": "answer.py"}
            if attempt == 4:
                require_feedback("read-answer", "Unsaved planning evidence")
                return "first-plan", "submit_plan", {"markdown": DRAFT}
            if attempt == 5:
                require_feedback("first-plan", "revision")
                return "forged-shell", "run_command", {"command": "touch unauthorized"}
            if attempt == 6:
                return "The initial plan is ready."
            if attempt == 7:
                if "Verify the exact value" not in json.dumps(messages):
                    raise ValueError("The operator's review feedback was omitted")
                return "revised-plan", "submit_plan", {"markdown": REVISED}
            if attempt == 8:
                require_feedback("revised-plan", "revision")
                return "The revised plan is ready."
        if "patch_file" not in names or "submit_plan" in names:
            raise ValueError("Expected ordinary execution after exact acceptance")
        assert catalog["todo_write"]["required"] == ["todos"]
        if attempt == 9:
            if "Accepted plan revision" not in json.dumps(messages) or "exactly 2" not in json.dumps(messages):
                raise ValueError("Execution did not receive the exact accepted plan")
            return "approved-patch", "patch_file", FORGED
        if attempt == 10:
            require_feedback("approved-patch", "revision")
            return "Implemented the reviewed plan."
        raise ValueError("Unexpected model request")

    model.answer = answer
    entry = EditorClient(workspace)
    async with connect(entry) as (connection, _):
        session_id = await _new(connection, workspace)
        result = await _prompt(connection, session_id, "/plan on")
        assert result.field_meta["wairu.dev/plan"]["state"] == "drafting"
        assert not model.requests

    class PlanningEditor(EditorClient):
        async def read_text_file(self, session_id, path, **kwargs):
            saved = await super().read_text_file(session_id, path, **kwargs)
            return {"content": saved["content"] + "# Unsaved planning evidence\n"}

    reviewer = PlanningEditor(workspace)
    async with connect(reviewer) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        blocked = await _prompt(connection, session_id, "Attempt to write while planning.")
        assert blocked.field_meta["wairu.dev/plan"]["state"] == "drafting"
        assert "The edit must wait for plan review." in _messages(reviewer, "agent_message_chunk")
        result = await _prompt(connection, session_id, "Plan an update to the answer.")
        first = result.field_meta["wairu.dev/plan"]
        assert first["state"] == "review" and not reviewer.permissions
        assert reviewer.buffer_reads == [str(target)]
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    for response in (blocked, result):
        rejected = [
            event["body"] for event in journal.replay(str(workspace), "coding", response.field_meta["wairu.dev/turnId"])
            if event["kind"] == "attempt.settled" and event["body"].get("tool_round_rejected")
        ]
        [attempt] = rejected
        assert attempt["tool_rejection"] == {
            "reason": "rejected", "repair": True, "issue": {"code": "unadvertised_tool", "call": 1},
        }
        assert not attempt["calls"]
    plan = read_plan(journal, str(workspace), session_id)
    assert plan["markdown"] == DRAFT and plan["turn"] == result.field_meta["wairu.dev/turnId"]
    assert target.read_text() == "value = 1\n"
    assert not any((workspace / name).exists() for name in ("startup", "before-tool", "after-tool", "unauthorized"))
    assert not [event for event in journal.replay(str(workspace), "coding", plan["turn"])
                if event["kind"] == "effect.started"]

    reviser = EditorClient(workspace)
    async with connect(reviser) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        revise = f"/plan revise {first['revision']} {first['digest']} Verify the exact value"
        result = await _prompt(connection, session_id, revise)
        assert result.field_meta["wairu.dev/plan"]["state"] == "changes_requested"
        result = await _prompt(connection, session_id, "Revise the plan.")
        second = result.field_meta["wairu.dev/plan"]
        assert second["revision"] > first["revision"] and second["state"] == "review"
        await _prompt(connection, session_id, "/plan show")
        assert "+Verify the value is exactly 2." in _messages(reviser, "agent_message_chunk")
        with pytest.raises(acp.RequestError):
            await _prompt(connection, session_id, f"/plan accept {first['revision']} {first['digest']}")
        result = await _prompt(connection, session_id, f"/plan accept {second['revision']} {second['digest']}")
        assert result.field_meta["wairu.dev/plan"]["state"] == "accepted"
        assert len(primary) == 8 and not reviser.permissions and target.read_text() == "value = 1\n"

    implementer = EditorClient(workspace)
    async with connect(implementer) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        result = await _prompt(connection, session_id, "Implement the accepted plan.")
        assert result.stop_reason == "end_turn"
    assert [request.title for request in implementer.permissions] == ["patch_file"]
    assert target.read_text() == "value = 2\n" and len(primary) == 10


async def test_planning_checks_native_feedback_before_recording_a_turn(plan_host):
    workspace, connect, model, _, command, _ = plan_host
    config = Path(command[2])
    source = await asyncio.to_thread(config.read_text)
    await asyncio.to_thread(config.write_text, source.replace('tool_loop="coding"', 'tool_loop="coding"\ntool_role="off"'))
    client = EditorClient(workspace)
    async with connect(client) as (connection, _):
        session_id = await _new(connection, workspace)
        await _prompt(connection, session_id, "/plan on")
        with pytest.raises(acp.RequestError) as failure:
            await _prompt(connection, session_id, "Plan without native tool feedback.")
        assert "planning_unavailable" in failure.value.data["message"]
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    assert not journal.streams(str(workspace), "coding") and not model.requests
    assert read_plan(journal, str(workspace), session_id)["state"] == "drafting"

    await asyncio.to_thread(config.write_text, source)
    model.answer = lambda _body: "Planning is available."
    async with connect(EditorClient(workspace)) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session_id, cwd=str(workspace), mcp_servers=[])
        retried = await _prompt(connection, session_id, "Try the planning route again.")
        assert retried.field_meta["wairu.dev/plan"]["state"] == "drafting"
        assert retried.field_meta["wairu.dev/turnId"]
        answered = len(model.requests)
        left = await _prompt(connection, session_id, "/plan off")
        plan = left.field_meta["wairu.dev/plan"]
        assert plan["state"] == "inactive" and plan["discarded"]["state"] == "drafting"
        assert len(model.requests) == answered


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX terminal")
def test_review_an_existing_plan_from_an_avui_terminal(plan_host):
    pytest.importorskip("avui")
    from replacement_interactive import Peer

    workspace, _, model, transport, command, env = plan_host
    command = [
        *command, "run", "--engine", "lite", "--record-turns", "--session", "terminal-plan",
        "--tui-backend", "avui", "--provider", "deepseek", "--model", transport.MODEL,
    ]
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    criteria = [{"id": "compile", "description": "The updated file compiles.", "checks": ["syntax"]}]

    def answer(body):
        if transport.TITLE in json.dumps(body["messages"]) and not body.get("tools"):
            return "Terminal plan fixture"
        names = {row["function"]["name"] for row in body.get("tools", [])}
        if "submit_plan" not in names or "patch_file" in names:
            raise ValueError(f"Unexpected terminal planning catalog: {names}")
        if not transport.native_feedback(body["messages"], "terminal-draft"):
            return "terminal-draft", "submit_plan", {"markdown": DRAFT, "criteria": criteria}
        return "The terminal draft is ready."

    model.answer = answer
    terminal_env = {**env, "TERM": "xterm-256color"}
    with Peer(command, terminal_env, workspace, 45, workspace.parent / "plan-open.log") as terminal:
        terminal.terminal(b"Enter sends")
        terminal.send(b"/plan on\r")
        terminal.terminal(b"Plan mode is active")
        terminal.send(b"Plan the work.\r")
        terminal.terminal(b"The terminal draft is ready.")
        review = read_plan(journal, str(workspace), "terminal-plan")
        assert review["state"] == "review" and review["criteria"] == criteria
        terminal.send(b"/quit --after-turn\r")
        assert terminal.process.wait(timeout=12) == 0

    with Peer(command, terminal_env, workspace, 45, workspace.parent / "plan-reopen.log", screen=True) as terminal:
        terminal.terminal(b"Enter sends")
        terminal.send(b"/plan show\r")
        terminal.visible("Change answer.py and run its checks.", "Acceptance criteria", "checks syntax")
        terminal.send(f"/plan accept {review['revision']} {review['digest']}\r".encode())
        terminal.terminal(b"Plan accepted")
        terminal.send(b"/quit\r")
        assert terminal.process.wait(timeout=12) == 0
    accepted = read_plan(journal, str(workspace), "terminal-plan")
    assert accepted["digest"] == review["digest"] and accepted["state"] == "accepted"
    assert accepted["criteria"] == criteria


@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"])
def test_recorded_auto_reviews_and_executes_an_exact_plan(tmp_path, monkeypatch, launcher):
    from benchmarks import replacement
    from tests.integration.test_recorded_darwin import profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.darwin_dialogue import read_dialogue

    classic = launcher == "wairu"
    if not classic:
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "answer.py"
    target.write_text("value = 1\n")
    prompt = "Analyze the code and create a comprehensive report with recommendations."
    finding = "The existing answer value needs review."
    proposed = "The exact revision is ready."
    completed = "The approved answer was changed."
    phase = "open"
    started, release = Event(), Event()
    provider = Script()

    def hold():
        started.set()
        release.wait(30)

    def answer(body):
        messages = body["messages"]
        wire = json.dumps(messages)
        names = {item["function"]["name"] for item in body.get("tools", [])}
        if phase == "open":
            if "strategic planning agent" in wire:
                return hold if not started.is_set() else "1. Review the recorded conversation."
            return f"Final Answer: {finding}"
        if phase == "plan":
            assert {"submit_plan", "read_file_lines"} <= names
            assert not names & {"run_command", "patch_file", "write_file"}
            assert finding in wire
            if replacement.native_feedback(messages, "auto-plan"):
                return proposed
            return "auto-plan", "submit_plan", {"markdown": REVISED}
        assert "patch_file" in names and "submit_plan" not in names
        assert "Accepted plan revision" in wire and "Verify the value is exactly 2." in wire
        if feedback := replacement.native_feedback(messages, "auto-edit"):
            assert feedback[0] == ("call", "patch_file") and len(feedback) == 2
            assert target.read_text() == "value = 2\n"
            return completed
        return "auto-edit", "patch_file", FORGED

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("\n[wairu.interactive]\nnext_motion = false\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        parent = "auto-plan-fixture"
        flags = [str(Path(sys.executable).with_name(launcher)), "--config", str(profile), "run", "--session", parent,
                 "--engine", "auto", "--record-turns"]
        if classic:
            flags.append("--no-tui")
        ready = b"wairu [auto-plan-fixture]>" if classic else b"Enter sends"

        def terminal(name):
            return Peer(flags, env, workspace, 90, tmp_path / f"{name}.log", dimensions=(24, 80))

        def settle(host, response, engine):
            while time.monotonic() < host.deadline and host.process.poll() is None:
                rows = read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)
                if rows and rows[0]["response"] == response:
                    assert rows[0]["engine"] == engine
                    return rows[0]
                time.sleep(0.025)
            pytest.fail(f"The {engine} receipt for {response!r} did not settle")

        try:
            with terminal("pending-darwin") as peer:
                peer.terminal(ready)
                peer.send(f"{prompt}\r".encode())
                assert started.wait(25)
                peer.kill()
        finally:
            release.set()

        with terminal("plan") as peer:
            peer.terminal(ready)
            peer.send(b"/plan on\r")
            peer.terminal(b"Resume recorded turn")
            assert read_plan(journal, str(workspace), parent)["state"] == "inactive"
            assert len(provider.requests) == 1
            peer.send(b"/resume-turn --retry-provider-at 1\r")
            peer.terminal(finding.encode())
            settle(peer, finding, "darwin")
            requests = len(provider.requests)
            peer.send(b"/plan on\r")
            peer.terminal(b"Plan mode is active")
            peer.send(f"/context {prompt}\r".encode())
            peer.terminal("Auto preview · recorded Lite".encode())
            assert len(provider.requests) == requests
            phase = "plan"
            peer.send(f"{prompt}\r".encode())
            peer.terminal(proposed.encode())
            settle(peer, proposed, "lite")
            review = read_plan(journal, str(workspace), parent)
            assert review["state"] == "review" and target.read_text() == "value = 1\n"
            peer.kill()

        with terminal("execute") as peer:
            peer.terminal(ready)
            peer.send(b"/plan show\r")
            peer.terminal(b"Plan ready for review")
            peer.terminal(b"Verify the value is exactly 2.")
            requests = len(provider.requests)
            peer.send(f"/plan accept {review['revision']} {'0' * 64}\r".encode())
            peer.terminal(b"requires the current revision and digest")
            assert read_plan(journal, str(workspace), parent) == review
            peer.send(f"/plan accept {review['revision']} {review['digest']}".encode())
            if not classic:
                peer.send(b"\x1bv")
                peer.terminal(b"FAROL")
            peer.send(b"\r")
            peer.terminal(b"Plan accepted")
            assert len(provider.requests) == requests and target.read_text() == "value = 1\n"
            accepted = read_plan(journal, str(workspace), parent, execution=True)
            phase = "execute"
            peer.send(f"{prompt} Implement the accepted plan.\r".encode())
            peer.terminal(b"Approve patch_file?" if classic else b"/allow 1")
            if not classic:
                peer.send(b"\x1bv")
                peer.terminal(b"REVOADA")
            assert target.read_text() == "value = 1\n"
            peer.send(b"y\r" if classic else b"/allow 1\r")
            peer.terminal(completed.encode())
            settle(peer, completed, "lite")
            peer.send(f"/context {prompt}\r".encode())
            peer.terminal("Auto preview · recorded Darwin".encode())

        assert not provider.failures
        assert target.read_text() == "value = 2\n"
        [execution, draft] = journal.streams(str(workspace), "coding")
        assert draft["id"] == review["turn"]
        receipts = CodingReceipts(journal, str(workspace), execution["id"])
        receipts.load()
        assert receipts.status()["accepted_plan"] == accepted["execution"]


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX terminal")
@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"])
def test_leaving_a_plan_restores_auto_routing_in_either_terminal(tmp_path, monkeypatch, launcher):
    pytest.importorskip("avui")
    from benchmarks import replacement
    from tests.integration.test_recorded_darwin import profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.darwin_dialogue import read_dialogue

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "answer.py"
    target.write_text("value = 1\n")
    planning = "Plan an update to the current answer."
    proposed = "The plan draft is ready to review."
    prompt = "Analyze answer.py and create a comprehensive report with recommendations. Read its current value."
    final = "The current value remains 1."
    phase = "draft"
    provider = Script()

    def answer(body):
        messages = body["messages"]
        names = {tool["function"]["name"] for tool in body.get("tools", [])}
        wire = json.dumps(messages)
        assert "Accepted plan revision" not in wire
        if phase == "draft":
            assert "submit_plan" in names and "patch_file" not in names
            if replacement.native_feedback(messages, "draft"):
                return proposed
            return "draft", "submit_plan", {"markdown": DRAFT}
        assert "submit_plan" not in names
        if "strategic planning agent" in wire:
            return "1. Read answer.py and report its value."
        if "value = 1" in wire:
            return f"Final Answer: {final}"
        return "observe", "read_file_lines", {"path": target.name}

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("\n[wairu.interactive]\nnext_motion = false\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        parent = "discard-fixture"

        def terminal(name, log):
            flags = [str(Path(sys.executable).with_name(name)), "--config", str(profile), "run", "--session", parent,
                     "--engine", "auto", "--record-turns"]
            if name == "wairu":
                flags.append("--no-tui")
            return Peer(flags, env, workspace, 70, tmp_path / f"{log}.log", dimensions=(24, 80))

        markers = {"wairu": b"wairu [discard-fixture]>", "wairu-next": b"Enter sends"}
        initial = "wairu-next" if launcher == "wairu" else "wairu"
        with terminal(initial, "draft") as peer:
            peer.terminal(markers[initial])
            peer.send(b"/plan on\r")
            peer.terminal(b"Plan mode is active")
            peer.send(f"{planning}\r".encode())
            peer.terminal(proposed.encode())
            peer.send(b"/quit --after-turn\r")
            assert peer.process.wait(timeout=20) == 0

        review = read_plan(journal, str(workspace), parent)
        assert review["state"] == "review" and target.read_text() == "value = 1\n"
        with terminal(launcher, "discard") as peer:
            peer.terminal(markers[launcher])
            calls = len(provider.requests)
            peer.send(b"/plan off")
            if launcher == "wairu-next":
                peer.send(b"\x1bv")
                peer.terminal(b"FAROL")
            peer.send(b"\r")
            peer.terminal(b"Planning is off")
            peer.terminal(f"Discarded plan revision {review['revision']}".encode())
            peer.send(f"/plan accept {review['revision']} {review['digest']}\r".encode())
            peer.terminal(b"requires the current revision and digest")
            assert len(provider.requests) == calls
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=20) == 0

        with terminal(initial, "ordinary") as peer:
            peer.terminal(markers[initial])
            peer.send(b"/plan show\r")
            peer.terminal(b"Planning is off")
            peer.terminal(f"Discarded plan revision {review['revision']}".encode())
            phase = "work"
            peer.send(f"{prompt}\r".encode())
            peer.terminal(b"The current value remains")
            peer.send(b"/quit --after-turn\r")
            assert peer.process.wait(timeout=20) == 0

        assert not provider.failures and target.read_text() == "value = 1\n"
        rows = read_dialogue(journal, str(workspace), parent, limit=3, lite_session=parent)
        assert [(row["engine"], row["response"]) for row in rows] == [("darwin", final), ("lite", proposed)]
        state = read_plan(journal, str(workspace), parent, execution=True)
        assert state["state"] == "inactive" and state["execution"] is None
        assert state["discarded"]["digest"] == review["digest"]
