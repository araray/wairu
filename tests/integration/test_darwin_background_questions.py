"""Deliver a background answer to its original Darwin engine and route."""

import asyncio
import json
import os
import sqlite3
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from benchmarks import replacement
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.host.client import connect_host
from wairu.host.protocol import HostError
from wairu.sessions.journal import JournalWriter, SessionJournal

_QUESTION = {"questions": [{"id": "region", "question": "Which region should the parcel use?",
                             "choices": [{"id": "north", "label": "North"}, {"id": "south", "label": "South"}]}]}
_ANSWER = {"answers": [{"id": "region", "answer": {"choice_id": "north"}}]}
_ORIGIN = "The work continued while the answer window was open."
_FOLLOWUP = "The follow-up used the operator's northern route."
_RECALL = "Which region did I choose, according to this session?"


def _provider():
    provider = Script()
    pending_seen, followup_seen = [], []

    def answer(body):
        messages = json.dumps(body["messages"])
        assert body["model"] == replacement.MODEL
        if _RECALL in messages:
            if "strategic planning agent" in messages:
                return "1. Check the recorded conversation.\n2. Report the chosen region."
            assert "Background answer" in messages and "North" in messages
            return "Final Answer: The saved choice was North."
        if "Operator's answer to a background question" in messages:
            assert "region" in messages and "north" in messages
            followup_seen.append(True)
            if "strategic planning agent" in messages:
                return "1. Use the operator's answer.\n2. Report the selected route."
            return f"Final Answer: {_FOLLOWUP}"
        if "strategic planning agent" in messages:
            return "1. Ask for the region in the background.\n2. Continue preparing the parcel."
        if not pending_seen and "Executed ask_user_in_background" not in messages:
            assert any(tool["function"]["name"] == "ask_user_in_background" for tool in body["tools"])
            return "region-ask", "ask_user_in_background", _QUESTION
        assert "answer_deadline_ms" in messages and "pending" in messages
        pending_seen.append(True)
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.5"
        return f"Final Answer: {_ORIGIN}"

    provider.answer = answer
    return provider, pending_seen, followup_seen


def _profile(tmp_path, endpoint, *, shared):
    env, profile = profile_for(tmp_path, endpoint)
    if "PYTHONPATH" in os.environ:
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
    profile.write_text(profile.read_text() + "repl_record_turns = true\nrepl_background_questions = true\n"
                       + ("repl_share_questions = true\n" if shared else ""))
    return env, profile


@pytest.mark.parametrize(("mixed", "automatic"), [
    (False, False), (True, False), (True, True),
], ids=["source", "conversation", "conversation-auto"])
def test_avui_reopens_offline_background_answer_on_the_original_route(tmp_path, monkeypatch, mixed, automatic):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "project"
    workspace.mkdir()
    sock = tmp_path / "host.sock"
    launcher = str(Path(sys.executable).with_name("wairu"))
    provider, pending_seen, followup_seen = _provider()

    def submit_attached(env, origin, token):
        args = [launcher, "turn", "attach", origin, "--socket", str(sock)]
        if mixed:
            args += ["--conversation", "--include-darwin"]
        with Peer(args, env, workspace, 80, tmp_path / "attached.log") as viewer:
            viewer.terminal(b"/questions")
            viewer.send(b"/questions\r")
            viewer.terminal(b"Page 1")
            viewer.send(f"/question {token}\r".encode())
            viewer.terminal(b"Question 1 of 1")
            viewer.send(f"/choose {token} region north\r".encode())
            viewer.terminal(b"Draft answer saved")
            viewer.send(f"/submit {token}\r".encode())
            viewer.terminal(b"answer queued")

    async def submit(host, origin, env):
        async with ready_socket(host, sock, workspace) as client:
            page = await client.background_question_page(origin)
            [question] = page["questions"]
            identity = (origin, question["question_id"])
            assert page["foreground"] is None and question["state"] == "open"
            reviewed = await client.read_background_question(*identity)
            assert reviewed["at"] == question["at"] and reviewed["state"] == "open"
            assert reviewed["questions"][0]["id"] == "region"
            command = uuid4().hex
            with pytest.raises(HostError) as stale:
                await client.answer_background_question(*identity, command, at=question["at"] - 1, answer=_ANSWER)
            assert stale.value.error["code"] == "conflict"
            await asyncio.to_thread(submit_attached, env, origin, question["question_id"][:12])
            receipt = await client.read_background_question(*identity)
            assert receipt["state"] == "queued" and not followup_seen
            assert await client.answer_background_question(*identity, receipt["command_id"], at=question["at"], answer=_ANSWER) == receipt
            assert not (await client.background_question_page(origin))["questions"]
            return identity, receipt

    async def check_receipt(host, identity, receipt, state):
        async with ready_socket(host, sock, workspace) as client:
            assert await client.read_background_question(*identity) == {**receipt, "state": state}

    with replacement.serve(provider) as endpoint:
        env, profile = _profile(tmp_path, endpoint, shared=True)
        options = [launcher, "--config", str(profile), "run", "--engine", "darwin", "--tui-backend", "avui",
                   "--session", "background-owner"]
        delivery_options = options.copy()
        if automatic:
            delivery_options[delivery_options.index("--engine") + 1] = "auto"
            delivery_options.append("--record-turns")
        with Peer(options, env, workspace, 120, tmp_path / "origin.log") as owner:
            owner.terminal(b"Enter sends")
            owner.send(b"Ask for the route in the background and prepare the parcel.\r")
            owner.terminal(_ORIGIN.encode())
            [origin] = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
            assert pending_seen and not followup_seen and not provider.failures
            owner.kill()
        with local_host(workspace, env["HOME"], sock, command=(launcher, "host"), env=env) as host:
            identity, receipt = asyncio.run(submit(host, origin["id"], env))
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            wrong_engine = JournalWriter(journal, str(workspace), "background-owner", "coding", receipt["followup_turn_id"])
            with pytest.raises(sqlite3.IntegrityError, match="original engine"):
                asyncio.run(wrong_engine.record("wrong-engine", "turn.opened", {}))
            original_profile = profile.read_text()
            profile.write_text(original_profile + "tool_argument_feedback = false\n")
            with Peer(delivery_options, env, workspace, 90, tmp_path / "changed-profile.log") as owner:
                owner.terminal(b"Restore the original Darwin model")
                asyncio.run(check_receipt(host, identity, receipt, "queued"))
                assert not followup_seen
            profile.write_text(original_profile)
            with Peer([*delivery_options, "--model", "deliberately-different-model"], env, workspace, 120,
                      tmp_path / "reopened.log") as owner:
                owner.terminal(b"Background answer")
                owner.terminal(_FOLLOWUP.encode())
                asyncio.run(check_receipt(host, identity, receipt, "admitted"))
                turns = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
                assert {row["id"] for row in turns} == {origin["id"], receipt["followup_turn_id"]}
            with Peer(options, env, workspace, 120, tmp_path / "recalled.log") as owner:
                owner.terminal(b"Enter sends")
                owner.send(_RECALL.encode() + b"\r")
                owner.terminal(b"The saved choice was North.")
        assert len(followup_seen) == 2 and not provider.failures


async def test_acp_darwin_queues_a_private_window_and_resumes_its_answer(tmp_path):
    acp = pytest.importorskip("acp")
    from tests.integration.test_acp_recorded import EditorClient, _initialize, _prompt
    from wairu.host.acp_questions import background_address

    workspace = tmp_path / "project"
    workspace.mkdir()
    launcher = str(Path(sys.executable).with_name("wairu"))
    provider, pending_seen, followup_seen = _provider()

    with replacement.serve(provider) as endpoint:
        env, profile = _profile(tmp_path, endpoint, shared=False)
        command = (launcher, "--config", str(profile), "acp", "--engine", "darwin")

        def launch(editor):
            return acp.spawn_agent_process(editor, *command, cwd=workspace, env=env, use_unstable_protocol=True)

        editor = EditorClient(workspace)
        async with launch(editor) as (connection, _):
            await _initialize(connection)
            session = (await connection.new_session(cwd=str(workspace), mcp_servers=[])).session_id
            origin = await _prompt(connection, session, "Ask for the route in the background and prepare the parcel.", timeout=90)
            assert origin.stop_reason == "end_turn" and pending_seen and not followup_seen
            origin_id = origin.field_meta["wairu.dev/turnId"]
            page = await _prompt(connection, session, "/questions", timeout=30)
            [offer] = page.field_meta["wairu.dev/backgroundQuestions"]["questions"]
            assert offer["turn_id"] == origin_id and offer["state"] == "open"

        async with connect_host(workspace, command=(launcher, "host"), env=env, read_only=False) as companion:
            page = await companion.background_question_page(origin_id, conversation=True)
            assert not page["questions"] and page["through"] == 0
            with pytest.raises(HostError) as private:
                await companion.read_background_question(origin_id, offer["question_id"])
            assert private.value.error["code"] == "not_found"

        editor = EditorClient(workspace)
        async with launch(editor) as (connection, _):
            await _initialize(connection)
            await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
            address = background_address(offer)
            await _prompt(connection, session, f"/question {address}", timeout=30)
            response = await _prompt(connection, session, f"/answer {address} {json.dumps(_ANSWER)}", timeout=30)
            receipt = response.field_meta["wairu.dev/questionCommand"]
            assert receipt["state"] == "queued" and not followup_seen
            response = await _prompt(connection, session, "/resume", timeout=90)
            assert response.field_meta["wairu.dev/turnId"] == receipt["followup_turn_id"]
            response = await _prompt(connection, session, f"/answer {address} {json.dumps(_ANSWER)}", timeout=30)
            assert response.field_meta["wairu.dev/questionCommand"] == {**receipt, "state": "admitted"}
        assert len(followup_seen) == 2 and not provider.failures
