"""Verify recorded follow-ups through the actual terminal and request transport."""

import json
import os
import re
import shlex
import sys
import time
from pathlib import Path
from select import select
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.darwin_dialogue import read_dialogue
from wairu.sessions.journal import SessionJournal

DIALOGUE_TERMINAL_TIMEOUT = 100


@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"])
def test_recorded_auto_recovers_the_selected_engine_and_keeps_the_queue(tmp_path, monkeypatch, launcher):
    classic = launcher == "wairu"
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "sales.csv"
    source.write_text("quarter,units\nQ4,19\n")
    warmup = "Hello"
    warm_answer = "Ready to review the sales fixture."
    complex_prompt = "Analyze the sales data and create a comprehensive report with visualizations. First read sales.csv."
    review = "The saved sales report found 19 units."
    guidance = "Use exact quantities when reporting sales."
    (workspace / "AGENTS.md").write_text(guidance + "\n")
    queued_prompt = "Read the sales note."
    queued_answer = "The report confirms nineteen units."
    provider = Script()
    started, release = Event(), Event()
    phase = "hello"

    def hold_plan():
        started.set()
        release.wait(40)

    def answer(body):
        context = json.dumps(body["messages"])
        if phase == "hello":
            assert warmup in context and "strategic planning agent" not in context
            return warm_answer
        if phase == "review":
            assert complex_prompt in context and warm_answer in context and guidance in context
            if "strategic planning agent" in context:
                if not started.is_set():
                    return hold_plan
                return "1. Read sales.csv."
            if "Q4,19" in context:
                return f"Final Answer: {review}"
            return "sales-evidence", "read_file_lines", {"path": source.name, "limit": 2}
        assert queued_prompt in context and review in context and "strategic planning agent" not in context
        return queued_answer

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("[wairu.project]\nscoped_instructions = true\n[wairu.interactive]\nnext_motion = false\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        parent = "auto-fixture"
        entry = str(Path(sys.executable).with_name(launcher))
        flags = [entry, "--config", str(profile), "run"]
        if classic:
            flags += ["--no-tui", "--record-turns"]
        ready = b"wairu [auto-fixture]>" if classic else b"Enter sends"

        auto_markers = (b"Active engine: auto", b"Active engine:\x1b[0m auto")

        def inspect(peer, command, *markers, text_terminal=classic):
            peer.send(f"{command}\r".encode())
            if text_terminal:
                peer.terminal(*markers)
            elif peer.terminal(*markers, "Command kept · Enter runs it".encode()) not in markers:
                peer.send(b"\r")
                peer.terminal(*markers)

        def settled(peer, response, engine):
            while time.monotonic() < peer.deadline and peer.process.poll() is None:
                rows = read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)
                if rows and rows[0]["response"] == response:
                    assert rows[0]["engine"] == engine
                    return
                time.sleep(0.025)
            pytest.fail(f"The {engine} receipt did not settle.")

        try:
            engine = "lite" if classic else "auto"
            with Peer([*flags, "--session", parent, "--engine", engine], env, workspace, DIALOGUE_TERMINAL_TIMEOUT,
                      tmp_path / "auto.log", dimensions=(24, 80)) as peer:
                peer.terminal(ready)
                if classic:
                    peer.send(b"/engine auto\r")
                    peer.terminal(b"Engine switched to 'auto'.")
                peer.send(f"/context {warmup}\r".encode())
                peer.terminal("Auto preview · recorded Lite".encode())
                peer.terminal(b"Initial Lite request.")
                assert not provider.requests and not journal.path.exists()
                peer.send(f"{warmup}\r".encode())
                peer.terminal(warm_answer.encode())
                settled(peer, warm_answer, "lite")
                peer.send(f"/context --track {complex_prompt}\r".encode())
                peer.terminal(b"Tracking is available for recorded Lite drafts.")
                peer.send(f"/context {complex_prompt}\r".encode())
                peer.terminal("Auto preview · recorded Darwin".encode())
                peer.terminal(b"Opening text")
                peer.terminal(b"1 exchange")
                peer.terminal(b"tool schemas at send time.")
                peer.send(f"/context --text {complex_prompt}\r".encode())
                peer.terminal(b"reporting sales.")
                peer.terminal(b"Bound dialogue")
                peer.terminal(b"fixture.")
                assert len(provider.requests) == 1 and not journal.streams(str(workspace), "darwin-interactive")
                phase = "review"
                peer.send(f"{complex_prompt}\r".encode())
                assert started.wait(25), "The complex turn did not reach a Darwin plan"
                if not classic:
                    peer.send(b"/context\r")
                    peer.terminal(b"Context recovery")
                    peer.terminal(b"Request #1 is awaiting a verified model result.")
                    assert len(provider.requests) == 2
                peer.kill()
        finally:
            release.set()

        assert len(provider.requests) == 2
        saved = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
        [pending] = [row for row in saved if row.get("engine") == "darwin"]
        reopen = ["--resume", parent] if classic else ["--resume-turn", pending["id"]]
        with Peer([*flags, *reopen, "--engine", "auto"], env, workspace, DIALOGUE_TERMINAL_TIMEOUT,
                  tmp_path / "resume.log", dimensions=(24, 80)) as peer:
            peer.terminal(ready)
            inspect(peer, "/engine", *auto_markers)
            inspect(peer, "/usage last", "Darwin · recorded turn".encode())
            peer.terminal(pending["id"].encode())
            inspect(peer, "/status", b"awaiting a verified result")
            peer.terminal(b"Inspected turn")
            peer.terminal("Darwin · pending".encode())
            assert len(provider.requests) == 2
            peer.send(b"/resume-turn\r")
            peer.terminal(b"Darwin model attempt 1 is unconfirmed")
            assert len(provider.requests) == 2
            peer.send(b"/resume-turn --retry-provider-at 1\r")
            peer.terminal(review.encode())
            settled(peer, review, "darwin")
            prior_calls = len(provider.requests)
            inspect(peer, "/context", b"Context recovery")
            peer.terminal(f"Turn {pending['id']}".encode())
            peer.terminal(b"Measured input")
            inspect(peer, "/usage last --attempts --limit 1", b"Older attempts")
            peer.terminal(b"/usage turn ")
            assert len(provider.requests) == prior_calls
            phase = "queue"
            peer.send(f"/queue add {queued_prompt}\r".encode())
            if not classic and peer.terminal(b"Follow-ups", "Command kept · Enter runs it".encode()) != b"Follow-ups":
                peer.send(b"\r")
            peer.terminal(queued_answer.encode())
            settled(peer, queued_answer, "lite")
            prior_calls = len(provider.requests)
            inspect(peer, "/context", "Last context · Lite".encode())
            peer.terminal(b"Saved context")
            inspect(peer, "/usage last", b"Last recorded turn")
            inspect(peer, "/engine", *auto_markers)
            assert len(provider.requests) == prior_calls
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=12) == 0

        other = "wairu-next" if classic else "wairu"
        command = [str(Path(sys.executable).with_name(other)), "--config", str(profile), "run", "--continue",
                   "--engine", "auto"]
        continued = b"wairu [auto-fixture]>" if other == "wairu" else b"Enter sends"
        if other == "wairu":
            command.append("--no-tui")
        with Peer(command, env, workspace, DIALOGUE_TERMINAL_TIMEOUT,
                  tmp_path / "continue.log", dimensions=(24, 80), screen=other == "wairu-next") as peer:
            peer.terminal(continued)
            inspect(peer, "/engine", *auto_markers, text_terminal=other == "wairu")
            peer.send(f"/resume {parent}\r".encode())
            peer.terminal(b"Reopening recorded turn")
            if peer.screen is not None:
                peer.visible(queued_answer, "Enter sends")
            else:
                peer.terminal(continued)
            inspect(peer, "/engine", *auto_markers, text_terminal=other == "wairu")
            assert len(provider.requests) == prior_calls
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=12) == 0

        assert not provider.failures
        assert provider.requests[1] == provider.requests[2]
        rows = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
        assert [row.get("engine", "lite") for row in rows] == ["lite", "darwin", "lite"]
        assert rows[1]["id"] == pending["id"]


@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"])
def test_engine_switch_keeps_recorded_dialogue_and_native_tools(tmp_path, monkeypatch, launcher):
    from wairu.sessions.dialogue_file_reads import find_dialogue_file_reads, lookup_file_reads
    from wairu.sessions.dialogue_lookup import DialogueLookupPolicy

    if launcher == "wairu-next":
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = workspace / "handoff's café.txt"
    detail = "Handoff notes propose using elder timber."
    batch = launcher == "wairu-next"
    extra = ["Wider history sample. " * 20, "Another numbered line. " * 19, "文" * 300]
    source.write_text("\n".join([detail, *extra]) + "\n", encoding="utf-8")
    blocked = workspace / "private-note.txt"
    secret = "HISTORICAL-FIXTURE-ONLY-901"
    blocked.write_text(secret + "\n")
    foundation = workspace / "foundation.txt"
    original = "FOUNDATION-CODE-042"
    foundation.write_text(original + "\n")
    decoy = workspace / "another-foundation.txt"
    decoy.write_text("Another foundation note.\n")
    first_prompt = "Establish the handoff note location."
    first_answer = f"The working notes are in {source.name}."
    review_prompt = "Read the working notes and report the proposed material."
    review_answer = "The notes propose elder timber."
    last_prompt = "Confirm the material from the review."
    last_answer = "The reviewed material is elder timber."
    phase = "first"
    switches = {"review": [], "last": []}
    provider = Script()

    def answer(body):
        context = json.dumps(body["messages"], ensure_ascii=False)
        if phase == "first":
            assert first_prompt in context
            if original not in context:
                if batch:
                    return "read-foundation", "read_file_ranges", {"ranges": [
                        {"path": decoy.name, "limit": 1}, {"path": foundation.name, "limit": 1},
                    ]}
                return "read-foundation", "read_file_lines", {"path": foundation.name, "limit": 1}
            return first_answer
        if phase == "review":
            assert review_prompt in context and first_answer in context
            if "strategic planning agent" in context:
                return "1. Recall the established foundation reference.\n2. Read the working notes.\n3. Report the material."
            if "You are a reflective AI agent" in context and detail not in context:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.6"
            if original not in context:
                return recall(body, context, foundation.name, "review")
            if detail in context:
                return f"Final Answer: {review_answer}"
            if batch:
                return "read-handoff", "read_file_ranges", {"ranges": [
                    {"path": blocked.name, "limit": 1}, {"path": source.name, "limit": 1},
                ]}
            assert any(tool["function"]["name"] == "read_file_lines" for tool in body["tools"])
            return "read-handoff", "read_file_lines", {"path": source.name, "limit": 4}
        assert last_prompt in context and review_answer in context
        assert "strategic planning agent" not in context
        assert secret not in context
        if detail not in context:
            return recall(body, context, source.name, "last")
        assert json.dumps(replacement.native_feedback(body["messages"], "open-last")).count(detail) == 1
        return last_answer

    def recall(body, context, path, stage):
        schema = next(tool["function"] for tool in body["tools"] if tool["function"]["name"] == "recall_conversation")
        assert "path" in schema["parameters"]["properties"]["file_reads"]["properties"]
        assert "REPLACED_SOURCE" not in context
        if not switches[stage]:
            switches[stage].append("find")
            return f"find-{stage}", "recall_conversation", {"file_reads": {"path": path, "line": 1}}
        assert switches[stage] == ["find"], context[-2000:]
        if stage == "last":
            _, reply = replacement.native_feedback(body["messages"], "find-last")
            assert reply[0] == "reply" and not reply[2]
            [match] = json.loads(reply[1])["matches"]
            [extent] = match["ranges"]
            assert extent["path"] == path and extent["saved_first_line"] == 1 and match["historical"]
            turn, selection = match["turn_id"], {"receipt": match["receipt"]}
            if extent["batch_index"] is not None:
                assert batch and extent["batch_index"] == 2
                selection["batch_index"] = extent["batch_index"]
        else:
            match = re.search(
                r"'matches': \[\{'turn_id': '([a-f0-9]{32})', 'engine': 'lite', 'historical': True, "
                r"'closing_sequence': [0-9]+, 'receipt': ([0-9]+)", context,
            )
            assert match and f"'path': '{path}'" in context, context[-2200:]
            turn, receipt = match.groups()
            selection = {"receipt": int(receipt)}
            if batch:
                assert "'batch_index': 2" in context and decoy.name not in context
                selection["batch_index"] = 2
        switches[stage].append("open")
        return f"open-{stage}", "recall_conversation", {"turn_id": turn, "file_reads": selection}

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        with profile.open("a") as configured:
            configured.write("repl_read_observation_bytes = 4096\n")
            if batch:
                configured.write("\n[wairu.plugins.files]\nbatch_reads = true\n")
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        entry = Path(sys.executable).with_name(launcher)
        parent = "mixed-engine"
        flags = [str(entry), "--config", str(profile), "run", "--session", parent]
        classic = launcher == "wairu"
        if classic:
            flags += ["--no-tui", "--record-turns"]

        with Peer(flags, env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "mixed.log", dimensions=(24, 80)) as peer:
            peer.terminal(b"wairu [mixed-engine]>" if classic else b"Enter sends")

            def switch(engine):
                peer.send(f"/engine {engine}\r".encode())
                changed = f"Engine switched to '{engine}'.".encode()
                if peer.terminal(changed, "Command kept · Enter runs it".encode()) != changed:
                    peer.send(b"\r")
                    peer.terminal(changed)

            def exchange(prompt, reply, engine):
                peer.send(f"{prompt}\r".encode())
                outcome = peer.terminal(reply.encode(), b"Provider connection failed", b"Provider rejected the request")
                assert outcome == reply.encode(), provider.failures
                while time.monotonic() < peer.deadline and peer.process.poll() is None:
                    rows = read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)
                    if rows and rows[0]["response"] == reply:
                        assert rows[0]["engine"] == engine
                        return rows[0]["turn_id"]
                    time.sleep(0.025)
                pytest.fail(f"The {engine} turn did not settle after the switch")

            first_turn = exchange(first_prompt, first_answer, "lite")
            foundation.write_text("REPLACED_SOURCE\n")
            switch("darwin")
            phase = "review"
            review_turn = exchange(review_prompt, review_answer, "darwin")
            source.write_text("REPLACED_SOURCE\n")
            switch("lite")
            phase = "last"
            final_turn = exchange(last_prompt, last_answer, "lite")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        assert not provider.failures
        assert source.read_text() == "REPLACED_SOURCE\n"
        assert switches == {"review": ["find", "open"], "last": ["find", "open"]}
        rows = read_dialogue(journal, str(workspace), parent, limit=3, lite_session=parent)
        assert [row["response"] for row in rows] == [last_answer, review_answer, first_answer]
        lookup_scope = {"lite_session": parent, "client": None, "policy": DialogueLookupPolicy(bytes=1024)}

        def find(selection, *, allowed=lambda *_: True):
            return find_dialogue_file_reads(
                journal, str(workspace), parent, selection, before_turn=final_turn, allowed=allowed,
                **{**lookup_scope, "policy": DialogueLookupPolicy(candidates=1, limit=1, bytes=1024)},
            )

        skipped = find({"path": foundation.name})
        assert skipped["matches"] == [] and skipped["next_before_turn"] == review_turn
        older = find({"path": foundation.name, "line": 1, "before_turn": skipped["next_before_turn"]})
        [earlier] = older["matches"]
        assert earlier["turn_id"] == first_turn and earlier["engine"] == "lite"
        assert earlier["ranges"][0]["batch_index"] == (2 if batch else None)
        assert older["next_before_turn"] is None
        assert not find({"path": foundation.name, "line": 2, "before_turn": review_turn})["matches"]
        assert find({"path": source.name}, allowed=lambda *_: False)["scanned"] == 0
        with pytest.raises(ValueError, match="earlier cursor"):
            find({"path": foundation.name, "before_turn": final_turn})
        if batch:
            monkeypatch.setenv("LOOKUP_FIXTURE_TOKEN", secret)
            assert find({"path": blocked.name})["matches"] == []
            saved = lookup_file_reads(journal, str(workspace), parent, review_turn, {}, before_turn=final_turn,
                                      allowed=lambda *_: True, **lookup_scope)
            [read] = saved["reads"]
            assert [(row["batch_index"], row["path"]) for row in read["ranges"]] == [(2, source.name)]
            with pytest.raises(ValueError, match="No accessible numbered file range"):
                lookup_file_reads(journal, str(workspace), parent, review_turn,
                                  {"receipt": read["receipt"], "batch_index": 1}, before_turn=final_turn,
                                  allowed=lambda *_: True, **lookup_scope)
        else:
            denied = lookup_file_reads(journal, str(workspace), parent, review_turn, {}, before_turn=final_turn,
                                       allowed=lambda *_: False, **lookup_scope)
            assert denied["reads"] == []
            with pytest.raises(ValueError, match="settled exchange"):
                lookup_file_reads(journal, str(workspace), parent, review_turn, {}, before_turn=first_turn,
                                  allowed=lambda *_: True, **lookup_scope)

            def reopen(selection):
                return lookup_file_reads(journal, str(workspace), parent, review_turn, selection,
                                         before_turn=final_turn, allowed=lambda *_: True, **lookup_scope)

            [read] = reopen({})["reads"]
            selection = {"receipt": read["receipt"]}
            start = reopen(selection)
            assert start["lines"] == [f"1|{detail}", f"2|{extra[0]}"] and start["next_line"] == 3
            end = reopen({**selection, "line": start["next_line"]})
            assert end["lines"] == [f"3|{extra[1]}"] and end["next_line"] == 4
            assert reopen({**selection, "line": 4})["status"] == "line_too_large"
        turns = json.loads(invoke(workspace, env, profile, "turn", "list").stdout)
        assert [row.get("engine", "lite") for row in turns[:3]] == ["lite", "darwin", "lite"]


def test_companion_follows_a_mixed_conversation_through_host_replacement(tmp_path, monkeypatch):
    import asyncio

    pytest.importorskip("avui")
    from tests.integration.test_companion_socket import local_host, ready_socket
    from wairu.sessions.response_schema import ResponseSchema

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    socket_path = tmp_path / "host.sock"
    entry = str(Path(sys.executable).with_name("wairu"))
    schema = ResponseSchema({"type": "object", "properties": {"finding": {"type": "string"}}, "required": ["finding"]})
    schema_file = workspace / "answer.schema.json"
    schema_file.write_text(schema.text)
    value = {"finding": "The Darwin finding is cobalt."}
    first_answer = "The first Lite handoff is settled."
    last_answer = "The next Lite handoff is settled."
    provider = Script()

    def answer(body):
        context = json.dumps(body["messages"])
        if "Record the next Lite handoff." in context:
            return last_answer
        if "Report the typed finding." not in context:
            assert "Record the first Lite handoff." in context
            return first_answer
        if "strategic planning agent" in context:
            return "1. Record the typed finding."
        return f"Final Answer: {json.dumps(value)}"

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        profile.write_text(profile.read_text() + "repl_record_turns = true\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        workspace_id, parent = str(workspace), "mixed-companion-owner"
        owner_flags = [entry, "--config", str(profile), "run", "--tui-backend", "avui", "--session", parent]

        def settle(engine, prompt, visible, flag, *flags):
            with Peer([*owner_flags, "--engine", engine, *flags], env, workspace, 90, tmp_path / f"{flag}.log") as owner:
                owner.terminal(b"Enter sends")
                owner.send(prompt.encode() + b"\r")
                owner.terminal(visible.encode())
                while time.monotonic() < owner.deadline and owner.process.poll() is None:
                    rows = read_dialogue(journal, workspace_id, parent, limit=1, lite_session=parent)
                    if rows and rows[0]["prompt"] == prompt and visible in rows[0]["response"]:
                        break
                    time.sleep(0.025)
                else:
                    pytest.fail(f"The {flag} reply did not settle")
                owner.send(b"/quit\r")
                assert owner.process.wait(timeout=15) == 0
                return rows[0]

        first = settle("lite", "Record the first Lite handoff.", first_answer, "first", "--record-turns")
        anchor = first["turn_id"]

        async def inspect(listener, selected, *, before=None):
            async with ready_socket(listener, socket_path, workspace) as client:
                mixed = await client.transcript_window(selected, conversation=True, include_darwin=True)
                rows = [row async for page in client.conversation_pages(
                    selected, include_darwin=True, limit=3, through_position=mixed["through"],
                ) for row in page["records"]]
                lite = [row async for page in client.conversation_pages(anchor) for row in page["records"]]
                if before is not None:
                    earlier = [row async for page in client.conversation_pages(
                        selected, include_darwin=True, through_position=before,
                    ) for row in page["records"]]
                    assert earlier == [row for row in rows if row["position"] <= before]
                if selected != anchor:
                    [match] = [row for row in rows if row["turn_id"] == selected and row["kind"] == "turn.closed"]
                    result = await client.read_structured_response(selected, match["position"], conversation=True,
                                                                   include_darwin=True, expected_schema_sha256=schema.digest)
                    assert result["structured_response"] == value
                    _, raw = await client.transcript_text_range(selected, match["position"], conversation=True,
                                                                include_darwin=True, expected=match)
                    assert json.loads(raw) == value
                return mixed["through"], rows, lite

        attach = [entry, "turn", "attach", anchor, "--socket", str(socket_path), "--conversation", "--include-darwin"]
        viewer_log = tmp_path / "companion.log"
        with local_host(workspace, env["HOME"], socket_path, command=(entry, "host"), env=env) as host:
            before, _, bookmarks = asyncio.run(inspect(host, anchor))
            with Peer(attach, env, workspace, 150, viewer_log) as viewer:
                viewer.terminal(b"Mixed transcript connected")
                if first_answer.encode() not in viewer_log.read_bytes():
                    viewer.terminal(first_answer.encode())
                middle = settle("darwin", "Report the typed finding.", value["finding"], "middle",
                                "--response-schema", str(schema_file))
                viewer.terminal(value["finding"].encode())
                pinned, prefix, unchanged = asyncio.run(inspect(host, middle["turn_id"], before=before))
                assert unchanged == bookmarks
                host.kill()
                host.wait(timeout=10)
                viewer.terminal(b"Shared host unavailable")
                with local_host(workspace, env["HOME"], socket_path, command=(entry, "host"), env=env) as restarted:
                    viewer.terminal(b"Mixed transcript connected")
                    settle("lite", "Record the next Lite handoff.", last_answer, "last", "--record-turns")
                    viewer.terminal(last_answer.encode())
                    _, rows, lite = asyncio.run(inspect(restarted, middle["turn_id"], before=pinned))
                    assert rows[:len(prefix)] == prefix and lite[:len(bookmarks)] == bookmarks
                    assert [row["text"] for row in rows if row["kind"] == "turn.closed"] == [
                        first_answer, prefix[-1]["text"], last_answer,
                    ]
                    position = prefix[-1]["position"]
                    exported = invoke(workspace, env, profile, "turn", "text", middle["turn_id"], str(position),
                                      "--conversation", "--include-darwin")
                    assert exported.returncode == 0 and json.loads(exported.stdout) == value
                    viewer.send(f"/text {position}\r".encode())
                    viewer.terminal(f"position {position}".encode())
                    viewer.terminal(value["finding"].encode())
                    viewer.send(b"\x1b")
                    viewer.terminal(b"/text POSITION")
                    viewer.send(b"/allow 1\r")
                    viewer.terminal(b"No pending approval at position 1.")
                    _, checked, _ = asyncio.run(inspect(restarted, middle["turn_id"]))
                    assert checked == rows
                    viewer.send(b"\x11")
                    assert viewer.process.wait(timeout=15) == 0
        assert not provider.failures


@pytest.mark.parametrize("mode", ["live", "resume", "disabled"])
def test_recorded_swarm_fork_includes_the_parent_darwin_dialogue(tmp_path, monkeypatch, mode):
    pytest.importorskip("avui")
    from wairu.sessions.swarm_receipts import read_swarm

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    native_prompt, native_reply = "Record the native decision.", "The input stays in the native Lite history."
    darwin_prompt, darwin_reply = "Choose the transfer code.", "The transfer code is JUNIPER-534."
    launch, assignment = "Delegate the handoff review.", "Audit the saved transfer decision."
    final = "The worker reviewed the pinned context."
    provider = Script()
    observations = []

    def answer(body):
        messages = body["messages"]
        text = json.dumps(messages)
        current = messages[-1]["content"]
        if "strategic planning agent" in text:
            return "1. Select the transfer code."
        if assignment in current and launch not in text:
            observations.append((darwin_reply in text, native_reply in text, darwin_reply in messages[0]["content"]))
            return "Transfer context reviewed. GOAL_COMPLETE"
        if current == native_prompt:
            return native_reply
        if launch in text:
            assert darwin_reply in text
            if any(message["role"] == "tool" and message.get("tool_call_id") == "audit-fork" for message in messages):
                return final
            return "audit-fork", "agent_swarm", {
                "description": "handoff review", "prompt_template": "{{item}}", "fork": True,
                "items": [f"{assignment} Check scope.", f"{assignment} Check the decision."],
            }
        assert darwin_prompt in text
        return f"Final Answer: {darwin_reply}"

    provider.answer = answer
    parent = "fork-dialogue-session"
    entry = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
    barrier = tmp_path / "swarm-opened"
    cut = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts

append = SwarmReceipts.record

async def record(self, command, kind, body, **kwargs):
    result = await append(self, command, kind, body, **kwargs)
    if kind == 'batch.opened':
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return result

SwarmReceipts.record = record
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("repl_record_turns = true\n")
            if mode == "disabled":
                stream.write("repl_history_fork_swarm = false\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        flags = ["--config", str(profile), "run", "--tui-backend", "avui", "--session", parent]

        def wait_for_answer(peer, prompt, reply):
            peer.terminal(reply.encode())
            while peer.process.poll() is None and time.monotonic() < peer.deadline:
                rows = read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)
                if rows and rows[0]["prompt"] == prompt:
                    return rows[0]
                time.sleep(0.025)
            pytest.fail(f"No settled exchange for {prompt!r}")

        lite = [*flags, "--engine", "lite", "--record-turns"]
        for engine, options, prompt, reply in (
            ("lite", lite, native_prompt, native_reply),
            ("darwin", [*flags, "--engine", "darwin"], darwin_prompt, darwin_reply),
        ):
            with Peer([*entry, *options], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / f"{engine}.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(prompt.encode() + b"\r")
                decision = wait_for_answer(peer, prompt, reply)
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0

        start = cut if mode == "resume" else entry
        with Peer([*start, *lite], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "parent.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/swarm on --fork\r")
            peer.terminal(b"Local swarm on.")
            peer.send(launch.encode() + b"\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            if mode == "resume":
                while not barrier.exists() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                    time.sleep(0.025)
                assert barrier.exists() and not observations
                peer.kill()
            else:
                assert wait_for_answer(peer, launch, final)["engine"] == "lite"

        if mode == "resume":
            with profile.open("a") as stream:
                stream.write("repl_history_fork_swarm = false\n")
            [opened] = journal.streams(str(workspace), "swarm")
            with Peer([*entry, *lite], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "resumed.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/resume-turn\r")
                peer.terminal(b"swarm_pending")
                peer.send(f"/swarm recover {opened['id']} --generation 1\r".encode())
                assert wait_for_answer(peer, launch, final)["engine"] == "lite"

        assert observations == [(mode != "disabled", True, False)] * 2
        assert not provider.failures
        [batch] = journal.streams(str(workspace), "swarm")
        fork = read_swarm(journal, str(workspace), batch["id"])["fork"]
        if mode == "disabled":
            assert "dialogue" not in fork
        else:
            [source] = fork["dialogue"]["sources"]
            assert source["turn_id"] == decision["turn_id"] and source["sequence"] == decision["sequence"]
            assert source["engine"] == "darwin" and darwin_reply not in json.dumps(fork)


@pytest.mark.parametrize("paused_engine", ["darwin", "lite"])
@pytest.mark.parametrize("winner_state", ["pending", "settled", "refresh-disabled"])
def test_two_terminals_coordinate_opening_context(tmp_path, monkeypatch, paused_engine, winner_state):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    provider = Script()
    winner_engine = "lite" if paused_engine == "darwin" else "darwin"
    parent = "shared-conversation"
    winner_prompt = "Answer the admitted request."
    winner_reply = "The selected retry ceiling is 841 milliseconds."
    paused_prompt = "What retry ceiling did we just select?"
    refreshed_reply = "The saved ceiling is 841 milliseconds."
    stale_reply = "The ceiling is missing from context."

    def answer(body):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            return "1. Answer the request."
        if paused_prompt in messages:
            reply = refreshed_reply if winner_reply in messages else stale_reply
            return f"Final Answer: {reply}" if paused_engine == "darwin" else reply
        assert winner_prompt in messages
        return f"Final Answer: {winner_reply}" if winner_engine == "darwin" else winner_reply

    provider.answer = answer

    def terminal_command(engine, profile, *, before_open):
        event = "turn.opened" if engine == "lite" else "darwin.opened"
        gate, release = tmp_path / f"{engine}.gate", tmp_path / f"{engine}.release"
        source = f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

append = JournalWriter.record

async def record(self, command, kind, body, **kwargs):
    gate = Path({str(gate)!r})
    if kind != {event!r} or gate.exists():
        return await append(self, command, kind, body, **kwargs)
    if not {before_open!r}:
        sequence = await append(self, command, kind, body, **kwargs)
    outgoing = gate.with_suffix('.tmp')
    outgoing.write_text(self.id)
    outgoing.replace(gate)
    while not Path({str(release)!r}).exists():
        await asyncio.sleep(0.025)
    if {before_open!r}:
        sequence = await append(self, command, kind, body, **kwargs)
    return sequence

JournalWriter.record = record
main()
"""
        argv = [sys.executable, "-c", source, "--config", str(profile), "run", "--tui-backend", "avui",
                "--session", parent, "--engine", engine]
        if engine == "lite":
            argv.append("--record-turns")
        return argv, gate, release

    def wait_at_gate(peer, gate):
        while not gate.exists() and peer.process.poll() is None and time.monotonic() < peer.deadline:
            time.sleep(0.025)
        assert gate.exists(), peer.log
        return gate.read_text()

    def wait_for_settlement(peer, prompt):
        while peer.process.poll() is None and time.monotonic() < peer.deadline:
            rows = read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)
            if rows and rows[0]["prompt"] == prompt:
                return rows[0]
            time.sleep(0.025)
        pytest.fail(f"No settled exchange for {prompt!r} in {peer.log}")

    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("repl_record_turns = true\n")
            if winner_state == "refresh-disabled":
                stream.write("[wairu.history]\nadmission_refresh_retries = 0\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        paused, paused_gate, paused_release = terminal_command(paused_engine, profile, before_open=True)
        winner, winner_gate, winner_release = terminal_command(winner_engine, profile, before_open=False)
        with (
            Peer(paused, env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "paused.log") as stopping,
            Peer(winner, env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "winner.log") as proceeding,
        ):
            stopping.terminal(b"Enter sends")
            proceeding.terminal(b"Enter sends")
            stopping.send(paused_prompt.encode() + b"\r")
            paused_id = wait_at_gate(stopping, paused_gate)
            proceeding.send(winner_prompt.encode() + b"\r")
            winner_id = wait_at_gate(proceeding, winner_gate)

            if winner_state == "pending":
                paused_release.touch()
                denied = b"Resume the pending recorded turn"
                assert stopping.terminal(denied, b"Recorded coding turn", b"Recorded Darwin turn") == denied
                stopping.terminal(winner_id.encode())
                assert b"Draft kept in the composer" in stopping.log.read_bytes()
                assert not provider.requests

            winner_release.touch()
            proceeding.terminal(winner_reply.encode())
            assert wait_for_settlement(proceeding, winner_prompt)["engine"] == winner_engine

            if winner_state == "settled":
                paused_release.touch()
                assert stopping.terminal(refreshed_reply.encode(), stale_reply.encode()) == refreshed_reply.encode()
                assert wait_for_settlement(stopping, paused_prompt)["engine"] == paused_engine
                messages = [json.dumps(request["body"]["messages"]) for request in provider.requests]
                followup = [request for request in messages if paused_prompt in request]
                assert followup and all(winner_reply in request for request in followup)
            elif winner_state == "refresh-disabled":
                attempts = len(provider.requests)
                paused_release.touch()
                rejected = b"Conversation history advanced while preparing this prompt."
                assert stopping.terminal(rejected, b"Recorded coding turn", b"Recorded Darwin turn") == rejected
                assert b"Draft kept in the composer" in stopping.log.read_bytes()
                assert len(provider.requests) == attempts

            paused_category = "coding" if paused_engine == "lite" else "darwin-interactive"
            assert all(row["id"] != paused_id for row in journal.streams(str(workspace), paused_category))
            assert provider.requests and not provider.failures


@pytest.mark.parametrize("source_engine", ["darwin", "lite"])
def test_followup_uses_the_same_dialogue_after_a_process_cut(tmp_path, monkeypatch, source_engine):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    instructions = workspace / "AGENTS.md"
    instructions.write_text("Respect the workspace marker WORKSPACE-483.\n")
    first = "Remember the selection marker OWNER-521."
    reply = "The selection is mango 438."
    followup = "What did we select in the previous exchange?"
    third = "Say the fresh marker without earlier dialogue."
    final = "We selected mango 438."
    fresh = "Fresh marker 962."
    provider = Script()
    requests = []

    def answer(body):
        messages = json.dumps(body["messages"])
        if followup in messages:
            requests.append(messages)
        if third in messages:
            assert reply not in messages and first not in messages and followup not in messages
        if "strategic planning agent" in messages:
            return "1. Inspect the request.\n2. Answer."
        if third in messages:
            return f"Final Answer: {fresh}"
        if followup in messages:
            return f"Final Answer: {final}"
        assert first in messages
        return f"Final Answer: {reply}" if source_engine == "darwin" else reply

    provider.answer = answer
    parent = "dialogue-session"
    barrier = tmp_path / "opening-committed"
    entry = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
    cut = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

append = JournalWriter.record

async def record(self, command, kind, body, **kwargs):
    seq = await append(self, command, kind, body, **kwargs)
    if kind == 'darwin.opened':
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return seq

JournalWriter.record = record
main()
"""]

    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("repl_record_turns = true\nrepl_history_bytes = 512\n"
                         "[wairu.project]\nscoped_instructions = true\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        flags = ["--config", str(profile), "run", "--tui-backend", "avui", "--session", parent]
        source_flags = [*flags, "--engine", source_engine]
        if source_engine == "lite":
            source_flags.append("--record-turns")
        with Peer([*entry, *source_flags], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "first.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(first.encode() + b"\r")
            peer.terminal(reply.encode())

            def settled():
                return read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)

            while not settled() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                time.sleep(0.025)
            assert settled()
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        flags += ["--engine", "darwin"]
        transcript = tmp_path / "prior.md"
        with Peer([*cut, *flags], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/export-md {shlex.quote(str(transcript))}\r".encode())
            peer.terminal(b"Exported 2 messages")
            assert first in transcript.read_text() and reply in transcript.read_text()
            peer.send(followup.encode() + b"\r")
            while not barrier.exists() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                time.sleep(0.025)
            assert barrier.exists()
            peer.kill()
        assert not requests

        records = invoke(workspace, env, profile, "turn", "list")
        assert records.returncode == 0, records.stderr
        turns = json.loads(records.stdout)
        pending = turns[0]["id"]
        shown = invoke(workspace, env, profile, "turn", "show", pending)
        assert shown.returncode == 0, shown.stderr
        receipt = json.loads(shown.stdout)["prior_dialogue"]
        [source] = receipt["sources"]
        assert source["engine"] == source_engine and not source["clipped"]
        assert 0 < receipt["bytes"] <= 512
        assert first not in shown.stdout and reply not in shown.stdout

        # Recovery consumes the admission receipt even if the new-turn policy changes.
        profile.write_text(profile.read_text().replace("repl_history_bytes = 512\n",
                                                       "repl_history_bytes = 512\nrepl_history_turns = 0\n"))
        instructions.write_text("Respect the new workspace marker WORKSPACE-NEW.\n")
        with Peer([*entry, *flags], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "resumed.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/resume-turn\r")
            peer.terminal(final.encode())
            peer.send(third.encode() + b"\r")
            peer.terminal(fresh.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert read_dialogue(journal, str(workspace), "different-session", limit=10) == []
        assert read_dialogue(journal, str(tmp_path), parent, limit=10, lite_session=parent) == []
        assert not provider.failures and requests
        assert any(first in message and reply in message and "WORKSPACE-483" in message for message in requests)
        assert all("WORKSPACE-NEW" not in message for message in requests)


def test_return_to_lite_with_native_history_and_resume_from_the_admitted_dialogue(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "datum.txt").write_text("Saved native observation 817.\n")
    instructions = workspace / "AGENTS.md"
    instructions.write_text("Before-cut guidance 221.\n")
    parent = "roundtrip-dialogue"
    baseline = "The native read was completed."
    mark = "Darwin chose cedar 396."
    recalled = "Lite retained the cedar selection."
    final = "Darwin saw the Lite follow-up."
    live = "Lite saw the last Darwin exchange."
    first_lite_request = "Read the native observation."
    followup_query = "What did Darwin choose?"
    provider = Script()
    phase = "baseline"
    captured = []
    baseline_calls = 0

    def answer(body):
        nonlocal baseline_calls
        messages = body["messages"]
        content = "\n".join(str(message.get("content") or "") for message in messages)
        if phase == "baseline":
            baseline_calls += 1
            if baseline_calls == 1:
                return "native-817", "read_file_lines", {"path": "datum.txt", "offset": 1, "limit": 1}
            assert "Saved native observation 817" in json.dumps(replacement.native_feedback(messages, "native-817"))
            return baseline
        if "strategic planning agent" in content:
            return "1. Recall the necessary context.\n2. Answer."
        if phase == "darwin":
            return f"Final Answer: {mark}"
        if phase == "followup":
            captured.append(messages)
            assert content.count(mark) == 1 and content.count(baseline) == 1
            assert "Before-cut guidance 221" in content and "After-cut guidance 529" not in content
            assert "Saved native observation 817" in json.dumps(replacement.native_feedback(messages, "native-817"))
            return recalled
        if phase == "return":
            assert content.count(mark) == 1 and content.count(recalled) == 1
            return f"Final Answer: {final}"
        assert phase == "live" and content.count(final) == 1
        return live

    provider.answer = answer
    entry = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
    barrier = tmp_path / "lite-opening-committed"
    cut = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

append = JournalWriter.record

async def record(self, command, kind, body, **kwargs):
    seq = await append(self, command, kind, body, **kwargs)
    if kind == 'turn.opened':
        Path({str(barrier)!r}).touch()
        await asyncio.Event().wait()
    return seq

JournalWriter.record = record
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("repl_record_turns = true\nrepl_history_turns = 6\n"
                         "[wairu.project]\nscoped_instructions = true\n")
        original = profile.read_text()
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        flags = ["--config", str(profile), "run", "--tui-backend", "avui", "--session", parent]
        lite = [*flags, "--engine", "lite", "--record-turns"]
        darwin = [*flags, "--engine", "darwin"]

        def send_and_close(options, label, prompt, reply):
            with Peer([*entry, *options], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / f"{label}.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(prompt.encode() + b"\r")
                peer.terminal(reply.encode())
                while time.monotonic() < peer.deadline and peer.process.poll() is None:
                    settled = read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)
                    if settled and settled[0]["response"] == reply:
                        break
                    time.sleep(0.05)
                else:
                    pytest.fail(f"The {label} answer did not settle in the journal")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=15) == 0

        send_and_close(lite, "baseline", first_lite_request, baseline)
        phase = "darwin"
        send_and_close(darwin, "darwin", "Pick a common wood and describe the selection.", mark)
        phase = "followup"
        with Peer([*cut, *lite], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(followup_query.encode() + b"\r")
            while not barrier.exists() and peer.process.poll() is None and time.monotonic() < peer.deadline:
                time.sleep(0.025)
            assert barrier.exists()
            peer.kill()
        assert not captured
        listed = invoke(workspace, env, profile, "turn", "list")
        assert listed.returncode == 0, listed.stderr
        turn_id = json.loads(listed.stdout)[0]["id"]
        shown = invoke(workspace, env, profile, "turn", "show", turn_id)
        assert shown.returncode == 0, shown.stderr
        summary = json.loads(shown.stdout)["prior_dialogue"]
        assert [source["engine"] for source in summary["sources"]] == ["darwin"]
        assert mark not in shown.stdout

        profile.write_text(original.replace("repl_history_turns = 6", "repl_history_turns = 0"))
        instructions.write_text("After-cut guidance 529.\n")
        with Peer([*entry, *lite, "--resume-turn", turn_id], env, workspace, DIALOGUE_TERMINAL_TIMEOUT,
                  tmp_path / "resume.log") as peer:
            peer.terminal(mark.encode())
            peer.terminal(recalled.encode())
            while time.monotonic() < peer.deadline and peer.process.poll() is None:
                settled = read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)
                if settled and settled[0]["response"] == recalled:
                    break
                time.sleep(0.05)
            else:
                pytest.fail("The resumed Lite answer did not settle in the journal")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert len(captured) == 1
        profile.write_text(original)

        phase = "return"
        with Peer([*entry, *darwin], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "returned.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Check what our Lite follow-up established.\r")
            peer.terminal(final.encode())
            peer.send(b"/engine lite\r")
            peer.terminal(b"Engine switched to 'lite'")
            phase = "live"
            peer.send(b"Keep the latest answer in mind.\r")
            peer.terminal(live.encode())
            native = tmp_path / "sessions" / f"{parent}.json"
            while time.monotonic() < peer.deadline and peer.process.poll() is None:
                if json.loads(native.read_text())["messages"][-1]["content"] == live:
                    break
                time.sleep(0.05)
            else:
                pytest.fail("The unrecorded Lite answer did not reach native history")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert not provider.failures and baseline_calls == 2


def test_older_dialogue_is_recalled_on_both_engines(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("semantiscan.memory.lexical")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    parent = "dialogue-lexical-recall"
    provider = Script()
    request = ""
    responses = {
        "Record the Kepler retry ceiling.": "Kepler retry ceiling is 713 ms.",
        "Record the Triton batch quota.": "Triton batch quota is 29 items.",
        "Name a suitable color for navigation.": "Use blue for navigation.",
        "What was the Kepler retry ceiling?": "The Kepler setting was 713 ms.",
        "What was the Triton batch quota?": "The Triton setting was 29 items.",
    }
    recall_requests = tuple(responses)[-2:]

    def answer(body):
        text = "\n".join(str(message.get("content") or "") for message in body["messages"])
        if "strategic planning agent" in text:
            return "1. Inspect the question.\n2. Answer it."
        assert request in text
        if request == recall_requests[0]:
            assert text.count(responses["Record the Kepler retry ceiling."]) == 1
            assert responses["Name a suitable color for navigation."] in text
            assert responses["Record the Triton batch quota."] not in text
        elif request == recall_requests[1]:
            assert text.count(responses["Record the Triton batch quota."]) == 1
            assert responses["Record the Kepler retry ceiling."] not in text
        return responses[request] if request == recall_requests[1] else f"Final Answer: {responses[request]}"

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("repl_record_turns = true\nrepl_history_turns = 1\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        command = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(profile),
                   "run", "--tui-backend", "avui", "--session", parent]

        def exchange(peer, prompt, engine):
            nonlocal request
            request = prompt
            peer.send(prompt.encode() + b"\r")
            peer.terminal(responses[prompt].encode())
            while time.monotonic() < peer.deadline and peer.process.poll() is None:
                latest = read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)
                if latest and latest[0]["engine"] == engine and latest[0]["response"] == responses[prompt]:
                    return latest[0]["turn_id"]
                time.sleep(0.05)
            pytest.fail(f"The {engine} reply did not settle")

        with Peer([*command, "--engine", "darwin"], env, workspace, 180, tmp_path / "darwin.log") as peer:
            peer.terminal(b"Enter sends")
            earlier = [exchange(peer, prompt, "darwin") for prompt in tuple(responses)[:-2]]
            darwin = exchange(peer, recall_requests[0], "darwin")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        with Peer([*command, "--engine", "lite", "--record-turns"], env, workspace, DIALOGUE_TERMINAL_TIMEOUT,
                  tmp_path / "lite.log") as peer:
            peer.terminal(b"Enter sends")
            lite = exchange(peer, recall_requests[1], "lite")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        for turn, selected in ((darwin, earlier[0]), (lite, earlier[1])):
            shown = invoke(workspace, env, profile, "turn", "show", turn)
            assert shown.returncode == 0, shown.stderr
            metadata = json.loads(shown.stdout)["prior_dialogue"]
            assert [row["turn_id"] for row in metadata["sources"] if row.get("selection") == "lexical"] == [selected]
        assert not provider.failures


@pytest.mark.parametrize(("engine", "preferred"), [("lite", True), ("darwin", True), ("darwin", False)])
def test_recall_keeps_a_newer_correction_with_the_same_query_words(tmp_path, monkeypatch, engine, preferred):
    pytest.importorskip("avui")
    pytest.importorskip("semantiscan.memory.lexical")
    import asyncio

    from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING, DarwinRecording
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.journal import JournalWriter

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    parent = "recall-corrected-setting"
    old, current, foreign_value = "30 seconds", "11 seconds", "90 seconds"
    correction = f"On Atlas, replace the previous timeout for its cache with {current}."
    prior = f"Atlas cache timeout was initially set to {old}."
    repeated = f"Atlas cache timeout was confirmed at {old}."
    query = "Atlas cache timeout"
    provider, sent = Script(), []

    def answer(body):
        text = "\n".join(str(message.get("content") or "") for message in body["messages"])
        sent.append(text)
        if "strategic planning agent" in text:
            return "1. Read the conversation.\n2. Report the current setting."
        result = "Observed timeout: " + (current if correction in text else old if old in text else "unknown")
        return f"Final Answer: {result}" if engine == "darwin" else result

    provider.answer = answer
    entry = [sys.executable, "-B", "-c", "from wairu.cli.main import main; main()"]
    barrier = workspace / "saved-opening"
    parked = [sys.executable, "-B", "-c", """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

append = JournalWriter.record

async def record(self, command, kind, body, **kwargs):
    seq = await append(self, command, kind, body, **kwargs)
    if kind in ('darwin.opened', 'turn.opened'):
        Path('saved-opening').write_text(self.id)
        await asyncio.Event().wait()
    return seq

JournalWriter.record = record
main()
"""]
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        settings = profile.read_text() + "repl_record_turns = true\n"
        opt_out = "repl_history_recall_prefer_recent = false\n"
        profile.write_text(settings if preferred else settings + opt_out)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")

        async def seed():
            route = FlyDarwinRoute("deepseek", replacement.MODEL, "0" * 64)

            async def settle(root, prompt, reply):
                writer = JournalWriter(journal, str(root), parent, INTERACTIVE_DARWIN_RECORDING)
                turn = DarwinRecording(writer)
                await turn.open({"prompt": prompt}, route, None)
                await turn.complete({"response": reply, "session_id": turn.session_id})
                return writer.id

            first = await settle(workspace, prior, "Saved the initial value.")
            old_confirmed = await settle(workspace, repeated, "Saved the confirmation.")
            updated = await settle(workspace, correction, "Understood.")
            outside = await settle(tmp_path, f"Atlas cache timeout is {foreign_value}.", "Saved.")
            for _ in range(6):
                await settle(workspace, "Inspect an unrelated widget.", "Inspection complete.")
            return first, old_confirmed, updated, outside

        first, old_confirmed, updated, outside = asyncio.run(seed())

        args = ["--config", str(profile), "run", "--engine", engine, "--tui-backend", "avui", "--session", parent]
        if engine == "lite":
            args.append("--record-turns")
        with Peer([*parked, *args], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(query.encode() + b"\r")
            while (not barrier.is_file() or not barrier.stat().st_size) and time.monotonic() < peer.deadline:
                assert peer.process.poll() is None
                time.sleep(0.025)
            pending = barrier.read_text()
            peer.kill()
        assert not sent
        opening = invoke(workspace, env, profile, "turn", "show", pending)
        assert opening.returncode == 0, opening.stderr
        admitted = json.loads(opening.stdout)["prior_dialogue"]

        # A pending turn uses its saved recall even when the new-turn policy changes.
        with profile.open("a") as stream:
            stream.write("repl_history_recall_turns = 0\n")
        expected = f"Observed timeout: {current if preferred else old}".encode()
        with Peer([*entry, *args, "--resume-turn", pending], env, workspace, DIALOGUE_TERMINAL_TIMEOUT,
                  tmp_path / "resumed.log") as peer:
            answers = tuple(f"Observed timeout: {value}".encode() for value in (old, current, "unknown"))
            assert peer.terminal(*answers) == expected
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        shown = invoke(workspace, env, profile, "turn", "show", pending)
        assert shown.returncode == 0, shown.stderr
        assert json.loads(shown.stdout)["prior_dialogue"] == admitted
        recalled = [row for row in admitted["sources"] if row.get("selection") == "lexical"]
        assert [(row["turn_id"], row["sequence"]) for row in recalled] == (
            [(old_confirmed, 2), (updated, 2)] if preferred else [(first, 2), (old_confirmed, 2)]
        )
        decisions = [text for text in sent if "strategic planning agent" not in text]
        assert len(decisions) == 1 and not provider.failures
        [text] = decisions
        assert outside not in text and foreign_value not in text
        assert text.count(repeated) == 1 and (correction in text) is preferred
        if preferred:
            assert prior not in text and text.index(repeated) < text.index(correction)


def test_native_conversation_lookup_and_owner_commands(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    parent = "dialogue-tool"
    origin = "Remember the two release references."
    first = "Release references are NORTH-391 and SOUTH-828."
    filler = "Answer with an unrelated line."
    unrelated = "Blue is a suitable color."
    vague = "What did we settle earlier?"
    later = "What was the other result?"
    darwin_answer = "We selected NORTH-391."
    lite_answer = "The other result is SOUTH-828."
    provider = Script()
    stage = ""
    seen = set()
    proposals = []

    def answer(body):
        messages = body["messages"]
        text = json.dumps(messages)
        if "strategic planning agent" in text:
            return "1. Inspect the available conversation.\n2. Answer."
        if stage == origin:
            return f"Final Answer: {first}"
        if stage == filler:
            return f"Final Answer: {unrelated}"
        if first in text:
            seen.add(stage)
            assert "recall_conversation" in text and "turn_id" in text
            assert f"{source_turn}@" in text and ":5-5" in text
            if stage == later:
                feedback = json.dumps(replacement.native_feedback(messages, "recall-lite"))
                assert first in feedback and f"{source_turn}@" in feedback and ":5-5" in feedback
                return lite_answer
            if "You are a reflective AI agent" in text:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
            return f"Final Answer: {darwin_answer}"
        assert "SOUTH-828" not in text
        schema = next(tool["function"] for tool in body.get("tools", ()) if tool["function"]["name"] == "recall_conversation")
        assert "lines" in schema["parameters"]["properties"]
        ident = "recall-lite" if stage == later else "recall-darwin"
        proposals.append(ident)
        return ident, "recall_conversation", {"turn_id": source_turn, "lines": "5-5"}

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        with profile.open("a") as stream:
            stream.write("repl_record_turns = true\nrepl_history_turns = 1\nrepl_history_recall_turns = 0\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        entry = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
        command = ["--config", str(profile), "run", "--tui-backend", "avui", "--session", parent]
        barrier = tmp_path / "lookup-result-committed"
        fault = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

append = JournalWriter.record

async def record(self, command, kind, body, **kwargs):
    seq = await append(self, command, kind, body, **kwargs)
    if kind == 'tool.result' and body.get('result', {{}}).get('tool_name') == 'recall_conversation':
        Path({str(barrier)!r}).write_text(self.id)
        await asyncio.Event().wait()
    return seq

JournalWriter.record = record
main()
"""]

        def settled(peer, expected):
            while peer.process.poll() is None and time.monotonic() < peer.deadline:
                latest = read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)
                if latest and latest[0]["response"] == expected:
                    peer.visible(expected)
                    return latest[0]["turn_id"]
                if select([peer.output], [], [], 0.05)[0]:
                    peer.read("settled dialogue")
            pytest.fail("The recorded response did not settle")

        def exchange(peer, prompt, expected):
            nonlocal stage
            stage = prompt
            peer.send(prompt.encode() + b"\r")
            return settled(peer, expected)

        with Peer([*entry, *command, "--engine", "darwin"], env, workspace, 180, tmp_path / "darwin.log",
                  screen=True) as peer:
            peer.terminal(b"Enter sends")
            source_turn = exchange(peer, origin, first)
            exchange(peer, filler, unrelated)
            calls_before = len(provider.requests)
            peer.send(b'/history find "release references"\r')
            peer.terminal("darwin ·".encode())
            peer.terminal(source_turn.encode())
            assert len(provider.requests) == calls_before
            exchange(peer, vague, darwin_answer)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        lite = [*command, "--engine", "lite", "--record-turns"]
        stage = later
        with Peer([*fault, *lite], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "lite-cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/context Inspect an earlier decision.\r")
            peer.terminal(b"recall_conversation")
            peer.send(later.encode() + b"\r")
            while peer.process.poll() is None and time.monotonic() < peer.deadline:
                if barrier.exists() and barrier.stat().st_size:
                    break
                if select([peer.output], [], [], 0.05)[0]:
                    peer.read("saved history range")
            assert barrier.exists() and barrier.stat().st_size, provider.failures
            peer.kill()
        assert seen == {vague}

        with profile.open("a") as stream:
            stream.write("\n[wairu.history]\nlookup = false\n")
        continuation = [*entry, *lite, "--resume-turn", barrier.read_text()]
        with Peer(continuation, env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "lite-resumed.log",
                  screen=True) as peer:
            settled(peer, lite_answer)
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        assert seen == {vague, later} and not provider.failures and proposals == ["recall-darwin", "recall-lite"]
        shown = invoke(workspace, env, profile, "turn", "dialogue", parent, "--turn", source_turn)
        assert shown.returncode == 0, shown.stderr
        [row] = json.loads(shown.stdout)["exchanges"]
        assert row["assistant"] == first
        shown = invoke(workspace, env, profile, "turn", "dialogue", parent, "--turn", source_turn, "--lines", "5-5")
        assert shown.returncode == 0, shown.stderr
        page = json.loads(shown.stdout)
        assert page["council_source"] == f"{source_turn}@{row['sequence']}:5-5"
        assert page["lines"] == [{"number": 5, "text": first}]
        calls_before = len(provider.requests)
        with Peer([*entry, *lite], env, workspace, DIALOGUE_TERMINAL_TIMEOUT, tmp_path / "exact-lines.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/history read {source_turn} --lines 5-5\r".encode())
            peer.terminal("Council source ·".encode())
            peer.terminal(page["council_source"].encode())
            peer.terminal(first.encode())
        assert len(provider.requests) == calls_before

