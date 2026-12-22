"""Reopen an undecided private Council approval in a real Lite terminal."""

import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import pytest

import wairu
from benchmarks import replacement as fixture
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.council_presets import forget_council_preset, save_council_preset
from wairu.sessions.darwin_dialogue import read_dialogue
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger


@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"])
def test_council_seat_receives_only_approved_saved_file_lines(tmp_path, monkeypatch, launcher):
    from wairu.sessions.council_memo import read_council_memo

    classic = launcher == "wairu"
    if not classic:
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "review notes.txt"
    selected = "Archived retention rule λ-17."
    excluded = "Another line outside the grant."
    source.write_text(f"Start of the policy.\n{selected}\n{excluded}\n", encoding="utf-8")
    decoy = workspace / "decoy.txt"
    withheld = "fixture-secret-553-later-configured"
    decoy.write_text(withheld + "\n", encoding="utf-8")
    parent = "council-file"
    seats = ("council-analyst", "council-reviewer")
    source_engine, target_engine = ("darwin", "lite") if classic else ("lite", "darwin")
    source_prompt, source_answer = "Capture the policy text.", "The policy read is saved."
    review_prompt, question = "Consult the Council on the saved policy.", "What does the archived policy establish?"
    finding, final = "The saved rule can support a historical finding.", "The private Council checked the saved policy."
    phase = "read"
    briefs = []
    provider = Script()

    def answer(body):
        messages = body["messages"]
        context = json.dumps(messages, ensure_ascii=False)
        if body["model"] in seats:
            brief = json.loads(messages[-1]["content"])
            assert question in context and review_prompt not in context and excluded not in context
            citation = None
            if body["model"] == seats[0]:
                [passage] = brief["source_passages"]
                assert passage["origin"] == "conversation_file" and passage["untrusted_content"]
                assert passage["lines"] == [{"line": 1, "text": selected}]
                assert passage["file_read"]["turn_id"] == source_turn
                assert passage["file_read"]["receipt"] == source_receipt
                assert passage["file_read"]["first_line"] == 2 and passage["file_read"]["historical"]
                assert "conversation_sha256" not in passage["file_read"]
                citation = {"entry_id": passage["entry_id"], "line": 1}
            else:
                assert brief["source_passages"] == [] and selected not in context and source.name not in context
            briefs.append(body["model"])
            return json.dumps({"findings": {"Check": {
                "finding": finding if citation else "No passage was granted.", "objection": "The file may have changed.",
                "uncertainty": "This is historical evidence.", "verification": "Read the current policy before editing.",
                "brief_quote": "", "source_citation": citation,
            }}})
        if "strategic planning agent" in context:
            return "1. Read the policy." if phase == "read" else "1. Consult the Council.\n2. Report the finding."
        if phase == "read":
            assert source_prompt in context
            if not classic and (feedback := fixture.native_feedback(messages, "read-source")):
                assert selected in json.dumps(json.loads(feedback[-1][1]), ensure_ascii=False)
                return source_answer
            if selected in context:
                if "You are a reflective AI agent" in context:
                    return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
                return f"Final Answer: {source_answer}" if classic else source_answer
            if classic:
                return "read-source", "read_file_lines", {"path": source.name, "limit": 3}
            return "read-source", "read_file_ranges", {"ranges": [{"path": decoy.name}, {"path": source.name, "limit": 3}]}
        assert review_prompt in context and selected not in context and "Changed on disk" not in context
        if finding in context:
            if "You are a reflective AI agent" in context:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
            return final if classic else f"Final Answer: {final}"
        return "consult-file", "agent_council", {"question": question, "deliverables": ["Check"]}

    provider.answer = answer
    with fixture.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        budget = BudgetLedger(journal, str(workspace)).create(1_000_000, 256)
        cards = tmp_path / "cards"
        (cards / "deepseek").mkdir(parents=True)
        for model in seats:
            (cards / "deepseek" / f"{model}.json").write_text(json.dumps({
                "provider": "deepseek", "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
                "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
            }))
        with profile.open("a") as settings:
            settings.write(f'''repl_record_turns = true
repl_read_observation_bytes = 4096
[wairu.interactive]
next_motion = false
[model_cards]
user_cards_path = {json.dumps(str(cards))}
[wairu.plugins.files]
batch_reads = true
[wairu.council]
max_output_tokens = 512
[wairu.council.presets.recovery]
revision = 1
order = "fixed"
max_rounds = 1
seats = ["analyst=deepseek:{seats[0]}", "reviewer=deepseek:{seats[1]}"]
''')
        command = [str(Path(sys.executable).with_name(launcher)), "--config", str(profile), "run",
                   "--engine", source_engine, "--record-turns", "--session", parent]
        if classic:
            command.append("--no-tui")
        with Peer(command, env, workspace, 95, tmp_path / "council-file.log", dimensions=(24, 80)) as peer:
            def settled(expected):
                while time.monotonic() < peer.deadline and peer.process.poll() is None:
                    rows = read_dialogue(journal, str(workspace), parent, limit=1, all_native_sessions=True)
                    if rows and rows[0]["response"] == expected:
                        return rows[0]
                    time.sleep(0.025)
                pytest.fail("The visible response did not settle in the journal.")

            peer.terminal(b"wairu [council-file]>" if classic else b"Enter sends")
            peer.send(f"{source_prompt}\r".encode())
            observed = peer.terminal(source_answer.encode(), b"HTTP 400", b"model stream did not finish")
            assert observed == source_answer.encode(), provider.failures
            source_turn = settled(source_answer)["turn_id"]
            with journal.transaction() as db:
                if classic:
                    source_receipt, = db.execute(
                        "SELECT seq FROM events WHERE stream=? AND kind='darwin.checkpoint' "
                        "AND json_type(body,'$.pending_read_observation')='object'", (source_turn,),
                    ).fetchone()
                else:
                    source_receipt, = db.execute(
                        "SELECT seq FROM events WHERE stream=? AND kind='tool.result'", (source_turn,),
                    ).fetchone()
            source.write_text("Changed on disk.\n", encoding="utf-8")
            peer.send(f"/engine {target_engine}\r".encode())
            changed = f"Engine switched to '{target_engine}'.".encode()
            if peer.terminal(changed, "Command kept · Enter runs it".encode()) != changed:
                peer.send(b"\r")
                peer.terminal(changed)
            selector = f"{source_turn}#{source_receipt}" + ("" if classic else ".2")
            exact = f"{selector}:2-2"
            requests_before = len(provider.requests)
            peer.send(f'/history files "{source.name}" --line 2\r'.encode())
            found = f"/history read {exact}".encode()
            peer.terminal(found)
            peer.send(found + b"\r")
            peer.terminal(f"Council source · {exact}".encode())
            peer.terminal(selected.encode())
            indexed = invoke(workspace, env, profile, "turn", "dialogue", parent, "--file", source.name, "--line", "2")
            assert indexed.returncode == 0, indexed.stderr
            [match] = json.loads(indexed.stdout)["matches"]
            [extent] = match["ranges"]
            assert extent["council_source"] == exact
            displayed = invoke(workspace, env, profile, "turn", "dialogue", parent, "--file-read", exact)
            assert displayed.returncode == 0, displayed.stderr
            preview = json.loads(displayed.stdout)
            assert preview["council_source"] == exact and preview["lines"] == [{"number": 2, "text": selected}]
            assert preview["path"] == source.name and preview["revision"] == extent["revision"]
            if classic:
                other = invoke(workspace, env, profile, "turn", "dialogue", "different-conversation", "--file-read", exact)
                assert other.returncode != 0 and selected not in other.stdout + other.stderr
                assert "Select a settled file read from this conversation" in other.stderr
            else:
                credential_env = {**env, "PREVIEW_FIXTURE_TOKEN": withheld}
                hidden = invoke(workspace, credential_env, profile, "turn", "dialogue", parent,
                                "--file", decoy.name)
                assert hidden.returncode == 0 and json.loads(hidden.stdout)["matches"] == []
                blocked = invoke(workspace, credential_env, profile, "turn", "dialogue", parent,
                                 "--file-read", f"{source_turn}#{source_receipt}.1:1-1")
                assert blocked.returncode != 0 and withheld not in blocked.stderr + blocked.stdout
                assert "No accessible numbered file range" in blocked.stderr
            assert len(provider.requests) == requests_before
            grant = f"/council tool on recovery --budget {budget} --consultation --cite-file-read analyst={selector}"
            peer.send(f"{grant}:9-9\r".encode())
            peer.terminal(b"Select complete file lines")
            peer.send(f"{grant}:2-2".encode())
            if not classic:
                peer.send(b"\x1bv")
                peer.terminal(b"FAROL")
            peer.send(b"\r")
            peer.terminal(b"Private Council tool enabled")
            phase = "review"
            peer.send(f"{review_prompt}\r".encode())
            approval = b"Approve agent_council?" if classic else b"/allow 1"
            assert peer.terminal(approval, b"HTTP 400") == approval, provider.failures
            assert not briefs
            if not classic:
                peer.send(b"\x1bv")
                peer.terminal(b"REVOADA")
            peer.send(b"y\r" if classic else b"/allow 1\r")
            assert peer.terminal(final.encode(), b"HTTP 400") == final.encode(), provider.failures
            assert settled(final)["engine"] == target_engine
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        assert sorted(briefs) == sorted(seats) and not provider.failures
        calls_after_consulting = len(provider.requests)
        search = ("turn", "dialogue", parent, "--file", source.name, "--line", "2", "--scan", "1")
        first_page = invoke(workspace, env, profile, *search)
        assert first_page.returncode == 0, first_page.stderr
        recent = json.loads(first_page.stdout)
        assert recent["matches"] == [] and recent["next_before_turn"]
        next_page = invoke(workspace, env, profile, *search, "--before", recent["next_before_turn"])
        assert next_page.returncode == 0, next_page.stderr
        [found] = json.loads(next_page.stdout)["matches"]
        assert found["turn_id"] == source_turn and found["ranges"][0]["council_source"] == exact
        assert len(provider.requests) == calls_after_consulting
        [council] = journal.streams(str(workspace), "council")
        memo = read_council_memo(journal, str(workspace), council["id"])
        outcomes = {row["seat"]: row for row in memo["rounds"][0]["role_findings"]}
        proof = outcomes["analyst"]["source_citation"]
        assert (proof["turn_id"], proof["receipt"], proof["file_line"], proof["engine"]) == (source_turn, source_receipt, 2, source_engine)
        assert proof["batch_index"] == (None if classic else 2) and proof["byte_scope"] == "archived_passage"
        assert outcomes["reviewer"].get("source_citation") is None


def test_classic_auto_spends_one_council_grant_across_lite_and_darwin(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    parent = "classic-council"
    seats = ("council-analyst", "council-reviewer")
    prompts = ("Ask the Council about journaling.",
               "Analyze the alternatives and create a comprehensive report with recommendations from the Council.")
    questions = ("Which format has atomic commits?", "How do we verify the rollback?")
    recommendations = ("Use an atomic store.", "Interrupt a commit during the test.")
    replies = ("The Council selected SQLite.", "The Council selected a crash test.")
    visited = []
    phase = 0
    provider = Script()

    def answer(body):
        messages = body["messages"]
        context = json.dumps(messages)
        if body["model"] in seats:
            assert questions[phase] in context and all(prompt not in context for prompt in prompts)
            visited.append((phase, body["model"]))
            return json.dumps({"choice": "SQLite", "rationale": recommendations[phase],
                               "strongest_objection": "An extra dependency.", "verification": "Test rollback."})
        assert prompts[phase] in context
        if "strategic planning agent" in context:
            assert phase == 1
            return "1. Ask the qualified Council.\n2. Report the result."
        call = f"consult-{phase}"
        if phase == 0 and (feedback := fixture.native_feedback(messages, call)):
            assert recommendations[0] in feedback[-1][1]
            return replies[0]
        if phase == 1 and "Executed agent_council" in context:
            assert recommendations[1] in context
            if "You are a reflective AI agent" in context:
                return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
            return "Final Answer: " + replies[1]
        assert any(tool["function"]["name"] == "agent_council" for tool in body["tools"])
        return call, "agent_council", {"question": questions[phase], "options": ["SQLite", "JSON"]}

    provider.answer = answer
    with fixture.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", NO_PROXY="127.0.0.1")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(1_000_000, 256)
        cards = tmp_path / "cards"
        (cards / "deepseek").mkdir(parents=True)
        for seat in seats:
            (cards / "deepseek" / f"{seat}.json").write_text(json.dumps({
                "provider": "deepseek", "model_id": seat, "model_type": "chat",
                "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
                "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
            }))
        with profile.open("a") as stream:
            stream.write(f'''repl_record_turns = true
repl_max_iterations = 6
[model_cards]
user_cards_path = {json.dumps(str(cards))}
[wairu.coordination]
council_tool_calls = 2
[wairu.council]
max_output_tokens = 256
[wairu.council.presets.recovery]
revision = 1
max_rounds = 1
order = "fixed"
seats = ["analyst=deepseek:{seats[0]}", "reviewer=deepseek:{seats[1]}"]
''')
        command = [str(Path(sys.executable).with_name("wairu")), "--config", str(profile), "run",
                   "--engine", "auto", "--record-turns", "--no-tui", "--session", parent]
        with Peer(command, env, workspace, 75, tmp_path / "classic-auto.log", dimensions=(24, 80)) as peer:
            peer.terminal(b"wairu [classic-council]>")
            peer.send(f"/council tool on recovery --budget {budget} --automatic\r".encode())
            peer.terminal(b"Private Council tool enabled")
            peer.send(b"/council tool status\r")
            peer.terminal(b"Available in Lite and Darwin.")
            for phase, engine in enumerate(("lite", "darwin")):
                peer.send(f"{prompts[phase]}\r".encode())
                peer.terminal(replies[phase].encode())
                while time.monotonic() < peer.deadline and peer.process.poll() is None:
                    rows = read_dialogue(journal, str(workspace), parent, limit=1, lite_session=parent)
                    if rows and rows[0]["response"] == replies[phase]:
                        assert rows[0]["engine"] == engine
                        break
                    time.sleep(0.025)
                else:
                    pytest.fail(f"The {engine} turn did not settle")
            peer.send(b"/council tool status\r")
            peer.terminal(b"No private Council calls available.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        assert not provider.failures
        assert sorted(visited) == [(step, seat) for step in range(2) for seat in seats]
        councils = journal.streams(str(workspace), "council")
        assert len(councils) == 2
        for council in councils:
            opened, *_, closed = journal.replay(str(workspace), "council", council["id"])
            assert opened["body"]["private_council"]["parent"] == parent
            assert closed["body"]["private_delivery"] == "authorized"
            attempts = ledger.status(budget, attempts=True, owner_prefix=f"council/{council['id']}/")["attempts"]
            assert [attempt["state"] for attempt in attempts] == ["settled", "settled"]


@pytest.mark.parametrize(("approve", "legacy", "edit_preset"), [
    (False, False, None), (True, False, None), (True, True, None),
    (True, False, "profile"), (True, False, "saved"), (True, False, "cold-role"), (True, False, "live-role"),
    (True, False, "edited-role"),
], ids=["deny", "allow", "legacy-allow", "edited-preset", "live-edited-preset", "retired-persona", "live-retired-persona", "live-edited-role"])
def test_cold_lite_terminal_reopens_private_council_approval(tmp_path, monkeypatch, approve, legacy, edit_preset):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = Script()
    retired = edit_preset in {"cold-role", "live-role"}
    edited_role = edit_preset == "edited-role"
    role_change = retired or edited_role
    saved_preset = edit_preset == "saved" or role_change
    live = edit_preset in {"saved", "live-role", "edited-role"}
    original_role = "Use the original crash-recovery review contract."
    updated_role = "Use the current schema-migration review contract."
    seats = ["council-analyst", "council-auditor"]
    replacement = "council-verifier"
    prompt = "Ask the private Council to choose a recovery journal format."
    followup = "Ask the current Council to verify the recovered journal format."
    question = "Which format can tolerate an interrupted write?"
    arguments = {"question": question, "options": ["SQLite", "JSON"]}
    seat_returns = []
    parent_feedback = []

    def answer(body):
        messages = body["messages"]
        if body["model"] in [*seats, replacement]:
            assert approve and question in json.dumps(messages) and prompt not in json.dumps(messages)
            if role_change:
                observed = json.dumps(messages)
                if body["model"] == seats[0]:
                    assert (original_role if not seat_returns else updated_role) in observed
                else:
                    assert original_role not in observed and updated_role not in observed
            seat_returns.append(body["model"])
            return json.dumps({"choice": "SQLite", "rationale": "Use atomic commits.",
                               "strongest_objection": "A storage dependency.", "verification": "Test rollback."})
        if messages[-1]["content"] == followup:
            return "journal-followup", "agent_council", arguments
        if feedback := fixture.native_feedback(messages, "journal-followup"):
            assert "Use atomic commits." in feedback[-1][1]
            return "CURRENT_COUNCIL_VERIFIED"
        if feedback := fixture.native_feedback(messages, "journal-advice"):
            parent_feedback.append(feedback[-1][1])
            if "No live Council consultation" in parent_feedback[-1] or "failed while executing" in parent_feedback[-1]:
                return "LOST_COUNCIL_APPROVAL"
            if approve:
                assert "Use atomic commits." in parent_feedback[-1]
                return "RECOVERED_COUNCIL_RESULT"
            assert "Keep this change local" in parent_feedback[-1]
            return "RECOVERED_COUNCIL_DENIAL"
        assert messages[-1]["content"] == prompt
        return "journal-advice", "agent_council", arguments

    provider.answer = answer
    with fixture.serve(provider) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        profile = Path(flags[1])
        role_selectors = {}
        if role_change:
            from grimoire import Grimoire
            from grimoire.models import MessageBlock, MessageRole, Spell
            from grimoire.personas import PersonaDraft
            from grimoire.store.repo import GrimoireRepo

            from wairu.sessions.council_roles import BALLOT

            pack = tmp_path / "roles"
            pack.mkdir()
            def write_role(identifier, instruction, *, replace=False):
                GrimoireRepo.load(pack).write_spell(Spell(
                    id=identifier, name=identifier, version="1.1.0" if replace else "1.0.0",
                    attributes={"grimoire_role": {"schema": "grimoire.role.v1", "output": BALLOT, "effects": []}},
                    raw_blocks=[MessageBlock(role=MessageRole.SYSTEM, content=instruction)],
                ), overwrite=replace)

            write_role("review/original", original_role)
            if retired:
                write_role("review/current", updated_role)
                catalog = Grimoire(pack).persona_catalog()
                persona = catalog.publish_persona(PersonaDraft.model_validate({
                    "display_name": "Crash recovery analyst",
                    "modes": [{"purpose": "council_vote", "role_id": "review/original", "output": BALLOT}],
                }), operation_id="publish")
                role_selectors = {1: f"persona:{persona.persona_id}@{persona.sha256}", 2: "review/current"}
            else:
                role_selectors = {1: "review/original", 2: "review/original"}
        cards = tmp_path / "cards"
        (cards / "deepseek").mkdir(parents=True)
        for model in [*seats, replacement]:
            (cards / "deepseek" / f"{model}.json").write_text(json.dumps({
                "provider": "deepseek", "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
                "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
            }))
        with profile.open("a") as stream:
            stream.write(f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
                         '\n[wairu.council]\nmax_output_tokens=256\n')
            if role_change:
                stream.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n')
            if not saved_preset:
                stream.write('\n[wairu.council.presets.recovery]\nrevision=1\nmax_rounds=1\norder="fixed"\n'
                             f'seats=["analyst=deepseek:{seats[0]}","auditor=deepseek:{seats[1]}"]\n')

        def write_saved_preset(revision, auditor):
            with monkeypatch.context() as environment:
                environment.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
                if revision > 1:
                    forget_council_preset(profile, "recovery")
                save_council_preset(profile, "recovery", {
                    "revision": revision, "max_rounds": 1, "order": "fixed",
                    "seats": [f"analyst=deepseek:{seats[0]}", f"auditor=deepseek:{auditor}"],
                    **({"roles": {"analyst": role_selectors[revision]}} if role_selectors else {}),
                })

        if saved_preset:
            write_saved_preset(1, seats[1])
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        budget = BudgetLedger(journal, str(workspace)).create(1_000_000, 256)
        entry = [str(Path(sys.executable).with_name("wairu"))]
        command = [*flags[:2], "run", "--engine", "lite",
                   "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL]

        def tty(label, *args):
            launch = entry
            if legacy and label == "original":
                launch = [sys.executable, "-c", """
from wairu.cli.main import main
from wairu.repl.session import REPLSession
from wairu.sessions.coding_receipts import CodingReceipts

offer = CodingReceipts._offer_approval
open_interactive = CodingReceipts.open_interactive
recorded_binding = REPLSession._recorded_binding

async def use_legacy_review(self, call, *args, **kwargs):
    if call['name'] == 'agent_council':
        kwargs.pop('review_arguments', None)
    return await offer(self, call, *args, **kwargs)

async def save_legacy_opening(self, **kwargs):
    kwargs.pop('frozen_council_preset', None)
    return await open_interactive(self, **kwargs)

def bind_legacy_config(self, *args, **kwargs):
    kwargs.pop('frozen_council_preset', None)
    return recorded_binding(self, *args, **kwargs)

CodingReceipts._offer_approval = use_legacy_review
CodingReceipts.open_interactive = save_legacy_opening
REPLSession._recorded_binding = bind_legacy_config
main()
"""]
            return Peer([*launch, *command, *args], env, workspace, 95, tmp_path / f"{label}.log", screen=edited_role)

        def follow_up(peer):
            peer.send(f"/council tool on recovery --budget {budget}\r".encode())
            if edited_role:
                peer.terminal(b"Running a command")
            peer.terminal(b"Private Council tool enabled")
            if edited_role:
                while "Running a command" in peer.screen.plain_text():
                    peer.read("the Council command to finish")
            peer.send((followup + "\r").encode())
            retry = b"Turn in progress. Press Enter to retry."
            while (state := peer.terminal(b"/allow 2", retry, b"HTTP 400")) == retry:
                peer.send(b"\r")
            assert state == b"/allow 2"
            peer.send(b"/allow 2\r")
            peer.terminal(b"CURRENT_COUNCIL_VERIFIED")
            [fresh] = [row for row in journal.streams(str(workspace), "coding") if row["id"] != turn.id]
            while not any(event["kind"] == "turn.closed"
                          for event in journal.replay(str(workspace), "coding", fresh["id"])):
                assert peer.process.poll() is None and time.monotonic() < peer.deadline
                time.sleep(0.05)

        with ExitStack() as terminals:
            peer = terminals.enter_context(tty("original", "--session", "owner", "--record-turns"))
            peer.terminal(b"Enter sends")
            peer.send(f"/council tool on recovery --budget {budget}\r".encode())
            peer.terminal(b"Private Council tool enabled")
            peer.send((prompt + "\r").encode())
            peer.terminal(b"/allow 1")
            [stream] = journal.streams(str(workspace), "coding")
            turn = CodingReceipts(journal, str(workspace), stream["id"], parent="owner")
            turn.load()
            [request] = list(turn.pending_approval_requests())
            assert request["tool"] == "agent_council" and not turn.effects

            if retired:
                tombstone = catalog.publish_persona(None, operation_id="retire", persona_id=persona.persona_id,
                                                    expected_sha256=persona.sha256, retire=True)
                assert tombstone.retired
            if edited_role:
                write_role("review/original", updated_role, replace=True)
            if edit_preset == "saved":
                write_saved_preset(2, replacement)
            if not live:
                peer.kill()
                if edit_preset == "profile":
                    edited = profile.read_text().replace("revision=1", "revision=2").replace(seats[1], replacement)
                    profile.write_text(edited.replace("max_output_tokens=256", "max_output_tokens=257"))
                    with tty("changed-policy", "--resume-turn", turn.id) as probe:
                        assert probe.terminal(b"contract_changed", b"/allow 1") == b"contract_changed"
                    assert len(provider.requests) == 1 and not journal.streams(str(workspace), "council")
                    profile.write_text(edited)
                peer = terminals.enter_context(tty("reopened", "--resume-turn", turn.id))
                assert peer.terminal(b"/allow 1", b"LOST_COUNCIL_APPROVAL", b"HTTP 400", b"contract_changed") == b"/allow 1"
            assert ("review_arguments" in request) is not legacy
            if not legacy:
                assert request["review_arguments"]["budget"] == budget
                assert request["review_arguments"]["question"] == question
            assert len(provider.requests) == 1 and not journal.streams(str(workspace), "council")
            peer.send(b"/allow 1\r" if approve else b"/deny 1 Keep this change local\r")
            if approve:
                peer.terminal("agent_council · running".encode())
            expected = b"RECOVERED_COUNCIL_RESULT" if approve else b"RECOVERED_COUNCIL_DENIAL"
            assert peer.terminal(expected, b"LOST_COUNCIL_APPROVAL", b"HTTP 400") == expected
            peer.terminal(b"tokens: in")
            if live and role_change:
                sent = len(provider.requests)
                peer.send((followup + "\r").encode())
                stale = b"The private Council voting roles changed"
                assert peer.terminal(stale, b"/allow 2", b"HTTP 400") == stale
                assert len(provider.requests) == sent
                if retired:
                    peer.send(f"/council tool on recovery --budget {budget}\r".encode())
                    peer.terminal(b"Cannot bind voting role")
                else:
                    write_saved_preset(2, replacement)
                    follow_up(peer)

        turn.load()
        assert turn.opened.get("frozen_council_preset", False) is (not legacy)
        [approval] = turn.approvals.values()
        assert approval["approved"] is approve and approval["request_id"] == request["request_id"]
        assert len(turn.requests) == 1 and len(parent_feedback) == 1 and not provider.failures
        councils = journal.streams(str(workspace), "council")
        if approve:
            [effect] = turn.effects.values()
            [council] = [row for row in councils if row["id"] == effect["proof"]["private_council"]["child"]]
            assert len(councils) == (2 if edited_role else 1)
            assert sorted(seat_returns[:2]) == sorted(seats)
            if role_change:
                [opening] = journal.events(str(workspace), "council", council["id"], limit=1)
                bound = opening["body"]["voter_roles"]["analyst"]
                assert bound["instructions"] == original_role
                if retired:
                    assert bound["persona"]["sha256"] == persona.sha256
                    write_saved_preset(2, replacement)
            sent = len(provider.requests)
            with tty("settled", "--resume-turn", turn.id) as peer:
                peer.terminal(b"RECOVERED_COUNCIL_RESULT")
                assert len(provider.requests) == sent and journal.streams(str(workspace), "council") == councils
                if edit_preset and not edited_role:
                    follow_up(peer)
            if edit_preset:
                assert sorted(seat_returns[2:]) == sorted([seats[0], replacement])
                [fresh] = [row for row in journal.streams(str(workspace), "council") if row["id"] != council["id"]]
                [opening] = journal.events(str(workspace), "council", fresh["id"], limit=1)
                assert opening["body"]["preset"]["revision"] == 2
            else:
                assert len(provider.requests) == sent and journal.streams(str(workspace), "council") == councils
        else:
            assert not (turn.effects or councils or seat_returns)
