"""Delegate to Lite and a worktree-scoped Darwin writer from recorded parents."""

import json
import os
import select
import signal
import sys
import time
from pathlib import Path

import pytest

import wairu
from benchmarks import replacement as fixture
from tests.integration.test_recorded_darwin import cut, invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm

REVIEW_INSTRUCTION = "Check for REVIEWER_SCOPE_ORIGINAL in your assignment."
WRITER_INSTRUCTION = "Keep the edit within WRITER_SCOPE_ORIGINAL."
NEXT_PROMPT = "Confirm the current Swarm assignment options."


CUT_HOST = """
import asyncio
import os
import signal
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.swarm_streams import RecordedWorkerTurn

boundary = os.environ["WAIRU_MIXED_SWARM_CUT"]
add_parent, add_worker = CodingReceipts.add, RecordedWorkerTurn.add

async def parent(self, kind, key, **body):
    await add_parent(self, kind, key, **body)
    if boundary == "launch" and kind == "effect.started" and (body.get("proof") or {}).get("swarm"):
        os.kill(os.getpid(), signal.SIGKILL)

async def worker(self, kind, key, **body):
    await add_worker(self, kind, key, **body)
    if (boundary == "edit" and self.worker.engine and kind == "tool.result"
            and body["result"]["tool_name"] == "patch_file" and body["result"]["success"]):
        Path(os.environ["WAIRU_MIXED_SWARM_EDIT_SAVED"]).touch()
        await asyncio.Event().wait()

CodingReceipts.add = parent
RecordedWorkerTurn.add = worker
main()
"""


class MixedSwarm(Script):
    assignment = None
    lite_calls = 0
    darwin_phases = 0
    parent_report = None
    selectors = ()
    expected_roles = None
    check_wrong_role = False

    def __init__(self, prompt, *, darwin_parent, check_missing_checkout=False):
        super().__init__()
        self.prompt = prompt
        self.darwin_parent = darwin_parent
        self.check_missing_checkout = check_missing_checkout

    def answer(self, body):
        messages = body["messages"]
        raw = " ".join(message["content"] or "" for message in messages)
        tools = {tool["function"]["name"] for tool in body.get("tools") or ()}
        latest_user = next((message["content"] for message in reversed(messages) if message["role"] == "user"), None)
        if latest_user == NEXT_PROMPT:
            entry = next(tool["function"] for tool in body["tools"] if tool["function"]["name"] == "agent_swarm")
            properties = entry["parameters"]["properties"]
            [selector] = properties["role"]["enum"]
            assert selector.partition("@")[0] == "wairu/subagents/roles/recovery"
            assert "member_engines" not in properties and "member_worktrees" not in properties
            return "CURRENT_SWARM_GRANT_VERIFIED"
        if any(message["role"] == "user" and self.prompt in message["content"] for message in messages):
            if self.darwin_parent and "strategic planning agent" in raw:
                return "1. Delegate the two assignments.\n2. Report their results."
            if self.darwin_parent and "Executed agent_swarm" in raw:
                assert "Verified the managed edit" in raw and "Verified unchanged origin" in raw
                if "You are a reflective AI agent" in raw:
                    return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
                return "Final Answer: MIXED_WORKERS_VERIFIED"
            if feedback := fixture.native_feedback(messages, "mixed"):
                self.parent_report = json.loads(feedback[-1][1])
                assert self.parent_report["ok"] is True
                return "MIXED_WORKERS_VERIFIED"
            entry = next(tool["function"] for tool in body["tools"] if tool["function"]["name"] == "agent_swarm")
            assert "member_engines" in entry["parameters"]["properties"]
            assert "answer.txt" in entry["description"]
            args = {
                "description": "Check origin and edit isolated checkout",
                "prompt_template": "{{item}}",
                "items": ["Inspect the immutable origin", "Update the assigned checkout"],
                "member_engines": ["lite", "darwin"],
            }
            if self.expected_roles:
                assert REVIEW_INSTRUCTION not in raw and WRITER_INSTRUCTION not in raw
                allowed = entry["parameters"]["properties"]["role"]["enum"]
                self.selectors = tuple(allowed)
                assert [role.partition("@")[0] for role in allowed] == self.expected_roles
                assert all(len(role.partition("@")[2]) == 64 for role in allowed)
                args["member_roles"] = allowed
                if self.check_wrong_role:
                    feedback = fixture.native_feedback(messages, "wrong-role")
                    if not feedback:
                        return "wrong-role", "agent_swarm", {
                            **args, "member_roles": list(reversed(allowed)), "member_worktrees": [None, self.assignment],
                        }
                    assert "managed worktree for its coding role" in feedback[-1][1]
            if not self.check_missing_checkout:
                return "mixed", "agent_swarm", {**args, "member_worktrees": [None, self.assignment]}
            if feedback := fixture.native_feedback(messages, "missing-checkout"):
                assert "managed worktree for each Darwin worker" in feedback[-1][1]
                return "mixed", "agent_swarm", {**args, "member_worktrees": [None, self.assignment]}
            return "missing-checkout", "agent_swarm", args
        if "Inspect the immutable origin" in raw:
            self.lite_calls += 1
            assert "patch_file" not in tools
            if self.expected_roles:
                assert REVIEW_INSTRUCTION in raw and WRITER_INSTRUCTION not in raw
                assert tools == {"read_file_lines"}
            if feedback := fixture.native_feedback(messages, "origin-read"):
                assert "state=pending" in feedback[-1][1]
                return "Verified unchanged origin. GOAL_COMPLETE"
            return "origin-read", "read_file_lines", {"path": "answer.txt"}
        assert "Update the assigned checkout" in raw
        self.darwin_phases += 1
        if self.expected_roles:
            assert WRITER_INSTRUCTION in raw and REVIEW_INSTRUCTION not in raw
        if self.darwin_phases == 1:
            assert not tools
            return "Plan:\n1. Read answer.txt.\n2. Update its state and verify the result.\nReasoning:\nKeep the edit isolated."
        if self.darwin_phases == 2:
            return "assigned-read", "read_file_lines", {"path": "answer.txt"}
        if self.darwin_phases == 3:
            assert "state=pending" in raw and "patch_file" in tools
            return "assigned-patch", "patch_file", {
                "path": "answer.txt", "old_string": "state=pending", "new_string": "state=done",
                "expected_revision": byte_revision(b"state=pending\n"),
            }
        if self.darwin_phases == 4:
            assert "state=done" in raw
            return "assigned-verify", "read_file_lines", {"path": "answer.txt"}
        assert self.darwin_phases == 5 and "state=done" in raw
        return "Final Answer: Verified the managed edit. GOAL_COMPLETE"


def create_workspace(tmp_path):
    workspace, checkout = tmp_path / "origin", tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("state=pending\n")
    (workspace / "forbidden.txt").write_text("unchanged\n")
    fixture.git(workspace, "init", "-qb", "main")
    fixture.git(workspace, "add", ".")
    fixture.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Inputs")
    return workspace, checkout


def create_specialist_roles(pack):
    from grimoire import Grimoire
    from grimoire.models import MessageBlock, MessageRole, Spell
    from grimoire.personas import PersonaDraft
    from grimoire.store.repo import GrimoireRepo

    from wairu.sessions.swarm_roles import SCOPED_REVIEW, WORKTREE_ROLE

    pack.mkdir()
    repo = GrimoireRepo.load(pack)
    for role_id, output, effects, text in (
        ("roles/native-reviewer", SCOPED_REVIEW, ["read_fs"], REVIEW_INSTRUCTION),
        ("roles/native-writer", WORKTREE_ROLE, ["read_fs", "write_fs"], WRITER_INSTRUCTION),
    ):
        repo.write_spell(Spell(
            id=role_id, name=role_id, version="1.0.0",
            requires_runes=["wairu/plugins/files/read_file_lines"] if output == SCOPED_REVIEW else [],
            attributes={"grimoire_role": {"schema": "grimoire.role.v1", "output": output, "effects": effects}},
            raw_blocks=[MessageBlock(role=MessageRole.SYSTEM, content=text)],
        ))
    persona = Grimoire(pack).persona_catalog().publish_persona(PersonaDraft.model_validate({
        "display_name": "Independent evidence reviewer",
        "modes": [{"purpose": "swarm_worker", "role_id": "roles/native-reviewer", "output": SCOPED_REVIEW}],
    }), operation_id="native-test-reviewer")
    return [f"persona:{persona.persona_id}", "roles/native-writer"]


def check_completed(model, journal, workspace, checkout, batch_id):
    assert not model.failures and model.lite_calls == 2 and model.darwin_phases == 5
    roster = read_swarm(journal, str(workspace), batch_id)
    assert [row["state"] for row in roster["members"]] == ["completed", "completed"]
    assert [row.get("engine") for row in roster["members"]] == ["lite", "darwin"]
    assert roster["members"][1]["engine_policy"]["max_tool_attempts"] == 6
    [edit] = roster["members"][1]["result"]["required_edits"]["edits"]
    assert edit["path"] == "answer.txt"
    assert roster["members"][1]["result"]["required_edits"]["status"] == "passed"
    [saved] = journal.events(str(workspace), "swarm", batch_id, limit=1)
    assert saved["body"]["foreground_required_edit_paths"] == {"2": ["answer.txt"]}
    assert (workspace / "answer.txt").read_text() == "state=pending\n"
    assert (checkout / "answer.txt").read_text() == "state=done\n"
    assert (checkout / "forbidden.txt").read_text() == "unchanged\n"
    patches = [
        row for worker in journal.streams(str(workspace), "swarm-turn")
        for row in journal.replay(str(workspace), "swarm-turn", worker["id"])
        if row["kind"] == "tool.result" and row["body"]["result"]["tool_name"] == "patch_file"
    ]
    assert len(patches) == 1 and patches[0]["body"]["result"]["success"]


@pytest.mark.parametrize("boundary", ["launch", "edit", "darwin-parent"])
def test_foreground_mixed_swarm_recovers_pinned_engine_and_writer(tmp_path, monkeypatch, boundary):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer
    workspace, checkout = create_workspace(tmp_path)
    prompt = "Delegate the independent edit and review."
    darwin_parent = boundary == "darwin-parent"

    model = MixedSwarm(prompt, darwin_parent=darwin_parent, check_missing_checkout=not darwin_parent)
    pack = tmp_path / "role-pack"
    model.expected_roles = create_specialist_roles(pack)
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        edit_saved = tmp_path / "edit-receipt-saved"
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]),
                   WAIRU_MIXED_SWARM_CUT=boundary, WAIRU_MIXED_SWARM_EDIT_SAVED=str(edit_saved))
        profile = Path(flags[1])
        base = profile.read_text() + f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n'
        settings = ('\n[wairu.swarm_darwin]\nplanning_mode="first"\nreflection_mode="on_failure"\n'
                    'observe_source_reads=true\nmax_tool_attempts=6\n')
        if darwin_parent:
            settings += "\n[wairu.darwin]\nrepl_record_turns=true\nrepl_max_iterations=4\n"
        profile.write_text(base + settings)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        entry = Path(sys.executable).with_name("wairu-next" if darwin_parent else "wairu")
        status, expired, stdout, stderr = fixture.invoke(
            entry, [*flags[:2], "worktree", "create", str(checkout), "--target", "main", "--owns", "answer.txt"],
            env, workspace, 45,
        )
        assert status == 0 and not expired, stderr
        model.assignment = json.loads(stdout)["assignment"]
        engine = "darwin" if darwin_parent else "lite"
        terminal = [*flags[:2], "run", "--engine", engine, "--tui-backend", "avui"]

        def tty(label, command, *options):
            route = [] if darwin_parent and "--resume-turn" in options else ["--provider", "deepseek", "--model", fixture.MODEL]
            return Peer([*command, *terminal, *route, *options], env, workspace, 150, tmp_path / f"{label}.log")

        command = [str(entry)] if darwin_parent else [sys.executable, "-c", CUT_HOST]
        options = [] if darwin_parent else ["--record-turns"]
        with tty("original", command, "--session", "owner", *options) as peer:
            peer.terminal(b"Enter sends")
            grants = " ".join(f"--role {selector}" for selector in model.expected_roles)
            grant = f"/swarm on --worker-engine darwin --worktree {model.assignment} {grants}"
            if boundary == "launch":
                peer.send(f'{grant} --require-edit-path "{model.assignment}=not owned.txt"\r'.encode())
                peer.terminal(b"owned paths")
                assert not model.requests and not journal.streams(str(workspace), "swarm")
            peer.send(f"{grant} --require-edit-path {model.assignment}=answer.txt\r".encode())
            peer.terminal(b"Local swarm on.")
            if boundary == "launch":
                missing = pack.rename(tmp_path / "unavailable-before-admission")
                peer.send((prompt + "\r").encode())
                peer.terminal(b"Cannot bind worker role")
                assert not model.requests and not journal.streams(str(workspace), "coding")
                if pack.exists():
                    pack.rename(tmp_path / "recreated-role-pack")
                missing.rename(pack)
            peer.send((prompt + "\r").encode())
            peer.terminal(b"/allow 1")
            if not darwin_parent:
                assert len(model.requests) == 2, model.failures
            assert not journal.streams(str(workspace), "swarm")
            if darwin_parent:
                peer.kill()
            else:
                peer.send(b"/allow 1\r")
            if boundary == "edit":
                def edit_and_sibling_settled():
                    if not edit_saved.is_file():
                        return False
                    [batch] = journal.streams(str(workspace), "swarm")
                    return read_swarm(journal, str(workspace), batch["id"])["members"][0]["state"] == "completed"

                while not edit_and_sibling_settled():
                    assert peer.process.poll() is None and time.monotonic() < peer.deadline, model.failures
                    if select.select([peer.output], [], [], 0.05)[0]:
                        peer.read("the writer edit and Lite sibling result")
                peer.kill()
            elif boundary == "launch":
                while peer.process.poll() is None:
                    try:
                        peer.read("the recorded process cut")
                    except ValueError:
                        break
                assert peer.process.wait(timeout=5) == -signal.SIGKILL, model.failures

        pack.rename(tmp_path / "previous-role-pack")
        profile.write_text(base + settings.replace("max_tool_attempts=6", "max_tool_attempts=1"))
        if darwin_parent:
            from wairu.sessions.darwin_recording import INTERACTIVE_DARWIN_RECORDING

            [parent] = journal.streams(str(workspace), INTERACTIVE_DARWIN_RECORDING)
            [opening] = journal.events(str(workspace), INTERACTIVE_DARWIN_RECORDING, parent["id"], limit=1)
            scope = opening["body"]["swarm_scope"]
            assert not journal.streams(str(workspace), "swarm") and model.darwin_phases == model.lite_calls == 0
            with tty("reopened", [str(entry)], "--resume-turn", parent["id"]) as peer:
                assert peer.terminal(b"/allow 1", b"Cannot bind worker role") == b"/allow 1"
                peer.send(b"/allow 1\r")
                assert peer.terminal(b"MIXED_WORKERS_VERIFIED", b"Cannot bind worker role") == b"MIXED_WORKERS_VERIFIED"
                peer.terminal(b"tokens: in")
            [batch] = journal.streams(str(workspace), "swarm")
            batch_id = batch["id"]
        else:
            [parent] = journal.streams(str(workspace), "coding")
            history = list(journal.replay(str(workspace), "coding", parent["id"]))
            scope = history[0]["body"]["swarm_scope"]
            assert scope["darwin_worker_policy"]["max_tool_attempts"] == 6
            [admission] = [row for row in history if row["kind"] == "effect.started"]
            batch_id = admission["body"]["proof"]["swarm"]["batch"]
            if boundary == "launch":
                assert not journal.streams(str(workspace), "swarm") and model.darwin_phases == 0
            else:
                assert model.lite_calls == 2 and model.darwin_phases == 3 and (checkout / "answer.txt").read_text() == "state=done\n"
                roster = read_swarm(journal, str(workspace), batch_id)
                assert [row["state"] for row in roster["members"]] == ["completed", "started"]
            with tty("reopened", [str(entry)], "--resume-turn", parent["id"]) as peer:
                if boundary == "edit":
                    peer.terminal(b"swarm_pending")
                    peer.send(b"/swarm on --role wairu/subagents/roles/recovery\r")
                    peer.terminal(b"Local swarm on.")
                    peer.send(f"/swarm recover {batch_id} --generation 1 --member 2\r".encode())
                assert peer.terminal(b"MIXED_WORKERS_VERIFIED", b"contract_changed",
                                     b"Cannot bind worker role") == b"MIXED_WORKERS_VERIFIED"
                peer.terminal(b"tokens: in")
                if boundary == "edit":
                    peer.send(b"/swarm status\r")
                    peer.terminal(b"Granted roles: wairu/subagents/roles/recovery@")
                    peer.send((NEXT_PROMPT + "\r").encode())
                    peer.terminal(b"CURRENT_SWARM_GRANT_VERIFIED")
                    [fresh] = [row for row in journal.streams(str(workspace), "coding") if row["id"] != parent["id"]]
                    while not any(event["kind"] == "turn.closed"
                                  for event in journal.replay(str(workspace), "coding", fresh["id"])):
                        assert peer.process.poll() is None and time.monotonic() < peer.deadline
                        time.sleep(0.05)

        check_completed(model, journal, workspace, checkout, batch_id)
        assert scope["required_worktree_paths"] == {model.assignment: ["answer.txt"]}
        assert scope["roles"] == list(model.selectors)
        assert set(scope["worker_role_bindings"]) == set(model.selectors)
        roles = [member["role"] for member in read_swarm(journal, str(workspace), batch_id)["members"]]
        assert roles[0]["persona"]["id"] == model.expected_roles[0].partition(":")[2]
        assert roles[1]["id"] == model.expected_roles[1] and roles[1]["worktree_assignment"] == model.assignment


@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"], ids=["classic", "next"])
@pytest.mark.parametrize(("writer_engine", "stop"), [
    ("lite", None), ("darwin", None), ("lite", "escalated"), ("darwin", "escalated"),
    ("lite", "cutoff"), ("darwin", "cutoff"),
], ids=["lite", "darwin", "lite-escalated", "darwin-escalated", "lite-cutoff", "darwin-cutoff"])
def test_foreground_swarm_finishes_the_saved_partial_draft(tmp_path, monkeypatch, launcher, writer_engine, stop):
    escalated = stop == "escalated"
    cutoff = stop == "cutoff"
    cut_after_edit = launcher == "wairu-next"
    if cut_after_edit:
        pytest.importorskip("avui")
    from wairu.sessions.coding_receipts import pending_interactive
    from wairu.sessions.journal import JournalConflict, JournalWriter
    from wairu.sessions.swarm_continuations import claim_sources
    from wairu.sessions.swarm_parent import coding_parent_start
    from wairu.sessions.swarm_recovery_view import read_swarm_recovery
    from wairu.sessions.swarm_retry import select_retry_members
    from wairu.sessions.swarm_view import _summary
    from wairu.sessions.swarm_worktrees import _settled_worktree, worktree_binding_digest

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace, checkout = create_workspace(tmp_path)
    prompt = "Delegate the source and its regression file to one worker."
    question = "Should the assertion check the done value?"
    answer = "Yes, assert that the value is done. " if escalated else ""
    follow = answer + "Finish the missing regression without repeating the source edit."
    assignment_follow = answer + "Continue the saved draft and add its missing regression file."
    paths = ["answer.txt", "regression check.txt"]
    partial_answer = "The source edit is verified and the regression is pending. GOAL_COMPLETE"
    clipped_patch = ("clipped-patch", "patch_file", {
        "path": paths[1], "old_string": "", "new_string": "must not execute\n", "expected_revision": "absent",
    })
    if cutoff:
        original_completion = fixture.completion

        def mark_output_cutoff(body, answer):
            mime, payload = original_completion(body, answer)
            if answer == partial_answer:
                assert '"finish_reason": "stop"' in payload
                payload = payload.replace('"finish_reason": "stop"', '"finish_reason": "length"')
            if answer == clipped_patch:
                assert '"finish_reason": "tool_calls"' in payload
                payload = payload.replace('"finish_reason": "tool_calls"', '"finish_reason": "length"')
            return mime, payload

        monkeypatch.setattr(fixture, "completion", mark_output_cutoff)

    class PartialWriter(Script):
        assignment = None
        writer_id = None
        initial_phases = 0
        repair_phases = 0

        def darwin_answer(self, messages, *, repair):
            raw = json.dumps(messages)
            if repair:
                self.repair_phases += 1
                phase = self.repair_phases
            else:
                self.initial_phases += 1
                phase = self.initial_phases
            if phase == 1:
                if repair:
                    assert "previous assignment" in raw and "Verified edits from your partial draft" in raw
                    if cutoff:
                        assert "The previous reply was truncated at the output limit" in raw
                return "Plan:\n1. Read the source.\n2. Apply and check the assigned change.\nReasoning:\nKeep the worktree isolated."
            if phase == 2:
                return "assigned-read", "read_file_lines", {"path": paths[0]}
            if phase == 3:
                if repair:
                    assert "state=done" in raw
                    return "regression", "patch_file", {
                        "path": paths[1], "old_string": "", "new_string": "covers done\n", "expected_revision": "absent",
                    }
                return "edit", "patch_file", {
                    "path": paths[0], "old_string": "state=pending", "new_string": "state=done",
                    "expected_revision": byte_revision(b"state=pending\n"),
                }
            if phase == 4:
                return "verify", "read_file_lines", {"path": paths[1] if repair else paths[0]}
            assert phase == 5 and ("covers done" if repair else "state=done") in raw
            if escalated and not repair:
                return f"Final Answer: Verified the source change.\n\nNEEDS_ESCALATION: {question}"
            if cutoff and not repair:
                return clipped_patch
            return "Final Answer: Verified my assigned file. GOAL_COMPLETE"

        def answer(self, body):
            messages = body["messages"]
            users = [row["content"] for row in messages if row["role"] == "user"]
            if follow in users:
                if feedback := fixture.native_feedback(messages, "follow"):
                    [writer] = json.loads(feedback[-1][1])["members"]
                    assert writer["ok"] and writer["agent_id"] == self.writer_id
                    assert [edit["path"] for edit in writer["required_edits"]["edits"]] == paths[1:]
                    assert [edit["path"] for edit in writer["required_edits"]["retained"]] == paths[:1]
                    return "FINISHED_PARTIAL_DRAFT"
                return "follow", "agent_swarm", {
                    "description": "Finish the saved partial draft", "resume_agent_ids": {self.writer_id: assignment_follow},
                }
            if any(row["role"] == "user" and row["content"] == prompt for row in messages):
                if feedback := fixture.native_feedback(messages, "swarm"):
                    reader, writer = json.loads(feedback[-1][1])["members"]
                    assert reader["ok"] and not writer["ok"] and writer["required_edits"]["missing"] == paths[1:]
                    if escalated:
                        assert question in writer["summary"] and writer["error"] == "subagent requested escalation"
                    if cutoff:
                        assert writer["output_truncated"] and "GOAL_COMPLETE" not in writer["summary"]
                    self.writer_id = writer["agent_id"]
                    if escalated:
                        if stopped := fixture.native_feedback(messages, "premature"):
                            assert "escalation in a new user turn" in stopped[-1][1]
                        else:
                            return "premature", "agent_swarm", {
                                "description": "Try again before the owner answers",
                                "resume_agent_ids": {self.writer_id: "Guess the answer and continue."},
                            }
                    return "RETAINED_PARTIAL_DRAFT"
                return "swarm", "agent_swarm", {
                    "description": "Edit and verify both files", "prompt_template": "{{item}}",
                    "items": ["Confirm the original source is unchanged", "Write changes in the managed checkout"],
                    "member_worktrees": [None, self.assignment],
                    **({"member_engines": ["lite", "darwin"]} if writer_engine == "darwin" else {}),
                }
            if any(assignment_follow in message for message in users):
                if writer_engine == "darwin":
                    return self.darwin_answer(messages, repair=True)
                if feedback := fixture.native_feedback(messages, "regression"):
                    assert 'error' not in json.loads(feedback[-1][1])
                    return "Added the missing regression. GOAL_COMPLETE"
                if feedback := fixture.native_feedback(messages, "rewrite"):
                    assert "preserves the file edit" in feedback[-1][1]
                    return "regression", "patch_file", {
                        "path": paths[1], "old_string": "", "new_string": "covers done\n", "expected_revision": "absent",
                    }
                assert "Verified edits from your partial draft" in users[-1]
                if cutoff:
                    assert "The previous reply was truncated at the output limit" in users[-1]
                return "rewrite", "patch_file", {
                    "path": paths[0], "old_string": "state=done", "new_string": "state=pending",
                    "expected_revision": byte_revision(b"state=done\n"),
                }
            if any(row["role"] == "user" and "Confirm the original source is unchanged" in row["content"] for row in messages):
                return "The original source is unchanged. GOAL_COMPLETE"
            if writer_engine == "darwin":
                return self.darwin_answer(messages, repair=False)
            if fixture.native_feedback(messages, "edit"):
                if escalated:
                    return f"Verified the source change.\n\nNEEDS_ESCALATION: {question}"
                if cutoff:
                    return partial_answer
                return "Both changes are done. GOAL_COMPLETE"
            if fixture.native_feedback(messages, "read"):
                return "edit", "patch_file", {
                    "path": paths[0], "old_string": "state=pending", "new_string": "state=done",
                    "expected_revision": byte_revision(b"state=pending\n"),
                }
            assert paths[1] in json.dumps(messages)
            return "read", "read_file_lines", {"path": paths[0]}

    with fixture.serve(model := PartialWriter()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PROMPT_TOOLKIT_NO_CPR"] = "1"
        entry = Path(sys.executable).with_name(launcher)
        profile = Path(flags[1])
        pinned = profile.read_text().replace("[providers.deepseek]", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"')
        profile.write_text(pinned.replace('thinking="disabled"\n', "")
                           + "\n[wairu.subagents]\nmax_iterations_per_child=1\n"
                           + ('\n[wairu.swarm_darwin]\nplanning_mode="first"\nreflection_mode="on_failure"\n'
                              "observe_source_reads=true\nmax_tool_attempts=6\nfollow_history_bytes=8192\n"
                              if writer_engine == "darwin" else ""))
        status, expired, output, err = fixture.invoke(
            entry, [*flags[:2], "worktree", "create", str(checkout), "--target", "main", "--owns", paths[0],
                    "--owns", paths[1]], env, workspace, 120,
        )
        assert status == 0 and not expired, err
        model.assignment = json.loads(output)["assignment"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        command = [str(entry)]
        marker = tmp_path / "successor-edit-saved"
        if cut_after_edit:
            command = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import next_main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add

async def hold_after_edit(self, kind, key, **body):
    await add(self, kind, key, **body)
    if kind != 'tool.result':
        return
    result = body['result']
    if (result['tool_name'] == 'patch_file' and result['success']
            and result['result']['path'] == {str(checkout / paths[1])!r}):
        Path({str(marker)!r}).touch()
        await asyncio.Event().wait()

RecordedWorkerTurn.add = hold_after_edit
next_main()
"""]
        common = [*flags[:2], "run", "--engine", "lite", "--record-turns", "--provider", "deepseek", "--model", fixture.MODEL]
        args = [*command, *common, "--session", "owner"]
        if launcher == "wairu":
            args.append("--no-tui")
        grant = (f'/swarm on --worktree {model.assignment} --require-edit-path {model.assignment}={paths[0]} '
                 f'--require-edit-path="{model.assignment}={paths[1]}"')
        if writer_engine == "darwin":
            grant += " --worker-engine darwin"
        def approve(peer, number):
            if launcher == "wairu":
                peer.terminal(b"Approve agent_swarm? [y/N]")
                peer.send(b"y\r")
            else:
                peer.terminal(f"/deny {number}".encode())
                peer.send(f"/allow {number}\r".encode())

        with Peer(args, env, workspace, 360 if stop else 210, tmp_path / "terminal.log") as peer:
            peer.terminal(b"wairu [" if launcher == "wairu" else b"Enter sends")
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            peer.send((prompt + "\r").encode())
            peer.terminal(b"regression check.txt")
            approve(peer, 1)
            initial_delivery = peer.terminal(b"RETAINED_PARTIAL_DRAFT", b"Check the route and whether")
            assert initial_delivery == b"RETAINED_PARTIAL_DRAFT", model.failures
            assert (checkout / paths[0]).read_text() == "state=done\n" and not (checkout / paths[1]).exists()
            previous_id = model.writer_id.partition("/")[0]
            plan = read_swarm_recovery(journal, str(workspace), previous_id, [2], conversation="owner")
            [pending] = plan["workers"]
            assert pending["worker_id"] == model.writer_id and pending["required_edit_paths"] == paths[1:]
            if escalated:
                assert pending["owner_input_required"] and (checkout / paths[0]).read_text() == "state=done\n"
                assert pending["owner_question"] == question
                with pytest.raises(ValueError, match="waiting for an answer"):
                    select_retry_members(read_swarm(journal, str(workspace), previous_id), [2], retry_unknown=True)
            if cutoff:
                with pytest.raises(ValueError, match="settled at its output limit"):
                    select_retry_members(read_swarm(journal, str(workspace), previous_id), [2], retry_unknown=True)
            peer.send((follow + "\r").encode())
            approve(peer, 2)
            if cut_after_edit:
                while not marker.is_file():
                    assert peer.process.poll() is None and time.monotonic() < peer.deadline, model.failures
                    if select.select([peer.output], [], [], 0.05)[0]:
                        peer.read("a saved edit in the continued worker")
                peer.kill()
            else:
                outcome = peer.terminal(b"FINISHED_PARTIAL_DRAFT", b"Check the route and whether")
                assert outcome == b"FINISHED_PARTIAL_DRAFT", model.failures
                peer.send(b"/quit\r")

        if cut_after_edit:
            turn = pending_interactive(journal, str(workspace), "owner")
            assert turn and (checkout / paths[1]).read_text() == "covers done\n"
            previous_id = model.writer_id.partition("/")[0]
            [batch] = [row["id"] for row in journal.streams(str(workspace), "swarm") if row["id"] != previous_id]
            if writer_engine == "darwin":
                profile.write_text(profile.read_text().replace("follow_history_bytes=8192", "follow_history_bytes=512"))
            with Peer([str(entry), *common, "--resume-turn", turn], env, workspace, 150,
                      tmp_path / "reopened.log") as peer:
                completed = b"FINISHED_PARTIAL_DRAFT"
                errors = b"Check the route and whether", b"contract_changed"
                outcome = peer.terminal(completed, b"swarm_pending", *errors)
                if outcome == b"swarm_pending":
                    peer.send(f"/swarm recover {batch} --generation 1 --member 1\r".encode())
                    outcome = peer.terminal(completed, *errors)
                assert outcome == completed, model.failures
                peer.send(b"/quit\r")

    previous_id = model.writer_id.partition("/")[0]
    [successor_id] = [row["id"] for row in journal.streams(str(workspace), "swarm") if row["id"] != previous_id]
    reader, writer = read_swarm(journal, str(workspace), previous_id)["members"]
    assert reader["state"] == "completed" and "required_edit" not in reader
    assert writer["state"] == "failed" and writer["result"]["worktree_writes"] == 1
    assert writer["result"]["required_edits"]["missing"] == paths[1:]
    assert (workspace / paths[0]).read_text() == "state=pending\n"
    assert not (workspace / paths[1]).exists()
    assert (checkout / paths[0]).read_text() == "state=done\n"
    assert (checkout / paths[1]).read_text() == "covers done\n"
    assert not model.failures
    [continued] = read_swarm(journal, str(workspace), successor_id)["members"]
    assert continued["state"] == "completed" and continued["agent_id"] == model.writer_id
    assert continued["result"]["worktree_writes"] == 1
    delivered = continued["result"]["required_edits"]
    assert delivered["retained"] == writer["result"]["required_edits"]["edits"]
    assert delivered["edits"][0]["path"] == paths[1] and delivered["edits"][0]["turn_id"] != delivered["retained"][0]["turn_id"]
    assert 'Verified edits retained from the previous assignment · ["answer.txt"]' in _summary(continued)
    [opening] = journal.events(str(workspace), "swarm", previous_id, limit=1)
    altered = {**opening["body"], "foreground_required_edit_paths": {"2": paths[:1]}}
    altered["worktree_binding"] = worktree_binding_digest(altered)
    owner = JournalWriter(journal, str(workspace), altered["session_id"], "swarm", previous_id)
    with journal.transaction() as db, pytest.raises(ValueError, match="Required file edits differ"):
        coding_parent_start(db, owner, altered["parent_effect"], opened=altered)
    [new_opening] = journal.events(str(workspace), "swarm", successor_id, limit=1)
    successor = new_opening["body"]
    [source] = successor["continuations"]
    with journal.transaction() as db, pytest.raises(ValueError, match="Retained file edits differ"):
        _settled_worktree(db, source, continued_paths=(paths, delivered["edits"]))
    if escalated:
        with journal.transaction(write=True) as db, pytest.raises(JournalConflict, match="escalation in a new user turn"):
            claim_sources(db, successor_id, str(workspace), "owner", [source], effect=opening["body"]["parent_effect"],
                          engines=successor.get("member_engines"))
    if writer_engine == "darwin":
        assert writer["engine"] == continued["engine"] == "darwin"
        assert successor["member_engines"][0]["follow_history"]["max_bytes"] == 8192
        assert model.initial_phases == model.repair_phases == 5
        with journal.transaction(write=True) as db, pytest.raises(JournalConflict, match="keep its original worker engine"):
            claim_sources(db, successor_id, str(workspace), "owner", [source], effect=successor["parent_effect"])


@pytest.mark.parametrize(("engine", "boundary", "route"), [
    ("lite", "launch", ()),
    ("lite", "edit", ("--model", f"deepseek:{fixture.MODEL}")),
    ("darwin", "launch", ("--swarm-route", f"deepseek:{fixture.MODEL}")),
    ("darwin", "edit", ()),
])
def test_headless_mixed_swarm_recovers_pinned_engine_and_writer(tmp_path, engine, boundary, route):
    workspace, checkout = create_workspace(tmp_path)
    prompt = "Delegate the independent edit and review."
    model = MixedSwarm(prompt, darwin_parent=engine == "darwin")
    pack = tmp_path / "role-pack"
    model.expected_roles = create_specialist_roles(pack)
    model.check_wrong_role = engine == "lite" and boundary == "launch"
    marker = tmp_path / "cut-ready"
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import JournalWriter
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add_parent, add_worker, record = CodingReceipts.add, RecordedWorkerTurn.add, JournalWriter.record

async def pause():
    Path({str(marker)!r}).touch()
    await asyncio.Event().wait()

async def lite(self, kind, key, **body):
    await add_parent(self, kind, key, **body)
    if {boundary!r} == "launch" and kind == "effect.started" and (body.get("proof") or {{}}).get("swarm"):
        await pause()

async def darwin(self, command, kind, body, **kwargs):
    sequence = await record(self, command, kind, body, **kwargs)
    if {boundary!r} == "launch" and kind == "darwin.checkpoint":
        effect = body.get("darwin_effect") or {{}}
        if effect.get("swarm") and effect["state"] == "started":
            await pause()
    return sequence

async def worker(self, kind, key, **body):
    await add_worker(self, kind, key, **body)
    if ({boundary!r} == "edit" and self.worker.engine and kind == "tool.result"
            and body["result"]["tool_name"] == "patch_file" and body["result"]["success"]):
        await pause()

CodingReceipts.add = lite
JournalWriter.record = darwin
RecordedWorkerTurn.add = worker
main()
"""]
    with fixture.serve(model) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        settings = profile.read_text() + (
            '\n[wairu.swarm_darwin]\nplanning_mode="first"\nreflection_mode="on_failure"\n'
            'observe_source_reads=true\nmax_tool_attempts=6\n'
            f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n'
        )
        profile.write_text(settings)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

        def run(*args):
            return invoke(workspace, env, profile, *args, timeout=120)

        assignment = run("worktree", "create", str(checkout), "--target", "main", "--owns", "answer.txt")
        assert assignment.returncode == 0, assignment.stderr
        model.assignment = json.loads(assignment.stdout)["assignment"]
        args = ["--engine", engine, "--swarm", "--swarm-worktree", model.assignment,
                "--swarm-worker-engine", "darwin", "--swarm-require-edit-path", f"{model.assignment}=answer.txt",
                "--swarm-role", model.expected_roles[0], "--swarm-role", model.expected_roles[1],
                "--allowed-tools", "agent_swarm", "--output-format", "jsonl", *route, "-p", prompt]

        if engine == "lite" and boundary == "launch":
            (checkout / "answer.txt").write_text("not at its base\n")
            invalid = run(*args)
            assert invalid.returncode != 0 and "clean assignment" in invalid.stderr
            assert not model.requests and not journal.streams(str(workspace), "coding")
            (checkout / "answer.txt").write_text("state=pending\n")

        def cut_ready():
            if not marker.is_file():
                return False
            if boundary == "launch":
                return True
            [batch] = journal.streams(str(workspace), "swarm")
            return read_swarm(journal, str(workspace), batch["id"])["members"][0]["state"] == "completed"

        turn = cut(workspace, env, profile, args, cut_ready, cli=launcher, timeout=120)
        if engine == "lite":
            [parent] = journal.streams(str(workspace), "coding")
            assert parent["id"] == turn
            history = list(journal.replay(str(workspace), "coding", turn))
            scope = history[0]["body"]["swarm_scope"]
            [admission] = [row for row in history if row["kind"] == "effect.started"]
            batch_id = admission["body"]["proof"]["swarm"]["batch"]
        else:
            from wairu.sessions.darwin_recording import find_darwin_recording
            from wairu.sessions.swarm_routes import canonical_worker_route

            recording = find_darwin_recording(turn, journal=journal, workspace=str(workspace))
            assert recording is not None
            recording.load()
            scope = recording.opening["swarm_scope"]
            batch_id = recording.extra["darwin_effect"]["swarm"]["batch"]
            if route:
                assert scope["routes"] == [canonical_worker_route(route[1])]
        assert scope["worktree_grants"] == [model.assignment]
        assert scope["required_worktree_paths"] == {model.assignment: ["answer.txt"]}
        assert scope["darwin_worker_policy"]["max_tool_attempts"] == 6
        assert scope["roles"] == list(model.selectors)
        review, writer = [scope["worker_role_bindings"][role] for role in model.selectors]
        assert (review["instructions"], writer["instructions"]) == (REVIEW_INSTRUCTION, WRITER_INSTRUCTION)

        resume = ["--resume-turn", turn, "--output-format", "json"]
        if boundary == "launch":
            assert not journal.streams(str(workspace), "swarm") and not model.darwin_phases and not model.lite_calls
            if engine == "darwin":
                resume.extend(("--swarm-retry", batch_id))
        else:
            assert (checkout / "answer.txt").read_text() == "state=done\n"
            roster = read_swarm(journal, str(workspace), batch_id)
            assert [row["state"] for row in roster["members"]] == ["completed", "started"]
            assert model.lite_calls == 2 and model.darwin_phases == 3
            resume.extend(("--swarm-retry", f"{batch_id} --generation 1 --member 2"))
        profile.write_text(settings.replace("max_tool_attempts=6", "max_tool_attempts=1"))
        pack.rename(tmp_path / "previous-role-pack")
        completed = run(*resume)
        assert completed.returncode == 0, (completed.stdout, completed.stderr, model.failures)
        final = json.loads(completed.stdout)
        assert final["response"] == "MIXED_WORKERS_VERIFIED"
        check_completed(model, journal, workspace, checkout, batch_id)
        roles = [member["role"] for member in read_swarm(journal, str(workspace), batch_id)["members"]]
        assert roles[0]["persona"]["id"] == model.expected_roles[0].partition(":")[2]
        assert roles[1]["id"] == model.expected_roles[1] and roles[1]["worktree_assignment"] == model.assignment
        calls = len(model.requests)
        replayed = run(*resume[:4])
        assert replayed.returncode == 0 and json.loads(replayed.stdout) == final
        assert len(model.requests) == calls
