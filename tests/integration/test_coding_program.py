"""Run native SDK programs through an attached reviewer and two coordinator cuts."""

import json
import os
import signal
import sys
import threading
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import pytest

import wairu
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import CoordinatorBusy, SessionJournal
from wairu.sessions.program_sandbox import ProgramFailure, program_runtime
from wairu.sessions.turn_cancellation import queue_cancel
from wairu.sessions.workflow_views import workflow_graph
from wairu.sessions.workflows import WorkflowApprovalError, Workflows

PROMPT = "Use a program to incorporate the saved evidence in the report."
CALL_ID = "program-original"
SOURCE = """\
evidence = tools.read_file_lines(path="evidence.txt")
tools.patch_file(path="note.txt", old_string="Pending", new_string=evidence["text"])
return {"summary": evidence["text"]}
"""
HARNESS = """\
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def cut(self, command, kind, body, **kwargs):
    if os.getenv("PROGRAM_CUT") and kind == "step.finished" and body["step"] == "program:2":
        os.killpg(os.getpid(), signal.SIGKILL)
    return await record(self, command, kind, body, **kwargs)

JournalWriter.record = cut
main()
"""


@pytest.fixture
async def sandbox():
    try:
        return await program_runtime()
    except ProgramFailure as exc:
        if os.getenv("WAIRU_REQUIRE_PROGRAM_SANDBOX") == "1":
            raise
        pytest.skip(str(exc))


@pytest.mark.skipif(os.name != "posix", reason="requires a POSIX terminal and process-kill fixtures")
@pytest.mark.parametrize("cancel", [False, True], ids=["resume", "cancel"])
def test_coding_program_keeps_native_approvals_and_turn_authority(tmp_path, monkeypatch, sandbox, cancel):
    pytest.importorskip("openai")
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as transport
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    directory = workspace / "source"
    directory.mkdir(parents=True)
    evidence = directory / "evidence.txt"
    evidence.write_text("Verified evidence.\n")
    note = directory / "note.txt"
    note.write_text("Pending\n")

    class Model:
        def __init__(self):
            self.requests = []
            self.primary = 0
            self.failures = []
            self.lock = threading.Lock()

        def answer(self, body):
            messages = body["messages"]
            if transport.TITLE in json.dumps(messages) and not body.get("tools"):
                return "Program recovery fixture"
            self.primary += 1
            if self.primary == 1:
                tools = {row["function"]["name"]: row["function"] for row in body.get("tools", [])}
                grants = ["files.patch_file", "files.read_file_lines"]
                if tools["run_program"]["parameters"]["properties"]["tools"]["items"]["enum"] != grants:
                    raise ValueError("The model did not receive the exact current native binding grants")
                return CALL_ID, "run_program", {"path": "source", "source": SOURCE, "tools": grants, "max_calls": 2}
            exchanges = transport.native_feedback(messages, CALL_ID)
            if self.primary != 2 or len(exchanges) != 2 or exchanges[0] != ("call", "run_program"):
                raise ValueError("The original program receipt did not return once as native tool feedback")
            kind, payload, error = exchanges[1]
            if isinstance(payload, str):
                payload = json.loads(payload)
            if kind != "reply" or error or payload["value"] != {"summary": "Verified evidence."}:
                raise ValueError("The model received a changed program result")
            if not payload["workflow"] or payload["state"] != "completed" or payload["count"] != 2:
                raise ValueError("Missing native program lineage")
            return "The program wrote the verified report."

    wrapper = tmp_path / "wairu"
    wrapper.write_text(f"#!{sys.executable}\n" + HARNESS)
    wrapper.chmod(0o700)
    model = Model()
    with transport.serve(model) as endpoint:
        env, _ = transport.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = tmp_path / "wairu.toml"
        config.write_text(config.read_text().replace('tool_loop="coding"', 'tool_loop="coding"\nprogram_tools=true'))
        command = [str(wrapper), "--config", str(config)]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        store = Workflows(journal, workspace)

        def cli(*args, code=0):
            result, expired, output, errors = transport.invoke(
                wrapper, [*command[1:], *args], env, workspace, 25,
            )
            assert not expired and result == code, (output + errors).decode(errors="replace")
            return json.loads(output) if output else None

        base = [
            *command, "run", "--engine", "lite", "--provider", "deepseek", "--model", transport.MODEL,
            "--tui-backend", "avui",
        ]
        with Peer([*base, "--record-turns", "--session", "owner"], env, workspace, 60, tmp_path / "open.log") as term:
            term.terminal(b"Enter sends")
            term.send(PROMPT.encode() + b"\r")
            term.terminal(b"/allow ")
            [run] = store.list(5)
            workflow = run["id"]
            turn_id = run["plan"]["program_owner"]["turn"]
            assert run["plan"]["version"] == 13 and run["plan"]["program_runtime"] == sandbox
            assert set(run["steps"]) == {"program"}
            assert run["steps"]["program"]["state"] == "awaiting_approval"
            original_approval = run["steps"]["program"]["approval"]
            term.terminal(original_approval.encode())
            [proposal] = cli("turn", "show", turn_id)["calls"]
            assert proposal["id"] == CALL_ID and proposal["program_workflow"] == workflow
            cli("workflow", "run", workflow, code=2)
            term.send(f"/allow {original_approval}\r".encode())
            term.terminal(b"patch_file \xc2\xb7 /allow ")
            offer = store.show(workflow)["steps"]["program:2"]
            replacement_command = f"/allow {offer['approval']}".encode()
            term.terminal(offer["approval"].encode())
            assert offer["state"] == "awaiting_approval" and "+Verified evidence." in offer["request"]["diff"]
            assert note.read_text() == "Pending\n" and model.primary == 1
            if cancel:
                status = cli("turn", "show", turn_id)
                queue_cancel(journal, str(workspace), turn_id, uuid4().hex, status["through_seq"])
                term.terminal(b"Turn cancelled and archived")
                assert cli("workflow", "approval", workflow, "program:2", offer["approval"])["state"] == "withdrawn"
                view = workflow_graph(store, workflow, shared=True)
                assert view["state"] == "cancelled" and view["owner_stopped"]
                assert view["coding_turn"] == {"id": turn_id, "model_step": 0}
                cli("workflow", "decide", workflow, offer["approval"], "approve", code=2)
                assert note.read_text() == "Pending\n" and model.primary == 1 and not model.failures
                term.send(b"/quit\r")
                assert term.process.wait(timeout=15) == 0
                return
            term.kill()

        evidence.write_text("An input changed after approval review.\n")
        with Peer([*base, "--resume-turn", turn_id], {**env, "PROGRAM_CUT": "1"}, workspace, 60,
                  tmp_path / "cut.log") as term:
            term.terminal(replacement_command)
            term.send(f"/allow {original_approval}\r".encode())
            term.terminal(b"No matching pending decision")
            assert store.show(workflow)["steps"]["program:2"]["approval"] == offer["approval"]
            assert note.read_text() == "Pending\n"
            cli("workflow", "decide", workflow, offer["approval"], "approve")
            assert term.process.wait(timeout=20) == -signal.SIGKILL
        assert note.read_text() == "Verified evidence.\n" and model.primary == 1
        assert store.show(workflow)["steps"]["program:2"]["state"] == "running"

        with Peer([*base, "--resume-turn", turn_id], env, workspace, 60, tmp_path / "resume.log") as term:
            term.terminal(b"The program wrote the verified report.")
            turn = CodingReceipts(journal, str(workspace), turn_id)
            deadline = monotonic() + 8
            turn.load()
            while turn.closed is None:
                assert term.process.poll() is None and monotonic() < deadline, "Recovered reply did not settle"
                sleep(.02)
                turn.load()
            term.send(b"/quit\r")
            assert term.process.wait(timeout=15) == 0
        assert model.primary == 2 and not model.failures
        settled = store.show(workflow)
        assert settled["steps"]["program:2"]["call_id"] == offer["call_id"]
        assert settled["steps"]["program:2"]["recovery"] == "post_image_observed"
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), turn_id, parent=stream["parent"])
        turn.load()
        result = turn.results[f"0/{CALL_ID}"]["result"]["result"]
        assert turn.closed and result["workflow"] == workflow and result["through_seq"] == settled["through_seq"]


async def test_program_bindings_respect_the_active_native_tool_catalog(tmp_path):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.sessions.coding_program import prepare_program_host, program_definition

    plugin = FilesPlugin({})
    await plugin.initialize()
    entries = [(definition, None) for definition in plugin.get_tools()]
    allowed = {"run_program", "read_file_lines"}
    host = await prepare_program_host({}, str(tmp_path), entries, allowed.__contains__, None)
    assert list(host.tools) == ["files.read_file_lines"]
    schema = program_definition(host.tools).parameters
    assert schema["properties"]["tools"]["items"]["enum"] == ["files.read_file_lines"]
    assert await prepare_program_host({}, str(tmp_path), entries, {"run_program"}.__contains__, None) is None


async def test_program_approval_adopts_the_durable_decision_after_a_busy_lease():
    from wairu.sessions.coding_program import _decide

    class RacingApproval:
        attempts = 0

        async def decide_receipt(self, workflow, digest, approved, *, step):
            assert (workflow, digest, approved, step) == ("workflow", "offer", True, "program:2")
            self.attempts += 1
            if self.attempts == 1:
                raise CoordinatorBusy("The companion holds the approval lease")
            raise WorkflowApprovalError("conflict", "The companion denied this offer")

        def approval_status(self, workflow, digest, *, step):
            return {"state": "pending" if self.attempts < 2 else "denied"}

    async def approve(step, record):
        return True

    store = RacingApproval()
    await _decide(store, "workflow", "program:2", {"approval": "offer"}, approve)
    assert store.attempts == 2
