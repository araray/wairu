"""Drive headless native programs through a real provider and external decisions."""

import json
import os
import signal
import sys
import threading
from pathlib import Path

import pytest

import wairu
from tests.integration.test_coding_program import CALL_ID, HARNESS, PROMPT, SOURCE
from wairu.sessions.journal import SessionJournal
from wairu.sessions.program_sandbox import ProgramFailure, program_runtime
from wairu.sessions.workflows import Workflows


@pytest.fixture
async def sandbox():
    try:
        return await program_runtime()
    except ProgramFailure as exc:
        if os.getenv("WAIRU_REQUIRE_PROGRAM_SANDBOX") == "1":
            raise
        pytest.skip(str(exc))


@pytest.mark.skipif(os.name != "posix", reason="exercises independent processes and a kill after a native effect")
@pytest.mark.parametrize("mode", ["unmetered", "guarded", "deny-all", "unrecorded", "unavailable"])
def test_headless_program_admission_and_exact_external_decisions(tmp_path, monkeypatch, sandbox, mode):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as transport

    workspace = tmp_path / "workspace"
    source = workspace / "source"
    source.mkdir(parents=True)
    evidence, note = (source / name for name in ("evidence.txt", "note.txt"))
    evidence.write_text("Verified evidence.\n")
    note.write_text("Pending\n")
    tools = ["files.patch_file", "files.read_file_lines"]
    active = mode in {"unmetered", "guarded"}
    final_text = "The headless program wrote the verified report."

    class Model:
        def __init__(self):
            self.requests = []
            self.failures = []
            self.lock = threading.Lock()

        def answer(self, body):
            if len(self.requests) == 1:
                native = {tool["function"]["name"]: tool["function"] for tool in body.get("tools", [])}
                if not active:
                    if "run_program" in native:
                        raise ValueError("Program became visible outside its recorded approval policy")
                    return "No program was offered."
                if native["run_program"]["parameters"]["properties"]["tools"]["items"]["enum"] != tools:
                    raise ValueError("Unexpected program bindings at provider dispatch")
                return CALL_ID, "run_program", {"path": "source", "source": SOURCE, "tools": tools, "max_calls": 2}
            exchange = transport.native_feedback(body["messages"], CALL_ID)
            if len(self.requests) != 2 or len(exchange) != 2 or exchange[0] != ("call", "run_program"):
                raise ValueError("Unexpected retry or changed enclosing wire call")
            kind, value, error = exchange[1]
            if isinstance(value, str):
                value = json.loads(value)
            if (
                kind != "reply" or error or value.get("state") != "completed"
                or value.get("value") != {"summary": "Verified evidence."}
            ):
                raise ValueError("A program result departed from the originating evidence")
            return json.dumps({"report": final_text}) if mode == "guarded" else final_text

    model = Model()
    launcher = tmp_path / "wairu"
    harness = HARNESS
    if mode == "unavailable":
        harness = harness.replace("\nmain()\n", f"""
from pathlib import Path
from wairu.sessions import program_sandbox
program_sandbox._BWRAP = Path({str(tmp_path / "missing-bwrap")!r})
main()
""")
    launcher.write_text(f"#!{sys.executable}\n" + harness)
    launcher.chmod(0o700)
    with transport.serve(model) as endpoint:
        env, _ = transport.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        config.write_text(config.read_text().replace('tool_loop="coding"', 'tool_loop="coding"\nprogram_tools=true'))
        route = (
            "--provider", "deepseek", "--model", transport.MODEL, "--engine", "lite",
            "--permission-mode", "deny-all" if mode == "deny-all" else "approve-all",
            "--allowed-tools", "run_program,patch_file",
        )
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        store = Workflows(journal, workspace)

        def cli(*args, status=0, cut=False, lines=False):
            code, expired, stdout, stderr = transport.invoke(
                launcher, ["--config", str(config), *args], {**env, **({"PROGRAM_CUT": "1"} if cut else {})},
                workspace, 45,
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            if lines:
                return [json.loads(line) for line in stdout.splitlines()]
            return json.loads(stdout) if stdout else None

        budget = (
            cli("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"] if mode == "guarded" else None
        )
        batch = (*route, "-p", PROMPT, "--output-format", "jsonl")
        if mode != "unrecorded":
            batch = (*batch, "--record-turn")
        if budget:
            schema = tmp_path / "response.json"
            schema.write_text(json.dumps({
                "type": "object", "required": ["report"], "additionalProperties": False,
                "properties": {"report": {"type": "string"}},
            }))
            batch = (*batch, "--budget", budget, "--response-schema", str(schema))
        first = cli(*batch, status=5 if active else 0, lines=True)
        assert [frame["seq"] for frame in first] == list(range(1, len(first) + 1))
        if not active:
            assert first[-1]["result"]["response"] == "No program was offered."
            capabilities = [frame for frame in first if frame["type"] == "program.admitted"]
            if mode == "unavailable":
                [capability] = capabilities
                assert not capability["available"] and not capability["bindings"]
                turn = first[-1]["result"]["turn_id"]
                assert cli("turn", "show", turn)["program_capability"] == {"state": "unavailable", "bindings": []}
            else:
                assert not capabilities
            assert len(model.requests) == 1 and not model.failures and note.read_text() == "Pending\n"
            return
        pending = first[-1]
        assert (pending["type"], pending["status"], pending["exit_code"]) == ("result", "approval_required", 5)
        turn, offer = pending["turn_id"], pending["approval"]
        workflow = offer["workflow_id"]
        [effect] = [frame for frame in first if frame["type"] == "tool.started"]
        assert effect["workflow_id"] == workflow and effect["call_id"] == CALL_ID
        [capability] = [frame for frame in first if frame["type"] == "program.admitted"]
        assert capability["available"] and capability["bindings"] == tools
        assert cli("turn", "show", turn)["program_capability"] == {"state": "available", "bindings": tools}
        assert "tools.read_file_lines" not in json.dumps(first) and len(model.requests) == 1
        run = store.show(workflow)
        assert run["plan"]["program_runtime"] == sandbox and list(run["steps"]) == ["program"]
        assert offer["step"] == "program" and offer["tool"] == "run_program"
        cli("workflow", "run", workflow, status=2)

        resume = (*route, "--resume-turn", turn, "--output-format", "json")
        repeated = cli(*resume, status=5)
        assert repeated == {"turn_id": turn, "state": "program_approval_pending", "approval": offer}
        assert store.show(workflow)["through_seq"] == run["through_seq"] and len(model.requests) == 1
        cli("workflow", "decide", workflow, offer["digest"], "approve")

        pending = cli(*resume, status=5)["approval"]
        assert pending["workflow_id"] == workflow and pending["step"] == "program:2"
        assert pending["tool"] == "files.patch_file" and pending["digest"] != offer["digest"]
        preview = cli("workflow", "approval", workflow, pending["step"], pending["digest"], "--review")
        assert "+Verified evidence." in preview["request"]["diff"] and note.read_text() == "Pending\n"
        evidence.write_text("Evidence changed before execution.\n")
        cli("workflow", "decide", workflow, pending["digest"], "approve")
        cli(*resume, status=-signal.SIGKILL, cut=True)
        assert note.read_text() == "Verified evidence.\n" and len(model.requests) == 1

        final = cli(*resume)
        if budget:
            assert final["structured_response"] == {"report": final_text}
            assert final["response_validation"]["status"] == "valid"
        else:
            assert final["response"] == final_text
        assert final["turn_id"] == turn and cli(*resume) == final
        child = store.show(workflow)["steps"]["program:2"]
        assert child["recovery"] == "post_image_observed" and child["call_id"] == preview["call_id"]
        assert len(model.requests) == 2 and not model.failures
        if budget:
            assert final["budget_id"] == budget
            settled = cli("budget", "show", budget, "--attempts")["attempts"]
            assert [row["state"] for row in settled] == ["settled", "settled"]
