import json

from typer.testing import CliRunner

from wairu.cli.main import app
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import TraceRecorder, inspect_trace_command


async def test_tool_repetition_reports_only_equal_settled_results_and_scoped_receipts(tmp_path, monkeypatch):
    workspace = str(tmp_path)
    journal = SessionJournal(tmp_path / "journal")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("wairu.sessions.trace_loops.default_journal", lambda: journal)
    turn = CodingReceipts(journal, workspace, parent="owner")
    await turn.open_interactive(llmcore_session_id="owner", display_prompt="Private prompt")

    for step in range(5):
        calls = [
            {"id": f"r{step}", "name": "read_file_lines", "arguments": {"path": "private filename"}},
            {"id": f"x{step}", "name": "private_extension", "arguments": {"key": "private argument"}},
        ]
        await turn.add("attempt.settled", str(step), step=step, calls=calls)
        if step == 4:
            break
        for call in calls:
            name, wire = call["name"], call["id"]
            value = "private revised data" if step == 1 and name == "read_file_lines" else "private result"
            await turn.add_call("tool.result", step, wire, executed=True, pending=None,
                                result={"tool_name": name, "call_id": wire, "success": True, "result": value})

    capture = tmp_path / "record of run.jsonl"
    TraceRecorder(capture, turn_id=turn.id).close(0)
    runner = CliRunner()
    explicit = runner.invoke(app, ["trace", "loops", "--turn", turn.id])
    selected = runner.invoke(app, ["trace", "loops", str(capture)])
    assert explicit.exit_code == selected.exit_code == 0, (explicit.output, selected.output)
    assert "private" not in explicit.output and "sha256" not in explicit.output
    report = json.loads(explicit.output)
    assert report == json.loads(selected.output)
    assert report["state"] == "open" and report["journal_tail"] == turn.tail and report["stop"] is None
    assert report["coverage"] == {"proposed": 10, "settled": 8, "comparable": 8}
    private, read = report["repeats"]
    assert private["tool"] == "other" and len(private["calls"]) == 4
    assert read["tool"] == "read_file_lines" and read["outcome"] == "succeeded"
    assert [(row["step"], row["invocation"], row["result_sequence"]) for row in read["calls"]] == [
        (step, 1, turn.result_sequences[turn.call_key(step, f"r{step}")]) for step in (0, 2, 3)
    ]
    assert "3 equal succeeded outcomes" in inspect_trace_command("loops", conversation="owner")

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    denied = runner.invoke(app, ["trace", "loops", str(capture)])
    assert denied.exit_code != 0 and "No recorded turn in this workspace" in denied.output
