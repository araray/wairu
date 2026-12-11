"""An operator stop survives loss of the recorded mixed swarm coordinator."""

import inspect
import json
import signal
import sys
from pathlib import Path

import pytest

import wairu
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_lineage import inspect_swarm_lineage
from wairu.sessions.swarm_timeline import inspect_swarm_timeline


@pytest.mark.parametrize("cut", ["crash-stopped", "crash-with-sibling"])
def test_recorded_mixed_parent_seals_after_a_durable_selected_stop(tmp_path, monkeypatch, cut):
    if not hasattr(signal, "SIGSTOP"):
        pytest.skip("Requires suspending the original coordinator before issuing a stop")
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from replacement_swarm_mixed import run_arm

    launcher = tmp_path / "wairu"
    trace_dir = tmp_path / "worker captures"
    trace_dir.mkdir()
    package_root = str(Path(wairu.__file__).resolve().parents[1])
    launcher.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {package_root!r})\n"
        "from wairu.cli.main import main\n"
        "if sys.argv[3:4] == ['run']:\n"
        f"    sys.argv.extend(['--trace-dir', {str(trace_dir)!r}, '--trace-workers', '--trace-context'])\n"
        "main()\n"
    )
    launcher.chmod(0o700)
    fixture = tmp_path / cut
    result = run_arm("wairu", str(launcher), "installed fixture", fixture, 50, cut=cut)
    assert result["pass"], result
    evidence = json.loads((fixture / "evidence.json").read_text())
    member = evidence["roster"]["members"][0]
    journal = SessionJournal(fixture / "home/.local/share/wairu/journal")
    workspace = str(fixture / "workspace")
    stopped = inspect_swarm_timeline(journal, workspace, evidence["mixed_batch"], member=3)
    [stop] = stopped["stop_requests"]
    assert stop["requested_at"] == evidence["stop"]["requested_at"]
    assert (stop["generation"], stop["member"], stop["state"]) == (1, 3, "unconfirmed")
    assert "start_sequence" in stop and "result_sequence" not in stop
    assert ("close_sequence" in stop if cut == "crash-stopped" else "successor_sequence" in stop)
    paths = list(trace_dir.glob(f"swarm-{evidence['mixed_batch']}-1-*.jsonl"))
    assert paths
    report = inspect_swarm_lineage(journal, workspace, member["agent_id"], captures=paths)
    original, continued = report["positions"]
    assert report["head"] == member["id"]
    assert original["batch_id"] == evidence["original_batch"] and original["parent"]["kind"] == "coding"
    assert continued["batch_id"] == evidence["mixed_batch"] and continued["parent"]["turn_id"] == evidence["turn"]
    assert "stop_requests" not in continued
    assert continued["continued_from"]["batch_id"] == original["batch_id"]
    [receipt] = [entry for entry in continued["batch_events"] if entry["kind"] == "member.result"]
    assert receipt["generation"] == 1
    assert all(entry["member"] == position["member"]
               for position in (original, continued) for entry in position["worker_events"])
    opening = next(entry for entry in continued["worker_events"] if entry["kind"] == "attempt.started")
    [observation] = opening["observed_in"]
    prefix = observation["input_basis"]["prefix"]
    source = next(row["body"]["result"] for row in journal.replay(str(fixture / "workspace"), "swarm", original["batch_id"])
                  if row["seq"] == continued["continued_from"]["result_sequence"])
    assert prefix == {"source": "continued_worker", "messages": source["transcript"]["messages"]}
    [route] = observation["routes"]
    from llmcore.routing.context_manifest import AttemptContextPolicy

    history = route["prepared_inputs"]["history"]
    if "history_probes" in inspect.signature(AttemptContextPolicy).parameters:
        assert len(history) == prefix["messages"] and all(item["status"] == "matched" for item in history)
        assert any(item["request_position"] is not None for item in history)
    else:
        assert history is None
