"""An operator stop survives loss of the recorded mixed swarm coordinator."""

import json
import signal
import sys
from pathlib import Path

import pytest

import wairu
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_lineage import inspect_swarm_lineage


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
    package_root = str(Path(wairu.__file__).resolve().parents[1])
    launcher.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {package_root!r})\n"
        "from wairu.cli.main import main\nmain()\n"
    )
    launcher.chmod(0o700)
    fixture = tmp_path / cut
    result = run_arm("wairu", str(launcher), "installed fixture", fixture, 50, cut=cut)
    assert result["pass"], result
    evidence = json.loads((fixture / "evidence.json").read_text())
    member = evidence["roster"]["members"][0]
    journal = SessionJournal(fixture / "home/.local/share/wairu/journal")
    report = inspect_swarm_lineage(journal, str(fixture / "workspace"), member["agent_id"])
    original, continued = report["positions"]
    assert report["head"] == member["id"]
    assert original["batch_id"] == evidence["original_batch"] and original["parent"]["kind"] == "coding"
    assert continued["batch_id"] == evidence["mixed_batch"] and continued["parent"]["turn_id"] == evidence["turn"]
    assert continued["continued_from"]["batch_id"] == original["batch_id"]
    [receipt] = [entry for entry in continued["batch_events"] if entry["kind"] == "member.result"]
    assert receipt["generation"] == 1
    assert all(entry["member"] == position["member"]
               for position in (original, continued) for entry in position["worker_events"])
