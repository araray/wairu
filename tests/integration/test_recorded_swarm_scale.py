"""Grade twelve members across a cold, rate-limited guarded swarm recovery."""

import os
import sys
from pathlib import Path

import pytest

import wairu


@pytest.mark.skipif(os.name != "posix", reason="requires killing the original AVUI host")
def test_twelve_members_preserve_budget_worktrees_and_backoff_across_restart(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_swarm_scale import run_trial

    launcher = tmp_path / "wairu"
    installed = str(Path(wairu.__file__).resolve().parents[1])
    launcher.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {installed!r})\n"
        "from wairu.cli.main import main\nmain()\n"
    )
    launcher.chmod(0o700)
    report = run_trial(str(launcher), tmp_path / "trial")
    assert report["pass"] and len(report["scores"]) == 11
