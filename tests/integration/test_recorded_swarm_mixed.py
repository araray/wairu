"""An operator stop survives loss of the recorded mixed swarm coordinator."""

import signal
import sys
from pathlib import Path

import pytest

import wairu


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
    result = run_arm("wairu", str(launcher), "installed fixture", tmp_path / cut, 50, cut=cut)
    assert result["pass"], result
