"""Verify startup failures from the installed autonomous CLI."""

import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script

CLI = [sys.executable, "-c", "from wairu.cli.main import main; main()"]


@pytest.mark.parametrize("engine", ["darwin", "lite", "auto"])
def test_fly_names_invalid_storage_without_running_an_iteration(tmp_path, engine):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = Script()
    with replacement.serve(provider) as endpoint:
        env, profile = _bad_storage(tmp_path, endpoint)
        result = _invoke(workspace, env, profile, "fly", "Check the workspace", "--engine", engine,
                         "--max-iterations", "1")
        _assert_storage_diagnostic(result)
        assert not provider.requests
        assert not list((Path(env["XDG_DATA_HOME"]) / "wairu" / "state").rglob("*.json"))


def test_research_startup_failure_preserves_saved_study_on_resume(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    report = workspace / "report.md"
    provider = Script()
    with replacement.serve(provider) as endpoint:
        env, profile = _bad_storage(tmp_path, endpoint)
        base = ["research", "Check what was observed", "--engine", "darwin"]
        initial = _invoke(workspace, env, profile, *base, "--depth", "shallow", "--output", str(report))
        _assert_storage_diagnostic(initial)
        [checkpoint] = Path(env["XDG_DATA_HOME"], "wairu", "state", "fly").glob("*.json")
        before = checkpoint.read_bytes()
        resumed = _invoke(workspace, env, profile, *base, "--resume")
        _assert_storage_diagnostic(resumed)
        assert checkpoint.read_bytes() == before
        assert not report.exists() and not provider.requests


def _bad_storage(tmp_path, endpoint):
    env, _ = replacement.configure("wairu", tmp_path, endpoint)
    env["NO_PROXY"] = "127.0.0.1"
    profile = tmp_path / "wairu.toml"
    profile.write_text(profile.read_text().replace(
        '[storage.vector]\ntype=""',
        '[storage.vector]\ntype="pgvector"\ndb_url="bogus://user:fixture-password@localhost/test"',
    ))
    return env, profile


def _invoke(workspace, env, profile, *arguments):
    return subprocess.run([*CLI, "--config", str(profile), *arguments], cwd=workspace, env=env,
                          capture_output=True, text=True, timeout=30)


def _assert_storage_diagnostic(result):
    output = result.stdout + result.stderr
    assert result.returncode == 2, output
    assert "llmcore rejected storage configuration" in output and "storage.vector.db_url" in output
    assert "model attempt admission" not in output and "fixture-password" not in output
