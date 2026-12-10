"""Verify startup failures from the installed autonomous CLI."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script

CLI = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
BAD_VECTOR_PROFILE = '[storage.vector]\ntype="pgvector"\ndb_url="bogus://user:fixture-password@localhost/test"'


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


def test_rejected_research_launch_leaves_room_for_a_normal_retry(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    report = workspace / "report.md"
    marker = workspace / "hook-observed-study"
    provider = Script()
    with replacement.serve(provider) as endpoint:
        env, profile = _bad_storage(tmp_path, endpoint)
        state_dir = Path(env["XDG_DATA_HOME"], "wairu", "state", "fly")
        hook = (
            "import json, os, sys; from pathlib import Path; "
            "[item] = Path(sys.argv[1]).glob('*.json'); state = json.loads(item.read_bytes()); "
            "assert state['phase'] == 'research_started'; "
            "assert state['session_id'] == os.environ['WAIRU_SESSION_ID']; "
            "Path(sys.argv[2]).write_text(state['session_id'])"
        )
        rejected_profile = profile.read_text() + "\n[wairu.hooks]\nsession_start = " + json.dumps(
            [sys.executable, "-c", hook, str(state_dir), str(marker)],
        ) + "\n"
        profile.write_text(rejected_profile)
        base = ["research", "Check what was observed", "--engine", "lite", "--depth", "shallow",
                "--max-iterations", "1", "--output", str(report)]
        initial = _invoke(workspace, env, profile, *base)
        _assert_storage_diagnostic(initial)
        assert not list(state_dir.glob("*.json")) and not marker.exists() and not provider.requests

        profile.write_text(rejected_profile.replace(BAD_VECTOR_PROFILE, '[storage.vector]\ntype=""'))
        retried = _invoke(workspace, env, profile, *base)
        assert retried.returncode == 0, retried.stdout + retried.stderr
        assert "Wairu route verified" in report.read_text()
        [checkpoint] = state_dir.glob("*.json")
        saved = checkpoint.read_bytes()
        state = json.loads(saved)
        assert marker.read_text() == state["session_id"] and state["extra"]["research_last_delivery"] is True
        requests = len(provider.requests)

        profile.write_text(rejected_profile)
        another = _invoke(workspace, env, profile, "research", "A different proposed study")
        _assert_storage_diagnostic(another)
        assert checkpoint.read_bytes() == saved and len(provider.requests) == requests


def test_research_startup_failure_preserves_a_study_admitted_before_planning(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    report = workspace / "report.md"
    waiting, release = Event(), Event()
    provider = Script()

    def wait_for_cut():
        waiting.set()
        release.wait(25)
        return "Plan:\n1. Review the recorded observations."

    provider.answer = lambda _body: wait_for_cut
    with replacement.serve(provider) as endpoint:
        env, profile = _bad_storage(tmp_path, endpoint)
        rejected_profile = profile.read_text()
        profile.write_text(rejected_profile.replace(BAD_VECTOR_PROFILE, '[storage.vector]\ntype=""'))
        base = ["research", "Check what was observed", "--engine", "auto"]
        launch = [*CLI, "--config", str(profile), *base, "--depth", "medium", "--output", str(report)]
        with subprocess.Popen(launch, cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                assert waiting.wait(20) and process.poll() is None
                [checkpoint] = Path(env["XDG_DATA_HOME"], "wairu", "state", "fly").glob("*.json")
                before = checkpoint.read_bytes()
                state = json.loads(before)
                extra = state["extra"]
                assert extra["execution_engine"] == "darwin" and extra["research_run"]["output"] == str(report)
                assert extra["darwin_model_attempts"]["started"] == 1 and state["iteration"] == 0
                [request] = provider.requests
                assert "strategic planning agent" in json.dumps(request["body"])
            finally:
                if process.poll() is None:
                    process.kill()
                release.set()
                process.communicate(timeout=5)

        profile.write_text(rejected_profile)
        wrong_engine = _invoke(workspace, env, profile, "research", "Check what was observed",
                               "--engine", "lite", "--resume")
        assert wrong_engine.returncode == 2 and "original engine" in wrong_engine.stdout
        resumed = _invoke(workspace, env, profile, *base, "--resume")
        _assert_storage_diagnostic(resumed)
        assert checkpoint.read_bytes() == before
        assert not report.exists() and len(provider.requests) == 1 and not provider.failures


def test_darwin_fly_resumes_the_original_route_after_a_settled_edit(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target = workspace / "candidate.txt"
    target.write_text("BEFORE\n")
    held, release = Event(), Event()
    original, alternate = Script(), Script()
    edit = {"path": target.name, "old_string": "BEFORE", "new_string": "AFTER"}
    goal = "Update candidate.txt and verify the exact result."

    def hold_after_edit():
        held.set()
        release.wait(30)
        return "Final Answer: Original process prepared to finish."

    def first_turn(body):
        if target.read_text() == "AFTER\n":
            return hold_after_edit
        system = body["messages"][0]["content"].lower()
        if "strategic planning agent" in system:
            return "1. Patch the fixture after approval.\n2. Verify the fixture."
        if not body.get("tools"):
            return "STEP_COMPLETED: no\nPROGRESS: 0.1"
        return "edit-fixture", "patch_file", edit

    original.answer = first_turn
    with replacement.serve(original) as endpoint, replacement.serve(alternate) as different:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        profile = tmp_path / "wairu.toml"
        original_config = profile.read_text() + f"""
[providers.alternate]
type = "deepseek"
api_key = "test-key-loopback-only"
base_url = "{different}/v1"
default_model = "deepseek-other-fixture"
thinking = "disabled"
[agents.reflection]
mode = "on_failure"
[agents.redundancy]
enabled = false
[agents.convergence]
require_final_answer = true
finalize_when_remaining = 0
"""
        profile.write_text(original_config)
        launch = ["fly", goal, "--engine", "darwin", "--no-warm-up", "--max-iterations", "8", "--max-cost", "1"]
        command = [*CLI, "--config", str(profile), *launch]
        with subprocess.Popen(command, cwd=workspace, env=env, text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                process.stdin.write("y\n" * 8)
                process.stdin.flush()
                assert held.wait(30) and process.poll() is None
            finally:
                if process.poll() is None:
                    process.kill()
                release.set()
                stdout, stderr = process.communicate(timeout=8)
        assert target.read_text() == "AFTER\n", stdout + stderr
        [checkpoint] = Path(env["XDG_DATA_HOME"], "wairu", "state", "fly").glob("*.json")
        saved = checkpoint.read_bytes()
        state = json.loads(saved)
        assert state["extra"]["darwin_effect"]["state"] == "succeeded"
        route = state["extra"]["darwin_route"]
        assert (route["version"], route["provider"], route["model"]) == (1, "deepseek", replacement.MODEL)
        assert replacement.KEY.encode() not in saved and endpoint.encode() not in saved
        prior_requests = len(original.requests)
        drifted = original_config.replace('default_provider="deepseek"', 'default_provider="alternate"', 1)
        drifted = drifted.replace(f'default_model="{replacement.MODEL}"', 'default_model="deepseek-changed"', 1)

        profile.write_text(drifted.replace(f'{endpoint}/v1', f'{different}/v1'))
        refused = _invoke(workspace, env, profile, *launch, "--resume", "--warm-up")
        assert refused.returncode != 0 and "provider configuration changed" in (refused.stdout + refused.stderr)
        assert checkpoint.read_bytes() == saved and not alternate.requests and len(original.requests) == prior_requests

        profile.write_text(drifted)
        for flag, value, reason in (("--provider", "alternate", "original provider"),
                                    ("--model", "deepseek-changed", "original model")):
            refused = _invoke(workspace, env, profile, *launch, "--resume", flag, value)
            assert refused.returncode != 0 and reason in (refused.stdout + refused.stderr)
            assert checkpoint.read_bytes() == saved and not alternate.requests and len(original.requests) == prior_requests

        status = _invoke(workspace, env, profile, "status", "--fly", "--json")
        public = json.loads(status.stdout)
        assert status.returncode == 0 and public["route"] == {"provider": "deepseek", "model": replacement.MODEL}
        assert route["scope"] not in status.stdout and endpoint not in status.stdout

        read_proposed = False

        def continue_turn(body):
            nonlocal read_proposed
            wire = json.dumps(body)
            if "strategic planning agent" in wire:
                return "1. Verify the edited fixture."
            if read_proposed:
                assert "AFTER" in wire
                return "Final Answer: Verified the edited candidate."
            read_proposed = True
            return "read-fixture", "read_file_lines", {"path": target.name, "offset": 1, "limit": 1}

        original.answer = continue_turn
        resumed = _invoke(workspace, env, profile, *launch, "--resume")
        assert resumed.returncode == 0 and "Verified the edited candidate" in resumed.stdout, resumed.stdout + resumed.stderr
        assert target.read_text() == "AFTER\n" and not checkpoint.exists()
        followup = original.requests[prior_requests:]
        assert followup and all(row["body"]["model"] == replacement.MODEL for row in followup)
        assert any("Fly recovered the following earlier tool invocations" in json.dumps(row) for row in followup)
        assert not alternate.requests and not original.failures and not alternate.failures


def _bad_storage(tmp_path, endpoint):
    env, _ = replacement.configure("wairu", tmp_path, endpoint)
    env["NO_PROXY"] = "127.0.0.1"
    profile = tmp_path / "wairu.toml"
    profile.write_text(profile.read_text().replace(
        '[storage.vector]\ntype=""',
        BAD_VECTOR_PROFILE,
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
