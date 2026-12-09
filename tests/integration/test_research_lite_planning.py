"""Qualify the Lite study planner through the installed CLI."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script

CLI = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
TOPIC = "Compare the recorded measurements"
STEP = "Verify the figures against the primary source"


def study(tmp_path, endpoint):
    env, _ = replacement.configure("wairu", tmp_path, endpoint)
    env["NO_PROXY"] = "127.0.0.1"
    root = tmp_path / "workspace"
    root.mkdir()
    profile = tmp_path / "wairu.toml"
    profile.write_text(profile.read_text() + '\n[wairu.solver]\ndefault_strategy="reactive"\n'
                       '\n[context_management]\nreserved_response_tokens=192\n')
    command = [*CLI, "--config", str(profile), "research", TOPIC, "--engine", "lite"]
    return root, env, command


def checkpoint(env):
    [saved] = Path(env["XDG_DATA_HOME"], "wairu", "state", "fly").glob("*.json")
    return json.loads(saved.read_bytes())


def prompts(request):
    return "\n".join(row["content"] for row in request["body"]["messages"] if isinstance(row.get("content"), str))


def test_goal_manager_decomposes_through_the_installed_llmcore_facade(tmp_path):
    provider = Script()
    provider.answer = lambda _body: json.dumps([{"description": STEP}])
    launcher = """
import asyncio
import json
import sys
from llmcore import LLMCore
from llmcore.autonomous.goals import GoalManager, GoalStore

async def run():
    async with await LLMCore.create(config_file_path=sys.argv[1]) as core:
        manager = GoalManager(GoalStore(sys.argv[2]), llm_provider=core)
        await manager.initialize()
        goal = await manager.set_primary_goal(sys.argv[3], auto_decompose=True)
        steps = [(await manager.get_goal(key)).description for key in goal.sub_goal_ids]
        print(json.dumps(steps))

asyncio.run(run())
"""
    with replacement.serve(provider) as endpoint:
        root, env, _ = study(tmp_path, endpoint)
        result = subprocess.run([sys.executable, "-c", launcher, str(tmp_path / "wairu.toml"),
                                 str(root / "goals.json"), TOPIC], cwd=root, env=env,
                                capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == [STEP]
    request, = provider.requests
    assert TOPIC in prompts(request) and not request["body"].get("tools")


def test_cold_tokenizer_cache_stays_offline_during_research(tmp_path):
    provider = Script()
    provider.answer = lambda _body: (
        json.dumps([{"description": STEP}]) if len(provider.requests) == 1
        else "The observations were compared. GOAL_COMPLETE"
    )
    launcher = """
import sys
from pathlib import Path
from tiktoken import load

attempted = Path(sys.argv.pop(1))

def refuse_download(*args, **kwargs):
    attempted.touch()
    raise OSError("Fixture vocabulary download is unavailable")

load.read_file = refuse_download
from wairu.cli.main import main
main()
"""
    with replacement.serve(provider) as endpoint:
        root, env, command = study(tmp_path, endpoint)
        env["TIKTOKEN_CACHE_DIR"] = str(tmp_path / "empty-tokenizer-cache")
        attempted = tmp_path / "tokenizer-download"
        report = root / "report.md"
        result = subprocess.run(
            [sys.executable, "-c", launcher, str(attempted), *command[3:], "--depth", "medium", "--output", str(report)],
            cwd=root, env=env, capture_output=True, text=True, timeout=35,
        )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not attempted.exists()
    assert len(provider.requests) == 2 and not provider.failures
    assert f"Current plan:\n  1. {STEP}" in prompts(provider.requests[1])
    assert "observations were compared" in report.read_text()


@pytest.mark.parametrize("constrained", [False, True])
def test_lite_plan_is_visible_and_uses_the_research_budget(tmp_path, constrained):
    provider = Script()
    provider.answer = lambda _body: (
        json.dumps([{"description": STEP}]) if len(provider.requests) == 1
        else "The observations were compared. GOAL_COMPLETE"
    )
    with replacement.serve(provider) as endpoint:
        root, env, command = study(tmp_path, endpoint)
        report = root / "report.md"
        result = subprocess.run(
            [*command, "--depth", "medium", "--output", str(report), "--max-cost", "0.000000001" if constrained else "1"],
            cwd=root, env=env, capture_output=True, text=True, timeout=40,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert not provider.failures
        assert len(provider.requests) == (1 if constrained else 2)
        first = provider.requests[0]["body"]
        assert not first.get("tools") and TOPIC in prompts(provider.requests[0])
        assert first["max_tokens"] == 192
        if constrained:
            saved = checkpoint(env)
            extra = saved["extra"]
            row, = extra["darwin_model_attempts"]["recent"]
            assert row["phase"] == "goal_decomposition" and saved["total_tokens_used"] == 25
            assert saved["total_cost_usd"] == row["cost"] and saved["total_cost_usd"] > 0
            assert extra["research_lite_plan"]["steps"] == [STEP]
            context = extra["research_lite_plan"]["context"]
            assert context["decision"] == "admitted" and context["output_tokens"] == first["max_tokens"]
        else:
            assert f"Current plan:\n  1. {STEP}" in prompts(provider.requests[1])
            assert "observations were compared" in report.read_text()


def test_over_context_plan_is_skipped_without_an_attempt_and_recovers_as_skipped(tmp_path):
    provider = Script()
    provider.answer = lambda _body: "Recorded the observed values."
    with replacement.serve(provider) as endpoint:
        root, env, command = study(tmp_path, endpoint)
        profile = tmp_path / "wairu.toml"
        original = profile.read_text()
        profile.write_text(original + "\n[wairu.context]\nmax_context_tokens=32\n")
        report = root / "report.md"
        result = subprocess.run([*command, "--depth", "medium", "--max-iterations", "1", "--output", str(report)],
                                cwd=root, env=env, capture_output=True, text=True, timeout=35)
        assert result.returncode == 2 and not provider.requests and not report.exists(), result.stdout + result.stderr
        assert "Research planning skipped. Prompt exceeds the configured input cap" in result.stdout
        assert "required research prompt" in result.stdout
        blocked = checkpoint(env)
        assert blocked["iteration"] == 0 and blocked["phase"] == "stopped"
        extra = blocked["extra"]
        assert "darwin_model_attempts" not in extra
        skipped = extra["research_lite_plan"]
        assert skipped["steps"] == [] and skipped["context"]["decision"] == "input_cap"
        assert skipped["context"]["input_tokens"] > 32 and skipped["context"]["output_tokens"] == 0

        status = subprocess.run([*CLI, "--config", str(profile), "status", "--fly", "--json"], cwd=root, env=env,
                                capture_output=True, text=True, timeout=25)
        assert status.returncode == 0, status.stdout + status.stderr
        status = json.loads(status.stdout)
        assert status["research_planning_context"] == skipped["context"]
        assert status["stop_reason"] == "research_context_limit"
        assert status["research_context_limit"]["input_limit"] == 32
        assert TOPIC not in json.dumps(status)

        profile.write_text(original)
        resumed = subprocess.run([*command, "--resume"], cwd=root, env=env,
                                 capture_output=True, text=True, timeout=35)
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        assert len(provider.requests) == 1 and checkpoint(env)["extra"]["research_lite_plan"] == skipped
        assert all("Current plan:" not in prompts(request) for request in provider.requests)


def test_research_keeps_iteration_unspent_when_actual_model_window_is_smaller(tmp_path):
    provider = Script()
    launcher = """
from llmcore.memory.manager import MemoryManager

async def serving_window(self, provider, model, **kwargs):
    return 512

MemoryManager._get_precise_context_length = serving_window
from wairu.cli.main import main
main()
"""
    with replacement.serve(provider) as endpoint:
        root, env, command = study(tmp_path, endpoint)
        report = root / "report.md"
        result = subprocess.run(
            [sys.executable, "-c", launcher, *command[3:], "--depth", "shallow", "--max-iterations", "1",
             "--output", str(report)], cwd=root, env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=35,
        )
        assert result.returncode == 2 and "required research prompt" in result.stdout, result.stdout + result.stderr
        assert not provider.requests and not report.exists()
        saved = checkpoint(env)
        assert saved["iteration"] == saved["total_tokens_used"] == saved["total_cost_usd"] == 0
        assert saved["extra"]["stop_reason"] == "research_context_limit"
        assert saved["extra"]["research_context_limit"]["input_limit"] < 512


def test_lite_does_not_resend_an_interrupted_planning_request(tmp_path):
    provider = Script()
    waiting, release = Event(), Event()

    def answer(_body):
        if len(provider.requests) != 1:
            return "Continued from the recorded checkpoint. GOAL_COMPLETE"

        def hold():
            waiting.set()
            release.wait(25)
            return json.dumps([{"description": STEP}])

        return hold

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        root, env, command = study(tmp_path, endpoint)
        report = root / "report.md"
        with subprocess.Popen([*command, "--depth", "medium", "--output", str(report)], cwd=root, env=env,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                assert waiting.wait(20) and process.poll() is None
                saved = checkpoint(env)
                extra = saved["extra"]
                row, = extra["darwin_model_attempts"]["recent"]
                assert extra["execution_engine"] == "lite"
                assert row["phase"] == "goal_decomposition" and row["outcome"] == "started"
                assert "research_lite_plan" not in extra
            finally:
                if process.poll() is None:
                    process.kill()
                release.set()
                process.communicate(timeout=5)
        resumed = subprocess.run([*command, "--resume"], cwd=root, env=env, capture_output=True, text=True, timeout=35)
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        assert "Previous research planning attempt has no saved plan" in resumed.stdout
        assert len(provider.requests) == 2 and not provider.failures
        assert "Current plan" not in prompts(provider.requests[1])
        assert "Continued from the recorded checkpoint" in report.read_text()


def test_lite_recovers_the_plan_committed_with_its_provider_usage(tmp_path):
    provider = Script()
    provider.answer = lambda _body: (
        json.dumps([{"description": STEP}]) if len(provider.requests) == 1
        else "Used the recovered plan. GOAL_COMPLETE"
    )
    launcher = """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_attempts import FlyDarwinAttempts

finish = FlyDarwinAttempts.finish
async def cut(*args, **kwargs):
    await finish(*args, **kwargs)
    os._exit(86)
FlyDarwinAttempts.finish = cut
main()
"""
    with replacement.serve(provider) as endpoint:
        root, env, command = study(tmp_path, endpoint)
        report = root / "report.md"
        killed = subprocess.run([sys.executable, "-c", launcher, *command[3:], "--depth", "medium", "--output", str(report)],
                                cwd=root, env=env, capture_output=True, text=True, timeout=35)
        assert killed.returncode == 86, killed.stdout + killed.stderr
        saved = checkpoint(env)
        assert saved["extra"]["research_lite_plan"]["steps"] == [STEP] and saved["total_tokens_used"] == 25
        assert not report.exists() and len(provider.requests) == 1
        resumed = subprocess.run([*command, "--resume"], cwd=root, env=env, capture_output=True, text=True, timeout=35)
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        assert len(provider.requests) == 2 and not provider.failures
        assert f"Current plan:\n  1. {STEP}" in prompts(provider.requests[1])
        assert "Used the recovered plan" in report.read_text()
