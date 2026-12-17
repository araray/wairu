"""Cut an installed Lite turn after its provider has persisted a reply."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import cut
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal


@pytest.mark.parametrize("boundary", ["saved-final", "settled-final", "saved-tool", "saved-unverified"])
def test_installed_headless_answer_after_the_provider_key_is_removed(tmp_path, boundary):
    from llmcore.api import LLMCore

    if not (getattr(LLMCore, "supports_scoped_provider_startup", False)
            and getattr(LLMCore, "supports_optional_default_provider", False)):
        pytest.skip("requires provider-free session storage startup")
    workspace = tmp_path / "checkout"
    executions = workspace / "verifier-count"
    replacement.seed(workspace, verifier_counter=executions)
    marker = tmp_path / "cut"
    script = replacement.CodingScript("wairu", workspace)
    pending_work = boundary in ("saved-tool", "saved-unverified")
    step = 0 if pending_work else 3
    if boundary == "saved-unverified":
        script.answer = lambda _body: replacement.FINAL
    launcher = [sys.executable, "-IB", "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add

async def checkpoint(self, kind, key, **body):
    stop = kind == 'attempt.settled' and body.get('step') == {step}
    if not stop or {boundary == 'settled-final'!r}:
        await original(self, kind, key, **body)
    if stop:
        Path({str(marker)!r}).touch()
        await asyncio.Event().wait()

CodingReceipts.add = checkpoint
main()
"""]
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        profile = tmp_path / "wairu.toml"
        env["DEEPSEEK_API_KEY"] = replacement.KEY
        profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"\n', ""))
        flags = ["--engine", "lite", "--record-turn", "--model", f"deepseek:{replacement.MODEL}",
                 "--output-format", "jsonl", "--allowed-tools", ",".join(replacement.TOOLS["wairu"]),
                 "--require-check", replacement.tool_steps("wairu")[-1][1]["command"],
                 "-p", replacement.PROMPT]
        turn_id = cut(workspace, env, profile, flags, marker.is_file, cli=launcher)
        assert not script.failures and len(script.requests) == step + 1

    env.pop("DEEPSEEK_API_KEY")
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    turn = CodingReceipts(journal, str(workspace), turn_id)
    turn.load()
    assert not turn.closed and ((turn.inflight is None) == (boundary == "settled-final"))
    strict = [sys.executable, "-IB", "-c", """
from llmcore.providers.manager import ProviderManager
from wairu.cli.main import main

def fail_if_provider_starts(*args, **kwargs):
    raise AssertionError('A saved answer tried to initialize a provider')

ProviderManager._initialize_configured_provider = fail_if_provider_starts
main()
"""]
    resume = ["--config", str(profile), "--resume-turn", turn_id, "--output-format", "json",
              "--allowed-tools", ",".join(replacement.TOOLS["wairu"])]
    if boundary == "saved-final":
        original = profile.read_text()
        profile.write_text(original.replace(f'path={json.dumps(str(tmp_path / "sessions"))}',
                                            f'path={json.dumps(str(tmp_path / "other-sessions"))}'))
        mismatch = subprocess.run([*strict, *resume], cwd=workspace, env=env, text=True, capture_output=True, timeout=35)
        assert mismatch.returncode == 1 and json.loads(mismatch.stdout)["state"] == "history_changed", mismatch
        turn.load()
        assert turn.inflight == step and not turn.closed
        profile.write_text(original)
    executable = Path(sys.executable).with_name("wairu.exe" if os.name == "nt" else "wairu")
    command = [str(executable)] if pending_work else strict
    result = subprocess.run([*command, *resume], cwd=workspace, env=env, text=True, capture_output=True, timeout=35)
    assert result.stdout, result.stderr
    payload = json.loads(result.stdout)
    if pending_work:
        assert result.returncode == 3 and payload["state"] == "provider_credentials_required", payload
        turn.load()
        assert turn.inflight == 0 and not turn.steps and not turn.results and not executions.exists()
        return
    assert result.returncode == 0, (payload, result.stderr)
    assert payload["response"] == replacement.FINAL and payload["tokens_used"] == 100
    assert payload["required_check"]["status"] == "passed"
    assert [tool["name"] for tool in payload["tool_calls"]] == list(replacement.TOOLS["wairu"])
    assert all(tool["ok"] for tool in payload["tool_calls"])
    assert (workspace / "quote.py").read_text() == replacement.EXPECTED
    assert len(executions.read_text().splitlines()) == 1 and len(script.requests) == 4
    turn.load()
    assert turn.closed == payload
    if boundary == "saved-final":
        [adopted] = turn.reconciled_attempts.values()
        assert adopted["step"] == 3
    replay = subprocess.run([*strict, *resume], cwd=workspace, env=env, text=True, capture_output=True, timeout=35)
    assert replay.returncode == 0 and json.loads(replay.stdout) == payload, replay.stderr
