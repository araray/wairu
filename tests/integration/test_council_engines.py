"""Mixed-engine Council calls through a real llmcore transport and journal."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from benchmarks import replacement as fixture
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger

_CUT = """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record

async def cut(self, command, kind, body, **options):
    sequence = await record(self, command, kind, body, **options)
    if kind == 'seat.phase_started' and body['phase'] == 'cognitive.think':
        assert any(e['kind'] == 'seat.returned' and e['body']['record']['seat'] == 'lite'
                   for e in self.journal.replay(self.workspace, self.category, self.id))
        Path('cut').write_text(self.id)
        await asyncio.Future()
    return sequence

JournalWriter.record = cut
main()
"""


@pytest.mark.parametrize("scenario", ["structured-ballot", "owner-retry", "transport-lost"])
def test_mixed_engines_use_scoped_evidence_and_preserve_settled_siblings(tmp_path, scenario):
    from llmcore.api import LLMCore

    from wairu.sessions.council_history import read_recorded_council_roster

    if not hasattr(LLMCore, "run_hosted_advice_engine"):
        pytest.skip("requires llmcore hosted Darwin")
    entry = Path(sys.executable).with_name("wairu")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "lite.md").write_text("lite-only evidence\n")
    (workspace / "darwin.md").write_text("darwin-only evidence\n")
    fixture.git(workspace, "init", "-qb", "main")
    fixture.git(workspace, "add", ".")
    fixture.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", "commit", "-qm", "sources")
    settled_advice = "Check the byte projection independently."
    interrupt = scenario == "owner-retry"
    disconnect = scenario == "transport-lost"

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.calls = []

        def answer(self, body):
            prompt = body["messages"][-1]["content"]
            assert not body.get("tools")
            if not prompt.startswith("{"):
                assert "darwin-only evidence" in prompt and "lite-only evidence" not in prompt
                assert not body.get("response_format")
                if "This hosted run has no tools" not in body["messages"][0]["content"]:
                    self.calls.append("plan")
                    return "Plan:\n1. Compare the original receipt to the rebuilt receipt."
                self.calls.append("think")
                if disconnect:
                    return None
                return f"Final Answer: {settled_advice}"
            brief = json.loads(prompt)
            assert body["response_format"]["type"] == "json_schema"
            if advice := brief.get("darwin_advice"):
                assert advice == settled_advice and "darwin-only evidence" in prompt and "lite-only evidence" not in prompt
                self.calls.append("darwin")
            else:
                assert "lite-only evidence" in prompt and "darwin-only evidence" not in prompt
                self.calls.append("lite")
            return json.dumps({"choice": "A", "rationale": "The evidence supports A.", "strongest_objection": "Cost.",
                               "verification": "Check the restored bytes.", "citations": []})

    model = Model()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        config = Path(flags[1])
        cards = tmp_path / "cards"
        (cards / "vllm").mkdir(parents=True)
        (cards / "vllm/qwen4.json").write_text(json.dumps({
            "provider": "vllm", "model_type": "chat", "model_id": "qwen4",
            "context": {"max_input_tokens": 32768, "max_output_tokens": 4096},
            "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
        }))
        profile = config.read_text().replace('default_provider="deepseek"', 'default_provider="vllm"').replace(
            "[providers.deepseek]", '[providers.vllm]\ntype="vllm"\ntransport="httpx"\nfallback_context_length=32768',
        ).replace(f'default_model="{fixture.MODEL}"\nthinking="disabled"', 'default_model="qwen4"')
        config.write_text(profile + f"\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n"
                          '\n[wairu.council]\ndarwin_max_model_attempts=2\ndarwin_planning_mode="first"\n')
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(1_000_000, 256)
        base = ["--config", str(config), "council"]
        launch = ["run", "--question", "Which receipt policy?", "--option", "A", "--option", "B", "--record",
                  "--budget", budget, "--seat", "lite=vllm:qwen4", "--seat", "darwin=vllm:qwen4?engine=darwin",
                  "--cite", "lite=lite.md:1-1", "--cite", "darwin=darwin.md:1-1", "--structured-ballots",
                  "--max-output-tokens", "256"]
        if interrupt:
            launch.extend(("--order", "fixed"))

        def invoke(*args, error=None):
            result = subprocess.run([str(entry), *base, *args], cwd=workspace, env=env,
                                    capture_output=True, text=True, timeout=90)
            if error:
                assert result.returncode == 2 and error in result.stderr, (result.stdout, result.stderr)
                return None
            assert result.returncode == 0, (result.stdout[-4000:], result.stderr[-4000:])
            return json.loads(result.stdout)

        roster = invoke(*launch, "--preview-roster")["roster_preview"]
        assert model.calls == [] and roster["max_model_calls"] == 4
        assert roster["seats"][1]["engine_descriptor"]["context"] == "supplied_only"
        assert roster["seats"][1]["calls"] == 3 and roster["seats"][1]["ballots"] == 1
        launch += ["--expect-roster", roster["sha256"]]
        if interrupt:
            with subprocess.Popen([sys.executable, "-B", "-c", _CUT, *base, *launch], cwd=workspace, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
                try:
                    deadline = time.monotonic() + 75
                    marker = workspace / "cut"
                    while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.05)
                    if not marker.exists():
                        process.kill()
                        stdout, stderr = process.communicate(timeout=10)
                        pytest.fail(f"Council did not reach the cut: {stdout[-3000:]} {stderr[-3000:]}")
                    council_id = marker.read_text()
                    process.kill()
                    process.communicate(timeout=10)
                finally:
                    if process.poll() is None:
                        process.kill()
            assert sorted(model.calls) == ["lite", "plan"]
            record = invoke("show", council_id)
            [pending] = record["unconfirmed"]
            assert pending["seat"] == "darwin"
            invoke("resume", council_id, error="unconfirmed outcome")
            assert sorted(model.calls) == ["lite", "plan"]
            memo = invoke("resume", council_id, "--retry-unknown-at", str(record["through_seq"]),
                          "--retry-request", str(pending["started_seq"]))
        else:
            trace = tmp_path / "council.jsonl"
            memo = invoke(*launch, "--trace-file", str(trace), "--trace-http")
            council_id = memo["council_id"]
            timeline = invoke("timeline", council_id, "--capture", str(trace))
            stages = [row for row in timeline["events"] if row["kind"] == "seat.phase_started"]
            expected_phases = ["cognitive.plan", "cognitive.think"] + ([] if disconnect else ["council.ballot"])
            assert [row["phase"] for row in stages] == expected_phases
            assert all(row.get("return_sequence") and row.get("observed_in") for row in stages)
            capture = subprocess.run(
                [str(entry), *base, "watch", council_id, "--once", "--recorded-captures", "--json"], cwd=workspace, env=env,
                capture_output=True, text=True, timeout=30, check=True,
            )
            linked = {row["attempt_at"] for row in map(json.loads, capture.stdout.splitlines())
                      if row.get("link") == "verified" and row["trace"].get("phase_sequence")}
            assert linked == {row["sequence"] for row in stages}
        assert not model.failures
        reused = read_recorded_council_roster(journal, str(workspace), council_id)
        assert [seat.engine for seat in reused.seats] == ["lite", "darwin"]
        assert reused.seats[1].engine_limits == roster["seats"][1]["engine_limits"]
        expected_calls = ["lite", "plan", "think"] + ([] if disconnect else ["darwin"])
        assert sorted(model.calls) == sorted(expected_calls + (["plan"] if interrupt else []))
        assert memo["seats"][0]["status"] == "voted"
        darwin = memo["seats"][1]
        charges = ledger.status(budget, attempts=True)["attempts"]
        assert len(charges) == len(model.calls)
        if disconnect:
            assert darwin["status"] == darwin["engine_phases"][-1]["status"] == "budget_unconfirmed"
            assert darwin["provider_diagnostics"]["failure"]["kind"] == "transport_connection"
            assert sorted(row["state"] for row in charges) == ["settled", "settled", "unknown"]
        else:
            assert darwin["status"] == "voted" and darwin["usage"]["total_tokens"] == 75
            assert [(row["phase"], row["status"]) for row in darwin["engine_phases"]] == [
                ("cognitive.plan", "returned"), ("cognitive.think", "returned"), ("council.ballot", "returned"),
            ]
            assert all(row["state"] == "settled" for row in charges)
        assert settled_advice not in json.dumps(list(journal.replay(str(workspace), "council", council_id)))
