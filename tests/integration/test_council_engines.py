"""Mixed-engine Council calls through a real llmcore transport and journal."""

import json
import os
import shlex
import subprocess
import sys
import threading
import time
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks import replacement as fixture
from wairu.sessions.journal import SessionJournal, contract_digest
from wairu.sessions.spending import BudgetLedger

_CUT = """
import asyncio
import os
import threading
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter
from wairu.sessions import council_text_recovery

record = JournalWriter.record
stage = council_text_recovery._stage
boundary = os.environ['COUNCIL_FIXTURE_CUT']

async def cut(self, command, kind, body, **options):
    sequence = await record(self, command, kind, body, **options)
    if kind == 'seat.phase_started' and body['phase'] == boundary:
        assert any(e['kind'] == 'seat.returned' and e['body']['record']['seat'] == 'lite'
                   for e in self.journal.replay(self.workspace, self.category, self.id))
        Path('cut').write_text(self.id)
        if os.isatty(1):
            os.write(1, b'COUNCIL_FIXTURE_REACHED')
        await asyncio.Future()
    return sequence

def cut_settlement(guard, writer, start_seq, start_kind, *args):
    saved = stage(guard, writer, start_seq, start_kind, *args)
    if boundary == 'settlement' and start_kind == 'seat.phase_started':
        assert saved
        Path('cut').write_text(writer.id)
        if os.isatty(1):
            os.write(1, b'COUNCIL_FIXTURE_REACHED')
        threading.Event().wait()
    return saved

JournalWriter.record = cut
council_text_recovery._stage = cut_settlement
main()
"""

_RESUME_FITTED = """
from wairu.cli.main import main
from wairu.sessions import council_engine

async def reject_refitting(*args, **kwargs):
    raise AssertionError('A started ballot must reuse its recorded advice fit')

council_engine._fit_ballot_advice = reject_refitting
main()
"""

_CHANGE_PHASE_INPUT = """
from wairu.cli.main import main
from wairu.sessions import council_engine

council_engine._ADVICE_SYSTEM += " A changed instruction for the resumed phase."
main()
"""


@pytest.mark.parametrize("scenario", [
    "structured-ballot", "owner-retry", "transport-lost", "long-advice", "preserve-advice",
    "automatic-resume", "stream-resume", "settlement-resume", "fitted-ballot-resume", "phase-retry",
    "terminal-automatic-resume", "terminal-settlement-resume", "terminal-phase-retry",
])
def test_mixed_engines_use_scoped_evidence_and_preserve_settled_siblings(tmp_path, scenario, monkeypatch):
    from llmcore.api import LLMCore

    from wairu.sessions.council_history import read_recorded_council_roster
    from wairu.sessions.trace_timeline import format_timeline

    terminal = scenario.startswith("terminal-")
    if terminal:
        if os.name != "posix":
            pytest.skip("requires a POSIX terminal")
        pytest.importorskip("avui")
        scenario = scenario.removeprefix("terminal-")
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
    auto_resume = scenario in ("automatic-resume", "stream-resume", "settlement-resume", "fitted-ballot-resume")
    interrupt = scenario == "owner-retry" or auto_resume
    disconnect = scenario == "transport-lost"
    phase_retry = scenario == "phase-retry"
    long_advice = scenario in ("long-advice", "preserve-advice", "fitted-ballot-resume")
    preserve_advice = scenario == "preserve-advice"
    if long_advice:
        settled_advice += " Compare the exact résumé and resulting signed projection." * 380
    context_window = 4096 if long_advice else 32768

    class Model:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.calls = []
            self.ballot = None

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
                if disconnect or phase_retry and self.calls.count("think") == 1:
                    return None
                return f"Final Answer: {settled_advice}"
            brief = json.loads(prompt)
            assert body["response_format"]["type"] == "json_schema"
            if "darwin_advice" in brief:
                assert "darwin-only evidence" in prompt and "lite-only evidence" not in prompt
                self.ballot = brief
                self.calls.append("darwin")
            else:
                assert "lite-only evidence" in prompt and "darwin-only evidence" not in prompt
                self.calls.append("lite")
            return json.dumps({"choice": "A", "rationale": "The evidence supports A.", "strongest_objection": "Cost.",
                               "verification": "Check the restored bytes.", "citations": []})

    model = Model()
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if terminal:
            env.update(TERM="xterm-256color", LANG="C.UTF-8")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        config = Path(flags[1])
        cards = tmp_path / "cards"
        (cards / "vllm").mkdir(parents=True)
        (cards / "vllm/qwen4.json").write_text(json.dumps({
            "provider": "vllm", "model_type": "chat", "model_id": "qwen4",
            "context": {"max_input_tokens": context_window, "max_output_tokens": 4096},
            "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
        }))
        profile = config.read_text().replace('default_provider="deepseek"', 'default_provider="vllm"').replace(
            "[providers.deepseek]",
            f'[providers.vllm]\ntype="vllm"\ntransport="httpx"\nfallback_context_length={context_window}',
        ).replace(f'default_model="{fixture.MODEL}"\nthinking="disabled"', 'default_model="qwen4"')
        config.write_text(profile + f"\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n"
                          '\n[wairu.council]\ndarwin_max_model_attempts=2\ndarwin_planning_mode="first"\n'
                          + ("verified_reply_max_bytes=0\n" if scenario in ("owner-retry", "transport-lost") else "")
                          + ("fit_darwin_advice=false\n" if preserve_advice else ""))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(1_000_000, 8192 if long_advice else 256)
        base = ["--config", str(config), "council"]
        launch = ["run", "--question", "Which receipt policy?", "--option", "A", "--option", "B", "--record",
                  "--budget", budget, "--seat", "lite=vllm:qwen4", "--seat", "darwin=vllm:qwen4?engine=darwin",
                  "--cite", "lite=lite.md:1-1", "--cite", "darwin=darwin.md:1-1", "--structured-ballots",
                  "--max-output-tokens", "256"]
        if interrupt:
            launch.extend(("--order", "fixed"))
        if scenario == "stream-resume":
            launch.append("--guarded-stream")

        def invoke(*args, error=None, code=0, wrapper=None):
            command = [sys.executable, "-B", "-c", wrapper] if wrapper else [str(entry)]
            result = subprocess.run([*command, *base, *args], cwd=workspace, env=env,
                                    capture_output=True, text=True, timeout=90)
            if error:
                assert result.returncode == 2 and error in result.stderr, (result.stdout, result.stderr)
                return None
            assert result.returncode == code, (result.stdout[-4000:], result.stderr[-4000:])
            return json.loads(result.stdout)

        roster = invoke(*launch, "--preview-roster")["roster_preview"]
        assert model.calls == [] and roster["max_model_calls"] == 4
        assert roster["generation_policy"].get("fit_darwin_advice", False) == (not preserve_advice)
        assert roster["seats"][1]["engine_descriptor"]["context"] == "supplied_only"
        assert roster["seats"][1]["calls"] == 3 and roster["seats"][1]["ballots"] == 1
        launch += ["--expect-roster", roster["sha256"]]
        cut_env = None
        if terminal and auto_resume:
            cut_env = {**env, "COUNCIL_FIXTURE_CUT": "settlement" if scenario == "settlement-resume" else "cognitive.think"}
        if terminal:
            monkeypatch.syspath_prepend(str(Path(fixture.__file__).parent))
            from replacement_interactive import Peer

            run = ["--config", str(config), "run", "--engine", "lite", "--tui-backend", "avui", "--session", "owner"]
            original = [sys.executable, "-B", "-c", _CUT] if cut_env else [str(entry)]
            with Peer([*original, *run], cut_env or env, workspace, 80, tmp_path / "original.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send((shlex.join(["/council", *launch]) + "\r").encode())
                if cut_env:
                    peer.terminal(b"COUNCIL_FIXTURE_REACHED")
                    council_id = (workspace / "cut").read_text()
                    peer.kill()
                else:
                    peer.terminal(b"cognitive.think \xc2\xb7 phase request")
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=15) == 0
                    [identity] = invoke("list")
                    council_id = identity["id"]
            record = invoke("show", council_id)
            [pending] = record["unconfirmed"]
            phase = pending["phase"]
            before_resume = ["lite", "plan", "think"] if phase_retry else ["lite", "plan"]
            assert sorted(model.calls) == before_resume
            with Peer([str(entry), *run], env, workspace, 80, tmp_path / "recovery.log", screen=True) as peer:
                peer.terminal(b"Enter sends")
                peer.send(f"/council resume {council_id}\r".encode())
                recovery = peer.terminal(b"Council request recovery", b"Recommendation")
                if phase_retry:
                    assert recovery == b"Council request recovery"
                    peer.visible("Council request recovery", "Retry darwin")
                    assert f"cognitive.think · phase request #{phase['started_seq']}" in peer.screen.plain_text()
                    peer.send(b"\r")
                    peer.terminal(b"Council retry ready. Enter sends it.")
                    assert sorted(model.calls) == before_resume
                    assert invoke("show", council_id)["through_seq"] == record["through_seq"]
                    peer.send(b"\r")
                    peer.terminal(b"Recommendation")
                else:
                    assert recovery == b"Recommendation"
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=15) == 0
            memo = invoke("show", council_id)
        elif interrupt:
            boundary = {"settlement-resume": "settlement", "fitted-ballot-resume": "council.ballot"}.get(
                scenario, "cognitive.think",
            )
            cut_env = {**env, "COUNCIL_FIXTURE_CUT": boundary}
            with subprocess.Popen([sys.executable, "-B", "-c", _CUT, *base, *launch], cwd=workspace, env=cut_env,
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
            before_resume = ["lite", "plan"] + (["think"] if scenario == "fitted-ballot-resume" else [])
            assert sorted(model.calls) == before_resume
            record = invoke("show", council_id)
            [pending] = record["unconfirmed"]
            assert pending["seat"] == "darwin"
            if auto_resume:
                assert pending["phase"]["accounting"] == ("started" if scenario == "settlement-resume" else "unreserved")
                if scenario == "settlement-resume":
                    assert pending["completion_saved"] is True
                if scenario == "automatic-resume":
                    invoke("resume", council_id, error="phase input changed", wrapper=_CHANGE_PHASE_INPUT)
                    assert sorted(model.calls) == before_resume
                wrapper = _RESUME_FITTED if scenario == "fitted-ballot-resume" else None
                memo = invoke("resume", council_id, wrapper=wrapper)
            else:
                invoke("resume", council_id, error="unconfirmed outcome")
                assert sorted(model.calls) == ["lite", "plan"]
                memo = invoke("resume", council_id, "--retry-unknown-at", str(record["through_seq"]),
                              "--retry-request", str(pending["started_seq"]))
        elif phase_retry:
            incomplete = invoke(*launch, code=1)
            council_id = incomplete["council_id"]
            [pending] = incomplete["unconfirmed"]
            assert pending["phase"]["name"] == "cognitive.think" and pending["phase"]["accounting"] == "unknown"
            invoke("resume", council_id, error="unconfirmed outcome")
            assert sorted(model.calls) == ["lite", "plan", "think"]
            memo = invoke("resume", council_id, "--retry-unknown-at", str(incomplete["through_seq"]),
                          "--retry-request", str(pending["phase"]["started_seq"]))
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
            assert linked == {row["sequence"] for row in (stages[:-1] if preserve_advice else stages)}
        assert not model.failures
        reused = read_recorded_council_roster(journal, str(workspace), council_id)
        assert [seat.engine for seat in reused.seats] == ["lite", "darwin"]
        assert reused.seats[1].engine_limits == roster["seats"][1]["engine_limits"]
        expected_calls = ["lite", "plan", "think"] + ([] if disconnect or preserve_advice else ["darwin"])
        extra = ["plan"] if scenario == "owner-retry" else ["think"] if phase_retry else []
        assert sorted(model.calls) == sorted(expected_calls + extra)
        if scenario == "stream-resume":
            assert all(row["body"].get("stream") is True for row in model.requests)
        assert memo["seats"][0]["status"] == "voted"
        darwin = memo["seats"][1]
        events = list(journal.replay(str(workspace), "council", council_id))
        if long_advice and not preserve_advice:
            assert model.ballot is not None, darwin
            advice = model.ballot["darwin_advice"]
            assert advice.startswith("Check the byte projection independently.")
            assert len(advice) < len(settled_advice) and settled_advice.startswith(advice)
            assert model.ballot["darwin_advice_truncated"] is True
            assert darwin["engine_phases"][-1]["advice_context"] == {
                "original_bytes": len(settled_advice.encode()), "retained_bytes": len(advice.encode()),
            }
            if interrupt:
                timeline = invoke("timeline", council_id)
                stages = [row for row in timeline["events"] if row["kind"] == "seat.phase_started"]
            [ballot_phase] = [row for row in stages if row["phase"] == "council.ballot"]
            assert ballot_phase["advice_context"] == darwin["engine_phases"][-1]["advice_context"]
            fit = ballot_phase["advice_context"]
            assert f"Darwin advice retained · {fit['retained_bytes']:,} of {fit['original_bytes']:,} bytes" in (
                format_timeline(timeline)
            )
            [start] = [event["body"] for event in events
                       if event["kind"] == "seat.started" and event["body"]["seat"] == "darwin"]
            original = {key: value for key, value in model.ballot.items()
                        if key not in ("darwin_advice", "darwin_advice_truncated")}
            assert sha256(json.dumps(original, ensure_ascii=False).encode()).hexdigest() == start["brief_sha256"]
            [request] = [row["body"] for row in model.requests
                         if '"darwin_advice"' in row["body"]["messages"][-1]["content"]]
            assert darwin["engine_phases"][-1]["input_sha256"] == contract_digest({
                "prompt": request["messages"][-1]["content"], "system": request["messages"][0]["content"],
                "response_format": request["response_format"],
            })
        elif model.ballot is not None:
            assert model.ballot["darwin_advice"] == settled_advice
            assert "darwin_advice_truncated" not in model.ballot
        charges = ledger.status(budget, attempts=True)["attempts"]
        assert len(charges) == len(model.calls)
        if auto_resume or phase_retry:
            stages = [row["body"] for row in events if row["kind"] == "seat.phase_started"]
            assert len([row for row in stages if row["phase"] == "cognitive.plan"]) == 1
            recovered = [row["phase"] for row in darwin["engine_phases"] if row.get("completion_recovered")]
            assert recovered == ["cognitive.plan"] + (["cognitive.think"] if scenario == "fitted-ballot-resume" else [])
            timeline = invoke("timeline", council_id)
            [projection] = [row for row in timeline["events"] if "recovered_engine_phases" in row]
            assert [row["phase"] for row in projection["recovered_engine_phases"]] == recovered
            assert "Reused Darwin replies · cognitive.plan" in format_timeline(timeline)
            assert not any(row.get("completion_saved") for row in charges)
            if phase_retry:
                [original, replacement] = [row for row in stages if row["phase"] == "cognitive.think"]
                assert original["input_sha256"] == replacement["input_sha256"]
                assert replacement["phase_attempt"] == 2
        if disconnect:
            assert darwin["status"] == darwin["engine_phases"][-1]["status"] == "budget_unconfirmed"
            assert darwin["provider_diagnostics"]["failure"]["kind"] == "transport_connection"
            assert sorted(row["state"] for row in charges) == ["settled", "settled", "unknown"]
        elif preserve_advice:
            assert darwin["status"] == "failed" and darwin["context_rejection"]["context_window"] == context_window
            assert "advice_context" not in darwin["engine_phases"][-1]
            assert all(row["state"] == "settled" for row in charges)
        else:
            assert darwin["status"] == "voted" and darwin["usage"]["total_tokens"] == 75
            assert [(row["phase"], row["status"]) for row in darwin["engine_phases"]] == [
                ("cognitive.plan", "returned"), ("cognitive.think", "returned"), ("council.ballot", "returned"),
            ]
            expected_states = ["settled"] * len(expected_calls) + (["unknown"] if phase_retry else ["settled"] * len(extra))
            assert sorted(row["state"] for row in charges) == expected_states
        assert "Check the byte projection independently." not in json.dumps(events, ensure_ascii=False)
