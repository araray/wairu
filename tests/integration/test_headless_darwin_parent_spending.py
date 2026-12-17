"""Exercise guarded parent replies through the real headless Darwin CLI."""

import json
import os
import sys
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import cut, invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.darwin_recording import DARWIN_RECORDING
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.swarm_scheduling import RouteScheduler


@pytest.mark.parametrize(("guarded", "interrupted"), [(False, False), (True, False), (True, True)],
                         ids=["direct-alias", "budgeted", "budgeted-process-cut"])
def test_recorded_darwin_input_preflight_blocks_transport_and_resend(tmp_path, guarded, interrupted):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    provider = Script()
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        original = profile.read_text()
        if not guarded:
            original = original.replace('default_provider="deepseek"', 'default_provider="lan_deepseek"').replace(
                '[providers.deepseek]\n', '[providers.lan_deepseek]\ntype="deepseek"\n',
            )
        profile.write_text(original + "max_phase_input_tokens = 1\nnative_context_receipts = false\n")
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
        budget = ledger.create(500_000_000, 256) if guarded else None
        output_format = "jsonl" if interrupted else "json"
        args = ["--engine", "darwin", "--record-turn", "--output-format", output_format, "--allowed-tools", "write_file",
                *(("--budget", budget) if budget else ()), "-p", "Write a result only after planning."]
        result = None
        if interrupted:
            marker = tmp_path / "preflight-saved"
            launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_attempts import FlyDarwinAttempts

finish = FlyDarwinAttempts.finish
async def stop_after_preflight(self, number, record, **kwargs):
    await finish(self, number, record, **kwargs)
    if 'input_refusal' in record:
        Path({str(marker)!r}).touch()
        await asyncio.sleep(90)

FlyDarwinAttempts.finish = stop_after_preflight
main()
"""]
            turn = cut(workspace, env, profile, args, marker.is_file, cli=launcher, timeout=85)
        else:
            initial = invoke(workspace, env, profile, *args, timeout=85)
            assert initial.returncode != 0
            result = json.loads(initial.stdout)
            assert result["termination_reason"] == "context_input_limit", initial.stderr
            turn = result["turn_id"]
        profile.write_text(original + "max_phase_input_tokens = 20000\n")
        review = invoke(workspace, env, profile, "turn", "recovery", turn, "--json", timeout=85)
        assert review.returncode == 0, review.stderr
        recovery = json.loads(review.stdout)
        receipt = recovery["last_context_preflight"]
        assert receipt["request_not_sent"] is True
        assert receipt["rejection"]["input_tokens"] > receipt["rejection"]["input_limit"] == 1
        assert receipt["rejection"]["provider"] == "deepseek"
        assert receipt["rejection"]["instance"] == ("deepseek" if guarded else "lan_deepseek")
        if result:
            assert result["last_context_preflight"] == receipt
        assert recovery["usage"]["input_refusals"] == 1
        assert recovery["usage"]["unmetered_attempts"] == 0
        assert recovery["usage"]["total_tokens"] == 0
        assert recovery["pending_provider_at"] is None
        assert recovery["recovery"]["kind"] == "inspect"
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, timeout=85)
        assert resumed.returncode != 0
        assert "The turn keeps its original limit" in resumed.stderr
        assert provider.requests == []
        if budget:
            assert receipt["rejection"]["reserved_tokens"] == 256
            assert ledger.status(budget, attempts=True)["attempts"] == []


@pytest.mark.parametrize(("boundary", "capture"), [
    pytest.param("before-admission", True, id="before-admission"),
    pytest.param("plan", True, id="plan"),
    pytest.param("streamed-tool", True, id="streamed-tool"),
    pytest.param("settled-tool", True, id="settled-tool"),
    pytest.param("after-proposal", True, id="after-proposal"),
    pytest.param("plan", False, id="plan-without-measurement"),
])
def test_guarded_parent_resumes_saved_native_reply(tmp_path, boundary, capture):
    from llmcore.context.native_input import measure_native_input

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "answer.txt"
    sent = []
    provider = Script()
    text = "The guarded result was written and verified."

    def respond(body):
        wire = json.dumps(body["messages"])
        assert body["max_tokens"] == 256
        if "strategic planning agent" in wire:
            sent.append("plan")
            return "1. Write the result.\n2. Report it."
        if not target.exists():
            sent.append("tool")
            assert bool(body["stream"]) is (boundary == "streamed-tool")
            return "guarded-write", "write_file", {"path": target.name, "content": "Confirmed result\n"}
        if "You are a reflective AI agent" in wire:
            sent.append("reflect")
            return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
        sent.append("final")
        return f"Final Answer: {text}"

    provider.answer = respond
    marker = tmp_path / "cut"
    attempt = 0 if boundary == "before-admission" else 1 if boundary == "plan" else 2
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_attempts import FlyDarwinAttempts
from wairu.sessions.darwin_parent_spending import DarwinParentSpending

finish = FlyDarwinAttempts.finish
save = DarwinParentSpending._save

async def hold(self, number, receipt, **kwargs):
    if number == {attempt}:
        if {boundary!r} == 'after-proposal':
            await finish(self, number, receipt, **kwargs)
        Path({str(marker)!r}).touch()
        await asyncio.Event().wait()
    return await finish(self, number, receipt, **kwargs)

def retain(self, binding, key, proof):
    save(self, binding, key, proof)
    if binding['number'] == {attempt}:
        Path({str(marker)!r}).touch()
        import threading
        threading.Event().wait()

def before_admission(self, binding, **kwargs):
    Path({str(marker)!r}).touch()
    import threading
    threading.Event().wait()

if {boundary!r} == 'before-admission':
    DarwinParentSpending.attempt = before_admission
elif {boundary!r} in ('settled-tool', 'after-proposal'):
    FlyDarwinAttempts.finish = hold
else:
    DarwinParentSpending._save = retain
main()
"""]

    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        if boundary == "streamed-tool":
            with profile.open("a") as settings:
                settings.write("headless_stream_decision_bytes = 4096\n")
        if not capture:
            with profile.open("a") as settings:
                settings.write("native_context_receipts = false\n")
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
        if boundary == "streamed-tool":
            RouteScheduler(ledger.journal, str(workspace)).set_route_limit("deepseek", replacement.MODEL, 1)
        budget = ledger.create(500_000_000, 256)
        turn = cut(workspace, env, profile, ["--engine", "darwin", "--record-turn", "--budget", budget,
                   "--output-format", "jsonl", "--allowed-tools", "write_file", "-p", "Write the result once."],
                   marker.is_file, cli=launcher, timeout=85)
        assert len(sent) == attempt and not target.exists()
        before = ledger.status(budget, attempts=True)["attempts"]
        assert len(before) == attempt
        if attempt:
            assert before[-1]["state"] == ("settled" if boundary in {"settled-tool", "after-proposal"} else "started")
        if boundary == "plan" and capture:
            inspected = invoke(workspace, env, profile, "turn", "usage", turn, "--attempts", "--json")
            assert inspected.returncode == 0, inspected.stderr
            usage = json.loads(inspected.stdout)
            [record] = usage["requests"]
            assert record["spending_state"] == "started" and usage["unconfirmed_attempt"] == 1
            assert usage["spending"]["held"] > 0 and usage["spending"]["settled"] == 0
            assert len(sent) == attempt
        recovery = invoke(workspace, env, profile, "turn", "recovery", turn, "--json", timeout=85)
        assert recovery.returncode == 0, recovery.stderr
        recovery = json.loads(recovery.stdout)
        assert recovery["parent_budget_id"] == budget
        saved_reply = bool(attempt) and boundary != "after-proposal"
        assert recovery.get("parent_phase", {}).get("reply_saved", False) is saved_reply
        assert recovery["recovery"]["kind"] == ("recover_provider_reply" if saved_reply else "resume")
        assert "--retry-provider-at" not in recovery["recovery"]["command"]
        if boundary == "plan" and capture:
            watch = invoke(workspace, env, profile, "turn", "watch", turn, "--json", "--once",
                           "--after", str(recovery["through_seq"]), timeout=85)
            assert watch.returncode == 0, watch.stderr
            [snapshot] = [json.loads(line) for line in watch.stdout.splitlines()]
            assert snapshot["type"] == "watch.state" and snapshot["state"] == "idle"
            assert snapshot["parent_phase"] == recovery["parent_phase"]
        if saved_reply:
            with ledger.journal.transaction() as db:
                proof = db.execute("SELECT proof FROM darwin_guarded_replies WHERE turn=? AND number=?",
                                   (turn, attempt)).fetchone()
            retained = json.loads(proof["proof"])
            if capture:
                tokens, size = measure_native_input(provider.requests[attempt - 1]["body"])
                assert retained["native_input"] == {
                    "version": 1, "exchange": 1, "input_tokens": tokens, "input_bytes": size,
                }
            else:
                assert "native_input" not in retained

        if boundary == "settled-tool":
            paused = invoke(workspace, env, profile, "turn", "pause", turn, "--at", str(recovery["through_seq"]))
            assert paused.returncode == 0, paused.stdout + paused.stderr
            pause = json.loads(paused.stdout)
            assert pause["state"] == "paused" and pause["pause_seq"] == recovery["through_seq"] + 1
            original = profile.read_text()
            drift = Script()
            saved_rows = list(ledger.journal.replay(str(workspace), DARWIN_RECORDING, turn))
            prior_requests = len(provider.requests)
            with replacement.serve(drift) as changed:
                profile.write_text(original.replace(endpoint, changed))
                for surface in ("text", "json", "jsonl"):
                    refused = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", surface,
                                     timeout=85)
                    assert refused.returncode == 3, (refused.stdout, refused.stderr)
                    if surface == "text":
                        assert not refused.stdout and "configuration changed" in refused.stderr.lower(), refused.stderr
                        assert "Restore the original provider settings" in refused.stderr
                    else:
                        frames = [json.loads(line) for line in refused.stdout.splitlines()]
                        [report] = [frame for frame in frames if surface == "json" or frame["type"] == "result"]
                        assert not refused.stderr
                        assert report["state"] == "saved_provider_configuration_changed"
                        assert report["stage"] == "configuration" and report["turn_id"] == turn
                        assert "Restore the original provider settings" in report["detail"]
                    assert changed not in refused.stdout + refused.stderr
                    assert not drift.requests and len(provider.requests) == prior_requests
                    assert not target.exists()
                    assert ledger.status(budget, attempts=True)["attempts"] == before
                    assert list(ledger.journal.replay(str(workspace), DARWIN_RECORDING, turn)) == saved_rows
            profile.write_text(original)

        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=85)
        assert resumed.returncode == 0 and not provider.failures, (resumed.stdout, resumed.stderr, provider.failures)
        output = json.loads(resumed.stdout)
        assert output["response"] == text and target.read_text() == "Confirmed result\n"
        assert len([effect for effect in output["native_effects"] if effect["tool"] == "write_file"]) == 1
        assert sent.count("plan") == sent.count("tool") == sent.count("final") == 1
        settled = ledger.status(budget, attempts=True)["attempts"]
        assert len(settled) == len(sent) and all(row["state"] == "settled" for row in settled)
        assert [r["id"] for r in settled[:attempt]] == [r["id"] for r in before]
        assert ledger.status(budget, by_workload=True)["workloads"]["darwin-parent"]["attempts"] == len(sent)
        if boundary == "plan" and capture:
            inspected = invoke(workspace, env, profile, "turn", "usage", turn, "--json")
            assert inspected.returncode == 0, inspected.stderr
            usage = json.loads(inspected.stdout)
            balance = ledger.status(budget, by_workload=True)["workloads"]["darwin-parent"]
            assert usage["spending"]["budget_id"] == budget and usage["spending"]["held"] == 0
            assert usage["spending"]["settled"] == balance["settled"]
            assert usage["model_attempt_outcomes"] == {"completed": len(sent)}
        inspection = invoke(workspace, env, profile, "turn", "show", turn)
        assert inspection.returncode == 0, inspection.stderr
        status = json.loads(inspection.stdout)
        if boundary == "settled-tool":
            assert "paused" not in status
        if capture:
            samples = [measure_native_input(request["body"]) for request in provider.requests]
            summary = status["native_input_summary"]
            unsent = int(boundary == "before-admission")
            assert summary["measured_attempts"] == len(samples)
            assert summary["recorded_attempts"] == len(samples) + unsent
            assert summary["input_bytes"] == sum(size for _, size in samples)
            assert summary["estimated_input_tokens"] == sum(tokens for tokens, _ in samples)
            assert summary["peak"]["attempt"] == unsent + 1 + samples.index(max(samples))
        else:
            assert "native_input_summary" not in status
        assert len(provider.requests) == len(settled)
        with ledger.journal.transaction() as db:
            assert not db.execute("SELECT 1 FROM darwin_guarded_replies WHERE turn=?", (turn,)).fetchone()
            if boundary == "streamed-tool":
                states = [row["state"] for row in db.execute("SELECT state FROM swarm_slots WHERE batch=?", (turn,))]
                assert states and "started" not in states and "queued" not in states


def test_guarded_parent_budget_extension_preserves_completed_plan(tmp_path):
    from llmcore.model_cards.registry import ModelCardRegistry
    from llmcore.routing.reservations import SpendQuote

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    provider = Script()
    phases = []

    def respond(body):
        planning = "strategic planning agent" in json.dumps(body["messages"])
        phases.append("plan" if planning else "answer")
        return "1. Deliver the answer." if planning else "Final Answer: The original plan was retained."

    provider.answer = respond
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        registry = ModelCardRegistry()
        registry.load(user_path=tmp_path / "cards")
        card = registry.get("deepseek", replacement.MODEL)
        cap = SpendQuote.from_card("deepseek", replacement.MODEL, card, 256).ceiling_nusd
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
        budget = ledger.create(cap, 256)
        original = invoke(workspace, env, profile, "--engine", "darwin", "--record-turn", "--budget", budget,
                          "--output-format", "json", "-p", "Answer according to the plan.", timeout=85)
        result = json.loads(original.stdout)
        assert result["termination_reason"] == "budget_denied" and phases == ["plan"]
        [plan_charge] = ledger.status(budget, attempts=True)["attempts"]
        assert plan_charge["state"] == "settled"
        ledger.extend(budget, cap * 3)
        resumed = invoke(workspace, env, profile, "--resume-turn", result["turn_id"], "--output-format", "json", timeout=85)
        assert resumed.returncode == 0 and not provider.failures, (resumed.stdout, resumed.stderr, provider.failures)
        assert json.loads(resumed.stdout)["response"] == "The original plan was retained."
        assert phases == ["plan", "answer"]
        assert ledger.status(budget, attempts=True)["attempts"][0] == plan_charge


def test_guarded_parent_does_not_resend_without_a_retained_reply(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    provider = Script()
    provider.answer = lambda _: "1. Plan a guarded reply."
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        with profile.open("a") as settings:
            settings.write("headless_guarded_reply_bytes = 64\n")
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
        budget = ledger.create(500_000_000, 256)
        initial = invoke(workspace, env, profile, "--engine", "darwin", "--record-turn", "--budget", budget,
                         "-p", "Answer once.", "--output-format", "json", timeout=85)
        state = json.loads(initial.stdout)
        turn = state["turn_id"]
        assert state["termination_reason"] == "guarded_reply_unconfirmed"
        [charge] = ledger.status(budget, attempts=True)["attempts"]
        assert charge["state"] == "settled"
        report = json.loads(invoke(workspace, env, profile, "turn", "recovery", turn, "--json", timeout=85).stdout)
        assert report["recovery"]["kind"] == "inspect" and report["parent_phase"]["reply_saved"] is False
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=85)
        assert json.loads(resumed.stdout)["termination_reason"] == "guarded_reply_unconfirmed"
        assert len(provider.requests) == 1 and ledger.status(budget, attempts=True)["attempts"] == [charge]


@pytest.mark.parametrize(("pooled", "valid"), [
    pytest.param(False, True, id="direct"),
    pytest.param(True, True, id="pool-fallback"),
    pytest.param(False, False, id="invalid-repair"),
])
def test_guarded_parent_recovers_schema_repair_at_model_attempt_limit(tmp_path, pooled, valid):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    schema = workspace / "contract.json"
    schema.write_text(json.dumps({"type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]}))
    provider = Script()
    phases = []

    def respond(body):
        wire = json.dumps(body["messages"])
        if "strategic planning agent" in wire:
            phases.append("plan")
            return "1. Return the result."
        if "The previous final answer did not satisfy the JSON Schema" in wire:
            if pooled and body["model"] == replacement.MODEL:
                phases.append("rejected")
                return replacement.HttpFailure(429, {"message": "Fixture cooldown"})
            if pooled:
                assert body["model"] == "moonshot-v1-8k" and body["top_p"] == 0.92
            phases.append("repair")
            return '{"status":"recovered"}' if valid else '{"status":7}'
        phases.append("answer")
        return 'Final Answer: {"status":7}'

    marker = tmp_path / "cut"
    launcher = [sys.executable, "-c", f"""
import threading
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_parent_spending import DarwinParentSpending

save = DarwinParentSpending._save

def retain(self, binding, key, proof):
    save(self, binding, key, proof)
    if binding['phase'] == 'response_repair':
        Path({str(marker)!r}).touch()
        threading.Event().wait()

DarwinParentSpending._save = retain
main()
"""]
    provider.answer = respond
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        key_variable = "WAIRU_TEST_REPAIR_KEY"
        env[key_variable] = replacement.KEY
        limit = 3 if pooled else 2
        profile.write_text(profile.read_text().replace("headless_max_model_attempts = 12", f"headless_max_model_attempts = {limit}")
                           .replace(f'api_key="{replacement.KEY}"', f'api_key_env_var="{key_variable}"'))
        if pooled:
            with profile.open("a") as output:
                output.write(f"""
[providers.standby]
type="kimi"
base_url="{endpoint}/v1"
default_model="moonshot-v1-8k"
responses_api="never"
api_key_env_var="{key_variable}"
[routing.pools.schema]
strategy="priority"
max_attempts=2
targets=["deepseek:{replacement.MODEL}", "standby:moonshot-v1-8k?top_p=0.92"]
""")
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
        budget = ledger.create(500_000_000, 256)
        turn = cut(workspace, env, profile, ["--engine", "darwin", "--record-turn", "--budget", budget,
                   *(["--pool", "schema"] if pooled else []),
                   "--response-schema", str(schema), "--output-format", "jsonl", "-p", "Report a status."],
                   marker.is_file, cli=launcher, timeout=85)
        expected_phases = ["answer", "rejected", "repair"] if pooled else ["answer", "repair"]
        assert phases == expected_phases
        before = ledger.status(budget, attempts=True)["attempts"]
        prior = ["settled", "unknown"] if pooled else ["settled"]
        assert [row["state"] for row in before] == [*prior, "started"]
        env.pop(key_variable)
        schema.unlink()
        resumed = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=85)
        expected_exit = 0 if valid else 4
        assert resumed.returncode == expected_exit and not provider.failures, (resumed.stdout, resumed.stderr, provider.failures)
        payload = json.loads(resumed.stdout)
        if valid:
            assert payload["structured_response"] == {"status": "recovered"}
        else:
            assert "structured_response" not in payload and payload["response_validation"]["reason"] == "schema_mismatch"
        assert payload["response_validation"]["repair_attempts"] == 1
        assert payload["usage"]["model_attempts"] == limit and payload["usage"]["unmetered_attempts"] == int(pooled)
        assert phases == expected_phases
        after = ledger.status(budget, attempts=True)["attempts"]
        assert [row["state"] for row in after] == [*prior, "settled"]
        assert [row["id"] for row in before] == [row["id"] for row in after]
        replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=85)
        assert replay.returncode == expected_exit and json.loads(replay.stdout) == payload
        assert phases == expected_phases and ledger.status(budget, attempts=True)["attempts"] == after
