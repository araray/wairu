"""Exercise the parent pool with distinct native adapters and real journal cuts."""

import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import CLI, cut, invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger


def test_guarded_darwin_pool_authorized_retry_after_all_members_reject(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "artifact.txt"
    primary, standby = Script(), Script()
    attempts = []

    def answer(body, member):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            assert "parallel_tool_calls" not in body
            attempts.append((member, "plan"))
            return "1. Write the requested file.\n2. Report the result."
        if not target.exists():
            assert body["parallel_tool_calls"] is False
            attempts.append((member, "write"))
            if sum(phase == "write" for _, phase in attempts) <= 2:
                delay = "45" if member == "primary" else "90"
                return replacement.HttpFailure(429, {"message": "fixture rate limit"}, headers={"Retry-After": delay})
            return "approved-write", "write_file", {"path": target.name, "content": "Verified\n"}
        if "You are a reflective AI agent" in messages:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.90"
        return "Final Answer: Verified the original artifact."

    primary.answer = lambda body: answer(body, "primary")
    standby.answer = lambda body: answer(body, "standby")
    with replacement.serve(primary) as first, replacement.serve(standby) as second, ExitStack() as cleanup:
        env, profile = profile_for(tmp_path, first)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        with profile.open("a") as config:
            config.write(f"""
[agents.planning]
mode="first"
[providers.primary]
type="deepseek"
base_url="{first}/v1"
default_model="{replacement.MODEL}"
thinking="disabled"
api_key="{replacement.KEY}"
[providers.standby]
type="kimi"
base_url="{second}/v1"
default_model="moonshot-v1-8k"
responses_api="never"
api_key="{replacement.KEY}"
[routing.pools.parent]
strategy="priority"
affinity="none"
max_attempts=2
targets=["primary:{replacement.MODEL}", "standby:moonshot-v1-8k"]
""")
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
        budget = ledger.create(1_000_000_000, 256)

        def run(*args, code=0):
            result = invoke(workspace, env, profile, *args, timeout=85)
            assert result.returncode == code, (result.stdout, result.stderr)
            return json.loads(result.stdout)

        first_result = run("--engine", "darwin", "--record-turn", "--budget", budget, "--pool", "parent",
                           "--allowed-tools", "write_file", "--output-format", "json", "-p", "Write artifact.txt once.", code=1)
        turn = first_result["turn_id"]
        expected = [("primary", "plan"), ("primary", "write"), ("standby", "write")]
        assert attempts == expected and not target.exists()
        held = ledger.status(budget, attempts=True)["attempts"]
        assert [charge["state"] for charge in held] == ["settled", "unknown", "unknown"]
        status = run("turn", "recovery", turn, "--json")
        assert status["recovery"]["kind"] == "retry_pool_phase", status
        assert first_result["termination_reason"] == "pool_phase_retry_required"
        cursor = str(status["through_seq"])
        live_path, error_path = (tmp_path / name for name in ("live-watch.jsonl", "live-watch.err"))
        args = [*CLI, "--config", str(profile), "turn", "watch", turn, "--after", cursor, "--json"]
        with live_path.open("w") as output, error_path.open("w") as errors:
            watcher = subprocess.Popen(args, cwd=workspace, env=env, stdout=output, stderr=errors, text=True)

        def stop_watcher():
            if watcher.poll() is None:
                watcher.kill()
            watcher.wait(timeout=5)

        cleanup.callback(stop_watcher)

        def watch_frames_until(predicate):
            end = time.monotonic() + 20
            while time.monotonic() < end:
                frames = [json.loads(line) for line in live_path.read_text().splitlines(keepends=True) if line.endswith("\n")]
                if any(predicate(frame) for frame in frames):
                    return frames
                if watcher.poll() is not None:
                    break
                time.sleep(0.05)
            pytest.fail(f"The watch did not publish the expected frame. {error_path.read_text()}")

        watch_frames_until(lambda frame: frame.get("pool_phase_retry_attempts") == [2, 3]
                           and frame["through_seq"] == int(cursor))
        assert invoke(workspace, env, profile, "turn", "retry-provider", turn, "--at", str(int(cursor) - 1)).returncode
        approval = run("turn", "retry-provider", turn, "--at", cursor)
        assert approval["attempts"] == [2, 3]

        resume = ["--resume-turn", turn, "--output-format", "json"]
        waiting = run(*resume, code=1)
        assert waiting["termination_reason"] == "pool_cooling_down"
        assert waiting["pool_retry_at_ms"] == status["pool_retry_at_ms"]
        waiting_status = run("turn", "recovery", turn, "--json")
        assert waiting_status["recovery"]["kind"] == "wait_for_pool"
        assert waiting_status["pool_retry_authorization"] == approval
        assert attempts == expected and ledger.status(budget, attempts=True)["attempts"] == held
        deadline = waiting["pool_retry_at_ms"]
        time.sleep(max(0, (deadline + 60 - time.time_ns() // 1_000_000) / 1_000))
        expired = watch_frames_until(lambda frame: frame.get("pool_retry_authorization") == approval
                                     and frame["through_seq"] == approval["sequence"] and "pool_retry_at_ms" not in frame)[-1]
        [still_cooling] = expired["pool_cooldowns"]
        assert still_cooling["target"] == "kimi:moonshot-v1-8k#standby"
        assert attempts == expected and ledger.status(budget, attempts=True)["attempts"] == held

        launcher = [sys.executable, "-c", """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_parent_spending import DarwinParentSpending

save = DarwinParentSpending._save
def retain(self, binding, key, proof):
    save(self, binding, key, proof)
    if binding['number'] == 4:
        os._exit(75)

DarwinParentSpending._save = retain
main()
"""]
        cut_result = subprocess.run([*launcher, "--config", str(profile), *resume], cwd=workspace, env=env,
                                    capture_output=True, text=True, timeout=85)
        assert cut_result.returncode == 75 and not target.exists(), (cut_result.stdout, cut_result.stderr)
        saved = run("turn", "recovery", turn, "--json")
        assert saved["recovery"]["kind"] == "recover_provider_reply" and saved["parent_phase"]["number"] == 4
        assert saved["parent_phase"]["reply_saved"]
        watch_frames_until(lambda frame: (frame.get("parent_phase") or {}).get("number") == 4
                           and frame["parent_phase"]["reply_saved"] is True)
        assert len(primary.requests) == 3 and len(standby.requests) == 1
        assert primary.requests[1]["body"] == primary.requests[2]["body"]

        completed = run(*resume)
        assert completed["response"] == "Verified the original artifact."
        assert target.read_text() == "Verified\n"
        assert [effect["tool"] for effect in completed["native_effects"]] == ["write_file"]
        assert attempts == [*expected, ("primary", "write")]
        settled = ledger.status(budget, attempts=True)["attempts"]
        assert settled[:len(held)] == held
        assert all(charge["state"] == "settled" for charge in settled[len(held):])
        request_count = len(primary.requests) + len(standby.requests)
        assert len(settled) == request_count
        assert run(*resume) == completed and not primary.failures and not standby.failures
        assert len(primary.requests) + len(standby.requests) == request_count
        assert watcher.wait(timeout=20) == 0, error_path.read_text()

        result = invoke(workspace, env, profile, "turn", "watch", turn, "--json", "--once", timeout=45)
        assert result.returncode == 0, result.stderr
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        events = [(frame["sequence"], event) for frame in frames for event in frame.get("events", ())]
        cooldowns = [(at, event) for at, event in events if event["type"] == "model.pool_cooldown"]
        assert [event["model_call"] for _, event in cooldowns] == [2, 3]
        assert {event["target"] for _, event in cooldowns} == {
            f"deepseek:{replacement.MODEL}#primary", "kimi:moonshot-v1-8k#standby",
        }
        for at, event in cooldowns:
            assert event["status_code"] == 429 and event["attempt_at"] < at <= int(cursor)
        [authorized] = [event for _, event in events if event["type"] == "darwin.pool_retry_authorized"]
        assert authorized["attempts"] == [2, 3] and authorized["reviewed_at"] == int(cursor)
        assert frames[-1]["state"] == "closed" and "parent_phase" not in frames[-1]
        live = live_path.read_text()
        assert all(frame.get("sequence", int(cursor) + 1) > int(cursor) for frame in map(json.loads, live.splitlines()))
        for capture in (result.stdout, live):
            assert "artifact.txt" not in capture and replacement.KEY not in capture and "Verified the original artifact." not in capture


@pytest.mark.parametrize("fallback_policy", ["recover", "ceiling", "disabled"])
def test_guarded_darwin_pool_preserves_an_unsent_input_refusal(tmp_path, fallback_policy):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "artifact.txt"
    primary, alternate = Script(), Script()
    calls = []

    def respond(body, member):
        messages = json.dumps(body["messages"])
        if "strategic planning agent" in messages:
            calls.append((member, "plan"))
            return "1. Write the artifact.\n2. Report the outcome."
        assert member == "alternate"
        if not target.exists():
            calls.append((member, "write"))
            return "pool-write", "write_file", {"path": target.name, "content": "Verified output\n"}
        if "You are a reflective AI agent" in messages:
            calls.append((member, "reflect"))
            return "STEP_COMPLETED: yes\nPROGRESS: 0.90"
        calls.append((member, "answer"))
        return "Final Answer: The artifact is ready."

    primary.answer = lambda body: respond(body, "primary")
    alternate.answer = lambda body: respond(body, "alternate")
    marker = tmp_path / "preflight-on-disk"
    launcher = [sys.executable, "-c", f"""
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_attempts import FlyDarwinAttempts

finish = FlyDarwinAttempts.finish
async def checkpoint(self, number, record, **kwargs):
    await finish(self, number, record, **kwargs)
    if 'input_refusal' in record:
        Path({str(marker)!r}).touch()
        await asyncio.Event().wait()

FlyDarwinAttempts.finish = checkpoint
main()
"""]
    with replacement.serve(primary) as first, replacement.serve(alternate) as second:
        env, profile = profile_for(tmp_path, first)
        with profile.open("a") as config:
            config.write(f"""
max_phase_input_tokens=20000
headless_stream_decision_bytes=4096
[providers.primary]
type="kimi"
base_url="{first}/v1"
default_model="moonshot-v1-8k"
responses_api="never"
api_key="{replacement.KEY}"
[providers.alternate]
type="deepseek"
base_url="{second}/v1"
default_model="{replacement.MODEL}"
thinking="disabled"
api_key="{replacement.KEY}"
[routing]
reroute_on_context_overflow={str(fallback_policy != "disabled").lower()}
[routing.pools.parent]
strategy="priority"
affinity="session"
max_attempts={1 if fallback_policy == "ceiling" else 2}
targets=["primary:moonshot-v1-8k", "alternate:{replacement.MODEL}"]
""")
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
        budget = ledger.create(1_000_000_000, 256)
        prompt = "Write the original artifact once. " + "Preserve every existing property of the result. " * 350
        common = ["--engine", "darwin", "--record-turn", "--budget", budget, "--pool", "parent",
                  "--allowed-tools", "write_file", "-p", prompt]

        def run(*args):
            return invoke(workspace, env, profile, *args, timeout=90)

        if fallback_policy == "recover":
            turn = cut(workspace, env, profile, [*common, "--output-format", "jsonl"], marker.is_file, cli=launcher, timeout=90)
        else:
            stopped = run(*common, "--output-format", "json")
            assert stopped.returncode != 0, stopped.stdout
            result = json.loads(stopped.stdout)
            assert result["termination_reason"] == "context_input_limit", stopped.stderr
            turn = result["turn_id"]
        assert calls == [("primary", "plan")] and not target.exists()
        before = ledger.status(budget, attempts=True)["attempts"]
        assert len(before) == 1 and before[0]["state"] == "settled"
        status = run("turn", "recovery", turn, "--json")
        assert status.returncode == 0, status.stderr
        report = json.loads(status.stdout)
        refusal = report["last_context_preflight"]
        assert refusal["request_not_sent"] and refusal["attempt"] == 2
        assert refusal["phase"] == "think" and refusal["rejection"]["instance"] == "primary"
        assert refusal["rejection"]["input_tokens"] > refusal["rejection"]["input_limit"] == 8192 - 256
        if fallback_policy != "recover":
            assert report["recovery"]["kind"] == "inspect"
            assert (report.get("pool_input_exhausted_at") == 2) is (fallback_policy == "ceiling")
            assert run("--resume-turn", turn).returncode != 0 and not alternate.requests
            return
        assert report["recovery"]["kind"] == "recover_pool_fallback"
        assert report["parent_phase"]["local_input_refused"] is True
        resumed = run("--resume-turn", turn, "--output-format", "json")
        assert resumed.returncode == 0, (resumed.stdout, resumed.stderr)
        result = json.loads(resumed.stdout)
        assert result["last_context_preflight"] == refusal
        assert result["response"] == "The artifact is ready." and target.read_text() == "Verified output\n"
        assert calls.count(("primary", "plan")) == calls.count(("alternate", "write")) == 1
        assert len(primary.requests) == 1 and not primary.failures and not alternate.failures
        charges = ledger.status(budget, attempts=True)["attempts"]
        assert len(charges) == len(calls) and all(row["state"] == "settled" for row in charges)
        assert charges[0]["id"] == before[0]["id"]
        assert all(row["quote"]["configured_instance"] == "alternate" for row in charges[1:])


@pytest.mark.parametrize("boundary", ["rejection", "retained", "cooldown", "account-cooldown", "ambiguous", "limit"])
def test_guarded_parent_pool_spends_and_recovers_the_original_offer(tmp_path, boundary):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    target = workspace / "artifact.txt"
    primary, fallback, unused = Script(), Script(), Script()
    calls = []
    answer = "The pooled reply wrote the original artifact once."
    shared_account = boundary == "account-cooldown"
    saved_fallback = boundary in {"retained", "cooldown", "account-cooldown"}
    standby_offer = 2 if shared_account else 1

    def respond(body, offer):
        rendered = json.dumps(body["messages"])
        if "strategic planning agent" in rendered:
            calls.append((offer, "plan"))
            assert offer == "primary" and body["max_tokens"] == 256
            return "1. Write the original artifact.\n2. Report the result."
        if not target.exists():
            calls.append((offer, "tool"))
            assert bool(body["stream"]) is (boundary != "rejection")
            assert body["model"] == (replacement.MODEL if offer == "primary" else "moonshot-v1-8k")
            if offer == "fallback":
                assert body["top_p"] == 0.92
            if offer == "primary":
                status = 503 if boundary == "ambiguous" else 429
                return replacement.HttpFailure(
                    status, {"message": "fixture admission response", "type": "fixture"},
                    headers={"Retry-After": "90"} if status == 429 else {},
                )
            return "pool-native-call", "write_file", {"path": target.name, "content": "Approved bytes\n"}
        if "You are a reflective AI agent" in rendered:
            calls.append((offer, "reflect"))
            return "STEP_COMPLETED: yes\nPROGRESS: 0.90"
        calls.append((offer, "answer"))
        return f"Final Answer: {answer}"

    primary.answer = lambda body: respond(body, "primary")
    fallback.answer = lambda body: respond(body, "fallback")
    unused.answer = lambda body: pytest.fail("Pool advanced past its authorized route")
    marker = tmp_path / "cut"
    launcher = [sys.executable, "-c", f"""
import asyncio
import threading
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.darwin_parent_spending import DarwinParentSpending
from wairu.sessions.journal import JournalWriter

write = JournalWriter.record
save = DarwinParentSpending._save

async def checkpoint(self, command, kind, body, **kwargs):
    seq = await write(self, command, kind, body, **kwargs)
    if {boundary!r} == 'rejection' and body.get('darwin_parent_rejection'):
        Path({str(marker)!r}).touch()
        await asyncio.Event().wait()
    return seq

def retain(self, binding, key, proof):
    save(self, binding, key, proof)
    if {saved_fallback!r} and binding['phase'] == 'think' and binding['offer'] == {standby_offer}:
        Path({str(marker)!r}).touch()
        threading.Event().wait()

JournalWriter.record = checkpoint
DarwinParentSpending._save = retain
main()
"""]

    with (replacement.serve(primary) as first, replacement.serve(fallback) as second,
          replacement.serve(unused) as third):
        env, profile = profile_for(tmp_path, first)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        unused_adapter = "deepseek" if shared_account else "kimi"
        unused_model = replacement.MODEL if shared_account else "moonshot-v1-8k"
        fallback_routes = ["standby:moonshot-v1-8k?top_p=0.92", f"unused:{unused_model}"]
        if shared_account:
            fallback_routes.reverse()
        with profile.open("a") as config:
            if boundary != "rejection":
                config.write("headless_stream_decision_bytes=4096\n")
            config.write(f"""
[providers.primary]
type="deepseek"
base_url="{first}/v1"
default_model="{replacement.MODEL}"
thinking="disabled"
api_key="{replacement.KEY}"
[providers.standby]
type="kimi"
base_url="{second}/v1"
default_model="moonshot-v1-8k"
responses_api="never"
api_key="{replacement.KEY}"
[providers.unused]
type="{unused_adapter}"
base_url="{third}/v1"
default_model="{unused_model}"
responses_api="never"
thinking="disabled"
api_key="{replacement.KEY}"
[routing.pools.parent]
strategy="priority"
affinity="{'session' if boundary == 'retained' else 'none'}"
max_attempts={1 if boundary == "limit" else 2}
targets={json.dumps([f"primary:{replacement.MODEL}", *fallback_routes])}
""")
        key_variable = "WAIRU_DARWIN_RETAINED_TEST_KEY"
        if boundary == "retained":
            profile.write_text(profile.read_text().replace(
                f'api_key="{replacement.KEY}"', f'api_key_env_var="{key_variable}"',
            ))
            env[key_variable] = replacement.KEY
        ledger = BudgetLedger(SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal"), str(workspace))
        budget = ledger.create(1_000_000_000, 256)
        common = ["--engine", "darwin", "--record-turn", "--budget", budget, "--pool", "parent",
                  "--allowed-tools", "write_file", "-p", "Write the original artifact once."]

        def run(*args):
            return invoke(workspace, env, profile, *args, timeout=85)

        if shared_account:
            grouped = run("swarm", "capacity", "set", "primary-account", "--account", "--limit", "1", "primary", "unused")
            assert grouped.returncode == 0, grouped.stderr

        def reply_retained():
            if shared_account:
                with ledger.journal.transaction() as db:
                    waiting = db.execute(
                        "SELECT 1 FROM swarm_slots WHERE workspace=? AND provider='unused' AND state='queued'",
                        (str(workspace),),
                    ).fetchone()
                assert waiting is None, "Darwin queued on a cooling alias while a different account was ready"
            return marker.is_file()

        if boundary in {"ambiguous", "limit"}:
            failed = run(*common, "--output-format", "json")
            assert failed.returncode and failed.stdout, failed.stderr
            turn = json.loads(failed.stdout)["turn_id"]
            result = run("--resume-turn", turn, "--output-format", "json")
            assert result.returncode and not target.exists(), (result.stdout, result.stderr)
            recovery = run("turn", "recovery", turn, "--json")
            assert recovery.returncode == 0, recovery.stderr
            cursor = json.loads(recovery.stdout)["through_seq"]
            retry = run("turn", "retry-provider", turn, "--at", str(cursor))
            assert retry.returncode and "fully rate-limited" in retry.stderr
            assert calls == [("primary", "plan"), ("primary", "tool")]
            assert [row["state"] for row in ledger.status(budget, attempts=True)["attempts"]] == ["settled", "unknown"]
            return

        turn = cut(workspace, env, profile, [*common, "--output-format", "jsonl"], reply_retained,
                   cli=launcher, timeout=40 if shared_account else 85)
        expected = [("primary", "plan"), ("primary", "tool")]
        assert calls == expected + ([("fallback", "tool")] if saved_fallback else [])
        assert not target.exists()
        report = json.loads(run("turn", "recovery", turn, "--json").stdout)
        assert report["parent_pool"] == "parent"
        assert report["recovery"]["kind"] == ("recover_provider_reply" if saved_fallback else "recover_pool_fallback")
        assert report["parent_phase"]["instance"] == ("standby" if saved_fallback else "primary")
        [cooldown] = report["pool_cooldowns"]
        assert cooldown["target"] == f"deepseek:{replacement.MODEL}#primary"
        assert 0 < cooldown["until_ms"] - time.time_ns() // 1_000_000 <= 90_000
        before = ledger.status(budget, attempts=True)["attempts"]
        if boundary == "retained":
            assert report["parent_phase"]["charge_state"] == "started"
            assert before[-1]["state"] == "started"
            key = env.pop(key_variable)
            receipt = (turn, report["parent_phase"]["number"])
            with ledger.journal.transaction(write=True) as db:
                original_digest = db.execute("SELECT digest FROM darwin_guarded_replies WHERE turn=? AND number=?",
                                             receipt).fetchone()[0]
                db.execute("UPDATE darwin_guarded_replies SET digest=? WHERE turn=? AND number=?", ("0" * 64, *receipt))
            rejected = run("--resume-turn", turn, "--output-format", "json")
            assert rejected.returncode and "saved reply differs" in rejected.stderr, (rejected.stdout, rejected.stderr)
            assert ledger.status(budget, attempts=True)["attempts"] == before and not target.exists()
            with ledger.journal.transaction(write=True) as db:
                db.execute("UPDATE darwin_guarded_replies SET digest=? WHERE turn=? AND number=?", (original_digest, *receipt))
            offline = run("--resume-turn", turn, "--output-format", "json")
            assert offline.returncode and key_variable in offline.stdout, (offline.stdout, offline.stderr)
            saved = ledger.status(budget, attempts=True)["attempts"]
            assert saved[:-1] == before[:-1]
            assert saved[-1]["id"] == before[-1]["id"] and saved[-1]["state"] == "settled"
            repeat = run("--resume-turn", turn, "--output-format", "json")
            assert repeat.returncode and ledger.status(budget, attempts=True)["attempts"] == saved
            assert calls == expected + [("fallback", "tool")] and not target.exists()
            pending = json.loads(run("turn", "recovery", turn, "--json").stdout)
            assert pending["recovery"]["kind"] == "recover_provider_reply"
            assert "Its charge is settled" in pending["recovery"]["detail"]
            assert pending["parent_phase"]["charge_state"] == "settled"
            env[key_variable] = key
        if saved_fallback:
            original = profile.read_text()
            profile.write_text(original.replace(second, third))
            denied = run("--resume-turn", turn, "--output-format", "json")
            assert denied.returncode and "pool membership" in denied.stderr and not unused.requests, denied.stderr
            profile.write_text(original)

        resumed = run("--resume-turn", turn, "--output-format", "json")
        assert resumed.returncode == 0 and not any(p.failures for p in (primary, fallback, unused)), (resumed.stdout, resumed.stderr)
        result = json.loads(resumed.stdout)
        assert result["response"] == answer and target.read_text() == "Approved bytes\n"
        assert calls.count(("primary", "plan")) == calls.count(("primary", "tool")) == calls.count(("fallback", "tool")) == 1
        assert [call for call in calls if call[0] == "primary"] == expected
        assert calls[-1] == ("fallback", "answer")
        assert len([effect for effect in result["native_effects"] if effect["tool"] == "write_file"]) == 1
        balance = ledger.status(budget, attempts=True)
        after = balance["attempts"]
        assert [row["id"] for row in after[:len(before)]] == [row["id"] for row in before]
        assert [row["quote"]["configured_instance"] for row in after[:3]] == ["primary", "primary", "standby"]
        assert [row["state"] for row in after[:3]] == ["settled", "unknown", "settled"]
        assert balance["held"] == after[1]["ceiling"]
        assert len(after) == len(calls) and not unused.requests
        if shared_account:
            [account] = json.loads(run("swarm", "capacity", "list", "--account").stdout)
            assert account["instances"] == ["primary", "unused"] and account["blocked_until"] > time.time()
            assert len(after) == 4 and after[-1]["quote"]["configured_instance"] == "standby"
