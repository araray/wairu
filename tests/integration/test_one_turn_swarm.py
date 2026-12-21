"""Use the AVUI composer to grant a swarm for just one turn."""

import json
import shlex
import signal
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

import wairu
from wairu.sessions.journal import SessionJournal

OBSERVE_COMPLETION = """
from pathlib import Path
import sys

from wairu.cli.main import main
from wairu.repl.session import REPLSession
from wairu.tui.avui_app import WairuAvui

ready = Path(sys.argv.pop(1))
process = WairuAvui._process
resume = REPLSession.resume_recorded_turn

async def observe_input(self, draft):
    await process(self, draft)
    ready.write_text(draft)

async def observe_resume(self):
    active = self.has_turn_to_resume
    await resume(self)
    if active:
        ready.write_text('resumed')

WairuAvui._process = observe_input
REPLSession.resume_recorded_turn = observe_resume
main()
"""

QUEUE_BUFFERED_STEERING = """
import asyncio
import os
from wairu.cli.main import next_main
from wairu.sessions.swarm_inbox import submit_message
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add
queued = False

async def before_admission(self, kind, key, **body):
    global queued
    if (not queued and kind == 'attempt.started' and self.worker.member == 1
            and self.iteration == 0 and body.get('step') == 0 and body.get('guarded_input') == {}):
        assert not self.worker.guarded
        queued = True
        worker = self.worker
        await asyncio.to_thread(
            submit_message, self.journal, self.workspace, self.parent, worker.batch, worker.member,
            worker.generation, 'first-buffered-correction', os.environ['WAIRU_TEST_BUFFERED_INSTRUCTION'],
        )
    await add(self, kind, key, **body)

RecordedWorkerTurn.add = before_admission
next_main()
"""


@pytest.mark.parametrize("profile", [
    "buffered", "open", "sealed", "unseen-seal", "guarded", "pool", "denied", "deadline", "retained-parent", "configured",
])
def test_recorded_headless_swarm_recovers_native_reviews(tmp_path, monkeypatch, profile):
    from tests.integration.test_recorded_swarm_parent import FAULT_HOST
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_recovery_view import read_swarm_recovery

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_swarm import FINAL, ITEMS, PROMPT, SwarmScript

    workspace = tmp_path / "workspace"
    (workspace / "checks").mkdir(parents=True)
    for path, token in ITEMS.items():
        (workspace / path).write_text(f"review_token = {token!r}\n")
    instruction = "Keep the first review scoped to its assigned file."

    class HeadlessSwarm(SwarmScript):
        def answer_parent(self, messages, advertised):
            if profile == "denied":
                assert "agent_swarm" not in advertised
                assert all(message["role"] != "tool" for message in messages)
                return "Swarm approval required."
            return super().answer_parent(messages, advertised)

        def answer_worker(self, path, messages, advertised):
            if profile == "configured" and set(advertised) != {"read_file_lines"}:
                raise ValueError(f"The worker advertised readers outside its profile: {advertised}")
            if profile == "buffered" and path == next(iter(ITEMS)) and not self.workers[path]:
                query, marker, envelope = messages[-1]["content"].partition("\n\nOperator instruction:\n")
                if not marker or path not in query or json.loads(envelope)["text"] != instruction:
                    raise ValueError("The buffered first request omitted its queued instruction")
            answer = super().answer_worker(path, messages, advertised)
            if profile != "buffered" or path != next(iter(ITEMS)) or not callable(answer):
                return answer

            def slow_worker():
                response = answer()
                time.sleep(1.2)
                return response

            return slow_worker

    if profile in {"deadline", "retained-parent"}:
        from replacement_swarm_recovery import ALPHA, InterruptedSwarm

        class InterruptedHeadlessSwarm(InterruptedSwarm):
            def answer_worker(self, path, messages, advertised):
                answer = super().answer_worker(path, messages, advertised)
                if profile != "retained-parent" or path != ALPHA or not isinstance(answer, str):
                    return answer

                def finish_before_publication_cut():
                    if not self.ready.wait(25):
                        raise ValueError("The interrupted siblings did not send their pending requests")
                    return answer

                return finish_before_publication_cut

        script = InterruptedHeadlessSwarm("wairu", 120 if profile == "retained-parent" else 45)
    else:
        script = HeadlessSwarm("wairu", 45, "fresh")
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        if profile == "configured":
            with Path(flags[1]).open("a") as config:
                config.write(
                    '\n[wairu.subagents]\nallow_tools=["read_file_lines"]\n'
                    'max_parallel=4\nmax_iterations_per_child=1\nmax_cost_per_child=0.004\n'
                    '[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=2\nrolling_threshold_bytes=6000\n'
                )
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        budget = None
        if profile in ("guarded", "pool"):
            code, expired, stdout, error = fixture.invoke(
                entry, [*flags[:2], "budget", "create", "--usd", "1", "--max-output-tokens", "768"], env, workspace, 30,
            )
            assert code == 0 and not expired, error.decode(errors="replace")
            budget = json.loads(stdout)["budget_id"]
        options = [*flags[:2], "--output-format", "jsonl"]
        if profile != "denied":
            options.extend(("--allowed-tools", "agent_swarm"))
        if profile == "pool":
            with Path(flags[1]).open("a") as config:
                config.write(f'\n[routing.pools.review]\nstrategy="priority"\ntargets=["deepseek:{fixture.MODEL}"]\n')
            route = ["--pool", "review"]
        else:
            route = ["--model", f"deepseek:{fixture.MODEL}"]
        start = [*options, *route, "--swarm", "-p", PROMPT]
        if budget:
            start.extend(("--budget", budget))
        parent_trace = tmp_path / "parent.jsonl"
        if profile == "guarded":
            start.extend(("--trace-file", str(parent_trace), "--trace-context", "--trace-worker-http-bodies", "10"))

        def run(command, arguments, expected=0):
            timeout = 120 if profile in {"configured", "retained-parent", "sealed", "unseen-seal"} else 45
            code, expired, stdout, stderr = fixture.invoke(command, arguments, env, workspace, timeout)
            assert code == expected and not expired, (stdout, stderr, script.failures)
            return [json.loads(line) for line in stdout.splitlines()]

        cut = profile if profile in ("open", "sealed", "unseen-seal", "retained-parent") else None
        if cut:
            env["WAIRU_SWARM_TEST_CUT"] = profile
            frames = run(sys.executable, ["-c", FAULT_HOST, *start], -signal.SIGKILL)
        elif profile == "buffered":
            env["WAIRU_TEST_BUFFERED_INSTRUCTION"] = instruction
            frames = run(sys.executable, ["-c", QUEUE_BUFFERED_STEERING, *start])
        elif profile == "deadline":
            short_generation = (
                "import wairu.plugins.swarm as swarm\n"
                "from wairu.cli.main import next_main\n"
                "swarm.GENERATION_SECONDS = 8\n"
                "next_main()\n"
            )
            frames = run(sys.executable, ["-c", short_generation, *start], expected=1)
        else:
            frames = run(entry, start)
        if profile == "denied":
            assert frames[-1]["result"]["response"] == "Swarm approval required."
            assert len(script.requests) == 1 and not script.failures
            assert not any(script.workers.values())
            assert not journal.streams(str(workspace), "swarm")
            assert not any(row["type"].startswith("swarm.") for row in frames)
            return
        [effect] = [frame for frame in frames if frame["type"] == "tool.started" and "batch_id" in frame]
        batch, turn = effect["batch_id"], effect["turn_id"]
        [opening] = [row for row in frames if row["type"] == "swarm.batch.opened"]
        assert opening["members"] == 3 and opening["generation"] == 1
        assert opening["batch_id"] == batch and opening["turn_id"] == turn and effect["seq"] < opening["seq"]

        def observations(frames, *, replayed):
            return sorted(
                ({key: value for key, value in row.items() if key not in ("seq", "replayed")}
                 for row in frames if row["type"].startswith("swarm.") and "at" in row and row["replayed"] is replayed),
                key=lambda row: (row.get("worker_turn_id", ""), row["at"], row["type"], row.get("call_id", "")),
            )

        original = observations(frames, replayed=False)
        if profile in {"deadline", "retained-parent"}:
            from wairu.sessions.swarm_view import format_swarm_progress, project_swarm_view, read_swarm_roster
            from wairu.sessions.swarm_watch import format_swarm_watch

            assert not any(row["type"] == "tool.settled" and row["name"] == "agent_swarm" for row in frames)
            before = read_swarm(journal, str(workspace), batch, include_result_sequences=True)
            if profile == "retained-parent":
                assert before["state"] == "open" and before["generation"] == 1
                assert before["members"][0]["retained_completion"] and "result" not in before["members"][0]
                [pending] = run(entry, ["swarm", "watch", batch, "--once", "--json", "--member", "1"])
                assert pending["members"] == [{"member": 1, "generation": 1, "state": "started", "retained_completion": True}]
                assert "result saved, awaiting publication" in format_swarm_watch(pending)
                cursor = before["through_seq"]
                with journal.transaction() as db:
                    saved, = db.execute("SELECT payload FROM swarm_completed_members WHERE batch=?", (batch,))
                    exact = json.loads(saved["payload"])["result"]
                [choice] = read_swarm_recovery(journal, str(workspace), batch)["choices"]
                assert choice["action"] == "settle_parent" and choice["members"] == [1]
                _, *settle = shlex.split(choice["command"])
                stale = [*settle[:-1], str(cursor - 1)]
                run(entry, stale, expected=2)
                assert read_swarm(journal, str(workspace), batch)["through_seq"] == cursor
                [settled] = run(entry, settle)
                assert settled["state"] == "open" and settled["through_seq"] == cursor + 1
                assert settled["members"][0]["result"] == exact
                assert run(entry, settle) == [settled]
                [receipt] = journal.events(str(workspace), "swarm", batch, after=cursor, limit=1)
                assert receipt["body"]["retained_completion"]["settled_from"] == cursor
                before = read_swarm(journal, str(workspace), batch, include_result_sequences=True)
            else:
                assert frames[-1]["status"] == "unsettled" and frames[-1]["state"] == "swarm_pending"
                [closed] = [row for row in original if row["type"] == "swarm.batch.closed"]
                assert closed["state"] == "timed_out" and closed["generation"] == 1
            assert not before.get("coding_result_sealed")
            assert [row["state"] for row in before["members"]] == ["completed", "started", "started"]
            if profile == "deadline":
                assert format_swarm_progress(before) == "Swarm · 1/3 completed · generation deadline reached · 2 unconfirmed"
            [snapshot] = run(entry, [*flags[:2], "swarm", "watch", batch, "--once", "--json"])
            assert not snapshot["coordinator_active"] and snapshot["observation"] == "historical"
            assert "activity" not in snapshot["members"][0]
            checkpoints = {}
            for row in snapshot["members"][1:]:
                ordinal, observed = row["member"], row["activity"]
                checkpoints[ordinal] = observed
                assert observed["historical"] and observed["phase"] == "model_request"
                assert observed["instance"] == "deepseek" and observed["http_state"] == "observed"
                if profile == "retained-parent":
                    assert observed["http_outcome"] == "unconfirmed"
                [sent] = [frame for frame in original if frame["type"] == "swarm.model.started"
                          and frame["ordinal"] == ordinal and frame["step"] == 1]
                [saved] = [frame for frame in original if frame["type"] == "swarm.tool.settled"
                           and frame["ordinal"] == ordinal]
                [proposal] = [frame for frame in original if frame["type"] == "swarm.model.settled"
                              and frame["ordinal"] == ordinal and frame["step"] == 0]
                assert observed["turn_id"] == sent["worker_turn_id"] and observed["at"] == sent["at"] > saved["at"]
                assert observed["previous_tool_group"] == {
                    "proposal_at": proposal["at"], "step": 0, "calls": 1, "settled": 1,
                    "outcomes": {"succeeded": 1},
                    "saved_results": [{"tool": "read_file_lines", "at": saved["at"], "state": "succeeded"}],
                }
                assert saved["call_id"] not in json.dumps(observed)
            assert all(secret not in json.dumps(snapshot) for secret in (*ITEMS, *ITEMS.values()))
            watch = format_swarm_watch(snapshot)
            expected_state = "open" if profile == "retained-parent" else "timed_out"
            assert f"{expected_state} · coordinator idle" in watch and watch.count("result unconfirmed") == 2
            assert watch.count("Last observed · ") == 2
            assert watch.count("read_file_lines result #") == 2
            if profile == "retained-parent":
                assert watch.count("Last observed · HTTP exchange observed") == 2
            assert watch.count("1/1 preceding tool results recorded") == 2
            graph = project_swarm_view(batch, read_swarm_roster(journal, str(workspace), batch))
            for ordinal in (2, 3):
                [node] = [node for node in graph["nodes"] if node["id"] == f"{batch}/{ordinal}"]
                assert node["state"] == "outcome unknown" and not node.get("activity")
                assert "Last observed · " in node["detail"] and "read_file_lines result #" in node["detail"]
            assert script.ready.is_set() and len(script.requests) == 7 and not script.failures
            recovery = read_swarm_recovery(journal, str(workspace), batch)
            [choice] = recovery["choices"]
            assert choice["members"] == [2, 3] and "--retry-unknown" in choice["command"]
            assert not recovery["blockers"]
            _, *action = shlex.split(choice["command"])
            unsafe = [part.replace(" --retry-unknown", "") for part in action]
            declined = run(entry, [*options, *unsafe], expected=1)
            assert declined[-1]["state"] == "swarm_pending" and len(script.requests) == 7
            assert read_swarm(journal, str(workspace), batch)["generation"] == 1

            script.retry("owner", {row["item"]: row["agent_id"] for row in before["members"]})
            beta_only = [part.replace(" --member 3", "") for part in action]
            partial = run(entry, [*options, *beta_only], expected=1)
            assert partial[-1]["state"] == "swarm_pending" and len(script.requests) == 8
            [middle] = run(entry, [*flags[:2], "swarm", "watch", batch, "--once", "--json", "--member", "3"])
            assert middle["generation"] == 2 and middle["state"] == "partial"
            assert middle["members"] == [{"member": 3, "generation": 1, "state": "started", "activity": checkpoints[3]}]
            [next_retry] = read_swarm_recovery(journal, str(workspace), batch)["choices"]
            assert next_retry["members"] == [3] and "--retry-unknown" in next_retry["command"]
            _, *finish = shlex.split(next_retry["command"])
            recovered = run(entry, [*options, *finish])
            assert FINAL in recovered[-1]["result"]["response"]
            after = read_swarm(journal, str(workspace), batch, include_result_sequences=True)
            assert after["generation"] == 3 and after["coding_result_sealed"]
            assert after["members"][0] == before["members"][0]
            assert all(row["state"] == "completed" for row in after["members"])
            assert all(value == {"read": "retained", "exact": True, "finished": True} for value in script.retries.values())
            assert len(script.retries) == 2 and len(script.requests) == 10 and not script.failures
            assert script.aggregate["finding_order"] == list(ITEMS)
            replay = run(entry, [*options, "--resume-turn", turn])
            assert replay[-1]["replayed"] and replay[-1]["result"] == recovered[-1]["result"]
            assert len(script.requests) == 10
            return
        if cut:
            assert len(script.requests) == (1 if cut == "open" else 7)
            recovery = read_swarm_recovery(journal, str(workspace), batch)
            assert recovery["parent_surface"] == "headless" and recovery["parent_turn"] == turn
            if cut == "open":
                [choice] = recovery["choices"]
                assert not recovery["blockers"] and choice["members"] == [1, 2, 3]
                _, *action = shlex.split(choice["command"])
            else:
                assert recovery["blockers"] == ["parent_settled"]
                action = ["--resume-turn", turn]
            frames = run(entry, [*options, *action])
            assert any(row["type"] == "tool.started" and row.get("batch_id") == batch and row["replayed"] for row in frames)
            replayed = observations(frames, replayed=True)
            if cut == "unseen-seal":
                assert not any(row["type"] == "swarm.batch.closed" for row in original)
                [sealed] = [row for row in replayed if row["type"] == "swarm.batch.closed"]
                assert sealed["state"] == "completed" and sealed["generation"] == 1
                replayed.remove(sealed)
            assert replayed == original
        assert FINAL in frames[-1]["result"]["response"]
        assert len(script.requests) == 8 and not script.failures
        roster = read_swarm(journal, str(workspace), batch)
        assert roster["generation"] == (2 if cut == "open" else 1)
        assert [row["state"] for row in roster["members"]] == ["completed"] * 3
        if profile == "configured":
            opened = next(journal.replay(str(workspace), "swarm", batch))
            policy = opened["body"]["policy"]
            assert set(policy["readers"]) == {"read_file_lines"}
            assert (policy["parallel"], policy["iterations"], policy["cost_limit"]) == (4, 1, 0.004)
            parent = next(journal.replay(str(workspace), "coding", turn))
            compaction = parent["body"]["swarm_scope"]["worker_compaction"]
            assert compaction["auto"] == "literal" and compaction["rolling_threshold_bytes"] == 6000
            assert opened["body"]["worker_compaction"]["policy"] == compaction
            config = Path(flags[1])
            config.write_text(config.read_text().replace("rolling_threshold_bytes=6000", "rolling_threshold_bytes=9000"))
            replay = run(entry, [*options, "--resume-turn", turn])
            assert replay[-1]["replayed"] and replay[-1]["result"] == frames[-1]["result"]
        if profile == "buffered":
            [delivery] = roster["members"][0]["messages"]
            assert delivery["message_id"] == "first-buffered-correction"
            assert delivery["attempts"] == [{"generation": 1, "state": "delivered"}]
        assert script.aggregate["finding_order"] == list(ITEMS)
        progress = [row for row in frames if row["type"].startswith("swarm.") and not row["replayed"]]
        if cut in ("sealed", "unseen-seal"):
            assert not progress
        else:
            generation = roster["generation"]
            assert all(row["batch_id"] == batch and row["turn_id"] == turn
                       and row["generation"] == generation and not row["replayed"] for row in progress)
            assert all(secret not in json.dumps(progress) for secret in (*ITEMS, *ITEMS.values()))
            [closed] = [row for row in progress if row["type"] == "swarm.batch.closed"]
            [feedback] = [row for row in frames if row["type"] == "tool.settled" and row["name"] == "agent_swarm"]
            assert closed["state"] == "completed" and closed["seq"] < feedback["seq"]
            if cut == "open":
                [resumed] = [row for row in progress if row["type"] == "swarm.batch.resumed"]
                assert resumed["ordinals"] == [1, 2, 3]
            for ordinal in (1, 2, 3):
                member = [row for row in progress if row.get("ordinal") == ordinal]
                kinds = [row["type"] for row in member]
                assert kinds[0] == "swarm.member.started" and kinds[-1] == "swarm.member.settled"
                assert member[-1]["ok"]
                starts = [row for row in member if row["type"] == "swarm.model.started"]
                settles = [row for row in member if row["type"] == "swarm.model.settled"]
                assert len(starts) == len(settles) == 2
                for start, settle in zip(starts, settles, strict=True):
                    assert start["at"] == settle["attempt_at"] and start["seq"] < settle["seq"]
                    assert start["worker_turn_id"] == settle["worker_turn_id"] != turn
                    assert settle["usage"]["source"] == "provider-reported"
                    assert settle["context"]["final_token_count"] > 0
                if profile == "buffered" and ordinal == 1:
                    waiting = [row for row in member if row["type"] == "swarm.model.progress"
                               and row["attempt_at"] == starts[0]["at"]]
                    assert any(row["state"] == "waiting" and row.get("http_state") == "observed" for row in waiting)
                    assert all(row["worker_turn_id"] == starts[0]["worker_turn_id"]
                               and starts[0]["seq"] < row["seq"] < settles[0]["seq"] for row in waiting)
                [proposed] = [row for row in member if row["type"] == "swarm.tool.proposed"]
                [executed] = [row for row in member if row["type"] == "swarm.tool.settled"]
                assert executed["ok"] and executed["executed"] and executed["name"] == fixture.TOOLS["wairu"][0]
                assert proposed["call_id"] == executed["call_id"] and proposed["seq"] < executed["seq"]
        if profile in ("buffered", "open", "sealed", "unseen-seal"):
            reopened = run(entry, [*options, "--resume-turn", turn])
            assert len(script.requests) == 8
            assert reopened[-1]["replayed"] and reopened[-1]["result"] == frames[-1]["result"]
            all_progress = [dict(row, replayed=True) for row in frames if row["type"].startswith("swarm.")]
            assert not any(row["type"] == "swarm.model.progress" for row in reopened)
            assert observations(reopened, replayed=True) == observations(all_progress, replayed=True)
            [feedback] = [row for row in reopened if row["type"] == "tool.settled" and row["name"] == "agent_swarm"]
            [after_batch] = [row for row in reopened if row["type"] == "swarm.batch.closed"]
            assert after_batch["seq"] < feedback["seq"]
        if budget:
            spending = BudgetLedger(journal, str(workspace)).status(budget, attempts=True)
            assert roster["budget_id"] == budget
            assert spending["held"] == 0 and len(spending["attempts"]) == len(script.requests)
            assert all(attempt["state"] == "settled" for attempt in spending["attempts"])
        if profile == "guarded":
            from wairu.sessions.trace import inspect_trace

            directory = parent_trace.with_name(parent_trace.name + ".workers")
            assert stat.S_IMODE(directory.stat().st_mode) == 0o700
            assert "http_bodies" not in inspect_trace(parent_trace)
            worker_paths = sorted(directory.glob("*.jsonl"))
            assert len(worker_paths) == 3
            for ordinal, path in enumerate(worker_paths, 1):
                assert stat.S_IMODE(path.stat().st_mode) == 0o600
                trace = inspect_trace(path, include_context=True)
                assert trace["closed"] and trace["context_comparison"] and trace["http_bodies"]
                assert (trace["worker"]["batch"], trace["worker"]["member"]) == (batch, ordinal)
                [public] = [row for row in progress if row["type"] == "swarm.turn.opened" and row["ordinal"] == ordinal]
                assert trace["turn_id"] == public["worker_turn_id"]
                assert len(trace["provider_attempts"]) == 2
            body_file = tmp_path / "worker-request.json"
            code, expired, stdout, stderr = fixture.invoke(
                entry, [*flags[:2], "trace", "body", str(worker_paths[0]), "1", "1",
                        "--direction", "request", "--output", str(body_file)], env, workspace, 30,
            )
            assert code == 0 and not expired, stderr.decode(errors="replace")
            assert json.loads(stdout)["state"] == "complete"
            request = json.loads(body_file.read_bytes())
            assert request in [row["body"] for row in script.requests]
            assert next(iter(ITEMS)) in json.dumps(request) and any(row["role"] == "system" for row in request["messages"])


def test_headless_swarm_measures_context_on_the_inherited_route(tmp_path):
    from benchmarks import replacement as fixture

    from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT

    pytest.importorskip("openai")
    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / "old.txt").write_text("earlier evidence " * 650 + "\n")
    (workspace / "current.txt").write_text("current evidence\n")
    probes = []

    class Model:
        lock = threading.Lock()
        requests = []
        failures = []

        def answer(self, body):
            messages = body["messages"]
            names = {tool["function"]["name"] for tool in body.get("tools", [])}
            if "agent_swarm" in names:
                if feedback := fixture.native_feedback(messages, "review"):
                    assert json.loads(feedback[-1][1])["ok"]
                    return "Both reviews finished."
                return "review", "agent_swarm", {
                    "description": "Review two evidence scopes",
                    "prompt_template": "Review {{item}} against both files.",
                    "items": ["first scope", "second scope"],
                }
            if fixture.native_feedback(messages, "current-read"):
                assert not fixture.native_feedback(messages, "old-read")
                assert any((row.get("content") or "").startswith("Handoff from settled conversation history")
                           for row in messages)
                return "Verified both sources. GOAL_COMPLETE"
            if fixture.native_feedback(messages, "old-read"):
                return "current-read", "read_file_lines", {"path": "current.txt", "limit": 1}
            return "old-read", "read_file_lines", {"path": "old.txt", "limit": 1}

    def tokenize(body):
        messages = body["messages"]
        current = bool(fixture.native_feedback(messages, "current-read"))
        old = bool(fixture.native_feedback(messages, "old-read"))
        probes.append((body["model"], current, old))
        return {"count": 8000 if current and old else 2400, "max_model_len": 8192}

    script = Model()
    with fixture.serve(script, tokenize=tokenize) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            'default_provider="deepseek"', 'default_provider="review-local"',
        ).replace("providers.deepseek", "providers.review-local").replace(
            'thinking="disabled"', 'type="vllm"\ntransport="httpx"\nrendered_chat_tokenizer=true\n'
            'fallback_context_length=32768',
        ) + '\n[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=2\n'
            'rolling_threshold_tokens=16000\nrolling_tokenizer="provider"\n')
        cli = Path(sys.executable).with_name("wairu")
        common = [*flags[:2], "--provider", "review-local", "--model", fixture.MODEL,
                  "--allowed-tools", "agent_swarm", "--output-format", "json"]
        code, expired, out, err = fixture.invoke(
            cli, [*common, "--print", "Use a swarm to review both files.", "--swarm"], env, workspace, 120,
        )
        assert code == 0 and not expired and not script.failures, (out, err, script.failures)
        report = json.loads(out)
        assert report["response"] == "Both reviews finished."
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        opened = next(journal.replay(str(workspace), "swarm", batch["id"]))
        for route in opened["body"]["member_routes"]:
            assert route["instance"] == "review-local" and len(route["destination_revision"]) == 64
        turns = journal.streams(str(workspace), "swarm-turn")
        assert len(turns) == 2
        for turn in turns:
            [cut] = [row["body"] for row in journal.replay(str(workspace), "swarm-turn", turn["id"])
                     if row["kind"] == WORKER_COMPACTION_EVENT]
            assert (cut["before_tokens"], cut["after_tokens"], cut["tokenizer_window"]) == (8000, 2400, 8192)
        assert probes.count((fixture.MODEL, True, True)) >= 2
        requests = len(script.requests), len(probes)
        code, expired, out, err = fixture.invoke(cli, [*common, "--resume-turn", report["turn_id"]], env, workspace, 120)
        assert code == 0 and not expired and json.loads(out) == report, (out, err)
        assert (len(script.requests), len(probes)) == requests


@pytest.mark.parametrize("profile", ["unrecorded", "buffered", "guarded", "member-tools"])
def test_one_turn_swarm_releases_its_grant_and_recovers_pending_approval(tmp_path, monkeypatch, profile):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_swarm import FINAL, ITEMS, PROMPT, Peer, SwarmScript

    plain = "Check the original conclusion once more."
    reuse = "Explain which configured routes are available to the reviewer."
    per_member_tools = profile == "member-tools"

    class TemporarySwarm(SwarmScript):
        def answer_parent(self, messages, advertised):
            proposing = not self.parent
            result = super().answer_parent(messages, advertised)
            if per_member_tools and proposing:
                call, tool, args = result
                return call, tool, {**args, "member_tool_schema_eager": [["read_file_lines", "run_command"], None, None]}
            return result

        def answer_worker(self, path, messages, advertised):
            if per_member_tools:
                assert set(advertised) == {"find_tools", "read_file_lines"}
            return super().answer_worker(path, messages, advertised)

        def answer(self, body):
            last = body["messages"][-1]["content"]
            if profile in {"unrecorded", "member-tools"} and last == PROMPT:
                [swarm] = [tool["function"] for tool in body.get("tools", ()) if tool["function"]["name"] == "agent_swarm"]
                assert ("member_tool_schema_eager" in swarm["parameters"]["properties"]) is per_member_tools
            if last == plain:
                if "agent_swarm" in {tool["function"]["name"] for tool in body.get("tools") or ()}:
                    raise ValueError("A temporary swarm leaked into an ordinary turn")
                return "NORMAL_TURN_NO_SWARM"
            if last == reuse:
                [tool] = [tool["function"] for tool in body.get("tools") or () if tool["function"]["name"] == "agent_swarm"]
                if tool["parameters"]["properties"]["model"]["enum"] != [f"deepseek/{fixture.MODEL}"]:
                    raise ValueError("The existing swarm route grant was replaced")
                return "EXISTING_SWARM_REUSED"
            return super().answer(body)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "checks").mkdir()
    for path, token in ITEMS.items():
        (workspace / path).write_text(f"review_token = {token!r}\n")
    script = TemporarySwarm("wairu", 45, "fresh")
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        env["XDG_DATA_HOME"] = str(tmp_path / "xdg-data")
        profile_file = tmp_path / "wairu.toml"
        base_profile = profile_file.read_text()
        if per_member_tools:
            base_profile = base_profile.replace('[wairu.protocol]\ntool_loop="coding"\n', "")
        if per_member_tools or profile == "unrecorded":
            profile_file.write_text(
                base_profile + '\n[wairu.subagents]\ntool_schema_budget=1200\ntool_schema_eager=["read_file_lines"]\n',
            )
        config = ["--config", str(profile_file)]
        ready = tmp_path / "turn-ready"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

        def cli(*args):
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-c", "from wairu.cli.main import main; main()", *config, *args], env, workspace, 30,
            )
            assert code == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        def tty(label, *args):
            return Peer([sys.executable, "-c", OBSERVE_COMPLETION, str(ready), *config,
                         "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "deepseek",
                         "--model", fixture.MODEL, *args], env, workspace, 70, tmp_path / f"{label}.log")

        def wait_for_turn(peer, expected):
            deadline = time.monotonic() + 15
            while not (ready.exists() and ready.read_text() == expected):
                assert peer.process.poll() is None and time.monotonic() < deadline
                time.sleep(.025)

        def check_settled(peer, just_finished):
            peer.terminal(FINAL.encode())
            wait_for_turn(peer, just_finished)
            assert len(script.requests) == 8
            peer.send(b"/swarm status\r")
            peer.terminal(b"Local swarm off.")
            peer.send(plain.encode() + b"\r")
            peer.terminal(b"NORMAL_TURN_NO_SWARM")
            wait_for_turn(peer, plain)
            assert len(script.requests) == 9
            grant = f"/swarm on --route deepseek/{fixture.MODEL}"
            peer.send(grant.encode() + b"\r")
            peer.terminal(b"Local swarm on.")
            wait_for_turn(peer, grant)
            task = f"/swarm task {reuse}"
            peer.send(task.encode() + b"\r")
            peer.terminal(b"EXISTING_SWARM_REUSED")
            wait_for_turn(peer, task)
            peer.send((reuse + "\r").encode())
            peer.terminal(b"EXISTING_SWARM_REUSED", b"Agent error")
            wait_for_turn(peer, reuse)
            assert len(script.requests) == 11 and not script.failures

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "768")["budget_id"] if profile == "guarded" else None
        options = [] if profile == "unrecorded" else ["--record-turns"]
        if budget:
            options.extend(("--budget", budget))
        requested = f"/swarm {PROMPT}"
        with tty("original", "--session", "owner", *options) as peer:
            peer.terminal(b"Enter sends")
            peer.send(requested.encode() + b"\r")
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 1 and cli("swarm", "list") == []
            if profile == "unrecorded":
                peer.send(b"/allow 1\r")
                check_settled(peer, requested)
            else:
                peer.kill()

        if profile != "unrecorded":
            [turn] = cli("turn", "list")
            [opening] = journal.events(str(workspace), "coding", turn["id"], limit=1)
            scope = opening["body"]["swarm_scope"]
            assert scope["budget_id"] == budget and scope["guarded_streams"] == bool(budget)
            if per_member_tools:
                assert scope["worker_tool_schema"]["tool_schema_budget"] == 1200
                profile_file.write_text(base_profile)
            with tty("reopened", "--resume-turn", turn["id"]) as peer:
                peer.terminal(b"/allow 1")
                assert len(script.requests) == 1
                peer.send(b"/allow 1\r")
                check_settled(peer, "resumed")

        [batch] = cli("swarm", "list")
        roster = cli("swarm", "status", batch["id"])
        assert roster["state"] == "completed" and roster.get("budget_id") == budget
        if per_member_tools:
            assert roster["worker_tool_schema"]["member_tool_schema_eager"] == [["read_file_lines", "run_command"], None, None]
        if budget:
            spending = cli("budget", "show", budget, "--attempts")
            assert spending["held"] == 0 and len(spending["attempts"]) == len(script.requests)
            assert all(attempt["state"] == "settled" for attempt in spending["attempts"])
