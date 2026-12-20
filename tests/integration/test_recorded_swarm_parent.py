"""Exercise the native AVUI parent and its batch journal across real process cuts."""

import inspect
import json
import shlex
import signal
import sqlite3
import sys
import time
from hashlib import sha256
from pathlib import Path

import pytest

import wairu
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_usage import read_conversation_swarm_usage, read_swarm_usage

FAULT_HOST = """
import asyncio
import os
import signal
from pathlib import Path

from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import JournalWriter
from wairu.sessions.swarm_receipts import SwarmReceipts

cut = os.environ.get('WAIRU_SWARM_TEST_CUT')
add = CodingReceipts.add
record = SwarmReceipts.record
write = JournalWriter.record
later_reads = {}
published_members = set()
sibling_results = asyncio.Event()

async def coding(self, kind, key, **body):
    if (cut == 'partial-multiread' and self.category == 'swarm-turn' and kind == 'tool.result'
        and body['step'] == 1):
        second_finished = later_reads.setdefault(self.worker.member, asyncio.Event())
        if body['result']['call_id'].endswith('_additional'):
            await add(self, kind, key, **body)
            second_finished.set()
        else:
            await asyncio.wait_for(second_finished.wait(), timeout=8)
            await add(self, kind, key, **body)
        return
    if (cut in ('partial-saved', 'partial-council') and kind == 'attempt.settled' and self.category == 'swarm-turn'
        and self.worker.member != 1 and body['step'] == 1):
        (Path(os.environ['WAIRU_SWARM_TEST_MARKERS']) / f'worker-saved-{self.worker.member}').touch()
        await asyncio.Event().wait()
    await add(self, kind, key, **body)
    if (cut in ('slot', 'fork-slot', 'fork-compact', 'fork-compact-published')
        and kind == 'effect.started' and (body.get('proof') or {}).get('swarm')
        or cut == 'retry-authorized' and kind == 'attempt.owner_retry' and self.category == 'swarm-turn'):
        os.killpg(os.getpid(), signal.SIGKILL)

async def swarm(self, command, kind, body, **options):
    if cut == 'retained-parent' and kind == 'member.result' and body['ordinal'] == 1:
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == 'retained-complete-parent' and kind == 'member.result' and body['ordinal'] == 1:
        await asyncio.wait_for(sibling_results.wait(), timeout=12)
        os.killpg(os.getpid(), signal.SIGKILL)
    await record(self, command, kind, body, **options)
    if cut == 'retained-complete-parent' and kind == 'member.result':
        published_members.add(body['ordinal'])
        if published_members == {2, 3}:
            sibling_results.set()
    if (cut == 'open' and kind == 'batch.opened' and 'parent_effect' in body
        or cut == 'mixed-admitted' and kind == 'batch.resumed' and body.get('owner_recovery')
        or cut == 'sealed' and kind == 'batch.closed' and 'coding_result' in body):
        os.killpg(os.getpid(), signal.SIGKILL)

async def journal(self, command, kind, body, **options):
    result = await write(self, command, kind, body, **options)
    if cut == 'unseen-seal' and self.category == 'swarm' and kind == 'batch.closed' and 'coding_result' in body:
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == 'worker-compaction-published' and self.category == 'coding-context' and body.get('automatic'):
        os.killpg(os.getpid(), signal.SIGKILL)
    return result

CodingReceipts.add = coding
SwarmReceipts.record = swarm
JournalWriter.record = journal
if cut in ('fork-slot', 'fork-compact', 'fork-compact-published'):
    from wairu.tui.avui_app import WairuAvui

    start_chat = WairuAvui._start_foreground_chat

    def foreground(self, *args, **kwargs):
        start_chat(self, *args, **kwargs)

        def settled(task):
            if not task.cancelled() and task.exception() is None:
                markers = Path(os.environ['WAIRU_SWARM_TEST_MARKERS'])
                (markers / f'foreground-settled-{self.session._turn_count}').touch()

        self.turn.add_done_callback(settled)

    WairuAvui._start_foreground_chat = foreground
main()
"""


@pytest.mark.parametrize("cut", [
    "pending", "slot", "slot-timeout", "fork-slot", "fork-compact", "fork-compact-published", "open", "partial", "partial-inline", "partial-changed", "partial-authorized",
    "partial-mixed-admitted", "partial-multiread", "partial-saved", "partial-council", "sealed", "retained-complete-parent",
])
def test_recorded_swarm_survives_parent_process_loss(tmp_path, monkeypatch, cut):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo / "benchmarks"))
    import replacement as fixture
    from replacement_swarm import ITEMS, PROMPT, Peer, SwarmScript, finding
    from replacement_swarm_recovery import PENDING, InterruptedSwarm

    from wairu.sessions.handoff_summary import QUERY as SUMMARY_QUERY

    council = cut == "partial-council"
    multi_read = cut == "partial-multiread"
    mixed_crash = cut == "partial-mixed-admitted"
    mixed = mixed_crash or cut == "partial-changed"
    if council:
        from llmcore import LLMCore

        passages = pytest.importorskip("semantiscan.indexing.passages")
        if not hasattr(passages.SourcePassage, "from_display_window"):
            pytest.skip("Requires Semantiscan display windows")
        if not getattr(LLMCore, "supports_saved_buffered_tool_results", False):
            pytest.skip("Requires saved buffered tool observations")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "checks").mkdir()
    for path, token in ITEMS.items():
        prefix = "# révision\r\n" if council else ""
        extra = f"retry_token = {token + '-second'!r}\nindependent = {token + '-third'!r}\n" if multi_read else ""
        (workspace / path).write_bytes((prefix + f"review_token = {token!r}\n" + extra).encode())
    if council:
        fixture.git(workspace, "init", "-q", "--initial-branch=main")
        fixture.git(workspace, "add", "checks")
        fixture.git(workspace, "-c", "user.name=fixture", "-c", "user.email=fixture@localhost",
                    "-c", "commit.gpgSign=false", "commit", "-qm", "Council evidence")
        git_before = fixture.git_state(workspace)
    before = fixture.snapshot(workspace)
    host = tmp_path / "host"
    host.write_text(f"#!{sys.executable}\n" + FAULT_HOST)
    host.chmod(0o700)
    timeout = 55 if council else 30
    partial = cut.startswith("partial")
    saved_replies = council or cut == "partial-saved"
    worker_traces = tmp_path / "worker captures"
    trace_workers = ()
    if mixed or multi_read or cut in {"partial-authorized", "partial-saved"}:
        worker_traces.mkdir()
        trace_workers = ("--trace-dir", str(worker_traces))
        trace_workers += ("--trace-worker-http-bodies", "10") if cut == "partial-saved" else ("--trace-workers", "--trace-http")
        if multi_read:
            trace_workers += ("--trace-context",)
    question = "Which recovered check should govern release?"
    compact = cut.startswith("fork-compact")
    published_cut = cut == "fork-compact-published"
    fork_warmup = 2 if compact else int(cut == "fork-slot")
    seed_prompt = "Record the settled baseline for this workspace."
    seed_reply = "Q06_PARENT_BASELINE_RECORDED"
    archived = seed_reply + "\n" + "archived evidence " * 100 if compact else seed_reply
    recent_prompt, recent_reply = "Retain this recent parent instruction.", "Q06_RECENT_PARENT_RECORDED"
    summary_sources = []
    voters = dict(zip((fixture.MODEL, f"{fixture.MODEL}-review"), PENDING, strict=True))

    class ParentSwarm(SwarmScript):
        private_read_ids = ()

        def answer(self, body):
            message = body["messages"][-1]["content"]
            if fork_warmup and message == seed_prompt:
                return archived
            if compact and message == recent_prompt:
                return recent_reply
            if compact and message.endswith(SUMMARY_QUERY):
                assert [item["role"] for item in body["messages"]] == ["system", "user"]
                assert not body.get("tools") and not body.get("stream") and recent_prompt not in message
                excerpts = [json.loads(line) for line in message.splitlines() if line.startswith('{"source":')]
                first, old = excerpts
                assert first["text"] == seed_prompt and old["head"].startswith(seed_reply)
                summary_sources.append(old["source"])
                return json.dumps({"entries": [{"kind": "verification", "text": "Recorded baseline.",
                                               "citations": [{"source": old["source"], "quote": seed_reply}]}]})
            if not council or question not in message:
                return super().answer(body)
            path = voters[body["model"]]
            token = ITEMS[path]
            [entry] = json.loads(message)["source_passages"]
            expected = (workspace / path).read_bytes().removesuffix(b"\n")
            if (
                entry["source"] != path or entry["text"].encode() != expected
                or (entry["start"], entry["end"]) != (0, len(expected))
                or any(other in message for other in ITEMS.values() if other != token)
                or any(identifier in message for identifier in self.private_read_ids)
            ):
                raise ValueError(f"Council seat received the wrong evidence for {path}")
            return json.dumps({
                "choice": "ship" if path == PENDING[0] else "hold",
                "rationale": token, "strongest_objection": "The checks can disagree.",
                "verification": "Verify the selected revision.",
                "citations": [{"field": "rationale", "entry_id": entry["entry_id"], "quote": token}],
            })

        def answer_parent(self, messages, tools):
            answer = super().answer_parent(messages, tools)
            if fork_warmup and isinstance(answer, tuple) and answer[0] == "q06_delegate":
                answer[2]["fork"] = True
            return answer

        def answer_worker(self, path, messages, advertised):
            if compact:
                contents = [row["content"] for row in messages]
                assert recent_prompt in contents and recent_reply in contents and archived not in contents
                assert any(seed_prompt in content and "handoff from settled conversation" in content.lower()
                           for content in contents)
            elif fork_warmup:
                contents = [row["content"] for row in messages]
                assert seed_prompt in contents and seed_reply in contents
            return super().answer_worker(path, messages, advertised)

    class InterruptedMultiRead(InterruptedSwarm):
        def __init__(self, arm, timeout):
            super().__init__(arm, timeout)
            self.multiple_reads = set()

        @staticmethod
        def read_ids(path):
            reused = "q06_read_" + ITEMS[path].split("-")[0]
            return reused, reused + "_additional"

        def pairs(self, path, messages):
            token = ITEMS[path]
            reused, additional = self.read_ids(path)
            history = fixture.native_feedback(messages, reused)
            other = fixture.native_feedback(messages, additional)
            assert [(row[0], row[1]) for row in history[::2] + other[::2]] == [
                ("call", "read_file_lines"),
            ] * 3
            assert [row[0] for row in history] == ["call", "reply", "call", "reply"]
            assert [row[0] for row in other] == ["call", "reply"]
            for row, line, literal in zip((history[1], history[3], other[1]), (1, 2, 3),
                                          (token, token + "-second", token + "-third"), strict=True):
                assert row[2] is False
                page = json.loads(row[1])
                assert page["offset"] == line and len(page["lines"]) == 1 and repr(literal) in page["lines"][0]
            relevant = [row for row in messages if row["role"] == "tool"]
            assert [row["tool_call_id"] for row in relevant] == [reused, reused, additional]
            return history, other

        def answer_worker(self, path, messages, advertised):
            if path not in PENDING:
                return super().answer_worker(path, messages, advertised)
            steps = self.workers[path]
            reused, additional = self.read_ids(path)
            if not steps:
                first = super().answer_worker(path, messages, advertised)

                def propose_first_read():
                    call, tool, args = first()
                    return call, tool, {**args, "offset": 1, "limit": 1}

                return propose_first_read
            if path not in self.multiple_reads:
                first = fixture.native_feedback(messages, reused)
                assert len(first) == 2 and repr(ITEMS[path]) in first[1][1]
                self.multiple_reads.add(path)
                return [
                    (reused, "read_file_lines", {"path": path, "offset": 2, "limit": 1}),
                    (additional, "read_file_lines", {"path": path, "offset": 3, "limit": 1}),
                ]
            if self.release.is_set():
                return self.answer_retry(path, messages)
            assert path not in self.held
            self.held[path] = self.pairs(path, messages)
            if self.held.keys() == set(PENDING):
                self.ready.set()

            def withhold_reply():
                if not self.release.wait(self.timeout + 5):
                    raise ValueError("Operator missed the multiple-read crash boundary")
                return None

            return withhold_reply

        def answer_retry(self, path, messages):
            assert path not in self.retries and self.pairs(path, messages) == self.held[path]
            self.retries[path] = {"read": "retained", "exact": True, "finished": True}
            self.workers[path].append("finding_emitted")
            return finding(path, ITEMS[path]) + "\nGOAL_COMPLETE"

    if multi_read:
        script = InterruptedMultiRead("wairu", timeout)
    elif partial and not saved_replies:
        script = InterruptedSwarm("wairu", timeout)
    else:
        script = ParentSwarm("wairu", timeout, "fresh")
    if cut == "sealed":
        complete = fixture.completion

        def report_fees(request, answer):
            content_type, content = complete(request, answer)
            if content_type == "application/json":
                response = json.loads(content)
                response["usage"].update(cost=0.000125, cost_currency="USD", reasoning_tokens=1, cached_tokens=4)
                return content_type, json.dumps(response)
            return content_type, content

        monkeypatch.setattr(fixture, "completion", report_fees)
    with fixture.serve(script) as base:
        env, _ = fixture.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        config = ["--config", str(tmp_path / "wairu.toml")]
        run = [*config, "run", "--engine", "lite", "--tui-backend", "avui",
               "--provider", "deepseek", "--model", fixture.MODEL]

        def tty(label, *args, fault=None, screen=False):
            options = {**env, "WAIRU_SWARM_TEST_CUT": fault, "WAIRU_SWARM_TEST_MARKERS": str(tmp_path)} if fault else env
            return Peer([str(host), *run, *args], options, workspace, timeout, tmp_path / f"{label}.log", screen=screen)

        def cli(*args):
            status, expired, output, error = fixture.invoke(host, [*config, *args], env, workspace, timeout)
            assert status == 0 and not expired, error.decode(errors="replace")
            return json.loads(output)

        def wait_for_closed_turn(peer, turn):
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
            deadline = time.monotonic() + timeout
            while not any(event["kind"] == "turn.closed" for event in journal.events(str(workspace), "coding", turn)):
                assert peer.process.poll() is None and time.monotonic() < deadline, "Turn did not settle after streaming"
                time.sleep(0.02)
            assert cli("turn", "show", turn)["closed"]

        def worker_events(report, member):
            runs = {row["number"]: row["run"] for row in report["captures"]}
            rows = []
            for event in report["worker_events"]:
                if event["member"] != member:
                    continue
                if observations := event.get("observed_in"):
                    ordered = sorted(({**row, "capture": runs[row["capture"]]} for row in observations),
                                     key=lambda row: (row["capture"], row["trace_sequence"]))
                    event = {**event, "observed_in": ordered}
                rows.append(event)
            return rows

        def warmup(peer, prompt, reply, number):
            peer.send(prompt.encode() + b"\r")
            peer.terminal(reply.encode())
            # The response can render while the foreground task is still settling.
            marker = tmp_path / f"foreground-settled-{number}"
            while not marker.exists():
                assert peer.process.poll() is None and time.monotonic() < peer.deadline
                time.sleep(0.01)

        if compact:
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "384")["budget_id"]
            with (tmp_path / "wairu.toml").open("a") as stream:
                stream.write(
                    '\n[wairu.swarm_compaction]\nauto="model"\nthreshold=0.0001\nkeep_recent=2\n'
                    f'summary_route="deepseek:{fixture.MODEL}"\nsummary_budget="{budget}"\n'
                )

        def refuse_council(reason, *args, cwd=workspace):
            sent = len(script.requests)
            status, expired, output, error = fixture.invoke(host, [*config, *args], env, cwd, timeout)
            diagnostic = (output + error).decode()
            assert status != 0 and not expired and reason in " ".join(diagnostic.replace("│", " ").split()), diagnostic
            assert len(script.requests) == sent

        def reopen(*, approve=False, browse_effect=False, recover_batch=None, replay=False):
            traces = tmp_path / "reopened traces"
            args = ()
            if browse_effect:
                traces.mkdir()
                args = ("--trace-dir", str(traces))
            if fork_warmup:
                worker_traces.mkdir(exist_ok=True)
                args = ("--trace-dir", str(worker_traces), "--trace-workers", "--trace-context")
            with tty("replayed" if replay else "reopened", "--resume-turn", turn, *args, screen=replay) as peer:
                if approve:
                    peer.terminal(b"/allow 1")
                    assert len(script.requests) == 1
                    peer.send(b"/allow 1\r")
                if recover_batch:
                    peer.terminal(b"swarm_pending")
                    peer.send(f"/swarm recover {recover_batch} --generation 1\r".encode())
                if replay:
                    peer.visible("Q06_SWARM_REVIEW_COMPLETE")
                else:
                    peer.terminal(b"Q06_SWARM_REVIEW_COMPLETE")
                    peer.terminal(f"turn {fork_warmup + 1}".encode())
                peer.send(b"/swarm status\r")
                peer.terminal(b"Local swarm off.")
                if replay:
                    peer.send(b"/usage session\r")
                    peer.terminal(b"Saved swarm")
                    peer.terminal(b"1 batch")
                if browse_effect:
                    from wairu.sessions.trace import inspect_trace

                    (trace,) = traces.glob("*.jsonl")
                    report = inspect_trace(trace)
                    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
                    kinds = {event["seq"]: event["kind"] for event in journal.replay(str(workspace), "coding", turn)}
                    links = report["effect_links"]
                    positions = {kinds[link["journal_seq"]]: index + len(report["provider_attempts"])
                                 for index, link in enumerate(links)}
                    peer.send(f'/trace browse "{trace}"\r'.encode())
                    peer.terminal(b"Reconciled effect")
                    peer.send(b"\x1b[H" + b"\x1b[B" * positions["tool.result"] + b"\r")
                    peer.terminal(b"Effect start")
                    peer.send(b"\x1b[H" + b"\x1b[B" * positions["effect.started"] + b"\r")
                    peer.terminal(b"swarm effect start")

        fault = "slot" if cut == "slot-timeout" else cut
        with tty("original", "--record-turns", "--session", "owner", *trace_workers, fault=fault) as peer:
            peer.terminal(b"Enter sends")
            swarm_options = b" --fork" if fork_warmup else b" --member-timeout 60" if cut in {"slot-timeout", "open"} else b""
            peer.send(b"/swarm on" + swarm_options + b"\r")
            peer.terminal(b"Local swarm on.")
            if fork_warmup:
                warmup(peer, seed_prompt, seed_reply, 1)
            if compact:
                warmup(peer, recent_prompt, recent_reply, 2)
            peer.send(PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            assert len(script.requests) == 1 + fork_warmup
            if cut == "pending":
                peer.kill()
            else:
                peer.send(b"/allow 1\r")
                if partial:
                    deadline = time.monotonic() + timeout
                    if saved_replies:
                        while not all((tmp_path / f"worker-saved-{member}").exists() for member in (2, 3)):
                            assert time.monotonic() < deadline
                            time.sleep(0.05)
                    else:
                        assert script.ready.wait(timeout)
                    while True:
                        [entry] = cli("swarm", "list")
                        prior = cli("swarm", "status", entry["id"])["members"]
                        if [item["state"] for item in prior] == ["completed", "started", "started"]:
                            break
                        assert time.monotonic() < deadline
                    peer.kill()
                else:
                    assert peer.process.wait(timeout=timeout) == -signal.SIGKILL

        requests_at_death = len(script.requests)
        if partial:
            assert requests_at_death == (9 if multi_read else 7)
            if not saved_replies:
                script.retry("owner", {item["item"]: item["agent_id"] for item in prior})
        else:
            assert requests_at_death == (7 if cut in {"sealed", "retained-complete-parent"} else 1 + fork_warmup)
        [turn_row] = cli("turn", "list", "--limit", "1") if fork_warmup else cli("turn", "list")
        turn = turn_row["id"]
        [call] = cli("turn", "show", turn)["calls"]
        batch = call.get("swarm_batch")
        assert [row["id"] for row in cli("swarm", "list")] == ([] if fork_warmup or cut in {"slot", "slot-timeout", "pending"} else [batch])
        if cut == "retained-complete-parent":
            before_resume = cli("swarm", "status", batch)
            assert before_resume["state"] == "open" and before_resume["members"][0]["retained_completion"]
            assert [member["state"] for member in before_resume["members"]] == ["started", "completed", "completed"]

        if council:
            reads = {row["source"]: row for row in cli("council", "reads", batch)}
            assert len(reads) == 3 and all(reads[path]["confirmation"] is None for path in PENDING)
            script.private_read_ids = (batch, *(row["id"] for row in reads.values()))
            council_args = ["council", "run", "--question", question, "--option", "ship", "--option", "hold"]
            for index, (model, path) in enumerate(voters.items(), 1):
                council_args.extend(("--seat", f"seat{index}=deepseek/{model}",
                                     "--cite-read", f"seat{index}={batch}/#{reads[path]['sequence']}"))
            refuse_council("no confirmed tool-result delivery", *council_args)
            assert cli("council", "list") == []

        inline = partial and cut != "partial"
        retry_generation = 1
        if cut == "partial-authorized":
            with tty("authorize-only", "--resume-turn", turn, *trace_workers, fault="retry-authorized") as peer:
                peer.terminal(b"swarm_pending")
                peer.send(f"/swarm recover {batch} --generation 1 --member 2 --retry-unknown\r".encode())
                assert peer.process.wait(timeout=timeout) == -signal.SIGKILL
            assert len(script.requests) == requests_at_death
            assert cli("swarm", "status", batch)["generation"] == 2
            retry_generation = 2
        if inline:
            if mixed:
                changed = workspace / PENDING[-1]
                changed.write_text(changed.read_text() + "# Changed while the host was down.\n")
                before = fixture.snapshot(workspace)
            with tty("operator-inline", "--resume-turn", turn, *trace_workers,
                     fault="mixed-admitted" if mixed_crash else None) as peer:
                peer.terminal(b"swarm_pending")

                def operate(command):
                    # Each operator action has a bounded wait, separate from CLI inspections.
                    peer.deadline = time.monotonic() + timeout
                    peer.send(command)

                operate(b"/swarm recover 00000000000000000000000000000000 --generation 1\r")
                peer.terminal(b"Choose the batch and generation")
                stale = retry_generation + 1
                operate(f"/swarm recover {batch} --generation {stale} --retry-unknown\r".encode())
                peer.terminal(f"Stale generation {stale}".encode())
                operate(f"/swarm recover {batch} --generation {retry_generation} --member 2 --member 3\r".encode())
                peer.terminal(b"Ineligible swarm members")
                assert len(script.requests) == requests_at_death
                assert cli("swarm", "status", batch)["generation"] == retry_generation
                if cut == "partial-inline":
                    operate(f"/swarm recover {batch} --generation {retry_generation} --at 1 "
                            "--member 2 --member 3 --retry-unknown\r".encode())
                    peer.terminal(b"The reviewed roster has changed")
                    assert len(script.requests) == requests_at_death
                    assert cli("swarm", "status", batch)["generation"] == retry_generation
                    operate(f"/swarm watch {batch}\r".encode())
                    peer.terminal(b"r Retry workers")
                    peer.send(b"\x1b[B\x1b[B \x1b[B ")
                    peer.read("the marked worker selection")
                    peer.send(b"r")
                    assert peer.terminal(b"Enter may incur another charge", b"Select or mark workers eligible",
                                         b"Save or clear the chat draft", b"Finish the active turn",
                                         b"Worker retry staged") == b"Enter may incur another charge"
                    assert len(script.requests) == requests_at_death
                    operate(b"\r")
                elif mixed:
                    operate(f"/swarm recover {batch} --generation {retry_generation} --member 3 --retry-unknown\r".encode())
                else:
                    operate(f"/swarm recover {batch} --generation {retry_generation} --member 2 --member 3 --retry-unknown\r".encode())
                if mixed:
                    peer.terminal(b"Member 3: worker_source_changed")
                    refused = cli("swarm", "status", batch)
                    assert refused["generation"] == 2
                    assert refused["members"][2]["result"]["recovery_state"] == "worker_source_changed"
                    assert len(script.requests) == requests_at_death
                    assert not cli("turn", "show", turn)["closed"]
                    recovery = cli("swarm", "recovery", batch, "--member", "3")
                    [choice] = recovery["choices"]
                    assert recovery["through_seq"] == refused["through_seq"] and not recovery["blockers"]
                    assert recovery["parent_turn"] == turn
                    assert choice["action"] == "restart" and choice["members"] == [3]
                    assert choice["command"].startswith(f"/swarm recover {batch} --generation 2 ")
                    assert "--member 3 --restart" in choice["command"]
                    assert cli("swarm", "status", batch)["through_seq"] == refused["through_seq"]
                    choice, *_ = cli("swarm", "recovery", batch)["choices"]
                    assert choice["action"] == "mixed" and choice["members"] == [2, 3]
                    assert choice["restart_members"] == [3] and "--restart-member 3" in choice["command"]
                    assert len(script.requests) == requests_at_death
                    operate(f"/swarm watch {batch}\r".encode())
                    peer.terminal(b"r Retry workers")
                    peer.send(b"\x1b[B\x1b[B \x1b[B ")
                    peer.read("the marked worker selection")
                    peer.send(b"r")
                    peer.terminal(b"Mixed recovery staged")
                    assert len(script.requests) == requests_at_death
                    operate(b"\r")
                if mixed_crash:
                    assert peer.process.wait(timeout=timeout) == -signal.SIGKILL
                else:
                    peer.terminal(b"Q06_SWARM_REVIEW_COMPLETE")
                    if mixed:
                        wait_for_closed_turn(peer, turn)
                    else:
                        peer.terminal(b"turn 1")
                        operate(b"/swarm status\r")
                        peer.terminal(b"Local swarm off.")
            if mixed_crash:
                assert len(script.requests) == requests_at_death
                armed = cli("swarm", "status", batch)
                assert armed["generation"] == 3
                assert [row["state"] for row in armed["members"]] == ["completed", "queued", "queued"]
                assert [row["stream_origin"] for row in armed["members"]] == [1, 1, 3]
                journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
                [admission] = [event["body"] for event in journal.events(str(workspace), "swarm", batch)
                               if event["kind"] == "batch.resumed" and event["body"]["generation"] == 3]
                assert admission["retry_unknown"] is False and admission["retry_unknown_members"] == [2]
                assert admission["restart_members"] == [3]
                choice, *_ = cli("swarm", "recovery", batch)["choices"]
                assert choice == {"action": "resume_admission", "members": [2, 3],
                                  "command": f"wairu run --resume-turn {turn}"}
                with tty("mixed-reopened", "--resume-turn", turn, *trace_workers) as peer:
                    peer.terminal(b"Q06_SWARM_REVIEW_COMPLETE")
                    wait_for_closed_turn(peer, turn)
        elif cut in {"open", "partial"}:
            with tty("suspended", "--resume-turn", turn) as peer:
                peer.terminal(b"swarm_pending")
            assert len(script.requests) == requests_at_death
            assert cli("swarm", "status", batch)["state"] == "open"
            with tty("operator", "--session", "owner") as peer:
                peer.terminal(b"Enter sends")
                peer.send(b"/swarm on\r")
                peer.terminal(b"Local swarm on.")
                authority = " --retry-unknown" if cut == "partial" else ""
                peer.send(f"/swarm resume {batch} --generation 1{authority}\r".encode())
                peer.terminal(ITEMS[PENDING[-1]].encode())
            assert len(script.requests) == (requests_at_death + 2 if cut == "partial" else 7)
        if published_cut:
            worker_traces.mkdir()
            args = ("--trace-dir", str(worker_traces), "--trace-workers", "--trace-context")
            with tty("after-publication", "--resume-turn", turn, *args, fault="worker-compaction-published") as peer:
                assert peer.process.wait(timeout=timeout) == -signal.SIGKILL
            [opened] = cli("swarm", "list")
            batch = opened["id"]
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            prior_cuts = journal.streams(str(workspace), "coding-context")
            assert 1 <= len(prior_cuts) <= 3
            assert summary_sources and not any(script.workers.values())
            current = cli("swarm", "status", batch)
            assert all(member["dispatch_state"] == "before_first_request" for member in current["members"])
            with pytest.raises(sqlite3.IntegrityError, match="recorded worker compaction binding"):
                journal.append(
                    stream=batch, category="swarm", workspace=str(workspace), parent="owner",
                    expected_tail=current["through_seq"], command="old-client-resume", kind="batch.resumed",
                    body={"generation": 2, "ordinals": [1, 2, 3], "worker_checkpoint": 1,
                          "steering": 1, "member_control": 1},
                )
            assert cli("swarm", "status", batch)["through_seq"] == current["through_seq"]
            reopen(recover_batch=batch)
        elif not inline:
            reopen(approve=cut == "pending", browse_effect=cut == "slot")

        [only_batch] = cli("swarm", "list")
        if batch:
            assert only_batch["id"] == batch
        batch = only_batch["id"]
        status = cli("turn", "show", turn)
        assert status["closed"] and status["calls"][0]["swarm_batch"] == batch
        roster = cli("swarm", "status", batch)
        if cut in {"slot-timeout", "open"}:
            assert roster["member_timeout_seconds"] == 60
            assert all(isinstance(member.get("deadline"), float) for member in roster["members"])
        expected_generation = 3 if mixed or cut == "partial-authorized" else 2 if cut == "open" or partial or published_cut else 1
        assert roster["generation"] == expected_generation
        assert [member["result"]["summary"] for member in roster["members"]] == [
            finding(path, token) for path, token in ITEMS.items()
        ]
        timeline = cli("swarm", "timeline", batch)
        assert timeline["parent"]["turn_id"] == turn
        assert timeline["journal_tail"] == roster["through_seq"]
        assert timeline["batch_events"][-1]["parent_result_sealed"]
        assert timeline["batch_events"][-1]["generation"] == expected_generation
        if cut == "retained-complete-parent":
            [publication] = [entry for entry in timeline["batch_events"] if "retained_completion" in entry]
            assert publication["member"] == 1 and publication["generation"] == 1
            assert publication["retained_completion"]["settled_from"] == before_resume["through_seq"]
            assert len(script.requests) == requests_at_death + 1
        if cut == "partial":
            for member in (2, 3):
                requests = [entry for entry in timeline["worker_events"]
                            if entry["kind"] == "attempt.started" and entry["member"] == member]
                original = next(entry for entry in requests if entry["generation"] == 1 and entry["step"] == 1)
                [route] = original["provider_diagnostics"]["routes"]
                assert route["outcome"] == "unconfirmed"
                assert route["http"]["exchanges"] == [{"exchange": 1, "outcome": "unconfirmed"}]
                retried = [entry for entry in requests if entry["generation"] == expected_generation]
                assert retried and all(entry["provider_diagnostics"]["routes"][-1]["outcome"] == "returned"
                                       for entry in retried)
        if cut == "sealed":
            from wairu.sessions.swarm_timeline import format_swarm_timeline

            requests = [entry for entry in timeline["worker_events"] if entry["kind"] == "attempt.started"]
            assert len(requests) == 6
            for request in requests:
                [route] = request["provider_diagnostics"]["routes"]
                [exchange] = route["http"]["exchanges"]
                assert request["generation"] == 1 and exchange["status_code"] == 200
                assert route["outcome"] == "returned"
            terminal = format_swarm_timeline(timeline)
            assert "Member 1" in terminal and "Wire #1 HTTP 200" in terminal
        if fork_warmup:
            paths = sorted(worker_traces.glob(f"swarm-{batch}-3-*.jsonl"))
            capture_args = [arg for path in paths for arg in ("--capture", str(path))]
            joined = cli("swarm", "timeline", batch, "--member", "3", *capture_args)
            first = next(row for row in joined["worker_events"] if row["kind"] == "attempt.started")
            [observation] = first["observed_in"]
            assert observation["input_basis"]["prefix"]["source"] == "parent_fork"
            assert observation["input_basis"]["prefix"]["messages"] == roster["fork"]["messages"]
            [route] = observation["routes"]
            assert route["prepared_inputs"]["system"]["status"] == "matched"
            assert route["prepared_inputs"]["query"]["status"] == "matched"
            from llmcore.routing.context_manifest import AttemptContextPolicy

            if "history_probes" in inspect.signature(AttemptContextPolicy).parameters:
                for row in joined["worker_events"]:
                    if row["kind"] != "attempt.started":
                        continue
                    [request] = row["observed_in"]
                    [candidate] = request["routes"]
                    history = candidate["prepared_inputs"]["history"]
                    count = roster["fork"]["messages"]
                    assert len(history) == count and count > 0
                    assert [item["prefix_position"] for item in history] == list(range(1, count + 1))
                    expected_history = ["replaced", "replaced", "matched", "matched"] if compact else ["matched"] * count
                    assert [item["status"] for item in history] == expected_history
            if compact:
                [pressure] = [row for row in joined["worker_events"] if row["kind"] == "context.pressure"]
                assert pressure["outcome"] == "compacted" and pressure["after_tokens"] < pressure["before_tokens"]
                assert first["pressure_sequence"] == pressure["sequence"]
                assert roster["worker_compaction"] == "model"
                attempts = cli("budget", "show", budget, "--attempts")["attempts"]
                assert attempts and len(attempts) == len(set(summary_sources)) == len(summary_sources)
                assert all(row["owner"].startswith("handoff/") for row in attempts)
                assert any(row["state"] == "settled" for row in attempts)
                if not published_cut:
                    assert len(summary_sources) == 3 and pressure["summary_outcome"] == "validated"
        if partial:
            batch_events = {entry["sequence"]: entry for entry in timeline["batch_events"]}
            first_resume = next(entry for entry in batch_events.values() if entry["kind"] == "batch.resumed")
            [retained] = first_resume["retained_results"]
            assert retained["member"] == retained["generation"] == 1
            assert batch_events[retained["sequence"]]["kind"] == "member.result"
            if mixed:
                [admitted] = [entry for entry in batch_events.values() if "restart_members" in entry]
                assert admitted["generation"] == 3 and admitted["selected_members"] == [2, 3]
                assert admitted["restart_members"] == [3] and admitted["owner_recovery"] is True
                assert [member["stream_origin"] for member in roster["members"]] == [1, 1, 3]
            by_member = cli("swarm", "timeline", batch, "--member", "3")
            assert worker_events(by_member, 3) == worker_events(timeline, 3)
            assert {row["origin"] for row in by_member["worker_events"]} == (
                {1, 3} if mixed else {1}
            )
            for row in timeline["worker_events"]:
                if row["kind"] == "attempt.started":
                    start = batch_events[row["batch_start_sequence"]]
                    assert (start["member"], start["generation"], start["origin"]) == (
                        row["member"], row["generation"], row["origin"]
                    )
            if cut == "partial-authorized":
                [retry] = [row for row in by_member["worker_events"] if row["kind"] == "attempt.owner_retry"]
                [retried] = [row for row in by_member["worker_events"] if row.get("retry_sequence") == retry["sequence"]]
                assert retried["prior_start_sequence"] == retry["original_attempt_sequence"]
                assert retried["generation"] == 3
        if trace_workers:
            paths = sorted(worker_traces.glob(f"swarm-{batch}-3-*.jsonl"))
            args = [argument for path in paths for argument in ("--capture", str(path))]
            joined = cli("swarm", "timeline", batch, "--member", "3", *args)
            discovered = cli("swarm", "timeline", batch, "--member", "3")
            assert {Path(row["path"]) for row in discovered["captures"]} == set(paths)
            assert worker_events(discovered, 3) == worker_events(joined, 3)
            status, expired, output, error = fixture.invoke(
                host, [*config, "swarm", "watch", batch, "--member", "3", "--once", "--json", "--recorded-captures"],
                env, workspace, timeout,
            )
            assert status == 0 and not expired, error.decode(errors="replace")
            records = [json.loads(line) for line in output.splitlines()]
            states = [row for row in records if row.get("type") == "watch.trace_state"]
            assert {Path(row["path"]) for row in states} == set(paths)
            assert all(row["batch_id"] == batch and row["member"] == 3 for row in states)
            assert any(row["state"] == "interrupted" for row in states)
            native = [row for row in records if row.get("trace", {}).get("phase") == "adapter_entered"]
            assert native and all(row["link"] == "verified" for row in native)
            starts = {(row["turn_id"], row["sequence"], row["generation"]) for row in joined["worker_events"]
                      if row["kind"] == "attempt.started"}
            assert all((row["turn_id"], row["attempt_at"], row["generation"]) in starts for row in native)
            assert all(token.encode() not in output for token in ITEMS.values())
            assert {source["worker"]["generation"] for source in joined["captures"]} == (
                {1, 2, 3} if mixed else {1, expected_generation}
            )
            assert joined["captures"][0]["closed"] is False
            assert all(not source["unavailable_links"] for source in joined["captures"])
            assert all(("http_bodies" in source) == (cut == "partial-saved") for source in joined["captures"])
            by_capture = {source["number"]: source for source in joined["captures"]}
            routes = []
            for row in joined["worker_events"]:
                for observation in row.get("observed_in", ()):
                    source = by_capture[observation["capture"]]
                    if row["kind"] == "attempt.started":
                        assert source["worker"]["generation"] == row["generation"]
                        assert source["batch_start_sequence"] == row["batch_start_sequence"]
                        routes.extend(observation["routes"])
            assert any(exchange["status_code"] == 200 for route in routes for exchange in route["http"]["exchanges"])
            if multi_read:
                [second_result, first_result] = [
                    row for row in joined["worker_events"] if row["kind"] == "tool.result" and row["step"] == 1
                ]
                assert (second_result["invocation"], first_result["invocation"]) == (2, 1)
                ordered_sequences = [first_result["sequence"], second_result["sequence"]]
                requests = [
                    row for row in joined["worker_events"] if row["kind"] == "attempt.started" and row["step"] == 2
                ]
                assert [row["generation"] for row in requests] == [1, 2]
                for row in requests:
                    [observation] = row["observed_in"]
                    basis = observation["input_basis"]
                    assert basis["status"] == "verified" and basis["feedback_sequences"] == ordered_sequences
                    [route] = observation["routes"]
                    feedback = route["prepared_inputs"]["feedback"]
                    assert [match["result_sequence"] for match in feedback] == ordered_sequences
                    assert all(match["status"] == "matched" for match in feedback)
            if saved_replies:
                [adopted] = [row for row in joined["worker_events"] if row["kind"] == "attempt.reconciled"]
                [observed] = adopted["observed_in"]
                assert by_capture[observed["capture"]]["worker"]["generation"] == 2
                assert "routes" not in observed
                assert any(row.get("trace", {}).get("type") == "attempt.reconciled"
                           and row["trace"]["journal_seq"] == adopted["sequence"] for row in records)
                original = next(row for row in joined["worker_events"] if row["sequence"] == adopted["original_attempt_sequence"])
                assert original["generation"] == 1 and original["observed_in"][0]["routes"]
                if cut == "partial-saved":
                    assert any("request_text_candidate" in row.get("trace", {}) for row in records)
                    source = by_capture[original["observed_in"][0]["capture"]]
                    original_path = paths[source["number"] - 1]
                    [route] = original["observed_in"][0]["routes"]
                    selector = str(route["number"])
                    saved_body = tmp_path / "worker-request.json"
                    observed_body = cli("trace", "body", str(original_path), selector, "1", "--direction", "request",
                                        "--output", str(saved_body))
                    assert observed_body["state"] == "complete"
                    request = json.loads(saved_body.read_bytes())
                    assert request in [entry["body"] for entry in script.requests[:requests_at_death]]
                    assert ITEMS[PENDING[-1]] in json.dumps(request)
                    reply = cli("trace", "body", str(original_path), selector, "1", "--direction", "response")
                    assert reply["state"] == "complete"
                    copy = tmp_path / "worker-copy.jsonl"
                    copy.write_bytes(original_path.read_bytes())
                    copy.chmod(0o600)
                    assert cli("trace", "body", str(copy), selector, "1", "--direction", "request")["state"] == "different_trace"
                    for path in worker_traces.glob(f"{turn}-*.jsonl"):
                        assert "http_bodies" not in cli("trace", "show", str(path))
                    report_file = tmp_path / "shareable-worker.json"
                    cli("trace", "export", str(original_path), "--output", str(report_file))
                    public = report_file.read_text()
                    assert "http_bodies" not in public and ITEMS[PENDING[-1]] not in public
                    with tty("worker-body-viewer", "--session", "owner") as peer:
                        peer.terminal(b"Enter sends")
                        peer.send(f"/swarm timeline {batch} --member 3\r".encode())
                        peer.terminal(b"F4 Trace")
                        peer.send(b"\x1bOS")
                        peer.terminal(b"Return to timeline")
                        peer.send(b"\x1b[B" * (int(selector) - 1) + b"\r")
                        peer.send(b"\x1b[20~")
                        peer.terminal(b"Private request text")
                        peer.send(b"\x1b")
                        peer.terminal(b"Attempt")
                        peer.send(b"\x1b")
                        peer.terminal(b"F4 Trace")
                        peer.send(b"\x1b")
                        peer.terminal(b"Enter sends")
                        peer.send(f'/trace body "{original_path}" {selector} 1 request\r'.encode())
                        peer.terminal(b"HTTP request body")
                        peer.terminal(b"complete")
                        peer.send(b"/quit\r")
                        assert peer.process.wait(timeout=timeout) == 0
        resumed_requests = 1 if saved_replies else 4 if mixed else 3
        expected = requests_at_death + resumed_requests if partial else 8 + fork_warmup + len(summary_sources)
        assert len(script.requests) == expected and not script.failures
        if partial:
            assert roster["members"][0] == prior[0]
            assert [item["agent_id"] for item in roster["members"]] == [item["agent_id"] for item in prior]
            if not saved_replies:
                retained = PENDING[:-1] if mixed else PENDING
                assert all(script.retries[path] == {"read": "retained", "exact": True, "finished": True} for path in retained)
                if mixed:
                    assert script.retries[PENDING[-1]] == {"read": "repeated", "finished": True}
                    assert roster["members"][2]["stream_origin"] == 3
        feedback = fixture.native_feedback(script.requests[-1]["body"]["messages"], "q06_delegate")
        assert len(feedback) == 2
        payload = json.loads(feedback[1][1])
        assert payload["batch_id"] == batch and [m["item"] for m in payload["members"]] == list(ITEMS)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if multi_read:
            from wairu.sessions.swarm_reads import read_receipts

            for ordinal, path in enumerate(ITEMS, 1):
                reads = read_receipts(journal, str(workspace), batch, member=ordinal)
                assert all(row["source"] == path and row["confirmation"] for row in reads)
                if path not in PENDING:
                    assert len(reads) == 1
                    continue
                reused, additional = script.read_ids(path)
                assert [(row["call"], row["first"]) for row in reads] == [(reused, 1), (reused, 2), (additional, 3)]
                assert len({row["feedback"] for row in reads}) == 3
                assert len({row["feedback_sha256"] for row in reads}) == 3
                assert [row["confirmation"]["confirmed_generation"] for row in reads] == [1, 2, 2]
        if saved_replies:
            from llmcore import LLMCore

            from wairu.sessions.swarm_reads import read_counts

            counts = read_counts(journal, str(workspace), batch)
            assert set(counts) == {(member, 1) for member in (1, 2, 3)}
            assert counts[1, 1] == {"confirmed": 1, "unconfirmed": 0}
            supported = getattr(LLMCore, "supports_saved_buffered_tool_results", False) is True
            for member in (2, 3):
                assert counts[member, 1] == {"confirmed": int(supported), "unconfirmed": int(not supported)}
        if cut == "partial-authorized" or saved_replies:
            kind = "attempt.owner_retry" if cut == "partial-authorized" else "attempt.reconciled"
            for worker in journal.streams(str(workspace), "swarm-turn"):
                events = list(journal.replay(str(workspace), "swarm-turn", worker["id"]))
                member = events[0]["body"]["worker"]["member"]
                assert sum(event["kind"] == kind for event in events) == (member != 1)
        [seal] = [event["body"]["coding_result"] for event in journal.replay(str(workspace), "swarm", batch)
                  if event["kind"] == "batch.closed" and "coding_result" in event["body"]]
        assert feedback[1][1] == json.dumps(seal, indent=2)
        swarm_usage = read_swarm_usage(journal, str(workspace), batch)
        conversation_usage = read_conversation_swarm_usage(journal, str(workspace), "owner")
        assert conversation_usage["batches"] == 1
        for key in ("states", "usage_entries", "usage_samples", "input_tokens", "output_tokens"):
            assert conversation_usage[key] == swarm_usage[key]
        if cut == "sealed":
            assert swarm_usage["usage_entries"] == swarm_usage["fee_calls"] == 6
            assert conversation_usage["reported_fees_usd"] == pytest.approx(0.00075)
            assert conversation_usage["cached_input_tokens"] == 24 and conversation_usage["reasoning_tokens"] == 6
        assert read_conversation_swarm_usage(journal, str(workspace), "other") is None
        turn_usage = read_conversation_swarm_usage(journal, str(workspace), "owner", turn_id=turn)
        assert turn_usage == {**conversation_usage, "roots": [batch], "jobs": []}
        reopen(replay=True)
        assert len(script.requests) == expected
        if council:
            recovered_reads = {row["source"]: row for row in cli("council", "reads", batch)}
            for path in PENDING:
                row = recovered_reads[path]
                assert row["id"] == reads[path]["id"] and row["generation"] == 1
                assert row["confirmation"] is not None
                assert (row["confirmation"]["request_generation"], row["confirmation"]["confirmed_generation"],
                        row["confirmation"]["recovered"]) == (1, 2, True)
            other = tmp_path / "other-worktree"
            fixture.git(workspace, "worktree", "add", "--detach", str(other), "HEAD")
            refuse_council("Unknown swarm in this workspace", *council_args, cwd=other)
            changed = other / PENDING[0]
            changed.write_bytes(changed.read_bytes() + b"# different Git revision\n")
            fixture.git(other, "-c", "user.name=fixture", "-c", "user.email=fixture@localhost",
                        "-c", "commit.gpgSign=false", "commit", "-qam", "Changed source")
            newer = fixture.git(other, "rev-parse", "HEAD").strip()
            refuse_council("different file revision", *council_args, "--source-ref", newer)
            refuse_council("Duplicate passage", *council_args,
                           "--cite-read", f"seat1={batch}/{reads[PENDING[0]]['id']}")
            assert cli("council", "list") == []
            with tty("recovered-council", "--resume-turn", turn) as peer:
                peer.terminal(b"Q06_SWARM_REVIEW_COMPLETE")
                peer.send(f"/council reads {batch} --member 2\r".encode())
                peer.terminal(b"saved reply confirmed in generation 2")
                peer.send((f"/{shlex.join(council_args)}\r").encode())
                peer.terminal(b"Council ID")
                [entry] = cli("council", "list")
                identifier = entry["id"]
                memo = cli("council", "show", identifier)
                assert memo["recommendation"] is None and memo["votes"] == {"ship": 1, "hold": 1}
                assert memo["source_commit"] == git_before["head"]
                inspect_args = ["council", "inspect", identifier, "--recorded"]
                for path in PENDING:
                    inspect_args.extend(("--allow-source", path))
                peer.send((f"/{shlex.join(inspect_args)}\r").encode())
                peer.terminal(b"Council evidence")
                peer.terminal(b"generation 1 \xc2\xb7 saved reply confirmed in generation 2")
            evidence = cli(*inspect_args, "--json")
            for row, path in zip(evidence["rows"], PENDING, strict=True):
                [origin] = row["worker_reads"]
                assert origin["id"] == reads[path]["id"] and origin["commit"] == git_before["head"]
                assert origin["confirmation"] == recovered_reads[path]["confirmation"]
                token = ITEMS[path]
                start = (workspace / path).read_bytes().index(token.encode())
                assert row["quote"] == {
                    "text": token, "start": start, "end": start + len(token), "sha256": sha256(token.encode()).hexdigest(),
                }
            restricted = json.dumps(cli(*inspect_args[:-2], "--json"))
            assert ITEMS[PENDING[-1]] not in restricted and reads[PENDING[-1]]["id"] not in restricted
            assert len(script.requests) == expected + 2 and not script.failures
            assert fixture.git_state(workspace) == git_before
    assert fixture.snapshot(workspace) == before
