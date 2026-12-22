"""Inspect recorded council evidence delivery through native model endpoints."""

import json
import os
import re
import shlex
import signal
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from threading import Event, Lock

import pytest

from benchmarks import replacement
from tests.integration.test_anthropic_stream_recovery import (
    MODEL as CLAUDE,
)
from tests.integration.test_anthropic_stream_recovery import buffered_completion
from tests.integration.test_openai_responses_recovery import (
    MODEL as GPT,
)
from tests.integration.test_openai_responses_recovery import responses_completion
from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_council_inputs import VOTER_PRIOR_BALLOTS, inspect_local_council_inputs


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in a fresh process")
@pytest.mark.parametrize(("order", "guarded"), [("concurrent", False), ("concurrent", True), ("fixed", False)],
                         ids=("buffered", "guarded", "fixed"))
def test_council_resume_during_a_direct_provider_outage(tmp_path, order, guarded):
    from types import SimpleNamespace

    from wairu.cli.commands.council import format_memo
    from wairu.sessions.council import Seat
    from wairu.sessions.spending import BudgetLedger

    workspace = tmp_path / "work"
    workspace.mkdir()
    launcher = tmp_path / "wairu-cut"
    launcher.write_text(f"#!{sys.executable}\n" + """\
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

original = JournalWriter.record
async def record(self, command, kind, body, **kwargs):
    result = await original(self, command, kind, body, **kwargs)
    if kind == "council.opened" and os.getenv("STOP_AT_OPENING"):
        print(self.id, flush=True)
        os.killpg(os.getpid(), signal.SIGKILL)
    return result

JournalWriter.record = record
main()
""")
    launcher.chmod(0o700)

    def answer(body):
        user = next(row["content"] for row in body["messages"] if row["role"] == "user")
        brief = json.loads(user)
        assert brief["question"] == "Can we ship?"
        return json.dumps({
            "choice": "ship", "rationale": "The independent check passed.",
            "strongest_objection": "Recheck the target.", "verification": "Run the fixture.",
        })

    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=answer)
    with replacement.serve(script) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        profile = Path(flags[1])

        def configure(*, first=False, second=False):
            profile.write_text(
                '[llmcore]\ndefault_provider="east"\nprovider_warm_up_enabled=false\n'
                '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
                + "".join(
                    f'[providers.{route}]\ntype="deepseek"\nbase_url="{endpoint}/{route}/v1"\n'
                    f'default_model="{replacement.MODEL}"\nthinking="disabled"\n'
                    + (f'api_key="{replacement.KEY}"\n' if available else "")
                    for route, available in [("east", first), ("west", second)]
                )
            )

        def cli(*args, expected, **extra_env):
            code, expired, out, err = replacement.invoke(
                launcher, [*flags[:2], "council", *args], {**env, **extra_env}, workspace, 45,
            )
            assert not expired and not script.failures and code == expected, (
                f"exit {code}, expected {expected}\n{out.decode()}\n{err.decode()}\n{script.failures}"
            )
            return out

        def providers():
            return [row["path"].split("/")[1] for row in script.requests]

        configure(first=True, second=True)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(10**9, 4096) if guarded else None
        budget_args = ["--budget", budget, "--guarded-stream"] if budget else []
        council = cli(
            "run", "--question", "Can we ship?", "--option", "ship", "--option", "hold",
            "--seat", f"review-east=east:{replacement.MODEL}", "--seat", f"review-west=west:{replacement.MODEL}",
            "--record", "--max-rounds", "2", "--order", order, *budget_args,
            expected=-signal.SIGKILL, STOP_AT_OPENING="1",
        ).decode().strip()

        def history():
            return list(journal.replay(str(workspace), "council", council))

        [opened] = history()
        assert providers() == []
        configure(second=True)
        if order == "fixed":
            cli("resume", council, expected=2)
            assert providers() == [] and history() == [opened]
            configure(first=True, second=True)
            cli("resume", council, expected=0)
            assert providers() == ["east", "west", "east", "west"]
            return

        assert all(Seat.from_record(seat).destination_bindings() for seat in opened["body"]["pinned_seats"])
        partial = json.loads(cli("resume", council, expected=1))
        assert partial["status"] == "incomplete"
        assert partial["deferred_voters"] == [{"seat": "review-east", "provider": "east"}]
        assert "review-east · provider east unavailable" in format_memo(partial)
        assert not partial.get("unconfirmed")
        assert providers() == ["west"]
        [west_vote] = [event for event in history() if event["kind"] == "seat.returned"]
        assert west_vote["body"]["record"]["seat"] == "review-west"
        assert not any(event["kind"] == "round.sealed" for event in history())

        configure()
        saved = history()
        stalled = json.loads(cli("resume", council, expected=1))
        assert stalled["deferred_voters"] == partial["deferred_voters"]
        assert history() == saved and providers() == ["west"]

        configure(first=True)
        profile.write_text(profile.read_text().replace(f"{endpoint}/east/v1", f"{endpoint}/changed/v1"))
        cli("resume", council, expected=2)
        assert history() == saved and providers() == ["west"]

        configure(first=True)
        cli("resume", council, expected=2)
        assert history()[west_vote["seq"] - 1] == west_vote
        assert providers() == ["west", "east"]
        assert [event["body"]["round"] for event in history() if event["kind"] == "round.sealed"] == [1]

        configure(first=True, second=True)
        memo = json.loads(cli("resume", council, expected=0))
        assert len(memo["rounds"]) == 2
        assert sorted(providers()) == ["east", "east", "west", "west"]
        assert len([event for event in history() if event["kind"] == "council.closed"]) == 1
        if budget:
            assert [attempt["state"] for attempt in ledger.status(budget, attempts=True)["attempts"]] == ["settled"] * 4


@pytest.mark.parametrize("failure", ["malformed", "cutoff", "overrun", "citation", "legacy-cutoff",
                                     "conversation-cutoff", "conversation-interrupted"])
def test_retry_ballots_keeps_cited_vote_and_dispatches_only_the_replacement(tmp_path, monkeypatch, failure):
    from types import SimpleNamespace

    broken, peer, fresh = "gpuai/qwen3.8-flash", "gpuai/gpt-oss-120b", "gpuai/glm-5.3-flash"
    rejected_text = "UNTRUSTED_BALLOT_TEXT"
    complete = replacement.completion

    in_conversation = failure.startswith("conversation-")
    cutoff = in_conversation or failure in {"cutoff", "legacy-cutoff"}
    first_replacement = Event()
    release_replacement = Event()

    def completion(body, reply):
        mime, content = complete(body, reply)
        if cutoff and body["model"] == broken:
            assert '"finish_reason": "stop"' in content
            content = content.replace('"finish_reason": "stop"', '"finish_reason": "length"')
        elif failure == "overrun" and body["model"] == broken:
            reply = json.loads(content)
            reported = body["max_tokens"] + 120
            reply["usage"] = {"prompt_tokens": 20, "completion_tokens": reported, "total_tokens": 20 + reported}
            content = json.dumps(reply)
        return mime, content

    monkeypatch.setattr(replacement, "completion", completion)

    def answer(body):
        rejected = body["model"] == broken
        if rejected and (failure == "malformed" or cutoff):
            return rejected_text
        brief = json.loads(next(message["content"] for message in body["messages"] if message["role"] == "user"))
        [source] = brief["source_passages"]
        assert "previous_round" not in brief
        if failure == "conversation-interrupted" and body["model"] == fresh and not first_replacement.is_set():
            def hold_until_stopped():
                first_replacement.set()
                release_replacement.wait(22)

            return hold_until_stopped
        return json.dumps({
            "choice": "A", "rationale": rejected_text if rejected else "The recorded line supports A.",
            "strongest_objection": "A has a cost.",
            "verification": "Run the fixture.",
            "citations": [{"field": "rationale", "entry_id": source["entry_id"], "line": 9 if rejected else 1}],
        })

    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=answer)
    (tmp_path / "broken.txt").write_text("Replacement seat evidence\n")
    (tmp_path / "peer.txt").write_text("Peer-only evidence\n")
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env["GPUAI_API_KEY"] = replacement.KEY
        profile = tmp_path / "retry.toml"
        entry = Path(sys.executable).with_name("wairu")
        launch = [str(entry), "--config", str(profile)]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")

        def configure(routes):
            profile.write_text(
                f'[llmcore]\ndefault_provider="{next(iter(routes))}"\n'
                + "".join(
                    f'[providers.{name}]\ntype="gpuai"\nbase_url="{endpoint}/v1"\n'
                    f'default_model="{model}"\ntransport="httpx"\n'
                    for name, model in routes.items()
                )
                + '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
                + f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
            )

        def invoke(*args, code=0, launcher=None):
            result = subprocess.run(
                [*(launcher or [str(entry)]), "--config", str(profile), "council", *args], cwd=tmp_path, env=env,
                capture_output=True, text=True, timeout=35,
            )
            assert result.returncode == code, (result.stdout, result.stderr, script.failures)
            return json.loads(result.stdout) if code == 0 else result.stderr

        def classic_launch(session):
            return [*launch, "run", "--no-tui", "--session", session]

        def classic(*commands, session="ballot-owner"):
            result = subprocess.run(
                classic_launch(session), cwd=tmp_path, env={**env, "COLUMNS": "80"},
                input="\n".join((*commands, "/quit", "")), capture_output=True, text=True, timeout=35,
            )
            assert result.returncode == 0, (result.stdout, result.stderr, script.failures)
            return result.stdout

        configure({"broken": broken, "peer": peer})
        original_args = (
            "run", "--question", "Which change?", "--option", "A", "--option", "B",
            "--seat", f"reviewer=broken:{broken}", "--seat", f"peer=peer:{peer}",
            "--seat-role", "reviewer=wairu/council/roles/verifier", "--prompt-ballots", "--line-citations",
            "--source-workspace", "--require-cite", "reviewer=broken.txt:1-1", "--require-cite", "peer=peer.txt:1-1",
            "--min-votes", "2", "--record", "--prior-output-feedback", "--prior-citation-feedback",
        )
        if in_conversation:
            classic("/council " + shlex.join(original_args))
            [stream] = journal.streams(str(tmp_path), "council")
            original = invoke("show", stream["id"])
        else:
            original = invoke(*original_args)
        assert original["status"] == "unresolved"
        bad, good = original["seats"]
        assert bad["status"] == "invalid_ballot" and good["status"] == "voted"
        parent = original["council_id"]
        configure({"fresh": fresh})
        args = ("retry-ballots", parent, "--replace", f"reviewer=fresh:{fresh}", "--max-output-tokens", "2048")
        if in_conversation:
            from importlib.util import find_spec

            slash = "/council " + shlex.join(args)
            assert "original Wairu conversation" in invoke(*args, "--preview", code=2)
            assert "different parent session" in classic(f"{slash} --preview", session="another-conversation")
            preview_text = classic(f"{slash} --preview")
            child = re.search(r"Child preview · ([0-9a-f]{32})", preview_text)[1]
            assert "plan differs from the preview" in classic(f"{slash} --expect-retry {'a' * 32}")
            assert len(script.requests) == 2 and len(journal.streams(str(tmp_path), "council")) == 1
            marker = f"Retry guidance from Council {parent}"
            pinned = f"{slash} --expect-retry {child}"
            if failure == "conversation-interrupted":
                with subprocess.Popen(
                    classic_launch("ballot-owner"), cwd=tmp_path, env=env, stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True,
                ) as process:
                    try:
                        process.stdin.write(f"{pinned}\n")
                        process.stdin.flush()
                        assert first_replacement.wait(20), "replacement did not dispatch"
                    finally:
                        process.kill()
                        process.wait(timeout=5)
                        release_replacement.set()
                partial = invoke("show", child)
                assert partial["status"] == "incomplete"
                [unconfirmed] = partial["unconfirmed"]
                cursor, seq = partial["through_seq"], unconfirmed["started_seq"]
                assert "different parent session" in classic(f"/council resume {child}", session="another-conversation")
                assert "unconfirmed outcome" in classic(f"/council resume {child}")
                assert len(script.requests) == 3
                pinned = f"/council resume {child} --retry-unknown-at {cursor} --retry-request {seq}"
            if find_spec("avui") is None:
                assert marker in classic(pinned)
            else:
                from tests.unit.test_avui_app import run_terminal_case

                terminal_env = {**env, "TERM": "xterm-256color", "COLORTERM": "truecolor"}
                terminal_env.pop("NO_COLOR", None)
                run_terminal_case(
                    [str(entry.with_name("wairu-next")), *launch[1:], "run", "--session", "ballot-owner"], terminal_env,
                    [("Enter sends", f"{slash} --preview\r".encode()),
                     (f"Child preview · {child}", pinned.encode() + b"\x1bv"),
                     (("FAROL", pinned.split()[-2]), b"\r"), (marker, b"/quit\r")],
                    cwd=tmp_path, dimensions=(24, 80), visible=True, line_input=False,
                )
            recovered = invoke("show", child)
            assert recovered["recommendation"] == "A"
            assert recovered["seats"][1]["carried_from"]["council_id"] == parent
            assert recovered["seats"][0]["previous_output_feedback"]["issue"] == "output_limit"
            [opened, *_] = journal.replay(str(tmp_path), "council", child)
            [parent_opened, *_] = journal.replay(str(tmp_path), "council", parent)
            assert opened["body"]["owner_parent"] == parent_opened["body"]["owner_parent"]
            assert opened["body"]["conversation_id"] == parent_opened["body"]["conversation_id"] == "ballot-owner"
            assert marker in classic(f"/council resume {child}")
            assert len(script.requests) == (4 if failure == "conversation-interrupted" else 3) and not script.failures
            return
        error = invoke("retry-ballots", parent, "--replace", f"peer=fresh:{fresh}", code=2)
        assert "distinct failed" in error
        if failure == "legacy-cutoff":
            legacy_cli = """
from functools import partial
from wairu.cli.main import main
from wairu.sessions import council_ballot_retry

council_ballot_retry.prepare_ballot_retry = partial(council_ballot_retry.prepare_ballot_retry, with_feedback=False)
main()
"""
            old = invoke(*args, launcher=[sys.executable, "-B", "-c", legacy_cli])
            assert old["seats"][0].get("previous_output_feedback") is None
            assert invoke(*args, "--preview")["council_id"] == old["council_id"]
            assert invoke(*args) == old
            updated = invoke(*args, "--preview", "--prior-output-feedback")
            assert updated["council_id"] != old["council_id"]
            assert updated["ballot_retry"]["feedback"]["reviewer"]["previous_output_feedback"]["issue"] == "output_limit"
            assert len(script.requests) == 3 and not script.failures
            return
        preview = invoke(*args, "--preview")
        assert list(preview["ballot_retry"]["carried"]) == ["peer"]
        key = {"cutoff": "previous_output_feedback", "overrun": "previous_output_feedback",
               "citation": "previous_citation_feedback"}.get(failure)
        hint = None
        if key:
            hint = preview["ballot_retry"]["feedback"]["reviewer"][key]
            assert hint["issue"] == bad["completion_issue"] and hint["round"] == 1
            if failure == "overrun":
                assert hint["issue"] == "output_budget_exceeded"
                assert bad["output_budget_overrun"]["reported_tokens"] == bad["output_budget_overrun"]["limit"] + 120
            assert list(preview["ballot_retry"]["feedback"]) == ["reviewer"]
            assert rejected_text not in json.dumps(preview)
            disabled = invoke(*args, "--preview", "--no-prior-output-feedback", "--no-prior-citation-feedback")
            assert "feedback" not in disabled["ballot_retry"] and disabled["council_id"] != preview["council_id"]
        else:
            assert "feedback" not in preview["ballot_retry"]
        assert len(script.requests) == 2
        (tmp_path / "broken.txt").write_text("Different live evidence\n")
        recovered = invoke(*args)
        assert recovered["recommendation"] == "A" and recovered["votes"] == {"A": 2, "B": 0}
        assert recovered["council_id"] == preview["council_id"]
        completed, carried = recovered["seats"]
        assert completed["source_citations"] and carried["source_citations"] == good["source_citations"]
        assert carried["usage"] is None and carried["carried_from"]["council_id"] == parent
        assert recovered["source_packet_sha256"] == original["source_packet_sha256"]
        [before] = [request["body"] for request in script.requests if request["body"]["model"] == broken]
        after = script.requests[-1]["body"]
        assert after["model"] == fresh and after["max_tokens"] == 2048
        if key:
            sent = deepcopy(after["messages"])
            [user] = [message for message in sent if message["role"] == "user"]
            prior = next(message["content"] for message in before["messages"] if message["role"] == "user")
            brief = json.loads(user["content"])
            assert brief.pop(key) == hint == completed[key]
            assert brief == json.loads(prior)
            user["content"] = prior
            assert before["messages"] == sent and rejected_text not in json.dumps(after["messages"])
            assert completed["feedback_source"] == {"council_id": parent, "seal_seq": preview["ballot_retry"]["seal_seq"]}
        else:
            assert before["messages"] == after["messages"]
        assert invoke("show", parent) == original
        timeline = invoke("timeline", recovered["council_id"])
        [carry] = [event for event in timeline["events"] if event["kind"] == "seat.carried"]
        assert carry["source_council"] == parent and carry["source_seal_sequence"] == carried["carried_from"]["seal_seq"]
        assert invoke(*args) == recovered and len(script.requests) == 3 and not script.failures
        if failure == "cutoff":
            from importlib.util import find_spec

            from tests.unit.test_avui_app import run_terminal_case
            from wairu.sessions.council_ballot_retry import load_ballot_retry_parent

            invalid = deepcopy(preview["ballot_retry"])
            invalid["feedback"]["reviewer"][key]["instruction"] = "A different instruction."
            with journal.transaction() as db, pytest.raises(ValueError, match="feedback differs"):
                load_ballot_retry_parent(db, str(tmp_path), invalid)
            reason = f"Retry guidance from Council {parent}"
            inspect = f"/council show {recovered['council_id']}"
            classic = subprocess.run(
                [str(entry), "--config", str(profile)], cwd=tmp_path, env={**env, "COLUMNS": "80"},
                input=f"{inspect}\n/quit\n", capture_output=True, text=True, timeout=25,
            )
            assert classic.returncode == 0 and reason in " ".join(classic.stdout.split()), classic.stderr
            if find_spec("avui") is not None:
                terminal_env = {**env, "TERM": "xterm-256color", "COLORTERM": "truecolor"}
                terminal_env.pop("NO_COLOR", None)
                run_terminal_case(
                    [str(entry.with_name("wairu-next")), "--config", str(profile)], terminal_env,
                    [("Enter sends", f"{inspect}\r".encode()), (reason, b"/quit\r")],
                    cwd=tmp_path, dimensions=(24, 80), visible=True, line_input=False,
                )
            assert len(script.requests) == 3


@pytest.mark.parametrize("override_timeout", [False, True])
def test_council_retries_only_the_seat_that_timed_out_reading_the_provider(tmp_path, override_timeout):
    from types import SimpleNamespace

    from wairu.cli.commands.council import format_memo

    slow, fast = "gpuai/qwen3.8-flash", "gpuai/gpt-oss-120b"
    adapter = "vllm" if override_timeout else "gpuai"
    recovered = Event()
    ballot = json.dumps({
        "choice": "A", "rationale": "Evidence supports A.", "strongest_objection": "A has a cost.",
        "verification": "Run the fixture.",
    })

    def delayed_ballot():
        recovered.wait(2.5 if override_timeout else 6)
        return ballot

    def answer(body):
        return delayed_ballot if body["model"] == slow and not recovered.is_set() else ballot

    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=answer)
    catalog = [{"id": model, "root": model, "max_model_len": 32768} for model in (slow, fast)]
    with replacement.serve(script, catalog=catalog if override_timeout else None) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env["GPUAI_API_KEY"] = replacement.KEY
        profile = tmp_path / "gpuai.toml"
        profile.write_text(
            '[llmcore]\ndefault_provider="gpuai"\nprovider_retry_max_attempts=1\n'
            + "".join(
                f'[providers.{name}]\ntype="{adapter}"\nbase_url="{endpoint}/v1"\n'
                f'default_model="{model}"\ntransport="httpx"\ntimeout=1\nmax_retries=0\n'
                + ('fallback_context_length=32768\n' if override_timeout else '')
                for name, model in (("gpuai", slow), ("peer", fast))
            )
            + '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            + f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
        )
        entry = Path(sys.executable).with_name("wairu")

        def invoke(*args):
            return subprocess.run(
                [str(entry), "--config", str(profile), "council", *args], cwd=tmp_path, env=env,
                capture_output=True, text=True, timeout=30,
            )

        run = invoke("run", "--question", "Which change?", "--option", "A", "--option", "B",
                     "--seat", f"slow=gpuai:{slow}", "--seat", f"peer=peer:{fast}",
                     "--hold-read-timeouts", "--prompt-ballots", "--min-votes", "2")
        assert run.returncode == 1 and run.stdout.startswith("{"), (run.stdout, run.stderr, script.failures)
        incomplete = json.loads(run.stdout)
        assert incomplete["status"] == "incomplete"
        identifier = incomplete["council_id"]
        show = invoke("show", identifier)
        assert show.returncode == 0, show.stderr
        state = json.loads(show.stdout)
        [pending] = state["unconfirmed"]
        assert pending["seat"] == "slow" and pending["attempt"] == 1
        assert pending["failure"] == {"kind": "transport_timeout", "timeout_scope": "read"}
        display = format_memo(state)
        assert "provider read timed out" in display
        assert f"--retry-unknown-at {state['through_seq']} --retry-request {pending['started_seq']}" in display
        [peer_vote] = [event for event in state["events"] if event["kind"] == "seat.returned"]
        assert peer_vote["body"]["record"]["seat"] == "peer"
        assert peer_vote["body"]["record"]["status"] == "voted"
        assert not any(event["kind"] == "round.sealed" for event in state["events"])
        assert sorted(row["body"]["model"] for row in script.requests) == sorted([fast, slow])

        if not override_timeout:
            recovered.set()
        observe = invoke("resume", identifier)
        assert observe.returncode != 0 and "unconfirmed outcome" in observe.stderr, observe.stderr
        selected = ["--retry-request", str(pending["started_seq"])]
        stale = invoke("resume", identifier, "--retry-unknown-at", str(state["through_seq"] - 1), *selected)
        assert stale.returncode != 0 and len(script.requests) == 2, (stale.stdout, stale.stderr)

        command = ("resume", identifier, "--retry-unknown-at", str(state["through_seq"]), *selected)
        if override_timeout:
            missing_cursor = invoke("resume", identifier, "--retry-read-timeout", "8")
            assert missing_cursor.returncode == 2 and "--retry-request" in missing_cursor.stderr
            assert len(script.requests) == 2

            cut = """
import os
from wairu.cli.main import main
from wairu.sessions.council_review import CouncilReview

original = CouncilReview.authorize_retry
async def stop_after_authorization(self, *args, **kwargs):
    await original(self, *args, **kwargs)
    os._exit(74)

CouncilReview.authorize_retry = stop_after_authorization
main()
"""
            code, expired, out, err = replacement.invoke(
                sys.executable, ["-I", "-B", "-c", cut, "--config", str(profile), "council",
                                 *command, "--retry-read-timeout", "8"], env, tmp_path, 30,
            )
            assert code == 74 and not expired and len(script.requests) == 2, (out, err, script.failures)
            waiting = json.loads(invoke("show", identifier).stdout)
            assert waiting["authorized_retry"]["http_read_timeout"] == 8
            assert "--retry-read-timeout 8" in format_memo(waiting)
            changed = invoke(*command, "--retry-read-timeout", "7")
            assert changed.returncode == 2 and "read timeout" in changed.stderr
            assert len(script.requests) == 2

        resume = invoke(*command)
        assert resume.returncode == 0, (resume.stdout, resume.stderr, script.failures)
        final = json.loads(resume.stdout)
        assert final["recommendation"] == "A"
        assert all(row["status"] == "voted" for row in final["seats"])
        assert [row["body"]["model"] for row in script.requests].count(fast) == 1
        original, retry = [row["body"] for row in script.requests if row["body"]["model"] == slow]
        assert retry == original
        if override_timeout:
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            events = journal.events(str(tmp_path), "council", identifier)
            [retry_start] = [event["body"] for event in events if event["kind"] == "seat.started"
                             and event["body"].get("attempt") == 2]
            assert retry_start["http_read_timeout"] == 8
            timeline = invoke("timeline", identifier)
            assert timeline.returncode == 0, timeline.stderr
            [start] = [event for event in json.loads(timeline.stdout)["events"]
                       if event["kind"] == "seat.started" and event.get("attempt") == 2]
            assert start["http_read_timeout"] == 8 and start["prior_start_sequence"] == pending["started_seq"]
        assert not script.failures


# Simulate a provider adapter rewriting the serialized payload after llmcore
# reports its prepared messages. The real transport still sends the mutation.
_ADAPTER_EDIT = """
import json
from llmcore.providers.anthropic_provider import AnthropicProvider
from wairu.cli.main import main

original = AnthropicProvider._direct_messages

async def change_facilitator(self, body, model, **options):
    [user] = [row for row in body["messages"] if row.get("role") == "user"]
    [block] = user["content"]
    brief = json.loads(block["text"])
    if "source_round" in brief:
        outside_grant = {"entry_id": "outside-grant", "source": "outside-brief.md", "text": "injected-on-wire"}
        if brief["source_passages"]:
            original_first, original_second, _ = brief["source_passages"]
            brief["source_passages"] = [{**original_second, "text": "edited-at-serialization"}, original_first, outside_grant]
        else:
            brief["source_passages"] = [outside_grant]
        included, withheld = brief["previous_round"]
        brief["previous_round"] = [
            {**withheld, "ballot": {"rationale": "inserted-into-withheld-ballot"}},
            included,
            {"seat": "outside-ballot-seat", "status": "voted", "ballot": {"choice": "B"}},
        ]
        block["text"] = json.dumps(brief)
    elif "previous_round" in brief:
        withheld = next(row for row in brief["previous_round"] if row["status"] == "withheld")
        withheld["ballot"] = {"rationale": "inserted-into-withheld-ballot"}
        block["text"] = json.dumps(brief)
    return await original(self, body, model, **options)

AnthropicProvider._direct_messages = change_facilitator
main()
"""

_PREPARATION_EDIT = """
import json
from llmcore.routing.observations import ResolvedObservation
from wairu.cli.main import main

original = ResolvedObservation.enter_adapter

def change_prepared(self, context, tools, details=None, **options):
    [user] = [row for row in context if row.role == "user"]
    brief = json.loads(user.content)
    if "source_round" in brief:
        first, second, _, duplicate = brief["source_passages"]
        outside = {"entry_id": "outside-grant", "source": "outside-brief.md", "text": "injected-at-preparation"}
        brief["source_passages"] = [
            {**second, "text": "edited-at-preparation"}, first, duplicate, duplicate, outside,
        ]
        included, _ = brief["previous_round"]
        brief["previous_round"] = [included, included]
        user.content = json.dumps(brief)
    return original(self, context, tools, details, **options)

ResolvedObservation.enter_adapter = change_prepared
main()
"""


class CouncilScript:
    def __init__(self):
        self.lock = Lock()
        self.requests = []
        self.failures = []
        self.received = []

    def answer(self, request):
        if request.get("stream"):
            raise ValueError("Expected buffered council requests")
        if request["model"] == CLAUDE:
            [user] = [row for row in request["messages"] if row.get("role") == "user"]
            [content] = user["content"]
            if content.get("type") != "text":
                raise ValueError("Expected the native Claude user text block")
            if request.get("max_tokens") != 1200:
                raise ValueError("The Claude output limit changed")
            raw = content["text"]
        elif request["model"] == GPT:
            [user] = [row for row in request["input"] if row.get("role") == "user"]
            if request.get("store") is not False:
                raise ValueError("Expected local-only Responses history")
            if request.get("max_output_tokens") != 1200:
                raise ValueError("The Responses output limit changed")
            raw = user["content"]
        else:
            raise ValueError("Unexpected council model")
        brief = json.loads(raw)
        self.received.append((request["model"], brief))
        if "source_round" in brief:
            if any(item["source"] == "private-note.md" for item in brief["source_passages"]):
                raise ValueError("The facilitator received a seat-only passage")
            return json.dumps({"challenges": [{
                "source": "reviewer", "target": "claude", "field": "verification",
                "question": "Which check is most relevant?",
            }]})
        second_round = "previous_round" in brief
        return json.dumps({
            "choice": "A" if request["model"] == CLAUDE or second_round else "B",
            "rationale": "The fixture evidence supports this choice.",
            "strongest_objection": "An earlier source may be stale.",
            "verification": "Check the source revision.",
        })


@pytest.mark.parametrize(
    ("enforce", "recover"),
    [(True, False), (False, False), (True, True)],
    ids=["reject", "explicit-opt-out", "repair-next-round"],
)
def test_installed_council_checks_a_valid_reply_against_the_wire_output_cap(tmp_path, monkeypatch, enforce, recover):
    from types import SimpleNamespace

    over, within = "gpuai/qwen3.8-flash", "gpuai/gpt-oss-120b"
    cap = 3000
    valid_ballot = json.dumps({
        "choice": "A", "rationale": "Evidence supports A.", "strongest_objection": "A has a cost.",
        "verification": "Run the fixture.",
    })
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=lambda _body: valid_ballot)
    original_completion = replacement.completion

    def brief(body):
        return json.loads(next(row["content"] for row in reversed(body["messages"]) if row["role"] == "user"))

    def complete(body, answer):
        content_type, data = original_completion(body, answer)
        payload = json.loads(data)
        completion = 3606 if body["model"] == over and "previous_round" not in brief(body) else cap
        payload["usage"] = {"prompt_tokens": 20, "completion_tokens": completion, "total_tokens": 20 + completion}
        return content_type, json.dumps(payload)

    monkeypatch.setattr(replacement, "completion", complete)
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env["GPUAI_API_KEY"] = replacement.KEY
        profile = tmp_path / "gpuai.toml"
        profile.write_text(
            '[llmcore]\ndefault_provider="gpuai"\n'
            + "".join(
                f'[providers.{name}]\ntype="gpuai"\nbase_url="{endpoint}/v1"\n'
                f'default_model="{model}"\ntransport="httpx"\n'
                for name, model in (("gpuai", over), ("review", within))
            )
            + '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            + f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
        )
        entry = Path(sys.executable).with_name("wairu")
        assert entry.is_file(), "Requires the installed Wairu entry point"
        prefix = [str(entry), "--config", str(profile)]
        launch = subprocess.run(
            [*prefix, "council", "run", "--question", "Which change?", "--option", "A", "--option", "B",
             "--seat", f"over=gpuai:{over}", "--seat", f"within=review:{within}", "--record", "--prompt-ballots",
             "--max-output-tokens", str(cap), "--count-reasoning-tokens", "--min-votes", "2",
             "--max-rounds", "2" if recover else "1",
             *([] if enforce else ["--no-enforce-output-budget"])],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=45,
        )
        assert launch.stdout.startswith("{"), (launch.stdout, launch.stderr, script.failures)
        memo = json.loads(launch.stdout)
        first_round = memo["rounds"][0] if recover else memo
        rejected, accepted = first_round["seats"]
        assert len(script.requests) == (4 if recover else 2) and not script.failures
        assert all(row["body"]["max_tokens"] == cap for row in script.requests)
        assert accepted["status"] == "voted" and accepted["usage"]["completion_tokens"] == cap
        assert rejected["usage"]["completion_tokens"] == 3606 and rejected["usage"]["token_source"] == "provider"
        assert rejected["finish_reason"] == "stop"
        if enforce:
            assert rejected["status"] == "invalid_ballot"
            assert rejected["completion_issue"] == "output_budget_exceeded"
            assert rejected["output_budget_overrun"] == {"component": "total", "reported_tokens": 3606, "limit": cap}
            assert "ballot" not in rejected and first_round["recommendation"] is None
            timeline = subprocess.run(
                [*prefix, "council", "timeline", memo["council_id"], "--tree"], cwd=tmp_path, env=env,
                capture_output=True, text=True, timeout=15,
            )
            assert timeline.returncode == 0 and "exceeded the admitted token budget" in timeline.stdout
        else:
            assert rejected["status"] == "voted" and "completion_issue" not in rejected
            assert memo["recommendation"] == "A"
        if recover:
            resumed, unaffected = memo["rounds"][1]["seats"]
            assert resumed["status"] == unaffected["status"] == "voted"
            assert resumed["previous_output_feedback"]["issue"] == "output_budget_exceeded"
            assert "previous_output_feedback" not in unaffected
            for row in script.requests:
                payload = brief(row["body"])
                expected = "previous_round" in payload and row["body"]["model"] == over
                assert ("previous_output_feedback" in payload) is expected


@pytest.mark.parametrize(("streamed", "cut", "enforce", "sdk"), [
    (False, False, True, None), (True, False, True, None), (False, True, True, None), (True, True, True, None),
    (False, False, False, None), (False, True, True, "deepseek"), (True, True, True, "deepseek"),
    (False, True, True, "kimi"), (True, True, True, "kimi"),
], ids=["buffered", "streamed", "recover-buffered", "recover-streamed", "opt-out",
        "deepseek-buffered", "deepseek-streamed", "kimi-buffered", "kimi-streamed"])
def test_guarded_council_recovers_metered_text_and_checks_output(tmp_path, monkeypatch, streamed, cut, enforce, sdk):
    import os
    from types import SimpleNamespace

    from wairu.sessions.spending import BudgetLedger

    routes = (sdk, "kimi" if sdk == "deepseek" else "deepseek") if sdk else ("review", "review")
    over, within = "fixture/over", "fixture/within"
    ballot = json.dumps({"choice": "A", "rationale": "Evidence supports A.",
                         "strongest_objection": "The change has a cost.", "verification": "Run checks."})
    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=lambda _body: ballot)
    original = replacement.completion

    def complete(body, answer):
        media, data = original(body, answer)
        reasoning = 65 if body["model"] == over else 25
        usage = {"prompt_tokens": 20, "completion_tokens": 125, "total_tokens": 145,
                 "completion_tokens_details": {"reasoning_tokens": reasoning}, "prompt_tokens_details": {"cached_tokens": 4}}
        if body.get("stream"):
            return media, data.replace('"usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}',
                                       '"usage": ' + json.dumps(usage)).replace(
                                           '"content":', '"reasoning_content": "private fixture marker", "content":')
        reply = json.loads(data)
        reply["choices"][0]["message"]["reasoning_content"] = "private fixture marker"
        return media, json.dumps({**reply, "usage": usage})

    monkeypatch.setattr(replacement, "completion", complete)
    stop_after_stage = """
import os
from wairu.cli.main import main
from wairu.sessions.spending import BudgetLedger

finish = BudgetLedger.finish
def stop(self, budget, owner, *args, **kwargs):
    if owner.endswith('/seat/over'):
        os._exit(73)
    return finish(self, budget, owner, *args, **kwargs)

BudgetLedger.finish = stop
main()
"""
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        cards = tmp_path / "cards"
        cards.mkdir()
        for provider, name in zip(routes, (over, within), strict=True):
            (cards / (name.split("/")[1] + ".json")).write_text(json.dumps({
                "provider": provider, "model_type": "chat", "model_id": name,
                "context": {"max_input_tokens": 8192, "max_output_tokens": 150},
                "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
            }))
        profile = tmp_path / "vllm.toml"
        providers = (
            "".join(f'[providers.{provider}]\ntype="{provider}"\napi_key="{replacement.KEY}"\n'
                    f'base_url="{endpoint}/v1"\ndefault_model="{name}"\n'
                    for provider, name in zip(routes, (over, within), strict=True))
            if sdk else
            '[providers.review]\ntype="vllm"\ntransport="httpx"\n'
            f'base_url="{endpoint}/v1"\ndefault_model="{over}"\nfallback_context_length=8192\n'
        )
        profile.write_text(
            f'[llmcore]\ndefault_provider="{routes[0]}"\n' + providers +
            f'[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
            '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
        )
        entry = Path(sys.executable).with_name("wairu")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(tmp_path))
        budget = ledger.create(1_000_000, 150)

        def invoke(*args, cut_here=False):
            command = [sys.executable, "-B", "-c", stop_after_stage] if cut_here else [str(entry)]
            return subprocess.run([*command, "--config", str(profile), "council", *args], cwd=tmp_path, env=env,
                                  capture_output=True, text=True, timeout=45)

        arguments = (
            "run", "--question", "Which change?", "--option", "A", "--option", "B", "--min-votes", "2",
            "--seat", f"over={routes[0]}:{over}", "--seat", f"within={routes[1]}:{within}", "--record", "--prompt-ballots",
            "--max-output-tokens", "150" if sdk else "100", "--reasoning-tokens", "50",
            "--budget", budget, "--order", "fixed",
            *(("--guarded-stream",) if streamed else ()), *(("--no-enforce-output-budget",) if not enforce else ()),
        )
        if cut:
            preview = invoke(*arguments, "--preview-roster")
            assert preview.returncode == 0, (preview.stdout, preview.stderr)
            roster = json.loads(preview.stdout)["roster_preview"]
            assert all(seat.get("destination_revision") for seat in roster["seats"])
            arguments += ("--expect-roster", roster["sha256"])
        finished = invoke(*arguments, cut_here=cut)
        if cut:
            assert finished.returncode == 73 and len(script.requests) == 1, (finished.stdout, finished.stderr)
            [held] = ledger.status(budget, attempts=True)["attempts"]
            assert held["state"] == "started" and held["completion_saved"] is True
            with journal.transaction() as db:
                [saved] = db.execute("SELECT reply FROM council_verified_text_replies").fetchall()
            assert "private fixture marker" not in saved["reply"] and json.loads(saved["reply"])["text"] == ballot
            [council] = journal.streams(str(tmp_path), "council")
            finished = invoke("resume", council["id"])
        assert finished.stdout.startswith("{"), (finished.stdout, finished.stderr, script.failures)
        memo = json.loads(finished.stdout)
        assert len(script.requests) == 2 and not script.failures
        for request, route in zip(script.requests, routes, strict=True):
            body = request["body"]
            cap = "max_completion_tokens" if route == "kimi" else "max_tokens"
            assert body[cap] == 150 and body.get("thinking_token_budget") == (None if sdk else 50)
        first, second = memo["seats"]
        assert first.get("completion_recovered", False) is cut
        assert second["status"] == "voted" and second["usage"]["reasoning_tokens"] == 25
        assert first["usage"]["reasoning_tokens"] == 65
        assert first["status"] == ("invalid_ballot" if enforce and not sdk else "voted")
        assert "private fixture marker" not in finished.stdout
        if enforce and not sdk:
            assert first["completion_issue"] == "output_budget_exceeded"
            assert first["output_budget_overrun"] == {"component": "reasoning", "reported_tokens": 65, "limit": 50}
            assert memo["recommendation"] is None
        else:
            assert memo["votes"]["A"] == 2 and "output_budget_overrun" not in first
        balance = ledger.status(budget, attempts=True)
        assert [attempt["state"] for attempt in balance["attempts"]] == ["settled", "settled"]
        assert sum(attempt["receipt"]["usage"]["completion_tokens"] for attempt in balance["attempts"]) == 250
        assert balance["held"] == 0
        if cut:
            with journal.transaction() as db:
                assert db.execute("SELECT count(*) FROM council_verified_text_replies").fetchone()[0] == 0
        spend = memo["spend"]
        assert spend["reasoning_tokens"] == 90 and spend["reasoning_samples"] == 2
        usage = invoke("usage", memo["council_id"], "--attempts")
        assert usage.returncode == 0, (usage.stdout, usage.stderr)
        report = json.loads(usage.stdout)
        assert (report["reasoning_tokens"], report["reasoning_samples"]) == (90, 2)
        assert (report["cached_input_tokens"], report["cached_input_samples"]) == (8, 2)
        assert (report["input_tokens"], report["output_tokens"], report["settled"]) == (40, 250, 290)
        assert report["token_sources"] == {"ledger": 2}
        assert {row["id"]: row["usage"]["reasoning_tokens"] for row in report["attempts"]} == {
            first["spend_attempt"]: 65, second["spend_attempt"]: 25,
        }
        assert [row["usage"]["cached_tokens"] for row in report["attempts"]] == [4, 4]


@pytest.mark.parametrize("streamed", [False, True], ids=["before-settlement", "after-settlement"])
def test_guarded_facilitator_reuses_saved_agenda_without_live_route(tmp_path, streamed):
    import os
    from types import SimpleNamespace

    from wairu.sessions.spending import BudgetLedger

    left, right, moderator = "fixture/left", "fixture/right", "fixture/moderator"
    ballot = json.dumps({"choice": "A", "rationale": "Keep the existing cache.",
                         "strongest_objection": "The cache can go stale.", "verification": "Check expiry."})
    plan = json.dumps({
        "order": ["right", "left"], "reason": "Start with the challenged voter.",
        "challenges": [{"source": "left", "target": "right", "field": "strongest_objection",
                        "question": "How do we detect stale data?"}],
    })
    def answer(body):
        if body["model"] == moderator:
            return plan
        brief = json.loads(body["messages"][-1]["content"])
        if "facilitator_question" in brief:
            with journal.transaction() as db:
                assert db.execute("SELECT count(*) FROM council_verified_text_replies").fetchone()[0] == 0
        return ballot

    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=answer)
    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.spending import BudgetLedger

finish = BudgetLedger.finish
def stop(self, budget, owner, *args, **kwargs):
    if owner.endswith('/facilitator'):
        if __SETTLE__:
            finish(self, budget, owner, *args, **kwargs)
        os._exit(73)
    return finish(self, budget, owner, *args, **kwargs)

BudgetLedger.finish = stop
main()
""".replace("__SETTLE__", repr(streamed))
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        cards = tmp_path / "cards"
        cards.mkdir()
        for provider, model in (("review", left), ("review", right), ("kimi", moderator)):
            (cards / (model.split("/")[1] + ".json")).write_text(json.dumps({
                "provider": provider, "model_id": model, "model_type": "chat",
                "context": {"max_input_tokens": 8192, "max_output_tokens": 150},
                "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
            }))
        profile = tmp_path / "facilitator.toml"
        voter_config = (
            '[llmcore]\ndefault_provider="review"\n[providers.review]\ntype="vllm"\ntransport="httpx"\n'
            f'base_url="{endpoint}/v1"\ndefault_model="{left}"\nfallback_context_length=8192\n'
            f'[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
            '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
        )
        profile.write_text(voter_config + f'[providers.kimi]\napi_key="{replacement.KEY}"\n'
                           f'base_url="{endpoint}/v1"\ndefault_model="{moderator}"\n')
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(tmp_path))
        budget = ledger.create(1_000_000, 150)

        def invoke(*args, stop=False):
            entry = [sys.executable, "-B", "-c", cut] if stop else [str(Path(sys.executable).with_name("wairu"))]
            return subprocess.run([*entry, "--config", str(profile), "council", *args], cwd=tmp_path,
                                  env=env, capture_output=True, text=True, timeout=50)

        args = ("run", "--question", "Which cache policy?", "--option", "A", "--option", "B", "--max-rounds", "2",
                "--seat", f"left=review:{left}", "--seat", f"right=review:{right}", "--facilitator", f"kimi:{moderator}",
                "--order", "facilitator", "--min-votes", "2", "--record", "--prompt-ballots", "--budget", budget,
                "--max-output-tokens", "150", *(("--guarded-stream",) if streamed else ()))
        preview = invoke(*args, "--preview-roster")
        assert preview.returncode == 0, (preview.stdout, preview.stderr)
        roster = json.loads(preview.stdout)["roster_preview"]
        running = invoke(*args, "--expect-roster", roster["sha256"], stop=True)
        assert running.returncode == 73, (running.stdout, running.stderr, script.failures)
        assert [row["body"]["model"] for row in script.requests] == [left, right, moderator]
        [council] = journal.streams(str(tmp_path), "council")
        [charge] = [row for row in ledger.status(budget, attempts=True)["attempts"]
                    if row["owner"].endswith("/facilitator")]
        assert charge["state"] == ("settled" if streamed else "started")
        assert charge.get("completion_saved") is True
        status = invoke("show", council["id"])
        assert status.returncode == 0, status.stderr
        [pending] = json.loads(status.stdout)["unconfirmed"]
        assert pending["role"] == "facilitator" and pending["completion_saved"] is True

        profile.write_text(voter_config)
        if not streamed:
            with journal.transaction(write=True) as db:
                [original] = db.execute(
                    "SELECT reply FROM council_verified_text_replies WHERE attempt=?", (charge["id"],),
                ).fetchone()
                db.execute("UPDATE council_verified_text_replies SET reply=json_set(reply,'$.text','changed') "
                           "WHERE attempt=?", (charge["id"],))
            denied = invoke("resume", council["id"])
            diagnostic = " ".join(denied.stderr.replace("│", " ").split())
            assert denied.returncode == 2 and "matches its spending attempt" in diagnostic, denied.stderr
            assert len(script.requests) == 3 and ledger.status(budget)["settled"] == 50
            with journal.transaction(write=True) as db:
                db.execute("UPDATE council_verified_text_replies SET reply=? WHERE attempt=?", (original, charge["id"]))
        finished = invoke("resume", council["id"])
        assert finished.returncode == 0 and not script.failures, (finished.stdout, finished.stderr, script.failures)
        memo = json.loads(finished.stdout)
        agenda = memo["rounds"][1]["facilitation"]
        assert agenda["status"] == "published" and agenda["completion_recovered"] is True
        assert agenda["spend_attempt"] == charge["id"]
        assert agenda["voting_order"]["seats"] == ["right", "left"]
        [challenge] = agenda["challenges"]
        assert challenge["source_text"] == "The cache can go stale."
        assert [row["body"]["model"] for row in script.requests] == [left, right, moderator, right, left]
        brief = json.loads(script.requests[-2]["body"]["messages"][-1]["content"])
        assert brief["facilitator_question"] == challenge
        balance = ledger.status(budget, attempts=True)
        assert balance["held"] == 0 and balance["settled"] == 125
        assert len(balance["attempts"]) == 5 and all(row["state"] == "settled" for row in balance["attempts"])
        with journal.transaction() as db:
            assert db.execute("SELECT count(*) FROM council_verified_text_replies").fetchone()[0] == 0


@pytest.mark.parametrize(("admit_common", "prepared_only"), [
    (True, False), (False, False), (True, True),
], ids=["wire-substitution", "empty-grant", "prepared-substitution"])
def test_installed_council_inspects_passages_without_retaining_bodies(tmp_path, admit_common, prepared_only):
    from llmcore.routing.context_manifest import AttemptContextPolicy

    pytest.importorskip("anthropic")
    pytest.importorskip("semantiscan.indexing.passages")
    prepared_supported = hasattr(AttemptContextPolicy, "prepared_query_observer")
    if prepared_only and not prepared_supported:
        pytest.skip("Requires llmcore prepared query inspection")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    common = ("common-first.md", "common-second.md", "common-third.md") if admit_common else ()
    if prepared_only:
        common += ("common-duplicate.md",)
    private = "private-note.md"
    for ordinal, filename in enumerate((*common, private), 1):
        (workspace / filename).write_text(f"fixture-scope-text-{ordinal}\n")
    trace_path = tmp_path / "council.jsonl"
    script = CouncilScript()
    with replacement.serve(script, messages=buffered_completion, responses=responses_completion) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(
            ANTHROPIC_API_KEY=replacement.KEY, OPENAI_API_KEY=replacement.KEY,
            TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"),
        )
        for git_args in (("init", "-q"), ("add", "--", *common, private), ("commit", "-qm", "Council sources")):
            subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", *git_args],
                           cwd=workspace, env=env, check=True, capture_output=True, timeout=20)
        profile = tmp_path / "wairu.toml"
        profile.write_text(
            f'[llmcore]\ndefault_provider="openai"\ndefault_model="{GPT}"\n'
            f'[providers.openai]\nbase_url="{endpoint}/v1"\ndefault_model="{GPT}"\n'
            'responses_api="always"\ntransport="httpx"\n'
            f'[providers.anthropic]\nbase_url="{endpoint}"\ndefault_model="{CLAUDE}"\n'
            'backend="httpx"\ncapability_lookup=false\n'
            '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
        )
        args = [
            "--config", str(profile), "council", "run", "--question", "Fixture council question?",
            "--option", "A", "--option", "B", "--seat", f"claude=anthropic/{CLAUDE}",
            "--seat", f"reviewer=openai/{GPT}", "--facilitator", f"anthropic/{CLAUDE}", "--max-rounds", "2",
            "--max-output-tokens", "1200",
            "--trace-file", str(trace_path), "--trace-context",
        ]
        if not prepared_only:
            args.append("--trace-http")
        for seat, files in (("claude", common), ("reviewer", (*common, private))):
            for filename in files:
                args.extend(("--cite", f"{seat}={filename}:1-1"))
        program = _PREPARATION_EDIT if prepared_only else _ADAPTER_EDIT
        result = subprocess.run([sys.executable, "-B", "-c", program, *args], cwd=workspace, env=env,
                                capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, (result.stdout, result.stderr)
        memo = json.loads(result.stdout)
        assert not script.failures and memo["recommendation"] == "A", (
            script.failures, [(record["seat"], record["status"], record.get("error_type")) for record in memo["seats"]],
        )

    assert not script.failures and len(script.requests) == 5
    assert sorted(request["path"] for request in script.requests) == ["/v1/messages"] * 3 + ["/v1/responses"] * 2
    [facilitator_brief] = [brief for _, brief in script.received if "source_round" in brief]
    if prepared_only:
        assert len(facilitator_brief["source_passages"]) == 5
        assert facilitator_brief["source_passages"][-1]["text"] == "injected-at-preparation"
    else:
        assert len(facilitator_brief["source_passages"]) == (3 if admit_common else 1)
        assert facilitator_brief["source_passages"][-1]["text"] == "injected-on-wire"
    if admit_common and not prepared_only:
        assert facilitator_brief["source_passages"][0]["text"] == "edited-at-serialization"

    isolated = tmp_path / "offline"
    isolated.mkdir()

    def inspect(*arguments, cwd=isolated):
        result = subprocess.run([str(entry), "trace", *arguments], cwd=cwd, env=env,
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, (result.stdout, result.stderr)
        return json.loads(result.stdout)

    report = inspect_trace(trace_path, include_context=True)
    journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
    (workspace / private).write_text("The current checkout diverged from the admitted source.\n")
    assert report["closed"] and len(report["provider_attempts"]) == 5
    prior = [{"seat": 1, "state": "included"}, {"seat": 2, "state": "withheld"}]
    for attempt in report["provider_attempts"]:
        inputs = inspect("inputs", str(trace_path), attempt["provider_attempt"])
        facilitator = attempt["participant"] == "facilitator"
        followup = not facilitator and attempt["round"] == 2
        count = len(common) + int(not facilitator and attempt["seat"] == 2)
        assert "local_sources" not in inputs
        assert inputs["basis"]["passage_count"] == count
        if facilitator:
            assert inputs["basis"]["ballots"] == prior
            if prepared_supported:
                rows = ([{"status": "ambiguous"}, {"status": "absent"}] if prepared_only else
                        [{"status": "matched", "position": 1}, {"status": "matched", "position": 2}])
                assert inputs["adapter_ballots"] == {
                    "state": "observed", "prepared_count": 2, "unadmitted_count": 0, "positions": [],
                    "ballots": [{**admission, **row} for admission, row in zip(prior, rows, strict=True)],
                }
        elif followup:
            expected_prior = prior if attempt["seat"] == 1 else [prior[0], {**prior[1], "state": "included"}]
            admission = inputs[VOTER_PRIOR_BALLOTS]
            assert admission["source_round"] == 1 and admission["ballot_count"] == 2
            assert admission["source_seal_sequence"] < inputs["basis"]["seat_started_sequence"]
            assert admission["ballots"] == expected_prior
            if prepared_supported:
                assert inputs["adapter_ballots"]["ballots"] == [
                    {**row, "status": "matched", "position": pos} for pos, row in enumerate(expected_prior, 1)
                ]
            local = inspect_local_council_inputs(report, attempt["provider_attempt"], journal=journal, workspace=workspace)
            assert local[VOTER_PRIOR_BALLOTS] == admission
        else:
            assert VOTER_PRIOR_BALLOTS not in inputs
            assert "adapter_ballots" not in inputs and "wire_ballots" not in inputs
        if prepared_only and facilitator:
            assert inputs["adapter_slots"]["query"]["status"] == "changed"
            assert inputs["adapter_passages"] == {
                "state": "observed", "prepared_count": 5, "unadmitted_count": 1, "positions": [5],
                "passages": [{"status": "matched", "position": 2}, {"status": "changed", "position": 1},
                             {"status": "absent"}, {"status": "ambiguous"}],
            }
        else:
            assert inputs["adapter_slots"]["query"]["status"] == "matched"
            if prepared_supported:
                assert inputs["adapter_passages"] == {
                    "state": "observed", "prepared_count": count, "unadmitted_count": 0, "positions": [],
                    "passages": [{"status": "matched", "position": pos} for pos in range(1, count + 1)],
                }
            else:
                assert "adapter_passages" not in inputs
        if prepared_only:
            assert "wire_exchanges" not in inputs and "wire_ballots" not in inputs
            continue
        endpoint = "messages" if attempt["provider"] == "anthropic" else "responses"
        [exchange] = attempt["http"]["exchanges"]
        assert exchange["request"]["endpoint"] == endpoint
        [wire] = inputs["wire_exchanges"]
        assert wire["state"] == "observed"
        if facilitator:
            assert inputs["wire_ballots"] == [{
                "exchange": 1, "state": "observed", "wire_count": 3, "unadmitted_count": 1, "positions": [3],
                "ballots": [
                    {**prior[0], "status": "matched", "position": 2},
                    {**prior[1], "status": "changed", "position": 1},
                ],
            }]
            count = 3 if admit_common else 1
            assert inputs["basis"]["passage_count"] == len(common) and wire["wire_count"] == count
            expected_passages = [
                {"status": "matched", "position": 2}, {"status": "changed", "position": 1}, {"status": "absent"},
            ] if admit_common else []
            assert wire["passages"] == expected_passages
            assert wire["grant_scope"] == {"wire_count": count, "unadmitted_count": 1, "positions": [count]}
            local = inspect("inputs", str(trace_path), attempt["provider_attempt"], "--sources", cwd=workspace)
            assert local["local_sources"]["participant"] == "Facilitator"
            assert [grant["source"] for grant in local["local_sources"]["grants"]] == list(common)
            assert local["wire_exchanges"] == inputs["wire_exchanges"]
            assert local["wire_ballots"] == inputs["wire_ballots"]
        else:
            count = len(common) + int(attempt["seat"] == 2)
            assert inputs["basis"]["passage_count"] == wire["wire_count"] == count
            assert wire["passages"] == [{"status": "matched", "position": pos} for pos in range(1, count + 1)]
            assert wire["grant_scope"] == {"wire_count": count, "unadmitted_count": 0, "positions": []}
            if followup:
                [ballot_delivery] = inputs["wire_ballots"]
                assert ballot_delivery["unadmitted_count"] == 0
                assert ballot_delivery["ballots"] == [
                    {**row, "status": "changed" if row["state"] == "withheld" else "matched", "position": pos}
                    for pos, row in enumerate(expected_prior, 1)
                ]
            local = inspect_local_council_inputs(report, attempt["provider_attempt"], journal=journal, workspace=workspace)
            expected = (*common, private) if attempt["seat"] == 2 else common
            assert [grant["source"] for grant in local["local_sources"]["grants"]] == list(expected)

    voter = next(attempt for attempt in report["provider_attempts"] if attempt.get("seat") == 2)
    selector = voter["provider_attempt"]
    with pytest.raises(ValueError, match="unavailable in this workspace"):
        inspect_local_council_inputs(report, selector, journal=journal, workspace=isolated)
    altered = deepcopy(report)
    altered_voter = next(row for row in altered["provider_attempts"] if row["provider_attempt"] == selector)
    altered_voter["council_input_basis"]["passages"][0]["end"] += 1
    with pytest.raises(ValueError, match="differs from the recorded seat grants"):
        inspect_local_council_inputs(altered, selector, journal=journal, workspace=workspace)

    altered = deepcopy(report)
    altered_facilitator = next(row for row in altered["provider_attempts"] if row["participant"] == "facilitator")
    altered_facilitator["facilitator_input_basis"]["ballots"][1]["state"] = "no_ballot"
    with pytest.raises(ValueError, match="coverage differs from the recorded facilitator admission"):
        inspect_local_council_inputs(altered, altered_facilitator["provider_attempt"], journal=journal, workspace=workspace)

    altered = deepcopy(report)
    altered_voter = next(row for row in altered["provider_attempts"] if row["round"] == 2 and row.get("seat") == 1)
    altered_voter[VOTER_PRIOR_BALLOTS]["ballots"][1]["state"] = "included"
    with pytest.raises(ValueError, match="coverage differs from the recorded voter admission"):
        inspect_local_council_inputs(altered, altered_voter["provider_attempt"], journal=journal, workspace=workspace)

    ordinary = json.dumps(inspect_trace(trace_path))
    private_ballots = (
        "council_prepared_ballots", "council_wire_ballots", VOTER_PRIOR_BALLOTS,
        "council_prepared_voter_ballots", "council_wire_voter_ballots",
    )
    assert all(field not in ordinary for field in private_ballots)

    if admit_common and not prepared_only:
        pytest.importorskip("avui")
        from tests.unit.test_avui_app import run_terminal_case

        host = """import asyncio
from wairu.tui.avui_app import WairuAvui

class Session:
    def attach_ui(self, ui):
        self.ui = ui

    def get_transcript(self):
        return []

asyncio.run(WairuAvui(Session()).run())
"""
        run_terminal_case([sys.executable, "-B", "-c", host], {**env, "TERM": "xterm-256color"}, [
            (b"Enter sends", f"/trace browse {shlex.quote(str(trace_path))}\r".encode()),
            (b"F4 local sources", b"\x1bOS"),
            (b"common-first.md", b"\x1b"),
            (b"Enter sends", b"/quit\r"),
        ], cwd=workspace, dimensions=(38, 132), line_input=False)

    portable = isolated / "portable.json"
    inspect("export", str(trace_path), "--output", str(portable))
    trace_text, shareable_text = trace_path.read_text(), portable.read_text()
    for value in (*common, private, "Fixture council question?", "fixture-scope-text-", "edited-at-serialization",
                  "outside-grant", "outside-brief.md", "injected-on-wire", "edited-at-preparation",
                  "injected-at-preparation", "outside-ballot-seat", "inserted-into-withheld-ballot",
                  "The fixture evidence supports this choice.", replacement.KEY):
        assert value not in trace_text and value not in shareable_text
    assert all(field not in shareable_text for field in (
        "council_prepared_passages", "council_wire_passages", "council_wire_grant_scope",
        *private_ballots, '"endpoint"',
    ))
    assert "http_bodies" not in report
    assert len(script.requests) == 5
