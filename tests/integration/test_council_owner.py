"""Kill a council CLI at durable boundaries and recover it from a different process."""

import asyncio
import hashlib
import json
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from wairu.cli.commands import print_cmd
from wairu.cli.main import app
from wairu.sessions.journal import JournalWriter


def install_provider(directory, stop="", *, offline=False):
    """The append-only transport log survives deliberate process death."""

    async def pause():
        (directory / "paused").touch()
        await asyncio.Event().wait()

    class Client:
        async def chat(self, message, *, target, spend_guard=None):
            raise AssertionError("council must request usage")

        def preview_chat_target(self, target, **kwargs):
            route, instance = target.split("#")
            provider, model = route.split(":")
            return SimpleNamespace(provider=provider, model=model, instance=instance)

        async def chat_with_usage(self, message, *, target, spend_guard=None, request_schedule=None, **kwargs):
            assert spend_guard is None, "guarded process cut must precede provider admission"
            route = self.preview_chat_target(target)
            slot = request_schedule.slot(route.instance, route.model) if request_schedule is not None else nullcontext()
            async with slot:
                return await self.reply(message, route, **kwargs)

        async def reply(self, message, route, **kwargs):
            brief = json.loads(message)
            role = "moderator" if "source_round" in brief else route.model
            with (directory / "calls").open("a") as log:
                log.write(
                    json.dumps([role, brief["question"], kwargs["system_message"], message]) + "\n"
                )
            if stop == "first-both":
                if len(sent(directory)) == 2:
                    await pause()
                await asyncio.Event().wait()
            if stop == f"first-{role}" or (stop == role and "previous_round" in brief):
                await pause()
            reply = (
                {
                    "challenges": [
                        {
                            "target": "lead",
                            "source": "reviewer",
                            "question": "Can we revert?",
                            "field": "strongest_objection",
                        }
                    ]
                }
                if role == "moderator"
                else {
                    "choice": "A",
                    "rationale": "Good.",
                    "strongest_objection": "Risk.",
                    "verification": "Test.",
                }
            )
            if role == "moderator" and "Add two fields" in kwargs["system_message"]:
                reply.update(order=[r["seat"] for r in reversed(brief["previous_round"])], reason="Lead with dissent.")
            return json.dumps(reply), SimpleNamespace(
                provider=route.provider,
                configured_instance=route.instance,
                model=route.model,
                reported_model=route.model,
                prompt_tokens=3,
                completion_tokens=2,
                total_tokens=5,
            )

        async def close(self):
            pass

    async def create(*args):
        assert not offline, "offline recovery attempted to open a provider"
        return Client()

    return create, pause


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(print_cmd, "_create_llmcore", install_provider(tmp_path)[0])
    return tmp_path


def invoke(args, *, error=None, exit_code=0):
    result = CliRunner().invoke(app, args)
    if error:
        assert result.exit_code != 0 and error in result.output, (result.output, result.exception)
        return
    assert result.exit_code == exit_code, (result.output, result.exception)
    return json.loads(result.stdout)


@pytest.mark.parametrize("control", ["disabled", "stable", "stability-seal", "stability-votes"],
                         ids=["ceiling", "early-stop", "after-terminal-seal", "before-terminal-seal"])
def test_automatic_council_stops_on_matching_sealed_rounds(workspace, monkeypatch, control):
    from wairu.sessions.journal import default_journal

    profile = workspace / "stability.toml"
    profile.write_text("[wairu.council]\nstop_after_stable_rounds = 3\n")
    config = ["--config", str(profile)]
    command = [
        *config, "council", "run", "--question", "Ship?", "--option", "A", "--option", "B",
        "--seat", "lead=alpha/one", "--seat", "reviewer=beta/two", "--max-rounds", "5",
    ]
    if control == "disabled":
        memo = invoke([*command, "--stop-after-stable-rounds", "0", "--record"])
        assert len(memo["rounds"]) == 5 and len(sent(workspace)) == 10 and "stop_reason" not in memo
        return
    if control.startswith("stability-"):
        with stopped_command(workspace, command, control):
            assert len(sent(workspace)) == 6
        journal = default_journal()
        [stream] = journal.streams(str(workspace), "council")
        profile.write_text("[wairu.council]\nstop_after_stable_rounds = 0\n")
        monkeypatch.setattr(print_cmd, "_create_llmcore", install_provider(workspace, offline=True)[0])
        memo = invoke([*config, "council", "resume", stream["id"]])
    else:
        memo = invoke(command)
    assert memo["status"] == "advisory" and memo["recommendation"] == "A"
    assert memo["stop_reason"] == "stable_round_evidence" and memo["round_stability"]["round_count"] == 3
    assert memo["generation_policy"]["stop_after_stable_rounds"] == 3
    assert len(memo["rounds"]) == 3 and len(sent(workspace)) == 6
    snapshot = invoke(["council", "watch", memo["council_id"], "--once", "--json"])
    assert snapshot["stop_reason"] == memo["stop_reason"] and snapshot["round_stability"] == memo["round_stability"]
    export = invoke(["council", "memo", memo["council_id"], "--format", "json", "--shareable"])
    assert export["stop_reason"] == memo["stop_reason"] and export["round_stability"] == {"round_count": 3}


def open_args(*, owner_review=True):
    seats = [
        "council",
        "run",
        "--question",
        "Ship?",
        "--option",
        "A",
        "--option",
        "B",
        "--seat",
        "lead=alpha/one",
        "--seat",
        "reviewer=beta/two",
    ]
    if not owner_review:
        return [*seats, "--record"]
    return [
        *seats,
        "--facilitator",
        "beta/mod",
        "--max-rounds",
        "2",
        "--review-between-rounds",
    ]


def open_council(trace_file=None):
    first = invoke([*open_args(), *(["--trace-file", str(trace_file)] if trace_file else [])])
    command = [
        "council",
        "review",
        first["council_id"],
        "pass",
        "--seal",
        str(first["boundary"]["seal_seq"]),
        "--revision",
        "1",
        "--operation",
        "owner-pass",
    ]
    return first, command


@contextmanager
def stopped_command(directory, command, boundary, *, configured_client=False, ready=None):
    marker = directory / "paused"
    marker.unlink(missing_ok=True)
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()),
         *(["--configured-client"] if configured_client else []), boundary, *command],
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 25
        while not (ready() if ready is not None else marker.exists()):
            if proc.poll() is not None:
                pytest.fail(proc.stdout.read().decode())
            assert time.monotonic() < deadline, boundary
            time.sleep(0.02)
        yield
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        proc.stdout.close()


def sent(directory):
    return [json.loads(line)[0] for line in (directory / "calls").read_text().splitlines()]


@pytest.mark.parametrize("cut", ["council.opened", "first-fallback", "seat.returned"])
def test_retry_ballots_recovers_the_successor_without_redispatching_the_peer(workspace, monkeypatch, cut):
    create, _ = install_provider(workspace)

    async def invalid_first(*args):
        client = await create(*args)
        reply = client.reply

        async def with_bad_ballot(message, route, **options):
            text, usage = await reply(message, route, **options)
            if route.model == "one":
                usage.finish_reason = "length"
                return "unfinished", usage
            return text, usage

        client.reply = with_bad_ballot
        return client

    monkeypatch.setattr(print_cmd, "_create_llmcore", invalid_first)
    original = invoke([
        "council", "run", "--question", "Ship?", "--option", "A", "--option", "B", "--record", "--min-votes", "2",
        "--seat", "lead=alpha:one", "--seat", "reviewer=beta:two", "--prompt-ballots", "--require-recommendation",
        "--prior-output-feedback",
    ], exit_code=1)
    retry = ["council", "retry-ballots", original["council_id"], "--replace", "lead=alpha:fallback",
             "--require-recommendation"]
    preview = invoke([*retry, "--preview"])
    child = preview["council_id"]
    hint = preview["ballot_retry"]["feedback"]["lead"]["previous_output_feedback"]
    assert hint["issue"] == "output_limit"
    with stopped_command(workspace, retry, cut):
        pass
    show = invoke(["council", "show", child])
    assert show["status"] == "incomplete"
    if cut == "seat.returned":
        monkeypatch.setattr(print_cmd, "_create_llmcore", install_provider(workspace, offline=True)[0])
    else:
        monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    resume = ["council", "resume", child, "--require-recommendation"]
    if cut == "first-fallback":
        [pending] = show["unconfirmed"]
        invoke(resume, error="unconfirmed outcome")
        resume.extend(["--retry-unknown-at", str(show["through_seq"]), "--retry-request", str(pending["started_seq"])])
    result = invoke(resume)
    assert result["recommendation"] == "A"
    assert result["seats"][0]["previous_output_feedback"] == hint
    assert result["seats"][0]["feedback_source"] == {"council_id": original["council_id"],
                                                       "seal_seq": preview["ballot_retry"]["seal_seq"]}
    assert result["seats"][1]["carried_from"]["council_id"] == original["council_id"]
    assert sent(workspace).count("two") == 1
    assert sent(workspace).count("fallback") == (2 if cut == "first-fallback" else 1)
    requests = [json.loads(line) for line in (workspace / "calls").read_text().splitlines()]
    assert all(json.loads(row[3])["previous_output_feedback"] == hint for row in requests if row[0] == "fallback")
    assert invoke(retry) == result


@pytest.mark.parametrize("interrupted_sibling", [False, True], ids=["settled-sibling", "uncertain-sibling"])
def test_successor_requeues_only_proved_unsent_council_requests(workspace, interrupted_sibling):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_scheduling import RouteScheduler

    journal = default_journal()
    root = str(workspace)
    scheduler = RouteScheduler(journal, root)
    scheduler.set_route_limit("alpha", "one", 1)
    holder = JournalWriter(journal, root, "occupier", "swarm")
    args = ["council", "run", "--question", "Is the patch ready?", "--option", "A", "--option", "B",
            "--seat", "lead=alpha/one", "--seat", "reviewer=beta/two", "--max-rounds", "2",
            "--review-between-rounds"]

    def ready():
        councils = journal.streams(root, "council")
        if not councils:
            return False
        with journal.transaction() as db:
            waiting = db.execute("SELECT 1 FROM swarm_slots WHERE batch=? AND provider='alpha' AND state='queued'",
                                 (councils[0]["id"],)).fetchone()
        if not waiting:
            return False
        if interrupted_sibling:
            return (workspace / "paused").exists()
        return any(event["kind"] == "seat.returned" for event in journal.replay(root, "council", councils[0]["id"]))

    with holder.claim():
        scheduler.start_generation(holder.id, 1)
        occupant = scheduler.bind(holder.id, 1, 1, time.time() + 60)
        assert scheduler.poll("hold", occupant, "alpha", "one") == 0
        with stopped_command(workspace, args, "first-two" if interrupted_sibling else "", ready=ready):
            [stream] = journal.streams(root, "council")
            before = invoke(["council", "show", stream["id"]])
            assert any(item["seat"] == "lead" for item in before["unconfirmed"])
            assert sent(workspace) == ["two"]
        scheduler.finish("hold", "completed")

    council = stream["id"]
    resume = ["council", "resume", council]
    if interrupted_sibling:
        invoke(resume, error="unconfirmed outcome")
        assert sent(workspace) == ["two"]
        after = invoke(["council", "show", council])
        assert [row["seat"] for row in after["unconfirmed"]] == ["reviewer"]
        watch = invoke(["council", "watch", council, "--once", "--json"])
        assert [seat["state"] for seat in watch["seats"]] == ["never_dispatched", "unconfirmed"]
        resume.extend(["--retry-unknown-at", str(after["through_seq"])])
    else:
        with stopped_command(workspace, resume, "owner.queue_recovered"):
            assert sent(workspace) == ["two"]
    result = invoke(resume)
    assert all(seat["status"] == "voted" for seat in result["seats"])
    calls = sent(workspace)
    assert calls.count("one") == 1 and calls.count("two") == (2 if interrupted_sibling else 1)
    events = list(journal.replay(root, "council", council))
    [proof] = [row for row in events if row["kind"] == "owner.queue_recovered"]
    [lead] = [row for row in before["unconfirmed"] if row["seat"] == "lead"]
    assert proof["body"]["requests"] == [lead]
    timeline = invoke(["council", "timeline", council])
    [recovery] = [row for row in timeline["events"] if row["kind"] == "owner.queue_recovered"]
    assert recovery["recovered_starts"] == [lead["started_seq"]]
    [retried] = [row for row in timeline["events"] if row["kind"] == "seat.started"
                 and row.get("queue_recovery_sequence") == proof["seq"] and row.get("attempt") == 2]
    assert retried["prior_start_sequence"] == lead["started_seq"]


@pytest.mark.parametrize("cut", [False, True], ids=["fresh-authorization", "saved-authorization"])
def test_selective_retry_recovers_one_unconfirmed_seat_after_receipt_cut(workspace, monkeypatch, cut):
    from wairu.cli.commands.council import format_memo
    from wairu.credentials import ProviderStartupError

    with stopped_command(workspace, open_args(), "first-both"):
        [record] = invoke(["council", "list"])
    identifier = record["id"]
    show = ["council", "show", identifier]
    resume = ["council", "resume", identifier]
    state = invoke(show)
    requests = {item["seat"]: item for item in state["unconfirmed"]}
    assert set(requests) == {"lead", "reviewer"}
    selected = requests["reviewer"]["started_seq"]
    assert f"request #{selected}" in format_memo(state)
    authorize = ["--retry-unknown-at", str(state["through_seq"])]
    selection = ["--retry-request", str(selected)]
    invoke([*resume, *selection], error="requires --retry-unknown-at")
    invoke([*resume, *authorize, "--retry-request", "1"], error="not unconfirmed")
    if cut:
        with stopped_command(workspace, [*resume, *authorize, *selection], "owner.retry_authorized"):
            after_receipt = invoke(show)
            assert after_receipt["unconfirmed"] == [requests["lead"]]
            assert sorted(sent(workspace)) == ["one", "two"]
            assert " ".join(authorize + selection) in format_memo(after_receipt)
        invoke([*resume, *authorize], error="Retry selection changed")

    create = install_provider(workspace)[0]

    async def only_selected_provider(config, provider, model, *args, **kwargs):
        if provider != "beta":
            raise ProviderStartupError(f"Provider {provider} is unavailable")
        client = await create(config, provider, model, *args, **kwargs)
        original_preview = client.preview_chat_target

        def preview(target, **options):
            route = original_preview(target, **options)
            assert route.model == "two", f"Unrelated route {route.model} was checked"
            return route

        client.preview_chat_target = preview
        return client

    with monkeypatch.context() as patch:
        patch.setattr(print_cmd, "_create_llmcore", only_selected_provider)
        recovered = invoke([*resume, *authorize, *selection], exit_code=1)
    assert recovered["status"] == "incomplete"
    assert recovered["unconfirmed"] == [requests["lead"]]
    assert sorted(sent(workspace)) == ["one", "two", "two"]
    answers = [json.loads(line) for line in (workspace / "calls").read_text().splitlines()]
    original, replacement = [row[-1] for row in answers if row[0] == "two"]
    assert original == replacement
    invoke([*resume, *authorize, *selection], error="Stale retry cursor")
    invoke(resume, error="unconfirmed")
    final = invoke([*resume, "--retry-unknown-at", str(recovered["through_seq"])])
    assert final["status"] == "awaiting_owner"
    assert [(row["seat"], row["attempt"]) for row in final["seats"]] == [("lead", 2), ("reviewer", 2)]
    assert sorted(sent(workspace)) == ["one", "one", "two", "two"]


def test_selective_retry_does_not_start_the_next_ordered_seat(workspace):
    with stopped_command(workspace, [*open_args(), "--order", "fixed"], "first-one"):
        [record] = invoke(["council", "list"])
    identifier = record["id"]
    state = invoke(["council", "show", identifier])
    [request] = state["unconfirmed"]
    assert request["seat"] == "lead"
    resume = ["council", "resume", identifier]
    recovered = invoke([
        *resume, "--retry-unknown-at", str(state["through_seq"]), "--retry-request", str(request["started_seq"]),
    ], exit_code=1)
    assert recovered["status"] == "incomplete" and not recovered["unconfirmed"]
    assert sent(workspace) == ["one", "one"]
    assert invoke(resume)["status"] == "awaiting_owner"
    assert sent(workspace) == ["one", "one", "two"]


def test_selective_facilitator_retry_defers_unavailable_round_voters(workspace, monkeypatch):
    from wairu.credentials import ProviderStartupError

    first, advance = open_council()
    identifier = first["council_id"]
    with stopped_command(workspace, advance, "moderator"):
        pass
    before = invoke(["council", "show", identifier])
    [pending] = before["unconfirmed"]
    assert pending["role"] == "facilitator"
    resume = ["council", "resume", identifier]
    create = install_provider(workspace)[0]

    async def moderator_only(config, provider, model, *args, **kwargs):
        if (provider, model) != ("beta", "mod"):
            raise ProviderStartupError(f"Provider {provider} is unavailable for {model}")
        client = await create(config, provider, model, *args, **kwargs)
        original_preview = client.preview_chat_target

        def preview(target, **options):
            route = original_preview(target, **options)
            assert route.model == "mod", f"Unrelated route {route.model} was checked"
            return route

        client.preview_chat_target = preview
        return client

    with monkeypatch.context() as patch:
        patch.setattr(print_cmd, "_create_llmcore", moderator_only)
        after = invoke([
            *resume, "--retry-unknown-at", str(before["through_seq"]),
            "--retry-request", str(pending["started_seq"]),
        ], exit_code=1)
    assert after["status"] == "incomplete" and not after["unconfirmed"]
    assert sent(workspace)[2:] == ["moderator", "moderator"]
    assert after["events"][-1]["kind"] == "facilitator.returned"
    assert after["events"][-1]["body"]["attempt"] == 2
    memo = invoke(resume)
    assert memo["rounds"][0]["seats"] == first["seats"]
    assert sorted(sent(workspace)[4:]) == ["one", "two"]


@pytest.mark.parametrize("cut", ["facilitator.returned", "one"])
@pytest.mark.parametrize("budget", [0, 6])
def test_facilitator_order_recovery_reuses_the_saved_sequence(workspace, cut, budget):
    from wairu.sessions.journal import contract_digest

    opening = workspace / "order-opening.jsonl"
    args = [*open_args()[:-1], "--order", "facilitator", "--knowledge", "latest", "--record",
            "--peer-ballot-field-bytes", "2", "--facilitator-ballot-field-bytes", "2",
            "--shared-ballot-budget-bytes", str(budget),
            "--trace-file", str(opening)]
    with stopped_command(workspace, args, cut):
        assert sent(workspace) == (["one", "two", "moderator"] if cut == "facilitator.returned"
                                   else ["one", "two", "moderator", "two", "one"])
    [row] = invoke(["council", "list"])
    saved = invoke(["council", "show", row["id"]])
    assert [slot["seat"] for slot in saved["unconfirmed"]] == (["lead"] if cut == "one" else [])
    profile = workspace / "override.toml"
    profile.write_text(
        "[wairu.council]\npeer_ballot_field_bytes = 0\nfacilitator_ballot_field_bytes = 0\nshared_ballot_budget_bytes = 8192\n"
    )
    resume = ["--config", str(profile), "council", "resume", row["id"]]
    if cut == "one":
        invoke(resume, error="unconfirmed")
        resume.extend(["--retry-unknown-at", str(saved["through_seq"])])
    continuation = workspace / "order-continuation.jsonl"
    memo = invoke([*resume, "--trace-file", str(continuation)])
    assert sent(workspace) == ["one", "two", "moderator", "two", "one", *(["one"] if cut == "one" else [])]
    assert memo["voting_order"] == {"seats": ["reviewer", "lead"], "source": "facilitator", "reason": "Lead with dissent."}
    assert [seat["seat"] for seat in memo["seats"]] == ["lead", "reviewer"]
    assert memo["generation_policy"]["shared_ballot_budget_bytes"] == budget
    briefs = [json.loads(line)[-1] for line in (workspace / "calls").read_text().splitlines()]
    moderator_ballots = json.loads(briefs[2])["previous_round"]
    excerpt = "R" if budget else "Ri"
    omitted = len("Risk.") - len(excerpt)
    assert [ballot["ballot"]["strongest_objection"] for ballot in moderator_ballots] == [excerpt, excerpt]
    assert moderator_ballots[1]["omitted_narrative_bytes"]["strongest_objection"] == omitted
    assert json.loads(briefs[3])["earlier_ballots"] == []
    assert [row["seat"] for row in json.loads(briefs[-1])["earlier_ballots"]] == ["reviewer"]
    lead = json.loads(briefs[-1])
    assert lead["earlier_ballots"][0]["ballot"]["rationale"] == ("" if budget else "Go")
    challenge = lead["facilitator_question"]
    assert challenge["source_text"] == excerpt and challenge["source_omitted_bytes"] == omitted
    original = memo["rounds"][0]["seats"][1]
    assert original["ballot"]["strongest_objection"] == "Risk."
    assert challenge["source_sha256"] == contract_digest({"round": 1, **{
        key: original[key] for key in ("seat", "status", "ballot")
    }})
    if cut == "one":
        assert briefs[-1] == briefs[-2]
    timeline = invoke(["trace", "timeline", str(opening), str(continuation)])
    [order] = [row for row in timeline["events"] if row["kind"] == "facilitator.returned"]
    assert order["voting_order"] == [2, 1] and order["voting_order_source"] == "facilitator"
    assert "Lead with dissent." not in json.dumps(timeline)
    starts = [row for row in timeline["events"] if row["kind"] == "seat.started" and row["round"] == 2]
    assert [start["ordinal"] for start in starts] == [2, 1, *([1] if cut == "one" else [])]
    assert all(start["voting_order_sequence"] == order["sequence"] for start in starts)
    assert starts[-1]["peer_ballots"] == [{"ordinal": 2, "return_sequence": starts[0]["return_sequence"], "state": "included"}]
    assert invoke(["council", "resume", row["id"]]) == memo


@pytest.mark.parametrize("latest", [False, True], ids=["previous-round", "latest"])
def test_fixed_council_kill_keeps_settled_voter_and_queues_later_seats(workspace, latest):
    args = [*open_args()[:-1], "--seat", "last=beta/three", "--order", "fixed", "--record",
            *(["--knowledge", "latest"] if latest else [])]
    with stopped_command(workspace, args, "first-two"):
        assert sent(workspace) == ["one", "two"]
    [row] = invoke(["council", "list"])
    identifier = row["id"]
    partial = invoke(["council", "show", identifier])
    assert partial["status"] == "incomplete" and partial["order"] == "fixed"
    assert [slot["seat"] for slot in partial["unconfirmed"]] == ["reviewer"]
    resume = ["council", "resume", identifier]
    invoke(resume, error="unconfirmed")
    assert sent(workspace) == ["one", "two"]
    trace_path = workspace / "ordered-recovery.jsonl"
    memo = invoke([*resume, "--retry-unknown-at", str(partial["through_seq"]), "--trace-file", str(trace_path)])
    assert sent(workspace) == ["one", "two", "two", "three", "moderator", "one", "two", "three"]
    assert memo["status"] == "advisory" and memo["order"] == "fixed"
    assert [r["publication"] for r in memo["rounds"]] == (
        ["latest", "latest"] if latest else ["independent", "previous-round"]
    )
    assert [s["attempt"] for s in memo["rounds"][0]["seats"]] == [1, 2, 1]
    ballots = [json.loads(json.loads(line)[-1]) for line in (workspace / "calls").read_text().splitlines()]
    assert ballots[1] == ballots[2]
    if latest:
        assert partial["knowledge"] == memo["knowledge"] == "latest"
        assert [len(brief["earlier_ballots"]) for brief in ballots[:4]] == [0, 1, 1, 2]
        assert [len(brief["earlier_ballots"]) for brief in ballots[5:]] == [0, 1, 2]
    else:
        assert ballots[0] == ballots[1] == ballots[3]
    assert all(len(brief["previous_round"]) == 3 for brief in ballots[4:])
    assert invoke(resume) == invoke(["council", "show", identifier]) == memo
    timeline = invoke(["trace", "timeline", str(trace_path)])
    assert any(row["kind"] == "council.opened" and row["order"] == "fixed" for row in timeline["events"])
    if latest:
        two, retry_two, three = [row for row in timeline["events"] if row["kind"] == "seat.started"
                                and row["round"] == 1 and row["ordinal"] in (2, 3)]
        assert two["peer_ballots"] == retry_two["peer_ballots"]
        assert [row["state"] for row in three["peer_ballots"]] == ["included", "included"]
        assert three["peer_ballots"][1]["return_sequence"] == retry_two["return_sequence"]
        assert "Good." not in json.dumps(timeline)


@pytest.mark.parametrize("boundary", ["round.sealed", "two", "last-seal"])
def test_automatic_recorded_council_recovers_without_owner_round_pauses(workspace, monkeypatch, boundary):
    from contextlib import asynccontextmanager

    from wairu.sessions import council
    from wairu.sessions.journal import default_journal

    profile = workspace / "automatic.toml"
    profile.write_text("[wairu.council]\nprovider_checkpoint_batch_size = 1\n")
    config = ["--config", str(profile)]
    command = [
        *config, "council", "run", "--question", "Ship?", "--option", "A", "--option", "B",
        "--seat", "lead=alpha/one", "--seat", "reviewer=beta/two", "--max-rounds", "3", "--record",
    ]
    journal = default_journal()
    identifier = None

    def events():
        return list(journal.replay(str(workspace), "council", identifier))

    def second_round_voter_returned():
        nonlocal identifier
        if not (workspace / "paused").exists():
            return False
        [stream] = journal.streams(str(workspace), "council")
        identifier = stream["id"]
        return any(e["kind"] == "seat.returned" and e["body"]["round"] == 2
                   and e["body"]["record"]["seat"] == "lead" for e in events())

    with stopped_command(workspace, command, boundary,
                         ready=second_round_voter_returned if boundary == "two" else None):
        pass
    [row] = invoke(["council", "list"])
    identifier = row["id"]
    before = events()
    expected_sealed = 3 if boundary == "last-seal" else 1
    assert [e["body"]["round"] for e in before if e["kind"] == "round.sealed"] == list(range(1, expected_sealed + 1))
    assert before[0]["body"]["provider_checkpoint_batch_size"] == 1
    profile.write_text("[wairu.council]\nprovider_checkpoint_batch_size = 4\n")
    observed_sizes = []
    batch_checkpoints = council.batch_provider_checkpoints

    @asynccontextmanager
    async def observe_size(journal, limit):
        observed_sizes.append(limit)
        async with batch_checkpoints(journal, limit):
            yield

    monkeypatch.setattr(council, "batch_provider_checkpoints", observe_size)
    resume = [*config, "council", "resume", identifier]
    if boundary == "two":
        invoke(resume, error="unconfirmed")
        assert events() == before
        partial = invoke(["council", "show", identifier])
        [pending] = partial["unconfirmed"]
        assert pending["seat"] == "reviewer"
        retried = invoke([
            *resume, "--retry-unknown-at", str(partial["through_seq"]), "--retry-request", str(pending["started_seq"]),
        ], exit_code=1)
        assert retried["unconfirmed"] == [] and events()[-1]["body"]["round"] == 2
        assert len(sent(workspace)) == 5
    elif boundary == "last-seal":
        monkeypatch.setattr(print_cmd, "_create_llmcore", install_provider(workspace, offline=True)[0])

    memo = invoke(resume)
    after = events()
    assert after[:len(before)] == before
    assert after[0]["body"]["pause_between_rounds"] is False
    assert [e["body"]["round"] for e in after if e["kind"] == "round.sealed"] == [1, 2, 3]
    assert memo["status"] == "advisory" and after[-1]["kind"] == "council.closed"
    answers = [json.loads(line) for line in (workspace / "calls").read_text().splitlines()]
    assert [len([row for row in answers if row[0] == name]) for name in ("one", "two")] == [
        3, 4 if boundary == "two" else 3,
    ]
    reviewer = [row[-1] for row in answers if row[0] == "two"]
    if boundary == "two":
        assert reviewer[1] == reviewer[2]
    assert invoke(["council", "resume", identifier]) == memo
    assert events() == after
    expected_resumes = {"round.sealed": 1, "two": 2, "last-seal": 0}
    assert observed_sizes == [1] * expected_resumes[boundary]


def wait_for_trace(path, kind):
    from wairu.sessions.trace import inspect_trace

    deadline = time.monotonic() + 8
    while True:
        matches = []
        if path.exists():
            inspect_trace(path, on_record=matches.append)
        if any(row["kind"] == kind and "journal_seq" in row for row in matches):
            return
        assert time.monotonic() < deadline, kind
        time.sleep(0.02)


def test_killed_request_needs_fresh_owner_consent_for_each_unknown(workspace):
    opening = workspace / "original council.jsonl"
    first_cut = workspace / "first killed facilitator.jsonl"
    second_cut = workspace / "second killed facilitator.jsonl"
    first, cmd = open_council(opening)
    show = ["council", "show", first["council_id"]]
    usage = ["council", "usage", first["council_id"], "--round", "2", "--attempts"]
    watch = ["council", "watch", first["council_id"], "--once", "--json"]
    with stopped_command(workspace, [*cmd, "--trace-file", str(first_cut)], "moderator"):
        wait_for_trace(first_cut, "facilitator.started")
        monitoring = invoke(watch)
        assert monitoring["round"] == 2 and monitoring["state"] == "running"
        assert all(seat["state"] == "pending" for seat in monitoring["seats"])
        assert monitoring["facilitator"]["state"] == "in_progress" and monitoring["facilitator"]["attempt"] == 1
        assert invoke(cmd)["status"] == "running"
        live = invoke(usage)
        assert live["states"] == {"unconfirmed": 1} and live["usage_samples"] == 0
        [first_attempt] = live["observations"]
        assert first_attempt["request_attempt"] == 1 and first_attempt["role"] == "facilitator"
        invoke(
            [*cmd[:3], "redirect", *cmd[4:8], "--question", "Wait?", "--reason", "Check"],
            error="no available owner-review boundary",
        )
        assert len(sent(workspace)) == 3
    state = invoke(show)
    assert state["unconfirmed"] == [
        {"role": "facilitator", "seat": None, "started_seq": state["through_seq"], "attempt": 1}
    ]
    from wairu.cli.commands.council import format_memo

    retry = ["--retry-unknown-at", str(state["through_seq"])]
    assert " ".join(retry) in format_memo(state)
    invoke(cmd, error="unconfirmed")
    invoke([*cmd, "--retry-unknown-at", "1"], error="Stale retry cursor")
    with stopped_command(workspace, [*cmd, *retry, "--trace-file", str(second_cut)], "moderator"):
        wait_for_trace(second_cut, "facilitator.started")
        assert len(sent(workspace)) == 4
    next_state = invoke(show)
    assert next_state["unconfirmed"][0]["attempt"] == 2
    monitored = invoke(watch)["facilitator"]
    assert monitored["state"] == "unconfirmed" and monitored["attempt"] == 2
    assert monitored["start_sequence"] == next_state["unconfirmed"][0]["started_seq"]
    interrupted = invoke(usage)
    assert interrupted["states"] == {"unconfirmed": 2} and interrupted["usage_samples"] == 0
    assert interrupted["observations"][0] == first_attempt
    invoke(cmd + retry, error="later dispatch")
    trace_path = workspace / "trace.jsonl"
    final = invoke(
        [
            *cmd,
            "--retry-unknown-at",
            str(next_state["through_seq"]),
            "--trace-file",
            str(trace_path),
        ]
    )
    assert final == invoke(show) == invoke(cmd + retry)
    assert final["rounds"][0] == first["rounds"][0]
    assert final["facilitation"]["attempt"] == 3
    monitored = invoke(watch)
    assert monitored["state"] == "closed" and monitored["round"] == 2
    assert monitored["facilitator"]["state"] == "returned" and monitored["facilitator"]["attempt"] == 3
    settled = invoke(usage)
    attempts = [row for row in settled["observations"] if row["role"] == "facilitator"]
    assert attempts[:2] == interrupted["observations"]
    assert (attempts[2]["request_attempt"], attempts[2]["state"]) == (3, "published")
    assert settled["states"] == {"unconfirmed": 2, "published": 1, "voted": 2}
    assert (settled["input_tokens"], settled["output_tokens"], settled["usage_samples"]) == (9, 6, 3)
    assert sorted(sent(workspace)) == ["moderator"] * 3 + ["one"] * 2 + ["two"] * 2
    from wairu.sessions.journal import default_journal

    actual = list(default_journal().replay(str(workspace), "council", first["council_id"]))
    authorizations = [e for e in actual if e["kind"] == "owner.retry_authorized"]
    assert [e["body"]["requests"] for e in authorizations] == [
        state["unconfirmed"],
        next_state["unconfirmed"],
    ]
    trace = invoke(["trace", "show", str(trace_path)])
    assert trace["counts"]["owner.retry_authorized"] == 1
    assert [r["attempt"] for r in trace["participants"] if r["role"] == "facilitator"] == [3]
    assert "owner-pass" not in trace_path.read_text() and "Ship?" not in trace_path.read_text()
    timeline = invoke(["trace", "timeline", str(opening), str(first_cut), str(second_cut), "--capture", str(trace_path)])
    assert timeline["council_id"] == first["council_id"]
    assert [row["closed"] for row in timeline["captures"]] == [True, False, False, True]
    assert all(not row["unavailable_links"] for row in timeline["captures"])
    events = timeline["events"]
    starts = [row for row in events if row["kind"] == "facilitator.started"]
    retries = [row for row in events if row["kind"] == "owner.retry_authorized"]
    assert [row["attempt"] for row in starts] == [1, 2, 3]
    assert [row["observed_in"][0]["capture"] for row in starts] == [2, 3, 4]
    assert [row["prior_start_sequence"] for row in starts[1:]] == [row["sequence"] for row in starts[:-1]]
    assert [row["retry_sequence"] for row in starts[1:]] == [row["sequence"] for row in retries]
    assert [row["authorized_starts"] for row in retries] == [[row["sequence"]] for row in starts[:-1]]
    assert all("return_sequence" not in row for row in starts[:2])
    seals = [row for row in events if row["kind"] == "round.sealed"]
    assert [len(row["sealed_seat_sequences"]) for row in seals] == [2, 2]
    assert [row["source_seal_sequence"] for row in starts] == [seals[0]["sequence"]] * 3
    assert seals[-1]["facilitator_result_sequence"] == starts[-1]["return_sequence"]
    rendered = json.dumps(timeline)
    assert all(value not in rendered for value in ("Ship?", "owner-pass", "Can we revert?", "rationale", "reviewer"))
    assert list(default_journal().replay(str(workspace), "council", first["council_id"])) == actual


@pytest.mark.parametrize(
    "boundary", ["owner.decided", "facilitator.returned", "votes-complete", "round.sealed"]
)
def test_resume_at_a_durable_boundary_sends_only_outstanding_requests(
    workspace, monkeypatch, boundary
):
    first, cmd = open_council()
    with stopped_command(workspace, cmd, boundary):
        pass
    display = invoke(["council", "show", first["council_id"]])
    assert display["status"] == "incomplete" and display["unconfirmed"] == []
    if boundary in {"votes-complete", "round.sealed"}:
        monkeypatch.setattr(
            print_cmd, "_create_llmcore", install_provider(workspace, offline=True)[0]
        )
    memo = invoke(["council", "resume", first["council_id"]])
    assert memo["status"] == "advisory" and memo["rounds"][0] == first["rounds"][0]
    assert invoke(cmd) == memo
    second_round = [json.loads(line) for line in (workspace / "calls").read_text().splitlines()][2:]
    for role, _, _, brief in second_round:
        digest = hashlib.sha256(brief.encode()).hexdigest()
        if role == "moderator":
            assert memo["facilitation"]["brief_sha256"] == digest
        else:
            seat = "lead" if role == "one" else "reviewer"
            assert memo["seat_brief_sha256"][seat] == digest
    assert memo["facilitation"]["brief_revision"] == 1
    assert sorted(sent(workspace)) == ["moderator", "one", "one", "two", "two"]


@pytest.mark.parametrize("boundary", ["council.opened", "first-one", "votes-complete", "round.sealed"])
@pytest.mark.parametrize("owner_review", [True, False], ids=["owner-review", "single-round"])
def test_resume_first_round_reaches_its_original_owner_boundary(workspace, monkeypatch, boundary, owner_review):
    with stopped_command(workspace, open_args(owner_review=owner_review), boundary):
        [record] = invoke(["council", "list"])
        identifier = record["id"]
        resume = ["council", "resume", identifier]
        active_status = "awaiting_owner" if owner_review and boundary == "round.sealed" else "running"
        assert invoke(resume)["status"] == active_status
        if boundary == "first-one":
            deadline = time.monotonic() + 8
            while True:
                display = invoke(["council", "show", identifier])
                if any(e["kind"] == "seat.returned" for e in display["events"]):
                    break
                assert time.monotonic() < deadline
    args = resume
    if boundary == "first-one":
        invoke(resume, error="unconfirmed")
        assert [u["seat"] for u in display["unconfirmed"]] == ["lead"]
        args = [*resume, "--retry-unknown-at", str(display["through_seq"])]
    if boundary in {"votes-complete", "round.sealed"}:
        monkeypatch.setattr(
            print_cmd, "_create_llmcore", install_provider(workspace, offline=True)[0]
        )
    first = invoke(args)
    assert sorted(sent(workspace)) == (
        ["one", "one", "two"] if boundary == "first-one" else ["one", "two"]
    )
    assert first == invoke(resume)
    if not owner_review:
        assert first["status"] == "advisory" and len(first["rounds"]) == 1
        assert first == invoke(["council", "show", identifier])
        return
    assert first["status"] == "awaiting_owner" and first["boundary"]["round"] == 1
    end = invoke(
        [
            "council",
            "review",
            identifier,
            "end",
            "--seal",
            str(first["boundary"]["seal_seq"]),
            "--revision",
            "1",
        ]
    )
    assert end == invoke(resume) and end["rounds"] == first["rounds"]


def test_blind_swarm_findings_keep_the_same_wire_briefs_after_a_process_cut(workspace):
    pytest.importorskip("semantiscan.indexing.passages")
    from wairu.sessions.council_blind import blind_material
    from wairu.sessions.council_memo import format_council_memo, read_council_memo
    from wairu.sessions.journal import default_journal

    journal = default_journal()
    batch = "c" * 32
    scope = {"stream": batch, "workspace": str(workspace), "parent": "review-parent", "category": "swarm"}
    summaries = ["The parser accepts the old input.", "A retry preserves the offset.", "Check the migration's café row."]
    items = [f"private-task-{i}" for i in range(1, 5)]
    events = [("batch.opened", {"version": 1, "description": "Review inputs", "session_id": scope["parent"],
                                "items": items, "prompt_template": "Inspect {{item}}"})]
    for i, summary in enumerate(summaries, 1):
        events.extend([
            ("member.started", {"ordinal": i}),
            ("member.result", {"ordinal": i, "result": {
                "ok": True, "summary": summary,
                "last_service": {"provider": f"private-adapter-{i}", "model": f"private-model-{i}"},
            }}),
        ])
    selected_sequences = [seq for seq, (kind, _) in enumerate(events, 1) if kind == "member.result"]
    events.append(("member.started", {"ordinal": 4}))
    for i, (kind, body) in enumerate(events):
        journal.append(**scope, expected_tail=i, command=str(i), kind=kind, body=body)
    (workspace / "notes.txt").write_text("Only the lead may see this source passage.\n")
    command = [*open_args(), "--swarm-evidence", batch, "--blind-swarm", "--source-workspace",
               "--cite", "lead=notes.txt:1-1", "--member", "1", "--member", "2", "--member", "3"]
    preview = invoke([*command, "--preview-roster"])["evidence_preview"]
    assert preview["swarm"]["blind"] is True and all("summary" not in row for row in preview["swarm"]["members"])
    assert [row["result_sequence"] for row in preview["swarm"]["members"]] == selected_sequences
    assert preview["swarm"]["through_seq"] == max(selected_sequences)
    invoke(command[:-6], error="select completed reviewers")
    assert not (workspace / "calls").exists()
    sibling_receipt = journal.append(
        **scope, expected_tail=len(events), command="sibling", kind="member.result",
        body={"ordinal": 4, "result": {"ok": True, "summary": "An unselected finding."}},
    )
    assert invoke([*command, "--preview-roster"])["evidence_preview"] == preview
    command.extend(("--expect-evidence", preview["sha256"]))
    invoke([flag for flag in command if flag != "--blind-swarm"], error="evidence changed since preview")
    assert not (workspace / "calls").exists()

    with stopped_command(workspace, command, "first-one"):
        [row] = invoke(["council", "list"])
        council = row["id"]
        deadline = time.monotonic() + 8
        while True:
            display = invoke(["council", "show", council])
            if any(event["kind"] == "seat.returned" for event in display["events"]):
                break
            assert time.monotonic() < deadline

    # Closing the swarm after the cut leaves the admitted findings and file grants intact.
    journal.append(**scope, expected_tail=sibling_receipt, command="later", kind="batch.closed", body={"state": "completed"})
    resume = ["council", "resume", council]
    invoke(resume, error="unconfirmed")
    first = invoke([*resume, "--retry-unknown-at", str(display["through_seq"])])
    assert first["status"] == "awaiting_owner" and first["blind_swarm"]["through_seq"] == max(selected_sequences)
    advice = invoke(["council", "review", council, "pass", "--seal", str(first["boundary"]["seal_seq"]), "--revision", "1"])
    assert advice["rounds"][0] == first["rounds"][0]

    calls = [json.loads(line) for line in (workspace / "calls").read_text().splitlines()]
    assert sorted(row[0] for row in calls) == ["moderator", "one", "one", "one", "two", "two"]
    lead_first = [wire for role, _, _, wire in calls if role == "one" and "previous_round" not in json.loads(wire)]
    assert len(lead_first) == 2 and lead_first[0] == lead_first[1]
    role_keys = {"one": "seat/lead", "two": "seat/reviewer", "moderator": "facilitator"}
    orders = set()
    for role, _, _, wire in calls:
        parsed = json.loads(wire)
        sealed = blind_material({"review_evidence": advice["review_evidence"]}, advice["blind_swarm"], role_keys[role])
        assert parsed["review_evidence"] == sealed["review_evidence"]
        orders.add(tuple(row["id"] for row in parsed["review_evidence"]["findings"]))
        assert {row["summary"] for row in sealed["review_evidence"]["findings"]} == set(summaries)
        assert ("Only the lead may see" in wire) == (role == "one")
        assert batch not in wire and all(item not in wire for item in ("private-adapter", "private-model", *items))
        if role != "moderator":
            decision = advice["rounds"][int("previous_round" in parsed)]
            assert decision["seat_brief_sha256"][role_keys[role].split("/")[1]] == hashlib.sha256(wire.encode()).hexdigest()
    assert len(orders) > 1
    private = read_council_memo(journal, str(workspace), council)
    shared = read_council_memo(journal, str(workspace), council, shareable=True)
    assert private["blind_swarm"] == advice["blind_swarm"]
    assert private["blind_findings"] == advice["review_evidence"]["findings"]
    assert {row["id"] for row in private["blind_swarm"]["members"]} == {f"{batch}/{i}" for i in range(1, 4)}
    assert [row["result_sequence"] for row in private["blind_swarm"]["members"]] == selected_sequences
    memo_text = format_council_memo(private)
    assert all(f"result #{seq}" in memo_text for seq in selected_sequences)
    assert shared.keys().isdisjoint({"blind_swarm", "blind_findings"}) and batch not in json.dumps(shared)
    assert "result_sequence" not in json.dumps(shared)


def test_killed_voter_replays_its_own_frozen_role_without_the_grimoire_pack(workspace, monkeypatch):
    from grimoire import Grimoire
    from wairu.cli.commands import council

    if not hasattr(Grimoire, "bind_role"):
        pytest.skip("requires versioned Grimoire voting roles")
    command = [*open_args(), "--seat-role", "lead=wairu/council/roles/verifier",
               "--seat-role", "reviewer=wairu/council/roles/maintainer"]
    with stopped_command(workspace, command, "first-one"):
        [row] = invoke(["council", "list"])
        show = ["council", "show", row["id"]]
        deadline = time.monotonic() + 10
        while not any(e["kind"] == "seat.returned" for e in invoke(show)["events"]):
            assert time.monotonic() < deadline
    state = invoke(show)
    opened = state["events"][0]["body"]
    assert opened["version"] == 10 and opened["source_protocol"] == 6
    assert [r["seat"] for r in state["unconfirmed"]] == ["lead"]

    def missing_pack(*args):
        raise AssertionError("Recovery must use admitted instructions")
    monkeypatch.setattr(council, "build_grimoire_runtime", missing_pack)
    resume = ["council", "resume", row["id"]]
    invoke(resume, error="unconfirmed")
    memo = invoke([*resume, "--retry-unknown-at", str(state["through_seq"])])
    assert memo["voter_roles"] == opened["voter_roles"]
    calls = [json.loads(line) for line in (workspace / "calls").read_text().splitlines()]
    assert sorted(call[0] for call in calls) == ["one", "one", "two"]
    for model, _, system, _ in calls:
        role = memo["voter_roles"]["lead" if model == "one" else "reviewer"]
        assert hashlib.sha256(system.encode()).hexdigest() == role["system_sha256"]
        assert system.endswith(role["instructions"])


def test_reopened_review_uses_frozen_prompts_and_rejects_a_remapped_roster(workspace, monkeypatch):
    from wairu.cli.commands import council

    first, cmd = open_council()
    create, _ = install_provider(workspace)

    async def changed(*args):
        client = await create()
        preview = client.preview_chat_target

        def remap(target, **kwargs):
            route = preview(target, **kwargs)
            route.provider = "replacement"
            return route

        client.preview_chat_target = remap
        return client

    def pack_removed(*args):
        raise AssertionError("a recorded council tried to reopen a mutable prompt pack")

    monkeypatch.setattr(council, "build_grimoire_runtime", pack_removed)
    monkeypatch.setattr(print_cmd, "_create_llmcore", changed)
    invoke(cmd, error="routes changed")
    assert invoke(["council", "show", first["council_id"]]) == first
    assert len(sent(workspace)) == 2
    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    memo = invoke(cmd)
    calls = [json.loads(line) for line in (workspace / "calls").read_text().splitlines()]
    voters = [prompt for role, _, prompt, _ in calls if role != "moderator"]
    assert len(voters) == 4 and len(set(voters)) == 1
    assert memo["rounds"][0] == first["rounds"][0]


@pytest.mark.parametrize("cut", ["owner.decided", "first-one", "seat.returned", "all-unchanged",
                                 "latest-first-one", "latest-all-unchanged"])
def test_restart_selective_source_round_uses_saved_bytes_and_never_resends_the_carried_seat(
    workspace, monkeypatch, cut
):
    pytest.importorskip("semantiscan.indexing.passages")
    from wairu.sessions import council_sources

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=test@invalid", *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    path = workspace / "rules.md"
    path.write_text("original rules\n")
    git("add", "rules.md")
    git("commit", "-qm", "original")
    latest = cut.startswith("latest-")
    cut = cut.removeprefix("latest-")
    args = open_args()
    if latest:
        lead, reviewer = args.index("lead=alpha/one"), args.index("reviewer=beta/two")
        args[lead], args[reviewer] = args[reviewer], args[lead]
        args.extend(["--order", "fixed", "--knowledge", "latest"])
    first = invoke([*args, "--cite", "lead=rules.md:1-1"])
    identifier = first["council_id"]
    grants = ["--allow-source", "rules.md"]
    if cut != "all-unchanged":
        path.write_text("authorized replacement\n")
        git("commit", "-qam", "replacement")
        lead = next(row for row in first["seats"] if row["seat"] == "lead")
        [entry] = lead["source_delivery"]["entries"]
        grants.extend(["--replace", f"{entry}=1-1"])
    preview = invoke(["council", "sources", identifier, *grants])
    cmd = [
        "council",
        "review",
        identifier,
        "refresh",
        "--seal",
        str(first["boundary"]["seal_seq"]),
        "--revision",
        "1",
        "--comparison",
        preview["comparison_sha256"],
        *grants,
    ]
    if cut == "all-unchanged":
        monkeypatch.setattr(
            print_cmd, "_create_llmcore", install_provider(workspace, offline=True)[0]
        )
        final = invoke(cmd)
        assert (
            all(r["carried_from"]["round"] == 1 for r in final["seats"])
            and len(sent(workspace)) == 2
        )
        assert not final["seat_brief_sha256"]
        return
    with stopped_command(workspace, cmd, cut):
        pass
    path.write_text("newer unapproved replacement\n")
    git("commit", "-qam", "moved head again")

    def no_git(*args):
        pytest.fail("an admitted refresh reopened mutable source selection")

    monkeypatch.setattr(council_sources, "_git", no_git)
    resume = ["council", "resume", identifier]
    if cut == "seat.returned":
        monkeypatch.setattr(
            print_cmd, "_create_llmcore", install_provider(workspace, offline=True)[0]
        )
    if cut == "first-one":
        partial = invoke(["council", "show", identifier])
        assert [r["seat"] for r in partial["unconfirmed"]] == ["lead"]
        invoke(resume, error="unconfirmed")
        resume.extend(["--retry-unknown-at", str(partial["through_seq"])])
    final = invoke(resume)
    assert final == invoke(cmd) and final["status"] == "advisory"
    reviewer = next(row for row in final["seats"] if row["seat"] == "reviewer")
    assert final["rounds"][0] == first["rounds"][0] and reviewer["carried_from"]["round"] == 1
    assert final["source_commit"] == preview["compared_commit"]
    diff = invoke(["council", "diff", identifier, "--json"])
    by_seat = {row["seat"]: row for row in diff["seats"]}
    assert diff["packet_changed"] and not diff["brief_changed"]
    assert by_seat["reviewer"]["after"]["carried_from_round"] == 1
    ballots = invoke(["council", "ballots", identifier, "reviewer", "--json"])
    [carried] = ballots["seats"]
    assert carried["carried_from_round"] == 1 and carried["receipt"]["kind"] == "seat.carried"
    assert carried["receipt"]["source_seal_sequence"] == first["boundary"]["seal_seq"]
    assert carried["receipt"]["sequence"] < ballots["seal_seq"] and "start_sequence" not in carried["receipt"]
    [change] = by_seat["lead"]["evidence"]["replaced"]
    assert change["content_changed"] and change["from"] != change["to"]
    calls = [json.loads(line) for line in (workspace / "calls").read_text().splitlines()]
    assert [row[0] for row in calls[2:]] == (["one", "one"] if cut == "first-one" else ["one"])
    assert len({row[-1] for row in calls[2:]}) == 1
    assert "authorized replacement" in calls[-1][-1] and "newer unapproved" not in calls[-1][-1]
    if latest:
        assert json.loads(calls[-1][-1])["earlier_ballots"] == []


def test_citations_select_the_linked_worktree_even_with_foreign_hook_environment(
    workspace, monkeypatch
):
    pytest.importorskip("semantiscan.indexing.passages")

    def git(directory, *args):
        return subprocess.run(
            [
                "git",
                "-C",
                str(directory),
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=f@invalid",
                *args,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    primary, linked = workspace / "primary", workspace / "linked"
    primary.mkdir()
    git(primary, "init", "-q")
    (primary / "sub").mkdir()
    (primary / "sub" / "guide").write_text("other checkout only\n")
    git(primary, "add", "sub/guide")
    git(primary, "commit", "-qm", "original")
    git(primary, "worktree", "add", "--detach", str(linked), "HEAD")
    (linked / "sub" / "guide").write_text("selected workspace only\n")
    git(linked, "commit", "-qam", "linked revision")
    expected = git(linked, "rev-parse", "HEAD")
    # Both directories are real worktrees with the same path at different revisions.
    monkeypatch.chdir(linked / "sub")
    monkeypatch.setenv("GIT_DIR", str(primary / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(primary))
    monkeypatch.setenv("GIT_COMMON_DIR", str(primary / ".git"))
    first = invoke([*open_args(), "--cite", "lead=guide:1-1"])
    assert first["source_commit"] == expected
    viewed = invoke(
        ["council", "sources", first["council_id"], "--allow-source", "guide", "--show-passages"]
    )
    assert viewed["compared_commit"] == expected and viewed["review_seats"] == []
    assert [p["text"] for p in viewed["passages"].values()] == ["selected workspace only\n"]


def test_git_source_admission_and_unsupported_successor_preserve_the_owner_boundary(workspace):
    pytest.importorskip("semantiscan.indexing.passages")

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=test@invalid", *args],
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    path = workspace / "source.md"
    path.write_text("initial evidence\n")
    (workspace / "alias").symlink_to(path)
    (workspace / "binary").write_bytes(b"prefix\0suffix")
    (workspace / "invalid").write_bytes(b"selected\n" + b"x" * 65535 + b"\xe2\x82")
    with (workspace / "too-large").open("wb") as blob:
        blob.truncate(8 * 1024 * 1024 + 1)
    git("add", "source.md", "alias", "binary", "invalid", "too-large")
    git("commit", "-qm", "base")
    for selector, reason in (
        ("lead=../outside:1-1", "relative"),
        ("absent=source.md:1-1", "recipient"),
        ("lead=source.md:2-2", "exceeds"),
        ("lead=alias:1-1", "regular Git file"),
        ("lead=binary:1-1", "text file"),
        ("lead=invalid:1-1", "UTF-8 text"),
        ("lead=too-large:1-1", "exceeds 8 MiB"),
        ("lead=typo:1-1", "Missing"),
    ):
        invoke([*open_args(), "--cite", selector], error=reason)
    assert invoke(["council", "list"]) == [] and not (workspace / "calls").exists()
    first = invoke([*open_args(), "--cite", "lead=source.md:1-1"])
    path.unlink()
    path.symlink_to("alias")
    git("add", "source.md")
    git("commit", "-qm", "replace regular file with symlink")
    identifier = first["council_id"]
    report = invoke(["council", "sources", identifier, "--allow-source", "source.md"])
    assert report["entries"][0]["status"] == "unverifiable"
    assert invoke(
        ["council", "sources", identifier, "--allow-source", "source.md", "--show-passages"]
    ) == {**report, "passages": {}}
    invoke(
        [
            "council",
            "review",
            identifier,
            "refresh",
            "--seal",
            str(first["boundary"]["seal_seq"]),
            "--revision",
            "1",
            "--comparison",
            report["comparison_sha256"],
            "--allow-source",
            "source.md",
        ],
        error="unverifiable",
    )
    assert invoke(["council", "show", identifier]) == first and len(sent(workspace)) == 2


def test_configured_git_limit_governs_large_admission_refresh_and_restart(workspace, monkeypatch):
    pytest.importorskip("semantiscan.indexing.passage_stream")
    from wairu.sessions import council_sources

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=test@invalid", *args], text=True,
        ).strip()

    def write_source(line):
        row = line.encode() + b"\n"
        with (workspace / "rules.md").open("wb") as source:
            for _ in range(63):
                source.write(block)
            source.write(block[:-(len(row) + 1)])
            source.write(b"\n" + row)

    block = b"x" * (1024 * 1024)
    git("init", "-q")
    write_source("original large-file evidence")
    with (workspace / "oversize.md").open("wb") as source:
        source.truncate(64 * len(block) + 1)
    git("add", "rules.md", "oversize.md")
    git("commit", "-qm", "original")

    (workspace / ".wairu").mkdir()
    (workspace / ".wairu/config.toml").write_text("[wairu.council]\ngit_source_max_mib=64\n")
    (workspace / "default.toml").write_text("[wairu.project]\nworkspace_settings=true\n")
    trusted = workspace / "trusted.toml"
    trusted.write_text("[wairu.council]\ngit_source_max_mib=64\n")
    profile = ["--config", str(trusted)]
    cite = [*open_args(), "--cite", "lead=rules.md:2-2"]
    invoke(["--config", "default.toml", *cite], error="exceeds 8 MiB")
    invoke([*profile, *open_args(), "--cite", "lead=oversize.md:1-1"], error="exceeds 64 MiB")
    assert invoke(["council", "list"]) == [] and not (workspace / "calls").exists()

    first = invoke([*profile, *cite])
    identifier = first["council_id"]
    write_source("authorized large-file replacement")
    git("commit", "-qam", "replacement")
    git("repack", "-a", "-d", "-f")
    grants = ["--allow-source", "rules.md"]
    refused = invoke(["council", "sources", identifier, *grants])
    assert refused["entries"][0]["status"] == "unverifiable"
    [entry] = first["seats"][0]["source_delivery"]["entries"]
    replacement = [*grants, "--replace", f"{entry}=2-2"]
    preview = invoke([*profile, "council", "sources", identifier, *replacement])
    evidence = invoke([*profile, "council", "inspect", identifier, *replacement, "--json"])
    assert preview["comparison_sha256"] == evidence["comparison_sha256"]
    assert preview["review_seats"] == ["lead"]
    assert preview["entries"][0]["end"] == 64 * len(block)

    command = council_sources.refresh_arguments(preview, ["rules.md"], [f"{entry}=2-2"])
    with stopped_command(workspace, [*profile, "council", *command], "owner.decided"):
        pass
    trusted.write_text("[wairu.council]\ngit_source_max_mib=8\n")
    (workspace / "rules.md").write_text("new unapproved worktree text\n")
    git("commit", "-qam", "later revision")

    def no_git(*args):
        pytest.fail("An admitted refresh reopened its Git sources")

    monkeypatch.setattr(council_sources, "_git", no_git)
    final = invoke([*profile, "council", "resume", identifier])
    assert final["status"] == "advisory" and final["rounds"][0] == first["rounds"][0]
    assert final["source_commit"] == preview["compared_commit"]
    opening_one, opening_two, refreshed = sent(workspace)
    assert {opening_one, opening_two} == {"one", "two"} and refreshed == "one"
    final_prompt = json.loads((workspace / "calls").read_text().splitlines()[-1])[-1]
    assert "authorized large-file replacement" in final_prompt and "new unapproved" not in final_prompt


if __name__ == "__main__":
    configured_client = sys.argv[1:2] == ["--configured-client"]
    boundary, *command = sys.argv[2 if configured_client else 1:]
    create, pause = install_provider(Path.cwd(), boundary)
    if configured_client:
        import socket

        def offline(*args, **kwargs):
            raise AssertionError("The council should stop before sending a request")

        socket.getaddrinfo = offline
    else:
        print_cmd._create_llmcore = create
    original = JournalWriter.record
    original_group = JournalWriter.record_group
    count = 0

    async def after_receipt(kind, body):
        global count
        if kind == "seat.returned":
            count += 1
        if (kind == boundary or (boundary == "votes-complete" and count == 2)
                or (boundary == "stability-votes" and count == 6)
                or (boundary == "last-seal" and kind == "round.sealed" and body["round"] == 3)
                or (boundary == "stability-seal" and kind == "round.sealed"
                    and body.get("decision", {}).get("stop_reason") == "stable_round_evidence")):
            await pause()

    async def record(self, key, kind, body, **kwargs):
        sequence = await original(self, key, kind, body, **kwargs)
        await after_receipt(kind, body)
        return sequence

    async def record_group(self, events):
        sequences = await original_group(self, events)
        for _, kind, body in events:
            await after_receipt(kind, body)
        return sequences

    JournalWriter.record = record
    JournalWriter.record_group = record_group
    result = CliRunner().invoke(app, command)
    print(result.output, result.exception, flush=True)
    sys.exit(result.exit_code)
