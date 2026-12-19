"""Live council control exercised from the journal through a second terminal."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.integration.test_council_owner import (
    install_provider,
    invoke,
    open_args,
    sent,
    stopped_command,
    wait_for_trace,
)
from tests.integration.test_council_owner import (
    workspace as owner_workspace,
)
from wairu.cli.commands import council, print_cmd
from wairu.sessions.trace import inspect_trace

workspace = owner_workspace


async def second_terminal(*args):
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "from wairu.cli.main import main; main()", "council", *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    output, error = await asyncio.wait_for(process.communicate(), 20)
    assert process.returncode == 0, error.decode()
    return json.loads(output)


async def consult(seats, trace_file=None, **kwargs):
    return await council.consult_options(
        question="Ship?", question_file=None, seat=seats, option=["A", "B"],
        seat_seconds=20, rounds=2, record=True, facilitator=None, budget=None, swarm=None,
        member=[], review_between_rounds=True, trace_file=trace_file, **kwargs,
    )


async def test_concurrent_council_pins_its_configured_width_across_rounds(workspace, monkeypatch):
    from wairu.sessions.council import CouncilRosterChanged
    from wairu.sessions.journal import JournalWriter

    create, _ = install_provider(workspace)
    entered = asyncio.Event()
    release = asyncio.Event()
    in_flight = 0
    peak = 0
    receipt_groups = []
    record_group = JournalWriter.record_group

    async def observe_group(self, events):
        sequences = await record_group(self, events)
        assert sequences == list(range(sequences[0], sequences[0] + len(sequences)))
        receipt_groups.append([kind for _, kind, _ in events])
        return sequences

    monkeypatch.setattr(JournalWriter, "record_group", observe_group)

    async def make_client(*args):
        client = await create(*args)
        generate = client.chat_with_usage

        async def controlled(*args, **kwargs):
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            if in_flight == 4:
                entered.set()
            try:
                await release.wait()
                return await generate(*args, **kwargs)
            finally:
                in_flight -= 1

        client.chat_with_usage = controlled
        return client

    monkeypatch.setattr(print_cmd, "_create_llmcore", make_client)
    seats = [f"seat-{n}=alpha/model-{n}" for n in range(6)]
    preview = await consult(seats, council_config={"max_parallel": 4}, preview_only=True)
    roster = preview["roster_preview"]
    assert roster["max_parallel"] == 4
    with pytest.raises(CouncilRosterChanged):
        await consult(seats, max_parallel=2, expected_roster=roster["sha256"])
    assert peak == 0

    async def check_wave(task):
        try:
            await asyncio.wait_for(entered.wait(), 10)
            assert in_flight == peak == 4
        finally:
            release.set()
        return await asyncio.wait_for(task, 10)

    first = await check_wave(asyncio.create_task(consult(
        seats, max_parallel=4, council_config={"max_parallel": 1, "seat_receipt_batch_size": 4},
        expected_roster=roster["sha256"],
    )))
    assert first["status"] == "awaiting_owner" and first["max_parallel"] == 4
    assert len(sent(workspace)) == 6
    assert any(group.count("seat.started") > 1 for group in receipt_groups)
    assert any(group.count("seat.returned") > 1 for group in receipt_groups)

    entered.clear()
    release.clear()
    receipt_groups.clear()
    profile = workspace / "updated.toml"
    profile.write_text("[wairu.council]\nmax_parallel = 1\nseat_receipt_batch_size = 1\n")
    last = await check_wave(asyncio.create_task(council.review_options(
        council_id=first["council_id"], action="pass", seal=first["boundary"]["seal_seq"],
        revision=1, operation=None, question=None, reason=None, trace_file=None, config=profile,
    )))
    assert last["max_parallel"] == 4 and len(last["rounds"]) == 2
    assert len(sent(workspace)) == 12
    assert any(len(group) > 1 for group in receipt_groups)
    assert max(map(len, receipt_groups)) <= 4


async def test_live_pause_gates_queued_seats_and_survives_two_continuations(workspace, monkeypatch):
    create, _ = install_provider(workspace)
    first_wave = asyncio.Event()
    second_wave = asyncio.Event()
    release_first = asyncio.Event()
    release_second = asyncio.Event()
    calls = []

    async def make_client(*args):
        client = await create(*args)
        generate = client.chat_with_usage

        async def controlled(message, *, target, **kwargs):
            role = target.split("#")[0].partition(":")[2]
            calls.append(role)
            if calls.count(role) == 1 and role in {"two", "three", "four"}:
                if role == "four":
                    first_wave.set()
                await release_first.wait()
            elif role == "two" and calls.count(role) == 2:
                second_wave.set()
                await release_second.wait()
            return await generate(message, target=target, **kwargs)

        client.chat_with_usage = controlled
        return client

    monkeypatch.setattr(print_cmd, "_create_llmcore", make_client)
    seats = [f"{name}=alpha/{name}" for name in ["one", "two", "three", "four", "five"]]
    first_trace, second_trace, third_trace = (workspace / f"pause capture {n}.jsonl" for n in range(1, 4))
    async with asyncio.TaskGroup() as group:
        initial = group.create_task(consult(seats, first_trace))
        await asyncio.wait_for(first_wave.wait(), 10)
        [stream] = council.recorded_councils()
        identifier = stream["id"]
        command = ("pause", identifier, "--round", "1", "--revision", "1", "--seal", "0")
        watch_args = ("watch", identifier, "--once", "--json")
        live = await second_terminal(*watch_args)
        assert live["state"] == "running" and live["coordinator_active"]
        assert [seat["state"] for seat in live["seats"]] == ["returned", *(["in_progress"] * 3), "pending"]
        pause = await second_terminal(*command)
        assert pause["round"] == 1 and pause["resume_seq"] == 0
        assert pause == await asyncio.to_thread(invoke, ["council", *command])
        assert council.recorded_memo(identifier)["status"] == "paused"
        fenced = await second_terminal(*watch_args)
        assert fenced["state"] == "paused" and fenced["seats"] == live["seats"]
        release_first.set()
        first = await initial
        assert first["status"] == "paused" and not first["unconfirmed"]
        assert set(calls) == {"one", "two", "three", "four"}
        late = [e["body"] for e in first["events"] if "late_at" in e["body"]]
        assert {r["record"]["seat"] for r in late} == {"two", "three", "four"}
        assert {r["late_at"] for r in late} == {pause["pause_seq"]}
        retained = await second_terminal(*watch_args)
        assert retained["state"] == "paused" and not retained["coordinator_active"]
        assert [seat["state"] for seat in retained["seats"]] == ["returned", *(["late_return"] * 3), "pending"]
        assert {seat["pause_sequence"] for seat in retained["seats"][1:4]} == {pause["pause_seq"]}
        assert not any(e["kind"] == "round.sealed" for e in first["events"])
        await asyncio.to_thread(invoke, ["council", "ballots", identifier, "--json"], error="no sealed rounds")
        assert "late after pause" in council.format_memo(first)
        trace = inspect_trace(first_trace)
        assert trace["counts"]["owner.paused"] == 1
        assert [p["late_at"] for p in trace["participants"] if "late_at" in p] == [pause["pause_seq"]] * 3
        assert await council.resume_options(council_id=identifier, retry_unknown_at=None, trace_file=None) == first

        resume = group.create_task(council.resume_options(
            council_id=identifier, pause_seq=pause["pause_seq"], retry_unknown_at=None, trace_file=second_trace,
        ))
        await asyncio.wait_for(second_wave.wait(), 10)
        continued = council.recorded_memo(identifier)["active"]["resume_seq"]
        # A retry of the old pause addresses the old epoch while the brief is still unchanged.
        assert await asyncio.to_thread(invoke, ["council", *command]) == pause
        again = await asyncio.to_thread(invoke, ["council", *command, "--after", str(continued)])
        assert again["pause_seq"] != pause["pause_seq"]
        release_second.set()
        assert (await resume)["pause"] == again

    result = await council.resume_options(
        council_id=identifier, pause_seq=again["pause_seq"], retry_unknown_at=None, trace_file=third_trace,
    )
    assert result["status"] == "awaiting_owner"
    awaiting = await second_terminal(*watch_args)
    assert awaiting["state"] == "awaiting_owner" and not awaiting["coordinator_active"]
    assert [(seat["state"], seat["attempt"]) for seat in awaiting["seats"][:2]] == [("returned", 1), ("returned", 3)]
    by_seat = {r["seat"]: r["attempt"] for r in result["seats"]}
    assert by_seat["one"] == 1 and by_seat["two"] == 3
    assert calls.count("one") == 1
    assert calls.count("two") == 3
    assert [r["seat"] for r in result["seats"]] == ["one", "two", "three", "four", "five"]
    timeline = invoke(["trace", "timeline", str(first_trace), str(second_trace), str(third_trace)])
    assert all(not source["unavailable_links"] for source in timeline["captures"])
    late_rows = [row for row in timeline["events"] if "late_at" in row]
    assert {row["late_at"] for row in late_rows} == {pause["pause_seq"], again["pause_seq"]}
    [seal] = [row for row in timeline["events"] if row["kind"] == "round.sealed"]
    assert len(seal["sealed_seat_sequences"]) == 5
    assert {row["sequence"] for row in late_rows}.isdisjoint(seal["sealed_seat_sequences"])
    assert len({mark["capture"] for row in timeline["events"] if row["sequence"] in seal["sealed_seat_sequences"]
                for mark in row["observed_in"]}) > 1
    total_calls = len(calls)
    ballots = await second_terminal("ballots", identifier, "--json")
    assert ballots["source"] == {"id": identifier, "through_seq": awaiting["through_seq"]}
    assert ballots["round"] == 1 and ballots["seal_seq"] == seal["sequence"]
    assert sorted(row["receipt"]["sequence"] for row in ballots["seats"]) == sorted(seal["sealed_seat_sequences"])
    assert {row["receipt"]["sequence"] for row in ballots["seats"]}.isdisjoint(row["sequence"] for row in late_rows)
    [vote] = [row for row in ballots["seats"] if row["label"] == "two"]
    trace_return = next(row for row in timeline["events"] if row["sequence"] == vote["receipt"]["sequence"])
    assert vote["receipt"]["attempt"] == 3
    assert vote["receipt"]["start_sequence"] == trace_return["start_sequence"]
    assert await second_terminal(*watch_args) == awaiting and len(calls) == total_calls
    assert f"/council ballots {identifier} --round 1" in council.format_memo(result)


@pytest.mark.parametrize("restart_after_acceptance", [False, True])
async def test_live_resume_reuses_only_valid_ballots_for_the_observed_pause(workspace, monkeypatch, restart_after_acceptance):
    create, _ = install_provider(workspace)
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def make_client(*args):
        client = await create(*args)
        generate = client.chat_with_usage

        async def controlled(message, *, target, **kwargs):
            role = target.split("#")[0].partition(":")[2]
            calls.append(role)
            if len(calls) <= 3:
                if len(calls) == 3:
                    entered.set()
                await release.wait()
                if role == "three":
                    raise RuntimeError("injected failed seat")
            return await generate(message, target=target, **kwargs)

        client.chat_with_usage = controlled
        return client

    monkeypatch.setattr(print_cmd, "_create_llmcore", make_client)
    seats = [f"{name}=alpha/{name}" for name in ["one", "two", "three", "four"]]
    first_trace, resumed_trace = (workspace / f"retain-late-{n}.jsonl" for n in (1, 2))
    runner = asyncio.create_task(consult(seats, first_trace, max_parallel=3))
    try:
        await asyncio.wait_for(entered.wait(), 10)
        [stream] = council.recorded_councils()
        identifier = stream["id"]
        pause = await second_terminal("pause", identifier, "--round", "1", "--revision", "1", "--seal", "0")
    finally:
        release.set()
        first = await runner
    assert first["status"] == "paused" and len(calls) == 3
    accepted = {
        e["seq"] for e in first["events"] if e["kind"] == "seat.returned"
        and e["body"].get("late_at") == pause["pause_seq"] and e["body"]["record"]["status"] == "voted"
    }
    assert len(accepted) == 2
    resume = ["council", "resume", identifier, "--pause-seq", str(pause["pause_seq"]), "--reuse-late-ballots"]
    if restart_after_acceptance:
        def stop_after_acceptance():
            with stopped_command(workspace, resume, "owner.pause_resolved"):
                assert set(sent(workspace)) == {"one", "two"}

        await asyncio.to_thread(stop_after_acceptance)
    result = await asyncio.to_thread(invoke, [*resume, "--trace-file", str(resumed_trace)])
    assert result["status"] == "awaiting_owner"
    assert {row["seat"]: row["attempt"] for row in result["seats"]} == {"one": 1, "two": 1, "three": 2, "four": 1}
    assert sorted(calls) == ["four", "one", "three", "three", "two"]
    assert (await asyncio.to_thread(invoke, resume))["boundary"] == result["boundary"]
    assert len(calls) == 5

    timeline = invoke(["trace", "timeline", str(first_trace), str(resumed_trace)])
    [control] = [row for row in timeline["events"] if row["kind"] == "owner.pause_resolved"]
    [seal] = [row for row in timeline["events"] if row["kind"] == "round.sealed"]
    assert set(control["reused_ballot_sequences"]) == accepted
    assert accepted <= set(seal["sealed_seat_sequences"])
    ballots = await second_terminal("ballots", identifier, "--json")
    assert {row["receipt"]["sequence"] for row in ballots["seats"] if row["label"] in ("one", "two")} == accepted
    watch = await second_terminal("watch", identifier, "--once", "--json")
    assert [seat.get("reused_after_pause", False) for seat in watch["seats"]] == [True, True, False, False]


@pytest.mark.parametrize("recorded_captures", [False, True])
async def test_watch_follows_an_ordinary_recorded_council_to_close(workspace, monkeypatch, recorded_captures):
    create, _ = install_provider(workspace)
    entered, release = asyncio.Event(), asyncio.Event()
    trace_path = workspace / "live-council.jsonl" if recorded_captures else None
    started = 0

    async def make_client(*args):
        client = await create(*args)
        generate = client.chat_with_usage

        async def controlled(*args, **kwargs):
            nonlocal started
            started += 1
            if started == 2:
                entered.set()
            await release.wait()
            return await generate(*args, **kwargs)

        client.chat_with_usage = controlled
        return client

    monkeypatch.setattr(print_cmd, "_create_llmcore", make_client)
    async with asyncio.TaskGroup() as group:
        run = group.create_task(council.consult_options(
            question="Private brief", question_file=None, seat=["private-seat=alpha/one", "other-seat=beta/two"], option=["A", "B"],
            seat_seconds=20, rounds=1, record=True, facilitator=None, budget=None, swarm=None, member=[],
            trace_file=trace_path,
        ))
        await asyncio.wait_for(entered.wait(), 10)
        [stream] = council.recorded_councils()
        identifier = stream["id"]
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", "from wairu.cli.main import main; main()", "council", "watch", identifier, "--json",
            *(["--recorded-captures"] if recorded_captures else []),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            line = await asyncio.wait_for(process.stdout.readline(), 10)
            assert line, (await process.stderr.read()).decode()
            live = json.loads(line)
            assert live["round"] == 1 and live["state"] == "running"
            assert live["seats"][0]["state"] == "in_progress"
            if recorded_captures:
                trace_rows = []
                while not trace_rows or trace_rows[-1].get("state") != "following":
                    record = await asyncio.wait_for(process.stdout.readline(), 10)
                    line += record
                    trace_rows.append(json.loads(record))
                observers = [frame for frame in trace_rows if frame.get("type") == "watch.trace"]
                assert {frame["seat"] for frame in observers} == {1, 2}
                assert all(frame["link"] == "verified" for frame in observers)
            session = SimpleNamespace(session_id="unused")
            snapshot = await council.council_command(session, f"watch {identifier}")
            assert f"Council {identifier} · round 1 · brief 1 · running" in snapshot
            assert f"Seat 1 · in progress · attempt 1 · journal #{live['seats'][0]['start_sequence']}" in snapshot
            if recorded_captures:
                slash = await council.council_command(session, f"watch {identifier} --recorded-captures")
                assert f"Round 1 · Seat 1 · Request #{live['seats'][0]['start_sequence']}" in slash
                timeline = await council.council_timeline_snapshot(f"{identifier} --recorded-captures")
                [capture] = timeline["captures"]
                assert capture["path"] == str(trace_path) and not capture["closed"]
                from_cli = await second_terminal("timeline", identifier, "--recorded-captures")
                assert from_cli == timeline
            release.set()
            await run
            output, error = await asyncio.wait_for(process.communicate(), 10)
            assert process.returncode == 0, error.decode()
            rows = [json.loads(row) for row in output.splitlines()]
            closed = [row for row in rows if "type" not in row][-1]
            assert closed["state"] == "closed" and not closed["coordinator_active"]
            assert closed["seats"][0]["state"] == "returned" and "returned_at" in closed["seats"][0]
            if recorded_captures:
                assert rows[-1]["state"] == "closed" and rows[-1]["type"] == "watch.trace_state"
            assert b"Private brief" not in line + output and b"private-seat" not in line + output
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()


def test_live_pause_survives_process_death_and_closes_without_voting(workspace, monkeypatch):
    from wairu.sessions.journal import default_journal

    with stopped_command(workspace, open_args(), "first-one"):
        identifier = council.recorded_councils()[0]["id"]
        pause_command = [
            "council", "pause", identifier, "--round", "1", "--revision", "1", "--seal", "0",
            "--operation", "hold",
        ]
        pause = invoke(pause_command)
        before = len(sent(workspace))
    show = ["council", "show", identifier]
    paused = invoke(show)
    assert paused["pause"] == pause
    assert any(row["seat"] == "lead" for row in paused["unconfirmed"])
    resume = ["council", "resume", identifier, "--pause-seq", str(pause["pause_seq"])]
    monkeypatch.setattr(print_cmd, "_create_llmcore", install_provider(workspace, offline=True)[0])
    invoke(resume, error="unconfirmed")
    invoke([*resume, "--retry-unknown-at", "1"], error="Stale retry")
    end = ["council", "review", identifier, "end", "--pause-seq", str(pause["pause_seq"])]
    closed = invoke(end)
    assert closed == invoke(end) == invoke(show)
    assert len(sent(workspace)) == before and closed["status"] == "ended"
    assert closed["rounds"] == [] and closed["recommendation"] is None
    assert closed["interrupted_round"]["unconfirmed"] == paused["unconfirmed"]
    assert invoke(pause_command) == pause
    invoke([*pause_command[:-1], "new-end"], error="Stale council round")
    events = list(default_journal().replay(str(Path.cwd()), "council", identifier))
    assert events[-1]["kind"] == "council.closed"


def test_seal_wins_against_a_stale_pause_and_first_round_redirect_can_recover(workspace):
    before, redirected = workspace / "opening cut.jsonl", workspace / "revised capture.jsonl"
    with stopped_command(workspace, [*open_args(), "--trace-file", str(before)], "council.opened"):
        [opened] = council.recorded_councils()
        identifier = opened["id"]
        command = [
            "council", "pause", identifier, "--round", "1", "--revision", "1", "--seal", "0",
        ]
        pause = invoke(command)
        assert not (workspace / "calls").exists()
    redirect = [
        "council", "review", identifier, "redirect", "--pause-seq", str(pause["pause_seq"]),
        "--question", "Defer?", "--reason", "New check",
    ]
    with stopped_command(workspace, redirect, "owner.pause_resolved"):
        assert not (workspace / "calls").exists()
    with stopped_command(workspace, ["council", "resume", identifier, "--trace-file", str(redirected)], "round.sealed"):
        wait_for_trace(redirected, "seat.returned")
        # A new operation against the unsealed incarnation is stale. The old receipt replays.
        invoke([*command, "--operation", "after-seal"], error="Stale council round")
        assert invoke(command) == pause
    final = invoke(["council", "resume", identifier])
    assert final == invoke(redirect)
    assert final["question"] == "Defer?" and final["brief_revision"] == 2
    receipts = [json.loads(row) for row in (workspace / "calls").read_text().splitlines()]
    assert len(receipts) == 2 and all(row[1] == "Defer?" for row in receipts)
    timeline = invoke(["trace", "timeline", str(before), str(redirected)])
    [decision] = [row for row in timeline["events"] if row["kind"] == "owner.pause_resolved"]
    assert decision["action"] == "redirect" and decision["pause_sequence"] == pause["pause_seq"]
    assert decision["brief_revision"] == 2 and decision["observed_in"][0]["capture"] == 2
    starts = [row for row in timeline["events"] if row["kind"] == "seat.started"]
    assert len(starts) == 2 and all(row["owner_boundary_sequence"] == decision["sequence"] for row in starts)
    assert all(row["brief_revision"] == 2 and row["round"] == 1 for row in starts)
    assert all(not source["unavailable_links"] for source in timeline["captures"])
    assert "Defer?" not in json.dumps(timeline) and "New check" not in json.dumps(timeline)


def test_pause_accepts_the_observed_unknown_retry_as_part_of_continuation(workspace):
    with stopped_command(workspace, open_args(), "first-one"):
        [opened] = council.recorded_councils()
        identifier = opened["id"]
        pause = invoke([
            "council", "pause", identifier, "--round", "1", "--revision", "1", "--seal", "0",
        ])
    status = invoke(["council", "show", identifier])
    resume = [
        "council", "resume", identifier, "--pause-seq", str(pause["pause_seq"]),
        "--retry-unknown-at", str(status["through_seq"]),
    ]
    # The decision and exact retry consent must both survive a crash before dispatch.
    with stopped_command(workspace, resume, "owner.pause_resolved"):
        saved = invoke(["council", "show", identifier])
        event = saved["events"][-1]
        assert event["body"]["requests"] == status["unconfirmed"]
        assert saved["unconfirmed"] == []
    sealed = invoke(["council", "resume", identifier])
    assert sealed == invoke(resume)
    assert sent(workspace).count("one") == 2
    assert sealed["seats"][0]["attempt"] == 2


def test_closing_a_revised_paused_round_keeps_prior_recommendation_in_history(workspace, monkeypatch):
    first = invoke(open_args())
    identifier = first["council_id"]
    assert first["recommendation"] == "A"
    seal = str(first["boundary"]["seal_seq"])
    redirect = [
        "council", "review", identifier, "redirect", "--seal", seal, "--revision", "1",
        "--question", "Defer?", "--reason", "New check",
    ]
    with stopped_command(workspace, redirect, "owner.decided"):
        pause = invoke([
            "council", "pause", identifier, "--round", "2", "--revision", "2", "--seal", seal,
        ])
    sealed = invoke(["council", "ballots", identifier, "--json"])
    assert sealed["round"] == 1 and sealed["question"] == "Ship?"
    assert sealed["seal_seq"] == int(seal) and "memo_seq" not in sealed["source"]
    invoke(["council", "ballots", identifier, "--round", "2"], error="Choose a sealed round from 1 to 1")
    monkeypatch.setattr(print_cmd, "_create_llmcore", install_provider(workspace, offline=True)[0])
    end = ["council", "review", identifier, "end", "--pause-seq", str(pause["pause_seq"])]
    trace = workspace / "close.jsonl"
    memo = invoke([*end, "--trace-file", str(trace)])
    assert memo == invoke(end) and memo["rounds"][0] == first["rounds"][0]
    assert memo["question"] == "Defer?" and memo["brief_revision"] == 2
    assert memo["status"] == "ended" and memo["recommendation"] is None and len(sent(workspace)) == 2
    report = invoke(["council", "memo", identifier, "--format", "json", "--shareable"])
    assert report["status"] == "ended" and report["recommendation"] is None
    assert report["rounds"][0]["recommendation"] == 1
    assert report["interrupted_round"] == {"round": 2, "unconfirmed": 0}
    assert "Defer?" not in json.dumps(report) and len(sent(workspace)) == 2
    assert all("receipt" not in seat for seat in report["rounds"][0]["seats"])
    after = invoke(["council", "ballots", identifier, "--json"])
    assert "memo_seq" in after["source"]
    assert {k: v for k, v in after.items() if k != "source"} == {k: v for k, v in sealed.items() if k != "source"}
    assert inspect_trace(trace)["counts"]["council.closed"] == 1
