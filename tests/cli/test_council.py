"""Offline council runs through the public CLI and shared Grimoire pack."""

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from wairu.cli.commands import print_cmd
from wairu.cli.main import app


class Provider:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []
        self.closed = False

    async def chat(self, *, target):
        raise AssertionError("Council should invoke the metered call")

    async def chat_with_usage(self, brief, *, target, **kwargs):
        self.calls.append((brief, target, kwargs))
        value = self.outcomes[target]
        if isinstance(value, Exception):
            raise value
        if callable(value):
            return value(json.loads(brief), target)
        choice, model, *wire = value
        text = json.dumps(
            {
                "choice": choice,
                "rationale": "Scoped reason",
                "strongest_objection": "Cost",
                "verification": "Run the migration fixture.",
            }
        )
        return text, SimpleNamespace(
            provider=target.partition(":")[0],
            model=model,
            reported_model=wire[0] if wire else None,
            prompt_tokens=10,
            completion_tokens=None,
            total_tokens=None,
        )

    async def close(self):
        self.closed = True


def run_council(tmp_path, monkeypatch, specs, outcomes, *flags):
    brief = tmp_path / "question.md"
    brief.write_text("Which migration?")
    provider = Provider(outcomes)

    async def create(*args):
        return provider

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    args = ["council", "run", "--question-file", str(brief), "--option", "A", "--option", "B"]
    for spec in specs:
        args += ["--seat", spec]
    result = CliRunner().invoke(app, args + list(flags))
    return result, provider


def test_blind_council_keeps_dissent_and_unknown_usage(tmp_path, monkeypatch):
    result, provider = run_council(
        tmp_path,
        monkeypatch,
        ["one=p/m1", "two=p/m2", "three=q/m3"],
        {"p:m1": ("A", "m1"), "p:m2": ("A", "m2"), "q:m3": ("B", "m3")},
    )
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(result.stdout)
    assert report["recommendation"] == "A" and report["votes"] == {"A": 2, "B": 1}
    assert [r["seat"] for r in report["seats"]] == ["one", "two", "three"]
    dissent = report["seats"][2]
    assert dissent["ballot"]["choice"] == "B" and dissent["ballot"]["strongest_objection"] == "Cost"
    assert dissent["usage"]["total_tokens"] is None
    assert len({call[0] for call in provider.calls}) == 1
    assert all(call[2]["tools"] is None and not call[2]["save_session"] for call in provider.calls)
    assert provider.closed


def test_mismatch_failure_and_abstention_cannot_vote(tmp_path, monkeypatch):
    result, _ = run_council(
        tmp_path,
        monkeypatch,
        ["one=p/a", "two=p/b", "three=p/c"],
        {"p:a": ("A", "fallback"), "p:b": RuntimeError("offline"), "p:c": (None, "c")},
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert [s["status"] for s in report["seats"]] == ["route_mismatch", "failed", "abstained"]
    assert report["recommendation"] is None and report["votes"] == {"A": 0, "B": 0}


def test_repeated_route_cannot_supply_two_distinct_supporters(tmp_path, monkeypatch):
    result, _ = run_council(tmp_path, monkeypatch, ["one=p/m", "two=p/m"], {"p:m": ("A", "m")})
    assert result.exit_code == 0
    assert json.loads(result.stdout)["recommendation"] is None


def test_invalid_roster_makes_no_calls(tmp_path, monkeypatch):
    result, provider = run_council(tmp_path, monkeypatch, ["one=p/a", "one=p/b"], {})
    assert result.exit_code != 0 and not provider.calls


def test_council_uses_selected_swarm_evidence_and_sealed_previous_round(tmp_path, monkeypatch):
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    journal = default_journal()
    batch = "a" * 32
    scope = {"stream": batch, "workspace": str(tmp_path), "parent": "parent", "category": "swarm"}
    rows = [
        (
            "batch.opened",
            {
                "version": 1,
                "description": "review",
                "session_id": "parent",
                "items": ["parser", "private appendix"],
                "prompt_template": "Check {{item}}",
            },
        ),
        ("member.started", {"ordinal": 1}),
        (
            "member.result",
            {"ordinal": 1, "result": {"ok": True, "summary": "Parser rejected a record."}},
        ),
        ("batch.closed", {"state": "partial"}),
    ]
    for i, (kind, body) in enumerate(rows):
        journal.append(**scope, expected_tail=i, command=str(i), kind=kind, body=body)

    result, provider = run_council(
        tmp_path,
        monkeypatch,
        ["one=p/a", "two=q/b"],
        {"p:a": ("A", "a"), "q:b": ("B", "b")},
        "--swarm-evidence",
        batch,
        "--member",
        "1",
        "--max-rounds",
        "2",
        "--record",
    )
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(result.stdout)
    assert report["recommendation"] is None
    assert [r["publication"] for r in report["rounds"]] == ["independent", "previous-round"]
    briefs = [json.loads(call[0]) for call in provider.calls]
    assert len(briefs) == 4
    assert briefs[0] == briefs[1] and briefs[2] == briefs[3]
    assert "previous_round" not in briefs[0] and len(briefs[2]["previous_round"]) == 2
    evidence = report["review_evidence"]
    assert evidence == briefs[0]["review_evidence"] == briefs[2]["review_evidence"]
    assert evidence["through_seq"] == 4 and len(evidence["sha256"]) == 64
    assert "Parser rejected a record." in provider.calls[0][0]
    assert all("private appendix" not in call[0] for call in provider.calls)

    async def no_provider(*args):
        raise AssertionError("Memo inspection must be offline")

    monkeypatch.setattr(print_cmd, "_create_llmcore", no_provider)
    cli = CliRunner()
    assert json.loads(cli.invoke(app, ["council", "list"]).stdout)[0]["id"] == report["council_id"]
    reopened = cli.invoke(app, ["council", "show", report["council_id"]])
    assert json.loads(reopened.stdout) == report
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert cli.invoke(app, ["council", "show", report["council_id"]]).exit_code != 0

def test_two_aliases_of_one_reported_model_do_not_form_council_quorum(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    same_build = {
        "p:fast": ("A", "fast", "family/review:17"),
        "p:latest": ("A", "latest", "family/review:17"),
    }
    specs = ["first=p/fast", "second=p/latest"]
    run, _ = run_council(tmp_path, monkeypatch, specs, same_build, "--record")
    assert run.exit_code == 0
    memo = json.loads(run.stdout)
    assert memo["votes"]["A"] == 2 and memo["recommendation"] is None
    assert memo["support"]["A"] == {
        "distinct_routes": 2,
        "distinct_model_identities": 1,
        "route_only_seats": [],
    }
    assert [r["reported_model"] for r in memo["seats"]] == ["family/review:17"] * 2
    replay = CliRunner().invoke(app, ["council", "show", memo["council_id"]])
    assert json.loads(replay.stdout) == memo

    run, _ = run_council(
        tmp_path, monkeypatch, [*specs, "third=q/other"], {**same_build, "q:other": ("A", "other")}
    )
    memo = json.loads(run.stdout)
    assert memo["recommendation"] == "A"
    assert memo["support"]["A"] == {"distinct_routes": 3, "distinct_model_identities": 2, "route_only_seats": ["third"]}


def moderator_reply(material, target, challenges, *, provider="p", instance="p"):
    model = target.partition(":")[2]
    usage = SimpleNamespace(provider=provider, model=model, configured_instance=instance,
                            prompt_tokens=2, completion_tokens=3, total_tokens=5)
    return json.dumps({"challenges": challenges}), usage


CHALLENGE = {"source": "first", "target": "second", "field": "verification",
             "question": "Which fixture covers the rollback?"}
SEATS = ["first=p/a", "second=q/b"]


@pytest.mark.parametrize("invalid", [
    {**CHALLENGE, "target": "absent"}, {**CHALLENGE, "source": "missing"},
    {**CHALLENGE, "field": "choice"}, {**CHALLENGE, "question": " "},
    {**CHALLENGE, "question": "é" * 1025}, {**CHALLENGE, "extra": "field"},
    {**CHALLENGE}, {"target": ["second"]},
])
def test_invalid_moderation_discards_the_entire_agenda(tmp_path, monkeypatch, invalid):
    provider_reply = lambda material, target: moderator_reply(material, target, [CHALLENGE, invalid])
    run, provider = run_council(
        tmp_path, monkeypatch, SEATS, {"p:a": ("A", "a"), "q:b": ("B", "b"), "p:mod": provider_reply},
        "--max-rounds", "2", "--facilitator", "p/mod",
    )
    assert run.exit_code == 0, (run.output, run.exception)
    report = json.loads(run.stdout)
    assert report["votes"] == {"A": 1, "B": 1} and report["recommendation"] is None
    assert report["facilitation"]["status"] == "invalid_challenges"
    assert report["facilitation"]["challenges"] == []
    assert provider.calls[3][0] == provider.calls[4][0]
    assert "facilitator_question" not in json.loads(provider.calls[3][0])


@pytest.mark.parametrize("flags", [
    ["--facilitator", "p/mod"], ["--max-rounds", "2", "--facilitator", "missing-model"],
    ["--question", "another question"], ["--max-rounds", "4", "--facilitator", "p/mod"],
])
def test_moderation_preflight_makes_no_request(tmp_path, monkeypatch, flags):
    run, provider = run_council(tmp_path, monkeypatch, SEATS, {}, *flags)
    assert run.exit_code != 0 and provider.calls == []


def test_empty_round_skips_nonvoting_call(tmp_path, monkeypatch):
    run, provider = run_council(
        tmp_path, monkeypatch, SEATS, {"p:a": RuntimeError(), "q:b": ("wrong option", "b")},
        "--max-rounds", "2", "--facilitator", "p/mod",
    )
    assert run.exit_code == 1 and len(provider.calls) == 4
    report = json.loads(run.stdout)
    assert report["facilitation"]["status"] == "no_source_ballots"
    assert report["facilitation"]["challenges"] == []


@pytest.mark.parametrize("route,status", [("actual", "published"), ("unexpected", "route_mismatch")])
def test_configured_moderator_instance_and_prior_round_cutoff(tmp_path, monkeypatch, route, status):
    def reply(material, target):
        agenda = [CHALLENGE] if material["source_round"] == 1 else []
        return moderator_reply(material, target, agenda, provider="native", instance=route)

    run, provider = run_council(
        tmp_path, monkeypatch, SEATS, {"p:a": (None, "a"), "q:b": ("B", "b"), "actual:mod": reply},
        "--max-rounds", "3", "--facilitator", "actual/mod",
    )
    assert run.exit_code == 0, (run.exception, run.output)
    memo = json.loads(run.stdout)
    assert len(provider.calls) == 8
    blind, middle, final = memo["rounds"]
    assert all(r["recommendation"] is None for r in [blind, middle, final])
    assert middle["facilitation"]["status"] == final["facilitation"]["status"] == status
    assert middle["facilitation"]["configured_instance"] == route
    assert final["facilitation"]["challenges"] == []
    for brief, _, _ in provider.calls[-3:]:
        assert "facilitator_question" not in json.loads(brief)
        assert [r["status"] for r in json.loads(brief)["previous_round"]] == ["abstained", "voted"]
    if status == "published":
        assert middle["facilitation"]["challenges"][0]["source_text"] == "Run the migration fixture."
    else:
        assert middle["facilitation"]["challenges"] == []


async def test_classic_repl_run_and_offline_memo_reuse_the_parent(tmp_path, monkeypatch):
    from wairu.integrations.grimoire_runtime import bundled_runtime
    from wairu.repl.commands import REPLCommandHandler, console

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    client = Provider({"p:a": ("A", "a"), "p:b": ("B", "b")})
    host = SimpleNamespace(_llmcore=client, _require_grimoire_runtime=bundled_runtime,
                           llmcore_session_id="ongoing")
    handler = REPLCommandHandler(host)
    with console.capture() as captured:
        assert await handler.handle('/council run --question "Which check?" --option A --option B '
                                    '--seat first=p/a --seat second=p/b --record')
    text = captured.get()
    assert "Which check?" in text and "Recommendation · unresolved" in text
    assert "Objection · Cost" in text and "Verify · Run the migration fixture." in text
    council_id = text.split("Council ID · ")[1].strip()
    host._llmcore = None
    with console.capture() as captured:
        assert await handler.handle("/council show " + council_id)
    assert captured.get() == text
    with console.capture() as captured:
        assert await handler.handle('/council run --question "unclosed')
    assert "No closing quotation" in captured.get()
    assert len(client.calls) == 2 and not client.closed


def _run_until_interrupted(tmp_path, reached, when):
    import asyncio
    import os

    os.chdir(tmp_path)
    os.environ["HOME"] = str(tmp_path)
    base = Provider({"p:a": ("A", "a"), "q:b": ("B", "b")})

    async def dispatch(brief, *, target, **kwargs):
        material = json.loads(brief)
        moderator = "source_round" in material
        if (when == "facilitator" and moderator) or (
            when == "seat" and "previous_round" in material and not moderator
        ):
            reached.set()
            await asyncio.Event().wait()
        if moderator:
            return moderator_reply(material, target, [CHALLENGE])
        return await base.chat_with_usage(brief, target=target, **kwargs)

    async def connect(*args):
        return SimpleNamespace(chat=base.chat, chat_with_usage=dispatch, close=base.close)

    print_cmd._create_llmcore = connect
    CliRunner().invoke(app, [
        "council", "run", "--question", "Ship?", "--option", "A", "--option", "B",
        "--seat", SEATS[0], "--seat", SEATS[1], "--max-rounds", "2",
        "--facilitator", "p/mod", "--record",
    ])


@pytest.mark.parametrize("when", ["facilitator", "seat"])
def test_killed_council_reopens_sealed_round_without_reissuing_a_request(tmp_path, monkeypatch, when):
    import multiprocessing

    from wairu.cli.commands.council import format_memo

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    context = multiprocessing.get_context("spawn")
    reached = context.Event()
    child = context.Process(target=_run_until_interrupted, args=(tmp_path, reached, when))
    child.start()
    try:
        assert reached.wait(25), child.exitcode
    finally:
        if child.is_alive():
            child.kill()
        child.join(10)
    assert child.exitcode is not None and child.exitcode < 0

    async def offline(*args):
        raise AssertionError("Inspection must never create a model client")

    monkeypatch.setattr(print_cmd, "_create_llmcore", offline)
    cli = CliRunner()
    [row] = json.loads(cli.invoke(app, ["council", "list"]).stdout)
    reopened = cli.invoke(app, ["council", "show", row["id"]])
    assert reopened.exit_code == 0
    report = json.loads(reopened.stdout)
    assert report["status"] == "incomplete"
    events = report["events"]
    assert [r["body"]["round"] for r in events if r["kind"] == "round.sealed"] == [1]
    assert [r["body"]["round"] for r in events if r["kind"] == "seat.returned"] == [1, 1]
    assert "Round 1 sealed" in format_memo(report) and "outcome unconfirmed" in format_memo(report)
    replies = [r["body"] for r in events if r["kind"] == "facilitator.returned"]
    if when == "seat":
        assert replies[0]["challenges"][0]["source_round"] == 1
        assert events[-1]["kind"] == "seat.started" and events[-1]["body"]["round"] == 2
    else:
        assert replies == [] and events[-1]["kind"] == "facilitator.started"


@pytest.mark.parametrize("body", [
    'revision=true\nseats=["one=p/a","two=q/b"]',
    'revision=1\nseats=["one=p/a","one=q/b"]',
    'revision=1\nseats=["one=p/a","two=q/b"]\nmax_rounds=0',
    'revision=1\nseats=["one=p/a","two=q/b"]\nfacilitator="p/mod"',
    'revision=1\nseats=["one=p/a","two=q/b"]\nmax_rounds=2\nfacilitator="missing"',
    'revision=1\nseats=["one=p/a","two=q/b"]\nallow_tools=true',
])
def test_invalid_configured_preset_is_rejected_by_offline_preview(tmp_path, body):
    config = tmp_path / "roster.toml"
    config.write_text("[wairu.council.presets.review]\n" + body)
    result = CliRunner().invoke(app, ["--config", str(config), "council", "presets", "review"])
    assert result.exit_code == 2, (result.output, result.exception)
