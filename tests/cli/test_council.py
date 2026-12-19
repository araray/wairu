"""Offline council runs through the public CLI and shared Grimoire pack."""

import asyncio
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from wairu.cli.commands import print_cmd
from wairu.cli.main import app
from wairu.sessions.council_decision import MAX_COUNCIL_ROUNDS


@pytest.fixture(autouse=True)
def isolate_council_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))


class Provider:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []
        self.closed = False

    async def chat(self, *, target):
        raise AssertionError("Council should invoke the metered call")

    def preview_chat_target(self, target, *, guarded_output_tokens=None):
        route, _, instance = target.partition("#")
        provider, _, model = route.partition(":")
        return SimpleNamespace(provider=provider, model=model, instance=instance)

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
            configured_instance=target.partition("#")[2].partition("?")[0] or None,
            model=model,
            reported_model=wire[0] if wire else None,
            prompt_tokens=10,
            completion_tokens=None,
            total_tokens=None,
        )

    async def close(self):
        self.closed = True


def run_council(tmp_path, monkeypatch, specs, outcomes, *flags, config=None):
    brief = tmp_path / "question.md"
    brief.write_text("Which migration?")
    provider = Provider(outcomes)

    async def create(*args):
        return provider

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    args = [*(["--config", str(config)] if config else []),
            "council", "run", "--question-file", str(brief), "--option", "A", "--option", "B"]
    for spec in specs:
        args += ["--seat", spec]
    result = CliRunner().invoke(app, args + list(flags))
    return result, provider


def test_worktree_focus_pins_literal_patches_as_advisory_only(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    def git(path, *args):
        return subprocess.check_output(
            ["git", "-C", str(path), "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid", *args],
            text=True,
        ).strip()

    git(root, "init", "-q", "-b", "main")
    path = "option [x]=é.txt"
    declarations = {path: "focused public default is false", "other.txt": "other untouched declaration"}
    for name, declaration in declarations.items():
        (root / name).write_text(f"{declaration}\n" + "nearby line\n" * 7 + "base\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "base")
    runner = CliRunner()
    candidate = tmp_path / "candidate"
    profile = tmp_path / "check.toml"
    checker = (f"from pathlib import Path; lines = Path({path!r}).read_text().splitlines(); "
               f"assert lines[0] == {declarations[path]!r}; assert lines[-1] == 'focused bytes'; "
               "print('PRIVATE_VERIFIER_OUTPUT')")
    argv = [sys.executable, "-c", checker]
    profile.write_text('version=1\n[[checks]]\nname="contracts"\ntimeout_seconds=10\n'
                       f'argv={json.dumps(argv)}\nreview_purpose="Check the public default contract."\n')
    result = runner.invoke(app, ["worktree", "create", str(candidate), "--target", "main",
                                 "--owns", path, "--owns", "other.txt", "--verifier-profile", str(profile)])
    assert result.exit_code == 0, result.output
    created = json.loads(result.stdout)
    for name, line in ((path, "focused bytes"), ("other.txt", "other bytes")):
        (candidate / name).write_text(f"{declarations[name]}\n" + "nearby line\n" * 7 + line + "\n")
    git(candidate, "add", ".")
    git(candidate, "commit", "-qm", "candidate")
    head = git(candidate, "rev-parse", "HEAD")
    identity = [created["assignment"], "--base", created["base"], "--head", head]
    run_check = runner.invoke(app, ["worktree", "verify-profile", *identity])
    assert run_check.exit_code == 0, run_check.output
    [receipt] = json.loads(run_check.stdout)["checks"]
    (root / path).write_text("LIVE_CHECKOUT_ONLY\n")
    provider = Provider({"p:m1#p": ("approve", "m1", "m1"), "q:m2#q": ("approve", "m2", "m2")})

    async def create(*args, **kwargs):
        return provider

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    run = ["council", "run", "--worktree", *identity, "--seat", "focused=p:m1",
           "--seat", "complete=q:m2", "--record", "--verification", str(receipt["seq"])]
    focused = ["--worktree-focus", f"focused={path}"]
    preview = runner.invoke(app, [*run, *focused, "--preview-roster"])
    assert preview.exit_code == 0, preview.output
    packet = json.loads(preview.stdout)["evidence_preview"]
    assert packet["worktree"]["focus"]["seats"] == {"focused": [path]}
    assert "diff" not in packet["worktree"]
    assert packet["worktree"]["context_lines"] == 12
    assert packet["worktree"]["verifications"][0]["review_purpose"] == "Check the public default contract."

    for wrong in ("focused=other.txt", "unknown=other.txt", "focused=missing.txt"):
        changed = runner.invoke(app, [*run, "--worktree-focus", wrong, "--expect-evidence", packet["sha256"]])
        assert changed.exit_code == 2, changed.output
    assert provider.calls == []

    result = runner.invoke(app, [*run, *focused, "--expect-evidence", packet["sha256"]])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["status"] == "advisory"
    reviewed = {target: json.loads(prompt)["review_evidence"] for prompt, target, _ in provider.calls}
    assert reviewed["p:m1#p"]["focus"]["omitted_paths"] == ["other.txt"]
    assert "+focused bytes\n" in reviewed["p:m1#p"]["diff"]
    assert "+other bytes\n" not in reviewed["p:m1#p"]["diff"]
    assert f" {declarations[path]}\n" in reviewed["p:m1#p"]["diff"]
    assert declarations["other.txt"] not in reviewed["p:m1#p"]["diff"]
    assert f" {declarations['other.txt']}\n" in reviewed["q:m2#q"]["diff"]
    for sent in reviewed.values():
        assert sent["verifications"] == packet["worktree"]["verifications"]
        assert "LIVE_CHECKOUT_ONLY" not in json.dumps(sent) and "PRIVATE_VERIFIER_OUTPUT" not in json.dumps(sent)
    assert reviewed["q:m2#q"]["diff"] == report["review_evidence"]["diff"]
    assert "focus" not in reviewed["q:m2#q"]
    assert report["seats"][0]["worktree_delivery"]["focused_paths"] == [path]
    assert "focused_paths" not in report["seats"][1]["worktree_delivery"]
    refused = runner.invoke(app, ["worktree", "review", *identity, "--reviewer", "fixture",
                                  "--decision", "approve", "--council", report["council_id"],
                                  "--verification", str(receipt["seq"])])
    assert refused.exit_code == 2 and "Focused worktree councils provide advice" in refused.output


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


def test_council_explains_buffered_reply_cutoff(tmp_path, monkeypatch):
    def truncated(brief, target):
        return "", SimpleNamespace(
            provider="p", model="m1", prompt_tokens=200, completion_tokens=100, total_tokens=300,
            finish_reason="length",
        )

    result, _ = run_council(tmp_path, monkeypatch, ["one=p:m1", "two=q:m2"],
                            {"p:m1": truncated, "q:m2": ("A", "m2")})
    report = json.loads(result.stdout)
    cutoff, other = report["seats"]
    assert cutoff["status"] == "invalid_ballot"
    assert cutoff["finish_reason"] == "length" and cutoff["completion_issue"] == "output_limit"
    assert other["status"] == "voted"


def test_council_displays_preflight_budget_refusal_without_generation(tmp_path, monkeypatch):
    from llmcore.exceptions import RequiredContextOverflow
    from llmcore.models import Message, Role

    from wairu.cli.commands.council import format_memo

    class Client(Provider):
        async def preview_context_for_chat(self, brief, *, model_name, system_message, local_only, **options):
            if model_name == "small":
                raise RequiredContextOverflow("small", 8192, 12000, 8100, 92, source="chat_request")
            return {
                "prepared_messages": [Message(role=Role.SYSTEM, content=system_message).model_dump(),
                                      Message(role=Role.USER, content=brief).model_dump()],
                "final_token_count": 12000, "max_tokens_for_model": 32000,
            }

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    client = Client({"q:wide#q": ("A", "wide")})

    async def create(*args, **kwargs):
        return client

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    runner = CliRunner()
    result = runner.invoke(app, [
        "council", "run", "--question", "Which route?", "--option", "A", "--option", "B",
        "--seat", "limited=p:small", "--seat", "other=q:wide", "--context-preflight", "--record",
    ])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    failed = report["seats"][0]
    assert failed["context_rejection"] == {
        "context_window": 8192, "required_input_tokens": 12000, "input_token_allowance": 8100,
    }
    assert failed["status"] == "failed" and [target for _, target, _ in client.calls] == ["q:wide#q"]
    shown = runner.invoke(app, ["council", "show", report["council_id"]])
    assert shown.exit_code == 0, shown.output
    recorded = json.loads(shown.stdout)
    assert recorded["seats"][0]["context_rejection"] == failed["context_rejection"]
    formatted = format_memo(recorded)
    assert "12,000 required input tokens" in formatted and "generation skipped" in formatted


def test_council_request_pins_output_limit_before_voting(tmp_path, monkeypatch):
    seats = ["one=p:m1", "two=q:m2"]
    outcomes = {"p:m1#p": ("A", "m1"), "q:m2#q": ("A", "m2")}
    preview, client = run_council(tmp_path, monkeypatch, seats, outcomes,
                                  "--preview-roster", "--max-output-tokens", "4096")
    assert preview.exit_code == 0, preview.output
    roster = json.loads(preview.stdout)["roster_preview"]
    assert roster["output_token_limit"] == 4096 and not client.calls

    changed, client = run_council(tmp_path, monkeypatch, seats, outcomes,
                                  "--expect-roster", roster["sha256"], "--max-output-tokens", "8192")
    assert changed.exit_code != 0 and not client.calls

    changed_policy, client = run_council(
        tmp_path, monkeypatch, seats, outcomes, "--expect-roster", roster["sha256"],
        "--max-output-tokens", "4096", "--no-enforce-output-budget",
    )
    assert changed_policy.exit_code != 0 and not client.calls

    result, client = run_council(tmp_path, monkeypatch, seats, outcomes,
                                 "--expect-roster", roster["sha256"], "--max-output-tokens", "4096")
    assert result.exit_code == 0, result.output
    assert len(client.calls) == 2 and all(call[2]["max_tokens"] == 4096 for call in client.calls)


def test_reviewed_roster_reuses_only_the_settled_route_row():
    from wairu.sessions.council import Seat, reviewed_council_roster

    lead, peer = (Seat.from_spec(spec) for spec in ("lead=saved:m1", "peer=live:m2"))
    pinned, _, opening = reviewed_council_roster(Provider({}), [lead, peer], None, 1, None, 4096)
    lead_row, _ = opening["seats"]
    retained = {("voter", "lead"): lead_row}

    class SurvivingRoute(Provider):
        def preview_chat_target(self, target, **kwargs):
            assert target == "live:m2#live"
            result = super().preview_chat_target(target, **kwargs)
            result.instance = self.instance
            return result

        instance = "live"

    llm = SurvivingRoute({})
    result, _, resumed = reviewed_council_roster(llm, pinned, None, 1, None, 4096, retained_rows=retained)
    assert result == pinned and resumed == opening

    llm.instance = "another-instance"
    _, _, changed = reviewed_council_roster(llm, pinned, None, 1, None, 4096, retained_rows=retained)
    assert changed["seats"][0] == lead_row and changed["sha256"] != opening["sha256"]


def test_published_persona_seat_uses_exact_instructions_and_keeps_its_identity(tmp_path, monkeypatch):
    from grimoire import Grimoire
    from grimoire.models import MessageBlock, MessageRole, Spell
    from grimoire.personas import PersonaDraft
    from grimoire.store.repo import GrimoireRepo

    from wairu.sessions.council_history import read_recorded_council_roster
    from wairu.sessions.council_roles import BALLOT
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    repo = tmp_path / "roles"
    repo.mkdir()
    GrimoireRepo.load(repo).write_spell(Spell(
        id="review/audit", name="Auditor", version="1.0.0",
        attributes={"grimoire_role": {"schema": "grimoire.role.v1", "output": BALLOT, "effects": []}},
        raw_blocks=[MessageBlock(role=MessageRole.SYSTEM, content="Consider the data retention risk.")],
    ))
    profile = tmp_path / "profile.toml"
    profile.write_text(f"[wairu.grimoire]\nuser_repo_path={json.dumps(str(repo))}\n")
    catalog = Grimoire(repo).persona_catalog()
    persona = catalog.publish_persona(PersonaDraft.model_validate({
        "display_name": "Data auditor",
        "modes": [{"purpose": "council_vote", "role_id": "review/audit", "output": BALLOT,
                   "engine": "lite", "route": "suggested:unused-model"}],
    }), operation_id="register-auditor")

    provider = Provider({"p:a": ("A", "a"), "p:a#p": ("A", "a"), "q:b": ("A", "b"), "q:b#q": ("A", "b")})

    async def create(*args, **kwargs):
        return provider

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    runner = CliRunner()
    base = ["--config", str(profile), "council"]
    choices = runner.invoke(app, [*base, "roles", "--personas"])
    assert choices.exit_code == 0, choices.output
    [row] = json.loads(choices.stdout)
    selector = f"persona:{persona.persona_id}@{persona.sha256}"
    assert row["selector"] == selector and row["suggested_route"] == "suggested:unused-model"

    command = [*base, "run", "--record", "--question", "Which migration?", "--option", "A", "--option", "B",
               "--seat", "first=p:a", "--seat", "second=q:b", "--seat-role", f"first={selector}"]
    outcome = runner.invoke(app, command)
    assert outcome.exit_code == 0, (outcome.output, outcome.exception)
    report = json.loads(outcome.stdout)
    bound = report["voter_roles"]["first"]
    assert bound["persona"]["id"] == persona.persona_id and bound["persona"]["sha256"] == persona.sha256
    first_call = next(call for call in provider.calls if call[1].startswith("p:a"))
    assert "Consider the data retention risk." in first_call[2]["system_message"]
    assert len(provider.calls) == 2
    saved = read_recorded_council_roster(default_journal(), str(tmp_path), report["council_id"])
    assert saved.roles == {"first": selector}

    catalog.publish_persona(None, operation_id="retire-auditor", persona_id=persona.persona_id,
                           expected_sha256=persona.sha256, retire=True)
    changed = runner.invoke(app, command)
    assert changed.exit_code != 0 and len(provider.calls) == 2


@pytest.mark.asyncio
async def test_interactive_council_tool_uses_the_inspected_preset_budget_and_conversation(tmp_path, monkeypatch):
    from wairu.cli.commands import council

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    setup = {"council": {"presets": {"check": {"revision": 1, "seats": ["first=p:a", "second=q:b"]}}}}
    sources = []
    dispatcher = SimpleNamespace(add_source=sources.append, remove_source=sources.remove)
    session = SimpleNamespace(session_id="owner-conversation", _tool_dispatcher=dispatcher, _llmcore=object(),
                              active_engine="lite", config_path=None,
                              _wairu_config_section=lambda name: setup.get(name, {}))
    calls = []

    async def consult(**options):
        calls.append(options)
        if options.get("preview_only"):
            return {"roster_preview": {"sha256": "a" * 64, "max_model_calls": 2}}
        return {"council_id": "b" * 32, "status": "sealed", "recommendation": "A",
                "votes": {"A": 2, "B": 0}, "seats": [{"seat": "first"}, {"seat": "second"}]}

    monkeypatch.setattr(council, "consult_options", consult)
    message = await council.council_command(session, "tool on check --budget release-limit")
    assert "Private Council tool enabled" in message and len(calls) == 1
    [source] = sources
    [tool] = source.get_tool_definitions()
    assert tool.name == "agent_council" and tool.requires_approval
    result = await source.execute(tool.name, {"question": "Which release gate?", "options": ["A", "B"]})
    assert result["council_id"] == "b" * 32
    status = await council.council_command(session, "tool")
    assert "2 calls left" in status and "budget release-limit" in status
    assert calls[1]["preset"] == calls[0]["preset"] and "@" in calls[1]["preset"]
    assert calls[1]["budget"] == "release-limit" and calls[1]["expected_roster"] == "a" * 64
    assert calls[1]["session"] is session and calls[1]["record"] is True
    await council.council_command(session, "tool off")
    assert source.get_tool_definitions() == [] and not sources


@pytest.mark.parametrize("structured_ballots", [False, True])
@pytest.mark.parametrize("rendered_tokenizer", [False, True])
@pytest.mark.parametrize("reserve_output_context", [False, True])
@pytest.mark.parametrize("output_fit", ["answer_first", "proportional"])
def test_council_sizes_each_seats_prepared_context_and_keeps_reasoning_separate(
    tmp_path, monkeypatch, structured_ballots, rendered_tokenizer, reserve_output_context, output_fit,
):
    from llmcore.models import Message, Role

    contexts = {}

    class NativeProvider:
        def get_supported_parameters(self, model):
            return {"max_tokens": {}, "thinking_token_budget": {}, "response_format": {}}

        async def count_rendered_chat_tokens(self, messages, model, *, near_limit=False, **options):
            contexts[model] = json.loads(messages[-1].content)
            assert ("response_format" in options) is structured_ballots
            assert near_limit is reserve_output_context
            if rendered_tokenizer:
                return SimpleNamespace(input_tokens=1000 if model == "m1" else 4000, context_window=12000)
            return None

    class Client(Provider):
        def get_provider(self, name):
            return NativeProvider()

        async def preview_context_for_chat(self, brief, *, system_message, local_only,
                                           response_token_reserve=None, **options):
            assert local_only == (not reserve_output_context) and options["enable_rag"] is False
            assert response_token_reserve == (1 if reserve_output_context else None)
            count = 1500 if options["model_name"] == "m1" else 3000
            return {"prepared_messages": [Message(role=Role.SYSTEM, content=system_message).model_dump(),
                                          Message(role=Role.USER, content=brief).model_dump()],
                    "final_token_count": count, "max_tokens_for_model": 12000}

        async def chat_with_usage(self, message, *, response_token_reserve=None, **kwargs):
            if response_token_reserve is not None:
                kwargs["response_token_reserve"] = response_token_reserve
            return await super().chat_with_usage(message, **kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    profile = tmp_path / "council.toml"
    profile.write_text(
        "[wairu.council]\nstructured_ballots = true\n"
        f"reserve_output_context = {str(reserve_output_context).lower()}\n"
    )
    (tmp_path / "first.txt").write_text("Evidence for the first seat only.\n\nOne more observation.\n")
    (tmp_path / "second.txt").write_text("Evidence for the second seat only.\n")
    client = Client({"p:m1#p": ("A", "m1"), "q:m2#q": ("A", "m2")})

    async def create(*args, **kwargs):
        return client

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    command = [
        "--config", str(profile), "council", "run", "--question", "Choose a release gate",
        "--option", "A", "--option", "B",
        "--seat", "first=p:m1", "--seat", "second=q:m2", "--source-workspace",
        "--cite", "first=first.txt:1-3", "--cite", "second=second.txt:1-1",
        "--max-output-tokens", "10000", "--reasoning-tokens", "2000",
        "--record",
    ]
    if output_fit == "proportional":
        command.extend(("--output-budget-fit", output_fit))
    if not structured_ballots:
        command.append("--prompt-ballots")
    numbered = structured_ballots and rendered_tokenizer
    if numbered:
        command.append("--line-citations")
    result = CliRunner().invoke(app, command)

    assert result.exit_code == 0, (result.stdout, result.exception)
    assert [source["source"] for source in contexts["m1"]["source_passages"]] == ["first.txt"]
    assert [source["source"] for source in contexts["m2"]["source_passages"]] == ["second.txt"]
    limits = {target.partition("#")[0]: (kwargs["max_tokens"], kwargs["thinking_token_budget"])
              for _, target, kwargs in client.calls}
    if output_fit == "answer_first":
        first = (11000, 1000) if rendered_tokenizer and not reserve_output_context else (10500, 500)
        second = (8000, 0) if rendered_tokenizer else (9000, 0)
        assert limits == {"p:m1": first, "q:m2": second}
    elif rendered_tokenizer:
        assert limits == {"p:m1": (10500, 1750) if reserve_output_context else (11000, 1833),
                          "q:m2": (8000, 1333)}
    else:
        assert limits == {"p:m1": (10500, 1750), "q:m2": (9000, 1500)}
    memo = json.loads(result.stdout)
    assert memo["generation_policy"]["output_budget_fit"] == output_fit
    basis = "provider_tokenizer" if rendered_tokenizer else "local_estimate"
    assert [row["request_context"]["basis"] for row in memo["seats"]] == [basis, basis]
    assert memo["generation_policy"].get("reserve_output_context", False) is reserve_output_context
    for row in memo["seats"]:
        target = row["requested"]
        expected = limits[target][0] if reserve_output_context else None
        assert row["request_context"].get("response_token_reserve") == expected
    for _, target, kwargs in client.calls:
        expected = limits[target.partition("#")[0]][0] if reserve_output_context else None
        assert kwargs.get("response_token_reserve") == expected
    assert memo["generation_policy"].get("structured_ballots", False) is structured_ballots
    assert memo["generation_policy"].get("constrain_line_citations", False) is numbered
    models = {"p:m1": "m1", "q:m2": "m2"}
    for _, target, kwargs in client.calls:
        target = target.partition("#")[0]
        if structured_ballots:
            response_format = kwargs["response_format"]
            assert response_format["type"] == "json_schema"
            schema = response_format["json_schema"]["schema"]
            assert schema["required"] == ["rationale", "strongest_objection", "verification", "choice"]
            assert schema["additionalProperties"] is False
            assert schema["properties"]["choice"]["enum"] == ["A", "B", None]
            citation_fields = schema["properties"]["citations"]["items"]["properties"]
            assert citation_fields["entry_id"]["enum"] == [
                source["entry_id"] for source in contexts[models[target]]["source_passages"]
            ]
            if numbered:
                assert citation_fields["line"]["enum"] == ([1, 3] if target == "p:m1" else [1])
        else:
            assert "response_format" not in kwargs


def test_structured_ballot_rejects_an_unsupported_route_before_dispatch(tmp_path, monkeypatch):
    result, provider = run_council(
        tmp_path, monkeypatch, ["one=p/m1", "two=q/m2"], {}, "--structured-ballots",
    )
    assert result.exit_code != 0
    assert "does not advertise response_format" in result.output
    assert not provider.calls


def test_auto_ballot_schema_is_admitted_per_seat_and_survives_owner_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    capable = {"m1"}
    answers = {target: ("A", model) for target, model in (
        ("p:m1", "m1"), ("p:m1#p", "m1"), ("q:m2", "m2"), ("q:m2#q", "m2"),
    )}

    class Client(Provider):
        def get_provider(self, instance):
            return SimpleNamespace(
                supports_chat_response_schema=lambda model: model in capable,
                get_supported_parameters=lambda model: {"response_format": {}},
            )

    client = Client(answers)

    async def create(*args, **kwargs):
        return client

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    runner = CliRunner()
    args = ["council", "run", "--question", "Choose a release gate", "--option", "A", "--option", "B",
            "--seat", "first=p:m1", "--seat", "second=q:m2", "--record", "--max-rounds", "2",
            "--review-between-rounds"]
    preview = runner.invoke(app, [*args, "--preview-roster"])
    assert preview.exit_code == 0, (preview.output, preview.exception)
    roster = json.loads(preview.stdout)["roster_preview"]
    assert roster["generation_policy"]["structured_ballots"] == ["first"]
    reviewed = [*args, "--expect-roster", roster["sha256"]]
    capable.clear()
    changed = runner.invoke(app, reviewed)
    assert changed.exit_code != 0 and not client.calls

    capable.add("m1")
    opened = runner.invoke(app, reviewed)
    assert opened.exit_code == 0, (opened.output, opened.exception)
    memo = json.loads(opened.stdout)
    assert memo["generation_policy"]["structured_ballots"] == ["first"]
    capable.add("m2")
    profile = tmp_path / "forced-prompt.toml"
    profile.write_text("[wairu.council]\nstructured_ballots = false\n")
    continued = runner.invoke(app, [
        "--config", str(profile), "council", "review", memo["council_id"], "pass",
        "--seal", str(memo["boundary"]["seal_seq"]), "--revision", "1",
    ])
    assert continued.exit_code == 0, (continued.output, continued.exception)
    assert json.loads(continued.stdout)["generation_policy"]["structured_ballots"] == ["first"]
    assert len(client.calls) == 4
    for _, target, options in client.calls:
        assert ("response_format" in options) == target.startswith("p:")


def test_numbered_citations_keep_their_scope_after_owner_review(tmp_path, monkeypatch):
    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    sources = {"first.txt": "First reviewed line", "second.txt": "Second reviewed line"}
    for path, line in sources.items():
        (tmp_path / path).write_text("é\n" + line + "\n")

    def vote(brief, target):
        instance, model = target.split("#")[0].split(":")
        [passage] = brief["source_passages"]
        path = "first.txt" if model == "a" else "second.txt"
        assert passage["source"] == path
        assert passage["lines"] == [{"line": 1, "text": "é"}, {"line": 2, "text": sources[path]}]
        reply = {"choice": "A", "rationale": "The row supports this choice", "strongest_objection": "None observed",
                 "verification": "Check the row", "citations": [
                     {"field": "rationale", "entry_id": passage["entry_id"], "line": 2},
                 ]}
        return json.dumps(reply), SimpleNamespace(provider=instance, configured_instance=instance, model=model,
                                                   prompt_tokens=5, completion_tokens=5, total_tokens=10)

    result, provider = run_council(
        tmp_path, monkeypatch, ["first=p/a", "second=q/b"], {"p:a#p": vote, "q:b#q": vote},
        "--source-workspace", "--require-citations", "--line-citations", "--review-between-rounds",
        "--max-rounds", "2", "--cite", "first=first.txt:1-2", "--cite", "second=second.txt:1-2",
    )
    assert result.exit_code == 0, (result.output, result.exception)
    opened = json.loads(result.stdout)
    assert opened["status"] == "awaiting_owner"
    assert opened["generation_policy"]["line_citations"] is True
    boundary = opened["boundary"]
    again = CliRunner().invoke(app, [
        "council", "review", opened["council_id"], "pass", "--seal", str(boundary["seal_seq"]),
        "--revision", str(boundary["brief_revision"]),
    ])
    assert again.exit_code == 0, (again.output, again.exception)
    memo = json.loads(again.stdout)
    assert len(memo["rounds"]) == 2 and len(provider.calls) == 4
    [instructions] = set(options["system_message"] for _, _, options in provider.calls)
    assert 'top-level "citations" array' in instructions
    assert 'nonempty "citations" array containing at least one object' in instructions
    assert 'whose "field" is "rationale"' in instructions
    for round_ in memo["rounds"]:
        assert [row["status"] for row in round_["seats"]] == ["voted", "voted"]
        for row, line in zip(round_["seats"], sources.values(), strict=True):
            [citation] = row["source_citations"]
            assert citation["start"] == len("é\n".encode())
            assert citation["quote_sha256"] == hashlib.sha256(line.encode()).hexdigest()


@pytest.mark.parametrize("enabled", [True, False])
def test_next_council_round_privately_explains_a_rejected_citation(tmp_path, monkeypatch, enabled):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))
    profile = tmp_path / ".config" / "wairu" / "config.toml"
    profile.parent.mkdir(parents=True)
    profile.write_text("[wairu.council]\ninclude_prior_citation_feedback = true\n")
    (tmp_path / "first.txt").write_text("First checked fact\n")
    (tmp_path / "second.txt").write_text("Second checked fact\n")
    prompts = {"first": [], "second": []}
    rejected = "This quotation was never granted."

    def answer(brief, target):
        instance, model = target.split("#")[0].split(":")
        name = "first" if model == "a" else "second"
        prompts[name].append(brief)
        [passage] = brief["source_passages"]
        fact = "First checked fact" if name == "first" else "Second checked fact"
        quote = rejected if name == "first" and len(prompts[name]) == 1 else fact
        ballot = {
            "choice": "A", "rationale": "The granted evidence supports A.",
            "strongest_objection": "The evidence has limited scope.", "verification": "Check the granted passage.",
            "citations": [{"field": "rationale", "entry_id": passage["entry_id"], "quote": quote}],
        }
        return json.dumps(ballot), SimpleNamespace(
            provider=instance, configured_instance=instance, model=model,
            prompt_tokens=5, completion_tokens=5, total_tokens=10,
        )

    flags = ("--no-prior-citation-feedback",) if not enabled else ()
    opened, provider = run_council(
        tmp_path, monkeypatch, ["first=p/a", "second=q/b"], {"p:a#p": answer, "q:b#q": answer},
        "--source-workspace", "--require-citations", "--review-between-rounds",
        "--max-rounds", "2", "--cite", "first=first.txt:1-1", "--cite", "second=second.txt:1-1", *flags,
    )
    assert opened.exit_code == 0, opened.output
    first_round = json.loads(opened.stdout)
    assert first_round["generation_policy"].get("include_prior_citation_feedback", False) is enabled
    assert first_round["rounds"][0]["seats"][0]["completion_issue"] == "invalid_citation"
    assert len(provider.calls) == 2

    profile.write_text("[wairu.council]\ninclude_prior_citation_feedback = false\n")
    boundary = first_round["boundary"]
    result = CliRunner().invoke(app, [
        "council", "review", first_round["council_id"], "pass", "--seal", str(boundary["seal_seq"]),
        "--revision", str(boundary["brief_revision"]),
    ])
    assert result.exit_code == 0, result.output
    memo = json.loads(result.stdout)
    assert len(provider.calls) == 4
    assert [seat["status"] for seat in memo["seats"]] == ["voted", "voted"]
    first, second = (prompts[name][1] for name in ("first", "second"))
    assert "previous_citation_feedback" not in second
    assert rejected not in json.dumps(first) and rejected not in json.dumps(second)
    if enabled:
        feedback = first["previous_citation_feedback"]
        assert feedback["round"] == 1 and feedback["issue"] == "invalid_citation"
        assert feedback["instruction"].startswith("Citation 1 rejected.")
        assert memo["seats"][0]["previous_citation_feedback"] == feedback
    else:
        assert "previous_citation_feedback" not in first


def test_reviewed_council_keeps_its_admitted_ballot_field_limit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    profile = tmp_path / ".config" / "wairu" / "config.toml"
    profile.parent.mkdir(parents=True)
    profile.write_text("[wairu.council]\nballot_field_chars = 100\nballot_max_citations = 8\n")
    opened, provider = run_council(
        tmp_path, monkeypatch, ["first=p/a", "second=q/b"], {"p:a#p": ("A", "a"), "q:b#q": ("A", "b")},
        "--review-between-rounds", "--max-rounds", "2", "--ballot-field-chars", "64", "--ballot-max-citations", "2",
    )
    assert opened.exit_code == 0, opened.output
    first = json.loads(opened.stdout)
    assert first["generation_policy"]["ballot_field_chars"] == 64
    assert first["generation_policy"]["ballot_max_citations"] == 2
    profile.write_text("[wairu.council]\nballot_field_chars = 4\nballot_max_citations = 1\n")
    boundary = first["boundary"]
    result = CliRunner().invoke(app, [
        "council", "review", first["council_id"], "pass", "--seal", str(boundary["seal_seq"]),
        "--revision", str(boundary["brief_revision"]),
    ])
    assert result.exit_code == 0, result.output
    memo = json.loads(result.stdout)
    assert memo["generation_policy"]["ballot_field_chars"] == 64
    assert memo["generation_policy"]["ballot_max_citations"] == 2
    assert [row["status"] for row in memo["seats"]] == ["voted", "voted"]
    assert len(provider.calls) == 4
    assert all("64 characters" in json.loads(brief)["ballot_length_instruction"] for brief, _, _ in provider.calls)


def test_twenty_seat_council_seals_and_reopens_five_rounds(tmp_path, monkeypatch):
    from wairu.sessions.council_history import read_recorded_council_roster
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    seats = [f"reviewer{i}=p/m{i}" for i in range(20)]
    outcomes = {f"p:m{i}#p": ("A" if i < 12 else "B", f"m{i}") for i in range(20)}

    result, provider = run_council(tmp_path, monkeypatch, seats, outcomes, "--max-rounds", "5", "--record")

    assert result.exit_code == 0, (result.output, result.exception)
    memo = json.loads(result.stdout)
    assert len(memo["rounds"]) == 5 and memo["recommendation"] == "A"
    for round_number, round_result in enumerate(memo["rounds"]):
        assert round_result["votes"] == {"A": 12, "B": 8}
        briefs = {call[0] for call in provider.calls[20 * round_number:20 * (round_number + 1)]}
        brief, = briefs
        assert len(json.loads(brief).get("previous_round", [])) == (20 if round_number else 0)
    assert len(provider.calls) == 100

    roster = read_recorded_council_roster(default_journal(), str(tmp_path), memo["council_id"])
    assert roster.rounds == 5
    assert [seat.name for seat in roster.seats] == [f"reviewer{i}" for i in range(20)]


def test_unbudgeted_required_citations_keep_the_reviewed_vote_quorum(tmp_path, monkeypatch):
    from wairu.sessions.council_memo import read_council_memo
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    (tmp_path / "criterion.txt").write_text("Check the verifier before release.\n")

    def response(brief, target):
        route, _, instance = target.partition("#")
        provider, _, model = route.partition(":")
        ballot = {"choice": "A", "rationale": "Use the verifier.", "strongest_objection": "Cost",
                  "verification": "Run the check."}
        if model == "m1":
            [source] = brief["source_passages"]
            ballot["citations"] = [{
                "field": "rationale", "entry_id": source["entry_id"], "quote": "Check the verifier before release.",
            }]
        return json.dumps(ballot), SimpleNamespace(
            provider=provider, configured_instance=instance or None, model=model,
            prompt_tokens=10, completion_tokens=15, total_tokens=25,
        )

    result, client = run_council(
        tmp_path, monkeypatch, ["one=p/m1", "two=q/m2"],
        {target: response for target in ("p:m1", "p:m1#p", "q:m2", "q:m2#q")},
        "--require-citations", "--source-workspace", "--cite", "one=criterion.txt:1-1",
        "--cite", "two=criterion.txt:1-1", "--min-votes", "2",
    )
    assert result.exit_code == 0, (result.output, result.exception)
    memo = json.loads(result.stdout)
    assert memo["recommendation"] is None and memo["votes"] == {"A": 1, "B": 0}
    assert memo["citation_policy"] == "rationale-source-v1"
    assert memo["quorum"]["minimum_votes"] == 2
    assert [seat["status"] for seat in memo["seats"]] == ["voted", "invalid_ballot"]
    assert memo["seats"][1]["completion_issue"] == "citation_required"
    replay = CliRunner().invoke(app, ["council", "show", memo["council_id"]])
    assert replay.exit_code == 0 and json.loads(replay.stdout)["recommendation"] is None
    exported = read_council_memo(default_journal(), str(tmp_path), memo["council_id"], shareable=True)
    assert exported["citation_policy"] == memo["citation_policy"]
    assert len(client.calls) == 2


def test_required_passages_gate_ballots_and_survive_source_replacement(tmp_path, monkeypatch):
    from wairu.sessions.council_memo import read_council_memo
    from wairu.sessions.council_review import CITATION_COVERAGE_VERSION, CouncilReview
    from wairu.sessions.journal import default_journal

    pytest.importorskip("semantiscan.indexing.passage_stream")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "160")
    proof = tmp_path / "proof.txt"
    proof.write_text("vérifier passed\ncollector attached the draft\n")
    (tmp_path / "notes.txt").write_text("Optional notes.\n")
    runner = CliRunner()
    run = ["council", "run", "--question", "Did the draft reach the collector?", "--option", "A", "--option", "B",
           "--seat", "reviewer=p/a", "--seat", "observer=q/b", "--source-workspace", "--line-citations",
           "--review-between-rounds", "--max-rounds", "3",
           "--require-cite", "reviewer=proof.txt:1-1", "--require-cite", "reviewer=proof.txt:2-2",
           "--cite", "reviewer=notes.txt:1-1", "--cite", "observer=notes.txt:1-1"]
    quotes = None
    attempts = 0

    def vote(brief, target):
        nonlocal attempts, quotes
        sources = brief["source_passages"]
        def cite_row(row):
            excerpt = {"line": 1} if "lines" in row else {"quote": row["text"].splitlines()[0]}
            return {"field": "rationale", "entry_id": row["entry_id"], **excerpt}

        if target.startswith("p:"):
            attempts += 1
            primary, secondary = sorted((row for row in sources if row["source"] == "proof.txt"),
                                        key=lambda row: row["start"])
            optional = next(row for row in sources if row["source"] == "notes.txt")
            expected = [primary["entry_id"], secondary["entry_id"]]
            assert brief["required_rationale"] == expected
            assert "every listed entry_id" in brief["required_rationale_instruction"]
            quotes = expected
            citations = [cite_row(row) for row in (primary, secondary)]
            if attempts == 1:
                citations[1]["field"] = "strongest_objection"
                citations.append(cite_row(optional))
        else:
            assert "required_rationale" not in brief
            [optional] = sources
            citations = [cite_row(optional)]
        instance, _, model = target.split("#")[0].partition(":")
        return json.dumps({
            "choice": "A", "rationale": "Observed the release.", "strongest_objection": "Retention.",
            "verification": "Inspect the handoff.", "citations": citations,
        }), SimpleNamespace(provider=instance, configured_instance=instance, model=model,
                            prompt_tokens=3, completion_tokens=5, total_tokens=8)

    provider = Provider({route: vote for route in ("p:a#p", "q:b#q")})

    async def create(*args, **kwargs):
        return provider

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    impossible = runner.invoke(app, [*run, "--ballot-max-citations", "1", "--preview-roster"])
    assert impossible.exit_code == 2 and "Required rationale passages for reviewer" in impossible.output
    preview = runner.invoke(app, [*run, "--preview-roster"])
    assert preview.exit_code == 0, (preview.output, preview.exception)
    reviewed = json.loads(preview.stdout)
    evidence = reviewed["evidence_preview"]
    required = evidence["sources"]["required_rationale"]
    assert reviewed["roster_preview"]["required_rationale"] == required
    assert len(required["reviewer"]) == 2 and "observer" not in required
    overlap = runner.invoke(app, [*run, "--require-cite", "reviewer=proof.txt:1-2", "--preview-roster"])
    assert overlap.exit_code == 2 and "passages for reviewer overlap" in overlap.output
    escaped = runner.invoke(app, [*run, "--require-cite", "observer=" + required["reviewer"][0], "--preview-roster"])
    assert escaped.exit_code == 2 and "A required rationale entry must" in escaped.output
    named = list(run)
    at = named.index("reviewer=proof.txt:1-1")
    named[at - 1] = "--cite"
    named += ["--require-cite", "reviewer=" + required["reviewer"][0], "--preview-roster"]
    named_preview = runner.invoke(app, named)
    assert named_preview.exit_code == 0, named_preview.output
    named_requirements = json.loads(named_preview.stdout)["roster_preview"]["required_rationale"]
    assert named_requirements == required
    assert provider.calls == []
    result = runner.invoke(app, [*run, "--expect-roster", reviewed["roster_preview"]["sha256"],
                                 "--expect-evidence", evidence["sha256"]])
    assert result.exit_code == 0, (result.output, result.exception)
    opened = json.loads(result.stdout)
    identifier = opened["council_id"]
    assert opened["votes"] == {"A": 1, "B": 0}
    failed = next(seat for seat in opened["seats"] if seat["seat"] == "reviewer")
    assert failed["status"] == "invalid_ballot"
    assert failed["completion_issue"] == "citation_coverage_required"
    original = required["reviewer"]
    assert failed["missing_rationale_citations"] == [original[1]]

    boundary = opened["boundary"]
    passed = runner.invoke(app, ["council", "review", identifier, "pass", "--seal", str(boundary["seal_seq"]),
                                 "--revision", str(boundary["brief_revision"])])
    assert passed.exit_code == 0, (passed.output, passed.exception)
    second = json.loads(passed.stdout)
    assert second["votes"] == {"A": 2, "B": 0} and quotes == original

    proof.write_text("vérifier passed\ncollector retained the draft\n")
    compare = ["council", "inspect", identifier, "--allow-source", "proof.txt", "--allow-source", "notes.txt", "--json"]
    blocked = runner.invoke(app, compare)
    assert blocked.exit_code == 0, (blocked.output, blocked.exception)
    stranded = json.loads(blocked.stdout)
    assert stranded["stranded_rationale_requirements"] == ["reviewer"] and not stranded["refresh_arguments"]
    args = ["council", "review", identifier, "refresh", "--seal", str(stranded["seal_seq"]),
            "--revision", str(stranded["brief_revision"]), "--comparison", stranded["comparison_sha256"],
            "--allow-source", "proof.txt", "--allow-source", "notes.txt"]
    denied = runner.invoke(app, args)
    assert denied.exit_code == 2 and "explicitly replace each required passage" in denied.output
    assert len(provider.calls) == 4

    ready = runner.invoke(app, [*compare, "--replace", original[1] + "=2-2"])
    assert ready.exit_code == 0, (ready.output, ready.exception)
    refreshed = runner.invoke(app, ["council", *json.loads(ready.stdout)["refresh_arguments"]])
    assert refreshed.exit_code == 0, (refreshed.output, refreshed.exception)
    closed = json.loads(refreshed.stdout)
    assert closed["votes"] == {"A": 2, "B": 0} and len(provider.calls) == 5
    delivered = next(seat for seat in closed["seats"] if seat["seat"] == "reviewer")["source_delivery"]["entries"]
    assert set(quotes) <= set(delivered) and quotes[1] != original[1]
    assert closed["citation_policy"] == "rationale-required-passages-v1"
    journal = default_journal()
    events = list(journal.replay(str(tmp_path), "council", identifier))
    assert events[0]["body"]["version"] == CITATION_COVERAGE_VERSION
    replay = runner.invoke(app, ["council", "show", identifier])
    assert replay.exit_code == 0 and len(provider.calls) == 5
    exported = read_council_memo(journal, str(tmp_path), identifier, shareable=True)
    assert exported["citation_policy"] == closed["citation_policy"]
    assert "missing_rationale_citations" not in json.dumps(exported)
    poll = ["council", "poll", identifier, "handoff", "--question", "Still delivered?", "--option", "A",
            "--option", "B", "--reuse-evidence"]
    planned = runner.invoke(app, [*poll, "--preview"])
    assert planned.exit_code == 0, (planned.output, planned.exception)
    plan = json.loads(planned.stdout)
    assert plan["required_rationale"] == {"reviewer": quotes}
    opened_poll = runner.invoke(app, [*poll, "--expect-plan", plan["poll"]["sha256"]])
    assert opened_poll.exit_code == 0, (opened_poll.output, opened_poll.exception)
    assert json.loads(opened_poll.stdout)["citation_policy"] == closed["citation_policy"]
    returned = next(event["body"]["record"] for event in events if event["kind"] == "seat.returned"
                    and event["body"]["record"]["seat"] == "reviewer" and event["body"]["record"]["status"] == "voted")
    returned["source_citations"].pop()
    with pytest.raises(ValueError, match="omits required rationale passages"):
        CouncilReview(identifier, events)


def test_first_round_ballot_ranking_reveals_authors_only_after_a_complete_submission(tmp_path, monkeypatch):
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    result, provider = run_council(
        tmp_path, monkeypatch, ["advocate=secret-route/primary-model", "skeptic=other-route/second-model",
                               "missing=third-route/offline-model"],
        {"secret-route:primary-model#secret-route": ("A", "primary-model"),
         "other-route:second-model#other-route": (None, "second-model"),
         "third-route:offline-model#third-route": RuntimeError("offline")}, "--record",
    )
    assert result.exit_code == 0, (result.output, result.exception)
    memo = json.loads(result.stdout)
    ident = memo["council_id"]
    runner = CliRunner()
    before = list(default_journal().replay(str(tmp_path), "council", ident))
    args = ["council", "rank", ident, "--json"]
    preview = runner.invoke(app, args)
    assert preview.exit_code == 0, preview.output
    blind = json.loads(preview.stdout)
    assert blind["blind"] is True and blind["excluded"] == {"failed": 1}
    assert {row["status"] for row in blind["cards"]} == {"voted", "abstained"}
    assert {row["label"] for row in blind["cards"]} == {"A", "B"}
    assert all(value not in preview.stdout for value in ("secret-route", "primary-model", "skeptic", "advocate", '"seat"'))
    assert json.loads(runner.invoke(app, args).stdout) == blind
    assert not default_journal().streams(str(tmp_path), "council-ballot-ranking")
    for extra, message in [
        (["--order", "B,A", "--expect", "0" * 64], "preview digest changed"),
        (["--order", "A,A", "--expect", blind["review_sha256"]], "exactly once"),
        (["--order", "B,A", "--expect", blind["review_sha256"], "--session", "unrelated"], "owning session"),
    ]:
        refused = runner.invoke(app, [*args, *extra])
        assert refused.exit_code != 0 and message in " ".join(refused.output.replace("│", " ").split())
    assert not default_journal().streams(str(tmp_path), "council-ballot-ranking")

    submission = [*args, "--order", "B,A", "--expect", blind["review_sha256"], "--note", "Check the dissent."]
    result = runner.invoke(app, submission)
    assert result.exit_code == 0, result.output
    revealed = json.loads(result.stdout)
    assert revealed["blind"] is False and revealed["ranking"]["note"] == "Check the dissent."
    assert [(row["rank"], row["label"]) for row in revealed["cards"]] == [(1, "B"), (2, "A")]
    assert {row["choice"]: (row["seat"], row["resolved"]) for row in revealed["cards"]} == {
        "A": ("advocate", "secret-route:primary-model"), None: ("skeptic", "other-route:second-model"),
    }
    assert json.loads(runner.invoke(app, args).stdout) == json.loads(runner.invoke(app, submission).stdout) == revealed
    duplicate = runner.invoke(app, [*args, "--order", "A,B", "--expect", blind["review_sha256"]])
    assert duplicate.exit_code != 0 and "already has a ranking" in duplicate.output
    assert list(default_journal().replay(str(tmp_path), "council", ident)) == before
    assert len(provider.calls) == 3


def test_mismatch_failure_and_abstention_cannot_vote(tmp_path, monkeypatch):
    from llmcore.exceptions import ProviderError

    from wairu.cli.commands.council import format_memo
    from wairu.sessions.council_memo import format_council_memo, read_council_memo
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    detail = "private exception body fixture"
    result, _ = run_council(
        tmp_path,
        monkeypatch,
        ["one=p/a", "two=p/b", "three=p/c"],
        {"p:a#p": ("A", "fallback"), "p:b#p": ProviderError("p", detail, status_code=401), "p:c#p": (None, "c")},
        "--record",
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert [s["status"] for s in report["seats"]] == ["route_mismatch", "failed", "abstained"]
    assert report["recommendation"] is None and report["votes"] == {"A": 0, "B": 0}
    rendered = format_memo(report)
    assert "one (p:a) · route_mismatch\n  Served by p · p:fallback" in rendered
    assert rendered.count("Served by") == 2
    assert "two (p:b) · failed\n  Provider diagnosis · Authentication rejected (HTTP 401)" in rendered
    assert detail not in result.stdout and detail not in rendered
    scope = default_journal(), str(tmp_path), report["council_id"]
    memo = read_council_memo(*scope)
    failed = memo["rounds"][0]["seats"][1]
    assert failed["provider_failure"] == {"kind": "authentication", "status_code": 401}
    assert "Authentication rejected (HTTP 401). Check /auth" in format_council_memo(memo)
    public = read_council_memo(*scope, shareable=True)
    assert public["rounds"][0]["seats"][1]["status"] == "failed"
    assert "provider_failure" not in json.dumps(public)


def test_council_memo_keeps_a_facilitator_timeout_with_its_round(tmp_path, monkeypatch):
    from wairu.cli.commands.council import format_memo
    from wairu.sessions.council_memo import format_council_memo, read_council_memo
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    result, _ = run_council(
        tmp_path, monkeypatch, ["one=p/a", "two=q/b"],
        {"p:a#p": ("A", "a"), "q:b#q": ("B", "b"), "p:mod#p": TimeoutError("private timeout details")},
        "--max-rounds", "2", "--facilitator", "p/mod", "--order", "facilitator", "--record",
    )
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(result.stdout)
    assert report["recommendation"] is None and report["votes"] == {"A": 1, "B": 1}
    assert report["facilitation"]["status"] == "timed_out"
    assert "Facilitator p:mod · timed_out\n  Provider diagnosis · Model request timed out" in format_memo(report)
    memo = read_council_memo(default_journal(), str(tmp_path), report["council_id"])
    assert memo["rounds"][1]["facilitator_failure"] == {"kind": "transport_timeout"}
    assert "Model request timed out" in format_council_memo(memo) and "private timeout details" not in result.stdout


async def test_council_seat_deadline_covers_preparation(monkeypatch):
    from wairu.sessions import council

    entered = False

    async def prepare(*args, **kwargs):
        nonlocal entered
        entered = True
        await asyncio.Future()

    class PreflightProvider:
        async def chat_with_usage(self, *args, **kwargs):
            pytest.fail("An expired seat must never dispatch after preparation")

    monkeypatch.setattr(council, "_size_seat_generation", prepare)
    report = await council._ask(
        PreflightProvider(), council.Seat.from_spec("reviewer=provider:model"), "brief", "role", 0.02,
        generation_policy=council.council_generation_policy(context_preflight=True),
    )
    assert entered and report["status"] == "timed_out"
    assert report["provider_diagnostics"]["failure"] == {"kind": "transport_timeout", "timeout_scope": "seat"}


def test_repeated_route_cannot_supply_two_distinct_supporters(tmp_path, monkeypatch):
    result, _ = run_council(tmp_path, monkeypatch, ["one=p/m", "two=p/m"], {"p:m": ("A", "m")})
    assert result.exit_code == 0
    assert json.loads(result.stdout)["recommendation"] is None


def test_effort_is_bound_to_the_preview_without_creating_another_model_identity(tmp_path, monkeypatch):
    from llmcore.model_cards.schema import ModelCard

    backend = SimpleNamespace(
        get_name=lambda: "p", get_supported_parameters=lambda _: {"effort": {"enum": ["low", "high", "max"]}},
    )
    card = ModelCard(provider="p", model_id="m", model_type="chat", capabilities={"reasoning": True})
    monkeypatch.setattr(Provider, "get_available_providers", lambda _: ["p"], raising=False)
    monkeypatch.setattr(Provider, "get_provider", lambda *args: backend, raising=False)
    monkeypatch.setattr(Provider, "get_model_card", lambda *args: card, raising=False)
    specs = ["one=p:m?effort=max", "two=p/m?effort=high"]
    outcomes = {"p:m#p?effort=max": ("A", "m"), "p:m#p?effort=high": ("A", "m"),
                "p:m#p?effort=low": lambda brief, _: moderator_reply(brief, "p:m", [])}
    flags = ["--max-rounds", "2", "--facilitator", "p:m?effort=low"]
    preview, provider = run_council(tmp_path, monkeypatch, specs, outcomes, *flags, "--preview-roster")
    assert preview.exit_code == 0, (preview.output, preview.exception)
    roster = json.loads(preview.stdout)["roster_preview"]
    assert roster["distinct_adapter_models"] == 1 and not provider.calls
    assert [row["effort"] for row in roster["seats"]] == ["max", "high", "low"]

    checked = [*flags, "--expect-roster", roster["sha256"]]
    changed, provider = run_council(tmp_path, monkeypatch, [specs[0], "two=p:m?effort=max"], outcomes, *checked)
    assert changed.exit_code != 0 and "Preview the roster again" in changed.output and not provider.calls
    result, provider = run_council(tmp_path, monkeypatch, specs, outcomes, *checked)
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(result.stdout)
    assert report["votes"] == {"A": 2, "B": 0} and report["recommendation"] is None
    assert report["facilitation"]["status"] == "published" and report["facilitation"]["requested"] == "p:m?effort=low"
    assert {target for _, target, _ in provider.calls} == set(outcomes)


def test_preset_file_sources_stay_with_the_admitted_roster(tmp_path, monkeypatch):
    from llmcore.model_cards.schema import ModelCard

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    user = tmp_path / "home" / ".config" / "wairu" / "config.toml"
    user.parent.mkdir(parents=True)
    user.write_text('[wairu.council.presets.review]\nrevision = 1\nseats = ["lead=p:m", "peer=q:n"]\n'
                    '[wairu.council.presets.review.roles]\nlead = "wairu/council/roles/maintainer"\n')
    profile = tmp_path / "review.toml"
    canary = "C6_SYNTHETIC_PROVIDER_KEY"
    profile.write_text('[wairu.council.presets.review]\nrevision = 2\n'
                       'seats = ["lead=p:m?effort=high", "peer=q:n"]\n'
                       f'[providers.unrelated]\napi_key = "{canary}"\n')
    provider = Provider({"p:m#p?effort=high": ("A", "m"), "q:n#q": ("A", "n")})
    backend = SimpleNamespace(get_name=lambda: "p", get_supported_parameters=lambda _: {"effort": {"enum": ["high", "low"]}})
    card = ModelCard(provider="p", model_id="m", model_type="chat", capabilities={"reasoning": True})
    monkeypatch.setattr(provider, "get_available_providers", lambda: ["p", "q"], raising=False)
    monkeypatch.setattr(provider, "get_provider", lambda *_: backend, raising=False)
    monkeypatch.setattr(provider, "get_model_card", lambda *_: card, raising=False)

    async def create(*args, **kwargs):
        return provider

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    runner = CliRunner()

    def invoke(*args):
        run = runner.invoke(app, ["--config", str(profile), "council", *args])
        assert run.exit_code == 0, (run.output, run.exception)
        assert canary not in run.output and str(user) not in run.output
        return json.loads(run.stdout)

    [preset] = invoke("presets", "review")
    origins = preset["preset_sources"]
    assert origins["preset_sha256"] == preset["sha256"]
    assert origins["fields"] == [
        {"path": ["revision"], "source": "cli"},
        {"path": ["roles", "lead"], "source": "user"},
        {"path": ["seats"], "source": "cli"},
    ]
    flags = ("run", "--preset", "review", "--question", "Which migration?", "--option", "A", "--option", "B", "--record")
    preview = invoke(*flags, "--preview-roster")
    assert preview["preset_sources"] == origins and not provider.calls
    result = invoke(*flags, "--expect-roster", preview["roster_preview"]["sha256"])
    ident = result["council_id"]
    assert result["preset_sources"] == origins
    assert [target for _, target, _ in provider.calls] == ["p:m#p?effort=high", "q:n#q"]
    from wairu.sessions.council_presets import validate_preset_sources

    with pytest.raises(ValueError, match="Invalid council preset source field"):
        validate_preset_sources(result["preset"], {**origins, "fields": [
            {"path": ["providers", "unrelated", "api_key"], "source": "cli"},
        ]})
    profile.write_text("")
    [changed] = invoke("presets", "review")
    assert changed["sha256"] != origins["preset_sha256"]
    assert all(field["source"] == "user" for field in changed["preset_sources"]["fields"])
    assert invoke("show", ident)["preset_sources"] == origins
    assert invoke("usage", ident, "--attempts")["preset_sources"] == origins
    assert invoke("resume", ident)["preset_sources"] == origins
    assert len(provider.calls) == 2


def test_invalid_roster_makes_no_calls(tmp_path, monkeypatch):
    result, provider = run_council(tmp_path, monkeypatch, ["one=p/a", "one=p/b"], {})
    assert result.exit_code != 0 and not provider.calls


def test_voting_order_binds_the_preview_and_preset(tmp_path, monkeypatch):
    from wairu.sessions.council_presets import resolve_preset, restore_preset

    specs = ["one=p/a", "two=q/b"]
    outcomes = {"p:a#p": ("A", "a"), "q:b#q": ("A", "b")}
    concurrent, _ = run_council(tmp_path, monkeypatch, specs, outcomes, "--preview-roster")
    fixed, provider = run_council(tmp_path, monkeypatch, specs, outcomes, "--preview-roster", "--order", "fixed")
    assert concurrent.exit_code == fixed.exit_code == 0 and not provider.calls
    baseline, ordered = (json.loads(result.stdout)["roster_preview"] for result in (concurrent, fixed))
    assert "order" not in baseline and ordered["order"] == "fixed" and ordered["sha256"] != baseline["sha256"]
    checked = ["--expect-roster", ordered["sha256"]]
    for seats, flags in [(specs, []), (specs[::-1], ["--order", "fixed"])]:
        stale, provider = run_council(tmp_path, monkeypatch, seats, outcomes, *checked, *flags)
        assert stale.exit_code == 2 and "voting order or knowledge differs" in stale.output and not provider.calls
    run, provider = run_council(tmp_path, monkeypatch, specs, outcomes, *checked, "--order", "fixed")
    assert run.exit_code == 0, (run.output, run.exception)
    assert json.loads(run.stdout)["order"] == "fixed"
    assert [target for _, target, _ in provider.calls] == list(outcomes)
    assert len({brief for brief, _, _ in provider.calls}) == 1

    preset = {"revision": 1, "seats": specs}
    section = {"presets": {"team": preset}}
    original = resolve_preset(section, "team").snapshot()
    preset["order"] = "concurrent"
    assert resolve_preset(section, "team").snapshot() == original
    preset["order"] = "fixed"
    snapshot = resolve_preset(section, "team").snapshot()
    assert snapshot["sha256"] != original["sha256"] and restore_preset(snapshot).order == "fixed"
    preset["order"] = "secretary"
    with pytest.raises(ValueError, match="concurrent, fixed or facilitator"):
        resolve_preset(section, "team")


def test_saved_council_presets_are_profile_scoped_and_preserve_the_roster(tmp_path, monkeypatch):
    from wairu.sessions.council_presets import (
        council_presets_for_profile, forget_council_preset, resolve_preset, save_council_preset,
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    profile = tmp_path / "review.toml"
    original = b'[wairu.council.presets.configured]\nrevision = 1\nseats = ["a=p/m", "b=q/n"]\n'
    profile.write_bytes(original)
    settings = {
        "revision": 1, "seats": ["reader=p/team/model?effort=high", "critic=q/model"],
        "max_rounds": 2, "facilitator": "q/helper", "roles": {"critic": "review/verifier"},
        "order": "facilitator", "knowledge": "latest",
    }
    saved = save_council_preset(profile, "review.team", settings)
    assert save_council_preset(profile, "review.team", settings).snapshot() == saved.snapshot()
    with pytest.raises(ValueError, match="already exists"):
        save_council_preset(profile, "review.team", {**settings, "revision": 2})
    with pytest.raises(ValueError, match="already configured"):
        save_council_preset(profile, "configured", settings)
    assert not council_presets_for_profile(tmp_path / "another.toml", {})["presets"]
    merged = council_presets_for_profile(profile, {})
    assert resolve_preset(merged, f"review.team@{saved.snapshot()['sha256']}").settings() == settings
    overridden = council_presets_for_profile(profile, {"presets": {"review.team": {**settings, "revision": 2}}})
    assert resolve_preset(overridden, "review.team").revision == 2
    forget_council_preset(profile, "review.team")
    with pytest.raises(ValueError, match="Unknown council preset"):
        resolve_preset(council_presets_for_profile(profile, {}), "review.team")
    assert profile.read_bytes() == original


def test_latest_knowledge_binds_the_roster_and_preset(tmp_path, monkeypatch):
    from wairu.sessions.council_presets import resolve_preset, restore_preset

    specs = ["one=p/a", "two=q/b"]
    outcomes = {"p:a#p": ("A", "a"), "q:b#q": ("B", "b")}
    latest = ["--knowledge", "latest"]
    invalid, provider = run_council(tmp_path, monkeypatch, specs, outcomes, *latest)
    assert invalid.exit_code == 2 and "requires fixed voting order" in invalid.output and not provider.calls
    fixed = ["--order", "fixed"]
    preview, provider = run_council(tmp_path, monkeypatch, specs, outcomes, *fixed, *latest, "--preview-roster")
    assert preview.exit_code == 0 and not provider.calls
    roster = json.loads(preview.stdout)["roster_preview"]
    assert roster["knowledge"] == "latest"
    stale, provider = run_council(tmp_path, monkeypatch, specs, outcomes, *fixed, "--expect-roster", roster["sha256"])
    assert stale.exit_code == 2 and "knowledge differs" in stale.output and not provider.calls
    run, provider = run_council(tmp_path, monkeypatch, specs, outcomes, *fixed, *latest, "--expect-roster", roster["sha256"])
    assert run.exit_code == 0, (run.output, run.exception)
    assert json.loads(run.stdout)["publication"] == "latest"
    one, two = [json.loads(brief) for brief, _, _ in provider.calls]
    assert one["earlier_ballots"] == [] and two["earlier_ballots"][0]["ballot"]["choice"] == "A"

    section = {"presets": {"review": {"revision": 1, "seats": specs, "order": "fixed", "knowledge": "latest"}}}
    preset = resolve_preset(section, "review")
    assert restore_preset(preset.snapshot()).knowledge == "latest"


@pytest.mark.parametrize("proposed,source", [(["two", "one"], "facilitator"), (["two", "two"], "roster"),
                                              (["two", "outside"], "roster"), (["two"], "roster")])
def test_facilitator_order_keeps_the_enrolled_roster(tmp_path, monkeypatch, proposed, source):
    def facilitator(brief, target):
        assert [row["seat"] for row in brief["previous_round"]] == ["one", "two"]
        return json.dumps({"order": proposed, "reason": "Let the objection lead.", "challenges": []}), SimpleNamespace(
            provider="p", configured_instance="p", model="mod", prompt_tokens=5, completion_tokens=5, total_tokens=10,
        )

    seats = ["one=p/a", "two=q/b"]
    outcomes = {"p:a#p": ("A", "a"), "q:b#q": ("B", "b"), "p:mod#p": facilitator}
    invalid, provider = run_council(tmp_path, monkeypatch, seats, outcomes, "--order", "facilitator")
    assert invalid.exit_code == 2 and "requires a facilitator" in invalid.output and not provider.calls
    result, provider = run_council(
        tmp_path, monkeypatch, seats, outcomes, "--order", "facilitator", "--max-rounds", "2", "--facilitator", "p/mod",
    )
    assert result.exit_code == 0, (result.output, result.exception)
    memo = json.loads(result.stdout)
    assert memo["rounds"][0]["voting_order"] == {"seats": ["one", "two"], "source": "roster", "reason": "opening_round"}
    assert [row["seat"] for row in memo["seats"]] == ["one", "two"]
    expected = ["two", "one"] if source == "facilitator" else ["one", "two"]
    assert memo["voting_order"] == {"seats": expected, "source": source,
                                    "reason": "Let the objection lead." if source == "facilitator" else "invalid_order"}
    calls = [target for _, target, _ in provider.calls]
    assert calls == ["p:a#p", "q:b#q", "p:mod#p", *(["q:b#q", "p:a#p"] if source == "facilitator" else ["p:a#p", "q:b#q"])]


def test_facilitator_order_uses_roster_when_all_ballots_are_private(tmp_path, monkeypatch):
    import subprocess

    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    subprocess.run(["git", "init", "-q"], check=True)
    for name in ("one", "two"):
        (tmp_path / name).write_text(f"Only for {name}.\n")
    result, provider = run_council(
        tmp_path, monkeypatch, ["one=p/a", "two=q/b"], {"p:a#p": ("A", "a"), "q:b#q": ("A", "b")},
        "--order", "facilitator", "--max-rounds", "2", "--facilitator", "p/mod",
        "--source-workspace", "--cite", "one=one:1-1", "--cite", "two=two:1-1",
    )
    assert result.exit_code == 0, (result.output, result.exception)
    memo = json.loads(result.stdout)
    assert memo["voting_order"] == {"seats": ["one", "two"], "source": "roster", "reason": "no_source_ballots"}
    assert [target for _, target, _ in provider.calls] == ["p:a#p", "q:b#q"] * 2


@pytest.mark.parametrize("workspace", [False, True], ids=["git", "workspace"])
def test_json_pointer_evidence_keeps_the_field_and_its_byte_offsets(tmp_path, monkeypatch, workspace):
    pytest.importorskip("semantiscan.indexing.passage_stream")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))

    def git(*args):
        subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Fixture", "-c", "user.email=test@invalid", *args],
            check=True, capture_output=True,
        )

    git("init", "-q")
    source = tmp_path / "config.json"
    value = '"São\\u0020Paulo"'
    original = f'{{"outro":"☂",\r\n "a/b~c": [{value}]}}\r\n'.encode()
    expected_source = original
    source.write_bytes(original)
    git("add", "config.json")
    git("commit", "-qm", "original")
    pointer = "/a~1b~0c/0"
    flags = ["--cite-json", f"one=config.json#{pointer}", "--review-between-rounds", "--max-rounds", "2"]
    if workspace:
        flags.append("--source-workspace")
    seats = ["one=p/a", "two=q/b"]

    def cite_value(brief, _):
        [passage] = brief["source_passages"]
        assert passage["json_pointer"] == pointer and passage["text"] == value
        assert expected_source[passage["start"]:passage["end"]] == value.encode()
        return json.dumps({"choice": "A", "rationale": "One value", "strongest_objection": "Cost",
                           "verification": "Check it", "citations": [
                               {"field": "rationale", "entry_id": passage["entry_id"], "quote": "São"},
                           ]}), SimpleNamespace(provider="p", configured_instance="p", model="a", prompt_tokens=5,
                                                completion_tokens=5, total_tokens=10)

    outcomes = {"p:a#p": cite_value, "q:b#q": ("A", "b")}
    result, provider = run_council(tmp_path, monkeypatch, seats, outcomes, *flags, "--preview-roster")
    assert result.exit_code == 0 and not provider.calls, (result.output, result.exception)
    preview = json.loads(result.stdout)["evidence_preview"]
    [entry] = preview["sources"]["entries"].values()
    assert entry["json_pointer"] == pointer and "text" not in entry
    result, provider = run_council(tmp_path, monkeypatch, seats, outcomes, *flags, "--expect-evidence", preview["sha256"])
    assert result.exit_code == 0, (result.output, result.exception)
    identifier = json.loads(result.stdout)["council_id"]
    [other] = [json.loads(wire) for wire, target, _ in provider.calls if target == "q:b#q"]
    assert other["source_passages"] == []

    def compare(grant):
        args = ["council", "sources", identifier, "--show-passages"]
        result = CliRunner().invoke(app, args + (["--allow-source", "config.json"] if grant else []))
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.stdout)

    for selected, status in ((value, "reanchored"), ('"changed"', "changed"), (None, "missing")):
        field = f', "a/b~c": [{selected}]' if selected is not None else ""
        current = f'{{"decoy":{value}{field}}}'.encode()
        source.write_bytes(current)
        if not workspace:
            git("commit", "-qam", status)
        report = compare(True)
        [compared] = report["entries"]
        assert compared["json_pointer"] == pointer and compared["status"] == status
        [claim] = report["seats"][0]["cited_claims"]
        assert claim["status"] == status
        if status == "reanchored":
            assert compared["start"] == current.rindex(value.encode())
            assert current[claim["start"]:claim["end"]] == "São".encode()
            successor = report["passages"][compared["successor_id"]]
            assert successor["json_pointer"] == pointer and claim["in_successor"]
        else:
            assert "successor_id" not in compared and not claim["in_successor"]
    source.write_bytes(b'{"a/b~c": [], "a/b~c": []}')
    if not workspace:
        git("commit", "-qam", "duplicate keys")
    [invalid] = compare(True)["entries"]
    assert invalid["status"] == "unverifiable" and "successor_id" not in invalid
    report = compare(False)
    [withheld] = report["entries"]
    assert withheld["status"] == "withdrawn"
    assert "json_pointer" not in withheld and "source" not in withheld and report["passages"] == {}

    expected_source = f'{{"a/b~c":[{value}]}}'.encode()
    source.write_bytes(expected_source)
    if not workspace:
        git("commit", "-qam", "move the field back")
    snapshot = CliRunner().invoke(app, ["council", "inspect", identifier, "--allow-source", "config.json", "--json"])
    assert snapshot.exit_code == 0, (snapshot.output, snapshot.exception)
    inspected = json.loads(snapshot.stdout)
    assert any(row.get("json_pointer") == pointer for row in inspected["rows"])
    result = CliRunner().invoke(app, ["council", *inspected["refresh_arguments"]])
    assert result.exit_code == 0, (result.output, result.exception)
    final = json.loads(result.stdout)
    assert len(final["rounds"]) == 2 and final["seats"][1]["carried_from"]["round"] == 1
    assert len(provider.calls) == 3 and provider.calls[-1][1] == "p:a#p"

    poll_args = ["council", "poll", identifier, "verify", "--question", "Still valid?", "--option", "A", "--option", "B"]
    poll_args.extend(["--cite-json", f"one=config.json#{pointer}"])
    if workspace:
        poll_args.append("--source-workspace")
    poll = CliRunner().invoke(app, [*poll_args, "--preview"])
    assert poll.exit_code == 0, (poll.output, poll.exception)
    plan = json.loads(poll.stdout)
    assert len(plan["source_grants"]["one"]) == 1 and plan["source_grants"]["two"] == []
    assert plan["poll"]["packet_sha256"]
    poll = CliRunner().invoke(app, [*poll_args, "--expect-plan", plan["poll"]["sha256"]])
    assert poll.exit_code == 0, (poll.output, poll.exception)
    assert json.loads(poll.stdout)["poll"] == plan["poll"]


@pytest.mark.parametrize("workspace", [False, True], ids=["git", "workspace"])
def test_json_pointer_replacement_rechecks_and_seals_the_selected_value(tmp_path, monkeypatch, workspace):
    pytest.importorskip("semantiscan.indexing.passage_stream")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))

    def git(*args):
        subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Fixture", "-c", "user.email=test@invalid", *args],
            check=True, capture_output=True,
        )

    git("init", "-q")
    source = tmp_path / "config.json"
    original_value = '{"name":"São","limit":4}'
    updated_value = '{"enabled":true,"name":"São","limit":5}'
    source.write_text(f'{{"policy":{original_value},"private":"unrelated"}}', encoding="utf-8")
    git("add", "config.json")
    git("commit", "-qm", "original")
    flags = ["--cite-json", "one=config.json#/policy", "--review-between-rounds", "--max-rounds", "2"]
    if workspace:
        flags.append("--source-workspace")

    delivered = []

    def vote(brief, _):
        [passage] = brief["source_passages"]
        delivered.append(passage)
        return json.dumps({"choice": "A", "rationale": "Scoped value", "strongest_objection": "Cost",
                           "verification": "Check it", "citations": [
                               {"field": "rationale", "entry_id": passage["entry_id"], "quote": "São"},
                           ]}), SimpleNamespace(provider="p", configured_instance="p", model="a", prompt_tokens=5,
                                                completion_tokens=5, total_tokens=10)

    result, provider = run_council(tmp_path, monkeypatch, ["one=p/a", "two=q/b"],
                                   {"p:a#p": vote, "q:b#q": ("A", "b")}, *flags)
    assert result.exit_code == 0, (result.output, result.exception)
    identifier = json.loads(result.stdout)["council_id"]
    [original] = delivered
    assert original["text"] == original_value
    key = original["entry_id"]
    updated = f'{{"private":"São decoy","policy":{updated_value},"spare":{{"name":"São"}}}}'.encode()
    source.write_bytes(updated)
    if not workspace:
        git("commit", "-qam", "update the policy")

    def sources(*args, grant=True):
        scope = ["--allow-source", "config.json"] if grant else []
        return CliRunner().invoke(app, ["council", "sources", identifier, *scope, *args])

    comparison = sources()
    assert comparison.exit_code == 0, (comparison.output, comparison.exception)
    changed = json.loads(comparison.stdout)
    assert changed["entries"][0]["status"] == "changed"
    [claim] = changed["seats"][0]["cited_claims"]
    assert claim["status"] == "reanchored" and not claim["in_successor"]
    assert updated[claim["start"]:claim["end"]] == "São".encode()
    assert claim["start"] == updated.index("São".encode(), updated.index(b'"policy"'))

    alternative = sources("--replace", f"{key}=#/spare", "--show-passages")
    assert alternative.exit_code == 0, (alternative.output, alternative.exception)
    other = json.loads(alternative.stdout)
    [proposal] = other["entries"]
    assert proposal["successor_json_pointer"] == "/spare"
    assert other["passages"][proposal["successor_id"]]["text"] == '{"name":"São"}'
    assert not other["seats"][0]["cited_claims"][0]["in_successor"]

    root = sources("--replace", f"{key}=#", "--show-passages")
    assert root.exit_code == 0, (root.output, root.exception)
    root_report = json.loads(root.stdout)
    [proposal] = root_report["entries"]
    assert proposal["successor_json_pointer"] == ""
    assert root_report["passages"][proposal["successor_id"]]["text"] == updated.decode()

    replacement = ["--replace", f"{key}=#/policy"]
    unauthorized = sources(*replacement, grant=False)
    assert unauthorized.exit_code == 2 and "Replacement requires a unique entry" in unauthorized.output, unauthorized.output
    missing = sources("--replace", f"{key}=#/missing")
    assert missing.exit_code == 2 and "JSON replacement could not be resolved" in missing.output, missing.output
    duplicate = sources(*replacement, *replacement)
    assert duplicate.exit_code == 2 and "unique entry" in duplicate.output

    baseline = CliRunner().invoke(app, ["council", "inspect", identifier, "--allow-source", "config.json", "--json"])
    assert baseline.exit_code == 0, (baseline.output, baseline.exception)
    command = json.loads(baseline.stdout)["replacement_preview_arguments"]
    expected = ["inspect", identifier, "--round", "1"]
    if not workspace:
        expected.extend(("--against", changed["compared_commit"]))
    assert command == [*expected, "--allow-source", "config.json"]
    snapshot = CliRunner().invoke(app, ["council", *command, "--json", *replacement])
    assert snapshot.exit_code == 0, (snapshot.output, snapshot.exception)
    inspected = json.loads(snapshot.stdout)
    [row] = inspected["rows"]
    assert row["original"]["text"] == original_value and row["proposed"]["text"] == updated_value
    assert row["in_successor"] and row["proposed_quote"] == {k: claim[k] for k in ("start", "end")}
    refresh = ["council", *inspected["refresh_arguments"]]
    assert refresh[-2:] == replacement and len(provider.calls) == 2

    source.write_bytes(updated.replace(b'"limit":5', b'"limit":6'))
    if workspace:
        stale = CliRunner().invoke(app, refresh)
        assert stale.exit_code == 2 and "Source comparison changed" in stale.output and len(provider.calls) == 2
        source.write_bytes(updated)
    else:
        git("commit", "-qam", "move HEAD after the preview")
    result = CliRunner().invoke(app, refresh)
    assert result.exit_code == 0, (result.output, result.exception)
    assert len(provider.calls) == 3 and provider.calls[-1][1] == "p:a#p"
    assert delivered[-1]["json_pointer"] == "/policy" and delivered[-1]["text"] == updated_value

    archive = CliRunner().invoke(app, ["council", "inspect", identifier, "--round", "2", "--recorded",
                                      "--allow-source", "config.json", "--json"])
    assert archive.exit_code == 0, (archive.output, archive.exception)
    [archived] = json.loads(archive.stdout)["rows"]
    assert archived["original"]["json_pointer"] == "/policy" and archived["original"]["text"] == updated_value


@pytest.mark.parametrize("field_bytes", [0, 8])
def test_latest_ballots_keep_transitive_source_grants(tmp_path, monkeypatch, field_bytes):
    import subprocess

    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    subprocess.run(["git", "init", "-q"], check=True)
    secret = "PRIVATE_EVIDENCE_FOR_FIRST_TWO_VOTERS"
    (tmp_path / "private.txt").write_text(secret + "\n")
    capture = tmp_path / "ballots.jsonl"

    def echo(brief, target):
        route, _, instance = target.partition("#")
        provider, _, model = route.partition(":")
        if target == "q:b#q":
            rationale = brief["earlier_ballots"][0]["ballot"]["rationale"]
        else:
            rationale = brief["source_passages"][0]["text"].strip()
        return json.dumps({"choice": "A", "rationale": rationale, "strongest_objection": "Cost",
                           "verification": "Check it"}), SimpleNamespace(
            provider=provider, configured_instance=instance, model=model,
            prompt_tokens=5, completion_tokens=5, total_tokens=10,
        )

    run, provider = run_council(
        tmp_path, monkeypatch, ["one=p/a", "two=q/b", "three=t/c"],
        {"p:a#p": echo, "q:b#q": echo, "t:c#t": ("B", "c")},
        "--source-workspace", "--cite", "one=private.txt:1-1", "--cite", "two=private.txt:1-1",
        "--order", "fixed", "--knowledge", "latest", "--max-rounds", "2", "--trace-file", str(capture),
        "--prior-ballot-field-bytes", str(field_bytes), "--peer-ballot-field-bytes", str(field_bytes),
    )
    assert run.exit_code == 0, (run.output, run.exception)
    memo = json.loads(run.stdout)
    first, second, *_ = memo["rounds"][0]["seats"]
    assert first["ballot"]["rationale"] == secret
    assert second["ballot"]["rationale"] == (secret[:field_bytes] if field_bytes else secret)
    assert len(provider.calls) == 6
    for wire, target, _ in provider.calls:
        brief = json.loads(wire)
        if field_bytes and "previous_round" in brief and target == "q:b#q":
            prior, *_ = brief["previous_round"]
            assert prior["ballot"]["rationale"] == secret[:field_bytes]
            assert prior["omitted_narrative_bytes"]["rationale"] == len(secret) - field_bytes
            assert brief["earlier_ballots"][0]["ballot"]["rationale"] == secret[:field_bytes]
        if target == "q:b#q" and not field_bytes:
            assert brief["earlier_ballots"][0]["ballot"]["rationale"] == secret
        if target == "t:c#t":
            assert "PRIVATE_" not in wire
            withheld = [{"seat": name, "status": "withheld", "ballot": None} for name in ("one", "two")]
            assert brief["earlier_ballots"] == withheld and brief["source_passages"] == []
            if "previous_round" in brief:
                assert brief["previous_round"][:2] == withheld
                assert brief["visible_prior_round_tally"] == {"votes": {"B": 1}, "non_votes": {"withheld": 2}}
    trace = CliRunner().invoke(app, ["trace", "timeline", str(capture)])
    assert trace.exit_code == 0 and secret not in trace.stdout, (trace.output, trace.exception)
    third_starts = [row for row in json.loads(trace.stdout)["events"]
                    if row["kind"] == "seat.started" and row["ordinal"] == 3]
    assert len(third_starts) == 2
    for row in third_starts:
        assert [(ballot["ordinal"], ballot["state"]) for ballot in row["peer_ballots"]] == [
            (1, "withheld"), (2, "withheld"),
        ]


def test_previous_ballot_excerpts_keep_the_admitted_limit_after_owner_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    rationale = "α€🙂original explanation"

    def extended_ballot(brief, target):
        return json.dumps({"choice": "A", "rationale": rationale, "strongest_objection": "cost",
                           "verification": "measure"}), SimpleNamespace(
            provider="p", model="a", configured_instance="p", prompt_tokens=20,
            completion_tokens=10, total_tokens=30,
        )

    outcomes = {"p:a": extended_ballot, "p:a#p": extended_ballot, "q:b": ("B", "b"), "q:b#q": ("B", "b")}
    outcome, provider = run_council(
        tmp_path, monkeypatch, SEATS, outcomes,
        "--review-between-rounds", "--record", "--max-rounds", "2", "--prior-ballot-field-bytes", "8",
    )
    assert outcome.exit_code == 0, (outcome.output, outcome.exception)
    memo = json.loads(outcome.stdout)
    assert memo["rounds"][0]["seats"][0]["ballot"]["rationale"] == rationale
    first_brief = json.loads(provider.calls[0][0])
    assert len(provider.calls) == 2 and "previous_round" not in first_brief
    assert "visible_prior_round_tally" not in first_brief

    profile = tmp_path / "changed.toml"
    profile.write_text("[wairu.council]\nprior_ballot_field_bytes = 1\ninclude_prior_ballot_tally = false\n")
    outcome = CliRunner().invoke(app, [
        "--config", str(profile), "council", "review", memo["council_id"], "pass",
        "--seal", str(memo["boundary"]["seal_seq"]), "--revision", "1",
    ])
    assert outcome.exit_code == 0, (outcome.output, outcome.exception)
    final = json.loads(outcome.stdout)
    assert final["generation_policy"]["prior_ballot_field_bytes"] == 8
    assert final["generation_policy"]["include_prior_ballot_tally"] is True
    assert final["rounds"][0]["seats"][0]["ballot"]["rationale"] == rationale
    assert len(provider.calls) == 4
    for wire, _, _ in provider.calls[2:]:
        brief = json.loads(wire)
        assert brief["visible_prior_round_tally"] == {"votes": {"A": 1, "B": 1}, "non_votes": {}}
        majority, dissent = brief["previous_round"]
        assert majority["seat"] == "first" and majority["ballot"]["rationale"] == "α€"
        assert majority["omitted_narrative_bytes"] == {"rationale": len(rationale.encode()) - 5}
        assert dissent["seat"] == "second" and dissent["ballot"]["choice"] == "B"


@pytest.mark.parametrize("feedback", [True, False])
@pytest.mark.parametrize("tally", [True, False])
def test_previous_output_feedback_is_seat_private_and_pinned(tmp_path, monkeypatch, feedback, tally):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    truncated_text = '{"choice":"A","rationale":"PRIVATE UNFINISHED DRAFT'

    def limited_ballot(brief, target):
        usage = SimpleNamespace(
            provider="p", model="a", configured_instance="p", prompt_tokens=200,
            completion_tokens=100, total_tokens=300, finish_reason="length",
        )
        if "previous_round" not in brief:
            return truncated_text, usage
        usage.finish_reason = "stop"
        return json.dumps({"choice": "A", "rationale": "Keep evidence.", "strongest_objection": "Cost.",
                           "verification": "Run the fixture."}), usage

    outcomes = {"p:a": limited_ballot, "p:a#p": limited_ballot, "q:b": ("B", "b"), "q:b#q": ("B", "b")}
    setting = "--prior-output-feedback" if feedback else "--no-prior-output-feedback"
    profile = tmp_path / "changed.toml"
    profile.write_text(f"[wairu.council]\ninclude_prior_ballot_tally = {str(tally).lower()}\n")
    initial, provider = run_council(
        tmp_path, monkeypatch, SEATS, outcomes, "--review-between-rounds", "--record",
        "--max-rounds", "2", "--max-output-tokens", "100", setting, config=profile,
    )
    assert initial.exit_code == 0, (initial.output, initial.exception)
    memo = json.loads(initial.stdout)
    assert [row["status"] for row in memo["rounds"][0]["seats"]] == ["invalid_ballot", "voted"]
    assert len(provider.calls) == 2

    profile.write_text("[wairu.council]\ninclude_prior_output_feedback = " + str(not feedback).lower() + "\n")
    result = CliRunner().invoke(app, [
        "--config", str(profile), "council", "review", memo["council_id"], "pass",
        "--seal", str(memo["boundary"]["seal_seq"]), "--revision", "1",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    final = json.loads(result.stdout)
    assert final["generation_policy"].get("include_prior_output_feedback", False) is feedback
    assert final["rounds"][1]["seats"][0]["status"] == "voted"
    assert len(provider.calls) == 4
    assert {kwargs["max_tokens"] for _, _, kwargs in provider.calls} == {100}
    for wire, target, _ in provider.calls[2:]:
        brief = json.loads(wire)
        assert ("visible_prior_round_tally" in brief) == tally
        assert "PRIVATE UNFINISHED DRAFT" not in wire
        if target.startswith("p:") and feedback:
            notice = brief["previous_output_feedback"]
            assert notice["round"] == 1 and notice["issue"] == "output_limit"
            assert "one short sentence" in notice["instruction"]
            assert final["rounds"][1]["seats"][0]["previous_output_feedback"] == notice
        else:
            assert "previous_output_feedback" not in brief
    assert "previous_output_feedback" not in final["rounds"][1]["seats"][1]


@pytest.mark.parametrize("enabled", [True, False])
def test_ballot_limit_feedback_uses_each_seats_saved_limits(tmp_path, monkeypatch, enabled):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    (tmp_path / "source.txt").write_text("Reviewed evidence.\n")
    rejected = "PRIVATE REJECTED EXPLANATION " * 5

    def answer(brief, target):
        instance, _, model = target.partition("#")[0].partition(":")
        seat = {"p": "length", "q": "citations", "r": "other"}[instance]
        ballot = dict(choice="A", rationale="Reviewed.", strongest_objection="Cost.", verification="Run it.")
        if "previous_round" not in brief:
            if seat == "length":
                ballot["verification"] = rejected
            if seat == "citations":
                citation = {"field": "rationale", "entry_id": "rejected", "quote": "Rejected citation"}
                ballot["citations"] = [citation, citation]
        return json.dumps(ballot), SimpleNamespace(
            provider=instance, configured_instance=instance, model=model,
            prompt_tokens=5, completion_tokens=5, total_tokens=10,
        )

    flags = () if enabled else ("--no-prior-output-feedback",)
    opened, provider = run_council(
        tmp_path, monkeypatch, ["length=p/a", "citations=q/b", "other=r/c"],
        {"p:a#p": answer, "q:b#q": answer, "r:c#r": answer},
        "--source-workspace", "--cite", "citations=source.txt:1-1", "--review-between-rounds",
        "--max-rounds", "2", "--ballot-field-chars", "32", "--ballot-max-citations", "1", *flags,
    )
    assert opened.exit_code == 0, (opened.output, opened.exception)
    first = json.loads(opened.stdout)
    expected = {"length": ("ballot_length_limit", "32 characters"),
                "citations": ("ballot_citation_limit", "citation limit of 1.")}
    assert {row["seat"]: row["completion_issue"] for row in first["seats"] if row["status"] == "invalid_ballot"} == {
        seat: contract[0] for seat, contract in expected.items()
    }
    assert first["generation_policy"].get("output_feedback_version") == (2 if enabled else None)
    assert len(provider.calls) == 3

    profile = tmp_path / "changed.toml"
    profile.write_text("[wairu.council]\nballot_field_chars = 90\nballot_max_citations = 4\n"
                       f"include_prior_output_feedback = {str(not enabled).lower()}\n")
    result = CliRunner().invoke(app, [
        "--config", str(profile), "council", "review", first["council_id"], "pass",
        "--seal", str(first["boundary"]["seal_seq"]), "--revision", str(first["boundary"]["brief_revision"]),
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    memo = json.loads(result.stdout)
    assert memo["generation_policy"] == first["generation_policy"]
    assert len(provider.calls) == 6
    records = {row["seat"]: row for row in memo["seats"]}
    assert {row["status"] for row in records.values()} == {"voted"}
    for wire, target, _ in provider.calls[3:]:
        seat = {"p": "length", "q": "citations", "r": "other"}[target.partition(":")[0]]
        assert rejected not in wire and "Rejected citation" not in wire
        notice = json.loads(wire).get("previous_output_feedback")
        assert records[seat].get("previous_output_feedback") == notice
        if enabled and seat in expected:
            issue, message = expected[seat]
            assert notice["round"] == 1 and notice["issue"] == issue
            assert message in notice["instruction"]
        else:
            assert notice is None


def test_blind_source_links_require_exact_generation_and_common_origin():
    from wairu.sessions.council_blind import finding_origins, finding_source_links

    batch, other = "a" * 32, "b" * 32
    origins = finding_origins({"members": [
        {"id": f"{batch}/1@2", "generation": 2, "finding_id": "finding-current"},
        {"id": f"{other}/1@1", "generation": 1, "finding_id": "finding-other"},
    ]})
    read = {"batch": batch, "member": 1, "generation": 2, "confirmation": {"step": 1}}
    packet = {"worker_reads": {
        "reader": {"first": [read, read], "stale": [{**read, "generation": 1}], "private": [read]},
        "critic": {"first": [{**read, "batch": other, "generation": 1}], "stale": [{**read, "confirmation": None}]},
    }}
    granted = ["first", "stale"]
    assert finding_source_links(origins, packet, ["reader"], granted) == {"finding-current": ["first"]}
    assert finding_source_links(origins, packet, ["critic"], granted) == {"finding-other": ["first"]}
    assert finding_source_links(origins, packet, ["reader", "critic"], granted) == {}
    recovered = {**read, "generation": 1, "confirmation": {
        "request_generation": 1, "confirmed_generation": 2, "recovered": True,
    }}
    packet["worker_reads"]["reader"]["stale"] = [recovered]
    assert finding_source_links(origins, packet, ["reader"], granted) == {"finding-current": ["first", "stale"]}
    packet["worker_reads"]["critic"]["first"].append(read)
    assert finding_source_links(origins, packet, ["critic", "reader"], granted) == {"finding-current": ["first"]}


def test_checked_read_grant_clips_to_display_rows_in_git(tmp_path, monkeypatch):
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions import council_sources
    from wairu.sessions.council_blind import RequiredReadGrant

    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    source = "before\u2028αβ\u2028\r\n秘密\n".encode()
    (tmp_path / "shared.txt").write_bytes(source)
    subprocess.run(["git", "add", "shared.txt"], check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "Source"], check=True)
    receipt = {
        "batch": "a" * 32, "id": "b" * 64, "member": 1, "generation": 1, "source": "shared.txt",
        "first": 1, "last": 4, "first_column": 1, "end_column": 1, "end_position": [4, 1],
        "revision": byte_revision(source), "request": "r", "call": "c", "confirmation": {"confirmed_generation": 1},
    }
    monkeypatch.setattr(council_sources, "_checked_read", lambda *_: receipt)
    grant = RequiredReadGrant("reader", receipt["batch"], 1, receipt["id"], "shared.txt", receipt["revision"], 2, 3)
    packet = council_sources.freeze_sources([], ["reader", "skeptic"], "HEAD", required_reads=[grant])
    [key] = packet["seats"]["reader"]
    assert packet["seats"]["skeptic"] == []
    passage = packet["entries"][key]
    assert passage["text"] == "αβ\u2028\r\n"
    assert source[passage["start"]:passage["end"]] == passage["text"].encode()
    [origin] = packet["worker_reads"]["reader"][key]
    assert origin["excerpt"] == [2, 3] and origin["commit"] == packet["commit"]


def test_linked_blind_council_only_forwards_ballots_with_the_same_evidence_grants(tmp_path, monkeypatch):
    from wairu.sessions import council_sources
    from wairu.sessions.journal import contract_digest, default_journal

    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    subprocess.run(["git", "init", "-q"], check=True)
    source = b"Common passage."
    (tmp_path / "shared.txt").write_bytes(source)
    batch = "a" * 32
    journal = default_journal()
    scope = {"stream": batch, "workspace": str(tmp_path), "parent": "parent", "category": "swarm"}
    journal.append(**scope, expected_tail=0, command="open", kind="batch.opened", body={
        "version": 1, "session_id": "parent", "description": "Read", "items": ["private assignment"],
    })
    journal.append(**scope, expected_tail=1, command="finding", kind="member.result", body={
        "ordinal": 1, "result": {"ok": True, "summary": "The document describes a migration."},
    })
    journal.append(**scope, expected_tail=2, command="close", kind="batch.closed", body={"state": "completed"})
    receipt = {
        "batch": batch, "id": "b" * 64, "member": 1, "generation": 1, "source": "shared.txt",
        "first": 1, "last": 1, "first_column": 0, "end_column": len("Common passage."),
        "revision": "sha256:" + hashlib.sha256(source).hexdigest(),
        "rows_sha256": contract_digest({"lines": ["1|Common passage."]}),
        "request": "private request", "call": "private call", "confirmation": {"confirmed_generation": 1},
    }
    monkeypatch.setattr(council_sources, "_checked_read", lambda *_: receipt)
    marker = "This association came from a privately granted worker read."
    omitted = {"seat": "one", "status": "withheld", "ballot": None}

    def vote(brief, target):
        route, model = target.split("#")[0].split(":")
        answer = {"choice": "A", "rationale": marker if model == "a" else "The passage is relevant.",
                  "strongest_objection": "Verify the evidence.", "verification": "Read the passage."}
        if model == "mod":
            assert brief["previous_round"][0] == omitted
            assert brief["previous_round"][1] == {**omitted, "seat": "two"}
            assert brief["previous_round"][2]["status"] == "voted"
            assert "finding_sources" not in brief and marker not in json.dumps(brief)
            answer = {"challenges": []}
        return json.dumps(answer), SimpleNamespace(provider=route, configured_instance=route, model=model,
                                                   prompt_tokens=5, completion_tokens=5, total_tokens=10)

    run, provider = run_council(
        tmp_path, monkeypatch, ["one=p/a", "two=q/b", "three=t/c"],
        {target: vote for target in ("p:a#p", "q:b#q", "t:c#t", "p:mod#p")},
        "--blind-swarm", "--swarm-evidence", batch, "--source-workspace",
        "--cite-read", f"one={batch}/{receipt['id']}", "--cite-read", f"two={batch}/{receipt['id']}",
        "--cite", "three=shared.txt:1-1", "--order", "fixed", "--knowledge", "latest",
        "--facilitator", "p/mod", "--max-rounds", "2", "--review-between-rounds",
    )
    assert run.exit_code == 0, (run.output, run.exception)
    opened = json.loads(run.stdout)
    identifier = opened["council_id"]
    initial = list(journal.replay(str(tmp_path), "council", identifier))
    assert initial[0]["body"]["source_protocol"] == 13
    grants = initial[0]["body"]["source_packet"]["seats"]
    assert grants["one"] == grants["two"] == grants["three"]
    boundary = opened["boundary"]
    result = CliRunner().invoke(app, ["council", "review", identifier, "pass",
        "--seal", str(boundary["seal_seq"]), "--revision", str(boundary["brief_revision"])])
    assert result.exit_code == 0, (result.output, result.exception)
    assert len(provider.calls) == 7
    by_target = {}
    for raw, target, _ in provider.calls:
        by_target.setdefault(target, []).append(json.loads(raw))
        assert batch not in raw and receipt["id"] not in raw
    assert by_target["p:mod#p"][0]["source_passages"] == by_target["t:c#t"][0]["source_passages"]
    for brief in by_target["q:b#q"]:
        assert brief["earlier_ballots"][0]["ballot"]["rationale"] == marker and brief["finding_sources"]
    for brief in by_target["t:c#t"]:
        assert brief["earlier_ballots"][:2] == [omitted, {**omitted, "seat": "two"}]
        assert "finding_sources" not in brief and marker not in json.dumps(brief)
    assert by_target["t:c#t"][1]["previous_round"][0] == omitted
    third_seats = [event["body"] for event in journal.replay(str(tmp_path), "council", identifier)
                   if event["kind"] == "seat.started" and event["body"]["seat"] == "three"]
    assert [[row["state"] for row in event["peer_ballots"]] for event in third_seats] == [["withheld"] * 2] * 2


def test_carried_ballot_scope_includes_withdrawn_finding_notices():
    from wairu.sessions.council_blind import scoped_linked_ballots

    record = {"seat": "one", "status": "voted", "ballot": {"choice": "A"}, "source_basis": ["original"],
              "source_delivery": {"status": "carried", "entries": []}, "withdrawn_finding_basis": ["finding-a"]}
    for allowed, material in [(["replacement"], {}), (["original"], {})]:
        assert scoped_linked_ballots([record], {}, allowed, material) == [
            {"seat": "one", "status": "withheld", "ballot": None},
        ]
    projected = scoped_linked_ballots([record], {}, ["original"], {"findings_with_withdrawn_sources": ["finding-a"]})
    assert projected == [{"seat": "one", "status": "voted", "ballot": {"choice": "A"}}]


def test_blind_council_uses_exact_findings_from_multiple_batches(tmp_path, monkeypatch):
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    journal = default_journal()
    batches = ["a" * 32, "b" * 32]
    for number, batch in enumerate(batches, 1):
        scope = {"stream": batch, "workspace": str(tmp_path), "parent": "parent", "category": "swarm"}
        journal.append(**scope, expected_tail=0, command="open", kind="batch.opened", body={
            "version": 1, "session_id": "parent", "description": "Review", "items": [f"private assignment {number}"],
        })
        journal.append(**scope, expected_tail=1, command="result", kind="member.result", body={
            "ordinal": 1, "result": {"ok": True, "summary": f"Finding from review {number}."},
        })
        journal.append(**scope, expected_tail=2, command="close", kind="batch.closed", body={"state": "completed"})

    seats = ["one=p/a", "two=q/b"]
    outcomes = {"p:a#p": ("A", "a"), "q:b#q": ("B", "b")}
    flags = ["--blind-swarm", "--finding", f"{batches[1]}:1@1#2", "--finding", f"{batches[0]}:1@1", "--record"]
    invalid = [value.replace("#2", "#3") for value in flags]
    refused, provider = run_council(tmp_path, monkeypatch, seats, outcomes, *invalid, "--preview-roster")
    assert refused.exit_code == 2 and "does not match result receipt #3" in refused.output and not provider.calls
    result, provider = run_council(tmp_path, monkeypatch, seats, outcomes, *flags, "--preview-roster")
    assert result.exit_code == 0 and not provider.calls, result.output
    preview = json.loads(result.stdout)["evidence_preview"]
    assert preview["swarm"]["sources"] == [{"batch_id": batch, "through_seq": 2} for batch in batches]
    assert [row["result_sequence"] for row in preview["swarm"]["members"]] == [2, 2]
    result, provider = run_council(tmp_path, monkeypatch, seats, outcomes, *flags, "--expect-evidence", preview["sha256"])
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(result.stdout)
    assert report["blind_swarm"]["sources"] == preview["swarm"]["sources"]
    assert len({row["finding_id"] for row in report["blind_swarm"]["members"]}) == 2
    assert len(provider.calls) == 2
    for outgoing, _, _ in provider.calls:
        assert all(batch not in outgoing for batch in batches) and "private assignment" not in outgoing
        wire = json.loads(outgoing)["review_evidence"]
        assert wire["schema"] == "wairu.council.blind-swarm.v2"
        assert {row["summary"] for row in wire["findings"]} == {"Finding from review 1.", "Finding from review 2."}
    opened = CliRunner().invoke(app, ["council", "show", report["council_id"]])
    assert json.loads(opened.stdout) == report

    with journal.transaction(write=True) as db:
        for number, batch in enumerate(batches, 1):
            db.execute("UPDATE events SET body=json_set(body,'$.budget_id',?) WHERE stream=? AND seq=1",
                       (f"budget-{number}", batch))
    refused, provider = run_council(tmp_path, monkeypatch, seats, outcomes, *flags)
    assert refused.exit_code == 2 and "different spending budgets" in refused.output and not provider.calls


def test_checked_finding_keeps_the_previously_approved_blind_brief(tmp_path, monkeypatch):
    from wairu.cli.commands import council
    from wairu.sessions.council_blind import freeze_blind_swarm

    batch = "a" * 32
    member = {
        "id": f"{batch}/1@2", "item": "Private task", "state": "completed",
        "generation": 2, "result_sequence": 4, "summary": "The saved read supports this finding.",
    }
    old = council.seal_swarm_evidence({
        "batch_id": batch, "through_seq": 4, "members": [member],
        "provenance": "worker-reported; source freshness unverified",
    })
    evidence, private = freeze_blind_swarm(old)
    reviewed = council.preview_evidence(evidence, None, blind_swarm=private)["sha256"]
    current = council.seal_swarm_evidence({
        **{key: value for key, value in old.items() if key != "sha256"},
        "members": [{**member, "required_read_receipts": ["b" * 64]}],
    })
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(council, "read_swarm_evidence", lambda *args, **kwargs: (current, None))
    result, provider = run_council(
        tmp_path, monkeypatch, ["one=p/a", "two=q/b"],
        {"p:a#p": ("A", "a"), "q:b#q": ("A", "b")},
        "--blind-swarm", "--finding", f"{batch}:1@2#4", "--expect-evidence", reviewed,
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["blind_swarm"] == private and len(provider.calls) == 2
    assert all(json.loads(raw)["review_evidence"] == evidence for raw, _, _ in provider.calls)


def test_council_uses_selected_swarm_evidence_and_sealed_previous_round(tmp_path, monkeypatch):
    import asyncio
    import shlex

    from wairu.cli.commands.council import council_command, preview_evidence, swarm_evidence
    from wairu.sessions.council_blind import freeze_blind_swarm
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

    seats = ["one=p/a", "two=q/b"]
    outcomes = {"p:a#p": ("A", "a"), "q:b#q": ("B", "b")}
    args = ["--swarm-evidence", batch, "--member", "1", "--max-rounds", "2", "--record"]
    result, provider = run_council(tmp_path, monkeypatch, seats, outcomes, *args, "--preview-roster")
    assert result.exit_code == 0 and not provider.calls, result.output
    preview = json.loads(result.stdout)["evidence_preview"]
    assert preview["swarm"]["through_seq"] == 4
    [selected] = preview["swarm"]["members"]
    assert selected["id"] == f"{batch}/1" and "summary" not in selected
    slash = ["run", "--question", "Which migration?", "--option", "A", "--option", "B",
             "--seat", seats[0], "--seat", seats[1], *args, "--preview-roster"]
    shown = asyncio.run(council_command(SimpleNamespace(_llmcore=provider), shlex.join(slash)))
    assert json.loads(shown)["evidence_preview"] == preview and not provider.calls

    wrong_selection = ["--swarm-evidence", batch, "--member", "2", "--record"]
    stale = ["--expect-evidence", preview["sha256"]]
    result, provider = run_council(tmp_path, monkeypatch, seats, outcomes, *wrong_selection, *stale)
    assert result.exit_code == 2 and "evidence changed since preview" in result.output and not provider.calls
    result, provider = run_council(tmp_path, monkeypatch, seats, outcomes, *stale)
    assert result.exit_code == 2 and "requires council evidence" in result.output
    assert not provider.calls and json.loads(CliRunner().invoke(app, ["council", "list"]).stdout) == []

    result, provider = run_council(
        tmp_path, monkeypatch, seats, outcomes, *args, *stale,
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
    # Older previews pinned either the selected result cursor or the full batch cursor.
    previous = swarm_evidence(batch, [1])
    del previous["sha256"]
    for cursor in (3, 4):
        packet = {**previous, "through_seq": cursor}
        serialized = json.dumps(packet, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        approved, attribution = freeze_blind_swarm({**packet, "sha256": hashlib.sha256(serialized).hexdigest()})
        legacy = preview_evidence(approved, None, blind_swarm=attribution)["sha256"]
        recorded, provider = run_council(
            tmp_path, monkeypatch, seats, outcomes, *args, "--blind-swarm", "--expect-evidence", legacy,
        )
        assert recorded.exit_code == 0, (recorded.output, recorded.exception)
        approved_report = json.loads(recorded.stdout)
        assert approved_report["blind_swarm"] == attribution
        assert all(json.loads(call[0])["review_evidence"] == approved for call in provider.calls)
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert cli.invoke(app, ["council", "show", report["council_id"]]).exit_code != 0

def test_two_aliases_of_one_reported_model_do_not_form_council_quorum(tmp_path, monkeypatch):
    from wairu.cli.commands.council import format_memo

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    same_build = {
        "p:fast": ("A", "fast", "family/review:17"),
        "p:latest": ("A", "latest", "family/review:17"),
    }
    specs = ["first=p/fast", "second=p/latest"]
    run, provider = run_council(tmp_path, monkeypatch, specs,
                                {f"{route}#p": answer for route, answer in same_build.items()}, "--record")
    assert run.exit_code == 0
    memo = json.loads(run.stdout)
    assert memo["votes"]["A"] == 2 and memo["recommendation"] is None
    assert memo["support"]["A"] == {
        "distinct_routes": 2,
        "distinct_model_identities": 1,
        "route_only_seats": [],
    }
    assert [r["reported_model"] for r in memo["seats"]] == ["family/review:17"] * 2
    assert format_memo(memo).count("Provider-reported model · family/review:17") == 2
    replay = CliRunner().invoke(app, ["council", "show", memo["council_id"]])
    assert json.loads(replay.stdout) == memo
    excerpt = CliRunner().invoke(app, ["council", "memo", memo["council_id"], "--shareable"])
    assert excerpt.exit_code == 0, excerpt.output
    assert "Option 1 · 1 distinct model identity · need 2" in excerpt.stdout
    assert "family/review:17" not in excerpt.stdout and len(provider.calls) == 2

    run, _ = run_council(
        tmp_path, monkeypatch, [*specs, "third=q/other"], {**same_build, "q:other": ("A", "other")}
    )
    memo = json.loads(run.stdout)
    assert memo["recommendation"] == "A"
    assert memo["support"]["A"] == {"distinct_routes": 3, "distinct_model_identities": 2, "route_only_seats": ["third"]}


@pytest.mark.parametrize(("second_root", "reported_model", "models"), [
    ("/private/cache/weights", "latest", 1),
    ("/private/cache/independent-weights", "latest", 2),
    ("/private/cache/independent-weights", "unlisted", 1),
    (None, "latest", 1),
])
def test_vllm_ballots_count_catalog_models_instead_of_wire_aliases(tmp_path, monkeypatch, second_root, reported_model, models):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    class Endpoint:
        shared_chat_model_card_namespace = "vllm"

        def __init__(self):
            self.reads = 0

        async def get_models_details(self):
            self.reads += 1
            return [
                SimpleNamespace(id="fast", metadata={"root": "/private/cache/weights", "parent": None}),
                SimpleNamespace(id="latest", metadata={"root": second_root, "parent": None}),
            ]

    def served(model, reported):
        ballot = json.dumps({
            "choice": "A", "rationale": "Verified scope", "strongest_objection": "Cost", "verification": "Run tests",
        })
        return ballot, SimpleNamespace(
            provider="lan", configured_instance="lan", model=model, reported_model=reported,
            prompt_tokens=10, completion_tokens=5, total_tokens=15,
        )

    endpoint = Endpoint()
    monkeypatch.setattr(Provider, "get_provider", lambda self, name: endpoint, raising=False)
    run, provider = run_council(tmp_path, monkeypatch, ["first=lan/fast", "second=lan/latest"], {
        "lan:fast#lan": lambda *_: served("fast", "fast"),
        "lan:latest#lan": lambda *_: served("latest", reported_model),
    }, "--record")
    assert run.exit_code == 0, (run.output, run.exception)
    assert "/private/cache" not in run.stdout
    memo = json.loads(run.stdout)
    assert memo["votes"]["A"] == 2 and memo["recommendation"] == ("A" if models == 2 else None)
    assert memo["support"]["A"]["distinct_routes"] == 2
    assert memo["support"]["A"]["distinct_model_identities"] == models
    identities = [r["vllm_model_identity_sha256"] for r in memo["seats"]]
    assert identities[0] and len(identities[0]) == 64
    if reported_model == "unlisted" or second_root is None:
        assert identities[1] is None and memo["support"]["A"]["unverified_model_identity_seats"] == ["second"]
    else:
        assert (identities[0] == identities[1]) == (models == 1)
    replay = CliRunner().invoke(app, ["council", "show", memo["council_id"]])
    assert json.loads(replay.stdout) == memo
    if second_root == "/private/cache/weights":
        flags = ["council", "memo", memo["council_id"], "--format", "json"]
        private = CliRunner().invoke(app, flags)
        shareable = CliRunner().invoke(app, [*flags, "--shareable"])
        assert private.exit_code == shareable.exit_code == 0
        assert all(
            seat["vllm_model_identity_sha256"] == identities[0]
            for seat in json.loads(private.stdout)["rounds"][0]["seats"]
        )
        assert identities[0] not in shareable.stdout
    assert endpoint.reads == 1 and len(provider.calls) == 2


def moderator_reply(material, target, challenges, *, provider="p", instance="p"):
    model = target.partition(":")[2].split("#", 1)[0].split("?", 1)[0]
    usage = SimpleNamespace(provider=provider, model=model, configured_instance=instance,
                            prompt_tokens=2, completion_tokens=3, total_tokens=5)
    return json.dumps({"challenges": challenges}), usage


CHALLENGE = {"source": "first", "target": "second", "field": "verification",
             "question": "Which fixture covers the rollback?"}
SEATS = ["first=p/a", "second=q/b"]


@pytest.mark.parametrize("configured", [False, True], ids=["flag", "profile"])
def test_council_can_require_a_recommendation(tmp_path, monkeypatch, configured):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.trace import inspect_trace

    monkeypatch.chdir(tmp_path)
    config = tmp_path / "council.toml"
    config.write_text("[wairu.council]\nrequire_recommendation=" + str(configured).lower() + "\n")
    trace = tmp_path / "split.jsonl"
    gate = [] if configured else ["--require-recommendation"]
    split, provider = run_council(
        tmp_path, monkeypatch, SEATS, {"p:a#p": ("A", "a"), "q:b#q": ("B", "b")},
        "--record", "--max-rounds", "2", "--trace-file", str(trace), *gate, config=config,
    )
    assert split.exit_code == 1, (split.output, split.exception)
    memo = json.loads(split.stdout)
    assert memo["status"] == "unresolved" and memo["recommendation"] is None
    assert memo["votes"] == {"A": 1, "B": 1} and all(seat["status"] == "voted" for seat in memo["seats"])
    assert inspect_trace(trace)["exit_code"] == 1
    identifier = memo["council_id"]
    journal = default_journal()
    before = list(journal.replay(str(tmp_path), "council", identifier))

    async def no_provider(*args, **kwargs):
        raise AssertionError("Checking a closed recommendation opened a provider")

    monkeypatch.setattr(print_cmd, "_create_llmcore", no_provider)
    cli = CliRunner()
    for command in ("show", "resume"):
        args = ["--config", str(config), "council", command, identifier]
        strict = cli.invoke(app, [*args, *gate])
        assert strict.exit_code == 1 and json.loads(strict.stdout) == memo
        report_only = cli.invoke(app, [*args, "--allow-unresolved"])
        assert report_only.exit_code == 0 and json.loads(report_only.stdout) == memo
    assert len(provider.calls) == 4 and list(journal.replay(str(tmp_path), "council", identifier)) == before

    preview, preview_provider = run_council(
        tmp_path, monkeypatch, SEATS, {}, "--preview-roster", *gate, config=config,
    )
    assert preview.exit_code == 0 and "roster_preview" in json.loads(preview.stdout) and not preview_provider.calls

    decision, _ = run_council(
        tmp_path, monkeypatch, SEATS, {"p:a#p": ("A", "a"), "q:b#q": ("A", "b")},
        "--record", "--max-rounds", "2", *gate, config=config,
    )
    assert decision.exit_code == 0 and json.loads(decision.stdout)["recommendation"] == "A"


@pytest.mark.parametrize("action", ["pass", "end"])
def test_council_requires_a_final_recommendation_after_owner_review(tmp_path, monkeypatch, action):
    from wairu.sessions.trace import inspect_trace

    monkeypatch.chdir(tmp_path)
    trace = tmp_path / "review.jsonl"
    paused, provider = run_council(
        tmp_path, monkeypatch, SEATS, {"p:a#p": ("A", "a"), "q:b#q": ("A", "b")},
        "--max-rounds", "2", "--review-between-rounds", "--record", "--require-recommendation",
        "--trace-file", str(trace),
    )
    assert paused.exit_code == 1, (paused.output, paused.exception)
    memo = json.loads(paused.stdout)
    assert memo["status"] == "awaiting_owner" and inspect_trace(trace)["exit_code"] == 1
    boundary = memo["boundary"]
    final_trace = tmp_path / "after-pass.jsonl"
    args = ["council", "review", memo["council_id"], action, "--seal", str(boundary["seal_seq"]),
            "--revision", str(boundary["brief_revision"]), "--require-recommendation", "--trace-file", str(final_trace)]
    done = CliRunner().invoke(app, args)
    if action == "end":
        assert done.exit_code == 1, (done.output, done.exception)
        assert "ended_by_owner" in json.loads(done.stdout)
        assert len(provider.calls) == 2 and inspect_trace(final_trace)["exit_code"] == 1
        return
    assert done.exit_code == 0, (done.output, done.exception)
    report = json.loads(done.stdout)
    assert report["status"] == "advisory" and report["recommendation"] == "A"
    assert len(provider.calls) == 4 and inspect_trace(final_trace)["exit_code"] == 0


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
    ["--question", "another question"], ["--max-rounds", str(MAX_COUNCIL_ROUNDS + 1), "--facilitator", "p/mod"],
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


@pytest.mark.parametrize(
    ("second_outcome", "flags", "rounds", "status"),
    [
        ("connect", [], 1, "unresolved"),
        ("connect", ["--continue-on-transport-failure"], 3, "unresolved"),
        ("connect", ["--review-between-rounds"], 1, "awaiting_owner"),
        ("read", [], 3, "unresolved"),
        ("ballot", [], 3, "unresolved"),
    ],
)
def test_council_stops_automatic_rounds_only_after_all_connections_fail(
    tmp_path, monkeypatch, second_outcome, flags, rounds, status,
):
    from httpx import ConnectError, ConnectTimeout, ReadTimeout
    from llmcore.exceptions import ProviderError

    from wairu.sessions.council_decision import TRANSPORT_FAILURE_STOP, TRANSPORT_FAILURE_STOP_TEXT

    monkeypatch.chdir(tmp_path)
    error = ProviderError("p", "offline route", original_exception=ConnectError("offline"))
    outcome = {
        "connect": ProviderError("q", "offline route", original_exception=ConnectTimeout("offline")),
        "read": ProviderError("q", "slow generation", original_exception=ReadTimeout("waiting")),
        "ballot": ("A", "b"),
    }[second_outcome]
    run, provider = run_council(
        tmp_path, monkeypatch, SEATS, {"p:a#p": error, "q:b#q": outcome},
        "--max-rounds", "3", "--min-votes", "2", "--record", *flags,
    )
    assert run.exit_code == (0 if second_outcome == "ballot" or status == "awaiting_owner" else 1), run.output
    report = json.loads(run.stdout)
    assert len(report["rounds"]) == rounds
    assert len(provider.calls) == 2 * rounds
    assert report["status"] == status
    if rounds == 1 and status == "unresolved":
        assert report["stop_reason"] == TRANSPORT_FAILURE_STOP
        assert report["generation_policy"]["stop_on_transport_failure"] is True
        for args in (["resume"], ["ballots"], ["memo", "--format", "markdown"], ["watch", "--once"]):
            command, *options = args
            replay = CliRunner().invoke(app, ["council", command, report["council_id"], *options])
            assert replay.exit_code in (0, 1), replay.output
            assert (TRANSPORT_FAILURE_STOP in replay.output or TRANSPORT_FAILURE_STOP_TEXT in replay.output)
        assert len(provider.calls) == 2
    else:
        assert "stop_reason" not in report


@pytest.mark.parametrize("boundary", ["round.sealed", "council.closed"])
def test_council_resume_closes_outage_without_model_client(tmp_path, monkeypatch, boundary):
    from wairu.sessions.council_decision import TRANSPORT_FAILURE_STOP
    from wairu.sessions.journal import JournalWriter

    monkeypatch.chdir(tmp_path)
    record = JournalWriter.record

    async def disconnect_before_close(self, command, kind, body, **kwargs):
        if kind == boundary:
            raise OSError("fixture interruption after returned outcomes")
        return await record(self, command, kind, body, **kwargs)

    with monkeypatch.context() as cut:
        cut.setattr(JournalWriter, "record", disconnect_before_close)
        run, provider = run_council(
            tmp_path, cut, SEATS, {"p:a#p": ConnectionError(), "q:b#q": ConnectionError()},
            "--max-rounds", "3", "--record",
        )
        assert run.exit_code != 0 and "fixture interruption after returned outcomes" in run.output
    assert len(provider.calls) == 2

    async def no_client(*args):
        raise AssertionError("Durable terminal outcomes must close without initializing a provider")

    monkeypatch.setattr(print_cmd, "_create_llmcore", no_client)
    cli = CliRunner()
    [saved] = json.loads(cli.invoke(app, ["council", "list"]).stdout)
    replay = cli.invoke(app, ["council", "resume", saved["id"]])
    assert replay.exit_code == 1, replay.output
    report = json.loads(replay.stdout)
    assert report["status"] == "unresolved" and report["stop_reason"] == TRANSPORT_FAILURE_STOP
    assert len(report["rounds"]) == 1


@pytest.mark.parametrize("route_unavailable", [False, True], ids=["same-command", "startup-failure"])
@pytest.mark.parametrize("pending_peer", [False, True], ids=["all-ballots-saved", "one-ballot-saved"])
def test_automatic_council_seals_saved_ballots_before_next_route_startup(tmp_path, monkeypatch, route_unavailable, pending_peer):
    from wairu import credentials
    from wairu.sessions.journal import JournalWriter, default_journal
    from wairu.sessions.trace import inspect_trace

    monkeypatch.chdir(tmp_path)
    record = JournalWriter.record

    async def interrupt(self, command, kind, body, **kwargs):
        if (pending_peer and kind == "seat.started" and body["seat"] == "second"
                or not pending_peer and kind == "round.sealed"):
            raise OSError("interrupted before the first seal")
        return await record(self, command, kind, body, **kwargs)

    with monkeypatch.context() as cut:
        cut.setattr(JournalWriter, "record", interrupt)
        opened, provider = run_council(
            tmp_path, cut, SEATS, {"p:a#p": ("A", "a"), "q:b#q": ("A", "b")},
            "--max-rounds", "3", "--min-votes", "2", "--stop-after-stable-rounds", "0", "--order", "fixed", "--record",
        )
        assert opened.exit_code != 0 and "interrupted before the first seal" in opened.output

    journal = default_journal()
    workspace = str(tmp_path)
    [stream] = journal.streams(workspace, "council")
    key = stream["id"]

    def events():
        return list(journal.replay(workspace, "council", key))

    before = events()
    assert len(provider.calls) == (1 if pending_peer else 2) and before[-1]["kind"] == "seat.returned"
    assert not any(event["kind"] == "round.sealed" for event in before)

    future = Provider({"p:a#p": ("A", "a"), "q:b#q": ("A", "b")})
    current = Provider({"q:b#q": ("A", "b")})
    startup_boundaries = []
    first_round_clients = []
    credential_boundaries = []

    def credential_check(*args):
        credential_boundaries.append(events()[-1])
        return None

    monkeypatch.setattr(credentials, "first_missing_provider_credential", credential_check)

    async def start_client(*args, **kwargs):
        tail = events()[-1]
        if tail["kind"] != "round.sealed":
            assert pending_peer and tail == before[-1] and args[1] == "q"
            first_round_clients.append(tail)
            return current
        if pending_peer:
            assert current.closed
        startup_boundaries.append(tail)
        if route_unavailable and len(startup_boundaries) == 1:
            raise credentials.ProviderStartupError("Route unavailable for the next round")
        return future

    cli = CliRunner()
    resume = ["council", "resume", key]
    trace = tmp_path / "resume.jsonl"
    monkeypatch.setattr(print_cmd, "_create_llmcore", start_client)
    finished = cli.invoke(app, [*resume, "--trace-file", str(trace)])
    if route_unavailable:
        assert finished.exit_code == 2 and "Route unavailable" in finished.output
        assert "Council sealed round 1" in finished.output
        assert len(events()) == len(before) + (3 if pending_peer else 1) and not future.calls
        finished = cli.invoke(app, resume)

    assert finished.exit_code == 0, (finished.output, finished.exception)
    after = events()
    assert after[:len(before)] == before
    first_seal = after[len(before) + (2 if pending_peer else 0)]
    assert first_seal["kind"] == "round.sealed" and first_seal["body"]["round"] == 1
    assert startup_boundaries == [first_seal] * (2 if route_unavailable else 1)
    assert credential_boundaries == [first_seal]
    assert first_round_clients == ([before[-1]] if pending_peer else [])
    memo = json.loads(finished.stdout)
    assert memo["rounds"][0] == first_seal["body"]["decision"] and len(memo["rounds"]) == 3
    assert len(provider.calls) + len(current.calls) == 2 and len(future.calls) == 4
    records = []
    inspect_trace(trace, on_record=records.append)
    assert len([record for record in records if record["kind"] == "round.sealed"]) == (1 if route_unavailable else 3)


@pytest.mark.parametrize("fenced", [False, True])
@pytest.mark.parametrize("route,status", [("actual", "published"), ("unexpected", "route_mismatch")])
def test_configured_moderator_instance_and_prior_round_cutoff(tmp_path, monkeypatch, route, status, fenced):
    def reply(material, target):
        agenda = [CHALLENGE] if material["source_round"] == 1 else []
        response, usage = moderator_reply(material, target, agenda, provider="native", instance=route)
        return (f"```json\n{response}\n```" if fenced else response), usage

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
    from wairu.repl.usage_stats import usage_rows
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    client = Provider({"p:a#p": ("A", "a"), "p:b#p": ("B", "b")})
    host = SimpleNamespace(_llmcore=client, _require_grimoire_runtime=bundled_runtime,
                           llmcore_session_id="ongoing", session_id="owner", _record_coding_turns=True,
                           get_session_info=lambda: {"session_id": "owner"})
    handler = REPLCommandHandler(host)
    with console.capture() as captured:
        assert await handler.handle('/council run --question "Which check?" --option A --option B '
                                    '--seat first=p/a --seat second=p/b')
    text = captured.get()
    assert "Which check?" in text and "Recommendation · unresolved" in text
    assert "Objection · Cost" in text and "Verify · Run the migration fixture." in text
    council_id = text.split("Council ID · ")[1].strip()
    opening = default_journal().events(str(tmp_path), "council", council_id)[0]
    assert opening["body"]["conversation_id"] == "owner"
    host._llmcore = None
    host.llmcore_session_id = "new-history-binding"
    with console.capture() as captured:
        assert await handler.handle("/council show " + council_id)
    assert captured.get() == text
    with console.capture() as captured:
        assert await handler.handle("/council resume " + council_id)
    assert captured.get() == text
    with monkeypatch.context() as patch, console.capture() as captured:
        patch.setattr(host, "session_id", "unrelated")
        patch.setattr(host, "llmcore_session_id", "ongoing")
        assert await handler.handle("/council resume " + council_id)
    assert "different parent session" in captured.get()
    with console.capture() as captured:
        assert await handler.handle('/council discuss --focus "Which failure should we reproduce?"')
    draft = captured.get()
    assert draft.startswith("Which failure should we reproduce?")
    assert f"> Saved council {council_id}" in draft and "> Outcome · unresolved" in draft
    assert "> Recommendation · none recorded" in draft and "Run the migration fixture." in draft
    stats = dict(await usage_rows(host, "session"))
    assert stats["Saved councils"] == "1 council · Tokens unavailable · 2 records"
    assert "Saved councils · p:a" in stats and "Saved councils · p:b" in stats
    with console.capture() as captured:
        assert await handler.handle('/council run --question "unclosed')
    assert "No closing quotation" in captured.get()
    assert len(client.calls) == 2 and not client.closed


def _run_until_interrupted(tmp_path, reached, when):
    import asyncio
    import os

    os.chdir(tmp_path)
    os.environ["HOME"] = str(tmp_path)
    base = Provider({"p:a#p": ("A", "a"), "q:b#q": ("B", "b")})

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
        return SimpleNamespace(
            chat=base.chat, chat_with_usage=dispatch, close=base.close,
            preview_chat_target=base.preview_chat_target,
        )

    print_cmd._create_llmcore = connect
    result = CliRunner().invoke(app, [
        "council", "run", "--question", "Ship?", "--option", "A", "--option", "B",
        "--seat", SEATS[0], "--seat", SEATS[1], "--max-rounds", "2",
        "--facilitator", "p/mod", "--record", "--trace-file", "partial.jsonl",
    ])
    raise AssertionError(f"Council exited before interruption: {result.output}") from result.exception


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
        # SIGKILL can interrupt the asynchronous trace writer independently of SQLite.
        # Wait until this fixture has a visible first seal, then cut off the pending request.
        import time
        deadline = time.monotonic() + 5
        while '"kind":"round.sealed"' not in (tmp_path / "partial.jsonl").read_text():
            assert time.monotonic() < deadline
            time.sleep(.01)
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
    trace = cli.invoke(app, ["trace", "show", "partial.jsonl"])
    assert trace.exit_code == 0, (trace.output, trace.exception)
    capture = json.loads(trace.stdout)
    assert not capture["closed"] and capture["council_id"] == row["id"]
    assert capture["counts"]["round.sealed"] == 1 and "council.closed" not in capture["counts"]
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
    'revision=1\nseats=["one=p/a","two=q/b"]\nquorum={minimum_votes=1}',
    'revision=1\nseats=["one=p/a","two=q/b"]\nquorum={minimum_votes=true}',
    'revision=1\nseats=["one=p/a","two=q/b"]\nquorum={required_seats=["unknown"]}',
    'revision=1\nseats=["one=p/a","two=q/b"]\nquorum={required_seats=["one","one"]}',
])
def test_invalid_configured_preset_is_rejected_by_offline_preview(tmp_path, body):
    config = tmp_path / "roster.toml"
    config.write_text("[wairu.council.presets.review]\n" + body)
    result = CliRunner().invoke(app, ["--config", str(config), "council", "presets", "review"])
    assert result.exit_code == 2, (result.output, result.exception)


@pytest.mark.parametrize(("minimum", "verifier", "peer", "recommendation"), [
    (3, "B", "A", None),
    (3, None, "A", None),
    (4, "A", "B", None),
    (4, "A", "A", "A"),
])
def test_recorded_preset_quorum(tmp_path, monkeypatch, minimum, verifier, peer, recommendation):
    from wairu.cli.commands.council import format_memo

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    config = tmp_path / "roster.toml"
    base = ('[wairu.council.presets.review]\nrevision=1\n'
            'seats=["one=p/a", "two=q/b", "peer=p/c", "verifier=q/d"]\n')
    owner_review = verifier is None
    if owner_review:
        base += "max_rounds=2\n"
    policy = f'quorum={{minimum_votes={minimum}, required_seats=["verifier"]}}\n'
    config.write_text(base + policy)
    provider = Provider({"p:a#p": ("A", "a"), "q:b#q": ("A", "b"),
                         "p:c#p": (peer, "c"), "q:d#q": (verifier, "d")})

    async def create(*args, **kwargs):
        return provider

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    brief = tmp_path / "question.md"
    brief.write_text("Which migration?")
    args = ["--config", str(config), "council", "run", "--preset", "review",
            "--question-file", str(brief), "--option", "A", "--option", "B", "--record"]
    if owner_review:
        args.append("--review-between-rounds")
    cli = CliRunner()
    preview = cli.invoke(app, [*args, "--preview-roster"])
    assert preview.exit_code == 0, (preview.output, preview.exception)
    roster = json.loads(preview.stdout)["roster_preview"]
    assert roster["quorum"] == {"minimum_votes": minimum, "required_seats": ["verifier"]}
    config.write_text(base)
    stale = cli.invoke(app, [*args, "--expect-roster", roster["sha256"]])
    assert stale.exit_code == 2 and "quorum changed" in stale.output and not provider.calls
    config.write_text(base + policy)
    run = cli.invoke(app, [*args, "--expect-roster", roster["sha256"]])
    assert run.exit_code == 0, (run.output, run.exception)
    memo = json.loads(run.stdout)
    config.write_text(base)
    if owner_review:
        assert memo["status"] == "awaiting_owner" and memo["recommendation"] is None
        followup = cli.invoke(app, ["--config", str(config), "council", "review", memo["council_id"], "pass",
                                    "--seal", str(memo["boundary"]["seal_seq"]), "--revision", "1"])
        assert followup.exit_code == 0, (followup.output, followup.exception)
        memo = json.loads(followup.stdout)
        assert [round_["quorum"] for round_ in memo["rounds"]] == [roster["quorum"]] * 2
    assert memo["recommendation"] == recommendation
    assert memo["support"]["A"]["missing_required_seats"] == ([] if verifier == "A" else ["verifier"])
    assert memo["support"]["A"]["votes_short"] == max(0, minimum - memo["votes"]["A"])
    assert f"Quorum · {minimum} votes · required verifier" in format_memo(memo)
    reopened = cli.invoke(app, ["council", "show", memo["council_id"]])
    assert reopened.exit_code == 0, (reopened.output, reopened.exception)
    assert json.loads(reopened.stdout) == memo

    ident = memo["council_id"]
    exported = cli.invoke(app, ["council", "memo", ident, "--format", "json", "--shareable"])
    assert exported.exit_code == 0, exported.output
    public = json.loads(exported.stdout)
    quorum = public["rounds"][-1]["quorum"]
    assert quorum["minimum_votes"] == minimum and quorum["required_seats"] == [4]
    first, _ = quorum["choices"]
    assert first["option"] == 1 and first["votes_short"] == memo["support"]["A"]["votes_short"]
    assert first["missing_required_seats"] == ([] if verifier == "A" else [4])
    assert "Which migration?" not in exported.stdout and "verifier" not in exported.stdout
    rendered = cli.invoke(app, ["council", "memo", ident])
    assert rendered.exit_code == 0 and f"Quorum · {minimum} votes · required verifier" in rendered.stdout
    if verifier != "A":
        assert "A · missing support from verifier" in rendered.stdout
    if owner_review:
        for command in (["diff", ident], ["compare", f"{ident}@1", f"{ident}@2"]):
            comparison = cli.invoke(app, ["council", *command])
            assert comparison.exit_code == 0, comparison.output
            assert comparison.stdout.count("A · missing support from verifier") == 2
    assert len(provider.calls) == (8 if owner_review else 4)


@pytest.mark.parametrize("required", [False, True])
def test_sealed_recommendation_explains_omitted_seats_and_model_aliases(tmp_path, monkeypatch, required):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    flags = ["--record", "--require-seat", "verifier"] if required else ["--record"]
    outcomes = {"p:a#p": ("A", "a", "same-model"), "p:b#p": ("A", "b", "same-model"), "q:c#q": ("A", "c"),
                "r:d#r": ("A", "d"), "q:e#q": ("B", "e")}
    run, provider = run_council(
        tmp_path, monkeypatch, ["one=p/a", "two=p/b", "peer=q/c", "verifier=r/d", "dissent=q/e"],
        outcomes, *flags,
    )
    assert run.exit_code == 0, (run.output, run.exception)
    decision = json.loads(run.stdout)
    assert decision["recommendation"] == "A"
    assert decision["support"]["A"]["distinct_routes"] == 4
    assert decision["support"]["A"]["distinct_model_identities"] == 3
    cli = CliRunner()
    ident = decision["council_id"]
    ballots = cli.invoke(app, ["council", "ballots", ident, "--json"])
    assert ballots.exit_code == 0, (ballots.output, ballots.exception)
    sensitivity = json.loads(ballots.stdout)["recommendation_sensitivity"]
    assert sensitivity["minimum_votes"] == 3
    assert sensitivity["minimum_omitted_seats"] == (1 if required else 2)
    assert [row["omitted_seats"] for row in sensitivity["seat_omissions"]] == [[1], [2], [3], [4]]
    assert [row["failed_checks"] for row in sensitivity["seat_omissions"]] == [
        [], [], [], ["required_seats"] if required else [],
    ]
    assert sensitivity["seat_omissions"][-1]["missing_required_seats"] == ([4] if required else [])
    aliases, *_ = sensitivity["model_omissions"]
    assert aliases == {"omitted_seats": [1, 2], "votes": 2, "distinct_routes": 2, "distinct_model_identities": 2,
                       "missing_required_seats": [], "failed_checks": ["minimum_votes"]}

    private = cli.invoke(app, ["council", "memo", ident, "--format", "json"])
    assert private.exit_code == 0, private.output
    assert json.loads(private.stdout)["rounds"][0]["recommendation_sensitivity"] == sensitivity
    public = cli.invoke(app, ["council", "memo", ident, "--format", "json", "--shareable"])
    assert public.exit_code == 0, public.output
    assert "recommendation_sensitivity" not in json.loads(public.stdout)["rounds"][0]
    for args in (["ballots", ident], ["memo", ident]):
        rendered = cli.invoke(app, ["council", *args])
        assert rendered.exit_code == 0, rendered.output
        assert "Without the model serving one, two · 2 votes · need 3" in rendered.stdout
        if required:
            assert "Without verifier · missing required support from verifier" in rendered.stdout
        else:
            assert "Every single seat omission preserves the recommendation." in rendered.stdout
    filtered = cli.invoke(app, ["council", "ballots", ident, "one"])
    assert filtered.exit_code == 0, filtered.output
    assert "Without the model serving one, Seat 2 · 2 votes · need 3" in filtered.stdout
    assert len(provider.calls) == 5


def test_sealed_recommendation_can_depend_on_one_distinct_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    run, _ = run_council(
        tmp_path, monkeypatch, ["one=p/a", "two=p/b", "three=p/c", "four=q/d", "dissent=q/e"],
        {"p:a#p": ("A", "a", "shared"), "p:b#p": ("A", "b", "shared"), "p:c#p": ("A", "c", "shared"),
         "q:d#q": ("A", "d"), "q:e#q": ("B", "e")}, "--record",
    )
    assert run.exit_code == 0, run.output
    decision = json.loads(run.stdout)
    report = CliRunner().invoke(app, ["council", "ballots", decision["council_id"], "--json"])
    assert report.exit_code == 0, report.output
    sensitivity = json.loads(report.stdout)["recommendation_sensitivity"]
    assert sensitivity["minimum_omitted_seats"] == 1
    assert sensitivity["seat_omissions"][-1] == {
        "omitted_seats": [4], "votes": 3, "distinct_routes": 3, "distinct_model_identities": 1,
        "missing_required_seats": [], "failed_checks": ["model_diversity"],
    }


def test_explicit_roster_quorum_pins_a_draft_and_recording(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    specs = ["one=p/a", "two=q/b", "peer=p/c", "verifier=q/d"]
    outcomes = {"p:a#p": ("A", "a"), "q:b#q": ("A", "b"), "p:c#p": ("B", "c"), "q:d#q": ("A", "d")}
    flags = ["--record", "--min-votes", "4", "--require-seat", "verifier"]
    preview, provider = run_council(tmp_path, monkeypatch, specs, outcomes, *flags, "--preview-roster")
    assert preview.exit_code == 0 and not provider.calls, (preview.output, preview.exception)
    roster = json.loads(preview.stdout)["roster_preview"]
    assert roster["quorum"] == {"minimum_votes": 4, "required_seats": ["verifier"]}
    stale, provider = run_council(tmp_path, monkeypatch, specs, outcomes, "--min-votes", "3", "--require-seat", "verifier",
                                 "--expect-roster", roster["sha256"])
    assert stale.exit_code == 2 and "quorum changed" in stale.output and not provider.calls
    invalid, provider = run_council(tmp_path, monkeypatch, specs, outcomes, "--require-seat", "missing")
    assert invalid.exit_code == 2 and "must name voting seats" in invalid.output and not provider.calls
    run, provider = run_council(tmp_path, monkeypatch, specs, outcomes, *flags, "--expect-roster", roster["sha256"])
    assert run.exit_code == 0 and len(provider.calls) == 4, (run.output, run.exception)
    memo = json.loads(run.stdout)
    assert "preset" not in memo and memo["recommendation"] is None and memo["support"]["A"]["votes_short"] == 1
    assert memo["quorum"] == roster["quorum"]
    reopened = CliRunner().invoke(app, ["council", "show", memo["council_id"]])
    assert reopened.exit_code == 0 and json.loads(reopened.stdout) == memo


def test_council_freezes_configured_diversity_across_owner_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("COLUMNS", "160")
    profile = tmp_path / ".config" / "wairu" / "config.toml"
    profile.parent.mkdir(parents=True)
    profile.write_text("[wairu.council]\nminimum_serving_routes=1\nminimum_model_identities=1\n")
    specs = ["reader=p/a", "critic=p/b", "verifier=p/a"]
    answers = {f"p:{model}#p": ("A", model, "same-build") for model in ("a", "b")}
    flags = ["--record", "--max-rounds", "2", "--review-between-rounds"]
    preview, provider = run_council(tmp_path, monkeypatch, specs, answers, *flags, "--preview-roster")
    assert preview.exit_code == 0 and not provider.calls, preview.output
    roster = json.loads(preview.stdout)["roster_preview"]
    rules = {"minimum_votes": 2, "required_seats": [], "minimum_serving_routes": 1, "minimum_model_identities": 1}
    assert roster["quorum"] == rules
    run, provider = run_council(tmp_path, monkeypatch, specs, answers, *flags, "--expect-roster", roster["sha256"])
    assert run.exit_code == 0 and len(provider.calls) == 3, run.output
    paused = json.loads(run.stdout)
    assert paused["status"] == "awaiting_owner" and paused["rounds"][0]["recommendation"] == "A"
    identifier = paused["council_id"]
    profile.write_text("[wairu.council]\nminimum_serving_routes=3\nminimum_model_identities=2\n")
    cli = CliRunner()
    resumed = cli.invoke(app, ["council", "review", identifier, "pass", "--seal", str(paused["boundary"]["seal_seq"]),
                              "--revision", "1"])
    assert resumed.exit_code == 0 and len(provider.calls) == 6, resumed.output
    memo = json.loads(resumed.stdout)
    assert memo["recommendation"] == "A" and [r["quorum"] for r in memo["rounds"]] == [rules, rules]
    assert memo["support"]["A"]["distinct_model_identities"] == 1
    assert json.loads(cli.invoke(app, ["council", "show", identifier]).stdout) == memo
    sensitivity = json.loads(cli.invoke(app, ["council", "ballots", identifier, "--json"]).stdout)["recommendation_sensitivity"]
    assert sensitivity["minimum_omitted_seats"] == 2 and sensitivity["minimum_model_identities"] == 1

    stale, provider = run_council(tmp_path, monkeypatch, specs, answers, *flags, "--expect-roster", roster["sha256"])
    assert stale.exit_code == 2 and "quorum changed" in stale.output and not provider.calls
    strict, _ = run_council(tmp_path, monkeypatch, specs, answers, "--min-model-identities", "1")
    assert strict.exit_code == 0, strict.output
    checked = json.loads(strict.stdout)
    assert checked["recommendation"] is None and checked["support"]["A"]["diversity_shortfall"]
    public = cli.invoke(app, ["council", "memo", checked["council_id"], "--shareable", "--format", "json"])
    policy = json.loads(public.stdout)["rounds"][0]["quorum"]
    assert policy["minimum_serving_routes"] == 3 and policy["minimum_model_identities"] == 1
    assert policy["choices"][0]["distinct_routes"] == 2 and policy["choices"][0]["diversity_shortfall"]
    invalid, provider = run_council(tmp_path, monkeypatch, specs, answers, "--min-serving-routes", "4")
    assert invalid.exit_code == 2 and "integer from 1 to 3" in invalid.output and not provider.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("pause", [False, True])
async def test_watch_returns_when_required_ballot_locks_quorum_while_other_seat_runs(tmp_path, monkeypatch, pause):
    from wairu.cli.commands.council import pause_options
    from wairu.integrations.grimoire_runtime import bundled_runtime
    from wairu.sessions.council import Seat, deliberate
    from wairu.sessions.council_watch import council_watch_snapshot
    from wairu.sessions.journal import JournalWriter, default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    critic, tail = asyncio.Event(), asyncio.Event()
    outcomes = {}
    for route in ("p:a", "q:b", "r:c", "p:d", "q:e"):
        adapter, model = route.split(":")
        outcomes[route] = outcomes[f"{route}#{adapter}"] = ("B" if model == "e" else "A", model)

    class StaggeredProvider(Provider):
        async def chat_with_usage(self, brief, *, target, **kwargs):
            route = target.partition("#")[0]
            if route == "p:d":
                await critic.wait()
            if route == "q:e":
                await tail.wait()
            return await super().chat_with_usage(brief, target=target, **kwargs)

    llm = StaggeredProvider(outcomes)
    specs = ["reader=p:a", "audit=q:b", "implementation=r:c", "critic=p:d", "tail=q:e"]
    seats = [Seat.from_spec(spec) for spec in specs]
    workspace = str(tmp_path.resolve())
    journal = default_journal()
    with journal.transaction(write=True):
        pass
    writer = JournalWriter(journal, workspace, "local-cli", "council")

    async def run():
        with writer.claim():
            return await deliberate(llm, bundled_runtime(), seats, "Private question", ["A", "B"], 30, 1, None, writer,
                                    quorum={"minimum_votes": 3, "required_seats": ["critic"]}, max_parallel=5)

    task = asyncio.create_task(run())
    try:
        async with asyncio.timeout(10):
            while not journal.streams(workspace, "council"):
                await asyncio.sleep(.02)
            while True:
                view = await asyncio.to_thread(council_watch_snapshot, journal, workspace, writer.id)
                if sum(row["state"] == "returned" for row in view["seats"]) == 3:
                    break
                await asyncio.sleep(.02)
        assert "quorum_reached" not in view
        assert view["state"] == "running"
        critic.set()
        watch = await asyncio.wait_for(asyncio.to_thread(
            CliRunner().invoke, app, ["council", "watch", writer.id, "--until-quorum", "--json"],
        ), 12)
        assert watch.exit_code == 0 and not task.done(), watch.output
        latest = json.loads(watch.stdout.splitlines()[-1])
        quorum = latest["quorum_reached"]
        assert latest["state"] == "running" and latest["seats"][-1]["state"] == "in_progress"
        assert quorum["option"] == 1 and quorum["pending_seats"] == [5]
        assert quorum["supporting_votes"] == 4 and quorum["minimum_votes"] == 3
        assert quorum["at_sequence"] == max(quorum["vote_receipts"]) and len(quorum["vote_receipts"]) == 4
        assert "Private question" not in watch.output and '"critic"' not in watch.output
        if pause:
            await pause_options(council_id=writer.id, number=1, revision=1, seal=0)
            stopped = council_watch_snapshot(journal, workspace, writer.id)
            assert stopped["state"] == "paused" and "quorum_reached" not in stopped
        tail.set()
        memo = await asyncio.wait_for(task, 8)
        closed = council_watch_snapshot(journal, workspace, writer.id)
        if pause:
            assert memo["status"] == "paused" and closed["state"] == "paused" and "quorum_reached" not in closed
        else:
            assert memo["recommendation"] == "A" and memo["votes"] == {"A": 4, "B": 1}
            assert closed["state"] == "closed" and closed["quorum_reached"] == {**quorum, "pending_seats": []}
    finally:
        critic.set()
        tail.set()
        if not task.done():
            await asyncio.wait_for(task, 10)


@pytest.mark.parametrize("record", [False, True])
def test_council_trace_discloses_only_host_metadata_and_optional_journal_cursors(tmp_path, monkeypatch, record):
    from wairu.sessions.journal import default_journal

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "council.jsonl"
    attendees = ["private-analyst=p/private-model", "private-skeptic=q/other-model"]
    challenge = {**CHALLENGE, "source": "private-analyst", "target": "private-skeptic"}
    instance_p = "#p" if record else ""
    instance_q = "#q" if record else ""
    outcomes = {
        f"p:private-model{instance_p}": ("A", "private-model"),
        f"q:other-model{instance_q}": ("B", "other-model"),
        f"p:mod{instance_p}": lambda material, target: moderator_reply(material, target, [challenge]),
    }
    flags = ["--max-rounds", "2", "--facilitator", "p/mod", "--trace-file", str(path)]
    run, provider = run_council(tmp_path, monkeypatch, attendees, outcomes,
                                *flags, *(["--record"] if record else []))
    assert run.exit_code == 0, (run.output, run.exception)
    identifier = json.loads(run.stdout)["council_id"]
    assert len(provider.calls) == 5 and path.stat().st_mode & 0o777 == 0o600
    capture = path.read_text()
    for secret in ["Which migration?", "private-analyst", "private-skeptic", "private-model",
                   "other-model", "Cost", "Run the migration", "Which fixture", "p:mod"]:
        assert secret not in capture
    rows = [json.loads(line) for line in capture.splitlines()]
    assert rows[0]["boundary"] == "model_council" and rows[0]["council"] == identifier
    assert rows[-1]["exit_code"] == 0 and rows[-1]["dropped"] == 0
    seats = [r for r in rows if r["kind"] == "seat.returned"]
    assert {(r["round"], r["ordinal"]) for r in seats} == {(1, 1), (1, 2), (2, 1), (2, 2)}
    assert all(r["completion_tokens"] is None and r["prompt_tokens"] == 10 for r in seats)
    cli = CliRunner()
    summary = json.loads(cli.invoke(app, ["trace", "show", str(path)]).stdout)
    assert summary["closed"] and summary["council_id"] == identifier and summary["missing_events"] == 0
    assert summary["outcomes"] == {"voted": 4, "published": 1, "unresolved": 1}
    assert len(summary["participants"]) == 5
    assert all(item["duration_ns"] >= 0 for item in summary["participants"])
    [moderator] = [item for item in summary["participants"] if item["role"] == "facilitator"]
    assert moderator["round"] == 2 and moderator["outcome"] == "published"
    assert summary["provider_attempts"] == [] and len(summary["provider_capture"]["unavailable_calls"]) == 5
    if record:
        journal = list(default_journal().replay(str(tmp_path), "council", identifier))
        host_rows = [r for r in rows[1:-1] if r["kind"] != "provider.unavailable"]
        assert [(r["kind"], r["journal_seq"]) for r in host_rows] == [(e["kind"], e["seq"]) for e in journal]
    else:
        assert not any("journal_seq" in r for r in rows)
        assert json.loads(cli.invoke(app, ["council", "list"]).stdout) == []
    again, other = run_council(tmp_path, monkeypatch, attendees, outcomes, *flags)
    assert again.exit_code != 0 and not other.calls and path.read_text() == capture


async def test_parent_event_loop_remains_responsive_while_loading_council_inputs(tmp_path, monkeypatch):
    import asyncio
    import threading
    from pathlib import Path

    from wairu.cli.commands import council
    from wairu.integrations.grimoire_runtime import bundled_runtime

    question = tmp_path / "input.md"
    question.write_text("Check the staged changes?")
    read_text = Path.read_text
    loop = asyncio.get_running_loop()
    callbacks = []

    def await_ui(label):
        ready = threading.Event()
        loop.call_soon_threadsafe(ready.set)
        assert ready.wait(2), f"{label} blocked the parent UI"
        callbacks.append(label)

    def read(path, *args, **kwargs):
        if path == question:
            await_ui("brief")
        return read_text(path, *args, **kwargs)

    def evidence(*args, **kwargs):
        await_ui("swarm")
        return {"members": [], "through_seq": 4}, None

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(council, "read_swarm_evidence", evidence)
    provider = Provider({"p:a": ("A", "a"), "q:b": ("B", "b")})
    session = SimpleNamespace(_llmcore=provider, _require_grimoire_runtime=bundled_runtime)
    text = await council.council_command(session, f'run --question-file "{question}" --swarm-evidence batch '
                                        '--option A --option B --seat first=p/a --seat second=q/b')
    assert callbacks == ["brief", "swarm"] and "Recommendation · unresolved" in text
    assert len(provider.calls) == 2 and not provider.closed

def test_reading_or_editing_a_role_preview_cannot_change_the_resolved_preset():
    from wairu.sessions.council_presets import resolve_preset

    bindings = {"reader": "review/verifier"}
    section = {"presets": {"team": {"revision": 1, "seats": ["reader=a/one", "peer=b/two"], "roles": bindings}}}
    preset = resolve_preset(section, "team")
    preview = preset.snapshot()
    digest = preview["sha256"]
    preview["roles"].clear()
    preset.roles.clear()
    bindings["reader"] = "review/critic"
    assert preset.snapshot()["roles"] == {"reader": "review/verifier"}
    assert preset.snapshot()["sha256"] == digest
    assert resolve_preset(section, "team").snapshot()["sha256"] != digest


def test_ballot_audit_uses_one_sealed_vote_and_reopens_without_a_new_request(tmp_path, monkeypatch):
    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ticket.txt").write_text("Only option B preserves every acknowledged write.\n")
    (tmp_path / "unrelated.txt").write_text("Unused private grant.\n")
    (tmp_path / "other.txt").write_text("Sibling seat only.\n")

    def wrong_vote(brief, _target):
        ticket = next(row for row in brief["source_passages"] if row["source"] == "ticket.txt")
        return json.dumps({
            "choice": "A", "rationale": "Only B preserves the writes.",
            "strongest_objection": "Read the cutover ticket.", "verification": "Check acknowledged writes.",
            "citations": [{"field": "rationale", "entry_id": ticket["entry_id"], "line": 1}],
        }), SimpleNamespace(provider="p", configured_instance="p", model="m", prompt_tokens=5, completion_tokens=3, total_tokens=8)

    def review(brief, _target):
        evidence = brief["review_evidence"]
        assert evidence["subject"]["ballot"]["choice"] == "A"
        assert evidence["subject"]["ballot"]["rationale"] == "Only B preserves the writes."
        assert "seat" not in evidence["origin"]
        [ticket] = brief["source_passages"]
        assert ticket["source"] == "ticket.txt"
        assert ticket["lines"] == [{"line": 1, "text": "Only option B preserves every acknowledged write."}]
        assert brief["options"] == ["supported", "contradicted", "insufficient"]
        return json.dumps({
            "choice": "contradicted", "rationale": "The ticket and rationale support B. The vote selects A.",
            "strongest_objection": "A later revision could change the decision.",
            "verification": "Confirm the ticket's recorded revision.",
            "citations": [{"field": "rationale", "entry_id": ticket["entry_id"], "line": 1}],
        }), SimpleNamespace(provider="z", configured_instance="z", model="judge", prompt_tokens=5, completion_tokens=3, total_tokens=8)

    def sibling_vote(brief, _target):
        [source] = brief["source_passages"]
        return json.dumps({
            "choice": "A", "rationale": "My own cited reasoning.",
            "strongest_objection": "Verify the scope.", "verification": "Read my source.",
            "citations": [{"field": "rationale", "entry_id": source["entry_id"], "line": 1}],
        }), SimpleNamespace(provider="q", configured_instance="q", model="m", prompt_tokens=5,
                            completion_tokens=3, total_tokens=8)

    result, provider = run_council(
        tmp_path, monkeypatch, ["reviewed=p/m", "sibling=q/m"],
        {"p:m#p": wrong_vote, "q:m#q": sibling_vote, "z:judge#z": review},
        "--source-workspace", "--line-citations", "--require-citations", "--record",
        "--cite", "reviewed=ticket.txt:1-1", "--cite", "reviewed=unrelated.txt:1-1", "--cite", "sibling=other.txt:1-1",
    )
    assert result.exit_code == 0, result.output
    original = json.loads(result.stdout)
    identifier = original["council_id"]
    runner = CliRunner()
    command = ["council", "audit", identifier, "reviewed", "--reviewer", "z:judge", "--prompt-ballots"]

    preview = runner.invoke(app, [*command, "--preview"])
    assert preview.exit_code == 0, (preview.output, preview.exception)
    plan = json.loads(preview.stdout)
    assert plan["audit_of"]["seat"] == "reviewed"
    assert {row["source"] for row in plan["sources"]["entries"].values()} == {"ticket.txt"}
    assert len(provider.calls) == 2

    from wairu.sessions.council_ballot_audit import prepare_ballot_audit
    from wairu.sessions.journal import default_journal

    with pytest.raises(ValueError, match="different parent session"):
        prepare_ballot_audit(default_journal(), str(tmp_path), identifier, "reviewed", 1, "auditor",
                             owner="session/unrelated")
    assert len(provider.calls) == 2

    receipt = runner.invoke(app, command)
    assert receipt.exit_code == 0, (receipt.output, receipt.exception)
    report = json.loads(receipt.stdout)
    assert report["recommendation"] == "contradicted"
    assert report["council_id"] == plan["council_id"] != identifier
    assert report["audit_of"] == plan["audit_of"]
    assert len(report["seats"][0]["source_citations"]) == 1
    memo = ["council", "memo", report["council_id"], "--format", "json"]
    private = runner.invoke(app, memo)
    assert private.exit_code == 0, private.output
    assert json.loads(private.stdout)["ballot_audit_origin"] == {
        key: value for key, value in plan["audit_of"].items() if key != "seat"
    }
    shareable = runner.invoke(app, [*memo, "--shareable"])
    assert shareable.exit_code == 0, shareable.output
    assert "ballot_audit_origin" not in json.loads(shareable.stdout)

    reopened = runner.invoke(app, command)
    assert reopened.exit_code == 0, (reopened.output, reopened.exception)
    assert json.loads(reopened.stdout) == report
    assert len(provider.calls) == 3
    from wairu.sessions.journal import JournalWriter

    journal = default_journal()
    workspace = str(tmp_path)
    opening = next(journal.replay(workspace, "council", report["council_id"]))["body"]
    assert opening["ballot_audit_seat"] == "reviewed"
    legacy = JournalWriter(journal, workspace, "local-cli", "council")
    foreign = JournalWriter(journal, workspace, "session/unrelated", "council")
    assert legacy.id != foreign.id
    asyncio.run(legacy.record("open", "council.opened", {key: val for key, val in opening.items()
                                                        if key != "ballot_audit_seat"}))
    asyncio.run(foreign.record("open", "council.opened", {**opening, "owner_parent": "session/unrelated"}))
    listing = ["council", "audits", identifier, "--round", "1", "--json"]
    result = runner.invoke(app, listing)
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout) == [
        {"council_id": legacy.id, "round": 1, "seat": "reviewed", "status": "unsealed", "verdict": None},
        {"council_id": report["council_id"], "round": 1, "seat": "reviewed", "status": "sealed",
         "verdict": "contradicted"},
    ]
    assert json.loads(runner.invoke(app, [*listing, "--seat", "sibling"]).stdout) == []
    assert runner.invoke(app, [*listing, "--round", "2"]).exit_code != 0
    assert len(provider.calls) == 3
    original_again = runner.invoke(app, ["council", "show", identifier])
    assert json.loads(original_again.stdout) == original
