"""Qualify a guarded council from roster preview to the exact OpenRouter account charge."""

import asyncio
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from tests.integration.test_repl_account_balance import intercept_requests
from wairu.cli.main import app

MODEL = "vendor/model"
CANONICAL = f"{MODEL}-20260826"
CRITIC = "vendor/critic"
FACILITATOR = "vendor/facilitator"
ENDPOINT = "upstream/fp4"
PROVIDER = "Upstream FP4"


@pytest.fixture
def managed_council(tmp_path, monkeypatch):
    pytest.importorskip("llmcore.providers.openrouter_spending")
    from llmcore.providers.openrouter_provider import OpenRouterProvider

    if not hasattr(OpenRouterProvider, "prepare_managed_text_quote"):
        pytest.skip("Requires the managed OpenRouter transport")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAIRU_FIXTURE_MANAGED_KEY", "fixture-council-key")
    monkeypatch.setattr("wairu.sessions.managed_accounting._RECOVERY_DELAYS", (0, 0, 0))
    profile = tmp_path / "council.toml"
    profile.write_text(
        '[llmcore]\ndefault_provider="router-fixture"\n'
        '[providers.router-fixture]\ntype="openrouter"\napi_key_env_var="WAIRU_FIXTURE_MANAGED_KEY"\n'
        'default_model="vendor/model"\nguarded_endpoint="upstream/fp4"\n'
        '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
    )
    calls = []
    prices = {"prompt": "0.0000000356", "completion": "0.0000000815"}
    billing = {"is_byok": False, "total_cost": 0.0000003564}
    completion = {"provider": PROVIDER, "http_status": 200, "canonical": {}}
    generations = {}

    def respond(request):
        calls.append((request.method, request.url.path))
        if request.url.host == "native-council.invalid":
            assert (request.method, request.url.path) == ("POST", "/v1/chat/completions")
            body = json.loads(request.content)
            assert body["stream"] is True and body["model"] == "deepseek-chat"
            ballot = {"choice": "A", "rationale": "Native review", "strongest_objection": "Check types",
                      "verification": "Run tests"}
            head = {"id": "native-fixture", "object": "chat.completion.chunk", "created": 0, "model": body["model"]}
            frames = [
                {**head, "choices": [{"index": 0, "delta": {"content": json.dumps(ballot)}, "finish_reason": "stop"}]},
                {**head, "choices": [], "usage": {"prompt_tokens": 55, "completion_tokens": 16, "total_tokens": 71}},
            ]
            events = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
            return 200, events.encode(), {"Content-Type": "text/event-stream"}
        assert request.url.host == "openrouter.ai"
        if request.url.path.startswith("/api/v1/model/"):
            requested = request.url.path.removeprefix("/api/v1/model/")
            assert requested in {MODEL, CRITIC, FACILITATOR}
            assert request.method == "GET" and "Authorization" not in request.headers
            if before_model_read := completion.get("on_model"):
                before_model_read()
            return 200, {"data": {
                "id": requested, "canonical_slug": completion["canonical"].get(requested, requested),
                **({"reasoning": completion["reasoning"]} if "reasoning" in completion else {}),
            }}
        if request.url.path.endswith("/endpoints"):
            model = request.url.path.removeprefix("/api/v1/models/").removesuffix("/endpoints")
            assert model in {MODEL, CRITIC, FACILITATOR}
            assert request.method == "GET" and "Authorization" not in request.headers
            if after_catalog_read := completion.get("on_catalog"):
                after_catalog_read()
            return 200, {"data": {"id": model, "endpoints": [{
                "model_id": model, "tag": ENDPOINT, "provider_name": PROVIDER, "context_length": 4096,
                "max_completion_tokens": completion.get("output_capacity", 512),
                "supported_parameters": completion.get("supported_parameters", ["max_tokens"]), "pricing": prices,
            }]}}
        assert request.headers["Authorization"] == "Bearer fixture-council-key"
        if request.url.path == "/api/v1/chat/completions":
            assert request.method == "POST"
            body = json.loads(request.content)
            expected = {"model", "messages", "stream", "max_tokens", "provider", "transforms", "plugins"}
            if check := completion.get("check_response_format"):
                expected.add("response_format")
                check(body["response_format"])
            elif completion.get("engine_reply") and "response_format" in body:
                expected.add("response_format")
            if effort := completion.get("expected_effort"):
                expected.add("reasoning")
                assert body["reasoning"] == {"effort": effort}
            model = body["model"]
            assert model in {MODEL, CRITIC, FACILITATOR} and body["max_tokens"] == completion.get("output_limit", 64)
            assert body["stream"] is completion.get("stream", False)
            if body["stream"]:
                expected.add("stream_options")
                assert body["stream_options"] == {"include_usage": True}
            assert set(body) == expected
            assert body["provider"] == {"only": [ENDPOINT], "allow_fallbacks": False, "require_parameters": True,
                                        "max_price": {"prompt": "0.036", "completion": "0.082", "request": "0"}}
            assert body["transforms"] == body["plugins"] == []
            if completion["http_status"] != 200:
                message = {"message": "private provider diagnostic"}
                if source := completion.get("limit_source"):
                    message["metadata"] = {"limit_source": source}
                return completion["http_status"], {"error": message}, completion.get("headers")
            engine_reply = completion.get("engine_reply")
            brief = {} if engine_reply else json.loads(body["messages"][-1]["content"])
            if check := completion.get("check_brief"):
                check(brief)
            if completion.get("require_citation_instruction"):
                assert any(
                    message["role"] == "system" and "For a non-null choice, include a nonempty" in message["content"]
                    for message in body["messages"]
                )
            if model == FACILITATOR:
                ballot = {"challenges": [{"source": "critic", "target": "voter", "field": "strongest_objection",
                                          "question": "Where is the rollback?"}]}
            else:
                if model == MODEL and brief.get("decision_stage", {}).get("phase") == "facilitated_vote":
                    assert brief["facilitator_question"]["source_text"] == "Needs rollback"
                ballot = {"choice": "A", "rationale": "Verified scope", "strongest_objection": "Needs rollback",
                          "verification": "Check the rollback fixture"}
                if completion.get("source_ballots"):
                    [passage] = brief["source_passages"]
                    quote = passage["text"].strip()
                    ballot.update(rationale=quote, citations=[{
                        "field": completion.get("citation_field", "rationale"),
                        "entry_id": passage["entry_id"], "quote": completion.get("citation_quote", quote),
                    }])
            output = json.dumps(ballot)
            if model == CRITIC and completion.get("source_ballots"):
                output = f"```json\n{output}\n```"
            output = engine_reply(body) if engine_reply else completion.get("output", output)
            finish_reason = completion.get("finish_reason", "stop")
            generation = f"gen-council-fixture-{len(generations) + 1}"
            generations[generation] = model
            if body["stream"]:
                mode = completion.get("stream_mode")
                head = {"id": generation, "object": "chat.completion.chunk", "created": 0,
                        "provider": completion["provider"], "model": completion.get("model", model)}
                def chunk(content, reason=None):
                    return {**head, "choices": [{"index": 0, "delta": {"content": content},
                                                 "finish_reason": reason}]}

                trailer = {**chunk("", finish_reason), "usage": {
                    "prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130,
                }}
                frames = [chunk(output[:16]), chunk(output[16:]), chunk("", finish_reason)]
                if mode != "missing_usage":
                    frames.append(trailer)
                if mode == "wrong_id":
                    frames[1]["id"] += "-other"
                elif mode == "in_band_error":
                    frames[1] = {"error": {"code": 502, "message": "private provider stream error"}}
                elif mode == "after_usage":
                    frames.append(chunk("Unexpected output"))
                events = ": OPENROUTER PROCESSING\n\n" + "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames)
                if mode != "missing_done":
                    events += "data: [DONE]\n\n"
                header_id = generation + "-other" if mode == "wrong_header" else generation
                return 200, events.encode(), {"Content-Type": "text/event-stream", "X-Generation-Id": header_id}
            return 200, {"id": generation, "object": "chat.completion", "created": 0,
                         "provider": completion["provider"], "model": completion.get("model", model), "choices": [{"index": 0,
                         "finish_reason": finish_reason, "message": {"role": "assistant", "content": output}}],
                         "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}}
        assert (request.method, request.url.path) == ("GET", "/api/v1/generation")
        if on_account := completion.get("on_account"):
            on_account()
        generation = request.url.params["id"]
        model = generations[generation]
        if statuses := completion.get("account_statuses"):
            status = statuses.pop(0)
            if status != 200:
                headers = {"Retry-After": "1"} if status == 429 else {}
                return status, {"error": {"message": "private accounting diagnostic"}}, headers
        return 200, {"data": {"id": generation, "model": completion["canonical"].get(model, model), "provider_name": PROVIDER,
                             "cancelled": False, "native_tokens_prompt": 90, "native_tokens_completion": 20, **billing}}

    intercept_requests(monkeypatch, respond)
    runner = CliRunner()

    def invoke(*command):
        return runner.invoke(app, ["--config", str(profile), *command])

    created = invoke("budget", "create", "--usd", "0.001", "--max-output-tokens", "64",
                     "--accounting-wait-seconds", "95")
    assert created.exit_code == 0, created.output
    budget = json.loads(created.output)["budget_id"]
    command = ("council", "run", "--method", "single", "--budget", budget, "--seat", f"voter=router-fixture:{MODEL}",
               "--question", "How should we migrate?", "--option", "A", "--option", "B")
    return invoke, command, budget, calls, prices, billing, completion


@pytest.mark.parametrize(("engine", "cut"), [
    ("lite", "accounting_pending"), ("lite", "settled_before_publication"),
    ("darwin", "accounting_pending"), ("darwin", "settled_before_publication"), ("darwin", "host_deadline"),
    ("darwin", "offline_published"), ("darwin", "offline_accounting"), ("darwin", "offline_next_phase"),
])
async def test_managed_participant_recovers_original_training_reply(tmp_path, managed_council, monkeypatch, cut, engine):
    import sqlite3
    import subprocess

    from grimoire import Grimoire
    from grimoire.models import MessageBlock, MessageRole, Spell
    from grimoire.personas import PersonaDraft
    from grimoire.store.repo import GrimoireRepo

    from wairu.repl.participants import participants_command
    from wairu.repl.session import REPLSession
    from wairu.sessions.journal import default_journal
    from wairu.sessions.participant_memory import owner_participant_memory
    from wairu.sessions.participants import ADVICE, ConversationParticipants

    producer = pytest.importorskip("semantiscan.memory.persona")
    if not hasattr(producer.PersonaProposalSource, "artifact"):
        pytest.skip("Semantiscan build predates model extraction")
    invoke, _, budget, calls, _, _, completion = managed_council
    excerpt = "Verify the rollback fixture before the schema cutover."
    lesson = "Require a verified rollback fixture before a schema cutover."
    (tmp_path / "guide.md").write_text(f"# Operations\n{excerpt}\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("add", "--", "guide.md")
    git("-c", "commit.gpgsign=false", "-c", "user.email=fixture@example.invalid", "-c", "user.name=Fixture",
        "commit", "-qm", "Pin a synthetic guide")
    commit = git("rev-parse", "HEAD")
    pack = tmp_path / "personas"
    pack.mkdir()
    GrimoireRepo.load(pack).write_spell(Spell(
        id="review/managed", name="Release reviewer", version="1.0.0",
        attributes={"grimoire_role": {"schema": "grimoire.role.v1", "output": ADVICE, "effects": []}},
        raw_blocks=[MessageBlock(role=MessageRole.SYSTEM, content="Review the exact source.")],
    ))
    persona = Grimoire(pack).persona_catalog().publish_persona(PersonaDraft.model_validate({
        "display_name": "Release reviewer",
        "modes": [{"purpose": "conversation", "role_id": "review/managed", "output": ADVICE}],
    }), operation_id="publish")
    profile = tmp_path / "council.toml"
    with profile.open("a") as config:
        config.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n")
        config.write('\n[wairu.coordination.participants]\ndarwin_planning_mode="first"\ndarwin_max_model_attempts=2\n')
    if cut == "host_deadline":
        from wairu.sessions import openrouter_recovery, participant_darwin

        deadline = None
        read_managed = openrouter_recovery.read_managed_text_reply

        def host_timeout(seconds):
            nonlocal deadline
            deadline = asyncio.timeout(seconds)
            return deadline

        async def expire_after_staging(*args, **kwargs):
            if kwargs.get("initial_pending") is not None:
                assert deadline is not None
                deadline.reschedule(asyncio.get_running_loop().time())
                await asyncio.Future()
            return await read_managed(*args, **kwargs)

        monkeypatch.setattr(participant_darwin, "asyncio", SimpleNamespace(timeout=host_timeout, to_thread=asyncio.to_thread))
        monkeypatch.setattr(openrouter_recovery, "read_managed_text_reply", expire_after_staging)

    def check_brief(brief):
        assert set(brief) == {"task", "artifact_excerpt"}
        assert brief["artifact_excerpt"].rstrip() == excerpt

    answer = json.dumps({"lesson": lesson, "quote": "Verify the rollback fixture"})
    completion["canonical"] = {MODEL: CANONICAL}
    if engine == "darwin":
        def engine_reply(wire):
            assert excerpt in wire["messages"][-1]["content"] and not wire.get("tools")
            if any("This hosted run has no tools" in row["content"] for row in wire["messages"][:-1]):
                return f"Final Answer: {answer}"
            return "Plan:\n1. Check the original rollback requirement."

        completion["engine_reply"] = engine_reply
    else:
        completion.update(output=answer, check_brief=check_brief)
    journal = default_journal()
    workspace = str(tmp_path.resolve())
    host = ConversationParticipants(journal, workspace, "managed-training")
    session = REPLSession(config_path=profile, session_id=host.conversation, engine="lite")
    pending_accounting = cut in {"accounting_pending", "host_deadline", "offline_accounting", "offline_next_phase"}
    try:
        await session.initialize()
        await participants_command(session, f"memory create persona:{persona.persona_id}")
        with journal.transaction() as db:
            space, = db.execute("SELECT id FROM semantiscan_persona_spaces").fetchone()
        invitation = f"invite reviewer persona:{persona.persona_id} --route router-fixture:{MODEL} --budget {budget}"
        invited = await participants_command(session, f"{invitation} --engine {engine} --memory {space}")
        assert "managed OpenRouter" in invited
        operation = "d" * 32
        command = f"memory extract-git {space} @reviewer guide.md --commit {commit} --lines 2:2 --op {operation}"
        if pending_accounting:
            completion["account_statuses"] = [404 if cut == "host_deadline" else 401]
            result = await participants_command(session, command)
            assert "accounting pending" in result
        else:
            with journal.transaction(write=True) as db:
                db.execute("""CREATE TRIGGER block_participant_publish BEFORE INSERT ON events
                    WHEN NEW.kind='participant.replied' BEGIN SELECT RAISE(ABORT,'publication interrupted'); END""")
            with pytest.raises(sqlite3.IntegrityError, match="publication interrupted"):
                await participants_command(session, command)
            with journal.transaction(write=True) as db:
                db.execute("DROP TRIGGER block_participant_publish")
        saved = host.snapshot()
        request_id, = saved.requests
        assert not saved.outcomes
        with journal.transaction() as db:
            assert owner_participant_memory(db, workspace, space).current() == []
    finally:
        await session.cleanup()

    if cut == "offline_next_phase":
        online = REPLSession(config_path=profile, session_id=host.conversation, engine="lite")
        try:
            await online.initialize()
            assert "phase ready" in await participants_command(online, f"recover {request_id}")
        finally:
            await online.cleanup()

    if cut.startswith("offline_"):
        prior_calls = list(calls)
        prior_starts = host.snapshot().managed_phase_starts
        with monkeypatch.context() as offline:
            offline.delenv("WAIRU_FIXTURE_MANAGED_KEY")
            cold = REPLSession(config_path=profile, session_id=host.conversation, engine="lite")
            try:
                await cold.initialize()
                assert cold._llmcore is None
                flag = " --continue" if cut == "offline_next_phase" else ""
                if cut == "offline_published":
                    from llmcore.api import LLMCore

                    describe = LLMCore.describe_hosted_advice_engine

                    def changed_engine(client, name, *, replayable=False, reflect_initial_context=False):
                        descriptor = describe(client, name, replayable=replayable,
                                              reflect_initial_context=reflect_initial_context)
                        return {**descriptor, "version": "fixture-changed"}

                    with monkeypatch.context() as changed:
                        changed.setattr(LLMCore, "describe_hosted_advice_engine", changed_engine)
                        refused = await participants_command(cold, f"recover {request_id}")
                    assert "engine changed" in refused and not host.snapshot().outcomes
                    assert host.snapshot().managed_phase_starts == prior_starts and calls == prior_calls
                recovered = await participants_command(cold, f"recover {request_id}{flag}")
                if cut == "offline_published":
                    assert "Created proposal" in recovered and "USD 0.000000714" in recovered
                    assert await participants_command(cold, f"recover {request_id}") == recovered
                else:
                    assert ("provider unavailable" if flag else "accounting pending") in recovered
                    assert not host.snapshot().outcomes
                    assert host.snapshot().managed_phase_starts == prior_starts
                assert calls == prior_calls
            finally:
                await cold.cleanup()

    reopened = REPLSession(config_path=profile, session_id=host.conversation, engine="lite")
    try:
        await reopened.initialize()
        recovery = await participants_command(reopened, f"recover {request_id}")
        if engine == "darwin" and pending_accounting:
            assert "phase ready" in recovery
            assert calls.count(("POST", "/api/v1/chat/completions")) == 1
            assert "/participants recover " + request_id + " --continue" in recovery
            recovery = await participants_command(reopened, f"recover {request_id} --continue")
        expected_nusd = 714 if engine == "darwin" else 357
        assert "Created proposal" in recovery and f"USD 0.{expected_nusd:09d}" in recovery
        count = len(calls)
        assert await participants_command(reopened, f"recover {request_id}") == recovery
        assert len(calls) == count
    finally:
        await reopened.cleanup()
    phases = 2 if engine == "darwin" else 1
    assert calls.count(("POST", "/api/v1/chat/completions")) == phases
    assert calls.count(("GET", "/api/v1/generation")) == phases + int(pending_accounting)
    reply = host.snapshot().outcomes[request_id]
    assert reply["completion_recovered"] and reply["charged_nusd"] == expected_nusd
    if engine == "darwin":
        assert [charge["phase"] for charge in reply["managed_phase_charges"]] == ["cognitive.plan", "cognitive.think"]
        assert len({charge["attempt"] for charge in reply["managed_phase_charges"]}) == 2
        assert reply["usage"] == {"prompt_tokens": 180, "completion_tokens": 40, "total_tokens": 220,
                                  "token_source": "provider"}
    else:
        assert reply["openrouter_spend"]["billed_model"] == CANONICAL
    with journal.transaction() as db:
        pending, = owner_participant_memory(db, workspace, space).current()
        assert pending.state == "proposed" and pending.text == lesson
        assert db.execute("SELECT count(*) FROM openrouter_council_completions").fetchone()[0] == 0
    spend = invoke("budget", "show", budget, "--attempts", "--by-workload")
    assert spend.exit_code == 0, spend.output
    report = json.loads(spend.output)
    assert report["settled"] == expected_nusd and report["held"] == 0
    assert report["workloads"]["participant"]["attempts"] == phases


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_managed_roster_rejects_a_repriced_endpoint_then_publishes_its_exact_charge(managed_council, stream):
    from wairu.sessions.journal import default_journal

    invoke, command, budget, calls, prices, _, completion = managed_council
    if stream:
        command = (*command, "--guarded-stream")
        completion["stream"] = True

        def check_release_boundary():
            with default_journal().transaction() as db:
                assert db.execute("SELECT state FROM swarm_slots").fetchone()[0] == "active"
                assert db.execute("SELECT count(*) FROM openrouter_council_completions").fetchone()[0] == 1
                assert db.execute("SELECT count(*) FROM events WHERE kind='seat.returned'").fetchone()[0] == 0

        completion["on_account"] = check_release_boundary
    preview = invoke(*command, "--preview-roster")
    assert preview.exit_code == 0, preview.output
    roster = json.loads(preview.output)["roster_preview"]
    if stream:
        assert roster["transport"] == "guarded-managed-openrouter-stream-v1"
    [seat] = roster["seats"]
    assert seat["openrouter_quote"]["endpoint"] == ENDPOINT and seat["attempt_ceiling_nusd"] == 152704
    prices["prompt"] = "0.00000005"
    rejected = invoke(*command, "--expect-roster", roster["sha256"])
    assert rejected.exit_code == 2 and all(method == "GET" for method, _ in calls)
    assert json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"] == []

    prices["prompt"] = "0.0000000356"
    result = invoke(*command, "--expect-roster", roster["sha256"])
    assert result.exit_code == 0, result.output
    memo = json.loads(result.output)
    assert (memo["status"], memo["recommendation"]) == ("advisory", "A")
    [ballot] = memo["seats"]
    assert ballot["usage"]["prompt_tokens"] == 90 and ballot["usage"]["completion_tokens"] == 20
    assert ballot["openrouter_spend"]["reported_fee_usd"] == "0.0000003564"
    account = json.loads(invoke("budget", "show", budget, "--attempts").output)
    [attempt] = account["attempts"]
    assert attempt["settled"] == 357 and attempt["state"] == "settled"
    assert attempt["receipt"]["openrouter_generation_sha256"] == ballot["openrouter_spend"]["openrouter_generation_sha256"]
    assert [(method, path) for method, path in calls if not path.startswith(("/api/v1/model/", "/api/v1/models/"))] == [
        ("POST", "/api/v1/chat/completions"), ("GET", "/api/v1/generation"),
    ]
    assert "gen-council-fixture" not in json.dumps(memo)


@pytest.mark.parametrize("cut", [
    "none", "pending-plan", "lost-think", "before-ballot-publication", "retry-think", "retry-ballot",
])
def test_managed_darwin_council_recovers_exact_phases(managed_council, tmp_path, monkeypatch, cut):
    from wairu.sessions.council_decision import model_identity
    from wairu.sessions.journal import default_journal

    invoke, _, budget, calls, _, _, completion = managed_council
    with (tmp_path / "council.toml").open("a") as config:
        config.write('\n[wairu.council]\ndarwin_planning_mode="first"\ndarwin_max_model_attempts=2\n')
    completion.update(stream=True, canonical={MODEL: CANONICAL},
                      supported_parameters=["max_tokens", "response_format", "structured_outputs"])
    observed = []
    payloads = {}
    advice = "Compare the byte projection against the admitted source."
    ballot = json.dumps({"choice": "A", "rationale": "Check the receipt.", "strongest_objection": "Cost.",
                         "verification": "Independently verify the receipt."})
    journal = default_journal()

    def respond(body):
        prompt = body["messages"][-1]["content"]
        if body["model"] == CRITIC:
            observed.append("lite")
            assert "darwin_advice" not in prompt and body["response_format"]["type"] == "json_schema"
            return ballot
        if prompt.startswith("{"):
            observed.append("ballot")
            assert json.loads(prompt)["darwin_advice"] == advice
            assert body["response_format"]["type"] == "json_schema"
            if cut == "retry-ballot" and observed.count("ballot") == 1:
                payloads["ballot"] = body
                completion["stream_mode"] = "in_band_error"
            elif cut == "retry-ballot":
                assert body == payloads["ballot"]
                completion.pop("stream_mode")
                completion["account_statuses"] = [401]
            if cut == "before-ballot-publication":
                with journal.transaction(write=True) as db:
                    db.execute("""CREATE TRIGGER cut_council_ballot BEFORE INSERT ON events
                        WHEN NEW.kind='seat.returned' AND json_extract(NEW.body,'$.record.seat')='engine'
                        BEGIN SELECT RAISE(ABORT,'publication interrupted'); END""")
            return ballot
        assert "response_format" not in body and "tools" not in body
        if "This hosted run has no tools" in body["messages"][0]["content"]:
            observed.append("think")
            if cut in {"lost-think", "retry-think"} and observed.count("think") == 1:
                payloads["think"] = body
                completion["stream_mode"] = "missing_done"
            elif cut == "retry-think":
                assert body == payloads["think"]
                completion.pop("stream_mode")
            return f"Final Answer: {advice}"
        observed.append("plan")
        if cut == "pending-plan":
            completion["account_statuses"] = [401]
        return "Plan:\n1. Compare the admitted evidence."

    completion["engine_reply"] = respond
    run = (
        "council", "run", "--budget", budget, "--guarded-stream", "--order", "fixed",
        "--seat", f"reader=router-fixture:{CRITIC}", "--seat", f"engine=router-fixture:{MODEL}?engine=darwin",
        "--question", "Which release decision does the receipt support?", "--option", "A", "--option", "B",
        "--max-rounds", "1", "--structured-ballots",
    )
    preview = invoke(*run, "--preview-roster")
    assert preview.exit_code == 0, preview.output
    roster = json.loads(preview.stdout)["roster_preview"]
    assert roster["seats"][1]["engine_descriptor"]["recovery"] == "phase_prefix"
    trace_file = tmp_path / "darwin-first-dispatch.jsonl"
    trace_flags = ("--trace-file", str(trace_file), "--trace-http") if cut == "retry-ballot" else ()
    result = invoke(*run, "--expect-roster", roster["sha256"], *trace_flags)
    if cut != "none":
        assert result.exit_code != 0, result.output
        [stream] = journal.streams(str(tmp_path), "council")
        council_id = stream["id"]
        if cut == "before-ballot-publication":
            assert observed == ["lite", "plan", "think", "ballot"]
            with journal.transaction(write=True) as db:
                db.execute("DROP TRIGGER cut_council_ballot")
        elif cut == "pending-plan":
            assert observed == ["lite", "plan"]
            status = invoke("council", "show", council_id)
            assert status.exit_code == 0, status.output
            [pending] = json.loads(status.stdout)["unconfirmed"]
            assert pending["phase"]["name"] == "cognitive.plan"
            assert pending["phase"]["accounting"] == "unknown" and pending["completion_saved"]
        elif cut in {"lost-think", "retry-think", "retry-ballot"}:
            expected = ["lite", "plan", "think"] + (["ballot"] if cut == "retry-ballot" else [])
            assert observed == expected
            held = json.loads(invoke("budget", "show", budget, "--attempts").stdout)
            assert [row["state"] for row in held["attempts"]].count("unknown") == 1
            if cut == "retry-ballot":
                status = invoke("council", "show", council_id)
                assert status.exit_code == 0, status.output
                [pending] = json.loads(status.stdout)["unconfirmed"]
                assert pending["phase"]["name"] == "council.ballot"
                assert pending["phase"]["status_code"] == 200
                assert pending["phase"]["stream_error_code"] == 502
                assert not pending.get("completion_saved")
                snapshot = invoke("council", "watch", council_id, "--once", "--json")
                assert snapshot.exit_code == 0, snapshot.output
                engine = next(seat for seat in json.loads(snapshot.stdout)["seats"] if seat["ordinal"] == 2)
                assert engine["status_code"] == 200 and engine["stream_error_code"] == 502
                traced = invoke("trace", "timeline", str(trace_file))
                assert traced.exit_code == 0, traced.output
                assert '"status_source": "stream"' in traced.stdout
                exported = tmp_path / "shareable.jsonl"
                export = invoke("trace", "export", str(trace_file), "--output", str(exported))
                assert export.exit_code == 0, export.output
                public = invoke("trace", "show", str(exported), "--tree")
                assert public.exit_code == 0, public.output
                assert "stream error 502" in public.stdout and "HTTP 502" not in public.stdout
                for output in (trace_file.read_text(), snapshot.stdout, status.stdout, exported.read_text()):
                    assert "private provider stream error" not in output
        else:
            raise AssertionError(cut)
        result = invoke("council", "resume", council_id)
        if cut == "lost-think":
            assert result.exit_code == 2 and "unconfirmed outcome" in result.output
            assert observed == ["lite", "plan", "think"]
            return
        if cut in {"retry-think", "retry-ballot"}:
            assert result.exit_code == 2 and "unconfirmed outcome" in result.output
            assert observed == expected
            pending = json.loads(invoke("council", "show", council_id).stdout)
            [interrupted] = pending["unconfirmed"]
            phase = interrupted["phase"]["started_seq"]
            previous_plan = next(row["seq"] for row in journal.replay(str(tmp_path), "council", council_id)
                                 if row["kind"] == "seat.phase_started")
            command = ("council", "resume", council_id, "--retry-unknown-at", str(pending["through_seq"]),
                       "--retry-request")
            stale = invoke(*command, str(previous_plan))
            assert stale.exit_code == 2
            assert observed == expected
            if cut == "retry-ballot":
                with journal.transaction(write=True) as db:
                    db.execute("""CREATE TRIGGER cut_phase_retry BEFORE INSERT ON events
                        WHEN NEW.kind='seat.phase_started' AND json_extract(NEW.body,'$.phase_attempt')=2
                        BEGIN SELECT RAISE(ABORT,'retry dispatch interrupted'); END""")
            result = invoke(*command, str(phase))
            if cut == "retry-ballot":
                assert result.exit_code != 0 and observed == expected
                rows = list(journal.replay(str(tmp_path), "council", council_id))
                assert rows[-1]["kind"] == "owner.phase_retry_authorized"
                assert rows[-1]["body"]["retry_of"] == phase
                with journal.transaction(write=True) as db:
                    db.execute("DROP TRIGGER cut_phase_retry")
                result = invoke("council", "resume", council_id)
                assert result.exit_code == 1, result.output
                [still_pending] = json.loads(result.stdout)["unconfirmed"]
                assert still_pending["phase"]["phase_attempt"] == 2 and still_pending["completion_saved"]
                assert observed == [*expected, "ballot"]
                result = invoke("council", "resume", council_id)
            trace = json.loads(invoke("council", "timeline", council_id).stdout)["events"]
            [replacement] = [row for row in trace if row["kind"] == "seat.phase_started" and row.get("phase_attempt") == 2]
            assert replacement["retry_of"] == phase and replacement["return_sequence"] > replacement["sequence"]
    assert result.exit_code == 0, result.output
    memo = json.loads(result.stdout)
    expected_phases = ["lite", "plan", "think", "ballot"]
    if cut.startswith("retry-"):
        duplicated = cut.removeprefix("retry-")
        expected_phases.insert(expected_phases.index(duplicated), duplicated)
    assert observed == expected_phases
    assert memo["recommendation"] == "A"
    lite, darwin = memo["seats"]
    assert lite["status"] == darwin["status"] == "voted"
    assert model_identity(darwin) == ("openrouter", CANONICAL)
    assert [phase["phase"] for phase in darwin["engine_phases"]] == ["cognitive.plan", "cognitive.think", "council.ballot"]
    assert darwin["usage"]["total_tokens"] == 330
    stats = invoke("council", "usage", memo["council_id"], "--round", "1", "--attempts")
    assert stats.exit_code == 0, stats.output
    attempts = json.loads(stats.stdout)["attempts"]
    engine = [row for row in attempts if row["seat"] == "engine"]
    assert sorted(row["model_call"] for row in engine if row["state"] == "settled") == [1, 2, 3]
    charged = json.loads(invoke("budget", "show", budget, "--attempts").stdout)
    assert charged["settled"] == 1428
    if cut.startswith("retry-"):
        [retry] = [row for row in engine if row.get("phase_attempt") == 2]
        [interrupted] = [row for row in engine if row["state"] == "unknown"]
        assert retry["model_call"] == interrupted["model_call"]
        assert interrupted["held"] == charged["held"] == held["held"] > 0
        assert len(charged["attempts"]) == 5
    else:
        assert charged["held"] == 0 and len(charged["attempts"]) == 4
    with journal.transaction() as db:
        assert db.execute("SELECT count(*) FROM openrouter_council_completions").fetchone()[0] == 0


@pytest.mark.parametrize("mode", ["missing_done", "missing_usage", "wrong_id", "wrong_header", "in_band_error", "after_usage"])
def test_incomplete_managed_stream_keeps_the_hold_and_never_publishes(managed_council, mode):
    invoke, command, budget, calls, _, _, completion = managed_council
    completion.update(stream=True, stream_mode=mode)
    result = invoke(*command, "--guarded-stream")
    assert result.exit_code == 1, result.output
    memo = json.loads(result.output)
    assert memo["seats"][0]["status"] == "budget_unconfirmed" and not memo["recommendation"]
    if mode == "in_band_error":
        diagnostics = memo["seats"][0]["provider_diagnostics"]
        assert diagnostics["failure"] == {"kind": "service_error", "status_code": 502, "status_source": "stream"}
        [route] = diagnostics["routes"]
        assert route["status_code"] == 502 and route["status_source"] == "stream"
    [attempt] = json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"]
    assert attempt["state"] == "unknown"
    assert "Verified scope" not in result.output and "private provider stream error" not in result.output
    assert calls.count(("POST", "/api/v1/chat/completions")) == 1
    assert calls.count(("GET", "/api/v1/generation")) == 0


@pytest.mark.parametrize("fault", ["unmatched_upstream", "changed_model", "byok", "overrun", "rate_limit"])
def test_unverified_managed_response_keeps_a_hold_or_overrun_without_a_vote(managed_council, fault):
    invoke, command, budget, calls, _, billing, completion = managed_council
    if fault == "unmatched_upstream":
        completion["provider"] = "Different provider"
    elif fault == "changed_model":
        completion["model"] = MODEL + "-dated"
    elif fault == "byok":
        billing["is_byok"] = True
    elif fault == "overrun":
        billing["total_cost"] = 0.0005
    else:
        completion["http_status"] = 429
    result = invoke(*command)
    assert result.exit_code == 1, result.output
    memo = json.loads(result.output)
    assert memo["recommendation"] is None and memo["seats"][0]["status"] == "budget_unconfirmed"
    balance = json.loads(invoke("budget", "show", budget, "--attempts").output)
    [attempt] = balance["attempts"]
    assert attempt["state"] == ("overrun" if fault == "overrun" else "unknown")
    assert calls.count(("POST", "/api/v1/chat/completions")) == 1
    assert calls.count(("GET", "/api/v1/generation")) == (1 if fault in {"byok", "overrun"} else 0)


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_managed_facilitator_and_both_voters_settle_before_reopening_the_memo(managed_council, stream):
    invoke, command, budget, calls, _, _, completion = managed_council
    command = (
        *("facilitated" if value == "single" else value for value in command),
        "--seat", f"critic=router-fixture:{CRITIC}", "--facilitator", f"router-fixture:{FACILITATOR}",
    )
    if stream:
        command = (*command, "--guarded-stream")
        completion["stream"] = True
    result = invoke(*command)
    assert result.exit_code == 0, result.output
    memo = json.loads(result.output)
    assert memo["recommendation"] == "A"
    assert memo["facilitation"]["challenges"][0]["source_text"] == "Needs rollback"
    assert memo["facilitation"]["openrouter_spend"]["reported_fee_usd"] == "0.0000003564"
    assert memo["support"]["A"]["distinct_model_identities"] == 2
    assert calls.count(("POST", "/api/v1/chat/completions")) == 5
    assert calls.count(("GET", "/api/v1/generation")) == 5
    balance = json.loads(invoke("budget", "show", budget, "--attempts").output)
    assert len(balance["attempts"]) == 5 and balance["settled"] == 5 * 357 and balance["held"] == 0
    before_reopen = list(calls)
    reopened = invoke("council", "show", memo["council_id"])
    assert reopened.exit_code == 0, reopened.output
    assert json.loads(reopened.output) == memo and calls == before_reopen


def test_managed_stream_and_native_pool_preserve_their_distinct_receipts(managed_council):
    invoke, command, original_budget, calls, _, _, completion = managed_council
    completion["stream"] = True
    with Path("council.toml").open("a") as profile:
        profile.write(
            '\n[providers.deepseek]\ntype="deepseek"\nbase_url="https://native-council.invalid/v1"\n'
            'api_key_env_var="WAIRU_FIXTURE_MANAGED_KEY"\nresponses_api="never"\nthinking="disabled"\n'
            '[routing.pools.native]\nstrategy="priority"\ntargets=["deepseek:deepseek-chat","deepseek:deepseek-reasoner"]\n'
        )
    created = invoke("budget", "create", "--usd", "0.5", "--max-output-tokens", "64")
    assert created.exit_code == 0, created.output
    budget = json.loads(created.output)["budget_id"]
    command = (*(budget if arg == original_budget else arg for arg in (*command[:2], *command[4:])),
               "--seat", "critic=pool:native", "--guarded-stream")
    preview = invoke(*command, "--preview-roster")
    assert preview.exit_code == 0, preview.output
    roster = json.loads(preview.output)["roster_preview"]
    assert roster["transport"] == "guarded-managed-openrouter-stream-v1"
    assert len(roster["seats"][1]["candidates"]) == 2
    result = invoke(*command, "--expect-roster", roster["sha256"])
    assert result.exit_code == 0, result.output
    memo = json.loads(result.output)
    router, native = memo["seats"]
    assert memo["recommendation"] == "A"
    assert router["openrouter_spend"]["reported_fee_usd"] == "0.0000003564"
    assert native["pool_spend"]["price_revision"] and native["resolved"] == "deepseek:deepseek-chat"
    assert calls.count(("POST", "/v1/chat/completions")) == 1
    before_reopen = list(calls)
    reopened = invoke("council", "show", memo["council_id"])
    assert reopened.exit_code == 0 and json.loads(reopened.output) == memo and calls == before_reopen


def test_pause_during_catalog_recheck_fences_spend_admission(managed_council):
    from wairu.cli.commands.council import recorded_councils
    from wairu.sessions.council_review import pause_council
    from wairu.sessions.journal import JournalWriter, default_journal

    invoke, command, budget, calls, _, _, completion = managed_council

    def pause_open_council():
        if len(calls) == 4:
            [active] = recorded_councils()
            writer = JournalWriter(default_journal(), str(Path.cwd()), "local-cli", "council", active["id"])
            pause_council(writer, 1, 1, 0)

    completion["on_catalog"] = pause_open_council
    result = invoke(*command)
    assert result.exit_code == 0, result.output
    memo = json.loads(result.output)
    assert memo["status"] == "paused"
    assert not any(event["kind"] == "round.sealed" for event in memo["events"])
    assert len(calls) == 4 and all(method == "GET" for method, _ in calls)
    assert json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"] == []


@pytest.mark.parametrize(("stream", "change"), [
    (False, "buffered"), (False, "auto"), (True, "streamed"), (True, "recovered"),
    (True, "withdrawn"), (False, "unsupported"), (False, "disabled"),
], ids=["buffered", "auto", "streamed", "recovered", "withdrawn", "unsupported", "disabled"])
def test_managed_council_pins_structured_ballot_support(managed_council, monkeypatch, stream, change):
    invoke, command, budget, calls, _, _, completion = managed_council
    structured = change != "disabled"
    if change != "auto":
        command += ("--structured-ballots" if structured else "--prompt-ballots",)
    if stream:
        command += ("--guarded-stream",)
        completion["stream"] = True
    completion["supported_parameters"] = ["max_tokens", "response_format"]
    if change != "unsupported":
        completion["supported_parameters"].append("structured_outputs")
    preview = invoke(*command, "--preview-roster")
    if change == "unsupported":
        assert preview.exit_code == 2 and "advertises structured outputs" in preview.output
        assert all(method == "GET" for method, _ in calls)
        return

    assert preview.exit_code == 0, preview.output
    roster = json.loads(preview.stdout)["roster_preview"]
    [seat] = roster["seats"]
    assert seat["openrouter_quote"].get("structured_outputs", False) is structured
    assert bool(roster["generation_policy"].get("structured_ballots")) is structured

    def check_schema(value):
        assert value["type"] == "json_schema"
        schema = value["json_schema"]
        assert schema["strict"] is True
        assert set(schema["schema"]["required"]) == {"choice", "rationale", "strongest_objection", "verification"}
        assert schema["schema"]["properties"]["choice"]["enum"] == ["A", "B", None]

    if structured:
        completion["check_response_format"] = check_schema
    if change == "withdrawn":
        first = len(calls)

        def withdraw():
            if len(calls) == first + 4:
                completion["supported_parameters"].remove("structured_outputs")

        completion["on_catalog"] = withdraw
    if change == "recovered":
        monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", (0, 0, 0))
        completion["account_statuses"] = [404] * 4

    result = invoke(*command, "--expect-roster", roster["sha256"])
    if change == "recovered":
        assert result.exit_code == 1, result.output
        memo = json.loads(result.stdout)
        assert memo["unconfirmed"][0]["completion_saved"]
        result = invoke("council", "resume", memo["council_id"])
    if change == "withdrawn":
        assert result.exit_code == 1, result.output
        assert json.loads(result.stdout)["seats"][0]["status"] == "budget_denied"
        assert all(method == "GET" for method, _ in calls)
        assert json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"] == []
        return
    assert result.exit_code == 0, result.output
    memo = json.loads(result.stdout)
    assert memo["recommendation"] == "A" and memo["seats"][0]["status"] == "voted"
    assert memo["seats"][0].get("completion_recovered", False) is (change == "recovered")
    assert calls.count(("POST", "/api/v1/chat/completions")) == 1
    charged = json.loads(invoke("budget", "show", budget).stdout)
    assert charged["settled"] == 357 and charged["held"] == 0


def test_endpoint_repricing_between_roster_and_dispatch_never_reserves(managed_council):
    invoke, command, budget, calls, prices, _, completion = managed_council

    def reprice():
        if len(calls) == 4:
            prices["prompt"] = "0.00000005"

    completion["on_catalog"] = reprice
    result = invoke(*command)
    assert result.exit_code == 1, result.output
    memo = json.loads(result.output)
    assert memo["recommendation"] is None and memo["seats"][0]["status"] == "budget_denied"
    assert len(calls) == 4 and all(method == "GET" for method, _ in calls)
    assert json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"] == []


@pytest.mark.parametrize("wire_model", [MODEL, CANONICAL])
def test_catalog_canonical_model_matches_the_billed_generation(managed_council, wire_model):
    invoke, command, budget, calls, _, _, completion = managed_council
    completion["canonical"][MODEL] = CANONICAL
    completion["model"] = wire_model
    preview = invoke(*command, "--preview-roster")
    assert preview.exit_code == 0, preview.output
    roster = json.loads(preview.output)["roster_preview"]
    assert roster["seats"][0]["openrouter_quote"]["canonical_model"] == CANONICAL

    result = invoke(*command, "--expect-roster", roster["sha256"])
    assert result.exit_code == 0, result.output
    memo = json.loads(result.output)
    [ballot] = memo["seats"]
    assert ballot["reported_model"] == wire_model and ballot["openrouter_spend"]["billed_model"] == CANONICAL
    [attempt] = json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"]
    assert attempt["settled"] == 357 and attempt["receipt"]["model"] == MODEL
    assert attempt["receipt"]["billed_model"] == CANONICAL
    before_reopen = list(calls)
    assert json.loads(invoke("council", "show", memo["council_id"]).output) == memo
    assert calls == before_reopen


def test_catalog_canonical_revision_change_is_fenced_before_spend(managed_council):
    invoke, command, budget, calls, _, _, completion = managed_council
    completion["canonical"][MODEL] = CANONICAL

    def change_revision():
        if len(calls) == 3:
            completion["canonical"][MODEL] = f"{MODEL}-20261002"

    completion["on_model"] = change_revision
    result = invoke(*command)
    assert result.exit_code == 1, result.output
    memo = json.loads(result.output)
    assert memo["seats"][0]["status"] == "budget_denied"
    assert len(calls) == 4 and all(method == "GET" for method, _ in calls)
    assert json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"] == []


def test_generation_reporting_an_unpinned_revision_does_not_publish(managed_council):
    invoke, command, budget, calls, _, billing, completion = managed_council
    completion["canonical"][MODEL] = CANONICAL
    billing["model"] = f"{MODEL}-20261002"
    result = invoke(*command)
    assert result.exit_code == 1, result.output
    memo = json.loads(result.output)
    assert memo["seats"][0]["status"] == "budget_unconfirmed" and memo["recommendation"] is None
    [attempt] = json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"]
    assert attempt["state"] == "unknown" and attempt["receipt"]["openrouter_generation_sha256"]
    assert calls.count(("POST", "/api/v1/chat/completions")) == calls.count(("GET", "/api/v1/generation")) == 1


def test_paired_workflow_refuses_two_aliases_of_the_same_model(managed_council):
    invoke, command, budget, calls, _, _, completion = managed_council
    completion["canonical"].update({MODEL: CANONICAL, CRITIC: CANONICAL})
    command = (*("paired" if value == "single" else value for value in command),
               "--seat", f"critic=router-fixture:{CRITIC}", "--preview-roster")
    result = invoke(*command)
    diagnostic = " ".join(result.output.replace("│", " ").split())
    assert result.exit_code == 2 and "distinct configured model identities" in diagnostic, result.output
    assert all(method == "GET" for method, _ in calls)
    assert json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"] == []


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
@pytest.mark.parametrize("status", [404, 429], ids=["unpublished", "throttled"])
def test_council_waits_for_late_accounting_without_repeating_inference(managed_council, monkeypatch, stream, status):
    from llmcore.api import LLMCore

    from wairu.sessions.journal import default_journal

    if not getattr(LLMCore, "supports_deferred_openrouter_text_accounting", False):
        pytest.skip("Requires host-paced OpenRouter text accounting")
    invoke, command, original_budget, calls, _, _, completion = managed_council
    created = invoke("budget", "create", "--usd", "0.001", "--max-output-tokens", "64",
                     "--accounting-wait-seconds", "240")
    assert created.exit_code == 0, created.output
    budget = json.loads(created.stdout)["budget_id"]
    command = tuple(budget if arg == original_budget else arg for arg in command)
    if stream:
        command = (*command, "--guarded-stream")
        completion["stream"] = True

        def check_slot():
            initial = calls.count(("GET", "/api/v1/generation")) == 1
            with default_journal().transaction() as db:
                assert db.execute("SELECT count(*) FROM swarm_slots WHERE state='active'").fetchone()[0] == int(initial)

        completion["on_account"] = check_slot
    monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", ())
    monkeypatch.setattr("wairu.sessions.managed_accounting._RECOVERY_DELAYS", (0.001, 0.002))
    pending = [status, 404, 404, 404, status, 404, 404, 404]
    completion["account_statuses"] = [*pending, 200]
    trace = Path("late-accounting.jsonl")
    result = invoke(*command, "--trace-file", str(trace), "--trace-http")
    assert result.exit_code == 0, result.output
    memo = json.loads(result.output)
    assert memo["recommendation"] == "A" and memo["seats"][0]["completion_recovered"]
    [attempt] = json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"]
    assert attempt["state"] == "settled" and attempt["settled"] == 357
    assert calls.count(("POST", "/api/v1/chat/completions")) == 1
    assert calls.count(("GET", "/api/v1/generation")) == 9
    [lookups] = json.loads(invoke("trace", "show", str(trace)).stdout)["accounting"]
    assert lookups["sources"] == {"dispatch": 1, "recovery": 8}
    assert lookups["http_status"] == {str(code): pending.count(code) for code in set(pending)} | {"200": 1}
    timeline = json.loads(invoke("trace", "timeline", str(trace)).stdout)
    start = next(row for row in timeline["events"] if row["kind"] == "seat.started")
    assert start["sequence"] == lookups["journal_seq"]
    assert len([row for row in start["observed_in"] if row.get("accounting")]) == 9
    exported = Path("late-accounting-shared.jsonl")
    assert invoke("trace", "export", str(trace), "--output", str(exported)).exit_code == 0
    [public] = json.loads(invoke("trace", "show", str(exported)).stdout)["accounting"]
    assert public["http_status"] == lookups["http_status"] and "journal_seq" not in public


@pytest.mark.parametrize("boundary", ["zero-wait", "seat-deadline", "credential-refused"])
def test_council_leaves_the_staged_vote_pending_at_the_accounting_boundary(managed_council, monkeypatch, boundary):
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_deferred_openrouter_text_accounting", False):
        pytest.skip("Requires host-paced OpenRouter text accounting")
    invoke, command, original_budget, calls, _, _, completion = managed_council
    budget = original_budget
    if boundary == "zero-wait":
        result = invoke("budget", "create", "--usd", "0.001", "--max-output-tokens", "64",
                        "--accounting-wait-seconds", "0")
        assert result.exit_code == 0, result.output
        budget = json.loads(result.output)["budget_id"]
        command = tuple(budget if arg == original_budget else arg for arg in command)
    if boundary == "seat-deadline":
        # Allow setup and the first durable stage to finish under terminal-suite load.
        command = (*command, "--seat-timeout", "4")
        monkeypatch.setattr("wairu.sessions.managed_accounting._RECOVERY_DELAYS", (6.0,))
    completion["account_statuses"] = [401 if boundary == "credential-refused" else 404, 200]
    result = invoke(*command)
    assert result.exit_code == 1, result.output
    memo = json.loads(result.output)
    assert memo["status"] == "incomplete" and memo["unconfirmed"][0]["completion_saved"]
    assert calls.count(("GET", "/api/v1/generation")) == 1
    assert json.loads(invoke("budget", "show", budget).output)["held"] > 0
    resumed = invoke("council", "resume", memo["council_id"])
    assert resumed.exit_code == 0, resumed.output
    assert json.loads(resumed.output)["recommendation"] == "A"
    assert calls.count(("GET", "/api/v1/generation")) == 2
    assert calls.count(("POST", "/api/v1/chat/completions")) == 1
    assert json.loads(invoke("budget", "show", budget).output)["held"] == 0


def test_required_sources_are_checked_before_dispatch_and_bound_to_the_roster(managed_council):
    invoke, command, budget, calls, _, _, _ = managed_council
    missing = invoke(*command, "--require-citations", "--preview-roster")
    assert missing.exit_code == 2 and "Missing: voter" in missing.output and not calls

    Path("criterion.txt").write_text("Run the migration check.\n")
    scoped = (*command, "--source-workspace", "--cite", "voter=criterion.txt:1-1")
    optional = json.loads(invoke(*scoped, "--preview-roster").stdout)["roster_preview"]
    required = json.loads(invoke(*scoped, "--require-citations", "--preview-roster").stdout)["roster_preview"]
    assert required["citation_policy"] == "rationale-source-v1"
    assert "citation_policy" not in optional and required["sha256"] != optional["sha256"]
    downgrade = invoke(*scoped, "--expect-roster", required["sha256"])
    assert downgrade.exit_code == 2 and "citation policy" in " ".join(downgrade.output.replace("│", " ").split())
    assert ("POST", "/api/v1/chat/completions") not in calls
    assert json.loads(invoke("budget", "show", budget, "--attempts").stdout)["attempts"] == []


@pytest.mark.parametrize("ballot", ["verified", "missing", "wrong-field", "fabricated", "abstain"])
def test_council_counts_only_votes_with_required_verified_rationale(managed_council, ballot):
    invoke, command, budget, calls, _, _, completion = managed_council
    Path("criterion.txt").write_text("Run the migration check.\n")
    completion["require_citation_instruction"] = True
    completion["source_ballots"] = ballot in {"verified", "wrong-field", "fabricated"}
    if ballot == "wrong-field":
        completion["citation_field"] = "strongest_objection"
    if ballot == "fabricated":
        completion["citation_quote"] = "A sentence absent from the passage"
    if ballot == "abstain":
        completion["output"] = json.dumps({"choice": None, "rationale": "Need more evidence",
                                          "strongest_objection": "Uncertain", "verification": "Run checks"})
    result = invoke(*command, "--source-workspace", "--cite", "voter=criterion.txt:1-1", "--require-citations")
    assert result.exit_code == int(ballot not in {"verified", "abstain"}), result.output
    memo = json.loads(result.stdout)
    [record] = memo["seats"]
    assert memo["citation_policy"] == "rationale-source-v1"
    assert memo["recommendation"] == ("A" if ballot == "verified" else None)
    if ballot == "verified":
        assert record["status"] == "voted" and record["source_citations"][0]["field"] == "rationale"
    elif ballot == "abstain":
        assert record["status"] == "abstained" and record["source_citations"] == []
    else:
        assert record["status"] == "invalid_ballot"
        if ballot != "fabricated":
            assert record["completion_issue"] == "citation_required"
    spent = json.loads(invoke("budget", "show", budget).stdout)
    assert calls.count(("POST", "/api/v1/chat/completions")) == 1
    assert spent["settled"] == 357 and spent["held"] == 0


def test_council_resume_cannot_count_a_saved_uncited_vote_under_required_policy(managed_council, monkeypatch):
    invoke, command, budget, calls, _, _, completion = managed_council
    Path("criterion.txt").write_text("Run the migration check.\n")
    monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", (0, 0, 0))
    completion["account_statuses"] = [404] * 4 + [200]
    start = invoke(*command, "--source-workspace", "--cite", "voter=criterion.txt:1-1", "--require-citations")
    assert start.exit_code == 1, start.output
    paused = json.loads(start.stdout)
    assert paused["unconfirmed"][0]["completion_saved"] and paused["citation_policy"] == "rationale-source-v1"
    resumed = invoke("council", "resume", paused["council_id"])
    assert resumed.exit_code == 1, resumed.output
    memo = json.loads(resumed.stdout)
    [record] = memo["seats"]
    assert record["completion_recovered"] and record["completion_issue"] == "citation_required"
    assert memo["recommendation"] is None and memo["citation_policy"] == paused["citation_policy"]
    assert calls.count(("POST", "/api/v1/chat/completions")) == 1
    assert json.loads(invoke("budget", "show", budget).stdout)["held"] == 0


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_reopen_and_reconcile_a_pending_openrouter_charge(managed_council, monkeypatch, stream):
    from wairu.cli.commands.council import format_memo
    from wairu.sessions.journal import default_journal

    invoke, command, budget, calls, _, _, completion = managed_council
    if stream:
        command = (*command, "--guarded-stream")
        completion["stream"] = True
    monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", (0, 0, 0))
    completion["account_statuses"] = [404] * 4
    result = invoke(*command)
    assert result.exit_code == 1, result.output
    memo = json.loads(result.output)
    assert memo["status"] == "incomplete" and not any(event["kind"] == "seat.returned" for event in memo["events"])
    assert "Verified scope" not in result.output
    formatted = format_memo(memo)
    assert "saved completion" in formatted and "--retry-unknown-at" not in formatted
    [pending] = json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"]
    assert pending["state"] == "unknown" and pending["receipt"]["openrouter_generation_sha256"]
    assert "gen-council-fixture" not in json.dumps(pending)
    reconcile = ("budget", "reconcile", budget, pending["id"])

    profile = Path("council.toml")
    original = profile.read_text()
    profile.write_text(original.replace('guarded_endpoint=', 'base_url="https://outside.invalid/api/v1"\nguarded_endpoint='))
    before = list(calls)
    denied = invoke(*reconcile)
    diagnostic = " ".join(denied.output.replace("│", " ").split())
    assert denied.exit_code == 2 and "official OpenRouter API root" in diagnostic, denied.output
    assert calls == before
    profile.write_text(original)

    result = invoke(*reconcile)
    assert result.exit_code == 0, result.output
    charge = json.loads(result.output)["attempt"]
    assert charge["state"] == "settled" and charge["settled"] == 357
    assert "gen-council-fixture" not in result.output and "fixture-council-key" not in result.output
    assert calls[len(before):] == [("GET", "/api/v1/generation")]
    with default_journal().transaction() as db:
        assert db.execute("SELECT count(*) FROM openrouter_pending_charges").fetchone()[0] == 0
    assert json.loads(invoke(*reconcile).output)["attempt"] == charge
    assert calls[len(before):] == [("GET", "/api/v1/generation")]
    assert json.loads(invoke("council", "show", memo["council_id"]).output)["events"] == memo["events"]
    monkeypatch.delenv("WAIRU_FIXTURE_MANAGED_KEY")
    resumed = invoke("council", "resume", memo["council_id"])
    assert resumed.exit_code == 0, resumed.output
    final = json.loads(resumed.output)
    assert final["recommendation"] == "A" and final["seats"][0]["completion_recovered"] is True
    assert final["seats"][0]["attempt"] == 1 and calls[len(before):] == [("GET", "/api/v1/generation")]
    with default_journal().transaction() as db:
        assert db.execute("SELECT count(*) FROM openrouter_council_completions").fetchone()[0] == 0


@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_managed_effort_is_previewed_sent_and_recovered(managed_council, monkeypatch, stream):
    invoke, command, budget, calls, _, _, completion = managed_council
    completion.update(
        stream=stream, expected_effort="low", supported_parameters=["max_tokens", "reasoning"],
        reasoning={"supported_efforts": ["low", "high"], "mandatory": True},
    )
    monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", (0, 0, 0))
    if stream:
        command = (*command, "--guarded-stream")

    def select(effort):
        return tuple(f"{value}?effort={effort}" if value == f"voter=router-fixture:{MODEL}" else value for value in command)

    default = invoke(*command, "--preview-roster")
    preview = invoke(*select("low"), "--preview-roster")
    assert default.exit_code == preview.exit_code == 0, preview.output
    default_roster = json.loads(default.stdout)["roster_preview"]
    roster = json.loads(preview.stdout)["roster_preview"]
    [seat] = roster["seats"]
    assert seat["effort"] == seat["openrouter_quote"]["reasoning_effort"] == "low"
    assert roster["sha256"] != default_roster["sha256"]
    assert roster["one_attempt_total_nusd"] == default_roster["one_attempt_total_nusd"]
    changed = invoke(*select("high"), "--expect-roster", roster["sha256"])
    assert changed.exit_code == 2 and "Preview the roster again" in changed.output
    assert ("POST", "/api/v1/chat/completions") not in calls

    completion["account_statuses"] = [404] * 4
    result = invoke(*select("low"), "--expect-roster", roster["sha256"])
    assert result.exit_code == 1, result.output
    saved = json.loads(result.stdout)
    assert saved["unconfirmed"][0]["completion_saved"]
    completion["reasoning"]["supported_efforts"] = ["high"]
    model_lookups = calls.count(("GET", f"/api/v1/model/{MODEL}"))
    result = invoke("council", "resume", saved["council_id"])
    assert result.exit_code == 0, result.output
    final = json.loads(result.stdout)
    assert final["seats"][0]["completion_recovered"] and final["recommendation"] == "A"
    assert calls.count(("POST", "/api/v1/chat/completions")) == 1
    assert calls.count(("GET", f"/api/v1/model/{MODEL}")) == model_lookups
    assert json.loads(invoke("budget", "show", budget).stdout)["held"] == 0


def test_managed_effort_refuses_unverified_model_or_endpoint_before_opening(managed_council):
    invoke, command, budget, calls, _, _, completion = managed_council
    args = tuple(f"{value}?effort=low" if value == f"voter=router-fixture:{MODEL}" else value for value in command)
    missing = invoke(*args)
    assert missing.exit_code == 2 and "did not publish reasoning efforts" in missing.output
    completion["reasoning"] = {"supported_efforts": ["low", "none"], "mandatory": True}
    unavailable = invoke(*args, "--preview-roster")
    assert unavailable.exit_code == 2 and "endpoint does not advertise reasoning" in unavailable.output
    completion["supported_parameters"] = ["max_tokens", "reasoning"]
    none = invoke(*(value.replace("?effort=low", "?effort=none") for value in args))
    assert none.exit_code == 2 and "requested reasoning effort is unavailable" in none.output
    assert ("POST", "/api/v1/chat/completions") not in calls
    assert json.loads(invoke("council", "list").stdout) == []
    assert json.loads(invoke("budget", "show", budget).stdout)["held"] == 0


def test_managed_effort_withdrawn_after_admission_cannot_spend(managed_council):
    invoke, command, budget, calls, _, _, completion = managed_council
    completion.update(supported_parameters=["max_tokens", "reasoning"], reasoning={"supported_efforts": ["low"]})
    args = tuple(f"{value}?effort=low" if value == f"voter=router-fixture:{MODEL}" else value for value in command)
    preview = invoke(*args, "--preview-roster")
    assert preview.exit_code == 0, preview.output
    roster = json.loads(preview.stdout)["roster_preview"]
    completion["on_catalog"] = lambda: completion["reasoning"].update(supported_efforts=["high"])
    result = invoke(*args, "--expect-roster", roster["sha256"])
    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    [seat] = report["seats"]
    assert report["recommendation"] is None and seat["status"] == "budget_denied"
    assert "requested reasoning effort is unavailable" in seat["error"]
    assert calls.count(("GET", f"/api/v1/model/{MODEL}")) == 3
    assert ("POST", "/api/v1/chat/completions") not in calls
    assert json.loads(invoke("budget", "show", budget, "--attempts").stdout)["attempts"] == []


@pytest.mark.parametrize("require_citations", [False, True], ids=["optional-citations", "required-citations"])
def test_resume_recovers_the_saved_vote_after_an_approved_source_refresh(managed_council, monkeypatch, require_citations):
    pytest.importorskip("semantiscan.indexing.passages")
    invoke, _, _, calls, _, _, completion = managed_council
    completion.update(output_capacity=3072, output_limit=2048, source_ballots=True)
    created = invoke("budget", "create", "--usd", "0.01", "--max-output-tokens", "2048",
                     "--accounting-wait-seconds", "95")
    assert created.exit_code == 0, created.output
    budget = json.loads(created.stdout)["budget_id"]
    monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", (0, 0, 0))
    Path("changed.txt").write_text("Original release criterion\n")
    Path("stable.txt").write_text("Independent, unchanged criterion\n")
    args = (
        "council", "run", "--budget", budget, "--seat", f"voter=router-fixture:{MODEL}",
        "--seat", f"critic=router-fixture:{CRITIC}", "--option", "A", "--option", "B",
        "--question", "Release with the current source evidence?",
        "--max-rounds", "2", "--review-between-rounds", "--source-workspace",
        "--cite", "voter=changed.txt:1-1", "--cite", "critic=stable.txt:1-1",
    )
    if require_citations:
        args = (*args, "--require-citations")
    preview = invoke(*args, "--preview-roster")
    assert preview.exit_code == 0, preview.output
    roster = json.loads(preview.stdout)["roster_preview"]
    assert roster["output_token_limit"] == 2048
    assert all(seat["openrouter_quote"]["output_limit"] == 2048 for seat in roster["seats"])
    initial = invoke(*args, "--expect-roster", roster["sha256"])
    assert initial.exit_code == 0, initial.output
    first = json.loads(initial.stdout)
    assert first["status"] == "awaiting_owner"
    assert all(row["status"] == "voted" and row["source_citations"] for row in first["seats"])
    council = first["council_id"]
    Path("changed.txt").write_text("Updated release criterion\n")
    if require_citations:
        reduced = ("--allow-source", "stable.txt")
        omitted = json.loads(invoke("council", "sources", council, *reduced).stdout)
        before = list(calls)
        rejected = invoke(
            "council", "review", council, "refresh", "--seal", str(omitted["seal_seq"]),
            "--revision", str(omitted["brief_revision"]), "--comparison", omitted["comparison_sha256"], *reduced,
        )
        assert rejected.exit_code == 2 and "Missing: voter" in rejected.output
        assert calls == before
        reopened = json.loads(invoke("council", "show", council).stdout)
        assert reopened["boundary"] == first["boundary"]
    allow = ("--allow-source", "changed.txt", "--allow-source", "stable.txt")
    comparison = json.loads(invoke("council", "sources", council, *allow).stdout)
    [changed] = [row["entry_id"] for row in comparison["entries"] if row["status"] == "changed"]
    grants = (*allow, "--replace", f"{changed}=1-1")
    comparison = json.loads(invoke("council", "sources", council, *grants).stdout)
    assert comparison["review_seats"] == ["voter"]
    completion["account_statuses"] = [404] * 4
    refresh = invoke(
        "council", "review", council, "refresh", "--seal", str(comparison["seal_seq"]),
        "--revision", str(comparison["brief_revision"]), "--comparison", comparison["comparison_sha256"], *grants,
    )
    assert refresh.exit_code == 1, refresh.output
    pending = json.loads(refresh.stdout)
    [missed] = pending["unconfirmed"]
    assert missed["seat"] == "voter" and missed["completion_saved"]
    assert calls.count(("POST", "/api/v1/chat/completions")) == 3

    # The accepted refresh must use its frozen source packet even if the file moves again.
    Path("changed.txt").write_text("A still newer, unreviewed criterion\n")
    resumed = invoke("council", "resume", council)
    assert resumed.exit_code == 0, resumed.output
    final = json.loads(resumed.stdout)
    assert final["rounds"][0] == first["rounds"][0]
    by_seat = {row["seat"]: row for row in final["seats"]}
    assert by_seat["voter"]["completion_recovered"] is True
    assert by_seat["critic"]["carried_from"]["round"] == 1
    assert by_seat["critic"]["usage"] is None
    assert by_seat["critic"]["openrouter_spend"] == first["seats"][1]["openrouter_spend"]
    [citation] = by_seat["voter"]["source_citations"]
    assert citation["quote_sha256"] == hashlib.sha256(b"Updated release criterion").hexdigest()
    assert calls.count(("POST", "/api/v1/chat/completions")) == 3
    assert json.loads(invoke("budget", "show", budget).stdout)["held"] == 0


@pytest.mark.parametrize(("stream", "delay", "finish", "reply", "issue"), [
    (False, False, "length", '{"choice":', "output_limit"),
    (True, True, "length", "", "output_limit"),
    (True, False, "stop", "", "empty_response"),
    (False, False, "stop", '{"other": true}', "invalid_ballot_format"),
], ids=["buffered-truncated", "streamed-recovered", "streamed-empty", "invalid-json-contract"])
def test_managed_ballot_keeps_finish_reason_and_charge(managed_council, monkeypatch, stream, delay, finish, reply, issue):
    invoke, command, budget, calls, _, _, completion = managed_council
    completion.update(stream=stream, output=reply, finish_reason=finish)
    if stream:
        command = (*command, "--guarded-stream")
    if delay:
        monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", (0, 0, 0))
        completion["account_statuses"] = [404] * 4
    result = invoke(*command)
    assert result.exit_code == 1, result.output
    report = json.loads(result.stdout)
    if delay:
        assert report["unconfirmed"][0]["completion_saved"]
        result = invoke("council", "resume", report["council_id"])
        assert result.exit_code == 1, result.output
        report = json.loads(result.stdout)
    [seat] = report["seats"]
    assert report["recommendation"] is None
    assert seat["status"] == "invalid_ballot" and "ballot" not in seat
    assert seat["finish_reason"] == finish
    assert seat.get("completion_issue") == issue
    assert seat.get("completion_recovered", False) is delay
    snapshot = invoke("council", "watch", report["council_id"], "--once", "--json")
    assert snapshot.exit_code == 0, snapshot.output
    [activity] = json.loads(snapshot.stdout)["seats"]
    assert activity["finish_reason"] == finish and activity.get("completion_issue") == issue
    timeline = invoke("council", "timeline", report["council_id"])
    assert timeline.exit_code == 0, timeline.output
    [returned] = [event for event in json.loads(timeline.stdout)["events"] if event["kind"] == "seat.returned"]
    assert returned["finish_reason"] == finish and returned.get("completion_issue") == issue
    memo = invoke("council", "memo", report["council_id"], "--format", "json")
    assert memo.exit_code == 0, memo.output
    [vote] = json.loads(memo.stdout)["rounds"][0]["seats"]
    assert vote["finish_reason"] == finish and vote.get("completion_issue") == issue
    public = invoke("council", "memo", report["council_id"], "--format", "json", "--shareable")
    assert public.exit_code == 0 and "finish_reason" not in public.stdout and "completion_issue" not in public.stdout
    assert calls.count(("POST", "/api/v1/chat/completions")) == 1
    budget_status = json.loads(invoke("budget", "show", budget).stdout)
    assert budget_status["settled"] == 357 and budget_status["held"] == 0


def test_resume_reuses_a_facilitator_completion_then_sends_the_followup_voters(managed_council, monkeypatch):
    invoke, command, budget, calls, _, _, completion = managed_council
    monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", (0, 0, 0))
    completion["account_statuses"] = [200, 200, 404, 404, 404, 404]
    result = invoke(
        *("facilitated" if value == "single" else value for value in command),
        "--seat", f"critic=router-fixture:{CRITIC}", "--facilitator", f"router-fixture:{FACILITATOR}",
    )
    assert result.exit_code == 1, result.output
    unfinished = json.loads(result.output)
    assert unfinished["status"] == "incomplete" and unfinished["unconfirmed"][0]["role"] == "facilitator"
    assert calls.count(("POST", "/api/v1/chat/completions")) == 3
    resumed = invoke("council", "resume", unfinished["council_id"])
    assert resumed.exit_code == 0, resumed.output
    memo = json.loads(resumed.output)
    assert memo["recommendation"] == "A" and memo["facilitation"]["completion_recovered"]
    assert memo["facilitation"]["challenges"][0]["source_text"] == "Needs rollback"
    assert calls.count(("POST", "/api/v1/chat/completions")) == 5
    balance = json.loads(invoke("budget", "show", budget).output)
    assert balance["settled"] == 5 * 357 and balance["held"] == 0


def test_resume_refuses_a_changed_saved_response_before_accounting(managed_council, monkeypatch):
    from wairu.sessions.journal import default_journal

    invoke, command, budget, calls, _, _, completion = managed_council
    monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", (0, 0, 0))
    completion["account_statuses"] = [404] * 4
    memo = json.loads(invoke(*command).output)
    with default_journal().transaction(write=True) as db:
        db.execute("UPDATE openrouter_council_completions SET completion=json_set(completion,'$.response','tampered')")
    before = list(calls)
    result = invoke("council", "resume", memo["council_id"])
    diagnostic = " ".join(result.output.replace("│", " ").split())
    assert result.exit_code == 2 and "matches its generation binding" in diagnostic, result.output
    assert calls == before and json.loads(invoke("budget", "show", budget).output)["settled"] == 0


def test_resume_of_paused_original_brief_reuses_pre_pause_completion(managed_council, monkeypatch):
    from wairu.cli.commands.council import recorded_councils
    from wairu.sessions.council_review import pause_council
    from wairu.sessions.journal import JournalWriter, default_journal

    invoke, command, _, calls, _, _, completion = managed_council
    monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", (0, 0, 0))
    completion["account_statuses"] = [404] * 4

    def pause_after_staging():
        completion.pop("on_account")
        [active] = recorded_councils()
        writer = JournalWriter(default_journal(), str(Path.cwd()), "local-cli", "council", active["id"])
        pause_council(writer, 1, 1, 0)

    completion["on_account"] = pause_after_staging
    first = invoke(*command)
    assert first.exit_code == 0, first.output
    paused = json.loads(first.output)
    assert paused["status"] == "paused"
    resumed = invoke("council", "resume", paused["council_id"], "--pause-seq", str(paused["pause"]["pause_seq"]))
    assert resumed.exit_code == 0, resumed.output
    assert json.loads(resumed.output)["seats"][0]["completion_recovered"]
    assert calls.count(("POST", "/api/v1/chat/completions")) == 1


@pytest.mark.parametrize("source", [None, "upstream_provider_shared_pool", "openrouter_free_tier_per_minute"])
@pytest.mark.parametrize("stream", [False, True], ids=["buffered", "streamed"])
def test_guarded_generation_applies_the_throttle_at_its_known_scope(managed_council, monkeypatch, source, stream):
    from wairu.sessions.journal import default_journal

    invoke, command, budget, calls, _, _, completion = managed_council
    if stream:
        command = (*command, "--guarded-stream")
        completion["stream"] = True
    checkout = Path.cwd()
    profile = checkout / "council.toml"
    with profile.open("a") as settings:
        settings.write(
            '\n[providers.router-alternate]\ntype="openrouter"\napi_key_env_var="WAIRU_FIXTURE_MANAGED_KEY"\n'
            'default_model="vendor/critic"\nguarded_endpoint="upstream/fp4"\n'
        )
    group = invoke("swarm", "capacity", "set", "router-account", "--account", "--limit", "2",
                   "router-fixture", "router-alternate")
    assert group.exit_code == 0, group.output

    reset_ms = int(time.time() * 1000) + 900000
    completion.update(
        http_status=429, limit_source=source,
        headers={"X-RateLimit-Reset": str(reset_ms)} if source == "openrouter_free_tier_per_minute" else {"Retry-After": "900"},
    )
    started = time.time()
    first = invoke(*command)
    assert first.exit_code == 1, first.output
    [attempt] = json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"]
    assert attempt["state"] == "unknown"
    assert "private provider diagnostic" not in first.output
    with default_journal().transaction() as db:
        [local] = db.execute("SELECT blocked_until FROM swarm_routes WHERE provider='router-fixture'").fetchone()
        assert local > started

    second_checkout = checkout / "another-checkout"
    second_checkout.mkdir()
    monkeypatch.chdir(second_checkout)
    [account] = json.loads(invoke("swarm", "capacity", "list", "--account").output)
    if source == "upstream_provider_shared_pool":
        assert "blocked_until" not in account
    elif source:
        assert account["blocked_until"] == pytest.approx(reset_ms / 1000, abs=1)
    else:
        assert started + 900 <= account["blocked_until"] <= time.time() + 900
    created = invoke("budget", "create", "--usd", "0.001", "--max-output-tokens", "64")
    other_budget = json.loads(created.output)["budget_id"]
    completion["http_status"] = 200
    sibling = invoke(*(
        other_budget if arg == budget else arg.replace(f"router-fixture:{MODEL}", f"router-alternate:{CRITIC}")
        for arg in command
    ))
    [seat] = json.loads(sibling.output)["seats"]
    sibling_attempts = json.loads(invoke("budget", "show", other_budget, "--attempts").output)["attempts"]
    if source == "upstream_provider_shared_pool":
        assert sibling.exit_code == 0 and seat["status"] == "voted", sibling.output
        assert len(sibling_attempts) == 1 and sibling_attempts[0]["state"] == "settled"
        assert calls.count(("POST", "/api/v1/chat/completions")) == 2
        assert calls.count(("GET", "/api/v1/generation")) == 1
    else:
        assert sibling.exit_code == 1 and seat["status"] == "schedule_denied", sibling.output
        assert sibling_attempts == []
        assert calls.count(("POST", "/api/v1/chat/completions")) == 1
        assert calls.count(("GET", "/api/v1/generation")) == 0
