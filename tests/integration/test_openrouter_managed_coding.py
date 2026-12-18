"""Exercise the recorded Lite tool loop against managed OpenRouter wire receipts."""

import asyncio
import json
import multiprocessing
import os
import shlex
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.integration.test_repl_account_balance import intercept_requests
from wairu.cli.main import app
from wairu.sessions.journal import default_journal


MODEL = "vendor/coding"
ENDPOINT = "fixture/fp4"
UPSTREAM = "Fixture FP4"


@pytest.fixture
def router_script():
    return {}


@pytest.fixture
def coding(tmp_path, monkeypatch, router_script):
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_saved_managed_openrouter_streams", False):
        pytest.skip("Requires saved managed OpenRouter streams")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAIRU_FIXTURE_TOOL_KEY", "fixture-only")
    config = tmp_path / "wairu.toml"
    config.write_text(
        '[llmcore]\ndefault_provider="router-fixture"\n'
        '[providers.router-fixture]\ntype="openrouter"\napi_key_env_var="WAIRU_FIXTURE_TOOL_KEY"\n'
        f'default_model="{MODEL}"\nguarded_endpoint="{ENDPOINT}"\n'
        '[storage.session]\ntype="json"\npath="sessions"\n'
        '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
        '[wairu.protocol]\ntool_loop="coding"\n',
    )
    source = tmp_path / "fixture.py"
    source.write_text("answer = 0\n")
    wire, accounting = [], []
    billing = {"is_byok": False, "total_cost": 0.0000003564}

    def respond(request):
        assert request.url.host == "openrouter.ai"
        path = request.url.path
        if path in (f"/api/v1/model/{MODEL}", "/api/v1/models"):
            if on_model_catalog := router_script.get("on_model_catalog"):
                on_model_catalog()
            row = {"id": MODEL, "canonical_slug": MODEL}
            if reasoning := router_script.get("reasoning"):
                row.update(reasoning=reasoning, supported_parameters=["max_tokens", "reasoning", "reasoning_effort", "tools"])
            return 200, {"data": [row] if path == "/api/v1/models" else row}
        if path == f"/api/v1/models/{MODEL}/endpoints":
            if on_catalog := router_script.get("on_catalog"):
                on_catalog()
            return 200, {"data": {"id": MODEL, "endpoints": [{
                "model_id": MODEL, "tag": ENDPOINT, "provider_name": UPSTREAM,
                "context_length": router_script.get("context_length", 32768),
                "max_completion_tokens": 256,
                "supported_parameters": router_script.get("catalog_parameters", ["max_tokens", "tools"]),
                "pricing": {"prompt": router_script.get("prompt_price", "0.0000000356"), "completion": "0.0000000815"},
            }]}}
        if path == "/api/v1/generation":
            generation = request.url.params["id"]
            accounting.append(generation)
            if on_accounting := router_script.get("on_accounting"):
                on_accounting(generation)
            if router_script.get("unavailable_accounting") == generation:
                return (router_script.get("accounting_status", 404), {"error": {"message": "Accounting unavailable"}},
                        router_script.get("accounting_headers", {}))
            return 200, {"data": {"id": generation, "model": MODEL, "provider_name": UPSTREAM, "cancelled": False,
                                  "native_tokens_prompt": 500, "native_tokens_completion": 32, **billing}}
        assert (request.method, path) == ("POST", "/api/v1/chat/completions")
        body = json.loads(request.content)
        assert body["stream"] is True and body["max_tokens"] == 64
        assert body["provider"]["only"] == [ENDPOINT] and body["provider"]["allow_fallbacks"] is False
        assert body["plugins"] == body["transforms"] == []
        assert all(tool["type"] == "function" for tool in body.get("tools", []))
        wire.append(body)
        head = {"id": f"gen-tool-fixture-{len(wire)}", "model": MODEL, "provider": UPSTREAM,
                "object": "chat.completion.chunk"}

        def chunk(delta, reason=None):
            return {**head, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}

        if respond_to_chat := router_script.get("respond"):
            status, reply = respond_to_chat(body)
            if status != 200:
                return status, {"error": reply}, router_script.get("headers", {})
            if isinstance(reply, dict):
                frames = [{**chunk({}, "error"), "error": reply}]
            else:
                frames = [chunk(delta, reason) for delta, reason in reply]
        elif len(wire) == 1:
            assert source.read_text() == "answer = 0\n"
            args = json.dumps({"path": "fixture.py", "edits": [{"old": "answer = 0\n", "new": "answer = 1\n"}]})
            frames = [
                chunk({"reasoning_details": [{"index": 0, "type": "reasoning.text", "text": "Check the edit."}]}),
                chunk({"tool_calls": [{"index": 0, "id": "edit", "type": "function",
                                      "function": {"name": "edit_file", "arguments": args[:24]}}]}),
                chunk({"tool_calls": [{"index": 0, "function": {"arguments": args[24:]}}]}),
                chunk({}, "tool_calls"),
            ]
        else:
            assert len(wire) == 2 and source.read_text() == "answer = 1\n"
            assistant = next(row for row in body["messages"] if row.get("tool_calls"))
            [call] = assistant["tool_calls"]
            assert call["id"] == "edit" and call["function"]["name"] == "edit_file"
            assert assistant["reasoning_details"][0]["text"] == "Check the edit."
            [feedback] = [row for row in body["messages"] if row["role"] == "tool"]
            assert feedback["tool_call_id"] == "edit"
            frames = [chunk({"content": "Updated the file."}, "stop")]
        if (disconnect_after := router_script.get("disconnect_after")) is not None:
            events = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames[:disconnect_after])
        else:
            frames.append({**chunk({}, frames[-1]["choices"][0]["finish_reason"]),
                           "usage": {"prompt_tokens": 555, "completion_tokens": 40, "total_tokens": 595}})
            events = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
        return 200, events.encode(), {"Content-Type": "text/event-stream", "X-Generation-Id": head["id"]}

    intercept_requests(monkeypatch, respond)
    runner = CliRunner()

    def invoke(*args):
        return runner.invoke(app, ["--config", str(config), *args])

    created = invoke("budget", "create", "--usd", "0.01", "--max-output-tokens", "64",
                     "--accounting-wait-seconds", "95")
    assert created.exit_code == 0, created.output
    budget = json.loads(created.output)["budget_id"]
    start = ("--engine", "lite", "--record-turn", "--budget", budget, "--model", f"router-fixture:{MODEL}",
             "--allowed-tools", "edit_file", "--output-format", "json", "-p", "Change answer to one in fixture.py.")
    return invoke, start, budget, source, wire, accounting, billing


def test_managed_openrouter_draft_prices_only_when_the_turn_is_sent(coding, router_script, tmp_path):
    invoke, start, budget, _, wire, accounting, _ = coding

    def reject_catalog_lookup():
        pytest.fail("A local context preview contacted the OpenRouter catalog")

    router_script.update(on_catalog=reject_catalog_lookup, on_model_catalog=reject_catalog_lookup)
    before = invoke("budget", "show", budget, "--attempts").output
    preview = invoke(*start, "--preview-context")
    assert preview.exit_code == 0, preview.output
    context = json.loads(preview.output)
    assert context["status"] == "ready" and context["guarded_quote_status"] == "requires_live_endpoint_quote"
    assert "guarded_limits" not in context and not wire and not accounting
    assert invoke("budget", "show", budget, "--attempts").output == before
    assert default_journal().streams(str(tmp_path), "coding") == []

    del router_script["on_catalog"], router_script["on_model_catalog"]
    capture = tmp_path / "managed-draft.jsonl"
    turn = invoke(*start, "--trace-draft", "--trace-file", str(capture))
    assert turn.exit_code == 0, turn.output
    assert len(wire) == len(accounting) == 2
    attempts = json.loads(invoke("trace", "context", str(capture)).output)["attempts"]
    opening = attempts[0]
    assert opening["draft_context"]["status"] == "compared"
    assert opening["draft_context"]["estimate_delta"]["max_tokens_for_model"] == 0
    [original, _] = json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"]
    assert opening["input"]["estimated_budget"]["max_tokens_for_model"] == original["quote"]["input_limit"]


def test_managed_openrouter_compacts_history_under_the_admitted_window(coding, router_script, monkeypatch, tmp_path):
    from tests.integration.test_interactive_handoff import _closed_turn, conversation
    from wairu.repl.session import REPLSession
    from wairu.sessions.coding_handoff import CATEGORY
    from wairu.sessions.coding_receipts import CodingReceipts

    invoke, _, budget, _, wire, accounting, _ = coding
    session = conversation()
    store = tmp_path / "sessions"
    store.mkdir()
    (store / "owner.json").write_text(session.model_dump_json())
    original = _closed_turn(tmp_path, session.messages, "owner", "router-fixture", MODEL)
    with (tmp_path / "wairu.toml").open("a") as config:
        config.write('tool_schema_budget=3072\n\n[wairu.compaction]\nauto="literal"\nkeep_recent=2\nthreshold=0.7\n')

    catalog_reads = []
    window = 8192
    task = "Use the settled build result to advise on the next step."
    router_script.update(
        context_length=window, on_catalog=lambda: catalog_reads.append("endpoint"),
        on_model_catalog=lambda: catalog_reads.append("model"),
        respond=lambda body: (200, [({"content": "The verification is settled."}, "stop")]),
    )
    journal = default_journal()
    workspace = str(tmp_path)

    async def submit(self, **kwargs):
        before = await self.preview_draft_context(task)
        assert "requires a live endpoint quote" in before
        assert "Automatic compaction uses the verified endpoint window at send time." in before
        assert "Automatic compaction · local forecast" not in before
        assert not catalog_reads and not wire and not accounting
        assert not journal.streams(workspace, CATEGORY)
        await self.process_input(task)

    monkeypatch.setattr(REPLSession, "run", submit)
    result = invoke("run", "--engine", "lite", "--record-turns", "--budget", budget,
                    "--model", f"router-fixture:{MODEL}", "--session", "owner", "--no-tui")
    assert result.exit_code == 0 and "The verification is settled." in result.output, (result.output, result.exception)
    assert len(wire) == len(accounting) == 1 and "endpoint" in catalog_reads
    [fresh] = [row for row in journal.streams(workspace, "coding") if row["id"] != original.id]
    turn = CodingReceipts(journal, workspace, fresh["id"], parent="owner")
    turn.load()
    pressure = turn.context_pressure
    assert pressure["budget"]["context_window_tokens"] == window, pressure
    assert pressure["outcome"] == "compacted", pressure
    assert pressure["before_tokens"] > pressure["watermark_tokens"] > pressure["after_tokens"]
    [handoff_stream] = journal.streams(workspace, CATEGORY)
    [handoff] = journal.events(workspace, CATEGORY, handoff_stream["id"])
    assert handoff["seq"] == pressure["handoff"]["sequence"]
    assert handoff["body"]["source_turn"] == original.id
    messages = wire[0]["messages"]
    handoff_text = handoff["body"]["text"]
    assert "VERIFIED RESULT" in handoff_text and handoff_text in [row["content"] for row in messages]
    assert session.messages[-2].content in [row["content"] for row in messages]
    assert not any(row.get("tool_call_id") == "reusable" for row in messages)
    [attempt] = json.loads(invoke("budget", "show", budget, "--attempts").output)["attempts"]
    assert attempt["quote"]["input_limit"] == window and attempt["state"] == "settled"


@pytest.mark.parametrize("reject_charge", [False, True])
def test_openrouter_budget_verifies_the_charge_before_the_native_edit(coding, reject_charge):
    invoke, start, budget, source, wire, accounting, billing = coding
    if reject_charge:
        billing["is_byok"] = True
    result = invoke(*start)
    offered = {item["function"]["name"] for item in wire[0]["tools"]}
    assert {"edit_file", "read_file_lines"} <= offered
    assert not {"patch_file", "patch_files", "run_command"} & offered
    report = json.loads(invoke("budget", "show", budget, "--attempts").output)
    if reject_charge:
        assert result.exit_code != 0 and "budget_unconfirmed" in result.output
        assert source.read_text() == "answer = 0\n"
        assert len(wire) == len(accounting) == 1 and report["attempts"][0]["state"] == "unknown"
        return
    assert result.exit_code == 0, result.output
    assert source.read_text() == "answer = 1\n"
    assert len(wire) == len(accounting) == 2 and report["settled"] == 714 and report["held"] == 0
    assert [row["receipt"]["usage"]["completion_tokens"] for row in report["attempts"]] == [32, 32]
    journal = default_journal()
    workspace = str(Path.cwd())
    [turn] = journal.streams(workspace, "coding")
    rows = journal.events(workspace, "coding", turn["id"])
    [opened] = [row["body"] for row in rows if row["kind"] == "turn.opened"]
    assert opened["headless_approval_catalog"] == 1
    catalog = next(row["body"]["tool_inventory"]["catalog"] for row in rows if row["kind"] == "attempt.started")
    assert next(row["exposure"] for row in catalog if row["name"] == "patch_file") == "approval blocked"
    assert sum(row["kind"] == "effect.started" for row in rows) == 1
    usage = invoke("turn", "usage", turn["id"], "--json")
    assert usage.exit_code == 0, usage.output
    assert [row["fields"]["reported_cost_usd"] for row in json.loads(usage.output)["steps"]] == [0.0000003564] * 2
    reopened = invoke("--resume-turn", turn["id"], "--output-format", "json")
    assert reopened.exit_code == 0, reopened.output
    assert json.loads(reopened.output)["response"] == "Updated the file." and len(wire) == len(accounting) == 2


@pytest.mark.parametrize("legacy", [False, True], ids=["saved-launch", "legacy-managed-route"])
def test_openrouter_final_reply_recovers_offline_against_the_exact_generation(coding, monkeypatch, legacy):
    from llmcore.providers.manager import ProviderManager

    from wairu.cli.commands import print_cmd
    from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn

    invoke, start, budget, source, wire, accounting, _ = coding
    add = CodingReceipts.add
    execute = print_cmd._run_headless

    async def interrupt(self, kind, key, **body):
        if kind == "attempt.settled" and body.get("step") == 1:
            raise UnsettledTurn("fixture_cut", "Interrupted after saving the final answer")
        return await add(self, kind, key, **body)

    async def old_opening(*args, **options):
        options.update(direct_route=False, deferred_opening=options.pop("direct_opening"))
        return await execute(*args, **options)

    with monkeypatch.context() as patch:
        patch.setattr(CodingReceipts, "add", interrupt)
        if legacy:
            patch.setattr(print_cmd, "_run_headless", old_opening)
        stopped = invoke(*start)
    assert stopped.exit_code == 1 and stopped.stdout, (stopped.output, stopped.exception)
    assert json.loads(stopped.stdout)["state"] == "fixture_cut"
    assert source.read_text() == "answer = 1\n" and len(wire) == len(accounting) == 2

    journal, workspace = default_journal(), str(Path.cwd())
    [stream] = journal.streams(workspace, "coding")
    turn = CodingReceipts(journal, workspace, stream["id"])
    turn.load()
    assert ("headless_route" in turn.opened) is not legacy
    attempt = turn.recoverable_provider_attempt["completion"]["key"]
    original = json.loads(invoke("budget", "show", budget, "--attempts").stdout)
    with journal.transaction(write=True) as db:
        [charge] = db.execute("SELECT receipt FROM spend_attempts WHERE attempt=?", (attempt,)).fetchone()
        db.execute("""UPDATE spend_attempts SET receipt=json_set(receipt,'$.openrouter_generation_sha256',?)
                      WHERE attempt=?""", ("f" * 64, attempt))

    def unexpected_provider(*args, **kwargs):
        pytest.fail("A saved answer attempted provider startup")

    monkeypatch.delenv("WAIRU_FIXTURE_TOOL_KEY")
    monkeypatch.setattr(ProviderManager, "_initialize_configured_provider", unexpected_provider)
    resume = ("--resume-turn", turn.id, "--allowed-tools", "edit_file", "--output-format", "json")
    refused = invoke(*resume)
    assert refused.exit_code == 1 and json.loads(refused.stdout)["state"] == "budget_unconfirmed", refused.output
    with journal.transaction(write=True) as db:
        db.execute("UPDATE spend_attempts SET receipt=? WHERE attempt=?", (charge, attempt))

    reopened = invoke(*resume)
    assert reopened.exit_code == 0, reopened.output
    result = json.loads(reopened.stdout)
    assert result["response"] == "Updated the file." and result["budget_id"] == budget
    turn.load()
    assert turn.closed == result and turn.steps[1]["spend"]["attempt"] == attempt
    assert len(turn.effects) == 1 and len(wire) == len(accounting) == 2
    assert json.loads(invoke("budget", "show", budget, "--attempts").stdout) == original


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="cuts the original turn before publication")
@pytest.mark.parametrize(("surface", "boundary"), [
    ("headless", "charged"), ("headless", "key-present"), ("headless", "unsettled"),
    ("headless", "proposal"), ("terminal-resume", "charged"), ("terminal-session", "charged"),
    ("avui", "charged"), ("avui", "published"), ("avui", "proposal"), ("avui-session", "proposal"),
    ("acp", "charged"), ("acp", "proposal"),
])
def test_openrouter_recovers_a_charged_terminal_draft_without_the_provider(coding, router_script, monkeypatch, surface, boundary):
    import inspect

    from llmcore.api import LLMCore
    from llmcore.providers.manager import ProviderManager
    from llmcore.sessions.manager import SessionManager

    from wairu.repl.session import REPLSession
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.spending import BudgetGuard

    recover = getattr(LLMCore, "recover_openrouter_native_completion", None)
    if recover is None or "settled_only" not in inspect.signature(recover).parameters:
        pytest.skip("Requires provider-free recovery of settled OpenRouter drafts")
    invoke, start, budget, source, wire, accounting, _ = coding
    interactive = surface != "headless"
    if interactive:
        start = ("run", "--engine", "lite", "--record-turns", "--budget", budget,
                 "--model", f"router-fixture:{MODEL}", "--session", "fixture", "--no-tui")

        async def approve(self, label):
            assert label.startswith("Approve edit_file?")
            return "y"

        async def submit(self, **kwargs):
            await self.process_input("Change answer to one in fixture.py.")

        monkeypatch.setattr(REPLSession, "_prompt_turn_input", approve)
        monkeypatch.setattr(REPLSession, "run", submit)

    publish = SessionManager.save_session_if_input

    async def interrupt_publication(self, session, pin):
        reply = session.messages[-1]
        if (bool(reply.tool_calls) if boundary == "proposal" else reply.content == "Updated the file."):
            sends = 1 if boundary == "proposal" else 2
            assert len(wire) == len(accounting) == sends
            os._exit(74)
        return await publish(self, session, pin)

    def interrupt_accounting(generation):
        if generation == "gen-tool-fixture-2":
            assert len(wire) == len(accounting) == 2
            os._exit(74)

    discard = BudgetGuard.discard_openrouter_native_completion

    async def interrupt_after_publish(self, key):
        await discard(self, key)
        if len(wire) == 2:
            assert len(accounting) == 2
            os._exit(74)

    with monkeypatch.context() as cut:
        if boundary == "unsettled":
            router_script["on_accounting"] = interrupt_accounting
        elif boundary == "published":
            cut.setattr(BudgetGuard, "discard_openrouter_native_completion", interrupt_after_publish)
        else:
            cut.setattr(SessionManager, "save_session_if_input", interrupt_publication)
        child = multiprocessing.get_context("fork").Process(target=invoke, args=start)
        child.start()
        try:
            child.join(180)
            assert child.exitcode == 74
        finally:
            if child.is_alive():
                child.kill()
                child.join(10)

    journal, workspace = default_journal(), str(Path.cwd())
    [stream] = journal.streams(workspace, "coding")
    turn = CodingReceipts(journal, workspace, stream["id"], parent="fixture" if interactive else None)
    turn.load()
    assert turn.interactive is interactive and turn.closed is None
    expected_edits = int(boundary != "proposal")
    assert len(turn.effects) == expected_edits and source.read_text() == f"answer = {expected_edits}\n"
    balance = json.loads(invoke("budget", "show", budget, "--attempts").stdout)
    draft_charge = balance["attempts"][-1]
    assert bool(draft_charge.get("completion_saved")) is (boundary != "published")
    assert len(balance["attempts"]) == expected_edits + 1
    assert balance["settled"] == (357 if boundary in {"unsettled", "proposal"} else 714)
    assert draft_charge["state"] == ("unknown" if boundary == "unsettled" else "settled")
    assert (balance["held"] > 0) is (boundary == "unsettled")

    initializations, traffic = [], []

    def refuse_startup(*args, **kwargs):
        initializations.append(True)
        raise AssertionError("A retained final answer opened a model provider")

    def refuse_request(*args, **kwargs):
        traffic.append(True)
        raise AssertionError("Local recovery requested serving, catalog, or accounting")

    if boundary != "key-present":
        monkeypatch.delenv("WAIRU_FIXTURE_TOOL_KEY")
    monkeypatch.setattr(ProviderManager, "_initialize_configured_provider", refuse_startup)
    router_script.update(respond=refuse_request, on_catalog=refuse_request,
                         on_model_catalog=refuse_request, on_accounting=refuse_request)
    if surface in {"avui", "avui-session", "acp"}:
        workspace = source.parent
        command = [str(Path(sys.executable).with_name("wairu")), "--config", str(workspace / "wairu.toml")]
        if surface != "acp":
            _reopen_managed_answer_in_avui(command, workspace, monkeypatch, turn, boundary,
                                           explicit=surface == "avui" and boundary == "proposal")
        else:
            asyncio.run(_reopen_managed_answer_in_acp(command, workspace, turn, boundary))
        if boundary == "proposal":
            turn.load()
            assert turn.closed is None and not turn.requests and not turn.effects
            assert source.read_text() == "answer = 0\n"
            assert json.loads(invoke("budget", "show", budget, "--attempts").stdout) == balance
            return
    elif interactive:
        async def reopen(self, **kwargs):
            assert await self.resume_recorded_turn()

        monkeypatch.setattr(REPLSession, "run", reopen)
        target = ("--resume-turn", turn.id) if surface == "terminal-resume" else ("--session", "fixture")
        result = invoke("run", "--engine", "lite", "--record-turns", "--no-tui", *target)
        assert result.exit_code == 0 and "Updated the file." in result.stdout, (result.output, result.exception)
        assert "API key required" not in result.stdout and "No active model" not in result.stdout
    else:
        args = ("--resume-turn", turn.id, "--allowed-tools", "edit_file", "--output-format", "json")
        result = invoke(*args)
        payload = json.loads(result.stdout)
        if boundary in {"unsettled", "proposal"}:
            assert result.exit_code == 3 and payload["state"] == "provider_credentials_required", result.output
            assert json.loads(invoke("budget", "show", budget, "--attempts").stdout) == balance
            turn.load()
            assert turn.closed is None and len(turn.effects) == expected_edits
            assert not traffic and source.read_text() == f"answer = {expected_edits}\n"
            return
        assert result.exit_code == 0 and payload["response"] == "Updated the file.", (result.output, result.exception)
        assert json.loads(invoke(*args).stdout) == payload

    turn.load()
    assert not initializations and not traffic and source.read_text() == "answer = 1\n"
    assert turn.closed["response"] == "Updated the file." and len(turn.effects) == 1
    assert turn.steps[1]["spend"]["attempt"] == draft_charge["id"]
    assert len(turn.reconciled_attempts) == 1
    draft_charge.pop("completion_saved", None)
    assert json.loads(invoke("budget", "show", budget, "--attempts").stdout) == balance


def _reopen_managed_answer_in_avui(command, workspace, monkeypatch, turn, boundary, *, explicit):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    target = ["--resume-turn", turn.id] if explicit else ["--session", "fixture"]
    command = [*command, "run", "--engine", "lite", "--record-turns", "--tui-backend", "avui", *target]
    env = {**os.environ, "TERM": "xterm-256color"}
    with Peer(command, env, workspace, 40, workspace / "recovered.terminal", screen=True) as peer:
        if boundary == "proposal" and not explicit:
            peer.visible("API key required for router-fixture", "Enter sends")
            assert "Recovering saved answer" not in peer.screen.plain_text()
            peer.send(b"/resume-turn\r")
        if boundary == "proposal":
            peer.visible("provider_credentials_required", "API key required for router-fixture")
            if explicit:
                assert peer.screen.plain_text().count("API key required for router-fixture") == 1
        else:
            peer.visible("Updated the file.")
            screen = peer.screen.plain_text()
            assert "API key required" not in screen and "No active model" not in screen
        peer.send(b"/quit --after-turn\r")
        assert peer.process.wait(timeout=10) == 0


async def _reopen_managed_answer_in_acp(command, workspace, turn, boundary):
    acp = pytest.importorskip("acp")
    from tests.integration.test_acp_recorded import EditorClient, _initialize, _messages, _prompt

    client = EditorClient(workspace)
    async with acp.spawn_agent_process(client, *command, "acp", cwd=workspace,
                                       env=os.environ.copy(), use_unstable_protocol=True) as (peer, _):
        await _initialize(peer)
        loaded = await peer.load_session(session_id="fixture", cwd=str(workspace), mcp_servers=[])
        recovery = loaded.field_meta["wairu.dev/providerRecovery"]
        assert recovery["openrouter_native_reply"] == "settled" and recovery["through_seq"] == turn.tail
        assert not recovery["recovery"]["retry_eligible"] and not client.permissions
        assert "Enter `resume` to use the original reply." in _messages(client, "agent_message_chunk")
        result = await _prompt(peer, "fixture", "/resume")
    assert result.stop_reason == "end_turn" and result.field_meta["wairu.dev/turnId"] == turn.id
    assert not client.permissions
    if boundary == "proposal":
        assert result.field_meta["wairu.dev/providerRecovery"]["blocked"] == "provider_credentials_required"
        assert "`wairu auth add INSTANCE`" in _messages(client, "agent_message_chunk")
        return
    messages = [row.content.text for _, row in client.updates if row.session_update == "agent_message_chunk"
                and row.message_id == f"{turn.id}/turn.closed"]
    assert messages == ["Updated the file."]


@pytest.mark.parametrize("interruption", ["upstream-finished", "upstream-cancelled", "process-cut"])
def test_interrupted_openrouter_stream_retains_only_its_charge_identity(coding, router_script, monkeypatch, interruption):
    from llmcore.providers.openrouter_spending import generation_fingerprint
    from wairu.sessions.spending import BudgetGuard, BudgetLedger

    invoke, start, budget, source, wire, accounting, billing = coding
    cancelled = interruption == "upstream-cancelled"
    billing["cancelled"] = cancelled
    if interruption == "process-cut":
        if "fork" not in multiprocessing.get_all_start_methods():
            pytest.skip("Requires a forked process interruption fixture")
        context = multiprocessing.get_context("fork")
        generation_saved = context.Event()
        bind = BudgetGuard.bind_openrouter_generation

        async def interrupt(self, key, generation_id):
            await bind(self, key, generation_id)
            assert len(wire) == 1 and not accounting
            generation_saved.set()
            await asyncio.Event().wait()

        with monkeypatch.context() as cut:
            cut.setattr(BudgetGuard, "bind_openrouter_generation", interrupt)
            process = context.Process(target=invoke, args=start)
            process.start()
            try:
                assert generation_saved.wait(20), f"The first host did not bind a generation (exit {process.exitcode})"
            finally:
                if process.is_alive():
                    process.kill()
                process.join(10)
        assert process.exitcode == -9
        dispatches_here = 0
    else:
        router_script["disconnect_after"] = 2
        stopped = invoke(*start)
        assert stopped.exit_code == 1 and "budget_unconfirmed" in stopped.output
        dispatches_here = 1
    assert len(wire) == dispatches_here and not accounting
    assert source.read_text() == "answer = 0\n"

    generation_id = "gen-tool-fixture-1"
    report = invoke("budget", "show", budget, "--attempts")
    assert report.exit_code == 0 and generation_id not in report.stdout
    [attempt] = json.loads(report.stdout)["attempts"]
    assert attempt["state"] == "unknown"
    assert attempt["receipt"]["openrouter_generation_sha256"] == generation_fingerprint(generation_id)
    journal = default_journal()
    workspace = str(Path.cwd())
    ledger = BudgetLedger(journal, workspace)
    assert ledger.read_openrouter_native_completion(budget, attempt["owner"], attempt["id"]) is None

    reconciled = invoke("budget", "reconcile", budget)
    assert reconciled.exit_code == 0 and generation_id not in reconciled.stdout
    charge = json.loads(reconciled.stdout)
    assert charge["held"] == 0 and charge["settled"] == 357
    [outcome] = charge["attempts"]
    assert outcome["outcome"] == "settled" and outcome.get("cancelled", False) is cancelled
    receipt, private_id = ledger.openrouter_attempt(budget, attempt["id"])
    assert private_id is None
    if cancelled:
        with pytest.raises(ValueError, match="no matching managed generation settlement"):
            ledger.require_settled(
                budget, attempt["owner"], attempt["id"], MODEL, receipt["receipt"]["usage"], quote=receipt["quote"],
                generation_sha256=generation_fingerprint(generation_id),
            )

    [turn] = journal.streams(workspace, "coding")
    resumed = invoke("--resume-turn", turn["id"], "--output-format", "json")
    assert resumed.exit_code != 0
    assert len(wire) == dispatches_here and accounting == [generation_id]
    assert source.read_text() == "answer = 0\n"
    assert not any(row["kind"] == "effect.started" for row in journal.events(workspace, "coding", turn["id"]))


def test_openrouter_repairs_a_proposal_for_an_unadvertised_headless_tool(coding, router_script):
    invoke, start, budget, source, wire, accounting, _ = coding

    def respond(body):
        offered = {item["function"]["name"] for item in body["tools"]}
        assert "edit_file" in offered and "patch_file" not in offered
        if len(wire) == 3:
            assert source.read_text() == "answer = 1\n"
            assert [item["tool_call_id"] for item in body["messages"] if item["role"] == "tool"] == ["allowed"]
            return 200, [({"content": "Updated the file."}, "stop")]
        assert len(wire) in (1, 2) and source.read_text() == "answer = 0\n"
        if len(wire) == 1:
            name, identity = "patch_file", "blocked"
            args = {"path": "fixture.py", "old_string": "answer = 0", "new_string": "answer = 9"}
        else:
            name, identity = "edit_file", "allowed"
            args = {"path": "fixture.py", "edits": [{"old": "answer = 0\n", "new": "answer = 1\n"}]}
        call = {"index": 0, "id": identity, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return 200, [({"tool_calls": [call]}, "tool_calls")]

    router_script["respond"] = respond
    result = invoke(*start)
    assert result.exit_code == 0, result.output
    turn = json.loads(result.stdout)["turn_id"]
    rows = default_journal().events(str(Path.cwd()), "coding", turn)
    assert sum(row["kind"] == "effect.started" for row in rows) == 1
    [rejection] = [row["body"]["tool_rejection"] for row in rows if row["body"].get("tool_rejection")]
    assert rejection["issue"]["code"] == "unadvertised_tool" and rejection["repair"] is True
    assert len(wire) == len(accounting) == 3 and source.read_text() == "answer = 1\n"
    assert json.loads(invoke("budget", "show", budget).stdout)["held"] == 0


@pytest.mark.parametrize("published", [False, True], ids=["accounting-pending", "accounting-settled"])
def test_managed_throttle_retry_keeps_its_rejection_accounting(coding, router_script, monkeypatch, published):
    from types import SimpleNamespace

    from llmcore.providers.openrouter_spending import generation_fingerprint
    from wairu.sessions import recorded_throttle
    from wairu.sessions.spending import BudgetLedger

    invoke, start, budget, source, wire, accounting, _ = coding
    identifier = "gen-tool-fixture-1"
    wall_time = recorded_throttle.time.time
    clock = SimpleNamespace(offset=0)
    monkeypatch.setattr(recorded_throttle, "time", SimpleNamespace(time=lambda: wall_time() + clock.offset))
    router_script["headers"] = {"Retry-After": "600", "X-Generation-Id": identifier}
    if not published:
        router_script["unavailable_accounting"] = identifier

    def respond(body):
        if len(wire) == 1:
            return 429, {"code": 429, "message": "Controlled pre-stream rejection",
                         "metadata": {"limit_source": "upstream_provider_shared_pool"}}
        assert len(wire) == 2 and body == wire[0]
        return 200, [({"content": "The replacement request completed."}, "stop")]

    router_script["respond"] = respond
    stopped = invoke(*start)
    assert stopped.exit_code == 1 and "provider_rate_limited" in stopped.stdout, stopped.output
    assert len(wire) == 1 and not accounting
    journal, workspace = default_journal(), str(Path.cwd())
    [turn] = journal.streams(workspace, "coding")
    ledger = BudgetLedger(journal, workspace)
    before = invoke("budget", "show", budget, "--attempts")
    [attempt] = json.loads(before.stdout)["attempts"]
    assert before.exit_code == 0 and identifier not in before.stdout
    assert attempt["state"] == "unknown" and attempt["receipt"]["openrouter_rejection_status"] == 429
    assert attempt["receipt"]["openrouter_generation_sha256"] == generation_fingerprint(identifier)
    with pytest.raises(ValueError, match="rejection cannot stage"):
        ledger.stage_openrouter_completion(budget, attempt["owner"], attempt["id"], identifier,
                                           "A rejected request supplied no executable response.", MODEL, "fixture-route")
    assert ledger.read_openrouter_native_completion(budget, attempt["owner"], attempt["id"]) is None

    reconciled = invoke("budget", "reconcile", budget)
    assert reconciled.exit_code == 0 and identifier not in reconciled.stdout
    report = json.loads(reconciled.stdout)
    [lookup] = report["attempts"]
    assert lookup["outcome"] == ("settled" if published else "pending")
    assert report["held"] == (0 if published else attempt["ceiling"])
    assert len(wire) == 1 and accounting == [identifier]
    receipt, lookup_id = ledger.openrouter_attempt(budget, attempt["id"])
    assert receipt["receipt"]["openrouter_rejection_status"] == 429
    assert lookup_id == (None if published else identifier)
    if published:
        with pytest.raises(ValueError, match="no matching managed generation settlement"):
            ledger.require_settled(budget, attempt["owner"], attempt["id"], MODEL, receipt["receipt"]["usage"],
                                   quote=receipt["quote"], generation_sha256=generation_fingerprint(identifier))
    recovery = invoke("turn", "recovery", turn["id"])
    assert ("original charge settled" if published else "original charge unconfirmed") in recovery.stdout

    clock.offset += 601
    resumed = invoke("--engine", "lite", "--model", f"router-fixture:{MODEL}", "--allowed-tools", "edit_file",
                     "--output-format", "json", "--resume-turn", turn["id"])
    assert resumed.exit_code == 0, resumed.output
    assert json.loads(resumed.stdout)["response"] == "The replacement request completed."
    assert len(wire) == 2 and accounting == [identifier, "gen-tool-fixture-2"]
    rows = journal.events(workspace, "coding", turn["id"])
    assert not any(row["kind"] == "effect.started" for row in rows)
    assert source.read_text() == "answer = 0\n"


def test_openrouter_recovers_the_workspace_path_hint_from_a_saved_read(coding, router_script, monkeypatch):
    from wairu.sessions.coding_receipts import CodingReceipts, UnsettledTurn

    invoke, start, budget, source, wire, accounting, _ = coding
    workspace = source.parent

    def respond(body):
        grep = next(tool["function"] for tool in body["tools"] if tool["function"]["name"] == "grep")
        description = grep["parameters"]["properties"]["path"]["description"]
        assert 'Use "."' in description and "Omit the workspace folder name" in description
        feedback = [row for row in body["messages"] if row["role"] == "tool"]
        if len(wire) == 3:
            observed = json.loads(feedback[-1]["content"])
            assert feedback[-1]["tool_call_id"] == "corrected-path" and observed["count"] == 1
            return 200, [({"content": "Located the assignment."}, "stop")]
        if len(wire) == 1:
            identity, path = "repeated-prefix", workspace.name
            assert not feedback
        else:
            assert len(wire) == 2
            [failure] = feedback
            observed = json.loads(failure["content"])
            assert failure["tool_call_id"] == "repeated-prefix" and observed["error_code"] == "workspace_path_prefix"
            identity, path = "corrected-path", observed["suggested_path"]
            assert path == "."
        call = {"index": 0, "id": identity, "type": "function", "function": {
            "name": "grep", "arguments": json.dumps({"pattern": "answer", "path": path, "include": "fixture.py"}),
        }}
        return 200, [({"tool_calls": [call]}, "tool_calls")]

    router_script["respond"] = respond
    add = CodingReceipts.add

    async def interrupt(self, kind, *args, **kwargs):
        await add(self, kind, *args, **kwargs)
        if kind == "tool.result" and kwargs.get("step") == 0:
            raise UnsettledTurn("fixture_interrupted", "Stopped after recording the path hint")

    with monkeypatch.context() as patch:
        patch.setattr(CodingReceipts, "add", interrupt)
        first = invoke(*start[:-1], "Find the answer assignment.")
    assert first.exit_code == 1 and "Stopped after recording the path hint" in first.output
    assert len(wire) == len(accounting) == 1
    turn_id = json.loads(first.stdout)["turn_id"]
    result = invoke("--resume-turn", turn_id, "--model", f"router-fixture:{MODEL}", "--allowed-tools", "edit_file",
                    "--output-format", "json")
    assert result.exit_code == 0 and json.loads(result.stdout)["response"] == "Located the assignment.", result.output
    assert len(wire) == len(accounting) == 3
    rows = default_journal().events(str(workspace), "coding", turn_id)
    assert [row["body"]["step"] for row in rows if row["kind"] == "effect.started"] == [0, 1]
    assert source.read_text() == "answer = 0\n"
    assert json.loads(invoke("budget", "show", budget).stdout)["held"] == 0


@pytest.mark.parametrize("foreground", [False, True], ids=["direct", "supervised"])
def test_openrouter_recovers_the_path_hint_from_a_saved_shell_failure(coding, router_script, monkeypatch, foreground):
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.tool_dispatch import ToolDispatcher

    invoke, start, budget, source, wire, accounting, _ = coding
    workspace = source.parent
    engine = workspace / "engine"
    engine.mkdir()
    (engine / "test.cpp").write_text("int perft();\n")
    (workspace / "independent-tests").mkdir()
    prefix = shlex.quote(f"{workspace.name}/engine")
    tests = shlex.quote(f"{workspace.name}/independent-tests")
    command = f"grep -rn perft {prefix} --include='*.cpp' | head -30; ls {prefix} {tests}"
    start = tuple("run_command" if part == "edit_file" else part for part in start)
    if foreground:
        with (workspace / "wairu.toml").open("a") as config:
            config.write("\n[wairu.plugins.jobs]\nenabled=true\nforeground=true\n")

    def respond(body):
        feedback = [row for row in body["messages"] if row["role"] == "tool"]
        if len(wire) == 3:
            assert feedback[-1]["tool_call_id"] == "corrected-search"
            assert json.loads(feedback[-1]["content"])["count"] == 1
            return 200, [({"content": "Found the chess source."}, "stop")]
        if len(wire) == 1:
            identity, name, arguments = "missing-path", "run_command", {"command": command}
        else:
            [failure] = feedback
            observed = failure["content"]
            assert failure["tool_call_id"] == "missing-path" and "Exit code: 2" in observed
            assert "[workspace_path_prefix]" in observed and "No such file" in observed
            assert ("Job ID:" in observed) == foreground
            label = "Workspace path hints: "
            [line] = [line for line in observed.splitlines() if line.startswith(label)]
            hints = {row["path"]: row["suggested_path"] for row in json.loads(line.removeprefix(label))}
            assert hints == {f"{workspace.name}/engine": "engine", f"{workspace.name}/independent-tests": "independent-tests"}
            identity, name = "corrected-search", "grep"
            arguments = {"pattern": "perft", "path": hints[f"{workspace.name}/engine"], "include": "*.cpp"}
        call = {"index": 0, "id": identity, "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments),
        }}
        return 200, [({"tool_calls": [call]}, "tool_calls")]

    router_script["respond"] = respond
    run_step = ToolDispatcher._run_tool_step

    async def interrupt(self, *args, **kwargs):
        result = await run_step(self, *args, **kwargs)
        if kwargs["step"] == 0:
            raise UnsettledTurn("fixture_interrupted", "Stopped after recording the shell path hint")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(ToolDispatcher, "_run_tool_step", interrupt)
        first = invoke(*start[:-1], "Find perft in the C++ source.")
    assert first.exit_code == 1 and "Stopped after recording the shell path hint" in first.output
    assert len(wire) == len(accounting) == 1
    turn_id = json.loads(first.stdout)["turn_id"]
    result = invoke("--resume-turn", turn_id, "--model", f"router-fixture:{MODEL}", "--allowed-tools", "run_command",
                    "--output-format", "json")
    assert result.exit_code == 0 and json.loads(result.stdout)["response"] == "Found the chess source.", result.output
    assert len(wire) == len(accounting) == 3
    rows = default_journal().events(str(workspace), "coding", turn_id)
    assert [row["body"]["step"] for row in rows if row["kind"] == "effect.started"] == [0, 1]
    assert json.loads(invoke("budget", "show", budget).stdout)["held"] == 0


@pytest.mark.parametrize("effort", [None, "low"], ids=["default", "low"])
def test_saved_openrouter_tool_proposal_requires_the_original_settlement_on_resume(coding, router_script, monkeypatch, effort):
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.tool_dispatch import ToolDispatcher

    invoke, start, budget, source, wire, accounting, _ = coding
    if effort:
        router_script.update(reasoning={"supported_efforts": ["low", "high"]},
                             catalog_parameters=["max_tokens", "tools", "reasoning"])
        start = ("--effort", effort, *start)

    async def interrupt(self, spend, receipts):
        raise UnsettledTurn("budget_unconfirmed", "Fixture interruption after assistant save")

    with monkeypatch.context() as patch:
        patch.setattr(ToolDispatcher, "_require_coding_settlement", interrupt)
        stopped = invoke(*start)
    assert stopped.exit_code == 1 and "Fixture interruption" in stopped.output
    journal = default_journal()
    workspace = str(Path.cwd())
    [turn] = journal.streams(workspace, "coding")
    options = ("--engine", "lite", "--model", f"router-fixture:{MODEL}", "--resume-turn", turn["id"],
               "--output-format", "json", "--allowed-tools", "edit_file")
    changed_policy = invoke(*options[:-1], "edit_file,patch_file")
    assert changed_policy.exit_code == 1 and "contract_changed" in changed_policy.output
    assert len(wire) == 1 and source.read_text() == "answer = 0\n"
    with journal.transaction(write=True) as db:
        [original] = db.execute("SELECT receipt FROM spend_attempts WHERE budget=?", (budget,)).fetchone()
        altered = {**json.loads(original), "reported_fee_usd": "0.0000003565"}
        db.execute("UPDATE spend_attempts SET receipt=? WHERE budget=?", (json.dumps(altered), budget))
    refused = invoke(*options)
    assert refused.exit_code == 1 and "budget_unconfirmed" in refused.output
    assert source.read_text() == "answer = 0\n" and len(wire) == len(accounting) == 1

    with journal.transaction(write=True) as db:
        db.execute("UPDATE spend_attempts SET receipt=? WHERE budget=?", (original, budget))
    resumed = invoke(*options)
    assert resumed.exit_code == 0, resumed.output
    assert source.read_text() == "answer = 1\n" and len(wire) == len(accounting) == 2
    assert all("patch_file" not in {tool["function"]["name"] for tool in body["tools"]} for body in wire)
    rows = journal.events(workspace, "coding", turn["id"])
    assert sum(row["kind"] == "attempt.reconciled" for row in rows) == 1
    assert sum(row["kind"] == "effect.started" for row in rows) == 1
    [admitted] = [row["body"]["budget_route"] for row in rows if row["kind"] == "turn.managed_route_admitted"]
    assert admitted["openrouter_quote"].get("reasoning_effort") == effort
    assert [request.get("reasoning", {}).get("effort") for request in wire] == [effort, effort]


def test_openrouter_effort_survives_a_cut_before_the_first_budget_quote(coding, router_script, monkeypatch):
    from wairu.cli.commands import print_cmd
    from wairu.sessions.coding_receipts import UnsettledTurn

    invoke, start, budget, source, wire, accounting, _ = coding
    router_script.update(reasoning={"supported_efforts": ["low"]},
                         catalog_parameters=["max_tokens", "tools", "reasoning"])
    opening = print_cmd._open_headless_turn

    async def interrupt(receipts, body):
        await opening(receipts, body)
        raise UnsettledTurn("contract_changed", "Fixture cut after the route opening")

    with monkeypatch.context() as patch:
        patch.setattr(print_cmd, "_open_headless_turn", interrupt)
        stopped = invoke("--effort", "low", *start)
    assert stopped.exit_code == 1 and "Fixture cut after the route opening" in stopped.output
    assert not wire and not accounting
    journal, workspace = default_journal(), str(Path.cwd())
    [turn] = journal.streams(workspace, "coding")
    opened, *remaining = journal.events(workspace, "coding", turn["id"])
    assert opened["kind"] == "turn.opened"
    assert all(row["kind"] != "turn.managed_route_admitted" for row in remaining)
    assert opened["body"]["headless_route"]["choice"]["effort"] == "low"
    resumed = invoke("--engine", "lite", "--resume-turn", turn["id"], "--allowed-tools", "edit_file",
                     "--output-format", "json")
    assert resumed.exit_code == 0, resumed.output
    assert source.read_text() == "answer = 1\n" and len(wire) == len(accounting) == 2
    assert all(row["reasoning"] == {"effort": "low"} for row in wire)
    assert json.loads(invoke("budget", "show", budget).stdout)["held"] == 0


@pytest.mark.parametrize("missing", [1, 2], ids=["native-proposal", "final-with-feedback"])
def test_delayed_openrouter_accounting_recovers_the_same_native_reply(coding, router_script, monkeypatch, missing):
    from llmcore.api import LLMCore
    from wairu.sessions.coding_receipts import CodingReceipts

    if not hasattr(LLMCore, "recover_openrouter_native_completion"):
        pytest.skip("Requires delayed native OpenRouter recovery")
    monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", ())
    monkeypatch.setattr("wairu.sessions.managed_accounting._RECOVERY_DELAYS", (0,))
    invoke, start, budget, source, wire, accounting, _ = coding
    unavailable = router_script["unavailable_accounting"] = f"gen-tool-fixture-{missing}"
    dispatch_trace = source.with_name("accounting-dispatch.jsonl")
    stopped = invoke(*start, "--trace-file", str(dispatch_trace), "--trace-http")
    assert stopped.exit_code == 1 and "budget_unconfirmed" in stopped.output
    assert len(wire) == missing and accounting[-1] == unavailable
    expected = "answer = 0\n" if missing == 1 else "answer = 1\n"
    assert source.read_text() == expected

    journal, workspace = default_journal(), str(Path.cwd())
    [turn] = journal.streams(workspace, "coding")
    receipt = CodingReceipts(journal, workspace, turn["id"])
    receipt.load()
    original_attempt = receipt.recoverable_provider_attempt
    key = original_attempt["completion"]["key"]
    original_at = original_attempt["sequence"]
    capture = json.loads(invoke("trace", "show", str(dispatch_trace)).stdout)
    blocked_lookup = next(row for row in capture["accounting"] if row["journal_seq"] == original_at)
    assert blocked_lookup["http_status"] == {"404": 2}
    assert blocked_lookup["sources"] == {"dispatch": 1, "recovery": 1}
    assert len(capture["provider_attempts"]) == len(wire)
    assert all("reply_adoption" not in attempt for attempt in capture["provider_attempts"])
    held = json.loads(invoke("budget", "show", budget, "--attempts").output)
    [pending_charge] = [attempt for attempt in held["attempts"] if attempt["id"] == key]
    assert pending_charge["state"] == "unknown" and pending_charge["completion_saved"] is True
    assert "draft" not in pending_charge and "generation_id" not in pending_charge

    def watch_accounting(state):
        watched = invoke("turn", "watch", turn["id"], "--once", "--json")
        assert watched.exit_code == 0, watched.output
        [checkpoint] = [row for row in map(json.loads, watched.stdout.splitlines()) if row["type"] == "watch.model"]
        assert checkpoint["attempt_at"] == original_at and checkpoint["openrouter_native_reply"] == state
        assert checkpoint["coordinator_active"] is False and checkpoint["step"] == missing - 1
        assert all(secret not in json.dumps(checkpoint) for secret in (key, unavailable, "Updated the file."))

    lookups_before_watch = len(accounting)
    watch_accounting("unknown")
    watch_text = invoke("turn", "watch", turn["id"], "--once")
    assert "Saved OpenRouter reply awaiting accounting" in watch_text.stdout
    assert len(accounting) == lookups_before_watch and len(wire) == missing
    recovery = invoke("turn", "recovery", turn["id"], "--json")
    assert recovery.exit_code == 0, recovery.output
    snapshot = json.loads(recovery.output)
    assert snapshot["openrouter_native_reply"] == "unknown"
    assert not snapshot["recovery"]["retry_eligible"]
    text = invoke("turn", "recovery", turn["id"]).output
    assert "Saved OpenRouter reply awaiting accounting" in text and "--retry-provider-at" not in text
    resend = invoke("turn", "retry-provider", turn["id"], "--at", str(snapshot["through_seq"]))
    assert resend.exit_code == 2 and "The OpenRouter reply is saved" in resend.output
    assert len(wire) == missing
    with journal.transaction() as db:
        [draft] = db.execute("SELECT draft FROM openrouter_native_completions WHERE attempt=?", (key,))
    staged = json.loads(draft["draft"])
    assert staged["finish_reason"] == ("tool_calls" if missing == 1 else "stop")
    if missing == 2:
        [feedback] = [message for message in staged["suffix"] if message["role"] == "tool"]
        assert feedback["tool_call_id"] == "edit"

    resume = ("--engine", "lite", "--model", f"router-fixture:{MODEL}", "--resume-turn", turn["id"],
              "--output-format", "json", "--allowed-tools", "edit_file")
    monkeypatch.setattr("wairu.sessions.managed_accounting._RECOVERY_DELAYS", ())
    blocked_trace = source.with_name("accounting-blocked.jsonl")
    blocked = invoke(*resume, "--trace-file", str(blocked_trace), "--trace-http")
    assert blocked.exit_code == 1 and "budget_unconfirmed" in blocked.output
    assert len(wire) == missing and source.read_text() == expected
    blocked_capture = json.loads(invoke("trace", "show", str(blocked_trace)).stdout)
    assert not blocked_capture["provider_attempts"]
    [lookup] = blocked_capture["accounting"]
    assert lookup["journal_seq"] == original_at and lookup["http_status"] == {"404": 1}
    portable = source.with_name("accounting-shareable.jsonl")
    assert invoke("trace", "export", str(blocked_trace), "--output", str(portable)).exit_code == 0
    anonymous = json.loads(invoke("trace", "show", str(portable)).stdout)
    [public_lookup] = anonymous["accounting"]
    assert public_lookup["accounting_attempt"] == 1 and "journal_seq" not in public_lookup
    assert public_lookup["recent"][0]["status_code"] == 404
    assert all(sensitive not in portable.read_text() for sensitive in (unavailable, key, turn["id"], "lookup_id"))
    del router_script["unavailable_accounting"]
    if missing == 2:
        reconciled = invoke("budget", "reconcile", budget, key)
        assert reconciled.exit_code == 0, reconciled.output
        captured = json.loads(invoke("trace", "show", str(dispatch_trace)).stdout)
        assert all("reply_adoption" not in attempt for attempt in captured["provider_attempts"])
        text = invoke("turn", "recovery", turn["id"]).output
        assert "Saved OpenRouter reply ready to recover" in text
        lookups = len(accounting)
        watch_accounting("settled")
        assert len(accounting) == lookups
    recovered_trace = source.with_name("accounting-recovered.jsonl")
    resumed = invoke(*resume, "--trace-file", str(recovered_trace), "--trace-http")
    assert resumed.exit_code == 0, resumed.output
    assert json.loads(resumed.output)["response"] == "Updated the file."
    assert source.read_text() == "answer = 1\n" and len(wire) == 2
    if missing == 2:
        assert len(accounting) == lookups
        assert "accounting" not in json.loads(invoke("trace", "show", str(recovered_trace)).stdout)
    else:
        recovery_capture = json.loads(invoke("trace", "show", str(recovered_trace)).stdout)
        recovered_lookup = next(row for row in recovery_capture["accounting"] if row["journal_seq"] == original_at)
        assert recovered_lookup["sources"] == {"recovery": 1} and recovered_lookup["http_status"] == {"200": 1}
    ledger = json.loads(invoke("budget", "show", budget, "--attempts").output)
    assert ledger["settled"] == 714 and ledger["held"] == 0
    assert all("completion_saved" not in attempt for attempt in ledger["attempts"])
    finished = invoke("turn", "watch", turn["id"], "--once", "--json")
    assert finished.exit_code == 0 and "openrouter_native_reply" not in finished.stdout
    with journal.transaction() as db:
        assert db.execute("SELECT count(*) FROM openrouter_native_completions").fetchone()[0] == 0
    events = journal.events(workspace, "coding", turn["id"])
    assert sum(row["kind"] == "attempt.reconciled" for row in events) == 1
    assert sum(row["kind"] == "effect.started" for row in events) == 1
    original = json.loads(invoke("trace", "context", str(dispatch_trace)).stdout)
    [adopted] = [attempt for attempt in original["attempts"] if attempt.get("reply_adoption")]
    assert adopted["outcome"] == "settled" and adopted["provider_outcome"] == "unconfirmed"
    assert adopted["usage"] == {"prompt_tokens": 500, "completion_tokens": 32}
    successor = json.loads(invoke("trace", "context", str(recovered_trace)).stdout)
    assert successor["earlier_reply_adoptions"] == [adopted["reply_adoption"]]
    assert adopted["reply_adoption"]["request_sequence"] == original_at
    assert adopted["reply_adoption"]["settled_nano_usd"] == 357
    combined = json.loads(invoke("trace", "metrics", str(dispatch_trace), str(recovered_trace)).stdout)
    settled = combined["adopted_replies"]
    assert settled["requests"] == settled["with_provider_observation"] == 1
    assert settled["usage"] == adopted["usage"] and settled["settled_nano_usd"] == 357
    assert settled["routes"][0]["configured_instance"] == "router-fixture"
    assert combined["provider_attempts"]["native"]["attempts"] == 2
    assert combined["provider_attempts"]["native"]["outcomes"]["unconfirmed"] == 1
    assert combined["native_unconfirmed"] == {"observations": 1, "verified_saved_replies": 1, "without_verified_reply": 0}
    only_resume = json.loads(invoke("trace", "metrics", str(recovered_trace)).stdout)["adopted_replies"]
    assert only_resume["requests"] == 1 and only_resume["with_provider_observation"] == 0
    assert only_resume["settled_nano_usd"] == 357
    replay_trace = source.with_name("accounting-replayed.jsonl")
    replay = invoke(*resume, "--trace-file", str(replay_trace), "--trace-http")
    assert replay.exit_code == 0 and len(wire) == 2
    replayed = json.loads(invoke("trace", "show", str(replay_trace)).stdout)
    assert "accounting" not in replayed and "earlier_reply_adoptions" not in replayed


@pytest.mark.parametrize("delayed", [False, True], ids=["partial-answer", "recovered-empty-answer"])
def test_guarded_native_output_cutoff_reports_an_incomplete_turn(coding, router_script, monkeypatch, delayed):
    from wairu.sessions.tool_outcomes import EXIT_OUTPUT_TRUNCATED

    invoke, start, budget, source, wire, accounting, _ = coding
    answer = "" if delayed else "Partial answer."
    router_script["respond"] = lambda _body: (200, [({"content": answer}, "length")])
    start = tuple("jsonl" if arg == "json" else arg for arg in start[:-1])
    if delayed:
        monkeypatch.setattr("wairu.sessions.managed_accounting._RECOVERY_DELAYS", ())
        router_script["unavailable_accounting"] = "gen-tool-fixture-1"
    result = invoke("--max-tool-rounds", "0", *start, "Report the result.")
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    turn_id = frames[-1]["turn_id"]
    resume = ("--resume-turn", turn_id, "--model", f"router-fixture:{MODEL}", "--output-format", "jsonl",
              "--allowed-tools", "edit_file")
    if delayed:
        assert result.exit_code == 1 and frames[-1]["state"] == "budget_unconfirmed"
        del router_script["unavailable_accounting"]
        result = invoke(*resume)
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        [settled] = [frame for frame in frames if frame["type"] == "model.settled"]
        assert settled["recovered"] is True
    assert result.exit_code == EXIT_OUTPUT_TRUNCATED and frames[-1]["status"] == "incomplete", result.output
    assert frames[-1]["result"]["output_truncated"] is True
    assert frames[-1]["result"]["response"] == answer and not frames[-1]["result"]["tool_calls"]
    assert source.read_text() == "answer = 0\n" and len(wire) == 1 and not wire[0].get("tools")
    assert len(accounting) == (2 if delayed else 1)
    ledger = json.loads(invoke("budget", "show", budget).stdout)
    assert ledger["held"] == 0 and ledger["settled"] == 357
    replay = invoke(*resume)
    assert replay.exit_code == EXIT_OUTPUT_TRUNCATED and len(wire) == 1
    replay_result = json.loads(replay.stdout.splitlines()[-1])
    assert replay_result["replayed"] is True and replay_result["result"] == frames[-1]["result"]


def test_accounting_trace_exposes_authentication_refusal_without_retry(coding, router_script):
    invoke, start, _, source, wire, accounting, _ = coding
    router_script.update(unavailable_accounting="gen-tool-fixture-1", accounting_status=401)
    trace = source.with_name("accounting-refused.jsonl")
    stopped = invoke(*start, "--trace-file", str(trace), "--trace-http")
    assert stopped.exit_code == 1 and "budget_unconfirmed" in stopped.output
    assert len(wire) == len(accounting) == 1 and source.read_text() == "answer = 0\n"
    capture = json.loads(invoke("trace", "show", str(trace)).stdout)
    [row] = capture["accounting"]
    assert row["http_status"] == {"401": 1} and row["sources"] == {"dispatch": 1}
    assert row["recent"][0]["outcome"] == "refused"


@pytest.mark.parametrize("status", [404, 429], ids=["unpublished", "throttled"])
def test_openrouter_recovers_the_staged_reply_while_the_turn_is_live(coding, router_script, monkeypatch, status):
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_deferred_openrouter_accounting", False):
        pytest.skip("Requires host-paced native OpenRouter recovery")
    monkeypatch.setattr("wairu.sessions.managed_accounting._RECOVERY_DELAYS", (0, 0, 0, 0))
    invoke, start, budget, source, wire, accounting, _ = coding
    target = router_script["unavailable_accounting"] = "gen-tool-fixture-1"
    router_script.update(reasoning={"supported_efforts": ["low"]},
                         catalog_parameters=["max_tokens", "tools", "reasoning"], accounting_status=status)
    if status == 429:
        router_script["accounting_headers"] = {"Retry-After": "1"}
    trace = source.with_name("accounting-in-band.jsonl")
    target_lookups = []

    def publish_charge(generation):
        if generation == target:
            assert source.read_text() == "answer = 0\n"
            target_lookups.append(time.monotonic())
        if generation == target and accounting.count(target) == 5:
            del router_script["unavailable_accounting"]

    router_script["on_accounting"] = publish_charge
    result = invoke(*start, "--effort", "low", "--trace-file", str(trace), "--trace-http")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["response"] == "Updated the file."
    assert source.read_text() == "answer = 1\n" and len(wire) == 2
    assert accounting == [target] * 5 + ["gen-tool-fixture-2"]
    if status == 429:
        assert all(later - earlier >= 1 for earlier, later in zip(target_lookups, target_lookups[1:]))
    captured = json.loads(invoke("trace", "show", str(trace)).stdout)
    first, second = captured["accounting"]
    assert first["sources"] == {"dispatch": 1, "recovery": 4} and first["http_status"] == {str(status): 4, "200": 1}
    assert second["sources"] == {"dispatch": 1} and second["http_status"] == {"200": 1}
    report = json.loads(invoke("budget", "show", budget, "--attempts").output)
    assert report["held"] == 0 and report["settled"] == 714 and len(report["attempts"]) == 2
    journal, workspace = default_journal(), str(Path.cwd())
    [turn] = journal.streams(workspace, "coding")
    events = journal.events(workspace, "coding", turn["id"])
    assert sum(row["kind"] == "attempt.reconciled" for row in events) == 1
    assert sum(row["kind"] == "effect.started" for row in events) == 1
    assert captured["provider_attempts"][0]["outcome"] == "unconfirmed"
    adoption = captured["provider_attempts"][0]["reply_adoption"]
    assert adoption["usage"] == {"prompt_tokens": 500, "completion_tokens": 32}
    assert adoption["settled_nano_usd"] == report["attempts"][0]["settled"] == 357
    assert "reply_adoption" not in captured["provider_attempts"][1]
    rendered = invoke("trace", "context", str(trace), "--tree")
    assert rendered.exit_code == 0 and "Saved reply adopted" in rendered.output

    from wairu.sessions.trace_follow import read_trace_snapshot, start_trace_follow

    _, followed = start_trace_follow(trace)
    assert followed.report["provider_attempts"][0]["reply_adoption"] == adoption
    snapshot, _ = read_trace_snapshot(trace)
    assert snapshot["provider_attempts"][0]["reply_adoption"] == adoption

    copy = trace.with_name("unregistered-copy.jsonl")
    copy.write_bytes(trace.read_bytes())
    copy.chmod(0o600)
    copied = json.loads(invoke("trace", "context", str(copy)).stdout)
    assert "reply_adoption" not in copied["attempts"][0]
    metrics = json.loads(invoke("trace", "metrics", str(copy), str(trace)).stdout)
    assert [row["state"] for row in metrics["captures"]] == ["read", "duplicate"]
    assert metrics["adopted_replies"]["requests"] == 1
    assert metrics["native_unconfirmed"] == {"observations": 1, "verified_saved_replies": 1, "without_verified_reply": 0}
    rendered = invoke("trace", "metrics", str(copy), str(trace), "--tree")
    assert rendered.exit_code == 0 and "1 with verified saved replies · 0 without verified replies" in rendered.stdout
    assert metrics["adopted_replies"]["routes"][0]["reasoning_effort"] == "low"
    assert metrics["accounting"]["native"]["lookups"] == 6
    assert metrics["timing"]["accounting_recovery"]["measured"] == 1
    outside = trace.parent / "other-workspace"
    outside.mkdir()
    with monkeypatch.context() as foreign:
        foreign.chdir(outside)
        foreign_view = json.loads(invoke("trace", "context", str(trace)).stdout)
    assert "reply_adoption" not in foreign_view["attempts"][0]

    with journal.transaction(write=True) as db:
        db.execute("UPDATE spend_attempts SET receipt=json_set(receipt, '$.reported_fee_usd', '0.0000003565') "
                   "WHERE budget=? AND attempt=?", (budget, report["attempts"][0]["id"]))
    altered = json.loads(invoke("trace", "context", str(trace)).stdout)["attempts"][0]
    assert altered["outcome"] == "unconfirmed" and "reply_adoption" not in altered
    assert len(wire) == 2 and len(accounting) == 6


def test_extended_budget_wait_recovers_original_reply_past_the_first_poll_sequence(coding, router_script, monkeypatch):
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_deferred_openrouter_accounting", False):
        pytest.skip("Requires host-paced native OpenRouter recovery")
    monkeypatch.setattr("wairu.sessions.managed_accounting._RECOVERY_DELAYS", (0.001, 0.002))
    invoke, start, original_budget, source, wire, accounting, _ = coding
    created = invoke("budget", "create", "--usd", "0.01", "--max-output-tokens", "64",
                     "--accounting-wait-seconds", "240")
    assert created.exit_code == 0, created.output
    budget = json.loads(created.output)["budget_id"]
    start = tuple(budget if arg == original_budget else arg for arg in start)
    target = router_script["unavailable_accounting"] = "gen-tool-fixture-1"

    def publish_charge(generation):
        if generation == target:
            assert source.read_text() == "answer = 0\n"
            if accounting.count(target) == 6:
                del router_script["unavailable_accounting"]

    router_script["on_accounting"] = publish_charge
    result = invoke(*(argument if argument != "json" else "jsonl" for argument in start))
    assert result.exit_code == 0, result.output
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    [wait] = [frame for frame in frames if frame["type"] == "model.accounting_wait"]
    first_start, first_settlement = (next(frame for frame in frames if frame["type"] == kind and frame["step"] == 0)
                                     for kind in ("model.started", "model.settled"))
    assert wait["replayed"] is False and wait["step"] == 0
    assert wait["attempt_at"] == first_start["at"] == first_settlement["attempt_at"]
    assert first_start["seq"] < wait["seq"] < first_settlement["seq"]
    assert len([frame for frame in frames if frame["type"] == "tool.started"]) == 1
    assert first_settlement["seq"] < next(frame["seq"] for frame in frames if frame["type"] == "tool.started")
    assert "gen-tool-fixture" not in json.dumps(wait)
    assert accounting == [target] * 6 + ["gen-tool-fixture-2"]
    assert len(wire) == 2 and source.read_text() == "answer = 1\n"
    report = json.loads(invoke("budget", "show", budget, "--attempts").output)
    assert report["held"] == 0 and report["accounting_wait_seconds"] == 240
    assert [row["state"] for row in report["attempts"]] == ["settled", "settled"]
    replay = invoke("--resume-turn", frames[-1]["turn_id"], "--allowed-tools", "edit_file", "--output-format", "jsonl")
    assert replay.exit_code == 0 and "model.accounting_wait" not in replay.stdout
    assert len(wire) == 2 and len(accounting) == 7


def test_budget_accounting_wait_defaults_and_reads_original_rows(coding):
    from wairu.sessions.spending import BudgetLedger

    invoke, _, original_budget, *_ = coding
    created = invoke("budget", "create", "--usd", "0.01")
    assert created.exit_code == 0, created.output
    assert json.loads(created.output)["accounting_wait_seconds"] == 180
    rejected = invoke("budget", "create", "--usd", "0.01", "--accounting-wait-seconds", "901")
    assert rejected.exit_code != 0

    journal = default_journal()
    with journal.transaction(write=True) as db:
        # A budget made before recovery policies had a budgets row only.
        db.execute("DELETE FROM budget_native_accounting WHERE budget=?", (original_budget,))
    ledger = BudgetLedger(journal, str(Path.cwd()))
    assert ledger.status(original_budget)["accounting_wait_seconds"] == 95
    assert ledger.bind(original_budget, "test").accounting_wait_seconds == 95
    outside = BudgetLedger(journal, str(Path.cwd() / "other"))
    with pytest.raises(ValueError, match="Unknown budget in this workspace"):
        outside.bind(original_budget, "test")


@pytest.mark.asyncio
@pytest.mark.parametrize(("published_after", "expected"), [(4.5, [1, 3, 5]), (6.5, [1, 3, 5, 7])])
async def test_accounting_probes_the_early_publication_gap(monkeypatch, published_after, expected):
    from llmcore.providers.openrouter_spending import OpenRouterAccountingPending
    from wairu.sessions.managed_accounting import recover_with_accounting_wait

    elapsed = 0.0
    lookups, notices = [], []

    async def wait(delay):
        nonlocal elapsed
        elapsed += delay

    async def lookup():
        lookups.append(elapsed)
        if elapsed < published_after:
            raise OpenRouterAccountingPending("Still awaiting publication")
        return "saved reply"

    with monkeypatch.context() as clock:
        clock.setattr(asyncio.get_running_loop(), "time", lambda: elapsed)
        clock.setattr(asyncio, "sleep", wait)
        assert await recover_with_accounting_wait(lookup, after_dispatch=True, wait_seconds=45,
                                                  on_wait=notices.append) == "saved reply"

    assert lookups == expected
    assert len(notices) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("window", "expected"), [(20, [3, 8]), (7, [3]), (2, [])])
async def test_accounting_throttle_respects_provider_delay_and_budget_window(monkeypatch, window, expected):
    from llmcore.exceptions import ProviderError
    from llmcore.providers.openrouter_spending import OpenRouterAccountingPending
    from wairu.sessions.managed_accounting import recover_with_accounting_wait

    elapsed = 0.0
    lookups = []
    first = OpenRouterAccountingPending(provider_error=ProviderError(status_code=429, retry_after_seconds=3))
    second = OpenRouterAccountingPending(provider_error=ProviderError(status_code=429, retry_after_seconds=5))

    async def wait(delay):
        nonlocal elapsed
        elapsed += delay

    async def lookup():
        lookups.append(elapsed)
        if len(lookups) == 1:
            raise second
        return "saved reply"

    with monkeypatch.context() as clock:
        clock.setattr(asyncio.get_running_loop(), "time", lambda: elapsed)
        clock.setattr(asyncio, "sleep", wait)
        result = recover_with_accounting_wait(lookup, after_dispatch=True, initial_pending=first, wait_seconds=window)
        if window == 20:
            assert await result == "saved reply"
        else:
            with pytest.raises(OpenRouterAccountingPending) as pending:
                await result
            assert pending.value is (second if lookups else first)

    assert lookups == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["deadline", "operator-stop"])
async def test_accounting_wait_stops_without_a_later_lookup(monkeypatch, cancel):
    from llmcore.providers.openrouter_spending import OpenRouterAccountingPending
    from wairu.sessions import managed_accounting

    monkeypatch.setattr(managed_accounting, "_RECOVERY_DELAYS", (10,))
    waiting = asyncio.Event()
    calls = []

    async def missing():
        calls.append(1)
        raise OpenRouterAccountingPending("Record unavailable")

    if cancel:
        recovery = asyncio.create_task(managed_accounting.recover_with_accounting_wait(
            missing, on_wait=lambda _: waiting.set(),
        ))
        await asyncio.wait_for(waiting.wait(), timeout=2)
        recovery.cancel()
        with pytest.raises(asyncio.CancelledError):
            await recovery
    else:
        monkeypatch.setattr(managed_accounting, "LEGACY_ACCOUNTING_WAIT_SECONDS", 5)
        with pytest.raises(OpenRouterAccountingPending, match="Record unavailable"):
            await managed_accounting.recover_with_accounting_wait(missing)
    assert calls == [1]


@pytest.mark.asyncio
async def test_accounting_deadline_cancels_a_lookup_in_progress():
    from llmcore.providers.openrouter_spending import OpenRouterAccountingPending
    from wairu.sessions.managed_accounting import recover_with_accounting_wait

    cancelled = asyncio.Event()

    async def stalled_lookup():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    with pytest.raises(OpenRouterAccountingPending):
        await asyncio.wait_for(recover_with_accounting_wait(stalled_lookup, wait_seconds=0.05), timeout=2)
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_accounting_wait_zero_leaves_only_the_immediate_resume_lookup():
    from llmcore.providers.openrouter_spending import OpenRouterAccountingPending
    from wairu.sessions.managed_accounting import recover_with_accounting_wait

    calls = []

    async def lookup():
        calls.append(1)
        return "saved"

    with pytest.raises(OpenRouterAccountingPending):
        await recover_with_accounting_wait(lookup, after_dispatch=True, wait_seconds=0)
    assert not calls
    assert await recover_with_accounting_wait(lookup, wait_seconds=0) == "saved"
    assert calls == [1]


@pytest.mark.parametrize("alter_charge", [False, True])
def test_interactive_openrouter_edit_confirms_settlement_at_approval(coding, router_script, monkeypatch, alter_charge):
    from wairu.repl.session import REPLSession

    invoke, _, budget, source, wire, accounting, _ = coding
    launch = () if alter_charge else ("--effort", "low")
    if launch:
        router_script.update(reasoning={"supported_efforts": ["low"]},
                             catalog_parameters=["max_tokens", "tools", "reasoning"])
    journal = default_journal()
    workspace = str(Path.cwd())
    approvals = []

    async def prompt(self, label):
        assert label.startswith("Approve edit_file?")
        assert source.read_text() == "answer = 0\n" and len(wire) == len(accounting) == 1
        with journal.transaction(write=alter_charge) as db:
            state, receipt = db.execute("SELECT state, receipt FROM spend_attempts WHERE budget=?", (budget,)).fetchone()
            if alter_charge:
                altered = {**json.loads(receipt), "reported_fee_usd": "0.0000003565"}
                db.execute("UPDATE spend_attempts SET receipt=? WHERE budget=?", (json.dumps(altered), budget))
        assert state == "settled"
        approvals.append(label)
        return "y"

    async def submit(self, **kwargs):
        await self.process_input("Change answer to one in fixture.py.")

    monkeypatch.setattr(REPLSession, "_prompt_turn_input", prompt)
    monkeypatch.setattr(REPLSession, "run", submit)
    result = invoke("run", "--engine", "lite", "--record-turns", "--budget", budget, "--model", f"router-fixture:{MODEL}",
                    "--session", "fixture", "--no-tui", *launch)
    assert len(approvals) == 1
    [turn] = journal.streams(workspace, "coding")
    rows = journal.events(workspace, "coding", turn["id"])
    assert rows[0]["body"]["budget_route"]["openrouter_quote"]["local_tools"] is True
    if alter_charge:
        assert "budget_unconfirmed" in result.output
        assert source.read_text() == "answer = 0\n" and len(wire) == len(accounting) == 1
        assert all(row["kind"] not in {"approval.decided", "effect.started"} for row in rows)
    else:
        assert result.exit_code == 0 and "Updated the file." in result.output, result.output
        assert source.read_text() == "answer = 1\n" and len(wire) == len(accounting) == 2
        assert rows[0]["body"]["budget_route"]["openrouter_quote"]["reasoning_effort"] == "low"
        assert all(row["reasoning"] == {"effort": "low"} for row in wire)


@pytest.mark.parametrize("mode", ["recover", "output_limit", "second_rejection", "resume", "interactive"])
def test_openrouter_reactive_turn_reuses_a_settled_shell_effect(coding, router_script, monkeypatch, mode):
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_managed_openrouter_context_recovery", False):
        pytest.skip("Requires managed OpenRouter context recovery")
    invoke, _, budget, source, wire, accounting, _ = coding
    config = source.with_name("wairu.toml")
    with config.open("a") as settings:
        settings.write('\n[wairu.compaction]\nauto="literal"\nreactive=true\n')
    source.write_text('from pathlib import Path\nwith Path("checks").open("a") as log: log.write("once\\n")\n'
                      'print("BEGIN\\n" + "fixture log line " * 780 + "\\nEND")\n')
    arguments = json.dumps({"command": shlex.join([sys.executable, "fixture.py"])})

    def script(body):
        if len(wire) == 1:
            return 200, [({"tool_calls": [{"index": 0, "id": "verify", "type": "function",
                                           "function": {"name": "run_command", "arguments": arguments}}]}, "tool_calls")]
        if len(wire) == 2 or mode == "second_rejection":
            code = "max_tokens_exceeded" if mode == "output_limit" else "context_length_exceeded"
            return 400, {"code": 400, "message": "Controlled limit response", "metadata": {"error_type": code}}
        assert len(wire) == 3
        return 200, [({"content": "Verifier finished."}, "stop")]

    router_script["respond"] = script
    journal = default_journal()
    task = "Run fixture.py and report its result."
    route = ("--engine", "lite", "--model", f"router-fixture:{MODEL}")
    headless = (*route, "--allowed-tools", "run_command", "--output-format", "json")
    start = (*headless, "--record-turn", "--budget", budget, "-p", task)
    trace = source.with_name("context-retry.jsonl")
    if mode == "recover":
        start += ("--trace-file", str(trace), "--trace-context", "--trace-http")
    if mode == "interactive":
        from wairu.repl.session import REPLSession

        async def submit(self, **kwargs):
            await self.process_input(task)

        async def approve(self, label):
            assert label.startswith("Approve run_command?")
            return "yes"

        monkeypatch.setattr(REPLSession, "run", submit)
        monkeypatch.setattr(REPLSession, "_prompt_turn_input", approve)
        result = invoke("run", *route, "--record-turns", "--budget", budget, "--session", "fixture", "--no-tui")
    elif mode == "resume":
        from wairu.sessions.journal import JournalWriter

        if "fork" not in multiprocessing.get_all_start_methods():
            pytest.skip("Requires a forked process interruption fixture")
        context = multiprocessing.get_context("fork")
        retry_saved = context.Event()
        observed = source.with_name("before-interruption.json")
        record = JournalWriter.record

        async def interrupt(self, command, kind, body, **kwargs):
            sequence = await record(self, command, kind, body, **kwargs)
            if kind == "context.retry.prepared":
                observed.write_text(json.dumps({"wire": wire, "accounting": accounting}))
                retry_saved.set()
                await asyncio.Event().wait()
            return sequence

        with monkeypatch.context() as cut:
            cut.setattr(JournalWriter, "record", interrupt)
            process = context.Process(target=invoke, args=start)
            process.start()
            try:
                assert retry_saved.wait(20), f"The first host did not save its retry (exit {process.exitcode})"
            finally:
                if process.is_alive():
                    process.kill()
                process.join(10)
        assert process.exitcode == -9
        before_stop = json.loads(observed.read_text())
        wire.extend(before_stop["wire"])
        accounting.extend(before_stop["accounting"])
        assert len(wire) == 2 and len(accounting) == 1
        [turn] = journal.streams(str(Path.cwd()), "coding")
        result = invoke(*headless, "--resume-turn", turn["id"])
    else:
        result = invoke(*start)
    [turn] = journal.streams(str(Path.cwd()), "coding")
    rows = journal.events(str(Path.cwd()), "coding", turn["id"])
    status = json.loads(invoke("turn", "show", turn["id"]).output)
    balance = json.loads(invoke("budget", "show", budget, "--attempts").output)
    assert source.with_name("checks").read_text() == "once\n"
    assert sum(row["kind"] == "effect.started" for row in rows) == 1
    binding_kind = "turn.opened" if mode == "interactive" else "context.headless_bound"
    [binding] = [row["body"] for row in rows if row["kind"] == binding_kind]
    assert binding["budget_route"]["openrouter_quote"]["endpoint"] == ENDPOINT
    if mode == "output_limit":
        assert result.exit_code == 1 and "budget_unconfirmed" in result.output
        assert len(wire) == 2 and len(accounting) == 1
        assert not status.get("last_context_rejection") and not status.get("context_retry")
        assert [row["state"] for row in balance["attempts"]] == ["settled", "unknown"]
        return
    assert len(wire) == 3 and status["context_retry"]["feedback_calls"] == 1
    rejected, retry = wire[1:]
    assert rejected["provider"] == retry["provider"]
    assert rejected["messages"][-3] == retry["messages"][-3]
    assert rejected["messages"][-2]["tool_call_id"] == retry["messages"][-2]["tool_call_id"] == "verify"
    assert len(retry["messages"][-2]["content"]) < len(rejected["messages"][-2]["content"])
    if mode == "second_rejection":
        assert result.exit_code == 1 and "context_recovery_stopped" in result.output
        assert len(accounting) == 1
        assert [row["state"] for row in balance["attempts"]] == ["settled", "unknown", "unknown"]
    else:
        assert result.exit_code == 0 and "Verifier finished." in result.stdout, result.output
        if mode != "interactive":
            assert json.loads(result.stdout)["response"] == "Verifier finished."
        assert status["closed"] and len(accounting) == 2
        assert [row["state"] for row in balance["attempts"]] == ["settled", "unknown", "settled"]
        if mode == "recover":
            capture = invoke("trace", "show", str(trace))
            assert capture.exit_code == 0, capture.output
            assert json.loads(capture.stdout)["context_retry_bindings"] == [
                {"attempt": 3, "journal_seq": status["context_retry"]["sequence"]},
            ]


@pytest.mark.parametrize("mode", ["immediate", "resume", "restored_hold", "grouped", "second_throttle", "insufficient", "in_band", "quota"])
def test_managed_throttle_recovery_preserves_the_tool_effect_and_hold(coding, router_script, monkeypatch, mode):
    from types import SimpleNamespace

    from wairu.sessions import recorded_throttle

    invoke, start, budget, source, wire, accounting, _ = coding
    config = source.with_name("wairu.toml")
    with config.open("a") as settings:
        settings.write('\n[wairu.resilience]\nbase_delay=0.0\nmax_delay=2.0\n')
    wall_time = recorded_throttle.time.time
    clock = SimpleNamespace(offset=0)
    monkeypatch.setattr(recorded_throttle, "time", SimpleNamespace(time=lambda: wall_time() + clock.offset))
    restart = mode in {"resume", "restored_hold"}
    router_script["headers"] = {"Retry-After": "60" if restart else "1" if mode == "grouped" else "0"}
    dispatched_at = []
    if mode == "immediate":
        start = tuple("jsonl" if arg == "json" else arg for arg in start)
    journal, workspace = default_journal(), str(Path.cwd())
    if mode == "grouped":
        from wairu.sessions.swarm_scheduling import RouteScheduler

        RouteScheduler(journal, workspace).set_capacity("router-account", 2, ["router-fixture", "router-peer"], account=True)
        start = tuple(arg for arg in start if arg not in {"--model", f"router-fixture:{MODEL}"})
    if mode == "insufficient":
        created = invoke("budget", "create", "--usd", "0.0012", "--max-output-tokens", "64")
        assert created.exit_code == 0, created.output
        small_budget = json.loads(created.stdout)["budget_id"]
        start = tuple(small_budget if arg == budget else arg for arg in start)
        budget = small_budget

    def respond(body):
        dispatched_at.append(wall_time())
        if len(wire) == 1:
            arguments = json.dumps({"path": "fixture.py", "edits": [{"old": "answer = 0\n", "new": "answer = 1\n"}]})
            return 200, [({"tool_calls": [{"index": 0, "id": "edit", "type": "function",
                                           "function": {"name": "edit_file", "arguments": arguments}}]}, "tool_calls")]
        assert source.read_text() == "answer = 1\n"
        if len(wire) == 2 or mode == "second_throttle":
            error = {"code": 429, "message": "Controlled rate limit", "metadata": {"limit_source": "upstream_provider_shared_pool"}}
            if mode == "quota":
                error["metadata"]["provider_code"] = "insufficient_quota"
            return (200 if mode == "in_band" else 429), error
        assert len(wire) == 3 and wire[-1] == wire[-2]
        return 200, [({"content": "Edit verified."}, "stop")]

    router_script["respond"] = respond
    started = wall_time()
    trace = source.with_name("throttle-trace.jsonl")
    start += ("--trace-file", str(trace), "--trace-http")
    result = invoke(*start)
    [turn] = journal.streams(workspace, "coding")
    turn_id = turn["id"]
    if restart:
        assert result.exit_code == 1 and "provider_rate_limited" in result.output
        assert len(wire) == 2 and len(accounting) == 1
        pending = json.loads(invoke("turn", "show", turn_id).stdout)["provider_retry"]
        assert pending["pending"] and pending["retry_at_ms"] >= (started + 60) * 1000
        assert "original charge unconfirmed" in invoke("turn", "recovery", turn_id).stdout
        clock.offset += 61
        resume = ("--engine", "lite", "--model", f"router-fixture:{MODEL}", "--allowed-tools", "edit_file",
                  "--output-format", "json", "--resume-turn", turn_id)
        if mode == "restored_hold":
            with journal.transaction(write=True) as db:
                db.execute("UPDATE spend_attempts SET amount='1' WHERE budget=? AND attempt=?", (budget, pending["held_attempt"]))
            refused = invoke(*resume)
            assert refused.exit_code == 1 and "budget_denied" in refused.output
            assert len(wire) == 2
            with journal.transaction(write=True) as db:
                db.execute("UPDATE spend_attempts SET amount=NULL WHERE budget=? AND attempt=?", (budget, pending["held_attempt"]))
        result = invoke(*resume)

    rows = journal.events(workspace, "coding", turn_id)
    balance = json.loads(invoke("budget", "show", budget, "--attempts").stdout)
    assert sum(row["kind"] == "effect.started" for row in rows) == 1
    assert source.read_text() == "answer = 1\n"
    retries = [row for row in rows if row["kind"] == "attempt.throttled_retry"]
    attempts = balance["attempts"]
    holds = attempts[1:] if mode == "second_throttle" else attempts[1:2]
    assert all(row["state"] == "unknown" for row in holds) and balance["held"] == sum(row["ceiling"] for row in holds)
    if mode in {"in_band", "quota"}:
        assert result.exit_code == 1 and "budget_unconfirmed" in result.output
        assert not retries and len(wire) == 2 and len(accounting) == 1
        return
    assert retries, result.output
    [retry] = retries
    assert retry["body"]["held_attempt"] == attempts[1]["id"]
    trace_report = invoke("trace", "show", str(trace))
    assert trace_report.exit_code == 0, trace_report.output
    proof = json.loads(trace_report.stdout)
    [rate_limited, *_] = [row for row in proof["provider_attempts"] if row.get("status_code") == 429]
    assert rate_limited["reservation_id"] == attempts[1]["id"] and rate_limited["chunks"] == 0
    assert "sdk_entered" in rate_limited["phases"] and proof["provider_capture"]["missing_observations"] == 0
    if mode == "second_throttle":
        assert result.exit_code == 1 and "budget_unconfirmed" in result.output
        assert len(wire) == 3 and len(accounting) == 1 and len(attempts) == 3
        return
    if mode == "insufficient":
        assert result.exit_code == 1 and "budget_denied" in result.output
        assert len(wire) == 2 and len(accounting) == 1 and len(attempts) == 2
        return
    assert result.exit_code == 0, result.output
    if mode == "immediate":
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        [scheduled] = [frame for frame in frames if frame["type"] == "model.retry_scheduled"]
        assert scheduled["held_attempt"] == attempts[1]["id"]
        assert frames[-1]["result"]["response"] == "Edit verified."
        portable = trace.with_name("shareable-throttle.jsonl")
        exported = invoke("trace", "export", str(trace), "--output", str(portable))
        assert exported.exit_code == 0, exported.output
        assert attempts[1]["id"] not in portable.read_text()
        [anonymous] = [row for row in json.loads(invoke("trace", "show", str(portable)).stdout)["attempts"]
                       if row["status_code"] == 429]
        assert anonymous["reservation_observed"] and "sdk_entered" in anonymous["phases"]
    else:
        assert json.loads(result.stdout)["response"] == "Edit verified."
    if mode == "grouped":
        assert dispatched_at[2] - dispatched_at[1] >= 1.0
        usage = json.loads(invoke("turn", "usage", turn_id, "--json").stdout)
        assert usage["recorded_route"] == {"provider": "router-fixture", "model": MODEL}
    assert len(wire) == 3 and len(accounting) == 2
    assert [row["state"] for row in attempts] == ["settled", "unknown", "settled"]
