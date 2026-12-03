"""Exercise the recorded Lite tool loop against managed OpenRouter wire receipts."""

import json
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
def coding(tmp_path, monkeypatch):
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
        if path == f"/api/v1/model/{MODEL}":
            return 200, {"data": {"id": MODEL, "canonical_slug": MODEL}}
        if path == f"/api/v1/models/{MODEL}/endpoints":
            return 200, {"data": {"id": MODEL, "endpoints": [{
                "model_id": MODEL, "tag": ENDPOINT, "provider_name": UPSTREAM, "context_length": 32768,
                "max_completion_tokens": 256, "supported_parameters": ["max_tokens", "tools"],
                "pricing": {"prompt": "0.0000000356", "completion": "0.0000000815"},
            }]}}
        if path == "/api/v1/generation":
            generation = request.url.params["id"]
            accounting.append(generation)
            return 200, {"data": {"id": generation, "model": MODEL, "provider_name": UPSTREAM, "cancelled": False,
                                  "native_tokens_prompt": 500, "native_tokens_completion": 32, **billing}}
        assert (request.method, path) == ("POST", "/api/v1/chat/completions")
        body = json.loads(request.content)
        assert body["stream"] is True and body["max_tokens"] == 64
        assert body["provider"]["only"] == [ENDPOINT] and body["provider"]["allow_fallbacks"] is False
        assert body["plugins"] == body["transforms"] == []
        assert all(tool["type"] == "function" for tool in body["tools"])
        wire.append(body)
        head = {"id": f"gen-tool-fixture-{len(wire)}", "model": MODEL, "provider": UPSTREAM,
                "object": "chat.completion.chunk"}

        def chunk(delta, reason=None):
            return {**head, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}

        if len(wire) == 1:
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
        frames.append({**chunk({}, frames[-1]["choices"][0]["finish_reason"]),
                       "usage": {"prompt_tokens": 555, "completion_tokens": 40, "total_tokens": 595}})
        events = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
        return 200, events.encode(), {"Content-Type": "text/event-stream", "X-Generation-Id": head["id"]}

    intercept_requests(monkeypatch, respond)
    runner = CliRunner()

    def invoke(*args):
        return runner.invoke(app, ["--config", str(config), *args])

    created = invoke("budget", "create", "--usd", "0.01", "--max-output-tokens", "64")
    assert created.exit_code == 0, created.output
    budget = json.loads(created.output)["budget_id"]
    start = ("--engine", "lite", "--record-turn", "--budget", budget, "--model", f"router-fixture:{MODEL}",
             "--allowed-tools", "edit_file", "--output-format", "json", "-p", "Change answer to one in fixture.py.")
    return invoke, start, budget, source, wire, accounting, billing


@pytest.mark.parametrize("reject_charge", [False, True])
def test_openrouter_budget_verifies_the_charge_before_the_native_edit(coding, reject_charge):
    invoke, start, budget, source, wire, accounting, billing = coding
    if reject_charge:
        billing["is_byok"] = True
    result = invoke(*start)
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
    assert sum(row["kind"] == "effect.started" for row in rows) == 1
    usage = invoke("turn", "usage", turn["id"], "--json")
    assert usage.exit_code == 0, usage.output
    assert [row["fields"]["reported_cost_usd"] for row in json.loads(usage.output)["steps"]] == [0.0000003564] * 2
    reopened = invoke("--resume-turn", turn["id"], "--output-format", "json")
    assert reopened.exit_code == 0, reopened.output
    assert json.loads(reopened.output)["response"] == "Updated the file." and len(wire) == len(accounting) == 2


def test_saved_openrouter_tool_proposal_requires_the_original_settlement_on_resume(coding, monkeypatch):
    from wairu.sessions.coding_receipts import UnsettledTurn
    from wairu.sessions.tool_dispatch import ToolDispatcher

    invoke, start, budget, source, wire, accounting, _ = coding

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
    rows = journal.events(workspace, "coding", turn["id"])
    assert sum(row["kind"] == "attempt.reconciled" for row in rows) == 1
    assert sum(row["kind"] == "effect.started" for row in rows) == 1


@pytest.mark.parametrize("alter_charge", [False, True])
def test_interactive_openrouter_edit_confirms_settlement_at_approval(coding, monkeypatch, alter_charge):
    from wairu.repl.session import REPLSession

    invoke, _, budget, source, wire, accounting, _ = coding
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
                    "--session", "fixture", "--no-tui")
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
