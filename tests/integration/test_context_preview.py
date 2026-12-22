"""Inspect a draft through AVUI alongside real saved native feedback."""

import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from threading import Lock

import pytest


@pytest.fixture
def capped_context(tmp_path):
    from benchmarks import replacement as fixture

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            raise AssertionError("An opening context refusal must precede provider dispatch")

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            '[llmcore]\n', '[llmcore]\nprovider_warm_up_enabled=false\n',
        ).replace(
            '[providers.deepseek]', '[providers.deepseek]\ntype="vllm"\ntransport="httpx"\nfallback_context_length=8192',
        ).replace('thinking="disabled"\n', '') + 'max_output_tokens=3600\nmax_tool_rounds=0\n')
        yield env, profile, checkout, script, f"deepseek:{fixture.MODEL}"
        assert not script.requests and not script.failures


def test_capped_headless_preview_and_send_reserve_the_same_input_window(capped_context):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    env, profile, checkout, script, route = capped_context
    entry = Path(sys.executable).with_name("wairu.exe" if os.name == "nt" else "wairu")
    common = ["--config", str(profile), "--engine", "lite", "--record-turn", "--model", route,
              "--output-format", "json"]
    draft = "Summarize this draft." + " sample" * 3_600

    def run(*args, expected=0):
        code, expired, stdout, stderr = fixture.invoke(entry, [*common, *args], env, checkout, 45)
        assert (code, expired) == (expected, False), (stdout[:1500], stderr, script.failures)
        return json.loads(stdout)

    original = profile.read_text()
    profile.write_text(original + "reserve_output_context=false\n")
    control = run("--preview-context", "-p", draft)
    assert control["status"] == "ready" and control["context"]["remaining_input_tokens"] > 0
    assert control["context"]["reserved_response_tokens"] < 3600
    profile.write_text(original)

    ready = run("--preview-context", "-p", "Summarize the draft.")
    assert ready["context"]["max_context_length"] == 8192
    assert ready["response_token_reserve"] == ready["context"]["reserved_response_tokens"] == 3600
    preview = run("--preview-context", "-p", draft, expected=1)
    assert preview["status"] == "context_overflow" and preview["response_token_reserve"] == 3600
    assert 0 < preview["available_input_tokens"] <= 8192 - 3600 < preview["required_input_tokens"]

    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    assert not journal.path.exists() or journal.streams(str(checkout), "coding") == []
    result = run("-p", draft, expected=1)
    assert result["state"] == "context_request_overflow"
    events = journal.events(str(checkout), "coding", result["turn_id"])
    opening = events[0]["body"]
    assert opening["response_token_reserve"] == opening["max_output_tokens"] == 3600
    [refusal] = [row["body"] for row in events if row["kind"] == "attempt.not_sent"]
    assert refusal["available_input_tokens"] == preview["available_input_tokens"]
    assert refusal["required_input_tokens"] > refusal["available_input_tokens"]


@pytest.mark.skipif(os.name == "nt", reason="Uses a Linux terminal fixture")
@pytest.mark.parametrize("launcher", ["wairu", "wairu-next"])
def test_terminal_context_refuses_a_capped_turn_before_sending(capped_context, tmp_path, monkeypatch, launcher):
    from wairu.sessions.journal import SessionJournal

    if launcher == "wairu-next":
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    env, profile, checkout, _, route = capped_context
    profile.write_text(profile.read_text().replace('max_output_tokens=3600', 'max_output_tokens=8192'))
    entry = Path(sys.executable).with_name(launcher)
    launch = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--record-turns",
              "--session", "output-reserve", "--model", route]
    ready = b"Enter sends" if launcher == "wairu-next" else b"wairu [output-reserve]>"
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    with Peer(launch, {**env, "TERM": "xterm-256color"}, checkout, 50,
              tmp_path / "terminal.log", dimensions=(24, 80)) as peer:
        peer.terminal(ready)
        peer.send(b"/context Summarize this draft.\r")
        peer.terminal(b"Required input needs")
        peer.terminal(b"8,192 tokens")
        assert not journal.path.exists() or journal.streams(str(checkout), "coding") == []
        peer.send(b"Summarize this draft.\r")
        peer.terminal(b"required input", b"context_request_overflow", b"available")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=15) == 0
    [turn] = journal.streams(str(checkout), "coding")
    events = journal.events(str(checkout), "coding", turn["id"])
    assert events[0]["body"]["response_token_reserve"] == events[0]["body"]["max_output_tokens"] == 8192
    [refusal] = [row["body"] for row in events if row["kind"] == "attempt.not_sent"]
    assert refusal["available_input_tokens"] == 0 and refusal["required_input_tokens"] > 0


@pytest.mark.skipif(os.name == "nt", reason="Uses a Linux terminal fixture")
def test_classic_edit_resumes_in_next_with_the_admitted_response_reserve(tmp_path, monkeypatch):
    from benchmarks import replacement as fixture
    from tests.integration.test_process_jobs import until
    from wairu.sessions.journal import SessionJournal

    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    target = checkout / "value.txt"
    target.write_text("before\n")

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert body["max_tokens"] == 1200
            if fixture.native_feedback(body["messages"], "pinned-edit"):
                assert target.read_text() == "after\n"
                return "The saved edit was applied."
            return "pinned-edit", "patch_file", {"path": "value.txt", "old_string": "before", "new_string": "after"}

    with fixture.serve(script := Script()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        profile = Path(flags[1])
        original = profile.read_text() + "max_output_tokens=1200\n[context_management]\nreserved_response_tokens=1400\n"
        profile.write_text(original)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        classic = Path(sys.executable).with_name("wairu")
        command = [*flags[:2], "run", "--engine", "lite"]
        with Peer([str(classic), *command, "--record-turns", "--session", "reserve-handoff"], env, checkout, 55,
                  tmp_path / "classic.log", dimensions=(24, 80)) as peer:
            peer.terminal(b"wairu [reserve-handoff]>")
            peer.send(b"Replace before with after in value.txt.\r")
            peer.terminal(b"Approve patch_file?")
            [turn] = journal.streams(str(checkout), "coding")
            assert len(script.requests) == 1 and target.read_text() == "before\n"
            peer.kill()
        profile.write_text(original.replace("max_output_tokens=1200", "max_output_tokens=800\nreserve_output_context=false")
                           .replace("reserved_response_tokens=1400", "reserved_response_tokens=2600"))
        with Peer([str(classic.with_name("wairu-next")), *command, "--resume-turn", turn["id"]], env, checkout, 55,
                  tmp_path / "next.log", dimensions=(24, 80)) as peer:
            peer.terminal(b"/allow 1")
            peer.send(b"/allow 1\r")
            peer.terminal(b"The saved edit was applied.")
            until(lambda: any(row["kind"] == "turn.closed" for row in journal.events(str(checkout), "coding", turn["id"])))
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

    events = journal.events(str(checkout), "coding", turn["id"])
    assert events[0]["body"]["response_token_reserve"] == 1400
    reply_reserves = [row["body"]["context_observation"]["reserved_response_tokens"]
                      for row in events if row["kind"] == "attempt.settled"]
    assert reply_reserves == [1400, 1400]
    assert sum(row["kind"] == "tool.result" for row in events) == 1
    assert len(script.requests) == 2 and not script.failures and target.read_text() == "after\n"


def test_direct_guarded_preview_uses_the_configured_tariff_window(tmp_path, monkeypatch):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    instance, model = "preview-kimi", "kimi-k2.6"
    cards = tmp_path / "cards"
    cards.mkdir()
    (cards / "preview-kimi.json").write_text(json.dumps({
        "provider": instance, "model_id": model, "model_type": "chat",
        "context": {"max_input_tokens": 4096, "max_output_tokens": 96},
        "pricing": {"per_million_tokens": {"input": 1, "output": 2}},
    }))

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.send = False

        def answer(self, body):
            assert self.send, "Local guarded preview sent a model request"
            return "The configured tariff was used."

    script = Script()
    entry = Path(sys.executable).with_name("wairu.exe" if os.name == "nt" else "wairu")
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write(f"\n[providers.{instance}]\ntype=\"kimi\"\nbase_url=\"{endpoint}/v1\"\n"
                         f"api_key=\"{fixture.KEY}\"\ndefault_model=\"{model}\"\nresponses_api=\"never\"\n"
                         f"[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n")
        profile.write_text(profile.read_text().replace("[wairu.protocol]\n", "[wairu.protocol]\ntool_schema_budget=3072\n"))

        def run(*args, expected=0):
            code, expired, stdout, stderr = fixture.invoke(entry, [*flags[:2], *args], env, workspace, 65)
            assert code == expected and not expired, (stdout, stderr, script.failures)
            return json.loads(stdout)

        budget = run("budget", "create", "--usd", "1", "--max-output-tokens", "40")["budget_id"]
        original = run("budget", "show", budget, "--attempts")
        common = ["--engine", "lite", "--record-turn", "--model", f"{instance}:{model}", "--budget", budget,
                  "--max-tool-rounds", "0", "--output-format", "json"]
        oversized = " record" * 4800
        pressured = run(*common, "--preview-context", "-p", oversized, expected=1)
        assert pressured["status"] == "context_overflow"
        assert pressured["required_input_tokens"] > pressured["available_input_tokens"]
        assert pressured["available_input_tokens"] < 4096 and oversized not in json.dumps(pressured)
        draft = "Confirm the selected model can use the recorded budget."
        report = run(*common, "--preview-context", "-p", draft)
        assert report["context"]["max_context_length"] == 4096
        assert report["context"]["configured_instance"] == instance and report["tools"] == []
        assert report["guarded_limits"] == {
            "input_limit": 4096, "output_limit": 40, "ceiling_nusd": 4_176_000, "fits_available_funds": True,
        }
        assert draft not in json.dumps(report)
        assert run("turn", "list") == [] and run("budget", "show", budget, "--attempts") == original
        assert script.requests == [] and not script.failures

        if os.name != "nt":
            monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
            from replacement_interactive import Peer

            command = [str(entry), *flags[:2], "run", "--engine", "lite", "--record-turns", "--tui-backend", "avui",
                       "--budget", budget, "--model", f"{instance}:{model}", "--session", "direct-tariff-preview"]
            with Peer(command, {**env, "TERM": "xterm-256color"}, workspace, 65, tmp_path / "terminal.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(f"/context {draft}\r".encode())
                peer.terminal(b"Guarded window 4,096 tokens")
                peer.terminal(b"output cap 40 tokens")
                peer.terminal(b"Window 4,096 tokens")
                peer.send(("\x1b[200~/context" + " record" * 2600 + "\x1b[201~\r").encode())
                peer.terminal(b"Guarded window 4,096 tokens")
                peer.terminal(b"Required input needs")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=15) == 0
            assert script.requests == [] and not script.failures
            assert run("turn", "list") == []

        refused = run(*common, "-p", oversized, expected=1)
        assert refused["state"] == "context_request_overflow"
        assert script.requests == [] and not script.failures
        assert run("budget", "show", budget, "--attempts") == original

        trace = tmp_path / "direct.jsonl"
        script.send = True
        result = run(*common, "--trace-draft", "--trace-file", str(trace), "-p", draft)
        assert result["response"] == "The configured tariff was used."
        [request] = script.requests
        assert request["body"]["model"] == model and request["body"]["max_completion_tokens"] == 40
        [charge] = run("budget", "show", budget, "--attempts")["attempts"]
        assert charge["state"] == "settled" and charge["quote"]["input_limit"] == 4096
        assert charge["quote"]["configured_instance"] == instance
        [attempt] = run("trace", "context", str(trace))["attempts"]
        assert attempt["input"]["estimated_budget"]["max_tokens_for_model"] == 4096
        assert attempt["draft_context"]["estimate_delta"]["max_tokens_for_model"] == 0


def test_installed_headless_preview_matches_opening_tool_set_without_starting_a_turn(tmp_path):
    from benchmarks import replacement as fixture

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "AGENTS.md").write_text("User requires the scoped release check.")
    (workspace / "proof.txt").write_text("verified\n")
    draft = "Verify the checked-out project."
    check = "test -f proof.txt"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.send = False

        def answer(self, body):
            assert self.send, "Preview sent a provider request"
            if fixture.native_feedback(body["messages"], "verified"):
                return "Verification passed."
            return "verified", "run_command", {"command": check}

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            'default_provider="deepseek"', 'default_provider="openrouter"',
        ).replace('[providers.deepseek]', '[providers.openrouter]').replace(
            '[wairu.protocol]\n', '[wairu.protocol]\ntool_schema_budget=10\n',
        ) +
            '\n[wairu.hooks]\nsession_start="touch session-started"\n')
        common = [*flags[:2], "--output-format", "jsonl", "--engine", "lite", "--record-turn",
                  "--tool-schema-budget", "3072",
                  "--model", f"openrouter:{fixture.MODEL}", "--swarm", "--allowed-tools", "run_command,agent_swarm,edit_file,patch_files",
                  "--require-check", check, "-p", draft]

        def run(*flags):
            code, expired, stdout, stderr = fixture.invoke(entry, [*common, *flags], env, workspace, 40)
            assert code == 0 and not expired, (stdout, stderr, script.failures)
            return [json.loads(line) for line in stdout.splitlines()]

        start, end = run("--preview-context")
        assert start["mode"] == "preview" and end["type"] == "result" and "turn_id" not in end
        preview = end["result"]
        assert preview["status"] == "ready" and preview["schema"] == "wairu.context.preview.v1"
        assert preview["context"]["provider"] == "openrouter"
        assert preview["context"]["model"] == fixture.MODEL
        assert preview["context"]["tool_schema_tokens"] > 0
        assert {"agent_swarm", "find_tools", "edit_file", "patch_files"} <= set(preview["tools"])
        assert not {"patch_file", "web_search"} & set(preview["tools"])
        assert "message_excerpts" not in preview["context"] and draft not in json.dumps(preview)
        _, opt_in = run("--preview-context", "--context-text")
        excerpts = "\n".join(opt_in["result"]["context"]["message_excerpts"])
        assert draft in excerpts and "User requires the scoped release check." in excerpts and check in excerpts
        assert not script.requests and not script.failures
        assert not (workspace / "session-started").exists()
        assert not (Path(env["HOME"]) / ".local/share/wairu/journal/sessions.sqlite3").exists()
        assert not list((tmp_path / "sessions").glob("*.json"))

        script.send = True
        trace = tmp_path / "opening.jsonl"
        frames = run("--trace-draft", "--trace-file", str(trace))
        assert frames[-1]["result"]["required_check"]["status"] == "passed"
        assert (workspace / "session-started").is_file()
        assert len(script.requests) == 2 and not script.failures
        system = script.requests[0]["body"]["messages"][0]["content"]
        assert "Use the tools declared on the current request" in system
        assert "Start source inspection with the dedicated tools when declared" in system
        assert "`grep` to find text with surrounding lines" in system
        assert "a trailing command can hide the build or test exit" in system
        assert "Use it as a standalone command so the recorded exit belongs to the verifier" in system
        assert "Available Tools" not in system and "web_search" not in system
        wire_tools = {row["function"]["name"]: row["function"] for row in script.requests[0]["body"]["tools"]}
        assert preview["tools"] == list(wire_tools)
        assert "starts inside the active workspace" in wire_tools["run_command"]["description"]
        items = wire_tools["edit_file"]["parameters"]["properties"]["edits"]["items"]
        assert set(items["properties"]) == set(items["required"]) == {"old", "new"}
        patch_items = wire_tools["patch_files"]["parameters"]["properties"]["files"]["items"]
        assert "line_edits" in patch_items["properties"]
        from wairu.sessions.trace import inspect_trace
        from wairu.sessions.trace_context import context_progression

        opening, followup = context_progression(inspect_trace(trace, include_context=True))["attempts"]
        comparison = opening["draft_context"]
        assert comparison["status"] == "compared" and "changed" not in comparison["block_changes"]["messages"]
        assert comparison["counts"]["tools"]["draft"] == comparison["counts"]["tools"]["observed"] == len(wire_tools)
        assert comparison["block_changes"]["tools"] == {}
        assert "draft_context" not in followup


def test_installed_headless_tasks_survive_process_loss_after_publication(tmp_path):
    import subprocess

    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    task = {"id": "verify", "content": "Verify the result", "status": "in_progress"}
    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

original = CodingReceipts.add
async def exit_after_publication(self, kind, *args, **kwargs):
    await original(self, kind, *args, **kwargs)
    if kind == 'tool.result' and kwargs.get('result', {}).get('tool_name') == 'todo_write':
        os._exit(74)

CodingReceipts.add = exit_after_publication
main()
"""

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            definitions = {item["function"]["name"]: item["function"] for item in body["tools"]}
            assert "expected_at" in definitions["todo_write"]["parameters"]["required"]
            messages = body["messages"]
            if feedback := fixture.native_feedback(messages, "read-tasks"):
                snapshot = json.loads(feedback[-1][1])
                assert snapshot["at"] == 1 and snapshot["todos"] == [task]
                return "Recovered the durable task."
            if feedback := fixture.native_feedback(messages, "write-tasks"):
                snapshot = json.loads(feedback[-1][1])
                assert snapshot["at"] == 1 and snapshot["todos"] == [task]
                return "read-tasks", "todo_read", {}
            return "write-tasks", "todo_write", {"expected_at": 0, "todos": [task]}

    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        common = [*flags[:2], "--output-format", "json", "--engine", "lite"]

        def run(command, *, cwd=workspace, code=0):
            result = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True, timeout=35)
            assert result.returncode == code, (result.stderr, script.failures)
            return json.loads(result.stdout) if result.stdout else None

        run([sys.executable, "-B", "-c", crash, *common, "--record-turn", "-p", "Track one task."], code=74)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(workspace), "coding")
        assert len(script.requests) == 1 and not script.failures
        inspect_tasks = [str(entry), "todos", "--turn", turn["id"]]
        snapshot = run(inspect_tasks)
        assert snapshot["at"] == 1 and snapshot["todos"] == [task]
        assert snapshot["source"] == {"turn": turn["id"], "step": 0, "call_id": "write-tasks"}
        usage = run([str(entry), "turn", "usage", turn["id"], "--json"])
        assert usage["task_list"] == {"revision": 1, "count": 1, "statuses": {"in_progress": 1}}
        assert task["content"] not in json.dumps(usage)
        assert run([str(entry), "todos", "--session", turn["id"]])["todos"] == []
        missing = subprocess.run(inspect_tasks, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=35)
        assert missing.returncode != 0 and task["content"] not in missing.stdout + missing.stderr

        resumed = run([str(entry), *common, "--resume-turn", turn["id"]])
        assert resumed["response"] == "Recovered the durable task."
        assert run(inspect_tasks) == snapshot
        assert len(script.requests) == 3 and not script.failures


def test_pool_context_preview_is_free_and_tracked_send_compares_each_reached_route(tmp_path, monkeypatch):
    import inspect

    for package in ("avui", "openai"):
        pytest.importorskip(package)
    from llmcore.api import LLMCore

    if getattr(LLMCore, "supports_guarded_chat_pools", False) is not True:
        pytest.skip("requires llmcore guarded pools")
    quoted_preparation = "guarded_input_limit" in inspect.signature(LLMCore.preview_context_for_chat).parameters
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "WAIRU.md").write_text("Keep the complete draft and current workspace guidance.")
    draft = "Scoped preview input for two routes."

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.dispatch = False

        def answer(self, request):
            if not self.dispatch:
                raise AssertionError("A local draft context preview sent a provider request")
            if fixture.TITLE in json.dumps(request["messages"]) and not request.get("tools"):
                return "Tracked pool fixture"
            if request["model"] == fixture.MODEL:
                return fixture.HttpFailure(429, {"message": "Fixture rate limit", "code": "rate_limit"}, headers={"Retry-After": "1"})
            return "The fallback received the tracked draft."

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as config:
            config.write(f'\n[wairu.project]\nscoped_instructions=true\n'
                         f'[providers.preview-kimi]\ntype="kimi"\nbase_url="{endpoint}/v1"\n'
                         f'api_key="{fixture.KEY}"\ndefault_model="moonshot-v1-8k"\n')
            config.write('\n[routing]\nenabled=true\n[routing.pools.review]\nstrategy="priority"\n'
                         f'targets=["deepseek:{fixture.MODEL}","kimi:moonshot-v1-8k#preview-kimi"]\n')
        entry = Path(sys.executable).with_name("wairu")
        common = ["--config", str(profile)]

        def cli(*args):
            status, timed_out, stdout, stderr = fixture.invoke(entry, [*common, *args], env, workspace, 35)
            assert status == 0 and not timed_out, stderr.decode()
            return json.loads(stdout)

        budget = cli("budget", "create", "--usd", "0.000000001", "--max-output-tokens", "25")["budget_id"]
        quote = cli("budget", "quote", budget, "pool:review")
        members = quote["members"]
        assert [row["instance"] for row in members] == ["deepseek", "preview-kimi"]
        assert not any(row["fits_available_funds"] for row in members)
        before = cli("budget", "show", budget, "--attempts")
        preview = cli("--output-format", "json", "--engine", "lite", "--preview-context", "--record-turn",
                      "--budget", budget, "--pool", "review", "-p", draft)
        assert preview["pool"] == "review" and preview["budget"]["available_nusd"] == 1
        assert [row["route"].split(":", 1)[0] for row in preview["candidates"]] == ["deepseek", "preview-kimi"]
        assert [row["guarded_limits"]["input_limit"] for row in preview["candidates"]] == [
            row["quote"]["input_limit"] for row in members
        ]
        assert all(row["context"]["final_token_count"] > 0 for row in preview["candidates"])
        expected_basis = "guarded_input_limit" if quoted_preparation else "adapter_local_limit"
        assert {row["preparation_basis"] for row in preview["candidates"]} == {expected_basis}
        if quoted_preparation:
            assert all(
                row["context"]["max_context_length"] == row["guarded_limits"]["input_limit"]
                for row in preview["candidates"]
            )
            oversized = " record" * 10000
            pressured = cli("--output-format", "json", "--engine", "lite", "--preview-context", "--record-turn",
                            "--budget", budget, "--pool", "review", "-p", oversized)
            primary, small = pressured["candidates"]
            assert primary["context"]["final_token_count"] >= 10000
            overflow = small["context_overflow"]
            assert overflow["required_input_tokens"] > overflow["available_input_tokens"]
            assert "context" not in small and "Required input needs" in small["unavailable"]
            assert oversized not in json.dumps(pressured)
        assert not script.requests
        command = [str(entry), *common, "run", "--engine", "lite", "--record-turns", "--tui-backend", "avui",
                   "--budget", budget, "--pool", "review", "--session", "pool-preview"]
        with Peer(command, env, workspace, 60, tmp_path / "pool-terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/context {draft}\r".encode())
            peer.terminal(b"Draft context", b"guarded pool review")
            peer.terminal(f"deepseek/{fixture.MODEL}".encode())
            first_window = members[0]["quote"]["input_limit"]
            peer.terminal(f"Guarded window {first_window:,} tokens".encode())
            peer.terminal(b"insufficient available funds")
            peer.terminal(b"preview-kimi/moonshot-v1-8k (kimi adapter)")
            second_window = members[1]["quote"]["input_limit"]
            peer.terminal(f"Guarded window {second_window:,} tokens".encode())
            peer.terminal(b"insufficient available funds")
            if quoted_preparation:
                peer.terminal(b"Local preparation uses the quoted input limit.")
            else:
                peer.terminal(b"The local window differs")
            peer.terminal(b"read_file_lines")
            peer.send(f"/context --text {draft}\r".encode())
            peer.terminal(b"Prepared message excerpts")
            peer.terminal(draft.encode())
            peer.send(f"/context --route preview-kimi:moonshot-v1-8k {draft}\r".encode())
            peer.terminal(b"Alternate route")
            peer.terminal(b"preview-kimi:moonshot-v1-8k")
            peer.terminal(b"Guarded input limits and prices are evaluated at send time")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0

        journal = tmp_path / "home/.local/share/wairu/journal/sessions.sqlite3"
        with sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True) as db:
            assert db.execute("SELECT count(*) FROM streams").fetchone() == (0,)
        assert cli("budget", "show", budget, "--attempts") == before
        assert not (tmp_path / "sessions/pool-preview.json").exists()
        assert not script.requests and not script.failures
        if not quoted_preparation:
            return

        funded = cli("budget", "create", "--usd", "2", "--max-output-tokens", "25")["budget_id"]
        command = [str(entry), *common, "run", "--engine", "lite", "--record-turns", "--tui-backend", "avui",
                   "--budget", funded, "--pool", "review", "--session", "pool-tracked"]
        with Peer(command, env, workspace, 60, tmp_path / "tracked-terminal.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/context --track {draft}\r".encode())
            peer.terminal(b"Draft tracked for the next matching prompt")
            assert not script.requests
            script.dispatch = True
            peer.send(f"{draft}\r".encode())
            peer.terminal(b"The fallback received the tracked draft.")
            peer.terminal(b"turn 1")
            peer.send(b"/trace context latest\r")
            peer.terminal("Tracked draft → adapter input".encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        trace, = (journal.parent / "traces").glob("*.jsonl")
        report = cli("trace", "context", str(trace))
        assert report["draft_context_tracked"]
        assert [row["configured_instance"] for row in report["attempts"]] == ["deepseek", "preview-kimi"]
        for row, member in zip(report["attempts"], members, strict=True):
            assert row["draft_context"]["status"] == "compared"
            assert row["draft_context"]["estimate_delta"]["max_tokens_for_model"] == 0
            assert row["input"]["estimated_budget"]["max_tokens_for_model"] == member["quote"]["input_limit"]
        assert draft not in trace.read_text() and not script.failures

        headless = tmp_path / "pool-headless.jsonl"
        cli("--output-format", "json", "--engine", "lite", "--trace-draft", "--trace-file", str(headless),
            "--budget", funded, "--pool", "review", "-p", draft)
        report = cli("trace", "context", str(headless))
        assert report["draft_context_tracked"]
        assert [row["configured_instance"] for row in report["attempts"]] == ["deepseek", "preview-kimi"]
        for row in report["attempts"]:
            assert row["draft_context"]["status"] == "compared"
            assert row["draft_context"]["estimate_delta"]["max_tokens_for_model"] == 0
        assert draft not in headless.read_text() and not script.failures

        exact = tmp_path / "exact-headless.jsonl"
        cli("--output-format", "json", "--engine", "lite", "--trace-draft", "--trace-file", str(exact),
            "--budget", funded, "--model", "preview-kimi:moonshot-v1-8k", "-p", draft)
        [attempt] = cli("trace", "context", str(exact))["attempts"]
        assert attempt["configured_instance"] == "preview-kimi"
        assert attempt["draft_context"]["estimate_delta"]["max_tokens_for_model"] == 0


@pytest.mark.parametrize("schema_budget", [0, 3072, 1000], ids=["regular", "bounded", "custom-initial-tools"])
def test_context_preview_in_avui_does_not_send_or_start_a_cold_tool_source(tmp_path, monkeypatch, schema_budget):
    for package in ("avui", "openai", "mcp"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu
    from wairu.sessions.saved_text_reads import COMPACT_FILE_FEEDBACK_POLICY

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "WAIRU.md").write_text("Workspace guidance for the preview fixture.")
    evidence = "Unique evidence from the native tool response."
    custom_eager = schema_budget == 1000
    offload_file = not schema_budget
    reader = "read_file" if offload_file else "read_file_lines"
    (workspace / "evidence.txt").write_text(evidence + "\n" + ("omitted middle\n" * 600 if offload_file else ""))
    first, draft = "Read the fixture file.", "Follow up using that file."
    settled, continued = "The first read is settled.", "The follow-up is settled."
    server = Path(__file__).resolve().parents[1] / "fixtures" / "mcp_catalog_server.py"
    calls = tmp_path / "catalog.jsonl"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, request):
            messages = request["messages"]
            history = json.dumps(messages)
            if fixture.TITLE in history and not request.get("tools"):
                return "Context preview fixture"
            catalog = {tool["function"]["name"]: tool["function"] for tool in request["tools"]}
            names = set(catalog)
            assert {"read_file_lines", "find_tools"} <= names and "demo__record_message" not in names
            assert ("names" in catalog["find_tools"]["parameters"]["properties"]) is custom_eager
            if custom_eager:
                assert names == {"read_file_lines", "find_tools"}
            assert ("web_search" in names) == (schema_budget == 0)
            feedback = fixture.native_feedback(messages, "context-read")
            assert ("read_saved_text" in names) == (offload_file and bool(feedback) and draft not in messages[-1]["content"])
            assert "Use the tools declared on the current request" in messages[0]["content"]
            assert "`read_file_lines` to read a numbered range or the end of a file" in messages[0]["content"]
            assert "Available Tools" not in messages[0]["content"] and "web_search" not in messages[0]["content"]
            assert "Workspace guidance for the preview fixture." in messages[-1]["content"]
            if draft in messages[-1]["content"]:
                assert settled in history and evidence in feedback[-1][1]
                return continued
            if feedback:
                assert feedback[0] == ("call", reader) and evidence in feedback[-1][1]
                if offload_file:
                    assert "saved_text" in json.loads(feedback[-1][1]) and len(feedback[-1][1].encode()) < 1000
                return settled
            assert first in messages[-1]["content"]
            args = {"path": "evidence.txt"}
            if not offload_file:
                args.update(offset=1, limit=1)
            return "context-read", reader, args

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as config:
            if schema_budget:
                config.write("tool_schema_budget=10\n")
            if custom_eager:
                config.write('tool_schema_eager=["read_file_lines"]\ntool_search_exact_names=true\n')
            if offload_file:
                config.write("offload_file_feedback=true\n")
            config.write('\n[wairu.compaction]\nauto="literal"\n')
            config.write('\n[wairu.project]\nscoped_instructions = true\n[wairu.mcp.servers.demo]\ndeferred = true\n')
            config.write(f'command = {json.dumps(sys.executable)}\n')
            config.write(f'args = {json.dumps([str(server), str(calls), "disconnect"])}\n')
            config.write(f'\n[providers.preview-local]\ntype="vllm"\nbase_url="{endpoint}/v1"\n'
                         'default_model="team/default"\nfallback_context_length=32768\n')
            config.write(f'\n[providers.preview-small]\ntype="vllm"\nbase_url="{endpoint}/v1"\n'
                         'default_model="team/default"\nfallback_context_length=16384\n')
        entry = Path(sys.executable).with_name("wairu")
        command = [str(entry), "--config", str(profile), "run", "--engine", "lite", "--record-turns",
                   "--tui-backend", "avui", "--provider", "deepseek", "--model", fixture.MODEL, "--session", "context",
                   "--tool-schema-budget", "0"]
        session = tmp_path / "sessions" / "context.json"
        journal = tmp_path / "home/.local/share/wairu/journal/sessions.sqlite3"
        with Peer(command, env, workspace, 65, tmp_path / "terminal.log") as peer:
            peer.terminal(b"Enter sends")
            count = len(script.requests)
            peer.send(b"/tools schema-budget\r")
            peer.terminal("Tool schema budget per new Lite turn · off".encode())
            if schema_budget:
                peer.send(f"/tools schema-budget {schema_budget}\r".encode())
                peer.terminal(f"Tool schema budget per new Lite turn · {schema_budget} estimated tokens".encode())
            peer.send(b"/context\r")
            peer.terminal(b"No context from a completed interaction")
            peer.send(f"/context {first}\r".encode())
            peer.terminal(b"Tool source mcp:demo has no current local catalog")
            peer.terminal(b"no settled history to compact")
            assert len(script.requests) == count
            assert not calls.with_suffix(".pid").exists() and not session.exists() and not journal.exists()

            peer.send(first.encode() + b"\r")
            peer.terminal(settled.encode())
            peer.terminal(b"turn 1")
            assert calls.with_suffix(".pid").exists()
            before = session.read_bytes()
            count = len(script.requests)
            peer.send(f"/context {draft}\r".encode())
            peer.terminal(b"find_tools")
            peer.terminal(b"below watermark")
            peer.send(f"/context --route preview-local:team/draft {draft}\r".encode())
            peer.terminal(b"Alternate route")
            peer.terminal(b"preview-local:team/draft")
            peer.terminal(b"Window 32,768 tokens")
            peer.terminal(b"Your chat route stays the same")
            peer.send(f"/context --route preview-local:team/draft --route preview-small:team/draft -- {draft}\r".encode())
            peer.terminal(b"Compare draft context")
            peer.terminal(b"preview-small:team/draft")
            peer.terminal(b"Local ")
            peer.terminal(b"Window 16,384")
            peer.terminal(b"Prepared messages vs reference")
            peer.send(f"/context --route preview-local:team/draft --route preview-local/team/draft {draft}\r".encode())
            peer.terminal(b"Duplicate context route preview-local:team/draft")
            peer.send(f"/context --text {draft}\r".encode())
            peer.terminal(b"Unique evidence")
            peer.terminal(draft.encode())
            assert len(script.requests) == count and session.read_bytes() == before

            peer.send(b"/context\r")
            peer.terminal(b"Interaction usage")
            peer.send(b"/context --track An unrelated draft.\r")
            peer.terminal(b"Draft tracked for the next matching prompt")
            peer.send(draft.encode() + b"\x1b[17~")  # F6
            peer.terminal(b"Filter providers")
            peer.send(b"preview-local\r")
            peer.terminal(b"team/default")
            peer.send(b"=team/draft\r")
            peer.terminal(b"Choose effort")
            peer.terminal(b"Preview draft context")
            peer.send(b"\x1b[B\r")
            peer.terminal(b"Window 32,768")
            peer.terminal(b"tokens left")
            peer.send(b"\x1b")
            peer.terminal(b"Draft kept")
            assert len(script.requests) == count and session.read_bytes() == before
            peer.send(b"\r")
            peer.terminal(b"Tracked draft cleared because the prompt or conversation changed.")
            peer.terminal(continued.encode())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        with sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True) as db:
            assert db.execute("SELECT count(*) FROM events WHERE kind='turn.closed'").fetchone() == (2,)
            openings = db.execute("SELECT body FROM events WHERE kind='turn.opened'").fetchall()
            assert [json.loads(body).get("tool_schema_budget", 0) for (body,) in openings] == [schema_budget] * 2
            if custom_eager:
                assert [json.loads(body)["tool_schema_eager"] for (body,) in openings] == [["read_file_lines"]] * 2
                assert all(json.loads(body)["tool_search_exact_names"] is True for (body,) in openings)
            expected_policy = COMPACT_FILE_FEEDBACK_POLICY if offload_file else False
            assert [json.loads(body).get("offload_file_feedback", False) for (body,) in openings] == [expected_policy] * 2
            assert db.execute("SELECT count(*) FROM events WHERE kind='feedback.offloaded'").fetchone() == (int(offload_file),)
        assert not (journal.parent / "traces").exists()
        assert not calls.exists() and not script.failures


@pytest.mark.parametrize(("historic_terminal", "custom_eager", "exact_batch"), [
    pytest.param(False, False, False, id="current-catalog"),
    pytest.param(True, False, False, id="before-terminal-tools"),
    pytest.param(False, True, False, id="custom-initial-tools"),
    pytest.param(False, True, True, id="exact-name-batch"),
])
def test_tool_schema_budget_defers_native_tools_and_restores_their_selection(tmp_path, monkeypatch, historic_terminal,
                                                                         custom_eager, exact_batch):
    if historic_terminal and os.name != "posix":
        pytest.skip("The native terminal catalog requires POSIX")
    pytest.importorskip("openai")
    from llmcore.context.budgeting import estimate_tool_schema_tokens
    from llmcore.tokens import EstimateCounter

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    import wairu

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    evidence = "Unique text from a real file read."
    (workspace / "evidence.txt").write_text(evidence + "\n")
    budget = 1000 if custom_eager else 3072
    selected = ["read_file", "glob"] if exact_batch else ["read_file"]

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.sizes = {"full": [], "compact": []}
            self.mode = "full"

        def answer(self, request):
            messages, tools = request["messages"], request.get("tools", ())
            if fixture.TITLE in json.dumps(messages) and not tools:
                return "Tool schema budget fixture"
            if "Answer without tools." in messages[-1]["content"]:
                assert not tools
                return "No tools needed."
            catalog = {item["function"]["name"]: item["function"] for item in tools}
            names = set(catalog)
            size = estimate_tool_schema_tokens(tools, counter=EstimateCounter())
            self.sizes[self.mode].append(size)
            if custom_eager and self.mode == "compact":
                eager = {"read_file_lines", "find_tools"}
                assert eager <= names <= eager | set(selected)
            else:
                assert {"read_file_lines", "edit_file", "run_command"} <= names
            if historic_terminal and self.mode == "full":
                assert "start_terminal" in names
            if self.mode == "compact":
                assert size <= budget and "find_tools" in names
                assert ("names" in catalog["find_tools"]["parameters"]["properties"]) is exact_batch
            if result := fixture.native_feedback(messages, "optional-read"):
                assert evidence in result[-1][1]
                if historic_terminal and self.mode == "compact":
                    if probe := fixture.native_feedback(messages, "probe-new-tool"):
                        assert json.loads(probe[-1][1])["matches"] == []
                        assert "start_terminal" not in names
                    else:
                        return "probe-new-tool", "find_tools", {"query": "start_terminal"}
                return "Verified both file reads."
            if not (read := fixture.native_feedback(messages, "core-read")):
                assert ("read_file" in names) == (self.mode == "full")
                return "core-read", "read_file_lines", {"path": "evidence.txt", "limit": 1}
            assert evidence in read[-1][1]
            if self.mode == "compact":
                search = fixture.native_feedback(messages, "discover")
                if not search:
                    assert not names.intersection(selected)
                    arguments = {"names": selected} if exact_batch else {"query": "read_file"}
                    return "discover", "find_tools", arguments
                result = json.loads(search[-1][1])
                assert result["active"] == selected and result["over_budget"] == []
                assert set(selected) <= names
            assert "read_file" in names
            return "optional-read", "read_file", {"path": "evidence.txt"}

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

save = CodingReceipts.add_call
async def stop_after_search(self, kind, step, wire_id, **body):
    await save(self, kind, step, wire_id, **body)
    if kind == "tool.result" and wire_id == "discover":
        os._exit(75)
CodingReceipts.add_call = stop_after_search
main()
"""
    if historic_terminal:
        cut = """
from wairu.plugins.builtin.jobs import ProcessJobsPlugin
from wairu.sessions.process_jobs import TERMINAL_TOOLS

original_tools = ProcessJobsPlugin.get_tools
def older_tools(self):
    return [tool for tool in original_tools(self) if tool.name not in TERMINAL_TOOLS]
ProcessJobsPlugin.get_tools = older_tools
""" + cut

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        original = config.read_text()
        if historic_terminal:
            original = '[wairu.plugins.jobs]\nenabled=true\n' + original
        launch = original + "tool_schema_budget=10\n"
        if custom_eager:
            launch += 'tool_schema_eager=["read_file_lines"]\n'
        if exact_batch:
            launch += 'tool_search_exact_names=true\n'
        allowed = "edit_file,run_command,start_terminal" if historic_terminal else "edit_file,run_command"
        args = ["--config", str(config), "--output-format", "json", "--provider", "deepseek", "--model", fixture.MODEL,
                "--allowed-tools", allowed]
        open_turn = ["--record-turn", "-p", "Read evidence.txt with both file readers."]
        entry = Path(sys.executable).with_name("wairu")
        config.write_text(launch)
        code, timed_out, output, error = fixture.invoke(
            entry, [*args, *open_turn, "--tool-schema-budget", "0"], env, workspace, 45,
        )
        assert code == 0 and not timed_out, error.decode()
        assert json.loads(output)["response"] == "Verified both file reads."

        script.mode = "compact"
        code, timed_out, _, error = fixture.invoke(
            sys.executable, ["-c", cut, *args, *open_turn, "--tool-schema-budget", str(budget)], env, workspace, 45,
        )
        assert code == 75 and not timed_out, error.decode()
        assert len(script.sizes["compact"]) == 2
        match = re.search(r"Recorded coding turn ([a-f0-9]{32})", error.decode())
        assert match is not None
        config.write_text(original + 'tool_schema_eager=["run_command"]\n' if custom_eager else original)
        resume = [*args, "--resume-turn", match[1]]
        code, timed_out, _, error = fixture.invoke(entry, [*resume, "--tool-schema-budget", "0"], env, workspace, 45)
        assert code == 1 and not timed_out and b"recorded tool schema budget" in error
        assert len(script.sizes["compact"]) == 2
        code, timed_out, output, error = fixture.invoke(entry, resume, env, workspace, 45)
        assert code == 0 and not timed_out, (output.decode(), error.decode())
        assert json.loads(output)["response"] == "Verified both file reads."
        assert len(script.sizes["compact"]) == 4 + int(historic_terminal) and len(script.sizes["full"]) == 3
        assert script.sizes["compact"][0] < budget < script.sizes["full"][0] and not script.failures
        if custom_eager:
            code, timed_out, output, error = fixture.invoke(
                entry, ["--config", str(config), "turn", "show", match[1]], env, workspace, 45,
            )
            assert code == 0 and not timed_out, error.decode()
            opening = json.loads(output)
            assert opening["tool_schema_eager"] == ["read_file_lines"]
            assert opening.get("tool_search_exact_names", False) is exact_batch
        print(f"Estimated schema tokens by request: {script.sizes}")

        previous = len(script.requests)
        config.write_text(launch)
        code, timed_out, output, error = fixture.invoke(entry, [*args, *open_turn], env, workspace, 45)
        assert code == 1 and not timed_out, error.decode()
        assert json.loads(output)["state"] == "tool_schema_budget_exceeded"
        assert len(script.requests) == previous

        code, timed_out, output, error = fixture.invoke(
            entry, [*args, "--record-turn", "--max-tool-rounds", "0", "-p", "Answer without tools."], env, workspace, 45,
        )
        assert code == 0 and not timed_out, error.decode()
        assert json.loads(output)["response"] == "No tools needed."
        assert len(script.requests) == previous + 1 and not script.failures


@pytest.mark.parametrize("tool_rounds", [1, 3], ids=["eager-only", "with-discovery"])
def test_schema_budget_validates_the_admitted_catalog_after_an_upgrade(tmp_path, tool_rounds):
    pytest.importorskip("openai")
    from benchmarks import replacement as fixture
    from llmcore.context.budgeting import estimate_tool_schema_tokens
    from llmcore.tokens import EstimateCounter

    import wairu

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    evidence = "The original reader finished exactly once."
    (workspace / "evidence.txt").write_text(evidence + "\n")

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.schema_sizes = []

        def answer(self, request):
            messages, tools = request["messages"], request.get("tools", ())
            self.schema_sizes.append(estimate_tool_schema_tokens(tools, counter=EstimateCounter()))
            names = {item["function"]["name"]: item["function"] for item in tools}
            if tools:
                assert set(names["read_file_lines"]["parameters"]["properties"]) == {"path", "offset", "limit"}
                assert ("find_tools" in names) == (tool_rounds > 1)
            if result := fixture.native_feedback(messages, "pre-upgrade-read"):
                assert evidence in result[-1][1]
                return "Verified the earlier read."
            return "pre-upgrade-read", "read_file_lines", {"path": "evidence.txt", "limit": 1}

    older_host = """
import os
from wairu.cli.main import main
from wairu.plugins.builtin.files import FilesPlugin
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.tool_dispatch import _catalog_before_column_reads

current_tools = FilesPlugin.get_tools
def older_tools(self):
    return _catalog_before_column_reads(current_tools(self))
FilesPlugin.get_tools = older_tools

save = CodingReceipts.add_call
async def stop_after_read(self, kind, step, wire_id, **body):
    await save(self, kind, step, wire_id, **body)
    if kind == "tool.result" and wire_id == "pre-upgrade-read":
        os._exit(75)
CodingReceipts.add_call = stop_after_read
main()
"""
    higher_estimate = """
from llmcore.context import budgeting
from wairu.cli.main import main

estimate = budgeting.estimate_tool_schema_tokens
def revised_estimate(*args, **kwargs):
    return estimate(*args, **kwargs) + 1
budgeting.estimate_tool_schema_tokens = revised_estimate
main()
"""

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        args = ["--config", str(tmp_path / "wairu.toml"), "--output-format", "json", "--provider", "deepseek",
                "--model", fixture.MODEL, "--allowed-tools", "edit_file,run_command"]
        open_turn = ["--record-turn", "--max-tool-rounds", str(tool_rounds), "-p", "Read the saved evidence."]
        entry = Path(sys.executable).with_name("wairu")

        def launch(*options, driver=None):
            command = sys.executable if driver else entry
            prefix = ("-c", driver) if driver else ()
            code, timed_out, output, error = fixture.invoke(command, [*prefix, *args, *options], env, workspace, 60)
            assert not timed_out, error.decode()
            return code, output, error

        def opening_floor(*, old):
            code, output, error = launch(*open_turn, "--tool-schema-budget", "1", driver=older_host if old else None)
            assert code == 1, error.decode()
            stopped = json.loads(output)
            assert stopped["state"] == "tool_schema_budget_exceeded"
            return int(re.search(r"need (\d+) estimated tokens", stopped["detail"])[1])

        budget = opening_floor(old=True)
        assert opening_floor(old=False) > budget
        code, output, _ = launch(*open_turn, "--tool-schema-budget", str(budget))
        assert code == 1 and json.loads(output)["state"] == "tool_schema_budget_exceeded"
        assert not script.requests

        code, _, error = launch(*open_turn, "--tool-schema-budget", str(budget), driver=older_host)
        assert code == 75, error.decode()
        identifier = re.search(r"Recorded coding turn ([a-f0-9]{32})", error.decode())[1]
        code, output, _ = launch("--resume-turn", identifier, driver=higher_estimate)
        refused = json.loads(output)
        assert code == 1 and refused["state"] == "tool_schema_budget_exceeded"
        assert f"need {budget + 1} estimated tokens" in refused["detail"]
        assert len(script.requests) == 1
        code, output, error = launch("--resume-turn", identifier)
        assert code == 0, (output.decode(), error.decode())
        assert json.loads(output)["response"] == "Verified the earlier read."
        assert len(script.requests) == len(script.schema_sizes) == 2 and not script.failures
        assert max(script.schema_sizes) <= budget

        from wairu.sessions.coding_receipts import CodingReceipts
        from wairu.sessions.journal import SessionJournal

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        saved_turn = CodingReceipts(journal, str(workspace), identifier)
        saved_turn.load()
        assert saved_turn.opened["tool_schema_budget"] == budget
        assert saved_turn.closed and len(saved_turn.results) == 1
