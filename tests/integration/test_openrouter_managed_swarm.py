"""Exercise managed OpenRouter worker admission, spending, and recovery."""

import asyncio
import json
import multiprocessing
import os
from pathlib import Path

import pytest

from tests.integration.test_openrouter_managed_coding import ENDPOINT, MODEL
from tests.integration.test_openrouter_managed_coding import coding as coding
from tests.integration.test_openrouter_managed_coding import router_script as router_script
from wairu.sessions.journal import default_journal


_NEEDS_FORK = pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(), reason="interrupts the journal owner during accounting",
)


@pytest.mark.parametrize("boundary", [
    "pinned-tariff", "changed-tariff",
    pytest.param("charged-draft", marks=_NEEDS_FORK), pytest.param("published-reply", marks=_NEEDS_FORK),
])
def test_workflow_swarm_pins_the_managed_route_before_approval(coding, router_script, monkeypatch, boundary):
    changed_tariff = boundary == "changed-tariff"
    interrupted = boundary in {"charged-draft", "published-reply"}
    invoke, _, budget, source, wire, accounting, _ = coding
    root = source.parent
    (root / "second.py").write_text("answer = 2\n")
    report = root / "report.txt"
    report.write_text("Pending\n")
    pack = root / "grimoire"
    (pack / "rituals").mkdir(parents=True)
    (pack / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    grant = f"router-fixture:{MODEL}"
    ritual = f"""\
id: team/review
steps:
  - id: review
    wairu:
      tool: swarm.review
      arguments:
        description: Read both fixture sources
        prompt_template: Read your assigned file {{{{item}}}}.
        items: [fixture.py, second.py]
        route: {grant}
      exports: [batch, count, text]
  - id: save
    wairu:
      tool: files.patch_file
      arguments:
        path: report.txt
        old_string: Pending
        new_string: {{step: review, output: text}}
"""
    if changed_tariff:
        ritual = ritual.replace(f"        route: {grant}\n", "")
    (pack / "rituals" / "review.ritual.yaml").write_text(ritual)
    with (root / "wairu.toml").open("a") as config:
        config.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n")
        if interrupted:
            config.write("\n[wairu.subagents]\nmax_parallel=1\n")

    def answer(body):
        user = next(message["content"] for message in body["messages"] if message["role"] == "user")
        path = "fixture.py" if "fixture.py" in user else "second.py"
        assert {tool["function"]["name"] for tool in body["tools"]} == {"read_file_lines"}
        if proof := [message["content"] for message in body["messages"] if message["role"] == "tool"]:
            assert ("answer = 0" if path == "fixture.py" else "answer = 2") in proof[0]
            return 200, [({"content": "Reviewed the assigned line. GOAL_COMPLETE"}, "stop")]
        call = {"index": 0, "id": "read", "type": "function",
                "function": {"name": "read_file_lines", "arguments": json.dumps({"path": path})}}
        return 200, [({"tool_calls": [call]}, "tool_calls")]

    def cli(*args, exit_code=0):
        result = invoke(*args)
        assert result.exit_code == exit_code, (result.output, result.exception)
        return json.loads(result.stdout)

    router_script["respond"] = answer
    opened = cli("workflow", "open", "team/review", "--model-route", grant, "--budget", budget, "--model-tokens", "64")
    run = opened["id"]
    offer = cli("workflow", "run", run)["steps"]["review"]
    [left, right] = offer["request"]["review"]["member_routes"]
    assert left == right and left["openrouter_quote"]["endpoint"] == ENDPOINT
    assert left["openrouter_quote"]["output_limit"] == 64 and not wire
    cli("workflow", "decide", run, offer["approval"], "approve")
    if interrupted:
        from llmcore.providers.manager import ProviderManager
        from llmcore.sessions.manager import SessionManager

        from wairu.sessions.swarm_streams import RecordedWorkerTurn
        from wairu.sessions.tool_dispatch import ToolDispatcher

        batch = offer["call_id"]
        publish = SessionManager.save_session_if_input
        verify = ToolDispatcher._require_coding_settlement

        async def cut_before_publication(self, session, pin):
            if (len(wire) == 4 and session.id.startswith("swarm-")
                    and any(message.role == "tool" for message in session.messages)):
                assert len(accounting) == 4
                os._exit(74)
            return await publish(self, session, pin)

        async def cut_after_publication(self, spend, receipts):
            await verify(self, spend, receipts)
            if len(wire) == 4 and isinstance(receipts, RecordedWorkerTurn) and receipts.provider_attempt["step"] == 1:
                assert len(accounting) == 4
                os._exit(74)

        def start_review():
            result = invoke("workflow", "run", run)
            pytest.fail(f"Workflow did not reach the cut: {result.output}")

        with monkeypatch.context() as cut:
            if boundary == "charged-draft":
                cut.setattr(SessionManager, "save_session_if_input", cut_before_publication)
            else:
                cut.setattr(ToolDispatcher, "_require_coding_settlement", cut_after_publication)
            worker = multiprocessing.get_context("fork").Process(target=start_review)
            worker.start()
            try:
                worker.join(90)
                assert worker.exitcode == 74
            finally:
                if worker.is_alive():
                    worker.kill()
                    worker.join(10)

        before = cli("swarm", "status", batch)
        assert before["generation"] == 1
        assert [member["state"] for member in before["members"]] == ["completed", "started"]
        assert "retained_completion" not in before["members"][1]
        charges = cli("budget", "show", budget, "--attempts")
        assert charges["settled"] == 1428 and charges["held"] == 0
        assert len(charges["attempts"]) == 4

        def unavailable(*args, **kwargs):
            pytest.fail("Offline workflow recovery contacted a provider")

        monkeypatch.delenv("WAIRU_FIXTURE_TOOL_KEY")
        monkeypatch.setattr(ProviderManager, "_initialize_configured_provider", unavailable)
        router_script.update(respond=unavailable, on_catalog=unavailable, on_model_catalog=unavailable,
                             on_accounting=unavailable)
        if boundary == "charged-draft":
            cli("swarm", "pause", batch, "--generation", "1")
            paused = cli("workflow", "run", run, exit_code=1)["steps"]["review"]
            assert paused["reason"] == "swarm_dispatch_paused" and paused["approval"] == offer["approval"]
            assert cli("swarm", "status", batch)["through_seq"] == before["through_seq"]
            assert cli("budget", "show", budget, "--attempts") == charges
            cli("swarm", "continue", batch, "--generation", "1")
        settled = cli("workflow", "run", run)
        assert settled["steps"]["review"]["state"] == "succeeded"
        assert settled["steps"]["review"]["approval"] == offer["approval"]
        assert settled["steps"]["save"]["state"] == "awaiting_approval"
        assert report.read_text() == "Pending\n"
        after = cli("swarm", "status", batch)
        assert after["generation"] == 1 and after["coding_result_sealed"]
        assert after["members"][0] == before["members"][0]
        assert after["members"][1]["result"]["summary"] == "Reviewed the assigned line."
        members = json.loads(settled["steps"]["review"]["outputs"]["text"])
        assert [member["item"] for member in members] == ["fixture.py", "second.py"]
        assert all(member["read_receipts"] for member in members)
        observed = cli("budget", "show", budget, "--attempts")
        if boundary == "charged-draft":
            [draft_charge] = [row for row in charges["attempts"] if row.get("completion_saved")]
            del draft_charge["completion_saved"]
        assert observed == charges and not wire and not accounting
        return

    if changed_tariff:
        router_script["prompt_price"] = "0.0000000456"
    finished = cli("workflow", "run", run, exit_code=int(changed_tariff))["steps"]["review"]
    ledger = cli("budget", "show", budget, "--attempts")
    if changed_tariff:
        assert finished["state"] == "failed" and not wire and not accounting
        assert ledger["settled"] == ledger["held"] == 0 and ledger["attempts"] == []
        status = cli("swarm", "status", offer["call_id"])
        assert all("endpoint tariff changed" in member["result"]["error"] for member in status["members"])
    else:
        assert finished["state"] == "succeeded" and len(wire) == len(accounting) == 4
        assert ledger["settled"] == 1428 and ledger["held"] == 0
        members = json.loads(finished["outputs"]["text"])
        assert all(row["route"]["instance"] == "router-fixture" and row["read_receipts"] for row in members)


@pytest.mark.parametrize(("setting", "hint"), [
    ("transport", 'transport = "sdk"'),
    ("endpoint", "wairu model endpoint-profile"),
    ("output", "budget create"),
])
def test_managed_swarm_explains_route_and_generation_refusals(coding, setting, hint):
    invoke, _, budget, source, wire, accounting, _ = coding
    profile = source.parent / "wairu.toml"
    text = profile.read_text()
    options = []
    if setting == "transport":
        profile.write_text(text.replace('[providers.router-fixture]\n', '[providers.router-fixture]\ntransport="httpx"\n'))
    elif setting == "endpoint":
        profile.write_text(text.replace(f'guarded_endpoint="{ENDPOINT}"\n', ""))
    else:
        options = ["--max-output-tokens", "32"]
    failed = invoke("swarm", "run", "--task", "Inspect the project.", "--model", f"router-fixture:{MODEL}",
                    "--budget", budget, *options)
    message = " ".join(failed.output.replace("│", " ").split())
    assert failed.exit_code == 2 and hint in message, failed.output
    assert not wire and not accounting
    ledger = json.loads(invoke("budget", "show", budget, "--attempts").stdout)
    assert ledger["held"] == 0 and ledger["settled"] == 0
    assert not default_journal().streams(str(source.parent), "swarm")


@pytest.mark.parametrize(("engine", "mode"), [
    ("darwin", "settled"),
    ("darwin", "accounting-pending"),
    pytest.param("darwin", "accounting-cut", marks=_NEEDS_FORK),
    pytest.param("lite", "accounting-cut", marks=_NEEDS_FORK),
])
def test_managed_openrouter_requires_the_charge_before_a_worktree_edit(
    coding, router_script, monkeypatch, engine, mode,
):
    from benchmarks.replacement import git
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_recovery_view import read_swarm_recovery
    from wairu.sessions.swarm_usage import read_swarm_usage

    invoke, _, _, source, wire, accounting, _ = coding
    scratch = source.parent
    workspace, checkout = scratch / "origin", scratch / "writer"
    cut = scratch / "accounting-cut.json"
    workspace.mkdir()
    source = source.rename(workspace / source.name)
    monkeypatch.chdir(workspace)
    assigned = checkout / source.name
    original = source.read_text()
    git(workspace, "init", "-qb", "main")
    git(workspace, "add", source.name)
    git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "origin")
    profile = scratch / "wairu.toml"
    profile.write_text(profile.read_text().replace('tool_loop="coding"\n',
                                                   'tool_loop="coding"\nworker_reasoning_tokens=24\n'))
    with profile.open("a") as config:
        config.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(scratch))}]\n")
        if mode == "accounting-cut":
            config.write("\n[wairu.subagents]\nmax_parallel=1\n")

    created = invoke("budget", "create", "--usd", "0.01", "--max-output-tokens", "64", "--accounting-wait-seconds", "0")
    assert created.exit_code == 0, created.output
    budget = json.loads(created.stdout)["budget_id"]
    worktree = invoke("worktree", "create", str(checkout), "--target", "main", "--owns", source.name)
    assert worktree.exit_code == 0, worktree.output
    assignment = json.loads(worktree.stdout)["assignment"]
    requests = []
    edit_phase = 3 if engine == "darwin" else 2
    final_phase = edit_phase + 2
    patch_generation = None

    def respond(body):
        nonlocal patch_generation
        conversation = "\n".join(row["content"] or "" for row in body["messages"])
        names = {row["function"]["name"] for row in body.get("tools", [])}
        if "Inspect the origin independently" in conversation:
            assert "patch_file" not in names
            return 200, [({"content": "Origin review complete. GOAL_COMPLETE"}, "stop")]
        requests.append(body)
        phase = len(requests)
        if phase == 1 and engine == "darwin":
            assert not names
            return 200, [({"content": "Plan:\n1. Read the assigned file.\n2. Edit and verify it."}, "stop")]
        if phase == final_phase:
            assert assigned.read_text() == "answer = 1\n"
            return 200, [({"content": "Final Answer: The changed file is verified. GOAL_COMPLETE"}, "stop")]
        if phase == edit_phase:
            assert "patch_file" in names and "answer = 0" in conversation
            patch_generation = f"gen-tool-fixture-{len(wire)}"
            if mode == "accounting-pending":
                router_script["unavailable_accounting"] = patch_generation
            name = "patch_file"
            arguments = {"path": source.name, "old_string": "answer = 0", "new_string": "answer = 1",
                         "expected_revision": byte_revision(original.encode())}
        else:
            assert phase in {edit_phase - 1, edit_phase + 1} and "read_file_lines" in names
            name, arguments = "read_file_lines", {"path": source.name}
        return 200, [({"tool_calls": [{"index": 0, "id": f"call-{phase}", "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(arguments)}}]}, "tool_calls")]

    def before_charge(generation):
        if generation == patch_generation:
            assert assigned.read_text() == original
            if mode == "accounting-cut" and not cut.exists():
                cut.write_text(json.dumps({
                    "wire": wire, "accounting": accounting, "requests": requests, "generation": patch_generation,
                }))
                os._exit(73)

    router_script.update(respond=respond, on_accounting=before_charge)
    launch = (
        "swarm", "run", "--budget", budget, "--model", f"router-fixture:{MODEL}",
        "--task", "Inspect the origin independently", "--task", "Change answer to one and verify the assigned file",
        "--worktree", f"2={assignment}", "--member-engine", f"2={engine}", "--require-edit", "2",
    )
    journal, location = default_journal(), str(workspace)
    if mode == "accounting-cut":
        process = multiprocessing.get_context("fork").Process(target=invoke, args=launch)
        process.start()
        try:
            process.join(65)
            assert process.exitcode == 73
        finally:
            if process.is_alive():
                process.kill()
                process.join(10)
        observed = json.loads(cut.read_text())
        wire.extend(observed["wire"])
        accounting.extend(observed["accounting"])
        requests.extend(observed["requests"])
        patch_generation = observed["generation"]
        [receipt] = journal.streams(location, "swarm")
        batch = receipt["id"]
    else:
        result = invoke(*launch)
        assert result.exit_code == 0, result.output
        batch = json.loads(result.stdout)["batch_id"]
    ledger = BudgetLedger(journal, location)
    roster = read_swarm(journal, location, batch)
    reader, writer = roster["members"]
    assert reader["state"] == "completed"
    if mode != "settled":
        if mode == "accounting-cut":
            assert writer["state"] == "started" and writer["dispatch_state"] == "saved_accounting_reply"
        else:
            assert writer["result"]["recovery_state"] == "budget_accounting_pending"
        assert assigned.read_text() == original and len(requests) == edit_phase
        held = ledger.status(budget, attempts=True)
        [pending] = [row for row in held["attempts"] if row["state"] == "unknown"]
        assert pending["owner"].endswith("/generation/1/member/2")
        recovery = read_swarm_recovery(journal, location, batch, [2])
        [choice] = recovery["choices"]
        assert choice["action"] == "resume" and choice["retry_unknown"] is False
        assert "original charge" in recovery["workers"][0]["reason"]
        assert "pending_guarded_reply" not in recovery["workers"][0]
        text = invoke("swarm", "recovery", batch, "--member", "2", "--text")
        assert text.exit_code == 0, text.output
        assert "original charge" in text.output
        assert "--retry-unknown" not in text.output and "provider reply unconfirmed" not in text.output
        router_script.pop("unavailable_accounting", None)

        resumed = invoke("swarm", "resume", batch, "--generation", "1", "--member", "2")
        assert resumed.exit_code == 0, resumed.output
        roster = read_swarm(journal, location, batch)
        assert roster["members"][0] == reader
        writer = roster["members"][1]
        [adopted] = [row for row in ledger.status(budget, attempts=True)["attempts"] if row["id"] == pending["id"]]
        assert (adopted["owner"], adopted["state"]) == (pending["owner"], "settled")

    assert writer["state"] == "completed" and writer["result"]["worktree_writes"] == 1
    assert source.read_text() == original and assigned.read_text() == "answer = 1\n"
    assert len(wire) == final_phase + 1 and len(requests) == final_phase
    assert accounting.count(patch_generation) == (1 if mode == "settled" else 2)
    usage = read_swarm_usage(journal, location, batch, details=True)
    assert usage["settled"] == len(wire) * 357 and usage["held"] == 0 and usage["fee_calls"] == len(wire)
    phases = [row for row in usage["attempts"] if row.get("darwin_phase")]
    assert len(phases) == (final_phase if engine == "darwin" else 0)
    assert all(row["phase_state"] == "observed" for row in phases)
    assert all(row["usage"] == {"input_tokens": 500, "output_tokens": 32} for row in phases)
    assert patch_generation not in json.dumps(usage)


@pytest.mark.parametrize("compact", [True, False], ids=["default", "disabled"])
def test_guarded_worktree_applies_opening_context_policy(coding, router_script, monkeypatch, compact):
    from benchmarks.replacement import git
    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.swarm_compaction import (
        DEFAULT_CONTINUATION_TOKENS,
        DEFAULT_WORKTREE_ROLLING_TOKENS,
    )
    from wairu.sessions.swarm_timeline import inspect_swarm_timeline

    invoke, _, _, source, wire, accounting, _ = coding
    scratch = source.parent
    workspace, checkout = scratch / "origin", scratch / "writer"
    workspace.mkdir()
    source = source.rename(workspace / source.name)
    monkeypatch.chdir(workspace)
    historical = "answer = 0\n" + "".join(
        f"# historical fixture line {line:04}: {line * 1234567} {line * 17863} {line * 767879} "
        f"{line * 72437} {line * 42139}\n" for line in range(1, 441)
    )
    source.write_text(historical)
    git(workspace, "init", "-qb", "main")
    git(workspace, "add", source.name)
    git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "origin")
    assigned = checkout / source.name
    with (scratch / "wairu.toml").open("a") as config:
        config.write(f"\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(scratch))}]\n")
        if not compact:
            config.write("\n[wairu.swarm_compaction]\nauto=false\n")
    created = invoke("budget", "create", "--usd", "0.01", "--max-output-tokens", "64", "--accounting-wait-seconds", "0")
    assert created.exit_code == 0, created.output
    budget = json.loads(created.stdout)["budget_id"]
    worktree = invoke("worktree", "create", str(checkout), "--target", "main", "--owns", source.name)
    assert worktree.exit_code == 0, worktree.output
    assignment = json.loads(worktree.stdout)["assignment"]
    followup = "Change answer to one after reviewing the saved numbered reads."
    pages = [(1, 12), (13, 143), (156, 143), (299, 143)]

    def respond(body):
        messages = body["messages"]
        phase = len(wire)
        if phase <= 5:
            if phase > 1:
                assert any(row.get("tool_call_id") == f"read-{phase - 1}" for row in messages)
            if phase == 5:
                return 200, [({"content": "Owned source reviewed. GOAL_COMPLETE"}, "stop")]
            call_id, name = f"read-{phase}", "read_file_lines"
            offset, limit = pages[phase - 1]
            arguments = {"path": source.name, "offset": offset, "limit": limit}
        elif phase == 6:
            assert followup in messages[-1]["content"]
            raw = next((row["content"] for row in messages if row.get("tool_call_id") == "read-1"), None)
            if raw:
                page = json.loads(raw)
            else:
                [page] = [json.loads(line)["numbered_read"]
                          for row in messages for line in (row["content"] or "").splitlines()
                          if line.startswith("{") and '"numbered_read":' in line]
            assert page["lines"][0] == "1|answer = 0"
            assert page["revision"] == byte_revision(historical.encode())
            call_id, name = "edit", "patch_file"
            arguments = {"path": source.name, "old_string": "answer = 0", "new_string": "answer = 1",
                         "expected_revision": page["revision"]}
        else:
            assert phase == 7 and any(row.get("tool_call_id") == "edit" for row in messages)
            assert assigned.read_text() == historical.replace("answer = 0", "answer = 1", 1)
            return 200, [({"content": "Assigned source changed. GOAL_COMPLETE"}, "stop")]
        return 200, [({"tool_calls": [{"index": 0, "id": call_id, "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(arguments)}}]}, "tool_calls")]

    router_script["respond"] = respond
    fresh = invoke("swarm", "run", "--budget", budget, "--model", f"router-fixture:{MODEL}",
                   "--task", "Read the owned fixture in numbered pages.", "--worktree", f"1={assignment}")
    assert fresh.exit_code == 0, fresh.output
    original = json.loads(fresh.stdout)
    assert original["state"] == "completed" and len(wire) == 5
    agent = original["members"][0]["agent_id"]
    resumed = invoke("swarm", "follow", agent, followup, "--require-edit")
    assert resumed.exit_code == 0, resumed.output
    continued = json.loads(resumed.stdout)
    assert continued["state"] == "completed" and len(wire) == len(accounting) == 7
    assert continued["members"][0]["agent_id"] == agent
    assert source.read_text() == historical

    journal, location = default_journal(), str(workspace)
    events = inspect_swarm_timeline(journal, location, continued["batch_id"])["worker_events"]
    pressure = [event for event in events if event["kind"] == "context.pressure"]
    opened = next(journal.replay(location, "swarm", original["batch_id"]))["body"]
    opening_bytes = len(json.dumps(wire[5]["messages"]).encode())
    history_bytes = len(json.dumps(wire[4]["messages"]).encode())
    if compact:
        policy = opened["worker_compaction"]["policy"]
        assert policy["rolling_threshold_tokens"] == DEFAULT_WORKTREE_ROLLING_TOKENS
        assert policy["rolling_on_reported_pressure"] is True
        [decision] = pressure
        assert decision["outcome"] == "compacted"
        assert decision["exact_read_pages"] == 1
        assert decision["watermark_tokens"] == DEFAULT_CONTINUATION_TOKENS
        assert decision["after_tokens"] < decision["before_tokens"]
        assert opening_bytes < history_bytes
    else:
        assert not pressure and "worker_compaction" not in opened
        assert opening_bytes > history_bytes
    (scratch / "guarded-writer-context.json").write_text(json.dumps({
        "history_bytes": history_bytes, "followup_bytes": opening_bytes,
        "accounted_requests": len(accounting), "pressure": pressure,
    }, indent=2) + "\n")


def test_managed_openrouter_swarm_confirms_distinct_native_reads(coding, router_script):
    from wairu.sessions.swarm_reads import read_receipts
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_usage import read_swarm_usage

    invoke, _, budget, source, wire, accounting, _ = coding
    source.write_text("one café\ntwo réglages\n")
    router_script.update(reasoning={"supported_efforts": ["high", "low"]},
                         catalog_parameters=["max_tokens", "tools", "reasoning"])

    def respond(body):
        feedback = [row for row in body["messages"] if row["role"] == "tool"]
        if len(feedback) == 2:
            assert [json.loads(row["content"])["lines"] for row in feedback] == [["1|one café"], ["2|two réglages"]]
            return 200, [({"content": "Both lines checked. GOAL_COMPLETE"}, "stop")]
        arguments = json.dumps({"path": "fixture.py", "offset": len(feedback) + 1, "limit": 1})
        return 200, [({"tool_calls": [{"index": 0, "id": "read", "type": "function",
                                       "function": {"name": "read_file_lines", "arguments": arguments}}]}, "tool_calls")]

    router_script["respond"] = respond
    result = invoke("swarm", "run", "--budget", budget, "--model", f"router-fixture:{MODEL}?effort=low",
                    "--model", f"router-fixture:{MODEL}?effort=high",
                    "--task", "Inspect both lines of fixture.py and report what you find.",
                    "--task", "Independently check both lines of fixture.py.")
    assert result.exit_code == 0, result.output
    batch = json.loads(result.stdout)["batch_id"]
    journal, workspace = default_journal(), str(Path.cwd())
    roster = read_swarm(journal, workspace, batch)
    member, sibling = roster["members"]
    for reviewer in (member, sibling):
        assert reviewer["state"] == "completed", reviewer.get("result")
        assert reviewer["file_reads"] == {"confirmed": 2, "unconfirmed": 0}
        assert reviewer["requested_route"]["openrouter_quote"]["endpoint"] == ENDPOINT
    reads = read_receipts(journal, workspace, batch)
    assert len(reads) == 4 and len({row["request"] for row in reads}) == 4
    assert {row["call"] for row in reads} == {"read"}
    assert all(row["confirmation"]["provider"] == "openrouter" and row["confirmation"]["spend_attempt"] for row in reads)
    assert len(wire) == len(accounting) == 6
    assert sorted(row["reasoning"]["effort"] for row in wire) == ["high"] * 3 + ["low"] * 3
    assert [reviewer["requested_route"]["openrouter_quote"]["reasoning_effort"]
            for reviewer in (member, sibling)] == ["low", "high"]
    usage = read_swarm_usage(journal, workspace, batch, details=True)
    assert usage["settled"] == 6 * 357 and usage["held"] == 0 and usage["fee_calls"] == 6
    assert usage["reported_fees_usd"] == pytest.approx(6 * 0.0000003564)

    follow = invoke("swarm", "follow", member["agent_id"], "Recheck your conclusion using the saved reads.")
    assert follow.exit_code == 0, follow.output
    successor = read_swarm(journal, workspace, json.loads(follow.stdout)["batch_id"])
    [continued] = successor["members"]
    assert continued["state"] == "completed" and continued["agent_id"] == member["agent_id"]
    assert continued["requested_route"] == member["requested_route"]
    assert len(wire) == len(accounting) == 7
    assert wire[-1]["reasoning"] == {"effort": "low"}
    assert "Recheck your conclusion" in wire[-1]["messages"][-1]["content"]

    router_script["prompt_price"] = "0.0000000357"
    repriced = invoke("swarm", "follow", continued["agent_id"], "Check the saved results once more.")
    assert "endpoint tariff changed" in repriced.output
    assert len(wire) == len(accounting) == 7

    with journal.transaction(write=True) as db:
        db.execute("UPDATE spend_attempts SET receipt=json_set(receipt, '$.reported_fee_usd', '0.0000003565') "
                   "WHERE budget=? AND attempt=?", (budget, usage["attempts"][0]["id"]))
    with pytest.raises(ValueError, match="no matching managed generation settlement"):
        read_swarm_usage(journal, workspace, batch, details=True)


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="cuts a coordinator before dispatching its saved retry")
def test_openrouter_worker_recovers_a_rejected_continuation_opening(coding, router_script, monkeypatch):
    from llmcore.api import LLMCore

    from wairu.sessions.swarm_reads import read_receipts
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_streams import RecordedWorkerTurn
    from wairu.sessions.swarm_timeline import format_swarm_timeline, inspect_swarm_timeline
    from wairu.sessions.swarm_usage import read_swarm_usage

    if not getattr(LLMCore, "supports_managed_openrouter_context_recovery", False):
        pytest.skip("Requires managed OpenRouter context recovery")
    invoke, _, budget, source, wire, accounting, _ = coding
    source.write_text("historical fixture line " * 420 + "\n")
    with source.with_name("wairu.toml").open("a") as settings:
        settings.write('\n[wairu.swarm_compaction]\nauto="literal"\nreactive=true\nkeep_recent=1\n')
    followup = "Reconsider the original conclusion from your saved evidence."

    def respond(body):
        messages = body["messages"]
        if len(wire) == 1:
            args = json.dumps({"path": "fixture.py", "offset": 1, "limit": 1})
            return 200, [({"tool_calls": [{"index": 0, "id": "read", "type": "function",
                                           "function": {"name": "read_file_lines", "arguments": args}}]}, "tool_calls")]
        if len(wire) == 2:
            assert any(row.get("tool_call_id") == "read" for row in messages)
            return 200, [({"content": "Original evidence reviewed. GOAL_COMPLETE"}, "stop")]
        if len(wire) == 3:
            assert followup in messages[-1]["content"]
            return 400, {"code": 400, "message": "Controlled limit response",
                         "metadata": {"error_type": "context_length_exceeded"}}
        assert len(wire) == 4 and messages[-1] == wire[-2]["messages"][-1]
        assert len(json.dumps(messages)) < len(json.dumps(wire[-2]["messages"]))
        return 200, [({"content": "Reopened the saved evidence. GOAL_COMPLETE"}, "stop")]

    router_script["respond"] = respond
    result = invoke("swarm", "run", "--budget", budget, "--model", f"router-fixture:{MODEL}",
                    "--task", "Read the original fixture and summarize the first line.")
    assert result.exit_code == 0, result.output
    journal, workspace = default_journal(), str(Path.cwd())
    original = json.loads(result.stdout)["batch_id"]
    [member] = read_swarm(journal, workspace, original)["members"]
    assert member["state"] == "completed" and len(wire) == len(accounting) == 2

    context = multiprocessing.get_context("fork")
    saved = context.Event()
    observed = source.with_name("before-context-retry.json")
    record = RecordedWorkerTurn.add

    async def interrupt(self, kind, *args, **kwargs):
        await record(self, kind, *args, **kwargs)
        if kind == "context.retry.prepared":
            observed.write_text(json.dumps({"request": wire[-1], "accounting": accounting}))
            saved.set()
            await asyncio.Event().wait()

    with monkeypatch.context() as cut:
        cut.setattr(RecordedWorkerTurn, "add", interrupt)
        process = context.Process(target=invoke, args=("swarm", "follow", member["agent_id"], followup))
        process.start()
        try:
            assert saved.wait(25), f"The worker did not save the opening retry (exit {process.exitcode})"
        finally:
            if process.is_alive():
                process.kill()
            process.join(10)
    stopped = json.loads(observed.read_text())
    assert stopped["accounting"] == accounting
    wire.append(stopped["request"])
    [batch] = [row["id"] for row in journal.streams(workspace, "swarm") if row["id"] != original]
    resumed = invoke("swarm", "resume", batch, "--generation", "1", "--member", "1")
    assert resumed.exit_code == 0, resumed.output
    [continued] = read_swarm(journal, workspace, batch)["members"]
    assert continued["state"] == "completed", continued.get("result")
    assert continued["agent_id"] == member["agent_id"] and continued["requested_route"] == member["requested_route"]
    assert len(read_receipts(journal, workspace, original)) == 1 and not read_receipts(journal, workspace, batch)
    assert len(wire) == 4 and accounting == [f"gen-tool-fixture-{n}" for n in (1, 2, 4)]
    assert wire[2]["provider"] == wire[3]["provider"]
    usage = read_swarm_usage(journal, workspace, batch, details=True)
    assert usage["states"] == {"settled": 1, "unknown": 1} and usage["fee_calls"] == 1
    timeline = inspect_swarm_timeline(journal, workspace, batch)
    worker_events = timeline["worker_events"]
    before, after = [event for event in worker_events if event["kind"] == "attempt.started"]
    [rejected] = [event for event in worker_events if event["kind"] == "attempt.context_rejected"]
    [prepared] = [event for event in worker_events if event["kind"] == "context.retry.prepared"]
    assert rejected["original_attempt_sequence"] == before["sequence"]
    assert prepared["rejection_sequence"] == rejected["sequence"]
    assert after["context_retry_sequence"] == prepared["sequence"]
    assert prepared["context_retry"]["projection"] == "history" and prepared["context_retry"]["source_messages"] > 0
    before_bytes = rejected["context_rejection"]["input_bytes"]
    [route] = after["provider_diagnostics"]["routes"]
    after_bytes = route["native_input"]["input_bytes"]
    assert 0 < after_bytes < before_bytes
    text = format_swarm_timeline(timeline)
    assert f"Context rejection · journal #{rejected['sequence']}" in text
    assert f"Context retry preparation · journal #{prepared['sequence']}" in text
    assert "historical fixture line" not in json.dumps(timeline)
    source.with_name("openrouter-worker-context-recovery.json").write_text(json.dumps({
        "route": continued["requested_route"]["instance"], "endpoint": ENDPOINT,
        "input_bytes": {"rejected": before_bytes, "retry": after_bytes},
        "request_cursors": {"rejected": before["sequence"], "rejection": rejected["sequence"],
                            "prepared_retry": prepared["sequence"], "retry": after["sequence"]},
        "spend_states": usage["states"], "accounted_generations": accounting, "worker_state": continued["state"],
    }, indent=2) + "\n")


def test_openrouter_swarm_rejects_an_endpoint_without_native_tools(coding, router_script):
    invoke, _, budget, _, wire, accounting, _ = coding
    router_script["catalog_parameters"] = ["max_tokens"]
    result = invoke("swarm", "run", "--budget", budget, "--model", f"router-fixture:{MODEL}",
                    "--task", "Inspect fixture.py.")
    assert result.exit_code != 0 and "does not advertise local function tools" in " ".join(result.output.replace("│", " ").split())
    assert not wire and not accounting
    report = json.loads(invoke("budget", "show", budget, "--attempts").stdout)
    assert not report["attempts"]


@pytest.mark.parametrize("status", [404, 429], ids=["unpublished", "throttled"])
def test_accounting_wait_releases_the_only_swarm_route_slot(coding, router_script, monkeypatch, status):
    from llmcore.api import LLMCore
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_scheduling import RouteScheduler
    from wairu.sessions.swarm_watch import format_swarm_watch, swarm_watch_snapshot
    from wairu.sessions.trace_export import export_shareable_trace, read_trace_report
    from wairu.sessions.trace_timing import inspect_trace_timing

    if not getattr(LLMCore, "supports_deferred_openrouter_accounting", False):
        pytest.skip("Requires host-paced native OpenRouter recovery")
    monkeypatch.setattr("wairu.sessions.managed_accounting._RECOVERY_DELAYS", (0.1, 0.2, 0.4, 0.8, 1, 1, 1))
    invoke, _, budget, source, wire, accounting, _ = coding
    journal, workspace = default_journal(), str(Path.cwd())
    RouteScheduler(journal, workspace).set_capacity("router-shared", 1, ["router-fixture"], account=True)
    target = "gen-tool-fixture-1"
    trace_dir = source.with_name("accounting-route-traces")
    sibling_entered = False
    observed = []

    def respond(body):
        nonlocal sibling_entered
        if len(wire) == 1:
            router_script["unavailable_accounting"] = target
        elif len(wire) == 2:
            assert accounting and set(accounting) == {target}
            assert router_script.pop("unavailable_accounting") == target
            sibling_entered = True
        else:
            pytest.fail("Recovery sent another inference request")
        return 200, [({"content": "Review complete. GOAL_COMPLETE"}, "stop")]

    def watch_charge(generation):
        if generation == target and not observed:
            [batch] = journal.streams(workspace, "swarm")
            observed.append(swarm_watch_snapshot(journal, workspace, batch["id"]))

    router_script.update(respond=respond, on_accounting=watch_charge, accounting_status=status)
    if status == 429:
        router_script["accounting_headers"] = {"Retry-After": "1"}
    result = invoke("swarm", "run", "--budget", budget, "--model", f"router-fixture:{MODEL}",
                    "--trace-dir", str(trace_dir), "--task", "Review fixture.py first.",
                    "--task", "Review fixture.py independently.")
    assert result.exit_code == 0, result.output
    assert sibling_entered and len(wire) == 2
    [snapshot] = observed
    [checkpoint] = [row["activity"] for row in snapshot["members"]
                    if row.get("activity", {}).get("openrouter_native_reply") == "unknown"]
    assert checkpoint["phase"] == "model_request" and checkpoint["step"] == 0
    assert target not in json.dumps(snapshot) and snapshot["coordinator_active"] is True
    assert "Saved OpenRouter reply awaiting accounting" in format_swarm_watch(snapshot)
    batch = json.loads(result.stdout)["batch_id"]
    roster = read_swarm(journal, workspace, batch)
    assert [m["state"] for m in roster["members"]] == ["completed", "completed"]
    assert roster["generation"] == 1
    captures = {path: json.loads(invoke("trace", "show", str(path)).stdout) for path in trace_dir.glob("*.jsonl")}
    [(waited_path, waited)] = [(path, row) for path, capture in captures.items()
                              for row in capture.get("accounting", ()) if "recovery" in row["sources"]]
    assert waited["sources"]["dispatch"] == 1 and waited["http_status"]["200"] == 1
    assert waited["http_status"][str(status)] >= 1
    counts = captures[waited_path]["counts"]
    assert counts["attempt.accounting_pending"] == counts["attempt.reconciled"] == 1
    assert "attempt.failed" not in counts and "attempt.returned" not in counts
    usage = invoke("swarm", "usage", batch, "--attempts")
    assert usage.exit_code == 0, usage.output
    [pending] = [row for row in json.loads(usage.stdout)["provider_requests"] if "failure" in row]
    assert pending["failure"] == {"kind": "accounting_pending", "status_code": status}
    assert pending["routes"][0]["http"]["exchanges"][0]["status_code"] == 200
    [sibling] = [capture for path, capture in captures.items() if path != waited_path]
    assert sibling["counts"]["attempt.returned"] == 1 and "attempt.accounting_pending" not in sibling["counts"]
    timings = inspect_trace_timing(waited_path)["categories"]
    assert timings["model_request"]["measured"] == timings["accounting_recovery"]["measured"] == 1
    portable = trace_dir / "accounting.shareable.json"
    export_shareable_trace(waited_path, portable)
    [handoff] = [row for row in read_trace_report(portable)["events"] if row["kind"] == "attempt.accounting_pending"]
    assert handoff == {"kind": "attempt.accounting_pending", "sequence": handoff["sequence"], "attempt": 1}
    watched = invoke("swarm", "watch", batch, "--once", "--json", "--recorded-captures")
    assert watched.exit_code == 0, watched.output
    frames = [json.loads(line) for line in watched.stdout.splitlines()]
    [observed_handoff] = [row for row in frames if row.get("trace", {}).get("type") == "attempt.accounting_pending"]
    assert observed_handoff["link"] == "verified" and observed_handoff["attempt_at"] == waited["journal_seq"]
    charges = json.loads(invoke("budget", "show", budget).stdout)
    assert charges["settled"] == 714 and charges["held"] == 0


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires a forked worker interruption")
@pytest.mark.parametrize("cutoff", [None, "Source verified. GOAL_COMPLETE", ""], ids=["complete", "partial", "empty"])
def test_managed_worker_adopts_pending_final_with_the_original_read_after_host_loss(coding, router_script, cutoff, monkeypatch):
    from llmcore.api import LLMCore
    from wairu.sessions.swarm_reads import read_receipts
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.tool_outcomes import OUTPUT_LIMIT_NOTICE

    if not hasattr(LLMCore, "recover_openrouter_native_completion"):
        pytest.skip("Requires delayed native OpenRouter recovery")
    invoke, _, budget, source, wire, accounting, _ = coding
    journal, workspace = default_journal(), str(Path.cwd())
    trace_dir = source.with_name("worker-accounting")
    context = multiprocessing.get_context("fork")
    ready = context.Event()
    stalled = context.Event()
    sent = source.with_name("worker-requests-before-kill.json")
    finish = "length" if cutoff is not None else "stop"
    if cutoff == "":
        from wairu.subagents import SubagentRunner

        initialize = SubagentRunner.__init__

        def single_tool_round(self, *args, **kwargs):
            initialize(self, *args, **{**kwargs, "max_tool_rounds": 1})

        monkeypatch.setattr(SubagentRunner, "__init__", single_tool_round)

    def respond(body):
        if len(wire) == 1:
            args = json.dumps({"path": "fixture.py", "offset": 1, "limit": 1})
            return 200, [({"tool_calls": [{"index": 0, "id": "inspect", "type": "function",
                                           "function": {"name": "read_file_lines", "arguments": args}}]}, "tool_calls")]
        assert len(wire) == 2
        [feedback] = [row for row in body["messages"] if row["role"] == "tool"]
        assert feedback["tool_call_id"] == "inspect" and "answer = 0" in feedback["content"]
        if cutoff == "":
            assert not body.get("tools")
        return 200, [({"content": cutoff if cutoff is not None else "Source verified. GOAL_COMPLETE"}, finish)]

    def cut_after_stage(generation):
        if generation != "gen-tool-fixture-2":
            return
        with journal.transaction() as db:
            [row] = db.execute("SELECT attempt, draft FROM openrouter_native_completions")
        draft = json.loads(row["draft"])
        assert draft["finish_reason"] == finish and draft["tool_results"][0]["call_id"] == "inspect"
        sent.write_text(json.dumps({"wire": wire, "accounting": accounting, "charge": row["attempt"]}))
        ready.set()
        stalled.wait()

    router_script.update(respond=respond, on_accounting=cut_after_stage)
    manifest = source.with_name("worker-review.json")
    manifest.write_text(json.dumps({
        "description": "Inspect the required source line", "prompt_template": "Inspect {{item}}.",
        "items": ["fixture.py"], "model": f"router-fixture:{MODEL}",
        "member_required_reads": [[{"path": "fixture.py", "start": 1, "end": 1}]],
    }))
    command = ("swarm", "run", "--budget", budget, "--manifest", str(manifest), "--trace-dir", str(trace_dir))
    worker = context.Process(target=invoke, args=command)
    worker.start()
    try:
        assert ready.wait(25), f"The final worker reply was not staged (exit {worker.exitcode})"
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join(10)
    assert worker.exitcode == -9
    del router_script["on_accounting"]
    before = json.loads(sent.read_text())
    wire.extend(before["wire"])
    accounting.extend(before["accounting"])
    [stream] = journal.streams(workspace, "swarm")
    batch = stream["id"]
    [original_read] = read_receipts(journal, workspace, batch)
    assert not original_read["confirmation"]
    [interrupted] = read_swarm(journal, workspace, batch)["members"]
    assert interrupted["state"] == "started" and interrupted["dispatch_state"] == "saved_accounting_reply"
    recovery = invoke("swarm", "recovery", batch, "--member", "1")
    assert recovery.exit_code == 0, recovery.output
    report = json.loads(recovery.stdout)
    [choice] = report["choices"]
    assert choice["action"] == "resume" and choice["retry_unknown"] is False
    assert "pending_guarded_reply" not in report["workers"][0]
    assert wire == before["wire"] and accounting == before["accounting"]

    resumed = invoke("swarm", "resume", batch, "--generation", "1", "--member", "1",
                     "--trace-dir", str(trace_dir))
    assert resumed.exit_code == (0 if cutoff is None else 1), resumed.output
    [member] = read_swarm(journal, workspace, batch)["members"]
    result = member["result"]
    assert member["state"] == ("completed" if cutoff is None else "failed")
    assert result["summary"] == ("" if cutoff == "" else "Source verified.")
    assert result["ok"] is (cutoff is None) and result["read_evidence"]["verified"] is True
    assert result["transcript"]["session_id"] == result["session_id"]
    if cutoff is not None:
        assert result["output_truncated"] is True and result["error"] == OUTPUT_LIMIT_NOTICE
        assert result["tools_used"] == ["read_file_lines"] and result["iterations"] == 1
    assert len(wire) == 2 and accounting[-1] == "gen-tool-fixture-2"
    [checked_read] = read_receipts(journal, workspace, batch)
    assert checked_read["id"] == original_read["id"]
    assert checked_read["confirmation"]["spend_attempt"] == before["charge"]
    report = json.loads(invoke("budget", "show", budget, "--attempts").output)
    assert report["held"] == 0 and report["settled"] == 714
    assert all("/generation/1/" in attempt["owner"] for attempt in report["attempts"])
    timeline = invoke("swarm", "timeline", batch, "--member", "1")
    assert timeline.exit_code == 0, timeline.output
    rows = json.loads(timeline.stdout)["worker_events"]
    [closing] = [row for row in rows if row["kind"] == "turn.closed"]
    if cutoff is not None:
        assert closing["outcome"] == "answer incomplete"
    if cutoff == "":
        assert closing["tool_round_limit_reached"] == 1
    [origin] = [row for row in rows if any(
        observation.get("accounting", {}).get("source") == "recovery" for observation in row.get("observed_in", ())
    )]
    assert origin["kind"] == "attempt.started" and origin["step"] == 1 and origin["generation"] == 1
    watched = invoke("swarm", "watch", batch, "--once", "--recorded-captures", "--json")
    assert watched.exit_code == 0, watched.output
    if cutoff is not None:
        assert any(snapshot.get("members", [{}])[0].get("output_truncated") is True
                   for snapshot in map(json.loads, watched.stdout.splitlines()))
    [lookup] = [row for row in map(json.loads, watched.stdout.splitlines())
                if row.get("trace", {}).get("type") == "accounting.lookup" and row["generation"] == 2]
    assert lookup["link"] == "verified" and lookup["attempt_at"] == origin["sequence"]
    assert lookup["trace"]["status_code"] == 200 and lookup["trace"]["source"] == "recovery"
    paths = sorted(trace_dir.glob("*.jsonl"))
    captures = [json.loads(invoke("trace", "context", str(path)).stdout) for path in paths]
    [original] = [attempt["reply_adoption"] for capture in captures for attempt in capture["attempts"]
                  if "reply_adoption" in attempt]
    [successor] = [adoption for capture in captures for adoption in capture.get("earlier_reply_adoptions", ())]
    assert original == successor
    assert original["request_sequence"] == origin["sequence"] and original["request_generation"] == 1
    assert original["settled_nano_usd"] == 357 and original["usage"]["completion_tokens"] == 32
    metrics = json.loads(invoke("trace", "metrics", *map(str, paths)).stdout)["adopted_replies"]
    assert metrics["requests"] == metrics["with_provider_observation"] == 1
    assert metrics["usage"] == original["usage"] and metrics["settled_nano_usd"] == 357
    assert len(wire) == 2 and len(accounting) == 3
    if cutoff is not None:
        def respond_to_follow_up(body):
            [feedback] = [row for row in body["messages"] if row["role"] == "tool"]
            assert feedback["tool_call_id"] == "inspect" and "answer = 0" in feedback["content"]
            return 200, [({"content": "The saved read shows the initial answer. GOAL_COMPLETE"}, "stop")]

        router_script["respond"] = respond_to_follow_up
        continued = invoke("swarm", "follow", member["agent_id"], "Summarize the saved read in one sentence.")
        assert continued.exit_code == 0, continued.output
        [successor] = json.loads(continued.stdout)["members"]
        assert successor["agent_id"] == member["agent_id"] and successor["result"]["tools_used"] == []
        assert successor["result"]["ok"] and len(wire) == 3 and len(accounting) == 4


def test_managed_openrouter_worker_stop_during_quote_refresh_prevents_dispatch(coding, router_script):
    from wairu.sessions.swarm_control import request_member_stop
    from wairu.sessions.swarm_receipts import read_swarm

    invoke, _, budget, _, wire, accounting, _ = coding
    journal, workspace = default_journal(), str(Path.cwd())
    calls = 0

    def stop_on_refresh():
        nonlocal calls
        calls += 1
        if calls == 2:
            [batch] = journal.streams(workspace, "swarm")
            request_member_stop(journal, workspace, batch["id"], 1, generation=1)

    router_script["on_catalog"] = stop_on_refresh
    invoke("swarm", "run", "--budget", budget, "--model", f"router-fixture:{MODEL}", "--task", "Inspect fixture.py.")
    assert calls == 2 and not wire and not accounting
    [batch] = journal.streams(workspace, "swarm")
    [worker] = read_swarm(journal, workspace, batch["id"])["members"]
    assert worker["result"]["cancelled"], worker.get("result")
    assert not json.loads(invoke("budget", "show", budget, "--attempts").stdout)["attempts"]


@pytest.mark.parametrize("mode", ["complete", "pending", "cutoff"])
def test_budgeted_coding_turn_calls_its_managed_openrouter_swarm(coding, router_script, monkeypatch, mode):
    from wairu.sessions.swarm_receipts import read_swarm

    invoke, start, budget, source, wire, accounting, _ = coding
    dispatch_trace = source.with_name("parent-before-worker-adoption.jsonl")
    resume_trace = source.with_name("parent-after-worker-adoption.jsonl")
    hold_worker_reply = mode == "pending"
    if hold_worker_reply:
        monkeypatch.setattr("llmcore.providers.openrouter_provider._GENERATION_RETRY_DELAYS", ())
        monkeypatch.setattr("wairu.sessions.managed_accounting._RECOVERY_DELAYS", (0.005,))
    delayed = None

    def tool(name, call_id, arguments):
        return 200, [({"tool_calls": [{"index": 0, "id": call_id, "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments),
        }}]}, "tool_calls")]

    def respond(body):
        nonlocal delayed
        names = {row["function"]["name"] for row in body.get("tools", [])}
        feedback = [row for row in body["messages"] if row["role"] == "tool"]
        if "agent_swarm" in names:
            if not feedback:
                return tool("agent_swarm", "swarm", {"description": "Review the fixture", "prompt_template": "Inspect {{item}}.",
                                                     "items": ["fixture.py for reviewer one", "fixture.py for reviewer two"]})
            [returned] = feedback
            assert returned["tool_call_id"] == "swarm"
            members = json.loads(returned["content"])["members"]
            first, second = members
            assert first["ok"] is (mode != "cutoff") and second["ok"] is True
            if mode == "cutoff":
                assert first["output_truncated"] is True and first["summary"] == "Line checked."
                assert first["tools_used"] == ["read_file_lines"] and first["transcript"]
            return 200, [({"content": "Both reviewers checked the file."}, "stop")]
        if not feedback:
            assert "read_file_lines" in names
            return tool("read_file_lines", "read", {"path": "fixture.py", "offset": 1, "limit": 1})
        assert feedback[-1]["tool_call_id"] == "read"
        if hold_worker_reply and delayed is None:
            delayed = router_script["unavailable_accounting"] = f"gen-tool-fixture-{len(wire)}"
        cutoff = mode == "cutoff" and any("reviewer one" in row["content"] for row in body["messages"] if row["role"] == "user")
        return 200, [({"content": "Line checked. GOAL_COMPLETE"}, "length" if cutoff else "stop")]

    router_script["respond"] = respond
    command = tuple("agent_swarm,read_file_lines" if arg == "edit_file" else arg for arg in start[:-1])
    if hold_worker_reply or mode == "cutoff":
        command = tuple("jsonl" if arg == "json" else arg for arg in command)
    capture = ("--trace-file", str(dispatch_trace), "--trace-workers") if hold_worker_reply else ()
    result = invoke("--swarm", *capture, *command,
                    "Have two independent reviewers inspect fixture.py and summarize their results.")
    journal, workspace = default_journal(), str(Path.cwd())
    [batch] = journal.streams(workspace, "swarm")
    if hold_worker_reply:
        from wairu.sessions.coding_receipts import CodingReceipts
        from wairu.sessions.swarm_recovery_view import read_swarm_recovery
        from wairu.sessions.swarm_reads import read_receipts

        assert result.exit_code == 1 and "swarm_pending" in result.output
        assert len(wire) == 5 and delayed
        roster = read_swarm(journal, workspace, batch["id"])
        assert not roster.get("coding_result_sealed")
        [parked] = [m for m in roster["members"] if m["state"] == "failed"]
        [sibling] = [m for m in roster["members"] if m["state"] == "completed"]
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        [wait] = [row for row in frames if row["type"] == "swarm.model.accounting_wait"]
        [started] = [row for row in frames if row["type"] == "swarm.model.started"
                     and (row["worker_turn_id"], row["at"]) == (wait["worker_turn_id"], wait["attempt_at"])]
        assert not wait["replayed"] and wait["batch_id"] == batch["id"]
        assert wait["ordinal"] == started["ordinal"] == parked["ordinal"]
        assert wait["step"] == started["step"] and started["seq"] < wait["seq"]
        assert "gen-tool-fixture" not in json.dumps(wait)
        assert parked["result"]["recovery_state"] == "budget_accounting_pending"
        [parent] = journal.streams(workspace, "coding")
        receipts = CodingReceipts(journal, workspace, parent["id"])
        receipts.load()
        assert not receipts.closed and not receipts.results
        recovery = read_swarm_recovery(journal, workspace, batch["id"], [parked["ordinal"]])
        [choice] = recovery["choices"]
        assert choice["action"] == "resume" and choice["retry_unknown"] is False
        assert "original charge" in recovery["workers"][0]["reason"]
        [original_read] = read_receipts(journal, workspace, batch["id"], member=parked["ordinal"])
        assert not original_read["confirmation"]
        del router_script["unavailable_accounting"]
        selection = f"{batch['id']} --generation 1 --member {parked['ordinal']}"
        result = invoke(
            "--engine", "lite", "--model", f"router-fixture:{MODEL}", "--allowed-tools", "agent_swarm,read_file_lines",
            "--output-format", "json", "--resume-turn", parent["id"], "--swarm-retry", selection,
            "--trace-file", str(resume_trace), "--trace-workers",
        )
        assert result.exit_code == 0, result.output
        after = read_swarm(journal, workspace, batch["id"])
        assert after["coding_result_sealed"] and after["generation"] == 2
        assert after["members"][sibling["ordinal"] - 1] == sibling
        [verified_read] = read_receipts(journal, workspace, batch["id"], member=parked["ordinal"])
        assert verified_read["id"] == original_read["id"] and verified_read["confirmation"]
        assert accounting.count(delayed) >= 3
        before = [
            json.loads(invoke("trace", "show", str(path)).stdout)
            for path in dispatch_trace.with_name(dispatch_trace.name + ".workers").glob("*.jsonl")
        ]
        assert len(before) == 2
        [parked_capture] = [capture for capture in before if capture["worker"]["member"] == parked["ordinal"]]
        [sibling_capture] = [capture for capture in before if capture["worker"]["member"] == sibling["ordinal"]]
        assert all("reply_adoption" not in attempt for attempt in sibling_capture["provider_attempts"])
        [adoption] = [attempt["reply_adoption"] for attempt in parked_capture["provider_attempts"]
                      if "reply_adoption" in attempt]
        [successor_path] = resume_trace.with_name(resume_trace.name + ".workers").glob("*.jsonl")
        successor = json.loads(invoke("trace", "context", str(successor_path)).stdout)
        assert successor["earlier_reply_adoptions"] == [adoption]
    else:
        members = read_swarm(journal, workspace, batch["id"])["members"]
        assert [member["file_reads"] for member in members] == [{"confirmed": 1, "unconfirmed": 0}] * 2
    assert result.exit_code == 0, result.output
    if mode == "cutoff":
        frames = [json.loads(line) for line in result.stdout.splitlines()]
        [worker] = [frame for frame in frames if frame["type"] == "swarm.member.settled" and frame.get("output_truncated")]
        [closed] = [frame for frame in frames if frame["type"] == "swarm.turn.closed" and frame.get("output_truncated")]
        assert worker["ok"] is False and worker["ordinal"] == closed["ordinal"] == 1
        assert frames[-1]["result"]["response"] == "Both reviewers checked the file."
    else:
        assert json.loads(result.stdout)["response"] == "Both reviewers checked the file."
    attempts = json.loads(invoke("budget", "show", budget, "--attempts").stdout)["attempts"]
    assert (len(set(accounting)) if hold_worker_reply else len(accounting)) == len(wire) == len(attempts) == 6
    assert all(row["state"] == "settled" for row in attempts)
    assert sum(row["owner"].startswith("coding/") for row in attempts) == 2
    assert sum(row["owner"].startswith(f"swarm/{batch['id']}/") for row in attempts) == 4


@_NEEDS_FORK
@pytest.mark.parametrize("boundary", ["charged-draft", "published", "charged-proposal", "parent-resume"])
def test_foreground_swarm_recovers_a_saved_worker_reply(coding, router_script, monkeypatch, boundary):
    from llmcore.providers.manager import ProviderManager
    from llmcore.sessions.manager import SessionManager

    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_reads import read_receipts
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_streams import RecordedWorkerTurn
    from wairu.sessions.tool_dispatch import ToolDispatcher

    invoke, start, budget, source, wire, accounting, _ = coding
    with source.with_name("wairu.toml").open("a") as profile:
        profile.write("\n[wairu.subagents]\nmax_parallel=1\n")

    def tool(name, call_id, arguments):
        return 200, [({"tool_calls": [{"index": 0, "id": call_id, "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments),
        }}]}, "tool_calls")]

    def respond(body):
        feedback = [row for row in body["messages"] if row["role"] == "tool"]
        names = {row["function"]["name"] for row in body.get("tools", [])}
        if "agent_swarm" in names:
            if not feedback:
                return tool("agent_swarm", "swarm", {
                    "description": "Review the fixture", "prompt_template": "Inspect {{item}}.",
                    "items": ["fixture.py as first reviewer", "fixture.py as second reviewer"],
                })
            [returned] = feedback
            assert returned["tool_call_id"] == "swarm"
            report = json.loads(returned["content"])
            assert report["generation"] == 1
            assert len(report["members"]) == 2
            for member in report["members"]:
                assert member["ok"] and member["summary"] == "Line checked."
                assert member["tools_used"] == ["read_file_lines"]
            return 200, [({"content": "The reviewer checked the file."}, "stop")]
        args = {"path": "fixture.py", "offset": 1, "limit": 1}
        if not feedback:
            return tool("read_file_lines", "read", args)
        [returned] = feedback
        assert returned["tool_call_id"] == "read" and "answer = 0" in returned["content"]
        if boundary == "charged-proposal" and len(wire) == 5:
            return tool("read_file_lines", "read-again", args)
        return 200, [({"content": "Line checked. GOAL_COMPLETE"}, "stop")]

    router_script["respond"] = respond
    publish = SessionManager.save_session_if_input
    verify = ToolDispatcher._require_coding_settlement

    async def cut_before_publication(self, session, pin):
        if (len(wire) == 5 and session.id.startswith("swarm-")
                and any(message.role == "tool" for message in session.messages)):
            assert len(accounting) == 5
            os._exit(74)
        return await publish(self, session, pin)

    async def cut_after_publication(self, spend, receipts):
        await verify(self, spend, receipts)
        if len(wire) == 5 and isinstance(receipts, RecordedWorkerTurn) and receipts.provider_attempt["step"] == 1:
            assert len(accounting) == 5
            os._exit(74)

    command = tuple("agent_swarm,read_file_lines" if arg == "edit_file" else arg for arg in start[:-1])
    with monkeypatch.context() as cut:
        if boundary == "published":
            cut.setattr(ToolDispatcher, "_require_coding_settlement", cut_after_publication)
        else:
            cut.setattr(SessionManager, "save_session_if_input", cut_before_publication)
        runner = multiprocessing.get_context("fork").Process(
            target=invoke, args=("--swarm", *command, "Have a reviewer inspect fixture.py."),
        )
        runner.start()
        try:
            runner.join(90)
            assert runner.exitcode == 74
        finally:
            if runner.is_alive():
                runner.kill()
                runner.join(10)

    journal, workspace = default_journal(), str(Path.cwd())
    [stream] = journal.streams(workspace, "swarm")
    [parent] = journal.streams(workspace, "coding")
    batch = stream["id"]
    roster = read_swarm(journal, workspace, batch)
    [read] = read_receipts(journal, workspace, batch, member=2)
    sibling, pending = roster["members"]
    assert roster["state"] == "open" and pending["state"] == "started"
    assert sibling["state"] == "completed"
    assert read["confirmation"] is None
    ledger = BudgetLedger(journal, workspace)
    charges = ledger.status(budget, attempts=True)
    assert len(charges["attempts"]) == 5 and charges["held"] == 0
    assert all(row["state"] == "settled" for row in charges["attempts"])

    if boundary != "parent-resume":
        def unavailable(*args, **kwargs):
            pytest.fail("Offline settlement contacted a provider")

        with monkeypatch.context() as offline:
            offline.delenv("WAIRU_FIXTURE_TOOL_KEY")
            offline.setattr(ProviderManager, "_initialize_configured_provider", unavailable)
            offline.setitem(router_script, "respond", unavailable)
            offline.setitem(router_script, "on_catalog", unavailable)
            offline.setitem(router_script, "on_model_catalog", unavailable)
            offline.setitem(router_script, "on_accounting", unavailable)
            args = ("swarm", "resume", batch, "--generation", "1", "--settle", "--at", str(roster["through_seq"]))
            recovery = invoke("swarm", "recovery", batch)
            assert recovery.exit_code == 0, recovery.output
            if boundary != "published":
                [choice] = [row for row in json.loads(recovery.stdout)["choices"] if row["action"] == "check_saved_reply"]
                assert choice["members"] == [2] and choice["command"].split()[1:] == list(args)
            settled = invoke(*args)
            if boundary == "charged-proposal":
                assert settled.exit_code == 2 and "no saved worker results" in settled.output, settled.output
                assert ledger.status(budget, attempts=True) == charges
                assert read_swarm(journal, workspace, batch) == roster
                assert read_receipts(journal, workspace, batch, member=2) == [read]
                return
            assert settled.exit_code == 0, (settled.output, settled.exception)
            result = json.loads(settled.stdout)
            assert result["state"] == "completed" and result["generation"] == 1 and result["coding_result_sealed"]
            assert result["members"][0] == sibling
            assert result["members"][1]["result"]["summary"] == "Line checked."
            assert invoke(*args).stdout == settled.stdout
            receipts = CodingReceipts(journal, workspace, parent["id"])
            receipts.load()
            assert not receipts.results and not receipts.closed
            observed = ledger.status(budget, attempts=True)
            assert observed["settled"] == charges["settled"] and len(observed["attempts"]) == 5

    # Keep generation IDs unique across the fork. Only the parent may now call the provider.
    wire.extend([None] * 5)
    resumed = invoke(
        "--engine", "lite", "--model", f"router-fixture:{MODEL}", "--allowed-tools", "agent_swarm,read_file_lines",
        "--output-format", "json", "--resume-turn", parent["id"],
    )
    assert resumed.exit_code == 0, (resumed.output, resumed.exception)
    assert json.loads(resumed.stdout)["response"] == "The reviewer checked the file."
    assert len(wire) == 6 and accounting == ["gen-tool-fixture-6"]
    finished = read_swarm(journal, workspace, batch)
    assert finished["generation"] == 1 and finished["coding_result_sealed"]
    [confirmed] = read_receipts(journal, workspace, batch, member=2)
    assert confirmed["id"] == read["id"] and confirmed["confirmation"]
    after = ledger.status(budget, attempts=True)
    assert len(after["attempts"]) == 6 and all(row["state"] == "settled" for row in after["attempts"])
    assert sum(row["owner"].startswith(f"swarm/{batch}/") for row in after["attempts"]) == 4


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="requires a forked worker interruption")
def test_managed_openrouter_swarm_recovers_its_settled_read_proposal(coding, router_script, monkeypatch):
    from wairu.sessions.swarm_reads import read_receipts
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_streams import RecordedWorkerTurn
    from wairu.sessions.tool_dispatch import ToolDispatcher

    invoke, _, budget, source, wire, accounting, _ = coding
    command = ("swarm", "run", "--budget", budget, "--model", f"router-fixture:{MODEL}", "--task", "Inspect fixture.py.")

    def respond(body):
        if len(wire) == 1:
            arguments = json.dumps({"path": "fixture.py", "offset": 1, "limit": 1})
            return 200, [({"tool_calls": [{"index": 0, "id": "read", "type": "function",
                                           "function": {"name": "read_file_lines", "arguments": arguments}}]}, "tool_calls")]
        assert len(wire) == 2 and any(row.get("tool_call_id") == "read" for row in body["messages"])
        return 200, [({"content": "Read verified. GOAL_COMPLETE"}, "stop")]

    router_script["respond"] = respond
    context = multiprocessing.get_context("fork")
    saved = context.Event()
    observed = source.with_name("before-worker-cut.json")
    require = ToolDispatcher._require_coding_settlement

    async def interrupt(self, spend, receipts):
        await require(self, spend, receipts)
        assert isinstance(receipts, RecordedWorkerTurn) and len(wire) == len(accounting) == 1
        observed.write_text(json.dumps({"wire": wire, "accounting": accounting, "attempt": spend["attempt"]}))
        saved.set()
        await asyncio.Event().wait()

    with monkeypatch.context() as cut:
        cut.setattr(ToolDispatcher, "_require_coding_settlement", interrupt)
        process = context.Process(target=invoke, args=command)
        process.start()
        try:
            assert saved.wait(20), f"The worker did not save a settled proposal (exit {process.exitcode})"
        finally:
            if process.is_alive():
                process.kill()
            process.join(10)
    assert process.exitcode == -9
    stopped = json.loads(observed.read_text())
    wire.extend(stopped["wire"])
    accounting.extend(stopped["accounting"])
    journal, workspace = default_journal(), str(Path.cwd())
    [stream] = journal.streams(workspace, "swarm")
    batch = stream["id"]
    assert not read_receipts(journal, workspace, batch)

    attempt = stopped["attempt"]
    with journal.transaction(write=True) as db:
        db.execute("UPDATE spend_attempts SET receipt=json_set(receipt, '$.reported_fee_usd', '0.0000003565') "
                   "WHERE budget=? AND attempt=?", (budget, attempt))
    invoke("swarm", "resume", batch, "--generation", "1", "--member", "1")
    refused = read_swarm(journal, workspace, batch)
    assert len(wire) == len(accounting) == 1 and not read_receipts(journal, workspace, batch)
    assert refused["members"][0]["state"] == "failed" and "settlement" in refused["members"][0]["result"]["error"]
    with journal.transaction(write=True) as db:
        db.execute("UPDATE spend_attempts SET receipt=json_set(receipt, '$.reported_fee_usd', '0.0000003564') "
                   "WHERE budget=? AND attempt=?", (budget, attempt))
    resumed = invoke("swarm", "resume", batch, "--generation", str(refused["generation"]), "--member", "1")
    assert resumed.exit_code == 0, resumed.output
    completed = read_swarm(journal, workspace, batch)
    assert completed["members"][0]["state"] == "completed", completed["members"][0].get("result")
    [read] = read_receipts(journal, workspace, batch)
    assert read["confirmation"]["spend_attempt"] and len(wire) == len(accounting) == 2


@_NEEDS_FORK
@pytest.mark.parametrize("boundary", ["published", "charged-draft", "unsettled-draft", "charged-proposal"])
def test_managed_swarm_settles_a_charged_terminal_reply_offline(coding, router_script, monkeypatch, boundary):
    import inspect

    from llmcore.api import LLMCore
    from llmcore.providers.manager import ProviderManager
    from llmcore.sessions.manager import SessionManager

    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_reads import read_receipts
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_streams import RecordedWorkerTurn
    from wairu.sessions.tool_dispatch import ToolDispatcher

    recover = getattr(LLMCore, "recover_openrouter_native_completion", None)
    if boundary == "charged-draft" and (recover is None or "settled_only" not in inspect.signature(recover).parameters):
        pytest.skip("Requires provider-free recovery of settled OpenRouter drafts")
    invoke, _, budget, source, wire, accounting, _ = coding
    manifest = source.with_name("offline-review.json")
    manifest.write_text(json.dumps({
        "description": "Check the pinned line", "prompt_template": "Review {{item}}.",
        "items": ["fixture.py"], "model": f"router-fixture:{MODEL}",
        "member_required_reads": [[{"path": "fixture.py", "start": 1, "end": 1}]],
    }))

    def respond(body):
        if len(wire) == 1:
            call = {"index": 0, "id": "inspect", "type": "function", "function": {
                "name": "read_file_lines", "arguments": json.dumps({"path": "fixture.py", "offset": 1, "limit": 1}),
            }}
            return 200, [({"tool_calls": [call]}, "tool_calls")]
        [feedback] = [row for row in body["messages"] if row["role"] == "tool"]
        assert len(wire) == 2 and "answer = 0" in feedback["content"]
        if boundary == "charged-proposal":
            call = {"index": 0, "id": "inspect-again", "type": "function", "function": {
                "name": "read_file_lines", "arguments": json.dumps({"path": "fixture.py", "offset": 1, "limit": 1}),
            }}
            return 200, [({"tool_calls": [call]}, "tool_calls")]
        return 200, [({"content": "The pinned line is verified. GOAL_COMPLETE"}, "stop")]

    router_script["respond"] = respond
    require = ToolDispatcher._require_coding_settlement
    publish = SessionManager.save_session_if_input

    async def interrupt(self, spend, receipts):
        await require(self, spend, receipts)
        if isinstance(receipts, RecordedWorkerTurn) and receipts.provider_attempt["step"] == 1:
            assert len(wire) == len(accounting) == 2
            os._exit(74)

    async def interrupt_publication(self, session, pin):
        if session.id.startswith("swarm-") and any(message.role == "tool" for message in session.messages):
            assert len(wire) == len(accounting) == 2
            os._exit(74)
        return await publish(self, session, pin)

    def interrupt_accounting(generation):
        if generation == "gen-tool-fixture-2":
            assert len(wire) == len(accounting) == 2
            os._exit(74)

    with monkeypatch.context() as cut:
        if boundary == "unsettled-draft":
            router_script["on_accounting"] = interrupt_accounting
        elif boundary == "published":
            cut.setattr(ToolDispatcher, "_require_coding_settlement", interrupt)
        else:
            cut.setattr(SessionManager, "save_session_if_input", interrupt_publication)
        context = multiprocessing.get_context("fork")
        worker = context.Process(target=invoke, args=("swarm", "run", "--budget", budget, "--manifest", str(manifest)))
        worker.start()
        try:
            worker.join(90)
            assert worker.exitcode == 74
        finally:
            if worker.is_alive():
                worker.kill()
                worker.join(10)

    def unavailable(*args, **kwargs):
        raise AssertionError("Offline settlement contacted the serving or accounting provider")

    monkeypatch.delenv("WAIRU_FIXTURE_TOOL_KEY")
    monkeypatch.setattr(ProviderManager, "_initialize_configured_provider", unavailable)
    router_script.update(respond=unavailable, on_catalog=unavailable, on_model_catalog=unavailable, on_accounting=unavailable)
    journal, workspace = default_journal(), str(Path.cwd())
    [stream] = journal.streams(workspace, "swarm")
    roster = read_swarm(journal, workspace, stream["id"])
    [read] = read_receipts(journal, workspace, stream["id"])
    assert read["confirmation"] is None and roster["state"] == "open"
    ledger = BudgetLedger(journal, workspace)
    charges = ledger.status(budget, attempts=True)
    assert len(charges["attempts"]) == 2
    if boundary == "unsettled-draft":
        assert charges["settled"] == 357 and charges["held"] > 0
    else:
        assert charges["settled"] == 714 and charges["held"] == 0
    with journal.transaction() as db:
        drafts = db.execute("SELECT count(*) FROM openrouter_native_completions").fetchone()[0]
    assert drafts == int(boundary != "published")
    args = ("swarm", "resume", stream["id"], "--generation", "1", "--settle", "--at", str(roster["through_seq"]))
    recovery = invoke("swarm", "recovery", stream["id"])
    assert recovery.exit_code == 0, recovery.output
    offline = [choice for choice in json.loads(recovery.stdout)["choices"] if choice["action"] == "check_saved_reply"]
    if boundary in {"charged-draft", "charged-proposal"}:
        [choice] = offline
        assert choice["members"] == [1] and choice["retry_unknown"] is False
        assert choice["command"].split()[1:] == list(args)
    else:
        assert not offline
    settled = invoke(*args)
    if boundary in {"unsettled-draft", "charged-proposal"}:
        assert settled.exit_code == 2 and "unfinished results" in settled.output, (settled.output, settled.exception)
        assert ledger.status(budget, attempts=True) == charges
        assert read_swarm(journal, workspace, stream["id"]) == roster
        assert read_receipts(journal, workspace, stream["id"]) == [read]
        return
    assert settled.exit_code == 0, (settled.output, settled.exception)
    result = json.loads(settled.stdout)["members"][0]["result"]
    assert result["read_evidence"]["verified"] and result["summary"] == "The pinned line is verified."
    assert result["usage"]["reported_fees_usd"] == pytest.approx(0.0000007128)
    if boundary == "charged-draft":
        [draft] = [attempt for attempt in charges["attempts"] if attempt.get("completion_saved")]
        del draft["completion_saved"]
    with journal.transaction() as db:
        assert db.execute("SELECT count(*) FROM openrouter_native_completions").fetchone()[0] == 0
    assert ledger.status(budget, attempts=True) == charges
    assert invoke(*args).stdout == settled.stdout


@_NEEDS_FORK
def test_managed_swarm_retains_verified_findings_when_settling_a_correction_offline(coding, router_script, monkeypatch):
    from llmcore.providers.manager import ProviderManager

    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_streams import RecordedWorkerTurn
    from wairu.sessions.tool_dispatch import ToolDispatcher

    invoke, _, budget, source, wire, accounting, _ = coding
    quote = source.read_text().strip()
    manifest = source.with_name("offline-correction.json")
    manifest.write_text(json.dumps({
        "description": "Verify the assignment and its line number",
        "prompt_template": "Review {{item}}.",
        "items": ["fixture.py"], "model": f"router-fixture:{MODEL}",
        "member_required_reads": [[{"path": "fixture.py", "start": 1, "end": 1}]],
        "member_required_findings": [{"checks": [
            {"id": "location", "question": "What line contains the assignment?", "ranges": [1], "expected_value": 1},
            {"id": "value", "question": "What integer did the file assign?", "ranges": [1], "expected_value": 0},
        ], "correction_excerpt_bytes": 512}],
    }))

    def finding(key, value):
        return {"id": key, "claim": key, "value": value, "citation": {"range": 1, "line": 1, "quote": quote}}

    def respond(body):
        if len(wire) == 1:
            call = {"index": 0, "id": "inspect", "type": "function", "function": {
                "name": "read_file_lines", "arguments": json.dumps({"path": "fixture.py", "offset": 1, "limit": 1}),
            }}
            return 200, [({"tool_calls": [call]}, "tool_calls")]
        if len(wire) == 2:
            rows = [finding("location", 1), finding("value", 7)]
        else:
            assert len(wire) == 3 and "retains the already verified findings" in body["messages"][-1]["content"]
            rows = [finding("value", 0)]
        return 200, [({"content": json.dumps({"findings": rows}) + "\nGOAL_COMPLETE"}, "stop")]

    router_script["respond"] = respond
    verify = ToolDispatcher._require_coding_settlement

    async def stop_after_saved_correction(self, spend, receipts):
        await verify(self, spend, receipts)
        if isinstance(receipts, RecordedWorkerTurn) and receipts.iteration == 1:
            assert len(wire) == len(accounting) == 3
            os._exit(74)

    with monkeypatch.context() as cut:
        cut.setattr(ToolDispatcher, "_require_coding_settlement", stop_after_saved_correction)
        process = multiprocessing.get_context("fork").Process(
            target=invoke, args=("swarm", "run", "--budget", budget, "--manifest", str(manifest)),
        )
        process.start()
        try:
            process.join(90)
            assert process.exitcode == 74
        finally:
            if process.is_alive():
                process.kill()
                process.join(10)

    def unavailable(*args, **kwargs):
        pytest.fail("Offline findings settlement contacted a provider")

    monkeypatch.delenv("WAIRU_FIXTURE_TOOL_KEY")
    monkeypatch.setattr(ProviderManager, "_initialize_configured_provider", unavailable)
    router_script.update(respond=unavailable, on_catalog=unavailable, on_model_catalog=unavailable, on_accounting=unavailable)
    journal, workspace = default_journal(), str(Path.cwd())
    [stream] = journal.streams(workspace, "swarm")
    roster = read_swarm(journal, workspace, stream["id"])
    ledger = BudgetLedger(journal, workspace)
    charges = ledger.status(budget, attempts=True)
    assert len(charges["attempts"]) == 3 and charges["held"] == 0
    settled = invoke("swarm", "resume", stream["id"], "--generation", "1", "--settle", "--at", str(roster["through_seq"]))
    assert settled.exit_code == 0, (settled.output, settled.exception)
    result = json.loads(settled.stdout)["members"][0]["result"]
    assert result["iterations"] == 2 and result["ok"]
    assert [(row["id"], row["checked_value"]) for row in result["finding_evidence"]["findings"]] == [
        ("location", 1), ("value", 0),
    ]
    assert ledger.status(budget, attempts=True) == charges


@_NEEDS_FORK
@pytest.mark.parametrize("boundary", ["published", "charged-draft", "changed-checkout"])
def test_managed_swarm_publishes_a_checked_writer_offline(coding, router_script, monkeypatch, boundary):
    import subprocess
    import sys

    from llmcore.providers.manager import ProviderManager
    from llmcore.sessions.manager import SessionManager

    from wairu.plugins.text_edits import byte_revision
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_receipts import read_swarm
    from wairu.sessions.swarm_streams import RecordedWorkerTurn
    from wairu.sessions.tool_dispatch import ToolDispatcher

    invoke, _, budget, source, wire, accounting, _ = coding
    root = source.parent
    for command in (("init", "-qb", "main"), ("add", "fixture.py"), ("commit", "-qm", "Original file")):
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", *command],
                       cwd=root, check=True)
    checkout = root.with_name(root.name + "-writer")
    counter = root / "verify-count"
    expected = "answer = 1\n"
    checker = ("from pathlib import Path\n"
               f"with Path({str(counter)!r}).open('a') as count:\n    count.write('check\\n')\n"
               f"assert Path('fixture.py').read_text() == {expected!r}\n")
    profile = root / "checks.toml"
    profile.write_text(f'version=1\n[[checks]]\nname="candidate"\ntimeout_seconds=15\n'
                       f'argv={json.dumps([sys.executable, "-B", "-c", checker])}\n')
    created = invoke("worktree", "create", str(checkout), "--target", "main", "--owns", "fixture.py",
                     "--require-verification", "--verifier-profile", str(profile))
    assert created.exit_code == 0, (created.output, created.exception)
    assignment = json.loads(created.stdout)["assignment"]

    def respond(body):
        if len(wire) == 1:
            call = {"index": 0, "id": "edit", "type": "function", "function": {"name": "patch_file",
                    "arguments": json.dumps({"path": "fixture.py", "old_string": "answer = 0", "new_string": "answer = 1",
                                             "expected_revision": byte_revision(source.read_bytes())})}}
            return 200, [({"tool_calls": [call]}, "tool_calls")]
        assert len(wire) == 2
        [feedback] = [row for row in body["messages"] if row["role"] == "tool"]
        assert json.loads(feedback["content"])["draft_check"]["state"] == "passed"
        return 200, [({"content": "Updated and verified the assigned file. GOAL_COMPLETE"}, "stop")]

    router_script["respond"] = respond
    publish = SessionManager.save_session_if_input
    require = ToolDispatcher._require_coding_settlement

    async def cut_before_publish(self, session, pin):
        if session.id.startswith("swarm-") and session.messages[-1].content == "Updated and verified the assigned file. GOAL_COMPLETE":
            assert len(wire) == len(accounting) == 2 and counter.read_text() == "check\n"
            os._exit(74)
        return await publish(self, session, pin)

    async def cut_after_publish(self, spend, receipts):
        await require(self, spend, receipts)
        if isinstance(receipts, RecordedWorkerTurn) and receipts.provider_attempt["step"] == 1:
            assert len(wire) == len(accounting) == 2 and counter.read_text() == "check\n"
            os._exit(74)

    launch_log = root / "launch.log"

    def launch():
        result = invoke("swarm", "run", "--task", "Edit fixture.py and report the verified change.",
                        "--model", f"router-fixture:{MODEL}", "--budget", budget, "--worktree", f"1={assignment}",
                        "--draft-check", "1=candidate", "--require-edit", "1", "--require-edit-path", "1=fixture.py")
        launch_log.write_text(result.output)
        if result.exception and not isinstance(result.exception, SystemExit):
            raise result.exception
        raise SystemExit(result.exit_code)

    with monkeypatch.context() as cut:
        if boundary == "published":
            cut.setattr(ToolDispatcher, "_require_coding_settlement", cut_after_publish)
        else:
            cut.setattr(SessionManager, "save_session_if_input", cut_before_publish)
        process = multiprocessing.get_context("fork").Process(target=launch)
        process.start()
        try:
            process.join(100)
            assert process.exitcode == 74, launch_log.read_text() if launch_log.exists() else "Writer missed the cut"
        finally:
            if process.is_alive():
                process.kill()
                process.join(10)

    def unavailable(*args, **kwargs):
        pytest.fail("Offline settlement tried to use a provider")

    monkeypatch.delenv("WAIRU_FIXTURE_TOOL_KEY")
    monkeypatch.setattr(ProviderManager, "_initialize_configured_provider", unavailable)
    router_script.update(respond=unavailable, on_catalog=unavailable, on_model_catalog=unavailable, on_accounting=unavailable)
    journal, workspace = default_journal(), str(root)
    [stream] = journal.streams(workspace, "swarm")
    batch = stream["id"]
    roster = read_swarm(journal, workspace, batch)
    assert roster["state"] == "open" and roster["members"][0]["state"] == "started"
    ledger = BudgetLedger(journal, workspace)
    charges = ledger.status(budget, attempts=True)
    assert len(charges["attempts"]) == 2 and charges["settled"] == 714
    saved_file = checkout / "fixture.py"
    assert saved_file.read_text() == expected and source.read_text() == "answer = 0\n"
    settle = ("swarm", "resume", batch, "--generation", "1", "--settle", "--at", str(roster["through_seq"]))
    if boundary != "published":
        recovery = invoke("swarm", "recovery", batch)
        assert recovery.exit_code == 0, recovery.output
        [choice] = [row for row in json.loads(recovery.stdout)["choices"] if row["action"] == "check_saved_reply"]
        assert choice["members"] == [1] and choice["command"].split()[1:] == list(settle)
    if boundary == "changed-checkout":
        saved_file.write_text("answer = 2\n")
        refused = invoke(*settle)
        assert refused.exit_code == 2 and "Member 1" in refused.output and "verified revision" in refused.output
        assert ledger.status(budget, attempts=True) == charges
        assert read_swarm(journal, workspace, batch)["through_seq"] == roster["through_seq"]
        assert saved_file.read_text() == "answer = 2\n" and counter.read_text() == "check\n"
        saved_file.write_text(expected)

    settled = invoke(*settle)
    assert settled.exit_code == 0, (settled.output, settled.exception)
    completed = json.loads(settled.stdout)
    [writer] = completed["members"]
    result = writer["result"]
    assert completed["state"] == "completed" and writer["state"] == "completed"
    assert result["summary"] == "Updated and verified the assigned file."
    assert result["verified_draft"]["state"] == "passed" and result["transcript"]
    assert result["required_edits"]["status"] == "passed" and result["worktree_writes"] == 1
    assert result["required_edits"]["edits"][0]["path"] == "fixture.py"
    assert counter.read_text() == "check\n" and saved_file.read_text() == expected
    for attempt in charges["attempts"]:
        attempt.pop("completion_saved", None)
    assert ledger.status(budget, attempts=True) == charges
    assert invoke(*settle).stdout == settled.stdout
