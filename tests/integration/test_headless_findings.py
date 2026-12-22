"""Exercise findings enforcement using the actual native provider request path."""

import asyncio
import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from threading import Lock

import pytest


@pytest.mark.parametrize("mode", [
    "intact", "beginning", "middle", "end", "synthesis", "disabled", "range-too-large", "stale",
])
def test_darwin_findings_verify_only_evidence_delivered_by_the_shorter_retry(tmp_path, mode):
    from benchmarks import replacement as fixture
    from llmcore.context.native_input import measure_native_input
    from tests.integration.test_darwin_history_retry import hold_after_history_rejection
    from tests.integration.test_recorded_darwin import cut, invoke, profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    lines = [f"# Unrelated detail {index} " + "x" * 50 for index in range(17)]
    line = {"beginning": 1, "end": len(lines)}.get(mode, 9)
    should_verify = mode not in {"disabled", "range-too-large", "stale"}
    first, last = (1, len(lines)) if mode == "range-too-large" else (line, line)
    reader = "read_file_ranges" if mode == "middle" else "read_file_lines"
    retry_setting = "retry_finalize_history_iterations" if mode == "synthesis" else "retry_history_iterations"
    excerpt_setting = "retry_finalize_excerpt_chars" if mode == "synthesis" else "retry_excerpt_chars"
    lines[line - 1] = "answer = 42"
    source = ("\n".join(lines) + "\n").encode()
    (workspace / "source.py").write_bytes(source)
    (workspace / "other.py").write_text("# An earlier read outside the findings scope.\n")
    question = "Which integer is assigned to answer?"
    manifest = tmp_path / "findings.json"
    manifest.write_text(json.dumps({
        "ranges": [{"path": "source.py", "revision": "sha256:" + sha256(source).hexdigest(),
                    "start": first, "end": last}],
        "checks": [{"id": "value", "question": question, "ranges": [1], "expected_value": 42}],
    }))
    report = {"findings": [{"id": "value", "claim": "The line assigns an integer.", "value": 42,
                            "citation": {"range": 1, "line": line, "quote": "answer = 42"}}]}
    task = "Audit the source assignment and report the finding."
    barrier = tmp_path / "rejection-saved"
    provider = Script()
    proposals, rendered, projected_receipts = [], [], []

    def respond(wire):
        text = "\n".join(row["content"] or "" for row in wire["messages"])
        assert task in text
        if "strategic planning agent" in text:
            return "1. Read both files.\n2. Report the assignment."
        if "You are a reflective AI agent" in text:
            return "STEP_COMPLETED: no\nPROGRESS: 0.3"
        if len(proposals) < 2:
            path = "other.py" if not proposals else "source.py"
            proposals.append(path)
            arguments = {"path": path}
            return f"read-{len(proposals)}", reader, {"ranges": [arguments]} if mode == "middle" else arguments
        if not rendered:
            assert f"{line}|answer = 42" in text and "An earlier read" in text
            rendered.append(wire)
            return fixture.HttpFailure(
                400, {"code": "context_length_exceeded", "message": "The complete review evidence is too long."},
            )
        [original] = rendered
        assert "older_iterations_omitted" in text and "An earlier read" not in text
        assert all(new < old for new, old in zip(measure_native_input(wire), measure_native_input(original), strict=True))
        assert wire["messages"][:-1] == original["messages"][:-1]
        if mode == "intact":
            assert f"{line}|answer = 42" in text
        elif not should_verify:
            assert f"{line}|answer = 42" not in text and "source_read" not in text
        else:
            assert "Unrelated detail" not in text
            start = text.index('{"older_iterations_omitted":')
            history, _ = json.JSONDecoder().raw_decode(text[start:])
            [row] = history["recent_iterations"]
            content = row["tool_result"]["content"]
            projection = json.loads(content)
            assert len(content.encode()) <= 192 and row["tool_result"]["tool_call_id"] == "read-2"
            assert projection["lines"] == [{"range": 1, "line": line, "text": "answer = 42"}]
            projected_receipts.append(projection["source_read"])
        return json.dumps(report) if mode == "synthesis" else "Final Answer: " + json.dumps(report)

    provider.answer = respond
    with fixture.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        config = profile.read_text()
        if mode == "synthesis":
            config = config.replace("headless_max_iterations = 6", "headless_max_iterations = 3")
            config = config.replace("finalize_when_remaining = 0", "finalize_when_remaining = 1")
        config += f"{retry_setting} = 1\n"
        if mode == "disabled":
            config += "retry_preserve_finding_lines = false\n"
        if mode != "intact":
            config += f"[wairu.darwin.history_limits]\n{excerpt_setting} = 192\n"
        if mode == "middle":
            config += "\n[wairu.plugins.files]\nbatch_reads=true\n"
        profile.write_text(config)
        cli = [str(Path(sys.executable).with_name("wairu"))]
        turn = cut(workspace, env, profile, [
            "--engine", "darwin", "--tool-scope", reader, "--allowed-tools", reader,
            "--require-findings", str(manifest), "--findings-repairs", "0", "-p", task, "--output-format", "jsonl",
        ], barrier.is_file, cli=hold_after_history_rejection(barrier))
        assert not provider.failures
        before = len(provider.requests)
        changed = config.replace("retry_preserve_finding_lines = false\n", "").replace(f"{excerpt_setting} = 192\n", "")
        next_policy = json.dumps(mode == "disabled")
        profile.write_text(changed.replace(
            f"{retry_setting} = 1\n", f"{retry_setting} = 0\nretry_preserve_finding_lines = {next_policy}\n",
        ))
        manifest.unlink()
        if mode == "stale":
            (workspace / "source.py").write_bytes(source.replace(b"answer = 42", b"answer = 21"))
        result = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", cli=cli)
        if mode == "stale":
            assert result.returncode != 0 and not provider.failures, (result.stdout, result.stderr, provider.failures)
            assert "history_retry_changed" in result.stdout and len(provider.requests) == before
            return
        assert result.returncode == (0 if should_verify else 12), (result.stdout, result.stderr, provider.failures)
        assert not provider.failures and len(provider.requests) == before + 1
        payload = json.loads(result.stdout)
        assert payload["required_findings"]["observed_lines"] == int(should_verify)
        assert payload["required_findings"]["status"] == ("verified" if should_verify else "incomplete")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        batches = [event["body"]["findings_feedback"] for event in journal.events(str(workspace), "darwin-headless", turn)
                   if "findings_feedback" in event["body"]]
        assert len(batches) == int(should_verify)
        if projected_receipts:
            assert batches[0]["reads"] == projected_receipts
        replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", cli=cli)
        assert replay.returncode == result.returncode and json.loads(replay.stdout) == payload
        assert len(provider.requests) == before + 1


@pytest.mark.parametrize("mode", ["verified", "no-read", "correction"])
def test_darwin_requires_delivered_numbered_evidence_and_recovers_the_verdict(tmp_path, mode):
    from benchmarks import replacement as fixture
    from tests.integration.test_recorded_darwin import invoke, profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    content = b"# Source\nanswer = 42\n"
    (workspace / "source.py").write_bytes(content)
    question = "Which integer is assigned to answer?"
    contract = {
        "ranges": [{"path": "source.py", "revision": "sha256:" + sha256(content).hexdigest(), "start": 2, "end": 2}],
        "checks": [{"id": "value", "question": question, "ranges": [1], "expected_value": 42}],
    }
    prompt = "Review one source assignment."
    manifest = tmp_path / "findings.json"
    manifest.write_text(json.dumps(contract))
    provider = Script()
    reader = "read_file_ranges" if mode == "correction" else "read_file_lines"
    proposals = 0
    drafted = 0

    def respond(body):
        nonlocal proposals, drafted
        history = "\n".join(str(message["content"]) for message in body["messages"])
        assert prompt in history
        if "strategic planning agent" in history:
            return "1. Read the numbered source.\n2. Report the finding."
        if "You are a reflective AI agent" in history:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.8"
        assert question in history
        if not proposals and mode != "no-read":
            proposals += 1
            read = {"path": "source.py", "offset": 2, "limit": 1}
            return "numbered", reader, {"ranges": [read]} if reader == "read_file_ranges" else read
        value = 42
        if mode != "no-read":
            assert "2|answer = 42" in history
        if mode == "correction":
            if not drafted:
                value = 7
            else:
                assert "expected_value_mismatch" in history
                assert "required_findings_source_excerpts" in history
        drafted += 1
        answer = {"findings": [{"id": "value", "claim": "The source assigns an integer.", "value": value,
                                "citation": {"range": 1, "line": 2, "quote": "answer = 42"}}]}
        return "Final Answer: " + json.dumps(answer)

    provider.answer = respond
    host = """
import os
import sys
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

mode = sys.argv.pop(1)
save = DarwinRecording.checkpoint
async def stop(self, **kwargs):
    await save(self, **kwargs)
    fields = kwargs["extra"]
    boundary = "findings_deferral" in fields if mode == "correction" else fields.get("final_ready")
    if boundary:
        os._exit(74)
DarwinRecording.checkpoint = stop
main()
"""
    with fixture.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if reader == "read_file_ranges":
            profile.write_text(profile.read_text() + "\n[wairu.plugins.files]\nbatch_reads=true\n")
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        args = ["--engine", "darwin", "--tool-scope", reader, "--allowed-tools", reader,
                "--require-findings", str(manifest), "--findings-repairs", str(int(mode == "correction")),
                "-p", prompt, "--output-format", "jsonl"]
        code, expired, out, err = fixture.invoke(
            sys.executable, ["-B", "-c", host, mode, "--config", str(profile), *args], env, workspace, 90,
        )
        assert code == 74 and not expired and not provider.failures, (out, err, provider.failures)
        opened = next(row for line in out.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
        turn = opened["turn_id"]
        with manifest.open("w") as file:
            json.dump({**contract, "checks": [{**contract["checks"][0], "expected_value": 43}]}, file)
        refused = invoke(workspace, env, profile, "--resume-turn", turn, "--require-findings", str(manifest))
        assert refused.returncode != 0 and "originally recorded findings manifest" in refused.stderr
        manifest.unlink()
        before = len(provider.requests)
        result = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=90)
        expected = 12 if mode == "no-read" else 0
        assert result.returncode == expected and not provider.failures, (result.stdout, result.stderr, provider.failures)
        payload = json.loads(result.stdout)
        assert payload["findings_repair_attempts"] == int(mode == "correction")
        assert payload["required_findings"]["observed_lines"] == int(mode != "no-read")
        assert payload["required_findings"]["status"] == ("incomplete" if mode == "no-read" else "verified")
        assert payload["required_findings"]["issue_counts"] == ({"source_unavailable": 1} if mode == "no-read" else {})
        assert (len(provider.requests) > before) == (mode == "correction")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        events = journal.events(str(workspace), "darwin-headless", turn)
        assert sum("findings_feedback" in row["body"] for row in events) == int(mode != "no-read")
        settled = len(provider.requests)
        replay = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json")
        assert replay.returncode == expected and len(provider.requests) == settled
        assert json.loads(replay.stdout) == payload
        manifest.write_text(json.dumps(contract))
        verified = invoke(workspace, env, profile, "turn", "verify-findings", turn, str(manifest), "--json")
        assert verified.returncode == int(mode == "no-read") and len(provider.requests) == settled
        assert json.loads(verified.stdout) == payload["required_findings"]


@pytest.mark.parametrize("mode", ["direct", "disabled", "nested", "nested-no-child", "nested-followup"])
def test_darwin_can_verify_findings_from_exact_swarm_reads(tmp_path, mode):
    from benchmarks import replacement as fixture
    from tests.integration.test_recorded_darwin import invoke, profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.darwin_findings import (
        FINDINGS_SOURCE_EXCERPTS,
        FINDINGS_SWARM_EXCERPTS,
        FINDINGS_SWARM_GAPS,
        darwin_history_rows,
    )
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_reads import inspect_read_evidence, read_receipts

    nested = mode.startswith("nested")
    borrow_reads = mode != "disabled"
    followup = mode == "nested-followup"
    checked = mode in {"direct", "nested"} or followup
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    content = b"answer = 42\nWORKER_SCOPE_ONLY\n"
    missing = {"path": "source.py", "start": 3, "end": 3}
    if followup:
        content += b"other = 7\n"
    (workspace / "source.py").write_bytes(content)
    manifest = tmp_path / "findings.json"
    revision = "sha256:" + sha256(content).hexdigest()
    manifest.write_text(json.dumps({
        "ranges": [{"path": "source.py", "revision": revision, "start": 1, "end": 1},
                   *([{**missing, "revision": revision}] if followup else [])],
        "checks": [{"id": "value", "question": "Which integer is assigned?", "ranges": [1], "expected_value": 42},
                   *([{"id": "other", "question": "What is the other integer?", "ranges": [2], "expected_value": 7}]
                     if followup else [])],
        "join_numbered_fragments": False,
    }))
    prompt = "Audit one assignment with a checked reviewer."
    observed = []
    provider = Script()
    source_range = {"path": "source.py", "start": 1, "end": 2}

    def respond(body):
        messages = body["messages"]
        history = "\n".join(str(message["content"]) for message in messages)
        if nested and prompt not in history:
            if "Recover lead other." in history:
                if fixture.native_feedback(messages, "scoped-child"):
                    assert "other = 7" in history
                    return "The missing source was recovered. GOAL_COMPLETE"
                rejected = fixture.native_feedback(messages, "out-of-bounds-child")
                if rejected:
                    assert "Child source ranges must stay inside" in history
                return ("scoped-child" if rejected else "out-of-bounds-child"), "delegate_review", {
                    "description": "Recover the other assignment", "items": ["other"],
                    "prompt_template": "Recover child {{item}}.",
                    "member_required_reads": [[missing if rejected else {**missing, "start": 2}]],
                    "member_required_findings": [[{"id": "other", "question": "Quote the other assignment.",
                                                    "ranges": [1], "citation_literal": "7"}]],
                }
            if "Recover child other." in history:
                if fixture.native_feedback(messages, "other-read"):
                    assert "3|other = 7" in history and "WORKER_SCOPE_ONLY" not in history
                    report = {"findings": [{"id": "other", "claim": "The other assignment uses seven.",
                                            "citation": {"range": 1, "line": 3, "quote": "other = 7"}}]}
                    return json.dumps(report) + "\nGOAL_COMPLETE"
                return "other-read", "read_file_lines", {"path": "source.py"}
            if "Review lead lead." in history:
                if mode == "nested-no-child":
                    if fixture.native_feedback(messages, "lead-read"):
                        assert "1|answer = 42" in history
                        return "The source was checked. GOAL_COMPLETE"
                    return "lead-read", "read_file_lines", {"path": "source.py"}
                if fixture.native_feedback(messages, "delegate"):
                    assert "WORKER_SCOPE_ONLY" not in history
                    return "The source was checked. GOAL_COMPLETE"
                return "delegate", "delegate_review", {
                    "description": "Check the assignment", "items": ["answer"],
                    "prompt_template": "Check child {{item}}.", "member_required_reads": [[source_range]],
                    "member_required_findings": [[{"id": "line", "question": "Quote the assignment.",
                                                    "ranges": [1], "citation_literal": "42"}]],
                }
            if "Review lead observer." in history:
                return "Recorded the review scope. GOAL_COMPLETE"
            assert "Check child answer." in history
            if fixture.native_feedback(messages, "child-read"):
                assert "WORKER_SCOPE_ONLY" in history
                return json.dumps({"findings": [{"id": "line", "claim": "The line assigns an integer.",
                                                 "citation": {"range": 1, "line": 1, "quote": "answer = 42"}}]}) + "\nGOAL_COMPLETE"
            return "child-read", "read_file_lines", {"path": "source.py"}
        if "Review assignment answer." in history and prompt not in history:
            if any(message["role"] == "tool" for message in messages):
                assert "WORKER_SCOPE_ONLY" in history
                return "The source was checked. GOAL_COMPLETE"
            return "numbered", "read_file_lines", {"path": "source.py", "offset": 1, "limit": 2}
        assert prompt in history
        assert all(tool["function"]["name"] == "agent_swarm" for tool in body.get("tools", []))
        assert "WORKER_SCOPE_ONLY" not in history
        if "strategic planning agent" in history:
            return "1. Assign a source review. 2. Report the finding."
        if "You are a reflective AI agent" in history:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
        rows = list(darwin_history_rows(messages))
        if followup and (gaps := [row[FINDINGS_SWARM_GAPS] for row in rows if FINDINGS_SWARM_GAPS in row]):
            assert gaps[-1] == {"ranges": [missing], "omitted": 0}
            properties = body["tools"][0]["function"]["parameters"]["properties"]
            assert "nested_read_targets" in properties and properties["items"]["minItems"] == 1
            rejected = "Supply nested_read_targets limited to uncovered lines" in history
            return ("recover" if rejected else "redundant"), "agent_swarm", {
                "description": "Recover missing source", "items": ["other"],
                "prompt_template": "Recover lead {{item}}.",
                "nested_read_targets": [missing if rejected else {**missing, "start": 1}],
            }
        if "The source was checked." not in history:
            if nested:
                assert "For nested findings, give leads" in history
                return "review", "agent_swarm", {"description": "Review one exact assignment",
                                                 "items": ["lead", "observer"], "prompt_template": "Review lead {{item}}."}
            return "review", "agent_swarm", {
                "description": "Read the numbered assignment", "items": ["answer"],
                "prompt_template": "Review assignment {{item}}.",
                "member_required_reads": [[source_range]],
            }
        excerpts = [row[FINDINGS_SWARM_EXCERPTS]["rows"] for row in rows if FINDINGS_SWARM_EXCERPTS in row]
        if followup:
            assert excerpts == [[{"range": 2, "line": 3, "text": "other = 7"}]]
            carried = [source for row in rows for source in row.get(FINDINGS_SOURCE_EXCERPTS, {}).get("rows", [])]
            assert carried == [{"range": 1, "line": 1, "text": "answer = 42", "complete_line": True}]
        else:
            assert excerpts == ([[{"range": 1, "line": 1, "text": "answer = 42"}]] if checked else [])
        if nested and checked:
            assert not body.get("tools")
        observed.extend(excerpts)
        report = json.dumps({
            "findings": [{"id": "value", "claim": "The source assigns an integer.", "value": 42,
                          "citation": {"range": 1, "line": 1, "quote": "answer = 42"}},
                         *([{"id": "other", "claim": "The other assignment uses seven.", "value": 7,
                             "citation": {"range": 2, "line": 3, "quote": "other = 7"}}] if followup else [])],
        })
        return "Final Answer: " + (f"```json\n{report}\n```\n\nEnd of review." if nested else report)

    provider.answer = respond
    host = """
import os
from wairu.cli.main import main
from wairu.sessions.darwin_recording import DarwinRecording

cut = os.environ.get("CUT_SWARM_FINDINGS") == "1"
save = DarwinRecording.checkpoint
async def stop(self, **kwargs):
    await save(self, **kwargs)
    if cut and kwargs["extra"].get("final_ready"):
        os._exit(74)
DarwinRecording.checkpoint = stop
main()
"""
    with fixture.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        profile.write_text(profile.read_text().replace("[wairu.protocol]\n",
                                                       "[wairu.protocol]\nheadless_findings_from_swarm=true\n"))
        with profile.open("a") as file:
            file.write(f'\n[wairu.subagents]\nmax_iterations_per_child={3 if followup else 2}\nallow_tools=["read_file_lines"]\n'
                       f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(workspace))}]\n')
        args = ["--engine", "darwin", "--swarm", "--swarm-max-batches", "2" if followup else "1",
                "--tool-scope", "agent_swarm", "--allowed-tools", "agent_swarm", "--require-findings", str(manifest),
                "--findings-repairs", "0", "--findings-from-swarm" if borrow_reads else "--no-findings-from-swarm",
                "-p", prompt, "--output-format", "jsonl"]
        if nested:
            args.extend(["--swarm-nested-reviewers", "1", "--swarm-nested-depth", "1", "--swarm-require-nested-reads",
                         "--swarm-route", f"deepseek:{fixture.MODEL}"])
            refused = invoke(workspace, env, profile, *args)
            assert refused.returncode and "Nested Swarm reviewers require --swarm-budget" in refused.stderr
            created = invoke(workspace, env, profile, "budget", "create", "--usd", "1", "--max-output-tokens", "420")
            assert created.returncode == 0, created.stderr
            args.extend(["--swarm-budget", json.loads(created.stdout)["budget_id"]])
        elif borrow_reads:
            refused = invoke(workspace, env, profile, *args)
            assert refused.returncode and "require --swarm and --swarm-require-reads" in refused.stdout + refused.stderr
        if not nested:
            args.append("--swarm-require-reads")
        assert not provider.requests
        code, expired, out, err = fixture.invoke(
            sys.executable, ["-B", "-c", host, "--config", str(profile), *args],
            {**env, "CUT_SWARM_FINDINGS": str(int(checked))}, workspace, 90,
        )
        assert code == (74 if checked else 12) and not expired and not provider.failures, (
            out, err, provider.failures,
        )
        assert bool(observed) == checked
        turn = next(row["turn_id"] for line in out.splitlines() if (row := json.loads(line))["type"] == "turn.opened")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        events = journal.events(str(workspace), "darwin-headless", turn)
        if nested:
            scope = events[0]["body"]["swarm_scope"]
            assert scope["nested_read_policy"] == "required" and scope["nested_reviewers"] == 1
            assert scope["nested_findings_policy"]["require_opening_read"] and scope["nested_worker_system"]
            assert events[0]["body"]["darwin_findings"]["from_nested_swarm"]
            assert events[0]["body"]["darwin_findings"]["synthesize_when_covered"]
        receipts = [event for event in events if "findings_feedback" in event["body"]]
        assert len(receipts) == int(checked) + int(followup)
        if checked:
            feedback = receipts[0]["body"]["findings_feedback"]
            assert not feedback["reads"]
            [row] = feedback["swarm_reads"]
            assert (row["range"], row["line"], row["text"]) == (1, 1, "answer = 42")
            [worker_read_id] = row["read_receipts"]
            source_batch = row["source_batch_id"] if nested else row["batch_id"]
            archive = inspect_read_evidence(journal, str(workspace), source_batch, worker_read_id, member=row["member"])
            assert archive["status"] == "verified" and archive["lines"] == ["1|answer = 42", "2|WORKER_SCOPE_ONLY"]
            (workspace / "source.py").write_text("answer = 43\n")
            if nested:
                profile.write_text(profile.read_text().replace('[wairu.subagents]\n', '[wairu.subagents]\n'
                                                               'nested_findings=false\nnested_read_policy="off"\n'
                                                               'nested_read_targets=false\n'))
        if followup:
            assert events[0]["body"]["darwin_findings"]["target_nested_gaps"]
            [recovered] = receipts[1]["body"]["findings_feedback"]["swarm_reads"]
            assert recovered["batch_id"] != row["batch_id"]
            assert (recovered["range"], recovered["line"], recovered["text"]) == (2, 3, "other = 7")
            batches = [journal.events(str(workspace), "swarm", stream["id"])[0]["body"]
                       for stream in journal.streams(str(workspace), "swarm")]
            assert len(batches) == 4
            assert [batch["nested_read_targets"] for batch in batches if "nested_read_targets" in batch] == [[missing]]
            requests_before = len(provider.requests)
            usage = json.loads(invoke(workspace, env, profile, "turn", "usage", turn, "--json").stdout)
            assert usage["scope"] == "headless" and usage["swarm"]["batches"] == 4
            assert usage["swarm"]["roots"] == [row["batch_id"], recovered["batch_id"]]
            children = [json.loads(invoke(workspace, env, profile, "swarm", "usage", batch, "--tree").stdout)
                        for batch in usage["swarm"]["roots"]]
            assert usage["swarm"]["spending_unit"] == "nanoUSD"
            assert usage["swarm"]["spending"]["settled"] == sum(child["settled"] for child in children)
            assert usage["swarm"]["usage_entries"] == sum(child["usage_entries"] for child in children)
            assert len(provider.requests) == requests_before
        before = len(provider.requests)
        reopened = invoke(workspace, env, profile, "--resume-turn", turn, "--output-format", "json", timeout=90)
        assert reopened.returncode == (0 if checked else 12) and not provider.failures, (
            reopened.stdout, reopened.stderr, provider.failures,
        )
        assert len(provider.requests) == before
        verdict = json.loads(reopened.stdout)["required_findings"]
        assert verdict["status"] == ("verified" if checked else "incomplete")
        assert verdict["observed_lines"] == int(checked) + int(followup)
        if mode == "nested-no-child":
            assert verdict["issue_counts"] == {"source_unavailable": 1}
            [root] = journal.streams(str(workspace), "swarm")
            [read] = read_receipts(journal, str(workspace), root["id"])
            archived = inspect_read_evidence(journal, str(workspace), root["id"], read["id"], member=read["member"])
            assert archived["status"] == "verified" and "1|answer = 42" in archived["lines"]
        verified = invoke(workspace, env, profile, "turn", "verify-findings", turn, str(manifest), "--json")
        assert verified.returncode == int(not checked) and json.loads(verified.stdout) == verdict
        assert len(provider.requests) == before


def test_guarded_lite_headless_swarm_launches_nested_reviewers(tmp_path):
    from benchmarks import replacement as fixture
    from tests.integration.test_recorded_darwin import invoke, profile_for
    from tests.integration.test_repl_route_picker import Script
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_receipts import read_swarm

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "source.py").write_text("answer = 42\n")
    provider = Script()

    def respond(body):
        messages = body["messages"]
        history = "\n".join(str(message["content"]) for message in messages)
        if "Review child answer." in history:
            if fixture.native_feedback(messages, "source"):
                assert "1|answer = 42" in history
                return "Verified the source. GOAL_COMPLETE"
            return "source", "read_file_lines", {"path": "source.py"}
        if "Review leader." in history:
            if fixture.native_feedback(messages, "delegate"):
                assert "Verified the source." in history
                return "Verified the child review. GOAL_COMPLETE"
            return "delegate", "delegate_review", {
                "description": "Review the assignment", "items": ["answer"], "prompt_template": "Review child {{item}}.",
                "member_required_reads": [[{"path": "source.py", "start": 1, "end": 1}]],
            }
        if "Review observer." in history:
            return "Recorded the review scope. GOAL_COMPLETE"
        if fixture.native_feedback(messages, "root"):
            assert "Verified the child review." in history
            return "The two reviews completed."
        return "root", "agent_swarm", {"description": "Delegate the assignment", "items": ["leader", "observer"],
                                       "prompt_template": "Review {{item}}."}

    provider.answer = respond
    with fixture.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        created = invoke(workspace, env, profile, "budget", "create", "--usd", "1", "--max-output-tokens", "420")
        assert created.returncode == 0, created.stderr
        budget = json.loads(created.stdout)["budget_id"]
        completed = invoke(workspace, env, profile, "--engine", "lite", "--budget", budget,
                           "--provider", "deepseek", "--model", fixture.MODEL, "--swarm", "--swarm-nested-reviewers", "1",
                           "--swarm-require-nested-reads", "--tool-scope", "agent_swarm", "--allowed-tools", "agent_swarm",
                           "-p", "Delegate this source inspection.", "--output-format", "json", timeout=85)
        assert completed.returncode == 0 and not provider.failures, (completed.stdout, completed.stderr, provider.failures)
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    [child, root] = journal.streams(str(workspace), "swarm")
    result = read_swarm(journal, str(workspace), child["id"])
    assert result["members"][0]["result"]["read_evidence"]["verified"]
    assert result["members"][0]["result"]["summary"] == "Verified the source."
    assert read_swarm(journal, str(workspace), root["id"])["state"] == "completed"


@pytest.mark.parametrize(("output_format", "expected", "repairs", "blank", "structured", "exit_code"), [
    ("json", 2, 0, False, False, 0), ("jsonl", 3, 0, False, False, 12),
    ("jsonl", 2, 1, False, False, 0), ("jsonl", 2, 1, True, False, 0),
    ("jsonl", 2, 1, False, True, 0),
    ("jsonl", "42", 0, False, False, 0),
], ids=["buffered", "wrong-value", "corrected", "empty-redraft", "after-schema-repair", "citation-literal"])
def test_headless_findings_publish_from_returned_source_and_replay(
    tmp_path, output_format, expected, repairs, blank, structured, exit_code,
):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    source = b"prior line\nanswer = 42\n"
    (workspace / "source.py").write_bytes(source)
    citation_only = isinstance(expected, str)
    check_key = "citation_literal" if citation_only else "expected_value"
    question = "Cite the value assigned to answer." if citation_only else "What line defines answer?"
    contract = {
        "ranges": [{"path": "source.py", "revision": "sha256:" + sha256(source).hexdigest(), "start": 2, "end": 2}],
        "checks": [{"id": "line", "question": question, "ranges": [1], check_key: expected}],
    }
    manifest = tmp_path / "findings.json"
    response = {"findings": [{"id": "line", "claim": "The assignment is on line two.",
                              "citation": {"range": 1, "line": 2, "quote": "answer = 42"}}]}
    if not citation_only:
        response["findings"][0]["value"] = 2
    if repairs:
        contract["checks"].append({"id": "definition", "question": "What is assigned?", "ranges": [1], "literal": "answer = 42"})
        response["findings"].append({"id": "definition", "claim": "The assignment.",
                                     "value": "answer = 42", "citation": {"range": 1, "line": 2, "quote": "answer = 42"}})
    manifest.write_text(json.dumps(contract))
    schema_options = []
    if structured:
        schema = tmp_path / "schema.json"
        schema.write_text(json.dumps({"type": "object", "properties": {"findings": {"type": "array"}},
                                      "required": ["findings"], "additionalProperties": False}))
        schema_options = ["--response-schema", str(schema)]
    draft_request = 3 if structured else 2

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            request = len(self.requests)
            assert question in body["messages"][0]["content"]
            if request == 1:
                return "numbered", "read_file_lines", {"path": "source.py", "offset": 2, "limit": 1}
            if request == 2:
                _, feedback = fixture.native_feedback(body["messages"], "numbered")
                assert json.loads(feedback[1])["lines"] == ["2|answer = 42"]
                if structured:
                    return "The assignment is on line two."
            if request == draft_request and repairs:
                return json.dumps(response).replace('"value": 2', '"value": 7')
            prompt = body["messages"][-1]["content"]
            if request == draft_request + 1:
                assert repairs and not body.get("tools")
                assert "expected_value_mismatch" in prompt and "Recompute" in prompt
                assert '"text":"answer = 42"' in prompt
                assert '"value":2' not in prompt and '"value": 2' not in prompt
                if blank:
                    return ""
            elif request > draft_request + 1:
                assert request == draft_request + 2 and blank and not body.get("tools")
                assert "findings correction returned no complete answer" in prompt
            if repairs:
                return json.dumps(response).replace('"The assignment."', '"Changed a verified finding."')
            return json.dumps(response)

    entry = ["-c", "from wairu.cli.main import main; main()"]
    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add
async def stop(self, kind, *args, **body):
    await add(self, kind, *args, **body)
    if (kind == 'findings.repair_requested' if REPAIRS else kind == 'attempt.settled' and body['step'] == 1):
        os._exit(74)

CodingReceipts.add = stop
main()
""".replace("REPAIRS", str(repairs))
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        config = Path(flags[1])
        config.write_text(config.read_text().replace('[providers.deepseek]', '[providers.openrouter]')
                          .replace('default_provider="deepseek"', 'default_provider="openrouter"'))
        common = [*flags[:2], "--model", f"openrouter:{fixture.MODEL}", "--allowed-tools", "read_file_lines",
                  "--max-tool-rounds", "1",
                  "--output-format", output_format]
        repair_options = [] if repairs else ["--findings-repairs", "0"]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", crash, *common, "--require-findings", str(manifest),
                             *repair_options, *schema_options, "-p", "Audit the source."],
            env, workspace, 40,
        )
        assert code == 74 and not expired and not script.failures, (output, error, script.failures)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        resume = ["--resume-turn", stream["id"]]
        assert len(script.requests) == draft_request
        if output_format == "json":
            from wairu.sessions.coding_receipts import CodingReceipts
            from wairu.sessions.tool_outcomes import TOOL_SYNTHESIS_EMPTY
            from wairu.sessions.turn_findings import read_required_turn_findings

            turn = CodingReceipts(journal, str(workspace), stream["id"])
            turn.load()
            tail = turn.tail
            payload = {"response": json.dumps(response), "tool_stop": TOOL_SYNTHESIS_EMPTY,
                       "findings_repair_attempts": 0}
            payload["required_findings"] = read_required_turn_findings(turn, payload)
            with pytest.raises(ValueError, match="differs from the tool failure receipt"):
                asyncio.run(turn.add("turn.closed", "", **payload))
            turn.load()
            assert turn.tail == tail and turn.closed is None
        contract["checks"][0][check_key] = "99" if citation_only else 99
        manifest.write_text(json.dumps(contract))
        code, expired, output, error = fixture.invoke(
            sys.executable, [*entry, *common, *resume, "--require-findings", str(manifest)], env, workspace, 40,
        )
        assert code == 1 and not expired and b"originally recorded findings manifest" in output + error
        manifest.unlink()
        verdicts = []
        for replayed in (False, True):
            code, expired, output, error = fixture.invoke(sys.executable, [*entry, *common, *resume], env, workspace, 40)
            assert code == exit_code and not expired, (output, error)
            result = json.loads(output.splitlines()[-1])
            if output_format == "jsonl":
                assert result["replayed"] is replayed
                assert result["status"] == ("required_findings_missing" if exit_code else "ok")
                result = result["result"]
            assert json.loads(result["response"]) == response
            assert result["findings_repair_attempts"] == repairs
            if structured:
                assert result["response_validation"]["repair_attempts"] == 1
            verdict = result["required_findings"]
            assert verdict["observed_lines"] == 1
            assert verdict["status"] == ("verified" if not exit_code else "incomplete")
            assert verdict["issue_counts"] == ({"expected_value_mismatch": 1} if exit_code else {})
            if citation_only:
                [checked] = verdict["report"]["findings"]
                assert checked["value"] == "42"
                assert checked["literal_extraction"] == {"line_byte_offset": 9, "line_byte_end": 11}
            verdicts.append(verdict)
        assert not script.failures and len(script.requests) == draft_request + repairs + blank and verdicts[0] == verdicts[1]
        if output_format == "json":
            turn.load()
            tail = turn.tail
            asyncio.run(turn.add("turn.closed", "", **turn.closed))
            assert turn.tail == tail


def test_headless_findings_recover_a_citation_across_observed_pages(tmp_path):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import SessionJournal

    checkout = tmp_path / "checkout"
    checkout.mkdir()
    path = checkout / "settings.txt"
    literal = "enabled=true"
    line = f"café; mode=x; {literal}; retained"
    source = f"{line}\n".encode()
    path.write_bytes(source)
    revision = "sha256:" + sha256(source).hexdigest()
    manifest = tmp_path / "findings.json"
    checks = [{"id": "enabled", "question": "What is the exact enable setting?", "ranges": [1], "literal": literal}]
    contract = {"ranges": [{"path": path.name, "revision": revision, "start": 1, "end": 1}], "checks": checks}
    manifest.write_text(json.dumps(contract))
    response = {"findings": [{"id": "enabled", "claim": "Enabled is true.", "value": literal,
                              "citation": {"range": 1, "line": 1, "quote": literal,
                                           "byte_offset": len(line[:line.index(literal)].encode())}}]}

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests)
            if step == 1:
                return "prefix", "read_file_lines", {"path": path.name, "limit": 1, "max_chars": 22}
            if step == 2:
                _, feedback = fixture.native_feedback(body["messages"], "prefix")
                page = json.loads(feedback[1])
                assert page["lines"] == ["1|" + line[:20]] and page["revision"] == revision
                [cue] = [line for message in body["messages"] if message["role"] == "user"
                         for line in message["content"].splitlines()
                         if line.startswith("The numbered source page stopped mid-line.")]
                arguments = json.loads(cue.split("continuation arguments: ", 1)[1])
                assert arguments == {**page["next_read"], "path": path.name}
                return "suffix", "read_file_lines", arguments
            assert step == 3
            _, feedback = fixture.native_feedback(body["messages"], "suffix")
            page = json.loads(feedback[1])
            assert page["lines"] == ["1|" + line[20:]] and not page.get("next_read")
            assert all("The numbered source page stopped mid-line." not in message.get("content", "")
                       for message in body["messages"] if message["role"] == "user")
            [joined] = [json.loads(item) for message in body["messages"] if message["role"] == "user"
                        and "Joined numbered source excerpts" in message["content"]
                        for item in message["content"].splitlines() if item.startswith('{"range"')]
            assert joined == {"range": 1, "line": 1, "text": line, "complete_line": True}
            return json.dumps(response)

    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.coding_receipts import CodingReceipts

add = CodingReceipts.add
async def stop(self, kind, *args, **body):
    await add(self, kind, *args, **body)
    if kind == "tool.result" and body["step"] == 0 and os.environ.get("WAIRU_TEST_CUT_FRAGMENT"):
        os._exit(73)
    if kind == "tool.result" and body["step"] == 1 and os.environ.get("WAIRU_TEST_CUT_SUFFIX"):
        os._exit(75)
    if kind == "attempt.settled" and body["step"] == 2:
        os._exit(74)
CodingReceipts.add = stop
main()
"""
    entry = Path(sys.executable).with_name("wairu")
    script = Script()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if source_path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = source_path
        config = Path(flags[1])
        config.write_text(config.read_text().replace('[providers.deepseek]', '[providers.openrouter]')
                          .replace('default_provider="deepseek"', 'default_provider="openrouter"'))
        common = [*flags[:2], "--model", f"openrouter:{fixture.MODEL}", "--allowed-tools", "read_file_lines",
                  "--max-tool-rounds", "2", "--findings-repairs", "0", "--output-format", "json"]
        launch = [*common, "--require-findings", str(manifest), "-p", "Audit the recorded source."]
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", crash, *launch], {**env, "WAIRU_TEST_CUT_FRAGMENT": "1"}, checkout, 45,
        )
        assert code == 73 and not expired and not script.failures and len(script.requests) == 1, (output, error)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(checkout), "coding")
        resumed = [*common, "--resume-turn", stream["id"]]
        with config.open("a") as file:
            file.write("numbered_read_guidance=false\nheadless_findings_synthesis_excerpt_bytes=0\n")
        code, expired, output, error = fixture.invoke(
            sys.executable, ["-c", crash, *resumed], {**env, "WAIRU_TEST_CUT_SUFFIX": "1"}, checkout, 45,
        )
        assert code == 75 and not expired and not script.failures and len(script.requests) == 2, (output, error)
        code, expired, output, error = fixture.invoke(sys.executable, ["-c", crash, *resumed], env, checkout, 45)
        assert code == 74 and not expired and not script.failures, (output, error, script.failures)
        assert len(script.requests) == 3
        path.write_text("unrelated live content\n")
        manifest.write_text(json.dumps({**contract, "join_numbered_fragments": False}))
        code, expired, output, error = fixture.invoke(entry, [*resumed, "--require-findings", str(manifest)],
                                                      env, checkout, 45)
        assert code == 1 and not expired and b"originally recorded findings manifest" in output + error
        for _ in range(2):
            code, expired, output, error = fixture.invoke(entry, resumed, env, checkout, 45)
            assert code == 0 and not expired, (output, error)
            result = json.loads(output)
            verified = result["required_findings"]
            assert verified["verified"] == verified["observed_lines"] == 1
            [finding] = verified["report"]["findings"]
            assert len(finding["read_receipts"]) == 2
            assert finding["line_byte_offset"] == response["findings"][0]["citation"]["byte_offset"]
        assert len(script.requests) == 3 and not script.failures

    inspect = [*flags[:2], "turn", "verify-findings", stream["id"], str(manifest), "--json"]
    for settings, expected_code in (({"join_numbered_fragments": True}, 0), ({"join_numbered_fragments": False}, 1)):
        manifest.write_text(json.dumps({**contract, **settings}))
        code, expired, output, error = fixture.invoke(entry, inspect, env, checkout, 45)
        assert code == expected_code and not expired, (output, error)
        verdict = json.loads(output)
        assert verdict["verified"] == verdict["observed_lines"] == int(expected_code == 0)
