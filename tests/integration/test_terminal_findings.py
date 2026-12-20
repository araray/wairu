"""Use the normal terminal command, native Swarm and saved findings view."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_recorded_darwin import invoke, profile_for
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.darwin_findings import (
    FINDINGS_SOURCE_EXCERPTS,
    FINDINGS_SWARM_EXCERPTS,
    FINDINGS_SWARM_GAPS,
    darwin_history_rows,
)
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_view import project_swarm_view
from wairu.sessions.trace_catalog import recorded_worker_captures


@pytest.mark.parametrize("mode", ["avui-swarm", "avui-partial", "avui-followup", "avui-nested", "avui-nested-wrong",
                                  "avui-nested-deep", "avui-nested-followup",
                                  "classic-direct", "classic-unsupported"])
def test_terminal_darwin_findings(tmp_path, monkeypatch, mode):
    swarm = mode.startswith("avui-")
    nested = mode.startswith("avui-nested")
    deep = mode == "avui-nested-deep"
    partial = mode == "avui-partial"
    nested_followup = mode == "avui-nested-followup"
    followup = mode == "avui-followup" or nested_followup
    checked = mode not in {"classic-unsupported", "avui-nested-wrong"}
    if swarm:
        pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    content = b"answer = 42\n"
    if followup:
        content += b"status = 'ready'\n"
    if followup and not nested:
        content += b"# end\n"
    if nested:
        content += b"Unassigned source line.\n"
    source = workspace / "source.py"
    source.write_bytes(content)
    manifest = workspace / "audit scope.json"
    indices = [1, 2, 3] if followup and not nested else [1, 2] if nested else [1]
    manifest_range = {"path": "source.py", "revision": "sha256:" + sha256(content).hexdigest(), "start": 1, "end": indices[-1]}
    second_check = {"id": "status", "question": "Which status is assigned?", "ranges": [1], "expected_value": "ready"}
    checks = [{"id": "answer", "question": "Which integer is assigned?", "ranges": [1], "expected_value": 42}]
    if followup:
        checks.append(second_check)
    manifest.write_text(json.dumps({"ranges": [manifest_range], "checks": checks}))
    prompt = "Check the assignment. Preserve the author's wording."
    provider = Script()

    def interval(first, last=None):
        return {"path": "source.py", "start": first, "end": last if last is not None else first}

    def swarm_call(description, items, ranges):
        return "review", "agent_swarm", {
            "description": description, "items": items, "prompt_template": "Read the assignment {{item}}.",
            "member_required_reads": [[row] for row in ranges],
        }

    checked_child = {
        "description": "Check the exact assignment", "prompt_template": "Check child {{item}}.",
        "items": ["answer"], "member_required_reads": [[interval(1, 1 if nested_followup else 2)]],
        "member_required_findings": [[{"id": "child-answer", "question": "Quote the assignment.",
                                       "ranges": [1], "citation_literal": "42"}]],
    }

    def answer(body):
        messages = body["messages"]
        text = "\n".join(str(message["content"]) for message in messages)
        if replacement.TITLE in text:
            return "Check the assignment"
        if prompt not in text:
            if nested:
                tools = {tool["function"]["name"] for tool in body.get("tools", [])}
                if "Recover lead status." in text:
                    if replacement.native_feedback(messages, "delegate-status"):
                        assert "status = 'ready'" in text
                        return "The missing child check settled. GOAL_COMPLETE"
                    return "delegate-status", "delegate_review", {
                        **checked_child, "items": ["status"], "member_required_reads": [[interval(2)]],
                        "member_required_findings": [[{"id": "child-status", "question": "Quote the status.",
                                                       "ranges": [1], "citation_literal": "ready"}]],
                    }
                if "Lead the review lead." in text:
                    if replacement.native_feedback(messages, "delegate"):
                        assert "Unassigned source line" not in text
                        return "Nested checks settled. GOAL_COMPLETE"
                    assert "delegate_review" in tools
                    if deep:
                        return "delegate", "delegate_review", {"description": "Check the branch handoff",
                                                               "prompt_template": "Check child {{item}}.",
                                                               "items": ["branch"], "member_required_reads": [[interval(2)]]}
                    return "delegate", "delegate_review", checked_child
                if "Lead the review observer." in text:
                    return "Independent observer complete. GOAL_COMPLETE"
                if "Check child branch." in text:
                    if replacement.native_feedback(messages, "branch-delegate"):
                        return "Branch checks settled. GOAL_COMPLETE"
                    if not replacement.native_feedback(messages, "branch-read"):
                        return "branch-read", "read_file_lines", {"path": "source.py"}
                    assert "Unassigned source line" in text and "delegate_review" in tools
                    return "branch-delegate", "delegate_review", checked_child
                assert "delegate_review" not in tools
                if "Check child status." in text:
                    if replacement.native_feedback(messages, "status-read"):
                        assert "2|status = 'ready'" in text and "answer = 42" not in text
                        report = {"findings": [{"id": "child-status", "claim": "The status is assigned.",
                                                "citation": {"range": 1, "line": 2, "quote": "status = 'ready'"}}]}
                        return json.dumps(report) + "\nGOAL_COMPLETE"
                    return "status-read", "read_file_lines", {"path": "source.py"}
                assert "Check child answer." in text
                if not replacement.native_feedback(messages, "child-read"):
                    return "child-read", "read_file_lines", {"path": "source.py"}
                if nested_followup:
                    assert "1|answer = 42" in text and "status = 'ready'" not in text
                else:
                    assert "Unassigned source line" in text
                quote = "answer = 4" if not checked else "answer = 42"
                return json.dumps({"findings": [{"id": "child-answer", "claim": "The source assigns an integer.",
                                                 "citation": {"range": 1, "line": 1, "quote": quote}}]}) + "\nGOAL_COMPLETE"
            if "Read the assignment missing." in text:
                return "Unverified worker text. GOAL_COMPLETE"
            targets = {"answer": (1, "answer = 42"), "status": (2, "status = 'ready'"), "tail": (3, "# end")}
            for label, (line, expected) in targets.items():
                if f"Read the assignment {label}." in text:
                    if replacement.native_feedback(messages, "read"):
                        assert expected in text
                        return "Read verified. GOAL_COMPLETE"
                    return "read", "read_file_lines", {"path": "source.py", "offset": line, "limit": 1}
            raise AssertionError("A rejected follow-up reached a worker")
        if swarm:
            assert all(tool["function"]["name"] == "agent_swarm" for tool in body.get("tools", []))
        if "strategic planning agent" in text:
            return "1. Check the source. 2. Report the typed finding."
        if "You are a reflective AI agent" in text:
            return "STEP_COMPLETED: yes\nPROGRESS: 0.9"
        if mode == "classic-direct" and "1|answer = 42" not in text:
            return "read", "read_file_lines", {"path": "source.py", "offset": 1, "limit": 1}
        rows = list(darwin_history_rows(messages))
        excerpts = [item[FINDINGS_SWARM_EXCERPTS]["rows"] for item in rows if FINDINGS_SWARM_EXCERPTS in item]
        if nested and "Nested checks settled." not in text and not excerpts:
            assert "For nested findings, give leads" in text
            return "review", "agent_swarm", {"description": "Check the assignment", "items": ["lead", "observer"],
                                             "prompt_template": "Lead the review {{item}}."}
        if swarm and not nested and not excerpts and not any(FINDINGS_SOURCE_EXCERPTS in item for item in rows):
            if followup:
                return swarm_call("Initial review", ["answer", "missing", "tail"], [interval(line) for line in indices])
            items = ["answer", "missing"] if partial else ["answer"]
            return swarm_call("Check the assignment", items, [interval(1)] * len(items))
        if followup and (gaps := [item[FINDINGS_SWARM_GAPS] for item in rows if FINDINGS_SWARM_GAPS in item]):
            assert gaps == [{"ranges": [interval(2)], "omitted": 0}]
            if nested_followup:
                return "follow-up", "agent_swarm", {"description": "Read the missing line", "items": ["status"],
                                                    "prompt_template": "Recover lead {{item}}.",
                                                    "nested_read_targets": [interval(2)]}
            if "Follow-up Swarm reads must target only uncovered lines" not in text:
                return swarm_call("Redundant proposal", ["whole source"], [interval(1, 3)])
            return swarm_call("Read the missing line", ["status"], [interval(2)])
        expected_row = {"range": 1, "line": 2, "text": "status = 'ready'"} if followup else {
            "range": 1, "line": 1, "text": "answer = 42",
        }
        assert excerpts == ([[expected_row]] if swarm and checked else [])
        if swarm:
            assert "Unverified worker text" not in text
            assert "Unassigned source line" not in text
            if checked and (not nested or nested_followup):
                assert not body.get("tools")
        if nested_followup:
            [saved] = [row for item in rows for row in item.get(FINDINGS_SOURCE_EXCERPTS, {}).get("rows", [])]
            assert (saved["line"], saved["text"]) == (1, "answer = 42")
        findings = [{"id": "answer", "claim": "The line assigns an integer.", "value": 42,
                     "citation": {"range": 1, "line": 1, "quote": "answer = 42"}}]
        if followup:
            findings.append({"id": "status", "claim": "The line assigns a status.", "value": "ready",
                             "citation": {"range": 1, "line": 2, "quote": "status = 'ready'"}})
        report = json.dumps({"findings": findings})
        if nested:
            report = f"```json\n{report}\n```\n\nEnd of review."
        return "Final Answer: " + report

    provider.answer = answer
    with replacement.serve(provider) as endpoint:
        env, profile = profile_for(tmp_path, endpoint)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1")
        if path := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = path
        with profile.open("a") as file:
            file.write('repl_record_turns=true\n\n[wairu.subagents]\nallow_tools=["read_file_lines"]\n'
                       'max_iterations_per_child=2\n')
        launcher = [str(Path(sys.executable).with_name("wairu")), "--config", str(profile), "run",
                    "--engine", "darwin", "--session", "findings-review",
                    *(["--tui-backend", "avui"] if swarm else ["--no-tui"])]
        if nested:
            launcher.extend(["--trace-dir", str(tmp_path / "traces"), "--trace-context", "--trace-http"])
            launcher.extend(["--trace-workers"] if checked else ["--trace-worker-http-bodies", "1"])
        initial = b"Enter sends" if swarm else b">"
        command = f'/findings run "{manifest.name}" --repairs 0'
        command += " --swarm-only" if swarm else ""
        command = f"{command} -- {prompt}\r".encode()
        if nested:
            create = invoke(workspace, env, profile, "budget", "create", "--usd", "1", "--max-output-tokens", "320")
            assert create.returncode == 0, create.stderr
            budget = json.loads(create.stdout)["budget_id"]
            depth = 2 if deep else 1
            grant = (f"/swarm on --guarded-stream --budget {budget} --route deepseek/{replacement.MODEL} "
                     f"--nested-reviewers {depth} --nested-depth {depth} --require-nested-reads "
                     f"--max-batches {2 if nested_followup else 1}\r").encode()
        else:
            grant = b"/swarm on --require-reads --max-batches 2\r"
        with Peer(launcher, env, workspace, 90, tmp_path / "review.log") as peer:
            peer.terminal(initial)
            if swarm:
                peer.send(command)
                peer.terminal(b"Enable checked Swarm reads")
                assert not provider.requests
                peer.send(grant)
                peer.terminal(b"Local swarm on.")
            peer.send(command)
            if swarm:
                peer.terminal(b"/deny 1")
                peer.send(b"/allow 1\r")
            if followup:
                peer.terminal(b"/deny 2")
                [run] = journal.streams(str(workspace), "darwin-interactive")
                events = journal.events(str(workspace), "darwin-interactive", run["id"])
                approvals = [event["body"]["pending_approval"] for event in events
                             if event["body"].get("pending_approval")]
                pending = approvals[-1]
                proposal = pending["act"]["action"]["arguments"]
                if nested_followup:
                    assert proposal["nested_read_targets"] == [interval(2)]
                    assert len(journal.streams(str(workspace), "swarm")) == 2
                    peer.kill()
                else:
                    assert proposal["member_required_reads"] == [[interval(2)]]
                    peer.send(b"/allow 2\r")
            if not nested_followup:
                peer.terminal(b"tokens:" if checked else b"source unavailable")
        if nested_followup:
            requests_at_cut = len(provider.requests)
            profile.write_text(profile.read_text() + "nested_read_targets=false\n")
            with Peer(launcher, env, workspace, 90, tmp_path / "approval-resume.log") as peer:
                peer.terminal(initial)
                peer.send(b"/resume-turn\r")
                peer.terminal(b"/deny 1")
                assert len(provider.requests) == requests_at_cut
                events = journal.events(str(workspace), "darwin-interactive", run["id"])
                assert [event["body"]["pending_approval"] for event in events if event["body"].get("pending_approval")][-1] == pending
                peer.send(b"/allow 1\r")
                peer.terminal(f"Recorded Darwin turn {run['id'][:8]} · tokens: in ".encode())
                peer.terminal("Findings · Verified · 2/2".encode())
        assert not provider.failures, provider.failures
        before = len(provider.requests)
        saved = invoke(workspace, env, profile, "turn", "list")
        [entry] = json.loads(saved.stdout)
        turn = entry["id"]
        source.write_text("answer = 43\n")
        verify = invoke(workspace, env, profile, "turn", "verify-findings", turn, str(manifest), "--json")
        report = json.loads(verify.stdout)
        assert verify.returncode == int(not checked) and report["verified"] == (2 if followup else int(checked))
        assert report["observed_lines"] == (len(indices) if followup else int(checked))
        if nested_followup:
            assert turn == run["id"]
            streams = journal.streams(str(workspace), "swarm")
            assert len(streams) == 4
            events = journal.events(str(workspace), "darwin-interactive", turn)
            [[first], [second]] = [event["body"]["findings_feedback"]["swarm_reads"] for event in events
                                   if "findings_feedback" in event["body"]]
            assert first["batch_id"] != second["batch_id"] and (first["line"], second["line"]) == (1, 2)
            batch = second["batch_id"]
            followup_opening = journal.events(str(workspace), "swarm", batch)[0]["body"]
            status = invoke(workspace, env, profile, "swarm", "status", batch)
            roster = json.loads(status.stdout)
            assert roster["nested_read_targets"] == followup_opening["nested_read_targets"] == [interval(2)]
            watch = invoke(workspace, env, profile, "swarm", "watch", batch, "--once")
            scope = "Approved child source ranges\n  source.py:2-2"
            assert scope in watch.stdout
            view = project_swarm_view(batch, roster)
            assert scope in view["nodes"][0]["detail"]
            usage = json.loads(invoke(workspace, env, profile, "turn", "usage", turn, "--json").stdout)
            assert usage["swarm"]["roots"] == [first["batch_id"], second["batch_id"]]
            assert usage["swarm"]["batches"] == 4
            workers = [json.loads(invoke(workspace, env, profile, "swarm", "usage", root, "--tree").stdout)
                       for root in usage["swarm"]["roots"]]
            for key in ("usage_entries", "usage_samples", "input_tokens", "output_tokens"):
                assert usage["swarm"][key] == sum(row[key] for row in workers)
        elif nested:
            [child, *intermediate, root] = journal.streams(str(workspace), "swarm")
            assert len(intermediate) == int(deep)
            assert len(recorded_worker_captures(journal, str(workspace), root["id"])) == 2
            result = read_swarm(journal, str(workspace), child["id"])
            [leaf] = result["members"]
            captures = recorded_worker_captures(journal, str(workspace), child["id"])
            assert sorted(capture.binding.worker["iteration"] for capture in captures) == list(range(leaf["result"]["iterations"]))
            assert leaf["result"]["read_evidence"]["verified"]
            [finding] = leaf["result"]["finding_evidence"]["findings"]
            assert finding.get("issue") == (None if checked else "citation_literal_missing")
            events = journal.events(str(workspace), "darwin-interactive", turn)
            projection = [event["body"]["findings_feedback"]["swarm_reads"] for event in events
                          if "findings_feedback" in event["body"]]
            if checked:
                [[selected]] = projection
                assert (selected["batch_id"], selected["source_batch_id"], selected["line"]) == (root["id"], child["id"], 1)
                assert selected["read_receipts"] == finding["read_receipts"]
            else:
                assert not projection
        if partial:
            [batch] = journal.streams(str(workspace), "swarm")
            result = read_swarm(journal, str(workspace), batch["id"])
            assert [member["state"] for member in result["members"]] == ["completed", "failed"]
        if followup and not nested:
            assert len(journal.streams(str(workspace), "swarm")) == 2
        manifest.unlink()
        with Peer(launcher, env, workspace, 60, tmp_path / "reopened.log") as peer:
            peer.terminal(initial)
            peer.send(b"/findings show\r")
            peer.terminal(b"answer = 42" if checked else b"source unavailable")
            if nested_followup or mode == "classic-direct":
                peer.send(b"/resume-turn\r")
                peer.terminal(b"tokens: in ")
            if nested_followup:
                peer.send(f"/usage turn {turn}\r".encode())
                peer.terminal(b"Turn swarm")
        assert len(provider.requests) == before
