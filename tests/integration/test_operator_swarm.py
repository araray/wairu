"""Submit and recover an exact worker roster from the real CLI and a local adapter."""

import importlib.util
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import wairu
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm

REQUEST_ID = "84a006c9-189a-47c6-84ff-6ca867226790"
FOLLOW_ID = "941eebe7-fd61-4e74-93b5-c05a7a1a0637"
ROLE = "wairu/subagents/roles/regression"

_TRACE_PROVIDER_STARTUP = """
import os
from llmcore.providers.manager import ProviderManager
from wairu.cli.main import main

initialize = ProviderManager._initialize_configured_provider

def observe(self, name, *args, **kwargs):
    with open(os.environ["SWARM_PROVIDER_STARTUP"], "a", encoding="utf-8") as output:
        output.write(name + "\\n")
    return initialize(self, name, *args, **kwargs)

ProviderManager._initialize_configured_provider = observe
"""


@pytest.mark.parametrize("repair_enabled", [True, False])
def test_swarm_requires_the_numbered_reader_on_a_buffered_vllm_repair(tmp_path, repair_enabled):
    from benchmarks import replacement
    from wairu.sessions.swarm_reads import read_receipts

    class Reviewer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            step = len(self.requests)
            choice = body.get("tool_choice")
            if step == 1:
                assert choice in (None, "auto")
                return "I inspected the source. GOAL_COMPLETE"
            if step == 2:
                assert "Required evidence is still missing" in body["messages"][-1]["content"]
                if not repair_enabled:
                    assert choice in (None, "auto")
                    return "I inspected the source. GOAL_COMPLETE"
                assert choice == {"type": "function", "function": {"name": "read_file_lines"}}
                return "repair-read", "read_file_lines", {"path": "evidence.txt", "offset": 1, "limit": 1}
            assert step == 3 and choice in (None, "auto")
            assert "1|verified fixture line" in replacement.native_feedback(body["messages"], "repair-read")[-1][1]
            return "I inspected the numbered source. GOAL_COMPLETE"

    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires an installed Wairu entry point")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("verified fixture line\n", encoding="utf-8")
    model = replacement.MODEL
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "description": "Read the evidence",
        "prompt_template": "Read {{item}} then report what it contains.",
        "items": ["line one of evidence.txt"],
        "model": f"review-vllm:{model}",
        "member_required_reads": [[{"path": "evidence.txt", "start": 1, "end": 1}]],
    }), encoding="utf-8")
    with replacement.serve(reviewer := Reviewer()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        config = (
            profile.read_text(encoding="utf-8")
            .replace('default_provider="deepseek"', 'default_provider="review-vllm"')
            .replace("[providers.deepseek]", '[providers.review-vllm]\ntype="vllm"\ntransport="httpx"')
            .replace('thinking="disabled"\n', "")
        )
        profile.write_text(
            config + ("required_read_tool_repair=false\n" if not repair_enabled else "")
            + '\n[wairu.subagents]\nmax_iterations_per_child=1\nallow_tools=["read_file_lines"]\n',
            encoding="utf-8",
        )
        common = [*flags[:2], "swarm"]
        code, expired, output, error = replacement.invoke(
            entry, [*common, "run", "--manifest", str(manifest), "--request-id", REQUEST_ID],
            env, workspace, 70,
        )
        assert code == 0 and not expired and not reviewer.failures, (error, reviewer.failures)
        initial = json.loads(output)
        [original] = initial["members"]
        assert original["result"]["error"] == "required_read_evidence_missing"
        batch = initial["batch_id"]
        generation = 1
        resume = [*common, "resume", batch, "--generation", "1", "--member", "1"]
        if repair_enabled:
            cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

open_turn = RecordedWorkerTurn.open

async def cut_on_repair(self, *args, **kwargs):
    await open_turn(self, *args, **kwargs)
    if self.opened.get("required_read_tool_repair"):
        os._exit(74)

RecordedWorkerTurn.open = cut_on_repair
main()
"""
            code, expired, _, error = replacement.invoke(
                sys.executable, ["-B", "-c", cut, *common, "resume", batch, "--generation", "1", "--member", "1"],
                env, workspace, 70,
            )
            assert code == 74 and not expired and len(reviewer.requests) == 1, (error, reviewer.failures)
            profile.write_text(
                profile.read_text(encoding="utf-8").replace(
                    'tool_loop="coding"\n', 'tool_loop="coding"\nrequired_read_tool_repair=false\n',
                ),
                encoding="utf-8",
            )
            generation = 2
            code, expired, output, error = replacement.invoke(entry, [*common, "recovery", batch], env, workspace, 70)
            assert code == 0 and not expired, error.decode()
            recovery = json.loads(output)
            [worker] = recovery["workers"]
            assert worker["action"] == "resume" and not worker["retry_unknown"]
            assert "before starting its model request" in worker["reason"]
            [choice] = recovery["choices"]
            assert choice["members"] == [1] and not choice["retry_unknown"]
            resume = [*flags[:2], *shlex.split(choice["command"])[1:]]
            assert len(reviewer.requests) == 1
        code, expired, output, error = replacement.invoke(
            entry, resume,
            env, workspace, 70,
        )
        assert code == (0 if repair_enabled else 1) and not expired and not reviewer.failures, (
            error.decode(), reviewer.failures,
        )
        [resumed] = json.loads(output)["members"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        proofs = read_receipts(journal, str(workspace), batch, member=1)
        assert resumed["result"]["read_evidence"]["verified"] is repair_enabled
        if repair_enabled:
            assert resumed["state"] == "completed" and len(reviewer.requests) == 3
            [proof] = proofs
            assert proof["confirmation"]["confirmed_generation"] == generation + 1
            assert resumed["result"]["read_evidence"]["ranges"][0]["receipts"] == [proof["id"]]
        else:
            assert resumed["result"]["error"] == "required_read_evidence_missing"
            assert len(reviewer.requests) == 2 and not proofs


@pytest.mark.parametrize(("policy", "stop_before_result"), [
    ("default", False), ("default", True), ("profile", False), ("zero", False), ("manifest", False),
], ids=["default", "restart", "profile", "cli-zero", "manifest-override"])
def test_swarm_reserves_extra_turns_only_for_checked_evidence(tmp_path, policy, stop_before_result):
    from collections import Counter

    from benchmarks import replacement

    assignments = ("repair-finding",) if stop_before_result else ("repair-finding", "still-missing", "unfinished")
    source = "def fixture_declaration():"

    class Reviewer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.calls = Counter()

        def answer(self, body):
            messages = body["messages"]
            task = next(message["content"] for message in messages if message["role"] == "user")
            [assignment] = [case for case in assignments if case in task]
            self.calls[assignment] += 1
            step = self.calls[assignment]
            if assignment == "unfinished":
                assert step == 1
                return "I will investigate the source."
            if assignment == "still-missing":
                assert step == 1 or (step == 2 and policy in ("profile", "manifest"))
                if step == 2:
                    assert "Required evidence is still missing" in messages[-1]["content"]
                return "The evidence is ready. GOAL_COMPLETE"
            if step == 1:
                return "read-fixture", "read_file_lines", {"path": "evidence.py", "offset": 1, "limit": 1}
            assert step in (2, 3)
            if step == 2:
                assert source in replacement.native_feedback(messages, "read-fixture")[-1][1]
            else:
                assert "literal_not_verified" in messages[-1]["content"] and source in messages[-1]["content"]
                assert "retains the already verified findings" in messages[-1]["content"]
                assert "The required reads are confirmed" in messages[-1]["content"]
                assert "Give the line number of the declaration." not in messages[-1]["content"]
            finding = {"id": "declaration", "claim": "The first line declares a function.",
                       "citation": {"range": 1, "line": 1, "quote": source},
                       "value": "fixture_declaration" if step == 3 else source}
            location = {"id": "location", "claim": "The declaration is on line one.",
                        "citation": {"range": 1, "line": 1, "quote": source}, "value": 1}
            if step == 3:
                location["citation"]["byte_offset"] = 1
            report = [finding] if step == 3 and stop_before_result else [finding, location]
            return json.dumps({"findings": report}) + "\nGOAL_COMPLETE"

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "evidence.py").write_text(source + "\n    return 1\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "description": "Verify numbered evidence",
        "prompt_template": "Run {{item}} for the first line of evidence.py.",
        "items": list(assignments),
        "model": f"deepseek:{replacement.MODEL}",
        **({"required_evidence_retry_turns": 1} if policy == "manifest" else {}),
        "member_required_reads": [[{"path": "evidence.py", "start": 1, "end": 1}]] * len(assignments),
        "member_required_findings": [{
            "checks": [
                {"id": "declaration", "question": "Give the exact identifier on line one.",
                 "ranges": [1], "literal": "fixture_declaration"},
                {"id": "location", "question": "Give the line number of the declaration.",
                 "ranges": [1], "expected_value": 1},
            ],
            "correction_excerpt_bytes": 512,
        }, *([None] * (len(assignments) - 1))],
    }), encoding="utf-8")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires an installed Wairu entry point")
    with replacement.serve(reviewer := Reviewer()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile = Path(flags[1])
        with profile.open("a", encoding="utf-8") as stream:
            stream.write('\n[wairu.subagents]\nmax_iterations_per_child=1\nallow_tools=["read_file_lines"]\n')
            if policy in ("profile", "zero"):
                stream.write("required_evidence_retry_turns=1\n")
            elif policy == "manifest":
                stream.write("required_evidence_retry_turns=0\n")
        common = [*flags[:2], "swarm"]
        launch = [*common, "run", "--manifest", str(manifest), "--request-id", REQUEST_ID]
        if stop_before_result:
            cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add

async def close_before_repair(self, kind, *args, **kwargs):
    await add(self, kind, *args, **kwargs)
    if kind == "turn.closed" and (report := kwargs.get("finding_evidence")):
        if any(finding.get("issue") for finding in report["findings"]):
            os._exit(74)

RecordedWorkerTurn.add = close_before_repair
main()
"""
            code, expired, _, error = replacement.invoke(sys.executable, ["-B", "-c", cut, *launch], env, workspace, 70)
            assert code == 74 and not expired and reviewer.calls == {"repair-finding": 2}, error.decode()
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            [batch] = journal.streams(str(workspace), "swarm")
            with profile.open("a", encoding="utf-8") as stream:
                stream.write("required_evidence_retry_turns=0\n")
            code, expired, output, error = replacement.invoke(
                entry, [*common, "resume", batch["id"], "--generation", "1", "--member", "1"], env, workspace, 70,
            )
        else:
            extra = ["--evidence-retry-turns", "0"] if policy == "zero" else []
            code, expired, output, error = replacement.invoke(entry, [*launch, *extra], env, workspace, 70)
            if policy == "zero":
                changed, expired_change, _, conflict = replacement.invoke(
                    entry, [*launch, "--evidence-retry-turns", "1"], env, workspace, 35,
                )
                assert changed != 0 and not expired_change and b"already names a different swarm submission" in conflict, conflict
        assert code == 0 and not expired and not reviewer.failures, (error.decode(), reviewer.failures)

    report = json.loads(output)
    assert report["generation"] == (2 if stop_before_result else 1)
    assert report.get("required_evidence_retry_turns", 0) == (0 if policy == "zero" else 1)
    assert report.get("required_evidence_retry_findings_only", False) is (policy == "default")
    corrected, *other = report["members"]
    if policy == "zero":
        assert corrected["result"]["error"] == "required_findings_failed" and corrected["result"]["iterations"] == 1
    else:
        assert corrected["state"] == "completed" and corrected["result"]["iterations"] == 2
    declaration, location = corrected["result"]["finding_evidence"]["findings"]
    if policy != "zero":
        assert declaration["value"] == "fixture_declaration"
    assert location["checked_value"] == 1 and location["citation"] == {"range": 1, "line": 1, "quote": source}
    if stop_before_result:
        assert not other and reviewer.calls == {"repair-finding": 3}
        return
    missing, unfinished = other
    allowance = 2 if policy in ("profile", "manifest") else 1
    assert missing["result"]["error"] == "required_read_evidence_missing" and missing["result"]["iterations"] == allowance
    assert unfinished["state"] == "failed" and unfinished["result"]["iterations"] == 1
    assert reviewer.calls == {"repair-finding": 2 if policy == "zero" else 3, "still-missing": allowance, "unfinished": 1}


@pytest.mark.parametrize("policy", ["default", "disabled", "override", "batch", "batch-disabled", "batch-restart"])
def test_swarm_starts_checked_vllm_review_with_the_numbered_reader(tmp_path, policy):
    from benchmarks import replacement as fixture
    from wairu.sessions.swarm_reads import read_receipts

    enabled = policy != "disabled"
    multiple = policy.startswith("batch")
    grouped = multiple and policy != "batch-disabled"
    opening_tool = "read_file_ranges" if grouped else "read_file_lines"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "settings.txt").write_text("alpha=1\nbeta=2\n", encoding="utf-8")
    ranges = [{"path": "settings.txt", "start": 2, "end": 2}]
    checks = [{"id": "beta", "question": "What is the value of beta?", "ranges": [1], "literal": "beta=2"}]
    if multiple:
        (workspace / "extra.txt").write_text("gamma=3\n", encoding="utf-8")
        ranges.append({"path": "extra.txt", "start": 1, "end": 1})
        checks.append({"id": "gamma", "question": "What is the value of gamma?", "ranges": [2], "literal": "gamma=3"})
    requests = [{"path": row["path"], "offset": row["start"], "limit": 1} for row in ranges]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "description": "Check the beta setting",
        "prompt_template": "Review {{item}} in the admitted range.",
        "items": ["beta"],
        "model": f"review-vllm:{fixture.MODEL}",
        "member_required_reads": [ranges],
        "member_required_findings": [{
            "checks": checks,
            "correction_excerpt_bytes": 256,
            **({"require_opening_read": True} if policy == "override" else {}),
        }],
    }), encoding="utf-8")

    class Reviewer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            choice = body.get("tool_choice")
            if len(self.requests) == 1 and enabled:
                assert choice == {"type": "function", "function": {"name": opening_tool}}
                return "opening-read", opening_tool, {"ranges": requests} if grouped else requests[0]
            assert choice in (None, "auto")
            if multiple and not grouped and len(self.requests) == 2:
                return "second-read", "read_file_lines", requests[1]
            if enabled:
                feedback = fixture.native_feedback(body["messages"], "opening-read")[-1][1]
                if grouped:
                    assert "beta=2" in feedback and "gamma=3" in feedback
                else:
                    assert "\n" not in feedback
                    assert json.loads(feedback)["lines"] == ["2|beta=2"]
                    if multiple:
                        second = fixture.native_feedback(body["messages"], "second-read")[-1][1]
                        assert json.loads(second)["lines"] == ["1|gamma=3"]
            return json.dumps({"findings": [
                {"id": check["id"], "claim": f"The file sets {check['literal']}.", "value": check["literal"],
                 "citation": {"range": ordinal, "line": row["start"], "quote": check["literal"]}}
                for ordinal, (check, row) in enumerate(zip(checks, ranges, strict=True), 1)
            ]}) + "\nGOAL_COMPLETE"

    entry = Path(sys.executable).with_name("wairu")
    with fixture.serve(reviewer := Reviewer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile = Path(flags[1])
        config = (
            profile.read_text(encoding="utf-8")
            .replace('default_provider="deepseek"', 'default_provider="review-vllm"')
            .replace("[providers.deepseek]", '[providers.review-vllm]\ntype="vllm"\ntransport="httpx"')
            .replace('thinking="disabled"\n', "")
        )
        if policy in ("disabled", "override"):
            config += "required_read_tool_opening=false\n"
        if policy == "batch-disabled":
            config += "required_read_tool_opening_batch=false\n"
        tools = ["read_file_lines"]
        if multiple:
            config += '\n[wairu.plugins.files]\nbatch_reads=true\n'
            tools.append("read_file_ranges")
        profile.write_text(config + '\n[wairu.subagents]\nmax_iterations_per_child=1\n'
                           f'max_tool_rounds_per_iteration={3 if multiple else 2}\n'
                           f'required_evidence_retry_turns=0\nallow_tools={json.dumps(tools)}\n', encoding="utf-8")
        common = [*flags[:2], "swarm"]
        launch = [*common, "run", "--require-complete", "--manifest", str(manifest)]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        if policy in ("override", "batch-restart"):
            cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

open_turn = RecordedWorkerTurn.open
async def stop(self, *args, **kwargs):
    await open_turn(self, *args, **kwargs)
    assert self.opened.get("required_read_tool_opening") is True
    os._exit(74)
RecordedWorkerTurn.open = stop
main()
"""
            code, expired, output, error = fixture.invoke(sys.executable, ["-B", "-c", cut, *launch], env, workspace, 70)
            assert code == 74 and not expired and not reviewer.requests, (output, error)
            [batch] = journal.streams(str(workspace), "swarm")
            if policy == "batch-restart":
                profile.write_text(profile.read_text().replace("[wairu.protocol]", "[wairu.protocol]\n"
                                                             "required_read_tool_opening_batch=false"), encoding="utf-8")
            else:
                edited = json.loads(manifest.read_text(encoding="utf-8"))
                edited["member_required_findings"][0]["require_opening_read"] = False
                manifest.write_text(json.dumps(edited), encoding="utf-8")
            launch = [*common, "resume", batch["id"], "--generation", "1", "--member", "1"]
        code, expired, output, error = fixture.invoke(entry, launch, env, workspace, 70)
        assert code == (0 if enabled else 1) and not expired and not reviewer.failures, (error, reviewer.failures)
    report = json.loads(output)
    [member] = report["members"]
    proofs = read_receipts(journal, str(workspace), report["batch_id"], member=1)
    code, expired, timeline, error = fixture.invoke(
        entry, [*common, "timeline", report["batch_id"], "--member", "1"], env, workspace, 30,
    )
    assert code == 0 and not expired, error
    choices = [(row["required_read_tool_choice"], row["required_read_tool"]) for row in json.loads(timeline)["worker_events"]
               if "required_read_tool_choice" in row]
    assert choices == ([("opening", opening_tool)] if enabled else [])
    assert member["result"]["iterations"] == 1
    assert len(reviewer.requests) == (3 if multiple and not grouped else 2 if enabled else 1)
    if enabled:
        assert member["state"] == "completed"
        assert {row["source"] for row in proofs} == {row["path"] for row in ranges}
        for finding, row in zip(member["result"]["finding_evidence"]["findings"], ranges, strict=True):
            assert finding["read_receipts"] == [proof["id"] for proof in proofs if proof["source"] == row["path"]]
    else:
        assert not proofs
        assert member["result"]["error"] == "required_read_evidence_missing"


@pytest.mark.parametrize("restart", [False, True], ids=["parallel", "restart"])
def test_swarm_synthesis_uses_only_the_members_joined_numbered_pages(tmp_path, restart):
    from collections import Counter

    from benchmarks import replacement as fixture

    entries = [
        ("alpha", "café; mode=x; enabled=true; retained", "enabled=true"),
        ("beta", "récord; mode=y; enabled=false; private", "enabled=false"),
    ]
    assignments = entries[:1] if restart else entries
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "settings.txt").write_text("".join(f"{source}\n" for _, source, _ in entries), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    opening = {
        "description": "Check each member's own setting",
        "prompt_template": "Audit setting {{item}} in the admitted range.",
        "items": [name for name, _, _ in assignments],
        "model": f"deepseek:{fixture.MODEL}",
        "member_required_reads": [[{"path": "settings.txt", "start": line, "end": line}]
                                  for line, _ in enumerate(assignments, 1)],
        "member_required_findings": [{
            "checks": [{"id": "setting", "question": "Give the exact enable setting.",
                        "ranges": [1], "literal": literal}],
            "correction_excerpt_bytes": 256,
        } for _, _, literal in assignments],
    }
    manifest.write_text(json.dumps(opening))

    class Reviewer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.calls = Counter()

        def answer(self, body):
            messages = body["messages"]
            task = next(message["content"] for message in messages if message["role"] == "user")
            [(line, name, source, value)] = [(line, *entry) for line, entry in enumerate(assignments, 1)
                                            if f"Audit setting {entry[0]}" in task]
            self.calls[name] += 1
            step = self.calls[name]
            if step == 1:
                return "prefix", "read_file_lines", {"path": "settings.txt", "offset": line, "limit": 1, "max_chars": 22}
            if step == 2:
                _, feedback = fixture.native_feedback(messages, "prefix")
                page = json.loads(feedback[1])
                assert page["lines"] == [f"{line}|{source[:20]}"]
                return "suffix", "read_file_lines", page["next_read"]
            assert step == 3
            _, feedback = fixture.native_feedback(messages, "suffix")
            page = json.loads(feedback[1])
            assert page["lines"] == [f"{line}|{source[20:]}"] and "next_read" not in page
            [joined] = [json.loads(item) for message in messages
                        if message["role"] == "user" and "Joined numbered source excerpts" in message["content"]
                        for item in message["content"].splitlines() if item.startswith('{"range"')]
            assert joined == {"range": 1, "line": line, "text": source, "complete_line": True}
            answer = {"id": "setting", "claim": "The line specifies the enable setting.", "value": value,
                      "citation": {"range": 1, "line": line, "quote": value}}
            return json.dumps({"findings": [answer]}) + "\nGOAL_COMPLETE"

    entry = Path(sys.executable).with_name("wairu")
    with fixture.serve(script := Reviewer()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        with Path(flags[1]).open("a") as profile:
            profile.write('\n[wairu.subagents]\nmax_iterations_per_child=1\nmax_tool_rounds_per_iteration=2\n'
                          'max_parallel=2\nrequired_evidence_retry_turns=0\nallow_tools=["read_file_lines"]\n')
        common = [*flags[:2], "swarm"]
        launch = [*common, "run", "--require-complete", "--manifest", str(manifest)]
        if restart:
            cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add
async def stop(self, kind, *args, **kwargs):
    await add(self, kind, *args, **kwargs)
    if kind == "tool.result" and kwargs["result"]["call_id"] == "suffix":
        os._exit(74)
RecordedWorkerTurn.add = stop
main()
"""
            code, expired, output, error = fixture.invoke(sys.executable, ["-B", "-c", cut, *launch], env, workspace, 70)
            assert code == 74 and not expired and script.calls == {"alpha": 2}, (output, error, script.failures)
            journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
            [batch] = journal.streams(str(workspace), "swarm")
            opening["member_required_findings"][0]["synthesis_excerpt_bytes"] = 0
            manifest.write_text(json.dumps(opening))
            launch = [*common, "resume", batch["id"], "--generation", "1", "--member", "1"]
        code, expired, output, error = fixture.invoke(entry, launch, env, workspace, 70)
        assert code == 0 and not expired and not script.failures, (output, error, script.failures)
    assert script.calls == {name: 3 for name, _, _ in assignments}
    report = json.loads(output)
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    [batch] = journal.streams(str(workspace), "swarm")
    for index, member in enumerate(report["members"], 1):
        assert member["state"] == "completed" and member["result"]["iterations"] == 1
        [finding] = member["result"]["finding_evidence"]["findings"]
        assert len(finding["read_receipts"]) == 2 and "issue" not in finding
        code, expired, timeline, error = fixture.invoke(
            entry, [*common, "timeline", batch["id"], "--member", str(index)], env, workspace, 30,
        )
        assert code == 0 and not expired, error
        [prepared] = [row for row in json.loads(timeline)["worker_events"] if "findings_guidance_bytes" in row]
        assert prepared["kind"] == "attempt.started" and prepared["step"] == 2 and prepared["findings_guidance_bytes"] > 0


def test_swarm_cli_can_require_all_workers_to_complete(tmp_path):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires an installed Wairu entry point")

    class Reviewer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            prompt = body["messages"][-1]["content"]
            if "Inspect the missing fixture" in prompt:
                return "The requested fixture is missing. NEEDS_ESCALATION"
            return "The fixture review is complete. GOAL_COMPLETE"

    script = Reviewer()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath

        def cli(*args, expected=0):
            code, expired, out, err = fixture.invoke(entry, [*flags[:2], "swarm", *args], env, workspace, 45)
            assert code == expected and not expired and not script.failures, (out, err, script.failures)
            return json.loads(out), err.decode()

        route = f"deepseek:{fixture.MODEL}"
        run = ("run", "--model", route, "--request-id", REQUEST_ID,
               "--task", "Inspect the available fixture.", "--task", "Inspect the missing fixture.")
        first, _ = cli(*run)
        assert first["state"] == "partial"
        assert [row["state"] for row in first["members"]] == ["completed", "failed"]
        strict, error = cli(*run, "--require-complete", expected=1)
        assert strict["batch_id"] == first["batch_id"] and strict["submission_reused"] is True
        assert strict["members"] == first["members"]
        assert "Worker 2" in error and "failed" in error and first["batch_id"] in error
        assert len(script.requests) == 2
        status, _ = cli("status", first["batch_id"])
        assert status["state"] == "partial" and status["generation"] == 1

        follow, error = cli(
            "follow", first["members"][0]["agent_id"], "Inspect the missing fixture again.",
            "--require-complete", expected=1,
        )
        assert follow["state"] == "partial" and follow["members"][0]["state"] == "failed"
        assert "Worker 1" in error and follow["batch_id"] in error

        success, error = cli("run", "--model", route, "--task", "Inspect the available fixture.",
                             "--require-complete")
        assert success["state"] == "completed"
        assert "did not complete" not in error
    assert len(script.requests) == 4


@pytest.mark.parametrize("scenario", ["new", "authorized", "config-changed", "streamed", "streamed-authorized"])
def test_operator_swarm_resends_exact_feedback_with_request_read_timeout(tmp_path, scenario):
    from benchmarks import replacement as fixture

    pending_retry = scenario in {"authorized", "streamed-authorized"}
    streamed = scenario.startswith("streamed")
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("The fixture answer is 42.\n")
    assignment = "Read answer.txt and report the answer."
    reminder_limit = 4096 if pending_retry else 4
    reminder = f"Original worker assignment:\nTask: {assignment}"

    class Reviewer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert bool(body.get("stream")) is streamed
            feedback = [row for row in body["messages"] if row["role"] == "tool"]
            if not feedback:
                assert all(reminder not in (row.get("content") or "") for row in body["messages"])
                return "read", "read_file_lines", {"path": "answer.txt", "offset": 1, "limit": 1}
            assert len(feedback) == 1 and "The fixture answer is 42." in feedback[0]["content"]
            query = body["messages"][-1]["content"]
            assert body["messages"][-1]["role"] == "user"
            assert query.count(reminder) == int(pending_retry)

            def answer_after_timeout():
                time.sleep(1.6)
                return "Verified that the fixture answer is 42. GOAL_COMPLETE"

            return answer_after_timeout

    script = Reviewer()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        config = Path(flags[1])
        profile = config.read_text().replace('providers.deepseek', 'providers.vllm').replace(
            'default_provider="deepseek"', 'default_provider="vllm"',
        ).replace('thinking="disabled"', 'timeout=1\ntransport="httpx"\nfallback_context_length=32768')
        profile = profile.replace("[wairu.protocol]\n",
                                  f"[wairu.protocol]\nworker_feedback_assignment_bytes={reminder_limit}\n")
        config.write_text(profile)
        cli = Path(sys.executable).with_name("wairu")

        def run(*args, expected=0):
            code, expired, out, err = fixture.invoke(cli, [*flags[:2], "swarm", *args], env, workspace, 40)
            assert code == expected and not expired and not script.failures, (out, err, script.failures)
            return json.loads(out) if out else {}

        stream_mode = ("--stream",) if streamed else ()
        initial = run("run", "--task", assignment, "--model", f"vllm:{fixture.MODEL}", *stream_mode)
        batch = initial["batch_id"]
        assert len(script.requests) == 2
        assert initial["members"][0]["result"]["recovery_state"] == "provider_outcome_unknown"
        recovery = run("recovery", batch)
        [worker] = recovery["workers"]
        if not streamed:
            assert worker["pending_buffered_reply"]
            lookup, resend = recovery["choices"]
            assert lookup["members"] == resend["members"] == [1]
            assert not lookup["retry_unknown"] and resend["retry_unknown"]
            assert resend["command"] == lookup["command"] + " --retry-unknown"
        assert len(script.requests) == 2
        config.write_text(profile.replace(f"worker_feedback_assignment_bytes={reminder_limit}",
                                          "worker_feedback_assignment_bytes=0"))
        generation = "1"
        if pending_retry:
            cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add
async def stop_after_authorization(self, kind, *args, **body):
    await original(self, kind, *args, **body)
    if kind == "attempt.owner_retry":
        os._exit(74)

RecordedWorkerTurn.add = stop_after_authorization
main()
"""
            code, expired, output, error = fixture.invoke(
                sys.executable, ["-B", "-c", cut, *flags[:2], "swarm", "resume", batch,
                                 "--generation", "1", "--member", "1", "--retry-unknown"], env, workspace, 40,
            )
            assert code == 74 and not expired and len(script.requests) == 2, (output, error)
            generation = "2"
        retry = ("resume", batch, "--generation", generation, "--member", "1", "--retry-read-timeout", "8")
        run(*retry, expected=2)
        assert run("status", batch)["generation"] == int(generation) and len(script.requests) == 2

        if scenario == "config-changed":
            original = config.read_text()
            config.write_text(original.replace("timeout=1", "timeout=3"))
            refused = run(*retry, "--retry-unknown", expected=1)
            [member] = refused["members"]
            assert member["result"]["recovery_state"] == "provider_retry_changed"
            assert member["result"]["replay_changes"] == ["providers"]
            assert len(script.requests) == 2
            recovery = run("recovery", batch)
            [worker] = recovery["workers"]
            assert worker["replay_changes"] == ["providers"]
            assert "provider settings" in worker["reason"]
            [after_restore] = [choice for choice in recovery["choices"] if choice.get("after_restore")]
            assert after_restore["members"] == [1] and after_restore["retry_unknown"]
            assert "--retry-unknown" in after_restore["command"] and "--restart-member" not in after_restore["command"]
            config.write_text(original)
            retry = ("resume", batch, "--generation", str(refused["generation"]), "--member", "1",
                     "--retry-read-timeout", "8")

        completed = run(*retry, "--retry-unknown")
        assert completed["state"] == "completed"
        assert len(script.requests) == 3 and script.requests[1] == script.requests[2]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        pins = [row["body"]["retry_read_timeout"] for row in journal.events(str(workspace), "swarm", batch)
                if row["kind"] == "batch.resumed" and "retry_read_timeout" in row["body"]]
        assert len(pins) == (2 if scenario == "config-changed" else 1)
        pin = pins[-1]
        assert pin["member"] == 1 and pin["seconds"] == 8
        events = journal.events(str(workspace), "swarm-turn", pin["turn_id"])
        assert events[0]["body"]["feedback_assignment_bytes"] == reminder_limit
        [authorization] = [row for row in events if row["kind"] == "attempt.owner_retry"]
        assert authorization["body"]["attempt_sequence"] == pin["attempt_sequence"]
        if pending_retry:
            [transport] = [row for row in events if row["kind"] == "attempt.retry_transport"]
            assert transport["body"]["retry_sequence"] == authorization["seq"]
            assert transport["body"]["http_read_timeout"] == 8
        else:
            assert authorization["body"]["http_read_timeout"] == 8
        attempts = [row["body"] for row in events if row["kind"] == "attempt.started"]
        assert [row.get("http_read_timeout") for row in attempts] == [None, None, 8]
        assert all(bool(attempt["completion"].get("stream")) is streamed for attempt in attempts)
        assert attempts[-1]["replay_pin"] == attempts[-2]["replay_pin"]
        assert len([row for row in events if row["kind"] == "tool.result"]) == 1
        timeline = run("timeline", batch)
        assert [row["http_read_timeout"] for row in timeline["worker_events"]
                if row["kind"] == "attempt.started" and "http_read_timeout" in row] == [8]


@pytest.mark.parametrize("cut", ["queued", "deadline", "admission-deadline", "grant-deadline", "sent"])
def test_operator_swarm_recovers_tool_feedback_only_when_proved_unsent(tmp_path, cut):
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.swarm_scheduling import RouteScheduler

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("The fixture answer is 42.\n")
    feedback_seen, release_feedback = threading.Event(), threading.Event()
    queued = cut in ("queued", "deadline")
    expires = cut == "deadline"
    expires_during_admission = cut == "admission-deadline"
    expires_after_grant = cut == "grant-deadline"

    class Reviewer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            feedback = [row for row in body["messages"] if row["role"] == "tool"]
            if not feedback:
                return "read", "read_file_lines", {"path": "answer.txt", "offset": 1, "limit": 1}
            assert len(feedback) == 1 and "The fixture answer is 42." in feedback[0]["content"]
            feedback_seen.set()
            assert release_feedback.wait(45)
            return "Verified that the fixture answer is 42. GOAL_COMPLETE"

    script = Reviewer()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        cli = Path(sys.executable).with_name("wairu")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        scheduler = RouteScheduler(journal, str(workspace))
        scheduler.set_route_limit("deepseek", fixture.MODEL, 1)
        holder = JournalWriter(journal, str(workspace), "occupier", "swarm")
        pause_after_read = """
import asyncio
import os
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.swarm_scheduling import RouteScheduler, ScheduleDeadline
from wairu.sessions.swarm_streams import RecordedWorkerTurn

admit = RouteScheduler.admit
poll = RouteScheduler._poll_in

def expire_during_feedback_admission(self, db, token, owner, provider, model):
    if not (owner.request_stream and Path('expire-admission').exists()):
        return poll(self, db, token, owner, provider, model)
    authorize = owner.check_admission

    def expire(db):
        if authorize is not None:
            authorize(db)
        owner.deadline = self.clock()

    owner.check_admission = expire
    try:
        return poll(self, db, token, owner, provider, model)
    finally:
        owner.check_admission = authorize


async def expire_feedback_grant(self, token, owner, provider, model):
    try:
        delay = await admit(self, token, owner, provider, model)
    except ScheduleDeadline:
        if owner.request_stream and Path('expire-admission').exists():
            os._exit(75)
        raise
    if delay == 0 and owner.request_stream and Path('expire-feedback').exists():
        owner.deadline = self.clock()
    return delay

RouteScheduler.admit = expire_feedback_grant
RouteScheduler._poll_in = expire_during_feedback_admission

original = RecordedWorkerTurn.add
async def pause_after_read(self, kind, *args, **body):
    await original(self, kind, *args, **body)
    if kind == 'attempt.capacity_retry':
        os._exit(74)
    if kind == 'tool.result':
        Path('read-settled').touch()
        while not Path('allow-feedback').exists():
            await asyncio.sleep(.025)

RecordedWorkerTurn.add = pause_after_read
main()
"""

        def run(*args, expected=0):
            code, expired, out, err = fixture.invoke(cli, [*flags[:2], "swarm", *args], env, workspace, 40)
            assert code == expected and not expired and not script.failures, (out.decode(), err.decode(), script.failures)
            return json.loads(out) if out else err.decode()

        with holder.claim():
            worker_deadline = ["--member-timeout", "8"] if expires else []
            child = subprocess.Popen(
                [sys.executable, "-B", "-c", pause_after_read, *flags[:2], "swarm", "run", "--task",
                 "Read answer.txt and report the answer.", "--model", f"deepseek:{fixture.MODEL}", *worker_deadline],
                cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            try:
                deadline = time.monotonic() + 35
                while not (workspace / "read-settled").exists():
                    assert child.poll() is None and time.monotonic() < deadline
                    time.sleep(.025)
                if queued:
                    scheduler.start_generation(holder.id, 1)
                    member = scheduler.bind(holder.id, 1, 1, time.time() + 45)
                    assert scheduler.poll("occupier", member, "deepseek", fixture.MODEL) == 0
                if expires_after_grant:
                    (workspace / "expire-feedback").touch()
                if expires_during_admission:
                    (workspace / "expire-admission").touch()
                (workspace / "allow-feedback").touch()
                if queued:
                    with journal.transaction() as db:
                        while not db.execute("SELECT 1 FROM swarm_slots WHERE state='queued' AND request_stream IS NOT NULL").fetchone():
                            assert not feedback_seen.is_set() and child.poll() is None and time.monotonic() < deadline
                            time.sleep(.025)
                    if expires:
                        out, err = child.communicate(timeout=18)
                        assert child.returncode == 0, (out.decode(), err.decode())
                        failed = json.loads(out)["members"][0]
                        assert failed["state"] == "failed" and failed["result"]["timed_out"] is True
                        assert failed["dispatch_state"] == "saved_capacity_request"
                elif expires_during_admission:
                    out, err = child.communicate(timeout=25)
                    assert child.returncode == 75, (out.decode(), err.decode())
                elif expires_after_grant:
                    out, err = child.communicate(timeout=25)
                    assert child.returncode == 0, (out.decode(), err.decode())
                    failed = json.loads(out)["members"][0]
                    assert failed["state"] == "failed" and failed["dispatch_state"] == "saved_capacity_request"
                else:
                    assert feedback_seen.wait(30)
            finally:
                if child.poll() is None:
                    child.kill()
                child.communicate(timeout=10)
                release_feedback.set()
            if queued:
                scheduler.finish("occupier", "completed")

        requests_before_resume = 2 if cut == "sent" else 1
        assert len(script.requests) == requests_before_resume
        [batch] = journal.streams(str(workspace), "swarm")
        batch = batch["id"]
        [worker] = run("recovery", batch)["workers"]
        assert worker["retry_unknown"] == (cut == "sent")
        retry_args = ("resume", batch, "--generation", "1", "--member", "1")
        if cut == "sent":
            assert "Ineligible swarm members" in run(*retry_args, expected=2)
            assert len(script.requests) == requests_before_resume
            completed = run(*retry_args, "--retry-unknown")
            assert script.requests[1] == script.requests[2]
        elif expires:
            assert "expired before provider dispatch" in worker["reason"]
            [observed] = run("watch", batch, "--once", "--json")["members"]
            assert observed["deadline_scope"] == "route_queue"
            pending = run("usage", batch, "--attempts")["attempts"][-1]
            assert pending["state"] == "not_sent" and pending["deadline_scope"] == "route_queue"
            assert pending["usage"] is None and pending["batch_deadline_sequence"] > pending["batch_start_sequence"]
            completed = run(*retry_args)
        elif expires_during_admission:
            assert "never sent" in worker["reason"]
            with journal.transaction() as db:
                [slot] = db.execute("SELECT state,started_at FROM swarm_slots WHERE state='expired'")
                assert tuple(slot) == ("expired", None)
            completed = run(*retry_args)
        elif expires_after_grant:
            assert "never sent" in worker["reason"]
            with journal.transaction() as db:
                [slot] = db.execute("SELECT started_at,ended_at FROM swarm_slots WHERE state='expired_before_dispatch'")
                assert slot["started_at"] <= slot["ended_at"]
            completed = run(*retry_args)
        else:
            assert "never sent" in worker["reason"]
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-B", "-c", pause_after_read, *flags[:2], "swarm", *retry_args], env, workspace, 40,
            )
            assert code == 74 and not expired and len(script.requests) == 1, (out.decode(), err.decode())
            [recovering] = run("recovery", batch)["workers"]
            assert not recovering["retry_unknown"]
            completed = run("resume", batch, "--generation", "2", "--member", "1")
        assert completed["members"][0]["state"] == "completed"
        assert len(script.requests) == requests_before_resume + 1
        timeline = run("timeline", batch)["worker_events"]
        starts = [row for row in timeline if row["kind"] == "attempt.started"]
        assert len(starts) == 3 and len({row["turn_id"] for row in starts}) == 1
        [retry] = [row for row in timeline if row["kind"] in {"attempt.capacity_retry", "attempt.owner_retry"}]
        assert retry["kind"] == ("attempt.owner_retry" if cut == "sent" else "attempt.capacity_retry")
        assert retry["original_attempt_sequence"] == starts[1]["sequence"]
        assert starts[2]["retry_sequence"] == retry["sequence"]
        assert len([row for row in timeline if row["kind"] == "tool.result"]) == 1
        usage = run("usage", batch, "--attempts")
        [original] = [row for row in usage["attempts"] if row["start_sequence"] == starts[1]["sequence"]]
        assert original["state"] == ("unconfirmed" if cut == "sent" else "not_sent")
        if expires:
            assert original["batch_deadline_sequence"] == pending["batch_deadline_sequence"]


def test_operator_swarm_keeps_distinct_personas_and_the_old_roster_after_retirement(tmp_path):
    from benchmarks import replacement as fixture
    from grimoire import Grimoire
    from grimoire.models import MessageBlock, MessageRole, Spell
    from grimoire.personas import PersonaDraft
    from grimoire.store.repo import GrimoireRepo

    from wairu.sessions.swarm_assignments import read_recorded_swarm_draft
    from wairu.sessions.swarm_roles import REVIEW

    workspace = tmp_path / "work"
    workspace.mkdir()
    pack = tmp_path / "roles"
    pack.mkdir()
    GrimoireRepo.load(pack).write_spell(Spell(
        id="review/independent", name="Independent review", version="1.0.0",
        attributes={"grimoire_role": {"schema": "grimoire.role.v1", "output": REVIEW, "effects": ["read_fs"]}},
        raw_blocks=[MessageBlock(role=MessageRole.SYSTEM, content="Check the exact evidence before giving a finding.")],
    ))
    catalog = Grimoire(pack).persona_catalog()
    personas = [
        catalog.publish_persona(PersonaDraft.model_validate({
            "display_name": name,
            "modes": [{"purpose": "swarm_worker", "role_id": "review/independent", "output": REVIEW,
                       "engine": "lite", "route": "unused:suggested-route"}],
        }), operation_id=name)
        for name in ("Migration reviewer", "Recovery reviewer")
    ]
    selectors = [f"persona:{persona.persona_id}@{persona.sha256}" for persona in personas]

    class Review:
        lock = threading.Lock()
        requests, failures = [], []

        def answer(self, body):
            system = next(row["content"] for row in body["messages"] if row["role"] == "system")
            assert "Check the exact evidence before giving a finding." in system
            assert body["model"] == fixture.MODEL
            assert {tool["function"]["name"] for tool in body.get("tools", [])} <= {
                "list_dir", "glob", "grep", "read_file", "read_file_lines",
            }
            return "Checked. GOAL_COMPLETE"

    script = Review()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n")
        cli = Path(sys.executable).with_name("wairu")

        def run(*args, status=0):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, workspace, 40)
            assert code == status and not expired and not script.failures, (output, error, script.failures)
            return json.loads(output) if status == 0 else error.decode()

        listed = run("swarm", "roles")
        assert {row["id"] for row in listed if "persona_revision" in row} == set(selectors)
        command = ("swarm", "run", "--task", "Review the migration", "--task", "Review recovery",
                   "--model", f"deepseek:{fixture.MODEL}", "--member-role", "1=" + selectors[0],
                   "--member-role", "2=" + selectors[1])
        report = run(*command, "--request-id", REQUEST_ID)
        assert report["state"] == "completed"
        roles = [member["role"] for member in report["members"]]
        assert [role["persona"]["sha256"] for role in roles] == [persona.sha256 for persona in personas]
        assert roles[0]["id"] == roles[1]["id"] and roles[0]["sha256"] == roles[1]["sha256"]
        assert len(script.requests) == 2

        first = personas[0]
        catalog.publish_persona(None, persona_id=first.persona_id, expected_sha256=first.sha256,
                               operation_id="retire-migration", retire=True)
        reopened = run("swarm", "status", report["batch_id"])
        assert [member["role"] for member in reopened["members"]] == roles
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        assert read_recorded_swarm_draft(journal, str(workspace), report["batch_id"]).roles == tuple(selectors)
        refusal = run(*command, "--request-id", FOLLOW_ID, status=2)
        assert "persona changed" in refusal.lower() and "inspection" in refusal, refusal
        assert len(script.requests) == 2


def test_openrouter_swarm_resume_and_follow_require_the_saved_upstream(tmp_path):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    selected = {"only": ["fixture/standard"], "allow_fallbacks": False, "require_parameters": True}
    model = "vendor/model"

    class Reviewer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert body["provider"] == selected
            if len(self.requests) == 1:
                return fixture.HttpFailure(401, {"message": "Synthetic rejected request"})
            return "Reviewed. GOAL_COMPLETE"

    script = Reviewer()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + (
            f'\n[providers.pinned]\ntype="openrouter"\napi_key="{fixture.KEY}"\nbase_url="{endpoint}/v1"\n'
            f'default_model="{model}"\nresponses_api="never"\nguarded_endpoint="fixture/standard"\n'
            '[providers.pinned.provider_preferences]\nonly=["fixture/standard"]\n'
            'allow_fallbacks=false\nrequire_parameters=true\n'
        ))
        cli = Path(sys.executable).with_name("wairu")

        def run(*args, status=0):
            code, expired, output, error = fixture.invoke(cli, [*flags[:2], *args], env, workspace, 45)
            assert code == status and not expired and not script.failures, (output.decode(), error.decode(), script.failures)
            return json.loads(output) if output else error.decode()

        batch = run("swarm", "run", "--task", "Review the fixture", "--model", f"pinned:{model}")
        [member] = batch["members"]
        assert member["state"] == "failed"
        scope = member["requested_route"]["openrouter_policy_scope"]
        original = profile.read_text()
        alternate = original.replace('only=["fixture/standard"]', 'only=["fixture/turbo"]')
        profile.write_text(alternate)
        resume = ("swarm", "resume", batch["batch_id"], "--generation", "1", "--member", "1", "--retry-unknown")
        assert "admitted OpenRouter routing policy changed" in run(*resume, status=2)
        assert len(script.requests) == 1
        profile.write_text(original)
        recovered = run(*resume)
        assert recovered["members"][0]["state"] == "completed"
        follow = ("swarm", "follow", member["agent_id"], "Confirm the review")
        continued = run(*follow)
        assert continued["members"][0]["requested_route"]["openrouter_policy_scope"] == scope
        assert len(script.requests) == 3
        profile.write_text(alternate)
        rejection = run(*follow, status=2)
        assert "admitted OpenRouter routing policy changed" in rejection
        assert len(script.requests) == 3


class DirectReviews:
    def __init__(self, named):
        self.named = named
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []
        self.held = threading.Event()
        self.release = threading.Event()
        self.beta_deliveries = []

    def answer(self, body):
        messages = body["messages"]
        tools = {tool["function"]["name"] for tool in body.get("tools", [])}
        if not tools <= {"list_dir", "grep", "glob", "read_file", "read_file_lines"}:
            raise ValueError(f"Unexpected direct swarm tool catalog {tools}")
        assignment = next(row["content"] for row in messages if row["role"] == "user").removeprefix("Task: ")
        route = "/plain/v1/chat/completions" if self.named and assignment == "Inspect beta.txt for review." else "/v1/chat/completions"
        if self.requests[-1]["path"] != route:
            raise ValueError("A worker was sent to the wrong native endpoint")
        system = next(row["content"] for row in messages if row["role"] == "system")
        if ("Trace the changed behavior" in system) != (assignment == "Inspect alpha.txt for review."):
            raise ValueError("Unexpected role assigned to a worker")
        last = messages[-1]
        if last["content"] == (
            "Continue your previous review with this new assignment.\n\n"
            "Task: Recheck your original evidence and keep attribution."
        ):
            if "1|Alpha source" not in json.dumps(messages):
                raise ValueError("Continuation lost its original read")
            return "Alpha follow-up verified. GOAL_COMPLETE"
        expected = {"Inspect alpha.txt for review.": "alpha.txt", "Inspect beta.txt for review.": "beta.txt"}
        name = expected[assignment]
        if last["content"] == f"Task: {assignment}":
            if "read_file_lines" not in tools:
                raise ValueError("Worker cannot access its native reader")
            return "inspect", "read_file_lines", {"path": name, "offset": 1, "limit": 1}
        feedback = next(row["content"] for row in reversed(messages) if row["role"] == "tool")
        rows = json.loads(feedback)["lines"]
        if rows != [f"1|{name.split('.')[0].title()} source"]:
            raise ValueError(f"Unexpected native read {rows}")
        if name == "beta.txt":
            self.beta_deliveries.append(feedback)
            if len(self.beta_deliveries) == 1:
                def hold():
                    self.held.set()
                    self.release.wait(30)
                    return "Interrupted beta result. GOAL_COMPLETE"

                return hold
        return f"Verified {name}. GOAL_COMPLETE"


@pytest.mark.parametrize("cut", [False, True])
def test_worker_stops_before_another_openrouter_request_at_its_observed_cost_limit(tmp_path, monkeypatch, cut):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "alpha.txt").write_text("A measured read.\n")
    model = "z-ai/glm-5.3-flash"

    class Review:
        lock = threading.Lock()
        requests, failures = [], []

        def answer(self, body):
            assert len(self.requests) == 1 and body["model"] == model
            return "read", "read_file_lines", {"path": "alpha.txt"}

    render = fixture.completion

    def reported_fee(body, answer):
        mime, content = render(body, answer)
        if mime == "application/json":
            parsed = json.loads(content)
            parsed["usage"]["cost"] = 0.006
            parsed["provider"] = "Fixture Upstream"
            return mime, json.dumps(parsed)
        lines = []
        for line in content.splitlines(keepends=True):
            if line.startswith("data: {"):
                frame = json.loads(line[6:])
                if frame.get("usage"):
                    frame["usage"]["cost"] = 0.006
                    frame["provider"] = "Fixture Upstream"
                    line = "data: " + json.dumps(frame) + "\n"
            lines.append(line)
        return mime, "".join(lines)

    monkeypatch.setattr(fixture, "completion", reported_fee)
    script = Review()
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        config = Path(flags[1])
        with config.open("a") as stream:
            stream.write(f'\n[providers.openrouter]\napi_key="{fixture.KEY}"\nbase_url="{endpoint}/v1"\n'
                         f'default_model="{model}"\n[wairu.subagents]\nmax_cost_per_child=0.005\n')
        cli = Path(sys.executable).with_name("wairu")
        command = [*flags[:2], "swarm", "run", "--task", "Read alpha.txt and return the finding",
                   "--model", f"openrouter:{model}", "--stream", "--request-id", REQUEST_ID]

        def run(*arguments, status=0):
            code, expired, out, err = fixture.invoke(cli, [*flags[:2], *arguments], env, workspace, 45)
            assert code == status and not expired, (out, err)
            return json.loads(out)

        if cut:
            runner = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
original = RecordedWorkerTurn.add
async def after_tool(self, kind, key, **body):
    await original(self, kind, key, **body)
    if kind == 'tool.result':
        os.killpg(os.getpid(), signal.SIGKILL)
RecordedWorkerTurn.add = after_tool
main()
"""
            code, expired, out, err = fixture.invoke(sys.executable, ["-B", "-c", runner, *command], env, workspace, 45)
            assert code == -signal.SIGKILL and not expired, (out, err)
            [batch] = run("swarm", "list")
            report = run("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", "--retry-unknown", status=1)
        else:
            report = run(*command[2:])
        assert report["state"] == "partial" and len(script.requests) == 1 and not script.failures
        [member] = report["members"]
        assert member["state"] == "failed"
        assert member["result"]["error"] == "worker_cost_limit: Observed worker spend $0.006 reached $0.005"
        assert member["result"]["tools_used"] == ["read_file_lines"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        with journal.transaction() as db:
            assert db.execute("SELECT count(*) FROM events WHERE kind='attempt.started'").fetchone()[0] == 1
        usage = run("swarm", "usage", report["batch_id"], "--attempts")
        assert usage["reported_fees_usd"] == 0.006 and len(usage["provider_requests"]) == 1
        [attempt] = usage["attempts"]
        comparison = usage["input_comparison"]
        assert comparison["paired_requests"] == 1
        assert comparison["reported_input_tokens"] == attempt["usage"]["input_tokens"]
        assert comparison["estimated_input_tokens"] == usage["provider_requests"][0]["routes"][0]["native_input"]["input_tokens"]
        assert attempt["provider_usage"]["upstream_provider"] == "Fixture Upstream"
        assert usage["upstream_providers"] == [
            {"provider": "Fixture Upstream", "reports": 1, "input_tokens": attempt["usage"]["input_tokens"],
             "reported_fees_usd": 0.006, "fee_calls": 1, "input_comparison": comparison}
        ]
        plain = run("swarm", "usage", report["batch_id"], "--member", "1", "--generation", "1")
        assert plain["input_comparison"] == comparison and plain["upstream_providers"] == usage["upstream_providers"]
        timeline = run("swarm", "timeline", report["batch_id"], "--member", "1")
        assert [e["spend_stop"] for e in timeline["batch_events"] if "spend_stop" in e] == ["worker_cost_limit"]


def test_recorded_swarm_follows_a_stalled_worker_from_its_verified_reads(tmp_path):
    pytest.importorskip("openai")
    from benchmarks import replacement

    from wairu.sessions.tool_outcomes import TOOL_READ_CYCLE_MESSAGE, TOOL_READ_CYCLE_STALLED

    instruction = "Summarize the two saved findings and finish the review."

    class Reviews(DirectReviews):
        def answer(self, body):
            messages = body["messages"]
            assignment = next(row["content"] for row in messages if row["role"] == "user")
            if "check once" in assignment:
                return "Independent review complete. GOAL_COMPLETE"
            feedback = [row for row in messages if row["role"] == "tool"]
            assert [row["tool_call_id"] for row in feedback] == [f"read-{i}" for i in range(len(feedback))]
            if messages[-1]["content"].endswith(instruction):
                assert len(feedback) == 4 and all("enabled = true" in row["content"] for row in feedback)
                assert any(row["content"] == "Both sources contained the same settings." for row in messages[:-1])
                return "The two saved findings agree. GOAL_COMPLETE"
            if len(feedback) < 4:
                path = ("alpha.txt", "beta.txt")[len(feedback) % 2]
                assert any(tool["function"]["name"] == "read_file_lines" for tool in body.get("tools", []))
                return f"read-{len(feedback)}", "read_file_lines", {"path": path, "limit": 1}
            assert len(feedback) == 4 and not body.get("tools")
            assert messages[-1]["content"].startswith("The same sequence of local reads")
            return "Both sources contained the same settings."

    workspace = tmp_path / "work"
    workspace.mkdir()
    for name in ("alpha.txt", "beta.txt"):
        (workspace / name).write_text("enabled = true\n")
    manifest = workspace / "reviews.json"
    manifest.write_text(json.dumps({
        "description": "Review local reads", "prompt_template": "Review {{item}}",
        "items": ["alternating sources", "check once"], "model": f"deepseek:{replacement.MODEL}",
    }))
    script = Reviews(False)
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        entry = Path(sys.executable).with_name("wairu")
        opts = ["--config", str(tmp_path / "wairu.toml"), "swarm"]

        def cli(*args):
            code, expired, output, stderr = replacement.invoke(entry, [*opts, *args], env, workspace, 45)
            assert not expired and not script.failures, (stderr, script.failures)
            return code, output, stderr

        code, output, stderr = cli("run", "--manifest", str(manifest))
        assert code == 0, stderr
        first = json.loads(output)
        looping, sibling = first["members"]
        assert looping["state"] == "failed" and looping["result"]["error"] == TOOL_READ_CYCLE_STALLED
        assert TOOL_READ_CYCLE_MESSAGE in looping["result"]["summary"]
        transcript = looping["result"]["transcript"]
        assert transcript["session_id"] == looping["result"]["session_id"]
        assert sibling["state"] == "completed" and len(script.requests) == 6
        journal = SessionJournal(tmp_path / "home/.local/share/wairu/journal")
        [stop] = [row["body"] for stream in journal.streams(str(workspace), "swarm-turn")
                  for row in journal.replay(str(workspace), "swarm-turn", stream["id"]) if row["kind"] == "tools.stalled"]
        assert stop["cycle_length"] == 2 and stop["step"] == 3 and stop["reason"] == TOOL_READ_CYCLE_STALLED

        path = tmp_path / "sessions" / f"{transcript['session_id']}.json"
        original = path.read_bytes()
        edited = json.loads(original)
        next(row for row in edited["messages"] if row["role"] == "tool")["content"] = "Changed earlier evidence."
        path.write_text(json.dumps(edited))
        follow = ("follow", looping["agent_id"], instruction)
        refused, _, stderr = cli(*follow)
        assert refused != 0 and b"conversation changed" in stderr, stderr
        assert len(script.requests) == 6
        path.write_bytes(original)

        code, output, stderr = cli(*follow, "--request-id", FOLLOW_ID)
        assert code == 0, stderr
        second = json.loads(output)
        [continued] = second["members"]
        assert second["batch_id"] != first["batch_id"] and continued["agent_id"] == looping["agent_id"]
        assert continued["state"] == "completed" and continued["result"]["summary"] == "The two saved findings agree."
        assert len(script.requests) == 7
        replayed, output, stderr = cli(*follow, "--request-id", FOLLOW_ID)
        assert replayed == 0 and json.loads(output) == {**second, "submission_reused": True}, stderr
        assert len(script.requests) == 7


def test_settle_one_checked_writer_when_its_sibling_checkout_changed(tmp_path):
    from benchmarks import replacement as fixture

    origin = tmp_path / "work"
    origin.mkdir()
    (origin / "result.txt").write_text("value=old\n")
    fixture.git(origin, "init", "-qb", "main")
    fixture.git(origin, "add", ".")
    fixture.git(origin, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    verifier = tmp_path / "check.toml"
    command = [sys.executable, "-B", "-c", "from pathlib import Path; assert Path('result.txt').read_text() == 'value=new\\n'"]
    verifier.write_text(f'version=1\n[[checks]]\nname="result"\ntimeout_seconds=10\nargv={json.dumps(command)}\n')

    class Writer:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if feedback := fixture.native_feedback(body["messages"], "edit"):
                assert json.loads(feedback[-1][1])["draft_check"]["state"] == "passed"
                return "Checked the assigned file. GOAL_COMPLETE"
            return "edit", "patch_file", {
                "path": "result.txt", "old_string": "old", "new_string": "new",
            }

    host = """
import os
from llmcore.api import LLMCore
from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts

if os.getenv("HOLD_FIXTURE_RESULTS"):
    record = SwarmReceipts.record

    async def hold(self, command, kind, body, **kwargs):
        if kind == "member.result":
            raise ValueError("fixture result publication unavailable")
        return await record(self, command, kind, body, **kwargs)

    SwarmReceipts.record = hold
else:
    async def no_client(*args, **kwargs):
        raise AssertionError("Retained results require no session store or model client")

    LLMCore.create = no_client
main()
"""
    model = Writer()
    entry = Path(sys.executable).with_name("wairu")
    with fixture.serve(model) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        with profile.open("a") as saved:
            saved.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n')

        def run(*args, inject=False, expected=0):
            executable = entry
            launch = [*flags[:2], *args]
            if inject or args[:2] == ("swarm", "resume"):
                executable = sys.executable
                launch = ["-B", "-c", host, *launch]
            proc_env = {**env, **({"HOLD_FIXTURE_RESULTS": "1"} if inject else {})}
            code, expired, out, err = fixture.invoke(executable, launch, proc_env, origin, 65)
            assert code == expected and not expired, (out, err, model.failures)
            return json.loads(out) if not expected else " ".join(err.decode().replace("│", " ").split())

        first, second = (tmp_path / name for name in ("first", "second"))
        assignments = [
            run("worktree", "create", str(path), "--target", "main", "--owns", "result.txt",
                "--verifier-profile", str(verifier))["assignment"]
            for path in (first, second)
        ]
        run_args = ["swarm", "run", "--task", "Update result.txt in the first worktree.",
                    "--task", "Update result.txt in the second worktree.", "--model", f"deepseek:{fixture.MODEL}"]
        for ordinal, assignment in enumerate(assignments, 1):
            run_args.extend(("--worktree", f"{ordinal}={assignment}", "--draft-check", f"{ordinal}=result",
                             "--require-edit", str(ordinal), "--require-edit-path", f"{ordinal}=result.txt"))
        before = run(*run_args, inject=True)
        assert before["state"] == "open" and all(member.get("retained_completion") for member in before["members"])
        assert len(model.requests) == 4 and not model.failures
        assert (first / "result.txt").read_text() == (second / "result.txt").read_text() == "value=new\n"
        profile.write_text(profile.read_text().replace(f'api_key="{fixture.KEY}"', 'api_key=""'))
        batch = before["batch_id"]
        (second / "result.txt").write_text("value=owner\n")
        settle_at = ("swarm", "resume", batch, "--generation", "1", "--settle", "--at", str(before["through_seq"]))

        refusal = run(*settle_at, expected=2)
        assert "Member 2" in refusal and "Restore the verified revision." in refusal
        assert run("swarm", "status", batch)["through_seq"] == before["through_seq"]
        recovery = run("swarm", "recovery", batch, "--member", "1")
        [choice] = [choice for choice in recovery["choices"] if choice["action"] == "settle"]
        assert choice["members"] == [1] and choice["command"].endswith("--member 1")
        one = run(*settle_at, "--member", "1")
        assert one["state"] == "open" and one["through_seq"] == before["through_seq"] + 1
        assert one["members"][0]["state"] == "completed" and one["members"][1]["retained_completion"]
        assert run(*settle_at, "--member", "1") == one
        assert "reviewed roster has changed" in run(*settle_at, "--member", "2", expected=2).lower()
        assert (second / "result.txt").read_text() == "value=owner\n"

        (second / "result.txt").write_text("value=new\n")
        finish = (*settle_at[:-1], str(one["through_seq"]), "--member", "2")
        assert "at most once" in run(*finish, "--member", "2", expected=2)
        done = run(*finish)
        assert done["state"] == "completed" and done["generation"] == 1
        assert done["members"][0] == one["members"][0]
        assert all(member["result"]["verified_draft"]["state"] == "passed" for member in done["members"])
        assert run(*finish) == done
        assert "reviewed roster has changed" in run(*finish[:-1], "1", expected=2).lower()
        assert len(model.requests) == 4 and not model.failures


@pytest.mark.parametrize("when", ["before", "after", "contention", "deadline"])
def test_member_result_settlement_failure_preserves_running_sibling(tmp_path, when):
    import wairu
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    marker = tmp_path / "result-publication-interrupted"
    manifest = workspace / "reviews.json"
    manifest.write_text(json.dumps({
        "description": "Isolate final result settlement",
        "prompt_template": "Review {{item}}",
        "items": ["first item", "sibling item"],
        "model": f"deepseek:{fixture.MODEL}",
    }))
    host = r"""
import asyncio
import json
import os
import sqlite3
from pathlib import Path

from llmcore.api import LLMCore
from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.subagents import SubagentRunner

original = SwarmReceipts.record
run_turn = SubagentRunner._run_recorded_worker_turn

async def delay_after_closed_turn(self, *args, **kwargs):
    result = await run_turn(self, *args, **kwargs)
    if os.getenv("FIXTURE_RESULT_FAILURE") == "deadline" and self._child_index == 1:
        Path(os.environ["FIXTURE_RESULT_MARKER"]).touch()
        await asyncio.Event().wait()
    return result

async def record(self, command, kind, body, **kwargs):
    timing = os.getenv("FIXTURE_RESULT_FAILURE")
    marker = Path(os.environ.get("FIXTURE_RESULT_MARKER", ""))
    if timing in {"before", "after", "contention"} and kind == "member.result" and body["ordinal"] == 1:
        if timing == "contention" and marker.is_file():
            return await original(self, command, kind, body, **kwargs)
        if timing == "after":
            await original(self, command, kind, body, **kwargs)
        marker.write_text(json.dumps(body["result"]))
        if timing == "contention":
            error = sqlite3.OperationalError("fixture database is busy")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        raise ValueError("injected member-result acknowledgement failure")
    return await original(self, command, kind, body, **kwargs)

if os.getenv("FIXTURE_OFFLINE_SETTLEMENT"):
    async def unavailable(*args, **kwargs):
        raise AssertionError("Offline settlement unexpectedly opened a model client")
    LLMCore.create = unavailable

SwarmReceipts.record = record
SubagentRunner._run_recorded_worker_turn = delay_after_closed_turn
main()
"""

    sibling_opened = threading.Event()

    class Reviews:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            prompt = next(row["content"] for row in body["messages"] if row["role"] == "user")
            if "first item" in prompt:
                def finish_first():
                    if not sibling_opened.wait(20):
                        raise ValueError("The sibling never entered the provider")
                    return "First answer. GOAL_COMPLETE"
                return finish_first

            def finish_sibling():
                sibling_opened.set()
                deadline = time.monotonic() + 25
                while not marker.exists():
                    if time.monotonic() >= deadline:
                        raise ValueError("The final reply did not reach the interruption point")
                    time.sleep(0.05)
                time.sleep(0.2)
                return "Sibling answer. GOAL_COMPLETE"
            return finish_sibling

    with fixture.serve(script := Reviews()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])

        def run(*args, failure=None):
            injected = {"FIXTURE_RESULT_FAILURE": failure, "FIXTURE_RESULT_MARKER": str(marker)} if failure else {}
            code, expired, out, err = fixture.invoke(
                sys.executable, ["-B", "-c", host, *flags[:2], "swarm", *args],
                {**env, **injected}, workspace, 75,
            )
            assert code == 0 and not expired and not script.failures, (out, err, script.failures)
            return json.loads(out)

        options = ("--member-timeout", "10") if when == "deadline" else ()
        report = run("run", "--manifest", str(manifest), *options, failure=when)
        assert marker.exists() and len(script.requests) == 2
        first, sibling = report["members"]
        assert sibling["state"] == "completed" and sibling["result"]["summary"] == "Sibling answer."
        batch = report["batch_id"]
        if when in {"after", "contention"}:
            assert report["state"] == "completed"
            assert first["state"] == "completed" and first["result"]["summary"] == "First answer."
            assert first["result"] == json.loads(marker.read_text())
            return
        if when == "before":
            assert report["state"] == "open" and report["generation"] == 1
            assert first["state"] == "started"
            assert first["retained_completion"] and "result" not in first
            from wairu.sessions.swarm_view import project_swarm_view

            [node] = [row for row in project_swarm_view(batch, report)["nodes"] if row["id"] == first["id"]]
            assert node["state"] == "result settlement pending"
            profile = Path(flags[1])
            profile.write_text(profile.read_text().replace(f'api_key="{fixture.KEY}"', 'api_key=""'))
            env["FIXTURE_OFFLINE_SETTLEMENT"] = "1"
            recovered = run("recovery", batch)
            assert recovered["workers"][0]["action"] == "settle"
            assert recovered["workers"][1]["action"] is None
            cursor = recovered["through_seq"]
            command = ("resume", batch, "--generation", "1", "--settle", "--at", str(cursor))
            settled = run(*command)
            assert settled["state"] == "completed" and settled["generation"] == 1
            assert settled["through_seq"] == cursor + 2
            assert settled["members"][0]["result"] == json.loads(marker.read_text())
            assert settled["members"][1] == sibling
            assert run(*command) == settled
            assert len(script.requests) == 2
            return
        assert report["state"] == "partial"
        assert first["state"] == "failed" and first["result"]["timed_out"] is True
        assert first["dispatch_state"] == "saved_worker_turn"
        recovered = run("recovery", batch)
        recovery = recovered["workers"][0]
        assert recovery["action"] == "resume" and recovery["retry_unknown"] is False
        assert "saved result" in recovery["reason"]
        assert recovered["workers"][1]["action"] is None
        prior_sibling = sibling
        settled = run("resume", batch, "--generation", "1", "--member", "1")
        assert settled["state"] == "completed" and settled["generation"] == 2
        [first, sibling] = settled["members"]
        assert first["state"] == "completed" and first["result"]["summary"] == "First answer."
        assert "result_settlement_pending" not in first
        assert first["history"][-1]["result"]["timed_out"] is True
        assert sibling == prior_sibling
        assert len(script.requests) == 2


@pytest.mark.parametrize("outcome", ["completed", "partial", "unfinished", "plain-resume"])
def test_operator_swarm_seals_saved_results_without_provider_credentials(tmp_path, outcome):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    host = """
import asyncio
import os
import signal

from wairu.cli.main import main
from wairu.sessions.swarm_receipts import SwarmReceipts

original = SwarmReceipts.record
published = asyncio.Event()

async def cut(self, command, kind, body, **kwargs):
    if kind == "batch.closed":
        os.kill(os.getpid(), signal.SIGKILL)
    await original(self, command, kind, body, **kwargs)
    if kind == "member.result" and body["ordinal"] == 1:
        published.set()

member_event = SwarmReceipts.member_event

async def cut_unfinished(self, ordinal, result, **kwargs):
    if os.environ["FIXTURE_RESULT_CUT"] == "unfinished" and ordinal == 2 and result is not None:
        await published.wait()
        os.kill(os.getpid(), signal.SIGKILL)
    return await member_event(self, ordinal, result, **kwargs)

SwarmReceipts.record = cut
SwarmReceipts.member_event = cut_unfinished
main()
"""

    class Reviews:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            prompt = next(row["content"] for row in body["messages"] if row["role"] == "user")
            if outcome == "partial" and "Second fixture" in prompt:
                return "This fixture requires an owner decision. NEEDS_ESCALATION"
            return "Reviewed the fixture. GOAL_COMPLETE"

    with fixture.serve(script := Reviews()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        code, expired, _, err = fixture.invoke(sys.executable, [
            "-B", "-c", host, *flags[:2], "swarm", "run", "--model", f"deepseek:{fixture.MODEL}",
            "--task", "First fixture", "--task", "Second fixture",
        ], {**env, "FIXTURE_RESULT_CUT": outcome}, workspace, 60)
        assert code == -signal.SIGKILL and not expired and not script.failures, (err, script.failures)
        original_requests = len(script.requests)
    config = Path(flags[1])
    config.write_text(config.read_text().replace(f'api_key="{fixture.KEY}"', 'api_key=""'))

    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    [batch] = journal.streams(str(workspace), "swarm")
    batch_id = batch["id"]
    before = read_swarm(journal, str(workspace), batch_id)
    assert before["state"] == "open"

    def cli(*args, expected=0):
        entry = Path(sys.executable).with_name("wairu")
        code, expired, out, err = fixture.invoke(entry, [*flags[:2], "swarm", *args], env, workspace, 40)
        assert code == expected and not expired, (out, err)
        return err.decode() if expected else json.loads(out)

    recovery = cli("recovery", batch_id)
    choices = [choice for choice in recovery["choices"] if choice["action"] == "settle"]
    resume = ("resume", batch_id, "--generation", "1", "--settle", "--at", str(before["through_seq"]))
    if outcome == "unfinished":
        assert not choices
        assert "unfinished" in cli(*resume, expected=2)
        assert read_swarm(journal, str(workspace), batch_id) == before
        return

    [choice] = choices
    assert original_requests == 2 and choice["retry_unknown"] is False
    assert shlex.split(choice["command"])[2:] == list(resume)
    attempts = cli("usage", batch_id, "--attempts")["attempts"]
    assert len(attempts) == 2
    if outcome == "completed":
        from wairu.sessions.swarm_receipts import SwarmReceipts

        receipt = SwarmReceipts(journal, str(workspace), before["session_id"], batch_id)
        with receipt.claim():
            assert "coordinator_active" in cli("recovery", batch_id)["blockers"]
            assert "Another coordinator owns this stream" in cli(*resume, expected=2)
        assert read_swarm(journal, str(workspace), batch_id) == before
    assert "reviewed roster" in cli(*resume[:-1], str(before["through_seq"] - 1), expected=2)
    after = cli("resume", batch_id, "--generation", "1") if outcome == "plain-resume" else cli(*resume)
    assert after["state"] == ("completed" if outcome == "plain-resume" else outcome) and after["generation"] == 1
    assert before["members"] == after["members"] and after["through_seq"] == before["through_seq"] + 1
    assert cli(*resume) == after
    if outcome == "plain-resume":
        assert cli("resume", batch_id, "--generation", "1") == after
    assert cli("usage", batch_id, "--attempts")["attempts"] == attempts


@pytest.mark.parametrize("boundary", ["saved", "settled", "closed", "proposal", "missing-read", "staged"])
def test_operator_swarm_checks_saved_terminal_replies_without_starting_a_provider(tmp_path, boundary):
    import inspect

    from benchmarks import replacement
    from llmcore.api import LLMCore

    from wairu.sessions.spending import BudgetLedger

    if boundary == "staged" and "settled_only" not in inspect.signature(LLMCore.recover_card_native_completion).parameters:
        pytest.skip("Requires llmcore recovery that can require an existing charge")
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("One known observation.\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "description": "Verify a local observation",
        "prompt_template": "Review {{item}}.",
        "items": ["the evidence"],
        "model": f"deepseek:{replacement.MODEL}",
        "member_required_reads": [[{"path": "evidence.txt", "start": 1, "end": 1}]],
    }))

    class Review(DirectReviews):
        def answer(self, body):
            if boundary == "missing-read":
                return "The observation is ready. GOAL_COMPLETE"
            if len(self.requests) == 1:
                return "read-observation", "read_file_lines", {"path": "evidence.txt", "offset": 1, "limit": 1}
            assert "1|One known observation." in replacement.native_feedback(body["messages"], "read-observation")[-1][1]
            return "The observation is ready. GOAL_COMPLETE"

    host = """
import os
from llmcore.api import LLMCore
from llmcore.providers.manager import ProviderManager
from llmcore.sessions.manager import SessionManager
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
from wairu.sessions.tool_dispatch import ToolDispatcher

boundary = os.environ["WAIRU_TEST_REPLY_BOUNDARY"]
if os.environ.get("WAIRU_TEST_REPLY_OFFLINE"):
    def provider_started(*args, **kwargs):
        raise AssertionError("Saved reply settlement started a provider")
    async def model_started(*args, **kwargs):
        raise AssertionError("Saved reply settlement requested another response")
    ProviderManager._initialize_configured_provider = provider_started
    LLMCore.chat = LLMCore.chat_with_usage = model_started
else:
    require = ToolDispatcher._require_coding_settlement
    add = RecordedWorkerTurn.add
    publish = SessionManager.save_session_if_input
    async def cut_before_settlement(self, spend, receipts):
        await require(self, spend, receipts)
        if isinstance(receipts, RecordedWorkerTurn):
            final = receipts.provider_attempt["step"] == 1
            if (boundary == "saved" and final) or boundary in ("proposal", "missing-read"):
                os._exit(74)
    async def cut_after_append(self, kind, key, **body):
        await add(self, kind, key, **body)
        if ((boundary == "settled" and kind == "attempt.settled" and body["step"] == 1)
                or (boundary == "closed" and kind == "turn.closed")):
            os._exit(74)
    async def cut_before_publication(self, session, pin):
        assistant = session.messages[-1]
        if session.id.startswith("swarm-") and not assistant.tool_calls and "GOAL_COMPLETE" in assistant.content:
            os._exit(74)
        return await publish(self, session, pin)
    ToolDispatcher._require_coding_settlement = cut_before_settlement
    RecordedWorkerTurn.add = cut_after_append
    if boundary == "staged":
        SessionManager.save_session_if_input = cut_before_publication
main()
"""
    with replacement.serve(script := Review(False)) as endpoint:
        env, options = replacement.configure("wairu", tmp_path, endpoint)
        package_path = str(Path(wairu.__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (package_path, os.environ.get("PYTHONPATH"))))
        env["WAIRU_TEST_REPLY_BOUNDARY"] = boundary
        profile = Path(options[1])
        profile.write_text(profile.read_text().replace('type="json"', 'type="sqlite"'))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        ledger = BudgetLedger(journal, str(workspace))
        budget = ledger.create(1_000_000_000, 256)

        def cli(*args, code=0):
            status, expired, out, err = replacement.invoke(
                sys.executable, ["-B", "-c", host, *options[:2], "swarm", *args], env, workspace, 180,
            )
            assert status == code and not expired, (out, err, script.failures)
            return json.loads(out) if status == 0 else err.decode()

        cli("run", "--manifest", str(manifest), "--budget", budget, code=74)
        assert not script.failures and len(script.requests) == (1 if boundary in {"proposal", "missing-read"} else 2)

    profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"', 'api_key=""'))
    env["WAIRU_TEST_REPLY_OFFLINE"] = "1"
    [batch] = journal.streams(str(workspace), "swarm")
    batch_id = batch["id"]
    roster = read_swarm(journal, str(workspace), batch_id)
    args = ("resume", batch_id, "--generation", "1", "--settle", "--at", str(roster["through_seq"]))
    [worker] = journal.streams(str(workspace), "swarm-turn")
    before = journal.events(str(workspace), "swarm-turn", worker["id"])
    charges = ledger.status(budget, attempts=True)
    assert charges["held"] == 0 and all(row["state"] == "settled" for row in charges["attempts"])
    if boundary == "staged":
        with journal.transaction() as db:
            assert db.execute("SELECT count(*) FROM card_native_completions").fetchone()[0] == 1

    if boundary in {"proposal", "missing-read"}:
        assert "unfinished" in cli(*args, code=2)
        assert read_swarm(journal, str(workspace), batch_id) == roster
        assert journal.events(str(workspace), "swarm-turn", worker["id"]) == before
    else:
        finished = cli(*args)
        [member] = finished["members"]
        result = member["result"]
        assert finished["state"] == "completed" and finished["generation"] == 1
        assert result["read_evidence"]["verified"] and result["summary"] == "The observation is ready."
        assert result["tools_used"] == ["read_file_lines"] and result["transcript"]["messages"] >= 4
        events = journal.events(str(workspace), "swarm-turn", worker["id"])
        assert [row["kind"] for row in events[len(before):]] == {
            "saved": ["attempt.reconciled", "turn.closed"], "settled": ["turn.closed"], "closed": [],
            "staged": ["attempt.reconciled", "turn.closed"],
        }[boundary]
        if boundary == "staged":
            with journal.transaction() as db:
                assert db.execute("SELECT count(*) FROM card_native_completions").fetchone()[0] == 0
            [staged] = [attempt for attempt in charges["attempts"] if attempt.get("completion_saved")]
            del staged["completion_saved"]
        assert cli(*args) == finished
    assert ledger.status(budget, attempts=True) == charges


@pytest.mark.skipif(os.name != "posix", reason="exercises a worker coordinator killed before dispatch")
@pytest.mark.parametrize("guarded", [False, True], ids=["buffered", "guarded"])
def test_operator_swarm_resumes_available_routes_without_resending_other_workers(tmp_path, guarded):
    from benchmarks import replacement as fixture
    from llmcore import LLMCore

    workspace = tmp_path / "work"
    workspace.mkdir()
    startup_log = tmp_path / "provider-startup.out"
    names = ("deepseek", "review-ready", "review-last")
    assignments = ("Review the first fixture.", "Review the available fixture.", "Review the last fixture.")
    manifest = tmp_path / "roster.json"
    manifest.write_text(json.dumps({
        "description": "Independent fixture reviews", "prompt_template": "{{item}}", "items": assignments,
        "member_models": [f"{name}:{fixture.MODEL}" for name in names],
    }))
    cut_after_open = _TRACE_PROVIDER_STARTUP + """
import signal
from wairu.sessions.swarm_receipts import SwarmReceipts

original = SwarmReceipts.record
async def cut(self, command, kind, body, **kwargs):
    await original(self, command, kind, body, **kwargs)
    if kind == "batch.opened":
        os.kill(os.getpid(), signal.SIGKILL)
SwarmReceipts.record = cut
main()
"""

    class Reviews:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            prompt = next(row["content"] for row in body["messages"] if row["role"] == "user")
            assert sum(assignment in prompt for assignment in assignments) == 1
            return "Reviewed the fixture once. GOAL_COMPLETE"

    with fixture.serve(script := Reviews()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        env["SWARM_PROVIDER_STARTUP"] = str(startup_log)
        config = Path(flags[1])
        profile = config.read_text().replace(f'api_key="{fixture.KEY}"\n', "", 1)
        for name in names[1:]:
            profile += (f'\n[providers.{name}]\ntype="deepseek"\nbase_url="{endpoint}/{name}/v1"\n'
                        f'default_model="{fixture.MODEL}"\nthinking="disabled"\n')
        profile += (f'\n[providers.unrelated]\ntype="deepseek"\nbase_url="{endpoint}/unrelated/v1"\n'
                    f'api_key="{fixture.KEY}"\n')

        def credentials(*enabled):
            text = profile
            for name in enabled:
                header = f"[providers.{name}]\n"
                text = text.replace(header, f'{header}api_key="{fixture.KEY}"\n', 1)
            config.write_text(text)

        def cli(*args, expected=0):
            command = ["-B", "-c", _TRACE_PROVIDER_STARTUP + "\nmain()\n", *flags[:2], *args]
            code, expired, out, err = fixture.invoke(sys.executable, command, env, workspace, 55)
            assert not expired and code == expected and not script.failures, (out, err, script.failures)
            return json.loads(out) if out else None, err.decode()

        def check_provider_startup(expected):
            actual = set(startup_log.read_text(encoding="utf-8").splitlines())
            assert set(expected) <= actual
            if getattr(LLMCore, "supports_scoped_provider_startup", False):
                assert actual == set(expected)
            startup_log.write_text("", encoding="utf-8")

        credentials(*names)
        budget_option = ()
        if guarded:
            budget, _ = cli("budget", "create", "--usd", "1", "--max-output-tokens", "160")
            budget_option = ("--budget", budget["budget_id"])
        code, expired, out, err = fixture.invoke(sys.executable, [
            "-B", "-c", cut_after_open, *flags[:2], "swarm", "run", "--manifest", str(manifest), *budget_option,
        ], env, workspace, 55)
        assert not expired and code == -signal.SIGKILL and not script.requests, (code, out, err)
        check_provider_startup(names)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [stream] = journal.streams(str(workspace), "swarm")
        batch = stream["id"]
        before = read_swarm(journal, str(workspace), batch)
        assert before["generation"] == 1 and [row["state"] for row in before["members"]] == ["queued"] * 3

        credentials("review-ready")
        resume = ("swarm", "resume", batch, "--generation", "1")
        _, refusal = cli(*resume, "--member", "1", "--member", "2", expected=2)
        check_provider_startup(names[:2])
        assert not script.requests and read_swarm(journal, str(workspace), batch) == before
        partial, notice = cli(*resume, expected=1)
        check_provider_startup(names)
        assert "worker 1" in refusal and "deepseek" in refusal
        assert partial["generation"] == 2
        assert partial["deferred_members"] == [{"ordinal": 1, "instance": "deepseek"}, {"ordinal": 3, "instance": "review-last"}]
        assert "provider deepseek unavailable" in notice and "provider review-last unavailable" in notice
        assert [row["state"] for row in partial["members"]] == ["queued", "completed", "queued"]
        assert [row["path"] for row in script.requests] == ["/review-ready/v1/chat/completions"]

        credentials("deepseek", "review-last")
        complete, _ = cli("swarm", "resume", batch, "--generation", "2")
        check_provider_startup((names[0], names[2]))
        assert complete["state"] == "completed" and complete["generation"] == 3
        assert complete["members"][1] == partial["members"][1]
        assert sorted(row["path"] for row in script.requests) == [
            "/review-last/v1/chat/completions", "/review-ready/v1/chat/completions", "/v1/chat/completions",
        ]
        if guarded:
            usage, _ = cli("swarm", "usage", batch, "--attempts")
            assert len(usage["attempts"]) == 3 and all(row["state"] == "settled" for row in usage["attempts"])


def test_operator_swarm_starts_all_members_of_a_selected_pool(tmp_path):
    from benchmarks import replacement as fixture
    from llmcore import LLMCore

    class Review:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            if len(self.requests) == 1:
                return fixture.HttpFailure(429, {"error": {"message": "Fixture rate limit", "type": "rate_limit_error"}},
                                           headers={"Retry-After": "0"})
            return "Reviewed the fixture. GOAL_COMPLETE"

    workspace = tmp_path / "work"
    workspace.mkdir()
    log = tmp_path / "provider-startup.out"
    with fixture.serve(script := Review()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env["SWARM_PROVIDER_STARTUP"] = str(log)
        config = Path(flags[1])
        with config.open("a") as profile:
            for name in ("fallback", "unrelated"):
                profile.write(f'\n[providers.{name}]\ntype="deepseek"\nbase_url="{endpoint}/{name}/v1"\n'
                              f'api_key="{fixture.KEY}"\nthinking="disabled"\n')
            profile.write('\n[routing.pools.review]\nstrategy="priority"\n'
                          f'targets=["deepseek:{fixture.MODEL}", "deepseek:{fixture.MODEL}#fallback"]\n')

        def cli(*args):
            command = ["-B", "-c", _TRACE_PROVIDER_STARTUP + "\nmain()\n", *flags[:2], *args]
            code, expired, out, err = fixture.invoke(sys.executable, command, env, workspace, 55)
            assert not expired and code == 0 and not script.failures, (code, out, err, script.failures)
            return json.loads(out)

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "160")["budget_id"]
        result = cli("swarm", "run", "--budget", budget, "--model", "pool:review", "--task", "Review the fixture.")
        assert result["state"] == "completed"
        assert [row["path"] for row in script.requests] == ["/v1/chat/completions", "/fallback/v1/chat/completions"]
        initialized = set(log.read_text(encoding="utf-8").splitlines())
        assert {"deepseek", "fallback"} <= initialized
        if getattr(LLMCore, "supports_scoped_provider_startup", False):
            assert initialized == {"deepseek", "fallback"}
        usage = cli("swarm", "usage", result["batch_id"], "--attempts")["attempts"]
        assert [(row["configured_instance"], row["state"]) for row in usage] == [
            ("deepseek", "unknown"), ("fallback", "settled"),
        ]


@pytest.mark.parametrize("after_read", [False, True], ids=["first-request", "after-read"])
def test_member_timeout_preserves_siblings_and_limits_selected_retry(tmp_path, after_read):
    pytest.importorskip("openai")
    from benchmarks import replacement

    class Reviews(DirectReviews):
        def answer(self, body):
            messages = body["messages"]
            review = next(row["content"] for row in messages if row["role"] == "user")
            if "slow reviewer" not in review:
                return "Fast reviewer finished. GOAL_COMPLETE"
            if not self.held.is_set():
                if after_read and not any(row.get("tool_call_id") == "read-before-timeout" for row in messages):
                    return "read-before-timeout", "read_file_lines", {"path": "source.txt", "limit": 1}

                def hold():
                    self.held.set()
                    self.release.wait(30)
                    return "Late reply. GOAL_COMPLETE"
                return hold
            return "Selected reviewer finished. GOAL_COMPLETE"

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "source.txt").write_text("Evidence read before the deadline.\n")
    manifest = workspace / "reviews.json"
    manifest.write_text(json.dumps({
        "description": "Separate reviewer deadlines", "prompt_template": "Review {{item}}",
        "items": ["slow reviewer", "fast reviewer"], "model": f"deepseek:{replacement.MODEL}",
    }))
    script = Reviews(False)
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        entry = Path(sys.executable).with_name("wairu")

        def invoke(*args):
            code, expired, output, stderr = replacement.invoke(
                entry, ["--config", str(tmp_path / "wairu.toml"), "swarm", *args],
                env, workspace, 45,
            )
            assert not expired
            return code, output, stderr

        try:
            # Leave room for CLI and journal startup on slow workspace storage.
            # The held request still exceeds the member deadline.
            member_timeout = 12 if after_read else 6
            code, output, stderr = invoke("run", "--manifest", str(manifest), "--member-timeout", str(member_timeout))
            assert code == 0, stderr
            report = json.loads(output)
            assert script.held.is_set() and report["state"] == "partial"
            assert report["member_timeout_seconds"] == member_timeout
            slow, fast = report["members"]
            assert slow["state"] == "failed" and slow["result"]["timed_out"] is True
            assert slow["result"]["usage"]["partial"] is True
            assert slow["result"]["tools_used"] == (["read_file_lines"] if after_read else [])
            assert fast["state"] == "completed"
            assert all(member["deadline"] <= report["generation_deadline"] for member in (slow, fast))
            assert "dispatch_state" not in slow
            code, recovery, stderr = invoke("recovery", report["batch_id"], "--member", "1")
            assert code == 0, stderr
            [worker] = json.loads(recovery)["workers"]
            assert worker.get("tools_used", []) == slow["result"]["tools_used"]
            code, usage, stderr = invoke("usage", report["batch_id"], "--member", "1", "--attempts")
            assert code == 0, stderr
            attempts = json.loads(usage)["attempts"]
            assert len(attempts) == 1 + after_read
            attempt = attempts[-1]
            assert attempt["state"] == "unconfirmed" and "deadline_scope" not in attempt
            resume = ("resume", report["batch_id"], "--generation", "1", "--member", "1")
            code, _, stderr = invoke(*resume)
            assert code != 0 and b"Ineligible swarm members" in stderr
            assert len(script.requests) == 2 + after_read
            code, output, stderr = invoke(*resume, "--retry-unknown", "--restart")
            assert code == 0, stderr
            resumed = json.loads(output)
            assert resumed["member_timeout_seconds"] == member_timeout
            assert resumed["generation"] == 2
            retried, preserved = resumed["members"]
            assert retried["state"] == "completed" and retried["deadline"] > slow["deadline"]
            assert retried["history"][0]["result"]["timed_out"] is True
            assert retried["history"][0]["deadline"] == slow["deadline"]
            assert preserved == fast
            assert len(script.requests) == 3 + after_read and not script.failures
        finally:
            script.release.set()


def test_swarm_route_backpressure_waits_for_single_probe_after_disconnect(tmp_path):
    from benchmarks import replacement

    class Reviews(DirectReviews):
        def __init__(self):
            super().__init__(False)
            self.received = []

        def answer(self, body):
            self.received.append(time.monotonic())
            if len(self.requests) == 1:
                return None  # Without response headers, the original outcome stays uncertain.
            return "The scheduled probe completed. GOAL_COMPLETE"

    workspace = tmp_path / "work"
    workspace.mkdir()
    provider = Reviews()
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(provider) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            '[providers.deepseek]\n', '[providers.deepseek]\ntype="vllm"\ntransport="httpx"\n',
        ).replace('thinking="disabled"\n', '').replace(
            "[wairu.protocol]\n", "[wairu.protocol]\nworker_retry_buffered_once=false\n",
        ))

        def invoke(*args):
            code, expired, output, error = replacement.invoke(entry, [*flags[:2], "swarm", *args], env, workspace, 90)
            assert code == 0 and not expired and not provider.failures, (output, error, provider.failures)
            return json.loads(output)

        route = f"deepseek:{replacement.MODEL}"
        policy = invoke("capacity", "set-route", route, "--limit", "1", "--overload-failures", "1",
                        "--overload-window", "10", "--overload-cooldown", "3")
        assert policy["overload"]["state"] == "ready"
        report = invoke("run", "--model", route, "--task", "Inspect the first item.", "--task", "Inspect the second item.")
        assert [member["state"] for member in report["members"]] == ["completed", "completed"]
        assert len(provider.requests) == 3 and provider.received[1] - provider.received[0] >= 2.9
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        with journal.transaction() as db:
            tickets = db.execute("SELECT state,started_at,ended_at FROM swarm_slots WHERE batch=? ORDER BY seq",
                                 (report["batch_id"],)).fetchall()
        assert [ticket["state"] for ticket in tickets] == ["failed", "completed", "completed"]
        assert tickets[1]["started_at"] >= tickets[0]["ended_at"] + 3
        assert tickets[2]["started_at"] >= tickets[1]["ended_at"]
        [limit] = invoke("capacity", "list-routes")
        assert limit["capacity"] == 1 and limit["overload"]["state"] == "ready"


@pytest.mark.parametrize(("failure", "automatic"), [
    ("timeout", False), ("disconnect", False), ("http_error", False), ("saved", False), ("saved-opening", False),
    ("timeout", True), ("disconnect", True), ("twice", True), ("restart", True), ("saved", True),
])
def test_buffered_transport_failure_keeps_worker_feedback_for_an_authorized_retry(tmp_path, failure, automatic):
    from benchmarks import replacement

    from wairu.sessions.swarm_timeline import format_swarm_worker_entry
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_http import format_http, inspect_http

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Archived evidence.\n")

    class Review(DirectReviews):
        def answer(self, body):
            assert not body["stream"]
            request = len(self.requests)
            if request == 1:
                return "read", "read_file_lines", {"path": "evidence.txt", "limit": 1}
            call, feedback = replacement.native_feedback(body["messages"], "read")
            assert call == ("call", "read_file_lines")
            assert json.loads(feedback[1])["lines"] == ["1|Archived evidence."]
            if failure == "http_error" and request == 2:
                self.held.set()
                return replacement.HttpFailure(400, {"message": "The fixture rejected the submitted request"})
            if (automatic or failure not in {"saved", "saved-opening"}) and (not self.held.is_set() or failure == "twice"):
                def hold():
                    self.held.set()
                    if failure != "timeout":
                        return None  # Close before sending response headers.
                    self.release.wait(30)
                    return "Reply arrived after timeout. GOAL_COMPLETE"
                return hold
            return "Recovered the archived evidence. GOAL_COMPLETE"

    with replacement.serve(script := Review(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            '[providers.deepseek]\n', '[providers.deepseek]\ntype="vllm"\ntransport="httpx"\ntimeout=2\n',
        ).replace('thinking="disabled"\n', '').replace(
            "[wairu.protocol]\n", f"[wairu.protocol]\nworker_retry_buffered_once={str(automatic).lower()}\n",
        ))
        cli = Path(sys.executable).with_name("wairu")

        def run(*args, status=0, entry=cli):
            code, expired, output, error = replacement.invoke(entry, [*flags[:2], "swarm", *args], env, workspace, 45)
            assert code == status and not expired and not script.failures, (output, error, script.failures)
            return (output + error).decode() if status == 2 else json.loads(output)

        try:
            launch = ["run", "--task", "Read evidence.txt", "--model", f"deepseek:{replacement.MODEL}"]
            if failure == "disconnect" and not automatic:
                launch.extend(("--trace-dir", str(tmp_path / "traces")))
            if failure == "restart":
                host = tmp_path / "cut-after-buffered-retry"
                host.write_text(f"#!{sys.executable}\n" + """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

original = RecordedWorkerTurn.add
async def cut(self, kind, key, **body):
    await original(self, kind, key, **body)
    if kind == "attempt.buffered_retry":
        os.kill(os.getpid(), signal.SIGKILL)

RecordedWorkerTurn.add = cut
main()
""")
                host.chmod(0o700)
                code, expired, output, error = replacement.invoke(host, [*flags[:2], "swarm", *launch], env, workspace, 45)
                assert code == -9 and not expired and len(script.requests) == 2, (output, error)
                [record] = run("list")
                recovery = run("recovery", record["id"])
                assert recovery["choices"][0]["retry_unknown"] is False
                profile.write_text(profile.read_text().replace("worker_retry_buffered_once=true", "worker_retry_buffered_once=false"))
                report = run("resume", record["id"], "--generation", "1", "--member", "1")
            elif failure in {"saved", "saved-opening"}:
                host = tmp_path / "lose-already-saved-reply"
                marker = workspace / "lost-saved-reply"
                lost_request = 1 if failure == "saved-opening" else 3 if automatic else 2
                host.write_text(f"#!{sys.executable}\n" + f"""
from functools import wraps
from pathlib import Path
import httpx
from llmcore.api import LLMCore
from wairu.cli.main import main

original = LLMCore.chat
requests = 0

@wraps(original)
async def lose_reply(*args, **kwargs):
    global requests
    requests += 1
    reply = await original(*args, **kwargs)
    if requests == {lost_request}:
        Path({str(marker)!r}).touch()
        raise httpx.RemoteProtocolError("fixture lost the reply after saving it")
    return reply

LLMCore.chat = lose_reply
main()
""")
                host.chmod(0o700)
                report = run(*launch, entry=host)
                assert marker.exists()
            else:
                report = run(*launch)
            [member] = report["members"]
            if failure in {"saved", "saved-opening"} and not automatic:
                assert member["state"] == "completed" and report["generation"] == 1
                assert member["result"]["summary"] == "Recovered the archived evidence."
                assert len(script.requests) == 2
                timeline = run("timeline", report["batch_id"])
                rows = timeline["worker_events"]
                assert [row["step"] for row in rows if row["kind"] == "attempt.started"] == [0, 1]
                recovered_step = int(failure == "saved")
                [settled] = [row for row in rows if row["kind"] == "attempt.settled"]
                [adopted] = [row for row in rows if row["kind"] == "attempt.reconciled"]
                assert adopted["step"] == recovered_step and settled["step"] == 1 - recovered_step
                assert sum(row["kind"] == "tool.result" for row in rows) == 1
                assert not any(row["kind"] in {"recovery.blocked", "attempt.buffered_retry"} for row in rows)
                return
            if automatic:
                assert script.held.is_set() and len(script.requests) == 3
                assert script.requests[1] == script.requests[2]
                timeline = run("timeline", report["batch_id"])
                [retry] = [row for row in timeline["worker_events"] if row["kind"] == "attempt.buffered_retry"]
                [resent] = [row for row in timeline["worker_events"] if row.get("retry_sequence") == retry["sequence"]]
                assert resent["step"] == retry["step"] == 1
                assert resent["prior_start_sequence"] == retry["original_attempt_sequence"]
                usage = run("usage", report["batch_id"], "--attempts")
                [original] = [row for row in usage["attempts"]
                              if row["start_sequence"] == retry["original_attempt_sequence"]]
                [resend] = [row for row in usage["attempts"] if row["start_sequence"] == resent["sequence"]]
                assert original["end_sequence"] == retry["sequence"]
                assert original["state"] == "unconfirmed" and original["usage"] is None
                assert resend["step"] == original["step"] == 1
                expected_state = {"twice": "unconfirmed", "saved": "reconciled"}.get(failure, "observed")
                assert resend["state"] == expected_state
                expected = ({"kind": "transport_timeout", "timeout_scope": "read"} if failure == "timeout"
                            else {"kind": "transport_connection"})
                assert retry["provider_failure"] == expected
                if failure == "twice":
                    assert member["state"] == "failed" and member["result"]["recovery_state"] == "provider_outcome_unknown"
                else:
                    assert member["state"] == "completed"
                    assert member["result"]["summary"] == "Recovered the archived evidence."
                return
            assert member["state"] == "failed" and len(script.requests) == 2
            batch = report["batch_id"]
            timeline = run("timeline", batch)
            [start] = [row for row in timeline["worker_events"] if row["kind"] == "attempt.started" and row["step"] == 1]
            if failure == "http_error":
                assert "recovery_state" not in member["result"]
                assert "fixture rejected the submitted request" in member["result"]["error"]
            else:
                assert member["result"]["recovery_state"] == "provider_outcome_unknown"
                [blocked] = [row for row in timeline["worker_events"] if row["kind"] == "recovery.blocked"]
                assert start["sequence"] == blocked["original_attempt_sequence"] and blocked["step"] == 1
                if failure == "timeout":
                    assert blocked["provider_failure"] == {"kind": "transport_timeout", "timeout_scope": "read"}
                    detail = "Provider read timed out"
                else:
                    assert blocked["provider_failure"] == {"kind": "transport_connection"}
                    detail = "Provider connection failed"
                assert detail in member["result"]["error"] and detail in format_swarm_worker_entry(blocked)
                assert "Archived evidence" not in json.dumps(blocked)
            if failure == "disconnect":
                [capture] = (tmp_path / "traces").glob("*.jsonl")
                trace = inspect_trace(capture)
                initial = inspect_http(trace, "1")
                [returned] = initial["exchanges"]
                assert returned["response"]["status_code"] == 200 and returned["response"]["state"] == "eof"
                observed = inspect_http(trace, "2")
                [lost] = observed["exchanges"]
                assert lost["request"]["byte_count"] > 0
                assert lost["response"]["state"] == "failed"
                assert lost["response"]["byte_count"] == 0 and "status_code" not in lost["response"]
                assert "Response · failed · 0 bytes · no response headers observed" in format_http(observed)
                assert len(script.requests) == 2
            recovery = run("recovery", batch)
            [worker] = recovery["workers"]
            assert worker["action"] == "resume" and "saved reply" in worker["reason"]
            assert worker["buffered_attempt"]["attempt_sequence"] == start["sequence"]
            lookup, resend = recovery["choices"]
            assert lookup["members"] == resend["members"] == [1]
            assert lookup["retry_unknown"] is False and resend["retry_unknown"] is True
            resume = ("resume", batch, "--generation", "1", "--member", "1")
            refusal = run(*resume, status=2)
            plain_refusal = " ".join(refusal.replace("│", "").split())
            assert "No saved provider reply for worker 1" in plain_refusal
            assert "--retry-unknown-member 1" in plain_refusal
            assert run("status", batch)["generation"] == 1 and len(script.requests) == 2
            assert "--retry-unknown" in run(*resume, "--restart", status=2)
            assert run("status", batch)["generation"] == 1 and len(script.requests) == 2
            recovered = run(*resume, "--retry-unknown-member", "1")
            assert len(script.requests) == 3 and script.requests[1] == script.requests[2]
            [settled] = recovered["members"]
            assert recovered["generation"] == 2
            assert settled["state"] == "completed" and settled["result"]["summary"] == "Recovered the archived evidence."
        finally:
            script.release.set()


@pytest.mark.parametrize("mode", ["live", "restart", "observed", "uncertified", "disabled", "twice"])
def test_buffered_worker_retries_only_a_proven_unsent_request(tmp_path, mode):
    import llmcore
    from llmcore.providers.openai_provider import OpenAIProvider

    from benchmarks import replacement

    if not hasattr(OpenAIProvider, "supports_buffered_request_not_sent"):
        pytest.skip("Requires scoped direct transport proof")
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Archived evidence.\n")

    class Review(DirectReviews):
        def answer(self, body):
            assert not body["stream"]
            if len(self.requests) == 1:
                return "read", "read_file_lines", {"path": "evidence.txt", "limit": 1}
            call, feedback = replacement.native_feedback(body["messages"], "read")
            assert call == ("call", "read_file_lines")
            assert json.loads(feedback[1])["lines"] == ["1|Archived evidence."]
            return "Verified the saved evidence. GOAL_COMPLETE"

    host = tmp_path / "refuse-connect"
    host.write_text(f"#!{sys.executable}\n" + """
import os
import signal
import socket
from contextlib import asynccontextmanager
import httpx
import llmcore.providers.openai_provider as openai_provider
from wairu.cli.main import main
from wairu.sessions import recorded_provider
from wairu.sessions.swarm_streams import RecordedWorkerTurn

mode = os.environ['WAIRU_UNSENT_TEST_MODE']
original_send = httpx.AsyncHTTPTransport.handle_async_request
original_record = RecordedWorkerTurn.add
original_observe = recorded_provider.record_provider_outcomes
calls = 0

if mode == 'uncertified':
    openai_provider.ProviderRequestNotSent = openai_provider.ProviderError

async def send(transport, request):
    global calls
    if not request.url.path.endswith('/chat/completions'):
        return await original_send(transport, request)
    calls += 1
    if calls != 2 and not (mode == 'twice' and calls == 3):
        return await original_send(transport, request)
    url = request.url
    with socket.socket() as unused:
        unused.bind(('127.0.0.1', 0))
        request.url = url.copy_with(port=unused.getsockname()[1])
        try:
            return await original_send(transport, request)
        finally:
            request.url = url

async def record(turn, kind, key, **body):
    await original_record(turn, kind, key, **body)
    if mode == 'restart' and kind == 'attempt.buffered_unsent_retry':
        os.killpg(os.getpid(), signal.SIGKILL)

@asynccontextmanager
async def observe(turn, step, sequence, **options):
    try:
        async with original_observe(turn, step, sequence, **options) as observation:
            yield observation
    except openai_provider.ProviderError:
        if (mode in {'observed', 'uncertified'} and turn.category == 'swarm-turn' and step == 1):
            # The provider outcome is durable. The retry event has not started.
            os.killpg(os.getpid(), signal.SIGKILL)
        raise

httpx.AsyncHTTPTransport.handle_async_request = send
RecordedWorkerTurn.add = record
recorded_provider.record_provider_outcomes = observe
main()
""")
    host.chmod(0o700)
    with replacement.serve(script := Review(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["WAIRU_UNSENT_TEST_MODE"] = mode
        env["PYTHONPATH"] = os.pathsep.join(str(Path(module.__file__).resolve().parents[1]) for module in (wairu, llmcore))
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace(
            "[providers.deepseek]\n", '[providers.deepseek]\ntype="vllm"\ntransport="httpx"\n',
        ).replace('thinking="disabled"\n', '').replace(
            "[wairu.protocol]\n", f"[wairu.protocol]\nworker_retry_unsent_once={str(mode != 'disabled').lower()}\n",
        ))

        def run(*args, entry=Path(sys.executable).with_name("wairu"), status=0):
            code, expired, output, error = replacement.invoke(entry, [*flags[:2], "swarm", *args], env, workspace, 45)
            assert code == status and not expired and not script.failures, (output, error, script.failures)
            return json.loads(output) if output else None

        launch = ("run", "--task", "Read evidence.txt", "--model", f"deepseek:{replacement.MODEL}")
        interrupted = mode in {"restart", "observed", "uncertified"}
        report = run(*launch, entry=host, status=-signal.SIGKILL if interrupted else 0)
        if interrupted:
            assert len(script.requests) == 1
            [opened] = run("list")
            recovery = run("recovery", opened["id"])
            assert recovery["workers"][0]["retry_unknown"] is (mode == "uncertified")
            if mode == "observed":
                assert recovery["workers"][0]["transport_no_send"] == "connect"
            if mode != "restart":
                usage = run("usage", opened["id"], "--attempts")
                [unsettled] = [row for row in usage["attempts"] if row["step"] == 1]
                assert unsettled["state"] == ("not_sent" if mode == "observed" else "unconfirmed")
            profile.write_text(profile.read_text().replace("worker_retry_unsent_once=true", "worker_retry_unsent_once=false"))
            if mode == "uncertified":
                run("resume", opened["id"], "--generation", "1", "--member", "1", status=2)
                timeline = run("timeline", opened["id"])["worker_events"]
                assert sum(row["kind"] == "tool.result" for row in timeline) == 1
                assert all(row["kind"] != "attempt.buffered_unsent_retry" for row in timeline)
                assert len(script.requests) == 1
                return
            report = run("resume", opened["id"], "--generation", "1", "--member", "1")
        [member] = report["members"]
        timeline = run("timeline", report["batch_id"])["worker_events"]
        retries = [row for row in timeline if row["kind"] == "attempt.buffered_unsent_retry"]
        assert sum(row["kind"] == "tool.result" for row in timeline) == 1
        if mode == "disabled":
            assert not retries
        else:
            [retry] = retries
            assert retry["transport_scope"] == "connect"
            usage = run("usage", report["batch_id"], "--attempts")
            [original] = [row for row in usage["attempts"] if row["start_sequence"] == retry["original_attempt_sequence"]]
            assert original["state"] == "not_sent" and original["usage"] is None
        if mode in {"live", "restart", "observed"}:
            assert member["state"] == "completed" and len(script.requests) == 2
        else:
            assert member["result"]["recovery_state"] == "provider_outcome_unknown" and len(script.requests) == 1


def test_numbered_worker_feedback_resumes_after_journal_contention(tmp_path):
    from benchmarks import replacement

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Archived evidence.\n")

    class Review(DirectReviews):
        def answer(self, body):
            if len(self.requests) == 1:
                return "read", "read_file_lines", {"path": "evidence.txt", "limit": 1}
            call, feedback = replacement.native_feedback(body["messages"], "read")
            assert call == ("call", "read_file_lines")
            assert json.loads(feedback[1])["lines"] == ["1|Archived evidence."]
            return "Verified the saved read. GOAL_COMPLETE"

    fault = """
import sqlite3
from wairu.cli.main import main
from wairu.sessions import swarm_streams

remaining = 2
prepare = swarm_streams.prepare_reads
def contend(*args, **kwargs):
    global remaining
    if remaining:
        remaining -= 1
        error = sqlite3.OperationalError("database is locked")
        error.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise error
    return prepare(*args, **kwargs)

swarm_streams.prepare_reads = contend
main()
"""
    with replacement.serve(script := Review(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        common = [*flags[:2], "swarm"]
        cli = Path(sys.executable).with_name("wairu")
        cli_timeout = 120
        code, expired, output, error = replacement.invoke(sys.executable, [
            "-B", "-c", fault, *common, "run", "--task", "Read evidence.txt", "--stream",
            "--model", f"deepseek:{replacement.MODEL}",
        ], env, workspace, cli_timeout)
        assert code == 0 and not expired and not script.failures, (output, error, script.failures)
        report = json.loads(output)
        batch = report["batch_id"]
        [member] = report["members"]
        assert member["result"]["recovery_state"] == "worker_feedback_pending"
        assert len(script.requests) == 1
        code, expired, output, error = replacement.invoke(cli, [
            *common, "resume", batch, "--generation", "1", "--member", "1",
        ], env, workspace, cli_timeout)
        assert code == 0 and not expired and not script.failures, (output, error, script.failures)
        report = json.loads(output)
        [member] = report["members"]
        assert member["state"] == "completed" and len(script.requests) == 2
        assert member["result"]["summary"] == "Verified the saved read."
        assert member["file_reads"] == {"confirmed": 1, "unconfirmed": 0}


@pytest.mark.parametrize(("committed", "paths", "compare", "together", "unstaged", "legacy"), [
    (False, ("alpha", "beta"), False, False, False, False), (True, ("alpha", "beta"), False, False, False, False),
    (False, ("alpha",), False, False, False, False), (True, ("alpha",), True, False, False, False),
    pytest.param(False, ("alpha", "beta"), True, True, False, False, id="whole-change"),
    pytest.param(False, ("alpha", "beta"), True, True, True, False, id="unstaged-change"),
    pytest.param(True, ("alpha",), False, False, False, True, id="replay-before-reader"),
])
def test_cli_git_review_gives_workers_the_exact_patch(tmp_path, committed, paths, compare, together, unstaged, legacy):
    pytest.importorskip("openai")
    from benchmarks import replacement

    workspace = tmp_path / "work"
    workspace.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(workspace), *args], text=True).strip()

    git("init", "-q")
    for name in ("alpha", "beta", "excluded"):
        (workspace / f"{name}.txt").write_text(f"old {name}\n")
    git("add", ".")
    git("-c", "user.name=Wairu Test", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD")
    (workspace / "alpha.txt").write_text("staged alpha\n")
    git("add", "alpha.txt")
    if unstaged:
        (workspace / "alpha.txt").write_text("unstaged alpha\n")
    (workspace / "beta.txt").unlink()
    (workspace / "excluded.txt").write_text("excluded change\n")
    (workspace / "untracked.txt").write_text("untracked content\n")
    comparison = "HEAD"
    if committed:
        git("add", "-u")
        git("-c", "user.name=Wairu Test", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "head")
        head = git("rev-parse", "HEAD")
        comparison = f"{base}..HEAD"
        (workspace / "alpha.txt").write_text("later working copy\n")
    observed = set()
    has_reader = committed and not legacy

    class PatchReviews(DirectReviews):
        def answer(self, body):
            messages = body["messages"]
            prompt = next(row["content"] for row in messages if row["role"] == "user")
            if together:
                path = "whole change"
                assert "-old beta" in prompt and "interactions between files" in prompt
                if unstaged:
                    assert "-staged alpha\n+unstaged alpha" in prompt and "from the index" in prompt
                else:
                    assert "+staged alpha" in prompt
            else:
                path, marker = ("alpha", "+staged alpha") if '"alpha.txt"' in prompt else ("beta", "-old beta")
                other = "beta" if path == "alpha" else "alpha"
                assert marker in prompt and f"{other}.txt" not in prompt
            assert ("from the index" if unstaged else base) in prompt and "Check the exceptional inputs" in prompt
            assert "diff --git" in prompt and "Patch SHA-256" in prompt and "later working copy" not in prompt
            assert "excluded change" not in prompt and "untracked content" not in prompt
            if (committed and path == "beta") or (compare and body["model"] == "deepseek-v4-pro"):
                assert body["model"] == "deepseek-v4-pro" and body["reasoning_effort"] == "high"
            else:
                assert body["model"] == replacement.MODEL
            names = {tool["function"]["name"] for tool in body.get("tools", ())}
            if has_reader:
                received = replacement.native_feedback(messages, "committed-read")
                side = "base" if path == "beta" else "head"
                if not received:
                    assert "read_review_file" in names
                    return "committed-read", "read_review_file", {"path": f"{path}.txt", "side": side}
                assert received[0] == ("call", "read_review_file") and received[1][0] == "reply"
                page = json.loads(received[1][1])
                assert page["commit"] == (base if side == "base" else head)
                assert page["lines"] == (["1|old beta"] if path == "beta" else ["1|staged alpha"])
            else:
                assert "read_review_file" not in names
            observed.add((path, body["model"]))
            return f"Verified {path}. GOAL_COMPLETE"

    with replacement.serve(script := PatchReviews(False)) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        path_arguments = [argument for path in paths for argument in ("--change-path", f"{path}.txt")]
        model_arguments = ["--model", f"deepseek:{replacement.MODEL}"]
        if (committed and not legacy) or together:
            model_arguments.extend(["--model", "deepseek:deepseek-v4-pro?effort=high"])
        if compare:
            model_arguments.append("--compare-models")
        cli = Path(sys.executable).with_name("wairu")
        command = ["--config", str(tmp_path / "wairu.toml"), "swarm", "run",
                   *(["--unstaged"] if unstaged else ["--changes", comparison]),
                   *(["--together"] if together else []), *model_arguments, *path_arguments,
                   "--request-id", REQUEST_ID, "--review", "Check the exceptional inputs"]
        if legacy:
            before_reader = """
from dataclasses import replace
from wairu.cli.main import main
from wairu.sessions import swarm_changes

current_capture = swarm_changes.capture_git_review
async def capture_without_reader(*args, **options):
    return replace(await current_capture(*args, **options), commits=None)

swarm_changes.capture_git_review = capture_without_reader
main()
"""
            status, expired, output, error = replacement.invoke(
                sys.executable, ["-B", "-c", before_reader, *command], env, workspace, 45,
            )
        else:
            status, expired, output, error = replacement.invoke(cli, command, env, workspace, 45)
        assert not expired and status == 0, error.decode(errors="replace")
        report = json.loads(output)
        assert report["state"] == "completed" and len(report["members"]) == (2 if compare else len(paths))
        assert report.get("review_commits") == ({"base": base, "head": head} if has_reader else None)
        assert report.get("model_comparison", False) is compare
        if compare:
            group = "whole change" if together else "alpha"
            assert observed == {(group, replacement.MODEL), (group, "deepseek-v4-pro")}
            assert report["members"][0]["item"] == report["members"][1]["item"]
        else:
            assert {path for path, _ in observed} == set(paths)
        if legacy:
            status, expired, output, error = replacement.invoke(cli, command, env, workspace, 45)
            assert not expired and status == 0, error.decode(errors="replace")
            replay = json.loads(output)
            assert replay["submission_reused"] and replay["batch_id"] == report["batch_id"]
            assert "review_commits" not in replay and len(script.requests) == 1
            status, expired, _, error = replacement.invoke(cli, [*command[:-1], "Another review"], env, workspace, 45)
            assert not expired and status != 0 and b"already names a different swarm submission" in error
        assert not script.failures


def test_cli_git_review_delivers_exact_verifier_results_to_each_read_only_worker(tmp_path, monkeypatch):
    import asyncio
    import shlex

    from benchmarks import replacement
    from wairu.repl.swarm_launch import OperatorSwarmLaunch
    from wairu.sessions.worktrees import Worktrees

    workspace = tmp_path / "work"
    workspace.mkdir()

    def git(cwd, *args):
        return replacement.git(cwd, *args).strip()

    git(workspace, "init", "-q", "-b", "main")
    (workspace / "engine.cc").write_text("int legal_moves() { return 0; }\n")
    (workspace / "check.py").write_text(
        'import sys\n'
        'if sys.argv[1] == "stalemate":\n'
        '    print("x" * 3000)\n'
        '    print("api_key=fixture-verifier-secret")\n'
        '    print("position under review has legal moves a8a7 and a8b8")\n'
        '    raise SystemExit(7)\n'
        'print("checkmate control has no legal moves")\n'
    )
    git(workspace, "add", ".")
    author = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid")
    git(workspace, *author, "commit", "-qm", "base")
    base = git(workspace, "rev-parse", "HEAD")
    journal = SessionJournal(tmp_path / "shared-data/wairu/journal")
    manager = Worktrees(journal, workspace)
    candidate = tmp_path / "candidate"
    assignment = manager.create(candidate, "main", ["engine.cc"])["assignment"]
    (candidate / "engine.cc").write_text("int legal_moves() { return 2; }\n")
    git(candidate, "add", "engine.cc")
    git(candidate, *author, "commit", "-qm", "candidate")
    head = git(candidate, "rev-parse", "HEAD")
    argv = [sys.executable, "-B", "check.py"]
    failed = manager.verify(assignment, base, head, [*argv, "stalemate"], 30)
    passed = manager.verify(assignment, base, head, [*argv, "checkmate"], 30)
    assert failed["state"] == "failed" and passed["state"] == "passed"

    class Review(DirectReviews):
        def answer(self, body):
            prompt = body["messages"][-1]["content"]
            assert "+int legal_moves() { return 2; }" in prompt and "position under review has legal moves" in prompt
            evidence = json.loads(prompt.rsplit("\n", 1)[-1])
            assert (evidence["assignment"], evidence["base"], evidence["head"]) == (assignment, base, head)
            failure, success = evidence["checks"]
            assert failure["run"] == failed["run"] and failure["sequence"] == failed["seq"]
            assert failure["stdout_truncated"] and "a8a7 and a8b8" in failure["stdout"]
            assert failure["exit_code"] == 7 and failure["state"] == "failed"
            assert success["run"] == passed["run"] and success["exit_code"] == 0
            assert "fixture-verifier-secret" not in prompt and "[REDACTED]" in prompt
            assert "argv" not in failure and sys.executable not in prompt
            assert "read_review_file" in {tool["function"]["name"] for tool in body["tools"]}
            assert "run_command" not in {tool["function"]["name"] for tool in body["tools"]}
            return "The verifier found two legal moves. GOAL_COMPLETE"

    with replacement.serve(script := Review(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["XDG_DATA_HOME"] = str(tmp_path / "shared-data")
        cli = Path(sys.executable).with_name("wairu")
        options = ["swarm", "run", "--changes", f"{base}..{head}", "--together", "--compare-models",
                   "--model", f"deepseek:{replacement.MODEL}", "--model", "deepseek:deepseek-v4-pro",
                   "--verification", f"{assignment}/{failed['run']}", "--verification", f"{assignment}/{passed['run']}"]
        with monkeypatch.context() as preview:
            preview.chdir(workspace)
            preview.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
            guided = OperatorSwarmLaunch(
                shlex.join(options[2:]), owner="review-owner", config_path=Path(flags[1]), inherited_budget=None,
            )
            asyncio.run(guided.capture_changes())
        [draft] = guided.change_assignments.values()
        assert not script.requests

        def launch(arguments, expected=0):
            code, expired, out, err = replacement.invoke(cli, [*flags[:2], *arguments], env, workspace, 45)
            assert not expired and code == expected, (out, err, script.failures)
            return json.loads(out) if not expected else err.decode()

        report = launch([*options, "--request-id", REQUEST_ID])
        assert report["state"] == "completed" and len(report["members"]) == 2
        assert [member["item"] for member in report["members"]] == [draft, draft]
        assert len(script.requests) == 2 and not script.failures
        assert launch([*options, "--request-id", REQUEST_ID])["submission_reused"]
        assert len(script.requests) == 2
        assert "commit-to-commit" in launch([*options[:3], "HEAD", *options[4:]], expected=2)
        manager.verify(assignment, base, head, [*argv, "stalemate"], 30)
        assert "Verification is stale" in launch(options, expected=2)
        assert [member["item"] for member in read_swarm(journal, str(workspace), report["batch_id"])["members"]] == [draft, draft]
        assert len(script.requests) == 2
    assert not git(workspace, "status", "--porcelain") and not git(candidate, "status", "--porcelain")


@pytest.mark.parametrize("native", [False, True], ids=["buffered-before-result", "streaming-before-delivery"])
def test_committed_review_reader_survives_process_loss_and_worker_follow_up(tmp_path, native):
    from benchmarks import replacement

    workspace = tmp_path / "work"
    workspace.mkdir()
    path = workspace / "engine.txt"
    replacement.git(workspace, "init", "-q")
    author = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid")
    commits = []
    for text in ("base bytes", "reviewed head bytes"):
        path.write_text(text + "\n")
        replacement.git(workspace, "add", ".")
        replacement.git(workspace, *author, "commit", "-qm", text)
        commits.append(replacement.git(workspace, "rev-parse", "HEAD").strip())
    base, head = commits
    instruction = "Open the committed base, then settle the follow-up."

    class Review(DirectReviews):
        def answer(self, body):
            messages = body["messages"]
            request = len(self.requests)
            assert body["stream"] is (native and request in (1, 2))
            if request in (1, 3):
                reader = next(tool["function"] for tool in body["tools"] if tool["function"]["name"] == "read_review_file")
                assert head in reader["description"] and base in reader["description"]
                if request == 1:
                    return "review-head", "read_review_file", {"path": "engine.txt"}
                assert any(row["role"] == "user" and instruction in row["content"] for row in messages)
                return "review-base", "read_review_file", {"path": "engine.txt", "side": "base"}
            call_id, expected = {2: ("review-head", (head, ["1|reviewed head bytes"])),
                                 4: ("review-base", (base, ["1|base bytes"]))}[request]
            call, reply = replacement.native_feedback(messages, call_id)
            assert call == ("call", "read_review_file") and reply[0] == "reply"
            page = json.loads(reply[1])
            assert (page["commit"], page["lines"]) == expected
            return "Verified committed source. GOAL_COMPLETE"

    cut = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
"""
    if native:
        cut += """
feedback = RecordedWorkerTurn.feedback
def interrupt_delivery(self, *args, **options):
    messages, pending = feedback(self, *args, **options)
    if any('committed_source' in receipt for pages in pending.values() for receipt in pages):
        os.killpg(os.getpid(), signal.SIGKILL)
    return messages, pending

RecordedWorkerTurn.feedback = interrupt_delivery
"""
    else:
        cut += """
add = RecordedWorkerTurn.add
async def interrupt_read(self, kind, key, **body):
    if kind == "tool.result" and body["result"]["tool_name"] == "read_review_file":
        os.killpg(os.getpid(), signal.SIGKILL)
    await add(self, kind, key, **body)

RecordedWorkerTurn.add = interrupt_read
"""
    with replacement.serve(script := Review(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        launch = ["swarm", "run", "--changes", f"{base}..{head}", "--model", f"deepseek:{replacement.MODEL}"]
        status, expired, out, err = replacement.invoke(
            sys.executable, ["-B", "-c", cut + "\nmain()\n", *flags[:2], *launch, *(["--stream"] if native else [])],
            env, workspace, 45,
        )
        assert status == -signal.SIGKILL and not expired and len(script.requests) == 1, (out, err)

        path.write_text("current checkout bytes\n")
        replacement.git(workspace, "add", ".")
        replacement.git(workspace, *author, "commit", "-qm", "advance HEAD after interruption")

        cli = Path(sys.executable).with_name("wairu")

        def run(*arguments):
            code, expired, out, err = replacement.invoke(cli, [*flags[:2], *arguments], env, workspace, 45)
            assert code == 0 and not expired, (out, err, script.failures)
            return json.loads(out)

        [batch] = run("swarm", "list")
        batch_id = batch["id"]
        pending = run("swarm", "reads", batch_id, "--member", "1")["reads"]
        if native:
            [waiting] = pending
            assert waiting["delivery"] == "unconfirmed"
            assert run("swarm", "read", batch_id, waiting["id"])["lines"] is None
        else:
            assert not pending
        recovered = run("swarm", "resume", batch["id"], "--generation", "1", "--member", "1", "--retry-unknown")
        [member] = recovered["members"]
        assert recovered["state"] == "completed" and recovered["review_commits"] == {"base": base, "head": head}
        assert member["result"]["tools_used"] == ["read_review_file"]
        [archived] = run("swarm", "reads", batch_id, "--member", "1")["reads"]
        head_blob = replacement.git(workspace, "rev-parse", f"{head}:engine.txt").strip()
        assert archived["committed_source"] == {"side": "head", "commit": head, "blob": head_blob}
        if native:
            assert archived["id"] == waiting["id"] and archived["delivery"] == "confirmed in generation 2"
        details = run("swarm", "read", batch_id, archived["id"])
        assert details["status"] == "verified" and details["lines"] == ["1|reviewed head bytes"]
        args = [*flags[:2], "swarm", "read", batch_id, archived["id"], "--quote"]
        code, expired, quote, stderr = replacement.invoke(cli, args, env, workspace, 45)
        assert code == 0 and not expired, stderr
        assert f"Git head commit {head}".encode() in quote and b"> 1|reviewed head bytes" in quote
        continued = run("swarm", "follow", member["agent_id"], instruction)
        assert continued["state"] == "completed" and continued["review_commits"] == recovered["review_commits"]
        [older] = run("swarm", "reads", continued["batch_id"], "--member", "1")["reads"]
        assert older["committed_source"]["side"] == "base"
        assert run("swarm", "read", continued["batch_id"], older["id"])["lines"] == ["1|base bytes"]
        if native:
            same_blob = replacement.git(workspace, *author, "commit-tree", f"{head}^{{tree}}", "-p", head,
                                        "-m", "Different commit containing the same source").strip()
            citation = """
import json
import sys
from wairu.sessions.council_sources import freeze_sources

reference, grant = sys.argv[1:]
try:
    packet = freeze_sources([], ['reviewer'], reference, [grant])
except ValueError as problem:
    print(str(problem), file=sys.stderr)
    raise SystemExit(2)
print(json.dumps(packet))
"""
            grant = f"reviewer={batch_id}/{archived['id']}"
            code, expired, output, error = replacement.invoke(
                sys.executable, ["-B", "-c", citation, head, grant], env, workspace, 30,
            )
            assert code == 0 and not expired, error
            packet = json.loads(output)
            [key] = packet["seats"]["reviewer"]
            assert packet["entries"][key]["text"].rstrip("\n") == "reviewed head bytes"
            [origin] = packet["worker_reads"]["reviewer"][key]
            assert origin["commit"] == head and origin["id"] == archived["id"]
            code, expired, _, error = replacement.invoke(
                sys.executable, ["-B", "-c", citation, same_blob, grant], env, workspace, 30,
            )
            assert code == 2 and not expired and f"Use --source-ref {head}".encode() in error
        assert len(script.requests) == 4 and not script.failures
    assert path.read_text() == "current checkout bytes\n"


@pytest.mark.parametrize("compare", [False, True])
def test_cli_task_binds_requested_routes_role_and_receipt(tmp_path, compare):
    pytest.importorskip("openai")
    from benchmarks import replacement

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "alpha.txt").write_text("Alpha source\n")
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(script := DirectReviews(False)) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        arguments = ["--config", str(tmp_path / "wairu.toml"), "swarm", "run", "--request-id", REQUEST_ID,
                     "--task", "Inspect alpha.txt for review.", "--model", f"deepseek:{replacement.MODEL}", "--role", ROLE]
        models = [replacement.MODEL]
        if compare:
            arguments.extend(["--compare-models", "--model", "deepseek:deepseek-v4-pro?effort=high"])
            models.append("deepseek-v4-pro")
        code, expired, output, error = replacement.invoke(entry, arguments, env, workspace, 45)
        assert code == 0 and not expired, error.decode(errors="replace")
        report = json.loads(output)
        assert report["state"] == "completed"
        assert report.get("model_comparison", False) is compare
        grants = [f"deepseek/{replacement.MODEL}"]
        if compare:
            grants.append("deepseek/deepseek-v4-pro?effort=high")
        assert [member["requested_route"]["grant"] for member in report["members"]] == grants
        assert all(member["result"]["summary"].startswith("Verified alpha.txt.") for member in report["members"])
        code, expired, output, error = replacement.invoke(entry, arguments, env, workspace, 30)
        assert code == 0 and not expired, error.decode(errors="replace")
        assert json.loads(output) == {**report, "submission_reused": True}
    for model in models:
        requests = [request["body"] for request in script.requests if request["body"]["model"] == model]
        opening, feedback = requests
        assert opening["messages"][-1]["content"] == "Task: Inspect alpha.txt for review."
        if model == "deepseek-v4-pro":
            assert opening["reasoning_effort"] == feedback["reasoning_effort"] == "high"
    assert len(script.requests) == 2 * len(models) and not script.failures


def test_operator_swarm_uses_one_named_key_and_indexes_worker_transports(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    from benchmarks import replacement

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "alpha.txt").write_text("Alpha source\n")
    auth = []
    key, ambient, unused = "swarm-fixture-selected", "swarm-fixture-ambient", "swarm-fixture-unused"
    model = "team/chess"

    class Handler(replacement.BaseHTTPRequestHandler):
        def parse_request(self):
            parsed = super().parse_request()
            if parsed:
                auth.append((self.path, self.headers.get("Authorization")))
            return parsed

    class Review(DirectReviews):
        def answer(self, body):
            assert body["model"] == model
            assert all(secret not in json.dumps(body) for secret in (key, ambient, unused))
            if feedback := replacement.native_feedback(body["messages"], "inspect"):
                assert "Alpha source" in feedback[-1][1]
                return "Verified the original source. GOAL_COMPLETE"
            return "inspect", "read_file_lines", {"path": "alpha.txt", "offset": 1, "limit": 1}

    monkeypatch.setattr(replacement, "BaseHTTPRequestHandler", Handler)
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(script := Review(False)) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        config = tmp_path / "wairu.toml"
        original = config.read_text().partition("[storage.vector]")[2]
        config.write_text('[llmcore]\ndefault_provider="openrouter"\n[providers.openrouter]\n'
                          f'type="openrouter"\nbase_url="{endpoint}/selected/v1"\ndefault_model="{model}"\n'
                          "[storage.vector]" + original)
        (workspace / ".env").write_text(f'OPENROUTER_API_KEY={ambient}\n'
                                         f'LLMCORE_PROVIDERS__OPENROUTER__BASE_URL={endpoint}/ambient/v1\n')
        keys = tmp_path / "keys.env"
        keys.write_text(f'CHESS_KEY={key}\nUNRELATED_KEY={unused}\n')
        trace_dir = tmp_path / "trace"
        common = ["--config", str(config), "swarm"]
        launch = ("run", "--request-id", REQUEST_ID, "--task", "Inspect alpha.txt", "--model", f"openrouter:{model}")
        source = ("--key-from-dotenv", str(keys), "CHESS_KEY")

        def invoke(*args, expect=0):
            code, expired, output, error = replacement.invoke(entry, [*common, *args], env, workspace, 35)
            assert not expired and code == expect, error.decode(errors="replace")
            assert all(secret.encode() not in output + error for secret in (key, ambient, unused))
            return json.loads(output) if expect == 0 else error.decode(errors="replace")

        assert "same direct provider instance" in invoke(
            *launch, "--task", "Inspect another file", "--model", "deepseek:deepseek-flash", *source, expect=2,
        )
        assert "missing or empty" in invoke(*launch, *source[:-1], "MISSING", expect=2)
        assert not auth
        assert "with --trace-dir" in invoke(*launch, *source, "--trace-http-bodies", "10", expect=2)
        assert not auth
        flags = ("--trace-dir", str(trace_dir), "--trace-http-bodies", "10")
        observer = [str(entry), "swarm", "watch", "--request-id", REQUEST_ID, "--wait-for-start", "25",
                    "--recorded-captures", "--json"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        assert not journal.path.exists()
        with subprocess.Popen(observer, cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as watch:
            try:
                assert watch.poll() is None
                batch = invoke(*launch, *source, *flags)
                observed, error = watch.communicate(timeout=15)
                assert watch.returncode == 0, error.decode(errors="replace")
            finally:
                if watch.poll() is None:
                    watch.kill()
        snapshots = [json.loads(line) for line in observed.splitlines()]
        assert all(row["batch_id"] == batch["batch_id"] for row in snapshots)
        assert any(row.get("state") == "completed" for row in snapshots)
        assert any("capture" in row for row in snapshots)
        assert batch["state"] == "completed" and not batch["submission_reused"] and not script.failures
        assert all(path in {"/selected/v1/models", "/selected/v1/chat/completions"} and header == f"Bearer {key}"
                   for path, header in auth)
        assert sum(path == "/selected/v1/chat/completions" for path, _ in auth) == 2
        [capture] = trace_dir.glob("*.jsonl")
        assert all(secret.encode() not in capture.read_bytes() for secret in (key, ambient, unused))
        report = invoke("timeline", batch["batch_id"], "--capture", str(capture))
        [trace] = report["captures"]
        assert trace["worker"]["member"] == 1 and trace["worker"]["batch"] == batch["batch_id"]
        assert any(row.get("provider_diagnostics") for row in report["worker_events"])
        code, expired, output, error = replacement.invoke(entry, [
            "trace", "wire-response", str(capture), "1.1", "--host",
        ], env, workspace, 35)
        assert code == 0 and not expired, error
        wire = json.loads(output)
        assert wire["state"] == "readable" and wire["host"]["state"] == "linked"
        host = wire["host"]
        [start] = [row for row in report["worker_events"] if row["sequence"] == host["start_sequence"]]
        assert start["kind"] == "attempt.started" and start["step"] == host["step"]
        [call] = host["tool_execution"]["calls"]
        assert call["tool"] == "read_file_lines" and call["state"] == "succeeded"
        assert call["receipts"]["effect_start"] < call["receipts"]["result"]
        assert b"Alpha source" not in output and b"alpha.txt" not in output
        for selector in ([str(capture)], ["--turn", start["turn_id"]]):
            code, expired, output, error = replacement.invoke(
                entry, ["trace", "loops", *selector], env, workspace, 35,
            )
            assert code == 0 and not expired, error
            loops = json.loads(output)
            assert loops["worker"]["batch"] == batch["batch_id"] and loops["turn_id"] == start["turn_id"]
            assert loops["coverage"]["settled"] == 1 and loops["stop"] is None
            assert b"Alpha source" not in output and b"alpha.txt" not in output
        code, expired, _, error = replacement.invoke(
            entry, ["trace", "loops", str(capture)], env, tmp_path, 35,
        )
        assert code == 2 and not expired and b"No recorded turn in this workspace" in error
        from wairu.sessions.trace import TraceRecorder

        unscoped = tmp_path / "unscoped.jsonl"
        TraceRecorder(unscoped, turn_id=start["turn_id"]).close(0)
        code, expired, _, error = replacement.invoke(
            entry, ["trace", "loops", str(unscoped)], env, workspace, 35,
        )
        assert code == 2 and not expired and b"Worker capture is missing its swarm scope" in error
        original = config.read_text()
        before = len(auth)
        config.write_text(original.replace("/selected/v1", "/changed/v1"))
        assert "destination changed" in invoke(
            "follow", batch["members"][0]["agent_id"], "Check the same file.", *source, expect=2,
        )
        assert len(auth) == before
        config.write_text(original)
        keys.unlink()
        assert invoke(*launch, *source, *flags)["submission_reused"]
        assert len(auth) == before and list(trace_dir.glob("*.jsonl")) == [capture]
        keys.write_text(f"CHESS_KEY={key}\n")
        continued = invoke("follow", batch["members"][0]["agent_id"], "Check the same file.", *source)
        assert continued["state"] == "completed" and not script.failures
        assert all(path in {"/selected/v1/models", "/selected/v1/chat/completions"} and header == f"Bearer {key}"
                   for path, header in auth[before:])
        assert any(path == "/selected/v1/chat/completions" for path, _ in auth[before:])


def test_required_read_coverage_does_not_join_different_revisions_or_skip_columns():
    from wairu.sessions.swarm_evidence import check_required_reads

    revision = "sha256:" + "a" * 64
    requirement = [{"path": "review.txt", "start": 2, "end": 3, "revision": revision}]
    prefix = {"source": "review.txt", "revision": revision, "first": 2, "first_column": 0,
              "end_position": [2, 8], "id": "a" * 64, "sequence": 1}
    rest = {**prefix, "first_column": 8, "end_position": [4, 0], "id": "b" * 64, "sequence": 2}
    different_revision = {**rest, "revision": "sha256:" + "c" * 64}
    gap = {**rest, "first_column": 9, "id": "d" * 64, "sequence": 3}
    missing = check_required_reads(requirement, [gap, different_revision, prefix])
    assert not missing["verified"] and missing["ranges"] == [{"receipts": [prefix["id"]], "missing": [2, 8]}]
    complete = check_required_reads(requirement, [gap, rest, prefix])
    assert complete["verified"] and complete["ranges"] == [{"receipts": [prefix["id"], rest["id"]]}]


def test_required_committed_pages_keep_their_side_through_a_restart(tmp_path):
    from benchmarks import replacement
    from wairu.sessions.swarm_retry import SAVED_READ_CHECK

    workspace = tmp_path / "work"
    workspace.mkdir()
    replacement.git(workspace, "init", "-q")
    author = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid")
    line = "é" + "x" * 8300
    source = workspace / "same.txt"
    source.write_text(f"{line}\nShared last line\n")
    patch = workspace / "change.txt"
    commits = {}
    for side in ("base", "head"):
        patch.write_text(side + "\n")
        replacement.git(workspace, "add", ".")
        replacement.git(workspace, *author, "commit", "-qm", side)
        commits[side] = replacement.git(workspace, "rev-parse", "HEAD").strip()

    class Review(DirectReviews):
        cursor = None
        first_page = None

        def answer(self, body):
            messages = body["messages"]
            query = messages[-1]["content"]
            step = len(self.requests)
            if step == 1:
                assert "Use read_review_file" in query and "side base" in query and "side head" in query
                return "head", "read_review_file", {"side": "head", "path": "same.txt", "offset": 2, "limit": 1}
            if step == 2:
                page = json.loads(replacement.native_feedback(messages, "head")[-1][1])
                assert page["commit"] == commits["head"] and page["lines"] == ["2|Shared last line"]
                return "Complete. GOAL_COMPLETE"
            if step == 3:
                assert "Required evidence is still missing" in query and "side base" in query and "side head" not in query
                return "base-first", "read_review_file", {"side": "base", "path": "same.txt", "offset": 1, "limit": 2}
            if step == 4:
                page = json.loads(replacement.native_feedback(messages, "base-first")[-1][1])
                assert page["commit"] == commits["base"] and page["side"] == "base"
                self.cursor = page["next_read"]
                [self.first_page] = page["lines"]
                assert self.cursor["offset"] == 1 and self.cursor["column_offset"] > 8_000
                return "The partial page suffices. GOAL_COMPLETE"
            if step == 5:
                assert "Required evidence is still missing" in query and "side base" in query
                assert f"offset 1, column_offset {self.cursor['column_offset']}" in query
                return "base-rest", "read_review_file", self.cursor
            assert step == 6
            page = json.loads(replacement.native_feedback(messages, "base-rest")[-1][1])
            continuation, last = page["lines"]
            assert page["commit"] == commits["base"] and last == "2|Shared last line"
            assert self.first_page[2:] + continuation[2:] == line
            return "Verified both versions. GOAL_COMPLETE"

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_before_retry(self, kind, *args, **body):
    await record(self, kind, *args, **body)
    if kind == 'turn.closed' and (body.get('read_evidence') or {}).get('verified') is False:
        os._exit(74)

RecordedWorkerTurn.add = stop_before_retry
main()
"""
    with replacement.serve(script := Review(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        with Path(flags[1]).open("a") as config:
            config.write("\n[wairu.subagents]\nmax_iterations_per_child=3\n")
        cli = Path(sys.executable).with_name("wairu")
        route = f"deepseek:{replacement.MODEL}"
        comparison = f'{commits["base"]}..{commits["head"]}'
        launch = [*flags[:2], "swarm", "run", "--changes", comparison, "--together", "--model", route]
        code, expired, _, error = replacement.invoke(cli, [*launch, "--require-read", "base:same.txt:1-999"], env, workspace, 45)
        assert code == 2 and not expired and b"Required lines are unavailable in base:same.txt" in error
        assert not script.requests
        code, expired, out, error = replacement.invoke(sys.executable, ["-B", "-c", cut, *launch,
            "--require-read", "base:same.txt:1-2", "--require-read", "head:same.txt:2-2"], env, workspace, 45)
        assert code == 74 and not expired and len(script.requests) == 2, (out, error, script.failures)
        source.write_text("Live checkout has diverged\n")
        replacement.git(workspace, *author, "commit", "-qam", "new checkout")

        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        pending = read_swarm(journal, str(workspace), batch["id"])["members"][0]
        required = pending["required_reads"]
        assert pending["dispatch_state"] == SAVED_READ_CHECK
        assert {row["committed_source"]["side"] for row in required} == {"base", "head"}
        assert len({row["revision"] for row in required}) == 1
        code, expired, out, error = replacement.invoke(cli, [*flags[:2], "swarm", "resume", batch["id"],
            "--generation", "1", "--member", "1", "--retry-unknown"], env, workspace, 45)
        assert code == 0 and not expired, (out, error, script.failures)
        [member] = json.loads(out)["members"]
        assert member["state"] == "completed" and member["required_reads"] == required
        result = member["result"]["read_evidence"]
        assert result["verified"] and [len(row["receipts"]) for row in result["ranges"]] == [2, 1]
        assert len(script.requests) == 6 and not script.failures


@pytest.mark.parametrize(("history", "changed_source", "batch_read"), [
    pytest.param(False, False, False, id="active-only"),
    pytest.param(True, False, False, id="after-history-cut"),
    pytest.param(False, True, False, id="changed-source"),
    pytest.param(False, False, True, id="partial-batch"),
])
def test_swarm_serving_tokenizer_keeps_oversized_active_read_after_restart(tmp_path, history, changed_source, batch_read):
    from benchmarks import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    marker = "ORIGINAL-COMPILER-142"
    current = workspace / "current.txt"
    current.write_text("lead detail " * 220 + marker + " tail noise" * 245 + "\n")
    companion_marker = "original café ✓"
    companion_prefix = "second result " * 4
    if batch_read:
        current.write_text(("compile detail " * 5 + "\n") * 42 + marker + "\n")
        (workspace / "companion.txt").write_text((companion_prefix + "\n") * 31 + companion_marker + "\n")
    (workspace / "old.txt").write_text("old evidence " * 520 + "\n")
    script = DirectReviews(False)
    probes = []
    rejected = []

    def count(body):
        messages = body["messages"]
        rows = fixture.native_feedback(messages, "current-read")
        if not rows or fixture.native_feedback(messages, "page"):
            return 1500
        if "saved_text" in json.loads(rows[-1][1]):
            return 5100
        if history and not fixture.native_feedback(messages, "old-read"):
            return 8300
        return 9300

    def tokenize(body):
        probes.append(body)
        return {"count": count(body), "max_model_len": 8192}

    def answer(body):
        messages = body["messages"]
        if page := fixture.native_feedback(messages, "page"):
            saved = json.loads(page[-1][1])
            if batch_read:
                assert saved["lines"] == [f"43|{marker}"] and saved["batch_index"] == 1
                if second := fixture.native_feedback(messages, "companion"):
                    other = json.loads(second[-1][1])
                    assert other["data"] == f"32|{companion_marker}\n" and other["batch_index"] == 3
                    return "Reopened both original batch ranges. GOAL_COMPLETE"
                unavailable = fixture.native_feedback(messages, "unavailable")
                if not unavailable:
                    return "unavailable", "read_saved_text", {"ref": saved["ref"], "batch_index": 2, "line": 1}
                assert unavailable[-1][1].startswith("Error: [execution_failed]")
                byte_offset = sum(len(f"{number}|{companion_prefix}\n".encode()) for number in range(1, 32))
                return "companion", "read_saved_text", {
                    "ref": saved["ref"], "batch_index": 3, "batch_byte_offset": byte_offset,
                    "limit": len(f"32|{companion_marker}\n".encode()),
                }
            assert saved["data"] == marker
            return "Reopened the original compiler marker. GOAL_COMPLETE"
        if rows := fixture.native_feedback(messages, "current-read"):
            if count(body) > 8192:
                rejected.append(count(body))
                return fixture.HttpFailure(400, {"error": {"type": "BadRequestError", "param": "input_tokens",
                    "code": 400, "message": f"Maximum context 8192 tokens. Your prompt contains {count(body)} tokens."}})
            assert marker not in rows[-1][1]
            earlier_bodies = [probe for probe in probes if count(probe) == 5100]
            assert any(probe["messages"] == messages and probe["tools"] == body["tools"] for probe in earlier_bodies)
            projection = json.loads(rows[-1][1])
            if batch_read:
                assert [page["batch_index"] for page in projection["ranges"]] == [1, 3]
                assert projection["unavailable_batch_indices"] == [2]
                assert [page["path"] for page in projection["ranges"]] == ["current.txt", "companion.txt"]
                assert companion_marker not in rows[-1][1]
                return "page", "read_saved_text", {
                    "ref": projection["saved_text"], "batch_index": 1, "line": 43, "limit": 64,
                }
            return "page", "read_saved_text", {
                "ref": projection["saved_text"], "offset": original_offset[0], "limit": len(marker),
            }
        if history and not fixture.native_feedback(messages, "old-read"):
            return "old-read", "read_file_lines", {"path": "old.txt", "offset": 1, "limit": 1}
        if batch_read:
            return "current-read", "read_file_ranges", {"ranges": [
                {"path": "current.txt", "limit": 43},
                {"path": "missing.txt", "limit": 1},
                {"path": "companion.txt", "limit": 32},
            ]}
        return "current-read", "read_file_lines", {"path": "current.txt", "offset": 1, "limit": 1}

    original_offset = []
    script.answer = answer
    stop = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def record_then_kill(self, kind, *args, **body):
    await record(self, kind, *args, **body)
    if kind == BARRIER:
        os.kill(os.getpid(), signal.SIGKILL)

RecordedWorkerTurn.add = record_then_kill
main()
"""
    with fixture.serve(script, tokenize=tokenize) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        settings = ('\n[wairu.plugins.files]\nbatch_reads=true\n'
                    '[wairu.subagents]\nallow_tools=["read_file_lines","read_file_ranges"]\n') if batch_read else ""
        profile.write_text(profile.read_text().replace("providers.deepseek", "providers.vllm").replace(
            'default_provider="deepseek"', 'default_provider="vllm"',
        ).replace('thinking="disabled"', 'transport="httpx"\nfallback_context_length=32768\n'
                                          'rendered_chat_tokenizer="auto"')
            + settings + '\n[context_management]\nreserved_response_tokens=1024\nsafety_margin_tokens=512\n'
              '[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=2\nrolling_threshold_tokens=16000\n'
              'rolling_tokenizer="provider"\nrolling_reopen_text_reads=true\n'
            + ("rolling_reopen_batch_reads=true\n" if batch_read else ""))
        common = [*flags[:2], "swarm"]
        barrier = "context.worker_compacted" if history else "feedback.offloaded"
        args = [*common, "run", "--task", "Inspect the compiler evidence.", "--model", f"vllm:{fixture.MODEL}"]
        code, expired, out, err = fixture.invoke(
            sys.executable, ["-B", "-c", f"BARRIER = {barrier!r}\n{stop}", *args], env, workspace, 45,
        )
        assert not expired and code == -signal.SIGKILL and not rejected, (out, err, script.failures, rejected)
        assert len(script.requests) == (2 if history else 1)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        [turn] = journal.streams(str(workspace), "swarm-turn")
        rows = list(journal.replay(str(workspace), "swarm-turn", turn["id"]))
        [active] = [row["body"]["result"] for row in rows if row["kind"] == "tool.result"
                    and row["body"]["result"]["call_id"] == "current-read"]
        native = next(row[1] for probe in probes for row in fixture.native_feedback(probe["messages"], "current-read")
                      if row[0] == "reply" and marker in row[1])
        assert marker in json.dumps(active)
        if not batch_read:
            original_offset.append(native.encode().index(marker.encode()))
        profile.write_text(profile.read_text() + "rolling_tokenizer_offload_feedback=false\n")
        probes_at_cut = len(probes)
        entry = Path(sys.executable).with_name("wairu")
        if not history:
            code, expired, out, err = fixture.invoke(entry, [*common, "recovery", batch["id"]], env, workspace, 45)
            assert code == 0 and not expired, err
            [member] = json.loads(out)["workers"]
            assert member["action"] == "resume" and "saved its compacted context" in member["reason"]
        if changed_source:
            current.write_text("different compiler output\n")
        code, expired, out, err = fixture.invoke(
            entry, [*common, "resume", batch["id"], "--generation", "1", "--member", "1"], env, workspace, 45,
        )
        if changed_source:
            assert code == 1 and not expired
            assert json.loads(out)["members"][0]["result"]["recovery_state"] == "worker_source_changed"
            assert len(script.requests) == 1 and len(probes) == probes_at_cut and not script.failures
            return
        assert code == 0 and not expired and not rejected and not script.failures, (out, err, script.failures, rejected)
        assert json.loads(out)["state"] == "completed"
        rows = list(journal.replay(str(workspace), "swarm-turn", turn["id"]))
        [offload] = [row for row in rows if row["kind"] == "feedback.offloaded"]
        evidence = offload["body"]["serving"]
        assert evidence["before_tokens"] == (8300 if history else 9300)
        assert evidence["after_tokens"] == 5100 and evidence["reserved_tokens"] == 1536
        assert sum(count(probe) == 5100 for probe in probes[:probes_at_cut]) == int(not history)
        [pressure] = [row for row in rows if row["seq"] == evidence["pressure_sequence"]]
        assert pressure["kind"] == ("context.worker_compacted" if history else "context.worker_compaction_skipped")
        assert not any(row["kind"] == "attempt.context_rejected" for row in rows)
        assert len([row for row in rows if row["kind"] == "tool.result"
                    and row["body"]["result"]["call_id"] == "current-read"]) == 1
        current.write_text("different compiler output\n")
    code, expired, out, err = fixture.invoke(entry, [*common, "timeline", batch["id"]], env, workspace, 45)
    assert code == 0 and not expired, err
    timeline = json.loads(out)["worker_events"]
    [reported] = [row for row in timeline if row["kind"] == "feedback.offloaded"]
    assert reported["feedback_offload"]["serving"] == evidence and marker not in out.decode()
    [page] = [row["seq"] for row in rows if row["kind"] == "tool.result" and row["body"]["result"]["call_id"] == "page"]
    code, expired, out, err = fixture.invoke(
        entry, [*common, "receipt", batch["id"], turn["id"], str(page), "--output", "--json"], env, workspace, 45,
    )
    assert code == 0 and not expired and marker in out.decode(), (out, err)
    if batch_read:
        [page] = [row["seq"] for row in rows if row["kind"] == "tool.result"
                  and row["body"]["result"]["call_id"] == "companion"]
        code, expired, out, err = fixture.invoke(
            entry, [*common, "receipt", batch["id"], turn["id"], str(page), "--output", "--json"], env, workspace, 45,
        )
        assert code == 0 and not expired, (out, err)
        assert companion_marker in json.loads(out)["output"]["text"]


@pytest.mark.parametrize("mode", ["normal", "opening-cut", "guarded-settle", "incorrect", "missing-read", "disabled"])
def test_operator_swarm_checks_tools_disabled_read_stall_answer(tmp_path, mode):
    from benchmarks import replacement
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_retry import SAVED_FINDING_CHECK

    pytest.importorskip("semantiscan.indexing.passages")
    workspace = tmp_path / "work"
    workspace.mkdir()
    source = workspace / "settings.txt"
    source.write_text("limit = 100\nadjustment = 8\n")
    contract = tmp_path / "findings.json"
    contract.write_text(json.dumps({
        "correction_excerpt_bytes": 1024,
        "checks": [{"id": "limit", "question": "What is the adjusted limit?", "ranges": [1],
                    "expected_value": 108, "evidence_ranges": [1, 2]}],
    }))
    result = {"findings": [{"id": "limit", "claim": "The default plus the adjustment.",
                            "value": 107 if mode == "incorrect" else 108,
                            "citation": {"range": 1, "line": 1, "quote": "limit = 100"}}]}
    raw = f"I used both numbered rows.\n\n```json\n{json.dumps(result)}\n```\n\nGOAL_COMPLETE"

    class RepeatedReader(DirectReviews):
        def answer(self, body):
            step = len(self.requests)
            if step <= 3:
                assert body.get("tools")
                return f"read-{step}", "read_file_lines", {
                    "path": "settings.txt", "offset": 1, "limit": 1 if mode == "missing-read" else 2,
                }
            assert step == 4 and not body.get("tools")
            assert "Three consecutive tool rounds returned the same local evidence" in body["messages"][-1]["content"]
            return raw

    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
record = RecordedWorkerTurn.add
async def cut_after_record(self, kind, *args, **body):
    await record(self, kind, *args, **body)
    if (os.environ["WAIRU_FIXTURE_READ_STALL_CUT"] == kind
            and self.tool_stall is not None and self.read_stall_finding_step is not None):
        os._exit(77)
RecordedWorkerTurn.add = cut_after_record
main()
"""
    cli = Path(sys.executable).with_name("wairu")
    with replacement.serve(script := RepeatedReader(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        profile = Path(flags[1])
        setting = "false" if mode == "disabled" else "true"
        profile.write_text(
            profile.read_text().replace('[wairu.protocol]\n', f'[wairu.protocol]\nworker_findings_check_read_stall={setting}\n')
            + "\n[wairu.subagents]\nmax_iterations_per_child=1\nmax_tool_rounds_per_iteration=5\n"
        )
        common = [*flags[:2], "swarm"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        budget_args, cut = [], None
        if mode == "guarded-settle":
            budget_args = ["--budget", BudgetLedger(journal, str(workspace)).create(1_000_000_000, 320)]
            cut = "attempt.settled"
        elif mode == "opening-cut":
            cut = "tools.stalled"
        launch = [
            *common, "run", "--task", "Review the adjusted limit", "--model", f"deepseek:{replacement.MODEL}",
            "--findings", str(contract), "--require-workspace-read", "settings.txt:1-1",
            "--require-workspace-read", "settings.txt:2-2", "--evidence-retry-turns", "0", *budget_args,
        ]
        command, args = (sys.executable, ["-B", "-c", crash, *launch]) if cut else (cli, launch)
        code, expired, stdout, stderr = replacement.invoke(
            command, args, {**env, **({"WAIRU_FIXTURE_READ_STALL_CUT": cut} if cut else {})}, workspace, 45,
        )
        assert not expired and code == (77 if cut else 0), (stdout, stderr, script.failures)
        [batch] = journal.streams(str(workspace), "swarm")
        batch_id = batch["id"]
        if cut:
            assert len(script.requests) == (3 if mode == "opening-cut" else 4)
            assert read_swarm(journal, str(workspace), batch_id)["members"][0]["dispatch_state"] == SAVED_FINDING_CHECK
            profile.write_text(profile.read_text().replace("worker_findings_check_read_stall=true",
                                                           "worker_findings_check_read_stall=false"))
            recovery_args = ["--settle"] if mode == "guarded-settle" else ["--member", "1"]
            code, expired, stdout, stderr = replacement.invoke(
                cli, [*common, "resume", batch_id, "--generation", "1", *recovery_args], env, workspace, 45,
            )
            assert not expired and code == 0, (stdout, stderr, script.failures)
        assert len(script.requests) == 4 and not script.failures
        [member] = read_swarm(journal, str(workspace), batch_id)["members"]
        [turn] = journal.streams(str(workspace), "swarm-turn")
        events = journal.events(str(workspace), "swarm-turn", turn["id"])
        [stall] = [event for event in events if event["kind"] == "tools.stalled"]
        [close] = [event["body"] for event in events if event["kind"] == "turn.closed"]
        [synthesis] = [event["body"] for event in events
                       if event["kind"] in {"attempt.settled", "attempt.reconciled"} and event["body"]["step"] == 3]
        assert synthesis["text"] == raw
        assert sum(event["kind"] == "tool.result" for event in events) == 3
        if mode in {"missing-read", "disabled"}:
            assert member["state"] == "failed" and member["result"]["error"] == "repeated_unchanged_reads"
            assert "finding_report_after_read_stall" not in close
        else:
            assert close["finding_report_after_read_stall"] == stall["seq"]
            assert close["read_evidence"]["verified"]
            assert close["response"].startswith('{"findings":') and close["response"].endswith("GOAL_COMPLETE")
            assert "tool_stop" not in close
            [finding] = member["result"]["finding_evidence"]["findings"]
            if mode == "incorrect":
                assert member["state"] == "failed" and finding["issue"] == "expected_value_mismatch"
            else:
                assert member["state"] == "completed" and finding["checked_value"] == 108


@pytest.mark.parametrize("mode", [
    "reject-inaccurate", "recover-correction", "budget-exhausted", "prose-envelope",
    "reject-expected-value", "recover-expected-value", "resume-settled-expected-value",
    "resume-settled-cut-expected-value", "resume-settled-budget-expected-value", "resume-settled-cut-literal",
    "resume-settled-guarded-stop-expected-value", "resume-settled-guarded-stop-calculated-expected-value",
])
def test_operator_swarm_checks_report_against_confirmed_reads(tmp_path, mode, monkeypatch):
    from benchmarks import replacement
    from wairu.sessions.swarm_findings import finding_counts
    from wairu.sessions.swarm_retry import SAVED_FINDING_CHECK

    pytest.importorskip("semantiscan.indexing.passages")
    recover = not mode.startswith("reject-")
    settled = mode.startswith("resume-settled-")
    offline_stop = mode.startswith("resume-settled-guarded-stop-")
    calculated = mode == "resume-settled-guarded-stop-calculated-expected-value"
    repair_cut = mode.startswith("resume-settled-cut-") or offline_stop
    initial_cut = recover and not settled
    exhausted = mode in {"budget-exhausted", "resume-settled-budget-expected-value"}
    guarded = exhausted or offline_stop
    prose = mode == "prose-envelope"
    computed = mode.endswith("expected-value")
    cross_source = mode == "resume-settled-cut-expected-value" or offline_stop
    question = ("What is the default limit plus the configured adjustment?" if cross_source else
                "What is the default limit plus eight?" if computed else "What is the default limit?")
    value_contract = ({"expected_value": 108, "evidence_ranges": [1, 3]} if cross_source else
                      {"expected_value": 108} if computed else {"literal": "100"})
    if calculated:
        value_contract["allow_calculation"] = True
    incorrect_value = 50 if computed else "50"
    correct_value = 108 if computed else "100"
    value_issue = "expected_value_mismatch" if computed else "literal_not_verified"
    if calculated:
        value_issue = "calculation_value_mismatch"
    assignment = "Check the viewer's reported defaults. Apply the adjustment from the configuration."
    workspace = tmp_path / "work"
    workspace.mkdir()
    source = workspace / "api.txt"
    content = 'limit = min(500, int(request.get("limit", 100)))\nverify_digests=False\n'
    content += 'configured_adjustment = 8\n' if cross_source else ''
    content += 'outside the required ranges\n'
    source.write_text(content)
    contract = tmp_path / "findings.json"
    contract.write_text(json.dumps({
        "correction_excerpt_bytes": 1024,
        **({"allow_surrounding_prose": True} if prose else {}),
        "checks": [
            {"id": "default", "question": question, "ranges": [1], **value_contract},
            {"id": "ceiling", "question": "What is the largest limit?", "ranges": [1], "literal": "500"},
            {"id": "digest", "question": "How is the verifier called?", "ranges": [2], "literal": "verify_digests=False"},
        ],
    }))

    def finding(identifier, value, index, line, quote):
        return {"id": identifier, "claim": f"The value is {value}", "value": value,
                "citation": {"range": index, "line": line, "quote": quote}}

    ceiling = finding("ceiling", "500", 1, 1, "min(500,")

    class Review(DirectReviews):
        council_briefs = None

        def answer(self, body):
            step = len(self.requests)
            messages = body["messages"]
            query = messages[-1]["content"]
            if self.council_briefs is not None:
                material = json.loads(query)
                self.council_briefs.append(material)
                ballot = {"choice": "verified", "rationale": "The supplied evidence can be evaluated independently.",
                          "strongest_objection": "The source scope can be broader.",
                          "verification": "Inspect the record of the worker's read."}
                if grants := material["source_passages"]:
                    ballot["citations"] = [{"field": "rationale", "entry_id": grants[0]["entry_id"], "line": 1}]
                return json.dumps(ballot)
            if step == 1:
                assert "Required findings for this assignment" in query and question in query
                assert '"literal":"100"' not in query
                if computed:
                    assert 'Include "value" as a JSON integer.' in query
                    assert 'Prefer "calculation"' not in query
                    assert "expected_value" not in json.dumps(messages) and not re.search(r"\b108\b", query)
                if cross_source:
                    assert "Allowed citation ranges are 1." in query and "Use every line in source ranges 1, 3" in query
                return "read-source", "read_file_lines", {"path": "api.txt", "offset": 1, "limit": 4}
            if step == 2:
                assert replacement.native_feedback(messages, "read-source")
                result = [finding("default", incorrect_value, 1, 1, ', 100)'), ceiling,
                          finding("digest", "verify_digests=False", 1, 1, ', 100)')]
                if calculated:
                    result[0]["calculation"] = "100 + 9"
            else:
                assert step == 3 and "Correct the failed findings" in query
                assert value_issue in query and "invalid_finding_or_scope" in query
                assert "Verified source excerpts" in query and "verify_digests=False" in query
                assert "outside the required ranges" not in query and "replacement source" not in query
                if computed:
                    assert not re.search(r"\b108\b", query)
                    if not calculated:
                        assert "Recompute each mismatched value" in query
                    if cross_source:
                        line = next(line for line in query.splitlines() if line.startswith("Verified source excerpts"))
                        assert '"range":3,"text":"configured_adjustment = 8"' in line
                        assert not body.get("tools")
                else:
                    assert 'Verified literal corrections: [{"id":"default","line":1,"range":1,"value":"100"}]' in query
                result = [finding("default", correct_value, 1, 1, ', 100)'), ceiling,
                          finding("digest", "verify_digests=False", 2, 2, "verify_digests=False")]
                if calculated:
                    assert 'provide exactly one of "calculation" and "value"' in query
                    assert ('Previous calculation conflicts: '
                            '[{"calculation_evaluated_to":109,"id":"default","submitted_value":50}]') in query
                    assert f"Original worker assignment:\n{assignment}" in query
                    result[0].pop("value")
                    result[0].update(calculation="100 + 8", claim="The default plus the configured adjustment")
            report = json.dumps({"findings": result})
            if step == 3:
                if cross_source:
                    return report
                if prose:
                    return "The stale note says 50.\n\n" + report + "\n\nGOAL_COMPLETE: Rechecked the saved lines."
                return "The stale note says 50.\n```json\n" + report + "\n```\nGOAL_COMPLETE"
            return report + "\nGOAL_COMPLETE"

    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
record = RecordedWorkerTurn.add
async def stop_after_check(self, kind, *args, **body):
    await record(self, kind, *args, **body)
    if os.environ.get("CUT_SCOPED_CORRECTION_OPENING") == "1":
        if kind == "turn.opened" and body.get("finding_correction_answer_only"):
            assert body["rounds"] == 0
            os._exit(75)
        return
    if (os.environ.get("CUT_SETTLED_CORRECTION_REPLY") == "1" and kind == "attempt.settled"
            and self.opened.get("finding_correction_answer_only")):
        os._exit(76)
    if kind == "turn.closed" and "finding_evidence" in body:
        os._exit(74)
RecordedWorkerTurn.add = stop_after_check
main()
"""
    cli = Path(sys.executable).with_name("wairu")
    with replacement.serve(script := Review(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        with Path(flags[1]).open("a") as profile:
            profile.write(f"\n[wairu.subagents]\nmax_iterations_per_child={2 if initial_cut else 1}\n")
        common = [*flags[:2], "swarm"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        budget = []
        if guarded:
            from llmcore.routing.reservations import SpendQuote

            from wairu.sessions.spending import BudgetLedger

            ledger = BudgetLedger(journal, str(workspace))
            budget_id = ledger.create(1_000_000_000, 320)
            budget = ["--budget", budget_id]
        launch = [*common, "run", "--task", assignment, "--model",
                  f"deepseek:{replacement.MODEL}", "--findings", str(contract),
                  "--require-workspace-read", "api.txt:1-1", "--require-workspace-read", "api.txt:2-2",
                  *(["--require-workspace-read", "api.txt:3-3"] if cross_source else []),
                  "--evidence-retry-turns", "0", *budget]
        args = ["-B", "-c", crash, *launch] if initial_cut else launch
        code, expired, output, error = replacement.invoke(sys.executable if initial_cut else cli,
                                                           args, env, workspace, 45)
        assert code == (74 if initial_cut else 0) and not expired, (output, error, script.failures)
        assert len(script.requests) == 2
        [batch] = journal.streams(str(workspace), "swarm")
        batch_id = batch["id"]
        watch_args = [*common, "watch", batch_id, "--once", "--json"]
        if recover:
            [member] = read_swarm(journal, str(workspace), batch_id)["members"]
            previous_session = member.get("result", {}).get("session_id")
            if settled:
                assert member["state"] == "failed" and member["result"]["error"] == "required_findings_failed"
                assert member["result"]["iterations"] == 1
                code, expired, plan, error = replacement.invoke(cli, [*common, "recovery", batch_id], env, workspace, 30)
                assert code == 0 and not expired, error
                recovery = json.loads(plan)
                [worker] = recovery["workers"]
                [choice] = recovery["choices"]
                assert worker["action"] == choice["action"] == "resume"
                assert "one turn to correct the failed findings" in worker["reason"]
                assert choice["members"] == [1] and not choice["retry_unknown"]
            elif not guarded:
                assert member["dispatch_state"] == SAVED_FINDING_CHECK
            if exhausted:
                available = ledger.status(budget_id)["available"]
                ledger.reserve(budget_id, "fixture/hold", "fixture/hold",
                               SpendQuote("fixture", "fixture", "fixture", available, 1, 1, 0))
            if computed:
                code, expired, watched, error = replacement.invoke(cli, watch_args, env, workspace, 30)
                assert code == 0 and not expired, error
                [watched_member] = json.loads(watched)["members"]
                assert watched_member["read_coverage"]["confirmed"] == (3 if cross_source else 2)
                assert watched_member["finding_progress"] == {
                    "state": "settled" if settled else "last_checked", "required": 3, "cited": 2, "verified": 1,
                    "issue_counts": {value_issue: 1, "invalid_finding_or_scope": 1},
                }
                assert b'"checked_value"' not in watched and b'"claim"' not in watched and b'"expected_value"' not in watched
                assert len(script.requests) == 2
            source.write_text("replacement source\n")
            contract.unlink()
            resume = [*common, "resume", batch_id, "--generation", "1", "--member", "1"]
            if calculated:
                config = Path(flags[1])
                config.write_text(config.read_text().replace(
                    "[wairu.protocol]\n", "[wairu.protocol]\nworker_findings_calculation_feedback=false\n"
                    "worker_findings_calculation_assignment_bytes=0\n",
                ))
            if repair_cut:
                if cross_source and not offline_stop:
                    code, expired, output, error = replacement.invoke(
                        sys.executable, ["-B", "-c", crash, *resume],
                        {**env, "CUT_SCOPED_CORRECTION_OPENING": "1"}, workspace, 45,
                    )
                    assert code == 75 and not expired and len(script.requests) == 2, (output, error, script.failures)
                    opened = read_swarm(journal, str(workspace), batch_id)
                    assert opened["members"][0]["dispatch_state"] == SAVED_FINDING_CHECK
                    resume[-3] = str(opened["generation"])
                    with Path(flags[1]).open() as profile:
                        config = profile.read().replace(
                            "[wairu.protocol]\n", "[wairu.protocol]\nworker_findings_answer_only=false\n"
                            "worker_findings_accept_unmarked_correction=false\n",
                        )
                    Path(flags[1]).write_text(config)
                code, expired, output, error = replacement.invoke(
                    sys.executable, ["-B", "-c", crash, *resume],
                    {**env, "CUT_SETTLED_CORRECTION_REPLY": "1"} if offline_stop else env, workspace, 45,
                )
                assert code == (76 if offline_stop else 74) and not expired and len(script.requests) == 3, (
                    output, error, script.failures,
                )
                generation = str(read_swarm(journal, str(workspace), batch_id)["generation"])
                if offline_stop:
                    resume = [*common, "resume", batch_id, "--generation", generation, "--settle"]
                else:
                    resume[-3] = generation
            code, expired, output, error = replacement.invoke(
                cli, resume, env, workspace, 45,
            )
            assert code == (1 if exhausted else 0) and not expired, (output, error, script.failures)
            assert len(script.requests) == (2 if exhausted else 3)
        [member] = json.loads(output)["members"]
        result = member["result"]
        if cross_source:
            timeline_code, expired, timeline_output, error = replacement.invoke(
                cli, [*common, "timeline", batch_id, "--member", "1"], env, workspace, 35,
            )
            assert timeline_code == 0 and not expired, error
            [adoption] = [row for row in json.loads(timeline_output)["worker_events"]
                          if row.get("required_findings", {}).get("finding_report_from_stop")]
            events = journal.events(str(workspace), "swarm-turn", adoption["turn_id"])
            [reply] = [row["body"] for row in events if row["kind"] == "attempt.settled"]
            assert (reply.get("stream_finish_reason") or reply.get("buffered_finish_reason")) == "stop"
            assert "GOAL_COMPLETE" not in reply["text"]
            raw = json.loads(reply["text"])["findings"][0]
            if calculated:
                assert raw["calculation"] == "100 + 8" and "value" not in raw
            else:
                assert raw["value"] == correct_value
        assert result["read_evidence"]["verified"]
        if exhausted:
            assert member["state"] == "failed" and "budget_denied" in result["error"]
            assert "finding_evidence" not in result
            return
        if settled:
            assert result["session_id"] == previous_session
            from wairu.sessions.swarm_reads import read_receipts

            [read] = read_receipts(journal, str(workspace), batch_id, member=1)
            assert read["confirmation"] is not None
        report = result["finding_evidence"]
        if computed:
            code, expired, watched, error = replacement.invoke(cli, watch_args, env, workspace, 30)
            assert code == 0 and not expired, error
            [watched_member] = json.loads(watched)["members"]
            progress = watched_member["finding_progress"]
            assert progress == {
                "state": "settled", **finding_counts(report),
                "issue_counts": {} if recover else {"expected_value_mismatch": 1, "invalid_finding_or_scope": 1},
            }
            from wairu.sessions.swarm_view import _read_detail, read_swarm_roster

            [inspected] = read_swarm_roster(journal, str(workspace), batch_id)["members"]
            assert inspected["finding_progress"] == progress
            details = _read_detail(batch_id, inspected, 1)
            assert f"Findings {progress['verified']}/3 verified · {progress['cited']} cited" in details
            assert ("1 expected value mismatch" in details) is not recover
            assert b'"checked_value"' not in watched and b'"claim"' not in watched and b'"expected_value"' not in watched
        if recover:
            assert member["state"] == "completed" and result["iterations"] == 2
            assert finding_counts(report) == {"required": 3, "cited": 3, "verified": 3}
            default, ceiling_row, digest = report["findings"]
            assert default["checked_value" if computed else "value"] == correct_value
            if calculated:
                assert default["calculation"] == "100 + 8"
            assert [ceiling_row["value"], digest["value"]] == ["500", "verify_digests=False"]
            assert "The stale note" not in result["summary"]
            assert result["summary"].startswith(f"default: {correct_value}")
            selected = f"1@{member['generation']}"
            council = [*flags[:2], "council", "run", "--question", "Review the checked pagination finding",
                       "--option", "verified", "--option", "needs review", "--seat", f"reader=deepseek:{replacement.MODEL}",
                       "--seat", f"peer=deepseek:{replacement.MODEL}", "--record",
                       "--swarm-evidence", batch_id, "--finding", selected, "--blind-swarm",
                       "--source-workspace", "--line-citations", "--cite-finding", f"reader={batch_id}:{selected}/default"]
            code, expired, _, error = replacement.invoke(cli, [*council, "--preview-roster"], env, workspace, 35)
            assert code == 2 and not expired, error
            assert len(script.requests) == 3
            source.write_text(content)
            code, expired, preview_out, error = replacement.invoke(cli, [*council, "--preview-roster"], env, workspace, 35)
            assert code == 0 and not expired, error
            preview = json.loads(preview_out)["evidence_preview"]
            entry_id, = preview["sources"]["seats"]["reader"]
            assert not preview["sources"]["seats"]["peer"]
            evidence, = preview["sources"]["worker_reads"]["reader"][entry_id]
            assert {"value", "checked_value"}.isdisjoint(evidence["checked_finding"])
            assert evidence["verification"] == ("expected_value" if computed else "literal")
            script.council_briefs = []
            code, expired, memo_out, error = replacement.invoke(
                cli, [*council, "--expect-evidence", preview["sha256"]], env, workspace, 45,
            )
            assert code == 0 and not expired, (error, script.failures)
            received, = [brief for brief in script.council_briefs if brief["source_passages"]]
            withheld, = [brief for brief in script.council_briefs if not brief["source_passages"]]
            assert received["source_passages"][0]["lines"] == [{"line": 1, "text": ", 100)"}]
            assert received["checked_findings"] == [
                {"check_id": "default", "entry_id": entry_id, "finding_id": received["review_evidence"]["findings"][0]["id"],
                 "source_line": 1, "passage_line": 1,
                 **({"value": 108, "verification": "expected_value"} if computed
                    else {"value": "100", "verification": "literal"})},
            ]
            assert "checked_findings" not in withheld and batch_id not in json.dumps(received)
            memo = json.loads(memo_out)
            assert all(seat["status"] == "voted" for seat in memo["seats"])
            [opened] = journal.events(str(workspace), "council", memo["council_id"], limit=1)
            assert opened["body"]["source_protocol"] == (19 if computed else 16)
            code, expired, _, error = replacement.invoke(
                cli, [*flags[:2], "council", "show", memo["council_id"]], env, workspace, 35,
            )
            assert code == 0 and not expired and len(script.council_briefs) == 2, error
            if mode == "resume-settled-expected-value":
                scoped = [*council, "--swarm-passages-only"]
                assert all("verify_digests=False" in json.dumps(brief) for brief in script.council_briefs)
                code, expired, _, error = replacement.invoke(
                    cli, [*scoped, "--expect-evidence", preview["sha256"]], env, workspace, 35,
                )
                assert code == 2 and not expired and b"evidence changed" in error, error
                assert len(script.council_briefs) == 2
                code, expired, scoped_out, error = replacement.invoke(
                    cli, [*scoped, "--preview-roster"], env, workspace, 35,
                )
                assert code == 0 and not expired, error
                scoped_preview = json.loads(scoped_out)["evidence_preview"]
                assert scoped_preview["sources"] == preview["sources"]
                script.council_briefs.clear()
                code, expired, scoped_out, error = replacement.invoke(
                    cli, [*scoped, "--expect-evidence", scoped_preview["sha256"]], env, workspace, 45,
                )
                assert code == 0 and not expired, (error, script.failures)
                assert len(script.council_briefs) == 2
                assert all("verify_digests=False" not in json.dumps(brief) for brief in script.council_briefs)
                granted, = [brief for brief in script.council_briefs if brief["source_passages"]]
                assert granted["checked_findings"][0]["value"] == correct_value
                assert granted["source_passages"] == received["source_passages"]
                scoped_memo = json.loads(scoped_out)
                code, expired, scoped_out, error = replacement.invoke(
                    cli, [*flags[:2], "council", "show", scoped_memo["council_id"]], env, workspace, 35,
                )
                assert code == 0 and not expired and json.loads(scoped_out) == scoped_memo, error
                assert len(script.council_briefs) == 2
            if (not computed or mode == "resume-settled-expected-value") and importlib.util.find_spec("avui") is not None:
                monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
                from replacement_interactive import Peer

                with Path(flags[1]).open("a") as profile:
                    profile.write(
                        '\n[wairu.council]\nline_citations=true\n[wairu.council.presets.checked]\nrevision=1\n'
                        f'seats=["reader=deepseek:{replacement.MODEL}","peer=deepseek:{replacement.MODEL}"]\n'
                    )
                ask = (f'/council ask --preset checked --question "Check the default" '
                       f'--option verified --option "needs review" --finding {batch_id}:{selected}')
                if computed:
                    ask += " --swarm-passages-only"
                terminal = [str(cli), *flags[:2], "run", "--tui-backend", "avui", "--engine", "lite"]
                trace = tmp_path / "checked-quotations.terminal.log"
                down = b"\x1b[B"
                script.council_briefs.clear()
                with Peer(terminal, {**env, "TERM": "xterm-256color"}, workspace, 65, trace) as peer:
                    peer.terminal(b"Enter sends")
                    peer.send(ask.encode() + b"\r")
                    if computed:
                        peer.terminal(b"checked excerpts only")
                        peer.send(down * 12 + b"\r")
                        peer.terminal(b"full summaries")
                        peer.send(down * 12 + b"\r")
                        peer.terminal(b"checked excerpts only")
                        peer.send(down * 5 + b"\r")
                        peer.terminal(b"Grant a checked Swarm quotation")
                        assert not script.council_briefs
                        peer.send(down * 8 + b"\r")
                    else:
                        peer.terminal(b"Inspect selected findings")
                        peer.send(down * 2 + b"\r")
                    peer.terminal(f"Worker {selected}".encode())
                    peer.send(b"\r")
                    peer.terminal(b"Browse checked quotations")
                    peer.send(down * 4 + b"\r")
                    peer.terminal("default · line 1".encode())
                    peer.send(b"\r")
                    peer.terminal(b"Grant to reader")
                    peer.terminal(b", 100)")
                    if computed:
                        peer.terminal("Matched expected value · 108".encode())
                    peer.send(b"\r")
                    peer.terminal(b"Remove grant from reader")
                    peer.send(down * 2 + b"\r")
                    peer.terminal(b"current workspace")
                    peer.send(down * 4 + b"\r")
                    peer.terminal(b"quotation grants 1")
                    peer.send(down * 5 + b"\r")
                    peer.terminal(b"Start recorded vote")
                    assert not script.council_briefs
                    source.write_text("stale after the AVUI preview\n")
                    peer.send(down + b"\r")
                    peer.terminal(b"evidence changed since preview")
                    assert not script.council_briefs
                    source.write_text(content)
                    peer.send(down * 5 + b"\r")
                    peer.terminal(b"Start recorded vote")
                    peer.send(down + b"\r")
                    peer.terminal(b"Recommendation")
                    peer.send(b"/quit\r")
                    assert peer.process.wait(timeout=10) == 0
                second_send, = [brief for brief in script.council_briefs if brief["source_passages"]]
                second_withheld, = [brief for brief in script.council_briefs if not brief["source_passages"]]
                if computed:
                    [checked] = second_send["checked_findings"]
                    assert checked["finding_id"] == second_send["review_evidence"]["findings"][0]["id"]
                    assert {k: v for k, v in checked.items() if k != "finding_id"} == {
                        k: v for k, v in received["checked_findings"][0].items() if k != "finding_id"
                    }
                    for brief in (second_send, second_withheld):
                        assert {finding["summary"] for finding in brief["review_evidence"]["findings"]} == {
                            "Swarm report withheld. See granted source passages.",
                        }
                else:
                    assert second_send["checked_findings"] == received["checked_findings"]
                assert second_send["source_passages"] == received["source_passages"]
                assert "checked_findings" not in second_withheld
        else:
            assert member["state"] == "failed" and result["error"] == "required_findings_failed"
            assert finding_counts(report) == {"required": 3, "cited": 2, "verified": 1}
            assert report["findings"][0]["issue"] == value_issue
        assert not script.failures


@pytest.mark.parametrize(("recovery", "transport", "batch_reads"), [
    (None, "buffered", False), ("cut", "buffered", False), ("cut", "guarded", False), ("cut", "native", False),
    ("cut", "buffered", True), ("cut", "guarded", True), ("settled", "buffered", False),
    ("repair-cut", "native", False),
], ids=[
    "refuse-incomplete", "recover-buffered", "recover-guarded", "recover-native", "batch-buffered",
    "batch-guarded", "settled-buffered", "settled-native-repair-cut",
])
def test_operator_swarm_requires_delivered_line_coverage(tmp_path, recovery, transport, batch_reads):
    from benchmarks import replacement

    from wairu.sessions.swarm_reads import inspect_read_evidence, read_receipts
    from wairu.sessions.swarm_retry import SAVED_READ_CHECK
    from wairu.sessions.swarm_streams import OPERATOR_WORKER_STREAM

    guarded = transport == "guarded"
    native = transport == "native"
    recover = recovery is not None
    initial_cut = recovery == "cut"
    repair_cut = recovery == "repair-cut"

    workspace = tmp_path / "work"
    workspace.mkdir()
    adjacent = "Unrequested line with a private marker"
    content = f"first long evidence line\r\n{adjacent}\n"
    (workspace / "evidence.txt").write_text(content)
    criteria = [[{"path": "evidence.txt", "start": 1, "end": 1}]]

    class Review(DirectReviews):
        continuation = None
        council = False

        def answer(self, body):
            if not self.council:
                assert body["stream"] is (transport != "buffered")
            messages = body["messages"]
            step = len(self.requests) - 1
            query = messages[-1]["content"]
            if self.council:
                brief = json.loads(query)
                ballot = {
                    "choice": "reviewed", "rationale": "Review the scope stated in the finding.",
                    "strongest_objection": "Another check could add assurance.",
                    "verification": "Inspect the exact saved passage.",
                }
                if brief["source_passages"]:
                    entry = brief["source_passages"][-1]
                    quote = "long evidence line"
                    ballot.update(rationale=quote, citations=[
                        {"field": "rationale", "entry_id": entry["entry_id"], "quote": quote},
                    ])
                return json.dumps(ballot)
            if step == 0:
                assert "Required evidence" in query and "evidence.txt:1-1" in query
                return "read-prefix", "read_file_lines", {"path": "evidence.txt", "offset": 1, "limit": 2, "max_chars": 8}
            if step == 1:
                page = json.loads(replacement.native_feedback(messages, "read-prefix")[-1][1])
                self.continuation = page["next_read"]
                assert self.continuation["offset"] == 1 and self.continuation["column_offset"] == 6
                return "Finished the review. GOAL_COMPLETE"
            if step == 2:
                assert "Required evidence is still missing" in query
                rest = {**self.continuation, "path": "evidence.txt", "max_chars": 80}
                if batch_reads:
                    assert "read_file_ranges" in query
                    return "read-rest", "read_file_ranges", {"ranges": [
                        rest, {"path": "missing.txt"}, {"path": "evidence.txt", "offset": 2, "limit": 1},
                    ]}
                return "read-rest", "read_file_lines", rest
            assert step == 3 and adjacent in replacement.native_feedback(messages, "read-rest")[-1][1]
            return "Verified the required first line. GOAL_COMPLETE"

    script = Review(False)
    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
from wairu.sessions import tool_dispatch

price = os.getenv("WAIRU_TEST_WORKER_PRICE")
if price is not None:
    tool_dispatch.estimate_usage_cost = lambda client, route, usage: float(price)

record = RecordedWorkerTurn.add
async def stop_before_more_reads(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    evidence = kwargs.get("read_evidence") or {}
    if kind != "turn.closed":
        return
    if evidence.get("verified") is False and os.getenv("WAIRU_TEST_WORKER_RESUMING") is None:
        os._exit(74)
    if evidence.get("verified") is True and os.getenv("WAIRU_TEST_WORKER_REPAIR_CUT") == "1":
        os._exit(74)

RecordedWorkerTurn.add = stop_before_more_reads
main()
"""
    manifest = tmp_path / "review.json"
    spec = {
        "description": "Cover the first line",
        "prompt_template": "Read and review {{item}}.",
        "items": ["the evidence file"],
        "model": f"deepseek:{replacement.MODEL}",
        "member_required_reads": criteria,
    }
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(script) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if native:
            env["WAIRU_TEST_WORKER_PRICE"] = "0.00002"
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write(f"\n[wairu.subagents]\nmax_iterations_per_child={2 if initial_cut else 1}\n")
            if batch_reads:
                config.write('allow_tools=["read_file_lines", "read_file_ranges"]\n[wairu.plugins.files]\nbatch_reads=true\n')
        manifest.write_text(json.dumps(spec))
        common = [*flags[:2], "swarm"]
        budget = []
        if guarded:
            code, expired, output, error = replacement.invoke(
                entry, [*flags[:2], "budget", "create", "--usd", "1", "--max-output-tokens", "320"], env, workspace, 35,
            )
            assert code == 0 and not expired, error
            budget = ["--budget", json.loads(output)["budget_id"]]
        launch = ["run", "--manifest", str(manifest), "--request-id", REQUEST_ID, *budget,
                  *(["--stream"] if native else [])]
        args = ["-B", "-c", crash, *common, *launch] if initial_cut else [*common, *launch]
        code, expired, output, error = replacement.invoke(sys.executable if initial_cut else entry, args, env, workspace, 45)
        assert code == (74 if initial_cut else 0) and not expired, (error, output, script.failures)
        assert len(script.requests) == 2
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        roster = read_swarm(journal, str(workspace), batch["id"])
        assert roster.get("worker_stream") == (OPERATOR_WORKER_STREAM if native else None)
        assert roster["members"][0]["required_reads"][0]["revision"] == script.continuation["expected_revision"]
        if recover:
            if initial_cut and not guarded:
                assert roster["members"][0]["dispatch_state"] == SAVED_READ_CHECK
            if not initial_cut:
                saved = roster["members"][0]["result"]
                assert saved["error"] == "required_read_evidence_missing" and saved["iterations"] == 1
                assert saved["read_evidence"]["ranges"][0]["missing"] == [1, 6]
            resume = [*common, "resume", batch["id"], "--generation", "1", "--member", "1"]
            resume_entry = entry
            if native:
                env.update(WAIRU_TEST_WORKER_PRICE="0.00003", WAIRU_TEST_WORKER_RESUMING="1")
                resume = ["-B", "-c", crash, *resume]
                resume_entry = sys.executable
            if repair_cut:
                env["WAIRU_TEST_WORKER_REPAIR_CUT"] = "1"
            code, expired, output, error = replacement.invoke(
                resume_entry, resume, env, workspace, 45,
            )
            assert code == (74 if repair_cut else 0) and not expired, (error, output, script.failures)
            assert len(script.requests) == 4
            if repair_cut:
                code, expired, output, error = replacement.invoke(
                    entry, [*common, "resume", batch["id"], "--generation", "2", "--member", "1"],
                    env, workspace, 45,
                )
                assert code == 0 and not expired, (error, output, script.failures)
                assert len(script.requests) == 4
        [member] = json.loads(output)["members"]
        if native and not repair_cut:
            from wairu.sessions.swarm_usage import read_swarm_usage

            lifetime = member["result"]["usage"]
            assert lifetime["priced_calls"] == lifetime["metered_calls"] == 4
            assert lifetime["estimated_cost_usd"] == pytest.approx(0.00010)
            by_generation = read_swarm_usage(journal, str(workspace), batch["id"], details=True)
            assert [row["priced_calls"] for row in by_generation["members"]] == [2, 2]
            assert [row["estimated_cost_usd"] for row in by_generation["members"]] == pytest.approx([0.00004, 0.00006])
            assert by_generation["estimated_cost_usd"] == pytest.approx(lifetime["estimated_cost_usd"])
        evidence = member["result"]["read_evidence"]
        assert evidence["verified"] is recover
        receipts = read_receipts(journal, str(workspace), batch["id"], member=1)
        assert all(row["confirmation"] is not None for row in receipts)
        if batch_reads:
            first, rest, extra = receipts
            assert "range_index" not in first and (rest["range_index"], extra["range_index"]) == (0, 2)
            assert rest["id"] != extra["id"] and rest["feedback"] == extra["feedback"]
            assert rest["confirmation"] == extra["confirmation"]
            report = inspect_read_evidence(journal, str(workspace), batch["id"], extra["id"])
            assert report["status"] == "verified" and report["lines"] == [f"2|{adjacent}"]
        required_receipts = [row["id"] for row in (receipts[:-1] if batch_reads else receipts)]
        assert evidence["ranges"][0]["receipts"] == required_receipts
        if recover:
            assert member["state"] == "completed" and member["result"]["iterations"] == 2
        else:
            assert member["state"] == "failed" and member["result"]["error"] == "required_read_evidence_missing"
            assert evidence["ranges"][0]["missing"] == [1, 6]
        (workspace / "evidence.txt").write_text("later, unrelated revision\n")
        code, expired, output, error = replacement.invoke(entry, [*common, *launch], env, workspace, 30)
        assert code == 0 and not expired, error
        replay = json.loads(output)
        assert replay["submission_reused"] and replay["members"][0]["result"]["read_evidence"] == evidence
        assert len(script.requests) == (4 if recover else 2) and not script.failures

        if recover and transport == "buffered":
            pytest.importorskip("semantiscan.indexing.passages")
            (workspace / "evidence.txt").write_text(content)
            assert [row["confirmation"]["confirmed_generation"] for row in receipts] == ([1, 2, 2] if batch_reads else [1, 2])
            selected_reads = read_receipts(journal, str(workspace), batch["id"], member=1, confirmed_for=2)
            assert selected_reads == receipts[1:]
            selected_reads = read_receipts(
                journal, str(workspace), batch["id"], member=1, confirmed_for=2,
                required_ids=evidence["ranges"][0]["receipts"],
            )
            assert selected_reads == receipts
            script.council = True
            finding = f"{batch['id']}:1@2"
            args = [
                *flags[:2], "council", "run", "--question", "Did the worker inspect the required source?",
                "--option", "reviewed", "--option", "needs-read", "--blind-swarm", "--finding", finding,
                "--seat", f"reader=deepseek:{replacement.MODEL}", "--seat", "skeptic=deepseek:deepseek-v4-pro",
                "--source-workspace", "--cite-required-reads", f"reader={finding}",
            ]
            bad_receipt = [*args[:-1], args[-1] + "#1"]
            code, expired, _, error = replacement.invoke(entry, bad_receipt, env, workspace, 35)
            assert code == 2 and not expired and b"exact saved findings" in error
            code, expired, output, error = replacement.invoke(
                entry, [*args, "--preview-roster"], env, workspace, 35,
            )
            assert code == 0 and not expired, error
            preview = json.loads(output)["evidence_preview"]
            selected = preview["sources"]["seats"]["reader"]
            assert len(selected) == 2 and preview["sources"]["seats"]["skeptic"] == []
            origin = preview["swarm"]["members"][0]
            assert origin["required_read_receipts"] == required_receipts
            [clipped] = preview["sources"]["worker_reads"]["reader"][selected[1]]
            assert clipped["id"] == receipts[1]["id"] and clipped["excerpt"] == [1, 1]
            explicit = [*args[:-2], "--cite-read", f"reader={batch['id']}/{receipts[1]['id']}"]
            code, expired, output, error = replacement.invoke(
                entry, [*explicit, "--preview-roster"], env, workspace, 35,
            )
            assert code == 0 and not expired, error
            full = json.loads(output)["evidence_preview"]["sources"]
            [full_key] = full["seats"]["reader"]
            assert full["entries"][full_key]["end"] > preview["sources"]["entries"][selected[1]]["end"]
            (workspace / "evidence.txt").write_text("new revision with the same number of lines\nsecond line\n")
            reviewed = [*args, "--expect-evidence", preview["sha256"]]
            code, expired, _, error = replacement.invoke(entry, reviewed, env, workspace, 35)
            assert code == 2 and not expired and b"differs from the worker read" in error
            assert len(script.requests) == 4
            (workspace / "evidence.txt").write_text(content)
            code, expired, output, error = replacement.invoke(entry, reviewed, env, workspace, 35)
            assert code == 0 and not expired, (error, output, script.failures)
            memo = json.loads(output)
            assert len(script.requests) == 6 and memo["blind_swarm"]["members"][0] == origin
            for row in script.requests[4:]:
                body = row["body"]
                raw = body["messages"][-1]["content"]
                brief = json.loads(raw)
                assert adjacent not in raw
                assert batch["id"] not in raw and all(r["id"] not in raw for r in receipts)
                if body["model"] == replacement.MODEL:
                    assert brief["finding_sources"] == {origin["finding_id"]: sorted(selected)}
                    assert [entry["text"] for entry in brief["source_passages"]] == [
                        "first ", "long evidence line\r\n",
                    ]
                else:
                    assert brief["source_passages"] == [] and "finding_sources" not in brief
            code, expired, output, error = replacement.invoke(entry, [
                *flags[:2], "council", "inspect", memo["council_id"], "--recorded",
                "--allow-source", "evidence.txt", "--json",
            ], env, workspace, 35)
            assert code == 0 and not expired, error
            [claim] = [row for row in json.loads(output)["rows"] if "quote" in row]
            assert claim["worker_reads"] == [clipped] and claim["blind_findings"] == [origin["finding_id"]]
            from wairu.sessions import council_sources

            with pytest.MonkeyPatch.context() as patch:
                patch.chdir(workspace)
                patch.setattr(council_sources, "default_journal", lambda: journal)
                report = council_sources.inspect_claim_worker_read(claim, clipped)
                assert report["status"] == "verified" and report["lines"] == ["1|long evidence line"]
                assert report["excerpt"] == [1, 1]
                with journal.transaction(write=True) as db:
                    db.execute("DELETE FROM swarm_read_feedback WHERE id=?", (clipped["id"],))
                report = council_sources.inspect_claim_worker_read(claim, clipped)
                assert report["status"] == "verified_sealed_passage" and report["lines"] == ["1|long evidence line"]


@pytest.mark.parametrize("guarded", [False, True], ids=["buffered", "guarded"])
@pytest.mark.parametrize(("unit", "low", "high"), [("tokens", 1500, 90000), ("bytes", 6000, 360000)],
                         ids=["tokens", "bytes"])
def test_worker_rolling_compaction_recovers_the_published_cut(tmp_path, guarded, unit, low, high):
    from benchmarks import replacement

    from wairu.plugins.text_edits import file_revision
    from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT
    from wairu.sessions.swarm_timeline import read_swarm_tool_receipt

    workspace = tmp_path / "work"
    workspace.mkdir()
    old_line = "earlier large evidence " * 650
    (workspace / "old.txt").write_text(old_line + "\n")
    (workspace / "current.txt").write_text("current evidence\n")
    task = "Inspect both evidence files."
    follow_task = "Check the source again using fresh line reads."
    read_again = {"path": str(workspace / "old.txt"), "offset": 1, "limit": 1, "column_offset": 0,
                  "max_chars": len(old_line) + 2, "expected_revision": file_revision(workspace / "old.txt")}

    class Review(DirectReviews):
        following = False

        def answer(self, body):
            messages = body["messages"]
            if self.following:
                return self.answer_follow(messages)
            assert sum(row["content"] == f"Task: {task}" for row in messages if row["role"] == "user") == 1
            if feedback := replacement.native_feedback(messages, "current-read"):
                assert json.loads(feedback[-1][1])["lines"] == ["1|current evidence"]
                assert not replacement.native_feedback(messages, "old-read")
                self.handoff, = [row["content"] for row in messages if row["role"] == "assistant"
                                 and (row["content"] or "").startswith("Handoff from settled conversation history")]
                assert old_line not in self.handoff and '"result_for":"old-read"' in self.handoff
                excerpts = [json.loads(line) for line in self.handoff.splitlines() if line.startswith("{")]
                [quote] = [record for record in excerpts if record.get("result_for") == "old-read"]
                assert quote["read_again"] == read_again and "next_read" not in quote
                return "Verified the two evidence files. GOAL_COMPLETE"
            if feedback := replacement.native_feedback(messages, "old-read"):
                assert json.loads(feedback[-1][1])["lines"] == ["1|" + old_line]
                return "current-read", "read_file_lines", {"path": "current.txt", "limit": 1}
            return "old-read", "read_file_lines", {"path": "old.txt", "limit": 1}

        def answer_follow(self, messages):
            handoff, = [row["content"] for row in messages if row["role"] == "assistant"
                        and (row["content"] or "").startswith("Handoff from settled conversation history")]
            if feedback := replacement.native_feedback(messages, "follow-current"):
                assert json.loads(feedback[-1][1])["lines"] == ["1|current evidence"]
                assert not replacement.native_feedback(messages, "follow-large")
                assert handoff.startswith(self.original_handoff + "\n\n")
                assert '"result_for":"follow-large"' in handoff
                excerpts = [json.loads(line) for line in handoff.splitlines() if line.startswith("{")]
                [quote] = [record for record in excerpts if record.get("result_for") == "follow-large"]
                assert quote["read_again"] == read_again
                assert "Original worker assignment:\n" in messages[-1]["content"]
                assert follow_task in messages[-1]["content"]
                return "Verified the sources again. GOAL_COMPLETE"
            if feedback := replacement.native_feedback(messages, "follow-large"):
                assert json.loads(feedback[-1][1])["lines"] == ["1|" + old_line]
                return "follow-current", "read_file_lines", {"path": "current.txt", "limit": 1}
            assert not replacement.native_feedback(messages, "old-read") and follow_task in messages[-1]["content"]
            self.original_handoff = handoff
            return "follow-large", "read_file_lines", {"path": "old.txt", "limit": 1}

    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_after_cut(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == WORKER_COMPACTION_EVENT:
        os._exit(74)

RecordedWorkerTurn.add = stop_after_cut
main()
"""
    script = Review(False)
    with replacement.serve(script) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        original = profile.read_text() + '\n[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=2\n'
        profile.write_text(original + f"rolling_threshold_{unit}={low}\n")
        common = [*flags[:2], "swarm"]
        entry = Path(sys.executable).with_name("wairu")
        budget = []
        if guarded:
            code, expired, output, error = replacement.invoke(
                entry, [*flags[:2], "budget", "create", "--usd", "1", "--max-output-tokens", "320"], env, workspace, 35,
            )
            assert code == 0 and not expired, error
            budget = ["--budget", json.loads(output)["budget_id"]]
        launched = replacement.invoke(
            sys.executable, ["-B", "-c", crash, *common, "run", "--task", task, "--model", f"deepseek:{replacement.MODEL}",
                             *budget],
            env, workspace, 40,
        )
        assert launched[0] == 74 and not launched[1], (launched[3], script.failures)
        assert len(script.requests) == 2
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        [turn] = journal.streams(str(workspace), "swarm-turn")
        [cut] = [row for row in journal.replay(str(workspace), "swarm-turn", turn["id"])
                 if row["kind"] == WORKER_COMPACTION_EVENT]
        assert cut["body"]["step"] == 2 and not cut["body"]["retain_assignment"]
        profile.write_text(original + f"rolling_threshold_{unit}={high}\n")
        trace_dir = tmp_path / "worker-traces"
        command = ["resume", batch["id"], "--generation", "1", "--member", "1", "--trace-dir", str(trace_dir)]
        code, expired, output, error = replacement.invoke(entry, [*common, *command], env, workspace, 40)
        assert code == 0 and not expired, (error, script.failures)
        resumed = json.loads(output)
        assert resumed["state"] == "completed" and len(script.requests) == 3
        assert script.handoff == cut["body"]["text"] and not script.failures
        assert cut["body"][f"after_{unit}"] < cut["body"][f"watermark_{unit}"] < cut["body"][f"before_{unit}"]
        rows = list(journal.replay(str(workspace), "swarm-turn", turn["id"]))
        assert [row["seq"] for row in rows if row["kind"] == WORKER_COMPACTION_EVENT] == [cut["seq"]]
        assert [row["body"]["pressure_sequence"] for row in rows if row["kind"] == "attempt.started"][-1] == cut["seq"]
        old_result = next(row for row in rows if row["kind"] == "tool.result")
        coordinate = (journal, str(workspace), batch["id"], turn["id"], old_result["seq"])
        original_read = read_swarm_tool_receipt(*coordinate, output=True, limit=12_000)
        assert original_read["tool"] == "read_file_lines"
        page = original_read["output"]
        rest = read_swarm_tool_receipt(*coordinate, output=True, offset=page["next_offset"])["output"]
        assert json.loads(page["text"] + rest["text"])["result"]["lines"] == ["1|" + old_line]
        code, expired, output, error = replacement.invoke(entry, [*common, "timeline", batch["id"]], env, workspace, 40)
        assert code == 0 and not expired, error
        timeline = json.loads(output)["worker_events"]
        [projected] = [row for row in timeline if row["kind"] == WORKER_COMPACTION_EVENT]
        assert projected["sequence"] == cut["seq"] and projected[f"after_{unit}"] == cut["body"][f"after_{unit}"]
        assert script.handoff not in output.decode()
        script.following = True
        profile.write_text(original + f"threshold=0.001\nrolling_threshold_{unit}={low}\n")
        follow = ["follow", resumed["members"][0]["agent_id"], follow_task]
        code, expired, output, error = replacement.invoke(entry, [*common, *follow], env, workspace, 40)
        assert code == 0 and not expired, (error, script.failures)
        followed = json.loads(output)
        assert followed["state"] == "completed" and len(script.requests) == 6 and not script.failures
        code, expired, output, error = replacement.invoke(
            entry, [*common, "compare", followed["batch_id"], "1", "previous", "--metrics", "--json"], env, workspace, 40,
        )
        assert code == 0 and not expired, error
        metrics = json.loads(output)
        assert metrics["same_assignment"] is False and len(script.requests) == 6
        left, right = metrics["left"], metrics["right"]
        assert left["host_requests"] == 3 and right["host_requests"] == 1
        assert right["worker"]["batch"] == batch["id"] and right["worker"]["generation"] == 2 and right["origin"] == 1
        assert all(row["provider_usage"]["prompt_tokens"] == 20 for side in (left, right) for row in side["requests"])
        selected_cut = right["requests"][0]["rolling_cut"]
        assert selected_cut["sequence"] == cut["seq"]
        assert selected_cut[f"after_{unit}"] == cut["body"][f"after_{unit}"]
        assert metrics["deltas"]["provider_input_tokens"] == -40
        assert metrics["deltas"]["peak_provider_input_tokens"] == 0
        for side in (left, right):
            wire = [row["request_bytes"] for row in side["requests"] if row["request_bytes"] is not None]
            sample = side["measurements"]["peak_request_bytes"]
            assert sample == {"value": max(wire) if wire else None, "measured": len(wire), "possible": side["host_requests"]}


@pytest.mark.parametrize("mode", [
    "auto", "tight_window", "safety_margin", "disabled", "failed_comparison", "timed_out", "worktree_default",
    "worktree_claimed",
])
def test_swarm_provider_rolling_tokenizer_measures_and_replays_a_cut(tmp_path, mode):
    from benchmarks import replacement as fixture

    from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT, WORKER_TOKENIZER_FALLBACK_EVENT

    pytest.importorskip("openai")
    workspace = tmp_path / "work"
    workspace.mkdir()
    earlier = "earlier large evidence " * 650
    (workspace / "old.txt").write_text(earlier + "\n")
    (workspace / "current.txt").write_text("current evidence\n")
    managed = mode in {"worktree_default", "worktree_claimed"}
    claimed = mode == "worktree_claimed"
    if managed:
        fixture.git(workspace, "init", "-q", "-b", "main")
        fixture.git(workspace, "config", "user.name", "fixture")
        fixture.git(workspace, "config", "user.email", "fixture@example.invalid")
        fixture.git(workspace, "add", ".")
        fixture.git(workspace, "commit", "-qm", "base")
    scripted = DirectReviews(False)
    tokenizer_requests = []
    tokenizer_counts = []
    release_tokenizer = threading.Event()
    tight = mode in {"tight_window", "safety_margin"}
    expect_cut = mode == "auto" or tight or managed
    prompt_limit = 8192 - 1024 - (512 if mode == "safety_margin" else 0)

    def answer(body):
        messages = body["messages"]
        if feedback := fixture.native_feedback(messages, "current-read"):
            assert json.loads(feedback[-1][1])["lines"] == ["1|current evidence"]
            old_feedback = fixture.native_feedback(messages, "old-read")
            if expect_cut:
                assert not old_feedback
                assert any("Handoff from settled conversation history" in (row.get("content") or "") for row in messages)
            else:
                assert json.loads(old_feedback[-1][1])["lines"] == ["1|" + earlier]
            return "Verified the two evidence files. GOAL_COMPLETE"
        if feedback := fixture.native_feedback(messages, "old-read"):
            if tight:
                assert feedback[-1][1].endswith("\n" + earlier.rstrip())
            else:
                assert json.loads(feedback[-1][1])["lines"] == ["1|" + earlier]
            return "current-read", "read_file_lines", {"path": "current.txt", "limit": 1}
        if tight:
            return "old-read", "read_file", {"path": "old.txt"}
        return "old-read", "read_file_lines", {"path": "old.txt", "limit": 1}

    def tokenize(body):
        messages = body["messages"]
        current = fixture.native_feedback(messages, "current-read")
        assert current and json.loads(current[-1][1])["lines"] == ["1|current evidence"]
        assert any(tool["function"]["name"] == "read_file_lines" for tool in body["tools"])
        tokenizer_requests.append(body)
        full = bool(fixture.native_feedback(messages, "old-read"))
        if not full and mode == "timed_out":
            release_tokenizer.wait(20)
        if not full and mode == "failed_comparison":
            return fixture.HttpFailure(503, {"message": "fixture tokenizer unavailable"})
        count = 8000 if full else 2500
        if not full and tight:
            handoff, = [row["content"] for row in messages
                        if (row.get("content") or "").startswith("Handoff from settled conversation history")]
            [old_result] = [row for line in handoff.splitlines() if line.startswith("{")
                            and (row := json.loads(line)).get("result_for") == "old-read"]
            excerpt = len(old_result.get("head", "")) + len(old_result.get("tail", ""))
            count = 7500 if excerpt > 24 else 7300 if excerpt else prompt_limit
        tokenizer_counts.append(count)
        return {"count": count, "max_model_len": 8192}

    scripted.answer = answer
    stop_after_cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop(self, kind, *args, **body):
    await record(self, kind, *args, **body)
    if kind == EVENT and (AT_STEP is None or body.get("step") == AT_STEP):
        os._exit(74)

RecordedWorkerTurn.add = stop
main()
"""
    with fixture.serve(scripted, tokenize=tokenize) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        adapter = json.dumps(True if managed else False if mode == "disabled" else "auto")
        output = "" if mode == "safety_margin" else 'max_output_tokens=1024\n'
        context = ('\n[context_management]\nreserved_response_tokens=1024\nsafety_margin_tokens=512\n'
                   if mode == "safety_margin" else "")
        timeout = 'rolling_tokenizer_timeout_ms=1500\n' if mode == "timed_out" else ""
        compaction = ('[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=2\n'
                      'rolling_threshold_tokens=16000\nrolling_tokenizer="provider"\n')
        profile.write_text(profile.read_text().replace(
            "providers.deepseek", "providers.vllm",
        ).replace(
            'default_provider="deepseek"', 'default_provider="vllm"',
        ).replace(
            'thinking="disabled"',
            f'transport="httpx"\nfallback_context_length=32768\nrendered_chat_tokenizer={adapter}',
        ) + output + ('' if managed else compaction) + timeout + context)
        common = [*flags[:2], "swarm"]
        entry = Path(sys.executable).with_name("wairu")
        worktree = []
        if managed:
            code, expired, out, err = fixture.invoke(
                entry, [*flags[:2], "worktree", "create", str(tmp_path / "writer"),
                        "--target", "main", "--owns", "old.txt"], env, workspace, 45,
            )
            assert code == 0 and not expired, (out, err)
            worktree = ["--worktree", f"1={json.loads(out)['assignment']}"]
        stop_at = WORKER_TOKENIZER_FALLBACK_EVENT if mode == "timed_out" else WORKER_COMPACTION_EVENT if expect_cut else None
        if claimed:
            stop_at = "attempt.started"
        stop_step = 2 if claimed else None
        launcher = [sys.executable, "-B", "-c", f"EVENT = {stop_at!r}\nAT_STEP = {stop_step!r}\n{stop_after_cut}"] if stop_at else [entry]
        args = [*common, "run", "--task", "Inspect both evidence files.", "--model", f"vllm:{fixture.MODEL}", *worktree]
        code, expired, out, err = fixture.invoke(launcher[0], [*launcher[1:], *args], env, workspace, 45)
        assert not expired and code == (74 if stop_at else 0), (out, err, scripted.failures)
        saved = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = saved.streams(str(workspace), "swarm")
        [turn] = saved.streams(str(workspace), "swarm-turn")

        def events():
            return list(saved.replay(str(workspace), "swarm-turn", turn["id"]))

        if mode == "timed_out":
            try:
                assert len(scripted.requests) == 2 and len(tokenizer_requests) == 2
                opening = next(row["body"] for row in events() if row["kind"] == "turn.opened")
                assert opening["compaction"]["rolling_tokenizer_timeout_ms"] == 1500
                profile.write_text(profile.read_text().replace("timeout_ms=1500", "timeout_ms=60000"))
                resume = [*common, "resume", batch["id"], "--generation", "1", "--member", "1"]
                code, expired, out, err = fixture.invoke(entry, resume, env, workspace, 45)
                assert code == 0 and not expired and not scripted.failures, (out, err, scripted.failures)
                assert len(tokenizer_requests) == 2
            finally:
                release_tokenizer.set()

        if not expect_cut:
            assert json.loads(out)["state"] == "completed"
            assert len(scripted.requests) == 3 and not scripted.failures
            assert len(tokenizer_requests) == (0 if mode == "disabled" else 2)
            assert not any(row["kind"] == WORKER_COMPACTION_EVENT for row in events())
            [fallback] = [row for row in events() if row["kind"] == WORKER_TOKENIZER_FALLBACK_EVENT]
            reason = {"disabled": "unavailable", "failed_comparison": "provider_error", "timed_out": "timed_out"}[mode]
            assert fallback["body"] == {"step": 2, "reason": reason}
            if mode == "timed_out":
                code, expired, out, err = fixture.invoke(entry, [*common, "timeline", batch["id"]], env, workspace, 30)
                assert code == 0 and not expired, err
                [projected] = [row for row in json.loads(out)["worker_events"] if row["kind"] == WORKER_TOKENIZER_FALLBACK_EVENT]
                assert projected["reason"] == reason and projected["step"] == 2
            return

        assert len(scripted.requests) == 2
        probes_at_cut = len(tokenizer_requests)
        expected_count = prompt_limit if tight else 2500
        if tight:
            assert tokenizer_counts == [8000, 7500, 7300, prompt_limit]
        else:
            assert probes_at_cut == 2
        [cut] = [row for row in events() if row["kind"] == WORKER_COMPACTION_EVENT]
        assert cut["body"]["tokenizer_window"] == 8192
        assert cut["body"]["watermark_tokens"] == prompt_limit
        assert cut["body"]["before_tokens"] == 8000 and cut["body"]["after_tokens"] == expected_count
        if managed:
            opening = next(row["body"] for row in events() if row["kind"] == "turn.opened")
            assert opening["compaction"]["rolling_tokenizer"] == "provider"
            assert opening["compaction"]["rolling_threshold_tokens"] > cut["body"]["tokenizer_window"]
            code, expired, out, err = fixture.invoke(entry, [*common, "recovery", batch["id"]], env, workspace, 45)
            assert code == 0 and not expired, err.decode()
            [member] = json.loads(out)["workers"]
            assert member["retry_unknown"] is claimed
            if not claimed:
                assert "saved its compacted context" in member["reason"]
            else:
                assert events()[-1]["kind"] == "attempt.started"
        if mode == "safety_margin":
            opening = next(row["body"] for row in events() if row["kind"] == "turn.opened")
            assert opening["compaction"]["context_reserves"] == {
                "reserved_response_tokens": 1024, "safety_margin_tokens": 512,
            }
            assert "response_token_reserve" not in opening
            profile.write_text(profile.read_text().replace(
                "reserved_response_tokens=1024", "reserved_response_tokens=20000",
            ).replace("safety_margin_tokens=512", "safety_margin_tokens=32000"))
        resume = [*common, "resume", batch["id"], "--generation", "1", "--member", "1"]
        if claimed:
            resume += ["--retry-unknown"]
        code, expired, out, err = fixture.invoke(entry, resume, env, workspace, 45)
        assert code == 0 and not expired and not scripted.failures, (err.decode(), scripted.failures)
        assert json.loads(out)["state"] == "completed"
        assert len(scripted.requests) == 3 and len(tokenizer_requests) == probes_at_cut
        final_request = scripted.requests[-1]["body"]
        assert tokenizer_requests[-1]["messages"] == final_request["messages"]
        assert tokenizer_requests[-1]["tools"] == final_request["tools"]
        assert [row["seq"] for row in events() if row["kind"] == WORKER_COMPACTION_EVENT] == [cut["seq"]]
        assert [row["body"]["pressure_sequence"] for row in events() if row["kind"] == "attempt.started"][-1] == cut["seq"]


@pytest.mark.parametrize(("managed", "guarded", "protected", "batch_read", "successive"), [
    (False, False, False, False, None), (True, False, False, False, None), (False, True, False, False, None),
    (False, False, True, False, None), (False, False, False, True, None), (True, False, False, True, None),
    (False, False, False, True, "current"), (False, False, False, True, "legacy"),
    (False, False, False, "indexed", None), (False, False, False, "mixed", None), (False, False, False, True, "quoted"),
    (False, False, False, "address-repair", None),
], ids=["reviewer", "worktree", "guarded", "required-excerpt", "reviewer-batch", "worktree-batch", "successive-batches",
        "legacy-successive-batches", "indexed-batch", "mixed-batch", "quote-after-resume", "address-repair"])
def test_worker_reopens_exact_numbered_lines_after_cut_and_source_edit(tmp_path, managed, guarded, protected, batch_read, successive):
    from benchmarks import replacement

    from wairu.plugins.text_edits import file_revision

    workspace = tmp_path / "work"
    workspace.mkdir()
    old = workspace / "archive.txt"
    old.write_text("background line\n" * 70 + "original answer 42\n" + "other background\n" * 70)
    revision = file_revision(old)
    (workspace / "current.txt").write_text("current evidence\n")
    extra = workspace / "extra.txt"
    mixed = batch_read == "mixed"
    address_repair = batch_read == "address-repair"
    indexed = batch_read in ("indexed", "mixed", "address-repair")
    companion_index = 3 if mixed else 2
    if batch_read:
        extra.write_text("companion answer 17\n")
    later = workspace / "later.txt"
    if successive:
        later.write_text("later background\n" * 70 + "second answer 81\n" + "other background\n" * 70)
    reuse_pages = successive == "quoted"
    if reuse_pages:
        (workspace / "pressure.txt").write_text("Additional context for the final read.\n" * 125)
    if managed:
        for args in (("init", "-b", "fixture-base"), ("add", "."), ("-c", "user.name=Test", "-c",
                     "user.email=test@example.invalid", "commit", "-m", "Seed sources")):
            subprocess.run(["git", *args], cwd=workspace, check=True, capture_output=True)

    class Review(DirectReviews):
        awaiting_continuation = False
        address_retried = False
        archive_bytes = b""
        later_bytes = b""

        def reopen_successive(self, messages):
            feedback = replacement.native_feedback
            if opened := feedback(messages, "opened-second"):
                page = json.loads(opened[-1][1])
                assert page["data"].startswith("second answer 81")
                assert page["data"].encode() == self.later_bytes[page["start"]:page["end"]]
                return "Reopened both batches from their original results. GOAL_COMPLETE"
            if reuse_pages and feedback(messages, "pressure"):
                return "after-pressure", "read_file_lines", {"path": "current.txt", "limit": 1}
            if reuse_pages and feedback(messages, "after-pressure"):
                rows = [json.loads(line) for message in messages if message["role"] == "assistant"
                        for line in (message["content"] or "").splitlines() if line.startswith("{")]
                [quoted] = [row for row in rows if row.get("result_for") == "opened-first"]
                assert quoted["text"] == self.archived_first
                guidance = "\n".join(message["content"] or "" for message in messages if message["role"] == "user")
                [cue] = [row for line in guidance.splitlines() if line.startswith('{"ref":')
                         and (row := json.loads(line))["ref"] == self.first_ref]
                assert cue["quoted_page"] == quoted["source"]
                [other_ref] = [row["saved_text"] for row in rows if row.get("result_for") == "later"]
                return "opened-second", "read_saved_text", {"ref": other_ref, "match": "second answer 81", "limit": 128}
            if (opened := feedback(messages, "opened-first")) or feedback(messages, "final-read"):
                assert not feedback(messages, "archive") and not feedback(messages, "later")
                quotes = {row.get("result_for"): row["saved_text"] for message in messages
                          if message["role"] == "assistant" for line in (message["content"] or "").splitlines()
                          if line.startswith("{") and "saved_text" in (row := json.loads(line))}
                assert quotes["archive"] == self.first_ref
                if opened:
                    page = json.loads(opened[-1][1])
                    assert page["data"].startswith("original answer 42")
                    assert page["data"].encode() == self.archive_bytes[page["start"]:page["end"]]
                    if reuse_pages:
                        self.archived_first = opened[-1][1]
                        return "pressure", "read_file_lines", {"path": "pressure.txt", "limit": 125}
                    return "opened-second", "read_saved_text", {"ref": quotes["later"], "match": "second answer 81", "limit": 128}
                return "opened-first", "read_saved_text", {"ref": self.first_ref, "match": "original answer 42", "limit": 128}
            if observed := feedback(messages, "later"):
                self.later_bytes = observed[-1][1].encode()
                return "final-read", "read_file_lines", {"path": "current.txt", "limit": 1}
            if feedback(messages, "current"):
                return "later", "read_file_ranges", {"ranges": [{"path": "later.txt", "limit": 141},
                                                               {"path": "current.txt", "limit": 1}]}

        def answer(self, body):
            messages = body["messages"]
            if successive and (answer := self.reopen_successive(messages)):
                return answer
            tools = {item["function"]["name"]: item["function"]["parameters"] for item in body["tools"]}
            assert "line" in tools["read_saved_text"]["properties"]
            if indexed:
                assert "batch_index" in tools["read_saved_text"]["properties"]
            if protected and self.awaiting_continuation:
                text = "\n".join(message["content"] or "" for message in messages if message["role"] == "assistant")
                assert '"required_read_excerpts"' in text and '"71|original answer 42"' in text
                assert "changed answer 99" not in text
                return "Verified the required line in the next iteration. GOAL_COMPLETE"
            if not self.address_retried and (rejected := replacement.native_feedback(messages, "invalid-address")):
                assert json.loads(rejected[-1][1]) == {
                    "error": "Retry with the same ref, batch_index and match. Omit offset for numbered rows.",
                    "error_code": "invalid_args",
                }
                self.address_retried = True
                return "opened-archive", "read_saved_text", {
                    "ref": self.saved_ref, "batch_index": 1, "match": "ORIGINAL ANSWER", "limit": 27,
                }
            if feedback := replacement.native_feedback(messages, "opened-archive"):
                page = json.loads(feedback[-1][1])
                if indexed:
                    assert page["lines"] == ["71|original answer 42"] and page["batch_index"] == 1
                    assert page["revision"] == revision and "changed answer" not in feedback[-1][1]
                    if companion := replacement.native_feedback(messages, "opened-companion"):
                        companion_page = json.loads(companion[-1][1])
                        if mixed:
                            assert companion_page["data"] == "1|companion answer 17\n"
                            assert companion_page["scope"] == "historical numbered range bytes"
                        else:
                            assert companion_page["lines"] == ["1|companion answer 17"]
                        assert companion_page["batch_index"] == companion_index
                        assert companion_page["ref"] == page["ref"]
                        return "Reopened both archived ranges. GOAL_COMPLETE"
                    coordinate = {"batch_byte_offset": 0} if mixed else {"line": 1}
                    return "opened-companion", "read_saved_text", {"ref": page["ref"], "batch_index": companion_index,
                                                                    **coordinate}
                if batch_read:
                    assert page["data"].startswith("original answer 42") and "changed answer" not in feedback[-1][1]
                    assert page["data"].encode() == self.archive_bytes[page["start"]:page["end"]]
                    batch = json.loads(self.archive_bytes)["results"]
                    assert page["match_source"] == {
                        "batch_index": 1, "path": batch[0]["path"], "revision": revision, "line": 71,
                    }
                    if companion := replacement.native_feedback(messages, "opened-companion"):
                        companion_page = json.loads(companion[-1][1])
                        assert companion_page["data"].startswith("companion answer 17")
                        assert companion_page["ref"] == page["ref"] and "changed companion" not in companion[-1][1]
                        assert companion_page["data"].encode() == self.archive_bytes[companion_page["start"]:companion_page["end"]]
                        assert companion_page["match_source"] == {
                            "batch_index": 2, "path": batch[1]["path"], "revision": batch[1]["revision"], "line": 1,
                        }
                        return "Reopened both archived ranges. GOAL_COMPLETE"
                    return "opened-companion", "read_saved_text", {"ref": page["ref"], "match": "companion answer 17", "limit": 128}
                assert page["lines"] == ["71|original answer 42"]
                assert page["first_line"] == page["last_line"] == 71
                assert page["revision"] == revision and "changed answer" not in feedback[-1][1]
                return "Reopened original line 71. GOAL_COMPLETE"
            if feedback := replacement.native_feedback(messages, "current"):
                assert json.loads(feedback[-1][1])["lines"] == ["1|current evidence"]
                assert not replacement.native_feedback(messages, "archive")
                [archive] = [quote for message in messages if message["role"] == "assistant"
                             for line in (message["content"] or "").splitlines() if line.startswith("{")
                             and (quote := json.loads(line)).get("result_for") == "archive"]
                if batch_read:
                    [cue] = [json.loads(line) for line in messages[-1]["content"].splitlines() if line.startswith('{"ref":')]
                    assert cue["ref"] == archive["saved_text"] and cue["from"] == "read_file_ranges"
                    assert cue["ranges"] == [{"batch_index": 1, "path": "archive.txt", "lines": [1, 141]},
                                             {"batch_index": companion_index, "path": "extra.txt", "lines": [1, 1]}]
                if protected:
                    [excerpt] = archive["required_read_excerpts"]
                    assert excerpt["lines"] == ["71|original answer 42"]
                    assert excerpt["start"] == [71, 0] and excerpt["end"] == [72, 0]
                    assert excerpt["revision"] == revision
                    self.awaiting_continuation = True
                    return "The required line survived the cut. Continue to verify the saved evidence."
                if indexed:
                    self.saved_ref = archive["saved_text"]
                    selection = {"ref": self.saved_ref, "batch_index": 1, "match": "ORIGINAL ANSWER", "limit": 27}
                    if address_repair:
                        return "invalid-address", "read_saved_text", {**selection, "offset": 1926}
                    return "opened-archive", "read_saved_text", selection
                match = "original answer 42" if batch_read else "ORIGINAL ANSWER"
                return "opened-archive", "read_saved_text", {"ref": archive["saved_text"], "match": match, "limit": 128 if batch_read else 27}
            if feedback := replacement.native_feedback(messages, "archive"):
                if batch_read:
                    self.archive_bytes = feedback[-1][1].encode()
                if mixed:
                    first, missing, companion = json.loads(self.archive_bytes)["results"]
                    assert first["lines"][70] == "71|original answer 42" and "error" in missing
                    assert companion["lines"] == ["1|companion answer 17"]
                return "current", "read_file_lines", {"path": "current.txt", "limit": 1}
            if batch_read:
                assert "read_file_ranges" in tools
                ranges = [
                    {"path": "archive.txt", "limit": 141}, {"path": "extra.txt", "limit": 1},
                ]
                if mixed:
                    ranges.insert(1, {"path": "missing.txt", "limit": 1})
                return "archive", "read_file_ranges", {"ranges": ranges}
            return "archive", "read_file_lines", {"path": "archive.txt", "limit": 141}

    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.headless_compaction import WORKER_COMPACTION_EVENT
from wairu.sessions.swarm_streams import RecordedWorkerTurn

if CUT_STEP == 4:
    from wairu.sessions import headless_compaction
    from wairu.sessions.coding_handoff import _handoff

    prepare = headless_compaction._prepare_cut
    async def extend_saved_prefix(session, policy, current, task, request, options, **kwargs):
        # Exercise the renderer's append path with the exact admitted earlier cut.
        if current:
            options = {**options, 'history_handoff': _handoff(current)}
        return await prepare(session, policy, current, task, request, options, **kwargs)

    headless_compaction._prepare_cut = extend_saved_prefix

record = RecordedWorkerTurn.add
async def stop_after_cut(self, kind, *args, **kwargs):
    if LEGACY_CUT and kind == WORKER_COMPACTION_EVENT and kwargs['step'] == CUT_STEP:
        # Reproduce the older writer's commit before its strict apply failed.
        earlier = set(self.rolling_cut['source_ids'])
        kwargs['saved_text_reads'] = [entry for entry in kwargs['saved_text_reads'] if entry['source'] not in earlier]
        sequence = await self.record(f'{kind}/{args[0]}', kind, kwargs, before_insert=self.worker.require_current)
        self._apply(kind, kwargs, sequence)
        raise AssertionError('Live admission accepted the intentionally incomplete roster')
    await record(self, kind, *args, **kwargs)
    if kind == WORKER_COMPACTION_EVENT and kwargs['step'] == CUT_STEP:
        os._exit(74)

RecordedWorkerTurn.add = stop_after_cut
main()
"""
    script = Review(False)
    with replacement.serve(script) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        original = profile.read_text()
        if managed or protected or batch_read:
            original += f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(tmp_path))}]\n'
        if batch_read:
            original += 'batch_reads=true\n'
            if not managed:
                original += '\n[wairu.subagents]\nallow_tools=["read_file_lines", "read_file_ranges"]\n'
                if reuse_pages:
                    original += 'max_tool_rounds_per_iteration=8\n'
        profile.write_text(original + '\n[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=1\n'
                           'rolling_threshold_bytes=1850\nrolling_reopen_text_reads=true\n'
                           + ('rolling_reopen_batch_reads=true\n' if batch_read else "")
                           + ("required_read_excerpt_bytes=1000\ncontinuation_threshold_tokens=400\n" if protected else ""))
        common = [*flags[:2], "swarm"]
        entry = Path(sys.executable).with_name("wairu")
        assignment_args = []
        if managed:
            code, expired, output, error = replacement.invoke(
                entry, [*flags[:2], "worktree", "create", str(tmp_path / "writer"), "--target", "fixture-base",
                        "--owns", "report.md"],
                env, workspace, 70,
            )
            assert code == 0 and not expired, error
            assignment_args = ["--worktree", "1=" + json.loads(output)["assignment"]]
        if guarded:
            code, expired, output, error = replacement.invoke(
                entry, [*flags[:2], "budget", "create", "--usd", "1", "--max-output-tokens", "320"], env, workspace, 70,
            )
            assert code == 0 and not expired, error
            assignment_args = ["--budget", json.loads(output)["budget_id"]]
        if protected:
            assignment_args = ["--require-workspace-read", "archive.txt:71-71"]
        launched = replacement.invoke(
            sys.executable, ["-B", "-c", crash.replace("CUT_STEP", "2").replace("LEGACY_CUT", "False"),
                             *common, "run", "--task", "Read and reopen the original answer.",
                             "--model", f"deepseek:{replacement.MODEL}", *assignment_args], env, workspace, 70,
        )
        assert launched[:2] == (74, False), (launched[3], script.failures)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [batch] = journal.streams(str(workspace), "swarm")
        [turn] = journal.streams(str(workspace), "swarm-turn")
        [cut] = [row for row in journal.replay(str(workspace), "swarm-turn", turn["id"])
                 if row["kind"] == "context.worker_compacted"]
        [source] = cut["body"]["saved_text_reads"]
        resume = [*common, "resume", batch["id"], "--generation", "1", "--member", "1", "--retry-unknown"]
        if not managed:
            old.write_text("changed answer 99\n")
            if batch_read:
                extra.write_text("changed companion 100\n")
        profile.write_text(original + (
            '\n[wairu.swarm_compaction]\nrolling_coalesce_saved_text_pages=false\n' if reuse_pages else
            '\n[wairu.swarm_compaction]\nrolling_saved_text_address_hints=false\n' if address_repair else ""
        ))
        if successive:
            script.first_ref = source["ref"]
            legacy = successive == "legacy"
            interrupted = replacement.invoke(
                sys.executable, ["-B", "-c", crash.replace("CUT_STEP", "4").replace("LEGACY_CUT", repr(legacy)), *resume],
                env, workspace, 70,
            )
            assert interrupted[:2] == (1 if legacy else 74, False), (interrupted[3], script.failures)
            assert len(script.requests) == 4
            if legacy:
                [raw_cut] = [row for row in journal.replay(str(workspace), "swarm-turn", turn["id"])
                             if row["kind"] == "context.worker_compacted" and row["body"]["step"] == 4]
                assert source not in raw_cut["body"]["saved_text_reads"]
                assert source["ref"] in raw_cut["body"]["text"]
                from wairu.sessions.swarm_timeline import format_swarm_timeline, inspect_swarm_timeline

                pending = inspect_swarm_timeline(journal, str(workspace), batch["id"])
                assert "Saved text reads restored from the prior cut · 1" in format_swarm_timeline(pending)
                assert all(row["kind"] != "attempt.started" or row["step"] < 4 for row in pending["worker_events"])
            later.write_text("changed second answer 99\n")
            resume = [*common, "resume", batch["id"], "--generation", "2", "--member", "1"]
            if not legacy:
                resume.append("--retry-unknown")
        code, expired, output, error = replacement.invoke(
            entry, resume, env, workspace, 70,
        )
        assert code == 0 and not expired and not script.failures, (error.decode(), script.failures)
        result = json.loads(output)
        expected_requests = 9 if reuse_pages else 7 if successive else 6 if address_repair else 5 if batch_read else 4
        assert result["state"] == "completed" and len(script.requests) == expected_requests
        code, expired, output, error = replacement.invoke(
            entry, [*common, "timeline", batch["id"]], env, workspace, 70,
        )
        assert code == 0 and not expired, error
        events = json.loads(output)["worker_events"]
        if protected:
            [decision] = [row for row in events if row["kind"] == "context.worker_compacted"]
            assert decision["sequence"] == cut["seq"] and decision["required_read_rows"] == 1
            [continuation] = [row for row in events if row["kind"] == "context.pressure" and row["iteration"] == 1]
            assert continuation["outcome"] == "compacted" and continuation["required_read_rows"] == 1
            assert result["members"][0]["result"]["read_evidence"]["verified"]
        elif successive:
            rows = list(journal.replay(str(workspace), "swarm-turn", turn["id"]))
            cuts = {row["body"]["step"]: row for row in rows if row["kind"] == "context.worker_compacted"}
            roster = {entry["call_id"]: entry for entry in cuts[4]["body"]["saved_text_reads"]}
            if legacy:
                assert cuts[4] == raw_cut and "archive" not in roster
                [diagnostic] = [row for row in events if row["kind"] == "context.worker_compacted"
                                and row["sequence"] == raw_cut["seq"]]
                assert diagnostic["restored_saved_text_reads"] == 1
                assert diagnostic["saved_text_read_count"] == len(roster) + 1
            else:
                assert roster["archive"] == source
            second = roster["later"]
            links = [row["saved_text_page"] for row in events if "saved_text_page" in row]
            assert [link["source_result_sequence"] for link in links] == [source["receipt"], second["receipt"]]
            rosters = {row["seq"]: list(row["body"]["saved_text_reads"]) for row in cuts.values()}
            if legacy:
                rosters[raw_cut["seq"]].insert(0, source)
            assert links[0]["context_cut_sequence"] == cuts[4]["seq"]
            for link, entry in zip(links, (source, second)):
                assert entry in rosters[link["context_cut_sequence"]]
            results = [row["body"]["result"]["tool_name"] for row in rows if row["kind"] == "tool.result"]
            assert results == ["read_file_ranges", "read_file_lines", "read_file_ranges", "read_file_lines", "read_saved_text",
                               *(["read_file_lines", "read_file_lines"] if reuse_pages else []), "read_saved_text"]
        elif batch_read:
            links = [row["saved_text_page"] for row in events if "saved_text_page" in row]
            assert len(links) == 2
            if mixed:
                first, second = links
                assert (first["batch_index"], first["first_line"], first["last_line"]) == (1, 71, 71)
                assert second["batch_index"] == companion_index and "first_line" not in second
                assert second["start"] == 0 and second["end"] == len(b"1|companion answer 17\n")
            elif indexed:
                assert [(link["batch_index"], link["first_line"], link["last_line"]) for link in links] == [
                    (1, 71, 71), (companion_index, 1, 1),
                ]
            else:
                assert links[0]["start"] < links[1]["start"]
            assert all(link["source_result_sequence"] == source["receipt"]
                       and link["context_cut_sequence"] == cut["seq"] for link in links)
            projection = cut["body"]
            assert projection["after_bytes"] < projection["before_bytes"]
            assert projection["watermark_bytes"] <= projection["before_bytes"]
            results = [row["body"]["result"]["tool_name"]
                       for row in journal.replay(str(workspace), "swarm-turn", turn["id"]) if row["kind"] == "tool.result"]
            assert results == ["read_file_ranges", "read_file_lines",
                               *(["read_saved_text"] if address_repair else []), "read_saved_text", "read_saved_text"]
            if address_repair:
                [rejected] = [row for row in events if row.get("error_code") == "invalid_args"]
                assert rejected["step"] == 2
        else:
            [link] = [row["saved_text_page"] for row in events if "saved_text_page" in row]
            assert link["first_line"] == link["last_line"] == 71
            assert link["source_result_sequence"] == source["receipt"] and link["context_cut_sequence"] == cut["seq"]


@pytest.mark.parametrize(("prior_cut", "required", "steering", "buffered", "writer"), [
    (False, False, None, False, False), (True, False, None, False, False), (False, True, None, False, False),
    (False, False, "opening", False, False), (False, False, "inherited-cut", False, False),
    (False, False, None, True, False), (True, False, None, True, True),
], ids=["first-cut", "after-rolling-cut", "required-rows", "steered-opening", "steered-inherited-cut",
        "buffered-first-cut", "verified-writer"])
def test_native_worker_reopens_sources_on_context_retry(tmp_path, prior_cut, required, steering, buffered, writer):
    from benchmarks import replacement
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_ancestry import inspect_ancestry

    workspace = tmp_path / "work"
    workspace.mkdir()
    marker = "original source answer 42"
    source = workspace / "archive.txt"
    original = "archived background\n" * 70 + marker + "\n" + "older background\n" * 70
    source.write_text(original)
    (workspace / "companion.txt").write_text("companion evidence\n")
    (workspace / "current.txt").write_text("keep this exact active feedback\n")
    task = "Keep the original batch and the latest observation."
    instruction = 'Check the "café" field against the original batch and keep the latest observation.'
    prior_requests = 2 if steering else 0
    checkout = tmp_path / "writer" if writer else workspace
    current_source, companion, verified = "different working copy\n", "different companion\n", "verified output\n"
    if writer:
        task = "Recheck the worktree evidence, then edit archive.txt to pass the requirement."
        replacement.git(workspace, "init", "-qb", "main")
        replacement.git(workspace, "add", ".")
        replacement.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid",
                        "commit", "-qm", "base")
        script_body = (
            "from pathlib import Path\n"
            f"assert Path('archive.txt').read_text() == {verified!r}\n"
            f"assert Path('companion.txt').read_text() == {companion!r}\n"
        )
        verifier = tmp_path / "verifier.toml"
        verifier.write_text('version=1\n[[checks]]\nname="proof"\ntimeout_seconds=10\n'
                            f"argv={json.dumps([sys.executable, '-B', '-c', script_body])}\n")
    if steering:
        (workspace / "previous.txt").write_text("The previous iteration's supporting evidence. " * 130 + "\n")

    def saved_quote(messages):
        for message in messages:
            if message["role"] == "assistant":
                for line in (message.get("content") or "").splitlines():
                    if line.startswith("{") and (row := json.loads(line)).get("result_for") == "archive":
                        return row
        return {}

    class Review(DirectReviews):
        def answer(self, body):
            step = len(self.requests) - 1 - prior_requests
            messages = body["messages"]
            assert body.get("stream", False) is (not buffered)
            if step == -2:
                return "previous", "read_file_lines", {"path": "previous.txt", "limit": 1}
            if step == -1:
                assert replacement.native_feedback(messages, "previous")

                def finish_after_steering():
                    self.held.set()
                    if not self.release.wait(40):
                        raise ValueError("The fixture did not queue its steering message")
                    return "The original review is complete. GOAL_COMPLETE"

                return finish_after_steering
            if step == 0:
                if steering:
                    query = next(msg["content"] for msg in reversed(messages) if msg["role"] == "user")
                    _, label, rendered = query.partition("Operator instruction:\n")
                    assert label and json.loads(rendered)["text"] == instruction
                    self.opening_query = label + rendered
                return "archive", "read_file_ranges", {"ranges": [{"path": "archive.txt", "limit": 141},
                                                                 {"path": "companion.txt", "limit": 1}]}
            if step == 1:
                self.archive = replacement.native_feedback(messages, "archive")[-1][1].encode()
                assert marker.encode() in self.archive
                return "current", "read_file_lines", {"path": "current.txt", "limit": 1}
            if step == 2:
                assert bool(saved_quote(messages).get("saved_text")) is prior_cut
                self.active = replacement.native_feedback(messages, "current")
                assert self.active
                return replacement.HttpFailure(400, {
                    "type": "BadRequestError", "param": "input_tokens", "code": 400,
                    "message": "This model's maximum context length is 6144 tokens. However, your prompt contains "
                               "6145 input tokens, which exceeds this limit even without any output tokens.",
                })
            if step == 3:
                rejected = self.requests[prior_requests + 2]["body"]["messages"]
                assert len(json.dumps(messages).encode()) < len(json.dumps(rejected).encode())
                assert replacement.native_feedback(messages, "current") == self.active
                assert not replacement.native_feedback(messages, "archive")
                if buffered:
                    assert sum((message.get("content") or "").count(task) for message in messages) == 1
                quote = saved_quote(messages)
                ref = quote["saved_text"]
                assert not prior_cut or ref == saved_quote(rejected)["saved_text"]
                if writer:
                    assert marker not in json.dumps(quote)
                    assert quote["source_revision_superseded"] is True
                    assert quote["reread_paths"] == ["archive.txt", "companion.txt"]
                if required:
                    [excerpt] = quote["required_read_excerpts"]
                    assert excerpt["path"] == "archive.txt" and excerpt["lines"] == [f"71|{marker}"]
                if steering == "opening":
                    assert [msg["content"] for msg in messages if msg["role"] == "user"].count(self.opening_query) == 1
                elif steering == "inherited-cut":
                    guidance = "\n".join(msg.get("content") or "" for msg in messages if msg["role"] != "assistant")
                    assert guidance.count("Operator instruction:\n") == 1 and "café" in guidance
                    assert "Treat peer observations as evidence" in guidance
                return "reopened", "read_saved_text", {"ref": ref, "match": marker, "limit": 128}
            if writer and step == 5:
                current = json.loads(replacement.native_feedback(messages, "fresh")[-1][1])
                assert current["lines"] == ["1|different working copy"]
                return "edit", "patch_file", {"path": "archive.txt", "old_string": current_source.strip(),
                                              "new_string": verified.strip(), "expected_revision": current["revision"]}
            if writer and step == 6:
                result = json.loads(replacement.native_feedback(messages, "edit")[-1][1])
                assert result["draft_check"]["state"] == "passed"
                return "Repaired the current worktree and passed the assigned verifier. GOAL_COMPLETE"
            assert step == 4
            page = json.loads(replacement.native_feedback(messages, "reopened")[-1][1])
            assert page["data"].startswith(marker) and page["data"].encode() == self.archive[page["start"]:page["end"]]
            if writer:
                return "fresh", "read_file_lines", {"path": "archive.txt", "limit": 1}
            return "Reopened the original batch after the context refusal. GOAL_COMPLETE"

    cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == 'context.retry.prepared':
        os._exit(74)

RecordedWorkerTurn.add = stop
main()
"""
    script = Review(False)
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(script) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        watermark = 4600 if writer else 3600 if prior_cut else 64000
        allowed = ["read_file_lines", "read_file_ranges"] + (["patch_file"] if writer else [])
        with profile.open("a") as settings:
            settings.write('\n[providers.retry-vllm]\ntype="vllm"\ntransport="httpx"\n'
                           f'base_url="{endpoint}/v1"\ndefault_model="{replacement.MODEL}"\nfallback_context_length=32768\n'
                           '\n[wairu.plugins.files]\nbatch_reads=true\n'
                           f'\n[wairu.subagents]\nallow_tools={json.dumps(allowed)}\n'
                           '\n[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=1\nreactive=true\n'
                           f'rolling_threshold_bytes={watermark}\nrolling_reopen_text_reads=true\nrolling_reopen_batch_reads=true\n')
            if required:
                settings.write('required_read_excerpt_bytes=1200\n')
            if steering == "inherited-cut":
                settings.write('continuation_threshold_tokens=600\n')
        common = [*flags[:2], "swarm"]
        required_args = ["--require-workspace-read", "archive.txt:71-71"] if required else []
        if writer:
            code, expired, output, error = replacement.invoke(
                entry, [*flags[:2], "worktree", "create", str(checkout), "--target", "main",
                        "--owns", "archive.txt", "--owns", "companion.txt",
                        "--require-verification", "--verifier-profile", str(verifier)], env, workspace, 45,
            )
            assert (code, expired) == (0, False), (output, error)
            assignment = json.loads(output)["assignment"]
            required_args += ["--worktree", f"1={assignment}", "--require-edit", "1", "--draft-check", "1=proof"]
        initial_traces = tmp_path / "worker-before"
        resumed_traces = tmp_path / "worker-resumed"
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        launch = ["-B", "-c", cut, *common, "run", *([] if buffered else ["--stream"]), "--task", task,
                  "--model", f"retry-vllm:{replacement.MODEL}",
                  "--trace-dir", str(initial_traces), *required_args]
        if steering:
            with ThreadPoolExecutor(max_workers=1) as executor:
                running = executor.submit(replacement.invoke, sys.executable, launch, env, workspace, 90)
                try:
                    assert script.held.wait(45), script.failures
                    [active] = journal.streams(str(workspace), "swarm")
                    queued = replacement.invoke(entry, [*common, "steer", active["id"], instruction, "--member", "1",
                                                        "--generation", "1", "--parent", active["parent"]], env, workspace, 20)
                    assert queued[:2] == (0, False), queued[3]
                    queued_sequence = json.loads(queued[2])["sequence"]
                finally:
                    script.release.set()
                stopped = running.result(timeout=90)
        else:
            stopped = replacement.invoke(sys.executable, launch, env, workspace, 70)
        assert stopped[:2] == (74, False) and len(script.requests) == prior_requests + 3, (stopped[2:], script.failures, len(script.requests))
        [batch] = journal.streams(str(workspace), "swarm")
        turn, *earlier = journal.streams(str(workspace), "swarm-turn")
        assert len(earlier) == bool(steering)
        (checkout / "archive.txt").write_text(current_source)
        (checkout / "companion.txt").write_text(companion)
        profile.write_text(profile.read_text().split("\n[wairu.swarm_compaction]\n", 1)[0])
        resume = [*common, "resume", batch["id"], "--member", "1", "--generation"]
        generation = 1
        if steering == "inherited-cut":
            with journal.transaction(write=True) as db:
                [(original_digest,)] = db.execute("SELECT query_digest FROM swarm_input_occurrences WHERE turn=?", (turn["id"],))
                db.execute("UPDATE swarm_input_occurrences SET query_digest=? WHERE turn=?", ("0" * 64, turn["id"]))
            try:
                refused = replacement.invoke(entry, [*resume, "1"], env, workspace, 70)
                assert refused[:2] == (1, False) and len(script.requests) == prior_requests + 3, refused[3]
                failed = list(journal.replay(str(workspace), "swarm-turn", turn["id"]))[-1]
                assert failed["kind"] == "recovery.blocked" and failed["body"]["state"] == "worker_input_changed"
            finally:
                with journal.transaction(write=True) as db:
                    db.execute("UPDATE swarm_input_occurrences SET query_digest=? WHERE turn=?", (original_digest, turn["id"]))
            generation = 2
        code, expired, output, error = replacement.invoke(
            entry, [*resume, str(generation), "--trace-dir", str(resumed_traces),
                    *(["--retry-unknown"] if writer else [])], env, workspace, 70,
        )
        if code != 0 or expired:
            pytest.fail(error.decode(errors="replace") + repr(script.failures), pytrace=False)
        assert not script.failures
        completed = json.loads(output)
        assert completed["state"] == "completed" and len(script.requests) == prior_requests + (7 if writer else 5), (
            completed["members"], script.failures,
        )
        if writer:
            [member] = completed["members"]
            draft = member["result"]["verified_draft"]
            assert member["state"] == "completed" and draft["check"] == "proof" and draft["state"] == "passed"
            commit = draft["draft_commit"]
            assert replacement.git(checkout, "show", f"{commit}:archive.txt") == verified
            assert replacement.git(checkout, "show", f"{commit}:companion.txt") == companion
            assert source.read_text() == original and (checkout / "archive.txt").read_text() == verified
        if steering:
            [member] = read_swarm(journal, str(workspace), batch["id"])["members"]
            [delivered] = member["messages"]
            assert delivered["sequence"] == queued_sequence and delivered["state"] == "delivered"
            assert delivered["attempts"] == [{"generation": 1, "state": "delivered"}]
        code, expired, output, error = replacement.invoke(entry, [*common, "timeline", batch["id"]], env, workspace, 70)
        assert code == 0 and not expired, error
    rows = list(journal.replay(str(workspace), "swarm-turn", turn["id"]))
    [retry] = [row for row in rows if row["kind"] == "context.retry.prepared"]
    [capture_file] = resumed_traces.glob("*.jsonl")
    capture = inspect_trace(capture_file, include_context=True)
    assert capture["turn_id"] == turn["id"]
    ancestry = inspect_ancestry(capture, "1")
    assert ancestry["state"] == "matched_at_adapter_input" and ancestry["history_coverage"] == "complete"
    current, *preceding = ancestry["cuts"]
    assert (current["scope"], current["cause"], current["sequence"], current["source_sequence"]) == (
        "local", "rejection", retry["seq"], retry["body"]["rejection_sequence"],
    )
    assert marker not in capture_file.read_text()
    if steering:
        assert rows[0]["body"]["prompt"] == ""
        assert retry["body"]["handoff"]["retain_assignment"] is (steering == "inherited-cut")
    [entry] = retry["body"]["saved_text_reads"]
    tools = [row for row in rows if row["kind"] == "tool.result"]
    expected_tools = ["read_file_ranges", "read_file_lines", "read_saved_text"]
    if writer:
        expected_tools += ["read_file_lines", "patch_file"]
    assert [row["body"]["result"]["tool_name"] for row in tools] == expected_tools
    assert entry["receipt"] == tools[0]["seq"]
    timeline = json.loads(output)["worker_events"]
    [link] = [row["saved_text_page"] for row in timeline if "saved_text_page" in row]
    assert link["context_retry_sequence"] == retry["seq"] and link["source_result_sequence"] == entry["receipt"]
    if writer:
        [attempt] = [item for item in timeline if item.get("step") == 2 and item.get("live_handoff_source_retirement")]
        assert attempt["live_handoff_source_retirement"]["read_results"] == [entry["receipt"]]
    [retry_view] = [row["context_retry"] for row in timeline if row["kind"] == "context.retry.prepared"]
    assert retry_view["saved_text_read_count"] == 1
    if prior_cut:
        [rolling] = [row for row in rows if row["kind"] == "context.worker_compacted"]
        assert rolling["body"]["source_ids"] == retry["body"]["handoff"]["source_ids"]
        assert rolling["body"]["saved_text_reads"] == [entry]
        [previous] = preceding
        assert (previous["sequence"], previous["cause"]) == (rolling["seq"], "watermark")
        [before_file] = initial_traces.glob("*.jsonl")
        before = inspect_ancestry(inspect_trace(before_file, include_context=True), "3")
        assert before["state"] == "matched_at_adapter_input" and before["cuts"] == [previous]
    else:
        assert not preceding
    from wairu.sessions.coding_handoff import CATEGORY

    [published] = journal.streams(str(workspace), CATEGORY)
    *_, publication = journal.replay(str(workspace), CATEGORY, published["id"])
    assert '"saved_text"' not in publication["body"]["text"]
    assert "Use read_saved_text with a saved_text selector" not in publication["body"]["text"]
    assert publication["body"]["source_digest"] == retry["body"]["handoff"]["source_digest"]
    assert publication["body"]["estimate"]["handoff_tokens"] == retry["body"]["published_handoff_tokens"]
    rejected, retried = [request["body"]["messages"] for request in script.requests[prior_requests + 2:prior_requests + 4]]
    (tmp_path / "retry-metrics.json").write_text(json.dumps({
        "rejected_message_bytes": len(json.dumps(rejected).encode()),
        "retried_message_bytes": len(json.dumps(retried).encode()),
        "prior_rolling_cut": prior_cut, "required_row": required,
        "retained_source_messages": len(retry["body"]["handoff"]["source_ids"]),
        "steering": steering,
        "reopened_bytes": link["end"] - link["start"], "provider_requests": len(script.requests),
    }) + "\n")


@pytest.mark.parametrize("guarded", [False, True], ids=["direct", "guarded-steering"])
def test_streaming_worker_recovers_compacted_continuation_at_tool_limit(tmp_path, guarded):
    from benchmarks import replacement

    from wairu.sessions.swarm_inbox import submit_message

    workspace = tmp_path / "work"
    workspace.mkdir()
    old_line = "repeated archived context " * 420
    for number in range(6):
        (workspace / f"source-{number}.txt").write_text(f"{number} {old_line}\n")
    (workspace / "pending.txt").write_text("Final source agrees.\n")
    assignment = "Verify the six sources and check whether the final source agrees."
    correction = "Use the project label cobalt in the final verification."
    report = "Checked the six sources. Verify pending.txt before concluding.\n\nNEEDS_ESCALATION"

    class Review(DirectReviews):
        def answer(self, body):
            step = len(self.requests) - 1
            messages = body["messages"]
            assert body["stream"] is True
            if guarded and step == 0:
                [batch] = journal.streams(str(workspace), "swarm")
                submit_message(journal, str(workspace), batch["parent"], batch["id"], 1, 1, "label", correction)
            if guarded and step in {1, 7, 8}:
                required = [message["content"] for message in messages if message["role"] == "system"]
                required.append(messages[-1]["content"])
                assert "\n".join(required).count(correction) == 1
            if 0 < step <= 6:
                previous = step - 1
                pair = replacement.native_feedback(messages, f"read-{previous}")
                assert json.loads(pair[-1][1])["lines"] == [f"1|{previous} {old_line}"]
            if step < 6:
                return f"read-{step}", "read_file_lines", {"path": f"source-{step}.txt", "limit": 1}
            if step == 6:
                assert not body.get("tools")
                assert "This tool limit applies only to the current iteration" in messages[-1]["content"]
                assert "end without a completion or escalation signal" in messages[-1]["content"]
                return report
            if step == 7:
                assert body.get("tools")
                assert messages[-2]["content"] == report
                assert "verify the remaining checks" in messages[-1]["content"]
                assert assignment in messages[-1]["content"]
                [handoff] = [row["content"] for row in messages if (row.get("content") or "").startswith(
                    "Handoff from settled conversation history",
                )]
                assert old_line not in handoff
                excerpts = [json.loads(line) for line in handoff.splitlines() if line.startswith("{")]
                reads = [record for record in excerpts if record.get("result_for", "").startswith("read-")]
                assert len(reads) == 6 and all(record["read_again"]["expected_revision"] for record in reads)
                return "pending", "read_file_lines", {"path": "pending.txt", "limit": 1}
            assert step == 8
            pair = replacement.native_feedback(messages, "pending")
            assert json.loads(pair[-1][1])["lines"] == ["1|Final source agrees."]
            return "The final source agrees. GOAL_COMPLETE"

    cutoff = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_after_cut(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == "context.pressure" and kwargs["outcome"] == "compacted":
        os._exit(74)

RecordedWorkerTurn.add = stop_after_cut
main()
"""
    script = Review(False)
    with replacement.serve(script) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        base_profile = profile.read_text()
        common = [*flags[:2], "swarm"]
        initial = ["run", "--task", assignment, "--model", f"deepseek:{replacement.MODEL}"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        entry = Path(sys.executable).with_name("wairu")
        if guarded:
            profile.write_text(base_profile + '\n[wairu.swarm_compaction]\nauto="literal"\n'
                               'keep_recent=1\ncontinuation_threshold_tokens=6000\n')
            budget = replacement.invoke(entry, [*flags[:2], "budget", "create", "--usd", "1",
                                                "--max-output-tokens", "320"], env, workspace, 30)
            assert budget[:2] == (0, False), budget[3]
            initial.extend(["--budget", json.loads(budget[2])["budget_id"]])
        else:
            initial.append("--stream")
        code, expired, _, error = replacement.invoke(
            sys.executable, ["-B", "-c", cutoff, *common, *initial], env, workspace, 75,
        )
        assert code == 74 and not expired, (error.decode(errors="replace"), script.failures)
        assert len(script.requests) == 7
        [batch] = journal.streams(str(workspace), "swarm")
        turns = journal.streams(str(workspace), "swarm-turn")
        assert len(turns) == 2
        histories = [list(journal.replay(str(workspace), "swarm-turn", turn["id"])) for turn in turns]
        [(second_id, second)] = [(turn["id"], rows) for turn, rows in zip(turns, histories, strict=True)
                                 if rows[0]["body"]["worker"]["iteration"] == 1]
        [cut] = [row for row in second if row["kind"] == "context.pressure"]
        assert cut["body"]["after_tokens"] < cut["body"]["watermark_tokens"] == 6000 < cut["body"]["before_tokens"]
        new_settings = "\n[wairu.swarm_compaction]\nauto=false\n"
        if guarded:
            [inherited] = second[0]["body"]["inherited_operator_instructions"]
            assert inherited["text"] == correction
            base_profile = base_profile.replace("[wairu.protocol]\n",
                                                "[wairu.protocol]\nretain_delivered_worker_steering=false\n", 1)
        profile.write_text(base_profile + new_settings)
        code, expired, output, error = replacement.invoke(
            entry, [*common, "resume", batch["id"], "--generation", "1", "--member", "1"], env, workspace, 75,
        )
        assert code == 0 and not expired, (error.decode(errors="replace"), script.failures)
        assert len(script.requests) == 9 and not script.failures
        [member] = json.loads(output)["members"]
        assert member["state"] == "completed" and member["result"]["iterations"] == 2
        assert member["result"]["summary"] == "The final source agrees."
        rows = list(journal.replay(str(workspace), "swarm-turn", second_id))
        assert [row["seq"] for row in rows if row["kind"] == "context.pressure"] == [cut["seq"]]
        assert next(row["body"]["pressure_sequence"] for row in rows if row["kind"] == "attempt.started") == cut["seq"]


@pytest.mark.parametrize(("guarded", "answer", "iterations"), [
    (False, "Verified six independent source files. GOAL_COMPLETE", 1),
    (False, "", 1),
    (True, "Verified six independent source files. GOAL_COMPLETE", 1),
    (False, "Verified six independent source files. GOAL_COMPLETE", 2),
    (False, "NEEDS_ESCALATION: The operator must supply an external input.", 2),
], ids=["buffered", "empty-again", "guarded", "can-continue", "external-blocker"])
def test_worker_redrafts_an_empty_tools_disabled_reply_after_restart(tmp_path, guarded, answer, iterations):
    from benchmarks import replacement

    from wairu.sessions.swarm_recovery_view import read_swarm_recovery
    from wairu.sessions.swarm_retry import SAVED_SYNTHESIS
    from wairu.sessions.swarm_timeline import inspect_swarm_timeline
    from wairu.sessions.tool_outcomes import EMPTY_SYNTHESIS_NOTICE, TOOL_SYNTHESIS_EMPTY

    workspace = tmp_path / "work"
    workspace.mkdir()
    for number in range(6):
        (workspace / f"source-{number}.txt").write_text(f"Independent evidence {number}\n")

    class Review(DirectReviews):
        def answer(self, body):
            step = len(self.requests) - 1
            messages = body["messages"]
            if step:
                previous = min(step - 1, 5)
                pair = replacement.native_feedback(messages, f"read-{previous}")
                assert len(pair) == 2 and pair[0] == ("call", "read_file_lines") and pair[1][0] == "reply"
                assert json.loads(pair[1][1])["lines"] == [f"1|Independent evidence {previous}"]
            if step < 6:
                assert body.get("tools")
                return f"read-{step}", "read_file_lines", {"path": f"source-{step}.txt", "limit": 1}
            assert not body.get("tools")
            prompt = messages[-1]["content"]
            assert "GOAL_COMPLETE" in prompt and "NEEDS_ESCALATION" in prompt
            assert ("This tool limit applies only to the current iteration" in prompt) == (iterations == 2)
            if step == 6:
                assert "Tools are disabled for this answer" in prompt
                return ""
            assert step == 7 and "previous tools-disabled request returned no assistant text" in prompt
            return answer

    cutoff = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_at_empty_reply(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if kind == "attempt.settled" and kwargs["step"] == 6:
        os._exit(74)

RecordedWorkerTurn.add = stop_at_empty_reply
main()
"""
    script = Review(False)
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(script) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        profile.write_text(profile.read_text() + f"\n[wairu.subagents]\nmax_iterations_per_child={iterations}\n")
        common = [*flags[:2], "swarm"]
        budget = []
        if guarded:
            code, expired, output, error = replacement.invoke(
                entry, [*flags[:2], "budget", "create", "--usd", "1", "--max-output-tokens", "320"], env, workspace, 35,
            )
            assert code == 0 and not expired, error
            budget = ["--budget", json.loads(output)["budget_id"]]
        launch = ("run", "--task", "Review the six independent sources.", "--model", f"deepseek:{replacement.MODEL}")
        code, expired, _, error = replacement.invoke(
            sys.executable, ["-B", "-c", cutoff, *common, *launch, *budget], env, workspace, 45,
        )
        assert code == 74 and not expired, (error, script.failures)
        assert len(script.requests) == 7
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        [turn] = journal.streams(str(workspace), "swarm-turn")
        if not guarded:
            roster = read_swarm(journal, str(workspace), batch["id"])
            assert roster["members"][0]["dispatch_state"] == SAVED_SYNTHESIS
            recovery = read_swarm_recovery(journal, str(workspace), batch["id"])
            assert not recovery["workers"][0]["retry_unknown"]
        code, expired, output, error = replacement.invoke(
            entry, [*common, "resume", batch["id"], "--generation", "1", "--member", "1"], env, workspace, 45,
        )
        complete = answer.endswith(" GOAL_COMPLETE")
        assert code == (0 if complete else 1) and not expired, (error, script.failures, output)
        assert len(script.requests) == 8 and not script.failures
        [member] = json.loads(output)["members"]
        assert member["state"] == ("completed" if complete else "failed")
        assert member["result"]["iterations"] == 1
        assert member["result"]["summary"] == (answer.removesuffix(" GOAL_COMPLETE") if answer else EMPTY_SYNTHESIS_NOTICE)
        expected_error = None if complete else "subagent requested escalation" if answer else TOOL_SYNTHESIS_EMPTY
        assert member["result"].get("error") == expected_error
        rows = list(journal.replay(str(workspace), "swarm-turn", turn["id"]))
        assert sum(row["kind"] == "tool.result" for row in rows) == 6
        assert rows[-1]["body"]["tool_round_limit_reached"] == 6
        timeline = inspect_swarm_timeline(journal, str(workspace), batch["id"])["worker_events"]
        assert [row["worker_synthesis"] for row in timeline if "worker_synthesis" in row] == [
            "tool_limit", "empty_reply_redraft",
        ]


@pytest.mark.parametrize("policy", ["restart-closed", "restart-opened", "disabled", "repeated", "no-archive"])
def test_worker_repairs_settled_argument_rejection_at_iteration_boundary(tmp_path, policy):
    from benchmarks import replacement
    from wairu.sessions.swarm_usage import read_swarm_usage
    from wairu.sessions.swarm_watch import format_swarm_watch, swarm_watch_snapshot

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Saved source.\nNew source.\n")
    (workspace / "guard.txt").write_text("Rejected group must never read this.\n")
    isolated_restart = policy == "no-archive"
    boundary_enabled = policy not in {"disabled", "no-archive"}

    class Review(DirectReviews):
        def answer(self, body):
            messages = body["messages"]
            step = len(self.requests) - 1
            invalid_group = [
                (f"discard-{step}", "read_file_lines", {"path": "guard.txt"}),
                (f"invalid-{step}", "read_file_lines", {"path": "evidence.txt", "offset": "private-bad-value"}),
            ]
            if policy == "repeated" and step == 4:
                assert "Finish the original review with its saved evidence." in messages[-1]["content"]
                for call, expected in (("before", "1|Saved source."), ("corrected", "2|New source.")):
                    evidence = replacement.native_feedback(messages, call)
                    assert json.loads(evidence[-1][1])["lines"] == [expected]
                assert "private-bad-value" not in json.dumps(messages)
                assert all(not replacement.native_feedback(messages, call) for call in ("discard-1", "discard-3"))
                return "Verified both sources from their saved reads. GOAL_COMPLETE"
            if isolated_restart and step >= 2:
                assert not replacement.native_feedback(messages, "before")
                if step == 2:
                    assert "Review the two source lines." in messages[-1]["content"]
                    return "fresh-read", "read_file_lines", {"path": "evidence.txt", "limit": 2}
                assert step == 3
                fresh_read = replacement.native_feedback(messages, "fresh-read")
                assert json.loads(fresh_read[-1][1])["lines"] == ["1|Saved source.", "2|New source."]
                return "Verified both source lines. GOAL_COMPLETE"
            if step == 0:
                return "before", "read_file_lines", {"path": "evidence.txt", "limit": 1}
            saved = replacement.native_feedback(messages, "before")
            assert json.loads(saved[-1][1])["lines"] == ["1|Saved source."]
            if step == 1:
                return invalid_group
            assert not replacement.native_feedback(messages, "discard-1")
            prompt = next(row["content"] for row in messages if row["role"] == "user"
                          and "rejected before any of its calls ran" in row["content"])
            assert "Call 2" in prompt and "Review the two source lines." in prompt
            assert "private-bad-value" not in json.dumps(messages)
            if step == 2:
                return "corrected", "read_file_lines", {"path": "evidence.txt", "offset": 2, "limit": 1}
            assert step == 3
            corrected = replacement.native_feedback(messages, "corrected")
            assert json.loads(corrected[-1][1])["lines"] == ["2|New source."]
            if policy == "repeated":
                return invalid_group
            return "Verified both sources. GOAL_COMPLETE"

    cutoff = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def stop_at_closed_rejection(self, kind, *args, **kwargs):
    await record(self, kind, *args, **kwargs)
    if (os.environ["BOUNDARY_CUT"] == "restart-closed" and kind == "turn.closed"
        and kwargs.get("tool_stop") == "invalid_tool_proposal"):
        os._exit(74)
    if (os.environ["BOUNDARY_CUT"] == "restart-opened" and kind == "turn.opened" and self.iteration == 1):
        os._exit(74)

RecordedWorkerTurn.add = stop_at_closed_rejection

if os.environ["BOUNDARY_CUT"] == "no-archive":
    from wairu.sessions import swarm_rejected_proposal

    async def cannot_publish(*args):
        raise ValueError("Fixture disabled rejected transcript publication")

    swarm_rejected_proposal.publish_rejected_transcript = cannot_publish
main()
"""
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(script := Review(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        env["BOUNDARY_CUT"] = policy
        profile = Path(flags[1])
        original = profile.read_text()
        profile.write_text(
            original + f"worker_retry_argument_at_boundary={'true' if boundary_enabled else 'false'}\n"
            "[wairu.subagents]\nmax_iterations_per_child=3\nmax_tool_rounds_per_iteration=2\n"
        )
        common = [*flags[:2], "swarm"]
        launch = ["run", "--task", "Review the two source lines.", "--model", f"deepseek:{replacement.MODEL}"]
        restart = policy.startswith("restart")
        wrapped = restart or isolated_restart
        code, expired, output, error = replacement.invoke(
            sys.executable if wrapped else entry, [*(["-B", "-c", cutoff] if wrapped else []), *common, *launch],
            env, workspace, 40,
        )
        assert code == (74 if restart else 0) and not expired, (error, script.failures, output)
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        if restart:
            assert len(script.requests) == 2
            [batch] = journal.streams(str(workspace), "swarm")
            [unfinished] = read_swarm(journal, str(workspace), batch["id"])["members"]
            expected_boundary = "saved_argument_repair" if policy == "restart-closed" else "saved_worker_opening"
            assert unfinished["dispatch_state"] == expected_boundary
            if policy == "restart-closed":
                snapshot = swarm_watch_snapshot(journal, str(workspace), batch["id"])
                [worker] = snapshot["members"]
                assert worker["state"] == "started" and not snapshot["coordinator_active"]
                assert worker["activity"]["tool_rejection"]["tool"] == "read_file_lines"
                assert "Last observed" in format_swarm_watch(snapshot)
            profile.write_text(profile.read_text().replace("retry_argument_at_boundary=true",
                                                           "retry_argument_at_boundary=false"))
            code, expired, output, error = replacement.invoke(
                entry, [*common, "resume", batch["id"], "--generation", "1", "--member", "1"], env, workspace, 40,
            )
            assert code == 0 and not expired, (error.decode(), script.failures, output.decode())

        assert len(script.requests) == (4 if boundary_enabled else 2) and not script.failures
        report = json.loads(output)
        [member] = report["members"]
        assert member["state"] == ("completed" if restart else "failed")
        assert member["result"]["iterations"] == (2 if boundary_enabled else 1)
        events = [row for stream in journal.streams(str(workspace), "swarm-turn")
                  for row in journal.replay(str(workspace), "swarm-turn", stream["id"])]
        assert sum(row["kind"] == "tool.result" for row in events) == (2 if boundary_enabled else 1)
        usage = read_swarm_usage(journal, str(workspace), report["batch_id"])
        rejected_count = 2 if policy == "repeated" else 1
        assert usage["tool_proposal_rejections"] == {
            "count": rejected_count, "inline_repair_admissions": 0, "by_reason": {"argument_schema": rejected_count},
            "by_tool": [{"tool": "read_file_lines", "reasons": {"argument_schema": rejected_count}}],
        }
        snapshot = swarm_watch_snapshot(journal, str(workspace), report["batch_id"])
        [observed] = snapshot["members"]
        if restart:
            assert "activity" not in observed
        else:
            activity = observed["activity"]
            proposal = activity["tool_rejection"]
            rows = list(journal.replay(str(workspace), "swarm-turn", activity["turn_id"]))
            [rejected] = [event for event in rows if event["seq"] == proposal["proposal_at"]]
            assert rejected["body"]["tool_rejection"]["issue"]["code"] == "argument_schema"
            assert activity["phase"] == "tool_rejection" and activity["turn_stopped"] and activity["historical"]
            assert activity["at"] == rows[-1]["seq"] > proposal["proposal_at"]
            assert proposal["tool"] == "read_file_lines" and not proposal["repair"]
            text = format_swarm_watch(snapshot)
            assert "read_file_lines · invalid arguments" in text and "turn closed at journal" in text
            assert "private-bad-value" not in json.dumps(snapshot) and "evidence.txt" not in json.dumps(snapshot)
        openings = [row["body"] for row in events if row["kind"] == "turn.opened"]
        assert sum(row.get("retry_argument_at_boundary") is True for row in openings) == int(boundary_enabled)
        assert all("boundary_argument_repair" not in row["body"] for row in events)
        if boundary_enabled:
            [correction] = [row for row in openings if "rejected before any of its calls ran" in row["prompt"]]
            assert "retry_argument_at_boundary" not in correction
        if policy == "repeated":
            batch_id = report["batch_id"]
            code, expired, output, error = replacement.invoke(
                entry, [*common, "resume", batch_id, "--generation", "1", "--member", "1"], env, workspace, 40,
            )
            saved = read_swarm(journal, str(workspace), batch_id)
            state = (saved["generation"], saved["members"][0]["state"], len(script.requests), saved["through_seq"])
            assert code == 2 and not expired and state == (1, "failed", 4, report["through_seq"]), (
                code, state, error.decode(),
            )

            code, expired, output, error = replacement.invoke(entry, [*common, "recovery", batch_id], env, workspace, 40)
            assert code == 0 and not expired, error.decode()
            [choice] = json.loads(output)["choices"]
            assert choice["action"] == "follow" and "--require-edit" not in choice["command"]
            code, expired, output, error = replacement.invoke(
                entry, [*common, "follow", member["agent_id"], "Finish the original review with its saved evidence."],
                env, workspace, 40,
            )
            assert code == 0 and not expired, (error.decode(), script.failures, output.decode())
            [successor] = json.loads(output)["members"]
            assert successor["state"] == "completed" and successor["agent_id"] == member["agent_id"]
            assert len(script.requests) == 5 and not script.failures
        if isolated_restart:
            assert "transcript" not in member["result"]
            batch_id = report["batch_id"]
            code, expired, output, error = replacement.invoke(entry, [*common, "recovery", batch_id], env, workspace, 40)
            assert code == 0 and not expired, error.decode()
            [choice] = json.loads(output)["choices"]
            assert choice["action"] == "restart" and choice["command"].endswith(" --member 1 --restart")
            command = shlex.split(choice["command"])
            code, expired, output, error = replacement.invoke(
                entry, [*flags[:2], *command[1:]], env, workspace, 40,
            )
            assert code == 0 and not expired, (error.decode(), script.failures, output.decode())
            [replacement_member] = json.loads(output)["members"]
            assert replacement_member["state"] == "completed" and replacement_member["stream_origin"] == 2
            assert read_swarm_usage(journal, str(workspace), batch_id, generation=1)["tool_proposal_rejections"]["count"] == 1
            restarted = read_swarm_usage(journal, str(workspace), batch_id, generation=2)
            assert "tool_proposal_rejections" not in restarted and restarted["tool_results"]["outcomes"] == {"succeeded": 1}
            assert len(script.requests) == 4 and not script.failures


@pytest.mark.parametrize("outcome", ["peer-settles", "coordinator-killed", "dispatch-paused"])
def test_installed_watch_distinguishes_peer_budget_wait_from_request_dispatch(tmp_path, outcome):
    from benchmarks import replacement as fixture
    from wairu.sessions.spending import BudgetLedger
    from wairu.sessions.swarm_view import format_swarm_progress

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "work"
    workspace.mkdir()
    entered, release = threading.Event(), threading.Event()

    class Reviews:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            assert body["stream"]
            if len(self.requests) == 1:
                def hold():
                    entered.set()
                    assert release.wait(60)
                    return "First review verified. GOAL_COMPLETE"

                return hold
            return "Second review verified. GOAL_COMPLETE"

    with fixture.serve(script := Reviews()) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        budget = BudgetLedger(journal, str(workspace)).create(400_000_000, 160)
        command = [str(entry), *flags[:2], "swarm", "run", "--budget", budget, "--require-complete",
                   "--model", f"deepseek:{fixture.MODEL}", "--task", "Check one.", "--task", "Check two."]

        def cli(*arguments):
            code, expired, stdout, stderr = fixture.invoke(entry, [*flags[:2], "swarm", *arguments], env, workspace, 25)
            assert code == 0 and not expired, (code, stderr)
            return stdout

        with subprocess.Popen(command, env=env, cwd=workspace, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, start_new_session=True) as owner:
            try:
                assert entered.wait(30)
                [row] = journal.streams(str(workspace), "swarm")
                batch = row["id"]
                deadline = time.monotonic() + 15
                while True:
                    roster = read_swarm(journal, str(workspace), batch)
                    waiting = [waiter for route in roster["routes"] for waiter in route.get("peer_budget_waiters", ())]
                    if waiting:
                        break
                    assert time.monotonic() < deadline and owner.poll() is None, roster["routes"]
                    time.sleep(0.05)
                [waiter] = waiting
                assert waiter["denial"]["scope"] == "workspace"
                assert waiter["denial"]["required_nusd"] > waiter["denial"]["available_nusd"]
                assert len(script.requests) == 1
                assert "1 waiting for budget" in format_swarm_progress(roster)
                [route] = json.loads(cli("status", batch))["routes"]
                assert route["active"] == 2 and route["peer_budget_waiters"] == waiting
                selected = ("watch", batch, "--member", str(waiter["member"]), "--once")
                snapshot = json.loads(cli(*selected, "--json"))
                [member] = snapshot["members"]
                assert snapshot["coordinator_active"] and member["scheduling"]["state"] == "waiting for budget"
                assert member["peer_budget_wait"] == waiter
                assert (member["activity"]["turn_id"], member["activity"]["at"]) == (
                    waiter["turn_id"], waiter["attempt_sequence"],
                )
                rendered = cli(*selected).decode()
                assert "waiting for budget" in rendered and "reserved" in rendered
                running = next(row["ordinal"] for row in roster["members"] if row["ordinal"] != waiter["member"])
                active = ("watch", batch, "--member", str(running), "--once")
                [active_member] = json.loads(cli(*active, "--json"))["members"]
                assert active_member["scheduling"]["state"] == "request active"
                assert "provider slot held" in cli(*active).decode()
                assert len(script.requests) == 1

                if outcome == "coordinator-killed":
                    owner.kill()
                    assert owner.wait(timeout=15) < 0
                else:
                    if outcome == "dispatch-paused":
                        held = json.loads(cli("pause", batch, "--generation", "1"))
                        assert held["paused_at"] is not None

                        def assert_held():
                            paused = json.loads(cli("status", batch))
                            assert paused["dispatch_paused_at"] == held["paused_at"]
                            assert "1 held before dispatch" in format_swarm_progress(paused)
                            [worker] = json.loads(cli(*selected, "--json"))["members"]
                            assert worker["scheduling"]["state"] == "dispatch held"
                            assert len(script.requests) == 1 and owner.poll() is None

                        assert_held()
                        release.set()
                        deadline = time.monotonic() + 20
                        while not any(member["state"] == "completed"
                                      for member in read_swarm(journal, str(workspace), batch)["members"]):
                            assert time.monotonic() < deadline and owner.poll() is None
                            time.sleep(0.05)
                        assert_held()
                        assert json.loads(cli("continue", batch, "--generation", "1"))["paused_at"] is None
                    release.set()
                    out, err = owner.communicate(timeout=30)
                    assert owner.returncode == 0 and json.loads(out)["state"] == "completed", (out, err)

                after = json.loads(cli(*selected, "--json"))
                assert not after["coordinator_active"] and "peer_budget_wait" not in after["members"][0]
                assert all("peer_budget_waiters" not in route for route in json.loads(cli("status", batch))["routes"])
                assert len(script.requests) == (1 if outcome == "coordinator-killed" else 2) and not script.failures
            finally:
                release.set()
                if owner.poll() is None:
                    owner.kill()
                    owner.wait(timeout=10)


@pytest.mark.parametrize(("native", "interrupted", "with_reads"), [
    (False, False, False), (False, True, False), (True, False, False), (False, False, True), (False, True, True),
], ids=["buffered-settled", "buffered-owner-killed", "native-settled", "coverage-settled", "coverage-owner-killed"])
def test_installed_watch_observes_worker_and_reports_owner_loss(tmp_path, native, interrupted, with_reads):
    from benchmarks import replacement

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    workspace = tmp_path / "work"
    workspace.mkdir()
    entered, release = threading.Event(), threading.Event()
    extra_entered, extra_release = threading.Event(), threading.Event()
    assignment, finding = "private buffered assignment", "private buffered finding"
    if with_reads:
        (workspace / "evidence.txt").write_text("private first row\nprivate second row\n")
        manifest = tmp_path / "review.json"
        manifest.write_text(json.dumps({
            "description": assignment, "prompt_template": "Review {{item}}.", "items": ["two ranges"],
            "model": f"deepseek:{replacement.MODEL}",
            "member_required_reads": [[{"path": "evidence.txt", "start": line, "end": line} for line in (1, 2)]],
        }))

    class Reviews:
        def __init__(self):
            self.lock, self.requests, self.failures = threading.Lock(), [], []

        def answer(self, body):
            assert bool(body.get("stream")) is native
            if with_reads:
                if replacement.native_feedback(body["messages"], "optional"):
                    extra_entered.set()
                    assert extra_release.wait(40)
                    return f"{finding}. GOAL_COMPLETE"
                feedback = replacement.native_feedback(body["messages"], "read")
                if not feedback:
                    return "read", "read_file_ranges", {"ranges": [
                        {"path": "evidence.txt", "offset": line, "limit": 1} for line in (1, 2)
                    ]}
                result = json.loads(feedback[-1][1])
                assert [page["lines"] for page in result["results"]] == [["1|private first row"], ["2|private second row"]]
            entered.set()
            assert release.wait(40)
            if with_reads:
                return "optional", "read_file_lines", {"path": "evidence.txt", "offset": 1, "limit": 1}
            return f"{finding}. GOAL_COMPLETE"

    capture = tmp_path / "watch.jsonl"
    with replacement.serve(script := Reviews()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if with_reads:
            with Path(flags[1]).open("a") as profile:
                profile.write('\n[wairu.subagents]\nallow_tools=["read_file_lines","read_file_ranges"]\n'
                              '[wairu.plugins.files]\nbatch_reads=true\n')
            launch = ["--manifest", str(manifest)]
        else:
            launch = ["--task", assignment, "--model", f"deepseek:{replacement.MODEL}", "--role", ROLE]
        options = {"env": env, "cwd": workspace, "stderr": subprocess.PIPE, "start_new_session": True}
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        with subprocess.Popen([str(entry), *flags[:2], "swarm", "run", *launch,
                               *(["--stream"] if native else [])],
                              stdout=subprocess.PIPE, **options) as owner:
            try:
                assert entered.wait(25)
                [row] = journal.streams(str(workspace), "swarm")
                batch = row["id"]
                if native:
                    code, expired, output, error = replacement.invoke(
                        entry, ["swarm", "live", batch, "1"], env, workspace, 15,
                    )
                    assert code == 0 and not expired, error
                    live = json.loads(output)
                    assert live["state"] == "streaming" and live["text"] == ""
                with capture.open("wb") as output, subprocess.Popen(
                    [str(entry), "swarm", "watch", batch, "--json"], stdout=output, **options,
                ) as watcher:
                    try:
                        deadline = time.monotonic() + 15
                        while not capture.stat().st_size:
                            assert watcher.poll() is None and time.monotonic() < deadline
                            time.sleep(0.05)
                        [initial] = [json.loads(line) for line in capture.read_text().splitlines()]
                        [worker] = initial["members"]
                        assert initial["coordinator_active"] and initial["observation"] == "observed"
                        assert worker["activity"]["phase"] == "model_request"
                        assert worker["activity"]["streaming"] is native
                        assert worker["activity"]["instance"] == "deepseek"
                        if with_reads:
                            progress = {"confirmed": 0, "awaiting_confirmation": 2, "total": 2, "sealed": False}
                            assert worker["read_coverage"] == progress
                            code, expired, output, error = replacement.invoke(entry, ["swarm", "status", batch], env, workspace, 15)
                            assert code == 0 and not expired, error
                            assert json.loads(output)["members"][0]["read_coverage"] == progress
                            from wairu.sessions.swarm_view import _read_detail, read_swarm_roster

                            [inspected] = read_swarm_roster(journal, str(workspace), batch)["members"]
                            assert "Required reads 0/2 confirmed · 2 awaiting confirmation" in _read_detail(batch, inspected, 1)
                        if interrupted:
                            owner.kill()
                            assert owner.wait(timeout=15) < 0
                            deadline = time.monotonic() + 15
                            while not any(not json.loads(line)["coordinator_active"]
                                          for line in capture.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")):
                                assert watcher.poll() is None and time.monotonic() < deadline
                                time.sleep(0.05)
                            assert watcher.poll() is None
                            watcher.send_signal(signal.SIGINT)
                            assert watcher.wait(timeout=10) == 130
                        else:
                            release.set()
                            if with_reads:
                                assert extra_entered.wait(15)
                                code, expired, output, error = replacement.invoke(
                                    entry, ["swarm", "watch", batch, "--once", "--json"], env, workspace, 15,
                                )
                                assert code == 0 and not expired, error
                                [working] = json.loads(output)["members"]
                                assert working["state"] == "started" and working["activity"]["phase"] == "model_request"
                                assert working["read_coverage"] == {**progress, "confirmed": 2, "awaiting_confirmation": 0}
                                extra_release.set()
                            assert owner.wait(timeout=20) == 0, owner.stderr.read()
                            assert watcher.wait(timeout=15) == 0, watcher.stderr.read()
                    finally:
                        if watcher.poll() is None:
                            watcher.kill()
            finally:
                release.set()
                extra_release.set()
                if owner.poll() is None:
                    owner.kill()
    reported = capture.read_text()
    final = json.loads(reported.splitlines()[-1])
    assert not final["coordinator_active"]
    if interrupted:
        assert final["state"] == "open"
        last = {key: value for key, value in worker.items() if key != "scheduling"}
        if with_reads:
            last["read_coverage"] = {**progress, "awaiting_confirmation": 0}
        assert final["members"] == [last]
    else:
        assert final["state"] == "completed" and final["observation"] == "settled"
        completed = {"member": 1, "generation": 1, "state": "completed"}
        if with_reads:
            completed["read_coverage"] = {"confirmed": 2, "awaiting_confirmation": 0, "total": 2, "sealed": True}
        assert final["members"] == [completed]
    assert assignment not in reported and finding not in reported
    assert "private first row" not in reported and "evidence.txt" not in reported
    assert len(script.requests) == (1 if not with_reads else 2 if interrupted else 3) and not script.failures


@pytest.mark.parametrize("terminal", [True, False], ids=["reconcile-sealed", "authorize-incomplete"])
def test_native_operator_stream_recovers_without_replaying_an_unknown_request(tmp_path, monkeypatch, terminal):
    from benchmarks import replacement

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Known evidence.\n")

    class Review(DirectReviews):
        def answer(self, body):
            assert body["stream"] is True
            assert body["max_tokens"] == 480
            if pair := replacement.native_feedback(body["messages"], "inspect"):
                assert json.loads(pair[-1][1])["lines"] == ["1|Known evidence."]
                return "Completed the read. GOAL_COMPLETE"
            return "inspect", "read_file_lines", {"path": "evidence.txt", "limit": 1}

    script = Review(False)
    completion = replacement.completion

    def scripted_completion(body, answer):
        mime, frames = completion(body, answer)
        if not terminal and len(script.requests) == 1:
            frames = frames.partition("\n\n")[0] + "\n\n"
        return mime, frames

    monkeypatch.setattr(replacement, "completion", scripted_completion)
    crash = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

record = RecordedWorkerTurn.add
async def before_settling(self, kind, *args, **kwargs):
    if kind == "attempt.settled":
        os._exit(74)
    await record(self, kind, *args, **kwargs)

RecordedWorkerTurn.add = before_settling
main()
"""
    entrypoint = Path(sys.executable).with_name("wairu")
    with replacement.serve(script) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write("max_output_tokens=480\n[context_management]\nreserved_response_tokens=540\n")

        def cli(*args, lose_owner=False):
            command = [*flags[:2], "swarm", *args]
            if lose_owner:
                command = ["-B", "-c", crash, *command]
            code, expired, output, error = replacement.invoke(
                sys.executable if lose_owner else entrypoint, command, env, workspace, 35,
            )
            assert not expired and not script.failures, (output, error, script.failures)
            return code, output, error

        launch = ["run", "--task", "Read evidence.txt", "--model", f"deepseek:{replacement.MODEL}",
                  "--request-id", REQUEST_ID]
        code, _, error = cli(*launch, "--stream", lose_owner=terminal)
        assert code == (74 if terminal else 0), error
        assert len(script.requests) == 1
        profile.write_text(profile.read_text().replace(
            "max_output_tokens=480", "max_output_tokens=960\nreserve_output_context=false",
        ).replace("reserved_response_tokens=540", "reserved_response_tokens=1000"))
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [batch] = journal.streams(str(workspace), "swarm")
        code, _, error = cli(*launch)
        assert code != 0 and b"request ID" in error
        code, output, error = cli("resume", batch["id"], "--generation", "1", "--member", "1")
        assert code == (0 if terminal else 1), error
        read = json.loads(output)
        if not terminal:
            assert len(script.requests) == 1
            assert read["members"][0]["state"] == "failed"
            assert read["members"][0]["result"]["recovery_state"] == "provider_outcome_unknown"
            code, output, error = cli("resume", batch["id"], "--generation", str(read["generation"]),
                                      "--member", "1", "--retry-unknown")
            assert code == 0, error
            read = json.loads(output)
        assert read["members"][0]["state"] == "completed"
        assert len(script.requests) == (2 if terminal else 3)
        events = [row for stream in journal.streams(str(workspace), "swarm-turn")
                  for row in journal.replay(str(workspace), "swarm-turn", stream["id"])]
        opening = [row["body"] for row in events if row["kind"] == "turn.opened"]
        assert [(row["max_output_tokens"], row["response_token_reserve"]) for row in opening] == [(480, 540)]
        receipts = [row["kind"] for row in events]
        assert receipts.count("tool.result") == 1
        assert ("attempt.reconciled" in receipts) is terminal
        assert ("attempt.owner_retry" in receipts) is (not terminal)
        code, output, error = cli("usage", batch["id"], "--member", "1", "--attempts")
        assert code == 0, error
        usage = json.loads(output)
        assert {row["source"] for row in usage["attempts"]} == {"stream_step"}


def test_buffered_worker_declines_when_reserved_output_fills_the_context(tmp_path):
    from benchmarks import replacement

    workspace = tmp_path / "work"
    workspace.mkdir()
    with replacement.serve(script := DirectReviews(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        profile = Path(flags[1])
        with profile.open("a") as config:
            config.write("max_output_tokens=16777216\n")
        cli = Path(sys.executable).with_name("wairu")
        code, expired, output, error = replacement.invoke(cli, [
            *flags[:2], "swarm", "run", "--task", "Inspect the fixture", "--model", f"deepseek:{replacement.MODEL}",
            "--trace-dir", str(tmp_path / "traces"),
        ], env, workspace, 35)
        assert code == 0 and not expired and not script.requests and not script.failures, (output, error)
        [member] = json.loads(output)["members"]
        assert member["state"] == "failed" and member["result"]["recovery_state"] == "context_request_overflow"
        assert "response reserve leaves no input space" in member["result"]["error"]
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "swarm-turn")
        [preflight] = [row["body"] for row in journal.replay(str(workspace), "swarm-turn", stream["id"])
                       if row["kind"] == "attempt.not_sent"]
        assert preflight["context_source"] == "chat_request"
        assert preflight["required_input_tokens"] > preflight["available_input_tokens"] == 0


@pytest.mark.parametrize("templated", [False, True], ids=["literal", "template"])
def test_typed_individual_roles_preserve_distinct_grimoire_pins(tmp_path, templated):
    from benchmarks import replacement
    from wairu.integrations.grimoire_runtime import build_grimoire_runtime
    from wairu.sessions.swarm_roles import bind_worker

    recovery = "wairu/subagents/roles/recovery"
    overlay = {}
    if templated:
        pack = tmp_path / "reviewers"
        spells = pack / "spells"
        spells.mkdir(parents=True)
        (pack / "grimoire.yaml").write_text("name: reviewers\nversion: 1.0.0\n")
        (spells / "recovery.spell.md").write_text(
            "---\nid: review/recovery\nname: Recovery\nversion: 1.0.0\n"
            "requires_runes: [wairu/plugins/files/read_file_lines]\nattributes:\n  grimoire_role:\n"
            "    schema: grimoire.role.v1\n    output: wairu.swarm.review.v2\n    effects: [read_fs]\n"
            "---\n\n# SYSTEM\nFollow one interrupted operation.\n"
        )
        recovery = "review/recovery"
        overlay = {"user_repo_path": str(pack)}
        from wairu.sessions.swarm_job_launch import _pin_roles

        with pytest.raises(ValueError, match="requires ungranted reader runes: wairu/plugins/files/read_file_lines"):
            _pin_roles({"wairu": {"grimoire": overlay}}, {"items": ["Read"], "role": recovery},
                       {"wairu/plugins/files/list_dir"})
    runtime = build_grimoire_runtime(overlay)
    versions = {role: bind_worker(runtime, role).sha256 for role in (ROLE, recovery)}
    items = {"behavior {{item}}": (ROLE, "Trace the changed behavior"),
             "interruption": (recovery, "Follow one interrupted operation")}
    tasks = {f"Check {item}": role for item, role in items.items()}

    class Reviews:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []

        def answer(self, body):
            system, user = body["messages"]
            expected = tasks[user["content"].removeprefix("Task: ")][1]
            assert expected in system["content"]
            assert all(marker not in system["content"] for _, marker in tasks.values() if marker != expected)
            if templated and expected == tasks["Check interruption"][1]:
                assert {tool["function"]["name"] for tool in body["tools"]} == {"read_file_lines"}
            return f"Verified {user['content']}. GOAL_COMPLETE"

    workspace = tmp_path / "work"
    workspace.mkdir()
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(script := Reviews()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if overlay:
            with Path(flags[1]).open("a") as settings:
                settings.write("\n[wairu.grimoire]\nuser_repo_path=" + json.dumps(overlay["user_repo_path"]) + "\n")
        command = ["--config", str(tmp_path / "wairu.toml"), "swarm", "run", "--request-id", REQUEST_ID,
                   "--model", f"deepseek:{replacement.MODEL}"]
        if templated:
            command.extend(["--template", "Check {{item}}", *[arg for item in items for arg in ("--item", item)]])
        else:
            command.extend(arg for task in tasks for arg in ("--task", task))
        selected = [("--member-role", f"{position}={role}@{versions[role]}")
                    for position, (role, _) in enumerate(tasks.values(), 1)]
        for choices in (selected, list(reversed(selected))):
            flags = [arg for choice in choices for arg in choice]
            code, expired, output, error = replacement.invoke(entry, [*command, *flags], env, workspace, 45)
            assert code == 0 and not expired, error.decode(errors="replace")
            report = json.loads(output)
            assert report["state"] == "completed" and report["submission_reused"] is (choices is not selected)
            assert [(member["role"]["id"], member["role"]["sha256"]) for member in report["members"]] == list(versions.items())
    assert len(script.requests) == 2 and not script.failures


@pytest.mark.parametrize(("changes", "reason"), [
    ({"member_models": ["deepseek:example", "deepseek/example"]}, "distinct"),
    ({"member_models": ["deepseek:example", "pool:review"]}, "exact INSTANCE:MODEL"),
    ({"items": ["one", "two"]}, "one fresh read-only"),
    ({"member_roles": ["role/a", "role/b"]}, "one fresh read-only"),
    ({"items": ["x" * (512 * 1024)]}, "exceeds 1 MiB"),
])
def test_comparison_submission_rejects_ambiguous_or_excessive_assignments(changes, reason):
    from wairu.sessions.swarm_submissions import validate_submission

    request = {"description": "Compare reviews", "prompt_template": "Review {{item}}", "items": ["a"],
               "compare_models": True, "member_models": ["deepseek:example", "deepseek:alternative"], **changes}
    with pytest.raises(ValueError, match=reason):
        validate_submission(request)


def test_operator_swarm_allows_identical_tasks_with_separate_writable_worktrees():
    from wairu.sessions.swarm_submissions import validate_submission

    request = {"description": "Compare engines", "prompt_template": "{{item}}",
               "items": ["Repair the fixture", "Repair the fixture", "Review a separate fixture"]}
    first, second = "a" * 32, "b" * 32
    assignments = [first, second, None]
    result = validate_submission({**request, "member_worktrees": assignments})
    assert result["items"] == request["items"]
    assert result["member_worktrees"] == assignments

    with pytest.raises(ValueError, match="expanded worker prompts must be distinct"):
        validate_submission(request)
    for invalid in ([first, None, None], [first, first, None], [first, "unknown", None]):
        with pytest.raises(ValueError, match="expanded worker prompts must be distinct"):
            validate_submission({**request, "member_worktrees": invalid})


def test_operator_swarm_keeps_its_keyword_index_for_a_cold_mixed_followup(tmp_path):
    pytest.importorskip("openai")
    pytest.importorskip("semantiscan.indexing.passages")
    from benchmarks import replacement

    explorer = "wairu/subagents/roles/explore"
    explorer_readers = {"glob", "grep", "read_file_lines", "search_review_index"}
    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "checkpoint.py").write_text("def journal_checkpoint(): return 'original'\n")

    class IndexedReviews:
        def __init__(self):
            self.requests, self.failures = [], []
            self.lock = threading.Lock()
            self.generation = None
            self.followed = False

        def answer(self, body):
            messages = body["messages"]
            last = messages[-1]
            tools = {tool["function"]["name"] for tool in body.get("tools") or []}
            system = next(message["content"] for message in messages if message["role"] == "system")
            if "Trace the assigned behavior" in system:
                assert tools == explorer_readers
            else:
                assert "read_file" in tools
            continued = last["role"] == "user" and last["content"].startswith("Continue your previous review")
            if continued or (last["role"] == "user" and last["content"].startswith("Task: ")):
                assert "search_review_index" in tools
                if continued:
                    assert any(message["role"] == "tool" and self.generation in message["content"] for message in messages)
                    self.followed = True
                name = "follow-index" if continued else "index"
                return name, "search_review_index", {"query": "journal_checkpoint"}
            feedback = next(message for message in reversed(messages) if message["role"] == "tool")
            if feedback["tool_call_id"] in ("index", "follow-index"):
                assert "read_file_lines" in tools
                report = json.loads(feedback["content"])
                assert report["generation"] == self.generation
                [hit] = report["results"]
                assert hit["file_path"] == "checkpoint.py"
                return feedback["tool_call_id"] + "-read", "read_file_lines", hit["next_read"]
            assert json.loads(feedback["content"])["lines"] == ["1|def journal_checkpoint(): return 'original'"]
            return "Verified the original indexed source. GOAL_COMPLETE"

    script = IndexedReviews()
    manifest = tmp_path / "reviews.json"
    entry = Path(sys.executable).with_name("wairu")
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        config_path = tmp_path / "wairu.toml"

        def cli(*args, expected_status=0):
            status, expired, output, error = replacement.invoke(
                entry, ["--config", str(config_path), *args], env, workspace, 35,
            )
            assert not expired and status == expected_status, error.decode(errors="replace")
            return json.loads(output) if output else error.decode()

        build = ("index", "build", "--keyword-only", "--foreground", "--collection", "review")
        first = cli(*build)
        script.generation = first["generation"]
        manifest.write_text(json.dumps({
            "description": "Index review", "prompt_template": "Inspect {{item}}",
            "items": ["the definition", "its return value"], "model": f"deepseek:{replacement.MODEL}",
            "member_roles": [explorer, None],
        }))
        initial = cli("swarm", "run", "--manifest", str(manifest), "--code-index", "review", "--request-id", REQUEST_ID)
        assert initial["code_index_grant"]["generation"] == script.generation
        assert set(initial["members"][0]["role"]["reader_tools"]) == explorer_readers
        assert [row["state"] for row in initial["members"]] == ["completed", "completed"], [
            row.get("result", {}).get("error") for row in initial["members"]
        ]
        (workspace / "later.py").write_text("def journal_checkpoint(): return 'new'\n")
        latest = cli(*build)
        assert latest["generation"] != script.generation
        assert cli("swarm", "run", "--manifest", str(manifest), "--code-index", "review",
                   "--request-id", REQUEST_ID)["submission_reused"]

        prune = ("index", "prune", "--collection", "review", "--keep", "1")
        retained = {
            "generation": script.generation, "vector_index": False,
            "status": "retained_for_swarm_followup", "batch": initial["batch_id"],
        }
        assert cli(*prune, "--dry-run", "--discard-closed-swarm-retries")["generations"] == [retained]
        assert cli(*prune, "--dry-run", "--discard-saved-swarm-followups")["generations"] == [
            {"generation": script.generation, "vector_index": False, "status": "eligible"},
        ]
        current = cli(*build)
        report = cli(*prune, expected_status=1)
        assert report["status"] == "partial" and report["active_generation"] == current["generation"]
        assert report["generations"] == [
            retained,
            {"generation": latest["generation"], "vector_index": False, "status": "pruned", "keyword_removed": True},
        ]

        worker = initial["members"][0]["agent_id"]
        manifest.write_text(json.dumps({
            "description": "Follow-up", "prompt_template": "Inspect {{item}}", "items": ["one fresh concern"],
            "resume_agent_ids": {worker: "Check the saved result against the same index."},
            "model": f"deepseek:{replacement.MODEL}",
        }))
        refusal = cli(
            "swarm", "run", "--manifest", str(manifest),
            "--code-index", f"review@{current['generation']}", expected_status=2,
        )
        assert "original code index grant" in refusal, refusal
        assert len(script.requests) == 6
        mixed = cli("swarm", "run", "--manifest", str(manifest), "--request-id", FOLLOW_ID)
        assert mixed["code_index_grant"] == initial["code_index_grant"]
        assert [row["state"] for row in mixed["members"]] == ["completed", "completed"]
        assert mixed["members"][0]["agent_id"] == worker
        assert mixed["members"][0]["role"] == initial["members"][0]["role"]

        batch = initial["batch_id"]
        timeline = cli("swarm", "timeline", batch, "--member", "1")
        [search] = [row for row in timeline["worker_events"]
                    if row["kind"] == "tool.result" and row.get("tool") == "search_review_index"]
        [native_read] = [row for row in timeline["worker_events"]
                        if row["kind"] == "tool.result" and row.get("tool") == "read_file_lines"]
        turn, sequence = search["turn_id"], str(search["sequence"])
        path = tmp_path / "worker-search.json"
        exported = cli("swarm", "receipt", batch, turn, sequence, "--export-search", str(path))
        evidence = json.loads(path.read_text())
        assert exported["count"] == 1 and exported["sha256"] == evidence["sha256"]
        assert evidence["scope"]["generation"] == script.generation
        assert evidence["hits"][0]["excerpt"] == "def journal_checkpoint(): return 'original'"
        alternate = tmp_path / "reopened-search.json"
        assert cli("swarm", "receipt", batch, turn, sequence, "--export-search", str(alternate)) == exported
        assert alternate.read_bytes() == path.read_bytes()
        refusal = cli("swarm", "receipt", batch, turn, str(native_read["sequence"]),
                      "--export-search", str(tmp_path / "wrong-tool.json"), expected_status=2)
        assert "successful native search_review_index" in " ".join(refusal.split())

        preview = ("council", "run", "--question", "Review the retained result", "--option", "A", "--option", "B",
                   "--seat", f"reviewer=deepseek:{replacement.MODEL}", "--seat", f"operator=deepseek:{replacement.MODEL}",
                   "--preview-roster")
        selector = f"reviewer=swarm:{batch}/{turn}/{sequence}#1"
        direct = cli(*preview, "--cite-receipt", selector)["evidence_preview"]
        on_disk = cli(*preview, "--cite-receipt", f"reviewer={path}#1")["evidence_preview"]
        assert direct == on_disk
        refusal = cli(*preview, "--cite-receipt", f"reviewer=swarm:{mixed['batch_id']}/{turn}/{sequence}#1",
                      expected_status=2)
        assert "No matching recorded worker turn" in " ".join(refusal.split())
        (workspace / "checkpoint.py").write_text("def journal_checkpoint(): return 'changed'\n")
        refusal = cli(*preview, "--cite-receipt", selector, expected_status=2)
        assert "no longer matches" in refusal
    assert script.followed and not script.failures
    assert len(script.requests) == 12


@pytest.mark.parametrize(("guarded", "named"), [(False, False), (True, False), (False, True), (True, True)],
                         ids=["buffered", "guarded", "preset-buffered", "preset-guarded"])
def test_operator_swarm_reuses_submission_and_recovers_only_the_selected_worker(tmp_path, monkeypatch, guarded, named):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    workspace = tmp_path / "work"
    workspace.mkdir()
    (workspace / "alpha.txt").write_text("Alpha source\n")
    (workspace / "beta.txt").write_text("Beta source\n")
    manifest = tmp_path / "review.json"
    spec = {
        "description": "Direct review",
        "prompt_template": "Inspect {{item}} for review.",
        "items": ["alpha.txt", "beta.txt"],
    }
    script = DirectReviews(named)
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        config = tmp_path / "wairu.toml"
        prefix = ["-c", "from wairu.cli.main import main; main()", "--config", str(config), "swarm"]

        def cli(*args, ok=True, cwd=workspace):
            code, expired, output, error = fixture.invoke(sys.executable, [*prefix, *args], env, cwd, 35)
            assert not expired
            assert (code == 0) == ok, error.decode(errors="replace")
            return json.loads(output) if ok else error.decode(errors="replace")

        duplicate = tmp_path / "duplicate.json"
        duplicate.write_text('{"description":"a","description":"b"}')
        assert "Duplicate swarm manifest key" in cli("run", "--manifest", str(duplicate), ok=False)
        assert not script.requests and cli("list") == []

        options, selector = (), None
        if guarded:
            code, expired, output, error = fixture.invoke(
                sys.executable, [*prefix[:-1], "budget", "create", "--usd", "1", "--max-output-tokens", "320"],
                env, workspace, 20,
            )
            assert code == 0 and not expired, error.decode(errors="replace")
            options = ("--budget", json.loads(output)["budget_id"])
        preset_option = ()
        if named:
            no_preset = config.read_text() + (
                f'\n[providers.review-plain]\ntype="deepseek"\napi_key="{fixture.KEY}"\n'
                f'base_url="{endpoint}/plain/v1"\ndefault_model="{fixture.MODEL}"\nthinking="disabled"\n'
            )
            regression = (
                f'[wairu.swarm.presets.audit.workers.regression]\n'
                f'route="deepseek/{fixture.MODEL}?effort=max"\nrole="{ROLE}"\n'
            )
            plain = f'[wairu.swarm.presets.audit.workers.plain]\nroute="review-plain/{fixture.MODEL}?effort=high"\n'
            roster = plain + regression if guarded else regression + plain
            config.write_text(no_preset + '\n[wairu.swarm.presets.audit]\ndefault="regression"\n' + roster)
            [preset] = cli("presets", "audit")
            selector = f"audit@{preset['sha256']}"
            spec["member_workers"] = ["regression", "plain"]
            if guarded:
                spec["preset"] = selector
            else:
                preset_option = ("--preset", selector)
                manifest.write_text(json.dumps(spec))
                assert "Named workers require a swarm preset" in cli("run", "--manifest", str(manifest), ok=False)
            manifest.write_text(json.dumps({**spec, "model": f"deepseek/{fixture.MODEL}"}))
            assert "explicit model and role fields" in cli("run", "--manifest", str(manifest), *preset_option, ok=False)
            assert not script.requests and cli("list") == []
        else:
            spec.update(model=f"deepseek/{fixture.MODEL}", member_roles=[ROLE, None])
        manifest.write_text(json.dumps(spec))
        launch = ("run", "--manifest", str(manifest), "--request-id", REQUEST_ID, *preset_option, *options)
        with subprocess.Popen([sys.executable, *prefix, *launch], cwd=workspace, env=env, start_new_session=True,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                deadline = time.monotonic() + 30
                while not script.held.wait(.05):
                    if process.poll() is not None:
                        output, error = process.communicate()
                        pytest.fail((error or output).decode(errors="replace"))
                    assert time.monotonic() < deadline, script.failures
                [row] = journal.streams(str(workspace), "swarm")
                batch = row["id"]
                deadline = time.monotonic() + 20
                while (first := read_swarm(journal, str(workspace), batch))["members"][0]["state"] != "completed":
                    assert process.poll() is None and time.monotonic() < deadline
                    time.sleep(0.025)
                before = len(script.requests)
                readback = cli(*launch)
                assert readback["batch_id"] == batch and readback["submission_reused"]
                assert len(script.requests) == before == 4
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                _, error = process.communicate(timeout=10)
                script.release.set()
            assert process.returncode == -signal.SIGKILL, error.decode(errors="replace")

        if named:
            config.write_text(no_preset)
            manifest.write_text(json.dumps({**spec, "preset": selector}))
            readback = cli("run", "--manifest", str(manifest), "--request-id", REQUEST_ID, *options)
            assert readback["submission_reused"] and readback["worker_preset"] == preset
            assert [row["worker_profile"] for row in readback["members"]] == ["regression", "plain"]
            assert all(row["requested_route"]["destination_revision"] for row in readback["members"])
            config.write_text(no_preset.replace("/plain/v1", "/changed/v1"))
            assert "admitted worker destination changed" in cli(
                "resume", batch, "--generation", "1", "--member", "2", "--retry-unknown", ok=False,
            )
            assert cli("status", batch)["generation"] == 1
            config.write_text(no_preset)
            assert len(script.requests) == before

        manifest.write_text(json.dumps({**spec, "items": ["beta.txt", "alpha.txt"]}))
        assert "different swarm submission" in cli(*launch, ok=False)
        assert "Stale generation" in cli("resume", batch, "--generation", "2", "--member", "2", ok=False)
        assert "in this workspace" in cli("resume", batch, "--generation", "1", ok=False, cwd=tmp_path)
        assert len(script.requests) == before

        if named:
            # The first preset route served the completed sibling. Its key is
            # unavailable in this host, while the selected route is unchanged.
            config.write_text(no_preset.replace(
                f'[providers.deepseek]\napi_key="{fixture.KEY}"',
                '[providers.deepseek]\napi_key_env_var="OFFLINE_SWARM_SETTLED_KEY"',
            ))
        try:
            after = cli("resume", batch, "--generation", "1", "--member", "2", "--retry-unknown")
        finally:
            if named:
                config.write_text(no_preset)
        assert after["generation"] == 2 and after["state"] == "completed"
        assert after["members"][0] == first["members"][0]
        assert after["members"][1]["result"]["summary"] == "Verified beta.txt."
        if named:
            assert after["worker_preset"] == preset and after["members"][1]["worker_profile"] == "plain"
            assert after["members"][1]["requested_route"]["grant"].endswith("?effort=high")
            for request in script.requests:
                effort = "high" if request["path"].startswith("/plain/") else "max"
                assert request["body"].get("reasoning_effort") == effort
        assert len(script.requests) == before + 1 and len(set(script.beta_deliveries)) == 1
        usage = cli("usage", batch, "--attempts")
        assert usage["current_generation"] == 2 and usage["metered"] is guarded
        assert usage["usage_samples"] == 4
        assert {(row["member"], row["generation"]) for row in usage["attempts"]} == {(1, 1), (2, 1), (2, 2)}
        generations = cli("usage", batch, "--member", "2", "--generation", "2", "--attempts")
        assert generations["usage_samples"] == 1
        assert [(row["member"], row["generation"]) for row in generations["attempts"]] == [(2, 2)]
        if not guarded:
            assert usage["settled"] is None
            assert usage["states"]["unconfirmed"] == 1
        assert len(script.requests) == before + 1

        alpha = after["members"][0]["agent_id"]
        instruction = "Recheck your original evidence and keep attribution."
        if named:
            follow = ("follow", alpha, instruction, "--request-id", FOLLOW_ID)
            assert "in this workspace" in cli(*follow, ok=False, cwd=tmp_path)
            assert "nonempty instruction" in cli("follow", alpha, " ", ok=False)
            assert len(script.requests) == before + 1
            continued = cli(*follow)
            assert continued.get("budget_id") == after.get("budget_id")
            assert not continued["submission_reused"]
            config.write_text(config.read_text().replace(f'api_key="{fixture.KEY}"',
                                                         'api_key_env_var="OFFLINE_SWARM_FOLLOW_KEY"'))
            replay = cli(*follow)
            assert replay == {**continued, "submission_reused": True}
            assert "different swarm submission" in cli(
                "follow", alpha, "This is different", "--request-id", FOLLOW_ID, ok=False,
            )
        else:
            manifest.write_text(json.dumps({"description": "Continue alpha", "resume_agent_ids": {alpha: instruction}}))
            continued = cli("run", "--manifest", str(manifest), *options)
        [reviewer] = continued["members"]
        assert reviewer["agent_id"] == alpha and reviewer["role"] == after["members"][0]["role"]
        assert reviewer["result"]["summary"] == "Alpha follow-up verified."
        assert len(script.requests) == before + 2 and not script.failures
