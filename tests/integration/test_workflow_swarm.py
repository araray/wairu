"""Qualify workflow review batches through the installed CLI and native SDK."""

import json
import os
import signal
import sys
import threading
from pathlib import Path

import pytest

import wairu
from wairu.sessions.journal import contract_digest

RITUAL = """\
id: team/review
steps:
  - id: review
    wairu:
      tool: swarm.review
      arguments:
        description: Independent review
        prompt_template: Read your assigned file {{item}} and summarize.
        items: [left.txt, right.txt]
      exports: [batch, count, text]
  - id: save
    wairu:
      tool: files.patch_file
      arguments:
        path: report.txt
        old_string: Pending
        new_string: {step: review, output: text}
"""

CLI = """\
import asyncio
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter
from wairu.sessions.swarm_receipts import read_swarm

record = JournalWriter.record
async def interrupt(self, command, kind, body, **kwargs):
    cut = os.getenv("SWARM_CUT")
    if cut == "in_flight" and kind == "member.result" and body["ordinal"] == 2:
        async with asyncio.timeout(10):
            while read_swarm(self.journal, self.workspace, self.id)["members"][0]["state"] != "completed":
                await asyncio.sleep(0.01)
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == "after_seal" and kind == "step.finished" and body.get("step") == "review":
        os.killpg(os.getpid(), signal.SIGKILL)
    if cut == "after_discovery" and kind == "step.approval_requested" and body.get("step") == "review":
        os.killpg(os.getpid(), signal.SIGKILL)
    await record(self, command, kind, body, **kwargs)

JournalWriter.record = interrupt
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
def test_workflow_swarm_reuses_native_reviews_and_checks_file_scope(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []
            self.started = set()
            self.parallel = threading.Event()

        def answer(self, body):
            messages = body["messages"]
            assignment = next(row["content"] for row in messages if row["role"] == "user")
            own, other = ("left", "right") if "left.txt" in assignment else ("right", "left")
            if (
                f"{own}.txt" not in assignment
                or not body.get("stream")
                or not body.get("stream_options", {}).get("include_usage")
                or body.get("model") != fixture.MODEL
                or body.get("max_tokens") != 50
                or [tool["function"]["name"] for tool in body.get("tools", [])]
                != ["read_file_lines"]
            ):
                raise ValueError("The reviewer did not use its approved route and reader")
            feedback = {
                row["tool_call_id"]: row["content"] for row in messages if row["role"] == "tool"
            }
            if feedback:
                if (
                    own.upper() + "_SCOPE" not in feedback.get("own", "")
                    or other.upper() + "_SCOPE" in str(feedback)
                    or "only its assigned" not in feedback.get("cross", "")
                ):
                    raise ValueError(f"The native tool feedback crossed its assignment: {feedback}")
                return f"{own.capitalize()} finding. GOAL_COMPLETE"
            self.started.add(own)
            if len(self.started) == 2:
                self.parallel.set()

            def calls():
                if not self.parallel.wait(10):
                    raise ValueError("The other reviewer failed to start concurrently")
                return [
                    ("cross", "read_file_lines", {"path": f"{other}.txt"}),
                    ("own", "read_file_lines", {"path": f"{own}.txt"}),
                ]

            return calls

    root = tmp_path / "workspace"
    root.mkdir()
    left = root / "left.txt"
    left.write_text("LEFT_SCOPE\n")
    (root / "right.txt").write_text("RIGHT_SCOPE\n")
    report = root / "report.txt"
    report.write_text("Pending\n")
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (overlay / "rituals" / "review.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")
        enrolled_config = config.read_text()

        def cli(*args, status=0, cut=None):
            child = {**env, **({"SWARM_CUT": cut} if cut else {})}
            code, expired, stdout, stderr = fixture.invoke(
                harness, ["--config", str(config), *args], child, root, 45
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout) if stdout else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        cli("workflow", "plan", "team/review", status=2)

        def offer_review():
            run = cli(
                "workflow",
                "open",
                "team/review",
                "--model-route",
                f"deepseek/{fixture.MODEL}",
                "--budget",
                budget,
                "--model-tokens",
                "50",
            )["id"]
            record = cli("workflow", "run", run)["steps"]["review"]
            assert record["state"] == "awaiting_approval"
            assert [row["path"] for row in record["request"]["review"]["files"]] == [
                str(left),
                str(root / "right.txt"),
            ]
            cli("workflow", "decide", run, record["approval"], "approve")
            return run, record["call_id"]

        run, batch = offer_review()
        assert not script.requests and report.read_text() == "Pending\n"
        cli("workflow", "run", run, cut="in_flight", status=-signal.SIGKILL)
        first = cli("swarm", "status", batch)
        assert first["workflow"] == {"run": run, "step": "review"}
        assert "steering" not in first
        assert first["generation"] == 1 and [m["state"] for m in first["members"]] == [
            "completed",
            "started",
        ]
        assert len(script.requests) == 4 and not script.failures
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(attempts) == 4 and all(row["state"] == "settled" for row in attempts)
        assert all(row["owner"].startswith(f"swarm/{batch}/generation/1/") for row in attempts)

        cli("workflow", "run", run, cut="after_seal", status=-signal.SIGKILL)
        second = cli("swarm", "status", batch)
        assert second["generation"] == 2
        assert [m.get("generation", 1) for m in second["members"]] == [1, 2]
        config.write_text(enrolled_config.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
        recovered = cli("workflow", "run", run)
        result = recovered["steps"]["review"]
        assert result["state"] == "succeeded" and result["recovery"] == "sealed_swarm"
        assert result["outputs"]["batch"] == batch and result["outputs"]["count"] == 2
        members = json.loads(result["outputs"]["text"])
        assert [row["item"] for row in members] == ["left.txt", "right.txt"]
        assert [row["summary"] for row in members] == ["Left finding.", "Right finding."]
        assert all(len(row["read_receipts"]) == 1 and row["ok"] for row in members)
        assert len(script.requests) == 4 and not script.failures
        assert cli("budget", "show", budget, "--attempts")["attempts"] == attempts

        config.write_text(enrolled_config)
        patch = recovered["steps"]["save"]
        assert patch["state"] == "awaiting_approval" and report.read_text() == "Pending\n"
        cli("workflow", "decide", run, patch["approval"], "approve")
        assert cli("workflow", "run", run)["state"] == "completed"
        assert json.loads(report.read_text()) == members

        stale, batch = offer_review()
        left.write_text("Changed after approval.\n")
        refused = cli("workflow", "run", stale, status=1)
        assert refused["steps"]["review"]["reason"] == "approved_request_changed"
        assert refused["steps"]["save"]["reason"] == "dependency_unsatisfied"
        cli("swarm", "status", batch, status=2)
        assert len(script.requests) == 4


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
def test_workflow_discovery_freezes_roster_before_approval(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            messages = body["messages"]
            assignment = next(row["content"] for row in messages if row["role"] == "user")
            assert "src/first.txt" in assignment and "late.txt" not in assignment
            assert [tool["function"]["name"] for tool in body["tools"]] == ["read_file_lines"]
            feedback = [row["content"] for row in messages if row["role"] == "tool"]
            if feedback:
                assert "FIRST_FILE" in feedback[0]
                return "First finding. GOAL_COMPLETE"
            return [("read", "read_file_lines", {"path": "src/first.txt"})]

    root = tmp_path / "workspace"
    source = root / "src"
    source.mkdir(parents=True)
    first = source / "first.txt"
    first.write_text("FIRST_FILE\n")
    (root / "report.txt").write_text("Pending\n")
    overlay = tmp_path / "grimoire"
    (overlay / "rituals").mkdir(parents=True)
    (overlay / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    ritual = RITUAL.replace(
        "steps:\n",
        "steps:\n  - id: roster\n    wairu:\n      tool: files.glob\n"
        "      arguments: {path: src, pattern: '**/*.txt'}\n      exports: [files, count]\n",
    ).replace("items: [left.txt, right.txt]", "items: {step: roster, output: files}")
    (overlay / "rituals" / "review.ritual.yaml").write_text(ritual)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n")

        def cli(*args, status=0, cut=None):
            child = {**env, **({"SWARM_CUT": cut} if cut else {})}
            code, expired, stdout, stderr = fixture.invoke(
                harness, ["--config", str(config), *args], child, root, 45
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout) if stdout else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        authority = (
            "--model-route",
            f"deepseek/{fixture.MODEL}",
            "--budget",
            budget,
            "--jobs",
            "2",
        )
        plan = cli("workflow", "plan", "team/review", *authority)
        assert plan["version"] == 7 and plan["steps"][1]["needs"] == ["roster"]
        run = cli("workflow", "open", "team/review", *authority, "--expect", plan["sha256"])["id"]
        cli("workflow", "run", run, cut="after_discovery", status=-signal.SIGKILL)
        roster = cli("workflow", "show", run)["steps"]["roster"]
        assert roster["outputs"] == {"files": ["src/first.txt"], "count": 1}

        late = source / "late.txt"
        late.write_text("LATE_FILE\n")
        offer = cli("workflow", "run", run)["steps"]["review"]
        assert offer["state"] == "awaiting_approval"
        assert offer["request"]["review"]["discovery"] == {
            "step": "roster",
            "call_id": roster["call_id"],
            "roster_sha256": contract_digest(["src/first.txt"]),
        }
        assert [row["path"] for row in offer["request"]["review"]["files"]] == [str(first)]
        assert script.requests == []
        cli("workflow", "decide", run, offer["approval"], "approve")
        cli("workflow", "run", run, cut="after_seal", status=-signal.SIGKILL)
        recovered = cli("workflow", "run", run)["steps"]
        review = recovered["review"]
        assert review["state"] == "succeeded" and review["recovery"] == "sealed_swarm"
        assert review["outputs"]["count"] == 1 and recovered["roster"] == roster
        (member,) = json.loads(review["outputs"]["text"])
        assert member["summary"] == "First finding." and len(member["read_receipts"]) == 1
        assert len(script.requests) == 2 and not script.failures
        assert recovered["save"]["state"] == "awaiting_approval"

        stale = cli("workflow", "open", "team/review", *authority)["id"]
        stale_offer = cli("workflow", "run", stale)["steps"]["review"]
        assert stale_offer["request"]["arguments"]["items"] == ["src/first.txt", "src/late.txt"]
        cli("workflow", "decide", stale, stale_offer["approval"], "approve")
        first.write_text("CHANGED\n")
        refused = cli("workflow", "run", stale, status=1)["steps"]["review"]
        assert refused["state"] == "failed" and refused["reason"] == "approved_request_changed"
        assert len(script.requests) == 2 and not script.failures
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(attempts) == 2 and all(row["state"] == "settled" for row in attempts)
