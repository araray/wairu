"""Exercise named, frozen elections through the console and admitted council journal."""

import json
import shlex
import subprocess
import sys
from pathlib import Path
from threading import Event, Lock

import pytest


def test_poll_reusing_evidence_preserves_the_parent_rationale_requirement(tmp_path):
    pytest.importorskip("semantiscan.indexing.passages")
    from types import SimpleNamespace

    import wairu
    from benchmarks import replacement

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "evidence.md"
    source.write_text("The cancellation check passed.\nA production trial is still open.\n")
    parent_question = "What does the cancellation test establish?"
    child_question = "Does the evidence support the next check?"

    def answer(wire):
        brief = json.loads(next(row["content"] for row in wire["messages"] if row["role"] == "user"))
        [passage] = brief["source_passages"]
        ballot = {"choice": "A", "rationale": "The check supports A.",
                  "strongest_objection": "The source is narrow.", "verification": "Repeat the test."}
        if brief["question"] == parent_question:
            ballot["citations"] = [{"field": "rationale", "entry_id": passage["entry_id"], "line": 1}]
        else:
            assert brief["question"] == child_question
            assert "replaced" not in json.dumps(passage)
            assert [row["line"] for row in passage["lines"]] == [1]
        return json.dumps(ballot)

    script = SimpleNamespace(lock=Lock(), requests=[], failures=[], answer=answer)
    with replacement.serve(script) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        entry = Path(sys.executable).with_name("wairu")
        root = ["--config", str(tmp_path / "wairu.toml"), "council"]

        def cli(*args, expected=0):
            code, expired, out, err = replacement.invoke(entry, [*root, *args], env, workspace, 35)
            assert not expired and code == expected, (out, err, script.failures)
            return json.loads(out)

        parent = cli("run", "--record", "--question", parent_question, "--option", "A", "--option", "B",
                     "--seat", f"reader=deepseek:{replacement.MODEL}", "--seat", "skeptic=deepseek:deepseek-reasoner",
                     "--cite", "reader=evidence.md:1-1", "--cite", "skeptic=evidence.md:2-2",
                     "--source-workspace", "--require-citations", "--line-citations")
        assert parent["votes"] == {"A": 2, "B": 0}
        args = ("poll", parent["council_id"], "confirm", "--question", child_question,
                "--option", "A", "--option", "B", "--reuse-evidence")
        preview = cli(*args, "--preview")
        assert preview["poll"]["citation_policy"] == parent["citation_policy"]
        assert preview["poll"]["line_citations"] is True
        assert len(script.requests) == 2
        source.write_text("The live evidence was replaced after admission.\n")
        launch = (*args, "--expect-plan", preview["poll"]["sha256"])
        child = cli(*launch, expected=1)
        assert child["status"] == "unresolved" and child["recommendation"] is None
        assert child["votes"] == {"A": 0, "B": 0}
        assert {row["completion_issue"] for row in child["seats"]} == {"citation_required"}
        assert child["citation_policy"] == parent["citation_policy"]
        kept = cli("show", child["council_id"])
        assert kept["seats"] == child["seats"]
        assert cli(*launch, expected=1)["seats"] == kept["seats"]
        assert len(script.requests) == 4 and not script.failures


def test_named_poll_keeps_the_original_electorate_and_read_scope_across_restart(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    private = "Only the excluded observer may read this passage."
    allowed = "The reader may use this verification passage."
    (workspace / "evidence.md").write_text(f"{allowed}\n{private}\n", encoding="utf-8")

    def git(*args):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Fixture", "-c",
                        "user.email=fixture@example.invalid", *args],
                       cwd=workspace, check=True, capture_output=True)

    git("init")
    git("add", "evidence.md")
    git("commit", "-m", "Scoped evidence")
    parent_question = "What should the review cover?"
    child_question = "Which verification should the workgroup run first?"
    stopped, release = Event(), Event()

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []
            self.child_models = []

        def answer(self, wire):
            brief = json.loads(next(row["content"] for row in wire["messages"] if row["role"] == "user"))
            reply = json.dumps({
                "choice": "A", "rationale": "Start with the strongest verification.",
                "strongest_objection": "The other option might be faster.", "verification": "Run the selected check.",
            })
            if brief["question"] == parent_question:
                return reply
            assert brief["question"] == child_question
            assert "previous_round" not in brief and "earlier_ballots" not in brief
            text = json.dumps(brief, ensure_ascii=False)
            assert private not in text and "observer-model" != wire["model"]
            model = wire["model"]
            assert (allowed in text) == (model == fixture.MODEL)
            self.child_models.append(model)
            if model == "deepseek-reasoner" and self.child_models.count(model) == 1:
                def hold():
                    stopped.set()
                    release.wait(25)
                    return reply

                return hold
            return reply

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        entry = Path(sys.executable).with_name("wairu")
        root = ["--config", str(tmp_path / "wairu.toml")]

        def cli(*args, fail=False):
            status, timed_out, stdout, stderr = fixture.invoke(entry, [*root, "council", *args], env, workspace, 35)
            assert not timed_out and (status != 0 if fail else status == 0), stderr.decode()
            return stderr.decode() if fail else json.loads(stdout)

        parent = cli(
            "run", "--record", "--question", parent_question, "--option", "A", "--option", "B",
            "--seat", f"reader=deepseek/{fixture.MODEL}", "--seat", "skeptic=deepseek/deepseek-reasoner",
            "--seat", "observer=deepseek/observer-model", "--seat-role", "reader=wairu/council/roles/verifier",
            "--cite", "reader=evidence.md:1-1", "--cite", "observer=evidence.md:2-2",
        )["council_id"]
        args = [
            "poll", parent, "verify-first", "--question", child_question, "--option", "A", "--option", "B",
            "--voter", "skeptic", "--voter", "reader", "--reuse-evidence",
        ]
        preview = cli(*args, "--preview")
        child, plan = preview["council_id"], preview["poll"]
        assert [row["name"] for row in plan["voters"]] == ["reader", "skeptic"]
        assert list(plan["roles"]) == ["reader"]
        assert not preview["source_grants"]["skeptic"] and "observer" not in preview["source_grants"]
        assert cli("polls", parent) == [] and script.child_models == []
        assert "from the parent council" in cli(*args, "--voter", "outsider", "--preview", fail=True)
        (workspace / "evidence.md").write_text("The working copy changed after the parent vote.\n", encoding="utf-8")

        args.extend(["--expect-plan", plan["sha256"]])
        launch = [str(entry), *root, "run", "--engine", "lite", "--tui-backend", "avui", "--session", "poll-owner",
                  "--provider", "deepseek", "--model", fixture.MODEL]
        try:
            with Peer(launch, env, workspace, 50, tmp_path / "cut.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send((shlex.join(["/council", *args, "--preview"]) + "\r").encode())
                peer.terminal(b"source passages 1")
                assert not script.child_models
                peer.send((shlex.join(["/council", *args]) + "\r").encode())
                assert stopped.wait(30), f"The second voter was never dispatched: {script.failures}"
                peer.kill()
        finally:
            release.set()
        pending = cli("show", child)
        assert pending["status"] == "incomplete" and pending["poll"] == plan
        assert cli("polls", parent)[0]["state"] == "open"
        retry_at = pending["through_seq"]
        with Peer(launch, env, workspace, 50, tmp_path / "reopen.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/council resume {child} --retry-unknown-at {retry_at}\r".encode())
            peer.terminal(b"Start with the strongest verification.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        report = cli("show", child)
        assert report["poll"] == plan
        assert {row["seat"] for row in report["seats"]} == {"reader", "skeptic"}
        assert report["votes"] == {"A": 2, "B": 0}
        assert script.child_models == [fixture.MODEL, "deepseek-reasoner", "deepseek-reasoner"]
        assert cli("polls", parent)[0]["state"] == "closed"
        assert cli(*args)["votes"] == report["votes"]
        assert len(script.child_models) == 3
        assert "different frozen question" in cli(*args[:-2], "--voter", "observer", fail=True)
        changed = args[:-2]
        changed[changed.index(child_question)] = "Can the old name be reused for a different decision?"
        assert "different frozen question" in cli(*changed, fail=True)

        status, timed_out, stdout, stderr = fixture.invoke(
            entry, [*root, "budget", "create", "--usd", "2", "--max-output-tokens", "100"], env, workspace, 35,
        )
        assert not timed_out and status == 0, stderr.decode()
        budget = json.loads(stdout)["budget_id"]
        budgeted = cli("poll", parent, "verify-budgeted", *args[3:-2], "--budget", budget)
        assert budgeted["votes"] == {"A": 2, "B": 0}
        assert budgeted["poll"]["budget"] == budget
        assert all(row["destination_revision"] for row in budgeted["seats"])
        assert script.child_models[-2:] == [fixture.MODEL, "deepseek-reasoner"]
    assert not script.failures
