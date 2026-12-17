"""Close a council, attach scoped evidence, and reopen the recorded outcomes."""

import json
import shlex
import subprocess
import sys
from pathlib import Path
from threading import Lock

import pytest

from wairu.sessions.council import _vote


def test_requests_and_assessment_are_admitted_only_under_their_ballot_contract():
    ballot = {"choice": "A", "rationale": "Reason", "strongest_objection": "Objection", "verification": "Check"}
    request = {"kind": "source", "need": "A verified receipt.", "why": "The outcome is uncertain."}

    def vote(**fields):
        return {"status": "returned", "response": json.dumps({**ballot, **fields})}

    result = _vote(vote(evidence_requests=[request]), ["A", "B"], with_requests=True)
    assert result["status"] == "voted" and result["evidence_requests"] == [request] and result["ballot"] == ballot
    assert _vote(vote(evidence_requests=[request]), ["A", "B"])["status"] == "invalid_ballot"
    assert _vote(vote(evidence_requests=[request, request]), ["A", "B"], with_requests=True)["status"] == "invalid_ballot"
    assert _vote(vote(evidence_assessment="supported"), ["A", "B"], with_requests=True)["status"] == "invalid_ballot"
    result = _vote(vote(evidence_assessment="still_missing"), ["A", "B"], with_requests=True, can_assess=True)
    assert result["evidence_assessment"] == "still_missing"


def test_closed_council_requests_survive_unavailable_sources_and_link_scoped_polls(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    weak = "The checks were planned."
    strong = "Both named verification checks passed."
    (workspace / "checks.md").write_text(f"{weak}\n{strong}\n", encoding="utf-8")

    def git(*args):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Fixture", "-c",
                        "user.email=fixture@example.invalid", *args], cwd=workspace, check=True, capture_output=True)

    git("init")
    git("add", "checks.md")
    git("commit", "-m", "Scoped verification")
    need = "Show the results of both verification checks."
    why = "The checks determine whether the proposal is ready."

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []
            self.followups = []

        def answer(self, wire):
            system = next(row["content"] for row in wire["messages"] if row["role"] == "system")
            brief = json.loads(next(row["content"] for row in wire["messages"] if row["role"] == "user"))
            assert '"evidence_requests"' in system
            reader = wire["model"] == fixture.MODEL
            ballot = {"choice": "A", "rationale": "Start here.", "strongest_objection": "Coverage.",
                      "verification": "Review the verification record."}
            if brief["question"] == "Is the proposal ready?":
                if reader:
                    ballot["evidence_requests"] = [{"kind": "verification", "need": need, "why": why}]
                return json.dumps(ballot)
            self.followups.append((brief["question"], reader))
            if reader:
                assert brief["evidence_request"]["need"] == need
                [source] = brief["source_passages"]
                text = source["text"].strip()
                assert text in (weak, strong)
                ballot["evidence_assessment"] = "supported" if text == strong else "still_missing"
            else:
                assert "evidence_request" not in brief and brief["source_passages"] == []
                assert need not in json.dumps(brief)
            return json.dumps(ballot)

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

        memo = cli("run", "--evidence-requests", "--question", "Is the proposal ready?", "--option", "A", "--option", "B",
                   "--seat", f"reader=deepseek/{fixture.MODEL}", "--seat", "skeptic=deepseek/deepseek-reasoner")
        parent = memo["council_id"]
        [row] = memo["evidence_requests"]
        identity = row["id"]
        assert row["seat"] == "reader" and row["kind"] == "verification"
        [pending] = cli("requests", parent)
        assert pending["state"] == "open"

        def poll_args(name):
            return ["poll", parent, name, "--answer-request", identity, "--question", "Does the evidence suffice?",
                    "--option", "A", "--option", "B"]

        assert "Missing cited source" in cli(*poll_args("absent"), "--cite", "reader=unavailable.md:1-1", fail=True)
        assert "Grant at least one fresh passage" in cli(*poll_args("wrong-seat"), "--cite", "skeptic=checks.md:1-1", fail=True)
        assert script.followups == [] and cli("polls", parent) == [] and cli("requests", parent) == [pending]

        weak_args = [*poll_args("planned"), "--cite", "reader=checks.md:1-1"]
        preview = cli(*weak_args, "--preview")
        assert preview["poll"]["answer_request"]["request"]["id"] == identity
        assert preview["source_grants"]["skeptic"] == [] and not script.followups
        assert all(seat["destinations"] for seat in preview["poll"]["voters"])
        # Changing the configured destination cannot admit this frozen poll.
        profile = tmp_path / "wairu.toml"
        saved_profile = profile.read_text()
        profile.write_text(saved_profile.replace(f"{endpoint}/v1", f"{endpoint}/different"))
        try:
            problem = cli(*weak_args, "--expect-plan", preview["poll"]["sha256"], fail=True)
            assert "configured routes changed" in problem
            assert not script.followups and cli("polls", parent) == []
        finally:
            profile.write_text(saved_profile)
        launch = [str(entry), *root, "run", "--engine", "lite", "--tui-backend", "avui", "--session", "request-owner",
                  "--provider", "deepseek", "--model", fixture.MODEL]
        with Peer(launch, env, workspace, 50, tmp_path / "request.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/council requests {parent}\r".encode())
            peer.terminal(need.encode())
            peer.send((shlex.join(["/council", *weak_args, "--expect-plan", preview["poll"]["sha256"]]) + "\r").encode())
            peer.terminal(b"Evidence assessment")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        [observed] = cli("requests", parent)
        assert observed["state"] == "still_missing"
        assert observed["followups"][0]["council_id"] == preview["council_id"]

        answered = cli(*poll_args("verified"), "--cite", "reader=checks.md:2-2")
        [final] = cli("requests", parent)
        assert final["state"] == "supported"
        assert [r["state"] for r in final["followups"]] == ["still_missing", "supported"]
        assert final["followups"][-1]["packet_sha256"] == answered["poll"]["packet_sha256"]
        assert len(script.followups) == 4
    assert not script.failures
