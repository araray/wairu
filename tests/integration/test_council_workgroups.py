"""Qualify appointed voters through AVUI and real, budgeted council polls."""

import json
import shlex
import subprocess
import sys
from pathlib import Path
from threading import Lock
from uuid import uuid4

import pytest


def test_poll_opening_transaction_rechecks_the_workgroup_revision(tmp_path):
    from wairu.sessions.council_polls import poll_id, prepare_poll, require_poll_parent
    from wairu.sessions.council_workgroups import prepare_workgroup, read_workgroups, save_workgroup
    from wairu.sessions.journal import JournalWriter, SessionJournal

    journal, workspace, parent = SessionJournal(tmp_path / "journal"), str(tmp_path), uuid4().hex
    roster = [{"seat": name, "target": f"deepseek:{name}"} for name in ("first", "second", "third")]
    for tail, (kind, body) in enumerate([
        ("council.opened", {"roster": roster}), ("round.sealed", {}), ("council.closed", {}),
    ]):
        journal.append(stream=parent, workspace=workspace, parent="operator", category="council",
                       expected_tail=tail, command=kind, kind=kind, body=body)

    def appoint(names, revision):
        draft, seats, _ = prepare_workgroup(journal, workspace, parent, "audit", names, [], None, revision)
        return save_workgroup(journal, workspace, draft, seats, {}, revision)

    def plan_and_opening():
        question, options = "Which?", ["A", "B"]
        plan, seats, _ = prepare_poll(journal, workspace, parent, "later", question, options, [], workgroup="audit")
        return {"poll": plan, "question": question, "options": options, "seat_seconds": plan["seat_seconds"],
                "round_limit": 1, "order": "fixed", "pinned_seats": [seat.record() for seat in seats]}

    original = appoint(["first", "second"], 0)
    opening = plan_and_opening()
    writer = JournalWriter(journal, workspace, "operator", "council", poll_id(parent, "later"))
    replacement = appoint(["first", "third"], 1)
    assert appoint(["first", "second"], 0) == original
    assert read_workgroups(journal, workspace, parent, "audit") == replacement

    def open_poll(body):
        return journal.append(stream=writer.id, workspace=workspace, parent=writer.parent, category=writer.category,
                              expected_tail=0, command="open", kind="council.opened", body=body,
                              before_insert=lambda db: require_poll_parent(db, writer=writer, opened=body))

    with pytest.raises(ValueError, match="workgroup changed before the poll opened"):
        open_poll(opening)
    assert [row["id"] for row in journal.streams(workspace, "council")] == [parent]
    assert open_poll(plan_and_opening()) == 1


def test_workgroup_revisions_preserve_the_electorate_and_private_evidence(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    import wairu

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    reader_evidence = "Reader verification was recorded."
    private_evidence = "Skeptic independently verified the second check."
    (workspace / "checks.md").write_text(f"{reader_evidence}\n{private_evidence}\n", encoding="utf-8")
    for args in (("init",), ("add", "checks.md"), ("commit", "-m", "Record comparison")):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Fixture", "-c",
                        "user.email=fixture@example.invalid", *args], cwd=workspace, check=True, capture_output=True)
    audit_model = "deepseek-v4-pro"

    class Script:
        def __init__(self):
            self.lock = Lock()
            self.requests = []
            self.failures = []
            self.poll_models = []

        def answer(self, wire):
            brief = json.loads(next(row["content"] for row in wire["messages"] if row["role"] == "user"))
            model = wire["model"]
            if brief["question"] == "Which check should we trust?":
                self.poll_models.append(model)
                assert model in (fixture.MODEL, audit_model)
                assert private_evidence not in json.dumps(brief)
                expected = [reader_evidence] if model == fixture.MODEL else []
                assert [passage["text"].strip() for passage in brief["source_passages"]] == expected
            else:
                assert brief["question"] == "Do both checks exist?"
                assert model != audit_model
            return json.dumps({"choice": "B" if model == audit_model else "A", "rationale": "Compare the source.",
                               "strongest_objection": "The file may omit a check.", "verification": "Read both records."})

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", PYTHONPATH=str(Path(wairu.__file__).resolve().parents[1]))
        entry = Path(sys.executable).with_name("wairu")
        root = ["--config", str(tmp_path / "wairu.toml")]

        def invoke(*args, fail=False):
            status, timed_out, stdout, stderr = fixture.invoke(entry, [*root, *args], env, workspace, 35)
            assert not timed_out and (status != 0 if fail else status == 0), stderr.decode()
            return stderr.decode() if fail else json.loads(stdout)

        def cli(*args, fail=False):
            return invoke("council", *args, fail=fail)

        parent = cli("run", "--record", "--question", "Do both checks exist?", "--option", "A", "--option", "B",
                     "--seat", f"reader=deepseek/{fixture.MODEL}", "--seat", "skeptic=deepseek/deepseek-reasoner",
                     "--cite", "reader=checks.md:1-1", "--cite", "skeptic=checks.md:2-2")
        parent_id = parent["council_id"]
        budget = invoke("budget", "create", "--usd", "2", "--max-output-tokens", "120")["budget_id"]
        appointment = ["workgroup", parent_id, "audit", "--member", "reader", "--invite", f"auditor=deepseek/{audit_model}",
                       "--seat-role", "auditor=wairu/council/roles/verifier", "--budget", budget]
        launch = [str(entry), *root, "run", "--engine", "lite", "--tui-backend", "avui", "--session", "group-owner",
                  "--provider", "deepseek", "--model", fixture.MODEL]
        with Peer(launch, env, workspace, 50, tmp_path / "workgroup.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send((shlex.join(["/council", *appointment]) + "\r").encode())
            peer.terminal(b"deepseek:deepseek-v4-pro")
            peer.terminal(b"Role")
            peer.send(f"/council workgroups {parent_id}\r".encode())
            peer.terminal(b"[3] system")
            peer.terminal(b"revision 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=15) == 0
        [group] = cli("workgroups", parent_id)
        assert group["revision"] == 1 and group["members"] == ["reader"] and group["invited"] == ["auditor"]
        assert group["seats"][1]["destination_revision"] and group["budget"] == budget
        assert not script.poll_models
        assert "unused in the parent" in cli("workgroup", parent_id, "wrong", "--member", "reader",
                                             "--invite", f"skeptic=deepseek/{audit_model}", fail=True)

        def poll_args(name):
            return ["poll", parent_id, name, "--question", "Which check should we trust?", "--option", "A", "--option", "B",
                    "--workgroup", "audit", "--reuse-evidence"]

        args = poll_args("first-check")
        preview = cli(*args, "--preview")
        plan = preview["poll"]
        assert [row["name"] for row in plan["voters"]] == ["reader", "auditor"]
        assert len(preview["source_grants"]["reader"]) == 1 and preview["source_grants"]["auditor"] == []
        assert plan["workgroup"]["sha256"] == group["sha256"] and plan["budget"] == budget
        assert "workgroup or individual voters" in cli(*args, "--voter", "reader", "--preview", fail=True)
        args2 = poll_args("second-check")
        prepared = cli(*args2, "--preview")["poll"]
        assert script.poll_models == [] and cli("polls", parent_id) == []
        first = cli(*args, "--expect-plan", plan["sha256"])
        assert first["poll"] == plan and first["votes"] == {"A": 1, "B": 1}
        assert first["voter_roles"]["auditor"]["id"] == "wairu/council/roles/verifier"
        assert script.poll_models == [fixture.MODEL, audit_model]
        spend = invoke("budget", "show", budget, "--attempts")
        assert len(spend["attempts"]) == 2 and spend["settled"] > 0 and spend["held"] == 0
        assert all(attempt["state"] == "settled" for attempt in spend["attempts"])

        changed = cli("workgroup", parent_id, "audit", "--member", "skeptic", "--member", "reader", "--expect-revision", "1")
        assert changed["revision"] == 2 and changed["members"] == ["reader", "skeptic"] and changed["budget"] == budget
        assert cli("workgroups", parent_id, "audit", "--revision", "1") == group
        assert "Workgroup changed" in cli("workgroup", parent_id, "audit", "--member", "reader", "--invite",
                                          f"new-auditor=deepseek/{audit_model}", "--expect-revision", "1", fail=True)
        assert "differs from its preview" in cli(*args2, "--expect-plan", prepared["sha256"], fail=True)
        assert "different frozen" in cli(*args, fail=True)
        assert cli("show", parent_id) == parent
        assert cli("show", first["council_id"]) == first
        assert len(cli("polls", parent_id)) == 1 and script.poll_models == [fixture.MODEL, audit_model]
    assert not script.failures
