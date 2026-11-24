"""A native out-of-scope finding survives an interrupted Tower worker."""

import hashlib
import json
import os
import signal
import sys
from pathlib import Path
from threading import Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.journal import SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower import Tower
from wairu.sessions.tower_findings import (
    FINDING_CATEGORY,
    list_findings,
    show_finding,
    triage_finding,
)
from wairu.sessions.tower_missions import batch_status, preview_launch
from wairu.sessions.tower_timeline import inspect_tower_timeline
from wairu.sessions.worktrees import Worktrees

_CUT = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def after_filing(self, command, kind, body, **kwargs):
    sequence = await record(self, command, kind, body, **kwargs)
    if (kind == 'tool.result' and body['result']['tool_name'] == 'tower_finding'
            and body['result']['call_id'] == 'finding' and body['result']['success']):
        os.killpg(os.getpid(), signal.SIGKILL)
    return sequence

JournalWriter.record = after_filing
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery after a real process cut")
def test_installed_tower_finding_keeps_its_native_receipt_git_evidence_and_owner_decisions(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    origin = repo(tmp_path / "source")
    manifest = origin / "missions.json"
    monkeypatch.chdir(origin)
    title = "Preserve listed item order"

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.initial, self.adopted, self.inbox = 0, [], None

        def answer(self, body):
            messages = body["messages"]
            user = next(row["content"] for row in messages if row["role"] == "user")
            tools = {row["function"]["name"] for row in body.get("tools", [])}
            if "Mission handler" in user:
                if inbox := fixture.native_feedback(messages, "inbox"):
                    self.inbox = json.loads(inbox[-1][1])
                    return "Follow-up scoped. GOAL_COMPLETE"
                assert "tower_findings_inbox" in tools and title not in user
                return "inbox", "tower_findings_inbox", {}
            if "Mission reporter" not in user:
                assert not {"tower_finding", "tower_findings_inbox"} & tools
                return "Owner conversation ready."
            assert "tower_finding" in tools and "run_command" not in tools
            if feedback := fixture.native_feedback(messages, "note"):
                self.adopted.append(json.loads(feedback[-1][1]))
                return "Finished with findings. GOAL_COMPLETE"
            if feedback := fixture.native_feedback(messages, "finding"):
                self.adopted.append(json.loads(feedback[-1][1]))
                return "note", "tower_finding", {"kind": "idea", "title": "Other follow-up", "details": "A design note."}
            report = {"kind": "bug", "severity": "high", "title": title, "details": "Two items switch order.",
                      "suggestion": "Keep original insertion order.", "path": "right.txt", "line": 1}
            if rejected := fixture.native_feedback(messages, "invalid"):
                assert "repository-relative" in rejected[-1][1]
                return "finding", "tower_finding", report
            self.initial += 1
            return "invalid", "tower_finding", {**report, "path": "../right.txt"}

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, origin))
        base = tower.set_mode(True)["head"]
        reporter = tower.assign(tmp_path / "reporter", ["left.txt"])
        handler = tower.assign(tmp_path / "handler", ["right.txt"])
        ledger = BudgetLedger(journal, str(origin))
        budget = ledger.create(1_000_000_000, 320)
        manifest.write_text(json.dumps({"budget": budget, "missions": [
            {"id": "reporter", "assignment": reporter["assignment"], "route": f"deepseek:{fixture.MODEL}",
             "objective": "Look for an issue while working on left.txt."},
        ]}))
        preview = preview_launch(tower, manifest)
        blob = git(origin, "rev-parse", f"{base}:right.txt")
        (origin / "right.txt").write_text("Owner's uncommitted copy.\n")
        options = ["--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer([sys.executable, "-B", "-c", _CUT, *options], env, origin, 55, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower launch missions.json --apply {preview.sha256}\r".encode())
            peer.terminal(f"Starting Tower batch {preview.batch}".encode())
            assert peer.process.wait(timeout=45) == -signal.SIGKILL

        filed, cursor = list_findings(tower)
        [finding] = filed
        identifier = finding["id"]
        assert cursor is None and model.initial == 1 and model.adopted == []
        assert finding["source"]["head"] == base and finding["source"]["generation"] == 1
        assert finding["source"]["batch"] == preview.batch and finding["source"]["call"] == "finding"
        assert finding["evidence"] == {"path": "right.txt", "line": 1, "within_assignment": False, "blob": blob,
                                       "line_sha256": hashlib.sha256(b"base").hexdigest()}
        assert len(journal.events(str(origin), "swarm-turn", finding["source"]["turn"])) > 0
        assert len(ledger.status(budget, attempts=True)["attempts"]) == 2

        with Peer([str(entry), *options], env, origin, 75, tmp_path / "triage.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower findings show {identifier}\r".encode())
            peer.terminal(b"outside reporting scope")
            peer.send(f"/tower resume {preview.batch} --generation 1\r".encode())
            peer.terminal(b"Finished with findings.")
            assert batch_status(tower, preview.batch)[1]["members"][0]["state"] == "completed"
            assert model.initial == 1 and len(model.adopted) == 2 and model.adopted[0]["id"] == identifier
            assert len(journal.streams(tower.workspace, FINDING_CATEGORY)) == 2
            peer.send(f"/tower findings route {identifier} {reporter['assignment']} --at 1\r".encode())
            peer.terminal(b"that owns the finding path")
            destination = handler["assignment"]
            peer.send(f"/tower findings route {identifier} {destination} --at 1\r".encode())
            peer.terminal("routed · revision 2".encode())
            manifest.write_text(json.dumps({"budget": budget, "missions": [
                {"id": "handler", "assignment": destination, "route": f"deepseek:{fixture.MODEL}",
                 "objective": "Review the reports routed to this assignment."},
            ]}))
            handed_off = preview_launch(tower, manifest)
            peer.send(f"/tower launch missions.json --apply {handed_off.sha256}\r".encode())
            peer.terminal(b"Follow-up scoped.")
            assert model.inbox["assignment"] == destination
            [routed] = model.inbox["findings"]
            assert (routed["id"], routed["revision"], routed["head"], routed["details"]) == (
                identifier, 2, base, finding["details"],
            )
            peer.send(f"/tower findings resolve {identifier} {base} --at 1 --reason premature\r".encode())
            peer.terminal(b"finding changed")
            peer.send(f"/tower findings resolve {identifier} {base} --at 2 --reason premature\r".encode())
            peer.terminal(b"already integrated into its target")
            assert show_finding(tower, identifier)["revision"] == 2
            assert (origin / "right.txt").read_text() == "Owner's uncommitted copy.\n"
            assert (Path(reporter["path"]) / "right.txt").read_text() == "base\n"
            assert (Path(handler["path"]) / "right.txt").read_text() == "base\n"
            git(origin, "add", "right.txt")
            git(origin, "commit", "-qm", "integrated order fix")
            head = git(origin, "rev-parse", "HEAD")
            resolve = f"/tower findings resolve {identifier} {head} --at 2 --reason 'Order fix integrated'\r".encode()
            peer.send(resolve)
            peer.terminal("resolved · revision 3".encode())
            note = model.adopted[-1]["id"]
            peer.send(f"/tower findings dismiss {note} --at 1 --reason 'Duplicate idea'\r".encode())
            peer.terminal("dismissed · revision 2".encode())
            peer.send(b"Can I still talk to the owner session?\r")
            peer.terminal(b"Owner conversation ready.")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    first, next_page = list_findings(tower, batch=preview.batch, limit=1)
    second, end = list_findings(tower, batch=preview.batch, before=next_page, limit=1)
    assert first[0]["id"] == next_page and first[0]["state"] == "dismissed"
    assert end is None and second[0]["id"] == identifier
    rows, _ = list_findings(tower, assignment=handler["assignment"], state="resolved")
    assert rows == second and second[0]["resolution"] == {"commit": head, "target_head": head}
    assert triage_finding(tower, identifier, 2, "resolve", target=head, reason="Order fix integrated") == second[0]
    assert [event["kind"] for event in journal.events(tower.workspace, FINDING_CATEGORY, identifier)] == [
        "finding.filed", "finding.triaged", "finding.triaged",
    ]
    timeline = inspect_tower_timeline(tower, preview.batch, 1)
    resolved = next(row for row in timeline["tower_events"] if row.get("state") == "resolved")
    assert resolved["finding"] == identifier and resolved["commit"] == head
    assert "Order fix integrated" not in json.dumps(timeline)
    assert not model.failures and len(ledger.status(budget, attempts=True)["attempts"]) == 6
