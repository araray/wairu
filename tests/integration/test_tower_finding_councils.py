"""Exercise exact finding evidence, independent votes, and offline memo recovery."""

import asyncio
import json
import os
import signal
import sys
from pathlib import Path
from threading import Lock

import pytest

from tests.integration.test_managed_worktrees import git, repo
from wairu.sessions.council_review import FINDING_COUNCIL_VERSION, CouncilReview
from wairu.sessions.journal import JournalWriter, SessionJournal
from wairu.sessions.spending import BudgetLedger
from wairu.sessions.tower import Tower
from wairu.sessions.tower_finding_councils import finding_councils, preview_council
from wairu.sessions.tower_findings import list_findings, show_finding, triage_finding
from wairu.sessions.tower_missions import preview_launch
from wairu.sessions.worktrees import Worktrees

_CUT = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def after_seal(self, command, kind, body, **kwargs):
    if kind == 'council.closed' and body.get('finding_review'):
        os.killpg(os.getpid(), signal.SIGKILL)
    return await record(self, command, kind, body, **kwargs)

JournalWriter.record = after_seal
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="uses a process cut after the council seal")
def test_installed_avui_reviews_a_finding_and_recovers_its_seal_without_a_new_vote(tmp_path, monkeypatch):
    for module in ("avui", "openai", "semantiscan"):
        pytest.importorskip(module)
    wairu = Path(sys.executable).with_name("wairu")
    if not wairu.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    from wairu.cli.main import _load_toml_config

    origin = repo(tmp_path / "source")
    session_dir = origin / "nested"
    session_dir.mkdir()
    monkeypatch.chdir(session_dir)
    details = "The aggregate still uses the original sentinel value."

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures, self.wire = [], [], []

        def answer(self, body):
            messages = body["messages"]
            user = next(row["content"] for row in messages if row["role"] == "user")
            if "Mission report\n" in user:
                if fixture.native_feedback(messages, "file"):
                    return "Finding recorded. GOAL_COMPLETE"
                return "file", "tower_finding", {
                    "kind": "bug", "title": "Sentinel comparison", "details": details,
                    "path": "right.txt", "line": 1,
                }
            assert body["stream"] and not body.get("tools")
            brief = json.loads(user)
            assert "previous_round" not in brief and "peer_ballots" not in brief
            [passage] = brief["source_passages"]
            evidence = brief["review_evidence"]
            assert evidence["finding"]["details"] == details and "assignment" not in evidence["finding"]
            assert evidence["original"]["commit"] == initial and evidence["comparison"]["commit"] == comparison
            assert evidence["comparison"]["line_at_same_position"]["text"] == "audited"
            assert passage["text"].strip() == "base" and passage["source"] == "right.txt"
            self.wire.append(user)
            primary = body["model"] == fixture.MODEL
            return json.dumps({
                "choice": "supported" if primary else "unsupported",
                "rationale": "The changed line alone leaves other callers in question." if primary else "The new line differs.",
                "strongest_objection": "The observed location may have moved.",
                "verification": "Check the caller's normalization.",
                "citations": [{"field": "rationale", "entry_id": passage["entry_id"], "quote": "base"}],
            })

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        for key in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
            monkeypatch.setenv(key, env[key])
        config = tmp_path / "wairu.toml"
        with config.open("a") as file:
            file.write('\n[wairu.council.presets.dispute]\nrevision=1\n'
                       'seats=["primary=deepseek/deepseek-flash","secondary=deepseek/deepseek-chat"]\n')
        settings = _load_toml_config(config)["wairu"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, origin))
        initial = tower.set_mode(True)["head"]
        reporter = tower.assign(tmp_path / "writer", ["left.txt"])["assignment"]
        receiver = tower.assign(tmp_path / "receiver", ["right.txt"])["assignment"]
        workspace = str(session_dir.resolve())
        ledger = BudgetLedger(journal, workspace)
        budget = ledger.create(1_000_000_000, 1600)
        manifest = session_dir / "mission.json"
        manifest.write_text(json.dumps({"budget": budget, "missions": [
            {"id": "report", "assignment": reporter, "route": f"deepseek:{fixture.MODEL}",
             "objective": "Report a candidate issue."},
        ]}))
        launch = preview_launch(tower, manifest)
        options = ["--config", str(config), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        with Peer([str(wairu), *options], env, session_dir, 75, tmp_path / "preview.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower launch mission.json --apply {launch.sha256}\r".encode())
            peer.terminal(b"Finding recorded.")
            [finding], _ = list_findings(tower)
            identifier = finding["id"]
            (origin / "right.txt").write_text("audited\n")
            git(origin, "add", "right.txt")
            git(origin, "commit", "-qm", "update the comparison revision")
            comparison = git(origin, "rev-parse", "HEAD")
            old = asyncio.run(preview_council(tower, identifier, "dispute", None, config, settings))
            command = f"/tower findings council {identifier} --preset dispute"
            peer.send(f"{command}\r".encode())
            peer.terminal("Comparison line 1 · audited".encode())
            peer.terminal(f"Digest {old['binding']['sha256']}".encode())
            triage_finding(tower, identifier, 1, "route", target=receiver, reason="Independent assessment requested")
            peer.send(f"{command} --apply {old['binding']['sha256']}\r".encode())
            peer.terminal(b"finding council preview changed")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        assert not finding_councils(tower, identifier, revision=2) and not model.wire and len(model.requests) == 2
        accepted = asyncio.run(preview_council(tower, identifier, "dispute", None, config, settings))
        binding = accepted["binding"]
        council = binding["council"]
        digest = binding["sha256"]
        with Peer([sys.executable, "-B", "-c", _CUT, *options], env, session_dir, 75, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"{command} --apply {digest}\r".encode())
            peer.terminal(f"Finding council {council}".encode())
            assert peer.process.wait(timeout=40) == -signal.SIGKILL
        writer = JournalWriter(journal, workspace, "local-cli", "council", council)
        pending = CouncilReview.read(writer)
        assert pending.events[-1]["kind"] == "round.sealed" and pending.opened["finding_review"] == binding
        assert pending.opened["version"] == FINDING_COUNCIL_VERSION
        assert len(model.wire) == 2 and model.wire[0] == model.wire[1]
        assert finding_councils(tower, identifier, revision=2) == [
            {"binding": binding, "comparison": comparison, "freshness": "comparison current"},
        ]

        with Peer([str(wairu), *options], env, session_dir, 75, tmp_path / "resume.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"{command} --apply {digest}\r".encode())
            peer.terminal("Recommendation · unresolved".encode())
            peer.send(f"/tower findings show {identifier}\r".encode())
            peer.terminal(f"Council {council} · finding revision 2".encode())
            git(origin, "commit", "--allow-empty", "-qm", "unrelated target advance")
            [advice] = finding_councils(tower, identifier, revision=2)
            assert advice["freshness"] == "comparison file unchanged"
            (origin / "right.txt").write_text("another source revision\n")
            git(origin, "add", "right.txt")
            git(origin, "commit", "-qm", "change the compared file")
            peer.send(f"/tower findings show {identifier}\r".encode())
            peer.terminal(b"file changed")
            [advice] = finding_councils(tower, identifier, revision=2)
            assert advice["freshness"] == "comparison file changed"
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    saved = CouncilReview.read(writer)
    assert saved.events[-1]["kind"] == "council.closed"
    memo = saved.inspect()
    assert memo["recommendation"] is None and memo["finding_review"] == binding
    assert [seat["seat"] for seat in memo["seats"]] == ["primary", "secondary"]
    assert [seat["ballot"]["choice"] for seat in memo["seats"]] == ["supported", "unsupported"]
    assert all(len(seat["source_citations"]) == 1 for seat in memo["seats"])
    assert show_finding(tower, identifier)["state"] == "routed"
    assert len(ledger.status(budget, attempts=True)["attempts"]) == len(model.requests) == 4
    assert not model.failures
