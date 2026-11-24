"""Verify metered Tower drafting, process recovery, and explicit plan approval."""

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
from wairu.sessions.tower_drafts import draft_status, list_drafts
from wairu.sessions.tower_plans import list_plans, plan_status
from wairu.sessions.worktrees import Worktrees

_CUT = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def after_saved_completion(self, command, kind, body, **kwargs):
    if kind == 'tower.draft_checked' and body['state'] == 'drafted':
        os.killpg(os.getpid(), signal.SIGKILL)
    return await record(self, command, kind, body, **kwargs)

JournalWriter.record = after_saved_completion
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery after a real process cut")
def test_installed_avui_recovers_a_draft_and_admits_only_the_exact_reviewed_graph(tmp_path, monkeypatch):
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer

    workspace = repo(tmp_path / "source")
    root = tmp_path / "worktrees -- reviewed"
    root.mkdir()
    (workspace / "left.txt").write_text("owner uncommitted information\n")
    (workspace / "untracked.txt").write_text("private checkout note\n")
    objective = "Fix the parser's quote handling."

    class Model:
        def __init__(self):
            self.lock = Lock()
            self.requests, self.failures = [], []
            self.drafts = []

        def answer(self, body):
            assert body.get("stream") and not body.get("tools") and body["model"] == fixture.MODEL
            raw = next(row["content"] for row in body["messages"] if row["role"] == "user")
            brief = json.loads(raw.partition("\n\n")[0])
            evidence = brief["evidence"]
            assert evidence["allowed_paths"] == ["left.txt"]
            assert evidence["committed_paths"] == ["left.txt"]
            assert evidence["excerpts"] == [{"path": path, "text": "base\n"} for path in ("left.txt", "right.txt")]
            objective = brief["instruction"].rsplit("\n", 1)[1]
            self.drafts.append(objective)
            if "outside" in objective:
                return json.dumps({"missions": [{"id": "bad", "objective": "Edit unrelated data", "owns": ["right.txt"]}]})
            return json.dumps({"missions": [
                {"id": "parser", "objective": "Fix quoted tokens.", "owns": ["left.txt"]},
                {"id": "guide", "objective": "Describe the updated token handling.", "owns": ["left.txt"],
                 "depends": ["parser"]},
            ]})

    model = Model()
    with fixture.serve(model) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        tower = Tower(Worktrees(journal, workspace))
        original = tower.set_mode(True)["head"]
        ledger = BudgetLedger(journal, str(workspace.resolve()))
        budget = ledger.create(1_000_000_000, 1800)
        options = ["--config", str(tmp_path / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
                   "--model", fixture.MODEL, "--tui-backend", "avui"]
        request = (f'/tower draft --route deepseek:{fixture.MODEL} --worker-route deepseek:deepseek-chat '
                   f'--root "{root}" --owns left.txt --evidence left.txt --evidence right.txt --budget {budget} -- ')
        with Peer([sys.executable, "-B", "-c", _CUT, *options], env, workspace, 55, tmp_path / "cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"{request}{objective}\r".encode())
            peer.terminal(b"requesting missions")
            assert peer.process.wait(timeout=25) == -signal.SIGKILL
        [pending] = list_drafts(tower)
        identifier = pending["id"]
        assert pending["state"] == "pending" and model.drafts == [objective]
        assert list_plans(tower) == [] and not list(root.iterdir())
        assert len(ledger.status(budget, attempts=True)["attempts"]) == 1

        with Peer([str(entry), *options], env, workspace, 70, tmp_path / "resume.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(f"/tower draft resume {identifier}\r".encode())
            peer.terminal(" · drafted".encode())
            draft = draft_status(tower, identifier)
            assert draft["recovery"] == "saved_completion" and draft["plan"]["anchor"] == original
            digest = draft["sha256"]
            assert model.drafts == [objective] and list_plans(tower) == [] and not list(root.iterdir())
            peer.send(f"/tower draft apply {identifier} {'0' * 64}\r".encode())
            peer.terminal(b"Use the reviewed digest")
            assert list_plans(tower) == []
            peer.send(f"/tower draft apply {identifier} {digest}\r".encode())
            peer.terminal("guide · waiting · needs parser".encode())
            plan = plan_status(tower, draft["plan_id"])
            assert [row["state"] for row in plan["missions"]] == ["ready", "waiting"]
            assert {row["route"] for row in plan["missions"]} == {"deepseek:deepseek-chat"}
            assert not tower.status()["assignments"] and not list(root.iterdir())

            peer.send(f"{request}Try a mission outside the selected paths.\r".encode())
            peer.terminal(b"owns paths outside the selected scope")
            assert len(list_plans(tower)) == 1 and len(list_drafts(tower)) == 2
            peer.send(f"{request}Draft again for a separate operator decision.\r".encode())
            peer.terminal(" · drafted".encode())
            [new] = [row for row in list_drafts(tower) if row["state"] == "drafted" and row["id"] != identifier]
            fresh = draft_status(tower, new["id"])
            git(workspace, "commit", "--allow-empty", "-qm", "target moves")
            peer.send(f"/tower draft apply {fresh['id']} {fresh['sha256']}\r".encode())
            peer.terminal(b"Draft against the current base")
            assert len(list_plans(tower)) == 1 and not list(root.iterdir())
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    attempts = ledger.status(budget, attempts=True)["attempts"]
    assert len(attempts) == len(model.drafts) == 3 and not model.failures
    assert all(row["owner"].startswith("tower-draft/") and row["state"] == "settled" for row in attempts)
    assert (workspace / "left.txt").read_text() == "owner uncommitted information\n"
