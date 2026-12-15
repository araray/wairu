"""Reopen settled native search hits after an approved worker continuation."""

import json
import os
import sys
import threading
from pathlib import Path

import pytest


@pytest.mark.parametrize("mounted", [False, True], ids=["workspace", "worktree"])
def test_continue_with_exact_earlier_keyword_search_excerpt(tmp_path, mounted):
    from benchmarks import replacement

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    original = workspace / "engine.py"
    restricted = workspace / "other.py"
    original.write_text("def archived_marker():\n" + "    # saved engine context\n" * 14 + "    return 'original engine'\n")
    restricted.write_text("def archived_marker():\n" + "    # saved other context\n" * 14 + "    return 'other source'\n")
    replacement.git(workspace, "init", "-b", "fixture-base")
    replacement.git(workspace, "add", ".")
    replacement.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-m", "Seed code index fixture")

    class Reviews:
        def __init__(self):
            self.requests, self.failures = [], []
            self.lock = threading.Lock()
            self.following = False
            self.original = None
            self.restricted_rank = None
            self.foreign = None
            self.own = None

        def answer(self, body):
            messages = body["messages"]
            tools = {tool["function"]["name"] for tool in body.get("tools", ())}
            def feedback(call):
                return replacement.native_feedback(messages, call)

            if not self.following:
                assert "read_worker_search" not in tools
                if response := feedback("initial-search"):
                    report = json.loads(response[-1][1])
                    if not any("Compare the sibling" in (row["content"] or "") for row in messages if row["role"] == "user"):
                        self.original = next(hit for hit in report["results"] if hit["file_path"] == "engine.py")
                        self.restricted_rank = next(rank for rank, hit in enumerate(report["results"], 1)
                                                    if hit["file_path"] == "other.py")
                    return "Recorded the keyword evidence. GOAL_COMPLETE"
                return "initial-search", "search_review_index", {"query": "archived_marker"}
            if visible := feedback("excerpt"):
                page = json.loads(visible[-1][1])
                assert page["scope"] == "historical worker search excerpt"
                expected = self.original["content"].encode()
                assert page["data"].encode() == expected[page["start"]:page["end"]]
                assert page["revision"] == self.original["file_revision"]
                assert page["excerpt_revision"] == self.original["excerpt_revision"]
                assert page["start"] == 4 and page["end"] == min(len(expected), 68)
                return "Recovered the exact earlier keyword excerpt. GOAL_COMPLETE"
            if forbidden := feedback("withheld"):
                assert "failed while executing" in forbidden[-1][1] and "other source" not in forbidden[-1][1]
                return "excerpt", "read_worker_search", {**self.own, "offset": 4, "limit": 64}
            if denied := feedback("foreign"):
                assert "failed while executing" in denied[-1][1]
                if not mounted:
                    return "withheld", "read_worker_search", {"receipt": self.own["receipt"], "rank": self.restricted_rank}
                return "excerpt", "read_worker_search", {**self.own, "offset": 4, "limit": 64}
            if ranked := feedback("ranked"):
                report = json.loads(ranked[-1][1])
                hits = report["hits"]
                assert {hit["path"] for hit in hits} == ({"engine.py", "other.py"} if mounted else {"engine.py"})
                match = next(hit for hit in hits if hit["path"] == "engine.py")
                self.own = {"receipt": report["receipt"], "rank": match["rank"]}
                return "foreign", "read_worker_search", {"receipt": self.foreign, "rank": 1}
            if stored := feedback("archive-list"):
                [search] = json.loads(stored[-1][1])["searches"]
                assert search["receipt"] != self.foreign
                return "ranked", "read_worker_search", {"receipt": search["receipt"]}
            assert "read_worker_search" in tools
            assert "read_worker_history" not in tools
            assert not feedback("initial-search")
            assert any("Handoff from settled conversation history" in (row["content"] or "") for row in messages)
            return "archive-list", "read_worker_search", {}

    with replacement.serve(script := Reviews()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        allowed = tmp_path if mounted else workspace
        with profile.open("a") as config:
            config.write(f'\n[wairu.plugins.files]\nallowed_dirs=[{json.dumps(str(allowed))}]\n'
                         '[wairu.swarm_compaction]\nauto="literal"\nkeep_recent=1\n'
                         'opening_threshold_bytes=500\nrecall_search_hits=true\n')
        entry = Path(sys.executable).with_name("wairu")

        def cli(*arguments):
            code, expired, output, error = replacement.invoke(entry, [*flags[:2], *arguments], env, workspace, 70)
            assert code == 0 and not expired and not script.failures, (output.decode(), error.decode(), script.failures)
            return json.loads(output)

        cli("index", "build", "--keyword-only", "--foreground", "--collection", "review")
        worktree_args = []
        if mounted:
            receipt = cli("worktree", "create", str(tmp_path / "mount"), "--target", "fixture-base", "--owns", "engine.py")
            worktree_args = ["--worktree", "1=" + receipt["assignment"]]
        initial = cli("swarm", "run", "--task", "Find the engine definition.", "--task", "Compare the sibling source.",
                      "--model", f"deepseek:{replacement.MODEL}", "--code-index", "review", "--require-complete", *worktree_args)
        sibling = cli("swarm", "timeline", initial["batch_id"], "--member", "2")
        [other_result] = [event for event in sibling["worker_events"]
                          if event["kind"] == "tool.result" and event.get("tool") == "search_review_index"]
        script.foreign = f"{other_result['turn_id']}/{other_result['sequence']}"
        assert script.original is not None
        if not mounted:
            original.write_text("def archived_marker(): return 'new engine revision'\n")
            outside = tmp_path / "outside.py"
            outside.write_text("outside the indexed checkout\n")
            restricted.unlink()
            restricted.symlink_to(outside)
        script.following = True
        follow = ("swarm", "follow", initial["members"][0]["agent_id"], "Recover the exact earlier engine search.")
        if mounted:
            cut = """
import os
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn

add = RecordedWorkerTurn.add
async def cut_after_saved_excerpt(self, kind, key, **body):
    await add(self, kind, key, **body)
    if kind == 'tool.result' and body['result']['call_id'] == 'excerpt' and body['result']['success']:
        os._exit(74)

RecordedWorkerTurn.add = cut_after_saved_excerpt
main()
"""
            status, expired, output, error = replacement.invoke(
                sys.executable, ["-B", "-c", cut, *flags[:2], *follow], env, workspace, 70,
            )
            assert status == 74 and not expired and not script.failures, (output.decode(), error.decode(), script.failures)
            [pending] = [batch for batch in cli("swarm", "list") if batch["id"] != initial["batch_id"]]
            assert cli("swarm", "recovery", pending["id"])["workers"][0]["retry_unknown"] is True
            result = cli("swarm", "resume", pending["id"], "--generation", "1", "--member", "1", "--retry-unknown")
        else:
            result = cli(*follow, "--require-complete")
        assert result["members"][0]["result"]["summary"].startswith("Recovered the exact earlier keyword excerpt")
        assert sum(any(t["function"]["name"] == "read_worker_search" for t in row["body"]["tools"])
                   for row in script.requests) == (5 if mounted else 6)
