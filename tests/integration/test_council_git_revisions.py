"""Compare the exact base and head across a recorded, seat-scoped council."""

import json
import os
import signal
import sys
import threading
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_operator_swarm import DirectReviews


@pytest.mark.parametrize("guarded", [False, True], ids=["scheduled", "guarded-recovery"])
def test_council_cites_darwin_worktree_reads_after_native_delivery(tmp_path, guarded):
    pytest.importorskip("semantiscan.indexing.passages")
    workspace, checkout = tmp_path / "workspace", tmp_path / "checkout"
    workspace.mkdir()
    replacement.git(workspace, "init", "-qb", "main")
    author = ("-c", "user.name=Fixture", "-c", "user.email=fixture@invalid")
    quotes = {"rule.txt": "The primary rule is to preserve the reference.",
              "check.txt": "The independent check is to open the retained file.",
              "detail.txt": "The final detail was supplied by a separate range."}
    for path, quote in quotes.items():
        (workspace / path).write_text(quote + "\n")
    replacement.git(workspace, "add", ".")
    replacement.git(workspace, *author, "commit", "-qm", "original evidence")
    commit = replacement.git(workspace, "rev-parse", "HEAD").strip()
    question = "Which option preserves the reviewed reference?"
    entry = Path(sys.executable).with_name("wairu")
    cutter = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.swarm_streams import RecordedWorkerTurn
original = RecordedWorkerTurn.add
async def add(self, kind, key, **options):
    if kind == "attempt.settled" and self.provider_attempt.get("observe_results"):
        os.kill(os.getpid(), signal.SIGKILL)
    return await original(self, kind, key, **options)
RecordedWorkerTurn.add = add
main()
"""

    class Review:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests, self.failures = [], []
            self.council = False

        def answer(self, wire):
            messages = wire["messages"]
            if not self.council:
                text = "\n".join(message.get("content") or "" for message in messages)
                assert wire.get("stream") is True
                phase = len(self.requests)
                if phase == 1:
                    return "Plan:\n1. Read the assigned rule and compare the two checks."
                if phase == 2:
                    return [("rule", "read_file_lines", {"path": "rule.txt", "limit": 1}),
                            ("checks", "read_file_ranges", {"ranges": [
                                {"path": path, "limit": 1} for path in ("check.txt", "detail.txt")
                            ]})]
                assert phase == 3
                native = [row for row in messages if row["role"] == "tool"]
                assert len(native) == 2 and len({row["tool_call_id"] for row in native}) == 2
                assert all(text.count(quote) == 1 and any(quote in row["content"] for row in native)
                           for quote in quotes.values())
                return "Final Answer: The rule and both checks support preserving the reference. GOAL_COMPLETE"
            brief = json.loads(next(message["content"] for message in messages if message["role"] == "user"))
            assert brief["question"] == question
            pages = brief["source_passages"]
            expected = quotes if wire["model"] == replacement.MODEL else {}
            assert {row["source"]: row["text"].strip() for row in pages} == expected
            return json.dumps({"choice": "A", "rationale": "Keep the reference stable.",
                               "strongest_objection": "The change could need a separate check.",
                               "verification": "Compare the committed text.", "citations": [
                                   {"field": "rationale", "entry_id": row["entry_id"], "quote": row["text"].strip()}
                                   for row in pages
                               ]})

    with replacement.serve(script := Review()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile = Path(flags[1])
        with profile.open("a") as stream:
            stream.write("\n[wairu.swarm_darwin]\nobserve_source_reads=true\n[wairu.plugins.files]\nbatch_reads=true\n")

        def cli(*args, cut=False, expected=0):
            command, prefix = (sys.executable, ["-c", cutter]) if cut else (entry, [])
            code, expired, output, error = replacement.invoke(command, [*prefix, *flags[:2], *args], env, workspace, 80)
            assert not script.failures and not expired and code == (-signal.SIGKILL if cut else expected), (
                output, error, script.failures,
            )
            if not cut:
                return error.decode() if expected == 2 else json.loads(output)

        assignment = cli("worktree", "create", str(checkout), "--target", "main",
                         *(arg for path in quotes for arg in ("--owns", path)))
        budget_flags = ()
        if guarded:
            budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "256")["budget_id"]
            budget_flags = ("--budget", budget)
        result = cli("swarm", "run", "--task", "Review the rule, check and detail in their numbered ranges.",
                     "--model", f"deepseek:{replacement.MODEL}", "--worktree", f"1={assignment['assignment']}",
                     "--member-engine", "1=darwin", *budget_flags, cut=guarded)
        if guarded:
            [batch] = cli("swarm", "list")
            batch = batch["id"]
            pending = cli("council", "reads", batch)
            assert len(pending) == 3 and all(row["confirmation"] is None for row in pending)
            assert "no confirmed tool-result delivery" in cli(
                "council", "run", "--question", question, "--option", "A", "--option", "B",
                "--seat", f"reviewer=deepseek:{replacement.MODEL}", "--seat", "blind=deepseek:deepseek-v4-pro",
                "--cite-read", f"reviewer={batch}/{pending[0]['id']}", "--source-ref", commit,
                "--preview-roster", expected=2,
            )
            assert len(script.requests) == 3
            result = cli("swarm", "resume", batch, "--generation", "1", "--member", "1")
        assert result["state"] == "completed" and len(script.requests) == 3
        batch = result["batch_id"]
        receipts = cli("council", "reads", batch, "--member", "1")
        assert {row["source"] for row in receipts} == set(quotes)
        for row in receipts:
            assert row["source_checkout"] == assignment["assignment"] and row["source_root"] == str(checkout)
            assert row["confirmation"]["recovered"] is guarded
            assert row["confirmation"]["confirmed_generation"] == (2 if guarded else 1)
            read = cli("swarm", "read", batch, row["id"], "--member", "1")
            assert read["status"] == "verified" and read["lines"] == [f"1|{quotes[row['source']]}"]
        ref = workspace / "rule.txt"
        ref.write_text("Current checkout uses a different rule.\n")
        replacement.git(workspace, *author, "commit", "-qam", "new revision")
        command = ("council", "run", "--record", "--question", question, "--option", "A", "--option", "B",
                   "--seat", f"reviewer=deepseek:{replacement.MODEL}", "--seat", "blind=deepseek:deepseek-v4-pro",
                   "--max-rounds", "1", "--prompt-ballots",
                   *(arg for row in receipts for arg in ("--cite-read", f"reviewer={batch}/{row['id']}")))
        failure = cli(*command, "--source-ref", "HEAD", "--preview-roster", expected=2)
        assert "different file revision" in failure and len(script.requests) == 3
        script.council = True
        memo = cli(*command, "--source-ref", commit)
        seats = {row["seat"]: row for row in memo["seats"]}
        assert len(seats["reviewer"]["source_citations"]) == 3 and not seats["blind"].get("source_citations")
        assert len(script.requests) == 5


def test_quote_recovery_seals_both_votes_with_the_same_two_provider_requests(tmp_path):
    pytest.importorskip("semantiscan.indexing.passages")
    workspace = tmp_path / "work"
    workspace.mkdir()
    replacement.git(workspace, "init", "-q", "-b", "main")
    quote = "Exact verifier evidence."
    (workspace / "criterion.txt").write_text(f"Unrelated marker.\n\n{quote}\n")
    replacement.git(workspace, "add", ".")
    replacement.git(workspace, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "Record both passages")

    class Cite(DirectReviews):
        def answer(self, body):
            request = json.loads(next(row["content"] for row in body["messages"] if row["role"] == "user"))
            pages = request["source_passages"]
            if body["model"] == replacement.MODEL:
                page = next(row for row in pages if quote not in row["text"])
            else:
                page = next(row for row in pages if quote in row["text"])
            return json.dumps({"choice": "A", "rationale": quote, "strongest_objection": "Risk",
                               "verification": "Inspect the exact verifier result",
                               "citations": [{"field": "rationale", "entry_id": page["entry_id"], "quote": quote}]})

    with replacement.serve(script := Cite(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        entry = Path(sys.executable).with_name("wairu")

        def cli(*args):
            code, expired, output, error = replacement.invoke(entry, [*flags[:2], *args], env, workspace, 45)
            assert not expired and code == 0, (output, error, script.failures)
            return json.loads(output)

        memo = cli("council", "run", "--record", "--question", "Review the result", "--option", "A", "--option", "B",
                   "--seat", f"one=deepseek:{replacement.MODEL}", "--seat", "two=deepseek:deepseek-v4-pro",
                   "--require-citations", "--cite", "one=criterion.txt:1-1",
                   "--cite", "one=criterion.txt:3-3", "--cite", "two=criterion.txt:3-3")
        assert memo["votes"] == {"A": 2, "B": 0}
        assert memo["generation_policy"]["correct_citation_entries"]
        seats = {seat["seat"]: seat for seat in memo["seats"]}
        [correction] = seats["one"]["citation_entry_corrections"]
        assert correction["resolved_entry_id"] == seats["one"]["source_citations"][0]["entry_id"]
        assert "citation_entry_corrections" not in seats["two"]
        reopened = cli("council", "show", memo["council_id"])
        assert reopened["seats"] == memo["seats"]
        assert len(script.requests) == 2 and not script.failures


def test_committed_read_grants_keep_each_revisions_own_seats_and_receipts(tmp_path):
    pytest.importorskip("semantiscan.indexing.passages")
    workspace = tmp_path / "work"
    workspace.mkdir()
    replacement.git(workspace, "init", "-q", "-b", "main")
    author = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid")
    texts = {"base": "Base engine evidence", "head": "Head engine evidence"}
    stable = "Shared file with identical bytes"
    (workspace / "stable.txt").write_text(stable + "\n")
    commits = {}
    for side, text in texts.items():
        (workspace / "engine.txt").write_text(text + "\n")
        replacement.git(workspace, "add", ".")
        replacement.git(workspace, *author, "commit", "-qm", side)
        commits[side] = replacement.git(workspace, "rev-parse", "HEAD").strip()
    question = "Did the engine's behavior change?"
    ballots = []

    class ReviewAndVote(DirectReviews):
        def answer(self, body):
            request = next(row["content"] for row in body["messages"] if row["role"] == "user")
            if request.startswith("Task: "):
                if not replacement.native_feedback(body["messages"], "engine-head"):
                    return [(f"{path}-{side}", "read_review_file", {"path": f"{path}.txt", "side": side})
                            for path in ("engine", "stable") for side in ("base", "head")]
                return "Reviewed both committed versions. GOAL_COMPLETE"
            brief = json.loads(request)
            assert brief["question"] == question
            compare = body["model"] == replacement.MODEL
            refreshed = "removed_source_outcomes" in brief
            sides = list(commits) if compare and not refreshed else ["head"]
            assert brief["source_commits"] == sorted(commits[side] for side in sides)
            pages = brief["source_passages"]
            assert {(row["source"], row["commit"], row["text"].rstrip("\n")) for row in pages} == {
                (path, commits[side], text) for side in sides
                for path, text in (("engine.txt", texts[side]), ("stable.txt", stable))
            }
            if sides == ["head"]:
                assert commits["base"] not in request and texts["base"] not in request
                if "previous_round" in brief:
                    assert any(ballot["seat"] == "comparer" and ballot["status"] == "withheld"
                               for ballot in brief["previous_round"])
            ballots.append((compare, "previous_round" in brief, refreshed))
            cited = [page for page in pages if page["source"] == "engine.txt"]
            citations = [{"field": "rationale", "entry_id": row["entry_id"], "quote": row["text"].strip()}
                         for row in cited]
            if compare and not refreshed:
                citations[0]["offset"] = 1
            return json.dumps({
                "choice": "A" if compare else "B",
                "rationale": "; ".join(row["text"].strip() for row in cited),
                "strongest_objection": "One seat has only the head evidence.", "verification": "Read the committed lines.",
                "citations": citations,
            })

    with replacement.serve(script := ReviewAndVote(False)) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        entry = Path(sys.executable).with_name("wairu")

        def cli(*args, failure=False):
            code, expired, output, error = replacement.invoke(entry, [*flags[:2], *args], env, workspace, 45)
            assert not expired and (code == 2 if failure else code in (0, 1)), (output, error, script.failures)
            return error.decode() if failure else json.loads(output)

        swarm = cli("swarm", "run", "--changes", f'{commits["base"]}..{commits["head"]}', "--together",
                    "--model", f"deepseek:{replacement.MODEL}")
        assert swarm["state"] == "completed"
        batch = swarm["batch_id"]
        reads = cli("swarm", "reads", batch, "--member", "1")["reads"]
        reads = {(row["source"], row["committed_source"]["side"]): row["id"] for row in reads if row["delivery"] == "confirmed"}
        assert len(reads) == 4
        (workspace / "engine.txt").write_text("New live checkout bytes\n")
        replacement.git(workspace, *author, "commit", "-qam", "advance HEAD")

        command = ["council", "run", "--question", question, "--option", "A", "--option", "B",
                   "--seat", f"comparer=deepseek:{replacement.MODEL}", "--seat", "current=deepseek:deepseek-v4-pro?effort=high",
                   "--max-rounds", "3", "--review-between-rounds", "--require-citations"]
        command.extend(argument for seat, sides in (("comparer", ("base", "head")), ("current", ("head",)))
                       for side in sides for path in ("engine.txt", "stable.txt")
                       for argument in ("--cite-read", f"{seat}={batch}/{reads[path, side]}"))
        assert "omit --source-ref" in cli(*command, "--source-ref", commits["head"], "--preview-roster", failure=True)
        assert "Omit --source-workspace" in cli(*command, "--source-workspace", "--preview-roster", failure=True)
        reviewed = cli(*command, "--preview-roster")
        preview = reviewed["evidence_preview"]
        packet = preview["sources"]
        assert len(script.requests) == 2 and not ballots
        anchors = [entry for entry in packet["entries"].values() if entry["source"] == "stable.txt"]
        assert {row["commit"] for row in anchors} == set(commits.values())
        assert len({row["entry_id"] for row in anchors}) == 2 and len({row["revision"] for row in anchors}) == 1

        first = cli(*command, "--expect-evidence", preview["sha256"], "--expect-roster",
                    reviewed["roster_preview"]["sha256"])
        council = first["council_id"]
        comparer = next(vote for vote in first["seats"] if vote["seat"] == "comparer")
        assert comparer["status"] == "voted" and comparer["citation_offset_corrections"] == [
            {"citation": 1, "supplied_offset": 1, "resolved_offset": 0},
        ]
        boundary = first["boundary"]
        second = cli("council", "review", council, "pass", "--seal", str(boundary["seal_seq"]),
                     "--revision", str(boundary["brief_revision"]))
        assert second["source_commits"] == sorted(commits.values())
        assert sorted(ballots) == [(False, False, False), (False, True, False), (True, False, False), (True, True, False)]
        archived = cli("council", "inspect", council, "--round", "1", "--sealed-sources", "--json")
        assert {row["original"]["commit"] for row in archived["rows"] if row["seat"] == "current"} == {commits["head"]}
        assert {row["original"]["commit"] for row in archived["rows"] if row["seat"] == "comparer"} == set(commits.values())
        vs_head = cli("council", "sources", council, "--against", commits["head"],
                      "--allow-source", "engine.txt", "--allow-source", "stable.txt")
        assert vs_head["review_seats"] == ["comparer"] and len(script.requests) == 6
        assert any(row["source"] == "stable.txt" and row["commit"] == commits["base"] and row["status"] == "reanchored"
                   for row in vs_head["entries"])
        boundary = second["boundary"]
        third = cli("council", "review", council, "refresh", "--seal", str(boundary["seal_seq"]),
                    "--revision", str(boundary["brief_revision"]), "--comparison", vs_head["comparison_sha256"],
                    "--against", commits["head"], "--allow-source", "engine.txt", "--allow-source", "stable.txt")
        assert third["source_commits"] == [commits["head"]] and len(third["rounds"]) == 3
        assert {row["seat"]: row.get("carried_from", {}).get("round") for row in third["seats"]} == {
            "comparer": None, "current": 2,
        }
        assert ballots[-1] == (True, False, True) and len(script.requests) == 7 and not script.failures
        assert cli("council", "inspect", council, "--round", "1", "--sealed-sources", "--json") == archived
