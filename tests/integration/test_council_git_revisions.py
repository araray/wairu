"""Compare the exact base and head across a recorded, seat-scoped council."""

import json
import sys
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_operator_swarm import DirectReviews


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
