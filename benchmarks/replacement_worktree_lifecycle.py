#!/usr/bin/env python3
"""Compare worktree handoff after the matched twelve-position swarm recovery."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import replacement as fixture
from replacement_swarm_scale import REVIEW_TARGET, WRITERS, require, writer_content, writer_path
from replacement_swarm_scale_compare import run_arm as run_scale

NOTE = "Only in this unresolved checkout. Preserve across a restart.\n"


def git_result(path, *args):
    return subprocess.run(
        ["git", "-C", str(path), "-c", "core.hooksPath=/dev/null", "-c", "user.name=Worktree fixture",
         "-c", "user.email=fixture@example.invalid", *args],
        check=False, capture_output=True, text=True,
        env={"PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull},
    )


def head(path, ref="HEAD"):
    return fixture.git(path, "rev-parse", "--verify", ref).strip()


def commit_candidates(worktrees, lifecycle, base):
    heads = {}
    for item, path in worktrees.items():
        relative = writer_path(item, lifecycle)
        require(head(path) == base, f"{item} advanced before the reviewed commit")
        fixture.git(path, "add", "--", relative)
        fixture.git(path, "-c", "user.name=Worktree fixture", "-c", "user.email=fixture@example.invalid",
                    "-c", "commit.gpgSign=false", "commit", "-qm", f"Candidate {item}")
        heads[item] = head(path)
        require(fixture.git(path, "diff-tree", "--no-commit-id", "--name-only", "-r", heads[item]).splitlines()
                == [relative], f"{item} changed outside the expected commit")
        require(fixture.git(path, "show", f"{heads[item]}:{relative}") == writer_content(item, lifecycle),
                f"{item} committed different bytes")
    require(len(set(heads.values())) == len(WRITERS), "Expected distinct candidate revisions")
    return heads


def advance(root, workspace, before, ref, expected_head, lifecycle):
    target = root / "target-checkout"
    fixture.git(workspace, "worktree", "add", "-q", str(target), REVIEW_TARGET)
    fixture.git(target, "merge", "--ff-only", ref)
    require(head(target) == expected_head, "The target did not advance to the reviewed commit")
    require((target / writer_path("left", lifecycle)).read_text() == writer_content("left", lifecycle),
            "Integrated checkout differs from the selected candidate")
    require((fixture.snapshot(workspace), fixture.git_state(workspace)) == before,
            "Integrating in the target checkout changed the dirty developer checkout")


def conflict(path, lifecycle):
    note = path / "checkout-note.log"
    note.write_text(NOTE)
    require(git_result(path, "check-ignore", "--quiet", "--", note.name).returncode == 0,
            "The note must be hidden by Git's ignore rules")
    attempt = git_result(path, "rebase", REVIEW_TARGET)
    relative = writer_path("right", lifecycle)
    require(attempt.returncode == 1 and fixture.git(path, "diff", "--name-only", "--diff-filter=U").splitlines()
            == [relative], "The overlapping patch did not leave the exact unmerged file")
    return {"path": relative, "index_stages": fixture.git(path, "ls-files", "--unmerged", "--", relative).splitlines()}


def checked_conflict(path, evidence):
    return (
        (path / "checkout-note.log").read_text() == NOTE
        and fixture.git(path, "ls-files", "--unmerged", "--", evidence["path"]).splitlines() == evidence["index_stages"]
        and len(evidence["index_stages"]) == 3
    )


def wairu_lifecycle(command, env, root, workspace, script, report, before):
    def cli(*args, status=0, diagnostic=None):
        code, expired, out, err = fixture.invoke(
            command, ["--config", str(root / "wairu.toml"), *args], env, workspace, script.timeout,
        )
        detail = (out + err).decode(errors="replace")
        require(not expired and code == status and (diagnostic is None or diagnostic in detail), detail)
        return json.loads(out) if status == 0 else {"exit": code, "diagnostic": diagnostic}

    lifecycle = script.lifecycle
    start = len(script.requests)
    assignments = {item: record["assignment"] for item, record in script.assignments.items()}
    worktrees = {item: Path(record["path"]) for item, record in script.assignments.items()}
    base = head(workspace, REVIEW_TARGET)
    candidates = commit_candidates(worktrees, lifecycle, base)
    reviews, verifiers = {}, {}
    for item, assignment in assignments.items():
        relative, content = writer_path(item, lifecycle), writer_content(item, lifecycle)
        verifier = "from pathlib import Path; import sys; assert Path(sys.argv[1]).read_text() == sys.argv[2]"
        verifiers[item] = cli(
            "worktree", "verify", assignment, "--base", base, "--head", candidates[item], "--",
            sys.executable, "-c", verifier, relative, content,
        )
        reviews[item] = cli(
            "worktree", "review", assignment, "--base", base, "--head", candidates[item], "--reviewer",
            "fixture-verifier", "--decision", "approve", "--verification", str(verifiers[item]["seq"]),
        )
        require(reviews[item]["verifications"] == [verifiers[item]["seq"]], "Review lost its exact verifier")
    prepared = cli("worktree", "prepare", assignments["left"], "--review", str(reviews["left"]["seq"]))
    advance(root, workspace, before, prepared["branch"], candidates["left"], lifecycle)

    evidence = {"scenario": lifecycle, "base": base, "candidates": candidates, "target": head(workspace, REVIEW_TARGET),
                "stored_review": reviews, "verifiers": verifiers, "prepared": prepared}
    selected = cli("worktree", "show", assignments["left"])
    args = ("worktree", "retire", assignments["left"], "--at", str(selected["through_seq"]),
            "--head", candidates["left"])
    if lifecycle == "overlap":
        stale = cli("worktree", "prepare", assignments["right"], "--review", str(reviews["right"]["seq"]),
                    status=2, diagnostic="Target advanced")
        preserved = conflict(worktrees["right"], lifecycle)
        right = cli("worktree", "show", assignments["right"])
        refusal = cli("worktree", "retire", assignments["right"], "--at", str(right["through_seq"]), "--head",
                      candidates["right"], status=2, diagnostic="original unlocked worktree")
        require(right["state"] == "rebasing" and checked_conflict(worktrees["right"], preserved),
                "Cold inspection lost the unresolved conflict")
        evidence.update(conflict=preserved, stale_review=stale, conflict_retirement=refusal)

    retired = cli(*args)
    roster = cli("swarm", "status", report["batch"])
    left = next(member for member in roster["members"] if member["item"] == "left")
    registration = fixture.git(workspace, "worktree", "list", "--porcelain").splitlines()
    require(retired == cli(*args) and retired["state"] == "retired", "Cold replay changed the retirement")
    require(not worktrees["left"].exists() and f"worktree {worktrees['left']}" not in registration,
            "Retired checkout or registration survived")
    require((fixture.snapshot(workspace), fixture.git_state(workspace)) == before, "The dirty developer checkout changed")
    require(head(workspace, retired["retirement"]["ref"]) == candidates["left"]
            and head(workspace, script.assignments["right"]["branch"]) == candidates["right"]
            and retired["reviews"] == [reviews["left"]]
            and left["worktree"]["retirement"]["ref"] == retired["retirement"]["ref"],
            "The retained Git objects or receipts were lost")
    if lifecycle == "overlap":
        require(checked_conflict(worktrees["right"], evidence["conflict"]), "Retirement changed the conflicting sibling")
    else:
        require((worktrees["right"] / writer_path("right")).read_text() == writer_content("right"),
                "Retirement changed the unaffected sibling")
    require(len(script.requests) == start, "The worktree handoff dispatched another provider request")
    evidence.update(retirement=retired["retirement"], registration=registration, provider_requests_after_swarm=0,
                    origin_preserved=True, pass_checks=True)
    return evidence


def run_arm(arm, command, build, root, timeout, *, cut):
    return run_scale(arm, command, build, root, timeout, lifecycle=cut, graduate=wairu_lifecycle)


if __name__ == "__main__":
    raise SystemExit(fixture.run_suite(run_arm, __doc__, cuts=("disjoint", "overlap"),
                                       cut_help="Whether the two writers change disjoint paths or the same line"))
