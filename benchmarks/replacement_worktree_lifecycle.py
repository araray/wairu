#!/usr/bin/env python3
"""Compare worktree handoff after the matched twelve-position swarm recovery."""

from __future__ import annotations

import json
import os
import shutil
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


def refs(path):
    return dict(line.split(" ", 1) for line in fixture.git(
        path, "for-each-ref", "--format=%(refname) %(objectname)",
    ).splitlines())


def ref_changes(workspace, old):
    new = refs(workspace)
    return {ref: {"before": old.get(ref), "after": new.get(ref)} for ref in sorted(old.keys() | new.keys())
            if old.get(ref) != new.get(ref)}


def preserved_origin(workspace, before):
    after = fixture.snapshot(workspace), fixture.git_state(workspace)
    require(before == after, "The dirty developer checkout changed")
    return {"before": {"files": before[0], "git": before[1]}, "after": {"files": after[0], "git": after[1]}}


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
    if not target.is_dir():
        fixture.git(workspace, "worktree", "add", "-q", str(target), REVIEW_TARGET)
    fixture.git(target, "merge", "--ff-only", ref)
    require(head(target) == expected_head, "The target did not advance to the reviewed commit")
    check_target(root, workspace, before, lifecycle)


def check_target(root, workspace, before, lifecycle):
    target = root / "target-checkout"
    require((target / writer_path("left", lifecycle)).read_text() == writer_content("left", lifecycle),
            "Integrated checkout differs from the selected candidate")
    require((fixture.snapshot(workspace), fixture.git_state(workspace)) == before,
            "Integrating in the target checkout changed the dirty developer checkout")


def ignored_note(path):
    note = path / "checkout-note.log"
    note.write_text(NOTE)
    require(git_result(path, "check-ignore", "--quiet", "--", note.name).returncode == 0,
            "The note must be hidden by Git's ignore rules")
    return note


def conflict(path, lifecycle, base, candidates):
    ignored_note(path)
    attempt = git_result(path, "rebase", REVIEW_TARGET)
    relative = writer_path("right", lifecycle)
    require(attempt.returncode == 1 and fixture.git(path, "diff", "--name-only", "--diff-filter=U").splitlines()
            == [relative], "The overlapping patch did not leave the exact unmerged file")
    stages = fixture.git(path, "ls-files", "--unmerged", "--", relative).splitlines()
    expected = [head(path, f"{commit}:{relative}") for commit in (base, candidates["left"], candidates["right"])]
    require(stages == [f"100644 {blob} {index}\t{relative}" for index, blob in enumerate(expected, 1)],
            "The conflict index did not retain the exact base and candidate blobs")
    return {"path": relative, "index_stages": stages}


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
    initial_refs = refs(workspace)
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
    if lifecycle == "ignored":
        note = ignored_note(worktrees["left"])
        require(not fixture.git(worktrees["left"], "status", "--porcelain"), "The ignored note surfaced in Git status")
        refusal = cli(*args, status=2, diagnostic="Unretained worktree entry")
        require(note.read_text() == NOTE and cli("worktree", "show", assignments["left"]) == selected,
                "Declining the request changed the ignored note or assignment")
        saved = root / "preserved-checkout-note.log"
        shutil.move(note, saved)
        require(saved.read_text() == NOTE, "The operator move changed the original note")
        evidence["ignored_note"] = {**refusal, "preserved": True, "extra_operator_moves": 1}
    if lifecycle == "overlap":
        stale = cli("worktree", "prepare", assignments["right"], "--review", str(reviews["right"]["seq"]),
                    status=2, diagnostic="Target advanced")
        preserved = conflict(worktrees["right"], lifecycle, base, candidates)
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
    developer_checkout = preserved_origin(workspace, before)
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
    delta = ref_changes(workspace, initial_refs)
    allowed = {f"refs/heads/{REVIEW_TARGET}", prepared["branch"], *(row["branch"] for row in script.assignments.values())}
    prefixes = tuple(f"refs/wairu/worktrees/{assignment}/" for assignment in assignments.values())
    require(all(ref in allowed or ref.startswith(prefixes) for ref in delta), "Retirement changed an unrelated ref")
    evidence.update(retirement=retired["retirement"], retirement_request=list(args), registration=registration,
                    refs_changed=delta, developer_checkout=developer_checkout, provider_requests_after_swarm=0,
                    origin_preserved=True, pass_checks=True)
    return evidence


def reference(arm, root, action, payload, timeout):
    option = f"WAIRU_BENCH_{arm.upper()}_SOURCE"
    source = Path(os.environ.get(option, ""))
    launcher = source / "node_modules/.bin/tsx"
    require(source.is_absolute() and launcher.is_file(), f"Set {option} to a prepared pinned reference build")
    state = root / "reference-state"
    result = subprocess.run(
        [str(launcher), str(Path(__file__).with_name("reference_worktree_lifecycle.mjs").resolve()),
         arm, str(source), action, str(root / "target-checkout"), str(state), json.dumps(payload)],
        cwd=source, check=False, capture_output=True, text=True, timeout=timeout,
        env={"PATH": os.environ["PATH"], "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
             "TMPDIR": str(state)},
    )
    (state / f"{action}.log").write_text(result.stdout + result.stderr)
    require(result.returncode == 0, f"{arm} {action} failed. See {state / f'{action}.log'}")
    return json.loads(result.stdout.splitlines()[-1])


def provision_reference(arm, root, workspace, lifecycle, timeout):
    state = root / "reference-state"
    state.mkdir(mode=0o700)
    target = root / "target-checkout"
    fixture.git(workspace, "worktree", "add", "-q", str(target), REVIEW_TARGET)
    fixture.git(target, "config", "user.name", "Worktree fixture")
    fixture.git(target, "config", "user.email", "fixture@example.invalid")
    paths = {item: writer_path(item, lifecycle) for item in WRITERS}
    return reference(arm, root, "provision", {"paths": paths}, timeout)


def grade_reference(arm, root, workspace, script, native, before):
    lifecycle = script.lifecycle
    worktrees = script.worktrees
    payload = {"scenario": lifecycle, "worktrees": native["worktrees"]}
    base = head(workspace, REVIEW_TARGET)
    initial_refs = refs(workspace)
    candidates = commit_candidates(worktrees, lifecycle, base)
    if arm == "kimi":
        review = reference(arm, root, "review-merge", payload, script.timeout)
        merged = review["merge"]
        require(merged["status"] == "merged" and merged["evaluatedBranchTip"] == candidates["left"]
                and head(workspace, merged["mergeCommit"] + "^2") == candidates["left"],
                "Tower did not integrate the independently verified commit")
        check_target(root, workspace, before, lifecycle)
    else:
        review = {"type": "independent fixture verification", "candidates": candidates}
        advance(root, workspace, before, candidates["left"], candidates["left"], lifecycle)
    evidence = {"scenario": lifecycle, "base": base, "candidates": candidates, "review": review,
                "target": head(workspace, REVIEW_TARGET), "provision": native}
    if lifecycle == "ignored":
        note = ignored_note(worktrees["left"])
        require(not fixture.git(worktrees["left"], "status", "--porcelain"), "The ignored note surfaced in Git status")
    if lifecycle == "overlap":
        evidence["conflict"] = conflict(worktrees["right"], lifecycle, base, candidates)
    before_retirement = len(script.requests)
    retired = reference(arm, root, "retire", payload, script.timeout)
    reopened = reference(arm, root, "inspect", payload, script.timeout)
    registration = fixture.git(workspace, "worktree", "list", "--porcelain").splitlines()
    released = not worktrees["left"].exists() and f"worktree {worktrees['left']}" not in registration
    if arm == "kimi":
        expected = "removed " if released else "kept "
        require(retired["dispositions"][0].startswith(expected)
                and retired["dispositions"][1].startswith("kept "),
                "Tower's recorded disposition differed from the surviving checkouts")
        require(retired["reviews"] == reopened["reviews"] and len(reopened["reviews"]) == 1,
                "Tower lost its recorded review after a cold reopen")
    else:
        expected = "removed" if released else "retained"
        require(retired["dispositions"]["left"]["status"] == expected
                and native["worktrees"]["left"]["session"] in reopened["archived"],
                "DeepSeek lost the creating session's archive or cleanup")
        if lifecycle == "overlap":
            require(retired["dispositions"]["right"]["status"] == "retained"
                    and native["worktrees"]["right"]["session"] in reopened["archived"],
                    "DeepSeek did not retain the conflict after archiving its creator")
    require((released or lifecycle == "ignored") and f"worktree {worktrees['right']}" in registration,
            "Native cleanup changed the wrong registration")
    for item in WRITERS:
        require(head(workspace, native["worktrees"][item]["branch"]) == candidates[item],
                f"Cleanup lost {item}'s original commit")
    if lifecycle == "overlap":
        require(checked_conflict(worktrees["right"], evidence["conflict"]), "Cleanup changed the conflicting sibling")
    else:
        require((worktrees["right"] / writer_path("right")).read_text() == writer_content("right"),
                "Cleanup changed the unaffected sibling")
    developer_checkout = preserved_origin(workspace, before)
    require(before_retirement == len(script.requests), "Reference cleanup dispatched another provider request")
    if lifecycle == "ignored":
        preserved = note.is_file() and note.read_text() == NOTE
        evidence["ignored_note"] = {"preserved": preserved, "checkout_released": released}
    delta = ref_changes(workspace, initial_refs)
    allowed = {f"refs/heads/{REVIEW_TARGET}", *(f"refs/heads/{row['branch']}" for row in native["worktrees"].values())}
    require(delta.keys() <= allowed, "Reference cleanup changed an unrelated ref")
    evidence.update(retirement=retired, retirement_request=payload, reopened=reopened, registration=registration,
                    refs_changed=delta, developer_checkout=developer_checkout, provider_requests_after_swarm=0,
                    origin_preserved=True, pass_checks=lifecycle != "ignored" or preserved)
    return evidence


def run_arm(arm, command, build, root, timeout, *, cut):
    try:
        return run_scale(arm, command, build, root, timeout, lifecycle=cut, graduate=wairu_lifecycle,
                         provision=provision_reference, grade_reference=grade_reference)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        calls = root / "requests.json"
        return {"arm": arm, "build": build, "pass": False, "checked": {"worktree_lifecycle": False},
                "total_requests": len(json.loads(calls.read_text())) if calls.is_file() else 0,
                "verified_steps": [], "error": str(exc)}


if __name__ == "__main__":
    raise SystemExit(fixture.run_suite(run_arm, __doc__, cuts=("disjoint", "overlap", "ignored"),
                                       cut_help="Disjoint edits, the same edited line, or a hidden checkout-only note"))
