"""Read bounded Git review evidence and bind a sealed council verdict to it."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from wairu.git_environment import repository_environment
from wairu.sessions.journal import contract_digest

if TYPE_CHECKING:
    from wairu.sessions.journal import SessionJournal

WORKTREE_REVIEW_SCHEMA = "wairu.worktree.review.v1"
WORKTREE_REVIEW_OPTIONS = ("approve", "changes-requested")
WORKTREE_REVIEW_QUESTION = (
    "Review whether this exact worktree change is ready to integrate. Look for regressions "
    "and missing verification. Base your recommendation on the supplied patch and test evidence."
)
_MAX_DIFF = 48 * 1024
_MAX_PACKET = 64 * 1024


def reviewer_profile(preset, roster_sha256, prompts_sha256, workspace, budget) -> dict:
    contract = {
        "version": 2, "preset": preset, "roster_sha256": roster_sha256,
        "prompts_sha256": prompts_sha256, "workspace": workspace, "budget": budget,
    }
    return {**contract, "sha256": contract_digest(contract)}


def pinned_council_id(evidence: dict) -> str:
    """One council per profile and exact admitted patch/check packet."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"wairu:worktree-council:{evidence['sha256']}").hex


def reviewer_prompts_digest(voter_system: str, facilitator_system: str | None) -> str:
    return contract_digest({"voter": voter_system, "facilitator": facilitator_system})


async def _diff(origin: Path, base: str, head: str) -> bytes:
    process = await asyncio.create_subprocess_exec(
        "git", "--no-replace-objects", "--literal-pathspecs", "-C", str(origin),
        "-c", "core.quotePath=true", "diff", "--no-renames", "--no-ext-diff", "--no-textconv",
        "--no-color", "--no-relative", "--full-index", "--src-prefix=a/", "--dst-prefix=b/", "--unified=3",
        "--diff-algorithm=myers", "--no-indent-heuristic", "--submodule=short", "--ignore-submodules=none",
        base, head, "--", stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, env={**repository_environment(), "LC_ALL": "C"},
    )
    assert process.stdout is not None
    try:
        async with asyncio.timeout(30):
            try:
                await process.stdout.readexactly(_MAX_DIFF + 1)
            except asyncio.IncompleteReadError as end:
                if await process.wait() == 0:
                    return end.partial
                raise ValueError("Git could not produce the selected worktree diff") from end
            raise ValueError("The complete worktree diff exceeds 48 KiB")
    except TimeoutError as exc:
        raise ValueError("Git timed out preparing the worktree diff") from exc
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.communicate()


def review_patch(origin: Path, base: str, head: str) -> str:
    diff = asyncio.run(_diff(origin, base, head))
    unsupported = rb"^(?:Binary files .+ differ|(?:index |(?:new |old |deleted )?file mode |(?:new |old )mode ).*\b160000)$"
    if b"\0" in diff or re.search(unsupported, diff, re.M):
        raise ValueError("This review requires a textual diff without binary or submodule changes")
    try:
        return diff.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("This review requires a UTF-8 textual diff") from exc


def review_packet(assignment, base, head, diff, paths, touched, runs, profile=None) -> dict:
    try:
        for path in touched:
            path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("This review requires UTF-8 Git paths") from exc
    evidence = {
        "schema": WORKTREE_REVIEW_SCHEMA,
        "assignment": assignment, "base": base, "head": head,
        "paths": paths, "touched_paths": touched, "diff": diff,
        "verifications": [
            {
                "seq": run["seq"], "state": run["state"], "returncode": run["returncode"],
                "timeout_seconds": run["timeout_seconds"],
                "executable": Path(run["argv"][0]).name,
                "argv_sha256": contract_digest({"argv": run["argv"]}),
                **({"check": run["check"]} if "check" in run else {}),
            }
            for run in runs
        ],
        **({"verification_round": runs[0]["round"], "profile_sha256": runs[0]["profile_sha256"]}
           if runs and "round" in runs[0] else {}),
        **({"reviewer_profile_sha256": profile["sha256"]} if profile else {}),
        **({"reviewer_profile_version": profile["version"]} if profile and profile["version"] >= 2 else {}),
    }
    if len(json.dumps(evidence, ensure_ascii=True).encode()) > _MAX_PACKET:
        raise ValueError("The complete worktree review packet exceeds 64 KiB")
    return {**evidence, "sha256": contract_digest(evidence)}


def _voted_with_evidence(events, selected, digest):
    requests = {}
    directions = (
        "seat", "resolved", "reported_model", "configured_instance", "destination_revision", "ballot", "worktree_delivery",
    )
    for event in events:
        body = event["body"]
        if event["kind"] == "seat.started":
            key = (body.get("brief_revision", 1), body["round"], body["seat"], body.get("attempt", 1))
            requests[key] = body["brief_sha256"]
        elif event["kind"] == "seat.returned":
            row = body["record"]
            delivery = row.get("worktree_delivery")
            key = (body.get("brief_revision", 1), body["round"], row["seat"], body.get("attempt", 1))
            if (
                row["status"] == "voted" and delivery and delivery["evidence_sha256"] == digest
                and requests.get(key) == delivery["brief_sha256"]
                and all(selected.get(key) == row.get(key) for key in directions)
            ):
                return True
    return False


def council_advice(
    journal: SessionJournal, council: str, seat: str | None, evidence: dict, decision: str, profile=None,
) -> dict:
    if not re.fullmatch(r"[0-9a-f]{32}", council):
        raise ValueError("Choose a recorded council ID")
    with journal.transaction() as db:
        stream = db.execute("SELECT workspace FROM streams WHERE id=? AND category='council'", (council,)).fetchone()
    if not stream:
        raise ValueError("Unknown recorded council")
    events = list(journal.replay(stream["workspace"], "council", council))
    if not events or events[-1]["kind"] != "council.closed":
        raise ValueError("The worktree council has no closed decision memo")
    opening, closing = events[0], events[-1]
    report = closing["body"]
    if profile and (
        council != pinned_council_id(evidence)
        or stream["workspace"] != profile["workspace"]
        or opening["body"].get("roster_preview", {}).get("sha256") != profile["roster_sha256"]
        or opening["body"].get("preset") != profile["preset"]
        or opening["body"].get("budget_id") != profile["budget"]
        or reviewer_prompts_digest(
            opening["body"].get("voter_system"), opening["body"].get("facilitator_system"),
        ) != profile["prompts_sha256"]
        or report.get("status") == "ended"
        or len(report.get("rounds", ())) != profile["preset"]["max_rounds"]
    ):
        raise ValueError("The council did not complete the pinned reviewer profile")
    if (
        opening["kind"] != "council.opened" or opening["body"].get("review_evidence") != evidence
        or report.get("review_evidence") != evidence or report.get("council_id") != council
        or tuple(report.get("options", ())) != WORKTREE_REVIEW_OPTIONS
    ):
        raise ValueError("The council did not review this exact worktree evidence")
    if seat is None:
        choice = report.get("recommendation")
        if choice is None:
            raise ValueError("The council was unresolved. Choose a recorded voting seat to cite its advice")
        selected = [
            row for row in report["seats"]
            if row["status"] == "voted" and row["ballot"]["choice"] == choice
        ]
    else:
        selected = [row for row in report.get("seats", ()) if row["seat"] == seat and row["status"] == "voted"]
        if len(selected) != 1:
            raise ValueError("Choose a seat with a recorded vote in the closed memo")
        choice = selected[0]["ballot"]["choice"]
    if choice != decision:
        raise ValueError("The selected council advice does not match the requested decision")
    if not selected or not all(_voted_with_evidence(events, row, evidence["sha256"]) for row in selected):
        raise ValueError("Council votes lack matching worktree delivery receipts")
    return {
        "id": council, "seq": closing["seq"], "evidence_sha256": evidence["sha256"],
        **({"reviewer_profile_sha256": profile["sha256"]} if profile else {}),
        **({"seat": seat} if seat is not None else {}),
        "voters": [
            {key: row[key] for key in
             ("seat", "resolved", "reported_model", "configured_instance", "destination_revision") if key in row}
            for row in selected
        ],
    }
