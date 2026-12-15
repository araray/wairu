"""Read bounded Git review evidence and bind a sealed council verdict to it."""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from wairu.git_environment import GitOutputLimit, read_git_output
from wairu.sessions.journal import contract_digest
from wairu.sessions.session_redaction import redact_known_secrets
from wairu.sessions.worktree_verifiers import (
    COUNTER_REPORT,
    counter_evidence,
    format_verifier_counters,
    verifier_conflict_evidence,
)

if TYPE_CHECKING:
    from wairu.sessions.journal import SessionJournal

WORKTREE_REVIEW_SCHEMA = "wairu.worktree.review.v1"
WORKTREE_REVIEW_OPTIONS = ("approve", "changes-requested")
WORKTREE_REVIEW_QUESTION = (
    "Review whether this exact worktree change is ready to integrate. Look for regressions "
    "and missing verification. Base your recommendation on the supplied patch and test evidence."
)
_DEFAULT_LIMITS = {"max_diff_bytes": 48 * 1024, "max_packet_bytes": 64 * 1024}
DEFAULT_PIN_WAIT_SECONDS = 10.0
MIN_REVIEW_CONTEXT_LINES = 3
DEFAULT_REVIEW_CONTEXT_LINES = 12


class WorktreeReviewSize(ValueError):
    """The complete diff or serialized packet exceeds its configured limit."""


def worktree_review_context_lines(value: int) -> int:
    if type(value) is not int or not MIN_REVIEW_CONTEXT_LINES <= value <= 100:
        raise ValueError("Worktree review context_lines must be an integer from 3 to 100")
    return value


def worktree_review_pin_wait(value: int | float) -> float:
    if type(value) not in (int, float) or not 0 <= value <= (2**31 - 1) / 1000:
        raise ValueError("Worktree review pin_wait_seconds must be a nonnegative SQLite timeout in seconds")
    return float(value)


def worktree_review_limits(settings: dict | None) -> dict[str, int]:
    if settings is None:
        return _DEFAULT_LIMITS.copy()
    if not isinstance(settings, dict) or settings.keys() - _DEFAULT_LIMITS.keys():
        raise ValueError("Worktree review settings accept max_diff_bytes and max_packet_bytes")
    limits = {**_DEFAULT_LIMITS, **settings}
    for name, value in limits.items():
        if type(value) is not int or not 0 < value < 2**53:
            raise ValueError(f"Worktree review {name} must be a positive byte count")
    return limits


def _limit_label(size: int) -> str:
    return f"{size // 1024} KiB" if size % 1024 == 0 else f"{size} bytes"


def worktree_council_arguments(packet):
    args = ["--worktree", packet["assignment"], "--base", packet["base"], "--head", packet["head"]]
    for check in packet["verifications"]:
        args.extend(("--verification", str(check["seq"])))
    for seat, paths in packet.get("focus", {}).get("seats", {}).items():
        for path in paths:
            args.extend(("--worktree-focus", f"{seat}={path}"))
    return args


def worktree_council_summary(packet):
    lines = [f"Committed worktree · {packet['assignment']}", f"Base {packet['base']}", f"Head {packet['head']}"]
    if "context_lines" in packet:
        lines.append(f"Git context · {packet['context_lines']} lines around changes")
    lines.extend(f"  {json.dumps(path, ensure_ascii=False)}" for path in packet["paths"])
    if recovery := packet.get("recovered_draft"):
        lines.append(f"Recovered {recovery['draft_commit']} · {recovery['check']} {recovery['state']}"
                     f" · original edit #{recovery['edit_receipt']}")
    for check in packet["verifications"]:
        lines.append(f"{check.get('check', check['executable'])} · {check['state']} · verification #{check['seq']}")
        if purpose := check.get("review_purpose"):
            lines.append(f"  {purpose}")
        if counters := check.get("counters"):
            lines.append(f"  {format_verifier_counters(counters)}")
        if error := check.get("report_error"):
            lines.append(f"  Structured report {error}")
    return lines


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


async def _diff(origin: Path, base: str, head: str, limit: int, context_lines: int, paths: tuple[str, ...]) -> bytes:
    try:
        return await read_git_output(
            origin, "-c", "core.quotePath=true", "diff", "--no-renames", "--no-ext-diff", "--no-textconv",
            "--no-color", "--no-relative", "--full-index", "--src-prefix=a/", "--dst-prefix=b/",
            f"--unified={context_lines}",
            "--diff-algorithm=myers", "--no-indent-heuristic", "--submodule=short", "--ignore-submodules=none",
            base, head, "--", *paths, limit=limit,
        )
    except GitOutputLimit as exc:
        raise WorktreeReviewSize(f"The complete worktree diff exceeds {_limit_label(limit)}") from exc
    except ValueError as exc:
        if isinstance(exc.__cause__, TimeoutError):
            raise ValueError("Git timed out preparing the worktree diff") from exc
        raise ValueError("Git could not produce the selected worktree diff") from exc


def review_patch(origin: Path, base: str, head: str, *, limits=None, path: str | None = None, paths: tuple[str, ...] = (),
                 context_lines: int = MIN_REVIEW_CONTEXT_LINES) -> str:
    if path is not None and paths:
        raise ValueError("Choose either a single path or a sequence of paths for the review.")
    configured = worktree_review_limits(limits)
    diff = asyncio.run(_diff(origin, base, head, configured["max_diff_bytes"], context_lines,
                            (path,) if path is not None else paths))
    unsupported = rb"^(?:Binary files .+ differ|(?:index |(?:new |old |deleted )?file mode |(?:new |old )mode ).*\b160000)$"
    if b"\0" in diff or re.search(unsupported, diff, re.M):
        raise ValueError("This review requires a textual diff without binary or submodule changes")
    try:
        return diff.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("This review requires a UTF-8 textual diff") from exc


def review_paths(origin: Path, base: str, head: str, *, limits=None) -> tuple[str, ...]:
    """List the paths in the exact Git comparison under an output bound."""
    limit = worktree_review_limits(limits)["max_packet_bytes"]
    try:
        names = asyncio.run(read_git_output(
            origin, "diff", "--name-only", "-z", "--no-relative", "--no-renames", "--no-ext-diff",
            "--ignore-submodules=none", base, head, "--", limit=limit,
        )).removesuffix(b"\0")
        return tuple(names.decode("utf-8").split("\0")) if names else ()
    except GitOutputLimit as exc:
        raise WorktreeReviewSize(f"The complete path inventory exceeds {_limit_label(limit)}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError("File selection requires UTF-8 Git paths") from exc


def _review_check(run, check):
    receipt = {
        "seq": run["seq"], "state": run["state"], "returncode": run["returncode"],
        "timeout_seconds": run["timeout_seconds"],
        "executable": Path(run["argv"][0]).name,
        "argv_sha256": contract_digest({"argv": run["argv"]}),
        **({"check": run["check"]} if "check" in run else {}),
        **verifier_conflict_evidence(run),
    }
    if check is not None and "review_purpose" in check:
        if (run["argv"] != check["argv"] or run["timeout_seconds"] != check["timeout_seconds"]
                or run.get("report") != check.get("report")):
            raise ValueError("The verifier receipt differs from its pinned check")
        receipt["review_purpose"] = redact_known_secrets(check["review_purpose"])
        if check.get("report") == COUNTER_REPORT:
            receipt.update(counter_evidence(run))
    return receipt


def review_packet(assignment, base, head, diff, paths, touched, runs, profile=None, *, limits=None,
                  verifier_profile=None, context_lines=MIN_REVIEW_CONTEXT_LINES) -> dict:
    try:
        for path in touched:
            path.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("This review requires UTF-8 Git paths") from exc
    checks = {check["name"]: check for check in (verifier_profile or {}).get("checks", ())}
    evidence = {
        "schema": WORKTREE_REVIEW_SCHEMA,
        "assignment": assignment, "base": base, "head": head,
        "paths": paths, "touched_paths": touched, "diff": diff,
        "verifications": [_review_check(run, checks.get(run.get("check"))) for run in runs],
        **({"verification_round": runs[0]["round"], "profile_sha256": runs[0]["profile_sha256"]}
           if runs and "round" in runs[0] else {}),
        **({"reviewer_profile_sha256": profile["sha256"]} if profile else {}),
        **({"reviewer_profile_version": profile["version"]} if profile and profile["version"] >= 2 else {}),
    }
    configured = worktree_review_limits(limits)
    if limits is not None:
        evidence["review_limits"] = configured
    if context_lines != MIN_REVIEW_CONTEXT_LINES:
        evidence["context_lines"] = context_lines
    return _seal_review_packet(evidence, configured["max_packet_bytes"])


def _seal_review_packet(evidence, packet_limit):
    if len(json.dumps(evidence, ensure_ascii=True).encode()) > packet_limit:
        raise WorktreeReviewSize(f"The complete worktree review packet exceeds {_limit_label(packet_limit)}")
    return {**evidence, "sha256": contract_digest(evidence)}


def with_recovered_draft(packet, provenance, exit_code):
    """Bind the historical check to the current review without exposing its output."""
    evidence = {key: value for key, value in packet.items() if key != "sha256"}
    evidence["recovered_draft"] = {key: provenance[key] for key in (
        "assignment", "batch_id", "member", "generation", "stream_origin", "turn_id", "edit_receipt",
        "draft_commit", "run", "check", "state", "evidence_sha256",
    )} | {"exit_code": exit_code}
    return _seal_review_packet(evidence, worktree_review_limits(packet.get("review_limits"))["max_packet_bytes"])


def _matches_review_packet(recorded, current):
    if recorded == current:
        return True
    if not isinstance(recorded, dict) or "recovered_draft" in recorded or "recovered_draft" not in current:
        return False
    legacy = {key: value for key, value in current.items() if key not in {"recovered_draft", "sha256"}}
    return recorded == {**legacy, "sha256": contract_digest(legacy)}


def worktree_focus(selectors: list[str], seats: set[str]) -> dict[str, list[str]]:
    scopes: dict[str, list[str]] = {}
    for selection in selectors:
        seat, separator, path = selection.partition("=")
        if not separator or seat not in seats or not path:
            raise ValueError("Choose a worktree focus as SEAT=PATH for a named voting seat")
        paths = scopes.setdefault(seat, [])
        if path in paths:
            raise ValueError(f"Worktree focus repeats {path!r} for seat {seat!r}")
        paths.append(path)
    return scopes


def focus_review_packet(origin: Path, packet: dict, scopes: dict[str, list[str]]) -> dict:
    """Pin complete literal file patches by their spans in the shared evidence."""
    diff = packet["diff"]
    limits = packet.get("review_limits")
    sections = {}
    for path in sorted({path for paths in scopes.values() for path in paths}):
        if path not in packet["paths"]:
            raise ValueError(f"Worktree focus path {path!r} is absent from the candidate patch")
        excerpt = review_patch(origin, packet["base"], packet["head"], limits=limits, path=path,
                               context_lines=packet.get("context_lines", MIN_REVIEW_CONTEXT_LINES))
        start = diff.find(excerpt)
        end = start + len(excerpt)
        if (not excerpt.startswith("diff --git ") or "\ndiff --git " in excerpt or start < 0
                or (start and diff[start - 1] != "\n") or diff.rfind(excerpt) != start
                or (end != len(diff) and not diff.startswith("diff --git ", end))):
            raise ValueError(f"Cannot isolate the exact patch for worktree focus path {path!r}")
        sections[path] = [start, end]
    evidence = {key: value for key, value in packet.items() if key != "sha256"}
    evidence["focus"] = {
        "seats": {seat: sorted(paths, key=lambda path: sections[path][0]) for seat, paths in scopes.items()},
        "sections": sections,
    }
    return _seal_review_packet(evidence, worktree_review_limits(limits)["max_packet_bytes"])


def focused_review_view(packet: dict, seat: str) -> dict:
    base = {key: value for key, value in packet.items() if key != "focus"}
    paths = packet["focus"]["seats"].get(seat)
    if paths is None:
        return base
    sections = packet["focus"]["sections"]
    base["diff"] = "".join(packet["diff"][start:end] for start, end in (sections[path] for path in paths))
    base["focus"] = {
        "included_paths": paths,
        "omitted_paths": [path for path in packet["paths"] if path not in paths],
        "guidance": "Assess the included patches. The listed omitted paths are outside this seat's review.",
    }
    return base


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
    admitted = opening["body"].get("review_evidence")
    if isinstance(admitted, dict) and "focus" in admitted:
        raise ValueError("Focused worktree councils provide advice. Use a complete worktree review for integration.")
    matches = _matches_review_packet(admitted, evidence)
    if matches:
        evidence = admitted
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
        opening["kind"] != "council.opened" or not matches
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
    vote_events = {}
    if retry := opening["body"].get("ballot_retry"):
        from wairu.sessions.council_ballot_retry import load_ballot_retry_parent, verify_ballot_retry

        verify_ballot_retry(council, events)
        with journal.transaction() as db:
            _, carried = load_ballot_retry_parent(db, stream["workspace"], retry)
        origins = {}
        for row in selected:
            if carried.get(row["seat"]) == row and (source := row["carried_from"].get("council_id")):
                if source not in origins:
                    origins[source] = list(journal.replay(stream["workspace"], "council", source))
                vote_events[row["seat"]] = origins[source]
    if not selected or not all(
        _voted_with_evidence(vote_events.get(row["seat"], events), row, evidence["sha256"]) for row in selected
    ):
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
