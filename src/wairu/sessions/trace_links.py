"""Project and verify workspace-scoped tool links from a private trace."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from wairu.sessions.batch_patch import PATCH_FILES, PATCH_OBSERVED
from wairu.sessions.coding_receipts import (
    matches_editor_handoff_result,
    valid_editor_patch_offer,
    valid_single_editor_offer,
)
from wairu.sessions.file_publication import PUBLICATION_LABELS, UNCONFIRMED_PUBLICATION
from wairu.sessions.journal import SessionJournal, default_journal
from wairu.sessions.managed_jobs import MANAGED_ADOPTED, START_MANAGED_JOB
from wairu.sessions.mutation_preview import MUTATING_FILE_TOOLS
from wairu.sessions.process_jobs import (
    JOB_WAIT_TOOLS,
    START_TERMINAL,
    STEER_SWARM,
    SWARM_JOB_START_TOOLS,
    SWARM_REVIEW_RECONCILED,
    TERMINAL_ADOPTED,
    TERMINAL_CONTROL_ADOPTED,
    TERMINAL_CONTROL_TOOLS,
)
from wairu.sessions.process_usage import format_resource_usage, recorded_shell_usage
from wairu.sessions.test_output import format_test_output_rows, observed_test_output
from wairu.sessions.tool_outcomes import (
    shell_detached,
    shell_exit_details,
    tool_effect_ok,
    tool_error_summary,
)
from wairu.sessions.trace_context import PUBLIC_TOOLS, PUBLIC_WEB_TOOLS

_TITLES = {
    "effect.started": "Tool invocation reached start",
    "effect.succeeded": "Tool effect completed",
    "effect.failed": "Tool effect failed",
    "approval.denied": "Approval denied",
    "effect.reconciled": "Reconciled effect",
}
_CURSOR_LIMIT = 2**63 - 1
_CATALOG_STATES = ("advertised", "not_advertised", "resolved", "not_resolved")
_COMPLETION_KINDS = ("effect.succeeded", "effect.failed")


def _cursor(value):
    return type(value) is int and 0 < value <= _CURSOR_LIMIT


def model_start_link(row, *, turn_bound):
    if row["kind"] != "attempt.started" or "journal_seq" not in row:
        return None
    step, sequence, attempt = row.get("step"), row["journal_seq"], row.get("attempt")
    if not turn_bound or not _cursor(sequence) or not _cursor(attempt) or type(step) is not int or step < 0:
        raise ValueError("Invalid model start link")
    return {"kind": "attempt.started", "journal_seq": sequence, "attempt": attempt, "step": step}


def proposal_link(row, *, turn_bound):
    """Validate an optional proposal position without exposing the wire call ID."""
    if row["kind"] != "call.proposed":
        return None
    if "catalog" in row and row["catalog"] not in _CATALOG_STATES:
        raise ValueError("Invalid tool catalog observation")
    fields = {"proposal_sequence", "step", "invocation"}
    if not fields & row.keys():
        return None
    if (not turn_bound or not fields <= row.keys() or not _cursor(row.get("call"))
            or not _cursor(row["proposal_sequence"]) or not _cursor(row["invocation"])
            or type(row["step"]) is not int or not 0 <= row["step"] <= _CURSOR_LIMIT):
        raise ValueError("Invalid recorded tool proposal link")
    return {"proposal_sequence": row["proposal_sequence"], "step": row["step"], "invocation": row["invocation"]}


def effect_link(row, *, turn_bound):
    """Accept new links on existing trace events and preserve older recovery pointers."""
    kind, sequence = row["kind"], row.get("journal_seq")
    if kind == "effect.reconciled":
        return {"kind": kind, "journal_seq": sequence}
    if kind not in _TITLES or "journal_seq" not in row:
        return None
    step = row.get("step")
    if not turn_bound or not _cursor(sequence) or type(step) is not int or not 0 <= step <= _CURSOR_LIMIT:
        raise ValueError("Invalid tool link scope or cursor")
    call = row.get("call")
    if not _cursor(call):
        raise ValueError("Invalid tool link call ordinal")
    proposal = row.get("proposal_sequence")
    if not _cursor(proposal) or proposal >= sequence:
        raise ValueError("Invalid proposal cursor for a tool link")
    tool = row.get("tool")
    if not isinstance(tool, str) or (tool != "other" and tool not in PUBLIC_TOOLS):
        raise ValueError("Invalid tool link label")
    link = {"kind": kind, "journal_seq": sequence, "call": call, "step": step,
            "proposal_sequence": proposal, "tool": tool}
    for field in ("approval_sequence", "effect_sequence"):
        if field in row:
            prior = row[field]
            if (kind == "approval.denied" or (kind == "effect.started" and field == "effect_sequence")
                or not _cursor(prior) or not proposal < prior < sequence):
                raise ValueError("Invalid predecessor cursor for a tool link")
            link[field] = prior
    if link.get("approval_sequence", 0) >= link.get("effect_sequence", sequence):
        raise ValueError("Tool link approval follows its effect start")
    return link


def merge_result_links(previous: dict | None, link: dict) -> dict:
    """Recognize the completion-then-reconciliation pair emitted by old writers."""
    if previous is None or previous == link:
        return link
    if link["kind"] == "effect.reconciled" and previous["journal_seq"] == link["journal_seq"]:
        if previous["kind"] in _COMPLETION_KINDS and "effect_sequence" in previous:
            return {**previous, **link, "legacy_completion_kind": previous["kind"]}
        if previous["kind"] == "effect.reconciled" and "legacy_completion_kind" in previous:
            return previous
    raise ValueError("Conflicting tool links at the same journal sequence")


def _event(journal, workspace, turn, sequence):
    if not _cursor(sequence):
        raise ValueError("Invalid journal sequence")
    try:
        rows = journal.events(workspace, "coding", turn, after=sequence - 1, limit=1)
    except sqlite3.Error as exc:
        raise ValueError("Could not read the local effect receipt") from exc
    if not rows or rows[0]["seq"] != sequence or not isinstance(rows[0]["body"], dict):
        raise ValueError("Effect receipt unavailable in this workspace")
    return rows[0]["kind"], rows[0]["body"]


def _reconciled(kind, body, sequence):
    step = body.get("step")
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError("Invalid effect step")
    if (
        kind == "effect.started" and isinstance(body.get("proof"), dict)
        and isinstance(body["proof"].get("swarm"), dict) and step is not None
    ):
        tool, disposition = "agent_swarm", "Saved swarm effect start"
    elif kind == "tool.result" and body.get("executed") is True:
        result = body.get("result")
        if not isinstance(result, dict) or type(result.get("success")) is not bool:
            raise ValueError("Invalid recovered tool result")
        tool = result.get("tool_name")
        completion = body.get("shell_completion")
        if "mcp_owner_result" in body:
            from wairu.sessions.mcp_recovery import MCP_OWNER_RESULT

            observation = body["mcp_owner_result"]
            if (not isinstance(observation, dict) or observation.keys() != {"effect_sequence", "reviewed_at"}
                    or not _cursor(observation["effect_sequence"]) or observation["effect_sequence"] >= sequence
                    or observation["reviewed_at"] != sequence - 1 or step is None
                    or not isinstance(tool, str) or not tool or result.get("recovery") != MCP_OWNER_RESULT):
                raise ValueError("Recovery receipt lacks an operator-observed MCP result")
            disposition = "Operator-observed MCP result reused" if result["success"] else "Operator-observed MCP failure reused"
        elif "shell_owner_result" in body:
            from wairu.sessions.shell_recovery import SHELL_OWNER_RESULT

            observation = body["shell_owner_result"]
            if (not isinstance(observation, dict) or observation.keys() != {"effect_sequence", "reviewed_at"}
                    or not _cursor(observation["effect_sequence"]) or observation["effect_sequence"] >= sequence
                    or observation["reviewed_at"] != sequence - 1 or step is None
                    or tool != "run_command" or result.get("recovery") != SHELL_OWNER_RESULT):
                raise ValueError("Recovery receipt lacks an operator-observed shell result")
            disposition = "Operator-observed shell exit reused" if result["success"] else "Operator marked shell outcome unknown"
        elif (tool in MUTATING_FILE_TOOLS and (error := result.get("error_code")) in PUBLICATION_LABELS
              and result.get("recovery") == error and result["success"] is False):
            disposition = ("Single-file publication unconfirmed" if error == UNCONFIRMED_PUBLICATION
                           else "Approved pre-image observed")
        elif result["success"] is not True:
            raise ValueError("Invalid recovered tool result")
        elif tool in ("patch_file", "edit_file", "write_file") and result.get("recovery") == "post_image_observed":
            disposition = "Approved post-image observed"
        elif tool == PATCH_FILES and result.get("recovery") == PATCH_OBSERVED and step is not None:
            disposition = "Patch file states observed"
        elif tool == "run_command" and type(completion) is int and 0 < completion < sequence and step is not None:
            disposition = "Saved shell completion reused"
        elif tool == START_TERMINAL and result.get("recovery") == TERMINAL_ADOPTED and step is not None:
            payload = result.get("result")
            if not isinstance(payload, dict) or payload.get("terminal") != "pty":
                raise ValueError("Recovery receipt lacks a terminal admission")
            disposition = "Saved terminal admission reused"
        elif tool in TERMINAL_CONTROL_TOOLS and result.get("recovery") == TERMINAL_CONTROL_ADOPTED and step is not None:
            if not isinstance(result.get("result"), dict):
                raise ValueError("Recovery receipt lacks a terminal dispatch")
            disposition = "Saved terminal dispatch reused"
        elif tool == START_MANAGED_JOB and result.get("recovery") == MANAGED_ADOPTED and step is not None:
            payload = result.get("result")
            if not isinstance(payload, dict) or not isinstance(payload.get("generation"), str):
                raise ValueError("Recovery receipt lacks a managed job admission")
            disposition = "Saved Docker admission reused"
        elif tool in SWARM_JOB_START_TOOLS and result.get("recovery") == SWARM_REVIEW_RECONCILED and step is not None:
            payload = result.get("result")
            if not isinstance(payload, dict) or not all(isinstance(payload.get(key), str) for key in ("job_id", "batch_id")):
                raise ValueError("Recovery receipt lacks a swarm admission")
            disposition = "Verified original swarm review admission"
        else:
            raise ValueError("Receipt does not identify a reconciled effect")
    else:
        raise ValueError("Receipt does not identify a reconciled effect")
    return {**({"step": step} if step is not None else {}), "tool": tool, "disposition": disposition,
            **recorded_shell_usage(body)}


def inspect_effect_link(journal: SessionJournal, workspace: str, turn: str, link: dict) -> dict:
    return verify_effect_link(lambda sequence: _event(journal, workspace, turn, sequence), link)


def verify_effect_link(event, link):
    """Apply the same link checks to an exact cursor reader or an ordered journal snapshot."""
    sequence = link["journal_seq"]
    kind, body = event(sequence)
    if link["kind"] == "effect.reconciled":
        detail = _reconciled(kind, body, sequence)
        if completion := link.get("legacy_completion_kind"):
            if completion not in _COMPLETION_KINDS or "effect_sequence" not in link:
                raise ValueError("Invalid recovered result completion link")
            verify_effect_link(event, {**link, "kind": completion})
        return {**link, **detail}
    if type(body.get("step")) is not int or body["step"] != link["step"]:
        raise ValueError("Tool link points to a different model step")
    proposal_kind, proposal = event(link["proposal_sequence"])
    calls = proposal.get("calls")
    if (
        proposal_kind not in ("attempt.settled", "attempt.reconciled")
        or type(proposal.get("step")) is not int or proposal["step"] != link["step"]
        or not isinstance(calls, list)
    ):
        raise ValueError("Tool link does not identify the settled proposal")
    if link["kind"] == "approval.denied":
        if kind != "approval.decided" or body.get("approved") is not False:
            raise ValueError("Tool link does not identify a denied approval")
        _check_proposal(calls, body.get("call_id"), link["tool"])
        return {**link, "disposition": "Denied before execution"}

    if link["kind"] == "effect.started":
        if kind != "effect.started":
            raise ValueError("Tool link does not identify the invocation start")
        wire = body.get("call_id")
        name = _check_proposal(calls, wire, link["tool"])
        predecessors = _check_predecessors(event, link, wire)
        handoff = _editor_handoff(name, body, predecessors.get("approval_sequence"))
        if handoff and "versioned" in handoff:
            return {**link, "disposition": "Versioned editor apply offered"}
        return {**link, "disposition": "Editor handoff offered" if handoff else "Invocation start observed"}

    result = body.get("result")
    if (
        kind != "tool.result" or body.get("executed") is not True or body.get("pending") is not None
        or not isinstance(result, dict)
    ):
        raise ValueError("Tool link does not match the settled result")
    wire = result.get("call_id")
    name = _check_proposal(calls, wire, link["tool"])
    if result.get("tool_name") != name or tool_effect_ok(name, result) != (link["kind"] == "effect.succeeded"):
        raise ValueError("Tool link does not match the settled result")
    predecessors = _check_predecessors(event, link, wire)
    detail = {**link, **tool_error_summary(result),
              "disposition": "Succeeded" if link["kind"] == "effect.succeeded" else "Failed"}
    approval = predecessors.get("approval_sequence")
    if offer := _editor_handoff(name, predecessors.get("effect_sequence"), approval):
        if not matches_editor_handoff_result(result, name, approval, offer):
            raise ValueError("Tool link does not match the editor handoff acknowledgment")
        if result.get("error_code") == "stale_target":
            detail["disposition"] = "Editor reported a revision conflict"
        elif not result["success"]:
            detail["disposition"] = "Editor declined the reviewed edit"
        elif "versioned" in offer:
            detail["disposition"] = ("Versioned partial edit verified" if offer.get("failed_edits")
                                     else "Versioned editor apply verified")
        elif name == PATCH_FILES:
            detail["disposition"] = "Editor acknowledged the saved patch"
        elif offer["failed_edits"]:
            detail["disposition"] = "Editor acknowledged a partial edit"
        else:
            detail["disposition"] = "Editor acknowledged the saved revision"
    payload = result.get("result")
    if name == START_MANAGED_JOB and result.get("success") is True and approval and approval.get("managed_job"):
        detail["disposition"] = "Docker job admitted"
    if (name in SWARM_JOB_START_TOOLS and isinstance(payload, dict) and result.get("success") is True
            and approval and approval.get("swarm_job")):
        detail.update(disposition="Swarm review admitted", job_id=payload["job_id"], batch_id=payload["batch_id"])
    if name == STEER_SWARM and result.get("success") is True:
        from wairu.sessions.swarm_job_control import valid_steering_receipt

        effect = predecessors.get("effect_sequence") or {}
        operation = (effect.get("proof") or {}).get("swarm_message")
        review = (approval or {}).get("swarm_message")
        args = next(call.get("arguments") for call in calls if isinstance(call, dict) and call.get("id") == wire)
        if not operation or not review or not valid_steering_receipt(payload, args, review, operation):
            raise ValueError("Tool link does not match the reviewer inbox admission")
        detail.update(disposition="Reviewer instruction queued", job_id=payload["job_id"], batch_id=payload["batch_id"],
                      member=payload["member"], generation=payload["generation"], inbox_sequence=payload["sequence"])
    if name in JOB_WAIT_TOOLS and isinstance(payload, dict) and payload.get("interrupted") == "steering":
        detail["disposition"] = "Job wait interrupted by steering"
    if shell_detached(name, result):
        detail.update(disposition="Shell detached", job_id=payload["job_id"])
        if reason := payload.get("detach_reason"):
            detail["detach_reason"] = reason
    detail.update(shell_exit_details(name, result))
    if body.get("executed") is True:
        detail.update(observed_test_output(name, result))
    if body.get("shell_completion") == link.get("effect_sequence"):
        detail.update(recorded_shell_usage(body))
    return detail


def _check_predecessors(event, link, wire):
    predecessors = {}
    for field, expected in (("approval_sequence", "approval.decided"), ("effect_sequence", "effect.started")):
        if field in link:
            prior_kind, prior = event(link[field])
            if (
                prior_kind != expected or type(prior.get("step")) is not int
                or prior["step"] != link["step"] or prior.get("call_id") != wire
                or (field == "approval_sequence" and prior.get("approved") is not True)
            ):
                raise ValueError("Tool link predecessor belongs to a different invocation")
            predecessors[field] = prior
    return predecessors


def _editor_handoff(name, effect, approval):
    proof = effect.get("proof") if effect else None
    if not isinstance(proof, dict) or "editor_handoff" not in proof:
        return None
    offer = proof["editor_handoff"]
    if name == PATCH_FILES:
        if set(proof) != {"editor_handoff"} or not valid_editor_patch_offer(offer, approval):
            raise ValueError("Tool link does not identify the approved editor patch")
        return offer
    if (name not in MUTATING_FILE_TOOLS or set(proof) != {"editor_handoff"}
            or not valid_single_editor_offer(offer, approval)):
        raise ValueError("Tool link does not identify an approved editor handoff")
    return offer


def _check_proposal(calls, wire, label):
    names = [call.get("name") for call in calls if isinstance(call, dict) and call.get("id") == wire]
    if not isinstance(wire, str) or len(names) != 1 or not isinstance(name := names[0], str):
        raise ValueError("Tool link does not identify a unique proposed call")
    labels = {name if name in PUBLIC_TOOLS else "other"}
    if name in PUBLIC_WEB_TOOLS:
        labels.add("other")  # Earlier research captures masked these names.
    if label not in labels:
        raise ValueError("Tool link label differs from the proposed call")
    return name


def describe_effect_link(link):
    call = f" · call {link['call']}" if "call" in link else ""
    tool = f" · {link['tool']}" if "tool" in link and call else ""
    return f"{_TITLES[link['kind']]}{tool}{call} · journal #{link['journal_seq']}"


def format_effect_link(detail):
    lines = [describe_effect_link(detail)]
    if "step" in detail:
        lines.append(f"Model step {detail['step']}")
    lines.append(f"{detail.get('tool', 'Approval')} · {detail['disposition']}")
    if code := detail.get("error_code"):
        lines.append(f"Failure code · {code}")
    if "proposal_sequence" in detail:
        lines.append(f"Model proposal · journal #{detail['proposal_sequence']}")
    if "approval_sequence" in detail:
        lines.append(f"Approval granted · journal #{detail['approval_sequence']}")
    if "effect_sequence" in detail:
        lines.append(f"Effect start · journal #{detail['effect_sequence']}")
    if "job_id" in detail:
        lines.append(f"Job ID · {detail['job_id']}")
    if "inbox_sequence" in detail:
        lines.append(f"Reviewer {detail['member']} · generation {detail['generation']} · inbox #{detail['inbox_sequence']}")
    if detail.get("detach_reason") == "foreground_deadline":
        lines.append("Foreground wait expired")
    if "exit_code" in detail:
        timeout = " · timed out" if detail["timed_out"] else ""
        lines.append(f"Shell exit code {detail['exit_code']}{timeout}")
    lines.extend(format_test_output_rows(detail))
    if usage := detail.get("resource_usage"):
        lines.append(format_resource_usage(usage))
    return "\n".join(lines)


def select_effect_link(report: dict, selector: str) -> dict:
    if selector.isascii() and selector.isdecimal() and len(selector) <= 19:
        sequence = int(selector)
        for link in report.get("effect_links", ()):
            if link["journal_seq"] == sequence:
                return link
    raise ValueError("Choose a linked journal sequence from this private trace")


def inspect_local_effect(report: dict, selector: str) -> dict:
    link = select_effect_link(report, selector)
    if "worker" in report:
        raise ValueError("Use swarm timeline BATCH --capture FILE for worker effect receipts")
    return inspect_effect_link(default_journal(), str(Path.cwd().resolve()), report["turn_id"], link)
