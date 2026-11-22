"""Read the public fields of a private trace's local effect link."""

from __future__ import annotations

from wairu.sessions.journal import SessionJournal


def inspect_effect_link(journal: SessionJournal, workspace: str, turn: str, sequence: int) -> str:
    if not 1 <= sequence <= 2**63 - 1:
        raise ValueError("Invalid journal sequence")
    rows = journal.events(workspace, "coding", turn, after=sequence - 1, limit=1)
    if not rows or rows[0]["seq"] != sequence:
        raise ValueError("Missing effect receipt")
    row = rows[0]
    body = row["body"]
    if not isinstance(body, dict):
        raise ValueError("Invalid effect receipt")
    step = body.get("step")
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError("Invalid effect step")
    if (
        row["kind"] == "effect.started" and isinstance(body.get("proof"), dict)
        and isinstance(body["proof"].get("swarm"), dict) and step is not None
    ):
        tool, disposition = "agent_swarm", "Saved swarm effect start"
    elif row["kind"] == "tool.result" and body.get("executed") is True:
        result = body.get("result")
        if not isinstance(result, dict) or result.get("success") is not True:
            raise ValueError("Invalid recovered tool result")
        tool = result.get("tool_name")
        completion = body.get("shell_completion")
        if tool in ("patch_file", "edit_file", "write_file") and result.get("recovery") == "post_image_observed":
            disposition = "Approved post-image observed"
        elif tool == "run_command" and type(completion) is int and 0 < completion < sequence and step is not None:
            disposition = "Saved shell completion reused"
        else:
            raise ValueError("Receipt does not identify a reconciled effect")
    else:
        raise ValueError("Receipt does not identify a reconciled effect")
    position = f"\nModel step {step}" if step is not None else ""
    return f"Reconciled effect · journal #{sequence}{position}\n{tool} · {disposition}"
