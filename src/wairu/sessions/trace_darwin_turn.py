"""Join bound Darwin captures to saved adapter attempts in a recorded turn."""

from wairu.sessions.compiler_feedback import compiler_location_lines
from wairu.sessions.darwin_recording import (
    DARWIN_HOOK_SKIPPED,
    DARWIN_OPERATOR_INTERRUPTED,
    DARWIN_RECORDING,
    DARWIN_SHELL_OBSERVED,
    INTERACTIVE_DARWIN_RECORDING,
    DarwinRecording,
)
from wairu.sessions.darwin_retry import RETRY_AUTHORIZED_EVENT
from wairu.sessions.journal import JournalWriter
from wairu.sessions.tool_outcomes import shell_exit_label

DARWIN_SHELL_EXIT = "darwin.shell_exit"


def format_darwin_shell_exit(shell_exit: dict) -> list[str]:
    lines = [f"Recorded shell result · {shell_exit_label(shell_exit)} · journal #{shell_exit['sequence']}"]
    if locations := shell_exit.get("compiler_locations"):
        lines.append("Compiler locations · " + ", ".join(compiler_location_lines(locations)[1:]))
    return lines


def inspect_darwin_turn_timeline(journal, workspace, turn, captures, *, describe_http):
    with journal.transaction() as db:
        row = db.execute(
            "SELECT parent, category FROM streams WHERE workspace=? AND id=? AND category IN (?, ?)",
            (workspace, turn, DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING),
        ).fetchone()
    if row is None:
        raise ValueError("Unknown recorded Darwin turn in this workspace.")
    recording = DarwinRecording(JournalWriter(journal, workspace, row["parent"], row["category"], turn))
    recording.load()
    if any("darwin_timeline" not in report or report.get("turn_id") != turn for report, _ in captures):
        raise ValueError("Every capture must identify the same recorded Darwin turn")

    by_request = {}
    events = [{"sequence": 1, "kind": "turn.opened"}]
    for number, receipt in recording.attempts.items():
        entry = {
            "sequence": recording.attempt_sequences[number], "kind": "attempt.started",
            "attempt": number, "outcome": receipt["outcome"],
            **({"resend_of": original} if (original := recording.provider_resends.get(number)) else {}),
            **({"phase": receipt["phase"], "model_call": number} if "phase" in receipt else {}),
        }
        if link := receipt.get("trace"):
            key = link["run"], link["request"], link["ordinal"]
            if key in by_request:
                raise ValueError("Darwin journal reuses a provider attempt identity")
            by_request[key] = (entry, receipt)
        events.append(entry)
    for effect_id, exit_receipt in recording.shell_exits.items():
        effect = recording.native_effects[effect_id]
        lineage = recording.tool_lineage.coordinates(recording.tool_lineage.effects.get(effect_id))
        events.append({
            "sequence": exit_receipt["sequence"], "kind": DARWIN_SHELL_EXIT, "tool": "run_command",
            "outcome": "failed" if exit_receipt["exit_code"] or exit_receipt["timed_out"] else "succeeded",
            "shell_exit": exit_receipt, "recovered": effect["recovered"], **lineage,
        })
    for receipt, _ in recording.shell_owner_observations.values():
        lineage = recording.tool_lineage.coordinates(recording.tool_lineage.effects.get(receipt["effect"]))
        events.append({"kind": DARWIN_SHELL_OBSERVED, "tool": "run_command", **receipt, **lineage})
    for skipped in recording.skipped_post_tool_hooks.values():
        lineage = recording.tool_lineage.coordinates(recording.tool_lineage.effects.get(skipped["effect"]))
        events.append({"kind": DARWIN_HOOK_SKIPPED, **skipped, **lineage})
    events.extend({"kind": DARWIN_OPERATOR_INTERRUPTED, "sequence": sequence} for sequence in recording.operator_interrupts)
    events.extend({"kind": kind, "sequence": sequence} for sequence, kind in recording.pause_events.items())
    events.extend({"kind": RETRY_AUTHORIZED_EVENT, "sequence": row["sequence"], "attempt": row["attempt"],
                   "attempt_at": row["attempt_at"], "reviewed_at": row["at"]}
                  for row in recording.provider_retry_authorizations.values())
    if recording.completed is not None:
        events.append({"sequence": recording.writer.tail, "kind": "turn.closed"})

    segments = []
    for number, (report, _) in enumerate(captures, 1):
        run = report["run"]
        unlinked = []
        registered = "registered_path" in report
        for index, attempt in enumerate(report.get("provider_attempts", ()), 1):
            key = run, attempt["provider_request"], attempt["route_ordinal"]
            observed = {
                "number": index, "route": attempt["route_ordinal"],
                "instance": attempt["configured_instance"] or attempt["provider"], "model": attempt["model"],
                "outcome": attempt["outcome"],
                **{name: attempt[name] for name in (
                    "status_code", "native_input", "messages", "tools", "duration_ns",
                ) if name in attempt},
                **({"http": describe_http(attempt["http"])} if "http" in attempt else {}),
            }
            match = by_request.get(key) if registered else None
            if match is None or any(
                match[1].get(field) != attempt[field] for field in ("configured_instance", "model")
            ):
                unlinked.append(observed)
                continue
            by_request.pop(key)
            match[0].setdefault("observed_in", []).append({
                "capture": number, "kind": "attempt.started", "routes": [observed],
            })
        counts = report.get("provider_capture", {})
        calls = []
        for call in report.get("tool_calls", ()):
            link = (recording.tool_lineage.trace_link(run, call["call"], call["tool"],
                                                     effect=call["last_observation"].startswith("effect."))
                    if registered else {})
            calls.append({**call, **({"journal": link} if link else {})})
        segments.append({
            "number": number, "run": run, "closed": report["closed"], "registered": registered,
            **({"path": report["registered_path"]} if registered else {}),
            **({"exit_code": report["exit_code"]} if "exit_code" in report else {}),
            "missing_file_events": report["missing_events"],
            "missing_provider_observations": counts.get("missing_observations"),
            "unavailable_provider_calls": len(counts.get("unavailable_calls", ())),
            "unlinked_routes": unlinked, "unavailable_links": [],
            "unlinked_http_attempts": len(report.get("unlinked_http_attempts", ())),
            "darwin_timeline": report["darwin_timeline"],
            "tool_calls": calls,
        })
    status = recording.status()
    verifier = status.get("required_check") or {}
    return {
        "schema": "wairu.trace.timeline.v1", "turn_id": turn, "engine": "darwin",
        "journal_tail": recording.writer.tail, "captures": segments, "events": sorted(events, key=lambda row: row["sequence"]),
        "darwin": {
            "state": status["state"], "usage": status["usage"],
            "pending_provider_at": status["pending_provider_at"], "pending_verifier": status["pending_verifier"],
            **{key: status[key] for key in ("verifier_job_id", "checkpoint_verifier_job_id") if key in status},
            **({"pending_native_decision": saved} if (saved := status.get("pending_native_decision")) else {}),
            **({"pending_shell_observation": effect} if (effect := status.get("pending_shell_observation")) else {}),
            **({"pending_file_observation": observation}
               if (observation := status.get("pending_file_observation")) else {}),
            **({"pending_read_observation": read} if (read := status.get("pending_read_observation")) else {}),
            **({"pending_coordination_observation": observation}
               if (observation := status.get("pending_coordination_observation")) else {}),
            "native_effects": list(recording.native_effects.values()), "verifier_status": verifier.get("status"),
        },
    }
