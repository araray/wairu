"""Inspect a recorded headless Darwin turn from its durable receipts."""

import os
import shlex
import subprocess
import time
from datetime import datetime, timezone

from wairu.sessions.darwin_attempts import format_darwin_attempt_failure
from wairu.sessions.darwin_terminal_verifier import local_verifier_pending, ready_named_edit_candidate, terminal_verifier_pending
from wairu.sessions.darwin_verifier_job import (
    VERIFIER_POST_HOOK,
    pending_verifier_job,
    pending_verifier_job_status,
)
from wairu.sessions.foreground_jobs import format_foreground_job
from wairu.sessions.private_council import darwin_council_recovery_in
from wairu.sessions.required_check import required_check_summary
from wairu.sessions.turn_recovery import private_council_recovery_rows


def inspect_headless_darwin_recovery(recording, *, config_path=None):
    with recording.writer.journal.transaction() as db:
        db.execute("BEGIN")
        recording.load_in(db)
        snapshot = recording.status()
        active = snapshot["coordinator_active"] = recording.writer.claimed()
        if council := darwin_council_recovery_in(db, recording, active=active, continuing=recording.pending):
            snapshot["private_council"] = council
    snapshot.update(pending_verifier_job_status(recording))
    kind, detail, command = _next_boundary(recording, snapshot)
    if config_path is not None:
        command = [command[0], "--config", str(config_path), *command[1:]]
    if (recording.opening.get("isolated_key")
            and kind in {"resume", "retry_provider", "recover_provider_reply", "recover_pool_fallback", "recover_swarm"}
            and (kind != "resume" or not local_verifier_pending(recording, allow_paused=True))):
        command = [*command, "--key-from-dotenv", "KEY_FILE", "KEY_VARIABLE"]
        snapshot["requires_dotenv_key"] = True
    snapshot["recovery"] = {"kind": kind, "detail": detail, "command": command}
    return snapshot


def _next_boundary(recording, snapshot):
    ident = snapshot["turn_id"]
    cursor = str(snapshot["through_seq"])
    resume = ["wairu", "--resume-turn", ident]
    inspect = ["wairu", "turn", "show", ident, "--events"]
    if snapshot["coordinator_active"] and recording.pending:
        return "watch", "The turn coordinator is active.", ["wairu", "turn", "watch", ident]
    if recording.completed is not None or recording.recover_completion() is not None:
        return "replay", "The saved answer can be reopened offline.", resume

    if proof := pending_verifier_job(recording):
        if (snapshot.get("pending_tool_hook") or {}).get("verifier_job") == proof["id"]:
            command = ["wairu", "turn", "skip-hook", ident, "--at", cursor]
            return "review_hook", "The verifier shell finished. Review its interrupted post-tool hook before skipping it.", command
        if recording.extra.get(VERIFIER_POST_HOOK) and not recording.has_skipped_verifier_hook(proof["id"]):
            return "resume", "The verifier shell finished. Resume uses its original post-tool hook.", resume
        state = snapshot["verifier_job_state"]
        if state in ("queued", "running", "exited", "timed_out"):
            if "candidate_sha256" in proof:
                return "resume", f"The named edit verifier job is {state}. Resume uses that check and finishes if the edits pass.", resume
            if "iteration" in proof:
                return "resume", f"The checkpoint verifier job is {state}. Resume delivers its result to Darwin's repair context.", resume
            return "resume", f"The approved verifier job is {state}. Resume uses its original command and result.", resume
        return "inspect", f"The approved verifier job has no confirmed exit ({state}).", inspect

    try:
        recording.check_resume_boundary()
    except ValueError as exc:
        if snapshot.get("skippable_post_tool_hook") and not snapshot["pending_verifier"]:
            command = ["wairu", "turn", "skip-hook", ident, "--at", cursor]
            return "review_hook", "Review the post-tool hook before skipping it.", command
        return "inspect", str(exc), inspect

    if effect := snapshot.get("resolvable_shell"):
        command = ["wairu", "turn", "resolve-shell", ident, effect, "--at", cursor, "--result", "RESULT.json"]
        return "resolve_shell", "The reviewed shell command has no confirmed exit.", command

    if recording.synthesis_reply_checkpoint() is not None:
        return "recover_synthesis", "The synthesis reply is saved. Resume at its local completion checks.", resume

    if (deadline := recording.opening.get("deadline")) is not None and deadline <= time.time():
        return "inspect", "The recorded cycle deadline has elapsed. Review the saved work.", inspect

    if "verifier_guard" in snapshot:
        detail = (
            "The verifier pre-tool guard allowed the call. Resume continues at tool approval."
            if snapshot["verifier_guard_allowed"] else "The verifier pre-tool guard blocked the call. Resume records that verdict."
        )
        return "resume", detail, resume

    if terminal_verifier_pending(recording, allow_paused=True):
        return "recover_terminal_verifier", "The final answer is saved. Resume its required shell check.", resume
    if ready_named_edit_candidate(recording, allow_paused=True):
        return "recover_named_verifier", "Resume checks the saved edit revisions before running the required verifier.", resume

    if "parent_budget_id" in snapshot:
        from wairu.sessions.darwin_parent_spending import parent_recovery_status

        attempt = parent_recovery_status(recording)
        if attempt:
            snapshot["parent_phase"] = attempt
        if snapshot.get("pool_phase_retry_attempts"):
            command = ["wairu", "turn", "retry-provider", ident, "--at", cursor]
            return "retry_pool_phase", "Every member returned HTTP 429. Review and authorize another pool walk.", command
        if snapshot.get("pool_retry_authorization"):
            if "pool_retry_at_ms" in snapshot:
                return "wait_for_pool", "The approved retry is waiting for a pool member's cooldown to expire.", resume
            return "resume", "The approved retry can resume once a recorded route is eligible.", resume
        if attempt:
            if attempt["reply_saved"]:
                phase = attempt["number"]
                detail = (f"Resume with the saved reply for phase {phase}. Its charge is settled."
                          if attempt["charge_state"] == "settled"
                          else f"Check the saved guarded reply for phase {phase} and its charge.")
                return "recover_provider_reply", detail, resume
            if attempt.get("rejected_before_reply"):
                return "recover_pool_fallback", "Check the saved rejection before continuing the original pool request.", resume
            if attempt.get("local_input_refused"):
                return "recover_pool_fallback", "Continue the original pool request after its unsent native input refusal.", resume
            if attempt["charge_state"] is not None:
                return "inspect", f"Guarded phase {attempt['number']} has a charge record but no saved reply.", inspect
    elif (attempt := snapshot["pending_provider_at"]) is not None:
        limit = recording.opening.get("darwin_config", {}).get("headless_max_model_attempts")
        if limit is not None and len(recording.attempts) >= limit:
            return "inspect", "The recorded model-attempt limit is exhausted. Review the unconfirmed request.", inspect
        command = [*resume, "--retry-provider-at", str(attempt)]
        return "retry_provider", f"Model attempt {attempt} is unconfirmed and may have incurred charges.", command

    effect = recording.extra.get("darwin_effect") or {}
    if effect.get("state") in {"started", "unknown"}:
        if effect.get("private_council"):
            [council] = snapshot["private_council"]["pending"]
            if not (child := council.get("council_id")):
                return "inspect", "The pending private Council receipts could not be verified.", inspect
            snapshot["council_child"] = child
            if council["state"] in {"sealed", "withheld"}:
                return "resume", f"Resume observes the completed Council {child} in its original iteration.", resume
            if not (command := council.get("command")):
                return "inspect", "Inspect the recorded private Council boundary.", inspect
            if command[1:3] == ["council", "watch"]:
                return "watch_council", f"The private Council {child} is active.", command
            return "recover_council", f"Continue the approved Council {child} before resuming its parent turn.", command
        if swarm := effect.get("swarm"):
            from wairu.sessions.swarm_parent import darwin_swarm_result

            opened, result = darwin_swarm_result(recording, effect)
            batch = swarm["batch"]
            snapshot["swarm_batch"] = batch
            if result is not None:
                return "resume", f"Resume observes the sealed Swarm {batch} in its original iteration.", resume
            if opened:
                from wairu.sessions.swarm_receipts import (
                    SwarmReceipts,
                    read_swarm,
                    saved_worker_reply,
                    unresolved_parent_members,
                )

                writer = recording.writer
                receipt = SwarmReceipts(writer.journal, writer.workspace, recording.opening["swarm_session_id"], batch)
                if not receipt.claimed():
                    roster = read_swarm(writer.journal, writer.workspace, batch, reconcile_stops=True)
                    pending = set(unresolved_parent_members(roster))
                    if not pending:
                        return "resume", f"Resume seals the finished Swarm {batch} and observes its original result.", resume
                    if roster["state"] == "open" and "dispatch_paused_at" not in roster and pending <= {
                        member["ordinal"] for member in roster["members"]
                        if member.get("retained_completion") or saved_worker_reply(member, roster["generation"])
                        or (member["state"] == "started" and member.get("generation", 1) == roster["generation"]
                            and "stop_requested_at" not in member and member.get("saved_checked_draft"))
                    }:
                        return "resume", f"Resume checks each saved worker reply for Swarm {batch} before continuing.", resume
                return ("review_swarm", f"Inspect Swarm {batch} before selecting its generation for --swarm-retry.",
                        ["wairu", "swarm", "recovery", batch, "--text"])
            return ("recover_swarm", f"Open the approved Swarm {batch} under its recorded scope.",
                    [*resume, "--swarm-retry", batch])
        if effect.get("patch_files"):
            return "resume", "Resume checks each approved patch image and reports which updates reached disk.", resume
        if effect.get("file_edit"):
            return "resume", "Resume checks the approved file image before continuing.", resume
        return "inspect", f"The outcome of {effect['tool']} is unknown. Inspect the saved invocation.", inspect

    if snapshot.get("pending_shell_observation"):
        return "resume", "Resume uses the saved shell observation in its original iteration.", resume
    if snapshot.get("due_local_post_tool_hook"):
        return "resume", "Resume runs the recorded unstarted post-tool hook first.", resume
    if (recording.extra.get("pending_approval") or {}).get("invalidated"):
        return "resume", "Resume delivers the stale file review result to the original Darwin iteration.", resume
    return "resume", "Continue from the recorded checkpoint.", resume


def format_headless_darwin_recovery(snapshot):
    recovery = snapshot["recovery"]
    state = "paused" if snapshot.get("paused") else snapshot["state"]
    lines = [
        f"Darwin turn {snapshot['turn_id']} · {state} · journal #{snapshot['through_seq']}",
        f"Model {snapshot['provider']}:{snapshot['model']}",
        recovery["detail"],
    ]
    if failure := snapshot.get("provider_failure"):
        lines.append(format_darwin_attempt_failure(failure))
    if issue := snapshot.get("buffered_source_block") or snapshot.get("stream_source_block"):
        from wairu.sessions.darwin_steering import resend_source_block_message

        lines.append(resend_source_block_message(issue))
    if "verifier_job_state" in snapshot:
        lines.append(format_foreground_job(snapshot["verifier_job_id"], snapshot.get("verifier_job_observation")))
    if budget := snapshot.get("parent_budget_id"):
        parent_route = f"pool {snapshot['parent_pool']}" if snapshot.get("parent_pool") else "direct route"
        lines.append(f"Darwin parent · {parent_route} · budget {budget}")
    if (phase := snapshot.get("parent_phase")) and "instance" in phase:
        lines.append(f"Pending phase {phase['number']} · {phase['instance']}:{phase['model']} · {phase['charge_state'] or 'unreserved'}")
    for cooldown in snapshot.get("pool_cooldowns", ()):
        until = datetime.fromtimestamp(cooldown["until_ms"] / 1000, timezone.utc)
        lines.append(f"{cooldown['target']} · HTTP 429 · until {until.isoformat(timespec='milliseconds')}")
    if reviewer := snapshot.get("swarm_reviewer"):
        budget = reviewer["budget_id"]
        scope = f" · budget {budget}" if budget else ""
        lines.append(f"Swarm reviewers · {reviewer['route']}{scope}")
    if check := snapshot["required_check"]:
        lines.append(f"Required shell check · {required_check_summary(check)}")
    lines.extend(f"{label} · {value}" for label, value in private_council_recovery_rows(snapshot)
                 if label != "Council recovery")
    command = recovery["command"]
    lines.append(subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command))
    if recovery["kind"] == "resolve_shell":
        lines.append('Use --unknown "REASON" in place of the result file when the exit is uncertain.')
    if snapshot.get("requires_dotenv_key"):
        lines.append("Use the original dotenv file and variable for KEY_FILE and KEY_VARIABLE.")
    return "\n".join(lines)
