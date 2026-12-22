"""Read and describe the durable boundary of a recorded coding turn."""

from __future__ import annotations

import asyncio
import re
import sqlite3
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path

from wairu.sessions.coding_archive import archive_provider_lines, read_bound_saved_completion
from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive_in
from wairu.sessions.context_retry_evidence import format_context_retry_stop, saved_context_stop
from wairu.sessions.foreground_jobs import format_foreground_job
from wairu.sessions.journal import JournalConflict, UninitializedJournal
from wairu.sessions.mcp_recovery import resolvable_mcp_effect
from wairu.sessions.private_council import lite_council_recovery_in
from wairu.sessions.process_jobs import JobError, ProcessJobs
from wairu.sessions.provider_replay import replay_change_labels
from wairu.sessions.recorded_provider import provider_outcome_lines, provider_outcomes_in, read_timeout_resend_route
from wairu.sessions.recorded_throttle import throttle_retry_status
from wairu.sessions.required_check import (
    required_check_failed,
    required_check_report,
    required_check_summary,
)
from wairu.sessions.shell_recovery import resolvable_shell_effect
from wairu.sessions.required_edits import required_edit_notice, required_edits_report
from wairu.sessions.spending import BudgetLedger, format_usd
from wairu.sessions.tool_outcomes import rejected_proposal_notice
from wairu.sessions.turn_cancellation import cancellation_requested_in
from wairu.sessions.turn_pausing import pause_receipt_in
from wairu.spec_verification import spec_completion_failed, spec_completion_notices, spec_completion_summary

_WORK_PREVIEW_LIMIT = 4
_EDIT_FILE_PREVIEW_LIMIT = 3


def read_turn_recovery(journal, workspace, turn_id=None, *, parent=""):
    """Read the turn and spending evidence at one SQLite snapshot."""
    return read_turn_recovery_with_reply(journal, workspace, turn_id, parent=parent)[0]


def read_turn_recovery_with_reply(journal, workspace, turn_id=None, *, parent=""):
    from wairu.sessions.turn_usage import pending_saved_reply

    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            turn_id = turn_id or pending_interactive_in(db, workspace, parent)
            if turn_id is None:
                return None, None
            turn = CodingReceipts(journal, workspace, turn_id, parent=parent)
            turn.load_in(db)
            snapshot = turn_recovery_in(db, turn, live=turn.claimed(), include_repair_followup=True)
            if work := _recorded_work(turn):
                snapshot["recorded_work"] = work
            candidate = pending_saved_reply(turn, snapshot)
    except (FileNotFoundError, UninitializedJournal):
        if turn_id:
            raise ValueError("Unknown recorded turn in this workspace") from None
        return None, None
    # The job store has its own clock and transaction. Its observation never
    # changes the turn cursor or grants authority to adopt a result.
    supervised_effects = [effect for effect in snapshot["effects"] if "job_id" in effect]
    if supervised_effects:
        jobs = ProcessJobs(journal, workspace, turn.parent or f"headless-{turn.id}")
        for effect in supervised_effects:
            with suppress(JobError, OSError, UninitializedJournal, sqlite3.Error):
                effect["job_observation"] = jobs.observe_foreground(effect["job_id"], turn.id)
    return snapshot, candidate


def recorded_turn_route(turn: CodingReceipts) -> dict[str, str]:
    """Read the admitted request route independently of the conversation default."""
    if turn.pool_name:
        return {"pool": turn.pool_name}
    if budget_route := turn.opened.get("budget_route"):
        from wairu.sessions.swarm_routes import split_worker_route

        provider, model, effort = split_worker_route(budget_route["grant"])
        choice = {"provider": provider, "model": model, "effort": effort}
    elif saved := turn.opened.get("headless_route"):
        choice = saved["choice"]
    elif route := turn.headless_budget_route:
        from wairu.sessions.swarm_routes import split_worker_route

        provider, model, effort = split_worker_route(route.grant)
        choice = {"provider": provider, "model": model, "effort": effort}
    elif turn.interactive:
        options = turn.opened.get("options") or {}
        choice = {
            "provider": options.get("provider") or turn.opened.get("provider"),
            "model": options.get("model") or turn.opened.get("model"),
            "effort": options.get("effort"),
        }
    else:
        return {}
    return {key: value for key in ("provider", "model", "effort")
            if isinstance(value := choice.get(key), str) and value}


def recorded_startup_provider(turn: CodingReceipts) -> str | None:
    return turn.opened.get("llmcore_bootstrap", {}).get("provider") or turn.opened.get("provider")


def turn_recovery_in(db, turn, *, live, include_spending=True, include_repair_followup=False):
    snapshot = turn.provider_recovery_status(db)
    open_turn = not (turn.closed or turn.archived or turn.archive_request or turn.cancelled)
    approvals = [
        {field: request[field] for field in ("tool", "step", "sequence")}
        for request in turn.pending_approval_requests()
    ]
    questions = [
        {field: request[field] for field in ("step", "sequence")}
        for key, request in turn.questions.items() if key not in turn.question_resolutions and key not in turn.results
    ] if open_turn else []
    approved = [
        {"tool": request["tool"], "step": request["step"], "sequence": turn.approval_sequences[key]}
        for key, request in turn.requests.items()
        if turn.approvals.get(key, {}).get("approved") and key not in turn.effects and key not in turn.results
    ] if open_turn else []
    unresolved = turn.effects.keys() - turn.results.keys()
    effects = [
        {"tool": call["name"], "step": step["step"], "sequence": turn.effect_sequences[key],
         "editor": "editor_handoff" in proof,
         **({"job_id": proof["foreground_job"]} if "foreground_job" in proof else {}),
         **({"repeatable_local_search": True} if "local_code_search" in proof else {}),
         **({"repeatable_whole_file_read": True} if "local_whole_file_read" in proof else {}),
         **({"mcp_result_allowed": True} if resolvable_mcp_effect(turn, step["step"], key) else {}),
         **({"shell_result_allowed": True} if resolvable_shell_effect(turn, step["step"], key) else {})}
        for step in turn.steps.values() for call in step["calls"]
        if (key := turn.call_key(step["step"], call["id"])) in unresolved
        for proof in (turn.effects[key].get("proof") or {},)
    ] if unresolved else []
    context = None
    if stop := saved_context_stop(turn):
        context = {"state": "stopped", **stop}
    elif rejected := turn.last_context_rejection:
        if rejected["step"] not in turn.steps:
            retry = turn.context_retry if (turn.context_retry or {}).get("step") == rejected["step"] else None
            context = {
                "state": "prepared" if retry else "rejected",
                "step": rejected["step"], "sequence": retry["sequence"] if retry else rejected["sequence"],
            }
    pause = pause_receipt_in(db, turn.workspace, turn.id, pending=True) if turn.opened.get("headless_pause") else None
    if turn.closed:
        phase = "closed"
    elif turn.archived:
        phase = "archived"
    elif turn.archive_request:
        phase = "archive_pending"
    elif turn.cancelled:
        phase = "cancelled"
    elif turn.cancellation_enabled and cancellation_requested_in(db, turn.workspace, turn.id):
        phase = "stopping"
    elif pause and pause["state"] in ("queued", "paused"):
        phase = "pausing" if pause["state"] == "queued" else "paused"
    elif approvals:
        phase = "approval"
    elif questions:
        phase = "question"
    elif effects:
        phase = "effects"
    elif approved:
        phase = "approved"
    elif turn.session_hook == "session_hook.started":
        phase = "hook"
    elif context and context["state"] == "stopped":
        phase = "context_stopped"
    elif snapshot["recovery"]:
        phase = "provider"
    elif context:
        phase = "context_retry"
    else:
        phase = "ready"

    blocked = (turn.blocked or {}).get("state")
    if not isinstance(blocked, str) or not re.fullmatch(r"[a-z_]{1,64}", blocked):
        blocked = None
    if blocked and phase == "ready":
        phase = "blocked"
    snapshot.update(
        phase=phase, interactive=turn.interactive, coordinator_active=live,
        approvals=approvals, approved=approved, questions=questions, effects=effects,
        context=context, blocked=blocked, settled_tools=len(turn.results),
    )
    if council := lite_council_recovery_in(db, turn, active=live, continuing=open_turn):
        snapshot["private_council"] = council
    if open_turn:
        snapshot.update(turn.pool_cooldown_status())
    if phase == "provider":
        recovery = snapshot["recovery"]
        if turn.interactive and turn.allows_owner_retry_timeout and (
            recovery["retry_eligible"] or (
                recovery["state"] == "authorized" and recovery.get("source") is None
                and "http_read_timeout" not in recovery
            )
        ):
            recovery["read_timeout_eligible"] = True
        if blocked in {"provider_retry_changed", "contract_changed"}:
            changes = turn.blocked.get("replay_changes")
            if replay_change_labels(changes):
                snapshot["replay_changes"] = changes
    if pause:
        snapshot["pause"] = pause
    if check := required_check_report(turn, pending=turn.closed is None):
        snapshot["required_check"] = check
        if turn.opened.get("headless_repair_progress") and type(check.get("step")) is int:
            from wairu.sessions.repair_progress import latest_repair_regression

            if regression := latest_repair_regression(turn, check["step"] + 1):
                snapshot["repair_regression"] = regression
        if turn.closed and check["status"] in {"failed", "timed_out"}:
            from wairu.sessions.headless_repair import repair_source_in
            source = repair_source_in(db, turn)
            if source:
                snapshot["repair_source"] = source
            if source and include_repair_followup:
                from wairu.sessions.repair_series import repair_followup_in

                try:
                    followup = repair_followup_in(db, turn.workspace, source)
                except (ValueError, TypeError, sqlite3.Error):
                    snapshot["repair_followup"] = {"state": "unavailable"}
                else:
                    if followup is not None:
                        snapshot["repair_followup"] = followup
    if series := turn.opened.get("headless_repair_series"):
        snapshot["repair_attempt"] = {
            "attempt": series["attempt"], "limit": series["limit"], "root_turn_id": series["root"],
            "source_turn_id": turn.opened["headless_repair_source"]["turn_id"],
        }
    if edits := required_edits_report(turn):
        snapshot["required_edits"] = edits
    if turn.closed and (spec := spec_completion_summary(turn.closed.get("spec_verification"))):
        snapshot["spec_verification"] = spec
    snapshot.update(turn.checkpoint_status_fields())
    if turn.closed and (stop := turn.closed.get("tool_stop")):
        snapshot["tool_stop"] = stop
    if turn.check_finish is not None:
        snapshot["check_finish"] = turn.check_finish
    if (route := recorded_turn_route(turn)) and ("provider" in route or "pool" in route):
        snapshot["recorded_route"] = route
        startup = recorded_startup_provider(turn)
        if turn.interactive and isinstance(startup, str) and startup and startup != route.get("provider"):
            snapshot["startup_provider"] = startup
    if attempt := turn.provider_attempt:
        if phase == "provider":
            if accounting := turn.pending_openrouter_reply_in(db):
                snapshot["openrouter_native_reply"] = accounting
                snapshot["recovery"]["retry_eligible"] = False
            elif accounting := turn.pending_card_reply_in(db):
                snapshot["card_native_reply"] = accounting
                snapshot["recovery"]["retry_eligible"] = False
        if outcome := provider_outcomes_in(db, turn.id, attempt_sequence=attempt["sequence"], step=attempt["step"]):
            snapshot["provider_outcome"] = outcome
            last = outcome["routes"][-1] if outcome["routes"] else {}
            if phase == "provider" and not live and last.get("outcome") == "failed" and last.get("status_code") == 401:
                snapshot["credential_rejected"] = {
                    "provider": last["instance"], "model": last["model"], "attempt_sequence": attempt["sequence"],
                }
    if archive := turn.archive_request:
        if proof := archive.get("provider_not_sent"):
            snapshot["provider_not_sent"] = proof
        if (step := (archive.get("unconfirmed") or {}).get("model_step")) is not None:
            snapshot["unconfirmed_model_step"] = step
    elif turn.cancelled and not turn.interactive and turn.inflight is not None:
        if source := turn.provider_no_send_source(db):
            snapshot["provider_not_sent"] = {"step": turn.inflight, "attempt_sequence": turn.provider_attempt["sequence"],
                                             "source": source}
        else:
            snapshot["unconfirmed_model_step"] = turn.inflight
    if include_spending and turn.budget_id:
        balance = None
        with suppress(ValueError):
            ledger = BudgetLedger(turn.journal, turn.workspace)
            balance = ledger.recovery_balance_in(db, turn.budget_id, turn.budget_owner)
            if (recovery := snapshot["recovery"]) and (attempt := recovery.get("held_attempt")):
                recovery["charge_state"] = ledger.attempt_state_in(db, turn.budget_id, turn.budget_owner, attempt)
        snapshot["spending"] = balance
    return snapshot


_PHASE_LABELS = {
    "closed": "Turn complete",
    "archived": "Turn archived",
    "archive_pending": "Archive reserved",
    "cancelled": "Turn cancelled",
    "stopping": "Cancellation queued",
    "pausing": "Pause queued",
    "paused": "Turn paused",
    "approval": "Awaiting tool approval",
    "question": "Awaiting an answer",
    "effects": "Tool work needs reconciliation",
    "approved": "Tool approved and awaiting execution",
    "hook": "Session hook needs reconciliation",
    "context_stopped": "Context recovery stopped",
    "context_retry": "Context recovery pending",
    "blocked": "Recovery stopped at a recorded boundary",
    "ready": "Continuation available",
}


def describe_recovery_phase(snapshot):
    phase = snapshot.get("phase", "provider" if snapshot.get("recovery") else "ready")
    if phase == "closed" and (required_check_failed(snapshot.get("required_check"))
                              or snapshot.get("required_edits", {}).get("status") == "missing"
                              or spec_completion_failed(snapshot.get("spec_verification"))):
        return "Turn closed · verification incomplete"
    if phase == "effects" and (council := private_council_phase(snapshot.get("private_council"))):
        return council
    if snapshot.get("saved_reply"):
        return "Saved reply awaiting recovery"
    if (snapshot.get("recovery") or {}).get("state") == "openai_response_accepted":
        return "OpenAI accepted the request · resume checks the original reply"
    if snapshot.get("card_native_reply"):
        return "Verified model reply retained for settlement"
    if accounting := snapshot.get("openrouter_native_reply"):
        from wairu.sessions.managed_accounting import format_openrouter_reply_state

        return format_openrouter_reply_state(accounting)
    if snapshot.get("credential_rejected"):
        return "Provider rejected authentication (HTTP 401)"
    if snapshot.get("pool_retry_at_ms"):
        return "All recorded pool members are cooling down"
    if phase == "provider" and snapshot.get("interactive") is False and (recovery := snapshot.get("recovery")):
        state, source = recovery["state"], recovery.get("source")
        if source == "rate_limit":
            return throttle_retry_status(recovery["retry_at_ms"], recovery=recovery)
        if source == "buffered_unsent":
            return "Request never sent · ready to retry"
        if state == "capacity_queued" or source == "capacity_queue":
            return "Waiting for provider capacity"
        if state == "unadmitted" or source == "spend_ledger":
            return "Provider request awaits spending admission"
        if not snapshot.get("coordinator_active"):
            return "Provider resend authorized" if state == "authorized" else "Provider reply unconfirmed"
    if snapshot.get("coordinator_active"):
        active = {"provider": "Model request in progress", "effects": "Tool work in progress",
                  "hook": "Session hook in progress"}
        if phase in active:
            return active[phase]
    if phase == "effects" and (effects := snapshot.get("effects")) and all(row.get("job_id") for row in effects):
        return "Supervised shell job awaits recovery"
    return _PHASE_LABELS.get(phase, "Model request pending")


def resend_cursor(snapshot):
    if (snapshot.get("phase", "provider") != "provider" or snapshot.get("coordinator_active")
            or snapshot.get("saved_reply") or snapshot.get("openrouter_native_reply") or snapshot.get("card_native_reply")):
        return None
    if (snapshot.get("recovery") or {}).get("retry_eligible"):
        return snapshot["through_seq"]
    return None


def retry_timeout_cursor(snapshot, *, require_verified_route=True):
    """Return the review cursor for a timeout amendment or authorization."""
    eligible = (snapshot.get("read_timeout_override") if require_verified_route else
                (snapshot.get("recovery") or {}).get("read_timeout_eligible"))
    if (snapshot.get("phase") == "provider" and not snapshot.get("coordinator_active")
            and not any(snapshot.get(key) for key in (
                "saved_reply", "openrouter_native_reply", "credential_required", "credential_rejected",
            )) and eligible is True):
        return snapshot["through_seq"]
    return None


async def authorize_retry_read_timeout(turn, at, seconds, config_path=None, *, client=None):
    """Authorize a direct resend without starting a provider request."""
    with turn.claim():
        await asyncio.to_thread(turn.load)
        if not turn._supports_retry_timeout(seconds):
            raise ValueError("A read-timeout override requires an unguarded direct coding turn and positive seconds.")
        if receipt := turn.recorded_retry_read_timeout(at, seconds):
            return receipt
        if turn.tail != at:
            raise JournalConflict("Turn changed. Inspect its current through_seq.")
        pending = turn.pending_provider_retry
        if not turn.provider_retry_eligible and not (pending and pending.get("source") is None):
            raise ValueError("No unanswered model step with a verifiable saved input.")
        route = recorded_turn_route(turn)
        retry_route = await asyncio.to_thread(read_timeout_resend_route, turn, route.get("provider"), route.get("model"))
        if retry_route is None:
            raise ValueError("The original attempt has no verified direct provider and model for a read-timeout override.")
        if client is not None:
            return await _record_read_timeout(turn, at, seconds, client, retry_route["provider"])

        from llmcore.api import LLMCore
        from llmcore.exceptions import LLMCoreError

        from wairu.config import llmcore_config_path
        from wairu.credentials import llmcore_credential_options

        bootstrap = turn.opened.get("llmcore_bootstrap") or retry_route
        overrides = {
            "llmcore.provider_warm_up_enabled": False,
            "llmcore.embedding_warm_up_enabled": False,
            **{f"llmcore.default_{key}": bootstrap[key] for key in ("provider", "model") if bootstrap.get(key)},
        }
        startup = {}
        if getattr(LLMCore, "supports_scoped_provider_startup", False) is True:
            instance = bootstrap.get("provider")
            startup = {
                "startup_providers": (instance, retry_route["provider"]) if instance else (retry_route["provider"],),
                "require_default_provider": instance is not None,
            }
        try:
            client = await LLMCore.create(
                config_file_path=llmcore_config_path(config_path), config_overrides=overrides,
                **llmcore_credential_options(LLMCore.create),
                **startup,
            )
        except (LLMCoreError, ValueError) as exc:
            raise ValueError("Could not check the recorded provider route and store.") from exc
        try:
            return await _record_read_timeout(turn, at, seconds, client, retry_route["provider"])
        finally:
            await client.close()


async def _record_read_timeout(turn, at, seconds, client, provider):
    from wairu.sessions.tool_dispatch import supports_retry_read_timeout

    if not supports_retry_read_timeout(client, provider):
        raise ValueError("The recorded route cannot override its HTTP read timeout.")
    if attempt := turn.recoverable_provider_attempt:
        reply = await read_bound_saved_completion(client, attempt["completion"], turn.opened["llmcore_session_id"])
        if reply is not None:
            raise ValueError("A saved reply matches this request. Resume the turn to use it.")
    return await turn.authorize_coordinated_provider_retry(at, http_read_timeout=seconds)


def recovery_credential_target(snapshot):
    """Return the provider and storage mode for a local credential action."""
    if requirement := snapshot.get("credential_required"):
        return requirement["provider"], False, False
    rejected = snapshot.get("credential_rejected", {})
    if rejected.get("replaceable") and not snapshot.get("saved_reply"):
        return rejected["provider"], rejected.get("source") == "session key", True
    return None


def recovery_resume_label(snapshot):
    if snapshot["phase"] in {"archive_pending", "context_stopped", "closed", "archived"}:
        return None
    if snapshot.get("saved_reply") or snapshot.get("openrouter_native_reply") or snapshot.get("card_native_reply"):
        return "Resume with saved reply"
    return "Resume saved turn"


def _tool_text(value):
    return "".join(char if char.isprintable() else " " for char in value[:100])


def _recorded_work(turn):
    """Summarize reviewed and started edits and started checks."""
    from wairu.sessions.tool_outcomes import shell_exit_details
    from wairu.sessions.turn_checks import recorded_shell_calls, recorded_shell_outcome
    from wairu.sessions.turn_diff import turn_edit_entries

    edits = [edit for edit, _ in turn_edit_entries(turn)
             if edit["effect_sequence"] is not None or (edit["review_sequence"] and edit["has_reviewed_diff"])]
    checks = []
    for number, (step, call) in enumerate(recorded_shell_calls(turn), 1):
        key = turn.call_key(step, call["id"])
        if key in turn.effect_sequences:
            checks.append((number, step, key))
    if not (edits or checks):
        return None
    workspace = Path(turn.workspace)
    edit_rows = []
    for edit in edits[-_WORK_PREVIEW_LIMIT:]:
        files = []
        for file in edit["files"][:_EDIT_FILE_PREVIEW_LIMIT]:
            path = Path(file["path"])
            name = path.relative_to(workspace).as_posix() if path.is_relative_to(workspace) else file["path"]
            files.append({"path": _tool_text(name), "state": file["state"]})
        edit_rows.append({
            **{field: edit[field] for field in ("operation", "step", "state", "review_sequence", "approval_sequence",
                                               "effect_sequence", "result_sequence")},
            "files": files, "file_count": len(edit["files"]),
        })
    check_rows = []
    for number, step, key in checks[-_WORK_PREVIEW_LIMIT:]:
        state, execution = recorded_shell_outcome(turn, key)
        check_rows.append({
            "number": number, "step": step, "state": state,
            "effect_sequence": turn.effect_sequences[key], "result_sequence": turn.result_sequences.get(key),
            **shell_exit_details("run_command", execution),
        })
    return {"edit_count": len(edits), "check_count": len(checks), "edits": edit_rows, "checks": check_rows}


def _recorded_work_lines(work, turn_id, surface):
    lines = ["Recorded edits and checks"]
    for label, rows, count, ordinal in (
        ("Edit", work["edits"], work["edit_count"], "operation"),
        ("Check", work["checks"], work["check_count"], "number"),
    ):
        for row in rows:
            line = f"{label} {row[ordinal]} · {row['state']} · step {row['step'] + 1}"
            if review := row.get("review_sequence"):
                line += f" · review #{review}"
            if result := row["result_sequence"]:
                line += f" · result #{result}"
            elif effect := row["effect_sequence"]:
                line += f" · effect #{effect}"
            lines.append(line)
            for file in row.get("files", ()):
                lines.append(f"  {file['path']} · {file['state']}")
            if extra := row.get("file_count", 0) - len(row.get("files", ())):
                lines.append(f"  {extra:,} more file(s)")
        if earlier := count - len(rows):
            lines.append(f"{earlier:,} earlier {label.lower()} operation(s)")
    commands = []
    if surface in {"owner", "picker", "cli"} and (edits := work["edits"]):
        command = "wairu turn diff" if surface == "cli" else "/diff"
        commands.append(f"{command} {turn_id} --operation {edits[-1]['operation']}")
    if surface in {"owner", "picker"} and (checks := work["checks"]):
        commands.append(f"/tools checks {turn_id} {checks[-1]['number']}")
    if surface == "cli":
        result = next((row["result_sequence"] for row in reversed(work["checks"])
                       if row["result_sequence"] is not None), None)
        if result is not None:
            commands.append(f"wairu turn receipt {turn_id} {result} --output")
    if commands:
        lines.append("Details · " + " · ".join(commands))
    return lines


def recorded_route_row(route: dict[str, str]) -> tuple[str, str]:
    if pool := route.get("pool"):
        return "Recorded pool", _tool_text(pool)
    selection = _tool_text(route["provider"])
    if model := route.get("model"):
        selection += f":{_tool_text(model)}"
    if effort := route.get("effort"):
        selection += f" · effort {_tool_text(effort)}"
    return "Recorded route", selection


def observation_kind(effect):
    if effect.get("mcp_result_allowed"):
        return "MCP"
    if effect.get("shell_result_allowed"):
        return "shell"
    return None


def repair_recovery_rows(snapshot):
    if attempt := snapshot.get("repair_attempt"):
        yield "Repair attempt", f'{attempt["attempt"]} of {attempt["limit"]} · root {attempt["root_turn_id"]}'
        if attempt["source_turn_id"] != attempt["root_turn_id"]:
            yield "Repaired turn", attempt["source_turn_id"]
    if followup := snapshot.get("repair_followup"):
        if followup["state"] == "unavailable":
            yield "Saved repair", "Receipts unavailable"
            return
        ident = followup["turn_id"]
        detail = f'{followup["attempt"]} of {followup["limit"]} · {followup["state"]} through #{followup["through_seq"]}'
        if check := followup.get("required_check"):
            detail += f" · shell check {check.replace('_', ' ')}"
        if followup.get("required_edits") == "missing":
            detail += " · required edits missing"
        yield "Saved repair", detail
        yield "Inspect saved repair", f"wairu turn recovery {ident}"


def private_council_phase(report):
    pending = report["pending"] if report else []
    if not pending:
        return None
    if len(pending) > 1:
        return f"{len(pending)} private Council calls pending"
    return {
        "unopened": "Approved Council awaiting launch", "opening": "Private Council launching",
        "open": "Awaiting Council result", "sealed": "Council memo ready for parent",
        "withheld": "Council memo delivery withheld", "unavailable": "Private Council receipts unavailable",
    }[pending[0]["state"]]


def private_council_recovery_rows(snapshot):
    if not (report := snapshot.get("private_council")):
        return
    quota = f"{report['started']} of {report['limit']} calls started"
    if report.get("grant_expired"):
        quota += " · grant expired"
    yield "Private Council grant", quota
    for child in report["pending"]:
        label = {
            "unopened": "approved, awaiting launch", "opening": "launch in progress",
            "open": "awaiting Council result",
            "sealed": "memo ready for parent", "withheld": "memo delivery withheld",
            "unavailable": "receipts unavailable",
        }[child["state"]]
        ident = child.get("council_id")
        yield "Private Council", f"{ident} · {label}" if ident else label
        if command := child.get("command"):
            yield "Council recovery", " ".join(command)


def format_turn_recovery(snapshot, *, surface, can_authorize=False):
    """Render receipt coordinates and the actions available in this client."""
    ident, at = snapshot["turn_id"], snapshot["through_seq"]
    phase = snapshot.get("phase", "provider" if snapshot.get("recovery") else "ready")
    live = snapshot.get("coordinator_active")
    lines = [f"Turn {ident} · review through #{at}", describe_recovery_phase(snapshot)]
    if check := snapshot.get("required_check"):
        lines.append(f"Required shell check · {required_check_summary(check)}")
    if edits := snapshot.get("required_edits"):
        lines.append(required_edit_notice(edits))
    if spec := snapshot.get("spec_verification"):
        lines.extend(spec_completion_notices(spec, show_verdict=not check or check["status"] == "passed"))
    if notice := rejected_proposal_notice(snapshot):
        lines.append(notice)
    if route := snapshot.get("recorded_route"):
        label, value = recorded_route_row(route)
        lines.append(f"{label} · {value}")
    for cooldown in snapshot.get("pool_cooldowns", ()):
        deadline = datetime.fromtimestamp(cooldown["until_ms"] / 1000, timezone.utc)
        lines.append(f"{_tool_text(cooldown['target'])} · HTTP 429 · until {deadline.isoformat(timespec='milliseconds')}")
    if requirement := snapshot.get("credential_required"):
        detail = f"API key required for {_tool_text(requirement['provider'])}"
        if requirement["provider"] != snapshot.get("recorded_route", {}).get("provider"):
            detail += " to open this conversation"
        if env := requirement.get("environment_variable"):
            detail += f" · {_tool_text(env)}"
        lines.append(detail)
    rejection = snapshot.get("credential_rejected") if not snapshot.get("saved_reply") else None
    if rejection:
        provider = _tool_text(rejection["provider"])
        source = rejection.get("source")
        if source == "environment":
            variable = _tool_text(rejection.get("environment_variable", "the provider's API key variable"))
            lines.append(f"Replace {variable} in the launch environment, then reopen this conversation.")
        elif source == "configured key":
            lines.append("Update the provider's key in its configured source, then reopen this conversation.")
        elif source in {"saved", "session key"}:
            command = f"/auth {'session' if source == 'session key' else 'add'} {provider}"
            lines.append(f"Credential source · {source} · {command} replaces it.")
        elif not snapshot.get("credential_required"):
            lines.append(f"Check the credential for {provider} before resending.")
    if recovery := snapshot.get("recovery"):
        lines.append(f"Model step {recovery['step'] + 1} · request #{recovery['attempt_sequence']}")
        if refusal := recovery.get("pool_input_preflight"):
            route = f"{_tool_text(refusal['instance'])}:{_tool_text(refusal['model'])}"
            boundary = "preparation" if refusal.get("preparation_source") else "native input check"
            tokens = refusal.get("counted_input_tokens", refusal["input_tokens"])
            lines.append(
                f"Pool refusal #{refusal['at']} · {route} · {boundary} · "
                f"{tokens:,} tokens with {refusal['input_limit']:,} available"
            )
        state, source = recovery["state"], recovery.get("source")
        if snapshot.get("saved_reply"):
            lines.append("A saved reply matches the pending request.")
        elif snapshot.get("card_native_reply"):
            lines.append("Resume to recover the saved model reply and settle its original charge.")
        elif state == "openai_response_accepted" and not live:
            lines.append("Resume to look up the original OpenAI reply.")
        elif snapshot.get("openrouter_native_reply") in {"unknown", "settled"}:
            lines.append("Resuming uses the original reply and charge.")
        elif snapshot.get("openrouter_native_reply") == "overrun":
            lines.append("Review the recorded overrun in the workspace budget.")
        elif source == "rate_limit":
            lines.append(throttle_retry_status(recovery["retry_at_ms"], recovery=recovery))
        elif not live:
            if source == "buffered_unsent":
                lines.append("The request never left the client. Resume to retry the saved input.")
            elif state == "capacity_queued" or source == "capacity_queue":
                lines.append("The request waited for capacity before sending.")
            elif state == "unadmitted" or source == "spend_ledger":
                lines.append("The request has no spending admission.")
            elif state == "authorized":
                lines.append(f"Resend authorized at #{recovery['authorization_sequence']}.")
                if timeout := recovery.get("http_read_timeout"):
                    lines.append(f"Read timeout for this resend · {timeout}s")
            elif not rejection:
                lines.append("The provider reply is unconfirmed.")
    if observed := snapshot.get("provider_outcome"):
        lines.extend(provider_outcome_lines(observed))
    lines.extend(archive_provider_lines(snapshot.get("provider_not_sent"), snapshot.get("unconfirmed_model_step")))
    for row in snapshot.get("approvals", [])[:4]:
        lines.append(f"Approval #{row['sequence']} · step {row['step'] + 1} · {_tool_text(row['tool'])}")
    for row in snapshot.get("approved", [])[:4]:
        lines.append(f"Decision #{row['sequence']} · step {row['step'] + 1} · {_tool_text(row['tool'])}")
    for row in snapshot.get("questions", [])[:4]:
        lines.append(f"Question #{row['sequence']} · step {row['step'] + 1}")
    for row in snapshot.get("effects", [])[:4]:
        state = "Editor acknowledgement pending" if row["editor"] else "Tool result pending"
        lines.append(f"{state} · #{row['sequence']} · step {row['step'] + 1} · {_tool_text(row['tool'])}")
        if job_id := row.get("job_id"):
            lines.append(format_foreground_job(job_id, row.get("job_observation")))
            if not live and phase == "effects":
                lines.append("Resume checks the original job before continuing.")
            if surface != "picker":
                lines.append(f"Use wairu jobs show {job_id} to inspect the job.")
        if row.get("repeatable_local_search") and not live:
            lines.append("Resume checks the original scope before repeating this local search.")
        if row.get("repeatable_whole_file_read") and not live:
            lines.append("Resume checks the original path and read scope before repeating this local read.")
        if (kind := observation_kind(row)) and not live and phase == "effects":
            command = f"resolve-{kind.casefold()}"
            if surface == "cli":
                lines.append(f"wairu turn {command} {ident} {row['sequence']} --at {at} --result RESULT.json")
            elif surface == "owner":
                lines.append(f"/{command} {ident} {row['sequence']} {at} RESULT.json")
            if kind == "shell" and surface in {"cli", "owner"}:
                lines.append('Use --unknown "REASON" in place of the result file to keep the exit unverified.')
    if settled := snapshot.get("settled_tools"):
        lines.append(f"Settled tool results · {settled:,}")
    if work := snapshot.get("recorded_work"):
        lines.extend(_recorded_work_lines(work, ident, surface))
    if context := snapshot.get("context"):
        lines.append(f"Context {context['state']} · step {context['step'] + 1} · receipt #{context['sequence']}")
        if context["state"] == "stopped" and (limit := context.get("retry_budget")):
            lines.append(f"{format_context_retry_stop(context)} · retries {limit['used']} of {limit['limit']}")
    if blocked := snapshot.get("blocked"):
        lines.append(f"Last recovery stop · {blocked.replace('_', ' ')}")
        if labels := replay_change_labels(snapshot.get("replay_changes")):
            lines.append(f"The authorized resend differs in {labels}. Restore the recorded values and resume.")
    if "spending" in snapshot:
        if balance := snapshot["spending"]:
            holds = balance["holds"]
            unknown = holds["started"]["attempts"] + holds["unknown"]["attempts"]
            held = format_usd(balance["held"])
            lines.append(f"Turn spending · {format_usd(balance['settled'])} settled · {held} held"
                         + (f" · {unknown:,} request(s) with unconfirmed billing" if unknown else ""))
            available = format_usd(balance["available"])
            lines.append(f"Workspace budget · {available} available"
                         + (" · frozen after provider overrun" if balance["quote_breached"] else ""))
        else:
            lines.append("Workspace spending evidence unavailable")
    if can_authorize and resend_cursor(snapshot):
        action = "authorizes one resend"
        if surface == "cli" and snapshot.get("interactive") is False:
            command = f"wairu --resume-turn {ident} --retry-provider-at {at}"
            action = "authorizes one resend and resumes"
        elif surface == "cli":
            command = f"wairu turn retry-provider {ident} --at {at}"
        elif surface == "acp":
            command = f"`retry-provider {ident} {at}`"
        else:
            command = f"/retry-provider {at}"
        lines.append(f"{command} {action}. The earlier request may have incurred charges.")
        if surface == "owner":
            lines.append("Add --resume to reopen the turn after authorization.")
    if can_authorize and surface in {"owner", "observer", "acp"}:
        timeout_at = retry_timeout_cursor(snapshot, require_verified_route=surface == "owner")
        if timeout_at is not None and surface == "acp":
            lines.append(f"On a supported direct route, use `retry-provider {ident} {timeout_at} --retry-read-timeout SECONDS`.")
        elif timeout_at is not None:
            condition = "On a supported direct route, " if surface == "observer" else ""
            lines.append(f"{condition}/retry-provider {timeout_at} --retry-read-timeout SECONDS sets the timeout for this resend.")
    if live:
        lines.append("Another coordinator owns this turn." if surface == "owner" else "A coordinator owns this turn.")
    lines.extend(f"{label} · {value}" for label, value in repair_recovery_rows(snapshot))
    lines.extend(f"{label} · {value}" for label, value in private_council_recovery_rows(snapshot))
    if surface == "cli" and phase == "closed" and snapshot.get("repair_source") and not snapshot.get("repair_followup"):
        lines.append(f"Use wairu turn repair {ident} --plan to inspect a new repair using the saved verifier evidence.")
    if regression := snapshot.get("repair_regression"):
        current, reference = regression["current"], regression["reference"]
        lines.append(f"Pytest reported {current['failed']} failures, compared with {reference['failed']} "
                     f"at the earlier verifier receipt {reference['result_at']} in turn {reference['turn_id']}.")
        if changes := regression.get("case_changes"):
            lines.append(f"Newly reported failed pytest cases: {len(changes['newly_reported'])}. "
                         f"Earlier failures absent from the current summary: {len(changes['no_longer_reported'])}.")
        if surface == "cli" and phase == "closed" and snapshot.get("repair_source"):
            lines.append(f"Use wairu turn restore-repair {ident} to preview restoration of tracked files.")
    if surface == "picker" or phase in {"closed", "archived"}:
        return "\n".join(lines)
    if (surface == "cli" and snapshot.get("interactive") is False and phase == "effects"
            and (snapshot.get("private_council") or {}).get("pending")):
        if any(child["state"] == "unavailable" for child in snapshot["private_council"]["pending"]):
            lines.append(f"Use wairu turn show {ident} --events to inspect the recorded boundary.")
        return "\n".join(lines)
    if surface == "observer" and phase == "approval":
        lines.append("Use /review to inspect a saved approval.")
    elif surface == "observer" and phase == "question":
        lines.append("The attached question notice shows how to answer.")
    elif phase in {"context_stopped", "archive_pending"}:
        if surface == "cli":
            lines.append(f"Use wairu turn show {ident} to inspect the recorded boundary.")
        elif surface == "acp":
            lines.append("Enter `archive-review` to inspect the verified conversation prefix.")
        else:
            lines.append("Use /archive-review to inspect the verified conversation prefix.")
    elif not live:
        when = " after a pool member becomes eligible" if snapshot.get("pool_retry_at_ms") else ""
        if surface == "cli":
            prefix = "wairu run" if snapshot.get("interactive") else "wairu"
            lines.append(f"Use {prefix} --resume-turn {ident} with the original options{when}.")
        elif surface == "observer":
            lines.append(f"Resume from the owner client{when}.")
        elif surface == "acp":
            lines.append(f"Enter `resume` to reopen the saved turn{when}.")
        else:
            lines.append(f"Use /resume-turn to reopen the saved turn{when}.")
    return "\n".join(lines)
