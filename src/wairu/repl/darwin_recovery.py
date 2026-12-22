"""Run and recover a recorded Darwin turn through the terminal tool bridge."""

import asyncio
import math
import sqlite3
from contextlib import AsyncExitStack
from functools import partial
from pathlib import Path

from wairu.sessions.compiler_feedback import DEFAULT_COMPILER_PREFIX_BYTES, MAX_COMPILER_PREFIX_BYTES
from wairu.sessions.darwin_check import DarwinCompletionCheck
from wairu.sessions.followups import Followup
from wairu.sessions.darwin_dialogue import (
    DialogueRecall,
    bind_dialogue,
    capture_dialogue,
    dialogue_cursor,
    dialogue_limits,
    validate_dialogue,
)
from wairu.sessions.darwin_edit_gate import DarwinEditGate
from wairu.sessions.darwin_pause import DEFAULT_DARWIN_PAUSE_POLL_SECONDS, DarwinPauseMonitor, move_darwin_pause, settle_darwin_pause
from wairu.sessions.darwin_questions import (
    DARWIN_QUESTION_POLICY, DEFAULT_QUESTION_POLL_SECONDS, DarwinQuestions, question_context_bytes, validate_question_policy,
)
from wairu.sessions.darwin_headless import (
    DarwinHeadlessLimits,
    DarwinInteractiveHost,
    DarwinUnavailable,
    run_headless_darwin_turn,
)
from wairu.sessions.darwin_read_observation import (
    check_read_decision_policy,
    observe_workspace_searches,
    read_observation_limit,
    read_post_hook_scope,
    recover_read_decisions,
    swarm_result_observation_limit,
)
from wairu.sessions.darwin_parent_spending import (
    PARENT_SPEND,
    DarwinParentSpending,
    prepare_parent_pool,
    prepare_parent_spend,
    recover_retained_parent_usage,
)
from wairu.sessions.darwin_recording import (
    DARWIN_COORDINATION_HOOK_VERSION,
    DARWIN_EDITOR_HANDOFF_VERSION,
    DARWIN_EDITOR_IMAGES_VERSION,
    DARWIN_EDITOR_PATCH_VERSION,
    DARWIN_EDITOR_READER_VERSION,
    DARWIN_EDITOR_VERSION,
    DARWIN_TERMINAL_GUARDED_STEERING_VERSION,
    DARWIN_TERMINAL_GUARDED_VERSION,
    DarwinRecording,
    latest_interactive_darwin,
    snapshot_limits,
)
from wairu.sessions.darwin_response import INTERACTIVE_DARWIN_RESPONSE_VERSION, DarwinResponse
from wairu.sessions.darwin_retry import (
    SHARED_PROVIDER_RETRY, TERMINAL_RETRY, TERMINAL_RETRY_BYTES, pin_terminal_requests, terminal_retry_limit,
)
from wairu.sessions.darwin_approval import edit_preview_bytes
from wairu.sessions.darwin_shared_review import DEFAULT_REVIEW_BYTES
from wairu.sessions.patch_undo import reviewed_file_undo_bytes
from wairu.sessions.darwin_stream import (
    DARWIN_INTERRUPTED_MESSAGE,
    DEFAULT_NATIVE_DECISION_STREAM_BYTES,
    DarwinStop,
    cognitive_cycle_of,
    darwin_model_calls_metered,
    reflection_context_enabled,
    supports_native_decision_stream,
)
from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts
from wairu.sessions.editor_line_reader import EDITOR_READER_VERSION
from wairu.sessions.fly_checkpoint import FlyDarwinRoute
from wairu.sessions.journal import JournalWriter, contract_digest
from wairu.sessions.required_check import (
    EXIT_REQUIRED_CHECK_FAILED, required_check_failed, required_check_summary,
    verifier_edit_observation_fields, verifier_supervision_fields,
)
from wairu.sessions.response_schema import EXIT_INVALID_RESPONSE, ResponseSchema, response_failure_text
from wairu.sessions.trace_darwin import BREAKER_LABELS, HOST_STOP_MESSAGES
from wairu.sessions.tool_dispatch import keep_coding_journal_open_from_config
from wairu.sessions.turn_pausing import DARWIN_PAUSE_FENCE, SHARED_DARWIN_PAUSE
from wairu.sessions.worktree_verifiers import DEFAULT_DIAGNOSTIC_CONTEXT_LINES


def _authority(session) -> str:
    persona = session._active_persona
    return contract_digest({
        "persona": getattr(persona, "name", None),
        "grants": getattr(persona, "tool_allow", None),
        "persona_prompt": session._persona_prompt_section(),
        "argument_feedback": session._wairu_config_section("darwin").get("tool_argument_feedback", True),
        **{name: session._wairu_config_section(name) for name in ("plugins", "hooks", "moderation", "grimoire")},
    })


async def _render(session, recording, payload: dict) -> str:
    from wairu.repl.session import _UnavailableReply, logger
    from wairu.sessions.darwin_swarm_reports import SWARM_REPORT_COVERAGE, coverage_notices

    if recording.opening.get("darwin_steering") and not recording.opening.get("editor_buffer_guard"):
        from wairu.sessions.turn_steering import steering_receipts

        writer = recording.writer
        await session._record_delivered_steering(writer, darwin=True)
        try:
            steering = await asyncio.to_thread(steering_receipts, writer.journal, writer.workspace, writer.id)
        except (OSError, sqlite3.Error) as exc:
            logger.debug("Could not load steering status for %s: %s", writer.id, exc)
        else:
            if outstanding := sum(row["state"] != "delivered" for row in steering):
                session._recorded_notice(f"Steering corrections without confirmed delivery · {outstanding}.")
    for notice in coverage_notices(payload.get(SWARM_REPORT_COVERAGE)):
        session._recorded_notice(notice)
    findings = payload.get("required_findings")
    if findings is not None:
        from wairu.host.job_access import plain_output
        from wairu.repl.findings_commands import format_findings_verdict
        from wairu.sessions.session_redaction import redact_known_secrets

        answer = plain_output(redact_known_secrets(format_findings_verdict(findings)))
    else:
        answer = payload["response"]
    check = payload.get("required_check")
    if validation := payload.get("response_validation"):
        if check is not None:
            session._recorded_notice(f"Required shell check {required_check_summary(check)}.")
        if validation["status"] == "invalid_response":
            return _UnavailableReply(response_failure_text(validation["reason"]))
        return _UnavailableReply(answer) if required_check_failed(check) else answer
    if check is not None:
        answer = f"Required shell check {required_check_summary(check)}.\n\n{answer}"
    if required_check_failed(check) or (findings is not None and findings["status"] != "verified"):
        return _UnavailableReply(answer)
    return answer


def _completion_exit(payload: dict) -> int:
    from wairu.sessions.turn_findings import EXIT_REQUIRED_FINDINGS_MISSING

    if payload.get("response_validation", {}).get("status") == "invalid_response":
        return EXIT_INVALID_RESPONSE
    if payload.get("required_findings", {}).get("status") == "incomplete":
        return EXIT_REQUIRED_FINDINGS_MISSING
    return EXIT_REQUIRED_CHECK_FAILED if required_check_failed(payload.get("required_check")) else 0


def _claim_operator_interrupt(session) -> bool:
    claim = getattr(session._ui, "claim_darwin_interrupt", None)
    return claim is not None and claim() is True


async def _operator_interrupt(session, recording, trace=None) -> tuple[str, int]:
    from wairu.repl.session import _UnavailableReply

    await recording.record_operator_interrupt()
    if recording.completed is not None:
        return await _render(session, recording, recording.completed), _completion_exit(recording.completed)
    if trace is not None:
        trace.darwin_stop("operator_interrupt")
    return _UnavailableReply("Darwin interrupted. The turn is saved. Use /recovery to inspect it."), 130


def _paused_reply(recording) -> str:
    from wairu.repl.session import _UnavailableReply

    command = "/resume" if recording.opening.get("editor_buffer_guard") else "/resume-turn"
    return _UnavailableReply(f"Darwin turn paused. Use /recovery to inspect it, then {command} from the owner.")


async def _settle_shared_pause(recording, monitor, trace):
    if monitor is None:
        return None
    await monitor.close()
    return _paused_reply(recording) if await settle_darwin_pause(recording, trace) else None


def _live_council(session):
    if getattr(session, "_agent_council_engine", None) in ("darwin", "auto"):
        return getattr(session, "_agent_council", None)
    return None


def _pending_coordination(recording, name):
    approval = recording.extra.get("pending_approval") or {}
    decision = recording.extra.get("pending_native_decision") or {}
    proposed = approval.get("act") if approval.get("kind") == "coordination" else decision.get("proposal")
    if proposed and proposed["action"]["name"] == name:
        return proposed["iteration"], proposed["action"]
    return None


def _register_repl_tool(session, manager, definition, **handler_options) -> str | None:
    from wairu.sessions.darwin_stream import darwin_tool_inventory_metadata, upsert_darwin_tool
    from wairu.sessions.tool_dispatch import convert_tools_to_llmcore

    allowed = getattr(session._active_persona, "tool_allow", None)
    if allowed is not None and definition.name not in allowed:
        return None
    registry = getattr(manager, "_tool_manager", None)
    if not callable(getattr(registry, "restrict_tool_catalog", None)):
        raise ValueError("The installed llmcore cannot scope Darwin tools to the recorded turn.")
    [tool] = convert_tools_to_llmcore([definition])
    if not upsert_darwin_tool(
        registry, tool, f"wairu.repl.{session.session_id}.{definition.name}",
        session._make_repl_darwin_tool_handler(definition, **handler_options),
        darwin_tool_inventory_metadata(definition),
    ):
        raise ValueError(f"{definition.name} could not be registered for this Darwin turn.")
    return definition.name


def _register_coordination(session, manager, source, scope, **handler_options):
    if scope is None or source is None or source.recorded_scope() != scope:
        return None
    if definitions := source.get_tool_definitions():
        if handler_options.get("swarm") is not None and getattr(session, "_rune_catalog", None) is not None:
            # Workers can enumerate the same source during execution.
            # Bind its catalog policy before the handler snapshots it.
            definitions = session._rune_catalog.sync(source.name, definitions)
        [definition] = definitions
        return definition if _register_repl_tool(session, manager, definition, **handler_options) else None
    return None


async def _register_swarm_archive_readers(session, manager, recording, tools):
    from wairu.plugins.builtin.jobs import ProcessJobsPlugin
    from wairu.sessions.process_jobs import PROPOSE_COUNCIL_READS, READ_SWARM_RESULT
    from wairu.sessions.tool_dispatch import _native_job_plugin

    names = [READ_SWARM_RESULT]
    if recording.opening["darwin_config"].get("grouped_council_archive_proposals") is True:
        names.append(PROPOSE_COUNCIL_READS)
    allowed = getattr(session._active_persona, "tool_allow", None)
    names = [name for name in names if allowed is None or name in allowed]
    definitions = {tool.name: tool for tool in tools if tool.name in names}
    if any(name not in definitions for name in names):
        plugin = ProcessJobsPlugin({"background_reviews": True, "council_archive_proposals": True})
        await plugin.initialize()
        await plugin.on_session_start(recording.writer.parent)
        for tool in plugin.get_tools():
            if tool.name in names:
                definitions.setdefault(tool.name, tool)
    for name in names:
        definition = definitions.get(name)
        plugin = _native_job_plugin(definition, name)
        jobs = plugin.jobs if plugin is not None else None
        if (jobs is None or jobs.workspace != recording.writer.workspace or jobs.owner != recording.writer.parent
                or not _register_repl_tool(session, manager, definition)):
            raise ValueError("Restore the native Swarm evidence tools for this recorded Darwin conversation.")
    return tuple(definitions[name] for name in names)


async def start_recorded_darwin(
    session, manager, *, prompt: str, context: str, provider: str | None, model: str | None,
    effort: str | None, listed_effort: bool, verifier: DarwinCompletionCheck | None, options: dict,
    display_prompt: str | None = None, inline_images=(), background_reply=None, attached_submission=None,
    darwin_findings: dict | None = None, staged_images=(), local_followup: Followup | None = None,
    participant_guidance: dict | None = None,
) -> str:
    from wairu.sessions.darwin_attempts import native_context_receipts, phase_input_limit
    from wairu.sessions.darwin_history import (
        FINALIZE_RETRY_OPTION,
        HISTORY_RETRY_OPTION,
        RETRY_PRESERVE_FINDING_LINES,
        RETRY_PRESERVE_REPEATED_RESULTS,
        darwin_history_limits,
        preserve_repeated_retry_results,
        preserve_retry_finding_lines,
        retry_history_iterations,
    )

    cfg = session._wairu_config_section("darwin")
    if attached_submission is not None:
        if (background_reply is not None or not attached_submission.include_darwin
                or prompt != attached_submission.text or display_prompt not in (None, prompt)):
            raise ValueError("The Darwin prompt differs from its queued companion submission.")
        display_prompt = prompt
    if local_followup is not None:
        if (attached_submission or background_reply or prompt != local_followup.text
                or display_prompt not in (None, prompt)):
            raise ValueError("The Darwin prompt differs from its queued follow-up.")
        display_prompt = prompt
    requested = attached_submission.response_schema if attached_submission is not None else None
    schema = ResponseSchema.from_record(requested) if requested is not None else session.response_schema
    response_contract = None
    if schema is not None:
        native = session._wairu_config_section("protocol").get("interactive_native_response_repair", False)
        if type(native) is not bool:
            raise ValueError("[wairu.protocol].interactive_native_response_repair must be a boolean.")
        response_contract = DarwinResponse.render(schema, session._require_grimoire_runtime(), native=native)
    history_turns, history_bytes = dialogue_limits(cfg)
    history_recall = DialogueRecall.from_config(cfg)
    limits = DarwinHeadlessLimits.from_config(cfg, surface="repl")
    darwin_config = {"headless_resume_snapshot": cfg.get("headless_resume_snapshot", {}),
                     "native_context_receipts": native_context_receipts(cfg),
                     "max_phase_input_tokens": phase_input_limit(cfg),
                     "reviewed_edit_preview_bytes": edit_preview_bytes(cfg),
                     "reviewed_file_undo_bytes": reviewed_file_undo_bytes(cfg)}
    share_reviews = cfg.get("repl_share_approvals", False)
    if type(share_reviews) is not bool:
        raise ValueError("[wairu.darwin].repl_share_approvals must be a boolean.")
    editor = getattr(session._ui, "requires_recorded_darwin", False) is True
    budget = session._recorded_budget
    if budget is not None and editor:
        raise ValueError("Guarded Darwin parent spending is available in terminal conversations.")
    if editor and getattr(cognitive_cycle_of(manager), "supports_act_resume", False) is not True:
        raise ValueError("The installed llmcore cannot restore recorded editor approvals.")
    handoff = None
    if editor and session._ui.requires_editor_edit_handoff:
        if not session._ui.read_buffer:
            raise ValueError("Editor-applied handoff requires ACP file-read support.")
        handoff = "versioned" if session._ui.versioned_edit else "manual"
    editor_reader = (
        session._tool_dispatcher.darwin_editor_reader(Path.cwd()) if editor and session._tool_dispatcher else None
    )
    if share_reviews:
        limit = cfg.get("repl_shared_approval_bytes", DEFAULT_REVIEW_BYTES)
        if type(limit) is not int or not 1 <= limit <= DEFAULT_REVIEW_BYTES:
            raise ValueError(f"[wairu.darwin].repl_shared_approval_bytes must be an integer from 1 to {DEFAULT_REVIEW_BYTES}.")
        darwin_config["repl_shared_approval_bytes"] = limit
    for name in ("repl_correct_read_prefixes", "repl_correct_edit_prefixes", "repl_diagnostic_read_hints"):
        enabled = cfg.get(name, cfg.get("tool_argument_feedback", True))
        if type(enabled) is not bool:
            raise ValueError(f"[wairu.darwin].{name} must be a boolean.")
        darwin_config[name] = enabled
    cycle = cognitive_cycle_of(manager)
    participant_review = participant_guidance is not None
    participant_patch_review = bool((participant_guidance or {}).get("patch_paths"))
    participant_scope = []
    if participant_review:
        from wairu.sessions.participant_guidance import darwin_participant_readers, validate_darwin_participant_guidance

        if editor or inline_images or verifier is not None or darwin_findings is not None or (
            attached_submission or background_reply or local_followup
        ):
            raise ValueError("Saved participant advice requires a recorded Darwin terminal text review.")
        registry = getattr(manager, "_tool_manager", None)
        if not callable(getattr(registry, "restrict_tool_catalog", None)):
            raise ValueError("The installed llmcore cannot restrict Darwin to the review's readers.")
        tools = session._plugin_registry.get_all_tools() if session._plugin_registry is not None else ()
        participant_scope = darwin_participant_readers(tools, session._darwin_tool_allow(manager))
        validate_darwin_participant_guidance(participant_guidance, participant_scope, str(Path.cwd().resolve()),
                                            session.session_id)
    swarm_only_review = darwin_findings is not None and darwin_findings.get("swarm_only") is True
    question_policy = None
    protocol = session._wairu_config_section("protocol")
    questions = cfg.get("repl_questions", protocol.get("interactive_questions", False))
    background_questions = cfg.get("repl_background_questions", protocol.get("background_questions", False))
    if type(questions) is not bool or type(background_questions) is not bool:
        raise ValueError("[wairu.darwin].repl_questions and repl_background_questions must be booleans.")
    if (questions or background_questions) and not participant_review:
        if not all(getattr(cycle, flag, False) is True for flag in ("supports_act_resume", "supports_native_decision_resume")):
            raise ValueError("The installed llmcore cannot reopen a recorded Darwin question.")
        exact_feedback = cfg.get("repl_exact_question_feedback", True)
        if type(exact_feedback) is not bool:
            raise ValueError("[wairu.darwin].repl_exact_question_feedback must be a boolean.")
        question_policy = validate_question_policy({
            "version": 1, "shared": cfg.get("repl_share_questions", False),
            "poll_seconds": cfg.get("repl_question_poll_seconds", DEFAULT_QUESTION_POLL_SECONDS),
            **({"background": True} if background_questions else {}),
            **({"blocking": False} if not questions else {}),
            **({"exact_feedback": True, "context_bytes": question_context_bytes(cfg)} if exact_feedback else {}),
        })
    read_bytes = read_observation_limit(cfg)
    if darwin_findings is not None:
        from wairu.sessions.darwin_findings import DARWIN_FINDINGS, DEFAULT_FINDINGS_READ_BYTES, check_darwin_findings_contract

        check_darwin_findings_contract(darwin_findings)
        if editor or inline_images or response_contract is not None or attached_submission or background_reply:
            raise ValueError("A findings review needs a recorded Darwin terminal text turn.")
        if (not getattr(cycle, "supports_initial_context_in_decisions", False)
                or not callable(getattr(cycle, "with_history_summary_projection", None))
                or (darwin_findings["repairs"] and not callable(getattr(cycle, "with_final_answer_gate", None)))):
            raise ValueError("The installed llmcore cannot carry the findings contract through Darwin decisions.")
        read_bytes = read_bytes or DEFAULT_FINDINGS_READ_BYTES
    if read_bytes:
        if getattr(cycle, "supports_observe_resume", False) is not True:
            raise ValueError("The installed llmcore cannot continue a recorded file read at OBSERVE.")
        darwin_config["repl_read_observation_bytes"] = read_bytes
        darwin_config["observe_workspace_searches"] = observe_workspace_searches(cfg, default=True)
    from wairu.sessions.process_jobs import PROPOSE_COUNCIL_READS, READ_SWARM_RESULT, SWARM_ARCHIVE_READERS

    jobs = session._wairu_config_section("plugins").get("jobs", {})
    grouped = isinstance(jobs, dict) and jobs.get("council_archive_proposals", True) is True
    readers = SWARM_ARCHIVE_READERS if grouped else {READ_SWARM_RESULT}
    allowed = getattr(session._active_persona, "tool_allow", None)
    if (not participant_review and (swarm_bytes := swarm_result_observation_limit(cfg))
            and (allowed is None or readers.intersection(allowed))):
        if getattr(cycle, "supports_observe_resume", False) is not True:
            raise ValueError("The installed llmcore cannot recover recorded Darwin Swarm result reads.")
        darwin_config["repl_swarm_result_observation_bytes"] = swarm_bytes
        if grouped and (allowed is None or PROPOSE_COUNCIL_READS in allowed):
            darwin_config["grouped_council_archive_proposals"] = True
    if recover_read_decisions(cfg):
        darwin_config["recover_read_decisions"] = True
        check_read_decision_policy(darwin_config, cycle, headless=False)
        if scope := read_post_hook_scope(session._hook_runner):
            darwin_config["read_post_hook_scope"] = scope
    darwin_config["reflect_initial_context"] = reflection_context_enabled(
        cfg, supported=getattr(cycle, "supports_initial_context_in_reflection", False) is True,
    )
    observes_edits = all(getattr(cycle, capability, False) is True for capability in (
        "supports_act_resume", "supports_native_decision_resume", "supports_observe_resume",
    ))
    observe_edits = cfg.get("repl_observe_file_edits", observes_edits)
    if type(observe_edits) is not bool:
        raise ValueError("[wairu.darwin].repl_observe_file_edits must be a boolean.")
    if observe_edits and not observes_edits:
        raise ValueError("The installed llmcore cannot continue a recorded file edit at OBSERVE.")
    darwin_config["repl_observe_file_edits"] = observe_edits
    from wairu.sessions.darwin_source_history import (
        LIVE_SOURCE_LIMITS,
        UNVERIFIED_HISTORY_POLICY,
        darwin_live_source_limits,
        grep_source_history_enabled,
        plain_source_history_enabled,
        source_history_enabled,
        withhold_unverified_history,
    )
    from wairu.sessions.darwin_state import DARWIN_RECORDED_OPTIONS, darwin_state_option
    from wairu.sessions.darwin_workspace_search import SEARCH_POLICY, search_history_enabled

    darwin_config["retire_stale_tool_sources"] = source_history_enabled(cfg, cycle, observe_edits=observe_edits)
    darwin_config["retire_whole_file_sources"] = plain_source_history_enabled(cfg, darwin_config["retire_stale_tool_sources"])
    darwin_config["retire_grep_sources"] = grep_source_history_enabled(cfg, darwin_config["retire_stale_tool_sources"])
    if source_limits := darwin_live_source_limits(cfg, cycle, darwin_config["retire_stale_tool_sources"]):
        darwin_config[LIVE_SOURCE_LIMITS] = source_limits
    if withhold_unverified_history(cfg, live_checks=bool(source_limits)):
        darwin_config[UNVERIFIED_HISTORY_POLICY] = True
    for name in DARWIN_RECORDED_OPTIONS:
        if darwin_state_option(cfg, name):
            darwin_config[name] = True
    if history_limits := darwin_history_limits(cfg):
        darwin_config["history_limits"] = history_limits
    if retry_iterations := retry_history_iterations(cfg):
        darwin_config[HISTORY_RETRY_OPTION] = retry_iterations
    if finalize_retry_iterations := retry_history_iterations(cfg, finalize=True):
        darwin_config[FINALIZE_RETRY_OPTION] = finalize_retry_iterations
    if RETRY_PRESERVE_REPEATED_RESULTS in cfg:
        darwin_config[RETRY_PRESERVE_REPEATED_RESULTS] = preserve_repeated_retry_results(cfg)
    if RETRY_PRESERVE_FINDING_LINES in cfg:
        darwin_config[RETRY_PRESERVE_FINDING_LINES] = preserve_retry_finding_lines(cfg)
    darwin_config[SEARCH_POLICY] = search_history_enabled(cfg, bool(source_limits))
    grouped = cfg.get("repl_grouped_patches", observe_edits)
    if type(grouped) is not bool or (grouped and not observe_edits):
        raise ValueError("repl_grouped_patches requires a boolean and repl_observe_file_edits.")
    patch = (session._tool_dispatcher.darwin_patch(Path.cwd(), editor=editor)
             if session._tool_dispatcher and (editor or grouped) and not swarm_only_review
             and (not participant_review or participant_patch_review) else None)
    if participant_patch_review and patch is None:
        raise ValueError("Participant patch review requires Darwin grouped patches and a persona allowed to use patch_files.")
    editor_patch = editor and patch is not None
    if not editor and patch is not None:
        darwin_config["repl_grouped_patches"] = True
    radius = cfg.get("repl_diagnostic_context_lines", DEFAULT_DIAGNOSTIC_CONTEXT_LINES)
    if type(radius) is not int or not 0 <= radius <= 20:
        raise ValueError("[wairu.darwin].repl_diagnostic_context_lines must be a whole number from 0 to 20.")
    darwin_config["repl_diagnostic_context_lines"] = radius
    prefix_bytes = cfg.get("repl_diagnostic_prefix_bytes", DEFAULT_COMPILER_PREFIX_BYTES)
    if type(prefix_bytes) is not int or not 0 <= prefix_bytes <= MAX_COMPILER_PREFIX_BYTES:
        raise ValueError(f"[wairu.darwin].repl_diagnostic_prefix_bytes must be an integer from 0 to {MAX_COMPILER_PREFIX_BYTES}.")
    darwin_config["repl_diagnostic_prefix_bytes"] = prefix_bytes
    paths = [] if swarm_only_review or participant_review else cfg.get("repl_finish_on_verified_edits", [])
    if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
        raise ValueError("[wairu.darwin].repl_finish_on_verified_edits must be a list of workspace file paths.")
    if paths:
        from wairu.sessions.required_edits import prepare_edit_paths

        if verifier is None:
            raise ValueError("Set a required shell check for repl_finish_on_verified_edits.")
        if getattr(cognitive_cycle_of(manager), "supports_act_resume", False) is not True:
            raise ValueError("The installed llmcore cannot record native edits for verified delivery.")
        paths = prepare_edit_paths(Path.cwd(), paths)
    if verifier is not None:
        from wairu.sessions.darwin_check import TERMINAL_DIAGNOSTIC_LIMIT, terminal_diagnostic_limit

        darwin_config[TERMINAL_DIAGNOSTIC_LIMIT] = terminal_diagnostic_limit(cfg)
    snapshot_limits(darwin_config)
    if not darwin_model_calls_metered(manager):
        raise ValueError("The installed llmcore cannot record interactive Darwin model attempts.")
    if share_reviews and getattr(cognitive_cycle_of(manager), "supports_act_resume", False) is not True:
        raise ValueError("The installed llmcore cannot restore shared Darwin approvals.")
    if ((context or verifier is not None or response_contract is not None or participant_review)
            and getattr(cognitive_cycle_of(manager), "supports_initial_context_in_decisions", False) is not True):
        raise ValueError("The installed llmcore cannot carry saved workspace guidance into Darwin decisions.")
    if inline_images:
        from wairu.sessions.handoff_images import require_vision_model

        if budget is not None:
            raise ValueError("Select a Darwin vision route without a parent budget to send images.")
        model = require_vision_model(session._llmcore, provider, model)
    reserved = attached_submission or background_reply or local_followup
    recording = DarwinRecording.create(interactive_parent=session.session_id, turn_id=reserved.turn_id if reserved else None)
    writer = recording.writer
    authority = _authority(session)
    if background_reply:
        from wairu.sessions.background_questions import darwin_background_source

        with writer.journal.transaction() as db:
            source = darwin_background_source(db, writer.workspace, writer.parent, background_reply.origin)
        route = FlyDarwinRoute.from_extra(source)
        if (route != FlyDarwinRoute.from_client(session._llmcore, route.provider, route.model)
                or authority != source["authority"] or editor != bool(source["editor_buffer_guard"])):
            raise ValueError("Restore the original Darwin model, tool authority and owner surface to admit the queued answer.")
        effort, listed_effort = source["effort"], source["listed_effort"]
        if prompt != background_reply.text or display_prompt is not None:
            raise ValueError("The Darwin follow-up prompt differs from the queued answer.")
        display_prompt = background_reply.text
    else:
        route = FlyDarwinRoute.from_client(session._llmcore, provider, model)
    if cfg.get("repl_stream_native_decisions") is True:
        if getattr(cognitive_cycle_of(manager), "supports_native_decision_resume", False) is not True:
            raise ValueError("The installed llmcore cannot recover streamed Darwin tool decisions.")
        if not supports_native_decision_stream(session._llmcore, session._llmcore.get_provider(route.provider), route.model):
            raise ValueError("Select a Darwin route with verifiable native streams or disable repl_stream_native_decisions.")
        limit = cfg.get("repl_stream_decision_bytes", DEFAULT_NATIVE_DECISION_STREAM_BYTES)
        if type(limit) is not int or limit < 1:
            raise ValueError("[wairu.darwin].repl_stream_decision_bytes must be a positive integer.")
        darwin_config["repl_stream_decision_bytes"] = limit
    parent_scope = None
    if budget is not None:
        if "headless_guarded_reply_bytes" in cfg:
            darwin_config["headless_guarded_reply_bytes"] = cfg["headless_guarded_reply_bytes"]
        stream = "repl_stream_decision_bytes" in darwin_config
        if pool := session.recorded_pool_name:
            parent_scope = await asyncio.to_thread(prepare_parent_pool, session._llmcore, recording, route,
                                                   budget, darwin_config, stream=stream, name=pool)
        else:
            parent_scope = await asyncio.to_thread(prepare_parent_spend, session._llmcore, recording, route,
                                                   budget, darwin_config, stream=stream)
    if not editor and parent_scope is None and pin_terminal_requests(cfg, default=True):
        darwin_config[TERMINAL_RETRY] = True
        darwin_config[TERMINAL_RETRY_BYTES] = terminal_retry_limit(cfg)
    keep_wal = keep_coding_journal_open_from_config(session._wairu_config_section("protocol"))
    async with AsyncExitStack() as turn_scope:
        turn_scope.enter_context(DarwinVerifierReceipts(session.session_id).writer.claim())
        await turn_scope.enter_async_context(writer.journal.retain_wal(enabled=keep_wal))
        if await session._pending_recorded_turn():
            raise ValueError("A recorded turn is pending. Use /recovery before sending another prompt.")
        dialogue_scope = None
        if history_turns and history_bytes:
            observed = await asyncio.to_thread(
                dialogue_cursor, writer.journal, writer.workspace, writer.parent, session.llmcore_session_id,
            )
            dialogue_scope = (session.llmcore_session_id, observed)
        dialogue = await asyncio.to_thread(
            capture_dialogue, writer.journal, writer.workspace, writer.parent, session.llmcore_session_id, session._llmcore,
            turns=history_turns, byte_limit=history_bytes, query=display_prompt or prompt, recall=history_recall,
        )
        if (dialogue and dialogue["text"]
                and getattr(cognitive_cycle_of(manager), "supports_initial_context_in_decisions", False) is not True):
            raise ValueError("The installed llmcore cannot carry prior dialogue into recorded Darwin decisions.")
        if dialogue is not None:
            context, dialogue = bind_dialogue(context, dialogue)
        lookup = None
        if history_turns and history_bytes and not participant_review:
            from wairu.sessions.dialogue_lookup import lookup_admission

            lookup = await asyncio.to_thread(
                lookup_admission, writer.journal, writer.workspace, writer.parent,
                session.llmcore_session_id, session._wairu_config_section("history"),
            )
        source = None if participant_review else _live_council(session)
        council_scope = None
        if source is not None:
            from wairu.repl.council_tool import admit_private_council_scope

            council_scope = await asyncio.to_thread(admit_private_council_scope, session, source)
        swarm = None if participant_review else getattr(session, "_swarm", None)
        swarm_scope = (await asyncio.to_thread(swarm.admit_recorded_scope)
                       if swarm is not None and not session._swarm_needs_lite() else None)
        if darwin_findings and darwin_findings.get("from_swarm"):
            from wairu.sessions.darwin_findings import bind_nested_swarm_findings, nested_swarm_findings_enabled

            direct = (swarm_scope or {}).get("require_reads")
            nested = nested_swarm_findings_enabled(swarm_scope or {})
            if not (direct or nested):
                raise ValueError("Enable checked Swarm reads with /swarm on --require-reads or a guarded "
                                 "--require-nested-reads grant before running a Swarm review.")
            darwin_findings = bind_nested_swarm_findings(
                darwin_findings, swarm_scope or {}, session._wairu_config_section("protocol"),
                fenced_prose_setting="repl_nested_findings_allow_fenced_prose",
            )
        if swarm_only_review:
            allowed = getattr(session._active_persona, "tool_allow", None)
            if allowed is not None and "agent_swarm" not in allowed:
                raise ValueError("The active persona must allow agent_swarm for a Swarm-only review.")
        from wairu.sessions.darwin_swarm_reports import (
            SWARM_COVERAGE_LIMIT,
            SWARM_REPORT_CARRY,
            SWARM_REPORT_CONTEXT,
            SWARM_REPORT_PAGE_BYTES,
            admit_swarm_report_context,
        )

        for setting in (SWARM_REPORT_CONTEXT, SWARM_REPORT_PAGE_BYTES, SWARM_REPORT_CARRY, SWARM_COVERAGE_LIMIT):
            if setting in cfg:
                darwin_config[setting] = cfg[setting]
        admit_swarm_report_context(darwin_config, swarm_scope)
        coordination = bool(swarm_scope or council_scope)
        version = DARWIN_COORDINATION_HOOK_VERSION if coordination else 1
        if response_contract is not None:
            version = INTERACTIVE_DARWIN_RESPONSE_VERSION
        if editor:
            version = DARWIN_EDITOR_READER_VERSION if editor_reader is not None else DARWIN_EDITOR_VERSION
        if editor_patch or handoff:
            if not all(getattr(cycle, capability, False) is True for capability in (
                "supports_act_resume", "supports_native_decision_resume", "supports_observe_resume",
            )):
                raise ValueError("The installed llmcore cannot recover recorded editor patch and handoff results.")
            version = DARWIN_EDITOR_HANDOFF_VERSION if handoff else DARWIN_EDITOR_PATCH_VERSION
        if editor and inline_images:
            version = DARWIN_EDITOR_IMAGES_VERSION
        if (coordination
                and not all(getattr(cycle, capability, False) is True
                            for capability in ("supports_act_resume", "supports_unregistered_observe_resume"))):
            raise ValueError("The installed llmcore cannot restore completed calls after a coordination grant closes.")
        steering = _steering_admission(cfg, session._ui, editor=editor)
        if parent_scope is not None:
            version = DARWIN_TERMINAL_GUARDED_STEERING_VERSION if steering else DARWIN_TERMINAL_GUARDED_VERSION
        shared_provider_retry = cfg.get("repl_shared_provider_retry", False)
        if type(shared_provider_retry) is not bool:
            raise ValueError("[wairu.darwin].repl_shared_provider_retry must be a boolean.")
        shared_pause = cfg.get("repl_shared_pause", False)
        if type(shared_pause) is not bool:
            raise ValueError("[wairu.darwin].repl_shared_pause must be a boolean.")
        pause_poll = cfg.get("repl_pause_poll_seconds", DEFAULT_DARWIN_PAUSE_POLL_SECONDS)
        if shared_pause and (type(pause_poll) not in (float, int) or not math.isfinite(pause_poll) or pause_poll <= 0):
            raise ValueError("[wairu.darwin].repl_pause_poll_seconds must be positive and finite.")
        opening = {
            "prompt": prompt, "context": context, "authority": authority,
            **({"persona_name": session.active_persona.name} if session.active_persona is not None else {}),
            "effort": effort, "listed_effort": listed_effort, "darwin_config": darwin_config,
            "options": options, "verifier_arguments": verifier.arguments if verifier else None,
            **(verifier_supervision_fields(protocol) if verifier else {}),
            **(verifier_edit_observation_fields(protocol) if verifier and not paths else {}),
            "max_model_attempts": limits.max_model_attempts if limits else None,
            **({"local_hook_recovery": True} if getattr(session._hook_runner, "has_post_tool", False) else {}),
            **({"display_prompt": display_prompt} if display_prompt is not None else {}),
            **({"background_reply": background_reply.provenance} if background_reply else {}),
            **({"submission_id": attached_submission.command_id} if attached_submission else {}),
            **({"local_followup": True} if local_followup is not None else {}),
            **({"verify_after_edits": paths} if paths else {}),
            **({"prior_dialogue": dialogue} if dialogue is not None else {}),
            **({"dialogue_lookup": lookup} if lookup is not None else {}),
            **({"private_council_scope": council_scope} if council_scope else {}),
            **({"swarm_scope": swarm_scope, "swarm_session_id": swarm.dispatcher.session_id} if swarm_scope else {}),
            **({DARWIN_FINDINGS: darwin_findings} if darwin_findings is not None else {}),
            **({"participant_guidance": participant_guidance, "participant_read_scope": participant_scope}
               if participant_review else {}),
            **({"response_contract": response_contract.record} if response_contract is not None else {}),
            **({"editor_buffer_guard": True} if editor else {}),
            **steering,
            **({SHARED_PROVIDER_RETRY: True} if shared_provider_retry and parent_scope is None else {}),
            **({PARENT_SPEND: parent_scope} if parent_scope is not None else {}),
            **({SHARED_DARWIN_PAUSE: True, "pause_poll_seconds": pause_poll} if shared_pause else {}),
            **({DARWIN_QUESTION_POLICY: question_policy} if question_policy is not None else {}),
            **({"editor_reader": EDITOR_READER_VERSION} if editor_reader is not None else {}),
            **({"editor_patch": "handoff" if handoff else "buffer"} if editor_patch else {}),
            **({"editor_handoff": handoff} if handoff else {}),
        }
        if preparing := getattr(session._ui, "darwin_turn_preparing", None):
            preparing(recording)
        try:
            await recording.open(opening, route, limits.timeout_seconds if limits else None, version=version,
                                 dialogue_scope=dialogue_scope, inline_images=inline_images, background_reply=background_reply,
                                 attached_submission=attached_submission, local_followup=local_followup)
        except asyncio.CancelledError:
            if not _claim_operator_interrupt(session) or not writer.tail:
                raise
            response, _ = await _operator_interrupt(session, recording)
            return response
        finally:
            if staged_images and writer.tail:
                session.release_staged_images(staged_images)
        if background_reply:
            from wairu.sessions.background_questions import background_answer_text

            shown = background_answer_text(background_reply.text)
            session._record_turn("user", shown, kind="background_answer")
            if session._ui is not None and (notify := getattr(session._ui, "attached_prompt", None)) is not None:
                notify(shown)
        elif queued := attached_submission or local_followup:
            session._record_turn("user", queued.text)
            if notify := getattr(session._ui, "attached_prompt", None):
                notify(queued.text)
            elif local_followup is not None:
                session._recorded_notice(f"Running queued prompt {queued.turn_id[:8]}.")
        session._recorded_notice(f"Recorded Darwin turn {recording.writer.id}.")
        if participant_patch_review:
            session._recorded_notice("Participant advice · Darwin patch review · each diff requires owner approval")
        elif participant_review:
            session._recorded_notice("Participant advice · read-only Darwin review")
        return await _drive(session, manager, recording, route, verifier)


def _steering_admission(cfg, ui, *, editor):
    if editor:
        enabled = cfg.get("repl_editor_steering", True)
        if type(enabled) is not bool:
            raise ValueError("[wairu.darwin].repl_editor_steering must be a boolean.")
        return {"darwin_steering": 1} if enabled else {}
    owner = cfg.get("repl_owner_steering", True)
    attached = cfg.get("repl_shared_steering", False)
    if type(owner) is not bool or type(attached) is not bool:
        raise ValueError("[wairu.darwin] repl_owner_steering and repl_shared_steering must be booleans.")
    grants = {}
    if owner and getattr(ui, "accepts_owner_steering", False) is True:
        grants["darwin_owner_steering"] = True
    if attached:
        grants["darwin_attached_steering"] = True
    return {"darwin_steering": 1, **grants} if grants else {}


async def resume_recorded_darwin(
    session, recording, *, retry_provider_at: int | None = None, reviewed_at: int | None = None,
) -> str:
    from wairu.repl.usage_stats import format_reopened_darwin_usage

    keep_wal = keep_coding_journal_open_from_config(session._wairu_config_section("protocol"))
    async with AsyncExitStack() as turn_scope:
        turn_scope.enter_context(session.use_recorded_engine("darwin"))
        turn_scope.enter_context(DarwinVerifierReceipts(session.session_id).writer.claim())
        latest = await asyncio.to_thread(latest_interactive_darwin, session.session_id, prefer_pending=True)
        if (latest is None or latest.writer.id != recording.writer.id
                or (reviewed_at is not None and latest.writer.tail != reviewed_at)):
            raise ValueError("The recorded turn changed. Refresh /recovery before continuing.")
        if latest.abandoned:
            raise ValueError("This recorded Darwin turn was abandoned.")
        if latest.completed is None:
            editor = getattr(session._ui, "requires_recorded_darwin", False) is True
            if latest.opening.get("editor_buffer_guard", False) is not editor:
                raise ValueError("Resume this recorded Darwin turn from its original editor or terminal surface.")
            await turn_scope.enter_async_context(latest.writer.journal.retain_wal(enabled=keep_wal))
        response = await _resume_darwin_turn(session, latest, retry_provider_at)
        if latest.completed is not None and not latest.opening.get("editor_buffer_guard"):
            if usage := format_reopened_darwin_usage(latest):
                session._recorded_notice(usage)
        return response


async def _resume_darwin_turn(session, latest, retry_provider_at):
    from wairu.sessions.darwin_response import recover_unpublished_darwin_response
    from wairu.sessions.darwin_terminal_verifier import local_verifier_pending
    from wairu.sessions.darwin_verifier_job import pending_verifier_job, restore_verifier_job

    if latest.pending and latest.opening.get(SHARED_DARWIN_PAUSE) and not latest.paused:
        if receipt := await move_darwin_pause(latest):
            if receipt["state"] == "paused":
                return _paused_reply(latest)
    if retry_provider_at is None and (authorization := latest.pending_shared_provider_retry):
        retry_provider_at = authorization["attempt"]
    if retry_provider_at is not None or latest.completed is None:
        latest.assert_can_resume(retry_provider_at)
    if latest.completed is not None:
        return await _render(session, latest, latest.completed)
    if not latest.paused:
        await restore_verifier_job(latest)
    if latest.opening.get("verify_after_edits"):
        await DarwinEditGate(latest).close_from_pass()
    if (payload := latest.recover_completion()) is not None:
        return await _finish_recovered_darwin(session, latest, payload)
    authority_matches = latest.opening["authority"] == _authority(session)
    if retry_provider_at is None and authority_matches:
        if (extra := latest.synthesis_reply_checkpoint()) is not None:
            await latest.checkpoint(session_id=latest.session_id, extra=extra)
            if (payload := latest.recover_completion()) is not None:
                return await _finish_recovered_darwin(session, latest, payload)
        local_check = local_verifier_pending(latest, allow_paused=True)
        if local_check or latest.response_contract is not None and latest.final_response_snapshot() is not None:
            moderation = session._darwin_recovery_moderation()
            if local_check:
                if latest.paused:
                    await move_darwin_pause(latest, resume=True)
                if (interrupted := await _resume_interactive_terminal_check(session, latest, moderation)) is not None:
                    return interrupted
            payload = latest.recover_completion() or await recover_unpublished_darwin_response(latest, moderation=moderation)
            if payload is not None:
                return await _finish_recovered_darwin(session, latest, payload)
    await recover_retained_parent_usage(latest)
    if session._llmcore is None:
        raise ValueError("The recorded Darwin turn needs its configured provider to resume.")
    saved = FlyDarwinRoute.from_extra(latest.opening)
    if FlyDarwinRoute.from_client(session._llmcore, saved.provider, saved.model) != saved:
        raise ValueError("The recorded Darwin provider configuration changed. Restore the original profile.")
    if not authority_matches:
        raise ValueError("The recorded Darwin persona or tool policy changed. Restore the original profile.")
    if (manager := await session._ensure_repl_darwin_manager()) is None:
        raise ValueError("Could not start the terminal Darwin tool bridge.")
    check = None
    if arguments := latest.opening.get("verifier_arguments"):
        check = DarwinCompletionCheck(arguments, test_policy=latest.verifier_test_policy)
    if check is not None:
        session._bind_darwin_verifier(check, manager)
    if latest.paused:
        await move_darwin_pause(latest, resume=True)
        latest.assert_can_resume(retry_provider_at)
    if pending_verifier_job(latest):
        tool = check.bind_native_shell(session._plugin_registry.get_all_tools())
        await restore_verifier_job(latest, shell=tool.handler.__self__, hooks=session._hook_runner)
        if latest.opening.get("verify_after_edits"):
            await DarwinEditGate(latest).close_from_pass()
        if (payload := latest.recover_completion()) is not None:
            return await _finish_recovered_darwin(session, latest, payload)
    session._recorded_notice(f"Resuming recorded Darwin turn {latest.writer.id}.")
    return await _drive(session, manager, latest, saved, check)


async def _resume_interactive_terminal_check(session, recording, moderation):
    from wairu.plugins.registry import workspace_plugin_config
    from wairu.sessions.darwin_terminal_verifier import resume_local_verifier
    from wairu.sessions.trace_catalog import index_capture

    if started := getattr(session._ui, "darwin_turn_started", None):
        started(recording)
    opening = recording.opening
    monitor = (DarwinPauseMonitor(recording.writer, opening.get("pause_poll_seconds", DEFAULT_DARWIN_PAUSE_POLL_SECONDS))
               if opening.get(SHARED_DARWIN_PAUSE) else None)
    plugins = workspace_plugin_config(session._wairu_config_section("plugins"))
    trace = None
    exit_code = 1
    try:
        trace = await session._open_darwin_trace(turn_id=recording.writer.id)
        if trace is not None:
            await asyncio.to_thread(index_capture, recording.writer, trace.path, trace)
        await resume_local_verifier(
            recording, shell_config=plugins.get("shell"), provider_config=session._config,
            tool_policy=session._wairu_config_section("grimoire").get("tool_policy"), hooks=session._hook_runner,
            make_handler=partial(session._make_repl_darwin_tool_handler, moderation=lambda: moderation), trace=trace,
        )
        if (paused := await _settle_shared_pause(recording, monitor, trace)) is not None:
            exit_code = 130
            return paused
        exit_code = _completion_exit({"required_check": recording.extra.get("check_report")})
    except asyncio.CancelledError:
        if (monitor is not None and monitor.claim_interrupt()) or _claim_operator_interrupt(session):
            exit_code = 130
            if (paused := await _settle_shared_pause(recording, monitor, trace)) is not None:
                return paused
            response, exit_code = await _operator_interrupt(session, recording, trace)
            return response
        raise
    except (ValueError, sqlite3.IntegrityError):
        if (paused := await _settle_shared_pause(recording, monitor, trace)) is not None:
            exit_code = 130
            return paused
        raise
    finally:
        if monitor is not None:
            await monitor.close()
        if trace is not None:
            await trace.aclose(exit_code)
    return None


async def _finish_recovered_darwin(session, recording, payload):
    if recording.paused:
        await move_darwin_pause(recording, resume=True)
    try:
        payload = await recording.complete(payload)
    except sqlite3.IntegrityError as exc:
        if str(exc) != DARWIN_PAUSE_FENCE:
            raise
        await move_darwin_pause(recording)
        return _paused_reply(recording)
    return await _render(session, recording, payload)


async def recover_recorded_darwin_swarm(session, batch, *, expected_turn=None, **options):
    from wairu.sessions.darwin_swarm import recover_darwin_swarm

    with session.use_recorded_engine("darwin"), DarwinVerifierReceipts(session.session_id).writer.claim():
        recording = await asyncio.to_thread(latest_interactive_darwin, session.session_id, prefer_pending=True)
        if recording is None or not recording.pending or session._swarm is None or session._llmcore is None:
            raise ValueError("Reopen the original pending Darwin conversation to recover its Swarm.")
        if expected_turn is not None and recording.writer.id != expected_turn:
            raise ValueError("The pending Darwin turn changed. Use /recovery before retrying the Swarm.")
        if (recording.opening["authority"] != _authority(session)
                or recording.opening.get("swarm_session_id") != session._swarm.dispatcher.session_id):
            raise ValueError("The recorded Darwin Swarm conversation or tool policy changed.")
        route = FlyDarwinRoute.from_extra(recording.opening)
        if FlyDarwinRoute.from_client(session._llmcore, route.provider, route.model) != route:
            raise ValueError("The recorded Darwin route changed. Restore its original profile.")
        return await recover_darwin_swarm(session._swarm, recording, batch, options)


async def _drive(session, manager, recording, route, check) -> str:
    from wairu.repl.session import _UnavailableReply
    from wairu.sessions.darwin_attempts import DARWIN_ATTEMPTS
    from wairu.sessions.darwin_swarm import DarwinSwarm
    from wairu.sessions.trace_catalog import index_capture

    opening = recording.opening
    if started := getattr(session._ui, "darwin_turn_started", None):
        started(recording)
    validate_dialogue(opening.get("prior_dialogue"), opening["context"])
    tools = session._plugin_registry.get_all_tools() if session._plugin_registry is not None else ()
    context = opening["context"]
    participant_scope = opening.get("participant_read_scope")
    participant_tools = participant_scope
    limits = DarwinHeadlessLimits(opening["max_model_attempts"], None)
    attempts = JournalWriter(recording.writer.journal, str(Path.cwd().resolve()), session.session_id, DARWIN_ATTEMPTS)
    session._darwin_usage_turn = session._turn_count
    session._darwin_usage_tally.begin_turn()
    trace = None
    exit_code = 1
    monitor = (DarwinPauseMonitor(recording.writer, opening.get("pause_poll_seconds", DEFAULT_DARWIN_PAUSE_POLL_SECONDS))
               if opening.get(SHARED_DARWIN_PAUSE) else None)

    def claim_interrupt():
        return (monitor is not None and monitor.claim_interrupt()) or _claim_operator_interrupt(session)

    try:
        if advice := opening.get("participant_guidance"):
            from wairu.sessions.participant_guidance import darwin_participant_readers, render_participant_guidance

            registry = getattr(manager, "_tool_manager", None)
            if (not callable(getattr(registry, "restrict_tool_catalog", None))
                    or not getattr(cognitive_cycle_of(manager), "supports_initial_context_in_decisions", False)):
                raise ValueError("The installed llmcore cannot continue the recorded participant review.")
            available = set(darwin_participant_readers(tools, session._darwin_tool_allow(manager))) & set(registry.get_tool_names())
            if missing := set(participant_scope) - available:
                raise ValueError("Restore the recorded Darwin review readers: " + ", ".join(sorted(missing)))
            tools = tuple(tool for tool in tools if tool.name in participant_scope)
            context = "\n\n".join(filter(None, (context, render_participant_guidance(advice))))
        trace = await session._open_darwin_trace(turn_id=recording.writer.id)
        parent_spend = None
        if PARENT_SPEND in opening:
            parent_spend = await asyncio.to_thread(
                DarwinParentSpending, session._llmcore, recording, provider=route.provider, model=route.model,
                stream="repl_stream_decision_bytes" in opening["darwin_config"],
            )
            await parent_spend.bind_schedule()
        council = _live_council(session)
        swarm = getattr(session, "_swarm", None)
        council_scope = opening.get("private_council_scope")
        swarm_scope = opening.get("swarm_scope")
        council_replay = swarm_replay = None
        if (council_scope and not council_scope["automatic"]
                and (council is None or council.recorded_scope() != council_scope)
                and (council_replay := _pending_coordination(recording, "agent_council")) is not None):
            from wairu.repl.council_tool import RecoveredDarwinCouncil

            council = RecoveredDarwinCouncil(session, recording.writer, council_scope)
        if (swarm_scope and swarm is not None and swarm.recorded_scope() != swarm_scope
                and (swarm_replay := _pending_coordination(recording, "agent_swarm")) is not None):
            if opening["swarm_session_id"] != swarm.dispatcher.session_id:
                raise ValueError("The saved Swarm proposal belongs to a different conversation.")
            swarm = await asyncio.to_thread(swarm.copy_for_recorded_scope, swarm_scope)
        council_definition = _register_coordination(
            session, manager, council, council_scope, private_council=council, coordination_replay=council_replay,
        )
        swarm_definition = _register_coordination(
            session, manager, swarm, swarm_scope, swarm=DarwinSwarm(swarm, route), coordination_replay=swarm_replay,
        )
        council_name = council_definition.name if council_definition is not None else None
        swarm_name = swarm_definition.name if swarm_definition is not None else None
        if recording.findings is not None and recording.findings.swarm_only:
            if swarm_definition is None:
                raise ValueError("Restore the original checked Swarm grant to continue this findings turn.")
            tools = (*[tool for tool in tools if tool.name != swarm_name], swarm_definition)
        coordination = {name for name in (council_name, swarm_name) if name is not None}
        admitted_tools = set(coordination)
        from wairu.sessions.process_jobs import PROPOSE_COUNCIL_READS

        if not opening["darwin_config"].get("grouped_council_archive_proposals"):
            tools = tuple(tool for tool in tools if tool.name != PROPOSE_COUNCIL_READS)
        if swarm_result_observation_limit(opening["darwin_config"]):
            archive_tools = await _register_swarm_archive_readers(session, manager, recording, tools)
            registered = {tool.name for tool in tools}
            admitted_tools.update(tool.name for tool in archive_tools)
            tools = (*tools, *(tool for tool in archive_tools if tool.name not in registered))
        from wairu.sessions.darwin_swarm_reports import READ_SWARM_REPORT, DarwinSwarmReports, swarm_report_context_limit

        if swarm_report_context_limit(opening["darwin_config"]):
            if any(tool.name == READ_SWARM_REPORT for tool in tools):
                raise ValueError("A plugin conflicts with the recorded Darwin Swarm report reader.")
            definition = DarwinSwarmReports(recording, can_read=True).definition()
            if name := _register_repl_tool(session, manager, definition):
                admitted_tools.add(name)
                tools = (*tools, definition)
        if opening.get("editor_reader"):
            definition = (
                session._tool_dispatcher.darwin_editor_reader(recording.writer.workspace)
                if session._tool_dispatcher else None
            )
            if definition is None or not (name := _register_repl_tool(session, manager, definition)):
                raise ValueError("Reconnect with ACP file-read capability and the recorded editor tool permissions.")
            admitted_tools.add(name)
            tools = (*tools, definition)
        if opening.get("editor_patch") or recording.repl_grouped_patches:
            editor = bool(opening.get("editor_patch"))
            actual_editor = getattr(session._ui, "requires_recorded_darwin", False) is True
            definition = (
                session._tool_dispatcher.darwin_patch(recording.writer.workspace, editor=editor)
                if session._tool_dispatcher and editor == actual_editor else None
            )
            if definition is None or not (name := _register_repl_tool(session, manager, definition)):
                raise ValueError("Reconnect to this Darwin turn with the original grouped patch permissions and client.")
            admitted_tools.add(name)
            tools = (*tools, definition)
            if participant_scope is not None:
                participant_tools = [*participant_scope, name]
        if lookup := opening.get("dialogue_lookup"):
            from wairu.sessions.dialogue_lookup import DIALOGUE_LOOKUP_TOOL, dialogue_lookup_definition

            if any(tool.name == DIALOGUE_LOOKUP_TOOL for tool in tools):
                raise ValueError("A plugin conflicts with the admitted conversation reader.")

            writer = recording.writer
            dispatcher = session._tool_dispatcher
            allowed = getattr(session._active_persona, "tool_allow", None)
            readers = [(tool, None) for tool in tools if allowed is None or tool.name in allowed]
            definition = dialogue_lookup_definition(
                writer.journal, writer.workspace, writer.parent, before_turn=writer.id,
                client=session._llmcore, admission=lookup,
                allow_file_read=dispatcher.dialogue_file_authority(writer.workspace, readers) if dispatcher else None,
            )
            if name := _register_repl_tool(session, manager, definition):
                admitted_tools.add(name)
        question_tools = []
        question_host = None
        if question_policy := opening.get(DARWIN_QUESTION_POLICY):
            question_host = DarwinQuestions(recording, session._prompt_recorded_question)
            registered_names = {tool.name for tool in tools}
            for definition in question_host.definitions():
                if definition.name in registered_names:
                    raise ValueError("A plugin conflicts with an admitted Darwin question tool.")
                if name := _register_repl_tool(session, manager, definition, operator_interaction=True):
                    question_tools.append(name)
                    admitted_tools.add(name)
                    tools = (*tools, definition)
        handoff = None
        if opening.get("editor_handoff"):
            from wairu.sessions.darwin_editor_handoff import DarwinEditorHandoff

            editor = session._ui
            if not (getattr(editor, "read_buffer", False) and getattr(editor, "requires_editor_edit_handoff", False)):
                raise ValueError("Reconnect to this Darwin turn with editor handoff and ACP file reads.")
            handoff = DarwinEditorHandoff(recording, editor, tools)
        reviewed_coordination = tuple(name for name, reviewed in (
            (council_name, council_name is not None and not council_scope["automatic"]), (swarm_name, True),
        ) if name is not None and reviewed)
        recovered_coordination = tuple(name for name, replay in (
            (council_name, council_replay), (swarm_name, swarm_replay),
        ) if name is not None and replay is not None)
        if trace is not None:
            await asyncio.to_thread(index_capture, recording.writer, trace.path, trace)
        from wairu.sessions.darwin_editor_images import restore_recorded_images

        images = await asyncio.to_thread(restore_recorded_images, recording) if (
            "editor_images" in opening or "terminal_images" in opening
        ) else ()
        with session._provider_attempts.tracking():
            result = await run_headless_darwin_turn(
                llmcore=session._llmcore, session_id=recording.session_id, prompt=opening["prompt"],
                provider=route.provider, model=route.model, tools=tools, initial_context=context,
                effort=opening["effort"], listed_effort=opening["listed_effort"], pin_route=True,
                persona_tool_allow=(participant_tools if participant_tools is not None else
                                    session._darwin_tool_allow(manager, admitted_tools=admitted_tools)),
                required_check=check, limits=limits, trace=trace, recording=recording,
                response_contract=recording.response_contract, moderation=session._moderation_guard,
                inline_images=images,
                claim_interrupt=claim_interrupt,
                parent_spend=parent_spend,
                interactive=DarwinInteractiveHost(
                    manager, session._show_darwin_update, session._darwin_usage_tally,
                    session._provider_attempts.observer, attempts, opening["options"]["native_decision_prompt"],
                    verifier_post_hook=getattr(session._hook_runner, "has_post_tool", False),
                    coordination_tools=reviewed_coordination, recovered_coordination=recovered_coordination,
                    hook_runner=session._hook_runner, editor_handoff=handoff, question_tools=tuple(question_tools),
                    question_feedback=question_host if question_policy and question_policy.get("exact_feedback") else None,
                ),
                **{key: opening["options"][key]
                   for key in ("skip_validation", "max_iterations", "synthesis_on_progress_stall")},
            )
        if (paused := await _settle_shared_pause(recording, monitor, trace)) is not None:
            exit_code = 130
            return paused
        if (result.response or result.structured_output is not None) and (payload := recording.recover_completion()) is not None:
            if (recording.response_contract is not None and payload["termination_reason"] == "verified_edits"
                    and not await DarwinEditGate(recording).close_from_pass()):
                return _UnavailableReply("The verified edit images changed. Inspect the workspace before abandoning the recorded turn.")
            payload = await recording.complete(payload)
            exit_code = _completion_exit(payload)
            return await _render(session, recording, payload)
        reason = result.termination_reason
        if reason == "operator_interrupt":
            response, exit_code = await _operator_interrupt(session, recording, trace)
            return response
        if trace is not None and reason in HOST_STOP_MESSAGES:
            trace.darwin_stop(reason)
        message = HOST_STOP_MESSAGES.get(reason, DARWIN_INTERRUPTED_MESSAGE)
        if result.breaker_reason:
            message += f"\n{BREAKER_LABELS[result.breaker_reason]}."
        if reason in ("approval_changed", "effect_outcome_unknown", "effect_checkpoint_failed", "steering_changed",
                      "provider_resend_changed", "provider_resend_source_changed",
                      "attempt_checkpoint_failed", "awaiting_question", "question_changed",
                      "guarded_parent_changed", "guarded_reply_unconfirmed", "budget_denied",
                      "context_input_limit", "limits_unavailable") and result.error:
            message += f"\n{result.error}"
        if result.provider_failure:
            from wairu.sessions.provider_failure import format_provider_failure

            message += f"\n{format_provider_failure(result.provider_failure)}"
        return _UnavailableReply(f"{message}\nUse /recovery to inspect the recorded turn.")
    except DarwinUnavailable as exc:
        return _UnavailableReply(str(exc))
    except DarwinStop as exc:
        if (paused := await _settle_shared_pause(recording, monitor, trace)) is not None:
            exit_code = 130
            return paused
        message = HOST_STOP_MESSAGES.get(exc.reason, DARWIN_INTERRUPTED_MESSAGE)
        return _UnavailableReply(f"{message}\n{exc.detail}\nUse /recovery to inspect the recorded turn.")
    except sqlite3.IntegrityError as exc:
        if str(exc) == DARWIN_PAUSE_FENCE and (paused := await _settle_shared_pause(recording, monitor, trace)) is not None:
            exit_code = 130
            return paused
        raise
    except asyncio.CancelledError:
        exit_code = 130
        if claim_interrupt():
            if (paused := await _settle_shared_pause(recording, monitor, trace)) is not None:
                return paused
            response, exit_code = await _operator_interrupt(session, recording, trace)
            return response
        raise
    except KeyboardInterrupt:
        exit_code = 130
        raise
    finally:
        if monitor is not None:
            await monitor.close()
        session._darwin_attempts = list(recording.attempts.values())
        if trace is not None:
            await trace.aclose(exit_code)
