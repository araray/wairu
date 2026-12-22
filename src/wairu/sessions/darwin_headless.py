# src/wairu/sessions/darwin_headless.py
"""
Headless single-turn Darwin runner (F4 x F11).

``wairu -p "PROMPT" --engine darwin`` runs ONE turn through llmcore's
cognitive cycle (PERCEIVE → PLAN → THINK → VALIDATE → ACT → OBSERVE →
REFLECT → UPDATE) with no interactive UI, then exits — the Darwin analogue
of the lite :func:`~wairu.cli.commands.print_cmd._run_headless` path.

Every tool call is gated through the SAME boundaries the lite headless path
uses: the declarative approval policy
(:mod:`wairu.sessions.approval_policy`), the SF-1 moderation guard, and the
F3 pre/post-tool hooks.  There is no human, so ``requires_approval`` tools
are decided by the policy (``--permission-mode`` / ``--allowed-tools``),
exactly like the lite path.

The turn returns a :class:`DarwinHeadlessResult` carrying the final answer
plus per-turn diagnostics — iteration count, terminal mode
(``converged`` / ``forced`` / ``interrupted``), and the executed
tool calls — so ``-p --output-format json`` and the Darwin-vs-Lite
benchmark can compare the two engines on equal footing.

Terminal modes (W5 — the historical ``grace`` mode is RETIRED: llmcore's
in-cycle forced finalize + synthesis fallback guarantee an answer on every
forced path, so wairu no longer synthesizes one itself; the mapping lives
in :func:`~wairu.sessions.darwin_stream.terminal_mode_from_termination_reason`):

``converged``
    The cycle converged natively (finish tool / final-answer text / plan
    complete) and set ``EnhancedAgentState.final_answer`` — the SAME field
    ``run()`` returns and the fly path reads.
``forced``
    The cycle forced an answer at the budget edge (forced finalize /
    synthesis fallback / max-iterations synthesis) — an answer exists, it
    just was not a native convergence.
``interrupted``
    The started cycle stopped without an answer. A tool or activity may
    already have run. Only a setup failure permits automatic Lite fallback.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from contextlib import AsyncExitStack, aclosing, nullcontext
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from wairu.sessions.darwin_attempts import native_context_receipts, phase_input_limit
from wairu.sessions.darwin_history import (
    FINALIZE_RETRY_EXCERPT,
    RETRY_HISTORY_EXCERPT,
    darwin_history_limits,
)
from wairu.sessions.darwin_history_retry import DarwinHistoryRetry
from wairu.sessions.darwin_read_observation import READ_POST_HOOK
from wairu.sessions.darwin_verifier_job import VERIFIER_PRE_HOOK

if TYPE_CHECKING:
    from wairu.sessions.darwin_check import DarwinCompletionCheck
    from wairu.sessions.darwin_questions import DarwinQuestions
    from wairu.sessions.darwin_recording import DarwinRecording
    from wairu.sessions.darwin_response import DarwinResponse
    from wairu.sessions.mutation_preview import MutationPreview
    from wairu.sessions.journal import JournalWriter
    from wairu.sessions.trace import TraceRecorder
    from wairu.sessions.usage import UsageTally

logger = logging.getLogger(__name__)


class DarwinUnavailable(RuntimeError):
    """Darwin could not be set up before entering its cycle."""


def headless_iteration_limit(config: dict[str, Any]) -> int:
    try:
        return max(1, int(config.get("headless_max_iterations", config.get("repl_max_iterations", 10))))
    except (TypeError, ValueError):
        return 10


@dataclass(frozen=True)
class DarwinHeadlessLimits:
    max_model_attempts: int | None
    timeout_seconds: float | None

    @classmethod
    def from_config(cls, config: dict[str, Any], *, surface: str = "headless") -> DarwinHeadlessLimits | None:
        attempt_key, timeout_key = f"{surface}_max_model_attempts", f"{surface}_cycle_timeout_seconds"
        attempts = config.get(attempt_key)
        timeout = config.get(timeout_key)
        if attempts is not None and (type(attempts) is not int or attempts <= 0):
            raise ValueError(f"[wairu.darwin].{attempt_key} must be a positive integer.")
        if timeout is not None and (
            type(timeout) not in (int, float) or not 0 < timeout < math.inf
        ):
            raise ValueError(f"[wairu.darwin].{timeout_key} must be a finite positive number.")
        return cls(attempts, timeout) if attempts is not None or timeout is not None else None


@dataclass
class DarwinHeadlessResult:
    """Outcome of one headless Darwin turn.

    Attributes:
        response: The final answer text, empty for an interrupted turn.
        iterations: Highest Darwin iteration number observed in the stream.
        terminal_mode: ``converged`` | ``forced`` | ``interrupted``.
        termination_reason: llmcore's raw ``termination_reason`` for WHY the
            cycle stopped (``finish_tool``, ``forced_finalize``,
            ``max_iterations``, ...) — the un-mapped signal behind
            ``terminal_mode``; ``None`` on old llmcore builds.
        tool_calls: ``[{"name", "approved", "ok"}]`` for each tool the cycle
            invoked through the bridged handler (same shape the lite path's
            ``_summarize_tool_calls`` emits).
        error: The final stream error string, if any.
    """

    response: str
    iterations: int
    terminal_mode: str
    termination_reason: Optional[str] = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    usage: dict[str, int | float | None] = field(default_factory=dict)
    provider_failure: dict[str, Any] | None = None
    required_check: dict[str, Any] | None = None
    breaker_reason: str | None = None
    structured_output: dict[str, Any] | None = None


@dataclass(frozen=True)
class DarwinInteractiveHost:
    """An existing terminal tool bridge and providers for a recorded segment."""

    manager: Any
    show_update: Callable[[dict], None]
    tally: UsageTally
    observer_factory: Callable[..., Any]
    attempt_writer: JournalWriter
    native_decision_prompt: bool
    verifier_post_hook: bool = False
    coordination_tools: tuple[str, ...] = ()
    recovered_coordination: tuple[str, ...] = ()
    hook_runner: Any = None
    editor_handoff: Any = None
    question_tools: tuple[str, ...] = ()
    question_feedback: DarwinQuestions | None = None


async def run_headless_darwin_turn(
    *,
    llmcore: Any,
    session_id: str,
    prompt: str,
    provider: Optional[str],
    model: Optional[str],
    tools: Sequence[Any],
    approval_callback: Any = None,
    hooks: Optional[Any] = None,
    moderation: Optional[Any] = None,
    skip_validation: bool = True,
    max_iterations: int = 10,
    rune_catalog: Optional[Any] = None,
    persona_tool_allow: Optional[list[str]] = None,
    on_tool_outcome: Callable[[dict[str, Any]], None] | None = None,
    on_question: Callable[..., None] | None = None,
    effort: str | None = None,
    listed_effort: bool = False,
    pin_route: bool = False,
    limits: DarwinHeadlessLimits | None = None,
    claim_interrupt: Callable[[], bool] | None = None,
    trace: TraceRecorder | None = None,
    initial_context: str = "",
    inline_images: Sequence[dict[str, Any]] = (),
    required_check: DarwinCompletionCheck | None = None,
    recording: DarwinRecording | None = None,
    tool_argument_feedback: bool = True,
    synthesis_on_progress_stall: bool = True,
    reflect_initial_context: bool | None = None,
    native_decision_prompt: bool | None = None,
    markdown_plan_steps: bool = False,
    plan_action_budget: bool = False,
    plan_tool_guidance: bool = False,
    plan_repair_evidence: bool = False,
    single_native_proposal: bool = False,
    interactive: DarwinInteractiveHost | None = None,
    response_contract: DarwinResponse | None = None,
    response_snapshot_limits: dict | None = None,
    on_response_repair: Callable[..., None] | None = None,
    swarm=None,
    swarm_retry: tuple[str, dict] | None = None,
    private_council=None,
    parent_spend=None,
    max_phase_input_tokens: int = 0,
    history_limits: dict[str, int] | None = None,
) -> DarwinHeadlessResult:
    """Run one Darwin cognitive-cycle turn headlessly.

    Args:
        llmcore: A ready ``LLMCore`` instance (providers configured).
        session_id: llmcore session id for this turn's episodic memory.
        prompt: The user request (becomes the cycle's goal).
        provider: Optional provider override for the turn.
        model: Optional model override for the turn.
        tools: Wairu plugin tool definitions to bridge into the cycle's
            ToolManager.
        approval_callback: The async
            :data:`~wairu.sessions.tool_dispatch.ApprovalCallback` from
            :func:`wairu.sessions.approval_policy.build_approval_callback` —
            decides ``requires_approval`` tools with no human present.
        hooks: Optional F3 hook runner (pre/post-tool); ``None`` disables.
        moderation: Optional SF-1 moderation guard; ``None`` disables.
        skip_validation: Bypass llmcore's internal VALIDATE phase (default
            True — wairu already gates every tool at the bridged handler).
        max_iterations: Darwin iteration budget for this turn.
        rune_catalog: Optional W3
            :class:`~wairu.plugins.rune_catalog.RuneCatalog` — stamps the
            rune-carried policy onto the definitions before bridging.
        persona_tool_allow: The configured ``[wairu.persona]`` default's
            tool allowlist (W4 — headless GAINS the persona enforcement the
            other surfaces already had); ``None`` = no restriction.
        on_tool_outcome: Optional observer for completed public tool records.
        effort: Optional validated reasoning effort for the selected route.
        listed_effort: Use the provider's catalog-specific effort parameter.
        pin_route: Require the selected provider and model even with default effort.
        limits: Optional host limits on the cycle duration and actual model attempts.
        claim_interrupt: Identify and consume the CLI's SIGINT cancellation.
        trace: Optional semantic recorder for provider and tool observations.
        initial_context: Captured workspace guidance carried separately from the goal.
        reflect_initial_context: Include the admitted context in unrecorded reflection requests.
        native_decision_prompt: Select the prompt for schema-bearing decisions in an unrecorded run.
        markdown_plan_steps: Retain a numbered Markdown plan in an unrecorded run.
        plan_action_budget: Include the remaining action allowance in PLAN for an unrecorded run.
        plan_tool_guidance: Describe admitted grouped tools in PLAN for an unrecorded run.
        plan_repair_evidence: Give later PLAN phases bounded execution evidence for an unrecorded run.
        single_native_proposal: Ask supporting providers for one native proposal per unrecorded decision.
        inline_images: Required local image snapshots on the selected direct vision route.
        required_check: An exact native verifier to run before publishing a final answer.

    Returns:
        A :class:`DarwinHeadlessResult`.

    Raises:
        DarwinUnavailable: When setup fails before cycle entry.
    """
    from wairu.sessions.darwin_stream import (
        HEADLESS_NATIVE_PROMPT,
        DarwinStop,
        DarwinUsage,
        build_darwin_tool_handler,
        cognitive_cycle_of,
        darwin_model_calls_metered,
        keep_wairu_tool_catalog,
        record_darwin_usage,
        register_plugin_tools,
        stream_cognitive_updates,
        streaming_available,
        supports_native_decision_stream,
        terminal_mode_from_termination_reason,
    )

    if inline_images:
        from wairu.sessions.handoff_images import require_vision_model, validate_draft_images

        provider = provider or llmcore.config.get("llmcore.default_provider")
        if not provider:
            raise DarwinUnavailable("Select a direct vision provider for the image")
        try:
            model = require_vision_model(llmcore, provider, model)
            if any(set(image) != {"data", "media_type"} for image in inline_images):
                raise ValueError("Darwin requires self-contained local image data")
            validate_draft_images(inline_images)
        except ValueError as exc:
            raise DarwinUnavailable(str(exc)) from exc
        pin_route = True

    if interactive is None:
        factory = getattr(llmcore, "create_enhanced_agent_manager", None)
        if factory is None:
            raise DarwinUnavailable("LLMCore does not expose create_enhanced_agent_manager()")
        try:
            manager = factory()
            if asyncio.iscoroutine(manager):
                manager = await manager
            model_calls_wrapped = keep_wairu_tool_catalog(manager)
        except Exception as e:
            raise DarwinUnavailable("Could not initialize Darwin's agent manager") from e
    else:
        manager = interactive.manager
        model_calls_wrapped = darwin_model_calls_metered(manager)
    if not streaming_available(manager):
        raise DarwinUnavailable("llmcore cognitive-cycle streaming surface unavailable")
    cycle = cognitive_cycle_of(manager)
    if interactive is not None:
        native_decision_prompt = interactive.native_decision_prompt
    else:
        if recording is not None:
            native_decision_prompt = recording.opening["darwin_config"].get(HEADLESS_NATIVE_PROMPT)
        if native_decision_prompt is not None:
            inventory = getattr(getattr(cycle, "agents_config", None), "tool_inventory", None)
            if type(getattr(inventory, "native_decision_prompt", None)) is not bool:
                raise DarwinUnavailable("The installed llmcore cannot honor the admitted Darwin decision prompt.")
    from wairu.sessions.darwin_stream import reflection_context_enabled

    supports_reflection_context = getattr(cycle, "supports_initial_context_in_reflection", False) is True
    if recording is not None:
        reflect_initial_context = recording.opening["darwin_config"].get("reflect_initial_context", False)
        history_limits = darwin_history_limits(recording.opening["darwin_config"])
    try:
        reflect_context = reflection_context_enabled(
            {"reflect_initial_context": reflect_initial_context} if reflect_initial_context is not None else {},
            supported=supports_reflection_context,
        )
    except ValueError as exc:
        raise DarwinUnavailable(str(exc)) from exc
    if response_contract is not None:
        initial_context = "\n\n".join(filter(None, (initial_context, response_contract.instruction)))
    if ((initial_context or required_check is not None)
            and getattr(cognitive_cycle_of(manager), "supports_initial_context_in_decisions", False) is not True):
        raise DarwinUnavailable("The installed llmcore cannot carry workspace instructions into Darwin decisions")
    if (limits or recording is not None or response_contract is not None) and not model_calls_wrapped:
        raise DarwinUnavailable("llmcore cognitive-cycle model admission unavailable")
    if inline_images and not model_calls_wrapped:
        raise DarwinUnavailable("llmcore cognitive-cycle image admission unavailable")
    if required_check is not None:
        if not model_calls_wrapped:
            raise DarwinUnavailable("The required check needs the local native shell")
        try:
            required_check.bind_native_shell(tools)
        except ValueError as exc:
            raise DarwinUnavailable(str(exc)) from exc
        if recording is None or not recording.opening.get("verify_after_edits"):
            initial_context = "\n\n".join(filter(None, (initial_context, required_check.guidance())))

    from wairu.plugins.council_consult import COUNCIL_CONSULT_TOOL

    coordination_tools = tuple(name for name, source in (
        ("agent_swarm", swarm), (COUNCIL_CONSULT_TOOL, private_council),
    ) if source is not None)
    effects = attempts = approvals = act_resume = decision_resume = observe_resume = edit_gate = steering = None
    read_observation = None
    question_feedback = interactive.question_feedback if interactive is not None else None
    headless_question_tools = ()
    source_history = swarm_reports = None
    correct_read_prefixes = False
    correct_edit_prefixes = False
    policy_shell_review = False
    policy_file_review = False
    recovered_read_iteration = None
    native_decision_stream_bytes = None
    earlier = recording.extra if recording is not None else {}
    synthesis_reason, synthesis_reply = recording.resume_synthesis() if recording is not None else (None, None)
    findings = recording.findings if recording is not None else None
    if findings is not None:
        from wairu.sessions.turn_findings import required_findings_prompt

        initial_context = "\n\n".join(filter(None, (initial_context, required_findings_prompt(findings.manifest))))
        if findings.from_swarm:
            lead_instruction = ("\n\nWhen delegating these findings through agent_swarm, include the needed paths and "
                                "line ranges in member_required_reads. ")
            if not findings.from_nested_swarm or (recording.opening.get("swarm_scope") or {}).get("require_reads"):
                initial_context += lead_instruction
            if findings.from_nested_swarm:
                initial_context += (
                    "\n\nFor nested findings, give leads the needed paths and line ranges. Tell them to call delegate_review "
                    "with member_required_reads and member_required_findings. A nested child must return a verified "
                    "quotation for a source line to reach the final findings. "
                )
            initial_context += (
                "Cite exact lines from required_findings_swarm_source_excerpts by range "
                "and line, as you would cite a numbered read. Once those lines cover the checks, report the findings."
            )
        if findings.synthesize_when_covered:
            initial_context += "\nOnce all required lines fit in context, the next decision is a tool-free synthesis."
        if findings.target_swarm_followups:
            initial_context += (
                "\nAfter a batch settles, use required_findings_swarm_gaps to assign fresh reviewers only the "
                "uncovered source intervals. Keep the verified lines already supplied by earlier workers."
            )
            if findings.target_nested_gaps:
                initial_context += (" Every follow-up agent_swarm call must supply nested_read_targets from those gaps. "
                                    "Pass each assigned target to a lead for checked child delegation.")
    saved_verifier_guard = earlier.get(VERIFIER_PRE_HOOK)
    executed: list[dict[str, Any]] = list(earlier.get("tool_calls", ()))
    if recording is not None:
        from wairu.sessions.batch_patch import PATCH_FILES, bound_patch
        from wairu.sessions.darwin_effects import (
            DUE_LOCAL_POST_HOOK,
            FILE_OBSERVATION,
            OBSERVATION_KEYS,
            DarwinEffectCheckpoint,
        )
        from wairu.sessions.darwin_read_observation import (
            READ_OBSERVATION,
            SOURCE_READERS,
            WORKSPACE_SEARCH_READERS,
            DarwinReadObservation,
            check_read_decision_policy,
            is_observation_reader,
            observe_workspace_searches,
            read_observation_limit,
            read_post_hook_scope,
            swarm_result_observation_limit,
        )
        from wairu.sessions.darwin_recording import (
            DARWIN_COORDINATION_OBSERVATION_VERSION,
            headless_stream_decision_limit,
            snapshot_limits,
        )
        from wairu.sessions.darwin_questions import DARWIN_QUESTION_POLICY, DarwinQuestions
        from wairu.sessions.darwin_stream import darwin_tool_metadata
        from wairu.sessions.darwin_source_guidance import workspace_read_resolver
        from wairu.sessions.darwin_swarm_reports import (
            READ_SWARM_REPORT,
            SWARM_COVERAGE_LIMIT,
            SWARM_REPORT_CARRY,
            DarwinSwarmReports,
            swarm_report_context_limit,
        )
        from wairu.sessions.journal import contract_digest
        from wairu.sessions.tool_dispatch import tool_argument_schema
        from wairu.sessions.worktree_verifiers import DEFAULT_DIAGNOSTIC_CONTEXT_LINES

        darwin_config = recording.opening["darwin_config"]
        if interactive is None and recording.opening.get(DARWIN_QUESTION_POLICY):
            question_feedback = DarwinQuestions(recording, on_question=on_question)
            definitions = question_feedback.definitions()
            headless_question_tools = tuple(tool.name for tool in definitions)
            if any(tool.name in headless_question_tools for tool in tools):
                raise ValueError("A plugin conflicts with an admitted Darwin question tool.")
            tools = (*tools, *definitions)
        scope = ["agent_swarm"] if findings is not None and findings.swarm_only else recording.opening.get("headless_tool_scope")
        if scope:
            available = {tool.name for tool in tools if persona_tool_allow is None or tool.name in persona_tool_allow}
            if unavailable := set(scope) - available:
                raise ValueError("Darwin tool scope names unavailable tools: " + ", ".join(sorted(unavailable)))
            tools = tuple(tool for tool in tools if tool.name in scope)
            persona_tool_allow = scope
        if interactive is None and (limit := headless_stream_decision_limit(darwin_config)):
            if not supports_native_decision_stream(llmcore, llmcore.get_provider(provider), model):
                raise DarwinUnavailable("The saved headless Darwin route needs verifiable native streams.")
            native_decision_stream_bytes = limit
        policy_shell_review = interactive is None and darwin_config.get("headless_observe_shell_results") is True
        policy_file_review = interactive is None and darwin_config.get("headless_observe_file_edits") is True
        policy_effect_review = policy_shell_review or policy_file_review or bool(coordination_tools)
        correct_edit_prefixes = interactive is not None and darwin_config.get("repl_correct_edit_prefixes") is True
        observe_file_edits = policy_file_review or (interactive is not None and darwin_config.get("repl_observe_file_edits") is True)
        read_observation_bytes = read_observation_limit(darwin_config, headless=interactive is None)
        swarm_result_bytes = swarm_result_observation_limit(darwin_config) if interactive is not None else 0
        report_context_bytes = swarm_report_context_limit(darwin_config)
        shared_review_bytes = darwin_config.get("repl_shared_approval_bytes") if interactive is not None else None
        record_due_local_hooks = (interactive is not None or policy_effect_review) and (
            recording.opening.get("local_hook_recovery") is True
        )
        runtime = contract_digest({"agents": llmcore.config.get("agents", {}), "tools": [
            {"name": tool.name, "schema": tool_argument_schema(tool), "authority": darwin_tool_metadata(tool),
             "idempotent": tool.idempotent}
            for tool in tools
        ], **({"edit_path_correction": 1} if correct_edit_prefixes else {}),
           **({"edit_observation": 1} if observe_file_edits else {}),
           **({"read_observation_bytes": read_observation_bytes} if read_observation_bytes else {}),
           **({"swarm_result_observation_bytes": swarm_result_bytes} if swarm_result_bytes else {}),
           **({"swarm_report_context_bytes": report_context_bytes} if report_context_bytes else {}),
           **({SWARM_REPORT_CARRY: darwin_config[SWARM_REPORT_CARRY]} if SWARM_REPORT_CARRY in darwin_config else {}),
           **({SWARM_COVERAGE_LIMIT: darwin_config[SWARM_COVERAGE_LIMIT]} if SWARM_COVERAGE_LIMIT in darwin_config else {}),
           **({"retire_stale_tool_sources": True} if darwin_config.get("retire_stale_tool_sources") is True else {}),
           **({"retire_whole_file_sources": True} if darwin_config.get("retire_whole_file_sources") is True else {}),
           **({"live_source_limits": darwin_config["live_source_limits"]} if "live_source_limits" in darwin_config else {}),
           **({"reflect_initial_context": True} if reflect_context else {}),
           **({"policy_shell_observation": 1} if policy_shell_review else {}),
           **({"swarm_scope": recording.opening["swarm_scope"]} if swarm is not None else {}),
           **({"private_council_scope": recording.opening["private_council_scope"]} if private_council is not None else {}),
           **({"local_hook_recovery": 1} if record_due_local_hooks else {}),
           **({"shared_darwin_reviews": 1} if shared_review_bytes is not None else {})})
        if earlier.get("runtime", runtime) != runtime:
            raise ValueError("The recorded Darwin tool catalog or engine configuration changed.")
        checkpoint_limits = snapshot_limits(darwin_config)
        cycle = cognitive_cycle_of(manager)
        if report_context_bytes:
            if not callable(getattr(cycle, "with_history_summary_projection", None)):
                raise DarwinUnavailable("The recorded Swarm reports require llmcore Darwin history projection.")
            can_read = any(tool.name == READ_SWARM_REPORT for tool in tools) and (
                persona_tool_allow is None or READ_SWARM_REPORT in persona_tool_allow
            )
            swarm_reports = DarwinSwarmReports(recording, can_read=can_read)
        observes_searches = observe_workspace_searches(darwin_config)
        retains_read_decisions = check_read_decision_policy(darwin_config, cycle, headless=interactive is None)
        admitted_hooks = interactive.hook_runner if interactive is not None else hooks
        if retains_read_decisions and darwin_config.get("read_post_hook_scope") != read_post_hook_scope(admitted_hooks):
            raise ValueError("The recorded Darwin read decision requires its original post-tool hook policy.")
        if darwin_config.get("retire_stale_tool_sources") is True:
            from wairu.sessions.darwin_source_history import DarwinSourceHistory

            if not callable(getattr(cycle, "with_history_summary_projection", None)):
                raise DarwinUnavailable("The installed llmcore cannot project this recorded Darwin source history.")
            if (darwin_config.get("live_source_limits") and getattr(cycle, "supports_prompt_source_checks", False) is not True):
                raise DarwinUnavailable("The installed llmcore cannot recheck this recorded Darwin source history.")
            live_readers = ()
            if not any(getattr(admitted_hooks, field, False) for field in ("has_pre_tool", "has_post_tool")):
                live_readers = (tool for tool in tools if persona_tool_allow is None or tool.name in persona_tool_allow)
            source_history = DarwinSourceHistory(recording, tools, checkpoint_limits["max_iterations"], live_readers=live_readers)
        read_tools = ()
        if retains_read_decisions:
            names = SOURCE_READERS | ({"read_file"} if source_history is not None and source_history.plain_enabled else set())
            if observes_searches:
                names |= WORKSPACE_SEARCH_READERS
            read_tools = tuple(tool.name for tool in tools if (
                tool.name in names and workspace_read_resolver(tool) is not None
                and (persona_tool_allow is None or tool.name in persona_tool_allow)
            ))
        supports_observe_resume = (interactive is not None or policy_effect_review or read_observation_bytes > 0) and getattr(
            cycle, "supports_observe_resume", False,
        ) is True
        if read_observation_bytes or swarm_result_bytes or earlier.get(READ_OBSERVATION) is not None:
            if not ((read_observation_bytes or swarm_result_bytes) and supports_observe_resume):
                raise DarwinUnavailable("The installed llmcore cannot observe the saved Darwin read.")
            from wairu.sessions.saved_commands import approval_evidence_allowed

            read_observation = DarwinReadObservation(
                recording, read_observation_bytes, checkpoint_limits, partial(approval_evidence_allowed, llmcore),
                workspace_searches=observes_searches, swarm_result_bytes=swarm_result_bytes,
            )
        observe_shell_results = supports_observe_resume and (interactive is not None or policy_shell_review)
        if earlier.get("pending_shell_observation") and not observe_shell_results:
            raise DarwinUnavailable("The installed llmcore cannot observe the saved Darwin result.")
        handoff = interactive.editor_handoff if interactive is not None else None
        if bool(handoff) != bool(recording.opening.get("editor_handoff")) or (handoff and not supports_observe_resume):
            raise DarwinUnavailable("The recorded editor handoff needs its ACP session and Darwin observation support.")
        if (observe_file_edits or (earlier.get(FILE_OBSERVATION) and not handoff)) and not (
            observe_file_edits and supports_observe_resume
            and getattr(cycle, "supports_native_decision_resume", False) is True
            and getattr(cycle, "supports_act_resume", False) is True
        ):
            raise DarwinUnavailable("The installed llmcore cannot observe the saved Darwin file edit.")
        if sum(earlier.get(key) is not None for key in OBSERVATION_KEYS) > 1:
            raise ValueError("Conflicting saved Darwin observation boundaries.")
        binds_coordination_at_dispatch = recording.binds_coordination_at_dispatch
        observes_coordination = binds_coordination_at_dispatch or recording.base_version == DARWIN_COORDINATION_OBSERVATION_VERSION
        if ((observes_coordination or earlier.get("pending_coordination_observation"))
                and getattr(cycle, "supports_unregistered_observe_resume", False) is not True):
            raise DarwinUnavailable("The installed llmcore cannot observe saved Darwin coordination results.")
        safe_shell_command = safe_shell_text = safe_hook_evidence = compiler_resolver = None
        if interactive is not None or policy_effect_review:
            from wairu.sessions.saved_commands import (
                approval_evidence_allowed,
                shell_command_evidence_allowed,
                shell_evidence_allowed,
            )

            safe_shell_command = partial(shell_command_evidence_allowed, llmcore)
            safe_shell_text = partial(shell_evidence_allowed, llmcore)
            safe_hook_evidence = partial(approval_evidence_allowed, llmcore)
        if interactive is not None:
            from wairu.sessions.darwin_source_guidance import workspace_read_resolver

            correct_read_prefixes = darwin_config.get("repl_correct_read_prefixes") is True
            if (darwin_config.get("repl_diagnostic_read_hints") is True
                    and (persona_tool_allow is None or "read_file_lines" in persona_tool_allow)):
                reader = next((tool for tool in tools if tool.name == "read_file_lines"), None)
                if reader is not None:
                    compiler_resolver = workspace_read_resolver(reader)
        grouped_patch = None
        editor_group = recording.opening.get("editor_patch")
        if editor_group or recording.workspace_grouped_patches:
            grouped_patch = next((bound_patch(tool) for tool in tools if tool.name == PATCH_FILES), None)
            if grouped_patch is not None and (not grouped_patch.workspace_only or not supports_observe_resume
                    or (persona_tool_allow is not None and PATCH_FILES not in persona_tool_allow)):
                raise DarwinUnavailable("The recorded Darwin grouped patch requires its original workspace tool.")
            if (editor_group or recording.repl_grouped_patches) and grouped_patch is None:
                raise DarwinUnavailable("The recorded Darwin grouped patch requires its original editor tool.")
        effects = DarwinEffectCheckpoint(
            recording, Path(recording.writer.workspace), session_id,
            turn_id=recording.writer.id,
            record_tool_hooks=interactive is not None or record_due_local_hooks or read_observation_bytes > 0,
            record_due_local_hooks=record_due_local_hooks,
            safe_shell_text=safe_shell_text, safe_hook_evidence=safe_hook_evidence,
            shell_feedback_chars=checkpoint_limits["max_observation_chars"],
            observe_shell_results=observe_shell_results,
            observe_file_edits=observe_file_edits,
            observe_coordination_results=observes_coordination,
            bind_coordination_at_dispatch=binds_coordination_at_dispatch,
            compiler_resolver=compiler_resolver,
            diagnostic_context_lines=darwin_config.get("repl_diagnostic_context_lines", DEFAULT_DIAGNOSTIC_CONTEXT_LINES),
            diagnostic_prefix_bytes=darwin_config.get("repl_diagnostic_prefix_bytes", 0),
            grouped_patch=grouped_patch,
            editor_handoff=handoff,
            swarm_sessions=partial(nullcontext, llmcore),
        )
        if interactive is not None:
            supports_act_resume = getattr(cycle, "supports_act_resume", False) is True
            supports_decision_resume = getattr(cycle, "supports_native_decision_resume", False) is True
            if (native_decision_stream_bytes := darwin_config.get("repl_stream_decision_bytes")) is not None:
                if type(native_decision_stream_bytes) is not int or native_decision_stream_bytes < 1:
                    raise ValueError("The recorded Darwin stream byte limit is invalid.")
                if not (supports_act_resume and supports_decision_resume
                        and supports_native_decision_stream(llmcore, llmcore.get_provider(provider), model)):
                    raise DarwinUnavailable("The saved Darwin route needs native stream verification and decision recovery.")
            if (earlier.get("pending_approval") or binds_coordination_at_dispatch) and not supports_act_resume:
                raise DarwinUnavailable("The installed llmcore cannot reopen the saved native proposal.")
            if (interactive.coordination_tools or interactive.question_tools) and not (supports_act_resume and supports_decision_resume):
                raise DarwinUnavailable("The installed llmcore cannot record and reopen these native proposals.")
            if earlier.get("pending_native_decision") and not (supports_act_resume and supports_decision_resume):
                raise DarwinUnavailable("The installed llmcore cannot reopen the saved Darwin decision.")
            if supports_act_resume:
                from wairu.sessions.darwin_approval import DarwinApprovalRecorder, recorded_local_shell
                from wairu.sessions.saved_commands import approval_evidence_allowed

                native_tools = ()
                if supports_decision_resume:
                    from wairu.sessions.coding_receipts import local_edit

                    native_tools = tuple(tool.name for tool in tools if (
                        local_edit(tool) and darwin_tool_metadata(tool)["requires_approval"]
                        or grouped_patch is not None and tool.name == PATCH_FILES and bound_patch(tool) is grouped_patch
                    ))
                shell = next((tool for tool in tools if recorded_local_shell(tool)), None) if supports_decision_resume else None
                approvals = DarwinApprovalRecorder(
                    recording, checkpoint_limits, native_tools=native_tools, question_tools=interactive.question_tools,
                    shell=shell, safe_shell_command=safe_shell_command, shared_review_bytes=shared_review_bytes,
                    coordination_tools=interactive.coordination_tools,
                    recovered_coordination=interactive.recovered_coordination,
                    safe_approval_evidence=partial(approval_evidence_allowed, llmcore),
                    read_tools=read_tools,
                )
                act_resume = approvals.saved_action()
                decision_resume = approvals.saved_decision()
        elif policy_effect_review or retains_read_decisions or headless_question_tools:
            from wairu.sessions.coding_receipts import local_edit
            from wairu.sessions.darwin_approval import DarwinApprovalRecorder, recorded_local_shell
            from wairu.sessions.saved_commands import approval_evidence_allowed

            if (((policy_effect_review or retains_read_decisions) and not supports_observe_resume)
                    or getattr(cycle, "supports_act_resume", False) is not True
                    or getattr(cycle, "supports_native_decision_resume", False) is not True):
                raise DarwinUnavailable("The saved headless tool recovery policy requires a supporting Darwin runtime.")
            if policy_effect_review and not record_due_local_hooks and (
                getattr(hooks, "has_pre_tool", False) or getattr(hooks, "has_post_tool", False)
            ):
                raise DarwinUnavailable("The saved headless tool recovery policy requires a hook-free profile.")
            shell = next((tool for tool in tools if recorded_local_shell(tool)), None) if policy_shell_review else None
            native_edits = tuple(tool.name for tool in tools if tool.requires_approval and not tool.idempotent and (
                local_edit(tool) or (grouped_patch is not None and tool.name == PATCH_FILES and bound_patch(tool) is grouped_patch)
            ))
            approvals = DarwinApprovalRecorder(
                recording, checkpoint_limits, shell=shell, safe_shell_command=safe_shell_command,
                native_tools=native_edits if policy_file_review else (),
                native_tool_evidence=safe_hook_evidence if policy_file_review else None,
                question_tools=headless_question_tools,
                coordination_tools=coordination_tools,
                safe_approval_evidence=safe_hook_evidence or partial(approval_evidence_allowed, llmcore),
                read_tools=read_tools,
            )
            act_resume = approvals.saved_action()
            decision_resume = approvals.saved_decision()
        if "runtime" not in earlier:
            await recording.checkpoint(session_id=session_id, extra={"runtime": runtime})
        if swarm_retry is not None:
            from wairu.sessions.darwin_swarm import recover_darwin_swarm

            saved_deadline = recording.opening.get("deadline")
            remaining = max(0, saved_deadline - time.time()) if saved_deadline is not None else None
            if remaining == 0:
                raise ValueError("The recorded Darwin turn reached its deadline.")
            try:
                async with asyncio.timeout(remaining):
                    result = await recover_darwin_swarm(swarm.source, recording, *swarm_retry)
            except TimeoutError as exc:
                raise ValueError("The recorded Darwin turn reached its deadline during Swarm recovery.") from exc
            if "batch_id" not in result:
                raise ValueError(result.get("error", "The recorded Darwin Swarm could not recover."))
        if "darwin_effect" in earlier:
            recovered = await effects.restore(earlier)
            initial_context = "\n\n".join(filter(None, (initial_context, recovered)))
            if (policy_file_review or recording.repl_grouped_patches) and recording.extra.get(DUE_LOCAL_POST_HOOK):
                recording.check_resume_boundary()
        if guidance := recording.skipped_hook_guidance():
            initial_context = "\n\n".join(filter(None, (initial_context, guidance)))
        observe_resume = effects.saved_file_observation(earlier) or effects.saved_shell_observation(earlier)
        if (saved_read := earlier.get(READ_OBSERVATION)) is not None:
            eligible_readers = {
                tool.name for tool in tools if is_observation_reader(
                    tool, workspace_searches=observes_searches, swarm_results=bool(swarm_result_bytes),
                )
                and (persona_tool_allow is None or tool.name in persona_tool_allow)
            }
            if source_history is not None and source_history.plain_enabled and (
                persona_tool_allow is None or "read_file" in persona_tool_allow
            ):
                eligible_readers.add("read_file")
            observe_resume = read_observation.load(saved_read, eligible_readers)
            if source_history is not None and "plain" in saved_read:
                source_history.restore_plain(saved_read["plain"])
            recovered_read_iteration = observe_resume.iteration
            if interactive is None and not any(call.get("observation") == saved_read["digest"] for call in executed):
                executed.append({"name": observe_resume.action.name, "approved": True, "ok": True,
                                 "observation": saved_read["digest"], "recovered": True})
        if observe_resume is not None and (act_resume is not None or decision_resume is not None):
            raise ValueError("Conflicting saved Darwin continuation boundaries.")
        attempts = recording.model_attempts()
        from wairu.sessions.darwin_retry import SHARED_PROVIDER_RETRY

        if (recording.opening.get("darwin_steering") == 1 or recording.opening.get(SHARED_PROVIDER_RETRY)
                or recording.pins_headless_stream_requests or recording.pins_plan_and_decision_requests):
            from wairu.sessions.darwin_steering import DarwinSteering
            from wairu.sessions.saved_commands import approval_evidence_allowed

            steering = DarwinSteering(recording, source_history=source_history, allow_request_evidence=(
                partial(approval_evidence_allowed, llmcore)
                if recording.pins_headless_stream_requests or recording.pins_plan_and_decision_requests else None
            ))
        if recording.retry_provider_at is not None:
            await recording.checkpoint(session_id=session_id, extra={"authorized_provider_retry": recording.retry_provider_at})
        if required_check is not None:
            required_check.report.update(earlier.get("check_report", {}))
        if recording.opening.get("verify_after_edits"):
            from wairu.sessions.darwin_edit_gate import DarwinEditGate

            if required_check is None:
                raise DarwinUnavailable("Verified edits require the recorded Darwin verifier.")
            edit_gate = DarwinEditGate(recording)
            initial_context = "\n\n".join(filter(None, (initial_context, edit_gate.guidance())))
    decision_context = initial_context
    focused_candidate = None
    if recording is not None and required_check is not None:
        initial_context = "\n\n".join(filter(None, (initial_context, earlier.get("check_feedback"))))

    def publish(outcome):
        executed.append(outcome)
        if on_tool_outcome is not None:
            on_tool_outcome(outcome)

    finding_excerpts = {}
    finding_excerpt_iteration = None

    async def prepare_history(agent_state, iterations):
        nonlocal finding_excerpts, finding_excerpt_iteration

        if source_history is not None and source_history.checks_live_sources:
            await source_history.prepare(agent_state, iterations)
        if swarm_reports is not None:
            await swarm_reports.prepare(agent_state, iterations)
        if findings is not None:
            if findings.from_swarm:
                finding_excerpts = await asyncio.to_thread(findings.prepare_history, bool(iterations))
            else:
                finding_excerpts = findings.prepare_history(bool(iterations))
            finding_excerpt_iteration = iterations[-1] if iterations else None

    def project_history(summary, bound):
        if source_history is not None:
            summary = source_history.project(summary, bound)
        if finding_excerpts and summary["iteration_number"] == finding_excerpt_iteration:
            summary = {**summary, **finding_excerpts}
        return swarm_reports.project(summary, bound) if swarm_reports is not None else summary

    async def iteration_tool_scope():
        if focused_candidate is not None and repair_tools:
            return repair_tools
        if findings is not None and findings.synthesize_when_covered:
            pending = recording.extra
            if not (pending.get("pending_approval") or pending.get("pending_native_decision")):
                if await asyncio.to_thread(findings.can_synthesize_from_swarm):
                    return ()
        return None

    def admit_focused_correction(name):
        nonlocal pending_correction
        if not focus_correction or focused_candidate is None or name not in repair_tools or pending_correction is not None:
            return False
        iteration = state.current_iteration.iteration_number
        digest = edit_gate.verdict["candidate_sha256"]
        if (iteration > last_repair_boundary or not usage.has_model_capacity()
                or (recording.extra.get(FOCUSED_CORRECTION) or {}).get("candidate") == digest):
            return False
        pending_correction = {"iteration": iteration, "candidate": digest, "tool_calls": len(executed) + 1}
        return True

    async def _policy_approval_strategy(
        tool_def: Any, arguments: dict[str, Any], *, coordination_review=None, coordination_decision=None,
    ) -> MutationPreview | None:
        """Headless ApprovalStrategy: the declarative policy decides."""
        async def decide():
            return await _invoke_policy_approval(approval_callback, tool_def, arguments)

        if coordination_review is not None:
            from wairu.sessions.darwin_stream import decide_darwin_tool_approval, deny_darwin_tool_approval

            if coordination_decision == "denied":
                raise PermissionError(f"Tool '{tool_def.name}' was denied at the saved approval")
            approved = coordination_decision == "approved" or await decide_darwin_tool_approval(decide, recorded=True)
            if not approved:
                await deny_darwin_tool_approval(tool_def.name, arguments)
        else:
            approved = await decide()
        if not approved:
            raise PermissionError(f"Tool '{tool_def.name}' denied by approval policy")
        if recording is not None:
            from wairu.sessions.coding_receipts import local_edit
            from wairu.sessions.darwin_approval import StaleDarwinFileReview
            from wairu.sessions.mutation_preview import compute_mutation_preview

            if grouped_patch is not None and bound_patch(tool_def) is grouped_patch:
                try:
                    _, preview = await asyncio.to_thread(grouped_patch.prepare, arguments)
                except (OSError, ValueError) as exc:
                    if approvals is not None and approvals.recoverable_file_review:
                        raise StaleDarwinFileReview("The reviewed grouped patch targets changed.") from exc
                    raise PermissionError(str(exc)) from exc
                return edit_gate.focused_replacements(focused_candidate, preview) if focused_candidate else preview
            if local_edit(tool_def):
                if focused_candidate and not arguments.get("old_string"):
                    raise FocusedPatchRejection("The focused repair needs a literal old_string for an existing file.")
                preview = await asyncio.to_thread(compute_mutation_preview, tool_def.name, arguments, definition=tool_def)
                if preview is None:
                    if approvals is not None and approvals.recoverable_file_review:
                        raise StaleDarwinFileReview("The saved patch target can no longer be resolved.")
                    raise PermissionError(f"Tool '{tool_def.name}' has no verifiable edit preview.")
                return edit_gate.focused_replacements(focused_candidate, preview) if focused_candidate else preview

    def make_handler(tool_def: Any) -> Any:
        """Bridged llmcore implementation for one Wairu tool.

        W4: built by the ONE
        :func:`~wairu.sessions.darwin_stream.build_darwin_tool_handler`
        pipeline (persona → pre_tool → moderation → approval → execute →
        record → post_tool).  Headless GAINS the persona allowlist check
        (the configured ``[wairu.persona]`` default's ``tool_allow``);
        per-call outcomes feed the ``tool_calls`` diagnostics.
        """
        return build_darwin_tool_handler(
            tool_def,
            persona_allow=(
                (lambda: persona_tool_allow) if persona_tool_allow is not None else None
            ),
            hooks=None if tool_def.name in headless_question_tools else lambda: hooks,
            moderation=lambda: moderation,
            approval=_policy_approval_strategy,
            policy_shell_review=policy_shell_review,
            policy_file_review=policy_file_review,
            policy_read_observation=read_observation is not None,
            swarm=swarm if tool_def.name == "agent_swarm" else None,
            private_council=private_council if tool_def.name == COUNCIL_CONSULT_TOOL else None,
            on_outcome=publish,
            tool_argument_feedback=tool_argument_feedback,
            focus_rejection=admit_focused_correction,
        )

    if tools and interactive is None:
        count = register_plugin_tools(
            manager,
            list(tools),
            impl_key_prefix=f"wairu.headless.{session_id}",
            make_handler=make_handler,
            # W3: same rune-carried policy as the lite dispatcher.
            rune_catalog=rune_catalog,
        )
        logger.info("Headless Darwin: bridged %d tool(s)", count)

    from wairu.sessions.darwin_state import DARWIN_RECORDED_OPTIONS, WairuDarwinState, bind_darwin_state, darwin_state_option

    selected = recording.opening["darwin_config"] if recording is not None else {
        "markdown_plan_steps": markdown_plan_steps, "plan_action_budget": plan_action_budget,
        "plan_tool_guidance": plan_tool_guidance,
        "plan_repair_evidence": plan_repair_evidence,
        "single_native_proposal": single_native_proposal,
    }
    state_options = {
        name: darwin_state_option(selected, name) for name in DARWIN_RECORDED_OPTIONS
        if selected.get(name) is True
    }

    try:
        if snapshot := earlier.get("state"):
            state = bind_darwin_state(WairuDarwinState.from_resume_snapshot(snapshot), goal=prompt, session_id=session_id)
            state.goal = prompt
            if synthesis_reason is None:
                state.context = initial_context
            state.invalidate_workspace_reads()
        else:
            state = WairuDarwinState(
                goal=prompt, session_id=session_id, context=initial_context, **state_options,
            )
    except Exception as e:
        raise DarwinUnavailable("llmcore EnhancedAgentState unavailable") from e

    if synthesis_reply is not None:
        state.final_answer = synthesis_reply["answer"]
        state.termination_reason = synthesis_reason
        state.is_finished = True
    prior_iterations = earlier.get("iteration", 0)
    iterations = prior_iterations
    exhausted = iterations >= max_iterations and not state.final_answer and synthesis_reason is None
    if exhausted and edit_gate is None:
        return DarwinHeadlessResult("", iterations, "interrupted", termination_reason="max_iterations")
    if effects is not None:
        if earlier.get("pending_coordination_observation") and any((observe_resume, act_resume, decision_resume)):
            raise ValueError("Conflicting saved Darwin continuation boundaries.")
        hook_runner = interactive.hook_runner if interactive is not None else hooks
        if coordination_observation := await effects.saved_coordination_observation(
            earlier, hook_runner=hook_runner, state=state,
        ):
            observe_resume = coordination_observation
    final_error: Optional[str] = None
    final_reason: Optional[str] = None
    breaker_reason = None
    host_stop: str | None = None
    stream_failed = False
    structured_output = None
    clock = asyncio.get_running_loop().time
    timeout = limits.timeout_seconds if limits is not None else None
    if recording is not None and recording.opening.get("deadline") is not None:
        timeout = max(0, recording.opening["deadline"] - time.time())
    deadline = clock() + timeout if timeout is not None else None

    def check_deadline() -> float | None:
        if deadline is None:
            return None
        remaining = deadline - clock()
        if remaining <= 0:
            raise DarwinStop("deadline")
        return remaining

    recover_local_hook = effects is not None and earlier.get(DUE_LOCAL_POST_HOOK) is not None
    if recover_local_hook and any((observe_resume, act_resume, decision_resume, earlier.get("pending_coordination_observation"))):
        raise ValueError("Conflicting saved Darwin continuation boundaries.")

    model_capacity = limits.max_model_attempts if limits else None
    if attempts is not None and model_capacity is not None:
        model_capacity = max(0, model_capacity - attempts.started)
    history_retry = None
    if recording is not None and (recording.history_retry_iterations or recording.synthesis_retry_iterations):
        history_retry = DarwinHistoryRetry(
            recording, recording.history_retry_iterations, excerpt_chars=history_limits.get(RETRY_HISTORY_EXCERPT),
            finalize_iterations=recording.synthesis_retry_iterations,
            finalize_excerpt_chars=history_limits.get(FINALIZE_RETRY_EXCERPT),
        )
    usage = DarwinUsage(
        trace=trace, admission=check_deadline if deadline is not None else None,
        max_model_attempts=model_capacity, inline_images=inline_images, effects=effects, fly_attempts=attempts,
        read_observation=read_observation, source_history=source_history, swarm_reports=swarm_reports, findings=findings,
        required_check=required_check,
        approvals=approvals,
        correct_read_prefixes=correct_read_prefixes,
        correct_edit_prefixes=correct_edit_prefixes,
        native_decision_stream_bytes=native_decision_stream_bytes,
        question_feedback=question_feedback,
        history_retry=history_retry,
        steering=steering,
        parent_spend=parent_spend,
        capture_native_input=recording is not None and native_context_receipts(recording.opening["darwin_config"]),
        max_phase_input_tokens=(phase_input_limit(recording.opening["darwin_config"])
                                if recording is not None else max_phase_input_tokens),
        **({"tally": interactive.tally, "observer_factory": interactive.observer_factory,
            "attempt_writer": interactive.attempt_writer, "on_tool_outcome": publish,
            "interactive_recording": recording} if interactive else {}),
    )
    usage.answer_truncated = synthesis_reply["truncated"] if synthesis_reply else earlier.get("answer_truncated", False)
    convergence = getattr(getattr(cognitive_cycle_of(manager), "agents_config", None), "convergence", None)
    finalize_reserve = getattr(convergence, "finalize_when_remaining", 0)
    reserved_finalize = (finalize_reserve if getattr(convergence, "forced_finalize_enabled", False)
                         and 0 < finalize_reserve < max_iterations else 0)
    checkpoint_room = max(2, reserved_finalize + 1)

    from wairu.sessions.darwin_edit_gate import (
        FOCUSED_CORRECTION,
        FOCUSED_DECLINE,
        SETTLED_FOCUSED_DECLINE,
        FocusedPatchRejection,
        checkpoint_focused_decline,
        continue_after_focused_decline,
        correct_focused_rejection,
        edit_focus_after,
        focused_patch_definition,
        refocus_after_repair_read,
        repair_evidence_limit,
        scope_focused_patch_schema,
    )
    from wairu.sessions.saved_commands import approval_evidence_allowed

    edit_repair_bytes = repair_evidence_limit(recording.opening["darwin_config"]) if edit_gate is not None else 0
    focus_after = edit_focus_after(recording.opening["darwin_config"]) if edit_repair_bytes else 0
    focus_schema = scope_focused_patch_schema(recording.opening["darwin_config"]) if focus_after else False
    focus_correction = correct_focused_rejection(recording.opening["darwin_config"]) if focus_after else False
    focus_continue = continue_after_focused_decline(recording.opening["darwin_config"]) if focus_after else False
    focus_return = refocus_after_repair_read(recording.opening["darwin_config"]) if focus_continue else False
    settle_declines = checkpoint_focused_decline(recording.opening["darwin_config"]) if focus_continue else False
    pending_decline = None
    pending_correction = None
    pending_finding_deferral = None
    repair_tools = frozenset()
    if focus_after:
        from wairu.sessions.coding_receipts import local_edit

        repair_tools = frozenset(tool.name for tool in tools if (
            (tool.name == "patch_file" and local_edit(tool))
            or (tool.name == PATCH_FILES and grouped_patch is not None and bound_patch(tool) is grouped_patch)
        ) and (persona_tool_allow is None or tool.name in persona_tool_allow))
    last_repair_boundary = max_iterations - reserved_finalize - 1

    def repair_guidance(candidate):
        return edit_gate.repair_guidance(
            candidate, limit=edit_repair_bytes, evidence_allowed=partial(approval_evidence_allowed, llmcore),
        )

    def correction_due(iteration):
        correction = recording.extra.get(FOCUSED_CORRECTION) if focus_correction else None
        return bool(correction and correction["iteration"] == iteration and
                    correction["candidate"] == edit_gate.verdict.get("candidate_sha256") and
                    correction["tool_calls"] == len(executed))

    def optional_phase_gate(phase, _state, iteration):
        if phase == "reflect" and pending_correction is not None and pending_correction["iteration"] == iteration.iteration_number:
            return "focused patch refused before dispatch"
        if phase == "plan" and focused_candidate is not None and correction_due(iteration.iteration_number - 1):
            return "focused correction of the previous proposal"
        return None

    def focus_candidate(iteration, candidate, evidence):
        report = edit_gate.verdict.get("report") or {}
        failed_at = report.get("iteration")
        if (not repair_tools or not evidence or candidate is None or report.get("status") != "failed"
                or type(failed_at) is not int or not failed_at <= iteration <= last_repair_boundary):
            return None
        if iteration == min(failed_at + focus_after, last_repair_boundary) or correction_due(iteration):
            return candidate
        decline = recording.extra.get(FOCUSED_DECLINE) if focus_return else None
        if (decline and decline["candidate"] == edit_gate.verdict.get("candidate_sha256")
                and iteration == decline["iteration"] + 1 and len(executed) == decline["tool_calls"] + 1
                and executed[-1]["ok"] is True and executed[-1]["approved"] is True
                and (executed[-1]["name"] == "read_file" or executed[-1]["name"] in SOURCE_READERS)):
            return candidate
        return None

    if repair_tools and (act_resume is not None or decision_resume is not None):
        if candidate := edit_gate.verdict.get("candidate"):
            focused_candidate = focus_candidate(prior_iterations, candidate, repair_guidance(candidate))

    def decline_feedback(agent_state, decision):
        iteration = agent_state.current_iteration.iteration_number
        if focused_candidate is None or iteration > last_repair_boundary or not usage.has_model_capacity():
            return None
        feedback = (
            "The focused decision ended without a repair. The ordinary admitted tools are available again. "
            "Use the verifier diagnostic and obtain any missing evidence for the next repair."
        )
        if note := decision.final_answer:
            detail = "\nPrevious model note, treated as data.\n" + json.dumps(note)
            if len(feedback) + len(detail) <= edit_repair_bytes and approval_evidence_allowed(llmcore, note):
                feedback += detail
        return feedback

    def refocus_receipt(iteration):
        verdict = edit_gate.verdict
        if (focus_return and iteration == verdict["report"]["iteration"] + focus_after + 1
                and iteration + 1 <= last_repair_boundary and usage.has_model_capacity(2)):
            return {"iteration": iteration, "candidate": verdict["candidate_sha256"], "tool_calls": len(executed)}
        return None

    def defer_focused_answer(agent_state, decision):
        nonlocal pending_decline

        iteration = agent_state.current_iteration.iteration_number
        settled = recording.extra.get(SETTLED_FOCUSED_DECLINE)
        if settled and settled["iteration"] == iteration:
            return settled["observation"]
        feedback = decline_feedback(agent_state, decision)
        if feedback is not None:
            pending_decline = refocus_receipt(iteration)
        return feedback

    def defer_unverified_answer(agent_state, decision):
        nonlocal pending_finding_deferral

        if focus_continue and (feedback := defer_focused_answer(agent_state, decision)):
            return feedback
        iteration = agent_state.current_iteration.iteration_number
        if findings is None or iteration > last_repair_boundary or not usage.has_model_capacity():
            return None
        if feedback := findings.repair_feedback(decision.final_answer or ""):
            pending_finding_deferral = iteration
            return feedback
        return None

    if settle_declines:
        project = getattr(cognitive_cycle_of(manager), "project_deferred_answer", None)
        if not callable(project):
            raise DarwinUnavailable("The recorded Darwin policy requires llmcore's deferred answer projection.")

        def stage_focused_decline(agent_state, adapter, target_model, response, attempt):
            if focused_candidate is None or agent_state is None or not isinstance(response, dict):
                return None
            projected = project(
                agent_state, response=response, text=adapter.extract_response_content(response),
                provider=adapter.get_name(), model=target_model, gate=decline_feedback,
            )
            if projected is None:
                return None
            declined_state, feedback = projected
            iteration = declined_state.iteration_count
            return {
                "state": declined_state.to_resume_snapshot(**checkpoint_limits), "iteration": iteration,
                "tool_calls": list(executed), "final_ready": False,
                SETTLED_FOCUSED_DECLINE: {
                    "attempt": attempt, "iteration": iteration, "candidate": edit_gate.verdict["candidate_sha256"],
                    "observation": feedback,
                },
                **({FOCUSED_DECLINE: refocus} if (refocus := refocus_receipt(iteration)) is not None else {}),
            }

        usage.stage_deferred_reply = stage_focused_decline

    async def verify_edits(iteration: int, *, final: bool = False, restoring_guard: bool = False) -> bool:
        nonlocal focused_candidate

        focused_candidate = None
        candidate = await edit_gate.candidate()
        candidate_current = candidate is not None
        if restoring_guard and candidate is None:
            raise DarwinStop("approval_changed", "The named edits changed after the saved verifier guard. Inspect the workspace.")
        if candidate is not None and not edit_gate.attempted(candidate):
            feedback = await edit_gate.verify(
                candidate, required_check, manager._tool_manager, executed, iteration,
                post_hook=(interactive.verifier_post_hook if interactive is not None
                           else getattr(hooks, "has_post_tool", False)),
            )
            state.invalidate_workspace_reads()
            candidate_current = await edit_gate.confirm(candidate)
            if not candidate_current:
                feedback += "\nThe named file images changed during verification. The saved result does not cover the current files."
            state.context = "\n\n".join(filter(None, (decision_context, feedback)))
        elif candidate is None and not final and darwin_config.get("headless_named_edit_progress") is True:
            progress = await edit_gate.progress_guidance()
            state.context = "\n\n".join(filter(None, (decision_context, recording.extra.get("check_feedback"), progress)))
        elif candidate is None and edit_repair_bytes:
            state.context = "\n\n".join(filter(None, (decision_context, recording.extra.get("check_feedback"))))
        if await edit_gate.close_from_pass():
            settled = recording.extra
            state.final_answer = settled["state"]["final_answer"]
            state.termination_reason = settled["state"]["termination_reason"]
            required_check.report = dict(settled["check_report"])
            return True
        verdict = edit_gate.verdict.get("report", {}) if candidate is not None and edit_gate.attempted(candidate) else {}
        if verdict.get("status") == "passed":
            verdict = {}  # The byte check failed after the shell exit.
        if candidate_current and not final and verdict.get("status") == "failed" and edit_repair_bytes:
            evidence = repair_guidance(candidate)
            focused_candidate = focus_candidate(iteration, candidate, evidence)
            focus = (
                "Wairu reserved this decision for a reviewed replacement in the named files at their checked revisions. "
                "Use an available patch tool for the diagnosed failure. Combine fixes with known anchors when appropriate. "
                "If the evidence is insufficient for a safe edit, report what is missing."
            ) if focused_candidate is not None else ""
            if focused_candidate is not None and correction_due(iteration):
                focus += (" The previous patch was refused before dispatch. Correct that proposal's scope or arguments "
                          "using the current verifier and read evidence.")
            state.context = "\n\n".join(filter(None, (
                decision_context, recording.extra.get("check_feedback"), evidence, focus,
            )))
        if (candidate_current and not final and verdict.get("status") == "failed"
                and getattr(state, "plan_repair_evidence", False) is True and usage.has_model_capacity(2)):
            failed_candidate = edit_gate.verdict["candidate_sha256"]
            if state.get_working_memory("last_failed_verifier_candidate") != failed_candidate:
                state.set_working_memory("last_failed_verifier_candidate", failed_candidate)
                state.set_working_memory("last_action_failed", True)
        if final or verdict.get("status") in ("denied", "blocked"):
            state.final_answer = edit_gate.unverified_answer()
            if interactive is None:
                state.termination_reason = "unverified_edits"
            required_check.report = verdict or {"status": "missing", "command_sha256": required_check.report["command_sha256"]}
            snapshot = state.to_resume_snapshot(**checkpoint_limits)
            snapshot["final_answer"] = state.final_answer
            await recording.checkpoint(
                session_id=session_id, extra=edit_gate.unverified_checkpoint(snapshot, required_check.report, iteration),
            )
            return True
        return False

    def iteration_checkpoint(iteration: int, *, final_ready: bool) -> dict[str, Any]:
        nonlocal pending_decline, pending_correction, pending_finding_deferral

        from wairu.sessions.darwin_findings import FINDINGS_DEFERRAL

        if recovered_read_iteration == state.iteration_count:
            # OBSERVE recorded a historical result in the current read cache.
            state.invalidate_workspace_reads()
        snapshot = state.to_resume_snapshot(**checkpoint_limits)
        if state.final_answer:
            snapshot["final_answer"] = state.final_answer
        extra = {
            "state": snapshot, "iteration": iteration, "tool_calls": list(executed),
            "final_ready": final_ready,
            **({FOCUSED_DECLINE: pending_decline} if pending_decline is not None else {}),
            **({FOCUSED_CORRECTION: pending_correction} if pending_correction is not None and not state.is_finished else {}),
            **(source_history.observe(state) if source_history is not None else {}),
            **(swarm_reports.observe(state) if swarm_reports is not None else {}),
            **({"answer_truncated": usage.answer_truncated} if final_ready and (response_contract or findings) else {}),
            **({FINDINGS_DEFERRAL: pending_finding_deferral} if pending_finding_deferral is not None else {}),
            **({"pending_approval": None} if approvals is not None and approvals.pending else {}),
            **({"pending_native_decision": None} if approvals is not None and approvals.decision else {}),
            **({READ_POST_HOOK: None} if (read_hook := recording.extra.get(READ_POST_HOOK))
               and read_hook["observation"] is None else {}),
            **{key: None for key in OBSERVATION_KEYS
               if (pending := recording.extra.get(key)) and state.iteration_count >= pending["act"]["iteration"]},
        }
        pending_decline = None
        pending_correction = None
        pending_finding_deferral = None
        return extra

    if history_retry is not None and history_retry.enabled("finalize"):
        usage.synthesis_checkpoint = lambda: iteration_checkpoint(state.iteration_count, final_ready=False)

    async def verify_before_publish(update: dict[str, Any]) -> None:
        iteration = prior_iterations + update["darwin_iteration"]
        if recording is not None:
            final_ready = bool(update["is_final"] and state.final_answer)
            await recording.checkpoint(session_id=session_id, extra=iteration_checkpoint(iteration, final_ready=final_ready))
        if required_check is None:
            return
        if edit_gate is not None:
            if await verify_edits(iteration, final=bool(update["is_final"] and state.final_answer)):
                update.update(is_final=True, is_complete=True, status="complete",
                              termination_reason=state.termination_reason, edit_gate_finished=True)
            return
        if update["is_final"]:
            if state.final_answer and not earlier.get("terminal_verified"):
                await verify(None)
            return
        remaining = max_iterations - iteration
        if (update["status"] == "in_progress" and remaining >= checkpoint_room and usage.has_model_capacity(2)
                and required_check.checkpoint_due(iteration)):
            feedback = await verify(iteration)
            state.invalidate_workspace_reads()
            state.context = "\n\n".join(filter(None, (state.context, feedback)))

    async def verify(iteration: int | None) -> str:
        if recording is None:
            return await required_check.run(manager._tool_manager, session_id, iteration=iteration)

        async def checkpoint(extra: dict) -> None:
            await recording.checkpoint(session_id=session_id, extra=extra)

        return await required_check.run_recorded(
            manager._tool_manager, session_id, iteration=iteration, checkpoint=checkpoint, tool_calls=executed,
            recording=recording,
        )

    cycle_timeout = asyncio.timeout_at(deadline)
    try:
        async with cycle_timeout, AsyncExitStack() as scope:
            if (read_hook := earlier.get(READ_POST_HOOK)) and read_hook["observation"] is not None:
                if observe_resume is None or read_observation is None or effects is None:
                    raise ValueError("The saved Darwin read hook requires its original observation.")
                check_deadline()
                await read_observation.restore_post_hook(hook_runner, effects)
            if recover_local_hook:
                check_deadline()
                observe_resume = await effects.saved_local_hook_observation(earlier, hook_runner=hook_runner, state=state)
            if effects is not None and observe_resume is not None and effects.file_pre_image_observed(
                observe_resume.action.name, observe_resume.action.arguments,
            ):
                state.scope_file_pre_image(observe_resume)
            if (observe_resume is not None and observe_shell_results
                    and (pending_shell := recording.extra.get("pending_shell_observation"))):
                effect = pending_shell["effect"]
                if not any(call.get("effect") == effect for call in executed):
                    if saved := recording.shell_owner_observations.get(effect):
                        receipt, observation = saved
                        evidence = {"source": "operator_observation", "outcome": receipt["outcome"],
                                    **({"exit_code": observation["returncode"], "timed_out": observation.get("timed_out", False)}
                                       if "returncode" in observation else {})}
                    else:
                        shell_exit = recording.shell_exits[effect]
                        evidence = {"exit_code": shell_exit["exit_code"], "timed_out": shell_exit["timed_out"]}
                    executed.append({"name": "run_command", "approved": True, "ok": not observe_resume.result.is_error,
                                     "effect": effect, "recovered": True, **evidence})
            if (observe_resume is not None and (pending_edit := recording.extra.get(FILE_OBSERVATION))
                    and (policy_file_review or (recording.repl_grouped_patches and observe_resume.action.name == PATCH_FILES))):
                if not any(call.get("effect") == pending_edit["effect"] for call in executed):
                    executed.append({"name": observe_resume.action.name, "approved": True,
                                     "ok": not observe_resume.result.is_error,
                                     "effect": pending_edit["effect"], "recovered": True})
            if (observe_resume is not None and observe_resume.action.name in coordination_tools
                    and (pending_coordination := recording.extra.get("pending_coordination_observation"))
                    and not any(call.get("effect") == pending_coordination["effect"] for call in executed)):
                _, recovered_effect = effects.observation_action(pending_coordination)
                executed.append({"name": observe_resume.action.name, "approved": True,
                                 "ok": recovered_effect["state"] == "succeeded",
                                 "effect": pending_coordination["effect"], "recovered": True})
            updates = await scope.enter_async_context(aclosing(stream_cognitive_updates(
                manager,
                agent_state=state,
                session_id=session_id,
                goal=prompt,
                max_iterations=max(1, max_iterations - prior_iterations),
                provider=provider,
                model=model,
                skip_validation=skip_validation,
                effort=effort,
                listed_effort=listed_effort,
                pin_route=pin_route,
                usage=usage,
                before_publish=verify_before_publish if required_check is not None or recording is not None else None,
                synthesis_on_progress_stall=synthesis_on_progress_stall,
                tool_allow=persona_tool_allow,
                iteration_tool_scope=(
                    iteration_tool_scope
                    if repair_tools or (findings is not None and findings.synthesize_when_covered) else None
                ),
                iteration_tool_definition=(
                    (lambda tool: focused_patch_definition(tool, focused_candidate)) if focus_schema and repair_tools else None
                ),
                optional_phase_gate=optional_phase_gate if focus_correction else None,
                final_answer_gate=defer_unverified_answer if focus_continue or (findings and findings.repair_limit) else None,
                native_decision_prompt=native_decision_prompt,
                act_resume=act_resume,
                decision_resume=decision_resume,
                observe_resume=observe_resume,
                reflect_initial_context=reflect_context,
                history_limits=history_limits,
                **({"synthesis_resume": synthesis_reason} if synthesis_reason and synthesis_reply is None else {}),
                **({"history_summary_projection": project_history}
                   if source_history is not None or swarm_reports is not None or findings is not None else {}),
                **({"prepare_history_projection": prepare_history}
                   if findings is not None or swarm_reports is not None
                   or (source_history is not None and source_history.checks_live_sources) else {}),
                **({"project_source_observation": source_history.project_observation}
                   if source_history is not None and source_history.checks_live_sources else {}),
            )))
            finished = bool(response_contract and earlier.get("final_ready")
                            and (required_check is None or earlier.get("terminal_verified")))
            if saved_verifier_guard is not None and any((act_resume, decision_resume, observe_resume)):
                raise ValueError("Conflicting saved Darwin verifier guard and tool continuation.")
            if synthesis_reason and any((saved_verifier_guard, act_resume, decision_resume, observe_resume)):
                raise ValueError("Conflicting Darwin synthesis and tool continuation boundaries.")
            if edit_gate is not None and not any((synthesis_reason, act_resume, decision_resume, observe_resume)):
                with usage.track(state):
                    finished = await verify_edits(
                        prior_iterations, final=exhausted, restoring_guard=saved_verifier_guard is not None,
                    )
            elif saved_verifier_guard is not None:
                with usage.track(state):
                    check_deadline()
                    checkpoint_iteration = saved_verifier_guard["job"].get("iteration")
                    feedback = await verify(checkpoint_iteration)
                if checkpoint_iteration is None:
                    finished = True
                else:
                    state.invalidate_workspace_reads()
                    state.context = "\n\n".join(filter(None, (state.context, feedback)))
            if not finished and not exhausted:
                async for update in updates:
                    iterations = max(iterations, prior_iterations + int(update.get("darwin_iteration", 0) or 0))
                    if interactive is not None and ((response_contract is None and findings is None) or not update["is_final"]):
                        interactive.show_update({**update, "darwin_iteration": iterations, "max_iterations": max_iterations})
                    if update.get("is_final"):
                        from wairu.sessions.trace_darwin import circuit_breaker_reason

                        final_error = update.get("error")
                        final_reason = update.get("termination_reason") or final_reason
                        breaker_reason = circuit_breaker_reason(update)
                    if update.get("edit_gate_finished"):
                        break
            if response_contract is not None and state.final_answer and not final_error:
                structured_output = await response_contract.settle(
                    state, provider=provider, model=model, llmcore=llmcore, recording=recording, usage=usage,
                    moderation=moderation, snapshot_limits=checkpoint_limits if recording else response_snapshot_limits or {},
                    effort=effort, listed_effort=listed_effort, on_repair=on_response_repair,
                    verifier=required_check.report if required_check is not None else None,
                )
            if parent_spend is not None:
                parent_spend.require_replayed()
    except DarwinStop as stop:
        host_stop = stop.reason
        final_error = stop.detail or None
        structured_output = None
    except asyncio.CancelledError:
        if claim_interrupt is None or not claim_interrupt():
            raise
        host_stop = "operator_interrupt"
    except Exception as e:
        if act_resume is not None or decision_resume is not None or observe_resume is not None:
            from llmcore.agents.cognitive.phases.cycle import ActResumeError

            if isinstance(e, ActResumeError):
                raise ValueError(str(e)) from None
        stream_failed = True
        if cycle_timeout.expired():
            host_stop = "deadline"
        else:
            final_error = str(e)
            logger.warning("Headless Darwin stream interrupted (%s)", type(e).__name__)
    finally:
        try:
            await record_darwin_usage(llmcore, session_id, getattr(state, "iterations", None), observed=usage)
        except asyncio.CancelledError:
            if claim_interrupt is None or not claim_interrupt():
                raise
            host_stop = "operator_interrupt"

    reason = host_stop or getattr(state, "termination_reason", None) or final_reason
    answer = "" if stream_failed or host_stop else (getattr(state, "final_answer", None) or "").strip()
    if answer:
        mode = "forced" if terminal_mode_from_termination_reason(reason) == "forced" else "converged"
    else:
        mode = "interrupted"
        logger.info("Headless Darwin turn interrupted (termination_reason=%s)", reason)
    return DarwinHeadlessResult(
        response=answer,
        iterations=iterations,
        terminal_mode=mode,
        termination_reason=_reason_text(reason),
        tool_calls=executed,
        error=final_error,
        usage=recording.usage_summary() if recording is not None else usage.summary(),
        provider_failure=usage.failure if not answer else None,
        required_check=required_check.report if required_check is not None else None,
        breaker_reason=breaker_reason,
        structured_output=structured_output,
    )


def _reason_text(reason: Any) -> Optional[str]:
    """Normalize a termination reason (enum or str) to plain text, or None."""
    text = str(getattr(reason, "value", reason) or "").strip()
    return text or None


async def _invoke_policy_approval(
    callback: Any, tool_def: Any, arguments: dict[str, Any]
) -> bool:
    """Call the approval policy callback (2-arg; None ⇒ denied)."""
    if callback is None:
        return False
    try:
        return bool(await callback(tool_def, arguments))
    except Exception as e:
        logger.warning("Approval policy raised (%s) — denying tool", e)
        return False


__all__ = ["DarwinHeadlessResult", "DarwinUnavailable", "run_headless_darwin_turn"]
