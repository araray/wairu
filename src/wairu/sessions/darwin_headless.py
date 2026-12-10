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
import logging
import math
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

if TYPE_CHECKING:
    from wairu.sessions.darwin_check import DarwinCompletionCheck
    from wairu.sessions.trace import TraceRecorder

logger = logging.getLogger(__name__)


class DarwinUnavailable(RuntimeError):
    """Darwin could not be set up before entering its cycle."""


@dataclass(frozen=True)
class DarwinHeadlessLimits:
    max_model_attempts: int | None
    timeout_seconds: float | None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> DarwinHeadlessLimits | None:
        attempts = config.get("headless_max_model_attempts")
        timeout = config.get("headless_cycle_timeout_seconds")
        if attempts is not None and (type(attempts) is not int or attempts <= 0):
            raise ValueError("[wairu.darwin].headless_max_model_attempts must be a positive integer.")
        if timeout is not None and (
            type(timeout) not in (int, float) or not 0 < timeout < math.inf
        ):
            raise ValueError("[wairu.darwin].headless_cycle_timeout_seconds must be a finite positive number.")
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


async def run_headless_darwin_turn(
    *,
    llmcore: Any,
    session_id: str,
    prompt: str,
    provider: Optional[str],
    model: Optional[str],
    tools: Sequence[Any],
    approval_callback: Any,
    hooks: Optional[Any] = None,
    moderation: Optional[Any] = None,
    skip_validation: bool = True,
    max_iterations: int = 10,
    rune_catalog: Optional[Any] = None,
    persona_tool_allow: Optional[list[str]] = None,
    on_tool_outcome: Callable[[dict[str, Any]], None] | None = None,
    effort: str | None = None,
    listed_effort: bool = False,
    pin_route: bool = False,
    limits: DarwinHeadlessLimits | None = None,
    claim_interrupt: Callable[[], bool] | None = None,
    trace: TraceRecorder | None = None,
    initial_context: str = "",
    inline_images: Sequence[dict[str, Any]] = (),
    required_check: DarwinCompletionCheck | None = None,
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
        inline_images: Required local image snapshots on the selected direct vision route.
        required_check: An exact native verifier to run before publishing a final answer.

    Returns:
        A :class:`DarwinHeadlessResult`.

    Raises:
        DarwinUnavailable: When setup fails before cycle entry.
    """
    from wairu.sessions.darwin_stream import (
        DarwinStop,
        DarwinUsage,
        build_darwin_tool_handler,
        cognitive_cycle_of,
        keep_wairu_tool_catalog,
        record_darwin_usage,
        register_plugin_tools,
        stream_cognitive_updates,
        streaming_available,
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
    if not streaming_available(manager):
        raise DarwinUnavailable("llmcore cognitive-cycle streaming surface unavailable")
    if ((initial_context or required_check is not None)
            and getattr(cognitive_cycle_of(manager), "supports_initial_context_in_decisions", False) is not True):
        raise DarwinUnavailable("The installed llmcore cannot carry workspace instructions into Darwin decisions")
    if limits and not model_calls_wrapped:
        raise DarwinUnavailable("llmcore cognitive-cycle model admission unavailable")
    if inline_images and not model_calls_wrapped:
        raise DarwinUnavailable("llmcore cognitive-cycle image admission unavailable")
    verifier = None
    if required_check is not None:
        from wairu.sessions.tool_dispatch import _is_builtin_shell

        verifier = next((tool for tool in tools if tool.name == "run_command" and _is_builtin_shell(tool)
                         and tool.execution_target != "remote" and tool.requires_approval), None)
        if verifier is None or not model_calls_wrapped:
            raise DarwinUnavailable("The required check needs the local native shell")
        initial_context = "\n\n".join(filter(None, (initial_context, required_check.guidance())))

    executed: list[dict[str, Any]] = []

    def publish(outcome):
        executed.append(outcome)
        if required_check is not None:
            required_check.observe_outcome(outcome)
        if on_tool_outcome is not None:
            on_tool_outcome(outcome)

    async def _policy_approval_strategy(tool_def: Any, arguments: dict[str, Any]) -> None:
        """Headless ApprovalStrategy: the declarative policy decides."""
        if (required_check is not None and tool_def is verifier and not required_check.active
                and arguments.get("command") == required_check.arguments["command"]):
            raise PermissionError("Wairu runs the required check after the Darwin answer is ready")
        approved = await _invoke_policy_approval(approval_callback, tool_def, arguments)
        if not approved:
            raise PermissionError(f"Tool '{tool_def.name}' denied by approval policy")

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
            hooks=lambda: hooks,
            moderation=lambda: moderation,
            approval=_policy_approval_strategy,
            on_outcome=publish,
        )

    if tools:
        count = register_plugin_tools(
            manager,
            list(tools),
            impl_key_prefix=f"wairu.headless.{session_id}",
            make_handler=make_handler,
            # W3: same rune-carried policy as the lite dispatcher.
            rune_catalog=rune_catalog,
        )
        logger.info("Headless Darwin: bridged %d tool(s)", count)

    try:
        from wairu.sessions.darwin_state import WairuDarwinState

        state = WairuDarwinState(goal=prompt, session_id=session_id, context=initial_context)
    except Exception as e:
        raise DarwinUnavailable("llmcore EnhancedAgentState unavailable") from e

    iterations = 0
    final_error: Optional[str] = None
    final_reason: Optional[str] = None
    host_stop: str | None = None
    stream_failed = False
    clock = asyncio.get_running_loop().time
    deadline = clock() + limits.timeout_seconds if limits and limits.timeout_seconds is not None else None

    def check_deadline() -> float | None:
        if deadline is None:
            return None
        remaining = deadline - clock()
        if remaining <= 0:
            raise DarwinStop("deadline")
        return remaining

    usage = DarwinUsage(
        trace=trace, admission=check_deadline if deadline is not None else None,
        max_model_attempts=limits.max_model_attempts if limits else None,
        inline_images=inline_images,
    )
    convergence = getattr(getattr(cognitive_cycle_of(manager), "agents_config", None), "convergence", None)
    finalize_reserve = getattr(convergence, "finalize_when_remaining", 0)
    checkpoint_room = 2
    if getattr(convergence, "forced_finalize_enabled", False) and 0 < finalize_reserve < max_iterations:
        checkpoint_room = max(checkpoint_room, finalize_reserve + 1)

    async def verify_before_publish(update: dict[str, Any]) -> None:
        if update["is_final"]:
            if state.final_answer:
                await required_check.run(manager._tool_manager, session_id)
            return
        iteration = update["darwin_iteration"]
        remaining = max_iterations - iteration
        if (update["status"] == "in_progress" and remaining >= checkpoint_room and usage.has_model_capacity(2)
                and required_check.checkpoint_due(iteration)):
            feedback = await required_check.run(manager._tool_manager, session_id, iteration=iteration)
            state.invalidate_workspace_reads()
            state.context = "\n\n".join(filter(None, (state.context, feedback)))

    updates = stream_cognitive_updates(
        manager,
        agent_state=state,
        session_id=session_id,
        goal=prompt,
        max_iterations=max_iterations,
        provider=provider,
        model=model,
        skip_validation=skip_validation,
        effort=effort,
        listed_effort=listed_effort,
        pin_route=pin_route,
        usage=usage,
        before_publish=verify_before_publish if required_check is not None else None,
    )
    cycle_timeout = asyncio.timeout_at(deadline)
    try:
        async with cycle_timeout, aclosing(updates):
            async for update in updates:
                iterations = max(iterations, int(update.get("darwin_iteration", 0) or 0))
                if update.get("is_final"):
                    final_error = update.get("error")
                    final_reason = update.get("termination_reason") or final_reason
    except DarwinStop as stop:
        host_stop = stop.reason
    except asyncio.CancelledError:
        if claim_interrupt is None or not claim_interrupt():
            raise
        host_stop = "operator_interrupt"
    except Exception as e:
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
        usage=usage.summary(),
        provider_failure=usage.failure if not answer else None,
        required_check=required_check.report if required_check is not None else None,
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
