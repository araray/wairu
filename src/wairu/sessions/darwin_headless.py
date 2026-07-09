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
(``converged`` / ``forced`` / ``fallback`` / ``error``), and the executed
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
``fallback``
    No answer (approval pause, update-stop, or an unknown reason); the
    caller should fall back to the lite engine.
``error``
    The stream raised (or the cycle aborted) before producing an answer.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)


@dataclass
class DarwinHeadlessResult:
    """Outcome of one headless Darwin turn.

    Attributes:
        response: The final answer text (empty when ``terminal_mode`` is
            ``fallback``/``error`` — the caller then runs the lite path).
        iterations: Highest Darwin iteration number observed in the stream.
        terminal_mode: ``converged`` | ``forced`` | ``fallback`` | ``error``
            (W5 — ``grace`` retired; see the module docstring).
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
    activity_fallback_approves: bool = False,
    rune_catalog: Optional[Any] = None,
    persona_tool_allow: Optional[list[str]] = None,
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
        activity_fallback_approves: Value returned by the synchronous
            activity-fallback HITL callback llmcore may consult on its
            no-matching-tool path.  Headless has no human, so this defaults
            to ``False`` (fail-closed) and is set ``True`` only under an
            ``approve-all`` policy.
        rune_catalog: Optional W3
            :class:`~wairu.plugins.rune_catalog.RuneCatalog` — stamps the
            rune-carried policy onto the definitions before bridging.
        persona_tool_allow: The configured ``[wairu.persona]`` default's
            tool allowlist (W4 — headless GAINS the persona enforcement the
            other surfaces already had); ``None`` = no restriction.

    Returns:
        A :class:`DarwinHeadlessResult`.

    Raises:
        RuntimeError: When the llmcore build lacks the cognitive-cycle
            streaming surface (the caller should fall back to lite).
    """
    from wairu.sessions.darwin_stream import (
        build_darwin_tool_handler,
        record_darwin_usage,
        register_plugin_tools,
        stream_cognitive_updates,
        streaming_available,
        terminal_mode_from_termination_reason,
    )

    factory = getattr(llmcore, "create_enhanced_agent_manager", None)
    if factory is None:
        raise RuntimeError("LLMCore does not expose create_enhanced_agent_manager()")
    manager = factory()
    if asyncio.iscoroutine(manager):
        manager = await manager
    if not streaming_available(manager):
        raise RuntimeError("llmcore cognitive-cycle streaming surface unavailable")

    executed: list[dict[str, Any]] = []

    async def _policy_approval_strategy(tool_def: Any, arguments: dict[str, Any]) -> None:
        """Headless ApprovalStrategy: the declarative policy decides."""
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
            on_outcome=lambda name, approved, ok: executed.append(
                {"name": name, "approved": approved, "ok": ok}
            ),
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
        from llmcore.agents.cognitive.models import EnhancedAgentState

        state = EnhancedAgentState(goal=prompt, session_id=session_id)
    except Exception as e:
        raise RuntimeError(f"llmcore EnhancedAgentState unavailable: {e}") from e

    def _activity_approval(_prompt: str) -> bool:
        return activity_fallback_approves

    iterations = 0
    final_error: Optional[str] = None
    final_reason: Optional[str] = None
    try:
        async for update in stream_cognitive_updates(
            manager,
            agent_state=state,
            session_id=session_id,
            goal=prompt,
            max_iterations=max_iterations,
            provider=provider,
            model=model,
            approval_callback=_activity_approval,
            skip_validation=skip_validation,
        ):
            iterations = max(iterations, int(update.get("darwin_iteration", 0) or 0))
            if update.get("is_final"):
                final_error = update.get("error")
                final_reason = update.get("termination_reason") or final_reason
    except Exception as e:
        logger.warning("Headless Darwin stream failed: %s", e)
        await record_darwin_usage(
            llmcore, session_id, getattr(state, "iterations", None)
        )
        return DarwinHeadlessResult(
            response="",
            iterations=iterations,
            terminal_mode="error",
            termination_reason=_reason_text(
                getattr(state, "termination_reason", None) or final_reason
            ),
            tool_calls=executed,
            error=str(e),
        )

    # 2.7: flush the cycle's per-phase token/cost usage into the llmcore
    # session (best-effort) so get_session_token_stats — and the headless
    # JSON's tokens_used — report Darwin turns.
    await record_darwin_usage(llmcore, session_id, getattr(state, "iterations", None))

    # W5: map WHY the run stopped (the final update's termination_reason,
    # else the state's) to the terminal mode.  The cycle guarantees an
    # answer on forced paths, so an empty answer degrades the mode to
    # fallback/error — never a wairu-side synthesis (grace is retired).
    reason = getattr(state, "termination_reason", None) or final_reason
    mode = terminal_mode_from_termination_reason(reason)
    answer = (getattr(state, "final_answer", None) or "").strip()
    if answer:
        return DarwinHeadlessResult(
            response=answer,
            iterations=iterations,
            terminal_mode=mode if mode in ("converged", "forced") else "converged",
            termination_reason=_reason_text(reason),
            tool_calls=executed,
            error=final_error,
        )

    logger.info(
        "Headless Darwin produced no answer (termination_reason=%s, mode=%s)",
        reason,
        mode,
    )
    return DarwinHeadlessResult(
        response="",
        iterations=iterations,
        terminal_mode="error" if mode == "error" else "fallback",
        termination_reason=_reason_text(reason),
        tool_calls=executed,
        error=final_error,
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


__all__ = ["DarwinHeadlessResult", "run_headless_darwin_turn"]
