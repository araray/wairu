"""Continue saved Darwin verifier jobs without a model client."""

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

from wairu.sessions.darwin_edit_gate import DarwinEditGate
from wairu.sessions.darwin_verifier_job import VERIFIER_PRE_HOOK, pending_verifier_job, restore_verifier_job


@asynccontextmanager
async def local_verifier_tool(check, *, shell_config, provider_config, catalog):
    from wairu.plugins.builtin.shell import ShellPlugin

    shell = ShellPlugin(shell_config)
    try:
        await shell.initialize()
        shell.protect_provider_keys(provider_config)
        tools = [catalog.inspect_plugin_tool(shell.name, item, version=shell.version)
                 for item in shell.get_tools() if item.name == "run_command"]
        yield check.bind_native_shell(tools)
    finally:
        await shell.shutdown()


async def run_local_verifier(check, tool, *, session_id, make_handler, checkpoint, tool_calls, recording=None, trace=None,
                             edit_candidate=None, checkpoint_iteration=None, post_hook=False):
    """Run one native shell verifier using the usual approval, hook and receipt path."""
    from llmcore.agents.tools import ToolManager

    from wairu.sessions.darwin_stream import DarwinStop, DarwinUsage, darwin_tool_metadata, wrap_wairu_tool_calls
    from wairu.sessions.tool_dispatch import convert_tools_to_llmcore

    manager = ToolManager(memory_manager=None, storage_manager=None)
    wrap_wairu_tool_calls(manager)
    [native] = convert_tools_to_llmcore([tool])
    manager.register_runtime_tool(native, "wairu.darwin.terminal_verifier", make_handler(tool),
                                  metadata=darwin_tool_metadata(tool))
    try:
        with DarwinUsage(required_check=check, on_tool_outcome=tool_calls.append, trace=trace).track():
            if edit_candidate is None:
                await check.run_recorded(manager, session_id, checkpoint=checkpoint, tool_calls=tool_calls,
                                         recording=recording, iteration=checkpoint_iteration)
            else:
                await DarwinEditGate(recording).verify(
                    edit_candidate, check, manager, tool_calls, recording.extra["iteration"],
                    post_hook=post_hook, complete_on_refusal=True,
                )
    except DarwinStop as exc:
        raise ValueError(exc.detail or exc.reason) from None


def _ready_for_local_verifier(recording, *, allow_paused):
    saved = recording.extra
    return (recording.pending and not saved.get("terminal_verified") and recording.opening.get("verifier_arguments")
            and not recording.pending_question and (allow_paused or not recording.paused)
            and recording.unconfirmed_provider_attempt is None
            and len(recording.parent_attempts) <= recording.parent_phase_anchor
            and not saved.get("pending_native_decision") and not saved.get("pending_approval")
            and (saved.get("darwin_effect") or {}).get("state") not in {"started", "unknown"})


def terminal_verifier_pending(recording, *, allow_paused=False) -> bool:
    saved = recording.extra
    if (not _ready_for_local_verifier(recording, allow_paused=allow_paused)
            or recording.opening.get("verify_after_edits") or not saved.get("final_ready")
            or not saved.get("state", {}).get("final_answer")):
        return False
    if proof := pending_verifier_job(recording):
        return "iteration" not in proof
    return not saved.get("pending_verifier")


def local_verifier_pending(recording, *, allow_paused=False) -> bool:
    if recording.opening.get("verify_after_edits"):
        return bool((_ready_for_local_verifier(recording, allow_paused=allow_paused) and pending_verifier_job(recording))
                    or ready_named_edit_candidate(recording, allow_paused=allow_paused))
    return (terminal_verifier_pending(recording, allow_paused=allow_paused)
            or _early_verifier_iteration(recording, allow_paused=allow_paused) is not None)


def _early_verifier_iteration(recording, *, allow_paused=False) -> int | None:
    """Locate the admitted early check, even before its saved guard reaches shell admission."""
    saved = recording.extra
    if (recording.opening.get("verify_after_edits") or saved.get("final_ready")
            or not _ready_for_local_verifier(recording, allow_paused=allow_paused)):
        return None
    if proof := pending_verifier_job(recording):
        return proof.get("iteration")
    if (guard := saved.get(VERIFIER_PRE_HOOK)) and "outcome" in guard:
        return guard["job"].get("iteration")
    return None


def ready_named_edit_candidate(recording, *, allow_paused=False) -> dict | None:
    """Find an unverified candidate whose edit observations and any guard have settled."""
    from wairu.sessions.darwin_effects import DUE_LOCAL_POST_HOOK, OBSERVATION_KEYS
    from wairu.sessions.darwin_read_observation import READ_POST_HOOK

    saved = recording.extra
    guard = saved.get(VERIFIER_PRE_HOOK)
    if (not recording.opening.get("verify_after_edits") or not _ready_for_local_verifier(recording, allow_paused=allow_paused)
            or (guard and "outcome" not in guard)
            or not recording.settled_iteration_at or any(saved.get(key) for key in (
                "pending_verifier", "pending_tool_hook", DUE_LOCAL_POST_HOOK,
                READ_POST_HOOK, *OBSERVATION_KEYS,
            ))):
        return None
    edit_gate = DarwinEditGate(recording)
    if scope := edit_gate.verifier_scope():
        candidate, plan = scope
        if not edit_gate.attempted(candidate) and all(
            row["result_sequence"] <= recording.settled_iteration_at for row in plan
        ):
            return candidate
    return None


async def resume_local_verifier(recording, *, shell_config, provider_config, tool_policy, hooks, make_handler,
                                trace=None, on_checkpoint=None):
    """Recover a saved job or admit its ready local verifier without a model client."""
    from wairu.plugins.rune_catalog import RuneCatalog
    from wairu.sessions.darwin_check import DarwinCompletionCheck
    from wairu.sessions.darwin_headless import headless_iteration_limit

    if not local_verifier_pending(recording):
        raise ValueError("The turn has no local Darwin verifier to resume.")
    if Path.cwd().resolve() != Path(recording.writer.workspace):
        raise ValueError("Resume the required Darwin verifier from its original workspace.")
    edit_gate = DarwinEditGate(recording) if recording.opening.get("verify_after_edits") else None
    candidate = ready_named_edit_candidate(recording) if edit_gate is not None else None
    if candidate is not None and not await edit_gate.confirm(candidate):
        if recording.extra.get(VERIFIER_PRE_HOOK):
            raise ValueError("The named edits changed after the saved verifier guard. Inspect the workspace.")
        return  # The recorded route can inspect the changed files if it is available.
    iteration = _early_verifier_iteration(recording)
    deadline = recording.opening.get("deadline")
    remaining = deadline - time.time() if deadline is not None else None
    if remaining is not None and remaining <= 0:
        raise ValueError("The Darwin cycle deadline elapsed before the verifier could resume.")

    darwin_config = recording.opening["darwin_config"]
    if iteration is not None:
        config = darwin_config
    elif candidate and "headless_check_diagnostic_bytes" in darwin_config:
        config = {"headless_check_diagnostic_bytes": darwin_config["headless_check_diagnostic_bytes"]}
    else:
        config = None
    check = DarwinCompletionCheck(
        recording.opening["verifier_arguments"], config=config, on_checkpoint=on_checkpoint,
        max_iterations=headless_iteration_limit(darwin_config), test_policy=recording.verifier_test_policy,
    )
    check.report.update(recording.extra.get("check_report", {}))
    catalog = RuneCatalog(None, tool_policy=tool_policy, register_runes=False)
    try:
        async with asyncio.timeout(remaining), local_verifier_tool(
            check, shell_config=shell_config, provider_config=provider_config, catalog=catalog,
        ) as tool:
            if pending_verifier_job(recording):
                await restore_verifier_job(recording, shell=tool.handler.__self__, hooks=hooks)
                if trace is not None and not recording.extra.get("pending_verifier"):
                    trace.receipt("effect.reconciled", recording.writer.tail)
            else:
                async def checkpoint(extra):
                    await recording.checkpoint(session_id=recording.session_id, extra=extra)

                await run_local_verifier(
                    check, tool, session_id=recording.session_id, make_handler=make_handler,
                    checkpoint=checkpoint, tool_calls=list(recording.extra.get("tool_calls", ())),
                    recording=recording, trace=trace, edit_candidate=candidate, checkpoint_iteration=iteration,
                    post_hook=getattr(hooks, "has_post_tool", False),
                )
            if edit_gate is not None:
                await edit_gate.close_from_pass()
    except TimeoutError:
        raise ValueError("The Darwin cycle deadline elapsed while resuming the verifier.") from None
