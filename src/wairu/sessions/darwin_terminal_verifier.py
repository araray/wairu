"""Continue Darwin's saved terminal shell check without a model client."""

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

from wairu.sessions.darwin_verifier_job import pending_verifier_job, restore_verifier_job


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


async def run_local_verifier(check, tool, *, session_id, make_handler, checkpoint, tool_calls, recording=None, trace=None):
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
            await check.run_recorded(manager, session_id, checkpoint=checkpoint, tool_calls=tool_calls, recording=recording)
    except DarwinStop as exc:
        raise ValueError(exc.detail or exc.reason) from None


def terminal_verifier_pending(recording, *, allow_paused=False) -> bool:
    saved = recording.extra
    opening = recording.opening
    if (not recording.pending or not saved.get("final_ready") or saved.get("terminal_verified")
            or not saved.get("state", {}).get("final_answer") or not opening.get("verifier_arguments")
            or opening.get("verify_after_edits") or recording.pending_question or (recording.paused and not allow_paused)
            or recording.unconfirmed_provider_attempt is not None
            or len(recording.parent_attempts) > recording.parent_phase_anchor
            or saved.get("pending_native_decision") or saved.get("pending_approval")
            or (saved.get("darwin_effect") or {}).get("state") in {"started", "unknown"}):
        return False
    if proof := pending_verifier_job(recording):
        return "iteration" not in proof
    return not saved.get("pending_verifier")


async def resume_terminal_verifier(recording, *, shell_config, provider_config, tool_policy, hooks, make_handler, trace=None):
    """Reapply the saved shell and approval policy under the caller's turn claim."""
    from wairu.plugins.rune_catalog import RuneCatalog
    from wairu.sessions.darwin_check import DarwinCompletionCheck

    if not terminal_verifier_pending(recording):
        raise ValueError("The turn has no terminal Darwin verifier to resume.")
    if Path.cwd().resolve() != Path(recording.writer.workspace):
        raise ValueError("Resume the required Darwin verifier from its original workspace.")
    deadline = recording.opening.get("deadline")
    remaining = deadline - time.time() if deadline is not None else None
    if remaining is not None and remaining <= 0:
        raise ValueError("The Darwin cycle deadline elapsed before the verifier could resume.")

    check = DarwinCompletionCheck(recording.opening["verifier_arguments"], test_policy=recording.verifier_test_policy)
    check.report.update(recording.extra.get("check_report", {}))
    catalog = RuneCatalog(None, tool_policy=tool_policy, register_runes=False)
    try:
        async with asyncio.timeout(remaining), local_verifier_tool(
            check, shell_config=shell_config, provider_config=provider_config, catalog=catalog,
        ) as tool:
            if pending_verifier_job(recording):
                await restore_verifier_job(recording, shell=tool.handler.__self__, hooks=hooks)
                if trace is not None and recording.extra.get("terminal_verified"):
                    trace.receipt("effect.reconciled", recording.writer.tail)
                return

            async def checkpoint(extra):
                await recording.checkpoint(session_id=recording.session_id, extra=extra)

            await run_local_verifier(check, tool, session_id=recording.session_id, make_handler=make_handler,
                                     checkpoint=checkpoint, tool_calls=list(recording.extra.get("tool_calls", ())),
                                     recording=recording, trace=trace)
    except TimeoutError:
        raise ValueError("The Darwin cycle deadline elapsed while resuming the verifier.") from None
