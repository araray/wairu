"""Run a headless Darwin verifier through the native shell and approval bridge."""

import json
from pathlib import Path
from uuid import uuid4

from wairu.sessions.journal import contract_digest
from wairu.sessions.required_check import settled_shell_verdict


class DarwinCompletionCheck:
    def __init__(self, arguments: dict):
        self.arguments = dict(arguments)
        self.workspace = Path.cwd().resolve()
        self.active = False
        self.report = {"status": "missing", "command_sha256": contract_digest({"command": arguments["command"]})}
        if "timeout" in arguments:
            self.report["timeout_seconds"] = arguments["timeout"]
        if "output_tail_lines" in arguments:
            self.report["output_tail_lines"] = arguments["output_tail_lines"]

    def guidance(self) -> str:
        return (
            "Wairu will run the required verifier after your reply, using the usual tool approval policy. "
            "Leave this exact command for the host and report the checks you have actually completed.\n"
            + json.dumps(self.arguments)
        )

    def observe_outcome(self, outcome: dict) -> None:
        if self.active and outcome["name"] == "run_command" and not outcome["approved"]:
            self.report["status"] = "denied"

    async def run(self, tool_manager, session_id: str) -> None:
        from llmcore.models import ToolCall

        from wairu.plugins.builtin.shell import shell_execution_cwd, shell_exit_receipt

        async def settled(payload: dict) -> None:
            self.report.update(settled_shell_verdict({"success": True, "result": payload}))

        self.active = True
        self.report["status"] = "unconfirmed"
        token = shell_exit_receipt.set(settled)
        cwd_token = shell_execution_cwd.set(self.workspace)
        try:
            await tool_manager.execute_tool(
                tool_call=ToolCall(id=uuid4().hex, name="run_command", arguments=dict(self.arguments)),
                session_id=session_id,
            )
        finally:
            shell_execution_cwd.reset(cwd_token)
            shell_exit_receipt.reset(token)
            self.active = False
