"""Bind an approved Darwin verifier to an attached local job."""

import asyncio
import os
import re
import sqlite3
import time
from pathlib import Path

from wairu.sessions.darwin_edit_gate import terminal_verifier_edit_plan
from wairu.sessions.foreground_jobs import FOREGROUND_EXIT_STATES, ForegroundCommand
from wairu.sessions.journal import contract_digest
from wairu.sessions.local_process import shell_command_argv
from wairu.sessions.process_jobs import (
    DEFAULT_FOREGROUND_START_RETRIES, MAX_JOB_TIMEOUT_SECONDS, START_GRACE, ProcessJobs,
    fits_supervised_shell, foreground_job_observation,
    job_command_digest, recorded_job_id,
)
from wairu.sessions.required_edits import valid_supervisor_edit_observations

TERMINAL_VERIFIER_JOB = "terminal_verifier_job"
CHECKPOINT_VERIFIER_JOB = "checkpoint_verifier_job"
EDIT_VERIFIER_JOB = "edit_verifier_job"
VERIFIER_PRE_HOOK = "verifier_pre_hook"
VERIFIER_POST_HOOK = "verifier_post_hook"
_LABEL = "Shell command"


def verifier_job_key(iteration, *, edit=False):
    if edit:
        return EDIT_VERIFIER_JOB
    return TERMINAL_VERIFIER_JOB if iteration is None else CHECKPOINT_VERIFIER_JOB


def _edit_job_binding(scope):
    if scope is None:
        return {}
    candidate, plan = scope
    return {"candidate_sha256": contract_digest(candidate), "edit_plan_sha256": contract_digest(plan)}


def _verifier_job_id(turn, iteration, edit):
    key = verifier_job_key(iteration, edit=bool(edit))
    suffix = edit.get("candidate_sha256")
    return recorded_job_id(turn, iteration or 0, f"{key}:{suffix}" if suffix else key)


def _valid_hook_binding(hook):
    return (
        isinstance(hook, dict) and hook.keys() == {"scope", "risk"}
        and isinstance(hook["scope"], str) and re.fullmatch(r"[a-f0-9]{64}", hook["scope"])
        and isinstance(hook["risk"], str) and 0 < len(hook["risk"]) <= 64 and hook["risk"].isprintable()
    )


def valid_verifier_job(proof, turn, arguments, deadline, *, iteration=None, edit_scope=None, terminal_plan=()):
    edit = _edit_job_binding(edit_scope)
    terminal_binding = {"terminal_edit_plan_sha256": contract_digest(terminal_plan)} if terminal_plan else {}
    fields = {"id", "timeout_seconds", "output_limit", "pipefail"}
    fields.update(edit)
    fields.update(terminal_binding)
    if iteration is not None:
        fields.add("iteration")
    return (
        isinstance(proof, dict)
        and proof.keys() - {"absolute_deadline", "pre_hook", "post_hook", "isolated_command_sha256"} == fields
        and ("isolated_command_sha256" not in proof or (
            isinstance(proof["isolated_command_sha256"], str)
            and re.fullmatch(r"[a-f0-9]{64}", proof["isolated_command_sha256"])
        ))
        and all(_valid_hook_binding(proof[key]) for key in ("pre_hook", "post_hook") if key in proof)
        and (iteration is None or (type(proof["iteration"]) is int and proof["iteration"] == iteration
                                   and iteration >= (0 if edit else 1)))
        and all(proof[key] == value for key, value in edit.items())
        and all(proof[key] == value for key, value in terminal_binding.items())
        and proof["id"] == _verifier_job_id(turn, iteration, edit)
        and type(proof["output_limit"]) is int and proof["output_limit"] >= 0
        and type(proof["pipefail"]) is bool
        and type(proof["timeout_seconds"]) is int and 1 <= proof["timeout_seconds"] <= MAX_JOB_TIMEOUT_SECONDS
        and ("timeout" not in arguments or arguments["timeout"] == proof["timeout_seconds"])
        and ("absolute_deadline" not in proof or proof["absolute_deadline"] == deadline)
    )


class DarwinVerifierJob:
    def __init__(self, recording, proof, shell=None):
        writer = recording.writer
        self.recording = recording
        self.arguments = recording.opening["verifier_arguments"]
        self.proof = proof
        self.edit_gate = self.candidate = self.edit_plan = None
        if "candidate_sha256" in proof:
            from wairu.sessions.darwin_edit_gate import DarwinEditGate

            self.edit_gate = DarwinEditGate(recording)
            scope = self.edit_gate.verifier_scope()
            if scope is None or not valid_verifier_job(
                proof, writer.id, self.arguments, recording.opening.get("deadline"),
                iteration=proof["iteration"], edit_scope=scope,
            ):
                raise ValueError("The verifier job no longer matches its approved edit images.")
            self.candidate, self.edit_plan = scope
        elif "terminal_edit_plan_sha256" in proof:
            self.edit_plan = terminal_verifier_edit_plan(recording)
            if not self.edit_plan or not valid_verifier_job(
                proof, writer.id, self.arguments, recording.opening.get("deadline"), terminal_plan=self.edit_plan,
            ):
                raise ValueError("The verifier job no longer matches its approved edit images.")
        shell_config = getattr(shell, "config", {})
        self.jobs = ProcessJobs(
            writer.journal, writer.workspace, writer.parent or f"headless-{writer.id}",
            startup_timeout_seconds=shell_config.get("job_startup_timeout_seconds", START_GRACE),
            foreground_start_retries=shell_config.get("job_foreground_start_retries", DEFAULT_FOREGROUND_START_RETRIES),
        )
        self.foreground = ForegroundCommand(
            self.jobs, proof["id"], writer.id, proof["output_limit"],
            env=shell.command_environment() if shell is not None else None,
            pipefail=proof["pipefail"], tail_lines=self.arguments.get("output_tail_lines", 0),
            capture_test_counts=True, test_policy=recording.verifier_test_policy,
            defer_supervisor=True, require_attachment=True, absolute_deadline=proof.get("absolute_deadline"),
            verifier_edit_plan=self.edit_plan,
            workspace_shell=shell.workspace_shell if shell is not None else None,
        )

    @classmethod
    def prepare(cls, recording, shell, *, iteration=None, hooks=None, risk=None):
        from wairu.sessions.hooks import HookRunner

        writer = recording.writer
        arguments = recording.opening["verifier_arguments"]
        if Path.cwd().resolve() != Path(writer.workspace):
            return None
        hook_bindings = {}
        for phase in ("pre", "post"):
            if not getattr(hooks, f"has_{phase}_tool", False):
                continue
            if not isinstance(hooks, HookRunner) or not risk:
                return None
            scope = hooks.pre_tool_scope() if phase == "pre" else hooks.post_tool_scope()
            hook_bindings[f"{phase}_hook"] = {"scope": scope, "risk": risk}
        edit = {}
        if recording.opening.get("verify_after_edits"):
            from wairu.sessions.darwin_edit_gate import DarwinEditGate

            scope = DarwinEditGate(recording).verifier_scope()
            if scope is None or iteration is None:
                raise ValueError("The required verifier has no confirmed named edit plan.")
            edit = _edit_job_binding(scope)
        terminal_plan = terminal_verifier_edit_plan(recording) if iteration is None else []
        proof = {
            "id": _verifier_job_id(writer.id, iteration, edit), **edit, **hook_bindings,
            "timeout_seconds": arguments.get("timeout", shell.timeout),
            "output_limit": shell.max_output, "pipefail": shell.pipefail,
            **({"terminal_edit_plan_sha256": contract_digest(terminal_plan)} if terminal_plan else {}),
        }
        if iteration is not None:
            proof["iteration"] = iteration
        if (deadline := recording.opening.get("deadline")) is not None:
            proof["absolute_deadline"] = deadline
        if not fits_supervised_shell(arguments["command"], timeout_seconds=proof["timeout_seconds"], pipefail=proof["pipefail"]):
            return None
        if shell.workspace_shell is not None:
            argv = shell.workspace_shell.argv(arguments["command"], Path(writer.workspace), pipefail=shell.pipefail)
            proof["isolated_command_sha256"] = job_command_digest(argv, str(writer.workspace), _LABEL, proof["timeout_seconds"])
        return cls(recording, proof, shell)

    async def check_pre_hook(self, hooks):
        from wairu.sessions.hooks import HookOutcome

        self.recording.check_resume_boundary()
        binding = self.proof["pre_hook"]
        saved = self.recording.extra.get(VERIFIER_PRE_HOOK)
        if saved is not None:
            if saved["job"] != self.proof or "outcome" not in saved:
                raise ValueError("The saved pre-tool guard does not match the required verifier.")
            return HookOutcome(**saved["outcome"])
        await self.recording.checkpoint(session_id=self.recording.session_id, extra={
            VERIFIER_PRE_HOOK: {"job": self.proof},
            "pending_tool_hook": {"phase": "pre_tool", "tool": "run_command", "verifier_job": self.proof["id"]},
        })
        result = await hooks.check_pre_tool("run_command", binding["risk"], self.arguments)
        await self.recording.checkpoint(session_id=self.recording.session_id, extra={
            VERIFIER_PRE_HOOK: {"job": self.proof, "outcome": result.receipt_fields()},
            "pending_tool_hook": None,
        })
        return result

    @property
    def post_hook_due(self):
        return "post_hook" in self.proof and not self.recording.has_skipped_verifier_hook(self.proof["id"])

    async def record_post_hook_due(self):
        job_id = self.proof["id"]
        if self.recording.extra.get(VERIFIER_POST_HOOK) != job_id:
            await self.recording.checkpoint(session_id=self.recording.session_id, extra={VERIFIER_POST_HOOK: job_id})

    async def observe_post_hook(self, hooks, payload):
        from wairu.sessions.hooks import HookRunner, observe_post_tool_hook
        from wairu.sessions.tool_outcomes import tool_outcome_ok

        self.recording.check_resume_boundary()
        await self.record_post_hook_due()
        binding = self.proof["post_hook"]
        if (not isinstance(hooks, HookRunner) or not hooks.has_post_tool
                or hooks.post_tool_scope() != binding["scope"]):
            raise ValueError("The saved Darwin verifier needs its original post-tool hook. Restore it or review skipping the hook.")
        if (deadline := self.proof.get("absolute_deadline")) is not None and deadline <= time.time():
            raise ValueError("The Darwin cycle deadline elapsed before the post-tool hook. Review skipping the unstarted hook.")
        await self.recording.checkpoint(session_id=self.recording.session_id, extra={
            "pending_tool_hook": {"phase": "post_tool", "tool": "run_command", "verifier_job": self.proof["id"]},
        })
        execution = {"success": True, "result": payload}
        execution["success"] = tool_outcome_ok("run_command", execution)
        if deadline is None:
            return await observe_post_tool_hook(hooks, "run_command", binding["risk"], execution)
        try:
            async with asyncio.timeout(max(0, deadline - time.time())):
                return await observe_post_tool_hook(hooks, "run_command", binding["risk"], execution)
        except TimeoutError as exc:
            raise ValueError(
                "The Darwin cycle deadline elapsed during the post-tool hook. Review its effects before skipping it."
            ) from exc

    @property
    def post_hook_settlement(self):
        if "post_hook" in self.proof:
            return {VERIFIER_POST_HOOK: None, "pending_tool_hook": None}
        return {}

    def _verified_job(self):
        command = self.arguments["command"]
        args = shell_command_argv(command, pipefail=self.proof["pipefail"])
        digest = self.proof.get("isolated_command_sha256") or job_command_digest(
            {"windows_shell": args} if os.name == "nt" else args,
            str(self.jobs.workspace), _LABEL, self.proof["timeout_seconds"],
        )
        self.jobs.admission(self.proof["id"], command_digest=digest, terminal=False)
        state = self.foreground.inspect()
        if state["attachment"] != "foreground" or state.get("attachment_required") is not True:
            raise ValueError("The verifier job no longer matches its required attachment.")
        if state.get("absolute_deadline") != self.proof.get("absolute_deadline"):
            raise ValueError("The verifier job deadline differs from its recorded limit.")
        return state

    def status(self):
        row = self._verified_job()
        return self._recovery_state(row)

    def _recovery_state(self, row):
        if self.jobs.foreground_needs_launch(self.proof["id"], self.foreground.turn_id):
            return "queued"
        return row["state"]

    def recovery_status(self):
        row = self._verified_job()
        return {
            "verifier_job_state": self._recovery_state(row),
            "verifier_job_observation": foreground_job_observation(row),
        }

    async def collect(self, *, allow_launch):
        async def confirm_candidate():
            if not await self.edit_gate.confirm(self.candidate):
                raise ValueError("The named edits changed before restarting the verifier supervisor.")

        try:
            await asyncio.to_thread(self._verified_job)
            await self.foreground.recover(self.arguments["command"], allow_launch=allow_launch)
            payload = await self.foreground.collect(before_start_retry=confirm_candidate if self.edit_gate is not None else None)
            if self.edit_plan is not None and payload["status"] == "exited":
                observations = await asyncio.to_thread(self._edit_observations)
                diverged = {row["path"] for phase in ("before", "after")
                            for row in observations[phase] if row["state"] != "after"}
                if diverged:
                    payload["unconfirmed_edit_inputs"] = sorted(diverged)
        except asyncio.CancelledError:
            await self.foreground.cancel()
            raise
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise ValueError(f"Could not recover the original Darwin verifier job. {exc}") from exc
        if payload["status"] not in FOREGROUND_EXIT_STATES:
            raise ValueError(f"The Darwin verifier job has no confirmed exit ({payload['status']}).")
        return payload

    def _edit_observations(self):
        digest = self.foreground.verifier_edit_plan_sha256
        state = self.jobs.foreground(self.proof["id"], self.foreground.turn_id, verifier_edit_plan_sha256=digest)
        observations = state["verifier_edit_inputs"]
        if not valid_supervisor_edit_observations(self.edit_plan, observations, digest):
            raise ValueError("The Darwin verifier job lacks matching execution-time edit observations.")
        return observations


def pending_verifier_job(recording):
    if not recording.extra.get("pending_verifier"):
        return None
    edit = bool(recording.opening.get("verify_after_edits"))
    if recording.extra.get("final_ready") and not edit:
        return recording.extra.get(TERMINAL_VERIFIER_JOB)
    proof = recording.extra.get(EDIT_VERIFIER_JOB if edit else CHECKPOINT_VERIFIER_JOB)
    checkpoint = recording.extra.get("check_report", {}).get("checkpoint") or {}
    if proof and checkpoint.get("status") == "unconfirmed" and proof["iteration"] == recording.extra.get("iteration", 0):
        return proof
    return None


def pending_verifier_job_status(recording):
    """Read the supervisor for the currently pending, validated verifier."""
    if not (proof := pending_verifier_job(recording)):
        return {}
    status = {"verifier_job_id": proof["id"]}
    try:
        return {**status, **DarwinVerifierJob(recording, proof).recovery_status()}
    except (OSError, ValueError, sqlite3.Error):
        return {**status, "verifier_job_state": "unknown"}


async def restore_verifier_job(recording, *, shell=None, hooks=None):
    """Adopt the original exit offline or start a queued job under the restored shell policy."""
    if not (proof := pending_verifier_job(recording)):
        return
    from wairu.sessions.darwin_check import DarwinCompletionCheck, checkpoint_feedback, terminal_diagnostic_fields
    from wairu.sessions.worktree_verifiers import DEFAULT_DIAGNOSTIC_BYTES

    job = DarwinVerifierJob(recording, proof)
    hook_due = job.post_hook_due
    if hook_due:
        recording.check_resume_boundary()
    try:
        state = await asyncio.to_thread(job.status)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise ValueError(f"Could not verify the saved Darwin verifier job. {exc}") from exc
    if state == "queued":
        if shell is None:
            return
        if (deadline := recording.opening.get("deadline")) is not None and deadline <= time.time():
            raise ValueError("The Darwin cycle deadline elapsed before the verifier started.")
        if (any(rule in job.arguments["command"] for rule in shell.blocked_commands)
                or (current := DarwinVerifierJob.prepare(
                    recording, shell, iteration=proof.get("iteration"), hooks=hooks,
                    risk=(proof.get("pre_hook") or proof.get("post_hook") or {}).get("risk"),
                )) is None
                or current.proof != proof):
            raise ValueError("The saved Darwin verifier needs its original local shell policy to start.")
        job = current
        if job.edit_gate is not None and not await job.edit_gate.confirm(job.candidate):
            raise ValueError("The named edits changed before the queued Darwin verifier could start.")
    payload = await job.collect(allow_launch=state == "queued")
    if hook_due:
        if shell is None:
            await job.record_post_hook_due()
            return
        await job.observe_post_hook(hooks, payload)
    check = DarwinCompletionCheck(job.arguments, test_policy=recording.verifier_test_policy)
    report = {**check.report, **recording.extra.get("check_report", {})}
    if "iteration" in proof:
        report["checkpoint"] = {**report["checkpoint"]}
        outcome = check.observe_shell_report(report["checkpoint"], payload)
        diagnostic_bytes = recording.opening["darwin_config"].get("headless_check_diagnostic_bytes", DEFAULT_DIAGNOSTIC_BYTES)
        result = {"check_feedback": checkpoint_feedback(report["checkpoint"], payload, diagnostic_bytes=diagnostic_bytes)}
        if job.edit_gate is not None:
            result["edit_verdict"] = job.edit_gate.verdict_for(job.candidate, report["checkpoint"], report["command_sha256"])
    else:
        outcome = check.observe_shell_report(report, payload)
        result = {"terminal_verified": True, **terminal_diagnostic_fields(recording, report, payload)}
    await recording.checkpoint(session_id=recording.session_id, extra={
        "pending_verifier": False, "check_report": report, **result, **job.post_hook_settlement,
        **({VERIFIER_PRE_HOOK: None} if "pre_hook" in proof else {}),
        "tool_calls": [*recording.extra.get("tool_calls", []), outcome],
    })
