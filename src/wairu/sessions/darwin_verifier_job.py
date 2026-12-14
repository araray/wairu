"""Bind an approved Darwin verifier to an attached local job."""

import asyncio
import os
import sqlite3
import time
from pathlib import Path

from wairu.sessions.foreground_jobs import FOREGROUND_EXIT_STATES, ForegroundCommand
from wairu.sessions.local_process import shell_command_argv
from wairu.sessions.process_jobs import (
    MAX_JOB_TIMEOUT_SECONDS, ProcessJobs, fits_supervised_shell, job_command_digest, recorded_job_id,
)

TERMINAL_VERIFIER_JOB = "terminal_verifier_job"
CHECKPOINT_VERIFIER_JOB = "checkpoint_verifier_job"
_LABEL = "Shell command"


def verifier_job_key(iteration):
    return TERMINAL_VERIFIER_JOB if iteration is None else CHECKPOINT_VERIFIER_JOB


def valid_verifier_job(proof, turn, arguments, deadline, *, iteration=None):
    fields = {"id", "timeout_seconds", "output_limit", "pipefail"}
    if iteration is not None:
        fields.add("iteration")
    return (
        isinstance(proof, dict)
        and proof.keys() - {"absolute_deadline"} == fields
        and (iteration is None or (type(proof["iteration"]) is int and proof["iteration"] == iteration and iteration > 0))
        and proof["id"] == recorded_job_id(turn, iteration or 0, verifier_job_key(iteration))
        and type(proof["output_limit"]) is int and proof["output_limit"] >= 0
        and type(proof["pipefail"]) is bool
        and type(proof["timeout_seconds"]) is int and 1 <= proof["timeout_seconds"] <= MAX_JOB_TIMEOUT_SECONDS
        and ("timeout" not in arguments or arguments["timeout"] == proof["timeout_seconds"])
        and ("absolute_deadline" not in proof or proof["absolute_deadline"] == deadline)
    )


class DarwinVerifierJob:
    def __init__(self, recording, proof, shell=None):
        writer = recording.writer
        self.arguments = recording.opening["verifier_arguments"]
        self.proof = proof
        self.jobs = ProcessJobs(writer.journal, writer.workspace, writer.parent or f"headless-{writer.id}")
        self.foreground = ForegroundCommand(
            self.jobs, proof["id"], writer.id, proof["output_limit"],
            env=shell.command_environment() if shell is not None else None,
            pipefail=proof["pipefail"], tail_lines=self.arguments.get("output_tail_lines", 0),
            capture_test_counts=True, test_policy=recording.verifier_test_policy,
            defer_supervisor=True, require_attachment=True, absolute_deadline=proof.get("absolute_deadline"),
        )

    @classmethod
    def prepare(cls, recording, shell, *, iteration=None):
        writer = recording.writer
        arguments = recording.opening["verifier_arguments"]
        if Path.cwd().resolve() != Path(writer.workspace):
            return None
        proof = {
            "id": recorded_job_id(writer.id, iteration or 0, verifier_job_key(iteration)),
            "timeout_seconds": arguments.get("timeout", shell.timeout),
            "output_limit": shell.max_output, "pipefail": shell.pipefail,
        }
        if iteration is not None:
            proof["iteration"] = iteration
        if (deadline := recording.opening.get("deadline")) is not None:
            proof["absolute_deadline"] = deadline
        if not fits_supervised_shell(arguments["command"], timeout_seconds=proof["timeout_seconds"], pipefail=proof["pipefail"]):
            return None
        return cls(recording, proof, shell)

    def _verified_job(self):
        command = self.arguments["command"]
        args = shell_command_argv(command, pipefail=self.proof["pipefail"])
        digest = job_command_digest(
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
        if self.jobs.foreground_needs_launch(self.proof["id"], self.foreground.turn_id):
            return "queued"
        return row["state"]

    async def collect(self, *, allow_launch):
        try:
            await asyncio.to_thread(self._verified_job)
            await self.foreground.recover(self.arguments["command"], allow_launch=allow_launch)
            payload = await self.foreground.collect()
        except asyncio.CancelledError:
            await self.foreground.cancel()
            raise
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise ValueError(f"Could not recover the original Darwin verifier job. {exc}") from exc
        if payload["status"] not in FOREGROUND_EXIT_STATES:
            raise ValueError(f"The Darwin verifier job has no confirmed exit ({payload['status']}).")
        return payload


def pending_verifier_job(recording):
    if not recording.extra.get("pending_verifier"):
        return None
    if recording.extra.get("final_ready"):
        return recording.extra.get(TERMINAL_VERIFIER_JOB)
    proof = recording.extra.get(CHECKPOINT_VERIFIER_JOB)
    checkpoint = recording.extra.get("check_report", {}).get("checkpoint") or {}
    if proof and checkpoint.get("status") == "unconfirmed" and proof["iteration"] == recording.extra.get("iteration"):
        return proof
    return None


async def restore_verifier_job(recording, *, shell=None, hooks=None):
    """Adopt the original exit offline or start a queued job under the restored shell policy."""
    if not (proof := pending_verifier_job(recording)):
        return
    from wairu.sessions.darwin_check import DarwinCompletionCheck, checkpoint_feedback
    from wairu.sessions.worktree_verifiers import DEFAULT_DIAGNOSTIC_BYTES

    job = DarwinVerifierJob(recording, proof)
    try:
        state = await asyncio.to_thread(job.status)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise ValueError(f"Could not verify the saved Darwin verifier job. {exc}") from exc
    if state == "queued":
        if shell is None:
            return
        if (deadline := recording.opening.get("deadline")) is not None and deadline <= time.time():
            raise ValueError("The Darwin cycle deadline elapsed before the verifier started.")
        if (getattr(hooks, "has_pre_tool", False) or getattr(hooks, "has_post_tool", False)
                or any(rule in job.arguments["command"] for rule in shell.blocked_commands)
                or (current := DarwinVerifierJob.prepare(recording, shell, iteration=proof.get("iteration"))) is None
                or current.proof != proof):
            raise ValueError("The saved Darwin verifier needs its original local shell policy to start.")
        job = current
    payload = await job.collect(allow_launch=state == "queued")
    check = DarwinCompletionCheck(job.arguments, test_policy=recording.verifier_test_policy)
    report = {**check.report, **recording.extra.get("check_report", {})}
    if "iteration" in proof:
        report["checkpoint"] = {**report["checkpoint"]}
        outcome = check.observe_shell_report(report["checkpoint"], payload)
        diagnostic_bytes = recording.opening["darwin_config"].get("headless_check_diagnostic_bytes", DEFAULT_DIAGNOSTIC_BYTES)
        result = {"check_feedback": checkpoint_feedback(report["checkpoint"], payload, diagnostic_bytes=diagnostic_bytes)}
    else:
        outcome = check.observe_shell_report(report, payload)
        result = {"terminal_verified": True}
    await recording.checkpoint(session_id=recording.session_id, extra={
        "pending_verifier": False, "check_report": report, **result,
        "tool_calls": [*recording.extra.get("tool_calls", []), outcome],
    })
