"""Detached local supervisor that owns the command's process tree."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import time
from contextlib import suppress
from pathlib import Path

from wairu.sessions.journal import CoordinatorBusy, contract_digest
from wairu.sessions.local_process import run_local_command, shell_output_sink
from wairu.sessions.process_jobs import RETAIN_BYTES, JobError, ProcessJobs
from wairu.sessions.process_usage import encode_resource_usage
from wairu.sessions.required_edits import observe_verifier_edit_plan


class _RetainedOutput:
    def __init__(self, jobs, job_id, connection):
        self.jobs = jobs
        self.job_id = job_id
        self.connection = connection
        self.buffers = {1: bytearray(), 2: bytearray()}
        self.failed = False

    def append(self, descriptor, data):
        self.buffers[descriptor].extend(data)
        if len(self.buffers[descriptor]) >= RETAIN_BYTES:
            self.flush()

    def flush(self):
        if not any(self.buffers.values()):
            return
        try:
            if not self.failed:
                self.jobs.output(self.connection, self.job_id, self.buffers)
        except (OSError, sqlite3.Error):
            self.failed = True
        finally:
            for buffer in self.buffers.values():
                buffer.clear()

    def publish(self, truncated):
        self.flush()
        return {}


def _waited_child_usage():
    """Read Linux accounting from the supervisor dedicated to this one command."""
    if sys.platform != "linux":
        return None
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    except (ImportError, OSError):
        return None
    return encode_resource_usage(usage)


async def supervise(jobs, job_id, row, output_connection):
    output = _RetainedOutput(jobs, job_id, output_connection)
    try:
        cwd = await asyncio.to_thread(Path(row["cwd"]).resolve, strict=True)
        if str(cwd) != row["cwd"] or not cwd.is_relative_to(row["workspace"]) or not await asyncio.to_thread(cwd.is_dir):
            raise JobError("The approved working directory changed before execution.")
    except (JobError, OSError, RuntimeError):
        jobs.finish(job_id, "failed", detail="The approved working directory is unavailable.")
        return
    detach_after = row["detach_after_seconds"]
    loop = asyncio.get_running_loop()
    started_at = None
    pending_process_sample = None
    command_usage = None

    def arm_detach():
        nonlocal started_at
        started_at = loop.time()

    def observe_process_sample(sample):
        nonlocal pending_process_sample
        pending_process_sample = sample

    def observe_command_usage(usage):
        nonlocal command_usage
        command_usage = usage

    command = json.loads(row["argv"])
    shell_executable = None
    if isinstance(command, dict):
        # Preserve cmd.exe's raw command text instead of passing it through
        # Windows argv quoting, which changes nested quotes and metacharacters.
        shell_executable, _, command = command["windows_shell"]
    edit_plan = None
    if row["verifier_edit_plan"] is not None:
        try:
            edit_plan = json.loads(row["verifier_edit_plan"])
            before_edits = await asyncio.to_thread(observe_verifier_edit_plan, cwd, edit_plan)
        except (OSError, ValueError):
            jobs.finish(job_id, "failed", detail="Could not observe the approved verifier edit inputs.")
            return
        if await asyncio.to_thread(jobs.cancelled, job_id):
            jobs.finish(job_id, "cancelled", detail="The supervisor stopped before the edit verifier started.")
            return
    spec_item = None
    if row["spec_verifier_item"] is not None:
        from wairu.spec_check_inputs import observe_check_inputs
        from wairu.spec_verification import observe_verified_tasks, valid_verification_item, verification_inputs

        try:
            spec_item = json.loads(row["spec_verifier_item"])
            if not valid_verification_item(spec_item) or "inputs" not in spec_item or str(cwd) != row["workspace"]:
                raise ValueError("Invalid spec verifier inputs")
            spec_paths = verification_inputs(spec_item)
            spec_before = await asyncio.to_thread(observe_check_inputs, cwd, spec_item["inputs"], spec_paths)
            if await asyncio.to_thread(jobs.cancelled, job_id):
                jobs.finish(job_id, "cancelled", detail="The supervisor stopped before the spec verifier started.")
                return
        except (OSError, ValueError):
            jobs.finish(job_id, "failed", detail="Could not prepare the approved spec verifier inputs.")
            return
    seconds = row["seconds"]
    timeout_detail = f"Command reached its {seconds}-second timeout."
    if row["terminal"]:
        from wairu.sessions.job_terminal import run_terminal

        task = asyncio.create_task(run_terminal(
            jobs, job_id, command, cwd=cwd, timeout_seconds=row["seconds"], output=output,
            on_process_sample=observe_process_sample,
        ))
    else:
        if (deadline := row["absolute_deadline"]) is not None and (remaining := deadline - time.time()) < seconds:
            seconds = remaining
            timeout_detail = "Command reached the recorded turn deadline."
            if seconds <= 0:
                jobs.finish(job_id, "timed_out", detail="The recorded turn deadline elapsed before execution.")
                return
        token = shell_output_sink.set(output)
        try:
            task = asyncio.create_task(run_local_command(
                command, cwd=cwd, timeout_seconds=seconds, output_limit=0,
                termination_grace=0 if spec_item is not None else 0.5,
                on_started=arm_detach if 0 < detach_after < row["seconds"] else None,
                on_usage=observe_command_usage if spec_item is not None else None,
                on_process_sample=observe_process_sample,
                shell_executable=shell_executable,
            ))
        finally:
            shell_output_sink.reset(token)
    try:
        while not task.done():
            await asyncio.wait((task,), timeout=0.1)
            output.flush()
            if not task.done() and await asyncio.to_thread(jobs.cancelled, job_id):
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                output.flush()
                jobs.finish(job_id, "cancelled", detail="The supervisor stopped the command.",
                            resource_usage=command_usage if spec_item is not None else _waited_child_usage())
                return
            if not task.done() and started_at is not None and (elapsed := loop.time() - started_at) >= detach_after:
                if elapsed < row["seconds"]:
                    await asyncio.to_thread(jobs.detach_at_deadline, job_id)
                started_at = None
            if not task.done() and pending_process_sample is not None:
                sample, pending_process_sample = pending_process_sample, None
                await asyncio.to_thread(jobs.publish_process_sample, job_id, sample)
        result = task.result()
        usage = command_usage if spec_item is not None else _waited_child_usage()
        if output.failed:
            jobs.finish(job_id, "failed", returncode=None if result["timed_out"] else result["returncode"],
                        detail="Output storage failed after the command started.", resource_usage=usage)
        else:
            edit_inputs = None
            if edit_plan is not None:
                edit_inputs = {"plan_sha256": contract_digest(edit_plan), "before": before_edits,
                               "after": await asyncio.to_thread(observe_verifier_edit_plan, cwd, edit_plan)}
            spec_observations = None
            if spec_item is not None:
                spec_after = await asyncio.to_thread(observe_check_inputs, cwd, spec_item["inputs"], spec_paths)
                spec_observations = {
                    "item_sha256": contract_digest(spec_item), "inputs": {"before": spec_before, "after": spec_after},
                    "tasks_sha256": await asyncio.to_thread(observe_verified_tasks, cwd, spec_item),
                }
            if result["timed_out"]:
                jobs.finish(job_id, "timed_out", detail=timeout_detail,
                            resource_usage=usage, verifier_edit_inputs=edit_inputs,
                            spec_verifier_observations=spec_observations)
            else:
                jobs.finish(job_id, "exited", returncode=result["returncode"], resource_usage=usage,
                            verifier_edit_inputs=edit_inputs, spec_verifier_observations=spec_observations)
    except (OSError, ValueError):
        jobs.finish(job_id, "failed", detail="The supervisor could not complete local execution.")
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def main():
    directory, *scope, job_id = sys.argv[1:]
    jobs = ProcessJobs.for_worker(Path(directory))
    foreground_launch_at, dispatched_at, claim_deadline, wait_seconds = None, None, None, 0
    if scope:
        if len(scope) == 2:
            dispatched_at, foreground_launch_at = map(float, scope)
        else:
            foreground_launch_at, = map(float, scope)
        wait_seconds = jobs.foreground_start_wait(job_id, foreground_launch_at, dispatched_at=dispatched_at)
        if wait_seconds is None or wait_seconds <= 0:
            return
        claim_deadline = time.monotonic() + wait_seconds
    with suppress(CoordinatorBusy), jobs.worker_lease(job_id, wait_seconds=wait_seconds):
        if row := jobs.begin(job_id, foreground_launch_at=foreground_launch_at,
                             dispatched_at=dispatched_at, claim_deadline=claim_deadline):
            with jobs.output_connection() as connection:
                asyncio.run(supervise(jobs, job_id, row, connection))


if __name__ == "__main__":
    main()
