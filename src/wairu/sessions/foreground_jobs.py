"""Keep a foreground shell wait attached to one durable supervisor job."""

from __future__ import annotations

import asyncio
import re
import sqlite3
import time
from contextlib import suppress
from contextvars import ContextVar
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import contract_digest, drain_write
from wairu.sessions.local_process import last_output_lines
from wairu.sessions.process_jobs import (
    ACTIVE_JOB_STATES, PAGE_BYTES, RETAIN_BYTES, STREAMS, JobError, JobNotFound, ProcessJobs,
)
from wairu.sessions.required_check import ShellTestPolicy
from wairu.sessions.tool_artifacts import (
    RETENTION_SECONDS, WorkspaceOutputQuota, publish_snapshot, recover_snapshot, shell_snapshot_record,
)

FOREGROUND_EXIT_STATES = frozenset({"exited", "timed_out"})
_POLL_INTERVAL = 0.1


def format_foreground_job(job_id, observation=None):
    parts = ["Supervised shell job", job_id]
    if observation is None:
        return " · ".join((*parts, "supervisor observation unavailable"))
    parts.extend((observation["job_state"].replace("_", " "), observation["attachment"]))
    if "returncode" in observation:
        parts.append(f"exit {observation['returncode']}")
    elif "supervisor_exit_code" in observation:
        parts.append(f"supervisor exit {observation['supervisor_exit_code']} before command start")
    if used := observation.get("startup_retries_used"):
        parts.append(f"startup retries used {used}")
    parts.append(f"stdout {observation['stdout_bytes']:,} B, stderr {observation['stderr_bytes']:,} B")
    return " · ".join(parts)


async def stop_foreground_job(jobs, job_id, turn_id) -> None:
    """Stop the still-attached job and wait for the supervisor's outcome."""
    with suppress(JobNotFound):
        state = await asyncio.to_thread(jobs.stop, job_id, foreground_turn=turn_id)
        while state["attachment"] == "foreground" and state["state"] in ACTIVE_JOB_STATES:
            await asyncio.sleep(_POLL_INTERVAL)
            state = await asyncio.to_thread(jobs.foreground, job_id, turn_id)


def foreground_output_id(job_id, stream):
    return uuid5(NAMESPACE_URL, f"wairu:foreground-output:{job_id}:{stream}").hex


def valid_foreground_outputs(job_id, records):
    if not isinstance(records, dict) or not records or not records.keys() <= STREAMS.keys():
        return False
    for stream, record in records.items():
        if not isinstance(record, dict) or record.get("artifact_id") != foreground_output_id(job_id, stream):
            return False
        retained, observed = record.get("retained_bytes"), record.get("observed_bytes")
        offset = record.get("source_offset", 0)
        if (type(retained) is not int or not 1 <= retained <= RETAIN_BYTES or type(observed) is not int
                or type(offset) is not int or offset < 0 or observed != offset + retained
                or offset != max(0, observed - RETAIN_BYTES)
                or record.get("gap") != ("supervisor_retention" if offset else None)
                or type(record.get("expires_at")) is not int or record["expires_at"] <= 0
                or not isinstance(digest := record.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
                or not all(isinstance(record.get(key), str) and len(record[key]) <= 256 for key in ("head", "tail"))):
            return False
    return True


class ForegroundCommand:
    def __init__(self, jobs, job_id, turn_id, max_output, *, env, detach_after_seconds=0, pipefail=False, tail_lines=0,
                 capture_output=None, spill_minimum=None, capture_test_counts=False, capture_pytest_failures=False,
                 test_policy=ShellTestPolicy.STANDARD, defer_supervisor=False, verifier_edit_plan=None,
                 spec_verifier_item=None, require_attachment=False, absolute_deadline=None, workspace_shell=None,
                 python_verifier_diagnostics=None, capture_pytest_cases=False):
        self.jobs, self.job_id, self.turn_id = jobs, job_id, turn_id
        self.limit = max(0, min(PAGE_BYTES, max_output))
        self.detach_after_seconds = detach_after_seconds
        self.env = env
        self.pipefail = pipefail
        self.tail_lines = tail_lines
        self.capture_output = capture_output
        self.spill_minimum = spill_minimum
        self.capture_test_counts = capture_test_counts
        self.capture_pytest_failures = capture_pytest_failures
        self.capture_pytest_cases = capture_pytest_cases
        self.test_policy = test_policy
        self.defer_supervisor = defer_supervisor
        self.verifier_edit_plan = verifier_edit_plan
        self.verifier_edit_plan_sha256 = contract_digest(verifier_edit_plan) if verifier_edit_plan is not None else None
        self.spec_verifier_item = spec_verifier_item
        self.require_attachment = require_attachment
        self.absolute_deadline = absolute_deadline
        self.workspace_shell = workspace_shell
        self.python_verifier_diagnostics = python_verifier_diagnostics
        self.spec_verifier_item_sha256 = contract_digest(spec_verifier_item) if spec_verifier_item is not None else None
        self._shell_invocation = None
        self._startup_authority = None

    async def launch(self, command, timeout_seconds):
        admitted = await self._launch(
            self.jobs.start_shell, command, pipefail=self.pipefail, label="Shell command", workspace_shell=self.workspace_shell,
            timeout_seconds=timeout_seconds,
            job_id=self.job_id, foreground_turn=self.turn_id, detach_after_seconds=self.detach_after_seconds,
            env=self.env, defer_supervisor=self.defer_supervisor, verifier_edit_plan=self.verifier_edit_plan,
            spec_verifier_item=self.spec_verifier_item, require_attachment=self.require_attachment,
            absolute_deadline=self.absolute_deadline,
        )
        self._shell_invocation = command, self.pipefail
        return admitted

    async def recover(self, command, *, allow_launch, before_launch=None, automatic=False):
        pipefail = await self._launch(
            self.jobs.resume_foreground, self.job_id, self.turn_id, command,
            allow_launch=allow_launch, env=self.env, pipefail=self.pipefail, before_launch=before_launch,
            verifier_edit_plan_sha256=self.verifier_edit_plan_sha256,
            spec_verifier_item_sha256=self.spec_verifier_item_sha256, workspace_shell=self.workspace_shell,
            automatic=automatic,
        )
        self._shell_invocation = command, pipefail
        self._startup_authority = (command, before_launch) if allow_launch else None

    async def _launch(self, operation, *args, **kwargs):
        worker = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            await drain_write(asyncio.gather(worker, return_exceptions=True))
            await self.cancel()
            raise

    async def cancel(self):
        with suppress(JobError, OSError, sqlite3.Error):
            _, interrupted = await drain_write(stop_foreground_job(self.jobs, self.job_id, self.turn_id))
            if interrupted is not None:
                raise interrupted

    def inspect(self):
        return self.jobs.foreground(self.job_id, self.turn_id)

    async def collect(self, observe=None, *, before_start_retry=None):
        start = time.monotonic()
        last_state, next_sample = None, start
        last_sample_at = None
        while True:
            state = await asyncio.to_thread(self.inspect)
            if observe is not None:
                now = time.monotonic()
                phase = state["attachment"], state["state"]
                sample_at = state.get("process_sample", {}).get("at_ms")
                new_sample = sample_at is not None and sample_at != last_sample_at
                if phase != last_state or new_sample or now >= next_sample:
                    if new_sample:
                        last_sample_at = sample_at
                    else:
                        state.pop("process_sample", None)
                    observe(state, int((now - start) * 1000))
                    last_state, next_sample = phase, now + 1
            if state["attachment"] == "detached":
                reason = state.get("detach_reason")
                return {
                    "status": "detached", "job_id": self.job_id, "returncode": None,
                    **({"detach_reason": reason} if reason else {}),
                    "message": "The command continues under this job ID. Use read_job for output and the final exit status.",
                }
            if state["state"] == "unknown":
                if self._startup_authority is None or not state.get("startup_retries_remaining"):
                    raise JobError(state["detail"] or "The foreground command lost its supervisor. Its exit status is unknown.")
                command, before_launch = self._startup_authority
                if before_start_retry is not None:
                    await before_start_retry()
                await self.recover(command, allow_launch=True, before_launch=before_launch, automatic=True)
            elif state["state"] not in ACTIVE_JOB_STATES:
                return await asyncio.to_thread(self._terminal_result, state)
            await asyncio.sleep(_POLL_INTERVAL)

    def _terminal_result(self, state):
        status = state["state"]
        outputs, retain, clipped_streams = {}, [], []
        for stream in ("stdout", "stderr"):
            total = state[f"{stream}_bytes"]
            outputs[stream], clipped = self._tail(stream, total)
            if clipped:
                clipped_streams.append(stream)
            if clipped or self.spill_minimum is not None and total >= self.spill_minimum:
                retain.append(stream)
        if status != "exited" and state["detail"]:
            outputs["stderr"] = "\n".join(filter(None, (outputs["stderr"], state["detail"])))
        artifacts = self.capture_output(self.jobs, self.job_id, state, retain) if self.capture_output and retain else {}
        result = {
            "status": status, "job_id": self.job_id, **outputs, "timed_out": status == "timed_out",
            "returncode": state["returncode"] if status == "exited" else -1,
            **({"output_artifacts": artifacts} if artifacts else {}),
        }
        require_test_evidence = state.get("attachment_required") is True and result["returncode"] == 0
        returncode = result["returncode"]
        python_diagnostics = self.python_verifier_diagnostics if type(returncode) is int and returncode > 0 else None
        if (self.capture_test_counts or require_test_evidence or python_diagnostics or self.capture_pytest_cases) and status == "exited":
            from wairu.sessions.test_output import TEST_TAIL_BYTES, retain_test_observations, test_prefix_text, test_tail_text

            tails = {}
            for stream in clipped_streams:
                total = state[f"{stream}_bytes"]
                offset = max(0, total - TEST_TAIL_BYTES)
                try:
                    page, data = self.jobs.read(self.job_id, stream, offset, TEST_TAIL_BYTES)
                except (OSError, ValueError, sqlite3.Error) as exc:
                    if require_test_evidence:
                        raise JobError(f"The required verifier's {stream} evidence is unavailable.") from exc
                    continue
                complete = page["next_offset"] == total and len(data) == total - page["offset"]
                if require_test_evidence and (not complete or page["offset"] != offset):
                    raise JobError(f"The required verifier's {stream} evidence is no longer retained.")
                if complete:
                    tails[stream] = test_tail_text(data, page["offset"])
            result = retain_test_observations(
                result, tails, capture_pytest_failures=self.capture_pytest_failures,
                capture_pytest_cases=self.capture_pytest_cases,
                test_policy=self.test_policy,
            )
            if python_diagnostics:
                prefixes = {}
                for stream in clipped_streams:
                    try:
                        page, data = self.jobs.read(self.job_id, stream, 0, TEST_TAIL_BYTES)
                    except (OSError, ValueError, sqlite3.Error):
                        continue
                    if page["offset"] == 0:
                        prefixes[stream] = test_prefix_text(data, state[f"{stream}_bytes"])
                result = python_diagnostics(result, prefixes=prefixes, tails=tails)
        if self._shell_invocation is not None and status == "exited":
            from wairu.sessions.test_output import record_test_pipeline_exit

            command, pipefail = self._shell_invocation
            arguments = {"command": command, "output_tail_lines": self.tail_lines}
            result = record_test_pipeline_exit(result, arguments, pipefail=pipefail)
        return result

    def _tail(self, stream, total):
        if not total:
            return "", False
        guidance = "" if self.capture_output else " Use read_job for retained output."
        if not self.limit:
            text = (f"[{total} bytes omitted from the preview.]" if self.capture_output
                    else f"[{total} retained-output bytes. Use read_job to inspect them.]")
            return text, True
        offset = max(0, total - self.limit)
        page, data = self.jobs.read(self.job_id, stream, offset, self.limit)
        selected = last_output_lines(data, self.tail_lines, b"\n")
        body = selected.decode("utf-8", errors="replace")
        start = page["offset"] + len(data) - len(selected)
        if start:
            return f"[Showing bytes {start} to {page['next_offset']} of {total}.{guidance}]\n{body}", True
        return body, page["next_offset"] != total or len(data) != total - page["offset"]


def capture_foreground_output(turn, jobs, job_id, state, streams):
    """Publish the supervisor's retained suffix under the recorded shell effect."""
    if state.get("finished") is None:
        return {}
    try:
        captured = jobs.retained_foreground_streams(job_id, turn.id, streams)
    except (OSError, ValueError, sqlite3.Error):
        return {}
    records = {}
    expires = int(state["finished"]) + RETENTION_SECONDS
    quota = WorkspaceOutputQuota(turn.journal, turn.workspace)
    for stream, (start, total, data) in captured.items():
        artifact_id = foreground_output_id(job_id, stream)
        record = shell_snapshot_record(artifact_id, data, total, start, expires)
        try:
            if not recover_snapshot(turn.output_directory, record):
                publish_snapshot(turn.output_directory, record, data, quota)
        except (OSError, ValueError, sqlite3.Error):
            continue
        records[stream] = record
    return records


def retained_foreground_output(turn, job_id, record):
    """Resolve the original supervisor bytes for one settled artifact receipt."""
    stream = record["stream"]
    owner = turn.opened.get("parent_session") or f"headless-{turn.id}"
    jobs = ProcessJobs(turn.journal, turn.workspace, owner)
    try:
        snapshot = jobs.retained_foreground_streams(job_id, turn.id, (stream,)).get(stream)
    except (JobError, sqlite3.Error):
        raise FileNotFoundError("The original foreground output is unavailable") from None
    if snapshot is None:
        raise FileNotFoundError("The original foreground output is unavailable")
    start, total, data = snapshot
    if (start, total, len(data)) != (record.get("source_offset", 0), record["observed_bytes"], record["retained_bytes"]):
        raise ValueError("The retained foreground output range differs from its receipt")
    return data


foreground_command: ContextVar[ForegroundCommand | None] = ContextVar("foreground_command", default=None)
