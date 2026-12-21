"""Versioned, one-way output for a single headless CLI invocation."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import sys
import time
from contextlib import contextmanager, redirect_stdout, suppress
from functools import partial

from wairu.sessions.coding_program_contract import EXIT_PROGRAM_APPROVAL_REQUIRED
from wairu.sessions.context_retry_evidence import project_context_retry_stop
from wairu.sessions.headless_compaction import (
    FOREGROUND_TOKENIZER_FALLBACK_EVENTS, HEADLESS_COMPACTION_EVENT, INTERACTIVE_COMPACTION_EVENT,
    ROLLING_SKIP_EVENTS, ROLLING_TOKENIZER_FALLBACK_REASONS, WORKER_COMPACTION_EVENT, WORKER_TOKENIZER_FALLBACK_EVENT,
)
from wairu.sessions.headless_prompt import HEADLESS_PROMPT_EVENT, headless_recall_summary
from wairu.sessions.live_response import VisibleResponse
from wairu.sessions.process_jobs import FOREGROUND_STARTUP_FIELDS
from wairu.sessions.process_usage import recorded_shell_usage
from wairu.sessions.recorded_provider import live_model_activity, provider_activity_fields
from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED
from wairu.sessions.required_edits import EXIT_REQUIRED_EDIT_MISSING
from wairu.sessions.response_schema import EXIT_INVALID_RESPONSE
from wairu.sessions.turn_findings import EXIT_REQUIRED_FINDINGS_MISSING
from wairu.sessions.test_output import observed_test_output
from wairu.sessions.tool_outcomes import (
    EXIT_OUTPUT_TRUNCATED,
    EXIT_TOOL_REJECTED,
    EXIT_TOOL_STALLED,
    feedback_offload_metadata,
    shell_result_summary,
    source_range_summary,
    tool_error_summary,
    tool_outcome_ok,
    tool_outcome_status,
)
from wairu.sessions.tool_stall import ToolStallFrames
from wairu.sessions.trace_context import context_pressure_fields
from wairu.sessions.turn_pausing import EXIT_HEADLESS_PAUSED

logger = logging.getLogger(__name__)


@contextmanager
def jsonl_stdout(*, write_frames=True):
    """Keep stdout frames intact even when a plugin or hook writes to fd 1."""
    stdout = sys.stdout
    try:
        fd = stdout.fileno()
    except (AttributeError, OSError, ValueError):
        fd = None
    if fd != 1:
        with redirect_stdout(sys.stderr):
            yield HeadlessJsonl(stdout if write_frames else None)
        return

    stdout.flush()
    output = os.fdopen(os.dup(fd), "w", encoding="utf-8", newline="\n")
    try:
        os.dup2(2, fd)
        try:
            with redirect_stdout(sys.stderr):
                yield HeadlessJsonl(output if write_frames else None)
        finally:
            stdout.flush()
            os.dup2(output.fileno(), fd)
    finally:
        with suppress(BrokenPipeError):
            output.close()


class _ShellProgress:
    """Measure pipe activity without rendering or buffering command output."""

    BYTE_SAMPLE_INTERVAL = 1.25

    def __init__(self, emit):
        self.emit = emit
        self.started = time.monotonic()
        self.output_bytes = {1: 0, 2: 0}
        self.timer = None
        self._tick()

    def append(self, descriptor, data):
        self.output_bytes[descriptor] += len(data)

    def _sample(self, state, **fields):
        self.emit(state=state, output_basis="received", stdout_bytes=self.output_bytes[1],
                  stderr_bytes=self.output_bytes[2], elapsed_ms=int((time.monotonic() - self.started) * 1000),
                  **fields)

    def _tick(self, **fields):
        self._sample("capturing", **fields)
        self.timer = asyncio.get_running_loop().call_later(self.BYTE_SAMPLE_INTERVAL, self._tick)

    def observe_process_sample(self, sample):
        if self.timer is not None:
            self.timer.cancel()
            self._tick(process_sample=sample)

    def finish(self, resource_usage=None):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
            self._sample("capture_ended", **({"resource_usage": resource_usage} if resource_usage else {}))


class _ModelProgress:
    """Sample a slow native request without sending its prompt or response."""

    def __init__(self, emit, started_ns):
        self.emit = emit
        self.started_ns = started_ns
        self.fields = {}
        self.first_visible_ms = None
        self.last_payload_ns = None
        self.route_wait_fields = None
        self.route_wait_started_ns = None
        self.sampled = False
        self.timer = asyncio.get_running_loop().call_later(1, self._tick)

    def observe(self, summary):
        fields = provider_activity_fields(summary)
        prior = self.fields.get("stream_activity", {})
        if fields.get("observed_routes") != self.fields.get("observed_routes"):
            prior = {}
            self.last_payload_ns = None
        current = fields.get("stream_activity", {})
        if any(current.get(key, 0) > prior.get(key, 0) for key in (
            "reasoning_chunks", "tool_call_chunks", "text_chunks", "usage_chunks",
        )):
            self.last_payload_ns = time.monotonic_ns()
        self.fields = fields

    def first_visible(self, elapsed_ns):
        self.first_visible_ms = elapsed_ns // 1_000_000

    def route_wait(self, instance, model, state):
        now = time.monotonic_ns()
        if state == "queued":
            self.route_wait_started_ns = now
        self.route_wait_fields = {
            "state": state, "instance": instance, "model": model,
            "wait_ms": (now - self.route_wait_started_ns) // 1_000_000,
        }

    def _sample(self, state):
        now = time.monotonic_ns()
        fields = dict(self.fields)
        if self.first_visible_ms is not None:
            fields["first_visible_ms"] = self.first_visible_ms
        if self.last_payload_ns is not None:
            fields["since_payload_ms"] = (now - self.last_payload_ns) // 1_000_000
        activity = live_model_activity(fields, visible_text=self.first_visible_ms is not None)
        if self.route_wait_fields is not None:
            fields["route_wait"] = self.route_wait_fields
            if self.route_wait_fields["state"] == "queued":
                activity = "waiting_for_route"
                fields["route_wait"] = {**self.route_wait_fields,
                                        "wait_ms": (now - self.route_wait_started_ns) // 1_000_000}
        self.emit(state=state, elapsed_ms=(now - self.started_ns) // 1_000_000,
                  activity=activity, **fields)

    def _tick(self):
        self.sampled = True
        self._sample("waiting")
        self.timer = asyncio.get_running_loop().call_later(1, self._tick)

    def finish(self):
        self.timer.cancel()
        if self.sampled or "failure" in self.fields:
            self._sample("wait_ended")


class HeadlessJsonl:
    def __init__(self, output):
        self.output = output
        self.seq = 0
        self.turn_id = None
        self.payload = None
        self.state = None
        self.detail = None
        self.recovery = None
        self.pool_cooldown = {}
        self.provider_failure = None
        self.startup_failure = None
        self.program_approval = None
        self.cancellation = None
        self.pause = None
        self.replayed = False
        self.broken = False
        self.attempt = None
        self.visible = VisibleResponse()
        self._worker_requests = {}
        self._worker_stalls = {}
        self.coding_frames = CodingFrames(self.emit)

    @property
    def publishes_frames(self):
        return self.output is not None

    def emit(self, kind, **fields):
        if self.broken or not self.publishes_frames:
            return
        self.seq += 1
        frame = {"version": 1, "seq": self.seq, "type": kind, **fields}
        if self.turn_id is not None:
            frame["turn_id"] = self.turn_id
        try:
            self.output.write(json.dumps(frame, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n")
            self.output.flush()
        except OSError:
            self.broken = True
            print("Error: could not write the headless JSONL stream", file=sys.stderr)

    def result_fields(self, exit_code):
        statuses = {
            0: "ok", 3: "provider_unavailable", EXIT_INVALID_RESPONSE: "invalid_response",
            EXIT_TOOL_STALLED: "stalled",
            EXIT_TOOL_REJECTED: "invalid_tool_proposal",
            EXIT_OUTPUT_TRUNCATED: "incomplete",
            EXIT_REQUIRED_CHECK_FAILED: "required_check_failed",
            EXIT_REQUIRED_EDIT_MISSING: "required_edit_missing",
            EXIT_REQUIRED_FINDINGS_MISSING: "required_findings_missing",
            EXIT_PROGRAM_APPROVAL_REQUIRED: "approval_required", 130: "interrupted",
        }
        fields = {"status": statuses.get(exit_code, "error"), "exit_code": exit_code}
        if exit_code == 1 and self.state is not None:
            fields.update(status="unsettled", state=self.state,
                          **({"detail": self.detail} if self.detail else {}),
                          **({"recovery": self.recovery} if self.recovery else {}), **self.pool_cooldown)
        if exit_code == 1 and self.startup_failure is not None:
            fields.update(status="configuration_error", **self.startup_failure)
        if exit_code == 3 and self.provider_failure is not None:
            fields.update(self.provider_failure)
        if self.payload is not None and (exit_code in (
            0, 1, EXIT_INVALID_RESPONSE, EXIT_TOOL_STALLED, EXIT_TOOL_REJECTED, EXIT_OUTPUT_TRUNCATED,
            EXIT_REQUIRED_CHECK_FAILED, EXIT_REQUIRED_EDIT_MISSING, EXIT_REQUIRED_FINDINGS_MISSING,
        ) or (exit_code == 130 and self.cancellation is None)):
            fields.update(result=self.payload, replayed=self.replayed)
        if exit_code == EXIT_PROGRAM_APPROVAL_REQUIRED:
            fields["approval"] = self.program_approval
        if exit_code == 130 and self.cancellation is not None:
            fields.update(status="cancelled", cancellation=self.cancellation, replayed=self.replayed)
        if exit_code == EXIT_HEADLESS_PAUSED and self.pause is not None:
            fields.update(status="paused", pause=self.pause)
        return fields

    def finish(self, exit_code, **fields):
        self.emit("result", **self.result_fields(exit_code), **fields)
        return 1 if self.broken and exit_code == 0 else exit_code

    def run(self, command, *, resume, **options):
        mode = "preview" if options.get("preview_context") else "resume" if resume else "print"
        self.emit("start", mode=mode)
        return self.finish(self.execute(command, **options))

    def execute(self, command, **options):
        from wairu.sessions.recorded_provider import observe_request_activity

        try:
            with observe_request_activity(self.model_request_activity, accounting_wait=self.accounting_wait):
                return command(**options, stream=self)
        except KeyboardInterrupt:
            print("Interrupted", file=sys.stderr)
            return 130
        except Exception:
            logger.exception("Headless run could not finish")
            print("Error: headless run could not finish", file=sys.stderr)
            return 1

    def token(self, delta):
        if visible := self.visible.feed(delta):
            for offset in range(0, len(visible), 4096):
                self.emit("response.delta", attempt_at=self.attempt, text=visible[offset:offset + 4096])

    def tool_activity(self, name, arguments, status, *, progress_only=False):
        if status == "progress":
            fields = {key: arguments[key] for key in ("step", "call_id", "progress", "total", "effect_at") if key in arguments}
            self.emit("tool.progress", name=name, replayed=False, **fields)
        elif not progress_only:
            if status == "start":
                self.visible = VisibleResponse()
            self.emit("tool.activity", name=name, status=status,
                      **({"source_ranges": arguments["source_ranges"]} if "source_ranges" in arguments else {}))

    def tool_outcome(self, outcome):
        self.emit("tool.activity", status=tool_outcome_status(outcome), **outcome)

    def _shell_progress(self, step, call_id, effect_at, **fields):
        self.emit("tool.shell_progress", name="run_command", step=step, call_id=call_id,
                  effect_at=effect_at, replayed=False, **fields)

    def start_shell_output(self, _receipts, step, effect_at, call_id):
        return _ShellProgress(partial(self._shell_progress, step, call_id, effect_at))

    def foreground_shell_progress(self, step, call_id, effect_at, job, elapsed_ms):
        self._shell_progress(step, call_id, effect_at, output_basis="retained", job_id=job["id"],
                             state=job["state"], attachment=job["attachment"], elapsed_ms=elapsed_ms,
                             stdout_bytes=job["stdout_bytes"], stderr_bytes=job["stderr_bytes"],
                             **{field: job[field] for field in ("resource_usage", "process_sample", *FOREGROUND_STARTUP_FIELDS)
                                if field in job})

    def _model_activity_emitter(self, kind, receipts, step, attempt_at):
        if receipts.category not in ("coding", "swarm-turn"):
            return None
        fields = {"step": step, "attempt_at": attempt_at, "replayed": False}
        if receipts.category == "swarm-turn":
            kind = f"swarm.{kind}"
            worker = receipts.worker
            fields.update(batch_id=worker.batch, ordinal=worker.member, generation=worker.generation,
                          stream_origin=worker.origin, worker_turn_id=receipts.id, iteration=receipts.iteration)
        return partial(self.emit, kind, **fields)

    def model_request_activity(self, receipts, step, attempt_at, started_ns):
        if emit := self._model_activity_emitter("model.progress", receipts, step, attempt_at):
            return _ModelProgress(emit, started_ns)

    def accounting_wait(self, receipts, step, attempt_at):
        if emit := self._model_activity_emitter("model.accounting_wait", receipts, step, attempt_at):
            emit()

    def replay(self, turn):
        with turn.journal.transaction() as db:
            db.execute("BEGIN")
            for event in turn.journal.replay_in(db, turn.workspace, turn.category, turn.id, through=turn.tail):
                kind, body, at = event["kind"], event["body"], event["seq"]
                self.receipt(turn.id, kind, body, at, replayed=True)
                effect = (body.get("proof") or {}).get("swarm") if kind == "effect.started" else None
                if effect:
                    from wairu.sessions.swarm_timeline import replay_coding_swarm_in

                    batch = effect["batch"]
                    try:
                        for worker, iteration, generation, name, data, sequence in replay_coding_swarm_in(db, turn, effect):
                            if worker is None:
                                self.swarm_receipt(batch, name, data, sequence, replayed=True)
                            else:
                                self.worker_receipt(worker, iteration, worker.turn_id(iteration), name, data, sequence,
                                                    replayed=True, generation=generation)
                    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error):
                        self.emit("swarm.replay_unavailable", batch_id=batch, parent_at=at, replayed=True)

    def swarm_receipt(self, batch_id, kind, body, at, *, replayed=False):
        origin = {"batch_id": batch_id, "at": at, "generation": body["generation"], "replayed": replayed}
        if kind == "batch.opened":
            self.emit("swarm.batch.opened", members=len(body["items"]), **origin)
        elif kind == "batch.resumed":
            self.emit("swarm.batch.resumed", ordinals=body["ordinals"], **origin)
        elif kind == "batch.closed":
            self.emit("swarm.batch.closed", state=body["state"], **origin)
        elif kind == "member.started":
            self.emit("swarm.member.started", ordinal=body["ordinal"], stream_origin=body.get("stream_origin"), **origin)
        elif kind == "member.result":
            result = body["result"]
            self.emit("swarm.member.settled", ordinal=body["ordinal"], ok=result["ok"],
                      cancelled=result.get("cancelled", False), timed_out=result.get("timed_out", False),
                      iterations=result["iterations"], usage=result["usage"], **origin,
                      **({"output_truncated": True} if result.get("output_truncated") else {}))

    def worker_receipt(self, worker, iteration, turn_id, kind, body, at, *, replayed=False, generation=None):
        origin = {
            "batch_id": worker.batch, "ordinal": worker.member, "generation": generation or worker.generation,
            "stream_origin": worker.origin, "worker_turn_id": turn_id, "iteration": iteration,
            "at": at, "replayed": replayed,
        }
        step = body.get("step")
        key = (turn_id, step)
        attempt_at = body.get("attempt_sequence") or self._worker_requests.get(key)
        stall = self._worker_stalls.get(turn_id)
        if kind == "turn.opened":
            self._worker_stalls[turn_id] = ToolStallFrames()
            carry = body.get("finding_carry")
            self.emit("swarm.turn.opened", **origin, **({"retained_findings": len(carry["accepted"])} if carry else {}))
        elif kind == "turn.closed":
            self._worker_stalls.pop(turn_id, None)
            if evidence := body.get("read_evidence"):
                from wairu.sessions.swarm_evidence import read_evidence_summary

                self.emit("swarm.reads.checked", **origin, **read_evidence_summary(evidence))
            if findings := body.get("finding_evidence"):
                from wairu.sessions.swarm_findings import finding_progress

                self.emit("swarm.findings.checked", **origin, **finding_progress(findings))
            closure = {key: body[key] for key in ("tool_round_limit_reached", "output_truncated", "tool_stop") if key in body}
            if "tool_round_limit_reached" in closure or "output_truncated" in closure:
                self.emit("swarm.turn.closed", **origin, **closure)
        elif kind == "context.pressure":
            self.emit("swarm.context.pressure", **origin, **context_pressure_fields(body))
        elif kind == WORKER_COMPACTION_EVENT:
            self.emit(f"swarm.{kind}", step=step, **origin, **context_pressure_fields(body))
        elif kind == WORKER_TOKENIZER_FALLBACK_EVENT:
            reason = body.get("reason")
            if isinstance(reason, str) and reason in ROLLING_TOKENIZER_FALLBACK_REASONS:
                self.emit(f"swarm.{kind}", step=step, **origin, reason=reason)
        elif kind == "attempt.started":
            self._worker_requests[key] = at
            self.emit("swarm.model.started", step=step, **origin, **_context_links(body),
                      **(stall.synthesis(step) if stall else {}))
        elif kind == "tools.stalled":
            if stall is None:
                stall = self._worker_stalls[turn_id] = ToolStallFrames()
            self.emit("swarm.tools.stalled", **origin, **stall.stop(body, at))
        elif kind == "attempt.not_sent":
            self.emit("swarm.model.preflight_refused", step=step, attempt_at=attempt_at, **origin, **{
                name: body[name] for name in ("required_input_tokens", "available_input_tokens", "context_source")
                if name in body
            })
        elif kind in {"attempt.settled", "attempt.reconciled"}:
            if stall is None and body["calls"]:
                stall = self._worker_stalls[turn_id] = ToolStallFrames()
            if stall:
                stall.proposal(step, at, attempt_at, len(body["calls"]))
            self.emit("swarm.model.settled", step=step, attempt_at=attempt_at, recovered=kind == "attempt.reconciled",
                      **origin, **_observations(body, "worker_context_observation"))
            if rejected := body.get("tool_rejection"):
                self.emit("swarm.tools.rejected", step=step, attempt_at=attempt_at, **origin, **rejected)
            for call in body["calls"]:
                self.emit("swarm.tool.proposed", step=step, call_id=call["id"], name=call["name"],
                          attempt_at=attempt_at, **origin)
        elif kind == "feedback.compacted":
            self.emit("swarm.context.feedback_compacted", step=step, projected_results=len(body["feedback"]), **origin)
        elif kind == "effect.started":
            self.emit("swarm.tool.started", step=step, call_id=body["call_id"], **origin)
        elif kind == "tool.result":
            result = body["result"]
            if stall:
                stall.result(step, at, result, body["executed"])
            self.emit("swarm.tool.settled", step=step, call_id=result["call_id"], name=result["tool_name"],
                      executed=body["executed"], ok=tool_outcome_ok(result["tool_name"], result), **origin,
                      **tool_error_summary(result), **recorded_shell_usage(body),
                      **source_range_summary(result["tool_name"], result),
                      **(observed_test_output(result["tool_name"], result) if body["executed"] else {}))

    def receipt(self, turn_id, kind, body, at, *, replayed=False):
        self.turn_id = turn_id
        if kind == "attempt.started" and not replayed:
            self.attempt = at
            self.visible = VisibleResponse()
        self.coding_frames.receipt(kind, body, at, replayed=replayed)


def _observations(body, context_field):
    return {output: body[receipt] for output, receipt in (
        ("finish_reason", "buffered_finish_reason"), ("finish_reason", "stream_finish_reason"),
        ("usage", "model_usage"), ("context", context_field),
    ) if receipt in body}


def _context_links(body):
    return {field: body[field] for field in ("pressure_sequence", "rolling_cut_sequence", "instruction_sequence", "context_retry_sequence",
                                            "context_handoff_sequence",
                                            "headless_prompt_sequence", "findings_repair_sequence", "worker_synthesis")
            if body.get(field) is not None}


QUESTION_REQUEST_EVENTS = ("question.requested", "question.form.requested")
QUESTION_RESOLUTION_EVENTS = ("question.resolved", "question.form.resolved")


class CodingFrames:
    """Project durable coding receipts without including their private bodies."""

    def __init__(self, emit):
        self.emit = emit
        self._legacy_steps = {}
        self._request_starts = {}
        self._tool_stall = ToolStallFrames()
        self._pin_task = False
        self._headless_review = False
        self._headless_questions = False
        self._question_starts = {}

    def receipt(self, kind, body, at, *, replayed=False):
        origin = {"at": at, "replayed": replayed}
        if kind == "turn.opened":
            route = body.get("headless_route")
            self._pin_task = body.get("pin_task") is True
            self._headless_review = body.get("headless_review") is True
            self._headless_questions = body.get("headless_questions") is True
            self.emit("turn.opened", **origin, **({"route": route["choice"]} if route else {}),
                      **({"repair_source": body["headless_repair_source"]} if "headless_repair_source" in body else {}),
                      **({"revisioned_file_reads": True} if body.get("revisioned_file_reads") is True
                         or body.get("repair_revisioned_reads") is True else {}),
                      **{key: True for key in ("pin_task", "offload_shell_feedback", "headless_steering", "headless_cancellation",
                                              "headless_pause", "headless_review", "headless_questions")
                         if body.get(key) is True})
        elif kind in ("turn.cancelled", "turn.paused"):
            self.emit(kind, **origin, command_id=body["command_id"], requested_at=body["at"])
        elif kind == "turn.resumed":
            self.emit(kind, **origin, command_id=body["command_id"], pause_seq=body["pause_seq"])
        elif kind == "program.admitted":
            profile = body["profile"]
            self.emit("program.admitted", available=profile is not None, bindings=profile["bindings"] if profile else [],
                      **origin)
        elif kind == "tools.stalled":
            self.emit(kind, **origin, **self._tool_stall.stop(body, at))
        elif kind == "edit.read_recovery":
            if targets := body.get("targets"):
                sources = {"file_count": len(targets), "source_result_sequences": list(dict.fromkeys(
                    row["result_sequence"] for row in targets
                ))}
            else:
                sources = {"result_sequence": body["result_sequence"]}
            self.emit(kind, **origin, **sources, step=body["step"], reason=body.get("reason", "repeated_reads"))
        elif kind == "edit.read_recovery.refreshed":
            self.emit(kind, **origin, step=body["step"], reservation_sequence=body["reservation_sequence"],
                      file_count=len(body["sources"]))
        elif kind == "turn.closed" and "local_tool_stop_at" in body:
            self.emit("tools.stall_closed", tool_stall_at=body["local_tool_stop_at"], **origin)
        elif kind == "response.repair_requested":
            self.emit(kind, step=body["step"], reason=body["reason"], **origin,
                      **({"format": "json_schema"} if "response_format" in body else {}))
        elif kind == "findings.repair_requested":
            self.emit(kind, step=body["step"], draft_sequence=body["draft_sequence"], issues=body["issues"], **origin)
        elif kind in {"check.checkpoint", "check.reminder"}:
            if kind == "check.reminder" and "tool_stall_at" in body:
                self._tool_stall.verification(body["step"], body["tool_stall_at"])
            self.emit(kind, **{key: body[key] for key in
                               ("step", "after_rounds", "ready_result_sequence", "tool_stall_at", "independent",
                                "before_completion", "after_required_edits")
                               if key in body},
                      **({"ready_files_observed": len(body["ready_files"])} if "ready_files" in body else {}),
                      **({"ready_edits_observed": len(body["ready_edits"])} if "ready_edits" in body else {}),
                      **origin)
        elif kind == "check.finish":
            self.emit(kind, step=body["step"], result_sequence=body["result_sequence"], **origin)
        elif kind == "check.local_fallback":
            step, call = body["step"], body["call"]
            self.emit(kind, step=step, model_result_sequence=body["model_result_sequence"], **origin)
            self._legacy_steps[call["id"]] = step
            self.emit("tool.proposed", step=step, call_id=call["id"], name=call["name"],
                      source="local_verifier", **origin)
        elif kind == "check.repair_needed":
            self.emit(kind, step=body["step"], result_sequence=body["result_sequence"],
                      unconfirmed_edit_count=sum(row["state"] != "after" for row in body["inputs"]), **origin)
        elif kind == "attempt.started":
            self._request_starts[body["step"]] = at
            unconfirmed = sum(row["state"] != "after" for row in body.get("check_summary_inputs", ()))
            self.emit("model.started", step=body["step"], **origin, **_context_links(body),
                      **self._tool_stall.synthesis(body["step"]),
                      **({"unconfirmed_edit_count": unconfirmed} if unconfirmed else {}),
                      **({"http_read_timeout": body["http_read_timeout"]} if "http_read_timeout" in body else {}),
                      **({"steering_count": len(body["steering"])} if body.get("steering") else {}),
                      **({"task_pinned": True} if self._pin_task and body["step"] > 0 else {}))
        elif kind in ("context.pressure", HEADLESS_COMPACTION_EVENT, INTERACTIVE_COMPACTION_EVENT, *ROLLING_SKIP_EVENTS):
            self.emit(kind, **origin, **context_pressure_fields(body),
                      **({"step": body["step"]} if kind != "context.pressure" else {}))
        elif kind in FOREGROUND_TOKENIZER_FALLBACK_EVENTS:
            reason = body.get("reason")
            if isinstance(reason, str) and reason in ROLLING_TOKENIZER_FALLBACK_REASONS:
                self.emit(kind, **origin, step=body["step"], reason=reason)
        elif kind == HEADLESS_PROMPT_EVENT and (recall := headless_recall_summary(body)) is not None:
            self.emit("context.memory_recall", **origin, **recall)
        elif kind == "attempt.not_sent":
            self.emit("model.preflight_refused", **origin, **self._request_link(body), **{
                key: body[key] for key in ("step", "required_input_tokens", "available_input_tokens", "context_source")
                if key in body
            })
        elif kind == "feedback.compacted":
            self.emit("context.feedback_compacted", step=body["step"], projected_results=len(body["feedback"]), **origin)
        elif kind == "feedback.offloaded" and (offload := feedback_offload_metadata(body)):
            self.emit("context.feedback_offloaded", step=body["step"], **origin, **offload)
        elif kind == "attempt.throttled_retry":
            self.emit("model.retry_scheduled", step=body["step"], status_code=429,
                      retry_at_ms=body["retry_at_ms"], previous_attempt=body["attempt_sequence"], **origin,
                      **({"held_attempt": body["held_attempt"]} if "held_attempt" in body else {}))
        elif kind == "attempt.idle_retry":
            self.emit("model.retry_scheduled", step=body["step"], reason="stream_idle",
                      previous_attempt=body["attempt_sequence"], possible_additional_charge=True, **origin)
        elif kind == "attempt.buffered_unsent_retry":
            self.emit("model.retry_scheduled", step=body["step"], reason="buffered_unsent",
                      previous_attempt=body["attempt_sequence"], request_not_sent=True,
                      transport_scope=body["transport_scope"], **origin)
        elif kind == "attempt.pool_input_refused":
            proof = body["rejection"]
            fields = ("provider", "instance", "model", "input_tokens", "input_limit", "counted_input_tokens", "preparation_source")
            self.emit("model.pool_input_refused", step=body["step"], **origin, **self._request_link(body),
                      request_not_sent=True, **{key: proof[key] for key in fields if key in proof})
        elif kind == "attempt.pool_cooldown":
            self.emit("model.pool_cooldown", **origin, attempt_at=body["attempt_sequence"], status_code=429,
                      target=body["target"], until_ms=body["until_ms"])
        elif kind == "attempt.context_rejected":
            proof = body["rejection"]
            measures = ("input_tokens", "input_bytes", "context_window", "reserved_tokens", "input_limit", "api",
                        "counted_input_tokens", "image_count", "image_encoded_bytes", "offload_count", "preparation_source")
            self.emit("model.context_rejected", step=body["step"], **origin, **self._request_link(body),
                      **{key: proof[key] for key in measures if key in proof},
                      **({"pool_refusal_at": body["pool_refusal_sequence"]} if "pool_refusal_sequence" in body else {}),
                      **({"request_not_sent": True} if body.get("request_not_sent") else {}))
        elif kind == "context.retry.prepared":
            projection = ("target" if "target" in body else "active_history" if "active_handoff" in body else
                          "history" if "handoff" in body else "feedback")
            self.emit("model.context_retry_prepared", step=body["step"],
                      rejection_at=body["rejection_sequence"],
                      projection=projection, **origin, **context_pressure_fields(body.get("active_handoff", body)),
                      **({"feedback_calls": len(body["feedback"])} if projection != "feedback" and "feedback" in body else {}))
        elif kind == "context.retry.stopped":
            self.emit("model.context_retry_stopped", step=body["step"],
                      **project_context_retry_stop(body.get("code"), body.get("reason"), not_sent=body.get("not_sent")),
                      **origin,
                      **({"attempt_at": body["attempt_sequence"]} if "attempt_sequence" in body else {}))
        elif kind in {"attempt.settled", "attempt.reconciled"}:
            step = body["step"]
            link = self._request_link(body)
            self._tool_stall.proposal(step, at, link.get("attempt_at"), len(body["calls"]))
            self.emit("model.settled", step=step, recovered=kind == "attempt.reconciled",
                      **({"truncated_tool_stream": True} if body.get("truncated_tool_stream") else {}),
                      **({"retry_truncated_tool_stream": True} if body.get("retry_truncated_tool_stream") else {}),
                      **origin, **link, **_observations(body, "context_observation" if "context_observation" in body else "headless_context_observation"))
            if rejected := body.get("tool_rejection"):
                self.emit("tools.rejected", step=step, **rejected, **origin, **link,
                          **({"boundary_repair": True} if body.get("boundary_argument_repair") else {}))
            for call in body["calls"]:
                self._legacy_steps[call["id"]] = step
                self.emit("tool.proposed", step=step, call_id=call["id"], name=call["name"],
                          **origin, **link)
        elif kind == "approval.requested":
            self.emit("tool.approval_requested", step=self._step(body, body["call_id"]), call_id=body["call_id"], **origin,
                      **({"request_id": body["request_id"]} if self._headless_review else {}))
        elif kind == "approval.decided":
            self.emit("tool.approval", step=self._step(body, body["call_id"]), call_id=body["call_id"],
                      approved=body["approved"], **origin,
                      **({"approval_source": body["source"]} if "source" in body else {}))
        elif self._headless_questions and kind in (*QUESTION_REQUEST_EVENTS, *QUESTION_RESOLUTION_EVENTS):
            question_id = body["question_id"]
            fields = {key: body[key] for key in ("question_id", "call_id", "step")}
            if kind in QUESTION_REQUEST_EVENTS:
                self._question_starts[question_id] = body["opened_at_ms"]
                fields["deadline_ms"] = body["deadline_ms"]
            else:
                fields["state"] = body["state"]
                if (started := self._question_starts.pop(question_id, None)) is not None:
                    fields["question_wait_ms"] = body["resolved_at_ms"] - started
            self.emit(kind, **origin, **fields)
        elif kind == "effect.started":
            proof = body.get("proof") or {}
            program, swarm = proof.get("program"), proof.get("swarm")
            self.emit(
                "tool.started", step=self._step(body, body["call_id"]), call_id=body["call_id"], **origin,
                **({"workflow_id": program["workflow"]} if program else {}),
                **({"batch_id": swarm["batch"]} if swarm else {}),
                **({"job_id": job} if (job := proof.get("foreground_job")) else {}),
            )
        elif kind in {"tool_hook.started", "tool_hook.settled"}:
            from wairu.sessions.hooks import valid_hook_outcome

            phase = body.get("phase")
            if phase not in ("pre_tool", "post_tool"):
                return
            if kind == "tool_hook.started":
                fields = {"source_at": body["source_sequence"]}
                event = "tool.hook.started"
            else:
                outcome = body.get("outcome")
                if not valid_hook_outcome(phase, outcome):
                    return
                fields = {"started_at": body["started_sequence"], **outcome}
                event = "tool.hook.settled"
            self.emit(event, step=body["step"], call_id=body["call_id"], phase=phase, **origin, **fields)
        elif kind == "tool.result":
            result = body["result"]
            step = self._step(body, result["call_id"])
            self._tool_stall.result(step, at, result, body["executed"])
            self.emit("tool.settled", step=step, call_id=result["call_id"],
                      name=result["tool_name"], executed=body["executed"],
                      ok=tool_outcome_ok(result["tool_name"], result), **origin,
                      **tool_error_summary(result), **source_range_summary(result["tool_name"], result),
                      **shell_result_summary(result["tool_name"], result), **recorded_shell_usage(body),
                      **(observed_test_output(result["tool_name"], result) if body["executed"] else {}))

    def _step(self, body, call_id):
        return body.get("step", self._legacy_steps.get(call_id))

    def _request_link(self, body):
        request = body.get("attempt_sequence") or self._request_starts.get(body["step"])
        return {"attempt_at": request} if request is not None else {}
