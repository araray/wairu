"""SQLite checkpoints for recorded Darwin turns."""

from __future__ import annotations

import asyncio
import math
import re
import time
from functools import partial
from pathlib import Path
from uuid import UUID

from wairu.sessions.compiler_feedback import valid_compiler_locations
from wairu.sessions.conversation_index import INTERACTIVE_DARWIN_RECORDING, pending_interactive_darwin_in
from wairu.sessions.darwin_attempts import (
    INPUT_PREFLIGHT,
    NATIVE_INPUT,
    ambiguous_darwin_provider_failure,
    format_input_refusal,
    native_context_receipts,
    phase_input_limit,
    read_fly_attempts,
)
from wairu.sessions.darwin_edit_gate import (
    FOCUSED_CORRECTION, FOCUSED_DECLINE, REPAIR_EVIDENCE_LIMIT, REPAIR_FOCUS_AFTER, REPAIR_FOCUS_CONTINUE,
    REPAIR_FOCUS_CORRECTION, REPAIR_FOCUS_RETURN, REPAIR_FOCUS_SCHEMA, REPAIR_FOCUS_SETTLE, SETTLED_FOCUSED_DECLINE,
    approved_replacement_text, checkpoint_focused_decline, continue_after_focused_decline,
    correct_focused_rejection, edit_focus_after, refocus_after_repair_read,
    repair_evidence_limit, scope_focused_patch_schema,
    terminal_verifier_edit_images, terminal_verifier_edit_plan,
)
from wairu.sessions.darwin_history import (
    FINALIZE_RETRY_OPTION,
    HISTORY_RETRY_OPTION,
    RETRY_EXCERPT_FIELDS,
    RETRY_PRESERVE_FINDING_LINES,
    RETRY_PRESERVE_REPEATED_RESULTS,
    darwin_history_limits,
    preserve_repeated_retry_results,
    preserve_retry_finding_lines,
    retry_history_iterations,
)
from wairu.sessions.darwin_history_retry import (
    HISTORY_RETRY,
    HISTORY_RETRY_OF,
    SYNTHESIS_ADOPTED,
    SYNTHESIS_REASONS,
    SYNTHESIS_REPLY,
    rejection_receipt,
    valid_replacement_digest,
)
from wairu.sessions.darwin_native_timing import NATIVE_STREAM_TIMING, valid_native_stream_timing
from wairu.sessions.darwin_parent_spending import (
    PARENT_ATTEMPT, PARENT_POOL_RETRY, PARENT_REJECTION, PARENT_SPEND, POOL_INPUT_EXHAUSTED,
    check_pool_rejection, parent_pool_operator_status, pool_retry_candidates, validate_parent_rejection,
)
from wairu.sessions.darwin_read_observation import (
    READ_OBSERVATION,
    READ_POST_HOOK,
    observe_workspace_searches,
    read_observation_metadata,
    read_observation_limit,
    swarm_result_observation_limit,
    recover_read_decisions,
)
from wairu.sessions.darwin_response import DARWIN_RESPONSE_VERSION, INTERACTIVE_DARWIN_RESPONSE_VERSION, DarwinResponse
from wairu.sessions.darwin_stream import HEADLESS_NATIVE_PROMPT
from wairu.sessions.darwin_verifier_job import (
    CHECKPOINT_VERIFIER_JOB, EDIT_VERIFIER_JOB, TERMINAL_VERIFIER_JOB, VERIFIER_POST_HOOK, VERIFIER_PRE_HOOK,
    pending_verifier_job, valid_verifier_job, verifier_job_key,
)
from wairu.sessions.darwin_retry import (
    BUFFERED_SOURCE_BLOCK,
    BUFFERED_SOURCE_PIN,
    PINNED_DECISION_PHASES,
    REQUEST_PIN,
    RESEND_OF,
    RETRY_AUTHORIZATION,
    SHARED_PROVIDER_RETRY,
    STREAM_SOURCE_BLOCK,
    STREAM_SOURCE_PIN,
    TERMINAL_SOURCE_BLOCK,
    TERMINAL_SOURCE_PIN,
    discard_headless_request,
    headless_buffered_retry_limit,
    headless_stream_retry_limit,
    pin_headless_buffered_requests,
    pin_terminal_requests,
    terminal_retry_limit,
)
from wairu.sessions.darwin_shared_review import DARWIN_REVIEW_DECIDED, approval_display_state
from wairu.sessions.darwin_tool_lineage import DarwinToolLineage
from wairu.sessions.fly_checkpoint import FLY_DARWIN_ROUTE, FlyDarwinRoute
from wairu.sessions.journal import JournalConflict, JournalWriter, UninitializedJournal, contract_digest, default_journal
from wairu.sessions.required_edits import observe_edit_images, validate_final_verifier_edits
from wairu.sessions.trace_provider import valid_native_input
from wairu.sessions.turn_pausing import DARWIN_PAUSED, DARWIN_PAUSED_EVENT, DARWIN_RESUMED, DARWIN_RESUMED_EVENT, SHARED_DARWIN_PAUSE

DARWIN_RECORDING = "darwin-headless"
DARWIN_COORDINATION_RECORDING_VERSION = 2
DARWIN_COORDINATION_OBSERVATION_VERSION = 3
DARWIN_COORDINATION_HOOK_VERSION = 4
DARWIN_EDITOR_VERSION = 6
DARWIN_EDITOR_READER_VERSION = 7
DARWIN_EDITOR_PATCH_VERSION = 8
DARWIN_EDITOR_HANDOFF_VERSION = 9
DARWIN_EDITOR_IMAGES_VERSION = 10
DARWIN_HEADLESS_STREAM_VERSION = 11
DARWIN_HEADLESS_STREAM_RESEND_VERSION = 12
DARWIN_HEADLESS_SWARM_VERSION = 13
DARWIN_HEADLESS_SWARM_STREAM_VERSION = 14
DARWIN_HEADLESS_COUNCIL_VERSION = 15
DARWIN_HEADLESS_GUARDED_VERSION = 16
DARWIN_HEADLESS_GUARDED_POOL_VERSION = 64
DARWIN_TERMINAL_GUARDED_VERSION = 65
DARWIN_TERMINAL_GUARDED_STEERING_VERSION = 66
_GUARDED_HEADLESS_VERSIONS = (DARWIN_HEADLESS_GUARDED_VERSION, DARWIN_HEADLESS_GUARDED_POOL_VERSION)
_GUARDED_TERMINAL_VERSIONS = (DARWIN_TERMINAL_GUARDED_VERSION, DARWIN_TERMINAL_GUARDED_STEERING_VERSION)
_GUARDED_VERSIONS = (*_GUARDED_HEADLESS_VERSIONS, *_GUARDED_TERMINAL_VERSIONS)
_EXTENDED_GUARDED_VERSIONS = (DARWIN_HEADLESS_GUARDED_POOL_VERSION, *_GUARDED_TERMINAL_VERSIONS)
_HEADLESS_SWARM_VERSIONS = (DARWIN_HEADLESS_SWARM_VERSION, DARWIN_HEADLESS_SWARM_STREAM_VERSION)
_HEADLESS_STREAM_VERSIONS = (DARWIN_HEADLESS_STREAM_VERSION, DARWIN_HEADLESS_STREAM_RESEND_VERSION,
                             DARWIN_HEADLESS_SWARM_STREAM_VERSION)
_DARWIN_TEST_OUTPUT_OFFSET = 16
_DARWIN_VITEST_OUTPUT_OFFSET = 32
_DARWIN_INPUT_LIMIT_OFFSET = 128
_DARWIN_READ_DECISION_OFFSET = 256
_DARWIN_READ_POST_HOOK_OFFSET = 512
_DARWIN_UNITTEST_OUTPUT_OFFSET = 1024
_DARWIN_LIVE_SOURCE_OFFSET = 2048
_DARWIN_UNVERIFIED_HISTORY_OFFSET = 4096
_DARWIN_TYPED_HISTORY_OFFSET = 8192
_DARWIN_HEADLESS_PROMPT_OFFSET = 16384
_DARWIN_HEADLESS_EDIT_GATE_OFFSET = 32768
_DARWIN_EDIT_PROGRESS_OFFSET = 65536
_DARWIN_MARKDOWN_PLAN_OFFSET = 131072
_DARWIN_PLAN_ACTION_BUDGET_OFFSET = 262144
_DARWIN_SINGLE_NATIVE_PROPOSAL_OFFSET = 524288
_DARWIN_PLAN_TOOL_GUIDANCE_OFFSET = 1048576
_DARWIN_SNAPSHOT_HISTORY_OFFSET = 2097152
_DARWIN_PLAN_REPAIR_EVIDENCE_OFFSET = 4194304
_DARWIN_NAMED_EDIT_REPAIR_OFFSET = 8388608
_DARWIN_NAMED_EDIT_FOCUS_OFFSET = 16777216
_DARWIN_NAMED_EDIT_DECLINE_OFFSET = 33554432
_DARWIN_NAMED_EDIT_RETURN_OFFSET = 67108864
_DARWIN_NAMED_EDIT_SETTLE_OFFSET = 134217728
_DARWIN_NAMED_EDIT_SCHEMA_OFFSET = 268435456
_DARWIN_NAMED_EDIT_CORRECT_OFFSET = 536870912
_DARWIN_HEADLESS_TOOL_SCOPE_OFFSET = 1073741824
_DARWIN_SWARM_REPORT_CONTEXT_OFFSET = 2147483648
_DARWIN_SWARM_REPORT_CARRY_OFFSET = 4294967296
_DARWIN_SWARM_REPORT_COVERAGE_OFFSET = 8589934592
_DARWIN_FINDINGS_OFFSET = 17179869184
_DARWIN_BUFFERED_RETRY_OFFSET = 34359738368
_DARWIN_BUFFERED_SOURCE_OFFSET = 68719476736
_DARWIN_STREAM_SOURCE_OFFSET = 137438953472
_DARWIN_TERMINAL_RETRY_OFFSET = 274877906944
_DARWIN_TERMINAL_IMAGES_OFFSET = 549755813888
_DARWIN_PARTICIPANT_REVIEW_OFFSET = 1 << 40
_DARWIN_HISTORY_LIMITS_OFFSET = 1 << 41
_DARWIN_HISTORY_RETRY_OFFSET = 1 << 42
_DARWIN_SYNTHESIS_RETRY_OFFSET = 1 << 43
_DARWIN_RETRY_REPEATED_RESULTS_OFFSET = 1 << 44
_DARWIN_STATE_FEATURES = {
    "typed_history_arguments": _DARWIN_TYPED_HISTORY_OFFSET,
    "markdown_plan_steps": _DARWIN_MARKDOWN_PLAN_OFFSET,
    "plan_action_budget": _DARWIN_PLAN_ACTION_BUDGET_OFFSET,
    "single_native_proposal": _DARWIN_SINGLE_NATIVE_PROPOSAL_OFFSET,
    "plan_tool_guidance": _DARWIN_PLAN_TOOL_GUIDANCE_OFFSET,
    "preserve_snapshot_history": _DARWIN_SNAPSHOT_HISTORY_OFFSET,
    "plan_repair_evidence": _DARWIN_PLAN_REPAIR_EVIDENCE_OFFSET,
}
_DARWIN_RECORDING_FEATURE_BITS = (
    _DARWIN_READ_DECISION_OFFSET | _DARWIN_READ_POST_HOOK_OFFSET | _DARWIN_LIVE_SOURCE_OFFSET
    | _DARWIN_UNVERIFIED_HISTORY_OFFSET | _DARWIN_TYPED_HISTORY_OFFSET | _DARWIN_HEADLESS_PROMPT_OFFSET
    | _DARWIN_HEADLESS_EDIT_GATE_OFFSET | _DARWIN_EDIT_PROGRESS_OFFSET | _DARWIN_MARKDOWN_PLAN_OFFSET
    | _DARWIN_PLAN_ACTION_BUDGET_OFFSET | _DARWIN_SINGLE_NATIVE_PROPOSAL_OFFSET
    | _DARWIN_PLAN_TOOL_GUIDANCE_OFFSET | _DARWIN_SNAPSHOT_HISTORY_OFFSET | _DARWIN_PLAN_REPAIR_EVIDENCE_OFFSET
    | _DARWIN_NAMED_EDIT_REPAIR_OFFSET | _DARWIN_NAMED_EDIT_FOCUS_OFFSET | _DARWIN_NAMED_EDIT_DECLINE_OFFSET
    | _DARWIN_NAMED_EDIT_RETURN_OFFSET | _DARWIN_NAMED_EDIT_SETTLE_OFFSET | _DARWIN_NAMED_EDIT_SCHEMA_OFFSET
    | _DARWIN_NAMED_EDIT_CORRECT_OFFSET | _DARWIN_HEADLESS_TOOL_SCOPE_OFFSET | _DARWIN_SWARM_REPORT_CONTEXT_OFFSET
    | _DARWIN_SWARM_REPORT_CARRY_OFFSET | _DARWIN_SWARM_REPORT_COVERAGE_OFFSET | _DARWIN_FINDINGS_OFFSET
    | _DARWIN_BUFFERED_RETRY_OFFSET | _DARWIN_BUFFERED_SOURCE_OFFSET | _DARWIN_STREAM_SOURCE_OFFSET
    | _DARWIN_TERMINAL_RETRY_OFFSET
    | _DARWIN_TERMINAL_IMAGES_OFFSET | _DARWIN_PARTICIPANT_REVIEW_OFFSET | _DARWIN_HISTORY_LIMITS_OFFSET
    | _DARWIN_HISTORY_RETRY_OFFSET | _DARWIN_SYNTHESIS_RETRY_OFFSET | _DARWIN_RETRY_REPEATED_RESULTS_OFFSET
)
_EDITOR_VERSIONS = (DARWIN_EDITOR_VERSION, DARWIN_EDITOR_READER_VERSION, DARWIN_EDITOR_PATCH_VERSION,
                    DARWIN_EDITOR_HANDOFF_VERSION, DARWIN_EDITOR_IMAGES_VERSION)
DARWIN_HOOK_SKIPPED = "darwin.hook.skipped"
DARWIN_SHELL_OBSERVED = "darwin.shell.observed"
DARWIN_OPERATOR_INTERRUPTED = "darwin.operator_interrupted"
_COORDINATION_CHILD_IDS = {"agent_council": "council_id", "agent_swarm": "swarm_id"}
_SKIPPED_COORDINATION_HOOK_GUIDANCE = (
    "The operator skipped an interrupted coordination post-tool hook. Its outcome remains unknown. "
    "Continue from the saved child result and check any work that depends on the hook."
)
_SKIPPED_LOCAL_HOOK_GUIDANCE = (
    "The operator skipped an interrupted local post-tool hook. Its outcome remains unknown. "
    "Continue from the saved tool result and check any work that depends on the hook."
)
_SKIPPED_UNSTARTED_HOOK_GUIDANCE = (
    "The operator skipped a local post-tool hook that had not started. "
    "The hook did not run. Check any work that depends on it."
)


def _base_recording_version(version: int | None) -> int | None:
    if type(version) is not int:
        return version
    version &= ~(_DARWIN_RECORDING_FEATURE_BITS | _DARWIN_UNITTEST_OUTPUT_OFFSET)
    if version >= _DARWIN_INPUT_LIMIT_OFFSET:
        version -= _DARWIN_INPUT_LIMIT_OFFSET
    for guarded in _EXTENDED_GUARDED_VERSIONS:
        if version in (guarded, guarded + _DARWIN_VITEST_OUTPUT_OFFSET):
            return guarded
    if version > _DARWIN_VITEST_OUTPUT_OFFSET:
        return version - _DARWIN_VITEST_OUTPUT_OFFSET
    if version > _DARWIN_TEST_OUTPUT_OFFSET:
        return version - _DARWIN_TEST_OUTPUT_OFFSET
    return version


def snapshot_limits(config: dict) -> dict[str, int]:
    limits = {"max_iterations": 5, "max_string_chars": 4000, "max_observation_chars": 4000, "max_items": 50}
    overrides = config.get("headless_resume_snapshot", {})
    if not isinstance(overrides, dict) or overrides.keys() - limits.keys():
        raise ValueError("[wairu.darwin].headless_resume_snapshot must contain recognized snapshot limits.")
    for name, limit in overrides.items():
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"[wairu.darwin].headless_resume_snapshot.{name} must be a positive integer.")
        limits[name] = limit
    history = darwin_history_limits(config)
    limits["max_iterations"] = max(
        limits["max_iterations"], history.get("iterations", 0), history.get("finalize_iterations", 0),
    )
    limits["max_observation_chars"] = max(
        limits["max_observation_chars"], history.get("excerpt_chars", 0), history.get("finalize_excerpt_chars", 0),
    )
    return limits


def headless_stream_decision_limit(config: dict) -> int:
    limit = config.get("headless_stream_decision_bytes", 0)
    if type(limit) is not int or limit < 0:
        raise ValueError("[wairu.darwin].headless_stream_decision_bytes must be a non-negative integer.")
    return limit


def _pins_headless_stream_requests(version: int | None, config: dict) -> bool:
    return version in (DARWIN_HEADLESS_STREAM_RESEND_VERSION, DARWIN_HEADLESS_SWARM_STREAM_VERSION) or (
        version == DARWIN_HEADLESS_COUNCIL_VERSION and bool(headless_stream_decision_limit(config))
    )


def find_darwin_recording(turn_id: str | None, *, include_interactive: bool = False, journal=None, workspace=None):
    if turn_id is None:
        return None
    try:
        turn_id = UUID(turn_id).hex
        journal = default_journal() if journal is None else journal
        with journal.transaction() as db:
            row = db.execute(
                "SELECT workspace, parent, category FROM streams WHERE id=? AND category IN (?, ?)",
                (turn_id, DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING if include_interactive else DARWIN_RECORDING),
            ).fetchone()
    except (FileNotFoundError, UninitializedJournal, ValueError):
        return None
    if row is None:
        return None
    workspace = str(Path.cwd().resolve()) if workspace is None else workspace
    if row["workspace"] != workspace:
        raise ValueError("Resume this Darwin turn in its original workspace.")
    return DarwinRecording(JournalWriter(journal, workspace, row["parent"], row["category"], turn_id))


def latest_interactive_darwin(parent: str, *, prefer_pending: bool = False):
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    try:
        with journal.transaction() as db:
            turn_id = pending_interactive_darwin_in(db, workspace, parent) if prefer_pending else None
            if turn_id is None:
                row = db.execute(
                    "SELECT id FROM streams WHERE workspace=? AND parent=? AND category=? ORDER BY rowid DESC LIMIT 1",
                    (workspace, parent, INTERACTIVE_DARWIN_RECORDING),
                ).fetchone()
                turn_id = row["id"] if row else None
    except (FileNotFoundError, UninitializedJournal):
        return None
    if turn_id is None:
        return None
    turn = DarwinRecording(JournalWriter(journal, workspace, parent, INTERACTIVE_DARWIN_RECORDING, turn_id))
    turn.load()
    return turn


def load_darwin_turn_in(db, journal, workspace, turn_id, *, parent=None, include_headless=False, on_receipt=None):
    """Verify a scoped turn in the caller's read transaction."""
    scope = (workspace, turn_id, DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING,
             parent, parent, include_headless, DARWIN_RECORDING)
    selected = db.execute("""
        SELECT parent, category FROM streams
        WHERE workspace=? AND id=? AND category IN (?, ?)
          AND (? IS NULL OR parent=? OR (? AND category=? AND parent=''))
    """, scope).fetchone()
    if selected is None:
        return None
    writer = JournalWriter(journal, workspace, selected["parent"], selected["category"], turn_id)
    recording = DarwinRecording(writer)
    recording.load_in(db, on_receipt=on_receipt)
    return recording


class DarwinRecording:
    def __init__(self, writer: JournalWriter):
        self.writer = writer
        self.commit_event: asyncio.Event | None = None
        self.session_id = (f"repl-darwin-{writer.id}" if writer.category == INTERACTIVE_DARWIN_RECORDING
                           else f"headless-{writer.id}")
        self._reset()

    def _reset(self):
        self.opening: dict = {}
        self.opened_at = ""
        self.extra: dict = {}
        self.settled_iteration_at = 0
        self.findings = None
        self.attempts: dict[int, dict] = {}
        self.attempt_sequences: dict[int, int] = {}
        self.resend_sources: dict[int, list[dict]] = {}
        self.native_inputs: dict[int, dict] = {}
        self.native_stream_timings: dict[int, dict] = {}
        self.input_preflights: dict[int, dict] = {}
        self.history_retries: dict[int, dict] = {}
        self.history_retry_origins: dict[int, int] = {}
        self.input_pool_exhausted: int | None = None
        self.parent_attempts: dict[int, dict] = {}
        self.parent_rejections: dict[int, dict] = {}
        self.pool_retried_attempts: set[int] = set()
        self.pool_retry_authorization: dict | None = None
        self.parent_steering: dict[int, dict] = {}
        self.parent_phase_anchor = 0
        self.provider_request_pins: dict[int, str] = {}
        self.provider_resends: dict[int, int] = {}
        self.provider_retry_authorizations: dict[int, dict] = {}
        self.native_effects: dict[str, dict] = {}
        self._participant_patch_proofs: dict[str, str] = {}
        self.shell_exits: dict[str, dict] = {}
        self.shell_owner_observations: dict[str, tuple[dict, dict]] = {}
        self.inflight_shell_action: dict | None = None
        self.tool_lineage = DarwinToolLineage()
        self.file_edit_receipts: dict[str, tuple[tuple[dict, ...], str]] = {}
        self.file_edit_sequences: dict[str, int] = {}
        self.file_edit_replacements: dict[str, dict[str, str]] = {}
        self.verifier_guard_edit_scope: tuple[dict, list[dict]] | None = None
        self.reviewed_shell_commands: dict[str, str] = {}
        self.shared_review_decisions: dict[str, dict] = {}
        self.skipped_post_tool_hooks: dict[int, dict] = {}
        self.operator_interrupts: list[int] = []
        self.paused: dict | None = None
        self.pause_events: dict[int, str] = {}
        self.questions: dict[str, dict] = {}
        self.question_resolutions: dict[str, dict] = {}
        self.completed: dict | None = None
        self.abandoned = False
        self.retry_provider_at: int | None = None
        self.response_contract: DarwinResponse | None = None

    @classmethod
    def create(cls, *, interactive_parent: str | None = None, turn_id: str | None = None):
        category = INTERACTIVE_DARWIN_RECORDING if interactive_parent is not None else DARWIN_RECORDING
        return cls(JournalWriter(default_journal(), str(Path.cwd().resolve()), interactive_parent or "", category, turn_id))

    @property
    def pending(self) -> bool:
        return self.completed is None and not self.abandoned

    @property
    def cursor(self) -> str:
        return f"{self.writer.id[:8]}/{self.writer.tail}"

    @property
    def base_version(self) -> int | None:
        return _base_recording_version(self.opening.get("version"))

    @property
    def can_invalidate_file_review(self) -> bool:
        if self.writer.category == INTERACTIVE_DARWIN_RECORDING:
            return True
        config = self.opening.get("darwin_config")
        return (self.writer.category == DARWIN_RECORDING and isinstance(config, dict)
                and config.get("headless_observe_file_edits") is True)

    @property
    def headless_grouped_patches(self) -> bool:
        return (self.writer.category == DARWIN_RECORDING
                and self.opening.get("darwin_config", {}).get("headless_grouped_patches") is True)

    @property
    def repl_grouped_patches(self) -> bool:
        return (self.writer.category == INTERACTIVE_DARWIN_RECORDING
                and self.opening.get("darwin_config", {}).get("repl_grouped_patches") is True)

    @property
    def workspace_grouped_patches(self) -> bool:
        return self.headless_grouped_patches or self.repl_grouped_patches

    @property
    def pins_headless_stream_requests(self) -> bool:
        return _pins_headless_stream_requests(self.base_version, self.opening.get("darwin_config", {}))

    @property
    def pins_headless_buffered_requests(self) -> bool:
        return bool(self.opening.get("version", 0) & _DARWIN_BUFFERED_RETRY_OFFSET)

    @property
    def pins_terminal_requests(self) -> bool:
        return bool(self.opening.get("version", 0) & _DARWIN_TERMINAL_RETRY_OFFSET)

    @property
    def pins_plan_and_decision_requests(self) -> bool:
        return self.pins_headless_buffered_requests or self.pins_terminal_requests

    @property
    def resend_source_fields(self) -> tuple[str, str] | None:
        version = self.opening.get("version", 0)
        if version & _DARWIN_BUFFERED_SOURCE_OFFSET:
            return BUFFERED_SOURCE_PIN, BUFFERED_SOURCE_BLOCK
        if version & _DARWIN_STREAM_SOURCE_OFFSET:
            return STREAM_SOURCE_PIN, STREAM_SOURCE_BLOCK
        if version & _DARWIN_TERMINAL_RETRY_OFFSET and self.opening["darwin_config"].get("live_source_limits"):
            return TERMINAL_SOURCE_PIN, TERMINAL_SOURCE_BLOCK
        return None

    @property
    def verifier_test_policy(self):
        from wairu.sessions.required_check import ShellTestPolicy

        version = self.opening.get("version", 0) & ~_DARWIN_RECORDING_FEATURE_BITS
        if version & _DARWIN_UNITTEST_OUTPUT_OFFSET:
            return ShellTestPolicy.UNITTEST
        if version >= _DARWIN_INPUT_LIMIT_OFFSET:
            version -= _DARWIN_INPUT_LIMIT_OFFSET
        if version in _EXTENDED_GUARDED_VERSIONS:
            return ShellTestPolicy.STANDARD
        if version > _DARWIN_VITEST_OUTPUT_OFFSET:
            return ShellTestPolicy.VITEST
        if version > _DARWIN_TEST_OUTPUT_OFFSET:
            return ShellTestPolicy.GO_CARGO
        return ShellTestPolicy.STANDARD

    @property
    def binds_coordination_at_dispatch(self) -> bool:
        version = self.base_version
        return version in (DARWIN_COORDINATION_HOOK_VERSION, *_HEADLESS_SWARM_VERSIONS, DARWIN_HEADLESS_COUNCIL_VERSION,
                           *_GUARDED_VERSIONS) or (
            version in (INTERACTIVE_DARWIN_RESPONSE_VERSION, *_EDITOR_VERSIONS)
            and bool(self.opening.get("private_council_scope") or self.opening.get("swarm_scope"))
        )

    def load(self):
        with self.writer.journal.transaction() as db:
            db.execute("BEGIN")
            self.load_in(db)

    def load_in(self, db, *, on_receipt=None):
        self._reset()
        self.writer.tail = 0
        while page := self.writer.journal.events_in(db, self.writer.workspace, self.writer.category,
                                                    self.writer.id, after=self.writer.tail):
            for event in page:
                self.apply_receipt(event)
                if on_receipt is not None:
                    on_receipt(event, self)
        if not self.opening:
            raise ValueError("Darwin turn has no admission record.")
        if command := self.opening.get("submission_id"):
            from wairu.sessions.turn_submissions import verify_darwin_submission

            writer = self.writer
            verify_darwin_submission(
                db, writer.workspace, writer.parent, writer.id, command, self.opening["display_prompt"],
                response_schema=(self.opening.get("response_contract") or {}).get("schema"),
            )
        if provenance := self.opening.get("background_reply"):
            from wairu.sessions.background_questions import darwin_background_source, verify_background_followup

            writer = self.writer
            if self.opening["prompt"] != self.opening["display_prompt"]:
                raise ValueError("The Darwin follow-up prompt differs from the recorded answer.")
            verify_background_followup(db, writer.workspace, writer.parent, writer.id,
                                       self.opening["display_prompt"], provenance, engine="darwin")
            source = darwin_background_source(db, writer.workspace, writer.parent, provenance["origin"])
            if any(self.opening.get(key) != value for key, value in source.items()):
                raise ValueError("The Darwin follow-up differs from its original route or authority.")

    def apply_receipt(self, event: dict) -> None:
        """Advance a read-only projection by one committed journal sequence."""
        sequence = event["seq"]
        if sequence != self.writer.tail + 1:
            raise ValueError("The recorded Darwin turn has a missing journal sequence.")
        self._apply(sequence, event["kind"], event["body"])
        if sequence == 1:
            self.opened_at = event["at"]
        self.writer.tail = sequence

    def _apply(self, sequence: int, kind: str, body: dict):
        if kind == "darwin.opened" and not self.opening:
            interactive = self.writer.category == INTERACTIVE_DARWIN_RECORDING
            if "submission_id" in body and (
                not interactive or "background_reply" in body or not isinstance(body["submission_id"], str)
                or not re.fullmatch("[0-9a-f]{32}", body["submission_id"])
                or not isinstance(body.get("display_prompt"), str) or body.get("prompt") != body["display_prompt"]
            ):
                raise ValueError("Invalid companion submission in the Darwin opening.")
            if "persona_name" in body and (
                not interactive or not isinstance(body["persona_name"], str) or not body["persona_name"].strip()
            ):
                raise ValueError("Invalid persona name in the recorded Darwin opening.")
            schema_version = INTERACTIVE_DARWIN_RESPONSE_VERSION if interactive else DARWIN_RESPONSE_VERSION
            supported = ((1, DARWIN_COORDINATION_RECORDING_VERSION, DARWIN_COORDINATION_OBSERVATION_VERSION,
                          DARWIN_COORDINATION_HOOK_VERSION, schema_version, *_EDITOR_VERSIONS, *_GUARDED_TERMINAL_VERSIONS)
                         if interactive else (1, schema_version, *_HEADLESS_STREAM_VERSIONS, *_HEADLESS_SWARM_VERSIONS,
                                              DARWIN_HEADLESS_COUNCIL_VERSION, *_GUARDED_HEADLESS_VERSIONS))
            version = _base_recording_version(body.get("version"))
            if type(version) is not int or version not in supported:
                raise ValueError("This Darwin turn uses an unsupported recording version.")
            recorded_version = body["version"] & ~_DARWIN_RECORDING_FEATURE_BITS
            scoped = "headless_tool_scope" in body
            if scoped != bool(body["version"] & _DARWIN_HEADLESS_TOOL_SCOPE_OFFSET):
                raise ValueError("The Darwin opening has an invalid tool scope version.")
            if scoped:
                from wairu.sessions.deferred_tools import valid_tool_names

                scope = body["headless_tool_scope"]
                if interactive or not scope or not valid_tool_names(scope) or scope != sorted(scope):
                    raise ValueError("Invalid tool scope for the recorded headless Darwin turn.")
            participant_fields = {"participant_guidance", "participant_read_scope"}
            if body["version"] & _DARWIN_PARTICIPANT_REVIEW_OFFSET:
                from wairu.sessions.participant_guidance import validate_darwin_participant_guidance

                if (not interactive or not participant_fields <= body.keys() or body.get("verifier_arguments") is not None
                        or {"swarm_scope", "private_council_scope", "dialogue_lookup", "verify_after_edits", "darwin_findings",
                            "darwin_questions", "editor_buffer_guard", "terminal_images", "background_reply", "submission_id",
                            "local_followup"} & body.keys()):
                    raise ValueError("Invalid recorded Darwin participant review.")
                validate_darwin_participant_guidance(
                    body["participant_guidance"], body["participant_read_scope"], self.writer.workspace, self.writer.parent,
                )
                if bool(body["participant_guidance"].get("patch_paths")) != (
                    body.get("darwin_config", {}).get("repl_grouped_patches") is True
                ):
                    raise ValueError("The recorded Darwin patch policy does not match the participant review scope.")
            elif participant_fields & body.keys():
                raise ValueError("The Darwin opening has an invalid participant review version.")
            if bool(body["version"] & _DARWIN_READ_DECISION_OFFSET) != recover_read_decisions(body.get("darwin_config", {})):
                raise ValueError("The Darwin opening has an invalid read-decision recovery policy.")
            hook_scope = body.get("darwin_config", {}).get("read_post_hook_scope")
            if bool(body["version"] & _DARWIN_READ_POST_HOOK_OFFSET) != (hook_scope is not None) or (
                hook_scope is not None and (not recover_read_decisions(body["darwin_config"])
                                            or not isinstance(hook_scope, str) or not re.fullmatch("[0-9a-f]{64}", hook_scope))
            ):
                raise ValueError("The Darwin opening has an invalid read post-tool hook policy.")
            streamed = not interactive and headless_stream_decision_limit(body.get("darwin_config", {})) > 0
            buffered_retry = bool(body["version"] & _DARWIN_BUFFERED_RETRY_OFFSET)
            if buffered_retry and (interactive or streamed or PARENT_SPEND in body
                                   or not pin_headless_buffered_requests(body.get("darwin_config", {}))):
                raise ValueError("Invalid recorded headless Darwin buffered retry policy.")
            if buffered_retry:
                headless_buffered_retry_limit(body["darwin_config"])
            if body["version"] & _DARWIN_BUFFERED_SOURCE_OFFSET and (
                not buffered_retry or not body["darwin_config"].get("live_source_limits")
            ):
                raise ValueError("Buffered Darwin source checks require pinned requests and an admitted live source scope.")
            if not interactive and version not in (DARWIN_HEADLESS_COUNCIL_VERSION, *_GUARDED_HEADLESS_VERSIONS) and streamed != (
                version in _HEADLESS_STREAM_VERSIONS
            ):
                raise ValueError("Invalid recorded headless Darwin stream limit.")
            stream_retry = _pins_headless_stream_requests(version, body.get("darwin_config", {}))
            if stream_retry:
                headless_stream_retry_limit(body["darwin_config"])
            if body["version"] & _DARWIN_STREAM_SOURCE_OFFSET and (
                not stream_retry or not streamed or PARENT_SPEND in body or not body["darwin_config"].get("live_source_limits")
            ):
                raise ValueError("Streamed Darwin source checks require pinned requests and an admitted live source scope.")
            terminal_retry = bool(body["version"] & _DARWIN_TERMINAL_RETRY_OFFSET)
            if terminal_retry != pin_terminal_requests(body.get("darwin_config", {})) or (
                terminal_retry and (not interactive or PARENT_SPEND in body or "editor_buffer_guard" in body)
            ):
                raise ValueError("Invalid recorded terminal Darwin retry policy.")
            if terminal_retry:
                terminal_retry_limit(body["darwin_config"])
            if "llmcore_bootstrap" in body:
                from wairu.sessions.coding_receipts import valid_llmcore_bootstrap

                if interactive or "swarm_scope" not in body or not valid_llmcore_bootstrap(body["llmcore_bootstrap"]):
                    raise ValueError("Invalid llmcore startup defaults for the recorded Darwin Swarm.")
            if not interactive:
                if version in _HEADLESS_SWARM_VERSIONS or (version in (DARWIN_HEADLESS_COUNCIL_VERSION, *_GUARDED_HEADLESS_VERSIONS)
                                                          and {"swarm_scope", "swarm_session_id"} & body.keys()):
                    from wairu.sessions.swarm_parent import validate_headless_darwin_swarm_scope

                    if not isinstance(body.get("swarm_scope"), dict) or body.get("swarm_session_id") != self.session_id:
                        raise ValueError("Invalid recorded headless Darwin Swarm authority.")
                    validate_headless_darwin_swarm_scope(body["swarm_scope"])
                elif {"swarm_scope", "swarm_session_id"} & body.keys():
                    raise ValueError("Unexpected Swarm authority in this headless Darwin recording.")
                if version == DARWIN_HEADLESS_COUNCIL_VERSION or (version in _GUARDED_HEADLESS_VERSIONS
                        and {"private_council_scope", "private_council_deadline"} & body.keys()):
                    from wairu.sessions.private_council import admission_from_scope

                    scope = body.get("private_council_scope")
                    admission = admission_from_scope(scope)
                    expiry = body.get("private_council_deadline")
                    if ("launch" not in scope or admission.session_id != self.session_id or admission.automatic
                            or type(expiry) not in (float, int) or not math.isfinite(expiry) or expiry <= 0):
                        raise ValueError("Invalid recorded headless Darwin Council authority.")
                elif {"private_council_scope", "private_council_deadline"} & body.keys():
                    raise ValueError("Unexpected Council authority in this headless Darwin recording.")
            config = body.get("darwin_config", {})
            if not isinstance(config, dict):
                raise ValueError("Invalid recorded Darwin configuration.")
            if bool(body["version"] & _DARWIN_HISTORY_LIMITS_OFFSET) != bool(darwin_history_limits(config)):
                raise ValueError("The Darwin recording version and history limits disagree.")
            if bool(body["version"] & _DARWIN_HISTORY_RETRY_OFFSET) != bool(retry_history_iterations(config)):
                raise ValueError("The Darwin recording version and shorter-history policy disagree.")
            if bool(body["version"] & _DARWIN_SYNTHESIS_RETRY_OFFSET) != bool(retry_history_iterations(config, finalize=True)):
                raise ValueError("The Darwin recording version and shorter-synthesis policy disagree.")
            repeated_results = preserve_repeated_retry_results(config)
            if (bool(body["version"] & _DARWIN_RETRY_REPEATED_RESULTS_OFFSET) != repeated_results
                    or (repeated_results and (PARENT_SPEND in body or not body["version"] & (
                        _DARWIN_HISTORY_RETRY_OFFSET | _DARWIN_SYNTHESIS_RETRY_OFFSET
                    )))):
                raise ValueError("The Darwin recording version and repeated-result retry policy disagree.")
            from wairu.sessions.darwin_swarm_reports import (
                SWARM_COVERAGE_LIMIT,
                SWARM_REPORT_CARRY,
                SWARM_REPORT_PAGE_BYTES,
                swarm_coverage_limit,
                swarm_report_carry_limit,
                swarm_report_context_limit,
                swarm_report_page_limit,
            )

            report_context = swarm_report_context_limit(config)
            if (bool(report_context) != bool(body["version"] & _DARWIN_SWARM_REPORT_CONTEXT_OFFSET)
                    or (report_context and not body.get("swarm_scope"))
                    or (SWARM_REPORT_PAGE_BYTES in config and not swarm_report_page_limit(config))):
                raise ValueError("Invalid recorded Darwin Swarm report context policy.")
            if (SWARM_REPORT_CARRY in config) != bool(body["version"] & _DARWIN_SWARM_REPORT_CARRY_OFFSET) or (
                SWARM_REPORT_CARRY in config and not report_context
            ):
                raise ValueError("Invalid recorded Darwin Swarm page retention policy.")
            swarm_report_carry_limit(config)
            if (SWARM_COVERAGE_LIMIT in config) != bool(body["version"] & _DARWIN_SWARM_REPORT_COVERAGE_OFFSET) or (
                SWARM_COVERAGE_LIMIT in config and not report_context
            ):
                raise ValueError("Invalid recorded Darwin Swarm coverage policy.")
            swarm_coverage_limit(config)
            prompt_pinned = HEADLESS_NATIVE_PROMPT in config
            if (prompt_pinned != bool(body["version"] & _DARWIN_HEADLESS_PROMPT_OFFSET)
                    or (prompt_pinned and (interactive or type(config[HEADLESS_NATIVE_PROMPT]) is not bool))):
                raise ValueError("Invalid recorded headless Darwin decision prompt preference.")
            for name, offset in _DARWIN_STATE_FEATURES.items():
                enabled = config.get(name, False)
                if type(enabled) is not bool or enabled != bool(body["version"] & offset):
                    raise ValueError(f"The Darwin recording version and its {name} policy disagree.")
            if "repl_swarm_result_observation_bytes" in config and (
                not interactive or not swarm_result_observation_limit(config)
            ):
                raise ValueError("A recorded Swarm result reader requires a positive interactive observation allowance.")
            if "grouped_council_archive_proposals" in config and (
                config["grouped_council_archive_proposals"] is not True
                or not interactive or not swarm_result_observation_limit(config)
            ):
                raise ValueError("Grouped Council archive proposals require recorded interactive Swarm reads.")
            if observe_workspace_searches(config) and not read_observation_limit(config, headless=not interactive):
                raise ValueError("Recorded Darwin workspace searches require a read-observation byte limit.")
            if "retire_stale_tool_sources" in config and (
                type(config["retire_stale_tool_sources"]) is not bool
                or (config["retire_stale_tool_sources"] and config.get(
                    "repl_observe_file_edits" if interactive else "headless_observe_file_edits",
                ) is not True)
            ):
                raise ValueError("Invalid recorded Darwin source history policy.")
            if "retire_whole_file_sources" in config and (
                type(config["retire_whole_file_sources"]) is not bool
                or (config["retire_whole_file_sources"] and config.get("retire_stale_tool_sources") is not True)
            ):
                raise ValueError("Invalid recorded Darwin whole-file source history policy.")
            if "retire_grep_sources" in config:
                from wairu.sessions.darwin_source_history import grep_source_history_enabled

                grep_source_history_enabled(config, config.get("retire_stale_tool_sources") is True)
            checks_sources = "live_source_limits" in config
            if bool(body["version"] & _DARWIN_LIVE_SOURCE_OFFSET) != checks_sources:
                raise ValueError("The Darwin recording version and live source policy disagree.")
            if checks_sources:
                from wairu.sessions.summary_live_sources import valid_live_limits

                if config.get("retire_stale_tool_sources") is not True or not valid_live_limits(config["live_source_limits"]):
                    raise ValueError("Invalid recorded Darwin live source policy.")
            from wairu.sessions.darwin_source_history import withhold_unverified_history

            if bool(body["version"] & _DARWIN_UNVERIFIED_HISTORY_OFFSET) != withhold_unverified_history(
                config, live_checks=checks_sources,
            ):
                raise ValueError("The Darwin recording version and unverified history policy disagree.")
            from wairu.sessions.darwin_workspace_search import SEARCH_POLICY, search_history_enabled

            if SEARCH_POLICY in config:
                search_history_enabled(config, checks_sources)
            limited_input = (recorded_version & ~_DARWIN_UNITTEST_OUTPUT_OFFSET) >= _DARWIN_INPUT_LIMIT_OFFSET
            if bool(phase_input_limit(config)) != limited_input:
                raise ValueError("The Darwin recording version and native input limit disagree.")
            if "reviewed_edit_preview_bytes" in config:
                from wairu.sessions.darwin_approval import edit_preview_bytes

                edit_preview_bytes(config)
            if "reviewed_file_undo_bytes" in config:
                from wairu.sessions.patch_undo import reviewed_file_undo_bytes

                reviewed_file_undo_bytes(config)
            if "headless_grouped_patches" in config:
                grouped = config["headless_grouped_patches"]
                if interactive or type(grouped) is not bool or (grouped and config.get("headless_observe_file_edits") is not True):
                    raise ValueError("Invalid recorded headless Darwin grouped patch policy.")
            if "repl_grouped_patches" in config and (
                not interactive or body.get("editor_buffer_guard") or config["repl_grouped_patches"] is not True
                or config.get("repl_observe_file_edits") is not True
            ):
                raise ValueError("Invalid recorded terminal Darwin grouped patch policy.")
            verifier_version = recorded_version - (_DARWIN_INPUT_LIMIT_OFFSET if limited_input else 0)
            if (verifier_version & _DARWIN_UNITTEST_OUTPUT_OFFSET
                    and verifier_version != version + _DARWIN_UNITTEST_OUTPUT_OFFSET):
                raise ValueError("The recorded Darwin verifier has an invalid test-output policy.")
            if version != verifier_version:
                from wairu.sessions.required_check import valid_check_command

                if (not isinstance(arguments := body.get("verifier_arguments"), dict)
                        or not valid_check_command(arguments.get("command"))):
                    raise ValueError("The recorded Darwin verifier is missing its command.")
            if "supervise_required_check" in body and (
                body["supervise_required_check"] is not True or not body.get("verifier_arguments")
            ):
                raise ValueError("Darwin verifier supervision requires a recorded verifier.")
            if "observe_required_check_edits" in body and (
                body["observe_required_check_edits"] is not True or not body.get("verifier_arguments")
            ):
                raise ValueError("Darwin edit verification requires a recorded verifier.")
            named_edits = "verify_after_edits" in body
            if bool(body["version"] & _DARWIN_HEADLESS_EDIT_GATE_OFFSET) != (named_edits and not interactive):
                raise ValueError("The Darwin recording version and named edit policy disagree.")
            progress = "headless_named_edit_progress" in config
            if (bool(body["version"] & _DARWIN_EDIT_PROGRESS_OFFSET) != progress
                    or (progress and (interactive or not named_edits or config["headless_named_edit_progress"] is not True))):
                raise ValueError("Invalid recorded headless Darwin edit progress policy.")
            repair_limit = repair_evidence_limit(config)
            if (bool(body["version"] & _DARWIN_NAMED_EDIT_REPAIR_OFFSET) != bool(repair_limit)
                    or (REPAIR_EVIDENCE_LIMIT in config and (interactive or not named_edits or not repair_limit))):
                raise ValueError("Invalid recorded headless Darwin named edit repair policy.")
            focus_after = edit_focus_after(config)
            if (bool(body["version"] & _DARWIN_NAMED_EDIT_FOCUS_OFFSET) != bool(focus_after)
                    or (REPAIR_FOCUS_AFTER in config and (not repair_limit or not focus_after))):
                raise ValueError("Invalid recorded headless Darwin named edit focus policy.")
            scope_schema = scope_focused_patch_schema(config)
            if (bool(body["version"] & _DARWIN_NAMED_EDIT_SCHEMA_OFFSET) != scope_schema
                    or (REPAIR_FOCUS_SCHEMA in config and (not scope_schema or not focus_after))):
                raise ValueError("Invalid recorded headless Darwin scoped repair schema policy.")
            correction = correct_focused_rejection(config)
            if (bool(body["version"] & _DARWIN_NAMED_EDIT_CORRECT_OFFSET) != correction
                    or (REPAIR_FOCUS_CORRECTION in config and (not correction or not focus_after))):
                raise ValueError("Invalid recorded headless Darwin focused correction policy.")
            continuation = continue_after_focused_decline(config)
            if (bool(body["version"] & _DARWIN_NAMED_EDIT_DECLINE_OFFSET) != continuation
                    or (REPAIR_FOCUS_CONTINUE in config and (not continuation or not focus_after))):
                raise ValueError("Invalid recorded headless Darwin repair continuation policy.")
            refocus = refocus_after_repair_read(config)
            if (bool(body["version"] & _DARWIN_NAMED_EDIT_RETURN_OFFSET) != refocus
                    or (REPAIR_FOCUS_RETURN in config and (not refocus or not continuation))):
                raise ValueError("Invalid recorded headless Darwin return to focused repair policy.")
            settles_decline = checkpoint_focused_decline(config)
            if (bool(body["version"] & _DARWIN_NAMED_EDIT_SETTLE_OFFSET) != settles_decline
                    or (REPAIR_FOCUS_SETTLE in config and (not settles_decline or not continuation))):
                raise ValueError("Invalid recorded headless Darwin decline checkpoint policy.")
            if named_edits:
                from wairu.sessions.required_edits import valid_edit_paths

                if (not valid_edit_paths(body["verify_after_edits"]) or not body.get("verifier_arguments")
                        or (not interactive and config.get("headless_observe_file_edits") is not True)):
                    raise ValueError("The named Darwin edit check requires workspace paths, native edits and a verifier.")
            if (route := FlyDarwinRoute.from_extra(body)) is None:
                raise ValueError("The Darwin turn has no saved route.")
            if version in _GUARDED_VERSIONS:
                from wairu.sessions.darwin_parent_spending import validate_parent_spend

                validate_parent_spend(body.get(PARENT_SPEND), route, config)
                if version in _GUARDED_HEADLESS_VERSIONS and (
                    ("pool" in body[PARENT_SPEND]) != (version == DARWIN_HEADLESS_GUARDED_POOL_VERSION)
                ):
                    raise ValueError("The guarded Darwin parent pool requires its recorded format.")
                if body.get("attachments"):
                    raise ValueError("Guarded Darwin parent turns require text-only input.")
                if interactive and (
                    ("darwin_steering" in body) != (version == DARWIN_TERMINAL_GUARDED_STEERING_VERSION)
                    or SHARED_PROVIDER_RETRY in body
                ):
                    raise ValueError("Invalid guarded terminal steering or provider recovery authority.")
            elif PARENT_SPEND in body:
                raise ValueError("Unexpected Darwin parent spending authority.")
            editor = interactive and version in _EDITOR_VERSIONS
            if (editor and body.get("editor_buffer_guard") is not True) or (not editor and "editor_buffer_guard" in body):
                raise ValueError("Invalid recorded Darwin editor authority.")
            if SHARED_PROVIDER_RETRY in body and (not interactive or body[SHARED_PROVIDER_RETRY] is not True):
                raise ValueError("Invalid recorded Darwin provider recovery authority.")
            if "local_hook_recovery" in body:
                config = body.get("darwin_config")
                headless_effect = isinstance(config, dict) and any(
                    config.get(name) is True for name in ("headless_observe_shell_results", "headless_observe_file_edits")
                )
                if body["local_hook_recovery"] is not True or not (
                    interactive or headless_effect or version in (*_HEADLESS_SWARM_VERSIONS, DARWIN_HEADLESS_COUNCIL_VERSION,
                                                                  *_GUARDED_HEADLESS_VERSIONS)
                ):
                    raise ValueError("Invalid recorded Darwin local hook policy.")
            if SHARED_DARWIN_PAUSE in body and (
                body[SHARED_DARWIN_PAUSE] is not True or (not interactive and self.writer.parent)
                or ("pause_poll_seconds" in body and (
                    type(body["pause_poll_seconds"]) not in (int, float) or not 0 < body["pause_poll_seconds"] < math.inf
                ))
            ):
                raise ValueError("Invalid recorded Darwin pause authority.")
            if "darwin_questions" in body:
                from wairu.sessions.darwin_questions import validate_question_policy

                question_policy = validate_question_policy(body["darwin_questions"])
                if not interactive and (self.writer.parent or question_policy.get("background")):
                    raise ValueError("Headless Darwin questions require a standalone turn and a blocking policy.")
            terminal_steering = {key for key in ("darwin_owner_steering", "darwin_attached_steering") if key in body}
            steering = body.get("darwin_steering")
            if "darwin_steering" in body and (
                not interactive or not (editor or terminal_steering) or type(steering) is not int or steering != 1
            ):
                raise ValueError("Invalid recorded Darwin steering authority.")
            if terminal_steering and (editor or steering != 1 or any(body[key] is not True for key in terminal_steering)):
                raise ValueError("Invalid recorded Darwin steering authority.")
            if version == DARWIN_EDITOR_READER_VERSION or (
                version in (DARWIN_EDITOR_PATCH_VERSION, DARWIN_EDITOR_HANDOFF_VERSION, DARWIN_EDITOR_IMAGES_VERSION)
                and "editor_reader" in body
            ):
                from wairu.sessions.editor_line_reader import EDITOR_READER_VERSION

                if type(body.get("editor_reader")) is not int or body["editor_reader"] != EDITOR_READER_VERSION:
                    raise ValueError("Invalid recorded Darwin editor reader.")
            elif "editor_reader" in body:
                raise ValueError("Unexpected editor reader in a Darwin recording.")
            if version == DARWIN_EDITOR_PATCH_VERSION:
                if body.get("editor_patch") != "buffer":
                    raise ValueError("Invalid recorded Darwin grouped patch authority.")
            elif version in (DARWIN_EDITOR_HANDOFF_VERSION, DARWIN_EDITOR_IMAGES_VERSION):
                handoff = version == DARWIN_EDITOR_HANDOFF_VERSION or "editor_handoff" in body
                if (handoff and body.get("editor_handoff") not in ("manual", "versioned")) or (
                    "editor_patch" in body and body["editor_patch"] != ("handoff" if handoff else "buffer")
                ):
                    raise ValueError("Invalid recorded Darwin editor handoff authority.")
            elif "editor_patch" in body:
                raise ValueError("Unexpected grouped patch in a Darwin recording.")
            if version not in (DARWIN_EDITOR_HANDOFF_VERSION, DARWIN_EDITOR_IMAGES_VERSION) and "editor_handoff" in body:
                raise ValueError("Unexpected editor handoff in a Darwin recording.")
            if version == DARWIN_EDITOR_IMAGES_VERSION:
                from wairu.sessions.darwin_editor_images import validate_recorded_images

                validate_recorded_images(body.get("editor_images"), terminal=False)
            elif "editor_images" in body:
                raise ValueError("Unexpected editor images in a Darwin recording.")
            terminal_images = bool(body["version"] & _DARWIN_TERMINAL_IMAGES_OFFSET)
            if terminal_images != ("terminal_images" in body) or (
                terminal_images and (not interactive or editor or PARENT_SPEND in body)
            ):
                raise ValueError("Invalid terminal images in a Darwin recording.")
            if terminal_images:
                from wairu.sessions.darwin_editor_images import validate_recorded_images

                validate_recorded_images(body["terminal_images"], terminal=True)
            if "local_followup" in body and (
                body["local_followup"] is not True or not interactive or editor
                or any(field in body for field in ("submission_id", "background_reply"))
                or body.get("display_prompt") != body["prompt"]
            ):
                raise ValueError("Invalid queued follow-up in a Darwin recording.")
            if version == schema_version or (
                (editor or version in (*_HEADLESS_STREAM_VERSIONS, *_HEADLESS_SWARM_VERSIONS, DARWIN_HEADLESS_COUNCIL_VERSION,
                                       *_GUARDED_VERSIONS))
                and "response_contract" in body
            ):
                self.response_contract = DarwinResponse.from_record(body.get("response_contract"))
            elif "response_contract" in body:
                raise ValueError("Unexpected response contract in a Darwin recording.")
            if "dialogue_lookup" in body:
                from wairu.sessions.dialogue_lookup import DialogueLookupPolicy

                if self.writer.category != INTERACTIVE_DARWIN_RECORDING:
                    raise ValueError("Dialogue lookup requires a recorded interactive Darwin turn.")
                DialogueLookupPolicy.from_record(body["dialogue_lookup"])
            from wairu.sessions.darwin_findings import DARWIN_FINDINGS, DarwinFindings, nested_swarm_findings_enabled

            if (DARWIN_FINDINGS in body) != bool(body["version"] & _DARWIN_FINDINGS_OFFSET):
                raise ValueError("Darwin findings require their recorded opening format.")
            if DARWIN_FINDINGS in body:
                read_limit = read_observation_limit(config, headless=not interactive)
                if not read_limit:
                    raise ValueError("Darwin findings require recorded numbered read observations.")
                if interactive and (body.get("editor_buffer_guard") or "response_contract" in body):
                    raise ValueError("Interactive Darwin findings require a terminal text turn without a response schema.")
                self.findings = DarwinFindings(self, body[DARWIN_FINDINGS], read_limit)
                if self.findings.preserve_retry_lines and (
                    PARENT_SPEND in body or not RETRY_EXCERPT_FIELDS.intersection(darwin_history_limits(config))
                ):
                    raise ValueError("Preserving Darwin finding lines requires a recorded direct retry excerpt limit.")
                scope = body.get("swarm_scope") or {}
                if self.findings.from_nested_swarm and not nested_swarm_findings_enabled(scope):
                    raise ValueError("Nested worker findings require a recorded checked delegation grant.")
                if self.findings.target_nested_gaps and scope.get("nested_read_targets") is not True:
                    raise ValueError("Targeted nested findings require a recorded Swarm source target grant.")
                if (self.findings.from_swarm and not scope.get("require_reads")
                        and (not self.findings.from_nested_swarm or self.findings.target_missing)):
                    raise ValueError("Worker findings require checked Swarm reads in the recorded opening.")
            self.opening = body
        elif self.opening and self.pending:
            if kind == "darwin.checkpoint":
                from wairu.sessions.darwin_swarm_reports import SWARM_REPORT_PAGE, validate_swarm_report_page

                self._check_participant_review(body)
                if SWARM_REPORT_PAGE in body:
                    validate_swarm_report_page(body, self.opening["darwin_config"], self.extra.get("iteration", 0))
                if FOCUSED_DECLINE in body:
                    self._validate_focused_decline(body)
                if FOCUSED_CORRECTION in body:
                    self._validate_focused_correction(body)
                from wairu.sessions.darwin_source_history import (
                    SEARCH_POLICY,
                    SOURCE_HISTORY,
                    validate_source_history,
                )

                if isinstance(snapshot := body.get("state"), dict):
                    metrics = snapshot.get("metrics")
                    self.settled_iteration_at = (
                        sequence if type(body.get("iteration")) is int
                        and isinstance(metrics, dict) and metrics.get("iteration_count") == body["iteration"]
                        and snapshot.get("current_iteration") is None else 0
                    )
                    for name in _DARWIN_STATE_FEATURES:
                        if snapshot.get(name, False) is not self.opening["darwin_config"].get(name, False):
                            raise ValueError(f"The Darwin snapshot and its {name} policy disagree.")
                    if snapshot.get("preserve_snapshot_history") is True:
                        limits = snapshot_limits(self.opening["darwin_config"])
                        expected = {name: limits[name] for name in ("max_iterations", "max_observation_chars", "max_items")}
                        saved = snapshot.get("history_bounds")
                        if not isinstance(saved, dict) or saved != expected or any(type(value) is not int for value in saved.values()):
                            raise ValueError("The Darwin snapshot history bounds differ from the admitted checkpoint limits.")
                observation = body.get(READ_OBSERVATION)
                plain_read = isinstance(observation, dict) and "plain" in observation
                if SOURCE_HISTORY in body or plain_read:
                    config = self.opening["darwin_config"]
                    if config.get("retire_stale_tool_sources") is not True or "state" not in body:
                        raise ValueError("Darwin source history requires its recorded policy and snapshot.")
                    workspace = Path(self.writer.workspace)
                    plain_root = workspace if config.get("retire_whole_file_sources") is True else None
                    grep_root = workspace if config.get("retire_grep_sources") is True else None
                    search_root = workspace if config.get(SEARCH_POLICY) is True else None
                    if SOURCE_HISTORY in body:
                        validate_source_history(body[SOURCE_HISTORY], snapshot_limits(config)["max_iterations"],
                                                sequence - 1, plain_root=plain_root, grep_root=grep_root,
                                                search_root=search_root)
                    if plain_read:
                        if plain_root is None:
                            raise ValueError("Darwin whole-file observations require the recorded source policy.")
                        validate_source_history([observation["plain"]], 1, sequence - 1, plain_root=plain_root)
                if job_keys := body.keys() & {TERMINAL_VERIFIER_JOB, CHECKPOINT_VERIFIER_JOB, EDIT_VERIFIER_JOB}:
                    if len(job_keys) != 1:
                        raise ValueError("A Darwin verifier admission must bind one job.")
                    self._validate_verifier_job(body, next(iter(job_keys)))
                if "terminal_verifier_diagnostic" in body:
                    from wairu.sessions.darwin_check import validate_terminal_diagnostic

                    validate_terminal_diagnostic(self, body)
                hook = body.get("pending_tool_hook") or {}
                if VERIFIER_PRE_HOOK in body:
                    self._validate_verifier_pre_hook(body)
                if VERIFIER_POST_HOOK in body or ("verifier_job" in hook and hook.get("phase") == "post_tool"):
                    self._validate_verifier_post_hook(body)
                if READ_POST_HOOK in body:
                    self._validate_read_post_hook(body)
                elif (read_hook := self.extra.get(READ_POST_HOOK)) and read_hook["observation"] is not None:
                    if (READ_OBSERVATION in body or "iteration" in body or ("pending_tool_hook" in body
                            and (self.extra.get("pending_tool_hook") is not None
                                 or hook != {"phase": "post_tool", "tool": read_hook["tool"]}))):
                        raise ValueError("The saved Darwin read hook must settle before its observation advances.")
                if "verifier_job" in hook and hook.get("phase") != "post_tool" and VERIFIER_PRE_HOOK not in body:
                    raise ValueError("A verifier pre-tool guard start requires its exact job receipt.")
                if ("pending_native_decision" in body and body["pending_native_decision"] is None
                        and self.pending_question):
                    raise ValueError("Settle the recorded question before advancing Darwin.")
                if DARWIN_PAUSED in body or DARWIN_RESUMED in body:
                    self._apply_pause(sequence, body)
                    return
                if "last_stale_file_review" in body:
                    from wairu.sessions.darwin_approval import stale_file_review_fields

                    if (not self.can_invalidate_file_review
                            or body != stale_file_review_fields(self.extra.get("pending_approval") or {}, sequence)):
                        raise ValueError("The stale outcome does not match its recorded Darwin file review.")
                if RETRY_AUTHORIZATION in body:
                    attempt = self.unconfirmed_provider_attempt
                    expected = {"at": sequence - 1, "attempt": attempt, "attempt_at": self.attempt_sequences.get(attempt)}
                    if (body != {RETRY_AUTHORIZATION: expected} or not self.opening.get(SHARED_PROVIDER_RETRY)
                            or attempt not in self.provider_request_pins or self.pending_shared_provider_retry):
                        raise ValueError("Invalid recorded Darwin resend authorization.")
                    self.provider_retry_authorizations[sequence - 1] = {
                        "engine": "darwin", "turn_id": self.writer.id, "sequence": sequence, **expected,
                    }
                    return
                if "operator_interrupted" in body:
                    if (self.writer.category != INTERACTIVE_DARWIN_RECORDING
                            or body.keys() != {"operator_interrupted"} or body["operator_interrupted"] is not True):
                        raise ValueError("Invalid recorded Darwin operator interruption.")
                    self.operator_interrupts.append(sequence)
                    return
                if "response_repair" in body or "structured_outcome" in body:
                    if self.response_contract is None or not self.extra.get("final_ready") or self.extra.get("structured_outcome"):
                        raise ValueError("Unexpected Darwin response settlement.")
                    if "response_repair" in body:
                        if self.extra.get("response_repair"):
                            raise ValueError("Darwin response correction was already admitted.")
                        self.response_contract.check_repair(body["response_repair"])
                    if "structured_outcome" in body:
                        self.response_contract.check_outcome(body["structured_outcome"])
                saved = read_fly_attempts(body, self.writer.workspace, self.session_id)
                from wairu.sessions.darwin_findings import FINDINGS_DEFERRAL, FINDINGS_FEEDBACK
                from wairu.sessions.darwin_swarm_reports import SWARM_REPORT_COVERAGE, validate_coverage_receipt

                if self.findings is not None and isinstance(observation, dict):
                    self.findings.source_read(sequence, observation)
                if FINDINGS_FEEDBACK in body or FINDINGS_DEFERRAL in body:
                    if self.findings is None:
                        raise ValueError("Unexpected Darwin findings receipt.")
                    if FINDINGS_FEEDBACK in body:
                        latest = saved["recent"][-1] if saved and saved["recent"] else {}
                        self.findings.confirm_delivery(body[FINDINGS_FEEDBACK], latest, sequence)
                    if FINDINGS_DEFERRAL in body:
                        self.findings.confirm_deferral(body[FINDINGS_DEFERRAL], body.get("iteration"))
                if SWARM_REPORT_COVERAGE in body:
                    latest = saved["recent"][-1] if saved and saved["recent"] else {}
                    validate_coverage_receipt(body[SWARM_REPORT_COVERAGE], latest, self.opening["darwin_config"])
                if SETTLED_FOCUSED_DECLINE in body:
                    self._validate_settled_focused_decline(body, saved)
                if INPUT_PREFLIGHT in body:
                    self._save_input_preflight(body, saved, sequence)
                if HISTORY_RETRY in body or HISTORY_RETRY_OF in body:
                    self._apply_history_retry(body, saved, sequence)
                if SYNTHESIS_REPLY in body:
                    self._check_synthesis_reply(body[SYNTHESIS_REPLY], saved)
                if SYNTHESIS_ADOPTED in body:
                    expected = self.synthesis_reply_checkpoint()
                    if expected is None or contract_digest(body) != contract_digest(expected):
                        raise ValueError("The Darwin synthesis checkpoint differs from its saved reply.")
                if NATIVE_STREAM_TIMING in body:
                    self._save_native_stream_timing(body, saved, sequence)
                if POOL_INPUT_EXHAUSTED in body:
                    number = body[POOL_INPUT_EXHAUSTED]
                    if body.keys() != {POOL_INPUT_EXHAUSTED}:
                        raise ValueError("Invalid recorded Darwin pool input exhaustion.")
                    self.require_pool_input_exhaustion(number)
                    self.input_pool_exhausted = number
                    return
                if NATIVE_INPUT in body:
                    context = body[NATIVE_INPUT]
                    latest = saved["recent"][-1] if saved and saved["recent"] else {}
                    if (
                        not isinstance(context, dict) or context.keys() != {"attempt", "estimate"}
                        or type(number := context["attempt"]) is not int or number != latest.get("number")
                        or self.attempts.get(number, {}).get("outcome") != "started" or number in self.native_inputs
                        or latest.get("outcome") == "started" or not valid_native_input(context["estimate"])
                        or not native_context_receipts(self.opening.get("darwin_config", {}))
                    ):
                        raise ValueError("Invalid prepared input receipt for a Darwin phase.")
                    self.native_inputs[number] = {**context, "sequence": sequence}
                if PARENT_ATTEMPT in body:
                    from wairu.sessions.darwin_parent_spending import validate_parent_attempt
                    from wairu.sessions.darwin_steering import STEERING_BINDING, carries_steering, validate_guarded_steering

                    binding = body[PARENT_ATTEMPT]
                    validate_parent_attempt(self, binding, saved["recent"][-1] if saved and saved["recent"] else {})
                    if self.base_version == DARWIN_TERMINAL_GUARDED_STEERING_VERSION and carries_steering(binding["phase"]):
                        steering = body.get(STEERING_BINDING)
                        validate_guarded_steering(steering, attempt=binding["number"], phase=binding["phase"])
                        self.parent_steering[binding["number"]] = steering
                    elif STEERING_BINDING in body:
                        raise ValueError("Unexpected steering for a guarded Darwin phase.")
                    self.parent_attempts[binding["number"]] = binding
                elif (PARENT_SPEND in self.opening and saved and saved["recent"]
                      and saved["started"] > len(self.attempts)):
                    raise ValueError("Guarded Darwin started a phase without its spending binding.")
                if PARENT_REJECTION in body:
                    rejection = body[PARENT_REJECTION]
                    recent = saved["recent"][-1] if saved and saved["recent"] else {}
                    number = validate_parent_rejection(self, rejection, recent)
                    self.parent_rejections[number] = rejection
                if "state" in body and PARENT_SPEND in self.opening:
                    self.parent_phase_anchor = len(self.parent_attempts)
                if RESEND_OF in body:
                    original = body[RESEND_OF]
                    if (type(original) is not int or original != self.unconfirmed_provider_attempt
                            or original not in self.provider_request_pins or body.get(REQUEST_PIN) != self.provider_request_pins[original]):
                        raise ValueError("Invalid recorded Darwin resend input fingerprint.")
                recent = saved["recent"][-1] if saved and saved["recent"] else {}
                must_pin = self.pins_plan_and_decision_requests and recent.get("phase") in PINNED_DECISION_PHASES
                if must_pin and recent.get("outcome") == "started" and recent["number"] not in self.attempts:
                    if REQUEST_PIN not in body:
                        raise ValueError("The Darwin request has no saved fingerprint.")
                    if (pending := self.unconfirmed_provider_attempt) in self.provider_request_pins and (
                        body.get(RESEND_OF) != pending or self.extra.get("authorized_provider_retry") != pending
                    ):
                        raise ValueError("The Darwin resend has no matching operator authorization.")
                if REQUEST_PIN in body:
                    pin = body[REQUEST_PIN]
                    allowed = self.opening.get(SHARED_PROVIDER_RETRY) or (
                        self.pins_headless_stream_requests and recent.get("phase") == "think"
                    ) or must_pin
                    if (not allowed or recent.get("outcome") != "started"
                            or not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin)
                            or recent["number"] in self.attempts):
                        raise ValueError("Invalid recorded Darwin provider input fingerprint.")
                    self.provider_request_pins[recent["number"]] = pin
                    if RESEND_OF in body:
                        self.provider_resends[recent["number"]] = body[RESEND_OF]
                self._apply_resend_sources(body, recent)
                if self.pins_plan_and_decision_requests:
                    from wairu.sessions.darwin_steering import STEERING_PLAN, valid_darwin_plan

                    if STEERING_PLAN in body:
                        plan = body[STEERING_PLAN]
                        if (not valid_darwin_plan(plan) or plan["attempt"] != recent.get("number")
                                or recent.get("phase") != "plan" or recent.get("outcome") != "completed"
                                or self.attempts.get(plan["attempt"], {}).get("outcome") != "started"
                                or plan["attempt"] not in self.provider_request_pins):
                            raise ValueError("The retained Darwin plan does not match its completed request.")
                if saved:
                    for row in saved["recent"]:
                        number = row["number"]
                        self.attempt_sequences.setdefault(number, sequence)
                        self.attempts[number] = row
                if "darwin_effect" in body:
                    self.inflight_shell_action = self._shell_action_at_dispatch(body.get("darwin_effect"))
                if effect := body.get("darwin_effect"):
                    if self.workspace_grouped_patches and effect.get("patch_files") and effect["state"] == "started":
                        self._require_grouped_patch_review(effect, body)
                    self._project_effect(effect, sequence, recovered=False)
                    self._project_shell_exit(effect, sequence)
                for effect in body.get("darwin_recovered_effects", ()):
                    self._project_effect(effect, sequence, recovered=True)
                self.tool_lineage.observe(sequence, body, self)
                self.extra.update(body)
            elif kind == PARENT_POOL_RETRY and self.writer.category == DARWIN_RECORDING:
                candidates = self.pool_retry_offer()
                if (not candidates or type(body.get("reviewed_at")) is not int
                        or not isinstance(body.get("attempts"), list)
                        or any(type(number) is not int for number in body["attempts"])
                        or body != {"reviewed_at": sequence - 1, "attempts": candidates}):
                    raise ValueError("The Darwin pool retry does not match the reviewed rate-limited walk.")
                self.pool_retried_attempts.update(candidates)
                self.pool_retry_authorization = {**body, "turn_id": self.writer.id, "sequence": sequence}
            elif kind == DARWIN_REVIEW_DECIDED and self.writer.category == INTERACTIVE_DARWIN_RECORDING:
                pending = self.extra.get("pending_approval") or {}
                review_id = body.get("review_id")
                if (body.keys() != {"review_id", "approved"} or type(body["approved"]) is not bool
                        or not isinstance(review_id, str) or pending.get("decision") != "waiting"
                        or (pending.get("shared_review") or {}).get("review_id") != review_id
                        or review_id in self.shared_review_decisions):
                    raise ValueError("The Darwin approval decision does not match its pending review")
                self.extra["pending_approval"] = {**pending, "decision": "approved" if body["approved"] else "denied"}
                self.shared_review_decisions[review_id] = {"turn_id": self.writer.id, "sequence": sequence, **body}
            elif kind == DARWIN_HOOK_SKIPPED:
                recovery = self._post_tool_hook_recovery()
                if recovery is None or body != {**recovery[0], "reviewed_at": sequence - 1}:
                    raise ValueError("The Darwin hook skip does not match its interrupted invocation.")
                self.skipped_post_tool_hooks[body["reviewed_at"]] = {
                    **body, "turn_id": self.writer.id, "sequence": sequence,
                    "state": "skipped", "outcome": "unknown" if self.extra.get("pending_tool_hook") else "not_run",
                }
                self.extra.update(recovery[1], pending_tool_hook=None)
            elif kind == DARWIN_SHELL_OBSERVED:
                from wairu.sessions.shell_recovery import validate_shell_observation

                effect = self.extra.get("darwin_effect") or {}
                binding = self.pending_shell_recovery()
                if (binding is None or body.keys() != {"effect", "reviewed_at", "observation"}
                        or body["effect"] != binding["effect"] or type(body["reviewed_at"]) is not int
                        or body["reviewed_at"] != sequence - 1):
                    raise ValueError("The observation does not match the pending reviewed local shell invocation.")
                observation = body["observation"]
                validate_shell_observation(observation)
                receipt = {"turn_id": self.writer.id, "effect": effect["id"], "reviewed_at": sequence - 1,
                           "sequence": sequence, "outcome": "unknown" if "unknown" in observation else "observed"}
                self.shell_owner_observations[effect["id"]] = (receipt, observation)
                skipped = {**effect, "state": "skipped"}
                self._project_effect(skipped, sequence, recovered=True)
                self.extra.update(darwin_effect=skipped, pending_shell_observation=binding)
            elif kind in ("question.requested", "question.resolved", "question.form.requested", "question.form.resolved",
                          "question.background.requested", "question.background.resolved"):
                from wairu.sessions.darwin_questions import apply_question_receipt

                apply_question_receipt(self, sequence, kind, body)
            elif kind == "darwin.completed":
                from wairu.sessions.darwin_findings import REQUIRED_FINDINGS
                from wairu.sessions.darwin_swarm_reports import SWARM_REPORT_COVERAGE

                if self.findings is not None:
                    if (contract_digest(body.get(REQUIRED_FINDINGS)) != contract_digest(self.findings.verdict(body, sequence - 1))
                            or type(body.get("findings_repair_attempts")) is not int
                            or body.get("findings_repair_attempts") != len(self.findings.deferrals)):
                        raise ValueError("Darwin completion differs from its verified findings.")
                elif REQUIRED_FINDINGS in body:
                    raise ValueError("Unexpected Darwin findings verdict.")
                if body.get(SWARM_REPORT_COVERAGE) != self.swarm_report_coverage():
                    raise ValueError("Darwin completion differs from its recorded Swarm report coverage.")
                if self.pending_question:
                    raise ValueError("Settle the recorded question before closing Darwin.")
                if self.response_contract is not None and (
                    not (settled := self.extra.get("structured_outcome"))
                    or contract_digest({key: body.get(key) for key in settled}) != contract_digest(settled)
                    or ("structured_response" in body) != ("structured_response" in settled)
                ):
                    raise ValueError("Darwin completion differs from the recorded schema outcome.")
                if ("required_check_final_inputs" in body
                        or (self.opening.get("observe_required_check_edits") and self.extra.get("terminal_verified"))):
                    report, images = self._terminal_verifier_completion_inputs()
                    observations = body.get("required_check_final_inputs")
                    if "required_check_final_inputs" in body and not isinstance(observations, list):
                        raise ValueError("Closing Darwin verifier observations must be a list.")
                    if body.get("required_check") != validate_final_verifier_edits(report, images, observations):
                        raise ValueError("Darwin completion differs from the recorded verifier outcome.")
                if self.writer.category == DARWIN_RECORDING and self.opening.get("verify_after_edits"):
                    from wairu.sessions.darwin_edit_gate import DarwinEditGate
                    from wairu.sessions.required_edits import valid_observed_edit_completion

                    gate = DarwinEditGate(self)
                    report, _ = self._terminal_verifier_completion_inputs()
                    if (report is None or body.get("required_check") != report
                            or not valid_observed_edit_completion(gate.paths, gate.result_images(), body)
                            or (report["status"] == "passed" and body["required_edits"]["status"] != "passed")):
                        raise ValueError("Darwin completion differs from the recorded named edits or verifier.")
                self.completed = body
            elif kind == "darwin.abandoned" and self.writer.category == INTERACTIVE_DARWIN_RECORDING:
                self.abandoned = True
            else:
                raise ValueError("Unknown Darwin turn receipt.")
        else:
            raise ValueError("Invalid Darwin turn receipt ordering.")

    def _validate_focused_decline(self, body):
        config = self.opening["darwin_config"]
        verdict = self.extra.get("edit_verdict") or {}
        report = verdict.get("report", {})
        iteration = body.get("iteration")
        declined = body[FOCUSED_DECLINE]
        calls = self.extra.get("tool_calls", [])
        snapshot = body.get("state") or {}
        if (not refocus_after_repair_read(config) or report.get("status") != "failed"
                or type(failed_at := report.get("iteration")) is not int or type(iteration) is not int
                or iteration != failed_at + edit_focus_after(config) + 1
                or body.get("tool_calls") != calls or body.get("final_ready") is not False
                or snapshot.get("metrics", {}).get("iteration_count") != iteration or snapshot.get("final_answer")
                or (self.extra.get(FOCUSED_DECLINE) or {}).get("candidate") == verdict.get("candidate_sha256")
                or declined != {"iteration": iteration, "candidate": verdict.get("candidate_sha256"), "tool_calls": len(calls)}):
            raise ValueError("Invalid deferred Darwin repair decision.")

    def _validate_focused_correction(self, body):
        from wairu.sessions.tool_outcomes import FOCUSED_PATCH_REJECTED

        config = self.opening["darwin_config"]
        verdict = self.extra.get("edit_verdict") or {}
        report = verdict.get("report") or {}
        iteration = body.get("iteration")
        digest = verdict.get("candidate_sha256")
        calls = body.get("tool_calls")
        prior = self.extra.get(FOCUSED_CORRECTION) or {}
        decline = self.extra.get(FOCUSED_DECLINE) or {}
        snapshot = body.get("state") or {}
        failed_at = report.get("iteration")
        if (not correct_focused_rejection(config) or report.get("status") != "failed" or not digest
                or type(iteration) is not int or type(failed_at) is not int or prior.get("candidate") == digest
                or not isinstance(calls, list) or not calls or calls[:-1] != self.extra.get("tool_calls", [])
                or body.get("final_ready") is not False or snapshot.get("is_finished") is not False
                or snapshot.get("metrics", {}).get("iteration_count") != iteration
                or body[FOCUSED_CORRECTION] != {"iteration": iteration, "candidate": digest, "tool_calls": len(calls)}):
            raise ValueError("Invalid recorded Darwin focused patch correction.")
        last = calls[-1]
        if (not isinstance(last, dict) or last.get("name") not in {"patch_file", "patch_files"}
                or last != {"name": last["name"], "approved": False, "ok": False, "error_code": FOCUSED_PATCH_REJECTED}
                or (iteration != failed_at + edit_focus_after(config) + 1 and (
                    decline.get("candidate") != digest or iteration != decline["iteration"] + 2
                ))):
            raise ValueError("The Darwin correction requires a refused focused patch with no effect.")

    def _validate_settled_focused_decline(self, body, saved):
        config = self.opening["darwin_config"]
        receipt = body[SETTLED_FOCUSED_DECLINE]
        verdict = self.extra.get("edit_verdict") or {}
        latest = saved["recent"][-1] if saved and saved["recent"] else {}
        snapshot = body.get("state") or {}
        iteration = body.get("iteration")
        attempt = latest.get("number")
        was_open = self.attempts.get(attempt, {}).get("outcome")
        can_settle = was_open == "started" or (attempt in self.parent_attempts and was_open in {"unconfirmed", "interrupted", "failed"})
        if (not checkpoint_focused_decline(config) or not isinstance(receipt, dict)
                or receipt.keys() != {"attempt", "iteration", "candidate", "observation"}
                or type(receipt["attempt"]) is not int or receipt["attempt"] != attempt or not can_settle
                or (latest.get("phase"), latest.get("outcome")) != ("think", "completed")
                or type(iteration) is not int or iteration != self.extra.get("iteration", 0) + 1
                or receipt["iteration"] != iteration or snapshot.get("metrics", {}).get("iteration_count") != iteration
                or receipt["candidate"] != verdict.get("candidate_sha256") or verdict.get("report", {}).get("status") != "failed"
                or not isinstance(note := receipt["observation"], str) or not 0 < len(note) <= repair_evidence_limit(config)
                or snapshot.get("current_iteration") is not None or snapshot.get("is_finished") is not False
                or snapshot.get("final_answer") or body.get("final_ready") is not False
                or body.get("tool_calls") != self.extra.get("tool_calls", [])
                or any(self.extra.get(key) or body.get(key) for key in ("pending_approval", "pending_native_decision"))):
            raise ValueError("Invalid settled Darwin repair decline.")

    def _apply_pause(self, sequence, body):
        if self.opening.get(SHARED_DARWIN_PAUSE) is not True or len(body) != 1:
            raise ValueError("Invalid recorded Darwin pause boundary.")
        if DARWIN_PAUSED in body:
            pause = body[DARWIN_PAUSED]
            if (self.paused or not isinstance(pause, dict) or pause.keys() != {"command_id", "at"}
                    or not isinstance(pause["command_id"], str) or not re.fullmatch("[0-9a-f]{32}", pause["command_id"])
                    or type(pause["at"]) is not int or not 0 < pause["at"] < sequence):
                raise ValueError("Invalid recorded Darwin pause.")
            self.paused = {**pause, "sequence": sequence}
            self.pause_events[sequence] = DARWIN_PAUSED_EVENT
        else:
            if self.paused is None or body[DARWIN_RESUMED] != {
                "command_id": self.paused["command_id"], "pause_seq": self.paused["sequence"],
            }:
                raise ValueError("The Darwin resume does not match its saved pause.")
            self.paused = None
            self.pause_events[sequence] = DARWIN_RESUMED_EVENT

    def _require_grouped_patch_review(self, effect: dict, body: dict) -> None:
        from wairu.sessions.batch_patch import PATCH_FILES, valid_patch_proof

        approval = self.extra.get("pending_approval") or {}
        act = approval.get("act", {})
        action = act.get("action", {})
        patch = effect["patch_files"]
        decision = "approved" if self.repl_grouped_patches else "waiting"
        if (approval.get("kind") != "file" or approval.get("decision") != decision
                or approval.get("invalidated") or effect.get("tool") != PATCH_FILES
                or act.get("session_id") != self.session_id or action.get("name") != PATCH_FILES
                or not isinstance(action.get("arguments"), dict)
                or "pending_approval" not in body or body["pending_approval"] is not None
                or not valid_patch_proof(patch) or patch["token"] != effect["id"]
                or patch["files"] != approval.get("patch_images")
                or effect.get("signature") != contract_digest({"tool": PATCH_FILES, "arguments": action["arguments"]})):
            raise ValueError("The grouped dispatch does not match its recorded workspace review.")

    def _check_participant_review(self, body: dict) -> None:
        if not (advice := self.opening.get("participant_guidance")):
            return
        from wairu.sessions.batch_patch import PATCH_FILES, valid_patch_proof
        from wairu.sessions.participant_guidance import participant_patch_manifest_allowed

        if approval := body.get("pending_approval"):
            if (approval.get("kind") != "file" or approval["act"]["action"]["name"] != PATCH_FILES
                    or not participant_patch_manifest_allowed(approval.get("patch_images"), advice)):
                raise ValueError("The saved Darwin patch review is outside the participant review scope.")
        effect = body.get("darwin_effect")
        archived = body.get("darwin_effect_history", ())
        recovered = body.get("darwin_recovered_effects", ())
        for receipt in (*([effect] if effect else []), *archived, *recovered):
            proof = receipt.get("patch_files")
            if (not self.repl_grouped_patches or receipt.get("tool") != PATCH_FILES or not valid_patch_proof(proof)
                    or proof["token"] != receipt["id"] or not participant_patch_manifest_allowed(proof["files"], advice)):
                raise ValueError("The Darwin effect is outside the participant patch review scope.")
            if receipt is effect and receipt["state"] == "started":
                self._require_grouped_patch_review(receipt, body)
            elif self._participant_patch_proofs.get(receipt["id"]) != self._participant_patch_digest(receipt):
                raise ValueError("The Darwin patch result does not match its recorded participant review.")

    @staticmethod
    def _participant_patch_digest(effect: dict) -> str:
        return contract_digest({"patch": effect["patch_files"], "signature": effect["signature"]})

    def _project_effect(self, effect: dict, sequence: int, *, recovered: bool) -> None:
        if "participant_guidance" in self.opening and effect["state"] == "started":
            self._participant_patch_proofs[effect["id"]] = self._participant_patch_digest(effect)
        if effect.get("swarm") and effect["state"] == "started" and effect["id"] not in self.native_effects:
            from wairu.sessions.swarm_parent import SWARM_BATCH_LIMIT_MESSAGE

            if (swarm_usage := self.swarm_batch_usage()) and swarm_usage["started"] >= swarm_usage["limit"]:
                raise ValueError(SWARM_BATCH_LIMIT_MESSAGE)
        if effect.get("patch_files") and self.writer.category == DARWIN_RECORDING and not self.headless_grouped_patches:
            raise ValueError("The grouped patch does not have recorded headless authority.")
        if (effect["state"] == "started" and not recovered
                and (limit := self.opening.get("darwin_config", {}).get(REPAIR_EVIDENCE_LIMIT))
                and (replacement := approved_replacement_text(
                    self.writer.workspace, effect, self.extra.get("pending_approval") or {},
                    paths=self.opening["verify_after_edits"], limit=limit,
                ))):
            self.file_edit_replacements[effect["id"]] = replacement
        if effect.get("reviewed_shell") and effect["state"] == "started" and "shell_command" not in effect:
            approval = self.extra.get("pending_approval") or {}
            action = approval.get("act", {}).get("action", {})
            if (approval.get("kind") == "shell" and action.get("name") == "run_command"
                    and isinstance(arguments := action.get("arguments"), dict)
                    and isinstance(command := arguments.get("command"), str)
                    and effect.get("signature") == contract_digest({"tool": "run_command", "arguments": arguments})):
                self.reviewed_shell_commands[effect["id"]] = contract_digest({"command": command})
        if ((image := effect.get("file_edit")) and effect["state"] in ("succeeded", "failed")
                and effect.get("evidence", {}).get("revision") == image["after"]):
            self.file_edit_receipts[effect["id"]] = ((image,), effect["state"])
            self.file_edit_sequences[effect["id"]] = sequence
        elif self.workspace_grouped_patches and effect.get("patch_files"):
            from wairu.sessions.darwin_effects import confirmed_grouped_patch

            if confirmed_grouped_patch(effect):
                images = tuple(image for image, state in zip(effect["patch_files"]["files"],
                               effect["evidence"]["patch_states"], strict=True) if state == "after")
                if images:
                    self.file_edit_receipts[effect["id"]] = (images, "succeeded")
                    self.file_edit_sequences[effect["id"]] = sequence
        if self.findings is not None:
            self.findings.settled_swarm(effect)
        self.native_effects[effect["id"]] = {
            **{key: effect[key] for key in ("id", "tool", "state")},
            **({"council_id": council["child"]} if (council := effect.get("private_council")) else {}),
            **({"swarm_id": swarm["batch"]} if (swarm := effect.get("swarm")) else {}),
            "recovered": recovered,
        }

    def _project_shell_exit(self, effect: dict, sequence: int) -> None:
        if (effect["id"] in self.shell_exits or effect.get("reviewed_shell") is not True
                or effect["tool"] != "run_command" or effect["state"] not in {"succeeded", "failed"}):
            return
        evidence = effect.get("evidence", {})
        if not isinstance(evidence, dict):
            return
        exit_code = evidence.get("exit_code")
        timed_out = evidence.get("timed_out", False)
        if type(exit_code) is not int or type(timed_out) is not bool:
            return
        shell_exit = {"effect": effect["id"], "sequence": sequence, "exit_code": exit_code, "timed_out": timed_out}
        if (effect["state"] == "failed" and exit_code > 0 and not timed_out
                and valid_compiler_locations(locations := effect.get("compiler_locations"))):
            shell_exit["compiler_locations"] = locations
        self.shell_exits[effect["id"]] = shell_exit

    def _shell_action_at_dispatch(self, effect: dict | None) -> dict | None:
        if not effect or effect.get("state") != "started":
            return self.inflight_shell_action if effect and effect.get("state") == "unknown" else None
        if effect.get("reviewed_shell") is not True:
            return None
        if (self.writer.category == DARWIN_RECORDING
                and self.opening.get("darwin_config", {}).get("headless_observe_shell_results") is not True):
            return None
        approval = self.extra.get("pending_approval") or {}
        act = approval.get("act") or {}
        action = act.get("action") or {}
        if (approval.get("kind") != "shell" or approval.get("decision") not in {"waiting", "approved"}
                or effect["tool"] != action.get("name") or act.get("session_id") != self.session_id
                or effect["signature"] != contract_digest({"tool": "run_command", "arguments": action.get("arguments")})):
            return None
        return {"effect": effect["id"], "act": act}

    def pending_shell_recovery(self) -> dict | None:
        from wairu.sessions.darwin_effects import OBSERVATION_KEYS

        effect = self.extra.get("darwin_effect") or {}
        binding = self.inflight_shell_action
        if (binding is None or binding["effect"] != effect.get("id") or effect.get("state") not in {"started", "unknown"}
                or effect["id"] in self.shell_exits or not self.pending or self.unconfirmed_provider_attempt is not None
                or self.extra.get("pending_verifier") or self.extra.get("pending_tool_hook")
                or self.extra.get("pending_approval") or self.extra.get("pending_native_decision")
                or any(self.extra.get(key) is not None for key in OBSERVATION_KEYS)):
            return None
        return binding

    async def resolve_shell(self, effect: str, at: int, observation: dict) -> dict:
        from wairu.sessions.shell_recovery import prepare_darwin_shell_observation
        from wairu.sessions.turn_cancellation import require_no_cancel

        observation = prepare_darwin_shell_observation(observation)
        with self.recovery_coordinator.claim():
            await asyncio.to_thread(self.load)
            if saved := self.shell_owner_observations.get(effect):
                receipt, existing = saved
                if receipt["reviewed_at"] != at or existing != observation:
                    raise ValueError("This shell invocation already has an operator observation.")
                return receipt
            if self.writer.tail != at:
                raise JournalConflict("Turn changed. Inspect its current recovery cursor.")
            binding = self.pending_shell_recovery()
            if binding is None or effect != binding["effect"]:
                raise ValueError("Choose the pending reviewed local shell invocation in this turn.")
            await self._append(DARWIN_SHELL_OBSERVED, {"effect": effect, "reviewed_at": at, "observation": observation},
                               before_insert=partial(require_no_cancel, workspace=self.writer.workspace,
                                                     turn=self.writer.id, kind="effect.started"))
            return self.shell_owner_observations[effect][0]

    async def _append(self, kind: str, body: dict, *, before_insert=None):
        sequence = await self.writer.record(str(self.writer.tail + 1), kind, body, before_insert=before_insert)
        self._apply(sequence, kind, body)
        if self.commit_event is not None:
            self.commit_event.set()

    async def authorize_pool_retry(self, at: int):
        with self.writer.claim():
            self.load()
            if self.writer.tail != at:
                raise JournalConflict("Turn changed. Inspect its current recovery cursor.")
            self.check_resume_boundary()
            if not (candidates := self.pool_retry_offer()):
                raise ValueError("Only a fully rate-limited recorded headless Darwin pool walk can be retried here.")

            def verify_charges(db):
                for number in candidates:
                    check_pool_rejection(db, self, self.parent_attempts[number])

            await self._append(PARENT_POOL_RETRY, {"reviewed_at": at, "attempts": candidates}, before_insert=verify_charges)
            return self.pool_retry_authorization

    def pool_retry_offer(self):
        return pool_retry_candidates(self) if self.writer.category == DARWIN_RECORDING else []

    @property
    def pending_pool_retry(self):
        authorization = self.pool_retry_authorization
        if (self.pending and authorization is not None
                and authorization["attempts"][-1] == len(self.parent_attempts) > self.parent_phase_anchor):
            return authorization
        return None

    async def open(self, body: dict, route: FlyDarwinRoute, cycle_seconds: float | None, *, version=1,
                   dialogue_scope: tuple[str, str] | None = None, inline_images=(), background_reply=None,
                   attached_submission=None, local_followup=None):
        command = attached_submission.command_id if attached_submission is not None else None
        if ("submission_id" in body) != (attached_submission is not None) or body.get("submission_id") != command:
            raise ValueError("Invalid companion submission in the Darwin opening.")
        if attached_submission and (
            self.writer.category != INTERACTIVE_DARWIN_RECORDING or not attached_submission.include_darwin
            or background_reply is not None or "background_reply" in body or body.get("prompt") != body.get("display_prompt")
        ):
            raise ValueError("Invalid companion submission in the Darwin opening.")
        if ("local_followup" in body) != (local_followup is not None) or (local_followup and (
            self.writer.category != INTERACTIVE_DARWIN_RECORDING or body.get("editor_buffer_guard")
            or attached_submission or background_reply or body["local_followup"] is not True
            or body.get("display_prompt") != local_followup.text or body.get("prompt") != local_followup.text
        )):
            raise ValueError("Invalid queued follow-up in the Darwin opening.")
        blobs = ()
        if inline_images:
            from wairu.sessions.darwin_editor_images import prepare_recorded_images

            editor = body.get("editor_buffer_guard") is True
            if (self.writer.category != INTERACTIVE_DARWIN_RECORDING or PARENT_SPEND in body
                    or editor != (version == DARWIN_EDITOR_IMAGES_VERSION)):
                raise ValueError("Images require a recorded Darwin terminal or ACP session without a parent budget.")
            manifest, blobs = await asyncio.to_thread(prepare_recorded_images, inline_images, terminal=not editor)
            body = {**body, ("editor_images" if editor else "terminal_images"): manifest}
            if not editor:
                version |= _DARWIN_TERMINAL_IMAGES_OFFSET

        def require_idle(db):
            from wairu.sessions.coding_receipts import require_current_dialogue, require_idle_recorded_conversation
            from wairu.sessions.session_plans import require_plan_pin
            from wairu.sessions.turn_submissions import bind_submission

            require_idle_recorded_conversation(db, self.writer.workspace, self.writer.parent)
            require_plan_pin(db, self.writer.workspace, self.writer.parent, None, None)
            if advice := body.get("participant_guidance"):
                from wairu.sessions.participant_guidance import require_saved_participant_guidance

                writer = self.writer
                require_saved_participant_guidance(db, writer.journal, writer.workspace, writer.parent, advice)
            if dialogue_scope is not None:
                require_current_dialogue(db, self.writer.workspace, self.writer.parent, *dialogue_scope)
            bind_submission(
                db, self.writer.workspace, self.writer.parent, self.writer.id, body.get("display_prompt"), attached_submission,
                response_schema=(body.get("response_contract") or {}).get("schema"),
            )
            if local_followup is not None:
                from wairu.sessions.followups import bind_followup

                bind_followup(db, self.writer.workspace, self.writer.parent, self.writer.id,
                              body["display_prompt"], local_followup, inline_images)
            if blobs:
                from wairu.sessions.darwin_editor_images import insert_recorded_images

                insert_recorded_images(db, self.writer.id, blobs)
            if body.get("darwin_questions", {}).get("background"):
                from wairu.sessions.background_questions import install_background_questions

                install_background_questions(db)
            if background_reply is not None:
                from wairu.sessions.background_questions import bind_background_followup, darwin_background_source

                writer = self.writer
                source = darwin_background_source(db, writer.workspace, writer.parent, background_reply.origin)
                if (route.to_dict() != source.pop("darwin_route")
                        or any(body.get(key) != value for key, value in source.items())):
                    raise JournalConflict("The Darwin follow-up needs its original model, effort and tool authority.")
                bind_background_followup(db, writer.workspace, writer.parent, writer.id,
                                         body["display_prompt"], background_reply, engine="darwin")

        if body.get("verifier_arguments") is not None:
            version += _DARWIN_UNITTEST_OUTPUT_OFFSET
        if phase_input_limit(body.get("darwin_config", {})):
            # Older readers must fail closed instead of resuming without the pinned limit.
            version += _DARWIN_INPUT_LIMIT_OFFSET
        config = body.get("darwin_config", {})
        history_limits = darwin_history_limits(config)
        if history_limits:
            version += _DARWIN_HISTORY_LIMITS_OFFSET
        if retry_history_iterations(config):
            version += _DARWIN_HISTORY_RETRY_OFFSET
        if retry_history_iterations(config, finalize=True):
            version += _DARWIN_SYNTHESIS_RETRY_OFFSET
        repeat_enabled = preserve_repeated_retry_results(config, default=True)
        if (repeat_enabled and PARENT_SPEND not in body
                and version & (_DARWIN_HISTORY_RETRY_OFFSET | _DARWIN_SYNTHESIS_RETRY_OFFSET)):
            body = {**body, "darwin_config": {**config, RETRY_PRESERVE_REPEATED_RESULTS: True}}
            version |= _DARWIN_RETRY_REPEATED_RESULTS_OFFSET
        elif RETRY_PRESERVE_REPEATED_RESULTS in config:
            body = {**body, "darwin_config": {**config, RETRY_PRESERVE_REPEATED_RESULTS: False}}
        if recover_read_decisions(body.get("darwin_config", {})):
            version += _DARWIN_READ_DECISION_OFFSET
        if self.writer.category == DARWIN_RECORDING and pin_headless_buffered_requests(body.get("darwin_config", {})):
            version += _DARWIN_BUFFERED_RETRY_OFFSET
            if body["darwin_config"].get("live_source_limits"):
                version += _DARWIN_BUFFERED_SOURCE_OFFSET
        elif (self.writer.category == DARWIN_RECORDING and PARENT_SPEND not in body
              and _pins_headless_stream_requests(_base_recording_version(version), body.get("darwin_config", {}))
              and body["darwin_config"].get("live_source_limits")):
            version += _DARWIN_STREAM_SOURCE_OFFSET
        if self.writer.category == INTERACTIVE_DARWIN_RECORDING and pin_terminal_requests(body.get("darwin_config", {})):
            version += _DARWIN_TERMINAL_RETRY_OFFSET
        if body.get("darwin_config", {}).get("read_post_hook_scope") is not None:
            version += _DARWIN_READ_POST_HOOK_OFFSET
        if "live_source_limits" in body.get("darwin_config", {}):
            version += _DARWIN_LIVE_SOURCE_OFFSET
        from wairu.sessions.darwin_source_history import UNVERIFIED_HISTORY_POLICY

        if body.get("darwin_config", {}).get(UNVERIFIED_HISTORY_POLICY) is True:
            version += _DARWIN_UNVERIFIED_HISTORY_OFFSET
        for name, offset in _DARWIN_STATE_FEATURES.items():
            if body.get("darwin_config", {}).get(name) is True:
                version += offset
        if HEADLESS_NATIVE_PROMPT in body.get("darwin_config", {}):
            version += _DARWIN_HEADLESS_PROMPT_OFFSET
        if self.writer.category == DARWIN_RECORDING and "verify_after_edits" in body:
            version += _DARWIN_HEADLESS_EDIT_GATE_OFFSET
        if "headless_tool_scope" in body:
            version += _DARWIN_HEADLESS_TOOL_SCOPE_OFFSET
        if "participant_guidance" in body:
            version += _DARWIN_PARTICIPANT_REVIEW_OFFSET
        from wairu.sessions.darwin_findings import DARWIN_FINDINGS
        from wairu.sessions.darwin_swarm_reports import SWARM_COVERAGE_LIMIT, SWARM_REPORT_CARRY, swarm_report_context_limit

        if DARWIN_FINDINGS in body:
            version += _DARWIN_FINDINGS_OFFSET
            if (preserve_retry_finding_lines(config) and PARENT_SPEND not in body
                    and RETRY_EXCERPT_FIELDS.intersection(history_limits)):
                body = {**body, DARWIN_FINDINGS: {**body[DARWIN_FINDINGS], RETRY_PRESERVE_FINDING_LINES: True}}
        if swarm_report_context_limit(body.get("darwin_config", {})):
            version += _DARWIN_SWARM_REPORT_CONTEXT_OFFSET
        if SWARM_REPORT_CARRY in body.get("darwin_config", {}):
            version += _DARWIN_SWARM_REPORT_CARRY_OFFSET
        if SWARM_COVERAGE_LIMIT in body.get("darwin_config", {}):
            version += _DARWIN_SWARM_REPORT_COVERAGE_OFFSET
        if body.get("darwin_config", {}).get("headless_named_edit_progress") is True:
            version += _DARWIN_EDIT_PROGRESS_OFFSET
        if repair_evidence_limit(body.get("darwin_config", {})):
            version += _DARWIN_NAMED_EDIT_REPAIR_OFFSET
        if edit_focus_after(body.get("darwin_config", {})):
            version += _DARWIN_NAMED_EDIT_FOCUS_OFFSET
        if scope_focused_patch_schema(body.get("darwin_config", {})):
            version += _DARWIN_NAMED_EDIT_SCHEMA_OFFSET
        if correct_focused_rejection(body.get("darwin_config", {})):
            version += _DARWIN_NAMED_EDIT_CORRECT_OFFSET
        if continue_after_focused_decline(body.get("darwin_config", {})):
            version += _DARWIN_NAMED_EDIT_DECLINE_OFFSET
        if refocus_after_repair_read(body.get("darwin_config", {})):
            version += _DARWIN_NAMED_EDIT_RETURN_OFFSET
        if checkpoint_focused_decline(body.get("darwin_config", {})):
            version += _DARWIN_NAMED_EDIT_SETTLE_OFFSET
        await self._append("darwin.opened", {
            **body, "version": version, FLY_DARWIN_ROUTE: route.to_dict(),
            "deadline": time.time() + cycle_seconds if cycle_seconds is not None else None,
        }, before_insert=require_idle if self.writer.category == INTERACTIVE_DARWIN_RECORDING else None)

    async def checkpoint(self, *, session_id: str, extra: dict, tokens_used=0, cost_usd=0.0, before_insert=None):
        if session_id != self.session_id:
            raise ValueError("Darwin checkpoint belongs to another turn.")
        self._check_participant_review(extra)
        if "pending_native_decision" in extra and extra["pending_native_decision"] is None and self.pending_question:
            from wairu.sessions.darwin_stream import DarwinStop

            raise DarwinStop("awaiting_question", "Settle the recorded question before advancing Darwin.")
        guard = before_insert
        if "state" in extra and PARENT_SPEND in self.opening:
            from wairu.sessions.darwin_parent_spending import discard_parent_replies

            def guard(db):
                if before_insert is not None:
                    before_insert(db)
                discard_parent_replies(db, self.writer.id, len(self.parent_attempts))

        await self._append("darwin.checkpoint", extra, before_insert=guard)

    async def open_question(self, kind: str, request: dict):
        from wairu.sessions.turn_pausing import require_no_pause

        await self._append(kind, request, before_insert=lambda db: require_no_pause(db, self.writer.workspace, self.writer.id))

    @property
    def pending_question(self) -> dict | None:
        if not self.pending or not self.questions:
            return None
        key = next(reversed(self.questions))
        return None if key in self.question_resolutions else self.questions[key]

    async def complete(self, result: dict):
        from wairu.sessions.darwin_findings import REQUIRED_FINDINGS
        from wairu.sessions.darwin_swarm_reports import SWARM_REPORT_COVERAGE

        if self.pending_question:
            raise ValueError("Settle the recorded question before closing Darwin.")
        report, images = self._terminal_verifier_completion_inputs()
        if self.opening.get("verify_after_edits"):
            from wairu.sessions.darwin_edit_gate import DarwinEditGate

            gate = DarwinEditGate(self)
            if report and report["status"] == "passed" and not await gate.confirm(gate.verdict.get("candidate") or {}):
                raise ValueError("The verified edit images changed before the recorded turn could close.")
            if self.writer.category == DARWIN_RECORDING:
                from wairu.sessions.required_edits import observed_edit_completion

                if report is None:
                    raise ValueError("The named Darwin edit check has no saved outcome.")
                edits = await asyncio.to_thread(observed_edit_completion, gate.paths, gate.result_images())
                if report["status"] == "passed" and edits["required_edits"]["status"] != "passed":
                    raise ValueError("The verified edit images changed before the recorded turn could close.")
                result = {**result, "required_check": report, **edits}
        if report is not None and self.opening.get("observe_required_check_edits"):
            result = {**result, "required_check": report}
        if images:
            observations = await asyncio.to_thread(observe_edit_images, images)
            result = {**result, "required_check": validate_final_verifier_edits(report, images, observations),
                      "required_check_final_inputs": observations}
        if coverage := self.swarm_report_coverage():
            result = {**result, SWARM_REPORT_COVERAGE: coverage}
        if self.findings is not None:
            if self.extra.get("answer_truncated") is True and "response_validation" not in result:
                result = {**result, "output_truncated": True}
            result = {**result, REQUIRED_FINDINGS: self.findings.verdict(result, self.writer.tail),
                      "findings_repair_attempts": len(self.findings.deferrals)}
        published = result
        if self.opening.get("darwin_steering") == 1:
            result = {**result, "darwin_steering": 1}
        discard = (partial(discard_headless_request, turn=self.writer.id)
                   if self.pins_headless_stream_requests or self.pins_headless_buffered_requests else None)
        if PARENT_SPEND in self.opening:
            from wairu.sessions.darwin_parent_spending import discard_parent_replies

            discard = partial(discard_parent_replies, turn=self.writer.id)
        await self._append("darwin.completed", result, before_insert=discard)
        return published

    def _terminal_verifier_completion_inputs(self):
        if not self.extra.get("terminal_verified"):
            return None, {}
        report = self.extra.get("check_report")
        images = terminal_verifier_edit_images(self) if report and report["status"] == "passed" else {}
        return report, images

    async def record_operator_interrupt(self):
        # Reload after draining cancelled writes. A companion may have settled
        # the one outstanding review while the local owner was stopping.
        await asyncio.to_thread(self.load)
        if self.pending:
            try:
                await self._append("darwin.checkpoint", {"operator_interrupted": True})
            except JournalConflict:
                await asyncio.to_thread(self.load)
                if self.pending:
                    await self._append("darwin.checkpoint", {"operator_interrupted": True})

    async def abandon(self, cursor: str):
        if (self.writer.category != INTERACTIVE_DARWIN_RECORDING or not self.pending or self.cursor != cursor):
            raise ValueError("Recorded turn changed. Use /recovery to review the current cursor.")
        await self._append("darwin.abandoned", {})

    def _post_tool_hook_recovery(self) -> tuple[dict, dict] | None:
        if not self.pending:
            return None
        if (job := self.extra.get(VERIFIER_POST_HOOK)) is not None and not self.has_skipped_verifier_hook(job):
            return {"effect": job, "tool": "run_command", "phase": "post_tool"}, {}
        if (read_hook := self.extra.get(READ_POST_HOOK)) and read_hook["observation"]:
            return {"effect": read_hook["observation"], "tool": read_hook["tool"], "phase": "post_tool"}, {READ_POST_HOOK: None}
        interactive = self.writer.category == INTERACTIVE_DARWIN_RECORDING
        if not interactive and self.opening.get("local_hook_recovery") is not True:
            return None
        hook = self.extra.get("pending_tool_hook") or {}
        if not hook and (due := self._due_local_hook_status()):
            name = due["tool"]
        elif hook.get("phase") == "post_tool":
            name = hook["tool"]
        else:
            return None
        if not interactive:
            from wairu.sessions.batch_patch import PATCH_FILES
            from wairu.sessions.mutation_preview import MUTATING_FILE_TOOLS

            config = self.opening["darwin_config"]
            if name == "run_command":
                if config.get("headless_observe_shell_results") is not True:
                    return None
            elif name == PATCH_FILES:
                if not self.headless_grouped_patches:
                    return None
            elif name not in MUTATING_FILE_TOOLS or config.get("headless_observe_file_edits") is not True:
                return None
        if name not in _COORDINATION_CHILD_IDS:
            return self._local_post_tool_hook_recovery(name)
        if not self.binds_coordination_at_dispatch:
            return None
        post_hook = self.extra.get("pending_coordination_post_hook")
        observation = self.extra.get("pending_coordination_observation")
        if not post_hook or not observation or post_hook["effect"] != observation["effect"]:
            return None
        effect = self.native_effects.get(observation["effect"], {})
        if (observation["act"]["action"]["name"] != name
                or effect.get("tool") != name or effect.get("state") not in ("succeeded", "failed")
                or not effect.get(_COORDINATION_CHILD_IDS[name])):
            return None
        target = {"effect": observation["effect"], "tool": name, "phase": "post_tool"}
        return target, {"pending_coordination_post_hook": None}

    def _due_local_hook_status(self) -> dict | None:
        from wairu.sessions.darwin_effects import DUE_LOCAL_POST_HOOK

        if (read_hook := self.extra.get(READ_POST_HOOK)) and read_hook["observation"] and not self.extra.get("pending_tool_hook"):
            return {"effect": read_hook["observation"], "tool": read_hook["tool"],
                    "has_saved_input": read_hook["summary"] is not None}
        due = self.extra.get(DUE_LOCAL_POST_HOOK)
        if due and not self.extra.get("pending_tool_hook") and (effect := self.native_effects.get(due["effect"])):
            return {"effect": due["effect"], "tool": effect["tool"], "has_saved_input": due["summary"] is not None}
        return None

    def _validate_read_post_hook(self, body: dict) -> None:
        from wairu.sessions.hooks import valid_post_tool_summary

        previous = self.extra.get(READ_POST_HOOK)
        saved = body[READ_POST_HOOK]
        if saved is None:
            if previous is not None and (
                (previous["observation"] is None and "iteration" in body and not self.extra.get("pending_tool_hook"))
                or (previous["observation"] is not None and "pending_tool_hook" in body and body["pending_tool_hook"] is None
                    and self.extra.get("pending_tool_hook") == {"phase": "post_tool", "tool": previous["tool"]})
            ):
                return
            raise ValueError("The Darwin read hook cannot clear before its settlement.")
        scope = self.opening["darwin_config"].get("read_post_hook_scope")
        action = (self.extra.get("pending_native_decision") or {}).get("proposal", {}).get("action", {})
        if (previous is not None or scope is None or not isinstance(saved, dict)
                or saved.keys() != {"tool", "scope", "risk", "summary", "observation"}
                or saved["scope"] != scope or saved["tool"] != action.get("name")
                or saved["risk"] not in ("low", "medium", "high")
                or "pending_native_decision" not in body or body["pending_native_decision"] is not None
                or self.extra.get("pending_tool_hook")):
            raise ValueError("The Darwin read hook does not match its recorded tool decision.")
        if saved["observation"] is None:
            if (saved["summary"] is None and READ_OBSERVATION not in body
                    and body.get("pending_tool_hook") == {"phase": "post_tool", "tool": saved["tool"]}):
                return
        else:
            read = body.get(READ_OBSERVATION) or {}
            if (read.get("digest") == saved["observation"] and read.get("act", {}).get("action") == action
                    and "pending_tool_hook" not in body and (saved["summary"] is None
                    or valid_post_tool_summary(saved["tool"], saved["summary"]) and saved["summary"]["success"])):
                return
        raise ValueError("The Darwin read hook is missing its original observation or admission.")

    def _local_post_tool_hook_recovery(self, name: str) -> tuple[dict, dict] | None:
        from wairu.sessions.darwin_effects import FILE_OBSERVATION, LOCAL_POST_HOOK, DarwinEffectCheckpoint, confirmed_grouped_patch

        draft = self.extra.get(LOCAL_POST_HOOK)
        key = "pending_shell_observation" if name == "run_command" else FILE_OBSERVATION
        if not isinstance(draft, dict) or draft.keys() != {key} or self.extra.get(key):
            return None
        binding = DarwinEffectCheckpoint._observation_binding(draft, key)
        if binding is None:
            return None
        candidates = [self.extra.get("darwin_effect"), *self.extra.get("darwin_recovered_effects", ())]
        receipt = next((row for row in candidates if row and row["id"] == binding["effect"]), None)
        if receipt is None or receipt["tool"] != name:
            return None
        confirmed = self.shell_exits if name == "run_command" else self.file_edit_receipts
        if receipt["id"] not in confirmed and not (self.workspace_grouped_patches and confirmed_grouped_patch(receipt)):
            return None
        if receipt["state"] not in {"succeeded", "failed"}:
            return None
        act = binding["act"]
        action = act["action"]
        arguments = action["arguments"]
        if corrected := binding.get("corrected_path"):
            arguments = {**arguments, "path": corrected}
        if (act["session_id"] != self.session_id or action["name"] != name
                or receipt["signature"] != contract_digest({"tool": name, "arguments": arguments})):
            return None
        target = {"effect": receipt["id"], "tool": name, "phase": "post_tool"}
        return target, DarwinEffectCheckpoint.local_hook_settlement({key: binding})

    def has_skipped_verifier_hook(self, job_id: str) -> bool:
        return any(item["effect"] == job_id for item in self.skipped_post_tool_hooks.values())

    def _validate_verifier_pre_hook(self, body):
        from wairu.sessions.hooks import valid_hook_outcome

        saved = self.extra.get(VERIFIER_PRE_HOOK)
        record = body[VERIFIER_PRE_HOOK]
        if record is None:
            if saved and "outcome" in saved and body.get("pending_verifier") is False and "check_report" in body:
                self.verifier_guard_edit_scope = None
                return
            raise ValueError("A saved verifier pre-tool guard can only clear with its verdict.")
        if (not isinstance(record, dict) or record.keys() - {"outcome"} != {"job"}
                or not isinstance(proof := record["job"], dict) or "pre_hook" not in proof):
            raise ValueError("Invalid recorded Darwin verifier pre-tool guard.")
        key = verifier_job_key(proof.get("iteration"), edit="candidate_sha256" in proof)
        arguments, iteration, scope = self._verifier_job_scope(key)
        if not valid_verifier_job(
            proof, self.writer.id, arguments, self.opening.get("deadline"), iteration=iteration, edit_scope=scope,
            terminal_plan=terminal_verifier_edit_plan(self) if key == TERMINAL_VERIFIER_JOB else (),
        ):
            raise ValueError("The pre-tool guard does not match the recorded Darwin verifier.")
        hook = {"phase": "pre_tool", "tool": "run_command", "verifier_job": proof["id"]}
        pending = self.extra.get("pending_tool_hook")
        if "outcome" not in record:
            if saved is None and pending is None and body.get("pending_tool_hook") == hook:
                self.verifier_guard_edit_scope = scope
                return
        elif (saved == {"job": proof} and pending == hook and "pending_tool_hook" in body
              and body["pending_tool_hook"] is None and valid_hook_outcome("pre_tool", record["outcome"])):
            return
        raise ValueError("Invalid recorded Darwin verifier pre-tool guard transition.")

    def _validate_verifier_post_hook(self, body):
        proof = pending_verifier_job(self) or {}
        if "post_hook" not in proof:
            raise ValueError("A Darwin verifier hook must belong to the pending job.")
        job_id = proof["id"]
        due = self.extra.get(VERIFIER_POST_HOOK)
        pending = self.extra.get("pending_tool_hook")
        hook = {"phase": "post_tool", "tool": "run_command", "verifier_job": job_id}
        if VERIFIER_POST_HOOK in body:
            if body[VERIFIER_POST_HOOK] == job_id and due is None and pending is None:
                return
            if (body[VERIFIER_POST_HOOK] is None and due == job_id
                    and (pending == hook or self.has_skipped_verifier_hook(job_id))
                    and body.get("pending_verifier") is False
                    and "pending_tool_hook" in body and body["pending_tool_hook"] is None):
                return
        elif (body["pending_tool_hook"] == hook and due == job_id and pending is None
              and not self.has_skipped_verifier_hook(job_id)):
            return
        raise ValueError("Invalid recorded Darwin verifier hook transition.")

    def skipped_hook_guidance(self) -> str:
        skipped = self.skipped_post_tool_hooks.values()
        tools = {entry["tool"] for entry in skipped if entry["outcome"] == "unknown"}
        guidance = []
        if tools.intersection(_COORDINATION_CHILD_IDS):
            guidance.append(_SKIPPED_COORDINATION_HOOK_GUIDANCE)
        if tools.difference(_COORDINATION_CHILD_IDS):
            guidance.append(_SKIPPED_LOCAL_HOOK_GUIDANCE)
        if any(entry["outcome"] == "not_run" for entry in skipped):
            guidance.append(_SKIPPED_UNSTARTED_HOOK_GUIDANCE)
        return "\n\n".join(guidance)

    async def skip_post_tool_hook(self, at: int) -> dict:
        """Keep the settled tool result after the owner skips its interrupted hook."""
        if type(at) is not int or at < 1:
            raise ValueError("Use the reviewed Darwin journal sequence.")
        writer = self.writer
        with self.recovery_coordinator.claim():
            await asyncio.to_thread(self.load)
            if saved := self.skipped_post_tool_hooks.get(at):
                return saved
            if writer.tail != at:
                raise ValueError("Recorded turn changed. Refresh recovery before skipping the hook.")
            recovery = self._post_tool_hook_recovery()
            if recovery is None:
                raise ValueError("This turn has no interrupted post-tool hook with a settled tool result.")
            target, _ = recovery
            await self._append(DARWIN_HOOK_SKIPPED, {**target, "reviewed_at": at})
            return self.skipped_post_tool_hooks[at]

    @property
    def recovery_coordinator(self) -> JournalWriter:
        writer = self.writer
        if writer.category == INTERACTIVE_DARWIN_RECORDING:
            from wairu.sessions.darwin_verifier_receipts import DarwinVerifierReceipts

            return DarwinVerifierReceipts(writer.parent, journal=writer.journal, workspace=writer.workspace).writer
        return writer

    def final_response_snapshot(self) -> dict | None:
        if not self.extra.get("final_ready") or (self.opening.get("verifier_arguments")
                                                  and not self.extra.get("terminal_verified")):
            return None
        return self.extra["state"]

    def recover_completion(self) -> dict | None:
        from wairu.repl.session import clean_assistant_text
        from wairu.sessions.darwin_stream import terminal_mode_from_termination_reason
        from wairu.sessions.darwin_swarm_reports import SWARM_REPORT_COVERAGE

        if (snapshot := self.final_response_snapshot()) is None:
            return None
        outcome = self.extra.get("structured_outcome") if self.response_contract is not None else {
            "response": clean_assistant_text(snapshot.get("final_answer") or ""),
        }
        if not outcome or (not outcome["response"] and "response_validation" not in outcome):
            return None
        reason = snapshot.get("termination_reason")
        usage = self.usage_summary()
        check = self.extra.get("check_report")
        return {
            "turn_id": self.writer.id, "session_id": self.session_id, "engine": "darwin", "turns": 1,
            **outcome, "iterations": self.extra["iteration"], "termination_reason": reason,
            "terminal_mode": "forced" if terminal_mode_from_termination_reason(reason) == "forced" else "converged",
            "usage": usage, "tokens_used": usage["total_tokens"], "tool_calls": self.extra.get("tool_calls", []),
            "native_effects": list(self.native_effects.values()),
            **({"required_check": check} if check else {}),
            **({SWARM_REPORT_COVERAGE: coverage} if (coverage := self.swarm_report_coverage()) else {}),
        }

    def _verifier_job_scope(self, key):
        early = key == CHECKPOINT_VERIFIER_JOB
        edit = key == EDIT_VERIFIER_JOB
        if (self.opening.get("supervise_required_check") is not True
                or (not edit and (key in self.extra or bool(self.extra.get("final_ready")) == early))
                or self.extra.get("terminal_verified") or self.extra.get("pending_verifier")
                or bool(self.opening.get("verify_after_edits")) != edit):
            raise ValueError("The Darwin verifier job does not match its recorded check.")
        arguments = self.opening["verifier_arguments"]
        iteration = self.extra.get("iteration", 0) if early or edit else None
        edit_scope = None
        if early:
            after = self.opening["darwin_config"].get("headless_check_after_iterations", 0)
            if (type(after) is not int or type(iteration) is not int or not 1 <= after <= iteration
                    or "checkpoint" in self.extra.get("check_report", {})):
                raise ValueError("The Darwin verifier job does not match its configured checkpoint.")
        if edit:
            from wairu.sessions.darwin_edit_gate import DarwinEditGate

            gate = DarwinEditGate(self)
            edit_scope = gate.verifier_scope()
            if edit_scope is None or gate.attempted(edit_scope[0]):
                raise ValueError("The Darwin verifier job does not match a fresh approved edit candidate.")
        return arguments, iteration, edit_scope

    def _validate_verifier_job(self, body, key):
        arguments, iteration, edit_scope = self._verifier_job_scope(key)
        if body.get("pending_verifier") is not True or self.extra.get("pending_tool_hook"):
            raise ValueError("The Darwin verifier job does not match its recorded check.")
        if key != TERMINAL_VERIFIER_JOB:
            report = body.get("check_report")
            if (type(iteration) is not int or not isinstance(report, dict)
                    or report.get("status") != "missing"
                    or report.get("command_sha256") != contract_digest({"command": arguments["command"]})
                    or report.get("checkpoint") != {"iteration": iteration, "status": "unconfirmed"}
                    or (key == CHECKPOINT_VERIFIER_JOB and report.get("checkpoint_after_iterations")
                        != self.opening["darwin_config"]["headless_check_after_iterations"])):
                raise ValueError("The Darwin verifier job does not match its recorded iteration checkpoint.")
        if not valid_verifier_job(
            body[key], self.writer.id, arguments, self.opening.get("deadline"), iteration=iteration, edit_scope=edit_scope,
            terminal_plan=terminal_verifier_edit_plan(self) if key == TERMINAL_VERIFIER_JOB else (),
        ):
            raise ValueError("Invalid recorded Darwin verifier job.")
        guard = self.extra.get(VERIFIER_PRE_HOOK)
        if "pre_hook" in body[key] or guard is not None:
            if not guard or guard["job"] != body[key] or guard.get("outcome", {}).get("allowed") is not True:
                raise ValueError("The Darwin verifier needs its saved pre-tool guard approval.")

    def swarm_batch_usage(self):
        from wairu.sessions.swarm_parent import SWARM_BATCH_LIMIT

        if limit := (self.opening.get("swarm_scope") or {}).get(SWARM_BATCH_LIMIT):
            return {"started": sum("swarm_id" in effect for effect in self.native_effects.values()), "limit": limit}
        return None

    def swarm_report_coverage(self):
        from wairu.sessions.darwin_swarm_reports import SWARM_REPORT_COVERAGE

        receipt = self.extra.get(SWARM_REPORT_COVERAGE)
        return receipt if receipt and receipt["view"] is not None else None

    def status(self):
        from wairu.sessions.darwin_dialogue import dialogue_metadata
        from wairu.sessions.darwin_swarm_reports import (
            SWARM_COVERAGE_LIMIT,
            SWARM_REPORT_CARRY,
            SWARM_REPORT_COVERAGE,
            SWARM_REPORT_PAGE,
        )
        from wairu.sessions.participant_guidance import participant_guidance_status

        route = FlyDarwinRoute.from_extra(self.opening)
        effect = self.extra.get("darwin_effect")
        last_shell_exit = next(reversed(self.shell_exits.values()), None)
        verifier = self.extra.get("edit_verdict") or {}
        checkpoint_job = self.extra.get(CHECKPOINT_VERIFIER_JOB)
        edit_job = self.extra.get(EDIT_VERIFIER_JOB)
        verifier_job = pending_verifier_job(self) or edit_job or self.extra.get(TERMINAL_VERIFIER_JOB) or checkpoint_job
        headless = self.writer.category == DARWIN_RECORDING
        worker_scope = self.opening.get("swarm_scope", {}) if headless else {}
        config = self.opening.get("darwin_config", {})
        stream_bytes = headless_stream_decision_limit(config) if headless else 0
        return {
            "turn_id": self.writer.id, "engine": "darwin",
            "state": "abandoned" if self.abandoned else "open" if self.pending else "completed",
            **({"local_followup": True} if self.opening.get("local_followup") else {}),
            **({"last_operator_interrupt": self.operator_interrupts[-1]} if self.operator_interrupts else {}),
            **({"paused": self.paused} if self.paused and self.pending else {}),
            "provider": route.provider, "model": route.model, "through_seq": self.writer.tail,
            "iterations": self.extra.get("iteration", 0), "usage": self.usage_summary(),
            **({"history_limits": history} if (history := darwin_history_limits(config)) else {}),
            **({HISTORY_RETRY_OPTION: iterations} if (iterations := self.history_retry_iterations) else {}),
            **({FINALIZE_RETRY_OPTION: iterations} if (iterations := self.synthesis_retry_iterations) else {}),
            **({RETRY_PRESERVE_REPEATED_RESULTS: self.preserves_repeated_retry_results}
               if self.history_retry_iterations or self.synthesis_retry_iterations else {}),
            **({RETRY_PRESERVE_FINDING_LINES: self.findings.preserve_retry_lines}
               if self.findings is not None and RETRY_EXCERPT_FIELDS.intersection(darwin_history_limits(config)) else {}),
            **({"history_retry": retry} if (retry := self.history_retry_status()) else {}),
            **({"required_findings": self.completed["required_findings"],
                "findings_repair_attempts": self.completed["findings_repair_attempts"]}
               if self.findings is not None and self.completed is not None else {}),
            **({"last_native_input": context} if (context := self.last_native_input()) else {}),
            **({"last_context_preflight": preflight} if (preflight := self.last_input_preflight()) else {}),
            **({"pool_input_exhausted_at": self.input_pool_exhausted} if self.input_pool_exhausted is not None else {}),
            **({"native_input_summary": totals} if (totals := self.native_input_summary()) else {}),
            "pending_provider_at": self.unconfirmed_provider_attempt,
            **({"provider_failure": failure} if (failure := self.latest_provider_failure()) else {}),
            **{key.removeprefix("darwin_"): self.extra[key]
               for key in (BUFFERED_SOURCE_BLOCK, STREAM_SOURCE_BLOCK, TERMINAL_SOURCE_BLOCK)
               if key in self.extra and self.extra[key]["attempt"] == self.unconfirmed_provider_attempt},
            **({"parent_budget_id": scope["budget"], **({"parent_pool": scope["pool"]["name"]} if "pool" in scope else {})}
               if (scope := self.opening.get(PARENT_SPEND)) else {}),
            **parent_pool_operator_status(self),
            **({"native_decision_stream_bytes": stream_bytes} if stream_bytes else {}),
            **({"headless_tool_scope": self.opening["headless_tool_scope"]} if "headless_tool_scope" in self.opening else {}),
            **participant_guidance_status(self.opening.get("participant_guidance"),
                                          read_scope=self.opening.get("participant_read_scope")),
            **({"swarm_readers": readers} if (readers := worker_scope.get("review_readers")) else {}),
            **({"swarm_require_reads": True} if worker_scope.get("require_reads") else {}),
            **({"swarm_batches": used} if (used := self.swarm_batch_usage()) else {}),
            **({SWARM_REPORT_CARRY: config[SWARM_REPORT_CARRY]} if SWARM_REPORT_CARRY in config else {}),
            **({SWARM_COVERAGE_LIMIT: config[SWARM_COVERAGE_LIMIT]} if SWARM_COVERAGE_LIMIT in config else {}),
            **({SWARM_REPORT_COVERAGE: coverage} if (coverage := self.swarm_report_coverage()) else {}),
            **({"last_swarm_report_page": page["address"]} if (page := self.extra.get(SWARM_REPORT_PAGE)) else {}),
            **({"swarm_reviewer": {"route": worker["grant"], "budget_id": worker_scope["budget_id"],
                                   "guarded": worker_scope["guarded_streams"]}}
               if (worker := worker_scope.get("worker_default")) else {}),
            **({"exact_provider_retry": True}
               if self.unconfirmed_provider_attempt in self.provider_request_pins else {}),
            **({"shared_provider_retry": receipt} if (receipt := self.pending_shared_provider_retry) else {}),
            "pending_verifier": self.extra.get("pending_verifier", False),
            **({"verifier_guard": guard["outcome"]["state"], "verifier_guard_allowed": guard["outcome"]["allowed"],
                "verifier_guard_job_id": guard["job"]["id"]}
               if (guard := self.extra.get(VERIFIER_PRE_HOOK)) and "outcome" in guard
               and not self.extra.get("pending_verifier") else {}),
            **({"verifier_job_id": verifier_job["id"]} if verifier_job else {}),
            **({"verifier_hook_due": True} if (job := self.extra.get(VERIFIER_POST_HOOK))
               and not self.has_skipped_verifier_hook(job) and not self.extra.get("pending_tool_hook") else {}),
            **({"checkpoint_verifier_job_id": checkpoint_job["id"]} if checkpoint_job else {}),
            **{key: {"count": len(images), "bytes": sum(item["bytes"] for item in images)}
               for key in ("editor_images", "terminal_images") if (images := self.opening.get(key))},
            **({"response_schema_sha256": self.response_contract.schema.digest} if self.response_contract is not None else {}),
            **({"response_repair_reason": repair["reason"]} if (repair := self.extra.get("response_repair")) else {}),
            **({"response_repair_format": "json_schema"}
               if self.extra.get("response_repair", {}).get("response_format") else {}),
            **({"response_validation": outcome["response_validation"]}
               if (outcome := self.extra.get("structured_outcome")) is not None else {}),
            **({"prior_dialogue": dialogue_metadata(dialogue)} if (dialogue := self.opening.get("prior_dialogue")) else {}),
            **({"dialogue_lookup": {key: lookup[key] for key in ("candidates", "limit", "bytes")}}
               if (lookup := self.opening.get("dialogue_lookup")) else {}),
            **({"last_stale_file_review": stale} if (stale := self.extra.get("last_stale_file_review")) else {}),
            **({"pending_approval": {"tool": approval["act"]["action"]["name"],
                                    "decision": approval_display_state(approval)}}
               if (approval := self.extra.get("pending_approval")) else {}),
            **({"pending_native_decision": {"tool": decision["proposal"]["action"]["name"],
                                           "attempt": decision["attempt"]}}
               if (decision := self.extra.get("pending_native_decision")) else {}),
            **({"pending_question": {key: question[key] for key in ("question_id", "sequence", "deadline_ms")}}
               if (question := self.pending_question) else {}),
            **({"pending_shell_observation": observed["effect"]}
               if (observed := self.extra.get("pending_shell_observation")) else {}),
            **({"pending_file_observation": {
                "effect": observation["effect"], "tool": observation["act"]["action"]["name"],
                "iteration": observation["act"]["iteration"],
            }} if (observation := self.extra.get("pending_file_observation")) else {}),
            **({"pending_editor_handoff": {
                "request_id": effect["editor_handoff"]["request_id"], "tool": effect["tool"],
                "mode": "versioned" if "versioned" in effect["editor_handoff"] else "manual",
            }} if (effect := self.extra.get("darwin_effect")) and effect["state"] == "started"
            and effect.get("editor_handoff") else {}),
            **({READ_OBSERVATION: read_observation_metadata(read)}
               if (read := self.extra.get(READ_OBSERVATION)) else {}),
            **({"unretained_hooked_read": read_hook["tool"]}
               if (read_hook := self.extra.get(READ_POST_HOOK)) and read_hook["observation"] is None else {}),
            **({"pending_coordination_observation": {
                "effect": observation["effect"], "tool": observation["act"]["action"]["name"],
                "iteration": observation["act"]["iteration"],
                **({"post_tool_pending": True} if self.extra.get("pending_coordination_post_hook") else {}),
            }} if (observation := self.extra.get("pending_coordination_observation")) else {}),
            **({"last_shell_exit": last_shell_exit} if last_shell_exit else {}),
            **({"resolvable_shell": binding["effect"]} if (binding := self.pending_shell_recovery()) else {}),
            **({"shell_owner_observation": next(reversed(self.shell_owner_observations.values()))[0]}
               if self.shell_owner_observations else {}),
            **({"pending_tool_hook": hook} if (hook := self.extra.get("pending_tool_hook")) else {}),
            **({"due_local_post_tool_hook": due} if (due := self._due_local_hook_status()) else {}),
            **({"skippable_post_tool_hook": recovery[0]} if (recovery := self._post_tool_hook_recovery()) else {}),
            **({"last_skipped_post_tool_hook": next(reversed(self.skipped_post_tool_hooks.values()))}
               if self.skipped_post_tool_hooks else {}),
            "required_check": (self.completed or {}).get("required_check", self.extra.get("check_report")),
            **({"required_edits": edits} if (edits := (self.completed or {}).get("required_edits")) else {}),
            **({"edit_gate": {"paths": paths, "status": verifier.get("report", {}).get("status", "waiting"),
                             "candidate_sha256": verifier.get("candidate_sha256")}}
               if (paths := self.opening.get("verify_after_edits")) else {}),
            "effect": ({
                **{key: effect[key] for key in ("id", "tool", "state")},
                **({"council_id": council["child"]} if (council := effect.get("private_council")) else {}),
                **({"swarm_id": swarm["batch"]} if (swarm := effect.get("swarm")) else {}),
            } if effect else None),
            "native_effects_count": len(self.native_effects),
        }

    @property
    def unconfirmed_provider_attempt(self) -> int | None:
        latest = self.attempts.get(len(self.attempts))
        if latest and (
            latest["outcome"] in ("started", "interrupted", "unconfirmed") or (
                latest["outcome"] == "failed" and PARENT_SPEND not in self.opening and not latest.get("request_not_sent")
                and ambiguous_darwin_provider_failure(latest.get("failure"))
            )
        ):
            return latest["number"]
        return None

    def latest_provider_failure(self) -> dict | None:
        latest = self.attempts.get(len(self.attempts), {})
        if self.pending and latest.get("outcome") != "completed" and (failure := latest.get("failure")):
            number = latest["number"]
            return {"attempt": number, "request_sequence": self.attempt_sequences[number], "diagnosis": failure,
                    **{key: latest[key] for key in ("provider", "configured_instance", "model", "phase", "request_not_sent")
                       if key in latest}}
        return None

    @property
    def pending_shared_provider_retry(self) -> dict | None:
        if self.pending and self.provider_retry_authorizations:
            latest = next(reversed(self.provider_retry_authorizations.values()))
            if latest["attempt"] == self.unconfirmed_provider_attempt:
                return latest
        return None

    def check_resume_boundary(self):
        if preflight := self.blocking_input_preflight():
            exhausted = "The recorded pool has no remaining eligible route. " if self.input_pool_exhausted else ""
            raise ValueError(f"{format_input_refusal(preflight['rejection'])} {exhausted}"
                             "The turn keeps its original limit. Start a new turn with less input or a higher limit.")
        if (retry := self.history_retry_status()) and retry.get("outcome") in {
            "started", "unconfirmed", "interrupted", "failed",
        }:
            label = "synthesis" if retry["phase"] == "finalize" else "decision"
            raise ValueError(f"The shorter Darwin {label} did not settle. Review its attempt before starting a new turn.")
        if (retry and retry["phase"] == "finalize" and retry.get("outcome") == "completed"
                and not (self.extra.get("final_ready") or self.extra.get(SYNTHESIS_REPLY))):
            raise ValueError("The shorter Darwin synthesis returned without an accepted answer. Review its attempt.")
        if self.extra.get("session_start") == "started":
            raise ValueError("Recorded Darwin startup was interrupted during session hooks. Review their effects before a new turn.")
        if self.extra.get("pending_verifier") and not pending_verifier_job(self):
            raise ValueError("The recorded Darwin verifier has an unknown outcome. Inspect its effects before a new turn.")
        if hook := self.extra.get("pending_tool_hook"):
            message = f"Darwin's {hook['phase']} hook for {hook['tool']} has an unknown outcome. Inspect its effects."
            if self.writer.category == DARWIN_RECORDING and self._post_tool_hook_recovery():
                message += self._headless_hook_skip_hint()
            raise ValueError(message)
        if (read_hook := self.extra.get(READ_POST_HOOK)) and read_hook["observation"] is None:
            raise ValueError("The Darwin read result was not retained at the post-tool hook boundary. Review the turn before abandoning it.")
        if (due := self._due_local_hook_status()) and not due["has_saved_input"]:
            message = "The saved post-tool hook input could not be retained."
            if self.writer.category == INTERACTIVE_DARWIN_RECORDING:
                message += " Inspect /recovery to skip the unstarted hook."
            elif self._post_tool_hook_recovery():
                message += self._headless_hook_skip_hint()
            raise ValueError(message)
        latest = self.attempts.get(len(self.attempts))
        if (PARENT_SPEND not in self.opening and latest and latest.get("phase") == "response_repair" and latest.get("outcome") == "failed"
                and self.unconfirmed_provider_attempt is None
                and self.extra.get("response_repair") and not self.extra.get("structured_outcome")):
            raise ValueError("The recorded Darwin response correction failed. Inspect its provider attempt before starting a new turn.")

    def _headless_hook_skip_hint(self) -> str:
        turn = self.writer.id
        return f" Review `wairu turn show {turn}` before `wairu turn skip-hook {turn} --at {self.writer.tail}`."

    def assert_can_resume(self, retry_provider_at: int | None):
        self.check_resume_boundary()
        if PARENT_SPEND in self.opening:
            if retry_provider_at is not None:
                resume = "/resume-turn" if self.writer.category == INTERACTIVE_DARWIN_RECORDING else "--resume-turn"
                raise ValueError(f"Use {resume} to recover a guarded phase from its original spending receipt.")
            return
        pending = self.unconfirmed_provider_attempt
        if pending is not None and retry_provider_at != pending:
            resume = ("/resume-turn" if self.writer.category == INTERACTIVE_DARWIN_RECORDING
                      else f"--resume-turn {self.writer.id}")
            raise ValueError(f"Darwin model attempt {pending} is unconfirmed. "
                             f"Use {resume} --retry-provider-at {pending} to continue.")
        if retry_provider_at is not None and pending is None:
            raise ValueError("No unconfirmed Darwin model attempt matches --retry-provider-at.")
        self.retry_provider_at = retry_provider_at

    def model_attempts(self):
        from wairu.sessions.darwin_attempts import FlyDarwinAttempts

        return FlyDarwinAttempts(self, Path(self.writer.workspace), self.session_id, self.extra, recorded_turn=True)

    def _apply_resend_sources(self, body, recent):
        from wairu.sessions.darwin_source_history import valid_resend_sources

        pin_field, block_field = self.resend_source_fields or (None, None)
        fields = {BUFFERED_SOURCE_PIN, BUFFERED_SOURCE_BLOCK, STREAM_SOURCE_PIN, STREAM_SOURCE_BLOCK,
                  TERMINAL_SOURCE_PIN, TERMINAL_SOURCE_BLOCK}
        expects_pin = (pin_field is not None and recent.get("phase") == "think"
                       and recent.get("outcome") == "started" and recent["number"] not in self.attempts)
        if fields.intersection(body) - {pin_field, block_field} or expects_pin != (pin_field in body):
            raise ValueError("Unexpected or missing Darwin resend source evidence.")
        if expects_pin:
            pin = body[pin_field]
            limit = self.opening["darwin_config"]["live_source_limits"]["paths"]
            number = recent["number"]
            if (not isinstance(pin, dict) or pin.keys() != {"attempt", "sources"}
                    or type(pin["attempt"]) is not int or pin["attempt"] != number
                    or not valid_resend_sources(pin["sources"], limit)
                    or (RESEND_OF in body and pin["sources"] != self.resend_sources.get(body[RESEND_OF]))):
                raise ValueError("Invalid Darwin resend source evidence.")
            self.resend_sources[number] = pin["sources"]
        if block_field in body:
            block = body[block_field]
            if (body.keys() != {block_field} or not isinstance(block, dict)
                    or block.keys() != {"attempt", "path", "state"} or type(block["attempt"]) is not int
                    or block["attempt"] != self.unconfirmed_provider_attempt
                    or self.extra.get("authorized_provider_retry") != block["attempt"]
                    or block["state"] not in ("changed", "missing", "unavailable")
                    or not any(row["path"] == block["path"] for row in self.resend_sources.get(block["attempt"], ()))):
                raise ValueError("Invalid Darwin resend source stop.")

    def _save_input_preflight(self, body, saved, sequence):
        from llmcore.context.recovery import LocalInputLimitRejection

        proof = body[INPUT_PREFLIGHT]
        latest = saved["recent"][-1] if saved and saved["recent"] else {}
        cap = phase_input_limit(self.opening["darwin_config"])
        if (
            not cap or not isinstance(proof, dict) or proof.keys() != {"attempt", "rejection"}
            or type(number := proof["attempt"]) is not int or number != latest.get("number")
            or self.attempts.get(number, {}).get("outcome") != "started" or number in self.input_preflights
            or latest.get("outcome") != "failed" or NATIVE_INPUT in body
            or not isinstance(proof["rejection"], dict)
        ):
            raise ValueError("Invalid native input preflight for a Darwin phase.")
        try:
            receipt = LocalInputLimitRejection(**proof["rejection"])
        except TypeError as exc:
            raise ValueError("Invalid native input preflight for a Darwin phase.") from exc
        route = tuple(latest.get(field) for field in ("provider", "configured_instance", "model"))
        if (route != (receipt.provider, receipt.instance, receipt.model)
                or receipt.input_limit != min(cap, max(0, receipt.context_window - receipt.reserved_tokens))
                or any(key in latest for key in ("failure", "prompt_tokens", "completion_tokens", "cost", "reported_cost_usd"))):
            raise ValueError("Native input preflight does not match the Darwin phase or its limit.")
        self.input_preflights[number] = {
            **proof, "phase": latest.get("phase", "model"), "sequence": sequence, "request_not_sent": True,
        }

    def _save_native_stream_timing(self, body, saved, sequence):
        timing = body[NATIVE_STREAM_TIMING]
        latest = saved["recent"][-1] if saved and saved["recent"] else {}
        if not valid_native_stream_timing(timing, latest):
            raise ValueError("Invalid Darwin native stream timing receipt.")
        number = timing["attempt"]
        original = self.attempts.get(number, {})
        if (number in self.native_stream_timings or number in self.input_preflights
                or original.get("outcome") != "started" or latest["outcome"] == "started"
                or any(original.get(key) != latest.get(key) for key in ("provider", "configured_instance", "model", "phase"))):
            raise ValueError("Darwin native stream timing differs from its dispatched attempt.")
        self.native_stream_timings[number] = {**timing, "sequence": sequence}

    def last_input_preflight(self) -> dict | None:
        return next(reversed(self.input_preflights.values()), None)

    def _apply_history_retry(self, body, saved, sequence):
        latest = saved["recent"][-1] if saved and saved["recent"] else {}
        number = latest.get("number")
        phase = latest.get("phase")
        flags = {"think": _DARWIN_HISTORY_RETRY_OFFSET, "finalize": _DARWIN_SYNTHESIS_RETRY_OFFSET}
        if not self.opening["version"] & flags.get(phase, 0) or PARENT_SPEND in self.opening:
            raise ValueError("Unexpected shorter-history receipt for this Darwin attempt.")
        route = tuple(latest.get(key) for key in ("provider", "configured_instance", "model"))
        if HISTORY_RETRY in body:
            receipt = body[HISTORY_RETRY]
            fields = {"attempt", "rejection", "replacement"}
            if phase == "finalize":
                fields.add("reason")
            if (HISTORY_RETRY_OF in body or not isinstance(receipt, dict) or receipt.keys() != fields
                    or type(receipt["attempt"]) is not int or receipt["attempt"] != number
                    or not valid_replacement_digest(receipt["replacement"])
                    or self.attempts.get(number, {}).get("outcome") != "started"
                    or latest["outcome"] != "failed" or number in self.history_retry_origins
                    or number in self.history_retries):
                raise ValueError("Invalid shorter-history receipt for this Darwin rejection.")
            if phase == "finalize":
                self._check_synthesis_checkpoint(body, receipt["reason"])
            proof = rejection_receipt(receipt["rejection"])
            local = self.input_preflights.get(number)
            if (route != (proof.provider, proof.instance, proof.model)
                    or (local is None and ("input_limit" in receipt["rejection"]
                                           or (latest.get("failure") or {}).get("kind") != "context_limit"))
                    or (local is not None and local["rejection"] != receipt["rejection"])):
                raise ValueError("The shorter-history receipt differs from the recorded Darwin attempt.")
            self.history_retries[number] = {**receipt, "phase": phase, "sequence": sequence}
        else:
            origin = body[HISTORY_RETRY_OF]
            pending = self.pending_history_retry()
            if (not pending or phase != pending["phase"] or type(origin) is not int or origin != pending["attempt"]
                    or number != origin + 1 or number in self.attempts or latest["outcome"] != "started"
                    or route != tuple(self.attempts[origin][key] for key in ("provider", "configured_instance", "model"))):
                raise ValueError("The shorter Darwin request does not follow its recorded rejection.")
            self.history_retry_origins[number] = origin

    def _check_synthesis_checkpoint(self, body, reason):
        state = body.get("state")
        iteration = body.get("iteration")
        metrics = state.get("metrics") if isinstance(state, dict) else None
        if (not isinstance(reason, str) or reason not in SYNTHESIS_REASONS
                or not isinstance(state, dict) or state.get("is_finished") is not False
                or state.get("awaiting_human_approval") is not False or state.get("current_iteration") is not None
                or state.get("final_answer") is not None or body.get("final_ready") is not False
                or type(iteration) is not int or iteration < self.extra.get("iteration", 0)
                or not isinstance(metrics, dict) or iteration != metrics.get("iteration_count")
                or not isinstance(body.get("tool_calls"), list)):
            raise ValueError("The saved synthesis requires a settled Darwin iteration checkpoint.")

    def _check_synthesis_reply(self, reply, saved):
        latest = saved["recent"][-1] if saved and saved["recent"] else {}
        number = latest.get("number")
        origin = self.history_retry_origins.get(number)
        retry = self.history_retries.get(origin, {})
        if (not isinstance(reply, dict) or reply.keys() != {"attempt", "answer", "truncated"}
                or type(reply["attempt"]) is not int or reply["attempt"] != number
                or type(reply["truncated"]) is not bool or not isinstance(reply["answer"], str) or not reply["answer"].strip()
                or latest.get("outcome") != "completed" or latest.get("phase") != "finalize"
                or self.attempts.get(number, {}).get("outcome") != "started" or retry.get("phase") != "finalize"):
            raise ValueError("The retained synthesis answer does not match a completed Darwin retry.")

    def resume_synthesis(self):
        if self.extra.get("final_ready"):
            return None, None
        pending = self.pending_history_retry()
        if pending and pending["phase"] == "finalize":
            return pending["reason"], None
        reply = self.extra.get(SYNTHESIS_REPLY)
        if reply and reply["attempt"] == len(self.attempts):
            origin = self.history_retry_origins[reply["attempt"]]
            return self.history_retries[origin]["reason"], reply
        return None, None

    def synthesis_reply_checkpoint(self) -> dict | None:
        """Adopt the settled provider reply at the normal local publication boundary."""
        from wairu.sessions.darwin_effects import OBSERVATION_KEYS

        reason, reply = self.resume_synthesis()
        saved = self.extra
        if (reply is None or not self.pending or self.pending_question or self.opening.get("verify_after_edits")
                or (saved.get("darwin_effect") or {}).get("state") in {"started", "unknown"}
                or any(saved.get(key) for key in (
                    "pending_approval", "pending_native_decision", "pending_verifier", "pending_tool_hook",
                    VERIFIER_PRE_HOOK, READ_POST_HOOK, *OBSERVATION_KEYS,
                ))):
            return None
        return {
            SYNTHESIS_ADOPTED: reply["attempt"],
            "state": {**saved["state"], "final_answer": reply["answer"], "termination_reason": reason,
                      "is_finished": True},
            "final_ready": True,
            **({"answer_truncated": reply["truncated"]} if self.response_contract or self.findings else {}),
        }

    @property
    def history_retry_iterations(self) -> int:
        if PARENT_SPEND in self.opening:
            return 0
        return retry_history_iterations(self.opening.get("darwin_config", {}))

    @property
    def synthesis_retry_iterations(self) -> int:
        if PARENT_SPEND in self.opening:
            return 0
        return retry_history_iterations(self.opening.get("darwin_config", {}), finalize=True)

    @property
    def preserves_repeated_retry_results(self) -> bool:
        return bool(self.opening.get("version", 0) & _DARWIN_RETRY_REPEATED_RESULTS_OFFSET)

    def pending_history_retry(self):
        return self.history_retries.get(len(self.attempts))

    def history_retry_status(self):
        if not self.history_retries:
            return None
        origin = next(reversed(self.history_retries))
        receipt = self.history_retries[origin]
        report = {key: receipt[key] for key in ("attempt", "sequence", "phase", "rejection")}
        if self.history_retry_origins.get(origin + 1) == origin:
            report.update(retry_attempt=origin + 1, outcome=self.attempts[origin + 1]["outcome"])
        return report

    @property
    def pool_input_limit_failover(self) -> bool:
        return self.opening.get(PARENT_SPEND, {}).get("input_limit_failover") is True

    def blocking_input_preflight(self) -> dict | None:
        if self.pool_input_limit_failover:
            return self.input_preflights.get(self.input_pool_exhausted)
        return next((self.input_preflights[number] for number in reversed(self.input_preflights)
                     if number not in self.history_retries), None)

    def require_pool_input_exhaustion(self, number: int) -> dict:
        latest_number = len(self.parent_attempts)
        if (not self.pending or not self.pool_input_limit_failover or self.input_pool_exhausted is not None
                or type(number) is not int or number <= self.parent_phase_anchor or number not in self.input_preflights
                or self.attempts.get(latest_number, {}).get("outcome") != "failed"):
            raise ValueError("Invalid recorded Darwin pool input exhaustion.")
        origin = self.parent_attempts[number]
        latest = self.parent_attempts[latest_number]
        phase_fields = ("phase", "iteration", "phase_input")
        if any(origin[field] != latest[field] for field in phase_fields):
            raise ValueError("The Darwin pool exhaustion belongs to a different phase.")
        return latest

    def last_native_input(self) -> dict | None:
        context = next(reversed(self.native_inputs.values()), None)
        return self._with_input_attempt(context) if context is not None else None

    def _with_input_attempt(self, context: dict) -> dict:
        attempt = self.attempts[context["attempt"]]
        return {**context, **{key: attempt[key] for key in ("provider", "configured_instance", "model", "phase", "outcome")
                              if key in attempt}}

    def native_input_summary(self) -> dict | None:
        samples = self.native_inputs.values()
        if not samples:
            return None
        peak = max(samples, key=lambda sample: (
            sample["estimate"]["input_tokens"], sample["estimate"]["input_bytes"],
        ))
        return {
            "measured_attempts": len(samples),
            "recorded_attempts": len(self.attempts),
            "input_bytes": sum(sample["estimate"]["input_bytes"] for sample in samples),
            "estimated_input_tokens": sum(sample["estimate"]["input_tokens"] for sample in samples),
            "peak": self._with_input_attempt(peak),
        }

    def usage_summary(self):
        from wairu.sessions.darwin_stream import DarwinUsage

        usage = DarwinUsage()
        for number, attempt in self.attempts.items():
            proof = self.input_preflights.get(number)
            usage.records.append({**attempt, "input_refusal": proof["rejection"]} if proof else attempt)
        return usage.summary()
