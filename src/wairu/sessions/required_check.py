"""Derive a verification outcome from the recorded local shell exit."""

import asyncio
import json
import os
import stat
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Literal
from uuid import NAMESPACE_URL, uuid5

from wairu.sessions.journal import UninitializedJournal, contract_digest
from wairu.sessions.local_process import MAX_OUTPUT_TAIL_LINES, valid_output_tail_lines
from wairu.sessions.pool_input import coding_opening_version

EXIT_REQUIRED_CHECK_FAILED = 9


class ShellTestPolicy(IntEnum):
    STANDARD = 0
    GO_CARGO = 1
    VITEST = 2
    UNITTEST = 3


REQUIRED_CHECK_EVIDENCE_VERSION = 1
REQUIRED_CHECK_TAIL_EVIDENCE_VERSION = 2
REQUIRED_CHECK_TEXT_READ_EVIDENCE_VERSION = 3
DEFERRED_CHECKPOINT_EVIDENCE_VERSION = 4
POST_REJECTION_CHECK_EVIDENCE_VERSION = 5
POST_STALL_CHECK_EVIDENCE_VERSION = 6
FILE_READINESS_CHECK_EVIDENCE_VERSION = 7
GATED_CHECKPOINT_EVIDENCE_VERSION = 8
INDEPENDENT_CHECKPOINT_EVIDENCE_VERSION = 9
POST_STALL_CHECK_EVIDENCE_VERSIONS = (
    POST_STALL_CHECK_EVIDENCE_VERSION, FILE_READINESS_CHECK_EVIDENCE_VERSION, GATED_CHECKPOINT_EVIDENCE_VERSION,
    INDEPENDENT_CHECKPOINT_EVIDENCE_VERSION,
)
POST_REJECTION_CHECK_EVIDENCE_VERSIONS = (POST_REJECTION_CHECK_EVIDENCE_VERSION, *POST_STALL_CHECK_EVIDENCE_VERSIONS)
DEFERRED_CHECKPOINT_EVIDENCE_VERSIONS = (
    DEFERRED_CHECKPOINT_EVIDENCE_VERSION, *POST_REJECTION_CHECK_EVIDENCE_VERSIONS,
)
REQUIRED_CHECK_EVIDENCE_VERSIONS = (
    REQUIRED_CHECK_EVIDENCE_VERSION, REQUIRED_CHECK_TAIL_EVIDENCE_VERSION, REQUIRED_CHECK_TEXT_READ_EVIDENCE_VERSION,
    *DEFERRED_CHECKPOINT_EVIDENCE_VERSIONS,
)
# A distinct encoding of each underlying verifier policy. Older hosts decode
# only the unshifted and test-summary ranges, so they reject a timeout-aware
# receipt before replaying a different verdict.
REQUIRED_CHECK_TIMEOUT_EVIDENCE_POLICY_OFFSET = 32
# A further offset over the timeout encodings: a newly recorded headless turn
# admits the bounded output_tail_lines preview on an ordinary verifier call
# while reserved, checkpoint and reminder receipts keep strict replay matching.
OPTIONAL_PREVIEW_EVIDENCE_POLICY_OFFSET = 64
# A further offset over the optional-preview encodings: a newly recorded headless
# finish-after-check turn admits one opportunistic checkpoint for the exact
# required verifier ahead of the verified synthesis.
BEFORE_COMPLETION_CHECK_EVIDENCE_POLICY_OFFSET = 128
# Preserve the checkpoint and staleness rules of each historical policy. Older
# hosts reject the extended IDs before they can replay a different verdict.
_TEST_SUMMARIES_POLICY_OFFSET = 16
_TEST_SUMMARIES_EVIDENCE_VERSIONS = frozenset(version + _TEST_SUMMARIES_POLICY_OFFSET
                                             for version in REQUIRED_CHECK_EVIDENCE_VERSIONS)
_REQUIRED_CHECK_TIMEOUT_EVIDENCE_VERSIONS = frozenset(
    policy + REQUIRED_CHECK_TIMEOUT_EVIDENCE_POLICY_OFFSET for policy in _TEST_SUMMARIES_EVIDENCE_VERSIONS
)
_OPTIONAL_PREVIEW_EVIDENCE_VERSIONS = frozenset(
    policy + OPTIONAL_PREVIEW_EVIDENCE_POLICY_OFFSET for policy in _REQUIRED_CHECK_TIMEOUT_EVIDENCE_VERSIONS
)
_BEFORE_COMPLETION_EVIDENCE_VERSIONS = frozenset(
    policy + BEFORE_COMPLETION_CHECK_EVIDENCE_POLICY_OFFSET
    for policy in (*_TEST_SUMMARIES_EVIDENCE_VERSIONS, *_REQUIRED_CHECK_TIMEOUT_EVIDENCE_VERSIONS,
                   *_OPTIONAL_PREVIEW_EVIDENCE_VERSIONS)
)
# Pin the new runner interpretation without changing any admitted verifier.
_EXTENDED_RUNNERS_OFFSET = 256
_EXTENDED_RUNNER_POLICIES = frozenset(
    policy + _EXTENDED_RUNNERS_OFFSET
    for policy in (*_TEST_SUMMARIES_EVIDENCE_VERSIONS, *_REQUIRED_CHECK_TIMEOUT_EVIDENCE_VERSIONS,
                   *_OPTIONAL_PREVIEW_EVIDENCE_VERSIONS, *_BEFORE_COMPLETION_EVIDENCE_VERSIONS)
)
_VITEST_RUNNER_OFFSET = 512
_VITEST_RUNNER_POLICIES = frozenset(
    policy + _VITEST_RUNNER_OFFSET - _EXTENDED_RUNNERS_OFFSET for policy in _EXTENDED_RUNNER_POLICIES
)
_UNITTEST_RUNNER_OFFSET = 2048
_UNITTEST_RUNNER_POLICIES = frozenset(policy + _UNITTEST_RUNNER_OFFSET for policy in _VITEST_RUNNER_POLICIES)
# A timeout can qualify for the existing reserved recheck after a later effect.
# Pin the scheduling rule so a resumed turn reconstructs the same requests.
_TIMEOUT_RECHECK_OFFSET = 1024
_TIMEOUT_RECHECK_POLICIES = frozenset(
    policy + _TIMEOUT_RECHECK_OFFSET for policy in _VITEST_RUNNER_POLICIES | _UNITTEST_RUNNER_POLICIES
)
REQUIRED_CHECK_TURN_VERSION = 31
INTERACTIVE_REQUIRED_CHECK_TURN_VERSION = 32
RESERVED_HEADLESS_CHECK_TURN_VERSION = 34
RESERVED_INTERACTIVE_CHECK_TURN_VERSION = 35
HEADLESS_CHECKPOINT_TURN_VERSION = 38
INTERACTIVE_CHECKPOINT_TURN_VERSION = 39
HEADLESS_CHECK_FINISH_TURN_VERSION = 40
INTERACTIVE_CHECK_FINISH_TURN_VERSION = 41
HEADLESS_SMOKE_CHECK_TURN_VERSION = 42
INTERACTIVE_SMOKE_CHECK_TURN_VERSION = 43
HEADLESS_CHECKPOINTS_TURN_VERSION = 44
INTERACTIVE_CHECKPOINTS_TURN_VERSION = 45
HEADLESS_READY_CHECKPOINTS_TURN_VERSION = 46
INTERACTIVE_READY_CHECKPOINTS_TURN_VERSION = 47
READY_CHECKPOINTS_TURN_VERSIONS = (HEADLESS_READY_CHECKPOINTS_TURN_VERSION, INTERACTIVE_READY_CHECKPOINTS_TURN_VERSION)
CHECKPOINTS_TURN_VERSIONS = (
    HEADLESS_CHECKPOINTS_TURN_VERSION, INTERACTIVE_CHECKPOINTS_TURN_VERSION, *READY_CHECKPOINTS_TURN_VERSIONS,
)
SMOKE_CHECK_TURN_VERSIONS = (HEADLESS_SMOKE_CHECK_TURN_VERSION, INTERACTIVE_SMOKE_CHECK_TURN_VERSION)
CHECK_FINISH_TURN_VERSIONS = (HEADLESS_CHECK_FINISH_TURN_VERSION, INTERACTIVE_CHECK_FINISH_TURN_VERSION)
CHECKPOINT_TURN_VERSIONS = (36, 37, HEADLESS_CHECKPOINT_TURN_VERSION, INTERACTIVE_CHECKPOINT_TURN_VERSION,
                            *SMOKE_CHECK_TURN_VERSIONS)
CHECKPOINT_REPAIR_VERSIONS = (
    HEADLESS_CHECKPOINT_TURN_VERSION, INTERACTIVE_CHECKPOINT_TURN_VERSION, *CHECK_FINISH_TURN_VERSIONS,
    *SMOKE_CHECK_TURN_VERSIONS, *CHECKPOINTS_TURN_VERSIONS,
)
EARLY_CHECK_TURN_VERSIONS = (*CHECKPOINT_TURN_VERSIONS, *CHECK_FINISH_TURN_VERSIONS, *CHECKPOINTS_TURN_VERSIONS)
RESERVED_CHECK_TURN_VERSIONS = (
    RESERVED_HEADLESS_CHECK_TURN_VERSION, RESERVED_INTERACTIVE_CHECK_TURN_VERSION, *CHECKPOINT_TURN_VERSIONS,
    *CHECK_FINISH_TURN_VERSIONS, *CHECKPOINTS_TURN_VERSIONS,
)
_TIMEOUT_RECHECK_TURN_VERSIONS = (
    RESERVED_HEADLESS_CHECK_TURN_VERSION, RESERVED_INTERACTIVE_CHECK_TURN_VERSION, *CHECKPOINT_REPAIR_VERSIONS,
)
HEADLESS_CHECK_TURN_VERSIONS = (
    27, 29, REQUIRED_CHECK_TURN_VERSION, RESERVED_HEADLESS_CHECK_TURN_VERSION, 36, HEADLESS_CHECKPOINT_TURN_VERSION,
    HEADLESS_CHECK_FINISH_TURN_VERSION, HEADLESS_SMOKE_CHECK_TURN_VERSION, HEADLESS_CHECKPOINTS_TURN_VERSION,
    HEADLESS_READY_CHECKPOINTS_TURN_VERSION,
)
INTERACTIVE_CHECK_TURN_VERSIONS = (
    28, 30, INTERACTIVE_REQUIRED_CHECK_TURN_VERSION, RESERVED_INTERACTIVE_CHECK_TURN_VERSION,
    37, INTERACTIVE_CHECKPOINT_TURN_VERSION, INTERACTIVE_CHECK_FINISH_TURN_VERSION,
    INTERACTIVE_SMOKE_CHECK_TURN_VERSION, INTERACTIVE_CHECKPOINTS_TURN_VERSION,
    INTERACTIVE_READY_CHECKPOINTS_TURN_VERSION,
)
PINNED_TIMEOUT_CHECK_TURN_VERSIONS = (*HEADLESS_CHECK_TURN_VERSIONS, RESERVED_INTERACTIVE_CHECK_TURN_VERSION)
CHECK_REMINDER_VERSIONS = (
    REQUIRED_CHECK_TURN_VERSION, INTERACTIVE_REQUIRED_CHECK_TURN_VERSION, *RESERVED_CHECK_TURN_VERSIONS,
)
# The pre-completion checkpoint is restricted to fresh headless reserved turns
# that finish behind their verified check.
HEADLESS_BEFORE_COMPLETION_TURN_VERSIONS = frozenset(
    version for version in RESERVED_CHECK_TURN_VERSIONS if version not in INTERACTIVE_CHECK_TURN_VERSIONS
)
CHECK_REMINDER_PROMPT = (
    "The required check has no current passing result. Call run_command once with the exact command "
    "in its schema, then report the actual verification outcome. If you cannot run it, explain why."
)
STALL_CHECK_GUIDANCE = "The ordinary tool loop stopped. Verify the candidate left by that work."
REJECTED_PROPOSAL_CHECK_GUIDANCE = (
    "The ordinary tool loop stopped after an invalid proposal. Verify the current candidate and report "
    "what remains unfinished even if the required check passes."
)
LOCAL_VERIFIER_FEEDBACK = (
    "The result below came from Wairu's local fallback for the configured verifier. "
    "Report verification from this recorded result."
)
CHECKPOINT_PROMPT = (
    "Run the early verification checkpoint now. Call run_command once with the exact command in its schema. "
    "After seeing the result, continue working on the task."
)
CHECKPOINT_NO_RESULT_PROMPT = "The early verification checkpoint produced no shell result. Continue the task."
SMOKE_CHECK_FEEDBACK = (
    "Use the early checkpoint result to guide the task. The separate required check still governs completion."
)
CHECK_FINISH_PROMPT = (
    "The exact required check passed on the current work. Tools are disabled for this answer. "
    "Report what changed, the verified result, and any remaining work supported by the conversation."
)
_WORKSPACE_CHECK = "workspace-required-check"
_SINGLE_CHECKPOINT_FIELDS = {"check_after_rounds", "check_checkpoint_command"}
CHECKPOINT_READINESS_FIELDS = frozenset({"ready_after", "ready_files", "ready_edits"})
READY_CHECKPOINT_FIELDS = CHECKPOINT_READINESS_FIELDS | {"independent"}
RESERVED_CHECK_FIELDS = ("check_after_rounds", "check_checkpoint_command", "checkpoints", "finish_after_check",
                         "required_check_tail_lines", "required_check_timeout", "reserved_check_guidance",
                         "verifier_only_run_command", "supervise_required_check", "keep_verifier_attached",
                         "observe_required_check_edits", "local_verifier_fallback", "python_verifier_sites",
                         "pytest_verifier_cases", "repair_verify_after_edit", "repair_edit_check_limit",
                         "repair_reserve_correction", "repair_correction_source_bytes", "repair_retry_correction_proposal",
                         "defer_rejection_check_until_edits", "defer_stall_check_until_edits",
                         "verify_when_required_edits_ready", "retain_failed_check_guidance")
AUTOMATIC_CHECK_RESERVATION_KEY = "reserve_check_after_required_edits"


@dataclass(frozen=True, slots=True)
class RequiredCheckSelection:
    """An unset reservation follows the profile policy for required edits."""

    command: str
    reserve_round: bool | None = None
    output_tail_lines: int | None = None


RequiredCheckOverride = RequiredCheckSelection | str | Literal[False] | None


def valid_check_command(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip()) and "\0" not in value and len(value) <= 8192


def valid_check_tail_lines(value: object) -> bool:
    return type(value) is int and 1 <= value <= MAX_OUTPUT_TAIL_LINES


def valid_check_timeout(value: object) -> bool:
    """Accept a pinned verifier timeout in whole seconds."""
    return type(value) is int and 1 <= value <= 86400


def verifier_supervision_fields(protocol: dict) -> dict[str, bool]:
    supervise = protocol.get("supervise_required_check", True)
    if type(supervise) is not bool:
        raise ValueError("[wairu.protocol].supervise_required_check must be a boolean.")
    return {"supervise_required_check": True, "keep_verifier_attached": True} if supervise else {}


def verifier_edit_observation_fields(protocol: dict) -> dict[str, bool]:
    observe = protocol.get("observe_required_check_edits", True)
    if type(observe) is not bool:
        raise ValueError("[wairu.protocol] observe_required_check_edits must be true or false.")
    return {"observe_required_check_edits": True} if observe else {}


def required_check_evidence_version(turn_version: int, checkpoints=(), *, timeout: bool = False,
                                    optional_preview: bool = False, before_completion: bool = False) -> int:
    if turn_version in READY_CHECKPOINTS_TURN_VERSIONS and any(row.get("independent") for row in checkpoints):
        policy = INDEPENDENT_CHECKPOINT_EVIDENCE_VERSION
    elif turn_version in READY_CHECKPOINTS_TURN_VERSIONS and any(row.get("require_ready") for row in checkpoints):
        policy = GATED_CHECKPOINT_EVIDENCE_VERSION
    elif turn_version in RESERVED_CHECK_TURN_VERSIONS:
        policy = FILE_READINESS_CHECK_EVIDENCE_VERSION
    elif turn_version in CHECK_REMINDER_VERSIONS:
        policy = REQUIRED_CHECK_TEXT_READ_EVIDENCE_VERSION
    else:
        policy = REQUIRED_CHECK_EVIDENCE_VERSION
    policy += _TEST_SUMMARIES_POLICY_OFFSET
    if timeout:
        policy += REQUIRED_CHECK_TIMEOUT_EVIDENCE_POLICY_OFFSET
        if optional_preview:
            policy += OPTIONAL_PREVIEW_EVIDENCE_POLICY_OFFSET
    if before_completion:
        policy += BEFORE_COMPLETION_CHECK_EVIDENCE_POLICY_OFFSET
    if turn_version in _TIMEOUT_RECHECK_TURN_VERSIONS:
        policy += _TIMEOUT_RECHECK_OFFSET
    return policy + _VITEST_RUNNER_OFFSET + _UNITTEST_RUNNER_OFFSET


def _runner_policy(policy):
    return policy - _TIMEOUT_RECHECK_OFFSET if policy in _TIMEOUT_RECHECK_POLICIES else policy


def _previous_runner_policy(policy):
    policy = _runner_policy(policy)
    if policy in _UNITTEST_RUNNER_POLICIES:
        return policy - _UNITTEST_RUNNER_OFFSET - _VITEST_RUNNER_OFFSET
    if policy in _VITEST_RUNNER_POLICIES:
        return policy - _VITEST_RUNNER_OFFSET
    return policy - _EXTENDED_RUNNERS_OFFSET if policy in _EXTENDED_RUNNER_POLICIES else policy


def base_check_evidence_policy(opening: dict) -> int | None:
    policy = opening.get("required_check_evidence")
    if type(policy) is not int:
        return None
    policy = _previous_runner_policy(policy)
    if policy in _BEFORE_COMPLETION_EVIDENCE_VERSIONS:
        policy -= BEFORE_COMPLETION_CHECK_EVIDENCE_POLICY_OFFSET
    if policy in _OPTIONAL_PREVIEW_EVIDENCE_VERSIONS:
        policy -= OPTIONAL_PREVIEW_EVIDENCE_POLICY_OFFSET
    if policy in _REQUIRED_CHECK_TIMEOUT_EVIDENCE_VERSIONS:
        policy -= REQUIRED_CHECK_TIMEOUT_EVIDENCE_POLICY_OFFSET
    return policy - _TEST_SUMMARIES_POLICY_OFFSET if policy in _TEST_SUMMARIES_EVIDENCE_VERSIONS else policy


def valid_required_check_evidence(opening: dict) -> bool:
    raw = opening.get("required_check_evidence")
    if type(raw) is not int:
        return False
    version = coding_opening_version(opening)
    if raw in _TIMEOUT_RECHECK_POLICIES and version not in _TIMEOUT_RECHECK_TURN_VERSIONS:
        return False
    raw = _previous_runner_policy(raw)
    if raw in _BEFORE_COMPLETION_EVIDENCE_VERSIONS and (
        version not in HEADLESS_BEFORE_COMPLETION_TURN_VERSIONS
        or opening.get("finish_after_check") is not True
    ):
        return False
    if raw in _BEFORE_COMPLETION_EVIDENCE_VERSIONS:
        raw -= BEFORE_COMPLETION_CHECK_EVIDENCE_POLICY_OFFSET
    timeout_membership = (
        raw in _REQUIRED_CHECK_TIMEOUT_EVIDENCE_VERSIONS
        or raw in _OPTIONAL_PREVIEW_EVIDENCE_VERSIONS)
    if timeout_membership != ("required_check_timeout" in opening):
        return False
    if raw in _OPTIONAL_PREVIEW_EVIDENCE_VERSIONS and (
            "required_check_tail_lines" in opening or version not in PINNED_TIMEOUT_CHECK_TURN_VERSIONS):
        return False
    policy = base_check_evidence_policy(opening)
    if policy is None:
        return False
    if policy in (GATED_CHECKPOINT_EVIDENCE_VERSION, INDEPENDENT_CHECKPOINT_EVIDENCE_VERSION):
        return version in READY_CHECKPOINTS_TURN_VERSIONS
    if policy in POST_REJECTION_CHECK_EVIDENCE_VERSIONS:
        return version in RESERVED_CHECK_TURN_VERSIONS
    if policy == DEFERRED_CHECKPOINT_EVIDENCE_VERSION:
        return version in EARLY_CHECK_TURN_VERSIONS
    if policy == REQUIRED_CHECK_TEXT_READ_EVIDENCE_VERSION:
        return version in CHECK_REMINDER_VERSIONS
    expected = REQUIRED_CHECK_TAIL_EVIDENCE_VERSION if "required_check_tail_lines" in opening else REQUIRED_CHECK_EVIDENCE_VERSION
    return policy == expected


def before_completion_check_opening(opening: dict) -> bool:
    """Whether this opening admits the one opportunistic pre-completion check."""
    return _previous_runner_policy(opening.get("required_check_evidence")) in _BEFORE_COMPLETION_EVIDENCE_VERSIONS


def valid_check_after_rounds(value: object, tool_round_limit: int) -> bool:
    return type(value) is int and 0 <= value <= tool_round_limit - 3


def _valid_ready_files(value: object) -> bool:
    return (
        isinstance(value, list) and 1 <= len(value) <= 8
        and all(isinstance(name, str) and name.isprintable() and len(name.encode("utf-8")) <= 512
                and "\\" not in name and all(part not in ("", ".", "..") for part in name.split("/")) for name in value)
        and len(set(value)) == len(value)
    )


def observe_ready_files(workspace: str, names: list[str]) -> list[dict] | None:
    """Observe regular files under the bound workspace without opening their contents."""
    from wairu.workspace_instructions import open_directory_chain

    if not _valid_ready_files(names) or os.stat not in os.supports_dir_fd or os.stat not in os.supports_follow_symlinks:
        return None
    root = Path(workspace)
    evidence = []
    try:
        for name in names:
            parts = name.split("/")
            parents = (root, *(root.joinpath(*parts[:i]) for i in range(1, len(parts))))
            with ExitStack() as stack:
                handle = open_directory_chain(root, parents, stack)[-1]
                if handle is None:
                    return None
                info = os.stat(parts[-1], dir_fd=handle, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                return None
            evidence.append({"path": name, "size": info.st_size, "mtime_ns": info.st_mtime_ns})
    except OSError:
        return None
    return evidence


def valid_ready_file_evidence(evidence: object, names: list[str]) -> bool:
    return (
        isinstance(evidence, list) and len(evidence) == len(names)
        and all(isinstance(item, dict) and item.keys() == {"path", "size", "mtime_ns"}
                and item["path"] == path and type(item["size"]) is int and 0 <= item["size"] < 2**63
                and type(item["mtime_ns"]) is int and -(2**63) <= item["mtime_ns"] < 2**63
                for item, path in zip(evidence, names, strict=True))
    )


def checkpoint_ready_edit_paths(value: object, required_edit_paths: Sequence[str]) -> tuple[str, ...]:
    if value is True:
        return tuple(required_edit_paths)
    if _valid_ready_files(value) and set(value) <= set(required_edit_paths):
        return tuple(value)
    return ()


def valid_checkpoints(
    value: object, tool_round_limit: int, required_command: object, *, required_edit_paths: Sequence[str] = (),
) -> bool:
    if not isinstance(value, list) or not 1 <= len(value) <= 8:
        return False
    required = {"after_rounds", "command"}
    allowed = required | READY_CHECKPOINT_FIELDS | {"require_ready"}
    previous = -2
    for row in value:
        if (not isinstance(row, dict) or not required <= row.keys() <= allowed
                or not valid_check_after_rounds(step := row["after_rounds"], tool_round_limit)
                or step < previous + 2 or not valid_check_command(row["command"])
                or row["command"] == required_command):
            return False
        readiness = CHECKPOINT_READINESS_FIELDS & row.keys()
        if len(readiness) > 1 or ("require_ready" in row and (row["require_ready"] is not True or not readiness)):
            return False
        if "independent" in row and row["independent"] is not True:
            return False
        if "ready_after" in row and (
            not step or not valid_check_command(row["ready_after"])
            or row["ready_after"] in (row["command"], required_command)
        ):
            return False
        if "ready_files" in row and (not step or not _valid_ready_files(row["ready_files"])):
            return False
        if "ready_edits" in row and (not step or not checkpoint_ready_edit_paths(row["ready_edits"], required_edit_paths)):
            return False
        previous = step
    return True


def reserve_final_check_after_edits(protocol: object, tool_round_limit: int) -> bool:
    if tool_round_limit < 2:
        return False
    settings = protocol if isinstance(protocol, dict) else {}
    reserve = settings.get(AUTOMATIC_CHECK_RESERVATION_KEY, True)
    if type(reserve) is not bool:
        raise ValueError("[wairu.protocol] reserve_check_after_required_edits must be true or false.")
    return reserve


def local_verifier_fallback_fields(protocol: object, *, scoped: bool) -> dict:
    fallback = protocol.get("local_verifier_fallback", scoped) if isinstance(protocol, dict) else scoped
    if type(fallback) is not bool:
        raise ValueError("[wairu.protocol] local_verifier_fallback must be true or false.")
    return {"local_verifier_fallback": True} if fallback else {}


def reserved_check_fields(
    protocol: object, tool_round_limit: int, required_command: str | None = None, *,
    required_edit_paths: Sequence[str] = (),
) -> dict:
    if not isinstance(protocol, dict):
        protocol = {}
    fields = {}
    if "checkpoints" in protocol:
        if _SINGLE_CHECKPOINT_FIELDS & protocol.keys():
            raise ValueError("Use [wairu.protocol] checkpoints or the single-checkpoint settings.")
        if not valid_checkpoints(protocol["checkpoints"], tool_round_limit, required_command,
                                 required_edit_paths=required_edit_paths):
            raise ValueError(
                "[wairu.protocol] checkpoints needs one to eight entries with after_rounds and a smoke command "
                "distinct from the required check. Leave an ordinary round between deadlines and before the final check. "
                "Optional ready_after needs a distinct readiness command. Optional ready_files needs one to eight "
                "unique relative file paths. Optional ready_edits requires true or a subset of named required edit paths. "
                "Readiness options need a positive after_rounds value. "
                "Use require_ready=true with one readiness option to wait for that evidence. "
                "Use independent=true to allow a check to run ahead of an earlier pending checkpoint."
            )
        fields["checkpoints"] = [dict(row) for row in protocol["checkpoints"]]
    if "check_after_rounds" in protocol:
        rounds = protocol["check_after_rounds"]
        if not valid_check_after_rounds(rounds, tool_round_limit):
            raise ValueError(
                "[wairu.protocol] check_after_rounds must be a non-negative integer and leave three tool slots "
                "for the early check, ordinary repair and final check."
            )
        fields["check_after_rounds"] = rounds
    if "check_checkpoint_command" in protocol:
        command = protocol["check_checkpoint_command"]
        if "check_after_rounds" not in fields or not valid_check_command(command):
            raise ValueError("[wairu.protocol] check_checkpoint_command needs a nonempty shell command and check_after_rounds.")
        if command == required_command:
            raise ValueError("Omit check_checkpoint_command to run the required check at the checkpoint.")
        fields["check_checkpoint_command"] = command
    # A required edit gives the verifier a concrete completion target. An
    # unscoped check can also be a baseline for work the model has yet to do.
    finish = protocol.get("finish_after_check", bool(required_edit_paths))
    if type(finish) is not bool:
        raise ValueError("[wairu.protocol] finish_after_check must be true or false.")
    if finish:
        fields["finish_after_check"] = True
    for field in ("defer_rejection_check_until_edits", "defer_stall_check_until_edits"):
        defer = protocol.get(field, True)
        if type(defer) is not bool:
            raise ValueError(f"[wairu.protocol] {field} must be true or false.")
        if defer and required_edit_paths and required_command:
            fields[field] = True
    verify_ready = protocol.get("verify_when_required_edits_ready", False)
    if type(verify_ready) is not bool:
        raise ValueError("[wairu.protocol] verify_when_required_edits_ready must be true or false.")
    if verify_ready and required_edit_paths and required_command:
        fields["verify_when_required_edits_ready"] = True
    scoped = protocol.get("verifier_only_run_command", False)
    if type(scoped) is not bool:
        raise ValueError("[wairu.protocol] verifier_only_run_command must be true or false.")
    if scoped:
        fields["verifier_only_run_command"] = True
        retain_failure = protocol.get("retain_failed_check_guidance", True)
        if type(retain_failure) is not bool:
            raise ValueError("[wairu.protocol] retain_failed_check_guidance must be true or false.")
        if retain_failure and required_edit_paths and required_command:
            fields["retain_failed_check_guidance"] = True
    return {**fields, **local_verifier_fallback_fields(protocol, scoped=scoped)}


def _workspace_check_row(db, workspace, stream):
    return db.execute("""
        SELECT e.seq,e.body FROM streams s JOIN events e ON e.stream=s.id AND e.seq=s.tail
        WHERE s.id=? AND s.workspace=? AND s.category=? AND s.parent=''
    """, (stream, workspace, _WORKSPACE_CHECK)).fetchone()


def _read_workspace_check(row) -> RequiredCheckSelection | None:
    if row is None:
        return None
    body = json.loads(row["body"])
    if body == {"command": None}:
        return None
    if (isinstance(body, dict) and not body.keys() - {"command", "reserve_round", "output_tail_lines"}
            and valid_check_command(body.get("command"))
            and ("reserve_round" not in body or body["reserve_round"] is True)
            and ("output_tail_lines" not in body or valid_check_tail_lines(body["output_tail_lines"]))):
        return RequiredCheckSelection(body["command"], body.get("reserve_round", False), body.get("output_tail_lines"))
    raise ValueError("Invalid saved workspace shell check")


def read_workspace_check_selection(journal, workspace: str) -> RequiredCheckSelection | None:
    """Read the owner-selected verifier for this checkout without creating state."""
    stream = uuid5(NAMESPACE_URL, f"wairu:{_WORKSPACE_CHECK}:{workspace}").hex
    try:
        with journal.transaction() as db:
            return _read_workspace_check(_workspace_check_row(db, workspace, stream))
    except (FileNotFoundError, UninitializedJournal):
        return None


def read_workspace_check(journal, workspace: str) -> str | None:
    selection = read_workspace_check_selection(journal, workspace)
    return selection.command if selection else None


def write_workspace_check(journal, workspace: str, command: str | None, *, reserve_round: bool = False,
                          output_tail_lines: int | None = None) -> None:
    if command is not None and not valid_check_command(command):
        raise ValueError("Enter a nonempty shell command of at most 8192 characters.")
    if reserve_round and command is None:
        raise ValueError("Select a shell command before reserving a round.")
    if output_tail_lines is not None and (command is None or not valid_check_tail_lines(output_tail_lines)):
        raise ValueError(f"Select a shell command and an output preview of 1 to {MAX_OUTPUT_TAIL_LINES} lines.")
    if command is None and not journal.path.is_file():
        return
    selection = RequiredCheckSelection(command, reserve_round, output_tail_lines) if command is not None else None
    body = {"command": command}
    if reserve_round:
        body["reserve_round"] = True
    if output_tail_lines is not None:
        body["output_tail_lines"] = output_tail_lines
    stream = uuid5(NAMESPACE_URL, f"wairu:{_WORKSPACE_CHECK}:{workspace}").hex
    with journal.transaction(write=True) as db:
        row = _workspace_check_row(db, workspace, stream)
        if _read_workspace_check(row) == selection:
            return
        tail = row["seq"] if row is not None else 0
        journal.append_in_transaction(
            db, stream=stream, workspace=workspace, parent="", category=_WORKSPACE_CHECK,
            expected_tail=tail, command=f"check/{tail + 1}", kind="check.selected", body=body,
        )


def required_check_failed(report: dict | None) -> bool:
    return report is not None and report["status"] != "passed"


def required_check_summary(report: dict) -> str:
    if report["status"] == "inconsistent":
        detail = check_conflict_detail(report).replace("Pytest", "pytest", 1)
        return f"inconsistent ({detail})"
    if isinstance(runner := report.get("test_pipeline_runner"), str):
        from wairu.sessions.test_output import RUNNER_LABELS

        if runner in RUNNER_LABELS and report.get("exit_code") == 0:
            return f"unconfirmed ({RUNNER_LABELS[runner]} exit unavailable, shell exit 0)"
    state = report["status"].replace("_", " ")
    if "exit_code" in report:
        state += f" (exit {report['exit_code']})"
    if paths := report.get("unconfirmed_edit_inputs"):
        state += f" · approved edit revisions unconfirmed for {json.dumps(paths, ensure_ascii=True)}"
    if paths := report.get("reconfirmed_edit_inputs"):
        state += (f" · approved edits for {json.dumps(paths)} matched again at close after the model "
                  "received a warning. The check was not repeated")
    return state


def check_conflict_detail(report: dict) -> str:
    from wairu.sessions.test_output import RUNNER_LABELS

    labels = [RUNNER_LABELS[runner] for runner in report.get("test_summary_conflicts", ("pytest",))]
    return f"{' and '.join(labels)} reported failures with shell exit 0"


def check_collection_guidance(turn, report: dict) -> str | None:
    """Explain a missing import in the executed verifier's retained output."""
    if report["status"] != "failed" or report.get("exit_code") != 2:
        return None
    from wairu.sessions.pytest_output import (
        PYTEST_FAILURE_DETAILS, pytest_missing_collection_imports, valid_pytest_failure_details,
    )

    step, sequence = report["step"], report["result_sequence"]
    for call in turn.steps[step]["calls"]:
        key = turn.call_key(step, call["id"])
        if turn.result_sequences.get(key) != sequence:
            continue
        output = turn.results[key]["result"]["result"]
        details = output.get(PYTEST_FAILURE_DETAILS)
        modules = details["missing_imports"] if valid_pytest_failure_details(details) else ()
        modules = modules or {
            name for stream in ("stdout", "stderr")
            if isinstance(text := output.get(stream), str)
            for name in pytest_missing_collection_imports(text)
        }
        if modules:
            names = ", ".join(sorted(modules)[:4])
            return (
                f"The required check stopped during pytest collection. Python could not import {names}. "
                "Check the verifier's interpreter, project dependencies and import path. "
                "Make an authorized correction before rerunning the exact check, or report the blocker."
            )
        break
    return None


def _later_effect(turn, sequence: int) -> bool:
    allow_local_reads = coding_opening_version(turn.opened) in (29, 30, *CHECK_REMINDER_VERSIONS)
    allow_text_reads = base_check_evidence_policy(turn.opened) in (
        REQUIRED_CHECK_TEXT_READ_EVIDENCE_VERSION, *DEFERRED_CHECKPOINT_EVIDENCE_VERSIONS,
    )

    def proven_read(key):
        if not allow_local_reads:
            return False
        if turn.effects.get(key, {}).get("proof") == {"local_read": True}:
            return True
        if allow_text_reads and (result := turn.results.get(key)):
            return result["result"].get("local_text_read") is True
        return False

    return any(
        seq > sequence and not proven_read(key)
        for key, seq in turn.effect_sequences.items()
    )


def required_check_report(turn, *, pending: bool = False) -> dict | None:
    command = turn.opened.get("required_check")
    if command is None:
        return None
    if closed := getattr(turn, "closed", None):
        if "required_check_final_inputs" in closed:
            return dict(closed["required_check"])
    report = {"command_sha256": contract_digest({"command": command}), "status": "pending" if pending else "missing"}
    tail_lines = turn.opened.get("required_check_tail_lines")
    if tail_lines is not None:
        report["output_tail_lines"] = tail_lines
    timeout = turn.opened.get("required_check_timeout")
    if timeout is not None:
        report["timeout_seconds"] = timeout
    if coding_opening_version(turn.opened) in RESERVED_CHECK_TURN_VERSIONS:
        report["ordinary_round_limit"] = turn.ordinary_tool_round_limit
    if turn.opened.get("verifier_only_run_command") is True:
        report["verifier_only_run_command"] = True
    matches = (
        (step, turn.call_key(step, call["id"]))
        for step in sorted(turn.steps, reverse=True) for call in reversed(turn.steps[step]["calls"])
        if matches_required_check_call(turn, step, call)
    )
    latest = next((
        (step, key) for step, key in matches
        if not pending or (key in turn.results and turn.results[key].get("pending") is None)
    ), None)
    if latest is None:
        return report
    step, key = latest
    report.update(_shell_check_result(turn, step, key, detect_stale=True))
    repair = getattr(turn, "check_repair_needed", None)
    if repair and report["status"] == "passed" and report["result_sequence"] == repair["result_sequence"]:
        return {**report, "status": "superseded",
                "unconfirmed_edit_inputs": [row["path"] for row in repair["inputs"] if row["state"] != "after"]}
    if pending and (inputs := getattr(turn, "check_summary_inputs", None)):
        from wairu.sessions.required_edits import validate_final_check_edits

        return validate_final_check_edits(turn, report, inputs)
    return report


async def check_summary_guidance(turn, check: dict, continuation: str) -> tuple[str, list[dict] | None]:
    """Observe approved edits before synthesis, preserving an admitted request on retry."""
    from wairu.sessions.required_edits import observe_final_check_edits

    if (turn.provider_attempt or {}).get("step") == turn.check_summary_step:
        inputs = turn.check_summary_inputs
    else:
        inputs = await asyncio.to_thread(observe_final_check_edits, turn, check)
    changed = [row["path"] for row in inputs or () if row["state"] != "after"]
    if not changed:
        return continuation, None
    warning = (
        "The required check exited with code 0 on an earlier version. That result is superseded. "
        "Wairu could no longer confirm the approved edits for these paths (data only) "
        f"{json.dumps(changed)}. Tools are disabled for this answer. Report the earlier result and "
        "explain that the current files need verification. Do not claim the current work passed."
    )
    if continuation != CHECK_FINISH_PROMPT:
        warning = f"{continuation}\n\n{warning}"
    return warning, inputs


async def required_check_completion(turn) -> dict:
    """Build the closing check fields for a recorded Lite turn."""
    report = required_check_report(turn)
    if report is None:
        return {}
    if turn.opened.get("observe_required_check_edits") and report["status"] == "passed":
        from wairu.sessions.required_edits import observe_final_check_edits, validate_final_check_edits

        observations = await asyncio.to_thread(observe_final_check_edits, turn, report)
        if observations is not None:
            return {"required_check": validate_final_check_edits(turn, report, observations),
                    "required_check_final_inputs": observations}
    return {"required_check": report}


# Settled verifier outcomes a handoff may quote. Missing, pending, unconfirmed
# and denied states carry no recorded receipt to reopen.
REQUIRED_CHECK_ANNOTATION_STATUSES = ("failed", "timed_out", "inconsistent", "passed", "superseded")


def required_check_annotation(turn, roster):
    """Bind the latest settled required-check result to a current roster selector.

    Returns (ref, annotation) when the saved shell roster carries the exact
    receipt that required_check_report attributes to the latest settled verifier
    call, or None when no roster entry matches. The annotation quotes only the
    authoritative result fields, never the recorded output text.
    """
    report = required_check_report(turn)
    if report is None or report["status"] not in REQUIRED_CHECK_ANNOTATION_STATUSES:
        return None
    step, sequence = report.get("step"), report.get("result_sequence")
    if type(step) is not int or type(sequence) is not int:
        return None
    entry = next((row for row in roster
                  if row.get("step") == step and row.get("receipt") == sequence), None)
    if entry is None:
        return None
    annotation = {key: report[key] for key in ("status", "step", "result_sequence", "exit_code", "timed_out")
                  if key in report}
    return entry["ref"], annotation


def stall_recovery_check(turn) -> dict | None:
    """Report the exact reserved verifier that recovered an ordinary tool stall.

    Authorization requires the verifier run at the step immediately after the
    recorded stall, under the post-stall evidence policy, with a passing result
    that is still current (not superseded by a later effect).
    """
    stall = turn.tool_stall
    if not stall:
        return None
    report = required_check_report(turn)
    if (report is None or report["status"] != "passed"
            or type(report.get("step")) is not int
            or report["step"] != stall["step"] + 1
            or report["step"] != getattr(turn, "check_reminder_step", None)
            or not check_follows_tool_stall(turn, report["step"])):
        return None
    return report


def verified_completion_evidence(turn) -> dict | None:
    """Assemble the single stall-recovery marker shared by the CLI and reader.

    Requires the passing post-stall verifier plus a later tools-disabled
    synthesis with actual nonempty assistant text and no admitted calls,
    rejection or length cutoff, and never authorizes a local-stall closure.
    """
    if (turn.local_stall_at is not None or turn.interactive
            or turn.stream_category != "coding"
            or turn.truncated_tool_stream):
        return None
    from wairu.sessions.tool_outcomes import output_limited_answer

    report = stall_recovery_check(turn)
    if report is None:
        return None
    synthesis = turn.steps.get(max(turn.steps, default=-1), {})
    if (synthesis.get("step", -1) <= report["step"]
            or synthesis.get("calls") or synthesis.get("tool_rejection") is not None
            or synthesis.get("tool_round_rejected")
            or synthesis.get("output_truncated") or synthesis.get("truncated_tool_stream")
            or synthesis.get("stream_finish_reason") not in (None, "stop")
            or output_limited_answer(synthesis)
            or not (synthesis.get("text") or "").strip()):
        return None
    return {
        "status": "passed", "step": report["step"],
        "stall_step": turn.tool_stall["step"],
        "stall_sequence": turn.tool_stall["sequence"],
        "result_sequence": report["result_sequence"],
        "command_sha256": report["command_sha256"],
    }


def smoke_check_report(turn, step: int | None, command: str) -> dict:
    report = {"command_sha256": contract_digest({"command": command}),
              "status": "missing" if turn.closed else "pending"}
    if step not in turn.checkpoints:
        return report
    calls = turn.steps.get(step, {}).get("calls", ())
    if not calls:
        return report
    key = turn.call_key(step, calls[0]["id"])
    return {**report, **_shell_check_result(turn, step, key, detect_stale=False)}


def settled_shell_verdict(
    result: dict, *, summaries: Literal["all", "pytest", "none"] = "all",
    test_policy: ShellTestPolicy = ShellTestPolicy.STANDARD,
) -> dict:
    """Interpret a trusted local exit and its observed test summaries."""
    from wairu.sessions.pytest_output import observed_pytest_output
    from wairu.sessions.test_output import RUNNER_LABELS, conflicting_test_summaries, observed_test_output
    from wairu.sessions.tool_outcomes import shell_exit_details

    outcome = shell_exit_details("run_command", result)
    report = {"status": "unconfirmed", **outcome}
    if outcome.get("timed_out") is True:
        report["status"] = "timed_out"
    elif "exit_code" in outcome and outcome["exit_code"] != 0:
        report["status"] = "failed"
    elif outcome.get("exit_code") == 0:
        if summaries == "all":
            evidence = observed_test_output("run_command", result, test_policy=test_policy)
            if conflicts := conflicting_test_summaries(evidence):
                return {**report, "status": "inconsistent", "test_summary_conflicts": conflicts}
            runner = result["result"].get("test_pipeline_runner")
            if isinstance(runner, str) and runner in RUNNER_LABELS:
                return {**report, "test_pipeline_runner": runner}
        elif summaries == "pytest" and observed_pytest_output(
            "run_command", result,
        ).get("pytest_output", {}).get("shell_exit_conflict"):
            return {**report, "status": "inconsistent"}
        report["status"] = "passed"
    return report


def _shell_check_result(turn, step, key, *, detect_stale):
    report = {"step": step, "status": "unconfirmed"}
    if turn.approvals.get(key, {}).get("approved") is False:
        return {**report, "status": "denied"}
    saved = turn.results.get(key, {})
    if "shell_completion" not in saved:
        return report

    sequence = turn.result_sequences[key]
    raw_policy = _runner_policy(turn.opened.get("required_check_evidence"))
    policy = _previous_runner_policy(raw_policy)
    if policy in _BEFORE_COMPLETION_EVIDENCE_VERSIONS:
        policy -= BEFORE_COMPLETION_CHECK_EVIDENCE_POLICY_OFFSET
    if (policy in _TEST_SUMMARIES_EVIDENCE_VERSIONS or policy in _REQUIRED_CHECK_TIMEOUT_EVIDENCE_VERSIONS
            or policy in _OPTIONAL_PREVIEW_EVIDENCE_VERSIONS):
        summaries = "all"
    else:
        summaries = "pytest" if policy in REQUIRED_CHECK_EVIDENCE_VERSIONS else "none"
    test_policy = ShellTestPolicy.STANDARD
    if raw_policy in _UNITTEST_RUNNER_POLICIES:
        test_policy = ShellTestPolicy.UNITTEST
    elif raw_policy in _VITEST_RUNNER_POLICIES:
        test_policy = ShellTestPolicy.VITEST
    elif raw_policy in _EXTENDED_RUNNER_POLICIES:
        test_policy = ShellTestPolicy.GO_CARGO
    report.update(result_sequence=sequence, **settled_shell_verdict(
        saved["result"], summaries=summaries, test_policy=test_policy,
    ))
    if report["status"] == "passed" and detect_stale:
        phases = [turn.effects.get(key, {}).get("required_edit_inputs", ()), saved.get("required_edit_inputs", ())]
        if supervisor := saved.get("supervisor_edit_inputs"):
            phases.extend((supervisor["before"], supervisor["after"]))
        observations = [
            {row["path"]: (row["result_sequence"], row["state"]) for row in rows} for rows in phases
        ]
        observed_paths = set().union(*observations)
        unconfirmed = []
        paths = turn.opened.get("required_edit_paths")
        if paths is None and turn.opened.get("observe_required_check_edits"):
            paths = list(dict.fromkeys(path for phase in observations for path in phase))
        for path in paths or ():
            if path in observed_paths:
                observed = {phase.get(path) for phase in observations}
                if len(observed) != 1 or None in observed or next(iter(observed))[1] != "after":
                    unconfirmed.append(path)
        if unconfirmed:
            report["unconfirmed_edit_inputs"] = unconfirmed
        if unconfirmed or _later_effect(turn, sequence):
            report["status"] = "superseded"
    return report


def readiness_result_sequence(turn, step: int, command: str) -> int | None:
    """Find a current passing readiness receipt in the preceding ordinary round."""
    calls = turn.steps.get(step, {}).get("calls", ())
    if step in turn.checkpoints or len(calls) != 1 or not matches_verifier_call(calls[0], command, opening=turn.opened):
        return None
    result = _shell_check_result(turn, step, turn.call_key(step, calls[0]["id"]), detect_stale=True)
    return result["result_sequence"] if result["status"] == "passed" else None


def readiness_guidance(opening: dict) -> str | None:
    probes = list(dict.fromkeys(row["ready_after"] for row in opening.get("checkpoints", ()) if "ready_after" in row))
    if not probes:
        return None
    return (
        "The operator configured readiness commands for early smoke checks. When the corresponding component is in place, "
        "call run_command with its exact readiness command as a standalone call under the normal approval policy. "
        "A passing result can bring the smoke check forward. The required final verifier still governs completion.\n"
        + json.dumps(probes, ensure_ascii=False)
    )


def check_reminder_needed(turn) -> bool:
    report = required_check_report(turn)
    if report is None:
        return False
    status = report["status"]
    can_recheck = status in {"failed", "inconsistent"} or (
        status == "timed_out" and turn.opened.get("required_check_evidence") in _TIMEOUT_RECHECK_POLICIES
    )
    return status in {"missing", "superseded"} or (can_recheck and _later_effect(turn, report["result_sequence"]))


async def check_still_needs_repair(turn) -> bool:
    """A verifier-only follow-up cannot confirm a file that still differs from the approved edit."""
    if not turn.opened.get("observe_required_check_edits"):
        return False
    report = required_check_report(turn)
    if (not report or not report.get("unconfirmed_edit_inputs")
            or _later_effect(turn, report["result_sequence"])):
        return False
    from wairu.sessions.required_edits import observe_verifier_edits

    observations = await asyncio.to_thread(observe_verifier_edits, turn)
    return any(row["state"] != "after" for row in observations)


def check_follows_rejected_proposal(turn, step: int | None) -> bool:
    """Whether an exact verifier may follow this settled ordinary rejection."""
    if (base_check_evidence_policy(turn.opened) not in POST_REJECTION_CHECK_EVIDENCE_VERSIONS
            or step is None or not 1 <= step <= turn.ordinary_tool_round_limit
            or step - 1 in turn.checkpoints):
        return False
    previous = turn.steps.get(step - 1, {}).get("tool_rejection")
    if previous is None or previous["repair"] is not False:
        return False
    return _named_edits_ready_for_check(turn, "defer_rejection_check_until_edits", step - 1)


def check_follows_tool_stall(turn, step: int | None) -> bool:
    """Allow only the step immediately after a stopped ordinary tool round."""
    stall = turn.tool_stall
    return bool(
        base_check_evidence_policy(turn.opened) in POST_STALL_CHECK_EVIDENCE_VERSIONS
        and stall and step == stall["step"] + 1 <= turn.ordinary_tool_round_limit
        and stall["step"] not in turn.checkpoints
        and _named_edits_ready_for_check(turn, "defer_stall_check_until_edits", stall["step"])
    )


def _named_edits_ready_for_check(turn, policy: str, through_step: int) -> bool:
    if not turn.opened.get(policy):
        return True
    from wairu.sessions.required_edits import required_edits_report

    report = required_edits_report(turn, through_step=through_step)
    return bool(report and not report["missing"])


def focused_correction_editor(turn, step: int) -> str | None:
    if (turn.opened.get("repair_reserve_correction") is not True
            or step != turn.ordinary_tool_round_limit - 1 or turn.check_reminder_step is not None):
        return None
    report = required_check_report(turn, pending=True)
    if report is None or report.get("step") not in turn.checkpoints:
        return None
    retryable = report["status"] in {"failed", "inconsistent"} or (
        report["status"] == "timed_out" and turn.opened.get("required_check_evidence") in _TIMEOUT_RECHECK_POLICIES
    )
    if retryable and not _later_effect(turn, report["result_sequence"]):
        return turn.opened["headless_repair_focus"]["editor"]
    return None


def checkpoint_repair_prompt(turn, step: int) -> str | None:
    if step >= turn.ordinary_tool_round_limit:
        return None
    checkpoint = coding_opening_version(turn.opened) in CHECKPOINT_REPAIR_VERSIONS and any(
        checkpoint < step for checkpoint in turn.checkpoints
    )
    ready_check = (turn.required_edits_checkpoint or {}).get("step") == step - 1
    scoped = ready_check or turn.opened.get("verifier_only_run_command") is True
    if not (checkpoint or scoped):
        return None
    report = required_check_report(turn, pending=True)
    if report is None or report["status"] == "passed":
        return None
    failed_now = scoped and report["status"] in ("failed", "inconsistent") and report.get("step") == step - 1
    retained_failure = (
        turn.opened.get("retain_failed_check_guidance") is True
        and report["status"] in ("failed", "inconsistent") and report["step"] < step - 1
        and not _later_effect(turn, report["result_sequence"])
    )
    timed_out_now = (
        report["status"] == "timed_out" and report.get("step") == step - 1
        and turn.opened.get("required_check_evidence") in _TIMEOUT_RECHECK_POLICIES
    )
    if not (checkpoint or failed_now or timed_out_now or retained_failure):
        return None
    remaining = turn.ordinary_tool_round_limit - step
    deferred = (base_check_evidence_policy(turn.opened) in DEFERRED_CHECKPOINT_EVIDENCE_VERSIONS
                and valid_check_after_rounds(step, turn.tool_round_limit))
    pending = sum(
        (deferred or row["after_rounds"] > step) and row["after_rounds"] not in turn.checkpoint_allocations
        for row in turn.opened.get("checkpoints", ())
    )
    remaining -= min(pending, remaining - 1) if deferred else pending
    budget = ("One ordinary tool round remains" if remaining == 1 else
              f"{remaining} ordinary tool rounds remain")
    editor = focused_correction_editor(turn, step)
    failure = ""
    if editor or failed_now or timed_out_now:
        outcome = "timed out" if report["status"] == "timed_out" else "failed"
        failure = (f"The required check {outcome} on the current candidate. "
                   "Use the saved output and native tools to make a repair before running it again. ")
    elif retained_failure:
        failure = (
            "The required check already failed and only verified reads followed it. "
            "Use that saved failure and the source just read to make the required edit before rerunning the check. "
        )
    if editor:
        source_guidance = (
            "Use current_source when available, or the successful edit's replacement text, as the exact matching source. "
            if turn.opened.get("repair_correction_source_bytes") else
            "Use the successful edit's replacement text as the matching source for your correction. "
        )
        return (
            f"{failure}One ordinary tool round remains, reserved for {editor} on the admitted file. "
            "The opening reads are complete and the checkpoint observed the previous edit on disk. "
            "When an earlier source page says superseded_by_applied_edit, the live revision matches your successful edit. "
            f"{source_guidance}"
            "Apply a change that addresses the new verifier result and preserves the original requirements. "
            "The next tool round can only run the exact verifier. If the evidence is insufficient, report the failed check."
        )
    return (
        f"{failure}{budget} before the reserved verification round, which can only run the exact check. "
        "If the available evidence identifies a repair, apply it now. "
        "Use the remaining ordinary rounds for changes or essential diagnostics. Report any unresolved blocker."
    )


def reserved_check_guidance(limit: int) -> str:
    return (
        f"Ordinary tool rounds are limited to {limit} before the reserved verification round, which runs the "
        "exact check separately. Prioritize useful evidence and finish the task while ordinary tools are "
        "available; leave the exact check for the reserved round as needed."
    )


def reserved_round_notice(receipts, step: int) -> str | None:
    limit = receipts.ordinary_tool_round_limit
    remaining = limit - step
    if remaining not in (1, 2):
        return None
    budget = ("One ordinary tool round remains" if remaining == 1 else
              f"{remaining} ordinary tool rounds remain")
    return (
        f"{budget} before the reserved verification round. "
        "Use the remaining ordinary rounds for essential work."
    )


def pinned_verifier_arguments(command: str, output_tail_lines: int | None = None,
                             timeout: int | None = None) -> dict:
    """Build the exact run_command arguments shared by the reserved schema, the
    exact-match reducer and the prompt example. A configured zero is kept as a
    real value whenever it is valid."""
    arguments = {"command": command}
    if output_tail_lines is not None:
        arguments["output_tail_lines"] = output_tail_lines
    if timeout is not None:
        arguments["timeout"] = timeout
    return arguments


def verifier_arguments(opening: dict, command: str) -> dict:
    if command == opening.get("required_check"):
        return pinned_verifier_arguments(command, opening.get("required_check_tail_lines"),
                                         opening.get("required_check_timeout"))
    return {"command": command}


def scoped_verifier_commands(opening: dict) -> tuple[str, ...]:
    """Return the final verifier, smoke checks, and shell readiness probes in admission order."""
    commands = [opening.get("required_check"), opening.get("check_checkpoint_command")]
    for row in opening.get("checkpoints", ()):
        commands.extend((row.get("command"), row.get("ready_after")))
    return tuple(dict.fromkeys(command for command in commands if command is not None))


def verifier_input_schema(arguments: dict) -> dict:
    return {
        "type": "object", "additionalProperties": False, "required": list(arguments),
        "properties": {name: {"type": "string" if name == "command" else "integer", "enum": [value]}
                       for name, value in arguments.items()},
    }


def scoped_verifier_schema(opening: dict) -> tuple[dict, str]:
    commands = scoped_verifier_commands(opening)
    schema = verifier_input_schema(verifier_arguments(opening, commands[0]))
    if len(commands) == 1:
        description = "Run the exact configured verifier. Use only the arguments in its schema."
    else:
        schema["required"] = ["command"]
        schema["properties"]["command"]["enum"] = list(commands)
        description = (
            "Run a configured verifier, smoke check or readiness probe. Include the pinned timeout or output_tail_lines "
            "from this schema only for the first listed command. The other commands take just command."
        )
    return schema, description


_VERIFIER_ARGUMENTS_COMMON = (
    "Call run_command with exactly the following JSON object as its arguments. "
    "Omit every argument absent from this object. Include timeout and output_tail_lines "
    "only when present in this object. Omit them when they are not configured. "
)
VERIFIER_ARGUMENTS_NOTE = _VERIFIER_ARGUMENTS_COMMON + "Other ordinary shell commands keep their usual options.\n"


def verifier_prompt_command(
    command: str, output_tail_lines: int | None, timeout: int | None = None, *, scoped: bool = False,
) -> str:
    arguments = pinned_verifier_arguments(command, output_tail_lines, timeout)
    note = (_VERIFIER_ARGUMENTS_COMMON + "Use run_command only for the verification commands in its schema.\n"
            if scoped else VERIFIER_ARGUMENTS_NOTE)
    return f"{json.dumps(command)}\n\n{note}{json.dumps(arguments)}"


def matches_verifier_call(call, command: str | None, *, opening: dict | None = None) -> bool:
    if command is None or call["name"] != "run_command":
        return False
    expected = verifier_arguments(opening or {}, command)
    actual = call["arguments"]
    return actual == expected and all(type(actual[name]) is int for name in expected if name != "command")


def matches_scoped_verifier_call(opening: dict, call: dict) -> bool:
    command = call["arguments"].get("command")
    return command in scoped_verifier_commands(opening) and matches_verifier_call(call, command, opening=opening)


def matches_required_check_call(turn, step: int, call) -> bool:
    opening = turn.opened
    command = opening.get("required_check")
    return (command is not None and call["name"] == "run_command" and call["arguments"].get("command") == command
            and (opening.get("required_check_tail_lines") is None and opening.get("required_check_timeout") is None
                 or matches_turn_verifier_call(turn, step, call)))


def matches_turn_verifier_call(turn, step: int, call) -> bool:
    """Match an exact verifier or equivalent ordinary shell arguments.

    Built-in shell schemas can produce explicit integer zeroes for omitted
    defaults. With a pinned timeout, only the optional-preview policy permits
    an extra bounded output tail.
    """
    command = turn.opened.get("required_check")
    if matches_verifier_call(call, command, opening=turn.opened):
        return True
    if step == getattr(turn, "check_reminder_step", None) or step in getattr(turn, "checkpoints", ()):
        return False
    if "required_check_timeout" not in turn.opened and "required_check_tail_lines" not in turn.opened:
        arguments = call["arguments"].copy()
        for name in ("timeout", "output_tail_lines"):
            if type(arguments.get(name)) is int and arguments[name] == 0:
                del arguments[name]
        return matches_verifier_call({**call, "arguments": arguments}, command)
    policy = _previous_runner_policy(turn.opened.get("required_check_evidence"))
    if policy in _BEFORE_COMPLETION_EVIDENCE_VERSIONS:
        policy -= BEFORE_COMPLETION_CHECK_EVIDENCE_POLICY_OFFSET
    if policy not in _OPTIONAL_PREVIEW_EVIDENCE_VERSIONS:
        return False
    if not valid_output_tail_lines(call["arguments"].get("output_tail_lines")):
        return False
    replay = {name: value for name, value in call["arguments"].items() if name != "output_tail_lines"}
    return matches_verifier_call({**call, "arguments": replay}, command, opening=turn.opened)
