"""Durable records of Darwin tool invocations crossing into execution."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import uuid
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

from wairu.plugins.patch_files import PATCH_FILES
from wairu.sessions.batch_patch import patch_execution_proof, patch_file_states, valid_patch_proof
from wairu.sessions.compiler_feedback import CompilerDiagnosticPrefix, compiler_error_locations, valid_compiler_locations
from wairu.sessions.darwin_editor_handoff import HANDOFF_OUTCOMES
from wairu.sessions.darwin_read_observation import READ_OBSERVATION
from wairu.sessions.darwin_tool_lineage import valid_trace_call
from wairu.sessions.darwin_source_guidance import compiler_read_suggestions
from wairu.sessions.file_publication import PRE_IMAGE_OBSERVED, PUBLICATION_FAILURES, PUBLICATION_OUTCOMES, FilePublication
from wairu.sessions.journal import CoordinatorBusy, JournalWriter, SessionJournal, contract_digest
from wairu.sessions.mutation_preview import MUTATING_FILE_TOOLS, matches_mutation_revision
from wairu.sessions.tool_outcomes import shell_exit_details, shell_result_summary, tool_failure, tool_outcome_ok
from wairu.sessions.worktree_verifiers import DEFAULT_DIAGNOSTIC_CONTEXT_LINES

if TYPE_CHECKING:
    from llmcore.agents.cognitive.models import ActResumeCheckpoint

    from wairu.sessions.mutation_preview import MutationPreview

EFFECT_STOP_REASONS = frozenset({"effect_outcome_unknown", "effect_checkpoint_failed"})
EDITOR_IDEMPOTENT_TOOL = "darwin_editor_idempotent_tool"
FILE_OBSERVATION = "pending_file_observation"
LOCAL_POST_HOOK = "pending_local_post_hook"
DUE_LOCAL_POST_HOOK = "due_local_post_hook"
FILE_EFFECT_HOOK = "file_effect_hook"
_EFFECT_OBSERVATIONS = ("pending_shell_observation", FILE_OBSERVATION, "pending_coordination_observation")
OBSERVATION_KEYS = (*_EFFECT_OBSERVATIONS, READ_OBSERVATION)
_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_RECOVERY_CONTEXT_LIMIT = 16
_COMPILER_READ_GUIDANCE = ("Compiler output already captured. Use the focused workspace read suggestions "
                           "to inspect the current source near the diagnostic before editing.")
_PATCH_STATES = ("before", "after", "diverged")
_LOG = logging.getLogger(__name__)


def confirmed_grouped_patch(effect: dict) -> bool:
    """A grouped patch can publish a confirmed partial result."""
    patch = effect.get("patch_files")
    states = effect.get("evidence", {}).get("patch_states")
    return (effect.get("tool") == PATCH_FILES and valid_patch_proof(patch)
            and effect.get("state") in {"succeeded", "failed"}
            and isinstance(states, list) and len(states) == len(patch["files"])
            and all(state in _PATCH_STATES for state in states)
            and (effect["state"] == "succeeded") == all(state == "after" for state in states))


def claim_fly_checkpoint(state_manager):
    """Serialize writers of the same Fly state file across processes."""
    path = getattr(state_manager, "path", None)
    if not isinstance(path, Path):
        return nullcontext()
    return fly_checkpoint_lease(path).claim()


def fly_checkpoint_lease(path: Path) -> JournalWriter:
    path = path.resolve()
    owner = uuid.uuid5(uuid.NAMESPACE_URL, f"wairu:fly-state:{path}").hex
    return JournalWriter(SessionJournal(path.parent), str(path.parent), path.name, "fly-state", owner)


def save_fly_checkpoint(
    path: Path, data: dict, *, max_bytes: int | None = None, replace_wait_seconds: float = 0,
) -> None:
    """Commit the private checkpoint while the Fly state lease is held."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = None
    directory = None if os.name == "nt" else os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=".fly-state-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, default=str)
            stream.flush()
            if max_bytes is not None and os.fstat(stream.fileno()).st_size > max_bytes:
                raise ValueError("Fly checkpoint exceeds the reader's size limit.")
            os.fsync(stream.fileno())
        if directory is None:
            from wairu.plugins.windows_paths import replace_windows_file

            replace_windows_file(temporary, path, wait_seconds=replace_wait_seconds)
        else:
            os.replace(temporary, path)
            os.fsync(directory)
    finally:
        if directory is not None:
            os.close(directory)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class DarwinEffectCheckpoint:
    """Write the invocation before dispatch, then store bounded effect evidence."""

    def __init__(
        self, manager: Any, workspace: Path, session_id: str, *,
        turn_id: str | None = None, record_tool_hooks: bool = False, record_due_local_hooks: bool = False,
        safe_shell_text=None, safe_hook_evidence=None, shell_feedback_chars: int = 0,
        observe_shell_results: bool = False,
        observe_file_edits: bool = False,
        observe_coordination_results: bool = False,
        bind_coordination_at_dispatch: bool = False,
        compiler_resolver=None, diagnostic_context_lines: int = DEFAULT_DIAGNOSTIC_CONTEXT_LINES,
        diagnostic_prefix_bytes: int = 0, grouped_patch=None, editor_handoff=None, swarm_sessions=None,
    ):
        self._manager = manager
        self.workspace = str(workspace.resolve())
        self.session_id = session_id
        self.turn_id = turn_id
        self.record_tool_hooks = record_tool_hooks
        self.record_due_local_hooks = record_due_local_hooks
        self._safe_shell_text = safe_shell_text
        self._safe_hook_evidence = safe_hook_evidence
        self._shell_feedback_chars = shell_feedback_chars
        self.observe_shell_results = observe_shell_results
        self.observe_file_edits = observe_file_edits
        self.observe_coordination_results = observe_coordination_results
        self.bind_coordination_at_dispatch = bind_coordination_at_dispatch
        self._compiler_resolver = compiler_resolver
        self._diagnostic_context_lines = diagnostic_context_lines
        self._diagnostic_prefix_bytes = diagnostic_prefix_bytes
        self.grouped_patch = grouped_patch
        self.editor_handoff = editor_handoff
        self._swarm_sessions = swarm_sessions
        self._effect: dict | None = None
        self._history: dict[str, dict] = {}
        self._recovered: dict[str, dict] = {}

    def read_receipts(self, extra: dict) -> tuple[dict | None, list[dict], list[dict]]:
        """Read the current, archived and previously recovered receipts."""
        recorded = extra.get("darwin_effect")
        recovered = extra.get("darwin_recovered_effects", [])
        history = extra.get("darwin_effect_history", [])
        if not isinstance(recovered, list) or not isinstance(history, list):
            raise ValueError("Invalid recovered Darwin effect checkpoint.")
        earlier = [*recovered, *history]
        for receipt in [*earlier, *([recorded] if recorded is not None else [])]:
            self._validate(receipt)
        if any(receipt["state"] in ("started", "unknown") for receipt in earlier):
            raise ValueError("Invalid recovered Darwin effect checkpoint.")
        if legacy := getattr(self._manager, "reviewed_shell_commands", None):
            def restore_identity(receipt):
                if (receipt.get("reviewed_shell") and "shell_command" not in receipt
                        and (command := legacy.get(receipt["id"]))):
                    return {**receipt, "shell_command": command}
                return receipt
            recorded = restore_identity(recorded) if recorded is not None else None
            history = [restore_identity(receipt) for receipt in history]
            recovered = [restore_identity(receipt) for receipt in recovered]
        return recorded, history, recovered

    async def restore(self, extra: dict, skip: str | None = None) -> str:
        recorded, history, recovered = self.read_receipts(extra)
        if recorded is not None and recorded["state"] in ("started", "unknown"):
            if skip == recorded["id"]:
                recorded = {**recorded, "state": "skipped"}
            elif skip is None and recorded.get("private_council"):
                state, _ = await self.council_result(recorded)
                if state not in {"delivered", "withheld"}:
                    raise ValueError(self.review_message(recorded, turn_id=self.turn_id))
                recorded = {**recorded, "state": "succeeded" if state == "delivered" else "failed", "evidence": {}}
            elif skip is None and recorded.get("swarm"):
                refusals: dict[int, str] = {}
                opened, result = await self.swarm_result(recorded, reconcile=True, refusals=refusals)
                if result is None:
                    from wairu.sessions.darwin_recording import DARWIN_RECORDING

                    if opened:
                        raise ValueError(await self._pending_swarm_message(recorded["swarm"]["batch"], refusals))
                    if self._manager.writer.category == DARWIN_RECORDING:
                        selection = recorded["swarm"]["batch"]
                        raise ValueError(f"Recover the original Swarm with --resume-turn {self.turn_id} "
                                         f"--swarm-retry {selection}. Inspect it with wairu turn recovery.")
                    raise ValueError(self.review_message(recorded, turn_id=self.turn_id))
                recorded = {**recorded, "state": "succeeded" if result["ok"] else "failed", "evidence": {}}
            elif skip is None and recorded.get("editor_handoff"):
                self._verify_editor_action(recorded, self._observation_binding(extra, FILE_OBSERVATION))
                recorded, _ = await self._confirm_editor_handoff(recorded)
            elif skip is None and (patch := recorded.get("patch_files")):
                try:
                    result = await asyncio.to_thread(self.grouped_patch.recover, patch, self._manager.writer.journal)
                except (CoordinatorBusy, OSError, ValueError) as exc:
                    raise ValueError("Could not inspect the recorded patch images. Reopen the saved turn to retry.") from exc
                states = patch_file_states(patch, result)
                if states is None:
                    raise ValueError("Recovered patch images differ from the approved manifest.")
                state = "succeeded" if all(image == "after" for image in states) else "failed"
                recorded = {**recorded, "state": state, "evidence": {"patch_states": states}}
            elif skip is None and (verified := await self._observe_file_effect(recorded)) is not None:
                recorded = verified
            else:
                message = self.review_message(recorded, turn_id=self.turn_id)
                pending_shell = getattr(self._manager, "pending_shell_recovery", None)
                if pending_shell is not None and pending_shell():
                    message += " Record your observation with `wairu turn resolve-shell` before resuming."
                raise ValueError(message)
        elif skip is not None:
            raise ValueError("No unresolved Darwin invocation matches --skip-unknown-effect.")
        self._recovered = {receipt["signature"]: receipt for receipt in [*recovered, *history]}
        if recorded is not None:
            self._recovered.pop(recorded["signature"], None)
            self._recovered[recorded["signature"]] = recorded
        if recorded is not None or history:
            fields = self._recover_file_hook(extra, recorded) if extra.get(FILE_EFFECT_HOOK) is not None else None
            await self._save(None, history={}, fields=fields)
        observing = {binding["effect"] for key in _EFFECT_OBSERVATIONS
                     if (binding := self._observation_binding(extra, key)) is not None}
        if due := extra.get(DUE_LOCAL_POST_HOOK):
            observing.add(due["effect"])
        receipts = [receipt for receipt in self._recovered.values() if receipt["id"] not in observing]
        if not receipts:
            return ""
        owner = "Wairu" if self.turn_id else "Fly"
        lines = [f"{owner} recovered the following earlier tool invocations. Continue from their recorded outcomes."]
        omitted = len(receipts) - _RECOVERY_CONTEXT_LIMIT
        if omitted > 0:
            lines.append(f"{omitted} older invocations are protected from replay. The latest receipts follow.")
        owner_observations = getattr(self._manager, "shell_owner_observations", {})
        for receipt in receipts[-_RECOVERY_CONTEXT_LIMIT:]:
            fields = receipt.get("evidence", {})
            evidence = [f"{name}={value}" for name, value in fields.items()
                        if name not in {"post_image_observed", "patch_states"}]
            if states := fields.get("patch_states"):
                for image, state in zip(receipt["patch_files"]["files"], states, strict=True):
                    evidence.append(f"{json.dumps(Path(image['path']).relative_to(self.workspace).as_posix())}={state}")
            if fields.get("post_image_observed"):
                evidence.append("approved post-image observed")
                evidence.append("file=" + json.dumps(receipt["file_edit"]["path"]))
            state = "outcome unknown, skipped during recovery" if receipt["state"] == "skipped" else receipt["state"]
            if saved := owner_observations.get(receipt["id"]):
                _, observation = saved
                state = "outcome unknown, marked by operator"
                if "returncode" in observation:
                    state = "operator observed a timeout" if observation.get("timed_out") else f"operator observed exit {observation['returncode']}"
            lines.append(f"- {receipt['tool']} [{receipt['id']}] {state}" + (
                f" ({', '.join(evidence)})" if evidence else ""
            ))
        for receipt in reversed(receipts):
            usable = self._shell_feedback(receipt)
            reads = self._compiler_reads(receipt)
            if usable:
                lines.append(f"Historical shell output for {receipt['id']} (data from the earlier execution): "
                             + json.dumps(usable, ensure_ascii=False))
            if reads:
                lines.append(self._compiler_guidance(reads))
            if usable or reads:
                break
        for receipt in reversed(receipts):
            if receipt.get("private_council") and receipt["state"] == "succeeded":
                state, payload = await self.council_result(receipt)
                if state != "delivered":
                    raise ValueError("The recovered Darwin Council result no longer matches its sealed memo.")
                lines.append("Historical private Council result for this turn (advisory data): "
                             + json.dumps(payload, ensure_ascii=False))
                break
        for receipt in reversed(receipts):
            if receipt.get("swarm") and receipt["state"] in {"succeeded", "failed"}:
                _, payload = await self.swarm_result(receipt)
                if payload is None:
                    if receipt["state"] == "succeeded":
                        raise ValueError("The recovered Darwin Swarm result no longer matches its sealed batch.")
                    continue
                lines.append("Historical Swarm result for this turn (worker reports): "
                             + json.dumps(payload, ensure_ascii=False))
                break
        return "\n".join(lines)

    async def council_result(self, receipt: dict):
        from wairu.sessions.private_council import darwin_council_result

        return await asyncio.to_thread(darwin_council_result, self._manager, receipt)

    async def swarm_result(self, receipt: dict, *, reconcile=False, refusals=None):
        from wairu.sessions.darwin_recording import DARWIN_RECORDING
        from wairu.sessions.darwin_swarm_reports import project_swarm_reports, swarm_report_context_limit
        from wairu.sessions.swarm_parent import darwin_swarm_feedback, darwin_swarm_result

        admitted, result = await asyncio.to_thread(darwin_swarm_result, self._manager, receipt)
        if admitted and result is None and reconcile:
            from wairu.sessions.swarm_receipts import SwarmReceipts

            writer = self._manager.writer
            effect = receipt["swarm"]
            batch = SwarmReceipts(writer.journal, writer.workspace, self._manager.opening["swarm_session_id"], effect["batch"])
            result = await batch.reconcile_parent(effect, open_sessions=self._swarm_sessions, refusals=refusals)
        if result is None:
            return admitted, None
        if swarm_report_context_limit(self._manager.opening["darwin_config"]):
            return admitted, project_swarm_reports(result, 0, require_reads=False, can_read=False)
        scope = self._manager.opening["swarm_scope"]
        return admitted, darwin_swarm_feedback(
            result, self._shell_feedback_chars,
            report_budget_denials=(self._manager.writer.category == DARWIN_RECORDING
                                   and "worker_default" in scope and scope["guarded_streams"]),
        )

    async def _pending_swarm_message(self, batch, refusals):
        from wairu.sessions.darwin_recording import DARWIN_RECORDING
        from wairu.sessions.swarm_receipts import read_swarm, unresolved_parent_members

        writer = self._manager.writer
        roster = await asyncio.to_thread(read_swarm, writer.journal, writer.workspace, batch, reconcile_stops=True)
        total = len(roster["members"])
        settled = total - len(unresolved_parent_members(roster))
        headless = writer.category == DARWIN_RECORDING
        inspect = f"wairu swarm recovery {batch}" if headless else f"/swarm recovery {batch}"
        if len(refusals) == 1:
            inspect += f" --member {next(iter(refusals))}"
        if headless:
            inspect += " --text"
        return "\n".join([
            f"Darwin Swarm {batch} has no sealed result.",
            f"Generation {roster['generation']} · {settled} of {total} workers settled.",
            *(f"Member {ordinal} · {reason}" for ordinal, reason in sorted(refusals.items())),
            "Inspect the pending workers.",
            inspect,
        ])

    def _shell_feedback(self, receipt: dict) -> dict:
        return {name: text for name, text in receipt.get("shell_feedback", {}).items()
                if self._safe_shell_text is not None and self._safe_shell_text(text)}

    def _compiler_reads(self, receipt: dict) -> list[dict]:
        if self._compiler_resolver is None:
            return []
        root = Path(self.workspace)
        admitted = []
        for location in receipt.get("compiler_locations", ()):
            path = root / location["path"]
            try:
                if self._compiler_resolver(str(path)) == path and path.is_file():
                    admitted.append(location)
            except (OSError, RuntimeError, ValueError):
                continue
        return compiler_read_suggestions(admitted, self._diagnostic_context_lines)

    @staticmethod
    def _compiler_guidance(reads: list[dict]) -> str:
        return _COMPILER_READ_GUIDANCE + " " + json.dumps(reads, ensure_ascii=False)

    def _source_read_feedback(self, effect: dict) -> dict:
        if reads := self._compiler_reads(effect):
            return {"source_read_guidance": _COMPILER_READ_GUIDANCE, "suggested_reads": reads}
        return {}

    def shell_source_read_feedback(self, receipt: dict) -> dict:
        effect = self._effect
        return self._source_read_feedback(effect) if effect and effect["id"] == receipt["id"] else {}

    def saved_shell_observation(self, extra: dict):
        if (binding := self._observation_binding(extra, "pending_shell_observation")) is None:
            return None
        from llmcore.agents.cognitive.models import ObserveResumeCheckpoint
        from llmcore.models import ToolResult

        action, effect = self.observation_action(binding)
        owner_observations = getattr(self._manager, "shell_owner_observations", {})
        if self.observe_shell_results and action.action.name == "run_command" and effect["state"] == "skipped":
            if saved := owner_observations.get(effect["id"]):
                receipt, observation = saved
                feedback = {"source": "operator_observation", "outcome": receipt["outcome"]}
                feedback.update({name: value for name, value in observation.items()
                                 if not isinstance(value, str) or (self._safe_shell_text and self._safe_shell_text(value))})
                return ObserveResumeCheckpoint(
                    **action.model_dump(), result=ToolResult(
                        tool_call_id=action.action.id, content=json.dumps(feedback, ensure_ascii=False),
                        is_error=observation.get("returncode") != 0,
                    ),
                )
        evidence = effect.get("evidence", {})
        if (not self.observe_shell_results or action.action.name != "run_command"
                or effect.get("reviewed_shell") is not True
                or effect.get("state") not in ("succeeded", "failed") or "exit_code" not in evidence):
            raise ValueError("The saved Darwin observation does not match a confirmed local shell exit.")
        feedback = {
            "returncode": evidence["exit_code"], "timed_out": evidence.get("timed_out", False),
            "source": "saved_shell_exit", **self._source_read_feedback(effect),
            **self._shell_feedback(effect),
        }
        return ObserveResumeCheckpoint(
            **action.model_dump(),
            result=ToolResult(
                tool_call_id=action.action.id, content=json.dumps(feedback, ensure_ascii=False),
                is_error=effect["state"] == "failed",
            ),
        )

    def saved_file_observation(self, extra: dict):
        if (binding := self._observation_binding(extra, FILE_OBSERVATION)) is None:
            return None
        from llmcore.agents.cognitive.models import ObserveResumeCheckpoint
        from llmcore.models import ToolResult

        action, effect = self.observation_action(binding)
        if offer := effect.get("editor_handoff"):
            if effect["state"] not in {"succeeded", "failed"}:
                raise ValueError("The saved Darwin editor handoff is still awaiting acknowledgment.")
            execution = self.editor_handoff.execution(effect["tool"], offer, effect["evidence"]["editor_outcome"])
            ok = tool_outcome_ok(effect["tool"], execution)
            feedback = execution["result"] if ok else {
                "error": execution.get("error") or "The editor saved only the applicable replacements.",
                "result": execution["result"],
            }
            return ObserveResumeCheckpoint(
                **action.model_dump(),
                result=ToolResult(tool_call_id=action.action.id, content=json.dumps(feedback, ensure_ascii=False),
                                  is_error=not ok),
            )
        if patch := effect.get("patch_files"):
            if not self.observe_file_edits or effect["state"] not in {"succeeded", "failed"}:
                raise ValueError("The saved grouped patch does not have a confirmed image observation.")
            states = effect["evidence"]["patch_states"]
            failed = effect["state"] == "failed"
            feedback = {"source": "saved_patch_files", "status": "stopped" if failed else "applied", "files": [
                {**image, "state": state} for image, state in zip(patch["files"], states, strict=True)
            ]}
            if failed:
                feedback["error"] = "The interrupted patch did not reach every approved post-image."
            return ObserveResumeCheckpoint(
                **action.model_dump(),
                result=ToolResult(tool_call_id=action.action.id, content=json.dumps(feedback, ensure_ascii=False),
                                  is_error=failed),
            )
        proof = effect.get("file_edit")
        if not self.observe_file_edits or not proof:
            raise ValueError("The saved Darwin observation does not match a recorded local edit.")
        if failures := PUBLICATION_FAILURES.keys() & effect.get("evidence", {}).keys():
            error, = failures
            feedback = {"source": "saved_file_edit", "path": proof["path"], "error_code": error,
                        "error": PUBLICATION_FAILURES[error]}
            return ObserveResumeCheckpoint(
                **action.model_dump(),
                result=ToolResult(tool_call_id=action.action.id, content=json.dumps(feedback, ensure_ascii=False), is_error=True),
            )
        if not _confirmed_edit(effect, proof):
            raise ValueError("The saved Darwin observation does not match a confirmed local edit.")
        failed = proof.get("failed_edits", 0)
        if effect["state"] != ("failed" if failed else "succeeded"):
            raise ValueError("The saved Darwin edit outcome differs from its approved post-image.")
        feedback = {"source": "saved_file_edit", "path": proof["path"],
                    "revision": proof["after"], "size": proof["size"]}
        if action.action.name == "edit_file":
            edits = action.action.arguments.get("edits")
            if not isinstance(edits, list) or not 0 <= failed < len(edits):
                raise ValueError("The saved Darwin edit counts differ from the approved action.")
            feedback.update(applied=len(edits) - failed, failed=failed)
        if failed:
            feedback["error"] = "Only part of the approved edit applied. Read the file at its current revision before repairing it."
        if correction := binding.get("corrected_path"):
            feedback["edit_path_resolution"] = {"requested_path": action.action.arguments["path"], "path": correction}
        return ObserveResumeCheckpoint(
            **action.model_dump(),
            result=ToolResult(
                tool_call_id=action.action.id, content=json.dumps(feedback, ensure_ascii=False), is_error=bool(failed),
            ),
        )

    async def saved_local_hook_observation(self, extra: dict, *, hook_runner, state):
        if (due := extra.get(DUE_LOCAL_POST_HOOK)) is None:
            return None
        from functools import partial

        from wairu.sessions.hooks import HookRunner, observe_post_tool_hook, valid_post_tool_summary

        draft = extra.get(LOCAL_POST_HOOK)
        if (not isinstance(due, dict) or due.keys() != {"effect", "risk", "scope", "summary"}
                or due["risk"] not in {"low", "medium", "high"} or not isinstance(draft, dict)
                or len(draft) != 1 or extra.get("pending_tool_hook")
                or not isinstance(hook_runner, HookRunner) or not hook_runner.has_post_tool
                or due["scope"] != hook_runner.post_tool_scope()):
            raise ValueError("The saved local post-tool hook does not match its recording or hook policy.")
        observation = self.saved_shell_observation(draft) or self.saved_file_observation(draft)
        binding = next(iter(draft.values()))
        if (observation is None or binding["effect"] != due["effect"] or state.session_id != observation.session_id
                or state.final_answer or state.iteration_count + 1 != observation.iteration):
            raise ValueError("The saved local post-tool hook does not match the original iteration.")
        name = observation.action.name
        summary = due["summary"]
        if summary is None:
            raise ValueError("The saved post-tool hook input could not be retained. Inspect /recovery to skip the unstarted hook.")
        if (not valid_post_tool_summary(name, summary) or summary["success"] == observation.result.is_error
                or not self._hook_summary_allowed(summary)):
            raise ValueError("The saved local post-tool hook input failed its evidence checks.")
        await self.run_tool_hook(
            "post_tool", name, partial(observe_post_tool_hook, prepared_summary=summary), hook_runner,
            name, due["risk"], None, settled_fields=self.local_hook_settlement(draft),
        )
        return observation

    def _recover_file_hook(self, extra: dict, receipt: dict | None) -> dict:
        """A filesystem observation supplies no original post-hook input."""
        hook = extra[FILE_EFFECT_HOOK]
        if (not self.record_due_local_hooks or not isinstance(hook, dict)
                or hook.keys() != {"effect", "risk", "scope", "observation"}
                or hook["risk"] not in {"low", "medium", "high"} or not isinstance(hook["scope"], str)
                or receipt is None or receipt["id"] != hook["effect"]
                or not isinstance(draft := hook["observation"], dict) or draft.keys() != {FILE_OBSERVATION}
                or (self._observation_binding(draft, FILE_OBSERVATION) or {}).get("effect") != hook["effect"]
                or self.saved_file_observation(draft) is None):
            raise ValueError("The pending file hook does not match the verified Darwin edit.")
        return {FILE_EFFECT_HOOK: None, LOCAL_POST_HOOK: draft, DUE_LOCAL_POST_HOOK: {
            "effect": hook["effect"], "risk": hook["risk"], "scope": hook["scope"], "summary": None,
        }}

    @staticmethod
    def local_hook_settlement(observation: dict) -> dict:
        return {**observation, LOCAL_POST_HOOK: None, DUE_LOCAL_POST_HOOK: None}

    def _hook_summary_allowed(self, summary: dict) -> bool:
        return self._safe_hook_evidence is not None and self._safe_hook_evidence(summary)

    def _due_local_hook(self, receipt: dict, execution: dict, observation: dict, post_hook: tuple[str, str]) -> dict:
        from wairu.sessions.hooks import build_post_tool_summary, valid_post_tool_summary

        name = receipt["tool"]
        risk, scope = post_hook
        summary = build_post_tool_summary(name, {**execution, "success": tool_outcome_ok(name, execution)})
        shell_output_allowed = True
        if name == "run_command":
            payload = execution["result"]
            streams = [text for key in ("stdout", "stderr") if isinstance(text := payload.get(key), str) and text]
            shell_output_allowed = self._safe_shell_text is not None and self._safe_shell_text(*streams)
        if (not valid_post_tool_summary(name, summary) or not self._hook_summary_allowed(summary)
                or not shell_output_allowed or not self._safe_hook_evidence(execution)):
            summary = None
        return {
            LOCAL_POST_HOOK: observation,
            DUE_LOCAL_POST_HOOK: {"effect": receipt["id"], "risk": risk, "scope": scope, "summary": summary},
        }

    @staticmethod
    def _observation_binding(extra: dict, key: str) -> dict | None:
        binding = extra.get(key)
        if binding is None:
            return None
        allowed = ({"corrected_path"} if key == FILE_OBSERVATION else set())
        if (not isinstance(binding, dict) or binding.keys() - allowed != {"effect", "act"}
                or not isinstance(binding["effect"], str)
                or ("corrected_path" in binding and not _relative_file_path(binding["corrected_path"]))):
            raise ValueError("Invalid Darwin observation binding.")
        return binding

    def observation_action(self, binding: dict):
        from llmcore.agents.cognitive.models import ActResumeCheckpoint

        action = ActResumeCheckpoint.model_validate(binding["act"])
        arguments = action.action.arguments
        if correction := binding.get("corrected_path"):
            arguments = {**arguments, "path": correction}
        signature = contract_digest({"tool": action.action.name, "arguments": arguments})
        effect = self._recovered.get(signature)
        if action.session_id != self.session_id or effect is None or effect["id"] != binding["effect"]:
            raise ValueError("The saved Darwin observation belongs to a different invocation.")
        return action, effect

    async def saved_coordination_observation(self, extra: dict, *, hook_runner=None, state=None):
        post_hook = extra.get("pending_coordination_post_hook")
        if (binding := self._observation_binding(extra, "pending_coordination_observation")) is None:
            if post_hook is not None:
                raise ValueError("The saved post-tool hook is missing its coordination action.")
            return None
        from llmcore.agents.cognitive.models import ObserveResumeCheckpoint
        from llmcore.models import ToolResult

        action, effect = self.observation_action(binding)
        payload = error = None
        execution = None
        expected = "succeeded"
        if self.observe_coordination_results and effect.get("private_council"):
            from wairu.sessions.private_council import COUNCIL_DELIVERY_WITHHELD_MESSAGE

            delivery, payload = await self.council_result(effect)
            if delivery == "withheld" and effect["state"] == "failed":
                error = f"ERROR: Error executing tool '{action.action.name}': {COUNCIL_DELIVERY_WITHHELD_MESSAGE}"
                execution = tool_failure("council_delivery_withheld", COUNCIL_DELIVERY_WITHHELD_MESSAGE)
            elif delivery != "delivered":
                payload = None
        elif self.observe_coordination_results and effect.get("swarm"):
            from wairu.sessions.swarm_parent import darwin_swarm_tool_return

            _, payload = await self.swarm_result(effect)
            if payload is not None:
                expected = "succeeded" if payload["ok"] else "failed"
                execution = {"success": payload["ok"], "result": payload}
                payload = darwin_swarm_tool_return(payload)
        if error is None and (effect["state"] != expected or payload is None):
            raise ValueError("The saved Darwin coordination observation has no matching sealed outcome.")
        if post_hook is not None:
            from wairu.sessions.hooks import observe_post_tool_hook

            if (not self.bind_coordination_at_dispatch or not isinstance(post_hook, dict)
                    or post_hook.keys() != {"effect", "risk"} or post_hook["effect"] != effect["id"]
                    or post_hook["risk"] not in ("low", "medium", "high")
                    or not getattr(hook_runner, "has_post_tool", False)):
                raise ValueError("The saved Darwin post-tool hook does not match the coordination effect or hook policy.")
            if (state is None or state.session_id != action.session_id or state.final_answer
                    or state.iteration_count + 1 != action.iteration or extra.get("pending_tool_hook")):
                raise ValueError("The saved Darwin post-tool hook cannot run at this iteration boundary.")
            await self.run_tool_hook(
                "post_tool", action.action.name, observe_post_tool_hook, hook_runner, action.action.name,
                post_hook["risk"], execution if execution is not None else {"success": True, "result": payload},
                settled_fields={"pending_coordination_post_hook": None},
            )
        # Match llmcore's ToolManager representation of the original return.
        return ObserveResumeCheckpoint(
            **action.model_dump(),
            result=ToolResult(tool_call_id=action.action.id, content=error if error is not None else str(payload),
                              is_error=error is not None, error_type="execution_failed" if error is not None else None),
        )

    @staticmethod
    def _observation_fields(key: str, effect: dict, action: ActResumeCheckpoint) -> dict:
        return {key: {"effect": effect["id"], "act": action.model_dump(mode="json")}}

    def observed_coordination_fields(self, receipt: dict, action: ActResumeCheckpoint, execution: dict) -> dict:
        """Publish the original action after a configured post-tool hook settles."""
        if (not self._effect or self._effect["id"] != receipt["id"]
                or not self._coordination_outcome_known(receipt, execution)):
            return {}
        return self._observation_fields("pending_coordination_observation", receipt, action)

    @staticmethod
    def _coordination_outcome_known(receipt: dict, execution: dict) -> bool:
        return execution.get("success") is True or (
            bool(receipt.get("private_council")) and execution.get("error_code") == "council_delivery_withheld"
        )

    def observed_shell_fields(self, receipt: dict, approval) -> dict:
        """Publish continuation once a configured post-tool hook has settled."""
        effect = self._effect or {}
        if effect.get("id") != receipt["id"]:
            return {}
        if pending := self._shell_observation(effect, approval):
            return {"pending_shell_observation": pending}
        return {}

    @staticmethod
    def _file_observation_fields(effect: dict, approval: dict) -> dict:
        if not (effect.get("file_edit") or effect.get("patch_files") or effect.get("editor_handoff")):
            return {}
        observation = {"effect": effect["id"], "act": approval["act"]}
        if correction := approval.get("path_correction"):
            observation["corrected_path"] = correction["path"]
        return {FILE_OBSERVATION: observation}

    def observed_file_fields(self, receipt: dict, approval: dict) -> dict:
        effect = self._effect
        if (effect is not None and effect["id"] == receipt["id"]
                and (confirmed_grouped_patch(effect) or ((proof := effect.get("file_edit")) and _confirmed_edit(effect, proof)))):
            return self._file_observation_fields(effect, approval)
        return {}

    def _shell_observation(self, effect: dict, approval) -> dict | None:
        if (approval is not None and self.observe_shell_results and effect.get("reviewed_shell")
                and "exit_code" in effect.get("evidence", {})):
            return {"effect": effect["id"], "act": approval.model_dump(mode="json")}
        return None

    async def _observe_file_effect(self, receipt: dict) -> dict | None:
        proof = receipt.get("file_edit")
        if proof is None:
            return None
        if proof.get("publication"):
            try:
                observed = await asyncio.to_thread(self.file_publication(receipt).inspect)
            except (OSError, ValueError, sqlite3.Error) as exc:
                raise ValueError("Could not check the recorded single-file publication.") from exc
            if self.observe_file_edits and (error := PUBLICATION_OUTCOMES.get(observed)):
                return {**receipt, "state": "failed", "evidence": {error: True}}
            matched = observed == "confirmed"
        else:
            path = Path(self.workspace, proof["path"])
            matched = await asyncio.to_thread(matches_mutation_revision, path, proof["after"], size=proof["size"])
        if not matched:
            return None
        evidence = {"revision": proof["after"], "post_image_observed": True}
        if "failed_edits" in proof:
            evidence["failed_edits"] = proof["failed_edits"]
        return {**receipt, "state": "failed" if proof.get("failed_edits") else "succeeded", "evidence": evidence}

    async def initialize(self) -> None:
        await self._save(None)

    def _validate(self, receipt) -> None:
        if (not isinstance(receipt, dict) or receipt.get("version") != 1
                or not re.fullmatch(r"[0-9a-f]{32}", str(receipt.get("id", "")))
                or not re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("signature", "")))
                or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", str(receipt.get("tool", "")))
                or receipt.get("state") not in {"started", "unknown", "succeeded", "failed", "detached", "skipped"}):
            raise ValueError("Invalid Darwin effect checkpoint.")
        if (receipt.get("workspace"), receipt.get("session")) != (self.workspace, self.session_id):
            raise ValueError("Resume this Darwin effect checkpoint in its original workspace and session.")
        if "reviewed_shell" in receipt and (receipt["reviewed_shell"] is not True or receipt["tool"] != "run_command"):
            raise ValueError("Invalid Darwin shell review binding.")
        if "trace_call" in receipt and not valid_trace_call(receipt["trace_call"]):
            raise ValueError("Invalid Darwin effect capture coordinate.")
        if {"private_council", "council_arguments"} & receipt.keys():
            from wairu.plugins.council_consult import COUNCIL_CONSULT_TOOL
            from wairu.sessions.private_council import darwin_council_effect

            arguments = receipt.get("council_arguments")
            if (receipt["tool"] != COUNCIL_CONSULT_TOOL or not isinstance(arguments, dict)
                    or not getattr(self._manager, "opening", {}).get("private_council_scope")
                    or receipt.get("private_council") != darwin_council_effect(self._manager, receipt["id"], arguments)
                    or receipt["signature"] != contract_digest({"tool": receipt["tool"], "arguments": arguments})):
                raise ValueError("Invalid Darwin private Council binding.")
        if {"swarm", "swarm_arguments"} & receipt.keys():
            from wairu.sessions.swarm_parent import darwin_swarm_effect

            arguments, binding = receipt.get("swarm_arguments"), receipt.get("swarm")
            if (receipt["tool"] != "agent_swarm" or not isinstance(arguments, dict) or not isinstance(binding, dict)
                    or not getattr(self._manager, "opening", {}).get("swarm_scope")
                    or binding != darwin_swarm_effect(self._manager, receipt["id"], arguments, binding.get("reviewed_routes"))
                    or receipt["signature"] != contract_digest({"tool": receipt["tool"], "arguments": arguments})):
                raise ValueError("Invalid Darwin Swarm binding.")
        if "shell_command" in receipt and (not receipt.get("reviewed_shell")
                                            or not re.fullmatch(r"[0-9a-f]{64}", str(receipt["shell_command"]))):
            raise ValueError("Invalid Darwin shell command identity.")
        if "shell_feedback" in receipt:
            feedback = receipt["shell_feedback"]
            if (not receipt.get("reviewed_shell") or not isinstance(feedback, dict) or not feedback
                    or feedback.keys() - {"stdout", "stderr"}
                    or not all(isinstance(text, str) and len(text) <= self._shell_feedback_chars
                               for text in feedback.values())
                    or receipt["state"] not in ("succeeded", "failed")):
                raise ValueError("Invalid Darwin shell feedback.")
        evidence = receipt.get("evidence", {})
        if not isinstance(evidence, dict) or evidence.keys() - {
            "exit_code", "timed_out", "job_id", "revision", "post_image_observed", "failed_edits", "patch_states",
            "editor_outcome", *PUBLICATION_FAILURES,
        }:
            raise ValueError("Invalid Darwin effect evidence.")
        if (
            ("exit_code" in evidence and type(evidence["exit_code"]) is not int)
            or ("timed_out" in evidence and type(evidence["timed_out"]) is not bool)
            or ("job_id" in evidence and not re.fullmatch(r"[0-9a-f]{8,64}", str(evidence["job_id"])))
            or ("revision" in evidence and not _REVISION.fullmatch(str(evidence["revision"])))
        ):
            raise ValueError("Invalid Darwin effect evidence.")
        if "compiler_locations" in receipt and (
            not receipt.get("reviewed_shell") or receipt["state"] != "failed"
            or evidence.get("exit_code", 0) <= 0 or evidence.get("timed_out", False)
            or not valid_compiler_locations(receipt["compiler_locations"])
        ):
            raise ValueError("Invalid Darwin compiler diagnostic locations.")
        if "file_edit" in receipt:
            proof = receipt["file_edit"]
            if (not isinstance(proof, dict) or not {"path", "before", "after", "size"} <= proof.keys()
                    or proof.keys() - {"path", "before", "after", "size", "failed_edits", "publication"}
                    or ("publication" in proof and proof["publication"] is not True)
                    or receipt["tool"] not in MUTATING_FILE_TOOLS
                    or not _relative_file_path(proof["path"])
                    or type(proof["size"]) is not int or proof["size"] < 0
                    or not _REVISION.fullmatch(str(proof["after"]))
                    or (proof["before"] != "absent" and not _REVISION.fullmatch(str(proof["before"])))
                    or proof["before"] == proof["after"]
                    or (receipt["tool"] == "edit_file") != ("failed_edits" in proof)
                    or ("failed_edits" in proof and (type(proof["failed_edits"]) is not int or proof["failed_edits"] < 0))):
                raise ValueError("Invalid Darwin file edit proof.")
        if PUBLICATION_FAILURES.keys() & evidence.keys():
            if (len(evidence) != 1 or next(iter(evidence.values())) is not True or receipt["state"] != "failed"
                    or not (receipt.get("file_edit") or {}).get("publication")):
                raise ValueError("Invalid Darwin publication outcome.")
        if "patch_files" in receipt:
            patch = receipt["patch_files"]
            if (self.grouped_patch is None or receipt["tool"] != PATCH_FILES or not valid_patch_proof(patch)
                    or patch["token"] != receipt["id"]
                    or any(not Path(row["path"]).is_relative_to(self.workspace) or ".." in Path(row["path"]).parts
                           for row in patch["files"])):
                raise ValueError("Invalid Darwin grouped patch proof.")
            if receipt["state"] in {"succeeded", "failed"}:
                if not confirmed_grouped_patch(receipt):
                    raise ValueError("Invalid Darwin grouped patch observations.")
            elif "patch_states" in evidence:
                raise ValueError("Unexpected unsettled Darwin grouped patch observations.")
        elif "patch_states" in evidence:
            raise ValueError("Darwin grouped patch observations require an approved patch.")
        if "editor_handoff" in receipt:
            if self.editor_handoff is None or {"file_edit", "patch_files"} & receipt.keys():
                raise ValueError("Invalid Darwin editor handoff authority.")
            offer = receipt["editor_handoff"]
            self.editor_handoff.validate(receipt["tool"], offer)
            if receipt["signature"] != contract_digest({"tool": receipt["tool"], "arguments": offer["arguments"]}):
                raise ValueError("The editor handoff arguments differ from the dispatch receipt.")
            if receipt["state"] in {"succeeded", "failed"}:
                outcome = evidence.get("editor_outcome")
                if not isinstance(outcome, str) or outcome not in HANDOFF_OUTCOMES:
                    raise ValueError("The Darwin editor handoff has no recorded acknowledgment outcome.")
                execution = self.editor_handoff.execution(receipt["tool"], offer, outcome)
                if (receipt["state"] == "succeeded") != tool_outcome_ok(receipt["tool"], execution):
                    raise ValueError("The Darwin editor handoff outcome differs from its saved result.")
            elif "editor_outcome" in evidence:
                raise ValueError("Unexpected outcome on an unsettled Darwin editor handoff.")
        elif "editor_outcome" in evidence:
            raise ValueError("A Darwin editor outcome must belong to a recorded handoff.")
        if {"post_image_observed", "failed_edits"} & evidence.keys():
            proof = receipt.get("file_edit")
            if (evidence.get("post_image_observed") is not True or proof is None
                    or proof["after"] != evidence.get("revision")
                    or proof.get("failed_edits") != evidence.get("failed_edits")):
                raise ValueError("Invalid Darwin post-image observation.")

    @staticmethod
    def review_message(receipt: dict, *, turn_id: str | None = None) -> str:
        if effect := receipt.get("private_council"):
            if effect.get("headless"):
                return (f"Private Council {effect['child']} has no confirmed delivery. "
                        f"Run `wairu council resume {effect['child']} --parent-turn {effect['turn']}`, "
                        f"then `wairu --resume-turn {effect['turn']}`.")
            return (f"Darwin private Council {effect['child']} has no authorized sealed result. "
                    f"Inspect it with /council show {effect['child']} or resume it before /resume-turn.")
        if effect := receipt.get("swarm"):
            return (f"Darwin Swarm {effect['batch']} has no sealed result. Inspect the batch, "
                    f"then use /swarm recover {effect['batch']} before /resume-turn.")
        target = "the workspace"
        proof = receipt.get("file_edit")
        if isinstance(proof, dict) and _relative_file_path(proof.get("path")):
            target = json.dumps(proof["path"])
        issue = f"Darwin invocation {receipt['id']} ({receipt['tool']}) has an unknown outcome. Inspect {target}."
        if turn_id:
            return f"{issue} Use wairu turn show {turn_id} --events to inspect the saved invocation."
        return f"{issue} To skip it, use --resume --skip-unknown-effect {receipt['id']}."

    def file_pre_image_observed(self, name: str, arguments: dict) -> bool:
        signature = contract_digest({"tool": name, "arguments": arguments})
        return self._recovered.get(signature, {}).get("evidence", {}).get(PRE_IMAGE_OBSERVED) is True

    def check(self, name: str, arguments: dict, *, reviewed_file_reproposal: bool = False) -> bool | None:
        signature = contract_digest({"tool": name, "arguments": arguments})
        same = self._recovered.get(signature)
        if self._recovered and name == "run_command" and isinstance(command := arguments.get("command"), str):
            command_id = contract_digest({"command": command})
            effects = [*self._recovered.values(), *self._history.values()]
            if self._effect is not None:
                effects.append(self._effect)
            for effect in reversed(effects):
                if (proof := effect.get("file_edit")) and _confirmed_edit(effect, proof):
                    if same is not None and same.get("shell_command") == command_id:
                        return
                    break
                if (effect.get("shell_command") == command_id
                        and effect["id"] == self._recovered.get(effect["signature"], {}).get("id")):
                    if effect["state"] == "skipped":
                        raise PermissionError("This shell command was settled during recovery. Use the saved observation.")
                    detail = "This exact shell command already ran under the recovered turn. Use its saved exit and diagnostic evidence."
                    if reads := self._compiler_reads(effect):
                        detail += " " + self._compiler_guidance(reads)
                    raise PermissionError(detail)
        if same is not None:
            if reviewed_file_reproposal and same.get("evidence", {}).get(PRE_IMAGE_OBSERVED):
                return True
            raise PermissionError("This exact invocation was covered by Darwin recovery.")

    def ensure_resolved(self) -> None:
        from wairu.sessions.darwin_stream import DarwinStop

        if self._effect is not None and self._effect["state"] in ("started", "unknown"):
            raise DarwinStop("effect_outcome_unknown", self.review_message(self._effect, turn_id=self.turn_id))

    def editor_idempotent_activity(self, name):
        opening = getattr(self._manager, "opening", {})
        if opening.get("editor_buffer_guard") is not True:
            return None
        if opening.get("darwin_questions"):
            from wairu.sessions.user_questions import question_event_prefix

            if question_event_prefix(name) is not None:
                return None  # The question has its own stable tool activity and receipt.
        identity = uuid.uuid4().hex

        async def save(state):
            try:
                await self._manager.checkpoint(session_id=self.session_id, extra={
                    EDITOR_IDEMPOTENT_TOOL: {"call": identity, "tool": name, "state": state},
                })
            except (OSError, ValueError, sqlite3.Error) as exc:
                _LOG.debug("Could not record Darwin idempotent tool activity (%s)", type(exc).__name__)

        return save

    async def run_tool_hook(
        self, phase: str, tool: str, action, *args, settlement=None, started_fields=None, settled_fields=None,
    ):
        """Commit before a configured hook can start its own effects."""
        from wairu.sessions.darwin_stream import DarwinStop

        async def save(pending: dict | None, fields=None):
            try:
                await self._manager.checkpoint(
                    session_id=self.session_id, extra={"pending_tool_hook": pending, **(fields or {})},
                )
            except Exception as exc:
                raise DarwinStop("effect_checkpoint_failed", "Could not save the Darwin tool hook boundary.") from exc

        await save({"phase": phase, "tool": tool}, started_fields)
        result = await action(*args)
        fields = dict(settled_fields or {})
        if settlement is not None and result is not None:
            fields.update(settlement(result))
        await save(None, fields)
        return result

    def swarm_batch_limit_reached(self):
        from wairu.sessions.swarm_parent import SWARM_BATCH_LIMIT

        scope = getattr(self._manager, "opening", {}).get("swarm_scope") or {}
        if scope.get(SWARM_BATCH_LIMIT):
            usage = self._manager.swarm_batch_usage()
            return usage["started"] >= usage["limit"]
        return False

    async def begin(
        self, name: str, arguments: dict, review: MutationPreview | None = None, *, closes_approval: bool = False,
        reviewed_shell: bool = False, trace_call: dict | None = None, council_scope: dict | None = None,
        swarm_scope: dict | None = None, swarm_routes: str | None = None,
        file_approval: dict | None = None, patch_files: list[dict] | None = None, editor_offer: dict | None = None,
        coordination_action: ActResumeCheckpoint | None = None,
        coordination_snapshot: dict | None = None, coordination_post_hook: str | None = None,
        file_post_hook: tuple[str, str] | None = None, closes_file_decision: bool = False,
    ) -> dict:
        self.ensure_resolved()
        receipt = {
            "version": 1, "id": uuid.uuid4().hex, "workspace": self.workspace, "session": self.session_id,
            "tool": name, "signature": contract_digest({"tool": name, "arguments": arguments}), "state": "started",
        }
        if trace_call is not None:
            receipt["trace_call"] = trace_call
        if council_scope is not None:
            from wairu.sessions.darwin_stream import DarwinStop
            from wairu.sessions.private_council import darwin_council_effect

            if getattr(self._manager, "opening", {}).get("private_council_scope") != council_scope:
                raise DarwinStop("approval_changed", "The private Council grant changed since the Darwin turn opened.")
            receipt["council_arguments"] = arguments
            receipt["private_council"] = darwin_council_effect(self._manager, receipt["id"], arguments)
        if swarm_scope is not None:
            from wairu.sessions.darwin_stream import DarwinStop
            from wairu.sessions.swarm_parent import SWARM_BATCH_LIMIT_MESSAGE, darwin_swarm_effect
            from wairu.sessions.tool_outcomes import SWARM_BATCH_LIMIT_CODE

            if getattr(self._manager, "opening", {}).get("swarm_scope") != swarm_scope:
                raise DarwinStop("approval_changed", "The Swarm grant changed since the Darwin turn opened.")
            if self.swarm_batch_limit_reached():
                raise DarwinStop(SWARM_BATCH_LIMIT_CODE, SWARM_BATCH_LIMIT_MESSAGE)
            receipt["swarm_arguments"] = arguments
            receipt["swarm"] = darwin_swarm_effect(self._manager, receipt["id"], arguments, swarm_routes)
        if reviewed_shell:
            receipt["reviewed_shell"] = True
            receipt["shell_command"] = contract_digest({"command": arguments["command"]})
        if patch_files is not None:
            receipt["patch_files"] = patch_execution_proof(receipt["id"], patch_files)
        if editor_offer is not None:
            if not closes_approval or (file_approval or {}).get("decision") != "approved":
                raise ValueError("An editor handoff must settle its approved proposal at dispatch.")
            receipt["editor_handoff"] = editor_offer
            self._verify_editor_action(receipt, self._file_observation_fields(receipt, file_approval)[FILE_OBSERVATION])
        if proof := approved_file_image(self.workspace, review):
            if self.turn_id and file_approval is not None and not self._manager.opening.get("editor_buffer_guard"):
                proof["publication"] = True
            receipt["file_edit"] = proof
        self._validate(receipt)
        history = self._history.copy()
        if previous := self._effect:
            # Archive the last settled effect in the same atomic checkpoint
            # that authorizes the next invocation. Live repeats still work.
            history.pop(previous["signature"], None)
            history[previous["signature"]] = previous
        fields = self._file_observation_fields(receipt, file_approval) if file_approval is not None else {}
        if fields and file_post_hook is not None:
            risk, scope = file_post_hook
            fields = {FILE_EFFECT_HOOK: {"effect": receipt["id"], "risk": risk, "scope": scope, "observation": fields}}
        if closes_file_decision:
            fields["pending_native_decision"] = None
        if coordination_action is not None:
            fields.update(self._observation_fields("pending_coordination_observation", receipt, coordination_action))
            if coordination_snapshot is not None:
                fields["state"] = coordination_snapshot
            if coordination_post_hook is not None:
                fields["pending_coordination_post_hook"] = {"effect": receipt["id"], "risk": coordination_post_hook}
        await self._save(receipt, history=history, closes_approval=closes_approval, fields=fields)
        return receipt

    async def commit_grouped_patch(self, receipt: dict, plan):
        return await self.grouped_patch.commit(
            plan, receipt["patch_files"]["token"], self._manager.writer.journal, darwin_turn=self.turn_id,
        )

    def file_publication(self, receipt):
        proof = receipt.get("file_edit") or {}
        if proof.get("publication"):
            return FilePublication(self._manager.writer.journal, self.workspace, self.turn_id, receipt["id"], proof)
        return None

    def file_undo_capture(self, receipt, preview):
        from wairu.sessions.patch_undo import record_single_edit, reviewed_file_undo_bytes

        if (not self.turn_id or self._manager.opening.get("editor_buffer_guard")
                or not (image := receipt.get("file_edit")) or preview.image_bytes is None
                or self._safe_hook_evidence is None):
            return None
        limit = reviewed_file_undo_bytes(self._manager.opening["darwin_config"], default=0)
        if not 0 < preview.image_bytes <= limit:
            return None
        workspace = Path(self.workspace)
        proof = {**image, "path": str(workspace / image["path"]), "undo_token": receipt["id"]}

        def capture(staged):
            # Check both complete images. A limited diff can omit a credential elsewhere in the file.
            before = staged.before.decode("utf-8") if staged.before is not None else ""
            after = staged.after.decode("utf-8")
            if self._safe_hook_evidence(proof["path"], before, after):
                record_single_edit(self._manager.writer.journal, workspace, receipt["tool"], proof, staged,
                                   darwin_turn=self.turn_id)

        return capture

    def _verify_editor_action(self, receipt, binding):
        from llmcore.agents.cognitive.models import ActResumeCheckpoint

        if not binding or binding["effect"] != receipt["id"]:
            raise ValueError("The editor handoff is missing its recorded Darwin action.")
        action = ActResumeCheckpoint.model_validate(binding["act"])
        offer = receipt["editor_handoff"]
        arguments = action.action.arguments
        if path := binding.get("corrected_path"):
            arguments = {**arguments, "path": path}
        if (action.session_id, action.iteration, action.action.name, arguments) != (
            self.session_id, offer["step"], receipt["tool"], offer["arguments"],
        ):
            raise ValueError("The editor handoff action changed before replay.")

    async def _confirm_editor_handoff(self, receipt):
        name, offer = receipt["tool"], receipt["editor_handoff"]
        outcome = await self.editor_handoff.confirm(name, offer)
        result = self.editor_handoff.execution(name, offer, outcome)
        state = "succeeded" if tool_outcome_ok(name, result) else "failed"
        return {**receipt, "state": state, "evidence": {"editor_outcome": outcome}}, result

    async def acknowledge_editor_handoff(self, receipt):
        settled, result = await self._confirm_editor_handoff(receipt)
        await self._save(settled)
        return result

    def compiler_prefix_capture(self) -> CompilerDiagnosticPrefix | None:
        if self._compiler_resolver is not None and self._safe_shell_text is not None and self._diagnostic_prefix_bytes:
            return CompilerDiagnosticPrefix(self._diagnostic_prefix_bytes)
        return None

    async def observe_shell_exit(
        self, receipt: dict, payload: dict, *, approval=None, command=None, compiler_prefix=None, post_hook=None,
    ) -> None:
        execution = {"success": True, "result": payload}
        if shell_exit_details(receipt["tool"], execution):
            await self.settle(
                receipt, execution, **({"shell_approval": approval} if approval is not None else {}),
                **({"shell_command": command} if command is not None else {}),
                **({"compiler_prefix": compiler_prefix} if compiler_prefix is not None else {}),
                **({"post_hook": post_hook} if post_hook is not None else {}),
            )

    async def settle(self, receipt: dict, execution: dict, *, shell_approval=None, shell_command=None,
                     compiler_prefix: CompilerDiagnosticPrefix | None = None,
                     file_approval=None, post_hook: tuple[str, str] | None = None) -> None:
        from wairu.sessions.darwin_stream import DarwinStop

        shell = shell_result_summary(receipt["tool"], execution)
        payload = execution.get("result")
        evidence = {key: shell[key] for key in ("exit_code", "timed_out") if key in shell}
        if isinstance(job_id := shell.get("job_id"), str) and re.fullmatch(r"[0-9a-f]{8,64}", job_id):
            evidence["job_id"] = job_id
        if isinstance(payload, dict) and _REVISION.fullmatch(str(payload.get("revision", ""))):
            evidence["revision"] = payload["revision"]
        if patch := receipt.get("patch_files"):
            states = patch_file_states(patch, payload)
            state = "unknown"
            if states is not None:
                evidence["patch_states"] = states
                state = "succeeded" if all(image == "after" for image in states) else "failed"
        elif shell.get("state") == "detached":
            state = "detached"
        elif tool_outcome_ok(receipt["tool"], execution):
            state = "succeeded"
        elif ("exit_code" in shell or shell.get("state") == "blocked"
              or (receipt.get("swarm") and self._coordination_outcome_known(receipt, execution))
              or ((proof := receipt.get("file_edit")) and proof.get("failed_edits")
                  and evidence.get("revision") == proof["after"] and execution.get("success") is True
                  and payload.get("failed") == proof["failed_edits"])
              or execution.get("error_code") in {"invalid_args", "council_delivery_withheld", "swarm_not_admitted"}):
            state = "failed"
        else:
            state = "unknown"
        settled = {**receipt, "state": state, "evidence": evidence}
        if (receipt.get("reviewed_shell") and self._safe_shell_text is not None
                and "exit_code" in shell and isinstance(payload, dict)):
            limit = self._shell_feedback_chars
            feedback = {name: text[-limit:] for name in ("stdout", "stderr")
                        if limit and isinstance(text := payload.get(name), str) and text and self._safe_shell_text(text)}
            if feedback:
                settled["shell_feedback"] = feedback
            if (previous := self._effect) and previous.get("id") == receipt["id"] and previous.get("compiler_locations"):
                settled["compiler_locations"] = previous["compiler_locations"]
            elif (shell_command is not None and self._compiler_resolver is not None
                  and shell["exit_code"] > 0 and not shell["timed_out"]):
                prefixes = {name: text for name, text in compiler_prefix.take().items()
                            if self._safe_shell_text(text)} if compiler_prefix is not None else {}
                locations = await asyncio.to_thread(
                    compiler_error_locations, shell_command,
                    {"returncode": shell["exit_code"], "timed_out": shell["timed_out"], **feedback},
                    self.workspace, [self.workspace],
                    retained_prefixes=prefixes, relative_with_source_echo=True, resolve=self._compiler_resolver,
                )
                if locations:
                    settled["compiler_locations"] = locations
        if self._effect != settled:
            fields = {}
            dispatched_hook = getattr(self._manager, "extra", {}).get(FILE_EFFECT_HOOK) or {}
            if state != "unknown" and dispatched_hook.get("effect") == receipt["id"]:
                fields[FILE_EFFECT_HOOK] = None
            shell_observation = self._shell_observation(settled, shell_approval)
            if post_hook is not None:
                observation = {}
                if shell_observation is not None:
                    observation["pending_shell_observation"] = shell_observation
                elif file_approval is not None and (confirmed_grouped_patch(settled)
                        or ((image := settled.get("file_edit")) and _confirmed_edit(settled, image))):
                    observation = self._file_observation_fields(settled, file_approval)
                if observation:
                    fields.update(self._due_local_hook(settled, execution, observation, post_hook))
                shell_observation = None
            clear_coordination = (
                (receipt.get("private_council") or receipt.get("swarm"))
                and state == "failed"
                and not self._coordination_outcome_known(receipt, execution)
                and getattr(self._manager, "extra", {}).get("pending_coordination_observation")
            )
            if clear_coordination:
                fields.update(pending_coordination_observation=None, pending_coordination_post_hook=None)
            if (state != "unknown" and (proof := settled.get("file_edit")) and not _confirmed_edit(settled, proof)
                    and (getattr(self._manager, "extra", {}).get(FILE_OBSERVATION) or {}).get("effect") == receipt["id"]):
                fields[FILE_OBSERVATION] = None
            await self._save(
                settled, pending_observation=shell_observation,
                fields=fields,
            )
        if state == "unknown":
            raise DarwinStop("effect_outcome_unknown", self.review_message(settled, turn_id=self.turn_id))

    async def _save(
        self, receipt: dict | None, *, history: dict[str, dict] | None = None, closes_approval: bool = False,
        pending_observation=None, fields: dict | None = None,
    ) -> None:
        from wairu.sessions.darwin_stream import DarwinStop

        history = self._history if history is None else history
        try:
            await self._manager.checkpoint(
                session_id=self.session_id, extra={
                    "execution_engine": "darwin", "darwin_effect": receipt,
                    "darwin_effect_history": list(history.values()),
                    "darwin_recovered_effects": list(self._recovered.values()),
                    **({"pending_approval": None} if closes_approval else {}),
                    **({"pending_shell_observation": pending_observation} if pending_observation is not None else {}),
                    **(fields or {}),
                },
            )
        except Exception as exc:
            raise DarwinStop("effect_checkpoint_failed", "Could not save the Darwin effect checkpoint.") from exc
        self._effect = receipt
        self._history = history


def approved_file_image(workspace: str, preview: MutationPreview | None) -> dict | None:
    if preview is None or preview.proposed_text is None or preview.revision == preview.proposed_revision:
        return None
    path = Path(preview.path)
    relative = str(path.relative_to(workspace)) if path.is_relative_to(workspace) else None
    if not _relative_file_path(relative):
        return None
    proof = {"path": relative, "before": preview.revision, "after": preview.proposed_revision,
             "size": len(preview.proposed_text.encode("utf-8"))}
    if preview.failed_edits is not None:
        proof["failed_edits"] = preview.failed_edits
    return proof


def _relative_file_path(value: Any) -> bool:
    if not isinstance(value, str) or not value.isprintable():
        return False
    path = Path(value)
    return not path.is_absolute() and bool(path.parts) and ".." not in path.parts and str(path) == value


def _confirmed_edit(receipt: dict, proof: dict) -> bool:
    return (receipt["state"] in {"succeeded", "failed"}
            and receipt.get("evidence", {}).get("revision") == proof["after"])
