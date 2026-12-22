"""Join one private Council memo to its recorded parent invocation."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic

from wairu.plugins.council_consult import (
    CouncilConsultAdmission,
    LocalCouncilConsult,
    _consultation_result,
    _parse_arguments,
)
from wairu.sessions.council_consultation import (
    SOURCE_COVERAGE_PROJECTION,
    SOURCE_COVERAGE_PROJECTIONS,
    require_consultation_packet,
)
from wairu.sessions.council_research import RESEARCH_SELECTOR, research_receipt
from wairu.sessions.journal import JournalWriter, contract_digest

DARWIN_COUNCIL_EFFECT = "wairu.private-council.darwin.v1"
COUNCIL_DELIVERY_WITHHELD_MESSAGE = "The private Council closed before delivery."


class CouncilDeliveryRevoked(ValueError):
    """The live grant closed before the parent delivery was authorized."""


def private_council_limits(config, preset):
    from wairu.config import load_default_config

    limits = {**load_default_config()["wairu"]["coordination"], **config}
    projection = limits.setdefault("council_tool_source_projection", SOURCE_COVERAGE_PROJECTION)
    if projection not in SOURCE_COVERAGE_PROJECTIONS:
        raise ValueError("Invalid private Council source projection")
    for key in ("council_tool_retain_verified_findings", "council_tool_record_prior_findings"):
        if type(limits.setdefault(key, True)) is not bool:
            raise ValueError(f"{key} must be a boolean")
    for key in ("council_tool_calls", "council_tool_ttl_seconds", "council_tool_requests_per_call", "council_tool_seat_seconds"):
        if type(limits[key]) is not int or limits[key] < 1:
            raise ValueError("Private Council limits must be positive integers.")
    mode = limits["council_tool_mode"]
    if mode not in ("decision", "consultation"):
        raise ValueError("Set [wairu.coordination] council_tool_mode to decision or consultation")
    if mode == "consultation" and (
        preset.get("facilitator") or preset.get("quorum") or preset.get("knowledge") == "latest"
    ):
        raise ValueError("Consultation uses independent or previous-round findings with no facilitator or quorum")
    if preset.get("seat_memory") and mode != "consultation":
        raise ValueError("A preset with owner-taught memory requires private Council consultation mode.")
    citations = limits["council_tool_citations"]
    reads = limits["council_tool_read_receipts"]
    workspace_reads = limits["council_tool_source_workspace"]
    archive_reads = limits["council_tool_source_archive"]
    search_receipts = limits["council_tool_search_receipts"]
    research_receipts = limits["council_tool_research_receipts"]
    dialogue_receipts = limits["council_tool_dialogue_receipts"]
    file_receipts = limits["council_tool_file_receipts"]
    draft_receipts = limits["council_tool_draft_receipts"]
    draft_paths = limits["council_tool_draft_paths"]
    repair_only = limits["council_tool_draft_repair_only"]
    source_grants = citations or reads or search_receipts or research_receipts or dialogue_receipts or file_receipts or draft_receipts
    require_source_citations = limits["council_tool_require_source_citations"]
    if type(require_source_citations) is not bool:
        raise ValueError("council_tool_require_source_citations must be a boolean")
    if require_source_citations and not source_grants:
        raise ValueError("Required finding citations need private Council source grants.")
    prompt_finding_words = limits["council_tool_prompt_finding_words"]
    if type(prompt_finding_words) is not int or prompt_finding_words < 0:
        raise ValueError("council_tool_prompt_finding_words must be a nonnegative integer")
    if type(limits["council_tool_repair_finding_brace"]) is not bool:
        raise ValueError("council_tool_repair_finding_brace must be a boolean")
    ref = limits["council_tool_source_ref"]
    source_bytes = limits["council_tool_source_bytes"]
    if (any(not isinstance(items, list) or any(not isinstance(item, str) or not item.isprintable() for item in items)
                 for items in (citations, reads, search_receipts, research_receipts, dialogue_receipts, file_receipts,
                               draft_receipts, draft_paths))
            or type(workspace_reads) is not bool
            or type(archive_reads) is not bool
            or type(repair_only) is not bool
            or not isinstance(ref, str) or not ref.strip() or not ref.isprintable()
            or type(source_bytes) is not int or not 0 < source_bytes <= 65_536):
        raise ValueError("Invalid private Council source configuration")
    if any(research_receipt(spec) for spec in search_receipts) or not all(
        research_receipt(spec) for spec in research_receipts
    ):
        raise ValueError(f"Use council_tool_research_receipts with {RESEARCH_SELECTOR} for archived web evidence.")
    if source_grants and mode != "consultation":
        raise ValueError("Private Council source grants require consultation mode.")
    if workspace_reads and (not reads or citations or draft_receipts or ref != "HEAD"):
        raise ValueError("Use council_tool_source_workspace with worker reads and no committed sources.")
    if archive_reads and (not reads or workspace_reads or citations or search_receipts or research_receipts
                          or draft_receipts or ref != "HEAD"):
        raise ValueError("Use --source-archive with --cite-read for an archived worker-read grant.")
    if search_receipts and (citations or ref != "HEAD" or (reads and not workspace_reads)):
        raise ValueError("Choose either committed Council source ranges or workspace search receipts.")
    if (dialogue_receipts or file_receipts) and ref != "HEAD" and not (citations or reads):
        raise ValueError("Use --source-ref with committed file passages.")
    if draft_receipts and (reads or search_receipts or research_receipts or ref != "HEAD"):
        raise ValueError("Use --cite for file passages at the verified draft revision with --cite-draft.")
    if (draft_paths or repair_only) and not draft_receipts:
        raise ValueError("Private Council draft paths and repair scope require an exact draft receipt grant.")
    parent_evidence_bytes = limits["council_tool_parent_evidence_bytes"]
    parent_evidence_lines = limits["council_tool_parent_evidence_context_lines"]
    if (type(parent_evidence_bytes) is not int or not 0 <= parent_evidence_bytes <= source_bytes
            or type(parent_evidence_lines) is not int or parent_evidence_lines < 0):
        raise ValueError("Parent evidence needs a byte allowance within the source limit and a nonnegative context line count.")
    if parent_evidence_bytes and (not source_grants or preset.get("seat_memory")):
        raise ValueError("Parent evidence needs source grants and findings authorized for the parent.")
    allowed = limits["council_tool_requests_per_call"]
    if preset["max_model_calls"] > allowed:
        raise ValueError(f"The selected Council can make up to {preset['max_model_calls']} requests. "
                         f"This grant allows {allowed} per call.")
    return limits


async def freeze_private_council_sources(limits, seats, config, *, conversation=None, client=None, allow_file_read=None):
    import asyncio
    from functools import partial
    from pathlib import Path

    from wairu.sessions.council_sources import _seal_packet, freeze_evidence, scan_evidence_in_thread
    from wairu.sessions.council_dialogue import combine_dialogue_sources, freeze_dialogue_sources
    from wairu.sessions.council_swarm_draft import (
        combine_foreground_draft_passages,
        freeze_foreground_draft,
    )
    from wairu.sessions.council_worker_archive import freeze_worker_archive
    from wairu.sessions.journal import default_journal
    from wairu.sessions.saved_commands import approval_evidence_allowed
    from wairu.sessions.session_redaction import redact_known_secrets

    citations = limits["council_tool_citations"]
    reads = limits["council_tool_read_receipts"]
    receipts = [*limits["council_tool_search_receipts"], *limits["council_tool_research_receipts"]]
    dialogue = limits["council_tool_dialogue_receipts"]
    file_receipts = limits["council_tool_file_receipts"]
    drafts = limits["council_tool_draft_receipts"]
    if not (citations or reads or receipts or dialogue or file_receipts or drafts):
        return None
    names = [seat.name for seat in seats]
    dialogue_packet = None
    if dialogue or file_receipts:
        if not conversation:
            raise ValueError("Choose the private Council evidence grant inside its recorded conversation.")
        dialogue_packet = await asyncio.to_thread(
            freeze_dialogue_sources, default_journal(), str(Path.cwd().resolve()), conversation, dialogue,
            names, limits["council_tool_source_bytes"], client=client, file_specs=file_receipts, allow_file_read=allow_file_read,
        )
    packet = None
    if drafts:
        packet = await asyncio.to_thread(
            freeze_foreground_draft, drafts, names, conversation, repair_only=limits["council_tool_draft_repair_only"],
            paths=limits["council_tool_draft_paths"], max_bytes=limits["council_tool_source_bytes"],
        )
        if citations:
            files = await scan_evidence_in_thread(
                freeze_evidence, citations, None, None, names, packet["commit"],
                config_path=config, include_line_ranges=True,
            )
            packet = combine_foreground_draft_passages(packet, files)
    elif limits["council_tool_source_archive"]:
        packet = await asyncio.to_thread(
            freeze_worker_archive, default_journal(), str(Path.cwd().resolve()), conversation, reads, names,
            check_batch=partial(_check_worker_read_batch, conversation),
        )
    elif citations or reads or receipts:
        ref = limits["council_tool_source_ref"]
        packet = await scan_evidence_in_thread(
            freeze_evidence, citations, reads, None, names,
            ref if citations or (reads and ref != "HEAD") else None, config_path=config,
            workspace=limits["council_tool_source_workspace"], check_read_batch=partial(_check_worker_read_batch, conversation),
            cite_receipt=receipts, include_line_ranges=True, research_conversation=conversation,
        )
        if reads:
            scope = contract_digest({"conversation": conversation}) if conversation else None
            for by_entry in packet["worker_reads"].values():
                for records in by_entry.values():
                    for record in records:
                        record["private_conversation_sha256"] = scope
            packet = _seal_packet({key: value for key, value in packet.items() if key != "sha256"})
    if dialogue_packet is not None:
        packet = combine_dialogue_sources(packet, dialogue_packet) if packet is not None else dialogue_packet
    require_consultation_packet(
        packet, packet["sha256"], (seat.name for seat in seats),
        require_source_citations=limits["council_tool_require_source_citations"], conversation=conversation,
    )
    serialized = json.dumps(packet, ensure_ascii=False)
    if len(serialized.encode()) > limits["council_tool_source_bytes"]:
        raise ValueError("The private Council source packet exceeds its configured byte allowance.")
    if redact_known_secrets(serialized) != serialized or any(
        redact_known_secrets(entry["text"]) != entry["text"] for entry in packet["entries"].values()
    ):
        raise ValueError("A selected private Council source contains a recognized credential.")
    if limits["council_tool_source_archive"] and not approval_evidence_allowed(
        client, serialized, *(entry["text"] for entry in packet["entries"].values()),
    ):
        raise ValueError("A selected archived worker read contains a configured credential.")
    return packet


def _check_worker_read_batch(conversation, batch):
    from pathlib import Path

    from wairu.sessions.journal import default_journal
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.swarm_parent import require_foreground_swarm
    from wairu.sessions.swarm_submissions import operator_manifest, operator_parent
    from wairu.sessions.swarm_timeline import swarm_reader

    journal, workspace = default_journal(), str(Path.cwd().resolve())
    with journal.transaction() as db:
        owner = swarm_reader(journal, db, workspace, batch)
        opening = next(journal.replay_in(db, workspace, "swarm", batch, through=1), None)
        if opening is None or opening["kind"] != "batch.opened":
            raise ValueError("The selected read has no recorded Swarm opening.")
        if conversation and owner.parent != operator_parent(workspace):
            require_foreground_swarm(db, owner, opening["body"], conversation)
            return
        if owner.parent != operator_parent(workspace) or not opening["body"].get("operator_submission"):
            raise ValueError("Choose a read from an operator Swarm in this workspace.")
    if conversation:
        manifest = operator_manifest(journal, workspace, batch)
        marker = manifest["operator_submission"] if manifest else None
        jobs = ProcessJobs(journal, workspace, conversation)
        if not marker or marker["version"] == 2 or not jobs.owns_swarm_review(batch, marker["sha256"]):
            raise ValueError("Select a background Swarm owned by this conversation.")


def private_council_source(session_id, budget, preset, roster, limits, consult, generation, *, automatic=False, source_packet=None):
    retain_findings = bool(source_packet and limits["council_tool_retain_verified_findings"])
    require_citations = limits["council_tool_require_source_citations"]
    admission = CouncilConsultAdmission(
        session_id=session_id, preset_sha256=preset["sha256"], roster_sha256=roster["sha256"], budget_id=budget,
        max_calls=limits["council_tool_calls"], expires_at=monotonic() + limits["council_tool_ttl_seconds"], automatic=automatic,
        question_chars=limits["council_tool_question_chars"], max_options=limits["council_tool_max_options"],
        option_chars=limits["council_tool_option_chars"], max_findings=limits["council_tool_max_findings"],
        finding_chars=limits["council_tool_finding_chars"],
        mode=limits["council_tool_mode"],
        owner_memory=bool(preset.get("seat_memory")),
        source_sha256=source_packet["sha256"] if source_packet else None,
        source_projection=limits["council_tool_source_projection"] if source_packet and not preset.get("seat_memory") else None,
        retain_verified_findings=retain_findings,
        record_prior_findings=retain_findings and limits["council_tool_record_prior_findings"],
        require_source_citations=require_citations,
        prompt_finding_words=limits["council_tool_prompt_finding_words"] if require_citations else 0,
        repair_finding_brace=(limits["council_tool_repair_finding_brace"] if limits["council_tool_mode"] == "consultation" else None),
        parent_evidence_bytes=limits["council_tool_parent_evidence_bytes"],
        parent_evidence_context_lines=limits["council_tool_parent_evidence_context_lines"],
    )
    launch = {"preset": preset, "seat_seconds": limits["council_tool_seat_seconds"], "generation_policy": generation}
    if preset.get("roles"):
        launch["voter_prompt"] = {"base": roster["ballot_instructions"], "roles": roster["voter_roles"]}
        _validate_voter_prompt(launch["voter_prompt"], preset["roles"])
    if source_packet is not None:
        launch["source_packet"] = source_packet
    return LocalCouncilConsult(session_id=session_id, admission=admission, consult=consult,
                               recorded_consult=consult, recorded_launch=launch)


def _validate_voter_prompt(prompt, selectors):
    from wairu.sessions.coordination_roles import PINNED_ROLE_REFERENCE, recorded_role_selector

    if (not isinstance(prompt, dict) or prompt.keys() != {"base", "roles"}
            or not isinstance(prompt["base"], str) or not prompt["base"]
            or not isinstance(selectors, dict) or not selectors
            or not isinstance(prompt["roles"], dict) or prompt["roles"].keys() != selectors.keys()):
        raise ValueError("Invalid recorded private Council voting instructions")
    for name, role in prompt["roles"].items():
        if (not isinstance(role, dict) or not isinstance(role.get("instructions"), str)
                or not isinstance(role.get("id"), str) or not isinstance(role.get("sha256"), str)
                or not isinstance(selectors[name], str)):
            raise ValueError("Invalid recorded private Council voting role")
        reference = recorded_role_selector(role)
        selector = selectors[name]
        rendered = prompt["base"] + "\n\n" + role["instructions"]
        if (not PINNED_ROLE_REFERENCE.fullmatch(reference)
                or selector not in {reference, reference.partition("@")[0]}
                or hashlib.sha256(rendered.encode()).hexdigest() != role.get("system_sha256")):
            raise ValueError("The recorded private Council voting instructions differ from their role")


def _require_voter_opening(scope, opening):
    prompt = (scope.get("launch") or {}).get("voter_prompt")
    if prompt is not None and (opening is None or opening.get("voter_system") != prompt["base"]
                               or contract_digest(opening.get("voter_roles")) != contract_digest(prompt["roles"])):
        raise ValueError("The private Council voting instructions differ from its parent grant")


@dataclass(frozen=True)
class PrivateCouncilCall:
    effect: dict
    authorize: Callable[[], bool] | None = None
    resumed_from: int | None = None
    resumed_parent_at: int | None = None

    def __post_init__(self):
        if sum(value is not None for value in (self.authorize, self.resumed_from, self.resumed_parent_at)) != 1:
            raise ValueError("A private Council requires either a live grant or an owner resume cursor")

    def require_current(self, db, workspace):
        require_parent_effect(db, workspace, self.effect)
        if not parent_accepts_delivery(db, workspace, self.effect) or (
            self.authorize is not None and not self.authorize()
        ):
            raise CouncilDeliveryRevoked("The private Council admission closed")

    def with_owner_resume(self, body):
        if self.resumed_from is not None:
            return {**body, "private_resumed_from": self.resumed_from}
        if self.resumed_parent_at is not None:
            return {**body, "private_resumed_parent_at": self.resumed_parent_at}
        return body

    def _require_scope(self, db, workspace):
        self.require_current(db, workspace)
        scope = _parent_council_scope(db, self.effect)
        if scope is None or contract_digest(scope) != self.effect["scope"]:
            raise ValueError("The private Council scope differs from its parent grant")
        return scope

    def voter_prompt(self, writer):
        with writer.journal.transaction() as db:
            scope = self._require_scope(db, writer.workspace)
        return (scope.get("launch") or {}).get("voter_prompt")

    def require_opening(self, db, writer, budget, *, source_packet=None, opening=None):
        scope = self._require_scope(db, writer.workspace)
        if (scope.get("launch") or {}).get("source_packet") != source_packet:
            raise ValueError("The private Council source packet differs from its parent grant")
        if scope.get("budget_id") != budget:
            raise ValueError("The private Council budget differs from its parent grant")
        if opening is not None and (
            (opening.get("preset") or {}).get("sha256") != scope["preset_sha256"]
            or (opening.get("roster_preview") or {}).get("sha256") != scope["roster_sha256"]
        ):
            raise ValueError("The private Council preset or roster differs from its parent grant")
        _require_voter_opening(scope, opening)
        if self.resumed_parent_at is not None:
            from wairu.sessions.council_usage import council_owner_prefix
            from wairu.sessions.spending import BudgetLedger

            ledger = BudgetLedger(writer.journal, writer.workspace)
            if ledger.has_owner_attempts(db, budget, council_owner_prefix(writer.id)):
                raise ValueError("The private Council already has spending receipts. Inspect the original attempts.")

    async def seal(self, writer, body, *, before_insert=None, deliver=True):
        def settle(db):
            require_parent_effect(db, writer.workspace, self.effect)
            if before_insert:
                before_insert(db)

        def authorize_delivery(db):
            self.require_current(db, writer.workspace)
            if before_insert:
                before_insert(db)

        body = self.with_owner_resume(body)
        if deliver:
            try:
                return await writer.record("memo", "council.closed", {**body, "private_delivery": "authorized"},
                                           before_insert=authorize_delivery)
            except CouncilDeliveryRevoked:
                pass
        return await writer.record("memo", "council.closed", {**body, "private_delivery": "withheld"},
                                   before_insert=settle)


def admission_from_scope(scope):
    if not isinstance(scope, dict) or not isinstance(scope.get("activation"), str) or not re.fullmatch(
        r"[0-9a-f]{32}", scope["activation"],
    ):
        raise ValueError("Invalid private Council scope")
    fields = {k: v for k, v in scope.items() if k not in {"activation", "launch"}}
    try:
        admission = CouncilConsultAdmission(expires_at=0.0, **fields)
    except TypeError as exc:
        raise ValueError("Invalid private Council scope") from exc
    if fields != admission.scope_fields():
        raise ValueError("Incomplete private Council scope")
    if "launch" in scope:
        launch = scope["launch"]
        if (not isinstance(launch, dict)
                or launch.keys() - {"source_packet", "voter_prompt"} != {"preset", "seat_seconds", "generation_policy"}
                or type(launch["seat_seconds"]) is not int or launch["seat_seconds"] < 1
                or not isinstance(launch["generation_policy"], dict) or not isinstance(launch["preset"], dict)
                or launch["preset"].get("sha256") != admission.preset_sha256
                or bool(launch["preset"].get("seat_memory")) != admission.owner_memory):
            raise ValueError("Invalid private Council launch settings")
        if "voter_prompt" in launch:
            _validate_voter_prompt(launch["voter_prompt"], launch["preset"].get("roles"))
        packet = launch.get("source_packet")
        if ("source_packet" in launch) != bool(admission.source_sha256):
            raise ValueError("The private Council source packet differs from its admission")
        if admission.source_sha256:
            require_consultation_packet(
                packet, admission.source_sha256, require_source_citations=admission.require_source_citations,
                conversation=admission.session_id,
            )
    elif admission.source_sha256:
        raise ValueError("The private Council source grant is missing its recorded packet")
    return admission


def council_effect(turn, step, call):
    scope = turn.opened["private_council_scope"]
    position = next(i for i, proposed in enumerate(turn.steps[step]["calls"], 1) if proposed["id"] == call["id"])
    parent = turn.opened.get("parent_session")
    identity = {
        "schema": "wairu.private-council.v1", "parent": parent or turn.opened["llmcore_session_id"], "turn": turn.id,
        **({"headless": True} if parent is None else {}),
        "step": step, "position": position, "arguments": contract_digest(call["arguments"]),
        "scope": contract_digest(scope), "activation": scope["activation"],
    }
    return {**identity, "call_id": call["id"], "child": contract_digest(identity)[:32]}


def darwin_council_effect(recording, invocation: str, arguments: dict) -> dict:
    from wairu.sessions.darwin_recording import DARWIN_RECORDING

    scope = recording.opening["private_council_scope"]
    headless = recording.writer.category == DARWIN_RECORDING
    identity = {
        "schema": DARWIN_COUNCIL_EFFECT,
        "parent": recording.session_id if headless else recording.writer.parent,
        **({"headless": True} if headless else {}),
        "turn": recording.writer.id,
        "invocation": invocation,
        "arguments": contract_digest(arguments),
        "scope": contract_digest(scope),
        "activation": scope["activation"],
    }
    return {**identity, "child": contract_digest(identity)[:32]}


def lite_council_invocations(turn):
    """Yield the recorded parent calls with a durable private Council dispatch."""
    for step, proposed in turn.steps.items():
        for call in proposed["calls"]:
            key = turn.call_key(step, call["id"])
            if effect := (turn.effects.get(key, {}).get("proof") or {}).get("private_council"):
                yield key, call, effect


def lite_council_recovery_in(db, turn, *, active, continuing):
    scope = turn.opened.get("private_council_scope")
    if not scope:
        return None
    calls = list(lite_council_invocations(turn))
    pending = []
    if continuing:
        for key, call, effect in calls:
            if key not in turn.results:
                pending.append(_observe_council_in(db, turn, scope, call["arguments"], effect, active=active))
    return _council_recovery(scope, turn.opened.get("private_council_deadline"), len(calls), continuing, pending)


def darwin_council_recovery_in(db, recording, *, active, continuing):
    scope = recording.opening.get("private_council_scope")
    if not scope:
        return None
    current = recording.extra.get("darwin_effect") or {}
    pending = []
    if continuing and current.get("state") in {"started", "unknown"} and (effect := current.get("private_council")):
        arguments = current.get("council_arguments")
        if not isinstance(arguments, dict) or effect != darwin_council_effect(recording, current["id"], arguments):
            pending.append({"state": "unavailable"})
        else:
            pending.append(_observe_council_in(db, recording.writer, scope, arguments, effect, active=active))
    started = sum("council_id" in invocation for invocation in recording.native_effects.values())
    return _council_recovery(scope, recording.opening.get("private_council_deadline"), started, continuing, pending)


def _council_recovery(scope, deadline, started, continuing, pending):
    limit = scope["max_calls"]
    return {
        "started": started, "limit": limit, "pending": pending,
        **({"deadline": deadline} if deadline is not None else {}),
        **({"grant_expired": True} if continuing and deadline is not None and time.time() >= deadline else {}),
    }


def _observe_council_in(db, writer, scope, arguments, effect, *, active):
    child = effect["child"]
    try:
        state, _ = _recorded_council_result_in(
            db, writer.journal, writer.workspace, scope, arguments, effect, include_result=False,
        )
        child_active = (state in {"unopened", "open"} and JournalWriter(
            writer.journal, writer.workspace, f"session/{effect['parent']}", "council", child,
        ).claimed())
        can_continue = effect.get("headless") and parent_accepts_delivery(db, writer.workspace, effect)
    except (KeyError, OSError, sqlite3.Error, TypeError, ValueError):
        return {"state": "unavailable"}
    if state == "unopened" and child_active:
        return {"council_id": child, "state": "opening"}
    status = {"council_id": child, "state": "sealed" if state == "delivered" else state}
    if not can_continue:
        return status
    if state in {"delivered", "withheld"}:
        command = ["wairu", "--resume-turn", writer.id] if not active else ["wairu", "turn", "watch", writer.id]
    elif child_active or (active and state == "open"):
        command = ["wairu", "council", "watch", child]
    elif active:
        command = ["wairu", "turn", "watch", writer.id]
    elif state == "unopened" and "launch" not in scope:
        return status
    else:
        command = ["wairu", "council", "resume", child, "--parent-turn", writer.id]
    return {**status, "command": command}


def _parent_council_scope(db, effect):
    kind = "darwin.opened" if effect["schema"] == DARWIN_COUNCIL_EFFECT else "turn.opened"
    row = db.execute(
        "SELECT body FROM events WHERE stream=? AND seq=1 AND kind=?", (effect["turn"], kind),
    ).fetchone()
    return json.loads(row["body"]).get("private_council_scope") if row else None


def require_parent_effect(db, workspace, effect):
    if effect["schema"] == DARWIN_COUNCIL_EFFECT:
        category, owner = _darwin_parent_identity(effect)

        original = db.execute(
            """SELECT json_extract(e.body, '$.darwin_effect.private_council') AS proof
               FROM streams AS s JOIN events AS e ON e.stream=s.id
               WHERE s.id=? AND s.workspace=? AND s.category=? AND s.parent=?
                 AND e.kind='darwin.checkpoint' AND json_extract(e.body, '$.darwin_effect.id')=?
                 AND json_extract(e.body, '$.darwin_effect.state')='started'
               ORDER BY e.seq LIMIT 1""",
            (effect["turn"], workspace, category, owner, effect["invocation"]),
        ).fetchone()
        if original is None or original["proof"] is None or json.loads(original["proof"]) != effect:
            raise ValueError("The private Council child has no matching parent effect")
        return
    original = db.execute(
        """SELECT e.body FROM streams AS s JOIN events AS e ON e.stream=s.id
           WHERE s.id=? AND s.workspace=? AND s.category='coding' AND s.parent=?
             AND e.kind='effect.started' AND json_extract(e.body, '$.step')=?
             AND json_extract(e.body, '$.call_id')=?""",
        (effect["turn"], workspace, "" if effect.get("headless") else effect["parent"], effect["step"], effect["call_id"]),
    ).fetchone()
    if original is None or json.loads(original["body"]).get("proof") != {"private_council": effect}:
        raise ValueError("The private Council child has no matching parent effect")


def parent_accepts_delivery(db, workspace, effect):
    if effect["schema"] == DARWIN_COUNCIL_EFFECT:
        if effect.get("headless"):
            row = db.execute("SELECT body FROM events WHERE stream=? AND seq=1 AND kind='darwin.opened'",
                             (effect["turn"],)).fetchone()
            if row is None:
                return False
            deadline = json.loads(row["body"]).get("deadline")
            if deadline is not None and time.time() >= deadline:
                return False
        latest = db.execute(
            """SELECT kind, body FROM events WHERE stream=? AND (
                 kind IN ('darwin.completed', 'darwin.abandoned')
                 OR (kind='darwin.checkpoint' AND json_type(body, '$.darwin_effect') IS NOT NULL))
               ORDER BY seq DESC LIMIT 1""", (effect["turn"],),
        ).fetchone()
        return bool(latest is not None and latest["kind"] == "darwin.checkpoint" and
                    (active := json.loads(latest["body"]).get("darwin_effect")) and
                    active["state"] == "started" and active.get("private_council") == effect)
    from wairu.sessions.turn_cancellation import cancellation_requested_in

    return not cancellation_requested_in(db, workspace, effect["turn"]) and db.execute(
        """SELECT 1 FROM events WHERE stream=? AND (
             kind IN ('turn.closed', 'turn.cancelled', 'archive.requested', 'turn.archived')
             OR (kind='tool.result' AND json_extract(body, '$.step')=?
                 AND json_extract(body, '$.result.call_id')=?)
           ) LIMIT 1""",
        (effect["turn"], effect["step"], effect["call_id"]),
    ).fetchone() is None


def _check_opening(scope, arguments, effect, opened):
    admission = admission_from_scope(scope)
    question, options = _parse_arguments(arguments, admission)
    consultation = admission.consultation(options)
    if (opened.get("private_council") != effect
            or opened.get("question") != question or opened.get("options") != ([] if consultation else list(options))
            or opened.get("consultation") != consultation
            or opened.get("source_packet") != (scope.get("launch") or {}).get("source_packet")
            or opened.get("budget_id") != admission.budget_id
            or bool((opened.get("preset") or {}).get("seat_memory")) != admission.owner_memory
            or (opened.get("preset") or {}).get("sha256") != admission.preset_sha256
            or (opened.get("roster_preview") or {}).get("sha256") != admission.roster_sha256):
        raise ValueError("The saved private Council opening differs from its parent admission")
    _require_voter_opening(scope, opened)
    return admission, options


def _darwin_parent_identity(effect):
    from wairu.sessions.darwin_recording import DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING

    if effect.get("headless") is True:
        if effect["parent"] != f"headless-{effect['turn']}":
            raise ValueError("The private Council has a different headless owner")
        return DARWIN_RECORDING, ""
    return INTERACTIVE_DARWIN_RECORDING, effect["parent"]


def _darwin_parent_call(db, journal, workspace, effect):
    from wairu.sessions.darwin_recording import DarwinRecording
    from wairu.sessions.journal import JournalWriter

    category, owner = _darwin_parent_identity(effect)
    turn = DarwinRecording(JournalWriter(journal, workspace, owner, category, effect["turn"]))
    turn.load_in(db)
    receipt = turn.extra.get("darwin_effect") or {}
    arguments = receipt.get("council_arguments")
    if (not isinstance(arguments, dict) or receipt.get("private_council") != effect
            or effect != darwin_council_effect(turn, receipt["id"], arguments)):
        raise ValueError("The saved private Council invocation changed")
    return turn.opening["private_council_scope"], arguments


def admit_owner_resume(writer, saved):
    """Join an explicit owner command to the still-pending parent and pinned brief."""
    from wairu.sessions.coding_receipts import CodingReceipts

    effect = saved.opened["private_council"]
    if effect["child"] != writer.id or writer.parent != f"session/{effect['parent']}":
        raise ValueError("Resume the private Council from its original conversation")
    grant = PrivateCouncilCall(effect, resumed_from=saved.events[-1]["seq"])
    with writer.journal.transaction() as db:
        db.execute("BEGIN")
        grant.require_current(db, writer.workspace)
        if effect["schema"] == DARWIN_COUNCIL_EFFECT:
            scope, arguments = _darwin_parent_call(db, writer.journal, writer.workspace, effect)
        else:
            parent = "" if effect.get("headless") else effect["parent"]
            turn = CodingReceipts(writer.journal, writer.workspace, effect["turn"], parent=parent)
            turn.load_in(db)
            step = effect["step"]
            call = next((row for row in turn.steps[step]["calls"] if row["id"] == effect["call_id"]), None)
            if call is None or effect != council_effect(turn, step, call):
                raise ValueError("The saved private Council invocation changed")
            scope, arguments = turn.opened["private_council_scope"], call["arguments"]
    _check_opening(scope, arguments, effect, saved.opened)
    if saved.active_question() != saved.opened["question"]:
        raise ValueError("A private Council uses its original question and evidence")
    return grant


@dataclass(frozen=True)
class UnopenedPrivateCouncil:
    call: PrivateCouncilCall
    admission: CouncilConsultAdmission
    question: str
    options: tuple[str, ...]
    launch: dict | None


def _unopened_darwin_council(db, journal, workspace, owner, child, parent_turn):
    from wairu.sessions.darwin_recording import DARWIN_RECORDING, INTERACTIVE_DARWIN_RECORDING

    category = DARWIN_RECORDING if parent_turn is not None else INTERACTIVE_DARWIN_RECORDING
    row = db.execute(
        """SELECT e.seq, json_extract(e.body, '$.darwin_effect.private_council') AS proof
           FROM streams AS s JOIN events AS e ON e.stream=s.id
           WHERE s.workspace=? AND s.category=? AND s.parent=? AND e.kind='darwin.checkpoint'
             AND (? IS NULL OR s.id=?)
             AND json_extract(e.body, '$.darwin_effect.state')='started'
             AND json_extract(e.body, '$.darwin_effect.private_council.child')=?
           ORDER BY e.seq LIMIT 1""", (workspace, category, owner, parent_turn, parent_turn, child),
    ).fetchone()
    if row is None:
        return None
    effect = json.loads(row["proof"])
    grant = PrivateCouncilCall(effect, resumed_parent_at=row["seq"])
    grant.require_current(db, workspace)
    scope, arguments = _darwin_parent_call(db, journal, workspace, effect)
    admission = admission_from_scope(scope)
    question, options = _parse_arguments(arguments, admission)
    return UnopenedPrivateCouncil(grant, admission, question, options, scope.get("launch"))


def unopened_private_council(journal, workspace, owner, child, *, parent_turn=None):
    """Find a pending recorded call whose child stream has never opened."""
    from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive_in
    from wairu.sessions.journal import UninitializedJournal

    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            if db.execute("SELECT 1 FROM streams WHERE id=?", (child,)).fetchone() is not None:
                return None
            if pending := _unopened_darwin_council(db, journal, workspace, owner, child, parent_turn):
                return pending
            parent = parent_turn if parent_turn is not None else pending_interactive_in(db, workspace, owner)
            if parent is None:
                return None
            if db.execute(
                """SELECT 1 FROM streams s JOIN events e ON e.stream=s.id
                   WHERE s.id=? AND s.workspace=? AND s.category='coding' AND s.parent=?
                     AND e.kind='effect.started' AND json_extract(e.body, '$.proof.private_council.child')=? LIMIT 1""",
                (parent, workspace, owner, child),
            ).fetchone() is None:
                return None
            turn = CodingReceipts(journal, workspace, parent, parent=owner)
            turn.load_in(db)
            for key, receipt in turn.effects.items():
                effect = (receipt.get("proof") or {}).get("private_council")
                if key in turn.results or effect is None or effect["child"] != child:
                    continue
                if bool(effect.get("headless")) != (parent_turn is not None):
                    raise ValueError("This private Council uses a different parent invocation")
                step = effect["step"]
                call = turn.steps[step]["calls"][effect["position"] - 1]
                scope = turn.opened["private_council_scope"]
                admission = admission_from_scope(scope)
                question, options = _parse_arguments(call["arguments"], admission)
                grant = PrivateCouncilCall(effect, resumed_parent_at=turn.effect_sequences[key])
                grant.require_current(db, workspace)
                return UnopenedPrivateCouncil(grant, admission, question, options, scope.get("launch"))
    except (FileNotFoundError, UninitializedJournal):
        return None
    return None


def restore_private_launch(launch):
    """Reopen the frozen preset and generation options shared by both clients."""
    from wairu.sessions.council import council_generation_policy
    from wairu.sessions.council_presets import restore_preset

    if launch is None:
        raise ValueError("This recorded Council call predates recovery before opening")
    generation = {"structured_ballots": False, "line_citations": False, **launch["generation_policy"]}
    try:
        valid_generation = (generation["structured_ballots"] != "auto"
                            and council_generation_policy(**generation) == launch["generation_policy"])
    except TypeError as exc:
        raise ValueError("The saved private Council generation policy changed") from exc
    if not valid_generation:
        raise ValueError("The saved private Council generation policy changed")
    return restore_preset(launch["preset"]), launch["seat_seconds"], generation


def recorded_council_result(turn, step, call, effect):
    """Return the exact authorized memo projection, or an explicit incomplete state."""
    if effect != council_effect(turn, step, call):
        raise ValueError("The saved private Council invocation changed")
    return _recorded_council_result(
        turn.journal, turn.workspace, turn.opened["private_council_scope"], call["arguments"], effect,
    )


def darwin_council_result(recording, receipt):
    effect = receipt["private_council"]
    arguments = receipt["council_arguments"]
    if effect != darwin_council_effect(recording, receipt["id"], arguments):
        raise ValueError("The saved private Council invocation changed")
    return _recorded_council_result(
        recording.writer.journal, recording.writer.workspace, recording.opening["private_council_scope"],
        arguments, effect,
    )


def darwin_council_admissions_in(db, recording):
    """Read this Darwin turn's admitted consultations, including unfinished children."""
    writer = recording.writer
    scope = recording.opening.get("private_council_scope")
    for invocation in recording.native_effects.values():
        if not (child := invocation.get("council_id")):
            continue
        row = db.execute(
            """SELECT json_extract(body,'$.darwin_effect') AS effect
               FROM events WHERE stream=? AND kind='darwin.checkpoint'
                 AND json_extract(body,'$.darwin_effect.id')=?
                 AND json_extract(body,'$.darwin_effect.state')='started'
               ORDER BY seq LIMIT 1""", (writer.id, invocation["id"]),
        ).fetchone()
        receipt = json.loads(row["effect"]) if row else {}
        arguments, effect = receipt.get("council_arguments"), receipt.get("private_council")
        if (not isinstance(arguments, dict) or not isinstance(effect, dict) or effect.get("child") != child
                or effect != darwin_council_effect(recording, invocation["id"], arguments)):
            raise ValueError("The saved private Council invocation changed")
        opened = _private_council_opening_in(db, writer.workspace, effect)
        if opened is None:
            if invocation["state"] == "succeeded":
                raise ValueError("The completed private Council has no child admission")
            continue
        admission, _ = _check_opening(scope, arguments, effect, opened)
        yield child, admission.budget_id


def _private_council_opening_in(db, workspace, effect):
    stream = db.execute("SELECT workspace, category, parent FROM streams WHERE id=?", (effect["child"],)).fetchone()
    if stream is None:
        return None
    if tuple(stream) != (workspace, "council", f"session/{effect['parent']}"):
        raise ValueError("The private Council stream belongs to a different workspace or session")
    first = db.execute("SELECT kind, body FROM events WHERE stream=? AND seq=1", (effect["child"],)).fetchone()
    if first is None or first["kind"] != "council.opened":
        raise ValueError("The private Council has no opening")
    opened = json.loads(first["body"])
    if not isinstance(opened, dict):
        raise ValueError("Invalid private Council opening")
    return opened


def _recorded_council_result(journal, workspace, scope, arguments, effect):
    with journal.transaction() as db:
        db.execute("BEGIN")
        return _recorded_council_result_in(db, journal, workspace, scope, arguments, effect)


def _recorded_council_result_in(db, journal, workspace, scope, arguments, effect, *, include_result=True):
    require_parent_effect(db, workspace, effect)
    opened = _private_council_opening_in(db, workspace, effect)
    if opened is None:
        return "unopened", None
    last = db.execute("SELECT kind, body FROM events WHERE stream=? ORDER BY seq DESC LIMIT 1", (effect["child"],)).fetchone()
    admission, options = _check_opening(scope, arguments, effect, opened)
    if last["kind"] != "council.closed":
        return "open", None
    memo = json.loads(last["body"])
    if (memo.get("council_id") != effect["child"]
            or (admission.mode == "consultation" and memo.get("question") != opened["question"])):
        raise ValueError("The saved private Council memo has a different identity")
    if memo.get("private_delivery") != "authorized":
        return "withheld", None
    if scope.get("source_projection"):
        from wairu.sessions.council_review import CouncilReview

        CouncilReview(effect["child"], list(journal.replay_in(db, workspace, "council", effect["child"])))
    if not include_result:
        return "delivered", None
    return "delivered", _consultation_result(memo, options, admission, source_packet=opened.get("source_packet"))
