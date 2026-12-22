"""Collect an independent advisory round from an operator-selected model council."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shlex
import sqlite3
import uuid
from collections.abc import Callable
from contextlib import AsyncExitStack, nullcontext
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from wairu.host.job_access import plain_output
from wairu.integrations.grimoire_runtime import build_grimoire_runtime
from wairu.sessions.council import (
    LEGACY_COUNCIL_PARALLEL,
    Seat,
    council_effort_catalogs,
    council_knowledge,
    council_order,
    council_parallelism,
    council_roster,
    deliberate,
    parse_seats,
    reviewed_council_roster,
)
from wairu.sessions.council_blind import (
    bind_swarm_budget,
    completed_finding,
    required_read_grants,
    freeze_blind_swarm,
    swarm_finding,
)
from wairu.sessions.council_decision import (
    COUNCIL_STOP_TEXT,
    READ_TRANSPORT_TIMEOUT,
    completed_recommendation,
    DIVERSITY_MINIMA, MAX_COUNCIL_ROUNDS, configured_quorum_diversity, council_quorum, format_quorum, method_rounds,
    quorum_diversity, terminal_seal, validate_council_rounds, validate_method_inputs,
)
from wairu.sessions.council_evidence_requests import read_requests
from wairu.sessions.council_findings import (
    checked_finding_grants,
    checked_quotation_rows,
    checked_verification,
    has_checked_grants,
)
from wairu.sessions.council_history import read_council_history
from wairu.sessions.council_openai_response import stored_council_requests
from wairu.sessions.council_memo import (
    COMPLETION_ISSUES, context_refit_line, context_rejection_lines, format_citation_entry_corrections,
    format_citation_offset_corrections, format_citation_rejection,
    format_council_discussion, format_council_memo, missing_rationale_citation_ids,
    read_council_memo, recorded_context_refit, recorded_context_rejection,
)
from wairu.sessions.council_plan import council_plan
from wairu.sessions.council_polls import list_polls, poll_id, prepare_poll, read_poll_question
from wairu.sessions.council_presets import (
    CouncilPreset, council_presets_for_profile, forget_council_preset, format_preset_sources,
    preset_names, preset_sources, resolve_preset, restore_preset,
)
from wairu.sessions.council_research import RESEARCH_SELECTOR, research_receipt
from wairu.sessions.council_review import (
    OWNER_VERSIONS,
    CouncilReview,
    owner_decision,
    pause_council,
    pause_decision,
)
from wairu.sessions.council_roles import (
    BASE_SPELL,
    bind_voter,
    facilitator_system,
    persona_voter_catalog,
    role_catalog,
    seat_roles,
    voter_roles,
    voter_system,
)
from wairu.sessions.council_search import revoke_search, search_index
from wairu.sessions.council_sources import (
    MAX_BALLOT_CITATIONS,
    compare_sources,
    freeze_evidence,
    inspect_sources,
    packet_at,
    prepare_comparison,
    refresh_arguments,
    scan_evidence_in_thread,
    select_claim_pair,
    source_origin,
)
from wairu.sessions.council_usage import (
    council_budget_snapshot,
    format_council_usage,
    read_council_usage,
    spend_line,
)
from wairu.sessions.council_workgroups import prepare_workgroup, read_workgroups, save_workgroup
from wairu.sessions.coordination_roles import recorded_role_selector
from wairu.sessions.journal import (
    CoordinatorBusy,
    JournalConflict,
    JournalWriter,
    contract_digest,
    default_journal,
)
from wairu.sessions.private_council import PrivateCouncilCall, admit_owner_resume, unopened_private_council
from wairu.sessions.recorded_provider import provider_diagnostic_lines
from wairu.sessions.swarm_evidence import valid_read_evidence
from wairu.sessions.swarm_reads import read_confirmation_label, read_receipts
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_view import parse_worker_result_selector, select_worker_attempt
from wairu.sessions.trace import TraceRecorder
from wairu.sessions.trace_catalog import index_council_capture
from wairu.sessions.worktree_advice import (
    WORKTREE_REVIEW_OPTIONS,
    WORKTREE_REVIEW_QUESTION,
    WORKTREE_REVIEW_SCHEMA,
    pinned_council_id,
    reviewer_profile,
    reviewer_prompts_digest,
    worktree_focus,
)

if TYPE_CHECKING:
    from wairu.integrations.grimoire_runtime import GrimoireRuntime
    from wairu.repl.session import REPLSession


app = typer.Typer(help="Consult an operator-selected council of model routes.")
RecommendationRequirement = Annotated[
    bool | None,
    typer.Option("--require-recommendation/--allow-unresolved",
                 help="Require a completed recommendation for a successful exit."),
]


def _recommendation_requirement(ctx: typer.Context, override: bool | None) -> bool:
    if override is not None:
        return override
    value = (ctx.obj or {}).get("early_config", {}).get("wairu", {}).get("council", {}).get(
        "require_recommendation", False,
    )
    if type(value) is not bool:
        raise ValueError("[wairu.council] require_recommendation must be a boolean")
    return value
SWARM_EVIDENCE_BYTES = 64 * 1024


class CouncilEvidenceChanged(ValueError):
    """The operator's evidence preview no longer matches the current inputs."""


def _evidence_roster(batch: str, *, include_result_sequences: bool = False) -> dict:
    return read_swarm(default_journal(), str(Path.cwd().resolve()), batch,
                      include_result_sequences=include_result_sequences)


def swarm_evidence_rows(batch: str) -> tuple[dict[int, dict], str | None]:
    roster = _evidence_roster(batch, include_result_sequences=True)
    return {member["ordinal"]: swarm_finding(member) for member in roster["members"]}, roster.get("budget_id")


def swarm_finding_quotes(row):
    batch, _, position = row["id"].rpartition("/")
    member, _ = parse_worker_result_selector(position)
    opening, attempt = select_worker_attempt(
        _evidence_roster(batch, include_result_sequences=True), member, row["generation"],
    )
    return checked_quotation_rows(row, opening, attempt)


def swarm_source_grants(findings, range_specs, check_specs, seats):
    rosters = {}

    def load_attempt(batch, ordinal, generation):
        if batch not in rosters:
            rosters[batch] = _evidence_roster(batch, include_result_sequences=True)
        return select_worker_attempt(rosters[batch], ordinal, generation)

    def load_ranges(batch, ordinal, generation, finding):
        member, attempt = load_attempt(batch, ordinal, generation)
        ranges = member.get("required_reads", [])
        proof = (attempt.get("result") or {}).get("read_evidence")
        if (
            attempt.get("result_sequence") != finding["result_sequence"]
            or not valid_read_evidence(proof, ranges) or not proof["verified"]
            or swarm_finding({**member, **attempt}).get("required_read_receipts") != finding["required_read_receipts"]
        ):
            raise ValueError("The checked ranges differ from the selected saved finding.")
        return zip(ranges, proof["ranges"], strict=True)

    reads = required_read_grants(findings, range_specs or (), seats, load_ranges)
    checked = checked_finding_grants(
        findings, check_specs, seats, default_journal(), str(Path.cwd().resolve()), load_attempt,
    ) if check_specs else []
    return reads, checked


def _saved_findings(roster: dict, selectors: list[str]) -> list[dict]:
    positions = {}
    for value in selectors:
        position, separator, receipt = value.partition("#")
        ordinal, generation = parse_worker_result_selector(position)
        if generation is None or (ordinal, generation) in positions:
            raise ValueError("Select each saved finding once with --finding MEMBER@GENERATION[#RECEIPT].")
        if separator and (not receipt.isascii() or not receipt.isdecimal() or len(receipt) > 19 or not int(receipt)):
            raise ValueError("Use a positive result receipt after # in --finding.")
        positions[ordinal, generation] = int(receipt) if separator else None
    findings = []
    for (ordinal, generation), expected in sorted(positions.items()):
        member, attempt = select_worker_attempt(roster, ordinal, generation)
        sequence = attempt.get("result_sequence")
        if sequence is None:
            raise ValueError(f"Worker {ordinal}@{generation} has no saved result.")
        if expected is not None and sequence != expected:
            raise ValueError(f"Worker {ordinal}@{generation} does not match result receipt #{expected}.")
        # Assignment, role and route grant come from the immutable member opening.
        row = swarm_finding({**member, **attempt})
        if not completed_finding(row):
            raise ValueError(f"Worker {ordinal}@{generation} has no completed finding.")
        findings.append({**row, "id": f"{row['id']}@{generation}"})
    return findings


def _saved_finding_selection(batch: str | None, selectors: list[str]):
    from uuid import UUID

    groups = {}
    for selector in selectors:
        prefix, sep, position = selector.partition(":")
        source = prefix if sep else batch
        try:
            source = UUID(source).hex
        except (AttributeError, TypeError, ValueError):
            raise ValueError("Use --finding BATCH:MEMBER@GENERATION or supply --swarm-evidence BATCH.") from None
        groups.setdefault(source, []).append(position if sep else selector)
    findings, sources, budget = [], [], None
    for source, positions in sorted(groups.items()):
        roster = _evidence_roster(source, include_result_sequences=True)
        rows = _saved_findings(roster, positions)
        source_budget = roster.get("budget_id")
        if source_budget is not None and (not isinstance(source_budget, str) or not source_budget):
            raise ValueError("A source swarm has an invalid spending limit.")
        if budget is not None and source_budget not in (None, budget):
            raise ValueError("The selected swarms use different spending budgets. Select reports bound to one budget.")
        budget = budget or source_budget
        findings.extend(rows)
        sources.append({"batch_id": source, "through_seq": max(row["result_sequence"] for row in rows)})
    return findings, sources, budget


def saved_swarm_findings(batch: str | None, selectors: list[str]) -> tuple[list[dict], str | None]:
    """Browse exact saved findings before limiting the evidence sent to voters."""
    rows, _, budget = _saved_finding_selection(batch, selectors)
    return rows, budget


def draft_swarm_findings(batch, members, findings):
    """Choose pinned findings for an interactive brief before building its roster."""
    from uuid import UUID

    if batch is not None:
        try:
            batch = UUID(batch).hex
        except ValueError:
            raise ValueError("Use a complete swarm batch ID with --swarm-evidence.") from None
    if findings:
        rows, budget = saved_swarm_findings(batch, list(findings))
        batches = {row["id"].partition("/")[0] for row in rows}
        if batch is None and len(batches) == 1:
            batch = next(iter(batches))
    else:
        roster = _evidence_roster(batch, include_result_sequences=True)
        if members:
            selectors = []
            for value in members:
                member, attempt = select_worker_attempt(roster, *parse_worker_result_selector(value))
                selectors.append(f"{member['ordinal']}@{attempt.get('generation', 1)}")
        else:
            selectors = [f"{member['ordinal']}@{member.get('generation', 1)}" for member in roster["members"]
                         if "result_sequence" in member and completed_finding(swarm_finding(member))]
        if not selectors:
            raise ValueError("This swarm has no completed findings to review.")
        rows = _saved_findings(roster, selectors)
        budget = roster.get("budget_id")
    return batch, {row["id"].replace("/", ":", 1): row for row in rows}, budget


def load_swarm_evidence(
    batch: str | None, ordinals: list[int], *, blind: bool = False, saved: list[str] | None = None,
) -> tuple[dict, str | None]:
    """Read the original selected reports and budget for owner review."""
    if saved and (ordinals or not blind):
        raise ValueError("Use --finding with --blind-swarm and without --member.")
    if saved:
        findings, sources, budget = _saved_finding_selection(batch, saved)
        packet = {
            **(sources[0] if len(sources) == 1 else {"sources": sources}),
            "members": findings, "provenance": "worker-reported; source freshness unverified",
        }
    else:
        if not batch:
            raise ValueError("Choose a swarm batch or use a qualified saved finding.")
        roster = _evidence_roster(batch, include_result_sequences=blind)
        members = {m["ordinal"]: m for m in roster["members"]}
        selected = set(ordinals)
        if len(selected) != len(ordinals) or selected - members.keys():
            raise ValueError("Select each existing swarm ordinal at most once.")
        findings = [swarm_finding(members[ordinal]) for ordinal in sorted(selected or members)]
        through = roster["through_seq"]
        if blind and findings and all(map(completed_finding, findings)):
            # Later events belonging to other members do not change the chosen results.
            through = max(row["result_sequence"] for row in findings)
        packet = {"batch_id": batch, "through_seq": through, "members": findings,
                  "provenance": "worker-reported; source freshness unverified"}
        budget = roster.get("budget_id")
    return packet, budget


def read_swarm_evidence(
    batch: str | None, ordinals: list[int], *, blind: bool = False, saved: list[str] | None = None,
    passages_only: bool = False,
) -> tuple[dict, str | None]:
    if passages_only and not blind:
        raise ValueError("Reviewing checked passages alone requires blind Swarm findings.")
    packet, budget = load_swarm_evidence(batch, ordinals, blind=blind, saved=saved)
    return seal_swarm_evidence(packet, passages_only=passages_only), budget


def seal_swarm_evidence(packet: dict, *, passages_only: bool = False) -> dict:
    if passages_only:
        findings = packet["members"]
        if not findings or not all(map(completed_finding, findings)):
            raise ValueError("Select completed blind Swarm findings to review only their checked passages.")
        # Preserve original result references and omit report text before sizing.
        members = [{**row, "summary": "Swarm report withheld. See granted source passages."} for row in findings]
        packet = {**packet, "members": members}
    encoded = json.dumps(packet, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    if len(encoded) > SWARM_EVIDENCE_BYTES:
        raise ValueError("Review evidence exceeds 64 KiB. Select fewer reports.")
    return {**packet, "sha256": hashlib.sha256(encoded).hexdigest()}


def _legacy_selected_swarm_packet(packet: dict, *, keep_sequences=False) -> dict:
    legacy = {key: value for key, value in packet.items() if key != "sha256"}
    omitted = {"required_read_receipts"}
    if not keep_sequences:
        omitted.add("result_sequence")
    legacy["members"] = [
        {key: value for key, value in row.items() if key not in omitted} for row in packet["members"]
    ]
    return seal_swarm_evidence(legacy)


def swarm_evidence(batch: str, ordinals: list[int], *, blind: bool = False) -> dict:
    packet, _ = read_swarm_evidence(batch, ordinals, blind=blind)
    return packet


def read_swarm_edit_evidence(selector: str, *, receipt=None):
    from wairu.sessions.council_swarm_edit import freeze_swarm_edit

    packet, budget = freeze_swarm_edit(selector, receipt=receipt)
    return seal_swarm_evidence(packet), budget


def read_spec_draft_evidence(selector: str):
    from wairu.sessions.council_spec_draft import freeze_spec_draft

    packet, budget = freeze_spec_draft(selector)
    return seal_swarm_evidence(packet), budget


def read_swarm_draft_evidence(selector: str, *, repair_only=False, paths=()):
    from wairu.sessions.council_swarm_draft import freeze_swarm_draft

    packet, budget = freeze_swarm_draft(selector, repair_only=repair_only, paths=paths)
    return seal_swarm_evidence(packet), budget


def preview_evidence(evidence: dict | None, packet: dict | None, *, blind_swarm: dict | None = None,
                     worktree: dict | None = None) -> dict:
    """Identify the prepared inputs without printing passage or summary text."""
    inputs = {"version": 1, "swarm": evidence, "sources": packet}
    if blind_swarm is not None:
        inputs["blind_swarm"] = blind_swarm
    if worktree is not None:
        inputs["worktree"] = worktree
    result: dict = {"sha256": contract_digest(inputs)}
    if blind_swarm is not None:
        result["swarm"] = {**blind_swarm, "blind": True}
    elif evidence is not None:
        members = [{key: value for key, value in row.items() if key != "summary"} for row in evidence["members"]]
        result["swarm"] = {
            **evidence, "members": members,
        }
        if edit := evidence.get("edit"):
            from wairu.sessions.council_swarm_edit import edit_metadata

            result["swarm"]["edit"] = edit_metadata(edit)
        if draft := evidence.get("draft"):
            from wairu.sessions.council_spec_draft import SPEC_DRAFT_EVIDENCE, draft_metadata
            from wairu.sessions.council_swarm_draft import verified_draft_metadata

            project = draft_metadata if evidence.get("schema") == SPEC_DRAFT_EVIDENCE else verified_draft_metadata
            result["swarm"]["draft"] = project(draft)
    if packet is not None:
        entries = {
            entry_id: {
                **{field: value for field, value in row.items() if field != "text"},
                "origin": source_origin(row),
            }
            for entry_id, row in packet["entries"].items()
        }
        result["sources"] = {**packet, "entries": entries}
        if has_checked_grants(packet):
            result["sources"]["worker_reads"] = {
                seat: {
                    entry: [
                        {**origin, "checked_finding": {key: value for key, value in check.items()
                                                       if key not in {"value", "checked_value"}},
                         "verification": checked_verification(check)}
                        if (check := origin.get("checked_finding")) else origin
                        for origin in records
                    ]
                    for entry, records in grants.items()
                }
                for seat, grants in packet["worker_reads"].items()
            }
    if worktree is not None:
        result["worktree"] = {key: value for key, value in worktree.items() if key != "diff"}
    return result


def recorded_councils(*, session: str | None = None, limit: int = 50) -> list[dict]:
    return read_council_history(default_journal(), str(Path.cwd().resolve()), parent=session, limit=limit)


def _format_council_list(rows: list[dict]) -> str:
    def label(value, limit):
        return " ".join("".join(char if char.isprintable() else " " for char in str(value)).split())[:limit]

    lines = []
    for row in rows:
        rounds = row["rounds"]
        state = label(row["state"] or "closed", 32)
        summary = f"{row['id']} · {state} · {rounds} sealed {'round' if rounds == 1 else 'rounds'}"
        if option := row["recommendation"]:
            summary += " · recommends " + label(option, 80)
        lines.append(summary)
        if question := row["question_preview"]:
            lines.append("  " + label(question, 140))
    return "\n".join(lines)


def recorded_memo(council_id: str) -> dict:
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    events = list(journal.replay(workspace, "council", council_id))
    if events and events[0]["body"].get("version") in OWNER_VERSIONS:
        writer = JournalWriter(journal, workspace, events[0]["body"]["owner_parent"], "council", council_id)
        return CouncilReview(council_id, events, writer).inspect()
    if events and events[-1]["kind"] == "council.closed":
        return events[-1]["body"]
    return {"council_id": council_id, "status": "incomplete", "events": events}


@app.command("list")
def list_councils(
    session: str | None = typer.Option(None, "--session", help="List decisions owned by this Wairu conversation."),
    limit: int = typer.Option(50, "--limit", min=1, max=500),
) -> None:
    """List locally recorded councils for this working directory."""
    try:
        typer.echo(json.dumps(recorded_councils(session=session, limit=limit)))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("show")
def show(ctx: typer.Context, council_id: str, require_recommendation: RecommendationRequirement = None) -> None:
    """Read a completed memo or partial seat receipts without consulting a model."""
    try:
        required = _recommendation_requirement(ctx, require_recommendation)
        report = recorded_memo(council_id)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if required:
        raise typer.Exit(council_exit_code(report, require_recommendation=True))


@app.command("timeline")
def timeline(
    council_id: str,
    capture: list[Path] | None = typer.Option(None, "--capture", help="Attach a private trace capture."),
    recorded_captures: bool = typer.Option(
        False, "--recorded-captures", help="Resolve the council's registered private captures.",
    ),
    tree: bool = typer.Option(False, "--tree", help="Show a text timeline."),
) -> None:
    """Inspect saved council dispatches, votes and transport outcomes."""
    from wairu.sessions.trace_timeline import format_timeline, inspect_local_council_timeline

    try:
        report = inspect_local_council_timeline(council_id, capture, recorded_captures=recorded_captures)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(format_timeline(report) if tree else json.dumps(report, ensure_ascii=False, indent=2))


def _format_watch_record(record):
    from wairu.cli.turn_trace_watch import format_trace_watch
    from wairu.sessions.council_watch import format_council_watch

    if "type" not in record:
        return format_council_watch(record)
    row = format_trace_watch(record)
    if record["type"] == "watch.trace_state":
        row += f" · {record['path']}"
    elif record["link"] == "verified":
        label = f"Seat {record['seat']}" if record["participant"] == "seat" else "Facilitator"
        row = f"Round {record['round']} · {label} · {row}"
    return plain_output(row)


@app.command("watch")
def watch(
    council_id: str,
    once: bool = typer.Option(False, "--once", help="Read one snapshot and return."),
    until_quorum: bool = typer.Option(False, "--until-quorum", help="Return when the current round reaches quorum or stops."),
    json_output: bool = typer.Option(False, "--json", help="Emit JSON Lines for snapshots and trace activity."),
    recorded_captures: bool = typer.Option(
        False, "--recorded-captures", help="Follow provider and context metadata in registered private captures.",
    ),
) -> None:
    """Monitor the active round, seat requests and provider activity from this workspace."""
    from wairu.sessions.council_watch import watch_council

    def emit(snapshot):
        typer.echo(json.dumps(snapshot) if json_output else _format_watch_record(snapshot))

    try:
        watch_council(default_journal(), str(Path.cwd().resolve()), council_id, emit,
                      once=once, recorded_captures=recorded_captures, until_quorum=until_quorum)
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _round_diff(council_id, before, after, json_output):
    from wairu.sessions.council_round_diff import format_council_round_diff, read_council_round_diff

    report = read_council_round_diff(default_journal(), str(Path.cwd().resolve()), council_id, before, after)
    return json.dumps(report, ensure_ascii=True, indent=2) if json_output else format_council_round_diff(report)


@app.command("diff")
def compare_rounds(
    council_id: str,
    before: int | None = typer.Argument(None, min=1, help="Earlier round. Defaults to the penultimate sealed round."),
    after: int | None = typer.Argument(None, min=1, help="Later round. Defaults to the latest sealed round."),
    json_output: bool = typer.Option(False, "--json", help="Emit the comparison with exact seal and evidence IDs."),
) -> None:
    """Compare two sealed rounds without reopening evidence sources or calling a model."""
    try:
        typer.echo(_round_diff(council_id, before, after, json_output))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _compare_saved_decisions(selections, json_output):
    from wairu.sessions.council_comparison import format_council_comparison, read_council_comparison

    report = read_council_comparison(default_journal(), str(Path.cwd().resolve()), selections)
    return json.dumps(report, ensure_ascii=True, indent=2) if json_output else format_council_comparison(report)


@app.command("compare")
def compare_decisions(
    selections: list[str] = typer.Argument(..., help="Two to four COUNCIL_ID or COUNCIL_ID@ROUND selectors."),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Compare sealed decisions, recorded inputs, usage, and dissent across runs."""
    try:
        typer.echo(_compare_saved_decisions(selections, json_output))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _rank_ballots(council_id, order, expect, note, session, json_output, *, conversation=None):
    from wairu.sessions.council_ranking import council_ballot_ranking, format_council_ballot_ranking

    if conversation is not None:
        addresses = {conversation.session_id, getattr(conversation, "llmcore_session_id", None)} - {None}
        if session is not None and session not in addresses:
            raise ValueError("The current conversation owns this terminal's ranking actions")
    else:
        addresses = {session} if session is not None else set()
    owners = {*addresses, *(f"session/{ident}" for ident in addresses)} if addresses else {"operator", "local-cli"}
    report = council_ballot_ranking(
        default_journal(), str(Path.cwd().resolve()), council_id,
        owners=owners, order=order, expect=expect, note=note,
    )
    if json_output:
        return json.dumps(report, ensure_ascii=True, indent=2)
    command = "/council rank" if conversation is not None else "wairu council rank"
    if session and conversation is None:
        command += " --session " + shlex.quote(session)
    return format_council_ballot_ranking(report, command)


@app.command("rank")
def rank_ballots(
    council_id: str,
    order: str | None = typer.Option(None, "--order", help="Submit the ballot labels in order, such as B,A,C."),
    expect: str | None = typer.Option(None, "--expect", help="Digest from the reviewed blind preview."),
    note: str | None = typer.Option(None, "--note", help="Save an optional note with the ranking."),
    session: str | None = typer.Option(None, "--session", help="Owning conversation for a session council."),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Review independent ballots anonymously and reveal authors after ranking."""
    try:
        typer.echo(_rank_ballots(council_id, order, expect, note, session, json_output))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


class MemoFormat(str, Enum):
    markdown = "markdown"
    json = "json"


def _memo_output(journal, workspace, council_id, output_format, shareable, retain_artifacts=False):
    report = read_council_memo(journal, workspace, council_id, shareable=shareable)
    if not retain_artifacts:
        text = (json.dumps(report, ensure_ascii=True, indent=2) if output_format == MemoFormat.json
                else format_council_memo(report))
        return text, None

    from wairu.sessions.produced_artifacts import ProducedArtifact, publish_artifact_batch

    label = "Shareable council memo" if shareable else "Council memo"
    label += f" · {report['sha256'][:8]}"
    markdown = format_council_memo(report)
    structured = json.dumps(report, ensure_ascii=True, indent=2)
    catalog, _ = publish_artifact_batch(
        journal, workspace, uuid.UUID(council_id).hex, kind="decision",
        outputs=(
            ProducedArtifact(label, "text/markdown", (markdown + "\n").encode()),
            ProducedArtifact(f"{label} (JSON)", "application/json", (structured + "\n").encode()),
        ),
    )
    return (structured if output_format == MemoFormat.json else markdown), catalog


def _memo_catalog_message(catalog):
    return f"Retained council memo in Markdown and JSON · /artifacts decision {catalog}"


@app.command("memo")
def export_memo(
    council_id: str,
    output_format: MemoFormat = typer.Option(MemoFormat.markdown, "--format"),
    shareable: bool = typer.Option(False, "--shareable", help="Use numbered seats, choices and evidence references."),
    retain_artifacts: bool = typer.Option(False, "--retain-artifacts", help="Keep both formats in the workspace catalog."),
) -> None:
    """Export a closed Council memo as Markdown or JSON."""
    try:
        text, catalog = _memo_output(default_journal(), str(Path.cwd().resolve()), council_id, output_format,
                                     shareable, retain_artifacts)
        if catalog is not None:
            typer.echo(_memo_catalog_message(catalog), err=True)
        typer.echo(text)
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _ballots_output(journal, workspace, council_id, seat, round_number, json_output):
    from wairu.sessions.council_memo import format_council_ballots, read_council_ballots

    report = read_council_ballots(journal, workspace, council_id, round_number=round_number, seat=seat)
    return json.dumps(report, ensure_ascii=True, indent=2) if json_output else format_council_ballots(report)


@app.command("ballots")
def ballots(
    council_id: str,
    seat: str | None = typer.Argument(None, help="Exact seat name or number. Omit to show all seats."),
    round_number: int | None = typer.Option(None, "--round", min=1, help="Defaults to the latest sealed round."),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Inspect the saved ballots and receipt links for a sealed round."""
    try:
        typer.echo(_ballots_output(default_journal(), str(Path.cwd().resolve()), council_id, seat, round_number, json_output))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


async def audit_ballot(
    council_id, seat, reviewer, *, number=None, budget=None, guarded_stream=False,
    seat_seconds=120, max_output_tokens=None, structured_ballots=None, preview_only=False,
    trace_file=None, config=None, grimoire=None, session=None,
):
    from wairu.sessions.council_ballot_audit import OPTIONS, QUESTION, SCHEMA, prepare_ballot_audit

    if guarded_stream and not budget:
        raise ValueError("Guarded ballot review requires a budget")
    [auditor] = parse_seats([f"auditor={reviewer}"], minimum=1)
    if auditor.pool_name or auditor.engine != "lite":
        raise ValueError("Choose one direct reviewer route for the ballot audit")
    owner = review_owner(session)
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    origin, evidence, sources = await asyncio.to_thread(
        prepare_ballot_audit, journal, workspace, council_id, seat, number, auditor.name, owner=owner,
    )
    audit = contract_digest({
        "schema": SCHEMA, "origin": origin, "route": auditor.route_spec, "budget": budget,
        "guarded_stream": guarded_stream, "seat_seconds": seat_seconds, "max_output_tokens": max_output_tokens,
        "structured_ballots": structured_ballots,
    })[:32]
    if preview_only:
        return {
            "council_id": audit, "audit_of": origin, "reviewer": auditor.target,
            "sources": preview_evidence(None, sources)["sources"], "budget_id": budget,
        }
    writer = JournalWriter(journal, workspace, owner, "council", audit)
    with writer.claim():
        if await asyncio.to_thread(_has_council, writer):
            saved = await asyncio.to_thread(CouncilReview.read, writer)
            saved.require_owner(owner)
            if (saved.opened.get("review_evidence") != evidence
                    or saved.opened.get("source_packet", {}).get("sha256") != sources["sha256"]):
                raise ValueError("The recorded ballot audit differs from its original evidence")
            report = saved.inspect()
        else:
            report = await _drive(
                session, config, grimoire, [auditor], writer, trace_file,
                trace_context=trace_file is not None, trace_http=trace_file is not None,
                question=QUESTION, options=list(OPTIONS), rounds=1, seat_seconds=seat_seconds,
                source_packet=sources, evidence=evidence, order="fixed", budget_id=budget,
                ballot_audit_seat=origin["seat"],
                guarded_stream=guarded_stream, max_output_tokens=max_output_tokens,
                require_citations=True, line_citations=True, structured_ballots=structured_ballots,
                quorum={"minimum_votes": 1, "minimum_model_identities": 1, "minimum_serving_routes": 1},
            )
    return {**report, "audit_of": origin}


@app.command("audit")
def audit(
    ctx: typer.Context,
    council_id: str,
    seat: str,
    reviewer: str = typer.Option(..., "--reviewer", help="Use INSTANCE:MODEL with optional reasoning effort."),
    number: int | None = typer.Option(None, "--round", min=1, help="Defaults to the latest sealed round."),
    budget: str | None = typer.Option(None, "--budget", help="Use a named budget for the separate audit request."),
    guarded_stream: bool = typer.Option(False, "--guarded-stream"),
    seat_seconds: int = typer.Option(120, "--seat-timeout", min=1),
    max_output_tokens: int | None = typer.Option(None, "--max-output-tokens", min=1),
    structured_ballots: bool | None = typer.Option(None, "--structured-ballots/--prompt-ballots"),
    preview_only: bool = typer.Option(False, "--preview", help="Show the scope and reviewer without dispatch."),
    trace_file: Path | None = typer.Option(None, "--trace-file"),
) -> None:
    """Review one sealed vote against the passages it cited."""
    config = ctx.obj or {}
    try:
        report = asyncio.run(audit_ballot(
            **ctx.params, config=config.get("config_path"),
            grimoire=config.get("early_config", {}).get("wairu", {}).get("grimoire", {}),
        ))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not preview_only:
        raise typer.Exit(council_exit_code(report))


def _audits_output(journal, workspace, council_id, round_number, seat, json_output):
    from wairu.sessions.council_ballot_audit import read_ballot_audits

    rows = read_ballot_audits(journal, workspace, council_id, round_number=round_number, seat=seat)
    if json_output:
        return json.dumps(rows, ensure_ascii=True, indent=2)
    return "\n".join(
        f"{row['council_id']} · round {row['round']} · {row['seat'] or 'seat unassigned'} · "
        f"{row['verdict'] or row['status']}" for row in rows
    ) or "No recorded ballot audits."


@app.command("audits")
def audits(
    council_id: str,
    round_number: int | None = typer.Option(None, "--round", min=1, help="Only show audits of this sealed round."),
    seat: str | None = typer.Option(None, "--seat", help="Only show audits linked to this seat."),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Find recorded audits of this Council's sealed ballots."""
    try:
        typer.echo(_audits_output(default_journal(), str(Path.cwd().resolve()), council_id, round_number, seat, json_output))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _discussion_text(journal, workspace, council_id, session, focus, *, owning_session=None):
    if owning_session is not None and session not in (None, owning_session):
        raise ValueError("Use the current conversation for the latest council decision.")
    memo = read_council_memo(journal, workspace, council_id, conversation=owning_session or session)
    return format_council_discussion(memo, focus)


@app.command("discuss")
def discuss_memo(
    council_id: str = typer.Argument("latest", help="Closed council ID, or latest in a conversation."),
    session: str | None = typer.Option(None, "--session", help="Conversation used by latest."),
    focus: str | None = typer.Option(None, "--focus", help="Question to put before the quoted decision."),
) -> None:
    """Prepare an editable chat prompt from a sealed council decision."""
    try:
        typer.echo(_discussion_text(default_journal(), str(Path.cwd().resolve()), council_id, session, focus))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _workspace_plan(council_id, session, option, at, plan_at, *, owning_session=None):
    if owning_session is not None and session not in (None, owning_session):
        raise ValueError("Use the current session as the destination for a council plan")
    return council_plan(default_journal(), str(Path.cwd().resolve()), owning_session or session, council_id,
                        option=option, at=at, plan_at=plan_at)


@app.command("plan")
def plan_from_memo(
    council_id: str,
    session: str | None = typer.Option(None, "--session", help="Destination Wairu session."),
    option: str | None = typer.Option(None, "--option", help="Choose an option from the sealed brief."),
    at: int | None = typer.Option(None, "--at", min=1, help="Publish using the reviewed council memo sequence."),
    plan_at: int | None = typer.Option(None, "--plan-at", min=0, help="Compare the destination plan cursor before replacing it."),
) -> None:
    """Preview a closed council memo as a plan, or publish it for operator review."""
    try:
        result = _workspace_plan(council_id, session, option, at, plan_at)
        typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def format_council_plan(result):
    from wairu.sessions.session_plans import format_plan

    if result["state"] == "review":
        return result["markdown"] + "\n" + format_plan({**result, "markdown": ""})
    if result["state"] != "preview":
        return format_plan(result)
    source = result["council"]
    command = ["/council", "plan", source["id"], "--at", str(source["memo_seq"])]
    if source["option"] != source["recommendation"]:
        command.extend(("--option", source["option"]))
    command.extend(("--plan-at", str(result["plan_at"])))
    if all(arg.isprintable() for arg in command):
        return result["markdown"] + "\nStage for plan review · " + shlex.join(command)
    return result["markdown"] + "\nPlan review arguments (JSON) · " + json.dumps(command, ensure_ascii=True)


async def council_plan_command(args, session_id):
    _, context = _council_context(["plan", *shlex.split(args)])
    with context:
        return await asyncio.to_thread(_workspace_plan, **context.params, owning_session=session_id)


def _workspace_usage(council_id: str, number: int | None, details: bool) -> dict:
    return read_council_usage(default_journal(), str(Path.cwd().resolve()), council_id, number=number, details=details)


@app.command("usage")
def usage(
    council_id: str,
    number: int | None = typer.Option(None, "--round", min=1),
    details: bool = typer.Option(False, "--attempts", help="Include individual metered attempts and recorded requests."),
) -> None:
    """Inspect local spend and known token usage for one recorded council."""
    try:
        typer.echo(json.dumps(_workspace_usage(council_id, number, details), ensure_ascii=False, indent=2))
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _workspace_polls(parent: str) -> list[dict]:
    return list_polls(default_journal(), str(Path.cwd().resolve()), parent)


@app.command("polls")
def polls(parent: str) -> None:
    """List named follow-up polls linked to a recorded parent council."""
    try:
        typer.echo(json.dumps(_workspace_polls(parent), ensure_ascii=False, indent=2))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _workspace_requests(council_id: str) -> list[dict]:
    return read_requests(default_journal(), str(Path.cwd().resolve()), council_id)


@app.command("requests")
def requests(council_id: str) -> None:
    """List sealed evidence requests and the outcomes of linked polls."""
    try:
        typer.echo(json.dumps(_workspace_requests(council_id), ensure_ascii=False, indent=2))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _workspace_workgroups(parent: str, name: str | None = None, revision: int | None = None):
    return read_workgroups(default_journal(), str(Path.cwd().resolve()), parent, name, revision)


@app.command("workgroups")
def workgroups(
    parent: str,
    name: str | None = typer.Argument(None),
    revision: int | None = typer.Option(None, "--revision", min=1),
) -> None:
    """Read appointed workgroups or inspect a saved revision."""
    try:
        typer.echo(json.dumps(_workspace_workgroups(parent, name, revision), ensure_ascii=False, indent=2))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


async def appoint_workgroup(
    *, parent, name, member, invite, seat_role, budget, expect_revision, config=None, grimoire=None, session=None,
):
    from llmcore.exceptions import LLMCoreError

    from wairu.sessions.spending import BudgetLedger, council_budget_output_limit, require_guarded_chat

    journal, workspace = default_journal(), str(Path.cwd().resolve())
    draft, members, invited = await asyncio.to_thread(
        prepare_workgroup, journal, workspace, parent, name, member, invite, budget, expect_revision,
    )
    selectors = seat_roles(seat_role, invited)
    roles = dict(draft["roles"])
    limit = None
    if draft["budget"]:
        balance = await asyncio.to_thread(BudgetLedger(journal, workspace).status, draft["budget"])
        limit = min(1200, council_budget_output_limit(balance))
    if invited:
        llm = getattr(session, "_llmcore", None)
        owned = llm is None
        runtime = session._require_grimoire_runtime() if session is not None else build_grimoire_runtime(grimoire or {})
        if selectors:
            base = voter_system(runtime, "previous-round", evidence_requests=True)
            for seat, row in voter_roles(runtime, selectors, base).items():
                roles[seat] = recorded_role_selector(row)
        try:
            if owned:
                first = next((seat for seat in invited if seat.provider), invited[0])
                llm = await _create_seat_client(config, first, runtime)
            if limit is not None:
                require_guarded_chat(llm, stream=draft["guarded_stream"])
            invited, _, preview = council_roster(
                llm, invited, None, 1, draft["budget"], limit,
                guarded_stream=draft["guarded_stream"], bind_destinations=limit is not None,
                live_efforts=await council_effort_catalogs(llm, invited),
            )
            if limit is not None and preview["one_attempt_total_nusd"] is None:
                raise ValueError("Budgeted workgroup invitations need model pricing in llmcore")
        except LLMCoreError as exc:
            raise ValueError(str(exc)) from exc
        finally:
            if owned and llm is not None:
                await llm.close()
    return await asyncio.to_thread(
        save_workgroup, journal, workspace, draft, members + invited, roles, expect_revision,
    )


@app.command("workgroup")
def workgroup(
    ctx: typer.Context,
    parent: str,
    name: str,
    member: list[str] = typer.Option([], "--member", help="Keep a voting seat from the parent roster."),
    invite: list[str] = typer.Option([], "--invite", help="Appoint a new NAME=PROVIDER/MODEL or NAME=pool:NAME."),
    seat_role: list[str] = typer.Option([], "--seat-role", help="Bind a Grimoire role to one invited seat."),
    budget: str | None = typer.Option(None, "--budget", help="Share this budget across the group's polls."),
    expect_revision: int = typer.Option(0, "--expect-revision", min=0, help="Current revision. Omit when creating."),
) -> None:
    """Appoint a complete electorate for future polls of a sealed council."""
    config = ctx.obj or {}
    try:
        report = asyncio.run(appoint_workgroup(
            **ctx.params, config=config.get("config_path"),
            grimoire=config.get("early_config", {}).get("wairu", {}).get("grimoire", {}),
        ))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))


async def poll_options(
    *, parent, name, question, question_file, option, voter, reuse_evidence=False, budget=None,
    answer_request=None, cite=None, cite_read=None, cite_index=None, cite_search=None, source_ref=None,
    source_workspace=False, workgroup=None, preview_only=False, expected_plan=None, trace_file=None,
    config=None, grimoire=None, session=None, cite_json=None, cite_receipt=None,
):
    if (question_file is None) == (question is None):
        raise ValueError("Supply one of --question or --question-file")
    if question_file is not None:
        question = await asyncio.to_thread(read_poll_question, question_file)
    question, options = question.strip(), [value.strip() for value in option]
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    plan, seats, packet = await scan_evidence_in_thread(
        prepare_poll, journal, workspace, parent, name, question, options, voter,
        reuse_evidence=reuse_evidence, budget=budget, answer_request=answer_request,
        cite=cite, cite_read=cite_read, cite_index=cite_index, cite_search=cite_search,
        cite_json=cite_json, cite_receipt=cite_receipt,
        source_ref=source_ref, source_workspace=source_workspace, workgroup=workgroup,
        config_path=config if config is not None else getattr(session, "config_path", None),
    )
    if expected_plan is not None and expected_plan != plan["sha256"]:
        raise ValueError("The named poll differs from its preview. Run --preview again.")
    child = poll_id(plan["parent"], plan["name"])
    required_rationale = (packet or {}).get("required_rationale")
    require_citations = bool(required_rationale or plan.get("citation_policy"))
    if require_citations:
        from wairu.sessions.council_sources import require_citation_sources

        require_citation_sources(packet, (seat.name for seat in seats))
    if preview_only:
        return {"council_id": child, "poll": plan, "question": question, "options": options,
                "source_grants": packet["seats"] if packet else {},
                **({"required_rationale": required_rationale} if required_rationale else {})}
    owner = review_owner(session)
    writer = JournalWriter(journal, workspace, owner, "council", child)
    with writer.claim():
        if await asyncio.to_thread(_has_council, writer):
            saved = await asyncio.to_thread(CouncilReview.read, writer)
            if saved.opened.get("poll") != plan:
                raise ValueError("This poll name already has a different frozen question, electorate, or evidence")
            return saved.inspect()
        return await _drive(
            session, config, grimoire, seats, writer, trace_file,
            question=question, options=options, seat_seconds=plan["seat_seconds"], rounds=1, evidence=None,
            source_packet=packet, budget_id=plan["budget"], role_selectors=plan["roles"],
            guarded_stream=plan["guarded_stream"], order="fixed", poll=plan, evidence_requests=True,
            require_citations=require_citations, line_citations=plan.get("line_citations"),
        )


@app.command("poll")
def poll(
    ctx: typer.Context,
    parent: str,
    name: str,
    question: str | None = typer.Option(None, "--question"),
    question_file: Path | None = typer.Option(None, "--question-file", exists=True, dir_okay=False),
    option: list[str] = typer.Option(..., "--option", help="Decision option. Repeat for each choice."),
    voter: list[str] = typer.Option([], "--voter", help="One seat from the parent roster. Defaults to all voting seats."),
    workgroup: str | None = typer.Option(None, "--workgroup", help="Use the current revision of an appointed workgroup."),
    reuse_evidence: bool = typer.Option(False, "--reuse-evidence", help="Keep the selected seats' original passage grants."),
    answer_request: str | None = typer.Option(None, "--answer-request", help="Link a sealed evidence request from the parent."),
    cite: list[str] = typer.Option([], "--cite", help="Send SEAT=PATH:FIRST-LAST from the selected revision."),
    cite_json: list[str] = typer.Option([], "--cite-json", help="Send SEAT=PATH#POINTER from a JSON source."),
    cite_read: list[str] = typer.Option([], "--cite-read", help="Grant SEAT=BATCH/READ_ID from a verified worker read."),
    cite_index: list[str] = typer.Option([], "--cite-index", help="Grant SEAT=INDEX_ID/CHUNK_ID from a registered index."),
    cite_search: list[str] = typer.Option([], "--cite-search", help="Grant SEAT=SEARCH_ID/RANK from a ranked search."),
    cite_receipt: list[str] = typer.Option([], "--cite-receipt",
        help=f"Grant an exact code hit (SEAT=PATH#RANK or SEAT=swarm:BATCH/TURN/RESULT#RANK) "
             f"or a research passage or finding ({RESEARCH_SELECTOR})."),
    source_ref: str | None = typer.Option(None, "--source-ref", help="Require one Git revision. Otherwise use recorded commits or HEAD."),
    source_workspace: bool = typer.Option(False, "--source-workspace", help="Cite exact bytes from the working copy."),
    budget: str | None = typer.Option(None, "--budget", help="Use this budget. Defaults to the parent's shared budget."),
    preview_only: bool = typer.Option(False, "--preview", help="Display the frozen plan without opening a poll."),
    expected_plan: str | None = typer.Option(None, "--expect-plan", help="Require the plan digest from preview."),
    trace_file: Path | None = typer.Option(None, "--trace-file", help="Record a metadata-only trace for a new poll."),
) -> None:
    """Open a named, independent follow-up vote with frozen eligibility."""
    config = ctx.obj or {}
    try:
        report = asyncio.run(poll_options(
            **ctx.params, config=config.get("config_path"),
            grimoire=config.get("early_config", {}).get("wairu", {}).get("grimoire", {}),
        ))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if report.get("status") in {"advisory", "unresolved"}:
        raise typer.Exit(council_exit_code(report))


def _preset_rows(section: dict, selector: str | None, configured: dict, effective) -> list[dict]:
    names = [selector] if selector is not None else preset_names(section)
    rows = []
    for name in names:
        preset = resolve_preset(section, name)
        view = preset.snapshot()
        if origins := preset_sources(preset, configured, effective):
            view["preset_sources"] = origins
        rows.append(view)
    return rows


@app.command("presets")
def presets(
    ctx: typer.Context, name: str | None = typer.Argument(None),
    forget: str | None = typer.Option(None, "--forget", help="Remove a locally saved roster by name."),
) -> None:
    """Inspect configured council rosters and their digests without a model call."""
    try:
        cfg = ctx.obj or {}
        profile = cfg.get("config_path")
        if forget is not None:
            if name is not None:
                raise ValueError("Use NAME or --forget NAME.")
            forget_council_preset(profile, forget)
            typer.echo(json.dumps({"forgotten": forget}))
        else:
            from wairu.config.resolver import resolve_config

            effective = resolve_config(profile, track_provenance=True)
            section = effective.values.get("wairu", {}).get("council", {})
            rows = _preset_rows(council_presets_for_profile(profile, section), name, section, effective)
            typer.echo(json.dumps(rows, indent=2))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _preview_memory(profile, preset, question, details):
    from wairu.config.resolver import resolve_config
    from wairu.sessions.council_memory import preview_council_memory

    settings = resolve_config(profile, scope="runtime").values.get("wairu", {})
    section = council_presets_for_profile(profile, settings.get("council", {}))
    selected = resolve_preset(section, preset)
    runtime = build_grimoire_runtime(settings.get("grimoire", {}))
    return preview_council_memory(default_journal(), str(Path.cwd().resolve()), selected, runtime, question,
                                  details=details)


@app.command("preview-memory")
def preview_memory(
    ctx: typer.Context,
    preset: str = typer.Argument(..., help="Private consultation preset NAME or NAME@SHA256."),
    question: str = typer.Argument(..., help="The question to ask the Council."),
    details: int = typer.Option(0, "--details", min=0, help="Maximum omitted lesson IDs to show per seat."),
) -> None:
    """Preview private lesson selection locally for each trained Council seat."""
    try:
        report = _preview_memory((ctx.obj or {}).get("config_path"), preset, question, details)
        typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _role_info(runtime, role_id, *, personas=False):
    if personas:
        if role_id is not None:
            raise ValueError("Use --personas to list persona seats or a selector to inspect one")
        return persona_voter_catalog(runtime)
    if role_id is None:
        return role_catalog(runtime)
    base = runtime.render_system(BASE_SPELL)
    return {"ballot_instructions": base, **bind_voter(runtime, role_id, base)}


@app.command("roles")
def roles(
    ctx: typer.Context, role_id: str | None = typer.Argument(None),
    personas: bool = typer.Option(False, "--personas", help="List persona revisions with Council voting roles."),
) -> None:
    """List eligible voting roles or inspect the exact instructions of one role."""
    try:
        section = (ctx.obj or {}).get("early_config", {}).get("wairu", {}).get("grimoire", {})
        runtime = build_grimoire_runtime(section)
        typer.echo(json.dumps(_role_info(runtime, role_id, personas=personas), ensure_ascii=False, indent=2))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


async def preview_roster(
    llm, seats, moderator, rounds, budget, *, runtime=None, selectors=None, guarded_stream=False, workspace=None,
    bind_destinations=None, order="concurrent", knowledge="previous-round", journal=None, evidence_requests=False,
    decision_method=None, quorum=None, require_citations=False, generation_policy=None,
    max_parallel=LEGACY_COUNCIL_PARALLEL, consultation=False, sourced_consultation=False, seat_memory=None,
    require_source_citations=False, required_rationale=None,
):
    from wairu.sessions.council import prepare_managed_council
    from wairu.sessions.spending import BudgetLedger, council_budget_output_limit, require_guarded_chat

    limit = generation_policy["max_output_tokens"] if generation_policy else None
    available = workspace_limit = None
    if guarded_stream and not budget:
        raise ValueError("Guarded council streaming requires --budget")
    if budget:
        require_guarded_chat(llm, stream=guarded_stream, scheduled=guarded_stream)
        ledger = BudgetLedger(journal or default_journal(), workspace or str(Path.cwd().resolve()))
        balance = await asyncio.to_thread(ledger.status, budget)
        available = balance["available"]
        workspace_limit = council_budget_output_limit(balance)
        seats, moderator, limit = await prepare_managed_council(
            llm, seats, moderator, workspace_limit, requested_limit=limit,
            structured_ballots=(generation_policy or {}).get("structured_ballots", False),
        )
    base = (voter_system(runtime, knowledge, evidence_requests=evidence_requests, decision_method=decision_method,
                         require_citations=require_citations,
                         line_citations=(generation_policy or {}).get("line_citations", False), consultation=consultation,
                         sourced_consultation=sourced_consultation, require_source_citations=require_source_citations)
            if selectors or decision_method else None)
    roles = voter_roles(runtime, selectors, base) if selectors else {}
    if seat_memory:
        if not consultation or not budget:
            raise ValueError("A preset with owner-taught memory requires a budgeted private consultation.")
        from wairu.sessions.council_memory import check_council_memory_spaces

        await asyncio.to_thread(
            check_council_memory_spaces, ledger.journal, ledger.workspace, seat_memory, roles,
        )
    decision_prompts = None
    if decision_method:
        decision_prompts = reviewer_prompts_digest(base, facilitator_system(runtime, order) if moderator else None)
    _, _, preview = reviewed_council_roster(
        llm, seats, moderator, rounds, budget, limit, roles=roles, guarded_stream=guarded_stream,
        bind_destinations=bind_destinations, order=order, knowledge=knowledge,
        evidence_requests=evidence_requests, decision_method=decision_method, decision_prompts_sha256=decision_prompts,
        quorum=quorum, live_efforts=await council_effort_catalogs(llm, seats, moderator), require_citations=require_citations,
        generation_policy=generation_policy, workspace_output_limit=workspace_limit,
        max_parallel=max_parallel, required_rationale=required_rationale,
    )
    if roles:
        preview["ballot_instructions"] = base
    return {**preview, "available_nusd": available}


async def pin_worktree_review(selector: str, budget: str, ctx: dict) -> dict:
    """Preview the operator's preset and freeze the roster and prompt identities."""
    config = ctx.get("early_config", {}).get("wairu", {})
    section = await asyncio.to_thread(council_presets_for_profile, ctx.get("config_path"), config.get("council", {}))
    selected = resolve_preset(section, selector)
    runtime = build_grimoire_runtime(config.get("grimoire", {}))
    workspace = str(Path.cwd().resolve())
    llm = await _create_seat_client(ctx.get("config_path"), selected.seats[0], runtime)
    try:
        preview = await preview_roster(
            llm, selected.seats, selected.facilitator, selected.rounds, budget, runtime=runtime,
            selectors=selected.roles, guarded_stream=True, workspace=workspace, bind_destinations=True,
            order=selected.order, knowledge=selected.knowledge, quorum=selected.quorum,
        )
        if preview["one_attempt_total_nusd"] is None:
            raise ValueError("Pinned worktree review requires a quote for every seat")
        prompts = _worktree_prompts(runtime, selected.facilitator, selected.knowledge, selected.order)
        return reviewer_profile(selected.snapshot(), preview["sha256"], prompts, workspace, budget)
    finally:
        await llm.close()


def _worktree_prompts(runtime, facilitator, knowledge, order) -> str:
    return reviewer_prompts_digest(
        voter_system(runtime, knowledge),
        facilitator_system(runtime, order) if facilitator else None,
    )


async def consult_options(
    *,
    question_file: Path | str | None,
    question: str | None,
    seat: list[str],
    option: list[str],
    seat_seconds: int,
    rounds: int | None,
    record: bool,
    facilitator: str | None,
    budget: str | None,
    swarm: str | None,
    member: list[int],
    config: Path | None = None,
    grimoire: dict | None = None,
    session: REPLSession | None = None,
    preset: str | CouncilPreset | None = None,
    council_config: dict | None = None,
    trace_file: Path | None = None,
    trace_context: bool = False,
    trace_http: bool = False,
    trace_http_bodies: int | None = None,
    review_between_rounds: bool = False,
    cite: list[str] | None = None,
    required_cite: list[str] | None = None,
    cite_json: list[str] | None = None,
    cite_read: list[str] | None = None,
    cite_required_reads: list[str] | None = None,
    cite_finding: list[str] | None = None,
    swarm_passages_only: bool = False,
    cite_index: list[str] | None = None,
    cite_search: list[str] | None = None,
    cite_receipt: list[str] | None = None,
    source_ref: str | None = None,
    source_workspace: bool = False,
    require_citations: bool = False,
    preview_only: bool = False,
    expected_roster: str | None = None,
    expected_evidence: str | None = None,
    seat_role: list[str] | None = None,
    guarded_stream: bool = False,
    worktree: str | None = None,
    worktree_base: str | None = None,
    worktree_head: str | None = None,
    worktree_focus_paths: list[str] | None = None,
    verification: list[int] | None = None,
    order: str | None = None,
    knowledge: str | None = None,
    evidence_requests: bool = False,
    decision_method: str | None = None,
    blind_swarm: bool = False,
    finding: list[str] | None = None,
    swarm_edit: str | None = None,
    spec_draft: str | None = None,
    swarm_draft: str | None = None,
    repair_only: bool = False,
    draft_paths: list[str] | None = None,
    minimum_votes: int | None = None,
    required_seat: list[str] | None = None,
    minimum_serving_routes: int | None = None,
    minimum_model_identities: int | None = None,
    max_output_tokens: int | None = None,
    count_reasoning_tokens: bool | None = None,
    reasoning_tokens: int | None = None,
    output_budget_fit: str | None = None,
    context_preflight: bool | None = None,
    structured_ballots: bool | None = None,
    line_citations: bool | None = None,
    prior_ballot_field_bytes: int | None = None,
    peer_ballot_field_bytes: int | None = None,
    facilitator_ballot_field_bytes: int | None = None,
    shared_ballot_budget_bytes: int | None = None,
    ballot_field_chars: int | None = None,
    ballot_max_citations: int | None = None,
    include_prior_citation_feedback: bool | None = None,
    include_prior_output_feedback: bool | None = None,
    enforce_output_budget: bool | None = None,
    stop_on_transport_failure: bool | None = None,
    stop_after_stable_rounds: int | None = None,
    hold_read_timeouts: bool | None = None,
    max_parallel: int | None = None,
    private_call: PrivateCouncilCall | None = None,
    consultation: dict | None = None,
    private_source_packet: dict | None = None,
    private_generation_policy: dict | None = None,
    role_runtime: GrimoireRuntime | None = None,
    require_recommendation: bool = False,
    profile_snapshot=None,
) -> dict:
    from wairu.sessions.council import council_generation_policy

    require_citations = require_citations or bool(required_cite)
    if private_generation_policy is not None and private_call is None:
        raise ValueError("Saved private generation settings require an approved parent invocation")
    if consultation is not None and required_cite:
        raise ValueError("Required rationale passages apply to Council ballots")
    worktrees = None
    policy = None
    custom_quorum = {
        **({"minimum_votes": minimum_votes} if minimum_votes is not None else {}),
        **({"required_seats": required_seat} if required_seat else {}),
        **({"minimum_serving_routes": minimum_serving_routes} if minimum_serving_routes is not None else {}),
        **({"minimum_model_identities": minimum_model_identities} if minimum_model_identities is not None else {}),
    }
    if custom_quorum and preset is not None:
        raise ValueError("A preset supplies its quorum. Omit --preset to set an explicit quorum.")
    if custom_quorum and decision_method is not None:
        raise ValueError("A decision method supplies its quorum. Omit --method to set an explicit quorum.")
    if decision_method is not None and (preset or worktree is not None or review_between_rounds or order or knowledge):
        raise ValueError("A decision method supplies its own stages and order. Supply explicit seats and options.")
    if blind_swarm and not (swarm or finding):
        raise ValueError("--blind-swarm requires --swarm-evidence or a qualified --finding")
    if finding and (not blind_swarm or member):
        raise ValueError("Use --finding with --blind-swarm and without --member.")
    if cite_required_reads and not blind_swarm:
        raise ValueError("--cite-required-reads requires --blind-swarm and a selected finding.")
    if cite_finding and not blind_swarm:
        raise ValueError("--cite-finding requires --blind-swarm and a selected finding.")
    if swarm_passages_only and (not blind_swarm or not (cite_required_reads or cite_finding)):
        raise ValueError("--swarm-passages-only requires --blind-swarm with --cite-finding or --cite-required-reads.")
    draft_selector = spec_draft if spec_draft is not None else swarm_draft
    if ((spec_draft is not None and swarm_draft is not None)
            or (draft_selector is not None and (swarm or finding or worktree or swarm_edit))
            or (swarm_draft is not None and member)):
        raise ValueError("Choose one verified draft or another swarm or worktree evidence source.")
    if repair_only and not swarm_draft:
        raise ValueError("--repair-only requires --swarm-draft and a verified repair.")
    if draft_paths and not swarm_draft:
        raise ValueError("--draft-path requires --swarm-draft.")
    if swarm_edit and (swarm or finding or worktree):
        raise ValueError("Choose a recorded swarm edit, swarm findings, or a verified worktree candidate.")
    if trace_context and (trace_file is None or preview_only):
        raise ValueError("--trace-context requires a traced council run")
    if trace_http and (trace_file is None or preview_only):
        raise ValueError("--trace-http requires a traced council run")
    if trace_http_bodies is not None and (trace_file is None or preview_only):
        raise ValueError("--trace-http-bodies requires a traced council run")
    if worktree is not None:
        if swarm or finding:
            raise ValueError("Choose either worktree or swarm evidence for the council")
        if (worktree_base is None) != (worktree_head is None) or (worktree_base is None and not preview_only):
            raise ValueError("--worktree requires --base and --head")
        from wairu.sessions.worktrees import Worktrees

        worktrees = await asyncio.to_thread(Worktrees, default_journal(), Path.cwd())
        policy = await asyncio.to_thread(worktrees.reviewer_profile, worktree)
        if policy:
            if any((question_file, question is not None, seat, option, preset, seat_role, rounds is not None,
                    order is not None, knowledge is not None, custom_quorum,
                    facilitator, budget, expected_roster, review_between_rounds, cite, cite_read, cite_index,
                    cite_search, cite_json, cite_receipt, source_ref, source_workspace, seat_seconds != 120,
                    evidence_requests, require_citations, worktree_focus_paths)):
                raise ValueError("The pinned reviewer profile supplies the roster, brief, sources and budget")
            budget, expected_roster = policy["budget"], policy["roster_sha256"]
            guarded_stream = True
        if option and tuple(option) != WORKTREE_REVIEW_OPTIONS:
            raise ValueError("A worktree council uses the approve and changes-requested options")
        option = list(WORKTREE_REVIEW_OPTIONS)
        if question is None and question_file is None:
            question = WORKTREE_REVIEW_QUESTION
    elif worktree_base is not None or worktree_head is not None or verification or worktree_focus_paths:
        raise ValueError("--base, --head, --verification and --worktree-focus require --worktree")
    if worktree_focus_paths and worktree_base is None:
        raise ValueError("--worktree-focus requires the exact --base and --head")
    if draft_selector is not None:
        from wairu.sessions.council_spec_draft import SPEC_DRAFT_QUESTION
        from wairu.sessions.council_swarm_draft import swarm_draft_question

        if option and tuple(option) != WORKTREE_REVIEW_OPTIONS:
            raise ValueError("A draft council uses the approve and changes-requested options")
        option = list(WORKTREE_REVIEW_OPTIONS)
        if question is None and question_file is None:
            if spec_draft is not None:
                question = SPEC_DRAFT_QUESTION
            else:
                question = swarm_draft_question(repair_only, scoped=bool(draft_paths))
    if (question_file is None) == (question is None):
        raise ValueError("Supply one of --question or --question-file.")
    if question_file is not None:
        question = await asyncio.to_thread(Path(question_file).read_text, encoding="utf-8")
    brief = (question or "").strip()
    options = [value.strip() for value in option]
    if consultation is not None:
        from wairu.sessions.council_consultation import valid_consultation

        if not brief or options or not valid_consultation(consultation) or not (private_call or preview_only):
            raise ValueError("A private consultation needs a recorded parent, a question and named deliverables")
    elif not brief or len(options) < 2 or not all(options) or len(set(options)) != len(options):
        raise ValueError("Provide a nonempty brief and at least two distinct nonempty options.")
    if member and not swarm:
        raise ValueError("--member requires --swarm-evidence")
    selected = None
    origins = None
    moderator = None
    if policy:
        selected = restore_preset(policy["preset"])
        seats, rounds, moderator = list(selected.seats), selected.rounds, selected.facilitator
    elif preset is not None:
        if seat_role:
            raise ValueError("--preset supplies seat roles as part of the roster")
        if seat or rounds is not None or facilitator is not None or order is not None or knowledge is not None:
            raise ValueError("--preset supplies the seats, rounds, facilitator, order and knowledge together")
        if isinstance(preset, CouncilPreset):
            if private_call is None:
                raise ValueError("A frozen private preset requires an approved parent effect")
            selected = preset
        else:
            profile = getattr(session, "config_path", None) if session is not None else config
            configured = council_config if council_config is not None else {}
            section = await asyncio.to_thread(
                council_presets_for_profile, profile, configured,
            )
            selected = resolve_preset(section, preset)
            origins = preset_sources(selected, configured, profile_snapshot)
        seats, rounds, moderator = list(selected.seats), selected.rounds, selected.facilitator
    else:
        seats = parse_seats(seat, minimum=1 if decision_method is not None else 2, settings=council_config)
        if decision_method is not None:
            fixed_rounds = method_rounds(decision_method, len(seats), facilitator is not None)
            if rounds is not None and rounds != fixed_rounds:
                raise ValueError(f"The {decision_method} method uses {fixed_rounds} rounds")
            rounds, order = fixed_rounds, "fixed"
        else:
            rounds = rounds if rounds is not None else 1
        if facilitator is not None:
            if rounds < 2:
                raise ValueError("--facilitator requires at least two rounds")
            moderator = Seat.from_spec("facilitator=" + facilitator)
    validate_council_rounds(rounds, council_config)
    order = selected.order if selected else council_order("concurrent" if order is None else order, moderator, rounds)
    knowledge = selected.knowledge if selected else council_knowledge(
        "previous-round" if knowledge is None else knowledge, order,
    )
    selectors = selected.roles if selected else seat_roles(seat_role or [], seats)
    if selected and selected.seat_memory and not consultation:
        raise ValueError("A preset with owner-taught memory requires private Council consultation mode.")
    focused_paths = worktree_focus(worktree_focus_paths or [], {voter.name for voter in seats})
    if selected is None and decision_method is None:
        defaults = configured_quorum_diversity({**(council_config or {}), **custom_quorum})
        custom_quorum = {**defaults, **custom_quorum}
    quorum = selected.quorum if selected else (
        council_quorum(custom_quorum, [voter.name for voter in seats]) if custom_quorum else None
    )
    pooled = any(s.pool_name for s in seats) or bool(moderator and moderator.pool_name)
    if review_between_rounds and rounds < 2:
        raise ValueError("Review between rounds requires at least two rounds")
    research_grants = any(research_receipt(spec) for spec in cite_receipt or ())
    code_receipt_grants = any(not research_receipt(spec) for spec in cite_receipt or ())
    if research_grants and blind_swarm:
        raise ValueError("Use a separate Council to review research receipts from an operator Swarm.")
    if code_receipt_grants and source_ref is not None:
        raise ValueError("Search receipts select verified working-tree bytes. Omit --source-ref.")
    file_passages = cite or required_cite or cite_read or cite_required_reads or cite_finding or cite_json
    if source_ref is not None and not file_passages:
        raise ValueError("--source-ref requires a file citation grant")
    if source_workspace and (source_ref is not None or not (file_passages or code_receipt_grants)):
        raise ValueError("Use --source-workspace with a file citation grant and without --source-ref")
    anonymous_sources = worktree_evidence = None
    evidence, source_budget = None, None
    required_reads = []
    checked_findings = []
    try:
        if swarm or finding:
            evidence, source_budget = await asyncio.to_thread(
                read_swarm_evidence, swarm, member, blind=blind_swarm, **({"saved": finding} if finding else {}),
                **({"passages_only": True} if swarm_passages_only else {}),
            )
        if swarm_edit:
            evidence, source_budget = await asyncio.to_thread(read_swarm_edit_evidence, swarm_edit)
            record = True
        if spec_draft is not None:
            evidence, source_budget = await asyncio.to_thread(read_spec_draft_evidence, spec_draft)
            record = True
        if swarm_draft is not None:
            evidence, source_budget = await asyncio.to_thread(
                read_swarm_draft_evidence, swarm_draft, repair_only=repair_only, paths=tuple(draft_paths or ()),
            )
            if draft_paths and file_passages and source_ref is None and not source_workspace:
                source_ref = evidence["draft"]["head"]
            record = True
        if blind_swarm:
            swarm_packet = evidence
            if cite_required_reads or cite_finding:
                required_reads, checked_findings = await asyncio.to_thread(
                    swarm_source_grants, evidence["members"], cite_required_reads, cite_finding,
                    {seat.name for seat in seats},
                )
            evidence, anonymous_sources = freeze_blind_swarm(evidence)
        if worktrees is not None and worktree_base is not None and (preview_only or expected_evidence is not None):
            worktree_evidence = await asyncio.to_thread(
                worktrees.council_packet, worktree, worktree_base, worktree_head, verification or [], pin=False,
                **({"focus": focused_paths} if focused_paths else {}),
            )
    except ValueError as exc:
        if expected_evidence is not None and (blind_swarm or swarm_edit or draft_selector is not None or worktree):
            raise CouncilEvidenceChanged(f"Council evidence changed since preview. {exc}") from exc
        raise
    if blind_swarm or swarm_edit or draft_selector is not None:
        budget = bind_swarm_budget(budget, source_budget)
    if guarded_stream and not budget:
        raise ValueError("--guarded-stream requires --budget")
    if pooled and not (budget and guarded_stream):
        raise ValueError("Council pools require --budget and --guarded-stream")
    source_packet = private_source_packet
    if private_source_packet is not None and (
        not consultation or file_passages or cite_index or cite_search or cite_receipt
    ):
        raise ValueError("The private Council uses its admitted source packet.")
    if file_passages or cite_index or cite_search or cite_receipt:
        try:
            source_packet = await scan_evidence_in_thread(
                freeze_evidence, cite, cite_read, cite_index, [s.name for s in seats], source_ref,
                cite_search=cite_search,
                cite_json=cite_json,
                cite_receipt=cite_receipt,
                required_reads=required_reads,
                checked_findings=checked_findings,
                required_cite=required_cite or (),
                workspace=source_workspace,
                config_path=config if config is not None else getattr(session, "config_path", None),
            )
        except ValueError as exc:
            if expected_evidence is not None and (cite_finding or research_grants):
                raise CouncilEvidenceChanged(f"Council evidence changed since preview. {exc}") from exc
            raise
    if decision_method is not None:
        validate_method_inputs(decision_method, source_packet, seats, moderator)
    evidence_preview = (
        preview_evidence(evidence, source_packet, blind_swarm=anonymous_sources, worktree=worktree_evidence)
        if (preview_only or expected_evidence is not None)
        and (evidence is not None or source_packet is not None or worktree_evidence is not None)
        else None
    )
    if expected_evidence is not None:
        if evidence_preview is None:
            raise ValueError("--expect-evidence requires council evidence")
        if (blind_swarm and not (cite_required_reads or cite_finding) and evidence_preview["sha256"] != expected_evidence
                and any("required_read_receipts" in row for row in swarm_packet["members"])):
            legacy = _legacy_selected_swarm_packet(swarm_packet, keep_sequences=True)
            legacy_evidence, legacy_sources = freeze_blind_swarm(legacy)
            approved = preview_evidence(legacy_evidence, source_packet, blind_swarm=legacy_sources)
            if approved["sha256"] == expected_evidence:
                evidence, anonymous_sources, evidence_preview = legacy_evidence, legacy_sources, approved
        if (blind_swarm and not finding and not (cite_required_reads or cite_finding)
                and evidence_preview["sha256"] != expected_evidence):
            # Preserve the wire IDs approved by older previews at either cursor.
            legacy = _legacy_selected_swarm_packet(swarm_packet)
            legacy_evidence, legacy_sources = freeze_blind_swarm(legacy)
            approved = preview_evidence(legacy_evidence, source_packet, blind_swarm=legacy_sources)
            if approved["sha256"] != expected_evidence:
                try:
                    legacy, legacy_budget = await asyncio.to_thread(read_swarm_evidence, swarm, member)
                    if legacy_budget == source_budget:
                        legacy_evidence, legacy_sources = freeze_blind_swarm(legacy)
                        approved = preview_evidence(legacy_evidence, source_packet, blind_swarm=legacy_sources)
                except ValueError:
                    pass
            if approved["sha256"] == expected_evidence:
                evidence, anonymous_sources, evidence_preview = legacy_evidence, legacy_sources, approved
        if evidence_preview["sha256"] != expected_evidence:
            raise CouncilEvidenceChanged("Council evidence changed since preview. Run --preview-roster again.")
    can_hold_read_timeouts = not (
        policy or budget or guarded_stream or private_call or decision_method or moderator or pooled
        or order != "concurrent" or any(item.engine == "darwin" for item in seats)
    )
    if hold_read_timeouts and not can_hold_read_timeouts:
        raise ValueError("Holding read timeouts requires a standalone recorded concurrent Lite Council without a shared budget")
    can_stop_stable = rounds > 1 and not (policy or private_call or consultation or review_between_rounds or decision_method)
    if stop_after_stable_rounds and not can_stop_stable:
        raise ValueError("Stable-round stopping requires an automatic recorded standalone voting council")
    if stop_after_stable_rounds is None and can_stop_stable:
        stop_after_stable_rounds = (council_config or {}).get("stop_after_stable_rounds", 0)
    generation_policy = None
    # Worktree review uses the token assumptions in its already pinned roster.
    if policy is None:
        max_parallel = council_parallelism(max_parallel, settings=council_config)
        generation_policy = private_generation_policy or council_generation_policy(
            max_output_tokens, count_reasoning_tokens, reasoning_tokens, context_preflight, structured_ballots,
            line_citations, settings=council_config, output_budget_fit=output_budget_fit,
            require_citations=require_citations, prior_ballot_field_bytes=prior_ballot_field_bytes,
            peer_ballot_field_bytes=peer_ballot_field_bytes, facilitator_ballot_field_bytes=facilitator_ballot_field_bytes,
            shared_ballot_budget_bytes=shared_ballot_budget_bytes,
            ballot_field_chars=ballot_field_chars, ballot_max_citations=ballot_max_citations,
            include_prior_citation_feedback=include_prior_citation_feedback,
            include_prior_output_feedback=include_prior_output_feedback, enforce_output_budget=enforce_output_budget,
            stop_on_transport_failure=stop_on_transport_failure, stop_after_stable_rounds=stop_after_stable_rounds,
            hold_read_timeouts=hold_read_timeouts if can_hold_read_timeouts else False,
        )
        if source_packet and generation_policy.get("line_citations"):
            from wairu.sessions.council_sources import require_display_windows

            require_display_windows()
    elif any(value is not None for value in (
        max_output_tokens, count_reasoning_tokens, reasoning_tokens, output_budget_fit, context_preflight,
        structured_ballots, line_citations,
        max_parallel, prior_ballot_field_bytes, peer_ballot_field_bytes, facilitator_ballot_field_bytes,
        shared_ballot_budget_bytes,
        ballot_field_chars, ballot_max_citations,
        include_prior_citation_feedback, include_prior_output_feedback, stop_on_transport_failure, enforce_output_budget,
    )):
        raise ValueError("The pinned worktree reviewer roster supplies its request limits")
    else:
        max_parallel = LEGACY_COUNCIL_PARALLEL
    required_rationale = (source_packet or {}).get("required_rationale")
    if require_citations:
        from wairu.sessions.council_sources import require_citation_sources

        require_citation_sources(source_packet, (seat.name for seat in seats),
                                 max_citations=(generation_policy or {}).get("ballot_max_citations"))
    if preview_only:
        runtime = role_runtime
        if runtime is None and (selectors or policy or decision_method):
            runtime = session._require_grimoire_runtime() if session else build_grimoire_runtime(grimoire or {})
        if session is not None:
            client = await interactive_council_client(session, seats)
        else:
            client = await _create_seat_client(config, seats[0], runtime)
        bind_destinations = policy["version"] == 2 if policy is not None else None
        if decision_method:
            bind_destinations = True
        try:
            result = await preview_roster(
                client, seats, moderator, rounds, budget, runtime=runtime, selectors=selectors,
                guarded_stream=guarded_stream, workspace=policy["workspace"] if policy else None,
                bind_destinations=bind_destinations, order=order,
                knowledge=knowledge, evidence_requests=evidence_requests, decision_method=decision_method,
                quorum=quorum, require_citations=require_citations, generation_policy=generation_policy,
                max_parallel=max_parallel, consultation=consultation is not None,
                sourced_consultation=bool(consultation and source_packet),
                require_source_citations=bool(consultation and consultation.get("require_source_citations")),
                required_rationale=required_rationale,
                seat_memory=selected.seat_memory if selected else None,
            )
            if policy and (result["sha256"] != expected_roster
                           or _worktree_prompts(runtime, moderator, knowledge, order) != policy["prompts_sha256"]):
                raise ValueError("The pinned worktree reviewer roster or instructions changed")
        finally:
            if session is None or client is not session._llmcore:
                await client.close()
        return {
            "roster_preview": result, "question": brief, "options": options,
            **({"preset": selected.snapshot()} if selected is not None else {}),
            **({"preset_sources": origins} if origins else {}),
            **({"evidence_preview": evidence_preview} if evidence_preview else {}),
            **({"swarm_passages_only": True} if swarm_passages_only else {}),
        }
    if worktrees is not None:
        try:
            evidence = await asyncio.to_thread(
                worktrees.council_packet, worktree, worktree_base, worktree_head, verification or [],
                expected=worktree_evidence["sha256"] if worktree_evidence is not None else None,
                **({"focus": focused_paths} if focused_paths else {}),
            )
        except ValueError as exc:
            if expected_evidence is not None:
                raise CouncilEvidenceChanged(f"Council evidence changed since preview. {exc}") from exc
            raise
    hold_read_timeouts = (generation_policy or {}).get("hold_read_timeouts", False)
    recording = (
        decision_method or evidence_requests or record or review_between_rounds or source_packet or blind_swarm
        or guarded_stream or worktree is not None or hold_read_timeouts or stop_after_stable_rounds
        or (quorum is not None and any(key in quorum for key in DIVERSITY_MINIMA))
        or getattr(session, "_record_coding_turns", False) is True
    )
    if private_call:
        effect = private_call.effect
        if (private_call.resumed_from is not None or session is None or effect["parent"] != session.session_id
                or not record or not expected_roster
                or policy or preview_only):
            raise ValueError("A private Council invocation requires its recorded parent and pinned roster")
        writer = JournalWriter(default_journal(), str(Path.cwd().resolve()), f"session/{session.session_id}",
                               "council", effect["child"])
    elif policy:
        writer = JournalWriter(default_journal(), policy["workspace"], "local-cli", "council", pinned_council_id(evidence))
    elif recording:
        writer = JournalWriter(default_journal(), str(Path.cwd().resolve()), review_owner(session), "council")
    else:
        writer = None
    options_for_run = dict(
        question=brief, options=options, seat_seconds=seat_seconds, rounds=rounds, evidence=evidence,
        source_packet=source_packet, budget_id=budget, facilitator=moderator,
        preset=selected.snapshot() if selected else None, preset_sources=origins,
        expected_roster=expected_roster, role_selectors=selectors,
        review_between_rounds=review_between_rounds, guarded_stream=guarded_stream,
        order=order, knowledge=knowledge, blind_swarm=anonymous_sources, quorum=quorum,
        evidence_requests=evidence_requests, decision_method=decision_method,
        require_citations=require_citations,
        max_parallel=max_parallel,
        provider_checkpoint_batch_size=(council_config or {}).get("provider_checkpoint_batch_size"),
        seat_receipt_batch_size=(council_config or {}).get("seat_receipt_batch_size"),
        consultation=consultation,
        reviewer_prompts_sha256=policy["prompts_sha256"] if policy else None,
        **({"private_call": private_call} if private_call else {}),
        **(generation_policy or {}),
    )
    with writer.claim() if writer else nullcontext():
        if private_call and await asyncio.to_thread(_has_council, writer):
            if private_call.resumed_parent_at is None:
                raise ValueError("The recorded private Council child already exists")
        elif not policy or not await asyncio.to_thread(_has_council, writer):
            return await _drive(
                session, config, grimoire, seats, writer, trace_file,
                trace_context=trace_context, trace_http=trace_http, trace_http_bodies=trace_http_bodies,
                require_recommendation=require_recommendation, role_runtime=role_runtime, **options_for_run,
            )
    return await _continue_council(
        writer.id, None, None, trace_file, session, config, pinned_writer=writer,
        trace_context=trace_context, trace_http=trace_http, trace_http_bodies=trace_http_bodies,
        require_recommendation=require_recommendation,
    )


def _has_council(writer) -> bool:
    with writer.journal.transaction() as db:
        return db.execute("SELECT 1 FROM streams WHERE id=? AND workspace=? AND category='council'",
                          (writer.id, writer.workspace)).fetchone() is not None


def review_owner(session: REPLSession | None) -> str:
    if session is None:
        return "local-cli"
    identifier = getattr(session, "llmcore_session_id", None) or getattr(
        session, "session_id", None
    )
    if not identifier:
        raise ValueError("Council review requires an identifiable parent session")
    return f"session/{identifier}"


def _recorded_conversation_owner(opened: dict, session: REPLSession | None) -> str | None:
    if session is None or not (conversation := opened.get("conversation_id")):
        return None
    if getattr(session, "session_id", None) != conversation:
        raise ValueError("This council belongs to a different parent session")
    return opened["owner_parent"]


async def _create_seat_client(
    config: Path | None, seat: Seat | None, runtime: GrimoireRuntime | None, *, independent: bool = False,
):
    """Open the Council client using its first explicit route."""
    from wairu.cli.commands.print_cmd import _create_llmcore

    startup = runtime.llmcore_options() if runtime else {}
    if independent or (seat and seat.pool_name):
        startup["require_default_provider"] = False
    if independent:
        startup["disable_warm_up"] = True
    return await _create_llmcore(
        config, seat.provider if seat else None, seat.model if seat else None,
        startup.pop("grimoire_instance", None), **startup,
    )


async def interactive_council_client(session, seats, *, independent: bool = False):
    """Borrow the chat client, or open a separate client when chat is unconfigured."""
    from llmcore.exceptions import InitializationError

    from wairu.credentials import provider_dependency_failure, provider_startup_error

    if session._llmcore is not None:
        return session._llmcore
    first = next((seat for seat in seats if seat.provider), seats[0] if seats else None)
    if first is None:
        raise ValueError("Choose a configured provider or pool for the Council.")
    try:
        return await session._build_route_client(
            None if independent else first.provider, None if independent else first.model,
            **({"require_default_provider": False} if independent or first.pool_name else {}),
        )
    except InitializationError as exc:
        if exc.stage == "providers":
            if dependency := provider_dependency_failure(exc):
                raise dependency from None
            raise await asyncio.to_thread(provider_startup_error, session, first.provider) from None
        raise ValueError("Could not initialize the council model client. Check the active profile.") from None
    except Exception as exc:
        raise ValueError("Could not initialize the council route. Check the provider credentials with /auth.") from exc


async def _drive(
    session, config, grimoire, seats, writer, trace_file, *,
    trace_context=False, trace_http=False, trace_http_bodies=None, recorder: TraceRecorder | None = None,
    require_recommendation=False, allow_route_deferrals=False, role_runtime=None, **round_options,
) -> dict:
    from types import SimpleNamespace

    from wairu.credentials import (
        ProviderStartupError, compatible_provider_needs_key, first_missing_provider_credential,
        format_missing_provider_credential,
    )
    from wairu.sessions.swarm_scheduling import RouteScheduler

    previous = round_options.get("previous")
    continuing = previous is not None
    retry = previous.opened.get("ballot_retry") if previous else round_options.get("ballot_retry")
    conversation = (retry.get("conversation", {}).get("id") if retry else getattr(session, "session_id", None))
    if writer and not continuing and isinstance(conversation, str) and conversation:
        round_options["conversation_id"] = conversation
    refresh = round_options.get("source_refresh")
    active = refresh["review_seats"] if refresh else [s.name for s in seats]
    if retry:
        active = retry["replacements"]
    facilitator = round_options.get("facilitator")
    settled, facilitator_settled = previous.settled_routes() if continuing else (set(), False)
    needed = [seat for seat in seats if seat.name in active and seat.name not in settled]
    if continuing and facilitator and not refresh and not facilitator_settled:
        needed.append(facilitator)
    retry_request = round_options.get("retry_request")
    if continuing and retry_request is not None:
        role, name = previous.retry_participant(retry_request)
        needed = [facilitator] if role == "facilitator" else [seat for seat in seats if seat.name == name]
    replay_only = continuing and (previous.needs_no_provider() or not active)
    resume_current_round = False
    future = []
    deferred = None
    if continuing and previous.automatic and not replay_only and retry_request is None:
        settled_now, facilitator_done = previous.settled_routes(current_round_only=True)
        pending = [seat for seat in needed if not (facilitator_done if seat is facilitator else seat.name in settled_now)]
        pending_providers = {seat.provider for seat in pending}
        future = [seat.provider for seat in needed if seat.provider and seat.provider not in pending_providers]
        ready = previous.ready_to_seal()
        resume_current_round = (
            (ready or pending != needed)
            and round_options.get("intent") is None and round_options.get("retry_unknown_at") is None
        )
        if resume_current_round:
            needed = pending
            replay_only = ready
        elif future:
            credential_context = session if session is not None else SimpleNamespace(config_path=config)
            if deferred := await asyncio.to_thread(first_missing_provider_credential, credential_context, future):
                needed = pending
                round_options["stop_after_current_round"] = True
                replay_only = ready
    independent = bool(
        allow_route_deferrals and continuing and not replay_only and previous.automatic
        and not (previous.ordered or previous.decision_method or previous.undispatched_retry or facilitator or refresh)
        and retry_request is None and round_options.get("retry_unknown_at") is None and round_options.get("intent") is None
        and needed and all(seat.provider and not seat.pool_name and seat.destination_bindings() for seat in needed)
    )
    open_recovery_client = False
    if continuing and not replay_only and retry_request is None and round_options.get("retry_unknown_at") is None:
        accepted = await asyncio.to_thread(stored_council_requests, previous)
        open_recovery_client = any(request["started_seq"] in accepted for request in previous.unconfirmed())
    if replay_only:
        runtime = llm = None
    elif session is None:
        runtime = None if continuing else build_grimoire_runtime(grimoire or {})
        first = needed[0] if needed else None
        if continuing:
            first = next((seat for seat in needed if seat.provider), first)
        if independent or open_recovery_client:
            llm = await _create_seat_client(config, None, runtime, independent=True)
        else:
            llm = await _create_seat_client(config, first, runtime)
    else:
        runtime = None if continuing else (role_runtime or session._require_grimoire_runtime())
        if independent or open_recovery_client:
            llm = await interactive_council_client(session, needed, independent=True)
        else:
            llm = await interactive_council_client(session, needed)
    trace = recorder
    exit_code = 1
    try:
        deferred_voters = []
        if independent:
            available = set(llm.get_available_providers())
            deferred_voters = [
                {"seat": seat.name, "provider": seat.provider}
                for seat in needed
                if seat.provider not in available or compatible_provider_needs_key(llm.get_provider(seat.provider))
            ]
            if len(deferred_voters) == len(needed):
                return {**await asyncio.to_thread(previous.inspect), "deferred_voters": deferred_voters}
        capacity_owner = None
        if writer is None:
            journal, workspace = default_journal(), str(Path.cwd().resolve())
            scheduler = RouteScheduler(journal, workspace)
            if await asyncio.to_thread(scheduler.has_configured_limits):
                capacity_owner = JournalWriter(journal, workspace, "", "council")
        owner = writer or capacity_owner
        if trace_file is not None and trace is None:
            trace = TraceRecorder(
                trace_file, council_id=owner.id if owner else uuid.uuid4().hex, provider_attempts=True,
                trace_context=trace_context, trace_http=trace_http, trace_http_bodies=trace_http_bodies,
            )
        phase_options = {**round_options, "stop_after_current_round": True} if resume_current_round else round_options
        if deferred_voters:
            phase_options = {
                **phase_options, "stop_after_current_round": True,
                "deferred_voters": frozenset(row["seat"] for row in deferred_voters),
            }
        async with AsyncExitStack() as resources:
            if capacity_owner:
                resources.enter_context(capacity_owner.claim())
            report = await deliberate(
                llm, runtime, seats, writer=writer, trace=trace, capacity_owner=capacity_owner,
                journal_lifetime=resources, **phase_options,
            )
        if deferred_voters and report["status"] == "incomplete":
            report["deferred_voters"] = deferred_voters
        if ((deferred or resume_current_round) and report.get("status") == "incomplete" and (events := report.get("events"))
                and events[-1]["kind"] == "round.sealed" and events[-1]["seq"] > previous.events[-1]["seq"]):
            round_number = events[-1]["body"]["round"]
            if resume_current_round and future:
                credential_context = session if session is not None else SimpleNamespace(config_path=config)
                deferred = await asyncio.to_thread(first_missing_provider_credential, credential_context, future)
            if deferred:
                exit_code = 2
                raise ProviderStartupError(
                    f"The Council sealed round {round_number}. Restore the credential before resuming round {round_number + 1}. "
                    f"{format_missing_provider_credential(deferred)}",
                    requirement=deferred,
                )
            snapshot = await asyncio.to_thread(CouncilReview.read, writer)
            if snapshot.events[-1]["seq"] == events[-1]["seq"]:
                if llm is not None and (session is None or llm is not session._llmcore):
                    finished_client, llm = llm, None
                    await finished_client.close()
                try:
                    report = await _drive(
                        session, config, grimoire, seats, writer, None, recorder=trace,
                        require_recommendation=require_recommendation,
                        allow_route_deferrals=allow_route_deferrals,
                        **{**round_options, "previous": snapshot},
                    )
                except ProviderStartupError as exc:
                    exit_code = 2
                    raise ProviderStartupError(
                        f"The Council sealed round {round_number}. {exc}",
                        requirement=exc.requirement,
                        dependency=exc.dependency,
                    ) from exc
        exit_code = council_exit_code(report, require_recommendation=require_recommendation)
        return report
    except asyncio.CancelledError:
        exit_code = 130
        raise
    finally:
        if trace and recorder is None:
            await trace.aclose(exit_code)
        if llm is not None and (session is None or llm is not session._llmcore):
            await llm.close()


def council_exit_code(report: dict, *, require_recommendation: bool = False) -> int:
    if "roster_preview" in report and "status" not in report:
        return 0
    if require_recommendation:
        return 0 if completed_recommendation(report) else 1
    if report["status"] == "incomplete" or report.get("decision_stage", {}).get("state") == "incomplete":
        return 1
    return (
        0
        if report["status"] in {"awaiting_owner", "running", "paused", "ended"}
        or report.get("ended_by_pause")
        or any(r["status"] in {"voted", "abstained", "consulted"} for r in report["seats"])
        else 1
    )


async def review_options(
    *,
    council_id: str,
    action: str,
    seal: int | None,
    revision: int | None,
    operation: str | None,
    question: str | None,
    reason: str | None,
    trace_file: Path | None,
    trace_context: bool = False,
    trace_http: bool = False,
    trace_http_bodies: int | None = None,
    retry_unknown_at: int | None = None,
    comparison: str | None = None,
    against: str | None = None,
    against_index: str | None = None,
    allow_source: list[str] | None = None,
    replace: list[str] | None = None,
    pause_seq: int | None = None,
    require_recommendation: bool = False,
    session=None,
    config=None,
) -> dict:
    if pause_seq is not None:
        if seal is not None or revision is not None:
            raise ValueError("Choose the observed pause cursor or sealed boundary")
        if action not in {"redirect", "end"}:
            raise ValueError("Choose redirect or end to resolve a live pause")
        if comparison or against or against_index or allow_source or replace:
            raise ValueError("Source comparison options belong to an owner refresh")
        control = pause_decision(action, pause_seq, operation, question, reason, retry_unknown_at)
        return await _continue_council(
            council_id, None, None, trace_file, session, config, control,
            trace_context=trace_context, trace_http=trace_http, trace_http_bodies=trace_http_bodies,
            require_recommendation=require_recommendation,
        )
    if seal is None or revision is None:
        raise ValueError("Review requires --seal and --revision")
    intent = owner_decision(
        action,
        seal,
        revision,
        operation,
        question,
        reason,
        comparison=comparison,
        against=against,
        against_index=against_index,
        allow_source=allow_source,
        replace=replace,
    )
    if action == "end" and retry_unknown_at is not None:
        raise ValueError("Retry requires a pass or redirect")
    return await _continue_council(
        council_id, intent, retry_unknown_at, trace_file, session, config,
        trace_context=trace_context, trace_http=trace_http, trace_http_bodies=trace_http_bodies,
        require_recommendation=require_recommendation,
    )


async def resume_options(
    *,
    council_id: str,
    retry_unknown_at: int | None,
    trace_file: Path | None,
    trace_context: bool = False,
    trace_http: bool = False,
    trace_http_bodies: int | None = None,
    pause_seq: int | None = None,
    reuse_late_ballots: bool = False,
    retry_request: int | None = None,
    retry_read_timeout: int | None = None,
    review_unknown: bool = False,
    parent_turn: str | None = None,
    require_recommendation: bool = False,
    session=None,
    config=None,
    grimoire=None,
) -> dict:
    """Recover the already admitted round, preserving every sealed owner boundary."""
    if retry_request is not None and (retry_unknown_at is None or pause_seq is not None):
        raise ValueError("--retry-request requires --retry-unknown-at and a resume without --pause-seq")
    if retry_read_timeout is not None and retry_request is None:
        raise ValueError("--retry-read-timeout requires --retry-request and --retry-unknown-at")
    if reuse_late_ballots and pause_seq is None:
        raise ValueError("--reuse-late-ballots requires the observed --pause-seq")
    trace_options = {"trace_context": trace_context, "trace_http": trace_http, "trace_http_bodies": trace_http_bodies}
    writer = None
    if parent_turn is not None:
        if session is not None or uuid.UUID(parent_turn).hex != parent_turn:
            raise ValueError("Use the recorded headless turn ID with --parent-turn")
        if trace_file is None and any(trace_options.values()):
            raise ValueError("Council trace options require --trace-file")
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        writer = JournalWriter(journal, workspace, f"session/headless-{parent_turn}", "council", council_id)
        pending = await asyncio.to_thread(
            unopened_private_council, journal, workspace, "", council_id, parent_turn=parent_turn,
        )
        if pending is not None:
            if retry_unknown_at is not None or pause_seq is not None or review_unknown:
                raise ValueError("This Council has no seat or pause cursor yet. Resume it by ID and parent turn.")
            from wairu.cli.commands.print_council import resume_unopened_print_council

            report = await resume_unopened_print_council(
                writer, pending, config, grimoire, trace_file, require_recommendation=require_recommendation, **trace_options,
            )
            if report is not None:
                return report
    if (owner := getattr(session, "session_id", None)) and (pending := await asyncio.to_thread(
        unopened_private_council, default_journal(), str(Path.cwd().resolve()), owner, council_id,
    )):
        if retry_unknown_at is not None or pause_seq is not None:
            raise ValueError("This Council has no seat or pause cursor yet. Resume it by ID.")
        from wairu.repl.council_tool import resume_unopened_council

        return await resume_unopened_council(session, pending, trace_file=trace_file, trace_context=trace_context,
                                             trace_http=trace_http, trace_http_bodies=trace_http_bodies)
    control = None if pause_seq is None else pause_decision(
        "continue", pause_seq, retry=retry_unknown_at, reuse_late_ballots=reuse_late_ballots,
    )
    return await _continue_council(
        council_id, None, retry_unknown_at if control is None else None, trace_file, session, config, control,
        **trace_options, pinned_writer=writer, retry_request=retry_request,
        retry_read_timeout=retry_read_timeout, review_unknown=review_unknown,
        headless_parent_turn=parent_turn,
        require_recommendation=require_recommendation,
    )


async def _close_council(
    writer, report, trace_file, *, trace_context=False, trace_http=False, trace_http_bodies=None, completion_budget=None,
    private_call: PrivateCouncilCall | None = None, deliver=True, require_recommendation=False,
):
    trace = TraceRecorder(
        trace_file, council_id=writer.id, provider_attempts=True,
        trace_context=trace_context, trace_http=trace_http, trace_http_bodies=trace_http_bodies,
    ) if trace_file else None
    code = 1
    try:
        if trace:
            await asyncio.to_thread(index_council_capture, writer, trace)
        before_insert = None
        if completion_budget:
            from wairu.sessions.council_usage import council_owner_prefix
            from wairu.sessions.spending import BudgetLedger

            ledger = BudgetLedger(writer.journal, writer.workspace)

            def before_insert(db):
                ledger.discard_text_completions(db, completion_budget, council_owner_prefix(writer.id), by_prefix=True)
        if private_call:
            await private_call.seal(writer, report, before_insert=before_insert, deliver=deliver)
        else:
            await writer.record("memo", "council.closed", report, **({"before_insert": before_insert} if before_insert else {}))
        code = council_exit_code(report, require_recommendation=require_recommendation)
        if trace:
            trace.council_event(
                "council.closed",
                revision=report.get("interrupted_round", report)["brief_revision"],
                status=report["status"],
                journal_seq=writer.tail,
            )
    finally:
        if trace:
            await trace.aclose(code)
    return report


async def _continue_council(
    council_id, intent, retry_unknown_at, trace_file, session, config, control=None, *,
    trace_context=False, trace_http=False, trace_http_bodies=None, pinned_writer=None, retry_request=None,
    retry_read_timeout=None, review_unknown=False, headless_parent_turn=None, require_recommendation=False,
):
    if trace_context and trace_file is None:
        raise ValueError("--trace-context requires --trace-file")
    if trace_http and trace_file is None:
        raise ValueError("--trace-http requires --trace-file")
    if trace_http_bodies is not None and trace_file is None:
        raise ValueError("--trace-http-bodies requires --trace-file")
    parent = pinned_writer.parent if pinned_writer else review_owner(session)
    writer = pinned_writer or JournalWriter(
        default_journal(), str(Path.cwd().resolve()), parent, "council", council_id
    )
    # Read and validate the stream before creating a lease for this identifier.
    initial = await asyncio.to_thread(CouncilReview.read, writer)
    private_effect = initial.opened.get("private_council")
    if headless_parent_turn is not None:
        if (not private_effect or private_effect.get("headless") is not True
                or private_effect["turn"] != headless_parent_turn
                or private_effect["parent"] != f"headless-{headless_parent_turn}"):
            raise ValueError("This Council does not belong to the supplied headless parent turn")
    elif private_effect:
        if private_effect.get("headless") or getattr(session, "session_id", None) != private_effect["parent"]:
            raise ValueError("Resume the private Council from its original conversation")
        parent = f"session/{session.session_id}"
        if writer.parent != parent:
            writer = JournalWriter(writer.journal, writer.workspace, parent, "council", council_id)
    elif (owner := _recorded_conversation_owner(initial.opened, session)) is not None:
        parent = owner
        if writer.parent != parent:
            writer = JournalWriter(writer.journal, writer.workspace, parent, "council", council_id)
    elif session is None and initial.opened.get("owner_parent") == "operator":
        # Earlier standalone citation councils used the generic operator journal parent.
        parent = "operator"
        writer = JournalWriter(writer.journal, writer.workspace, parent, "council", council_id)
    elif (initial.profiled_worktree or initial.finding_owned
          or ("ballot_retry" in initial.opened and "conversation_id" not in initial.opened)) and writer.parent != "local-cli":
        parent = "local-cli"
        writer = JournalWriter(writer.journal, writer.workspace, parent, "council", council_id)
    initial.require_owner(parent)
    if control is None and initial.pause and (intent is None or initial.command_event(intent["operation"])):
        if intent is not None:
            initial.admit(intent, parent)
        return initial.inspect()
    if control is None and intent is None:
        if initial.events[-1]["kind"] == "council.closed":
            return initial.inspect()
        if initial.seals and not initial.automatic:
            last = initial.seals[-1]
            if last == initial.events[-1] and last["body"]["round"] < initial.opened["round_limit"]:
                return initial.report(initial.seals, awaiting=True)
            accepted = next((e["body"] for e in reversed(initial.events) if e["kind"] == "owner.decided"), None)
            if accepted:
                intent = {k: v for k, v in accepted.items() if k != "applied_sources"}
    if control is None:
        if replay := initial.admit(intent, parent):
            return replay
    try:
        with writer.claim():
            saved = await asyncio.to_thread(CouncilReview.read, writer)
            writer.tail = saved.events[-1]["seq"]
            if private_effect and saved.events[-1]["kind"] == "council.closed":
                return saved.inspect()
            private_call = await asyncio.to_thread(admit_owner_resume, writer, saved) if private_effect else None
            managed_budget = saved.opened["budget_id"] if saved.managed_openrouter else None
            completion_budget = managed_budget
            if (saved.opened.get("generation_policy") or {}).get("verified_reply_max_bytes"):
                completion_budget = saved.opened.get("budget_id")
            continuing_pause = bool(
                control and control["action"] == "continue" and saved.pause
                and saved.pause["seq"] == control["pause_seq"] and not saved.resolved_pause(control)
            )
            if control is None:
                if saved.pause and (intent is None or saved.command_event(intent["operation"])):
                    return saved.inspect()
                if replay := saved.admit(intent, parent):
                    return replay
            continuing_brief = intent is None or any(
                event["kind"] == "owner.decided" and event["body"]["operation"] == intent["operation"]
                for event in saved.pending_events()
            )
            if (saved.opened.get("budget_id") and (saved.opened.get("generation_policy") or {}).get("verified_reply_max_bytes")
                    and continuing_brief
                    and ((control is None and saved.pause is None) or continuing_pause)):
                from wairu.sessions.council_text_recovery import recover_council_replies

                def check_authority(db):
                    if private_call:
                        private_call.require_current(db, writer.workspace)

                await asyncio.to_thread(recover_council_replies, saved, check=check_authority)
            if (managed_budget and continuing_brief
                    and ((control is None and saved.pause is None) or continuing_pause)):
                from wairu.sessions.openrouter_recovery import recover_openrouter_council

                await recover_openrouter_council(
                    saved, config_path=config if config is not None else getattr(session, "config_path", None),
                    session_keys=getattr(session, "_session_provider_keys", None),
                    read_accounting=(retry_unknown_at is None and (not control or control.get("retry_unknown_at") is None)),
                )
            if control:
                if replay := await saved.resolve_pause(writer, control):
                    if replay.get("ended_by_pause") == control and saved.events[-1]["kind"] != "council.closed":
                        if budget := saved.opened.get("budget_id"):
                            from wairu.sessions.spending import BudgetLedger

                            ledger = BudgetLedger(writer.journal, writer.workspace)
                            replay.update(await asyncio.to_thread(council_budget_snapshot, ledger, budget, writer.id))
                        return await _close_council(
                            writer, replay, trace_file,
                            trace_context=trace_context, trace_http=trace_http, trace_http_bodies=trace_http_bodies,
                            completion_budget=completion_budget,
                            private_call=private_call, deliver=False, require_recommendation=require_recommendation,
                        )
                    return replay
                accepted = next(
                    (event["body"] for event in saved.pending_events() if event["kind"] == "owner.decided"),
                    None,
                )
                if accepted:
                    intent = {k: v for k, v in accepted.items() if k != "applied_sources"}
            opened, seals = saved.opened, saved.seals
            last = seals[-1]["body"] if seals else None
            ending = intent is not None and intent["action"] == "end"
            if ending or (last and terminal_seal(last, opened["round_limit"])):
                report = saved.report(seals, awaiting=False)
                if ending:
                    report["ended_by_owner"] = intent
                return await _close_council(
                    writer, report, trace_file, trace_context=trace_context,
                    trace_http=trace_http, trace_http_bodies=trace_http_bodies,
                    completion_budget=completion_budget,
                    private_call=private_call, deliver=not ending, require_recommendation=require_recommendation,
                )
            if control is None and retry_unknown_at is None and continuing_brief and not saved.undispatched_retry:
                await saved.recover_queued(writer)
            unconfirmed = saved.unconfirmed()
            if review_unknown and (unconfirmed or saved.undispatched_retry):
                return saved.inspect()
            if unconfirmed and retry_unknown_at is None:
                accepted = await asyncio.to_thread(stored_council_requests, saved)
                if not any(item["started_seq"] in accepted for item in unconfirmed):
                    detail = (
                        "A council request has an unconfirmed outcome. Inspect it and use "
                        "--retry-unknown-at to authorize another attempt."
                    )
                    if saved.profiled_worktree or saved.finding_owned:
                        detail += f" Council ID {writer.id}."
                    raise ValueError(detail)
            if saved.profiled_worktree:
                from wairu.sessions.worktrees import Worktrees

                def current_worktree_evidence():
                    packet = opened["review_evidence"]
                    return Worktrees(writer.journal, Path.cwd()).council_packet(
                        packet["assignment"], packet["base"], packet["head"], [],
                    )

                if await asyncio.to_thread(current_worktree_evidence) != opened["review_evidence"]:
                    raise ValueError("The pinned worktree evidence changed since this council opened")
            source_packet = packet_at(saved.events, writer.tail)
            refresh = None
            redirect = saved.live_redirect
            if intent and intent["action"] == "refresh" and not redirect:
                accepted = saved.command_event(intent["operation"])
                if accepted:
                    refresh = accepted["body"]["applied_sources"]
                else:
                    preview, refresh = await scan_evidence_in_thread(
                        prepare_comparison,
                        council_id,
                        saved.events,
                        intent["against"],
                        intent["allowed_sources"],
                        last["round"],
                        intent["replacements"],
                        against_index=intent.get("against_index"),
                        config_path=config if config is not None else getattr(session, "config_path", None),
                    )
                    if preview["comparison_sha256"] != intent["comparison"]:
                        raise ValueError(
                            "Source comparison changed. Inspect the new comparison before accepting it."
                        )
                    if any(entry["status"] == "unverifiable" for entry in preview["entries"]):
                        raise ValueError(
                            "A selected source is unverifiable. Resolve it or withdraw its grant."
                        )
                    if blocked := preview.get("stranded_rationale_requirements"):
                        raise ValueError(
                            "Retain or explicitly replace each required passage for " + ", ".join(blocked)
                            + " before refreshing the Council."
                        )
                source_packet = refresh["packet"]
            seats = [Seat.from_record(entry) for entry in opened["pinned_seats"]]
            facilitator = (
                Seat.from_record(opened["pinned_facilitator"]) if opened["pinned_facilitator"] else None
            )
            return await _drive(
                session,
                config,
                None,
                seats,
                writer,
                trace_file,
                trace_context=trace_context, trace_http=trace_http, trace_http_bodies=trace_http_bodies,
                require_recommendation=require_recommendation,
                question=redirect["body"]["request"]["question"] if redirect
                else intent.get("question", last["decision"]["question"])
                if intent
                else last["decision"]["question"] if last else opened["question"],
                options=opened["options"],
                seat_seconds=opened["seat_seconds"],
                rounds=opened["round_limit"],
                evidence=opened.get("review_evidence"),
                source_packet=source_packet,
                source_refresh=refresh,
                budget_id=opened.get("budget_id"),
                facilitator=facilitator,
                preset=opened.get("preset"),
                review_between_rounds=not bool(saved.decision_method),
                previous=saved,
                intent=intent,
                retry_unknown_at=retry_unknown_at,
                retry_request=retry_request,
                retry_read_timeout=retry_read_timeout,
                allow_route_deferrals=control is None,
                expected_roster=(opened["roster_preview"]["sha256"]
                                 if saved.profiled_worktree or saved.finding_owned or private_call else None),
                **({"private_call": private_call} if private_call else {}),
            )
    except CoordinatorBusy:
        if control:
            raise
        snapshot = await asyncio.to_thread(CouncilReview.read, writer)
        if replay := snapshot.admit(intent, parent):
            return replay
        if retry_unknown_at is None and (
            intent is None or snapshot.command_event(intent["operation"])
        ):
            return {
                **snapshot.inspect(),
                "status": "running",
                "operation": intent["operation"] if intent else None,
            }
        raise
    except JournalConflict:
        snapshot = await asyncio.to_thread(CouncilReview.read, writer)
        if snapshot.pause:
            return snapshot.inspect()
        raise


async def pause_options(*, council_id, number, revision, seal, after=0, operation=None, session=None):
    writer = JournalWriter(
        default_journal(), str(Path.cwd().resolve()), review_owner(session), "council", council_id,
    )
    opened = (await asyncio.to_thread(CouncilReview.read, writer)).opened
    owner = _recorded_conversation_owner(opened, session)
    if session is None and opened.get("owner_parent") == "operator":
        owner = "operator"
    if owner and owner != writer.parent:
        writer = JournalWriter(writer.journal, writer.workspace, owner, "council", council_id)
    return await asyncio.to_thread(pause_council, writer, number, revision, seal, after, operation)


@app.command("pause")
def pause(
    ctx: typer.Context,
    council_id: str,
    number: int = typer.Option(..., "--round", min=1),
    revision: int = typer.Option(..., "--revision", min=1),
    seal: int = typer.Option(..., "--seal", min=0, help="Preceding sealed cursor. Use 0 in round one."),
    after: int = typer.Option(0, "--after", min=0,
                              help="Continuation cursor from council show. Defaults to 0 before continuation."),
    operation: str | None = typer.Option(None, "--operation"),
) -> None:
    """Pause the observed live round without interrupting requests that already started."""
    try:
        receipt = asyncio.run(pause_options(**ctx.params))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(receipt, indent=2))


@app.command("resume")
def resume(
    ctx: typer.Context,
    council_id: str,
    parent_turn: str | None = typer.Option(None, "--parent-turn", help="Resume the private Council of this headless turn."),
    retry_unknown_at: int | None = typer.Option(
        None,
        "--retry-unknown-at",
        min=1,
        help="Authorize fresh attempts for unconfirmed requests at this observed journal cursor.",
    ),
    retry_request: int | None = typer.Option(
        None, "--retry-request", min=1, metavar="STARTED_SEQ",
        help="Retry the unconfirmed seat or replayable Darwin phase with this start sequence.",
    ),
    retry_read_timeout: int | None = typer.Option(
        None, "--retry-read-timeout", min=1, max=2**31 - 1, metavar="SECONDS",
        help="Override the HTTP read timeout for one pinned Lite seat that timed out reading.",
    ),
    trace_file: Path | None = typer.Option(None, "--trace-file"),
    trace_context: bool = typer.Option(False, "--trace-context", help="Capture context comparison evidence."),
    trace_http: bool = typer.Option(False, "--trace-http", help="Record supported model HTTP exchanges."),
    trace_http_bodies: int | None = typer.Option(
        None, "--trace-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Retain private HTTP bodies from supported providers for this many minutes.",
    ),
    pause_seq: int | None = typer.Option(None, "--pause-seq", min=1,
                                        help="Continue the brief interrupted by this pause."),
    reuse_late_ballots: bool = typer.Option(False, "--reuse-late-ballots",
                                          help="Keep valid ballots that settled during this pause for the same brief."),
    require_recommendation: RecommendationRequirement = None,
) -> None:
    """Finish an interrupted owner-reviewed round or display its existing decision boundary."""
    try:
        cfg = ctx.obj or {}
        required = _recommendation_requirement(ctx, require_recommendation)
        report = asyncio.run(
            resume_options(**{**ctx.params, "require_recommendation": required}, config=cfg.get("config_path"),
                           grimoire=cfg.get("early_config", {}).get("wairu", {}).get("grimoire", {}))
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    raise typer.Exit(council_exit_code(report, require_recommendation=required))


@app.command("retry-ballots")
def retry_ballots(
    ctx: typer.Context,
    council_id: str,
    replacements: list[str] = typer.Option(..., "--replace", metavar="SEAT=INSTANCE:MODEL"),
    max_output_tokens: int | None = typer.Option(None, "--max-output-tokens", min=1),
    reasoning_tokens: int | None = typer.Option(None, "--reasoning-tokens", min=1),
    output_budget_fit: str | None = typer.Option(
        None, "--output-budget-fit", help="Allocate a constrained budget with answer_first or proportional."
    ),
    count_reasoning_tokens: bool | None = typer.Option(None, "--count-reasoning-tokens/--separate-reasoning-tokens"),
    prior_output_feedback: bool | None = typer.Option(None, "--prior-output-feedback/--no-prior-output-feedback"),
    prior_citation_feedback: bool | None = typer.Option(None, "--prior-citation-feedback/--no-prior-citation-feedback"),
    seat_timeout: int | None = typer.Option(None, "--seat-timeout", min=1),
    trace_file: Path | None = typer.Option(None, "--trace-file"),
    preview: bool = typer.Option(False, "--preview", help="Show the frozen retry plan without contacting providers."),
    expect_retry: str | None = typer.Option(None, "--expect-retry", help="Require the child ID from a retry preview."),
    require_recommendation: RecommendationRequirement = None,
) -> None:
    """Replace failed seats in a closed unresolved first round and keep its other ballots."""
    try:
        required = _recommendation_requirement(ctx, require_recommendation)
        report = asyncio.run(retry_ballot_options(
            council_id=council_id, replacements=replacements, max_output_tokens=max_output_tokens,
            reasoning_tokens=reasoning_tokens, output_budget_fit=output_budget_fit,
            count_reasoning_tokens=count_reasoning_tokens, prior_output_feedback=prior_output_feedback,
            prior_citation_feedback=prior_citation_feedback, seat_timeout=seat_timeout, trace_file=trace_file,
            preview=preview, expect_retry=expect_retry, require_recommendation=required,
            config=(ctx.obj or {}).get("config_path"),
        ))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not preview:
        raise typer.Exit(council_exit_code(report, require_recommendation=required))


async def retry_ballot_options(
    *, council_id, replacements, max_output_tokens=None, reasoning_tokens=None, output_budget_fit=None,
    count_reasoning_tokens=None, prior_output_feedback=None, prior_citation_feedback=None, seat_timeout=None,
    trace_file=None, preview=False, expect_retry=None, require_recommendation=False, config=None, session=None,
):
    from wairu.sessions.council import council_generation_policy
    from wairu.sessions.council_ballot_retry import ballot_retry_id, prepare_ballot_retry

    parent_id = uuid.UUID(council_id).hex
    journal, workspace = default_journal(), str(Path.cwd().resolve())
    parent = JournalWriter(journal, workspace, "local-cli", "council", parent_id)
    original = await asyncio.to_thread(CouncilReview.read, parent)
    opened = original.opened
    if opened.get("conversation_id") and session is None:
        raise ValueError("Reopen the original Wairu conversation and run /council retry-ballots there")
    owner = _recorded_conversation_owner(opened, session) or "local-cli"
    generation = dict(opened.get("generation_policy") or {})
    generation.pop("stop_after_stable_rounds", None)
    if isinstance(generation.get("structured_ballots"), list):
        generation["structured_ballots"] = "auto"
    generation.update({key: value for key, value in {
        "max_output_tokens": max_output_tokens, "reasoning_tokens": reasoning_tokens,
        "count_reasoning_tokens": count_reasoning_tokens, "output_budget_fit": output_budget_fit,
        "include_prior_output_feedback": prior_output_feedback,
        "include_prior_citation_feedback": prior_citation_feedback,
    }.items() if value is not None})
    if prior_output_feedback is False:
        generation.pop("output_feedback_version", None)
    elif prior_output_feedback and (generation.get("ballot_field_chars") or generation.get("ballot_max_citations")):
        generation.setdefault("output_feedback_version", 2)
    if prior_citation_feedback is False:
        generation.pop("citation_feedback_version", None)
    elif prior_citation_feedback:
        generation.setdefault("citation_feedback_version", 2)
    generation.setdefault("enforce_output_budget", True)
    generation = council_generation_policy(**generation)
    seat_seconds = seat_timeout or opened["seat_seconds"]
    new_seats = [Seat.from_spec(spec) for spec in replacements]
    plan = prepare_ballot_retry(parent_id, original.events, new_seats, generation, seat_seconds)
    writer = JournalWriter(journal, workspace, owner, "council", ballot_retry_id(plan))
    if ("feedback" in plan and "conversation" not in plan
            and prior_output_feedback is None and prior_citation_feedback is None):
        # An unchanged command must reopen the child it could have sent before the upgrade.
        legacy = prepare_ballot_retry(parent_id, original.events, new_seats, generation, seat_seconds, with_feedback=False)
        legacy_writer = JournalWriter(journal, workspace, owner, "council", ballot_retry_id(legacy))
        if await asyncio.to_thread(_has_council, legacy_writer):
            plan, writer = legacy, legacy_writer
    if expect_retry is not None and uuid.UUID(expect_retry).hex != writer.id:
        raise ValueError("The replacement plan differs from the preview. Run --preview again.")
    if preview:
        return {"council_id": writer.id, "question": opened["question"], "ballot_retry": plan}
    routed = {seat.name: seat for seat in new_seats}
    seats = [routed.get(row["name"]) or Seat.from_record(row) for row in opened["pinned_seats"]]
    with writer.claim():
        if not await asyncio.to_thread(_has_council, writer):
            return await _drive(
                session, config, None, seats, writer, trace_file, question=opened["question"],
                options=opened["options"], seat_seconds=seat_seconds, rounds=1,
                evidence=opened.get("review_evidence"), source_packet=opened.get("source_packet"),
                require_citations=original.require_citations, quorum=opened.get("quorum"),
                max_parallel=opened.get("max_parallel", LEGACY_COUNCIL_PARALLEL), ballot_retry=plan,
                require_recommendation=require_recommendation, **{"fit_model_output": False, **generation},
            )
    return await _continue_council(
        writer.id, None, None, trace_file, session, config, pinned_writer=writer,
        require_recommendation=require_recommendation,
    )


@app.command("review")
def review(
    ctx: typer.Context,
    council_id: str,
    action: str,
    seal: int | None = typer.Option(None, "--seal", min=1),
    revision: int | None = typer.Option(None, "--revision", min=1),
    pause_seq: int | None = typer.Option(None, "--pause-seq", min=1,
                                        help="Redirect or end the brief interrupted by this pause."),
    operation: str | None = typer.Option(None, "--operation"),
    retry_unknown_at: int | None = typer.Option(
        None,
        "--retry-unknown-at",
        min=1,
        help="Authorize fresh attempts for unconfirmed requests at this observed journal cursor.",
    ),
    question: str | None = typer.Option(None, "--question"),
    reason: str | None = typer.Option(None, "--reason"),
    comparison: str | None = typer.Option(
        None, "--comparison", help="Approve this source-comparison digest for refresh."
    ),
    against: str | None = typer.Option(
        None, "--against", help="Git revision used in the source comparison."
    ),
    against_index: str | None = typer.Option(
        None, "--against-index", help="Workspace registration for the compared index generation."
    ),
    allow_source: list[str] = typer.Option(
        [], "--allow-source", help="Allow a recorded repository path or research:SNAPSHOT_ID in the refreshed round."
    ),
    replace: list[str] = typer.Option(
        [], "--replace", help="Use ENTRY_ID=FIRST-LAST or ENTRY_ID=#POINTER from the compared source."
    ),
    trace_file: Path | None = typer.Option(None, "--trace-file"),
    trace_context: bool = typer.Option(False, "--trace-context", help="Capture context comparison evidence."),
    trace_http: bool = typer.Option(False, "--trace-http", help="Record supported model HTTP exchanges."),
    trace_http_bodies: int | None = typer.Option(
        None, "--trace-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Retain private HTTP bodies from supported providers for this many minutes.",
    ),
    require_recommendation: RecommendationRequirement = None,
) -> None:
    """Pass, redirect or end a recorded council at its displayed seal and revision."""
    try:
        required = _recommendation_requirement(ctx, require_recommendation)
        report = asyncio.run(
            review_options(**{**ctx.params, "require_recommendation": required}, config=(ctx.obj or {}).get("config_path"))
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    raise typer.Exit(council_exit_code(report, require_recommendation=required))


@app.command("index-register")
def index_register(
    generation: Path = typer.Argument(..., exists=True, dir_okay=False),
    store: Path = typer.Option(..., "--store", exists=True, file_okay=False),
) -> None:
    """Register a Semantiscan exact manifest and receipt for the current workspace."""
    from wairu.sessions.council_index import register_index

    try:
        data = register_index(generation, store)
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(data, ensure_ascii=True, indent=2))


@app.command("sources")
def sources(
    ctx: typer.Context,
    council_id: str,
    against: str = typer.Option("HEAD", "--against", help="Git ref or index:INDEX_ID."),
    against_index: str | None = typer.Option(
        None, "--against-index", help="Workspace registration for the compared index generation."
    ),
    allow_source: list[str] = typer.Option(
        [], "--allow-source", help="Grant a recorded path, or git:PATH, workspace:PATH, index:PATH or research:SNAPSHOT_ID in mixed evidence."
    ),
    replace: list[str] = typer.Option(
        [], "--replace", help="Preview ENTRY_ID=FIRST-LAST or ENTRY_ID=#POINTER from that source."
    ),
    number: int | None = typer.Option(
        None, "--round", min=1, help="Defaults to the latest sealed round."
    ),
    show_passages: bool = typer.Option(
        False,
        "--show-passages",
        help="Include original and proposed text for readable, granted paths.",
    ),
) -> None:
    """Compare recorded passages with a Git commit, a registered index generation, or both."""
    try:
        report = compare_sources(
            council_id, against, allow_source, number, replace, show_passages,
            against_index=against_index, config_path=(ctx.obj or {}).get("config_path"),
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=show_passages, indent=2))


@app.command("inspect")
def inspect_evidence(
    ctx: typer.Context,
    council_id: str,
    against: str = typer.Option("HEAD", "--against", help="Git ref or index:INDEX_ID."),
    against_index: str | None = typer.Option(
        None, "--against-index", help="Workspace registration for the compared index generation."
    ),
    allow_source: list[str] = typer.Option(
        [], "--allow-source", help="Grant a recorded path, or git:PATH, workspace:PATH, index:PATH or research:SNAPSHOT_ID in mixed evidence.",
    ),
    replace: list[str] = typer.Option(
        [], "--replace", help="Set a proposal with ENTRY_ID=FIRST-LAST or ENTRY_ID=#POINTER."
    ),
    number: int | None = typer.Option(None, "--round", min=1),
    json_output: bool = typer.Option(False, "--json", help="Print the same read-only evidence as JSON."),
    recorded_only: bool = typer.Option(False, "--recorded", help="Show the archived passages without opening the source store."),
    sealed_sources: bool = typer.Option(False, "--sealed-sources", help="Open the archived passages granted to the sealed round."),
    claims: list[str] = typer.Option([], "--claim", help="Select two claim IDs from this sealed round, in display order."),
) -> None:
    """Open the sealed round's claim and source comparison in AVUI."""
    try:
        snapshot = inspect_sources(
            council_id, against, allow_source, number, replace, recorded_only=recorded_only,
            sealed_sources=sealed_sources, against_index=against_index, config_path=(ctx.obj or {}).get("config_path"),
        )
        snapshot = select_claim_pair(snapshot, claims)
        if json_output:
            typer.echo(json.dumps(snapshot, ensure_ascii=True, indent=2))
            return
        from avui import Application
        from wairu.tui.council_evidence import CouncilEvidence

        viewer = Application(id="wairu-council-evidence", title="Wairu council evidence")
        evidence = CouncilEvidence(snapshot, lambda: viewer.stop(reason="evidence closed"))
        viewer.set_root(evidence.root)
        asyncio.run(viewer.run_until_stopped())
    except ImportError as exc:
        raise typer.BadParameter("Council inspection needs AVUI. Use --json for structured output.") from exc
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc


def _workspace_reads(batch, member, generation, after, limit):
    return read_receipts(
        default_journal(), str(Path.cwd().resolve()), batch,
        member=member, generation=generation, after=after, limit=limit,
    )


@app.command("reads")
def reads(
    batch: str = typer.Argument(...),
    member: int | None = typer.Option(None, "--member", min=1),
    generation: int | None = typer.Option(None, "--generation", min=1),
    after: int = typer.Option(0, "--after", min=0),
    limit: int = typer.Option(100, "--limit", min=1, max=500),
) -> None:
    """List local worker file-read receipts in sequence order."""
    try:
        rows = _workspace_reads(batch, member, generation, after, limit)
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(rows, ensure_ascii=True, indent=2))


@app.command("index-search")
def index_search(
    ctx: typer.Context,
    index_id: str,
    allow_source: list[str] = typer.Option(..., "--allow-source", help="Grant each source path to search."),
    top_k: int = typer.Option(8, "--top-k", min=1, max=24),
    query: str | None = typer.Option(None, "--query", help="Send this query to the selected embedding model."),
    vector_file: Path | None = typer.Option(None, "--vector-file", exists=True, dir_okay=False,
                                          help="Read a JSON array of numbers for an offline search."),
    embedding_model: str | None = typer.Option(None, "--embedding-model", help="Explicit model declared by the generation."),
) -> None:
    """Rank verified chunks in granted paths and record the hit identities."""
    try:
        report = asyncio.run(search_index(**ctx.params, config=(ctx.obj or {}).get("config_path")))
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))


@app.command("index-search-revoke")
def index_search_revoke(search_id: str) -> None:
    """Prevent new council admissions using this search receipt."""
    try:
        report = revoke_search(search_id)
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=True, indent=2))


@app.command("draft-files")
def draft_files(
    selector: str = typer.Argument(..., metavar="BATCH/MEMBER@GENERATION[#RESULT]"),
    repair_only: bool = typer.Option(False, "--repair-only", help="List files changed since the exact failed check."),
) -> None:
    """List changed paths in a verified draft without preparing a patch or contacting a model."""
    from wairu.sessions.council_swarm_draft import inspect_swarm_draft_files

    try:
        result = inspect_swarm_draft_files(selector, repair_only=repair_only)
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))


@app.command("run")
def run(
    ctx: typer.Context,
    question_file: Path | None = typer.Option(None, "--question-file", exists=True, dir_okay=False),
    question: str | None = typer.Option(None, "--question", help="Decision brief as text."),
    cite: list[str] = typer.Option(
        [],
        "--cite",
        help="Send SEAT=PATH:FIRST-LAST from the selected Git commit and record the council.",
    ),
    required_cite: list[str] = typer.Option(
        [], "--require-cite",
        help="Require a rationale citation for SEAT=PATH:FIRST-LAST or an already granted SEAT=ENTRY_ID.",
    ),
    cite_json: list[str] = typer.Option([], "--cite-json", help="Send SEAT=PATH#POINTER from a JSON source."),
    cite_read: list[str] = typer.Option(
        [], "--cite-read", help="Grant SEAT=BATCH/READ_ID or SEAT=BATCH/#SEQUENCE after verifying the worker read against Git."
    ),
    cite_required_reads: list[str] = typer.Option(
        [], "--cite-required-reads", help="Grant the checked ranges of a selected SEAT=BATCH:MEMBER@GENERATION[#RECEIPT]."
    ),
    cite_finding: list[str] = typer.Option(
        [], "--cite-finding", help="Grant the checked quote and verdict for SEAT=BATCH:MEMBER@GENERATION[#RESULT]/CHECK_ID."
    ),
    cite_index: list[str] = typer.Option(
        [], "--cite-index", help="Send SEAT=INDEX_ID/CHUNK_ID from a registered exact generation."
    ),
    cite_search: list[str] = typer.Option(
        [], "--cite-search", help="Send SEAT=SEARCH_ID/RANK from an active ranked search receipt."
    ),
    cite_receipt: list[str] = typer.Option([], "--cite-receipt",
        help=f"Grant an exact code hit (SEAT=PATH#RANK or SEAT=swarm:BATCH/TURN/RESULT#RANK) "
             f"or a research passage or finding ({RESEARCH_SELECTOR})."),
    source_ref: str | None = typer.Option(
        None, "--source-ref", help="Require one Git revision. Otherwise use recorded commits or HEAD."
    ),
    source_workspace: bool = typer.Option(
        False, "--source-workspace", help="Cite exact bytes from the current workspace, including uncommitted files.",
    ),
    require_citations: bool = typer.Option(
        False, "--require-citations", help="Count a vote only when its rationale cites a verified source passage.",
    ),
    trace_file: Path | None = typer.Option(
        None, "--trace-file", help="Write a new metadata-only council trace."
    ),
    trace_context: bool = typer.Option(False, "--trace-context", help="Capture context comparison evidence."),
    trace_http: bool = typer.Option(False, "--trace-http", help="Record supported model HTTP exchanges."),
    trace_http_bodies: int | None = typer.Option(
        None, "--trace-http-bodies", min=1, max=1440, metavar="MINUTES",
        help="Retain private HTTP bodies from supported providers for this many minutes.",
    ),
    facilitator: str | None = typer.Option(
        None, "--facilitator", help="Nonvoting PROVIDER:MODEL[?effort=LEVEL] or pool:NAME for later rounds."
    ),
    preset: str | None = typer.Option(
        None, "--preset", help="Configured roster NAME or NAME@SHA256."
    ),
    preview_only: bool = typer.Option(False, "--preview-roster", help="Preview seats, prices and evidence grants without voting."),
    expected_roster: str | None = typer.Option(None, "--expect-roster", help="Require the inspected roster digest."),
    expected_evidence: str | None = typer.Option(
        None, "--expect-evidence", help="Require the previewed digest for swarm summaries and cited passages.",
    ),
    seat_role: list[str] = typer.Option([], "--seat-role", help="Bind NAME=ROLE_ID or NAME=persona:ID, with optional @SHA256."),
    seat: list[str] = typer.Option(
        [], "--seat", help="Repeat NAME=PROVIDER:MODEL[?effort=LEVEL&engine=darwin] or NAME=pool:NAME.",
    ),
    minimum_votes: int | None = typer.Option(
        None, "--min-votes", min=1, help="Minimum votes for explicit seats without --preset or --method.",
    ),
    required_seat: list[str] = typer.Option([], "--require-seat", help="Repeat for each seat required to agree."),
    minimum_serving_routes: int | None = typer.Option(
        None, "--min-serving-routes", min=1, help="Minimum distinct serving routes among supporting votes.",
    ),
    minimum_model_identities: int | None = typer.Option(
        None, "--min-model-identities", min=1, help="Minimum distinct model identities among supporting votes.",
    ),
    option: list[str] = typer.Option([], "--option", help="Repeat for each alternative."),
    decision_method: str | None = typer.Option(
        None, "--method", help="Use a fixed decision method: single, self-critique, paired or facilitated.",
    ),
    seat_seconds: int = typer.Option(
        120, "--seat-timeout", min=1, help="Seconds per seat per round."
    ),
    max_parallel: int | None = typer.Option(
        None, "--max-parallel", min=1, help="Maximum voting requests in flight in a concurrent round."
    ),
    max_output_tokens: int | None = typer.Option(
        None, "--max-output-tokens", min=1, help="Answer token allowance per request. Default: 15000."
    ),
    count_reasoning_tokens: bool | None = typer.Option(
        None, "--count-reasoning-tokens/--separate-reasoning-tokens",
        help="Use a shared generation cap or a separate reasoning allowance on supported models."
    ),
    reasoning_tokens: int | None = typer.Option(
        None, "--reasoning-tokens", min=1, help="Separate reasoning allowance per request. Default: 4096."
    ),
    output_budget_fit: str | None = typer.Option(
        None, "--output-budget-fit", help="Fit separate allowances to model and context limits: answer_first or proportional."
    ),
    context_preflight: bool | None = typer.Option(
        None, "--context-preflight/--no-context-preflight",
        help="Check prepared seat context before generation and use supported server tokenizers."
    ),
    structured_ballots: bool | None = typer.Option(
        None, "--structured-ballots/--prompt-ballots",
        help="Require native schemas for all voters or use prompts. Defaults to per-seat selection.",
    ),
    line_citations: bool | None = typer.Option(
        None, "--line-citations/--quote-citations",
        help="Let seats cite displayed passage lines or copy exact quotes.",
    ),
    prior_ballot_field_bytes: int | None = typer.Option(
        None, "--prior-ballot-field-bytes", min=0,
        help="UTF-8 bytes per explanation from a prior ballot delivered to a voter. Zero disables this field cap.",
    ),
    peer_ballot_field_bytes: int | None = typer.Option(
        None, "--peer-ballot-field-bytes", min=0,
        help="UTF-8 bytes per explanation shared with a later voter in the same round. Zero disables this field cap.",
    ),
    facilitator_ballot_field_bytes: int | None = typer.Option(
        None, "--facilitator-ballot-field-bytes", min=0,
        help="UTF-8 bytes per explanation delivered to the facilitator. Zero disables this field cap.",
    ),
    shared_ballot_budget_bytes: int | None = typer.Option(
        None, "--shared-ballot-budget-bytes", min=0,
        help="Total UTF-8 bytes for visible ballot explanations per brief, across both rounds. Zero disables this cap.",
    ),
    ballot_field_chars: int | None = typer.Option(
        None, "--ballot-field-chars", min=0, max=2**31 - 1,
        help="Maximum characters in each ballot explanation. Zero leaves the length unbounded.",
    ),
    ballot_max_citations: int | None = typer.Option(
        None, "--ballot-max-citations", min=0, max=MAX_BALLOT_CITATIONS,
        help="Maximum source citations per ballot. Zero uses the standard ceiling.",
    ),
    include_prior_citation_feedback: bool | None = typer.Option(
        None, "--prior-citation-feedback/--no-prior-citation-feedback",
        help="Explain a rejected citation privately in the seat's next scheduled round.",
    ),
    include_prior_output_feedback: bool | None = typer.Option(
        None, "--prior-output-feedback/--no-prior-output-feedback",
        help="Give a seat private guidance in its next round after a ballot exceeds an output, explanation or citation limit.",
    ),
    enforce_output_budget: bool | None = typer.Option(
        None, "--enforce-output-budget/--no-enforce-output-budget",
        help="Exclude replies whose provider-reported generation exceeds the fitted token budget.",
    ),
    stop_on_transport_failure: bool | None = typer.Option(
        None, "--stop-on-transport-failure/--continue-on-transport-failure",
        help="Stop automatic rounds when every seat loses its provider connection.",
    ),
    stop_after_stable_rounds: int | None = typer.Option(
        None, "--stop-after-stable-rounds", min=0,
        help="Stop after this many matching sealed rounds. Use zero to disable.",
    ),
    hold_read_timeouts: bool | None = typer.Option(
        None, "--hold-read-timeouts/--seal-read-timeouts",
        help="Keep timed-out seat requests open for explicit retry and preserve the other ballots.",
    ),
    budget: str | None = typer.Option(
        None,
        "--budget",
        help="Share a workspace spending limit across all seats and rounds. Blind findings inherit the source budget.",
    ),
    guarded_stream: bool = typer.Option(
        False, "--guarded-stream",
        help="Use scheduled, verified text streams on supported budgeted seats and save the council.",
    ),
    rounds: int | None = typer.Option(
        None,
        "--max-rounds",
        min=1,
        max=MAX_COUNCIL_ROUNDS,
        help="Later rounds see the preceding round's sealed ballots.",
    ),
    order: str | None = typer.Option(
        None, "--order", help="Concurrent (default), fixed roster order, or facilitator-chosen order for follow-up rounds.",
    ),
    knowledge: str | None = typer.Option(
        None, "--knowledge", help="Previous-round (default) or latest. Latest shares eligible earlier ballots in sequential rounds.",
    ),
    review_between_rounds: bool = typer.Option(
        False,
        "--review-between-rounds",
        help="Record the council and return control after each nonfinal round.",
    ),
    record: bool = typer.Option(
        False,
        "--record",
        help="Save the brief, seat replies and memo in the private local journal.",
    ),
    evidence_requests: bool = typer.Option(False, "--evidence-requests", help="Record specific evidence each voter needs."),
    swarm: str | None = typer.Option(
        None, "--swarm-evidence", help="Send the selected local swarm summaries to every seat."
    ),
    blind_swarm: bool = typer.Option(False, "--blind-swarm", help="Send anonymous findings in a per-seat order and save attribution locally."),
    swarm_passages_only: bool = typer.Option(
        False, "--swarm-passages-only", help="Send granted Swarm excerpts and omit the full worker reports from voter prompts.",
    ),
    member: list[int] = typer.Option(
        [], "--member", help="Include this swarm ordinal. Repeat to select a subset."
    ),
    finding: list[str] = typer.Option(
        [], "--finding", help="Include [BATCH:]MEMBER@GENERATION[#RECEIPT] in blind review. Repeat for more."
    ),
    swarm_edit: str | None = typer.Option(
        None, "--swarm-edit", help="Review one saved BATCH/MEMBER@GENERATION:OPERATION preview and outcome.",
    ),
    spec_draft: str | None = typer.Option(
        None, "--spec-draft", metavar="BATCH/MEMBER@GENERATION[#RESULT]",
        help="Review a spec writer's saved assignment, verified draft patch and check.",
    ),
    swarm_draft: str | None = typer.Option(
        None, "--swarm-draft", metavar="BATCH/MEMBER@GENERATION[#RESULT]",
        help="Review a Swarm writer's saved assignment, verified draft patch and check.",
    ),
    repair_only: bool = typer.Option(
        False, "--repair-only", help="Review --swarm-draft from its exact failed draft to the checked repair.",
    ),
    draft_paths: list[str] = typer.Option(
        [], "--draft-path", help="Include one exact changed file from --swarm-draft. Repeat to review several files.",
    ),
    worktree: str | None = typer.Option(None, "--worktree", help="Send the selected managed worktree diff to the reviewers."),
    worktree_base: str | None = typer.Option(None, "--base", help="Exact target base for the worktree review."),
    worktree_head: str | None = typer.Option(None, "--head", help="Exact worktree candidate to review."),
    worktree_focus_paths: list[str] = typer.Option(
        [], "--worktree-focus", help="Repeat SEAT=PATH for advisory review of exact file patches.",
    ),
    verification: list[int] = typer.Option([], "--verification", help="Include a verifier receipt sequence. Repeat as needed."),
    require_recommendation: RecommendationRequirement = None,
) -> None:
    """Consult the selected seats and print the decision memo, including dissent."""
    try:
        cfg = ctx.obj or {}
        required = _recommendation_requirement(ctx, require_recommendation)
        profile = cfg.get("config_path")
        effective = None
        settings = cfg.get("early_config", {}).get("wairu", {})
        if preset is not None:
            from wairu.config.resolver import resolve_config

            effective = resolve_config(profile, track_provenance=True)
            settings = effective.values.get("wairu", {})
        report = asyncio.run(
            consult_options(
                **{**ctx.params, "require_recommendation": required},
                config=profile, grimoire=settings.get("grimoire", {}),
                council_config=settings.get("council", {}), profile_snapshot=effective,
            )
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    raise typer.Exit(council_exit_code(report, require_recommendation=required))


def _format_voting_order(plan: dict) -> str:
    reason = plan["reason"] if plan["source"] == "facilitator" else plan["reason"].replace("_", " ")
    return f"  Voting sequence · {', '.join(plan['seats'])} · {plan['source']} · {reason}"


def _format_ballot_retry_preview(report: dict) -> str:
    plan = report["ballot_retry"]
    lines = [f"Council retry preview · original seal #{plan['seal_seq']}", report["question"]]
    if carried := plan["carried"]:
        lines.append("Keep · " + ", ".join(carried))
    for name, route in plan["replacements"].items():
        lines.append(f"Replace · {name} → {route}")
        for hint in plan.get("feedback", {}).get(name, {}).values():
            lines.append(f"  {hint['instruction']}")
    if limit := plan["generation"].get("max_output_tokens"):
        lines.append(f"Seat output limit · {limit:,} tokens")
    lines.extend((f"Seat timeout · {plan['seat_seconds']}s", f"Original Council · {plan['parent']}",
                  f"Child preview · {report['council_id']}",
                  "Remove --preview and add --expect-retry CHILD_ID to run this plan."))
    return plain_output("\n".join(lines))


def _format_poll_preview(report: dict) -> str:
    plan = report["poll"]
    lines = [
        f"Poll plan · {plan['name']}",
        f"Parent · {plan['parent']} · seal #{plan['seal']}",
        report["question"],
        "Options · " + " · ".join(report["options"]),
        "Voters · independent ballots in roster order",
    ]
    for voter in plan["voters"]:
        name = voter["name"]
        count = len(report["source_grants"].get(name, ()))
        lines.append(f"  {name} · {voter['target']} · source passages {count}")
    if plan["budget"]:
        lines.append(f"Budget · {plan['budget']}")
    if group := plan.get("workgroup"):
        lines.append(f"Workgroup · {group['name']} · revision {group['revision']}")
    if answer := plan.get("answer_request"):
        lines.append(f"Evidence request · {answer['request']['id']} · {answer['request']['seat']}")
    lines.extend([f"Poll ID · {report['council_id']}", f"Plan · {plan['sha256']}"])
    return "\n".join(lines)


def _format_workgroups(report: dict | list[dict]) -> str:
    groups = [report] if isinstance(report, dict) else report
    lines = []
    for group in groups:
        lines.append(f"Workgroup · {group['name']} · revision {group['revision']}")
        if group["budget"]:
            lines.append(f"  Budget · {group['budget']}")
        for seat in group["seats"]:
            name = seat["name"]
            route = Seat.from_record(seat).target
            source = "invited" if name in group["invited"] else "parent"
            lines.append(f"  {name} · {route} · {source}")
            if role := group["roles"].get(name):
                lines.append(f"    Role · {role.partition('@')[0]}")
    return "\n".join(lines) or "No appointed workgroups."


def format_evidence_requests(rows: list[dict]) -> str:
    lines = []
    for row in rows:
        state = row.get("state", "open").replace("_", " ")
        lines.extend([
            f"{row['id']} · round {row['round']} · {row['seat']} · {row['kind']} · {state}",
            f"  Need · {row['need']}", f"  Why · {row['why']}",
        ])
        for followup in row.get("followups", ()):
            lines.append(f"  Poll · {followup['name']} · {followup['state'].replace('_', ' ')} · {followup['council_id']}")
    return "\n".join(lines) or "No sealed evidence requests."


def _serving_route_lines(record: dict) -> list[str]:
    lines = [f"  {line}" for line in context_rejection_lines(recorded_context_rejection(record))]
    if refit := recorded_context_refit(record):
        lines.append(f"  {context_refit_line(refit)}")
    if not (resolved := record.get("resolved")):
        return lines
    label = "Original serving route" if record.get("carried_from") else "Served by"
    instance = record.get("configured_instance")
    route = f"{instance} · {resolved}" if instance else resolved
    lines.append(f"  {label} {route}")
    reported = record.get("reported_model")
    if reported and reported != resolved.partition(":")[2]:
        lines.append(f"  Provider-reported model · {reported}")
    if message := COMPLETION_ISSUES.get(record.get("completion_issue")):
        lines.append(f"  {message}")
    if missing := missing_rationale_citation_ids(record):
        lines.append("  Missing rationale passages · " + ", ".join(missing))
    if message := format_citation_rejection(record):
        lines.append(f"  {message}")
    if feedback := record.get("previous_citation_feedback"):
        lines.append(f"  Received citation guidance from round {feedback['round']}")
    if feedback := record.get("previous_output_feedback"):
        round_number = feedback["round"]
        if feedback.get("issue") in {"ballot_length_limit", "ballot_citation_limit"}:
            lines.append(f"  Received ballot correction guidance from round {round_number}")
        else:
            lines.append(f"  Received shorter-ballot guidance after the round {round_number} output limit")
    lines.extend(f"  {message}" for message in format_citation_offset_corrections(record))
    lines.extend(f"  {message}" for message in format_citation_entry_corrections(record))
    return lines


def format_memo(report: dict) -> str:
    """Render the council's evidence and explicit stances in the parent terminal."""
    if (contract := report.get("consultation")) and "seats" in report:
        from wairu.sessions.council_consultation import bounded_findings

        lines = [f"Council consultation · {report['status']}", report["question"]]
        if stop := COUNCIL_STOP_TEXT.get(report.get("stop_reason")):
            lines.append(stop)
        for seat in report["seats"]:
            if seat.get("findings_audience") == "owner":
                refs = ", ".join(f"{row['id']}@{row['revision']}" for row in seat["memory_admitted"])
                state = seat["status"].replace("_", " ")
                lines.append(f"{seat['seat']} · owner-only findings · {state} · recalled {refs or 'none'}")
        for finding in bounded_findings(report["seats"], contract):
            lines.extend((f"{finding['seat']} · {finding['deliverable']}", finding["finding"],
                          f"Uncertainty · {finding['uncertainty']}", f"Objection · {finding['objection']}",
                          f"Check · {finding['verification']}"))
        return "\n".join(lines)
    heading = []
    if method := report.get("decision_method"):
        heading = [f"Decision method · {method}"]
        if stage := report.get("decision_stage"):
            heading.append(f"Assessment · {stage['state']}")
            if reason := stage.get("reason"):
                heading.append(reason.replace("_", " "))
    if followup := report.get("poll"):
        heading = [f"Poll · {followup['name']} · parent {followup['parent']} · seal #{followup['seal']}"]
        if group := followup.get("workgroup"):
            heading.append(f"Workgroup · {group['name']} · revision {group['revision']}")
        if answer := followup.get("answer_request"):
            heading.append(f"Evidence request · {answer['request']['id']} · {answer['request']['seat']}")
    if quorum := report.get("quorum"):
        heading.append(format_quorum(quorum))
    if (parallel := report.get("max_parallel")) and report.get("order", "concurrent") == "concurrent":
        heading.append(f"Concurrent voting request limit · {parallel}")
    if report.get("citation_policy") or (report.get("roster_preview") or {}).get("citation_policy"):
        heading.append("Voting requires a verified rationale citation")
    if origins := report.get("preset_sources"):
        heading.append(format_preset_sources(origins))
    if report["status"] in {"incomplete", "running", "paused"}:
        lines = [*heading, f"Council {report['council_id']} · {report['status']}"]
        if report.get("order") == "fixed":
            lines.append("Voting order · fixed roster order")
        elif report.get("order") == "facilitator":
            lines.append("Voting order · facilitator chooses follow-ups")
        if report.get("knowledge") == "latest":
            lines.append("Ballot visibility · earlier voters in this round")
        pending = {}
        for event in report["events"]:
            body = event["body"]
            kind = event["kind"]
            if kind == "council.opened":
                lines.append(body["question"])
                if body.get("transport"):
                    lines.append(f"Transport · guarded text stream · budget {body['budget_id']}")
            elif kind == "seat.started":
                pending[("seat", body["round"], body["seat"])] = (body["seat"], event["seq"])
            elif kind == "seat.phase_returned":
                lines.append(f"Round {body['round']} · {body['seat']} · {body['phase']} · {body['status']}")
            elif kind == "owner.retry_authorized":
                for item in body["requests"]:
                    pending.pop((item["role"], body["round"], item["seat"] or ""), None)
            elif kind == "seat.returned":
                seat = body["record"]
                pending.pop(("seat", body["round"], seat["seat"]), None)
                ballot = seat.get("ballot") or {}
                status = f"{seat['status']} · late after pause #{body['late_at']}" if "late_at" in body else seat["status"]
                lines.append(f"Round {body['round']} · {seat['seat']} · {status}")
                lines.extend(_serving_route_lines(seat))
                lines.extend(f"  {line}" for line in provider_diagnostic_lines(seat.get("provider_diagnostics")))
                if ballot:
                    lines.append(f"  {ballot['choice'] or 'abstained'} · {ballot['rationale']}")
                    lines.append(f"  Objection · {ballot['strongest_objection']}")
            elif kind == "round.sealed":
                lines.append(f"Round {body['round']} sealed")
            elif kind == "owner.decided" and body["action"] == "redirect":
                lines.extend(
                    (f"Revised question · {body['question']}", f"Reason · {body['reason']}")
                )
            elif kind == "facilitator.started":
                pending[("facilitator", body["for_round"], "")] = ("facilitator", event["seq"])
            elif kind == "facilitator.returned":
                pending.pop(("facilitator", body["for_round"], ""), None)
                status = f"{body['status']} · late after pause #{body['late_at']}" if "late_at" in body else body["status"]
                lines.append(f"Round {body['for_round']} · facilitator · {status}")
                lines.extend(_serving_route_lines(body))
                lines.extend(f"  {line}" for line in provider_diagnostic_lines(body.get("provider_diagnostics")))
                if plan := body.get("voting_order"):
                    lines.append(_format_voting_order(plan))
            elif kind == "owner.pause_resolved":
                request = body["request"]
                for item in body["requests"]:
                    pending.pop((item["role"], body["round"], item["seat"] or ""), None)
                if sequences := body.get("reused_ballot_sequences"):
                    lines.append("Reused late ballots · " + ", ".join(f"#{seq}" for seq in sequences))
                if request["action"] == "redirect":
                    lines.extend((f"Revised question · {request['question']}", f"Reason · {request['reason']}"))
        saved_replies = {row["started_seq"] for row in report.get("unconfirmed", []) if row.get("completion_saved")}
        accepted_openai = {row["started_seq"] for row in report.get("unconfirmed", []) if row.get("openai_response_accepted")}
        retryable = [row for row in report.get("unconfirmed", []) if row["started_seq"] not in accepted_openai]
        held_reads = {row["started_seq"] for row in report.get("unconfirmed", []) if row.get("failure") == READ_TRANSPORT_TIMEOUT}
        for (_, number, _), (label, started_seq) in pending.items():
            status = "saved completion" if started_seq in saved_replies else "outcome unconfirmed"
            if started_seq in held_reads:
                status = "provider read timed out"
            if started_seq in accepted_openai:
                status = "OpenAI accepted · resume checks the original reply"
            lines.append(f"Round {number} · {label} · {status} · request #{started_seq}")
        for row in report.get("unconfirmed", []):
            if phase := row.get("phase"):
                label = f"{row['seat']} · {phase['name']} · phase request #{phase['started_seq']}"
                if code := phase.get("status_code"):
                    label += f" · HTTP {code}"
                if code := phase.get("stream_error_code"):
                    label += f" · stream error {code}"
                lines.append(label)
        for charge in report.get("pending_round_charges", []):
            route = charge["quote"]
            lines.append(f"{charge['owner']} · {route.get('configured_instance') or route['provider']}/{route['model']} · {charge['state']}")
        if report.get("through_seq"):
            lines.append(f"Journal cursor · {report['through_seq']}")
        if decision := report.get("owner_decision"):
            lines.append(f"Owner operation · {decision['operation']}")
        if paused := report.get("pause"):
            lines.append(f"Round {paused['round']} paused at #{paused['pause_seq']}")
            resume = f"/council resume {report['council_id']} --pause-seq {paused['pause_seq']}"
            if retryable and not saved_replies and not accepted_openai:
                resume += f" --retry-unknown-at {report['through_seq']}"
            lines.append(resume)
        elif active := report.get("active"):
            pause = (
                f"/council pause {report['council_id']} --round {active['round']} "
                f"--revision {active['brief_revision']} --seal {active['seal_seq']}"
            )
            if active["resume_seq"]:
                pause += f" --after {active['resume_seq']}"
            lines.append(pause)
        if report["status"] == "incomplete" and "through_seq" in report:
            for voter in report.get("deferred_voters", ()):
                lines.append(f"{voter['seat']} · provider {voter['provider']} unavailable")
            command = ["/council", "resume", report["council_id"]]
            if receipt := report.get("authorized_retry"):
                selected = receipt["request"]["started_seq"]
                command.extend(("--retry-unknown-at", str(receipt["through_seq"]),
                                "--retry-request", str(selected)))
                lines.append(f"Request #{selected} · retry authorized, dispatch pending")
                if timeout := receipt.get("http_read_timeout"):
                    lines.append(f"Retry HTTP read timeout · {timeout}s")
                    command.extend(("--retry-read-timeout", str(timeout)))
            elif accepted_openai and retryable:
                lines.append("Resume checks accepted OpenAI replies and leaves other unconfirmed requests for review.")
            elif retryable and not saved_replies:
                pending = retryable
                phase = pending[0].get("phase") if len(pending) == 1 else None
                if phase and (authorized := phase.get("retry_authorized_at")):
                    lines.append(f"Phase retry authorized at #{authorized} · dispatch pending")
                elif phase and phase["accounting"] == "unreserved":
                    lines.append("The phase is ready to start under the original admission.")
                else:
                    command.extend(("--retry-unknown-at", str(report["through_seq"])))
                    if phase and phase.get("retryable"):
                        command.extend(("--retry-request", str(phase["started_seq"])))
                        lines.append("Retry this phase using the saved replies from earlier phases.")
                    elif phase:
                        command.extend(("--retry-request", str(pending[0]["started_seq"])))
                        lines.append("This retry starts the whole seat again.")
                    elif len(pending) == 1 and pending[0]["started_seq"] in held_reads:
                        command.extend(("--retry-request", str(pending[0]["started_seq"])))
                    else:
                        lines.append("Another attempt for each unconfirmed request requires owner consent.")
                        lines.append("Add --retry-request STARTED_SEQ to retry one request by its number.")
            lines.append(shlex.join(command))
        return "\n".join(lines)
    lines = [*heading, report["question"]]
    if stop := COUNCIL_STOP_TEXT.get(report.get("stop_reason")):
        lines.append(stop)
    if report.get("order") == "fixed":
        lines.append("Voting order · fixed roster order")
    elif report.get("order") == "facilitator":
        lines.append("Voting order · facilitator chooses follow-ups")
    if report.get("knowledge") == "latest":
        lines.append("Ballot visibility · earlier voters in this round")
    evidence = report.get("review_evidence") or {}
    if edit := evidence.get("edit"):
        lines.append(f"Recorded worker edit · {evidence['batch_id']}/{edit['member']}@{edit['generation']}"
                     f" · result #{edit['receipt']} · operation {edit['operation']} · {edit['state']}")
    if attribution := report.get("blind_swarm"):
        sources = attribution.get("sources") or [attribution]
        for source in sources:
            lines.append(f"Blind swarm findings · {source['batch_id']} through #{source['through_seq']}")
        for row in attribution["members"]:
            finding = f"  {row['finding_id']} · worker {row['id']} · generation {row['generation']}"
            if sequence := row.get("result_sequence"):
                finding += f" · result #{sequence}"
            lines.append(finding)
    if evidence.get("schema") == WORKTREE_REVIEW_SCHEMA:
        lines.extend((
            f"Worktree {evidence['assignment']}",
            f"Base {evidence['base']} · head {evidence['head']}",
            "Verifier receipts " + (", ".join(f"#{run['seq']}" for run in evidence["verifications"]) or "none"),
        ))
        if focus := evidence.get("focus"):
            lines.extend(f"  {seat} · focused advice · {', '.join(paths)}" for seat, paths in focus["seats"].items())
    if report.get("transport"):
        lines.append("Transport · guarded text stream")
    if saved := report.get("preset"):
        lines.append(f"Preset {saved['name']} · revision {saved['revision']} · {saved['sha256']}")
    for index, result in enumerate(report.get("rounds", [report]), 1):
        lines.append(f"Round {index} · {result['status']}")
        if stage := result.get("decision_stage"):
            lines.append(f"  {stage['phase'].replace('_', ' ').capitalize()}")
        if plan := result.get("voting_order"):
            lines.append(_format_voting_order(plan))
        if refresh := result.get("source_refresh"):
            lines.append(
                "Source review · " + (", ".join(refresh["review_seats"]) or "all ballots carried")
            )
        if index := result.get("source_index"):
            lines.append(f"  Source index · {index['id']} · {index['seal_scope']}")
        if result.get("source_commit"):
            lines.append(f"  Source commit · {result['source_commit']}")
        for commit in result.get("source_commits", ()):
            lines.append(f"  Source commit · {commit}")
        if result.get("source_workspace"):
            lines.append("  Sources · workspace snapshot")
        if "brief_revision" in result:
            lines.append(f"  Brief {result['brief_revision']} · {result['question']}")
        if (decision := result.get("owner_decision")) and decision["action"] == "redirect":
            lines.append(f"  Redirect · {decision['reason']}")
        if agenda := result.get("facilitation"):
            lines.append(f"Facilitator {agenda['requested']} · {agenda['status']}")
            lines.extend(f"  {line}" for line in provider_diagnostic_lines(agenda.get("provider_diagnostics")))
            lines.extend(_serving_route_lines(agenda))
            for c in agenda["challenges"]:
                lines.append(f"  {c['source']} → {c['target']} · {c['question']}")
                lines.append(f"  Source ({c['field']}) · {c['source_text']}")
        for row in result["seats"]:
            ballot = row.get("ballot")
            vote = ballot["choice"] if ballot and ballot["choice"] is not None else row["status"]
            lines.append(f"{row['seat']} ({row['requested']}) · {vote}")
            if row.get("engine") == "darwin":
                lines.append(f"  Engine · Darwin · {len(row.get('engine_phases', ()))} completed call(s)")
            lines.extend(f"  {line}" for line in provider_diagnostic_lines(row.get("provider_diagnostics")))
            lines.extend(_serving_route_lines(row))
            if row.get("role_id"):
                role = report["voter_roles"][row["seat"]]
                lines.append(f"  Role · {role['name']} {role['version']} · {role['layer']} · {role['id']}")
            if carry := row.get("carried_from"):
                origin = f"Council {carry['council_id']} · " if "council_id" in carry else ""
                lines.append(f"  Ballot carried from {origin}round {carry['round']} · no new request")
            if delivery := row.get("source_delivery"):
                lines.append(
                    f"  Source passages · {len(delivery['entries'])} · {delivery['status']}"
                )
            if assessment := row.get("evidence_assessment"):
                lines.append(f"  Evidence assessment · {assessment.replace('_', ' ')}")
            origins = row.get("source_basis_reads") or (delivery or {}).get("worker_reads", {})
            for entry, reads in origins.items():
                for read in reads:
                    lines.append(
                        f"  Worker {read['member']} · generation {read['generation']} · "
                        f"{read['batch']}/{read['id']} · passage {entry}"
                    )
                    if (confirmation := read_confirmation_label(read)) != "confirmed":
                        lines.append(f"  Read {confirmation}")
            hits = row.get("source_basis_searches") or (delivery or {}).get("search_hits", {})
            for entry, ranks in hits.items():
                for hit in ranks:
                    lines.append(
                        f"  Search rank {hit['rank']} · {hit['search_id']} · passage {entry}"
                    )
            receipts = row.get("source_basis_code", (delivery or {}).get("code_receipts", {}))
            for entry, ranks in receipts.items():
                for hit in ranks:
                    lines.append(f"  Code receipt {hit['sha256']} · hit #{hit['rank']} · passage {entry}")
            for claim in row.get("source_citations", []):
                lines.append(
                    f"  Cited {claim['field']} · {claim['entry_id']} · bytes [{claim['start']}, {claim['end']})"
                )
            if ballot:
                lines.extend(
                    (
                        f"  {ballot['rationale']}",
                        f"  Objection · {ballot['strongest_objection']}",
                        f"  Verify · {ballot['verification']}",
                    )
                )
        for option, support in result.get("support", {}).items():
            if result.get("quorum") and result["votes"][option]:
                if short := support["votes_short"]:
                    lines.append(f"{option} · {short} more {'vote' if short == 1 else 'votes'} needed")
                if missing := support["missing_required_seats"]:
                    lines.append(f"{option} · awaiting support from {', '.join(missing)}")
            if support.get("diversity_shortfall"):
                routes, models = quorum_diversity(result.get("quorum"))
                deficits = []
                if (count := support.get("distinct_routes", routes)) < routes:
                    deficits.append(f"insufficient distinct serving routes ({count} · need {routes})")
                if (count := support.get("distinct_model_identities", models)) < models:
                    deficits.append(f"insufficient distinct model identities ({count} · need {models})")
                if deficits:
                    lines.append(f"{option} · " + " · ".join(deficits))
            if unverified := support.get("unverified_model_identity_seats"):
                lines.append(f"{option} · model identity unavailable for {', '.join(unverified)}")
    lines.append(f"Recommendation · {report['recommendation'] or 'unresolved'}")
    if spend := report.get("spend"):
        lines.append(spend_line(spend))
    prefix = "workspace" if report.get("source_workspace") else "git"
    if identifier := report.get("council_id"):
        if report["status"] in ("advisory", "unresolved", "ended"):
            lines.append(f"/council discuss {identifier} drafts a follow-up from the saved decision.")
        lines.append(f"Council ID · {identifier}")
        if "source_packet_sha256" in report:
            selector = f"{prefix}:PATH" if report.get("mixed_sources") or report.get("mixed_research_sources") else "PATH"
            flag = "--sealed-sources" if report.get("research_sources") else f"--allow-source {selector}"
            lines.append(
                f"/council inspect {identifier} {flag} opens evidence in AVUI."
            )
    if boundary := report.get("boundary"):
        lines.append(
            f"Awaiting owner after round {boundary['round']}. Choose pass, redirect or end."
        )
        lines.append(f"/council ballots {report['council_id']} --round {boundary['round']} inspects the sealed votes.")
        if "source_packet_sha256" in report:
            if report.get("mixed_research_sources"):
                lines.append(
                    f"Use /council sources with --allow-source {prefix}:PATH, index:PATH or research:SNAPSHOT_ID "
                    "to preview a selective refresh."
                )
            elif report.get("mixed_sources"):
                lines.append(
                    f"Use /council sources with --allow-source {prefix}:PATH or index:PATH "
                    "for each origin to preview a selective refresh."
                )
            elif not report.get("research_sources"):
                lines.append(
                    "Use /council sources with --allow-source for each path to preview a selective refresh."
                )
        lines.append(
            f"/council review {report['council_id']} pass --seal {boundary['seal_seq']} --revision {boundary['brief_revision']}"
        )
    if report.get("ended_by_owner") or report.get("ended_by_pause"):
        lines.append("Ended by owner")
    if interrupted := report.get("interrupted_round"):
        lines.append(
            f"Round {interrupted['round']} interrupted · {len(interrupted['settled'])} settled · "
            f"{len(interrupted['late'])} late · {len(interrupted['unconfirmed'])} unconfirmed"
        )
    if rows := report.get("evidence_requests"):
        lines.extend(["Evidence requests", format_evidence_requests(rows[:12]),
                      f"/council requests {report['council_id']} · Reopen requests and linked polls"])
    retry_origin = next((row["feedback_source"] for row in report.get("seats", ())
                         if row.get("feedback_source") and not row.get("carried_from")), None)
    if retry_origin:
        lines.append(f"Retry guidance from Council {retry_origin['council_id']} · seal #{retry_origin['seal_seq']}")
    return "\n".join(lines)


def _council_context(tokens):
    from typer.main import get_command

    verb, *values = tokens
    cmd = get_command(app).commands.get(verb)
    if cmd is None:
        raise ValueError("Use /council run, poll, polls, plan, memo, ballots, audit, audits, discuss, requests, workgroup, workgroups, pause, review, resume, retry-ballots, sources, inspect, reads, index-search, index-search-revoke, roles, presets, preview-memory, list, show, diff, compare, rank, timeline, usage or watch")
    try:
        context = cmd.make_context(f"/council {verb}", values, help_option_names=[])
    except Exception as exc:
        # Typer may use its vendored Click. Keep parser diagnostics on the session console.
        raise ValueError(str(exc)) from exc
    return verb, context


async def council_memo_command(args, journal, workspace):
    _, context = _council_context(["memo", *shlex.split(args)])
    with context:
        return await _memo_in_terminal(journal, workspace, context.params)


async def council_ballots_command(args, journal, workspace):
    _, context = _council_context(["ballots", *shlex.split(args)])
    with context:
        return await asyncio.to_thread(_ballots_output, journal, workspace, **context.params)


async def council_audits_command(args, journal, workspace):
    _, context = _council_context(["audits", *shlex.split(args)])
    with context:
        return await asyncio.to_thread(_audits_output, journal, workspace, **context.params)


async def _memo_in_terminal(journal, workspace, parameters):
    text, catalog = await asyncio.to_thread(_memo_output, journal, workspace, **parameters)
    return _memo_catalog_message(catalog) if catalog is not None else text


async def council_discussion_command(args, journal, workspace, conversation):
    _, context = _council_context(["discuss", *shlex.split(args)])
    with context:
        return await asyncio.to_thread(
            _discussion_text, journal, workspace, **context.params, owning_session=conversation,
        )


async def council_timeline_snapshot(args):
    from wairu.sessions.trace_timeline import inspect_local_council_timeline

    _, context = _council_context(["timeline", *shlex.split(args)])
    with context:
        return await asyncio.to_thread(
            inspect_local_council_timeline, context.params["council_id"], context.params["capture"],
            recorded_captures=context.params["recorded_captures"],
        )


async def council_evidence_snapshot(args: str, *, config_path: Path | None = None) -> tuple[dict, bool]:
    """Read the shared inspect options without taking a model or journal lease."""
    verb, context = _council_context(shlex.split(args))
    if verb != "inspect":
        raise ValueError("Expected the council inspect command")
    with context:
        options = dict(context.params)
    as_json = options.pop("json_output")
    claims = options.pop("claims")
    snapshot = await scan_evidence_in_thread(inspect_sources, **options, config_path=config_path)
    return select_claim_pair(snapshot, claims), as_json


def _preview_run_draft(context, report: dict) -> str:
    """Rebuild a run from parsed values, preserving argument boundaries."""
    args = ["/council", "run"]
    evidence = report.get("evidence_preview", {})
    pinned = bool(evidence.get("worktree", {}).get("reviewer_profile_sha256"))
    if not pinned:
        args.append(f"--question={report['question']}")
        args.extend(f"--option={value}" for value in report["options"])
    handled = {"question", "question_file", "option", "preview_only", "expected_roster", "expected_evidence", "preset"}
    for parameter in context.command.params:
        if parameter.name in handled or context.get_parameter_source(parameter.name).name == "DEFAULT":
            continue
        value = context.params[parameter.name]
        name = parameter.opts[0]
        if parameter.is_flag:
            if value:
                args.append(name)
            elif value is False and parameter.secondary_opts:
                args.append(parameter.secondary_opts[0])
        elif value is not None:
            values = value if parameter.multiple else (value,)
            args.extend(f"{name}={entry}" for entry in values)
    if context.params["preset"]:
        preset = report["preset"]
        args.append(f"--preset={preset['name']}@{preset['sha256']}")
    inherited = any(context.params.get(key) for key in ("blind_swarm", "swarm_edit", "spec_draft", "swarm_draft"))
    inherited = inherited and context.params["budget"] is None
    if inherited and (budget := report["roster_preview"]["budget_id"]):
        args.append(f"--budget={budget}")
    if not pinned:
        args.extend(("--expect-roster", report["roster_preview"]["sha256"]))
    if evidence:
        args.extend(("--expect-evidence", evidence["sha256"]))
    return shlex.join(args)


async def council_command(
    session: REPLSession, args: str, *, on_run_preview: Callable[[dict, str], str] | None = None,
    on_retry_review: Callable[[dict], str] | None = None,
    on_discussion: Callable[[str], str] | None = None,
    on_archive_proposal: Callable[[str], str] | None = None,
) -> str:
    """Use the same run options as the CLI without nesting an event loop or closing the session."""

    if args.casefold().split(maxsplit=1)[:1] == ["ask"]:
        return "Use /council ask in AVUI to open the picker, or /council run to supply the complete roster here."
    tokens = shlex.split(args)
    if not tokens or tokens in (["help"], ["--help"], ["run", "--help"]):
        return (
            '/council run --question "Decision?" --option A --option B '
            "--seat reviewer=PROVIDER/MODEL --seat verifier=PROVIDER/MODEL\n"
            "Use /council roles to inspect voting instructions or /council roles --personas for persona seats. "
            "Select with --seat-role NAME=ID. Add --max-rounds 2 --facilitator PROVIDER/MODEL for a moderated follow-up. "
            "Use --order fixed for roster order or --order facilitator for a facilitator-chosen follow-up. Add --knowledge latest to share eligible earlier ballots. Use --review-between-rounds for owner decisions or --record to reopen the memo. --question-file, --seat-timeout, --budget, "
            "and --guarded-stream for supported budgeted seats are available. "
            "--max-parallel bounds in-flight voting requests in concurrent rounds. Use --max-output-tokens, "
            "--reasoning-tokens or --count-reasoning-tokens to adjust this run's generation limits. "
            "Use --shared-ballot-budget-bytes to bound the earlier ballot text in each brief. "
            "Use --hold-read-timeouts to preserve completed ballots while you retry a timed-out request. "
            "Use --structured-ballots on supported direct routes to constrain the ballot format. "
            "Use --line-citations to cite numbered rows of the passages admitted to each seat. "
            "Use /council tool on PRESET --budget ID to let the assistant consult that Council in this conversation. "
            "Use /council tool proposal PRESET --budget ID to review an archived read proposed by the assistant. "
            "Use /council tool to see remaining calls or /council tool off to disable it. "
            "Use /council preview-memory PRESET 'QUESTION' to inspect private lesson selection locally. "
            "Use /council show ID to get the active round and its pause command. "
            "Use --require-citations with a source passage for every voting seat. "
            "Use /council watch ID for a live activity snapshot. "
            "Use /council history [--workspace] to browse sealed decisions. "
            "Use /council poll PARENT NAME --question TEXT --option A --option B --preview for a named follow-up. "
            "Use --method single, self-critique, paired or facilitated to select a fixed decision method. "
            "Use --min-votes N and --require-seat NAME to set quorum for an explicit roster. "
            "Use /council usage ID to inspect spend and token usage for one council. "
            "Use /council memo ID [--shareable] [--retain-artifacts] to export a closed decision. "
            "Use /council ballots ID [SEAT] [--round N] to inspect a sealed round. "
            "Use /council retry-ballots ID --replace SEAT=INSTANCE:MODEL --preview to keep valid votes and replace failed seats. "
            "Use /council audit ID SEAT --reviewer INSTANCE:MODEL to review one vote against its cited passages. "
            "Use /council audits ID [--round N] [--seat NAME] to find the saved reviews. "
            "Use --cite-receipt SEAT=PATH#RANK on a council run or poll to grant a verified code search hit. "
            "Use /council rank ID to compare first-round ballots before revealing their authors. "
            "Use /council discuss [ID|latest] [--focus TEXT] to draft a follow-up in chat. "
            "Use /council plan ID or /council plan latest to preview a sealed decision as a reviewable session plan. "
            "Add --evidence-requests to a run and use /council requests ID to reopen its sealed requests. "
            "Use /council workgroup PARENT NAME --member SEAT --invite NAME=PROVIDER/MODEL to appoint future voters. "
            "/council workgroups PARENT lists them. Use --workgroup NAME when opening a poll. "
            "Use --worktree ID --base SHA --head SHA --verification SEQ for a pinned patch review. "
            "Use --swarm-draft BATCH/MEMBER@GENERATION to review a verified writer draft. "
            "Use --spec-draft for an OpenSpec or Spec Kit task. "
            "Use --blind-swarm --finding BATCH:MEMBER@GENERATION to review exact saved reports across batches. "
            "Use --cite-required-reads SEAT=BATCH:MEMBER@GENERATION to grant the checked ranges of a selected finding. "
            "Use --cite-finding SEAT=BATCH:MEMBER@GENERATION[#RESULT]/CHECK_ID to grant one quotation and its check. "
            "Use --swarm-evidence BATCH with --member and optional --blind-swarm. --trace-file FILE captures timing and outcomes. Use --cite SEAT=PATH:FIRST-LAST for source lines or --cite-json SEAT=PATH#POINTER for a JSON value. /council reads BATCH lists worker reads for --cite-read SEAT=BATCH/#SEQUENCE or SEAT=BATCH/READ_ID. /council index-search INDEX_ID --allow-source PATH --vector-file FILE records hits for --cite-search SEAT=SEARCH_ID/RANK. /council index-search-revoke SEARCH_ID withdraws future admission. /council sources ID --allow-source PATH checks it against HEAD. /council inspect ID --allow-source PATH opens the evidence view in AVUI. Use /council presets to inspect named rosters and --preset NAME to select one.\n/council list · /council show COUNCIL_ID"
        )
    if tokens[0].casefold() == "tool":
        from wairu.repl.council_tool import council_tool_command

        return await council_tool_command(session, tokens[1:], on_archive_proposal=on_archive_proposal)
    if tokens[0].casefold() == "history":
        from wairu.sessions.council_history import read_council_decision_page

        if tokens[1:] not in ([], ["--workspace"]):
            raise ValueError("Use /council history [--workspace].")
        page = await asyncio.to_thread(
            read_council_decision_page, default_journal(), str(Path.cwd().resolve()),
            parent=None if len(tokens) > 1 else session.session_id,
        )
        text = _format_council_list(page["decisions"]) or "No sealed council decisions in this scope."
        return text + "\nUse /council list for more decisions." if page["next_before"] is not None else text
    if tokens[0] == "index-register":
        raise ValueError("Run wairu council index-register from the workspace terminal")
    if tokens[0] == "inspect":
        snapshot, _ = await council_evidence_snapshot(args, config_path=getattr(session, "config_path", None))
        return json.dumps(snapshot, ensure_ascii=True, indent=2)
    if tokens[0] == "timeline":
        from wairu.sessions.trace_timeline import format_timeline

        return format_timeline(await council_timeline_snapshot(shlex.join(tokens[1:])))
    verb, context = _council_context(tokens)
    with context:
        if verb == "preview-memory":
            report = await asyncio.to_thread(_preview_memory, session.config_path, **context.params)
            return json.dumps(report, ensure_ascii=False, indent=2)
        if verb == "watch":
            from wairu.sessions.council_watch import watch_council

            records = []
            follow_captures = context.params["recorded_captures"]
            await asyncio.to_thread(
                watch_council, default_journal(), str(Path.cwd().resolve()), context.params["council_id"],
                records.append, once=True, recorded_captures=follow_captures,
            )
            if context.params["json_output"]:
                if follow_captures:
                    return "\n".join(map(json.dumps, records))
                return json.dumps(records[0], ensure_ascii=True, indent=2)
            return "\n".join(map(_format_watch_record, records))
        if verb == "memo":
            return await _memo_in_terminal(default_journal(), str(Path.cwd().resolve()), context.params)
        if verb == "ballots":
            return await asyncio.to_thread(_ballots_output, default_journal(), str(Path.cwd().resolve()), **context.params)
        if verb == "audits":
            return await asyncio.to_thread(_audits_output, default_journal(), str(Path.cwd().resolve()), **context.params)
        if verb == "audit":
            report = await audit_ballot(session=session, config=session.config_path, **context.params)
            if context.params["preview_only"]:
                return json.dumps(report, ensure_ascii=True, indent=2)
            origin = report["audit_of"]
            header = f"Ballot audit · {origin['council_id']} · round {origin['round']} · {origin['seat']}"
            return header + "\n" + format_memo(report)
        if verb == "discuss":
            text = await asyncio.to_thread(_discussion_text, default_journal(), str(Path.cwd().resolve()),
                                           **context.params, owning_session=session.session_id)
            return on_discussion(text) if on_discussion else text
        if verb == "diff":
            return await asyncio.to_thread(_round_diff, **context.params)
        if verb == "compare":
            return await asyncio.to_thread(_compare_saved_decisions, **context.params)
        if verb == "rank":
            return await asyncio.to_thread(_rank_ballots, **context.params, conversation=session)
        if verb == "plan":
            if context.params["at"] is not None and (not session._record_coding_turns or session.active_engine != "lite"):
                raise ValueError("Planning requires --engine lite --record-turns")
            result = await asyncio.to_thread(_workspace_plan, **context.params, owning_session=session.session_id)
            return format_council_plan(result)
        if verb == "index-search":
            report = await search_index(**context.params, session=session)
            return json.dumps(report, ensure_ascii=True, indent=2)
        if verb == "index-search-revoke":
            report = await asyncio.to_thread(revoke_search, context.params["search_id"])
            return json.dumps(report, ensure_ascii=True, indent=2)
        if verb == "roles":
            runtime = session._require_grimoire_runtime()
            return json.dumps(await asyncio.to_thread(_role_info, runtime, **context.params), ensure_ascii=False, indent=2)
        if verb == "list":
            rows = await asyncio.to_thread(recorded_councils, **context.params)
            scope = "for this conversation" if context.params["session"] else "in this workspace"
            return _format_council_list(rows) or f"No recorded councils {scope}."
        if verb == "polls":
            rows = await asyncio.to_thread(_workspace_polls, **context.params)
            return "\n".join(f"{row['poll']['name']} · {row['state']} · {row['council_id']}" for row in rows) or "No follow-up polls."
        if verb == "requests":
            return format_evidence_requests(await asyncio.to_thread(_workspace_requests, **context.params))
        if verb == "workgroups":
            return _format_workgroups(await asyncio.to_thread(_workspace_workgroups, **context.params))
        if verb == "workgroup":
            report = await appoint_workgroup(
                **context.params, config=getattr(session, "config_path", None), session=session,
            )
            return _format_workgroups(report)
        if verb == "poll":
            report = await poll_options(session=session, **context.params)
            return _format_poll_preview(report) if context.params["preview_only"] else format_memo(report)
        if verb == "reads":
            rows = await asyncio.to_thread(_workspace_reads, **context.params)
            return "\n".join(
                f"#{r['sequence']} · member {r['member']} · generation {r['generation']} · "
                f"{json.dumps(r['source'], ensure_ascii=True)} · {r['first']}:{r['first_column']}–"
                f"{r['last']}:{r['end_column']} · "
                f"{read_confirmation_label(r)} · {r['batch']}/{r['id']}"
                for r in rows
            ) or "No matching worker reads."
        if verb == "sources":
            report = await scan_evidence_in_thread(
                compare_sources, **context.params, config_path=getattr(session, "config_path", None),
            )
            lines = [f"Source comparison · round {report['round']} · seal {report['seal_seq']}"]
            if index := report.get("compared_index"):
                lines.append(f"Compared index · {index['id']} · {index['seal_scope']}")
            if commit := report["compared_commit"]:
                lines.append(f"Compared commit · {commit}")
            if report.get("workspace_sources"):
                lines.append("Compared source · current workspace")
            for entry in report["entries"]:
                location = (
                    f" · bytes [{entry['start']}, {entry['end']})" if "start" in entry else ""
                )
                path = entry.get("source", "Withheld source")
                label = path if path.isprintable() else json.dumps(path, ensure_ascii=True)
                if "json_pointer" in entry:
                    label += " · JSON Pointer " + json.dumps(entry["json_pointer"], ensure_ascii=True)
                if origin := entry.get("origin"):
                    label = f"{origin}:{label}"
                lines.append(f"{label} · {entry['status']}{location}")
                lines.append(f"  Entry · {entry['entry_id']}")
                if "successor_json_pointer" in entry:
                    lines.append("  Proposed JSON Pointer " + json.dumps(entry["successor_json_pointer"], ensure_ascii=True))
                if "passages" in report and entry["entry_id"] in report["passages"]:
                    versions = (
                        ("Original", entry["entry_id"]),
                        ("Proposed", entry.get("successor_id")),
                    )
                    for title, key in versions:
                        if key is None:
                            lines.append("  Proposed · omitted from this round")
                            continue
                        passage = report["passages"][key]
                        # JSON quoting keeps terminal controls and newlines inside the source value.
                        quoted = json.dumps(passage["text"], ensure_ascii=True)
                        lines.append(f"  {title} [{passage['start']}, {passage['end']}) · {quoted}")
            for seat in report["seats"]:
                for claim in seat["cited_claims"]:
                    lines.append(f"{seat['seat']} · {claim['field']} · {claim['status']}")
            lines.append(f"Comparison · {report['comparison_sha256']}")
            lines.append("Seats needing review · " + (", ".join(report["review_seats"]) or "none"))
            live = await asyncio.to_thread(recorded_memo, report["council_id"])
            if stranded := report.get("stranded_rationale_requirements"):
                lines.append("Refresh requires replacement passages for · " + ", ".join(stranded))
            elif live.get("boundary", {}).get("seal_seq") == report["seal_seq"]:
                command = ["/council", *refresh_arguments(
                    report, context.params["allow_source"], context.params["replace"]
                )]
                if all(arg.isprintable() for arg in command):
                    lines.append("To accept at this owner boundary · " + shlex.join(command))
                else:
                    lines.append(
                        "Approval arguments (JSON) · " + json.dumps(command, ensure_ascii=True)
                    )
            return "\n".join(lines)
        if verb == "show":
            index = context.params["council_id"]
            if (owner := getattr(session, "session_id", None)) and (pending := await asyncio.to_thread(
                unopened_private_council, default_journal(), str(Path.cwd().resolve()), owner, index,
            )):
                state = "ready to open" if pending.launch else "opening data unavailable"
                return f"Private Council {index} · {state}\nParent turn {pending.call.effect['turn']}"
            return format_memo(await asyncio.to_thread(recorded_memo, context.params["council_id"]))
        if verb == "usage":
            return format_council_usage(await asyncio.to_thread(_workspace_usage, **context.params))
        if verb == "pause":
            receipt = await pause_options(session=session, **context.params)
            return f"Round {receipt['round']} paused at #{receipt['pause_seq']} · {receipt['council_id']}"
        if verb == "resume":
            review = on_retry_review is not None and tokens == ["resume", context.params["council_id"]]
            report = await resume_options(session=session, review_unknown=review, **context.params)
            if review and report["status"] == "incomplete":
                if not report.get("authorized_retry") and any(
                    request.get("openai_response_accepted") for request in report.get("unconfirmed", ())
                ):
                    report = await resume_options(session=session, **context.params)
                if report["status"] == "incomplete" and (report.get("authorized_retry") or any(
                    not request.get("openai_response_accepted") for request in report.get("unconfirmed", ())
                )):
                    return on_retry_review(report)
            return format_memo(report)
        if verb == "review":
            return format_memo(await review_options(session=session, **context.params))
        if verb == "retry-ballots":
            report = await retry_ballot_options(session=session, config=session.config_path, **context.params)
            return _format_ballot_retry_preview(report) if context.params["preview"] else format_memo(report)
        section, effective = {}, None
        if verb in {"presets", "run"}:
            from wairu.config.resolver import resolve_config

            effective = await asyncio.to_thread(
                resolve_config, getattr(session, "config_path", None), track_provenance=True,
            )
            section = effective.values.get("wairu", {}).get("council", {})
        if verb == "presets":
            if (name := context.params["forget"]) is not None:
                if context.params["name"] is not None:
                    raise ValueError("Use /council presets NAME or /council presets --forget NAME.")
                await asyncio.to_thread(forget_council_preset, session.config_path, name)
                return f"Forgot local council preset {name}."
            catalog = await asyncio.to_thread(council_presets_for_profile, session.config_path, section)
            rows = _preset_rows(catalog, context.params["name"], section, effective)
            lines = []
            for row in rows:
                lines.append(
                    f"{row['name']} · revision {row['revision']} · {row['max_rounds']} round(s) · up to {row['max_model_calls']} model calls"
                )
                lines.append("  " + ", ".join(row["seats"]))
                if row.get("order") == "fixed":
                    lines.append("  Voting order · fixed roster order")
                elif row.get("order") == "facilitator":
                    lines.append("  Voting order · facilitator chooses follow-ups")
                if row.get("knowledge") == "latest":
                    lines.append("  Ballot visibility · earlier voters in this round")
                for name, role_id in row.get("roles", {}).items():
                    lines.append(f"  {name} · {role_id}")
                if origins := row.get("preset_sources"):
                    lines.append(f"  {format_preset_sources(origins)}")
                if row["facilitator"]:
                    lines.append(f"  Facilitator · {row['facilitator']}")
                lines.append(f"  --preset {row['name']}@{row['sha256']}")
            return "\n".join(lines) or "No council presets configured."
        report = await consult_options(session=session, council_config=section, profile_snapshot=effective, **context.params)
        if context.params["preview_only"]:
            if on_run_preview:
                return on_run_preview(report, _preview_run_draft(context, report))
            return json.dumps(report, ensure_ascii=False, indent=2)
        return format_memo(report)
