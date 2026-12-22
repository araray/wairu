"""Operator controls for the model-facing private Council tool."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import time
from pathlib import Path


def admit_private_council_scope(session, source):
    """Keep a stale catalog grant out of a fresh parent turn."""
    from wairu.exceptions import ConfigurationError
    from wairu.sessions.council_roles import private_council_role_runtime, voter_roles
    from wairu.sessions.journal import contract_digest

    scope = source.recorded_scope()
    launch = (scope or {}).get("launch", {})
    if prompt := launch.get("voter_prompt"):
        message = "The private Council voting roles changed. Enable the Council tool again or use /council tool off."
        try:
            runtime = private_council_role_runtime(session._wairu_config_section("grimoire"))
            live = voter_roles(runtime, launch["preset"]["roles"], prompt["base"])
        except (ConfigurationError, ValueError) as exc:
            raise ValueError(message) from exc
        if contract_digest(live) != contract_digest(prompt["roles"]):
            raise ValueError(message)
    return scope


def _consultation_options(session, question, options, budget, preset, seat_seconds, seats, *, consultation=None):
    return {"question_file": None, "question": question, "seat": [], "option": [] if consultation else list(options),
            "seat_seconds": seat_seconds, "consultation": consultation, "rounds": None, "record": True,
            "facilitator": None, "budget": budget, "swarm": None, "member": [], "session": session, "preset": preset,
            "guarded_stream": any(seat.pool_name for seat in seats), "council_config": session._wairu_config_section("council")}


async def resume_unopened_council(session, pending, **trace_options):
    from wairu.cli.commands.council import consult_options
    from wairu.sessions.private_council import DARWIN_COUNCIL_EFFECT, restore_private_launch

    engine = "darwin" if pending.call.effect["schema"] == DARWIN_COUNCIL_EFFECT else "lite"
    with session.use_recorded_engine(engine):
        if session.active_engine != engine:
            raise ValueError(f"Switch to {engine} to resume this private Council in its original conversation")
        preset, seat_seconds, generation = restore_private_launch(pending.launch)
        members = (*preset.seats, *([preset.facilitator] if preset.facilitator else []))
        return await consult_options(
            **_consultation_options(session, pending.question, pending.options, pending.admission.budget_id,
                                    preset, seat_seconds, members, consultation=pending.admission.consultation(pending.options)),
            expected_roster=pending.admission.roster_sha256, private_call=pending.call,
            private_source_packet=pending.launch.get("source_packet"), private_generation_policy=generation, **trace_options,
        )


async def launch_reviewed_lite_council(session, receipts, effect):
    from wairu.sessions.private_council import unopened_private_council

    pending = await asyncio.to_thread(
        unopened_private_council, receipts.journal, receipts.workspace, session.session_id, effect["child"],
    )
    if pending is None or pending.call.effect != effect or effect["turn"] != receipts.id:
        raise ValueError("The saved Council proposal has no matching unopened effect.")
    return await resume_unopened_council(session, pending)


class RecoveredDarwinCouncil:
    """Render the original scope and open only the new effect bound to it."""

    def __init__(self, session, writer, scope):
        from wairu.plugins.council_consult import LocalCouncilConsult

        self._session = session
        self._writer = writer
        self._scope = scope
        self._catalog = LocalCouncilConsult.recovery_catalog(scope)

    def recorded_scope(self):
        return self._scope

    def get_tool_definitions(self):
        return self._catalog.get_tool_definitions()

    def review_arguments(self, arguments):
        return self._catalog.review_arguments(arguments, saved=True)

    async def execute(self, tool_name, arguments, *, effect):
        from wairu.sessions.private_council import unopened_private_council

        writer = self._writer
        pending = await asyncio.to_thread(
            unopened_private_council, writer.journal, writer.workspace, writer.parent, effect["child"],
        )
        if pending is None or pending.call.effect != effect or effect["turn"] != writer.id:
            raise ValueError("The saved Council proposal has no matching unopened effect.")
        return await resume_unopened_council(self._session, pending)


async def council_tool_command(session, arguments: list[str], *, on_archive_proposal=None) -> str:
    """Bind the parent assistant to an owner-selected Council preset and budget."""
    prior = getattr(session, "_agent_council", None)
    if not arguments or arguments == ["status"]:
        if prior is not None and (remaining := prior.remaining_calls):
            grant = prior.admission
            consent = "automatic" if grant.automatic else "approve each call"
            seconds = max(0, round(grant.expires_at - time.monotonic()))
            engines = {"lite": "Lite", "darwin": "Darwin", "auto": "Lite and Darwin"}
            engine = engines.get(getattr(session, "_agent_council_engine", None))
            return (f"Private Council tool · {grant.mode} · {remaining} calls left · {seconds}s "
                    f"· budget {grant.budget_id} · {consent}."
                    + (f" Available in {engine}." if engine else "")
                    + (" Each finding requires a verified citation." if grant.require_source_citations else "")
                    + (f" Parent excerpts up to {grant.parent_evidence_bytes} bytes." if grant.parent_evidence_bytes else "")
                    + (" Findings stay in the owner's Council report." if grant.owner_memory else ""))
        return "No private Council calls available. Use /council tool on PRESET --budget ID."
    if arguments == ["off"]:
        if prior is not None:
            prior.revoke()
            session._agent_council = None
            session._agent_council_engine = None
            if session._tool_dispatcher is not None:
                session._tool_dispatcher.remove_source(prior)
        return "Private Council tool disabled."
    from wairu.sessions.council_research import (
        CONVERSATION_RESEARCH_SELECTOR,
        CONVERSATION_SWARM_RESEARCH_SELECTOR,
        RESEARCH_SELECTOR,
        research_receipt,
    )

    usage = (
        "Use /council tool on PRESET --budget ID [--automatic] [--consultation] "
        "[--cite SEAT=PATH:FIRST-LAST] [--source-ref REF] "
        "[--cite-read SEAT=BATCH/READ_ID] [--source-workspace | --source-archive] "
        f"[--cite-receipt SEAT=RECEIPT#RANK, {RESEARCH_SELECTOR}, {CONVERSATION_RESEARCH_SELECTOR}, "
        f"or {CONVERSATION_SWARM_RESEARCH_SELECTOR}] "
        "[--cite-dialogue SEAT=TURN@CLOSING_SEQUENCE[:FIRST-LAST]] "
        "[--cite-file-read SEAT=TURN#RECEIPT[.BATCH]:FIRST-LAST] "
        "[--cite-draft SEAT=BATCH/MEMBER@GENERATION#RESULT] "
        "[--draft-path SEAT=PATH] [--repair-only] "
        "[--require-source-citations] [--parent-evidence-bytes N], or /council tool off. "
        "Use /council tool proposal PRESET --budget ID to review a proposed archived read."
    )
    if len(arguments) < 4 or arguments[0] not in {"on", "proposal"} or arguments[2] != "--budget":
        raise ValueError(usage)
    preview_proposal = arguments[0] == "proposal"
    flags, citations, reads, receipts, drafts, source_ref = set(), [], [], [], [], None
    dialogue, file_reads = [], []
    draft_paths = []
    parent_evidence_bytes = None
    archive_proposal = None
    remaining = iter(arguments[4:])
    for option in remaining:
        if option in {"--automatic", "--consultation", "--require-source-citations", "--repair-only",
                      "--source-workspace", "--source-archive"} and option not in flags:
            flags.add(option)
        elif option == "--parent-evidence-bytes" and parent_evidence_bytes is None:
            try:
                parent_evidence_bytes = int(next(remaining, ""))
            except ValueError:
                raise ValueError("Use --parent-evidence-bytes with a nonnegative integer.") from None
        elif option == "--archive-proposal" and archive_proposal is None:
            value = next(remaining, "")
            reference, separator, seal = value.partition("@")
            if (not reference or (preview_proposal and separator)
                    or (not preview_proposal and not re.fullmatch(r"[a-f0-9]{64}", seal))):
                raise ValueError("Review the archived read with /council tool proposal PRESET --budget ID.")
            archive_proposal = value
        elif (option in {"--cite", "--cite-read", "--cite-receipt", "--cite-dialogue", "--cite-file-read", "--cite-draft", "--draft-path"}
              or (option == "--source-ref" and source_ref is None)):
            value = next(remaining, "")
            if not value or value.startswith("--"):
                raise ValueError(usage)
            if option == "--cite":
                citations.append(value)
            elif option == "--cite-read":
                reads.append(value)
            elif option == "--cite-receipt":
                receipts.append(value)
            elif option == "--cite-dialogue":
                dialogue.append(value)
            elif option == "--cite-file-read":
                file_reads.append(value)
            elif option == "--cite-draft":
                drafts.append(value)
            elif option == "--draft-path":
                draft_paths.append(value)
            else:
                source_ref = value
        else:
            raise ValueError(usage)

    from wairu.cli.commands.council import consult_options
    from wairu.sessions.council import council_generation_policy
    from wairu.sessions.council_consultation import consultation_contract
    from wairu.sessions.council_presets import council_presets_for_profile, resolve_preset
    from wairu.sessions.council_roles import private_council_role_runtime
    from wairu.sessions.private_council import (
        PrivateCouncilCall,
        freeze_private_council_sources,
        private_council_limits,
        private_council_source,
    )

    dispatcher = session._tool_dispatcher
    client = session._llmcore
    engine = session.active_engine
    if dispatcher is None or client is None or (engine not in {"lite", "darwin"} and not session.recorded_auto):
        raise ValueError("Select a working Lite or Darwin model before enabling the private Council tool.")
    if engine == "darwin" and not session.darwin_recording_enabled:
        raise ValueError("Enable recorded Darwin turns for the private Council tool.")
    if engine == "auto" and not session.darwin_recording_enabled:
        engine = "lite"
    engines = {"lite", "darwin"} if engine == "auto" else {engine}
    source_session = session.session_id
    workspace = Path.cwd().resolve()
    proposal_reference = None
    if preview_proposal or archive_proposal is not None:
        from wairu.sessions.council_archive_proposals import (
            parse_archive_proposal_reference,
            saved_archive_proposal,
        )
        from wairu.sessions.journal import default_journal

        if engine == "lite" and not session._record_coding_turns:
            raise ValueError("Use a recorded conversation to review a proposed archived Council read.")
        if (flags - {"--require-source-citations"} or citations or reads or receipts or dialogue or file_reads or drafts
                or draft_paths or source_ref is not None or parent_evidence_bytes is not None):
            raise ValueError("An archived read proposal uses its own source scope and per-call approval.")
        reference = archive_proposal.partition("@")[0] if archive_proposal is not None else None
        proposal_reference, reads = await asyncio.to_thread(
            saved_archive_proposal, default_journal(), str(workspace), source_session, reference,
        )
        flags.update(("--consultation", "--source-archive"))
    automatic = "--automatic" in flags
    budget = arguments[3]

    def settings():
        return session._wairu_config_section("council")

    preset = resolve_preset(council_presets_for_profile(session.config_path, settings()), arguments[1])
    snapshot = preset.snapshot()
    coordination = session._wairu_config_section("coordination")
    if "--consultation" in flags:
        coordination = {**coordination, "council_tool_mode": "consultation"}
    if "--require-source-citations" in flags:
        coordination = {**coordination, "council_tool_require_source_citations": True}
    if parent_evidence_bytes is not None:
        coordination = {**coordination, "council_tool_parent_evidence_bytes": parent_evidence_bytes}
    if citations or reads or receipts or dialogue or file_reads or drafts:
        coordination = {
            **coordination,
            "council_tool_citations": citations,
            "council_tool_read_receipts": reads,
            "council_tool_source_workspace": False,
            "council_tool_source_archive": False,
            "council_tool_search_receipts": [spec for spec in receipts if not research_receipt(spec)],
            "council_tool_research_receipts": [spec for spec in receipts if research_receipt(spec)],
            "council_tool_dialogue_receipts": dialogue,
            "council_tool_file_receipts": file_reads,
            "council_tool_draft_receipts": drafts,
            "council_tool_draft_paths": [],
            "council_tool_draft_repair_only": False,
        }
        if not (citations or reads) or drafts:
            coordination["council_tool_source_ref"] = "HEAD"
    if draft_paths:
        coordination = {**coordination, "council_tool_draft_paths": draft_paths}
    if "--repair-only" in flags:
        coordination = {**coordination, "council_tool_draft_repair_only": True}
    if "--source-workspace" in flags:
        if source_ref is not None:
            raise ValueError("Choose either --source-workspace or --source-ref for private Council reads.")
        coordination = {**coordination, "council_tool_source_workspace": True, "council_tool_source_ref": "HEAD"}
    if "--source-archive" in flags:
        if source_ref is not None:
            raise ValueError("Use --source-archive without --source-ref for historical worker reads.")
        coordination = {**coordination, "council_tool_source_archive": True, "council_tool_source_ref": "HEAD"}
    if source_ref is not None:
        if coordination.get("council_tool_draft_receipts"):
            raise ValueError("With --cite-draft, file passages resolve at the verified passing draft revision.")
        coordination = {**coordination, "council_tool_source_ref": source_ref}
        if not (coordination.get("council_tool_citations") or coordination.get("council_tool_read_receipts")):
            raise ValueError("Choose passages with --cite or --cite-read before choosing a source ref.")
    limits = private_council_limits(coordination, snapshot)
    if ((limits["council_tool_dialogue_receipts"] or limits["council_tool_read_receipts"] or limits["council_tool_file_receipts"])
            and engine == "lite" and not session._record_coding_turns):
        raise ValueError("Start Lite with --record-turns to use private Council conversation evidence.")
    max_calls = limits["council_tool_calls"]
    ttl = limits["council_tool_ttl_seconds"]
    seat_seconds = limits["council_tool_seat_seconds"]
    members = [*preset.seats, *([preset.facilitator] if preset.facilitator else [])]
    selector = f"{preset.name}@{snapshot['sha256']}"
    packet = await freeze_private_council_sources(
        limits, preset.seats, session.config_path, conversation=source_session, client=client,
        allow_file_read=dispatcher.dialogue_file_authority(workspace) if limits["council_tool_file_receipts"] else None,
    )

    async def run_options(question, options, consultation=None, *, recorded=False):
        selected = preset if recorded else selector
        call = _consultation_options(session, question, options, budget, selected, seat_seconds, members,
                                     consultation=consultation)
        call["private_source_packet"] = packet
        if preset.roles and not recorded:
            call["role_runtime"] = await asyncio.to_thread(private_council_role_runtime, session._wairu_config_section("grimoire"))
        return call

    retain_findings = bool(packet and limits["council_tool_retain_verified_findings"])
    require_citations = limits["council_tool_require_source_citations"]
    preview_contract = (consultation_contract(("review scope",), limits["council_tool_finding_chars"],
                                              limits["council_tool_max_findings"], packet["sha256"] if packet else None,
                                              retain_verified_findings=retain_findings,
                                              record_prior_findings=retain_findings and limits["council_tool_record_prior_findings"],
                                              require_source_citations=require_citations,
                                              prompt_finding_words=limits["council_tool_prompt_finding_words"] if require_citations else 0,
                                              repair_finding_brace=limits["council_tool_repair_finding_brace"])
                        if limits["council_tool_mode"] == "consultation" else None)
    inspection = await run_options("Inspect the private Council admission.", ("proceed", "reconsider"), preview_contract)
    preview = await consult_options(**inspection, preview_only=True)
    roster = preview["roster_preview"]
    generation = roster.get("generation_policy") or council_generation_policy(settings=settings())

    if proposal_reference is not None:
        from wairu.sessions.journal import contract_digest

        address = proposal_reference
        if not preview_proposal:
            turn_id, event_sequence = parse_archive_proposal_reference(reference)
            if turn_id is None:
                address = event_sequence
        seal = contract_digest({
            "proposal": address, "packet": packet["sha256"], "preset": snapshot["sha256"],
            "roster": roster["sha256"], "generation": generation, "budget": budget,
            "limits": {key: limits[key] for key in (
                "council_tool_calls", "council_tool_ttl_seconds", "council_tool_seat_seconds",
                "council_tool_question_chars", "council_tool_max_options", "council_tool_option_chars",
                "council_tool_parent_evidence_bytes", "council_tool_parent_evidence_context_lines",
                "council_tool_source_projection",
            )},
            "consultation": preview_contract,
        })
        expected = f"{address}@{seal}"
        if preview_proposal:
            from wairu.sessions.council_consultation import source_range

            draft = shlex.join(["/council", "tool", "on", *arguments[1:4], "--archive-proposal", expected,
                                *sorted(flags & {"--require-source-citations"})])
            lines = [f"Archived Council read proposal {proposal_reference}",
                     f"Preset {preset.name} · budget {budget} · approve each consultation",
                     f"Up to {max_calls} consultations within {ttl / 60:g} min and "
                     f"{roster['max_model_calls']} model requests per consultation."]
            for seat, ids in packet["seats"].items():
                for entry_id in ids:
                    entry = source_range(packet["entries"][entry_id])
                    path = json.dumps(entry["path"], ensure_ascii=True)
                    lines.append(f"{seat} receives {path} · lines {entry['first_line']} to {entry['last_line']} "
                                 f"· columns [{entry['first_column']}, {entry['end_column']}) "
                                 f"· read {entry['read_id']}")
                if not ids:
                    lines.append(f"{seat} receives no archived rows.")
            lines.append(on_archive_proposal(draft) if on_archive_proposal else draft)
            return "\n".join(lines)
        if archive_proposal != expected:
            raise ValueError("The archived Council proposal or its admission changed. Review it again.")

    async def consult(grant, question, options, effect=None, authorize=None):
        if (session.session_id != grant.session_id or Path.cwd().resolve() != workspace
                or session._tool_dispatcher is not dispatcher or session._llmcore is not client
                or session.active_engine not in engines):
            raise ValueError("The private Council admission belongs to a different session or workspace.")
        if engine == "auto" and effect is None:
            raise ValueError("The Auto Council grant requires a recorded parent turn.")
        invocation = await run_options(question, options, grant.consultation(options), recorded=effect is not None)
        return await consult_options(
            **invocation,
            expected_roster=grant.roster_sha256,
            **({"private_call": PrivateCouncilCall(effect, authorize), "private_generation_policy": generation}
               if effect is not None else {}),
        )

    source = private_council_source(
        source_session, budget, snapshot, roster, limits, consult, generation, automatic=automatic, source_packet=packet,
    )
    if prior is not None:
        prior.revoke()
        dispatcher.remove_source(prior)
    session._agent_council = source
    session._agent_council_engine = engine
    if "lite" in engines:
        dispatcher.add_source(source)
    consent = "automatic within this named budget" if automatic else "approve each consultation"
    source_note = ""
    if packet:
        from wairu.sessions.council_dialogue import DIALOGUE_BASE_SHA256

        if limits["council_tool_draft_receipts"]:
            source_note = f" Verified Swarm draft pinned in packet {packet['sha256'][:12]}."
            if limits["council_tool_draft_repair_only"]:
                source_note += " Comparison starts at the verified failed draft."
            if limits["council_tool_draft_paths"]:
                source_note += " File selection is scoped per seat."
            if limits["council_tool_citations"]:
                source_note += " Supporting file ranges are pinned to the passing draft."
        elif limits["council_tool_research_receipts"]:
            source_note = f" Archived web evidence pinned in packet {packet['sha256'][:12]}."
        elif limits["council_tool_source_archive"]:
            source_note = f" Archived Swarm reads pinned in packet {packet['sha256'][:12]}."
        elif limits["council_tool_read_receipts"]:
            source_note = f" Confirmed Swarm reads pinned in packet {packet['sha256'][:12]}."
        elif limits["council_tool_dialogue_receipts"] or limits["council_tool_file_receipts"]:
            source_note = f" Conversation evidence pinned in packet {packet['sha256'][:12]}."
        elif packet["commit"]:
            source_note = f" Committed sources pinned at {packet['commit'][:12]}."
        else:
            source_note = f" Workspace search evidence pinned at {packet['sha256'][:12]}."
        if DIALOGUE_BASE_SHA256 in packet:
            source_note += " Conversation evidence pinned in the same grant."
    return (f"Private Council tool enabled · {preset.name} · {source.admission.mode} · "
            f"{max_calls} calls for {ttl / 60:g} min · {consent}.\n"
            f"Up to {roster['max_model_calls']} model requests per call. Disable with /council tool off."
            + (" Each finding requires a verified citation." if source.admission.require_source_citations else "")
            + (f" Parent excerpts up to {source.admission.parent_evidence_bytes} bytes."
               if source.admission.parent_evidence_bytes else "")
            + (" Findings stay in the owner's Council report." if source.admission.owner_memory else "")
            + source_note)
