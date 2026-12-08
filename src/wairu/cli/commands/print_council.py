"""Admit a private Council to a single recorded headless Lite turn."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from pathlib import Path

from wairu.sessions.council import council_generation_policy, deliberate
from wairu.sessions.council_decision import MAX_COUNCIL_ROUNDS
from wairu.sessions.council_presets import council_presets_for_profile, resolve_preset
from wairu.sessions.journal import JournalWriter, default_journal
from wairu.sessions.private_council import (
    PrivateCouncilCall,
    freeze_private_council_sources,
    private_council_limits,
    private_council_source,
    restore_private_launch,
)


async def prepare_print_council(
    llmcore, runtime, receipts, session_id, config, selector, budget, settings, coordination, *, capture=None,
):
    from wairu.cli.commands.council import _has_council, preview_roster

    section = await asyncio.to_thread(council_presets_for_profile, config, settings)
    preset = resolve_preset(section, selector)
    ceiling = settings.get("max_rounds", MAX_COUNCIL_ROUNDS)
    if type(ceiling) is not int or not 1 <= ceiling <= MAX_COUNCIL_ROUNDS:
        raise ValueError(f"[wairu.council] max_rounds must be between 1 and {MAX_COUNCIL_ROUNDS}")
    if preset.rounds > ceiling:
        raise ValueError(f"This profile allows up to {ceiling} council rounds")
    snapshot = preset.snapshot()
    limits = private_council_limits(coordination, snapshot)
    packet = await freeze_private_council_sources(limits, preset.seats, config)
    generation = council_generation_policy(settings=settings)
    guarded = any(seat.pool_name for seat in preset.seats) or bool(preset.facilitator and preset.facilitator.pool_name)
    workspace = receipts.workspace if receipts else str(Path.cwd().resolve())
    journal = receipts.journal if receipts else default_journal()
    roster = await preview_roster(
        llmcore, preset.seats, preset.facilitator, preset.rounds, budget, runtime=runtime, selectors=preset.roles,
        guarded_stream=guarded, workspace=workspace, journal=journal,
        order=preset.order, knowledge=preset.knowledge, quorum=preset.quorum, generation_policy=generation,
        consultation=limits["council_tool_mode"] == "consultation",
        sourced_consultation=bool(packet),
        require_source_citations=limits["council_tool_require_source_citations"],
        seat_memory=preset.seat_memory,
    )
    generation = roster["generation_policy"]

    async def consult(grant, question, options, effect=None, authorize=None):
        if receipts is None or not effect or not effect.get("headless") or effect["turn"] != receipts.id or effect["parent"] != session_id:
            raise ValueError("The private Council requires its recorded headless parent call")
        writer = JournalWriter(journal, workspace, f"session/{session_id}", "council", effect["child"])
        with writer.claim():
            if await asyncio.to_thread(_has_council, writer):
                raise ValueError("The recorded private Council child already exists")
            consultation = grant.consultation(options)
            async with AsyncExitStack() as resources:
                trace = await resources.enter_async_context(capture(writer.id, workspace=workspace)) if capture else None
                return await deliberate(
                    llmcore, runtime, list(preset.seats), question, [] if consultation else list(options),
                    limits["council_tool_seat_seconds"], preset.rounds, None, writer, trace=trace,
                    budget_id=grant.budget_id, facilitator=preset.facilitator,
                    preset=snapshot, expected_roster=grant.roster_sha256, role_selectors=preset.roles,
                    guarded_stream=guarded, order=preset.order, knowledge=preset.knowledge, quorum=preset.quorum,
                    private_call=PrivateCouncilCall(effect, authorize), consultation=consultation, source_packet=packet,
                    provider_checkpoint_batch_size=settings.get("provider_checkpoint_batch_size"),
                    journal_lifetime=resources,
                    **generation,
                )

    return private_council_source(session_id, budget, snapshot, roster, limits, consult, generation, source_packet=packet)


async def resume_unopened_print_council(writer, pending, config, grimoire, trace_file, **trace_options):
    from wairu.cli.commands.council import _drive, _has_council

    preset, seat_seconds, generation = restore_private_launch(pending)
    guarded = any(seat.pool_name for seat in preset.seats) or bool(preset.facilitator and preset.facilitator.pool_name)
    consultation = pending.admission.consultation(pending.options)
    with writer.claim():
        if await asyncio.to_thread(_has_council, writer):
            return None
        return await _drive(
            None, config, grimoire, list(preset.seats), writer, trace_file, **trace_options,
            question=pending.question, options=[] if consultation else list(pending.options), seat_seconds=seat_seconds,
            rounds=preset.rounds, evidence=None, consultation=consultation, source_packet=pending.launch.get("source_packet"),
            budget_id=pending.admission.budget_id, facilitator=preset.facilitator, preset=pending.launch["preset"],
            expected_roster=pending.admission.roster_sha256, role_selectors=preset.roles, guarded_stream=guarded,
            order=preset.order, knowledge=preset.knowledge, quorum=preset.quorum, private_call=pending.call, **generation,
        )
