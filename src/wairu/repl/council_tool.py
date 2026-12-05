"""Operator controls for the model-facing private Council tool."""

from __future__ import annotations

import time
from pathlib import Path


def _consultation_options(session, question, options, budget, preset, seat_seconds, seats):
    return dict(question_file=None, question=question, seat=[], option=list(options), seat_seconds=seat_seconds,
                rounds=None, record=True, facilitator=None, budget=budget, swarm=None, member=[], session=session,
                preset=preset, guarded_stream=any(seat.pool_name for seat in seats),
                council_config=session._wairu_config_section("council"))


async def resume_unopened_council(session, pending, **trace_options):
    from wairu.cli.commands.council import consult_options
    from wairu.sessions.council import council_generation_policy
    from wairu.sessions.council_presets import restore_preset

    if pending.launch is None:
        raise ValueError("This recorded Council call predates recovery before opening")
    if session.active_engine != "lite":
        raise ValueError("Reopen the original recorded turn in Lite to resume its private Council")
    launch = pending.launch
    preset = restore_preset(launch["preset"])
    members = (*preset.seats, *([preset.facilitator] if preset.facilitator else []))
    generation = {"structured_ballots": False, "line_citations": False, **launch["generation_policy"]}
    try:
        valid_generation = council_generation_policy(**generation) == launch["generation_policy"]
    except TypeError as exc:
        raise ValueError("The saved private Council generation policy changed") from exc
    if not valid_generation:
        raise ValueError("The saved private Council generation policy changed")
    return await consult_options(
        **_consultation_options(session, pending.question, pending.options, pending.admission.budget_id,
                                preset, launch["seat_seconds"], members),
        expected_roster=pending.admission.roster_sha256, private_call=pending.call, **generation, **trace_options,
    )


async def council_tool_command(session, arguments: list[str]) -> str:
    """Bind the parent assistant to an owner-selected Council preset and budget."""
    prior = getattr(session, "_agent_council", None)
    if not arguments or arguments == ["status"]:
        if prior is not None and (remaining := prior.remaining_calls):
            grant = prior.admission
            consent = "automatic" if grant.automatic else "approve each call"
            seconds = max(0, round(grant.expires_at - time.monotonic()))
            return f"Private Council tool · {remaining} calls left · {seconds}s · budget {grant.budget_id} · {consent}."
        return "No private Council calls available. Use /council tool on PRESET --budget ID."
    if arguments == ["off"]:
        if prior is not None:
            prior.revoke()
            session._agent_council = None
            if session._tool_dispatcher is not None:
                session._tool_dispatcher.remove_source(prior)
        return "Private Council tool disabled."
    if (len(arguments) not in (4, 5) or arguments[0] != "on" or arguments[2] != "--budget"
            or arguments[4:] not in ([], ["--automatic"])):
        raise ValueError("Use /council tool [status], /council tool on PRESET --budget ID [--automatic], or /council tool off.")

    from wairu.cli.commands.council import consult_options
    from wairu.config import load_default_config
    from wairu.plugins.council_consult import CouncilConsultAdmission, LocalCouncilConsult
    from wairu.sessions.council import council_generation_policy
    from wairu.sessions.council_presets import council_presets_for_profile, resolve_preset
    from wairu.sessions.private_council import PrivateCouncilCall

    dispatcher = session._tool_dispatcher
    client = session._llmcore
    if dispatcher is None or client is None or session.active_engine != "lite":
        raise ValueError("Select a working Lite model before enabling the private Council tool.")
    source_session = session.session_id
    workspace = Path.cwd().resolve()
    automatic = arguments[4:] == ["--automatic"]
    budget = arguments[3]

    defaults = load_default_config()["wairu"]["coordination"]
    limits = {**defaults, **session._wairu_config_section("coordination")}
    max_calls = limits["council_tool_calls"]
    ttl = limits["council_tool_ttl_seconds"]
    max_requests = limits["council_tool_requests_per_call"]
    seat_seconds = limits["council_tool_seat_seconds"]
    if any(type(value) is not int or value < 1 for value in (max_calls, ttl, max_requests, seat_seconds)):
        raise ValueError("Private Council limits must be positive integers.")

    def settings():
        return session._wairu_config_section("council")

    preset = resolve_preset(council_presets_for_profile(session.config_path, settings()), arguments[1])
    snapshot = preset.snapshot()
    if snapshot["max_model_calls"] > max_requests:
        raise ValueError(f"The selected Council can make up to {snapshot['max_model_calls']} requests. "
                         f"This grant allows {max_requests} per call.")
    members = [*preset.seats, *([preset.facilitator] if preset.facilitator else [])]
    selector = f"{preset.name}@{snapshot['sha256']}"

    def run_options(question, options):
        return _consultation_options(session, question, options, budget, selector, seat_seconds, members)

    preview = await consult_options(
        **run_options("Inspect the private Council admission.", ("proceed", "reconsider")), preview_only=True,
    )
    roster = preview["roster_preview"]
    launch = {"preset": snapshot, "seat_seconds": seat_seconds,
              "generation_policy": roster.get("generation_policy") or council_generation_policy(settings=settings())}
    admission = CouncilConsultAdmission(
        session_id=source_session, preset_sha256=snapshot["sha256"], roster_sha256=roster["sha256"], budget_id=budget,
        max_calls=max_calls, expires_at=time.monotonic() + ttl, automatic=automatic,
        question_chars=limits["council_tool_question_chars"], max_options=limits["council_tool_max_options"],
        option_chars=limits["council_tool_option_chars"], max_findings=limits["council_tool_max_findings"],
        finding_chars=limits["council_tool_finding_chars"],
    )

    async def consult(grant, question, options, effect=None, authorize=None):
        if (session.session_id != grant.session_id or Path.cwd().resolve() != workspace
                or session._tool_dispatcher is not dispatcher or session._llmcore is not client or session.active_engine != "lite"):
            raise ValueError("The private Council admission belongs to a different session or workspace.")
        return await consult_options(
            **run_options(question, options), expected_roster=grant.roster_sha256,
            **({"private_call": PrivateCouncilCall(effect, authorize)} if effect is not None else {}),
        )

    source = LocalCouncilConsult(session_id=source_session, admission=admission, consult=consult,
                                recorded_consult=consult, recorded_launch=launch)
    if prior is not None:
        prior.revoke()
        dispatcher.remove_source(prior)
    session._agent_council = source
    dispatcher.add_source(source)
    consent = "automatic within this named budget" if automatic else "approve each consultation"
    return (f"Private Council tool enabled · {preset.name} · {max_calls} calls for {ttl / 60:g} min · {consent}.\n"
            f"Up to {roster['max_model_calls']} model requests per call. Disable with /council tool off.")
