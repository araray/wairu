"""Usage and runtime state for interactive clients."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from wairu import __version__
from wairu.sessions.context_observation import read_live_context, read_prepared_native_context, read_saved_context
from wairu.sessions.provider_tool_usage import saved_provider_usage
from wairu.sessions.required_check import required_check_summary
from wairu.sessions.usage import (
    TokenDetails, UsageRoute, UsageTally, estimate_usage_cost, format_estimated_cost, format_reported_fees,
    format_token_sources, nonnegative_usd,
)

logger = logging.getLogger(__name__)
Rows = list[tuple[str, str]]


@dataclass(frozen=True)
class TerminalActivity:
    label: str
    # None means there is no observed active chat. False means the dispatcher
    # has not started accounting for this turn yet.
    current_turn_meter: bool | None = None
    recorded_turn_id: str | None = None
    request_rows: tuple[tuple[str, str], ...] = ()
    # The terminal transcript follows the bottom of a report outside streaming.
    read_from_end: bool = False


@dataclass(frozen=True)
class _RecordedStatus:
    turn_id: str
    engine: str
    state: str
    route: str
    context: str
    wire: str | None = None
    attempt: tuple[str, str] | None = None
    unconfirmed: int | None = None

    @property
    def identity(self) -> tuple[str, str]:
        return "Inspected turn", f"{self.engine} · {self.state} · {self.turn_id}"


async def usage_rows(session, args: str = "", *, activity: TerminalActivity | None = None) -> Rows:
    """Load independent saved-history and live dispatch counters."""
    from wairu.sessions.speech_usage import dictation_usage_rows

    fields = args.split()
    if fields and fields[0].casefold() == "workspace":
        from wairu.sessions.journal import default_journal
        from wairu.sessions.turn_usage import (
            WORKSPACE_USAGE_LIMIT, WORKSPACE_USAGE_MAX, read_recorded_workspace_usage,
        )

        keys, values = fields[1::2], fields[2::2]
        if len(keys) != len(values) or len(set(keys)) != len(keys) or set(keys) - {"--since", "--before", "--limit"}:
            raise ValueError("Use /usage workspace [--since YYYY-MM-DD] [--before YYYY-MM-DD] [--limit N].")
        options = dict(zip(keys, values, strict=True))
        try:
            limit = int(options.get("--limit", WORKSPACE_USAGE_LIMIT))
        except ValueError:
            raise ValueError(f"Workspace usage limit must be between 1 and {WORKSPACE_USAGE_MAX}.") from None
        try:
            report = await asyncio.to_thread(
                read_recorded_workspace_usage, default_journal(), str(Path.cwd().resolve()),
                since=options.get("--since"), before=options.get("--before"), limit=limit,
            )
        except (OSError, sqlite3.Error):
            raise ValueError("Could not read workspace usage from the local journal.") from None
        return _recorded_workspace_usage_rows(report, client=getattr(session, "_llmcore", None))
    if fields and fields[0].casefold() == "history":
        from wairu.sessions.journal import default_journal
        from wairu.sessions.turn_comparison import read_turn_usage_history, turn_usage_history_rows

        parent = _text(session.get_session_info().get("session_id"))
        keys, values = fields[1::2], fields[2::2]
        if (not parent or len(keys) != len(values) or len(set(keys)) != len(keys)
                or set(keys) - {"--limit", "--before"}):
            raise ValueError("Use /usage history [--limit N] [--before TURN_ID] in a recorded conversation.")
        options = dict(zip(keys, values, strict=True))
        try:
            limit = int(options.get("--limit", "8"))
        except ValueError:
            raise ValueError("Turn history limit must be between 1 and 20.") from None
        try:
            report = await asyncio.to_thread(
                read_turn_usage_history, default_journal(), str(Path.cwd().resolve()), parent,
                limit=limit, before=options.get("--before"),
            )
        except (OSError, sqlite3.Error):
            raise ValueError("Could not read the local turn usage history.") from None
        return turn_usage_history_rows(report)
    if fields and fields[0].casefold() == "compare":
        from wairu.sessions.journal import default_journal
        from wairu.sessions.turn_comparison import read_turn_comparison, turn_comparison_rows

        parent = _text(session.get_session_info().get("session_id"))
        if not parent or len(fields) not in (1, 3):
            raise ValueError("Use /usage compare [LEFT_TURN RIGHT_TURN] in a recorded conversation.")
        try:
            report = await asyncio.to_thread(
                read_turn_comparison, default_journal(), str(Path.cwd().resolve()), fields[1:], parent=parent,
            )
        except (OSError, sqlite3.Error):
            raise ValueError("Could not read the local turn comparison.") from None
        return turn_comparison_rows(report)
    if fields and fields[0].lower() == "account":
        from wairu.repl.account_balance import account_balance_rows

        if len(fields) > 2:
            raise ValueError("Use /usage account [INSTANCE].")
        return await account_balance_rows(session, fields[1] if len(fields) == 2 else None)
    if fields and fields[0].lower() == "budget":
        if len(fields) > 2:
            raise ValueError("Use /usage budget [BUDGET_ID|list].")
        return await _budget_usage_rows(session, fields[1] if len(fields) == 2 else None)
    if fields and fields[0].lower() == "probes":
        if len(fields) != 1:
            raise ValueError("Use /usage probes.")
        return _probe_usage_rows(session) or [("Provider probes", "No diagnostic requests observed in this run")]
    if len(fields) >= 2 and fields[0].lower() == "turn":
        try:
            turn_id = UUID(fields[1]).hex
        except ValueError:
            raise ValueError("Enter a turn ID with /usage turn TURN_ID.") from None
        if fields[2:3] == ["--attempts"]:
            return await _turn_attempt_usage_rows(session, turn_id, fields[3:], include_headless=True)
        if len(fields) == 2:
            return await _last_turn_usage_rows(session, turn_id=turn_id, explicit=True)
    if len(fields) >= 2 and fields[0].lower() == "last" and fields[1] == "--attempts":
        if focus := await _recorded_usage_focus(session, activity):
            return await _turn_attempt_usage_rows(session, focus["id"], fields[2:], pin_page=True)
        if activity and activity.recorded_turn_id:
            return await _turn_attempt_usage_rows(session, activity.recorded_turn_id, fields[2:], pin_page=True)
        if (not activity or activity.current_turn_meter is not False) and _latest_darwin_tally(session) is not None:
            return _darwin_attempt_usage_rows(session, fields[2:])
        if (getattr(session, "active_engine", None) == "darwin" and usage_turn_number(session) == 0
                and (not activity or activity.current_turn_meter is None)):
            return await _saved_darwin_attempt_rows(session, fields[2:])
        if activity and activity.current_turn_meter is not None and not activity.recorded_turn_id:
            return [("Model requests", "No journaled request is available for the active turn")]
        return await _turn_attempt_usage_rows(session, None, fields[2:])
    if fields and fields[0].casefold() == "darwin":
        return await _saved_darwin_attempt_rows(session, fields[1:])
    scope = args.strip().lower()
    if scope not in {"", "session", "run", "last", "recorded"}:
        raise ValueError("Use /usage [session|run|last|recorded|history|workspace|darwin], /usage {last|turn TURN_ID} [--attempts], "
                         "/usage compare [LEFT RIGHT], /usage budget [BUDGET_ID|list], "
                         "/usage swarm BATCH, /usage probes, or /usage account [INSTANCE].")

    if scope == "recorded":
        client = getattr(session, "_llmcore", None)
        parent = _text(session.get_session_info().get("session_id"))
        workspace = str(Path.cwd().resolve())
        coding, speech = await asyncio.gather(
            _recorded_conversation_rows(workspace, parent, client, include_related_usage=True),
            asyncio.to_thread(dictation_usage_rows, workspace, parent),
        )
        return (coding or []) + speech or [
            ("Journaled conversation", "No recorded coding turns in this workspace conversation"),
        ]

    current_turn_meter = activity.current_turn_meter if activity else None
    recorded_turn_id = activity.recorded_turn_id if activity else None
    rows: Rows = [("Activity", activity.label)] if activity and current_turn_meter is not None else []
    if scope == "last":
        focus = await _recorded_usage_focus(session, activity)
        if focus or recorded_turn_id:
            return rows + await _last_turn_usage_rows(
                session, turn_id=focus["id"] if focus else recorded_turn_id, current=bool(recorded_turn_id),
            )
    if scope == "last" and getattr(session, "active_engine", None) == "darwin" and usage_turn_number(session) == 0 \
            and (not activity or activity.current_turn_meter is None):
        # A cold, idle Darwin session has no live meter yet; summarize the
        # latest saved turn durably, mirroring /usage last --attempts above.
        return await _saved_darwin_last_rows(session)
    live = _live_usage_rows(session, scope, current_turn_meter) if scope in {"", "run", "last"} else []
    budget = _text(getattr(session, "_recorded_budget", None)) if scope in {"", "run"} else None
    if scope in {"", "session"}:
        client = getattr(session, "_llmcore", None)
        parent = _text(session.get_session_info().get("session_id"))
        saved_id = _saved_session_id(session)
        workspace = str(Path.cwd().resolve())
        models, coding, swarm, provider_tools, councils, speech = await asyncio.gather(
            _session_model_rows(session, client, saved_id, workspace, parent),
            asyncio.to_thread(_saved_coding_rows, workspace, parent),
            asyncio.to_thread(_saved_swarm_rows, workspace, parent),
            _saved_provider_tool_rows(workspace, parent, client),
            asyncio.to_thread(_saved_council_rows, workspace, parent),
            asyncio.to_thread(dictation_usage_rows, workspace, parent),
        )
        rows.extend(models)
        rows.extend(coding)
        rows.extend(swarm)
        rows.extend(provider_tools)
        rows.extend(councils)
        rows.extend(speech)
    rows.extend(live)
    if budget:
        rows.extend(await _workspace_budget_rows(budget))
    if scope in {"", "run"}:
        rows.extend(await _background_swarm_budget_rows(session, budget))
    if scope in {"", "session"}:
        focus = await _recorded_status(session, workspace, parent, activity)
        if focus is not None:
            rows.extend((focus.identity, ("Last context", focus.context)))
        else:
            rows.append(("Last context", await _status_context(session, client, saved_id, workspace, parent, activity)))
        rows.append(("Provider quota", "Unavailable in local usage"))
        rows.append(("Provider balance lookup", "/usage account [INSTANCE]"))
    return rows


async def status_rows(session, args: str = "", *, activity: TerminalActivity | None = None) -> Rows:
    """Show effective runtime state without preparing context or sending a request."""
    from wairu.repl.provider_attempt import current_attempt_row, last_attempt_row
    from wairu.repl.provider_check import last_provider_probe_row

    recorded = getattr(session, "_record_coding_turns", False) is True
    if args.strip():
        action = args.split(maxsplit=1)[0].casefold()
        if action == "fly":
            from wairu.sessions.fly_status import fly_checkpoint_rows, read_fly_checkpoint_report

            if len(args.split()) != 1:
                raise ValueError("Use /status fly.")
            config_path = getattr(session, "config_path", None)
            report = await asyncio.to_thread(read_fly_checkpoint_report, Path(config_path) if config_path else None)
            return fly_checkpoint_rows(report)
        if action == "workspace":
            from wairu.sessions.journal import default_journal
            from wairu.sessions.session_history import workspace_conversation_rows, workspace_conversation_status

            if len(args.split()) != 1:
                raise ValueError("Use /status workspace.")
            try:
                report = await asyncio.to_thread(
                    workspace_conversation_status, default_journal(), str(Path.cwd().resolve()),
                )
            except (OSError, ValueError, sqlite3.Error) as exc:
                raise ValueError("Could not read the local conversation journal.") from exc
            return workspace_conversation_rows(report)
        if action in {"attempts", "latency"}:
            return await _provider_attempt_history(session, args, summarize=action == "latency")
        if action == "tools":
            return await _tool_profile(session, args)
        if action == "routes":
            from wairu.repl.routing_status import route_status_rows

            return route_status_rows(session, args.split()[1:])
        from wairu.provider_status import (
            provider_status,
            provider_status_args,
            provider_status_rows,
        )

        instance = provider_status_args(args)
        view = await asyncio.to_thread(provider_status, session=session, instance=instance)
        rows = provider_status_rows(view)
        if attempt := current_attempt_row(session, instance):
            rows.append(attempt)
        if attempt := last_attempt_row(session, instance):
            rows.append(attempt)
        else:
            info = session.get_session_info()
            if (parent := _text(info.get("session_id"))) and (recorded or info.get("engine") == "darwin"):
                if saved := await _last_recorded_provider(
                    str(Path.cwd().resolve()), parent, instance=instance, darwin=info.get("engine") == "darwin",
                ):
                    rows.append(saved)
        if probe := last_provider_probe_row(session, instance):
            rows.append(probe)
        return rows
    info = session.get_session_info()
    workspace, parent = str(Path.cwd().resolve()), _text(info.get("session_id"))
    saved_id = _saved_session_id(session)
    client = getattr(session, "_llmcore", None)
    dispatcher = getattr(session, "_tool_dispatcher", None)
    pool = info.get("provider") == "pool"
    focus = await _recorded_status(session, workspace, parent, activity)
    rows = [
        ("Wairu", __version__),
        ("Workspace", _display(str(Path.cwd()))),
        ("Session ID", _display(info.get("session_id"))),
        ("Engine", _display(info.get("engine"))),
        ("Model route", _route(info.get("provider"), info.get("model"), pool=pool)),
        ("Recorded turns", "On" if _recorded_terminal(session) else "Off"),
        ("Tool permission", _text(getattr(session, "tool_permission", None)) or "ask"),
        ("Turn count", _tokens(info.get("turn_count"))),
    ]
    if recorded and parent and callable(shell_profile := getattr(session, "remembered_shell_profile", None)):
        from wairu.sessions.journal import default_journal
        from wairu.sessions.shell_grants import read_shell_grants

        try:
            grants = await asyncio.to_thread(read_shell_grants, default_journal(), workspace, parent)
        except (OSError, ValueError, sqlite3.Error):
            rows.append(("Remembered shell grants", "Unavailable"))
        else:
            if grants:
                policy = shell_profile()
                active = sum(grant["profile"] == policy for grant in grants)
                rows.append(("Remembered shell grants", f"{active} active of {len(grants)} stored · /permission shell"))
    if getattr(session, "needs_model_selection", False) is True:
        issue = _text(getattr(session, "startup_route_notice", None))
        rows.append(("Model availability", issue or "Choose a model with /model or check key sources with /auth."))
    if client is not None and not pool and (instance := _text(info.get("provider"))):
        from wairu.credentials import CredentialError, pending_gateway_changes

        try:
            pending = await asyncio.to_thread(pending_gateway_changes, session, client=client, instance=instance)
        except CredentialError:
            pending = {}
        if changes := pending.get(instance):
            rows.append(("Model profile", ", ".join(changes) + " pending · Use /reload"))
    if recorded and callable(trace_status := getattr(session, "trace_capture_status", None)):
        rows.append(("Trace capture", trace_status()))
    if activity:
        rows[:0] = [("Activity", activity.label), *activity.request_rows]
    run, side = _run_tally(session, _tally(session))
    usage = []
    if run is not None:
        usage.append(("This run · Lite", _usage_summary(run)))
        if sources := format_token_sources(run.token_sources):
            usage.append(("This run · token sources", sources))
        usage.extend(_live_token_detail_rows("This run", run.token_details, run.calls + run.unmetered_calls))
        if fees := format_reported_fees(run.reported_fees_usd, run.fee_calls, run.calls + run.unmetered_calls):
            usage.append(("This run · provider-reported fees", fees))
        if run.provider_tools:
            usage.append(("This run · provider tools", _provider_tool_counts(run.provider_tools)))
    if side is not None:
        usage.append(("This run · side questions", _usage_summary(side)))
    usage.extend(_probe_usage_rows(session, compact=True))
    if probe := last_provider_probe_row(session):
        usage.append(probe)
    darwin = getattr(session, "_darwin_usage_tally", None)
    if isinstance(darwin, UsageTally) and (calls := darwin.calls + darwin.unmetered_calls):
        usage.append(("This run · Darwin", f"{darwin.total_tokens:,} tokens · "
                      f"{_calls(darwin.calls, darwin.unmetered_calls)} attempts · "
                      f"{_live_cost(darwin.cost_usd, darwin.priced_calls, calls)}"))
    if saved_id and saved_id != info.get("session_id"):
        rows.append(("Attached conversation", _display(saved_id)))
    if effort := _text(info.get("effort")) or _text(getattr(session, "reasoning_effort", None)):
        rows.append(("Reasoning effort", _display(effort)))
    last_attempt = None
    if focus is not None:
        rows.extend((focus.identity, ("Recorded turn route", focus.route)))
    else:
        rows.extend(await _previous_chat_route(dispatcher, client, saved_id, workspace, parent))
        if last_attempt := last_attempt_row(session):
            rows.append(last_attempt)
    if started := _timestamp(getattr(session, "_started_at", None)):
        rows.append(("Session age", _duration((datetime.now(timezone.utc) - started).total_seconds())))
    if dispatcher is not None:
        loop = getattr(dispatcher, "coding_loop", None)
        if info.get("engine") == "lite" and type(loop) is bool:
            rows.append(("Tool loop", "Coding" if loop else "Legacy"))
            rounds = getattr(dispatcher, "max_tool_rounds", None)
            if type(rounds) is int:
                rows.append(("Tool rounds per new turn", str(rounds if loop else min(rounds, 1))))
        rows.append(("Tool approval", "Prompt for tools requiring approval"))
    if persona := _text(getattr(getattr(session, "active_persona", None), "name", None)):
        rows.append(("Persona", _display(persona)))
    swarm = getattr(session, "_swarm", None)
    if swarm is not None:
        rows.append(("Swarm", "On" if getattr(swarm, "enabled", False) is True else "Off"))
    budget = _text(getattr(session, "_recorded_budget", None))
    if budget:
        rows.append(("Spending budget", _display(budget)))
        rows.extend(await _workspace_budget_rows(budget))
    rows.extend(await _background_swarm_budget_rows(session, budget))
    capacity, recovery, turn_phase, observed_route = None, None, None, None
    if recorded:
        if _text(getattr(session, "required_check", None)):
            policy = "Required · Final round reserved" if getattr(session, "reserve_check_round", False) is True else "Required"
            rows.append(("Verifier for new turns", f"{policy} · /verify"))
        plan, pending = await asyncio.gather(
            _read(session, "_session_plan"), _read(session, "_pending_recorded_turn"),
        )
        if focus is not None:
            pending = focus.turn_id if focus.state == "pending" and focus.engine == "Lite" else None
        if isinstance(plan, Mapping) and _text(plan.get("state")):
            rows.append(("Plan", _display(plan["state"])))
        if _text(pending):
            rows.append(("Pending recorded turn", _display(pending)))
            if parent:
                try:
                    provider, swarm_rows = await asyncio.gather(
                        _recorded_provider_state(workspace, parent, pending, client),
                        asyncio.to_thread(_turn_swarm_rows, workspace, parent, pending, details=False),
                    )
                    capacity, recovery, turn_phase, observed_route, turn_rows = provider
                    if focus is not None:
                        turn_rows = [row for row in turn_rows if row[0] not in {"Recorded route", "Recorded pool"}]
                    rows.extend(turn_rows + swarm_rows)
                except (OSError, ValueError, sqlite3.Error) as exc:
                    logger.debug("Recorded provider state unavailable (%s)", type(exc).__name__)
        if getattr(session, "accepts_attached_prompts", False) is True:
            rows.append(("Attached prompts", "Enabled"))
        if getattr(session, "accepts_background_replies", False) is True:
            rows.append(("Background replies", "Enabled"))
    provider_rows = _capacity_rows(capacity) if capacity else []
    if turn_phase:
        provider_rows.append(("Turn recovery", turn_phase))
    if observed_route and (last_attempt is None or observed_route != last_attempt[1]):
        provider_rows.append(("Recorded provider outcome", observed_route))
    if focus is not None:
        if focus.attempt and not observed_route:
            provider_rows.append(focus.attempt)
        if focus.unconfirmed:
            provider_rows.append(("Unconfirmed request", f"#{focus.unconfirmed:,} · awaiting a verified result"))
    elif (recorded or info.get("engine") == "darwin") and parent and last_attempt is None and not observed_route:
        if saved_attempt := await _last_recorded_provider(workspace, parent, darwin=info.get("engine") == "darwin"):
            provider_rows.append(saved_attempt)
    recovery_action = None
    if recovery:
        state = recovery["state"]
        value = {
            "capacity_queued": "Request never sent · /resume-turn rejoins the queue",
            "unadmitted": "No spending admission · /resume-turn",
            "not_sent": "Request never sent · /resume-turn",
            "openai_response_accepted": "OpenAI accepted the request · /resume-turn checks the original reply",
            "unsettled": "Reply unconfirmed · /recovery",
            "authorized": "Resend authorized · /resume-turn",
            "reply_saved": "Reply saved · /resume-turn",
        }[state]
        if recovery.get("source") in {"capacity_queue", "spend_ledger"}:
            value = "Unsent request verified · /resume-turn"
        elif recovery.get("source") == "rate_limit":
            from wairu.sessions.recorded_throttle import throttle_retry_status

            value = throttle_retry_status(recovery["retry_at_ms"], recovery=recovery)
        elif state == "unsettled" and recovery.get("credential_rejected"):
            value = "Authentication rejected (HTTP 401) · /recovery"
        recovery_action = ("Provider recovery", value)
    if not capacity or capacity["state"] != "queued":
        # A pool may have moved on while the journal was read off-thread.
        attempt = current_attempt_row(
            session, capacity["provider"] if capacity else None, model=capacity["model"] if capacity else None,
        )
        if attempt:
            provider_rows.append(attempt)
    if activity and activity.read_from_end:
        position = len(rows)
    else:
        position = 1 if activity else 0
    rows[position:position] = provider_rows
    if focus is not None:
        rows.append(("Last context", focus.context))
        if focus.wire:
            rows.append(("Prepared wire input", focus.wire))
    else:
        rows.append(("Last context", await _status_context(session, client, saved_id, workspace, parent, activity)))
        if not _awaiting_recorded_opening(session, activity):
            if native := await read_prepared_native_context(workspace, parent, saved_id):
                rows.append(("Prepared wire input", native))
    rows.extend(usage)
    if recovery_action:
        rows.append(recovery_action)
    rows.append(("Provider details", "/status providers"))
    rows.append(("Route health", "/status routes"))
    rows.append(("Usage details", "/usage"))
    return rows


def status_title(args: str) -> str:
    fields = args.split(maxsplit=1)
    if fields and fields[0].casefold() == "fly":
        return "Fly Checkpoint"
    if fields and fields[0].casefold() == "attempts":
        return "Provider Attempt History"
    if fields and fields[0].casefold() == "latency":
        return "Provider Latency"
    if fields and fields[0].casefold() == "tools":
        return "Local Tool Profile"
    if fields and fields[0].casefold() == "routes":
        return "Route Health"
    if fields and fields[0].casefold() == "workspace":
        return "Workspace Status"
    return "Provider Status" if fields else "Session Status"


async def _tool_profile(session, args):
    import shlex

    from wairu.sessions.journal import default_journal
    from wairu.sessions.turn_comparison import TURN_HISTORY_MAX, read_tool_profile, tool_profile_rows

    syntax = "Use /status tools [TOOL] [--limit N] [--before TURN_ID] in a recorded conversation."
    try:
        terms = shlex.split(args)[1:]
    except ValueError:
        raise ValueError(syntax) from None
    tool = terms.pop(0) if terms and not terms[0].startswith("--") else None
    keys, values = terms[::2], terms[1::2]
    parent = _text(session.get_session_info().get("session_id"))
    if not parent or len(keys) != len(values) or len(set(keys)) != len(keys) or set(keys) - {"--limit", "--before"}:
        raise ValueError(syntax)
    options = dict(zip(keys, values, strict=True))
    try:
        limit = int(options.get("--limit", TURN_HISTORY_MAX))
    except ValueError:
        raise ValueError(f"Turn history limit must be between 1 and {TURN_HISTORY_MAX}.") from None
    try:
        report = await asyncio.to_thread(
            read_tool_profile, default_journal(), str(Path.cwd().resolve()), parent,
            tool=tool, limit=limit, before=options.get("--before"),
        )
    except (OSError, sqlite3.Error):
        raise ValueError("Could not read the local tool profile.") from None
    return tool_profile_rows(report, tool=tool, limit=limit)


async def _provider_attempt_history(session, args: str, *, summarize=False) -> Rows:
    from wairu.credentials import provider_instance_name
    from wairu.repl.provider_attempt import LastProviderAttempt, current_attempt_row
    from wairu.sessions.journal import default_journal
    from wairu.sessions.recorded_provider import (
        conversation_provider_attempts,
        format_route_outcome,
        parse_turn_attempt_options,
        read_turn_attempts,
        turn_attempt_rows,
    )

    usage = (
        "Use /status latency [INSTANCE] [--darwin] [--limit N] with N between 1 and 50."
        if summarize else
        "Use /status attempts [INSTANCE] [--darwin] [--limit N] or "
        "/status attempts --turn TURN_ID [--before RECEIPT] [--limit N] with N between 1 and 50."
    )
    terms = args.split()[1:]
    info = session.get_session_info()
    parent = _text(info.get("session_id"))
    darwin = "--darwin" in terms
    if darwin:
        terms.remove("--darwin")
        if "--turn" in terms:
            raise ValueError("Use /usage darwin TURN_ID for one saved Darwin turn.")
    if terms[:1] == ["--turn"]:
        if summarize:
            raise ValueError(usage)
        from wairu.sessions.darwin_turn_usage import read_darwin_turn_usage

        options = parse_turn_attempt_options(terms)
        journal, workspace = default_journal(), str(Path.cwd().resolve())
        try:
            darwin = await asyncio.to_thread(
                read_darwin_turn_usage, journal, workspace, parent=parent or "", attempts=True, **options,
            )
            if darwin is not None:
                return darwin_turn_usage_rows(darwin)
            report = await asyncio.to_thread(
                read_turn_attempts, journal, workspace, parent=parent,
                include_headless=True, **options,
            )
        except (OSError, sqlite3.Error) as exc:
            logger.debug("Recorded turn attempts unavailable (%s)", type(exc).__name__)
            raise ValueError("Could not read recorded requests for this turn") from None
        return turn_attempt_rows(report)
    limit = 50 if summarize else 12
    if terms[-2:-1] == ["--limit"]:
        value = terms[-1]
        if len(value) > 2 or not value.isascii() or not value.isdecimal():
            raise ValueError(usage)
        limit, terms = int(value), terms[:-2]
    if not 1 <= limit <= 50:
        raise ValueError(usage)
    instance = provider_instance_name(terms[0]) if terms else None
    if len(terms) > 1 or (terms and instance is None):
        raise ValueError(usage)

    def timed(summary: str, event: str, at: datetime | None) -> str:
        return f"{summary} · {event} {at:%Y-%m-%d %H:%M:%S} UTC" if at is not None else summary

    rows: Rows = []
    if progress := current_attempt_row(session, instance):
        rows.append(progress)
    if darwin or info.get("engine") == "darwin":
        rows.extend(await _darwin_attempt_history(parent, instance, limit, summarize=summarize))
        return rows
    recorded = getattr(session, "_record_coding_turns", False) is True
    state = getattr(session, "_provider_attempts", None)
    recent = state.recent(instance)[:limit] if not recorded and isinstance(state, LastProviderAttempt) else ()

    saved = []
    if parent and len(recent) < limit:
        try:
            saved = await asyncio.to_thread(
                conversation_provider_attempts, default_journal(), str(Path.cwd().resolve()), parent,
                instance=instance, limit=limit - len(recent), include_first_text=True,
            )
        except (OSError, ValueError, sqlite3.Error) as exc:
            logger.debug("Saved provider attempt history unavailable (%s)", type(exc).__name__)
            rows.append(("Saved history", "Could not read recorded provider attempts"))
    if recent or saved:
        if summarize:
            rows.extend(_provider_latency_rows(recent, saved, limit))
        else:
            for item in recent:
                summary = timed(item.summary(), "finished", item.finished_at)
                if item.first_text_ns is not None:
                    summary += f" · first streamed text {item.first_text_ns / 1_000_000_000:.3f}s from dispatch"
                rows.append(("This process", summary))
            for item in saved:
                label = f"Turn {_display(item.turn_id)} · step {item.step + 1} · request #{item.request_sequence}"
                summary = format_route_outcome(item.route, transport=True)
                if item.first_stream_text_ns is not None:
                    summary += f" · first streamed text {item.first_stream_text_ns / 1_000_000_000:.3f}s from dispatch"
                rows.append((label, timed(summary, "request started", _timestamp(item.started_at))))
        clipped = {(item.turn_id, item.request_sequence): item.omitted_routes for item in saved if item.omitted_routes}
        if clipped:
            rows.append(("Retention", f"{sum(clipped.values()):,} earlier route outcomes omitted in the shown requests"))
    else:
        rows.append(("Finished attempts", "No observed outcomes" + (f" for {instance}" if instance else "")))
    return rows


async def _darwin_attempt_history(parent, instance, limit, *, summarize) -> Rows:
    from wairu.sessions.darwin_attempts import conversation_darwin_attempts
    from wairu.sessions.journal import default_journal

    try:
        saved = await asyncio.to_thread(
            conversation_darwin_attempts, default_journal(), str(Path.cwd().resolve()), parent,
            instance=instance, limit=limit,
        ) if parent else []
    except (OSError, ValueError, TypeError, sqlite3.Error):
        return [("Saved Darwin history", "Could not read recorded provider attempts")]
    if not saved:
        return [("Saved Darwin history", "No observed outcomes" + (f" for {instance}" if instance else ""))]
    if summarize:
        observations = (
            (record.get("configured_instance") or record.get("provider"), record.get("model"),
             "returned" if record.get("outcome") == "completed" else record.get("outcome", "phase_usage"),
             record.get("elapsed_ns"), None)
            for record in (item.fields for item in saved)
        )
        return [("Sample", f"{len(saved):,} Darwin observations · up to {limit:,} recent · provider call duration"),
                *_provider_latency_groups("Saved Darwin", observations)]
    rows = []
    for item in saved:
        detail = _format_darwin_observation(item.fields)
        if at := _timestamp(item.recorded_at):
            detail += f" · recorded {at:%Y-%m-%d %H:%M:%S} UTC"
        rows.append((f"Darwin {item.turn_id} · attempt #{item.number:,}", detail))
    return rows


def _latency_percentiles(samples):
    count = len(samples)
    p50 = samples[(count - 1) // 2] / 1_000_000_000
    p95 = samples[math.ceil(count * 0.95) - 1] / 1_000_000_000
    return f"p50 {p50:.3f}s · p95 {p95:.3f}s"


def _provider_latency_rows(recent, saved, limit: int) -> Rows:
    rows = [("Sample", f"{len(recent) + len(saved):,} outcomes · up to {limit:,} recent · "
                       "latency from route resolution to finish")]
    live = ((item.instance, item.model, item.outcome, item.elapsed_ns, item.first_text_ns) for item in recent)
    journaled = (
        (item.route["instance"], item.route["model"], item.route["outcome"], item.route.get("duration_ns"),
         item.first_stream_text_ns)
        for item in saved
    )
    for source, observations, first_label in (("This process", live, "this process"),
                                               ("Journaled conversation", journaled, None)):
        rows.extend(_provider_latency_groups(source, observations, first_label))
    return rows


def _provider_latency_groups(source, observations, first_label=None) -> Rows:
    rows: Rows = []
    groups = defaultdict(list)
    for instance, model, outcome, elapsed, first_text in observations:
        groups[instance, model].append((outcome, elapsed, first_text))
    for (instance, model), group in groups.items():
        outcomes = Counter(outcome for outcome, _, _ in group)
        samples = sorted(elapsed for outcome, elapsed, _ in group if outcome == "returned" and elapsed is not None)
        returned = outcomes.pop("returned", 0)
        states = " · ".join(f"{count:,} {state.replace('_', ' ')}" for state, count in sorted(outcomes.items()))
        detail = f"{returned:,}/{len(group):,} returned"
        if states:
            detail += f" · {states}"
        if samples:
            detail += f" · {_latency_percentiles(samples)} · {len(samples):,}/{returned:,} returns timed"
        else:
            detail += " · no timed returns"
        route = f"{_display(instance)}:{_display(model)}"
        rows.append((f"{source} · {route}", detail))
        if first_texts := sorted(first for _, _, first in group if first is not None):
            label = f"First streamed text · {first_label} · {route}" if first_label else f"First streamed text · {route}"
            rows.append((label, f"{_latency_percentiles(first_texts)} · "
                         f"{len(first_texts):,}/{returned:,} returns measured from dispatch"))
    return rows


async def _last_recorded_provider(workspace, parent, *, instance=None, darwin=False):
    from wairu.credentials import provider_instance_name
    from wairu.sessions.journal import default_journal
    from wairu.sessions.recorded_provider import (
        conversation_provider_attempts,
        format_route_outcome,
    )

    if darwin:
        from wairu.sessions.darwin_attempts import conversation_darwin_attempts

        try:
            saved = await asyncio.to_thread(
                conversation_darwin_attempts, default_journal(), workspace, parent,
                instance=provider_instance_name(instance) if instance is not None else None, limit=1,
            )
        except (OSError, ValueError, TypeError, sqlite3.Error):
            return None
        if saved:
            return "Last saved Darwin attempt", _format_darwin_observation(saved[0].fields)
        return None
    try:
        observed = await asyncio.to_thread(
            conversation_provider_attempts, default_journal(), workspace, parent,
            instance=provider_instance_name(instance) if instance is not None else None, limit=1,
        )
    except (OSError, ValueError, sqlite3.Error) as exc:
        logger.debug("Saved provider observation unavailable (%s)", type(exc).__name__)
        return None
    if observed:
        return "Last recorded provider attempt", format_route_outcome(observed[0].route)
    return None


async def _recorded_provider_state(workspace, parent, turn_id, client):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.turn_usage import read_pending_model_usage

    journal = default_journal()
    capacity, recovery, phase, route, rows, counts, candidate = await asyncio.to_thread(
        _read_recorded_provider_state, journal, workspace, parent, turn_id,
    )
    if (recovery and counts.get("unconfirmed")
            and await read_pending_model_usage(client, journal, workspace, parent, candidate)):
        recovery = {**recovery, "state": "reply_saved"}
        counts["unconfirmed"] -= 1
        counts["reply saved"] += 1
    return capacity, recovery, phase, route, rows + _model_request_rows(counts)


def _read_recorded_provider_state(journal, workspace, parent, turn_id):
    """Observe the live coordinator or the pending turn's recovery evidence."""
    from wairu.sessions.coding_receipts import CodingReceipts, pending_interactive_in
    from wairu.sessions.recorded_provider import format_route_outcome
    from wairu.sessions.swarm_scheduling import RouteScheduler
    from wairu.sessions.turn_recovery import describe_recovery_phase, recorded_route_row, turn_recovery_in
    from wairu.sessions.turn_usage import model_request_counts, pending_saved_reply

    with journal.transaction() as db:
        db.execute("BEGIN")
        if pending_interactive_in(db, workspace, parent) != turn_id:
            return None, None, None, None, [], {}, None
        turn = CodingReceipts(journal, workspace, turn_id, parent=parent)
        live = turn.claimed()
        capacity = RouteScheduler(journal, workspace).live_turn_capacity(db, turn_id) if live else None
        turn.load_in(db)
        snapshot = turn_recovery_in(db, turn, live=live)
        rows = _turn_spending_rows(turn.budget_id, snapshot.get("spending"))
        if check := snapshot.get("required_check"):
            rows.append(("Required shell check", required_check_summary(check)))
        rows.extend(_checkpoint_row(checkpoint) for checkpoint in _checkpoints(snapshot))
        if finish := snapshot.get("check_finish"):
            rows.append(_check_finish_row(finish))
        if route := snapshot.get("recorded_route"):
            rows.insert(0, recorded_route_row(route))
        counts = model_request_counts(db, turn, snapshot)
        if capacity:
            return capacity, None, None, None, rows, counts, None
        recovery = snapshot["recovery"]
        if recovery and snapshot.get("credential_rejected"):
            recovery = {**recovery, "credential_rejected": True}
        if live and (recovery or {}).get("source") != "rate_limit":
            recovery = None
        phase = None
        if snapshot["phase"] not in {"provider", "ready"}:
            phase = f"{describe_recovery_phase(snapshot)} · /recovery"
        observed = snapshot.get("provider_outcome")
        route = None
        if observed and observed["routes"]:
            route = format_route_outcome(observed["routes"][-1])
        elif observed and (failure := observed.get("failure")):
            from wairu.sessions.provider_failure import format_provider_failure

            route = format_provider_failure(failure)
        return None, recovery, phase, route, rows, counts, pending_saved_reply(turn, snapshot)


def _capacity_rows(capacity: dict) -> Rows:
    def occupancy(value):
        return f"{value['active']:,}/{value['limit']:,} active · {value['queued']:,} queued"

    route = f"{_display(capacity['provider'])}:{_display(capacity['model'])}"
    state = "Queued" if capacity["state"] == "queued" else "Slot held"
    rows = [
        ("Provider capacity", f"{route} · {state} {_duration(capacity['seconds'])}"),
        ("Model route slots", occupancy(capacity)),
    ]
    for group in capacity["groups"]:
        scope = "Account" if group.get("scope") == "account" else "Workspace"
        rows.append((f"{scope} group · {_display(group['name'])}", occupancy(group)))
    if capacity["cooldown"]:
        label = "Account cooldown" if capacity.get("cooldown_scope") == "account" else "Model route cooldown"
        rows.append((label, f"{_duration(math.ceil(capacity['cooldown']))} remaining"))
    return rows


async def _read_session(client, session_id):
    return await _read(client, "get_session", session_id) if session_id else None


async def _session_model_rows(session, client, saved_id, workspace, parent) -> Rows:
    try:
        if report := await _read_conversation_usage(workspace, parent, include_related_usage=False, require_darwin=True):
            return recorded_conversation_usage_rows(report, client=client)
    except ValueError:
        # The regular fallback below can present a readable model session or
        # the journal diagnostic if this workspace's journal is unavailable.
        pass

    darwin_id = f"repl-darwin-{parent}" if parent else None
    lite, darwin = await asyncio.gather(_read_session(client, saved_id),
                                        _read_session(client, darwin_id if darwin_id != saved_id else None))
    if lite_calls := _conversation_calls(lite):
        rows = _saved_usage_rows("Saved conversation", lite_calls, client)
        rows.append(("Saved history scope", "Current conversation, including copied history if present"))
        if getattr(session, "_record_coding_turns", False) is True:
            rows.append(("Requested reasoning effort", "See /usage recorded for journaled model steps"))
    else:
        fallback = await _recorded_conversation_rows(workspace, parent, client)
        rows = fallback or [("Saved conversation", "No persisted call usage available")]
    if darwin_calls := _darwin_calls(darwin):
        rows.extend(_saved_usage_rows("Saved Darwin attempts", darwin_calls, client))
    return rows


async def _read_budget(budget: str) -> dict | None:
    from wairu.sessions.journal import default_journal
    from wairu.sessions.spending import BudgetLedger

    ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
    try:
        return await asyncio.to_thread(ledger.status, budget)
    except (OSError, ValueError, sqlite3.Error) as exc:
        logger.debug("Workspace spending summary unavailable (%s)", type(exc).__name__)
        return None


def _format_balance(balance: dict | None) -> str:
    from wairu.sessions.spending import format_usd

    if balance is None:
        return "Unavailable in this workspace"
    detail = " · ".join(f"{format_usd(balance[key])} {key}" for key in ("available", "held", "settled"))
    if balance["quote_breached"]:
        detail += " · new requests frozen after provider overrun"
    return detail


def _hold_rows(holds: dict, scope: str) -> Rows:
    from wairu.sessions.spending import format_usd

    rows = []
    for state, label in (("reserved", "Reserved before dispatch"), ("started", "Dispatched, awaiting receipt"),
                         ("unknown", "Outcome unknown")):
        hold = holds[state]
        if count := hold["attempts"]:
            rows.append((f"{scope} · {label}", f"{format_usd(hold['ceiling'])} held · {count:,} "
                         f"{'attempt' if count == 1 else 'attempts'}"))
    return rows


def _turn_spending_rows(budget: str | None, spending: dict | None) -> Rows:
    from wairu.sessions.spending import format_usd

    if not budget:
        return []
    rows = [("Turn budget", budget)]
    if spending is None:
        return [*rows, ("Turn spending", "Recorded spending could not be verified")]
    balance = f"{format_usd(spending['settled'])} settled · {format_usd(spending['held'])} held"
    return [*rows, ("Turn spending · USD", balance), *_hold_rows(spending["holds"], "Turn")]


async def budget_balance(budget: str) -> str:
    return _format_balance(await _read_budget(budget))


async def _workspace_budget_rows(budget: str, scope: str = "Workspace") -> Rows:
    balance = await _read_budget(budget)
    rows = [(f"{scope} spending · USD", _format_balance(balance))]
    if balance is not None:
        rows.extend(_hold_rows(balance["holds"], scope))
    return rows


async def _budget_usage_rows(session, selector: str | None) -> Rows:
    from wairu.repl.swarm_launch import background_swarm_budget
    from wairu.sessions.journal import default_journal
    from wairu.sessions.spending import BudgetLedger, SPEND_WORKLOAD_LABELS, format_usd

    ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
    if selector is None:
        selector = _text(getattr(session, "_recorded_budget", None)) or _text(background_swarm_budget(session))
    try:
        if selector is None or selector.casefold() == "list":
            balances = await asyncio.to_thread(ledger.list_balances, limit=21)
            if not balances:
                return [("Workspace budgets", "No budgets in this workspace")]
            rows = [("Inspect a budget", "/usage budget BUDGET_ID")]
            rows.extend((balance["budget_id"], _format_balance(balance)) for balance in balances[:20])
            if len(balances) > 20:
                rows.append(("All workspace budgets", "wairu budget list"))
            return rows
        try:
            budget = UUID(selector).hex
        except ValueError:
            raise ValueError("Use /usage budget BUDGET_ID or /usage budget list.") from None
        balance = await asyncio.to_thread(ledger.status, budget, by_workload=True, by_route=True)
    except (OSError, sqlite3.Error) as exc:
        raise ValueError("Could not read spending receipts in this workspace.") from exc

    rows = [
        ("Workspace budget", budget),
        ("Workspace spending · USD", _format_balance(balance)),
    ]
    route_holds = []
    for route in balance["routes"][:12]:
        instance, provider, model = route["configured_instance"], route["provider"], route["model"]
        name = f"{_display(instance or provider)}:{_display(model)}"
        if not instance:
            name += " (instance unrecorded)"
        elif instance != provider and provider:
            name += f" ({_display(provider)})"
        label = f"Route · {name}"
        counted, attempts = route["usage_receipts"], route["attempts"]
        tokens = f"{route['prompt_tokens']:,} in / {route['completion_tokens']:,} out" if counted else "tokens unavailable"
        overrun = " · quote exceeded" if route["quote_breached"] else ""
        rows.append((label, f"{format_usd(route['settled'])} settled · {format_usd(route['held'])} held "
                            f"· {tokens} · {counted:,}/{attempts:,} with token receipts{overrun}"))
        route_holds.extend(_hold_rows(route["holds"], label))
    if len(balance["routes"]) > 12:
        rows.append((f"All {len(balance['routes']):,} routes", f"wairu budget show {budget} --by-route"))
    rows.append(("Limits", f"{format_usd(balance['limit'])} total · {balance['output_token_limit']:,} output tokens per call"))
    rows.extend(route_holds)
    for kind, usage in balance["workloads"].items():
        label = SPEND_WORKLOAD_LABELS[kind]
        count = usage["attempts"]
        rows.append((label, f"{format_usd(usage['settled'])} settled · {format_usd(usage['held'])} held "
                           f"· {count:,} {'attempt' if count == 1 else 'attempts'}"))
        rows.extend(_hold_rows(usage["holds"], label))
    if not balance["workloads"]:
        rows.append(("Recorded spending", "No attempts on this budget"))
    return rows


def budget_id_completions(fragment: str) -> Rows:
    from string import hexdigits

    from wairu.sessions.journal import default_journal
    from wairu.sessions.spending import BudgetLedger, format_usd

    if len(fragment) > 32 or any(char not in hexdigits for char in fragment):
        return []
    ledger = BudgetLedger(default_journal(), str(Path.cwd().resolve()))
    return [(budget, f"Workspace budget · {format_usd(cap)} cap") for budget, cap in ledger.budget_refs(fragment.lower())]


async def _background_swarm_budget_rows(session, conversation_budget) -> Rows:
    from wairu.repl.swarm_launch import background_swarm_budget

    budget = _text(background_swarm_budget(session))
    if budget is None or budget == conversation_budget:
        return []
    return [("Background swarm budget", _display(budget)), *await _workspace_budget_rows(budget, "Swarm workspace")]


async def _read(owner, method: str, *args):
    getter = getattr(owner, method, None)
    if callable(getter):
        try:
            result = getter(*args)
            return await result if inspect.isawaitable(result) else result
        except Exception as exc:
            logger.debug("Local statistics reader %s unavailable (%s)", method, type(exc).__name__)
    return None


def _saved_session_id(session) -> str | None:
    dispatcher = getattr(session, "_tool_dispatcher", None)
    return _text(getattr(dispatcher, "session_id", None)) or _text(getattr(session, "llmcore_session_id", None))


def _text(value) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _display(value, default="Unavailable") -> str:
    text = _text(value)
    return "".join(ch if ch.isprintable() else "�" for ch in text) if text else default


def _route(provider, model, *, pool=False) -> str:
    return f"pool:{_display(model)}" if pool else f"{_display(provider)}:{_display(model)}"


def _nonnegative_int(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _tokens(value) -> str:
    count = _nonnegative_int(value)
    return f"{count:,}" if count is not None else "Unavailable"


def _timestamp(value) -> datetime | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return None


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    units = [(days, "d"), (hours, "h"), (minutes, "m"), (seconds, "s")]
    return " ".join(f"{value}{unit}" for value, unit in units if value) or "0s"


def _metadata(obj) -> Mapping:
    metadata = getattr(obj, "metadata", None)
    return metadata if isinstance(metadata, Mapping) else {}


def _assistant_messages(saved) -> list:
    messages = getattr(saved, "messages", None)
    return [message for message in messages if getattr(message, "role", None) == "assistant"] if isinstance(messages, list) else []


@dataclass(frozen=True)
class _Call:
    provider: str | None
    model: str | None
    instance: str | None
    prompt: int | None
    completion: int | None
    cache_read: int | None
    cache_write: int | None
    cache_write_in_prompt: bool | None
    cache_write_12h: int | None
    reasoning: int | None
    reported_usd: float | None
    timestamp: datetime | None
    source: str
    requested_effort: str | None = None
    explicit_total: int | None = None
    saved_estimate: float | None = None

    @classmethod
    def from_record(cls, data: Mapping, timestamp, *, source: str, observed: Mapping | None = None) -> _Call:
        usage = observed if observed is not None else data
        prompt = _nonnegative_int(usage.get("prompt_tokens"))
        completion = _nonnegative_int(usage.get("completion_tokens"))
        cached = _nonnegative_int(usage.get("cached_tokens"))
        if cached is not None and (prompt is None or cached > prompt):
            cached = None
        write_included = usage.get("cache_write_in_prompt", False if observed is None else None)
        writes = _nonnegative_int(usage.get("cache_write_tokens"))
        extended = _nonnegative_int(usage.get("cache_write_12h_tokens"))
        reasoning = _nonnegative_int(usage.get("reasoning_tokens"))
        if reasoning is not None and (completion is None or reasoning > completion):
            reasoning = None
        return cls(
            _text(data.get("adapter_provider")) or _text(data.get("provider")),
            _text(data.get("model")), _text(data.get("configured_instance")),
            prompt, completion, cached,
            writes, write_included if type(write_included) is bool else None, extended,
            reasoning,
            nonnegative_usd(usage.get("reported_cost_usd")) if observed is not None else None,
            _timestamp(timestamp), source, explicit_total=_nonnegative_int(usage.get("total_tokens")),
        )

    @property
    def counted(self) -> bool:
        return self.prompt is not None and self.completion is not None

    @property
    def measured_total(self) -> int | None:
        if self.prompt is not None and self.completion is not None:
            return self.prompt + self.completion
        return self.explicit_total

    @property
    def route(self) -> UsageRoute | None:
        return UsageRoute.observed(self.provider, self.model, self.instance)


def _message_call(message) -> _Call | None:
    metadata = _metadata(message)
    timestamp = getattr(message, "timestamp", None)
    if observed := saved_provider_usage(metadata):
        return _Call.from_record(metadata, timestamp, source="provider-reported", observed=observed)
    # A reply needs usage metadata to establish a recorded model call.
    if "prompt_tokens" in metadata or "completion_tokens" in metadata:
        source = "provider-reported" if metadata.get("token_usage_source") == "provider" else "locally estimated"
        return _Call.from_record(metadata, timestamp, source=source)
    return None


def _conversation_calls(saved) -> list[_Call]:
    return [call for message in _assistant_messages(saved) if (call := _message_call(message)) is not None]


def _darwin_calls(saved) -> list[_Call]:
    interactions = _metadata(saved).get("interactions")
    if not isinstance(interactions, list):
        return []
    calls = []
    for row in interactions:
        if not isinstance(row, Mapping) or row.get("source") != "darwin":
            continue
        if row.get("total_tokens") == 0 and not (row.get("prompt_tokens") or row.get("completion_tokens")):
            # llmcore stores missing attempt usage as zero-filled interaction fields.
            route = {key: row.get(key) for key in ("provider", "model")}
            call = _Call.from_record(route, row.get("timestamp"), source="unavailable")
        else:
            call = _Call.from_record(row, row.get("timestamp"), source="Darwin phase")
        calls.append(replace(call, reported_usd=nonnegative_usd(row.get("reported_cost_usd"))))
    return calls


@dataclass
class _SavedUsage:
    calls: int = 0
    prompt: int = 0
    completion: int = 0
    prompt_coverage: int = 0
    completion_coverage: int = 0
    total_tokens: int = 0
    total_coverage: int = 0
    sources: dict[str, int] = field(default_factory=dict)
    reported_tokens: int = 0
    reported_total_coverage: int = 0
    cache_read: int = 0
    cache_read_prompt: int = 0
    cache_read_coverage: int = 0
    cache_write: int = 0
    cache_write_coverage: int = 0
    cache_write_12h: int = 0
    cache_write_12h_coverage: int = 0
    reasoning: int = 0
    reasoning_coverage: int = 0
    prices: list[float] = field(default_factory=list)
    reported_fees: list[float] = field(default_factory=list)

    def add(self, call: _Call, cost: float | None) -> None:
        self.calls += 1
        if call.counted:
            self.sources[call.source] = self.sources.get(call.source, 0) + 1
        self.prompt += call.prompt or 0
        self.completion += call.completion or 0
        self.prompt_coverage += int(call.prompt is not None)
        self.completion_coverage += int(call.completion is not None)
        if (total := call.measured_total) is not None:
            self.total_tokens += total
            self.total_coverage += 1
            if call.source == "provider-reported":
                self.reported_tokens += total
                self.reported_total_coverage += 1
        if call.cache_read is not None:
            self.cache_read += call.cache_read
            self.cache_read_prompt += call.prompt or 0
            self.cache_read_coverage += 1
        if call.cache_write is not None:
            self.cache_write += call.cache_write
            self.cache_write_coverage += 1
            if call.cache_write_12h is not None and call.cache_write_12h <= call.cache_write:
                self.cache_write_12h += call.cache_write_12h
                self.cache_write_12h_coverage += 1
        if call.reasoning is not None:
            self.reasoning += call.reasoning
            self.reasoning_coverage += 1
        if cost is not None:
            self.prices.append(cost)
        if call.reported_usd is not None:
            self.reported_fees.append(call.reported_usd)

    def token_pair(self) -> tuple[str, str]:
        prompt = f"{self.prompt:,}" if self.prompt_coverage else "unknown"
        completion = f"{self.completion:,}" if self.completion_coverage else "unknown"
        return prompt, completion

    def token_summary(self) -> str:
        if not (self.prompt_coverage or self.completion_coverage):
            return "Tokens unavailable"
        prompt, completion = self.token_pair()
        return f"{prompt} in / {completion} out"

    def source_summary(self) -> str:
        coverage = [f"{count:,} {source}" for source, count in sorted(self.sources.items())]
        if incomplete := self.calls - sum(self.sources.values()):
            coverage.append(f"{incomplete:,} incomplete")
        return ", ".join(coverage)

    def fee_summary(self) -> str | None:
        if self.reported_fees:
            subtotal = math.fsum(self.reported_fees)
            return f"${subtotal:.6f} USD · {len(self.reported_fees):,}/{self.calls:,} reported"
        return None

    def route_cost_summary(self) -> str:
        detail = f"Estimate {_cost(self.prices, self.calls)}"
        if fees := self.fee_summary():
            detail += f" · Provider fees {fees}"
        return detail


def _estimate(client, call: _Call) -> float | None:
    if call.saved_estimate is not None:
        return call.saved_estimate
    route = call.route
    if not call.counted or route is None:
        return None
    return estimate_usage_cost(client, route, {
        "prompt_tokens": call.prompt, "completion_tokens": call.completion, "cached_tokens": call.cache_read,
        "cache_write_tokens": call.cache_write, "cache_write_in_prompt": call.cache_write_in_prompt,
        "cache_write_12h_tokens": call.cache_write_12h, "reasoning_tokens": call.reasoning,
    })


def _cost(prices: list[float], calls: int) -> str:
    return f"${_money(math.fsum(prices))} USD · {len(prices):,}/{calls:,} priced" if prices else "Unavailable"


def _money(value: float) -> str:
    return f"{value:.8f}" if 0 < value < 0.0001 else f"{value:.4f}"


def _records(count: int) -> str:
    return f"{count:,} {'record' if count == 1 else 'records'}"


def _rollup_saved_calls(calls, client):
    total = _SavedUsage()
    by_route: dict[UsageRoute | None, _SavedUsage] = {}
    by_effort: dict[UsageRoute | None, dict[str | None, _SavedUsage]] = {}
    split_effort = any(call.requested_effort is not None for call in calls)
    for call in calls:
        price = _estimate(client, call)
        total.add(call, price)
        by_route.setdefault(call.route, _SavedUsage()).add(call, price)
        if split_effort:
            by_effort.setdefault(call.route, {}).setdefault(call.requested_effort, _SavedUsage()).add(call, price)
    return total, by_route, by_effort


def _effort_groups(by_effort, *, json_v1=False):
    for label, route in _route_labels(by_effort, json_v1=json_v1):
        for effort, usage in sorted(by_effort[route].items(), key=lambda pair: (pair[0] is None, pair[0] or "")):
            yield label, route, effort, usage


def _saved_usage_rows(label: str, calls: list[_Call], client, *, exact_totals=False) -> Rows:
    total, by_route, by_effort = _rollup_saved_calls(calls, client)
    rows = [(label, f"{_records(total.calls)} · {total.source_summary()}")]
    if total.prompt_coverage or total.completion_coverage:
        prompt, completion = total.token_pair()
        counts = f"{prompt} / {completion} tokens"
        if not exact_totals and total.prompt_coverage and total.completion_coverage:
            counts += f" · {total.prompt + total.completion:,} total"
        rows.append(("Recorded input / output", counts))
        if "provider-reported" in total.sources and len(total.sources) > 1:
            rows.append(("Provider-reported subtotal", f"{total.reported_tokens:,} tokens"))
    if exact_totals:
        rows.append(("Recorded total", f"{_tokens(total.total_tokens if total.total_coverage else None)} tokens · "
                     f"{total.total_coverage:,}/{total.calls:,} records"))
        rows.append(("Recorded token coverage", f"Input {total.prompt_coverage:,}/{total.calls:,} · "
                     f"Output {total.completion_coverage:,}/{total.calls:,}"))
    for kind, count, coverage in (
        ("read", total.cache_read, total.cache_read_coverage), ("write", total.cache_write, total.cache_write_coverage),
    ):
        detail = f"{count:,} tokens · {coverage:,}/{total.calls:,} records" if coverage else "Unavailable"
        if kind == "read" and total.cache_read_prompt:
            detail += f" · {count / total.cache_read_prompt:.1%} of input where known"
        rows.append((f"Recorded cache {kind}", detail))
    if total.reasoning_coverage:
        rows.append(("Recorded reasoning output", f"{total.reasoning:,} tokens within output · "
                     f"{total.reasoning_coverage:,}/{total.calls:,} records"))
    if total.cache_write_12h:
        rows.append(("Recorded 12-hour cache writes", f"{total.cache_write_12h:,} tokens · "
                     f"{total.cache_write_12h_coverage:,}/{total.calls:,} records"))
    price_note = " · cache adjustment where recorded" if total.prices else ""
    rows.append(("Model-card estimate", _cost(total.prices, total.calls) + price_note))
    if fees := total.fee_summary():
        rows.append(("Provider-reported fees", fees))
    timestamped = [call.timestamp for call in calls if call.timestamp is not None]
    if timestamped:
        elapsed = _duration((max(timestamped) - min(timestamped)).total_seconds())
        rows.append(("Recorded interaction span", f"{elapsed} · {len(timestamped):,}/{total.calls:,} timestamped"))
    for route, usage in _named_routes(by_route):
        rows.append((route, f"{_records(usage.calls)} · {usage.token_summary()} · "
                            f"{usage.source_summary()} · {usage.route_cost_summary()}"))
    if by_effort:
        pinned = sum(call.requested_effort is not None for call in calls)
        rows.append(("Requested reasoning effort", f"{pinned:,}/{total.calls:,} records with a pinned setting"))
        for route, _, effort, usage in _effort_groups(by_effort):
            detail = f"{_records(usage.calls)} · {usage.token_summary()}"
            if usage.reasoning_coverage:
                detail += f" · {usage.reasoning:,} reasoning tokens ({usage.reasoning_coverage:,}/{usage.calls:,} observed)"
            rows.append((f"{route} · {_effort_label(effort)}", f"{detail} · {usage.source_summary()} · "
                         f"{usage.route_cost_summary()}"))
    return rows


def _effort_label(effort):
    return f"requested {_display(effort)}" if effort else "effort unrecorded"


async def _saved_provider_tool_rows(workspace: str, parent: str | None, client) -> Rows:
    if parent is None:
        return []
    from wairu.sessions.journal import default_journal
    from wairu.sessions.provider_tool_usage import read_conversation_tool_usage

    try:
        observations = await asyncio.to_thread(read_conversation_tool_usage, default_journal(), workspace, parent)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        logger.debug("Saved provider tool usage unavailable (%s)", type(exc).__name__)
        return [("Saved provider tools", "Recorded provider tool usage could not be verified")]
    return _provider_tool_rows(observations, client)


def _rollup_provider_tools(observations, client):
    total = _SavedUsage()
    by_tool: dict[str, dict[UsageRoute | None, _SavedUsage]] = {}
    for tool, fields in observations:
        call = _Call.from_record(fields, None, source="observed", observed=fields)
        price = _estimate(client, call)
        total.add(call, price)
        by_tool.setdefault(tool, {}).setdefault(call.route, _SavedUsage()).add(call, price)
    return total, by_tool


def _provider_tool_rows(observations, client, *, scope="Saved") -> Rows:
    if not observations:
        return []
    total, by_tool = _rollup_provider_tools(observations, client)

    def summary(usage: _SavedUsage) -> str:
        counted = sum(usage.sources.values())
        return f"{usage.token_summary()} · {counted:,}/{usage.calls:,} complete"

    rows = [
        (f"{scope} provider tools", _provider_tool_counts(Counter(tool for tool, _ in observations))),
        (f"{scope} provider tool tokens", summary(total)),
        (f"{scope} provider tool estimate", _cost(total.prices, total.calls)),
    ]
    if fees := total.fee_summary():
        rows.append((f"{scope} provider tool fees", fees))
    for tool, routes in sorted(by_tool.items()):
        for name, usage in _named_routes(routes):
            rows.append((f"{scope} provider tools · {tool} · {name}",
                         f"{summary(usage)} · {usage.route_cost_summary()}"))
    return rows


def turn_id_completions(session, fragment: str, *, include_darwin=False, include_headless=True, closed_only=False,
                        exclude=None) -> Rows:
    from wairu.sessions.conversation_index import recorded_turn_choices
    from wairu.sessions.journal import UninitializedJournal, default_journal

    prefix = fragment.casefold()
    if len(prefix) > 32 or any(char not in "0123456789abcdef" for char in prefix):
        return []
    workspace = str(Path.cwd().resolve())
    parent = _text(session.get_session_info().get("session_id"))
    try:
        with default_journal().transaction(timeout=0) as db:
            choices = recorded_turn_choices(db, workspace, parent, prefix, limit=8, include_darwin=include_darwin,
                                            include_headless=include_headless, closed_only=closed_only, exclude=exclude)
    except (FileNotFoundError, UninitializedJournal, sqlite3.OperationalError):
        return []
    rows = []
    for row in choices:
        if len(row["id"]) != 32 or any(char not in "0123456789abcdef" for char in row["id"]):
            continue
        engine = "" if row["category"] == "coding" else "Darwin "
        scope = "conversation" if row["parent"] else "headless"
        rows.append((row["id"], f"Recorded {engine}{scope} turn"))
    return rows


def _recorded_terminal(session):
    return (getattr(session, "_record_coding_turns", False) is True
            or (getattr(session, "active_engine", None) == "darwin"
                and getattr(session, "darwin_recording_enabled", False) is True))


def _read_usage_focus(journal, workspace, parent, turn_id):
    from wairu.sessions.conversation_index import conversation_turn
    from wairu.sessions.journal import UninitializedJournal

    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            return conversation_turn(db, workspace, parent, turn_id, include_darwin=True, prefer_pending=True)
    except (FileNotFoundError, UninitializedJournal):
        return None


async def _recorded_usage_focus(session, activity):
    from wairu.sessions.journal import default_journal

    turn_id = activity.recorded_turn_id if activity else None
    if not turn_id and (not _recorded_terminal(session) or _awaiting_recorded_opening(session, activity)):
        return None
    if parent := _text(session.get_session_info().get("session_id")):
        try:
            return await asyncio.to_thread(_read_usage_focus, default_journal(), str(Path.cwd().resolve()), parent, turn_id)
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise ValueError("Could not verify the selected recorded turn") from exc
    return None


async def _last_turn_usage_rows(session, *, turn_id: str | None = None, explicit: bool = False, current: bool = False) -> Rows:
    from wairu.sessions.darwin_turn_usage import read_darwin_turn_usage
    from wairu.sessions.journal import default_journal
    from wairu.sessions.turn_usage import read_last_turn_usage

    title = "Recorded turn" if explicit else ("Current recorded turn" if current else "Last recorded turn")
    parent = _text(session.get_session_info().get("session_id"))
    if parent is None and not explicit:
        return []
    workspace = str(Path.cwd().resolve())
    journal = default_journal()
    try:
        if turn_id:
            darwin = await asyncio.to_thread(read_darwin_turn_usage, journal, workspace, turn_id, parent=parent or "",
                                             include_headless=explicit)
            if darwin is not None:
                return darwin_turn_usage_rows(darwin)
        report = await asyncio.to_thread(
            read_last_turn_usage, journal, workspace, parent, turn_id=turn_id, include_headless=explicit,
        )
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        logger.debug("Saved turn usage unavailable (%s)", type(exc).__name__)
        return [(title, "Recorded usage could not be verified")]
    if report is None:
        if explicit:
            raise ValueError("No recorded turn with that ID in this conversation or the workspace's headless journal.")
        return [(title, "Recorded usage could not be verified")] if turn_id else []
    if explicit and not report["parent_session"]:
        title = "Recorded headless turn"
    return await recorded_turn_usage_rows(
        report, journal, workspace, client=getattr(session, "_llmcore", None), title=title,
    )


async def _turn_attempt_usage_rows(session, turn_id, terms, *, include_headless=False, pin_page=False) -> Rows:
    from wairu.sessions.darwin_turn_usage import read_darwin_turn_usage
    from wairu.sessions.journal import default_journal
    from wairu.sessions.recorded_provider import parse_turn_attempt_options, read_turn_attempts, turn_attempt_rows

    options = parse_turn_attempt_options(terms, default_turn=turn_id, usage_command=True)
    parent = _text(session.get_session_info().get("session_id"))
    if parent is None and not include_headless:
        raise ValueError("No recorded conversation is selected")
    workspace, journal = str(Path.cwd().resolve()), default_journal()
    try:
        if turn_id:
            darwin = await asyncio.to_thread(
                read_darwin_turn_usage, journal, workspace, parent=parent or "", attempts=True,
                include_headless=include_headless, **options,
            )
            if darwin is not None:
                return _attempt_page_rows(darwin, darwin_turn_usage_rows(darwin), pin_page=pin_page)
        report = await asyncio.to_thread(
            read_turn_attempts, journal, workspace, parent=parent, include_usage=True,
            include_headless=include_headless, **options,
        )
    except (OSError, sqlite3.Error) as exc:
        logger.debug("Recorded request usage unavailable (%s)", type(exc).__name__)
        raise ValueError("Could not read recorded request usage for this turn") from None
    return _attempt_page_rows(report, turn_attempt_rows(report), pin_page=pin_page)


def _attempt_page_rows(report, rows, *, pin_page):
    if pin_page and (before := report["next_before"]) is not None:
        label, _ = rows[-1]
        rows[-1] = (label, f"/usage turn {report['turn_id']} --attempts --before {before}")
    return rows


def _darwin_attempt_usage_rows(session, terms) -> Rows:
    from wairu.sessions.recorded_provider import parse_turn_attempt_options

    options = parse_turn_attempt_options(terms, usage_command=True)
    records = session._darwin_attempts
    before = options.get("before", len(records) + 1)
    if before > len(records) + 1:
        raise ValueError("The attempt number is ahead of the latest Darwin turn.")
    limit = options.get("limit", 12)
    end = max(0, before - 1 - limit)
    rows = [("Darwin · latest turn", f"{len(records):,} observations · this process")]
    rows.extend(_format_darwin_attempt_rows((number, records[number - 1]) for number in range(before - 1, end, -1)))
    if end:
        rows.append(("Older attempts", f"/usage last --attempts --before {end + 1} --limit {limit}"))
    return rows


async def _saved_darwin_attempt_rows(session, terms) -> Rows:
    from wairu.sessions.darwin_attempts import read_darwin_attempt_page
    from wairu.sessions.journal import default_journal
    from wairu.sessions.recorded_provider import parse_turn_attempt_options

    turn_id = None
    try:
        if terms and not terms[0].startswith("--"):
            turn_id, terms = UUID(terms[0]).hex, terms[1:]
        options = parse_turn_attempt_options(terms, default_turn=turn_id, usage_command=True)
    except ValueError:
        raise ValueError("Use /usage darwin [TURN_ID] [--before ATTEMPT] [--limit N] with N between 1 and 50.") from None
    parent = _text(session.get_session_info().get("session_id"))
    try:
        page = await asyncio.to_thread(
            read_darwin_attempt_page, default_journal(), str(Path.cwd().resolve()), parent, **options,
        ) if parent else None
    except (OSError, TypeError, sqlite3.Error) as exc:
        logger.debug("Saved Darwin attempt usage unavailable (%s)", type(exc).__name__)
        raise ValueError("Could not read saved Darwin attempts for this conversation.") from None
    if page is None:
        if turn_id is not None:
            raise ValueError("Unknown saved Darwin turn in this workspace conversation.")
        return [("Darwin · saved", "No saved Darwin attempts for this conversation")]
    saved_id, total, records, before = page
    rows = [("Darwin · saved turn", f"{saved_id} · {total:,} observations"), *_format_darwin_attempt_rows(records)]
    if before is not None:
        rows.append(("Older attempts", f"/usage darwin {saved_id} --before {before} --limit {options.get('limit', 12)}"))
    return rows


async def _saved_darwin_last_rows(session) -> Rows:
    """Summarize the latest saved Darwin turn for a cold /usage last."""
    from wairu.sessions.darwin_attempts import read_darwin_turn_summary
    from wairu.sessions.journal import default_journal
    from wairu.sessions.usage import TokenDetails, UsageRoute

    parent = _text(session.get_session_info().get("session_id"))
    empty = [("Darwin · saved", "No saved Darwin attempts for this conversation")]
    if not parent:
        return empty
    try:
        saved = await asyncio.to_thread(
            read_darwin_turn_summary, default_journal(), str(Path.cwd().resolve()), parent,
        )
    except (OSError, TypeError, sqlite3.Error) as exc:
        logger.debug("Saved Darwin turn summary unavailable (%s)", type(exc).__name__)
        raise ValueError("Could not read saved Darwin attempts for this conversation.") from None
    if saved is None:
        return empty
    turn_id, total, records = saved
    rows = [("Darwin · saved turn", f"{turn_id} · {total:,} attempts")]
    inputs = [record for record in records if "prompt_tokens" in record]
    outputs = [record for record in records if "completion_tokens" in record]
    if inputs:
        rows.append(("Darwin · input",
                     f"{sum(record['prompt_tokens'] for record in inputs):,} tokens · {len(inputs):,}/{total:,} attempts reported"))
    else:
        rows.append(("Darwin · input", f"Unavailable · 0/{total:,} attempts reported"))
    if outputs:
        rows.append(("Darwin · output",
                     f"{sum(record['completion_tokens'] for record in outputs):,} tokens · {len(outputs):,}/{total:,} attempts reported"))
    else:
        rows.append(("Darwin · output", f"Unavailable · 0/{total:,} attempts reported"))
    groups: dict[UsageRoute, list] = {}
    details = TokenDetails()
    for record in records:
        route = UsageRoute.observed(record.get("provider"), record.get("model"), record.get("configured_instance"))
        if route is not None:
            groups.setdefault(route, []).append(record)
        details.merge(TokenDetails.observed(record))
    if grouped := sorted(groups.items(), key=lambda item: (-len(item[1]), str(item[0]))):
        rows.append(("Darwin · routes", " · ".join(
            f"{_route(route.instance or route.provider, route.model)} {len(entries):,} attempts"
            for route, entries in grouped
        )))
    costs = [record["cost"] for record in records if "cost" in record]
    if estimate := format_estimated_cost(math.fsum(costs) if costs else None, len(costs), total):
        rows.append(("Darwin · estimate", estimate))
    fees = [record["reported_cost_usd"] for record in records if "reported_cost_usd" in record]
    if fee_total := format_reported_fees(math.fsum(fees) if fees else None, len(fees), total):
        rows.append(("Darwin · provider-reported fees", fee_total))
    rows.extend(_live_token_detail_rows("Darwin · saved", details, total))
    rows.append(("Usage details", f"/usage last --attempts · /usage darwin {turn_id}"))
    return rows


async def _last_journaled_chat_route(workspace: str, parent: str | None, session_id: str | None) -> str | None:
    """Fall back to the exact settled journal route when no client can serve one."""
    from wairu.sessions.journal import default_journal
    from wairu.sessions.turn_usage import read_last_journaled_chat_route as read_route

    if not parent or not session_id:
        return None
    try:
        route = await asyncio.to_thread(read_route, default_journal(), workspace, parent, session_id)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        logger.debug("Journaled chat route unavailable (%s)", type(exc).__name__)
        return None
    if not isinstance(route, dict) or not route.get("provider") or not route.get("model"):
        return None
    served = _route(route.get("configured_instance") or route["provider"], route["model"])
    if reported := _text(route.get("reported_model")):
        served += f" · reported as {_display(reported)}"
    if effort := _text(route.get("requested_effort")):
        served += f" · effort {_display(effort)}"
    return served


async def _previous_chat_route(dispatcher, client, saved_id, workspace, parent) -> Rows:
    saved = await _read_session(client, saved_id)
    service = next((meta for message in reversed(_assistant_messages(saved))
                    if (meta := _metadata(message)).get("provider") and meta.get("model")), None)
    title = "Last saved chat route"
    if service is None:
        service = getattr(dispatcher, "last_service", None)
        title = "Last chat route in this process"
    if isinstance(service, Mapping) and service.get("provider") and service.get("model"):
        served = _route(service.get("configured_instance") or service["provider"], service["model"])
        if (reported := _text(service.get("reported_model"))) and reported != service["model"]:
            served += f" · reported as {_display(reported)}"
        return [(title, served)]
    journaled = await _last_journaled_chat_route(workspace, parent, saved_id)
    return [("Last journaled chat route", journaled)] if journaled else []


def _format_darwin_attempt_rows(records) -> Rows:
    return [(f"#{number:,}", _format_darwin_observation(record)) for number, record in records] or [
        ("Model requests", "No recorded Darwin attempts on this page"),
    ]


def _format_darwin_observation(record) -> str:
    from wairu.sessions.darwin_native_timing import NATIVE_STREAM_TIMING
    from wairu.sessions.journal import format_elapsed_us
    from wairu.sessions.provider_failure import format_provider_failure

    parts = [_route(record.get("configured_instance") or record.get("provider"), record.get("model"))]
    if phase := _text(record.get("phase")):
        parts.append(_display(phase.upper()))
    parts.append(record.get("outcome") or "phase usage")
    if (proposals := record.get("native_proposal_count", 0)) > 1:
        parts.append(f"{proposals:,} native proposals, one considered")
    if (elapsed := record.get("elapsed_ns")) is not None:
        parts.append(format_elapsed_us(elapsed // 1000))
    if stream := record.get("native_stream_timing") or record.get(NATIVE_STREAM_TIMING):
        if not stream["confirmed"]:
            parts.append("native stream unconfirmed")
        else:
            for key, label in (("first_text_ns", "first native text"), ("first_tool_fragment_ns", "first native tool fragment")):
                if (timing := stream.get(key)) is not None:
                    parts.append(f"{label} {format_elapsed_us(timing // 1000)}")
    if "prompt_tokens" in record or "completion_tokens" in record:
        parts.append(f"{_tokens(record.get('prompt_tokens'))} in / {_tokens(record.get('completion_tokens'))} out")
    if "total_tokens" in record and not {"prompt_tokens", "completion_tokens"} <= record.keys():
        parts.append(f"{_tokens(record['total_tokens'])} tokens total")
    elif not {"prompt_tokens", "completion_tokens"} & record.keys():
        parts.append("usage unavailable")
    if (fee := nonnegative_usd(record.get("reported_cost_usd"))) is not None:
        parts.append(f"${_money(fee)} USD provider fee")
    if (cost := nonnegative_usd(record.get("cost"))) is not None:
        parts.append(f"${_money(cost)} USD estimated")
    if spending := record.get("spending_state"):
        parts.append(f"spending {spending}")
    if original := record.get("resend_of"):
        parts.append(f"resend of #{original:,}")
    if failure := record.get("failure"):
        parts.append(format_provider_failure(failure))
    return " · ".join(parts)


def format_reopened_darwin_usage(recording) -> str | None:
    """Read the complete turn's accounting from the receipts already loaded for recovery."""
    from wairu.sessions.darwin_turn_usage import darwin_token_coverage

    usage = recording.usage_summary()
    attempts = usage["model_attempts"]
    if not attempts:
        return None
    coverage, total = darwin_token_coverage(recording.attempts.values())

    def counts(key, value):
        observed = coverage[key]
        amount = f"{value:,}" if observed else "unavailable"
        return amount if observed == attempts else f"{amount} ({observed:,}/{attempts:,} observed)"

    parts = [
        f"Recorded Darwin turn {recording.writer.id[:8]}",
        f"tokens: in {counts('input', usage['input_tokens'])} / out {counts('output', usage['output_tokens'])}",
        f"total {counts('total', total)}",
        f"{attempts:,} recorded attempts",
    ]
    if refused := usage.get("input_refusals"):
        parts.append(f"{refused:,} not sent")
    if estimate := format_estimated_cost(usage["estimated_cost_usd"], usage["priced_attempts"], attempts):
        parts.append(f"Estimate {estimate}")
    if fees := format_reported_fees(usage.get("reported_fees_usd"), usage.get("fee_calls", 0), attempts):
        parts.append(f"Provider fees {fees}")
    return " · ".join(parts)


def darwin_turn_usage_rows(report) -> Rows:
    """Render the same verified Darwin turn observations in CLI and chat."""
    from wairu.sessions.journal import format_elapsed_us

    route = report["recorded_route"]
    rows = [
        ("Darwin · recorded turn", f"{report['turn_id']} · {report['scope']} · {report['state']}"),
        ("Recorded route", _route(route["instance"], route["model"])),
    ]
    if pending := report["unconfirmed_attempt"]:
        rows.append(("Unconfirmed request", f"#{pending:,} · usage may still be unavailable"))
    if spending := report.get("spending"):
        rows.extend(_turn_spending_rows(spending["budget_id"], spending))
    if "requests" in report:
        rows.extend(_format_darwin_attempt_rows((request["number"], request) for request in report["requests"]))
        if before := report["next_before"]:
            rows.append(("Older attempts", f"--before {before}"))
        return rows

    usage, coverage = report["usage"], report["token_coverage"]
    total = usage["model_attempts"]
    rows.append(("Model requests", f"{total:,} recorded"))
    for direction in ("input", "output"):
        count = coverage[direction]
        value = f"{usage[f'{direction}_tokens']:,} tokens" if count else "Unavailable"
        rows.append((f"Darwin · {direction}", f"{value} · {count:,}/{total:,} attempts observed"))
    if "total" in coverage:
        value, count = report["measured_total_tokens"], coverage["total"]
        tokens = f"{value:,} tokens" if value is not None else "Unavailable"
        rows.append(("Darwin · total", f"{tokens} · {count:,}/{total:,} attempts observed"))
    details = TokenDetails(
        tokens=Counter({key: item["tokens"] for key, item in report["token_details"].items()}),
        samples=Counter({key: item["samples"] for key, item in report["token_details"].items()}),
        cache_read_input=report["cache_read_input_tokens"],
    )
    rows.extend(_live_token_detail_rows("Darwin", details, total))
    if estimate := format_estimated_cost(usage["estimated_cost_usd"], usage["priced_attempts"], total):
        rows.append(("Darwin · estimate", estimate))
    if fee := format_reported_fees(usage.get("reported_fees_usd"), usage.get("fee_calls", 0), total):
        rows.append(("Darwin · provider-reported fees", fee))
    timing = report["model_request_timing"]
    if timing["measured"]:
        rows.append(("Darwin · model time", f"{format_elapsed_us(timing['sum_us'])} · {timing['measured']:,}/{total:,} measured"))
    if streams := report.get("native_stream_timing"):
        count = streams["streams"]
        rows.append(("Darwin native streams", f"{streams['confirmed']:,}/{count:,} confirmed"))
        for key, label in (("first_content", "First native decision payload"), ("first_text", "First native response text"),
                           ("first_tool_fragment", "First native tool fragment")):
            sample = streams[key]
            detail = f"{sample['measured']:,}/{count:,} measured"
            if sample["measured"]:
                p50, p95 = (format_elapsed_us(sample[percentile] // 1000) for percentile in ("p50_ns", "p95_ns"))
                detail = f"p50 {p50} · p95 {p95} · {detail}"
            rows.append((label, detail))
    if wall := report.get("wall_timing"):
        rows.extend(_recorded_wall_timing_rows(wall))
    if transitions := report.get("request_transitions"):
        rows.extend(_request_transition_rows(transitions))
    if swarm := report.get("swarm"):
        rows.extend(_turn_swarm_report_rows(swarm))
    elif report.get("swarm_unavailable"):
        rows.append(("Turn swarm", "Recorded worker usage could not be verified"))
    if council := report.get("council"):
        rows.extend(_council_usage_rows("Turn council", council))
        rows.extend(("Turn council details", f"/council usage {child}") for child in council["council_ids"])
    elif report.get("council_unavailable"):
        rows.append(("Turn council", "Recorded participant usage could not be verified"))
    for effect in report["native_effects"]:
        rows.append(("Native effect", f"{_display(effect['tool'])} · {effect['state']} · {effect['count']:,}"))
    return rows


def _recorded_wall_timing_rows(wall) -> Rows:
    from wairu.sessions.journal import format_elapsed_us

    rows = []
    categories = wall["categories"]
    if (covered := wall["covered_us"]) is not None:
        detail = (f"{format_elapsed_us(covered)} covered once · "
                  f"{format_elapsed_us(wall['outside_measured_windows_us'])} outside measured windows")
        if overlap := wall["cross_category_overlap_us"]:
            detail += f" · {format_elapsed_us(overlap)} shared by categories"
        rows.append(("Journal wall time", detail))
        contributions = [
            f"{label} {format_elapsed_us(value)}" for key, label in (
                ("model_request", "requests"), ("approval_wait", "approvals"), ("effect_to_result", "tool effects"),
            ) if (value := categories[key]["wall_us"]) is not None
        ]
        rows.append(("Wall time by category", " · ".join(contributions)))
    unpaired = sum(category["open"] for category in categories.values())
    unmeasured = sum(category["unmeasured"] for category in categories.values())
    if unpaired or unmeasured:
        rows.append(("Wall timing gaps", f"{unpaired:,} without an end receipt · {unmeasured:,} with unmeasurable bounds"))
    return rows


def _request_transition_rows(transitions) -> Rows:
    from wairu.sessions.journal import format_elapsed_us

    rows = []
    for key, label in (
        ("opening_to_request", "Turn opening to first request"),
        ("model_to_tool", "Model receipt to first tool receipt"),
        ("model_to_verifier", "Model receipt to first verifier receipt"),
        ("tool_to_verifier", "Last tool receipt to verifier admission"),
        ("verifier_to_verifier", "Verifier verdict to next verifier admission"),
        ("verification", "Verifier admission to verdict"),
        ("tool_to_request", "Last tool receipt to next request"),
        ("verifier_to_request", "Verifier verdict to next request"),
        ("model_to_request", "Model receipt to next request"),
        ("tool_to_close", "Last tool receipt to turn close"),
        ("verifier_to_close", "Verifier verdict to turn close"),
        ("model_to_close", "Model receipt to turn close"),
    ):
        if timing := transitions["stages"].get(key):
            detail = f"{timing['measured']:,}/{timing['boundaries']:,} intervals measured"
            if longest := timing.get("longest"):
                detail += f" · {format_elapsed_us(timing['sum_us'])} summed"
                detail += f" · longest #{longest['from_sequence']} → #{longest['to_sequence']} {format_elapsed_us(longest['elapsed_us'])}"
                if paused := timing.get("paused_us"):
                    detail += f" · includes {format_elapsed_us(paused)} paused"
            rows.append((label, detail))
    pauses = transitions["pauses"]
    if pauses["boundaries"] or pauses["open"]:
        detail = f"{pauses['measured']:,}/{pauses['boundaries']:,} completed intervals measured"
        if pauses["measured"]:
            detail += f" · {format_elapsed_us(pauses['sum_us'])} paused"
        if pauses["open"]:
            detail += f" · {pauses['open']:,} awaiting a resume receipt"
        rows.append(("Recorded pauses", detail))
    return rows


async def recorded_turn_usage_rows(report, journal, workspace, *, client=None, title="Recorded turn") -> Rows:
    from wairu.sessions.turn_recovery import recorded_route_row
    from wairu.sessions.turn_usage import read_pending_model_usage

    parent = report["parent_session"]
    legacy_ids = {step["assistant_id"] for step in report["steps"] if _text(step.get("assistant_id"))}
    by_id = {}
    if legacy_ids:
        saved = await _read_session(client, _text(report["session_id"]))
        by_id = {message.id: _message_call(message) for message in _assistant_messages(saved)
                 if getattr(message, "id", None) in legacy_ids}
    calls = []
    for step in report["steps"]:
        calls.append(_recorded_step_call(step, saved=by_id.pop(step.get("assistant_id"), None)))
    rows = [(title, f"{report['turn_id']} · #{report['through_seq']} · {report['phase']}")]
    if route := report["recorded_route"]:
        rows.append(recorded_route_row(route))
    if stop := report.get("tool_stop"):
        rows.append(("Tool stop", stop.replace("_", " ")))
    if limit := report.get("tool_round_limit_reached"):
        rows.append(("Tool round limit", f"Reached at step {limit} · tools disabled for the final response"))
    if limit := report.get("max_output_tokens"):
        rows.append(("Requested output limit", f"{limit:,} tokens per model request"))
    if limit := report.get("reasoning_tokens"):
        rows.append(("Requested reasoning limit", f"{limit:,} tokens within the output limit"))
    if tasks := report.get("task_list"):
        status = ", ".join(f"{count} {state.replace('_', ' ')}" for state, count in sorted(tasks["statuses"].items()))
        rows.append(("Task list", f"Revision {tasks['revision']} · {status or 'empty'}"))
    counts = report["model_requests"].copy()
    reply = await read_pending_model_usage(client, journal, workspace, parent, report["pending_reply"])
    if reply:
        counts["unconfirmed"] -= 1
        counts["reply saved"] += 1
    rows.extend(_model_request_rows(counts))
    if timing := report.get("first_tool_proposal_timing"):
        rows.append(("First accepted tool proposal", _first_tool_proposal_row(timing)))
    if count := report.get("automatic_idle_retries"):
        rows.append(("Automatic idle retries",
                     f"{count} · stream idle · additional charge possible"))
    rows.extend(_recorded_activity_rows(report))
    if calls:
        rows.extend(_saved_usage_rows("Saved model steps", calls, client))
    else:
        rows.append(("Saved model steps", "No settled model usage observed yet"))
    if reply:
        call = _model_usage_call(reply)
        source = call.source if call.counted else "usage incomplete"
        tokens = f"{_tokens(call.prompt)} in / {_tokens(call.completion)} out"
        item = f"{_route(call.instance or call.provider, call.model)} · {tokens} · {source}"
        if call.reported_usd is not None:
            item += f" · provider fee ${call.reported_usd:.6f} USD"
        rows.append(("Saved reply awaiting recovery", item))
    rows.extend(_provider_tool_rows(report["tools"], client))
    rows.extend(_turn_spending_rows(report["budget_id"], report["spending"]))
    if parent:
        rows.extend(await asyncio.to_thread(_turn_swarm_rows, workspace, parent, report["turn_id"]))
    checkpoints = _checkpoints(report)
    if check := report.get("required_check"):
        summary = required_check_summary(check)
        if (ordinary := check.get("ordinary_round_limit")) is not None:
            if count := sum("step" in checkpoint for checkpoint in checkpoints):
                checks = "early check" if count == 1 else "early checks"
                summary += f" · {ordinary - count} ordinary + {count} {checks} + 1 reserved round"
            else:
                summary += f" · {ordinary} ordinary + 1 reserved round"
        rows.append(("Required shell check", summary))
    rows.extend(_checkpoint_row(checkpoint) for checkpoint in checkpoints)
    if finish := report.get("check_finish"):
        rows.append(_check_finish_row(finish))
    return rows


def _first_tool_proposal_row(timing):
    from wairu.sessions.journal import format_elapsed_us

    measured, groups = timing["measured"], timing["proposal_groups"]
    if not groups:
        return "No accepted tool proposal observed yet"
    summary = f"{measured}/{groups} measured"
    if reconciled := timing["reconciled_groups"]:
        summary += f" · {reconciled} reconciled with unknown timing"
    for name, key in (("p50", "p50_us"), ("p95", "p95_us")):
        if (elapsed := timing[key]) is not None:
            summary += f" · {name} {format_elapsed_us(elapsed)}"
    if (first := timing["first"]) is not None:
        summary += f" · first at step {first['step'] + 1} · receipt #{first['proposal_sequence']}"
        if (opening := first.get("opening_elapsed_us")) is not None:
            summary += f" · {format_elapsed_us(opening)} from turn opening"
    return summary


def _check_finish_row(finish):
    return "Verification summary", f"tools disabled after shell result #{finish['result_sequence']}"


def _checkpoints(report):
    checkpoints = [single] if (single := report.get("check_checkpoint")) else report.get("checkpoints", [])
    if ready := report.get("required_edits_checkpoint"):
        return [*checkpoints, ready]
    return checkpoints


def _checkpoint_row(checkpoint):
    if checkpoint.get("after_required_edits"):
        count = checkpoint["ready_edits_observed"]
        edits = "required edit" if count == 1 else "required edits"
        summary = (f"at step {checkpoint['step']} after observing {count} {edits}"
                   f" · requested at journal #{checkpoint['sequence']} · {required_check_summary(checkpoint['result'])}")
        return "Early required check", summary
    summary = f"after {checkpoint['after_rounds']} tool rounds"
    step = checkpoint.get("step")
    gated = checkpoint.get("require_ready") is True
    if step is not None and step > checkpoint["after_rounds"] and not gated:
        summary = f"at step {step}, deferred from round {checkpoint['after_rounds']}"
    elif "ready_command_sha256" in checkpoint:
        if ready := checkpoint.get("ready_result_sequence"):
            summary = f"at step {checkpoint['step']} following readiness result #{ready}"
        elif "step" in checkpoint:
            summary = f"at round deadline {checkpoint['after_rounds']}"
        else:
            summary = "after a passing readiness check"
            if not gated:
                summary += f" or {checkpoint['after_rounds']} tool rounds"
    elif count := checkpoint.get("ready_files_count"):
        if observed := checkpoint.get("ready_files_observed"):
            summary = f"at step {checkpoint['step']} after observing {observed} readiness files"
        elif step is not None:
            summary = f"at round deadline {checkpoint['after_rounds']}"
        else:
            files = "1 readiness file is" if count == 1 else f"{count} readiness files are"
            summary = f"when {files} present"
            if not gated:
                summary += f" or after {checkpoint['after_rounds']} tool rounds"
    elif count := checkpoint.get("ready_edits_count"):
        if observed := checkpoint.get("ready_edits_observed"):
            summary = f"at step {step} after verifying {observed} required edit{'s' if observed != 1 else ''}"
        elif step is not None:
            summary = f"at round deadline {checkpoint['after_rounds']}"
        else:
            edits = "the one required edit is" if count == 1 else f"all {count} required edits are"
            summary = f"when {edits} verified"
            if not gated:
                summary += f" or after {checkpoint['after_rounds']} tool rounds"
    if gated and step is not None and step > checkpoint["after_rounds"]:
        summary += f" · target round {checkpoint['after_rounds']}"
    if checkpoint.get("independent"):
        summary += " · independent"
    if sequence := checkpoint.get("sequence"):
        summary += f" · requested at journal #{sequence}"
    else:
        summary += " · no request recorded"
    if (result := checkpoint.get("result")) and (not gated or step is not None):
        summary += f" · {required_check_summary(result)}"
        if result_sequence := result.get("result_sequence"):
            summary += f" · shell result #{result_sequence}"
    return "Early verification", summary


def _recorded_activity_rows(report) -> Rows:
    from wairu.sessions.journal import format_elapsed_us
    from wairu.sessions.tool_inventory_receipts import approval_activity_rows
    from wairu.sessions.tool_outcomes import format_source_range_summary

    rows = []
    if (span := report["journal_span_us"]) is not None:
        rows.append(("Turn journal span", format_elapsed_us(span)))
    tools = report["tool_activity"]

    def count_outcomes(counts):
        fields = [f"{sum(counts.values()):,} recorded"]
        fields.extend(f"{count:,} {state}" for state, count in sorted(counts.items()))
        return " · ".join(fields)

    if tools["outcomes"]:
        rows.append(("Local tool calls", count_outcomes(tools["outcomes"])))
        rows.extend((f"Tool · {name}", count_outcomes(counts)) for name, counts in sorted(tools["by_tool"].items()))
    if rejected := tools["rejected_groups"]:
        rows.append(("Rejected tool groups", f"{rejected:,}"))
    reads = tools.get("local_reads", {})
    if source_ranges := reads.get("batch_ranges"):
        rows.append(("Native source ranges", format_source_range_summary(source_ranges)))
    if reads.get("successful"):
        rows.append(("Repeated local reads", f"{reads['repeated']:,} repeats · "
                     f"{reads['comparable']:,}/{reads['successful']:,} successful reads comparable"))
    if saved := tools.get("saved_text_recovery"):
        pages, sources = saved["pages"], saved["source_results"]
        rows.append(("Historical text recovered", f"{pages:,} {'page' if pages == 1 else 'pages'} · {saved['bytes']:,} bytes · "
                     f"{sources:,} {'source result' if sources == 1 else 'source results'}"))
    for key, label in (("shell_feedback_offload", "Shell feedback offload"), ("file_feedback_offload", "File feedback offload")):
        if feedback := report.get(key):
            description = (f"{feedback['original_bytes']:,} → {feedback['projected_bytes']:,} bytes"
                           f" · {feedback['results']:,} results")
            if unchanged := feedback.get("unchanged_results"):
                description += f" · {unchanged:,} unchanged {'reread' if unchanged == 1 else 'rereads'}"
            rows.append((label, description))
    for label, timing in (
        ("Request to receipt", report["model_request_timing"]),
        ("Approval wait", tools["timings"]["approval_wait_us"]),
        ("Effect to result", tools["timings"]["effect_to_result_us"]),
    ):
        if timing["boundaries"]:
            coverage = f"{timing['measured']:,}/{timing['boundaries']:,} intervals measured"
            if timing["measured"]:
                total, longest = format_elapsed_us(timing["sum_us"]), format_elapsed_us(timing["longest_us"])
                coverage += f" · {total} summed · {longest} longest"
            rows.append((label, coverage))
    rows.extend(approval_activity_rows(tools.get("approvals", {})))
    rows.extend(_recorded_wall_timing_rows(report["wall_timing"]))
    rows.extend(_request_transition_rows(report["request_transitions"]))
    first_text = report["first_stream_text_timing"]
    if first_text["measured"]:
        p50, p95 = (format_elapsed_us(first_text[key] // 1000) for key in ("p50_ns", "p95_ns"))
        rows.append(("First streamed text", f"p50 {p50} · p95 {p95} · "
                     f"{first_text['measured']:,}/{first_text['requests']:,} requests measured from dispatch"))
    if provider_latency := report.get("provider_latency"):
        from wairu.sessions.provider_latency import provider_latency_rows

        rows.extend(provider_latency_rows(provider_latency))
    if native := report.get("native_input"):
        from wairu.sessions.recorded_provider import format_native_input

        latest, peak = native["latest"], native["peak_bytes"]
        rows.append(("Prepared wire input",
                     f"latest measured #{latest['request_sequence']} · {format_native_input(latest)} · "
                     f"{native['measured_requests']:,}/{native['total_requests']:,} requests measured"))
        rows.append(("Peak measured wire input", f"{peak['input_bytes']:,} B · request #{peak['request_sequence']}"))
    if decisions := report.get("interactive_compaction"):
        from wairu.sessions.headless_compaction import describe_rolling_compaction

        rows.extend(("Active-turn compaction", describe_rolling_compaction(item)) for item in decisions)
    if fallback := report.get("interactive_tokenizer_fallback"):
        from wairu.sessions.headless_compaction import describe_tokenizer_fallback

        rows.append(("Serving tokenizer fallback", describe_tokenizer_fallback(fallback)))
    return rows


def _model_usage_call(receipt: Mapping) -> _Call:
    source, fields = receipt["source"], receipt["fields"]
    call = _Call.from_record(fields, None, source=source, observed=fields if source == "provider-reported" else None)
    if source != "provider-reported" and "reported_cost_usd" in fields:
        call = replace(call, reported_usd=nonnegative_usd(fields["reported_cost_usd"]))
    if (estimate := nonnegative_usd(receipt.get("estimated_cost_usd"))) is not None:
        call = replace(call, saved_estimate=estimate)
    return call


def _recorded_step_call(step, *, saved=None):
    call = _model_usage_call(step) if "fields" in step else saved or _Call.from_record({}, None, source="unavailable")
    return replace(call, requested_effort=effort) if (effort := step.get("requested_effort")) else call


def _recorded_model_calls(report):
    return [_recorded_step_call(step) for step in report["steps"]]


async def _read_conversation_usage(workspace, parent, *, include_related_usage, require_darwin=False):
    from wairu.sessions.journal import default_journal
    from wairu.sessions.turn_usage import read_recorded_conversation_usage

    if parent is None:
        return None
    try:
        return await asyncio.to_thread(read_recorded_conversation_usage, default_journal(), workspace, parent,
                                       include_swarm=include_related_usage, require_darwin=require_darwin)
    except (OSError, ValueError, sqlite3.Error) as exc:
        logger.debug("Recorded conversation usage unavailable (%s)", type(exc).__name__)
        raise ValueError("Recorded conversation usage could not be verified") from None


async def _recorded_conversation_rows(workspace, parent, client, *, include_related_usage=False) -> Rows:
    try:
        report = await _read_conversation_usage(workspace, parent, include_related_usage=include_related_usage)
    except ValueError as exc:
        return [("Journaled conversation", str(exc))]
    if report is None:
        return []
    rows = recorded_conversation_usage_rows(report, client=client) if report["turns"] else []
    if include_related_usage:
        rows.extend(_provider_tool_rows(report["tools"], client, scope="Journaled"))
        rows.extend(_journaled_swarm_rows(report))
    return rows


def recorded_conversation_usage_rows(report, *, client=None) -> Rows:
    count = report["turns"]
    unavailable = report["unavailable_turns"]
    scope = f"{count - unavailable:,}/{count:,} recorded coding turns verified in this workspace"
    rows = [("Journaled conversation", scope)]
    if engines := report.get("turns_by_engine"):
        rows.append(("Recorded turns by engine", _turn_engine_summary(engines)))
    return [*rows, *_recorded_usage_rows(report, client)]


def _turn_engine_summary(engines):
    return " · ".join(f"{engines[key]:,} {name}" for key, name in (("lite", "Lite"), ("darwin", "Darwin"))
                      if engines.get(key))


def _recorded_workspace_usage_rows(report, *, client=None) -> Rows:
    from wairu.sessions.swarm_usage import format_assignment_outcomes

    since, before = report["since"], report["before"]
    dates = f" · UTC admission dates {since or 'earliest'} to {before or 'latest'}" if since or before else ""
    if before:
        dates += " (exclusive end)"
    count, matching = report["turns"], report["matching_turns"]
    verified = count - report["unavailable_turns"]
    kinds = report["verified_turn_kinds"]
    rows = [
        ("Journaled workspace", f"{verified:,}/{count:,} coding turns verified{dates}"),
        ("Turn coverage", f"{count:,} newest of {matching:,} matching · "
         f"{kinds['interactive']:,} verified interactive · {kinds['headless']:,} verified headless"),
        *_recorded_usage_rows(report, client),
        *_provider_tool_rows(report["tools"], client, scope="Workspace"),
    ]
    for workload, group in report["workloads"].items():
        label = f"Workspace {workload if workload != 'darwin' else 'Darwin'}"
        inspected, unavailable = group["inspected"], group["unavailable"]
        scope = f"{inspected - unavailable:,} verified · {inspected:,} newest of {group['matching']:,} matching"
        rows.extend(_saved_coordination_rows(label, scope, group))
        if unavailable:
            rows.append((f"{label} unavailable", f"{unavailable:,} could not be verified"))
        if assignments := format_assignment_outcomes(group.get("assignments", {})):
            rows.append((f"{label} assignments", assignments))
        if fees := format_reported_fees(group.get("reported_fees_usd"), group.get("fee_calls", 0), group["usage_entries"]):
            rows.append((f"{label} fees", fees))
        if (estimate := group.get("estimated_cost_usd")) is not None:
            rows.append((f"{label} estimate", f"{_money(estimate)} USD · "
                         f"{group['priced_attempts']:,}/{group['usage_entries']:,} priced"))
    return rows


def _recorded_usage_rows(report, client) -> Rows:
    rows = []
    if unavailable := report["unavailable_turns"]:
        rows.append(("Unavailable turns", f"{unavailable:,} could not be verified"))
    rows.extend(_model_request_rows(report["model_requests"]))
    if calls := _recorded_model_calls(report):
        rows.extend(_saved_usage_rows("Journaled model steps", calls, client, exact_totals=bool(report.get("turns_by_engine"))))
    else:
        rows.append(("Journaled model steps", "No settled model usage observed yet"))
    return rows


def _coordination_usage_json(group):
    routes = group["routes"]
    return {
        **group,
        **({"spending_unit": "nanoUSD"} if group["spending"] is not None else {}),
        "routes": [
            {"route": label, "provider": route.provider if route else None,
             "model": route.model if route else None, "instance": route.instance if route else None, **routes[route]}
            for label, route in _route_labels(routes, json_v1=True)
        ],
    }


def recorded_workspace_usage_json(report):
    fields = ("matching_turns", "verified_turn_kinds", "since", "before", "limit")
    return {
        **recorded_conversation_usage_json(report),
        **{key: report[key] for key in fields},
        "schema": "wairu.workspace.usage.v1",
        "workloads": {name: _coordination_usage_json(group) for name, group in report["workloads"].items()},
    }


def recorded_conversation_usage_json(report):
    total, routes, by_effort = _rollup_saved_calls(_recorded_model_calls(report), None)

    def counts(usage: _SavedUsage):
        return {
            "steps": usage.calls,
            "usage_sources": usage.sources,
            "provider_reported_tokens": usage.reported_tokens if usage.reported_total_coverage else None,
            "provider_reported_total_coverage": usage.reported_total_coverage,
            "total_tokens": usage.total_tokens if usage.total_coverage else None,
            "total_coverage": usage.total_coverage,
            **({"estimated_cost_usd": math.fsum(usage.prices), "estimate_coverage": len(usage.prices)} if usage.prices else {}),
            "incomplete_steps": usage.calls - sum(usage.sources.values()),
            **_usage_metrics_json(usage),
        }

    return {
        "schema": "wairu.conversation.usage.v1",
        "turns": report["turns"], "unavailable_turns": report["unavailable_turns"],
        **({"turns_by_engine": engines} if (engines := report.get("turns_by_engine")) else {}),
        "model_requests": dict(report["model_requests"]), "model_steps": counts(total),
        "routes": [
            {"route": label, "provider": route.provider if route else None,
             "model": route.model if route else None, "instance": route.instance if route else None, **counts(routes[route])}
            for label, route in _route_labels(routes, json_v1=True)
        ],
        **({"requested_effort_routes": [
            {"route": label, "provider": route.provider if route else None,
             "model": route.model if route else None, "instance": route.instance if route else None,
             "requested_effort": effort, **counts(usage)}
            for label, route, effort, usage in _effort_groups(by_effort, json_v1=True)
        ]} if by_effort else {}),
        **({"provider_tools": _provider_tool_usage_json(tools)} if (tools := report.get("tools")) else {}),
        **({"swarm": _coordination_usage_json(swarm)} if (swarm := report.get("swarm")) else {}),
        **({"swarm_unavailable": True} if report.get("swarm_unavailable") else {}),
    }


def _usage_metrics_json(usage: _SavedUsage) -> dict:
    return {
        "input_tokens": usage.prompt if usage.prompt_coverage else None,
        "input_coverage": usage.prompt_coverage,
        "output_tokens": usage.completion if usage.completion_coverage else None,
        "output_coverage": usage.completion_coverage,
        "cache_read_tokens": usage.cache_read if usage.cache_read_coverage else None,
        "cache_read_coverage": usage.cache_read_coverage,
        "cache_read_known_input_tokens": usage.cache_read_prompt if usage.cache_read_coverage else None,
        "cache_write_tokens": usage.cache_write if usage.cache_write_coverage else None,
        "cache_write_coverage": usage.cache_write_coverage,
        **({"cache_write_12h_tokens": usage.cache_write_12h, "cache_write_12h_coverage": usage.cache_write_12h_coverage}
           if usage.cache_write_12h_coverage else {}),
        "reasoning_tokens": usage.reasoning if usage.reasoning_coverage else None,
        "reasoning_coverage": usage.reasoning_coverage,
        "reported_fees_usd": math.fsum(usage.reported_fees) if usage.reported_fees else None,
        "fee_coverage": len(usage.reported_fees),
    }


def _provider_tool_usage_json(observations) -> dict:
    total, by_tool = _rollup_provider_tools(observations, None)

    def counts(usage):
        return {"calls": usage.calls, "complete_calls": sum(usage.sources.values()), **_usage_metrics_json(usage)}

    return {
        **counts(total),
        "routes": [
            {"tool": tool, "route": label, "provider": route.provider if route else None,
             "model": route.model if route else None, "instance": route.instance if route else None,
             **counts(routes[route])}
            for tool, routes in sorted(by_tool.items()) for label, route in _route_labels(routes, json_v1=True)
        ],
    }


def format_attached_conversation_usage(report) -> str:
    """Summarize the shared journal snapshot for an attached terminal."""
    turns, missing = report["turns"], report["unavailable_turns"]
    lines = [f"Journaled conversation usage · {turns - missing:,}/{turns:,} turns verified"]
    if engines := report.get("turns_by_engine"):
        lines.append(f"Recorded turns by engine · {_turn_engine_summary(engines)}")
    lines.extend(f"{label} · {value}" for label, value in _model_request_rows(report["model_requests"]))
    totals = report["model_steps"]
    steps = totals["steps"]
    sources = totals["usage_sources"]
    provenance = [f"{sources[source]:,} {source}" for source in ("provider-reported", "locally estimated")
                  if source in sources]
    if incomplete := totals["incomplete_steps"]:
        provenance.append(f"{incomplete:,} incomplete")
    lines.append(" · ".join((f"Model steps · {steps:,}", *provenance)))
    for key, label in (("input", "Input"), ("output", "Output"), ("total", "Total"), ("cache_read", "Cache read"),
                       ("cache_write", "Cache write"), ("cache_write_12h", "12-hour cache write"),
                       ("reasoning", "Reasoning")):
        coverage = totals.get(f"{key}_coverage", 0)
        if coverage or key in {"input", "output"}:
            lines.append(f"{label} tokens · {_tokens(totals[f'{key}_tokens'])} · {coverage:,}/{steps:,} steps")
    if fees := format_reported_fees(totals["reported_fees_usd"], totals["fee_coverage"], steps):
        lines.append(f"Provider-reported fees · {fees}")
    if estimate := format_estimated_cost(totals.get("estimated_cost_usd"), totals.get("estimate_coverage", 0), steps):
        lines.append(f"Saved model-card estimate · {estimate}")
    routes = report["routes"]
    for route in routes[:12]:
        label = _display(route['route']).replace('/', ':', 1)
        lines.append(f"{label[:96]} · {_tokens(route['input_tokens'])} in / "
                     f"{_tokens(route['output_tokens'])} out · {route['steps']:,} steps")
    if len(routes) > 12:
        lines.append(f"{len(routes) - 12:,} more routes · use wairu session usage with --socket for JSON")
    if efforts := report.get("requested_effort_routes"):
        pinned = sum(row["steps"] for row in efforts if row["requested_effort"] is not None)
        lines.append(f"Requested reasoning effort · {pinned:,}/{steps:,} steps with a pinned setting")
        for route in efforts[:12]:
            label = _display(route["route"]).replace("/", ":", 1)
            detail = f"{_tokens(route['input_tokens'])} in / {_tokens(route['output_tokens'])} out · {route['steps']:,} steps"
            if coverage := route["reasoning_coverage"]:
                detail += f" · {route['reasoning_tokens']:,} reasoning tokens ({coverage:,}/{route['steps']:,} observed)"
            lines.append(f"{label[:96]} · {_effort_label(route['requested_effort'])} · {detail}")
        if len(efforts) > 12:
            lines.append(f"{len(efforts) - 12:,} more effort groups · use wairu session usage with --socket for JSON")
    if tools := report.get("provider_tools"):
        calls = tools["calls"]
        lines.append(f"Provider tools · Calls {calls:,} · Complete token samples {tools['complete_calls']:,}")
        for direction, label in (("input", "Input"), ("output", "Output")):
            lines.append(f"  {label} tokens · {_tokens(tools[f'{direction}_tokens'])} · "
                         f"{tools[f'{direction}_coverage']:,}/{calls:,} observed")
        if fees := format_reported_fees(tools["reported_fees_usd"], tools["fee_coverage"], calls):
            lines.append(f"  Provider-reported fees · {fees}")
        for route in tools["routes"][:12]:
            display_route = _display(route['route']).replace('/', ':', 1)
            label = f"{_display(route['tool'])} · {display_route[:96]}"
            detail = f"{_tokens(route['input_tokens'])} in / {_tokens(route['output_tokens'])} out"
            if fees := format_reported_fees(route["reported_fees_usd"], route["fee_coverage"], route["calls"]):
                detail += f" · Provider fees {fees}"
            lines.append(f"  {label} · {detail}")
        if len(tools["routes"]) > 12:
            lines.append(f"  {len(tools['routes']) - 12:,} more tool routes · use wairu session usage with --socket for JSON")
    lines.extend(f"{label} · {value}" for label, value in _journaled_swarm_rows(report, details=False))
    return "\n".join(lines)


def _model_request_rows(counts: Mapping[str, int]) -> Rows:
    if not counts:
        return []
    details = [f"{sum(counts.values()):,} recorded"]
    for label in ("settled", "reply saved", "waiting to send", "in progress", "not sent", "rate limited",
                  "context rejected", "unconfirmed", "failed", "interrupted"):
        if count := counts.get(label):
            details.append(f"{count:,} {label}")
    return [("Model requests", " · ".join(details))]


def _saved_coding_rows(workspace: str, parent: str | None) -> Rows:
    if parent is None:
        return []
    from wairu.sessions.journal import default_journal
    from wairu.sessions.spending import BudgetLedger, format_usd

    try:
        report = BudgetLedger(default_journal(), workspace).coding_usage(parent)
    except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
        logger.debug("Saved coding spending unavailable (%s)", type(exc).__name__)
        return [("Saved coding spending", "Recorded coding spending could not be verified")]
    if report is None:
        return []

    def totals(balance):
        return f"{format_usd(balance['settled'])} settled · {format_usd(balance['held'])} held"

    turns = report["turns"]
    scope = f"{turns:,} {'turn' if turns == 1 else 'turns'} · {_records(report['attempts'])}"
    rows = [("Saved coding spending · USD", f"{totals(report)} · {scope}")]
    rows.extend(_hold_rows(report["holds"], "Saved coding"))
    rows.extend(("Saved coding budget", f"{_display(budget)} · {totals(balance)}")
                for budget, balance in report["budgets"].items())
    return rows


def _saved_swarm_rows(workspace: str, parent: str | None) -> Rows:
    if parent is None:
        return []
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_usage import read_conversation_swarm_usage

    try:
        report = read_conversation_swarm_usage(default_journal(), workspace, parent)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        logger.debug("Saved swarm usage unavailable (%s)", type(exc).__name__)
        return [("Saved swarm", "Recorded worker usage could not be verified")]
    if report is None:
        return []
    return _swarm_usage_rows("Saved swarm", report)


def _turn_swarm_rows(workspace: str, parent: str, turn_id: str, *, details: bool = True) -> Rows:
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_usage import read_conversation_swarm_usage

    try:
        report = read_conversation_swarm_usage(default_journal(), workspace, parent, turn_id=turn_id)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        logger.debug("Turn swarm usage unavailable (%s)", type(exc).__name__)
        return [("Turn swarm", "Recorded worker usage could not be verified")]
    return _turn_swarm_report_rows(report, details=details) if report is not None else []


def _turn_swarm_report_rows(report, *, details: bool = True) -> Rows:
    rows = _swarm_usage_rows("Turn swarm", report, details=details)
    if details:
        rows.extend(("Turn swarm root", f"/swarm tree {root}") for root in report["roots"])
        rows.extend(("Turn review job", f"{job['job_id']} · {job['recorded_state']} · {job['batch_id']}")
                    for job in report["jobs"])
    return rows


def _swarm_usage_rows(label: str, report: dict, *, details: bool = True) -> Rows:
    from wairu.sessions.swarm_usage import format_assignment_outcomes

    batches = report["batches"]
    scope = f"{batches:,} {'batch' if batches == 1 else 'batches'}"
    if background := report.get("background_batches"):
        scope += f" ({background:,} background)"
    if goal_rounds := report.get("goal_rounds"):
        scope += f" · {len(goal_rounds):,} verified goal {'round' if len(goal_rounds) == 1 else 'rounds'}"
    if jobs := report.get("jobs"):
        scope += f" · {len(jobs):,} {'job' if len(jobs) == 1 else 'jobs'} admitted"
    rows = _saved_coordination_rows(label, scope, report, details=details)
    if assignments := format_assignment_outcomes(report.get("assignments", {})):
        rows.insert(1, (f"{label} assignments", assignments))
    return rows


def _journaled_swarm_rows(report, *, details=True) -> Rows:
    if swarm := report.get("swarm"):
        return _swarm_usage_rows("Journaled swarm", swarm, details=details)
    if report.get("swarm_unavailable"):
        return [("Journaled swarm", "Recorded worker usage could not be verified")]
    return []


def _saved_council_rows(workspace: str, parent: str | None) -> Rows:
    if parent is None:
        return []
    from wairu.sessions.council_usage import read_conversation_council_usage
    from wairu.sessions.journal import default_journal

    try:
        report = read_conversation_council_usage(default_journal(), workspace, parent)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        logger.debug("Saved council usage unavailable (%s)", type(exc).__name__)
        return [("Saved councils", "Recorded council usage could not be verified")]
    if report is None:
        return []
    return _council_usage_rows("Saved councils", report)


def _council_usage_rows(label, report) -> Rows:
    councils = report["councils"]
    return _saved_coordination_rows(label, f"{councils:,} {'council' if councils == 1 else 'councils'}", report)


def _saved_coordination_rows(label: str, scope: str, report: dict, *, details: bool = True) -> Rows:
    from wairu.sessions.spending import format_usd

    def token_summary(row):
        detail = f"Tokens unavailable · {_records(row['usage_entries'])}"
        if row["usage_samples"]:
            detail = (f"{row['input_tokens']:,} in / {row['output_tokens']:,} out · "
                      f"{row['usage_samples']:,}/{row['usage_entries']:,} records")
        if row.get("partial_entries"):
            detail += f" · {row['partial_entries']:,} partial"
        return detail

    rows = [(label, f"{scope} · {token_summary(report)}")]
    if details and (sources := format_token_sources(report.get("token_sources", {}))):
        rows.append((f"{label} token sources", sources))
    if details and (samples := report.get("cached_input_samples")):
        rows.append((f"{label} cache read", f"{report['cached_input_tokens']:,} tokens · {samples:,}/{report['usage_entries']:,} records"))
    if details and (samples := report.get("reasoning_samples")):
        rows.append((f"{label} reasoning", f"{report['reasoning_tokens']:,} tokens · {samples:,}/{report['usage_entries']:,} records"))
    if fees := format_reported_fees(report.get("reported_fees_usd"), report.get("fee_calls", 0), report["usage_entries"]):
        rows.append((f"{label} provider-reported fees", fees))
    if estimate := format_estimated_cost(report.get("estimated_cost_usd"), report.get("priced_calls", 0),
                                         report["usage_entries"]):
        rows.append((f"{label} estimated cost", estimate))
    if unconfirmed := sum(report["states"].get(state, 0) for state in ("started", "unknown", "unconfirmed")):
        rows.append((f"{label} unresolved", _records(unconfirmed)))
    if spending := report["spending"]:
        rows.append((f"{label} spending · USD",
                     f"{format_usd(spending['settled'])} settled · {format_usd(spending['held'])} held "
                     f"({format_usd(spending['unconfirmed_hold'])} unconfirmed)"))
    if details:
        for name, totals in _named_routes(report["routes"]):
            summary = token_summary(totals)
            if sources := format_token_sources(totals.get("token_sources", {})):
                summary += f" · {sources}"
            if fees := format_reported_fees(totals.get("reported_fees_usd"), totals.get("fee_calls", 0), totals["usage_entries"]):
                summary += f" · Provider fees {fees}"
            if estimate := format_estimated_cost(totals.get("estimated_cost_usd"), totals.get("priced_calls", 0),
                                                 totals["usage_entries"]):
                summary += f" · Estimated cost {estimate}"
            if ledger := totals.get("ledger_entries"):
                summary += (f" · {format_usd(totals['settled'])} settled · {format_usd(totals['held'])} held "
                            f"({format_usd(totals['unconfirmed_hold'])} unconfirmed) · {ledger:,} ledger records")
            rows.append((f"{label} · {name}", summary))
    return rows


def _route_labels(routes, *, json_v1=False):
    # Preserve the serialized label used by existing CLI and socket clients.
    separator = "/" if json_v1 else ":"
    labels = {route: f"{_display(route.instance or route.provider)}{separator}{_display(route.model)}"
              if route else "Serving route unavailable" for route in routes}
    counts = Counter(labels.values())
    return sorted(
        ((label if counts[label] == 1 else f"{label} ({_display(route.provider)})", route)
         for route, label in labels.items()),
        key=lambda row: row[0],
    )


def _named_routes(routes):
    if isinstance(routes, list):
        routes = {UsageRoute.observed(row["provider"], row["model"], row["instance"]): row for row in routes}
    return [(label, routes[route]) for label, route in _route_labels(routes)]


def _tally(session) -> UsageTally | None:
    tally = getattr(getattr(session, "_tool_dispatcher", None), "usage_tally", None)
    return tally if isinstance(tally, UsageTally) else None


def _run_tally(session, main: UsageTally | None) -> tuple[UsageTally | None, UsageTally | None]:
    side = getattr(session, "_side_usage", None)
    if not isinstance(side, UsageTally) or not (side.calls or side.unmetered_calls):
        return (main if main is not None and (main.calls or main.unmetered_calls) else None), None
    run = UsageTally()
    if main is not None:
        run.merge_session(main)
    run.merge_session(side)
    return run, side


@dataclass(frozen=True)
class RouteTokens:
    engine: str
    label: str
    inputs: int
    outputs: int
    incomplete: int


def run_route_tokens(session) -> tuple[RouteTokens, ...]:
    """Copy the named route meters before the local run report awaits budget I/O."""
    lite, _ = _run_tally(session, _tally(session))
    darwin = getattr(session, "_darwin_usage_tally", None)
    return tuple(
        RouteTokens(engine, label, usage.input_tokens, usage.output_tokens, usage.partial_calls + usage.unmetered_calls)
        for engine, tally in (("Lite", lite), ("Darwin", darwin)) if isinstance(tally, UsageTally)
        for label, usage in _named_routes(tally.routes)
    )


def usage_turn_number(session) -> int:
    tally = _tally(session)
    darwin = getattr(session, "_darwin_usage_tally", None)
    return (tally.turns if tally is not None else 0) + (darwin.turns if isinstance(darwin, UsageTally) else 0)


def _latest_darwin_tally(session) -> UsageTally | None:
    darwin = getattr(session, "_darwin_usage_tally", None)
    if (isinstance(darwin, UsageTally) and darwin.turns > 0
            and getattr(session, "_darwin_usage_turn", None) == getattr(session, "_turn_count", None)):
        return darwin
    return None


def _calls(counted: int, unmetered: int) -> str:
    return f"{counted:,} (+{unmetered:,} unmetered)" if unmetered else f"{counted:,}"


def _usage_summary(tally: UsageTally) -> str:
    return f"{tally.total_tokens:,} tokens · {_calls(tally.calls, tally.unmetered_calls)} calls"


def _provider_tool_counts(counts: Mapping[str, int]) -> str:
    return " · ".join(f"{name} {count:,}" for name, count in sorted(counts.items()))


def _live_token_detail_rows(label: str, details: TokenDetails, calls: int) -> Rows:
    rows = []
    for token_key, metric in (
        ("cached_tokens", "cache read"), ("cache_write_tokens", "cache write"),
        ("cache_write_12h_tokens", "12-hour cache write"), ("reasoning_tokens", "reasoning output"),
    ):
        if coverage := details.samples[token_key]:
            count = details.tokens[token_key]
            if token_key == "cache_write_12h_tokens" and not count:
                continue
            value = f"{count:,} tokens"
            if token_key == "reasoning_tokens":
                value += " within output"
            value += f" · {coverage:,}/{calls:,} calls"
            if token_key == "cached_tokens" and details.cache_read_input:
                value += f" · {count / details.cache_read_input:.1%} of input where known"
            rows.append((f"{label} · {metric}", value))
    return rows


def _live_usage_rows(session, scope: str, current_turn_meter: bool | None) -> Rows:
    tally = _tally(session)
    rows: Rows = []
    run, side = _run_tally(session, tally)
    if scope != "last" and run is not None:
        calls = run.calls + run.unmetered_calls
        rows.extend([
            ("This run · Lite calls", _calls(run.calls, run.unmetered_calls)),
            ("This run · input / output", f"{run.input_tokens:,} / {run.output_tokens:,} tokens"),
            ("This run · estimate", _live_cost(run.cost_usd, run.priced_calls, calls)),
            ("Live accounting scope", "Lite counts include side questions, merged workers and resumed conversations"),
        ])
        if sources := format_token_sources(run.token_sources):
            rows.append(("This run · token sources", sources))
        rows.extend(_live_token_detail_rows("This run", run.token_details, calls))
        if fees := format_reported_fees(run.reported_fees_usd, run.fee_calls, calls):
            rows.append(("This run · provider-reported fees", fees))
        if side is not None:
            rows.append(("This run · side questions", _usage_summary(side)))
        if run.provider_tools:
            rows.append(("This run · provider tools", _provider_tool_counts(run.provider_tools)))
        rows.extend(_live_route_rows("This run", run.routes, calls, run.partial_calls))
    darwin = getattr(session, "_darwin_usage_tally", None)
    if scope != "last" and isinstance(darwin, UsageTally) and (calls := darwin.calls + darwin.unmetered_calls):
        rows.extend([
            ("This run · Darwin attempts", _calls(darwin.calls, darwin.unmetered_calls)),
            ("This run · Darwin input / output", f"{darwin.input_tokens:,} / {darwin.output_tokens:,} tokens"),
            ("This run · Darwin estimate", _live_cost(darwin.cost_usd, darwin.priced_calls, calls)),
        ])
        rows.extend(_live_token_detail_rows("This run · Darwin", darwin.token_details, calls))
        rows.extend(_live_route_rows("This run · Darwin", darwin.routes, calls, darwin.partial_calls))
    if scope != "last":
        rows.extend(_probe_usage_rows(session))
    if scope != "run":
        if current_turn_meter is not False and (darwin := _latest_darwin_tally(session)) is not None:
            name = "Current turn" if current_turn_meter is not None else "Last turn"
            counts = f"in {darwin.turn_input_tokens:,} / out {darwin.turn_output_tokens:,}"
            calls = _calls(darwin.turn_calls, darwin.turn_unmetered_calls)
            rows.append((f"{name} · Darwin", f"{counts} · {calls} attempts"))
            total = darwin.turn_calls + darwin.turn_unmetered_calls
            rows.extend(_live_token_detail_rows(name, darwin.turn_token_details, total))
            rows.append((f"{name} · estimate", _live_cost(
                darwin.turn_cost_usd, darwin.turn_priced_calls, total,
            )))
            rows.extend(_live_route_rows(name, darwin.turn_routes, total, darwin.turn_partial_calls))
        elif current_turn_meter is not False and tally is not None and (tally.turn_calls or tally.turn_unmetered_calls):
            name = "Current turn" if current_turn_meter else "Last turn"
            calls = tally.turn_calls + tally.turn_unmetered_calls
            counts = f"in {tally.turn_input_tokens:,} / out {tally.turn_output_tokens:,}"
            counts += f" · {_calls(tally.turn_calls, tally.turn_unmetered_calls)} calls"
            rows.append((f"{name} · Lite", counts))
            if sources := format_token_sources(tally.turn_token_sources):
                rows.append((f"{name} · token sources", sources))
            rows.extend(_live_token_detail_rows(name, tally.turn_token_details, calls))
            rows.append((f"{name} · estimate", _live_cost(
                tally.turn_cost_usd, tally.turn_priced_calls, calls,
            )))
            if fees := format_reported_fees(tally.turn_reported_fees_usd, tally.turn_fee_calls, calls):
                rows.append((f"{name} · provider-reported fees", fees))
            if tally.turn_provider_tools:
                rows.append((f"{name} · provider tools", _provider_tool_counts(tally.turn_provider_tools)))
            rows.extend(_live_route_rows(
                name, tally.turn_routes, calls, tally.turn_partial_calls,
            ))
        elif current_turn_meter is not None:
            engine = "Darwin" if getattr(session, "active_engine", None) == "darwin" else "Lite"
            rows.append((f"Current turn · {engine}", f"No settled {engine} usage observed yet"))
        if current_turn_meter is not False:
            rows.extend(_attribution(session))
    if not rows and scope:
        detail = "No usage recorded for the latest turn" if run is not None else "No live usage in this process"
        rows.append(("Lite dispatcher", detail))
    return rows


def _probe_usage_rows(session, *, compact=False) -> Rows:
    from wairu.repl.provider_check import ProviderProbeUsage

    meter = getattr(session, "_provider_probe_usage", None)
    if not isinstance(meter, ProviderProbeUsage) or not (requests := sum(meter.outcomes.values())):
        return []
    label = "This run · provider probes"
    outcomes = " · ".join(f"{meter.outcomes[key]:,} {key}" for key in ("returned", "failed", "interrupted")
                          if meter.outcomes[key])
    rows = [(label, f"{requests:,} {'request' if requests == 1 else 'requests'} attempted · {outcomes}")]

    def counts(route, tally, total):
        parts = []
        for name, key, value in (("input", "prompt_tokens", tally.input_tokens),
                                 ("output", "completion_tokens", tally.output_tokens),
                                 ("total", "total_tokens", meter.reported_totals[route])):
            samples = meter.samples[route, key]
            if name == "total" and not samples:
                continue
            amount = f"{value:,}" if samples else "unavailable"
            parts.append(f"{name} {amount} ({samples:,}/{total:,} reported)")
        return " · ".join(parts)

    tally = meter.tally
    rows.append((f"{label} · tokens", counts(None, tally, requests)))
    if compact:
        return rows
    rows.append((f"{label} · estimate", _live_cost(tally.cost_usd, tally.priced_calls, requests, cache_adjusted=False)))
    for identity, route in _route_labels(tally.routes):
        route_usage = tally.routes[route]
        total = route_usage.calls + route_usage.unmetered_calls
        detail = counts(route, route_usage, total)
        estimate = _live_cost(route_usage.cost_usd, route_usage.priced_calls, total, cache_adjusted=False)
        rows.append((f"Probe · {identity}", f"{detail} · {estimate}"))
    return rows


def _live_route_rows(label, routes, calls, partial_calls) -> Rows:
    rows: Rows = []
    if partial_calls:
        rows.append((f"{label} · token coverage", f"{partial_calls:,}/{calls:,} calls have only one token count"))
    covered = 0
    for route, usage in _named_routes(routes):
        total = usage.calls + usage.unmetered_calls
        covered += total
        detail = f"{_calls(usage.calls, usage.unmetered_calls)} calls"
        if usage.partial_calls:
            detail += f" · {usage.partial_calls:,} partial"
        if usage.calls:
            detail += (f" · {usage.input_tokens:,} in / {usage.output_tokens:,} out"
                       f" · {_live_cost(usage.cost_usd, usage.priced_calls, total)}")
            if sources := format_token_sources(usage.token_sources):
                detail += f" · {sources}"
        if fees := format_reported_fees(usage.reported_fees_usd, usage.fee_calls, total):
            detail += f" · Provider fees {fees}"
        rows.append((f"{label} · {route}", detail))
        rows.extend(_live_token_detail_rows(f"{label} · {route}", usage.token_details, total))
    if covered < calls:
        rows.append((f"{label} · serving route coverage", f"{covered:,}/{calls:,} calls"))
    return rows


def _live_cost(cost: float, priced: int, calls: int, *, cache_adjusted=True) -> str:
    if not priced or not math.isfinite(cost) or cost < 0:
        return "Unavailable"
    detail = "cache included where known" if cache_adjusted else "before cache adjustments"
    return f"${_money(cost)} USD · {priced:,}/{calls:,} priced · {detail}"


def _attribution(session) -> Rows:
    from wairu.sessions.correlation import cost_summary_by_correlation

    identifiers = getattr(session, "_turn_correlation_ids", None)
    if isinstance(identifiers, dict) and identifiers:
        turn = max(identifiers)
        if stats := cost_summary_by_correlation().get(identifiers[turn]):
            return [(f"Turn {turn} — attributed", f"{_tokens(stats.get('call_count'))} calls · {_tokens(stats.get('total_tokens'))} tokens")]
    return []


async def _last_context(client, saved_id: str | None, workspace: str, parent: str | None) -> str:
    details = await read_live_context(client, saved_id)
    window = _nonnegative_int(getattr(details, "max_context_length", None))
    messages = _nonnegative_int(getattr(details, "final_token_count", None))
    schema = _nonnegative_int(getattr(details, "tool_schema_tokens", None))
    if window and messages is not None:
        used = messages + (schema or 0)
        provider = getattr(details, "configured_instance", None) or getattr(details, "provider", None)
        route = _route(provider, getattr(details, "model", None))
        return f"{used:,}/{window:,} tokens ({used / window:.0%}) · local estimate · {route}"
    if saved := await read_saved_context(workspace, parent, saved_id):
        return _saved_context_summary(saved[0])
    return "Unavailable in this process"


def _saved_context_summary(values):
    window = values["max_context_length"]
    used = values["final_token_count"] + values["tool_schema_tokens"]
    route = _route(values.get("configured_instance") or values["provider"], values["model"])
    return f"{used:,}/{window:,} tokens ({used / window:.0%}) · recorded estimate · {route}"


def _awaiting_recorded_opening(session, activity):
    return (_recorded_terminal(session) and activity is not None and activity.current_turn_meter is not None
            and not activity.recorded_turn_id)


async def _status_context(session, client, saved_id, workspace, parent, activity):
    if _awaiting_recorded_opening(session, activity):
        return "Waiting for this turn's first recorded request"
    return await _last_context(client, saved_id, workspace, parent)


async def _recorded_status(session, workspace, parent, activity):
    from wairu.sessions.journal import default_journal

    turn_id = activity.recorded_turn_id if activity else None
    if not parent or (not turn_id and not _recorded_terminal(session)) or _awaiting_recorded_opening(session, activity):
        return None
    try:
        return await asyncio.to_thread(_read_recorded_status, default_journal(), workspace, parent, turn_id)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        raise ValueError("Could not verify the recorded status of this turn") from exc


def _read_recorded_status(journal, workspace, parent, turn_id):
    from wairu.sessions.conversation_index import INTERACTIVE_DARWIN_RECORDING, conversation_turn
    from wairu.sessions.journal import UninitializedJournal

    try:
        with journal.transaction() as db:
            db.execute("BEGIN")
            row = conversation_turn(db, workspace, parent, turn_id, include_darwin=True, prefer_pending=True)
            if row is not None:
                if row["category"] == INTERACTIVE_DARWIN_RECORDING:
                    return _darwin_recorded_status(db, journal, workspace, parent, row["id"])
                return _lite_recorded_status(db, journal, workspace, parent, row["id"])
    except (FileNotFoundError, UninitializedJournal):
        return None
    return None


def _darwin_recorded_status(db, journal, workspace, parent, turn_id):
    from wairu.sessions.darwin_recording import load_darwin_turn_in
    from wairu.sessions.fly_checkpoint import FlyDarwinRoute
    from wairu.sessions.recorded_provider import format_native_input

    turn = load_darwin_turn_in(db, journal, workspace, turn_id, parent=parent)
    route = FlyDarwinRoute.from_extra(turn.opening)
    state = "pending" if turn.pending else ("archived" if turn.abandoned else "settled")
    attempts = turn.attempts
    attempt = ("Last recorded Darwin attempt", _format_darwin_observation(attempts[next(reversed(attempts))])) if attempts else None
    wire = None
    context = "No prepared context measurement was saved for this turn"
    if sample := turn.last_native_input():
        totals = turn.native_input_summary()
        measured, recorded = totals["measured_attempts"], totals["recorded_attempts"]
        context = f"Darwin · {measured:,}/{recorded:,} attempts measured"
        serving = _route(sample.get("configured_instance") or sample.get("provider"), sample.get("model"))
        wire = f"{serving} · request #{sample['attempt']} · {format_native_input(sample['estimate'])}"
    return _RecordedStatus(turn_id, "Darwin", state, _route(route.provider, route.model), context,
                           wire, attempt, turn.unconfirmed_provider_attempt)


def _lite_recorded_status(db, journal, workspace, parent, turn_id):
    from wairu.sessions.coding_receipts import CodingReceipts
    from wairu.sessions.context_observation import read_saved_context_in
    from wairu.sessions.recorded_provider import (
        format_native_input,
        format_route_outcome,
        provider_outcomes_for_turn_in,
    )
    from wairu.sessions.turn_recovery import recorded_route_row, recorded_turn_route

    turn = CodingReceipts(journal, workspace, turn_id, parent=parent)
    turn.load_in(db)
    state = "archived" if turn.archived else ("settled" if turn.closed else "pending")
    admitted = recorded_turn_route(turn)
    route = recorded_route_row(admitted)[1] if "provider" in admitted or "pool" in admitted else "Unavailable"
    saved = read_saved_context_in(db, workspace, parent, turn.opened["llmcore_session_id"], turn_id=turn_id)
    context = _saved_context_summary(saved[0]) if saved else "No prepared context measurement was saved for this turn"
    outcomes = provider_outcomes_for_turn_in(db, turn_id)
    observed = [(number, observation) for number in sorted(outcomes, reverse=True)
                for observation in reversed(outcomes[number]["routes"])]
    attempt = ("Last recorded provider attempt", format_route_outcome(observed[0][1])) if observed else None
    measured = next(((request, row) for request, row in observed if row.get("native_input")), None)
    wire = None
    if measured is not None:
        request, row = measured
        wire = f"{_route(row['instance'], row['model'])} · request #{request} · {format_native_input(row['native_input'])}"
    return _RecordedStatus(turn_id, "Lite", state, route, context, wire, attempt)
