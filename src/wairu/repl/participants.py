"""Operator commands for invited conversation personas."""

from __future__ import annotations

import asyncio
import re
import shlex
from functools import partial
from pathlib import Path
from uuid import uuid4

from wairu.config import load_default_config
from wairu.sessions.coordination_roles import (
    ROLE_REFERENCE,
    bind_coordination_role,
    catalog_personas,
    persona_catalog,
    persona_receipt,
)
from wairu.sessions.council import Seat, prepare_managed_council
from wairu.sessions.journal import default_journal
from wairu.sessions.participant_discussion import (
    freeze_discussion_evidence,
    inspect_discussion,
    open_discussion,
    run_discussion,
    skip_discussion_slot,
    stop_discussion,
)
from wairu.sessions.participant_engine import participant_engine
from wairu.sessions.participant_guidance import (
    live_participant_guidance,
    prepare_participant_guidance,
)
from wairu.sessions.participant_inbox import enqueue_participant_input, live_target
from wairu.sessions.participants import ADVICE, ConversationParticipants, check_participant_persona, participant_alias
from wairu.sessions.spending import BudgetLedger, require_guarded_chat

_HELP = (
    "/participants list | personas | history [@NAME]\n"
    "/participants invite NAME persona:ID[@SHA256] --route INSTANCE:MODEL --budget ID [--engine lite|darwin] [--memory SPACE_ID]\n"
    "Add --share-lesson LESSON_ID@REV for each reviewed lesson to share with this conversation.\n"
    "/participants ask @NAME [--deliver] [--reply-to REPLY_ID] [--cite-dialogue TURN@SEQ[:FIRST-LAST] ...] QUESTION\n"
    "/participants recover REQUEST_ID [--continue]\n"
    "/participants suspend @NAME | resume @NAME | leave @NAME\n"
    "/participants review @NAME [--veto]\n"
    "/participants use [--edit PATH ...] [--with-sources] REPLY_ID[,REPLY_ID...] QUESTION\n"
    "/participants use [--edit PATH ...] [--consult @NAME ...] --live [--with-sources] QUESTION\n"
    "/participants deliver REPLY_ID[,REPLY_ID...]\n"
    "/participants discuss [--deliver] @NAME,@NAME ROUNDS [--cite PATH:FIRST-LAST] [--source-ref REF] QUESTION\n"
    "/participants discussions | discussion ID | resume-discussion ID | stop-discussion ID\n"
    "/participants skip-discussion-slot ID REQUEST_ID\n"
    "/participants memory help"
)
_DISCUSSION_COMMANDS = {"discuss", "discussion", "discussions", "resume-discussion", "skip-discussion-slot", "stop-discussion"}
_MEMORY_HELP = (
    "/participants memory create persona:ID\n"
    "/participants memory list SPACE_ID\n"
    "/participants memory preview @NAME QUESTION\n"
    "/participants memory teach SPACE_ID [--op ID] TEXT\n"
    "/participants memory propose SPACE_ID REPLY_ID [--lines FIRST:LAST] [--op ID]\n"
    "/participants memory propose-git SPACE_ID PATH --commit COMMIT --lines FIRST:LAST [--op ID]\n"
    "/participants memory extract-git SPACE_ID @NAME PATH --commit COMMIT --lines FIRST:LAST [--op ID]\n"
    "/participants memory approve SPACE_ID LESSON_ID@REV [--op ID]\n"
    "/participants memory decline SPACE_ID LESSON_ID@REV [--op ID]\n"
    "/participants memory correct SPACE_ID LESSON_ID@REV [--op ID] TEXT\n"
    "/participants memory withdraw SPACE_ID LESSON_ID@REV [--op ID]\n"
    "/participants memory erase SPACE_ID LESSON_ID@REV [--op ID] [--include-derived]"
)
_LESSON = re.compile(r"([a-f0-9]{32})@([1-9][0-9]{0,8})")
_MEMORY_ID = re.compile(r"[a-f0-9]{32}")
_REPLY_LINES = re.compile(r"([1-9][0-9]{0,8}):([1-9][0-9]{0,8})")


def _conversation(session):
    return ConversationParticipants(default_journal(), str(Path.cwd().resolve()), session.session_id)


def _limits(session):
    defaults = load_default_config()["wairu"]["coordination"]["participants"]
    overrides = session._wairu_config_section("coordination").get("participants", {})
    if not isinstance(overrides, dict) or set(overrides) - set(defaults):
        raise ValueError("Use the supported settings in [wairu.coordination.participants].")
    limits = {**defaults, **overrides}
    if any(type(value) is not type(defaults[key]) or (type(value) is int and value < 1)
           for key, value in limits.items()):
        raise ValueError("Participant settings have invalid types or limits.")
    if limits["darwin_planning_mode"] not in {"always", "first", "complex_only", "on_failure"}:
        raise ValueError("Set darwin_planning_mode to always, first, complex_only, or on_failure.")
    return limits


def _runtime(session):
    return session._require_grimoire_runtime()


def _client(session):
    client = session._llmcore
    if client is None:
        raise ValueError("Select a working model before inviting or addressing a participant.")
    require_guarded_chat(client)
    return client


async def _invite(session, participants, arguments):
    usage = ("Use /participants invite NAME persona:ID --route INSTANCE:MODEL --budget ID "
             "[--engine lite|darwin] [--memory SPACE_ID [--share-lesson LESSON_ID@REV ...]]")
    try:
        alias, selector, route_flag, route, budget_flag, budget, *options = shlex.split(arguments)
    except ValueError:
        raise ValueError(usage) from None
    flags = options[::2]
    if (len(options) % 2 or flags.count("--memory") > 1 or flags.count("--engine") > 1
            or set(flags) - {"--memory", "--engine", "--share-lesson"}
            or (route_flag, budget_flag) != ("--route", "--budget")
            or not selector.startswith("persona:") or not ROLE_REFERENCE.fullmatch(selector)):
        raise ValueError(usage)
    selections, shared_lessons = {}, []
    for flag, value in zip(flags, options[1::2], strict=True):
        if flag == "--share-lesson":
            if not (match := _LESSON.fullmatch(value)) or "--memory" not in flags:
                raise ValueError("Use --memory SPACE_ID and --share-lesson LESSON_ID@REV for each lesson you reviewed.")
            shared_lessons.append((match[1], int(match[2])))
        else:
            selections[flag] = value
    alias = participant_alias(alias)
    client = _client(session)
    limits = _limits(session)
    engine = selections.get("--engine", limits["engine"])
    runtime = _runtime(session)
    bound = await asyncio.to_thread(bind_coordination_role, runtime, runtime.grimoire, selector, "conversation")
    role = bound.descriptor
    if (role.output != ADVICE or role.effects or role.required_runes or role.suggested_runes
            or role.output_contract_sha256 is not None or role.rune_export_sha256 is not None):
        raise ValueError(f"Conversation advice requires {ADVICE} and a role with no tools or effects.")
    seat = Seat.from_spec(f"{alias}={route}")
    if seat.pool_name:
        raise ValueError("Choose a direct model route for this participant.")
    ledger = BudgetLedger(participants.journal, participants.workspace)
    balance = await asyncio.to_thread(ledger.status, budget)
    limits["output_tokens"] = min(limits["output_tokens"], balance["output_token_limit"])
    seats, _, _ = await prepare_managed_council(
        client, [seat], None, balance["output_token_limit"], requested_limit=limits["output_tokens"],
    )
    (seat,) = seats
    descriptor = await asyncio.to_thread(
        participant_engine, client, engine, replayable=engine == "darwin" and bool(seat.openrouter_quote),
        reflect_initial_context=session._wairu_config_section("darwin").get("reflect_initial_context"),
    )
    seat = await asyncio.to_thread(seat.pin, client, limits["output_tokens"], bind_destinations=True)
    system = runtime.render_system("wairu/participants/advice") + "\n\n" + bound.instructions
    persona = persona_receipt(bound)["persona"]
    space = selections.get("--memory")
    member = await asyncio.to_thread(
        participants.invite, alias, persona, seat, budget, system, limits,
        memory_space=space, shared_lessons=shared_lessons, engine=engine, engine_descriptor=descriptor,
    )
    if shared_lessons:
        allowance = f"Read-only conversation advice · {len(shared_lessons)} shared lessons"
    else:
        allowance = f"Private owner advice · memory space {space}" if space else "Read-only conversation advice"
    route_label = f"{seat.target} · managed OpenRouter" if seat.openrouter_quote else seat.target
    return (f"Invited @{alias} · {persona['name']} · persona revision {persona['revision']}\n"
            f"Model {route_label} · {engine.capitalize()} · budget {budget} · up to {limits['output_tokens']} tokens per model request\n"
            f"{allowance}. Ask @{member['alias']} QUESTION.")


def _reply_text(result):
    label = f"@{result['alias']} · {result['persona']['name']} · persona revision {result['persona']['revision']}"
    if "engine" in result:
        label += f" · {result['engine'].capitalize()}"
    if result["audience"] == "owner":
        label += " · private"
    if result["status"] != "returned":
        detail = f"{label} · {result['status'].replace('_', ' ')} · {result['request_id']}"
        if result.get("recoverable"):
            detail += f"\nUse /participants recover {result['request_id']} to check the original reply."
        if result["status"] == "phase_ready":
            detail += f"\nUse /participants recover {result['request_id']} --continue to run the next phase."
        if result["status"] == "provider_unavailable" and result.get("recoverable"):
            detail += "\nUse /provider or /auth to restore the participant's original route before continuing."
        if result["status"] in {"engine_changed", "replay_changed"} and result.get("recoverable"):
            detail += "\nRestore the original Darwin configuration before recovering this reply."
        return detail
    suffix = "\n[Reply clipped at the admitted limit]" if result["truncated"] else ""
    if (amount := result.get("charged_nusd")) is not None:
        dollars, nanos = divmod(amount, 1_000_000_000)
        suffix += f"\nManaged OpenRouter charge · USD {dollars}.{nanos:09d}"
    if phases := result.get("managed_phase_charges"):
        suffix += "\nSettled phases · " + " · ".join(row["phase"].removeprefix("cognitive.") for row in phases)
    if result.get("delivery_state") == "queued":
        suffix += "\nAdvice queued for the main assistant's next request."
    elif result.get("delivery_state") == "saved":
        suffix += "\nAdvice saved. " + result["delivery_detail"]
    if candidate := result.get("lesson_proposal"):
        suffix += f"\nCreated proposal {candidate['id']}@{candidate['revision']} · review in /participants memory list."
    if lessons := result.get("memory_admitted"):
        label = "Shared lessons" if result["audience"] == "conversation" else "Recalled lessons"
        suffix += f"\n{label} · " + ", ".join(f"{item['id']}@{item['revision']}" for item in lessons)
    if sources := result.get("dialogue_sources"):
        suffix += "\nRecorded dialogue · " + ", ".join(source["address"] for source in sources)
    relation = f" · reply to {result['reply_to']}" if "reply_to" in result else ""
    if "assistant_call" in result:
        relation += " · asked by assistant"
    if review := result.get("patch_review"):
        relation += f" · patch review {review['approval_id'][:12]}"
    if "discussion_round" in result:
        relation += f" · discussion round {result['discussion_round']}"
    return f"{label}\nReply {result['request_id']}{relation}\n{result['text']}{suffix}"


async def participant_main_turn(session, arguments):
    from wairu.repl.command_input import split_path_argument

    edit_paths, invitees = [], []
    while (fields := arguments.split(maxsplit=1)) and fields[0] in {"--edit", "--consult"}:
        value, arguments = split_path_argument(fields[1] if len(fields) == 2 else "")
        if not value or value.startswith("--"):
            raise ValueError(f"Supply a value after {fields[0]}.")
        if fields[0] == "--edit":
            edit_paths.append(value)
        else:
            invitees.append(participant_alias(value))
    fields = arguments.split(maxsplit=1)
    with_sources = fields[:1] == ["--with-sources"]
    if with_sources and len(fields) == 2:
        fields = fields[1].split(maxsplit=1)
    if len(fields) == 2 and fields[0] == "--live" and not with_sources:
        option = fields[1].split(maxsplit=1)
        if option[0] == "--with-sources":
            with_sources = True
            fields[1] = option[1] if len(option) == 2 else ""
    if len(fields) != 2 or not fields[1] or fields[1].startswith(("/", "!")):
        raise ValueError("Use /participants use [--edit PATH ...] [--with-sources] REPLY_IDS|--live QUESTION.")
    limits = _limits(session)
    allowance = {"max_replies": limits["guidance_max_replies"], "max_bytes": limits["guidance_max_bytes"]}
    conversation = _conversation(session)
    options = {**allowance, "with_sources": with_sources, "edit_paths": edit_paths}
    if fields[0] == "--live":
        guidance = await asyncio.to_thread(live_participant_guidance, workspace=conversation.workspace, **options)
    else:
        guidance = await asyncio.to_thread(prepare_participant_guidance, conversation, fields[0].split(","), **options)
    if invitees:
        from wairu.sessions.participant_consult import prepare_consult_scope

        guidance["consult"] = await asyncio.to_thread(prepare_consult_scope, conversation, invitees, limits)
    return await session._chat(fields[1], participant_guidance=guidance)


def live_participant_command(text):
    fields = text.split()
    if fields[0:2] == ["/participants", "deliver"] or (fields[0:2] == ["/participants", "ask"]
                                                        and fields[3:4] == ["--deliver"]):
        return text.split(maxsplit=1)[1]
    if len(fields) >= 2 and fields[0] == "/participants" and (fields[1] in {"leave", "review", "suspend", "resume"}
                                                             or fields[1] in _DISCUSSION_COMMANDS):
        return text.split(maxsplit=1)[1]
    if text.startswith("@") and fields[1:2] == ["--deliver"]:
        return "ask " + text
    return None


async def _memory_command(session, participants, arguments):
    from wairu.sessions.participant_memory import (
        create_participant_memory,
        owner_participant_memory,
        preview_participant_memory,
        propose_participant_git_lesson,
        propose_participant_lesson,
    )
    from wairu.sessions.session_redaction import redact_known_secrets

    verb, scope, detail = (*arguments.split(maxsplit=2), "", "", "")[:3]
    if verb in {"", "help", "--help"}:
        return _MEMORY_HELP
    journal, workspace = participants.journal, participants.workspace
    if verb == "preview":
        if not scope or not detail:
            raise ValueError("Use /participants memory preview @NAME QUESTION.")
        detail_limit = _limits(session)["history_entries"]

        def preview():
            with journal.transaction() as db:
                db.execute("BEGIN")
                return preview_participant_memory(db, participants, scope, detail, detail_limit=detail_limit)

        member, report = await asyncio.to_thread(preview)
        return _memory_preview_text(member, report)
    if verb == "create" and scope.startswith("persona:") and ROLE_REFERENCE.fullmatch(scope) and not detail:
        from grimoire.exceptions import GrimoireError

        def create():
            catalog = persona_catalog(_runtime(session))
            identity, _, digest = scope.removeprefix("persona:").partition("@")
            try:
                persona = catalog.get_persona(identity)
            except GrimoireError as exc:
                raise ValueError(str(exc)) from exc
            if persona.retired or (digest and digest != persona.sha256):
                raise ValueError("Choose a current persona revision to create its memory space.")
            with journal.transaction(write=True) as db:
                space = create_participant_memory(db, workspace, {"id": persona.persona_id, "origin": catalog.origin})
            return f"Created memory space {space} for {persona.draft.display_name} in this workspace."

        return await asyncio.to_thread(create)
    if (verb not in {"teach", "list", "correct", "withdraw", "erase", "propose", "propose-git", "extract-git",
                     "approve", "decline"}
            or not _MEMORY_ID.fullmatch(scope)):
        raise ValueError(_MEMORY_HELP)
    if verb == "list" and not detail:
        def list_lessons():
            with journal.transaction() as db:
                db.execute("BEGIN")
                return owner_participant_memory(db, workspace, scope).current()

        rows = await asyncio.to_thread(list_lessons)
        return "\n".join(_memory_lesson_line(row) for row in rows) or "No lessons in this space yet."
    if verb == "list":
        raise ValueError(_MEMORY_HELP)
    if verb == "extract-git":
        return await _extract_git_lesson(session, participants, scope, detail)
    if verb == "propose-git":
        from wairu.sessions.council_sources import read_committed_passage, scan_evidence_in_thread

        path, options, operation, lines = _memory_proposal_options(detail, git=True)
        commit, maximum = options["--commit"], _limits(session)["memory_lesson_max_bytes"]

        def check_space():
            with journal.transaction() as db:
                owner_participant_memory(db, workspace, scope)

        await asyncio.to_thread(check_space)
        passage = await scan_evidence_in_thread(read_committed_passage, commit, path, lines,
                                                config_path=session.config_path)

        def propose_git():
            with journal.transaction(write=True) as db:
                return propose_participant_git_lesson(
                    db, participants, scope, passage, operation=operation, commit=commit,
                    lines=lines, max_bytes=maximum,
                )

        row = await asyncio.to_thread(propose_git)
        return f"{_memory_lesson_line(row)}\nOperation {operation}"
    if verb == "propose":
        reply, _, operation, lines = _memory_proposal_options(detail)
        maximum = _limits(session)["memory_lesson_max_bytes"]

        def propose():
            with journal.transaction(write=True) as db:
                return propose_participant_lesson(db, participants, scope, reply, operation=operation, lines=lines,
                                                  max_bytes=maximum)

        row = await asyncio.to_thread(propose)
        return f"{_memory_lesson_line(row)}\nOperation {operation}"
    lesson, revision = None, None
    if verb in {"correct", "withdraw", "erase", "approve", "decline"}:
        key, detail = (*detail.split(maxsplit=1), "", "")[:2]
        match = _LESSON.fullmatch(key)
        if not match:
            raise ValueError("Supply LESSON_ID@REV from /participants memory list.")
        lesson, revision = match[1], int(match[2])
    operation = uuid4().hex
    if detail.split(maxsplit=1)[:1] == ["--op"]:
        _, operation, detail = (*detail.split(maxsplit=2), "", "", "")[:3]
        if not _MEMORY_ID.fullmatch(operation):
            raise ValueError("Supply a 32-digit lowercase hexadecimal operation ID.")
    if verb == "erase":
        if detail not in {"", "--include-derived"}:
            raise ValueError("Use /participants memory erase SPACE_ID LESSON_ID@REV [--op ID] [--include-derived].")
        detail_limit = _limits(session)["history_entries"]

        def erase():
            with journal.transaction(write=True) as db:
                memory = owner_participant_memory(db, workspace, scope)
                erase_lesson = getattr(memory, "erase", None)
                if not callable(erase_lesson):
                    raise ValueError("Install a Semantiscan build with persona lesson erasure.")
                return erase_lesson(
                    operation=operation, lesson=lesson, expected_revision=revision,
                    include_derived=detail == "--include-derived",
                )

        receipt = await asyncio.to_thread(erase)
        return _memory_erasure_text(receipt, detail_limit=detail_limit)
    maximum = _limits(session)["memory_lesson_max_bytes"]
    if len(detail.encode()) > maximum or redact_known_secrets(detail) != detail:
        raise ValueError(f"Use at most {maximum} UTF-8 bytes of lesson text and remove credentials.")

    def change():
        with journal.transaction(write=True) as db:
            return owner_participant_memory(db, workspace, scope).change(
                verb, operation=operation, lesson=lesson, expected_revision=revision, text=detail,
            )

    changed = await asyncio.to_thread(change)
    return f"Lesson {changed.id}@{changed.revision} · {changed.state} · operation {operation}"


async def _extract_git_lesson(session, host, space, detail):
    from wairu.sessions.council_sources import read_committed_passage, scan_evidence_in_thread
    from wairu.sessions.participant_memory import owner_participant_memory, persona_git_source
    from wairu.sessions.participant_training import TRAINING_QUESTION, require_training_space, training_request_id

    target, arguments = (detail.split(maxsplit=1) + ["", ""])[:2]
    alias = participant_alias(target)
    path, options, operation, lines = _memory_proposal_options(arguments, git=True)
    commit = options["--commit"]
    key = training_request_id(host, space, operation)

    def current():
        with host.journal.transaction() as db:
            db.execute("BEGIN")
            owner_participant_memory(db, host.workspace, space)
            state = host._read(db)
            if saved := state.requests.get(key):
                source = saved.get("training", {}).get("source", {})
                if (saved["alias"], source.get("path"), source.get("commit"),
                    source.get("first_line"), source.get("last_line")) != (alias, path, commit, *lines):
                    raise ValueError("This operation ID belongs to a different training request.")
                return None, state.outcomes.get(key), bool(saved.get("budget_owner"))
            member = state.active(alias, host.clock())
            if member is None:
                raise ValueError(f"@{alias} has no active invitation.")
            require_training_space(db, host, member, space)
            return member, None, False

    member, outcome, managed = await asyncio.to_thread(current)
    if member is None:
        if outcome is None:
            hint = f"Use /participants recover {key}." if managed else "Inspect /participants history."
            return f"Extraction {operation} · request {key} has no confirmed reply. {hint}"
        return f"{_reply_text(outcome)}\nOperation {operation}"

    maximum = min(_limits(session)["memory_lesson_max_bytes"], member["limits"]["memory_lesson_max_bytes"])
    passage = await scan_evidence_in_thread(read_committed_passage, commit, path, lines,
                                            config_path=session.config_path)
    artifact = persona_git_source(passage, commit=commit, lines=lines, max_bytes=maximum)
    training = {
        "space": space, "operation": operation, "source": artifact.record(),
        "excerpt": passage.text, "lesson_bytes": maximum,
    }
    catalog = persona_catalog(_runtime(session))
    session._recorded_notice(f"Extracting a lesson with @{alias} · operation {operation}")
    outcome = await host.ask(_client(session), member, TRAINING_QUESTION, training=training,
                             check_persona=lambda: check_participant_persona(catalog, member))
    return f"{_reply_text(outcome)}\nOperation {operation}"


def _memory_lesson_line(row):
    line = f"{row.id}@{row.revision} · {row.state}"
    if source := getattr(row, "source", None):
        if getattr(source, "kind", None) == "git_excerpt":
            line += f" · Git {source.path}@{source.commit} lines {source.first_line}–{source.last_line}"
        else:
            line += f" · persona reply {source.reply_id} lines {source.first_line}–{source.last_line}"
            if getattr(source, "audience", "conversation") == "owner":
                line += f" · private · {len(source.lesson_pins)} source lessons"
            elif getattr(source, "lesson_pins", ()):
                line += f" · shared · {len(source.lesson_pins)} source lessons"
            if artifact := getattr(source, "artifact", None):
                line += f" · Git {artifact.path}@{artifact.commit} lines {artifact.first_line}–{artifact.last_line}"
    return line + (f" · {row.text}" if row.text else "")


def _memory_erasure_text(receipt, *, detail_limit):
    removed, retained = receipt["removed"], receipt["retained_derived"]
    revisions = sum(row["removed_revisions"] for row in removed)
    lines = [f"Erased lesson storage · {len(removed)} lessons · {revisions} revisions · operation {receipt['operation']}"]
    lines.extend(f"{row['id']}@{row['revision']} · erased" for row in removed[:detail_limit])
    if len(removed) > detail_limit:
        lines.append(f"{len(removed) - detail_limit} more erased lessons · see memory list")
    if retained:
        lines.append(f"Derived lessons retained · {len(retained)} · recall excluded")
        lines.extend(f"{row['id']}@{row['revision']} · retained" for row in retained[:detail_limit])
    lines.extend((
        "Persona vector index · unconfigured",
        "Prior prompts, session history and exports · original retention applies",
        "SQLite pages, backups and provider copies · unverified",
    ))
    return "\n".join(lines)


def _memory_preview_text(member, report):
    limits = member["limits"]
    lines = [f"Memory preview for @{member['alias']} · {len(report.selected)} selected · "
             f"{report.text_bytes:,}/{limits['memory_max_bytes']:,} text bytes · "
             f"lesson limit {limits['memory_top_k']}"]
    lines.extend(f"{lesson.id}@{lesson.revision} · selected" for lesson in report.selected)
    if report.omitted:
        counts = " · ".join(f"{count} {reason.replace('_', ' ')}" for reason, count in sorted(report.omitted.items()))
        lines.append(f"Omitted · {counts}")
        lines.extend(f"{row.id}@{row.revision} · {row.reason.replace('_', ' ')}" for row in report.omission_examples)
    return "\n".join(lines)


def _memory_proposal_options(detail, *, git=False):
    fields = shlex.split(detail) if git else detail.split()
    if not fields or len(fields) % 2 == 0 or (not git and not _MEMORY_ID.fullmatch(fields[0])):
        raise ValueError(_MEMORY_HELP)
    options = dict(zip(fields[1::2], fields[2::2], strict=True))
    required = {"--commit", "--lines"} if git else set()
    if (len(options) * 2 != len(fields) - 1 or not required <= options.keys()
            or options.keys() - (required | {"--lines", "--op"})):
        raise ValueError(_MEMORY_HELP)
    operation = options.get("--op") or uuid4().hex
    if not _MEMORY_ID.fullmatch(operation):
        raise ValueError("Supply a 32-digit lowercase hexadecimal operation ID.")
    lines = None
    if "--lines" in options:
        if not (match := _REPLY_LINES.fullmatch(options["--lines"])):
            raise ValueError("Supply a one-based line range as FIRST:LAST.")
        lines = int(match[1]), int(match[2])
    return fields[0], options, operation, lines


def _discussion_text(opening, report, *, include_replies=True):
    roster = ", ".join(f"@{slot['alias']}" for slot in opening["roster"])
    header = f"Discussion {opening['id']} · {roster}"
    status = report["status"].replace("_", " ")
    summary = (f"{status} · {len(report['replies'])}/{report['expected']} settled slots"
               f" · {opening['rounds']} rounds · {opening.get('max_parallel', 1)} speakers at a time")
    if evidence := opening.get("source_evidence"):
        addresses = ", ".join(row["address"] for row in evidence["passages"])
        header += f"\nSource {evidence['commit'][:12]} · {addresses}"
    replies = [_reply_text(reply) for reply in report["replies"]] if include_replies else []
    if include_replies and report["open_slots"]:
        label = "awaiting outcome" if report["status"] == "running" else "unconfirmed"
        for slot in report["open_slots"]:
            first = f"@{slot['alias']} · round {report['round']}"
            replies.append(f"{first} · {label} · {slot['request_id']}" if slot["status"] == "unconfirmed"
                           else f"{first} · unstarted")
    return "\n\n".join([header, *replies, summary]) if replies else f"{header}\n{summary}"


def _discussion_source_options(question):
    from wairu.repl.command_input import split_path_argument

    windows, ref = [], None
    while parts := question.split(maxsplit=1):
        option = parts[0]
        if option == "--":
            question = parts[1] if len(parts) == 2 else ""
            break
        if option not in {"--cite", "--source-ref"}:
            break
        if len(parts) == 1:
            raise ValueError(f"Give a value after {option}.")
        value, question = split_path_argument(parts[1])
        if not value or value.startswith("--"):
            raise ValueError(f"Give a value after {option}.")
        if option == "--cite":
            windows.append(value)
        elif ref is None:
            ref = value
        else:
            raise ValueError("Choose one --source-ref per discussion.")
    if ref is not None and not windows:
        raise ValueError("Choose source ranges with --cite when using --source-ref.")
    return windows, ref, question.strip()


async def _discussion_command(session, host, verb, rest):
    if verb == "discuss":
        delivered = rest.startswith("--deliver ")
        fields = (rest.partition(" ")[2] if delivered else rest).split(maxsplit=2)
        if len(fields) != 3 or not fields[1].isascii() or not fields[1].isdecimal():
            raise ValueError("Use /participants discuss @NAME,@NAME ROUNDS [--cite PATH:FIRST-LAST] QUESTION.")
        aliases = [participant_alias(value) for value in fields[0].split(",")]
        windows, ref, question = _discussion_source_options(fields[2])
        client = _client(session)
        catalog = persona_catalog(_runtime(session))
        target = await asyncio.to_thread(live_target, host.journal, host.workspace, host.conversation) if delivered else None
        limits = _limits(session)
        evidence = None
        if windows:
            from wairu.sessions.council_sources import scan_evidence_in_thread

            evidence = await scan_evidence_in_thread(freeze_discussion_evidence, windows, ref, config_path=session.config_path)
        opening = await asyncio.to_thread(open_discussion, host, aliases, int(fields[1]), question, limits,
                                          delivery_turn=target, source_evidence=evidence)
        session._recorded_notice(f"Discussion {opening['id']} opened for {opening['rounds']} rounds.")
    else:
        state = await asyncio.to_thread(host.snapshot)
        if verb == "discussions" and not rest:
            limit = _limits(session)["history_entries"]
            return "\n\n".join(
                _discussion_text(row, inspect_discussion(host, state, row), include_replies=False)
                for row in tuple(state.discussions.values())[-limit:]
            ) or "No participant discussions recorded."
        identifier = rest.strip()
        if verb == "skip-discussion-slot":
            fields = rest.split()
            if len(fields) != 2:
                raise ValueError("Use /participants skip-discussion-slot ID REQUEST_ID.")
            identifier, request_id = fields
        opening = state.discussions.get(identifier)
        if opening is None:
            raise ValueError("Choose a discussion from /participants discussions.")
        if verb == "discussion":
            return _discussion_text(opening, inspect_discussion(host, state, opening))
        if verb == "stop-discussion":
            return _discussion_text(opening, await asyncio.to_thread(stop_discussion, host, opening["id"]), include_replies=False)
        if verb == "skip-discussion-slot":
            outcome = await asyncio.to_thread(skip_discussion_slot, host, identifier, request_id)
            return (f"@{outcome['alias']} · round {outcome['discussion_round']} · skipped by owner · {request_id}\n"
                    f"Use /participants resume-discussion {identifier} to continue.")
        client = _client(session)
        catalog = persona_catalog(_runtime(session))
    report = await run_discussion(host, client, opening, lambda member: check_participant_persona(catalog, member))
    return _discussion_text(opening, report)


async def participants_command(session, arguments):
    verb, rest = (arguments.split(maxsplit=1) + ["", ""])[:2]
    if verb in {"help", "--help"}:
        return _HELP
    if verb == "use":
        await participant_main_turn(session, rest)
        return None
    participants = _conversation(session)
    if verb in _DISCUSSION_COMMANDS:
        return await _discussion_command(session, participants, verb, rest)
    if verb == "memory":
        return await _memory_command(session, participants, rest)
    if verb == "invite":
        return await _invite(session, participants, rest)
    if verb == "personas" and not rest:
        rows = await asyncio.to_thread(catalog_personas, _runtime(session))
        return "\n".join(
            f"{row.draft.display_name} · persona:{row.persona_id}@{row.sha256}"
            for row in rows if any(mode.purpose == "conversation" and mode.output == ADVICE for mode in row.draft.modes)
        ) or "No conversation personas found. Publish a Grimoire persona with a conversation mode."
    if verb == "leave":
        alias = participant_alias(rest.strip())
        await asyncio.to_thread(participants.leave, alias)
        return f"@{alias} left this conversation."
    if verb == "suspend":
        alias = participant_alias(rest.strip())
        await asyncio.to_thread(participants.suspend, alias)
        return f"Suspended @{alias}. Use /participants resume @{alias} to restore the invitation."
    if verb == "resume":
        alias = participant_alias(rest.strip())
        await asyncio.to_thread(participants.resume, alias)
        return f"Resumed @{alias} with the original limits."
    if verb == "review":
        from wairu.sessions.participant_review import prepare_patch_review, record_patch_veto, review_decision, review_request_id

        fields = rest.split()
        if not fields or fields[1:] not in ([], ["--veto"]):
            raise ValueError("Use /participants review @NAME [--veto] while a scoped patch awaits approval.")
        alias = participant_alias(fields[0])
        member, review, question = await asyncio.to_thread(prepare_patch_review, participants, alias, len(fields) == 2)
        key = review_request_id(review, member["membership_id"])
        state = await asyncio.to_thread(participants.snapshot)
        catalog = persona_catalog(_runtime(session))

        def check_persona():
            check_participant_persona(catalog, member)

        reply = state.outcomes.get(key)
        if reply is None:
            if key in state.requests:
                return f"@{alias} · patch review {key} has no confirmed reply. Inspect /participants history."
            client = _client(session)
            reply = await participants.ask(client, member, question, patch_review=review,
                                           check_persona=check_persona)
        decision, reason = review_decision(reply)
        if decision == "veto" and review["veto"]:
            await asyncio.to_thread(record_patch_veto, participants, member, review, key, check_persona=check_persona)
            return f"@{alias} vetoed the patch · {reason}"
        return f"@{alias} · patch review · {reason}\nThe patch awaits the owner's decision."
    if verb == "deliver":
        def deliver():
            journal, workspace, conversation = participants.journal, participants.workspace, participants.conversation
            target = live_target(journal, workspace, conversation)
            with journal.transaction(write=True) as db:
                return enqueue_participant_input(db, participants, target, rest.split(","))

        count = await asyncio.to_thread(deliver)
        return f"Queued {count} participant replies." if count else "Those replies are already queued or delivered."
    if verb == "recover":
        fields = rest.split()
        if not fields or not _MEMORY_ID.fullmatch(fields[0]) or fields[1:] not in ([], ["--continue"]):
            raise ValueError("Use /participants recover REQUEST_ID [--continue] from /participants history.")
        runtime = _runtime(session)
        catalog = persona_catalog(runtime)
        open_local_client = None
        if session._llmcore is None:
            from llmcore.api import LLMCore

            from wairu.sessions.coding_archive import session_store_client

            if (getattr(LLMCore, "supports_optional_default_provider", False) is True
                    and getattr(LLMCore, "supports_scoped_provider_startup", False) is True):
                open_local_client = partial(session_store_client, session.config_path, grimoire_runtime=runtime)
        reply = await participants.recover_managed(
            session._llmcore, fields[0], allow_new=len(fields) == 2,
            check_persona=lambda member: check_participant_persona(catalog, member),
            open_local_client=open_local_client,
        )
        return _reply_text(reply)

    state = await asyncio.to_thread(participants.snapshot)
    if verb in {"", "list"} and not rest:
        now = participants.clock()
        return "\n".join(
            f"@{alias} · {member['persona']['name']} · revision {member['persona']['revision']} "
            f"· {member.get('engine', 'lite').capitalize()} · {member['limits']['calls'] - state.calls[member['membership_id']]} calls left"
            + (f" · private memory {member['memory_space']}" if "memory_space" in member else "")
            + (f" · {len(member['shared_memory']['pins'])} shared lessons" if "shared_memory" in member else "")
            + (" · suspended" if member["membership_id"] in state.suspended else "")
            for alias in sorted(state.members) if (member := state.admitted(alias, now))
        ) or "No invited participants. Use /participants personas to list available personas."
    if verb == "history":
        alias = participant_alias(rest.strip()) if rest.strip() else None
        limit = _limits(session)["history_entries"]
        rows = [
            _reply_text(state.outcomes[key]) if key in state.outcomes else (
                f"@{call['alias']} · unsettled · {key}"
                + (f" · /participants recover {key}" if call.get("budget_owner") else "")
            )
            for key, call in state.requests.items() if alias is None or call["alias"] == alias
        ]
        return "\n\n".join(rows[-limit:]) or "No participant replies recorded."
    if verb == "ask":
        target, question = (rest.split(maxsplit=1) + ["", ""])[:2]
        delivery = question.split(maxsplit=1)
        deliver = delivery[:1] == ["--deliver"]
        if deliver:
            if len(delivery) != 2:
                raise ValueError("Supply a question after --deliver.")
            question = delivery[1]
        reply_to, dialogue = None, []
        while fields := question.split(maxsplit=1):
            flag = fields[0]
            if flag not in {"--reply-to", "--cite-dialogue"}:
                break
            value = fields[1].split(maxsplit=1) if len(fields) == 2 else []
            if len(value) != 2 or value[0].startswith("--") or (flag == "--reply-to" and reply_to is not None):
                raise ValueError(f"Supply a recorded receipt and a question after {flag}.")
            receipt, question = value
            if flag == "--cite-dialogue":
                dialogue.append(receipt)
            else:
                reply_to = receipt
        if question.split(maxsplit=1)[:1] == ["--deliver"]:
            raise ValueError("Use --deliver before the other options.")
        delivery_turn = (await asyncio.to_thread(
            live_target, participants.journal, participants.workspace, participants.conversation,
        )) if deliver else None
        alias = participant_alias(target)
        member = state.active(alias, participants.clock())
        if member is None:
            raise ValueError(f"@{alias} has no active invitation.")
        runtime = _runtime(session)
        catalog = persona_catalog(runtime)

        return _reply_text(await participants.ask(
            _client(session), member, question, check_persona=lambda: check_participant_persona(catalog, member),
            reply_to=reply_to, delivery_turn=delivery_turn, dialogue=dialogue,
        ))
    raise ValueError(_HELP)


async def participant_mention(session, text):
    """Translate only a known owner-addressed mention at the interactive input boundary."""
    if not text.startswith("@"):
        return None
    fields = text.split(maxsplit=1)
    if len(fields) != 2:
        return None
    target, question = fields
    try:
        alias = participant_alias(target)
    except ValueError:
        return None
    snapshot = await asyncio.to_thread(_conversation(session).snapshot)
    if alias in snapshot.members:
        return f"/participants ask @{alias} {question}"
    return None
