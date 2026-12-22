"""Read-only inspection of the inputs Wairu prepares for a Darwin draft."""

import asyncio
from pathlib import Path

from llmcore.exceptions import LLMCoreError
from llmcore.tokens import EstimateCounter

from wairu.repl.context_view import _safe_excerpt
from wairu.sessions.darwin_attempts import phase_input_limit
from wairu.sessions.darwin_dialogue import (
    DialogueRecall,
    bind_dialogue,
    capture_dialogue,
    dialogue_limits,
)
from wairu.sessions.fly_checkpoint import FlyDarwinRoute
from wairu.sessions.journal import default_journal
from wairu.sessions.reference_dirs import read_reference_dirs
from wairu.sessions.saved_commands import approval_evidence_allowed


async def preview_darwin_context(session, draft, *, routes, show_text, compact, automatic):
    if session._llmcore is None or not session.darwin_recording_enabled:
        raise ValueError("Darwin draft context requires an available model and recorded Darwin turns.")
    if (archive := await session._find_archive_binding()) and archive["destination_session"] != session.llmcore_session_id:
        raise ValueError("Reopen this session to inspect context on its archived continuation")
    workspace = await asyncio.to_thread(lambda: Path.cwd().resolve())
    guidance = None
    if session._scoped_instructions():
        from wairu.workspace_instructions import capture_workspace_instructions

        guidance = (await asyncio.to_thread(capture_workspace_instructions, workspace))["text"] or None
    opening = session._darwin_initial_context(guidance)
    context = opening
    config = session._wairu_config_section("darwin")
    turns, byte_limit = dialogue_limits(config)
    dialogue = await asyncio.to_thread(
        capture_dialogue, default_journal(), str(workspace), session.session_id, session.llmcore_session_id,
        session._llmcore, turns=turns, byte_limit=byte_limit, query=draft, recall=DialogueRecall.from_config(config),
    )
    dialogue_text = dialogue["text"] if dialogue is not None else ""
    if dialogue is not None:
        context, dialogue = bind_dialogue(context, dialogue)
    response_instruction = ""
    if schema := session.response_schema:
        from wairu.sessions.darwin_response import DarwinResponse

        native = session._wairu_config_section("protocol").get("interactive_native_response_repair", False)
        if type(native) is not bool:
            raise ValueError("[wairu.protocol].interactive_native_response_repair must be a boolean.")
        response = DarwinResponse.render(schema, session._require_grimoire_runtime(), native=native)
        response_instruction = response.instruction
        context = "\n\n".join(filter(None, (context, response_instruction)))

    pool = session.recorded_pool_name if not routes else None
    images = session.staged_images
    if not routes and not pool:
        choice = session._maybe_route(draft, announce=False, require_vision=bool(images))
        routes = ((choice.provider, choice.model) if choice else (session.provider, session.model),)
    measure = EstimateCounter().count("\n\n".join(filter(None, (draft, context))))
    route_rows = ([f"Pool {pool} · serving route resolved at admission"] if pool else
                  await asyncio.to_thread(_route_windows, session._llmcore, routes, images=bool(images)))
    if compact:
        return f"Darwin · {measure:,} estimated opening text tokens · {route_rows[0]}"

    header = "Auto preview · recorded Darwin" if automatic else "Draft context · recorded Darwin"
    rows = [header, *route_rows,
            f"Opening text · {measure:,} tokens by character estimate · {len(draft.encode('utf-8')):,} draft bytes"
            f" · {len(context.encode('utf-8')):,} context bytes"]
    if dialogue and dialogue["sources"]:
        exchanges = len(dialogue["sources"])
        rows.append(f"Prior dialogue · {exchanges:,} {'exchange' if exchanges == 1 else 'exchanges'} · {dialogue['bytes']:,} bytes")
    if dialogue and dialogue["omitted_sensitive_pairs"]:
        rows.append(f"Prior dialogue withheld by evidence policy · {dialogue['omitted_sensitive_pairs']:,} exchanges")
    if images:
        rows.append(f"Staged images · {len(images):,} · image tokens are measured by the provider")
    roots = await asyncio.to_thread(read_reference_dirs, default_journal(), str(workspace), session.session_id)
    if roots:
        rows.append(f"Reference directories · {len(roots)} · available to Lite turns")
    if limit := phase_input_limit(config):
        rows.append(f"Configured input cap · {limit:,} tokens per phase")
    if session.required_check:
        rows.append("The required check adds verification guidance at admission.")
    rows.append("Darwin assembles phase prompts, retrieval and tool schemas at send time.")
    if show_text:
        for label, value in (("Draft", draft), ("Workspace and persona", opening),
                             ("Bound dialogue", dialogue_text), ("Response instructions", response_instruction)):
            if value:
                excerpt = (_safe_excerpt(value, 720) if approval_evidence_allowed(session._llmcore, value)
                           else "[Withheld by evidence policy]")
                rows.extend((label, excerpt))
    return "\n".join(rows)


def _route_windows(client, routes, *, images):
    from wairu.sessions.handoff_images import require_vision_model

    rows = []
    for instance, model in routes:
        try:
            if images:
                model = require_vision_model(client, instance, model)
            route = FlyDarwinRoute.from_client(client, instance, model)
            card = client.get_chat_model_card(client.get_provider(route.provider), route.model)
        except (LLMCoreError, ValueError) as exc:
            rows.append(f"{instance or 'default'}:{model or 'default'} · {exc}")
            continue
        window = f"model card window {card.get_context_length():,} tokens" if card else "local model window unavailable"
        rows.append(f"{route.provider}:{route.model} · {window}")
    return rows
