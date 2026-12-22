"""Render the opening Lite request without starting the turn."""

import asyncio
import json
import logging
from collections import Counter
from pathlib import Path

from wairu.repl.context_view import (
    MANAGED_PREVIEW_NOTE,
    POOL_PREVIEW_NOTE,
    _context_excerpt,
    format_context,
    format_guarded_limits,
    format_pool_context,
    memory_preview_row,
)
from wairu.sessions.coding_pool import CodingPool
from wairu.sessions.journal import default_journal
from wairu.sessions.pool_input import require_pool_input_policy
from wairu.sessions.spending import BudgetLedger, preview_card_coding_quote
from wairu.sessions.user_questions import recorded_question_tools

logger = logging.getLogger(__name__)

_MEASUREMENTS = (
    "provider", "configured_instance", "model", "max_context_length", "available_context_tokens", "final_token_count",
    "tool_schema_tokens", "reserved_response_tokens", "safety_margin_tokens", "context_truncation_applied",
)


def _context_summary(details, show_text):
    evidence = details.get("preparation_evidence") or {}
    remaining = details["available_context_tokens"] - details["final_token_count"]
    result = {key: details[key] for key in _MEASUREMENTS if key in details}
    result.update(
        roles=dict(Counter(message["role"] for message in details["prepared_messages"])),
        sources=dict(Counter(evidence.get("sources", ()))),
        changes=evidence.get("changes", []),
        remaining_input_tokens=max(0, remaining),
    )
    if remaining < 0:
        result["estimated_overflow_tokens"] = -remaining
    if show_text:
        result["message_excerpts"] = _context_excerpt(details)
    return result


def _pool_candidate(candidate, show_text):
    from llmcore.routing.reservations import SpendQuote

    offer = candidate["offer"]
    quote = SpendQuote(**offer["quote"])
    result = {
        "route": f"{offer['instance']}:{offer['model']}",
        "preparation_basis": candidate["preparation_basis"],
        "guarded_limits": {
            "input_limit": quote.input_limit, "output_limit": quote.output_limit, "ceiling_nusd": quote.ceiling_nusd,
        },
    }
    if "context" in candidate:
        result["context"] = _context_summary(candidate["context"], show_text)
        if forecast := candidate.get("native_input_forecast"):
            result["native_input_forecast"] = forecast
    else:
        result["unavailable"] = candidate["unavailable"]
        if "context_overflow" in candidate:
            result["context_overflow"] = candidate["context_overflow"]
    return result


async def capture_opening_draft(
    draft, dispatcher, client, registry, receipts, prompt, system_prompt, *, enrollment, swarm_scope, provider, model,
    attachments, guidance, recall, durable_tasks,
):
    """Capture an opening estimate without invoking a model or a tool."""
    try:
        if recall:
            from wairu.long_term_memory import preview_memory_from_registry

            memory = await preview_memory_from_registry(registry, prompt)
            if memory.block:
                system_prompt += "\n\n" + memory.block
        if instructions := receipts.opened.get("workspace_instructions"):
            guidance = instructions["text"] or None
        input_limit = None
        if route := enrollment.get("member_route"):
            provider, model = route.instance, route.model
            if managed_quote := route.openrouter_quote:
                input_limit = managed_quote["input_limit"]
            elif quote := preview_card_coding_quote(client, provider, model, enrollment["spend_guard"].output_limit):
                input_limit = quote.input_limit
        await dispatcher.preview_context(
            prompt, system_prompt, workspace=Path(receipts.workspace), recorded=True, planning=None,
            questions=recorded_question_tools(receipts), swarm_scope=swarm_scope, provider=provider, model=model,
            attachments=attachments, handoff=None, guidance=guidance, omissions=[],
            pool=enrollment.get("coding_pool"), guarded_input_limit=input_limit, fresh=True, draft_context=draft,
            pool_input_limit=receipts.opened.get("pool_input_limit", 0),
            durable_tasks=durable_tasks,
            host_validation_policy=receipts.opened.get("host_tool_validation"),
            offload_file_feedback=receipts.opened.get("offload_file_feedback", False),
            revisioned_line_patches=receipts.opened.get("revisioned_line_patches") is True,
            response_token_reserve=receipts.opened.get("response_token_reserve"),
        )
    except Exception as exc:
        logger.debug("Opening draft preparation unavailable (%s)", type(exc).__name__)


async def show_opening_context(
    dispatcher, client, prompt, system_prompt, options, *, provider, model, effort, attachments, guidance,
    output_format, stream, direct,
):
    from llmcore.exceptions import RequiredContextOverflow

    workspace = Path.cwd().resolve()
    pool = balance = quote = None
    pool_name, show_text = options["pool_name"], options["show_text"]
    pool_input_limit = options.get("pool_input_limit", 0)
    omissions = []
    if options["budget_id"]:
        ledger = BudgetLedger(default_journal(), str(workspace))
        balance = await asyncio.to_thread(ledger.status, options["budget_id"])
        if pool_name:
            if pool_input_limit:
                require_pool_input_policy(client, input_limit=pool_input_limit)
                omissions.append(POOL_PREVIEW_NOTE)
            pool = CodingPool.preview(client, pool_name, balance["output_token_limit"], bind_destinations=True)
        else:
            quote = preview_card_coding_quote(client, provider, model, balance["output_token_limit"])
            if quote is None:
                omissions.append(MANAGED_PREVIEW_NOTE)
    recall = options.get("recall_preview")
    recall_row = memory_preview_row(recall) if recall is not None else None
    if recall_row and recall["basis"] != "sqlite_lexical":
        omissions.append(recall_row)
    if options["pin_task"]:
        omissions.append("Later native requests carry the original task as required input.")
    if options["offload_shell_feedback"]:
        omissions.append("Later requests can use excerpts backed by complete shell output artifacts.")
    if attachments:
        omissions.append("Image token costs require provider accounting.")
    if effort not in (None, "default"):
        omissions.append(f"The requested reasoning effort is {effort}. Provider capability checks run at send time.")
    if not direct and pool is None:
        omissions.append("The estimate uses the local default route. Live routing can select a different destination.")

    report = {"schema": "wairu.context.preview.v1", "basis": "local_estimate", "status": "ready",
              "recorded_profile": options["recorded"], "requested_effort": effort, "omissions": omissions}
    reserve = options.get("response_token_reserve")
    if reserve is not None:
        report["response_token_reserve"] = reserve
    if recall is not None:
        report["memory_recall_preview"] = recall
    if options["pin_task"]:
        report["pin_task"] = True
    if options["offload_shell_feedback"]:
        report["offload_shell_feedback"] = True
    if options.get("offload_file_feedback"):
        report["offload_file_feedback"] = True
    if pool_input_limit:
        report["pool_input_limit"] = pool_input_limit
    if balance is not None:
        report["budget"] = {"id": options["budget_id"], "available_nusd": balance["available"],
                            "held_nusd": balance["held"], "output_token_limit": balance["output_token_limit"],
                            "quote_breached": balance["quote_breached"]}
    if quote is not None:
        report["guarded_limits"] = {
            "input_limit": quote.input_limit, "output_limit": quote.output_limit, "ceiling_nusd": quote.ceiling_nusd,
            "fits_available_funds": not balance["quote_breached"] and quote.ceiling_nusd <= balance["available"],
        }
    elif balance is not None and pool is None:
        report["guarded_quote_status"] = "requires_live_endpoint_quote"
    code = 0
    try:
        details, tools, _ = await dispatcher.preview_context(
            prompt, system_prompt, workspace=workspace, recorded=options["recorded"], planning=None, questions=(),
            swarm_scope=options["swarm_scope"], provider=provider, model=model, attachments=attachments,
            handoff=None, guidance=guidance, omissions=omissions, pool=pool, fresh=True,
            guarded_input_limit=quote.input_limit if quote is not None else None,
            offload_file_feedback=options.get("offload_file_feedback", False),
            revisioned_line_patches=options.get("revisioned_line_patches", False),
            pool_input_limit=pool_input_limit,
            response_token_reserve=reserve,
        )
    except RequiredContextOverflow as exc:
        report.update(status="context_overflow", required_input_tokens=exc.required_input,
                      available_input_tokens=exc.available_input, context_source=exc.source)
        text = f"Required input needs {exc.required_input:,} tokens with {exc.available_input:,} available locally."
        code = 1
    else:
        report["tools"] = tools
        if pool is None:
            context = _context_summary(details, show_text)
            report["context"] = context
            text = format_context(details, tools=tools, omissions=omissions, show_text=show_text)
            if quote is not None and "estimated_overflow_tokens" in context:
                report.update(status="context_overflow", required_input_tokens=details["final_token_count"],
                              available_input_tokens=details["available_context_tokens"], context_source="local_estimate")
                code = 1
        else:
            report.update(pool=pool_name, candidates=[_pool_candidate(candidate, show_text) for candidate in details])
            prepared = [candidate for candidate in details if "context" in candidate]
            if not prepared:
                report["status"] = "unavailable"
                code = 1
            elif all(row.get("native_input_forecast", {}).get("status") == "estimated_overflow" for row in prepared):
                report["status"] = "estimated_input_overflow"
                code = 1
            text = format_pool_context(pool_name, balance, details, tools=tools, omissions=omissions, show_text=show_text,
                                       pool_input_limit=pool_input_limit)
    if stream is not None:
        stream.payload = report
    elif output_format == "json":
        print(json.dumps(report, ensure_ascii=True, allow_nan=False))
    else:
        if quote is not None:
            text = f"{format_guarded_limits(quote, balance)}\n{text}"
        if recall_row and recall_row not in omissions:
            text = f"{text}\n{recall_row}"
        print(text)
    return code
