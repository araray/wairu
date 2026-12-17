"""Local summaries of llmcore's prepared and last-used context."""

from collections import Counter

from wairu.sessions.trace_context import preparation_truncated_input

MANAGED_PREVIEW_NOTE = "Managed OpenRouter pricing requires a live endpoint quote. The preview uses the adapter's local window."
POOL_PREVIEW_NOTE = "The serving window and serialized native input are checked at send time."


def _route_label(provider, instance, model):
    provider = provider or "unknown provider"
    route = f"{instance or provider}/{model}"
    if instance and instance != provider:
        route += f" ({provider} adapter)"
    return route


def format_context(details: dict, *, tools=None, omissions=(), show_text=False, alternate=False) -> str:
    preview = tools is not None
    route = _route_label(details["provider"], details.get("configured_instance"), details["model"])
    if alternate:
        instance = details.get("configured_instance") or details["provider"]
        rows = [f"Alternate route · local estimate · {instance}:{details['model']}"]
    else:
        rows = [f"{'Draft context · local estimate' if preview else 'Last context'} · {route}"]
    rows.extend(_context_rows(details, preview=preview))
    if preview:
        rows.append(_tool_row(tools))
        if alternate:
            rows.append("Your chat route stays the same. Provider limits and tokenization can differ at send time.")
        else:
            rows.append("Initial Lite request. Send-time routing and provider limits or tokenization can differ.")
    rows.extend(omissions)
    if preview and show_text:
        rows.extend(_context_excerpt(details))
    if not preview:
        rows.append("Use /context DRAFT to preview the next prompt or /context --text DRAFT for excerpts.")
        rows.append("Use /context --recovery to inspect recorded context decisions.")
    return "\n".join(rows)


def format_saved_context(details, observed_at):
    route = _route_label(details["provider"], details.get("configured_instance"), details["model"])
    rows = [f"Saved context · local estimate · {route}", f"Observed {observed_at}", _window_row(details)]
    if details["context_truncation_applied"]:
        rows.append("The saved preparation reports context shortening")
    rows.append("Use /context DRAFT to preview the next prompt or /context --text DRAFT for excerpts.")
    rows.append("Use /context --recovery to inspect recorded context decisions.")
    return "\n".join(rows)


def pressure_rows(pressure):
    from wairu.sessions.pool_input import opening_message_allowance

    labels = {
        "below_watermark": "below watermark",
        "compacted": "literal handoff would fit",
        "model_draft_required": "model summary at send time",
        "no_closed_source": "no settled history to compact",
        "no_eligible_cut": "no eligible history cut",
        "projection_limit_exceeded": "required history exceeds the handoff byte limit",
        "no_reduction": "literal handoff would grow or preserve input",
        "still_over_budget": "literal handoff would still exceed the budget",
        "stale_source": "history changed during preview",
        "budget_unavailable": "route pressure unavailable",
        "compaction_unavailable": "unavailable with this llmcore configuration",
    }
    outcome = pressure["outcome"]
    rows = [f"Automatic compaction · local forecast · {labels[outcome]}"]
    if "before_tokens" in pressure:
        rows.append(
            f"Pressure {pressure['before_tokens']:,} tokens · watermark {pressure['watermark_tokens']:,}"
            f" · smallest message budget {opening_message_allowance(pressure):,}"
        )
    if "before_bytes" in pressure:
        before = f"{pressure['before_bytes']:,}"
        size = f"{before} → {pressure['after_bytes']:,}" if "after_bytes" in pressure else before
        rows.append(f"History replay {size} estimated bytes · watermark {pressure['watermark_bytes']:,}")
    if "after_tokens" in pressure:
        label = "Literal fallback estimate" if outcome == "model_draft_required" else "Projected literal handoff"
        rows.append(
            f"{label} · {pressure['covered_messages']:,} history messages covered"
            f" · {pressure['previously_covered']:,} already covered"
            f" · {pressure['after_tokens']:,} estimated tokens after"
        )
    return rows


def memory_preview_row(report):
    basis = report["basis"]
    if basis == "deferred":
        return "Memory recall · non-SQLite retrieval runs at send time."
    if basis == "unavailable":
        return "Memory recall · local preview unavailable. Recall runs at send time."
    count = report["selected_items"]
    noun = "entry" if count == 1 else "entries"
    if basis == "sqlite_lexical_fallback":
        return f"Memory recall · SQLite fallback would select {count} {noun}. Vector recall runs at send time."
    if not count:
        return "Memory recall · SQLite found no scoped matches."
    slot = "system instructions" if report["placement"] == "system_prompt" else "draft message"
    return f"Memory recall · {count} SQLite {noun} included in the {slot} estimate."


def memory_preview_excerpt(block):
    return ["Selected memory excerpts", _safe_excerpt(block, 720)]


def format_alternate_context(candidates, *, tools, omissions=(), show_text=False, compact=False) -> str:
    if len(candidates) == 1:
        candidate = candidates[0]
        details = candidate.get("context")
        if compact:
            return _context_fit(details) if details is not None else candidate["unavailable"]
        if details is not None:
            return format_context(details, tools=tools, omissions=omissions, show_text=show_text, alternate=True)
        offer = candidate["offer"]
        return (f"Alternate route · local estimate · {offer['instance']}:{offer['model']}\n"
                f"{candidate['unavailable']}\nYour chat route stays the same.")
    rows = ["Compare draft context · local estimates"]
    comparisons = _draft_comparison_rows(candidates)
    for index, candidate in enumerate(candidates):
        offer = candidate["offer"]
        details = candidate.get("context")
        rows.extend((f"{offer['instance']}:{offer['model']}",
                     _context_fit(details) if details is not None else candidate["unavailable"]))
        rows.extend(comparisons.get(index, ()))
        if details is not None and show_text:
            rows.extend(_context_excerpt(details))
    rows.extend((_tool_row(tools), *omissions))
    return "\n".join(rows)


def _context_fit(details):
    remaining = details["available_context_tokens"] - details["final_token_count"]
    if remaining < 0:
        return f"Local · Window {details['max_context_length']:,} · {-remaining:,} tokens over budget"
    evidence = details.get("preparation_evidence") or {}
    shortened = preparation_truncated_input(details.get("context_truncation_applied"), evidence.get("changes"))
    history = "context shortened" if shortened else "context fits"
    return f"Local · Window {details['max_context_length']:,} · {remaining:,} tokens left · {history}"


def _draft_comparison_rows(candidates):
    available = [(index, details) for index, candidate in enumerate(candidates)
                 if (details := candidate.get("context")) is not None]
    if len(available) < 2:
        return {}
    from wairu.sessions.trace_context import compare_draft_preparations

    try:
        comparisons = compare_draft_preparations([details for _, details in available])
    except (ImportError, ValueError):
        return {available[0][0]: ["Prepared message comparison unavailable with this context data."]}
    rows = {available[0][0]: ["Prepared message reference · compares text, native calls and result links"]}
    for (index, _), diff in zip(available[1:], comparisons, strict=True):
        before, after = diff["before"], diff["after"]
        uncovered = before["total"] - before["fingerprinted"], after["total"] - after["fingerprinted"]
        lines = [f"Prepared messages vs reference · {before['total']} → {after['total']} · "
                 f"{diff['unchanged_matches']} matching"]
        if any(uncovered):
            lines.append(f"Comparison coverage · {uncovered[0]} reference / {uncovered[1]} candidate messages unverified")
        changes = {}
        for entry in diff["changes"]:
            source = entry.get("source_after") or entry.get("source_before") or ""
            label = " ".join(part for part in (source.replace("_", " "), entry.get("label")) if part)
            locations = " → ".join(f"{side} #{position}" for side, position in (
                ("reference", entry["before"]), ("candidate", entry["after"]),
            ) if position is not None)
            for change in entry["changes"]:
                changes.setdefault((change.replace("_", " "), label), []).append(locations)
        for (action, label), locations in changes.items():
            sample = ", ".join(locations[:3]) + (" …" if len(locations) > 3 else "")
            lines.append(f"  {action.capitalize()} · {len(locations)} {label} · {sample}")
        rows[index] = lines
    return rows


def format_guarded_limits(quote, balance):
    from wairu.sessions.spending import format_usd

    if balance["quote_breached"]:
        funds = "budget blocked by overrun"
    else:
        funds = "fits available funds" if quote.ceiling_nusd <= balance["available"] else "insufficient available funds"
    return (f"Guarded window {quote.input_limit:,} tokens · output cap {quote.output_limit:,} tokens"
            f" · ceiling {format_usd(quote.ceiling_nusd)} · {funds}")


def format_pool_context(name, balance, candidates, *, tools, omissions=(), show_text=False, pool_input_limit=0) -> str:
    from llmcore.context.budgeting import build_context_budget
    from llmcore.routing.reservations import SpendQuote

    from wairu.sessions.spending import format_usd

    rows = [f"Draft context · guarded pool {name} · local estimates",
            f"Budget snapshot · {format_usd(balance['available'])} available · {format_usd(balance['held'])} held",
            "Configured candidates · route selection happens at send time"]
    if pool_input_limit:
        limit = f"{pool_input_limit:,} tokens" if type(pool_input_limit) is int else "serving model window"
        rows.append(f"Configured native input limit · {limit}")
    comparisons = _draft_comparison_rows(candidates)
    for index, candidate in enumerate(candidates):
        offer = candidate["offer"]
        quote = SpendQuote(**offer["quote"])
        route = _route_label(offer["provider"], offer["instance"], offer["model"])
        rows.extend(("", route, format_guarded_limits(quote, balance)))
        if candidate.get("preparation_basis") == "guarded_input_limit":
            rows.append("Local preparation uses the quoted input limit.")
        else:
            rows.append("Local preparation uses the adapter's window on this llmcore version.")
        details = candidate.get("context")
        if details is None:
            rows.append(candidate["unavailable"])
            continue
        rows.extend(_context_rows(details, preview=True))
        rows.extend(comparisons.get(index, ()))
        if forecast := candidate.get("native_input_forecast"):
            status = "estimated overflow" if forecast["status"] == "estimated_overflow" else "within estimate"
            rows.append(f"Native input forecast · {forecast['estimated_input_tokens']:,} of "
                        f"{forecast['input_limit_tokens']:,} tokens · {status}")
        elif pool_input_limit:
            rows.append("Native input forecast is unavailable on this llmcore version.")
        if quote.input_limit != details["max_context_length"]:
            guarded = build_context_budget(
                context_window_tokens=quote.input_limit, reserved_output_tokens=details["reserved_response_tokens"],
                tool_schema_tokens=details["tool_schema_tokens"], safety_margin_tokens=details["safety_margin_tokens"],
            )
            rows.append(f"Guarded message budget {guarded.prompt_tokens_available:,} tokens. "
                        "The local window differs, so guarded preparation can select different messages.")
            over = details["final_token_count"] - guarded.prompt_tokens_available
            if over > 0:
                rows.append(f"This local projection exceeds the guarded message budget by {over:,} tokens.")
        if show_text:
            rows.extend(_context_excerpt(details))
    rows.extend(("", _tool_row(tools), *omissions))
    return "\n".join(rows)


def _window_row(details):
    return (
        f"Window {details['max_context_length']:,} tokens · {details['final_token_count']:,} in messages"
        f" · {details['tool_schema_tokens']:,} in schemas · {details['reserved_response_tokens']:,} for output"
        f" · {details['safety_margin_tokens']:,} safety margin"
    )


def _context_rows(details, *, preview):
    rows = [_window_row(details)]
    if preview:
        remaining = details["available_context_tokens"] - details["final_token_count"]
        if remaining < 0:
            rows.append(f"Prepared messages exceed the estimated budget by {-remaining:,} tokens")
        else:
            rows.append(f"Estimated message budget left {remaining:,} tokens")
    else:
        rows.append(f"Interaction usage {details['prompt_tokens']:,} input · {details['completion_tokens']:,} output")
    messages = details["prepared_messages"]
    evidence = details.get("preparation_evidence") or {}
    if messages:
        roles = Counter(message["role"] for message in messages)
        rows.append("Messages · " + ", ".join(f"{count} {role}" for role, count in roles.items()))
    if evidence.get("sources"):
        sources = Counter(evidence["sources"])
        rows.append("Sources · " + ", ".join(f"{count} {source}" for source, count in sources.items()))
    for action, source, count in evidence.get("changes", ()):
        rows.append(f"{action.replace('_', ' ').capitalize()} · {count} {source}")
    if preparation_truncated_input(details.get("context_truncation_applied"), evidence.get("changes")):
        rows.append("Context was shortened during preparation")
    return rows


def _tool_row(tools):
    return f"Tools ({len(tools)}) · " + (", ".join(tools) or "none")


def _context_excerpt(details):
    messages = details["prepared_messages"]
    evidence = details.get("preparation_evidence") or {}
    return _text_excerpt(messages, evidence.get("sources") or ("",) * len(messages))


def _text_excerpt(messages, sources):
    rows = ["", "Prepared message excerpts"]
    for index, (message, source) in enumerate(zip(messages, sources, strict=True)):
        if len(messages) > 12 and 2 <= index < len(messages) - 10:
            if index == 2:
                rows.append(f"… {len(messages) - 12} middle messages omitted from this display")
            continue
        label = f"{index + 1}. {message['role']}" + (f" · {source}" if source else "")
        content = message.get("content") or ""
        limit = 720 if source == "query" else 360
        excerpt = _safe_excerpt(content, limit)
        if message.get("tool_calls"):
            excerpt += f"\n[{len(message['tool_calls'])} tool calls]"
        if (message.get("metadata") or {}).get("inline_images"):
            excerpt += f"\n[{len(message['metadata']['inline_images'])} inline images]"
        rows.extend((label, excerpt.strip() or "[empty text]"))
    return rows


def _safe_excerpt(content, limit):
    if len(content) > limit:
        half = limit // 2
        content = f"{content[:half]}\n…\n{content[-half:]}"
    return "".join(ch if ch.isprintable() or ch in "\n\t" else "�" for ch in content)
