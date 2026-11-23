"""Local summaries of llmcore's prepared and last-used context."""

from collections import Counter


def format_context(details: dict, *, tools=None, omissions=(), show_text=False) -> str:
    preview = tools is not None
    provider = details["provider"] or "unknown provider"
    instance = details.get("configured_instance")
    route = f"{instance}/{details['model']}" if instance else f"{provider}/{details['model']}"
    if instance and instance != provider:
        route += f" ({provider} adapter)"
    rows = [f"{'Draft context · local estimate' if preview else 'Last context'} · {route}"]
    rows.append(
        f"Window {details['max_context_length']:,} tokens · {details['final_token_count']:,} in messages"
        f" · {details['tool_schema_tokens']:,} in schemas · {details['reserved_response_tokens']:,} for output"
        f" · {details['safety_margin_tokens']:,} safety margin"
    )
    if preview:
        remaining = details["available_context_tokens"] - details["final_token_count"]
        rows.append(f"Estimated message budget left {max(0, remaining):,} tokens")
    else:
        rows.append(f"Interaction usage {details['prompt_tokens']:,} input · {details['completion_tokens']:,} output")
    messages = details["prepared_messages"]
    evidence = details.get("preparation_evidence") or {}
    sources = evidence.get("sources") or ("",) * len(messages)
    if messages:
        roles = Counter(message["role"] for message in messages)
        rows.append("Messages · " + ", ".join(f"{count} {role}" for role, count in roles.items()))
    if evidence.get("sources"):
        rows.append("Sources · " + ", ".join(f"{count} {source}" for source, count in Counter(sources).items()))
    for action, source, count in evidence.get("changes", ()):
        rows.append(f"{action.replace('_', ' ').capitalize()} · {count} {source}")
    if details.get("context_truncation_applied"):
        rows.append("Context was shortened to fit the message budget")
    if preview:
        rows.append(f"Tools ({len(tools)}) · " + (", ".join(tools) or "none"))
        rows.append("Initial Lite request. Send-time routing and provider limits or tokenization can differ.")
    for omission in omissions:
        rows.append(omission)
    if preview and show_text:
        rows.extend(_text_excerpt(messages, sources))
    if not preview:
        rows.append("Use /context DRAFT to preview the next prompt or /context --text DRAFT for excerpts.")
    return "\n".join(rows)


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
        if len(content) > limit:
            half = limit // 2
            content = f"{content[:half]}\n…\n{content[-half:]}"
        excerpt = "".join(ch if ch.isprintable() or ch in "\n\t" else "�" for ch in content)
        if message.get("tool_calls"):
            excerpt += f"\n[{len(message['tool_calls'])} tool calls]"
        if (message.get("metadata") or {}).get("inline_images"):
            excerpt += f"\n[{len(message['metadata']['inline_images'])} inline images]"
        rows.extend((label, excerpt.strip() or "[empty text]"))
    return rows
