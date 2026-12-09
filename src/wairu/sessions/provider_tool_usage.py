"""Private usage evidence attached to a settled recorded tool call."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

from wairu.sessions.conversation_index import INTERACTIVE_TURN
from wairu.sessions.journal import UninitializedJournal
from wairu.sessions.usage import nonnegative_usd

PROVIDER_TOOLS = frozenset({"read_image", "describe_image", "ocr", "transcribe",
                           "generate_image", "generate_speech", "web_search", "search_code", "get_context"})
_ROUTE_FIELDS = ("provider", "configured_instance", "model", "reported_model")
_COUNT_FIELDS = ("prompt_tokens", "completion_tokens", "cached_tokens", "cache_write_tokens",
                 "cache_write_12h_tokens", "reasoning_tokens")
_ROUTE_LABEL = re.compile(r"[\w./:@+-]{1,240}")
_UPSTREAM_PROVIDER = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+()/-]{0,79}")


def _valid_field(key, value):
    if key in _ROUTE_FIELDS:
        return isinstance(value, str) and bool(_ROUTE_LABEL.fullmatch(value))
    if key == "upstream_provider":
        return isinstance(value, str) and bool(_UPSTREAM_PROVIDER.fullmatch(value))
    if key in _COUNT_FIELDS:
        return type(value) is int and 0 <= value < 2**63
    if key == "cache_write_in_prompt":
        return type(value) is bool
    return key == "reported_cost_usd" and nonnegative_usd(value) is not None


def valid_recorded_usage_fields(fields):
    return isinstance(fields, dict) and all(_valid_field(key, value) for key, value in fields.items())


def saved_provider_usage(metadata):
    return normalize_provider_usage(metadata.get("llmcore_provider_usage"))


def normalize_provider_usage(raw):
    if (not isinstance(raw, Mapping) or type(raw.get("version")) is not int or raw["version"] != 1
            or not all(_valid_field(key, raw.get(key)) for key in ("prompt_tokens", "completion_tokens"))):
        return None
    return {key: raw[key] for key in (*_COUNT_FIELDS, "cache_write_in_prompt", "reported_cost_usd", "upstream_provider")
            if _valid_field(key, raw.get(key))}


def provider_tool_usage_fields(usage) -> dict:
    fields = {key: getattr(usage, key, None) for key in (
        *_ROUTE_FIELDS, *_COUNT_FIELDS, "cache_write_in_prompt", "reported_cost_usd",
    )}
    adapter = getattr(usage, "adapter_provider", None)
    if _valid_field("provider", adapter):
        fields["provider"] = adapter
    return {key: value for key, value in fields.items() if _valid_field(key, value)}


def provider_tool_sample(usage) -> tuple[dict, str]:
    """Select the provider report as one sample with its serving route."""
    fields = provider_tool_usage_fields(usage)
    if measured := normalize_provider_usage(getattr(usage, "provider_usage", None)):
        identity = {key: fields[key] for key in (*_ROUTE_FIELDS, "reported_cost_usd") if key in fields}
        return {**identity, **measured}, "provider"
    return fields, "unclassified"


def read_tool_usage(body) -> tuple[str, list[dict]]:
    """Validate usage as metadata of one executed tool result."""
    usage = body["provider_tool_usage"]
    tool = body["result"]["tool_name"]
    if (
        tool not in PROVIDER_TOOLS or body.get("executed") is not True or body.get("pending") is not None
        or not isinstance(usage, dict) or usage.keys() != {"version", "calls"}
        or type(usage["version"]) is not int or usage["version"] != 1
        or not isinstance(usage["calls"], list) or not usage["calls"]
        or not all(map(valid_recorded_usage_fields, usage["calls"]))
    ):
        raise ValueError("Invalid recorded provider tool usage")
    return tool, usage["calls"]


def tool_usage_observations(results) -> list[tuple[str, dict]]:
    observations = []
    for result in results:
        if "provider_tool_usage" in result:
            tool, calls = read_tool_usage(result)
            observations.extend((tool, call) for call in calls)
    return observations


def read_conversation_tool_usage(journal, workspace: str, parent: str) -> list[tuple[str, dict]]:
    """Read the observations owned by an interactive parent at one snapshot."""
    try:
        with journal.transaction() as db:
            results = db.execute(f"""
                SELECT e.body FROM streams s JOIN events opening ON opening.stream=s.id AND opening.seq=1
                JOIN events e ON e.stream=s.id AND e.kind='tool.result'
                WHERE s.workspace=? AND s.parent=? AND {INTERACTIVE_TURN}
                  AND json_type(e.body,'$.provider_tool_usage') IS NOT NULL
            """, (workspace, parent))
            return tool_usage_observations(json.loads(row["body"]) for row in results)
    except (FileNotFoundError, UninitializedJournal):
        return []
