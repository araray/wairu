"""Bounded MCP resource inventories and scoped model reads."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit
from uuid import uuid4

RESOURCE_TOOL_NAME = "read_resource"
RESOURCE_LIST_TOOL = "list_resources"
RESOURCE_TEMPLATE_TOOL = "list_resource_templates"
RESOURCE_PAGE_SIZE = 20
MAX_RESOURCE_URI = 4096
MAX_RESOURCE_TEXT = 64 * 1024
INVENTORY_LIFETIME = 60
_CURSOR = re.compile(r"[0-9a-f]{32}:[1-9][0-9]{0,2}")


def resource_to_dict(resource, *, template=False):
    field_name = "uriTemplate" if template else "uri"
    locator = getattr(resource, field_name, None)
    uri = str(locator) if locator is not None else ""
    if not uri or len(uri.encode("utf-8", "replace")) > MAX_RESOURCE_URI:
        raise ValueError("MCP resource locator exceeds the supported size")
    return {
        field_name: uri,
        "name": (getattr(resource, "name", None) or "")[:256],
        "description": (getattr(resource, "description", None) or "")[:512],
        "mimeType": (getattr(resource, "mimeType", None) or "")[:128],
    }


@dataclass(frozen=True)
class ResourceInventory:
    rows: tuple[dict, ...]
    token: str = field(default_factory=lambda: uuid4().hex)
    expires: float = field(default_factory=lambda: time.monotonic() + INVENTORY_LIFETIME)

    def page(self, key: str, cursor: object):
        start = 0
        if cursor is not None:
            if not isinstance(cursor, str) or not _CURSOR.fullmatch(cursor):
                raise ValueError("Invalid MCP resource cursor")
            token, offset = cursor.split(":")
            start = int(offset)
            if token != self.token or start >= len(self.rows) or start % RESOURCE_PAGE_SIZE:
                raise ValueError("MCP resource cursor is stale. List again to start a new inventory.")
        end = start + RESOURCE_PAGE_SIZE
        return {key: [dict(row) for row in self.rows[start:end]],
                "next_cursor": f"{self.token}:{end}" if end < len(self.rows) else None}


def validate_resource_uri(uri: object) -> str:
    if (not isinstance(uri, str) or not uri or len(uri.encode("utf-8", "replace")) > MAX_RESOURCE_URI
        or any(ord(char) <= 32 or ord(char) == 127 for char in uri) or not urlsplit(uri).scheme):
        raise ValueError("Supply a complete MCP resource URI")
    return uri


def _scalar(value):
    return type(value) in (str, int, float)


def _variable(value):
    if isinstance(value, list):
        return all(_scalar(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _scalar(item) for key, item in value.items())
    return _scalar(value)


def expand_resource_template(template: str, variables: object) -> str:
    if (not isinstance(variables, dict) or not all(isinstance(key, str) and _variable(value)
                                                   for key, value in variables.items())
        or len(json.dumps(variables).encode()) > MAX_RESOURCE_URI):
        raise ValueError("Supply a bounded object of URI template variables")
    try:
        from uritemplate import URITemplate
    except ImportError as exc:
        raise ValueError("Install wairu[mcp] to expand MCP resource templates") from exc
    parsed = URITemplate(template)
    if variables.keys() - set(parsed.variable_names):
        raise ValueError("Use only variables declared by the selected MCP resource template")
    return validate_resource_uri(parsed.expand(variables))


def read_result_to_value(result, uri):
    """Return the textual portion of an MCP resource reply within the output limit."""
    parts = []
    unsupported = set()
    remaining = MAX_RESOURCE_TEXT
    truncated = False
    for item in getattr(result, "contents", ()) or ():
        text = getattr(item, "text", None)
        if not isinstance(text, str):
            unsupported.add(type(item).__name__)
            continue
        raw = (("\n" if parts else "") + text).encode("utf-8", "replace")
        if len(raw) > remaining:
            parts.append(raw[:remaining].decode("utf-8", "ignore"))
            truncated = True
            break
        parts.append(raw.decode())
        remaining -= len(raw)
    value = {"uri": uri, "text": "".join(parts)}
    if unsupported:
        value["unsupported_content"] = sorted(unsupported)
    if truncated:
        value["truncated"] = True
    return value
