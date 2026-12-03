"""Observe the HTTP tool catalog without retaining request data."""

import hmac
import json

from wairu.sessions.trace_context import PUBLIC_TOOLS

WIRE_TOOL_CATALOG = "wire_tool_catalog"
MAX_CATALOG_ROWS = 512
_SAMPLE_LIMIT = 16
_POSITIONED = ("matched", "parameters_changed")
_UNAVAILABLE = ("incomplete_body", "unsupported_request", "catalog_limit")
_CHOICES = ("default", "auto", "none", "required", "named", "other")


def _object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate request fields")
    return value


def _catalog_request(data, endpoint):
    body = json.loads(data, object_pairs_hook=_object)
    if not isinstance(body, dict):
        raise ValueError("Invalid model request")
    if endpoint == "responses":
        valid = isinstance(body.get("input"), (str, list)) and "messages" not in body
    else:
        valid = (endpoint in ("chat_completions", "messages")
                 and isinstance(body.get("messages"), list) and "input" not in body)
    if not valid or not isinstance(rows := body.get("tools", []), list):
        raise ValueError("Unsupported request or tool catalog")
    choice = body.get("tool_choice")
    if choice is None:
        choice = "default"
    elif isinstance(choice, dict):
        kind = choice.get("type")
        native_choices = {"any": "required", "tool": "named", "function": "named"}
        choice = native_choices.get(kind, kind) if isinstance(kind, str) else "other"
    return rows, choice if choice in _CHOICES else "other"


def _function(tool, endpoint):
    if not isinstance(tool, dict):
        raise ValueError("Invalid HTTP tool declaration")
    kind = tool.get("type")
    if endpoint == "messages":
        if kind not in (None, "custom"):
            return None
        name, parameters = tool.get("name"), tool.get("input_schema")
    else:
        if not isinstance(kind, str):
            raise ValueError("Invalid HTTP tool type")
        if kind != "function":
            return None
        function = tool.get("function") if endpoint == "chat_completions" else tool
        if not isinstance(function, dict):
            raise ValueError("Invalid HTTP function declaration")
        name, parameters = function.get("name"), function.get("parameters")
    if not isinstance(name, str) or not name or (parameters is not None and not isinstance(parameters, dict)):
        raise ValueError("Invalid HTTP function schema")
    return name, parameters


def make_tool_catalog_probe(key, tools):
    """Build call-local keyed expectations from the host's advertised tools."""
    def digest(value):
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return hmac.digest(key, encoded, "sha256")

    if len(tools) > MAX_CATALOG_ROWS:
        return lambda data, *, endpoint: {"state": "catalog_limit"}
    admitted = {}
    for tool in tools:
        name = tool.name
        if not isinstance(name, str) or not name:
            raise ValueError("Invalid host tool name")
        identity = digest(name)
        if identity in admitted:
            raise ValueError("Duplicate host tool name")
        admitted[identity] = (name if name in PUBLIC_TOOLS else None, digest(tool.parameters))

    def observe(data, *, endpoint):
        try:
            rows, choice = _catalog_request(data, endpoint)
            if len(rows) > MAX_CATALOG_ROWS:
                return {"state": "catalog_limit"}
            actual = {}
            extra = []
            for position, row in enumerate(rows, 1):
                function = _function(row, endpoint)
                identity = digest(function[0]) if function is not None else None
                if identity in admitted:
                    actual.setdefault(identity, []).append((position, digest(function[1])))
                else:
                    extra.append(position)
        except (TypeError, ValueError, RecursionError):
            return {"state": "unsupported_request"}

        checks = []
        for identity, (label, expected) in admitted.items():
            if len(checks) == _SAMPLE_LIMIT:
                break
            seen = actual.get(identity, ())
            row = {"tool": label} if label is not None else {}
            if len(seen) == 1:
                position, parameters = seen[0]
                row.update(status="matched" if hmac.compare_digest(expected, parameters) else "parameters_changed",
                           position=position)
            else:
                row["status"] = "ambiguous" if seen else "absent"
            checks.append(row)
        return {
            "state": "observed", "host_count": len(admitted), "wire_count": len(rows), "tool_choice": choice,
            "checks": checks, "additional_count": len(extra), "additional_positions": extra[:_SAMPLE_LIMIT],
        }

    return observe


def validate_tool_catalog(value):
    if isinstance(value, dict) and value.keys() == {"state"} and value["state"] in _UNAVAILABLE:
        return value
    if (not isinstance(value, dict) or value.keys() != {
        "state", "host_count", "wire_count", "tool_choice", "checks", "additional_count", "additional_positions",
    } or value["state"] != "observed" or value["tool_choice"] not in _CHOICES):
        raise ValueError("Invalid HTTP tool catalog observation")
    host, wire, extra = value["host_count"], value["wire_count"], value["additional_count"]
    checks, additional = value["checks"], value["additional_positions"]
    if (any(type(count) is not int or not 0 <= count <= MAX_CATALOG_ROWS for count in (host, wire, extra))
            or extra > wire or not isinstance(checks, list) or len(checks) != min(host, _SAMPLE_LIMIT)
            or not isinstance(additional, list) or len(additional) != min(extra, _SAMPLE_LIMIT)
            or any(type(position) is not int or not 1 <= position <= wire for position in additional)
            or additional != sorted(set(additional))):
        raise ValueError("Invalid HTTP tool catalog coverage")
    labels, positions, ambiguous = set(), set(additional), 0
    for row in checks:
        if not isinstance(row, dict) or not {"status"} <= row.keys() <= {"status", "tool", "position"}:
            raise ValueError("Invalid HTTP tool catalog row")
        if "tool" in row:
            label = row["tool"]
            if not isinstance(label, str) or label not in PUBLIC_TOOLS or label in labels:
                raise ValueError("Invalid HTTP tool catalog label")
            labels.add(label)
        if row["status"] in _POSITIONED:
            position = row.get("position")
            if type(position) is not int or not 1 <= position <= wire or position in positions:
                raise ValueError("Invalid HTTP tool catalog position")
            positions.add(position)
        elif "position" in row or row["status"] not in ("absent", "ambiguous"):
            raise ValueError("Invalid HTTP tool catalog outcome")
        elif row["status"] == "ambiguous":
            ambiguous += 1
    accounted = len(positions) - len(additional) + extra + 2 * ambiguous
    if accounted > wire or (host == len(checks) and not ambiguous and accounted != wire):
        raise ValueError("Inconsistent HTTP tool catalog counts")
    return value


def format_tool_catalog(value):
    if value["state"] != "observed":
        return [f"  Tool catalog · {value['state'].replace('_', ' ')}"]
    lines = [f"  Tool catalog · {value['host_count']} offered · {value['wire_count']} sent · "
             f"{value['additional_count']} additional · choice {value['tool_choice']}"]
    for index, row in enumerate(value["checks"], 1):
        label = row.get("tool", "custom function")
        position = f" · HTTP position {row['position']}" if "position" in row else ""
        status = "parameters matched" if row["status"] == "matched" else row["status"].replace("_", " ")
        lines.append(f"    Offered {index} · {label} · {status}{position}")
    if omitted := value["host_count"] - len(value["checks"]):
        lines.append(f"    {omitted} more offered tools")
    if positions := value["additional_positions"]:
        omitted = value["additional_count"] - len(positions)
        more = f" · {omitted} more" if omitted else ""
        lines.append(f"    Additional HTTP positions · {', '.join(map(str, positions))}{more}")
    return lines
