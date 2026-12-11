"""Project a retained Chat Completions response without exposing its contents."""

import codecs
import gzip
import io
import json
import re
import time
import zlib
from dataclasses import dataclass, field

from wairu.sessions.trace_bodies import BODY_LIMIT, _load_http_body
from wairu.sessions.trace_context import PUBLIC_TOOLS
from wairu.sessions.trace_response_timing import response_timing
from wairu.sessions.trace_wire_diff import _non_json, _selector, _unique_object

WIRE_RESPONSE_USAGE = "Use trace wire-response FILE ATTEMPT.EXCHANGE [--host]."
_LINE_BREAK = re.compile(r"\r\n|\r|\n")
_FINISH_REASONS = {"stop", "length", "tool_calls", "function_call", "content_filter", "error"}
_TOOL_NAMES = PUBLIC_TOOLS | {"todo_read", "todo_write"}
_MAX_CHOICES = 32
_MAX_TOOL_SITES = 8192
_MAX_CALLS = 512
_MAX_FRAMES = 32768
_MAX_DECODED = 4 * BODY_LIMIT


def _json(text):
    return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_non_json)


def _text(row, key):
    value = row.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Expected a text fragment")
    return value


def _index(row, default):
    index = row.get("index", default)
    if type(index) is not int or not 0 <= index < 2**31:
        raise ValueError("Invalid response index")
    return index


def _argument_state(fragments):
    if not fragments:
        return "missing"
    try:
        value = _json("".join(fragments))
    except (ValueError, RecursionError):
        return "invalid_json"
    return "object" if isinstance(value, dict) else "non_object"


@dataclass
class _ToolCall:
    index: int
    first_frame: int
    last_frame: int
    fragments: int = 0
    id_present: bool = False
    name: list[str] = field(default_factory=list)
    arguments: list[str] = field(default_factory=list)

    def observe(self, site, frame):
        function = site.get("function")
        if function is None:
            function = {}
        if not isinstance(function, dict):
            raise ValueError("Invalid function fragment")
        identifier = _text(site, "id")
        name, arguments = _text(function, "name"), _text(function, "arguments")
        self.id_present |= bool(identifier)
        self.last_frame = frame
        self.fragments += 1
        if name:
            self.name.append(name)
        if function.get("arguments") is not None:
            self.arguments.append(arguments)
        return bool(identifier or name or arguments)

    def project(self):
        name = "".join(self.name)
        return {
            "index": self.index, "first_frame": self.first_frame, "last_frame": self.last_frame,
            "fragments": self.fragments, "id_present": self.id_present,
            "name": name if name in _TOOL_NAMES else "custom_tool" if name else None,
            "argument_bytes": sum(len(part.encode("utf-8", errors="surrogatepass")) for part in self.arguments),
            "arguments": _argument_state(self.arguments),
        }


@dataclass
class _Choice:
    index: int
    content_bytes: int = 0
    reasoning_bytes: int = 0
    reasoning_detail_items: int = 0
    refusal_bytes: int = 0
    finish_reason: str | None = None
    finish_count: int = 0
    finish_frame: int | None = None
    tools: dict[int, _ToolCall] = field(default_factory=dict)

    def observe(self, row, message, frame, streamed):
        if not isinstance(message, dict):
            raise ValueError("Invalid Chat Completions message")
        content, refusal = (_text(message, key) for key in ("content", "refusal"))
        reasoning = _text(message, "reasoning_content") or _text(message, "reasoning")
        details = message.get("reasoning_details")
        finish = _text(row, "finish_reason")
        sites = message.get("tool_calls")
        if sites is None:
            sites = []
        if not isinstance(sites, list) or details is not None and not isinstance(details, list):
            raise ValueError("Invalid Chat Completions content")
        self.content_bytes += len(content.encode())
        self.refusal_bytes += len(refusal.encode())
        self.reasoning_bytes += len(reasoning.encode())
        self.reasoning_detail_items += len(details or ())
        if finish:
            self.finish_reason = finish if finish in _FINISH_REASONS else "other"
            self.finish_count += 1
            self.finish_frame = frame
        seen = set()
        proposed_tool = False
        for position, site in enumerate(sites):
            if not isinstance(site, dict):
                raise ValueError("Invalid tool call site")
            index = _index(site, None if streamed else position)
            if index in seen:
                raise ValueError("Duplicate tool call index in one response frame")
            seen.add(index)
            fragment = self.tools.setdefault(index, _ToolCall(index, frame, frame)).observe(site, frame)
            proposed_tool |= fragment
        text = bool(content.strip())
        return bool(text or refusal.strip() or reasoning.strip() or details or proposed_tool), text

    def project(self):
        return {
            "index": self.index, "content_bytes": self.content_bytes,
            "reasoning_bytes": self.reasoning_bytes, "reasoning_detail_items": self.reasoning_detail_items,
            "refusal_bytes": self.refusal_bytes, "finish_reason": self.finish_reason,
            "finish_count": self.finish_count, "finish_frame": self.finish_frame,
            "tool_calls": [tool.project() for tool in self.tools.values() if tool.fragments],
        }


def _sse_events(text, counters):
    """Yield complete data events and indicate an unterminated final data event."""
    data = []
    start = 0
    offset = 0
    for ending in _LINE_BREAK.finditer(text):
        line = text[start:ending.start()]
        offset += len(text[start:ending.end()].encode())
        start = ending.end()
        if not line:
            if data:
                yield "\n".join(data), offset
                data.clear()
            continue
        if line.startswith(":"):
            counters["comments"] += 1
        key, _, value = line.partition(":")
        if key == "data":
            data.append(value.removeprefix(" "))
    if data or text[start:].partition(":")[0] == "data":
        yield None, None


def _is_sse(text):
    return bool(re.search(r"(?:\A|\r|\n)data(?=[:\r\n]|\Z)", text))


def _project(text, *, prefix=False, marks, bom=0):
    streamed = _is_sse(text)
    if prefix and not streamed:
        return {"state": "prefix"}
    counters = {"comments": 0}
    events = _sse_events(text, counters) if streamed else ((text, 0),)
    choices = {}
    frames = usage_frames = error_frames = malformed_frames = done_frames = tool_sites = after_done = 0
    unfinished_event = recognized = False
    for value, offset in events:
        if offset is None:
            unfinished_event = True
            break
        frames += 1
        if frames > _MAX_FRAMES:
            return {"state": "observation_limit"}
        after_done += bool(done_frames)
        if streamed:
            marks.setdefault("first_sse_data", offset + bom)
        if streamed and value == "[DONE]":
            done_frames += 1
            continue
        try:
            body = _json(value)
            if not isinstance(body, dict):
                raise ValueError("Expected completion frame")
            rows = body.get("choices")
            usage_frames += isinstance(body.get("usage"), dict)
            if isinstance(body.get("error"), dict):
                error_frames += 1
                recognized = True
                if rows is None:
                    continue
            if not isinstance(rows, list):
                raise ValueError("Expected completion choices")
            recognized = True
            if len(rows) > _MAX_CHOICES:
                return {"state": "observation_limit"}
            seen = set()
            has_payload = has_text = False
            for position, row in enumerate(rows):
                if not isinstance(row, dict):
                    raise ValueError("Invalid completion choice")
                index = _index(row, None if streamed else position)
                if index in seen:
                    raise ValueError("Duplicate choice index in one response frame")
                seen.add(index)
                choice = choices.setdefault(index, _Choice(index))
                if len(choices) > _MAX_CHOICES:
                    return {"state": "observation_limit"}
                message = row.get("delta" if streamed else "message")
                if isinstance(message, dict) and isinstance(sites := message.get("tool_calls"), list):
                    tool_sites += len(sites)
                    if tool_sites > _MAX_TOOL_SITES:
                        return {"state": "observation_limit"}
                payload, visible = choice.observe(row, message, frames, streamed)
                has_payload |= payload
                has_text |= visible
            if streamed and not done_frames and has_payload:
                marks.setdefault("first_sse_payload", offset + bom)
                if has_text:
                    marks.setdefault("first_sse_text", offset + bom)
        except (ValueError, RecursionError):
            malformed_frames += 1
    if not recognized:
        return {"state": "unrecognized_format"}
    if sum(len(choice.tools) for choice in choices.values()) > _MAX_CALLS:
        return {"state": "observation_limit"}
    framing = {"sse_comment_lines": counters["comments"]} if streamed else {}
    if not streamed:
        leading = len(text) - len(text.lstrip(" \t\r\n"))
        marks["first_json_byte"] = leading + bom + 1
        framing["leading_json_whitespace_bytes"] = leading
    return {
        "state": "readable", "format": "chat_completions_sse" if streamed else "chat_completions_json",
        "frames": frames, "usage_frames": usage_frames, "error_frames": error_frames,
        "malformed_frames": malformed_frames,
        **({"done_frames": done_frames, "after_done": after_done, "unfinished_event": unfinished_event}
           if streamed else {}),
        **framing,
        "choices": [choice.project() for choice in choices.values()],
    }


def _inflate(data, encoding):
    if encoding == "identity":
        return data
    if encoding == "gzip":
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
            return stream.read(_MAX_DECODED + 1)
    for flags in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
        decoder = zlib.decompressobj(flags)
        try:
            decoded = decoder.decompress(data, _MAX_DECODED + 1)
        except zlib.error:
            continue
        if len(decoded) > _MAX_DECODED or decoder.eof and not decoder.unused_data:
            return decoded
    raise ValueError("Invalid deflate body")


def inspect_wire_response(path, selector, *, host=False):
    """Read a sealed private body or SSE prefix matched to its transport receipt."""
    attempt, exchange = _selector(selector, WIRE_RESPONSE_USAGE)
    receipt, data = _load_http_body(
        path, attempt, exchange, "response", require_transport=True, include_response_timing=True,
        **({"include_host": True} if host else {}),
    )
    report = {"schema": "wairu.trace.wire-response.v1", **{
        key: receipt[key] for key in ("attempt", "exchange", "state", "expires_at")
    }}
    if "status_code" in receipt:
        report["http_status"] = receipt["status_code"]
    if host:
        from wairu.sessions.trace_wire_host import read_wire_host

        report["host"] = read_wire_host(receipt.get("host_start"), tool_names=_TOOL_NAMES)
    if receipt["state"] not in {"complete", "prefix"}:
        return report
    prefix = receipt["state"] == "prefix"
    encoding = receipt.get("content_encoding", "identity")
    projection = {"state": "unsupported_encoding"}
    if encoding in ("identity", "gzip", "deflate"):
        try:
            decoded = _inflate(data, encoding)
        except (EOFError, OSError, ValueError, zlib.error):
            projection = {"state": "prefix" if prefix else "invalid_encoding"}
        else:
            if len(decoded) > _MAX_DECODED:
                projection = {"state": "observation_limit"}
            else:
                try:
                    decoder = codecs.getincrementaldecoder("utf-8-sig")()
                    text = decoder.decode(decoded, final=not prefix)
                    marks = {}
                    bom = 3 if decoded.startswith(codecs.BOM_UTF8) else 0
                    projection = {"decoded_bytes": len(decoded), **_project(text, prefix=prefix, marks=marks, bom=bom)}
                    if projection["state"] == "readable" and (timing := response_timing(
                        data, encoding, len(decoded), marks, receipt.get("response_clock"),
                    )):
                        projection["response_timing"] = timing
                except UnicodeError:
                    projection = {"state": "prefix" if prefix else "unrecognized_format"}
    if time.time() >= receipt["expires_at"]:
        return {**report, "state": "expired"}
    return {**report, "body_state": receipt["state"], "body_bytes": len(data), "content_encoding": encoding,
            **{key: receipt[key] for key in ("outcome", "gap") if key in receipt}, **projection}


def format_wire_response(report):
    lines = [f"Retained wire response · attempt {report['attempt']} · exchange {report['exchange']}"]
    if "http_status" in report:
        lines[0] += f" · HTTP {report['http_status']}"
    if report["state"] != "readable":
        lines.append(f"Response evidence · {report['state'].replace('_', ' ')}")
    else:
        lines.extend(_format_wire_body(report))
    if "host" in report:
        from wairu.sessions.trace_wire_host import format_wire_host

        lines.extend(("", *format_wire_host(report["host"])))
    return "\n".join(lines)


def _format_wire_body(report):
    from wairu.sessions.journal import format_elapsed_us

    mode = "Chat Completions SSE" if "done_frames" in report else "Chat Completions JSON"
    lines = [f"{mode} · {report['decoded_bytes']} decoded bytes · frames {report['frames']}"]
    if report["content_encoding"] != "identity":
        lines.append(f"HTTP body · {report['body_bytes']} bytes · {report['content_encoding']}")
    if report["body_state"] == "prefix":
        outcome = report.get("outcome", "unavailable")
        gap = f" · {report['gap'].replace('_', ' ')}" if report.get("gap") else ""
        lines.append(f"HTTP transport · {outcome} · retained prefix{gap}")
    lines.append(f"Usage {report['usage_frames']} · errors {report['error_frames']} · malformed {report['malformed_frames']}")
    if "done_frames" in report:
        lines.append(f"Done markers {report['done_frames']} · after done {report['after_done']} · "
                     f"unfinished event {'yes' if report['unfinished_event'] else 'no'}")
        if count := report["sse_comment_lines"]:
            lines.append(f"SSE comment lines · {count:,}")
    elif count := report["leading_json_whitespace_bytes"]:
        lines.append(f"Leading JSON whitespace · {count:,} bytes")
    if timing := report.get("response_timing"):
        for key, label in (
            ("first_json_byte", "First JSON byte"),
            ("first_sse_data", "First complete SSE data event"),
            ("first_sse_payload", "First complete assistant payload"),
            ("first_sse_text", "First complete text delta"),
        ):
            if interval := timing.get(key):
                after, by = (format_elapsed_us(interval[name] // 1_000) for name in ("after_ns", "by_ns"))
                lines.append(f"{label} · after {after}, by {by} from HTTP request")
    for choice in report["choices"]:
        lines.append(f"Choice {choice['index']} · {choice['finish_reason'] or 'no finish'} · "
                     f"{choice['content_bytes']} text bytes · {choice['reasoning_bytes']} reasoning bytes")
        for tool in choice["tool_calls"]:
            lines.append(f"  Tool {tool['index']} · {tool['name'] or 'unnamed'} · "
                         f"{tool['argument_bytes']} argument bytes · {tool['arguments'].replace('_', ' ')}")
    return lines
