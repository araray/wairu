import gzip
import json
import zlib
from types import SimpleNamespace

import pytest

from wairu.sessions import trace_wire_response as wire


def test_wire_response_projects_interleaved_calls_and_distinguishes_stream_boundaries(tmp_path, monkeypatch):
    def choice(index, delta, reason=None):
        return {"index": index, "delta": delta, "finish_reason": reason}

    def tool(index, function, **fields):
        return {"index": index, "function": function, **fields}

    def event(*choices, **other):
        data = json.dumps({"choices": choices, **other}, ensure_ascii=False)
        # A data event may be split across SSE lines as well as HTTP fragments.
        return "event: completion\r\ndata: " + data.replace("[", "[\r\ndata: ", 1) + "\r\n\r\n"

    response = (
        ": heartbeat\r\n\r\n"
        + event(choice(1, {"reasoning": "private thought", "tool_calls": [
            tool(0, {"name": "read_file_lines", "arguments": '{"path":"私'}, id="private-id"),
            tool(1, {"name": "private-tool", "arguments": '{"path":'}),
            tool(2, {"name": "glob", "arguments": "[0]"}),
            tool(3, {"name": "grep"}),
        ]}), choice(0, {"content": "é"}))
        + event(choice(1, {"tool_calls": [tool(0, {"arguments": '密"}'})]}, "length"))
        + event(choice(0, {}, "stop"), usage={"total_tokens": 12})
        + "data: broken-json\r\n\r\n"
        + event(choice(1, {}, "error"), error={"message": "private failure"})
        + "data: [DONE]\r\n\r\n"
        + "data: trailing unfinished event"
    ).encode()
    data = gzip.compress(response)
    path = tmp_path / "capture.jsonl"

    def load(*args, **kwargs):
        assert args == (path, "2", 1, "response") and kwargs == {
            "require_transport": True, "include_response_timing": True,
        }
        return {"attempt": 2, "exchange": 1, "state": "complete", "expires_at": float("inf"),
                "content_encoding": "gzip", "outcome": "eof"}, data

    monkeypatch.setattr(wire, "_load_http_body", load)
    report = wire.inspect_wire_response(path, "2.1")
    assert report["body_bytes"] == len(data) and report["decoded_bytes"] == len(response)
    assert report["body_state"] == "complete" and report["outcome"] == "eof"
    assert report["format"] == "chat_completions_sse"
    assert report["done_frames"] == 1 and report["after_done"] == 0 and report["unfinished_event"]
    assert (report["usage_frames"], report["malformed_frames"], report["error_frames"]) == (1, 1, 1)
    assert report["sse_comment_lines"] == 1 and "response_timing" not in report
    first, second = report["choices"]
    assert first["index"] == 1 and first["finish_reason"] == "error" and first["finish_count"] == 2
    assert first["reasoning_bytes"] == len("private thought")
    assert second["index"] == 0 and second["finish_reason"] == "stop" and second["content_bytes"] == 2
    assert [row["arguments"] for row in first["tool_calls"]] == ["object", "invalid_json", "non_object", "missing"]
    call = first["tool_calls"][0]
    assert call["argument_bytes"] == len('{"path":"秘密"}'.encode()) and call["id_present"]
    assert (call["first_frame"], call["last_frame"], call["fragments"]) == (1, 2, 2)
    assert first["tool_calls"][1]["name"] == "custom_tool"
    for rendered in (json.dumps(report, ensure_ascii=False), wire.format_wire_response(report)):
        assert all(secret not in rendered for secret in ("秘密", "private", "trailing unfinished event"))


def test_wire_response_checks_bounds_encoding_and_expiry(tmp_path, monkeypatch):
    path = tmp_path / "capture.jsonl"
    data = b""
    receipt = {"attempt": 1, "exchange": 1, "state": "prefix", "expires_at": 10, "content_encoding": "gzip"}
    monkeypatch.setattr(wire, "_load_http_body", lambda *_args, **_kwargs: (receipt, data))
    monkeypatch.setattr(wire, "time", SimpleNamespace(time=lambda: 5))
    assert wire.inspect_wire_response(path, "1.1")["state"] == "prefix"
    receipt["content_encoding"] = "identity"
    data = b'data: {"choices":[{"index":0,"delta":{"content":"visible"}}]}\n\ndata: incomplete'
    report = wire.inspect_wire_response(path, "1.1")
    assert report["state"] == "readable" and report["body_state"] == "prefix"
    assert report["unfinished_event"] and report["done_frames"] == 0
    assert report["choices"][0]["content_bytes"] == 7
    receipt["state"] = "complete"
    receipt["content_encoding"] = "deflate"
    raw = b'{"choices":[{"message":{"content":"visible"},"finish_reason":"stop"}]}'
    data = zlib.compress(raw)
    assert wire.inspect_wire_response(path, "1.1")["choices"][0]["content_bytes"] == 7
    receipt["content_encoding"] = "gzip"
    data = gzip.compress(b"x" * 4096)
    monkeypatch.setattr(wire, "_MAX_DECODED", 100)
    assert wire.inspect_wire_response(path, "1.1")["state"] == "observation_limit"
    data = gzip.compress(b"{}")[:-4]
    assert wire.inspect_wire_response(path, "1.1")["state"] == "invalid_encoding"
    receipt["content_encoding"] = "br"
    assert wire.inspect_wire_response(path, "1.1")["state"] == "unsupported_encoding"
    monkeypatch.setattr(wire, "time", SimpleNamespace(time=lambda: 10))
    report = wire.inspect_wire_response(path, "1.1")
    assert report["state"] == "expired" and "body_bytes" not in report


@pytest.mark.parametrize("encoding", ["identity", "gzip", "gzip-members", "deflate", "raw-deflate"])
@pytest.mark.parametrize("streamed", [False, True], ids=["json", "sse"])
def test_wire_response_separates_transport_progress_from_payload_arrival(tmp_path, monkeypatch, encoding, streamed):
    if streamed:
        chunks = [
            b": private keepalive\r\n\r\n",
            b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\r\n\r\n',
            b'data: {"choices":[{"index":0,"delta":{"reasoning":"private reason"}}]}\r\n\r\n',
            'data: {"choices":[{"index":0,"delta":{"content":"é"}}]}\r\n'.encode(),
            b"\r\ndata: [DONE]\r\n\r\n",
        ]
    else:
        chunks = [b"\xef\xbb\xbf \r\n ", b" \t", b"{",
                  '{"choices":[{"message":{"content":"é"}}]}'.encode()[1:], b"\n"]
    if encoding == "identity":
        encoded = chunks
    elif encoding == "gzip-members":
        encoded = [gzip.compress(chunk) + b"\0" for chunk in chunks]
    else:
        window = {"gzip": 31, "deflate": 15, "raw-deflate": -15}[encoding]
        compressor = zlib.compressobj(wbits=window)
        encoded = [compressor.compress(chunk) + compressor.flush(zlib.Z_SYNC_FLUSH) for chunk in chunks]
        encoded[-1] += compressor.flush()
    positions = [sum(map(len, encoded[:index])) for index in range(1, len(encoded) + 1)]
    receipt = {
        "attempt": 1, "exchange": 1, "state": "complete", "expires_at": float("inf"),
        "content_encoding": encoding.replace("-members", "").removeprefix("raw-"),
        "response_clock": {"request_ns": 100, "headers_ns": 105,
                           "samples": list(zip(positions, [110, 150, 190, 200, 210], strict=True))},
    }
    monkeypatch.setattr(wire, "_load_http_body", lambda *_args, **_kwargs: (receipt, b"".join(encoded)))
    report = wire.inspect_wire_response(tmp_path / "capture.jsonl", "1.1")
    assert report["state"] == "readable"
    if streamed:
        assert report["sse_comment_lines"] == 1 and report["response_timing"] == {
            "clock": "http_request", "samples": 5,
            "first_sse_data": {"after_ns": 10, "by_ns": 50},
            "first_sse_payload": {"after_ns": 50, "by_ns": 90},
            "first_sse_text": {"after_ns": 100, "by_ns": 110},
        }
    else:
        assert report["leading_json_whitespace_bytes"] == 6 and report["response_timing"] == {
            "clock": "http_request", "samples": 5, "first_json_byte": {"after_ns": 50, "by_ns": 90},
        }
    assert "private" not in json.dumps(report)
