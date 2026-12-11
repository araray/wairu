"""Locate RFC 6901 JSON values without reserializing the source bytes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_WHITESPACE = re.compile(rb"[ \t\r\n]*")
_STRING = re.compile(rb'"(?:[^"\\\x00-\x1f]++|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*+"')
_SCALAR = re.compile(rb"true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_MAX_DEPTH = 128


@dataclass(frozen=True)
class JsonPointer:
    text: str
    tokens: tuple[str, ...]

    @classmethod
    def parse(cls, value: str) -> JsonPointer:
        if (len(value.encode()) > 2048 or (value and not value.startswith("/"))
                or re.search(r"~(?![01])", value)):
            raise ValueError("Use an RFC 6901 JSON Pointer of at most 2048 UTF-8 bytes")
        tokens = tuple(part.replace("~1", "/").replace("~0", "~") for part in value.split("/")[1:])
        return cls(value, tokens)


class JsonSelectionError(ValueError):
    def __init__(self, message: str, status: str = "unverifiable") -> None:
        super().__init__(message)
        self.status = status


def locate_json_values(content: bytes | bytearray, pointers: list[JsonPointer], *, stop=None) -> dict:
    """Return half-open byte ranges for selected values in validated UTF-8 JSON."""
    requests = {}
    for pointer in pointers:
        node = requests
        for token in pointer.tokens:
            node = node.setdefault(token, {})
        node[None] = pointer
    return _JsonRanges(content, stop).scan(requests)


class _JsonRanges:
    def __init__(self, content: bytes | bytearray, stop) -> None:
        self.content = content
        self.stop = stop
        self.ranges = {}

    def scan(self, requests: dict) -> dict:
        end = self._value(0, requests, 0)
        if self._skip(end) != len(self.content):
            raise JsonSelectionError("Expected a single valid JSON document")
        return self.ranges

    def _skip(self, start: int) -> int:
        return _WHITESPACE.match(self.content, start).end()

    def _string_end(self, start: int) -> int:
        match = _STRING.match(self.content, start)
        if match is None:
            raise JsonSelectionError("Expected a valid JSON string")
        return match.end()

    def _value(self, start: int, node: dict, depth: int) -> int:
        if self.stop is not None and self.stop.is_set():
            raise InterruptedError("JSON evidence selection cancelled")
        if depth > _MAX_DEPTH:
            raise JsonSelectionError(f"JSON evidence exceeds {_MAX_DEPTH} levels of nesting")
        start = self._skip(start)
        first = self.content[start:start + 1]
        if first in (b"{", b"["):
            end = self._container(start, node, depth, object_value=first == b"{")
        elif first == b'"':
            end = self._string_end(start)
        elif match := _SCALAR.match(self.content, start):
            end = match.end()
        else:
            raise JsonSelectionError("Expected a valid JSON value")
        if None in node:
            self.ranges[node[None]] = (start, end)
        return end

    def _container(self, start: int, node: dict, depth: int, *, object_value: bool) -> int:
        closer = b"}" if object_value else b"]"
        pos = self._skip(start + 1)
        if self.content[pos:pos + 1] == closer:
            return pos + 1
        seen, index = set(), 0
        while True:
            if object_value:
                end = self._string_end(pos)
                key = json.loads(self.content[pos:end].decode("utf-8"))
                if key in seen:
                    raise JsonSelectionError("JSON evidence contains a duplicate object key")
                seen.add(key)
                pos = self._skip(end)
                if self.content[pos:pos + 1] != b":":
                    raise JsonSelectionError("Expected a colon after a JSON object key")
                pos += 1
            else:
                key = str(index)
                index += 1
            pos = self._skip(self._value(pos, node.get(key, {}), depth + 1))
            separator = self.content[pos:pos + 1]
            if separator == closer:
                return pos + 1
            if separator != b",":
                raise JsonSelectionError("Expected a comma or the end of a JSON container")
            pos = self._skip(pos + 1)
