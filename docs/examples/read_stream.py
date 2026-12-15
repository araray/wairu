"""Inspect one Wairu JSONL invocation on stdin, without contacting a provider."""

import json
import sys


def read_result(lines):
    terminal = None
    turn = None
    for number, line in enumerate(lines, 1):
        if terminal is not None:
            raise ValueError("More data after the terminal result")
        try:
            frame = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"Invalid JSON on line {number}") from exc
        if not isinstance(frame, dict) or frame.get("version") != 1:
            raise ValueError(f"Unsupported frame on line {number}")
        if frame.get("seq") != number:
            raise ValueError(f"Expected frame {number} (one invocation per file)")
        kind = frame.get("type")
        if not isinstance(kind, str) or (number == 1) != (kind == "start"):
            raise ValueError(f"Invalid stream boundary on line {number}")
        if frame.get("turn_id") is not None:
            if turn is not None and turn != frame["turn_id"]:
                raise ValueError("Turn changed during one invocation")
            turn = frame["turn_id"]
        if kind == "result":
            terminal = frame
    if terminal is None:
        raise ValueError(f"No result frame. Inspect the recorded turn {turn or 'if available'}.")
    code = terminal.get("exit_code")
    status = terminal.get("status")
    if type(code) is not int or not 0 <= code <= 255 or not isinstance(status, str):
        raise ValueError("Result lacks a valid exit code or status")
    if (code == 0) != (status == "ok"):
        raise ValueError("Inconsistent result status and exit code")
    summary = {"turn_id": turn, "status": status, "exit_code": code}
    for key in ("state", "replayed"):
        if key in terminal:
            summary[key] = terminal[key]
    payload = terminal.get("result")
    if isinstance(payload, dict):
        for key in ("required_edits", "required_check", "response_validation"):
            if isinstance(payload.get(key), dict):
                summary[key] = payload[key].get("status")
    return summary


if __name__ == "__main__":
    try:
        result = read_result(sys.stdin.buffer)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(65)
    print(json.dumps(result))
    sys.exit(result["exit_code"])
