"""Project workspace coordinates and exception names from a failed verifier."""

import re
from functools import partial
from pathlib import Path, PurePosixPath

from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.session_redaction import redact_known_secrets

PYTHON_FAILURE_SITES = "python_failure_sites"
MAX_PYTHON_FAILURE_SITES = 6
_PATH = r"(?:[A-Za-z]:[/\\])?[^:\r\n]{1,256}?\.(?:py|pyw)"
_LINE = r"[1-9][0-9]{0,7}"
_EXCEPTION = r"(?:[A-Za-z_][A-Za-z0-9_]{0,48}\.){0,3}(?:[A-Za-z_][A-Za-z0-9_]{0,48})?(?:Error|Exception|Warning|Exit)"
_SITE = re.compile(rf"^(?P<path>{_PATH}):(?P<line>{_LINE}):\s+(?P<exception>{_EXCEPTION})\s*$")
_FRAME = re.compile(rf"^(?P<path>{_PATH}):(?P<line>{_LINE}):\s+in .+$")
_TRACE_FRAME = re.compile(rf'^  File "(?P<path>{_PATH})", line (?P<line>{_LINE})(?:, in .+)?$')
_PYTEST_ERROR = re.compile(rf"^E\s+(?P<exception>{_EXCEPTION})(?:: (?P<message>.*))?\s*$")
_TRACE_ERROR = re.compile(rf"^(?P<exception>{_EXCEPTION})(?:: (?P<message>.*))?\s*$")
_TEST_BOUNDARY = re.compile(r"^_{3,}\s+\S.*\s+_{3,}\s*$")
_IDENT = r"[A-Za-z_][A-Za-z0-9_]{0,63}"
_SYMBOLS = {
    "AttributeError": re.compile(rf"^.* has no attribute '(?P<symbol>{_IDENT})'$"),
    "NameError": re.compile(rf"^name '(?P<symbol>{_IDENT})' is not defined$"),
    "TypeError": re.compile(rf"^.* got an unexpected keyword argument '(?P<symbol>{_IDENT})'$"),
}
_PATH_TEXT = re.compile(r"[A-Za-z0-9_./ +,@-]{1,256}\Z")
_ENV_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_PYTHON = re.compile(r"(?:py|python(?:3(?:\.[0-9]+)?)?|pytest)(?:\.exe)?\Z")


def python_verifier_site_fields(protocol):
    enabled = protocol.get("python_verifier_sites", True)
    if type(enabled) is not bool:
        raise ValueError("[wairu.protocol].python_verifier_sites must be a boolean.")
    return {"python_verifier_sites": True} if enabled else {}


def observes_python_verifier(turn, step, call):
    if turn.opened.get("python_verifier_sites") is not True:
        return False
    from wairu.sessions.local_process import valid_output_tail_lines
    from wairu.sessions.required_check import matches_scoped_verifier_call, matches_turn_verifier_call

    if matches_turn_verifier_call(turn, step, call) or matches_scoped_verifier_call(turn.opened, call):
        return True
    # An ordinary check can set a display tail while keeping the execution arguments unchanged.
    if (step == getattr(turn, "check_reminder_step", None) or step in getattr(turn, "checkpoints", ())
            or {"required_check_timeout", "required_check_tail_lines"} & turn.opened.keys()):
        return False
    arguments = call["arguments"].copy()
    if not valid_output_tail_lines(arguments.pop("output_tail_lines", None)):
        return False
    return matches_turn_verifier_call(turn, step, {**call, "arguments": arguments})


def python_verifier_diagnostics(turn, step, call, allowed_dirs):
    if observes_python_verifier(turn, step, call):
        return partial(retain_python_failure_sites, command=call["arguments"]["command"],
                       workspace=turn.workspace, allowed_dirs=allowed_dirs)
    return None


def _valid_path(path):
    if not isinstance(path, str) or not _PATH_TEXT.fullmatch(path):
        return False
    parsed = PurePosixPath(path)
    return (not parsed.is_absolute() and parsed.as_posix() == path and parsed.suffix in (".py", ".pyw")
            and not any(part in ("..", ".git") for part in parsed.parts)
            and all(redact_known_secrets(part) == part for part in parsed.parts))


def _resolve(raw, root, allowed_dirs, allow_relative):
    candidate = Path(raw)
    if not candidate.is_absolute():
        if not allow_relative or not _valid_path(raw.replace("\\", "/")):
            return None
        candidate = root / candidate
    if not candidate.is_relative_to(root):
        return None
    try:
        path = resolve_workspace_path(str(candidate), allowed_dirs)
        if path != candidate or not path.is_file():
            return None
        relative = path.relative_to(root).as_posix()
    except (OSError, ValueError, RuntimeError):
        return None
    return relative if _valid_path(relative) else None


def _relative_paths(command):
    from wairu.sessions.test_output import _literal_words

    program = next((word for word in _literal_words(command) if not _ENV_ASSIGNMENT.match(word)), "")
    return bool(_PYTHON.fullmatch(Path(program).name))


def _symbol(exception, message):
    if pattern := _SYMBOLS.get(exception.rsplit(".", 1)[-1]):
        if match := pattern.fullmatch(message or ""):
            value = match["symbol"]
            # Do not carry opaque identifiers or likely secrets from exception messages.
            if len(value) < 32 and redact_known_secrets(value) == value:
                return value
    return None


def _sites(text, resolve):
    """Prefer a pytest terminal location to the last frame before the exception."""
    frame = error = None
    traceback = False
    for line in text.splitlines():
        if line.startswith("=") and " short test summary info " in line:
            break
        if line == "Traceback (most recent call last):" or _TEST_BOUNDARY.fullmatch(line):
            if error and frame:
                yield "workspace_frame", frame, error["exception"], _symbol(error["exception"], error["message"])
            frame = error = None
            traceback = line.startswith("Traceback")
        elif site := _SITE.fullmatch(line):
            exception = site["exception"]
            symbol = _symbol(exception, error["message"]) if error and error["exception"] == exception else None
            if path := resolve(site["path"]):
                yield "reported_site", (path, int(site["line"])), exception, symbol
            elif frame:
                yield "workspace_frame", frame, exception, symbol
            frame = error = None
        elif call := _FRAME.fullmatch(line) or (traceback and _TRACE_FRAME.fullmatch(line)):
            if error and frame:
                yield "workspace_frame", frame, error["exception"], _symbol(error["exception"], error["message"])
                frame = None
            error = None
            if path := resolve(call["path"]):
                frame = path, int(call["line"])
        elif caught := _PYTEST_ERROR.fullmatch(line) or (traceback and _TRACE_ERROR.fullmatch(line)):
            error = caught
    if error and frame:
        yield "workspace_frame", frame, error["exception"], _symbol(error["exception"], error["message"])


def retain_python_failure_sites(payload, command, workspace, allowed_dirs, *, prefixes=None, tails=None):
    """Keep a bounded advisory projection. No raw exception messages or outside paths are retained."""
    if type(payload.get("returncode")) is not int or payload["returncode"] <= 0 or payload.get("timed_out") is not False:
        return payload
    from llmcore.bridge.redact import redact

    root, allow_relative = Path(workspace), _relative_paths(command)
    explicit, frames, resolved = {}, {}, {}

    def resolve(raw):
        if raw not in resolved:
            path = _resolve(raw, root, allowed_dirs, allow_relative)
            resolved[raw] = path if path and all(redact(part) == part for part in PurePosixPath(path).parts) else None
        return resolved[raw]

    for stream in ("stderr", "stdout"):
        samples = ((prefixes or {}).get(stream), (tails or {}).get(stream) or payload.get(stream))
        for text in samples:
            if not isinstance(text, str) or not text:
                continue
            for kind, (path, line), exception, symbol in _sites(text, resolve):
                if redact(exception) != exception:
                    continue
                if symbol and redact(symbol) != symbol:
                    symbol = None
                sites = explicit if kind == "reported_site" else frames
                key = path, line, exception
                if key not in sites or symbol:
                    sites[key] = {"path": path, "line": line, "exception": exception, "kind": kind,
                                  **({"symbol": symbol} if symbol else {})}
    rows = [*explicit.values(), *(row for key, row in frames.items() if key not in explicit)]
    return {**payload, PYTHON_FAILURE_SITES: rows[:MAX_PYTHON_FAILURE_SITES]} if rows else payload


def valid_python_failure_sites(rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_PYTHON_FAILURE_SITES:
        return False
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or row.keys() not in (
            {"path", "line", "exception", "kind"}, {"path", "line", "exception", "kind", "symbol"},
        ) or not _valid_path(row["path"]) or type(row["line"]) is not int or not 1 <= row["line"] < 10**8
                or row["kind"] not in ("reported_site", "workspace_frame")
                or not isinstance(row["exception"], str) or not re.fullmatch(_EXCEPTION, row["exception"])
                or redact_known_secrets(row["exception"]) != row["exception"]):
            return False
        if "symbol" in row and (not isinstance(symbol := row["symbol"], str) or len(symbol) >= 32
                                or not re.fullmatch(_IDENT, symbol) or redact_known_secrets(symbol) != symbol):
            return False
        key = row["path"], row["line"], row["exception"]
        if key in seen:
            return False
        seen.add(key)
    return True
