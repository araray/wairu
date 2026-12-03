"""Suggest native reads for a small, static subset of shell syntax."""

import re
import shlex
from pathlib import Path

from wairu.plugins.workspace import WORKSPACE_PATH_PREFIX, repeated_workspace_path, resolve_workspace_path

SOURCE_READ_ADVICE_VERSION = 3
CAT_ADVICE_VERSION = 2
SED_GREP_ADVICE_VERSION = 1
SOURCE_READ_SUGGESTED = "native_read_suggested"
_PAGE_LIMIT = 8
_RANGE_BATCH_SIZE = 4
_FILE = re.compile(r"(?:[./])?[A-Za-z0-9_.-][A-Za-z0-9_./ -]{0,255}\Z")
_ADDRESS = re.compile(r"([1-9][0-9]{0,7})(?:,([1-9][0-9]{0,7}))?p\Z")
_CONTEXT = re.compile(r"-([ABC])([0-9]{1,2})?\Z")
_READ_COMMANDS = frozenset({"grep", "ls", "head"})
_MISSING_PATH = re.compile(r"(grep|ls): (.+): No such file or directory\Z")


def _source_file(value):
    return bool(_FILE.fullmatch(value) and value != "." and not value.startswith("-")
                and not value.endswith("/") and ".." not in value.split("/"))


def _sed_ranges(arguments):
    if len(arguments) != 4 or arguments[:2] != ["sed", "-n"] or not _source_file(arguments[3]):
        return None
    ranges = []
    for address in arguments[2].split(";"):
        if not (match := _ADDRESS.fullmatch(address)) or len(ranges) == 4:
            return None
        first = int(match[1])
        last = int(match[2] or match[1])
        if not 0 <= last - first < 200:
            return None
        ranges.append({"path": arguments[3], "offset": first, "limit": last - first + 1, "max_chars": 4096})
    return ranges


def _cat_ranges(arguments):
    if not arguments or arguments[0] != "cat":
        return None
    paths = arguments[2:] if arguments[1:2] == ["--"] else arguments[1:]
    if not 1 <= len(paths) <= _PAGE_LIMIT or any(not _source_file(path) or path.startswith("/") for path in paths):
        return None
    return [{"path": path, "offset": 1, "limit": 200, "max_chars": 4096} for path in paths]


def _cat_calls(ranges, available):
    if "read_file_ranges" not in available:
        return [{"tool": "read_file_lines", "arguments": page} for page in ranges] if "read_file_lines" in available else []
    calls = []
    for start in range(0, len(ranges), _RANGE_BATCH_SIZE):
        batch = ranges[start:start + _RANGE_BATCH_SIZE]
        if len(batch) == 1 and "read_file_lines" in available:
            calls.append({"tool": "read_file_lines", "arguments": batch[0]})
        else:
            calls.append({"tool": "read_file_ranges", "arguments": {"ranges": batch}})
    return calls


def _ls_directories(arguments):
    if arguments[:1] != ["ls"]:
        return None
    index, include_hidden = 1, False
    while index < len(arguments) and arguments[index].startswith("-"):
        flag = arguments[index]
        index += 1
        if flag == "--":
            break
        if not re.fullmatch(r"-[aAl1]+", flag):
            return None
        include_hidden |= "a" in flag or "A" in flag
    paths = [path.rstrip("/") for path in arguments[index:]] or ["."]
    if len(paths) > _PAGE_LIMIT or any(
        path != "." and (not _source_file(path) or path.startswith("/")) for path in paths
    ):
        return None
    return [{"path": path, "include_hidden": include_hidden} for path in paths]


def _basic_pattern(pattern):
    branches = []
    for branch in pattern.split(r"\|"):
        pieces = []
        for token in re.findall(r"\\.|.", branch):
            if token in (r"\[", r"\]", r"\.", r"\*"):
                pieces.append(re.escape(token[1]))
            elif token in ("\\", "[", "]", "*", "^", "$") or token.startswith("\\"):
                return None
            else:
                pieces.append(token if token == "." else re.escape(token))
        if not pieces:
            return None
        branches.append("".join(pieces))
    return "|".join(branches)


def _grep_read(arguments):
    if len(arguments) < 3 or arguments[0] != "grep":
        return None
    if "|" in arguments:
        pipe = arguments.index("|")
        head = arguments[pipe + 1:]
        if head == ["head"]:
            cap = 10
        elif len(head) == 2 and head[0] == "head" and (match := re.fullmatch(r"-([1-9][0-9]?)", head[1])):
            cap = int(match[1])
        elif len(head) == 3 and head[:2] == ["head", "-n"] and re.fullmatch(r"[1-9][0-9]?", head[2]):
            cap = int(head[2])
        else:
            return None
        arguments = arguments[:pipe]
    else:
        cap = 20
        pipe = None
    options = iter(arguments[1:-2])
    settings = {}
    literal = False
    for option in options:
        if option == "-n":
            continue
        if option in {"-F", "-nF", "-Fn"}:
            literal = True
            continue
        if not (match := _CONTEXT.fullmatch(option)) or pipe is not None:
            return None
        count = match[2] or next(options, "")
        if not re.fullmatch(r"[0-9]{1,2}", count) or int(count) > 24:
            return None
        if match[1] in "BC":
            settings["before"] = int(count)
        if match[1] in "AC":
            settings["after"] = int(count)
    if len(arguments) < 3:
        return None
    pattern, path = arguments[-2:]
    if not _source_file(path) or not pattern or pattern.startswith("-") or len(pattern) > 256:
        return None
    native = re.escape(pattern) if literal else _basic_pattern(pattern)
    if not native:
        return None
    return {"pattern": native, "path": path, "max_results": cap, **settings}


def _literal_tokens(command):
    if not isinstance(command, str) or not 0 < len(command) <= 2048:
        return None
    if any(ord(character) < 32 or character in "`$#" for character in command):
        return None
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        return None


def shell_workspace_feedback(command, payload, root: Path, allowed_dirs: list[str]):
    """Add checked path hints to a failed local shell read's existing result."""
    if type(payload.get("returncode")) is not int or payload["returncode"] <= 0 or payload.get("timed_out"):
        return payload
    stderr = payload.get("stderr")
    if not isinstance(stderr, str) or "No such file or directory" not in stderr:
        return payload
    if not (tokens := _literal_tokens(command)):
        return payload

    operands, statement = {}, []
    for token in (*tokens, ";"):
        if token in {"|", ";", "&&"}:
            if not statement or statement[0] not in _READ_COMMANDS:
                return payload
            operands.setdefault(statement[0], set()).update(statement[1:])
            statement = []
        elif re.fullmatch(r"[();<>|&]+", token):
            return payload
        else:
            statement.append(token)

    def resolve(path):
        return resolve_workspace_path(str(root / path), allowed_dirs)

    suggestions = {}
    for line in stderr[-8192:].splitlines():
        if not (match := _MISSING_PATH.fullmatch(line)):
            continue
        program, path = match.groups()
        if program == "ls":
            if not path.startswith("cannot access "):
                continue
            path = path.removeprefix("cannot access ")
        path = path if path in operands.get(program, ()) else path.strip("'\"")
        if path in suggestions or path not in operands.get(program, ()) or not _source_file(path):
            continue
        if (relative := repeated_workspace_path(path, resolve)) is not None:
            suggestions[path] = relative
            if len(suggestions) == _PAGE_LIMIT:
                break
    if not suggestions:
        return payload
    return {
        "error_code": WORKSPACE_PATH_PREFIX,
        "workspace_path_hints": [{"path": path, "suggested_path": relative} for path, relative in suggestions.items()],
        "path_guidance": "The shell started inside the active workspace. Use the suggested relative paths in a new tool call.",
        **payload,
    }


def source_read_calls(command, available, *, version=SOURCE_READ_ADVICE_VERSION):
    """Return advice only when every statement is a recognized source read or label."""
    if (tokens := _literal_tokens(command)) is None:
        return None
    if any(token not in {";", "|"} and re.fullmatch(r"[();<>|&]+", token) for token in tokens):
        return None
    calls, statement = [], []
    pages = 0
    for token in (*tokens, ";"):
        if token != ";":
            statement.append(token)
            continue
        if statement == ["echo", "---"]:
            statement = []
            continue
        if ranges := _sed_ranges(statement):
            pages += len(ranges)
            if len(ranges) > 1 and "read_file_ranges" in available:
                calls.append({"tool": "read_file_ranges", "arguments": {"ranges": ranges}})
            elif "read_file_lines" in available:
                calls.extend({"tool": "read_file_lines", "arguments": item} for item in ranges)
            else:
                return None
        elif "grep" in available and (arguments := _grep_read(statement)):
            pages += 1
            calls.append({"tool": "grep", "arguments": arguments})
        elif version >= CAT_ADVICE_VERSION and (ranges := _cat_ranges(statement)):
            pages += len(ranges)
            if not (reads := _cat_calls(ranges, available)):
                return None
            calls.extend(reads)
        elif version == SOURCE_READ_ADVICE_VERSION and "list_dir" in available and (paths := _ls_directories(statement)):
            pages += len(paths)
            calls.extend({"tool": "list_dir", "arguments": path} for path in paths)
        else:
            return None
        if (pages > _PAGE_LIMIT if version >= CAT_ADVICE_VERSION else len(calls) > 4):
            return None
        statement = []
    return calls or None
