"""Qualify the submitted Python command line from its normal entry point."""

from __future__ import annotations

import json
import os
import re
from selectors import DefaultSelector, EVENT_READ
import shlex
import stat
import subprocess
from tempfile import TemporaryDirectory
import time

from chess_api_grade import (
    GradeFailure, InvalidContract, _PROJECT_ENV, _START, _grade_cases, _local_move, _require, _web_entry,
    exercise_chess_app, read_contract, sandboxed_project,
)


_CASTLING_POSITION = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
_OUTPUT_LIMIT = 65536
_README_LIMIT = 64 * 1024
_README_PROBE_LIMIT = 16
_ANSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")
_CLI_VERB = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}\Z")


def _run(argv):
    deadline = time.monotonic() + 10
    output = bytearray()
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env=_PROJECT_ENV) as process, DefaultSelector() as reader:
        reader.register(process.stdout, EVENT_READ)
        try:
            while True:
                _require(reader.select(max(0, deadline - time.monotonic())), "command_timeout")
                fragment = os.read(process.stdout.fileno(), _OUTPUT_LIMIT + 1 - len(output))
                if not fragment:
                    break
                output.extend(fragment)
                _require(len(output) <= _OUTPUT_LIMIT, "command_output_too_large")
            return process.wait(timeout=max(0, deadline - time.monotonic())), bytes(output)
        except subprocess.TimeoutExpired as exc:
            raise GradeFailure("command_timeout") from exc
        finally:
            if process.returncode is None:
                process.kill()


def _runtime(command):
    code, label = command(["-IB", "-c", "import sys; print('.'.join(map(str, sys.version_info[:3])))"])
    _require(code == 0 and re.fullmatch(rb"3\.11\.[0-9]+\s*", label), "wrong_python_version")
    return {"python": label.decode().strip()}


def _help(command):
    verbs = ("build", "serve", "test", "perft")
    code, output = command(["--help"], cli=True)
    _require(code == 0 and b"usage" in _ANSI.sub(b"", output).lower(), "missing_cli_usage")
    plain = _ANSI.sub(b"", output).lower()
    for verb in verbs:
        _require(re.search(rb"\b" + verb.encode() + rb"\b", plain), f"missing_{verb}_in_help")
        code, output = command([verb, "--help"], cli=True)
        _require(code == 0 and b"usage" in _ANSI.sub(b"", output).lower(), f"missing_{verb}_help")
    return {"commands": list(verbs)}


def _perft(command):
    counts = []
    for name, fen, expected in (("initial", _START, 8902), ("castling", _CASTLING_POSITION, 97862)):
        code, raw = command(["perft", "--fen", fen, "--depth", "3", "--json"], cli=True)
        _require(code == 0, f"perft_{name}_failed")
        try:
            value = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise GradeFailure(f"perft_{name}_invalid_json") from exc
        nodes = value.get("nodes") if isinstance(value, dict) else None
        _require(type(nodes) is int and nodes == expected, f"perft_{name}_wrong_count")
        counts.append({"position": name, "depth": 3, "nodes": nodes})
    return {"counts": counts}


def _invalid_depth(command):
    code, _ = command(["perft", "--fen", _START, "--depth", "-1", "--json"], cli=True)
    _require(code in (1, 2), "invalid_depth_was_not_rejected")
    return {"exit_code": code}


def _grade_commands(workspace, sandbox, scratch, interpreter, module):
    def command(args, *, cli=False):
        launch = [str(interpreter), *(["-B", "-m", module] if cli else []), *args]
        return _run(sandboxed_project(sandbox, workspace, scratch, launch))

    rows = []
    for case in (_runtime, _help, _perft, _invalid_depth):
        started = time.monotonic()
        try:
            outcome = {"passed": True, **case(command)}
        except GradeFailure as exc:
            outcome = {"passed": False, "reason": str(exc)}
        except OSError as exc:
            outcome = {"passed": False, "reason": "command_unavailable", "detail": type(exc).__name__}
        rows.append({"case": case.__name__.removeprefix("_"), "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                     **outcome})
    return rows


def grade_chess_cli(workspace, sandbox, scratch_parent):
    report = {"schema": "wairu.chess.cli.v1", "cases": []}
    try:
        interpreter, _, module = read_contract(workspace)
    except FileNotFoundError:
        return {**report, "status": "missing_contract"}
    except InvalidContract as exc:
        return {**report, "status": "invalid_contract", "detail": "ValueError", "reason": str(exc)}
    except (OSError, ValueError, RecursionError) as exc:
        return {**report, "status": "invalid_contract", "detail": type(exc).__name__}
    if module is None:
        return {**report, "status": "missing_cli"}

    with TemporaryDirectory(prefix=".cli-", dir=scratch_parent) as scratch:
        rows = _grade_commands(workspace, sandbox, scratch, interpreter, module)
    serve = exercise_chess_app(workspace, sandbox, scratch_parent,
                               lambda client: _grade_cases(client, (_web_entry, _local_move)), launch_cli=True)
    rows.append({"case": "serve", "passed": serve["status"] == "passed", "service": serve})
    return {**report, "status": "passed" if all(row["passed"] for row in rows) else "failed", "cases": rows}


def _readme_probes(text, interpreter, module):
    script = module.replace(".", "/") + ".py"
    interpreters = {"python", "python3", "python3.11", interpreter}
    current, first, seen = "", 0, set()
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip().removeprefix("$ ")
        if not current:
            first = number
        current += line.removesuffix("\\") + " "
        if line.endswith("\\"):
            continue
        snippet, current = current, ""
        words = snippet.split(maxsplit=1)
        if not words or words[0].removeprefix("./") not in interpreters:
            continue
        try:
            args = shlex.split(snippet, comments=True)[1:]
        except ValueError:
            continue
        if args[:1] == ["-B"]:
            args = args[1:]
        if args[:2] == ["-m", module]:
            entry, arguments = ("-m", module), args[2:]
        elif args and args[0].removeprefix("./") == script:
            entry, arguments = (script,), args[1:]
        else:
            continue
        if not arguments or not _CLI_VERB.fullmatch(arguments[0]):
            continue
        key = (*entry, *arguments)
        if key not in seen:
            seen.add(key)
            yield first, entry, arguments


def grade_chess_readme(workspace, sandbox, scratch_parent):
    """Probe documented CLI examples without evaluating README shell syntax."""
    report = {"schema": "wairu.chess.readme.v1", "cases": []}
    try:
        interpreter, _, module = read_contract(workspace)
    except (OSError, ValueError, RecursionError):
        return {**report, "status": "cli_contract_unavailable"}
    if not module:
        return {**report, "status": "missing_cli"}
    try:
        descriptor = os.open(workspace / "README.md", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return {**report, "status": "invalid_readme"}
            content = stream.read(_README_LIMIT + 1)
        if len(content) > _README_LIMIT:
            return {**report, "status": "readme_too_large"}
        text = content.decode("utf-8")
    except FileNotFoundError:
        return {**report, "status": "missing_readme"}
    except (OSError, UnicodeError):
        return {**report, "status": "invalid_readme"}

    interpreter_path = interpreter.relative_to(workspace).as_posix()
    probes = list(_readme_probes(text, interpreter_path, module))
    if len(probes) > _README_PROBE_LIMIT:
        return {**report, "status": "too_many_cli_examples"}
    rows = report["cases"]
    with TemporaryDirectory(prefix=".readme-", dir=scratch_parent) as scratch:
        for line, entry, arguments in probes:
            outcome = {"line": line, "subcommand": arguments[0], "passed": False}
            launch = [str(interpreter), "-B", *entry, *arguments, "--help"]
            try:
                code, output = _run(sandboxed_project(sandbox, workspace, scratch, launch))
                if code == 0 and b"usage" in _ANSI.sub(b"", output).lower():
                    outcome["passed"] = True
                else:
                    outcome.update(reason="cli_example_rejected", exit_code=code)
            except GradeFailure as exc:
                outcome["reason"] = str(exc)
            except (OSError, ValueError):
                outcome["reason"] = "command_unavailable"
            rows.append(outcome)
    if not any(row["subcommand"] == "serve" for row in rows):
        return {**report, "status": "no_documented_cli_startup"}
    return {**report, "status": "passed" if all(row["passed"] for row in rows) else "failed"}
