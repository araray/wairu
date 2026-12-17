"""Read workspace include paths from a selected compile command without running it."""

from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from threading import Event

from wairu.plugins.lexical_search import SearchBudget, snapshot_text
from wairu.plugins.text_edits import byte_revision

_MAX_DATABASE_BYTES = 4 * 1024 * 1024
_MAX_COMMANDS = 16384
_MAX_ARGUMENTS = 2048
_MAX_ROOTS = 16
_EXCLUDED_PARTS = frozenset({".git", ".hg", ".svn"})
_REVISION = re.compile(r"sha256:[a-f0-9]{64}")
_DRIVER = re.compile(r"(?:[A-Za-z0-9_.+-]+-)?(?:clang(?:\+\+)?|gcc|g\+\+|c\+\+|cc)(?:-[0-9.]+)?(?:\.exe)?")
_INCLUDE_FLAGS = {"-iquote": "quote", "-isystem": "system", "-I": "user", "--include-directory": "user"}
_UNSUPPORTED = (
    "-I-", "-idirafter", "--include-directory-after", "-iprefix", "-iwithprefix", "--include-with-prefix",
    "-imultilib", "-imultiarch", "-isysroot", "--sysroot", "-iframework", "-F", "-imsvc",
    "-working-directory", "-Xclang", "-Xpreprocessor", "-Wp,", "-B", "--gcc-toolchain", "--config",
)


class CompilationDatabaseError(ValueError):
    """The selected build entry cannot substantiate workspace header lookup."""


@dataclass(frozen=True)
class CppCompilation:
    database: Path
    revision: str
    unit: Path
    include_roots: tuple[Path, ...]
    quote_roots: tuple[Path, ...]

    def reference(self) -> dict[str, str]:
        return {"path": self.database.as_posix(), "revision": self.revision, "unit": self.unit.as_posix()}


def _relative_path(value) -> Path:
    if not isinstance(value, str) or not 1 <= len(value) <= 1024 or not value.isprintable() or "\\" in value or ":" in value:
        raise CompilationDatabaseError("cpp_compilation_path_invalid")
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or path.as_posix() != value or (
        ".." in path.parts or _EXCLUDED_PARTS.intersection(path.parts)
    ):
        raise CompilationDatabaseError("cpp_compilation_path_invalid")
    return Path(path)


def parse_compilation_reference(reference) -> tuple[Path, str, Path] | None:
    if not isinstance(reference, dict) or reference.keys() != {"path", "revision", "unit"}:
        return None
    revision = reference["revision"]
    if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        return None
    try:
        return _relative_path(reference["path"]), revision, _relative_path(reference["unit"])
    except CompilationDatabaseError:
        return None


def _within_scope(path: Path, checkout: Path, roots: list[Path]) -> bool:
    return (path.is_relative_to(checkout) and not _EXCLUDED_PARTS.intersection(path.relative_to(checkout).parts)
            and any(path.is_relative_to(root) for root in roots))


def _read_database(checkout, relative, roots, stop) -> bytes:
    path = checkout / relative
    if not _within_scope(path, checkout, roots):
        raise CompilationDatabaseError("cpp_compilation_database_outside_scope")
    try:
        return snapshot_text(path, _MAX_DATABASE_BYTES, stop)
    except (OSError, RuntimeError, ValueError) as exc:
        raise CompilationDatabaseError("cpp_compilation_database_unavailable") from exc


def compilation_reference_is_current(
    checkout: Path, reference, roots: list[Path], *, stop=None, include_roots=None, quote_roots=None,
) -> bool:
    parsed = parse_compilation_reference(reference)
    if parsed is None:
        return False
    path, revision, unit = parsed
    unit_path = checkout / unit
    if not _within_scope(unit_path, checkout, roots):
        return False
    try:
        if unit_path.resolve(strict=True) != unit_path or not unit_path.is_file():
            return False
        data = _read_database(checkout, path, roots, stop or Event())
        if byte_revision(data) != revision:
            return False
        if include_roots is None:
            return True
        includes, quotes = _command_roots(data, checkout, unit_path, roots)
        return [root.relative_to(checkout).as_posix() for root in includes] == include_roots and (
            quote_roots is None or [root.relative_to(checkout).as_posix() for root in quotes] == quote_roots
        )
    except (CompilationDatabaseError, OSError, RuntimeError):
        return False


def _argv(entry: dict) -> list[str]:
    if "arguments" in entry:
        args = entry["arguments"]
    else:
        command = entry.get("command")
        if os.name != "posix" or not isinstance(command, str) or len(command) > 65536:
            raise CompilationDatabaseError("cpp_compile_command_unsupported")
        try:
            args = shlex.split(command)
        except ValueError as exc:
            raise CompilationDatabaseError("cpp_compile_command_invalid") from exc
    if not isinstance(args, list) or not 1 <= len(args) <= _MAX_ARGUMENTS or not all(
        isinstance(arg, str) and len(arg) <= 4096 and (not arg or arg.isprintable()) for arg in args
    ):
        raise CompilationDatabaseError("cpp_compile_command_invalid")
    if not _DRIVER.fullmatch(Path(args[0]).name):
        raise CompilationDatabaseError("cpp_compile_driver_unsupported")
    return args[1:]


def _flag(argument):
    for flag, kind in _INCLUDE_FLAGS.items():
        if argument == flag:
            return kind, None
        prefix = flag + "=" if flag.startswith("--") else flag
        if argument.startswith(prefix):
            return kind, argument[len(prefix):]
    return None


def _include_path(value, directory, checkout, roots):
    if not value or value.startswith(("-", "=", "$")):
        raise CompilationDatabaseError("cpp_compile_include_option_unsupported")
    path = Path(value)
    first = next((index for index, part in enumerate(path.parts) if part != ".."), len(path.parts))
    if ".." in path.parts[first:]:
        raise CompilationDatabaseError("cpp_compile_include_option_unsupported")
    normalized = Path(os.path.normpath(directory / path))
    # Check the raw prefix before folding leading parents to avoid skipping a symlink.
    try:
        if not _within_scope(normalized, checkout, roots) or normalized.resolve() != normalized:
            raise CompilationDatabaseError("cpp_compile_include_root_outside_scope")
    except (OSError, RuntimeError) as exc:
        raise CompilationDatabaseError("cpp_compile_include_root_outside_scope") from exc
    return normalized


def _search_roots(entry, directory, checkout, roots):
    groups: dict[str, list[Path]] = {"quote": [], "user": [], "system": []}
    args = iter(_argv(entry))
    for arg in args:
        if arg.startswith(("@", *_UNSUPPORTED)) or arg in {"&&", "||", ";", "|", ">", "<", "&"}:
            raise CompilationDatabaseError("cpp_compile_include_option_unsupported")
        option = _flag(arg)
        if option is None:
            continue
        kind, value = option
        if value is None:
            value = next(args, "")
        groups[kind].append(_include_path(value, directory, checkout, roots))
    if sum(map(len, groups.values())) > _MAX_ROOTS:
        raise CompilationDatabaseError("cpp_compile_include_root_limit")
    system = tuple(dict.fromkeys(groups["system"]))
    user = tuple(path for path in dict.fromkeys(groups["user"]) if path not in system)
    return user + system, tuple(dict.fromkeys(groups["quote"]))


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise CompilationDatabaseError("cpp_compilation_database_invalid")
    return result


def _command_roots(data, checkout, unit, roots, *, check=None):
    try:
        entries = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique_fields)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise CompilationDatabaseError("cpp_compilation_database_invalid") from exc
    if not isinstance(entries, list) or len(entries) > _MAX_COMMANDS:
        raise CompilationDatabaseError("cpp_compilation_database_invalid")
    choices = set()
    for entry in entries:
        if check is not None:
            check()
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(key), str) and 0 < len(entry[key]) <= 4096 and entry[key].isprintable()
            for key in ("directory", "file")
        ):
            raise CompilationDatabaseError("cpp_compilation_database_invalid")
        directory = Path(entry["directory"])
        if Path(os.path.normpath(directory / entry["file"])) != unit:
            continue
        try:
            valid_directory = directory.is_absolute() and directory.is_relative_to(checkout) and directory.resolve() == directory
        except (OSError, RuntimeError):
            valid_directory = False
        if not valid_directory:
            raise CompilationDatabaseError("cpp_compile_directory_outside_workspace")
        choices.add(_search_roots(entry, directory, checkout, roots))
        if len(choices) > 1:
            raise CompilationDatabaseError("cpp_compile_command_ambiguous")
    if not choices:
        raise CompilationDatabaseError("cpp_compilation_unit_missing")
    return choices.pop()


def read_cpp_compilation(
    checkout: Path, config_path: str, unit: Path, roots: list[Path], budget: SearchBudget,
) -> CppCompilation:
    relative = _relative_path(config_path)
    data = _read_database(checkout, relative, roots, budget.stop)
    include_roots, quote_roots = _command_roots(data, checkout, unit, roots, check=budget.check)
    return CppCompilation(relative, byte_revision(data), unit.relative_to(checkout), include_roots, quote_roots)
