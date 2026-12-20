"""Workspace-scoped semantic navigation for an exact text snapshot."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

import regex

from wairu.plugins.lexical_search import line_match
from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.document_snapshot import (
    DOCUMENT_REVISION,
    MAX_DOCUMENT_BYTES,
    DocumentSnapshotError,
    document_snapshot,
    read_editor_snapshot,
)
from wairu.sessions.journal import drain_write
from wairu.sessions.lsp_transport import LspError, StdioLanguageServer

OPERATIONS = {
    "definition": ("definitionProvider", "textDocument/definition"),
    "references": ("referencesProvider", "textDocument/references"),
    "implementation": ("implementationProvider", "textDocument/implementation"),
    "hover": ("hoverProvider", "textDocument/hover"),
    "symbols": ("documentSymbolProvider", "textDocument/documentSymbol"),
    "diagnostics": ("diagnosticProvider", "textDocument/diagnostic"),
}
_POSITIONAL = frozenset({"definition", "references", "implementation", "hover"})
_LOCATION_QUERIES = _POSITIONAL - {"hover"}
_DEFAULT_EDITOR_TARGETS = 8
_MAX_EDITOR_TARGETS = 32
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_SUFFIX = re.compile(r"\.[a-z0-9][a-z0-9_+-]{0,31}")
_ENCODINGS = ("utf-16", "utf-8", "utf-32")
_WORKSPACE_SYMBOL_SERVERS = 4
_EXTRA_SEARCH_NEWLINE = re.compile(r"[\v\f\x1c-\x1e\x85\u2028\u2029]")


@dataclass(frozen=True)
class ServerProfile:
    name: str
    command: tuple[str, ...]
    language: str
    settings: dict
    initialization_options: dict | None


def server_profiles(config):
    if not isinstance(config, dict):
        raise ValueError("Set [wairu.plugins.lsp.servers] to named server profiles")
    profiles = {}
    for name, row in config.items():
        if not isinstance(row, dict) or row.keys() - {"command", "language", "extensions", "settings", "initialization_options"}:
            raise ValueError(f"Invalid language server profile {name}")
        command, language, extensions = (row.get(key) for key in ("command", "language", "extensions"))
        if (not isinstance(command, list) or not command or any(not isinstance(part, str) or not part or "\0" in part for part in command)
            or not isinstance(language, str) or not re.fullmatch(r"[\w+-]{1,64}", language)
            or not isinstance(extensions, list) or not extensions
            or any(not isinstance(ext, str) or not _SUFFIX.fullmatch(ext) for ext in extensions)):
            raise ValueError(f"Supply command, language and extensions for language server {name}")
        binary = Path(command[0]).expanduser()
        if not binary.is_absolute() and (binary.name != command[0] or os.sep in command[0] or "/" in command[0] or "\\" in command[0]):
            raise ValueError("Use an absolute executable path or a name on PATH")
        settings, options = row.get("settings", {}), row.get("initialization_options")
        if not isinstance(settings, dict) or (options is not None and not isinstance(options, dict)):
            raise ValueError(f"Supply JSON-compatible settings for language server {name}")
        json.dumps([settings, options], allow_nan=False)
        profile = ServerProfile(name, (str(binary), *command[1:]), language, settings, options)
        for extension in extensions:
            if extension in profiles:
                raise ValueError(f"More than one language server handles {extension}")
            profiles[extension] = profile
    return profiles


def _disk_document(path):
    from wairu.sessions.workflow_artifacts import read_workflow_source

    try:
        return document_snapshot(read_workflow_source(path, limit=MAX_DOCUMENT_BYTES), "disk")
    except DocumentSnapshotError as exc:
        raise LspError(exc.code, str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise LspError("unreadable", "Could not snapshot a regular workspace file up to 1 MiB") from exc


def _units(text, encoding):
    if encoding == "utf-8":
        return len(text.encode("utf-8"))
    if encoding == "utf-16":
        return len(text.encode("utf-16-le")) // 2
    return len(text)


def _column(text, offset, encoding):
    if type(offset) is not int or not 0 <= offset <= _units(text, encoding):
        raise ValueError("Character is outside the document line")
    if encoding == "utf-32" or text.isascii():
        return offset
    codec, width = ("utf-16-le", 2) if encoding == "utf-16" else ("utf-8", 1)
    try:
        return len(text.encode(codec)[:offset * width].decode(codec))
    except UnicodeDecodeError as exc:
        raise ValueError("Character splits a Unicode code point") from exc


def _position(document, line, character, encoding):
    if type(line) is not int or not 1 <= line <= len(document.lines) or type(character) is not int or character < 1:
        raise LspError("invalid_position", "Use a one-based line and UTF-16 character in the document")
    text = document.lines[line - 1]
    try:
        column = _column(text, character - 1, "utf-16")
    except ValueError as exc:
        raise LspError("invalid_position", str(exc)) from exc
    return {"line": line - 1, "character": _units(text[:column], encoding)}


def _range(raw, document, encoding):
    if not isinstance(raw, dict):
        raise ValueError("Missing document range")
    out = {}
    for side in ("start", "end"):
        part = raw.get(side)
        line = part.get("line") if isinstance(part, dict) else None
        if type(line) is not int or not 0 <= line < len(document.lines):
            raise ValueError("Location is outside the observed document")
        row = document.lines[line]
        column = _column(row, part.get("character"), encoding)
        out[side] = {"line": line + 1, "character": _units(row[:column], "utf-16") + 1, "column_offset": column}
    if (out["end"]["line"], out["end"]["character"]) < (out["start"]["line"], out["start"]["character"]):
        raise ValueError("Location range is reversed")
    return out


def _location_parts(row):
    if "targetUri" in row:
        return row.get("targetUri"), row.get("targetSelectionRange")
    return row.get("uri"), row.get("range")


def _location_key(uri, bounds):
    if isinstance(uri, str) and isinstance(bounds, dict):
        values = []
        for side in ("start", "end"):
            position = bounds.get(side)
            if not isinstance(position, dict) or any(type(position.get(key)) is not int for key in ("line", "character")):
                return None
            values.extend((position["line"], position["character"]))
        return uri, *values
    return None


def _span_text(document, bounds):
    start, end = bounds["start"], bounds["end"]
    lines = document.lines[start["line"] - 1:end["line"]]
    lines[-1] = lines[-1][:end["column_offset"]]
    lines[0] = lines[0][start["column_offset"]:]
    return "\n".join(lines)


def _bounded_text(text, limit):
    if not isinstance(text, str):
        return ""
    return _CONTROL.sub("", text).encode("utf-8", errors="replace")[:limit].decode("utf-8", errors="ignore")


def _hover_text(contents):
    if not isinstance(contents, list):
        contents = [contents]
    text = "\n\n".join(part for item in contents[:16] if (part := _bounded_text(
        item.get("value") if isinstance(item, dict) else item, 4100,
    )))
    return {"text": _bounded_text(text, 4096),
            "truncated": len(contents) > 16 or len(text.encode()) > 4096}


def _has_provider(value):
    return value is True or isinstance(value, dict)


def _server_executable(binary):
    if not os.path.isabs(binary):
        path = os.pathsep.join(part for part in os.environ.get("PATH", os.defpath).split(os.pathsep) if os.path.isabs(part))
        return shutil.which(binary, path=path)
    if os.name != "nt":
        return binary
    path = Path(binary)
    if path.is_file():
        return binary
    if not path.suffix and (executable := path.with_suffix(".exe")).is_file():
        return str(executable)
    return None


def _symbol_match(path, document, bounds, pattern, kind=None):
    if _EXTRA_SEARCH_NEWLINE.search(document.text):
        raise ValueError("Workspace symbol line numbers differ from numbered reads")
    start, end = bounds["start"], bounds["end"]
    line = start["line"]
    text = document.lines[line - 1]
    stop = end["column_offset"] if end["line"] == line else len(text)
    match = pattern.search(text, pos=start["column_offset"], timeout=0.1)
    if match is None or match.end() > stop:
        raise ValueError("Workspace symbol does not match the current source at its location")
    return {
        **line_match(path, line, text, document.revision, match.start(), match.end()),
        "kind": kind if type(kind) is int and 1 <= kind <= 26 else None,
    }


class WorkspaceNavigator:
    def __init__(self, workspace, settings, *, allowed_dirs=()):
        self.root = Path(workspace).resolve(strict=True)
        if not isinstance(allowed_dirs, (list, tuple)) or any(not isinstance(path, str) for path in allowed_dirs):
            raise ValueError("Set [wairu.plugins.files].allowed_dirs to a list of paths")
        self.allowed_dirs = tuple(Path(path).expanduser().resolve() for path in allowed_dirs)
        self.profiles = server_profiles(settings.get("servers", {}))
        self.timeout = settings.get("timeout", 12)
        self.limit = settings.get("max_results", 40)
        self.editor_target_limit = settings.get("max_editor_targets", _DEFAULT_EDITOR_TARGETS)
        if (type(self.timeout) not in (int, float) or not math.isfinite(self.timeout) or not 0 < self.timeout <= 120
            or type(self.limit) is not int or not 1 <= self.limit <= 100):
            raise ValueError("Set a positive language server timeout up to 120 seconds and 1 to 100 results")
        if type(self.editor_target_limit) is not int or not 0 <= self.editor_target_limit <= _MAX_EDITOR_TARGETS:
            raise ValueError(f"Set max_editor_targets to a whole number from 0 to {_MAX_EDITOR_TARGETS}")
        self.active = {}
        self.lock = asyncio.Lock()
        self.version = 0

    def _resolve(self, value):
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise LspError("invalid_path", "Supply a workspace file")
        try:
            path = resolve_workspace_path(str(self.root / Path(value).expanduser()), [self.root])
            if self.allowed_dirs:
                path = resolve_workspace_path(str(path), self.allowed_dirs)
        except (OSError, RuntimeError, ValueError) as exc:
            raise LspError("outside_workspace", "The document is outside the authorized workspace") from exc
        if path == self.root or ".git" in path.relative_to(self.root).parts:
            raise LspError("invalid_path", "Supply a workspace source file")
        return path

    def _uri(self, uri, *, canonical=False):
        if not isinstance(uri, str):
            raise ValueError("Missing file URI")
        parsed = urlsplit(uri)
        if parsed.scheme != "file" or parsed.netloc not in ("", "localhost") or parsed.query or parsed.fragment:
            raise ValueError("Location is outside the local workspace")
        if os.name == "nt":
            value = url2pathname(parsed.path)
        else:
            value = unquote(parsed.path, errors="strict")
        if not Path(value).is_absolute():
            raise ValueError("Location is not an absolute file URI")
        path = self._resolve(value)
        if canonical and Path(value) != path:
            raise ValueError("This search requires a canonical source path")
        return path

    async def _read(self, source, path, read_buffer):
        if source == "disk":
            return await asyncio.to_thread(_disk_document, path)
        try:
            return await read_editor_snapshot(path, read_buffer)
        except DocumentSnapshotError as exc:
            raise LspError(exc.code, str(exc)) from exc

    async def _server(self, profile):
        name = profile.name
        if state := self.active.get(name):
            connection, caps, encoding = state
            if not connection.failure and connection.process.returncode is None:
                return state
            await self._drop(name)
        executable = await asyncio.to_thread(_server_executable, profile.command[0])
        if not executable:
            raise LspError("unavailable", f"The executable for language server {name} is unavailable")
        connection = await StdioLanguageServer.start((executable, *profile.command[1:]), self.root, profile.settings)
        try:
            opened = await connection.request("initialize", {
                "processId": os.getpid(), "rootUri": self.root.as_uri(), "workspaceFolders": [connection.folder],
                "initializationOptions": profile.initialization_options,
                "capabilities": {"general": {"positionEncodings": list(_ENCODINGS)},
                                 "workspace": {"configuration": True, "workspaceFolders": True, "applyEdit": False,
                                               "symbol": {"dynamicRegistration": False}},
                                 "textDocument": {"documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                                                  "publishDiagnostics": {"versionSupport": True},
                                                  "diagnostic": {"relatedDocumentSupport": False},
                                                  "hover": {"contentFormat": ["markdown", "plaintext"]}}},
            })
            caps = opened.get("capabilities") if isinstance(opened, dict) else None
            if not isinstance(caps, dict):
                raise LspError("transport", "The language server did not announce capabilities")
            encoding = caps.get("positionEncoding", "utf-16")
            if encoding not in _ENCODINGS:
                raise LspError("unsupported", "The server selected an unsupported position encoding")
            await connection.notify("initialized", {})
        except BaseException:
            await connection.close(graceful=False)
            raise
        state = connection, caps, encoding
        self.active[name] = state
        return state

    async def _drop(self, name):
        state = self.active.pop(name, None)
        if state:
            await state[0].close(graceful=False)

    async def close(self):
        async with self.lock:
            states, self.active = self.active, {}
            results, interrupted = await drain_write(asyncio.gather(
                *(connection.close() for connection, _, _ in states.values()), return_exceptions=True,
            ))
            if interrupted is not None:
                raise interrupted
            for result in results:
                if isinstance(result, BaseException):
                    raise result

    async def workspace_symbols(
        self, name: str, pattern: str, accepts_path: Callable[[Path], bool], deadline: float,
    ) -> tuple[list[dict], bool]:
        """Find exact disk-backed workspace symbols within the caller's search scope."""
        profiles = list({profile.name: profile for profile in self.profiles.values()}.values())
        selected = profiles[:_WORKSPACE_SYMBOL_SERVERS]
        if not selected:
            return [], False
        try:
            async with asyncio.timeout_at(deadline):
                await self.lock.acquire()
        except TimeoutError:
            return [{"server": profile.name, "status": "busy"} for profile in selected], len(profiles) > len(selected)
        try:
            async with asyncio.TaskGroup() as group:
                requests = [
                    group.create_task(self._workspace_symbols_for(profile, name, pattern, accepts_path, deadline))
                    for profile in selected
                ]
            reports = [request.result() for request in requests]
        finally:
            self.lock.release()
        return reports, len(profiles) > len(selected)

    async def _workspace_symbols_for(self, profile, name, pattern, accepts_path, deadline):
        try:
            async with asyncio.timeout_at(deadline):
                server, caps, encoding = await self._server(profile)
                if not _has_provider(caps.get("workspaceSymbolProvider")):
                    return {"server": profile.name, "status": "unsupported"}
                raw = await server.request("workspace/symbol", {"query": name})
                results = await asyncio.to_thread(
                    self._workspace_symbol_results, raw, name, pattern, encoding, accepts_path,
                )
        except TimeoutError:
            await self._drop(profile.name)
            return {"server": profile.name, "status": "timeout"}
        except asyncio.CancelledError:
            await self._drop(profile.name)
            raise
        except LspError as exc:
            if exc.code == "transport":
                await self._drop(profile.name)
            return {"server": profile.name, "status": exc.code}
        return {"server": profile.name, "status": "success", **results}

    def _workspace_symbol_results(self, raw, name, pattern, encoding, accepts_path):
        exact = regex.compile(pattern, regex.VERSION0)
        snapshots = lru_cache(maxsize=8)(_disk_document)

        def named(rows):
            for row in rows:
                label = row.get("name") if isinstance(row, dict) else None
                if isinstance(label, str) and label.rsplit(".", 1)[-1].rsplit("::", 1)[-1] == name:
                    yield row

        def symbol(row):
            location = row.get("location")
            if not isinstance(location, dict):
                raise ValueError("Missing workspace symbol location")
            path = self._uri(location.get("uri"), canonical=True)
            if not accepts_path(path):
                raise ValueError("Workspace symbol is outside the search scope")
            document = snapshots(path)
            return _symbol_match(path, document, _range(location.get("range"), document, encoding), exact, row.get("kind"))

        return self._collect("matches", raw, symbol, walk=named)

    async def find_definitions(
        self, reports: list[dict], matches: list[dict], pattern: str, accepts_path, deadline: float,
    ) -> None:
        """Ask a cold or workspace-symbol-limited server about current text hits."""
        if not matches:
            return
        lookup = (regex.compile(pattern, regex.VERSION0), accepts_path)
        for report in reports:
            if report["status"] not in {"success", "unsupported"} or report.get("matches"):
                continue
            candidates = [
                row for row in matches
                if (profile := self.profiles.get(Path(row["file"]).suffix.lower())) and profile.name == report["server"]
                and Path(row["file"]).is_relative_to(self.root)
            ]
            try:
                async with asyncio.timeout_at(deadline):
                    for row in candidates[:2]:
                        try:
                            response = await self.query(
                                "definition", row["file"], row["line"], row["column"],
                                expected_revision=row["revision"], source="disk", symbol_lookup=lookup,
                            )
                        except LspError as exc:
                            report["definition_status"] = exc.code
                            if exc.code in {"outside_workspace", "stale_document", "invalid_position"}:
                                continue
                            break
                        report["definition_status"] = "success"
                        report["omitted"] = report.get("omitted", 0) + response["omitted"]
                        report["truncated"] = report.get("truncated", False) or response["truncated"]
                        if response["locations"]:
                            report["matches"] = response["locations"]
                            report["method"] = "definition"
                            break
            except TimeoutError:
                report["definition_status"] = "timeout"

    async def query(self, operation, file_path, line=None, character=None, *,
                    expected_revision="", source="auto", read_buffer=None, symbol_lookup=None):
        if not isinstance(operation, str) or operation not in OPERATIONS:
            raise LspError("invalid_operation", "Choose definition, references, implementation, hover, symbols or diagnostics")
        if source not in ("auto", "editor", "disk"):
            raise LspError("invalid_document", "Choose auto, editor or disk as the document source")
        if not isinstance(expected_revision, str) or (expected_revision and not DOCUMENT_REVISION.fullmatch(expected_revision)):
            raise LspError("invalid_revision", "Use a sha256 document revision from a previous read")
        path = self._resolve(file_path)
        if symbol_lookup is not None and path != Path(file_path):
            raise LspError("outside_workspace", "The text match path changed")
        if not (profile := self.profiles.get(path.suffix.lower())):
            raise LspError("unavailable", "No configured language server handles this file type")
        source = ("editor" if read_buffer is not None else "disk") if source == "auto" else source
        if source == "editor" and read_buffer is None:
            raise LspError("buffer_unavailable", "This client has no editor buffer access")
        try:
            async with asyncio.timeout(self.timeout):
                await self.lock.acquire()
        except TimeoutError as exc:
            raise LspError("timeout", "The language server is busy") from exc
        try:
            async with asyncio.timeout(self.timeout):
                document = await self._read(source, path, read_buffer)
                if expected_revision and expected_revision != document.revision:
                    raise LspError("stale_document", "The document changed. Read the current revision and retry.")
                if symbol_lookup is not None:
                    if (_EXTRA_SEARCH_NEWLINE.search(document.text) or not 1 <= line <= len(document.lines)
                            or not 0 <= character < len(document.lines[line - 1])):
                        raise LspError("invalid_position", "The text match does not address this document")
                    character = _units(document.lines[line - 1][:character], "utf-16") + 1
                if operation in _POSITIONAL:
                    _position(document, line, character, "utf-16")
                result = await self._query(profile, operation, path, document, line, character, symbol_lookup, read_buffer)
                try:
                    same = (self._resolve(file_path) == path
                            and (await self._read(source, path, read_buffer)).revision == document.revision)
                except LspError:
                    same = False
                if not same:
                    raise LspError("stale_document", "The document changed during navigation. Retry with the current text.")
                return result
        except TimeoutError as exc:
            await self._drop(profile.name)
            raise LspError("timeout", "The language server query timed out") from exc
        except asyncio.CancelledError:
            await self._drop(profile.name)
            raise
        except LspError as exc:
            if exc.code == "transport":
                await self._drop(profile.name)
            raise
        finally:
            self.lock.release()

    def _editor_target_paths(self, raw, profile, source_path, attempted, limit):
        if isinstance(raw, dict):
            raw = [raw]
        if not isinstance(raw, list):
            return []
        targets = {}
        for row in raw[:self.limit * 4]:
            if not isinstance(row, dict):
                continue
            with suppress(ValueError, OSError):
                uri, _ = _location_parts(row)
                path = self._uri(uri, canonical=True)
                if (path != source_path and path not in attempted and uri == path.as_uri()
                        and self.profiles.get(path.suffix.lower()) == profile):
                    targets[path] = None
                    if len(targets) == limit:
                        break
        return list(targets)

    def _initial_locations(self, raw, targets):
        rows = [raw] if isinstance(raw, dict) else raw or []
        uris = {path.as_uri(): path for path in targets}
        snapshot = lru_cache(maxsize=len(targets))(_disk_document)
        initial = {}
        for row in rows[:self.limit * 4]:
            if isinstance(row, dict) and (key := _location_key(*_location_parts(row))) and key[0] in uris:
                with suppress(LspError):
                    initial[key] = snapshot(uris[key[0]])
        return initial

    async def _editor_snapshots(self, paths, read_buffer):
        async def snapshot(path):
            with suppress(LspError):
                if await asyncio.to_thread(self._resolve, str(path)) == path:
                    return await self._read("editor", path, read_buffer)
            return None

        documents = await asyncio.gather(*(snapshot(path) for path in paths))
        return dict(zip(paths, documents, strict=True))

    async def _open_document(self, server, path, text, profile, opened):
        self.version += 1
        version = self.version
        uri = path.as_uri()
        opened.append(uri)
        await server.notify("textDocument/didOpen", {"textDocument": {
            "uri": uri, "languageId": profile.language, "version": version, "text": text,
        }})
        return version

    async def _query(self, profile, operation, path, document, line, character, symbol_lookup, read_buffer):
        server, caps, encoding = await self._server(profile)
        sync = caps.get("textDocumentSync")
        if not ((type(sync) is int and sync in (1, 2)) or (isinstance(sync, dict) and sync.get("openClose") is True)):
            raise LspError("unsupported", "The language server cannot synchronize the queried document")
        capability, method = OPERATIONS[operation]
        pull = _has_provider(caps.get(capability))
        if not pull and operation != "diagnostics":
            raise LspError("unsupported", f"The language server does not offer {operation}")
        uri = path.as_uri()
        params = {"textDocument": {"uri": uri}}
        if operation in _POSITIONAL:
            params["position"] = _position(document, line, character, encoding)
        if operation == "references":
            params["context"] = {"includeDeclaration": True}
        if operation == "diagnostics" and pull and isinstance(caps[capability], dict) and "identifier" in caps[capability]:
            params["identifier"] = caps[capability]["identifier"]
        notice = None
        if not pull:
            notice = asyncio.get_running_loop().create_future()
            server.diagnostics = uri, self.version + 1, notice
        opened = []
        targets, attempted = {}, set()
        limit_reached = False
        initial = {}
        try:
            version = await self._open_document(server, path, document.text, profile, opened)
            raw = await notice if notice is not None else await server.request(method, params)
            if document.source == "editor" and operation in _LOCATION_QUERIES:
                redirect_sources = set()
                while True:
                    remaining = self.editor_target_limit - len(attempted)
                    paths = await asyncio.to_thread(
                        self._editor_target_paths, raw, profile, path, attempted, max(1, remaining),
                    )
                    if not paths:
                        break
                    redirect_sources.update(targets)
                    if not remaining:
                        limit_reached = True
                        break
                    attempted.update(paths)
                    original = await asyncio.to_thread(self._initial_locations, raw, paths)
                    snapshots = await self._editor_snapshots(paths, read_buffer)
                    ready = {target_path: target for target_path, target in snapshots.items() if target is not None}
                    if not ready:
                        break
                    initial.update(original)
                    for target_path, target in ready.items():
                        await self._open_document(server, target_path, target.text, profile, opened)
                        targets[target_path] = target
                    # A reparse can resolve through a different open buffer.
                    # Discover any new target from that answer before publishing it.
                    await server.notify("textDocument/didClose", {"textDocument": {"uri": uri}})
                    opened.remove(uri)
                    version = await self._open_document(server, path, document.text, profile, opened)
                    raw = await server.request(method, params)
                if targets:
                    current = await self._editor_snapshots(list(targets), read_buffer)
                    targets = {p: target if current[p] and current[p].revision == target.revision else None
                               for p, target in targets.items()}
                    if any(targets[p] is None for p in redirect_sources):
                        raise LspError("stale_document", "A related editor buffer changed during navigation. Retry with the current text.")
        finally:
            server.diagnostics = None
            if notice is not None and not notice.done():
                notice.cancel()
            elif notice is not None and not notice.cancelled():
                notice.exception()
            for opened_uri in reversed(opened):
                with suppress(LspError):
                    async with asyncio.timeout(0.2):
                        await server.notify("textDocument/didClose", {"textDocument": {"uri": opened_uri}})
        report = await asyncio.to_thread(
            self._result, operation, raw, path, document, encoding, symbol_lookup, targets, initial, attempted - targets.keys(),
        )
        if changed := sum(snapshot is None for snapshot in targets.values()):
            report["changed_editor_targets"] = changed
        if limit_reached:
            report["editor_target_limit_reached"] = True
        return {"operation": operation, "server": profile.name, "position_encoding": encoding, "document": {
            "path": path.relative_to(self.root).as_posix(), "revision": document.revision,
            "source": document.source, "version": version,
        }, **report}

    def _result(self, operation, raw, source_path, document, encoding, symbol_lookup=None, targets=None, initial=None,
                unavailable_editor_targets=frozenset()):
        if operation == "hover":
            if raw is None:
                return {"hover": None}
            if not isinstance(raw, dict):
                raise LspError("transport", "The language server returned invalid hover content")
            hover = _hover_text(raw.get("contents"))
            if raw.get("range") is not None:
                with suppress(ValueError):
                    hover["range"] = _range(raw["range"], document, encoding)
            return {"hover": hover}
        if operation == "diagnostics":
            if isinstance(raw, dict):
                if raw.get("kind") != "full" or not isinstance(raw.get("items"), list):
                    raise LspError("transport", "The server did not return a full diagnostic snapshot")
                raw = raw.get("items")
            return self._collect("diagnostics", raw, lambda row: {
                "message": _bounded_text(row.get("message"), 512),
                "severity": row["severity"] if type(row.get("severity")) is int and 1 <= row["severity"] <= 4 else None,
                "range": _range(row.get("range"), document, encoding),
            })
        target_snapshot = lru_cache(maxsize=8)(_disk_document)
        targets = targets or {}
        initial = initial or {}
        synchronized_uris = {p.as_uri(): p for p in targets}

        def location(row):
            uri, raw_range = _location_parts(row)
            path = self._uri(uri, canonical=symbol_lookup is not None)
            if symbol_lookup is not None and not symbol_lookup[1](path):
                raise ValueError("Definition is outside the search scope")
            if path in targets or uri in synchronized_uris:
                current = targets.get(path)
                if current is None or synchronized_uris.get(uri) != path:
                    raise ValueError("The returned editor target no longer matches its synchronized snapshot")
            else:
                current = document if path == source_path else target_snapshot(path)
            conflict = False
            if path in targets and (saved := initial.get(_location_key(uri, raw_range))) and saved.revision != current.revision:
                # Some servers still return the disk range for a synchronized
                # dependency. Check the selected text before attributing it to the editor.
                saved_bounds = None
                with suppress(ValueError):
                    saved_bounds = _range(raw_range, saved, encoding)
                if saved_bounds is not None:
                    conflict = True
                    with suppress(ValueError):
                        editor_bounds = _range(raw_range, current, encoding)
                        conflict = _span_text(saved, saved_bounds) != _span_text(current, editor_bounds)
                if conflict:
                    current = target_snapshot(path)
                    if current.revision != saved.revision:
                        raise ValueError("The saved target changed after the initial query")
            bounds = _range(raw_range, current, encoding)
            if symbol_lookup is not None:
                return _symbol_match(path, current, bounds, symbol_lookup[0])
            relative = path.relative_to(self.root).as_posix()
            result = {"path": relative, "range": bounds, "observed_revision": current.revision, "observed_source": current.source,
                      **({"editor_range_conflict": True} if conflict else {})}
            if operation in _LOCATION_QUERIES and document.source == "editor" and path != source_path and path not in targets:
                result["editor_target_status"] = "unavailable" if path in unavailable_editor_targets else "not_synchronized"
            if current.source == "editor" or not _EXTRA_SEARCH_NEWLINE.search(current.text):
                start = bounds["start"]["line"]
                result["next_read"] = {"path": relative, "offset": start,
                                       "limit": min(100, bounds["end"]["line"] - start + 1),
                                       "expected_revision": current.revision}
            return result

        if operation == "symbols":
            def symbols(rows, depth=0):
                for row in rows:
                    yield row
                    if depth < 32 and isinstance(row, dict) and isinstance(row.get("children"), list):
                        yield from symbols(row["children"], depth + 1)

            def symbol(row):
                target = row.get("location") or {"uri": source_path.as_uri(), "range": row.get("selectionRange") or row.get("range")}
                kind = row.get("kind")
                return {"name": _bounded_text(row.get("name"), 160),
                        "kind": kind if type(kind) is int and 1 <= kind <= 26 else None, **location(target)}

            return self._collect("symbols", raw, symbol, walk=symbols)
        if isinstance(raw, dict):
            raw = [raw]
        return self._collect("locations", raw, location)

    def _collect(self, key, raw, convert, *, walk=iter):
        if raw is not None and not isinstance(raw, list):
            raise LspError("transport", "The language server returned an invalid navigation result")
        entries, omitted, seen = [], 0, set()
        truncated = False
        for index, row in enumerate(walk(raw or [])):
            if len(entries) >= self.limit or index >= self.limit * 4:
                truncated = True
                break
            try:
                if not isinstance(row, dict):
                    raise ValueError("Invalid navigation entry")
                result = convert(row)
                identity = json.dumps(result, sort_keys=True)
                if identity not in seen:
                    seen.add(identity)
                    entries.append(result)
            except (OSError, ValueError, TypeError):
                omitted += 1
        return {key: entries, "omitted": omitted, "truncated": truncated}
