"""Bounded JSON-RPC transport for owner-configured local language servers."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
from contextlib import ExitStack, suppress

from wairu.sessions.journal import drain_write

MAX_MESSAGE = 8 * 1024 * 1024
_HEADER_LIMIT = 8192
_LENGTH = re.compile(rb"[0-9]{1,8}")
_ENV = {"PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "LANG", "TMP", "TEMP", "TMPDIR",
        "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME"}


class LspError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class StdioLanguageServer:
    def __init__(self, process, root_uri, settings, *, job=None):
        self.process = process
        self._job = job
        self.folder = {"uri": root_uri, "name": "workspace"}
        self.settings = settings
        self.failure = None
        self.pending = None
        self.diagnostics = None
        self.serial = 0
        self.output_lock = asyncio.Lock()
        self.reader = asyncio.create_task(self._read_loop())

    @classmethod
    async def start(cls, command, root, settings):
        env = {key: value for key, value in os.environ.items() if key in _ENV or key.startswith("LC_")}
        with ExitStack() as cleanup:
            job = None
            try:
                if os.name == "nt":
                    from wairu.sessions.windows_command_job import WindowsCommandJob

                    job = WindowsCommandJob()
                    cleanup.callback(job.close)
                    command = job.wrap(list(command))
                process = await asyncio.create_subprocess_exec(
                    *command, cwd=root, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL, limit=_HEADER_LIMIT, start_new_session=(os.name == "posix"),
                )
            except OSError as exc:
                raise LspError("unavailable", "The configured language server could not start") from exc
            connection = cls(process, root.as_uri(), settings, job=job)
            cleanup.pop_all()
        return connection

    async def _send(self, message):
        if self.failure:
            raise self.failure
        body = json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        if len(body) > MAX_MESSAGE:
            raise LspError("too_large", "The language server request exceeds the message limit")
        async with self.output_lock:
            try:
                self.process.stdin.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)
                await self.process.stdin.drain()
            except OSError as exc:
                raise LspError("transport", "The language server connection closed") from exc

    async def request(self, method, params=None):
        self.serial += 1
        wire = self.serial
        future = asyncio.get_running_loop().create_future()
        self.pending = wire, future
        try:
            await self._send({"id": wire, "method": method, **({"params": params} if params is not None else {})})
            return await future
        finally:
            self.pending = None
            if not future.done():
                future.cancel()
            elif not future.cancelled():
                future.exception()

    async def notify(self, method, params=None):
        await self._send({"method": method, **({"params": params} if params is not None else {})})

    async def _read_loop(self):
        try:
            while True:
                header = await self.process.stdout.readuntil(b"\r\n\r\n")
                lengths = [value.strip() for name, _, value in (line.partition(b":") for line in header.split(b"\r\n"))
                           if name.lower() == b"content-length"]
                if len(lengths) != 1 or not _LENGTH.fullmatch(lengths[0]) or not 1 <= int(lengths[0]) <= MAX_MESSAGE:
                    raise ValueError("Invalid language server message length")
                data = await self.process.stdout.readexactly(int(lengths[0]))
                message = json.loads(data.decode("utf-8"))
                if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                    raise ValueError("Invalid language server message")
                if "method" in message:
                    await self._server_message(message)
                elif self.pending and type(message.get("id")) is int and message["id"] == self.pending[0]:
                    future = self.pending[1]
                    if future.done():
                        continue
                    if "error" in message:
                        future.set_exception(LspError("server_error", "The language server declined the query"))
                    elif "result" in message:
                        future.set_result(message["result"])
                    else:
                        raise ValueError("Missing language server result")
        except (ValueError, asyncio.LimitOverrunError, RecursionError, OSError):
            self.failure = LspError("transport", "The language server returned invalid protocol data")
        except asyncio.IncompleteReadError:
            self.failure = LspError("transport", "The language server exited before the query completed")
        if self.failure:
            pending = (self.pending[1] if self.pending else None, self.diagnostics[2] if self.diagnostics else None)
            for future in pending:
                if future is not None and not future.done():
                    future.set_exception(self.failure)

    async def _server_message(self, message):
        method, params = message["method"], message.get("params")
        if "id" not in message:
            if method == "textDocument/publishDiagnostics" and self.diagnostics and isinstance(params, dict):
                uri, version, future = self.diagnostics
                if (not future.done() and params.get("uri") == uri and type(params.get("version")) is int
                    and params["version"] == version and isinstance(params.get("diagnostics"), list)):
                    future.set_result(params["diagnostics"])
            return
        if type(message["id"]) not in (str, int):
            raise ValueError("Invalid language server request ID")
        response = {"id": message["id"]}
        if method == "workspace/applyEdit":
            response["result"] = {"applied": False, "failureReason": "Wairu navigation is read-only"}
        elif method == "workspace/workspaceFolders":
            response["result"] = [self.folder]
        elif method == "workspace/configuration" and isinstance(params, dict) and isinstance(params.get("items"), list):
            if len(params["items"]) > 100:
                response["error"] = {"code": -32602, "message": "Too many configuration items"}
            else:
                response["result"] = [self._setting(item) for item in params["items"]]
        elif method in ("window/workDoneProgress/create", "workspace/diagnostic/refresh"):
            response["result"] = None
        else:
            response["error"] = {"code": -32601, "message": "Unsupported language server request"}
        await self._send(response)

    def _setting(self, item):
        if not isinstance(item, dict):
            return None
        section = item.get("section")
        value = self.settings
        if isinstance(section, str) and section:
            for part in section.split("."):
                value = value.get(part) if isinstance(value, dict) else None
        return value

    async def close(self, *, graceful=True):
        try:
            if graceful and self.process.returncode is None and not self.failure:
                with suppress(TimeoutError, OSError, LspError):
                    async with asyncio.timeout(0.5):
                        await self.request("shutdown")
                        await self.notify("exit")
                        await self.process.wait()
        finally:
            _, interrupted = await drain_write(self._finish_close())
            if interrupted is not None:
                raise interrupted

    async def _finish_close(self):
        job, self._job = self._job, None
        if job is not None:
            # A server can exit normally while a worker still owns its pipes.
            job.close()
        with suppress(OSError):
            self.process.stdin.close()
        if job is None and self.process.returncode is None:
            self._stop()
            try:
                await asyncio.wait_for(self.process.wait(), 0.5)
            except TimeoutError:
                self._stop(force=True)
        self.reader.cancel()
        await asyncio.gather(self.reader, return_exceptions=True)
        with suppress(TimeoutError):
            await asyncio.wait_for(self.process.wait(), 0.5)

    def _stop(self, *, force=False):
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(self.process.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif force:
                self.process.kill()
            else:
                self.process.terminate()
