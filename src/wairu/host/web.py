"""Serve the local browser client over the workspace's native companion socket."""

import asyncio
import hmac
import re
import secrets
from base64 import b64encode
from importlib.resources import files
from pathlib import Path
from uuid import UUID

from aiohttp import web

from wairu.host.client import HostConnectionError, attach_host, interaction_arguments
from wairu.host.protocol import HostError, require_fields

_LOCAL = "127.0.0.1"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
           "/styles.css": ("styles.css", "text/css")}
_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
    ),
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}
_STATUS = {
    "invalid_params": 400, "forbidden": 403, "not_found": 404,
    "conflict": 409, "busy": 409, "cursor_ahead": 409, "cursor_gone": 409,
    "expired": 410, "artifact_expired": 410, "response_too_large": 413, "unavailable": 503,
}


def _error(status, code, message):
    return web.json_response({"error": {"code": code, "message": message}}, status=status)


def _integer(value, low=0):
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal() or len(value) > 19:
        raise ValueError("Invalid cursor")
    result = int(value)
    if not low <= result < 2**63:
        raise ValueError("Invalid cursor")
    return result


def _digest(value):
    if not isinstance(value, str) or not _DIGEST.fullmatch(value):
        raise ValueError("Invalid digest")
    return value


class BrowserCompanion:
    def __init__(self, socket_path: Path, workspace: Path, *, control: bool):
        self.socket_path = socket_path
        self.workspace = workspace
        self.control = control
        self.token = secrets.token_hex(32)
        self.review_key = secrets.token_bytes(32)
        self.origin = ""
        self.authority = ""

    @web.middleware
    async def guard(self, request, handler):
        origin = request.headers.get("Origin")
        if (
            request.headers.getall("Host", []) != [self.authority]
            or (origin is not None and origin != self.origin)
            or request.headers.get("Sec-Fetch-Site", "none") not in {"none", "same-origin"}
            or (request.method == "POST" and origin != self.origin)
        ):
            reply = _error(403, "origin", "Open the local companion link from Wairu")
        elif request.path.startswith("/api/") and not hmac.compare_digest(
            request.headers.get("Authorization", "").encode("utf-8", errors="surrogateescape"),
            f"Bearer {self.token}".encode("ascii"),
        ):
            reply = _error(401, "token", "Open the companion link printed by Wairu")
        else:
            try:
                reply = await handler(request)
            except web.HTTPException as exc:
                reply = _error(exc.status, "http", exc.reason)
            except HostError as exc:
                code = exc.error["code"]
                reply = _error(_STATUS.get(code, 422), code, exc.error["message"])
            except (TimeoutError, OSError):
                reply = _error(503, "disconnected", "Host unavailable. Reconnect and inspect any pending decision.")
            except (TypeError, ValueError, RecursionError):
                reply = _error(400, "invalid_params", "Invalid companion request")
        reply.headers.update(_HEADERS)
        return reply

    def app(self):
        app = web.Application(middlewares=[self.guard], client_max_size=4096)
        for path in _ASSETS:
            app.router.add_get(path, self.asset)

        turn = "/api/turns/{turn}"
        for path, handler in (
            ("/api/turns", self.turns), (turn, self.transcript),
            (turn + "/text/{seq}", self.transcript_text), (turn + "/plan", self.plan),
            (turn + "/diff", self.diff), (turn + "/jobs", self.jobs), (turn + "/jobs/{job}", self.job),
            (turn + "/artifacts", self.artifacts), (turn + "/artifacts/{artifact}", self.artifact),
            (turn + "/approvals/{approval}", self.approval),
        ):
            app.router.add_get(path, handler, allow_head=False)
        app.router.add_post(turn + "/approvals/{approval}", self.decide)
        return app

    def attach(self):
        return attach_host(self.socket_path, workspace=self.workspace)

    def can_decide(self, host):
        return self.control and "interaction.decide" in host.hello["capabilities"]

    async def asset(self, request):
        name, mime = _ASSETS[request.path]
        return web.Response(body=files("wairu.host").joinpath("web_assets", name).read_bytes(), content_type=mime)

    async def turns(self, request):
        async with self.attach() as host:
            result = await host.call("session.list", limit=60)
            return web.json_response({**result, "workspace": str(self.workspace), "control": self.can_decide(host)})

    async def transcript(self, request):
        options = {key: _integer(request.query[key]) for key in ("after", "through") if key in request.query}
        async with self.attach() as host:
            return web.json_response(await host.turn_transcript_snapshot(request.match_info["turn"], **options))

    async def transcript_text(self, request):
        seq = _integer(request.match_info["seq"], 1)
        offset = _integer(request.query.get("offset", "0"))
        async with self.attach() as host:
            view, _ = await host.transcript_text_range(request.match_info["turn"], seq, offset=offset, limit=8192)
            return web.json_response(view)

    async def plan(self, request):
        async with self.attach() as host:
            return web.json_response(await host.conversation_plan(request.match_info["turn"]))

    async def diff(self, request):
        operation = _integer(request.query["operation"], 1) if "operation" in request.query else None
        page = _integer(request.query.get("page", "1"), 1)
        async with self.attach() as host:
            return web.json_response(await host.turn_diff(request.match_info["turn"], operation=operation, page=page))

    async def jobs(self, request):
        async with self.attach() as host:
            return web.json_response({"jobs": await host.list_jobs(request.match_info["turn"])})

    async def job(self, request):
        stream = request.query.get("stream", "stdout")
        offset = _integer(request.query.get("offset", "0"))
        async with self.attach() as host:
            view, data = await host.read_job(request.match_info["turn"], request.match_info["job"],
                                             stream=stream, offset=offset, limit=8192)
            return web.json_response({**view, "base64": b64encode(data).decode("ascii")})

    async def artifacts(self, request):
        after = _integer(request.query.get("after", "0"))
        through = _integer(request.query["through"], 1) if "through" in request.query else None
        async with self.attach() as host:
            return web.json_response(await host.artifacts("turn", request.match_info["turn"], after=after, through=through))

    async def artifact(self, request):
        expected = _digest(request.query.get("expected"))
        offset = _integer(request.query.get("offset", "0"))
        async with self.attach() as host:
            view, _ = await host.open_artifact("turn", request.match_info["turn"], request.match_info["artifact"],
                                               offset=offset, limit=8192, expected=expected)
            return web.json_response(view)

    def review_tag(self, turn, approval, at, digest):
        message = f"{turn}:{approval}:{at}:{digest}".encode("ascii")
        return hmac.digest(self.review_key, message, "sha256").hex()

    async def approval(self, request):
        turn = UUID(request.match_info["turn"]).hex
        approval = _digest(request.match_info["approval"])
        async with self.attach() as host:
            record = await host.call("interaction.read", turn_id=turn, request_id=approval)
            if record.get("turn_id") != turn or record.get("request_id") != approval:
                raise HostConnectionError("Unexpected approval coordinates")
            if record["state"] != "pending":
                return web.json_response(record)
            view = {key: record[key] for key in ("tool", "state", "sequence", "request_id", "turn_id", "through_seq")}
            view.update(arguments=interaction_arguments(record), diff=record.get("diff"))
            if self.can_decide(host):
                at, digest = record["through_seq"], _digest(record["arguments_sha256"])
                view["review"] = {"at": at, "digest": digest, "tag": self.review_tag(turn, approval, at, digest)}
            return web.json_response(view)

    async def decide(self, request):
        if not self.control:
            return _error(403, "forbidden", "This browser companion is read-only")
        if request.content_type != "application/json":
            return _error(415, "content_type", "Send a JSON approval decision")
        turn = UUID(request.match_info["turn"]).hex
        approval = _digest(request.match_info["approval"])
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Invalid decision")
        require_fields(body, ("at", "digest", "tag", "approved"))
        at, digest, tag, approved = body["at"], _digest(body["digest"]), _digest(body["tag"]), body["approved"]
        if type(at) is not int or not 0 < at < 2**63 or type(approved) is not bool:
            raise ValueError("Invalid decision")
        if not hmac.compare_digest(tag, self.review_tag(turn, approval, at, digest)):
            return _error(409, "review_changed", "Open the exact approval before deciding")
        async with self.attach() as host:
            if not self.can_decide(host):
                return _error(403, "forbidden", "The workspace host is read-only")
            decision = await host.call("interaction.decide", turn_id=turn, request_id=approval, at=at,
                                       arguments_sha256=digest, approved=approved)
            return web.json_response(decision)


async def serve_web(socket_path, workspace, port, control, announce):
    companion = BrowserCompanion(socket_path, workspace, control=control)
    async with companion.attach():
        pass
    runner = web.AppRunner(companion.app(), access_log=None, keepalive_timeout=10)
    await runner.setup()
    try:
        await web.TCPSite(runner, _LOCAL, port).start()
        companion.authority = f"{_LOCAL}:{runner.addresses[0][1]}"
        companion.origin = f"http://{companion.authority}"
        announce(f"{companion.origin}/#{companion.token}")
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
