"""Serve the local browser client over the workspace's native companion socket."""

import asyncio
import hmac
import json
import re
import secrets
from base64 import b64encode
from contextlib import AsyncExitStack
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from uuid import UUID

from aiohttp import web

from wairu.host.artifact_access import ArtifactAccess
from wairu.host.artifact_document import MARKDOWN_PREVIEW_BYTES, MARKDOWN_TYPE, markdown_document
from wairu.host.browser_grants import BrowserGrant, BrowserGrants, share_address
from wairu.host.client import HostConnectionError, attach_host, interaction_arguments
from wairu.host.protocol import INTERACTION_DENIAL_REASON, HostError, require_fields
from wairu.sessions.darwin_activity import format_darwin_receipt
from wairu.sessions.produced_artifacts import PRODUCED_KINDS
from wairu.sessions.tool_artifacts import image_output_type, speech_output_type
from wairu.sessions.turn_recovery import describe_recovery_phase, recorded_route_row, resend_cursor, retry_timeout_cursor
from wairu.sessions.turn_steering import MAX_STEER_BYTES, validate_steer_text
from wairu.sessions.turn_submissions import MAX_PROMPT_BYTES, submission_digest, validate_prompt
from wairu.sessions.user_questions import ANSWER_JSON_BYTES

_LOCAL = "127.0.0.1"
_DIGEST = re.compile(r"[0-9a-f]{64}")
_GRANT = web.RequestKey("grant", BrowserGrant) if hasattr(web, "RequestKey") else "wairu_browser_grant"
_WORKFLOW_DECIDE = "workflow.approval.decide"
_DARWIN_DECIDE = "darwin.review.decide"
_TURN_PAUSE = "turn.pause"
_TURN_STEER = "turn.steer"
_STEER_RECEIPT = "turn.steer.receipt"
_PROMPT_SUBMIT = "turn.submit"
_PROMPT_TARGET = "turn.submit.target"
_PROMPT_STATUS = "turn.submit.status"
_RETRY_INSPECT = "turn.provider_retry.inspect"
_RETRY_AUTHORIZE = "turn.provider_retry.authorize"
_RETRY_RECEIPT = "turn.provider_retry.receipt"
_QUESTION_METHODS = {"choice": "question", "form": "question.form", "background": "question.background"}
_MEDIA_PREVIEW_BYTES = 20 * 1024 * 1024
_ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
           "/styles.css": ("styles.css", "text/css")}
_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src blob:; media-src blob:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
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


def _artifact_scope(request):
    if "catalog" in request.match_info:
        kind = request.match_info["kind"]
        if kind not in PRODUCED_KINDS:
            raise HostError("not_found", "Unknown artifact producer")
        return kind, request.match_info["catalog"]
    if "run" in request.match_info:
        return "workflow", request.match_info["run"]
    return "turn", request.match_info["turn"]


class BrowserCompanion:
    def __init__(self, socket_path: Path, workspace: Path, *, control: bool, share_origin: str | None = None,
                 job_poll_ms: int = 750, job_output_chars: int = 131072):
        if type(job_poll_ms) is not int or not 100 <= job_poll_ms <= 10000:
            raise ValueError("[wairu.web].job_poll_ms must be an integer from 100 to 10000")
        if type(job_output_chars) is not int or not 8192 <= job_output_chars <= 1048576:
            raise ValueError("[wairu.web].job_output_chars must be an integer from 8192 to 1048576")
        self.socket_path = socket_path
        self.workspace = workspace
        self.control = control
        self.token = secrets.token_hex(32)
        self.review_key = secrets.token_bytes(32)
        self.origin = ""
        self.authority = ""
        self.share = share_address(share_origin) if share_origin is not None else None
        self.job_output = {"poll_ms": job_poll_ms, "max_chars": job_output_chars}
        self.grants = BrowserGrants()
        self.artifact_slots = asyncio.Semaphore(4)

    @staticmethod
    def revoked():
        return _error(401, "token", "This share link is unavailable. Ask the owner for a new link.")

    async def authorized(self, request, handler, remote):
        if not request.path.startswith("/api/"):
            return await handler(request)
        credentials = request.headers.getall("Authorization", [])
        bearer = credentials[0].removeprefix("Bearer ") if len(credentials) == 1 and credentials[0].startswith("Bearer ") else ""
        if not remote:
            if not _DIGEST.fullmatch(bearer) or not hmac.compare_digest(bearer, self.token):
                return _error(401, "token", "Open the companion link printed by Wairu")
            return await handler(request)
        grant = self.grants.authenticate(bearer) if _DIGEST.fullmatch(bearer) else None
        if grant is None:
            return self.revoked()
        key = "turn" if grant.kind == "turn" else "run"
        if request.path != "/api/access" and request.match_info.get(key) != grant.record_id:
            return _error(404, "not_found", "This record is outside the share link")
        request[_GRANT] = grant
        try:
            response = await handler(request)
        except (HostError, OSError, ValueError, web.HTTPException):
            if not self.grants.active(grant):
                return self.revoked()
            raise
        return response if response.prepared or self.grants.active(grant) else self.revoked()

    async def guard(self, request, handler, remote):
        expected_origin, authority = self.share if remote else (self.origin, self.authority)
        origins = request.headers.getall("Origin", [])
        origin = origins[0] if origins else None
        # Link clicks from another site can load the inert HTML shell. API and
        # other requests still have to be same-origin.
        landing = (remote and request.path == "/" and request.method == "GET" and origin is None
                   and request.headers.get("Sec-Fetch-Mode") == "navigate"
                   and request.headers.get("Sec-Fetch-Dest") == "document")
        if (
            request.headers.getall("Host", []) != [authority]
            or len(origins) > 1
            or (origin is not None and origin != expected_origin)
            or (not landing and request.headers.get("Sec-Fetch-Site", "none") not in {"none", "same-origin"})
            or (request.method in {"POST", "DELETE"} and origin != expected_origin)
        ):
            reply = _error(403, "origin", "Open the link at the configured companion origin")
        else:
            try:
                reply = await self.authorized(request, handler, remote)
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

    def app(self, *, remote=False):
        @web.middleware
        async def guard(request, handler):
            return await self.guard(request, handler, remote)

        app = web.Application(middlewares=[guard], client_max_size=4096)
        for path in _ASSETS:
            app.router.add_get(path, self.asset)
        app.router.add_get("/api/access", self.access, allow_head=False)

        turn = "/api/turns/{turn}"
        workflow = "/api/workflows/{run}"
        step = workflow + "/steps/{step}"
        for path, handler in (
            (turn, self.transcript), (turn + "/text/{seq}", self.transcript_text), (turn + "/diff", self.diff),
            (turn + "/approvals/{approval}", self.approval),
            (turn + "/darwin-approvals/{approval}", self.darwin_approval),
            (workflow, self.workflow),
            (step + "/approvals/{approval}", self.workflow_approval), (step + "/children/{child}", self.workflow_timeline),
        ):
            app.router.add_get(path, handler, allow_head=False)
        app.router.add_post(turn + "/approvals/{approval}", self.decide)
        app.router.add_post(turn + "/darwin-approvals/{approval}", self.decide_darwin)
        app.router.add_post(step + "/approvals/{approval}", self.decide_workflow)
        catalogs = (turn, workflow) if remote else (turn, workflow, "/api/deliverables/{kind}/{catalog}")
        for scope in catalogs:
            path = scope + "/artifacts"
            app.router.add_get(path, self.artifacts, allow_head=False)
            app.router.add_get(path + "/{artifact}", self.artifact, allow_head=False)
            app.router.add_get(path + "/{artifact}/content", self.artifact_content, allow_head=False)
            app.router.add_get(path + "/{artifact}/document", self.artifact_document, allow_head=False)
        if not remote:
            for path, handler in (
                ("/api/turns", self.turns), ("/api/workflows", self.workflows), (turn + "/plan", self.plan),
                (turn + "/jobs", self.jobs), (turn + "/jobs/{job}", self.job),
                (turn + "/questions", self.questions), (turn + "/questions/{kind}/{question}", self.question),
                (turn + "/pause/{command}", self.pause_status),
                (turn + "/steering/{command}", self.steering_status),
                (turn + "/prompts/{command}", self.prompt_status),
                (turn + "/provider-retry", self.provider_recovery),
                ("/api/deliverables", self.artifact_catalogs),
            ):
                app.router.add_get(path, handler, allow_head=False)
            app.router.add_post(turn + "/questions/{kind}/{question}", self.answer_question)
            app.router.add_post(turn + "/pause", self.pause_turn)
            app.router.add_post(turn + "/steering", self.steer_turn)
            app.router.add_post(turn + "/prompts", self.submit_prompt)
            app.router.add_post(turn + "/prompts/{command}", self.prompt_status)
            app.router.add_post(turn + "/provider-retry", self.authorize_provider_retry)
            if self.share:
                app.router.add_get("/api/share/grants", self.list_grants, allow_head=False)
                app.router.add_post("/api/share/grants", self.create_grant)
                app.router.add_delete("/api/share/grants/{grant_id}", self.revoke_grant)
        return app

    def attach(self):
        return attach_host(self.socket_path, workspace=self.workspace)

    def approval_control(self, request):
        grant = request.get(_GRANT)
        return self.control and (grant is None or (grant.role == "controller" and self.grants.active(grant)))

    def can_decide(self, request, host, capability="interaction.decide"):
        return self.approval_control(request) and capability in host.hello["capabilities"]

    async def access(self, request):
        grant = request.get(_GRANT)
        return web.json_response({"share_enabled": grant is None and self.share is not None,
                                  "scope": grant.view() if grant is not None else None,
                                  **({"job_output": self.job_output} if grant is None else {})})

    async def list_grants(self, request):
        return web.json_response({"grants": self.grants.list()})

    async def create_grant(self, request):
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType(reason="Send a JSON grant request")
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Invalid grant")
        require_fields(body, ("kind", "record_id", "role", "minutes"))
        kind, role, minutes = (body[key] for key in ("kind", "role", "minutes"))
        record = UUID(body["record_id"]).hex if isinstance(body["record_id"], str) else None
        if record is None or kind not in ("turn", "workflow") or role not in ("observer", "controller"):
            raise HostError("invalid_params", "Choose an exact turn or workflow and a share role")
        if type(minutes) is not int or not 1 <= minutes <= 1440:
            raise HostError("invalid_params", "Use a lifetime from one to 1440 minutes")
        if role == "controller" and not self.approval_control(request):
            raise HostError("forbidden", "Start the browser with --control and use a writable host")
        capability = "interaction.decide" if kind == "turn" else _WORKFLOW_DECIDE
        async with self.attach() as host:
            view = None
            if kind == "turn":
                view = await host.turn_transcript_snapshot(record, limit=1)
                if view.get("engine") == "darwin":
                    capability = _DARWIN_DECIDE
            if role == "controller" and not self.can_decide(request, host, capability):
                raise HostError("forbidden", "Start the browser with --control and use a writable host")
            if view is None:
                await host.workflow_view(record)
        grant, secret = self.grants.issue(kind, record, role, minutes)
        return web.json_response({"grant": grant.view(), "link": f"{self.share[0]}/#{secret}"}, status=201)

    async def revoke_grant(self, request):
        self.grants.revoke(UUID(request.match_info["grant_id"]).hex)
        return web.json_response({"grants": self.grants.list()})

    async def asset(self, request):
        name, mime = _ASSETS[request.path]
        return web.Response(body=files("wairu.host").joinpath("web_assets", name).read_bytes(), content_type=mime)

    async def turns(self, request):
        async with self.attach() as host:
            options = {"include_darwin": True} if host.hello.get("browser_darwin") == 1 else {}
            result = await host.call("session.list", limit=60, **options)
            return web.json_response({**result, "workspace": str(self.workspace), "control": self.can_decide(request, host)})

    async def transcript(self, request):
        options = {key: _integer(request.query[key]) for key in ("after", "through") if key in request.query}
        current = "through" not in options
        async with self.attach() as host:
            turn = UUID(request.match_info["turn"]).hex
            view = await host.turn_transcript_snapshot(turn, **options)
            view["jobs_view"] = (request.get(_GRANT) is None and "job.list" in host.hello["capabilities"]
                                 and (view.get("engine") != "darwin" or host.hello.get("darwin_jobs") == 1))
            steering_at = view.pop("steering_at", None)
            if view.get("engine") == "darwin" and host.hello.get("browser_darwin") == 1:
                target = await self.darwin_transcript(request, host, view, current=current)
            else:
                if current and view["turn_state"] == "open" and "session.live" in host.hello["capabilities"]:
                    view["live"] = await host.read_live_response(turn)
                view["control"] = self.can_decide(request, host)
                view["question_view"] = request.get(_GRANT) is None and "question.pending" in host.hello["capabilities"]
                view["provider_recovery"] = request.get(_GRANT) is None and _RETRY_INSPECT in host.hello["capabilities"]
                target = view.pop("pause_target", None)
            if current and request.get(_GRANT) is None and f"{_TURN_PAUSE}.target" in host.hello["capabilities"]:
                view["pause_control"] = self.can_decide(request, host, _TURN_PAUSE)
                if target and target["state"] != "idle":
                    if target["turn_id"] != turn or target["at"] != view["through_seq"]:
                        raise HostConnectionError("Unexpected pause coordinates")
                    view["pause"] = {"state": target["state"]}
                    if target["state"] == "ready" and view["pause_control"]:
                        at = target["at"]
                        view["pause"]["review"] = {"at": at, "tag": self.review_tag(request, _TURN_PAUSE, turn, at)}
            if current and request.get(_GRANT) is None and self.can_decide(request, host, _TURN_STEER):
                view["steering_control"] = True
                if steering_at is not None:
                    if type(steering_at) is not int or not 0 < steering_at == view["next_after"] == view["through_seq"]:
                        raise HostConnectionError("Unexpected steering coordinates")
                    view["steering"] = {"at": steering_at, "tag": self.review_tag(request, _TURN_STEER, turn, steering_at),
                                        "max_bytes": MAX_STEER_BYTES}
            if current and request.get(_GRANT) is None and host.hello.get("mixed_turn_submissions") == 1:
                if _PROMPT_STATUS in host.hello["capabilities"]:
                    view["prompt_receipts"] = True
                if self.can_decide(request, host, _PROMPT_SUBMIT) and _PROMPT_TARGET in host.hello["capabilities"]:
                    view["prompt_target"] = await self.prompt_target(request, host, view)
            return web.json_response(view)

    async def prompt_target(self, request, host, view):
        turn = view["turn_id"]
        try:
            target = await host.turn_submission_target(turn)
        except HostError as error:
            if error.error["code"] == "not_found":
                return None
            raise
        if (target["state"] == "ready" and target["turn_id"] == turn
                and target["seq"] == view["next_after"] == view["through_seq"]):
            at = target["at"]
            target["review"] = {"at": at, "tag": self.review_tag(request, _PROMPT_SUBMIT, turn, at),
                                "max_bytes": MAX_PROMPT_BYTES}
        return target

    async def darwin_transcript(self, request, host, view, *, current):
        cursor, end = view["after"], view["next_after"]
        entries = {row["seq"]: row for row in view["records"]}
        while True:
            activity = await host.darwin_activity(view["turn_id"], after=cursor, through=end)
            for row in activity["records"]:
                if row["seq"] not in entries:
                    entries[row["seq"]] = {"seq": row["seq"], "at": row["at"], "kind": "darwin.activity",
                                           "text": format_darwin_receipt({**row, "sequence": row["seq"]})}
            cursor = activity["next_after"]
            if cursor == end:
                break
        view["records"] = [entries[seq] for seq in sorted(entries)]
        view["control"] = activity["interactive"] and self.can_decide(request, host, _DARWIN_DECIDE)
        view["question_view"] = request.get(_GRANT) is None and bool(activity.get("questions_enabled"))
        view["provider_recovery"] = (request.get(_GRANT) is None and activity["interactive"]
                                     and host.hello.get("darwin_provider_retry") == 1
                                     and _RETRY_INSPECT in host.hello["capabilities"])
        if current:
            review = activity["review"]
            view["pending"] = [review] if review else []
            view["owner_active"] = activity["owner_active"]
            view["local_review"] = activity["local_review"]
            return activity.get("pause_target")
        return None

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
            return web.json_response(await host.artifacts(*_artifact_scope(request), after=after, through=through))

    async def artifact_catalogs(self, request):
        before = _integer(request.query["before"], 1) if "before" in request.query else None
        async with self.attach() as host:
            return web.json_response(await host.artifact_catalogs(kind=request.query.get("kind"), before=before))

    async def artifact(self, request):
        expected = _digest(request.query.get("expected"))
        offset = _integer(request.query.get("offset", "0"))
        async with self.attach() as host:
            view, _ = await host.open_artifact(*_artifact_scope(request), request.match_info["artifact"],
                                               offset=offset, limit=8192, expected=expected)
            return web.json_response(view)

    def artifact_access(self, request):
        return ArtifactAccess(self.workspace, *_artifact_scope(request), socket_path=self.socket_path)

    async def artifact_document(self, request):
        expected = _digest(request.query.get("expected"))
        access = self.artifact_access(request)
        async with self.artifact_slots, access.transfer(request.match_info["artifact"], expected=expected) as (record, chunks):
            if record.get("media_type") != MARKDOWN_TYPE:
                raise web.HTTPUnsupportedMediaType(reason="Document preview requires retained Markdown")
            if record["retained_bytes"] > MARKDOWN_PREVIEW_BYTES:
                raise web.HTTPRequestEntityTooLarge(max_size=MARKDOWN_PREVIEW_BYTES, actual_size=record["retained_bytes"])
            data = b"".join([part async for part in chunks])
            elements = await asyncio.to_thread(markdown_document, data)
        return web.json_response({"sha256": record["sha256"], "elements": elements})

    async def artifact_content(self, request):
        expected = _digest(request.query.get("expected"))
        preview = request.query.get("preview") == "1"
        grant = request.get(_GRANT)
        access = self.artifact_access(request)
        async with self.artifact_slots, access.transfer(request.match_info["artifact"], expected=expected) as (record, chunks):
            size = record["retained_bytes"]
            if preview and size > _MEDIA_PREVIEW_BYTES:
                raise web.HTTPRequestEntityTooLarge(max_size=_MEDIA_PREVIEW_BYTES, actual_size=size)
            if grant is not None and not self.grants.active(grant):
                return self.revoked()
            first = await anext(chunks, b"")
            headers = {**_HEADERS, "Content-Disposition": "attachment", "Content-Type": "application/octet-stream",
                       "Content-Length": str(size), "X-Wairu-Artifact-SHA256": record["sha256"]}
            if preview:
                declared = record.get("media_type")
                observed = image_output_type(first) or speech_output_type(first, "mp3" if declared == "audio/mpeg" else None)
                if observed == "application/octet-stream" or declared != observed:
                    raise web.HTTPUnsupportedMediaType(reason="Retained bytes do not match a supported media preview")
                headers["X-Wairu-Preview-Type"] = observed
            if grant is not None and not self.grants.active(grant):
                return self.revoked()
            reply = web.StreamResponse(headers=headers)
            await reply.prepare(request)
            try:
                while first:
                    if grant is not None and not self.grants.active(grant):
                        raise ConnectionAbortedError("Artifact grant ended")
                    async with asyncio.timeout(15):
                        await reply.write(first)
                    first = await anext(chunks, b"")
                await reply.write_eof()
            except (OSError, HostError):
                # A prepared response can only be interrupted. Its declared
                # length and the client's final digest reject a partial transfer.
                reply.force_close()
                if transport := request.transport:
                    transport.abort()
            return reply

    def review_tag(self, request, *coordinates):
        grant = request.get(_GRANT)
        message = json.dumps((grant.id if grant else "local", *coordinates), separators=(",", ":")).encode("ascii")
        return hmac.digest(self.review_key, message, "sha256").hex()

    async def decision_body(self, request, *fields, optional=()):
        if not self.approval_control(request):
            raise HostError("forbidden", "This browser companion is read-only")
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType(reason="Send a JSON approval decision")
        body = await request.json()
        if not isinstance(body, dict) or type(body.get("approved")) is not bool:
            raise ValueError("Invalid decision")
        require_fields(body, ("tag", "approved", *fields), optional)
        return body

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
            if self.can_decide(request, host):
                at, digest = record["through_seq"], _digest(record["arguments_sha256"])
                view["review"] = {"at": at, "digest": digest, "tag": self.review_tag(request, "turn", turn, approval, at, digest)}
                if INTERACTION_DENIAL_REASON in host.hello["capabilities"]:
                    view["denial_reason_supported"] = True
            return web.json_response(view)

    async def decide(self, request):
        body = await self.decision_body(request, "at", "digest", optional=("denial_reason",))
        turn = UUID(request.match_info["turn"]).hex
        approval = _digest(request.match_info["approval"])
        at, digest, tag, approved = body["at"], _digest(body["digest"]), _digest(body["tag"]), body["approved"]
        if type(at) is not int or not 0 < at < 2**63:
            raise ValueError("Invalid decision")
        if not hmac.compare_digest(tag, self.review_tag(request, "turn", turn, approval, at, digest)):
            return _error(409, "review_changed", "Open the exact approval before deciding")
        async with self.attach() as host:
            if not self.can_decide(request, host):
                return _error(403, "forbidden", "The workspace host is read-only")
            reason = {"denial_reason": body["denial_reason"]} if "denial_reason" in body else {}
            decision = await host.call("interaction.decide", turn_id=turn, request_id=approval, at=at,
                                       arguments_sha256=digest, approved=approved, **reason)
            return web.json_response(decision)

    async def darwin_approval(self, request):
        turn = UUID(request.match_info["turn"]).hex
        review_id = _digest(request.match_info["approval"])
        async with self.attach() as host:
            record = await host.call("darwin.review.read", turn_id=turn, review_id=review_id)
            if record.get("turn_id") != turn:
                raise HostConnectionError("Unexpected Darwin review coordinates")
            if decision := record.get("decision"):
                if decision.get("turn_id") != turn or decision.get("review_id") != review_id:
                    raise HostConnectionError("Unexpected Darwin decision coordinates")
                return web.json_response({**decision, "state": "decided"})
            offer = record.get("review")
            if not offer or offer.get("review_id") != review_id:
                raise HostError("not_found", "No shared Darwin review at this address")
            view = {**offer, "state": "pending" if offer["decision"] == "waiting" else offer["decision"]}
            if view["state"] == "pending" and self.can_decide(request, host, _DARWIN_DECIDE):
                view["review"] = {"tag": self.review_tag(request, "darwin", turn, review_id)}
            return web.json_response(view)

    async def decide_darwin(self, request):
        body = await self.decision_body(request)
        turn = UUID(request.match_info["turn"]).hex
        review_id = _digest(request.match_info["approval"])
        if not hmac.compare_digest(_digest(body["tag"]), self.review_tag(request, "darwin", turn, review_id)):
            return _error(409, "review_changed", "Open the exact Darwin approval before deciding")
        async with self.attach() as host:
            if not self.can_decide(request, host, _DARWIN_DECIDE):
                raise HostError("forbidden", "The workspace host is read-only")
            return web.json_response(await host.call(_DARWIN_DECIDE, turn_id=turn, review_id=review_id,
                                                     approved=body["approved"]))

    async def pause_status(self, request):
        turn = UUID(request.match_info["turn"]).hex
        command = UUID(request.match_info["command"]).hex
        async with self.attach() as host:
            return web.json_response(await host.turn_pause(turn, command))

    async def pause_turn(self, request):
        if not self.approval_control(request):
            raise HostError("forbidden", "This browser companion is read-only")
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType(reason="Send a JSON pause request")
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Invalid pause request")
        require_fields(body, ("at", "command_id", "tag"))
        at = body["at"]
        if type(at) is not int or not 0 < at < 2**63 or not isinstance(body["command_id"], str):
            raise ValueError("Invalid pause coordinates")
        turn = UUID(request.match_info["turn"]).hex
        command = UUID(body["command_id"]).hex
        signed = hmac.compare_digest(_digest(body["tag"]), self.review_tag(request, _TURN_PAUSE, turn, at))
        async with self.attach() as host:
            if not self.can_decide(request, host, _TURN_PAUSE):
                raise HostError("forbidden", "The workspace host is read-only")
            if signed:
                return web.json_response(await host.pause_turn(turn, command, at=at))
            # A replacement bridge can only read a receipt admitted under an earlier review key.
            try:
                receipt = await host.turn_pause(turn, command)
            except HostError as error:
                if error.error["code"] != "not_found":
                    raise
            else:
                if receipt["at"] == at:
                    return web.json_response(receipt)
            return _error(409, "review_changed", "Refresh the exact recorded turn before pausing")

    async def steering_status(self, request):
        turn = UUID(request.match_info["turn"]).hex
        command = UUID(request.match_info["command"]).hex
        async with self.attach() as host:
            return web.json_response(await host.turn_steering(turn, command))

    async def steer_turn(self, request):
        if not self.approval_control(request):
            raise HostError("forbidden", "This browser companion is read-only")
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType(reason="Send a JSON steering request")
        body = await request.clone(client_max_size=MAX_STEER_BYTES * 6 + 1024).json()
        if not isinstance(body, dict):
            raise ValueError("Invalid steering request")
        require_fields(body, ("at", "command_id", "tag", "text"))
        at = body["at"]
        if type(at) is not int or not 0 < at < 2**63 or not isinstance(body["command_id"], str):
            raise ValueError("Invalid steering coordinates")
        turn = UUID(request.match_info["turn"]).hex
        command = UUID(body["command_id"]).hex
        text = body["text"]
        validate_steer_text(text)
        signed = hmac.compare_digest(_digest(body["tag"]), self.review_tag(request, _TURN_STEER, turn, at))
        async with self.attach() as host:
            if not self.can_decide(request, host, _TURN_STEER):
                raise HostError("forbidden", "The workspace host is read-only")
            if signed:
                return web.json_response(await host.steer_turn(turn, command, at=at, text=text))
            if _STEER_RECEIPT in host.hello["capabilities"]:
                try:
                    return web.json_response(await host.steering_receipt(
                        turn, command, at=at, text_sha256=sha256(text.encode()).hexdigest(),
                    ))
                except HostError as error:
                    if error.error["code"] != "not_found":
                        raise
        return _error(409, "review_changed", "Refresh the exact recorded turn before sending a correction")

    @staticmethod
    async def prompt_body(request, *, submission):
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType(reason="Send a JSON prompt request")
        body = await request.clone(client_max_size=MAX_PROMPT_BYTES * 6 + 1024).json()
        if not isinstance(body, dict):
            raise ValueError("Invalid prompt request")
        require_fields(body, ("at", "text", "tag", "command_id") if submission else ("at", "text"))
        if type(body["at"]) is not int or not 0 < body["at"] < 2**63:
            raise ValueError("Invalid prompt cursor")
        validate_prompt(body["text"])
        return body

    async def submit_prompt(self, request):
        if not self.approval_control(request):
            raise HostError("forbidden", "This browser companion is read-only")
        body = await self.prompt_body(request, submission=True)
        turn = UUID(request.match_info["turn"]).hex
        if not isinstance(body["command_id"], str):
            raise ValueError("Invalid prompt command")
        command = UUID(body["command_id"]).hex
        at = body["at"]
        if not hmac.compare_digest(_digest(body["tag"]), self.review_tag(request, _PROMPT_SUBMIT, turn, at)):
            return _error(409, "review_changed", "Refresh the latest turn before submitting a prompt")
        async with self.attach() as host:
            if not self.can_decide(request, host, _PROMPT_SUBMIT):
                raise HostError("forbidden", "The workspace host is read-only")
            if host.hello.get("mixed_turn_submissions") != 1:
                raise HostError("unavailable", "The workspace host cannot accept mixed prompts")
            return web.json_response(await host.submit_turn(turn, command, at=at, text=body["text"], include_darwin=True))

    async def prompt_status(self, request):
        turn = UUID(request.match_info["turn"]).hex
        command = UUID(request.match_info["command"]).hex
        proof = {}
        if request.method == "POST":
            body = await self.prompt_body(request, submission=False)
            proof["digest"] = submission_digest(body["at"], body["text"], include_darwin=True)
        async with self.attach() as host:
            if _PROMPT_STATUS not in host.hello["capabilities"] or host.hello.get("mixed_turn_submissions") != 1:
                raise HostError("unavailable", "The workspace host cannot verify mixed prompt receipts")
            return web.json_response(await host.turn_submission(turn, command, include_darwin=True, **proof))

    async def provider_recovery(self, request):
        turn = UUID(request.match_info["turn"]).hex
        async with self.attach() as host:
            snapshot = await host.provider_recovery(turn)
            if snapshot.get("turn_id") != turn:
                raise HostConnectionError("Unexpected provider recovery scope")
            at = snapshot["through_seq"]
            control = self.can_decide(request, host, _RETRY_AUTHORIZE)
            view = {"turn_id": turn, "through_seq": at, "control": control}
            if snapshot.get("engine") == "darwin":
                plain, timeout = snapshot["retry_at"], None
                authorization = snapshot["authorization"]
                attempt = snapshot["unconfirmed_attempt"]
                status = "Provider reply unconfirmed" if attempt else "No provider reply needs recovery"
                if snapshot["coordinator_active"]:
                    status = "The owning client is active"
                if authorization:
                    view["authorization_sequence"] = authorization["sequence"]
                view.update(status=status, attempt=attempt, phase=snapshot["attempt_phase"],
                            route=f"{snapshot['provider']}:{snapshot['model']}")
            else:
                plain = resend_cursor(snapshot)
                timeout = retry_timeout_cursor(snapshot, require_verified_route=False)
                view["status"] = describe_recovery_phase(snapshot)
                if route := snapshot.get("recorded_route"):
                    view["route"] = recorded_route_row(route)[1]
                if pending := snapshot.get("recovery"):
                    view.update(step=pending["step"] + 1, attempt_sequence=pending["attempt_sequence"],
                                authorization_sequence=pending.get("authorization_sequence"),
                                http_read_timeout=pending.get("http_read_timeout"))
            if control:
                view["reviews"] = {
                    mode: {"at": cursor, "tag": self.review_tag(request, _RETRY_AUTHORIZE, turn, cursor, mode)}
                    for mode, cursor in (("plain", plain), ("timeout", timeout)) if cursor is not None
                }
            return web.json_response(view)

    async def authorize_provider_retry(self, request):
        if not self.approval_control(request):
            raise HostError("forbidden", "This browser companion is read-only")
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType(reason="Send a JSON provider resend authorization")
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Invalid resend request")
        require_fields(body, ("at", "tag"), optional=("http_read_timeout",))
        at, seconds = body["at"], body.get("http_read_timeout")
        if type(at) is not int or not 0 < at < 2**63:
            raise ValueError("Invalid resend cursor")
        if "http_read_timeout" in body and (type(seconds) is not int or not 0 < seconds < 2**31):
            raise ValueError("Invalid read timeout")
        mode = "timeout" if seconds is not None else "plain"
        turn = UUID(request.match_info["turn"]).hex
        signed = hmac.compare_digest(_digest(body["tag"]), self.review_tag(request, _RETRY_AUTHORIZE, turn, at, mode))
        async with self.attach() as host:
            if not self.can_decide(request, host, _RETRY_AUTHORIZE):
                raise HostError("forbidden", "The workspace host is read-only")
            if signed:
                receipt = await host.authorize_provider_retry(
                    turn, at=at, http_read_timeout=seconds, reconnect=self.attach,
                )
                return web.json_response(receipt)
            if _RETRY_RECEIPT in host.hello["capabilities"]:
                try:
                    receipt = await host.provider_retry_receipt(turn, at=at, http_read_timeout=seconds)
                except HostError as error:
                    if error.error["code"] != "not_found":
                        raise
                else:
                    return web.json_response(receipt)
            return _error(409, "review_changed", "Open provider recovery and review the exact attempt before authorizing")

    async def questions(self, request):
        turn = UUID(request.match_info["turn"]).hex
        after = _integer(request.query.get("after", "0"))
        through = _integer(request.query["through"], after) if "through" in request.query else None
        async with self.attach() as host:
            methods = host.hello["capabilities"]
            items = []
            if not after:
                for kind in ("choice", "form"):
                    if f"{_QUESTION_METHODS[kind]}.pending" in methods:
                        if item := await host.pending_question(turn, form=kind == "form"):
                            title = item["question"] if kind == "choice" else item["questions"][0]["question"]
                            items.append({"kind": kind, "question_id": item["question_id"], "at": item["at"],
                                          "title": title.strip().splitlines()[0][:120]})
            if "question.background.page" in methods:
                page = await host.background_question_page(turn, after=after, through=through, limit=8)
                windows = ([page["foreground"]] if page["foreground"] else []) + page["questions"]
                items.extend({"kind": "background", **item} for item in windows)
                through, next_after = page["through"], page["next_after"]
            else:
                next_after = None
            return web.json_response({"questions": items, "through": through, "next_after": next_after})

    @staticmethod
    def question_coordinates(request):
        turn = UUID(request.match_info["turn"]).hex
        question = _digest(request.match_info["question"])
        method = _QUESTION_METHODS.get(request.match_info["kind"])
        if method is None:
            raise HostError("not_found", "Unknown browser question type")
        return turn, question, method

    async def question(self, request):
        turn, question, method = self.question_coordinates(request)
        async with self.attach() as host:
            record = await host.call(f"{method}.read", turn_id=turn, question_id=question)
            if record.get("turn_id") != turn or record.get("question_id") != question:
                raise HostConnectionError("Unexpected question coordinates")
            if record["state"] in ("open", "pending") and self.can_decide(request, host, f"{method}.answer"):
                at = record["at"]
                record["review"] = {"at": at, "tag": self.review_tag(request, method, turn, question, at)}
            return web.json_response(record)

    async def answer_question(self, request):
        turn, question, method = self.question_coordinates(request)
        if not self.approval_control(request):
            raise HostError("forbidden", "This browser companion is read-only")
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType(reason="Send a JSON question answer")
        body = await request.clone(client_max_size=ANSWER_JSON_BYTES).json()
        if not isinstance(body, dict):
            raise ValueError("Invalid question answer")
        require_fields(body, ("at", "tag", "command_id", "answer"))
        at, tag = body["at"], _digest(body["tag"])
        if type(at) is not int or not 0 < at < 2**63 or not isinstance(body["command_id"], str):
            raise ValueError("Invalid question answer coordinates")
        command = UUID(body["command_id"]).hex
        if not hmac.compare_digest(tag, self.review_tag(request, method, turn, question, at)):
            return _error(409, "review_changed", "Open the exact question before answering")
        async with self.attach() as host:
            if not self.can_decide(request, host, f"{method}.answer"):
                raise HostError("forbidden", "The workspace host is read-only")
            return web.json_response(await host.call(f"{method}.answer", turn_id=turn, question_id=question,
                                                     at=at, command_id=command, answer=body["answer"]))

    async def workflows(self, request):
        async with self.attach() as host:
            return web.json_response({"streams": await host.workflow_catalog(limit=60), "workspace": str(self.workspace),
                                      "control": self.can_decide(request, host, _WORKFLOW_DECIDE)})

    async def workflow(self, request):
        async with self.attach() as host:
            graph = await host.workflow_view(request.match_info["run"])
            if request.get(_GRANT) is not None:
                graph.pop("coding_turn", None)
            return web.json_response({**graph, "control": self.can_decide(request, host, _WORKFLOW_DECIDE)})

    async def workflow_timeline(self, request):
        scope = request.match_info
        async with self.attach() as host:
            return web.json_response(await host.workflow_timeline(scope["run"], scope["step"], scope["child"]))

    async def workflow_approval(self, request):
        scope = request.match_info
        run, step, approval = UUID(scope["run"]).hex, scope["step"], _digest(scope["approval"])
        async with self.attach() as host:
            offer = await host.workflow_approval(run, step, approval, review=True)
            if offer["state"] == "pending" and self.can_decide(request, host, _WORKFLOW_DECIDE):
                offer["review"] = {"tag": self.review_tag(request, "workflow", run, step, approval)}
            return web.json_response(offer)

    async def decide_workflow(self, request):
        body = await self.decision_body(request)
        scope = request.match_info
        run, step, approval = UUID(scope["run"]).hex, scope["step"], _digest(scope["approval"])
        if not hmac.compare_digest(_digest(body["tag"]), self.review_tag(request, "workflow", run, step, approval)):
            return _error(409, "review_changed", "Open the exact workflow approval before deciding")
        async with self.attach() as host:
            if not self.can_decide(request, host, _WORKFLOW_DECIDE):
                return _error(403, "forbidden", "The workspace host is read-only")
            return web.json_response(await host.decide_workflow(run, step, approval, approved=body["approved"]))


async def _listen(stack, app, port):
    runner = web.AppRunner(app, access_log=None, keepalive_timeout=10)
    await runner.setup()
    stack.push_async_callback(runner.cleanup)
    await web.TCPSite(runner, _LOCAL, port).start()
    return f"{_LOCAL}:{runner.addresses[0][1]}"


async def serve_web(socket_path, workspace, port, control, announce, *, share_origin=None, share_port=0, job_output=None):
    if share_port and share_origin is None:
        raise ValueError("Use --share-origin with --share-port")
    companion = BrowserCompanion(socket_path, workspace, control=control, share_origin=share_origin, **(job_output or {}))
    async with companion.attach():
        pass
    async with AsyncExitStack() as stack:
        companion.authority = await _listen(stack, companion.app(), port)
        companion.origin = f"http://{companion.authority}"
        upstream = await _listen(stack, companion.app(remote=True), share_port) if companion.share else None
        announce(f"{companion.origin}/#{companion.token}")
        if upstream is not None:
            announce(f"Tunnel upstream http://{upstream} for {companion.share[0]}")
        await asyncio.Event().wait()
