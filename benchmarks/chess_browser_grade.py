"""Exercise the submitted chess board in an isolated Chromium session."""

from __future__ import annotations

from base64 import b64decode
from contextlib import suppress
from functools import partial
import http.client
from io import BytesIO
import json
from pathlib import Path
import re
import select
import shutil
import socket
from socketserver import BaseRequestHandler, ThreadingTCPServer
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import time
from urllib.request import urlopen

from chess_api_grade import (
    GradeFailure, _AFTER_E4, _GameClient, _ID, _initial, _require, _unchanged, exercise_chess_app,
)

_RENDERERS = {
    "webgl_disabled": ("--disable-webgl", "--disable-gpu"),
    "webgl": ("--use-gl=angle", "--use-angle=swiftshader"),
}
_CANVAS = "canvas[data-chess-webgl]"
_START_LOCAL = '[data-chess-start="local"]'
_ACTIVE_GAME = "[data-chess-game]"
_ASSET_PATH = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:js|mjs|cjs|css)\Z")
_PENDING_ASSET_LIMIT = 64
_ASSET_FAILURE_LIMIT = 8
_MOVE_REQUEST_LIMIT = 8
_NAVIGATION_BUDGET = 8
_PAGE_NAVIGATION_DEADLINE_EXCEEDED = "page_navigation_deadline_exceeded"
_MAX_CANVAS_CLIP_RADIUS = 24
_KEYBOARD_SQUARES = ("e2", "e4")
_FAILURE_SNAPSHOT = """
(() => {
    const canvas = document.querySelector('canvas[data-chess-webgl]');
    const game = document.querySelector('[data-chess-game]');
    const draws = canvas ? window.__wairuChessDraws?.(canvas) : null;
    const webgl = canvas ? window.__wairuChessContexts?.(canvas) : null;
    return {
        active_game_id_present: !!game?.dataset.chessGame,
        active_game_marker_visibility: game ? (game.getClientRects().length ? 'visible' : 'hidden') : 'missing',
        canvas_present: !!canvas,
        visible_canvas: !!canvas?.getClientRects().length,
        draw_calls: Number.isSafeInteger(draws) ? draws : null,
        ...(webgl ? {webgl_context: webgl} : {}),
        rendered_squares: Math.min(64, document.querySelectorAll('[data-chess-square]').length),
    };
})();
"""
_DRAW_OBSERVATION = """
(() => {
    const counts = new WeakMap();
    const contexts = new WeakMap();
    Object.defineProperty(window, "__wairuChessDraws", {
        value: canvas => counts.get(canvas) || 0
    });
    Object.defineProperty(window, "__wairuChessContexts", {
        value: canvas => contexts.get(canvas) || {attempts: 0, returned: 0}
    });
    const canvasPrototype = HTMLCanvasElement.prototype;
    const getContext = canvasPrototype.getContext;
    canvasPrototype.getContext = function (...args) {
        if (!["webgl", "webgl2", "experimental-webgl"].includes(args[0])) {
            return Reflect.apply(getContext, this, args);
        }
        const observation = contexts.get(this) || {attempts: 0, returned: 0};
        contexts.set(this, observation);
        observation.attempts++;
        const result = Reflect.apply(getContext, this, args);
        if (result) observation.returned++;
        return result;
    };
    for (const gl of [window.WebGLRenderingContext, window.WebGL2RenderingContext]) {
        for (const key of ["drawArrays", "drawElements", "drawArraysInstanced", "drawElementsInstanced"]) {
            const prototype = gl?.prototype;
            if (!prototype || !Object.hasOwn(prototype, key)) continue;
            const original = prototype[key];
            prototype[key] = function (...args) {
                const result = Reflect.apply(original, this, args);
                counts.set(this.canvas, (counts.get(this.canvas) || 0) + 1);
                return result;
            };
        }
    }
})();
"""
_KEYBOARD_OBSERVATION = """
(() => {
    const squares = {e2: {enter: false, click: false}, e4: {enter: false, click: false}};
    const observe = event => {
        if (!event.isTrusted) return;
        const square = event.target?.closest?.('[data-chess-square]')?.dataset.chessSquare;
        if (!Object.hasOwn(squares, square)) return;
        if (event.type === 'keydown' && event.key === 'Enter') squares[square].enter = true;
        if (event.type === 'click') squares[square].click = true;
    };
    document.addEventListener('keydown', observe, true);
    document.addEventListener('click', observe, true);
    Object.defineProperty(window, '__wairuChessKeyboard', {value: () => squares});
})();
"""
_POINTER_OBSERVATION = """
(() => {
    const events = {e2: {}, e4: {}};
    let square;
    const canvas = document.querySelector('canvas[data-chess-webgl]');
    const observe = event => {
        if (square && event.isTrusted) {
            events[square][event.type] = event.target === canvas ? 'canvas' : 'other';
        }
    };
    for (const kind of ['pointerdown', 'pointerup', 'click']) {
        document.addEventListener(kind, observe, true);
    }
    Object.defineProperty(window, '__wairuChessPointer', {
        value: {
            choose: label => { square = Object.hasOwn(events, label) ? label : null; },
            events: () => events,
        },
    });
})();
"""


class _Bridge(BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
            upstream.settimeout(4)
            self.request.settimeout(4)
            with suppress(OSError):
                upstream.connect(self.server.upstream)
                peers = {self.request: upstream, upstream: self.request}
                while ready := select.select(peers, [], [], 8)[0]:
                    for source in ready:
                        if not (data := source.recv(65536)):
                            return
                        peers[source].sendall(data)


class _Page:
    def __init__(self, connection, origin):
        self.connection = connection
        self.game_url = f"{origin}api/games"
        self.static_url = f"{origin}static/"
        self.sequence = 0
        self.loaded_documents = set()
        self.reset_observations()

    def reset_observations(self):
        self.exceptions = 0
        self.first_static_exception = None
        self.canvas_move = None
        self.keyboard_move = None
        self.move_url = None
        self.move_requests = {}
        self.game_requests = {}
        self.document_loader = None
        self.static_requests = {}
        self.static_failures = {}

    def static_asset(self, url):
        if not isinstance(url, str) or not url.startswith(self.static_url):
            return None
        name = url[len(self.static_url):len(self.static_url) + 193].partition("?")[0].partition("#")[0]
        return name if len(name) <= 192 and _ASSET_PATH.fullmatch(name) else None

    def record_static_failure(self, loader, asset, **failure):
        if (self.document_loader is None or self.document_loader == loader) and len(self.static_failures) < _ASSET_FAILURE_LIMIT:
            self.static_failures.setdefault((loader, asset), {"path": f"/static/{asset}", **failure})

    def exception_location(self, details):
        frames = details.get("stackTrace", {}).get("callFrames", ())
        for frame in (details, *frames):
            script = self.static_asset(frame.get("url"))
            line, column = frame.get("lineNumber"), frame.get("columnNumber")
            if (script and not script.endswith(".css") and type(line) is int and type(column) is int
                    and min(line, column) >= 0):
                return {"script": script, "line": line + 1, "column": column + 1}
        return None

    def observe(self, frame):
        event = frame.get("method")
        if event == "Runtime.exceptionThrown":
            self.exceptions += 1
            if self.first_static_exception is None:
                self.first_static_exception = self.exception_location(frame["params"]["exceptionDetails"])
        elif event == "Page.lifecycleEvent" and frame["params"]["name"] == "load":
            self.loaded_documents.add(frame["params"]["loaderId"])
        elif event == "Network.requestWillBeSent":
            params = frame["params"]
            request = params["request"]
            request_id = params["requestId"]
            if (request["method"] == "POST" and request["url"] == self.game_url
                    and len(self.game_requests) < 8):
                self.game_requests[request_id] = None
            if (self.move_url is not None and request["method"] == "POST" and request["url"] == self.move_url
                    and params.get("loaderId") == self.document_loader and len(self.move_requests) < _MOVE_REQUEST_LIMIT):
                self.move_requests.setdefault(request_id, None)
            self.static_requests.pop(request_id, None)  # Redirects reuse the request ID.
            if len(self.static_requests) < _PENDING_ASSET_LIMIT and (asset := self.static_asset(request["url"])):
                self.static_requests[request_id] = params.get("loaderId"), asset
        elif event == "Network.responseReceived":
            params = frame["params"]
            response = params["response"]
            status = response["status"]
            if params["requestId"] in self.game_requests:
                self.game_requests[params["requestId"]] = status
            if (params["requestId"] in self.move_requests and response.get("url") == self.move_url
                    and 100 <= status <= 599):
                self.move_requests[params["requestId"]] = int(status)
            if 400 <= status <= 599 and (asset := self.static_asset(response.get("url"))):
                self.static_requests.pop(params["requestId"], None)
                self.record_static_failure(params.get("loaderId"), asset, http_status=int(status))
        elif event in ("Network.loadingFinished", "Network.loadingFailed"):
            params = frame["params"]
            request = self.static_requests.pop(params["requestId"], None)
            if request and event == "Network.loadingFailed" and not params.get("canceled"):
                self.record_static_failure(*request, load_failed=True)

    def call(self, method, **params):
        return self._request(method, None, **params)

    def _request(self, method, deadline, **params):
        self.sequence += 1
        self.connection.send(json.dumps({"id": self.sequence, "method": method, "params": params}))
        # Ordinary CDP roundtrips keep the connection timeout untouched; only a
        # deadline-bounded receive temporarily overrides and then restores it.
        restore = self.connection.gettimeout()
        try:
            while (frame := json.loads(self._receive(deadline))).get("id") != self.sequence:
                self.observe(frame)
        finally:
            if deadline is not None:
                self.connection.settimeout(restore)
        _require("error" not in frame, "browser_protocol_error")
        return frame["result"]

    def _receive(self, deadline):
        if deadline is None:
            return self.connection.recv()
        from websocket import WebSocketTimeoutException

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise GradeFailure(_PAGE_NAVIGATION_DEADLINE_EXCEEDED)
        self.connection.settimeout(remaining)
        try:
            return self.connection.recv()
        except WebSocketTimeoutException:
            raise GradeFailure(_PAGE_NAVIGATION_DEADLINE_EXCEEDED) from None

    def evaluate(self, expression):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True)
        _require("exceptionDetails" not in result, "browser_dom_error")
        return result["result"].get("value")

    def navigate(self, origin):
        self.reset_observations()
        self.loaded_documents.clear()
        # One monotonic deadline covers the Page.navigate acknowledgement and the
        # matching loader's load event; the WebSocket timeout is restored on every exit.
        deadline = time.monotonic() + _NAVIGATION_BUDGET
        navigation = self._request("Page.navigate", deadline, url=origin)
        loader = navigation.get("loaderId")
        _require(loader and "errorText" not in navigation, "page_navigation_failed")
        self.document_loader = loader
        self.static_failures = {key: row for key, row in self.static_failures.items() if key[0] == loader}
        while loader not in self.loaded_documents:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GradeFailure(_PAGE_NAVIGATION_DEADLINE_EXCEEDED)
            # A deadline-bounded roundtrip receives lifecycle events dispatched while the page loads.
            self._request("Page.getFrameTree", deadline)
            remaining = deadline - time.monotonic()
            if loader not in self.loaded_documents and remaining > 0:
                time.sleep(min(0.08, remaining))

    def find(self, selector, expression, *, issue, timeout=4):
        code = f"(() => {{ const node = document.querySelector({json.dumps(selector)}); {expression} }})()"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if value := self.evaluate(code):
                return value
            time.sleep(0.08)
        raise GradeFailure(issue)

    def click(self, selector):
        x, y = self.find(selector, """
            if (!node || node.matches(':disabled, [aria-disabled="true"]') || !node.getClientRects().length) return null;
            node.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
            const box = node.getBoundingClientRect();
            const x = box.left + box.width / 2, y = box.top + box.height / 2;
            return node.contains(document.elementFromPoint(x, y)) ? [x, y] : null;
        """, issue="click_target_not_visible")
        self.click_at(x, y)

    def click_at(self, x, y):
        for action in ("mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", type=action, x=x, y=y, button="left", clickCount=1)

    def canvas_point(self, square):
        return self.find(_CANVAS, f"""
            if (!node || !node.getClientRects().length) return null;
            let point;
            try {{ point = JSON.parse(node.dataset.chessSquarePoints)[{json.dumps(square)}]; }}
            catch {{ return null; }}
            if (!Array.isArray(point) || point.length !== 2
                || !point.every(value => Number.isFinite(value) && value > 0 && value < 1))
                return null;
            node.scrollIntoView({{block: 'center', inline: 'center', behavior: 'instant'}});
            const box = node.getBoundingClientRect();
            const x = box.left + box.width * point[0], y = box.top + box.height * point[1];
            return document.elementFromPoint(x, y) === node ? [x, y, scrollX, scrollY] : null;
        """, issue=f"canvas_square_not_visible_{square}")

    def canvas_draws(self, *, wait=False):
        if wait:
            return self.find(_CANVAS, "return node && window.__wairuChessDraws(node);",
                             issue="visible_canvas_has_no_webgl_draws")
        return self.evaluate(f'window.__wairuChessDraws(document.querySelector({json.dumps(_CANVAS)}))')

    def failure_observations(self, snapshot=None):
        result = {**(snapshot or {}), "game_creation_http_statuses": list(self.game_requests.values()),
                  "javascript_exceptions": self.exceptions, "first_static_exception": self.first_static_exception}
        failures = [row for (loader, _), row in self.static_failures.items() if loader == self.document_loader]
        if failures:
            result["static_asset_failures"] = failures
        if self.canvas_move is not None:
            result["canvas_move"] = self.canvas_observations()
        if self.keyboard_move is not None:
            result["keyboard_move"] = self.keyboard_observations()
        return result

    def watch_move_requests(self, game_id):
        self.move_url = f"{self.game_url}/{game_id}/moves"
        self.move_requests.clear()

    def watch_keyboard_move(self, game_id):
        self.watch_move_requests(game_id)
        self.keyboard_move = {"focused_squares": [], "server_state": "unavailable"}
        self.evaluate(_KEYBOARD_OBSERVATION)

    def keyboard_observations(self):
        return {**self.keyboard_move, **self.move_http_observations()}

    def move_http_observations(self):
        return {"move_request_count": len(self.move_requests), "move_http_statuses": list(self.move_requests.values())}

    def canvas_observations(self):
        return {**self.canvas_move, **(self.move_http_observations() if self.move_url else {})}

    def screenshot_patch(self, clip):
        from PIL import Image

        result = self.call("Page.captureScreenshot", clip={**clip, "scale": 1})
        with Image.open(BytesIO(b64decode(result["data"], validate=True))) as image:
            return image.convert("RGB")

    def press_enter(self, square):
        self.find(_square(square), """
            if (!node || !node.getClientRects().length) return false;
            node.focus();
            return document.activeElement === node;
        """, issue="square_not_keyboard_focusable")
        self.keyboard_move["focused_squares"].append(square)
        for action in ("keyDown", "keyUp"):
            self.call("Input.dispatchKeyEvent", type=action, key="Enter", code="Enter", windowsVirtualKeyCode=13,
                      **({"text": "\r"} if action == "keyDown" else {}))


def _square(square):
    return f'[data-chess-square="{square}"]'


def _played_e2e4(state):
    return state["history"] == ["e2e4"] and state["fen"].split()[:2] == [_AFTER_E4, "b"]


def _play_keyboard_move(page, client, fresh):
    from websocket import WebSocketException

    diagnostic_errors = (GradeFailure, OSError, ValueError, http.client.HTTPException, WebSocketException)
    served = None
    with suppress(*diagnostic_errors):
        page.watch_keyboard_move(fresh["id"])
    try:
        for square in _KEYBOARD_SQUARES:
            page.press_enter(square)
        page.find(_square("e4") + '[data-chess-piece="P"]', "return !!node?.getClientRects().length;",
                  issue="legal_move_did_not_render")
        served = client.get(fresh)
        _require(_played_e2e4(served), "rendered_move_missing_from_backend")
    finally:
        if served is None:
            with suppress(*diagnostic_errors):
                served = client.get(fresh)
        if served is not None:
            if _played_e2e4(served):
                page.keyboard_move["server_state"] = "expected_move"
            elif (served["fen"], served["history"]) == (fresh["fen"], fresh["history"]):
                page.keyboard_move["server_state"] = "unchanged"
            else:
                page.keyboard_move["server_state"] = "different_move"
        with suppress(*diagnostic_errors):
            events = page.evaluate("window.__wairuChessKeyboard?.()")
            if isinstance(events, dict) and all(isinstance(events.get(square), dict) for square in _KEYBOARD_SQUARES):
                page.keyboard_move["trusted_events"] = {
                    square: {kind: events[square].get(kind) is True for kind in ("enter", "click")}
                    for square in _KEYBOARD_SQUARES
                }
    return page.keyboard_observations()


def _grade_page(page, client, origin, renderer, *, startup_only=False):
    from websocket import WebSocketException

    checks = []
    webgl = renderer == "webgl"
    initial = None
    page.call("Page.enable")
    page.call("Page.setLifecycleEventsEnabled", enabled=True)
    page.call("Runtime.enable")
    page.call("Network.enable")

    if webgl:
        _require(page.evaluate("""!!(document.createElement('canvas').getContext('webgl2')
                                 || document.createElement('canvas').getContext('webgl'))"""), "software_webgl_unavailable")
        page.call("Page.addScriptToEvaluateOnNewDocument", source=_DRAW_OBSERVATION)

    def check(name, operation):
        started = time.monotonic()
        try:
            observations = operation()
            case = {"passed": True, **({"observations": observations} if observations else {})}
        except GradeFailure as exc:
            case = {"passed": False, "reason": str(exc)}
            snapshot = None
            with suppress(GradeFailure, OSError, ValueError, WebSocketException):
                snapshot = page.evaluate(_FAILURE_SNAPSHOT)
            if case["reason"] == "visible_canvas_has_no_webgl_draws" and snapshot:
                if snapshot["canvas_present"] is False:
                    case["reason"] = "webgl_canvas_missing"
                elif snapshot["visible_canvas"] is False:
                    case["reason"] = "webgl_canvas_hidden"
            case["observations"] = page.failure_observations(snapshot)
        except (OSError, ValueError, http.client.HTTPException, WebSocketException) as exc:
            case = {"passed": False, "reason": "browser_connection_failed", "detail": type(exc).__name__}
            if page.keyboard_move is not None:
                case["observations"] = {"keyboard_move": page.keyboard_observations()}
            if page.canvas_move is not None:
                case["observations"] = {"canvas_move": page.canvas_observations()}
        checks.append({"case": name, "renderer": renderer, "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                       **case})
        return case["passed"]

    def open_game(previous=None):
        page.navigate(origin)
        page.click(_START_LOCAL)
        ident = page.find(_ACTIVE_GAME, f"""
            const id = node?.dataset.chessGame;
            return node?.getClientRects().length && id !== {json.dumps(previous)} ? id : null;
        """, issue="game_never_rendered")
        _require(isinstance(ident, str) and _ID.fullmatch(ident), "invalid_browser_game_id")
        initial = client.get({"id": ident})
        _initial(initial)
        if webgl:
            _require(page.evaluate('typeof window.__wairuChessDraws === "function"'), "webgl_observer_unavailable")
            page.canvas_draws(wait=True)
            page.canvas_point("e2")
        else:
            page.find(_square("e2") + '[data-chess-piece="P"]', "return !!node?.getClientRects().length;",
                      issue="initial_pawn_not_rendered")
        return initial

    def start():
        nonlocal initial
        initial = open_game()
        return {"draw_calls": page.canvas_draws()} if webgl else None

    def reject_illegal():
        for square in ("e2", "e5"):
            if webgl:
                page.click_at(*page.canvas_point(square)[:2])
            else:
                page.click(_square(square))
        deadline = time.monotonic() + 0.75
        while time.monotonic() < deadline:
            _unchanged(client.get(initial), initial, "illegal_browser_move_changed_game")
            time.sleep(0.1)
        if not webgl:
            page.find(_square("e2") + '[data-chess-piece="P"]', "return !!node?.getClientRects().length;",
                      issue="illegal_move_changed_rendered_board")

    def play_legal():
        fresh = open_game(initial["id"])
        if webgl:
            page.watch_move_requests(fresh["id"])
            observations = _play_canvas_move(page, lambda: _played_e2e4(client.get(fresh)))
        else:
            observations = {"keyboard_move": _play_keyboard_move(page, client, fresh)}
        _unchanged(client.get(initial), initial, "illegal_browser_move_changed_game")
        return observations

    if check("start_local_game", start) and not startup_only:
        check("reject_illegal_square", reject_illegal)
        check("play_move_on_canvas" if webgl else "play_move_by_keyboard", play_legal)
    return checks


def _canvas_clips(points):
    """Keep both samples separate and inside the document's top and left edges."""
    centers = {square: (round(x + scroll_x), round(y + scroll_y))
               for square, (x, y, scroll_x, scroll_y) in points.items()}
    (source_x, source_y), (target_x, target_y) = centers.values()
    separation = max(abs(source_x - target_x), abs(source_y - target_y))
    radius = min(_MAX_CANVAS_CLIP_RADIUS, separation // 2, source_x, source_y, target_x, target_y)
    _require(radius >= 3, "canvas_square_clip_too_small")
    return {square: {"x": x - radius, "y": y - radius, "width": 2 * radius, "height": 2 * radius}
            for square, (x, y) in centers.items()}


def _play_canvas_move(page, verify_move):
    from PIL import ImageChops
    from websocket import WebSocketException

    points = {square: page.canvas_point(square) for square in ("e2", "e4")}
    clips = _canvas_clips(points)
    observation = {"sample_side_px": clips["e2"]["width"], "server_committed": False, "new_draw_calls": 0}
    page.canvas_move = observation
    page.call("Input.dispatchMouseEvent", type="mouseMoved", x=0, y=0)
    before = {square: page.screenshot_patch(clip) for square, clip in clips.items()}
    first_draws = page.canvas_draws()
    diagnostic_errors = (GradeFailure, OSError, ValueError, http.client.HTTPException, WebSocketException)
    observe_pointer = page.move_url is not None
    if observe_pointer:
        with suppress(*diagnostic_errors):
            page.evaluate(_POINTER_OBSERVATION)
    for square in points:
        if observe_pointer:
            with suppress(*diagnostic_errors):
                page.evaluate(f"window.__wairuChessPointer?.choose({json.dumps(square)})")
        page.click_at(*page.canvas_point(square)[:2])
    if observe_pointer:
        with suppress(*diagnostic_errors):
            events = page.evaluate("window.__wairuChessPointer?.events()")
            if isinstance(events, dict) and all(isinstance(events.get(square), dict) for square in points):
                observation["trusted_events"] = {
                    square: {kind: target if (target := events[square].get(kind)) in ("canvas", "other") else None
                             for kind in ("pointerdown", "pointerup", "click")}
                    for square in points
                }
    page.call("Input.dispatchMouseEvent", type="mouseMoved", x=0, y=0)
    deadline = time.monotonic() + 4
    server_committed = False
    while time.monotonic() < deadline:
        server_committed = server_committed or verify_move()
        observation["server_committed"] = server_committed
        if server_committed and (draws := page.canvas_draws()) > first_draws:
            changed = {
                square: sum(max(pixel) >= 8 for pixel in ImageChops.difference(
                    before[square], page.screenshot_patch(clip),
                ).getdata())
                for square, clip in clips.items()
            }
            observation.update(changed_pixels=changed, new_draw_calls=draws - first_draws)
            if min(changed.values()) >= 6 and verify_move():
                return page.canvas_observations()
        time.sleep(0.1)
    if not server_committed:
        with suppress(*diagnostic_errors):
            if type(draws := page.canvas_draws()) is int:
                observation["new_draw_calls"] = max(0, draws - first_draws)
    raise GradeFailure("legal_move_did_not_render_on_canvas" if server_committed else "canvas_move_missing_from_backend")


def _connect_chrome(profile, process):
    from websocket import WebSocketException, create_connection

    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        _require(process.poll() is None, "chrome_exited")
        try:
            port, *_ = (profile / "DevToolsActivePort").read_text().splitlines()
            with urlopen(f"http://127.0.0.1:{int(port)}/json/list", timeout=1) as stream:
                pages = json.load(stream)
            for target in pages:
                if target.get("type") == "page":
                    return create_connection(target["webSocketDebuggerUrl"], suppress_origin=True, timeout=3)
        except (OSError, ValueError, WebSocketException):
            pass
        time.sleep(0.1)
    raise GradeFailure("chrome_protocol_timeout")


def _inside_sandbox(chrome, address, renderer, *, startup_only=False):
    with ThreadingTCPServer(("127.0.0.1", 0), _Bridge) as proxy:
        proxy.daemon_threads = True
        proxy.upstream = address
        thread = Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        profile = Path("/tmp/profile")
        try:
            with subprocess.Popen([
                chrome, "--headless", "--no-sandbox", "--no-zygote", "--disable-dev-shm-usage",
                *_RENDERERS[renderer], "--disable-crash-reporter", "--disable-breakpad",
                "--disable-background-networking", "--disable-component-update", "--disable-sync", "--disable-extensions",
                "--no-first-run", "--no-default-browser-check", "--metrics-recording-only", "--remote-debugging-port=0",
                f"--user-data-dir={profile}", "--window-size=1000,800", "about:blank",
            ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
                try:
                    connection = _connect_chrome(profile, process)
                    try:
                        origin = f"http://127.0.0.1:{proxy.server_address[1]}/"
                        return _grade_page(_Page(connection, origin), _GameClient(address), origin, renderer,
                                           startup_only=startup_only)
                    finally:
                        connection.close()
                finally:
                    process.kill()
        finally:
            proxy.shutdown()
            thread.join()


def grade_chess_browser(workspace, sandbox, scratch_parent, *, startup_only=False):
    schema = {"schema": "wairu.chess.browser_startup.v1" if startup_only else "wairu.chess.browser.v2",
              "renderers": list(_RENDERERS)}
    if not (chrome := shutil.which("google-chrome") or shutil.which("chromium")):
        return {**schema, "status": "browser_unavailable", "cases": []}

    def grade_renderer(client, renderer):
        with TemporaryDirectory(prefix=".browser-", dir=scratch_parent) as scratch:
            source = Path(__file__).resolve().parent
            command = [*sandbox, "--unshare-net", "--bind", scratch, "/tmp",
                       "--ro-bind", str(source / Path(__file__).name), "/grade/browser.py",
                       "--ro-bind", str(source / "chess_api_grade.py"), "/grade/chess_api_grade.py",
                       "--ro-bind", str(Path(client.address).parent), "/api", "--chdir", "/tmp", "--",
                       sys.executable, "-B", "/grade/browser.py", chrome, "/api/chess.sock", renderer]
            if startup_only:
                command.append("--startup-only")
            try:
                completed = subprocess.run(command, check=True, capture_output=True, timeout=30,
                                           env={"HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
                                                "PATH": "/usr/bin:/bin"})
                return json.loads(completed.stdout)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                return [{"case": "open_browser", "renderer": renderer, "passed": False, "reason": type(exc).__name__}]

    runs = {
        renderer: exercise_chess_app(
            workspace, sandbox, scratch_parent, partial(grade_renderer, renderer=renderer), timeout=38,
        )
        for renderer in _RENDERERS
    }
    cases = [case for run in runs.values() for case in run["cases"]]
    outcomes = {renderer: {key: value for key, value in run.items() if key != "cases"}
                for renderer, run in runs.items()}
    statuses = {run["status"] for run in runs.values()}
    if len(statuses) == 1:
        status = next(iter(statuses))
    else:
        status = "timeout" if "timeout" in statuses else "failed"
    if startup_only and status == "passed" and [
        (case["case"], case["renderer"]) for case in cases
    ] != [("start_local_game", renderer) for renderer in _RENDERERS]:
        status = "incomplete"
    common = next(iter(outcomes.values()))
    if not cases and all(outcome == common for outcome in outcomes.values()):
        return {**schema, **common, "status": status, "cases": cases}
    return {**schema, "status": status, "cases": cases, "renderer_outcomes": outcomes}


if __name__ == "__main__":
    startup_only = sys.argv[-1] == "--startup-only"
    args = sys.argv[1:-1] if startup_only else sys.argv[1:]
    try:
        cases = _inside_sandbox(*args, startup_only=startup_only)
    except (GradeFailure, ImportError, OSError) as exc:
        reason = str(exc) if isinstance(exc, GradeFailure) else type(exc).__name__
        cases = [{"case": "open_browser", "renderer": args[-1], "passed": False, "reason": reason}]
    print(json.dumps(cases))
