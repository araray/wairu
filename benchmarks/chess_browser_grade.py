"""Exercise the submitted chess board in an isolated Chromium session."""

from __future__ import annotations

from contextlib import suppress
import http.client
import json
from pathlib import Path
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
    def __init__(self, connection):
        self.connection = connection
        self.sequence = 0

    def call(self, method, **params):
        self.sequence += 1
        self.connection.send(json.dumps({"id": self.sequence, "method": method, "params": params}))
        while (frame := json.loads(self.connection.recv())).get("id") != self.sequence:
            pass
        _require("error" not in frame, "browser_protocol_error")
        return frame["result"]

    def evaluate(self, expression):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True)
        _require("exceptionDetails" not in result, "browser_dom_error")
        return result["result"].get("value")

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
            if (!node || !node.getClientRects().length) return null;
            node.scrollIntoView({block: 'center', inline: 'center'});
            const box = node.getBoundingClientRect();
            const x = box.left + box.width / 2, y = box.top + box.height / 2;
            return node.contains(document.elementFromPoint(x, y)) ? [x, y] : null;
        """, issue="click_target_not_visible")
        for action in ("mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", type=action, x=x, y=y, button="left", clickCount=1)

    def press_enter(self, selector):
        self.find(selector, """
            if (!node || !node.getClientRects().length) return false;
            node.focus();
            return document.activeElement === node;
        """, issue="square_not_keyboard_focusable")
        for action in ("keyDown", "keyUp"):
            self.call("Input.dispatchKeyEvent", type=action, key="Enter", code="Enter", windowsVirtualKeyCode=13,
                      **({"text": "\r"} if action == "keyDown" else {}))


def _square(square):
    return f'[data-chess-square="{square}"]'


def _grade_page(page, client, origin):
    from websocket import WebSocketException

    checks = []

    def check(name, operation):
        started = time.monotonic()
        try:
            result = operation()
            case = {"passed": True}
        except GradeFailure as exc:
            case = {"passed": False, "reason": str(exc)}
        except (OSError, ValueError, http.client.HTTPException, WebSocketException) as exc:
            case = {"passed": False, "reason": "browser_connection_failed", "detail": type(exc).__name__}
        checks.append({"case": name, "elapsed_ms": round((time.monotonic() - started) * 1000, 1), **case})
        return result if case["passed"] else None

    def open_game(previous=None):
        page.call("Page.navigate", url=origin)
        page.click('[data-chess-start="local"]')
        ident = page.find("[data-chess-game]", f"""
            const id = node?.dataset.chessGame;
            return node?.getClientRects().length && id !== {json.dumps(previous)} ? id : null;
        """, issue="game_never_rendered")
        _require(isinstance(ident, str) and _ID.fullmatch(ident), "invalid_browser_game_id")
        initial = client.get({"id": ident})
        _initial(initial)
        page.find(_square("e2") + '[data-chess-piece="P"]', "return !!node?.getClientRects().length;",
                  issue="initial_pawn_not_rendered")
        return initial

    def reject_illegal():
        page.click(_square("e2"))
        page.click(_square("e5"))
        deadline = time.monotonic() + 0.75
        while time.monotonic() < deadline:
            _unchanged(client.get(initial), initial, "illegal_browser_move_changed_game")
            time.sleep(0.1)
        page.find(_square("e2") + '[data-chess-piece="P"]', "return !!node?.getClientRects().length;",
                  issue="illegal_move_changed_rendered_board")
        return True

    def play_legal():
        fresh = open_game(initial["id"])
        page.press_enter(_square("e2"))
        page.press_enter(_square("e4"))
        page.find(_square("e4") + '[data-chess-piece="P"]', "return !!node?.getClientRects().length;",
                  issue="legal_move_did_not_render")
        served = client.get(fresh)
        _require(served["history"] == ["e2e4"] and served["fen"].split()[:2] == [_AFTER_E4, "b"],
                 "rendered_move_missing_from_backend")
        _unchanged(client.get(initial), initial, "illegal_browser_move_changed_game")

    initial = check("start_local_game", open_game)
    if initial:
        check("reject_illegal_square", reject_illegal)
        check("play_move_by_keyboard", play_legal)
    return checks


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


def _inside_sandbox(chrome, address):
    with ThreadingTCPServer(("127.0.0.1", 0), _Bridge) as proxy:
        proxy.daemon_threads = True
        proxy.upstream = address
        thread = Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        profile = Path("/tmp/profile")
        try:
            with subprocess.Popen([
                chrome, "--headless", "--no-sandbox", "--no-zygote", "--disable-dev-shm-usage",
                "--disable-webgl", "--disable-gpu", "--disable-crash-reporter", "--disable-breakpad",
                "--disable-background-networking", "--disable-component-update", "--disable-sync", "--disable-extensions",
                "--no-first-run", "--no-default-browser-check", "--metrics-recording-only", "--remote-debugging-port=0",
                f"--user-data-dir={profile}", "--window-size=1000,800", "about:blank",
            ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
                try:
                    connection = _connect_chrome(profile, process)
                    try:
                        origin = f"http://127.0.0.1:{proxy.server_address[1]}/"
                        return _grade_page(_Page(connection), _GameClient(address), origin)
                    finally:
                        connection.close()
                finally:
                    process.kill()
        finally:
            proxy.shutdown()
            thread.join()


def grade_chess_browser(workspace, sandbox, scratch_parent):
    schema = {"schema": "wairu.chess.browser.v1", "renderer": "webgl_disabled"}
    if not (chrome := shutil.which("google-chrome") or shutil.which("chromium")):
        return {**schema, "status": "browser_unavailable", "cases": []}

    def grade(client):
        with TemporaryDirectory(prefix=".browser-", dir=scratch_parent) as scratch:
            source = Path(__file__).resolve().parent
            command = [*sandbox, "--unshare-net", "--bind", scratch, "/tmp",
                       "--ro-bind", str(source / Path(__file__).name), "/grade/browser.py",
                       "--ro-bind", str(source / "chess_api_grade.py"), "/grade/chess_api_grade.py",
                       "--ro-bind", str(Path(client.address).parent), "/api", "--chdir", "/tmp", "--",
                       sys.executable, "-B", "/grade/browser.py", chrome, "/api/chess.sock"]
            try:
                completed = subprocess.run(command, check=True, capture_output=True, timeout=30,
                                           env={"HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
                                                "PATH": "/usr/bin:/bin"})
                return json.loads(completed.stdout)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                return [{"case": "open_browser", "passed": False, "reason": type(exc).__name__}]

    return {**schema, **exercise_chess_app(workspace, sandbox, scratch_parent, grade)}


if __name__ == "__main__":
    try:
        cases = _inside_sandbox(*sys.argv[1:])
    except (GradeFailure, ImportError, OSError) as exc:
        reason = str(exc) if isinstance(exc, GradeFailure) else type(exc).__name__
        cases = [{"case": "open_browser", "passed": False, "reason": reason}]
    print(json.dumps(cases))
