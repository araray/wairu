import importlib
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def grader(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    return importlib.import_module("chess_browser_grade")


def _transport_timeout(monkeypatch):
    try:
        from websocket import WebSocketTimeoutException
    except ImportError:
        WebSocketTimeoutException = type("WebSocketTimeoutException", (Exception,), {})
        monkeypatch.setitem(sys.modules, "websocket", SimpleNamespace(WebSocketTimeoutException=WebSocketTimeoutException))
    return WebSocketTimeoutException


class _FakeTransport:
    # Frames are (delay, frame) pairs: recv() advances the fake monotonic clock by
    # `delay` before returning, or raises the transport timeout when the delay
    # exceeds the timeout most recently set by the page.
    def __init__(self, script, clock, timeout_exception):
        self.script = iter(script)
        self.clock = clock
        self.timeout_exception = timeout_exception
        self.sent = []
        self.timeout = 3.0
        self.timeouts = [3.0]

    def send(self, payload):
        self.sent.append(json.loads(payload))

    def gettimeout(self):
        return self.timeout

    def settimeout(self, value):
        self.timeout = value
        self.timeouts.append(value)

    def recv(self):
        delay, frame = next(self.script)
        if delay > self.timeout:
            raise self.timeout_exception("read timed out")
        self.clock[0] += delay
        return json.dumps(frame)


def _page_with_transport(grader, monkeypatch, script, timeout_exception=None):
    clock = [0.0]
    monkeypatch.setattr(grader, "time", SimpleNamespace(monotonic=lambda: clock[0],
                                                         sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    transport = _FakeTransport(script, clock, timeout_exception)
    return grader._Page(transport, "http://127.0.0.1:4000/"), transport, clock


def _load_event(loader):
    return {"method": "Page.lifecycleEvent", "params": {"name": "load", "loaderId": loader}}


def test_navigation_budget_covers_a_delayed_acknowledgement_and_load(grader, monkeypatch):
    _transport_timeout(monkeypatch)
    unrelated = {"method": "Page.lifecycleEvent", "params": {"name": "firstMeaningfulPaint", "loaderId": "other"}}
    # The ack lands after 3s; the load-event receive then takes 3.2s, which is
    # longer than the ordinary 3s timeout but within the shared 8s deadline.
    page, transport, clock = _page_with_transport(grader, monkeypatch, itertools.chain(
        [(0.0, unrelated), (4.4, {"id": 1, "result": {"loaderId": "loader-1"}})],
        [(3.2, _load_event("loader-1")), (0.0, {"id": 2, "result": {}})],
    ))

    page.navigate("http://127.0.0.1:4000/")

    assert [call["method"] for call in transport.sent] == ["Page.navigate", "Page.getFrameTree"]
    assert page.document_loader == "loader-1"
    assert clock[0] < grader._NAVIGATION_BUDGET  # One shared deadline for ack plus load.
    assert transport.timeouts == pytest.approx([3.0, 8.0, 8.0, 3.0, 3.6, 0.4, 3.0])
    assert transport.timeout == 3.0


def test_navigation_deadline_bounds_a_load_that_fails_to_arrive(grader, monkeypatch):
    timeout = _transport_timeout(monkeypatch)
    unrelated = {"method": "Page.lifecycleEvent", "params": {"name": "firstMeaningfulPaint", "loaderId": "other"}}
    # The ack consumes 7.5s of the budget, so polling for the matching loader
    # must time out on the remaining half second instead of the ordinary timeout.
    page, transport, clock = _page_with_transport(grader, monkeypatch, itertools.chain(
        [(7.5, {"id": 1, "result": {"loaderId": "loader-1"}})],
        itertools.repeat((0.5, unrelated)),
    ), timeout)

    with pytest.raises(grader.GradeFailure, match="page_navigation_deadline_exceeded") as failure:
        page.navigate("http://127.0.0.1:4000/")

    assert str(failure.value) == "page_navigation_deadline_exceeded"
    assert [call["method"] for call in transport.sent] == ["Page.navigate", "Page.getFrameTree"]  # Sent once, never retried.
    assert clock[0] <= grader._NAVIGATION_BUDGET + 0.5
    assert "127.0.0.1" not in str(failure.value) and "Page.navigate" not in str(failure.value)
    assert transport.timeouts[-1] == 3.0  # Restored even on the deadline failure.


def test_navigation_restores_the_ordinary_transport_timeout_on_success_and_failure(grader, monkeypatch):
    timeout = _transport_timeout(monkeypatch)
    unrelated = {"method": "Page.lifecycleEvent", "params": {"name": "firstMeaningfulPaint", "loaderId": "other"}}

    # Each poll receive stalls longer than the shrinking remaining budget, so the
    # fake transport raises a real WebSocketTimeoutException mid-countdown.
    page, transport, _ = _page_with_transport(grader, monkeypatch, itertools.repeat((3.5, unrelated)), timeout)
    with pytest.raises(grader.GradeFailure, match="page_navigation_deadline_exceeded"):
        page.navigate("http://127.0.0.1:4000/")
    assert transport.timeouts == pytest.approx([3.0, 8.0, 4.5, 1.0, 3.0])
    assert transport.timeout == 3.0  # The ordinary timeout is restored on the failure path too.


def test_chess_browser_uses_a_fresh_app_after_a_renderer_crashes(grader, monkeypatch, tmp_path):
    started = []
    checked = []

    def exercise(workspace, sandbox, scratch_parent, grade, *, timeout):
        renderer = tuple(grader._RENDERERS)[len(started)]
        address = tmp_path / renderer / "chess.sock"
        started.append(address)
        cases = grade(SimpleNamespace(address=address))
        if renderer == "webgl_disabled":
            return {"status": "failed", "cases": cases, "server_exit_code": 134}
        return {"status": "passed", "cases": cases}

    def run(command, **kwargs):
        renderer = command[-1]
        checked.append((renderer, command[command.index("/api") - 1]))
        cases = [{"case": "start_local_game", "renderer": renderer, "passed": True},
                 {"case": "play_move", "renderer": renderer, "passed": renderer == "webgl"}]
        return SimpleNamespace(stdout=json.dumps(cases))

    monkeypatch.setattr(grader.shutil, "which", lambda name: "/test/chrome")
    monkeypatch.setattr(grader, "exercise_chess_app", exercise)
    monkeypatch.setattr(grader.subprocess, "run", run)

    result = grader.grade_chess_browser(tmp_path, [], tmp_path)

    assert checked == [("webgl_disabled", str(started[0].parent)), ("webgl", str(started[1].parent))]
    assert result["status"] == "failed"
    assert result["renderer_outcomes"] == {
        "webgl_disabled": {"status": "failed", "server_exit_code": 134},
        "webgl": {"status": "passed"},
    }
    assert [case["passed"] for case in result["cases"]] == [True, False, True, True]


def test_chess_browser_reports_scoped_asset_failures_without_a_dom_snapshot(grader):
    origin = "http://127.0.0.1:4000/"
    page = grader._Page(None, origin)
    page.document_loader = "active"

    def observe(method, **params):
        page.observe({"method": method, "params": params})

    def response(request, url, status, *, loader="active"):
        observe("Network.responseReceived", requestId=request, loaderId=loader, response={"url": url, "status": status})

    asset = origin + "static/vendor/three.module.min.js?private=fixture-token"
    response("one", asset, 404)
    response("two", asset, 404)
    response("old", origin + "static/stale.js", 404, loader="previous")
    response("external", "https://example.invalid/static/private.js", 404)
    response("image", origin + "static/piece.png", 404)
    response("success", origin + "static/main.js", 200)
    for request in ("blocked", "canceled", "redirected"):
        observe("Network.requestWillBeSent", requestId=request, loaderId="active",
                request={"method": "GET", "url": origin + f"static/{request}.css"})
    observe("Network.requestWillBeSent", requestId="redirected", loaderId="active",
            request={"method": "GET", "url": "https://example.invalid/styles.css"})
    for request in ("blocked", "canceled", "redirected"):
        observe("Network.loadingFailed", requestId=request, canceled=request == "canceled", errorText="private detail")
    observe("Runtime.exceptionThrown", exceptionDetails={"url": origin + "static/main.js?fixture-token",
                                                         "lineNumber": 4, "columnNumber": 8, "text": "private detail"})

    observations = page.failure_observations()
    assert observations["static_asset_failures"] == [
        {"path": "/static/vendor/three.module.min.js", "http_status": 404},
        {"path": "/static/blocked.css", "load_failed": True},
    ]
    assert observations["first_static_exception"] == {"script": "main.js", "line": 5, "column": 9}
    assert "fixture-token" not in str(observations) and "private detail" not in str(observations)
    page.reset_observations()
    assert "static_asset_failures" not in page.failure_observations()


@pytest.mark.parametrize(("present", "visible", "reason"), [
    (False, False, "webgl_canvas_missing"),
    (True, False, "webgl_canvas_hidden"),
    (True, True, "visible_canvas_has_no_webgl_draws"),
])
def test_chess_browser_distinguishes_webgl_startup_failures(grader, monkeypatch, present, visible, reason):
    origin = "http://127.0.0.1:4000/"
    page = grader._Page(None, origin)
    snapshot = {"canvas_present": present, "visible_canvas": visible, "draw_calls": 0}
    if present:
        snapshot["webgl_context"] = {"attempts": 2, "returned": 0}

    def no_draws(*_args, **_kwargs):
        raise grader.GradeFailure("visible_canvas_has_no_webgl_draws")

    page.call = page.navigate = page.click = lambda *_args, **_kwargs: None
    page.evaluate = lambda source: snapshot if source == grader._FAILURE_SNAPSHOT else True
    page.find = lambda *_args, **_kwargs: "game"
    page.canvas_draws = no_draws
    monkeypatch.setattr(grader, "_initial", lambda _state: None)

    [failed] = grader._grade_page(page, SimpleNamespace(get=lambda _query: {}), origin, "webgl")

    assert failed["reason"] == reason and failed["passed"] is False
    assert failed["observations"].get("webgl_context") == snapshot.get("webgl_context")


def test_keyboard_move_http_evidence_is_scoped_to_the_fresh_game(grader):
    origin = "http://127.0.0.1:4000/"
    url = origin + "api/games/private-game-id/moves"
    page = grader._Page(None, origin)
    page.document_loader = "active"
    page.evaluate = lambda _expression: None
    page.watch_keyboard_move("private-game-id")

    def request(ident, url, *, loader="active", method="POST"):
        page.observe({"method": "Network.requestWillBeSent", "params": {
            "requestId": ident, "loaderId": loader, "request": {"url": url, "method": method},
        }})

    def response(ident, url, status):
        page.observe({"method": "Network.responseReceived", "params": {
            "requestId": ident, "loaderId": "active", "response": {"url": url, "status": status},
        }})

    request("previous", url, loader="old")
    request("other-game", origin + "api/games/other/moves")
    request("other-method", url, method="GET")
    request("wrong-origin", "http://example.invalid/api/games/private-game-id/moves")
    request("first", url)
    request("second", url)
    response("previous", url, 200)
    response("first", url, 422)
    response("second", "http://example.invalid/private", 200)
    observed = page.failure_observations()["keyboard_move"]
    assert observed == {
        "focused_squares": [], "server_state": "unavailable", "move_request_count": 2, "move_http_statuses": [422, None],
    }
    page.reset_observations()
    assert "keyboard_move" not in page.failure_observations()


@pytest.mark.parametrize(("points", "expected_side"), [
    ({"e2": (120, 189, 0, 102), "e4": (120, 109, 0, 102)}, 48),
    ({"e2": (120, 189, 0, 102), "e4": (120, 169, 0, 102)}, 20),
    ({"e2": (6, 90, 0, 0), "e4": (6, 65, 0, 0)}, 12),
])
def test_canvas_clips_are_bounded_and_disjoint(grader, points, expected_side):
    clips = grader._canvas_clips(points)
    assert all(clip["width"] == clip["height"] == expected_side for clip in clips.values())
    assert all(min(clip["x"], clip["y"]) >= 0 for clip in clips.values())
    assert clips["e4"]["y"] + expected_side <= clips["e2"]["y"]


def test_canvas_clips_reject_indistinguishable_square_centers(grader):
    points = {"e2": (109.8, 120.2, 0, 0), "e4": (112.1, 124.2, 0, 0)}
    with pytest.raises(grader.GradeFailure, match="canvas_square_clip_too_small"):
        grader._canvas_clips(points)


@pytest.mark.parametrize("origin_redrawn", [True, False])
def test_canvas_move_requires_changes_in_both_regions(grader, monkeypatch, origin_redrawn):
    image = pytest.importorskip("PIL.Image")
    points = {"e2": (120, 189, 0, 102), "e4": (120, 109, 0, 102)}
    clicks = []
    page = grader._Page(None, "http://127.0.0.1:4000/")
    page.canvas_point = points.__getitem__
    page.call = lambda *args, **kwargs: None
    page.click_at = lambda x, y: clicks.append((x, y))
    page.canvas_draws = lambda: 604 if len(clicks) == 2 else 402

    def screenshot(clip):
        updated = len(clicks) == 2 and (origin_redrawn or clip["y"] < 250)
        return image.new("RGB", (clip["width"], clip["height"]), "white" if updated else "black")

    page.screenshot_patch = screenshot
    ticks = iter((0, 1, 5))
    monkeypatch.setattr(grader, "time", SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None))
    if origin_redrawn:
        assert grader._play_canvas_move(page, lambda: len(clicks) == 2)["sample_side_px"] == 48
    else:
        with pytest.raises(grader.GradeFailure, match="legal_move_did_not_render_on_canvas"):
            grader._play_canvas_move(page, lambda: len(clicks) == 2)
    assert page.failure_observations()["canvas_move"] == {
        "sample_side_px": 48,
        "server_committed": True,
        "changed_pixels": {"e2": 2304 if origin_redrawn else 0, "e4": 2304},
        "new_draw_calls": 202,
    }


def test_canvas_reports_trusted_pointer_targets_and_redraw_without_a_post(grader, monkeypatch):
    image = pytest.importorskip("PIL.Image")
    origin = "http://127.0.0.1:4000/"
    page = grader._Page(None, origin)
    page.document_loader = "active"
    page.canvas_point = {"e2": (120, 189, 0, 102), "e4": (120, 109, 0, 102)}.__getitem__
    page.call = lambda *args, **kwargs: None
    page.click_at = lambda *args: None
    page.screenshot_patch = lambda clip: image.new("RGB", (clip["width"], clip["height"]))
    draws = iter((277, 301))
    page.canvas_draws = lambda: next(draws)
    expressions = []

    def evaluate(expression):
        expressions.append(expression)
        if expression == "window.__wairuChessPointer?.events()":
            return {"e2": {"pointerdown": "canvas", "pointerup": "canvas", "click": "other"},
                    "e4": {"pointerdown": "canvas", "private": "ignore-me"}}

    page.evaluate = evaluate
    page.watch_move_requests("fresh-game")
    page.observe({
        "method": "Network.requestWillBeSent", "params": {
            "requestId": "stale-response", "loaderId": "previous",
            "request": {"url": origin + "api/games/fresh-game/moves", "method": "POST"},
        },
    })
    ticks = iter((0, 1, 5))
    monkeypatch.setattr(grader, "time", SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None))
    with pytest.raises(grader.GradeFailure, match="canvas_move_missing_from_backend"):
        grader._play_canvas_move(page, lambda: False)
    assert expressions[1:3] == ['window.__wairuChessPointer?.choose("e2")',
                                'window.__wairuChessPointer?.choose("e4")']
    assert page.failure_observations()["canvas_move"] == {
        "sample_side_px": 48, "server_committed": False, "new_draw_calls": 24,
        "move_request_count": 0, "move_http_statuses": [],
        "trusted_events": {
            "e2": {"pointerdown": "canvas", "pointerup": "canvas", "click": "other"},
            "e4": {"pointerdown": "canvas", "pointerup": None, "click": None},
        },
    }
