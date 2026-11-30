import importlib
from pathlib import Path


def test_chess_browser_reports_scoped_asset_failures_without_a_dom_snapshot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    grader = importlib.import_module("chess_browser_grade")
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
