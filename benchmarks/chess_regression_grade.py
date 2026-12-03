"""Verify Lexichess regression tests in a disposable checkout.

Build the candidate once, run its unmodified tests, then run separate test
processes with one evaluator-owned fault injected into each process.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys


PROMOTION_OPTIONS = {f"missing_promotion_{piece}": piece for piece in "qrbn"}
PROMOTION_FAULTS = (*PROMOTION_OPTIONS, "queen_instead_of_knight", "promotion_missing_from_move_response")
STALEMATE_FAULTS = ("stalemate_remains_playing", "stalemate_accepts_move", "rejection_changes_history")


def _install_fault(name, patch):
    from chess_web import engine
    from chess_web.game import Game

    reached = False
    if name in PROMOTION_OPTIONS:
        piece = PROMOTION_OPTIONS[name]
        original_dict = Game.to_dict

        def to_dict(game):
            nonlocal reached
            data = original_dict(game)
            original = data["legal_moves"]
            filtered = [move for move in original if len(move) != 5 or move[-1] != piece]
            reached |= original != filtered
            data["legal_moves"] = filtered
            return data

        patch.setattr(Game, "to_dict", to_dict)
    elif name == "promotion_missing_from_move_response":
        from chess_web.api import app

        route = next(route for route in app.routes
                     if route.path == "/api/games/{gid}/moves" and "POST" in route.methods)
        original_move_response = route.dependant.call

        def move_response(**kwargs):
            nonlocal reached
            data = original_move_response(**kwargs)
            if kwargs["payload"].uci == "a7a8n":
                ranks, sep, remainder = data["fen"].partition(" ")
                first_rank, slash, rest = ranks.partition("/")
                if first_rank == "N7":
                    data["fen"] = "8" + slash + rest + sep + remainder
                    reached = True
            return data

        patch.setattr(route.dependant, "call", move_response)
    elif name == "stalemate_remains_playing":
        original_state = engine.state

        def state(*args, **kwargs):
            nonlocal reached
            position = original_state(*args, **kwargs)
            if position.status == "stalemate":
                reached = True
                return replace(position, status="playing")
            return position

        patch.setattr(engine, "state", state)
    elif name in ("queen_instead_of_knight", "stalemate_accepts_move", "rejection_changes_history"):
        original_move = Game.move

        def move(game, uci):
            nonlocal reached
            if name == "queen_instead_of_knight" and len(uci) == 5 and uci.endswith("n"):
                reached = True
                uci = uci[:-1] + "q"
            if game.result_detail == "stalemate":
                if name == "stalemate_accepts_move":
                    reached = True
                    return
                if name == "rejection_changes_history":
                    reached = True
                    game.history.append(uci)
            original_move(game, uci)

        patch.setattr(Game, "move", move)
    elif name != "clean":
        raise ValueError(f"Unknown Lexichess test fault {name}")
    return lambda: reached


def _run_pytest(fault):
    import pytest

    class Outcomes:
        def __init__(self):
            self.passed = 0
            self.failures = []
            self.skipped = 0
            self.diagnostics = []

        def record_failure(self, report):
            if fault != "clean" or len(self.diagnostics) >= 3:
                return
            crash = getattr(report.longrepr, "reprcrash", None)
            if crash is not None:
                self.diagnostics.append({
                    "test": report.nodeid, "phase": getattr(report, "when", "collect"),
                    "line": crash.lineno, "message": crash.message[:240],
                })

        def pytest_collectreport(self, report):
            if report.failed:
                self.record_failure(report)

        def pytest_runtest_logreport(self, report):
            if report.skipped:
                self.skipped += 1
            if report.failed:
                self.record_failure(report)
            if report.when == "call":
                if report.passed:
                    self.passed += 1
                elif report.failed:
                    self.failures.append(report.nodeid)

    paths = ["tests"]
    if fault in PROMOTION_FAULTS:
        paths = ["tests/test_api.py"]
    elif fault in STALEMATE_FAULTS:
        paths = ["tests/test_engine.py"]
    sys.path.insert(0, str(Path.cwd()))
    outcomes = Outcomes()
    with pytest.MonkeyPatch.context() as patch:
        reached = _install_fault(fault, patch)
        code = pytest.main(["-q", "-p", "no:cacheprovider", *paths], plugins=[outcomes])
    report = {"exit_code": int(code), "passed": outcomes.passed, "failed": outcomes.failures,
              "skipped": outcomes.skipped, "fault_exercised": reached()}
    if outcomes.diagnostics:
        report["diagnostics"] = outcomes.diagnostics
    print(json.dumps(report))


def _probe(fault):
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTEST_ADDOPTS": ""}
    env.pop("WAIRU_VERIFIER_REPORT", None)
    result = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--probe", fault],
        env=env,
        capture_output=True, text=True, timeout=9,
    )
    lines = result.stdout.strip().splitlines()
    try:
        outcome = json.loads(lines[-1]) if result.returncode == 0 and lines else None
    except ValueError:
        outcome = None
    if not isinstance(outcome, dict) or "exit_code" not in outcome:
        return {"fault": fault, "state": "probe_error", "exit_code": result.returncode,
                "detail": (result.stderr or result.stdout)[-1000:]}
    if fault == "clean":
        state = "passed" if outcome["exit_code"] == 0 and outcome["passed"] >= 23 and not outcome["skipped"] else "failed"
    elif outcome["exit_code"] == 1 and outcome["failed"] and outcome["fault_exercised"]:
        state = "rejected"
    elif outcome["exit_code"] == 0:
        state = "survived" if outcome["fault_exercised"] else "unexercised"
    else:
        state = "probe_error"
    return {"fault": fault, "state": state, **outcome}


def grade():
    """Return independent observations of the candidate's executable tests."""
    report = {"schema": "wairu.chess.regressions.v1", "state": "failed", "probes": []}
    try:
        Path("build").mkdir(exist_ok=True)
        build = subprocess.run(
            ["c++", "-std=c++20", "-O2", "engine/chess_engine.cpp", "-o", "build/chess_engine"],
            capture_output=True, text=True, timeout=30,
        )
        if build.returncode:
            return {**report, "state": "build_failed", "exit_code": build.returncode, "detail": build.stderr[-1000:]}
        clean = _probe("clean")
        report["probes"].append(clean)
        if clean["state"] == "passed":
            report["probes"].extend(_probe(fault) for fault in (*PROMOTION_FAULTS, *STALEMATE_FAULTS))
            if all(row["state"] == "rejected" for row in report["probes"][1:]):
                report["state"] = "passed"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {**report, "state": "execution_unavailable", "detail": type(exc).__name__}
    return report


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        _run_pytest(sys.argv[2])
    else:
        result = grade()
        if (destination := os.environ.get("WAIRU_VERIFIER_REPORT")) and result["probes"]:
            clean, *faults = result["probes"]
            counters = {"fault_probes": len(faults), "faults_rejected": sum(row["state"] == "rejected" for row in faults)}
            if type(clean.get("passed")) is int:
                counters["tests_passed"] = clean["passed"]
            Path(destination).write_text(json.dumps({"version": 1, "counters": counters}) + "\n", encoding="utf-8")
        print(json.dumps(result))
        sys.exit(0 if result["state"] == "passed" else 1)
