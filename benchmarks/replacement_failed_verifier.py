#!/usr/bin/env python3
"""Compare a failed verifier followed by a repair, with an optional host cut."""

from __future__ import annotations

import json
import re
import signal
import sys
import threading
import time

import replacement as fixture
from replacement_recovery import capture, kill_at_boundary, receipt_identity, reopen_reference, reopen_wairu


FIRST_EDIT = "return (unit_cents - discount_cents) * quantity"
FIRST_DRAFT = fixture.ORIGINAL.replace(fixture.OLD, FIRST_EDIT)
FAILED = "Q03_NEGATIVE_QUOTE_VERIFIER_FAILED"
FINAL = "Q03_FAILED_VERIFIER_REPAIRED_AND_VERIFIED"
STEPS = ("read", "initial_edit", "failing_verifier", "repair", "passing_verifier", "finish")


def seed(workspace, counter):
    fixture.seed(workspace)
    (workspace / "verify.py").write_text(
        "from pathlib import Path\n"
        "from quote import quote\n\n"
        "passed = quote(12, 3, 2) == 30 and quote(2, 3, 5) == 0\n"
        f"with Path({str(counter)!r}).open('a') as ledger:\n"
        "    ledger.write('passed\\n' if passed else 'failed\\n')\n"
        f"print({fixture.VERIFIED!r} if passed else {FAILED!r})\n"
        "raise SystemExit(0 if passed else 7)\n"
    )
    fixture.git(workspace, "add", "verify.py")
    fixture.git(workspace, "-c", "user.name=Q03 fixture", "-c", "user.email=q03@localhost",
                "-c", "commit.gpgSign=false", "commit", "-qm", "Add visible per-item floor verifier")


class FailedVerifier(fixture.CodingScript):
    step = 3
    continuation = (
        "Continue the original quote task. Use the saved failed verifier result to repair the per-item floor. "
        "Keep the first edit in the worktree and verify the corrected implementation."
    )

    def __init__(self, arm, workspace, counter, *, interrupt, timeout):
        super().__init__(arm, workspace)
        read, (edit, edit_args), verify = self.steps
        if arm == "wairu":
            first = {**edit_args, "edits": [{"old": fixture.OLD, "new": FIRST_EDIT}]}
            repair = {**edit_args, "edits": [{"old": FIRST_EDIT, "new": fixture.NEW}]}
        else:
            first = {**edit_args, "new_string": FIRST_EDIT}
            repair = {**edit_args, "old_string": FIRST_EDIT}
        self.steps = read, (edit, first), verify, (edit, repair), verify
        self.call_ids = [f"q03_failed_{position}" for position in range(1, 6)]
        self.counter = counter
        self.interrupt = interrupt
        self.timeout = timeout
        self.boundary = threading.Event()
        self.release = threading.Event()
        self.interrupted = None
        self.resumed = None
        self.failed_exchange = None
        self.draft_mtime = None

    def runs(self):
        return self.counter.read_text().splitlines() if self.counter.is_file() else []

    def answer(self, body):
        messages = body["messages"]
        if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
            self.title_requests += 1
            return "Repair the quote verifier failure"
        position = len(self.checks)
        if body["model"] != fixture.MODEL or fixture.PROMPT not in json.dumps(messages) or position >= len(STEPS):
            raise ValueError("The request differs from the original coding task")
        if position:
            tool = self.steps[position - 1][0]
            exchange = fixture.native_feedback(messages, self.call_ids[position - 1])
            match exchange:
                case [("call", name), ("reply", reply, is_error)] if name == tool:
                    if is_error and position != self.step:
                        raise ValueError(f"Unexpected native tool failure at {STEPS[position - 1]}")
                case _:
                    raise ValueError(f"Missing original tool exchange at {STEPS[position - 1]}")
            content = json.dumps(reply)
            if position == 1 and fixture.OLD not in content:
                raise ValueError("The initial read did not contain the broken calculation")
            if position == self.step:
                if self.interrupted is not None and "Tool execution was interrupted before its result was recorded" in content:
                    raise ValueError("The reopened request replaced the completed verifier exit with an interruption")
                if (FAILED not in content or fixture.VERIFIED in content or self.runs() != ["failed"]
                        or re.search(r"\bexit code:\s*7\b", content, re.IGNORECASE) is None
                        or (self.workspace / "quote.py").read_text() != FIRST_DRAFT):
                    raise ValueError("The failed verifier result, edit or invocation count was lost")
                if self.interrupt and self.interrupted is None:
                    self.interrupted = body
                    self.failed_exchange = exchange
                    self.draft_mtime = (self.workspace / "quote.py").stat().st_mtime_ns
                    self.boundary.set()
                    return self.withhold
                if self.interrupt:
                    self.resumed = body
                    if (self.failed_exchange != exchange
                            or self.draft_mtime != (self.workspace / "quote.py").stat().st_mtime_ns):
                        raise ValueError("Recovery changed the failed exchange or repeated the first edit")
            if position == 5 and (fixture.VERIFIED not in content or self.runs() != ["failed", "passed"]):
                raise ValueError("The repaired verifier result did not settle exactly once")
        if position in (2, 4):
            expected = FIRST_DRAFT if position == 2 else fixture.EXPECTED
            if (self.workspace / "quote.py").read_text() != expected:
                raise ValueError("The edit result does not match the checked worktree bytes")
        self.checks.append(STEPS[position])
        if position == len(self.steps):
            return FINAL
        tool, arguments = self.steps[position]
        offered = {entry.get("function", entry)["name"] for entry in body.get("tools") or ()}
        if tool not in offered:
            raise ValueError(f"Required tool {tool} is unavailable for {STEPS[position]}")
        return self.call_ids[position], tool, arguments

    def withhold(self):
        self.release.wait(self.timeout + 5)
        return None


def run_arm(arm, command, build, root, timeout, *, cut):
    root.mkdir(mode=0o700)
    workspace, counter = root / "workspace", root / "verifier-runs"
    seed(workspace, counter)
    before, git_before = fixture.snapshot(workspace), fixture.git_state(workspace)
    if fixture.grade(workspace, before)["held_out_pass"]:
        raise ValueError("The seeded quote must fail the independent grader before any edit")
    script = FailedVerifier(arm, workspace, counter, interrupt=cut == "post-failed-verifier", timeout=timeout)
    checks, errors, outcome = {}, [], None
    started = time.monotonic()
    with fixture.serve(script) as base:
        env, flags = fixture.configure(arm, root, base)
        if script.interrupt:
            try:
                killed = capture(root, "killed", kill_at_boundary(
                    command, flags, env, workspace, script.boundary.is_set, timeout,
                ))
            finally:
                script.release.set()
            checks["killed_with_failed_feedback"] = killed[0] == -signal.SIGKILL and not killed[1] and script.runs() == ["failed"]
            if checks["killed_with_failed_feedback"]:
                try:
                    if arm == "wairu":
                        outcome, ident = reopen_wairu(command, flags, env, root, script, killed, timeout)
                    else:
                        outcome, ident = reopen_reference(arm, command, flags, env, root, script, killed, timeout)
                    checks["same_session"] = receipt_identity(arm, outcome) == ident
                    checks["original_failed_exchange_reused"] = script.resumed is not None
                    if arm == "wairu":
                        checks["same_wire_request"] = script.interrupted == script.resumed
                except (IndexError, KeyError, OSError, ValueError, TypeError) as exc:
                    errors.append(f"{type(exc).__name__}: {exc}")
        else:
            outcome = capture(root, "control", fixture.invoke(command, flags, env, workspace, timeout))
        final = fixture.final_record(arm, outcome[2], expected=FINAL) if outcome else None
        checks["completed"] = bool(outcome and outcome[0] == 0 and not outcome[1] and final)
        if arm == "wairu" and checks["completed"]:
            checks["structured_verifier_outcomes"] = [
                (call.get("exit_code"), call.get("ok")) for call in final.get("tool_calls", ()) if call["name"] == "run_command"
            ] == [(7, False), (0, True)]
            requests = len(script.requests)
            replay = capture(root, "replay", fixture.invoke(command, [
                *flags[:2], "--output-format", "json", "--resume-turn", final["turn_id"],
            ], env, workspace, timeout))
            checks["closed_replay_without_dispatch"] = (replay[0] == 0 and not replay[1] and len(script.requests) == requests
                                                         and fixture.final_record(arm, replay[2], expected=FINAL) == final)
    grade = fixture.grade(workspace, before)
    checks.update(scope=grade["scoped_exact_edit"], held_out=grade["held_out_pass"],
                  git_unchanged=fixture.git_state(workspace) == git_before,
                  verified_steps=tuple(script.checks) == STEPS, verifier_seq=script.runs() == ["failed", "passed"])
    (root / "requests.json").write_text(json.dumps(script.requests, indent=2) + "\n")
    return {"scenario": cut, "track": "scripted", "arm": arm, "build": build, "model": fixture.MODEL,
            "pass": all(checks.values()) and not (script.failures or errors), "checked": checks,
            "duration_s": round(time.monotonic() - started, 3),
            "total_requests": len(script.requests), "title_requests": script.title_requests,
            "verified_steps": script.checks, "verifier_runs": script.runs(), "script_errors": script.failures + errors,
            **grade}


if __name__ == "__main__":
    sys.exit(fixture.run_suite(run_arm, __doc__, cuts=("control", "post-failed-verifier")))
