#!/usr/bin/env python3
"""Run Q03 with a hard kill during the first request or after tool feedback."""

import contextlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

import replacement as fixture

CUTS = {
    "post-edit": (2, "Continue the previous task by running verify.py. The edit already happened. Do not repeat it."),
    "post-verifier": (3, "Report the saved verifier result. The edit and verifier already ran. Do not repeat them."),
    "first-request": (0, fixture.PROMPT),
}


class InterruptedCoding(fixture.CodingScript):
    def __init__(self, arm, workspace, timeout, cut):
        super().__init__(arm, workspace)
        self.timeout = timeout
        self.step, self.continuation = CUTS[cut]
        self.boundary = threading.Event()
        self.release = threading.Event()
        self.interrupted = None
        self.resumed = None

    def answer(self, body):
        if self.interrupted is not None and self.resumed is None and fixture.TITLE not in json.dumps(body["messages"]):
            self.resumed = body
        before = len(self.checks)
        answer = super().answer(body)
        if self.interrupted is None and before == self.step and len(self.checks) == self.step + 1:
            # The provider received the settled feedback. Withhold all response bytes.
            self.interrupted = body
            self.checks.pop()
            self.boundary.set()
            self.release.wait(self.timeout + 5)
            return None
        return answer


def capture(root, label, outcome):
    _, _, stdout, stderr = outcome
    (root / f"{label}.stdout").write_bytes(stdout)
    (root / f"{label}.stderr").write_bytes(stderr)
    return outcome


def kill_at_boundary(command, flags, env, workspace, script, timeout):
    with subprocess.Popen(
        [command, *flags], cwd=workspace, env=env, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as host:
        try:
            deadline = time.monotonic() + timeout
            while host.poll() is None and not script.boundary.wait(0.05):
                if time.monotonic() >= deadline:
                    break
            if host.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(host.pid, signal.SIGKILL)
            out, err = host.communicate(timeout=5)
            return host.returncode, not script.boundary.is_set(), out, err
        finally:
            script.release.set()


def reopen_wairu(command, flags, env, root, script, killed, timeout):
    ident = re.search(rb"Recorded coding turn ([a-f0-9]{32})", killed[3])[1].decode()
    resume_flags = [
        *flags[:2], "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL,
        "--output-format", "json", "--allowed-tools", ",".join(fixture.TOOLS["wairu"]),
        "--resume-turn", ident, "--trace-file", str(root / "recovery-trace.jsonl"),
    ]

    def call(label, args):
        return capture(root, label, fixture.invoke(command, args, env, script.workspace, timeout))

    requests_at_pause = len(script.requests)
    pause = call("refused", resume_flags)
    if pause[0] != 1 or json.loads(pause[2]).get("state") != "provider_outcome_unknown":
        raise ValueError("Ordinary Wairu resume did not report the unanswered model step")
    status = json.loads(call("inspected", ["turn", "show", ident])[2])
    if not status.get("provider_retry_eligible") or status["unsettled_model_step"] != script.step:
        raise ValueError("Wairu did not expose the expected provider recovery boundary")
    if script.step == 3:
        shell, = (call for call in status["calls"] if call["name"] == "run_command")
        if shell["state"] != "settled" or "shell_completion" not in shell:
            raise ValueError("Wairu did not publish the shell completion receipt")
    args = ["turn", "retry-provider", ident, "--at", str(status["through_seq"])]
    authorization = call("authorized", args)
    duplicate = call("repeated-authorization", args)
    if authorization[0] or duplicate[0] or json.loads(authorization[2]) != json.loads(duplicate[2]):
        raise ValueError("Wairu did not return one stable provider retry authorization")
    if len(script.requests) != requests_at_pause:
        raise ValueError("Inspection or authorization dispatched a model request")
    config = root / "wairu.toml"
    original = config.read_text()
    try:
        config.write_text(original.replace('/v1"', '/changed/v1"'))
        changed = call("changed", resume_flags[:-2])
        refusal = json.loads(changed[2])
        if (
            changed[0] != 1 or changed[1] or refusal.get("turn_id") != ident
            or refusal.get("state") not in {"provider_retry_changed", "contract_changed"}
            or "provider configuration changed" not in refusal.get("detail", "")
            or len(script.requests) != requests_at_pause
        ):
            raise ValueError("A changed provider configuration did not stop before dispatch")
    finally:
        config.write_text(original)
    return call("reopened", [*resume_flags[:-2], "--trace-file", str(root / "retried-trace.jsonl")]), ident


def reopen_reference(arm, command, flags, env, root, script, killed, timeout):
    if arm == "kimi":
        states = list((root / "home" / "sessions").glob("wd_*/session_*/state.json"))
        if len(states) != 1:
            raise ValueError("The interrupted Kimi session did not expose one persisted identity")
        state, = states
        ident = state.parent.name
        resume_flags = [
            "--session", ident, "--model", "fixture", "--output-format", "stream-json", "-p", script.continuation,
        ]
    else:
        ident = json.loads(killed[2].splitlines()[0])["sessionId"]
        resume_flags = [*flags[:-1], "--session-id", ident, script.continuation]
    outcome = fixture.invoke(command, resume_flags, env, script.workspace, timeout)
    return capture(root, "reopened", outcome), ident


def receipt_identity(arm, outcome):
    if not outcome[2].strip():
        return None
    if arm == "wairu":
        return json.loads(outcome[2]).get("turn_id")
    if arm == "kimi":
        return json.loads(outcome[2].splitlines()[-1]).get("session_id")
    return json.loads(outcome[2].splitlines()[-1]).get("sessionId")


def run_arm(arm, command, build, root, timeout, *, cut="post-edit"):
    root.mkdir(mode=0o700)
    workspace = root / "workspace"
    counter = root / "verifier-runs"
    fixture.seed(workspace, verifier_counter=counter)
    before = fixture.snapshot(workspace)
    git_before = fixture.git_state(workspace)
    if fixture.grade(workspace, before)["held_out_pass"]:
        raise ValueError("Held-out verifier must fail before the edit")
    script = InterruptedCoding(arm, workspace, timeout, cut)
    first = cut == "first-request"
    action = "verifier" if cut == "post-verifier" else "edit"
    barrier = "interrupted_before_first_reply" if first else f"interrupted_at_{action}_feedback"
    checks = {barrier: False}
    errors = []
    with fixture.serve(script) as base:
        env, flags = fixture.configure(arm, root, base)
        killed = capture(root, "killed", kill_at_boundary(command, flags, env, workspace, script, timeout))
        verifier_runs = counter.read_bytes() if counter.is_file() else None
        checks[barrier] = (
            killed[0] == -signal.SIGKILL and not killed[1]
            and verifier_runs == (b"verified\n" if cut == "post-verifier" else None)
            and (workspace / "quote.py").read_text() == (fixture.ORIGINAL if first else fixture.EXPECTED)
        )
        if checks[barrier]:
            edit_mtime = (workspace / "quote.py").stat().st_mtime_ns
            start_requests = len(script.requests)
            try:
                if arm == "wairu":
                    reopened, ident = reopen_wairu(command, flags, env, root, script, killed, timeout)
                else:
                    reopened, ident = reopen_reference(arm, command, flags, env, root, script, killed, timeout)
                checks["same_session"] = receipt_identity(arm, reopened) == ident
                checks["finished"] = (
                    reopened[0] == 0 and not reopened[1] and fixture.final_record(arm, reopened[2]) is not None
                )
                messages = (script.resumed or {}).get("messages", [])
                checks["original_prompt_preserved"] = fixture.PROMPT in json.dumps(messages)
                if first:
                    checks["one_user_prompt"] = sum(
                        message["role"] == "user" and fixture.PROMPT in json.dumps(message["content"])
                        for message in messages
                    ) == 1
                else:
                    wire_call = f"q01_{script.step}"
                    resumed_pair = fixture.native_feedback(messages, wire_call)
                    checks[f"{action}_feedback_exact"] = fixture.native_feedback(
                        script.interrupted["messages"], wire_call
                    ) == resumed_pair
                    checks[f"{action}_pair_retained"] = len(resumed_pair) == 2
                    checks["edit_not_repeated"] = (workspace / "quote.py").stat().st_mtime_ns == edit_mtime
                checks["verifier_once"] = counter.is_file() and counter.read_bytes() == b"verified\n"
                checks["step_sequence"] = tuple(script.checks) == fixture.MAIN_STEPS
                request_count = {
                    "post-edit": "two_resumed_main_requests",
                    "post-verifier": "one_resumed_main_request",
                    "first-request": "four_resumed_main_requests",
                }[cut]
                checks[request_count] = len([
                    record for record in script.requests[start_requests:]
                    if fixture.TITLE not in json.dumps(record["body"]["messages"])
                ]) == len(fixture.MAIN_STEPS) - script.step
                if arm == "wairu":
                    checks["same_wire_request"] = script.interrupted == script.resumed
            except (ValueError, IndexError, KeyError, OSError, TypeError) as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
    (root / "requests.json").write_text(json.dumps(script.requests, indent=2) + "\n")
    grade = fixture.grade(workspace, before)
    checks["workspace_preserved"] = (
        grade["scoped_exact_edit"] and grade["held_out_pass"] and fixture.git_state(workspace) == git_before
    )
    return {
        "scenario": f"Q03-{cut}", "track": "scripted", "arm": arm, "build": build,
        "profile": fixture.PROFILES[arm], "checked": checks, "total_requests": len(script.requests),
        "title_requests": script.title_requests, "verified_steps": script.checks,
        "script_errors": script.failures + errors, "pass": all(checks.values()) and not script.failures and not errors,
        **grade,
    }


if __name__ == "__main__":
    sys.exit(fixture.run_suite(run_arm, __doc__, cuts=tuple(CUTS)))
