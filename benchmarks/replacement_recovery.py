#!/usr/bin/env python3
"""Run Q03 with a hard kill during a model request or a running verifier."""

import contextlib
import fcntl
import json
import os
import re
import shlex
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
INFLIGHT_VERIFIER = "inflight-verifier"
SUPERVISED_VERIFIER = "supervised-verifier"
INTERRUPTED_REPORT = "Q03_VERIFIER_INTERRUPTED. The file edit is present. No verifier exit was confirmed."
INTERRUPTED_REASON = "The verifier started and the host exited before it returned an exit receipt."
CONTINUE_AFTER_VERIFIER_KILL = (
    "Recover the original quote task. The previous verifier was interrupted. "
    "Report the saved edit and unconfirmed verifier outcome without retrying the command."
)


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


class InterruptedVerifier(fixture.CodingScript):
    def __init__(self, arm, workspace, verifier, *, supervised):
        super().__init__(arm, workspace)
        read, edit, (shell, arguments) = self.steps
        command = f"{shlex.quote(sys.executable)} -B {shlex.quote(str(verifier))}"
        self.steps = read, edit, (shell, {**arguments, "command": command})
        self.supervised = supervised
        self.continuation = CONTINUE_AFTER_VERIFIER_KILL
        self.resumed_feedback = None

    def answer(self, body):
        if self.supervised or fixture.TITLE in json.dumps(body["messages"]) or len(self.checks) < 3:
            return super().answer(body)
        if self.resumed_feedback is not None:
            raise ValueError("The interrupted verifier should yield at most one continuation request")
        messages = body["messages"]
        if fixture.PROMPT not in json.dumps(messages):
            raise ValueError("The original task was absent from the reopened request")
        pair = fixture.native_feedback(messages, "q01_3")
        match pair:
            case [("call", name), ("reply", reply, is_error)] if name == self.steps[2][0]:
                interrupted = is_error is True or (
                    isinstance(reply, str) and (
                        INTERRUPTED_REASON in reply or "tool execution was interrupted" in reply.lower()
                    )
                )
                self.resumed_feedback = "unconfirmed" if interrupted else "unexpected_result"
            case _:
                self.resumed_feedback = "missing"
        self.checks.append("report_unconfirmed")
        return INTERRUPTED_REPORT


class VerifierBarrier:
    """Give the grader independent evidence of a running command before host death."""

    def __init__(self, root):
        self.lock = root / "verifier.lock"
        self.starts = root / "verifier-starts"
        self.finished = root / "verifier-runs"
        self.stop = root / "verifier-stop"
        self.release = root / "verifier-release"
        self.command = root / "blocked-verifier.py"
        self.lock.touch()
        self.command.write_text(
            "import fcntl, os, runpy, sys, time\nfrom pathlib import Path\n"
            f"with open({str(self.lock)!r}, 'rb') as lock:\n"
            "    fcntl.flock(lock, fcntl.LOCK_EX)\n"
            f"    with open({str(self.starts)!r}, 'a') as started:\n"
            "        started.write('started\\n')\n        started.flush()\n        os.fsync(started.fileno())\n"
            "    deadline = time.monotonic() + 90\n"
            f"    while not Path({str(self.release)!r}).exists():\n"
            f"        if Path({str(self.stop)!r}).exists() or time.monotonic() >= deadline:\n"
            "            raise SystemExit(75)\n"
            "        time.sleep(0.025)\n"
            "    sys.path.insert(0, str(Path.cwd()))\n"
            "    runpy.run_path('verify.py', run_name='__main__')\n"
        )
        self.alive_after_host_exit = None
        self.finished_at_host_exit = None

    def running(self):
        if not self.starts.is_file():
            return False
        with self.lock.open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def started_once(self):
        return self.starts.is_file() and self.starts.read_bytes() == b"started\n"

    def settle_after_host_exit(self, *, supervised):
        self.alive_after_host_exit = self.running() if self.starts.is_file() else None
        self.finished_at_host_exit = self.finished.exists()
        if supervised:
            return
        self.stop.touch()
        deadline = time.monotonic() + 5
        while self.running():
            if time.monotonic() >= deadline:
                raise ValueError("The verifier did not release its execution lock")
            time.sleep(0.025)


def capture(root, label, outcome):
    _, _, stdout, stderr = outcome
    (root / f"{label}.stdout").write_bytes(stdout)
    (root / f"{label}.stderr").write_bytes(stderr)
    return outcome


def kill_at_boundary(command, flags, env, workspace, boundary, timeout, *, after_kill=None):
    with subprocess.Popen(
        [command, *flags], cwd=workspace, env=env, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as host:
        deadline = time.monotonic() + timeout
        reached = False
        while host.poll() is None and time.monotonic() < deadline:
            if reached := boundary():
                break
            time.sleep(0.025)
        if host.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(host.pid, signal.SIGKILL)
        host.wait(timeout=5)
        if after_kill is not None:
            after_kill()
        out, err = host.communicate(timeout=5)
        return host.returncode, not reached, out, err


def reopen_wairu(command, flags, env, root, script, killed, timeout):
    ident = re.search(rb"Recorded coding turn ([a-f0-9]{32})", killed[3])[1].decode()
    resume_flags = [*resume_wairu_flags(flags, ident), "--trace-file", str(root / "recovery-trace.jsonl")]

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


def resume_wairu_flags(flags, turn):
    return [
        *flags[:2], "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL,
        "--output-format", "json", "--allowed-tools", ",".join(fixture.TOOLS["wairu"]), "--resume-turn", turn,
    ]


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


def observe_interrupted_shell(command, flags, env, root, script, killed, timeout):
    turn = re.search(rb"Recorded coding turn ([a-f0-9]{32})", killed[3])[1].decode()
    resume = resume_wairu_flags(flags, turn)

    def call(label, args):
        return capture(root, label, fixture.invoke(command, args, env, script.workspace, timeout))

    requests = len(script.requests)
    refused = call("refused", resume)
    if refused[0] != 1 or json.loads(refused[2]).get("state") != "outcome_unknown":
        raise ValueError("Ordinary Wairu resume did not stop at the original shell effect")
    inspected = call("inspected", ["turn", "recovery", turn, "--json"])
    snapshot = json.loads(inspected[2])
    [effect] = snapshot["effects"]
    if (snapshot["phase"] != "effects" or snapshot["coordinator_active"]
            or effect["tool"] != "run_command" or effect["step"] != 2 or not effect["shell_result_allowed"]):
        raise ValueError("The recovery snapshot does not identify an observable local verifier effect")
    args = ["turn", "resolve-shell", turn, str(effect["sequence"]), "--at", str(snapshot["through_seq"]),
            "--unknown", INTERRUPTED_REASON]
    evidence = call("observed", args)
    duplicate = call("observation-reopened", args)
    receipt = json.loads(evidence[2])
    if (
        evidence[0] or duplicate[0] or receipt != json.loads(duplicate[2])
        or receipt["outcome"] != "unknown" or receipt["turn_id"] != turn
        or receipt["effect_sequence"] != effect["sequence"] or len(script.requests) != requests
    ):
        raise ValueError("Reading and recording one shell observation must preserve the effect and model request count")
    return call("reopened", [*resume, "--trace-file", str(root / "recovery-trace.jsonl")]), turn


def reopen_supervised_shell(command, flags, env, root, script, barrier, killed, timeout):
    turn = re.search(rb"Recorded coding turn ([a-f0-9]{32})", killed[3])[1].decode()

    def call(label, args):
        return capture(root, label, fixture.invoke(command, args, env, script.workspace, timeout))

    requests = len(script.requests)
    inspected = call("inspected", ["turn", "recovery", turn, "--json"])
    snapshot = json.loads(inspected[2])
    [effect] = snapshot["effects"]
    view = call("recovery-view", ["turn", "recovery", turn])
    job_id = effect.get("job_id")
    if (snapshot["coordinator_active"] or not job_id or effect["tool"] != "run_command"
            or f"wairu jobs show {job_id}".encode() not in view[2]):
        raise ValueError("Wairu recovery did not identify the original supervised shell job")
    job = call("observed-running-job", ["jobs", "show", job_id])
    if job[0] or json.loads(job[2])["state"] != "running" or len(script.requests) != requests:
        raise ValueError("Reading the original job must show the running verifier without a model request")
    barrier.release.touch()
    return call("reopened", resume_wairu_flags(flags, turn)), turn


def run_inflight_verifier(arm, command, build, root, timeout, *, supervised):
    root.mkdir(mode=0o700)
    workspace = root / "workspace"
    barrier = VerifierBarrier(root)
    fixture.seed(workspace, verifier_counter=barrier.finished)
    before = fixture.snapshot(workspace)
    git_before = fixture.git_state(workspace)
    script = InterruptedVerifier(arm, workspace, barrier.command, supervised=supervised)
    checks = {"interrupted_running_verifier": False}
    errors = []
    with fixture.serve(script) as base:
        env, flags = fixture.configure(arm, root, base)
        if supervised:
            with (root / "wairu.toml").open("a") as profile:
                profile.write("\n[wairu.plugins.jobs]\nenabled=true\nforeground=true\n")
        killed = capture(root, "killed", kill_at_boundary(
            command, flags, env, workspace, barrier.running, timeout,
            after_kill=lambda: barrier.settle_after_host_exit(supervised=supervised),
        ))
        checks["interrupted_running_verifier"] = (
            killed[0] == -signal.SIGKILL and not killed[1] and barrier.started_once() and not barrier.finished_at_host_exit
            and (workspace / "quote.py").read_text() == fixture.EXPECTED
        )
        if checks["interrupted_running_verifier"]:
            started_at = (workspace / "quote.py").stat().st_mtime_ns
            before_reopen = len(script.requests) - script.title_requests
            checks["three_requests_before_cut"] = before_reopen == 3
            try:
                if supervised:
                    reopened, ident = reopen_supervised_shell(command, flags, env, root, script, barrier, killed, timeout)
                    checks["original_running_job_inspectable"] = True
                elif arm == "wairu":
                    reopened, ident = observe_interrupted_shell(command, flags, env, root, script, killed, timeout)
                    checks["original_observation_reopened"] = True
                else:
                    reopened, ident = reopen_reference(arm, command, flags, env, root, script, killed, timeout)
                checks["same_session"] = receipt_identity(arm, reopened) == ident
                if supervised:
                    checks["adopted_original_verifier_exit"] = (
                        barrier.alive_after_host_exit and reopened[0] == 0 and not reopened[1]
                        and fixture.final_record(arm, reopened[2]) is not None
                        and tuple(script.checks) == fixture.MAIN_STEPS
                    )
                else:
                    checks["reported_unconfirmed"] = (
                        reopened[0] == 0 and not reopened[1]
                        and fixture.final_record(arm, reopened[2], expected=INTERRUPTED_REPORT) is not None
                    )
                    checks["native_unconfirmed_feedback"] = script.resumed_feedback == "unconfirmed"
                checks["one_continuation_request"] = len(script.requests) - script.title_requests == before_reopen + 1
                checks["edit_not_repeated"] = (workspace / "quote.py").stat().st_mtime_ns == started_at
            except (ValueError, IndexError, KeyError, OSError, TypeError, subprocess.SubprocessError) as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
            finally:
                if supervised and not barrier.release.exists():
                    barrier.stop.touch()
        elif supervised:
            barrier.stop.touch()
    (root / "requests.json").write_text(json.dumps(script.requests, indent=2) + "\n")
    grade = fixture.grade(workspace, before)
    checks["workspace_preserved"] = (
        grade["scoped_exact_edit"] and grade["held_out_pass"] and fixture.git_state(workspace) == git_before
    )
    checks["verifier_not_repeated"] = barrier.started_once()
    if supervised:
        checks["verifier_finished_once"] = barrier.finished.is_file() and barrier.finished.read_bytes() == b"verified\n"
    else:
        checks["no_verifier_exit_receipt"] = not barrier.finished.exists()
    return {
        "scenario": f"Q03-{SUPERVISED_VERIFIER if supervised else INFLIGHT_VERIFIER}",
        "track": "scripted", "arm": arm, "build": build,
        "profile": fixture.PROFILES[arm], "checked": checks, "total_requests": len(script.requests),
        "title_requests": script.title_requests, "verified_steps": script.checks,
        "host_exit_code": killed[0], "cut_not_observed": killed[1],
        "child_alive_after_host_exit": barrier.alive_after_host_exit, "resumed_feedback": script.resumed_feedback,
        "script_errors": script.failures + errors, "pass": all(checks.values()) and not script.failures and not errors,
        **grade,
    }


def run_arm(arm, command, build, root, timeout, *, cut="post-edit"):
    if cut in (INFLIGHT_VERIFIER, SUPERVISED_VERIFIER):
        return run_inflight_verifier(arm, command, build, root, timeout, supervised=cut == SUPERVISED_VERIFIER)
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
        try:
            killed = capture(root, "killed", kill_at_boundary(command, flags, env, workspace, script.boundary.is_set, timeout))
        finally:
            script.release.set()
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
    sys.exit(fixture.run_suite(run_arm, __doc__, cuts=(*CUTS, INFLIGHT_VERIFIER, SUPERVISED_VERIFIER),
                               wairu_only_cuts=(SUPERVISED_VERIFIER,),
                               cut_help="Choose a model or running verifier interruption"))
