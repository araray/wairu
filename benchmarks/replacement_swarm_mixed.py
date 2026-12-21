#!/usr/bin/env python3
"""Qualify a continued reviewer, two fresh reviewers and a selected stop."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from contextlib import ExitStack
from uuid import uuid4
from xml.etree import ElementTree

import replacement as fixture
from replacement_interactive import Peer
from replacement_interactive import wairu_status as turn_status
from replacement_swarm import (
    BETA,
    DELEGATE,
    FINAL,
    FOLLOWUP_FINDING,
    FOLLOWUP_TASK,
    ITEMS,
    PROMPT,
    SwarmScript,
    exchange,
    finding,
    open_kap,
    open_sdk,
    seed_review,
    wairu_status,
)

DELTA = "checks/delta.py"
EPSILON = "checks/epsilon.py"
DELTA_VALUE = "delta-837e1b"
EPSILON_VALUE = "epsilon-61c94b"
DELTA_FINDING = f"Q06_NEW_FINDING {DELTA} {DELTA_VALUE}"
TEMPLATE = "Mixed review item {{item}}. Read the assigned check and report the exact token."
MIXED = (
    "Continue only the original beta reviewer and assign fresh reviews of checks/delta.py and checks/epsilon.py. "
    "Stop only epsilon once it starts. Keep the other two findings and report the stopped assignment."
)
MIXED_FINAL = "Q06_MIXED_SWARM_COMPLETE"
STOPPED = f"Q06_STOPPED {EPSILON}"


class MixedSwarm(SwarmScript):
    def __init__(self, arm, timeout, cut):
        super().__init__(arm, timeout, "fresh")
        self.followup = True
        self.cut = cut
        self.release = threading.Event()
        self.epsilon_started = threading.Event()
        self.delta_ready = threading.Event()
        self.after_stop = False
        self.epsilon_requests = 0
        self.delta_requests = 0
        self.delta_feedback = None
        self.delta_exact = None
        self.delta_finished = False
        self.mixed_report = None

    def answer(self, body):
        messages = body["messages"]
        users = "\n".join(json.dumps(msg.get("content")) for msg in messages if msg["role"] == "user")
        if MIXED in users:
            names = {tool.get("function", tool)["name"] for tool in body.get("tools") or []}
            return self.answer_mixed_parent(messages, names)
        if f"Mixed review item {EPSILON}." in users:
            self.epsilon_requests += 1
            if self.epsilon_requests != 1 or self.after_stop:
                raise ValueError("The selected stop allowed another epsilon send")
            self.epsilon_started.set()
            return self.hold()
        if f"Mixed review item {DELTA}." in users:
            return self.answer_delta(messages)
        return super().answer(body)

    def hold(self):
        def withheld():
            if not self.release.wait(self.timeout + 5):
                raise ValueError("The fixture missed its selected-stop barrier")
            return None

        return withheld

    def answer_delta(self, messages):
        self.delta_requests += 1
        read = fixture.TOOLS[self.arm][0]
        call_id = "q06_mixed_read_delta"
        if self.delta_requests == 1:
            field = "file_path" if self.arm == "deepseek" else "path"
            return call_id, read, {field: DELTA}
        reply = exchange(messages, call_id, read)
        if DELTA_VALUE not in json.dumps(reply) or EPSILON_VALUE in json.dumps(reply):
            raise ValueError("The fresh delta reviewer received the wrong file")
        if self.delta_requests == 2:
            self.delta_feedback = reply
            self.delta_ready.set()
            if self.cut == "crash-with-sibling":
                return self.hold()
        elif self.cut == "crash-with-sibling" and self.delta_requests == 3 and self.after_stop:
            self.delta_exact = reply == self.delta_feedback
        else:
            raise ValueError("The fresh delta reviewer ran after settlement")
        self.delta_finished = True
        return DELTA_FINDING + "\nGOAL_COMPLETE"

    def answer_mixed_parent(self, messages, names):
        if self.arm == "deepseek":
            return self.answer_sdk_parent(messages, names)
        delegate = DELEGATE[self.arm]
        if not self.followup_steps:
            if self.parent != ["delegated", "reported"]:
                raise ValueError("The mixed run needs a settled original review")
            if FINAL not in json.dumps(messages) or delegate not in names:
                raise ValueError("The original answer or mixed delegation tool was unavailable")
            self.followup_steps.append("requested")
            return "q06_mixed", delegate, {
                "description": "Run the mixed review",
                "items": [DELTA, EPSILON], "prompt_template": TEMPLATE,
                "resume_agent_ids": {self.aggregate["worker_ids"][BETA]: FOLLOWUP_TASK},
            }
        if self.mixed_report is not None or not self.after_stop or not self.delta_finished:
            raise ValueError("The mixed parent answered before the selected stop and surviving findings")
        if not self.beta_read_exact:
            raise ValueError("The continued reviewer did not retain its exact native read")
        report = exchange(messages, "q06_mixed", delegate)
        if self.arm == "kimi":
            self.check_kimi_result(report)
        else:
            self.check_wairu_result(report)
        self.followup_steps.append("reported")
        return "\n".join((MIXED_FINAL, FOLLOWUP_FINDING, DELTA_FINDING, STOPPED))

    def check_kimi_result(self, report):
        try:
            beta, delta, stopped = ElementTree.fromstring(report).findall("subagent")
        except ElementTree.ParseError as exc:
            raise ValueError("Kimi did not return a structured mixed roster") from exc
        if not (
            beta.get("mode") == "resume" and beta.get("agent_id") == self.aggregate["worker_ids"][BETA]
            and beta.get("outcome") == "completed" and FOLLOWUP_FINDING in (beta.text or "")
            and delta.get("item") == DELTA and delta.get("outcome") == "completed"
            and DELTA_FINDING in (delta.text or "")
            and stopped.get("item") == EPSILON and stopped.get("outcome") == "aborted"
        ):
            raise ValueError("Kimi lost the continued or fresh result or did not mark epsilon aborted")
        self.mixed_report = [node.attrib for node in (beta, delta, stopped)]

    def check_wairu_result(self, report):
        self.mixed_report = json.loads(report)
        beta, delta, stopped = self.mixed_report["members"]
        if (self.mixed_report["ok"] or [m["item"] for m in (beta, delta, stopped)] != [BETA, DELTA, EPSILON]
            or beta["agent_id"] != self.aggregate["worker_ids"][BETA]
            or beta["summary"] != FOLLOWUP_FINDING or delta["summary"] != DELTA_FINDING
            or stopped["ok"] or stopped.get("summary") == EPSILON_VALUE):
            raise ValueError("The native parent report lost a successful finding or the stopped member")
        if self.cut == "live" and not stopped.get("cancelled"):
            raise ValueError("A live acknowledged stop was not cancelled in the native result")
        if self.cut != "live" and (stopped.get("state") != "stop_unconfirmed" or stopped.get("cancelled")):
            raise ValueError("Crash recovery claimed an unobserved cancellation outcome")

    def answer_sdk_parent(self, messages, names):
        wire = json.dumps(messages)
        if not self.followup_steps:
            if FINAL not in wire or not {"subagent", "send_message", "interrupt_agent", "wait_agent"} <= names:
                raise ValueError("DeepSeek did not advertise the original report and delegated controls")
            self.followup_steps.append("requested")
            return [
                ("q06_mixed_beta", "send_message", {"agent": "beta", "message": FOLLOWUP_TASK}),
                ("q06_mixed_delta", "subagent", {"name": "delta", "description": "Fresh review",
                                                "prompt": TEMPLATE.replace("{{item}}", DELTA)}),
                ("q06_mixed_epsilon", "subagent", {"name": "epsilon", "description": "Fresh review",
                                                  "prompt": TEMPLATE.replace("{{item}}", EPSILON)}),
            ]
        for name, tool in (("beta", "send_message"), ("delta", "subagent"), ("epsilon", "subagent")):
            exchange(messages, f"q06_mixed_{name}", tool)
        if not self.after_stop:
            def interrupt_started():
                if not self.epsilon_started.wait(self.timeout):
                    raise ValueError("The named DeepSeek worker did not start")
                self.after_stop = True
                return "q06_mixed_stop", "interrupt_agent", {"agent": "epsilon"}

            return interrupt_started
        acknowledged = exchange(messages, "q06_mixed_stop", "interrupt_agent")
        if "interrupt requested" not in json.dumps(acknowledged):
            raise ValueError("DeepSeek did not acknowledge its named interruption")
        if FOLLOWUP_FINDING not in wire or DELTA_FINDING not in wire:
            self.followup_steps.append("waited")
            if self.followup_steps.count("waited") > 4:
                raise ValueError("DeepSeek did not deliver both surviving findings")
            return f"q06_mixed_wait_{len(self.followup_steps)}", "wait_agent", {"timeout_ms": 10000}
        if not self.beta_read_exact or self.mixed_report:
            raise ValueError("DeepSeek lost exact beta history or sent after the report")
        self.mixed_report = {"stop": acknowledged, "continued": FOLLOWUP_FINDING, "fresh": DELTA_FINDING}
        self.followup_steps.append("reported")
        return "\n".join((MIXED_FINAL, FOLLOWUP_FINDING, DELTA_FINDING, STOPPED))


def run_wairu(command, env, root, workspace, script, timeout):
    config = ["--config", str(root / "wairu.toml")]
    run = [*config, "run", "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL,
           "--tui-backend", "avui"]

    def tty(name, *options):
        return Peer([command, *run, *options], {**env, "TERM": "xterm-256color"}, workspace,
                    timeout, root / f"{name}.log")

    def status(*args):
        return wairu_status(command, env, root, workspace, timeout, *args)

    def turns(*args):
        return turn_status(command, env, root, workspace, timeout, *args)

    def stop(batch):
        args = [*config, "swarm", "stop", batch, "--member", "3", "--generation", "1"]
        code, expired, out, error = fixture.invoke(command, args, env, workspace, timeout)
        if code or expired:
            raise ValueError(f"Wairu did not accept the selected stop: {error.decode(errors='replace')}")
        return json.loads(out)

    with tty("original", "--record-turns", "--session", "owner") as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"/swarm on\r")
        peer.terminal(b"Local swarm on.")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"/allow 1")
        peer.send(b"/allow 1\r")
        peer.terminal(FINAL.encode())
        peer.send(MIXED.encode() + b"\r")
        peer.terminal(b"/allow 2")
        if "confirmed" in script.followup_steps or script.delta_requests or script.epsilon_requests:
            raise ValueError("Wairu dispatched the mixed roster before consent")
        peer.send(b"/allow 2\r")
        if not script.epsilon_started.wait(timeout) or not script.delta_ready.wait(timeout):
            raise TimeoutError("Wairu did not start both fresh assignments")
        mixed, original = status("list")
        batch = mixed["id"]
        expected = ["completed", "started" if script.cut == "crash-with-sibling" else "completed", "started"]
        deadline = time.monotonic() + timeout
        while True:
            roster = status("status", batch)
            if [m["state"] for m in roster["members"]] == expected:
                break
            if peer.process.poll() is not None or time.monotonic() >= deadline:
                raise TimeoutError("Wairu did not commit the mixed roster at the selected-stop barrier")
        if script.cut != "live":
            os.killpg(peer.process.pid, signal.SIGSTOP)
            _, stopped = os.waitpid(peer.process.pid, os.WUNTRACED)
            if not os.WIFSTOPPED(stopped):
                raise ValueError("The process did not stop at the worker outcome boundary")
        script.after_stop = True
        decision = stop(batch)
        if script.cut != "live":
            if status("status", batch)["members"][2]["state"] != "stop_requested":
                raise ValueError("The owner stop did not persist before process death")
            peer.kill()
        else:
            peer.terminal(MIXED_FINAL.encode())
        script.release.set()

    [turn] = [row["id"] for row in turns("list") if any(
        call.get("swarm_batch") == batch for call in turns("show", row["id"])["calls"]
    )]
    before_resume = len(script.requests)
    if script.cut != "live":
        with tty("recovered", "--resume-turn", turn) as peer:
            if script.cut == "crash-with-sibling":
                peer.terminal(b"swarm_pending")
                if len(script.requests) != before_resume:
                    raise ValueError("Cold inspection sent an unapproved request")
                peer.send(f"/swarm recover {batch} --generation 1 --member 2 --retry-unknown\r".encode())
            peer.terminal(MIXED_FINAL.encode())
            # The answer can appear in a streaming delta before its turn closes.
            deadline = time.monotonic() + timeout
            while not turns("show", turn)["closed"]:
                if peer.process.poll() is not None or time.monotonic() >= deadline:
                    raise TimeoutError("Wairu did not commit the recovered parent answer")
                time.sleep(.05)
        expected_requests = 2 if script.cut == "crash-with-sibling" else 1
        if len(script.requests) != before_resume + expected_requests:
            raise ValueError("Recovery reissued a stopped or settled worker")
        if script.cut == "crash-with-sibling" and not script.delta_exact:
            raise ValueError("The pending surviving sibling lost its exact native feedback")
    reopened = len(script.requests)
    with tty("replay", "--resume-turn", turn) as peer:
        peer.terminal(MIXED_FINAL.encode())
    if len(script.requests) != reopened or not turns("show", turn)["closed"]:
        raise ValueError("The original parent did not persist its completed report")
    final = status("status", batch)
    target_generation = 2 if script.cut == "crash-with-sibling" else 1
    target_state = "cancelled" if script.cut == "live" else "stop_unconfirmed"
    if (final["generation"] != target_generation or final["state"] != "partial"
        or [m["state"] for m in final["members"]] != ["completed", "completed", target_state]
        or final["members"][0] != roster["members"][0]
        or [m["agent_id"] for m in final["members"]] != [m["agent_id"] for m in roster["members"]]):
        raise ValueError("The mixed roster lost a stable member, settled outcome or selected stop")
    evidence = {"original_batch": original["id"], "mixed_batch": batch, "turn": turn,
                "stop": decision, "roster": final, "requests_before_reopen": before_resume}
    return evidence


def run_kimi(command, env, root, workspace, script, timeout):
    with open_kap(command, env, workspace, timeout, root / "kap.stderr") as (host, request):
        session = request("/sessions", {"cwd": str(workspace)})["id"]
        base = f"/sessions/{session}"

        def prompt(text):
            request(base + "/prompts", {
                "content": [{"type": "text", "text": text}], "model": "fixture",
                "swarm_mode": True, "permission_mode": "manual",
            })

        def wait():
            response = request(base + ":wait", {"timeout_ms": min(25, int(timeout - 1)) * 1000})
            if (response["timed_out"] or response["pending_interactions"]
                or response["session"].get("last_turn_outcome") != "completed"):
                raise ValueError("The KAP parent did not settle the native mixed review")

        prompt(PROMPT)
        wait()
        prompt(MIXED)
        if not script.epsilon_started.wait(timeout):
            raise TimeoutError("The KAP stop target did not start")
        deadline = time.monotonic() + timeout
        while True:
            [state] = (root / "home" / "sessions").glob(f"wd_*/{session}/state.json")
            agents = json.loads(state.read_text())["agents"]
            matching = [ident for ident, row in agents.items()
                        if row.get("parentAgentId") == "main" and row.get("labels", {}).get("swarmItem") == EPSILON]
            if matching:
                [epsilon] = matching
                break
            if host.poll() is not None or time.monotonic() >= deadline:
                raise TimeoutError("KAP did not persist the selected worker identity")
            time.sleep(0.05)
        script.after_stop = True
        stop = request(base + ":cancel", {"agent_id": epsilon})
        if not stop["cancelled"]:
            raise ValueError("KAP did not acknowledge the selected cancellation")
        wait()
        parent = request(base + "/agents/main/turns")
        if MIXED_FINAL not in json.dumps(parent) or script.mixed_report[-1]["agent_id"] != epsilon:
            raise ValueError("KAP lost the mixed report or the selected worker identity")
        (root / "kap-parent.json").write_text(json.dumps(parent, indent=2) + "\n")
        return {"session": session, "stop": stop, "members": script.mixed_report}


def run_sdk(command, env, root, workspace, script, timeout):
    session = str(uuid4())
    with ExitStack() as stack:
        peer = open_sdk(stack, command, env, root, workspace, timeout, "sdk.jsonl")

        def prompt(text, request_id):
            peer.json_send(id=request_id, method="session/prompt", params={
                "sessionId": session, "contentBlocks": [{"type": "text", "text": text}],
            })
            peer.json_until(lambda msg: msg.get("id") == request_id, "root prompt")
            peer.json_send(id=request_id + 1, method="session/wait", params={"sessionId": session})
            peer.json_until(lambda msg: msg.get("id") == request_id + 1, "root and descendants to finish")
            return [json.loads(line) for line in peer.log.read_bytes().splitlines()]

        def finished(events):
            return [msg["params"] for msg in events if msg.get("method") == "subagent.finished"
                    and msg["params"]["parentSessionId"] == session]

        original = prompt(PROMPT, 2)
        [beta] = [row["childSessionId"] for row in finished(original)
                  if finding(BETA, ITEMS[BETA]) in json.dumps(row.get("lastAssistantMessage"))]
        mixed = prompt(MIXED, 4)[len(original):]
        results = finished(mixed)
        [continued] = [row for row in results if FOLLOWUP_FINDING in json.dumps(row.get("lastAssistantMessage"))]
        [fresh] = [row for row in results if DELTA_FINDING in json.dumps(row.get("lastAssistantMessage"))]
        [stopped] = [row for row in results if row["childSessionId"] not in {beta, fresh["childSessionId"]}]
        started = {event["params"]["childSessionId"] for event in mixed if event.get("method") == "subagent.started"
                   and event["params"]["parentSessionId"] == session}
        if (continued["childSessionId"] != beta or continued["status"] != "ok" or fresh["status"] != "ok"
            or stopped["status"] != "error" or stopped["stopReason"] != "aborted"
            or started != {beta, fresh["childSessionId"], stopped["childSessionId"]}
            or MIXED_FINAL not in json.dumps(mixed)):
            raise ValueError("SDK receipts did not preserve the existing worker and stop only the fresh target")
        return {"session": session, "continued": beta, "fresh": fresh["childSessionId"], "stopped": stopped}


def run_arm(arm, command, build, root, timeout, *, cut):
    root.mkdir(mode=0o700)
    workspace = root / "workspace"
    seed_review(workspace)
    for path, value in ((DELTA, DELTA_VALUE), (EPSILON, EPSILON_VALUE)):
        (workspace / path).write_text(f"review_token = {value!r}\n")
    fixture.git(workspace, "add", "checks")
    fixture.git(workspace, "-c", "user.name=fixture", "-c", "user.email=fixture@localhost",
                "-c", "commit.gpgSign=false", "commit", "-qm", "Add mixed assignments")
    before, git_before = fixture.snapshot(workspace), fixture.git_state(workspace)
    script = MixedSwarm(arm, timeout, cut)
    evidence, error = None, None
    with fixture.serve(script) as base:
        env, _ = fixture.configure(arm, root, base)
        try:
            if arm != "wairu" and cut != "live":
                raise ValueError("Only the recorded Wairu parent supports the crash cuts in this runner")
            if arm == "deepseek":
                with (root / "dsh.patch.yml").open("a") as patch:
                    patch.write("- id: tool-subagent-control\n  config:\n    interrupt: true\n")
            runner = {"wairu": run_wairu, "kimi": run_kimi, "deepseek": run_sdk}[arm]
            evidence = runner(command, env, root, workspace, script, timeout)
        except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            error = str(exc)
        finally:
            script.release.set()
    (root / "requests.json").write_text(json.dumps(script.requests, indent=2) + "\n")
    if evidence:
        (root / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    checked = {
        "mixed_report": evidence is not None and script.mixed_report is not None,
        "exact_continuation": script.beta_read_exact is True,
        "selective_stop": script.epsilon_requests == 1,
        "provider_contract": not script.failures,
        "workspace_preserved": before == fixture.snapshot(workspace) and git_before == fixture.git_state(workspace),
    }
    return {"arm": arm, "build": build, "cut": cut, "pass": all(checked.values()), "checked": checked,
            "verified_steps": script.parent + script.followup_steps, "total_requests": len(script.requests),
            "client_error": error, "script_errors": script.failures}


if __name__ == "__main__":
    raise SystemExit(fixture.run_suite(
        run_arm, __doc__, cuts=("live", "crash-stopped", "crash-with-sibling"),
        cut_help="Selected-stop profile. The crash profiles use Wairu's recorded parent.",
    ))
