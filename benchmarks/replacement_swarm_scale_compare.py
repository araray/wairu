#!/usr/bin/env python3
"""Compare twelve-position swarm recovery through Wairu, Kimi KAP and the DeepSeek SDK."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4
from xml.etree import ElementTree

import replacement as fixture
from replacement_interactive import Peer
from replacement_swarm import exchange, open_kap
from replacement_swarm_scale import (
    CONTINUATION,
    FINAL,
    FRESH,
    MIXED_PROMPT,
    RETRY_AFTER,
    ROSTER,
    SEED,
    SEED_FINAL,
    SEED_PROMPT,
    STOPPED,
    THROTTLED,
    WRITERS,
    expected_finding,
    require,
    run_trial,
    seed,
    source,
    writer_content,
    writer_path,
    writer_replacement,
)

RECOVER = "Finish only the two interrupted assignments. Preserve the completed members and the selected stop."
RETRY_TASKS = {
    "right": "Resume the saved right edit. Confirm its result without repeating the edit.",
    THROTTLED: "Resume the original limited review after the interrupted provider request.",
}
COMPLETED = tuple(item for item in ROSTER if item not in {*RETRY_TASKS, STOPPED})


def save(root, name, evidence):
    (root / name).write_text(json.dumps(evidence, indent=2) + "\n")


def expected(item):
    if item in WRITERS:
        return f"UPDATED {item} actual=12"
    prefix = "Continued " if item == SEED[0] else ""
    return prefix + expected_finding(item)


def read_values(item, reply):
    line_data = json.dumps(reply)
    values = dict(re.findall(r"(expected|actual)=(\d+)", line_data))
    require(values == dict(line.split("=") for line in source(item).splitlines()),
            f"Wrong native read for {item}")
    return expected_finding(item)


class ReferenceScript:
    def __init__(self, arm, timeout, worktrees, lifecycle=None):
        self.arm = arm
        self.timeout = timeout
        self.worktrees = worktrees
        self.lifecycle = lifecycle
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []
        self.steps = {item: [] for item in ROSTER}
        self.steps[SEED[1]] = []
        self.parent_steps = []
        self.prepare_rate_limit = threading.Event()
        self.sent_rate_limit = threading.Event()
        self.release_host = threading.Event()
        self.right_waiting = threading.Event()
        self.stopped_waiting = threading.Event()
        self.limited_waiting = threading.Event()
        self.ids = {}
        self.observed = {}
        self.history_read = None
        self.right_feedback = None
        self.edit_feedback_mode = None
        self.stop_requested = False
        self.rate_limit_at = None
        self.limited_retry_at = None
        self.continuing = False
        self.capacity_denials = set()
        self.sdk_capacity = None
        self.sdk_activation_ids = {}
        self.dispatch_round = 0

    def wait_response(self, event, answer):
        def withheld():
            require(event.wait(self.timeout + 5), "Operator missed a provider barrier")
            return answer() if callable(answer) else answer

        return withheld

    def answer(self, body):
        messages = body["messages"]
        users = "\n".join(json.dumps(msg["content"]) for msg in messages if msg["role"] == "user")
        tools = {tool.get("function", tool)["name"] for tool in body.get("tools") or []}
        if fixture.TITLE in users and not tools:
            return "Twelve-position qualification"
        if RECOVER in users:
            return self.recover_parent(messages, tools, users)
        if MIXED_PROMPT in users:
            return self.parent("mixed", messages, tools)
        if SEED_PROMPT in users:
            return self.parent("seed", messages, tools)
        read, edit, _ = fixture.TOOLS[self.arm]
        if CONTINUATION in users:
            prior = exchange(messages, "read-history", read)
            require(prior == self.history_read, "Continued reviewer lost its exact prior read")
            self.steps["history"].append("continued")
            return expected("history")
        items = [item for item in (*SEED, *FRESH) if f"Read candidate {item}." in users]
        recovered = [item for item, task in RETRY_TASKS.items() if task in users]
        if recovered:
            require(self.continuing and len(recovered) == 1, "A worker resumed before the operator")
            item, = recovered
        else:
            require(len(items) == 1, "Provider received an unknown or ambiguous worker")
            item, = items
        steps = self.steps[item]
        if item == STOPPED:
            require(not steps, "Stopped reference member made another provider request")
            steps.append("held-for-stop")
            self.stopped_waiting.set()
            return self.wait_response(self.release_host, None)
        if item == THROTTLED and not steps:
            steps.append("waiting-for-429")
            self.limited_waiting.set()

            def throttle():
                self.rate_limit_at = time.monotonic()
                self.sent_rate_limit.set()
                return fixture.HttpFailure(429, {"type": "rate_limit_error", "message": "fixture rate limit"},
                                           headers={"Retry-After": str(RETRY_AFTER)})

            return self.wait_response(self.prepare_rate_limit, throttle)
        if item == THROTTLED and "read" not in steps:
            if not self.continuing:
                steps.append("retry-before-restart")
                return self.wait_response(self.release_host, None)
            self.limited_retry_at = time.monotonic()
        relative = writer_path(item, self.lifecycle)
        path = self.worktrees[item] / relative if item in WRITERS else relative
        field = "file_path" if self.arm == "deepseek" else "path"
        read_id, edit_id = f"read-{item}", f"patch-{item}"
        if recovered and item == "right":
            edit_exchange = fixture.native_feedback(messages, edit_id)
            if len(edit_exchange) == 2:
                feedback = exchange(messages, edit_id, edit)
                if feedback == self.right_feedback:
                    self.edit_feedback_mode = "exact"
                elif isinstance(feedback, str) and isinstance(self.right_feedback, str) and (
                    feedback.replace("\n", "") == self.right_feedback.replace("\n", "")
                ):
                    self.edit_feedback_mode = "newline-only"
                else:
                    self.edit_feedback_mode = "changed"
                steps.append("retained-edit-feedback")
            elif not fixture.native_feedback(messages, "verify-right"):
                steps.append("verify-saved-file")
                return "verify-right", read, {field: str(path)}
            else:
                verification = json.dumps(exchange(messages, "verify-right", read))
                require("actual=12" in verification, "Recovered writer could not verify its existing edit")
                self.edit_feedback_mode = "verified-by-read"
            steps.append("edit-confirmed")
            return expected(item)
        if not fixture.native_feedback(messages, read_id):
            require(read in tools and "read" not in steps, f"Missing or repeated read for {item}")
            steps.append("read")
            return read_id, read, {field: str(path)}
        returned = exchange(messages, read_id, read)
        result = read_values(item, returned)
        if item not in WRITERS:
            if item == "history":
                self.history_read = returned
            steps.append("finding")
            return result
        if not fixture.native_feedback(messages, edit_id):
            require(edit in tools and "edit" not in steps, f"Missing or repeated edit for {item}")
            steps.append("edit")
            return edit_id, edit, {field: str(path), "old_string": "actual=7",
                                   "new_string": writer_replacement(item, self.lifecycle)}
        returned = exchange(messages, edit_id, edit)
        require(path.read_text() == writer_content(item, self.lifecycle), f"Missing native edit for {item}")
        if item == "right":
            self.right_feedback = returned
            self.right_waiting.set()
            steps.append("feedback-unanswered")
            return self.wait_response(self.release_host, None)
        steps.append("edit-confirmed")
        return expected(item)

    def kimi_dispatch(self, phase, names, items=(), resume=None):
        require("AgentSwarm" in names, "Kimi did not advertise AgentSwarm")
        args = {"description": phase, "resume_agent_ids": resume} if resume else {"description": phase}
        if items:
            args.update(items=list(items), prompt_template="Read candidate {{item}}.")
        return f"scale-{phase}", "AgentSwarm", args

    def sdk_dispatch(self, phase, items):
        calls = []
        for item in items:
            call_id = f"{phase}-{item}"
            self.sdk_activation_ids[item] = call_id
            calls.append((call_id, "subagent", {
                "name": item, "description": f"Review {item}", "prompt": f"Read candidate {item}.",
            }))
        return calls

    def admit_sdk_remainder(self, messages, names):
        pending = []
        for item in FRESH:
            feedback = fixture.native_feedback(messages, self.sdk_activation_ids[item])
            require(len(feedback) == 2, f"SDK omitted the activation result for {item}")
            result = json.dumps(feedback[1])
            if limit := re.search(r"subagent limit reached \(active child limit: (\d+)\)", result):
                pending.append(item)
                self.capacity_denials.add(item)
                self.sdk_capacity = int(limit[1])
            else:
                require(f"started subagent {item}" in result, f"SDK did not start {item}")
        if not pending:
            return None
        wire = json.dumps(messages)
        reported = sum(expected(item) in wire for item in COMPLETED)
        active = len(ROSTER) - len(pending) - reported
        available = self.sdk_capacity - active
        if available <= 0:
            return self.sdk_wait("mixed", names)
        self.dispatch_round += 1
        self.parent_steps.append("mixed:capacity-retry")
        return self.sdk_dispatch(f"mixed-{self.dispatch_round}", pending[:available])

    def parent(self, phase, messages, names):
        initial = f"{phase}:admitted" not in self.parent_steps
        items = SEED if phase == "seed" else FRESH
        if initial:
            self.parent_steps.append(f"{phase}:admitted")
            if self.arm == "kimi":
                resume = {self.ids["history"]: CONTINUATION} if phase == "mixed" else None
                return self.kimi_dispatch(phase, names, items, resume)
            require({"subagent", "send_message", "wait_agent", "interrupt_agent"} <= names,
                    "DeepSeek SDK omitted delegation controls")
            calls = self.sdk_dispatch(phase, items)
            if phase == "mixed":
                calls.insert(0, ("mixed-history", "send_message", {"agent": "history", "message": CONTINUATION}))
            return calls
        if phase == "seed" and self.arm == "kimi":
            report = exchange(messages, "scale-seed", "AgentSwarm")
            rows = ElementTree.fromstring(report).findall("subagent")
            require([row.get("item") for row in rows] == list(SEED), "Kimi changed the seed roster")
            for item, row in zip(SEED, rows, strict=True):
                require(row.get("outcome") == "completed" and expected_finding(item) in (row.text or ""),
                        f"Kimi lost seed evidence for {item}")
                self.ids[item] = row.attrib["agent_id"]
        elif phase == "seed":
            for item in SEED:
                exchange(messages, f"seed-{item}", "subagent")
            if not all(expected_finding(item) in json.dumps(messages) for item in SEED):
                return self.sdk_wait(phase, names)
        elif self.arm == "deepseek":
            if remainder := self.admit_sdk_remainder(messages, names):
                return remainder
            if not self.stop_requested:
                def interrupt():
                    require(self.stopped_waiting.wait(self.timeout), "DeepSeek did not dispatch its stop target")
                    self.stop_requested = True
                    return "scale-stop", "interrupt_agent", {"agent": STOPPED}

                return interrupt
            ack = exchange(messages, "scale-stop", "interrupt_agent")
            require("interrupt requested" in json.dumps(ack), "DeepSeek refused its named stop")
            return self.sdk_wait(phase, names)
        else:
            raise ValueError("Kimi parent settled its full batch before the process cut")
        self.parent_steps.append("seed:reported")
        return SEED_FINAL

    def sdk_wait(self, phase, names):
        call_id = f"wait-{phase}-{self.parent_steps.count(phase + ':wait')}"
        require("wait_agent" in names and self.parent_steps.count(phase + ":wait") < len(ROSTER) + 4,
                f"DeepSeek did not settle the {phase} children")
        self.parent_steps.append(phase + ":wait")
        return call_id, "wait_agent", {"timeout_ms": 10000}

    def recover_parent(self, messages, names, users):
        require(self.continuing and MIXED_PROMPT in users, "Cold open lost the original mixed turn")
        if "recovery:admitted" not in self.parent_steps:
            self.parent_steps.append("recovery:admitted")
            require(all(expected(item) in users for item in COMPLETED),
                    "Operator did not carry the saved completed findings")
            if self.arm == "kimi":
                return self.kimi_dispatch("recovery", names,
                                          resume={self.ids[item]: task for item, task in RETRY_TASKS.items()})
            return [(f"recovery-{item}", "send_message", {"agent": item, "message": task})
                    for item, task in RETRY_TASKS.items()]
        if self.arm == "kimi":
            nodes = ElementTree.fromstring(exchange(messages, "scale-recovery", "AgentSwarm")).findall("subagent")
            require([(row.attrib["agent_id"], row.get("outcome")) for row in nodes] ==
                    [(self.ids[item], "completed") for item in RETRY_TASKS], "Kimi changed resumed identities")
            require(all(expected(item) in (row.text or "") for item, row in zip(RETRY_TASKS, nodes, strict=True)),
                    "Kimi did not report the two recovered workers")
        else:
            for item in RETRY_TASKS:
                exchange(messages, f"recovery-{item}", "send_message")
            if not all(expected(item) in json.dumps(messages) for item in RETRY_TASKS):
                return self.sdk_wait("recovery", names)
        self.parent_steps.append("recovery:reported")
        return "\n".join([FINAL, *(expected(item) if item != STOPPED else "STOPPED stopped" for item in ROSTER)])

    def recovery_prompt(self):
        return "\n".join((RECOVER, *(self.observed[item] for item in COMPLETED), "STOPPED stopped"))

    def cut(self, kill, observe_error):
        require(self.right_waiting.is_set() and self.limited_waiting.is_set() and self.stop_requested,
                "The cut did not include the unanswered edit, rate-limited reviewer and selected stop")
        self.prepare_rate_limit.set()
        require(self.sent_rate_limit.wait(self.timeout), "Provider did not emit the requested HTTP 429")
        observed = observe_error()
        kill()
        self.release_host.set()
        return observed


def wait_until(deadline, process, description, probe):
    while time.monotonic() < deadline and process.poll() is None:
        if value := probe():
            return value
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {description}")


def kimi_turns(request, base, ident):
    return request(base + f"/agents/{ident}/turns")["turns"]


def kimi_completed(turns, text, outcome):
    return next((turn for turn in reversed(turns) if turn.get("outcome") == outcome
                 and text in json.dumps(turn, ensure_ascii=False)), None)


def json_lines(data):
    return [json.loads(line) for line in data.splitlines(keepends=True) if line.endswith(b"\n")]


def run_kimi(command, env, root, workspace, script):
    deadline = time.monotonic() + script.timeout
    with ExitStack() as stack:
        host, request = stack.enter_context(open_kap(command, env, workspace, script.timeout, root / "kap.stderr"))
        session = request("/sessions", {"cwd": str(workspace)})["id"]
        base = f"/sessions/{session}"

        def prompt(text):
            request(base + "/prompts", {"content": [{"type": "text", "text": text}],
                                       "model": "fixture", "swarm_mode": True, "permission_mode": "yolo"})

        def wait():
            answer = request(base + ":wait", {"timeout_ms": min(25, int(script.timeout - 1)) * 1000})
            require(not answer["timed_out"] and not answer["pending_interactions"]
                    and answer["session"]["last_turn_outcome"] == "completed", "KAP parent did not finish")

        def current_workers():
            state_path, = (root / "home" / "sessions").glob(f"wd_*/{session}/state.json")
            agents = json.loads(state_path.read_text())["agents"]
            return {row["labels"]["swarmItem"]: ident for ident, row in agents.items()
                    if row.get("parentAgentId") == "main" and row.get("labels", {}).get("swarmItem") in FRESH}

        prompt(SEED_PROMPT)
        wait()
        prompt(MIXED_PROMPT)
        require(script.stopped_waiting.wait(script.timeout), "Kimi never launched the selected stop position")
        script.ids.update(wait_until(deadline, host, "the original KAP roster", lambda: (
            ids if len(ids := current_workers()) == len(FRESH) else None
        )))
        stop = request(base + ":cancel", {"agent_id": script.ids[STOPPED]})
        require(stop["cancelled"], "KAP rejected the selected stop")
        script.stop_requested = True

        def completed():
            rows = {item: kimi_completed(kimi_turns(request, base, script.ids[item]), expected(item), "completed")
                    for item in COMPLETED}
            stopped = kimi_completed(kimi_turns(request, base, script.ids[STOPPED]), "", "interrupted")
            if stopped:
                require(stopped.get("end_reason") == "user_cancelled", "KAP lost the operator stop reason")
            return (rows, stopped) if all(rows.values()) and stopped else None

        saved, stopped = wait_until(deadline, host, "completed and stopped KAP turns", completed)
        script.observed = {item: expected(item) for item in saved}
        save(root, "at-kill-workers.json", {"completed": saved, "stopped": stopped})

        def kill():
            os.killpg(host.pid, signal.SIGKILL)
            require(host.wait(timeout=5) == -signal.SIGKILL, "KAP missed its cold cut")

        def observe_error():
            wire, = (root / "home" / "sessions").glob(
                f"wd_*/{session}/agents/{script.ids[THROTTLED]}/wire.jsonl",
            )

            def terminal_step():
                for row in json_lines(wire.read_bytes()):
                    event = row.get("event", {})
                    if event.get("type") == "step.end" and event.get("finishReason") == "error":
                        return row
                return None

            return wait_until(deadline, host, "the original KAP provider error", terminal_step)

        save(root, "at-kill-rate-limit.json", script.cut(kill, observe_error))
        before_open = len(script.requests)
        _, request = stack.enter_context(open_kap(command, env, workspace, script.timeout, root / "reopened.kap.stderr"))
        require(request(base)["id"] == session, "KAP restored the wrong parent")
        require(completed() == (saved, stopped), "KAP changed a completed or stopped worker turn")
        require(len(script.requests) == before_open, "KAP sent a request on cold open")
        script.continuing = True
        prompt(script.recovery_prompt())
        wait()
        parent = kimi_turns(request, base, "main")
        require(kimi_completed(parent, FINAL, "completed"), "KAP lost the recovered final answer")
        save(root, "recovered-parent.json", parent)
        return {"session": session, "stop": stop, "worker_ids": script.ids}


def sdk_connect(stack, command, env, root, workspace, timeout, log):
    args = [command, "--profile", "sdk", "--patch", str(root / "dsh.patch.yml")]
    peer = stack.enter_context(Peer(args, {**env, "DSH_PERMISSION_MODE": "danger-full-access"},
                                    workspace, timeout, root / log, rpc=True))
    peer.json_send(id=1, method="initialize", params={
        "cwd": str(workspace), "provider": "deepseek-official", "model": fixture.MODEL,
    })
    peer.json_until(lambda msg: msg.get("id") == 1, "SDK initialization")
    return peer


def run_sdk(command, env, root, workspace, script):
    session = str(uuid4())
    with ExitStack() as stack:
        peer = sdk_connect(stack, command, env, root, workspace, script.timeout, "sdk.jsonl")

        def rpc(method, ident, **params):
            peer.json_send(id=ident, method=method, params={"sessionId": session, **params})
            return peer.json_until(lambda msg: msg.get("id") == ident, method)

        def prompt(text, ident):
            rpc("session/prompt", ident, contentBlocks=[{"type": "text", "text": text}])

        def finished(message):
            params = message.get("params", {})
            return params if message.get("method") == "subagent.finished" and params["parentSessionId"] == session else None

        def records():
            return json_lines(peer.log.read_bytes())

        def archive_rows(item):
            paths = list((root / "home" / "sessions").glob(f"*/{script.ids[item]}/session.v4.jsonl.zstd"))
            if not paths:
                return []
            archive, = paths
            result = subprocess.run(["zstd", "-qdc", "--", str(archive)], capture_output=True, timeout=5)
            return json_lines(result.stdout)

        def archives():
            rows = {}
            for item in (*COMPLETED, STOPPED):
                turns = archive_rows(item)
                ended = [row["data"]["reason"]["kind"] for row in turns if row["type"] == "turn/end"]
                if not ended or ended[-1] != ("aborted" if item == STOPPED else "completed"):
                    return None
                if item != STOPPED and not any(row["type"] == "assistant/message"
                                               and expected(item) in json.dumps(row) for row in turns):
                    return None
                rows[item] = turns
            return rows

        prompt(SEED_PROMPT, 2)
        rpc("session/wait", 3)
        original = records()
        for item in SEED:
            receipt, = [row for event in original if (row := finished(event)) and
                         expected_finding(item) in json.dumps(row.get("lastAssistantMessage"))]
            require(receipt["status"] == "ok", "SDK seed review did not finish")
            script.ids[item] = receipt["childSessionId"]
        require(SEED_FINAL in json.dumps(original), "SDK parent did not finish the seed reviews")
        prompt(MIXED_PROMPT, 4)
        receipts = {}
        while len(receipts) < len(COMPLETED) + 1:
            event = peer.json_until(lambda msg: finished(msg) is not None, "SDK completed and stopped workers")
            row = event["params"]
            if row["status"] == "error" and row.get("stopReason") == "aborted":
                receipts[STOPPED] = row
                continue
            text = json.dumps(row.get("lastAssistantMessage"))
            matching = [item for item in COMPLETED if expected(item) in text]
            require(row["status"] == "ok" and len(matching) == 1, f"Unexpected SDK worker result: {row.get('stopReason')}")
            receipts[matching[0]] = row
        require(receipts["history"]["childSessionId"] == script.ids["history"], "SDK changed continued reviewer")
        script.observed = {item: expected(item) for item in COMPLETED}
        script.ids.update({item: row["childSessionId"] for item, row in receipts.items()})
        assigned = {}
        for message in records():
            params = message.get("params", {})
            event = params.get("event", {})
            if message.get("method") == "session.event" and event.get("type") == "user/message":
                for item in FRESH:
                    if f"Read candidate {item}." in json.dumps(event["data"].get("content")):
                        assigned[item] = params["sessionId"]
        for item, child in assigned.items():
            require(script.ids.get(item, child) == child, f"SDK gave a different completion ID for {item}")
            script.ids[item] = child
        require(set(assigned) == set(FRESH), "SDK omitted an originally assigned child")
        require(set(ROSTER) <= script.ids.keys(), "SDK omitted a worker session ID")
        require(len({script.ids[item] for item in ROSTER}) == len(ROSTER), "SDK reused an unrelated worker ID")
        saved = wait_until(peer.deadline, peer.process, "the durable child archives", archives)
        save(root, "at-kill-workers.json", {"receipts": receipts, "archives": saved})

        def observe_error():
            def limiter_failure():
                for row in archive_rows(THROTTLED):
                    if row["type"] != "turn/end":
                        continue
                    failure = row["data"]["reason"].get("error", {})
                    if failure.get("status") == 429 and failure.get("providerRetryAfterMs") == RETRY_AFTER * 1000:
                        return row
                return None

            return wait_until(peer.deadline, peer.process, "the durable SDK rate limit", limiter_failure)

        save(root, "at-kill-rate-limit.json", script.cut(peer.kill, observe_error))
        before_open = len(script.requests)
        peer = sdk_connect(stack, command, env, root, workspace, script.timeout, "reopened.sdk.jsonl")
        rpc("session/resume", 2)
        rpc("session/wait", 3)
        require(archives() == saved, "SDK changed the saved completed or stopped child histories")
        require(len(script.requests) == before_open, "SDK sent a request on cold open")
        script.continuing = True
        prompt(script.recovery_prompt(), 4)
        rpc("session/wait", 5)
        recovered = records()
        rows = {row["childSessionId"]: row for event in recovered if (row := finished(event))}
        require(set(rows) == {script.ids[item] for item in RETRY_TASKS}, "SDK changed resumed identities")
        for item in RETRY_TASKS:
            row = rows[script.ids[item]]
            require(row["status"] == "ok" and expected(item) in json.dumps(row.get("lastAssistantMessage")),
                    f"SDK did not settle {item} after the cut")
        require(FINAL in json.dumps(recovered), "SDK lost the recovered final answer")
        return {"session": session, "stop": receipts[STOPPED], "worker_ids": script.ids}


def run_arm(arm, command, build, root, timeout, *, lifecycle=None, graduate=None, provision=None,
            grade_reference=None):
    if arm == "wairu":
        trial = run_trial(command, root, timeout, lifecycle=lifecycle, graduate=graduate)
        return {"arm": arm, "build": build, "pass": trial["pass"], "total_requests": trial["wire_requests"],
                "scores": trial["scores"], "verified_steps": ["original-parent", "persisted-429", "queued-stop"],
                "parent_reused": True, "stop_requests": 0, "edit_feedback": "exact",
                "retry_seconds_after_429": RETRY_AFTER + trial["route_wait"]["retry_at"] -
                trial["route_wait"]["blocked_until"],
                "honored_retry_after": True, "worktree_assignment": "managed", "shared_budget": True,
                **({"worktree_lifecycle": trial["worktree_lifecycle"]} if graduate else {})}

    root.mkdir(mode=0o700)
    workspace = root / "workspace"
    seed(workspace, lifecycle)
    before = fixture.snapshot(workspace), fixture.git_state(workspace)
    native = provision(arm, root, workspace, lifecycle, timeout) if provision else None
    if native:
        worktrees = {item: Path(row["path"]) for item, row in native["worktrees"].items()}
    else:
        worktrees = {item: root / item for item in WRITERS}
        for item, checkout in worktrees.items():
            fixture.git(workspace, "worktree", "add", "-q", "-b", f"fixture/{item}", str(checkout), "HEAD")

    script = ReferenceScript(arm, timeout, worktrees, lifecycle)
    evidence, error = None, None
    with fixture.serve(script) as base:
        env, _ = fixture.configure(arm, root, base)
        if arm == "deepseek":
            with (root / "dsh.patch.yml").open("a") as patch:
                patch.write("- id: tool-subagent-control\n  config:\n    interrupt: true\n")
        try:
            runner = run_kimi if arm == "kimi" else run_sdk
            evidence = runner(command, env, root, workspace, script)
        except (ValueError, OSError, KeyError, TypeError, subprocess.SubprocessError, ElementTree.ParseError) as exc:
            error = str(exc)
        finally:
            script.prepare_rate_limit.set()
            script.release_host.set()

    save(root, "requests.json", script.requests)
    save(root, "steps.json", script.steps)
    if evidence:
        save(root, "evidence.json", evidence)
    elapsed = (script.limited_retry_at - script.rate_limit_at
               if script.limited_retry_at is not None and script.rate_limit_at is not None else None)
    fixed_once = all(script.steps[item].count("edit") == 1 and
                     (checkout / writer_path(item, lifecycle)).read_text() == writer_content(item, lifecycle) and
                     fixture.git(checkout, "diff", "--name-only").splitlines() == [writer_path(item, lifecycle)]
                     for item, checkout in worktrees.items())
    checked = {
        "settled_parent_and_original_children": evidence is not None and "recovery:reported" in script.parent_steps,
        "exact_continued_read": script.steps["history"] == ["read", "finding", "continued"],
        "one_selected_stop": script.stop_requested and script.steps[STOPPED] == ["held-for-stop"],
        "isolated_native_edits_once": fixed_once,
        "workspace_preserved": before == (fixture.snapshot(workspace), fixture.git_state(workspace)),
        "provider_contract": not script.failures,
    }
    graduation = (grade_reference(arm, root, workspace, script, native, before)
                  if grade_reference and all(checked.values()) else {})
    if graduation:
        checked["worktree_lifecycle"] = graduation["pass_checks"]
    return {
        "arm": arm, "build": build, "pass": all(checked.values()), "checked": checked,
        "verified_steps": script.parent_steps, "total_requests": len(script.requests),
        "client_error": error, "script_errors": script.failures,
        "edit_feedback": script.edit_feedback_mode, "retry_seconds_after_429": elapsed,
        "honored_retry_after": elapsed >= RETRY_AFTER if elapsed is not None else None,
        "parent_reused": False if evidence else None, "stop_requests": len(script.steps[STOPPED]),
        "worktree_assignment": "reference-worktree-service" if native else "fixture-provisioned", "shared_budget": None,
        "capacity": script.sdk_capacity, "capacity_denials": sorted(script.capacity_denials),
        "pre_restart_retries": script.steps[THROTTLED].count("retry-before-restart"),
        **({"worktree_lifecycle": graduation} if graduation else {}),
    }


if __name__ == "__main__":
    raise SystemExit(fixture.run_suite(run_arm, __doc__))
