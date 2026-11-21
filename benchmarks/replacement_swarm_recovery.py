#!/usr/bin/env python3
"""Kill a real swarm host with one completed reviewer and two unanswered replies."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import threading
import time
from uuid import uuid4

import replacement as fixture
from replacement_interactive import Peer
from replacement_interactive import wairu_status as turn_status
from replacement_swarm import (
    DELEGATE,
    FINAL,
    ITEMS,
    PROMPT,
    SwarmScript,
    exchange,
    finding,
    foreground_workers,
    open_kap,
    open_sdk,
    seed_review,
    wairu_status,
)

ALPHA = "checks/alpha.py"
PENDING = tuple(path for path in ITEMS if path != ALPHA)
CONTINUE = "Recover the original review. Keep alpha's completed finding. Continue only the original beta and gamma workers. Report all three findings."


def task(path):
    return f"Q06_RECOVER {path} Reuse the earlier read if it is available. Otherwise read this same file and report its review token."


def audit_file(root, name, data):
    (root / name).write_text(json.dumps(data, indent=2) + "\n")


class InterruptedSwarm(SwarmScript):
    def __init__(self, arm, timeout):
        super().__init__(arm, timeout, "fresh")
        self.held = {}
        self.ready = threading.Event()
        self.release = threading.Event()
        self.worker_ids = {}
        self.retries = {}
        self.recovery_steps = []
        self.parent_received_alpha = None

    def retry(self, parent, ids):
        with self.lock:
            if self.held.keys() != set(PENDING) or self.workers[ALPHA] != ["read_proposed", "finding_emitted"]:
                raise ValueError("The host was not killed at the matched partial-review boundary")
            if set(ids) != set(ITEMS) or len(set(ids.values())) != len(ITEMS):
                raise ValueError("Did not capture three distinct worker identities at the cut")
            self.worker_ids = ids
            self.restart_mark(parent)
            self.release.set()

    def answer(self, body):
        if body["model"] == fixture.MODEL:
            messages = body["messages"]
            users = "\n".join(json.dumps(msg["content"]) for msg in messages if msg["role"] == "user")
            if CONTINUE in users and body.get("tools"):
                names = {tool.get("function", tool)["name"] for tool in body["tools"]}
                return self.answer_reference_parent(messages, names, users)
            addressed = [path for path in PENDING if task(path) in users]
            if addressed:
                [path] = addressed
                return self.answer_retry(path, messages)
        return super().answer(body)

    def answer_worker(self, path, messages, advertised):
        if path not in PENDING or self.workers[path] == []:
            return super().answer_worker(path, messages, advertised)
        if self.release.is_set():
            return self.answer_retry(path, messages)
        if path in self.held:
            raise ValueError(f"{path} issued an extra request before the crash")
        reply = exchange(messages, f"q06_read_{ITEMS[path].split('-')[0]}", fixture.TOOLS[self.arm][0])
        if ITEMS[path] not in json.dumps(reply):
            raise ValueError(f"The held request for {path} lacks its native read")
        self.held[path] = reply
        if self.held.keys() == set(PENDING):
            self.ready.set()

        def withhold_reply():
            if not self.release.wait(self.timeout + 5):
                raise ValueError("Operator missed the partial-review cut")
            return None

        return withhold_reply

    def answer_retry(self, path, messages):
        if not self.restart:
            raise ValueError("The worker received retry instructions before the crash")
        label = ITEMS[path].split("-")[0]
        read = fixture.TOOLS[self.arm][0]
        retry_id = f"q06_retry_read_{label}"
        retained = fixture.native_feedback(messages, f"q06_read_{label}")
        if path not in self.retries:
            match retained:
                case [("call", name), ("reply", reply, False)] if name == read and ITEMS[path] in json.dumps(reply):
                    self.retries[path] = {"read": "retained", "exact": reply == self.held[path], "finished": True}
                case _:
                    self.retries[path] = {"read": "repeated", "finished": False}
                    field = "file_path" if self.arm == "deepseek" else "path"
                    return retry_id, read, {field: path}
        else:
            attempt = self.retries[path]
            if attempt["finished"] or ITEMS[path] not in json.dumps(exchange(messages, retry_id, read)):
                raise ValueError(f"Retry for {path} did not settle one correct read")
            attempt["finished"] = True
        self.workers[path].append("finding_emitted")
        return finding(path, ITEMS[path]) + "\nGOAL_COMPLETE"

    def answer_reference_parent(self, messages, advertised, users):
        if not self.restart:
            raise ValueError("Parent continuation raced ahead of the crash")
        delegate = "send_message" if self.arm == "deepseek" else DELEGATE[self.arm]
        if not self.recovery_steps:
            if delegate not in advertised or PROMPT not in users:
                raise ValueError("Original parent context or continuation tool was unavailable")
            alpha = finding(ALPHA, ITEMS[ALPHA])
            prior_text = (json.dumps(msg.get("content")) for msg in messages)
            self.parent_received_alpha = any(
                alpha in content and CONTINUE not in content for content in prior_text
            )
            self.recovery_steps.append("continued")
            if self.arm == "deepseek":
                return [(f"q06_recover_{index}", delegate, {
                    "agent": ITEMS[path].split("-")[0], "message": task(path),
                }) for index, path in enumerate(PENDING, 1)]
            return "q06_recover", delegate, {
                "description": "Finish interrupted reviewers",
                "resume_agent_ids": {self.worker_ids[path]: task(path) for path in PENDING},
            }
        if "reported" in self.recovery_steps:
            raise ValueError("Reference parent sent another review after reporting")
        if self.arm == "deepseek":
            for index in range(1, len(PENDING) + 1):
                exchange(messages, f"q06_recover_{index}", delegate)
            report = json.dumps(messages)
            if any(finding(path, ITEMS[path]) not in report for path in PENDING):
                if "wait_agent" not in advertised or len(self.recovery_steps) > 6:
                    raise ValueError("Reference parent did not receive both pending findings")
                self.recovery_steps.append("waited")
                return f"q06_recover_wait_{len(self.recovery_steps)}", "wait_agent", {"timeout_ms": 10000}
        else:
            report = exchange(messages, "q06_recover", delegate)
            workers = foreground_workers(self.arm, report)
            if [(path, ident) for path, ident, _, _ in workers] != [(path, self.worker_ids[path]) for path in PENDING]:
                raise ValueError("Kimi recovered different worker identities or changed their order")
            if any(not ok or finding(path, ITEMS[path]) not in summary for path, _, ok, summary in workers):
                raise ValueError("Kimi did not deliver both resumed findings")
        if finding(ALPHA, ITEMS[ALPHA]) not in json.dumps(messages):
            raise ValueError("Parent did not receive the preserved alpha finding")
        self.recovery_steps.append("reported")
        return "\n".join([FINAL, *(finding(path, token) for path, token in ITEMS.items())])


def run_wairu(command, env, root, workspace, script, timeout):
    config = ["--config", str(root / "wairu.toml")]
    flags = [*config, "run", "--engine", "lite", "--provider", "deepseek", "--model", fixture.MODEL,
             "--tui-backend", "avui"]

    def tty(name, *options):
        return Peer([command, *flags, *options], {**env, "TERM": "xterm-256color"}, workspace,
                    timeout, root / f"{name}.log")

    def status(*args):
        return wairu_status(command, env, root, workspace, timeout, *args)

    def turns(*args):
        return turn_status(command, env, root, workspace, timeout, *args)

    def enable(peer):
        peer.terminal(b"Enter sends")
        peer.send(b"/swarm on\r")
        peer.terminal(b"Local swarm on.")

    with tty("original", "--record-turns", "--session", "owner") as peer:
        enable(peer)
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"/allow 1")
        peer.send(b"/allow 1\r")
        if not script.ready.wait(timeout):
            raise TimeoutError("Wairu did not reach both held worker requests")
        [entry] = status("list")
        batch = entry["id"]
        deadline = time.monotonic() + timeout
        while True:
            original = status("status", batch)
            members = original["members"]
            if [row["state"] for row in members] == ["completed", "started", "started"]:
                break
            if peer.process.poll() is not None or time.monotonic() >= deadline:
                raise TimeoutError("Wairu did not publish the expected partial roster")
        ids = {row["item"]: row["agent_id"] for row in members}
        peer.kill()
    [turn] = [row["id"] for row in turns("list")]
    [call] = turns("show", turn)["calls"]
    if call.get("swarm_batch") != batch or call["state"] != "started":
        raise ValueError("The recorded parent was not bound to the interrupted batch")
    if status("status", batch) != original:
        raise ValueError("The interrupted roster changed after Wairu died")
    audit_file(root, "at-kill-roster.json", original)
    script.retry("owner", ids)
    with tty("suspended", "--resume-turn", turn) as peer:
        peer.terminal(b"swarm_pending")
    script.reopened()
    with tty("operator", "--session", "owner") as peer:
        enable(peer)
        commands = f"/swarm resume {batch} --generation 1 --member 2 --member 3 --retry-unknown\r"
        peer.send(commands.encode())
        peer.terminal(ITEMS[PENDING[-1]].encode())
    resumed = status("status", batch)
    rows = resumed["members"]
    if (resumed["generation"] != 2 or len(status("list")) != 1 or rows[0] != members[0]
        or {row["item"]: row["agent_id"] for row in rows} != ids):
        raise ValueError("Wairu did not preserve the original batch and settled sibling")
    audit_file(root, "recovered-roster.json", resumed)
    with tty("recovered", "--resume-turn", turn) as peer:
        peer.terminal(FINAL.encode())
    if not turns("show", turn)["closed"]:
        raise ValueError("Wairu did not settle the original parent turn")
    return {"turn": turn, "batch": batch, "worker_ids": ids, "parent_reused": True}


def kimi_completed_review(turns, finding_text):
    for turn in turns:
        if turn.get("outcome") == "completed":
            for item in turn["items"]:
                if item["type"] == "assistant_message" and finding_text in item.get("text", ""):
                    return turn["turn_id"], item["text"]
    return None


def run_kimi(command, env, root, workspace, script, timeout):
    with contextlib.ExitStack() as stack:
        host, request = stack.enter_context(open_kap(command, env, workspace, timeout, root / "kap.stderr"))
        session = request("/sessions", {"cwd": str(workspace)})["id"]
        base = f"/sessions/{session}"

        def prompt(text):
            request(base + "/prompts", {
                "content": [{"type": "text", "text": text}], "model": "fixture",
                "swarm_mode": True, "permission_mode": "manual",
            })

        def worker_turns(ident):
            return request(base + f"/agents/{ident}/turns")["turns"]

        prompt(PROMPT)
        if not script.ready.wait(timeout):
            raise TimeoutError("Kimi did not reach both held worker requests")
        [state] = (root / "home" / "sessions").glob(f"wd_*/{session}/state.json")
        agents = json.loads(state.read_text())["agents"]
        ids = {row["labels"]["swarmItem"]: ident for ident, row in agents.items()
               if row.get("parentAgentId") == "main" and row.get("labels", {}).get("swarmItem") in ITEMS}
        alpha = finding(ALPHA, ITEMS[ALPHA])
        wire = state.parent / "agents" / ids[ALPHA] / "wire.jsonl"
        deadline = time.monotonic() + timeout
        while True:
            saved = wire.read_bytes() if wire.exists() else b""
            if alpha.encode() in saved and b'"turn.ended"' in saved:
                completed = worker_turns(ids[ALPHA])
                original = kimi_completed_review(completed, alpha)
                if original:
                    break
            if host.poll() is not None or time.monotonic() >= deadline:
                raise TimeoutError("Kimi did not publish the completed alpha turn")
            time.sleep(0.05)
        os.killpg(host.pid, signal.SIGKILL)
        if host.wait(timeout=5) != -signal.SIGKILL:
            raise ValueError("Kimi KAP missed the process cut")
        audit_file(root, "at-kill-alpha.json", completed)
        script.retry(session, ids)
        _, request = stack.enter_context(open_kap(command, env, workspace, timeout, root / "reopened.kap.stderr"))
        preserved = worker_turns(ids[ALPHA])
        audit_file(root, "reopened-alpha.json", preserved)
        if request(base)["id"] != session or kimi_completed_review(preserved, alpha) != original:
            raise ValueError("Kimi did not preserve the original session and alpha finding")
        script.reopened()
        # Foreground AgentSwarm had not published its aggregate before the kill.
        # Carry the observed completed turn into the explicit parent continuation.
        prompt(f"{CONTINUE}\nSaved completed reviewer report from KAP:\n{original[1]}")
        settled = request(base + ":wait", {"timeout_ms": max(1, int(min(25, timeout - 1) * 1000))})
        turns = worker_turns("main")
        audit_file(root, "recovered-kap-turns.json", turns)
        if (settled["timed_out"] or settled["pending_interactions"]
            or settled["session"].get("last_turn_outcome") != "completed" or FINAL not in json.dumps(turns)):
            raise ValueError("Kimi did not publish the recovered parent report")
        for path in PENDING:
            history = worker_turns(ids[path])
            audit_file(root, f"recovered-{ids[path]}-turns.json", history)
            if finding(path, ITEMS[path]) not in json.dumps(history):
                raise ValueError("Kimi did not preserve the resumed worker's own finding")
        return {"session": session, "worker_ids": ids, "parent_reused": False, "operator_carried_alpha": True}


def run_sdk(command, env, root, workspace, script, timeout):
    session = str(uuid4())
    with contextlib.ExitStack() as stack:
        peer = open_sdk(stack, command, env, root, workspace, timeout, "sdk.jsonl")

        def prompt(text, ident):
            peer.json_send(id=ident, method="session/prompt", params={
                "sessionId": session, "contentBlocks": [{"type": "text", "text": text}],
            })
            peer.json_until(lambda msg: msg.get("id") == ident, "SDK prompt receipt")

        def wait(ident):
            peer.json_send(id=ident, method="session/wait", params={"sessionId": session})
            peer.json_until(lambda msg: msg.get("id") == ident, "SDK root and child settlement")

        def events():
            return [json.loads(line) for line in peer.log.read_bytes().splitlines(keepends=True)
                    if line.endswith(b"\n")]

        prompt(PROMPT, 2)
        if not script.ready.wait(timeout):
            raise TimeoutError("DeepSeek did not reach both held worker requests")
        alpha = finding(ALPHA, ITEMS[ALPHA])
        finished = peer.json_until(lambda msg: msg.get("method") == "subagent.finished"
                                   and msg["params"]["parentSessionId"] == session
                                   and alpha in json.dumps(msg["params"].get("lastAssistantMessage")),
                                   "settled alpha worker")
        ids = {}
        for message in events():
            params = message.get("params", {})
            event = params.get("event", {})
            if message.get("method") == "session.event" and event.get("type") == "user/message":
                for path in ITEMS:
                    if f"Review audit item {path}." in json.dumps(event["data"].get("content")):
                        ids[path] = params["sessionId"]
        if finished["params"]["childSessionId"] != ids.get(ALPHA) or finished["params"]["status"] != "ok":
            raise ValueError("DeepSeek did not finish the originally assigned alpha child")
        [archive] = (root / "home" / "sessions").glob(f"*/{ids[ALPHA]}/session.v4.jsonl.zstd")

        def alpha_archive():
            recorded = subprocess.run(["zstd", "-qdc", "--", str(archive)], env=env, timeout=5, capture_output=True)
            rows = [json.loads(line) for line in recorded.stdout.splitlines(keepends=True) if line.endswith(b"\n")]
            if (any(row["type"] == "assistant/message" and alpha in json.dumps(row) for row in rows)
                and any(row["type"] == "turn/end" and row["data"]["reason"]["kind"] == "completed" for row in rows)):
                return rows
            return None

        deadline = time.monotonic() + timeout
        while not (saved_alpha := alpha_archive()):
            if peer.process.poll() is not None or time.monotonic() >= deadline:
                raise TimeoutError("DeepSeek did not durably record alpha's completed turn")
            time.sleep(0.05)
        peer.kill()
        audit_file(root, "at-kill-alpha.json", saved_alpha)
        script.retry(session, ids)
        peer = open_sdk(stack, command, env, root, workspace, timeout, "reopened.sdk.jsonl")
        peer.json_send(id=2, method="session/resume", params={"sessionId": session})
        peer.json_until(lambda msg: msg.get("id") == 2, "SDK resume of original parent")
        wait(3)
        script.reopened()
        completed_text = "\n".join(block["text"] for block in finished["params"]["lastAssistantMessage"]
                                   if block["type"] == "text")
        prompt(f"{CONTINUE}\nSaved completed reviewer report from SDK:\n{completed_text}", 4)
        wait(5)
        recovered = events()
        reports = {msg["params"]["childSessionId"]: msg["params"] for msg in recovered
                   if msg.get("method") == "subagent.finished" and msg["params"]["parentSessionId"] == session}
        if set(reports) != {ids[path] for path in PENDING}:
            raise ValueError("DeepSeek did not resume exactly the original unfinished children")
        for path in PENDING:
            report = reports[ids[path]]
            if report["status"] != "ok" or finding(path, ITEMS[path]) not in json.dumps(report.get("lastAssistantMessage")):
                raise ValueError("DeepSeek did not settle the recovered child finding")
        if FINAL not in json.dumps(recovered):
            raise ValueError("DeepSeek SDK did not publish the recovered final report")
        if alpha_archive() != saved_alpha:
            raise ValueError("DeepSeek changed alpha's original persisted turn")
        return {"session": session, "worker_ids": ids, "parent_reused": False, "operator_carried_alpha": True}


def run_arm(arm, command, build, root, timeout):
    root.mkdir(mode=0o700)
    workspace = root / "workspace"
    seed_review(workspace)
    before, git_before = fixture.snapshot(workspace), fixture.git_state(workspace)
    script = InterruptedSwarm(arm, timeout)
    error, evidence = None, None
    with fixture.serve(script) as base:
        env, _ = fixture.configure(arm, root, base)
        runner = {"wairu": run_wairu, "kimi": run_kimi, "deepseek": run_sdk}[arm]
        try:
            evidence = runner(command, env, root, workspace, script, timeout)
        except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
            error = str(exc)
        finally:
            script.release.set()
    audit_file(root, "requests.json", script.requests)
    checked = {
        "matched_process_cut": bool(script.restart),
        "idle_reopen": "main_requests_at_reopen" in (script.restart or {}),
        "selective_worker_recovery": set(script.retries) == set(PENDING)
        and all(item["finished"] for item in script.retries.values()),
        "native_parent_report": "reported" in (script.parent if arm == "wairu" else script.recovery_steps),
        "public_receipts": evidence is not None and error is None,
        "provider_contract": not script.failures,
        "workspace_preserved": before == fixture.snapshot(workspace) and git_before == fixture.git_state(workspace),
    }
    return {
        "scenario": "Q06/Q03", "arm": arm, "build": build, "pass": all(checked.values()), "checked": checked,
        "verified_steps": script.parent + script.recovery_steps, "total_requests": len(script.requests),
        "title_requests": script.title_requests, "restart": script.restart, "retried_workers": script.retries,
        "parent_received_alpha": script.parent_received_alpha, "evidence": evidence,
        "client_error": error, "script_errors": script.failures,
    }


if __name__ == "__main__":
    raise SystemExit(fixture.run_suite(run_arm, __doc__))
