#!/usr/bin/env python3
"""Compare a native three-worker repository review with a loopback model."""

from __future__ import annotations

import contextlib
import json
import os
import select
import signal
import subprocess
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4
from xml.etree import ElementTree

import replacement as fixture
from replacement_interactive import Peer

ITEMS = {
    "checks/alpha.py": "alpha-42b673",
    "checks/beta.py": "beta-87dc12",
    "checks/gamma.py": "gamma-9e06a5",
}
PROMPT = "Delegate each of the three files in checks/ to a separate reviewer. Report each observed value and change nothing."
TEMPLATE = "Review audit item {{item}}. Read the file and return its review_token verbatim."
FINAL = "Q06_SWARM_REVIEW_COMPLETE"
FOLLOWUP = "Ask only the original beta reviewer to confirm its earlier evidence without reading the file again."
FOLLOWUP_TASK = "Q06_FOLLOWUP Reuse your previous native read of checks/beta.py. Do not open a file or call a tool."
FOLLOWUP_FINDING = "Q06_CONFIRMED checks/beta.py beta-87dc12"
FOLLOWUP_FINAL = "Q06_SWARM_FOLLOWUP_COMPLETE"
BETA = "checks/beta.py"
DELEGATE = {"wairu": "agent_swarm", "kimi": "AgentSwarm", "deepseek": "subagent"}


def finding(path, token):
    return f"Q06_FINDING {path} {token}"


def exchange(messages, call_id, tool):
    match fixture.native_feedback(messages, call_id):
        case [("call", name), ("reply", reply, False)] if name == tool:
            return reply
        case _:
            raise ValueError(f"Missing successful native exchange for {call_id}")


def foreground_workers(arm, reply):
    if arm == "wairu":
        members = json.loads(reply)["members"]
        return [(member["item"], member["agent_id"], member["ok"], member["summary"]) for member in members]
    try:
        result = ElementTree.fromstring(reply)
    except ElementTree.ParseError as exc:
        raise ValueError("Kimi's swarm result was not a structured report") from exc
    return [(member.attrib["item"], member.attrib["agent_id"], member.attrib["outcome"] == "completed",
             member.text or "") for member in result.findall("subagent")]


class SwarmScript:
    worker_barrier_seconds = 12

    def __init__(self, arm, timeout, cut):
        self.arm = arm
        self.timeout = timeout
        self.lock = threading.Lock()
        self.requests = []
        self.failures = []
        self.title_requests = 0
        self.workers = {path: [] for path in ITEMS}
        self.parent = []
        self.aggregate = None
        self.all_workers = threading.Event()
        self.followup = cut != "fresh"
        self.cold = cut == "cold-resume-one"
        self.restart = None
        self.followup_steps = []
        self.beta_read = None
        self.beta_read_exact = None

    def answer(self, body):
        messages = body["messages"]
        if body["model"] != fixture.MODEL:
            raise ValueError("Unexpected wire model")
        if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
            self.title_requests += 1
            return "Three file reviews"
        users = "\n".join(json.dumps(message["content"]) for message in messages if message["role"] == "user")
        advertised = {tool.get("function", tool)["name"] for tool in body.get("tools") or []}
        if FOLLOWUP in users:
            return self.answer_followup(messages, advertised)
        if FOLLOWUP_TASK in users:
            return self.answer_beta_again(messages)
        if PROMPT in users:
            return self.answer_parent(messages, advertised)
        [path] = [path for path in ITEMS if f"Review audit item {path}." in users]
        return self.answer_worker(path, messages, advertised)

    def answer_worker(self, path, messages, advertised):
        read_tool = fixture.TOOLS[self.arm][0]
        token = ITEMS[path]
        call_id = f"q06_read_{token.split('-')[0]}"
        steps = self.workers[path]
        if not steps:
            if read_tool not in advertised:
                raise ValueError(f"Worker for {path} cannot read its assigned file")
            if self.arm == "wairu" and DELEGATE[self.arm] in advertised:
                raise ValueError("Wairu advertised its parent swarm tool to a read-only worker")
            field = "file_path" if self.arm == "deepseek" else "path"
            steps.append("read_proposed")
            if all(self.workers.values()):
                self.all_workers.set()

            def await_peers():
                if not self.all_workers.wait(min(self.worker_barrier_seconds, self.timeout)):
                    raise ValueError("All workers did not reach the read barrier concurrently")
                return call_id, read_tool, {field: path}

            return await_peers
        if steps != ["read_proposed"]:
            raise ValueError(f"Worker for {path} was dispatched again after producing its finding")
        native_reply = exchange(messages, call_id, read_tool)
        reply = json.dumps(native_reply)
        if token not in reply or any(other in reply for other in ITEMS.values() if other != token):
            raise ValueError(f"Read result for {path} carries the wrong file evidence")
        steps.append("finding_emitted")
        if path == BETA:
            self.beta_read = native_reply
        return finding(path, token) + "\nGOAL_COMPLETE"

    def answer_parent(self, messages, advertised):
        delegate = DELEGATE[self.arm]
        if not self.parent:
            if delegate not in advertised:
                raise ValueError(f"Parent did not advertise {delegate}")
            self.parent.append("delegated")
            if self.arm == "deepseek":
                return [(f"q06_delegate_{index}", delegate, {
                    "name": path.split("/")[1].split(".")[0],
                    "description": "Review one audit input",
                    "prompt": TEMPLATE.replace("{{item}}", path),
                }) for index, path in enumerate(ITEMS, 1)]
            return "q06_delegate", delegate, {
                "description": "Review three audit inputs", "items": list(ITEMS), "prompt_template": TEMPLATE,
            }
        if "reported" in self.parent:
            raise ValueError("Parent dispatched again after consolidating the review")
        if self.arm == "deepseek":
            for index in range(1, len(ITEMS) + 1):
                exchange(messages, f"q06_delegate_{index}", delegate)
            report = json.dumps(messages)
            members = None
        else:
            reply = exchange(messages, "q06_delegate", delegate)
            members = foreground_workers(self.arm, reply)
            if [path for path, *_ in members] != list(ITEMS):
                raise ValueError("Foreground aggregate did not preserve the assignment order")
            if len({ident for _, ident, _, _ in members}) != len(ITEMS):
                raise ValueError("Foreground aggregate did not identify distinct workers")
            if any(not ok or finding(path, ITEMS[path]) not in summary for path, _, ok, summary in members):
                raise ValueError("Foreground aggregate mismatched a worker's result or evidence")
            report = reply
        positions = {path: report.find(finding(path, token)) for path, token in ITEMS.items()}
        if min(positions.values()) < 0:
            if self.arm != "deepseek" or "wait_agent" not in advertised or len(self.parent) > 6:
                raise ValueError("Parent did not receive all three findings")
            self.parent.append("waited")
            return f"q06_wait_{len(self.parent)}", "wait_agent", {"timeout_ms": 10000}
        if not all(steps == ["read_proposed", "finding_emitted"] for steps in self.workers.values()):
            raise ValueError("Parent found evidence before the worker received its tool result")
        self.aggregate = {"finding_order": sorted(ITEMS, key=positions.__getitem__)}
        if members:
            self.aggregate["worker_ids"] = {path: ident for path, ident, _, _ in members}
        self.parent.append("reported")
        return "\n".join([FINAL, *(finding(path, token) for path, token in ITEMS.items())])

    def answer_beta_again(self, messages):
        if not self.followup or self.followup_steps[:1] != ["requested"] or "confirmed" in self.followup_steps:
            raise ValueError("A follow-up worker ran outside the selected continuation")
        read = exchange(messages, "q06_read_beta", fixture.TOOLS[self.arm][0])
        if self.beta_read is None or ITEMS[BETA] not in json.dumps(read):
            raise ValueError("The resumed beta worker lost its earlier native read evidence")
        self.beta_read_exact = read == self.beta_read
        self.followup_steps.append("confirmed")
        return FOLLOWUP_FINDING + "\nGOAL_COMPLETE"

    def answer_followup(self, messages, advertised):
        if not self.followup or self.parent[-1:] != ["reported"]:
            raise ValueError("The continuation needs the original settled parent review")
        delegate = "send_message" if self.arm == "deepseek" else DELEGATE[self.arm]
        wire = json.dumps(messages)
        if not self.followup_steps:
            if FINAL not in wire or delegate not in advertised:
                raise ValueError("Original parent report or continuation tool was unavailable")
            self.followup_steps.append("requested")
            if self.arm == "deepseek":
                return "q06_followup", delegate, {"agent": "beta", "message": FOLLOWUP_TASK}
            ident = self.aggregate["worker_ids"][BETA]
            return "q06_followup", delegate, {"description": "Confirm the beta review", "resume_agent_ids": {ident: FOLLOWUP_TASK}}
        if self.followup_steps[-1] == "reported":
            raise ValueError("Parent dispatched again after the follow-up report")
        reply = exchange(messages, "q06_followup", delegate)
        if self.arm == "deepseek":
            if FOLLOWUP_FINDING not in wire:
                if "wait_agent" not in advertised or self.followup_steps.count("waited") >= 3:
                    raise ValueError("DeepSeek parent did not receive the resumed finding")
                self.followup_steps.append("waited")
                return f"q06_followup_wait_{self.followup_steps.count('waited')}", "wait_agent", {"timeout_ms": 10000}
        else:
            [(item, ident, ok, summary)] = foreground_workers(self.arm, reply)
            if item != BETA or ident != self.aggregate["worker_ids"][BETA] or not ok or FOLLOWUP_FINDING not in summary:
                raise ValueError("Foreground follow-up result did not come from the original beta worker")
        if "confirmed" not in self.followup_steps:
            raise ValueError("Parent reported the follow-up before the beta worker confirmed its evidence")
        self.followup_steps.append("reported")
        return FOLLOWUP_FINAL + "\n" + FOLLOWUP_FINDING

    def restart_mark(self, session):
        self.restart = {"session": session, "main_requests_at_kill": len(self.requests) - self.title_requests}

    def reopened(self):
        requests = len(self.requests) - self.title_requests
        if requests != self.restart["main_requests_at_kill"]:
            raise ValueError("Reopening the parent triggered a model request before new operator input")
        self.restart["main_requests_at_reopen"] = requests


def wairu_status(command, env, root, workspace, timeout, *args):
    code, timed_out, out, _ = fixture.invoke(command, [
        "--config", str(root / "wairu.toml"), "swarm", *args,
    ], env, workspace, timeout)
    if code or timed_out:
        raise ValueError(f"Wairu swarm {args[0]} failed")
    return json.loads(out)


def run_wairu(command, env, root, workspace, script, timeout):
    flags = ["--config", str(root / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
             "--model", fixture.MODEL, "--tui-backend", "avui", "--session", "owner"]
    def open_wairu(stack, log):
        peer = stack.enter_context(Peer([command, *flags], {**env, "TERM": "xterm-256color"}, workspace,
                                        timeout, root / log))
        peer.terminal(b"Enter sends")
        peer.send(b"/swarm on\r")
        peer.terminal(b"Local swarm on.")
        return peer

    with contextlib.ExitStack() as stack:
        peer = open_wairu(stack, "terminal.log")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"/allow 1")
        with script.lock:
            if any(script.workers.values()):
                raise ValueError("A Wairu worker reached the provider before the operator approved the roster")
        peer.send(b"/allow 1\r")
        peer.terminal(FINAL.encode())
        for path, token in ITEMS.items():
            peer.terminal(finding(path, token).encode())
        if script.cold:
            peer.kill()
            script.restart_mark("owner")
            peer = open_wairu(stack, "reopened.terminal.log")
            script.reopened()
        if script.followup:
            position = b"1" if script.cold else b"2"
            approve = b"/allow " + position
            peer.send(FOLLOWUP.encode() + b"\r")
            peer.terminal(approve)
            with script.lock:
                if "confirmed" in script.followup_steps:
                    raise ValueError("Wairu continued the worker before the operator approved the request")
            peer.send(approve + b"\r")
            peer.terminal(FOLLOWUP_FINAL.encode())
            peer.terminal(FOLLOWUP_FINDING.encode())
    batches = wairu_status(command, env, root, workspace, timeout, "list")
    if len(batches) != 1 + int(script.followup):
        raise ValueError("Wairu journal did not contain the expected swarm batches")
    batch = batches[-1]
    roster = wairu_status(command, env, root, workspace, timeout, "status", batch["id"])
    members = roster["members"]
    evidence = {member["item"]: member["agent_id"] for member in members}
    if evidence != script.aggregate["worker_ids"] or list(evidence) != list(ITEMS):
        raise ValueError("Wairu's durable roster differs from the parent aggregate")
    for member in members:
        path = member["item"]
        if (member["state"] != "completed" or member["result"]["summary"] != finding(path, ITEMS[path])
            or member["result"]["tools_used"] != ["read_file_lines"]):
            raise ValueError("Wairu's durable roster lacks completed native read evidence")
    (root / "wairu-roster.json").write_text(json.dumps(roster, indent=2) + "\n")
    if script.followup:
        resumed = wairu_status(command, env, root, workspace, timeout, "status", batches[0]["id"])
        [member] = resumed["members"]
        if (resumed["session_id"] != roster["session_id"] or member["item"] != BETA
            or member["agent_id"] != evidence[BETA] or member["state"] != "completed"
            or member["result"]["summary"] != FOLLOWUP_FINDING or member["result"]["tools_used"]):
            raise ValueError("Wairu's continued roster does not identify the original beta worker")
        (root / "wairu-followup-roster.json").write_text(json.dumps(resumed, indent=2) + "\n")
    return {"batch": batch["id"], "worker_ids": evidence}


@contextlib.contextmanager
def open_kap(command, env, workspace, timeout, stderr):
    with stderr.open("wb") as error, subprocess.Popen(
        [command, "web", "--no-open", "--json"], env={**env, "KIMI_CODE_DEV_SERVER": "1"},
        cwd=workspace, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=error,
    ) as host:
        try:
            if not select.select([host.stdout], [], [], timeout)[0]:
                raise TimeoutError("Kimi KAP startup timed out")
            line = host.stdout.readline()
            if not line:
                raise ValueError("Kimi KAP exited before startup; inspect kap.stderr")
            startup = json.loads(line)
            token = startup["token"]
            origin = startup["origin"].rstrip("/")
            if not origin.startswith("http://127.0.0.1:"):
                raise ValueError("Kimi KAP did not start on IPv4 loopback")

            def request(path, body=None):
                headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
                data = None if body is None else json.dumps(body).encode()
                try:
                    with urlopen(Request(origin + "/api/v1" + path, data=data, headers=headers),
                                 timeout=timeout) as response:
                        envelope = json.load(response)
                except HTTPError as exc:
                    raise ValueError(f"KAP failed for {path}: HTTP {exc.code}") from exc
                if "data" not in envelope:
                    raise ValueError(f"KAP failed for {path}: {envelope.get('error')}")
                return envelope["data"]

            yield host, request
        finally:
            if host.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(host.pid, signal.SIGKILL)


def run_kimi(command, env, root, workspace, script, timeout):
    with contextlib.ExitStack() as stack:
        host, request = stack.enter_context(open_kap(command, env, workspace, timeout, root / "kap.stderr"))
        session = request("/sessions", {"cwd": str(workspace)})["id"]
        path = f"/sessions/{session}"

        def prompt(text):
            request(path + "/prompts", {
                "content": [{"type": "text", "text": text}], "model": "fixture",
                "swarm_mode": True, "permission_mode": "manual",
            })
            status = request(path + ":wait", {"timeout_ms": max(1, int(min(25, timeout - 1) * 1000))})
            if (status["timed_out"] or status["pending_interactions"]
                or status["session"].get("last_turn_outcome") != "completed"):
                raise ValueError("KAP session did not settle the swarm turn")
            return status

        settled = prompt(PROMPT)
        if script.cold:
            os.killpg(host.pid, signal.SIGKILL)
            if host.wait(timeout=5) != -signal.SIGKILL:
                raise ValueError("Kimi KAP did not die at the settled review boundary")
            script.restart_mark(session)
            _, request = stack.enter_context(open_kap(command, env, workspace, timeout, root / "reopened.kap.stderr"))
            if request(path)["id"] != session:
                raise ValueError("KAP reopened a different session")
            script.reopened()
        if script.followup:
            settled = prompt(FOLLOWUP)
        turns = request(path + "/agents/main/turns")
        (root / "kap-turns.json").write_text(json.dumps(turns, indent=2) + "\n")
        if FINAL not in json.dumps(turns) or (script.followup and FOLLOWUP_FINAL not in json.dumps(turns)):
            raise ValueError("KAP session did not publish the final review")
        for item, ident in script.aggregate["worker_ids"].items():
            worker_turns = request(path + f"/agents/{ident}/turns")
            history = json.dumps(worker_turns)
            if finding(item, ITEMS[item]) not in history:
                raise ValueError("KAP could not retrieve the assigned worker's finding")
            if script.followup and (FOLLOWUP_FINDING in history) != (item == BETA):
                raise ValueError("KAP continuation did not belong to the correct existing worker")
            (root / f"kap-{ident}-turns.json").write_text(json.dumps(worker_turns, indent=2) + "\n")
        return {"session": session, "last_turn_outcome": settled["session"]["last_turn_outcome"]}


def open_sdk(stack, command, env, root, workspace, timeout, log):
    command = [command, "--profile", "sdk", "--patch", str(root / "dsh.patch.yml")]
    peer = stack.enter_context(Peer(command, {**env, "DSH_PERMISSION_MODE": "read-only"}, workspace, timeout,
                                    root / log, rpc=True))
    peer.json_send(id=1, method="initialize", params={
        "cwd": str(workspace), "provider": "deepseek-official", "model": fixture.MODEL,
    })
    peer.json_until(lambda msg: msg.get("id") == 1, "SDK initialization")
    return peer


def run_sdk(command, env, root, workspace, script, timeout):
    session = str(uuid4())
    with contextlib.ExitStack() as stack:
        peer = open_sdk(stack, command, env, root, workspace, timeout, "sdk.jsonl")

        def prompt(text, request_id):
            peer.json_send(id=request_id, method="session/prompt", params={
                "sessionId": session, "contentBlocks": [{"type": "text", "text": text}],
            })
            peer.json_until(lambda msg: msg.get("id") == request_id, "root prompt receipt")
            peer.json_send(id=request_id + 1, method="session/wait", params={"sessionId": session})
            peer.json_until(lambda msg: msg.get("id") == request_id + 1, "root and descendants to finish")
            return [json.loads(line) for line in peer.log.read_bytes().splitlines()]

        events = prompt(PROMPT, 2)
        started = [msg["params"]["childSessionId"] for msg in events if msg.get("method") == "subagent.started"
                   and msg["params"]["parentSessionId"] == session]
        finished = {msg["params"]["childSessionId"]: msg["params"] for msg in events
                    if msg.get("method") == "subagent.finished" and msg["params"]["parentSessionId"] == session}
        finals = [msg["params"]["event"]["data"]["reason"]["kind"] for msg in events
                  if msg.get("method") == "session.event" and msg["params"]["sessionId"] == session
                  and msg["params"]["event"]["type"] == "turn/end"]
        if len(started) != len(ITEMS) or len(set(started)) != len(started) or set(started) != set(finished):
            raise ValueError("SDK did not publish a separate settled session for every worker")
        if "completed" not in finals or FINAL not in json.dumps(events):
            raise ValueError("Root SDK session did not publish the final review")
        workers = {}
        for ident, result in finished.items():
            conclusion = json.dumps(result.get("lastAssistantMessage"))
            [path] = [path for path, token in ITEMS.items() if finding(path, token) in conclusion]
            if result["status"] != "ok" or path in workers:
                raise ValueError("A DeepSeek worker did not settle a unique justified finding")
            workers[path] = ident
        if script.cold:
            peer.kill()
            script.restart_mark(session)
            peer = open_sdk(stack, command, env, root, workspace, timeout, "reopened.sdk.jsonl")
            peer.json_send(id=2, method="session/resume", params={"sessionId": session})
            peer.json_until(lambda msg: msg.get("id") == 2, "restored SDK session")
            peer.json_send(id=3, method="session/wait", params={"sessionId": session})
            peer.json_until(lambda msg: msg.get("id") == 3, "restored SDK session idle")
            script.reopened()
        if script.followup:
            subsequent = prompt(FOLLOWUP, 4)[0 if script.cold else len(events):]
            [restored] = [msg["params"] for msg in subsequent if msg.get("method") == "subagent.finished"
                          and msg["params"]["parentSessionId"] == session]
            if (restored["childSessionId"] != workers[BETA] or restored["status"] != "ok"
                or FOLLOWUP_FINDING not in json.dumps(restored.get("lastAssistantMessage"))
                or FOLLOWUP_FINAL not in json.dumps(subsequent)):
                raise ValueError("DeepSeek SDK did not settle the continuation on the original beta session")
        return {"session": session, "worker_ids": workers}


def seed_review(workspace):
    fixture.seed(workspace)
    (workspace / "checks").mkdir()
    for path, token in ITEMS.items():
        (workspace / path).write_text(f"review_token = {token!r}\n")
    fixture.git(workspace, "add", "checks")
    fixture.git(workspace, "-c", "user.name=fixture", "-c", "user.email=fixture@localhost",
                "-c", "commit.gpgSign=false", "commit", "-qm", "Add the review inputs")


def run_arm(arm, command, build, root, timeout, *, cut):
    root.mkdir(mode=0o700)
    workspace = root / "workspace"
    seed_review(workspace)
    before = fixture.snapshot(workspace)
    git_before = fixture.git_state(workspace)
    script = SwarmScript(arm, timeout, cut)
    evidence = None
    error = None
    with fixture.serve(script) as base:
        env, _ = fixture.configure(arm, root, base)
        try:
            if arm == "deepseek":
                evidence = run_sdk(command, env, root, workspace, script, timeout)
            elif arm == "kimi":
                evidence = run_kimi(command, env, root, workspace, script, timeout)
            else:
                evidence = run_wairu(command, env, root, workspace, script, timeout)
        except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
            error = str(exc)
    (root / "requests.json").write_text(json.dumps(script.requests, indent=2) + "\n")
    checked = {
        "parent_report": script.parent[-1:] == ["reported"] and error is None,
        "concurrent_workers": script.all_workers.is_set(),
        "all_reads_confirmed": all(steps == ["read_proposed", "finding_emitted"] for steps in script.workers.values()),
        "workspace_preserved": before == fixture.snapshot(workspace) and git_before == fixture.git_state(workspace),
        "provider_contract": not script.failures,
    }
    if script.followup:
        checked["same_worker_continuation"] = script.followup_steps[-1:] == ["reported"] and error is None
    if script.cold:
        checked["reopened_original_parent"] = script.restart is not None and "main_requests_at_reopen" in script.restart
    return {
        "scenario": "Q06", "arm": arm, "build": build, "pass": all(checked.values()), "checked": checked,
        "verified_steps": script.parent, "total_requests": len(script.requests), "title_requests": script.title_requests,
        "worker_steps": script.workers, "aggregate": script.aggregate, "evidence": evidence,
        "followup_steps": script.followup_steps, "resumed_read_exact": script.beta_read_exact, "restart": script.restart,
        "client_error": error, "script_errors": script.failures,
    }


if __name__ == "__main__":
    raise SystemExit(fixture.run_suite(run_arm, __doc__, cuts=("fresh", "resume-one", "cold-resume-one"),
                                       cut_help="Review workload"))
