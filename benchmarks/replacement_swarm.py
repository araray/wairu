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
    def __init__(self, arm, timeout):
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

    def answer(self, body):
        messages = body["messages"]
        if body["model"] != fixture.MODEL:
            raise ValueError("Unexpected wire model")
        if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
            self.title_requests += 1
            return "Three file reviews"
        users = "\n".join(json.dumps(message["content"]) for message in messages if message["role"] == "user")
        advertised = {tool.get("function", tool)["name"] for tool in body.get("tools") or []}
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
                if not self.all_workers.wait(min(12, self.timeout)):
                    raise ValueError("All workers did not reach the read barrier concurrently")
                return call_id, read_tool, {field: path}

            return await_peers
        if steps != ["read_proposed"]:
            raise ValueError(f"Worker for {path} was dispatched again after producing its finding")
        reply = json.dumps(exchange(messages, call_id, read_tool))
        if token not in reply or any(other in reply for other in ITEMS.values() if other != token):
            raise ValueError(f"Read result for {path} carries the wrong file evidence")
        steps.append("finding_emitted")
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
    with Peer([command, *flags], {**env, "TERM": "xterm-256color"}, workspace,
              timeout, root / "terminal.log") as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"/swarm on\r")
        peer.terminal(b"Local swarm on.")
        peer.send(PROMPT.encode() + b"\r")
        peer.terminal(b"/allow 1")
        with script.lock:
            if any(script.workers.values()):
                raise ValueError("A Wairu worker reached the provider before the operator approved the roster")
        peer.send(b"/allow 1\r")
        peer.terminal(FINAL.encode())
        for path, token in ITEMS.items():
            peer.terminal(finding(path, token).encode())
    [batch] = wairu_status(command, env, root, workspace, timeout, "list")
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
    return {"batch": batch["id"], "worker_ids": evidence}


def run_kimi(command, env, root, workspace, script, timeout):
    with (root / "kap.stderr").open("wb") as error, subprocess.Popen(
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

            session = request("/sessions", {"cwd": str(workspace)})["id"]
            path = f"/sessions/{session}"
            request(path + "/prompts", {
                "content": [{"type": "text", "text": PROMPT}], "model": "fixture",
                "swarm_mode": True, "permission_mode": "manual",
            })
            settled = request(path + ":wait", {"timeout_ms": int(min(25, timeout - 1) * 1000)})
            if settled["timed_out"] or settled["pending_interactions"] or settled["session"].get("last_turn_outcome") != "completed":
                raise ValueError("KAP session did not settle the swarm turn")
            turns = request(path + "/agents/main/turns")
            (root / "kap-turns.json").write_text(json.dumps(turns, indent=2) + "\n")
            if FINAL not in json.dumps(turns):
                raise ValueError("KAP session did not publish the final review")
            for item, ident in script.aggregate["worker_ids"].items():
                worker_turns = request(path + f"/agents/{ident}/turns")
                if finding(item, ITEMS[item]) not in json.dumps(worker_turns):
                    raise ValueError("KAP could not retrieve the assigned worker's finding")
                (root / f"kap-{ident}-turns.json").write_text(json.dumps(worker_turns, indent=2) + "\n")
            return {"session": session, "last_turn_outcome": settled["session"]["last_turn_outcome"]}
        finally:
            if host.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(host.pid, signal.SIGKILL)


def run_sdk(command, env, root, workspace, timeout):
    session = str(uuid4())
    command = [command, "--profile", "sdk", "--patch", str(root / "dsh.patch.yml")]
    with Peer(command, {**env, "DSH_PERMISSION_MODE": "read-only"}, workspace, timeout,
              root / "sdk.jsonl", rpc=True) as peer:
        peer.json_send(id=1, method="initialize", params={
            "cwd": str(workspace), "provider": "deepseek-official", "model": fixture.MODEL,
        })
        peer.json_until(lambda msg: msg.get("id") == 1, "SDK initialization")
        peer.json_send(id=2, method="session/prompt", params={
            "sessionId": session, "contentBlocks": [{"type": "text", "text": PROMPT}],
        })
        peer.json_until(lambda msg: msg.get("id") == 2, "root prompt receipt")
        peer.json_send(id=3, method="session/wait", params={"sessionId": session})
        peer.json_until(lambda msg: msg.get("id") == 3, "root and descendants to finish")
        events = [json.loads(line) for line in peer.log.read_bytes().splitlines()]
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
        return {"session": session, "worker_ids": workers}


def run_arm(arm, command, build, root, timeout):
    root.mkdir(mode=0o700)
    workspace = root / "workspace"
    fixture.seed(workspace)
    (workspace / "checks").mkdir()
    for path, token in ITEMS.items():
        (workspace / path).write_text(f"review_token = {token!r}\n")
    fixture.git(workspace, "add", "checks")
    fixture.git(workspace, "-c", "user.name=fixture", "-c", "user.email=fixture@localhost",
                "-c", "commit.gpgSign=false", "commit", "-qm", "Add the review inputs")
    before = fixture.snapshot(workspace)
    git_before = fixture.git_state(workspace)
    script = SwarmScript(arm, timeout)
    evidence = None
    error = None
    with fixture.serve(script) as base:
        env, _ = fixture.configure(arm, root, base)
        try:
            if arm == "deepseek":
                evidence = run_sdk(command, env, root, workspace, timeout)
            elif arm == "kimi":
                evidence = run_kimi(command, env, root, workspace, script, timeout)
            else:
                evidence = run_wairu(command, env, root, workspace, script, timeout)
        except (KeyError, OSError, ValueError) as exc:
            error = str(exc)
    (root / "requests.json").write_text(json.dumps(script.requests, indent=2) + "\n")
    checked = {
        "parent_report": script.parent[-1:] == ["reported"] and error is None,
        "concurrent_workers": script.all_workers.is_set(),
        "all_reads_confirmed": all(steps == ["read_proposed", "finding_emitted"] for steps in script.workers.values()),
        "workspace_preserved": before == fixture.snapshot(workspace) and git_before == fixture.git_state(workspace),
        "provider_contract": not script.failures,
    }
    return {
        "scenario": "Q06", "arm": arm, "build": build, "pass": all(checked.values()), "checked": checked,
        "verified_steps": script.parent, "total_requests": len(script.requests), "title_requests": script.title_requests,
        "worker_steps": script.workers, "aggregate": script.aggregate, "evidence": evidence,
        "client_error": error, "script_errors": script.failures,
    }


if __name__ == "__main__":
    raise SystemExit(fixture.run_suite(run_arm, __doc__))
