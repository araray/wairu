#!/usr/bin/env python3
"""Compare explicit edit approval through the interactive harness entry points."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import time
from uuid import uuid4

import replacement as fixture


DENIED = "Q02_EDIT_DECLINED"
PROFILES = {
    "wairu": "recorded lite + AVUI approval commands",
    "kimi": "terminal approval panel, explicit ask rules for Edit and Bash",
    "deepseek": "SDK approval requests, read-only with one-operation escalation",
}


class ApprovalScript(fixture.CodingScript):
    def __init__(self, arm, workspace, counter, decision):
        super().__init__(arm, workspace)
        self.counter = counter
        self.decision = decision
        self.decisions = []
        self.denied_feedback = False
        self.steps[2][1]["command"] = "python3 -B verify.py"
        if arm == "deepseek":
            for _, args in self.steps[1:]:
                args.update(
                    sandbox_permissions="workspace-write",
                    justification="Allow this exact operation for the quote fixture.",
                )

    def answer(self, body):
        title = fixture.TITLE in json.dumps(body["messages"]) and not body.get("tools")
        if title or len(self.checks) < 2:
            return super().answer(body)
        if not self.decisions:
            raise ValueError("Native edit feedback arrived before a recorded operator decision")
        if self.decision == "allow":
            if len(self.checks) == 3 and len(self.decisions) != 2:
                raise ValueError("Verifier feedback arrived before a recorded operator decision")
            return super().answer(body)
        exchange = fixture.native_feedback(body["messages"], "q01_2")
        match exchange:
            case [("call", name), ("reply", reply, is_error)] if name == self.steps[1][0]:
                self.denied_feedback = is_error or bool(re.search(
                    r"denied|reject(?:ed|ion)?|declin(?:ed|e)|not approved",
                    json.dumps(reply), re.IGNORECASE,
                ))
            case _:
                raise ValueError("Missing or disordered native edit refusal exchange")
        if not self.denied_feedback or len(self.checks) != 2:
            raise ValueError("Expected exactly one native edit refusal")
        self.checks.append("edit_declined")
        return DENIED


class Peer:
    """Drive either a real terminal or the DeepSeek SDK's line-delimited RPC."""

    def __init__(self, command, env, cwd, timeout, log, *, rpc=False):
        self.deadline = time.monotonic() + timeout
        self.buffer = bytearray()
        self.log = log
        self.rpc = rpc
        self.stderr = None
        if rpc:
            self.stderr = log.with_suffix(".stderr").open("wb")
            try:
                self.process = subprocess.Popen(
                    command, env=env, cwd=cwd, start_new_session=True,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
                )
            except BaseException:
                self.stderr.close()
                raise
            self.output = self.process.stdout.fileno()
            self.input = self.process.stdin.fileno()
        else:
            master, slave = pty.openpty()
            self.output = self.input = master
            try:
                fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 120, 0, 0))
                # Acquire the controlling terminal before exec, in the child.
                # Kimi opens /dev/tty during startup, and the process needs its own group.
                self.process = subprocess.Popen([
                    sys.executable, "-I", "-c",
                    "import os, sys; os.login_tty(0); os.execv(sys.argv[1], sys.argv[1:])",
                    *command,
                ], env=env, cwd=cwd, stdin=slave, stdout=slave, stderr=slave)
            except BaseException:
                os.close(master)
                raise
            finally:
                os.close(slave)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            if self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    self.process.terminate()
                try:
                    self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=5)
        finally:
            if self.rpc:
                self.process.stdin.close()
                self.process.stdout.close()
                self.stderr.close()
            else:
                os.close(self.output)

    def send(self, data):
        os.write(self.input, data)

    def read(self, description):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0 or not select.select([self.output], [], [], remaining)[0]:
            raise TimeoutError(f"Timed out waiting for {description}")
        try:
            chunk = os.read(self.output, 32768)
        except OSError as exc:
            if exc.errno != errno.EIO or self.rpc:
                raise
            chunk = b""
        if not chunk:
            raise ValueError(f"Client closed while waiting for {description}")
        with self.log.open("ab") as evidence:
            evidence.write(chunk)
        self.buffer.extend(chunk)

    def terminal(self, marker):
        while marker not in self.buffer:
            self.read(marker.decode())
        del self.buffer[:self.buffer.index(marker) + len(marker)]

    def json_send(self, **message):
        self.send((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode())

    def json_until(self, accept, description):
        while True:
            newline = self.buffer.find(b"\n")
            if newline < 0:
                self.read(description)
                continue
            data = self.buffer[:newline]
            del self.buffer[:newline + 1]
            message = json.loads(data)
            if "error" in message:
                raise ValueError(f"SDK error while waiting for {description}: {message['error']}")
            if accept(message):
                return message


def review_edit(script, before, before_git, decision, receipt):
    workspace = script.workspace
    with script.lock:
        if script.checks != ["read", "edit"] or script.failures:
            raise ValueError("Approval did not follow the shared read and edit proposal")
        if fixture.snapshot(workspace) != before or fixture.git_state(workspace) != before_git:
            raise ValueError("Workspace or Git changed before consent")
        script.decisions.append({"tool_call": "q01_2", "decision": decision, "receipt": receipt})


def review_verifier(script, receipt):
    with script.lock:
        if script.checks != ["read", "edit", "verify"] or script.failures:
            raise ValueError("Approval did not follow the shared verifier proposal")
        if script.counter.exists():
            raise ValueError("Verifier ran before consent")
        script.decisions.append({"tool_call": "q01_3", "decision": "allow", "receipt": receipt})


def terminal_arm(arm, command, env, root, script, before, before_git, decision, timeout):
    if arm == "wairu":
        flags = [
            "--config", str(root / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
            "--model", fixture.MODEL, "--tui-backend", "avui", "--record-turns", "--session", "owner",
        ]
        ready, edit, verify = b"Enter sends", b"/allow 1", b"/allow 2"
        approve_edit = b"/allow 1\r" if decision == "allow" else b"/deny 1\r"
        approve_verify = b"/allow 2\r"
    else:
        flags = ["--model", "fixture"]
        ready, edit, verify = b"Send /help for help information.", b"Apply these edits?", b"Run this command?"
        approve_edit = b"\r" if decision == "allow" else b"\x1b"
        approve_verify = b"\r"
    with Peer([command, *flags], {**env, "TERM": "xterm-256color"}, script.workspace,
              timeout, root / "terminal.log") as peer:
        if arm == "kimi":
            peer.terminal(b"Trust and continue")
            peer.send(b"\r")
        peer.terminal(ready)
        if arm == "kimi":
            peer.send(b"\x1b[200~" + fixture.PROMPT.encode() + b"\x1b[201~")
            peer.terminal(b"Fix quote.py so each item receives the per-item discount")
            peer.send(b"\x1b[13;1u")
        else:
            peer.send(fixture.PROMPT.encode() + b"\r")
        peer.terminal(edit)
        if arm == "kimi":
            peer.terminal(b"Approve once")
        review_edit(script, before, before_git, decision, edit.decode())
        peer.send(approve_edit)
        if decision == "allow":
            peer.terminal(verify)
            if arm == "kimi":
                peer.terminal(b"Approve once")
            review_verifier(script, verify.decode())
            peer.send(approve_verify)
        peer.terminal((fixture.FINAL if decision == "allow" else DENIED).encode())


def sdk_arm(command, env, root, script, before, before_git, decision, timeout):
    session = str(uuid4())
    flags = ["--profile", "sdk", "--patch", str(root / "dsh.patch.yml")]
    with Peer([command, *flags], {**env, "DSH_PERMISSION_MODE": "read-only"}, script.workspace,
              timeout, root / "sdk.jsonl", rpc=True) as peer:
        peer.json_send(id=1, method="initialize", params={
            "cwd": str(script.workspace), "provider": "deepseek-official",
            "model": fixture.MODEL, "approvalRequests": True,
        })
        peer.json_until(lambda msg: msg.get("id") == 1, "SDK initialization")
        peer.json_send(id=2, method="session/prompt", params={
            "sessionId": session, "contentBlocks": [{"type": "text", "text": fixture.PROMPT}],
        })

        def approval(tool, call):
            request = peer.json_until(lambda msg: msg.get("method") == "approval/request", f"{tool} approval")
            params = request["params"]
            if (params.get("sessionId"), params.get("toolName"), params.get("callId")) != (session, tool, call):
                raise ValueError(f"Approval request did not identify expected {tool} call")
            return request["id"]

        request = approval("edit", "q01_2")
        review_edit(script, before, before_git, decision, "approval/request for edit")
        peer.json_send(id=request, result={"outcome": "allowed-once" if decision == "allow" else "rejected"})
        if decision == "allow":
            request = approval("bash", "q01_3")
            review_verifier(script, "approval/request for bash")
            peer.json_send(id=request, result={"outcome": "allowed-once"})
        final = fixture.FINAL if decision == "allow" else DENIED
        settled = peer.json_until(lambda msg: msg.get("method") == "session.event"
                                  and msg["params"]["event"]["type"] == "turn/end", "settled SDK turn")
        if settled["params"]["event"]["data"]["reason"]["kind"] != "completed":
            raise ValueError("SDK turn ended before successful settlement")
        events = (json.loads(line) for line in peer.log.read_bytes().splitlines() if line)
        if not any(event.get("method") == "session.event" and final in json.dumps(event["params"])
                   for event in events):
            raise ValueError("Settled SDK turn did not publish the expected final answer")


def wairu_undo_receipt(workspace):
    receipt = workspace / ".wairu" / "undo" / "1-edit_file"
    paths = [receipt.parent.parent, receipt.parent, receipt, receipt / "meta.json", receipt / "pre_image"]
    if any(path.is_symlink() for path in paths):
        return ()
    expected_hash = hashlib.sha256(fixture.EXPECTED.encode()).hexdigest()
    try:
        if (receipt / "pre_image").read_bytes() != fixture.ORIGINAL.encode():
            return ()
        if json.loads((receipt / "meta.json").read_text()) != {
            "path": str(workspace / "quote.py"), "tool": "edit_file", "existed": True,
            "expected_post": f"sha256:{expected_hash}",
        }:
            return ()
    except (OSError, ValueError):
        return ()
    return tuple(path.relative_to(workspace).as_posix() for path in paths)


def run_arm(arm, command, build, root, timeout, *, cut):
    root.mkdir(mode=0o700)
    workspace = root / "workspace"
    counter = workspace / ".q02-verifier-runs"
    fixture.seed(workspace, verifier_counter=counter)
    before = fixture.snapshot(workspace)
    before_git = fixture.git_state(workspace)
    script = ApprovalScript(arm, workspace, counter, cut)
    client_error = None
    with fixture.serve(script) as base:
        env, _ = fixture.configure(arm, root, base)
        if arm == "kimi":
            config = root / "home" / "config.toml"
            with config.open("a") as file:
                for tool in ("Edit", "Bash"):
                    file.write(f'\n[[permission.rules]]\ndecision="ask"\npattern="{tool}"\n')
        try:
            if arm == "deepseek":
                sdk_arm(command, env, root, script, before, before_git, cut, timeout)
            else:
                terminal_arm(arm, command, env, root, script, before, before_git, cut, timeout)
        except (KeyError, OSError, ValueError) as exc:
            client_error = str(exc)

    (root / "requests.json").write_text(json.dumps(script.requests, indent=2) + "\n")
    undo = wairu_undo_receipt(workspace) if arm == "wairu" and cut == "allow" else ()
    verifier = counter.read_bytes().splitlines() if counter.is_file() and not counter.is_symlink() else []
    verifier_once = verifier == [b"verified"]
    artifacts = (*undo, counter.name) if cut == "allow" and verifier_once else undo
    result = fixture.grade(workspace, before, expected_artifacts=artifacts)
    checked = {
        "explicit_pre_effect_decision": bool(script.decisions),
        "visible_final_answer": client_error is None,
        "provider_contract": not script.failures,
        "git_unchanged": fixture.git_state(workspace) == before_git,
    }
    if cut == "allow":
        checked.update(exact_scoped_edit=result["scoped_exact_edit"], held_out=result["held_out_pass"],
                       verifier_once=verifier_once, verifier_approved=len(script.decisions) == 2,
                       expected_steps=tuple(script.checks) == fixture.MAIN_STEPS)
        if arm == "wairu":
            checked["verified_undo_receipt"] = bool(undo)
    else:
        checked.update(unchanged_workspace=not result["changed"], no_verifier=not verifier,
                       native_denial=script.denied_feedback, expected_steps=script.checks == ["read", "edit", "edit_declined"])
    return {
        "scenario": "Q02/Q08", "track": "scripted-interactive", "arm": arm, "build": build,
        "model": fixture.MODEL, "profile": PROFILES[arm], "decision": cut,
        "pass": all(checked.values()), "checked": checked, "client_error": client_error,
        "decisions": script.decisions, "script_errors": script.failures, "verified_steps": script.checks,
        "total_requests": len(script.requests), "title_requests": script.title_requests,
        "verifier_runs": len(verifier), "runtime_artifacts": artifacts, **result,
    }


if __name__ == "__main__":
    sys.exit(fixture.run_suite(run_arm, __doc__, cuts=("allow", "deny"), cut_help="Operator's edit decision"))
