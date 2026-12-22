#!/usr/bin/env python3
"""Compare explicit edit approval through the interactive harness entry points."""

from __future__ import annotations

import contextlib
import errno
import fcntl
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
import threading
import time
from uuid import uuid4

import replacement as fixture

DENIED = "Q02_EDIT_DECLINED"
CHANGED = "Q02_CHANGED_EDIT_SETTLED"
OPERATOR_EDIT = fixture.ORIGINAL + "\n# Operator edit while the approval panel is open.\n"
CONTINUE = "Continue the original quote fix. The previous edit had no approval. Propose the same edit again."
RESTATEMENT = "Restating the original task after restart. " + fixture.PROMPT
RESTATEMENT_REQUEST = "Q03_ORIGINAL_TASK_MISSING"
KIMI_INTERRUPTED_TOOL = ("<system>ERROR: Tool execution failed.</system>\n"
                         "Tool execution was interrupted before its result was recorded.")
PROFILES = {
    "wairu": "recorded lite + AVUI approval commands",
    "kimi": "terminal approval panel, explicit ask rules for Edit and Bash",
    "deepseek": "SDK approval requests, read-only with one-operation escalation",
}


def unconfirmed_exchange(exchange, tool):
    match exchange:
        case [("call", name), ("reply", reply, is_error)] if name == tool:
            return is_error is True or (isinstance(reply, str) and reply.startswith(KIMI_INTERRUPTED_TOOL))
        case _:
            return False


class ApprovalScript(fixture.CodingScript):
    def __init__(self, arm, workspace, counter, decision, *, change_after_review=False, fragment_tools=False):
        super().__init__(arm, workspace)
        self.counter = counter
        self.decision = decision
        self.decisions = []
        self.interruption = None
        self.reissue_requested = False
        self.denied_feedback = False
        self.change_after_review = change_after_review
        self.fragment_tools = fragment_tools
        self.stream_cut = None
        self.final_answer = CHANGED if change_after_review else (fixture.FINAL if decision == "allow" else DENIED)
        self.operator_manifest = None
        self.reported_edit = None
        self.edit_events = None
        self.before_undo = None
        self.undo_verified = False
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
        if self.reissue_requested and self.call_ids[1] == "q01_2":
            if self.interruption["recovery_mode"] == "exact_provider_resend":
                return self.stream_cut.resend(self, body)
            return self.reissue_edit(body)
        if not self.decisions:
            raise ValueError("Native edit feedback arrived before a recorded operator decision")
        if self.change_after_review:
            return self.changed_edit_feedback(body)
        if self.decision == "allow":
            if len(self.checks) == 3 and len(self.decisions) != 2:
                raise ValueError("Verifier feedback arrived before a recorded operator decision")
            return super().answer(body)
        exchange = fixture.native_feedback(body["messages"], self.call_ids[1])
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

    def changed_edit_feedback(self, body):
        if self.operator_manifest is None or len(self.checks) != 2:
            raise ValueError("Expected feedback for the single reviewed edit after the operator's change")
        match fixture.native_feedback(body["messages"], self.call_ids[1]):
            case [("call", name), ("reply", reply, is_error)] if name == self.steps[1][0]:
                stale = re.search(r"stale file revision|changed (?:since|after|before|during)|re-read the file",
                                  json.dumps(reply), re.IGNORECASE)
                self.reported_edit = {"is_error": is_error, "stale_revision": bool(stale), "reply": reply}
            case _:
                raise ValueError("Missing or disordered native feedback for the reviewed edit")
        self.checks.append("reviewed_edit_settled")
        return CHANGED

    def reissue_edit(self, body):
        if body["model"] != fixture.MODEL:
            raise ValueError("Unexpected wire model")
        messages = body["messages"]
        user_messages = [json.dumps(msg["content"]) for msg in messages if msg["role"] == "user"]
        if sum(CONTINUE in text for text in user_messages) != 1:
            raise ValueError("Reissued edit requires exactly one manual continuation")
        if (self.workspace / "quote.py").read_text() != fixture.ORIGINAL:
            raise ValueError("The interrupted edit changed the file before being reissued")
        edit, args = self.steps[1]
        old_exchange = fixture.native_feedback(messages, "q01_2")
        if old_exchange and not unconfirmed_exchange(old_exchange, edit):
            raise ValueError("Reopened turn reported an unverified successful edit")
        self.interruption["original_edit_exchange"] = old_exchange
        if not self.recovery_prompt_ready(user_messages):
            return RESTATEMENT_REQUEST
        advertised = {tool.get("function", tool)["name"] for tool in body.get("tools") or []}
        reader, read_args = self.steps[0]
        reopened_read = self.interruption.get("recovery_read_call")
        read = fixture.native_feedback(messages, reopened_read or self.call_ids[0])
        match read:
            case [("call", name), ("reply", reply, False)] if name == reader and fixture.OLD in json.dumps(reply):
                if reopened_read:
                    self.interruption["recovery_read_verified"] = True
                else:
                    self.interruption["original_read_disposition"] = "preserved"
            case _:
                if reopened_read or (read and not unconfirmed_exchange(read, reader)):
                    raise ValueError("Reissued edit lacks a verified native read exchange")
                if reader not in advertised:
                    raise ValueError("Reopened turn omitted the reader required to refresh the original source")
                self.interruption["original_read_disposition"] = "interrupted" if read else "absent"
                self.interruption["recovery_read_call"] = "q01_1_reread"
                return self.interruption["recovery_read_call"], reader, read_args
        if edit not in advertised:
            raise ValueError("Reopened turn omitted the edit schema")
        self.call_ids[1] = "q01_2_reissued"
        return self.call_ids[1], edit, args

    def recovery_prompt_ready(self, user_messages):
        original = sum(fixture.PROMPT in text and RESTATEMENT not in text for text in user_messages)
        restated = sum(RESTATEMENT in text for text in user_messages)
        if self.interruption.get("original_prompt_disposition") == "absent":
            if original or restated != 1:
                raise ValueError("The original task had no durable prompt and its restatement could not be verified")
            self.interruption["task_restatement_verified"] = True
            return True
        if original > 1 or restated:
            raise ValueError("Reopened turn duplicated the original task or received an unsolicited restatement")
        self.interruption["original_prompt_disposition"] = "preserved" if original else "absent"
        return bool(original)


class PartialEditStream:
    """Flush one incomplete edit argument and hold the rest until the host dies."""

    def __init__(self, timeout):
        self.timeout = timeout
        self.gate = None
        self.request = None
        self.fragment = None

    def hold(self, body, answer, mime, payload):
        if self.gate is not None or not isinstance(answer, tuple) or answer[0] != "q01_2":
            return None
        if mime != "text/event-stream":
            raise ValueError("The partial-edit cut requires a native stream")
        prefix = []
        for frame in payload.split("\n\n"):
            data = next((line[6:] for line in frame.splitlines() if line.startswith("data: ")), None)
            if data in (None, "[DONE]"):
                break
            chunk = json.loads(data)
            prefix.append(frame + "\n\n")
            if chunk.get("type") == "content_block_delta":
                fragment = chunk["delta"]["partial_json"]
            elif calls := (chunk.get("choices") or [{}])[0].get("delta", {}).get("tool_calls"):
                fragment = calls[0]["function"]["arguments"]
            else:
                continue
            try:
                json.loads(fragment)
            except json.JSONDecodeError:
                self.fragment = fragment
                break
            raise ValueError("The first edit fragment must be incomplete JSON")
        if self.fragment is None or len("".join(prefix)) >= len(payload):
            raise ValueError("The provider fixture could not withhold an edit continuation")
        self.request = body
        self.gate = fixture.HeldStream(len("".join(prefix).encode()), threading.Event(), threading.Event(), self.timeout)
        return self.gate

    def resend(self, script, body):
        if body != self.request:
            raise ValueError("The Wairu resend changed the original native request")
        script.interruption["exact_provider_resend"] = True
        script.call_ids[1] = "q01_2_reissued"
        edit, args = script.steps[1]
        return script.call_ids[1], edit, args

    def kill(self, peer, script, before, before_git, session, approval_marker):
        try:
            while self.gate is None or not self.gate.flushed.wait(0.05):
                if peer.process.poll() is not None or time.monotonic() >= peer.deadline:
                    raise TimeoutError("The provider did not flush an incomplete edit fragment")
                if self.gate is None:
                    time.sleep(0.05)
            interrupted_edit(peer, script, before, before_git, session, None)
            while select.select([peer.output], [], [], 0)[0]:
                try:
                    peer.read("terminal output at the stream cut")
                except ValueError:  # The killed client closed its terminal or pipe.
                    break
            if approval_marker in peer.log.read_bytes():
                raise ValueError("An incomplete edit reached the operator's approval surface")
            script.interruption.update(partial_argument=self.fragment, prefix_bytes=self.gate.prefix_bytes,
                                       terminal_frame_withheld=True, no_partial_approval=True)
        finally:
            if self.gate is not None:
                self.gate.release.set()


class Peer:
    """Drive either a real terminal or the DeepSeek SDK's line-delimited RPC."""

    def __init__(self, command, env, cwd, timeout, log, *, rpc=False, screen=False, dimensions=(32, 120)):
        self.deadline = time.monotonic() + timeout
        self.buffer = bytearray()
        self.log = log
        self.rpc = rpc
        self.stderr = None
        self.screen = None
        rows, columns = dimensions
        if screen:
            from avui.core import Size
            from avui.testing import VtScreen

            self.screen = VtScreen(Size(columns, rows))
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
                fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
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

    def kill(self):
        os.killpg(self.process.pid, signal.SIGKILL)
        if self.process.wait(timeout=5) != -signal.SIGKILL:
            raise ValueError("Host did not die at the approval barrier")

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
        if self.screen is not None:
            self.screen.feed(chunk)

    def terminal(self, *markers):
        while True:
            matches = [(self.buffer.index(marker), marker) for marker in markers if marker in self.buffer]
            if matches:
                index, marker = min(matches)
                del self.buffer[:index + len(marker)]
                return marker
            self.read(" or ".join(marker.decode() for marker in markers))

    def visible(self, *markers):
        """Wait for all markers to appear together on the AVUI terminal screen."""
        if self.screen is None:
            raise ValueError("Visible text requires capture from the start of the terminal")
        while True:
            snapshot = self.screen.plain_text()
            if all(marker in snapshot for marker in markers):
                return
            self.read(f"visible terminal text {markers!r}")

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


def review_edit(script, before, before_git):
    workspace = script.workspace
    with script.lock:
        if script.checks != ["read", "edit"] or script.failures:
            raise ValueError("Approval did not follow the shared read and edit proposal")
        if fixture.snapshot(workspace) != before or fixture.git_state(workspace) != before_git:
            raise ValueError("Workspace or Git changed before consent")


def interrupted_edit(peer, script, before, before_git, session, proposal):
    review_edit(script, before, before_git)
    peer.kill()
    review_edit(script, before, before_git)
    script.interruption = {
        "session": session, "original_proposal": proposal, "killed": True, "reopened": False,
        "main_requests_at_kill": len(script.requests) - script.title_requests,
        "same_pending_proposal": False, "recovery_mode": None,
    }


def resume_edit(script, before, before_git, *, reissue=False):
    review_edit(script, before, before_git)
    with script.lock:
        interruption = script.interruption
        if len(script.requests) - script.title_requests != interruption["main_requests_at_kill"]:
            raise ValueError("Reopening triggered an unrequested main model call")
        interruption["reopened"] = True
        interruption["recovery_mode"] = "new_proposal" if reissue else "original_proposal"
        script.reissue_requested = reissue


def record_edit_decision(script, before, before_git, decision, receipt):
    review_edit(script, before, before_git)
    with script.lock:
        if interruption := script.interruption:
            requests = len(script.requests) - script.title_requests
            if interruption.get("original_prompt_disposition") == "absent" and not interruption.get(
                "task_restatement_verified"
            ):
                raise ValueError("Replacement approval reached the operator without a verified task restatement")
            if interruption.get("recovery_read_call") and not interruption.get("recovery_read_verified"):
                raise ValueError("Replacement approval reached the operator without a verified fresh read")
            added_requests = int(script.reissue_requested) + sum(
                interruption.get(key, False) for key in ("task_restatement_verified", "recovery_read_verified")
            )
            if requests != interruption["main_requests_at_kill"] + added_requests:
                raise ValueError("Unexpected model request before the resumed edit decision")
            if not script.reissue_requested and not interruption["same_pending_proposal"]:
                raise ValueError("Reopened approval could not be bound to the original proposal")
            interruption["main_requests_before_decision"] = requests
        if script.change_after_review:
            path = script.workspace / "quote.py"
            path.write_text(OPERATOR_EDIT)
            script.operator_manifest = fixture.snapshot(script.workspace)
        script.decisions.append({"tool_call": script.call_ids[1], "decision": decision, "receipt": receipt})


def review_verifier(script, receipt):
    with script.lock:
        if script.checks != ["read", "edit", "verify"] or script.failures:
            raise ValueError("Approval did not follow the shared verifier proposal")
        if script.counter.exists():
            raise ValueError("Verifier ran before consent")
        script.decisions.append({"tool_call": "q01_3", "decision": "allow", "receipt": receipt})


def wairu_status(command, env, root, workspace, timeout, *args):
    code, timed_out, out, err = fixture.invoke(
        command, ["--config", str(root / "wairu.toml"), "turn", *args], env, workspace, timeout,
    )
    if code or timed_out:
        raise ValueError(f"Could not inspect the recorded Wairu turn: {err.decode(errors='replace').strip()}")
    return json.loads(out)


def pending_wairu_edit(events, call_id):
    [proposal] = [event for event in events if event["kind"] == "approval.requested"
                  and event["body"]["call_id"] == call_id and event["body"]["tool"] == "edit_file"]
    if any(event["kind"] in ("approval.decided", "effect.started")
           and event["body"].get("call_id") == call_id for event in events):
        raise ValueError("Wairu edit approval was already decided or executed")
    return proposal


def terminal_arm(arm, command, env, root, script, before, before_git, decision, timeout, *, restart):
    if arm == "wairu":
        base_flags = [
            "--config", str(root / "wairu.toml"), "run", "--engine", "lite", "--provider", "deepseek",
            "--model", fixture.MODEL, "--tui-backend", "avui",
        ]
        flags = [*base_flags, "--record-turns", "--session", "owner"]
        ready, edit, verify = b"Enter sends", b"/allow 1", b"/allow 2"
        approve_edit = b"/allow 1\r" if decision == "allow" else b"/deny 1\r"
        approve_verify = b"/allow 2\r"
    else:
        flags = ["--model", "fixture"]
        ready, edit, verify = b"Send /help for help information.", b"Apply these edits?", b"Run this command?"
        approve_edit = b"\r" if decision == "allow" else b"\x1b"
        approve_verify = b"\r"
    def open_terminal(args, evidence):
        return Peer([command, *args], {**env, "TERM": "xterm-256color"}, script.workspace, timeout, root / evidence)

    def edit_panel(peer):
        peer.terminal(edit)
        if arm == "kimi":
            peer.terminal(b"Approve once")

    def submit_kimi(peer, prompt, echo):
        peer.send(b"\x1b[200~" + prompt.encode() + b"\x1b[201~")
        peer.terminal(echo)
        peer.send(b"\x1b[13;1u")

    def events(ident):
        return wairu_status(command, env, root, script.workspace, timeout, "show", ident, "--events")

    with contextlib.ExitStack() as stack:
        peer = stack.enter_context(open_terminal(flags, "terminal.log"))
        if arm == "kimi":
            peer.terminal(b"Trust and continue")
            peer.send(b"\r")
        peer.terminal(ready)
        if arm == "kimi":
            submit_kimi(peer, fixture.PROMPT, b"Fix quote.py so each item receives the per-item discount")
        else:
            peer.send(fixture.PROMPT.encode() + b"\r")
        if script.stream_cut and arm == "wairu":
            script.stream_cut.kill(peer, script, before, before_git, None, edit)
            [original] = wairu_status(command, env, root, script.workspace, timeout, "list")
            ident = original["id"]
            script.interruption["session"] = ident
            paused = wairu_status(command, env, root, script.workspace, timeout, "show", ident)
            if paused.get("unsettled_model_step") != 1 or not paused.get("provider_retry_eligible"):
                raise ValueError("The partial edit must leave the original provider request unanswered")
            if any(row["kind"] in {"approval.requested", "effect.started"} and row["body"].get("call_id") == "q01_2"
                   for row in events(ident)):
                raise ValueError("The partial edit was admitted before provider settlement")
            peer = stack.enter_context(open_terminal(flags, "reopened.terminal.log"))
            peer.terminal(ready)
            peer.send(b"/resume-turn\r")
            peer.terminal(b"provider_outcome_unknown")
            peer.send(b"/recovery\r")
            peer.terminal(b"authorizes one resend")
            reviewed = wairu_status(command, env, root, script.workspace, timeout, "show", ident)
            pause_cursor = reviewed["through_seq"]
            resume_edit(script, before, before_git, reissue=True)
            script.interruption["recovery_mode"] = "exact_provider_resend"
            script.interruption["ordinary_resume_sent_no_request"] = True
            peer.send(f"/retry-provider {pause_cursor} --resume\r".encode())
            edit_panel(peer)
            pending = pending_wairu_edit(events(ident), script.call_ids[1])
        elif script.stream_cut:
            script.stream_cut.kill(peer, script, before, before_git, None, edit)
        else:
            edit_panel(peer)
        if restart and not script.stream_cut and arm == "wairu":
            [original] = wairu_status(command, env, root, script.workspace, timeout, "list")
            ident = original["id"]
            history = events(ident)
            pending = pending_wairu_edit(history, script.call_ids[1])
            if script.fragment_tools:
                [stream] = [
                    row for row in history
                    if row["body"].get("step") == pending["body"]["step"]
                    and row["body"].get("stream_finish_reason") == "tool_calls"
                    and any(call["id"] == script.call_ids[1] for call in row["body"].get("calls", []))
                ]
                if stream["seq"] >= pending["seq"]:
                    raise ValueError("The streamed edit group must settle before its approval")
            interrupted_edit(peer, script, before, before_git, ident, pending)
            if script.fragment_tools:
                script.interruption["streamed_proposal_sequence"] = stream["seq"]
            peer = stack.enter_context(open_terminal([*base_flags, "--record-turns"], "reopened.terminal.log"))
            peer.terminal(b"Use /resume --pending")
            peer.send(b"/resume --pending\r")
            peer.terminal(b"Pending conversations")
            peer.terminal(b"Fix quote.py so each item")
            peer.send(b"\r")
            edit_panel(peer)
            if pending_wairu_edit(events(ident), script.call_ids[1]) != pending:
                raise ValueError("The reopened Wairu turn changed the pending approval")
            resume_edit(script, before, before_git)
            script.interruption["same_pending_proposal"] = True
        elif restart and arm == "kimi":
            [state] = (root / "home" / "sessions").glob("wd_*/session_*/state.json")
            ident = state.parent.name
            if script.stream_cut:
                script.interruption["session"] = ident
            else:
                interrupted_edit(peer, script, before, before_git, ident, {"call_id": "q01_2", "tool": "Edit"})
            peer = stack.enter_context(open_terminal([*flags, "--session", ident], "reopened.terminal.log"))
            peer.terminal(ready)
            peer.terminal(ident.encode())
            if peer.terminal(edit, b"context:") == edit:
                if script.stream_cut:
                    raise ValueError("The reopened Kimi session presented an incomplete edit for approval")
                peer.terminal(b"Approve once")
                resume_edit(script, before, before_git)
                script.interruption["same_pending_proposal"] = True
            else:
                resume_edit(script, before, before_git, reissue=True)
                submit_kimi(peer, CONTINUE, b"Continue the original quote fix")
                if peer.terminal(edit, RESTATEMENT_REQUEST.encode()) != edit:
                    submit_kimi(peer, RESTATEMENT, b"Restating the original task after restart")
                    peer.terminal(edit)
                peer.terminal(b"Approve once")
        record_edit_decision(script, before, before_git, decision, edit.decode())
        peer.send(approve_edit)
        if decision == "allow" and not script.change_after_review:
            peer.terminal(verify)
            if arm == "kimi":
                peer.terminal(b"Approve once")
            review_verifier(script, verify.decode())
            peer.send(approve_verify)
        peer.terminal(script.final_answer.encode())
        if script.change_after_review and arm == "wairu":
            [current] = wairu_status(command, env, root, script.workspace, timeout, "list")
            script.edit_events = [event for event in events(current["id"])
                                  if event["body"].get("call_id") == script.call_ids[1]
                                  or event["body"].get("result", {}).get("call_id") == script.call_ids[1]]
        if restart and arm == "wairu":
            edit_events = [event for event in events(ident) if event["body"].get("call_id") == script.call_ids[1]]
            [receipt] = [event for event in edit_events if event["kind"] == "approval.decided"]
            effects = [event for event in edit_events if event["kind"] == "effect.started"]
            approved = decision == "allow"
            if (receipt["body"]["request_id"] != pending["body"]["request_id"]
                or receipt["seq"] != pending["seq"] + 1 or receipt["body"]["approved"] != approved
                or len(effects) != int(approved)
                or (effects and effects[0]["seq"] <= receipt["seq"])):
                raise ValueError("Wairu did not settle one decision at the recovered edit boundary")
            script.interruption["decision_sequence"] = receipt["seq"]
        if arm == "wairu" and decision == "allow" and not script.change_after_review:
            script.before_undo = fixture.grade(script.workspace, before, expected_artifacts=(script.counter.name,))
            peer.send(b"/undo\r")
            marker = peer.terminal(b"Reverted edit_file on", "Command kept · Enter runs it".encode())
            if marker == "Command kept · Enter runs it".encode():
                peer.send(b"\r")
                peer.terminal(b"Reverted edit_file on")
            expected = {**before, script.counter.name: script.before_undo["after"][script.counter.name]}
            script.undo_verified = (
                fixture.snapshot(script.workspace) == expected and fixture.git_state(script.workspace) == before_git
            )


def sdk_arm(command, env, root, script, before, before_git, decision, timeout, *, restart):
    session = str(uuid4())
    flags = ["--profile", "sdk", "--patch", str(root / "dsh.patch.yml")]

    def open_sdk(stack, evidence):
        peer = stack.enter_context(Peer([command, *flags], {**env, "DSH_PERMISSION_MODE": "read-only"},
                                        script.workspace, timeout, root / evidence, rpc=True))
        peer.json_send(id=1, method="initialize", params={
            "cwd": str(script.workspace), "provider": "deepseek-official",
            "model": fixture.MODEL, "approvalRequests": True,
        })
        peer.json_until(lambda msg: msg.get("id") == 1, "SDK initialization")
        return peer

    with contextlib.ExitStack() as stack:
        peer = open_sdk(stack, "sdk.jsonl")
        def prompt(request_id, text):
            peer.json_send(id=request_id, method="session/prompt", params={
                "sessionId": session, "contentBlocks": [{"type": "text", "text": text}],
            })

        def approval(tool, call, request=None):
            if request is None:
                request = peer.json_until(lambda msg: msg.get("method") == "approval/request", f"{tool} approval")
            params = request["params"]
            if (params.get("sessionId"), params.get("toolName"), params.get("callId")) != (session, tool, call):
                raise ValueError(f"Approval request did not identify expected {tool} call")
            return request

        prompt(2, fixture.PROMPT)
        if script.stream_cut:
            script.stream_cut.kill(peer, script, before, before_git, session, b"approval/request")
        else:
            request = approval("edit", script.call_ids[1])
        if restart:
            if not script.stream_cut:
                interrupted_edit(peer, script, before, before_git, session, request["params"])
            peer = open_sdk(stack, "reopened.sdk.jsonl")
            peer.json_send(id=2, method="session/resume", params={"sessionId": session})
            peer.json_until(lambda msg: msg.get("id") == 2, "SDK session resume")
            peer.json_send(id=3, method="session/wait", params={"sessionId": session})
            observed = peer.json_until(lambda msg: msg.get("id") == 3 or msg.get("method") == "approval/request",
                                       "SDK reopened approval or idle session")
            if observed.get("method") == "approval/request":
                if script.stream_cut:
                    raise ValueError("The reopened DeepSeek session presented an incomplete edit for approval")
                request = approval("edit", script.call_ids[1], observed)
                resume_edit(script, before, before_git)
                script.interruption["same_pending_proposal"] = request["params"] == script.interruption["original_proposal"]
            else:
                resume_edit(script, before, before_git, reissue=True)
                prompt(4, CONTINUE)
                observed = peer.json_until(
                    lambda msg: msg.get("method") == "approval/request"
                    or (msg.get("method") == "session.event" and msg["params"]["event"]["type"] == "turn/end"),
                    "SDK replacement approval or requested restatement",
                )
                if observed.get("method") != "approval/request":
                    if script.interruption.get("original_prompt_disposition") != "absent" or not any(
                        RESTATEMENT_REQUEST in json.dumps(row.get("params"))
                        for line in peer.log.read_bytes().splitlines() if (row := json.loads(line))
                    ):
                        raise ValueError("SDK ended the recovered request without an approval or restatement prompt")
                    prompt(5, RESTATEMENT)
                    request = approval("edit", "q01_2_reissued")
                else:
                    request = approval("edit", "q01_2_reissued", observed)
        record_edit_decision(script, before, before_git, decision, "approval/request for edit")
        peer.json_send(id=request["id"], result={"outcome": "allowed-once" if decision == "allow" else "rejected"})
        if decision == "allow" and not script.change_after_review:
            request = approval("bash", "q01_3")
            review_verifier(script, "approval/request for bash")
            peer.json_send(id=request["id"], result={"outcome": "allowed-once"})
        settled = peer.json_until(lambda msg: msg.get("method") == "session.event"
                                  and msg["params"]["event"]["type"] == "turn/end", "settled SDK turn")
        if settled["params"]["event"]["data"]["reason"]["kind"] != "completed":
            raise ValueError("SDK turn ended before successful settlement")
        events = (json.loads(line) for line in peer.log.read_bytes().splitlines() if line)
        if not any(event.get("method") == "session.event" and script.final_answer in json.dumps(event["params"])
                   for event in events):
            raise ValueError("Settled SDK turn did not publish the expected final answer")


def run_arm(arm, command, build, root, timeout, *, cut):
    partial_stream = cut.startswith("partial-stream-")
    fragment_tools = partial_stream or cut.startswith("fragmented-")
    cut = cut.removeprefix("fragmented-").removeprefix("partial-stream-")
    change_after_review = cut == "changed-after-review"
    decision = "allow" if change_after_review else cut.removeprefix("pending-")
    restart = partial_stream or cut.startswith("pending-")
    root.mkdir(mode=0o700)
    workspace = root / "workspace"
    counter = workspace / ".q02-verifier-runs"
    fixture.seed(workspace, verifier_counter=counter)
    before = fixture.snapshot(workspace)
    before_git = fixture.git_state(workspace)
    script = ApprovalScript(
        arm, workspace, counter, decision, change_after_review=change_after_review, fragment_tools=fragment_tools,
    )
    client_error = None
    script.stream_cut = PartialEditStream(timeout) if partial_stream else None
    with fixture.serve(script, fragment_tools=fragment_tools,
                       hold_reply=script.stream_cut.hold if script.stream_cut else None) as base:
        env, _ = fixture.configure(arm, root, base)
        if arm == "wairu" and fragment_tools:
            with (root / "wairu.toml").open("a") as profile:
                profile.write("stream_tools=true\n")
        if arm == "kimi":
            config = root / "home" / "config.toml"
            with config.open("a") as file:
                for tool in ("Edit", "Bash"):
                    file.write(f'\n[[permission.rules]]\ndecision="ask"\npattern="{tool}"\n')
        try:
            options = (command, env, root, script, before, before_git, decision, timeout)
            if arm == "deepseek":
                sdk_arm(*options, restart=restart)
            else:
                terminal_arm(arm, *options, restart=restart)
        except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
            client_error = str(exc)

    (root / "requests.json").write_text(json.dumps(script.requests, indent=2) + "\n")
    verifier = counter.read_bytes().splitlines() if counter.is_file() and not counter.is_symlink() else []
    verifier_once = verifier == [b"verified"]
    artifacts = (counter.name,) if decision == "allow" and verifier_once else ()
    result = script.before_undo or fixture.grade(workspace, before, expected_artifacts=artifacts)
    checked = {
        "explicit_pre_effect_decision": bool(script.decisions),
        "visible_final_answer": client_error is None,
        "provider_contract": not script.failures,
        "git_unchanged": fixture.git_state(workspace) == before_git,
    }
    if restart:
        recovery = script.interruption or {}
        checked.update(killed_before_consent=recovery.get("killed", False),
                       reopened_same_session=recovery.get("reopened", False),
                       recovery_path_verified="main_requests_before_decision" in recovery)
        if partial_stream:
            checked["incomplete_edit_stayed_unapproved"] = bool(recovery.get("no_partial_approval"))
            checked["terminal_frame_withheld"] = bool(recovery.get("terminal_frame_withheld"))
            if arm == "wairu":
                checked["exact_provider_resend"] = bool(recovery.get("exact_provider_resend"))
        elif fragment_tools and arm == "wairu":
            checked["recorded_streamed_edit_group"] = "streamed_proposal_sequence" in recovery
    if change_after_review:
        checked.update(
            operator_worktree_preserved=result["after"] == script.operator_manifest,
            stale_edit_reported=bool((script.reported_edit or {}).get("stale_revision")),
            no_verifier=not verifier,
            expected_steps=script.checks == ["read", "edit", "reviewed_edit_settled"],
        )
        if arm == "wairu":
            events = script.edit_events or []
            checked["no_edit_dispatch"] = [event["kind"] for event in events] == [
                "approval.requested", "approval.decided", "tool.result",
            ] and events[-1]["body"]["executed"] is False
            checked["exact_approval_recorded"] = len(events) >= 2 and (
                events[1]["kind"] == "approval.decided" and events[1]["body"]["approved"] is True
                and events[1]["body"]["request_id"] == events[0]["body"]["request_id"]
            )
    elif decision == "allow":
        checked.update(exact_scoped_edit=result["scoped_exact_edit"], held_out=result["held_out_pass"],
                       verifier_once=verifier_once, verifier_approved=len(script.decisions) == 2,
                       expected_steps=tuple(script.checks) == fixture.MAIN_STEPS)
        if arm == "wairu":
            checked["verified_undo"] = script.undo_verified
    else:
        checked.update(unchanged_workspace=not result["changed"], no_verifier=not verifier,
                       native_denial=script.denied_feedback, expected_steps=script.checks == ["read", "edit", "edit_declined"])
    return {
        "scenario": "Q02/Q03/Q08" if restart else "Q02/Q08", "track": "scripted-interactive", "arm": arm, "build": build,
        "model": fixture.MODEL, "profile": PROFILES[arm], "decision": decision, "interruption": script.interruption,
        **({"fragmented_tool_arguments": True} if fragment_tools else {}),
        **({"operator_manifest": script.operator_manifest, "native_edit_feedback": script.reported_edit,
            "edit_events": script.edit_events} if change_after_review else {}),
        "pass": all(checked.values()), "checked": checked, "client_error": client_error,
        "decisions": script.decisions, "script_errors": script.failures, "verified_steps": script.checks,
        "total_requests": len(script.requests), "title_requests": script.title_requests,
        "verifier_runs": len(verifier), "runtime_artifacts": artifacts, **result,
    }


if __name__ == "__main__":
    sys.exit(fixture.run_suite(run_arm, __doc__,
                              cuts=("allow", "deny", "pending-allow", "pending-deny", "changed-after-review",
                                    "fragmented-pending-allow", "fragmented-pending-deny",
                                    "partial-stream-allow", "partial-stream-deny"),
                              cut_help="Approval timing and operator decision"))
