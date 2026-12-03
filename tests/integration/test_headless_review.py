"""Review exact headless proposals from another installed CLI process."""

import asyncio
import json
import shlex
import subprocess
import sys
import time
from contextlib import suppress
from functools import partial
from pathlib import Path
from threading import Lock

import pytest

from benchmarks import replacement
from tests.integration.test_openrouter_stream_recovery import MODEL, configure, stream_response
from wairu.host.client import connect_host
from wairu.host.protocol import HostError
from wairu.sessions.journal import SessionJournal, UninitializedJournal


@pytest.mark.parametrize("case", ["paused-shell", "denied-edit", "stale-edit", "denial-restart"])
def test_installed_headless_tool_review_is_bound_to_its_proposal(tmp_path, monkeypatch, case):
    pytest.importorskip("openrouter")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires installed Wairu")
    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", partial(stream_response, fault=None))
    workspace = tmp_path / "checkout"
    replacement.seed(workspace)
    marker, target = workspace / "ran", workspace / "quote.py"
    reason = "Add a depth base case before running the recursive probe." if case == "denial-restart" else None
    (workspace / "verify_review.py").write_text(
        "from pathlib import Path\nwith Path('ran').open('a') as out:\n    out.write('once\\n')\nprint('reviewed shell')\n"
    )
    if case == "paused-shell":
        tool, arguments = "run_command", {"command": f"{shlex.quote(sys.executable)} -B verify_review.py"}
        outcome = "reviewed shell"
    else:
        tool, arguments = replacement.tool_steps("wairu")[1]
        outcome = "operator denied" if case in {"denied-edit", "denial-restart"} else "reviewed file changed"

    class Script:
        def __init__(self):
            self.lock, self.requests, self.failures = Lock(), [], []

        def answer(self, body):
            if len(self.requests) == 1:
                return "exact-review", tool, arguments
            if len(self.requests) == 2:
                if reason:
                    [feedback] = [row for row in body["messages"] if row["role"] == "tool"]
                    assert feedback["tool_call_id"] == "exact-review"
                    assert feedback["content"].count(reason) == 1
                    assert "Revise the proposal or choose another approach." in feedback["content"]
                if outcome.casefold() not in json.dumps(body["messages"]).casefold():
                    raise ValueError("The continuation lacked the actual review outcome")
                return "Review completed."
            raise ValueError("Duplicate provider request")

    script = Script()
    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, "openrouter", "native")
        base = [str(entry), "--config", str(profile)]
        opts = ["--engine", "lite", "--provider", "openrouter", "--model", MODEL, "--output-format", "jsonl"]

        def cli(*args, jsonl=False, error=None):
            result = subprocess.run([*base, *args], cwd=workspace, env=env, capture_output=True, text=True, timeout=25)
            if error:
                assert result.returncode != 0 and error in result.stderr, result.stderr
                return None
            assert result.returncode == 0, result.stderr
            return [json.loads(line) for line in result.stdout.splitlines()] if jsonl else json.loads(result.stdout)

        with subprocess.Popen([*base, *opts, "-p", "Run precisely one reviewed operation.", "--review-tools"],
                              cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as owner:
            try:
                journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
                deadline = time.monotonic() + 20
                while True:
                    with suppress(FileNotFoundError, UninitializedJournal):
                        if streams := journal.streams(str(workspace), "coding"):
                            events = list(journal.replay(str(workspace), "coding", streams[0]["id"]))
                            if events[-1]["kind"] == "approval.requested":
                                break
                    if owner.poll() is not None:
                        pytest.fail(owner.communicate()[1])
                    assert time.monotonic() < deadline
                    time.sleep(.03)
                identifier = streams[0]["id"]
                assert tool in {item["function"]["name"] for item in script.requests[0]["body"]["tools"]}
                review = cli("turn", "approval", identifier)
                request_id, cursor = review["request_id"], review["through_seq"]
                assert review["arguments"] == arguments and review["state"] == "pending"
                assert not marker.exists() and target.read_text() == replacement.ORIGINAL
                watch = cli("turn", "watch", identifier, "--once", "--json", jsonl=True)
                [pending] = [row["pending"][0] for row in watch if row["type"] == "watch.tools"]
                assert pending["request_id"] == request_id and pending["stage"] == "awaiting_approval"
                assert "verify_review.py" not in json.dumps(watch) and len(script.requests) == 1

                if case == "paused-shell":
                    cli("turn", "pause", identifier, "--at", str(cursor))
                    output, error = owner.communicate(timeout=12)
                    assert owner.returncode == 10, error
                    assert json.loads(output.splitlines()[-1])["status"] == "paused"
                    cli("turn", "decide", identifier, request_id, "allow", "--at", str(cursor), error="Stale approval cursor")
                    review = cli("turn", "approval", identifier, request_id)
                    cursor = review["through_seq"]
                elif case in {"stale-edit", "denial-restart"}:
                    owner.kill()
                    owner.communicate(timeout=10)
                if case != "paused-shell":
                    assert replacement.NEW in review["diff"] and review["file"]["before"] != review["file"]["after"]

                choice = "deny" if case in {"denied-edit", "denial-restart"} else "allow"
                decision = ("turn", "decide", identifier, request_id, choice, "--at", str(cursor))
                if reason:
                    cli(*decision, "--reason", "first\nsecond", error="Use one printable line")
                    cli(*decision[:4], "allow", *decision[5:], "--reason", reason,
                        error="A reason can only accompany an operator denial")
                    decision += ("--reason", reason)
                companion_result = None
                if case == "paused-shell":
                    async def decide_from_companion():
                        async with connect_host(workspace, command=[*base, "host"], env=env) as client:
                            offer = await client.call("interaction.read", turn_id=identifier, request_id=request_id)
                            assert offer["state"] == "pending" and offer["arguments"] == arguments
                            fields = {"turn_id": identifier, "request_id": request_id, "approved": True,
                                      "at": offer["through_seq"]}
                            with pytest.raises(HostError, match="differs from the reviewed proposal"):
                                await client.call("interaction.decide", **fields, arguments_sha256="0" * 64)
                            return await client.call("interaction.decide", **fields,
                                                     arguments_sha256=offer["arguments_sha256"])

                    companion_result = asyncio.run(decide_from_companion())
                allowed = cli(*decision)
                if companion_result is not None:
                    assert {key: allowed[key] for key in companion_result} == companion_result
                assert allowed["approved"] is (choice == "allow")
                if case == "stale-edit":
                    edited = replacement.ORIGINAL + "\n# Owner edit after review\n"
                    target.write_text(edited)
                if case == "denied-edit":
                    output, error = owner.communicate(timeout=20)
                    assert owner.returncode == 0, error
                    frames = [json.loads(line) for line in output.splitlines()]
                else:
                    frames = cli(*opts, "--resume-turn", identifier, jsonl=True)
                assert cli(*decision) == allowed
                assert frames[-1]["result"]["response"] == "Review completed."
                if reason:
                    assert allowed["denial_reason"] == reason
                    cli(*decision[:-1], "A second reason", error="already has a different decision")
                    events = list(journal.replay(str(workspace), "coding", identifier))
                    [result] = [row["body"] for row in events if row["kind"] == "tool.result"]
                    assert not result["executed"] and result["pending"] is None
                    assert result["result"]["denial_reason"] == reason
                    assert not any(row["kind"] == "effect.started" for row in events)
                    watch = cli("turn", "watch", identifier, "--once", "--json", jsonl=True)
                    assert reason not in json.dumps(watch)
            finally:
                if owner.poll() is None:
                    owner.kill()
                    owner.communicate(timeout=10)

    assert len(script.requests) == 2 and not script.failures
    if case == "paused-shell":
        assert marker.read_text() == "once\n"
    else:
        assert target.read_text() == (edited if case == "stale-edit" else replacement.ORIGINAL)
