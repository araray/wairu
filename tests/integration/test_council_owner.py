"""Kill a council CLI at durable boundaries and recover it from a different process."""

import asyncio
import json
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from wairu.cli.commands import print_cmd
from wairu.cli.main import app
from wairu.sessions.journal import JournalWriter


def install_provider(directory, stop="", *, offline=False):
    """The append-only transport log survives deliberate process death."""

    async def pause():
        (directory / "paused").touch()
        await asyncio.Event().wait()

    class Client:
        async def chat(self, message, *, target):
            raise AssertionError("council must request usage")

        def preview_chat_target(self, target, **kwargs):
            route, instance = target.split("#")
            provider, model = route.split(":")
            return SimpleNamespace(provider=provider, model=model, instance=instance)

        async def chat_with_usage(self, message, *, target, **kwargs):
            brief = json.loads(message)
            route = self.preview_chat_target(target)
            role = "moderator" if "source_round" in brief else route.model
            with (directory / "calls").open("a") as log:
                log.write(json.dumps([role, brief["question"], kwargs["system_message"]]) + "\n")
            if stop == role and "previous_round" in brief:
                await pause()
            reply = (
                {"challenges": []}
                if role == "moderator"
                else {
                    "choice": "A",
                    "rationale": "Good.",
                    "strongest_objection": "Risk.",
                    "verification": "Test.",
                }
            )
            return json.dumps(reply), SimpleNamespace(
                provider=route.provider,
                configured_instance=route.instance,
                model=route.model,
                reported_model=route.model,
                prompt_tokens=3,
                completion_tokens=2,
                total_tokens=5,
            )

        async def close(self):
            pass

    async def create(*args):
        assert not offline, "offline recovery attempted to open a provider"
        return Client()

    return create, pause


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(print_cmd, "_create_llmcore", install_provider(tmp_path)[0])
    return tmp_path


def invoke(args, *, error=None):
    result = CliRunner().invoke(app, args)
    if error:
        assert result.exit_code != 0 and error in result.output, (result.output, result.exception)
        return
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.stdout)


def open_council():
    first = invoke(
        [
            "council",
            "run",
            "--question",
            "Ship?",
            "--option",
            "A",
            "--option",
            "B",
            "--seat",
            "lead=alpha/one",
            "--seat",
            "reviewer=beta/two",
            "--facilitator",
            "beta/mod",
            "--max-rounds",
            "2",
            "--review-between-rounds",
        ]
    )
    command = [
        "council",
        "review",
        first["council_id"],
        "pass",
        "--seal",
        str(first["boundary"]["seal_seq"]),
        "--revision",
        "1",
        "--operation",
        "owner-pass",
    ]
    return first, command


@contextmanager
def stopped_command(directory, command, boundary):
    marker = directory / "paused"
    marker.unlink(missing_ok=True)
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), boundary, *command],
        cwd=directory,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 25
        while not marker.exists():
            if proc.poll() is not None:
                pytest.fail(proc.stdout.read().decode())
            assert time.monotonic() < deadline, boundary
            time.sleep(0.02)
        yield
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        proc.stdout.close()


def sent(directory):
    return [json.loads(line)[0] for line in (directory / "calls").read_text().splitlines()]


def test_killed_request_needs_fresh_owner_consent_for_each_unknown(workspace):
    first, cmd = open_council()
    show = ["council", "show", first["council_id"]]
    with stopped_command(workspace, cmd, "moderator"):
        assert invoke(cmd)["status"] == "running"
        invoke(
            [*cmd[:3], "redirect", *cmd[4:8], "--question", "Wait?", "--reason", "Check"],
            error="no available owner-review boundary",
        )
        assert len(sent(workspace)) == 3
    state = invoke(show)
    assert state["unconfirmed"] == [
        {"role": "facilitator", "seat": None, "started_seq": state["through_seq"], "attempt": 1}
    ]
    from wairu.cli.commands.council import format_memo

    retry = ["--retry-unknown-at", str(state["through_seq"])]
    assert " ".join(retry) in format_memo(state)
    invoke(cmd, error="unconfirmed")
    invoke([*cmd, "--retry-unknown-at", "1"], error="Stale retry cursor")
    with stopped_command(workspace, cmd + retry, "moderator"):
        assert len(sent(workspace)) == 4
    next_state = invoke(show)
    assert next_state["unconfirmed"][0]["attempt"] == 2
    invoke(cmd + retry, error="later dispatch")
    trace_path = workspace / "trace.jsonl"
    final = invoke(
        [
            *cmd,
            "--retry-unknown-at",
            str(next_state["through_seq"]),
            "--trace-file",
            str(trace_path),
        ]
    )
    assert final == invoke(show) == invoke(cmd + retry)
    assert final["rounds"][0] == first["rounds"][0]
    assert final["facilitation"]["attempt"] == 3
    assert sorted(sent(workspace)) == ["moderator"] * 3 + ["one"] * 2 + ["two"] * 2
    from wairu.sessions.journal import default_journal

    actual = list(default_journal().replay(str(workspace), "council", first["council_id"]))
    authorizations = [e for e in actual if e["kind"] == "owner.retry_authorized"]
    assert [e["body"]["requests"] for e in authorizations] == [
        state["unconfirmed"],
        next_state["unconfirmed"],
    ]
    trace = invoke(["trace", "show", str(trace_path)])
    assert trace["counts"]["owner.retry_authorized"] == 1
    assert [r["attempt"] for r in trace["participants"] if r["role"] == "facilitator"] == [3]
    assert "owner-pass" not in trace_path.read_text() and "Ship?" not in trace_path.read_text()


@pytest.mark.parametrize(
    "boundary", ["owner.decided", "facilitator.returned", "votes-complete", "round.sealed"]
)
def test_resume_at_a_durable_boundary_sends_only_outstanding_requests(
    workspace, monkeypatch, boundary
):
    first, cmd = open_council()
    with stopped_command(workspace, cmd, boundary):
        pass
    display = invoke(["council", "show", first["council_id"]])
    assert display["status"] == "incomplete" and display["unconfirmed"] == []
    if boundary in {"votes-complete", "round.sealed"}:
        monkeypatch.setattr(
            print_cmd, "_create_llmcore", install_provider(workspace, offline=True)[0]
        )
    memo = invoke(cmd)
    assert memo["status"] == "advisory" and memo["rounds"][0] == first["rounds"][0]
    assert invoke(cmd) == memo
    assert sorted(sent(workspace)) == ["moderator", "one", "one", "two", "two"]


if __name__ == "__main__":
    boundary, *command = sys.argv[1:]
    create, pause = install_provider(Path.cwd(), boundary)
    print_cmd._create_llmcore = create
    original = JournalWriter.record
    count = 0

    async def record(self, key, kind, body, **kwargs):
        global count
        await original(self, key, kind, body, **kwargs)
        if kind == "seat.returned":
            count += 1
        if kind == boundary or (boundary == "votes-complete" and count == 2):
            await pause()

    JournalWriter.record = record
    result = CliRunner().invoke(app, command)
    print(result.output, result.exception, flush=True)
    sys.exit(result.exit_code)
