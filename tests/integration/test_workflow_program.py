"""Exercise the real isolated worker, native approval and independent process recovery."""

import asyncio
import importlib.util
import json
import os
import signal
import sys
from pathlib import Path

import pytest

import wairu
from wairu.sessions.program_sandbox import ProgramFailure, program_runtime, run_program

RITUAL = """\
id: team/program
steps:
  - id: compose
    wairu:
      tool: program.run
      arguments:
        path: scoped
        tools: [files.read_file_lines, files.patch_file]
        max_calls: 3
        inputs: {separator: {input: separator}}
        source: |
          left = tools.read_file_lines(path="first.txt")
          right = tools.read_file_lines(path="second.txt")
          if list(left) != sorted(left):
              raise ValueError("Native results must have canonical key order")
          result = inputs["separator"].join([left["text"], right["text"]])
          change = tools.patch_file(path="report.txt", old_string="Pending", new_string=result)
          return {"combined": result, "revision": change["revision"]}
      exports: [count, result, text]
"""

HARNESS = """\
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def cut(self, command, kind, body, **kwargs):
    if os.getenv("PROGRAM_TEST_CUT") and kind == "step.finished" and body["step"] == "compose:3":
        os.killpg(os.getpid(), signal.SIGKILL)
    return await record(self, command, kind, body, **kwargs)

JournalWriter.record = cut
main()
"""


@pytest.fixture
async def sandbox():
    try:
        return await program_runtime()
    except ProgramFailure as exc:
        if os.getenv("WAIRU_REQUIRE_PROGRAM_SANDBOX") == "1":
            raise
        pytest.skip(str(exc))


def test_program_replays_native_results_and_recovers_the_original_approved_write(tmp_path, monkeypatch, sandbox):
    if os.name != "posix":
        pytest.skip("requires process-group fault injection")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement import invoke

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.workflow_views import workflow_graph
    from wairu.sessions.workflows import Workflows

    workspace = tmp_path / "workspace"
    scoped = workspace / "scoped"
    scoped.mkdir(parents=True)
    first = scoped / "first.txt"
    first.write_text("alpha\n")
    (scoped / "second.txt").write_text("beta\n")
    output = scoped / "report.txt"
    output.write_text("Pending\n")
    grimoire = tmp_path / "grimoire"
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    (grimoire / "rituals" / "program.ritual.yaml").write_text(RITUAL)
    config = tmp_path / "wairu.toml"
    config.write_text(f"[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n")
    inputs = tmp_path / "inputs.json"
    inputs.write_text('{"separator":" + "}')
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + HARNESS)
    harness.chmod(0o700)
    home = tmp_path / "home"
    home.mkdir()
    env = {**os.environ, "HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config"),
           "XDG_DATA_HOME": str(home / ".local/share"), "XDG_STATE_HOME": str(home / ".local/state"),
           "PYTHONPATH": str(Path(wairu.__file__).resolve().parents[1])}

    def cli(*args, status=0, cut=False):
        child = {**env, **({"PROGRAM_TEST_CUT": "1"} if cut else {})}
        code, expired, stdout, stderr = invoke(harness, ["--config", str(config), "workflow", *args], child, workspace, 45)
        assert not expired and code == status, (stdout + stderr).decode(errors="replace")
        return json.loads(stdout) if stdout else None

    def offers():
        run = cli("open", "team/program", "--inputs", str(inputs))["id"]
        pending = cli("run", run)
        assert pending["plan"]["version"] == 12
        assert pending["plan"]["maximum_program_calls"] == 3 and pending["plan"]["program_runtime"] == sandbox
        assert set(pending["steps"]) == {"compose"}
        parent = pending["steps"]["compose"]
        assert parent["state"] == "awaiting_approval" and parent["request"]["runtime"] == sandbox
        cli("decide", run, parent["approval"], "approve")
        report = cli("run", run)
        assert report["steps"]["compose:1"]["outputs"]["text"] == "alpha"
        assert report["steps"]["compose:2"]["outputs"]["text"] == "beta"
        patch = report["steps"]["compose:3"]
        assert patch["state"] == "awaiting_approval" and "+alpha + beta" in patch["request"]["diff"]
        digest = patch["approval"]
        assert cli("approval", run, "compose:3", digest, "--review")["tool"] == "files.patch_file"
        assert output.read_text() == "Pending\n"
        return run, patch

    run, patch = offers()
    if importlib.util.find_spec("avui") is not None:
        from tests.unit.test_avui_app import run_terminal_case

        run_terminal_case(
            [str(harness), "--config", str(config), "workflow", "attach", run],
            {**env, "TERM": "xterm-256color"},
            [(b"Awaiting approval", b"\x1b[C\x1b[B\x1b[Ba"),
             (b"+alpha + beta", b"\x1b"), (b"Awaiting approval", b"\x11")],
            cwd=workspace, dimensions=(28, 95), line_input=False,
        )
    cli("decide", run, patch["approval"], "approve")
    first.write_text("Different evidence\n")
    cli("run", run, cut=True, status=-signal.SIGKILL)
    assert output.read_text() == "alpha + beta\n"
    settled = cli("run", run)
    assert settled["state"] == "completed" and settled["steps"]["compose"]["outputs"]["count"] == 3
    assert settled["steps"]["compose"]["outputs"]["result"]["value"]["combined"] == "alpha + beta"
    assert settled["steps"]["compose:3"]["recovery"] == "post_image_observed"
    assert settled["steps"]["compose:3"]["call_id"] == patch["call_id"]
    assert settled["steps"]["compose:1"]["outputs"]["text"] == "alpha"
    journal = SessionJournal(home / ".local/share/wairu/journal")
    graph = workflow_graph(Workflows(journal, workspace), run, shared=True)
    assert graph["steps"]["compose:3"]["program_step"] == "compose"
    assert graph["steps"]["compose:3"]["program_path"] == "report.txt"
    assert "alpha + beta" not in json.dumps(graph)

    first.write_text("alpha\n")
    output.write_text("Pending\n")
    denied, patch = offers()
    cli("decide", denied, patch["approval"], "deny")
    finished = cli("run", denied, status=1)
    assert finished["steps"]["compose"]["state"] == "failed" and output.read_text() == "Pending\n"


async def test_worker_isolates_host_files_environment_network_and_processes(tmp_path, monkeypatch, sandbox):
    secret = tmp_path / "unmounted"
    secret.write_text("private fixture")
    monkeypatch.setenv("WAIRU_PROGRAM_SECRET_FIXTURE", "private fixture")
    server = await asyncio.start_server(lambda *_: pytest.fail("Isolated process reached the host socket"),
                                        "127.0.0.1", 0)

    async def no_calls(*_):
        pytest.fail("Isolation probe should not call a binding")

    source = """\
import os
import socket
try:
    socket.create_connection(("127.0.0.1", inputs["port"]), timeout=0.5)
except OSError:
    network_closed = True
else:
    network_closed = False
try:
    os.fork()
except OSError:
    fork_blocked = True
else:
    fork_blocked = False
return [os.path.exists(inputs["file"]), "WAIRU_PROGRAM_SECRET_FIXTURE" in os.environ,
        network_closed, fork_blocked, os.getcwd()]
"""
    async with server:
        port = server.sockets[0].getsockname()[1]
        result = await run_program(sandbox, {
            "source": source, "inputs": {"file": str(secret), "port": port}, "tools": [], "timeout_seconds": 5,
        }, no_calls)
    assert result == [False, False, True, True, "/tmp"]

    with pytest.raises(ProgramFailure, match="elapsed"):
        await run_program(sandbox, {
            "source": "import time\ntime.sleep(20)\nreturn 1",
            "inputs": {}, "tools": [], "timeout_seconds": 1,
        }, no_calls)
    with pytest.raises(ProgramFailure, match="frame"):
        await run_program(sandbox, {
            "source": 'return "a" * 200000',
            "inputs": {}, "tools": [], "timeout_seconds": 5,
        }, no_calls)


@pytest.mark.parametrize(
    "source, cap, reason, calls",
    [
        ('return tools.read_file_lines(path="../private.txt")', 1, "literal path", 0),
        ('return tools.read_file_lines(path="alias.txt")', 1, "outside the approved directory", 0),
        ('tools.read_file_lines(path="a.txt")\nreturn tools.read_file_lines(path="a.txt")', 1, "native call limit", 1),
        (
            'import time\ntools.read_file_lines(path="a.txt", max_chars=time.time_ns())\n'
            'return tools.patch_file(path="a.txt", old_string="before", new_string="after")',
            2, "did not reproduce", 2,
        ),
    ],
)
async def test_program_rejects_scope_escape_over_limit_and_divergent_replay(tmp_path, sandbox, source, cap, reason, calls):
    from grimoire.rituals.parser import parse_ritual

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.workflow_plan import compile_workflow
    from wairu.sessions.workflows import Workflows, WorkflowTools

    (tmp_path / "private.txt").write_text("private fixture")
    scoped = tmp_path / "scoped"
    scoped.mkdir()
    (scoped / "a.txt").write_text("before")
    (scoped / "alias.txt").symlink_to(tmp_path / "private.txt")
    host = await WorkflowTools.load(tmp_path, {})
    ritual = parse_ritual({"id": "fixture/program", "steps": [{
        "id": "run", "wairu": {"tool": "program.run", "arguments": {
            "path": "scoped", "source": source, "tools": ["files.read_file_lines", "files.patch_file"],
            "max_calls": cap,
        }},
    }]})
    plan = compile_workflow(ritual, {}, host.tools, layer="fixture", runtime=host.digest, program_runtime=sandbox)
    store = Workflows(SessionJournal(tmp_path / "journal"), tmp_path)
    run = store.open(plan)["id"]
    offer = (await store.run(run, host))["steps"]["run"]
    await store.decide(run, offer["approval"], True)
    outcome = await store.run(run, host)
    if outcome["state"] == "awaiting_approval":
        await store.decide(run, outcome["steps"]["run:2"]["approval"], True)
        outcome = await store.run(run, host)
        assert outcome["steps"]["run:2"]["reason"] == "program_ended"
    record = outcome["steps"]["run"]
    assert record["state"] == "failed" and reason in record["reason"]
    assert len(record.get("program_calls", [])) == calls
    assert (scoped / "a.txt").read_text() == "before"
