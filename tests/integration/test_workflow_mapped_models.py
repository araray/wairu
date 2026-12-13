"""Run approved file maps through the native streaming SDK and fresh CLI processes."""

import importlib.util
import json
import os
import signal
import sys
import threading
from pathlib import Path

import pytest

import wairu

RITUAL = """\
id: team/inspect
steps:
  - id: roster
    wairu:
      tool: files.glob
      arguments: {pattern: '*.txt'}
      exports: [files]
  - id: assess
    wairu:
      tool: OPERATION
      for_each: {step: roster, output: files}
      item_budget_nusd: CAP
      arguments: ARGUMENTS
      exports: [text]
      collect: [count, items]
"""

CUT = """\
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def interrupt(self, command, kind, body, **kwargs):
    if os.getenv("CUT") == "finish" and kind == "step.finished" and body["step"] == "assess:1":
        os.killpg(os.getpid(), signal.SIGKILL)
    return await record(self, command, kind, body, **kwargs)

JournalWriter.record = interrupt
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize(
    ("operation", "jobs"),
    [("model.ask", 2), ("council.review", 2), ("model.ask", 1)],
    ids=["parallel-model", "parallel-council", "serial-shared-model"],
)
def test_mapped_model_effects_preserve_exact_item_admissions(tmp_path, monkeypatch, operation, jobs):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.workflow_views import workflow_graph, workflow_timeline
    from wairu.sessions.workflows import Workflows

    council = operation == "council.review"

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            user = next(row["content"] for row in body["messages"] if row["role"] == "user")
            brief = json.loads(user if council else user.partition("\n\n")[0])
            evidence = json.loads(brief["review_evidence"]["text"] if council else brief["evidence"])
            if (
                body.get("tools") or not body.get("stream") or not evidence["revision"].startswith("sha256:")
                or evidence["text"] != f"Evidence for {evidence['path']}."
            ):
                raise ValueError("Expected the approved quoted file evidence and a bounded request")
            if council:
                return json.dumps({
                    "choice": "accept", "rationale": "Evidence accepted.", "strongest_objection": "Limited sample.",
                    "verification": "Recheck the sample.",
                })
            return f"Checked {evidence['path']}."

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name in ("a.txt", "b.txt"):
        (workspace / name).write_text(f"Evidence for {name}.\n")
    grimoire = tmp_path / "grimoire"
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text("name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n")
    ritual = grimoire / "rituals" / "inspect.ritual.yaml"
    arguments = (
        {"question": "Is this file ready?", "options": ["accept", "reject"], "require_recommendation": True}
        if council else {"instruction": "Check the supplied file."}
    )

    def write_ritual(cap):
        ritual.write_text(
            RITUAL.replace("OPERATION", operation).replace("CAP", str(cap))
            .replace("ARGUMENTS", json.dumps({**arguments, "evidence": {"item": True}}))
        )

    cap = 400_000_000
    write_ritual(cap)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CUT)
    harness.chmod(0o700)
    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        with config.open("a") as stream:
            stream.write(
                f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n"
                '\n[wairu.council.presets.release]\nrevision=1\nmax_rounds=1\n'
                f'seats=["primary=deepseek/{fixture.MODEL}", "second=deepseek/deepseek-chat"]\n'
            )

        def cli(*args, status=0, cut=None):
            child = {**env, **({"CUT": cut} if cut else {})}
            code, expired, stdout, stderr = fixture.invoke(
                harness, ["--config", str(config), *args], child, workspace, 45,
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout) if stdout else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]
        enrolled = ("--council-preset", "release") if council else ("--model-route", f"deepseek/{fixture.MODEL}")
        options = ("team/inspect", *enrolled, "--budget", budget, "--jobs", str(jobs))
        if jobs == 1:
            cli("swarm", "capacity", "set", "team", "--limit", "1", "deepseek")

        def open_items(limit):
            run = cli("workflow", "open", *options)["id"]
            graph = cli("workflow", "run", run)
            assert graph["plan"]["version"] == (16 if council else 11)
            first, second = (graph["steps"][sid] for sid in ("assess:1", "assess:2"))
            for row, path in zip((first, second), ("a.txt", "b.txt"), strict=True):
                item = row["request"]["item"]
                assert item == {"path": path, "revision": row["bound_revision"], "max_spend_nusd": limit}
                assert row["state"] == "awaiting_approval"
                assert row["request"].get("require_recommendation", False) is council
            assert first["approval"] != second["approval"] and first["call_id"] != second["call_id"]
            return run, first, second

        run, first, second = open_items(cap)
        assert not script.requests
        cli("workflow", "decide", run, first["approval"], "approve")
        cli("workflow", "run", run, cut="finish", status=-signal.SIGKILL)
        assert len(script.requests) == (2 if council else 1)
        result = cli("workflow", "run", run)["steps"]
        assert result["assess:1"]["recovery"] == ("sealed_council" if council else "saved_completion")
        assert result["assess:2"]["state"] == "awaiting_approval"
        assert len(script.requests) == (2 if council else 1)
        cli("workflow", "decide", run, second["approval"], "approve")
        settled = cli("workflow", "run", run)
        rows = settled["steps"]["assess"]["outputs"]["items"]
        assert [(row["path"], row["call_id"]) for row in rows] == [
            ("a.txt", first["call_id"]), ("b.txt", second["call_id"]),
        ]
        assert len(script.requests) == (4 if council else 2)
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(attempts) == len(script.requests) and {r["state"] for r in attempts} == {"settled"}

        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        if jobs == 1:
            with journal.transaction() as db:
                tickets = db.execute(
                    "SELECT member,state FROM swarm_slots WHERE batch=? ORDER BY seq", (run,),
                ).fetchall()
            assert len({ticket["member"] for ticket in tickets}) == 2
            assert [ticket["state"] for ticket in tickets] == ["completed", "completed"]
        store = Workflows(journal, workspace)
        graph = workflow_graph(store, run, shared=True)
        assert graph["steps"]["assess:1"]["item_budget_nusd"] == cap
        if not council:
            watched = cli("workflow", "watch", run, "--step", "assess", "--once", "--json")["steps"]
            assert "model_activity" not in watched[0]
            children = {row["step"]: row["model_activity"] for row in watched[1:]}
            assert {sid: value["call_id"] for sid, value in children.items()} == {
                "assess:1": first["call_id"], "assess:2": second["call_id"],
            }
            assert len({value["start_sequence"] for value in children.values()}) == 2
            for sid, value in children.items():
                assert graph["steps"][sid]["model_activity"] == value
                assert value["provider"]["routes"][0]["http"]["exchanges"][0]["status_code"] == 200
        if council:
            child = first["call_id"]
            report = workflow_timeline(store, run, "assess:1", child)["report"]
            assert report["workflow"]["step"] == "assess:1"
            assert report["workflow"]["run"] == run
            with pytest.raises(ValueError, match="belong"):
                workflow_timeline(store, run, "assess:2", child)
            cli("council", "resume", child, status=2)
            if importlib.util.find_spec("avui") is not None:
                from tests.unit.test_avui_app import run_terminal_case

                run_terminal_case(
                    [str(harness), "--config", str(config), "workflow", "attach", run],
                    {**env, "TERM": "xterm-256color"},
                    [(b"Completed", b"\x1b[B\x1b[C"), (b"Item spending limit", b"l"),
                     (b"Workflow step assess:1", b"\x1b"), (b"Item spending limit", b"\x11")],
                    cwd=workspace, dimensions=(32, 105), line_input=False,
                )

        write_ritual(1)
        no_funds, denied, stale = open_items(1)
        for offer in (denied, stale):
            cli("workflow", "decide", no_funds, offer["approval"], "approve")
        (workspace / "b.txt").write_text("Changed after approval.\n")
        blocked = cli("workflow", "run", no_funds, status=1)["steps"]
        assert blocked["assess:1"]["state"] == "failed"
        assert blocked["assess:2"]["reason"] == "The mapped evidence revision changed"
        assert cli("budget", "show", budget, "--attempts")["attempts"] == attempts
        assert len(script.requests) == len(attempts) and not script.failures
