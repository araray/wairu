"""Verify a workflow-owned council through the installed CLI and a native SDK."""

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
id: team/decide
steps:
  - id: inspect
    wairu:
      tool: files.read_file_lines
      arguments: {path: evidence.txt}
      exports: [text]
  - id: vote
    wairu:
      tool: council.review
      arguments:
        question: Is the recorded procedure ready?
        options: [accept, reject]
        evidence: {step: inspect, output: text}
      exports: [council, status, rounds, recommendation, text]
  - id: record
    wairu:
      tool: files.patch_file
      arguments: {path: decision.txt, old_string: Pending, new_string: {step: vote, output: recommendation}}
      when: {value: {step: vote, output: status}, equals: advisory}
"""

CLI = """\
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record
async def interrupt(self, command, kind, body, **kwargs):
    cut = os.getenv("COUNCIL_CUT")
    if (
        (cut == "before_seal" and kind == "round.sealed" and body["round"] == 2)
        or (cut == "after_memo" and kind == "step.finished" and body.get("step") == "vote")
        or (cut == "seat_unknown" and kind == "seat.returned")
    ):
        os.killpg(os.getpid(), signal.SIGKILL)
    await record(self, command, kind, body, **kwargs)

JournalWriter.record = interrupt
main()
"""


@pytest.mark.skipif(os.name != "posix", reason="exercises recovery in new processes")
@pytest.mark.parametrize("pooled", [False, True], ids=["exact", "pool"])
def test_workflow_council_seals_independent_ballots_and_rejects_unknown_resends(
    tmp_path, monkeypatch, pooled
):
    pytest.importorskip("openai")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    class Script:
        def __init__(self):
            self.lock = threading.Lock()
            self.requests = []
            self.failures = []

        def answer(self, body):
            user = next(row["content"] for row in body["messages"] if row["role"] == "user")
            system = next(row["content"] for row in body["messages"] if row["role"] == "system")
            brief = json.loads(user)
            if (
                not body.get("stream")
                or body.get("tools")
                or brief["options"] != ["accept", "reject"]
                or brief["review_evidence"]
                != {
                    "schema": "wairu.workflow.evidence.v1",
                    "text": "Recorded check passed.",
                }
                or "quoted data from the workflow" not in system
            ):
                raise ValueError("The council request did not use the approved tool-free brief")
            if "source_round" in brief:
                if [seat["ballot"]["choice"] for seat in brief["previous_round"]] != [
                    "accept",
                    "reject",
                ]:
                    raise ValueError("The facilitator did not receive the sealed dissent")
                return json.dumps(
                    {
                        "challenges": [
                            {
                                "source": "primary",
                                "target": "second",
                                "field": "verification",
                                "question": "Does this check address the objection?",
                            }
                        ]
                    }
                )
            primary = body["model"] == fixture.MODEL
            if (
                primary
                and "For each viable option, identify an observable acceptance condition."
                not in system
            ):
                raise ValueError("The voting request did not receive the bundled verifier role")
            if not primary and body["model"] != "deepseek-chat":
                raise ValueError("Unexpected voting model")
            if (
                brief.get("previous_round")
                and not primary
                and not brief.get("facilitator_question")
            ):
                raise ValueError("The selected seat did not receive the facilitator's question")
            return json.dumps(
                {
                    "choice": "accept" if primary or "facilitator_question" in brief else "reject",
                    "rationale": "The evidence supports this vote.",
                    "strongest_objection": "Check adjacent procedures.",
                    "verification": "Repeat the recorded check.",
                }
            )

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "evidence.txt").write_text("Recorded check passed.\n")
    decision = workspace / "decision.txt"
    decision.write_text("Pending\n")
    grimoire = tmp_path / "grimoire"
    (grimoire / "rituals").mkdir(parents=True)
    (grimoire / "grimoire.yaml").write_text(
        "name: team\nversion: 1.0.0\nritual_paths: [rituals/]\n"
    )
    (grimoire / "rituals" / "decide.ritual.yaml").write_text(RITUAL)
    harness = tmp_path / "wairu"
    harness.write_text(f"#!{sys.executable}\n" + CLI)
    harness.chmod(0o700)

    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        config = tmp_path / "wairu.toml"
        route = "pool:review" if pooled else f"deepseek/{fixture.MODEL}"
        with config.open("a") as stream:
            if pooled:
                stream.write(
                    '\n[routing.pools.review]\nstrategy="priority"\n'
                    f'targets=["deepseek:{fixture.MODEL}", "deepseek:deepseek-chat"]\n'
                )
            stream.write(
                f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(grimoire))}\n"
                f"\n[wairu.council.presets.release]\nrevision=1\nmax_rounds=2\n"
                f'seats=["primary={route}", "second=deepseek/deepseek-chat"]\n'
                f'facilitator="deepseek/{fixture.MODEL}"\n'
                '[wairu.council.presets.release.roles]\nprimary="wairu/council/roles/verifier"\n'
            )
        original = config.read_text()

        def cli(*args, status=0, cut=None):
            child = {**env, **({"COUNCIL_CUT": cut} if cut else {})}
            code, expired, stdout, stderr = fixture.invoke(
                harness, ["--config", str(config), *args], child, workspace, 45
            )
            assert not expired and code == status, (stdout + stderr).decode(errors="replace")
            return json.loads(stdout) if stdout else None

        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "200")["budget_id"]
        options = ("team/decide", "--council-preset", "release", "--budget", budget)
        plan = cli("workflow", "plan", *options)
        assert plan["version"] == 5
        assert plan["council"]["roster"]["max_model_calls"] == 5

        def approve(*, terminal=False):
            run = cli("workflow", "open", *options, "--expect", plan["sha256"])["id"]
            step = cli("workflow", "run", run)["steps"]["vote"]
            assert step["state"] == "awaiting_approval"
            assert step["request"]["arguments"]["evidence"]["text"] == "Recorded check passed."
            role = step["request"]["council"]["roster"]["voter_roles"]["primary"]
            assert role["id"] == "wairu/council/roles/verifier" and len(role["sha256"]) == 64
            if terminal:
                from tests.unit.test_avui_app import run_terminal_case

                run_terminal_case(
                    [str(harness), "--config", str(config), "workflow", "attach", run],
                    {**env, "TERM": "xterm-256color"},
                    [
                        (b"Awaiting approval", b"\x1b[Ba"),
                        (b"Verifier 1.0.0", b"\t\r"),
                        (b"Approved vote", b"\x11"),
                    ],
                    cwd=workspace,
                    dimensions=(28, 80),
                    line_input=False,
                )
                approval = cli("workflow", "show", run)["steps"]["vote"]
                assert (
                    approval["approval"] == step["approval"] and approval["decision"] == "approved"
                )
            else:
                cli("workflow", "decide", run, step["approval"], "approve")
            return run, step["call_id"]

        run, council = approve(terminal=not pooled and importlib.util.find_spec("avui") is not None)
        drift, _ = approve()
        assert not script.requests
        cli("workflow", "run", run, cut="before_seal", status=-signal.SIGKILL)
        attempts = cli("budget", "show", budget, "--attempts")["attempts"]
        assert len(script.requests) == len(attempts) == 5 and not script.failures
        assert all(
            row["state"] == "settled" and row["owner"].startswith(f"council/{council}/")
            for row in attempts
        )
        partial = cli("council", "show", council)
        assert partial["status"] == "incomplete" and not partial["unconfirmed"]
        cli("council", "resume", council, status=2)
        config.write_text(original.replace(f"{endpoint}/v1", f"{endpoint}/moved/v1"))
        cli("workflow", "run", run, cut="after_memo", status=-signal.SIGKILL)
        finished = cli("workflow", "run", run)
        vote = finished["steps"]["vote"]
        assert vote["state"] == "succeeded" and vote["recovery"] == "sealed_council"
        assert vote["outputs"]["recommendation"] == "accept" and vote["outputs"]["rounds"] == 2
        assert vote["outputs"]["council"] == council
        memo = cli("council", "show", council)
        assert memo["workflow"]["workflow"] == run
        assert memo["rounds"][0]["status"] == "unresolved"
        assert memo["rounds"][0]["votes"] == {"accept": 1, "reject": 1}
        assert memo["votes"] == {"accept": 2, "reject": 0}
        assert all(row["destination_revision"] for row in memo["seats"])
        if pooled:
            assert memo["seats"][0]["pool_spend"]["attempt"] in {row["id"] for row in attempts}
        assert cli("budget", "show", budget, "--attempts")["attempts"] == attempts
        assert len(script.requests) == 5 and decision.read_text() == "Pending\n"
        patch = finished["steps"]["record"]
        assert patch["state"] == "awaiting_approval"
        cli("workflow", "decide", run, patch["approval"], "approve")
        assert cli("workflow", "run", run)["state"] == "completed"
        assert decision.read_text() == "accept\n"

        refused = cli("workflow", "run", drift, status=1)
        assert refused["steps"]["vote"]["reason"] == "council_roster_changed"
        assert len(script.requests) == 5
        config.write_text(original)
        held, council = approve()
        cli("workflow", "run", held, cut="seat_unknown", status=-signal.SIGKILL)
        before = len(script.requests)
        unknown = cli("workflow", "run", held, status=1)
        assert unknown["steps"]["vote"]["reason"] == "council_request_unconfirmed"
        assert unknown["steps"]["record"]["reason"] == "dependency_unsatisfied"
        assert cli("council", "show", council)["unconfirmed"] and len(script.requests) == before
