"""Check credential recovery through the installed coordination commands."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from threading import Event

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.journal import SessionJournal
from wairu.sessions.swarm_receipts import read_swarm


@pytest.mark.parametrize("surface", ["swarm", "swarm-secondary", "council", "council-secondary", "headless"])
def test_missing_named_route_has_a_safe_startup_diagnostic(tmp_path, surface):
    workspace = tmp_path / "work"
    workspace.mkdir()
    fixture_value = "fixture-unrelated-provider-value"
    route = f"review:{replacement.MODEL}"

    with replacement.serve(script := Script()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        path = Path(flags[1])
        with path.open("a") as config:
            config.write('\n[providers.review]\ntype="deepseek"\napi_key_env_var="FIXTURE_REVIEW_KEY"\n'
                         f'base_url="{endpoint}/v1"\ndefault_model="{replacement.MODEL}"\n'
                         '\n[providers.unrelated]\ntype="deepseek"\n'
                         f'base_url="{endpoint}/v1"\napi_key="{fixture_value}"\n')
        args = {
            "swarm": ("swarm", "run", "--task", "Review the fixture", "--model", route),
            "swarm-secondary": ("swarm", "run", "--task", "Review the fixture", "--task", "Review the evidence",
                                "--model", f"deepseek:{replacement.MODEL}", "--model", route),
            "council": ("council", "run", "--question", "How should the fixture be reviewed?",
                        "--option", "A", "--option", "B", "--seat", f"lead={route}",
                        "--seat", f"reviewer=deepseek:{replacement.MODEL}", "--record"),
            "council-secondary": ("council", "run", "--question", "How should the fixture be reviewed?",
                                  "--option", "A", "--option", "B", "--seat", f"lead=deepseek:{replacement.MODEL}",
                                  "--seat", f"reviewer={route}", "--record", "--order", "fixed"),
            "headless": ("-p", "Review the fixture", "--model", route, "--output-format", "json", "--record-turn"),
        }[surface]
        entry = Path(sys.executable).with_name("wairu")
        code, expired, out, err = replacement.invoke(entry, [*flags[:2], *args], env, workspace, 40)
        assert not expired and not script.requests and not script.failures

    text = " ".join((out + err).decode().split())
    assert fixture_value not in text and "Traceback" not in text
    assert "API key required for review" in text
    assert "FIXTURE_REVIEW_KEY" in text and "wairu auth add review" in text
    if surface == "headless":
        assert code == 3
        report = json.loads(out)
        assert report["state"] == "provider_credentials_required"
        assert report["credential_required"] == {"provider": "review", "environment_variable": "FIXTURE_REVIEW_KEY"}
    else:
        assert code == 2
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
    if journal.path.exists():
        assert not journal.streams(str(workspace), "coding" if surface == "headless" else surface.split("-")[0])


def test_saved_swarm_retry_remains_untouched_until_its_key_is_restored(tmp_path):
    workspace = tmp_path / "work"
    workspace.mkdir()

    class Reviews(Script):
        second_calls = 0

        def answer(self, body):
            assignment = next(row["content"] for row in body["messages"] if row["role"] == "user")
            if "Review the second fixture" in assignment:
                self.second_calls += 1
                if self.second_calls == 1:
                    return "This needs owner attention. NEEDS_ESCALATION"
            return "Review done. GOAL_COMPLETE"

    with replacement.serve(script := Reviews()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        with Path(flags[1]).open("a") as config:
            config.write('\n[providers.review]\ntype="deepseek"\napi_key_env_var="FIXTURE_REVIEW_KEY"\n'
                         f'base_url="{endpoint}/v1"\ndefault_model="{replacement.MODEL}"\n')
        entry = Path(sys.executable).with_name("wairu")

        def run(*args, with_key=True):
            child_env = {**env, **({"FIXTURE_REVIEW_KEY": replacement.KEY} if with_key else {})}
            code, expired, out, err = replacement.invoke(entry, [*flags[:2], "swarm", *args], child_env, workspace, 40)
            assert not expired and not script.failures
            return code, out, err

        code, out, err = run("run", "--task", "Review the first fixture", "--task", "Review the second fixture",
                             "--model", f"deepseek:{replacement.MODEL}", "--model", f"review:{replacement.MODEL}")
        assert code == 0, err
        initial = json.loads(out)
        assert [row["state"] for row in initial["members"]] == ["completed", "failed"]
        batch = initial["batch_id"]
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        before = list(journal.replay(str(workspace), "swarm", batch))
        resume = ("resume", batch, "--generation", "1", "--at", str(initial["through_seq"]), "--member", "2", "--restart")
        code, out, err = run(*resume, with_key=False)
        text = " ".join(err.decode().split())
        assert code == 2 and not out and "API key required for review" in text and "FIXTURE_REVIEW_KEY" in text
        assert list(journal.replay(str(workspace), "swarm", batch)) == before and len(script.requests) == 2

        code, out, err = run(*resume)
        assert code == 0, err
        final = read_swarm(journal, str(workspace), batch)
        assert final == json.loads(out) and final["state"] == "completed" and final["generation"] == 2
        assert final["members"][0] == initial["members"][0]
        assert len(script.requests) == 3 and script.second_calls == 2


@pytest.mark.parametrize("owner_review", [False, True], ids=["single-round", "owner-review"])
def test_council_selective_retry_works_with_an_unconfirmed_provider_key_missing(tmp_path, owner_review):
    workspace = tmp_path / "work"
    workspace.mkdir()
    lead_model = "deepseek-lead"
    both_dispatched = Event()
    release_originals = Event()

    def withhold_reply():
        release_originals.wait(30)

    class Votes(Script):
        def answer(self, body):
            if len(self.requests) <= 2:
                if len(self.requests) == 2:
                    both_dispatched.set()
                return withhold_reply
            return json.dumps({"choice": "A", "rationale": "Reviewed the fixture.",
                               "strongest_objection": "Check the edge case.", "verification": "Run the fixture."})

    with replacement.serve(script := Votes()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        with Path(flags[1]).open("a") as config:
            config.write('\n[providers.lead]\ntype="deepseek"\napi_key_env_var="FIXTURE_LEAD_KEY"\n'
                         f'base_url="{endpoint}/lead/v1"\ndefault_model="{lead_model}"\n')
        full_env = {**env, "FIXTURE_LEAD_KEY": replacement.KEY}
        entry = Path(sys.executable).with_name("wairu")
        command = [*flags[:2], "council"]
        opening = [*command, "run", "--question", "Which option?", "--option", "A", "--option", "B",
                   "--seat", f"lead=lead:{lead_model}", "--seat", f"peer=deepseek:{replacement.MODEL}",
                   "--record", "--prompt-ballots"]
        if owner_review:
            opening.extend(("--max-rounds", "2", "--review-between-rounds"))
        with subprocess.Popen([entry, *opening], cwd=workspace, env=full_env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                assert both_dispatched.wait(25), "Both initial requests must reach the provider before the cut"
            finally:
                if process.poll() is None:
                    process.kill()
                release_originals.set()
                _, err = process.communicate(timeout=10)
            assert process.returncode == -signal.SIGKILL, err

        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [council] = journal.streams(str(workspace), "council")
        identifier = council["id"]
        code, expired, out, err = replacement.invoke(entry, [*command, "show", identifier], env, workspace, 40)
        assert code == 0 and not expired, err
        state = json.loads(out)
        assert "unconfirmed" in state, "A recorded Council must expose resumable starts after a process cut"
        pending = {row["seat"]: row for row in state["unconfirmed"]}
        assert set(pending) == {"lead", "peer"}
        resume = [*command, "resume", identifier]
        code, expired, out, err = replacement.invoke(
            entry, [*resume, "--retry-unknown-at", str(state["through_seq"]),
                    "--retry-request", str(pending["peer"]["started_seq"])], env, workspace, 40,
        )
        assert code == 1 and not expired and out, err
        partial = json.loads(out)
        assert partial["status"] == "incomplete" and partial["unconfirmed"] == [pending["lead"]]
        assert partial["events"][:len(state["events"])] == state["events"]
        assert len(script.requests) == 3
        original, retry = [request for request in script.requests if request["body"]["model"] == replacement.MODEL]
        assert original == retry

        code, expired, out, err = replacement.invoke(
            entry, [*resume, "--retry-unknown-at", str(partial["through_seq"])], full_env, workspace, 40,
        )
        assert code == 0 and not expired and not script.failures, err
        memo = json.loads(out)
        assert memo["status"] == ("awaiting_owner" if owner_review else "advisory")
        assert memo["recommendation"] == "A" and memo["votes"] == {"A": 2, "B": 0}
        assert [(row["seat"], row["attempt"]) for row in memo["seats"]] == [("lead", 2), ("peer", 2)]
        assert len(script.requests) == 4 and script.requests[-1]["body"]["model"] == lead_model


@pytest.mark.parametrize("boundary", [
    "final-round", "owner-review", "automatic-followup", "automatic-settled", "automatic-stable", "facilitator",
    "automatic-moved-route", "automatic-moved-route-pending-peer",
])
def test_council_resume_uses_saved_ballot_when_its_provider_is_unavailable(tmp_path, boundary):
    workspace = tmp_path / "work"
    workspace.mkdir()
    lead_model = "deepseek-lead"
    moved_route = boundary in {"automatic-moved-route", "automatic-moved-route-pending-peer"}
    host = """
import os
import signal
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

original = JournalWriter.record

async def cut(self, command, kind, body, **kwargs):
    sequence = await original(self, command, kind, body, **kwargs)
    expected = int(os.environ['FIXTURE_COUNCIL_CUT_ROUND'])
    seat = os.environ.get('FIXTURE_COUNCIL_CUT_SEAT', 'lead')
    if (kind == 'facilitator.returned' and expected == 0
            or kind == 'seat.returned' and body['record']['seat'] == seat and body['round'] == expected):
        os.kill(os.getpid(), signal.SIGKILL)
    return sequence

JournalWriter.record = cut
main()
"""

    class Votes(Script):
        def answer(self, body):
            if boundary == "facilitator" and body["model"] == lead_model:
                return json.dumps({"challenges": []})
            return json.dumps({"choice": "A", "rationale": "Reviewed the fixture.",
                               "strongest_objection": "Check the edge case.", "verification": "Run the fixture."})

    with replacement.serve(script := Votes()) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        if pythonpath := os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = pythonpath
        profile = Path(flags[1])
        if boundary == "automatic-followup":
            profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"',
                                                          'api_key_env_var="FIXTURE_PEER_KEY"'))
            env["FIXTURE_PEER_KEY"] = replacement.KEY
        with profile.open("a") as config:
            config.write('\n[providers.saved]\ntype="deepseek"\napi_key_env_var="FIXTURE_LEAD_KEY"\n'
                         f'base_url="{endpoint}/lead/v1"\ndefault_model="{lead_model}"\n')
        observed_round = {"facilitator": 0, "final-round": 2, "automatic-stable": 2}.get(boundary, 1)
        rounds = "3" if boundary == "automatic-stable" else "2"
        active_env = {**env, "FIXTURE_LEAD_KEY": replacement.KEY, "FIXTURE_COUNCIL_CUT_ROUND": str(observed_round)}
        if boundary in {"automatic-settled", "automatic-moved-route"}:
            active_env["FIXTURE_COUNCIL_CUT_SEAT"] = "peer"
        lead = "deepseek:deepseek-critic" if boundary == "facilitator" else f"saved:{lead_model}"
        opening = [*flags[:2], "council", "run", "--question", "Which option?", "--option", "A", "--option", "B",
                   "--seat", f"lead={lead}", "--seat", f"peer=deepseek:{replacement.MODEL}",
                   "--order", "fixed", "--max-rounds", rounds, "--record"]
        if boundary == "owner-review":
            opening.append("--review-between-rounds")
        if boundary == "facilitator":
            opening.extend(("--facilitator", f"saved:{lead_model}"))
        if boundary == "automatic-stable":
            opening.extend(("--stop-after-stable-rounds", "2"))
        entry = Path(sys.executable).with_name("wairu")
        if moved_route:
            code, expired, out, err = replacement.invoke(entry, [*opening, "--preview-roster"], active_env, workspace, 40)
            assert code == 0 and not expired and not script.requests, (err, script.failures)
            opening.extend(("--expect-roster", json.loads(out)["roster_preview"]["sha256"]))
        code, expired, _, err = replacement.invoke(sys.executable, ["-B", "-c", host, *opening], active_env, workspace, 45)
        assert code == -signal.SIGKILL and not expired and not script.failures, (err, script.failures)
        count = len(script.requests)
        assert count == {"facilitator": 3, "automatic-settled": 2, "automatic-moved-route": 2}.get(
            boundary, 2 * observed_round - 1,
        )
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [council] = journal.streams(str(workspace), "council")
        identifier = council["id"]
        before = list(journal.replay(str(workspace), "council", identifier))
        original = before[-1]
        if boundary == "facilitator":
            assert original["kind"] == "facilitator.returned" and original["body"]["status"] == "published"
        else:
            assert original["kind"] == "seat.returned" and original["body"]["record"]["status"] == "voted"

        resume = [*flags[:2], "council", "resume", identifier]
        if moved_route:
            original_profile = profile.read_text()
            later_moved = original_profile.replace("/lead/v1", "/moved/v1")
            route_env = {**env, "FIXTURE_LEAD_KEY": replacement.KEY}
            pending_first_round = [replacement.MODEL] if boundary == "automatic-moved-route-pending-peer" else []
            if pending_first_round:
                profile.write_text(later_moved.replace(f"{endpoint}/v1", f"{endpoint}/pending-moved/v1"))
                code, expired, out, err = replacement.invoke(entry, resume, route_env, workspace, 40)
                assert code == 2 and not expired and not out, err
                assert b"Configured council routes changed" in b" ".join(err.split())
                assert list(journal.replay(str(workspace), "council", identifier)) == before and len(script.requests) == count
            profile.write_text(later_moved)
            first_seal = None
            for launcher in (entry, entry.with_name("wairu-next")):
                code, expired, out, err = replacement.invoke(launcher, resume, route_env, workspace, 40)
                assert code == 2 and not expired and not out, err
                assert b"Configured council routes changed" in b" ".join(err.split())
                after = list(journal.replay(str(workspace), "council", identifier))
                assert after[:len(before)] == before and after[-1]["kind"] == "round.sealed"
                assert after[-1]["body"]["round"] == 1 and after[-1]["body"]["decision"]["votes"] == {"A": 2, "B": 0}
                assert [request["body"]["model"] for request in script.requests[count:]] == pending_first_round
                new_starts = [event["body"]["seat"] for event in after[len(before):] if event["kind"] == "seat.started"]
                assert new_starts == (["peer"] if pending_first_round else [])
                if first_seal is None:
                    first_seal = after
                else:
                    assert first_seal == after
            profile.write_text(original_profile)
            code, expired, out, err = replacement.invoke(entry, resume, route_env, workspace, 40)
            assert code == 0 and not expired and not script.failures, (err, script.failures)
            memo = json.loads(out)
            assert memo["rounds"][0] == after[-1]["body"]["decision"] and len(memo["rounds"]) == 2
            assert [request["body"]["model"] for request in script.requests[count:]] == [
                *pending_first_round, lead_model, replacement.MODEL,
            ]
            return
        if boundary == "automatic-followup":
            blocked = {key: value for key, value in env.items() if key != "FIXTURE_PEER_KEY"}
            code, expired, out, err = replacement.invoke(entry, resume, blocked, workspace, 40)
            assert code == 2 and not expired and not out and b"API key required for deepseek" in err
            assert list(journal.replay(str(workspace), "council", identifier)) == before
            assert len(script.requests) == count
        code, expired, out, err = replacement.invoke(entry, resume, env, workspace, 40)
        assert not expired and not script.failures, (err, script.failures)
        if boundary in {"automatic-followup", "automatic-settled"}:
            detail = " ".join(err.decode().split())
            assert code == 2 and not out and "API key required for saved" in detail
            assert "sealed round 1" in detail and "resuming round 2" in detail
            after = list(journal.replay(str(workspace), "council", identifier))
            assert after[:len(before)] == before and after[-1]["kind"] == "round.sealed"
            assert after[-1]["body"]["decision"]["votes"] == {"A": 2, "B": 0}
            pending_first_round = [replacement.MODEL] if boundary == "automatic-followup" else []
            assert [request["body"]["model"] for request in script.requests[count:]] == pending_first_round

            code, expired, out, err = replacement.invoke(entry, resume, env, workspace, 40)
            assert code == 2 and not expired and not out and b"API key required for saved" in err
            assert list(journal.replay(str(workspace), "council", identifier)) == after
            assert len(script.requests) == count + len(pending_first_round)

            restored = {**env, "FIXTURE_LEAD_KEY": replacement.KEY}
            code, expired, out, err = replacement.invoke(entry, resume, restored, workspace, 40)
            assert code == 0 and not expired and not script.failures, (err, script.failures)
            report = json.loads(out)
            assert len(report["rounds"]) == 2 and report["rounds"][0] == after[-1]["body"]["decision"]
            assert [request["body"]["model"] for request in script.requests[count:]] == [
                *pending_first_round, lead_model, replacement.MODEL,
            ]
            return
        assert code == 0, err
        memo = json.loads(out)
        assert memo["status"] == ("awaiting_owner" if boundary == "owner-review" else "advisory")
        assert memo["votes"] == {"A": 2, "B": 0}
        if boundary == "automatic-stable":
            assert memo["stop_reason"] == "stable_round_evidence" and len(memo["rounds"]) == 2
        after = list(journal.replay(str(workspace), "council", identifier))
        assert after[:len(before)] == before
        new_events = after[len(before):]
        new_seats = [event["body"]["seat"] for event in new_events if event["kind"] == "seat.started"]
        if boundary == "facilitator":
            assert [request["body"]["model"] for request in script.requests[count:]] == ["deepseek-critic", replacement.MODEL]
            assert new_seats == ["lead", "peer"]
            assert not any(event["kind"].startswith("facilitator.") for event in new_events)
        else:
            assert memo["seats"][0] == original["body"]["record"]
            assert [request["body"]["model"] for request in script.requests[count:]] == [replacement.MODEL]
            assert new_seats == ["peer"]
