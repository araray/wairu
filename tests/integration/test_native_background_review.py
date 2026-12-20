"""Exercise approval and independent reviewer execution in the installed terminal."""

import json
import re
import sys
import threading
import time
from pathlib import Path

import pytest

from benchmarks import replacement
from tests.integration.test_repl_route_picker import Script
from wairu.sessions.council_archive_proposals import saved_archive_proposal
from wairu.sessions.journal import SessionJournal
from wairu.sessions.process_jobs import ACTIVE_JOB_STATES, SWARM_REVIEW_TOOLS, ProcessJobs
from wairu.sessions.spending import BudgetLedger, format_usd
from wairu.sessions.swarm_job_results import read_job_swarm_result
from wairu.sessions.swarm_submissions import operator_manifest
from wairu.sessions.swarm_usage import read_conversation_swarm_usage, read_swarm_usage
from wairu.sessions.trace import inspect_trace
from wairu.sessions.trace_links import inspect_effect_link

_REFUSE_NOTICE_ONCE = """
from llmcore.exceptions import RequiredFeedbackOverflow
from wairu.cli.main import main
from wairu.sessions.tool_dispatch import ToolDispatcher

original = ToolDispatcher._chat
refused = False

async def chat(self, message, system_prompt, **options):
    global refused
    if not refused and 'Wairu observed these background reviewer completions' in (options.get('request_guidance') or ''):
        refused = True
        overflow = RequiredFeedbackOverflow('deepseek-flash', 5000, 4900, 4800, 200)
        overflow.request_not_sent = True
        raise overflow
    return await original(self, message, system_prompt, **options)

ToolDispatcher._chat = chat
main()
"""

_SESSION_KEY_AFTER_APPROVAL = """
from wairu import credentials
from wairu.cli.main import main
from wairu.repl.session import REPLSession

original = REPLSession._repl_approve_tool

async def approve(self, *args, **kwargs):
    approved = await original(self, *args, **kwargs)
    if approved:
        settings = credentials._provider_settings(self)["deepseek"]
        assert not settings.get("api_key")
        binding = credentials._binding("deepseek", "deepseek", settings)
        self._session_provider_keys.put(binding, "fixture-review-session-key")
    return approved

REPLSession._repl_approve_tool = approve
main()
"""


@pytest.mark.parametrize("decision", ["allow", "allow-budget", "allow-overflow", "deny", "change-profile", "credential-late"])
def test_avui_native_review_proposal_is_approved_and_runs_independently(tmp_path, monkeypatch, decision):
    pytest.importorskip("avui")
    default_profile = decision == "allow"
    entry = Path(sys.executable).with_name("wairu-next" if default_profile else "wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    parent_prompt = "Ask for independent review of two files while I keep working."
    finding = "Reviewer one checked the fixture."
    settled_parent = "The parent received the first review."
    next_prompt = "Is the other review available now?"
    next_response = "The other review is ready."
    council_prompt = "Consult the Council about the archived source."
    council_response = "The Council reviewed the archived source."
    briefs = []
    slow_finding = "Reviewer two checked the fixture.\n" + "review context " * 160 + "FINAL-SLOW-CHECK."
    notice = "Wairu observed these background reviewer completions."
    own_source = "The parent examined this file while the other reviewer worked."
    slow_source = "The worker must preserve pending reservations when reconnecting."
    held, release, parent_seen_job = threading.Event(), threading.Event(), threading.Event()
    launches = []
    allowed = decision in {"allow", "allow-budget", "allow-overflow"}
    specialist = "reviews/archive" if decision == "allow" else None

    class ReviewScript(Script):
        def answer(self, body):
            messages = body["messages"]
            request = messages[-1]["content"]
            names = {row["function"]["name"] for row in body.get("tools", ())}
            if decision == "allow" and request == council_prompt:
                assert "agent_council" in names
                return "consult-archive", "agent_council", {
                    "question": "What must reconnecting preserve?", "deliverables": ["Constraint"],
                }
            if feedback := replacement.native_feedback(messages, "consult-archive"):
                assert len(feedback) == 2 and json.loads(feedback[1][1])["source_coverage"]["ranges"]
                return council_response
            if isinstance(request, str) and request.startswith("{") and "finding_reply_format" in request:
                passages = json.loads(request)["source_passages"]
                briefs.append(passages)
                citation = {"entry_id": passages[0]["entry_id"], "line": 1} if passages else None
                assert (slow_source in request) == bool(citation)
                return json.dumps({"findings": {"Constraint": {
                    "finding": "Preserve pending reservations." if citation else "No source was granted.",
                    "uncertainty": "The current file may differ.", "objection": "Check the worker receipt.",
                    "verification": "Verify the numbered archive.", "brief_quote": "", "source_citation": citation,
                }}})
            if isinstance(request, str) and request.endswith(next_prompt):
                [launch] = launches
                assert f"Job {launch['job_id']}, member 2, generation 1: completed" in request
                assert "member 1, generation 1" not in request
                assert "read_swarm_result" in names and "Use read_swarm_result" in request
                assert "FINAL-SLOW-CHECK." not in request
                reader = next(row["function"] for row in body["tools"] if row["function"]["name"] == "read_swarm_result")
                assert {"read_bytes", "source_cursor"} <= reader["parameters"]["properties"].keys()
                assert slow_source not in json.dumps(messages)
                return "slow-page-one", "read_swarm_result", {
                    "job_id": launch["job_id"], "member": 2, "generation": 1, "read_bytes": 4096,
                    "source_cursor": "start",
                }
            if len(second := replacement.native_feedback(messages, "slow-page-two")) == 2:
                page = json.loads(second[1][1])
                first = json.loads(replacement.native_feedback(messages, "slow-page-one")[1][1])
                assert page["receipt"] == first["receipt"] and page["next_page"] is None
                assert first["text"] + page["text"] == slow_finding
                assert "historical_sources" not in page
                assert page["council_archive_proposal"]["seats"] == ["reader"]
                return next_response
            if len(first := replacement.native_feedback(messages, "slow-page-one")) == 2:
                page = json.loads(first[1][1])
                assert page["state"] == "completed" and "FINAL-SLOW-CHECK." not in page["text"]
                assert page["next_page"] == 2
                sources = page["historical_sources"]
                [quote] = sources["quotes"]
                assert sources["next_cursor"] is None
                assert f"> 1|{slow_source}" in quote and "Source \"slow.txt\"" in quote and "Read ID " in quote
                read_id = re.search(r"Read ID ([a-f0-9]{64})", quote)[1]
                return "slow-page-two", "read_swarm_result", {
                    "job_id": page["job_id"], "member": page["member"], "generation": page["generation"],
                    "receipt": page["receipt"], "page": page["next_page"],
                    "council_read_id": read_id, "council_seats": ["reader"],
                }
            if request == parent_prompt:
                assert SWARM_REVIEW_TOOLS <= names
                general_jobs = {"start_job", "start_terminal", "read_job", "list_jobs", "wait_jobs", "stop_job"}
                assert names.isdisjoint(general_jobs) if default_profile else general_jobs <= names
                return "launch-reviews", "start_swarm_review", {
                    "description": "Review two fixtures", "items": ["fast.txt", "slow.txt"],
                    "prompt_template": "Inspect {{item}} independently.",
                    **({"member_roles": [None, specialist]} if specialist else {}),
                }
            if len(done := replacement.native_feedback(messages, "review-found")) == 2:
                report = json.loads(done[1][1])
                assert report["batch_state"] == "open" and not report["timed_out"]
                assert report["members"][0]["summary"].startswith(finding)
                assert report["members"][0]["receipt"] > 0
                assert report["members"][1]["state"] == "started"
                assert notice not in request
                return settled_parent
            if len(parent_read := replacement.native_feedback(messages, "parent-check")) == 2:
                [launch] = launches
                assert own_source in parent_read[1][1]
                if decision == "allow-overflow" and len(replacement.native_feedback(messages, "parent-again")) < 2:
                    assert notice not in request
                    return "parent-again", "read_file_lines", {"path": "independent.txt", "limit": 1}
                assert finding not in request
                assert f"Job {launch['job_id']}, member 1, generation 1: completed" in request
                return "review-found", "wait_swarm", {"job_id": launch["job_id"], "members": [1, 2]}
            if len(admission := replacement.native_feedback(messages, "launch-reviews")) == 2:
                if decision == "deny":
                    assert "denied" in admission[1][1].lower()
                    return "The parent respected the denied review."
                if decision == "credential-late":
                    assert "/auth save deepseek" in admission[1][1]
                    return "The review needs a saved key."
                launch = json.loads(admission[1][1])
                launches.append(launch)
                if decision == "change-profile":
                    return "The parent received the job handle."

                def next_call():
                    parent_seen_job.set()
                    if not held.wait(25):
                        raise ValueError("The slow reviewer never reached the provider")
                    deadline = time.monotonic() + 8
                    while not jobs.review_completions(0)["records"]:
                        if time.monotonic() >= deadline:
                            raise ValueError("The fast reviewer never settled")
                        time.sleep(.025)
                    return "parent-check", "read_file_lines", {"path": "independent.txt", "limit": 1}

                return next_call
            assert allowed
            assert not any(parent_prompt in (message.get("content") or "") for message in messages)
            if specialist and ("slow.txt" in request or replacement.native_feedback(messages, "slow-archive")):
                assert names == {"read_file_lines"}
                assert "Check the exact archived source." in messages[0]["content"]
            else:
                assert names == {"list_dir", "read_file_lines"}
            if len(read := replacement.native_feedback(messages, "slow-archive")) == 2:
                assert slow_source in read[1][1]
                return slow_finding + " GOAL_COMPLETE"
            if "slow.txt" in request:
                def finish():
                    held.set()
                    if not release.wait(45):
                        raise ValueError("The test never released the second reviewer")
                    if decision == "allow":
                        return "slow-archive", "read_file_lines", {"path": "slow.txt", "limit": 1}
                    return slow_finding + " GOAL_COMPLETE"

                return finish
            assert "fast.txt" in request

            def fast():
                if not parent_seen_job.wait(25):
                    raise ValueError("The parent never received the job handle")
                return finding + " GOAL_COMPLETE"

            return fast

    with replacement.serve(script := ReviewScript()) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                   TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"))
        profile = tmp_path / "wairu.toml"
        if specialist:
            pack = tmp_path / "reviewers"
            spells = pack / "spells"
            spells.mkdir(parents=True)
            (pack / "grimoire.yaml").write_text("name: reviewers\nversion: 1.0.0\n")
            (spells / "archive.spell.md").write_text(
                "---\nid: reviews/archive\nname: Archive reader\nversion: 1.0.0\n"
                "requires_runes: [wairu/plugins/files/read_file_lines]\nattributes:\n  grimoire_role:\n"
                "    schema: grimoire.role.v1\n    output: wairu.swarm.review.v2\n    effects: [read_fs]\n"
                "---\n\n# SYSTEM\nCheck the exact archived source.\n"
            )
        with profile.open("a") as settings:
            if specialist:
                settings.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n')
            if not default_profile:
                settings.write('\n[wairu.plugins.jobs]\nenabled=true\n')
            settings.write('\n[wairu.subagents]\nallow_tools=["list_dir","read_file_lines"]\n')
            if default_profile:
                cards = tmp_path / "cards"
                card = cards / "deepseek" / f"{replacement.MODEL}.json"
                card.parent.mkdir(parents=True)
                card.write_text(json.dumps({
                    "provider": "deepseek", "model_id": replacement.MODEL, "model_type": "chat",
                    "context": {"max_input_tokens": 65536, "max_output_tokens": 1024},
                    "pricing": {"per_million_tokens": {"input": 0.001, "output": 0.001}},
                }))
                settings.write(
                    f'\n[model_cards]\nuser_cards_path={json.dumps(str(cards))}\n'
                    '[wairu.council]\nmax_output_tokens=512\nreasoning_tokens=256\n'
                    '[wairu.council.presets.release]\nrevision=1\nmax_rounds=1\norder="fixed"\n'
                    f'seats=["reader=deepseek:{replacement.MODEL}","observer=deepseek:{replacement.MODEL}"]\n',
                )
        (tmp_path / "independent.txt").write_text(own_source + "\n")
        (tmp_path / "slow.txt").write_text(slow_source + "\n")
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        workspace = str(tmp_path.resolve())
        jobs = ProcessJobs(journal, workspace, "owner")
        captures = tmp_path / "captures"
        captures.mkdir()
        command = [str(entry), "--config", str(profile), "run", "--session", "owner", "--trace-dir", str(captures)]
        if not default_profile:
            command.extend(("--engine", "lite", "--record-turns", "--tui-backend", "avui"))
        if decision == "allow-overflow":
            command = [sys.executable, "-c", _REFUSE_NOTICE_ONCE, *command[1:]]
        elif decision == "credential-late":
            command = [sys.executable, "-c", _SESSION_KEY_AFTER_APPROVAL, *command[1:]]
        budget = None
        if decision == "allow-budget":
            code, expired, output, stderr = replacement.invoke(
                entry, ["--config", str(profile), "budget", "create", "--usd", "1", "--max-output-tokens", "512"],
                env, tmp_path, 30,
            )
            assert code == 0 and not expired, stderr.decode()
            budget = json.loads(output)["budget_id"]
            command.extend(("--budget", budget))
        with Peer(command, env, tmp_path, 90, tmp_path / "terminal.log") as peer:
            try:
                peer.terminal(b"Enter sends")
                peer.send((parent_prompt + "\r").encode())
                error = b"Agent error"
                assert peer.terminal(b"/allow 1", b"The request to the model failed", error) == b"/allow 1", script.failures
                [turn] = journal.streams(workspace, "coding")
                [approval] = [event["body"] for event in journal.replay(workspace, "coding", turn["id"])
                              if event["kind"] == "approval.requested"]
                reviewed = approval["swarm_job"]["arguments"]
                assert reviewed["budget"] == budget
                assert reviewed["manifest"]["model"] == f"deepseek/{replacement.MODEL}"
                assert reviewed["reader_roots"] == {name: [workspace] for name in ("list_dir", "read_file_lines")}
                if specialist:
                    assert reviewed["role_pins"][specialist].startswith(f"{specialist}@")
                assert not jobs.list() and len(script.requests) == 1
                if decision == "change-profile":
                    with profile.open("a") as settings:
                        settings.write("\n# The reviewed file changed before worker startup.\n")
                elif decision == "credential-late":
                    profile.write_text(profile.read_text().replace(f'api_key="{replacement.KEY}"\n', ""))
                peer.send(b"/deny 1\r" if decision == "deny" else b"/allow 1\r")
                expected = {
                    "allow": settled_parent, "allow-budget": settled_parent,
                    "allow-overflow": settled_parent,
                    "deny": "The parent respected the denied review.",
                    "change-profile": "The parent received the job handle.",
                    "credential-late": "The review needs a saved key.",
                }[decision].encode()
                if allowed:
                    ready = b"Reviewer 1 completed"
                    first = peer.terminal(expected, ready, b"The request to the model failed", error)
                    assert first in (expected, ready), script.failures
                    if first == expected:
                        # The status line may arrive before the async notice.
                        peer.terminal(ready)
                    else:
                        peer.terminal(expected)
                else:
                    if decision == "credential-late":
                        peer.terminal(b"Run /auth save deepseek")
                    assert peer.terminal(expected, b"The request to the model failed", error) == expected, script.failures
                peer.terminal(b"turn 1")
                if allowed:
                    [launch] = launches
                    assert jobs.inspect(launch["job_id"])["state"] == "running"
                    opening = operator_manifest(journal, workspace, launch["batch_id"])
                    assert opening["policy"]["readers"] == reviewed["reader_roots"]
                    assert opening.get("budget_id") == budget
                    events = list(journal.replay(workspace, "coding", turn["id"]))
                    notices = [e["body"]["review_notices"] for e in events if e["kind"] == "attempt.started"
                               and (e["body"].get("review_notices") or {}).get("records")]
                    assert len(notices) == (2 if decision == "allow-overflow" else 1)
                    [notice_receipt] = notices[-1]["records"]
                    assert (notice_receipt["job_id"], notice_receipt["member"], notice_receipt["generation"]) == (launch["job_id"], 1, 1)
                    deferrals = [e["body"] for e in events if e["kind"] == "attempt.not_sent"]
                    assert len(deferrals) == (decision == "allow-overflow")
                    if deferrals:
                        assert deferrals[0]["deferred_review_notices"] is True and notices[0] == notices[-1]
                    usage = read_conversation_swarm_usage(journal, workspace, "owner", turn_id=turn["id"])
                    assert usage["roots"] == [launch["batch_id"]] and usage["background_batches"] == 1
                    assert usage["jobs"] == [{"job_id": launch["job_id"], "batch_id": launch["batch_id"],
                                              "recorded_state": "running"}]
                    if budget:
                        assert usage["spending"]["settled"] > 0
                        assert usage["spending"]["held"] == usage["spending"]["unconfirmed_hold"] > 0
                        peer.send(b"/usage last\r")
                        # The terminal can retain words from the previous frame when repainting the row.
                        peer.terminal(f"{format_usd(usage['spending']['settled'])} settled".encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            finally:
                release.set()
        if decision in {"deny", "credential-late"}:
            assert not jobs.list() and not launches and len(script.requests) == 2
            if decision == "credential-late":
                events = list(journal.replay(workspace, "coding", turn["id"]))
                [approved] = [e["body"] for e in events if e["kind"] == "approval.decided"]
                [blocked] = [e["body"] for e in events if e["kind"] == "tool.result"]
                assert approved["approved"] is True and blocked["executed"] is False
                assert blocked["result"]["error_code"] == "unavailable"
                assert all(e["kind"] != "effect.started" for e in events)
        else:
            [launch] = launches
            limit = time.monotonic() + 20
            while (job := jobs.inspect(launch["job_id"]))["state"] in ACTIVE_JOB_STATES:
                assert time.monotonic() < limit
                time.sleep(.05)
            assert job["state"] == "exited"
            if decision == "change-profile":
                assert job["returncode"] != 0 and len(script.requests) == 2
                assert operator_manifest(journal, workspace, launch["batch_id"]) is None
                _, error = jobs.read(launch["job_id"], "stderr", 0, 2048)
                assert b"profile changed after approval" in error
                usage = read_conversation_swarm_usage(journal, workspace, "owner", turn_id=turn["id"])
                assert usage["batches"] == 0 and usage["jobs"][0]["recorded_state"] == "exited"
            else:
                assert job["returncode"] == 0 and len(script.requests) == (7 if decision in {"allow", "allow-overflow"} else 6)
                if budget:
                    closed = read_conversation_swarm_usage(journal, workspace, "owner", turn_id=turn["id"])
                    standalone = read_swarm_usage(journal, workspace, launch["batch_id"])
                    assert closed["spending"]["held"] == 0
                    assert closed["spending"]["settled"] == standalone["settled"] > usage["spending"]["settled"]
                [capture] = captures.glob("*.jsonl")
                report = inspect_trace(capture)
                results = [inspect_effect_link(journal, workspace, report["turn_id"], link)
                           for link in report["effect_links"] if link["kind"] == "effect.succeeded"]
                [proof] = [link for link in results if link["disposition"] == "Swarm review admitted"]
                assert proof["job_id"] == launch["job_id"] and proof["batch_id"] == launch["batch_id"]
                if decision == "allow":
                    small = read_job_swarm_result(journal, jobs, launch["job_id"], 2, 1, read_bytes=10)
                    assert small["historical_sources"] == {"quotes": [], "budget_limited": True, "page_limited": False}
                    other = ProcessJobs(journal, workspace, "other")
                    with pytest.raises(ValueError, match=r"scope|owned by this conversation"):
                        read_job_swarm_result(journal, other, launch["job_id"], 2, 1, read_bytes=4096)
                    (tmp_path / "slow.txt").write_text("Current contents changed after the review.\n")
                    with Peer(command, env, tmp_path, 40, tmp_path / "reopen.log") as peer:
                        peer.terminal(b"Enter sends")
                        peer.send((next_prompt + "\r").encode())
                        assert peer.terminal(next_response.encode(), b"The request to the model failed") == next_response.encode()
                        peer.terminal(b"turn 2")
                        peer.send(b"/quit\r")
                        assert peer.process.wait(timeout=10) == 0
                    assert len(script.requests) == 10
                    latest = journal.streams(workspace, "coding", limit=1)[0]["id"]
                    assert latest != turn["id"]
                    assert read_conversation_swarm_usage(journal, workspace, "owner", turn_id=latest) is None
                    seq, [selector] = saved_archive_proposal(journal, workspace, "owner")
                    assert selector.startswith(f"reader={launch['batch_id']}/")
                    with pytest.raises(ValueError, match="No matching worker read"):
                        read_job_swarm_result(journal, jobs, launch["job_id"], 1, 1,
                                              council_read_id=selector.split("/")[1], council_seats=["reader"])
                    with pytest.raises(ValueError, match="No settled"):
                        saved_archive_proposal(journal, workspace, "other", seq)
                    council_budget = BudgetLedger(journal, workspace).create(1_000_000, 1024)
                    with Peer(command, env, tmp_path, 45, tmp_path / "council-proposal.log") as peer:
                        peer.terminal(b"Enter sends")
                        stale = f"/council tool on release --budget {council_budget} --archive-proposal {seq}@{'0' * 64}"
                        peer.send((stale + "\r").encode())
                        peer.terminal(b"Review it again")
                        peer.send(f"/council tool proposal release --budget {council_budget}\r".encode())
                        assert peer.terminal(b"Archived Council grant ready", b"Council command failed") == b"Archived Council grant ready"
                        assert not briefs and not journal.streams(workspace, "council") and len(script.requests) == 10
                        peer.send(b"\r")
                        peer.terminal(b"Private Council tool enabled")
                        peer.send((council_prompt + "\r").encode())
                        assert peer.terminal(b"/allow 2", b"The request to the model failed") == b"/allow 2", script.failures
                        assert not briefs and not journal.streams(workspace, "council")
                        peer.send(b"/allow 2\r")
                        assert peer.terminal(council_response.encode(), b"The request to the model failed") == council_response.encode(), script.failures
                        peer.terminal(b"turn 3")
                        peer.send(b"/quit\r")
                        assert peer.process.wait(timeout=10) == 0
                    assert sorted(map(len, briefs)) == [0, 1]
                    assert len(script.requests) == 14
    assert not script.failures
