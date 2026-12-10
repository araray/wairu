"""Exercise all four matched decision shapes through real SDK calls and journal replay."""

import json
import os
import shlex
import signal
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from threading import Event, Lock

import pytest

QUESTION = "Which migration preserves writes that arrive during backfill?"
OBJECTION = "A write arriving after the snapshot would disappear after cutover."
DISCUSS_FOCUS = "Which check should I run before touching the migration?"
APPEND_FOCUS = "Keep this question in the existing coding draft."
EVIDENCE = "A live row is written after snapshot and acknowledged before cutover."
PRIMARY = "deepseek-flash"
CRITIC = "deepseek-reasoner"
FACILITATOR = "deepseek-v4-pro"


@pytest.mark.parametrize(("diagnostic", "classification"), [
    (None, None),
    ((b"", b"Provider openrouter lacks guarded transport (fixture-credential)"), "guarded_transport_unavailable"),
    ((b"Initialization failed: Invalid storage configuration.\nfixture-credential", b""), "invalid_storage_configuration"),
    ((b"", b"Invalid value: OpenRouter did not publish reasoning efforts for this model\nfixture-credential"),
     "reasoning_effort_catalog_unavailable"),
], ids=["preflight-only", "transport", "storage", "effort"])
def test_benchmark_keeps_configured_preflight_separate_from_dispatch(tmp_path, monkeypatch, diagnostic, classification):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import council_decisions as benchmark

    host_home = tmp_path / "operator-home"
    host_home.mkdir()
    monkeypatch.setenv("HOME", str(host_home))
    monkeypatch.setenv("BENCHMARK_PROVIDER_TOKEN", "fixture-credential")
    preflight_only = diagnostic is None
    output = tmp_path / "reports"
    profile = tmp_path / "explicit.toml"
    profile.touch()
    cases = benchmark.CASES[:2]
    monkeypatch.setattr(benchmark, "CASES", cases)
    argv = [
        "council_decisions.py", "--config", str(profile), "--output", str(output), "--wairu", sys.executable,
        "--primary", f"deepseek/{PRIMARY}", "--critic", f"deepseek/{CRITIC}",
        "--facilitator", "openrouter/vendor/model", "--usd", "1",
    ]
    if preflight_only:
        argv.append("--preflight")
    monkeypatch.setattr(sys, "argv", argv)

    def invoke(_entry, flags, env, workspace, _timeout):
        assert flags[:2] == ["--config", str(profile)]
        assert env["HOME"] == str(workspace.parent / "home")
        assert Path(env["TMPDIR"]).parent == workspace.parent
        assert env["BENCHMARK_PROVIDER_TOKEN"] == "fixture-credential"
        if flags[2:4] == ["budget", "create"]:
            return 0, False, b'{"budget_id":"budget-fixture"}', b""
        assert flags[2:4] == ["council", "run"] and flags[-1] == "--preview-roster"
        method = flags[flags.index("--method") + 1]
        if not preflight_only and workspace.parent.name == cases[-1].name and method == "facilitated":
            return 2, False, *diagnostic
        preview = {
            "roster_preview": {
                "sha256": "roster", "max_model_calls": 1, "available_nusd": 100,
                "one_attempt_total_nusd": 90, "output_token_limit": 512, "seats": [{"attempt_ceiling_nusd": 90}],
            },
            "evidence_preview": {"sha256": "evidence", "sources": {"seats": {}}},
        }
        return 0, False, json.dumps(preview).encode(), b""

    monkeypatch.setattr(benchmark.replacement, "invoke", invoke)
    assert benchmark.main() == (0 if preflight_only else 2)
    saved = (output / "report.json").read_text()
    assert "fixture-credential" not in saved
    assert not any(host_home.iterdir())
    report = json.loads(saved)
    assert report["preflight_passed"] is preflight_only
    assert report["preflight_only"] is preflight_only
    assert not report["matched_and_verified"]
    arms = [arm for case in report["cases"] for arm in case["arms"]]
    assert len(arms) == 8 and all("run_command" not in row for row in arms)
    if preflight_only:
        assert all(row["state"] == "ready" and row["effective_output_token_limit"] == 512 for row in arms)
    else:
        [refused] = [arm for arm in arms if arm["state"] == "setup_failed"]
        assert refused["method"] == "facilitated"
        assert refused["preview_command"]["failure"] == classification
        assert sum(row["state"] == "not_started" for row in arms) == 7


def test_benchmark_keeps_pending_receipts_and_stops_later_dispatch(tmp_path, monkeypatch):
    from contextlib import contextmanager

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import council_decisions as benchmark

    output = tmp_path / "reports"
    profile = tmp_path / "explicit.toml"
    profile.touch()
    monkeypatch.setattr(benchmark, "CASES", benchmark.CASES[:2])
    monkeypatch.setattr(sys, "argv", [
        "council_decisions.py", "--config", str(profile), "--output", str(output),
        "--primary", "one:model", "--critic", "two:model", "--facilitator", "three:model",
        "--usd", "1", "--stop-on-pending",
    ])
    calls = []

    @contextmanager
    def prepare(args, case, routes, seed):
        directory = output / case.name
        directory.mkdir()
        rows = [dict(method=method, state="ready", budget_id=method, roster_sha256="roster",
                     evidence_preview_sha256="evidence", budget_command={}) for method in ("single", "facilitated")]

        def cli(*command):
            calls.append(command[:2])
            if command[:2] == ("council", "run"):
                return {
                    "status": "incomplete", "council_id": "c" * 32, "through_seq": 2,
                    "unconfirmed": [{"started_seq": 2, "completion_saved": True}],
                    "events": [{"body": {"private": "fixture-credential"}}],
                }, {"exit_code": 1, "timed_out": False}
            assert command[:2] == ("budget", "show")
            return {"held": 350, "settled": 0, "attempts": [{"state": "unknown"}]}, {"exit_code": 0}

        yield ({"case": case.name, "arms": rows, "verifier": {}, "workspace_preserved": True},
               [(["council", "run"], {}) for _ in rows], b"", directory, cli)

    monkeypatch.setattr(benchmark, "prepare_case", prepare)
    assert benchmark.main() == 2
    raw = (output / "report.json").read_text()
    assert "fixture-credential" not in raw
    report = json.loads(raw)
    first, *others = [row for case in report["cases"] for row in case["arms"]]
    assert report["preflight_passed"] and not report["matched_and_verified"]
    assert first["state"] == "incomplete" and first["council_id"] == "c" * 32
    assert first["pending"] == {"through_seq": 2, "requests": [{"started_seq": 2, "completion_saved": True}]}
    assert first["ledger"]["held"] == 350
    assert all(row["state"] == "not_started" and row["preview_error"] == "earlier_council_pending" for row in others)
    assert calls == [("council", "run"), ("budget", "show")]


class Script:
    def __init__(self):
        self.lock = Lock()
        self.requests = []
        self.failures = []
        self.phases = []
        self.syntheses = []
        self.discussions = []
        self.malformed = False
        self.malformed_facilitator = False
        self.cut = None

    def answer(self, wire):
        model = wire["model"]
        prompt = wire["messages"][-1]["content"]
        if prompt.startswith((DISCUSS_FOCUS, APPEND_FOCUS)):
            assert "Recommendation · replay-writes" in prompt
            assert "Earlier objection · round 1 · primary · snapshot-only" in prompt
            assert OBJECTION in prompt and "Proposed check · Check the live row survives." in prompt
            assert prompt.count("> Saved council") == 1
            self.discussions.append(prompt)
            if prompt.startswith(APPEND_FOCUS):
                return "The existing draft reached the model with the council."
            return "The coding conversation received the sealed council decision."
        assert not wire.get("tools")
        messages = wire["messages"]
        assert [message["role"] for message in messages] == ["system", "user"]
        brief = json.loads(messages[1]["content"])
        assert brief["question"] == QUESTION
        assert brief["options"] == ["snapshot-only", "replay-writes"]
        [passage] = brief["source_passages"]
        assert passage["text"].strip() == EVIDENCE
        phase = brief["decision_stage"]["phase"]
        self.phases.append((phase, model))
        prior = brief.get("previous_round")
        if phase in ("assessment", "initial_assessment", "independent_drafts", "blind_vote"):
            assert prior is None and "earlier_ballots" not in brief
        if phase == "self_critique":
            assert model == PRIMARY and [row["ballot"]["choice"] for row in prior] == ["snapshot-only"]
        if phase == "synthesis":
            assert model == PRIMARY and [row["ballot"]["choice"] for row in prior] == ["snapshot-only", "replay-writes"]
            assert prior[1]["ballot"]["strongest_objection"] == OBJECTION
            self.syntheses.append(messages)
        if model == FACILITATOR:
            assert brief["source_round"] == 1 and prior[1]["ballot"]["strongest_objection"] == OBJECTION
            if self.malformed_facilitator:
                return "{unparseable"
            return json.dumps({"challenges": [{"source": "critic", "target": "primary", "field": "strongest_objection",
                                               "question": "Where does the post-snapshot write go?"}]})
        if phase == "facilitated_vote" and model == PRIMARY:
            assert brief["facilitator_question"]["source_text"] == OBJECTION
        if self.malformed:
            return "{unparseable"
        final = phase in ("self_critique", "synthesis", "facilitated_vote")
        ballot = json.dumps({
            "choice": "replay-writes" if final or model == CRITIC else "snapshot-only",
            "rationale": EVIDENCE, "strongest_objection": OBJECTION, "verification": "Check the live row survives.",
            "citations": [{"field": "rationale", "entry_id": passage["entry_id"], "quote": EVIDENCE}],
        })
        if phase == "synthesis" and self.cut and len(self.syntheses) == 1:
            stopped, release = self.cut

            def hold():
                stopped.set()
                release.wait(30)
                return ballot

            return hold
        return ballot


@pytest.fixture
def comparison(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    pytest.importorskip("semantiscan.indexing.passages")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    import wairu

    workspace = tmp_path / "migration"
    workspace.mkdir()
    (workspace / "migration.md").write_text(f"{EVIDENCE}\n", encoding="utf-8")
    for args in (("init",), ("add", "migration.md"), ("commit", "-m", "Record the migration evidence")):
        subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=Fixture", "-c",
                        "user.email=fixture@example.invalid", *args], cwd=workspace, check=True, capture_output=True)
    starting_tree = fixture.snapshot(workspace), fixture.git_state(workspace)
    script = Script()
    with fixture.serve(script) as endpoint:
        env, _ = fixture.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = str(Path(wairu.__file__).resolve().parents[1])
        entry = Path(sys.executable).with_name("wairu")
        root = ["--config", str(tmp_path / "wairu.toml")]

        def cli(*args, expect=0):
            status, timed_out, stdout, stderr = fixture.invoke(entry, [*root, *args], env, workspace, 35)
            assert not timed_out and status == expect, stderr.decode()
            return json.loads(stdout) if stdout else stderr.decode()

        budget = cli("budget", "create", "--usd", "5", "--max-output-tokens", "200")["budget_id"]

        def args(method):
            values = ["council", "run", "--method", method, "--budget", budget, "--question", QUESTION,
                      "--option", "snapshot-only", "--option", "replay-writes", "--seat", f"primary=deepseek/{PRIMARY}",
                      "--cite", "primary=migration.md:1-1"]
            if method in ("paired", "facilitated"):
                values += ["--seat", f"critic=deepseek/{CRITIC}", "--cite", "critic=migration.md:1-1"]
            if method == "facilitated":
                values += ["--facilitator", f"deepseek/{FACILITATOR}"]
            return values

        def start(*values):
            return subprocess.Popen([str(entry), *root, *values], env=env, cwd=workspace, start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        def terminal(*extra):
            from replacement_interactive import Peer

            launch = [str(entry), *root, "run", "--engine", "lite", "--tui-backend", "avui", "--session", "method-owner",
                      "--provider", "deepseek", "--model", PRIMARY, *extra]
            return Peer(launch, {**env, "TERM": "xterm-256color"}, workspace, 55, tmp_path / "method.log")

        yield script, cli, args, start, budget, terminal
    assert not script.failures
    assert (fixture.snapshot(workspace), fixture.git_state(workspace)) == starting_tree


@pytest.mark.parametrize(("method", "calls"), [("single", 1), ("self-critique", 2), ("paired", 3), ("facilitated", 5)])
def test_matched_decision_methods_on_the_same_migration_evidence(comparison, method, calls):
    script, cli, args, _, budget, _ = comparison
    preview = cli(*args(method), "--preview-roster")
    roster = preview["roster_preview"]
    assert roster["decision_method"] == method and roster["max_model_calls"] == calls
    assert len(roster["decision_prompts_sha256"]) == 64 and not script.phases and cli("council", "list") == []
    memo = cli(*args(method), "--expect-roster", roster["sha256"],
               "--expect-evidence", preview["evidence_preview"]["sha256"])
    assert memo["decision_method"] == method and memo["decision_stage"]["state"] == "complete"
    first = memo["rounds"][0]
    assert first["seats"][0]["ballot"]["choice"] == "snapshot-only"
    assert memo["recommendation"] == ("snapshot-only" if method == "single" else "replay-writes")
    assert len(script.phases) == calls
    [citation] = memo["seats"][0]["source_citations"]
    assert citation["quote_sha256"] == sha256(EVIDENCE.encode()).hexdigest()
    if method in ("paired", "facilitated"):
        assert first["recommendation"] is None
        assert first["seats"][1]["ballot"]["strongest_objection"] == OBJECTION
    if method == "paired":
        assert [row["seat"] for row in memo["seats"]] == ["primary"]
    if method == "facilitated":
        assert memo["support"]["replay-writes"]["distinct_model_identities"] == 2
        portable = cli("council", "memo", memo["council_id"], "--format", "json", "--shareable")
        assert portable["method"] == "facilitated" and portable["recommendation"] == 2
        assert [entry["votes"] for entry in portable["rounds"]] == [[1, 1], [0, 2]]
        assert portable["rounds"][1]["seats"][0]["citations"][0]["passage"] == 1
        assert portable["rounds"][0]["seats"][0]["citations"][0]["passage"] == 1
        assert QUESTION not in json.dumps(portable) and EVIDENCE not in json.dumps(portable)
        assert len(script.phases) == calls
    ledger = cli("budget", "show", budget, "--attempts")
    assert ledger["held"] == 0 and ledger["settled"] > 0 and len(ledger["attempts"]) == calls
    assert all(row["state"] == "settled" for row in ledger["attempts"])
    spend = memo["spend"]
    assert (spend["settled"], spend["held"], spend["states"]) == (ledger["settled"], 0, {"settled": calls})
    assert spend["input_tokens"] == sum(row["receipt"]["usage"]["prompt_tokens"] for row in ledger["attempts"])
    assert cli("council", "show", memo["council_id"]) == memo
    assert len(script.phases) == calls


def test_incomplete_first_assessment_closes_without_critique(comparison):
    script, cli, args, _, _, _ = comparison
    script.malformed = True
    memo = cli(*args("self-critique"), expect=1)
    assert memo["recommendation"] is None and memo["decision_stage"]["state"] == "incomplete"
    assert memo["decision_stage"]["reason"] == "required_assessment_missing"
    assert len(memo["rounds"]) == 1 and cli("council", "show", memo["council_id"]) == memo
    assert script.phases == [("initial_assessment", PRIMARY)]


def test_compare_all_four_methods_reads_only_sealed_evidence_usage_and_dissent(comparison):
    script, cli, args, _, _, _ = comparison
    methods = ["single", "self-critique", "paired", "facilitated"]
    memos = [cli(*args(method)) for method in methods]
    ids = [memo["council_id"] for memo in memos]
    report = cli("council", "compare", *ids, "--json")
    assert all(report["matching_basis"].values())
    runs = report["runs"]
    assert [row["method"] for row in runs] == methods
    assert [row["recommendation"] for row in runs] == ["snapshot-only", *["replay-writes"] * 3]
    assert [row["usage"]["request_count"] for row in runs] == [1, 2, 3, 5]
    assert [row["spend"]["settled"] for row in runs] == [memo["spend"]["settled"] for memo in memos]
    for row in runs[2:]:
        assert any(item["objection"] == OBJECTION and item["round"] == 1 for item in row["earlier_objections"])
    earlier = cli("council", "compare", ids[0], f"{ids[2]}@1", "--json")["runs"][1]
    assert earlier["round"] == 1 and earlier["usage"]["request_count"] == 2 and earlier["recommendation"] is None
    assert 0 < earlier["spend"]["settled"] < runs[2]["spend"]["settled"]
    assert len(script.phases) == sum([1, 2, 3, 5])


def test_incomplete_facilitation_closes_without_followup_ballots(comparison):
    script, cli, args, _, _, _ = comparison
    script.malformed_facilitator = True
    memo = cli(*args("facilitated"), expect=1)
    assert memo["recommendation"] is None and memo["decision_stage"]["reason"] == "facilitation_unavailable"
    assert memo["facilitation"]["status"] == "invalid_challenges" and memo["seats"] == []
    assert script.phases == [("blind_vote", PRIMARY), ("blind_vote", CRITIC), ("facilitated_vote", FACILITATOR)]
    assert cli("council", "show", memo["council_id"]) == memo


def test_synthesis_recovers_only_the_authorized_call_with_identical_inputs(comparison):
    script, cli, args, start, budget, _ = comparison
    other = cli(*args("single"))
    stopped, release = script.cut = Event(), Event()
    with start(*args("paired")) as process:
        try:
            assert stopped.wait(30), f"Synthesis was never dispatched: {script.failures}"
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate(timeout=10)
            release.set()
    [row] = [row for row in cli("council", "list") if row["id"] != other["council_id"]]
    identifier = row["id"]
    pending = cli("council", "show", identifier)
    assert pending["decision_method"] == "paired"
    live = cli("council", "usage", identifier, "--attempts")
    assert not live["closed"] and live["through_seq"] == pending["through_seq"]
    assert live["held"] > 0 and live["unconfirmed_hold"] == live["held"] and live["usage_samples"] == 2
    assert [row["round"] for row in live["attempts"]] == [1, 1, 2]
    assert live["settled"] + other["spend"]["settled"] == cli("budget", "show", budget)["settled"]
    assert "unconfirmed outcome" in cli("council", "resume", identifier, expect=2)
    memo = cli("council", "resume", identifier, "--retry-unknown-at", str(pending["through_seq"]))
    assert memo["recommendation"] == "replay-writes" and len(memo["rounds"]) == 2
    assert memo["spend"]["held"] == live["held"] and memo["spend"]["usage_samples"] == 3
    usage = cli("council", "usage", identifier, "--round", "2", "--attempts")
    assert usage["closed"] and [row["request_attempt"] for row in usage["attempts"]] == [1, 2]
    assert usage["settled"] + live["settled"] == memo["spend"]["settled"]
    assert memo["budget"]["settled"] == other["spend"]["settled"] + memo["spend"]["settled"]
    assert script.phases == [("assessment", PRIMARY), ("independent_drafts", PRIMARY), ("independent_drafts", CRITIC),
                             ("synthesis", PRIMARY), ("synthesis", PRIMARY)]
    assert script.syntheses[0] == script.syntheses[1]


def test_avui_stages_a_pinned_self_critique_before_dispatch(comparison):
    pytest.importorskip("avui")
    script, cli, args, _, _, terminal = comparison
    with terminal("--record-turns") as peer:
        peer.terminal(b"Enter sends")
        command = shlex.join(["/council", *args("self-critique")[1:], "--preview-roster"])
        peer.send((command + "\r").encode())
        peer.terminal(b"Pinned council draft ready")
        assert script.phases == []
        peer.send(b"\r")
        peer.terminal(b"Recommendation")
        peer.terminal(b"replay-writes")
        peer.terminal(b"Council ID")
        [row] = cli("council", "list")
        assert cli("council", "list", "--session", "method-owner") == [row]
        assert row["question_preview"] == QUESTION and row["rounds"] == 2
        assert row["state"] == "advisory" and row["recommendation"] == "replay-writes"
        peer.send(b"/council list --session method-owner\r")
        peer.terminal(b"2 sealed rounds")
        peer.terminal(QUESTION.encode())
        memo = cli("council", "memo", row["id"], "--format", "json", "--shareable")
        peer.send(f"/council memo {row['id']} --shareable\r".encode())
        peer.terminal(memo["sha256"].encode())
        peer.send(f"/council usage {row['id']} --round 2 --attempts\r".encode())
        peer.terminal(b"Council usage")
        peer.terminal(b"Known tokens")
        preview = cli("council", "plan", row["id"], "--session", "method-owner")
        peer.send(b"/council plan latest\r")
        peer.terminal(b"Stage for plan review")
        peer.send(f"/council plan {row['id']} --at {preview['council']['memo_seq']}\r".encode())
        peer.terminal(b"Plan ready for review.")
        persisted = cli("council", "plan", row["id"], "--session", "method-owner")
        assert persisted["plan_at"] == 1 and persisted["council"] == preview["council"]
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=15) == 0
    [row] = cli("council", "list")
    memo = cli("council", "show", row["id"])
    assert memo["decision_method"] == "self-critique" and memo["recommendation"] == "replay-writes"
    assert script.phases == [("initial_assessment", PRIMARY), ("self_critique", PRIMARY)]


def test_avui_stages_the_sealed_council_for_chat_and_keeps_an_existing_draft(comparison):
    pytest.importorskip("avui")
    script, cli, args, start, _, terminal = comparison
    with terminal("--record-turns") as peer:
        peer.terminal(b"Enter sends")
        peer.send((shlex.join(["/council", *args("self-critique")[1:]]) + "\r").encode())
        peer.terminal(b"drafts a follow-up")
        peer.send((shlex.join(["/council", "discuss", "--focus", DISCUSS_FOCUS]) + "\r").encode())
        peer.terminal(b"Council discussion added to the draft")
        assert len(script.requests) == 2
        peer.send(b"\r")
        peer.terminal(b"received the sealed council decision")
        assert len(script.discussions) == 1

        peer.send(APPEND_FOCUS.encode() + b"\x1bOS")
        peer.terminal(b"> Earlier objection")
        assert len(script.requests) == 3
        peer.send(b"\r")
        peer.terminal(b"existing draft reached the model with the council")
        assert len(script.discussions) == 2

    [row] = cli("council", "list", "--session", "method-owner")
    process = start("council", "discuss", "latest", "--session", "method-owner", "--focus", DISCUSS_FOCUS)
    stdout, stderr = process.communicate(timeout=25)
    assert process.returncode == 0, stderr.decode()
    staged = stdout.decode().rstrip("\n")
    assert staged == script.discussions[0]
    assert DISCUSS_FOCUS not in script.discussions[1] and script.discussions[1].startswith(APPEND_FOCUS)
    assert f"Saved council {row['id']} · memo #{row['tail']}" in staged
    assert len(script.requests) == 4


def test_inspect_archived_sources_from_the_closed_memo(comparison):
    pytest.importorskip("avui")
    script, cli, args, _, _, terminal = comparison
    saved = cli(*args("single"))
    council = saved["council_id"]
    withheld = cli("council", "inspect", council, "--recorded", "--json")
    assert all("original" not in row for row in withheld["rows"])
    archive = cli("council", "inspect", council, "--sealed-sources", "--json")
    [claim] = archive["rows"]
    assert archive["recorded_only"] and archive["compared_commit"] is None
    assert claim["quote"]["text"] == EVIDENCE and archive["refresh_arguments"] is None
    assert "--recorded cannot be combined" in cli(
        "council", "inspect", council, "--sealed-sources", "--against", "HEAD^", "--json", expect=2,
    )

    with terminal("--record-turns") as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"/council history --workspace\r")
        peer.terminal(QUESTION.encode())
        peer.send(b"\r")
        peer.terminal(b"Inspect round 1 sources")
        peer.send(b"\x1b[B" * 3 + b"\r")
        peer.terminal(b"Council evidence", b"Back to decision memo", EVIDENCE.encode())
        peer.send(b"\x1b[F\r")
        peer.terminal(b"Council decision memo")
        peer.send(b"\x1b")
        peer.terminal(QUESTION.encode())
        peer.send(b"\x1b")
        peer.terminal(b"Enter sends")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=15) == 0
    assert len(script.requests) == 1
