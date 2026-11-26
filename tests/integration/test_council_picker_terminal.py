"""Drive the installed council picker and the native Kimi and DeepSeek clients over loopback."""

import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest


@pytest.fixture
def council_http(tmp_path):
    pytest.importorskip("openai")
    pytest.importorskip("llmcore.routing.reservations")
    calls = []
    estimates = []
    hold_prefix = threading.Event()
    prefix_seen = threading.Event()
    release_prefix = threading.Event()
    coordinate_cut = threading.Event()
    peer_entered = threading.Event()

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, value):
            body = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/east/v1/tokenizers/estimate-token-count":
                estimates.append(wire)
                self.send_json({"data": {"total_tokens": 25}})
                return
            east = self.path == "/east/v1/chat/completions"
            calls.append((self.path, wire))
            if not east:
                peer_entered.set()
            elif coordinate_cut.is_set() and not peer_entered.wait(20):
                self.send_error(500)
                return
            ballot = {
                "choice": "A" if east else "B",
                "rationale": "Use incremental changes.",
                "strongest_objection": "Reversal cost.",
                "verification": "Run tests.",
            }
            if wire.get("stream", False):
                text = json.dumps(ballot)
                middle = len(text) // 2
                chunk = {
                    "id": "streamed-vote", "object": "chat.completion.chunk",
                    "created": 1, "model": wire["model"],
                }
                frames = [
                    {**chunk, "choices": [{"index": 0, "delta": {"content": part}}]}
                    for part in (text[:middle], text[middle:])
                ]
                frames.extend([
                    {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    {**chunk, "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
                ])
                prefix, *tail = [f"data: {json.dumps(frame)}\n\n".encode() for frame in frames]
                remainder = b"".join(tail) + b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(prefix) + len(remainder)))
                self.end_headers()
                self.wfile.write(prefix)
                self.wfile.flush()
                if east and hold_prefix.is_set():
                    hold_prefix.clear()
                    prefix_seen.set()
                    release_prefix.wait(35)
                try:
                    self.wfile.write(remainder)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            self.send_json(
                {
                    "id": "test-completion",
                    "object": "chat.completion",
                    "created": 1,
                    "model": wire["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": json.dumps(ballot)},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    cfg = tmp_path / "wairu.toml"
    cfg.write_text(
        '[llmcore]\ndefault_provider="aa-kimi"\ndefault_model="moonshot-v1-8k"\n'
        f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
        '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
        f'[providers.aa-kimi]\ntype="kimi"\nbase_url="{base}/east/v1"\n'
        'default_model="moonshot-v1-8k"\napi_key_env_var="WAIRU_TEST_LOCAL_KEY"\n'
        f'[providers.ab-deep]\ntype="deepseek"\nbase_url="{base}/west/v1"\n'
        'default_model="deepseek-chat"\napi_key_env_var="WAIRU_TEST_LOCAL_KEY"\n'
    )
    env = {
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATH": os.environ["PATH"],
        "TERM": "xterm-256color",
        "LANG": "C.UTF-8",
        "WAIRU_TEST_LOCAL_KEY": "loopback-only",
        "HF_HUB_OFFLINE": "1",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    for key in ("PYTHONPATH", "TIKTOKEN_CACHE_DIR"):
        if key in os.environ:
            env[key] = os.environ[key]
    # Use the package's console entry point under the interpreter being qualified.
    exe = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(cfg)]

    def cli(*args, error=None):
        result = subprocess.run(
            [*exe, *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if error:
            assert result.returncode and error in result.stderr, (result.stdout, result.stderr)
            return None
        assert result.returncode == 0, (result.stdout, result.stderr)
        return json.loads(result.stdout)

    try:
        yield SimpleNamespace(
            exe=exe, env=env, cli=cli, calls=calls, estimates=estimates, hold_prefix=hold_prefix,
            prefix_seen=prefix_seen, release_prefix=release_prefix, coordinate_cut=coordinate_cut,
        )
    finally:
        release_prefix.set()
        server.shutdown()
        server.server_close()
        thread.join()


def require_metered_streams():
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_scheduled_guarded_streams", False):
        pytest.skip("requires llmcore scheduled guarded streams")


@pytest.mark.parametrize(("source", "drift"), [
    ("picker", "none"), ("picker", "before-preview"), ("picker", "after-preview"),
    ("tasks", "none"), ("tasks", "before-preview"), ("tasks", "sibling-after-preview"), ("tasks", "budget"),
])
def test_terminal_picks_blind_swarm_findings_and_requires_review_after_drift(tmp_path, council_http, source, drift):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.journal import SessionJournal

    with (tmp_path / "wairu.toml").open("a") as profile:
        profile.write('\n[wairu.council.presets.pair]\nrevision=1\n'
                      'seats=["reader=aa-kimi/moonshot-v1-8k","critic=ab-deep/deepseek-chat"]\n')
    batch = "b" * 32
    budget = (
        council_http.cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        if drift == "budget" else None
    )
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    scope = {"stream": batch, "category": "swarm", "workspace": str(tmp_path), "parent": "worker-parent"}
    tail = 0
    result_sequences = {}

    def append(kind, body):
        nonlocal tail
        tail = journal.append(**scope, expected_tail=tail, command=str(tail), kind=kind, body=body)

    def complete(ordinal, summary):
        append("member.started", {"ordinal": ordinal})
        append("member.result", {"ordinal": ordinal, "result": {"ok": True, "summary": summary,
               "last_service": {"configured_instance": "private-review-route", "model": "private-review-model"}}})
        result_sequences[ordinal] = tail

    append("batch.opened", {"version": 1, "session_id": "worker-parent", "description": "Check records",
                            "items": ["private task Alpha", "private task Beta", "private task Gamma"],
                            "prompt_template": "Review {{item}}", **({"budget_id": budget} if budget else {})})
    complete(1, "Original rollback finding.")
    complete(2, "Compatibility finding.")
    if drift != "sibling-after-preview":
        complete(3, "Unselected finding.")
        append("batch.closed", {"state": "completed"})
    down, enter = b"\x1b[B", b"\r"

    def move_worker():
        append("batch.resumed", {"generation": 2, "ordinals": [1]})
        complete(1, "Updated rollback finding.")
        append("batch.closed", {"state": "completed"})

    def preview():
        if drift == "before-preview":
            move_worker()
        return down * (6 if budget else 5) + enter

    def vote():
        assert not council_http.calls and not council_http.estimates and council_http.cli("council", "list") == []
        if drift == "after-preview":
            move_worker()
        elif drift == "sibling-after-preview":
            complete(3, "Unselected finding.")
            append("batch.closed", {"state": "completed"})
        return down + enter

    if source == "tasks":
        actions = [
            (b"Enter sends", b"/tasks\r"), (b"Esc chat", enter), (b"v council", down + enter),
            (b"Original rollback finding.", b"v"),
        ]
    else:
        actions = [(b"Enter sends", b"/council\r")]
    actions.extend([
        (b"Preset", enter), (b"enter question", enter),
        (b"Decision question", b"Which path should we pick?\r"), (b"Council brief", down + enter),
        (b"Decision option", b"A\r"), (b"Council brief", down * 2 + enter), (b"Decision option", b"B\r"),
    ])
    if source == "picker":
        actions.extend([
            (b"Blind swarm findings", down * 8 + enter), (batch.encode(), enter),
            (b"Worker 1", enter), (b"Original rollback finding.", enter), (b"Remove", down + enter),
            (b"Worker 1", down + enter), (b"Compatibility finding.", enter), (b"Remove", down * 2 + enter),
        ])
    selected_count = b"1 selected" if source == "tasks" else b"2 selected"
    actions.append((f"Budget · swarm {budget}".encode() if budget else selected_count, preview))
    if drift != "before-preview":
        actions.append((f"Swarm budget {budget}".encode() if budget else b"Start recorded vote", vote))
    if drift in {"before-preview", "after-preview"}:
        staged_error = (b"A selected swarm finding changed" if drift == "before-preview" else b"Council evidence changed")

        def review_changed():
            assert not council_http.calls and not council_http.estimates and council_http.cli("council", "list") == []
            return down * 8 + enter

        actions.extend([
            (staged_error, review_changed), (b"review again", enter), (b"Updated rollback finding.", enter),
            (b"Remove", down * 2 + enter), (selected_count, down * 5 + enter),
            (b"Start recorded vote", down + enter),
        ])
    actions.append((b"Recommendation", b"/quit\r"))
    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k", "--session", "worker-parent"],
        council_http.env, actions, cwd=tmp_path, dimensions=(28, 95), line_input=False,
    )

    [record] = council_http.cli("council", "list")
    memo = council_http.cli("council", "show", record["id"])
    assert memo["options"] == ["A", "B"] and memo["question"] == "Which path should we pick?"
    assert memo["blind_swarm"]["batch_id"] == batch
    changed = drift in {"before-preview", "after-preview"}
    generations = [2 if changed else 1]
    expected_findings = {"Updated rollback finding." if changed else "Original rollback finding."}
    if source == "picker":
        generations.append(1)
        expected_findings.add("Compatibility finding.")
    assert memo["blind_swarm"]["through_seq"] == max(result_sequences[i] for i in range(1, len(generations) + 1))
    assert [row["generation"] for row in memo["blind_swarm"]["members"]] == generations
    assert [row["result_sequence"] for row in memo["blind_swarm"]["members"]] == [
        result_sequences[i] for i in range(1, len(generations) + 1)
    ]
    assert len(council_http.calls) == 2
    if budget:
        assert memo["budget"]["budget_id"] == memo["roster_preview"]["budget_id"] == budget
        balance = council_http.cli("budget", "show", budget, "--attempts")
        assert len(balance["attempts"]) == 2 and balance["held"] == 0 and balance["settled"] > 0
        assert all(row["owner"].startswith(f"council/{record['id']}/") for row in balance["attempts"])
        assert all(wire.get("max_tokens", wire.get("max_completion_tokens")) == 100 for _, wire in council_http.calls)
    hidden = (batch, "private task", "private-review-route", "Unselected finding.")
    assert all(value not in json.dumps(council_http.estimates) for value in hidden)
    for _, wire in council_http.calls:
        brief = wire["messages"][-1]["content"]
        findings = json.loads(brief)["review_evidence"]["findings"]
        assert {row["summary"] for row in findings} == expected_findings
        assert all(row.keys() == {"id", "summary"} for row in findings)
        assert all(value not in brief for value in hidden)


def test_terminal_previews_a_changed_json_value_before_drafting_approval(tmp_path, council_http):
    pytest.importorskip("avui")
    pytest.importorskip("semantiscan.indexing.passage_stream")
    from tests.unit.test_avui_app import run_terminal_case

    source = tmp_path / "config.json"
    source.write_text('{"policy":"initial-value"}')
    first = council_http.cli(
        "council", "run", "--question", "Which policy should we use?", "--option", "A", "--option", "B",
        "--seat", "reader=aa-kimi/moonshot-v1-8k", "--seat", "critic=ab-deep/deepseek-chat",
        "--source-workspace", "--cite-json", "reader=config.json#/policy", "--review-between-rounds", "--max-rounds", "2",
    )
    identifier = first["council_id"]
    initial_calls = list(council_http.calls)
    assert sum(path.endswith("/chat/completions") for path, _ in initial_calls) == 2
    assert first["votes"] == {"A": 1, "B": 1}
    source.write_text('{"decoy":"private-sibling","policy":"updated-value"}')
    down_enter = b"\x1b[B\r"

    def draft_approval():
        assert council_http.calls == initial_calls
        return down_enter

    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k"],
        council_http.env,
        [
            (b"Enter sends", f"/council inspect {identifier} --allow-source config.json\r".encode()),
            (b"Preview changed JSON value", down_enter),
            (b"updated-value", draft_approval),
            (b"/council review", b"\x03\x03"),
            (b"Quit Wairu?", b"\t\r"),
        ],
        cwd=tmp_path,
        dimensions=(32, 120),
        line_input=False,
    )
    assert council_http.calls == initial_calls
    assert council_http.cli("council", "show", identifier)["boundary"] == first["boundary"]


@pytest.mark.parametrize(("with_role", "guarded_stream", "fixed"), [
    (False, False, False), (True, False, False), (False, True, False), (False, True, True),
], ids=["buffered", "role", "guarded", "latest-guarded"])
def test_terminal_custom_council_routes_votes_and_reopens_the_split(tmp_path, council_http, with_role, guarded_stream, fixed):
    if with_role and not hasattr(pytest.importorskip("grimoire").Grimoire, "bind_role"):
        pytest.skip("requires versioned Grimoire voting roles")
    if guarded_stream:
        require_metered_streams()
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    exe, env, cli, calls = council_http.exe, council_http.env, council_http.cli, council_http.calls
    down = b"\x1b[B"

    def vote():
        assert calls == [] and cli("council", "list") == []
        return down + b"\r"

    budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
    run_terminal_case(
        [
            *exe,
            "run",
            "--tui-backend",
            "avui",
            "--engine",
            "lite",
            "--provider",
            "aa-kimi",
            "--model",
            "moonshot-v1-8k",
        ],
        env,
        [
            (b"Enter sends", b"/council\r"),
            (b"Build a custom roster", b"\r"),
            (b"Add voting seat", b"\r"),
            (b"aa-kimi", b"\r"),
            (b"model on", b"\r"),
            (b"Name the seat", b"reader\r"),
            (b"Add voting seat", down + b"\r"),
            (b"ab-deep", down + b"\r"),
            (b"model on", b"\r"),
            (b"Name the seat", b"critic\r"),
            *(
                [(b"Voting order", down * 5 + b"\r"), (b"Ballot visibility", down * 6 + b"\r"),
                 (b"earlier voters", b"\r"),
                 (b"Move seat later", down * 2 + b"\r")]
                if fixed else []
            ),
            *(
                [
                    (b"Use this roster", b"\r"),
                    (b"Voting role", down + b"\r"),
                    (b"Independent review", down * 2 + b"\r"),
                    (b"Assign to reader", b"\r"),
                ]
                if with_role
                else []
            ),
            (b"Use this roster", down * 3 + b"\r"),
            (b"enter question", b"\r"),
            (b"Decision question", b"Ship the parser?\r"),
            (b"brief", down + b"\r"),
            (b"option", b"A\r"),
            (b"brief", down * 2 + b"\r"),
            (b"option", b"B\r"),
            (b"brief", down * 4 + b"\r"),
            (b"budget ID", budget.encode() + b"\r"),
            *(
                [(b"brief", down * 5 + b"\r"), (b"guarded text stream", down * 6 + b"\r")]
                if guarded_stream else [(b"brief", down * 6 + b"\r")]
            ),
            (b"Start recorded vote", vote),
            (b"Recommendation", b"/usage session\r"),
            (b"20 in / 10 out", b"/quit\r"),
        ],
        cwd=tmp_path,
        dimensions=(24, 80),
        line_input=False,
    )
    [row] = cli("council", "list")
    memo = cli("council", "show", row["id"])
    assert memo["votes"] == {"A": 1, "B": 1} and memo["recommendation"] is None
    assert memo["roster_preview"]["one_attempt_total_nusd"] > 0
    if guarded_stream:
        assert memo["transport"] == memo["roster_preview"]["transport"] == "guarded-text-stream-v2"
    routes = [
        ("aa-kimi", "kimi:moonshot-v1-8k"),
        ("ab-deep", "deepseek:deepseek-chat"),
    ]
    assert [(s["configured_instance"], s["resolved"]) for s in memo["seats"]] == (routes[::-1] if fixed else routes)
    assert {(path, wire["model"]) for path, wire in calls} == {
        ("/east/v1/chat/completions", "moonshot-v1-8k"),
        ("/west/v1/chat/completions", "deepseek-chat"),
    }
    if fixed:
        assert memo["order"] == memo["roster_preview"]["order"] == "fixed"
        assert memo["knowledge"] == memo["roster_preview"]["knowledge"] == "latest"
        assert [wire["model"] for _, wire in calls] == ["deepseek-chat", "moonshot-v1-8k"]
    for _, wire in calls:
        assert wire["stream"] is guarded_stream
        if with_role:
            role = memo["voter_roles"]["reader"]
            assert role["id"] == "wairu/council/roles/skeptic"
            system = next(m["content"] for m in wire["messages"] if m["role"] == "system")
            assert (role["instructions"] in system) == (wire["model"] == "moonshot-v1-8k")
        brief = json.loads(wire["messages"][-1]["content"])
        assert brief["question"] == "Ship the parser?" and brief["options"] == ["A", "B"]
        if fixed:
            choices = [row["ballot"]["choice"] for row in brief["earlier_ballots"]]
            assert choices == (["B"] if wire["model"] == "moonshot-v1-8k" else [])
    balance = cli("budget", "show", budget, "--attempts")
    assert len(calls) == len(balance["attempts"]) == 2 and balance["held"] == 0


@pytest.mark.parametrize("cut", ["provider-prefix", "settled-before-ballot"])
def test_killed_guarded_voter_requires_owner_retry_and_preserves_ledger(tmp_path, council_http, cut):
    from wairu.sessions.journal import SessionJournal

    require_metered_streams()
    exe, env, cli, calls = council_http.exe, council_http.env, council_http.cli, council_http.calls
    budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
    run = [
        "council", "run", "--question", "Ship?", "--option", "A", "--option", "B",
        "--seat", "reader=aa-kimi/moonshot-v1-8k", "--seat", "critic=ab-deep/deepseek-chat",
        "--budget", budget, "--guarded-stream", "--max-rounds", "2", "--review-between-rounds",
    ]
    council_http.coordinate_cut.set()
    if cut == "provider-prefix":
        council_http.hold_prefix.set()
    else:
        # Hold only the journal publication of the target ballot. The actual toolchain,
        # SDK drain and SQLite financial settlement have already run in the child.
        exe = [
            *exe[:2],
            """
import asyncio
from pathlib import Path
from wairu.cli.main import main
from wairu.sessions.journal import JournalWriter

record = JournalWriter.record

async def hold(self, command, kind, body, **kwargs):
    if kind == "seat.returned" and body["record"]["seat"] == "reader":
        Path("after-settlement").touch()
        await asyncio.Future()
    return await record(self, command, kind, body, **kwargs)

JournalWriter.record = hold
main()
""",
            *exe[3:],
        ]
    child = subprocess.Popen(
        [*exe, *run], cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 25
        while True:
            reached = (
                council_http.prefix_seen.is_set() if cut == "provider-prefix"
                else (tmp_path / "after-settlement").exists()
            )
            if reached:
                break
            if child.poll() is not None:
                pytest.fail(child.stdout.read().decode())
            assert time.monotonic() < deadline, cut
            time.sleep(.02)
        [identity] = cli("council", "list")
        show = ["council", "show", identity["id"]]
        council = cli(*show)
        assert council["transport"] == "guarded-text-stream-v2"
        assert council["events"][0]["body"]["version"] == 12
        assert any(slot["seat"] == "reader" for slot in council["unconfirmed"])
        assert not any(
            event["kind"] == "seat.returned" and event["body"]["record"]["seat"] == "reader"
            for event in council["events"]
        )
        started = next(
            event["body"] for event in council["events"]
            if event["kind"] == "seat.started" and event["body"]["seat"] == "reader"
        )
        balance = cli("budget", "show", budget, "--attempts")
        [original] = [row for row in balance["attempts"] if row["owner"] == started["budget_owner"]]
        assert original["state"] == ("started" if cut == "provider-prefix" else "settled")
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)
        child.stdout.close()
        council_http.release_prefix.set()

    observed = cli(*show)
    retry = ["council", "resume", identity["id"]]
    sent_before_retry = len(calls)
    cli(*retry, error="unconfirmed")
    assert len(calls) == sent_before_retry
    recovered = cli(*retry, "--retry-unknown-at", str(observed["through_seq"]))
    assert recovered["status"] == "awaiting_owner" and recovered["votes"] == {"A": 1, "B": 1}
    assert recovered["transport"] == council["transport"]
    assert len(calls) == sent_before_retry + len(observed["unconfirmed"])
    east = [wire for path, wire in calls if "/east/" in path]
    assert len(east) == 2 and east[0] == east[1]
    assert all(wire["stream"] and wire["stream_options"] == {"include_usage": True} for _, wire in calls)
    reopened = cli("budget", "show", budget, "--attempts")
    [retained] = [row for row in reopened["attempts"] if row["id"] == original["id"]]
    assert retained == original
    [new] = [row for row in reopened["attempts"] if row["owner"] == original["owner"] + "/attempt/2"]
    assert new["state"] == "settled"
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    with journal.transaction() as db:
        tickets = db.execute(
            "SELECT generation,state FROM swarm_slots WHERE batch=? AND provider='aa-kimi' ORDER BY seq",
            (identity["id"],),
        ).fetchall()
    assert [row["state"] for row in tickets] == [
        "abandoned" if cut == "provider-prefix" else "completed", "completed",
    ]
    assert tickets[0]["generation"] < tickets[1]["generation"]
