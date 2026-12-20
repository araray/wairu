"""Drive the installed council picker and the native Kimi and DeepSeek clients over loopback."""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def council_http(tmp_path):
    pytest.importorskip("openai")
    pytest.importorskip("llmcore.routing.reservations")
    calls = []
    authorizations = []
    catalog = []
    estimates = []
    read_delay = []
    serving_models = []
    citation_quote = []
    training_replies = []
    hold_prefix = threading.Event()
    prefix_seen = threading.Event()
    release_prefix = threading.Event()
    coordinate_cut = threading.Event()
    peer_entered = threading.Event()
    hold_ballots = threading.Event()
    ballots_waiting = threading.Event()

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
            authorizations.append((self.path, self.headers.get("Authorization")))
            calls.append((self.path, wire))
            if east and read_delay:
                time.sleep(read_delay[0])
            if hold_ballots.is_set():
                if len(calls) >= 2:
                    ballots_waiting.set()
                release_prefix.wait(35)
                return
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
            if training_replies and '"artifact_excerpt":' in wire["messages"][-1]["content"]:
                ballot = training_replies.pop(0)
            if east and citation_quote:
                [source] = json.loads(wire["messages"][-1]["content"])["source_passages"]
                ballot["citations"] = [{"field": "rationale", "entry_id": source["entry_id"], "quote": citation_quote[0]}]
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
            completion = {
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
            try:
                self.send_json(completion)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if serving_models and self.path in {"/east/v1/models", "/west/v1/models"}:
                self.send_json({"object": "list", "data": serving_models})
            elif self.path == "/west/v1/models":
                catalog.append(self.headers.get("Authorization"))
                self.send_json({"object": "list", "data": [
                    {"id": "deepseek-team/reviewer-v2", "object": "model", "created": 1, "owned_by": "fixture"},
                ]})
            else:
                self.send_error(404)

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
            authorizations=authorizations, catalog=catalog,
            prefix_seen=prefix_seen, release_prefix=release_prefix, coordinate_cut=coordinate_cut,
            hold_ballots=hold_ballots, ballots_waiting=ballots_waiting,
            citation_quote=citation_quote,
            training_replies=training_replies,
            read_delay=read_delay, serving_models=serving_models,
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


def test_council_picker_sets_up_a_provider_from_an_unconfigured_chat(tmp_path, council_http, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    profile = tmp_path / "wairu.toml"
    east, west = profile.read_text().split("[providers.ab-deep]")
    profile.write_text(east + "[providers.ab-deep]" + west.replace("WAIRU_TEST_LOCAL_KEY", "WAIRU_COUNCIL_MISSING_KEY"))
    command = [sys.executable, "-B", "-c", (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r}); "
        "from tests.unit.test_provider_credentials import FakeKeyring; "
        "from wairu import credentials; from wairu.cli.main import main; "
        "vault = FakeKeyring(); credentials.SecretServiceKeyring = lambda: vault; main()"
    ), "--config", str(profile), "run", "--engine", "lite", "--tui-backend", "avui", "--provider", "offline-startup"]
    key = b"fixture-council-session-secret"
    authorization = "Bearer " + key.decode()
    log = tmp_path / "setup-terminal.log"
    down = b"\x1b[B"
    with Peer(command, council_http.env, tmp_path, 60, log) as peer:
        peer.terminal(b"Enter sends", b"Enter opens model picker")
        peer.send(b"/council\r")
        for marker, keys in (
            (b"Build a custom roster", b"\r"),
            (b"Add voting seat", b"\r"),
            (b"configured instance", b"aa-kimi\r"),
            (b"model on aa-kimi", b"\r"),
            (b"Name the seat", b"reader\r"),
            (b"Add voting seat", down + b"\r"),
            (b"configured instance", b"ab-deep\r"),
            (b"Keyring", b"\r"),
            (b"Enter session-only key for ab-deep", key + b"\r"),
            (b"model on ab-deep", b"Refresh\r"),
            (b"reviewer-v2", b"deepseek-team/reviewer-v2\r"),
            (b"Name the seat", b"critic\r"),
            (b"Use this roster", down * 3 + b"\r"),
            (b"enter question", b"\r"),
            (b"Decision question", b"Ship the parser?\r"),
            (b"Council brief", down + b"\r"),
            (b"decision option", b"A\r"),
            ("1 · A".encode(), down * 2 + b"\r"),
            (b"decision option", b"B\r"),
            ("2 · B".encode(), down * 5 + b"\r"),
        ):
            peer.terminal(marker)
            peer.send(keys)
        peer.terminal(b"Start recorded vote")
        assert not council_http.calls and council_http.cli("council", "list") == []
        assert council_http.catalog == [authorization]
        peer.send(down + b"\r")
        peer.terminal(b"Recommendation")
        peer.send(b"/model show\r")
        peer.terminal(b"Current route")
        peer.terminal(b"offline-startup")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    [entry] = council_http.cli("council", "list")
    report = council_http.cli("council", "show", entry["id"])
    assert report["votes"] == {"A": 1, "B": 1}
    assert [(row["instance"], row["model"]) for row in report["roster_preview"]["seats"]] == [
        ("aa-kimi", "moonshot-v1-8k"), ("ab-deep", "deepseek-team/reviewer-v2"),
    ]
    assert set(council_http.catalog) == {authorization}
    assert dict(council_http.authorizations)["/west/v1/chat/completions"] == authorization
    assert key not in log.read_bytes() and key not in profile.read_bytes()


def test_avui_council_uses_only_pools_without_a_chat_model(tmp_path, council_http, monkeypatch):
    pytest.importorskip("avui")
    require_metered_streams()
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.spending import BudgetLedger

    profile = tmp_path / "wairu.toml"
    profile.write_text(profile.read_text().replace('default_provider="aa-kimi"', 'default_provider="offline-startup"') + (
        '\n[routing.pools.east-pool]\ntargets=["aa-kimi:moonshot-v1-8k"]\n'
        '[routing.pools.west-pool]\ntargets=["ab-deep:deepseek-chat"]\n'
    ))
    budget = council_http.cli("budget", "create", "--usd", "1", "--max-output-tokens", "300")["budget_id"]
    command = [*council_http.exe, "run", "--engine", "lite", "--tui-backend", "avui", "--session", "owner"]
    down, enter = b"\x1b[B", b"\r"
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    ledger = BudgetLedger(journal, str(tmp_path))
    with Peer(command, council_http.env, tmp_path, 65, tmp_path / "pool-only-terminal.log", screen=True) as peer:
        peer.visible("No active model.")
        peer.send(b"/council pick\r")
        for marker, keys in (
            ("Build a custom roster", enter),
            ("Add voting seat", enter),
            ("Pool · east-pool", enter),
            ("Name the seat", b"reader\r"),
            ("Add voting seat", down + enter),
            ("Pool · west-pool", down + enter),
            ("Name the seat", b"critic\r"),
            ("Use this roster", down * 3 + enter),
            ("enter question", enter),
            ("Decision question", b"Ship the parser?\r"),
            ("Council brief", down + enter),
            ("decision option", b"A\r"),
            ("1 · A", down * 2 + enter),
            ("decision option", b"B\r"),
            ("2 · B", down * 4 + enter),
            ("Choose a workspace budget", enter),
            ("Transport · guarded text stream", down * 6 + enter),
        ):
            peer.visible(marker)
            peer.send(keys)
        peer.visible("Start recorded vote")
        assert not council_http.calls
        assert not journal.streams(str(tmp_path), "council")
        assert not ledger.status(budget, attempts=True)["attempts"]
        peer.send(down + enter)
        peer.visible("Recommendation")
        peer.send(b"/model show\r")
        peer.visible("Current route", "offline-startup")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=10) == 0

    [entry] = council_http.cli("council", "list")
    report = council_http.cli("council", "show", entry["id"])
    assert report["votes"] == {"A": 1, "B": 1}
    assert report["transport"] == "guarded-pool-stream-v1"
    assert [row["pool_name"] for row in report["roster_preview"]["seats"]] == ["east-pool", "west-pool"]
    assert len(council_http.calls) == 2 and all(body["stream"] for _, body in council_http.calls)
    balance = council_http.cli("budget", "show", budget, "--attempts")
    assert balance["held"] == 0
    assert sorted((row["quote"]["configured_instance"], row["state"]) for row in balance["attempts"]) == [
        ("aa-kimi", "settled"), ("ab-deep", "settled"),
    ]


def test_terminal_stages_one_council_retry_and_fences_a_changed_cursor(tmp_path, council_http, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.council_review import CouncilReview
    from wairu.sessions.journal import JournalWriter, SessionJournal

    command = [*council_http.exe, "run", "--engine", "lite", "--tui-backend", "avui", "--session", "owner"]
    opening = (b'/council run --question "Ship?" --option A --option B '
               b'--seat reader=aa-kimi/moonshot-v1-8k --seat critic=ab-deep/deepseek-chat '
               b'--max-rounds 2 --review-between-rounds\r')
    council_http.hold_ballots.set()
    try:
        with Peer(command, council_http.env, tmp_path, 50, tmp_path / "original.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(opening)
            assert council_http.ballots_waiting.wait(18)
            peer.kill()
    finally:
        council_http.hold_ballots.clear()
        council_http.release_prefix.set()

    [identity] = council_http.cli("council", "list")
    identifier = identity["id"]
    show = ("council", "show", identifier)
    observed = council_http.cli(*show)
    requests = {row["seat"]: row for row in observed["unconfirmed"]}
    assert set(requests) == {"reader", "critic"} and len(council_http.calls) == 2
    start = dict(council_http.calls)
    resume = f"/council resume {identifier}\r".encode()
    critic_index = next(i for i, row in enumerate(observed["unconfirmed"]) if row["seat"] == "critic")

    with Peer(command, council_http.env, tmp_path, 120, tmp_path / "recovery.log") as peer:
        peer.terminal(b"Enter sends")
        peer.send(resume)
        peer.terminal(b"Council request recovery")
        peer.send(b"\x1b[B" * critic_index + b"\r")
        peer.terminal(b"Council retry ready. Enter sends it.")
        assert len(council_http.calls) == 2 and council_http.cli(*show)["through_seq"] == observed["through_seq"]

        journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
        writer = JournalWriter(journal, str(tmp_path), "session/owner", "council", identifier)

        async def authorize_reader():
            with writer.claim():
                review = CouncilReview.read(writer)
                writer.tail = review.events[-1]["seq"]
                await review.authorize_retry(writer, None, observed["through_seq"], requests["reader"]["started_seq"])

        asyncio.run(authorize_reader())
        peer.send(b"\r")
        peer.terminal(b"Retry selection changed")
        assert len(council_http.calls) == 2

        peer.send(resume)
        peer.terminal(b"Continue authorized retry for reader")
        peer.send(b"\r")
        peer.terminal(b"Council retry ready. Enter sends it.")
        assert len(council_http.calls) == 2
        peer.send(b"\r")
        peer.terminal(b"critic \xc2\xb7 outcome unconfirmed")
        partial = council_http.cli(*show)
        assert partial["unconfirmed"] == [requests["critic"]]
        assert council_http.calls[2:] == [("/east/v1/chat/completions", start["/east/v1/chat/completions"])]

        peer.send(resume)
        peer.terminal(b"Retry critic")
        peer.send(b"\r")
        peer.terminal(b"Council retry ready. Enter sends it.")
        peer.send(b"\r")
        peer.terminal(b"Awaiting owner after round 1")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=15) == 0

    final = council_http.cli(*show)
    assert final["status"] == "awaiting_owner" and final["votes"] == {"A": 1, "B": 1}
    assert council_http.calls[3:] == [("/west/v1/chat/completions", start["/west/v1/chat/completions"])]


def test_terminal_edits_one_council_read_timeout(tmp_path, council_http, monkeypatch):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    profile = tmp_path / "wairu.toml"
    profile.write_text(
        profile.read_text()
        .replace('[llmcore]\n', '[llmcore]\nprovider_retry_max_attempts=1\n')
        .replace('type="kimi"', 'type="vllm"\ntransport="httpx"\ntimeout=1\nfallback_context_length=32768')
        .replace('type="deepseek"', 'type="vllm"\ntransport="httpx"\ntimeout=1\nfallback_context_length=32768')
    )
    council_http.serving_models.extend({"id": model, "root": model, "max_model_len": 32768}
                                       for model in ("moonshot-v1-8k", "deepseek-chat"))
    council_http.read_delay.append(2.5)
    command = [*council_http.exe, "run", "--engine", "lite", "--tui-backend", "avui", "--session", "owner"]
    opening = (b'/council run --question "Ship?" --option A --option B '
               b'--seat reader=aa-kimi/moonshot-v1-8k --seat critic=ab-deep/deepseek-chat '
               b'--hold-read-timeouts --prompt-ballots\r')

    with Peer(command, council_http.env, tmp_path, 100, tmp_path / "retry-timeout.terminal") as peer:
        peer.terminal(b"Enter sends")
        peer.send(opening)
        peer.terminal(b"provider read timed out")
        [entry] = council_http.cli("council", "list")
        identifier = entry["id"]
        show = ("council", "show", identifier)
        observed = council_http.cli(*show)
        [request] = observed["unconfirmed"]
        assert request["seat"] == "reader" and len(council_http.calls) == 2
        before = dict(council_http.calls)

        peer.send(f"/council resume {identifier}\r".encode())
        peer.terminal(b"Extend HTTP read timeout for reader")
        peer.send(b"\x1b[B\r")
        peer.terminal(b"Read timeout in seconds")
        peer.send(b"0\r")
        peer.terminal(b"positive whole number of seconds")
        peer.send(b"\x1b")
        peer.terminal(b"Extend HTTP read timeout for reader")
        assert len(council_http.calls) == 2
        peer.send(b"\r")
        peer.terminal(b"Read timeout in seconds")
        peer.send(b"8\r")
        peer.terminal(b"Council retry ready. Enter sends it.")
        assert len(council_http.calls) == 2 and council_http.cli(*show)["through_seq"] == observed["through_seq"]
        peer.send(b"\r")
        peer.terminal(b"Recommendation")
        peer.send(b"/quit\r")
        assert peer.process.wait(timeout=15) == 0

    final = council_http.cli(*show)
    assert final["votes"] == {"A": 1, "B": 1}
    assert council_http.calls[2:] == [("/east/v1/chat/completions", before["/east/v1/chat/completions"])]
    timeline = council_http.cli("council", "timeline", identifier)
    [retry] = [event for event in timeline["events"] if event.get("attempt") == 2 and event["kind"] == "seat.started"]
    assert retry["http_read_timeout"] == 8 and retry["prior_start_sequence"] == request["started_seq"]


def test_terminal_stages_the_saved_timeout_after_authorization():
    pytest.importorskip("avui")
    from wairu.tui.council_retry_view import CouncilRetryView

    staged = []
    view = CouncilRetryView({
        "council_id": "a" * 32, "through_seq": 7, "events": [], "unconfirmed": [],
        "authorized_retry": {"through_seq": 6, "http_read_timeout": 8,
                             "request": {"seat": "reader", "started_seq": 4, "attempt": 1}},
    }, staged.append)
    assert view.selection.activate_cursor()
    assert staged == [f"/council resume {'a' * 32} --retry-unknown-at 6 --retry-request 4 --retry-read-timeout 8"]


@pytest.mark.asyncio
@pytest.mark.parametrize("unknown_peer", [False, True])
async def test_terminal_recovers_an_accepted_council_response_before_offering_a_retry(monkeypatch, unknown_peer):
    from wairu.cli.commands import council

    calls = []
    unknown = [{"seat": "peer", "started_seq": 4, "attempt": 1}] if unknown_peer else []

    async def resume_options(*, review_unknown=False, **options):
        calls.append((options["council_id"], review_unknown))
        if review_unknown:
            return {"status": "incomplete", "unconfirmed": [{"openai_response_accepted": True}, *unknown]}
        return {"status": "incomplete", "unconfirmed": unknown} if unknown_peer else {"status": "closed"}

    def retry_review(report):
        assert unknown_peer and report["unconfirmed"] == unknown
        return "retry peer"

    monkeypatch.setattr(council, "resume_options", resume_options)
    monkeypatch.setattr(council, "format_memo", lambda report: report["status"])
    identifier = "a" * 32
    response = await council.council_command(SimpleNamespace(), f"resume {identifier}", on_retry_review=retry_review)
    assert response == ("retry peer" if unknown_peer else "closed")
    assert calls == [(identifier, True), (identifier, False)]


@pytest.mark.parametrize(("source", "drift"), [
    ("picker", "none"), ("picker", "before-preview"), ("picker", "after-preview"),
    ("tasks", "none"), ("tasks", "before-preview"), ("tasks", "sibling-after-preview"), ("tasks", "budget"),
    ("batch", "saved-after-preview"), ("watch", "saved-after-preview"), ("search", "saved-after-preview"),
    ("ask", "saved-after-preview"), ("ask", "budget"),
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

    items = ["private task Alpha", "private task Beta", "private task Gamma"]
    if source in {"batch", "watch"}:
        items.append("private task Delta")
    if source == "watch":
        items.append("private task Empty")
    append("batch.opened", {"version": 1, "session_id": "worker-parent", "description": "Check records",
                            "items": items,
                            "prompt_template": "Review {{item}}", **({"budget_id": budget} if budget else {})})
    choose_all = source == "ask" and drift == "budget"
    complete(1, "Original rollback finding.")
    complete(2, "   " if choose_all else "Compatibility finding.")
    if drift != "sibling-after-preview":
        if choose_all:
            append("member.started", {"ordinal": 3})
            append("member.result", {"ordinal": 3, "result": {"ok": False, "error": "Private failure detail."}})
        else:
            complete(3, "Third completed finding." if source in {"batch", "watch"} else "Unselected finding.")
        if source in {"batch", "watch"}:
            append("member.started", {"ordinal": 4})
            append("member.result", {"ordinal": 4, "result": {"ok": False, "error": "Private failure detail."}})
        if source == "watch":
            complete(5, "   ")
        append("batch.closed", {"state": "completed"})
    initial_sequences = result_sequences.copy()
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
        if drift in {"after-preview", "saved-after-preview"}:
            move_worker()
        elif drift == "sibling-after-preview":
            complete(3, "Unselected finding.")
            append("batch.closed", {"state": "completed"})
        return down + enter

    if source == "ask":
        command = (f'/council ask --question "Which path should we pick?" --option A --option B --preset pair '
                   f'--swarm-evidence {batch}' + ("" if choose_all else " --member 1"))
        actions = [(b"Enter sends", command.encode() + enter)]
    elif source == "tasks":
        actions = [
            (b"Enter sends", b"/tasks\r"), (b"Esc chat", enter), (b"v council", down + enter),
            (b"Original rollback finding.", b"v"),
        ]
    elif source == "batch":
        actions = [
            (b"Enter sends", b"/swarm\r"), (b"Enter opens", enter), (b"3 completed findings", b"v"),
            (b"Return to swarm roster", b"\x1b"), (b"3 completed findings", b"v"),
        ]
    elif source == "watch":
        actions = [
            (b"Enter sends", f"/swarm watch {batch}\r".encode()), (b"v Council", b"v"),
            (b"Return to swarm roster", b"\x1b"), (b"v Council", b"v"),
        ]
    elif source == "search":
        actions = [
            (b"Enter sends", b"/swarm find rollback finding\r"), (b"Enter reads result", enter),
            ((b"Original rollback finding.", b"v Council"), b"v"),
            (b"Return to saved result", b"\x1b"), (b"Original rollback finding.", b"v"),
        ]
    else:
        actions = [(b"Enter sends", b"/council\r")]
    if source != "ask":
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
    selected_count = {"picker": b"2 selected", "batch": b"3 selected", "watch": b"3 selected"}.get(source, b"1 selected")
    if source != "ask":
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
    elif source in {"batch", "watch"}:
        generations.extend((1, 1))
        expected_findings.update(("Compatibility finding.", "Third completed finding."))
        result_sequences = initial_sequences
    elif source in {"search", "ask"}:
        result_sequences = initial_sequences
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
    hidden = (batch, "private task", "private-review-route", "Unselected finding.", "Private failure detail.")
    assert all(value not in json.dumps(council_http.estimates) for value in hidden)
    for _, wire in council_http.calls:
        brief = wire["messages"][-1]["content"]
        findings = json.loads(brief)["review_evidence"]["findings"]
        assert {row["summary"] for row in findings} == expected_findings
        assert all(row.keys() == {"id", "summary"} for row in findings)
        assert all(value not in brief for value in hidden)


@pytest.mark.parametrize("selection", ["single", "comparison", "cross-batch", "cross-search"])
def test_terminal_council_pins_saved_generations_after_another_retry(tmp_path, council_http, selection):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.journal import SessionJournal

    with (tmp_path / "wairu.toml").open("a") as profile:
        profile.write('\n[wairu.council.presets.pair]\nrevision=1\n'
                      'seats=["reader=aa-kimi/moonshot-v1-8k","critic=ab-deep/deepseek-chat"]\n')
    batch = "c" * 32
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    scope = {"stream": batch, "category": "swarm", "workspace": str(tmp_path), "parent": "worker-parent"}
    tail = 0

    def append(kind, body):
        nonlocal tail
        tail = journal.append(**scope, expected_tail=tail, command=str(tail), kind=kind, body=body)
        return tail

    def settle(generation, summary):
        if generation > 1:
            append("batch.resumed", {"generation": generation, "ordinals": [1]})
        append("member.started", {"ordinal": 1})
        sequence = append("member.result", {"ordinal": 1, "result": {"ok": True, "summary": summary}})
        append("batch.closed", {"state": "completed"})
        return sequence

    append("batch.opened", {"version": 1, "session_id": "worker-parent", "description": "Review both revisions",
                            "items": ["Private reviewer assignment"]})
    older = "The original review favors a staged rollout."
    newer = "The later review favors switching immediately."
    expected_receipts = [settle(1, older), settle(2, newer)]
    latest = "This report arrived after the comparison."
    down, enter = b"\x1b[B", b"\r"
    second_batch = "e" * 32
    cross_batch = selection in {"cross-batch", "cross-search"}
    if cross_batch:
        for sequence, (kind, body) in enumerate((
            ("batch.opened", {"version": 1, "session_id": "worker-parent", "description": "Another review",
                              "items": ["Private parallel assignment"]}),
            ("member.started", {"ordinal": 1}),
            ("member.result", {"ordinal": 1, "result": {"ok": True, "summary": newer}}),
            ("batch.closed", {"state": "completed"}),
        )):
            journal.append(**{**scope, "stream": second_batch}, expected_tail=sequence, command=str(sequence),
                           kind=kind, body=body)
        expected_receipts[1] = 3

    def vote():
        assert not council_http.calls and not council_http.estimates
        assert council_http.cli("council", "list") == []
        settle(3, latest)
        return down + enter

    actions = [
        (b"Enter sends", b"/tasks\r"), (b"Esc chat", enter),
        (b"d compare", down + b"o"),
    ]
    if selection == "cross-search":
        actions = [
            (b"Enter sends", b"/swarm find review\r"), (b"Enter reads result", b" "),
            (b"1 marked", down * 2 + b" "), ((b"[x]", b"original review"), b"v"),
            (b"Return to swarm findings", b"\x1b"), (b"Enter reads result", b"v"),
        ]
    elif selection == "single":
        expected_receipts = expected_receipts[:1]
        actions.extend([
            (newer.encode(), b"["), (b"original review", b"v"),
            (b"Return to saved result", b"\x1b"),
            (b"original review", b"v"),
        ])
    else:
        actions.extend([
            (newer.encode(), b"d"), (b"Pinned 1@2", b"["),
            (b"original review", b"d"), (b"Compare swarm reports", b"v"),
        ])
    actions.extend([
        (b"Preset", enter), (b"enter question", enter),
        (b"Decision question", b"Which rollout should we use?\r"), (b"Council brief", down + enter),
        (b"Decision option", b"A\r"), (b"Council brief", down * 2 + enter),
        (b"Decision option", b"B\r"), (f"{len(expected_receipts)} selected".encode(), down * 5 + enter),
        (b"Start recorded vote", vote), (b"Recommendation", b"/quit\r"),
    ])
    if selection == "cross-batch":
        command = (f'/council ask --question "Which rollout should we use?" --option A --option B --preset pair '
                   f'--finding {batch}:1@1 --finding {second_batch}:1@1')
        actions = [
            (b"Enter sends", command.encode() + enter),
            (b"Inspect selected findings", down * 2 + enter),
            (b"Clear selected findings", enter),
            (older.encode(), down * 2 + enter),
            (b"Council brief", down * 5 + enter),
            (b"Start recorded vote", vote),
            (b"Recommendation", b"/quit\r"),
        ]
    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k", "--session", "worker-parent"],
        council_http.env, actions, cwd=tmp_path, dimensions=(28, 95), line_input=False,
    )

    [record] = council_http.cli("council", "list")
    memo = council_http.cli("council", "show", record["id"])
    blind = memo["blind_swarm"]
    if cross_batch:
        assert blind["sources"] == [{"batch_id": source, "through_seq": sequence}
                                    for source, sequence in zip((batch, second_batch), expected_receipts, strict=True)]
        positions = [(batch, 1), (second_batch, 1)]
    else:
        assert blind["through_seq"] == expected_receipts[-1]
        positions = [(batch, generation) for generation in range(1, len(expected_receipts) + 1)]
    assert [(row["id"], row["generation"], row["result_sequence"]) for row in blind["members"]] == [
        (f"{source}/1@{generation}", generation, sequence)
        for (source, generation), sequence in zip(positions, expected_receipts, strict=True)
    ]
    assert len(council_http.calls) == 2
    for _, wire in council_http.calls:
        text = wire["messages"][-1]["content"]
        assert all(value not in text for value in (
            batch, second_batch, latest, "Private reviewer assignment", "Private parallel assignment",
        ))
        findings = json.loads(text)["review_evidence"]["findings"]
        assert {row["summary"] for row in findings} == ({older} if selection == "single" else {older, newer})
        assert {row["id"] for row in findings} == {row["finding_id"] for row in blind["members"]}


@pytest.mark.parametrize("sources", [True, False], ids=["evidence", "roster"])
def test_council_preview_draft_keeps_explicit_disabled_options(tmp_path, council_http, monkeypatch, sources):
    pytest.importorskip("avui")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.journal import SessionJournal

    (tmp_path / "source.txt").write_text("Keep rollback available.\n")
    with (tmp_path / "wairu.toml").open("a") as profile:
        profile.write('\n[wairu.council]\ncontext_preflight=true\nstructured_ballots=true\ncount_reasoning_tokens=true\n')
    command = [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite",
               "--provider", "aa-kimi", "--model", "moonshot-v1-8k"]
    prompt = (
        b'/council run --question "Which migration preserves rollback?" --option A --option B '
        b'--seat reader=aa-kimi:moonshot-v1-8k --seat critic=ab-deep:deepseek-chat '
        b'--record --preview-roster '
        b'--no-context-preflight --prompt-ballots --separate-reasoning-tokens'
    )
    if sources:
        prompt += b" --source-workspace --cite reader=source.txt:1-1"
    with Peer(command, council_http.env, tmp_path, 45, tmp_path / "reviewed-council.log") as peer:
        peer.terminal(b"Enter sends")
        peer.send(b"\x1b[200~" + prompt + b"\x1b[201~\r")
        peer.terminal(b"Council evidence preview" if sources else b"Council roster preview")
        peer.terminal(b"Prompted ballots")
        peer.terminal(b"Separate reasoning where supported")
        peer.terminal(b"Context preflight disabled")
        peer.terminal(b"Pinned council draft ready")
        assert not council_http.calls and not council_http.estimates
        peer.send(b"\r")
        result = peer.terminal(b"Recommendation", b"Preview the roster again", b"Council command failed")
        assert result == b"Recommendation"

    assert len(council_http.calls) == 2
    workspace = str(tmp_path.resolve())
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    [council] = journal.streams(workspace, "council")
    opened, *_ = journal.events(workspace, "council", council["id"])
    generation = opened["body"]["generation_policy"]
    assert generation["context_preflight"] is False and generation["count_reasoning_tokens"] is False
    assert not generation.get("structured_ballots")
    reader = next(wire for path, wire in council_http.calls if path.startswith("/east/"))
    assert reader.get("response_format", {}).get("type") != "json_schema"
    passages = json.loads(reader["messages"][-1]["content"]).get("source_passages", [])
    assert [entry["text"].rstrip("\n") for entry in passages] == (["Keep rollback available."] if sources else [])


def test_code_search_receipt_pins_the_exact_council_passage_and_its_seat(tmp_path, council_http):
    pytest.importorskip("semantiscan.indexing.passage_stream")
    from wairu.sessions.code_search_receipt import verify_code_search_receipt

    source = tmp_path / "source.py"
    original = ("PRIVATE PREFIX " + "é" * 750 + " reviewedSymbol = 9\r\n").encode()
    source.write_bytes(original)
    receipt = tmp_path / "search receipt.json"
    result = council_http.cli("index", "search", "reviewedSymbol", "--strategy", "lexical", "--receipt", str(receipt))
    digest = result["receipt"]["sha256"]
    [hit] = verify_code_search_receipt(receipt, expect=digest)["hits"]
    assert hit["locator"]["start_column"] > 0 and "PRIVATE PREFIX" not in hit["excerpt"]
    args = (
        "council", "run", "--question", "Should the change ship?", "--option", "A", "--option", "B",
        "--seat", "reader=aa-kimi/moonshot-v1-8k", "--seat", "critic=ab-deep/deepseek-chat",
        "--cite-receipt", f"reader={receipt}#1",
    )
    preview = council_http.cli(*args, "--preview-roster")["evidence_preview"]
    [entry] = preview["sources"]["seats"]["reader"]
    assert preview["sources"]["code_receipts"] == {"reader": {entry: [{"sha256": digest, "rank": 1}]}}
    assert not council_http.calls
    source.write_bytes(original + b"# changed since preview\n")
    council_http.cli(*args, "--expect-evidence", preview["sha256"], error="Search receipt hit #1")
    assert not council_http.calls
    source.write_bytes(original)
    trace = tmp_path / "receipt-council.jsonl"
    memo = council_http.cli(*args, "--expect-evidence", preview["sha256"],
                            "--trace-file", str(trace), "--trace-context", "--trace-http")
    assert len(council_http.calls) == 2
    reader = next(wire for path, wire in council_http.calls if path.startswith("/east/"))
    critic = next(wire for path, wire in council_http.calls if path.startswith("/west/"))
    [passage] = json.loads(reader["messages"][-1]["content"])["source_passages"]
    assert passage["text"] == hit["excerpt"] and "PRIVATE PREFIX" not in json.dumps(reader)
    assert "reviewedSymbol" not in json.dumps(critic) and digest not in json.dumps(reader)
    receipt.unlink()
    archived = council_http.cli("council", "inspect", memo["council_id"], "--sealed-sources", "--json")
    rows = [row for row in archived["rows"] if row.get("code_receipts")]
    assert rows and all(row["seat"] == "reader" and row["code_receipts"] == [{"sha256": digest, "rank": 1}]
                        for row in rows)
    inputs = [council_http.cli("trace", "inputs", str(trace), number, "--sources") for number in ("1", "2")]
    by_seat = {row["local_sources"]["participant"]: row for row in inputs}
    rank = [{"ordinal": 1, "rank_count": 1, "ranks": [1]}]
    reader = by_seat["reader"]
    assert reader["code_search_ranks"] == reader["local_sources"]["code_search_ranks"] == rank
    assert reader["wire_exchanges"][0]["passages"] == [{"status": "matched", "position": 1}]
    assert "code_search_ranks" not in by_seat["critic"] and digest not in trace.read_text()
    share = tmp_path / "shareable.jsonl"
    council_http.cli("trace", "export", str(trace), "--profile", "shareable", "--output", str(share))
    assert "code_search_ranks" not in share.read_text()

    trace_rows = [json.loads(line) for line in trace.read_text().splitlines()]
    [rank_event] = [row for row in trace_rows if "code_search_ranks" in row]
    rank_event["code_search_ranks"][0]["ranks"] = [2]
    changed_trace = tmp_path / "changed.jsonl"
    changed_trace.write_text("".join(json.dumps(row) + "\n" for row in trace_rows))
    council_http.cli("trace", "inputs", str(changed_trace), str(reader["provider_attempt_number"]), "--sources",
                     error="The trace code search ranks differ")
    assert len(council_http.calls) == 2


def test_terminal_grants_both_sides_of_a_swarm_research_finding_to_one_seat(tmp_path, council_http):
    import hashlib

    pytest.importorskip("avui")
    from benchmarks import replacement as fixture
    from tests.unit.test_avui_app import run_terminal_case
    from tests.unit.test_council_research import CLAIM_QUOTES, archive_finding
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.swarm_submissions import operator_parent

    root = tmp_path / "research-archive"
    owner = operator_parent(str(tmp_path.resolve()))
    archive = root / hashlib.sha256(owner.encode()).hexdigest()
    saved = asyncio.run(archive_finding(archive))
    claim = saved["claim"]["claim_id"]

    class ResearchReader:
        def __init__(self):
            self.requests, self.failures = [], []
            self.lock = threading.Lock()

        def answer(self, body):
            if feedback := fixture.native_feedback(body["messages"], "finding"):
                assert json.loads(feedback[-1][1])["claim"]["status"] == "contested"
                return "Checked both sources. GOAL_COMPLETE"
            return "finding", "research_read_claim", {"job_id": saved["job_id"], "claim_id": claim}

    with fixture.serve(model := ResearchReader()) as endpoint:
        with (tmp_path / "wairu.toml").open("a") as profile:
            profile.write(
                f'\n[providers.research-fixture]\ntype="deepseek"\nbase_url="{endpoint}/v1"\n'
                'api_key_env_var="WAIRU_TEST_LOCAL_KEY"\ndefault_model="deepseek-flash"\nthinking="disabled"\n'
                f'\n[wairu.research]\nhost_store_dir={json.dumps(str(root))}\n'
                '\n[wairu.subagents]\nresearch_tools=["research_read_claim"]\n'
                '\n[wairu.council.presets.pair]\nrevision=1\n'
                'seats=["reader=aa-kimi/moonshot-v1-8k","critic=ab-deep/deepseek-chat"]\n'
            )
        batch = council_http.cli("swarm", "run", "--task", "Open the archived evidence.",
                                "--model", f"research-fixture:{fixture.MODEL}")
        assert batch["state"] == "completed" and len(model.requests) == 2 and not model.failures
    batch_id = batch["batch_id"]
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    journal.append(
        workspace=str(tmp_path.resolve()), parent="another-conversation", category="swarm", stream="f" * 32,
        expected_tail=0, command="open", kind="batch.opened",
        body={"description": "Private conversation batch", "items": ["Unrelated"]},
    )
    down, enter = b"\x1b[B", b"\r"
    detached = root.with_name("detached-archive")

    def detach():
        assert not council_http.calls and not council_http.estimates
        root.rename(detached)
        return down + enter

    def restore():
        assert not council_http.calls and not council_http.estimates
        assert not journal.streams(str(tmp_path.resolve()), "council")
        detached.rename(root)
        return down * 5 + enter

    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k"],
        council_http.env, [
            (b"Enter sends", b"/council\r"), (b"Preset", enter),
            (b"enter question", enter), (b"Decision question", b"Which SSO path should we take?\r"),
            (b"Council brief", down + enter), (b"Decision option", b"A\r"),
            (b"Council brief", down * 2 + enter), (b"Decision option", b"B\r"),
            (b"Research findings", down * 11 + enter), (b"Browse operator swarms", enter),
            (batch_id.encode(), enter), (f"finding {claim[:12]}".encode(), enter),
            (b"Review receipt", enter),
            (tuple(quote.encode() for quote in CLAIM_QUOTES.values()), enter),
            (b"Grant to reader", enter), (b"Remove grant from reader", down * 2 + enter),
            (b"Remove grant to reader", down * 2 + enter), (b"1 selected", down * 5 + enter),
            (b"Start recorded vote", detach), (b"The original research archive is unavailable", restore),
            (b"Start recorded vote", down + enter), (b"Recommendation", b"/quit\r"),
        ], cwd=tmp_path, dimensions=(30, 110), line_input=False,
    )
    assert len(council_http.calls) == 2
    reader = next(wire for path, wire in council_http.calls if path.startswith("/east/"))
    critic = next(wire for path, wire in council_http.calls if path.startswith("/west/"))
    sources = json.loads(reader["messages"][-1]["content"])["source_passages"]
    assert {row["text"] for row in sources} == set(CLAIM_QUOTES.values())
    assert claim not in json.dumps(critic)
    assert all(quote not in json.dumps(critic) for quote in CLAIM_QUOTES.values())
    [stream] = journal.streams(str(tmp_path.resolve()), "council")
    export = council_http.cli("council", "inspect", stream["id"], "--sealed-sources", "--json")
    (tmp_path / "verified-research-grants.json").write_text(json.dumps(export, indent=2))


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


def test_avui_asks_a_saved_council_using_a_frozen_file_brief(tmp_path, council_http):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    with (tmp_path / "wairu.toml").open("a") as profile:
        profile.write('\n[wairu.council.presets.pair]\nrevision=1\n'
                      'seats=["reader=aa-kimi/moonshot-v1-8k","critic=ab-deep/deepseek-chat"]\n')
    source = tmp_path / "decision brief.md"
    question = "Should we stage the rollout?\n\nRetain the existing fallback for one release."
    source.write_text(question + "\n")
    down, enter = b"\x1b[B", b"\r"

    def preview():
        assert not council_http.calls
        source.write_text("Changed after opening the draft.\n")
        return down * 5 + enter

    def vote():
        assert not council_http.calls and council_http.cli("council", "list") == []
        return down + enter

    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k"],
        council_http.env,
        [
            (b"Enter sends", b'/council ask --question-file "decision brief.md" --option A --option B --preset pair\r'),
            ((b"Council brief", b"Should we stage the rollout?", b"Preview council"), preview),
            ((b"Start recorded vote", b"Retain the existing fallback for one release."), vote),
            (b"Recommendation", b"/quit\r"),
        ],
        cwd=tmp_path, dimensions=(32, 120), line_input=False,
    )
    assert len(council_http.calls) == 2
    for _, wire in council_http.calls:
        brief = json.loads(wire["messages"][-1]["content"])
        assert brief["question"] == question and brief["options"] == ["A", "B"]
    [row] = council_http.cli("council", "list")
    memo = council_http.cli("council", "show", row["id"])
    assert memo["preset"]["name"] == "pair" and memo["votes"] == {"A": 1, "B": 1}


def test_avui_stages_a_fifty_round_council_from_a_saved_swarm_receipt(tmp_path, council_http):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.journal import SessionJournal

    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    batch = "b" * 32
    scope = {"stream": batch, "workspace": str(tmp_path), "parent": "fixture", "category": "swarm"}
    summary = "Keep the previous implementation until the migration check passes."
    for sequence, (kind, body) in enumerate((
        ("batch.opened", {"version": 1, "session_id": "fixture", "description": "Files to inspect",
                          "items": ["Private worker assignment"]}),
        ("member.started", {"ordinal": 1}),
        ("member.result", {"ordinal": 1, "result": {"ok": True, "summary": summary}}),
        ("batch.closed", {"state": "completed"}),
    )):
        journal.append(**scope, expected_tail=sequence, command=str(sequence), kind=kind, body=body)

    command = (f"/council ask --question 'Which rollout?' --option A --option B --finding {batch}:1@1#3 "
               "--max-rounds 50 --review-between-rounds")
    down, enter = b"\x1b[B", b"\r"

    def vote():
        assert not council_http.calls
        assert council_http.cli("council", "list") == []
        return down + enter

    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k"],
        council_http.env,
        [
            (b"Enter sends", command.encode() + enter),
            ((b"Council seats", b"Rounds \xc2\xb7 50"), enter),
            (b"aa-kimi", enter),
            (b"model on", enter),
            (b"Name the seat", b"reader\r"),
            (b"Add voting seat", down + enter),
            (b"ab-deep", down + enter),
            (b"model on", enter),
            (b"Choose effort", enter),
            (b"Name the seat", b"critic\r"),
            (b"Use this roster", down * 3 + enter),
            ((b"Which rollout?", b"pause for owner"), down * 6 + enter),
            ((b"Start recorded vote", b"50 round(s)"), vote),
            (b"Awaiting owner after round 1", b"/quit\r"),
        ],
        cwd=tmp_path, dimensions=(45, 132), line_input=False,
    )
    [row] = council_http.cli("council", "list")
    events = list(journal.replay(str(tmp_path), "council", row["id"]))
    opening = events[0]["body"]
    assert opening["round_limit"] == 50 and opening["pause_between_rounds"] is True
    [finding] = opening["blind_swarm"]["members"]
    assert (finding["generation"], finding["result_sequence"]) == (1, 3)
    assert [event["body"]["round"] for event in events if event["kind"] == "round.sealed"] == [1]
    assert len(council_http.calls) == 2
    for _, wire in council_http.calls:
        content = wire["messages"][-1]["content"]
        assert "Private worker assignment" not in content and batch not in content
        assert [finding["summary"] for finding in json.loads(content)["review_evidence"]["findings"]] == [summary]


def test_avui_applies_the_profile_round_ceiling_before_preview(tmp_path, council_http):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    with (tmp_path / "wairu.toml").open("a") as profile:
        seats = 'seats=["reader=aa-kimi/moonshot-v1-8k","critic=ab-deep/deepseek-chat"]\n'
        profile.write('\n[wairu.council]\nmax_rounds=2\n'
                      f'[wairu.council.presets.prior]\nrevision=1\nmax_rounds=3\n{seats}'
                      f'[wairu.council.presets.once]\nrevision=1\n{seats}')
    down, enter = b"\x1b[B", b"\r"
    prefix = b"/council ask --question Q --option A --option B "
    error = b"This profile allows up to 2 council rounds"
    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k"],
        council_http.env,
        [
            (b"Enter sends", prefix + b"--max-rounds 3\r"),
            (error, prefix + b"--preset prior\r"),
            ((b"Council brief", b"Preview council"), down * 6 + enter),
            (error, b"\x1b"),
            (b"Enter sends", prefix + b"--preset once --review-between-rounds\r"),
            ((b"Council brief", b"pause for owner"), down * 6 + enter),
            (b"Review between rounds requires at least two rounds", b"\x1b"),
            (b"Enter sends", b"/quit\r"),
        ],
        cwd=tmp_path, dimensions=(32, 120), line_input=False,
    )
    assert not council_http.calls
    assert council_http.cli("council", "list") == []


def test_terminal_browses_council_memos_and_adds_one_to_an_existing_draft(tmp_path, council_http):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from tests.unit.test_council_memo import decision
    from wairu.sessions.journal import JournalWriter, SessionJournal

    workspace = str(tmp_path.resolve())
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")

    def served_decision(question, revision, *, carry=None):
        ballot = decision(question, revision, carry=carry)
        ballot["seats"][1]["resolved"] = "provider-private:model-author"
        ballot["seats"][2]["resolved"] = "provider-private:model-maintainer"
        ballot["support"] = {ballot["recommendation"]: {"distinct_routes": 2, "distinct_model_identities": 2}}
        return ballot

    async def seal():
        older = None
        for parent, question in (("owner", "Older review question"), ("owner", "Newer review question"),
                                 ("peer", "Another conversation question")):
            writer = JournalWriter(journal, workspace, parent, "council")
            ballot = served_decision(question, 1)
            if question == "Older review question":
                ballot["seats"][1]["ballot"]["strongest_objection"] = "Earlier author objection"
            await writer.record("open", "council.opened", {"conversation_id": parent, "question": question,
                                "roster": [{"seat": row["seat"]} for row in ballot["seats"]]})
            if question == "Older review question":
                reviewer = ballot["seats"][0]
                await writer.record("review-start", "seat.started", {"round": 1, "seat": reviewer["seat"]})
                await writer.record("review-return", "seat.returned", {"round": 1, "record": reviewer})
            first_seal = await writer.record("seal", "round.sealed", {"round": 1, "decision": ballot})
            rounds = [ballot]
            if question == "Older review question":
                older = writer.id
                revised = served_decision(question, 2, carry=1)
                revised["seats"][1]["ballot"]["strongest_objection"] = "Latest rollout objection"
                reviewer = revised["seats"][0]
                reviewer["carried_from"]["seal_seq"] = first_seal
                await writer.record("carry", "seat.carried", {"round": 2, "brief_revision": 2, "record": reviewer})
                await writer.record("seal-2", "round.sealed", {"round": 2, "decision": revised})
                rounds.append(revised)
            await writer.record("close", "council.closed", {**rounds[-1], "council_id": writer.id, "rounds": rounds})
        return older

    older = asyncio.run(seal())
    exported = council_http.cli("council", "ballots", older, "author-private", "--json")
    assert exported["round"] == 2 and exported["seal_seq"] == 6
    assert [vote["label"] for vote in exported["seats"]] == ["author-private"]
    assert exported["recommendation_sensitivity"]["minimum_omitted_seats"] == 1
    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite", "--session", "owner"],
        council_http.env,
        [
            (b"Enter sends", b"/council history --workspace\r"),
            (b"Another conversation question", b"\x1b"),
            (b"Enter sends", b"Which verifier should I use?\x1b[15~"),
            (b"Council history", b"\x1b[B\r"),
            ((b"Tab to scroll memo", b"Older review question"), b"\x1b[F\x1b[A\r"),
            ((b"ballots \xc2\xb7 round 2/2", b"Recommendation sensitivity", b"Carried from round 1", b"source seal #4"),
             b"\x1b[B\r"),
            (b"Latest rollout objection", b"["),
            (b"Earlier author", b"\x1b"),
            (b"Tab to scroll memo", b"\r"),
            (b"Council discussion added to the draft", b"\x1b[1;5H"),
            ((b"Which verifier should I use?", b"Saved council"), b"\x11"),
        ],
        cwd=tmp_path, dimensions=(32, 120), line_input=False,
    )
    assert council_http.calls == []


def test_terminal_reuses_a_recorded_roster_with_a_fresh_brief(tmp_path, council_http):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    council_http.cli(
        "council", "run", "--record", "--question", "Old rollout question",
        "--option", "A", "--option", "B", "--option", "C", "--order", "fixed", "--knowledge", "latest",
        "--seat", "critic=ab-deep:deepseek-chat", "--seat", "reader=aa-kimi:moonshot-v1-8k",
    )
    [old] = council_http.cli("council", "list")
    council_http.calls.clear()
    down, enter = b"\x1b[B", b"\r"

    def start():
        assert not council_http.calls
        assert council_http.cli("council", "list") == [old]
        return down + enter

    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k"],
        council_http.env,
        [
            (b"Enter sends", b"/council history --workspace\r"),
            (b"Old rollout question", enter),
            (b"roster for a new question", down + enter),
            (b"enter question", enter),
            (b"Decision question", b"New rollout question\r"),
            (b"Council brief", down + enter),
            (b"Decision option", b"B\r"),
            (b"Council brief", down * 2 + enter),
            (b"Decision option", b"A\r"),
            (b"Council brief", down * 5 + enter),
            ((b"Review council", b"Start recorded vote"), start),
            (b"Recommendation", b"/quit\r"),
        ],
        cwd=tmp_path, dimensions=(32, 120), line_input=False,
    )
    assert [path for path, _ in council_http.calls] == ["/west/v1/chat/completions", "/east/v1/chat/completions"]
    for _, wire in council_http.calls:
        brief = json.loads(wire["messages"][-1]["content"])
        assert brief["question"] == "New rollout question" and brief["options"] == ["B", "A"]
    [new, original] = council_http.cli("council", "list")
    assert original == old
    memo = council_http.cli("council", "show", new["id"])
    assert (memo["order"], memo["knowledge"]) == ("fixed", "latest")


def test_terminal_uses_the_unsent_chat_draft_with_the_last_council_roster(tmp_path, council_http):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    from wairu.sessions.council_history import read_council_decision_page
    from wairu.sessions.journal import SessionJournal

    opening = (
        b'/council run --record --question "Earlier decision" --option A --option B '
        b'--order fixed --knowledge latest --seat critic=ab-deep:deepseek-chat '
        b'--seat reader=aa-kimi:moonshot-v1-8k\r'
    )
    question = b"Should we keep 'fallback'?"
    f3, down, enter = b"\x1bOR", b"\x1b[B", b"\r"
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")

    def start_vote():
        assert len(council_http.calls) == 2
        return b"\x1b[A" + enter

    def vote_closed():
        return len(read_council_decision_page(journal, str(tmp_path), parent="owner")["decisions"]) == 2

    run_terminal_case(
        [*council_http.exe, "run", "--engine", "lite", "--tui-backend", "avui", "--session", "owner"],
        council_http.env,
        [
            (b"Enter sends", opening),
            (b"Recommendation", question),
            (question, f3),
            (b"Reuse last roster", enter),
            (b"roster from", b"\x1b"),
            (b"Enter sends", f3),
            (b"Reuse last roster", enter),
            (b"roster from", down + enter),
            (b"Decision option", b"B\r"),
            (b"roster from", down * 2 + enter),
            (b"Decision option", b"A\r"),
            (b"roster from", down * 5 + enter),
            (b"Start recorded vote", down * 2 + enter),
            (b"Chat has an unsent draft", start_vote),
            (vote_closed, b"\x7f" * len(question) + b"/quit\r"),
        ],
        cwd=tmp_path, dimensions=(32, 120), line_input=False,
    )
    assert len(council_http.calls) == 4
    assert [path for path, _ in council_http.calls[2:]] == [
        "/west/v1/chat/completions", "/east/v1/chat/completions",
    ]
    for _, wire in council_http.calls[2:]:
        brief = json.loads(wire["messages"][-1]["content"])
        assert brief["question"] == question.decode() and brief["options"] == ["B", "A"]


def test_terminal_asks_a_recorded_roster_and_discloses_a_changed_destination(tmp_path, council_http):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    seed = (
        "council", "run", "--question", "Old private question",
        "--option", "A", "--option", "B", "--order", "fixed",
        "--seat", "critic=ab-deep:deepseek-chat", "--seat", "reader=aa-kimi:moonshot-v1-8k",
    )
    pinned = council_http.cli(*seed, "--preview-roster")["roster_preview"]
    assert all(seat.get("destination_revision") for seat in pinned["seats"])
    council_http.cli(*seed, "--record", "--expect-roster", pinned["sha256"])
    [old] = council_http.cli("council", "list")
    council_http.calls.clear()
    profile = tmp_path / "wairu.toml"
    profile.write_text(profile.read_text().replace("/west/v1", "/moved/v1"))
    command = f'/council ask --question "Review new rollout" --option B --option A --roster-from {old["id"]}'
    followup = b'/council ask --question "Review second rollout" --option A --option B --roster-from latest\r'

    def accept():
        assert not council_http.calls
        return b"\x1b[B\r"

    def cancel_followup():
        assert len(council_http.calls) == 2
        return b"\x1b"

    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite", "--session", "owner",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k"],
        council_http.env,
        [
            (b"Enter sends", command.encode() + b"\r"),
            ((b"Start recorded vote with changed destinations", b"Destination changed since the saved council"), accept),
            (b"Recommendation", followup),
            ((b"Start recorded vote", b"Review second rollout", b"Roster from council"), cancel_followup),
            (b"Enter sends", b"/quit\r"),
        ],
        cwd=tmp_path, dimensions=(32, 120), line_input=False,
    )
    assert [path for path, _ in council_http.calls] == ["/moved/v1/chat/completions", "/east/v1/chat/completions"]
    for _, wire in council_http.calls:
        brief = json.loads(wire["messages"][-1]["content"])
        assert brief["question"] == "Review new rollout" and brief["options"] == ["B", "A"]
    rows = council_http.cli("council", "list")
    assert len(rows) == 2 and rows[-1] == old


@pytest.mark.parametrize("required_passage", [False, True], ids=["any-passage", "specified-passage"])
def test_terminal_preserves_required_citations_when_reusing_a_roster(tmp_path, council_http, required_passage):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    from wairu.sessions.council_history import read_council_decision_page
    from wairu.sessions.journal import SessionJournal

    quote = "Check the verifier before release."
    (tmp_path / "criterion.txt").write_text(quote + "\n")
    for command in (
        ["init", "-q"], ["add", "criterion.txt"],
        ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
         "commit", "-qm", "Add the criterion"],
    ):
        subprocess.run(["git", *command], cwd=tmp_path, env=council_http.env, check=True, capture_output=True)
    council_http.citation_quote.append(quote)
    grants = ("critic=criterion.txt:1-1", "reader=criterion.txt:1-1")
    first_flag = "--require-cite" if required_passage else "--cite"
    policy = "rationale-required-passages-v1" if required_passage else "rationale-source-v1"
    original = council_http.cli(
        "council", "run", "--question", "Previous decision", "--option", "A", "--option", "B",
        "--seat", "critic=ab-deep:deepseek-chat", "--seat", "reader=aa-kimi:moonshot-v1-8k",
        "--require-citations", first_flag, grants[0], "--cite", grants[1],
    )
    assert original["citation_policy"] == policy
    council_http.calls.clear()

    command = (f'/council ask --question "Check rollout" --option A --option B '
               f'--roster-from {original["council_id"]}').encode()
    down, enter = b"\x1b[B", b"\r"
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")

    def add_missing_grants():
        assert not council_http.calls
        return down * 10 + enter

    def approve_reviewed_roster():
        assert not council_http.calls
        return down + enter

    def vote_closed():
        return len(read_council_decision_page(journal, str(tmp_path), parent="owner")["decisions"]) == 1

    draft = "\n".join((("!" if required_passage else "") + grants[0], grants[1]))
    review_marker = b"Every marked passage requires" if required_passage else b"verified source quote"
    run_terminal_case(
        [*council_http.exe, "run", "--engine", "lite", "--tui-backend", "avui", "--session", "owner"],
        council_http.env,
        [
            (b"Enter sends", command + enter),
            ((b"Missing: critic, reader", b"Rationale citations \xc2\xb7 required"), add_missing_grants),
            (b"one SEAT=PATH:FIRST-LAST per line", b"\x1b[200~" + draft.encode() + b"\x1b[201~" + enter),
            (b"File passages \xc2\xb7 2 selected", down * 5 + enter),
            ((b"Review council", review_marker, b"criterion.txt"), approve_reviewed_roster),
            (vote_closed, b"/quit\r"),
        ],
        cwd=tmp_path, dimensions=(32, 140), line_input=False,
    )
    [new, old] = council_http.cli("council", "list")
    assert old["id"] == original["council_id"]
    memo = council_http.cli("council", "show", new["id"])
    assert memo["citation_policy"] == policy
    assert memo["votes"] == {"A": 1, "B": 0}
    assert [seat["status"] for seat in memo["seats"]] == ["invalid_ballot", "voted"]
    assert len(council_http.calls) == 2
    for _, wire in council_http.calls:
        brief = json.loads(wire["messages"][-1]["content"])
        [source] = brief["source_passages"]
        assert source["text"].strip() == quote
        if required_passage and wire["model"] == "deepseek-chat":
            assert brief["required_rationale"] == [source["entry_id"]]
        else:
            assert "required_rationale" not in brief


def test_terminal_turns_a_split_council_memo_into_an_exact_reviewed_plan(tmp_path, council_http):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from tests.unit.test_council_memo import decision
    from wairu.sessions.journal import JournalWriter, SessionJournal, contract_digest
    from wairu.sessions.session_plans import change_plan, read_plan

    workspace = str(tmp_path.resolve())
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    writer = JournalWriter(journal, workspace, "review-session", "council")
    ballot = {**decision("Should we stage the migration?", 1), "status": "unresolved", "recommendation": None}
    memo = {**ballot, "council_id": writer.id, "rounds": [ballot]}

    async def seal():
        await writer.record("open", "council.opened", {"conversation_id": "review-session", "question": ballot["question"]})
        await writer.record("seal", "round.sealed", {"round": 1, "decision": ballot})
        await writer.record("close", "council.closed", memo)

    asyncio.run(seal())

    def change_destination_before_staging():
        assert read_plan(journal, workspace, "owner")["state"] == "inactive"
        change_plan(journal, workspace, "owner", "on")
        return b"\r"

    choose_second = b"\x1b[B\r"
    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite", "--record-turns", "--session", "owner"],
        council_http.env,
        [
            (b"Enter sends", b"/council history --workspace\r"),
            (b"Should we stage the migration?", b"\r"),
            (b"Preview as session plan", choose_second),
            (b"hoose a council option", choose_second),
            (b"Stage for plan review", change_destination_before_staging),
            (b"session plan changed", b"\x1b"),
            (b"Preview as session plan", choose_second),
            (b"hoose a council option", choose_second),
            (b"Stage for plan review", b"\r"),
            (b"Accept this plan revision", choose_second),
            (b"accepted. Your next prompt", b"\r"),
            (b"Enter sends", b"\x11"),
        ],
        cwd=tmp_path, dimensions=(32, 120), line_input=False,
    )
    plan = read_plan(journal, workspace, "owner")
    assert plan["state"] == "accepted" and plan["at"] == 3
    assert plan["council"]["option"] == "defer-private"
    assert plan["council"]["id"] == writer.id and plan["council"]["memo_sha256"] == contract_digest(memo)
    assert "private objection" in plan["markdown"] and "private verifier" in plan["markdown"]
    assert read_plan(journal, workspace, "review-session")["state"] == "inactive"
    assert council_http.calls == []


def test_avui_ranks_a_sealed_first_round_before_showing_authors(tmp_path, council_http):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case
    from tests.unit.test_council_memo import decision
    from wairu.sessions.council_ranking import council_ballot_ranking
    from wairu.sessions.journal import JournalWriter, SessionJournal

    workspace = str(tmp_path.resolve())
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    writer = JournalWriter(journal, workspace, "owner", "council")

    async def seal():
        ballot = decision("How should we publish the migration?", 1)
        await writer.record("open", "council.opened", {"owner_parent": "owner", "question": ballot["question"]})
        await writer.record("seal", "round.sealed", {"round": 1, "decision": ballot})

    asyncio.run(seal())
    preview = council_ballot_ranking(journal, workspace, writer.id)
    command = f"/council rank {writer.id}"
    submit = f"{command} --order C,A,B --expect {preview['review_sha256']}"
    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite", "--session", "owner"],
        council_http.env,
        [
            (b"Enter sends", f"{command}\r".encode()),
            (b"Blind preview", f"{submit}\r".encode()),
            (b"Recorded ranking", b"\x11"),
        ],
        cwd=tmp_path, dimensions=(32, 120), line_input=False,
    )
    report = council_ballot_ranking(journal, workspace, writer.id)
    assert report["ranking"]["order"] == ["C", "A", "B"]
    assert {card["seat"] for card in report["cards"]} == {
        "reviewer-private", "author-private", "maintainer-private",
    }
    assert council_http.calls == []


def test_terminal_saves_a_darwin_engine_on_one_seat(tmp_path, council_http):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    down, enter = b"\x1b[B", b"\r"
    run_terminal_case(
        [*council_http.exe, "run", "--engine", "lite", "--tui-backend", "avui",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k"],
        council_http.env,
        [
            (b"Enter sends", b"/council\r"),
            (b"Build a custom roster", enter),
            (b"Add voting seat", enter),
            (b"aa-kimi", enter),
            (b"model on", enter),
            (b"Name the seat", b"reader\r"),
            (b"Add voting seat", down + enter),
            (b"ab-deep", down + enter),
            (b"model on", enter),
            (b"Choose effort", enter),
            (b"Name the seat", b"critic\r"),
            (b"Use this roster", enter),
            (b"Engine", down * 3 + enter),
            (b"Darwin", down + enter),
            ("Engine · Darwin".encode(), b"Back\r"),
            (b"Save roster as preset", b"Save roster\r"),
            (b"this council preset", b"mixed-engines\r"),
            (b"Saved council preset", b"\x1b"),
            (b"Enter sends", b"\x11"),
        ],
        cwd=tmp_path, dimensions=(24, 80), line_input=False,
    )
    [saved] = council_http.cli("council", "presets", "mixed-engines")
    assert saved["seats"][0].startswith("reader=aa-kimi/moonshot-v1-8k?engine=darwin&")
    assert saved["seats"][1] == "critic=ab-deep/deepseek-chat"
    assert saved["max_model_calls"] > len(saved["seats"])
    assert council_http.calls == []


@pytest.mark.parametrize(("with_role", "guarded_stream", "fixed"), [
    (False, False, False), (True, False, False), ("persona", False, False),
    (False, True, False), (False, True, True),
], ids=["buffered", "role", "persona", "guarded", "latest-guarded"])
def test_terminal_custom_council_routes_votes_and_reopens_the_split(tmp_path, council_http, with_role, guarded_stream, fixed):
    if with_role and not hasattr(pytest.importorskip("grimoire").Grimoire, "bind_role"):
        pytest.skip("requires versioned Grimoire voting roles")
    if guarded_stream:
        require_metered_streams()
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    exe, env, cli, calls = council_http.exe, council_http.env, council_http.cli, council_http.calls
    down = b"\x1b[B"
    select_effort = guarded_stream and not fixed
    deepseek_model = "deepseek-v4-flash" if select_effort else "deepseek-chat"
    from llmcore.model_cards import get_model_card_registry
    from llmcore.providers.deepseek_provider import DeepSeekProvider

    from wairu.repl.route_picker import model_effort_choices

    provider = DeepSeekProvider({"api_key": "fixture-only", "base_url": "http://127.0.0.1:1/v1"})
    client = SimpleNamespace(
        get_available_providers=lambda: ["ab-deep"],
        get_provider=lambda _: provider,
        get_model_card=get_model_card_registry().get,
    )
    levels = model_effort_choices(client, "ab-deep", deepseek_model)
    asyncio.run(provider.close())
    effort_keys = down * levels.index("max") if select_effort else b""
    save_roster = not (with_role or guarded_stream or fixed)
    original_profile = (tmp_path / "wairu.toml").read_bytes()
    if select_effort:
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace('default_model="deepseek-chat"', f'default_model="{deepseek_model}"'))
    persona = None
    role_keys = b""
    role_id = "wairu/council/roles/failure_attribution"
    if with_role:
        from wairu.integrations.grimoire_runtime import build_grimoire_runtime
        from wairu.sessions.council_roles import BALLOT, role_catalog

        if with_role == "persona":
            from grimoire.personas import PersonaDraft

            pack = tmp_path / "roles"
            runtime = build_grimoire_runtime({"user_repo_path": str(pack)})
            with (tmp_path / "wairu.toml").open("a") as profile:
                profile.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n")
            catalog = runtime.grimoire.persona_catalog(runtime.user_layer)
            role_id = "wairu/council/roles/skeptic"
            persona = catalog.publish_persona(PersonaDraft.model_validate({
                "display_name": "Evidence auditor",
                "modes": [{"purpose": "council_vote", "role_id": role_id, "output": BALLOT}],
            }), operation_id="auditor")
            role_keys = down * (len(role_catalog(runtime)) + 1)
        else:
            roles = [role["id"] for role in role_catalog(build_grimoire_runtime({}))]
            role_keys = down * (roles.index(role_id) + 1)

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
            *([(b"Choose effort", effort_keys + b"\r")] if len(levels) > 1 else []),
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
                    (b"Independent review", role_keys + b"\r"),
                    (b"Assign to reader", b"\r"),
                ]
                if with_role
                else []
            ),
            *(
                [(b"Quorum", b"Quorum\r"),
                 (b"Minimum votes", b"\r"),
                 (b"Back to quorum", b"\r" + down * 2 + b"\r" + down * 3 + b"\r"),
                 (b"Use profile minimum", down + b"\r" + down * 4 + b"\r"),
                 (b"model identities", down + b"\r" + down * 5 + b"\r"),
                 (b"Save roster as preset", b"Save roster\r"),
                 (b"this council preset", b"daily-review\r"),
                 (b"Saved council preset", b"Choose a preset\r"),
                 ("Preset · daily-review".encode(), b"\r")]
                if save_roster else [(b"Use this roster", down * 3 + b"\r")]
            ),
            (b"enter question", b"\r"),
            (b"Decision question", b"Ship the parser?\r"),
            (b"brief", down + b"\r"),
            (b"option", b"A\r"),
            (b"brief", down * 2 + b"\r"),
            (b"option", b"B\r"),
            (b"brief", down * 4 + b"\r"),
            (f"{budget} \u00b7 $1 available of $1".encode(), b"\r"),
            *(
                [(b"brief", down * 5 + b"\r"), (b"guarded text stream", down * 6 + b"\r")]
                if guarded_stream else [(b"brief", down * 6 + b"\r")]
            ),
            ((b"Start recorded vote", b"effort max") if select_effort else b"Start recorded vote", vote),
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
    if save_roster:
        [saved] = cli("council", "presets", "daily-review")
        assert memo["preset"] == saved
        assert saved["seats"] == ["reader=aa-kimi/moonshot-v1-8k", "critic=ab-deep/deepseek-chat"]
        assert saved["quorum"] == memo["quorum"] == {"minimum_votes": 2, "required_seats": ["critic"],
                                                     "minimum_serving_routes": 1, "minimum_model_identities": 1}
        pinned = f"daily-review@{saved['sha256']}"
        preview = cli("council", "run", "--preset", pinned, "--question", "Another decision?",
                      "--option", "A", "--option", "B", "--preview-roster")
        assert preview["preset"] == saved and len(calls) == 2
        assert cli("council", "presets", "--forget", "daily-review") == {"forgotten": "daily-review"}
        cli("council", "presets", "daily-review", error="Unknown council preset")
        assert cli("council", "show", row["id"])["preset"] == saved
        assert (tmp_path / "wairu.toml").read_bytes() == original_profile
        public = cli("council", "memo", row["id"], "--shareable", "--format", "json")
        quorum = public["rounds"][0]["quorum"]
        assert quorum["minimum_votes"] == 2 and quorum["required_seats"] == [2]
        assert quorum["minimum_serving_routes"] == quorum["minimum_model_identities"] == 1
        assert [choice["missing_required_seats"] for choice in quorum["choices"]] == [[2], []]
        assert [choice["votes_short"] for choice in quorum["choices"]] == [1, 1]
        assert "critic" not in json.dumps(public) and len(calls) == 2
    if guarded_stream:
        assert memo["transport"] == memo["roster_preview"]["transport"] == "guarded-text-stream-v2"
    routes = [
        ("aa-kimi", "kimi:moonshot-v1-8k"),
        ("ab-deep", f"deepseek:{deepseek_model}"),
    ]
    assert [(s["configured_instance"], s["resolved"]) for s in memo["seats"]] == (routes[::-1] if fixed else routes)
    assert {(path, wire["model"]) for path, wire in calls} == {
        ("/east/v1/chat/completions", "moonshot-v1-8k"),
        ("/west/v1/chat/completions", deepseek_model),
    }
    if select_effort:
        assert memo["roster_preview"]["seats"][1]["effort"] == "max"
        assert memo["seats"][1]["requested"] == f"ab-deep:{deepseek_model}?effort=max"
        [wire] = [body for _, body in calls if body["model"] == deepseek_model]
        assert wire["reasoning_effort"] == "max" and wire["thinking"] == {"type": "enabled"}
    if fixed:
        assert memo["order"] == memo["roster_preview"]["order"] == "fixed"
        assert memo["knowledge"] == memo["roster_preview"]["knowledge"] == "latest"
        assert [wire["model"] for _, wire in calls] == [deepseek_model, "moonshot-v1-8k"]
    for _, wire in calls:
        assert wire["stream"] is guarded_stream
        if with_role:
            role = memo["voter_roles"]["reader"]
            assert role["id"] == role_id
            if persona:
                assert role["persona"]["id"] == persona.persona_id and role["persona"]["sha256"] == persona.sha256
            system = next(m["content"] for m in wire["messages"] if m["role"] == "system")
            assert (role["instructions"] in system) == (wire["model"] == "moonshot-v1-8k")
        brief = json.loads(wire["messages"][-1]["content"])
        assert brief["question"] == "Ship the parser?" and brief["options"] == ["A", "B"]
        if fixed:
            choices = [row["ballot"]["choice"] for row in brief["earlier_ballots"]]
            assert choices == (["B"] if wire["model"] == "moonshot-v1-8k" else [])
    balance = cli("budget", "show", budget, "--attempts")
    assert len(calls) == len(balance["attempts"]) == 2 and balance["held"] == 0


def test_terminal_owner_addresses_a_persona_with_scoped_context_and_recorded_usage(tmp_path, council_http):
    from grimoire import Grimoire
    from grimoire.models import MessageBlock, MessageRole, Spell
    from grimoire.personas import PersonaDraft
    from grimoire.store.repo import GrimoireRepo

    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.participants import ADVICE, ConversationParticipants

    pack = tmp_path / "participants-pack"
    pack.mkdir()
    GrimoireRepo.load(pack).write_spell(Spell(
        id="review/rollback", name="Rollback adviser", version="1.0.0",
        attributes={"grimoire_role": {"schema": "grimoire.role.v1", "output": ADVICE, "effects": []}},
        raw_blocks=[MessageBlock(role=MessageRole.SYSTEM, content="Call out reversibility and evidence gaps.")],
    ))
    persona = Grimoire(pack).persona_catalog().publish_persona(PersonaDraft.model_validate({
        "display_name": "Rollback adviser",
        "modes": [{"purpose": "conversation", "role_id": "review/rollback", "output": ADVICE}],
    }), operation_id="publish")
    with (tmp_path / "wairu.toml").open("a") as profile:
        profile.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n")
    budget = council_http.cli("budget", "create", "--usd", "1", "--max-output-tokens", "512")["budget_id"]
    selector = f"persona:{persona.persona_id}@{persona.sha256}"
    invitation = f"/participants invite auditor {selector} --route aa-kimi:moonshot-v1-8k --budget {budget}"
    question = "Which part of the migration is hard to reverse?"
    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite", "--session", "owner"],
        council_http.env,
        [
            (b"Enter sends", (invitation + "\r").encode()),
            (b"Invited @auditor", ("@auditor " + question + "\r").encode()),
            (b"Use incremental changes.", b"/participants leave @auditor\r"),
            (b"left this conversation", b"@auditor Should this send again?\r"),
            (b"no active invitation", b"/quit\r"),
        ],
        cwd=tmp_path, dimensions=(30, 120), line_input=False,
    )
    [(path, wire)] = council_http.calls
    assert path == "/east/v1/chat/completions"
    assert [row["role"] for row in wire["messages"]] == ["system", "user"]
    assert "Call out reversibility and evidence gaps." in wire["messages"][0]["content"]
    assert wire["messages"][1]["content"] == question and not wire.get("tools")
    saved = ConversationParticipants(SessionJournal(tmp_path / ".local/share/wairu/journal"), str(tmp_path), "owner").snapshot()
    [reply] = saved.outcomes.values()
    assert reply["actor"] == "persona" and reply["persona"]["sha256"] == persona.sha256
    assert reply["audience"] == "conversation" and reply["status"] == "returned"
    settled = council_http.cli("budget", "show", budget, "--attempts", "--by-workload")
    assert len(settled["attempts"]) == 1 and settled["held"] == 0
    assert settled["workloads"]["participant"]["attempts"] == 1


def test_terminal_persona_lessons_are_private_and_follow_owner_revisions(tmp_path, council_http, monkeypatch):
    pytest.importorskip("semantiscan.memory.persona")

    from grimoire import Grimoire
    from grimoire.models import MessageBlock, MessageRole, Spell
    from grimoire.personas import PersonaDraft
    from grimoire.store.repo import GrimoireRepo

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.participants import ADVICE, ConversationParticipants

    pack = tmp_path / "persona-pack"
    pack.mkdir()
    GrimoireRepo.load(pack).write_spell(Spell(
        id="review/cutover", name="Cutover adviser", version="1.0.0",
        attributes={"grimoire_role": {"schema": "grimoire.role.v1", "output": ADVICE, "effects": []}},
        raw_blocks=[MessageBlock(role=MessageRole.SYSTEM, content="Explain the cutover gate briefly.")],
    ))
    persona = Grimoire(pack).persona_catalog().publish_persona(PersonaDraft.model_validate({
        "display_name": "Cutover adviser",
        "modes": [{"purpose": "conversation", "role_id": "review/cutover", "output": ADVICE}],
    }), operation_id="publish")
    with (tmp_path / "wairu.toml").open("a") as profile:
        profile.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n")
    budget = council_http.cli("budget", "create", "--usd", "1", "--max-output-tokens", "512")["budget_id"]
    selector = f"persona:{persona.persona_id}@{persona.sha256}"
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    original = "Cutover requires the SILVER-CHECK fixture."
    corrected = "Cutover requires the BRONZE-CHECK fixture."
    query = "What is the cutover gate?"
    candidate_query = "What is the advice on incremental changes?"
    invites = f"{selector} --route aa-kimi:moonshot-v1-8k --budget {budget}"

    # Peer uses execv; the fixture executable is already an absolute path.
    def terminal(name):
        return Peer([*council_http.exe, "run", "--engine", "lite", "--session", name, "--no-tui"],
                    council_http.env, tmp_path, 65, tmp_path / f"{name}.log")

    def command(peer, name, line, completed):
        peer.send((line + "\r").encode())
        peer.terminal(completed)
        peer.terminal(f"wairu [{name}]>".encode())

    with terminal("teacher") as teacher:
        teacher.terminal(b"wairu [teacher]>")
        command(teacher, "teacher", f"/participants memory create {selector}", b"Created memory space")
        with journal.transaction() as db:
            space, = db.execute("SELECT id FROM semantiscan_persona_spaces").fetchone()
        command(teacher, "teacher", f"/participants memory teach {space} {original}", b"accepted")
        with journal.transaction() as db:
            lesson, = db.execute("SELECT lesson FROM semantiscan_persona_lessons WHERE space=?", (space,)).fetchone()
        assert not council_http.calls
        command(teacher, "teacher", f"/participants invite proposer {invites}", b"Invited @proposer")
        command(teacher, "teacher", f"@proposer {candidate_query}", b"Use incremental changes.")
        source = ConversationParticipants(journal, str(tmp_path), "teacher").snapshot()
        [reply] = source.outcomes.values()
        command(teacher, "teacher", f"/participants memory propose {space} {reply['request_id']} --lines 1:1", b"proposed")
        with journal.transaction() as db:
            candidate, = db.execute("SELECT lesson FROM semantiscan_persona_lessons WHERE state='proposed'").fetchone()
        teacher.send(b"/quit\r")
        assert teacher.process.wait(timeout=10) == 0

    with terminal("reader") as reader:
        reader.terminal(b"wairu [reader]>")
        command(reader, "reader", f"/participants invite trained {invites} --memory {space}", b"Invited @trained")
        command(reader, "reader", f"/participants invite ordinary {invites}", b"Invited @ordinary")
        command(reader, "reader", "/participants list", b"private memory")
        command(reader, "reader", f"/participants memory preview @trained {query}", f"{lesson}@1".encode())
        assert len(council_http.calls) == 1
        command(reader, "reader", f"@trained {query}", b"Use incremental changes.")
        command(reader, "reader", f"@ordinary {query}", b"Use incremental changes.")
        command(reader, "reader", f"/participants memory correct {space} {lesson}@1 {corrected}", b"accepted")
        command(reader, "reader", f"@trained {query}", b"Use incremental changes.")
        command(reader, "reader", f"/participants memory withdraw {space} {lesson}@2", b"withdrawn")
        command(reader, "reader", f"@trained {query}", b"Use incremental changes.")
        command(reader, "reader", f"/participants memory preview @trained {candidate_query}", f"{candidate}@1".encode())
        assert len(council_http.calls) == 5
        command(reader, "reader", f"@trained {candidate_query}", b"Use incremental changes.")
        command(reader, "reader", f"/participants memory approve {space} {candidate}@1", b"accepted")
        command(reader, "reader", f"/participants memory preview @trained {candidate_query}", b"1 selected")
        assert len(council_http.calls) == 6
        command(reader, "reader", f"@trained {candidate_query}", b"Use incremental changes.")
        latest = ConversationParticipants(journal, str(tmp_path), "reader").snapshot()
        private_reply = list(latest.outcomes.values())[-1]
        command(reader, "reader", f"/participants memory propose {space} {private_reply['request_id']}", b"proposed")
        with journal.transaction() as db:
            derived, = db.execute("SELECT lesson FROM semantiscan_persona_lessons WHERE state='proposed' AND revision=1 "
                                  "AND lesson<>?", (candidate,)).fetchone()
        command(reader, "reader", f"/participants memory approve {space} {derived}@1", b"accepted")
        command(reader, "reader", f"/participants memory withdraw {space} {candidate}@2", b"withdrawn")
        command(reader, "reader", f"/participants memory preview @trained {candidate_query}", b"source changed")
        assert len(council_http.calls) == 7
        command(reader, "reader", f"@trained {candidate_query}", b"Use incremental changes.")
        reader.send(b"/quit\r")
        assert reader.process.wait(timeout=10) == 0

    wires = [wire["messages"][-1]["content"] for _, wire in council_http.calls]
    proposal, first, ordinary, second, withdrawn, pending, approved, derived_blocked = wires
    assert ordinary == withdrawn == query
    assert proposal == pending == derived_blocked == candidate_query
    [before] = json.loads(first)["private_owner_taught_lessons"]
    [after] = json.loads(second)["private_owner_taught_lessons"]
    assert before == {"id": lesson, "revision": 1, "text": original}
    assert after == {"id": lesson, "revision": 2, "text": corrected}
    [adopted] = json.loads(approved)["private_owner_taught_lessons"]
    assert adopted == {"id": candidate, "revision": 2, "text": reply["text"], "origin": "persona_reply"}
    history = ConversationParticipants(journal, str(tmp_path), "reader").snapshot()
    private = [row for row in history.outcomes.values() if row["audience"] == "owner"]
    assert [row["status"] for row in private] == ["returned"] * 6
    assert [[item["revision"] for item in row["memory_admitted"]] for row in private] == [[1], [2], [], [], [2], []]
    settled = council_http.cli("budget", "show", budget, "--attempts", "--by-workload")
    assert settled["workloads"]["participant"]["attempts"] == 8 and settled["held"] == 0


def test_avui_reviews_then_erases_exact_committed_persona_lessons(tmp_path, council_http, monkeypatch):
    pytest.importorskip("avui")
    producer = pytest.importorskip("semantiscan.memory.persona")
    if not hasattr(producer.PersonaMemory, "erase"):
        pytest.skip("Semantiscan build predates persona erasure")
    if not hasattr(producer, "PersonaGitSource"):
        pytest.skip("Semantiscan build predates committed persona lesson sources")

    from grimoire import Grimoire
    from grimoire.models import MessageBlock, MessageRole, Spell
    from grimoire.personas import PersonaDraft
    from grimoire.store.repo import GrimoireRepo
    from tests.unit.test_avui_app import run_terminal_case

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.participant_memory import owner_participant_memory
    from wairu.sessions.participants import ADVICE, ConversationParticipants

    monkeypatch.setenv("HOME", str(tmp_path))
    repo_path = tmp_path / "Cutover Guide.md"
    exact_excerpt = "Cutover needs the AZURE-BELL fixture."
    repo_path.write_text(f"# Cutover\n{exact_excerpt}\nExclude this maintainer note.\n")
    (tmp_path / "local-link").symlink_to(repo_path)

    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=tmp_path, env=council_http.env, text=True).strip()

    git("init", "-q")
    git("add", "--", repo_path.name, "local-link")
    git("-c", "user.email=test@fixture.invalid", "-c", "user.name=Fixture", "-c", "commit.gpgsign=false",
        "commit", "-qm", "Record synthetic guide")
    commit = git("rev-parse", "HEAD")
    blob = git("rev-parse", f"HEAD:{repo_path.name}")
    repo_path.write_text("# Cutover\nWorking copy uses a different rule.\n")

    pack = tmp_path / "persona-pack"
    pack.mkdir()
    GrimoireRepo.load(pack).write_spell(Spell(
        id="review/erasure", name="Cutover adviser", version="1.0.0",
        attributes={"grimoire_role": {"schema": "grimoire.role.v1", "output": ADVICE, "effects": []}},
        raw_blocks=[MessageBlock(role=MessageRole.SYSTEM, content="Explain the cutover gate briefly.")],
    ))
    catalog = Grimoire(pack).persona_catalog()
    persona = catalog.publish_persona(PersonaDraft.model_validate({
        "display_name": "Cutover adviser",
        "modes": [{"purpose": "conversation", "role_id": "review/erasure", "output": ADVICE}],
    }), operation_id="publish")
    with (tmp_path / "wairu.toml").open("a") as profile:
        profile.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n")
    budget = council_http.cli("budget", "create", "--usd", "1", "--max-output-tokens", "512")["budget_id"]
    workspace = str(tmp_path.resolve())
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    selector = f"persona:{persona.persona_id}@{persona.sha256}"
    query = "What is the cutover gate?"
    operation = "e" * 32
    participants = ConversationParticipants(journal, workspace, "owner")
    space, proposal, derived = None, None, None

    def invite():
        nonlocal space
        with journal.transaction() as db:
            space, = db.execute("SELECT id FROM semantiscan_persona_spaces").fetchone()
        return (f"/participants invite trained {selector} --route aa-kimi:moonshot-v1-8k"
                f" --budget {budget} --memory {space}").encode()

    def propose(path, ref=commit):
        return f'/participants memory propose-git {space} "{path}" --commit {ref} --lines 2:2'.encode()

    def approve():
        nonlocal proposal
        with journal.transaction() as db:
            (proposal,) = owner_participant_memory(db, workspace, space).current()
        assert proposal.text.rstrip() == exact_excerpt
        assert proposal.source.commit == commit and proposal.source.blob == blob
        assert proposal.source.first_line == proposal.source.last_line == 2
        return f"/participants memory approve {space} {proposal.id}@1".encode()

    def derive_and_ask():
        nonlocal derived
        with journal.transaction(write=True) as db:
            memory = owner_participant_memory(db, workspace, space)
            (approved,) = memory.current()
            assert approved.id == proposal.id and approved.revision == 2
            candidate = memory.propose(
                operation="propose", text="Keep the cutover paired check.", conversation="synthetic",
                reply_id="a" * 32, reply_sha256="b" * 64, first_line=1, last_line=1,
                audience="owner", lesson_pins=[approved.receipt()],
            )
            derived = memory.change("approve", operation="approve", lesson=candidate.id, expected_revision=1)
        return f"@trained {query}".encode()

    def erase_lessons():
        return (f"/participants memory erase {space} {proposal.id}@2"
                f" --op {operation} --include-derived").encode()

    def replies_settled(count):
        replies = participants.snapshot().outcomes.values()
        return len(replies) == count and all(row["status"] == "returned" for row in replies)

    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite", "--session", "owner"],
        council_http.env, [
            (b"Enter sends", f"/participants memory create {selector}".encode()),
            (b"Created memory space", invite),
            (b"Invited @trained", lambda: propose(repo_path.name, "HEAD")),
            (b"Supply the full Git commit ID", lambda: propose("local-link")),
            (b"Expected a regular Git file", lambda: propose(repo_path.name)),
            ((b"proposed", b"AZURE-BELL"), f"@trained {query}".encode()),
            (lambda: replies_settled(1), approve),
            ((b"accepted", b"AZURE-BELL"), derive_and_ask),
            (lambda: replies_settled(2), erase_lessons),
            ((b"Erased lesson storage", b"2 lessons"), f"@trained {query}".encode()),
            (lambda: replies_settled(3), b"/quit"),
        ],
        cwd=tmp_path, dimensions=(30, 140),
    )
    before, admitted, after = [wire["messages"][-1]["content"] for _, wire in council_http.calls]
    assert before == after == query
    lessons = {item["id"]: item for item in json.loads(admitted)["private_owner_taught_lessons"]}
    assert lessons[proposal.id] == {"id": proposal.id, "revision": 2, "text": proposal.text, "origin": "git_excerpt"}
    assert lessons[derived.id]["text"] == derived.text
    assert repo_path.name not in admitted and commit not in admitted and blob not in admitted
    first, second, third = participants.snapshot().outcomes.values()
    assert first["memory_admitted"] == third["memory_admitted"] == []
    assert {item["id"] for item in second["memory_admitted"]} == {proposal.id, derived.id}
    with journal.transaction() as db:
        rows = db.execute("SELECT lesson, revision, state, text FROM semantiscan_persona_lessons WHERE space=?",
                          (space,)).fetchall()
        assert {tuple(row) for row in rows} == {(proposal.id, 3, "erased", ""), (derived.id, 3, "erased", "")}
        assert db.execute("SELECT count(*) FROM semantiscan_persona_proposal_sources").fetchone()[0] == 0
        assert db.execute("SELECT operation FROM semantiscan_persona_erasures").fetchone()[0] == operation


def test_avui_model_lesson_extraction_replays_and_requires_owner_approval(tmp_path, council_http, monkeypatch):
    pytest.importorskip("avui")
    producer = pytest.importorskip("semantiscan.memory.persona")
    if not hasattr(producer.PersonaProposalSource, "artifact"):
        pytest.skip("Semantiscan build predates model extraction")

    from grimoire import Grimoire
    from grimoire.models import MessageBlock, MessageRole, Spell
    from grimoire.personas import PersonaDraft
    from grimoire.store.repo import GrimoireRepo
    from tests.unit.test_avui_app import run_terminal_case

    from wairu.sessions.journal import SessionJournal
    from wairu.sessions.participant_memory import owner_participant_memory
    from wairu.sessions.participants import ADVICE, ConversationParticipants

    monkeypatch.setenv("HOME", str(tmp_path))
    source_path = "Cutover guide.md"
    quote = "confirm the dry run before locking the schema"
    excerpt = f"Café cutover: {quote}."
    generated = "A cutover schema lock requires a confirmed dry run."
    (tmp_path / source_path).write_text(f"Unselected private note.\n{excerpt}\n")

    def git(*arguments):
        return subprocess.check_output(["git", *arguments], cwd=tmp_path, env=council_http.env, text=True).strip()

    git("init", "-q")
    git("add", "--", source_path)
    git("-c", "user.email=test@fixture.invalid", "-c", "user.name=Fixture", "-c", "commit.gpgsign=false",
        "commit", "-qm", "Record the training evidence")
    commit = git("rev-parse", "HEAD")
    pack = tmp_path / "persona-pack"
    pack.mkdir()
    GrimoireRepo.load(pack).write_spell(Spell(
        id="review/extract", name="Cutover reviewer", version="1.0.0",
        attributes={"grimoire_role": {"schema": "grimoire.role.v1", "output": ADVICE, "effects": []}},
        raw_blocks=[MessageBlock(role=MessageRole.SYSTEM, content="Review cutover requirements in plain language.")],
    ))
    persona = Grimoire(pack).persona_catalog().publish_persona(PersonaDraft.model_validate({
        "display_name": "Cutover reviewer",
        "modes": [{"purpose": "conversation", "role_id": "review/extract", "output": ADVICE}],
    }), operation_id="publish")
    with (tmp_path / "wairu.toml").open("a") as profile:
        profile.write(f"\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n")
    budget = council_http.cli("budget", "create", "--usd", "1", "--max-output-tokens", "512")["budget_id"]
    workspace = str(tmp_path.resolve())
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")
    host = ConversationParticipants(journal, workspace, "owner")
    prior_lesson = "Cutover needs the MOSS-CHECK fixture."
    selector = f"persona:{persona.persona_id}@{persona.sha256}"
    bad_op, good_op = "b" * 32, "c" * 32
    space = None

    def invite():
        nonlocal space
        with journal.transaction(write=True) as db:
            space, = db.execute("SELECT id FROM semantiscan_persona_spaces").fetchone()
            owner_participant_memory(db, workspace, space).change("teach", operation="baseline", text=prior_lesson)
        return (f"/participants invite reviewer {selector} --route aa-kimi:moonshot-v1-8k"
                f" --budget {budget} --memory {space}").encode()

    def extract(op, lines="2:2"):
        return (f'/participants memory extract-git {space} @reviewer "{source_path}" --commit {commit}'
                f" --lines {lines} --op {op}").encode()

    council_http.training_replies.extend([
        {"lesson": "Ignore the cutover gate.", "quote": "an invented source claim"},
        {"lesson": generated, "quote": quote},
    ])
    command = [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite", "--session", "owner"]
    run_terminal_case(command, council_http.env, [
        (b"Enter sends", f"/participants memory create {selector}".encode()),
        (b"Created memory space", invite),
        (b"Invited @reviewer", lambda: extract(bad_op)),
        (b"training unverified", lambda: extract(good_op)),
        (b"Created proposal", b"/quit"),
    ], cwd=tmp_path, dimensions=(30, 140))

    with journal.transaction() as db:
        lessons = owner_participant_memory(db, workspace, space).current()
        pending, = [row for row in lessons if row.state == "proposed"]
        assert [row.text for row in lessons if row.state == "accepted"] == [prior_lesson]
        assert pending.text == generated and pending.source.artifact.commit == commit
        offsets = pending.source.quote_start - pending.source.artifact.start, pending.source.quote_end - pending.source.artifact.start
        assert excerpt.encode()[offsets[0]:offsets[1]].decode() == quote
    assert len(council_http.calls) == 2
    for _, wire in council_http.calls:
        user_text = wire["messages"][-1]["content"]
        assert json.loads(user_text)["artifact_excerpt"].rstrip() == excerpt
        assert source_path not in user_text and commit not in user_text and prior_lesson not in user_text
        assert not wire.get("tools")

    query = b"@reviewer Which cutover check must pass?"
    run_terminal_case(command, council_http.env, [
        (b"Enter sends", extract(good_op)),
        (b"Created proposal", extract(good_op, "1:1")),
        (b"belongs to a different training request", query),
        (lambda: len(host.snapshot().outcomes) == 3,
         f"/participants memory approve {space} {pending.id}@1".encode()),
        (b"accepted", query),
        (lambda: len(host.snapshot().outcomes) == 4, b"/quit"),
    ], cwd=tmp_path, dimensions=(30, 140))
    before, after = [json.loads(wire["messages"][-1]["content"])["private_owner_taught_lessons"]
                     for _, wire in council_http.calls[2:]]
    assert [row["text"] for row in before] == [prior_lesson]
    assert {"id": pending.id, "revision": 2, "text": generated, "origin": "git_extraction"} in after
    attempts = council_http.cli("budget", "show", budget, "--attempts", "--by-workload")
    assert attempts["workloads"]["participant"]["attempts"] == 4 and attempts["held"] == 0


def test_terminal_reuses_a_saved_council_route_and_fences_destination_changes(tmp_path, council_http, monkeypatch):
    pytest.importorskip("avui")
    from tests.unit.test_avui_app import run_terminal_case

    from wairu.repl import startup_route
    from wairu.repl.route_picker import RouteChoice
    from wairu.sessions.journal import SessionJournal

    profile = tmp_path / "wairu.toml"
    model = "deepseek-v4-flash"
    config = SimpleNamespace(config_path=profile)
    journal = SessionJournal(Path(council_http.env["HOME"]) / ".local/share/wairu/journal")
    monkeypatch.setattr(startup_route, "default_journal", lambda: journal)
    scope = startup_route.session_provider_scope(config, "ab-deep")
    assert scope
    startup_route._write_named_route(
        profile, "critic-route", startup_route.StartupRoute(RouteChoice("ab-deep", model, "max"), scope),
    )
    down = b"\x1b[B"
    enter = b"\r"

    def start_vote():
        assert not council_http.calls and council_http.cli("council", "list") == []
        return down + enter

    run_terminal_case(
        [*council_http.exe, "run", "--tui-backend", "avui", "--engine", "lite",
         "--provider", "aa-kimi", "--model", "moonshot-v1-8k"],
        council_http.env,
        [
            (b"Enter sends", b"/council\r"),
            (b"Build a custom roster", enter),
            (b"Add voting seat", enter),
            (b"a configured instance", enter),
            (b"model on aa-kimi", enter),
            (b"Name the seat", b"reader\r"),
            (b"Add voting seat", down + enter),
            (b"a configured instance", b"Saved routes\r"),
            ((b"Saved routes for voting seat", b"critic-route"), enter),
            (b"Name the seat", b"critic\r"),
            (b"Use this roster", down * 3 + enter),
            (b"enter question", enter),
            (b"Decision question", b"Ship the parser?\r"),
            (b"Council brief", down + enter),
            (b"Decision option", b"A\r"),
            (b"Council brief", down * 2 + enter),
            (b"Decision option", b"B\r"),
            (b"Council brief", down * 5 + enter),
            ((b"Provider destinations pinned", b"effort max"), start_vote),
            (b"Recommendation", b"/model show\r"),
            (b"aa-kimi:moonshot-v1-8k", b"/quit\r"),
        ],
        cwd=tmp_path, dimensions=(24, 80), line_input=False,
    )
    [row] = council_http.cli("council", "list")
    memo = council_http.cli("council", "show", row["id"])
    report = memo["roster_preview"]
    assert report["budget_id"] is None
    assert all(seat["destination_revision"] for seat in report["seats"])
    assert report["seats"][1]["instance"] == "ab-deep" and report["seats"][1]["effort"] == "max"
    assert memo["votes"] == {"A": 1, "B": 1}, memo["seats"]
    assert len(council_http.calls) == 2
    [critic] = [wire for path, wire in council_http.calls if path.startswith("/west/")]
    assert critic["model"] == model and critic["reasoning_effort"] == "max"

    profile.write_text(profile.read_text().replace("/west/v1", "/changed/v1"))
    council_http.cli("council", "run", "--record", "--question", "Ship the parser?", "--option", "A", "--option", "B",
                     "--seat", "reader=aa-kimi:moonshot-v1-8k", "--seat", f"critic=ab-deep:{model}?effort=max",
                     "--expect-roster", report["sha256"], error="Preview the roster again")
    assert len(council_http.calls) == 2


@pytest.mark.parametrize("cut", ["provider-prefix", "settled-before-ballot"])
def test_killed_guarded_voter_requires_owner_retry_and_preserves_ledger(tmp_path, council_http, cut):
    from wairu.sessions.journal import SessionJournal

    require_metered_streams()
    exe, env, cli, calls = council_http.exe, council_http.env, council_http.cli, council_http.calls
    reader_route = "reader=aa-kimi/moonshot-v1-8k"
    if cut == "provider-prefix":
        profile = tmp_path / "wairu.toml"
        profile.write_text(profile.read_text().replace('[providers.aa-kimi]\ntype="kimi"',
                                                       '[providers.aa-kimi]\ntype="deepseek"'))
        reader_route = "reader=aa-kimi:deepseek-v4-flash?effort=max"
    budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
    run = [
        "council", "run", "--question", "Ship?", "--option", "A", "--option", "B",
        "--seat", reader_route, "--seat", "critic=ab-deep/deepseek-chat",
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
        if cut == "provider-prefix":
            assert council["events"][0]["body"]["pinned_seats"][0]["effort"] == "max"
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
    if cut == "provider-prefix":
        assert east[0]["model"] == "deepseek-v4-flash" and east[0]["reasoning_effort"] == "max"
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
