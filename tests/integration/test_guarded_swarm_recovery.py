"""Exercise the installed swarm and AVUI across a killed native feedback round."""

import inspect
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

CUT = """
import asyncio
import os
from pathlib import Path
from llmcore.sessions.manager import SessionManager
from wairu.cli.main import main
from wairu.repl import session
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_receipts import read_swarm
from wairu.sessions.swarm_streams import RecordedWorkerTurn

persist = SessionManager.save_session
add = RecordedWorkerTurn.add
cut = os.environ['WAIRU_TEST_WORKER_CUT']

async def pause():
    if cut != 'before-compacted-dispatch':
        journal = default_journal()
        workspace = str(Path.cwd())
        while True:
            [batch] = journal.streams(workspace, 'swarm')
            if read_swarm(journal, workspace, batch['id'])['members'][0]['state'] == 'completed':
                break
            await asyncio.sleep(.02)
    Path('saved-worker-feedback').touch()
    await asyncio.Future()

async def save(self, conversation):
    saved = conversation.messages[-1].metadata.get('llmcore_saved_completion', {})
    observed = saved.get('version') in (3, 4) and bool(saved.get('tool_results'))
    if observed and cut == 'before-save':
        await pause()
    await persist(self, conversation)
    if observed and cut == 'after-save':
        await pause()
    if cut == 'after-followup' and conversation.messages[-1].content == 'Latest instruction applied. GOAL_COMPLETE':
        await pause()

async def journal_attempt(self, kind, key, **body):
    if (os.getenv('WAIRU_TEST_FIRST_WORKER_STEERING') and kind == 'attempt.started'
            and self.worker.member == 1 and self.iteration == 0
            and body.get('step') == 0 and body.get('guarded_input') == {}):
        Path('empty-worker-inbox-snapshot').touch()
        while not Path('release-first-worker-admission').exists():
            await asyncio.sleep(.02)
    await add(self, kind, key, **body)
    if kind == 'attempt.started' and body.get('observe_results'):
        await pause()

class Prompts:
    def __init__(self, **kwargs):
        routes = '--route deepseek/deepseek-chat'
        if os.environ.get('WAIRU_TEST_POOL'):
            routes += ' --route pool:review'
        if role := os.environ.get('WAIRU_TEST_REVIEW_ROLE'):
            routes += f' --role {role}'
        if cut == 'after-followup':
            batch = os.environ['WAIRU_TEST_BATCH']
            if os.environ.get('WAIRU_TEST_POOL'):
                routes += f" --budget {os.environ['WAIRU_TEST_BUDGET']} --guarded-stream"
            self.inputs = iter([f'/swarm on {routes}', f'/swarm resume {batch} --member 2'])
        else:
            budget = os.environ['WAIRU_TEST_BUDGET']
            self.inputs = iter([f'/swarm on --budget {budget} --guarded-stream {routes}',
                                'Review the fixture files.'])

    async def prompt_async(self, *args, **kwargs):
        if args and args[0].startswith('Approve agent_swarm'):
            return 'y'
        try:
            return next(self.inputs)
        except StopIteration:
            raise EOFError from None

if cut != 'before-compacted-dispatch':
    session.PromptSession = Prompts
if cut in ('before-dispatch', 'before-compacted-dispatch'):
    RecordedWorkerTurn.add = journal_attempt
else:
    SessionManager.save_session = save
main()
"""


@pytest.mark.parametrize(("cut", "pool", "compact"), [
    ("after-save", False, False), ("before-save", False, False), ("before-dispatch", False, False),
    ("after-save", True, False), ("before-save", True, False), ("before-dispatch", True, False),
    ("after-save", True, True),
], ids=["exact-after-save", "exact-before-save", "exact-before-dispatch",
        "pool-after-save", "pool-before-save", "pool-before-dispatch", "pool-compacted-continuation"])
def test_guarded_swarm_adopts_a_saved_charge_and_read_in_avui(tmp_path, monkeypatch, cut, pool, compact):
    from llmcore.api import LLMCore

    from tests.unit.test_avui_app import run_terminal_case
    from wairu.sessions.council_sources import freeze_sources
    from wairu.sessions.handoff_summary import QUERY as SUMMARY_QUERY
    from wairu.sessions.journal import default_journal
    from wairu.sessions.swarm_reads import read_receipts
    from wairu.sessions.swarm_receipts import read_swarm

    if not getattr(LLMCore, "supports_saved_stream_tool_results", False):
        pytest.skip("requires llmcore saved native delivery evidence")
    if pool:
        if not getattr(LLMCore, "supports_guarded_chat_pools", False):
            pytest.skip("requires llmcore saved guarded pools")
        from llmcore.sessions.completion import pooled_spend_attempt
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    passage = pytest.importorskip("semantiscan.indexing.passages").SourcePassage
    if not hasattr(passage, "from_display_window"):
        pytest.skip("requires exact Git passage coordinates")

    source = tmp_path / "evidence.py"
    source.write_text("verified café\n")

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", *args],
            cwd=tmp_path, check=True, capture_output=True, text=True,
        ).stdout.strip()

    git("init", "-q")
    git("add", source.name)
    git("commit", "-qm", "Test evidence")
    commit = git("rev-parse", "HEAD")
    calls = []
    proposing_read = threading.Event()
    release_read = threading.Event()
    proposing_continuation = threading.Event()
    release_continuation = threading.Event()
    summaries = []
    candidate_failures = []
    first_instruction = 'Check the "café" row before replying.'
    late_instruction = "Apply the latest correction."
    early_instruction = "Check the sibling scope before making the first request."
    early_steering = cut == "before-dispatch" and not pool
    current_instruction = "Confirm the current file evidence."
    older_reply = "Read verified. GOAL_COMPLETE"
    if compact:
        older_reply = "Archived observation. " * 90 + older_reply
    role_id = (
        "reviews/reader"
        if pool and cut == "after-save" and "defer_grimoire_rune_requirement" in inspect.signature(LLMCore.create).parameters
        else None
    )

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            assert self.path in ("/v1/chat/completions", "/primary/v1/chat/completions")
            wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(wire)
            messages = wire["messages"]
            query = messages[-1]["content"]
            tools = {tool["function"]["name"] for tool in wire.get("tools", [])}
            usage = {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20}
            header = {"id": "native", "created": 1, "model": wire["model"]}

            def function(name, arguments):
                return {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}

            def fail_candidate():
                candidate_failures.append(wire)
                body = b'{"error":{"message":"Rate limit","type":"rate_limit_error"}}'
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Retry-After", "1")
                self.end_headers()
                self.wfile.write(body)

            def verify_handoff():
                contents = [message["content"] or "" for message in messages]
                assert all(older_reply not in content for content in contents)
                [handoff] = [content for content in contents if content.startswith("Automatic handoff from settled")]
                assert "Archived observation." in handoff
                assert any(late_instruction in content for content in contents[:-1])

            parent_feedback = (
                messages[-1].get("tool_call_id") == "agent_swarm" or query.startswith("Use the tool results above")
            )
            summary = compact and query.endswith(SUMMARY_QUERY)
            if summary or parent_feedback or query in ("Review the fixture files.", "Continue the fixture review."):
                if summary:
                    assert not wire["stream"]
                    assert not tools and late_instruction not in query and current_instruction not in query
                    [cited] = [json.loads(line) for line in query.splitlines()
                               if line.startswith('{"source":') and "Archived observation." in line]
                    summaries.append(cited["source"])
                    reply, finish = {"content": json.dumps({"entries": [{
                        "kind": "verification", "text": "The earlier review finished.",
                        "citations": [{"source": cited["source"], "quote": "Archived observation."}],
                    }]})}, "stop"
                elif parent_feedback:
                    reply, finish = {"content": "Comparison complete."}, "stop"
                elif query == "Continue the fixture review.":
                    assert "agent_swarm" in tools
                    batch = function("agent_swarm", {
                        "description": "Compare", "resume_agent_ids": {f"{ident}/2": "Compare the saved row."},
                    })
                    reply, finish = {"tool_calls": [batch]}, "tool_calls"
                else:
                    assert query == "Review the fixture files." and "agent_swarm" in tools
                    batch = function("agent_swarm", {
                        "description": "Inspect", "prompt_template": "Review {{item}}", "items": ["sibling", "evidence.py"],
                        **({"member_models": ["deepseek/deepseek-chat", "pool:review"]} if pool else {}),
                        **({"member_roles": [None, role_pin]} if role_id else {}),
                    })
                    reply, finish = {"tool_calls": [batch]}, "tool_calls"
                delta = {"role": "assistant", **reply}
                if wire["stream"] and "tool_calls" in delta:
                    delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(delta["tool_calls"])]
            else:
                assert wire["stream"]
                assert wire["stream_options"] == {"include_usage": True}
                assert wire.get("max_completion_tokens", wire.get("max_tokens")) == 100
                usage.update(cost_currency="USD", cost=0.00075)
                feedback = [message for message in messages if message["role"] == "tool"]
                if role_id and not query.endswith("sibling"):
                    assert "Compare only the saved file." in messages[0]["content"]
                if compact and current_instruction in query:
                    verify_handoff()
                    [read] = feedback
                    assert read["tool_call_id"] == "read_file_lines"
                    assert json.loads(read["content"])["lines"] == ["1|current café"]
                    assert json.loads(query.split("Operator instruction:\n", 1)[1])["text"] == current_instruction
                    if self.path.startswith("/primary/"):
                        fail_candidate()
                        return
                    delta, finish = {"content": "Verified after compaction. GOAL_COMPLETE"}, "stop"
                elif compact and "Compare the saved row." in query:
                    verify_handoff()
                    assert not feedback and "read_file_lines" in tools
                    proposing_continuation.set()
                    assert release_continuation.wait(25)
                    delta = {"tool_calls": [{"index": 0, **function("read_file_lines", {"path": "evidence.py"})}]}
                    finish = "tool_calls"
                elif "Compare the saved row." in query:
                    [read] = [message for message in feedback if message["tool_call_id"] == "read_file_lines"]
                    assert json.loads(read["content"])["lines"] == ["1|verified café"]
                    delta, finish = {"content": "Retained the earlier read. GOAL_COMPLETE"}, "stop"
                elif late_instruction in query:
                    history = [json.loads(message["content"].split("Operator instruction:\n", 1)[1])["text"]
                               for message in messages[:-1] if "Operator instruction:\n" in (message["content"] or "")]
                    assert history == [first_instruction]
                    assert json.loads(query.split("Operator instruction:\n", 1)[1])["text"] == late_instruction
                    delta, finish = {"content": "Latest instruction applied. GOAL_COMPLETE"}, "stop"
                elif feedback:
                    assert len(feedback) == 1 and json.loads(feedback[0]["content"])["lines"] == ["1|verified café"]
                    assert json.loads(query.split("Operator instruction:\n", 1)[1])["text"] == first_instruction
                    if pool and self.path.startswith("/primary/"):
                        fail_candidate()
                        return
                    delta, finish = {"content": older_reply}, "stop"
                elif query.partition("\n\nOperator instruction:\n")[0].endswith("sibling"):
                    if early_steering:
                        _, _, instruction = query.partition("\n\nOperator instruction:\n")
                        assert json.loads(instruction)["text"] == early_instruction
                    delta, finish = {"content": "Sibling finished. GOAL_COMPLETE"}, "stop"
                else:
                    assert query.endswith("evidence.py") and "read_file_lines" in tools
                    proposing_read.set()
                    assert release_read.wait(20)
                    delta = {"tool_calls": [{"index": 0, **function("read_file_lines", {"path": "evidence.py"})}]}
                    finish = "tool_calls"
            if wire["stream"]:
                header["object"] = "chat.completion.chunk"
                frames = [
                    {**header, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]},
                    {**header, "choices": [], "usage": usage},
                ]
                body = ("".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n").encode()
                mime = "text/event-stream"
            else:
                response = {**header, "object": "chat.completion", "usage": usage, "choices": [{
                    "index": 0, "finish_reason": finish, "message": delta,
                }]}
                body, mime = json.dumps(response).encode(), "application/json"
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = tmp_path / "wairu.toml"
    config.write_text(
        '[llmcore]\ndefault_provider="deepseek"\ndefault_model="deepseek-chat"\n'
        f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
        '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
        f'[providers.deepseek]\ntype="deepseek"\nbase_url="http://127.0.0.1:{server.server_port}/v1"\n'
        'default_model="deepseek-chat"\napi_key_env_var="WAIRU_TEST_LOCAL_KEY"\nthinking="disabled"\n'
        '[wairu.protocol]\ntool_loop="coding"\n'
    )
    if pool:
        with config.open("a") as config_file:
            config_file.write(
                f'[providers.deepseek-primary]\ntype="deepseek"\nbase_url="http://127.0.0.1:{server.server_port}/primary/v1"\n'
                'default_model="deepseek-chat"\napi_key_env_var="WAIRU_TEST_LOCAL_KEY"\nthinking="disabled"\n'
                f'[providers.kimi]\ntype="kimi"\nbase_url="http://127.0.0.1:{server.server_port}/v1"\n'
                'default_model="moonshot-v1-8k"\napi_key_env_var="WAIRU_TEST_LOCAL_KEY"\nresponses_api="never"\n'
                '[routing.pools.review]\nstrategy="priority"\ntargets=["deepseek-primary:deepseek-chat","kimi:moonshot-v1-8k"]\n'
            )
    if role_id:
        pack = tmp_path / "reviewers"
        (pack / "spells").mkdir(parents=True)
        (pack / "grimoire.yaml").write_text("name: reviewers\nversion: 1.0.0\n")
        (pack / "spells" / "reader.spell.md").write_text(
            "---\nid: reviews/reader\nname: Reader\nversion: 1.0.0\n"
            "requires_runes: [wairu/plugins/files/read_file_lines]\nattributes:\n  grimoire_role:\n"
            "    schema: grimoire.role.v1\n    output: wairu.swarm.review.v1\n    effects: [read_fs]\n"
            "---\n\n# SYSTEM\nCompare only the saved file.\n"
        )
        with config.open("a") as settings:
            settings.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(pack))}\n')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    env = {
        "PATH": os.environ["PATH"], "HOME": str(tmp_path), "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "WAIRU_TEST_LOCAL_KEY": "loopback-only", "HF_HUB_OFFLINE": "1", "TERM": "xterm-256color",
        "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9", "NO_PROXY": "127.0.0.1",
        **({"WAIRU_TEST_POOL": "1"} if pool else {}),
        **({"WAIRU_TEST_REVIEW_ROLE": role_id} if role_id else {}),
        **({"PYTHONPATH": os.environ["PYTHONPATH"]} if "PYTHONPATH" in os.environ else {}),
    }
    base = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(config)]

    def cli(*args):
        done = subprocess.run([*base, *args], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    def wait_for_cut(process, deadline):
        while not (tmp_path / "saved-worker-feedback").exists():
            if process.poll() is not None:
                pytest.fail(process.stdout.read().decode())
            assert time.monotonic() < deadline, cut
            time.sleep(.025)

    try:
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        role_pin = f"{role_id}@{cli('swarm', 'roles', role_id)['sha256']}" if role_id else None
        journal = default_journal()
        workspace = str(tmp_path)
        launch = ["run", "--engine", "lite", "--session", "owner", "--provider", "deepseek", "--model", "deepseek-chat"]
        command = [sys.executable, "-c", CUT, *base[3:], *launch, "--no-tui"]
        initial_env = {**env, "WAIRU_TEST_BUDGET": budget, "WAIRU_TEST_WORKER_CUT": cut}
        if early_steering:
            initial_env["WAIRU_TEST_FIRST_WORKER_STEERING"] = "1"
        with subprocess.Popen(command, cwd=tmp_path, env=initial_env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as worker:
            try:
                deadline = time.monotonic() + 25
                if early_steering:
                    while not (tmp_path / "empty-worker-inbox-snapshot").is_file():
                        assert worker.poll() is None and time.monotonic() < deadline, "First worker did not prepare its request"
                        time.sleep(.02)
                    [queued_batch] = journal.streams(workspace, "swarm")
                    early = cli("swarm", "steer", queued_batch["id"], early_instruction, "--member", "1",
                                "--generation", "1", "--parent", "owner", "--message-id", "early")
                    (tmp_path / "release-first-worker-admission").touch()
                while not proposing_read.wait(.025):
                    if worker.poll() is not None:
                        pytest.fail(worker.stdout.read().decode())
                    assert time.monotonic() < deadline, cut
                [batch] = journal.streams(workspace, "swarm")
                ident = batch["id"]
                address = ["--member", "2", "--generation", "1", "--parent", "owner"]
                first = cli("swarm", "steer", ident, first_instruction, *address, "--message-id", "first")
                release_read.set()
                wait_for_cut(worker, time.monotonic() + 25)
                late = cli("swarm", "steer", ident, late_instruction, *address, "--message-id", "late")
            finally:
                release_read.set()
                if worker.poll() is None:
                    worker.kill()
                worker.wait(timeout=5)

        initial = cli("swarm", "status", ident)
        assert [member["state"] for member in initial["members"]] == ["completed", "started"]
        if early_steering:
            [delivered] = initial["members"][0]["messages"]
            assert delivered["sequence"] == early["sequence"]
            assert delivered["attempts"] == [{"generation": 1, "state": "delivered"}]
        if pool:
            requested = initial["members"][1]["requested_route"]
            assert requested["grant"] == "pool:review"
            assert [offer["instance"] for offer in requested["pool"]["offers"]] == ["deepseek-primary", "kimi"]
        initial_messages = initial["members"][1]["messages"]
        assert [(m["sequence"], m["state"]) for m in initial_messages] == [
            (first["sequence"], "unconfirmed"), (late["sequence"], "queued"),
        ]
        [pending] = read_receipts(journal, workspace, ident)
        assert not pending["confirmation"] and pending["generation"] == 1
        grant = f"reader={ident}/{pending['id']}"
        with pytest.raises(ValueError, match="no confirmed"):
            freeze_sources([], ["reader"], commit, [grant])
        ledger = cli("budget", "show", budget, "--attempts")
        fallback_in_first_process = pool and cut != "before-dispatch"
        prior_sends = 3 if cut == "before-dispatch" else 4 + fallback_in_first_process
        assert len(calls) == prior_sends and len(ledger["attempts"]) == prior_sends - 1
        assert len(candidate_failures) == fallback_in_first_process
        prior_holds = [item for item in ledger["attempts"] if item["state"] == "unknown"]
        assert len(prior_holds) == fallback_in_first_process
        assert ledger["held"] == sum(item["ceiling"] for item in prior_holds)
        if pool:
            spending_view = initial["members"][1]["pool_spending"]
            assert spending_view["held_nusd"] == ledger["held"]
            routes = [(item["instance"], item["state"]) for item in spending_view["recent"]]
            assert routes == [("deepseek-primary", "settled")] + (
                [("deepseek-primary", "unknown"), ("kimi", "settled")] if fallback_in_first_process else []
            )
        with journal.transaction() as db:
            [spending] = db.execute("SELECT json_extract(body,'$.completion.key') FROM events "
                                    "WHERE kind='attempt.started' AND json_array_length(body,'$.observe_results')=1").fetchone()
        if pool:
            if prior_holds:
                assert prior_holds[0]["id"] == pooled_spend_attempt(spending, "review", "deepseek-primary", "deepseek-chat")
            spending = pooled_spend_attempt(spending, "review", "kimi", "moonshot-v1-8k")
        initial_usage = cli("swarm", "usage", ident, "--attempts")
        assert initial_usage["held"] == ledger["held"]
        observed_before = {row["id"] for row in initial_usage["attempts"] if "provider_usage" in row}
        assert observed_before and spending not in observed_before

        resume = [*base, *launch, "--tui-backend", "avui"]
        worker_traces = tmp_path / "guarded worker traces"
        trace_profile = ()
        if pool and (cut == "before-dispatch" or role_id):
            worker_traces.mkdir()
            trace_profile = ("--record-turns", "--trace-dir", str(worker_traces),
                             "--trace-workers", "--trace-http", "--trace-context")
            resume.extend(trace_profile)
        enable = "/swarm on --route deepseek/deepseek-chat"
        if pool:
            enable += f" --budget {budget} --guarded-stream --route pool:review"
        if role_id:
            enable += f" --role {role_id}"

        def reopen(marker=None, *, authorize=False):
            options = " --retry-unknown" if authorize else ""
            def completed():
                return read_swarm(journal, workspace, ident)["state"] == "completed"

            run_terminal_case(resume, env, [
                (b"Enter sends", f"{enable}\r".encode()),
                (b"Local swarm on.", f"/swarm resume {ident} --member 2{options}\r".encode()),
                (marker if marker is not None else completed, b"/quit\r"),
            ], cwd=tmp_path, dimensions=(28, 105), line_input=False)

        def set_fixture_spend(state):
            with journal.transaction(write=True) as db:
                if pool:
                    quote = next(item["quote"] for item in ledger["attempts"] if item["id"] == spending)
                    revision = quote["price_revision"] if state == "settled" else "changed-price"
                    db.execute(
                        "UPDATE spend_attempts SET quote=json_set(quote,'$.price_revision',?) WHERE budget=? AND attempt=?",
                        (revision, budget, spending),
                    )
                else:
                    db.execute("UPDATE spend_attempts SET state=? WHERE budget=? AND attempt=?", (state, budget, spending))

        def set_fixture_instruction(text):
            with journal.transaction(write=True) as db:
                db.execute("UPDATE swarm_messages SET text=? WHERE seq=?", (text, first["sequence"]))

        if cut == "after-save":
            if pool:
                original_config = config.read_text()
                try:
                    config.write_text(original_config.replace('strategy="priority"\n', 'strategy="priority"\nmax_attempts=1\n'))
                    reopen((b"routing policy", b"changed"))
                    assert cli("swarm", "status", ident)["generation"] == 1 and len(calls) == prior_sends
                finally:
                    config.write_text(original_config)
            set_fixture_spend("unknown")
            try:
                reopen("Member 2: budget_unconfirmed")
            finally:
                set_fixture_spend("settled")
            set_fixture_instruction("Different source text.")
            try:
                reopen(b"worker_input_changed")
            finally:
                set_fixture_instruction(first_instruction)
        elif cut == "before-save":
            reopen(b"provider_outcome_unknown")
        assert len(calls) == prior_sends and read_receipts(journal, workspace, ident) == [pending]
        if cut != "before-dispatch":
            blocked = cli("swarm", "status", ident)["members"][1]["messages"]
            assert all(message["state"] != "delivered" for message in blocked)
        if cut == "after-save":
            (tmp_path / "saved-worker-feedback").unlink()
            followup_env = {
                **env, "WAIRU_TEST_WORKER_CUT": "after-followup", "WAIRU_TEST_BATCH": ident, "WAIRU_TEST_BUDGET": budget,
            }
            with subprocess.Popen([*command, *trace_profile], cwd=tmp_path, env=followup_env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as worker:
                try:
                    wait_for_cut(worker, time.monotonic() + 25)
                finally:
                    if worker.poll() is None:
                        worker.kill()
                    worker.wait(timeout=5)
            before_reopen = cli("swarm", "status", ident)["members"][1]["messages"]
            assert [message["state"] for message in before_reopen] == ["delivered", "unconfirmed"]
            assert len(calls) == prior_sends + 1
        reopen(authorize=cut == "before-save")

        final = cli("swarm", "status", ident)
        final_generation = {"before-dispatch": 2, "before-save": 3, "after-save": 5}[cut]
        assert final["state"] == "completed" and final["generation"] == final_generation
        assert final["members"][0] == initial["members"][0]
        timeline = cli("swarm", "timeline", ident, "--member", "2")
        assert timeline["parent"] is None
        batch_events = {entry["sequence"]: entry for entry in timeline["batch_events"]}
        assert len([entry for entry in batch_events.values() if entry["kind"] == "batch.resumed"]) == final_generation - 1
        for entry in batch_events.values():
            if entry["kind"] == "batch.resumed":
                assert entry["selected_members"] == [2]
                assert [(item["member"], item["generation"]) for item in entry["retained_results"]] == [(1, 1)]
        assert {entry["origin"] for entry in timeline["worker_events"]} == {1}
        linked_kind = {"before-dispatch": "attempt.undispatched_retry", "before-save": "attempt.owner_retry",
                       "after-save": "attempt.reconciled"}[cut]
        worker_events = {(entry["iteration"], entry["sequence"]): entry for entry in timeline["worker_events"]}
        causes = [entry for entry in worker_events.values() if entry["kind"] == linked_kind]
        assert len(causes) == (2 if cut == "after-save" else 1)
        for cause in causes:
            original = worker_events[cause["iteration"], cause["original_attempt_sequence"]]
            assert original["kind"] == "attempt.started"
            assert original["step"] == cause["step"]
            assert batch_events[original["batch_start_sequence"]]["generation"] == original["generation"]
        assert all(secret not in json.dumps(timeline) for secret in (first_instruction, late_instruction, "verified café"))
        if trace_profile:
            captures = [argument for path in sorted(worker_traces.glob("swarm-*.jsonl"))
                        for argument in ("--capture", str(path))]
            joined = cli("swarm", "timeline", ident, "--member", "2", *captures)
            observations = [observation for entry in joined["worker_events"]
                            for observation in entry.get("observed_in", ()) if observation.get("routes")]
            if cut == "before-dispatch":
                assert joined["captures"] and all(capture["closed"] for capture in joined["captures"])
                [fallback] = [observation["routes"] for observation in observations if len(observation["routes"]) > 1]
                assert [candidate["instance"] for candidate in fallback] == ["deepseek-primary", "kimi"]
                statuses = [{row["status_code"] for row in route["http"]["exchanges"]} for route in fallback]
                assert statuses == [{429}, {200}]
            elif role_id:
                [steered] = [observation for observation in observations
                             if observation["input_basis"]["inbox_sequences"] == [late["sequence"]]]
                assert steered["input_basis"]["system_source"] == "archived_grimoire_role"
                assert any(route["prepared_inputs"]["system"]["status"] == "matched"
                           and route["prepared_inputs"]["query"]["status"] == "matched" for route in steered["routes"])
        resumed = final["members"][1]
        assert resumed["result"]["summary"] == "Latest instruction applied."
        assert resumed["result"]["tools_used"] == ["read_file_lines"]
        first_receipt, late_receipt = resumed["messages"]
        assert first_receipt["attempts"][-1] == {
            "generation": 1 if cut == "after-save" else final["generation"], "state": "delivered",
        }
        assert late_receipt["attempts"] == [{
            "generation": final_generation - 1 if cut == "after-save" else final_generation, "state": "delivered",
        }]
        [confirmed] = read_receipts(journal, workspace, ident)
        assert confirmed["id"] == pending["id"] and confirmed["generation"] == 1
        confirmation_generation = confirmed["confirmation"]["confirmed_generation"]
        assert confirmation_generation > confirmed["generation"]
        assert read_receipts(journal, workspace, ident, member=2, confirmed_for=confirmation_generation) == [confirmed]
        assert not read_receipts(journal, workspace, ident, member=2, confirmed_for=1)
        assert not read_receipts(journal, workspace, ident, member=1, confirmed_for=confirmation_generation)
        ledger_after = cli("budget", "show", budget, "--attempts")
        expected = {item["id"] for item in ledger_after["attempts"]}
        assert confirmed["confirmation"]["spend_attempt"] in expected
        holds = [item for item in ledger_after["attempts"] if item["state"] == "unknown"]
        assert len(holds) == len(candidate_failures)
        assert ledger_after["held"] == sum(item["ceiling"] for item in holds)
        assert ledger_after["attempts"][:len(ledger["attempts"])] == ledger["attempts"]
        assert (confirmed["confirmation"]["spend_attempt"] == spending) == (cut == "after-save")
        usage = cli("swarm", "usage", ident, "--attempts")
        assert (usage["settled"], usage["held"]) == (ledger_after["settled"], ledger_after["held"])
        observed_after = {row["id"] for row in usage["attempts"] if "provider_usage" in row}
        assert observed_before < observed_after and confirmed["confirmation"]["spend_attempt"] in observed_after
        assert usage["fee_calls"] == len(observed_after)
        assert usage["reported_fees_usd"] == pytest.approx(0.00075 * len(observed_after))
        assert observed_after.isdisjoint({row["id"] for row in holds})
        assert "verified café" in json.dumps(freeze_sources([], ["reader"], commit, [grant]), ensure_ascii=False)
        assert len(calls) == (6 if cut == "before-save" else 5) + len(candidate_failures)
        if cut == "before-save":
            original, retried = [
                request for request in calls if "Operator instruction" in request["messages"][-1]["content"]
                and late_instruction not in request["messages"][-1]["content"]
                and request not in candidate_failures
            ]
            assert original == retried

        def parent_answer_saved():
            parents = journal.streams(workspace, "coding", limit=1)
            if not parents or not parents[0]["tail"]:
                return False
            [turn] = parents
            [event] = journal.events(workspace, "coding", turn["id"], after=turn["tail"] - 1, limit=1)
            if event["kind"] != "turn.closed":
                return False
            assert event["body"]["response"] == "Comparison complete."
            return True

        if compact:
            monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
            from replacement_interactive import Peer

            source.write_text("current café\n")
            instructions = tmp_path / "WAIRU.md"
            instructions.write_text("Keep the recorded project instructions.\n")
            with config.open("a") as stream:
                stream.write(
                    '\n[wairu.swarm_compaction]\nauto="model"\nthreshold=0.0001\nkeep_recent=2\n'
                    f'summary_route="deepseek:deepseek-chat"\nsummary_budget="{budget}"\n'
                )
            (tmp_path / "saved-worker-feedback").unlink()
            before_continuation = len(calls)
            with Peer([sys.executable, "-c", CUT, *resume[3:]],
                      {**env, "WAIRU_TEST_WORKER_CUT": "before-compacted-dispatch"},
                      tmp_path, 40, tmp_path / "compacted-first.log") as peer:
                peer.terminal(b"Enter sends")
                peer.send(f"{enable}\r".encode())
                peer.terminal(b"Local swarm on.")
                peer.send(b"Continue the fixture review.\r")
                peer.terminal(b"/allow 1")
                peer.send(b"/allow 1\r")
                assert proposing_continuation.wait(20)
                [new_batch, old_batch] = journal.streams(workspace, "swarm")
                assert old_batch["id"] == ident
                batch = new_batch["id"]
                queued = cli("swarm", "steer", batch, current_instruction, "--member", "1", "--generation", "1",
                             "--parent", "owner", "--message-id", "compacted-current")
                release_continuation.set()
                deadline = time.monotonic() + 15
                while not (tmp_path / "saved-worker-feedback").exists():
                    assert peer.process.poll() is None and time.monotonic() < deadline
                    time.sleep(.025)
                peer.kill()
            assert len(calls) == before_continuation + 3 and len(summaries) == 1
            [turn] = journal.streams(workspace, "coding")
            reopen_parent = [*base, *launch, "--tui-backend", "avui", "--resume-turn", turn["id"], *trace_profile[1:]]
            saved_instructions = instructions.read_text()
            instructions.write_text("A replacement instruction requires a new admission.\n")
            try:
                run_terminal_case(reopen_parent, env, [(b"contract_changed", b"/quit\r")],
                                  cwd=tmp_path, dimensions=(28, 105), line_input=False)
                assert len(calls) == before_continuation + 3
            finally:
                instructions.write_text(saved_instructions)
            run_terminal_case(reopen_parent, env, [
                (b"swarm_pending", f"/swarm recover {batch} --generation 1\r".encode()),
                (parent_answer_saved, b"/quit\r"),
            ], cwd=tmp_path, dimensions=(28, 105), line_input=False)
            [continued] = cli("swarm", "status", batch)["members"]
            assert continued["agent_id"] == resumed["agent_id"] and continued["requested_route"] == requested
            assert continued["result"]["summary"] == "Verified after compaction."
            assert [(m["sequence"], m["state"]) for m in continued["messages"]] == [(queued["sequence"], "delivered")]
            assert len(calls) == before_continuation + 6 and len(summaries) == 1
            capture_flags = [arg for path in sorted(worker_traces.glob(f"swarm-{batch}-1-*.jsonl"))
                             for arg in ("--capture", str(path))]
            joined = cli("swarm", "timeline", batch, "--member", "1", *capture_flags)
            assert joined["parent"]["turn_id"] == turn["id"]
            [pressure] = [row for row in joined["worker_events"] if row["kind"] == "context.pressure"]
            assert pressure["outcome"] == "compacted" and pressure["summary_outcome"] == "validated"
            [retry] = [row for row in joined["worker_events"] if row["kind"] == "attempt.undispatched_retry"]
            [settled] = [row for row in joined["worker_events"] if row["kind"] == "attempt.started"
                         and row["generation"] == 2 and row["step"] == 1]
            assert settled["pressure_sequence"] == pressure["sequence"] < retry["original_attempt_sequence"]
            [observation] = settled["observed_in"]
            assert observation["input_basis"]["inbox_sequences"] == [queued["sequence"]]
            assert observation["input_basis"]["prefix"]["source"] == "continued_worker"
            [primary, fallback] = observation["routes"]
            assert [route["instance"] for route in (primary, fallback)] == ["deepseek-primary", "kimi"]
            statuses = [{exchange["status_code"] for exchange in route["http"]["exchanges"]} for route in (primary, fallback)]
            assert statuses == [{429}, {200}]
            [effect] = [row for row in joined["worker_events"] if row["kind"] == "tool.result"]
            for route in (primary, fallback):
                inputs = route["prepared_inputs"]
                assert inputs["system"]["status"] == inputs["query"]["status"] == "matched"
                [feedback] = inputs["feedback"]
                assert feedback["status"] == "matched" and feedback["result_sequence"] == effect["sequence"]
                assert [item["status"] for item in inputs["history"]] == ["replaced"] * 5 + ["matched"] * 2
            final_ledger = cli("budget", "show", budget, "--attempts")
            old_attempts = ledger_after["attempts"]
            assert final_ledger["attempts"][:len(old_attempts)] == old_attempts
            new_attempts = final_ledger["attempts"][len(old_attempts):]
            assert [item["state"] for item in new_attempts] == ["settled", "settled", "unknown", "settled"]
            [matched_summary] = [item for item in new_attempts if item["owner"].startswith("handoff/")]
            assert matched_summary["state"] == "settled"
            [current_read] = read_receipts(journal, workspace, batch)
            assert current_read["confirmation"]["spend_attempt"] == new_attempts[-1]["id"]
        elif pool and cut == "after-save":
            run_terminal_case(resume, env, [
                (b"Enter sends", f"{enable}\r".encode()),
                (b"Local swarm on.", b"Continue the fixture review.\r"),
                (b"/allow 1", b"/allow 1\r"),
                (parent_answer_saved, b"/quit\r"),
            ], cwd=tmp_path, dimensions=(28, 105), line_input=False)
            [new_batch, old_batch] = journal.streams(workspace, "swarm")
            assert old_batch["id"] == ident
            [continuation] = cli("swarm", "status", new_batch["id"])["members"]
            assert continuation["agent_id"] == resumed["agent_id"]
            assert continuation["requested_route"] == requested
            if role_id:
                assert continuation["role"] == resumed["role"] == initial["members"][1]["role"]
            assert continuation["result"]["summary"] == "Retained the earlier read."
    finally:
        release_continuation.set()
        server.shutdown()
        server.server_close()
        thread.join()
