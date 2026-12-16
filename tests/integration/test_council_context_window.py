"""Exercise recorded Council context refusals through a loopback vLLM route."""

import hashlib
import inspect
import json
import os
import sys
import threading
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


def test_ordered_council_shares_a_single_narrative_budget_with_twenty_seats(tmp_path):
    pytest.importorskip("openai")
    from benchmarks import replacement as fixture
    from wairu.sessions.journal import contract_digest

    model, window = "ordered-window", 8192
    seats = [f"reviewer-{index:02d}" for index in range(1, 21)]
    cap, budget = 512, 8192
    fields = ("rationale", "strongest_objection", "verification")
    explanation = ("α A documented observation and its complete supporting reasoning. " * 42).strip()
    vote = dict(choice="A", rationale=explanation, strongest_objection=explanation, verification="Run the checks.")
    challenge = {
        "source": seats[-1], "target": seats[0], "field": "strongest_objection", "question": "How would you verify it?",
    }
    observations = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, data):
            encoded = data.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            self.respond(json.dumps({"object": "list", "data": [{"id": model, "max_model_len": window}]}))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            rendered = json.dumps(body["messages"], ensure_ascii=False, sort_keys=True).encode()
            brief = json.loads(next(row["content"] for row in body["messages"] if row["role"] == "user"))
            tokens = (len(rendered) + 3) // 4
            observations.append((self.path, tokens, hashlib.sha256(rendered).hexdigest(), brief))
            if self.path == "/tokenize":
                self.respond(json.dumps({"count": tokens, "max_model_len": window}))
                return
            assert self.path == "/v1/chat/completions"
            answer = vote if "source_round" not in brief else {
                "order": list(reversed(seats)), "reason": "Start with the last reviewer.", "challenges": [challenge],
            }
            self.respond(fixture.completion(body, json.dumps(answer))[1])

    command = Path(sys.executable).with_name("wairu")
    grades = {}
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            for mode in ("per-field", "shared"):
                root = tmp_path / mode
                root.mkdir()
                env = fixture.isolated_environment(root)
                if source_path := os.environ.get("PYTHONPATH"):
                    env["PYTHONPATH"] = source_path
                profile = root / "wairu.toml"
                profile.write_text(
                    '[llmcore]\ndefault_provider="serving"\n[providers.serving]\ntype="vllm"\n'
                    f'base_url="http://127.0.0.1:{server.server_port}/v1"\n'
                    f'default_model="{model}"\ntransport="httpx"\nrendered_chat_tokenizer=true\n'
                    '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
                    + ('[wairu.council]\nshared_ballot_budget_bytes=0\n' if mode == "per-field" else "")
                )
                args = [
                    "--config", str(profile), "council", "run", "--question", "Which design handles the fixture?",
                    "--option", "A", "--option", "B", "--record", "--max-rounds", "2",
                    "--order", "facilitator", "--knowledge", "latest", "--facilitator", f"serving:{model}",
                    "--prior-ballot-field-bytes", str(cap), "--peer-ballot-field-bytes", str(cap),
                    "--facilitator-ballot-field-bytes", str(cap), "--prompt-ballots", "--max-output-tokens", "2500",
                    *(token for seat in seats for token in ("--seat", f"{seat}=serving:{model}")),
                ]
                observations.clear()
                code, expired, output, error = fixture.invoke(command, args, env, root, 90)
                assert code in (0, 1) and not expired, (output, error)
                result = json.loads(output)
                sent = [entry for entry in observations if entry[0] == "/v1/chat/completions"]
                measured = {entry[2] for entry in observations if entry[0] == "/tokenize"}
                assert all(entry[2] in measured for entry in sent)
                counts = [sum(row["status"] == "voted" for row in record["seats"]) for record in result["rounds"]]
                grades[mode] = {
                    "votes_by_round": counts, "requests": len(sent),
                    "maximum_measured_input": max(entry[1] for entry in observations),
                    "facilitator_status": result["rounds"][1]["facilitation"]["status"],
                }
                (tmp_path / "comparison.json").write_text(json.dumps(grades, indent=2))
                if mode == "per-field":
                    assert counts[-1] < len(seats)
                    continue
                assert counts == [len(seats)] * 2 and len(sent) == 2 * len(seats) + 1
                assert result["generation_policy"]["shared_ballot_budget_bytes"] == budget
                [facilitator] = [brief for _, _, _, brief in sent if "source_round" in brief]
                assert [row["seat"] for row in facilitator["previous_round"]] == seats
                assert result["rounds"][1]["voting_order"]["seats"] == list(reversed(seats))
                for round_record in result["rounds"]:
                    assert all(row["ballot"] == vote for row in round_record["seats"])
                last = sent[-1][3]
                assert [row["seat"] for row in last["previous_round"]] == seats
                assert [row["seat"] for row in last["earlier_ballots"]] == list(reversed(seats[1:]))
                observed = last["facilitator_question"]
                source = facilitator["previous_round"][-1]
                assert observed["source_text"] == source["ballot"]["strongest_objection"]
                assert observed["source_omitted_bytes"] == source["omitted_narrative_bytes"]["strongest_objection"]
                assert observed["source_sha256"] == contract_digest({
                    "round": 1, "seat": seats[-1], "status": "voted", "ballot": vote,
                })
                for _, tokens, _, brief in sent:
                    assert tokens < window
                    sharing = [*brief.get("previous_round", ()), *brief.get("earlier_ballots", ())]
                    assert sum(len(row["ballot"][key].encode()) for row in sharing for key in fields) <= budget
                    for row in sharing:
                        assert row["status"] == "voted" and row["ballot"]["choice"] == "A"
                        omitted = row.get("omitted_narrative_bytes", {})
                        assert row["ballot"]["verification"] == vote["verification"]
                        for key in fields:
                            excerpt = row["ballot"][key]
                            assert vote[key].startswith(excerpt) and 0 < len(excerpt.encode()) <= cap
                            assert omitted.get(key, 0) == len(vote[key].encode()) - len(excerpt.encode())
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(
    ("mode", "source", "discovery", "window"),
    [
        ("unavailable", "default_fallback", "unavailable", 4096),
        ("missing_window", "default_fallback", "missing_window", 4096),
        ("configured", "configured_fallback", "unavailable", 4096),
        ("catalog", "provider_catalog", "advertised", 4096),
        ("tokenizer", "provider_tokenizer", "advertised", 4096),
        ("tokenizer_unavailable", "default_fallback", "unavailable", 4096),
        ("tokenizer_recovers", "provider_tokenizer", "unavailable", 16384),
        ("tokenizer_known", "provider_tokenizer", "advertised", 8192),
        ("tokenizer_answer_only", "provider_tokenizer", "advertised", 8192),
        ("tokenizer_proportional", "provider_tokenizer", "advertised", 8192),
        ("catalog_only", "provider_catalog", "advertised", 8192),
        ("catalog_shrinks", "provider_catalog", "advertised", 6144),
        ("catalog_shrinks_opt_out", "provider_catalog", "advertised", 6144),
        ("catalog_shrinks_below_input", "provider_catalog", "advertised", 4096),
        ("rejects_after_dispatch", "provider_catalog", "advertised", 8192),
        ("tokenizer_available", "provider_tokenizer", "advertised", 16384),
        ("tokenizer_stalled", "provider_catalog", "advertised", 16384),
        ("tokenizer_seat_bound", "provider_catalog", "advertised", 16384),
        ("tokenizer_seat_disabled", "provider_catalog", "advertised", 16384),
        ("tokenizer_overflow", "provider_tokenizer", "advertised", 8192),
        ("wide", "configured_fallback", "unavailable", 16384),
        ("shared_catalog", "provider_cache", "advertised", 32768),
    ],
)
def test_council_records_the_window_used_for_each_seat(tmp_path, monkeypatch, mode, source, discovery, window):
    pytest.importorskip("openai")
    from llmcore import LLMCore

    preview_parameters = inspect.signature(LLMCore.preview_context_for_chat).parameters
    if "include_window_evidence" not in preview_parameters:
        pytest.skip("requires llmcore context window evidence")
    if mode.startswith("tokenizer_") and not hasattr(LLMCore, "measure_rendered_chat_window"):
        pytest.skip("requires llmcore rendered window binding")
    exact_success = mode in {
        "tokenizer_recovers", "tokenizer_known", "tokenizer_available", "tokenizer_answer_only", "tokenizer_proportional",
    }
    if (exact_success or mode == "tokenizer_overflow") and "response_format" not in preview_parameters:
        pytest.skip("requires llmcore exact rendered context")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture

    model = "council-window-fixture"
    shared = mode == "shared_catalog"
    shrinks = mode.startswith("catalog_shrinks")
    remote_rejection = mode == "rejects_after_dispatch"
    short_seat = mode.startswith("tokenizer_seat_")
    stalled_tokenizer = mode == "tokenizer_stalled" or short_seat
    count = 80 if short_seat else 700 if shrinks or remote_rejection else 2100
    question = "Review the evidence." + " independent evidence item" * count
    requests = []
    release_tokenizer = threading.Event()
    response_text = json.dumps({
        "choice": "A", "rationale": "Evidence supports A.",
        "strongest_objection": "Check the other option.", "verification": "Inspect the supplied evidence.",
    })

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def respond(self, code, data):
            encoded = data.encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            requests.append((self.path, None))
            if mode in {"unavailable", "configured", "wide", "tokenizer_unavailable", "tokenizer_recovers"}:
                self.respond(503, '{"error":{"message":"private upstream detail"}}')
                return
            card = {"id": model}
            if mode != "missing_window":
                if shrinks and len(requests) <= 2:
                    card["max_model_len"] = 8192
                else:
                    card["max_model_len"] = 16384 if mode == "tokenizer" else window
            self.respond(200, json.dumps({"object": "list", "data": [card]}))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            if self.path == "/tokenize":
                if stalled_tokenizer:
                    release_tokenizer.wait(15)
                    with suppress(BrokenPipeError, ConnectionResetError):
                        self.respond(200, json.dumps({"count": 6300, "max_model_len": window}))
                elif mode == "tokenizer_unavailable":
                    self.respond(503, "{}")
                else:
                    count = 9000 if mode == "tokenizer_overflow" else 6300
                    self.respond(200, json.dumps({"count": count, "max_model_len": window}))
            elif self.path == "/v1/chat/completions":
                if remote_rejection:
                    self.respond(400, json.dumps({"error": {"code": "context_length_exceeded",
                                                           "message": "private provider context detail"}}))
                else:
                    _, output = fixture.completion(body, response_text)
                    self.respond(200, output)
            else:
                self.respond(404, "{}")

    env = fixture.isolated_environment(tmp_path)
    if source_path := os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] = source_path
    if cache := os.environ.get("TIKTOKEN_CACHE_DIR"):
        env["TIKTOKEN_CACHE_DIR"] = cache
    command = Path(sys.executable).with_name("wairu")
    assert command.is_file(), "run with the environment that installs Wairu"
    profile = tmp_path / "wairu.toml"
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        settings = f"fallback_context_length={window}\n" if mode in {"configured", "wide"} else ""
        catalog_ttl_ms = 60000 if shared else 0
        tokenizer = json.dumps("auto" if mode.startswith("tokenizer_") else mode == "tokenizer")
        if stalled_tokenizer:
            tokenizer = "true"
        if mode == "tokenizer_stalled":
            settings += "rendered_chat_tokenizer_timeout_ms=150\n"
        overrides = '\n[wairu.council]\nrefit_output_on_context_refusal=false\n' if mode == "catalog_shrinks_opt_out" else ""
        if mode == "tokenizer_seat_disabled":
            overrides = '\n[wairu.council]\ntokenizer_seat_time_fraction=0.0\n'
        profile.write_text(
            '[llmcore]\ndefault_provider="serving"\n[providers.serving]\ntype="vllm"\n'
            f'base_url="http://127.0.0.1:{server.server_port}/v1"\n'
            f'default_model="{model}"\ntransport="httpx"\nrendered_chat_tokenizer={tokenizer}\n'
            f'context_catalog_ttl_ms={catalog_ttl_ms}\n'
            f'{settings}[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n{overrides}'
        )

        def cli(*args, status=0):
            flags = ["--config", str(profile), "council", *args]
            code, expired, stdout, stderr = fixture.invoke(command, flags, env, tmp_path, 45)
            assert not expired and code == status, {
                "expired": expired, "status": code, "output_tail": (stdout + stderr)[-5000:].decode(errors="replace"),
            }
            return stdout.decode()

        try:
            answer = 2600 if shrinks else 2000 if mode == "tokenizer_answer_only" else 128
            rescue_options = [
                "--structured-ballots", "--seat-role", "first=wairu/council/roles/verifier",
                "--seat-role", "second=wairu/council/roles/maintainer",
                "--separate-reasoning-tokens", "--reasoning-tokens", "4096",
            ] if exact_success or mode == "catalog_only" else []
            if mode == "tokenizer_proportional":
                rescue_options.extend(("--output-budget-fit", "proportional", "--max-rounds", "2", "--review-between-rounds"))
            seats = ("first", "second") if not shared else tuple(f"reviewer{i}" for i in range(1, 13))
            seat_options = [token for name in seats for token in ("--seat", f"{name}=serving:{model}")]
            if shared:
                seat_options.extend(("--max-rounds", "2", "--max-parallel", "12"))
            elif shrinks:
                seat_options.extend(("--max-parallel", "1", "--structured-ballots"))
            elif stalled_tokenizer:
                seat_options.extend(("--seat-timeout", "4" if short_seat else "5", "--structured-ballots"))
            run = json.loads(cli(
                "run", "--question", question, "--option", "A", "--option", "B", *seat_options,
                "--context-preflight", "--max-output-tokens", str(answer), "--record", *rescue_options,
                status=0 if mode in {"wide", "catalog_shrinks", "catalog_shrinks_opt_out"}
                or exact_success or shared or stalled_tokenizer else 1,
            ))
            if mode == "tokenizer_proportional":
                assert run["status"] == "awaiting_owner"
                deadline_fraction = run["generation_policy"]["tokenizer_seat_time_fraction"]
                profile.write_text(profile.read_text() + '\n[wairu.council]\noutput_budget_fit="answer_first"\n'
                                   'tokenizer_seat_time_fraction=0.0\n')
                run = json.loads(cli("review", run["council_id"], "pass", "--seal",
                                     str(run["boundary"]["seal_seq"]), "--revision", "1"))
                assert run["generation_policy"]["output_budget_fit"] == "proportional"
                assert run["generation_policy"]["tokenizer_seat_time_fraction"] == deadline_fraction
        finally:
            release_tokenizer.set()
            server.shutdown()
            thread.join()

    observed = [path for path, _ in requests]
    assert "/v1/models" in observed
    expected = {"tokens": window, "source": source, "discovery": discovery}
    if stalled_tokenizer:
        disabled = mode == "tokenizer_seat_disabled"
        assert observed.count("/tokenize") == (0 if disabled else 2)
        assert observed.count("/v1/chat/completions") == 2
        assert all(row["status"] == "voted" and row["request_context"]["basis"] == "local_estimate"
                   for row in run["seats"])
        if short_seat:
            status = "skipped_by_seat_budget" if disabled else "seat_budget_expired"
            assert all(row["request_context"]["tokenizer_preflight"] == status for row in run["seats"])
            assert run["generation_policy"]["tokenizer_seat_time_fraction"] == (0.0 if disabled else 0.25)
        if mode == "tokenizer_seat_bound":
            council_id = run["council_id"]
            watch = json.loads(cli("watch", council_id, "--once", "--json"))
            assert all(row["tokenizer_preflight"] == status for row in watch["seats"])
            label = "Serving tokenizer exceeded its share of the seat deadline."
            assert label in cli("memo", council_id)
            assert label in cli("timeline", council_id, "--tree")
            assert label not in cli("memo", council_id, "--shareable")
        assert all(question in body["messages"][-1]["content"] and "response_format" in body
                   for path, body in requests if path == "/v1/chat/completions")
        return
    if mode == "catalog_shrinks":
        dispatched = [body for path, body in requests if path == "/v1/chat/completions"]
        assert len(dispatched) == 2 and all(question in body["messages"][-1]["content"] for body in dispatched)
        refitted, unchanged = run["seats"]
        assert refitted["status"] == unchanged["status"] == "voted"
        refit = refitted["context_refit"]
        used_input = refitted["request_context"]["input_tokens"]
        assert refit["previous_output_tokens"] == 8192 - used_input
        assert refit["context_window"] == window
        assert refit["refitted_output_tokens"] == refitted["generation"]["max_output_tokens"] == window - used_input
        assert refitted["generation"]["answer_token_allowance"] == window - used_input
        assert all(body["thinking_token_budget"] == 0 for body in dispatched)
        assert "context_refit" not in unchanged
        assert [row["generation"]["max_output_tokens"] for row in run["seats"]] == [
            body.get("max_completion_tokens", body.get("max_tokens")) for body in dispatched
        ]
        assert dispatched[0]["response_format"] == dispatched[1]["response_format"]
        council_id = run["council_id"]
        watch = json.loads(cli("watch", council_id, "--once", "--json"))
        assert watch["seats"][0]["context_refit"] == refitted["context_refit"]
        assert "Generation reserve refitted" in cli("memo", council_id)
        assert "Generation reserve refitted" not in cli("memo", council_id, "--shareable")
        assert "Generation reserve refitted" in cli("timeline", council_id, "--tree")
        return
    if shrinks or remote_rejection:
        assert all("context_refit" not in row for row in run["seats"])
        if mode == "catalog_shrinks_opt_out":
            rejected, voted = run["seats"]
            assert rejected["status"] == "failed" and voted["status"] == "voted"
            assert rejected["context_rejection"]["stage"] == "preparation"
            assert "refit_output_on_context_refusal" not in run["generation_policy"]
            assert observed.count("/v1/chat/completions") == 1
        elif remote_rejection:
            assert observed.count("/v1/chat/completions") == 2
            assert all(row["status"] == "failed" and "context_rejection" not in row for row in run["seats"])
        else:
            assert "/v1/chat/completions" not in observed
            assert all(row["status"] == "failed" and row["context_rejection"]["context_window"] == window
                       for row in run["seats"])
        return
    if shared:
        assert observed.count("/v1/models") == 1
        assert observed.count("/v1/chat/completions") == 24 and "/tokenize" not in observed
        assert len(run["seats"]) == 12
        assert all(row["status"] == "voted" and row["request_context"]["window_evidence"] == expected
                   for row in run["seats"])
        return
    if mode == "wide" or exact_success:
        dispatched = [body for path, body in requests if path == "/v1/chat/completions"]
        count = 4 if mode == "tokenizer_proportional" else 2
        assert len(dispatched) == count
        assert all(question in next(row["content"] for row in body["messages"] if row["role"] == "user")
                   for body in dispatched)
        assert all(row["status"] == "voted" and row["request_context"]["window_evidence"] == expected
                   for row in run["seats"])
        if exact_success:
            measured = [body for path, body in requests if path == "/tokenize"]
            assert len(measured) == count
            def rendered_bodies(bodies):
                return sorted(json.dumps([body["messages"], body["response_format"]], sort_keys=True)
                              for body in bodies)
            assert rendered_bodies(measured) == rendered_bodies(dispatched)
            assert measured[0]["messages"] != measured[1]["messages"]
            if mode == "tokenizer_recovers":
                assert all(row["request_context"]["fallback_window"] == {
                    "tokens": 4096, "source": "default_fallback", "discovery": "unavailable",
                } for row in run["seats"])
            assert all(row["request_context"]["packing_basis"] == "provider_tokenizer" for row in run["seats"])
            effective_caps = sorted(row["request_context"]["response_token_reserve"] for row in run["seats"])
            assert effective_caps == sorted(
                body.get("max_completion_tokens", body.get("max_tokens")) for body in dispatched[-2:]
            )
            limit = min(answer + 4096, window - 6300)
            reasoning = (4096 * limit // (4096 + answer) if mode == "tokenizer_proportional"
                         else limit - min(answer, limit))
            assert effective_caps == [limit] * 2
            assert [body["thinking_token_budget"] for body in dispatched] == [reasoning] * count
            assert all(row["generation"]["answer_token_allowance"] == limit - reasoning for row in run["seats"])
        return

    assert "/v1/chat/completions" not in observed
    assert observed.count("/tokenize") == (
        2 if mode in {"tokenizer", "tokenizer_unavailable", "tokenizer_overflow"} else 0
    )
    councils = [row["context_rejection"] for row in run["seats"]]
    assert len(councils) == 2
    for row, context in zip(run["seats"], councils, strict=True):
        assert row["status"] == "failed"
        assert context["window_evidence"] == expected
        assert row.get("provider_diagnostics", {}).get("observed_routes", 0) == 0
        if mode == "tokenizer":
            assert context["reported_tokens"] == 6300
        elif mode == "tokenizer_overflow":
            assert context["required_input_tokens"] == 9000
        else:
            assert context["required_input_tokens"] > context["input_token_allowance"] == window - 1
    council_id = run["council_id"]
    reopened = json.loads(cli("show", council_id))
    assert [row["context_rejection"] for row in reopened["seats"]] == councils
    watch = json.loads(cli("watch", council_id, "--once", "--json"))
    assert [row["context_rejection"] for row in watch["seats"]] == councils
    assert all(row.get("provider_failure", {}).get("kind") != "context_limit" for row in watch["seats"])
    memo = cli("memo", council_id)
    assert memo.count("generation skipped") == 2 and "private upstream detail" not in memo
    assert ("model discovery failed" in memo) == (discovery == "unavailable")
    assert "Window source" not in cli("memo", council_id, "--shareable")
