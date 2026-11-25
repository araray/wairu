"""Run the installed recorded Lite loop against OpenRouter-shaped SSE."""

import json
import sys
from functools import partial
from pathlib import Path

import pytest

from benchmarks import replacement
from wairu.sessions.journal import SessionJournal

MODEL = "google/gemini-3.5-flash"


def reasoning_detail(call_id):
    return {"type": "reasoning.encrypted", "data": f"opaque-fixture-{call_id}",
            "format": "google-gemini-v1", "index": 0}


def stream_response(body, answer, *, fault):
    envelope = {"id": "gen-fixture", "object": "chat.completion.chunk", "created": 1, "model": body["model"]}

    def choice(delta, finish=None):
        return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    if isinstance(answer, str):
        frames = [choice({"role": "assistant", "content": part}) for part in (answer[:8], answer[8:])]
        frames.append(choice({}, "stop"))
    else:
        call_id, name, args = answer
        payload = json.dumps(args, separators=(", ", " : "), ensure_ascii=False)
        frames = [
            choice({"role": "assistant", "reasoning_details": [reasoning_detail(call_id)]}),
            choice({"tool_calls": [{"index": 0, "id": call_id, "type": "function",
                                    "function": {"name": name, "arguments": payload[:6]}}]}),
            choice({"tool_calls": [{"index": 0, "function": {"arguments": payload[6:]}}]}),
            choice({}, "tool_calls"),
        ]
        if name == "edit_file":
            if fault == "missing-terminal":
                frames.pop()
            elif fault == "late-reasoning":
                frames.append(choice({"reasoning_details": [reasoning_detail("late")]}))
            elif fault == "in-band-error":
                frames[-1] = {**choice({}, "error"), "error": {"code": 502, "message": "Stream upstream failed"}}
    frames.append({"choices": [], "usage": {
        "prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25,
        "cost": 0.0000125, "completion_tokens_details": {"reasoning_tokens": 2},
    }})
    return "text/event-stream", "".join(
        f"data: {json.dumps({**envelope, **frame})}\n\n" for frame in frames
    ) + "data: [DONE]\n\n"


class OpenRouterCodingScript(replacement.CodingScript):
    def __init__(self, workspace, backend, effort):
        super().__init__("wairu", workspace)
        self.backend, self.effort = backend, effort

    def answer(self, body):
        if body.get("stream") is not True:
            raise ValueError("Expected a native streaming Chat Completions request")
        effort = (body.get("reasoning") or {}).get("effort") if self.backend == "native" else body.get("reasoning_effort")
        if effort != self.effort:
            raise ValueError("The selected effort changed")
        messages = body["messages"]
        for call_id, (name, arguments) in zip(self.call_ids[:len(self.checks)], self.steps):
            positions = [index for index, row in enumerate(messages)
                         if any(call["id"] == call_id for call in row.get("tool_calls") or [])]
            if len(positions) != 1:
                raise ValueError("Missing exact assistant tool call")
            [position] = positions
            assistant = messages[position]
            [call] = assistant["tool_calls"]
            if (
                assistant.get("reasoning_details") != [reasoning_detail(call_id)]
                or call["function"] != {"name": name, "arguments": json.dumps(
                    arguments, separators=(", ", " : "), ensure_ascii=False,
                )}
                or position + 1 == len(messages)
                or messages[position + 1].get("tool_call_id") != call_id
            ):
                raise ValueError("Lost OpenRouter reasoning details or exact tool feedback")
        return super().answer(body)


def configure(root, base, provider, backend):
    env, _ = replacement.configure("wairu", root, base)
    env.update(TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1", OPENROUTER_API_KEY=replacement.KEY,
               TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"))
    profile = root / "wairu.toml"
    profile.write_text(profile.read_text().replace(
        'default_provider="deepseek"', 'default_provider="offline-startup"',
    ).replace('[providers.deepseek]', f'[providers.{provider}]\ntype="openrouter"').replace(
        f'api_key="{replacement.KEY}"\n', 'api_key_env_var="OPENROUTER_API_KEY"\n',
    ).replace('thinking="disabled"', (
        f'backend="{"sdk" if backend == "native" else "openai"}"\n'
        f'transport="{"httpx" if backend == "httpx" else "sdk"}"'
    )) + '\n[wairu.interactive]\nrecord_turns=true\ntui=true\ntui_backend="avui"\n')
    return env, profile


@pytest.mark.parametrize(("backend", "fault"), [
    ("openai", None), ("httpx", None), ("native", None),
    ("openai", "in-band-error"), ("httpx", "missing-terminal"), ("native", "late-reasoning"),
], ids=["openai-sdk", "direct-http", "openrouter-sdk", "http-200-error", "missing-terminal", "late-reasoning"])
def test_installed_openrouter_streams_replay_the_exact_tool_turn(tmp_path, monkeypatch, backend, fault):
    pytest.importorskip("avui")
    if backend == "native":
        pytest.importorskip("openrouter")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    monkeypatch.setattr(replacement, "MODEL", MODEL)
    monkeypatch.setattr(replacement, "completion", partial(stream_response, fault=fault))
    workspace = tmp_path / "checkout"
    executions = workspace / "verifier-count"
    replacement.seed(workspace, verifier_counter=executions)
    provider = "gateway" if fault else "openrouter"
    effort = None if fault else "high"
    script = OpenRouterCodingScript(workspace, backend, effort)

    with replacement.serve(script) as endpoint:
        env, profile = configure(tmp_path, endpoint, provider, backend)
        argv = [str(entry), "--config", str(profile)]
        with Peer([*argv, "run", "--session", "owner"], env, workspace, 90, tmp_path / "before.log") as peer:
            peer.terminal(b"Enter sends")
            selection = f"/model {provider}:{MODEL}" + (f" --effort {effort}" if effort else "")
            peer.send((selection + "\r").encode())
            peer.terminal(b"Route selected")
            peer.send(replacement.PROMPT.encode() + b"\r")
            if fault:
                peer.terminal(b"provider_outcome_unknown")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0
            else:
                peer.terminal(b"/allow 1")
                peer.kill()
            assert (workspace / "quote.py").read_text() == replacement.ORIGINAL and not executions.exists()
            assert len(script.requests) == 2

        with Peer([*argv, "--resume", "owner"], env, workspace, 90, tmp_path / "after.log") as peer:
            peer.terminal(b"provider_outcome_unknown" if fault else b"/allow 1")
            assert len(script.requests) == 2
            if not fault:
                peer.send(b"/allow 1\r")
                peer.terminal(b"/allow 2")
                assert (workspace / "quote.py").read_text() == replacement.EXPECTED and not executions.exists()
                peer.send(b"/allow 2\r")
                peer.terminal(replacement.FINAL.encode())
                peer.terminal(b"turn 1")
                peer.send(b"/usage session\r")
                peer.terminal(b"8 tokens within output")
                peer.terminal(b"$0.000050 USD")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

    assert script.failures == []
    assert [request["path"] for request in script.requests] == ["/v1/chat/completions"] * (2 if fault else 4)
    assert all(b"opaque-fixture-" not in log.read_bytes() for log in tmp_path.glob("*.log"))
    journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
    [turn] = journal.streams(str(workspace), "coding")
    events = journal.events(str(workspace), "coding", turn["id"])
    assert events[0]["body"]["options"].get("effort") == effort
    starts = [row["body"]["completion"] for row in events if row["kind"] == "attempt.started"]
    assert starts and all(binding.get("tool_stream") is True for binding in starts)
    settled = [row["body"]["stream_finish_reason"] for row in events if row["kind"] == "attempt.settled"]
    if fault:
        assert settled == ["tool_calls"]
        assert not any(row["kind"] == "approval.requested" for row in events)
        assert not executions.exists() and (workspace / "quote.py").read_text() == replacement.ORIGINAL
    else:
        assert settled == ["tool_calls"] * 3 + ["stop"]
        assert executions.read_text().splitlines() == ["verified"]


@pytest.mark.parametrize(("default_currency", "extra", "expected"), [
    ("USD", {"cost": 0}, {"reported_cost_usd": 0}),
    ("USD", {"cost": 0.125, "currency": "EUR"}, {}),
    (None, {"cost": 0.125}, {}),
    (None, {"cost": 0.125, "currency": "USD"}, {"reported_cost_usd": 0.125}),
    ("USD", {"cost": -1, "reasoning_tokens": 3}, {"reasoning_tokens": 3}),
    ("USD", {"cost": float("inf"), "reasoning_tokens": True}, {}),
    ("USD", {"completion_tokens_details": {"reasoning_tokens": 9}}, {}),
    (None, {"completion_tokens_details": {"reasoning_tokens": 0}}, {"reasoning_tokens": 0}),
])
def test_usage_observation_preserves_only_documented_cost_and_reasoning(default_currency, extra, expected):
    from llmcore.sessions.usage_observation import observed_provider_usage

    counters = {"prompt_tokens": 4, "completion_tokens": 5}
    result = observed_provider_usage({"usage": {**counters, **extra}}, "gateway",
                                     default_currency=default_currency)
    assert result == {"version": 1, **counters, **expected}


def test_responses_usage_distinguishes_missing_reasoning_count_from_zero():
    from llmcore.providers.openai_responses import normalize_usage
    from llmcore.sessions.usage_observation import observed_provider_usage

    raw = {"input_tokens": 4, "output_tokens": 5}
    missing = observed_provider_usage({"usage": normalize_usage(raw)}, "openai")
    assert "reasoning_tokens" not in missing
    measured = normalize_usage({**raw, "output_tokens_details": {"reasoning_tokens": 0}})
    assert observed_provider_usage({"usage": measured}, "openai")["reasoning_tokens"] == 0
