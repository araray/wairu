"""Inspect recorded council passage delivery through native model endpoints."""

import json
import subprocess
import sys
from pathlib import Path
from threading import Lock

import pytest

from benchmarks import replacement
from tests.integration.test_anthropic_stream_recovery import (
    MODEL as CLAUDE,
)
from tests.integration.test_anthropic_stream_recovery import buffered_completion
from tests.integration.test_openai_responses_recovery import (
    MODEL as GPT,
)
from tests.integration.test_openai_responses_recovery import responses_completion
from wairu.sessions.trace import inspect_trace

# Simulate a provider adapter rewriting the serialized payload after llmcore
# reports its prepared messages. The real transport still sends the mutation.
_ADAPTER_EDIT = """
import json
from llmcore.providers.anthropic_provider import AnthropicProvider
from wairu.cli.main import main

original = AnthropicProvider._direct_messages

async def change_facilitator(self, body, model, **options):
    [user] = [row for row in body["messages"] if row.get("role") == "user"]
    [block] = user["content"]
    brief = json.loads(block["text"])
    if "source_round" in brief:
        outside_grant = {"entry_id": "outside-grant", "source": "outside-brief.md", "text": "injected-on-wire"}
        if brief["source_passages"]:
            original_first, original_second, _ = brief["source_passages"]
            brief["source_passages"] = [{**original_second, "text": "edited-at-serialization"}, original_first, outside_grant]
        else:
            brief["source_passages"] = [outside_grant]
        block["text"] = json.dumps(brief)
    return await original(self, body, model, **options)

AnthropicProvider._direct_messages = change_facilitator
main()
"""


class CouncilScript:
    def __init__(self):
        self.lock = Lock()
        self.requests = []
        self.failures = []
        self.received = []

    def answer(self, request):
        if request.get("stream"):
            raise ValueError("Expected buffered council requests")
        if request["model"] == CLAUDE:
            [user] = [row for row in request["messages"] if row.get("role") == "user"]
            [content] = user["content"]
            if content.get("type") != "text":
                raise ValueError("Expected the native Claude user text block")
            if request.get("max_tokens") != 1200:
                raise ValueError("The Claude output limit changed")
            raw = content["text"]
        elif request["model"] == GPT:
            [user] = [row for row in request["input"] if row.get("role") == "user"]
            if request.get("store") is not False:
                raise ValueError("Expected local-only Responses history")
            if request.get("max_output_tokens") != 1200:
                raise ValueError("The Responses output limit changed")
            raw = user["content"]
        else:
            raise ValueError("Unexpected council model")
        brief = json.loads(raw)
        self.received.append((request["model"], brief))
        if "source_round" in brief:
            if any(item["source"] == "private-note.md" for item in brief["source_passages"]):
                raise ValueError("The facilitator received a seat-only passage")
            return json.dumps({"challenges": [{
                "source": "reviewer", "target": "claude", "field": "verification",
                "question": "Which check is most relevant?",
            }]})
        second_round = "previous_round" in brief
        return json.dumps({
            "choice": "A" if request["model"] == CLAUDE or second_round else "B",
            "rationale": "The fixture evidence supports this choice.",
            "strongest_objection": "An earlier source may be stale.",
            "verification": "Check the source revision.",
        })


@pytest.mark.parametrize("admit_common", [True, False], ids=["substitution", "empty-grant"])
def test_installed_council_inspects_native_http_passages_without_retaining_bodies(tmp_path, admit_common):
    pytest.importorskip("anthropic")
    pytest.importorskip("semantiscan.indexing.passages")
    entry = Path(sys.executable).with_name("wairu")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu entry point")

    workspace = tmp_path / "checkout"
    workspace.mkdir()
    common = ("common-first.md", "common-second.md", "common-third.md") if admit_common else ()
    private = "private-note.md"
    for ordinal, filename in enumerate((*common, private), 1):
        (workspace / filename).write_text(f"fixture-scope-text-{ordinal}\n")
    trace_path = tmp_path / "council.jsonl"
    script = CouncilScript()
    with replacement.serve(script, messages=buffered_completion, responses=responses_completion) as endpoint:
        env, _ = replacement.configure("wairu", tmp_path, endpoint)
        env.update(
            ANTHROPIC_API_KEY=replacement.KEY, OPENAI_API_KEY=replacement.KEY,
            TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"),
        )
        for git_args in (("init", "-q"), ("add", "--", *common, private), ("commit", "-qm", "Council sources")):
            subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@invalid", *git_args],
                           cwd=workspace, env=env, check=True, capture_output=True, timeout=20)
        profile = tmp_path / "wairu.toml"
        profile.write_text(
            f'[llmcore]\ndefault_provider="openai"\ndefault_model="{GPT}"\n'
            f'[providers.openai]\nbase_url="{endpoint}/v1"\ndefault_model="{GPT}"\n'
            'responses_api="always"\ntransport="httpx"\n'
            f'[providers.anthropic]\nbase_url="{endpoint}"\ndefault_model="{CLAUDE}"\n'
            'backend="httpx"\ncapability_lookup=false\n'
            '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
            f'path={json.dumps(str(tmp_path / "sessions"))}\n[embedding]\nenabled=false\n'
        )
        args = [
            "--config", str(profile), "council", "run", "--question", "Fixture council question?",
            "--option", "A", "--option", "B", "--seat", f"claude=anthropic/{CLAUDE}",
            "--seat", f"reviewer=openai/{GPT}", "--facilitator", f"anthropic/{CLAUDE}", "--max-rounds", "2",
            "--trace-file", str(trace_path), "--trace-context", "--trace-http",
        ]
        for seat, files in (("claude", common), ("reviewer", (*common, private))):
            for filename in files:
                args.extend(("--cite", f"{seat}={filename}:1-1"))
        result = subprocess.run([sys.executable, "-B", "-c", _ADAPTER_EDIT, *args], cwd=workspace, env=env,
                                capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, (result.stdout, result.stderr)
        memo = json.loads(result.stdout)
        assert not script.failures and memo["recommendation"] == "A", (
            script.failures, [(record["seat"], record["status"], record.get("error_type")) for record in memo["seats"]],
        )

    assert not script.failures and len(script.requests) == 5
    assert sorted(request["path"] for request in script.requests) == ["/v1/messages"] * 3 + ["/v1/responses"] * 2
    [facilitator_brief] = [brief for _, brief in script.received if "source_round" in brief]
    assert len(facilitator_brief["source_passages"]) == (3 if admit_common else 1)
    assert facilitator_brief["source_passages"][-1]["text"] == "injected-on-wire"
    if admit_common:
        assert facilitator_brief["source_passages"][0]["text"] == "edited-at-serialization"

    isolated = tmp_path / "offline"
    isolated.mkdir()

    def inspect(*arguments):
        result = subprocess.run([str(entry), "trace", *arguments], cwd=isolated, env=env,
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, (result.stdout, result.stderr)
        return json.loads(result.stdout)

    report = inspect_trace(trace_path)
    assert report["closed"] and len(report["provider_attempts"]) == 5
    for attempt in report["provider_attempts"]:
        endpoint = "messages" if attempt["provider"] == "anthropic" else "responses"
        [exchange] = attempt["http"]["exchanges"]
        assert exchange["request"]["endpoint"] == endpoint
        inputs = inspect("inputs", str(trace_path), attempt["provider_attempt"])
        assert inputs["adapter_slots"]["query"]["status"] == "matched"
        [wire] = inputs["wire_exchanges"]
        assert wire["state"] == "observed"
        if attempt["participant"] == "facilitator":
            count = 3 if admit_common else 1
            assert inputs["basis"]["passage_count"] == len(common) and wire["wire_count"] == count
            expected_passages = [
                {"status": "matched", "position": 2}, {"status": "changed", "position": 1}, {"status": "absent"},
            ] if admit_common else []
            assert wire["passages"] == expected_passages
            assert wire["grant_scope"] == {"wire_count": count, "unadmitted_count": 1, "positions": [count]}
        else:
            count = len(common) + int(attempt["seat"] == 2)
            assert inputs["basis"]["passage_count"] == wire["wire_count"] == count
            assert wire["passages"] == [{"status": "matched", "position": pos} for pos in range(1, count + 1)]
            assert wire["grant_scope"] == {"wire_count": count, "unadmitted_count": 0, "positions": []}

    portable = isolated / "portable.json"
    inspect("export", str(trace_path), "--output", str(portable))
    trace_text, shareable_text = trace_path.read_text(), portable.read_text()
    for value in (*common, private, "Fixture council question?", "fixture-scope-text-", "edited-at-serialization",
                  "outside-grant", "outside-brief.md", "injected-on-wire", replacement.KEY):
        assert value not in trace_text and value not in shareable_text
    assert all(field not in shareable_text for field in ("council_wire_passages", "council_wire_grant_scope", '"endpoint"'))
    assert "http_bodies" not in report
    assert len(script.requests) == 5
