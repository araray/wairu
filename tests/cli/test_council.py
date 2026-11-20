"""Offline council runs through the public CLI and shared Grimoire pack."""

import json
from types import SimpleNamespace

from typer.testing import CliRunner

from wairu.cli.commands import print_cmd
from wairu.cli.main import app


class Provider:
    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []
        self.closed = False

    async def chat(self, *, target):
        raise AssertionError("Council should invoke the metered call")

    async def chat_with_usage(self, brief, *, target, **kwargs):
        self.calls.append((brief, target, kwargs))
        value = self.outcomes[target]
        if isinstance(value, Exception):
            raise value
        choice, model = value
        text = json.dumps(
            {
                "choice": choice,
                "rationale": "Scoped reason",
                "strongest_objection": "Cost",
                "verification": "Run the migration fixture.",
            }
        )
        return text, SimpleNamespace(
            provider=target.partition(":")[0],
            model=model,
            prompt_tokens=10,
            completion_tokens=None,
            total_tokens=None,
        )

    async def close(self):
        self.closed = True


def run_council(tmp_path, monkeypatch, specs, outcomes):
    brief = tmp_path / "question.md"
    brief.write_text("Which migration?")
    provider = Provider(outcomes)

    async def create(*args):
        return provider

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    args = ["council", "run", "--question-file", str(brief), "--option", "A", "--option", "B"]
    for spec in specs:
        args += ["--seat", spec]
    result = CliRunner().invoke(app, args)
    return result, provider


def test_blind_council_keeps_dissent_and_unknown_usage(tmp_path, monkeypatch):
    result, provider = run_council(
        tmp_path,
        monkeypatch,
        ["one=p/m1", "two=p/m2", "three=q/m3"],
        {"p:m1": ("A", "m1"), "p:m2": ("A", "m2"), "q:m3": ("B", "m3")},
    )
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(result.stdout)
    assert report["recommendation"] == "A" and report["votes"] == {"A": 2, "B": 1}
    assert [r["seat"] for r in report["seats"]] == ["one", "two", "three"]
    dissent = report["seats"][2]
    assert dissent["ballot"]["choice"] == "B" and dissent["ballot"]["strongest_objection"] == "Cost"
    assert dissent["usage"]["total_tokens"] is None
    assert len({call[0] for call in provider.calls}) == 1
    assert all(call[2]["tools"] is None and not call[2]["save_session"] for call in provider.calls)
    assert provider.closed


def test_mismatch_failure_and_abstention_cannot_vote(tmp_path, monkeypatch):
    result, _ = run_council(
        tmp_path,
        monkeypatch,
        ["one=p/a", "two=p/b", "three=p/c"],
        {"p:a": ("A", "fallback"), "p:b": RuntimeError("offline"), "p:c": (None, "c")},
    )
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert [s["status"] for s in report["seats"]] == ["route_mismatch", "failed", "abstained"]
    assert report["recommendation"] is None and report["votes"] == {"A": 0, "B": 0}


def test_repeated_route_cannot_supply_two_distinct_supporters(tmp_path, monkeypatch):
    result, _ = run_council(tmp_path, monkeypatch, ["one=p/m", "two=p/m"], {"p:m": ("A", "m")})
    assert result.exit_code == 0
    assert json.loads(result.stdout)["recommendation"] is None


def test_invalid_roster_makes_no_calls(tmp_path, monkeypatch):
    result, provider = run_council(tmp_path, monkeypatch, ["one=p/a", "one=p/b"], {})
    assert result.exit_code != 0 and not provider.calls
