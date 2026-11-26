"""Exercise coding turns through the headless CLI without a provider account."""

import json
import shlex
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from wairu.cli.commands import print_cmd
from wairu.cli.main import app
from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.shell import ShellPlugin


class CodingProvider:
    """A provider that requests the next action only after seeing its prerequisite."""

    def __init__(self):
        self.calls = []
        self.schemas = []
        self.prompts = []
        self.raw = None

    async def chat(self, message, *, tools=None, extra_messages=None, **kwargs):
        names = {tool.name for tool in tools or []}
        self.schemas.append(names)
        self.prompts.append(message)
        if extra_messages:
            request, result = extra_messages
            assert request.tool_calls[0]["id"] == result.tool_call_id == self.calls[-1]
            evidence = result.content
        else:
            evidence = message
        self.raw = None
        if not self.calls:
            name, args = "read_file_lines", {"path": "answer.py"}
        elif self.calls[-1] == "read_file_lines" and "value = 1" in evidence:
            name, args = (
                "patch_file",
                {
                    "path": "answer.py",
                    "old_string": "value = 1",
                    "new_string": "value = 2",
                },
            )
        elif self.calls[-1] == "patch_file" and '"replaced": 1' in evidence:
            name, args = "run_command", {"command": f"{shlex.quote(sys.executable)} verify.py"}
        elif self.calls[-1] == "run_command" and "Exit code:" in evidence:
            return "Verified." if "Exit code: 0" in evidence else "Verification failed."
        else:
            return "Required tool evidence is missing."
        if name not in names:
            return f"Cannot continue without {name}."
        self.calls.append(name)
        self.raw = {
            "message": {"tool_calls": [{"id": name, "function": {"name": name, "arguments": args}}]}
        }
        return ""

    def get_last_raw_response(self, session_id):
        return self.raw

    async def close(self):
        pass


@pytest.fixture
def coding_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "answer.py").write_text("value = 1\n")
    provider = CodingProvider()

    async def create(*args, **kwargs):
        return provider

    # Exercise real configuration, discovery, binding, and shutdown, with the two
    # builtin plugins required by the fixture.
    from wairu.plugins.registry import PluginRegistry

    async def discover(registry):
        for cls in (FilesPlugin, ShellPlugin):
            await registry._load_plugin_class(cls)
            registry.enable(cls.name)

    monkeypatch.setattr(print_cmd, "_create_llmcore", create)
    monkeypatch.setattr(PluginRegistry, "discover_and_load", discover)

    def run(config, expected_value=2, trace_file=None):
        Path("fixture.toml").write_text(
            config + '\n[wairu.plugins.files]\nallowed_dirs = ["."]\n'
            + '[wairu.plugins.shell]\nallowed_dirs = ["."]\n'
        )
        Path("verify.py").write_text(
            f"from answer import value\nassert value == {expected_value}\n"
        )
        result = CliRunner().invoke(
            app,
            [
                "--config",
                "fixture.toml",
                *(["--trace-file", str(trace_file)] if trace_file else []),
                "-p",
                "Fix the value and run the verifier.",
                "--allowed-tools",
                "patch_file,run_command",
                "--output-format",
                "json",
            ],
        )
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.stdout)

    return provider, run


def test_legacy_feedback_closes_tool_catalog(coding_cli):
    provider, run = coding_cli
    output = run('[wairu.protocol]\ntool_role = "auto"\ntool_loop = "legacy"\n')
    assert provider.calls == ["read_file_lines"]
    assert provider.schemas[-1] == set()
    assert output["response"] == "Cannot continue without patch_file."
    assert Path("answer.py").read_text() == "value = 1\n"


@pytest.mark.parametrize(("loop", "limit", "expected"), [
    ("coding", 0, []),
    ("legacy", 0, []),
    ("coding", 1, ["read_file_lines"]),
    ("coding", 2, ["read_file_lines", "patch_file"]),
])
def test_configured_round_limit_disables_tools_for_the_final_request(coding_cli, loop, limit, expected):
    provider, run = coding_cli
    result = run(f'[wairu.protocol]\ntool_loop = "{loop}"\nmax_tool_rounds = {limit}\n')
    assert provider.calls == expected
    assert [bool(names) for names in provider.schemas] == [True] * limit + [False]
    assert [call["name"] for call in result["tool_calls"]] == expected
    assert Path("answer.py").read_text() == ("value = 2\n" if limit == 2 else "value = 1\n")
    if limit:
        assert result["tool_round_limit_reached"] == limit
        assert "This turn reached its tool round limit." in provider.prompts[-1]
        assert "verification that remains pending" in provider.prompts[-1]
        assert "If you need another tool" not in provider.prompts[-1]
        assert all("This turn reached its tool round limit." not in prompt for prompt in provider.prompts[:-1])
    else:
        assert "tool_round_limit_reached" not in result
        assert "This turn reached its tool round limit." not in provider.prompts[-1]


@pytest.mark.parametrize("protocol", ["auto", "off"])
@pytest.mark.parametrize("expected_value,answer", [(2, "Verified."), (3, "Verification failed.")])
def test_coding_feedback_can_read_edit_and_verify(coding_cli, protocol, expected_value, answer):
    provider, run = coding_cli
    result = run(
        f'[wairu.protocol]\ntool_role = "{protocol}"\n',
        expected_value=expected_value,
    )
    assert provider.calls == ["read_file_lines", "patch_file", "run_command"]
    assert [call["name"] for call in result["tool_calls"]] == provider.calls
    assert [call["ok"] for call in result["tool_calls"]] == [True, True, expected_value == 2]
    assert result["response"] == answer
    assert Path("answer.py").read_text() == "value = 2\n"


def test_metadata_trace_links_the_failing_verifier_without_tool_content(coding_cli, tmp_path):
    _, run = coding_cli
    trace = tmp_path / "run.jsonl"
    run('[wairu.protocol]\ntool_loop="coding"\n', expected_value=3, trace_file=trace)
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert trace.stat().st_mode & 0o777 == 0o600
    assert not any(secret in trace.read_text() for secret in
                   ["answer.py", "verify.py", "Verification failed", "value =", "old_string"])
    verifier = next(r for r in rows if r.get("tool") == "run_command")
    effect = next(r for r in rows if r["kind"] == "effect.failed")
    assert (effect["call"], effect["attempt"]) == (verifier["call"], verifier["attempt"])
    result = CliRunner().invoke(app, ["trace", "show", str(trace)])
    summary = json.loads(result.stdout)
    assert summary["closed"] and summary["missing_events"] == 0
    assert summary["counts"]["attempt.started"] == 4
    assert summary["provider_attempts"] == []
    assert summary["provider_capture"]["unavailable_calls"] == [{"attempt": n} for n in range(1, 5)]
