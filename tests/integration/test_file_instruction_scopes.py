"""Exercise recorded file-activated guidance through the real interactive entry point."""

import asyncio
import json
import multiprocessing
from inspect import signature

import pytest
from typer.testing import CliRunner

from tests.integration.test_coding_recovery import install_coding_provider
from tests.integration.test_coding_recovery import workspace as coding_workspace
from tests.integration.test_interactive_coding import _eventually, _stop
from tests.integration.test_interactive_handoff import _command
from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import default_journal
from wairu.sessions.trace import inspect_trace

workspace = coding_workspace


def _tool(wire_id, name, **arguments):
    return {
        "id": wire_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def _host(root, command, cut, reached, output):
    from wairu.cli.main import app
    from wairu.repl import session

    provider = install_coding_provider(root, None, reached)
    if cut:
        add = CodingReceipts.add

        async def after_activation(self, kind, *args, **kwargs):
            await add(self, kind, *args, **kwargs)
            if kind == "instructions.activated":
                reached.set()
                await asyncio.Event().wait()

        CodingReceipts.add = after_activation

    async def respond(*, context, **kwargs):
        delivered = [{"role": m.role, "content": m.content, "tool": m.tool_call_id} for m in context]
        with (root / "guidance-requests.jsonl").open("a") as stream:
            stream.write(json.dumps(delivered) + "\n")
        ids = [m.tool_call_id for m in context if m.role == "tool"]
        if not ids:
            calls = [
                _tool("first", "read_file_lines", path="modules/editor/target.py"),
                _tool("repeat", "read_file_lines", path="modules/editor/target.py"),
                _tool("denied", "read_file_lines", path="denied/private.py"),
            ]
        elif "edit" not in ids:
            calls = [
                _tool("edit", "patch_file", path="mutation/new/value.py", old_string="value = 1", new_string="value = 2"),
            ]
        else:
            return {"message": {"role": "assistant", "content": "Verified both scoped file operations."}}
        return {"message": {"role": "assistant", "content": "", "tool_calls": calls}}

    provider.chat_completion.side_effect = respond

    class Prompt:
        def __init__(self, **kwargs):
            self.prompts = iter(("Read the editor and update the other package.", "/quit")
                                if "--record-turns" in command else ("/quit",))

        async def prompt_async(self, label):
            if label.startswith("Approve patch_file"):
                return "yes"
            return next(self.prompts)

    session.PromptSession = Prompt
    result = CliRunner().invoke(app, ["--config", "fixture.toml", *command])
    output.put((result.exit_code, result.output, repr(result.exception)))


def _start(root, command, *, cut=False):
    ctx = multiprocessing.get_context("spawn")
    reached, output = ctx.Event(), ctx.Queue()
    process = ctx.Process(target=_host, args=(root, command, cut, reached, output))
    process.start()
    return process, reached, output


def _complete(root, command):
    process, _, output = _start(root, command)
    try:
        code, text, exception = output.get(timeout=50)
        assert code == 0, (text, exception)
        return text
    finally:
        _stop(process, output)


@pytest.mark.parametrize("break_source", [False, True], ids=["killed_after_commit", "repaired_after_result"])
def test_file_scopes_follow_durable_results_across_restarts(workspace, monkeypatch, break_source):
    from llmcore.api import LLMCore

    if "request_guidance" not in signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore mandatory request guidance")
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    cfg = workspace / "fixture.toml"
    cfg.write_text(cfg.read_text().replace(
        '[wairu.plugins.files]\nallowed_dirs=["."]',
        '[wairu.plugins.files]\nallowed_dirs=["modules","mutation"]',
    ) + "\n[wairu.project]\nscoped_instructions=true\n")
    (workspace / ".git").mkdir()
    (workspace / "AGENTS.md").write_text("Root launch rules.")
    sources = {
        "modules/AGENTS.md": "Module shared rules.",
        "modules/editor/target.py": "value = 1\n",
        "modules/sibling/AGENTS.md": "Untouched sibling rule.",
        "denied/AGENTS.md": "Denied guidance.",
        "denied/private.py": "Forbidden file contents.",
        "mutation/new/value.py": "value = 1\n",
        "mutation/new/WAIRU.md": "Rules discovered after a confirmed edit.",
    }
    for name, content in sources.items():
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    leaf = workspace / "modules/editor/WAIRU.md"
    old_rule = "Admitted editor revision."
    new_rule = "Editor rules after restart."
    if break_source:
        destination = workspace / "denied/AGENTS.md"
        leaf.symlink_to(destination)
    else:
        leaf.write_text(old_rule)
    captures = workspace / "captures"
    captures.mkdir()
    profile = ["run", "--engine", "lite", "--no-tui", "--trace-dir", str(captures), "--trace-context"]
    opening = [*profile, "--record-turns", "--session", "owner"]
    if break_source:
        assert "instruction_scope_unavailable" in _complete(workspace, opening)
        leaf.unlink()
    else:
        process, reached, output = _start(workspace, opening, cut=True)
        try:
            _eventually(process, output, reached.is_set)
        finally:
            _stop(process, output)

    [first] = captures.glob("*.jsonl")
    turn_id = inspect_trace(first)["turn_id"]
    before = _command(["turn", "show", turn_id])
    assert before["model_steps_settled"] == 1 and before["unsettled_model_step"] is None
    assert all(call["state"] == "settled" for call in before["calls"])
    if break_source:
        assert before["last_recovery_block"]["state"] == "instruction_scope_unavailable"
        assert before["file_instruction_scopes"] == []
        delivered_rule = new_rule
    else:
        [activation] = before["file_instruction_scopes"]
        assert activation["scope"] == "modules/editor" and activation["call_id"] == "first"
        assert before["instruction_sequence"] == activation["sequence"]
        delivered_rule = old_rule
    leaf.write_text(new_rule)

    response = _complete(workspace, [*profile, "--resume-turn", turn_id])
    assert "Verified both scoped file operations." in response
    sent = [json.loads(line) for line in (workspace / "guidance-requests.jsonl").read_text().splitlines()]
    assert len(sent) == 3 and old_rule not in sent[0][-1]["content"]
    for messages in sent[1:]:
        guidance = messages[-1]["content"]
        assert "Root launch rules." in guidance and "Module shared rules." in guidance and delivered_rule in guidance
        assert "Denied guidance." not in guidance and "Untouched sibling rule." not in guidance
        if not break_source:
            assert new_rule not in guidance
    assert "Rules discovered after a confirmed edit." not in sent[1][-1]["content"]
    assert "Rules discovered after a confirmed edit." in sent[2][-1]["content"]
    assert [(message["role"], message["tool"]) for message in sent[1][-4:-1]] == [
        ("tool", "first"), ("tool", "repeat"), ("tool", "denied"),
    ]
    assert (workspace / "mutation/new/value.py").read_text() == "value = 2\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"] * 3 + ["patch_file"]
    completed = _command(["turn", "show", turn_id])
    assert [(scope["scope"], scope["call_id"]) for scope in completed["file_instruction_scopes"]] == [
        ("modules/editor", "first"), ("mutation/new", "edit"),
    ]
    [second] = set(captures.glob("*.jsonl")) - {first}
    trace = inspect_trace(second)
    assert trace["closed"] and trace["turn_id"] == turn_id
    assert trace["instruction_bindings"] == [
        {"attempt": index, "journal_seq": scope["sequence"]}
        for index, scope in enumerate(completed["file_instruction_scopes"], 1)
    ]
    assert delivered_rule not in second.read_text() and "modules/editor/WAIRU.md" not in second.read_text()
    portable = workspace / "scope-export.jsonl"
    _command(["trace", "export", str(second), "--output", str(portable)])
    assert "instruction_sequence" not in portable.read_text() and "journal_seq" not in portable.read_text()
    prior = CodingReceipts(default_journal(), str(workspace), turn_id)
    prior.load()
    assert len(prior.approvals) == 1
