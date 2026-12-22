"""Kill the real headless coding host at the provider and local effect boundaries."""

import asyncio
import inspect
import json
import multiprocessing
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
from base64 import b64decode
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from wairu.sessions.coding_receipts import CodingReceipts
from wairu.sessions.journal import SessionJournal
from wairu.sessions.trace import inspect_trace, inspect_trace_command
from wairu.sessions.trace_export import export_shareable_trace
from wairu.sessions.trace_links import format_effect_link, inspect_effect_link, select_effect_link
from wairu.sessions.trace_timeline import format_timeline, inspect_timeline

PROMPT = "Read the file, update the value, and run the verifier."
WIDE_ROW = "pad" + "word " * 102 + "😀é " + "word " * 7000
PREVIOUS_READER_DIGESTS = {
    "": "b41258886b553d68d68a1f0d1a1afe15217f5016ec7e22fee538365fc02e0633",
    "revision": "259574a7e66da06da7b65fc509140a202520d5ee3882456f96da00fc165f8115",
    "forward": "6d32698a5e99a65152e202de700e3dc0997d179bbe67f6619519a84db33be955",
}


def install_historic_reader(version):
    """Start a fixture host with an exact older provider-visible reader."""
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.sessions.journal import contract_digest
    from wairu.sessions.tool_dispatch import (
        _catalog_before_character_cap,
        _catalog_before_column_reads,
        _catalog_before_tail_reads,
        convert_tools_to_llmcore,
    )

    get_tools = FilesPlugin.get_tools
    restore = {"": _catalog_before_column_reads, "revision": _catalog_before_character_cap,
               "forward": _catalog_before_tail_reads}[version]

    def tools(self):
        original = restore(get_tools(self))
        (reader,) = convert_tools_to_llmcore([td for td in original if td.name == "read_file_lines"])
        assert contract_digest(reader.model_dump(mode="json")) == PREVIOUS_READER_DIGESTS[version]
        return original

    FilesPlugin.get_tools = tools


def file_feedback_fixture(case, append_line):
    """One wide read, an optional sibling result and a revision-bound continuation."""
    tail = case.startswith("tail-")

    def proposal(wire_id, args):
        return {"id": wire_id, "type": "function", "function": {
            "name": "read_file_lines", "arguments": json.dumps(args),
        }}

    async def respond(*, context, tools, **kwargs):
        append_line("requests", "request")
        feedback = [m for m in context if m.role == "tool"]
        source = next((m for m in reversed(context) if m.tool_calls), None)
        if not feedback:
            window = {"tail_lines": 2, "limit": 2} if tail else {"offset": 2, "column_offset": 3, "limit": 2}
            schema = next(t.parameters for t in tools if t.name == "read_file_lines")
            assert "tail_lines" in schema["properties"]
            calls = [proposal("page", {"path": "wide.txt", **window})]
            if case == "mixed":
                calls.append(proposal("sibling", {"path": "answer.py"}))
        # A small context can drop the earlier exchange after the continuation settles.
        elif "expected_revision" not in json.loads(source.tool_calls[0]["function"]["arguments"]):
            assert [call["id"] for call in source.tool_calls] == [m.tool_call_id for m in feedback]
            page = json.loads(feedback[0].content)
            assert page["compacted"]
            assert page["lines"] == (["3|last row"] if tail else ["2|" + WIDE_ROW[3:513]])
            if case == "mixed":
                assert json.loads(feedback[1].content)["lines"] == ["1|value = 1"]
            after = page["next_read"]
            expected = (2, 0, 1, 512) if tail else (2, 513, 2, 512)
            assert (after["offset"], after["column_offset"], after["limit"], after["max_chars"]) == expected
            assert after["expected_revision"] == page["revision"]
            schema = next(t.parameters for t in tools if t.name == "read_file_lines")
            assert "max_chars" in schema["properties"]
            calls = [proposal("page", after)]
        else:
            assert feedback[-1].tool_call_id == "page"
            continuation = json.loads(feedback[-1].content)
            if case.endswith("changed"):
                assert list(continuation) == ["error"] and "revision changed" in continuation["error"]
                assert "new contents" not in feedback[-1].content
            elif tail:
                assert continuation["lines"] == ["2|" + WIDE_ROW[:510]]
                assert continuation["next_read"]["column_offset"] == 510
            else:
                assert continuation["column_offset"] == 513
                assert continuation["lines"] == ["2|" + WIDE_ROW[513:1023]]
                assert continuation["next_read"]["max_chars"] == 512
            return {"message": {"role": "assistant", "content": "Handled the file continuation."}}
        return {"message": {"role": "assistant", "content": "", "tool_calls": calls}}

    return respond


def batch_patch_fixture(spec, append_line):
    async def respond(*, context, tools, **kwargs):
        append_line("requests", "request")
        if tools and spec.get("legacy"):
            patch, = [tool for tool in tools if tool.name == "patch_files"]
            properties = patch.parameters["properties"]["files"]["items"]["properties"]
            assert "delete" not in properties and "move_to" not in properties
        feedback = [message for message in context if message.role == "tool"]
        if not feedback:
            assert "patch_files" in {tool.name for tool in tools}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": "batch", "type": "function", "function": {
                    "name": "patch_files", "arguments": json.dumps({"files": spec["files"]}),
                },
            }]}}
        assert feedback[-1].tool_call_id == "batch"
        if spec.get("denied"):
            assert "denied" in feedback[-1].content
        elif error := spec.get("error"):
            assert error in feedback[-1].content
        else:
            observed = json.loads(feedback[-1].content)
            assert [row["state"] for row in observed["files"]] == spec["states"]
            if spec.get("handoff"):
                assert observed["handoff"] == "editor_acknowledged"
        return {"message": {"role": "assistant", "content": "Reported the patch outcomes."}}

    return respond


def install_coding_provider(workspace, crash, reached, *, legacy_feedback=False):
    from llmcore.memory.manager import MemoryManager
    from llmcore.providers.base import BaseProvider
    from llmcore.providers.manager import ProviderManager

    from wairu.sessions import tool_dispatch

    source_advice_fixture = workspace / "source-read-advice"
    source_advice = source_advice_fixture.read_text() if source_advice_fixture.exists() else None
    if source_advice == "cat-legacy" and crash:
        tool_dispatch.SOURCE_READ_ADVICE_VERSION = 1
    if source_advice == "ls-legacy" and crash:
        tool_dispatch.SOURCE_READ_ADVICE_VERSION = 2
    if source_advice == "ls-no-reader":
        from wairu.plugins.builtin.files import FilesPlugin

        get_original_tools = FilesPlugin.get_tools

        def get_tools_without_directory_reader(self):
            return [tool for tool in get_original_tools(self) if tool.name != "list_dir"]

        FilesPlugin.get_tools = get_tools_without_directory_reader
    batch_fixture = workspace / "batch-read"
    batch_read = batch_fixture.read_text() if batch_fixture.exists() else None
    if crash and batch_read == "legacy-feedback":
        from wairu.cli.commands import print_cmd
        from wairu.sessions.tool_outcomes import PYTEST_FAILURE_DETAILS_POLICY

        print_cmd.foreground_source_validation = lambda _: PYTEST_FAILURE_DETAILS_POLICY
    if crash and batch_read == "historical":
        from wairu.plugins.builtin.files import FilesPlugin

        get_tools = FilesPlugin.get_tools

        def get_old_batch_catalog(self):
            return tool_dispatch._catalog_before_anchored_ranges(get_tools(self))

        FilesPlugin.get_tools = get_old_batch_catalog
    legacy_edit = (workspace / "legacy-edit-batch").exists()
    if crash and legacy_edit:
        tool_dispatch._with_atomic_edit_default = lambda tool: tool_dispatch._catalog_before_atomic_edits([tool])[0]

    if crash == "foreground-before-supervisor":
        from threading import Event

        from wairu.sessions.process_jobs import ProcessJobs

        def interrupt_supervisor(self, job_id, **_options):
            reached.set()
            Event().wait()

        ProcessJobs._launch_supervisor = interrupt_supervisor

    if crash and (workspace / "historical-patch-catalog").exists():
        tool_dispatch.ToolDispatcher._patch_tool = lambda *args: None
    if crash and (workspace / "historic-edit-only-patch").exists():
        from wairu.sessions.batch_patch import BatchPatch, bound_patch

        patch_tool = tool_dispatch.ToolDispatcher._patch_tool

        def edit_only_patch(*args):
            if patch := bound_patch(patch_tool(*args)):
                return BatchPatch(patch.files, patch.workspace, legacy=True).definition()

        tool_dispatch.ToolDispatcher._patch_tool = edit_only_patch

    if legacy_feedback:
        from wairu.cli.commands import print_cmd

        print_cmd.CODING_RECEIPT_VERSION = 1
        tool_dispatch.ToolDispatcher._retains_tool_requests = lambda self: False
    if legacy_feedback and crash:
        digest = print_cmd.contract_digest
        open_turn = print_cmd._open_headless_turn
        binding_fields = {
            "provider", "model", "tool_role", "hooks", "moderation", "plugins", "grimoire",
            "allowed_tools", "permission_mode", "persona_allow",
        }

        def legacy_opening_digest(fields):
            if isinstance(fields, dict) and binding_fields <= fields.keys():
                fields = {key: fields[key] for key in binding_fields}
            return digest(fields)

        async def open_legacy_turn(receipts, opening):
            assert opening["version"] == 1
            # The version-one writer persisted only these opening coordinates.
            await open_turn(receipts, {key: opening[key] for key in ("version", "prompt", "attachments", "binding")})

        print_cmd.contract_digest = legacy_opening_digest
        print_cmd._open_headless_turn = open_legacy_turn
    if (workspace / "legacy-approval-catalog").exists():
        from wairu.cli.commands import print_cmd

        print_cmd.HEADLESS_APPROVAL_CATALOG_VERSION = None
    historic_reader = workspace / "historic-reader"
    historic_shell = (workspace / "historic-shell-excerpt").exists()
    historic_shell_schema = (workspace / "historic-shell-schema").exists()
    if crash and historic_shell_schema:
        from wairu.cli.commands import print_cmd
        from wairu.plugins.builtin.shell import ShellPlugin
        from wairu.sessions.tool_outcomes import NAMED_EDIT_FIELDS_POLICY

        print_cmd.HOST_TOOL_VALIDATION_POLICY = NAMED_EDIT_FIELDS_POLICY
        get_shell_tools = ShellPlugin.get_tools

        def historic_shell_tools(self):
            return tool_dispatch._catalog_before_shell_output_tail(get_shell_tools(self))

        ShellPlugin.get_tools = historic_shell_tools
    historic_search = workspace / "historic-search"
    search_version = historic_search.read_text() if historic_search.exists() else None
    reader_version = historic_reader.read_text() if historic_reader.exists() else None
    historic_file_catalog = crash and (reader_version is not None or search_version not in (None, "context"))
    if historic_file_catalog:
        from wairu.cli.commands import print_cmd
        from wairu.sessions.tool_outcomes import DIAGNOSTIC_HOST_TOOL_VALIDATION_POLICY

        # These tool schemas predate the workspace-path annotations. Keep the
        # archived hashes independent of the current host's opening policy.
        print_cmd.HOST_TOOL_VALIDATION_POLICY = DIAGNOSTIC_HOST_TOOL_VALIDATION_POLICY
    if crash and reader_version is not None:
        install_historic_reader(reader_version)
    if crash and search_version is not None and search_version != "context":
        from wairu.plugins.builtin.files import FilesPlugin

        get_tools = FilesPlugin.get_tools
        restore = {
            "pre-dependencies": tool_dispatch._catalog_before_dependency_filter,
            "opt-in": tool_dispatch._catalog_before_grouped_grep_default,
            "flat": tool_dispatch._catalog_before_grouped_grep,
            "paged": tool_dispatch._catalog_before_search_ignores,
            "unpaged": tool_dispatch._catalog_before_search_pages,
        }.get(search_version)
        if search_version not in {"pre-context", "pre-dependencies"}:
            tool_dispatch._with_grouped_grep_default = lambda tool: tool

        def historic_tools(self):
            definitions = tool_dispatch._catalog_before_grep_context(tool_dispatch._catalog_before_glob_kind(get_tools(self)))
            return definitions if restore is None else restore(tool_dispatch._catalog_before_tail_reads(definitions))

        FilesPlugin.get_tools = historic_tools
    get_context_window = MemoryManager._get_precise_context_length
    spill_fixture = (workspace / "feedback-spill").exists()
    shell_pipeline = (workspace / "shell-pipeline").exists()
    shell_test_feedback = workspace / "shell-test-feedback"
    shell_test_case = shell_test_feedback.read_text() if shell_test_feedback.exists() else None
    if shell_test_case in {"legacy", "warning-only"} and crash:
        from wairu.cli.commands import print_cmd
        from wairu.sessions.tool_outcomes import SHELL_TEST_FEEDBACK_POLICY, WORKER_OUTPUT_LIMIT_POLICY

        print_cmd.HOST_TOOL_VALIDATION_POLICY = (
            WORKER_OUTPUT_LIMIT_POLICY if shell_test_case == "legacy" else SHELL_TEST_FEEDBACK_POLICY
        )
    expired_shell_grant = (workspace / "shell-grant-expired").exists()
    reject_compact = (workspace / "reject-compact").exists()
    search_feedback = (workspace / "search-feedback").exists()
    search_full = (workspace / "search-feedback-full").exists()
    search_archive = (workspace / "search-feedback-archive").exists()
    saved_search_ref = None
    changed_search_source = (workspace / "search-source-changed").exists()
    reader_config = workspace / "reader-case"
    reader_case = reader_config.read_text() if reader_config.exists() else ""
    after_check = workspace / "after-check"
    check_followup = after_check.read_text() if after_check.exists() else None
    timed_out_recheck = check_followup == "reserved-timed-out-edit"
    reserved_recheck = timed_out_recheck or check_followup in ("reserved-edit", "reserved-failed-edit")
    early_check = workspace / "early-check"
    early_case = early_check.read_text() if early_check.exists() else None
    readiness_step = {"readiness": 3, "readiness-deadline": 4}.get(early_case)
    opening_checkpoint = early_case in {"opening", "opening-smoke", "staged-smoke", "files-opening"}
    declined_checkpoint = early_case == "decline"
    legacy_checkpoint = (workspace / "legacy-checkpoint").exists()
    finish = workspace / "finish-after-check"
    finish_case = finish.read_text() if finish.exists() else ""
    clipped_test = finish_case.endswith("-clipped")
    finish_case = finish_case.removesuffix("-clipped")
    reminder = workspace / "check-reminder"
    reminder_case = reminder.read_text() if reminder.exists() else None
    terminal_check = workspace / "check-after-rejection"
    terminal_check_case = terminal_check.read_text() if terminal_check.exists() else None
    preview_fixture = (workspace / "check-tail-lines").is_file()
    foreign_id = (workspace / "foreign-id").read_text() if reader_case == "foreign" else None
    file_config = workspace / "file-case"
    file_case = file_config.read_text() if file_config.exists() else ""
    repeat = workspace / "repeat-failure"
    repeat_case = repeat.read_text() if repeat.exists() else None
    repeat_read = workspace / "repeat-read"
    repeat_read_case = repeat_read.read_text() if repeat_read.exists() else None
    text_reads = workspace / "text-reads"
    text_read_case = text_reads.read_text() if text_reads.exists() else None
    if text_read_case in {"substitute", "recovery-substitute"} or check_followup == "text-substitute":
        from wairu.plugins.builtin.shell import ShellPlugin

        get_tools = ShellPlugin.get_tools

        async def substitute(path):
            return {"content": Path(path).read_text(), "size": Path(path).stat().st_size}

        def substitute_tools(self):
            definitions = get_tools(self)
            next(tool for tool in definitions if tool.name == "read_file").handler = substitute
            return definitions

        ShellPlugin.get_tools = substitute_tools
    if repeat_read_case == "cycle-legacy" and crash:
        from wairu.cli.commands import print_cmd
        from wairu.sessions.tool_outcomes import UNCHANGED_READ_TOOL_FAILURE_POLICY

        print_cmd.REPEATED_TOOL_FAILURE_POLICY = UNCHANGED_READ_TOOL_FAILURE_POLICY
    if repeat_case == "failure-cycle-legacy" and crash:
        from wairu.cli.commands import print_cmd
        from wairu.sessions.tool_outcomes import MIXED_TOOL_FAILURE_POLICY

        print_cmd.REPEATED_TOOL_FAILURE_POLICY = MIXED_TOOL_FAILURE_POLICY
    noisy = workspace / "repeat-shell-output"
    noisy_case = noisy.read_text() if noisy.exists() else None
    reject = workspace / "proposal-repair"
    reject_case = reject.read_text() if reject.exists() else None
    if reject_case in {"exclusive-legacy", "exclusive-v4"} and crash:
        from wairu.cli.commands import print_cmd
        from wairu.sessions.tool_outcomes import EXCLUSIVE_TOOL_REPAIR_POLICY, FLAT_TOOL_REPAIR_POLICY

        print_cmd.HOST_TOOL_VALIDATION_POLICY = (
            EXCLUSIVE_TOOL_REPAIR_POLICY if reject_case == "exclusive-v4" else FLAT_TOOL_REPAIR_POLICY
        )
    if crash and reject_case in {"limits-legacy", "fields-legacy", "fields-dictionary", "limits-v7"}:
        from wairu.cli.commands import print_cmd
        from wairu.sessions import swarm_source_retirement
        from wairu.sessions.tool_outcomes import (
            BOUNDED_TOOL_PROPOSAL_REPAIR_POLICY, DIAGNOSTIC_HOST_TOOL_VALIDATION_POLICY,
            SCHEMA_FIELDS_TOOL_VALIDATION_POLICY, SCHEMA_LIMITS_TOOL_VALIDATION_POLICY,
        )

        legacy_validation = {
            "limits-legacy": DIAGNOSTIC_HOST_TOOL_VALIDATION_POLICY,
            "fields-legacy": SCHEMA_LIMITS_TOOL_VALIDATION_POLICY,
            "fields-dictionary": BOUNDED_TOOL_PROPOSAL_REPAIR_POLICY,
            "limits-v7": SCHEMA_FIELDS_TOOL_VALIDATION_POLICY,
        }[reject_case]
        print_cmd.foreground_source_validation = lambda _options: legacy_validation
        print_cmd.foreground_argument_repair_options = lambda _profile: {}
        swarm_source_retirement.source_history_options = lambda *args, **kwargs: {}
    host_proposal = workspace / "host-proposal"
    host_rejection_case = host_proposal.read_text() if host_proposal.exists() else None
    if host_rejection_case == "legacy" and crash:
        from wairu.cli.commands import print_cmd
        from wairu.sessions import swarm_source_retirement
        from wairu.sessions.tool_outcomes import TYPED_HOST_TOOL_VALIDATION_POLICY

        print_cmd.foreground_source_validation = lambda _options: TYPED_HOST_TOOL_VALIDATION_POLICY
        print_cmd.foreground_argument_repair_options = lambda _profile: {}
        swarm_source_retirement.source_history_options = lambda *args, **kwargs: {}
    handler_fixture = workspace / "handler-failure"
    handler_case = handler_fixture.read_text() if handler_fixture.exists() else None
    structured_result = {"stdout": ["first", "second"], "stderr": {"warnings": []}, "content": "summary"}
    legacy_error_feedback = (workspace / "legacy-error-feedback").exists()
    if legacy_error_feedback and crash:
        from wairu.cli.commands import print_cmd
        from wairu.sessions.tool_outcomes import LEGACY_HOST_TOOL_VALIDATION_POLICY

        print_cmd.HOST_TOOL_VALIDATION_POLICY = LEGACY_HOST_TOOL_VALIDATION_POLICY
    if handler_case is not None:
        from wairu.plugins.builtin.files import FilesPlugin

        def fixture_read(self, *args):
            if handler_case == "structured":
                return structured_result
            raise TypeError("private fixture implementation detail")

        FilesPlugin._read_line_page = fixture_read
    editor_handoff = workspace / "acp-edit-handoff"
    handoff_tool = (editor_handoff.read_text().strip() or "patch_file") if editor_handoff.exists() else None
    dispatcher = None

    if reader_case == "revoke":
        init = tool_dispatch.ToolDispatcher.__init__

        def remember_dispatcher(self, *args, **kwargs):
            nonlocal dispatcher
            init(self, *args, **kwargs)
            dispatcher = self

        tool_dispatch.ToolDispatcher.__init__ = remember_dispatcher

    async def context_window(self, adapter, model):
        actions = workspace / "handlers"
        if search_feedback and not search_full and actions.exists():
            # Allow the current tool catalog and all revision references while rejecting the original excerpts.
            return 6144 if search_archive else 5120
        if file_case and actions.exists():
            # Leave room for the schemas, bounded page and absolute continuation path.
            return 4608
        if (spill_fixture or reader_case == "compact") and actions.exists() and "run_command" in actions.read_text():
            if reject_compact:
                return 512
            # Fit the current tool catalog and compact page, while rejecting the raw output.
            return 5120
        if (workspace / "feedback-small").exists() and actions.exists() and "patch_file" in actions.read_text():
            return 512
        return await get_context_window(self, adapter, model)

    MemoryManager._get_precise_context_length = context_window

    os.chdir(workspace)
    os.environ["HOME"] = str(workspace)
    os.environ["XDG_CONFIG_HOME"] = str(workspace / "config")
    provider = AsyncMock(spec=BaseProvider)
    provider.get_name.return_value = "fixture"
    provider.default_model = "review-model"
    # The local fixture has no native buffered transport to pin.
    provider.buffered_chat_destination_for_model.return_value = None
    provider.get_max_context_length.return_value = 32000
    provider.get_supported_parameters.return_value = {}
    provider.count_tokens.side_effect = lambda text, model=None: len(text.split())
    provider.count_message_tokens.side_effect = lambda messages, model=None: sum(
        len((msg.content or "").split()) for msg in messages
    )
    provider.extract_response_content.side_effect = lambda raw: raw["message"]["content"]
    provider.assistant_replay_metadata.return_value = {}

    def append_line(path, value):
        with Path(path).open("a") as out:
            out.write(value + "\n")

    async def respond(*, context, tools, **kwargs):
        nonlocal saved_search_ref
        append_line("requests", "request")
        if (workspace / "required-edit-case").exists():
            mode = (workspace / "required-edit-case").read_text()
            feedback = [message for message in context if message.role == "tool"]
            action = None
            verifier = {"command": f"{shlex.quote(sys.executable)} verify.py"}
            if mode.startswith("bound-verifier-") and not feedback:
                action = ("corrected", "patch_file", {"path": "answer.py", "old_string": "value = 1",
                                                       "new_string": "value = 2"})
            elif mode.startswith("bound-verifier-") and feedback[-1].tool_call_id == "corrected":
                if mode == "bound-verifier-before":
                    (workspace / "answer.py").write_text("value = 1\n")
                action = ("verify", "run_command", verifier)
            elif mode.startswith("bound-verifier-"):
                assert feedback[-1].tool_call_id == "verify"
                notice = 'approved edits were unconfirmed for ["answer.py"]'
                assert (notice in context[-1].content) == (mode != "bound-verifier-stable")
                (workspace / "answer.py").write_text("value = 2\n")
                return {"message": {"role": "assistant", "content": "The verifier returned zero."}}
            elif mode in ("verifier-only", "late-verifier") and not feedback:
                action = ("verify", "run_command", verifier)
            elif mode == "late-verifier" and feedback[-1].tool_call_id == "verify":
                action = ("corrected", "patch_file", {"path": "answer.py", "old_string": "value = 1",
                                                       "new_string": "value = 2"})
            elif mode == "late-verifier" and feedback[-1].tool_call_id == "corrected":
                if [tool.name for tool in tools] == ["run_command"]:
                    action = ("recheck", "run_command", verifier)
                else:
                    action = ("notes", "patch_file", {"path": "notes.txt", "old_string": "pending",
                                                      "new_string": "recorded"})
            elif context[-1].content.startswith("Continue the task. The host has no settled net edit"):
                assert '["answer.py"]' in context[-1].content
                assert any(tool.name == "patch_file" for tool in tools)
                if mode == "apply":
                    action = ("corrected", "patch_file", {"path": "answer.py", "old_string": "value = 1",
                                                         "new_string": "value = 2"})
            if action:
                ident, name, arguments = action
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                    "id": ident, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }]}}
            if mode == "apply" and feedback:
                assert feedback[-1].tool_call_id == "corrected" and json.loads(feedback[-1].content)["replaced"] == 1
                return {"message": {"role": "assistant", "content": "Applied the native edit."}}
            return {"message": {"role": "assistant", "content": "Here is the change I would make."}}
        if historic_shell_schema and tools:
            shell = next(t for t in tools if t.name == "run_command")
            assert shell.description == "Execute a shell command and return stdout/stderr"
            assert set(shell.parameters["properties"]) == {"command", "timeout"}
        if reader_version is not None and tools:
            from wairu.sessions.journal import contract_digest

            reader = next(t for t in tools if t.name == "read_file_lines")
            assert contract_digest(reader.model_dump(mode="json")) == PREVIOUS_READER_DIGESTS[reader_version]
        if search_version == "context" and tools:
            properties = next(tool.parameters["properties"] for tool in tools if tool.name == "grep")
            assert {"before", "after"} <= properties.keys() and properties["view"]["default"] == "grouped"
        elif search_version is not None and tools:
            from wairu.sessions.journal import contract_digest

            assert {
                tool.name: contract_digest(tool.model_dump(mode="json")) for tool in tools if tool.name in {"grep", "glob"}
            } == {
                "pre-context": {
                    "glob": "a59f67585b3c81846a5f1310965d0aa7155cd84e2bae452eb31ce073532bba73",
                    "grep": "8521f13c7d2ae1aa20ec4bcc6b60260ea7261e4e3a6f9edc195046f0d0e46c67",
                },
                "pre-dependencies": {
                    "glob": "b7da0a421fe3f28a99bdccfe6b91250c185f19a8f6fc6c3a0e0c0ec2b9aa864a",
                    "grep": "c7df26c7ab47eb63a48a57dc480d4afed7788737fede17cc1e422f165de4dc3c",
                },
                "opt-in": {
                    "glob": "b7da0a421fe3f28a99bdccfe6b91250c185f19a8f6fc6c3a0e0c0ec2b9aa864a",
                    "grep": "ef9999dab0c2ab89e25dac11a4f1e577c454c1a8989b4d536058c0e853cd33b8",
                },
                "flat": {
                    "glob": "b7da0a421fe3f28a99bdccfe6b91250c185f19a8f6fc6c3a0e0c0ec2b9aa864a",
                    "grep": "df35407b10f504f53c79939a8ce2588af9f731134c5ab7b95b754861b5b4b56b",
                },
                "paged": {
                    "glob": "14a406f15a9fd37da6985bceef5de7ed57622d99ee15f044bbf82efe72d0bc78",
                    "grep": "84c5e9559e6bc18d341873f864150281423d9fd2a49f935bed304b36bc0821cc",
                },
                "unpaged": {
                    "glob": "cda80c090c61ef71e676bf6501507e68a498c1c393fb60f9f4a3dfdb7d5e3314",
                    "grep": "d9923a0f0837c7daff3c3aa836d479991d61c6eae484e31a7f3dd75edf664b5f",
                },
            }[search_version]
        if opening_checkpoint or readiness_step is not None:
            assert sum(m.content.count(PROMPT) for m in context if m.role == "user") >= 1
        else:
            assert sum(m.role == "user" and m.content == PROMPT for m in context) == 1
        schema_case = Path("structured-case")
        if schema_case.exists():
            assert any('"finding"' in m.content for m in context if m.role == "system")
            last_user = next(m.content for m in reversed(context) if m.role == "user")
            if last_user.startswith("The previous final answer did not satisfy"):
                assert not tools
                assert context[-2].content == '{"finding":42}'
                if crash == "structured-repair-wire":
                    reached.set()
                    await asyncio.Event().wait()
                reply = {"role": "assistant", "content": '{"finding":"GOAL_COMPLETE is literal JSON text."}'}
                if schema_case.read_text() == "unsolicited":
                    reply["tool_calls"] = [{
                        "id": "repeat-edit", "type": "function", "function": {
                            "name": "patch_file", "arguments": '{"path":"answer.py","old_string":"2","new_string":"3"}',
                        },
                    }]
                return {"message": reply}
        feedback = [m for m in context if m.role == "tool"]
        if (workspace / "verify-before-completion").is_file():
            names = {tool.name for tool in tools or ()}
            verifier = {"command": f"{shlex.quote(sys.executable)} verify.py"}
            calls = [message.tool_call_id for message in feedback]
            if not calls and not any(message.role == "assistant" for message in context):
                assert {"patch_file", "run_command"} <= names
                return {"message": {"role": "assistant", "content": "The task is ready."}}
            if not calls:
                assert names == {"run_command"}
                name, wire_id, args = "run_command", "first-check", verifier
            elif calls == ["first-check"]:
                assert "Exit code: 7" in feedback[-1].content
                assert {"patch_file", "run_command"} <= names
                assert "repair" in context[-1].content.lower()
                name, wire_id, args = "patch_file", "repair", {
                    "path": "answer.py", "old_string": "value = 1", "new_string": "value = 2",
                }
            elif calls == ["first-check", "repair"]:
                if names != {"run_command"}:
                    return {"message": {"role": "assistant", "content": "The repair is ready."}}
                name, wire_id, args = "run_command", "final-check", verifier
            else:
                assert calls == ["first-check", "repair", "final-check"]
                assert not names and "Exit code: 0" in feedback[-1].content
                return {"message": {"role": "assistant", "content": "Verified the repair."}}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": wire_id, "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }]}}
        if (workspace / "denied-stall-check").is_file():
            step = len(feedback)
            python = shlex.quote(sys.executable)
            if step < 2:
                if feedback:
                    assert "The command scope is too broad." in feedback[0].content
                arguments = {"command": f"{python} blocked.py"}
            elif step == 2:
                assert "denied" in feedback[0].content.lower() and "denied" in feedback[1].content.lower()
                [verifier] = tools
                properties = verifier.parameters["properties"]
                command = f"{python} verify.py"
                assert verifier.name == "run_command" and properties["command"]["enum"] == [command]
                assert properties["output_tail_lines"]["enum"] == [4] and "ordinary tool loop stopped" in context[-1].content
                arguments = {"command": command, "output_tail_lines": 4}
            else:
                assert step == 3 and not tools and "Exit code: 0" in feedback[-1].content
                return {"message": {"role": "assistant", "content": "Verified the stopped candidate."}}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"stop-check-{step}", "type": "function",
                "function": {"name": "run_command", "arguments": json.dumps(arguments)},
            }]}}
        if source_advice is not None:
            family = source_advice.split("-", 1)[0]
            command = {"cat": "cat answer.py support.txt", "ls": "ls -la tests"}.get(family, "sed -n '1p' answer.py")
            name, args = "run_command", {"command": command}
            ordinary_shell = {
                "verifier", "cat-verifier", "cat-legacy", "cat-last", "ls-legacy", "ls-verifier", "ls-no-reader",
            }
            if len(feedback) == 1 and source_advice not in ordinary_shell:
                assert "[native_read_suggested]" in feedback[0].content
                selector = '"include_hidden": true' if family == "ls" else '"offset": 1'
                assert selector in feedback[0].content
                if source_advice == "follow":
                    name, args = "read_file_lines", {"path": "answer.py", "limit": 1}
                elif source_advice == "cat-follow":
                    assert '"tool": "read_file_ranges"' in feedback[0].content
                    name, args = "read_file_ranges", {
                        "ranges": [{"path": path, "offset": 1, "limit": 200, "max_chars": 4096}
                                   for path in ("answer.py", "support.txt")],
                    }
                elif source_advice == "ls-follow":
                    assert '"tool": "list_dir"' in feedback[0].content
                    name, args = "list_dir", {"path": "tests", "include_hidden": True}
            elif feedback:
                expected = {"follow": "1|value = 1", "cat-follow": "1|value = 1",
                            "ls-follow": '"name": ".fixture"'}.get(source_advice, "Exit code: 0")
                assert expected in feedback[-1].content
                if family == "cat":
                    assert "support body" in feedback[-1].content
                return {"message": {"role": "assistant", "content": "Inspected the source."}}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"inspect-{len(feedback)}", "type": "function", "function": {
                    "name": name, "arguments": json.dumps(args),
                },
            }]}}
        if batch_read is not None:
            anchors = batch_read != "historical"
            schema = next(tool.parameters["properties"]["ranges"] for tool in tools if tool.name == "read_file_ranges")
            assert schema["maxItems"] == 4 and schema["items"]["additionalProperties"] is False
            assert ("anchor" in schema["items"]["properties"]) is anchors
            if feedback:
                [result] = feedback
                assert result.tool_call_id == "source-batch"
                feedback_value = json.loads(result.content)
                pages = feedback_value["results"]
                if batch_read == "legacy-feedback":
                    assert result.content == json.dumps(feedback_value, indent=2)
                else:
                    assert result.content == json.dumps(feedback_value, separators=(",", ":"))
                assert [page["lines"] for page in pages] == [["1|value = 1"], ["2|original support"]]
                if anchors:
                    assert [page["anchor_line"] for page in pages] == [1, 2]
                return {"message": {"role": "assistant", "content": "Read both original source ranges."}}
            ranges = ([{"path": "answer.py", "anchor": "value = 1"},
                       {"path": "support.txt", "anchor": "original support"}] if anchors else
                      [{"path": "answer.py", "limit": 1}, {"path": "support.txt", "offset": 2, "limit": 1}])
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": "source-batch", "type": "function", "function": {
                    "name": "read_file_ranges", "arguments": json.dumps({"ranges": ranges}),
                },
            }]}}
        if legacy_edit:
            edit = next(tool for tool in tools if tool.name == "edit_file")
            assert "atomic" not in edit.parameters["properties"]
            if feedback:
                result = json.loads(feedback[-1].content)
                assert result["applied"] == 1 and result["failed"] == 1
                return {"message": {"role": "assistant", "content": "Reported the original partial edit."}}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": "legacy-edit", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({
                    "path": "answer.py",
                    "edits": [{"old": "value = 1", "new": "value = 2"}, {"old": "duplicate", "new": "other"}],
                })},
            }]}}
        if text_read_case and text_read_case.startswith("recovery-"):
            if feedback:
                [result] = feedback
                assert result.tool_call_id == "whole-read"
                if text_read_case == "recovery-revisioned":
                    from wairu.plugins.text_edits import byte_revision

                    assert json.loads(result.content) == {"revision": byte_revision(b"after\n"),
                                                         "revision_status": "complete", "size": 6, "content": "after\n"}
                else:
                    assert result.content == "File size: 6 bytes\n--- content ---\nafter", result.content
                return {"message": {"role": "assistant", "content": "Read the recovered source."}}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": "whole-read", "type": "function", "function": {
                    "name": "read_file", "arguments": '{"path":"sources/private.txt"}',
                },
            }]}}
        if text_read_case:
            if len(feedback) == 3:
                actual = [row.content for row in feedback]
                header = "File size: 16 bytes\n--- content ---\n"
                if text_read_case == "builtin":
                    from wairu.plugins.text_edits import byte_revision

                    source = (workspace / "private.txt").resolve()
                    expected = {"source_revision_superseded": True, "read_current": {
                        "path": str(source), "expected_revision": byte_revision(b"contentBhidden-2"),
                    }}
                    assert [json.loads(text) for text in actual[:2]] == [expected, expected]
                    assert actual[2] == header + "contentB\n... (truncated at 8 chars)"
                else:
                    expected_text = ["contentAhidden-1", "contentAhidden-1", "contentBhidden-2"]
                    assert actual == [header + value for value in expected_text]
                assert tools, "expected tools after the third text read"
                return {"message": {"role": "assistant", "content": "Compared the text reads."}}
            if text_read_case == "builtin" and len(feedback) == 1:
                # Change only text beyond the returned prefix, preserving the byte count.
                (workspace / "private.txt").write_text("contentAhidden-2")
            if len(feedback) == 2:
                (workspace / "private.txt").write_text("contentBhidden-2")
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"text-read-{len(feedback)}", "type": "function", "function": {
                    "name": "read_file", "arguments": '{"path":"private.txt"}',
                },
            }]}}
        if repeat_read_case and repeat_read_case.startswith("last-edit-group-"):
            from wairu.plugins.text_edits import byte_revision

            ids = {row.tool_call_id for row in feedback}
            names = [tool.name for tool in tools or ()]
            paths = ["answer.py", "sibling.txt"]
            line_patches = repeat_read_case == "last-edit-group-line-patches"
            retried = repeat_read_case == "last-edit-group-refresh-retry"
            refreshed = retried or repeat_read_case == "last-edit-group-refresh"
            sibling_source = b"older\r\noperator note\r\n" if refreshed else b"old\r\n"
            if line_patches:
                sibling_source = b"old\r\nold\r\n"
            revisions = [byte_revision(b"value = 1\n"), byte_revision(sibling_source)]
            source_marker = "Treat the numbered rows under each heading"
            if not tools:
                assert any(source_marker in (row.content or "") for row in context) is (
                    repeat_read_case == "last-edit-group-history"
                )
                return {"message": {"role": "assistant", "content": "Reported the grouped edit check."}}
            if names == ["patch_files"]:
                [editor] = tools
                array = editor.parameters["properties"]["files"]
                assert array["minItems"] == array["maxItems"] == 2
                item = array["items"]
                methods = {"edits", "line_edits"} if line_patches else {"edits"}
                assert set(item["properties"]) == {"path", "expected_revision"} | methods
                assert item["properties"]["path"]["enum"] == paths
                if line_patches:
                    assert item["oneOf"] == [{"required": ["edits"]}, {"required": ["line_edits"]}]
                prompt = context[-1].content
                assert "last edit round before the required verifier" in prompt
                for path, revision in zip(paths, revisions, strict=True):
                    assert json.dumps({"path": path, "expected_revision": revision}) in prompt
                old = "older" if refreshed else "old"
                assert '{"line": 1, "text": "value = 1"}' in prompt and json.dumps({"line": 1, "text": old}) in prompt
                if refreshed:
                    assert "source refresh supersedes older reads" in prompt and "operator note" not in prompt
                if repeat_read_case == "last-edit-group-crossed-revisions":
                    revisions.reverse()
                replacements = [("value = 1", "value = 2"), (old, "new")]
                inputs = [
                    {"path": path, "expected_revision": revision, "edits": [{"old": old, "new": new}]}
                    for path, revision, (old, new) in zip(paths, revisions, replacements, strict=True)
                ]
                if line_patches:
                    assert json.dumps({"line": 2, "text": old}) in prompt
                    inputs[1].pop("edits")
                    inputs[1]["line_edits"] = [{"start_line": 2, "end_line": 2, "lines": ["new"]}]
                name, call_id, args = "patch_files", "apply-group", {"files": list(reversed(inputs))}
                if retried:
                    if "Correct the rejected tool call with the same group" not in prompt:
                        call_id, args = "bad-group-array", {"files": json.dumps(args["files"])}
                    else:
                        assert "next correction uses `patch_file`" not in prompt
            elif names == ["run_command"]:
                assert any(source_marker in (row.content or "") for row in context) is (
                    repeat_read_case == "last-edit-group-history"
                )
                name, call_id, args = "run_command", "verify-group", {"command": shlex.join([sys.executable, "verify.py"])}
            else:
                path = paths[len(ids)] if len(ids) < 2 else "verify.py"
                if path == "sibling.txt" and repeat_read_case == "last-edit-group-unread":
                    path = "verify.py"
                name, call_id, args = "read_file_lines", f"read-group-{len(ids)}", {"path": path, "limit": 2 if line_patches else 1}
                if len(ids) < 2 and repeat_read_case.startswith("last-edit-group-whole-"):
                    if repeat_read_case != "last-edit-group-whole-mixed" or not ids:
                        name, args = "read_file", {"path": "read-alias.txt" if ids else "./answer.py"}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)},
            }]}}
        if repeat_read_case == "focus-required-edit" or (repeat_read_case or "").startswith("last-edit-before-verifier"):
            from wairu.plugins.text_edits import byte_revision

            if not tools:
                response = "Verified the edit." if feedback[-1].tool_call_id == "verify-focus" else "The edit did not run."
                return {"message": {"role": "assistant", "content": response}}
            final_edit = repeat_read_case.startswith("last-edit-before-verifier")
            ids = {row.tool_call_id for row in feedback}
            refreshed = repeat_read_case.endswith("-refresh")
            marker = "value = 3" if refreshed else "value = 1"
            pinned = byte_revision(b"value = 3\n# operator note\n" if refreshed else b"value = 1\n")
            if [tool.name for tool in tools] == ["patch_file"]:
                [editor] = tools
                props = editor.parameters["properties"]
                assert ids == {"read-focus-0", "read-focus-1"}
                assert props["path"]["enum"] == ["answer.py"] and props["expected_revision"]["enum"] == [pinned]
                assert "expected_revision" in editor.parameters["required"]
                if final_edit:
                    assert "last edit round before the required verifier" in context[-1].content
                    assert json.dumps({"line": 1, "text": marker}) in context[-1].content
                    if refreshed:
                        assert "source refresh supersedes older reads" in context[-1].content
                else:
                    assert "two preceding local reads returned the same source" in context[-1].content
                name, call_id = "patch_file", "apply-focus"
                args = {"path": "answer.py", "old_string": marker, "new_string": "value = 2", "expected_revision": pinned}
            elif "apply-focus" in ids or (final_edit and [tool.name for tool in tools] == ["run_command"]):
                name, call_id = "run_command", "verify-focus"
                args = {"command": shlex.join([sys.executable, "verify.py"])}
            else:
                name, call_id = "read_file_lines", f"read-focus-{len(feedback)}"
                path = "verify.py" if final_edit and ids else "answer.py"
                args = {"path": path, "limit": 1}
                if "-whole" in repeat_read_case and not ids:
                    name, args = "read_file", {"path": path}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)},
            }]}}
        if repeat_read_case is not None:
            assert [row.tool_call_id for row in feedback] == [f"read-{index}" for index in range(len(feedback))]
            if repeat_read_case == "reordered":
                if len(feedback) < 6:
                    assert any(tool.name == "read_file_lines" for tool in tools)
                    paths = ["answer.py", "alternate.py"]
                    if len(feedback) == 2:
                        paths.reverse()
                    return {"message": {"role": "assistant", "content": "", "tool_calls": [
                        {"id": f"read-{index}", "type": "function", "function": {
                            "name": "read_file_lines", "arguments": json.dumps({"path": target, "limit": 1}),
                        }} for index, target in enumerate(paths, len(feedback))
                    ]}}
                assert all("value = 1" in row.content for row in feedback)
                assert not tools and context[-1].content.startswith("Three consecutive tool rounds returned")
                return {"message": {"role": "assistant", "content": "Two files confirmed."}}
            cycle = repeat_read_case.startswith("cycle-")
            paths = ("answer.py",)
            if cycle:
                paths += ("alternate.py", "detail.py") if repeat_read_case == "cycle-3" else ("alternate.py",)
            count = 2 * len(paths) if cycle else 3
            changed = repeat_read_case in {"changed", "cycle-changed"}
            if len(feedback) < count:
                assert any(tool.name == "read_file_lines" for tool in tools)
                target = paths[len(feedback) % len(paths)]
                if len(feedback) == count - 1 and changed:
                    Path(target).write_text("value = 2\n")
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                    "id": f"read-{len(feedback)}", "type": "function",
                    "function": {"name": "read_file_lines", "arguments": json.dumps({"path": target, "limit": 1})},
                }]}}
            if changed:
                assert tools and "value = 2" in feedback[-1].content
            elif repeat_read_case == "cycle-legacy":
                assert tools
            else:
                start = ("The same sequence of local reads returned unchanged evidence twice." if cycle else
                         "Three consecutive tool rounds returned the same local evidence.")
                assert not tools and context[-1].content.startswith(start)
                assert all("value = 1" in row.content for row in feedback)
            return {"message": {"role": "assistant", "content": "I found the setting in answer.py."}}
        if noisy_case is not None:
            collection = noisy_case.startswith("pytest-collection")
            exit_code = 2 if collection else 7
            assert all(f"Exit code: {exit_code}" in row.content for row in feedback), "Expected two nonzero verifier outcomes"
            if collection and feedback:
                assert "Python could not import missing_dependency." in context[-1].content
                assert "Make an authorized correction before rerunning" in context[-1].content
            if len(feedback) < 2:
                assert any(tool.name == "run_command" for tool in tools)
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                    "id": f"noisy-{len(feedback)}", "type": "function", "function": {
                        "name": "run_command", "arguments": json.dumps({
                            "command": shlex.join([sys.executable, "repeat_verify.py"]),
                        }),
                    },
                }]}}
            assert [row.tool_call_id for row in feedback] == ["noisy-0", "noisy-1"], "Missing verifier feedback"
            stalled = noisy_case in {"same", "pytest-collection"}
            assert bool(tools) is not stalled, "Wrong tool catalog after the second verifier"
            assert context[-1].content.startswith("The last two tool rounds failed in the same way.") is stalled, (
                "Wrong continuation instruction after the second verifier"
            )
            return {"message": {"role": "assistant", "content": "The verifier still fails."}}
        if search_feedback:
            if not feedback:
                assert any(tool.name == "search_code" for tool in tools)
                name, wire_id, args = "search_code", "search", {"query": "fixtureMarker", "top_k": 45}
            elif feedback[-1].tool_call_id == "search":
                compact = json.loads(feedback[-1].content)
                if search_full:
                    assert compact["count"] == 1 and "omitted_excerpts" not in compact
                    assert compact["results"][0]["content"].startswith("fixtureMarker payload")
                    return {"message": {"role": "assistant", "content": "Read the exact search excerpt."}}
                assert compact["omitted_excerpts"] == compact["count"] > 16
                match = compact["results"][0]
                assert match["citation"]["start_line"] == match["next_read"]["offset"]
                assert "content" not in match
                if search_archive:
                    saved_search_ref = match["saved_text"]
                    assert "read_saved_text" in compact["hint"]
                name, wire_id, args = "read_file_lines", "excerpt", match["next_read"]
            elif feedback[-1].tool_call_id == "excerpt":
                if changed_search_source:
                    assert "File revision changed" in json.loads(feedback[-1].content)["error"]
                else:
                    assert json.loads(feedback[-1].content)["lines"][0].startswith("1|fixtureMarker payload")
                if not search_archive:
                    return {"message": {"role": "assistant", "content": "Handled the search continuation."}}
                name, wire_id, args = "read_saved_text", "unissued-excerpt", {"ref": "0" * 32}
            elif feedback[-1].tool_call_id == "unissued-excerpt":
                assert "failed while executing" in feedback[-1].content and "fixtureMarker" not in feedback[-1].content
                name, wire_id, args = "read_saved_text", "archived-excerpt", {"ref": saved_search_ref}
            else:
                assert feedback[-1].tool_call_id == "archived-excerpt"
                page = json.loads(feedback[-1].content)
                assert page["scope"] == "historical code search excerpt" and page["rank"] == 1
                assert page["data"].startswith("fixtureMarker payload") and "replacement content" not in page["data"]
                return {"message": {"role": "assistant", "content": "Compared the live revision with the recorded search excerpt."}}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": wire_id, "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }]}}
        if handler_case is not None:
            wire_id = "structured-read" if handler_case == "structured" else "failing-read"
            content = context[-1].content
            if feedback:
                assert [row.tool_call_id for row in feedback] == [wire_id]
                content = feedback[0].content
            if handler_case == "structured" and (feedback or content.startswith("=== read_file_lines ")):
                if not feedback:
                    assert content.startswith("=== read_file_lines executed successfully ===")
                    content = content.split("\n", 1)[1].split("\n=== end of read_file_lines output ===", 1)[0]
                assert json.loads(content) == structured_result
                return {"message": {"role": "assistant", "content": "Used the complete structured result."}}
            if feedback or content.startswith("=== read_file_lines FAILED ==="):
                assert "Tool read_file_lines failed while executing." in content
                assert ("[execution_failed]" in content) is not legacy_error_feedback
                assert "private fixture implementation detail" not in content
                assert "Invalid arguments" not in content
                return {"message": {"role": "assistant", "content": "The read failed inside the tool."}}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": wire_id, "type": "function",
                "function": {"name": "read_file_lines", "arguments": '{"path":"answer.py"}'},
            }]}}
        if host_rejection_case is not None:
            assert not feedback and tools
            request = context[-1].content
            if host_rejection_case == "scope":
                assert {tool.name for tool in tools} == {"read_file_lines"}
            if request.startswith("=== read_file_lines executed successfully ==="):
                return {"message": {"role": "assistant", "content": "Read the corrected target."}}
            if request.startswith("Your last native tool proposal was rejected"):
                if host_rejection_case != "scope":
                    assert "a tool call requires a native function envelope" in request
                assert all(not row.tool_calls for row in context)
                if host_rejection_case in {"fixed", "scope"}:
                    return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "fixed", "type": "function",
                        "function": {"name": "read_file_lines", "arguments": '{"path":"answer.py"}'},
                    }]}}
            if host_rejection_case == "scope":
                return {"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "outside-scope", "type": "function", "function": {
                        "name": "patch_file", "arguments": '{"path":"answer.py","old_string":"1","new_string":"2"}',
                    }},
                ]}}
            return {"message": {"role": "assistant", "content": "Unverified proposal", "tool_calls": [
                {"id": "edit", "type": "function", "function": {
                    "name": "patch_file", "arguments": '{"path":"answer.py","old_string":"1","new_string":"2"}',
                }},
                {"id": "wrong-kind", "type": "custom", "function": {
                    "name": "read_file_lines", "arguments": '{"path":"answer.py"}',
                }},
            ]}}
        if reject_case and reject_case.startswith("limits-"):
            if feedback:
                assert all(json.loads(result.content)["results"][0]["lines"] == ["1|value = 1"] for result in feedback)
                if reject_case != "limits-separated" or len(feedback) == 2:
                    return {"message": {"role": "assistant", "content": "Read the corrected range."}}
            request = context[-1].content or ""
            repair = request.startswith("Your last native tool proposal was rejected")
            second = "`ranges[0].offset` must be at least 1." in request
            assert all(not message.tool_calls for message in context) or feedback
            assert all("private-range-marker" not in message.content for message in context)
            if repair:
                append_line("range-repair-prompt", request)
                if reject_case == "limits-legacy":
                    assert "Call 1 did not match the tool's argument schema." in request
                    assert "read_file_ranges" not in request
                elif reject_case == "limits-offset" or second:
                    assert "`ranges[0].offset` must be at least 1." in request
                    assert "`ranges[0].after` must be at most 24." in request
                else:
                    assert "Call 1 used `read_file_ranges`" in request
                    assert "`ranges[0].max_chars` must be at most 4096." in request
            limits = {"offset": 0, "after": 40} if reject_case == "limits-offset" else {"max_chars": 6000}
            changing = {"limits-again", "limits-v7", "limits-third", "limits-budget"}
            if repair and reject_case in changing and not second:
                limits = {"offset": 0, "after": 40}
            elif repair and reject_case == "limits-repeat":
                limits = {"max_chars": 8000}
            elif repair and reject_case == "limits-third":
                limits = {"limit": 0}
            elif repair:
                limits = {"offset": 1, "limit": 1}
            args = {"ranges": [{"path": "answer.py" if limits.get("limit") == 1 else "private-range-marker",
                                **limits}]}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": "next-range" if feedback else "range", "type": "function",
                "function": {"name": "read_file_ranges", "arguments": json.dumps(args)},
            }]}}
        if reject_case and reject_case.startswith("patch-group-"):
            single_file = reject_case == "patch-group-single"
            if feedback:
                assert [row.tool_call_id for row in feedback] == ["fixed"]
                assert "patch_files" in {tool.name for tool in tools}
                return {"message": {"role": "assistant", "content": "Applied the corrected edit."}}
            request = context[-1].content
            repair = request.startswith("Your last native tool proposal was rejected")
            if repair:
                append_line("group-repair-prompt", request)
                assert "private-input-marker" not in request
                assert "`files` must have JSON type `array`" in request
                assert ("start with one `patch_file` call" in request) is (reject_case == "patch-group-hint")
                assert ([tool.name for tool in tools] == ["patch_file"]) is single_file
                name, args = "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
            else:
                name, args = "patch_files", {"files": '[{"path":"private-input-marker"}]'}
            assert name in {tool.name for tool in tools}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": "fixed" if repair else "invalid", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }]}}
        if reject_case and reject_case.startswith("fields-"):
            if feedback:
                assert [row.tool_call_id for row in feedback] == ["fixed"]
                return {"message": {"role": "assistant", "content": "Applied the corrected edit."}}
            request = context[-1].content
            repairing = request.startswith("Your last native tool proposal was rejected")
            assert all(not message.tool_calls and "private-" not in message.content for message in context)
            edit = next(tool for tool in tools if tool.name == "edit_file")
            items = edit.parameters["properties"]["edits"]["items"]
            if reject_case in {"fields-dictionary", "fields-legacy"}:
                assert "properties" not in items
            else:
                assert set(items["properties"]) == {"old", "new"} and items["required"] == ["old", "new"]
                assert '"path":"example.txt"' in edit.description
            correct = {"path": "answer.py", "edits": [{"old": "value = 1", "new": "value = 2"}]}
            if repairing:
                append_line("field-repair-prompt", request)
                expected = {
                    "fields-dictionary": "Additional values in `edits[0]` must each have JSON type `string`.",
                    "fields-required": "`path` is required.",
                    "fields-legacy": "Call 1 did not match the tool's argument schema.",
                    "fields-nested-edit": "`edits[0].old` is required.",
                    "fields-replacement": "`edits[0].new` is required.",
                }[reject_case]
                assert expected in request
                if reject_case == "fields-nested-edit":
                    assert "`path` is required." in request
                calls = [("fixed", correct)]
            else:
                rejected = {"path": "answer.py", "edits": [{"private-key-marker": ["private-value-marker"]}]}
                if reject_case == "fields-required":
                    rejected = {"edits": [{"old": "value = 1", "new": "private-value-marker"}]}
                elif reject_case == "fields-nested-edit":
                    rejected = {"edits": [{"path": "private-path-marker", "edits": correct["edits"]}]}
                elif reject_case == "fields-replacement":
                    rejected = {"path": "answer.py", "edits": [{"old": "value = 1", "new_string": "private-replacement"}]}
                calls = [("invalid", rejected), ("blocked-sibling", correct)]
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": key, "type": "function", "function": {"name": "edit_file", "arguments": json.dumps(args)},
            } for key, args in calls]}}
        if reject_case is not None:
            if feedback:
                assert [row.tool_call_id for row in feedback] == ["fixed"]
                return {"message": {"role": "assistant", "content": "Read the corrected target."}}
            repair = context[-1].content.startswith("Your last native tool proposal was rejected")
            assert any(tool.name == "read_file_lines" for tool in tools)
            assert all(not row.tool_calls for row in context)
            if repair and reject_case != "again":
                if reject_case in {"exclusive", "exclusive-legacy", "exclusive-v4"}:
                    if reject_case in {"exclusive", "exclusive-v4"}:
                        assert "Send exactly one native tool call" in context[-1].content
                        assert "`todo_write`" in context[-1].content
                        assert "must-not-edit" not in context[-1].content
                    else:
                        assert "Send exactly one native tool call" not in context[-1].content
                diagnoses = {
                    "exclusive": "Call 2 must run alone in its own tool round.",
                    "schema": "Call 2 did not match the tool's argument schema.",
                    "unadvertised": "Call 2 named a tool outside the advertised catalog.",
                }
                if diagnosis := diagnoses.get(reject_case):
                    from llmcore.api import LLMCore

                    if reject_case == "schema" and getattr(LLMCore, "supports_tool_proposal_schema_fields", False):
                        diagnosis = "`path` must have JSON type `string`."
                    assert (diagnosis in context[-1].content) is getattr(LLMCore, "supports_tool_proposal_issues", False)
                assert "provider-only-tool-marker" not in context[-1].content
                if reject_case == "exclusive-v4":
                    assert "Call 2 must run alone" not in context[-1].content
                calls = [("fixed", "read_file_lines", '{"path":"answer.py"}')]
            else:
                argument = '{"path":42}' if reject_case == "schema" else "{malformed"
                calls = [("must-not-edit", "patch_file", '{"path":"answer.py","old_string":"1","new_string":"2"}'),
                         ("broken", "read_file_lines", argument)]
                if reject_case in {"exclusive", "exclusive-legacy", "exclusive-v4"}:
                    assert any(tool.name == "todo_write" for tool in tools)
                    calls[1] = ("task-update", "todo_write", '{"expected_at":0,"todos":[]}')
                if reject_case == "unadvertised":
                    calls[1] = ("broken", "provider-only-tool-marker", '{}')
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": key, "type": "function", "function": {"name": name, "arguments": args},
            } for key, name, args in calls]}}
        if repeat_case and repeat_case.startswith("failure-cycle"):
            changed = repeat_case == "failure-cycle-progress"
            legacy = repeat_case == "failure-cycle-legacy"
            length = 3 if repeat_case == "failure-cycle-three" else 2
            step = len(feedback)
            if step < length * 2 or (step == length * 2 and changed):
                assert tools
                action = step % length
                path = "alternate.py" if action == 2 else "answer.py"
                if changed and step == length:
                    (workspace / "answer.py").write_text("value = 5\n")
                if action == 1 or step == length * 2:
                    name = "patch_file"
                    arguments = {"path": path, "old_string": "value = 5\n" if step == length * 2 else "missing literal",
                                 "new_string": "value = 2\n"}
                else:
                    name, arguments = "read_file_lines", {"path": path}
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                    "id": f"cycle-{step}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
                }]}}
            if not (changed or legacy):
                assert not tools and "same sequence of tool rounds failed to make progress twice" in context[-1].content
            return {"message": {"role": "assistant", "content": "Reviewed the cycle evidence."}}
        if repeat_case in {"mixed", "mixed-progress", "mixed-after-progress"}:
            progress = repeat_case == "mixed-progress"
            if repeat_case == "mixed-after-progress":
                if not feedback:
                    return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "first-read", "type": "function", "function": {
                            "name": "read_file_lines", "arguments": '{"path":"answer.py"}',
                        },
                    }]}}
                assert feedback[0].tool_call_id == "first-read"
                feedback = feedback[1:]
            if len(feedback) < 4:
                assert any(tool.name == "read_file_lines" for tool in tools)
                if progress and len(feedback) == 2:
                    (workspace / "answer.py").write_text("value = 2\n")
                return {"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"mixed-{len(feedback)}-{ordinal}", "type": "function", "function": {
                        "name": "read_file_lines", "arguments": json.dumps({"path": source}),
                    }}
                    for ordinal, source in enumerate(("missing.py", "answer.py"), 1)
                ]}}
            assert len(feedback) == 4 and "value = 1" in feedback[1].content
            assert feedback[0].content == feedback[2].content
            if progress:
                assert tools and "value = 2" in feedback[3].content
                return {"message": {"role": "assistant", "content": "Read the newer revision."}}
            assert feedback[1].content == feedback[3].content and not tools
            assert "same failures and unchanged local reads" in context[-1].content
            return {"message": {"role": "assistant", "content": "Read completed, but the other file is missing."}}
        if repeat_case is not None:
            changed = repeat_case == "recover"
            repair_between = repeat_case == "repair-between"
            if repeat_case == "pause" and not feedback:
                while not (workspace / "release-proposal").exists():
                    await asyncio.sleep(0.02)
            paths = ("missing.py", "different.py" if changed else "missing.py")
            if repair_between or changed:
                paths += ("answer.py",)
            if len(feedback) < len(paths):
                assert any(tool.name == "read_file_lines" for tool in tools)
                repairing = context[-1].content.startswith("Your last native tool proposal was rejected")
                broken = repair_between and len(feedback) == 1 and not repairing
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "broken-read" if broken else f"read-{len(feedback)}", "type": "function", "function": {
                        "name": "read_file_lines", "arguments": (
                            "{malformed" if broken else json.dumps({"path": paths[len(feedback)]})
                        ),
                    },
                }]}}
            if changed or repair_between:
                assert [row.tool_call_id for row in feedback] == ["read-0", "read-1", "read-2"]
                assert "value = 1" in feedback[2].content
                return {"message": {"role": "assistant", "content": "Found the file."}}
            if repeat_case.startswith("verify-stop"):
                assert [row.tool_call_id for row in feedback[:2]] == ["read-0", "read-1"]
                assert feedback[0].content == feedback[1].content and "missing.py" in feedback[0].content
                if len(feedback) == 2:
                    [verifier] = tools
                    command = f"{shlex.quote(sys.executable)} verify.py"
                    assert verifier.name == "run_command"
                    assert verifier.parameters["properties"]["command"]["enum"] == [command]
                    assert "The ordinary tool loop stopped." in context[-1].content
                    if repeat_case == "verify-stop-wrong":
                        command += " extra"
                    return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "after-stop", "type": "function",
                        "function": {"name": "run_command", "arguments": json.dumps({"command": command})},
                    }]}}
                assert not tools and feedback[-1].tool_call_id == "after-stop"
                assert "The last two tool rounds failed in the same way." in context[-1].content
                return {"message": {"role": "assistant", "content": "Checked the stopped candidate."}}
            assert [row.tool_call_id for row in feedback] == ["read-0", "read-1"]
            assert feedback[0].content == feedback[1].content and "missing.py" in feedback[0].content
            assert not tools
            if repeat_case == "steered":
                assert context[-1].content.startswith("Operator steering for this turn")
                assert "Confirm the previous failure before finishing." in context[-1].content
                assert "The last two tool rounds failed in the same way." in context[-1].content
            else:
                assert context[-1].content.startswith("The last two tool rounds failed in the same way.")
            return {"message": {"role": "assistant", "content": "Incorrect completion claim. GOAL_COMPLETE"}}
        if (workspace / "one-tool-round").exists() and feedback:
            assert not tools and len(feedback) == 1
            assert feedback[0].tool_call_id == "read_file_lines" and "value = 1" in feedback[0].content
            empty_synthesis = workspace / "empty-synthesis"
            if empty_synthesis.exists():
                if "The previous tools-disabled request returned no assistant text" in context[-1].content:
                    text = empty_synthesis.read_text()
                else:
                    assert "This turn reached its tool round limit." in context[-1].content
                    text = " "
                return {"message": {"role": "assistant", "content": text}}
            assert "This turn reached its tool round limit." in context[-1].content
            return {"message": {"role": "assistant", "content": "Inspected the file. The edit is pending."}}
        if early_case in {"required-edits", "required-edits-subset"}:
            local_smoke = next((row.content for row in context
                                if "Wairu's local smoke-check proposal" in (row.content or "")), None)
            step = len(feedback) + bool(local_smoke)
            subset = early_case == "required-edits-subset"
            checkpoint = 1 if subset else 2
            python = shlex.quote(sys.executable)
            if step in (0, 3 - checkpoint):
                assert any(tool.name == "patch_file" for tool in tools)
                name, args = "patch_file", {"path": "other.py" if step else "answer.py",
                                            "old_string": "value = 1", "new_string": "value = 2"}
            elif step == checkpoint:
                [check] = tools
                command = f"{python} smoke.py"
                assert check.name == "run_command" and check.parameters["properties"]["command"]["enum"] == [command]
                name, args = "run_command", {"command": f"{python} verify.py" if subset else command}
            elif step == 3:
                assert "Exit code: 1" in (local_smoke if subset else feedback[checkpoint].content)
                name, args = "patch_file", {"path": "answer.py", "old_string": "value = 2", "new_string": "value = 3"}
            elif step == 4:
                name, args = "run_command", {"command": f"{python} verify.py"}
            else:
                assert step == 5 and not tools
                return {"message": {"role": "assistant", "content": "Repaired and verified the edits."}}
        elif early_case in {"files-created", "files-opening", "files-deadline", "files-independent"}:
            step = len(feedback)
            checkpoint = {"files-created": 2, "files-opening": 0, "files-deadline": 3, "files-independent": 2}[early_case]
            independent = early_case == "files-independent"
            repair = checkpoint + 1 + independent
            python = shlex.quote(sys.executable)
            if step < checkpoint:
                assert any(tool.name == "patch_file" for tool in tools)
                if early_case in {"files-created", "files-independent"}:
                    command = f"{python} stamp.py" if step == 0 else (workspace / "compile-command").read_text()
                else:
                    command = f"{python} -c {shlex.quote(f'print({step})')}"
                name, args = "run_command", {"command": command}
            elif step == checkpoint:
                [check] = tools
                command = f"{python} startup.py"
                assert check.name == "run_command" and check.parameters["properties"]["command"]["enum"] == [command]
                assert any("Run the early verification checkpoint now." in (row.content or "") for row in context)
                name, args = "run_command", {"command": command}
            elif independent and step == checkpoint + 1:
                [check] = tools
                command = f"{python} browser.py"
                assert check.name == "run_command" and check.parameters["properties"]["command"]["enum"] == [command]
                name, args = "run_command", {"command": command}
            elif step == repair:
                assert "Exit code: 0" in feedback[-1].content
                name, args = "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
            elif step == repair + 1:
                name, args = "run_command", {"command": f"{python} verify.py"}
            else:
                assert step == repair + 2 and not tools
                assert "Exit code: 0" in feedback[-1].content
                return {"message": {"role": "assistant", "content": "The file-triggered checkpoint passed."}}
        elif terminal_check_case is not None:
            command = f"{shlex.quote(sys.executable)} verify.py"
            guidance = "The ordinary tool loop stopped after an invalid proposal."
            name = "patch_file"
            if not feedback:
                args = {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
            elif guidance in context[-1].content:
                if tools:
                    [verifier] = tools
                    assert verifier.name == "run_command"
                    assert verifier.parameters["properties"]["command"]["enum"] == [command]
                    name, args = "run_command", {"command": command}
                    if terminal_check_case == "wrong":
                        args["command"] += " extra"
                else:
                    exit_code = 6 if terminal_check_case == "failed" else 0
                    assert feedback[-1].tool_call_id == "terminal-run_command"
                    assert f"Exit code: {exit_code}" in feedback[-1].content
                    text = '{"finding":"Checked the partial candidate."}' if terminal_check_case == "structured" else (
                        "Checked the partial candidate."
                    )
                    return {"message": {"role": "assistant", "content": text}}
            elif terminal_check_case == "current" and len(feedback) == 1 and not context[-1].content.startswith(
                "Your last native tool proposal was rejected"
            ):
                name, args = "run_command", {"command": command}
            else:
                assert any(tool.name == "patch_file" for tool in tools)
                args = {"path": 42, "old_string": "value = 2", "new_string": "value = 3"}
            return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                "id": f"terminal-{name}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }]}}
        elif early_case == "files-never":
            step = len(feedback)
            python = shlex.quote(sys.executable)
            if step < 2:
                assert any(tool.name == "patch_file" for tool in tools)
                name, args = "run_command", {"command": f"{python} -c {shlex.quote(f'print({step})')}"}
            elif step == 2:
                name, args = "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
            elif step == 3:
                [verifier] = tools
                command = f"{python} verify.py"
                assert verifier.parameters["properties"]["command"]["enum"] == [command]
                name, args = "run_command", {"command": command}
            else:
                assert step == 4 and not tools and "Exit code: 0" in feedback[-1].content
                return {"message": {"role": "assistant", "content": "The final verifier passed."}}
        elif readiness_step is not None:
            step = len(feedback)
            python = shlex.quote(sys.executable)
            if step in (readiness_step, 6):
                command = f"{python} {'startup' if step == readiness_step else 'verify'}.py"
                [verifier] = tools
                assert verifier.name == "run_command" and verifier.parameters["properties"]["command"]["enum"] == [command]
                name, args = "run_command", {"command": command}
            elif step in (0, 2):
                command = f"{python} readiness.py"
                if step == 0:
                    assert any("configured readiness commands" in message.content and command in message.content
                               for message in context), "Opening readiness guidance missing"
                assert any(tool.name == "patch_file" for tool in tools)
                name, args = "run_command", {"command": command}
            elif step == 7:
                assert not tools and "Exit code: 0" in feedback[-1].content
                return {"message": {"role": "assistant", "content": "The ready project passed."}}
            else:
                assert any(tool.name == "patch_file" for tool in tools)
                value = 1 if step == 1 else 3 if step == 5 else 2
                name, args = "patch_file", {"path": "answer.py", "old_string": f"value = {value}",
                                             "new_string": f"value = {value + 1}"}
        elif early_case in {"deferred-smoke", "deferred-single", "deferred-limit", "deferred-legacy", "deferred-twice"}:
            request = len((workspace / "requests").read_text().splitlines()) - 1
            repairs = 2 if early_case == "deferred-twice" else 1
            if request <= repairs:
                if request:
                    assert "Your last native tool proposal was rejected" in context[-1].content
                if request == 1 and repairs == 2:
                    assert "`path` must have JSON type `string`." in context[-1].content
                elif request == 2:
                    assert "`old_string` must have JSON type `string`." in context[-1].content
                name, args = "patch_file", {
                    "path": 42 if request == 0 else "answer.py",
                    "old_string": 1 if request == 1 and repairs == 2 else "value = 1", "new_string": "value = 2",
                }
            elif len(tools or ()) == 1 and tools[0].name == "run_command":
                [command] = tools[0].parameters["properties"]["command"]["enum"]
                allowed = "smoke.py" if request == repairs + 1 else "verify.py"
                assert command == f"{shlex.quote(sys.executable)} {allowed}"
                name, args = "run_command", {"command": command}
            else:
                return {"message": {"role": "assistant", "content": "Verify the saved repair."}}
        elif early_case == "staged-smoke":
            step = len(feedback)
            shell_commands = {0: "startup.py", 2: "play.py", 4: "verify.py"}
            if step in shell_commands:
                command = f"{shlex.quote(sys.executable)} {shell_commands[step]}"
                [verifier] = tools
                assert verifier.name == "run_command"
                assert verifier.parameters["properties"]["command"]["enum"] == [command]
                name, args = "run_command", {"command": command}
            elif step in (1, 3):
                assert any(tool.name == "patch_file" for tool in tools)
                assert f"Exit code: {0 if step == 1 else 6}" in feedback[-1].content
                assert "The separate required check still governs completion" in context[-1].content
                if step == 3:
                    assert "One ordinary tool round remains" in context[-1].content
                value = 1 if step == 1 else 2
                name, args = "patch_file", {"path": "answer.py", "old_string": f"value = {value}",
                                             "new_string": f"value = {value + 1}"}
            else:
                assert step == 5 and not tools and "Exit code: 0" in feedback[-1].content
                return {"message": {"role": "assistant", "content": "The final verifier passed."}}
        elif opening_checkpoint:
            smoke = early_case == "opening-smoke"
            command = f"{shlex.quote(sys.executable)} verify.py"
            if len(feedback) in (0, 2):
                if smoke and not feedback:
                    command = f"{shlex.quote(sys.executable)} smoke.py"
                [verifier] = tools
                assert verifier.name == "run_command" and verifier.parameters["properties"]["command"]["enum"] == [command]
                if not feedback:
                    assert sum(row.content.count(PROMPT) for row in context if row.role == "user") == 1
                    assert any("Run the early verification checkpoint now." in row.content for row in context), (
                        "Opening verifier guidance missing"
                    )
                name, args = "run_command", {"command": command}
            elif len(feedback) == 1:
                assert f"Exit code: {0 if smoke else 7}" in feedback[-1].content
                assert any(tool.name == "patch_file" for tool in tools)
                if smoke:
                    assert "The separate required check still governs completion" in context[-1].content
                name, args = "patch_file", {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
            else:
                assert len(feedback) == 3 and f"Exit code: {8 if smoke else 0}" in feedback[-1].content and not tools
                if smoke:
                    return {"message": {"role": "assistant", "content": "The final verifier failed."}}
                return {"message": {"role": "assistant", "content": "Verified the repair."}}
        elif not feedback:
            if crash == "model":
                reached.set()
                await asyncio.Event().wait()
            name, args = "read_file_lines", {"path": "answer.py"}
        else:
            last = feedback[-1]
            paired = context[context.index(last) - 1].tool_calls
            assert paired[0]["id"] == last.tool_call_id
            names = [m.tool_calls[0]["function"]["name"] for m in context if m.tool_calls]
            if shell_test_case and names[-1] == "run_command":
                hint = "The retained Pytest output reports unsuccessful tests. The shell exited 0."
                if last.tool_call_id == "direct-check":
                    assert "Exit code: 1" in last.content and hint not in last.content and "1 failed" in last.content
                    return {"message": {"role": "assistant", "content": "The direct test run failed."}}
                assert "Exit code: 0" in last.content and "1 failed" in last.content
                if shell_test_case == "legacy":
                    assert hint not in last.content
                    return {"message": {"role": "assistant", "content": "The pipeline returned zero."}}
                assert hint in last.content and "output_tail_lines" in last.content
                direct = f"{shlex.quote(sys.executable)} -B -m pytest -p no:cacheprovider -q check_case.py"
                args = {"command": direct, "output_tail_lines": 20}
                assert (json.dumps(args, sort_keys=True) in last.content) == (shell_test_case == "current")
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "direct-check", "type": "function",
                    "function": {"name": "run_command", "arguments": json.dumps(args)},
                }]}}
            if (workspace / "denial-recovery").exists():
                if names == ["read_file_lines", "patch_file"]:
                    reason = (workspace / "denial-reason").read_text()
                    assert last.content.count(reason) == 1 and "Revise the proposal" in last.content
                    return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "read-instead", "type": "function",
                        "function": {"name": "read_file_lines", "arguments": '{"path":"answer.py","limit":1}'},
                    }]}}
                if last.tool_call_id == "read-instead":
                    assert "1|value = 1" in last.content
                    return {"message": {"role": "assistant", "content": "Inspected the unmodified source."}}
            if (reserved_recheck and names[-2:] == ["patch_file", "run_command"]
                    and len(names) == (4 if declined_checkpoint else 5)):
                assert "Exit code: 0" in last.content and not tools
                return {"message": {"role": "assistant", "content": "Verified the revised edit."}}
            if declined_checkpoint and context[-1].content.startswith("The early verification checkpoint produced no shell result."):
                assert "One ordinary tool round remains" in context[-1].content
                assert next(tool for tool in tools if tool.name == "patch_file")
                name, args = "patch_file", {"path": "answer.py", "old_string": "value = 2", "new_string": "value = 3"}
            elif check_followup and (names[-2:-1] == ["run_command"] or (declined_checkpoint and len(names) == 3)):
                if not reserved_recheck:
                    followup_tool = "read_file" if check_followup.startswith("text") else "read_file_lines"
                    assert names[-1] == ("patch_file" if check_followup == "edit" else followup_tool)
                    assert '"replaced": 1' in last.content if check_followup == "edit" else "value = 2" in last.content
                    return {"message": {"role": "assistant", "content": "Verified the edit."}}
                assert names[-1] == "patch_file" and '"replaced": 1' in last.content
                if timed_out_recheck and not tools:
                    return {"message": {"role": "assistant", "content": "Repaired the file without a final check."}}
                name, args = "run_command", {"command": f"{shlex.quote(sys.executable)} verify.py"}
                if timed_out_recheck:
                    args["timeout"] = 3
                [verifier_tool] = tools
                assert verifier_tool.name == name and verifier_tool.parameters["properties"]["command"]["enum"] == [args["command"]]
                assert context[-1].content.startswith("The required check has no current passing result.")
            elif last.tool_call_id == "read-drifted-candidate":
                assert "value = 3" in last.content
                name, args = "patch_file", {"path": "answer.py", "old_string": "value = 3", "new_string": "value = 2"}
            elif (finish_case.startswith("repair-drift")
                  and names[-3:] == ["run_command", "read_file_lines", "patch_file"]):
                assert '"replaced": 1' in last.content
                name, args = "run_command", {"command": f"{shlex.quote(sys.executable)} verify.py"}
            elif (finish_case.startswith("repair-drift")
                  and names[-4:] == ["run_command", "read_file_lines", "patch_file", "run_command"]):
                finishes = finish_case == "repair-drift"
                assert "Exit code: 0" in last.content and bool(tools) is not finishes
                assert ("passed on the current work" in context[-1].content) is finishes
                return {"message": {"role": "assistant", "content": "Repaired and verified the candidate."}}
            elif last.tool_call_id == "inspect-unpublished":
                assert "value = 1" in last.content
                return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "repair-unpublished", "type": "function", "function": {
                        "name": "patch_file", "arguments": json.dumps({
                            "path": "answer.py", "old_string": "value = 1", "new_string": "value = 2",
                        }),
                    },
                }]}}
            elif last.tool_call_id == "repair-unpublished":
                assert '"replaced": 1' in last.content
                return {"message": {"role": "assistant", "content": "Applied the newly reviewed edit."}}
            elif names[-1] == "read_file_lines":
                assert "value = 1" in last.content
                name = handoff_tool or "patch_file"
                if name == "write_file":
                    args = {"path": "answer.py", "content": "value = 2\n"}
                elif name == "edit_file":
                    args = {"path": "answer.py", "edits": [{"old": "value = 1", "new": "value = 2"}]}
                else:
                    args = {"path": "answer.py", "old_string": "value = 1", "new_string": "value = 2"}
            elif names[-1] == (handoff_tool or "patch_file"):
                if Path("interrupted-before-publication").is_file():
                    assert "pre_image_observed" in last.content and "Publication remains unconfirmed" in last.content
                    return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "inspect-unpublished", "type": "function",
                        "function": {"name": "read_file_lines", "arguments": '{"path":"answer.py","limit":1}'},
                    }]}}
                if Path("independent-native-write").exists():
                    assert "publication_unconfirmed" in last.content and "Re-read the target" in last.content
                    return {"message": {"role": "assistant", "content": "Kept the independent file change."}}
                if Path("stale-approval").exists():
                    assert "[stale_target]" in last.content and "Re-read" in last.content
                    return {"message": {"role": "assistant", "content": "The original edit is stale."}}
                if handoff_tool:
                    if "declined to acknowledge" in last.content:
                        return {"message": {"role": "assistant", "content": "The editor skipped the edit handoff."}}
                    assert '"handoff": "editor_acknowledged"' in last.content
                if Path("deny-patch").exists():
                    assert "denied" in last.content
                    if (workspace / "denial-reason").is_file():
                        assert last.content.count((workspace / "denial-reason").read_text()) == 1
                    return {"message": {"role": "assistant", "content": "Edit was denied."}}
                assert any(marker in last.content for marker in (
                    "post_image_observed", '"replaced": 1', '"handoff": "editor_acknowledged"',
                ))
                assert names == ["read_file_lines", handoff_tool or "patch_file"]
                if crash == "provider-feedback":
                    reached.set()
                    await asyncio.Event().wait()
                if (workspace / "repair-verifier").exists():
                    if not context[-1].content.startswith("Your last native tool proposal was rejected"):
                        return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                            "id": "invalid-verifier", "type": "function", "function": {
                                "name": "run_command", "arguments": '{"command":17}',
                            },
                        }]}}
                    from wairu.sessions.journal import contract_digest

                    assert all(call["id"] != "invalid-verifier" for row in context for call in row.tool_calls or ())
                    append_line("repair-inputs", contract_digest({
                        "messages": [(row.role, row.content, row.tool_calls, row.tool_call_id) for row in context],
                        "tools": [item.model_dump(mode="json") for item in tools],
                    }))
                    if crash == "repair-verifier-wire":
                        reached.set()
                        await asyncio.Event().wait()
                name, args = "run_command", {"command": f"{shlex.quote(sys.executable)} verify.py"}
                if early_check.exists():
                    [verifier_tool] = tools
                    assert verifier_tool.name == name
                    assert verifier_tool.parameters["properties"]["command"]["enum"] == [args["command"]]
                    assert context[-1].content.startswith("Run the early verification checkpoint now.")
                    if declined_checkpoint:
                        return {"message": {"role": "assistant", "content": "I will verify after the fix."}}
                    if early_check.read_text() == "wrong":
                        args["command"] += " --wrong"
                    if timed_out_recheck:
                        args["timeout"] = 3
                if reminder_case:
                    if not context[-1].content.startswith("The required check has no current passing result."):
                        return {"message": {"role": "assistant", "content": "The change is ready."}}
                    [verifier_tool] = tools
                    assert verifier_tool.name == "run_command"
                    assert verifier_tool.parameters["properties"]["command"]["enum"] == [args["command"]]
                    if preview_fixture:
                        assert verifier_tool.parameters["required"] == ["command", "output_tail_lines"]
                        assert verifier_tool.parameters["properties"]["output_tail_lines"] == {"type": "integer", "enum": [1]}
                        args["output_tail_lines"] = 1
                    if reminder_case == "wrong":
                        args["command"] += " --wrong"
                    elif reminder_case == "wrong-tail":
                        args["output_tail_lines"] = 2
                if clipped_test:
                    args["output_tail_lines"] = 1
                if finish_case == "shell-defaults":
                    args.update(timeout=0, output_tail_lines=0)
                if search_version == "context":
                    name, args = "grep", {"pattern": "ContextMarker", "path": "context.py", "before": 1, "after": 1,
                                          "max_results": 1}
                elif search_version is not None:
                    name, args = "grep", {"pattern": "value", "include": "*.py", "max_results": 1}
                if Path("shell-timeout").exists():
                    args["timeout"] = 1
                if name == "run_command" and shell_test_case:
                    args["command"] = f"{shlex.quote(sys.executable)} -B -m pytest -p no:cacheprovider -q check_case.py 2>&1 | tail -20"
                elif name == "run_command" and shell_pipeline:
                    args["command"] += " 2>&1 | tail -n 2"
                elif finish_case == "go-pipeline":
                    args["command"] = f"{shlex.quote(str(workspace / 'go'))} test -json ./... | tee test.log | tail -n 1"
            elif search_version is not None and names[-1] == "grep":
                page = json.loads(last.content)
                assert page["truncated"] and ("next_search" in page) == (search_version != "unpaged")
                if search_version == "context":
                    [group] = page["files"]
                    assert group["matches"][0]["line"] == 2
                    assert group["context"] == [{"line": 1, "content": "lead"}, {"line": 3, "content": "next"}]
                    assert page["next_search"]["before"] == page["next_search"]["after"] == 1
                elif search_version == "pre-context":
                    assert page["files"][0]["file"] == str(workspace / "answer.py")
                elif search_version == "pre-dependencies":
                    assert page["files"][0]["file"] == str(workspace / ".venv/history.py")
                else:
                    assert page["matches"] and "files" not in page
                name, args = "run_command", {"command": f"{shlex.quote(sys.executable)} verify.py"}
            elif names[-1] == "run_command":
                expected = ["read_file_lines", handoff_tool or "patch_file"]
                if search_version is not None:
                    expected.append("grep")
                assert names == [*expected, "run_command"]
                expected_ids = ["wire/id"] * 3 if Path("reuse-ids").exists() else names
                assert [m.tool_call_id for m in feedback] == expected_ids
                if Path("shell-operator-unknown").exists():
                    assert "Operator could not verify the original shell outcome" in last.content
                    assert "Exit code:" not in last.content
                    return {"message": {"role": "assistant", "content": "The verifier outcome remains unknown."}}
                if Path("shell-operator-observed").exists():
                    assert "Operator observation of the original shell command." in last.content
                if reminder_case == "denied":
                    assert "denied" in last.content and not tools
                    return {"message": {"role": "assistant", "content": "Verifier denied."}}
                if expired_shell_grant:
                    assert "[approval_expired]" in last.content and "file checked" not in last.content
                    return {"message": {"role": "assistant", "content": "Remembered approval changed before execution."}}
                marker_visible = (not clipped_test and finish_case != "go-pipeline") or finish_case == "unittest-inconsistent"
                assert ("file checked" in last.content) == marker_visible, last.content
                if preview_fixture:
                    bounded = re.search(r"\[Showing bytes [1-9]\d* to \d+ of \d+\.", last.content)
                    assert bounded or "chars omitted" in last.content, last.content
                    assert "earlier verification output" not in last.content
                if crash == "provider-verifier":
                    reached.set()
                    await asyncio.Event().wait()
                if Path("shell-timeout").exists():
                    assert "Exit code: -1" in last.content and "Command timed out" in last.content
                    return {"message": {"role": "assistant", "content": "Verifier timed out."}}
                if Path("shell-nonzero").exists():
                    assert "Exit code: 7" in last.content
                    if finish_case:
                        assert tools and "Tools are disabled" not in context[-1].content
                    if Path("shell-excerpt").exists():
                        assert "verification start" in last.content and "AssertionError: résumé ✖" in last.content
                        assert "metric summary: one failure" in last.content
                        assert last.content.count("chars omitted") == 2
                    return {"message": {"role": "assistant", "content": "Verifier exited with code 7."}}
                expected_exit = -1 if timed_out_recheck else (
                    7 if check_followup in ("reserved-failed-edit", "text-failed") else 0
                )
                assert f"Exit code: {expected_exit}" in last.content
                if timed_out_recheck:
                    assert "Command timed out" in last.content
                    assert sum(row.content.count(PROMPT) for row in context if row.role == "user") == 1
                conflicts = {
                    "inconsistent": ("1 failed in", "Pytest"),
                    "ctest-inconsistent": ("1 tests failed out of 1", "CTest"),
                    "node_tap-inconsistent": ("# fail 1", "Node TAP"),
                    "cargo-inconsistent": ("test result: FAILED.", "Cargo"),
                    "go_test-inconsistent": ("0.004s", "Go test"),
                    "go_json-inconsistent": ('"Action":"fail"', "Go test"),
                    "vitest-inconsistent": ("Tests  1 failed (1)", "Vitest"),
                    "unittest-inconsistent": ("Ran 1 test", "Python unittest"),
                }
                if finish_case in conflicts:
                    literal, runner = conflicts[finish_case]
                    assert tools and (literal in last.content) is not clipped_test
                    if clipped_test:
                        assert f"The retained {runner} output reports unsuccessful tests." in last.content
                        scope = "package summary" if runner == "Go test" else "summary"
                        channel = "stderr" if runner == "Python unittest" else "stdout"
                        total, passed = ((2, " · 1 passed") if finish_case == "go_json-inconsistent"
                                         else (1, "" if runner == "Python unittest" else " · 0 passed"))
                        assert f"{runner} {scope} in {channel} · {total} total{passed} · 1 failed" in last.content
                    assert f"{runner} reported failures with shell exit 0" in context[-1].content
                    text = "All tests passed." if finish_case == "go_json-inconsistent" else "The required check remains incomplete."
                    return {"message": {"role": "assistant", "content": text}}
                if finish_case == "go-pipeline":
                    assert tools and "without confirming the Go test exit" in last.content
                    assert "its pipeline hid the test runner's exit" in context[-1].content
                    return {"message": {"role": "assistant", "content": "The required check remains incomplete."}}
                if finish_case == "superseded":
                    if any("approved edits were unconfirmed" in (row.content or "") for row in context):
                        append_line("superseded-feedback", "unconfirmed approved edits")
                    return {"message": {"role": "assistant", "content": "The required check no longer covers this edit."}}
                if finish_case.startswith("repair-drift"):
                    assert {"read_file_lines", "patch_file"} <= {tool.name for tool in tools or ()}
                    assert "approved edits were unconfirmed" in context[-1].content, "Missing the stale verifier warning"
                    assert '["answer.py"]' in context[-1].content and "passed on the current work" not in context[-1].content
                    return {"message": {"role": "assistant", "content": "", "tool_calls": [{
                        "id": "read-drifted-candidate", "type": "function", "function": {
                            "name": "read_file_lines", "arguments": '{"path":"answer.py","limit":1}',
                        },
                    }]}}
                if finish_case in {"stale-summary", "cancel-stale-summary"}:
                    assert not tools
                    guidance = context[-1].content
                    assert "passed on the current work" not in guidance
                    assert "superseded" in guidance and '["answer.py"]' in guidance
                    assert "value = 3" not in guidance
                    if finish_case == "cancel-stale-summary" and not (workspace / "summary-cancelled").exists():
                        (workspace / "summary-cancelled").touch()
                        raise asyncio.CancelledError
                    return {"message": {"role": "assistant", "content": "The required check no longer covers this edit."}}
                if finish_case:
                    assert not tools
                    if "The previous tools-disabled request returned no assistant text" in context[-1].content:
                        assert finish_case == "redraft"
                    else:
                        assert "The exact required check passed on the current work" in context[-1].content
                        if finish_case == "cancel-summary" and not (workspace / "summary-cancelled").exists():
                            (workspace / "summary-cancelled").touch()
                            raise asyncio.CancelledError
                        if finish_case == "redraft":
                            return {"message": {"role": "assistant", "content": " ", "tool_calls": [{
                                "id": "unexpected-verification", "type": "function", "function": {
                                    "name": "run_command", "arguments": json.dumps({"command": "touch unexpected"}),
                                },
                            }]}}
                if spill_fixture:
                    assert len(last.content) < 1000 and "tail\n" in last.content
                    assert "Retained 60018 of 60018 bytes" in last.content
                if check_followup == "edit" or reserved_recheck:
                    name, args = "patch_file", {"path": "answer.py", "old_string": "value = 2", "new_string": "value = 3"}
                    if early_check.exists():
                        shell = next(tool for tool in tools if tool.name == "run_command")
                        assert "enum" not in shell.parameters["properties"]["command"]
                        assert ("One ordinary tool round remains" in context[-1].content) is not legacy_checkpoint
                elif check_followup:
                    name = "read_file" if check_followup.startswith("text") else "read_file_lines"
                    args = {"path": "answer.py"}
                elif not reader_case:
                    final = '{"finding":42}' if schema_case.exists() else "Verified the edit."
                    return {"message": {"role": "assistant", "content": final}}
                else:
                    name = "read_tool_output"
                    schema = next(t.parameters for t in tools if t.name == name)
                    assert set(schema["properties"]) == {"artifact_id", "offset", "limit", "find"}
                    assert schema["properties"]["limit"]["maximum"] == 4096 and not schema["additionalProperties"]
                    artifact_id = re.search(r"Use read_tool_output with artifact ([a-f0-9]{32})", last.content)[1]
                    if reader_case == "compact":
                        assert len(last.content) < 1000 and "tail\n" in last.content
                        assert "MID" not in last.content
                    if reader_case == "revoke":
                        dispatcher.set_tool_allowlist({"read_file_lines", "patch_file", "read_tool_output"})
                    args = {"artifact_id": foreign_id or artifact_id, "offset": 6013, "limit": 4}
            else:
                assert reader_case and names[-1] == "read_tool_output"
                if reader_case in {"revoke", "foreign"}:
                    assert "Tool read_tool_output failed while executing." in last.content
                else:
                    page = json.loads(last.content)
                    assert page["stream"] == "stdout" and page["encoding"] == "base64"
                    assert (page["start"], page["end"], page["next_offset"]) == (6013, 6017, 6017)
                    assert b64decode(page["data"]) == b"\xffMID"
                return {"message": {"role": "assistant", "content": "Inspected shell output."}}
        assert name in {tool.name for tool in tools}
        return {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "wire/id" if Path("reuse-ids").exists() else name,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ],
            }
        }

    if (workspace / "patch-group.json").exists():
        provider.chat_completion.side_effect = batch_patch_fixture(
            json.loads((workspace / "patch-group.json").read_text()), append_line,
        )
    else:
        provider.chat_completion.side_effect = file_feedback_fixture(file_case, append_line) if file_case else respond

    if crash == "patch-first-install":
        from threading import Event

        from wairu.plugins.patch_files import _Target

        install = _Target.install

        def checkpoint_install(target, name, edit):
            install(target, name, edit)
            reached.set()
            Event().wait()

        _Target.install = checkpoint_install
    elif crash == "single-before-publication":
        from threading import Event

        from wairu.plugins.patch_files import _Target

        def checkpoint_publication(target, name, *, create):
            reached.set()
            Event().wait()

        _Target.publish = checkpoint_publication

    if (workspace / "legacy-undo-snapshot").exists():
        from wairu.sessions.journal import default_journal
        from wairu.sessions.undo import UndoManager

        tool_dispatch.MAX_UNDO_IMAGE_BYTES = 0
        configure_dispatcher = tool_dispatch.ToolDispatcher.__init__

        def configure_undo(self, *args, **kwargs):
            configure_dispatcher(self, *args, **kwargs)
            self._undo_manager = UndoManager(workspace, journal=default_journal())

        tool_dispatch.ToolDispatcher.__init__ = configure_undo

    def load(manager):
        manager._providers["fixture"] = provider
        manager._default_provider_name = "fixture"

    ProviderManager._load_configured_providers = load
    if hasattr(ProviderManager, "create"):
        @classmethod
        async def create_fixture_manager(cls, *args, **kwargs):
            return cls(*args, **kwargs)

        ProviderManager.create = create_fixture_manager
    real_execute = tool_dispatch.execute_tool

    async def tracked(definition, *args, **kwargs):
        append_line("handlers", definition.name)
        returned = await real_execute(definition, *args, **kwargs)
        if definition.name == crash:
            reached.set()
            await asyncio.Event().wait()
        return returned

    tool_dispatch.execute_tool = tracked
    load_race = workspace / "initial-load-race"
    feedback_race = workspace / "feedback-load-race"
    saved_step = int(crash.split("/")[1]) if crash and crash.startswith("response-saved/") else None
    if historic_shell or load_race.exists() or feedback_race.exists() or crash in {
        "attempt.not_sent", "feedback.compacted", "shell-before-receipt", "shell-receipt-error", "attempt.reconciled",
        "response.repair_requested", "attempt.settled", "tool.result", "prompt.headless_admitted",
        "tools.stalled", "edit.read_recovery", "edit.read_recovery.refreshed", "turn.closed", "approval.decided",
        "foreground-before-effect", "foreground-after-effect",
        "before-tool-stall", "before-read-stall", "before-read-cycle", "before-mixed-stop", "reserved-group-rejection",
    } or saved_step is not None:
        add = CodingReceipts.add

        async def checkpoint(self, kind, *args, **kwargs):
            foreground_start = kind == "effect.started" and "foreground_job" in (kwargs.get("proof") or {})
            if foreground_start and crash == "foreground-before-effect":
                reached.set()
                await asyncio.Event().wait()
            if crash == "before-mixed-stop" and kind == "tools.stalled":
                reached.set()
                await asyncio.Event().wait()
            if historic_shell and kind == "turn.opened":
                kwargs.pop("shell_output_excerpt", None)
            if saved_step is not None and kind == "attempt.settled" and kwargs["step"] == saved_step:
                reached.set()
                await asyncio.Event().wait()
            if kind == "tool.result" and "shell_completion" in kwargs:
                if crash == "shell-before-receipt":
                    reached.set()
                    await asyncio.Event().wait()
                if crash == "shell-receipt-error":
                    raise OSError("Simulated shell receipt write error")
            await add(self, kind, *args, **kwargs)
            if foreground_start and crash == "foreground-after-effect":
                reached.set()
                await asyncio.Event().wait()
            if load_race.exists() and kind == "attempt.started" and kwargs.get("owner_retry_sequence"):
                from llmcore.models import ChatSession

                session_id = f"headless-{self.id}"
                (workspace / "sessions" / f"{session_id}.json").write_text(ChatSession(id=session_id).model_dump_json())
                load_race.unlink()
            if feedback_race.exists() and kind == "attempt.started" and kwargs.get("owner_retry_sequence"):
                session_file = workspace / "sessions" / f"headless-{self.id}.json"
                stored = json.loads(session_file.read_text())
                stored["metadata"]["out_of_band"] = True
                session_file.write_text(json.dumps(stored))
                feedback_race.unlink()
            stall_step = {"before-tool-stall": 1, "before-read-stall": 2, "before-read-cycle": 3}.get(crash)
            if (kind == crash or (stall_step is not None and kind == "tool.result" and kwargs.get("step") == stall_step)
                    or (crash == "reserved-group-rejection" and kind == "attempt.settled"
                        and kwargs.get("boundary_argument_repair") is True)):
                reached.set()
                await asyncio.Event().wait()

        CodingReceipts.add = checkpoint
    return provider


def invoke_host(workspace, flags, crash, reached, result, legacy_feedback, *, output_format="json",
                use_fixture_allowlist=True):
    from wairu.cli.main import app

    install_coding_provider(workspace, crash, reached, legacy_feedback=legacy_feedback)
    if crash in {"paired-read-result", "check-text-read", "tool.result"}:
        settle = CodingReceipts.settle_whole_file_read

        async def stop_after_paired_read(self, *args, **kwargs):
            await settle(self, *args, **kwargs)
            reached.set()
            await asyncio.Event().wait()

        CodingReceipts.settle_whole_file_read = stop_after_paired_read
    if crash in {"check-reminder", "check-result", "check-checkpoint", "check-finish", "check.repair_needed", "second-check-result",
                 "check.local_fallback",
                 "check-text-read", "edit-reminder"}:
        original_add = CodingReceipts.add

        async def stop_after_check_boundary(self, kind, *args, **kwargs):
            await original_add(self, kind, *args, **kwargs)
            if ((crash == "check-reminder" and kind == "check.reminder")
                    or (crash == "edit-reminder" and kind == "edit.reminder")
                    or (crash == "check-checkpoint" and kind == "check.checkpoint")
                    or (crash == "check-finish" and kind == "check.finish")
                    or (crash in ("check.repair_needed", "check.local_fallback") and kind == crash)
                    or (crash == "check-text-read" and kind == "tool.result" and kwargs["result"].get("local_text_read"))
                    or (kind == "tool.result" and "shell_completion" in kwargs
                        and (crash == "check-result" or (crash == "second-check-result" and kwargs["step"] == 2)))):
                reached.set()
                await asyncio.Event().wait()

        CodingReceipts.add = stop_after_check_boundary
    if (workspace / "legacy-check-profile").exists():
        from wairu.cli.commands import print_cmd

        print_cmd.REQUIRED_CHECK_TURN_VERSION = 27
    if (workspace / "legacy-check-read-evidence").exists():
        from wairu.cli.commands import print_cmd

        print_cmd.required_check_evidence_version = lambda *args, **kwargs: 1
    if (workspace / "legacy-test-summaries").exists():
        from wairu.cli.commands import print_cmd
        from wairu.sessions.required_check import FILE_READINESS_CHECK_EVIDENCE_VERSION

        print_cmd.required_check_evidence_version = lambda *args, **kwargs: FILE_READINESS_CHECK_EVIDENCE_VERSION
    if (workspace / "pre-stall-check-evidence").exists():
        from wairu.cli.commands import print_cmd
        from wairu.sessions.required_check import POST_REJECTION_CHECK_EVIDENCE_VERSION

        print_cmd.required_check_evidence_version = lambda *args, **kwargs: POST_REJECTION_CHECK_EVIDENCE_VERSION
    early_check = workspace / "early-check"
    if early_check.exists() and early_check.read_text() == "deferred-legacy":
        from wairu.cli.commands import print_cmd

        print_cmd.required_check_evidence_version = lambda *args, **kwargs: 3
    if (workspace / "legacy-checkpoint").exists():
        from wairu.cli.commands import print_cmd

        print_cmd.HEADLESS_CHECKPOINT_TURN_VERSION = 36
        open_turn = print_cmd._open_headless_turn
        digest = print_cmd.contract_digest

        def legacy_fields(record):
            return {key: value for key, value in record.items() if key != "reserved_check_guidance"}

        async def open_legacy_checkpoint(receipts, opening):
            await open_turn(receipts, legacy_fields(opening))

        def legacy_binding(fields):
            return digest(legacy_fields(fields))

        print_cmd._open_headless_turn = open_legacy_checkpoint
        print_cmd.contract_digest = legacy_binding
    if (workspace / "legacy-check-evidence").exists():
        add = CodingReceipts.add

        async def legacy_check_evidence(self, kind, *args, **body):
            if kind == "turn.opened":
                body.pop("required_check_evidence", None)
            await add(self, kind, *args, **body)

        CodingReceipts.add = legacy_check_evidence
    allowed = "run_command,patch_file"
    if (workspace / "historic-search").exists():
        allowed += ",glob,grep"
    if (workspace / "search-feedback-archive").exists():
        allowed += ",search_code,read_file_lines,read_saved_text"
    if (workspace / "patch-group.json").exists():
        allowed += ",patch_files"
    repeat_read = workspace / "repeat-read"
    repeat_mode = repeat_read.read_text() if repeat_read.exists() else ""
    if repeat_mode.startswith("last-edit-group-"):
        allowed += ",patch_files,edit_file"
    if "-whole" in repeat_mode:
        allowed += ",read_file"
    if (workspace / "legacy-edit-batch").exists():
        allowed += ",edit_file"
    source_advice = workspace / "source-read-advice"
    proposal_repair = workspace / "proposal-repair"
    repair_case = proposal_repair.read_text() if proposal_repair.exists() else ""
    if repair_case.startswith("patch-group-"):
        allowed += ",patch_files"
    if repair_case.startswith("fields-"):
        allowed += ",edit_file"
    if ((workspace / "batch-read").exists() or (source_advice.exists() and source_advice.read_text().startswith("cat-"))
            or repair_case.startswith("limits-")):
        allowed += ",read_file_ranges"
    if (workspace / "source-read-advice").exists():
        allowed += ",read_file_lines"
    if any((workspace / name).exists() for name in ("repeat-failure", "repeat-read", "proposal-repair", "host-proposal", "handler-failure")):
        allowed += ",read_file_lines"
    response = CliRunner().invoke(
        app,
        [
            "--config",
            "fixture.toml",
            *(["--allowed-tools", allowed] if use_fixture_allowlist else []),
            "--output-format",
            output_format,
            *flags,
        ],
    )
    result.put((response.exit_code, response.stdout, response.stderr, repr(response.exception)))


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "answer.py").write_text("value = 1\n")
    (tmp_path / "verify.py").write_text(
        'from pathlib import Path\nassert Path("answer.py").read_bytes() == b"value = 2\\n"\n'
        'with Path("checks").open("a") as out: out.write("file checked\\n")\nprint("file checked")\n'
    )
    (tmp_path / "fixture.toml").write_text(
        '[wairu]\ndefault_provider="fixture"\ndefault_model="review-model"\n'
        '[llmcore]\ndefault_provider="fixture"\ndefault_model="review-model"\n'
        '[storage.vector]\ntype=""\n[storage.session]\ntype="json"\n'
        f"path={json.dumps(str(tmp_path / 'sessions'))}\n[embedding]\nenabled=false\n"
        '[wairu.plugins.files]\nallowed_dirs=["."]\n[wairu.plugins.shell]\nallowed_dirs=["."]\n'
    )
    return tmp_path


def run_host(workspace, flags, *, crash=None, legacy_feedback=False, output_format=None, use_fixture_allowlist=True):
    context = multiprocessing.get_context("spawn")
    reached, result = context.Event(), context.Queue()
    child = context.Process(
        target=invoke_host, args=(workspace, flags, crash, reached, result, legacy_feedback),
        kwargs={"output_format": output_format or "json", "use_fixture_allowlist": use_fixture_allowlist},
    )
    child.start()
    try:
        if crash and crash != "shell-receipt-error":
            # Poll process liveness too, so a startup error yields the CLI diagnostic immediately.
            for _ in range(300):
                if reached.wait(0.2):
                    child.kill()
                    child.join(10)
                    assert child.exitcode != 0
                    return
                if not child.is_alive():
                    pytest.fail(str(result.get(timeout=2)))
            pytest.fail(f"Host did not reach {crash}")
        code, stdout, stderr, error = result.get(timeout=60)
        if output_format is not None:
            return code, stdout, stderr
        assert stdout.strip(), (code, stderr, error)
        return code, json.loads(stdout), stderr
    finally:
        child.join(2)
        if child.is_alive():
            child.kill()
            child.join()
        result.close()


def interrupted(workspace, name, *, legacy_feedback=False, launch_options=()):
    run_host(workspace, ["--record-turn", "-p", PROMPT, *launch_options], crash=name, legacy_feedback=legacy_feedback)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    streams = journal.streams(str(workspace), "coding")
    assert len(streams) == 1, streams
    (stream, *_) = streams
    turn = CodingReceipts(journal, str(workspace), stream["id"])
    turn.load()
    assert turn.closed is None
    return turn


@pytest.mark.parametrize("mode", ["opening", "live", "restart", "disabled", "protocol"])
def test_buffered_coding_resumes_only_a_certified_unsent_request(tmp_path, mode):
    import llmcore
    import wairu
    from benchmarks import replacement

    work = tmp_path / "work"
    counter = tmp_path / "verified"
    replacement.seed(work, verifier_counter=counter)
    before = replacement.snapshot(work)
    script = replacement.CodingScript("wairu", work)
    transport_fixture = """
import asyncio
import hashlib
import os
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from llmcore.exceptions import ProviderRequestNotSent
from wairu.cli.main import next_main
from wairu.sessions import recorded_provider

mode = os.environ['WAIRU_TEST_BUFFERED_RETRY']
proof = Path(os.environ['WAIRU_TEST_BUFFERED_INPUT'])
resume = proof.is_file()
request_number = 0
fault_number = 1 if mode == 'opening' else 3
send = httpx.AsyncHTTPTransport.handle_async_request
observe = recorded_provider.record_provider_outcomes

async def transport(adapter, request):
    global request_number
    if not request.url.path.endswith('/chat/completions'):
        return await send(adapter, request)
    assert not request.headers.get('accept') == 'text/event-stream'
    request_number += 1
    body = hashlib.sha256(request.content).hexdigest()
    if (resume and request_number == 1) or (not resume and request_number == fault_number + 1):
        assert body == proof.read_text()
    if resume or request_number != fault_number:
        return await send(adapter, request)
    proof.write_text(body)

    async def close_after_post(reader, writer):
        try:
            headers = (await reader.readuntil(b'\\r\\n\\r\\n')).split(b'\\r\\n')
            length = next(int(line.split(b':', 1)[1]) for line in headers if line.lower().startswith(b'content-length:'))
            await reader.readexactly(length)
            proof.with_suffix('.received').write_text(str(length))
        finally:
            writer.close()
            await writer.wait_closed()

    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
        serving = await asyncio.start_server(close_after_post, sock=listener) if mode == 'protocol' else None
        original = request.url
        request.url = original.copy_with(port=port)
        try:
            return await send(adapter, request)
        finally:
            request.url = original
            if serving is not None:
                serving.close()
                await serving.wait_closed()

@asynccontextmanager
async def cut(turn, step, sequence, **options):
    try:
        async with observe(turn, step, sequence, **options) as observer:
            yield observer
    except ProviderRequestNotSent:
        if mode == 'restart' and not resume and step == fault_number - 1:
            os._exit(79)
        raise

httpx.AsyncHTTPTransport.handle_async_request = transport
recorded_provider.record_provider_outcomes = cut
next_main()
"""

    with replacement.serve(script) as endpoint:
        env, flags = replacement.configure("wairu", tmp_path, endpoint)
        env["PYTHONPATH"] = os.pathsep.join(str(Path(module.__file__).resolve().parents[1]) for module in (wairu, llmcore))
        env["WAIRU_TEST_BUFFERED_RETRY"] = mode
        evidence = tmp_path / "failed-input"
        env["WAIRU_TEST_BUFFERED_INPUT"] = str(evidence)
        profile = Path(flags[1])
        profile.write_text(profile.read_text().replace('[providers.deepseek]\n',
            '[providers.deepseek]\ntype="vllm"\ntransport="httpx"\n').replace('thinking="disabled"\n', '').replace(
            '[wairu.protocol]\n', f'[wairu.protocol]\ncoding_retry_unsent_once={str(mode != "disabled").lower()}\n'))
        host = tmp_path / "host"
        host.write_text(f"#!{sys.executable}\n" + transport_fixture)
        host.chmod(0o700)

        def run(args):
            code, expired, output, error = replacement.invoke(host, args, env, work, 45)
            assert not expired and not script.failures, (output, error, script.failures)
            return code, output, error

        code, output, error = run(flags)
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
        [row] = journal.streams(str(work), "coding")
        turn = CodingReceipts(journal, str(work), row["id"])
        turn.load()
        assert evidence.is_file(), (code, output, error)
        if mode == "restart":
            assert code == 79 and len(script.requests) == 2 and not counter.exists()
            assert turn.provider_recovery_status()["recovery"]["state"] == "not_sent"
            profile.write_text(profile.read_text().replace("coding_retry_unsent_once=true", "coding_retry_unsent_once=false"))
            code, output, error = run([*flags[:2], "--output-format", "json", "--resume-turn", turn.id])
            turn.load()
        if mode in {"disabled", "protocol"}:
            assert code and turn.closed is None and not turn.provider_retries and len(script.requests) == 2
            assert not counter.exists()
            if mode == "protocol":
                assert int(evidence.with_suffix(".received").read_text()) > 0
                assert turn.provider_recovery_status()["recovery"]["state"] == "unsettled"
                retry_code, _, _ = run([*flags[:2], "--output-format", "json", "--resume-turn", turn.id])
                assert retry_code and len(script.requests) == 2
        else:
            assert code == 0 and turn.closed["response"] == replacement.FINAL, (output, error)
            [retry] = list(turn.provider_retries.values())
            assert retry["certified"] is True and retry["transport_scope"] == "connect"
            assert retry["step"] == (0 if mode == "opening" else 2)
            assert len(script.requests) == 4
            assert counter.read_text() == "verified\n"
            grade = replacement.grade(work, before)
            assert grade["scoped_exact_edit"] and grade["held_out_pass"]
            assert [entry["result"]["tool_name"] for entry in turn.results.values()].count("edit_file") == 1


@pytest.mark.parametrize("mode", [
    "follow", "repeat", "verifier", "cat-follow", "cat-repeat", "cat-verifier", "cat-legacy", "cat-last",
    "ls-follow", "ls-legacy", "ls-verifier", "ls-no-reader",
])
def test_native_source_advice_keeps_shell_review_and_verifier_scope(workspace, mode):
    (workspace / "source-read-advice").write_text(mode)
    config = workspace / "fixture.toml"
    config.write_text(config.read_text().replace("[wairu.plugins.shell]\n", "[wairu.plugins.shell]\nnative_read_advice=true\n"))
    if mode.startswith("cat-"):
        (workspace / "support.txt").write_text("support body\n")
        config.write_text(config.read_text().replace("[wairu.plugins.files]\n", "[wairu.plugins.files]\nbatch_reads=true\n"))
    if mode.startswith("ls-"):
        (workspace / "tests").mkdir()
        (workspace / "tests/.fixture").touch()
    native_read = mode in {"follow", "cat-follow", "ls-follow"}
    mode_command = {
        "verifier": "sed -n '1p' answer.py", "cat-verifier": "cat answer.py support.txt", "ls-verifier": "ls -la tests",
    }
    if native_read:
        turn = interrupted(workspace, "tool.result")
        key = turn.call_key(0, "inspect-0")
        assert turn.results[key]["result"]["error_code"] == "native_read_suggested"
        assert not turn.effects and not turn.approvals
        code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    elif mode in {"cat-legacy", "ls-legacy"}:
        turn = interrupted(workspace, "attempt.settled")
        assert not turn.effects and not turn.approvals
        code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    else:
        flags = ["--require-check", mode_command[mode]] if mode in mode_command else ["--record-turn"]
        if mode == "cat-last":
            flags += ["--max-tool-rounds", "1"]
        code, result, stderr = run_host(workspace, [*flags, "-p", PROMPT])
        journal = SessionJournal(workspace / ".local/share/wairu/journal")
        turn = CodingReceipts(journal, str(workspace), result["turn_id"])
    assert code == 0 and result["response"] == "Inspected the source.", (result, stderr)
    turn.load()
    assert len(turn.effects) == 1
    if native_read:
        assert not turn.approvals
        assert next(iter(turn.effects.values()))["proof"] == {"local_read": True}
    else:
        assert len(turn.approvals) == 1 and list(turn.approvals.values())[0]["approved"]
        assert "shell_completion" in next(row for row in turn.results.values() if row["executed"])
    if mode in mode_command:
        assert result["required_check"]["status"] == "passed"


@pytest.mark.parametrize("mode", ["anchor", "historical", "legacy-feedback"])
def test_native_batch_source_read_reopens_one_result_after_process_loss(workspace, mode):
    from wairu.sessions.turn_usage import read_turn_usage

    (workspace / "batch-read").write_text(mode)
    support = workspace / "support.txt"
    support.write_text("first line\noriginal support\n")
    config = workspace / "fixture.toml"
    # Exercise the settled feedback format independently of live source retirement.
    config.write_text(config.read_text().replace("[wairu.plugins.files]\n", "[wairu.plugins.files]\nbatch_reads=true\n")
                      + "\n[wairu.compaction]\nretire_recent_sources=false\n")
    turn = interrupted(workspace, "tool.result")
    key = turn.call_key(0, "source-batch")
    assert turn.effects[key]["proof"] == {"local_read": True}
    assert turn.results[key]["result"].get("compact_range_feedback") is (None if mode == "legacy-feedback" else True)
    original = turn.result_sequences[key]

    support.write_text("first line\nchanged after read\n")
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Read both original source ranges.", (result, stderr)
    turn.load()
    assert list(turn.result_sequences.values()) == [original]
    assert not turn.approvals and (workspace / "requests").read_text().count("request\n") == 2
    reads = read_turn_usage(turn.journal, str(workspace), turn.id)["tool_activity"]["local_reads"]
    assert reads["successful"] == 1 and reads["batch_ranges"] == {"succeeded": 2}


@pytest.mark.parametrize("cut", ["response-saved/0", "tool.result", "response-saved/1"])
def test_headless_resume_keeps_the_recorded_tool_round_limit(workspace, monkeypatch, cut):
    from llmcore.api import LLMCore

    if not hasattr(LLMCore, "get_saved_chat_completion"):
        pytest.skip("requires llmcore saved completions")
    config = workspace / "fixture.toml"
    original = config.read_text()
    cli_override = cut == "response-saved/0"
    config.write_text(original + f'\n[wairu.protocol]\nmax_tool_rounds = {5 if cli_override else 1}\n')
    (workspace / "one-tool-round").touch()
    turn = interrupted(workspace, cut, launch_options=("--max-tool-rounds", "1") if cli_override else ())
    assert turn.status()["max_tool_rounds"] == 1
    assert turn.status().get("tool_round_limit_reached") == (None if cut == "response-saved/0" else 1)
    config.write_text(original + '\n[wairu.protocol]\nmax_tool_rounds = 8\n')
    if cli_override:
        from wairu.cli.main import app

        with monkeypatch.context() as local:
            local.chdir(workspace)
            local.setenv("HOME", str(workspace))
            local.setenv("XDG_DATA_HOME", str(workspace / ".local/share"))
            mismatched = CliRunner().invoke(app, ["--config", "fixture.toml", "--resume-turn", turn.id,
                                                  "--max-tool-rounds", "2"])
        assert mismatched.exit_code == 1 and "recorded tool round limit" in mismatched.stderr
        sequence = turn.tail
        turn.load()
        assert turn.tail == sequence
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0, (result, stderr)
    assert result["response"] == "Inspected the file. The edit is pending."
    assert result["tool_round_limit_reached"] == 1
    assert [call["name"] for call in result["tool_calls"]] == ["read_file_lines"]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    turn.load()
    assert turn.closed == result and turn.status()["tool_round_limit_reached"] == 1


def test_headless_fresh_default_is_pinned_across_a_restart(workspace):
    config = workspace / "fixture.toml"
    turn = interrupted(workspace, "response-saved/0")
    assert turn.status()["max_tool_rounds"] == 8
    config.write_text(config.read_text() + '\n[wairu.protocol]\nmax_tool_rounds = 1\n')

    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])

    assert code == 0, (result, stderr)
    assert "tool_round_limit_reached" not in result
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    turn.load()
    assert turn.status()["max_tool_rounds"] == 8


def test_headless_tool_scope_survives_restart_and_blocks_an_approved_out_of_scope_tool(workspace):
    (workspace / "host-proposal").write_text("scope")
    with (workspace / "fixture.toml").open("a") as config:
        config.write('\n[wairu.protocol]\ntool_role="off"\n')
    turn = interrupted(workspace, "attempt.settled", launch_options=("--tool-scope", "read_file_lines"))
    assert turn.status()["headless_tool_scope"] == ["read_file_lines"]
    assert "patch_file" in turn.opened["headless_approval_policy"]["allowed_tools"]
    [started] = [event["body"] for event in turn.journal.events(turn.workspace, "coding", turn.id)
                 if event["kind"] == "attempt.started"]
    inventory = started["tool_inventory"]
    assert [tool["name"] for tool in inventory["requested"]] == ["read_file_lines"]
    assert next(tool["exposure"] for tool in inventory["catalog"] if tool["name"] == "patch_file") == "outside task scope"
    assert not turn.effects and not turn.approvals
    assert turn.steps[0]["tool_rejection"]["reason"] == "host_validation"
    sequence = turn.tail
    resume = ["--resume-turn", turn.id]
    code, result, error = run_host(workspace, [*resume, "--tool-scope", "read_file_lines,patch_file"])
    assert code == 1 and result["state"] == "contract_changed", (result, error)
    assert (workspace / "requests").read_text().splitlines() == ["request"]
    turn.load()
    [blocked] = [event for event in turn.journal.events(turn.workspace, "coding", turn.id) if event["seq"] > sequence]
    assert blocked["kind"] == "recovery.blocked" and blocked["body"]["state"] == "contract_changed"

    code, result, error = run_host(workspace, resume)
    assert code == 0 and result["response"] == "Read the corrected target.", (result, error)
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]
    turn.load()
    assert len(turn.effects) == 1


def test_headless_tool_scope_requires_the_enrolled_verifier_tool(workspace):
    code, output, error = run_host(workspace, [
        "-p", PROMPT, "--tool-scope", "read_file_lines", "--require-check", "python verify.py",
    ], output_format="text")
    assert code == 1 and "A required check needs run_command" in error, (output, error)
    assert not (workspace / "requests").exists()


def test_headless_recovers_the_admitted_approval_policy(workspace):
    turn = interrupted(workspace, "response-saved/1", launch_options=("--permission-mode", "allow-low"))
    assert turn.opened["headless_approval_policy"] == {
        "permission_mode": "allow-low", "allowed_tools": ["patch_file", "run_command"],
    }
    before = (workspace / "requests").read_text()
    resume = ["--resume-turn", turn.id]
    for flags in (["--permission-mode", "approve-all"], ["--allowed-tools", "patch_file,run_command,write_file"]):
        code, result, stderr = run_host(workspace, resume + flags, use_fixture_allowlist=False)
        assert code == 1 and result["state"] == "contract_changed", (result, stderr)
        assert (workspace / "requests").read_text() == before
        assert (workspace / "answer.py").read_text() == "value = 1\n"

    code, result, stderr = run_host(workspace, resume, use_fixture_allowlist=False)
    assert code == 0, (result, stderr)
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize("mode", ["apply", "missing", "verifier-only"])
def test_required_edit_repairs_prose_once_and_grades_settled_edits(workspace, mode):
    from wairu.sessions.required_edits import EXIT_REQUIRED_EDIT_MISSING

    (workspace / "required-edit-case").write_text(mode)
    flags = ["--require-edit", "answer.py", "-p", PROMPT]
    if mode == "verifier-only":
        (workspace / "verify.py").write_text("print('The unrelated verifier passed.')\n")
        flags += ["--require-check", f"{shlex.quote(sys.executable)} verify.py"]
    if mode == "apply":
        saved = interrupted(workspace, "edit-reminder", launch_options=("--require-edit", "answer.py"))
        assert saved.edit_reminder_step == 1 and saved.opened["required_edit_paths"] == ["answer.py"]
        assert not saved.results and (workspace / "requests").read_text().splitlines() == ["request"]
        flags = ["--resume-turn", saved.id]

    code, result, stderr = run_host(workspace, flags)

    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    turn = CodingReceipts(journal, str(workspace), result["turn_id"])
    turn.load()
    assert turn.edit_reminder_step == (2 if mode == "verifier-only" else 1)
    assert turn.closed == result
    if mode == "apply":
        assert code == 0 and result["response"] == "Applied the native edit.", (result, stderr)
        key = turn.call_key(1, "corrected")
        assert result["required_edits"] == {
            "status": "passed", "missing": [],
            "edits": [{"path": "answer.py", "result_sequence": turn.result_sequences[key]}],
        }
        assert (workspace / "answer.py").read_text() == "value = 2\n"
    else:
        assert code == EXIT_REQUIRED_EDIT_MISSING, (result, stderr)
        assert result["required_edits"] == {"status": "missing", "missing": ["answer.py"], "edits": []}
        assert (workspace / "answer.py").read_text() == "value = 1\n"
        if mode == "verifier-only":
            assert result["required_check"]["status"] == "passed"
    count = len((workspace / "requests").read_text().splitlines())
    assert count == (2 if mode == "missing" else 3)
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    assert len((workspace / "requests").read_text().splitlines()) == count


@pytest.mark.parametrize("reserve", [True, False], ids=["automatic-reservation", "opt-out"])
def test_headless_verification_round_is_reserved_after_required_edits(workspace, reserve):
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED

    (workspace / "required-edit-case").write_text("late-verifier")
    (workspace / "notes.txt").write_text("pending\n")
    options = ("--require-edit", "answer.py", "--require-check",
               f"{shlex.quote(sys.executable)} verify.py", "--max-tool-rounds", "3")
    config = workspace / "fixture.toml"
    opt_out = "\n[wairu.protocol]\nreserve_check_after_required_edits = false\n"
    if reserve:
        turn = interrupted(workspace, "check-reminder", launch_options=options)
        assert turn.check_reminder_step == turn.ordinary_tool_round_limit == 2
        config.write_text(config.read_text() + opt_out)
        code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    else:
        config.write_text(config.read_text() + opt_out)
        code, result, stderr = run_host(workspace, [*options, "-p", PROMPT])

    assert code == (0 if reserve else EXIT_REQUIRED_CHECK_FAILED), (result, stderr)
    assert result["required_edits"]["status"] == "passed"
    assert result["required_check"]["status"] == ("passed" if reserve else "failed")
    assert [call["name"] for call in result["tool_calls"]] == [
        "run_command", "patch_file", "run_command" if reserve else "patch_file",
    ]
    if reserve:
        assert result["required_check"]["result_sequence"] > result["required_edits"]["edits"][0]["result_sequence"]
        assert (workspace / "checks").read_text() == "file checked\n"
        assert (workspace / "notes.txt").read_text() == "pending\n"
    else:
        assert not (workspace / "checks").exists()
        assert (workspace / "notes.txt").read_text() == "recorded\n"


@pytest.mark.parametrize("change", ["before", "after", "after-cut", "stable"])
def test_required_check_binds_the_approved_edit_images(workspace, change):
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED

    (workspace / "required-edit-case").write_text(f"bound-verifier-{change.removesuffix('-cut')}")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'target = Path("answer.py")\n'
        'with Path("checks").open("ab") as log:\n'
        '    log.write(target.read_bytes())\n'
        + ('target.write_text("value = 1\\n")\n' if change.startswith("after") else '')
    )
    args = ["--require-edit", "answer.py", "--require-check", f"{shlex.quote(sys.executable)} verify.py",
            "--max-tool-rounds", "2", "-p", PROMPT]
    if change == "after-cut":
        turn = interrupted(workspace, "check-result", launch_options=args[:-2])
        key = next(key for key, row in turn.results.items() if "shell_completion" in row)
        assert "verifier_edit_plan_sha256" in turn.effects[key]["proof"]
        assert turn.effects[key]["required_edit_inputs"][0]["state"] == "after"
        assert turn.results[key]["required_edit_inputs"][0]["state"] == "before"
        (workspace / "answer.py").write_text("value = 2\n")
        args = ["--resume-turn", turn.id]
    code, result, stderr = run_host(workspace, args)
    assert result["required_edits"]["status"] == "passed", (result, stderr)
    assert (workspace / "checks").read_text() == ("value = 1\n" if change == "before" else "value = 2\n")
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert code == (0 if change == "stable" else EXIT_REQUIRED_CHECK_FAILED), (result, stderr)
    check = result["required_check"]
    assert check["status"] == ("passed" if change == "stable" else "superseded") and check["exit_code"] == 0
    if change != "stable":
        assert check["unconfirmed_edit_inputs"] == ["answer.py"]
    calls = (workspace / "requests").read_text()
    assert run_host(workspace, ["--resume-turn", result["turn_id"]])[:2] == (code, result)
    assert (workspace / "requests").read_text() == calls


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize("case", ["stable", "restore-after-exit", "drift-before-launch", "lost-observations", "changed-plan"])
def test_supervised_required_edit_recovers_the_original_verifier_images(workspace, case):
    from wairu.sessions.process_jobs import ProcessJobs
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED

    if case == "restore-after-exit":
        with (workspace / "fixture.toml").open("a") as profile:
            profile.write("\n[wairu.plugins.jobs]\nenabled=true\nforeground=true\n")
    queued = case in ("drift-before-launch", "changed-plan")
    change = {"restore-after-exit": 1, "drift-before-launch": 2}.get(case)
    (workspace / "required-edit-case").write_text("bound-verifier-stable")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'target = Path("answer.py")\n'
        'with Path("checks").open("ab") as log:\n'
        '    log.write(target.read_bytes())\n'
        + (f'target.write_text("value = {change}\\n")\n' if change else "")
    )
    flags = ["--require-edit", "answer.py", "--require-check", shlex.join([sys.executable, "verify.py"]),
             "--max-tool-rounds", "2"]
    cut = "foreground-before-supervisor" if queued else "shell-before-receipt"
    turn = interrupted(workspace, cut, launch_options=flags)
    jobs = ProcessJobs(turn.journal, turn.workspace, f"headless-{turn.id}")
    [job] = jobs.list()
    assert job["state"] == ("queued" if queued else "exited")
    marker = workspace / "checks"
    if queued:
        assert not marker.exists()
    else:
        assert marker.read_text() == "value = 2\n"
    if case == "restore-after-exit":
        assert (workspace / "answer.py").read_text() == "value = 1\n"
        (workspace / "answer.py").write_text("value = 2\n")
    if case == "drift-before-launch":
        (workspace / "answer.py").write_text("value = 1\n")
    if case in ("restore-after-exit", "drift-before-launch"):
        (workspace / "required-edit-case").write_text("bound-verifier-after")
    if case == "lost-observations":
        with jobs.journal.transaction(write=True) as db:
            db.execute("UPDATE local_jobs SET verifier_edit_inputs=NULL WHERE id=?", (job["id"],))
    if case == "changed-plan":
        with jobs.journal.transaction(write=True) as db:
            db.execute("UPDATE local_jobs SET verifier_edit_plan='[]' WHERE id=?", (job["id"],))

    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    if case == "changed-plan":
        assert not marker.exists()
    else:
        assert marker.read_text() == ("value = 1\n" if queued else "value = 2\n")
    if case in ("lost-observations", "changed-plan"):
        assert (code, result["state"]) == (1, "outcome_unknown"), (result, stderr)
        turn.load()
        assert not any("shell_completion" in row for row in turn.results.values())
        return

    stable = case == "stable"
    assert code == (0 if stable else EXIT_REQUIRED_CHECK_FAILED), (result, stderr)
    check = result["required_check"]
    assert check["status"] == ("passed" if stable else "superseded") and check["exit_code"] == 0
    assert result["required_edits"]["status"] == "passed" and (workspace / "answer.py").read_text() == "value = 2\n"
    if not stable:
        assert check["unconfirmed_edit_inputs"] == ["answer.py"]
    turn.load()
    [receipt] = [row for row in turn.results.values() if "shell_completion" in row]
    pair = receipt["supervisor_edit_inputs"]
    assert receipt["result"]["result"]["job_id"] == job["id"]
    assert (pair["before"][0]["state"], pair["after"][0]["state"]) == (
        "before" if queued else "after", "before" if case == "restore-after-exit" else "after",
    )
    assert receipt["required_edit_inputs"][0]["state"] == "after"
    attempts = (workspace / "requests").read_text()
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    assert (workspace / "requests").read_text() == attempts


def test_required_edit_detects_an_operator_revert_before_turn_closes(workspace):
    from wairu.sessions.required_edits import EXIT_REQUIRED_EDIT_MISSING

    (workspace / "required-edit-case").write_text("apply")
    turn = interrupted(workspace, "response-saved/2", launch_options=("--require-edit", "answer.py"))
    target = workspace / "answer.py"
    assert target.read_text() == "value = 2\n"
    target.write_text("value = 1\n")

    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])

    assert code == EXIT_REQUIRED_EDIT_MISSING, (result, stderr)
    assert result["required_edits"] == {
        "status": "missing", "missing": ["answer.py"], "edits": [], "unconfirmed": ["answer.py"],
    }
    assert "Required edit no longer confirmed" in stderr
    assert target.read_text() == "value = 1\n"
    assert (workspace / "handlers").read_text().splitlines() == ["patch_file"]
    count = len((workspace / "requests").read_text().splitlines())
    assert count == 3
    turn.load()
    assert turn.status()["required_edits"] == result["required_edits"]
    target.write_text("value = 2\n")
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    assert len((workspace / "requests").read_text().splitlines()) == count


@pytest.mark.parametrize("answer", ["Inspected the file. The edit is pending.", ""])
def test_empty_capped_synthesis_redrafts_once_after_restart(workspace, answer):
    from wairu.sessions.tool_outcomes import EMPTY_SYNTHESIS_NOTICE, EXIT_OUTPUT_TRUNCATED, TOOL_SYNTHESIS_EMPTY

    config = workspace / "fixture.toml"
    config.write_text(config.read_text() + '\n[wairu.protocol]\nmax_tool_rounds = 1\n')
    (workspace / "one-tool-round").touch()
    (workspace / "empty-synthesis").write_text(answer)
    turn = interrupted(workspace, "response-saved/1")
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == (0 if answer else EXIT_OUTPUT_TRUNCATED), (result, stderr)
    assert result["response"] == (answer or EMPTY_SYNTHESIS_NOTICE)
    assert result.get("tool_stop") == (None if answer else TOOL_SYNTHESIS_EMPTY)
    assert result["tool_round_limit_reached"] == 1
    assert [call["name"] for call in result["tool_calls"]] == ["read_file_lines"]
    turn.load()
    assert turn.closed == result
    replay_code, replay, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert (replay_code, replay) == (code, result)
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]


@pytest.mark.parametrize(("cut", "local_close"), [
    ("before-tool-stall", True), ("tools.stalled", True), ("tools.stalled", False),
], ids=["local-before-stall", "local-after-stall", "model-after-stall"])
def test_repeated_failed_rounds_survive_a_kill_and_report_a_stalled_turn(workspace, cut, local_close, monkeypatch):
    from benchmarks.chess_observations import report_activity
    from wairu.cli.turn_watch import format_watch_record, watch_turn
    from wairu.sessions.trace_loops import format_trace_loops, inspect_trace_loops

    (workspace / "repeat-failure").touch()
    if not local_close:
        settings = workspace / "fixture.toml"
        settings.write_text(settings.read_text() + '\n[wairu.protocol]\nheadless_stall_synthesis="model"\n')
    turn = interrupted(workspace, cut)
    assert (turn.tool_stall or {}).get("step") == (1 if cut == "tools.stalled" else None)
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"] * 2
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 2

    entry = """
from pathlib import Path
from tests.integration.test_coding_recovery import install_coding_provider
from wairu.cli.main import main
install_coding_provider(Path.cwd(), None, None)
"""
    if local_close and cut == "tools.stalled":
        entry += """
from wairu.cli.commands import print_cmd
async def unexpected_provider(*args, **kwargs):
    raise AssertionError("A committed local stop should close without initializing llmcore")
print_cmd._create_llmcore = unexpected_provider
"""
    entry += "main()\n"
    completed = subprocess.run(
        [sys.executable, "-c", entry, "--config", "fixture.toml", "--allowed-tools",
         "run_command,patch_file,read_file_lines", "--resume-turn", turn.id,
         "--output-format", "jsonl", "--trace-file", "stall-resume.jsonl"],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (
            str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH"),
        )))},
        cwd=workspace, capture_output=True, timeout=30,
    )
    assert completed.returncode == 6, (completed.stdout, completed.stderr)
    frames = [json.loads(line) for line in completed.stdout.splitlines()]
    assert frames[-1]["status"] == "stalled"
    [boundary] = [frame for frame in frames if frame["type"] == "tools.stalled"]
    assert boundary["step"] == 1 and boundary["replayed"] is (cut == "tools.stalled")
    assert boundary["reason"] == "repeated_tool_failure"
    synthesis = [frame for frame in frames if frame["type"] == "model.started" and frame["step"] == 2]
    proposals = [row for row in frames if row["type"] == "tool.proposed"]
    results = [row for row in frames if row["type"] == "tool.settled"]
    assert len(boundary["rounds"]) == 2
    for round_, proposal, result in zip(boundary["rounds"], proposals, results, strict=True):
        assert (round_["proposal_at"], round_["attempt_at"], round_["step"]) == (
            proposal["at"], proposal["attempt_at"], proposal["step"],
        )
        assert round_["result_count"] == round_["call_count"] == 1
        assert round_["results"] == [{"at": result["at"], "name": "read_file_lines", "ok": False, "executed": True}]
    [activity] = report_activity(frames)["tool_stalls"]
    assert activity["stop"] == boundary
    if local_close:
        [closure] = [frame for frame in frames if frame["type"] == "tools.stall_closed"]
        assert closure["tool_stall_at"] == boundary["at"] and activity["closed_locally_at"] == closure["at"]
        assert not synthesis and not activity["synthesis_attempts"]
    else:
        [final_request] = synthesis
        assert final_request["tool_stall_at"] == boundary["at"] and activity["synthesis_attempts"] == [final_request["at"]]

    watch = []
    watch_turn(turn.journal, str(workspace), turn.id, watch.append, after=proposals[-1]["at"], once=True)
    watched = next(row for row in watch if row.get("sequence") == boundary["at"])
    [stall] = watched["events"]
    assert stall["rounds"] == boundary["rounds"] and "proposals #" in format_watch_record(watched)
    with monkeypatch.context() as local:
        local.chdir(workspace)
        local.setattr("wairu.sessions.trace_loops.default_journal", lambda: turn.journal)
        inspection = inspect_trace_loops(turn_id=turn.id)
        assert inspection["stop"]["sequence"] == boundary["at"]
        assert [r["results"] for r in inspection["stop"]["rounds"]] == [r["results"] for r in boundary["rounds"]]
        assert [r["attempt_at"] for r in inspection["stop"]["rounds"]] == [p["attempt_at"] for p in proposals]
        resolution = inspection["stop"]["resolution"]
        assert resolution["state"] == ("closed_locally" if local_close else "closed_after_model_attempt")
        assert [row["at"] for row in resolution["model_attempts"]] == [row["at"] for row in synthesis]
        assert f"read_file_lines #{results[0]['at']} (failed)" in format_trace_loops(inspection)
    if cut == "before-tool-stall":
        trace = inspect_trace(workspace / "stall-resume.jsonl")
        assert trace["counts"]["tools.stalled"] == 1
    payload = frames[-1]["result"]
    assert payload["tool_stop"] == "repeated_tool_failure"
    assert payload.get("local_tool_stop_at") == (boundary["at"] if local_close else None)
    if local_close:
        assert payload["tokens_used_source"] == "settled_requests"
    assert payload["response"] == "Tool loop stopped after two identical failed rounds."
    assert [call["ok"] for call in payload["tool_calls"]] == [False, False]
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"] * 2
    request_count = 2 if local_close else 3
    assert (workspace / "requests").read_text().splitlines() == ["request"] * request_count

    code, replay, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 6 and replay == payload
    assert (workspace / "requests").read_text().splitlines() == ["request"] * request_count


@pytest.mark.parametrize(("case", "cut", "status"), [
    ("verify-stop", "before-tool-stall", "passed"),
    ("verify-stop", "tools.stalled", "passed"),
    ("verify-stop-failed", "check-result", "failed"),
    ("verify-stop-wrong", "check-reminder", "missing"),
    ("verify-stop-legacy", "tools.stalled", "missing"),
])
def test_stalled_turn_recovers_only_its_reserved_verifier(workspace, monkeypatch, case, cut, status):
    from benchmarks.chess_observations import report_activity
    from wairu.cli.headless_jsonl import CodingFrames
    from wairu.cli.turn_watch import format_watch_record, watch_turn
    from wairu.sessions.trace_loops import inspect_trace_loops

    (workspace / "repeat-failure").write_text(case)
    if case == "verify-stop-legacy":
        (workspace / "pre-stall-check-evidence").touch()
    script = 'from pathlib import Path\nwith Path("checks").open("a") as out: out.write("once\\n")\n'
    (workspace / "verify.py").write_text(script + ("raise SystemExit(6)\n" if status == "failed" else ""))
    rounds = 3 if status == "failed" else 5
    options = ("--require-check", f"{shlex.quote(sys.executable)} verify.py", "--reserve-check-round",
               "--max-tool-rounds", str(rounds))
    turn = interrupted(workspace, cut, launch_options=options)
    assert (workspace / "checks").exists() is (cut == "check-result")
    if cut == "tools.stalled" and case != "verify-stop-legacy":
        assert turn.local_stall_at is None and turn.check_reminder_step is None
    code, result, error = run_host(workspace, ["--resume-turn", turn.id])
    expected = 0 if (case, status) == ("verify-stop", "passed") else 6
    assert code == expected and result["tool_stop"] == "repeated_tool_failure", (result, error)
    assert result["required_check"]["status"] == status
    assert ("verified_completion" in result) is (expected == 0), result
    if expected == 0:
        marker = result["verified_completion"]
        assert marker["status"] == "passed" and marker["step"] == marker["stall_step"] + 1 == 2
    turn.load()
    assert turn.tool_stall["step"] == 1
    executed = status != "missing"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"] * 2 + (["run_command"] if executed else [])
    if executed:
        assert (workspace / "checks").read_text() == "once\n"
    if case == "verify-stop-legacy":
        assert result["local_tool_stop_at"] == turn.tool_stall["sequence"]
        assert turn.check_reminder_step is None
    else:
        assert turn.check_reminder_step == 2 and "local_tool_stop_at" not in result
        frames = []
        projection = CodingFrames(lambda kind, **fields: frames.append({"type": kind, **fields}))
        for row in turn.journal.replay(str(workspace), "coding", turn.id):
            projection.receipt(row["kind"], row["body"], row["seq"])
        activity = report_activity(frames)
        [stall] = activity["tool_stalls"]
        [check] = activity["verification_steps"]
        assert check["step"] == stall["verification_step"] == 2
        assert check["tool_stall_at"] == turn.tool_stall["sequence"]
        synthesis = [row["start"]["at"] for row in activity["model_requests"] if row["start"]["step"] == 3]
        assert len(synthesis) == int(executed) and stall["synthesis_attempts"] == synthesis
        watched = []
        watch_turn(turn.journal, str(workspace), turn.id, watched.append, once=True)
        reminder = next(row for row in watched if row.get("sequence") == check["sequence"])
        assert "verification after tool stop" in format_watch_record(reminder)
        with monkeypatch.context() as local:
            local.chdir(workspace)
            local.setattr("wairu.sessions.trace_loops.default_journal", lambda: turn.journal)
            traced = inspect_trace_loops(turn_id=turn.id)["stop"]["resolution"]
            assert traced["verification"]["result"] == result["required_check"]
            assert traced["model_attempts"][0]["phase"] == "verification"
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)


@pytest.mark.parametrize("defer", [True, False])
def test_stalled_turn_defers_automatic_verifier_with_missing_required_edit(workspace, defer):
    (workspace / "repeat-failure").write_text("verify-stop")
    (workspace / "verify.py").write_text('from pathlib import Path\nPath("checks").write_text("once\\n")\n')
    profile = workspace / "fixture.toml"
    base = profile.read_text() + "\n[wairu.protocol]\n"
    profile.write_text(base + f"defer_stall_check_until_edits = {str(defer).lower()}\n")
    options = ("--require-edit", "answer.py", "--require-check", shlex.join([sys.executable, "verify.py"]),
               "--reserve-check-round", "--max-tool-rounds", "5")
    turn = interrupted(workspace, "tools.stalled", launch_options=options)
    assert turn.opened.get("defer_stall_check_until_edits", False) is defer
    assert not (workspace / "checks").exists()
    profile.write_text(base + f"defer_stall_check_until_edits = {str(not defer).lower()}\n")
    resume = ["--resume-turn", turn.id]
    code, result, error = run_host(workspace, resume)
    assert result["tool_stop"] == "repeated_tool_failure", (result, error)
    assert result["required_edits"]["missing"] == ["answer.py"]
    assert result["required_check"]["status"] == ("missing" if defer else "passed")
    turn.load()
    assert turn.check_reminder_step == (None if defer else 2)
    assert (workspace / "checks").exists() is not defer
    assert run_host(workspace, resume)[:2] == (code, result)


@pytest.mark.parametrize(("enabled", "cut", "changed"), [
    (True, "edit.read_recovery", False), (True, "response-saved/2", False),
    (False, "response-saved/2", False), (True, "edit.read_recovery", True),
])
def test_repeated_reads_pin_one_exact_edit_on_a_recorded_turn(workspace, enabled, cut, changed):
    from wairu.plugins.text_edits import byte_revision

    (workspace / "repeat-read").write_text("focus-required-edit")
    profile = workspace / "fixture.toml"
    base = profile.read_text() + "\n[wairu.protocol]\n"
    profile.write_text(base + f"focus_required_edit_after_repeated_reads = {str(enabled).lower()}\n")
    options = ("--require-edit", "answer.py", "--require-check", shlex.join([sys.executable, "verify.py"]),
               "--max-tool-rounds", "6")
    turn = interrupted(workspace, cut, launch_options=options)
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    assert (turn.read_edit_recovery is not None) is enabled
    if enabled:
        assert turn.read_edit_recovery["revision"] == byte_revision(b"value = 1\n")
        assert turn.read_edit_recovery["step"] == 2
    if changed:
        (workspace / "answer.py").write_text("value = 1\n# operator edit\n")
    profile.write_text(base + f"focus_required_edit_after_repeated_reads = {str(not enabled).lower()}\n")
    resume = ["--resume-turn", turn.id]
    code, result, error = run_host(workspace, resume)
    turn.load()
    handlers = (workspace / "handlers").read_text().splitlines()
    if changed:
        assert code != 0 and result["state"] == "read_recovery_source_changed", (result, error)
        assert (workspace / "answer.py").read_text() == "value = 1\n# operator edit\n"
        assert handlers == ["read_file_lines"] * 2 and not (workspace / "checks").exists()
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
        (workspace / "answer.py").write_text("value = 1\n")
        code, result, error = run_host(workspace, resume)
        assert code == 0 and result["required_check"]["status"] == "passed", (result, error)
    elif enabled:
        assert code == 0 and result["required_check"]["status"] == "passed", (result, error)
        assert turn.status()["read_edit_recovery"] == turn.read_edit_recovery
        assert (workspace / "answer.py").read_text() == "value = 2\n"
        assert handlers == ["read_file_lines"] * 2 + ["patch_file", "run_command"]
        assert (workspace / "checks").read_text() == "file checked\n"
    else:
        assert result["tool_stop"] == "repeated_unchanged_reads", (result, error)
        assert result["required_check"]["status"] == "missing" and handlers == ["read_file_lines"] * 3
        assert not (workspace / "checks").exists()
    requests = (workspace / "requests").read_bytes()
    assert run_host(workspace, resume)[:2] == (code, result)
    assert (workspace / "requests").read_bytes() == requests


@pytest.mark.parametrize("case", ["continued", "changed", "disabled", "insufficient_source_budget", "whole"])
def test_last_edit_before_verifier_reuses_the_named_read_after_a_different_read(workspace, case):
    mode = "last-edit-before-verifier-whole" if case == "whole" else "last-edit-before-verifier"
    (workspace / "repeat-read").write_text(mode)
    profile = workspace / "fixture.toml"
    base = profile.read_text() + "\n[wairu.protocol]\n"
    limit = {"disabled": 0, "insufficient_source_budget": 1}.get(case, 256)
    profile.write_text(base + f"last_required_edit_source_bytes = {limit}\n")
    options = ("--require-edit", "answer.py", "--require-check", shlex.join([sys.executable, "verify.py"]),
               "--reserve-check-round", "--max-tool-rounds", "4")
    reserved = case in {"continued", "changed", "whole"}
    turn = interrupted(workspace, "edit.read_recovery" if reserved else "response-saved/2", launch_options=options)
    assert turn.opened.get("last_required_edit_source_bytes", 0) == limit
    if reserved:
        from wairu.cli.turn_watch import format_watch_record, watch_turn

        target = turn.read_edit_recovery
        assert (target["step"], target["path"], target["reason"]) == (2, "answer.py", "last_edit_before_verifier")
        assert target["result_sequence"] == turn.result_sequences[turn.call_key(0, "read-focus-0")]
        if case == "whole":
            saved = turn.results[turn.call_key(0, "read-focus-0")]["result"]
            assert saved["local_text_edit_source"] == "answer.py" and saved["result"]["revision_status"] == "complete"
        watched = []
        watch_turn(turn.journal, str(workspace), turn.id, watched.append, once=True)
        [record] = [row for row in watched if row.get("sequence") == target["sequence"]]
        assert "last edit before verifier" in format_watch_record(record)
        assert "value = 1" not in json.dumps(record)
    else:
        assert turn.read_edit_recovery is None
    profile.write_text(base + f"last_required_edit_source_bytes = {0 if limit else 256}\n"
                       "last_required_edit_whole_file_reads = false\n")
    resume = ["--resume-turn", turn.id]
    if case == "changed":
        (workspace / "answer.py").write_text("value = 3\n")
        code, result, error = run_host(workspace, resume)
        assert code and result["state"] == "read_recovery_source_changed", (result, error)
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
        assert not (workspace / "checks").exists()
        (workspace / "answer.py").write_text("value = 1\n")
    code, result, error = run_host(workspace, resume)
    turn.load()
    assert turn.check_reminder_step == 3
    if reserved:
        assert code == 0 and result["required_edits"]["status"] == "passed", (result, error)
        assert result["required_check"]["status"] == "passed"
        assert (workspace / "checks").read_text() == "file checked\n"
        first = "read_file" if case == "whole" else "read_file_lines"
        assert (workspace / "handlers").read_text().splitlines() == [first, "read_file_lines", "patch_file", "run_command"]
    else:
        assert code and result["required_edits"]["missing"] == ["answer.py"], (result, error)
        assert result["required_check"]["status"] == "failed"
        assert turn.read_edit_recovery is None
    requests = (workspace / "requests").read_bytes()
    assert run_host(workspace, resume)[:2] == (code, result)
    assert (workspace / "requests").read_bytes() == requests


@pytest.mark.parametrize("case", [
    "reservation", "approval", "line-patches", "changed", "crossed-revisions", "limit", "unread", "tool-scope", "history",
    "whole-both", "whole-mixed", "whole-truncated", "whole-disabled", "whole-decoy",
])
def test_final_edit_round_can_commit_all_named_paths_in_one_local_patch(workspace, case):
    from wairu.cli.turn_watch import format_watch_record, watch_turn

    (workspace / "repeat-read").write_text(f"last-edit-group-{case}")
    sibling = workspace / "sibling.txt"
    line_patches = case == "line-patches"
    sibling_before = b"old\r\nold\r\n" if line_patches else b"old\r\n"
    sibling_after = b"old\r\nnew\r\n" if line_patches else b"new\r\n"
    sibling.write_bytes(sibling_before)
    whole = case.startswith("whole-")
    if whole and case != "whole-mixed":
        alias = workspace / "read-alias.txt"
        if case == "whole-decoy":
            alias.write_bytes(sibling.read_bytes())
        else:
            try:
                alias.symlink_to(sibling.name)
            except OSError as exc:
                pytest.skip(f"cannot create a file symlink in this fixture: {exc}")
    verifier = workspace / "verify.py"
    verifier.write_text(verifier.read_text().replace(
        'with Path("checks")', f'assert Path("sibling.txt").read_bytes() == {sibling_after!r}\nwith Path("checks")',
    ))
    profile = workspace / "fixture.toml"
    base = profile.read_text()
    if case == "whole-truncated":
        base = base.replace('[wairu.plugins.shell]', '[wairu.plugins.shell]\nmax_read_size=8')
    base += "\n[wairu.protocol]\nlast_required_edit_source_bytes = 512\n"
    initial_context = "false" if case == "history" else "true"
    profile.write_text(base + f"last_required_edit_group_limit = {1 if case == 'limit' else 2}\n"
                       f"last_required_edit_group_request_local = {initial_context}\n"
                       f"revisioned_line_patches = {str(line_patches).lower()}\n"
                       f"last_required_edit_whole_file_reads = {str(case != 'whole-disabled').lower()}\n")
    options = ("--require-edit", "answer.py", "--require-edit", "sibling.txt", "--require-check",
               shlex.join([sys.executable, "verify.py"]), "--reserve-check-round", "--max-tool-rounds", "4")
    if case == "tool-scope":
        options += ("--tool-scope", "read_file_lines,patch_file,run_command")
    ordinary = case in {"limit", "unread", "tool-scope", "whole-truncated", "whole-disabled", "whole-decoy"}
    cut = "response-saved/2" if ordinary else "approval.decided" if case == "approval" else "edit.read_recovery"
    turn = interrupted(workspace, cut, launch_options=options)
    assert (workspace / "answer.py").read_text() == "value = 1\n" and sibling.read_bytes() == sibling_before
    assert (turn.opened.get("revisioned_line_patches") is True) is line_patches
    assert not (workspace / "checks").exists()
    if whole:
        first = turn.results[turn.call_key(0, "read-group-0")]["result"]
        second = turn.results[turn.call_key(1, "read-group-1")]["result"]
        assert first["tool_name"] == "read_file" and second["tool_name"] == (
            "read_file_lines" if case == "whole-mixed" else "read_file"
        )
        status = "truncated" if case == "whole-truncated" else "complete"
        assert first["result"]["revision_status"] == status
        assert first.get("local_text_edit_source") == ("answer.py" if status == "complete" and case != "whole-disabled" else None)
        assert second.get("local_text_edit_source") == ("sibling.txt" if case in {"whole-both", "whole-truncated"} else None)
    if ordinary:
        assert turn.read_edit_recovery is None
    else:
        assert turn.opened["last_required_edit_group_limit"] == 2
        assert turn.opened.get("last_required_edit_group_request_local", False) is (case != "history")
        reservation = turn.read_edit_recovery
        assert reservation["step"] == 2 and reservation["reason"] == "last_edit_group_before_verifier"
        assert [row["path"] for row in reservation["targets"]] == ["answer.py", "sibling.txt"]
        assert [row["result_sequence"] for row in reservation["targets"]] == [
            turn.result_sequences[turn.call_key(step, f"read-group-{step}")] for step in range(2)
        ]
        records = []
        watch_turn(turn.journal, str(workspace), turn.id, records.append, once=True)
        [event] = [row for row in records if row.get("sequence") == reservation["sequence"]]
        assert "last edit group before verifier · 2 files" in format_watch_record(event)
        assert "value = 1" not in json.dumps(event)
    if case == "approval":
        approval = turn.approvals[turn.call_key(2, "apply-group")]
        assert approval["approved"] is True and len(approval["files"]) == 2
    next_context = "true" if case == "history" else "false"
    profile.write_text(base + f"last_required_edit_group_limit = {2 if case == 'limit' else 1}\n"
                       f"last_required_edit_group_request_local = {next_context}\n"
                       f"revisioned_line_patches = {str(not line_patches).lower()}\n"
                       f"last_required_edit_whole_file_reads = {str(case == 'whole-disabled').lower()}\n")
    resume = ["--resume-turn", turn.id]
    if case == "changed":
        sibling.write_bytes(b"updated by the owner\r\n")
        code, result, error = run_host(workspace, resume)
        assert code and result["state"] == "read_recovery_source_changed", (result, error)
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
        assert (workspace / "answer.py").read_text() == "value = 1\n"
        sibling.write_bytes(sibling_before)
    code, result, error = run_host(workspace, resume)
    turn.load()
    if ordinary or case == "crossed-revisions":
        assert code and result["required_edits"]["missing"] == ["answer.py", "sibling.txt"], (result, error)
        assert turn.call_key(2, "apply-group") not in turn.approvals
        assert (workspace / "answer.py").read_text() == "value = 1\n" and sibling.read_bytes() == sibling_before
    else:
        assert code == 0 and result["required_check"]["status"] == "passed", (result, error)
        assert result["required_edits"]["status"] == "passed"
        edit = turn.approvals[turn.call_key(2, "apply-group")]
        assert len(edit["files"]) == 2 and edit["approved"] is True
        if case == "approval":
            assert edit == approval
        assert sibling.read_bytes() == sibling_after
        assert (workspace / "checks").read_text() == "file checked\n"
    requests = (workspace / "requests").read_bytes()
    assert run_host(workspace, resume)[:2] == (code, result)
    assert (workspace / "requests").read_bytes() == requests


@pytest.mark.parametrize("case", [
    "numbered", "whole", "group", "group-retry", "changed-again", "dispatched", "over-budget", "symlink", "secret",
])
def test_refresh_a_stale_reserved_edit_before_dispatch(workspace, case):
    from wairu.cli.turn_watch import format_watch_record, watch_turn
    from wairu.plugins.text_edits import byte_revision

    grouped = case in {"group", "group-retry"}
    retried = case == "group-retry"
    mode = ("last-edit-group" if grouped else "last-edit-before-verifier-whole" if case == "whole"
            else "last-edit-before-verifier")
    if case != "dispatched":
        mode += "-refresh"
    if retried:
        mode += "-retry"
    (workspace / "repeat-read").write_text(mode)
    profile = workspace / "fixture.toml"
    base = profile.read_text() + "\n[wairu.protocol]\nlast_required_edit_source_bytes = 512\nrevisioned_line_patches = false\n"
    scan_bytes = 12 if case == "over-budget" else 1024
    initial = base + f"last_required_edit_refresh_bytes = {scan_bytes}\nlast_required_edit_group_limit = 2\n"
    profile.write_text(initial)
    target = workspace / ("sibling.txt" if grouped else "answer.py")
    if grouped:
        target.write_bytes(b"old\r\n")
    verifier = workspace / "verify.py"
    lines = b"older\r\noperator note\r\n" if grouped else b"value = 3\n# operator note\n"
    final = b"new\r\noperator note\r\n" if grouped else b"value = 2\n# operator note\n"
    initial_check = 'assert Path("answer.py").read_bytes() == b"value = 2\\n"'
    fresh_check = f"assert Path({target.name!r}).read_bytes() == {final!r}"
    verifier.write_text(verifier.read_text().replace(initial_check, f"{initial_check}\n{fresh_check}" if grouped else fresh_check))
    options = ("--require-edit", "answer.py", "--require-check", shlex.join([sys.executable, "verify.py"]),
               "--reserve-check-round", "--max-tool-rounds", "4")
    if grouped:
        options += ("--require-edit", "sibling.txt")
    turn = interrupted(workspace, "response-saved/2" if case == "dispatched" else "edit.read_recovery",
                       launch_options=options)
    reservation = turn.read_edit_recovery.copy()
    assert turn.opened["last_required_edit_refresh_bytes"] == scan_bytes
    profile.write_text(initial.replace(f"refresh_bytes = {scan_bytes}", "refresh_bytes = 0")
                       + "last_required_edit_group_retry = false\n")
    resume = ["--resume-turn", turn.id]
    if case == "symlink":
        other = workspace / "unadmitted.txt"
        other.write_bytes(lines)
        target.unlink()
        try:
            target.symlink_to(other.name)
        except OSError as exc:
            pytest.skip(f"cannot create a file symlink in this fixture: {exc}")
    else:
        target.write_bytes(b'token = "fixture-private-value"\n' if case == "secret" else lines)
    if case in {"numbered", "whole", "group", "group-retry", "changed-again"}:
        run_host(workspace, resume, crash="edit.read_recovery.refreshed")
        turn.load()
        assert turn.read_edit_recovery == reservation
        refresh = turn.read_edit_refresh
        assert refresh["reservation_sequence"] == reservation["sequence"]
        assert refresh["sources"] == [{"path": target.name, "revision": byte_revision(lines),
                                       "lines": ["older" if grouped else "value = 3"]}]
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
        assert target.read_bytes() == lines and not (workspace / "checks").exists()
        watched = []
        watch_turn(turn.journal, str(workspace), turn.id, watched.append, once=True)
        event, = [row for row in watched if row.get("sequence") == refresh["sequence"]]
        assert "refreshed 1 file" in format_watch_record(event)
        assert all(value not in json.dumps(event) for value in ("operator note", "value = 3", "older"))
        if case == "changed-again":
            target.write_bytes(lines + b"# more work\n")
        elif retried:
            run_host(workspace, resume, crash="reserved-group-rejection")
            turn.load()
            assert turn.boundary_argument_repair_step == 3
            assert turn.steps[2]["tool_rejection"]["issue"]["tool"] == "patch_files"
            assert turn.call_key(2, "bad-group-array") not in turn.approvals
            assert (workspace / "requests").read_text().splitlines() == ["request"] * 3

    code, result, error = run_host(workspace, resume)
    turn.load()
    if case in {"changed-again", "over-budget", "symlink", "secret"}:
        assert code and result["state"] == "read_recovery_source_changed", (result, error)
        assert bool(turn.read_edit_refresh) is (case == "changed-again")
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
        assert not (workspace / "checks").exists()
        return
    if case == "dispatched":
        assert code and turn.read_edit_refresh is None, (result, error)
        assert target.read_bytes() == lines and not (workspace / "checks").exists()
        return
    assert code == 0 and result["required_check"]["status"] == "passed", (result, error)
    assert result["required_edits"]["status"] == "passed" and target.read_bytes() == final
    attempts = [row["body"] for row in turn.journal.replay(str(workspace), "coding", turn.id)
                if row["kind"] == "attempt.started" and "read_edit_refresh_sequence" in row["body"]]
    assert [row["step"] for row in attempts] == ([2, 3] if retried else [2])
    assert all(row["read_edit_refresh_sequence"] == refresh["sequence"] for row in attempts)
    key = turn.call_key(3 if retried else 2, "apply-group" if grouped else "apply-focus")
    assert turn.approvals[key]["approved"] is True
    assert (workspace / "checks").read_text() == "file checked\n"
    requests = (workspace / "requests").read_bytes()
    assert run_host(workspace, resume)[:2] == (code, result)
    assert (workspace / "requests").read_bytes() == requests


def test_committed_stall_delivers_a_correction_queued_before_closure(workspace):
    from uuid import uuid4

    from wairu.sessions.turn_steering import queue_steering

    (workspace / "repeat-failure").write_text("steered")
    turn = interrupted(workspace, "tools.stalled", launch_options=("--allow-steering",))
    correction = "Confirm the previous failure before finishing."
    queued = queue_steering(turn.journal, str(workspace), turn.id, uuid4().hex, turn.tail, correction, headless=True)
    assert queued["state"] == "queued" and queued["at"] == turn.tool_stall["sequence"]
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 6 and "local_tool_stop_at" not in result, (result, stderr)
    turn.load()
    assert any(row["text"] == correction for row in turn.steering_steps[2])
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"] * 2
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3


@pytest.mark.parametrize("case", ["same", "changed"])
def test_repeated_successful_reads_stop_only_without_new_evidence(workspace, case, monkeypatch):
    from benchmarks.chess_observations import report_trial
    from wairu.cli.main import app
    from wairu.sessions.tool_outcomes import EXIT_TOOL_STALLED, TOOL_READ_STALLED, TOOL_READ_STALL_MESSAGE
    from wairu.sessions.trace_loops import format_trace_loops, inspect_trace_loops

    (workspace / "repeat-read").write_text(case)
    if case == "same":
        turn = interrupted(workspace, "before-read-stall")
        assert turn.tool_stall is None and len(turn.results) == 3
        code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
        assert code == EXIT_TOOL_STALLED and result["tool_stop"] == TOOL_READ_STALLED, (result, stderr)
        assert result["response"] == f"{TOOL_READ_STALL_MESSAGE}\n\nI found the setting in answer.py."
        turn.load()
        stop = turn.tool_stall
        assert stop["step"] == 2 and stop["reason"] == TOOL_READ_STALLED
        with monkeypatch.context() as local:
            local.chdir(workspace)
            local.setenv("HOME", str(workspace))
            report = inspect_trace_loops(turn_id=turn.id)
        assert report["stop"]["reason"] == TOOL_READ_STALLED
        assert "Wairu stopped after unchanged local reads" in format_trace_loops(report)
        replayed, replay, _ = run_host(workspace, ["--resume-turn", turn.id])
        assert replayed == code and replay == result
    else:
        code, result, stderr = run_host(workspace, ["--record-turn", "-p", PROMPT])
        assert code == 0 and "tool_stop" not in result, (result, stderr)
        assert result["response"] == "I found the setting in answer.py."
        journal = SessionJournal(workspace / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()

    receipts = sorted(turn.result_sequences.values())
    derived_repeats = [{"tool": "read_file_lines", "previous_result_sequence": earlier, "result_sequence": later}
                       for earlier, later in zip(receipts, receipts[1:])]
    if case == "changed":
        derived_repeats.pop()
    expected_reads = {"successful": 3, "comparable": 3, "repeated": len(derived_repeats),
                      "repeated_by_tool": {"read_file_lines": len(derived_repeats)}, "recent_repeats": derived_repeats}
    trial = workspace / "trial-evidence"
    trial.mkdir()
    (trial / "home").symlink_to(workspace, target_is_directory=True)
    assert report_trial(trial, workspace, summary=True)["local_reads"] == expected_reads
    with monkeypatch.context() as local:
        local.chdir(workspace)
        local.setenv("HOME", str(workspace))
        usage = CliRunner().invoke(app, ["turn", "usage", turn.id, "--json"])
    assert usage.exit_code == 0, usage.output
    usage_report = json.loads(usage.stdout)
    assert usage_report["tool_activity"]["local_reads"] == expected_reads
    assert {"metric": "Repeated local reads",
            "value": f"{len(derived_repeats)} repeats · 3/3 successful reads comparable"} in usage_report["rows"]
    assert all(text not in usage.stdout for text in ("answer.py", "value = 1", "value = 2"))

    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"] * 3
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4


@pytest.mark.parametrize(("case", "paired"), [("builtin", False), ("builtin", True), ("substitute", True)])
def test_recorded_text_reads_count_only_trusted_equal_payloads(workspace, case, paired, monkeypatch):
    from benchmarks.chess_observations import report_trial
    from wairu.cli.main import app

    (workspace / "text-reads").write_text(case)
    (workspace / "private.txt").write_text("contentAhidden-1")
    with (workspace / "fixture.toml").open("a") as profile:
        profile.write(f"max_read_size=8\npair_whole_file_read_receipts={str(paired).lower()}\n")
    turn = interrupted(workspace, "tool.result")
    [first] = turn.results.values()
    assert (first["result"].get("local_text_read") is True) is (case == "builtin")
    code, result, diagnostics = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Compared the text reads.", (result, diagnostics)
    turn.load()
    first_read, repeat_read, _ = sorted(turn.result_sequences.values())
    repeats = [{"tool": "read_file", "previous_result_sequence": first_read, "result_sequence": repeat_read}]
    expected = {"successful": 3, "comparable": 3 if case == "builtin" else 0,
                "repeated": 1 if case == "builtin" else 0,
                "repeated_by_tool": {"read_file": 1} if case == "builtin" else {},
                "recent_repeats": repeats if case == "builtin" else []}
    trial = workspace / "trial-evidence"
    trial.mkdir()
    (trial / "home").symlink_to(workspace, target_is_directory=True)
    assert report_trial(trial, workspace, summary=True)["local_reads"] == expected
    with monkeypatch.context() as local:
        local.chdir(workspace)
        local.setenv("HOME", str(workspace))
        usage = CliRunner().invoke(app, ["turn", "usage", turn.id, "--json"])
    assert usage.exit_code == 0, usage.output
    assert json.loads(usage.stdout)["tool_activity"]["local_reads"] == expected
    assert all(text not in usage.stdout for text in ("private.txt", "contentA", "contentB", "hidden-2"))
    assert (workspace / "handlers").read_text().splitlines() == ["read_file"] * 3
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4


@pytest.mark.parametrize(("case", "cut", "length"), [
    ("cycle-2", "before-read-cycle", 2), ("cycle-3", "tools.stalled", 3),
    ("cycle-changed", None, 2), ("cycle-legacy", "before-read-cycle", 2),
])
def test_repeated_local_read_cycles_stop_and_replay_with_the_original_policy(workspace, monkeypatch, case, cut, length):
    from wairu.sessions.tool_outcomes import EXIT_TOOL_STALLED, TOOL_READ_CYCLE_MESSAGE, TOOL_READ_CYCLE_STALLED
    from wairu.sessions.trace_loops import format_trace_loops, inspect_trace_loops
    from wairu.sessions.trace_timeline import format_timeline, inspect_local_timeline

    (workspace / "repeat-read").write_text(case)
    for name in ("alternate.py", "detail.py"):
        (workspace / name).write_text("value = 1\n")
    options = ("--max-tool-rounds", "8") if length == 3 else ()
    stopped = case in {"cycle-2", "cycle-3"}
    if cut:
        turn = interrupted(workspace, cut, launch_options=options)
        assert len(turn.results) == length * 2
        assert (turn.tool_stall is not None) is (cut == "tools.stalled")
        code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    else:
        code, result, stderr = run_host(workspace, ["--record-turn", "-p", PROMPT])
    expected = "I found the setting in answer.py."
    if stopped:
        assert code == EXIT_TOOL_STALLED and result["tool_stop"] == TOOL_READ_CYCLE_STALLED, (result, stderr)
        assert result["response"] == f"{TOOL_READ_CYCLE_MESSAGE}\n\n{expected}"
        turn.load()
        assert turn.tool_stall["cycle_length"] == length and turn.tool_stall["step"] == 2 * length - 1
        with monkeypatch.context() as local:
            local.chdir(workspace)
            local.setenv("HOME", str(workspace))
            report = inspect_trace_loops(turn_id=turn.id)
            timeline = format_timeline(inspect_local_timeline([], turn_id=turn.id))
        assert f"repeated {length}-round cycle" in format_trace_loops(report)
        assert f"Repeated {length}-round read cycle stopped the loop" in timeline
        replayed, replay, _ = run_host(workspace, ["--resume-turn", turn.id])
        assert (replayed, replay) == (code, result)
    else:
        assert code == 0 and "tool_stop" not in result, (result, stderr)
        assert result["response"] == expected
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"] * (length * 2)
    assert (workspace / "requests").read_text().splitlines() == ["request"] * (length * 2 + 1)


@pytest.mark.parametrize(("case", "recorded", "rounds", "reads", "reason"), [
    ("reordered", False, 3, 6, "repeated_unchanged_reads"),
    ("reordered", True, 3, 6, "repeated_unchanged_reads"),
    ("cycle-2", False, 4, 4, "repeated_read_cycle"),
    ("cycle-changed", False, 4, 4, None),
])
def test_local_read_loop_uses_completed_results_in_live_and_recorded_turns(workspace, case, recorded, rounds, reads, reason):
    (workspace / "repeat-read").write_text(case)
    (workspace / "alternate.py").write_text("value = 1\n")
    code, result, stderr = run_host(workspace, [*(["--record-turn"] if recorded else []), "-p", PROMPT])
    assert (code, result.get("tool_stop")) == (6 if reason else 0, reason), (result, stderr)
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"] * reads
    assert (workspace / "requests").read_text().splitlines() == ["request"] * (rounds + 1)


@pytest.mark.parametrize("case", ["malformed", "schema", "again", "exclusive", "exclusive-legacy", "exclusive-v4", "unadvertised"])
def test_invalid_native_group_recovers_after_saved_reply_and_repairs_once(workspace, case):
    from io import StringIO

    from llmcore.api import LLMCore

    from wairu.cli.headless_jsonl import HeadlessJsonl
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory

    if not getattr(LLMCore, "supports_tool_proposal_validation", False):
        pytest.skip("requires saved native tool proposal validation")
    (workspace / "proposal-repair").write_text(case)
    turn = interrupted(workspace, "response-saved/0")
    assert not turn.steps and not (workspace / "handlers").exists()
    trace = workspace / "proposal-repair.jsonl"
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id, "--trace-file", str(trace)])
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    turn.load()
    reason = "malformed" if case in {"malformed", "again"} else "rejected"
    expected = {"reason": reason, "repair": True}
    issue = {"schema": "argument_schema", "exclusive": "exclusive_tool", "unadvertised": "unadvertised_tool"}.get(case)
    if issue and getattr(LLMCore, "supports_tool_proposal_issues", False):
        expected["issue"] = {"code": issue, "call": 2}
        if case == "schema" and getattr(LLMCore, "supports_tool_proposal_schema_fields", False):
            expected["issue"].update(
                tool="read_file_lines", violations=[{"path": ["path"], "rule": "type", "expected": "string"}],
            )
    assert turn.steps[0]["tool_rejection"] == expected
    assert not turn.steps[0]["calls"]
    timeline = inspect_timeline([trace], journal=turn.journal, workspace=turn.workspace)
    [settlement] = [row for row in timeline["events"] if row["sequence"] == turn.step_sequences[0]]
    assert settlement["tool_rejection"] == expected
    output = StringIO()
    HeadlessJsonl(output).replay(turn)
    frames = [json.loads(line) for line in output.getvalue().splitlines()]
    first = next(frame for frame in frames if frame["type"] == "tools.rejected")
    assert first["at"] == settlement["sequence"] and first["replayed"] is True
    assert {key: first[key] for key in expected} == expected
    execution = read_tool_inventory(turn.journal, turn.workspace, turn.id, first["attempt_at"])["tool_execution"]
    assert {key: execution[key] for key in expected} == expected
    assert "provider-only-tool-marker" not in output.getvalue()
    if case == "exclusive" and "issue" in expected:
        from base64 import b64decode

        from benchmarks.chess_observations import report_activity

        from wairu.host.service import HostService

        requests = report_activity(frames)["model_requests"]
        assert requests[0]["tool_rejection"] == first
        assert all("tool_rejection" not in row for row in requests[1:])
        service = HostService(turn.journal, turn.workspace, read_only=True)
        scope = {"turn_id": turn.id, "attempt": first["attempt_at"]}
        legacy = json.loads(b64decode(service.call("turn.tools", scope)["data"]))["tool_execution"]
        diagnosed = json.loads(b64decode(service.call("turn.tools", {**scope, "include_issues": True})["data"]))["tool_execution"]
        assert diagnosed == {**legacy, "issue": expected["issue"]}
    if case == "again":
        assert code == 7 and result["tool_stop"] == "invalid_tool_proposal", (result, stderr)
        assert not (workspace / "handlers").exists()
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
    else:
        assert code == 0 and result["response"] == "Read the corrected target.", (result, stderr)
        assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 3


@pytest.mark.parametrize("case", ["fields-dictionary", "fields-required", "fields-legacy", "fields-nested-edit", "fields-replacement"])
def test_named_schema_constraints_survive_edit_proposal_recovery(workspace, case):
    from base64 import b64decode

    from llmcore import LLMCore

    from wairu.host.service import HostService

    if not getattr(LLMCore, "supports_tool_proposal_schema_fields", False):
        pytest.skip("requires saved schema-field diagnoses")
    (workspace / "proposal-repair").write_text(case)
    turn = interrupted(workspace, "response-saved/0")
    assert not turn.steps and not (workspace / "handlers").exists()
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    code, result, error = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Applied the corrected edit.", (result, error)
    turn.load()
    base = {"code": "argument_schema", "call": 1}
    expected = base
    if case == "fields-dictionary":
        expected = {**base, "tool": "edit_file",
                    "violations": [{"path": ["edits", 0], "rule": "additional_type", "expected": "string"}]}
    elif case == "fields-required":
        expected = {**base, "tool": "edit_file", "violations": [{"path": ["path"], "rule": "required"}]}
    elif case == "fields-nested-edit":
        expected = {**base, "tool": "edit_file", "violations": [
            {"path": ["edits", 0, "new"], "rule": "required"},
            {"path": ["edits", 0, "old"], "rule": "required"},
            {"path": ["edits", 0], "rule": "additional_type", "expected": "string"},
            {"path": ["path"], "rule": "required"},
        ]}
    elif case == "fields-replacement":
        expected = {**base, "tool": "edit_file", "violations": [{"path": ["edits", 0, "new"], "rule": "required"}]}
    assert turn.steps[0]["tool_rejection"] == {"reason": "rejected", "repair": True, "issue": expected}
    assert turn.steps[0]["calls"] == []
    assert "private-" not in json.dumps(turn.steps)
    assert (workspace / "field-repair-prompt").read_text().count("Your last native tool proposal") == 1
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
    assert (workspace / "handlers").read_text().splitlines() == ["edit_file"]
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    service = HostService(turn.journal, turn.workspace, read_only=True)
    scope = {"turn_id": turn.id, "attempt": turn.reconciled_attempts[0]["attempt_sequence"],
             "include_issues": True, "include_schema_limits": True}
    older = json.loads(b64decode(service.call("turn.tools", scope)["data"]))["tool_execution"]
    latest = service.call("turn.tools", {**scope, "include_schema_fields": True})
    assert older["issue"] == base
    assert json.loads(b64decode(latest["data"]))["tool_execution"]["issue"] == expected


@pytest.mark.parametrize("mode", ["hint", "no-hint", "single"])
def test_invalid_patch_group_can_suggest_single_file_edit_after_restart(workspace, mode):
    from llmcore import LLMCore

    if not getattr(LLMCore, "supports_tool_proposal_schema_fields", False):
        pytest.skip("requires saved schema-field diagnoses")
    (workspace / "proposal-repair").write_text(f"patch-group-{mode}")
    profile = workspace / "fixture.toml"
    base = profile.read_text() + "\n[wairu.protocol]\n"
    enabled = mode != "no-hint"
    scope = "single-file" if mode == "single" else "full"
    profile.write_text(base + f"native_patch_group_repair_hint = {str(enabled).lower()}\n"
                       f"native_patch_group_repair_scope = {json.dumps(scope)}\n")
    turn = interrupted(workspace, "response-saved/0")
    assert turn.opened.get("native_patch_group_repair_hint", False) is enabled
    assert turn.opened.get("native_patch_group_repair_scope", "full") == scope
    assert (workspace / "answer.py").read_text() == "value = 1\n"
    profile.write_text(base + f"native_patch_group_repair_hint = {str(not enabled).lower()}\n"
                       f"native_patch_group_repair_scope = {json.dumps('full' if mode == 'single' else 'single-file')}\n")
    code, result, error = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Applied the corrected edit.", (result, error)
    turn.load()
    assert turn.steps[0]["calls"] == []
    assert turn.steps[0]["tool_rejection"]["issue"]["violations"] == [
        {"path": ["files"], "rule": "type", "expected": "array"},
    ]
    assert (workspace / "handlers").read_text().splitlines() == ["patch_file"]
    assert (workspace / "answer.py").read_text() == "value = 2\n"


@pytest.mark.parametrize(("case", "cut"), [
    ("limits-max", 0), ("limits-offset", 0), ("limits-legacy", 0),
    ("limits-again", 0), ("limits-again", 1), ("limits-v7", 0),
    ("limits-repeat", 0), ("limits-third", 0), ("limits-budget", 0), ("limits-separated", 0),
])
def test_range_schema_rejection_reads_exact_limits_after_saved_reply_recovery(workspace, case, cut):
    from base64 import b64decode

    from llmcore import LLMCore

    from wairu.host.service import HostService

    if not getattr(LLMCore, "supports_tool_proposal_schema_limits", False):
        pytest.skip("requires saved schema-limit diagnoses")
    (workspace / "proposal-repair").write_text(case)
    config = workspace / "fixture.toml"
    config.write_text(config.read_text().replace("[wairu.plugins.files]\n", "[wairu.plugins.files]\nbatch_reads=true\n"))
    options = ("--max-tool-rounds", "2") if case == "limits-budget" else ()
    turn = interrupted(workspace, f"response-saved/{cut}", launch_options=options)
    assert list(turn.steps) == list(range(cut)) and not (workspace / "handlers").exists()
    code, result, error = run_host(workspace, ["--resume-turn", turn.id])
    turn.load()
    issues = [row["tool_rejection"] for row in turn.steps.values() if "tool_rejection" in row]
    base = {"code": "argument_schema", "call": 1}
    offset = [{"path": ["ranges", 0, "after"], "rule": "maximum", "bound": 24},
              {"path": ["ranges", 0, "offset"], "rule": "minimum", "bound": 1}]
    maximum = [{"path": ["ranges", 0, "max_chars"], "rule": "maximum", "bound": 4096}]
    expected = base if case == "limits-legacy" else {
        **base, "tool": "read_file_ranges", "violations": offset if case == "limits-offset" else maximum,
    }
    assert issues[0] == {"reason": "rejected", "repair": True, "issue": expected}
    assert turn.steps[0]["calls"] == []
    assert "private-range-marker" not in json.dumps(turn.steps)
    two_corrections = case in {"limits-again", "limits-third", "limits-separated"}
    prompts = (workspace / "range-repair-prompt").read_text()
    assert prompts.count("Your last native tool proposal") == (2 if two_corrections else 1)
    service = HostService(turn.journal, turn.workspace, read_only=True)
    scope = {"turn_id": turn.id, "attempt": turn.reconciled_attempts[cut]["attempt_sequence"], "include_issues": True}
    legacy = json.loads(b64decode(service.call("turn.tools", scope)["data"]))["tool_execution"]
    detailed = service.call("turn.tools", {**scope, "include_schema_limits": True})
    assert legacy["issue"] == base
    offset_issue = {**base, "tool": "read_file_ranges", "violations": offset}
    assert json.loads(b64decode(detailed["data"]))["tool_execution"]["issue"] == (offset_issue if cut else expected)
    if case in {"limits-again", "limits-third", "limits-v7", "limits-budget"}:
        assert issues[1] == {"reason": "rejected", "repair": two_corrections, "issue": offset_issue}
    if case == "limits-repeat":
        assert issues[1] == {"reason": "rejected", "repair": False, "issue": expected}
    if case == "limits-third":
        assert issues[2] == {"reason": "rejected", "repair": False, "issue": {
            **base, "tool": "read_file_ranges", "violations": [{"path": ["ranges", 0, "limit"], "rule": "minimum", "bound": 1}],
        }}
    if case in {"limits-v7", "limits-repeat", "limits-third", "limits-budget"}:
        assert code == 7 and result["tool_stop"] == "invalid_tool_proposal", (result, error)
        assert not (workspace / "handlers").exists()
        assert (workspace / "requests").read_text().splitlines() == ["request"] * (3 if case == "limits-third" else 2)
    else:
        assert code == 0 and result["response"] == "Read the corrected range.", (result, error)
        reads = 2 if case == "limits-separated" else 1
        assert (workspace / "handlers").read_text().splitlines() == ["read_file_ranges"] * reads
        assert (workspace / "requests").read_text().splitlines() == ["request"] * (len(issues) + reads + 1)
        assert all(row["repair"] for row in issues)


@pytest.mark.parametrize("cut", ["before-mixed-stop", "tools.stalled"])
def test_repeated_failure_with_an_unchanged_read_closes_after_restart(workspace, monkeypatch, cut):
    from wairu.sessions.tool_outcomes import TOOL_MIXED_STALLED, TOOL_MIXED_STALL_MESSAGE
    from wairu.sessions.trace_loops import format_trace_loops, inspect_trace_loops

    (workspace / "repeat-failure").write_text("mixed")
    turn = interrupted(workspace, cut)
    assert len(turn.results) == 4
    assert (turn.tool_stall is not None) is (cut == "tools.stalled")
    assert turn.tool_stall_evidence(1)["reason"] == TOOL_MIXED_STALLED
    code, result, error = run_host(workspace, ["--resume-turn", turn.id])
    turn.load()
    assert code == 6 and result["tool_stop"] == TOOL_MIXED_STALLED, (result, error)
    assert result["response"] == TOOL_MIXED_STALL_MESSAGE
    assert result["local_tool_stop_at"] == turn.tool_stall["sequence"]
    assert [call["ok"] for call in result["tool_calls"]] == [False, True] * 2
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 2
    with monkeypatch.context() as local:
        local.chdir(workspace)
        local.setattr("wairu.sessions.trace_loops.default_journal", lambda: turn.journal)
        report = inspect_trace_loops(turn_id=turn.id)
    assert [round_["result_count"] for round_ in report["stop"]["rounds"]] == [2, 2]
    assert "repeated failures with unchanged local reads" in format_trace_loops(report)
    replayed, replay, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert (replayed, replay) == (code, result)
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 2


@pytest.mark.parametrize(("case", "cut", "length"), [
    ("failure-cycle", "before-mixed-stop", 2), ("failure-cycle-three", "tools.stalled", 3),
])
def test_alternating_read_and_failed_edit_stops_at_the_saved_cycle(workspace, monkeypatch, case, cut, length):
    from io import StringIO

    from wairu.cli.headless_jsonl import HeadlessJsonl
    from wairu.sessions.tool_outcomes import TOOL_FAILURE_CYCLE_STALLED, TOOL_FAILURE_CYCLE_MESSAGE
    from wairu.sessions.trace_loops import format_trace_loops, inspect_trace_loops

    (workspace / "repeat-failure").write_text(case)
    (workspace / "alternate.py").write_text("details = 1\n")
    turn = interrupted(workspace, cut, launch_options=["--max-tool-rounds", "8"])
    evidence = turn.tool_stall_evidence(length * 2 - 1)
    assert (evidence["reason"], evidence["cycle_length"]) == (TOOL_FAILURE_CYCLE_STALLED, length)
    assert len(turn.results) == length * 2
    assert (turn.tool_stall is not None) is (cut == "tools.stalled")
    code, result, error = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 6 and result["tool_stop"] == TOOL_FAILURE_CYCLE_STALLED, (result, error)
    assert result["response"] == TOOL_FAILURE_CYCLE_MESSAGE
    turn.load()
    assert result["local_tool_stop_at"] == turn.tool_stall["sequence"]
    assert (workspace / "answer.py").read_text() == "value = 1\n"

    with monkeypatch.context() as local:
        local.chdir(workspace)
        local.setattr("wairu.sessions.trace_loops.default_journal", lambda: turn.journal)
        report = inspect_trace_loops(turn_id=turn.id)
    causal = [row["results"][0] for row in report["stop"]["rounds"]]
    assert [row["at"] for row in causal] == sorted(turn.result_sequences.values())
    assert [row["ok"] for row in causal] == ([True, False] + [True] * (length - 2)) * 2
    assert f"repeated {length}-round cycle with failures" in format_trace_loops(report)
    output = StringIO()
    HeadlessJsonl(output).replay(turn)
    [frame] = [row for line in output.getvalue().splitlines() if (row := json.loads(line))["type"] == "tools.stalled"]
    assert frame["rounds"] == report["stop"]["rounds"] and frame["cycle_length"] == length
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    assert (workspace / "requests").read_text().splitlines() == ["request"] * (length * 2)


@pytest.mark.parametrize(("case", "recorded", "reason", "requests"), [
    ("failure-cycle", False, "repeated_failure_cycle", 5),
    ("failure-cycle-legacy", True, None, 5),
    ("failure-cycle-progress", True, None, 6),
])
def test_failure_cycle_policy_preserves_changed_evidence_and_older_turns(workspace, case, recorded, reason, requests):
    (workspace / "repeat-failure").write_text(case)
    if case == "failure-cycle-legacy":
        turn = interrupted(workspace, "before-read-cycle")
        assert turn.tool_stall_evidence(3) is None
        flags = ["--resume-turn", turn.id]
    else:
        flags = [*(["--record-turn"] if recorded else []), "-p", PROMPT]
    code, result, error = run_host(workspace, flags)
    assert (code, result.get("tool_stop")) == (6 if reason else 0, reason), (result, error)
    assert (workspace / "requests").read_text().splitlines() == ["request"] * requests
    if case == "failure-cycle-progress":
        assert (workspace / "answer.py").read_text() == "value = 2\n"


@pytest.mark.parametrize(("case", "recorded"), [("mixed", False), ("mixed-progress", True), ("mixed-progress", False)])
def test_mixed_round_preserves_tools_only_when_the_read_changes(workspace, case, recorded):
    from wairu.sessions.tool_outcomes import TOOL_MIXED_STALLED

    (workspace / "repeat-failure").write_text(case)
    code, result, error = run_host(workspace, [*(["--record-turn"] if recorded else []), "-p", PROMPT])
    expected = (0, None) if case == "mixed-progress" else (6, TOOL_MIXED_STALLED)
    assert (code, result.get("tool_stop")) == expected, (result, error)
    assert [call["ok"] for call in result["tool_calls"]] == [False, True] * 2
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3


def test_mixed_stall_report_keeps_earlier_progress_outside_the_causal_rounds(workspace, monkeypatch):
    from wairu.sessions.trace_explain import explain_trace_call
    from wairu.sessions.trace_loops import format_trace_loops, inspect_trace_loops

    (workspace / "repeat-failure").write_text("mixed-after-progress")
    trace = workspace / "recovery.jsonl"
    code, result, error = run_host(workspace, ["--record-turn", "-p", PROMPT, "--trace-file", str(trace)])
    assert code == 6, (result, error)
    with monkeypatch.context() as local:
        local.chdir(workspace)
        local.setenv("HOME", str(workspace))
        report = inspect_trace_loops(path=trace)
        previous = explain_trace_call(trace, "1")
        cause = explain_trace_call(trace, "2")
    stop = report["stop"]
    assert stop["reason"] == "repeated_mixed_tool_round"
    assert [row["step"] for row in stop["rounds"]] == [1, 2]
    [first] = stop["earlier_progress"]["results"]
    assert (first["step"], first["name"]) == (0, "read_file_lines")
    assert stop["earlier_progress"]["count"] == 1
    assert previous["journal"]["state"] == "verified" and previous["journal"]["related_stall_sequences"] == []
    assert cause["journal"]["related_stall_sequences"] == [stop["sequence"]]
    assert f"read_file_lines #{first['at']}" in format_trace_loops(report)
    assert "answer.py" not in json.dumps(report)
    replay = subprocess.run(
        [str(Path(sys.executable).with_name("wairu")), "--config", "fixture.toml", "--resume-turn", result["turn_id"],
         "--allowed-tools", "run_command,patch_file,read_file_lines"],
        cwd=workspace, env={**os.environ, "HOME": str(workspace)}, capture_output=True, text=True, timeout=20,
    )
    assert replay.returncode == 6 and replay.stdout.strip() == result["response"], replay.stderr
    assert f"wairu trace loops --turn {result['turn_id']} --tree" in replay.stderr
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3


def test_changed_failed_arguments_allow_a_repair_in_the_same_turn(workspace):
    (workspace / "repeat-failure").write_text("recover")
    code, result, stderr = run_host(workspace, ["--record-turn", "-p", PROMPT])
    assert code == 0, (result, stderr)
    assert result["response"] == "Found the file." and "tool_stop" not in result
    assert [call["ok"] for call in result["tool_calls"]] == [False, False, True]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4


@pytest.mark.parametrize("changed", [False, True], ids=["same-after-restart", "changed-middle"])
def test_noisy_shell_failures_compare_the_complete_saved_output(workspace, changed):
    (workspace / "repeat-shell-output").write_text("changed" if changed else "same")
    (workspace / "repeat_verify.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "runs = Path('verifier-runs')\n"
        f"marker = 'b' if {changed!r} and runs.exists() else 'a'\n"
        "with runs.open('a') as log:\n"
        "    log.write('ran\\n')\n"
        "sys.stderr.write('fixture start\\n' + 'z' * 30000 + marker + 'z' * 30000 + '\\nfixture end\\n')\n"
        "sys.exit(7)\n"
    )
    if not changed:
        turn = interrupted(workspace, "before-tool-stall")
        assert turn.tool_stall is None and (workspace / "verifier-runs").read_text() == "ran\n" * 2
        signature = turn.failed_tool_round(0)
        assert signature and signature == turn.failed_tool_round(1)
        code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
        turn.load()
    else:
        code, result, stderr = run_host(workspace, ["--record-turn", "-p", PROMPT])
        journal = SessionJournal(workspace / ".local/share/wairu/journal")
        [stream] = journal.streams(str(workspace), "coding")
        turn = CodingReceipts(journal, str(workspace), stream["id"])
        turn.load()
    assert code == (0 if changed else 6), (result, stderr)
    assert result["response"] == ("The verifier still fails." if changed else "Tool loop stopped after two identical failed rounds.")
    assert [call["ok"] for call in result["tool_calls"]] == [False, False]
    outputs = [call["result"]["output_artifacts"]["stderr"] for call in turn.results.values()]
    first, second = outputs
    assert first["artifact_id"] != second["artifact_id"]
    assert (first["sha256"] != second["sha256"]) is changed
    assert first["head"] == second["head"] and first["tail"] == second["tail"]
    assert (workspace / "verifier-runs").read_text() == "ran\n" * 2
    assert (workspace / "requests").read_text().splitlines() == ["request"] * (3 if changed else 2)


@pytest.mark.parametrize("output", ["inline", "retained", "retained-changed", "foreground"])
def test_required_pytest_collection_failure_stops_after_two_attempts_across_restart(workspace, output):
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED
    from wairu.sessions.tool_outcomes import PYTEST_COLLECTION_FAILURE_POLICY, failed_tool_round

    changed = output == "retained-changed"
    (workspace / "repeat-shell-output").write_text("pytest-collection-changed" if changed else "pytest-collection")
    with (workspace / "fixture.toml").open("a") as profile:
        if output == "foreground":
            profile.write("managed_foreground=true\n")
        else:
            profile.write("\n[wairu.protocol]\nsupervise_required_check=false\n")
    (workspace / "repeat_verify.py").write_text(
        "from pathlib import Path\n"
        "runs = Path('verifier-runs')\n"
        "elapsed = '10.0s' if runs.exists() else '9.9s'\n"
        f"if {output != 'inline'!r}:\n"
        f"    marker = 'b' if {changed!r} and runs.exists() else 'a'\n"
        "    print('x' * 48000 + marker + 'y' * 48000)\n"
        "with runs.open('a') as log: log.write('ran\\n')\n"
        "print(\"E   ModuleNotFoundError: No module named 'missing_dependency'\")\n"
        "print('ERROR tests/test_all.py')\n"
        "print('!!!!! Interrupted: 1 error during collection !!!!!')\n"
        "print(f'1 error in {elapsed}')\n"
        "raise SystemExit(2)\n"
    )
    command = shlex.join((sys.executable, "repeat_verify.py"))
    flags = ("--require-check", command, "--reserve-check-round", "--max-tool-rounds", "7")
    turn = interrupted(workspace, "before-tool-stall", launch_options=flags)
    checks = [row["result"]["result"]["stdout"] for row in turn.results.values()]
    assert len(checks) == 2 and "9.9s" in checks[0] and "10.0s" in checks[1]
    if output != "inline":
        executions = [row["result"] for row in turn.results.values()]
        first, second = [execution["output_artifacts"]["stdout"] for execution in executions]
        assert first["sha256"] != second["sha256"]
        assert first["head"] == second["head"]
        assert first["retained_bytes"] == first["observed_bytes"]
        assert second["retained_bytes"] == second["observed_bytes"]
        fingerprints = [execution["result"]["pytest_collection_fingerprints"]["stdout"] for execution in executions]
        assert [item["artifact_sha256"] for item in fingerprints] == [first["sha256"], second["sha256"]]
        assert (fingerprints[0]["sha256"] != fingerprints[1]["sha256"]) is changed
        assert all(("job_id" in execution["result"]) is (output == "foreground") for execution in executions)
        historical = [failed_tool_round(turn.steps[step]["calls"], [execution], policy=PYTEST_COLLECTION_FAILURE_POLICY)
                      for step, execution in enumerate(executions)]
        assert all(historical) and historical[0] != historical[1]
    assert turn.tool_stall is None and bool(turn.tool_stall_evidence(1)) is not changed

    if output == "retained":
        for artifact in (first, second):
            path = turn.output_directory / f"{artifact['artifact_id']}.bin"
            path.rename(path.with_suffix(".unavailable"))
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == (EXIT_REQUIRED_CHECK_FAILED if changed else 6), (result, stderr)
    assert result["required_check"]["status"] == "failed" and result["required_check"]["exit_code"] == 2
    assert result.get("tool_stop") == (None if changed else "repeated_tool_failure")
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    assert (workspace / "verifier-runs").read_text() == "ran\n" * 2
    assert (workspace / "requests").read_text().splitlines() == ["request"] * (3 if changed else 2)


@pytest.mark.parametrize("cut", [None, "response-saved/1"])
def test_repaired_proposal_breaks_the_repeated_failure_sequence(workspace, cut):
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_tool_proposal_validation", False):
        pytest.skip("requires saved native tool proposal validation")
    (workspace / "repeat-failure").write_text("repair-between")
    if cut:
        turn = interrupted(workspace, cut)
        assert list(turn.steps) == [0] and len(turn.results) == 1
        code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
        turn.load()
    else:
        code, result, stderr = run_host(workspace, ["--record-turn", "-p", PROMPT])
        journal = SessionJournal(workspace / ".local/share/wairu/journal")
        turn = CodingReceipts(journal, str(workspace), result["turn_id"])
        turn.load()
    assert code == 0 and result["response"] == "Found the file.", (result, stderr)
    assert turn.steps[1]["tool_rejection"] == {"reason": "malformed", "repair": True}
    assert not turn.tool_stall and "tool_stop" not in result
    assert [call["ok"] for call in result["tool_calls"]] == [False, False, True]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 5
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"] * 3


@pytest.mark.parametrize("inline", [False, True])
def test_owner_can_retry_an_interrupted_tool_correction_without_repeating_the_edit(workspace, inline):
    from llmcore.api import LLMCore
    from wairu.sessions.turn_recovery import format_turn_recovery, read_turn_recovery

    if not getattr(LLMCore, "supports_tool_proposal_validation", False):
        pytest.skip("requires saved native tool proposal validation")
    (workspace / "repair-verifier").touch()
    turn = interrupted(workspace, "repair-verifier-wire")
    assert not turn.steering_enabled and turn.inflight == 3
    expected = {"reason": "rejected", "repair": True}
    if getattr(LLMCore, "supports_tool_proposal_issues", False):
        expected["issue"] = {"code": "argument_schema", "call": 1}
        if getattr(LLMCore, "supports_tool_proposal_schema_fields", False):
            expected["issue"].update(
                tool="run_command", violations=[{"path": ["command"], "rule": "type", "expected": "string"}],
            )
    assert turn.steps[2]["tool_rejection"] == expected
    assert turn.status()["provider_retry_eligible"] is True
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert not (workspace / "checks").exists()

    resume = ["--resume-turn", turn.id]
    code, refused, _ = run_host(workspace, resume)
    assert (code, refused["state"]) == (1, "provider_outcome_unknown")
    turn.load()
    reviewed = turn.tail
    if inline:
        report = read_turn_recovery(turn.journal, turn.workspace, turn.id)
        assert f"wairu --resume-turn {turn.id} --retry-provider-at {reviewed}" in format_turn_recovery(
            report, surface="cli", can_authorize=True,
        )
        code, stale, _ = run_host(workspace, [*resume, "--retry-provider-at", str(reviewed - 1)])
        assert (code, stale["state"]) == (1, "provider_retry_refused")
        turn.load()
        assert turn.tail == reviewed and not turn.provider_retries
        resume += ["--retry-provider-at", str(reviewed)]
    else:
        code, authorization, _ = run_host(workspace, ["turn", "retry-provider", turn.id, "--at", str(reviewed)])
        assert code == 0 and authorization["step"] == 3
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4

    code, settled, stderr = run_host(workspace, resume)
    assert code == 0 and settled["response"] == "Verified the edit.", (settled, stderr)
    original, retried = (workspace / "repair-inputs").read_text().splitlines()
    assert original == retried
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 6
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text() == "file checked\n"
    turn.load()
    assert turn.closed == settled and turn.pending_provider_retry is None
    assert turn.provider_retries[reviewed]["step"] == 3
    if inline:
        assert run_host(workspace, resume)[:2] == (code, settled)
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 6


def test_unrecorded_lite_also_repairs_a_rejected_group(workspace):
    from llmcore.api import LLMCore

    if not getattr(LLMCore, "supports_tool_proposal_validation", False):
        pytest.skip("requires native tool proposal validation")
    (workspace / "proposal-repair").write_text("malformed")
    with (workspace / "fixture.toml").open("a") as config:
        config.write('\n[wairu.protocol]\ntool_loop="coding"\n')
    code, result, stderr = run_host(workspace, ["-p", PROMPT])
    assert code == 0 and result["response"] == "Read the corrected target.", (result, stderr)
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]


@pytest.mark.parametrize("case", ["fixed", "again", "legacy", "last-round"])
def test_recorded_host_rejection_survives_restart_after_settlement(workspace, case):
    (workspace / "host-proposal").write_text(case)
    with (workspace / "fixture.toml").open("a") as config:
        config.write('\n[wairu.protocol]\ntool_role="off"\n')
        if case == "last-round":
            config.write("max_tool_rounds = 1\n")
    turn = interrupted(workspace, "attempt.settled")
    repaired = case in {"fixed", "again"}
    assert turn.steps[0]["tool_rejection"] == {"reason": "host_validation", "repair": repaired}
    assert turn.steps[0]["calls"] == [] and not turn.approvals and not turn.effects
    capture = workspace / "host-rejection.jsonl"
    code, payload, _ = run_host(workspace, ["--resume-turn", turn.id, "--trace-file", str(capture)])
    if case == "fixed":
        assert code == 0 and payload["response"] == "Read the corrected target."
        assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]
    else:
        assert code == 7 and payload["tool_stop"] == "invalid_tool_proposal"
        assert payload["response"].startswith("Tool round rejected:") and "Unverified proposal" not in payload["response"]
        assert not (workspace / "handlers").exists()
    timeline = inspect_timeline([capture], journal=turn.journal, workspace=turn.workspace)
    rejections = [row["tool_rejection"] for row in timeline["events"] if "tool_rejection" in row]
    assert rejections == [{"reason": "host_validation", "repair": repaired}] + (
        [{"reason": "host_validation", "repair": False}] if case == "again" else []
    )
    boundary = "correction scheduled" if repaired else "turn stopped"
    assert f"Host rejected tool proposal · {boundary}" in format_timeline(timeline)
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, payload)
    assert (workspace / "requests").read_text().splitlines() == ["request"] * {"fixed": 3, "again": 2}.get(case, 1)
    assert (workspace / "answer.py").read_text() == "value = 1\n"


def _resume_jsonl_in_subprocess(workspace, turn_id, *options):
    entry = """
from pathlib import Path
from tests.integration.test_coding_recovery import install_coding_provider
from wairu.cli.main import main
install_coding_provider(Path.cwd(), None, None)
main()
"""
    completed = subprocess.run(
        [sys.executable, "-B", "-c", entry, "--config", "fixture.toml", "--resume-turn", turn_id,
         "--output-format", "jsonl", *options],
        cwd=workspace, env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        capture_output=True, timeout=35,
    )
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    return completed


@pytest.mark.parametrize("feedback", ["native", "flat", "historical"])
def test_handler_failure_reaches_feedback_jsonl_and_trace_after_restart(workspace, feedback):
    (workspace / "handler-failure").touch()
    if feedback == "flat":
        with (workspace / "fixture.toml").open("a") as config:
            config.write('\n[wairu.protocol]\ntool_role="off"\n')
    elif feedback == "historical":
        (workspace / "legacy-error-feedback").touch()
    turn = interrupted(workspace, "tool.result")
    key = turn.call_key(0, "failing-read")
    assert turn.results[key]["executed"] is True
    assert turn.results[key]["result"]["error_code"] == "execution_failed"
    assert turn.results[key]["result"]["error"] == "Tool read_file_lines failed while executing."
    capture = workspace / "handler-failure.jsonl"
    completed = _resume_jsonl_in_subprocess(
        workspace, turn.id, "--allowed-tools", "run_command,patch_file,read_file_lines", "--trace-file", str(capture),
    )
    frames = [json.loads(line) for line in completed.stdout.splitlines()]
    [settled] = [frame for frame in frames if frame["type"] == "tool.settled"]
    assert settled["replayed"] is True and settled["executed"] is True and settled["ok"] is False
    assert settled["error_code"] == "execution_failed" and settled["at"] == turn.result_sequences[key]
    terminal = frames[-1]["result"]
    assert terminal["response"] == "The read failed inside the tool."
    assert terminal["tool_calls"] == [{"name": "read_file_lines", "approved": True, "ok": False,
                                       "error_code": "execution_failed"}]
    timeline = inspect_timeline([capture], journal=turn.journal, workspace=turn.workspace)
    [outcome] = [row for row in timeline["events"] if row.get("error_code") == "execution_failed"]
    assert outcome["sequence"] == settled["at"] and outcome["outcome"] == "failed"
    assert b"private fixture implementation detail" not in completed.stdout
    assert "private fixture implementation detail" not in format_timeline(timeline)
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]
    assert (workspace / "requests").read_text().splitlines() == ["request", "request"]


@pytest.mark.parametrize("feedback", ["native", "flat"])
def test_structured_tool_streams_reach_the_model_after_restart(workspace, feedback):
    (workspace / "handler-failure").write_text("structured")
    if feedback == "flat":
        with (workspace / "fixture.toml").open("a") as config:
            config.write('\n[wairu.protocol]\ntool_role="off"\n')
    turn = interrupted(workspace, "tool.result")
    key = turn.call_key(0, "structured-read")
    assert turn.results[key]["result"]["result"]["stdout"] == ["first", "second"]
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0, stderr
    assert result["response"] == "Used the complete structured result."
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]
    assert (workspace / "requests").read_text().splitlines() == ["request", "request"]


def test_jsonl_resumes_an_edit_started_in_legacy_output_mode(workspace):
    (workspace / "reuse-ids").touch()
    turn = interrupted(workspace, "patch_file")
    previous_tail = turn.tail
    initial_effects = turn.effect_sequences.copy()
    assert "headless_mcp" not in turn.opened
    with (workspace / "fixture.toml").open("a") as config:
        config.write(
            '[wairu.mcp.servers.newly_configured]\n'
            f'command = {json.dumps(sys.executable)}\n'
            "args = ['-c', \"from pathlib import Path; Path('mcp-started').touch()\"]\n"
        )
    completed = _resume_jsonl_in_subprocess(workspace, turn.id, "--allowed-tools", "run_command,patch_file")
    frames = [json.loads(line) for line in completed.stdout.splitlines()]
    assert not (workspace / "mcp-started").exists()
    assert all(frame["replayed"] is (frame["at"] <= previous_tail) for frame in frames if "at" in frame)
    assert frames[-1]["result"]["response"] == "Verified the edit."
    assert frames[-1]["replayed"] is False
    turn.load()
    assert [(frame["step"], frame["call_id"], frame["at"]) for frame in frames if frame["type"] == "tool.started"] == [
        (0, "wire/id", initial_effects["0/wire/id"]),
        (1, "wire/id", initial_effects["1/wire/id"]),
        (2, "wire/id", turn.effect_sequences["2/wire/id"]),
    ]
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]


@pytest.mark.parametrize("cut", ["response.repair_requested", "response-saved/4", "structured-repair-wire", "unsolicited"])
def test_structured_answer_repairs_once_across_recorded_recovery(workspace, cut):
    (workspace / "structured-case").write_text(cut)
    schema = workspace / "schema.json"
    schema.write_text(json.dumps({
        "type": "object", "required": ["finding"], "additionalProperties": False,
        "properties": {"finding": {"type": "string"}},
    }))
    flags = ["--record-turn", "-p", PROMPT, "--response-schema", str(schema)]
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    if cut == "unsolicited":
        code, result, stderr = run_host(workspace, flags)
        assert code == 4, (result, stderr)
        identifier = result["turn_id"]
    else:
        run_host(workspace, flags, crash=cut)
        [row] = journal.streams(str(workspace), "coding")
        identifier = row["id"]
    turn = CodingReceipts(journal, str(workspace), identifier)
    turn.load()
    assert turn.opened["response_schema"]["schema"]["required"] == ["finding"]
    assert turn.response_repair == {"step": 4, "reason": "schema_mismatch"}
    if turn.closed is None:
        assert turn.status()["response_validation"]["repair_step"] == 4
    args = ["--resume-turn", identifier]
    schema.write_text('{"const":0}')
    code, rejected, _ = run_host(workspace, [*args, "--response-schema", str(schema)])
    assert code == 1 and rejected["state"] == "contract_changed"
    schema.unlink()
    if cut == "structured-repair-wire":
        code, uncertain, _ = run_host(workspace, args)
        assert code == 1 and uncertain["state"] == "provider_outcome_unknown"
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 5
        turn.load()
        turn.authorize_provider_retry(turn.tail)
    code, result, stderr = run_host(workspace, args)
    assert result["response_validation"]["repair_attempts"] == 1, (result, stderr)
    assert result["response_validation"]["schema_sha256"] == turn.response_schema.digest
    if cut == "unsolicited":
        assert code == 4 and result["response_validation"]["reason"] == "unexpected_tool_call"
        assert result["response"] == "" and "structured_response" not in result
    else:
        assert code == 0 and result["structured_response"] == {"finding": "GOAL_COMPLETE is literal JSON text."}
    assert run_host(workspace, args)[:2] == (code, result)
    turn.load()
    assert turn.status()["response_validation"] == result["response_validation"]
    assert len((workspace / "requests").read_text().splitlines()) == (6 if cut == "structured-repair-wire" else 5)
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "answer.py").read_bytes() == b"value = 2\n"


@pytest.mark.parametrize("denied", [False, True])
def test_recorded_tool_effects_join_their_own_journal_and_export_without_private_links(workspace, monkeypatch, denied):
    (workspace / "reuse-ids").touch()
    trace = workspace / "tool trace.jsonl"
    flags = ["--record-turn", "-p", PROMPT, "--trace-file", str(trace)]
    if denied:
        (workspace / "legacy-approval-catalog").touch()
        (workspace / "deny-patch").touch()
        flags.extend(["--permission-mode", "deny-all"])
    else:
        (workspace / "shell-nonzero").touch()
        with (workspace / "verify.py").open("a") as script:
            script.write("raise SystemExit(7)\n")
    code, response, stderr = run_host(workspace, flags)
    assert code == 0, (response, stderr)
    report = inspect_trace(trace)
    links = report["effect_links"]
    assert report["closed"] and report["missing_events"] == 0
    expected = ["effect.succeeded", "approval.denied"] if denied else ["effect.succeeded"] * 2 + ["effect.failed"]
    assert [link["kind"] for link in links] == expected
    assert [link["call"] for link in links] == list(range(1, len(expected) + 1))
    assert [link["step"] for link in links] == list(range(len(expected)))
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    from wairu.cli.main import app
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory

    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    events = journal.events(str(workspace), "coding", report["turn_id"])
    settled = {row["seq"]: row["body"]["step"] for row in events if row["kind"] == "attempt.settled"}
    timings = [json.loads(line) for line in trace.read_text().splitlines()]
    timings = [row for row in timings if row["kind"] == "model.settlement"]
    assert {row["journal_seq"]: row["step"] for row in timings} == settled
    assert all("journal_commit" in row["windows"] for row in timings)
    attempts = {row["step"]: row["sequence"] for row in read_tool_inventory(
        journal, str(workspace), report["turn_id"],
    )["attempts"]}

    for link in links:
        sequence = str(link["journal_seq"])
        result = CliRunner().invoke(app, ["trace", "effect", str(trace), sequence])
        assert result.exit_code == 0, result.output
        detail = json.loads(result.stdout)
        assert detail["step"] == link["step"]
        assert inspect_trace_command(f'effect "{trace}" {sequence}') == format_effect_link(detail)
        assert not any(secret in result.stdout for secret in ("wire/id", "verify.py", "answer.py", "file checked"))
        selected = CliRunner().invoke(app, ["turn", "tools", report["turn_id"], "--attempt", str(attempts[link["step"]])])
        assert selected.exit_code == 0, selected.output
        execution = json.loads(selected.stdout)["tool_execution"]
        [call] = execution["calls"]
        assert execution["proposal_sequence"] == link["proposal_sequence"]
        assert not any(secret in selected.stdout for secret in ("wire/id", "verify.py", "answer.py", "file checked"))
    if denied:
        assert detail["tool"] == "patch_file" and detail["disposition"] == "Denied before execution"
        assert (workspace / "answer.py").read_text() == "value = 1\n"
        assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"]
        assert call["state"] == "denied" and call["executed"] is False and "effect_start" not in call["receipts"]
    else:
        assert detail["tool"] == "run_command" and detail["disposition"] == "Failed"
        assert detail["exit_code"] == 7 and detail["timed_out"] is False
        assert call["state"] == "failed" and call["executed"] is True and call["exit_code"] == 7
        wrong_step = {**links[-1], "proposal_sequence": links[1]["proposal_sequence"]}
        with pytest.raises(ValueError, match="settled proposal"):
            inspect_effect_link(journal, str(workspace), report["turn_id"], wrong_step)
    assert not any(secret in trace.read_text() for secret in ("wire/id", "verify.py", "answer.py", "file checked"))
    portable_path = workspace / "shareable.jsonl"
    portable = export_shareable_trace(trace, portable_path)
    assert [event["kind"] for event in portable["events"] if event["kind"] in expected] == expected
    withheld = {"journal_seq", "step", "tool", "proposal_sequence", "approval_sequence", "effect_sequence"}
    assert all(event.keys().isdisjoint(withheld) for event in portable["events"])
    with pytest.raises(ValueError, match="linked journal sequence"):
        inspect_trace_command(f'effect "{portable_path}" {links[-1]["journal_seq"]}')


@pytest.mark.parametrize("denied", [False, True])
def test_saved_tool_hooks_are_visible_without_a_trace(workspace, monkeypatch, denied):
    from benchmarks.chess_observations import report_trial
    from wairu.cli.main import app

    for name in ("OPENROUTER_API_KEY_NEW", "FIXTURE_PRIVATE_TOKEN"):
        monkeypatch.setenv(name, "fixture-private-value")
    monkeypatch.setenv("WAIRU_TEST_HOOK_ENV", "visible")
    verify_environment = (
        'test "${OPENROUTER_API_KEY_NEW+x}${FIXTURE_PRIVATE_TOKEN+x}:$WAIRU_TEST_HOOK_ENV" = ":visible" || exit 19; '
    )
    timeout = "0.2" if denied else "2"
    guard = verify_environment + (
        'if [ "$WAIRU_TOOL_NAME" = patch_file ]; then exec sleep 10; fi' if denied else "exit 0"
    )
    observer = verify_environment + "echo observer-private-output; exit 17"
    startup = verify_environment + "touch startup-credentials-filtered"
    with (workspace / "fixture.toml").open("a") as config:
        config.write(
            '\n[providers.router_fixture]\ntype="openrouter"\napi_key_env_var="FIXTURE_PRIVATE_TOKEN"\n'
            f'\n[wairu.hooks]\nrequire_pre_tool=true\ntimeout={timeout}\n'
            f'session_start={json.dumps(["sh", "-c", startup])}\n'
            f'pre_tool={json.dumps(["sh", "-c", guard])}\npost_tool={json.dumps(["sh", "-c", observer])}\n'
        )
    with (workspace / "verify.py").open("a") as script:
        script.write(
            '\nimport os\n'
            'assert not {"OPENROUTER_API_KEY_NEW", "FIXTURE_PRIVATE_TOKEN"} & os.environ.keys()\n'
            'assert os.environ["WAIRU_TEST_HOOK_ENV"] == "visible"\n'
        )
    if denied:
        (workspace / "deny-patch").touch()
    code, completed, stderr = run_host(workspace, ["--record-turn", "-p", PROMPT])
    assert code == 0, (completed, stderr)
    assert (workspace / "startup-credentials-filtered").is_file()
    assert (workspace / "answer.py").read_text() == f"value = {1 if denied else 2}\n"
    assert completed["response"] == ("Edit was denied." if denied else "Verified the edit.")

    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    runner = CliRunner()
    turn_id = completed["turn_id"]
    listed = runner.invoke(app, ["turn", "show", turn_id])
    watched = runner.invoke(app, ["turn", "watch", turn_id, "--once", "--json"])
    assert listed.exit_code == watched.exit_code == 0, (listed.output, watched.output)
    assert "observer-private-output" not in listed.stdout + watched.stdout
    assert "fixture-private-value" not in listed.stdout + watched.stdout
    [patch] = [call for call in json.loads(listed.stdout)["calls"] if call["name"] == "patch_file"]
    guard = patch["hooks"][0]
    assert (guard["phase"], guard["state"], guard["allowed"], guard["exit_code"]) == (
        "pre_tool", "timeout" if denied else "passed", not denied, None if denied else 0,
    )
    assert guard["source_sequence"] < guard["started_sequence"] < guard["settled_sequence"]
    if denied:
        assert patch["hooks"] == [guard]
        assert "patch_file" not in (workspace / "handlers").read_text().splitlines()
    else:
        [_, observed] = patch["hooks"]
        assert (observed["phase"], observed["state"], observed["allowed"], observed["exit_code"]) == (
            "post_tool", "nonzero", True, 17,
        )
        assert guard["settled_sequence"] < observed["source_sequence"] < observed["started_sequence"]
    frames = [frame for line in watched.stdout.splitlines() for frame in json.loads(line).get("events", ())
              if frame.get("call_id") == patch["id"] and frame.get("step") == patch["step"]]
    assert [frame["type"] for frame in frames if frame["type"] in {"tool.hook.started", "tool.hook.settled", "tool.settled"}] == (
        ["tool.hook.started", "tool.hook.settled", "tool.settled"]
        + ([] if denied else ["tool.hook.started", "tool.hook.settled"])
    )
    [result] = [frame for frame in frames if frame["type"] == "tool.settled"]
    assert (result["executed"], result["ok"]) == (not denied, not denied)

    timeline = runner.invoke(app, ["trace", "timeline", "--turn", turn_id])
    assert timeline.exit_code == 0, timeline.output
    trace_view = json.loads(timeline.stdout)
    tree = runner.invoke(app, ["trace", "timeline", "--turn", turn_id, "--tree"])
    assert tree.exit_code == 0, tree.output
    assert trace_view["captures"] == []
    assert ("Pre-tool guard · timeout" if denied else "Post-tool observer · nonzero") in tree.stdout
    entries = {entry["sequence"]: entry for entry in trace_view["events"]}
    for hook in patch["hooks"]:
        source, start, settled = (entries[hook[key]] for key in (
            "source_sequence", "started_sequence", "settled_sequence",
        ))
        assert source["hook_start_sequence"] == start["sequence"]
        assert start["hook"]["settled_sequence"] == settled["sequence"]
        assert settled["hook"]["started_sequence"] == start["sequence"]
        assert (settled["hook"]["state"], settled["hook"]["elapsed_ns"]) == (hook["state"], hook["elapsed_ns"])
        assert source["invocation"] == start["invocation"] == settled["invocation"]
    trial_directory = workspace / "trial-evidence"
    trial_directory.mkdir()
    (trial_directory / "home").symlink_to(workspace, target_is_directory=True)
    trial = report_trial(trial_directory, workspace)
    [activity] = [call for call in trial["tool_calls"] if call["step"] == patch["step"] and call["call_id"] == patch["id"]]
    assert activity["outcome"] == ("skipped" if denied else "succeeded")
    assert activity["hooks"] == patch["hooks"]
    summary = report_trial(trial_directory, workspace, summary=True)
    assert summary["tool_hooks"]["outcomes_by_phase"] == (
        {"pre_tool": {"passed": 1, "timeout": 1}, "post_tool": {"nonzero": 1}} if denied
        else {"pre_tool": {"passed": 3}, "post_tool": {"nonzero": 3}}
    )
    if denied:
        assert summary["tool_hooks"]["slowest_by_phase"]["pre_tool"]["settled_sequence"] == guard["settled_sequence"]
    evidence = timeline.stdout + tree.stdout + json.dumps(trial) + json.dumps(summary)
    assert all(private not in evidence for private in ("observer-private-output", "fixture-private-value"))


def test_shell_spill_read_is_scoped_to_the_settled_turn(workspace, monkeypatch):
    from wairu.cli.main import app

    script = workspace / "verify.py"
    script.write_text(script.read_text() + 'print("x " * 30000 + "tail")\n')
    code, completed, _ = run_host(workspace, ["--record-turn", "-p", PROMPT])
    assert code == 0 and completed["response"] == "Verified the edit."
    turn_id = completed["turn_id"]
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    runner = CliRunner()
    listed = runner.invoke(app, ["turn", "show", turn_id])
    assert listed.exit_code == 0, listed.output
    (record,) = json.loads(listed.stdout)["tool_output"]
    assert record["observed_bytes"] == record["retained_bytes"] == 60018
    assert not {"head", "tail"} & record.keys()
    args = ["turn", "output", turn_id, record["artifact_id"], "--offset", "60013"]
    page = runner.invoke(app, args)
    assert page.exit_code == 0, page.output
    assert b64decode(json.loads(page.stdout)["base64"]) == b"tail\n"

    elsewhere = workspace / "another"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    outside = runner.invoke(app, args)
    assert outside.exit_code != 0 and "Unknown stream" in outside.output
    monkeypatch.chdir(workspace)

    # A file at the right path with the wrong bytes must fail even for a range
    # that did not contain the edit.
    from wairu.sessions.journal import default_journal

    turn = CodingReceipts(default_journal(), str(workspace), turn_id)
    turn.load()
    path = turn.output_directory / f"{record['artifact_id']}.bin"
    with path.open("r+b") as data:
        data.write(b"F")
    modified = runner.invoke(app, args)
    assert modified.exit_code != 0 and "bytes differ" in modified.output


def test_uncommitted_shell_spill_is_inaccessible_after_a_hard_kill(workspace):
    from wairu.sessions.tool_inventory_receipts import read_tool_inventory

    script = workspace / "verify.py"
    script.write_text(script.read_text() + 'print("x " * 30000 + "tail")\n')
    turn = interrupted(workspace, "shell-before-receipt")
    (published,) = turn.output_directory.glob("*.bin")
    assert list(turn.output_records()) == []
    observed = read_tool_inventory(turn.journal, str(workspace), turn.id)
    attempt = next(row["sequence"] for row in observed["attempts"] if row["step"] == 2)
    [call] = read_tool_inventory(turn.journal, str(workspace), turn.id, attempt)["tool_execution"]["calls"]
    assert call["tool"] == "run_command" and call["state"] == "outcome unconfirmed"
    assert "effect_start" in call["receipts"] and "result" not in call["receipts"] and "executed" not in call
    with pytest.raises(ValueError, match="not linked"):
        turn.read_output(published.stem, 0, 20)
    code, outcome, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code and outcome["state"] == "outcome_unknown"
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize("native", [False, True], ids=["prompt", "native"])
def test_interactive_schema_keeps_tool_feedback_and_repairs_after_process_death(tmp_path, monkeypatch, native):
    pytest.importorskip("avui")
    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script
    from wairu.repl.transcript import recorded_turn_rows
    from wairu.sessions.session_history import recorded_transcript_ranges

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    # Stop after the repair is committed, before the replacement model request.
    program = """import os
from wairu.cli.main import app
from wairu.sessions.coding_receipts import CodingReceipts
add = CodingReceipts.add
async def interrupted(self, kind, command, **body):
    result = await add(self, kind, command, **body)
    if kind == 'response.repair_requested':
        os._exit(73)
    return result
CodingReceipts.add = interrupted
app()
"""
    source = tmp_path / "source.txt"
    source.write_text("Verified fixture value\n")
    schema_path = tmp_path / "report schema.json"
    schema = {"type": "object", "required": ["finding"], "additionalProperties": False,
              "properties": {"finding": {"type": "string"}}}
    schema_path.write_text(json.dumps(schema))
    structured = {"finding": "GOAL_COMPLETE is literal JSON text."}
    wire_format = {"type": "json_schema", "json_schema": {
        "name": "wairu_response_repair", "strict": False, "schema": schema,
    }} if native else None

    class StructuredScript(Script):
        def answer(self, body):
            messages = body["messages"]
            history = json.dumps(messages)
            if replacement.TITLE in history and not body.get("tools"):
                return "Structured fixture"
            feedback = [row for row in messages if row["role"] == "tool"]
            if "Record a repeated validation failure" in history:
                assert "response_format" not in body
                return "UNVALIDATED_PRIVATE_CANDIDATE"
            if not feedback:
                assert body.get("tools") and "validates against the following JSON Schema" in history
                assert "response_format" not in body
                return "read-source", "read_file_lines", {"path": source.name, "limit": 1}
            assert "Verified fixture value" in feedback[-1]["content"]
            if body.get("tools"):
                assert "response_format" not in body
                return '{"wrong":"UNVALIDATED_PRIVATE_CANDIDATE"}'
            assert body.get("response_format") == wire_format
            return json.dumps(structured)

    fixture = StructuredScript()
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color")
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        profile = tmp_path / "wairu.toml"
        if native:
            config = profile.read_text().replace('default_provider="deepseek"', 'default_provider="schema-peer"')
            config = config.replace(
                '[providers.deepseek]',
                '[providers.schema-peer]\ntype="vllm"\ntransport="httpx"\nfallback_context_length=65536',
            )
            profile.write_text(config + "interactive_native_response_repair=true\n")
        cli = ["--config", str(profile), "run", "--engine", "lite", "--tui-backend", "avui"]
        original = [sys.executable, "-c", program, *cli, "--record-turns", "--response-schema", str(schema_path)]
        with Peer(original, env, tmp_path, 65, tmp_path / "schema-cut.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Collect a verified finding.\r")
            assert peer.process.wait(timeout=55) == 73
        journal = SessionJournal(Path(env["HOME"]) / ".local/share/wairu/journal")
        [row] = journal.streams(str(tmp_path), "coding")
        turn = CodingReceipts(journal, str(tmp_path), row["id"])
        turn.load()
        assert turn.interactive and turn.response_schema.document == schema
        assert turn.response_repair == {"step": 2, "reason": "schema_mismatch",
                                        **({"response_format": wire_format} if native else {})}
        assert turn.closed is None and len(turn.results) == 1
        schema_path.unlink()
        if native:
            profile.write_text(profile.read_text().replace("interactive_native_response_repair=true",
                                                           "interactive_native_response_repair=false"))
        launcher = Path(sys.executable).with_name("wairu")
        with Peer([str(launcher), *cli, "--resume-turn", turn.id], env, tmp_path, 75,
                  tmp_path / "schema-resume.log") as peer:
            peer.terminal(b"GOAL_COMPLETE is literal JSON text.")
            peer.terminal(b"turn 1")
            schema_path.write_text(json.dumps(schema))
            peer.send(f"/schema {shlex.quote(str(schema_path))}\r".encode())
            peer.terminal(b"for new turns")
            peer.send(b"Record a repeated validation failure.\r")
            peer.terminal(b"The model did not produce a valid structured response")
            peer.terminal(b"turn 2")
            peer.send(b"/schema off\r")
            peer.terminal(b"Response schema off for new turns")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=12) == 0
        turn.load()
        assert turn.closed["structured_response"] == structured and len(turn.results) == 1
        assert turn.closed["response_validation"]["repair_attempts"] == 1
        newest = journal.streams(str(tmp_path), "coding")[0]
        failed = CodingReceipts(journal, str(tmp_path), newest["id"])
        failed.load()
        assert failed.closed["response_validation"]["status"] == "invalid_response"
        assert failed.closed["response_validation"]["repair_attempts"] == 1
        assert "response_format" not in failed.response_repair
        ranges = recorded_transcript_ranges(
            journal, str(tmp_path), failed.opened["parent_session"], failed.opened["llmcore_session_id"],
        )
        failed_range = next(row for row in ranges if row["turn_id"] == failed.id)
        assert "valid structured response" in list(recorded_turn_rows(failed_range))[-1]["content"]
        assert b"UNVALIDATED_PRIVATE_CANDIDATE" not in (tmp_path / "schema-resume.log").read_bytes()
        assert not fixture.failures


@pytest.mark.parametrize("tail_lines", [0, 1], ids=["default-preview", "native-tail"])
def test_installed_next_delivers_the_verifier_tail_in_first_feedback(tmp_path, monkeypatch, capsys, tail_lines):
    pytest.importorskip("avui")
    from benchmarks import replacement
    from tests.integration.test_repl_route_picker import Script

    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from replacement_interactive import Peer

    verifier = tmp_path / "noisy_verifier.py"
    verifier.write_text(
        'import sys\n'
        'sys.stderr.write("Fixture verifier started\\n" + "progress\\n" * 6 + "Only in saved verifier log\\n"\n'
        '                 + "progress\\n" * 10000 + "assertion at item 27\\n")\n'
        'raise SystemExit(7)\n'
    )

    class NoisyVerifier(Script):
        def answer(self, body):
            feedback = [row["content"] for row in body["messages"] if row["role"] == "tool"]
            if not feedback:
                tool = next(row["function"] for row in body["tools"] if row["function"]["name"] == "run_command")
                field = tool["parameters"]["properties"]["output_tail_lines"]
                assert field["minimum"] == 0 and field["maximum"] == 2000
                options = {"output_tail_lines": tail_lines} if tail_lines else {}
                return "verifier", "run_command", {"command": shlex.join([sys.executable, str(verifier)]), **options}
            [content] = feedback
            assert "Exit code: 7" in content
            assert ("Fixture verifier started" in content) is (tail_lines == 0)
            if tail_lines:
                assert "progress\n" not in content
            assert "assertion at item 27" in content and "chars omitted" in content
            assert "Only in saved verifier log" not in content
            assert "Use read_tool_output with artifact" in content and len(content) < 1000
            return "Verifier found an assertion at item 27."

    fixture = NoisyVerifier()
    with replacement.serve(fixture) as base:
        env, _ = replacement.configure("wairu", tmp_path, base)
        env.update(TERM="xterm-256color")
        profile = tmp_path / "wairu.toml"
        with profile.open("a") as config:
            config.write("\n[wairu.plugins.shell]\nmax_output=256\n")
        command = [str(entry), "--config", str(profile), "--provider", "deepseek", "--model", replacement.MODEL]
        with Peer(command, env, tmp_path, 65, tmp_path / "verifier.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"Run the fixture verifier and report the failure.\r")
            peer.terminal(b"/allow 1")
            peer.send(b"/tools checks\r")
            peer.terminal(b"awaiting approval")
            peer.send(b"/allow 1\r")
            peer.terminal(b"exit 7")
            peer.terminal(b"Verifier found an assertion at item 27.")
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        [turn] = journal.streams(str(tmp_path), "coding")
        with Peer([str(entry), "--config", str(profile), "--continue"], env, tmp_path, 65,
                  tmp_path / "reopened-verifier.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(b"/tools checks\r")
            peer.terminal(b"exit 7")
            peer.send(f"/tools checks {turn['id']} 1\r".encode())
            peer.terminal(b"Result receipt")
            peer.terminal(b"assertion at item 27")
            peer.terminal(b"Open retained output")
            peer.send(f"/tools checks pick {turn['id']}\r".encode())
            peer.terminal(b"Choose a check to inspect its result")
            peer.send(b"\r")
            peer.terminal(b"Open verified stdout or stderr")
            peer.send(b"\r")
            peer.terminal(b"Retained artifacts")
            peer.terminal(b"stderr")
            peer.send(b"\r")
            peer.terminal(b"verified bytes [0, 4096)")
            peer.terminal(b"Only in saved verifier log")
            peer.send(b"\x1b")
            peer.terminal(b"Open verified stdout or stderr")
            peer.send(b"\x1b")
            peer.terminal(b"Choose a check to inspect its result")
            peer.send(b"\x1b")
            peer.terminal(b"Enter sends")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0

        from types import SimpleNamespace

        from wairu.repl.commands import REPLCommandHandler
        from wairu.sessions.turn_checks import shell_check_output_catalog, shell_check_snapshot

        monkeypatch.setenv("HOME", env["HOME"])
        monkeypatch.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
        monkeypatch.chdir(tmp_path)
        reader = CodingReceipts(journal, str(tmp_path), turn["id"], parent=turn["parent"])
        reader.load()
        [output] = reader.output_records()
        artifact = output["artifact_id"]
        snapshot = shell_check_snapshot(turn["parent"], turn["id"])
        [check] = snapshot["checks"]
        catalog = shell_check_output_catalog(snapshot, check["output"])
        assert [row["artifact_id"] for row in catalog["artifacts"]] == [artifact]
        with pytest.raises(ValueError, match="outside this recorded conversation"):
            shell_check_snapshot("unrelated", turn["id"])
        handler = REPLCommandHandler(SimpleNamespace(session_id=turn["parent"]))
        assert asyncio.run(handler.handle(f"/tools output {turn['id']} {artifact}"))
        rendered = capsys.readouterr().out
        assert "Only in saved verifier log" in rendered
        assert f"/tools output {turn['id']} {artifact} 4096" in rendered
        unrelated = REPLCommandHandler(SimpleNamespace(session_id="unrelated"))
        assert asyncio.run(unrelated.handle(f"/tools output {turn['id']} {artifact}"))
        denied = capsys.readouterr().out
        assert "outside this recorded conversation" in denied and "Only in saved verifier log" not in denied
    assert len(fixture.requests) == 2 and not fixture.failures


def test_pending_shell_call_from_an_older_recording_keeps_its_inline_prefix(workspace):
    profile = workspace / "historic-shell-excerpt"
    profile.touch()
    with (workspace / "fixture.toml").open("a") as config:
        config.write("max_output=128\n")
    with (workspace / "verify.py").open("a") as script:
        script.write('print("progress " * 100 + "historical tail")\n')

    turn = interrupted(workspace, "response-saved/2")
    assert "shell_output_excerpt" not in turn.opened and not (workspace / "checks").exists()
    profile.unlink()

    code, response, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and response["response"] == "Verified the edit."
    turn.load()
    result = turn.results[turn.call_key(2, "run_command")]["result"]
    assert "(truncated at 128 chars)" in result["result"]["stdout"]
    assert "historical tail" not in result["result"]["stdout"]
    artifact = result["output_artifacts"]["stdout"]["artifact_id"]
    assert turn.read_output(artifact, 0, 4096)[1].endswith(b"historical tail\n")
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize("case", ["passed", "failed", "missing"])
def test_required_shell_check_controls_the_headless_exit(workspace, case):
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED

    command = f"{shlex.quote(sys.executable)} verify.py"
    if case == "failed":
        (workspace / "shell-nonzero").touch()
        script = workspace / "verify.py"
        script.write_text(script.read_text() + "\nraise SystemExit(7)\n")
    if case == "missing":
        command += " --exact"
    flags = ["--require-check", command]
    if case == "passed":
        turn = interrupted(workspace, "check-result", launch_options=flags)
        check = turn.status()["required_check"]
        assert check["status"] == "passed" and check["exit_code"] == 0
        resume = ["--resume-turn", turn.id]
        wrong_code, wrong, _ = run_host(workspace, [*resume, "--require-check", "different"])
        assert wrong_code == 1 and wrong["state"] == "contract_changed"
        code, result, stderr = run_host(workspace, resume)
    else:
        code, result, stderr = run_host(workspace, [*flags, "-p", PROMPT])
        resume = ["--resume-turn", result["turn_id"]]
    assert code == (0 if case == "passed" else EXIT_REQUIRED_CHECK_FAILED), (result, stderr)
    assert result["required_check"]["status"] == case
    assert result["required_check"].get("exit_code") == {"passed": 0, "failed": 7}.get(case)
    assert "verify.py" not in json.dumps(result["required_check"])
    assert (workspace / "checks").read_text() == "file checked\n"
    replay_code, replay, _ = run_host(workspace, resume)
    assert (replay_code, replay) == (code, result)
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize("followup", ["read", "edit", "legacy", "text", "text-failed", "text-substitute", "text-prior"])
def test_required_shell_check_distinguishes_later_reads_and_edits(workspace, followup):
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED

    (workspace / "after-check").write_text(followup)
    if followup == "legacy":
        (workspace / "legacy-check-profile").touch()
    if followup == "text-prior":
        (workspace / "legacy-check-read-evidence").touch()
    if followup == "text-failed":
        with (workspace / "verify.py").open("a") as verifier:
            verifier.write("raise SystemExit(7)\n")
    verifier = f"{shlex.quote(sys.executable)} verify.py"
    flags = ["--require-check", verifier]
    if followup == "text-failed":
        flags.extend(["--reserve-check-round", "--max-tool-rounds", "5"])
    if followup in ("text", "text-failed"):
        turn = interrupted(workspace, "check-text-read", launch_options=flags)
        assert list(turn.results.values())[-1]["result"]["local_text_read"] is True
        verdict = turn.status()["required_check"]
        assert verdict["status"] == ("failed" if followup == "text-failed" else "passed")
        code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
        assert result["required_check"]["result_sequence"] == verdict["result_sequence"]
        turn.load()
        assert turn.check_reminder_step is None
    else:
        code, result, stderr = run_host(workspace, [*flags, "-p", PROMPT])
    expected = {"read": "passed", "text": "passed", "text-failed": "failed"}.get(followup, "superseded")
    assert code == (0 if expected == "passed" else EXIT_REQUIRED_CHECK_FAILED), (result, stderr)
    assert result["required_check"]["status"] == expected
    assert (workspace / "answer.py").read_text() == f"value = {3 if followup == 'edit' else 2}\n"
    (workspace / "legacy-check-profile").unlink(missing_ok=True)
    (workspace / "legacy-check-read-evidence").unlink(missing_ok=True)
    assert run_host(workspace, ["--resume-turn", result["turn_id"]])[:2] == (code, result)
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize("case", ["resume", "wrong", "wrong-tail"])
def test_required_check_reminds_once_with_the_exact_verifier(workspace, case):
    (workspace / "check-reminder").write_text(case)
    verifier = f"{shlex.quote(sys.executable)} verify.py"
    flags = ["--require-check", verifier]
    if case == "wrong-tail":
        flags.extend(["--check-tail-lines", "1"])
    if case == "resume":
        turn = interrupted(workspace, "check-reminder", launch_options=flags)
        assert turn.check_reminder_step == 3 and not (workspace / "checks").exists()
        code, result, diagnostics = run_host(workspace, ["--resume-turn", turn.id])
        assert code == 0 and result["required_check"]["status"] == "passed", (result, diagnostics)
        turn.load()
        assert len(turn.steps) == 5 and (workspace / "checks").read_text() == "file checked\n"
    else:
        code, result, diagnostics = run_host(workspace, [*flags, "-p", PROMPT])
        assert code != 0 and result["required_check"]["status"] == "missing", (result, diagnostics)
        assert not (workspace / "checks").exists()
        if case == "wrong-tail":
            assert result["required_check"]["output_tail_lines"] == 1


@pytest.mark.parametrize("cut", ["check-reminder", "check-result"])
@pytest.mark.parametrize("tail", [False, True], ids=["command-only", "tail-preview"])
def test_reserved_headless_tool_round_recovers_the_verifier_once(workspace, cut, tail):
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED

    (workspace / "check-reminder").write_text("resume")
    command = f"{shlex.quote(sys.executable)} verify.py"
    options = ["--require-check", command, "--reserve-check-round", "--max-tool-rounds", "3"]
    if tail:
        options.extend(["--check-tail-lines", "1"])
        (workspace / "check-tail-lines").touch()
        (workspace / "shell-nonzero").touch()
        script = workspace / "verify.py"
        script.write_text('print("earlier verification output")\n' + script.read_text() + "\nraise SystemExit(7)\n")
    turn = interrupted(workspace, cut, launch_options=options)
    assert (turn.ordinary_tool_round_limit, turn.tool_round_limit, turn.check_reminder_step) == (2, 3, 2)
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "checks").exists() is (cut == "check-result")
    resume = ["--resume-turn", turn.id]
    code, result, diagnostics = run_host(workspace, resume)
    expected = (EXIT_REQUIRED_CHECK_FAILED, "Verifier exited with code 7.") if tail else (0, "Verified the edit.")
    assert (code, result["response"]) == expected, (result, diagnostics)
    assert result["tool_round_limit_reached"] == 3
    turn.load()
    check = result["required_check"]
    assert turn.status()["required_check"] == check
    assert (check["step"], check["ordinary_round_limit"]) == (2, 2)
    assert (check["status"], check["exit_code"]) == (("failed", 7) if tail else ("passed", 0))
    assert check.get("output_tail_lines") == (1 if tail else None)
    [call] = turn.steps[2]["calls"]
    assert call["arguments"] == {"command": command, **({"output_tail_lines": 1} if tail else {})}
    assert check["result_sequence"] == turn.result_sequences[turn.call_key(2, call["id"])]
    assert not turn.steps[3]["calls"]
    assert run_host(workspace, resume)[:2] == (code, result)
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize(("case", "cut"), [
    ("passed", "check-reminder"), ("failed", "check-result"), ("wrong", None),
    ("structured", None), ("current", None), ("legacy", None),
])
def test_terminal_tool_rejection_uses_only_the_reserved_check(workspace, case, cut):
    from llmcore import LLMCore

    if not getattr(LLMCore, "supports_tool_proposal_validation", False):
        pytest.skip("requires saved tool rejection feedback")
    (workspace / "check-after-rejection").write_text(case)
    # Exercise the terminal rejection contract with the optional late correction disabled.
    profile = workspace / "fixture.toml"
    profile.write_text(profile.read_text() + "\n[wairu.protocol]\nretry_argument_at_boundary = false\n")
    command = f"{shlex.quote(sys.executable)} verify.py"
    rounds = 3 if case == "failed" else 6
    options = ["--require-check", command, "--reserve-check-round", "--max-tool-rounds", str(rounds)]
    if case == "failed":
        with (workspace / "verify.py").open("a") as script:
            script.write("raise SystemExit(6)\n")
    if case == "legacy":
        (workspace / "legacy-check-read-evidence").touch()
    if case == "structured":
        schema = workspace / "schema.json"
        schema.write_text(json.dumps({
            "type": "object", "properties": {"finding": {"type": "string"}}, "required": ["finding"],
        }))
        options.extend(["--response-schema", str(schema)])

    check_step = 2 if case == "failed" else 3
    if cut:
        turn = interrupted(workspace, cut, launch_options=options)
        assert turn.check_reminder_step == check_step
        assert turn.steps[check_step - 1]["tool_rejection"]["repair"] is False
        assert (workspace / "checks").exists() is (cut == "check-result")
        code, result, error = run_host(workspace, ["--resume-turn", turn.id])
    else:
        code, result, error = run_host(workspace, [*options, "-p", PROMPT])
        turn = CodingReceipts(SessionJournal(workspace / ".local/share/wairu/journal"), str(workspace), result["turn_id"])
    turn.load()

    assert code == (4 if case == "structured" else 7) and result["tool_stop"] == "invalid_tool_proposal", (result, error)
    if case == "structured":
        assert result["response_validation"]["reason"] == "tool_proposal_rejected"
    if case in {"current", "legacy"}:
        assert turn.check_reminder_step is None
    else:
        assert turn.check_reminder_step == check_step
    expected = {"failed": "failed", "legacy": "missing", "wrong": "missing"}.get(case, "passed")
    assert result["required_check"]["status"] == expected
    assert result["required_check"] == turn.status()["required_check"]
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    handlers = (workspace / "handlers").read_text().splitlines()
    assert handlers == (["patch_file"] if expected == "missing" else ["patch_file", "run_command"])
    if expected != "missing":
        assert result["required_check"]["step"] == (1 if case == "current" else check_step)
        assert (workspace / "checks").read_text() == "file checked\n"
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    assert (workspace / "handlers").read_text().splitlines() == handlers


@pytest.mark.parametrize("defer", [True, False])
def test_terminal_rejection_defers_verifier_until_required_edits_settle(workspace, defer):
    from llmcore import LLMCore

    if not getattr(LLMCore, "supports_tool_proposal_validation", False):
        pytest.skip("requires saved tool rejection feedback")
    (workspace / "check-after-rejection").write_text("passed")
    (workspace / "other.py").write_text("other = 1\n")
    profile = workspace / "fixture.toml"
    base = profile.read_text() + "\n[wairu.protocol]\nretry_argument_at_boundary = false\n"
    profile.write_text(base + f"defer_rejection_check_until_edits = {str(defer).lower()}\n")
    options = ["--require-edit", "answer.py", "--require-edit", "other.py", "--require-check",
               shlex.join([sys.executable, "verify.py"]), "--max-tool-rounds", "6"]
    turn = interrupted(workspace, "response-saved/2", launch_options=options)
    assert turn.opened.get("defer_rejection_check_until_edits", False) is defer
    assert not (workspace / "checks").exists()
    profile.write_text(base + f"defer_rejection_check_until_edits = {str(not defer).lower()}\n")
    resume = ["--resume-turn", turn.id]
    code, result, diagnostics = run_host(workspace, resume)
    assert code != 0 and result["tool_stop"] == "invalid_tool_proposal", (result, diagnostics)
    assert result["required_edits"]["missing"] == ["other.py"]
    assert result["required_check"]["status"] == ("missing" if defer else "passed")
    turn.load()
    assert turn.check_reminder_step == (None if defer else 3)
    assert (workspace / "checks").exists() is not defer
    assert run_host(workspace, resume)[:2] == (code, result)


@pytest.mark.parametrize("reserve, opt_out", [(False, False), (True, False), (False, True)])
def test_resume_after_verified_required_edit(workspace, reserve, opt_out):
    config = workspace / "fixture.toml"
    base = config.read_text()
    if opt_out:
        config.write_text(base + "\n[wairu.protocol]\nfinish_after_check=false\n")
        (workspace / "after-check").write_text("read")
    else:
        (workspace / "finish-after-check").write_text("passed")
    flags = [
        "--require-edit", "answer.py", "--require-check", shlex.join([sys.executable, "verify.py"]),
        "--max-tool-rounds", "8",
    ]
    if reserve:
        flags.append("--reserve-check-round")
    turn = interrupted(workspace, "check-result", launch_options=flags)
    assert turn.check_finish is None
    passed = turn.status()["required_check"]
    assert passed["status"] == "passed"
    # Change the live preference between the saved exit and the next request.
    config.write_text(base + f"\n[wairu.protocol]\nfinish_after_check={str(opt_out).lower()}\n")
    resume = ["--resume-turn", turn.id]
    code, result, stderr = run_host(workspace, resume)
    assert code == 0, (result, stderr)
    turn.load()
    assert result["required_check"]["result_sequence"] == passed["result_sequence"]
    assert result["required_edits"]["status"] == "passed"
    if opt_out:
        assert turn.check_finish is None
        assert turn.steps[3]["calls"][0]["name"] == "read_file_lines"
    else:
        assert turn.check_finish["result_sequence"] == passed["result_sequence"]
        assert turn.check_finish["step"] == 3 and len(turn.steps) == 4
        assert result["response"] == "Verified the edit."
    assert run_host(workspace, resume)[:2] == (code, result)
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize("case", ["passed", "resume", "redraft", "failed", "inconsistent", "legacy-conflict"])
def test_finish_after_check_preserves_the_current_verifier_result(workspace, case):
    from benchmarks.chess_observations import report_trial

    (workspace / "finish-after-check").write_text(case)
    config = workspace / "fixture.toml"
    base = config.read_text()
    config.write_text(base + '\n[wairu.protocol]\nfinish_after_check = true\n')
    if case == "failed":
        (workspace / "shell-nonzero").touch()
        with (workspace / "verify.py").open("a") as script:
            script.write("raise SystemExit(7)\n")
    if case in {"inconsistent", "legacy-conflict"}:
        (workspace / "check_case.py").write_text("def test_nonzero():\n    assert False\n")
        with (workspace / "verify.py").open("a") as script:
            script.write(
                'import subprocess, sys\n'
                'sys.stdout.flush()\n'
                'subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "check_case.py"])\n'
            )
    if case == "legacy-conflict":
        (workspace / "legacy-check-evidence").touch()
    command = f"{shlex.quote(sys.executable)} verify.py"
    flags = ["--require-check", command, "--reserve-check-round", "--max-tool-rounds", "8"]
    if case == "resume":
        turn = interrupted(workspace, "check-finish", launch_options=flags)
        assert turn.check_finish["step"] == 3 and len(turn.steps) == 3
        assert (workspace / "checks").read_text() == "file checked\n"
        config.write_text(base)
        flags = ["--resume-turn", turn.id]
    else:
        flags = [*flags, "-p", PROMPT]
    code, result, stderr = run_host(workspace, flags)
    expected = case if case in {"failed", "inconsistent"} else "passed"
    assert code == (0 if expected == "passed" else 9), (result, stderr)
    assert result["required_check"]["status"] == expected
    assert "tool_round_limit_reached" not in result
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    turn = CodingReceipts(journal, str(workspace), result["turn_id"])
    turn.load()
    assert [entry["calls"][0]["name"] if entry["calls"] else "answer" for entry in turn.steps.values()] == (
        ["read_file_lines", "patch_file", "run_command", "answer"] + (["answer"] if case == "redraft" else [])
    )
    assert (workspace / "checks").read_text() == "file checked\n"
    assert not (workspace / "unexpected").exists()
    if expected != "passed":
        assert turn.check_finish is None
        if case == "inconsistent":
            assert result["required_check"]["exit_code"] == 0
            assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
            assert (workspace / "checks").read_text() == "file checked\n"
        return
    assert result["response"] == "Verified the edit."
    assert turn.check_finish["result_sequence"] == result["required_check"]["result_sequence"]
    trial = workspace / "trial-evidence"
    trial.mkdir()
    (trial / "home").symlink_to(workspace, target_is_directory=True)
    summary = report_trial(trial, workspace, summary=True)
    assert summary["check_finish"] == turn.check_finish
    [boundary] = summary["verification_steps"]
    assert boundary["kind"] == "check.finish" and boundary["calls"] == []
    assert boundary["result_sequence"] < boundary["sequence"] < boundary["request_sequences"][0]
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize("cut", [False, True], ids=["continuous", "restart-after-failed-check"])
def test_early_completion_check_allows_repair_and_final_check(workspace, cut):
    (workspace / "verify-before-completion").touch()
    profile = workspace / "fixture.toml"
    with profile.open("a") as config:
        config.write("\n[wairu.protocol]\nfinish_after_check=true\n")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'with Path("checks").open("a") as output: output.write("called\\n")\n'
        'raise SystemExit(0 if Path("answer.py").read_text() == "value = 2\\n" else 7)\n'
    )
    command = shlex.join((sys.executable, "verify.py"))
    flags = ["--require-check", command, "--reserve-check-round", "--max-tool-rounds", "7"]
    if cut:
        turn = interrupted(workspace, "check-result", launch_options=flags)
        assert turn.status()["required_check"]["status"] == "failed"
        assert (workspace / "checks").read_text() == "called\n"
        code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    else:
        code, result, stderr = run_host(workspace, [*flags, "-p", PROMPT])
        journal = SessionJournal(workspace / ".local/share/wairu/journal")
        turn = CodingReceipts(journal, str(workspace), result["turn_id"])
    assert code == 0 and result["response"] == "Verified the repair.", (result, stderr)
    turn.load()
    assert turn.before_completion == 1 and turn.check_reminder_step == 4
    assert result["required_check"]["status"] == "passed"
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    assert (workspace / "checks").read_text() == "called\ncalled\n"


@pytest.mark.parametrize("case", ["current", "warning-only", "legacy"])
def test_ordinary_shell_test_feedback_survives_resume(workspace, case):
    (workspace / "shell-test-feedback").write_text(case)
    (workspace / "check_case.py").write_text(
        "from pathlib import Path\ndef test_illegal_chess_move():\n"
        "    with Path('checks').open('a') as record:\n        record.write('file checked\\n')\n"
        "    assert 200 == 409\n"
    )
    turn = interrupted(workspace, "check-result")
    key = turn.call_key(2, "run_command")
    result = turn.results[key]["result"]["result"]
    assert result["returncode"] == 0 and "1 failed" in result["stdout"]
    assert result.get("test_summary_conflicts") == (None if case == "legacy" else ["pytest"])
    if case == "current":
        assert result["test_retry_arguments"]["output_tail_lines"] == 20
    else:
        assert "test_retry_arguments" not in result
    assert turn.status().get("required_check") is None

    code, response, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0, (response, stderr)
    turn.load()
    assert turn.results[key]["result"]["result"] == result
    expected = "The pipeline returned zero." if case == "legacy" else "The direct test run failed."
    assert response["response"] == expected
    if case != "legacy":
        retried = turn.results[turn.call_key(3, "direct-check")]["result"]["result"]
        assert retried["returncode"] == 1 and "test_summary_conflicts" not in retried
    assert (workspace / "checks").read_text().splitlines() == ["file checked"] * (1 if case == "legacy" else 2)


@pytest.mark.parametrize(("runner", "preview"), [
    ("ctest", "full"), ("node_tap", "full"), ("legacy-ctest", "full"),
    ("ctest", "direct"), ("ctest", "supervised"), ("node_tap", "supervised"),
    ("cargo", "direct"), ("go_test", "supervised"),
    ("go_json", "direct"), ("go_json", "supervised"), ("go_json", "full"),
    ("vitest", "direct"), ("vitest", "supervised"), ("unittest", "direct"), ("unittest", "supervised"),
])
def test_required_check_keeps_native_test_failures_after_process_loss(workspace, runner, preview):
    from benchmarks.chess_observations import report_trial
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED

    legacy = runner == "legacy-ctest"
    runner = runner.removeprefix("legacy-")
    terminal_output = None
    if runner == "ctest":
        executable = shutil.which("ctest", path=os.defpath) or shutil.which("ctest")
        if not executable:
            pytest.skip("CTest is unavailable")
        (workspace / "CTestTestfile.cmake").write_text(
            f'add_test(chess_move "{sys.executable}" "-c" "raise SystemExit(1)")\n'
        )
        argv = [executable, "--output-on-failure"]
        failing_exit = 8
    elif runner == "node_tap":
        executable = shutil.which("node")
        if not executable or int(subprocess.check_output([executable, "--version"], text=True).split(".")[0][1:]) < 18:
            pytest.skip("Node with the TAP test reporter is unavailable")
        (workspace / "chess.test.cjs").write_text(
            "const {test} = require('node:test');\n"
            "test('illegal move', () => require('node:assert/strict').equal(200, 409));\n"
        )
        argv = [executable, "--test", "--test-reporter=tap", "chess.test.cjs"]
        failing_exit = 1
    elif runner == "cargo":
        terminal_output = (
            "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; "
            "0 filtered out; finished in 0.00s\nerror: test failed, to rerun pass `--lib`"
        )
    elif runner == "vitest":
        terminal_output = (
            " Test Files  1 failed (1)\n      Tests  1 failed (1)\n"
            "   Start at  14:00:02\n   Duration  128ms (tests 40%, worker 60%)"
        )
    elif runner == "unittest":
        (workspace / "unittest_fixture.py").write_text(
            "import unittest\n"
            "class QuoteTests(unittest.TestCase):\n"
            "    def test_calculate_quote(self):\n"
            "        self.assertEqual(3 * 7, 22)\n"
        )
        argv = [sys.executable, "-B", "-m", "unittest", "unittest_fixture"]
        failing_exit = 1
    elif runner == "go_json":
        terminal_output = (
            '{"Action":"fail","Package":"example.org/fixture/broken","Elapsed":0.004}\n'
            '{"Action":"pass","Package":"example.org/fixture/valid","Elapsed":0.004}'
        )
    else:
        terminal_output = "FAIL\texample.org/fixture\t0.004s\nFAIL"
    with (workspace / "verify.py").open("a") as script:
        if terminal_output is None:
            script.write(f"import subprocess, sys\nsys.stdout.flush()\nassert subprocess.run({argv!r}).returncode == {failing_exit}\n")
        else:
            script.write(f"print({terminal_output!r})\n")
    with (workspace / "fixture.toml").open("a") as profile:
        if preview == "supervised":
            profile.write("managed_foreground=true\n")
        profile.write("\n[wairu.protocol]\nfinish_after_check = true\n")
        if preview == "direct":
            profile.write("supervise_required_check=false\n")
    clipped = preview != "full"
    label = "go_test" if runner == "go_json" else runner
    channel = "stderr" if runner == "unittest" else "stdout"
    finish = "legacy-conflict" if legacy else f"{runner}-inconsistent"
    (workspace / "finish-after-check").write_text(finish + ("-clipped" if clipped else ""))
    if legacy:
        (workspace / "legacy-test-summaries").touch()
    command = f"{shlex.quote(sys.executable)} verify.py"
    flags = ["--require-check", command, "--reserve-check-round", "--max-tool-rounds", "8"]
    if clipped:
        flags.extend(["--check-tail-lines", "1"])
    turn = interrupted(workspace, "check-result", launch_options=flags)
    check = turn.status()["required_check"]
    assert check["exit_code"] == 0
    assert check["status"] == ("passed" if legacy else "inconsistent")
    assert check.get("test_summary_conflicts") == (None if legacy else [label])
    if clipped:
        assert check["output_tail_lines"] == 1
        saved = next(row["result"] for row in turn.results.values() if row["result"]["tool_name"] == "run_command")
        payload = saved["result"]
        assert ("job_id" in payload) == (preview == "supervised")
        assert payload["captured_test_counts"][label][channel]["failed"] == 1
        assert not any(text in payload["stdout"] for text in (
            "tests failed out of", "# fail ", "test result:", "0.004s", "Tests  1 failed", "Ran 1 test", '"Action":"fail"',
        ))
        for record in saved["output_artifacts"].values():
            (turn.output_directory / f"{record['artifact_id']}.bin").unlink()
    (workspace / "legacy-test-summaries").unlink(missing_ok=True)

    resume = ["--resume-turn", turn.id]
    code, response, stderr = run_host(workspace, resume)
    assert code == (0 if legacy else EXIT_REQUIRED_CHECK_FAILED), (response, stderr)
    assert response["required_check"] == check
    turn.load()
    assert bool(turn.check_finish) == legacy
    assert run_host(workspace, resume)[:2] == (code, response)
    assert (workspace / "checks").read_text() == "file checked\n"

    trial = workspace / "trial-evidence"
    trial.mkdir()
    (trial / "home").symlink_to(workspace, target_is_directory=True)
    summary = report_trial(trial, workspace, summary=True)
    [observed] = summary["test_output"]
    assert observed["result_sequence"] == check["result_sequence"] and observed["exit_code"] == 0
    assert observed[label]["shell_exit_conflict"]
    assert observed[label]["streams"][channel]["failed"] == 1


@pytest.mark.parametrize("supervised", [False, True], ids=["direct", "supervised"])
def test_required_check_recovers_a_shell_pipeline_with_an_unconfirmed_runner_exit(workspace, supervised):
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED

    runner = workspace / "go"
    runner.write_text(
        "#!/bin/sh\n"
        f"{shlex.quote(sys.executable)} verify.py || exit $?\n"
        "printf '%s\\n' '{\"Action\":\"fail\",\"Package\":\"fixture/broken\"}' "
        "'{\"Action\":\"pass\",\"Package\":\"fixture/valid\"}'\n"
        "exit 1\n"
    )
    runner.chmod(0o755)
    profile = workspace / "fixture.toml"
    with profile.open("a") as config:
        if supervised:
            config.write("managed_foreground=true\n")
        config.write("\n[wairu.protocol]\nfinish_after_check=true\n")
        if not supervised:
            config.write("supervise_required_check=false\n")
    (workspace / "finish-after-check").write_text("go-pipeline")
    command = f"{shlex.quote(str(runner))} test -json ./... | tee test.log | tail -n 1"
    turn = interrupted(workspace, "check-result", launch_options=["--require-check", command, "--max-tool-rounds", "8"])
    check = turn.status()["required_check"]
    assert check["status"] == "unconfirmed" and check["exit_code"] == 0 and check["test_pipeline_runner"] == "go_test"
    saved = next(row["result"]["result"] for row in turn.results.values() if row["result"]["tool_name"] == "run_command")
    assert ("job_id" in saved) is supervised
    assert '"Action":"pass"' in saved["stdout"] and '"Action":"fail"' not in saved["stdout"]
    assert "test_retry_arguments" not in saved and '"Action":"fail"' in (workspace / "test.log").read_text()
    resume = ["--resume-turn", turn.id]
    code, result, stderr = run_host(workspace, resume)
    assert code == EXIT_REQUIRED_CHECK_FAILED, (result, stderr)
    assert result["required_check"] == check
    assert run_host(workspace, resume)[:2] == (code, result)
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize("case", ["wrong", "denied", "already-passed"])
def test_reserved_headless_round_preserves_exact_command_and_policy(workspace, case):
    if case != "already-passed":
        (workspace / "check-reminder").write_text(case)
    rounds = 4 if case == "already-passed" else 3
    command = f"{shlex.quote(sys.executable)} verify.py"
    options = ["--require-check", command, "--reserve-check-round", "--max-tool-rounds", str(rounds)]
    if case == "denied":
        options += ["--allowed-tools", "patch_file"]
    code, result, diagnostics = run_host(workspace, [*options, "-p", PROMPT])
    if case == "denied":
        assert code == 1 and result["state"] == "verification_approval_unavailable", (result, diagnostics)
        assert "run_command approval" in result["detail"]
        assert not (workspace / "checks").exists() and not (workspace / "requests").exists()
        assert (workspace / "answer.py").read_text() == "value = 1\n"
        return
    expected = {"wrong": "missing", "already-passed": "passed"}[case]
    assert result["required_check"]["status"] == expected, (result, diagnostics)
    assert result["required_check"]["ordinary_round_limit"] == rounds - 1
    assert (code == 0) is (case == "already-passed"), (result, diagnostics)
    assert (workspace / "checks").exists() is (case == "already-passed")
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    if case == "already-passed":
        journal = SessionJournal(workspace / ".local/share/wairu/journal")
        turn = CodingReceipts(journal, str(workspace), result["turn_id"])
        turn.load()
        assert turn.check_reminder_step is None and len(turn.steps) == 4
        assert "tool_round_limit_reached" not in result


@pytest.mark.parametrize("first_exit", [0, 7])
def test_reserved_headless_round_rechecks_after_a_later_edit(workspace, first_exit):
    (workspace / "after-check").write_text("reserved-failed-edit" if first_exit else "reserved-edit")
    script = workspace / "verify.py"
    script.write_text(script.read_text().replace('== b"value = 2\\n"', 'in (b"value = 2\\n", b"value = 3\\n")'))
    with script.open("a") as verifier:
        verifier.write(f'if Path("answer.py").read_bytes() == b"value = 2\\n":\n    raise SystemExit({first_exit})\n')
    command = f"{shlex.quote(sys.executable)} verify.py"
    code, result, diagnostics = run_host(workspace, [
        "--require-check", command, "--reserve-check-round", "--max-tool-rounds", "5", "-p", PROMPT,
    ])
    assert code == 0 and result["response"] == "Verified the revised edit.", (result, diagnostics)
    assert result["required_check"]["step"] == 4 and result["required_check"]["status"] == "passed"
    assert result["tool_round_limit_reached"] == 5
    assert (workspace / "answer.py").read_text() == "value = 3\n"
    assert (workspace / "checks").read_text() == "file checked\nfile checked\n"
    assert run_host(workspace, ["--resume-turn", result["turn_id"]])[:2] == (code, result)
    assert (workspace / "checks").read_text() == "file checked\nfile checked\n"


@pytest.mark.parametrize(("cut", "mode"), [
    (None, "run"), ("check-checkpoint", "run"), ("check-result", "run"), (None, "decline"), ("check-result", "legacy"),
    (None, "timed-out"), ("check-result", "timed-out"),
])
def test_early_check_leaves_room_to_repair_and_recheck_after_reopen(workspace, cut, mode):
    decline = mode == "decline"
    timed_out = mode == "timed-out"
    if mode == "legacy":
        (workspace / "legacy-checkpoint").touch()
    (workspace / "early-check").write_text("decline" if decline else "run")
    (workspace / "after-check").write_text("reserved-timed-out-edit" if timed_out else "reserved-failed-edit")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'value = Path("answer.py").read_text().strip()\n'
        'with Path("checks").open("a") as out: out.write(value + "\\n")\n'
        'print("file checked", flush=True)\n'
        + ('if value != "value = 3":\n    from time import sleep\n    sleep(30)\n' if timed_out else '')
        + 'raise SystemExit(0 if value == "value = 3" else 7)\n'
    )
    config = workspace / "fixture.toml"
    standard = config.read_text()
    config.write_text(standard + '\n[wairu.protocol]\ncheck_after_rounds = 2\n')
    command = f"{shlex.quote(sys.executable)} verify.py"
    options = ["--require-check", command, "--reserve-check-round", "--max-tool-rounds", "5"]
    if timed_out:
        options += ["--check-timeout", "3"]
    if cut:
        turn = interrupted(workspace, cut, launch_options=options)
        assert turn.check_checkpoint_step == 2 and turn.check_reminder_step is None
        assert (workspace / "checks").exists() is (cut == "check-result")
        # A pending turn must keep its own setting even when the profile changes.
        config.write_text(standard)
        options = ["--resume-turn", turn.id]
    else:
        options = [*options, "-p", PROMPT]
    code, result, diagnostics = run_host(workspace, options)
    assert code == 0 and result["response"] == "Verified the revised edit.", (result, diagnostics)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    turn = CodingReceipts(journal, str(workspace), result["turn_id"])
    turn.load()
    assert turn.opened["version"] == (36 if mode == "legacy" else 38)
    assert ("reserved_check_guidance" in turn.opened) is (mode != "legacy")
    assert turn.status()["check_checkpoint"] == {"after_rounds": 2, **turn.check_checkpoint}
    assert (turn.check_checkpoint_step, turn.check_reminder_step, turn.tool_round_limit) == (2, 4, 5)
    assert [step["calls"][0]["name"] if step["calls"] else "answer" for step in turn.steps.values()] == [
        "read_file_lines", "patch_file", "answer" if decline else "run_command", "patch_file", "run_command", "answer",
    ]
    assert (result["required_check"]["step"], result["required_check"]["status"]) == (4, "passed")
    checks = "value = 3\n" if decline else "value = 2\nvalue = 3\n"
    assert (workspace / "checks").read_text() == checks
    from benchmarks.chess_observations import report_trial

    trial = workspace / "trial-evidence"
    trial.mkdir()
    (trial / "home").symlink_to(workspace, target_is_directory=True)
    summary = report_trial(trial, workspace, summary=True)
    assert summary["check_checkpoint"] == turn.check_checkpoint_status()
    early, final = summary["verification_steps"]
    assert (early["kind"], early["step"], early["sequence"]) == ("check.checkpoint", 2, turn.check_checkpoint["sequence"])
    assert len(early["request_sequences"]) == 1 and early["request_sequences"][0] > early["sequence"]
    if decline:
        assert not early["calls"]
    else:
        [failed] = early["calls"]
        assert failed["exit_code"] == (-1 if timed_out else 7)
        assert failed["outcome"] == "failed" and failed["timed_out"] is timed_out
        assert failed["effect_sequence"] < failed["result_sequence"]
    assert (final["kind"], final["step"]) == ("check.reminder", 4)
    [passed] = final["calls"]
    assert passed["exit_code"] == 0 and passed["outcome"] == "succeeded"
    assert passed["result_sequence"] == result["required_check"]["result_sequence"]
    assert command not in json.dumps(summary["verification_steps"])
    invocations = summary["verification_invocations"]
    assert [row["step"] for row in invocations] == ([4] if decline else [2, 4])
    assert all(row["kind"] == "exact_command" for row in invocations)
    assert invocations[-1]["result_sequence"] == passed["result_sequence"]
    assert command not in json.dumps(invocations)
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    assert (workspace / "checks").read_text() == checks


@pytest.mark.parametrize(("cut", "first_passes"), [("check-checkpoint", False), ("check-result", False),
                                                 ("check-result", True)])
def test_required_edit_readiness_leaves_time_to_repair_after_restart(workspace, cut, first_passes):
    (workspace / "early-check").write_text("run")
    if first_passes:
        (workspace / "finish-after-check").write_text("passed")
    else:
        (workspace / "after-check").write_text("reserved-failed-edit")
        (workspace / "verify.py").write_text(
            'from pathlib import Path\n'
            'value = Path("answer.py").read_text().strip()\n'
            'with Path("checks").open("a") as out: out.write(value + "\\n")\n'
            'print("file checked")\n'
            'raise SystemExit(0 if value == "value = 3" else 7)\n'
        )
    config = workspace / "fixture.toml"
    standard = config.read_text()
    config.write_text(standard + '\n[wairu.protocol]\nverify_when_required_edits_ready = true\n')
    options = ["--require-edit", "answer.py", "--require-check", shlex.join([sys.executable, "verify.py"]),
               "--max-tool-rounds", "5"]
    turn = interrupted(workspace, cut, launch_options=options)
    evidence = turn.required_edits_checkpoint
    assert evidence == {
        "step": 2, "after_required_edits": True,
        "ready_edits": [{"path": "answer.py", "result_sequence": turn.result_sequences[turn.call_key(1, "patch_file")],
                         "state": "after"}],
    }
    assert turn.check_reminder_step is None
    assert (workspace / "checks").exists() is (cut == "check-result")
    config.write_text(standard)
    resume = ["--resume-turn", turn.id]
    code, result, error = run_host(workspace, resume)
    assert code == 0 and result["required_check"]["status"] == "passed", (result, error)
    turn.load()
    assert turn.required_edits_checkpoint == evidence
    assert turn.check_reminder_step == (None if first_passes else 4)
    early = turn.status()["required_edits_checkpoint"]
    assert early["step"] == 2 and early["result"]["status"] == ("passed" if first_passes else "failed")
    assert (workspace / "checks").read_text() == ("file checked\n" if first_passes else "value = 2\nvalue = 3\n")
    if first_passes:
        assert turn.check_finish["step"] == 3
    from benchmarks.chess_observations import report_trial
    from wairu.repl.usage_stats import _checkpoint_row, _checkpoints

    trial = workspace / "trial-evidence"
    trial.mkdir()
    (trial / "home").symlink_to(workspace, target_is_directory=True)
    summary = report_trial(trial, workspace, summary=True)
    assert summary["required_edits_checkpoint"] == early
    mark = summary["verification_steps"][0]
    assert mark["after_required_edits"] and mark["ready_edits_observed"] == 1
    [shown] = _checkpoints(summary)
    assert _checkpoint_row(shown)[0] == "Early required check"
    sent = (workspace / "requests").read_text()
    assert run_host(workspace, resume)[:2] == (code, result)
    assert (workspace / "requests").read_text() == sent


def test_early_check_rejects_other_shell_arguments(workspace):
    (workspace / "early-check").write_text("wrong")
    config = workspace / "fixture.toml"
    config.write_text(config.read_text() + '\n[wairu.protocol]\ncheck_after_rounds = 2\n')
    command = f"{shlex.quote(sys.executable)} verify.py"
    code, result, diagnostics = run_host(workspace, [
        "--require-check", command, "--reserve-check-round", "--max-tool-rounds", "5", "-p", PROMPT,
    ])
    assert code != 0 and result["required_check"]["status"] == "missing", (result, diagnostics)
    assert result["tool_stop"] == "invalid_tool_proposal"
    assert not (workspace / "checks").exists()


def test_headless_opening_check_runs_before_the_edit(workspace):
    (workspace / "early-check").write_text("opening")
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'value = Path("answer.py").read_text().strip()\n'
        'with Path("checks").open("a") as out: out.write(value + "\\n")\n'
        'raise SystemExit(0 if value == "value = 2" else 7)\n'
    )
    config = workspace / "fixture.toml"
    with config.open("a") as profile:
        profile.write("\n[wairu.protocol]\ncheck_after_rounds = 0\n")
    command = f"{shlex.quote(sys.executable)} verify.py"
    code, result, diagnostics = run_host(workspace, [
        "--require-check", command, "--reserve-check-round", "--max-tool-rounds", "3", "-p", PROMPT,
    ])
    assert code == 0 and result["response"] == "Verified the repair.", (result, diagnostics)
    assert result["required_check"]["status"] == "passed" and result["required_check"]["step"] == 2
    assert (workspace / "checks").read_text() == "value = 1\nvalue = 2\n"


def test_headless_smoke_pass_cannot_satisfy_failed_final_verifier(workspace):
    (workspace / "early-check").write_text("opening-smoke")
    (workspace / "smoke.py").write_text('from pathlib import Path\nPath("smoke-ran").write_text("once")\n')
    (workspace / "verify.py").write_text('raise SystemExit(8)\n')
    config = workspace / "fixture.toml"
    standard = config.read_text()
    command = f"{shlex.quote(sys.executable)} verify.py"
    smoke = f"{shlex.quote(sys.executable)} smoke.py"
    config.write_text(standard + '\n[wairu.protocol]\ncheck_after_rounds=0\nfinish_after_check=true\n'
                      + f"check_checkpoint_command={json.dumps(smoke)}\n")
    turn = interrupted(workspace, "check-result", launch_options=[
        "--require-check", command, "--reserve-check-round", "--max-tool-rounds", "3",
    ])
    assert (workspace / "smoke-ran").read_text() == "once"
    (workspace / "smoke-ran").write_text("settled")
    assert turn.opened["version"] == 42 and turn.check_checkpoint_step == 0
    config.write_text(standard + '\n[wairu.protocol]\ncheck_after_rounds=0\ncheck_checkpoint_command="touch wrong"\n')
    code, result, diagnostics = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 9 and result["response"] == "The final verifier failed.", (result, diagnostics)
    assert result["required_check"]["status"] == "failed" and result["required_check"]["step"] == 2
    turn.load()
    assert turn.check_finish is None and (workspace / "smoke-ran").read_text() == "settled"
    assert not (workspace / "wrong").exists()
    checkpoint = turn.check_checkpoint_status()["result"]
    assert checkpoint["status"] == "passed" and checkpoint["step"] == 0 and checkpoint["exit_code"] == 0
    assert checkpoint["command_sha256"] != result["required_check"]["command_sha256"]
    assert smoke not in json.dumps(checkpoint)


@pytest.mark.parametrize(("trigger", "target", "gated"), [
    ("readiness", 4, False), ("readiness-deadline", 4, False), ("readiness", 2, True),
])
def test_headless_resumes_readiness_checkpoint_at_its_admitted_step(workspace, trigger, target, gated):
    (workspace / "early-check").write_text(trigger)
    (workspace / "readiness.py").write_text(
        'from pathlib import Path\n'
        'with Path("readiness-effects").open("a") as out: out.write("once\\n")\n'
        f'assert Path("answer.py").read_text() == "value = {2 if trigger == "readiness" else 3}\\n"\n'
    )
    (workspace / "startup.py").write_text(
        'from pathlib import Path\n'
        'assert Path("answer.py").read_text() in ("value = 2\\n", "value = 3\\n")\n'
        'with Path("startup-effects").open("a") as out: out.write("once\\n")\n'
    )
    (workspace / "verify.py").write_text(
        'from pathlib import Path\nassert Path("answer.py").read_text() == "value = 4\\n"\n'
    )
    config = workspace / "fixture.toml"
    standard = config.read_text()
    python = shlex.quote(sys.executable)
    readiness = f"{python} readiness.py"
    smoke = f"{python} startup.py"
    require_ready = ", require_ready=true" if gated else ""
    config.write_text(
        standard + '\n[wairu.protocol]\nfinish_after_check=true\ncheckpoints=['
        + f'{{after_rounds={target}, command={json.dumps(smoke)}, ready_after={json.dumps(readiness)}{require_ready}}}]\n'
    )
    turn = interrupted(workspace, "check-checkpoint", launch_options=[
        "--require-check", f"{python} verify.py", "--reserve-check-round", "--max-tool-rounds", "7",
    ])
    step = 3 if trigger == "readiness" else 4
    assert turn.opened["version"] == 46 and list(turn.checkpoints) == [step]
    assert turn.checkpoint_command(step) == smoke and step not in turn.steps
    assert not (workspace / "startup-effects").exists()
    [checkpoint] = turn.status()["checkpoints"]
    assert checkpoint["step"] == step and checkpoint["after_rounds"] == target
    assert checkpoint.get("require_ready", False) is gated
    probe = turn.steps[2]["calls"][0]
    probe_result = turn.results[turn.call_key(2, probe["id"])]
    if trigger == "readiness":
        assert checkpoint["ready_result_sequence"] == probe_result["sequence"]
    else:
        assert "ready_result_sequence" not in checkpoint
    assert smoke not in json.dumps(checkpoint) and readiness not in json.dumps(checkpoint)
    config.write_text(standard)
    code, result, diagnostics = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "The ready project passed.", (result, diagnostics)
    turn.load()
    assert list(turn.checkpoints) == [step] and turn.check_finish["step"] == 7
    assert result["required_check"]["step"] == 6 and result["required_check"]["status"] == "passed"
    assert turn.status()["checkpoints"][0]["result"]["status"] == "passed"
    assert (workspace / "startup-effects").read_text() == "once\n"
    assert (workspace / "readiness-effects").read_text() == "once\nonce\n"


@pytest.mark.parametrize(("trigger", "step", "target", "gated", "independent"), [
    ("files-created", 2, 3, False, False), ("files-opening", 0, 3, False, False),
    ("files-deadline", 3, 3, False, False), ("files-created", 2, 1, True, False),
    ("files-independent", 2, 5, True, True),
])
def test_artifact_readiness_schedules_and_recovers_the_original_checkpoint(
    workspace, trigger, step, target, gated, independent,
):
    import shutil

    from wairu.cli.headless_jsonl import CodingFrames
    from wairu.repl.usage_stats import _checkpoint_row

    (workspace / "early-check").write_text(trigger)
    (workspace / "build").mkdir()
    names = ["build/chess-engine", "build/engine.version"]
    binary, marker = (workspace / name for name in names)
    startup = 'from pathlib import Path\n'
    if trigger in {"files-created", "files-independent"}:
        if (compiler := shutil.which("g++")) is None:
            pytest.skip("Requires a C++20 compiler")
        (workspace / "perft.cpp").write_text('#include <iostream>\nint main() { std::cout << 8902; }\n')
        (workspace / "compile-command").write_text(f"{shlex.quote(compiler)} -std=c++20 perft.cpp -o {names[0]}")
        (workspace / "stamp.py").write_text(f'from pathlib import Path\nPath({names[1]!r}).write_text("v1")\n')
        startup += f'import subprocess\nassert subprocess.check_output(["./{names[0]}"]) == b"8902"\n'
    else:
        marker.write_text("v1")
        if trigger == "files-opening":
            binary.write_bytes(b"staged compiler output")
        else:
            binary.symlink_to(workspace / "answer.py")
    (workspace / "startup.py").write_text(startup + 'with Path("startup-effects").open("a") as out: out.write("once\\n")\n')
    config = workspace / "fixture.toml"
    standard = config.read_text()
    python = shlex.quote(sys.executable)
    smoke = f"{python} startup.py"
    require_ready = ", require_ready=true" if gated else ""
    earlier = ""
    if independent:
        (workspace / "browser.py").write_text(
            'from pathlib import Path\n'
            'assert Path("startup-effects").read_text() == "once\\n"\n'
            'assert Path("build/browser.ready").is_file()\n'
            'with Path("browser-effects").open("a") as out: out.write("once\\n")\n'
        )
        earlier = (
            f'{{after_rounds=1, command={json.dumps(f"{python} browser.py")}, '
            'ready_files=["build/browser.ready"], require_ready=true}, '
        )
    independent_field = ", independent=true" if independent else ""
    config.write_text(
        standard + '\n[wairu.protocol]\nfinish_after_check=true\ncheckpoints=[' + earlier
        + f'{{after_rounds={target}, command={json.dumps(smoke)}, ready_files={json.dumps(names)}'
          f'{require_ready}{independent_field}}}]\n'
    )
    options = ["--require-check", f"{python} verify.py", "--reserve-check-round", "--max-tool-rounds", "8"]
    turn = interrupted(workspace, "check-checkpoint", launch_options=options)
    assert turn.opened["version"] == 46 and list(turn.checkpoints) == [step]
    assert turn.checkpoint_command(step) == smoke and step not in turn.steps
    receipt = turn.checkpoint_allocations[target]
    assert receipt.get("independent", False) is independent
    if independent:
        from wairu.sessions.required_check import INDEPENDENT_CHECKPOINT_EVIDENCE_VERSION, base_check_evidence_policy

        assert base_check_evidence_policy(turn.opened) == INDEPENDENT_CHECKPOINT_EVIDENCE_VERSION
        assert 1 not in turn.checkpoint_allocations
    observed = step < target or gated
    if observed:
        assert receipt["ready_files"] == [
            {"path": name, "size": (info := (workspace / name).stat()).st_size, "mtime_ns": info.st_mtime_ns}
            for name in names
        ]
    else:
        assert "ready_files" not in receipt
    assert not (workspace / "startup-effects").exists()
    checkpoint = turn.status()["checkpoints"][-1]
    assert (checkpoint["after_rounds"], checkpoint["step"], checkpoint["ready_files_count"]) == (target, step, 2)
    assert checkpoint.get("require_ready", False) is gated
    assert checkpoint.get("independent", False) is independent
    assert checkpoint.get("ready_files_observed") == (2 if observed else None)
    assert all(name not in json.dumps(checkpoint) for name in names)

    marker.unlink()
    if independent:
        (workspace / "build/browser.ready").touch()
    config.write_text(standard)
    code, result, error = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "The file-triggered checkpoint passed.", (result, error)
    turn.load()
    assert turn.checkpoint_allocations[target] == receipt
    checkpoint = turn.status()["checkpoints"][-1]
    assert checkpoint["result"]["status"] == "passed"
    assert ("observing 2 readiness files" if observed else "at round deadline 3") in _checkpoint_row(checkpoint)[1]
    assert result["required_check"]["status"] == "passed" and result["required_check"]["step"] == step + 2 + independent
    assert (workspace / "startup-effects").read_text() == "once\n"
    assert (workspace / "checks").read_text() == "file checked\n"
    if independent:
        earlier_check, _ = turn.status()["checkpoints"]
        assert earlier_check["result"]["status"] == "passed" and earlier_check["step"] == 3
        assert (workspace / "browser-effects").read_text() == "once\n"
        assert "independent" in _checkpoint_row(checkpoint)[1]
    frames = []
    projection = CodingFrames(lambda kind, **fields: frames.append({"type": kind, **fields}))
    for row in turn.journal.replay(str(workspace), "coding", turn.id):
        projection.receipt(row["kind"], row["body"], row["seq"])
    boundaries = [row for row in frames if row["type"] == "check.checkpoint"]
    boundary = boundaries[0]
    assert [row["step"] for row in boundaries] == ([2, 3] if independent else [step])
    assert boundary.get("ready_files_observed") == (2 if observed else None)
    assert boundary.get("independent", False) is independent
    assert all(name not in json.dumps(boundary) for name in names)


@pytest.mark.parametrize(("target", "subset"), [(1, False), (4, False), (4, True)])
def test_required_edit_checkpoint_waits_for_its_paths_and_resumes(workspace, target, subset):
    from wairu.repl.usage_stats import _checkpoint_row

    (workspace / "early-check").write_text("required-edits-subset" if subset else "required-edits")
    (workspace / "other.py").write_text("value = 1\n")
    (workspace / "smoke.py").write_text(
        'from pathlib import Path\n'
        'assert Path("answer.py").read_text() == "value = 2\\n"\n'
        f'assert Path("other.py").read_text() == "value = {1 if subset else 2}\\n"\n'
        'with Path("smoke-effects").open("a") as out: out.write("once\\n")\n'
        'print("The answer needs one more repair")\n'
        'raise SystemExit(1)\n'
    )
    (workspace / "verify.py").write_text(
        'from pathlib import Path\nassert Path("answer.py").read_text() == "value = 3\\n"\n'
        'assert Path("other.py").read_text() == "value = 2\\n"\n'
        'with Path("checks").open("a") as out: out.write("once\\n")\n'
    )
    config = workspace / "fixture.toml"
    standard = config.read_text()
    python = shlex.quote(sys.executable)
    smoke = f"{python} smoke.py"
    ready = '["answer.py"]' if subset else "true"
    config.write_text(standard + '\n[wairu.protocol]\nlocal_verifier_fallback=true\ncheckpoints=['
                      + f'{{after_rounds={target}, command={json.dumps(smoke)}, ready_edits={ready}, require_ready=true}}]\n')
    options = ["--require-check", f"{python} verify.py", "--require-edit", "answer.py", "--require-edit", "other.py",
               "--reserve-check-round", "--max-tool-rounds", "8"]
    turn = interrupted(workspace, "check-checkpoint", launch_options=options)
    receipt = turn.checkpoint_allocations[target]
    step = 1 if subset else 2
    paths = ["answer.py"] if subset else ["answer.py", "other.py"]
    assert receipt["step"] == step and list(turn.checkpoints) == [step]
    assert [(row["path"], row["state"]) for row in receipt["ready_edits"]] == [(path, "after") for path in paths]
    assert turn.checkpoint_command(step) == smoke and not (workspace / "smoke-effects").exists()

    config.write_text(standard)
    if subset:
        run_host(workspace, ["--resume-turn", turn.id], crash="check.local_fallback")
        turn.load()
        fallback = turn.local_verifier_fallbacks[step]
        assert fallback["call"]["arguments"] == {"command": smoke}
        assert not (workspace / "smoke-effects").exists() and not (workspace / "checks").exists()
    code, result, error = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Repaired and verified the edits.", (result, error)
    turn.load()
    assert turn.checkpoint_allocations[target] == receipt
    [checkpoint] = turn.status()["checkpoints"]
    assert checkpoint["ready_edits_count"] == checkpoint["ready_edits_observed"] == len(paths)
    assert f"after verifying {len(paths)} required edit" in _checkpoint_row(checkpoint)[1]
    if subset:
        assert checkpoint["local_verifier_at"] == fallback["sequence"]
    assert checkpoint["result"]["status"] == "failed" and result["required_check"]["status"] == "passed"
    assert (workspace / "smoke-effects").read_text() == (workspace / "checks").read_text() == "once\n"


def test_unready_checkpoint_leaves_the_reserved_final_verifier_available(workspace):
    from wairu.repl.usage_stats import _checkpoint_row

    (workspace / "early-check").write_text("files-never")
    config = workspace / "fixture.toml"
    config.write_text(config.read_text() + '''
[wairu.protocol]
finish_after_check = true
[[wairu.protocol.checkpoints]]
after_rounds = 1
command = "touch smoke-ran"
ready_files = ["missing-build"]
require_ready = true
''')
    options = ["--require-check", f"{shlex.quote(sys.executable)} verify.py", "--reserve-check-round", "--max-tool-rounds", "4"]
    code, result, error = run_host(workspace, ["--record-turn", "-p", PROMPT, *options])
    assert code == 0 and result["response"] == "The final verifier passed.", (result, error)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    turn = CodingReceipts(journal, str(workspace), result["turn_id"])
    turn.load()
    assert not turn.checkpoints and not (workspace / "smoke-ran").exists()
    [checkpoint] = turn.status()["checkpoints"]
    assert _checkpoint_row(checkpoint)[1] == "when 1 readiness file is present · no request recorded"
    assert result["required_check"]["status"] == "passed" and result["required_check"]["step"] == 3
    assert (workspace / "checks").read_text() == "file checked\n"


def test_checkpoint_file_probe_requires_a_regular_path_under_the_workspace(workspace):
    from wairu.sessions.required_check import observe_ready_files, valid_checkpoints

    outside = workspace.parent / "outside"
    outside.mkdir()
    (outside / "real").write_text("outside")
    (workspace / "linked-dir").symlink_to(outside, target_is_directory=True)
    (workspace / "linked-file").symlink_to(outside / "real")
    for path in ("linked-dir/real", "linked-file", "absent"):
        assert observe_ready_files(str(workspace), ["answer.py", path]) is None
    if hasattr(os, "mkfifo"):
        os.mkfifo(workspace / "fifo")
        assert observe_ready_files(str(workspace), ["fifo"]) is None
    for names in (["../outside/real"], [str(outside / "real")], ["answer.py", "answer.py"], ["build//engine"]):
        assert not valid_checkpoints([{"after_rounds": 1, "command": "run check", "ready_files": names}], 5, "verify")
    base = {"after_rounds": 1, "command": "run check"}
    for invalid in ({"require_ready": True}, {"independent": "true"}, {"independent": 1},
                    {"ready_files": ["file"], "require_ready": "true"},
                    {"ready_files": ["file"], "ready_after": "readiness", "require_ready": True}):
        assert not valid_checkpoints([{**base, **invalid}], 5, "verify")


@pytest.mark.parametrize("mode", ["deferred-smoke", "deferred-single", "deferred-limit", "deferred-legacy", "deferred-twice"])
def test_due_checkpoint_survives_rejected_proposals(workspace, mode):
    from llmcore import LLMCore

    if not getattr(LLMCore, "supports_tool_proposal_validation", False):
        pytest.skip("requires saved tool rejection feedback")
    if mode == "deferred-twice" and not getattr(LLMCore, "supports_tool_proposal_schema_fields", False):
        pytest.skip("requires saved schema-field diagnoses")
    (workspace / "early-check").write_text(mode)
    (workspace / "smoke.py").write_text(
        'from pathlib import Path\n'
        'assert Path("answer.py").read_text() == "value = 2\\n"\n'
        'with Path("smoke-ran").open("a") as out: out.write("once\\n")\n'
    )
    config = workspace / "fixture.toml"
    standard = config.read_text()
    python = shlex.quote(sys.executable)
    smoke = json.dumps(f"{python} smoke.py")
    schedule = (f"check_after_rounds=1\ncheck_checkpoint_command={smoke}" if mode == "deferred-single"
                else f"checkpoints=[{{after_rounds=1, command={smoke}}}]")
    config.write_text(standard + f"\n[wairu.protocol]\n{schedule}\nfinish_after_check=true\n")
    options = ["--require-check", f"{python} verify.py", "--reserve-check-round", "--max-tool-rounds",
               "4" if mode == "deferred-limit" else "6"]
    repairs = 2 if mode == "deferred-twice" else 1
    catch_up = mode in {"deferred-smoke", "deferred-single", "deferred-twice"}
    if catch_up:
        turn = interrupted(workspace, "check-checkpoint", launch_options=options)
        assert turn.checkpoint_allocations == {1: {"step": repairs + 1, "after_rounds": 1}}
        assert not (workspace / "smoke-ran").exists()
        assert (workspace / "answer.py").read_text() == "value = 2\n"
        config.write_text(standard)
        flags = ["--resume-turn", turn.id]
    else:
        flags = ["--record-turn", "-p", PROMPT, *options]
    code, result, diagnostics = run_host(workspace, flags)
    assert code == 0 and result["required_check"]["status"] == "passed", (result, diagnostics)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    turn = CodingReceipts(journal, str(workspace), result["turn_id"])
    turn.load()
    assert all(turn.steps[step]["tool_rejection"]["repair"] and not turn.steps[step]["calls"] for step in range(repairs))
    assert turn.steps[repairs]["calls"][0]["name"] == "patch_file"
    status = turn.checkpoint_status_fields()
    checkpoint = status["check_checkpoint"] if mode == "deferred-single" else status["checkpoints"][0]
    assert checkpoint["after_rounds"] == 1
    if catch_up:
        assert checkpoint["step"] == repairs + 1 and checkpoint["result"]["status"] == "passed"
        assert (workspace / "smoke-ran").read_text() == "once\n"
        assert result["required_check"]["step"] > checkpoint["step"]
        from wairu.repl.usage_stats import _checkpoint_row

        assert f"at step {repairs + 1}, deferred from round 1" in _checkpoint_row(checkpoint)[1]
    else:
        assert checkpoint["result"]["status"] == "missing" and not (workspace / "smoke-ran").exists()
        assert result["required_check"]["step"] == 3
    assert (workspace / "checks").read_text() == "file checked\n"


def test_headless_replays_two_distinct_smoke_checks_after_process_loss(workspace):
    (workspace / "early-check").write_text("staged-smoke")
    for name, code in (("startup", 0), ("play", 6)):
        (workspace / f"{name}.py").write_text(
            'from pathlib import Path\n'
            f'with Path("{name}-effects").open("a") as out: out.write("once\\n")\n'
            f'raise SystemExit({code})\n'
        )
    (workspace / "verify.py").write_text(
        'from pathlib import Path\nassert Path("answer.py").read_text() == "value = 3\\n"\n',
    )
    config = workspace / "fixture.toml"
    standard = config.read_text()
    python = shlex.quote(sys.executable)
    config.write_text(standard + '\n[wairu.protocol]\nfinish_after_check=true\ncheckpoints=['
                      + f'{{after_rounds=0, command={json.dumps(f"{python} startup.py")}}}, '
                      + f'{{after_rounds=2, command={json.dumps(f"{python} play.py")}}}]\n')
    turn = interrupted(workspace, "second-check-result", launch_options=[
        "--require-check", f"{python} verify.py", "--reserve-check-round", "--max-tool-rounds", "5",
    ])
    assert turn.opened["version"] == 44 and list(turn.checkpoints) == [0, 2]
    config.write_text(standard)
    code, result, diagnostics = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "The final verifier passed.", (result, diagnostics)
    turn.load()
    early = turn.status()["checkpoints"]
    assert [(row["step"], row["result"]["exit_code"], row["result"]["status"]) for row in early] == [
        (0, 0, "passed"), (2, 6, "failed"),
    ]
    assert result["required_check"]["step"] == 4 and turn.check_finish["step"] == 5
    assert result["required_check"]["status"] == "passed"
    assert [turn.steps[step]["calls"][0]["arguments"]["command"] for step in (0, 2, 4)] == [
        f"{python} {script}.py" for script in ("startup", "play", "verify")
    ]
    assert not turn.steps[5]["calls"] and "check_checkpoint" not in turn.status()
    for name in ("startup", "play"):
        assert (workspace / f"{name}-effects").read_text() == "once\n"


@pytest.mark.parametrize(("checkpoint", "finish", "smoke", "independent", "scoped"), [
    (0, False, False, False, False), (0, True, False, False, False), (1, False, False, False, False),
    (1, True, False, False, False), (1, True, True, False, False), (0, True, True, True, False),
    (1, True, True, False, True),
])
def test_next_reopens_early_verification_approval_and_repairs(
    tmp_path, monkeypatch, checkpoint, finish, smoke, independent, scoped,
):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import Peer, wairu_status

    workspace = tmp_path / "checkout"
    fixture.seed(workspace)
    (workspace / "verify.py").write_text(
        'from pathlib import Path\n'
        'from quote import quote\n'
        f'status = 0 if {finish!r} or quote(10, 2, 3) == 14 else 7\n'
        'with Path("checks").open("a") as out: out.write(f"{status}\\n")\n'
        'raise SystemExit(status)\n'
    )
    verifier = "python3 -B verify.py"
    smoke_verifier = "python3 -B smoke.py" if smoke else verifier
    if smoke:
        (workspace / "smoke.py").write_text(
            'from pathlib import Path\nPath("smoke-ran").write_text("once")\nraise SystemExit(7)\n',
        )

    class Script(fixture.CodingScript):
        def answer(self, body):
            messages = body["messages"]
            if fixture.TITLE in json.dumps(messages) and not body.get("tools"):
                return super().answer(body)
            step = len(self.checks)
            tools = {tool["function"]["name"]: tool["function"]["parameters"] for tool in body.get("tools") or []}
            ordinary_commands = [verifier, smoke_verifier] if scoped else None
            if step == 0:
                assert any("Use it as a standalone command so the recorded exit belongs to the verifier" in row["content"]
                           for row in messages if row["role"] == "system")
            if step in {checkpoint, checkpoint + 2}:
                selected = smoke_verifier if step == checkpoint else verifier
                if step == checkpoint + 2 and finish:
                    assert "edit_file" in tools and tools["run_command"]["properties"]["command"].get("enum") == ordinary_commands
                else:
                    assert list(tools) == ["run_command"]
                    assert tools["run_command"]["properties"]["command"]["enum"] == [selected]
                if step:
                    previous = "read_file_lines" if step == checkpoint else "edit_file"
                    assert fixture.native_feedback(messages, f"step-{step - 1}")[0] == ("call", previous)
                else:
                    assert sum(row.get("content", "").count(fixture.PROMPT) for row in messages
                               if row["role"] == "user") == 1
                    assert "Run the early verification checkpoint now." in json.dumps(messages)
                reply = (f"step-{step}", "run_command", {"command": selected})
            elif step == 0:
                assert "read_file_lines" in tools
                assert tools["run_command"]["properties"]["command"].get("enum") == ordinary_commands
                if not smoke:
                    assert any("When Wairu requests an early verification checkpoint" in row.get("content", "")
                               for row in messages if row["role"] == "system")
                reply = ("step-0", "read_file_lines", {"path": "quote.py"})
            elif step == checkpoint + 1:
                assert "edit_file" in tools and tools["run_command"]["properties"]["command"].get("enum") == ordinary_commands
                assert f"Exit code: {0 if finish and not smoke else 7}" in fixture.native_feedback(messages, f"step-{checkpoint}")[-1][1]
                if smoke:
                    assert "The separate required check still governs completion" in messages[-1]["content"]
                if not finish:
                    assert "One ordinary tool round remains" in messages[-1]["content"]
                reply = (f"step-{step}", "edit_file", self.steps[1][1])
            else:
                assert step == checkpoint + 3 and not tools
                assert "Exit code: 0" in fixture.native_feedback(messages, f"step-{step - 1}")[-1][1]
                if finish:
                    assert "The exact required check passed on the current work" in messages[-1]["content"]
                reply = fixture.FINAL
            self.checks.append(step)
            return reply

    script = Script("wairu", workspace)
    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share/tiktoken"),
                   DEEPSEEK_API_KEY=fixture.KEY)
        config = Path(flags[1])
        profile = config.read_text()
        if independent:
            config.write_text(
                profile + 'finish_after_check=true\ncheckpoints=['
                '{after_rounds=1, command="touch wrong", ready_files=["missing"], require_ready=true}, '
                f'{{after_rounds=3, command={json.dumps(smoke_verifier)}, ready_files=["smoke.py"], independent=true}}]\n'
            )
        else:
            config.write_text(profile + f"check_after_rounds={checkpoint}\n" + ("finish_after_check=true\n" if finish else "")
                              + ("verifier_only_run_command=true\n" if scoped else "")
                              + (f"check_checkpoint_command={json.dumps(smoke_verifier)}\n" if smoke else ""))
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        command = [str(entry), *flags[:2], "run", "--engine", "lite", "--tui-backend", "avui"]
        launch = [*command, "--session", "owner", "--model", f"deepseek:{fixture.MODEL}",
                  "--require-check", verifier, "--reserve-check-round", "--max-tool-rounds",
                  str(6 if independent else checkpoint + 3 + finish)]
        with Peer(launch, env, workspace, 45, tmp_path / "checkpoint.log") as peer:
            peer.terminal(b"Enter sends")
            peer.send(fixture.PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            [stream] = journal.streams(str(workspace), "coding")
            turn = CodingReceipts(journal, str(workspace), stream["id"], parent="owner")
            turn.load()
            assert list(turn.checkpoints) == [checkpoint]
            assert turn.opened.get("verifier_only_run_command", False) is scoped
            [approval] = turn.pending_approval_requests()
            assert approval["tool"] == "run_command" and not (workspace / "checks").exists()
            peer.kill()

        config.write_text(profile)
        with Peer([*command, "--resume-turn", turn.id], env, workspace, 45, tmp_path / "resumed.log") as peer:
            peer.terminal(b"/allow 1")
            turn.load()
            assert list(turn.pending_approval_requests()) == [approval]
            peer.send(b"/allow 1\r")
            peer.terminal(b"/allow 2")
            peer.send(b"/allow 2\r")
            peer.terminal(b"/allow 3")
            peer.send(b"/allow 3\r")
            peer.terminal(b"Required shell check passed")
            peer.terminal(b"turn 1")
            peer.send(b"/quit\r")
            assert peer.process.wait(timeout=10) == 0
        usage = wairu_status(entry, env, tmp_path, workspace, 20, "usage", turn.id, "--json")

    turn.load()
    assert turn.closed["required_check"].get("verifier_only_run_command", False) is scoped
    if independent:
        assert usage["checkpoints"] == turn.checkpoint_status_fields()["checkpoints"]
        queued, ran = usage["checkpoints"]
        assert "step" not in queued and ran["independent"] is True
        assert not (workspace / "wrong").exists()
    else:
        assert usage["check_checkpoint"] == turn.check_checkpoint_status()
    assert usage["required_check"]["step"] == checkpoint + 2
    assert usage["required_check"]["status"] == "passed"
    assert script.checks == list(range(checkpoint + 4)) and not script.failures
    assert (workspace / "checks").read_text() == ("0\n" if smoke else "0\n0\n" if finish else "7\n0\n")
    if smoke:
        assert turn.opened["version"] == (47 if independent else 43)
        assert (workspace / "smoke-ran").read_text() == "once"
        status = usage["checkpoints"][-1] if independent else usage["check_checkpoint"]
        assert status["result"]["status"] == "failed" and status["result"]["exit_code"] == 7
    if finish:
        assert usage["check_finish"]["step"] == checkpoint + 3
        assert usage["check_finish"]["result_sequence"] == usage["required_check"]["result_sequence"]
    else:
        assert "check_finish" not in usage


@pytest.mark.parametrize(("exit_code", "reservation"), [
    (0, None), (7, None), (0, "slash"), (7, "cli"), (0, "rejection"),
    (0, "automatic"), (0, "config-opt-out"), (0, "slash-opt-out"),
])
def test_next_switches_route_edits_and_records_the_required_verifier(tmp_path, monkeypatch, exit_code, reservation):
    pytest.importorskip("avui")
    entry = Path(sys.executable).with_name("wairu-next")
    if not entry.is_file():
        pytest.skip("Requires the installed Wairu NEXT entry point")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import replacement as fixture
    from replacement_interactive import ApprovalScript, Peer, record_edit_decision, review_verifier, wairu_status

    from wairu.host.transcript import read_conversation
    from wairu.repl.transcript import recorded_turn_rows
    from wairu.sessions.required_check import RequiredCheckSelection, read_workspace_check_selection, write_workspace_check
    from wairu.sessions.session_history import recorded_transcript_ranges

    workspace = tmp_path / "checkout"
    counter = tmp_path / "verifier-runs"
    fixture.seed(workspace, verifier_counter=counter)
    if exit_code:
        with (workspace / "verify.py").open("a") as verifier:
            verifier.write(f"raise SystemExit({exit_code})\n")
    before = fixture.snapshot(workspace)
    before_git = fixture.git_state(workspace)
    required_edit = reservation in {"automatic", "config-opt-out", "slash-opt-out"}
    reserved = reservation in {"slash", "cli", "rejection", "automatic"}
    preview = 8 if reserved else None
    rejection = reservation == "rejection"
    slash_reservation = reservation in {"slash", "rejection"}
    total_rounds = 7 if rejection else 3

    class VerifierScript(ApprovalScript):
        rejected = 0

        def answer(self, body):
            if reserved and fixture.TITLE not in json.dumps(body["messages"]):
                if len(self.checks) == 2:
                    if rejection and self.rejected < 2:
                        assert "edit_file" in {tool["function"]["name"] for tool in body["tools"]}
                        assert ("Your last native tool proposal was rejected" in body["messages"][-1]["content"]) == bool(self.rejected)
                        self.rejected += 1
                        return f"invalid-{self.rejected}", "edit_file", {**self.steps[1][1], "path": 42}
                    [tool] = body.get("tools") or []
                    function = tool["function"]
                    assert function["name"] == "run_command"
                    assert function["parameters"] == {
                        "type": "object", "additionalProperties": False, "required": ["command", "output_tail_lines"],
                        "properties": {"command": {"type": "string", "enum": [verifier]},
                                       "output_tail_lines": {"type": "integer", "enum": [preview]}},
                    }
                    if rejection:
                        assert "The ordinary tool loop stopped after an invalid proposal." in body["messages"][-1]["content"]
                elif len(self.checks) == 3:
                    assert not body.get("tools")
            return super().answer(body)

    script = VerifierScript("wairu", workspace, counter, "allow")
    verifier = script.steps[2][1]["command"]
    if preview is not None:
        script.steps[2][1]["output_tail_lines"] = preview
    outcome = "failed" if exit_code else "passed"
    line = f"{outcome} (exit {exit_code})".encode()

    with fixture.serve(script) as endpoint:
        env, flags = fixture.configure("wairu", tmp_path, endpoint)
        env.update(TERM="xterm-256color", TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"),
                   DEEPSEEK_API_KEY=fixture.KEY)
        if "PYTHONPATH" in os.environ:
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        config = Path(flags[1])
        profile = config.read_text().replace('default_provider="deepseek"', 'default_provider="offline-startup"')
        config.write_text('[wairu]\ndefault_provider="offline-startup"\n' + profile.replace(f'api_key="{fixture.KEY}"\n', ""))
        if reservation == "config-opt-out":
            with config.open("a") as settings:
                settings.write("reserve_check_after_required_edits = false\n")
        journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu" / "journal")
        command = [str(entry), *flags[:2], "run"]
        next_verifier = f"{verifier} --next"
        if exit_code:
            write_workspace_check(journal, str(workspace), next_verifier)
        launch_check = ["--require-check", verifier] if exit_code or required_edit else []
        if reservation:
            launch_check.extend(["--max-tool-rounds", str(total_rounds)])
        if reservation == "cli":
            launch_check.append("--reserve-check-round")
        if reservation in {"cli", "automatic"}:
            launch_check.extend(["--check-tail-lines", str(preview)])
        if required_edit:
            launch_check.extend(["--require-edit", "quote.py"])

        with Peer([*command, *launch_check, "--session", "owner"], env, workspace, 65,
                  tmp_path / "required-check.log") as peer:
            peer.terminal(b"No active model. Use /model")
            peer.terminal(b"Enter sends")
            if not exit_code and not required_edit:
                peer.send(f"/verify {verifier}\r".encode())
                peer.terminal(b"Required shell check for new turns")
                if slash_reservation:
                    peer.send(b"/verify reserve\r")
                    peer.terminal(b"Final tool round reserved for verification.")
                    peer.send(f"/verify --tail-lines {preview}\r".encode())
                    peer.terminal(b"8 final lines per stream")
                peer.send(b"/verify save\r")
                peer.terminal(b"Workspace verifier saved.")
                assert read_workspace_check_selection(journal, str(workspace)) == RequiredCheckSelection(
                    verifier, reserve_round=slash_reservation, output_tail_lines=preview,
                )
                assert not script.requests and not counter.exists()
            if reservation == "slash-opt-out":
                peer.send(b"/verify unreserve\r")
                peer.terminal(b"Required shell check for new turns")
                peer.send(b"/verify save\r")
                peer.terminal(b"Workspace verifier saved")
                assert read_workspace_check_selection(journal, str(workspace)) == RequiredCheckSelection(verifier, False)
            peer.send(f"/model deepseek:{fixture.MODEL}\r".encode())
            peer.terminal(b"Route selected")
            peer.send(fixture.PROMPT.encode() + b"\r")
            peer.terminal(b"/allow 1")
            if required_edit:
                [stream] = journal.streams(str(workspace), "coding")
                opened = CodingReceipts(journal, str(workspace), stream["id"], parent="owner")
                opened.load()
                assert opened.opened["required_edit_paths"] == ["quote.py"]
                assert opened.check_round_reserved is reserved, "Wrong interactive reservation for required edits"
            record_edit_decision(script, before, before_git, "allow", "/allow 1")
            peer.send(b"/allow 1\r")
            peer.terminal(b"/allow 2")
            [stream] = journal.streams(str(workspace), "coding")
            turn_id = stream["id"]
            pending = CodingReceipts(journal, str(workspace), turn_id, parent="owner")
            pending.load()
            assert pending.opened["required_check"] == verifier
            assert pending.status()["required_check"]["status"] == "pending"
            if reserved:
                assert pending.ordinary_tool_round_limit == total_rounds - 1 and pending.tool_round_limit == total_rounds
                assert pending.check_reminder_step == (4 if rejection else 2)
            [approval] = pending.pending_approval_requests()
            assert workspace.joinpath("quote.py").read_text() == fixture.EXPECTED and not counter.exists()
            if not exit_code:
                peer.kill()
            else:
                review_verifier(script, "/allow 2")
                peer.send(b"/allow 2\r")
                peer.terminal(b"Required shell check " + line)
                peer.terminal(b"turn 1")
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0

        if not exit_code:
            write_workspace_check(journal, str(workspace), next_verifier)
            if reservation == "automatic":
                with config.open("a") as settings:
                    settings.write("reserve_check_after_required_edits = false\n")
            with Peer([*command, "--resume-turn", turn_id], env, workspace, 45,
                      tmp_path / "resumed-check.log") as peer:
                peer.terminal(b"/allow 2")
                pending.load()
                assert list(pending.pending_approval_requests()) == [approval]
                review_verifier(script, "/allow 2")
                peer.send(b"/allow 2\r")
                peer.terminal(b"Required shell check " + line)
                if rejection:
                    peer.terminal(b"invalid native proposal")
                peer.terminal(b"turn 1")
                peer.send(b"/usage last\r")
                peer.terminal(line)
                if reserved:
                    peer.terminal(f"{total_rounds - 1} ordinary + 1 reserved round".encode())
                peer.send(b"/verify\r")
                peer.terminal(next_verifier.encode())
                peer.send(b"/quit\r")
                assert peer.process.wait(timeout=10) == 0

        summary = wairu_status(entry, env, tmp_path, workspace, 20, "usage", turn_id, "--json")
        code, expired, output, error = fixture.invoke(entry, [*flags[:2], "session", "show", "owner"], env, workspace, 20)
        assert code == 0 and not expired, error.decode(errors="replace")
        [reply] = json.loads(output)["turns"]
        check = reply["required_check"]
        assert check == summary["required_check"] and check["status"] == outcome and check["exit_code"] == exit_code
        assert check.get("ordinary_round_limit") == (total_rounds - 1 if reserved else None)
        assert check.get("output_tail_lines") == preview
        assert summary.get("tool_stop") == ("invalid_tool_proposal" if rejection else None)
        [history] = recorded_transcript_ranges(journal, str(workspace), "owner", pending.opened["llmcore_session_id"])
        restored = list(recorded_turn_rows(history))[-1]
        assert restored["required_check"] == check and (restored.get("kind") == "diagnostic") == bool(exit_code or rejection)
        with journal.transaction() as db:
            transcript = read_conversation(db, str(workspace), turn_id, 0, None, 256)
        [closing] = [row for row in transcript["records"] if row["kind"] == "turn.closed"]
        assert closing["required_check"] == check
        assert verifier not in json.dumps(check)
        assert counter.read_text() == "verified\n" and script.checks == list(fixture.MAIN_STEPS) and not script.failures
        if required_edit:
            pending.load()
            assert pending.closed["required_edits"]["status"] == "passed"


@pytest.mark.parametrize(
    ("mode", "returncode", "response"),
    [("success", 0, "Verified the edit."), ("nonzero", 7, "Verifier exited with code 7."),
     ("pipeline", 7, "Verifier exited with code 7."), ("legacy-pipeline", 0, "Verified the edit."),
     ("timeout", -1, "Verifier timed out."), ("pre-hook", 0, "Verified the edit."),
     ("post-hook", 0, "Verified the edit.")],
)
def test_shell_exit_is_committed_before_the_handler_returns(workspace, monkeypatch, mode, returncode, response):
    script = workspace / "verify.py"
    if mode in ("pipeline", "legacy-pipeline"):
        if mode == "pipeline" and not os.access("/bin/bash", os.X_OK):
            pytest.skip("requires Bash at /bin/bash")
        (workspace / "shell-pipeline").touch()
        script.write_text(script.read_text() + "raise SystemExit(7)\n")
        if mode == "pipeline":
            (workspace / "shell-nonzero").touch()
            with (workspace / "fixture.toml").open("a") as config:
                config.write("pipefail=true\n")
            startup = workspace / "bash-env"
            startup.write_text("touch bash-env-ran\nset +o pipefail\n")
            monkeypatch.setenv("BASH_ENV", str(startup))
    elif mode == "timeout":
        (workspace / "shell-timeout").touch()
        script.write_text(script.read_text() + 'import time\nprint("timing out", flush=True)\ntime.sleep(30)\n')
    elif mode == "nonzero":
        (workspace / "shell-nonzero").touch()
        (workspace / "shell-excerpt").touch()
        with (workspace / "fixture.toml").open("a") as config:
            config.write("max_output=128\n")
        script.write_text(script.read_text() + (
            'import sys\n'
            'print("é" * 240 + "\\nmetric summary: one failure")\n'
            'sys.stderr.write("verification start\\n" + "é" * 240 + "\\nAssertionError: résumé ✖\\n")\n'
            'raise SystemExit(7)\n'
        ))
    elif mode == "success":
        script.write_text(script.read_text() + 'print("x " * 30000 + "tail")\n')
    else:
        with (workspace / "fixture.toml").open("a") as config:
            key = "post_tool" if mode == "post-hook" else "pre_tool"
            config.write(f'\n[wairu.hooks]\n{key}="echo hook >> hooks.log"\n')
    turn = interrupted(workspace, "run_command")
    call = next(call for call in turn.status()["calls"] if call["name"] == "run_command")
    key = turn.call_key(call["step"], call["id"])
    saved = turn.results[key]
    assert call["state"] == "settled" and call["shell_completion"] == {
        "effect_sequence": turn.effect_sequences[key], "result_sequence": saved["sequence"],
    }
    result = saved["result"]["result"]
    assert result["returncode"] == returncode and result["timed_out"] == (mode == "timeout")
    shell = call["shell_outcome"]
    assert shell["exit_code"] == returncode and shell["timed_out"] is (mode == "timeout")
    assert "file checked" in result["stdout"]
    if mode == "pipeline":
        assert not (workspace / "bash-env-ran").exists()
        if sys.platform == "linux":
            assert call["resource_usage"]["basis"] == "waited_children"
    if mode == "success":
        record, = turn.output_records()
        _, tail = turn.read_output(record["artifact_id"], record["retained_bytes"] - 5, 5)
        assert tail == b"tail\n"
    elif mode == "nonzero":
        suffix = "AssertionError: résumé ✖\n".encode()
        exact = b"verification start\n" + "é".encode() * 240 + b"\n" + suffix
        assert result["stderr"].endswith(suffix.decode()) and "verification start" in result["stderr"]
        assert len(result["stderr"]) < 164 and "chars omitted" in result["stderr"]
        assert "metric summary: one failure" in result["stdout"]
        record = saved["result"]["output_artifacts"]["stderr"]
        assert record["observed_bytes"] == record["retained_bytes"] == len(exact)
        assert turn.read_output(record["artifact_id"], 0, len(exact))[1] == exact
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
    trace = workspace / "resumed.jsonl"
    code, outcome, _ = run_host(workspace, ["--resume-turn", turn.id, "--trace-file", str(trace)])
    assert code == 0 and outcome["response"] == response
    [summary] = [item for item in outcome["tool_calls"] if item["name"] == "run_command"]
    assert summary == {**shell, "name": "run_command", "approved": True, "ok": returncode == 0}
    from wairu.cli.main import app

    with monkeypatch.context() as local:
        local.chdir(workspace)
        local.setenv("HOME", str(workspace))
        local.setenv("XDG_DATA_HOME", str(workspace / ".local/share"))
        replayed = CliRunner().invoke(app, ["--config", "fixture.toml", "--resume-turn", turn.id,
                                          "--output-format", "jsonl"])
        assert replayed.exit_code == 0, replayed.output
        frames = [json.loads(line) for line in replayed.stdout.splitlines()]
        [frame] = [item for item in frames if item["type"] == "tool.settled" and item["name"] == "run_command"]
        assert frame["replayed"] and frame["executed"] and frame["ok"] is (returncode == 0)
        assert {key: frame[key] for key in shell} == shell
        if mode == "nonzero":
            reference = frame["output_artifacts"]["stderr"]
            assert reference["retained_bytes"] == len(exact) and "head" not in reference and "tail" not in reference
            output = CliRunner().invoke(app, ["turn", "output", turn.id, reference["artifact_id"],
                                             "--offset", str(len(exact) - len(suffix))])
            assert output.exit_code == 0 and b64decode(json.loads(output.stdout)["base64"]) == suffix
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    if mode == "pre-hook":
        assert (workspace / "hooks.log").read_text().splitlines() == ["hook"] * 3
    elif mode == "post-hook":
        assert (workspace / "hooks.log").read_text().splitlines() == ["hook"] * 2
    events = list(turn.journal.replay(turn.workspace, turn.category, turn.id))
    assert sum(event["kind"] == "tool.result" and "shell_completion" in event["body"] for event in events) == 1
    assert any(
        event.get("kind") == "effect.reconciled" and event.get("journal_seq") == saved["sequence"]
        for event in map(json.loads, trace.read_text().splitlines())
    )
    link = select_effect_link(inspect_trace(trace), str(saved["sequence"]))
    detail = format_effect_link(inspect_effect_link(turn.journal, turn.workspace, turn.id, link))
    assert "run_command · Saved shell completion reused" in detail and "file checked" not in detail


@pytest.mark.parametrize("outcome", ["observed", "unknown"])
def test_operator_can_attach_an_observation_and_resume_without_running_the_verifier_twice(workspace, monkeypatch, outcome):
    from wairu.cli.main import app
    from wairu.sessions.turn_recovery import read_turn_recovery

    turn = interrupted(workspace, "shell-before-receipt")
    at = turn.tail
    [effect] = read_turn_recovery(turn.journal, turn.workspace, turn.id)["effects"]
    assert effect["shell_result_allowed"] is True
    assert (workspace / "checks").read_text() == "file checked\n"
    (workspace / f"shell-operator-{outcome}").touch()
    if outcome == "unknown":
        source = ["--unknown", "The file changed but the original exit was not retained."]
    else:
        result_file = workspace / "observed result.json"
        result_file.write_text(json.dumps({"returncode": 0, "stdout": "file checked", "stderr": ""}))
        source = ["--result", str(result_file)]
    with monkeypatch.context() as scoped:
        scoped.chdir(workspace)
        scoped.setenv("HOME", str(workspace))
        cli = CliRunner()
        command = ["turn", "resolve-shell", turn.id, str(effect["sequence"]), *source]
        stale = cli.invoke(app, [*command, "--at", str(at - 1)])
        assert stale.exit_code == 2 and "Turn changed" in stale.output
        first = cli.invoke(app, [*command, "--at", str(at)])
        assert first.exit_code == 0, first.output
        assert json.loads(first.output)["outcome"] == outcome
        assert cli.invoke(app, [*command, "--at", str(at)]).output == first.output
    turn.load()
    observation = turn.status()["calls"][-1]["shell_owner_result"]
    assert observation == {
        "effect_sequence": effect["sequence"], "reviewed_at": at, "result_sequence": at + 1, "outcome": outcome,
    }
    code, payload, stderr = run_host(workspace, ["--resume-turn", turn.id, "--trace-file", "observed.jsonl"])
    assert code == 0, (payload, stderr)
    assert payload["response"] == ("Verified the edit." if outcome == "observed" else "The verifier outcome remains unknown.")
    assert payload["tool_calls"][-1]["ok"] is (outcome == "observed")
    report = inspect_trace(workspace / "observed.jsonl")
    link = select_effect_link(report, str(at + 1))
    detail = inspect_effect_link(turn.journal, turn.workspace, turn.id, link)
    assert "Operator" in detail["disposition"]
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4


def test_shell_receipt_storage_failure_does_not_emit_a_tool_result(workspace):
    code, stopped, _ = run_host(workspace, ["--record-turn", "-p", PROMPT], crash="shell-receipt-error")
    assert code == 1 and stopped["state"] == "outcome_unknown"
    code, reopened, _ = run_host(workspace, ["--resume-turn", stopped["turn_id"]])
    assert code == 1 and reopened["state"] == "outcome_unknown"
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3


@pytest.mark.parametrize("case", ["original", "mixed", "restart", "changed", "tail-restart", "tail-changed"])
def test_compact_file_feedback_resumes_from_a_unicode_column_on_the_same_revision(workspace, case):
    from llmcore.api import LLMCore

    if "required_tool_result_ids" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore required feedback preflight")
    path = workspace / "wide.txt"
    path.write_bytes(("skip this row\r\n" + WIDE_ROW + "\r\nlast row\n").encode())
    (workspace / "file-case").write_text(case)
    flags = ["--record-turn", "-p", PROMPT]
    saved_projection = None
    if case.endswith(("restart", "changed")):
        turn = interrupted(workspace, "feedback.compacted")
        assert turn.rejections == {1: 1} and turn.inflight is None
        saved_projection = turn.compact_feedback[1]
        assert (workspace / "requests").read_text().splitlines() == ["request"]
        if case.endswith("changed"):
            path.write_text("new contents on a different revision\n")
        flags = ["--resume-turn", turn.id]
    code, result, stderr = run_host(workspace, [*flags, "--trace-file", "file-compact.jsonl"])
    assert code == 0 and result["response"] == "Handled the file continuation.", (result, stderr)
    turn = CodingReceipts(SessionJournal(workspace / ".local/share/wairu/journal"), str(workspace), result["turn_id"])
    turn.load()
    assert turn.rejections == {1: 1} and list(turn.compact_feedback[1]) == ["page"]
    if saved_projection is not None:
        assert turn.compact_feedback[1] == saved_projection
    original = turn.results[turn.call_key(0, "page")]["result"]
    assert original["file_page"] and len(original["result"]["lines"][0]) > 35_000
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
    expected_reads = 3 if case == "mixed" else 2
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines"] * expected_reads
    from wairu.sessions.trace import inspect_trace

    trace = workspace / "file-compact.jsonl"
    assert inspect_trace(trace)["counts"]["feedback.compacted"] == 1
    assert "wide.txt" not in trace.read_text()


@pytest.mark.parametrize("case", ["full", "compact", "revoke", "foreign", "restart"])
def test_model_reads_only_settled_shell_output_with_current_turn_authority(workspace, case):
    from llmcore.api import LLMCore

    if "required_tool_result_ids" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore required feedback preflight")
    script = workspace / "verify.py"
    script.write_text(script.read_text() + (
        'import sys\nsys.stdout.flush()\n'
        'sys.stdout.buffer.write(b"x " * 3000 + b"\\xffMID" + b"x " * 3000 + b"tail\\n")\n'
    ))
    opening = ["--record-turn", "-p", PROMPT]
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    if case == "foreign":
        code, previous, _ = run_host(workspace, opening)
        assert code == 0
        original = CodingReceipts(journal, str(workspace), previous["turn_id"])
        original.load()
        (other,) = original.output_records()
        (workspace / "foreign-id").write_text(other["artifact_id"])
        (workspace / "answer.py").write_text("value = 1\n")
        for name in ("checks", "handlers", "requests"):
            (workspace / name).unlink()
    (workspace / "reader-case").write_text(case)
    if case == "restart":
        open_turn = interrupted(workspace, "read_tool_output")
        key = open_turn.call_key(3, "read_tool_output")
        assert key not in open_turn.effects and key not in open_turn.results
        opening = ["--resume-turn", open_turn.id]
    code, completed, _ = run_host(workspace, opening)
    assert code == 0 and completed["response"] == "Inspected shell output."
    turn = CodingReceipts(journal, str(workspace), completed["turn_id"])
    turn.load()
    close = turn.results[turn.call_key(3, "read_tool_output")]["result"]
    assert close["success"] == (case not in {"revoke", "foreign"})
    assert turn.rejections == ({3: 1} if case == "compact" else {})
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 5
    assert (workspace / "checks").read_text() == "file checked\n"
    report = turn.results[turn.call_key(2, "run_command")]["result"]
    assert "truncated" not in report["result"]["stdout"]
    assert report["output_artifacts"]["stdout"]["retained_bytes"] == 12022
    if case == "full" and hasattr(socket, "SO_PEERCRED"):
        asyncio.run(check_companion_shell_output(workspace, turn.id, report["output_artifacts"]["stdout"]))


async def check_companion_shell_output(workspace, turn_id, artifact):
    from tests.integration.test_companion_socket import local_host, ready_socket
    from tests.unit.test_avui_app import run_terminal_case

    viewer = workspace / "viewer"
    viewer.mkdir()
    env = {**os.environ, "HOME": str(viewer), "TERM": "xterm-256color"}
    cli = [sys.executable, "-c", "from wairu.cli.main import main; main()"]
    with TemporaryDirectory(prefix="wairu-sock-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(workspace, workspace, endpoint, "--read-only") as process:
            async with ready_socket(process, endpoint, workspace) as host:
                assert await host.background_question_page(turn_id) == {
                    "questions": [], "foreground": None, "through": 0, "next_after": None,
                }
                index = await host.artifacts("turn", turn_id)
                (row,) = index["artifacts"]
                assert row["state"] == "available" and row["stream"] == "stdout"
                assert row["artifact_id"] == artifact["artifact_id"]
                assert {"head", "tail", "command", "base64"}.isdisjoint(row)
                saved, data = await host.open_artifact(
                    "turn", turn_id, row["artifact_id"], limit=16_384, expected=row["sha256"],
                )
                assert saved["next_offset"] is None
                assert data == b"file checked\n" + b"x " * 3000 + b"\xffMID" + b"x " * 3000 + b"tail\n"
                await asyncio.to_thread(
                    run_terminal_case, [*cli, "turn", "attach", turn_id, "--socket", str(endpoint)], env,
                    [(b"Shared host connected", b"/artifacts\r"), (b"stdout", b"\r"),
                     (b"verified bytes", b"\x1b"), (b"Shared host connected", b"\x11")],
                    cwd=workspace, dimensions=(24, 80), line_input=False,
                )
    assert not (viewer / ".local/share/wairu/journal").exists()


@pytest.mark.parametrize("cut", [None, "attempt.not_sent", "feedback.compacted", "reject"])
def test_spilled_feedback_reduces_once_and_reuses_settled_command(workspace, cut):
    from io import StringIO

    from llmcore.api import LLMCore

    if "required_tool_result_ids" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore required feedback preflight")
    from wairu.cli.headless_jsonl import HeadlessJsonl
    from wairu.sessions.trace import inspect_trace
    from wairu.sessions.trace_export import export_shareable_trace

    (workspace / "feedback-spill").touch()
    script = workspace / "verify.py"
    script.write_text(script.read_text() + 'print("x " * 30000 + "tail")\n')
    flags = ["--record-turn", "-p", PROMPT]
    if cut in {"attempt.not_sent", "feedback.compacted"}:
        open_turn = interrupted(workspace, cut)
        assert open_turn.inflight is None and open_turn.rejections == {3: 1}
        assert bool(open_turn.compact_feedback) == (cut == "feedback.compacted")
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
        flags = ["--resume-turn", open_turn.id]
    elif cut == "reject":
        sentinel = workspace / "reject-compact"
        sentinel.touch()
        code, stopped, _ = run_host(workspace, flags)
        assert code and stopped["state"] == "context_feedback_overflow"
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
        sentinel.unlink()
        flags = ["--resume-turn", stopped["turn_id"]]
    code, completed, stderr = run_host(workspace, [*flags, "--trace-file", "compact.jsonl"])
    assert code == 0 and completed["response"] == "Verified the edit.", (completed, stderr)
    turn = CodingReceipts(SessionJournal(workspace / ".local/share/wairu/journal"), str(workspace), completed["turn_id"])
    turn.load()
    assert turn.rejections == {3: 2 if cut == "reject" else 1}
    output = StringIO()
    stream = HeadlessJsonl(output)
    for event in turn.journal.replay(turn.workspace, turn.category, turn.id):
        stream.receipt(turn.id, event["kind"], event["body"], event["seq"], replayed=True)
    frames = [json.loads(row) for row in output.getvalue().splitlines()]
    launches = {row["at"] for row in frames if row["type"] == "model.started" and row["step"] == 3}
    refusals = [row for row in frames if row["type"] == "model.preflight_refused"]
    assert len(refusals) == turn.rejections[3]
    for row in refusals:
        assert row["step"] == 3 and row["attempt_at"] in launches
        assert row["available_input_tokens"] < row["required_input_tokens"]
    [compacted] = [row for row in frames if row["type"] == "context.feedback_compacted"]
    assert compacted["step"] == 3 and compacted["projected_results"] == 1
    source = turn.results[turn.call_key(2, "run_command")]["result"]
    assert len(source["result"]["stdout"]) > 50000
    assert len(turn.compact_feedback[3]["run_command"]) < 1000
    trace_path = workspace / "compact.jsonl"
    assert inspect_trace(trace_path)["counts"]["feedback.compacted"] == 1
    artifact_id = source["output_artifacts"]["stdout"]["artifact_id"]
    assert artifact_id not in trace_path.read_text()
    portable = workspace / "portable.jsonl"
    export_shareable_trace(trace_path, portable)
    assert "feedback.compacted" in portable.read_text() and artifact_id not in portable.read_text()
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4


def test_native_input_preflight_refusal_stops_a_replayable_turn(workspace):
    from wairu.sessions.turn_recovery import read_turn_recovery

    with (workspace / "fixture.toml").open("a") as profile:
        profile.write('\n[wairu.protocol]\ndirect_input_window_preflight=true\n'
                      '\n[wairu.compaction]\nauto="literal"\nreactive=true\n')
    code, initial, stderr = run_host(workspace, ["--record-turn", "-p", PROMPT])
    assert code == 1 and initial["state"] == "context_recovery_stopped", (initial, stderr)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    turn = CodingReceipts(journal, str(workspace), initial["turn_id"])
    turn.load()
    stop = turn.context_retry_stop
    assert turn.inflight is None and turn.last_context_rejection is None
    assert stop["code"] == "retry_refused" and stop["not_sent"] is True
    assert stop["attempt_sequence"] == turn.provider_attempt["sequence"] < stop["sequence"]
    assert "native retry evidence" in stop["reason"]
    recovery = read_turn_recovery(journal, turn.workspace, turn.id)
    assert recovery["context"]["state"] == "stopped"
    code, resumed, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 1 and resumed["state"] == initial["state"], (resumed, stderr)
    assert not (workspace / "requests").exists()


@pytest.mark.parametrize(("changed", "archived"), [(False, False), (True, False), (True, True)],
                         ids=["current-file", "changed-file", "archived-excerpt"])
def test_compact_search_feedback_replays_without_searching_again(workspace, changed, archived):
    from llmcore.api import LLMCore
    from llmcore.routing.context_manifest import AttemptContextPolicy
    from wairu.sessions.saved_search_reads import valid_search_projection
    from wairu.sessions.trace_timeline import format_timeline, inspect_timeline

    if "required_tool_result_ids" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore required feedback preflight")
    pytest.importorskip("semantiscan")
    with (workspace / "fixture.toml").open("a") as config:
        config.write('\n[wairu.plugins.semantiscan]\nenabled=true\nstrategy="lexical"\ntarget_path="code"\n')
        if archived:
            config.write('\n[wairu.compaction]\nheadless_threshold_bytes=65536\nheadless_reopen_text_reads=true\n')
    (workspace / "search-feedback").touch()
    if archived:
        (workspace / "search-feedback-archive").touch()
    source = workspace / "code"
    source.mkdir()
    for index in range(32):
        (source / f"source_{index:02d}.py").write_text("fixtureMarker " + "payload " * 130 + f"file_{index:02d}\n")

    turn = interrupted(workspace, "feedback.compacted")
    assert turn.rejections == {1: 1} and turn.inflight is None
    projection_sequence = turn.compact_sequences[1]
    original = turn.results[turn.call_key(0, "search")]["result"]["result"]
    assert sum(len(row["content"]) for row in original["results"]) > 15000
    projection = json.loads(turn.compact_feedback[1]["search"])
    assert [row["next_read"] for row in projection["results"]] == [row["next_read"] for row in original["results"]]
    assert len({row["saved_text"] for row in projection["results"] if "saved_text" in row}) == (32 if archived else 0)
    if archived:
        first, second = projection["results"][:2]
        first["saved_text"], second["saved_text"] = second["saved_text"], first["saved_text"]
        swapped = json.dumps(projection, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        saved = turn.results[turn.call_key(0, "search")]["result"]
        assert not valid_search_projection(turn, 0, "search", saved, swapped)
    assert (workspace / "requests").read_text().splitlines() == ["request"]
    if changed:
        (workspace / "search-source-changed").touch()
        Path(original["results"][0]["next_read"]["path"]).write_text("replacement content\n")

    capture = workspace / "search-resume.jsonl"
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id, "--trace-file", str(capture), "--trace-context"])
    expected = "Compared the live revision with the recorded search excerpt." if archived else "Handled the search continuation."
    assert code == 0 and result["response"] == expected, (result, stderr)
    assert (workspace / "handlers").read_text().splitlines() == ["search_code", "read_file_lines"] + ["read_saved_text"] * (2 if archived else 0)
    assert (workspace / "requests").read_text().splitlines() == ["request"] * (5 if archived else 3)
    if archived:
        turn.load()
        [page] = turn.saved_text_pages.values()
        assert page["source_result_sequence"] == turn.result_sequences[turn.call_key(0, "search")]
        assert page["feedback_compacted_sequence"] == projection_sequence
        read = turn.results[turn.call_key(3, "archived-excerpt")]["result"]["result"]
        hit = original["results"][0]
        assert read["data"] == hit["content"] and read["excerpt_revision"] == hit["excerpt_revision"]
        assert read["revision"] == hit["file_revision"] and read["path"] == hit["file_path"]
        assert "replacement content" in Path(hit["next_read"]["path"]).read_text()
    timeline = inspect_timeline([capture], journal=turn.journal, workspace=turn.workspace)
    [request] = [obs for event in timeline["events"] if event.get("step") == 1 and event["kind"] == "attempt.started"
                 for obs in event.get("observed_in", ())]
    basis = request["feedback_basis"]
    assert basis["status"] == "verified" and basis["count"] == 1
    [source] = basis["selection"]
    assert source["result_sequence"] == turn.result_sequences[turn.call_key(0, "search")]
    assert source["projection_sequence"] == projection_sequence
    search = source["search"]
    assert search["recorded_excerpts"] == len(original["results"])
    assert search["submitted_excerpts"] == 0 and search["revision_pinned_references"] == len(original["results"])
    assert search.get("archived_excerpts", 0) == (32 if archived else 0)
    [route] = request["routes"]
    if hasattr(AttemptContextPolicy, "feedback_probes"):
        [feedback] = route["prepared_feedback"]["selection"]
        assert feedback["status"] == "matched" and feedback["request_position"] < feedback["position"]
        assert feedback["search"]["prepared_excerpts"] == 0
        assert all(hit["prepared"] == "revision_reference" for hit in feedback["search"]["hits"])
        assert "revision-pinned references" in format_timeline(timeline)
    else:
        assert route["prepared_feedback"] == {"status": "producer_evidence_unavailable"}
    assert all(marker not in capture.read_text() for marker in ("fixtureMarker", "source_00.py", "replacement content"))
    assert all(marker not in json.dumps(timeline) for marker in ("fixtureMarker", "source_00.py", "replacement content"))


def test_search_feedback_trace_matches_an_unmodified_excerpt(workspace):
    from llmcore.routing.context_manifest import AttemptContextPolicy

    from wairu.sessions.trace_timeline import inspect_timeline

    if not hasattr(AttemptContextPolicy, "feedback_probes"):
        pytest.skip("requires llmcore prepared feedback probes")
    pytest.importorskip("semantiscan")
    with (workspace / "fixture.toml").open("a") as config:
        config.write('\n[wairu.plugins.semantiscan]\nenabled=true\nstrategy="lexical"\ntarget_path="code"\n')
    (workspace / "search-feedback").touch()
    (workspace / "search-feedback-full").touch()
    (workspace / "code").mkdir()
    (workspace / "code" / "private_fixture.py").write_text("fixtureMarker payload\n")
    capture = workspace / "search.jsonl"
    code, result, stderr = run_host(workspace, ["--record-turn", "-p", PROMPT, "--trace-context", "--trace-file", str(capture)])
    assert code == 0 and result["response"] == "Read the exact search excerpt.", (result, stderr)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    timeline = inspect_timeline([capture], journal=journal, workspace=str(workspace))
    [prepared] = [item for event in timeline["events"] for observation in event.get("observed_in", ())
                  for route in observation.get("routes", ()) for item in route.get("prepared_feedback", {}).get("selection", ())]
    assert prepared["status"] == "matched" and "projection_sequence" not in prepared
    assert prepared["search"]["prepared_excerpts"] == 1
    assert prepared["search"]["hits"] == [{"ordinal": 1, "lines": [1, 1], "submitted": "excerpt", "prepared": "excerpt"}]
    assert all(secret not in json.dumps(timeline) for secret in ("fixtureMarker payload", "private_fixture.py"))


@pytest.mark.parametrize("strategy", ["lexical", "regex", "auto", "changed-scope", "hybrid"])
def test_resume_interrupted_native_code_search(workspace, strategy):
    from wairu.sessions.turn_recovery import read_turn_recovery

    pytest.importorskip("semantiscan")
    config = workspace / "fixture.toml"
    effective = "lexical" if strategy == "changed-scope" else strategy
    original = config.read_text() + (
        f'\n[wairu.plugins.semantiscan]\nenabled=true\nstrategy="{effective}"\ntarget_path="code"\n'
    )
    config.write_text(original)
    (workspace / "search-feedback").touch()
    (workspace / "search-feedback-full").touch()
    source = workspace / "code"
    source.mkdir()
    (source / "fixture.py").write_text("fixtureMarker payload before\n")

    turn = interrupted(workspace, "search_code")
    assert not turn.results
    key = turn.call_key(0, "search")
    effect = turn.effect_sequences[key]
    assert (workspace / "handlers").read_text().splitlines() == ["search_code"]
    assert (workspace / "requests").read_text().splitlines() == ["request"]
    command = ["--resume-turn", turn.id]
    if strategy == "changed-scope":
        other = workspace / "other"
        saved = workspace / "original-code"
        other.mkdir()
        source.rename(saved)
        source.symlink_to(other, target_is_directory=True)
        code, result, _ = run_host(workspace, command)
        assert (code, result["state"]) == (1, "code_search_scope_changed")
        assert (workspace / "handlers").read_text().splitlines() == ["search_code"]
        assert (workspace / "requests").read_text().splitlines() == ["request"]
        source.unlink()
        saved.rename(source)

    # The initial scan has no saved result. Read current bytes under the same scope.
    (source / "fixture.py").write_text("fixtureMarker payload after\n")
    recovery = read_turn_recovery(turn.journal, turn.workspace, turn.id)
    [pending] = recovery["effects"]
    code, result, stderr = run_host(workspace, command)
    turn.load()
    assert turn.effect_sequences[key] == effect
    if strategy == "hybrid":
        assert (code, result["state"]) == (1, "outcome_unknown")
        assert not pending.get("repeatable_local_search") and not turn.results
        assert (workspace / "handlers").read_text().splitlines() == ["search_code"]
        assert (workspace / "requests").read_text().splitlines() == ["request"]
        return
    assert code == 0 and result["response"] == "Read the exact search excerpt.", (result, stderr)
    assert pending["repeatable_local_search"] is True and pending["sequence"] == effect
    [hit] = turn.results[key]["result"]["result"]["results"]
    assert hit["content"] == "fixtureMarker payload after"
    assert (workspace / "handlers").read_text().splitlines() == ["search_code", "search_code"]
    assert (workspace / "requests").read_text().splitlines() == ["request", "request"]


@pytest.mark.parametrize("case", ["stable", "limit", "target", "roots", "substitute", "unbounded"])
def test_resume_an_interrupted_whole_file_read(workspace, case):
    from wairu.sessions.turn_recovery import read_turn_recovery

    (workspace / "text-reads").write_text(f"recovery-{case}")
    source = workspace / "sources" / "private.txt"
    source.parent.mkdir()
    source.write_text("before\n")
    config = workspace / "fixture.toml"
    original = config.read_text() + (
        f"max_read_size={-1 if case == 'unbounded' else 512}\npair_whole_file_read_receipts=false\n"
    )
    if case == "roots":
        for directory in ("extra", "alternate"):
            (workspace / directory).mkdir()
        (workspace / "read-root").symlink_to("extra", target_is_directory=True)
        original = original.replace('allowed_dirs=["."]\nmax_read_size', 'allowed_dirs=["sources", "read-root"]\nmax_read_size')
    config.write_text(original)

    turn = interrupted(workspace, "read_file")
    key = turn.call_key(0, "whole-read")
    effect = turn.effect_sequences[key]
    assert not turn.results
    recovery = read_turn_recovery(turn.journal, turn.workspace, turn.id)
    [pending] = recovery["effects"]
    command = ["--resume-turn", turn.id]

    def assert_no_resend():
        assert (workspace / "handlers").read_text().splitlines() == ["read_file"]
        assert (workspace / "requests").read_text().splitlines() == ["request"]
        turn.load()
        assert not turn.results and turn.effect_sequences == {key: effect}

    if case in {"substitute", "unbounded"}:
        code, result, _ = run_host(workspace, command)
        assert (code, result["state"]) == (1, "outcome_unknown")
        assert not pending.get("repeatable_whole_file_read")
        assert_no_resend()
        return

    if case in {"limit", "target", "roots"}:
        other = source.with_name("alternate.txt")
        if case == "target":
            source.rename(other)
            source.symlink_to(other.name)
        elif case == "limit":
            config.write_text(original.replace("max_read_size=512", "max_read_size=16"))
        else:
            (workspace / "read-root").unlink()
            (workspace / "read-root").symlink_to("alternate", target_is_directory=True)
        code, result, _ = run_host(workspace, command)
        assert (code, result["state"]) == (1, "contract_changed" if case == "limit" else "whole_file_scope_changed")
        assert_no_resend()
        if case == "target":
            source.unlink()
            other.rename(source)
        elif case == "limit":
            config.write_text(original)
        else:
            (workspace / "read-root").unlink()
            (workspace / "read-root").symlink_to("extra", target_is_directory=True)

    source.write_text("after\n")
    code, result, stderr = run_host(workspace, command)
    assert code == 0 and result["response"] == "Read the recovered source.", (result, stderr)
    assert pending["repeatable_whole_file_read"] is True and pending["sequence"] == effect
    turn.load()
    assert turn.effect_sequences == {key: effect} and list(turn.results) == [key]
    assert turn.results[key]["result"]["result"]["content"] == "after\n"
    source.unlink()
    assert run_host(workspace, command)[:2] == (code, result)
    assert (workspace / "handlers").read_text().splitlines() == ["read_file", "read_file"]
    assert (workspace / "requests").read_text().splitlines() == ["request", "request"]


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("revisioned", [False, True])
def test_resume_a_paired_whole_file_read(workspace, committed, revisioned):
    (workspace / "text-reads").write_text("recovery-revisioned" if revisioned else "recovery-paired")
    profile = workspace / "fixture.toml"
    settings = profile.read_text() + "\n[wairu.protocol]\n"
    profile.write_text(settings + f"revisioned_file_reads={str(revisioned).lower()}\n")
    source = workspace / "sources" / "private.txt"
    source.parent.mkdir()
    source.write_text("after\n" if committed else "before\n")
    turn = interrupted(workspace, "paired-read-result" if committed else "read_file")
    assert turn.status().get("revisioned_file_reads", False) is revisioned
    key = turn.call_key(0, "whole-read")
    if committed:
        assert turn.result_sequences[key] == turn.effect_sequences[key] + 1
    else:
        assert not turn.effects and not turn.results
        source.write_text("after\n")

    profile.write_text(settings + f"revisioned_file_reads={str(not revisioned).lower()}\n")
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Read the recovered source.", (result, stderr)
    turn.load()
    assert turn.result_sequences[key] == turn.effect_sequences[key] + 1
    payload = turn.results[key]["result"]["result"]
    assert payload["content"] == "after\n" and ("revision" in payload) is revisioned
    assert (workspace / "requests").read_text().splitlines() == ["request", "request"]
    assert (workspace / "handlers").read_text().splitlines() == ["read_file"] * (1 if committed else 2)


def test_resume_context_refusal_reuses_completed_patch_without_another_provider_send(workspace):
    from llmcore.api import LLMCore

    if "required_tool_result_ids" not in inspect.signature(LLMCore.chat).parameters:
        pytest.skip("requires llmcore required feedback preflight")
    sentinel = workspace / "feedback-small"
    sentinel.touch()
    (workspace / "reuse-ids").touch()
    code, paused, _ = run_host(workspace, ["--record-turn", "-p", PROMPT, "--trace-file", "first.jsonl"])
    assert code != 0 and paused["state"] == "context_feedback_overflow"
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert (workspace / "requests").read_text().splitlines() == ["request", "request"]
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file"]
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    turn = CodingReceipts(journal, str(workspace), paused["turn_id"])
    turn.load()
    assert turn.inflight is None and turn.rejections == {2: 1}
    assert turn.status()["last_context_preflight"]["step"] == 2
    from wairu.sessions.trace import format_trace, inspect_trace

    trace = inspect_trace(workspace / "first.jsonl")
    [denied] = [a for a in trace["provider_attempts"]
                if "required_input_tokens" in a]
    assert denied["phases"] == ["resolved", "finished"]
    assert denied["required_input_tokens"] > denied["available_input_tokens"]
    assert "Required feedback preflight" in format_trace(trace)
    code, again, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code != 0 and again["state"] == "context_feedback_overflow"
    assert (workspace / "requests").read_text().splitlines() == ["request", "request"]
    sentinel.unlink()
    code, done, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and "Verified the edit." in done["response"]
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "checks").read_text() == "file checked\n"
    reloaded = CodingReceipts(journal, str(workspace), turn.id)
    reloaded.load()
    assert reloaded.rejections == {2: 2} and reloaded.closed is not None


@pytest.mark.parametrize("memory_mode", ["disabled", "selected", "empty"])
def test_resume_keeps_headless_prompt_saved_before_the_first_provider_call(workspace, memory_mode):
    from llmcore.routing.context_manifest import AttemptContextPolicy

    from tests.unit.test_grimoire_runtime import _scaffold_user_repo, _write_spell
    from wairu.long_term_memory import LongTermMemory, LongTermMemoryConfig
    from wairu.sessions.headless_prompt import BASE_SPELL, HEADLESS_PROMPT_EVENT, validate_headless_prompt
    from wairu.sessions.trace_timeline import inspect_timeline

    overlay = _scaffold_user_repo(workspace)
    original = "Frozen opening instructions from the private test overlay."
    _write_spell(overlay, BASE_SPELL, original, role="SYSTEM")
    with (workspace / "fixture.toml").open("a") as profile:
        profile.write(f'\n[wairu.grimoire]\nuser_repo_path={json.dumps(str(overlay))}\n')
    database = workspace / "memories.sqlite"
    memory_settings = {"scope": "project", "owner": "maintainer", "purpose": "coding", "recall_top_k": 1}
    memory_text = "Read the file and run the verifier using the saved project procedure."
    substitute = "Read the file and run the verifier using the later project procedure."
    foreign = "Read the file and run the verifier using the foreign workspace procedure."

    async def update_memory(change=None):
        store = metastore.SqliteMetaStore(str(database))
        await store.ensure_schema()
        service = memory_service.MemoryService(meta_store=store)
        try:
            scoped = LongTermMemory(service, scope=LongTermMemoryConfig.from_section(memory_settings).resolved_scope(workspace))
            if change == "init":
                await LongTermMemory(service, namespace=scoped.namespace).store(foreign, importance=1)
                if memory_mode == "selected":
                    return (await scoped.store(memory_text, importance=1))["id"]
            elif change == "replace":
                if saved_id:
                    assert await scoped.forget(saved_id)
                await scoped.store(substitute, importance=1)
            return len(await store.get_events(event_type="memory_searched"))
        finally:
            await store.close()

    if memory_mode != "disabled":
        metastore = pytest.importorskip("semantiscan.metastore.sqlite_store")
        memory_service = pytest.importorskip("semantiscan.memory.service")
        with (workspace / "fixture.toml").open("a") as profile:
            profile.write('\n[wairu.memory]\nlong_term=true\nscope="project"\nowner="maintainer"\n'
                          'purpose="coding"\nrecall_top_k=1\n[wairu.memory.metastore]\nbackend="sqlite"\n'
                          f"sqlite_path={json.dumps(str(database))}\n")
        saved_id = asyncio.run(update_memory("init"))
        if memory_mode == "empty":
            saved_id = None
        code, preview, stderr = run_host(workspace, ["--record-turn", "--preview-context", "-p", PROMPT])
        assert code == 0, (preview, stderr)
        from semantiscan.memory import factory

        expected = ({"basis": "sqlite_lexical", "selected_items": int(saved_id is not None),
                     "placement": "system_prompt" if saved_id else None}
                    if hasattr(factory, "preview_sqlite_memory")
                    else {"basis": "unavailable", "selected_items": 0, "placement": None})
        assert preview["memory_recall_preview"] == expected
        assert memory_text not in json.dumps(preview)
        assert asyncio.run(update_memory()) == 0

    turn = interrupted(workspace, HEADLESS_PROMPT_EVENT)
    assert turn.headless_prompt["spells"]["base"]["text"] == original
    assert turn.provider_attempt is None and not (workspace / "requests").exists()
    opened = turn.headless_prompt_sequence
    if memory_mode == "disabled":
        assert turn.headless_prompt["version"] == 3 and "memory_recall_status" not in turn.status()
    else:
        assert turn.headless_prompt["version"] == 4
        assert foreign not in turn.headless_prompt["memory_text"]
        assert turn.status()["memory_recall_status"] == ("prepared" if saved_id else "no_matches")
        observation = turn.status()["memory_recall"]
        assert [row["id"] for row in observation["items"]] == ([saved_id] if saved_id else [])
        if saved_id:
            assert memory_text in turn.headless_prompt["memory_text"]
            assert observation["placement"]["slot"] == "system_prompt"
            forged = {**turn.headless_prompt, "memory_text": turn.headless_prompt["memory_text"].replace(memory_text, substitute)}
            with pytest.raises(ValueError, match="Invalid recorded memory recall"):
                validate_headless_prompt(forged, version=4, query=PROMPT, required_check=False, structured=False)
        else:
            assert not turn.headless_prompt["memory_text"] and observation["placement"] is None
        assert asyncio.run(update_memory("replace")) == 1
    _write_spell(overlay, BASE_SPELL, "Later revision for new turns only.", role="SYSTEM")
    capture = workspace / "frozen-prompt.jsonl"
    code, response, stderr = run_host(workspace, ["--resume-turn", turn.id, "--trace-context", "--trace-file", str(capture)])
    assert code == 0 and response["response"] == "Verified the edit.", (response, stderr)
    turn.load()
    assert turn.headless_prompt_sequence == opened and turn.headless_prompt["spells"]["base"]["text"] == original
    timeline = inspect_timeline([capture], journal=turn.journal, workspace=turn.workspace)
    starts = [observation for row in timeline["events"] if row["kind"] == "attempt.started"
              for observation in row.get("observed_in", ())]
    assert len(starts) == 4 and all(row["headless_prompt_sequence"] == opened for row in starts)
    if hasattr(AttemptContextPolicy, "text_probe"):
        assert all(route["prepared_system"]["status"] == "matched" for row in starts for route in row["routes"])
    assert original not in capture.read_text() and original not in json.dumps(timeline)
    if memory_mode != "disabled":
        assert turn.status()["memory_recall"] == observation
        assert substitute not in turn.headless_prompt["memory_text"]
        assert memory_text not in json.dumps(turn.status()) and memory_text not in capture.read_text()
        assert memory_text not in json.dumps(timeline)
        assert asyncio.run(update_memory()) == 1


@pytest.mark.parametrize("fallback", [False, True], ids=["journal-images", "fallback-snapshot"])
def test_single_edit_recovery_preserves_an_independent_matching_write(workspace, fallback):
    from wairu.plugins.workspace import resolve_workspace_path
    from wairu.sessions.turn_diff import read_turn_diff
    from wairu.sessions.undo import UndoManager

    if fallback:
        (workspace / "legacy-undo-snapshot").touch()
    turn = interrupted(workspace, "single-before-publication")
    target = workspace / "answer.py"
    assert target.read_bytes() == b"value = 1\n"
    target.write_bytes(b"value = 2\n")
    mtime = target.stat().st_mtime_ns
    (workspace / "independent-native-write").touch()
    undo = UndoManager(workspace, journal=turn.journal)

    def resolve(tool):
        assert tool == "patch_file"
        return lambda path, *, write: resolve_workspace_path(path, [str(workspace)])

    if fallback:
        assert undo.list_snapshots()
    assert not undo.undo_last(resolve_single=resolve).ok and target.stat().st_mtime_ns == mtime
    trace = workspace / "publication.jsonl"
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id, "--trace-file", str(trace)])
    assert code == 0 and result["response"] == "Kept the independent file change.", stderr
    turn.load()
    key = turn.call_key(1, "patch_file")
    assert turn.results[key]["result"]["error_code"] == "publication_unconfirmed"
    assert not (workspace / "checks").exists() and not list(workspace.glob(".wairu-patch-*"))
    diff = read_turn_diff(turn.journal, turn.workspace, turn.id)["selected"]
    assert diff["state"] == "publication unconfirmed" and not diff["single_file_undo"]
    link = select_effect_link(inspect_trace(trace), str(turn.result_sequences[key]))
    assert inspect_effect_link(turn.journal, turn.workspace, turn.id, link)["disposition"] == "Single-file publication unconfirmed"
    assert not undo.undo_last(resolve_single=resolve).ok
    assert target.read_bytes() == b"value = 2\n" and target.stat().st_mtime_ns == mtime


def test_fallback_snapshot_restores_a_confirmed_single_file_publication(workspace):
    from wairu.sessions.undo import UndoManager

    (workspace / "legacy-undo-snapshot").touch()
    turn = interrupted(workspace, "patch_file")
    undo = UndoManager(workspace, journal=turn.journal)
    target = workspace / "answer.py"
    assert undo.list_snapshots() and not undo.undo_last().ok
    assert target.read_bytes() == b"value = 2\n"
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Verified the edit.", stderr
    assert undo.undo_last().ok and target.read_bytes() == b"value = 1\n"


def test_single_edit_recovers_original_bytes_and_accepts_a_fresh_repair(workspace):
    from wairu.sessions.turn_diff import read_turn_diff

    turn = interrupted(workspace, "single-before-publication")
    target = workspace / "answer.py"
    assert target.read_bytes() == b"value = 1\n"
    (workspace / "interrupted-before-publication").touch()
    trace = workspace / "preimage.jsonl"
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id, "--trace-file", str(trace)])
    assert code == 0 and result["response"] == "Applied the newly reviewed edit.", (result, stderr)
    turn.load()
    original = turn.call_key(1, "patch_file")
    repair = turn.call_key(3, "repair-unpublished")
    assert turn.results[original]["result"]["error_code"] == "pre_image_observed"
    assert turn.results[repair]["result"]["success"] and turn.approvals[repair]["approved"]
    selected = read_turn_diff(turn.journal, turn.workspace, turn.id, operation=1)["selected"]
    assert selected["state"] == "pre-image observed" and not selected["single_file_undo"]
    link = select_effect_link(inspect_trace(trace), str(turn.result_sequences[original]))
    assert inspect_effect_link(turn.journal, turn.workspace, turn.id, link)["disposition"] == "Approved pre-image observed"
    assert not list(workspace.glob(".wairu-patch-*")) and target.read_bytes() == b"value = 2\n"


@pytest.mark.parametrize("legacy_feedback", [False, True])
def test_recover_edit_then_verify_once_and_replay_without_a_provider(workspace, legacy_feedback):
    from wairu.sessions.tool_outcomes import DEFAULT_TOOL_ROUNDS

    # Version 1 used the ordinary Lite default and had no saved round-limit field.
    launch_options = ("--max-tool-rounds", str(DEFAULT_TOOL_ROUNDS)) if legacy_feedback else ()
    turn = interrupted(workspace, "patch_file", legacy_feedback=legacy_feedback, launch_options=launch_options)
    if legacy_feedback:
        assert turn.opened["version"] == 1
        assert set(turn.opened) == {"version", "prompt", "attachments", "binding"}
    assert turn.status()["calls"][-1]["state"] == "started"
    assert (workspace / "answer.py").read_text() == "value = 2\n"
    assert not (workspace / "checks").exists()
    with turn.claim(), pytest.raises(ValueError, match="Another coordinator"):
        with CodingReceipts(turn.journal, turn.workspace, turn.id).claim():
            pytest.fail("second coordinator admitted")
    code, payload, stderr = run_host(
        workspace, ["--resume-turn", turn.id, "--trace-file", "resume.jsonl"]
    )
    assert code == 0, (payload, stderr)
    assert payload["response"] == "Verified the edit."
    assert payload["session_id"] == f"headless-{turn.id}"
    assert [c["name"] for c in payload["tool_calls"]] == [
        "read_file_lines",
        "patch_file",
        "run_command",
    ]
    assert all(c["ok"] for c in payload["tool_calls"])
    assert payload["tool_calls"][1]["recovery"] == "post_image_observed"
    assert run_host(workspace, ["--resume-turn", turn.id, "--trace-file", "closed.jsonl"])[:2] == (
        0,
        payload,
    )
    trace = workspace / "resume.jsonl"
    assert inspect_trace(trace)["turn_id"] == turn.id
    (row,) = [
        e
        for e in map(json.loads, trace.read_text().splitlines())
        if e["kind"] == "effect.reconciled"
    ]
    original = turn.journal.events(
        turn.workspace, turn.category, turn.id, after=row["journal_seq"] - 1, limit=1
    )[0]
    assert (
        original["kind"] == "tool.result" and original["body"]["result"]["call_id"] == "patch_file"
    )
    link = select_effect_link(inspect_trace(trace), str(row["journal_seq"]))
    detail = format_effect_link(inspect_effect_link(turn.journal, turn.workspace, turn.id, link))
    assert "patch_file · Approved post-image observed" in detail and "answer.py" not in detail
    assert not any(private in trace.read_text() for private in [PROMPT, "answer.py", "value ="])
    replay = inspect_trace(workspace / "closed.jsonl")
    assert replay["turn_id"] == turn.id and replay["counts"] == {
        "run.started": 1,
        "turn.replayed": 1,
        "run.closed": 1,
    }
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]
    assert (workspace / "handlers").read_text().splitlines() == [
        "read_file_lines",
        "patch_file",
        "run_command",
    ]
    assert len((workspace / "requests").read_text().splitlines()) == 4
    turn.load()
    assert turn.results[turn.call_key(1, "patch_file")]["result"]["result"]["recovery"] == "post_image_observed"
    assert turn.closed == payload
    if not legacy_feedback:
        from wairu.plugins.workspace import resolve_workspace_path
        from wairu.sessions.turn_undo import undo_recorded_patch

        def resolve(path, *, write):
            return resolve_workspace_path(path, [str(workspace)])

        target = workspace / "answer.py"
        preview = undo_recorded_patch(turn.journal, workspace, turn.id, resolve, operation=1)
        assert (preview["tool"], preview["state"]) == ("patch_file", "ready")
        assert "+value = 1" in preview["diff"]
        target.write_text("value = 3\n")
        changed = undo_recorded_patch(
            turn.journal, workspace, turn.id, resolve, operation=1, expected=preview["digest"],
        )
        assert changed["state"] == "changed" and target.read_text() == "value = 3\n"
        target.write_text("value = 2\n")
        applied = undo_recorded_patch(
            turn.journal, workspace, turn.id, resolve, operation=1, expected=preview["digest"],
        )
        assert applied["state"] == "applied" and target.read_text() == "value = 1\n"


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize(("cut", "observe"), [
    ("shell-before-receipt", True),
    ("check-result", True),
    ("check-finish", True),
    ("check-result", False),
])
def test_required_check_cannot_deliver_a_changed_implicitly_tracked_edit(workspace, cut, observe):
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED, required_check_report

    (workspace / "finish-after-check").write_text("passed")
    verifier = workspace / "verify.py"
    verifier.write_text(
        'with open("verifier-attempts", "a") as attempts: attempts.write("started\\n")\n' + verifier.read_text()
    )
    profile = workspace / "fixture.toml"
    original = profile.read_text() + "\n[wairu.protocol]\nfinish_after_check=true\n"
    profile.write_text(original + f"observe_required_check_edits={'true' if observe else 'false'}\n")
    flags = ["--require-check", shlex.join([sys.executable, "verify.py"]), "--reserve-check-round", "--max-tool-rounds", "8"]
    turn = interrupted(workspace, cut, launch_options=flags)
    assert "required_edit_paths" not in turn.opened
    assert (workspace / "checks").read_text() == "file checked\n"
    target = workspace / "answer.py"
    target.write_text("value = 3\n")
    profile.write_text(original + f"observe_required_check_edits={'false' if observe else 'true'}\n")
    if cut in {"shell-before-receipt", "check-result"} and observe:
        (workspace / "finish-after-check").write_text("superseded")
    elif observe:
        (workspace / "finish-after-check").write_text("stale-summary")

    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == (EXIT_REQUIRED_CHECK_FAILED if observe else 0), (result, stderr)
    check = result["required_check"]
    assert check["status"] == ("superseded" if observe else "passed") and check["exit_code"] == 0
    if observe:
        assert check["unconfirmed_edit_inputs"] == ["answer.py"]
        assert result["response"] == "The required check no longer covers this edit."
    if cut == "check-finish" and observe:
        [observation] = result["required_check_final_inputs"]
        assert observation["path"] == "answer.py" and observation["state"] == "diverged"
    else:
        assert "required_check_final_inputs" not in result
    if cut in {"shell-before-receipt", "check-result"} and observe:
        assert (workspace / "superseded-feedback").read_text().splitlines() == ["unconfirmed approved edits"]
    assert target.read_text() == "value = 3\n" and (workspace / "checks").read_text() == "file checked\n"
    requests = (workspace / "requests").read_text()
    assert requests.splitlines() == ["request"] * 4
    target.write_text("value = 2\n")
    assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    assert (workspace / "requests").read_text() == requests
    assert (workspace / "verifier-attempts").read_text() == "started\n"
    turn.load()
    assert required_check_report(turn) == check


@pytest.mark.parametrize("cut_after_drift,finish,reserved", [
    pytest.param(False, True, True, id="auto-finish"),
    pytest.param(True, True, True, id="auto-finish-second-cut"),
    pytest.param(False, False, True, id="finish-opt-out"),
    pytest.param(False, False, False, id="no-reservation"),
])
def test_recover_a_repairable_edit_changed_after_a_passing_check(workspace, cut_after_drift, finish, reserved):
    (workspace / "finish-after-check").write_text("repair-drift" if finish else "repair-drift-continue")
    profile = workspace / "fixture.toml"
    with profile.open("a") as config:
        config.write(f"\n[wairu.protocol]\nfinish_after_check={str(finish).lower()}\n"
                     f"reserve_check_after_required_edits={str(reserved).lower()}\n")
    turn = interrupted(workspace, "check-result", launch_options=[
        "--require-edit", "answer.py", "--require-check", shlex.join([sys.executable, "verify.py"]),
        "--max-tool-rounds", "8",
    ])
    assert turn.check_round_reserved is reserved
    before = turn.status()["required_check"]
    assert before["status"] == "passed" and turn.check_finish is None
    target = workspace / "answer.py"
    target.write_text("value = 3\n")
    resume = ["--resume-turn", turn.id]
    if cut_after_drift:
        run_host(workspace, resume, crash="check.repair_needed")
        turn.load()
        pending = turn.status()["required_check"]
        assert pending["status"] == "superseded" and pending["result_sequence"] == before["result_sequence"]
        assert pending["unconfirmed_edit_inputs"] == ["answer.py"] and turn.inflight is None
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
        from wairu.sessions.trace_timeline import project_coding_timeline

        events = turn.journal.events(str(workspace), "coding", turn.id)
        entries, _, _ = project_coding_timeline(events)
        [repair] = [entry for entry in entries.values() if entry["kind"] == "check.repair_needed"]
        assert repair["result_sequence"] == before["result_sequence"] and repair["unconfirmed_edit_count"] == 1
        assert "answer.py" not in str(repair)

        [receipt] = [event for event in events if event["kind"] == "check.repair_needed"]
        with turn.journal.transaction() as db:
            turn.load_in(db, through=receipt["seq"] - 1)
        with pytest.raises(ValueError, match="current passing result"):
            turn._apply(receipt["kind"], {**receipt["body"], "result_sequence": before["result_sequence"] + 1},
                        receipt["seq"])
    code, result, stderr = run_host(workspace, resume)
    assert code == 0, (result, stderr)
    assert result["response"] == "Repaired and verified the candidate."
    assert result["required_check"]["status"] == "passed"
    assert result["required_check"]["result_sequence"] > before["result_sequence"]
    assert result["required_edits"]["status"] == "passed"
    turn.load()
    if finish:
        assert turn.check_finish["step"] == 6
    else:
        assert turn.check_finish is None
    assert (workspace / "checks").read_text().splitlines() == ["file checked"] * 2
    assert target.read_text() == "value = 2\n"
    assert (workspace / "handlers").read_text().splitlines() == [
        "read_file_lines", "patch_file", "run_command", "read_file_lines", "patch_file", "run_command",
    ]
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 7
    assert run_host(workspace, resume)[:2] == (code, result)
    assert (workspace / "checks").read_text().splitlines() == ["file checked"] * 2


@pytest.mark.parametrize("reserved", [False, True])
def test_last_tool_round_warns_about_changed_verifier_inputs_without_early_finish(workspace, reserved):
    from wairu.sessions.required_check import EXIT_REQUIRED_CHECK_FAILED

    flags = ["--require-check", shlex.join([sys.executable, "verify.py"]), "--max-tool-rounds", "3"]
    if reserved:
        flags.append("--reserve-check-round")
        (workspace / "check-reminder").write_text("resume")
    turn = interrupted(workspace, "check-result", launch_options=flags)
    assert turn.check_finish is None and turn.check_reminder_step == (2 if reserved else None)
    (workspace / "answer.py").unlink()
    (workspace / "finish-after-check").write_text("stale-summary")
    code, result, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == EXIT_REQUIRED_CHECK_FAILED, (result, stderr)
    assert result["tool_round_limit_reached"] == 3
    assert result["response"] == "The required check no longer covers this edit."
    assert result["required_check"]["unconfirmed_edit_inputs"] == ["answer.py"]
    assert (workspace / "checks").read_text() == "file checked\n"
    assert not (workspace / "answer.py").exists()
    turn.load()
    assert turn.closed == result and turn.check_finish is None


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize("second_cut", ["provider-verifier", "response-saved/3"])
def test_reopen_superseded_summary_keeps_its_input_and_rechecks_at_close(workspace, second_cut):
    (workspace / "finish-after-check").write_text("stale-summary")
    turn = interrupted(workspace, "check-finish", launch_options=[
        "--require-edit", "answer.py", "--require-check", shlex.join([sys.executable, "verify.py"]),
        "--max-tool-rounds", "8",
    ])
    target = workspace / "answer.py"
    target.write_text("value = 1\n")
    resume = ["--resume-turn", turn.id]
    run_host(workspace, resume, crash=second_cut)
    turn.load()
    [image] = turn.provider_attempt["check_summary_inputs"]
    assert image == {"path": "answer.py", "state": "before",
                     "result_sequence": turn.result_sequences[turn.call_key(1, "patch_file")]}
    assert turn.status()["required_check"]["status"] == "superseded"
    assert turn.inflight == turn.check_finish["step"] == 3

    # A resend must reconstruct the warning even though the approved bytes are back.
    target.write_text("value = 2\n")
    resend = second_cut == "provider-verifier"
    if resend:
        resume.extend(["--retry-provider-at", str(turn.tail)])
    code, result, stderr = run_host(workspace, resume)
    assert code == 0, (result, stderr)
    assert result["response"] == "The required check no longer covers this edit."
    assert result["required_check"]["status"] == result["required_edits"]["status"] == "passed"
    assert result["required_check"]["reconfirmed_edit_inputs"] == ["answer.py"]
    assert "matched again at close" in stderr and "The check was not repeated" in stderr
    assert result["required_check"]["result_sequence"] == turn.check_finish["result_sequence"]
    assert result["required_check_final_inputs"] == [{**image, "state": "after"}]
    turn.load()
    assert turn.check_summary_inputs == [image]
    assert turn.closed == result
    assert (workspace / "requests").read_text().splitlines() == ["request"] * (4 + int(resend))
    assert (workspace / "checks").read_text() == "file checked\n"
    if resend:
        attempts = [row for row in turn.journal.replay(turn.workspace, turn.category, turn.id)
                    if row["kind"] == "attempt.started" and row["body"]["step"] == 3]
        first, retry = attempts
        assert first["body"]["check_summary_inputs"] == retry["body"]["check_summary_inputs"] == [image]
        # Corrupt copies in memory. A different edit, a clean image and a changed retry must all fail replay.
        for attempt, change, reason in [
            (first, {"result_sequence": image["result_sequence"] + 1}, "native edit receipts"),
            (first, {"state": "after"}, "superseded verifier"),
            (retry, {"state": "diverged"}, "retry changed"),
        ]:
            with turn.journal.transaction() as db:
                turn.load_in(db, through=attempt["seq"] - 1)
            invalid = {**attempt["body"], "check_summary_inputs": [{**image, **change}]}
            with pytest.raises(ValueError, match=reason):
                turn._apply("attempt.started", invalid, attempt["seq"])


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize("mode", ["default-settled", "default-queued", "shell-defaults", "opt-out"])
def test_required_check_recovery_freezes_its_supervision_at_opening(workspace, mode):
    from wairu.sessions.process_jobs import ProcessJobs

    supervised = mode != "opt-out"
    queued = mode == "default-queued"
    (workspace / "finish-after-check").write_text("shell-defaults" if mode == "shell-defaults" else "passed")
    profile = workspace / "fixture.toml"
    original = profile.read_text() + "\n[wairu.protocol]\nfinish_after_check=true\n"
    profile.write_text(original if supervised else original + "supervise_required_check=false\n")
    command = shlex.join([sys.executable, "verify.py"])
    flags = ["--require-check", command, "--reserve-check-round", "--max-tool-rounds", "8"]
    cut = "foreground-before-supervisor" if queued else "shell-before-receipt"
    turn = interrupted(workspace, cut, launch_options=flags)
    marker = workspace / "checks"
    if queued:
        assert not marker.exists()
    else:
        assert marker.read_text() == "file checked\n"
    assert bool(turn.opened.get("supervise_required_check")) is supervised
    jobs = ProcessJobs(turn.journal, turn.workspace, f"headless-{turn.id}")
    before = jobs.list()
    assert len(before) == int(supervised)
    if supervised:
        assert (before[0]["state"], before[0]["returncode"]) == (("queued", None) if queued else ("exited", 0))

    profile.write_text(original + ("supervise_required_check=false\n" if supervised else "supervise_required_check=true\n"))
    code, result, diagnostics = run_host(workspace, ["--resume-turn", turn.id])
    if supervised:
        assert code == 0 and result["required_check"]["status"] == "passed", (result, diagnostics)
        [shell] = [tool for tool in result["tool_calls"] if tool["name"] == "run_command"]
        assert shell["job_id"] == before[0]["id"]
        assert result["response"] == "Verified the edit."
        if sys.platform == "linux":
            turn.load()
            [saved] = [call for call in turn.status()["calls"] if call["name"] == "run_command"]
            assert saved["resource_usage"] == jobs.inspect(shell["job_id"])["resource_usage"]
            assert saved["resource_usage"]["basis"] == "waited_children"
        assert run_host(workspace, ["--resume-turn", turn.id])[:2] == (code, result)
    else:
        assert (code, result["state"]) == (1, "outcome_unknown"), (result, diagnostics)
    assert marker.read_text() == "file checked\n"
    assert (workspace / "requests").read_text().splitlines() == ["request"] * (4 if supervised else 3)


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
def test_supervised_lite_verifier_refuses_a_zero_exit_with_lost_output(workspace):
    from wairu.sessions.process_jobs import ProcessJobs

    (workspace / "finish-after-check").write_text("passed")
    with (workspace / "fixture.toml").open("a") as profile:
        profile.write("\n[wairu.protocol]\nfinish_after_check=true\n")
    with (workspace / "verify.py").open("a") as script:
        script.write("print('FAIL\\texample.org/fixture\\t0.004s\\nFAIL')\n")
    flags = ["--require-check", shlex.join([sys.executable, "verify.py"]), "--reserve-check-round", "--max-tool-rounds", "8"]
    turn = interrupted(workspace, "shell-before-receipt", launch_options=flags)
    before = (workspace / "requests").read_text()
    jobs = ProcessJobs(turn.journal, turn.workspace, f"headless-{turn.id}")
    [job] = jobs.list()
    assert job["returncode"] == 0 and job["attachment_required"] and job["stdout_bytes"] > 0
    with jobs.journal.transaction(write=True) as db:
        assert db.execute("DELETE FROM local_job_bytes WHERE job=?", (job["id"],)).rowcount > 0
    code, result, errors = run_host(workspace, ["--resume-turn", turn.id])
    assert (code, result.get("state")) == (1, "outcome_unknown"), (result, errors)
    assert "verifier's stdout evidence is no longer retained" in result["detail"]
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "requests").read_text() == before


@pytest.mark.skipif(os.name != "posix", reason="requires POSIX process groups")
@pytest.mark.parametrize("cut", ["foreground-before-effect", "foreground-after-effect", "foreground-before-supervisor"])
def test_resume_launches_the_original_queued_verifier_after_a_host_crash(workspace, monkeypatch, cut):
    import time

    from wairu.sessions.journal import contract_digest
    from wairu.sessions.process_jobs import ProcessJobs, START_GRACE
    from wairu.sessions.required_edits import verifier_edit_plan

    (workspace / "finish-after-check").write_text("passed")
    with (workspace / "fixture.toml").open("a") as config:
        config.write("\n[wairu.plugins.jobs]\nenabled=true\nforeground=true\n"
                     "\n[wairu.protocol]\nfinish_after_check=true\n")
    verifier = workspace / "verify.py"
    verifier.write_text('import os\nassert "OPENAI_API_KEY" not in os.environ\n' + verifier.read_text())
    command = f"{shlex.quote(sys.executable)} verify.py"
    flags = ["--require-check", command, "--reserve-check-round", "--max-tool-rounds", "8"]
    turn = interrupted(workspace, cut, launch_options=flags)
    jobs = ProcessJobs(turn.journal, turn.workspace, f"headless-{turn.id}")
    [queued] = jobs.list()
    job = queued["id"]
    assert queued["state"] == "queued" and queued["started"] is None and queued["turn_id"] == turn.id
    assert not (workspace / "checks").exists()
    starts = [body["proof"] for body in turn.effects.values()
              if "foreground_job" in (body.get("proof") or {})]
    expected = {"foreground_job": job, "verifier_edit_plan_sha256": contract_digest(verifier_edit_plan(turn))}
    assert starts == ([] if cut == "foreground-before-effect" else [expected])

    # The launcher may have been down longer than the original startup window.
    with jobs.journal.transaction(write=True) as db:
        db.execute(
            "UPDATE local_jobs SET created=created-?, launch_retry_at=launch_retry_at-? WHERE id=?",
            (2 * START_GRACE, 2 * START_GRACE, job),
        )
    assert jobs.inspect(job)["state"] == "unknown"
    sibling = ProcessJobs(turn.journal, turn.workspace, "other-session")
    sibling.start([sys.executable, "-c", "pass"])
    with jobs.journal.transaction(write=True) as db:
        assert db.execute("SELECT state FROM local_jobs WHERE id=?", (job,)).fetchone()["state"] == "unknown"
        # A successor can also die after renewing the supervisor launch window.
        db.execute("UPDATE local_jobs SET launch_retry_at=? WHERE id=?", (time.time(), job))

    monkeypatch.setenv("OPENAI_API_KEY", "fixture-exported-on-reopen")
    code, payload, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0, (payload, stderr)
    assert payload["response"] == "Verified the edit."
    assert payload["required_check"]["status"] == "passed"
    [summary] = [row for row in payload["tool_calls"] if row["name"] == "run_command"]
    assert (summary["ok"], summary["exit_code"], summary["job_id"]) == (True, 0, job)
    [settled] = jobs.list()
    assert settled["id"] == job and settled["state"] == "exited"
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    code, replay, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and replay == payload, stderr
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4


@pytest.mark.parametrize("historic", ["", "revision", "forward"])
def test_saved_coding_catalog_uses_its_previous_reader_after_upgrade(workspace, historic):
    (workspace / "historic-reader").write_text(historic)
    turn = interrupted(workspace, "patch_file")
    args = ["--resume-turn", turn.id]
    code, denied, _ = run_host(workspace, [*args, "--permission-mode", "deny-all"])
    assert (code, denied["state"]) == (1, "contract_changed")
    code, result, _ = run_host(workspace, args)
    assert code == 0 and result["response"] == "Verified the edit.", result
    assert (workspace / "checks").read_text() == "file checked\n"
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]


def test_saved_coding_catalog_resumes_without_the_new_shell_argument(workspace):
    (workspace / "historic-shell-schema").touch()
    turn = interrupted(workspace, "patch_file")
    code, result, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Verified the edit.", result
    assert (workspace / "checks").read_text() == "file checked\n"


@pytest.mark.parametrize("version", ["unpaged", "paged", "flat", "opt-in", "pre-dependencies", "pre-context"])
def test_saved_coding_catalog_uses_previous_search_schemas_after_upgrade(workspace, version):
    (workspace / "historic-search").write_text(version)
    if version in {"pre-context", "pre-dependencies"}:
        site_packages = workspace / ".venv"
        site_packages.mkdir()
        (site_packages / "history.py").write_text("value = 0\n")
    turn = interrupted(workspace, "patch_file")
    code, result, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Verified the edit.", result
    assert (workspace / "checks").read_text() == "file checked\n"


def test_native_grep_returns_requested_context_after_restart(workspace):
    (workspace / "historic-search").write_text("context")
    (workspace / "context.py").write_text("lead\nContextMarker one\nnext\nContextMarker two\n")
    turn = interrupted(workspace, "patch_file")
    code, result, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Verified the edit.", result
    assert (workspace / "checks").read_text() == "file checked\n"


def test_previously_approved_partial_edit_preserves_its_original_post_image(workspace):
    (workspace / "legacy-edit-batch").touch()
    target = workspace / "answer.py"
    original = b"value = 1\nduplicate\nduplicate\n"
    target.write_bytes(original)
    turn = interrupted(workspace, "approval.decided")
    assert target.read_bytes() == original
    [approval] = turn.approvals.values()
    assert approval["approved"] is True
    code, report, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and report["response"] == "Reported the original partial edit.", (report, stderr)
    assert target.read_bytes() == b"value = 2\nduplicate\nduplicate\n"
    turn.load()
    assert list(turn.approvals.values()) == [approval] and len(turn.effects) == 1


def write_patch_group(workspace, states, *, denied=False):
    from wairu.plugins.text_edits import byte_revision

    (workspace / "sibling.txt").write_bytes(b"old\r\n")
    inputs = {
        "denied": denied,
        "states": states,
        "files": [
            {"path": "answer.py", "expected_revision": byte_revision(b"value = 1\n"),
             "edits": [{"old": "value = 1", "new": "value = 2"}]},
            {"path": "sibling.txt", "expected_revision": byte_revision(b"old\r\n"),
             "edits": [{"old": "old\n", "new": "new\n"}]},
        ],
    }
    (workspace / "patch-group.json").write_text(json.dumps(inputs))


@pytest.mark.parametrize("denied", [False, True], ids=["approved", "denied"])
def test_native_patch_binds_all_files_to_one_approval(workspace, denied):
    from threading import Event
    from uuid import uuid4

    from wairu.plugins.patch_files import prepare_files
    from wairu.plugins.text_edits import byte_revision
    from wairu.plugins.workspace import resolve_workspace_path
    from wairu.sessions.patch_undo import PatchUndo
    from wairu.sessions.turn_diff import read_turn_diff
    from wairu.sessions.turn_undo import undo_recorded_patch

    write_patch_group(workspace, ["after", "after"], denied=denied)
    if denied:
        (workspace / "legacy-approval-catalog").touch()
    flags = ["--record-turn", "-p", PROMPT]
    code, result, _ = run_host(workspace, [*flags, "--permission-mode", "deny-all"] if denied else flags)
    assert code == 0 and result["response"] == "Reported the patch outcomes.", result
    turn = CodingReceipts(SessionJournal(workspace / ".local/share/wairu/journal"), str(workspace), result["turn_id"])
    turn.load()
    [approval] = turn.approvals.values()
    assert approval["approved"] is (not denied) and len(approval["files"]) == 2
    assert (workspace / "answer.py").read_bytes() == (b"value = 1\n" if denied else b"value = 2\n")
    assert (workspace / "sibling.txt").read_bytes() == (b"old\r\n" if denied else b"new\r\n")
    assert bool(turn.effects) is (not denied)
    assert bool(PatchUndo(turn.journal, workspace).latest()) is (not denied)
    report = read_turn_diff(turn.journal, str(workspace), turn.id)["selected"]
    assert report["state"] == ("denied" if denied else "applied")
    assert report["reviewed_diff"] == approval["diff"] and "+value = 2" in report["reviewed_diff"]
    if not denied:
        store = PatchUndo(turn.journal, workspace)

        def resolve(path, *, write):
            return resolve_workspace_path(path, [str(workspace)])

        latest = uuid4().hex
        other = workspace / "later.txt"
        other.write_bytes(b"original\n")
        newer = prepare_files([{"path": str(other), "expected_revision": byte_revision(b"original\n"),
                                "edits": [{"old": "original", "new": "later"}]}], resolve)
        assert store.apply(newer, latest, resolve, Event())["status"] == "applied"
        preview = undo_recorded_patch(turn.journal, workspace, turn.id, resolve, operation=1)
        assert preview["state"] == "ready" and "+value = 1" in preview["diff"]
        changed = workspace / "sibling.txt"
        mode = changed.stat().st_mode & 0o777
        changed.chmod(mode ^ 0o100)
        stale = undo_recorded_patch(turn.journal, workspace, turn.id, resolve, operation=1, expected=preview["digest"])
        assert stale["state"] == "changed" and (workspace / "answer.py").read_bytes() == b"value = 2\n"
        changed.chmod(mode)
        applied = undo_recorded_patch(turn.journal, workspace, turn.id, resolve, operation=1, expected=preview["digest"])
        assert applied["state"] == "applied" and (workspace / "answer.py").read_bytes() == b"value = 1\n"
        assert changed.read_bytes() == b"old\r\n" and other.read_bytes() == b"later\n"
        assert store.latest()[0] == latest


@pytest.mark.parametrize("operator_edit", [None, b"newer operator content\n", b"new\r\n"],
                         ids=["untouched", "changed", "matching"])
def test_native_patch_classifies_partial_install_after_process_death(workspace, operator_edit):
    from wairu.plugins.workspace import resolve_workspace_path
    from wairu.sessions.turn_diff import read_turn_diff
    from wairu.sessions.undo import UndoManager

    state = "diverged" if operator_edit else "before"
    write_patch_group(workspace, ["after", state])
    turn = interrupted(workspace, "patch-first-install")
    assert (workspace / "answer.py").read_bytes() == b"value = 2\n"
    assert (workspace / "sibling.txt").read_bytes() == b"old\r\n"
    if operator_edit:
        (workspace / "sibling.txt").write_bytes(operator_edit)
    undo = UndoManager(workspace, journal=turn.journal)

    def resolve(path, *, write):
        return resolve_workspace_path(path, [str(workspace)])

    pending = undo.undo_last(resolve_patch=resolve)
    assert not pending.ok and "Settle the interrupted patch" in pending.message
    assert (workspace / "answer.py").read_bytes() == b"value = 2\n"
    trace = workspace / "batch-recovery.jsonl"
    code, payload, _ = run_host(workspace, ["--resume-turn", turn.id, "--trace-file", str(trace)])
    assert code == 0 and payload["response"] == "Reported the patch outcomes.", payload
    turn.load()
    result = turn.results[turn.call_key(0, "batch")]["result"]["result"]
    assert result["status"] == "stopped" and result["recovery"] == "observed"
    sibling = workspace / "sibling.txt"
    assert sibling.read_bytes() == (operator_edit or b"old\r\n")
    assert not list(workspace.glob(".wairu-patch-*"))
    sequence = turn.result_sequences[turn.call_key(0, "batch")]
    link = select_effect_link(inspect_trace(trace), str(sequence))
    detail = inspect_effect_link(turn.journal, turn.workspace, turn.id, link)
    assert detail["tool"] == "patch_files" and detail["disposition"] == "Patch file states observed"
    assert "sibling.txt" not in trace.read_text()
    report = read_turn_diff(turn.journal, str(workspace), turn.id)["selected"]
    assert report["state"] == "patch stopped" and report["result_sequence"] == sequence
    assert [row["state"] for row in report["files"]] == [
        "post-image confirmed", "diverged" if operator_edit else "pre-image observed",
    ]
    assert "newer operator content" not in report["reviewed_diff"]

    mtime = sibling.stat().st_mtime_ns
    result = undo.undo_last(resolve_patch=resolve)
    assert result.ok, result.message
    assert (workspace / "answer.py").read_bytes() == b"value = 1\n"
    assert sibling.read_bytes() == (operator_edit or b"old\r\n") and sibling.stat().st_mtime_ns == mtime


def test_native_patch_recovers_nested_creation_after_first_install(workspace):
    from wairu.plugins.workspace import resolve_workspace_path
    from wairu.sessions.undo import UndoManager

    paths = ["package/source/impl.py", "tests/package/test_impl.py"]
    (workspace / "patch-group.json").write_text(json.dumps({
        "states": ["after", "before"],
        "files": [{"path": name, "expected_revision": "absent", "content": "value = 2\n"} for name in paths],
    }))
    turn = interrupted(workspace, "patch-first-install")
    first, second = (workspace / name for name in paths)
    assert first.read_bytes() == b"value = 2\n"
    assert not second.exists()
    [stage] = second.parent.glob(".wairu-patch-*")
    assert stage.read_bytes() == b"value = 2\n"

    code, payload, _ = run_host(workspace, ["--resume-turn", turn.id])

    assert code == 0 and payload["response"] == "Reported the patch outcomes.", payload
    turn.load()
    assert len(turn.approvals) == len(turn.effects) == 1
    result = turn.results[turn.call_key(0, "batch")]["result"]["result"]
    assert result["status"] == "stopped" and result["recovery"] == "observed"
    assert [row["state"] for row in result["files"]] == ["after", "before"]
    assert not list(workspace.rglob(".wairu-patch-*"))
    undo = UndoManager(workspace, journal=turn.journal)
    result = undo.undo_last(resolve_patch=lambda path, *, write: resolve_workspace_path(path, [str(workspace)]))
    assert result.ok and not first.exists() and not second.exists()


def test_native_patch_can_reopen_edit_only_catalog_after_upgrade(workspace):
    (workspace / "historic-edit-only-patch").touch()
    write_patch_group(workspace, ["after", "before"])
    parameters = workspace / "patch-group.json"
    parameters.write_text(json.dumps({**json.loads(parameters.read_text()), "legacy": True}))
    turn = interrupted(workspace, "patch-first-install")
    code, result, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Reported the patch outcomes.", result
    assert (workspace / "answer.py").read_bytes() == b"value = 2\n"
    assert (workspace / "sibling.txt").read_bytes() == b"old\r\n"


def test_native_patch_recovers_move_between_destination_install_and_source_removal(workspace):
    from wairu.plugins.text_edits import byte_revision
    from wairu.plugins.workspace import resolve_workspace_path
    from wairu.sessions.undo import UndoManager

    sibling = workspace / "obsolete.txt"
    sibling.write_bytes(b"obsolete\r\n")
    source = workspace / "answer.py"
    source.chmod(0o751)
    destination = workspace / "relocated.py"
    (workspace / "patch-group.json").write_text(json.dumps({
        "states": ["after", "before", "before"],
        "files": [
            {"path": "answer.py", "expected_revision": byte_revision(source.read_bytes()), "move_to": "relocated.py"},
            {"path": "obsolete.txt", "expected_revision": byte_revision(sibling.read_bytes()), "delete": True},
        ],
    }))
    turn = interrupted(workspace, "patch-first-install")
    assert source.read_bytes() == destination.read_bytes() == b"value = 1\n"
    assert destination.stat().st_mode & 0o777 == 0o751
    code, result, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Reported the patch outcomes.", result
    turn.load()
    outcome = turn.results[turn.call_key(0, "batch")]["result"]["result"]
    assert outcome["status"] == "stopped" and outcome["recovery"] == "observed"
    assert outcome["files"][1]["move_to"] == str(destination)
    assert source.exists() and sibling.read_bytes() == b"obsolete\r\n"

    undo = UndoManager(workspace, journal=turn.journal)
    result = undo.undo_last(resolve_patch=lambda path, *, write: resolve_workspace_path(path, [str(workspace)]))
    assert result.ok and not destination.exists()
    assert source.read_bytes() == b"value = 1\n" and sibling.read_bytes() == b"obsolete\r\n"
    assert not list(workspace.glob(".wairu-patch-*"))


def test_pre_patch_catalog_can_recover_a_saved_single_file_edit(workspace):
    (workspace / "historical-patch-catalog").touch()
    turn = interrupted(workspace, "patch_file")
    code, result, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and result["response"] == "Verified the edit.", result
    assert (workspace / "checks").read_text() == "file checked\n"


def test_repeated_wire_id_has_an_independent_effect_and_approval_in_each_step(workspace, monkeypatch):
    from llmcore.usage import ChatUsage

    if "assistant_message_id" not in ChatUsage.__dataclass_fields__:
        pytest.skip("requires the call-local assistant message ID")
    (workspace / "reuse-ids").touch()
    first_trace = workspace / "before crash.jsonl"
    run_host(workspace, ["--record-turn", "-p", PROMPT, "--trace-file", str(first_trace)], crash="patch_file")
    before = inspect_trace(first_trace)
    assert not before["closed"] and before["counts"]["effect.started"] == 2
    assert [link["tool"] for link in before["effect_links"]] == ["read_file_lines"]
    turn = CodingReceipts(SessionJournal(workspace / ".local/share/wairu/journal"), str(workspace), before["turn_id"])
    turn.load()
    assert turn.status()["calls"] == [
        {"step": 0, "id": "wire/id", "name": "read_file_lines", "state": "settled"},
        {"step": 1, "id": "wire/id", "name": "patch_file", "state": "started"},
    ]
    result = run_host(workspace, ["--resume-turn", turn.id, "--trace-file", "repeated.jsonl"])
    assert result[0] == 0 and result[1]["response"] == "Verified the edit.", result
    assert run_host(workspace, ["--resume-turn", turn.id, "--trace-file", "replay.jsonl"])[:2] == result[:2]
    turn.load()
    assert [c["step"] for c in turn.status()["calls"]] == [0, 1, 2]
    assert all(c["state"] == "settled" for c in turn.status()["calls"])
    assert {body["step"] for body in turn.approvals.values()} == {1, 2}
    assert len({s["request_id"] for s in turn.steps.values() if s["calls"]}) == 3
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text().splitlines() == ["file checked"]

    from wairu.cli.main import app

    successor, replay = workspace / "repeated.jsonl", workspace / "replay.jsonl"
    paths = [first_trace, successor, replay]
    original_captures = [path.read_bytes() for path in paths]
    original_events = list(turn.journal.replay(turn.workspace, turn.category, turn.id))
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(workspace))
    output = CliRunner().invoke(app, ["trace", "timeline", str(first_trace), str(successor), "--capture", str(replay)])
    assert output.exit_code == 0, output.output
    timeline = json.loads(output.stdout)
    assert [capture["closed"] for capture in timeline["captures"]] == [False, True, True]
    assert all(not capture["unavailable_links"] and not capture["unlinked_routes"] for capture in timeline["captures"])
    entries = timeline["events"]
    [started] = [e for e in entries if e.get("step") == 1 and e["kind"] == "effect.started"]
    [recovered] = [e for e in entries if e.get("step") == 1 and e["kind"] == "tool.result"]
    assert (started["proposal_sequence"], started["invocation"], started["tool"]) == (
        recovered["proposal_sequence"], recovered["invocation"], "patch_file",
    )
    assert recovered["effect_start_sequence"] == started["sequence"]
    assert recovered["approval_sequence"] == started["approval_sequence"]
    assert [(mark["capture"], mark["kind"]) for mark in started["observed_in"]] == [(1, "effect.started")]
    assert [(mark["capture"], mark["kind"]) for mark in recovered["observed_in"]] == [(2, "effect.reconciled")]
    assert entries[-1]["observed_in"][0]["kind"] == "turn.replayed" and entries[-1]["observed_in"][0]["capture"] == 3
    assert any(mark["routes"] for e in entries for mark in e.get("observed_in", ()) if mark["kind"] == "attempt.started")
    assert inspect_trace_command("timeline " + shlex.join(map(str, paths))) == format_timeline(timeline)
    assert all(secret not in output.stdout for secret in (PROMPT, "wire/id", "answer.py", "verify.py", "file checked"))
    assert [path.read_bytes() for path in paths] == original_captures
    assert list(turn.journal.replay(turn.workspace, turn.category, turn.id)) == original_events


@pytest.mark.parametrize(
    "crash,state",
    [
        ("patch_file", "outcome_unknown"),
        ("shell-before-receipt", "outcome_unknown"),
        ("hooked-shell", "outcome_unknown"),
        ("model", "provider_outcome_unknown"),
    ],
)
def test_unknown_effects_do_not_repeat(workspace, crash, state):
    if crash == "hooked-shell":
        with (workspace / "fixture.toml").open("a") as config:
            config.write('\n[wairu.hooks]\npost_tool="echo hook >> hooks.log"\n')
        crash = "shell-before-receipt"
    turn = interrupted(workspace, crash)
    if crash == "patch_file":
        (workspace / "answer.py").write_text("operator edit\n")
    before = {p: p.read_bytes() for p in workspace.iterdir() if p.is_file()}
    code, payload, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 1 and payload["state"] == state
    turn.load()
    assert turn.status()["last_recovery_block"]["state"] == state
    for path, content in before.items():
        assert path.read_bytes() == content


def test_changed_authority_and_modified_history_stop_before_pending_verifier(workspace):
    from llmcore.api import LLMCore

    turn = interrupted(workspace, "patch_file")
    flags = ["--resume-turn", turn.id]
    code, payload, _ = run_host(workspace, [*flags, "--permission-mode", "deny-all"])
    assert (code, payload["state"]) == (1, "contract_changed")
    if "retain_tool_requests" in inspect.signature(LLMCore.chat).parameters:
        code, payload, _ = run_host(workspace, flags, legacy_feedback=True)
        assert (code, payload["state"]) == (1, "contract_changed")
    (session_file,) = (workspace / "sessions").rglob(f"headless-{turn.id}.json")
    history = json.loads(session_file.read_text())
    history["messages"][0]["content"] = "externally replaced history"
    session_file.write_text(json.dumps(history))
    code, payload, _ = run_host(workspace, flags)
    assert (code, payload["state"]) == (1, "history_changed")
    assert not (workspace / "checks").exists()
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file"]


@pytest.mark.parametrize("case", ["unchanged", "empty-session", "load-race"])
def test_owner_can_retry_only_the_original_initial_model_input(workspace, case):
    from llmcore.api import LLMCore
    from llmcore.models import ChatSession

    if not hasattr(LLMCore, "get_session_input_pin"):
        pytest.skip("requires llmcore session input pins")
    turn = interrupted(workspace, "model")
    assert turn.provider_retry_eligible and turn.inflight == 0 and not turn.steps
    assert turn.initial_input["session"] == {"session_id": f"headless-{turn.id}", "digest": None}
    assert turn.initial_input["send_system"] is True
    assert not (workspace / "handlers").exists()
    resume = ["--resume-turn", turn.id]
    code, ordinary, _ = run_host(workspace, resume)
    assert code == 1 and ordinary["state"] == "provider_outcome_unknown"
    turn.load()
    authorize = ["turn", "retry-provider", turn.id, "--at", str(turn.tail)]
    code, receipt, _ = run_host(workspace, authorize)
    assert code == 0 and receipt["step"] == 0
    assert run_host(workspace, authorize)[:2] == (code, receipt)
    assert (workspace / "requests").read_text().splitlines() == ["request"]

    session_id = f"headless-{turn.id}"
    session_path = workspace / "sessions" / f"{session_id}.json"
    if case == "empty-session":
        session_path.write_text(ChatSession(id=session_id).model_dump_json())
    if case == "load-race":
        (workspace / "initial-load-race").touch()
    if case != "unchanged":
        code, stopped, _ = run_host(workspace, resume)
        assert code == 1 and stopped["state"] == "history_changed"
        assert (workspace / "requests").read_text().splitlines() == ["request"]
        assert not (workspace / "handlers").exists()
        turn.load()
        assert turn.status()["provider_retry"] == {**receipt, "pending": True}
        assert turn.input_refusals.get(0, 0) == (1 if case == "load-race" else 0)
        session_path.unlink()

    code, settled, _ = run_host(workspace, resume)
    assert code == 0 and settled["response"] == "Verified the edit."
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 5
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text() == "file checked\n"
    saved = ChatSession.model_validate_json(session_path.read_text()).messages
    assert len([message for message in saved if message.role == "user" and message.content == PROMPT]) == 1
    turn.load()
    assert turn.closed == settled and turn.pending_provider_retry is None


@pytest.mark.parametrize(("step", "authorized"), [(0, False), (1, True), (3, False)])
def test_recover_a_saved_model_reply_without_resending_or_repeating_tools(workspace, step, authorized):
    from llmcore.api import LLMCore
    from llmcore.models import ChatSession

    if not hasattr(LLMCore, "get_saved_chat_completion"):
        pytest.skip("requires llmcore saved completions")
    initial = workspace / "before model recovery.jsonl"
    run_host(workspace, ["--record-turn", "-p", PROMPT, "--trace-file", str(initial)], crash=f"response-saved/{step}")
    initial_report = inspect_trace(initial)
    turn = CodingReceipts(SessionJournal(workspace / ".local/share/wairu/journal"), str(workspace), initial_report["turn_id"])
    turn.load()
    assert turn.inflight == step and step not in turn.steps
    assert len((workspace / "requests").read_text().splitlines()) == step + 1
    if step == 3:
        shell_result = next(turn.result_sequences[key] for key, value in turn.results.items()
                            if value["result"]["tool_name"] == "run_command")
        code, recovery, _ = run_host(workspace, ["turn", "recovery", turn.id], output_format="text")
        assert code == 0 and f"wairu turn receipt {turn.id} {shell_result} --output" in recovery
        assert "file checked" not in recovery
        code, recorded, _ = run_host(workspace, ["turn", "receipt", turn.id, str(shell_result), "--output", "--json"])
        assert code == 0 and recorded["exit_code"] == 0 and "file checked" in recorded["output"]["text"]
        assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
        assert (workspace / "checks").read_text() == "file checked\n"
    session_file = workspace / "sessions" / f"headless-{turn.id}.json"
    assistant_id = ChatSession.model_validate_json(session_file.read_text()).messages[-1].id
    resume = ["--resume-turn", turn.id]
    if authorized:
        resume += ["--retry-provider-at", str(turn.tail)]
    if step == 0:
        # Lose the successor immediately after it commits the adopted reply.
        run_host(workspace, [*resume, "--trace-file", "after-adoption.jsonl"], crash="attempt.reconciled")
        assert not (workspace / "handlers").exists()
        turn.load()
        assert turn.steps[0]["request_id"] == assistant_id
    code, settled, stderr = run_host(workspace, [*resume, "--trace-file", "resume.jsonl"])
    assert code == 0 and settled["response"] == "Verified the edit.", (settled, stderr)
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text() == "file checked\n"
    saved = ChatSession.model_validate_json(session_file.read_text()).messages
    assert sum(message.role == "user" and message.content == PROMPT for message in saved) == 1
    assert sum(message.id == assistant_id for message in saved) == 1
    turn.load()
    [receipt] = turn.status()["reconciled_model_steps"]
    assert receipt["step"] == step and turn.steps[step]["assistant_id"] == assistant_id
    assert turn.closed == settled and turn.pending_provider_retry is None
    assert run_host(workspace, resume)[:2] == (0, settled)
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    trace = workspace / "resume.jsonl"
    if step:
        assert inspect_trace(trace)["counts"]["attempt.reconciled"] == 1
        export = export_shareable_trace(trace, workspace / "share.jsonl")
        [adopted] = [event for event in export["events"] if event["kind"] == "attempt.reconciled"]
        assert set(adopted) == {"kind", "sequence"}
    captures = [initial, trace] if step else [initial, workspace / "after-adoption.jsonl", trace]
    timeline = inspect_timeline(captures, journal=turn.journal, workspace=turn.workspace)
    by_sequence = {event["sequence"]: event for event in timeline["events"]}
    source = by_sequence[receipt["attempt_sequence"]]
    successor = by_sequence[receipt["sequence"]]
    assert source["step"] == successor["step"] == step
    assert source["observed_in"][0]["capture"] == 1
    assert successor["original_attempt_sequence"] == source["sequence"]
    if step:
        assert successor["observed_in"][0]["capture"] == 2
    else:
        assert "observed_in" not in successor


def test_recover_saved_reply_after_enabling_sqlite_wal(workspace):
    import sqlite3
    from contextlib import closing

    from llmcore.api import LLMCore

    if LLMCore.load_config(load_dotenv_file=False).get("storage.sqlite.journal_mode") is None:
        pytest.skip("requires llmcore SQLite journal configuration")
    profile = workspace / "fixture.toml"
    session_file = workspace / "sessions.db"
    profile.write_text(profile.read_text().replace(
        f'type="json"\npath={json.dumps(str(workspace / "sessions"))}',
        f'type="sqlite"\npath={json.dumps(str(session_file))}',
    ))
    turn = interrupted(workspace, "response-saved/3")
    assert turn.inflight == 3 and not turn.closed
    with closing(sqlite3.connect(session_file)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)

    with profile.open("a") as stream:
        stream.write('\n[storage.sqlite]\njournal_mode="wal"\n')
    code, settled, stderr = run_host(workspace, ["--resume-turn", turn.id])
    assert code == 0 and settled["response"] == "Verified the edit.", (settled, stderr)
    with closing(sqlite3.connect(session_file)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 4
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text() == "file checked\n"
    turn.load()
    [reconciled] = turn.status()["reconciled_model_steps"]
    assert reconciled["step"] == 3 and turn.closed == settled


@pytest.mark.parametrize("change", ["unmarked", "edited", "advanced"])
def test_different_saved_history_never_releases_model_tools(workspace, change):
    from llmcore.api import LLMCore
    from llmcore.models import ChatSession, Role

    if not hasattr(LLMCore, "get_saved_chat_completion"):
        pytest.skip("requires llmcore saved completions")
    turn = interrupted(workspace, "response-saved/0")
    session_file = workspace / "sessions" / f"headless-{turn.id}.json"
    session = ChatSession.model_validate_json(session_file.read_text())
    if change == "unmarked":
        session.messages[-1].metadata.pop("llmcore_saved_completion")
    elif change == "edited":
        session.messages[-1].tool_calls[0]["function"]["arguments"] = '{"path":"different.py"}'
    else:
        session.add_message("A different turn", Role.USER)
    session_file.write_text(session.model_dump_json())
    resume = ["--resume-turn", turn.id]
    code, payload, _ = run_host(workspace, resume)
    assert code == 1 and payload["state"] == "history_changed"
    turn.load()
    assert run_host(workspace, ["turn", "retry-provider", turn.id, "--at", str(turn.tail)])[0] == 0
    code, payload, _ = run_host(workspace, resume)
    assert code == 1 and payload["state"] == "history_changed"
    assert (workspace / "requests").read_text().splitlines() == ["request"]
    assert not (workspace / "handlers").exists()
    turn.load()
    assert not turn.steps and turn.closed is None


def test_authorized_feedback_resend_fences_a_concurrent_session_change(workspace):
    from llmcore.api import LLMCore

    if not hasattr(LLMCore, "get_saved_chat_completion"):
        pytest.skip("requires llmcore saved completions")
    turn = interrupted(workspace, "provider-feedback")
    assert turn.inflight == 2 and turn.provider_retry_eligible
    assert run_host(workspace, ["turn", "retry-provider", turn.id, "--at", str(turn.tail)])[0] == 0
    session_file = workspace / "sessions" / f"headless-{turn.id}.json"
    original = session_file.read_bytes()
    (workspace / "feedback-load-race").touch()
    resume = ["--resume-turn", turn.id]
    code, stopped, _ = run_host(workspace, resume)
    assert code == 1 and stopped["state"] == "history_changed"
    assert not (workspace / "checks").exists()
    turn.load()
    assert turn.input_refusals == {2: 1} and turn.pending_provider_retry
    code, replayed, _ = run_host(workspace, resume)
    assert code == 1 and replayed["state"] == "history_changed"
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 3
    session_file.write_bytes(original)
    code, settled, _ = run_host(workspace, resume)
    assert code == 0 and settled["response"] == "Verified the edit."
    assert (workspace / "requests").read_text().splitlines() == ["request"] * 5
    assert (workspace / "handlers").read_text().splitlines() == ["read_file_lines", "patch_file", "run_command"]
    assert (workspace / "checks").read_text() == "file checked\n"


def test_provider_recovery_offer_on_unsettled_headless_boundary(workspace):
    """provider_outcome_unknown offers the native resend cursor in every format."""
    turn = interrupted(workspace, "model")
    assert turn.provider_retry_eligible

    code, payload, _ = run_host(workspace, ["--resume-turn", turn.id])
    assert (code, payload["state"], payload["turn_id"]) == (1, "provider_outcome_unknown", turn.id)
    assert payload["detail"]
    turn.load()
    cursor = turn.tail
    assert payload["recovery"] == {"action": "retry_provider", "through_seq": cursor}

    code, stdout, stderr = run_host(workspace, ["--resume-turn", turn.id], output_format="text")
    assert code == 1
    turn.load()
    cursor = turn.tail
    assert f"wairu --resume-turn {turn.id} --retry-provider-at {cursor}" in stderr
    assert "same profile" in stderr and "second provider charge" in stderr

    code, stdout, stderr = run_host(workspace, ["--resume-turn", turn.id], output_format="jsonl")
    assert code == 1
    frames = [json.loads(line) for line in stdout.splitlines()]
    results = [frame for frame in frames if frame["type"] == "result"]
    assert len(results) == 1
    result = results[0]
    assert (result["turn_id"], result["status"], result["state"], result["exit_code"]) == (
        turn.id, "unsettled", "provider_outcome_unknown", 1,
    )
    assert result["detail"]
    turn.load()
    cursor = turn.tail
    assert result["recovery"] == {"action": "retry_provider", "through_seq": cursor}
    assert f"wairu --resume-turn {turn.id} --retry-provider-at {cursor}" in stderr
    assert "second provider charge" in stderr
    # No raw snapshot data leaks into the terminal result.
    assert "spending" not in result and "recorded_work" not in result


@pytest.mark.parametrize("case", ["pending-effect", "rejected-contract"])
def test_provider_recovery_offer_absent_at_ineligible_boundaries(workspace, case):
    """No offer for a pending tool effect or a rejected resume contract."""
    if case == "pending-effect":
        turn = interrupted(workspace, "patch_file")
        (workspace / "answer.py").write_text("operator edit\n")
        code, payload, _ = run_host(workspace, ["--resume-turn", turn.id])
        assert (code, payload["state"]) == (1, "outcome_unknown")
        assert "recovery" not in payload
    else:
        turn = interrupted(workspace, "model")
        code, payload, _ = run_host(
            workspace, ["--resume-turn", turn.id, "--permission-mode", "deny-all"]
        )
        assert code == 1 and "recovery" not in payload
