# tests/unit/test_mutation_preview.py
"""
Unit tests for F3 diff previews in the tool-approval flow.

Covers:
- compute_mutation_preview: unified diffs for patch_file / edit_file /
  write_file, creation handling, and graceful degradation on tool-would-fail
  inputs.
- ToolDispatcher approval-context dispatch: legacy two-argument callbacks
  keep working; three-argument callbacks receive an ApprovalContext whose
  preview carries the diff; denied pending approvals carry the diff for
  deferred (fly) approval UIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
from unittest.mock import AsyncMock

import json
import pytest

from wairu.sessions.mutation_preview import (
    MUTATING_FILE_TOOLS,
    bind_mutation_revision,
    compute_mutation_preview,
    literal_replacement_diff,
    mutation_preview_is_current,
    mutation_target_path,
    unified_diff_text,
)
from wairu.sessions.tool_dispatch import ApprovalContext, ToolDispatcher


def test_reviewed_edit_accepts_only_the_complete_matching_digest(tmp_path):
    target = tmp_path / "owned.txt"
    target.write_text("before\n")
    arguments = {"path": str(target), "old_string": "before", "new_string": "after"}
    preview = compute_mutation_preview("patch_file", arguments)
    digest = preview.revision.removeprefix("sha256:")
    for revision in (digest, digest.upper(), preview.revision):
        bound = bind_mutation_revision({**arguments, "expected_revision": revision}, preview)
        assert bound["expected_revision"] == preview.revision
    for revision in (digest[:20], "0" * 64, "absent"):
        with pytest.raises(ValueError, match="Stale file revision"):
            bind_mutation_revision({**arguments, "expected_revision": revision}, preview)


def test_literal_replacement_diff_omits_oversized_excerpts_and_keeps_later_small_changes():
    result = literal_replacement_diff("edit_file", {"edits": [
        {"old": "before", "new": "😀" * 512},
        {"old": "keep\nremove\nold\n", "new": "keep\nnew\n"},
        {"old": "unchanged", "new": "unchanged"},
    ]})
    assert result == {"omitted_replacements": 1, "excerpts": [{
        "replacement": 2, "diff": "@@ -2,2 +2 @@\n-remove\n-old\n+new",
    }]}

# =========================================================================
# compute_mutation_preview
# =========================================================================


class TestComputeMutationPreview:
    """Diff computation for the mutating file tools."""

    def test_non_mutating_tool_returns_none(self):
        assert compute_mutation_preview("run_command", {"command": "ls"}) is None
        assert compute_mutation_preview("read_file", {"path": "/etc/hosts"}) is None

    def test_missing_path_returns_none(self):
        assert compute_mutation_preview("write_file", {"content": "x"}) is None
        assert compute_mutation_preview("patch_file", {"path": "", "old_string": "a"}) is None

    def test_write_file_overwrite_diff(self, tmp_path):
        target = tmp_path / "a.txt"
        target.write_text("alpha\nbeta\n")
        preview = compute_mutation_preview(
            "write_file", {"path": str(target), "content": "alpha\ngamma\n"}
        )
        assert preview is not None
        assert preview.error is None
        assert preview.is_creation is False
        assert preview.path == str(target)
        assert "-beta" in preview.diff
        assert "+gamma" in preview.diff
        # Git-style labels without doubled slashes on absolute paths.
        assert f"a/{str(target).lstrip('/')}" in preview.diff
        assert f"a//{str(target).lstrip('/')}" not in preview.diff

    def test_write_file_creation_diff(self, tmp_path):
        target = tmp_path / "new.txt"
        preview = compute_mutation_preview(
            "write_file", {"path": str(target), "content": "hello\n"}
        )
        assert preview is not None
        assert preview.is_creation is True
        assert preview.diff.startswith("new file\n")
        assert "--- /dev/null" in preview.diff
        assert "+hello" in preview.diff

    def test_write_file_identical_content_empty_diff(self, tmp_path):
        target = tmp_path / "same.txt"
        target.write_text("same\n")
        preview = compute_mutation_preview(
            "write_file", {"path": str(target), "content": "same\n"}
        )
        assert preview is not None
        assert preview.diff == ""
        assert preview.error is None

    def test_patch_file_replacement_diff(self, tmp_path):
        target = tmp_path / "code.py"
        target.write_text("def f():\n    return 1\n")
        preview = compute_mutation_preview(
            "patch_file",
            {"path": str(target), "old_string": "return 1", "new_string": "return 2"},
        )
        assert preview is not None
        assert preview.error is None
        assert "-    return 1" in preview.diff
        assert "+    return 2" in preview.diff

    def test_patch_file_empty_old_string_is_creation(self, tmp_path):
        target = tmp_path / "born.txt"
        preview = compute_mutation_preview(
            "patch_file", {"path": str(target), "old_string": "", "new_string": "content\n"}
        )
        assert preview is not None
        assert preview.is_creation is True
        assert "+content" in preview.diff

    def test_patch_file_old_string_not_found_sets_error(self, tmp_path):
        target = tmp_path / "a.txt"
        target.write_text("alpha\n")
        preview = compute_mutation_preview(
            "patch_file",
            {"path": str(target), "old_string": "missing", "new_string": "x"},
        )
        assert preview is not None
        assert preview.diff == ""
        assert "not found" in (preview.error or "")

    def test_patch_file_non_unique_old_string_sets_error(self, tmp_path):
        target = tmp_path / "a.txt"
        target.write_text("dup\ndup\n")
        preview = compute_mutation_preview(
            "patch_file", {"path": str(target), "old_string": "dup", "new_string": "x"}
        )
        assert preview is not None
        assert preview.diff == ""
        assert "2 times" in (preview.error or "")

    def test_patch_file_absent_file_sets_error(self, tmp_path):
        preview = compute_mutation_preview(
            "patch_file",
            {"path": str(tmp_path / "nope.txt"), "old_string": "a", "new_string": "b"},
        )
        assert preview is not None
        assert "does not exist" in (preview.error or "")

    def test_edit_file_applies_multiple_edits(self, tmp_path):
        target = tmp_path / "multi.txt"
        target.write_text("one\ntwo\nthree\n")
        preview = compute_mutation_preview(
            "edit_file",
            {
                "path": str(target),
                "edits": [
                    {"old": "one", "new": "ONE"},
                    {"old": "three", "new": "THREE"},
                ],
            },
        )
        assert preview is not None
        assert preview.error is None
        assert "+ONE" in preview.diff
        assert "+THREE" in preview.diff
        assert "-two" not in preview.diff

    def test_edit_file_no_applicable_edit_sets_error(self, tmp_path):
        target = tmp_path / "multi.txt"
        target.write_text("one\n")
        preview = compute_mutation_preview(
            "edit_file", {"path": str(target), "edits": [{"old": "zzz", "new": "x"}]}
        )
        assert preview is not None
        assert preview.diff == ""
        assert preview.error is not None

    def test_atomic_edit_file_does_not_offer_a_partial_diff(self, tmp_path):
        target = tmp_path / "mixed.txt"
        target.write_text("unique\nduplicate\nduplicate\n")
        preview = compute_mutation_preview("edit_file", {
            "path": str(target), "atomic": True,
            "edits": [{"old": "unique", "new": "changed"}, {"old": "duplicate", "new": "ambiguous"}],
        })
        assert preview.rejected_batch and preview.failed_edits == 1
        assert "No edits were applied" in preview.error and "2 times" in preview.error
        assert "Re-read the file and select an exact match that occurs once" in preview.error
        assert not preview.diff and preview.proposed_revision is None
        assert target.read_text() == "unique\nduplicate\nduplicate\n"

    def test_empty_edit_anchor_explains_how_to_insert_beside_existing_text(self, tmp_path):
        from wairu.sessions.mutation_preview import edit_rejection_feedback

        target = tmp_path / "module.py"
        target.write_text("return original\n")
        preview = compute_mutation_preview("edit_file", {
            "path": str(target), "atomic": True,
            "edits": [{"old": "", "new": "inserted"}],
        })
        assert preview.rejected_batch and not preview.rejected_anchor
        assert preview.edit_locations == ()
        feedback = edit_rejection_feedback(preview, target.name)
        assert "'old' requires nonempty text already in the file" in feedback
        assert "repeat it in 'new' with the insertion before or after it" in feedback
        assert "Re-read" not in feedback
        assert target.read_text() == "return original\n"

    def test_atomic_rejection_reads_point_to_the_original_lines(self, tmp_path):
        from wairu.sessions.mutation_preview import edit_rejection_feedback

        target = tmp_path / "mixed.txt"
        content = "before\r\nπwrap\u2028hit anchor\r\nother\r\nprefix hit anchor\r\nkept long anchor\r\n"
        target.write_bytes(content.encode())
        preview = compute_mutation_preview("edit_file", {
            "path": str(target), "atomic": True,
            "edits": [
                {"old": "before", "new": "before\ninserted"},
                {"old": "hit anchor", "new": "done"},
                {"old": "kept long anchor\nmissing second", "new": "new block"},
            ],
        })
        assert preview.rejected_batch
        assert [(item.edit, item.line, item.column, item.basis) for item in preview.edit_locations] == [
            (1, 3, 0, "exact_anchor"), (1, 5, 7, "exact_anchor"), (2, 6, 0, "surviving_anchor_line"),
        ]
        feedback = edit_rejection_feedback(preview, target.name)
        assert "kept long anchor" not in feedback and "hit anchor" not in feedback
        assert target.read_bytes() == content.encode()

    def test_ambiguous_crlf_multiline_feedback_offers_before_read(self, tmp_path):
        from wairu.sessions.mutation_preview import edit_rejection_feedback

        target = tmp_path / "crlf.txt"
        block = "    pad\r\nassert marker\r\n    return ok\r\n"
        target.write_bytes(b"    opener\r\n" + block.encode() * 7)
        preview = compute_mutation_preview("edit_file", {
            "path": str(target), "atomic": True,
            "edits": [{"old": "assert marker\n    return ok", "new": "assert marker\n    return done"}],
        })
        assert preview.rejected_batch
        lines = [item.line for item in preview.edit_locations]
        assert lines == [3, 6, 21]
        feedback = edit_rejection_feedback(preview, target.name)
        payload = json.loads(feedback[feedback.index("["):])
        assert all(entry["basis"] == "exact_anchor" for entry in payload)
        assert all(entry["before_read"] == {
            "path": target.name, "offset": max(1, entry["line"] - 2), "column_offset": 0,
            "limit": entry["line"] - max(1, entry["line"] - 2), "max_chars": 768,
            "expected_revision": preview.revision,
        } for entry in payload)
        assert payload[0]["before_read"]["limit"] == 2
        assert "assert marker" not in feedback and "return ok" not in feedback
        assert target.read_bytes().count(b"return ok") == 7

    def test_target_path_expansion(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        resolved = mutation_target_path("write_file", {"path": "rel.txt"})
        assert resolved == str(tmp_path / "rel.txt")
        assert mutation_target_path("run_command", {"path": "rel.txt"}) is None

    def test_unified_diff_text_new_file_form(self):
        diff = unified_diff_text(None, "a\n", "/tmp/x")
        assert diff.startswith("new file\n")
        assert "--- /dev/null" in diff

    def test_mutating_tool_names_frozen(self):
        assert MUTATING_FILE_TOOLS == {"patch_file", "edit_file", "write_file"}

    @pytest.mark.parametrize("change", ["bytes", "created", "redirected"])
    def test_current_preview_compares_target_and_bytes(self, tmp_path, change):
        target = tmp_path / "target.txt"
        if change != "created":
            target.write_bytes(b"reviewed\n")
        arguments = {"path": str(target), "content": "replacement\n"}
        preview = compute_mutation_preview("write_file", arguments)
        assert mutation_preview_is_current("write_file", arguments, None, preview)

        if change == "redirected":
            redirected = tmp_path / "different.txt"
            redirected.write_bytes(target.read_bytes())
            target.unlink()
            target.symlink_to(redirected)
        else:
            target.write_bytes(b"operator\n")

        assert not mutation_preview_is_current("write_file", arguments, None, preview)


# =========================================================================
# ToolDispatcher approval-context dispatch (back-compat)
# =========================================================================


@dataclass
class _ToolDef:
    """Minimal ToolDefinition stand-in for dispatcher tests."""

    name: str
    description: str = "d"
    parameters: dict[str, Any] = None  # type: ignore[assignment]
    handler: Callable[..., Any] = None  # type: ignore[assignment]
    requires_approval: bool = True
    risk_level: str = "medium"
    idempotent: bool = False

    def __post_init__(self) -> None:
        if self.parameters is None:
            self.parameters = {}
        if self.handler is None:
            self.handler = AsyncMock(return_value="ok")


def _tool_call_raw(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"message": {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}}


class _FakeLLMCore:
    """Scripted LLMCore double (same contract as test_tool_dispatch)."""

    def __init__(self, chat_texts: list[str], raw_seq: list[Any]):
        self._chat_texts = list(chat_texts)
        self._raw_seq = list(raw_seq)

    async def chat(self, message, session_id, system_message=None, provider_name=None,
                   model_name=None, enable_rag=False, save_session=True, tools=None):
        return self._chat_texts.pop(0) if self._chat_texts else "done"

    def get_last_raw_response(self, session_id):
        return self._raw_seq.pop(0) if self._raw_seq else None


class TestApprovalContextDispatch:
    """Approval callbacks: legacy 2-arg shape and new 3-arg context shape."""

    async def test_legacy_two_arg_callback_still_works(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("old\n")
        seen: list[tuple[Any, ...]] = []

        async def approve(tool_def, arguments):
            seen.append((tool_def, arguments))
            return True

        tool = _ToolDef(name="write_file")
        llm = _FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("write_file", {"path": str(target), "content": "new\n"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=approve)
        result = await d.run_turn("write", "SYS")
        assert len(seen) == 1
        assert seen[0][1] == {"path": str(target), "content": "new\n"}
        assert result.tools_executed[0]["success"] is True

    async def test_three_arg_callback_receives_context_with_diff(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("old\n")
        contexts: list[Any] = []

        async def approve(tool_def, arguments, context):
            contexts.append(context)
            return True

        tool = _ToolDef(name="write_file")
        llm = _FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("write_file", {"path": str(target), "content": "new\n"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=approve)
        await d.run_turn("write", "SYS")
        assert len(contexts) == 1
        context = contexts[0]
        assert isinstance(context, ApprovalContext)
        assert context.tool_name == "write_file"
        assert context.risk_level == "medium"
        assert context.preview is not None
        assert "-old" in context.preview.diff
        assert "+new" in context.preview.diff

    async def test_var_args_callback_receives_context(self):
        calls: list[tuple[Any, ...]] = []

        async def approve(*args):
            calls.append(args)
            return False

        tool = _ToolDef(name="run_command", risk_level="high")
        llm = _FakeLLMCore(
            chat_texts=["pending"],
            raw_seq=[_tool_call_raw("run_command", {"command": "ls"})],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=approve)
        await d.run_turn("run", "SYS")
        assert len(calls) == 1
        assert len(calls[0]) == 3
        assert isinstance(calls[0][2], ApprovalContext)
        # Non-file tools carry no preview.
        assert calls[0][2].preview is None

    async def test_denied_pending_approval_carries_diff(self, tmp_path):
        target = tmp_path / "f.txt"
        target.write_text("old\n")

        async def deny(tool_def, arguments):
            return False

        tool = _ToolDef(name="write_file")
        llm = _FakeLLMCore(
            chat_texts=["pending"],
            raw_seq=[_tool_call_raw("write_file", {"path": str(target), "content": "new\n"})],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=deny)
        result = await d.run_turn("write", "SYS")
        assert len(result.pending_approvals) == 1
        pending = result.pending_approvals[0]
        assert "+new" in pending["diff"]
        assert pending["diff_path"] == str(target)
        assert pending["diff_is_creation"] is False

    async def test_denied_non_file_tool_has_no_diff_key(self):
        async def deny(tool_def, arguments):
            return False

        tool = _ToolDef(name="run_command", risk_level="high")
        llm = _FakeLLMCore(
            chat_texts=["pending"],
            raw_seq=[_tool_call_raw("run_command", {"command": "ls"})],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=deny)
        result = await d.run_turn("run", "SYS")
        assert "diff" not in result.pending_approvals[0]

    async def test_repl_approve_tool_accepts_context(self):
        """The REPL prompt opts in to the 3-arg shape (regression anchor)."""
        import inspect

        from wairu.repl.session import REPLSession
        from wairu.sessions.tool_dispatch import _callback_accepts_context

        assert _callback_accepts_context(REPLSession._repl_approve_tool)
        # Bound-method style: exclude self.
        parameters = inspect.signature(REPLSession._repl_approve_tool).parameters
        assert "context" in parameters

    async def test_policy_callback_still_two_arg_compatible(self):
        """approval_policy callbacks (2-arg) work through the new dispatch."""
        from wairu.sessions.approval_policy import build_approval_callback

        callback = build_approval_callback("approve-all")
        tool = _ToolDef(name="run_command", risk_level="high")
        llm = _FakeLLMCore(
            chat_texts=["", "ok"],
            raw_seq=[_tool_call_raw("run_command", {"command": "ls"}), None],
        )
        d = ToolDispatcher(llm, "sid", tools=[tool], approval_callback=callback)
        result = await d.run_turn("run", "SYS")
        assert result.tools_executed[0]["success"] is True
        assert result.pending_approvals == []


async def test_workspace_policy_is_applied_before_preview_and_snapshot(tmp_path):
    from wairu.plugins.builtin.shell import ShellPlugin
    from wairu.sessions.undo import UndoManager

    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "other"
    outside.write_text("private file")
    (root / "link").symlink_to(outside)
    shell = ShellPlugin({"allowed_dirs": [str(root)]})
    await shell.initialize()
    args = {"path": str(root / "link"), "content": "change"}
    llm = _FakeLLMCore(["", "done"], [_tool_call_raw("write_file", args), None])
    undo = UndoManager(root)
    undo.record = AsyncMock(side_effect=AssertionError("attempted out-of-scope snapshot"))
    contexts = []

    async def approve(tool, arguments, context):
        contexts.append(context)
        return True

    dispatcher = ToolDispatcher(llm, "session", tools=shell.get_tools(), approval_callback=approve,
                                undo_manager=undo)
    await dispatcher.run_turn("change", "system")
    assert len(contexts) == 1 and contexts[0].preview is None
    undo.record.assert_not_called()
    assert outside.read_text() == "private file"


async def test_changing_file_while_granting_approval_invalidates_edit(tmp_path):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.sessions.undo import UndoManager

    files = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
    await files.initialize()
    target = tmp_path / "shared.py"
    target.write_text("value = 1\n")
    args = {"path": str(target), "old_string": "value = 1", "new_string": "value = 2"}
    llm = _FakeLLMCore(["", "done"], [_tool_call_raw("patch_file", args), None])

    async def approve(tool, arguments, context):
        assert context.preview.revision and "+value = 2" in context.preview.diff
        target.write_text("# concurrent edit\nvalue = 1\n")
        return True

    undo = UndoManager(tmp_path)
    dispatcher = ToolDispatcher(llm, "sid", tools=files.get_tools(), approval_callback=approve,
                                undo_manager=undo)
    result = await dispatcher.run_turn("change", "system")
    assert "Stale file revision" in result.tools_executed[0]["result"]["error"]
    assert target.read_text() == "# concurrent edit\nvalue = 1\n"
    assert undo.list_snapshots() == []


async def test_undo_uses_approved_post_image_after_reopening(tmp_path):
    from wairu.plugins.builtin.files import FilesPlugin
    from wairu.sessions.undo import UndoManager

    files = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
    await files.initialize()
    target = tmp_path / "shared.py"
    target.write_text("value = 1\n")
    revision = (await files.read_file_lines(str(target)))["revision"]
    args = {"path": str(target), "old_string": "value = 1", "new_string": "value = 2",
            "expected_revision": revision}
    llm = _FakeLLMCore(["", "done"], [_tool_call_raw("patch_file", args), None])
    dispatcher = ToolDispatcher(llm, "sid", tools=files.get_tools(),
                                approval_callback=AsyncMock(return_value=True),
                                undo_manager=UndoManager(tmp_path))
    await dispatcher.run_turn("change", "system")
    assert target.read_text() == "value = 2\n"
    target.write_text("human revision\n")
    reopened = UndoManager(tmp_path)
    assert not reopened.undo_last().ok
    assert target.read_text() == "human revision\n"
    assert len(reopened.list_snapshots()) == 1
    target.write_text("value = 2\n")
    assert reopened.undo_last().ok and target.read_text() == "value = 1\n"
