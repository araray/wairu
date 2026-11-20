"""A recovered result describes the observed target and the approved edit's scope."""

from types import SimpleNamespace

import pytest

from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.shell import ShellPlugin
from wairu.sessions.coding_receipts import UnsettledTurn, reconcile_edit
from wairu.sessions.mutation_preview import compute_mutation_preview
from wairu.sessions.tool_dispatch import tool_outcome_ok


@pytest.mark.parametrize(
    "plugin,name,args,ok",
    [
        (FilesPlugin, "patch_file", {"old_string": "old", "new_string": "new"}, True),
        (ShellPlugin, "write_file", {"content": "new"}, True),
        (FilesPlugin, "edit_file", {"edits": [{"old": "old", "new": "new"}]}, True),
        (
            FilesPlugin,
            "edit_file",
            {"edits": [{"old": "missing"}, {"old": "old", "new": "new"}]},
            False,
        ),
    ],
)
async def test_compare_approved_postimage_and_preserve_partial_failure(
    tmp_path, plugin, name, args, ok
):
    root = tmp_path / "workspace"
    root.mkdir()
    target = root / "file"
    if name != "write_file":
        target.write_text("old")
    args = {"path": str(target), **args}
    session_plugin = plugin({"allowed_dirs": [str(root)]})
    await session_plugin.initialize()
    tool = next(t for t in session_plugin.get_tools() if t.name == name)
    preview = compute_mutation_preview(name, args, definition=tool)
    proof = {
        "path": preview.path,
        "before": preview.revision,
        "after": preview.proposed_revision,
        "failed_edits": preview.failed_edits,
    }
    call = {"id": "call", "name": name, "arguments": args}
    with pytest.raises(UnsettledTurn):
        reconcile_edit(call, tool, proof)
    await tool.handler(**args, expected_revision=preview.revision)
    observed = reconcile_edit(call, tool, proof)
    assert observed["recovery"] == "post_image_observed"
    assert tool_outcome_ok(name, observed) is ok
    # A lookalike remote tool must never gain local file-receipt semantics.
    with pytest.raises(UnsettledTurn):
        reconcile_edit(
            call, SimpleNamespace(name=name, handler=lambda: None, execution_target="remote"), proof
        )

    class CustomPlugin(plugin):
        pass

    # An extension can inherit this method and customize how its owner resolves paths.
    derived = CustomPlugin({"allowed_dirs": [str(root)]})
    await derived.initialize()
    inherited = next(t for t in derived.get_tools() if t.name == name)
    with pytest.raises(UnsettledTurn):
        reconcile_edit(call, inherited, proof)
    outside = tmp_path / "other"
    target.rename(outside)
    target.symlink_to(outside)
    with pytest.raises(UnsettledTurn):
        reconcile_edit(call, tool, proof)
