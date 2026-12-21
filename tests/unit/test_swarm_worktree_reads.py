"""Managed worktree range receipts must match their admitted checkout."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from wairu.plugins.builtin.files import FilesPlugin
from wairu.plugins.builtin.subagents import SubagentsPlugin
from wairu.plugins.text_edits import file_revision
from wairu.sessions.batch_patch import PATCH_FILES, bound_patch
from wairu.sessions.coding_receipts import UnsettledTurn
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_reads import verify_worktree_feedback
from wairu.sessions.swarm_streams import matches_refreshed_patch
from wairu.sessions.swarm_worktrees import WorkerCheckout


@pytest.mark.asyncio
async def test_worktree_range_opt_in_preserves_the_recorded_reader_catalog():
    worker = SubagentsPlugin({})
    await worker.initialize()

    async def configure_parent(*, batch_reads):
        files = FilesPlugin({"batch_reads": batch_reads})
        await files.initialize()
        worker._parent_dispatcher = SimpleNamespace(
            tool_allowlist=None,
            list_tool_entries=lambda: [(tool, None) for tool in files.get_tools()],
            _retains_tool_requests=lambda: False,
        )

    await configure_parent(batch_reads=False)
    _, legacy = worker.worktree_scope()
    await configure_parent(batch_reads=True)
    _, current = worker.worktree_scope()
    assert {row["schema"]["name"] for row in current} - {row["schema"]["name"] for row in legacy} == {
        "read_file_ranges",
    }
    assert worker.worktree_scope(admitted=legacy)[1] == legacy
    assert worker.worktree_scope(admitted_digest=contract_digest(legacy))[1] == legacy


@pytest.mark.asyncio
async def test_worktree_patch_syntax_is_pinned_by_saved_catalog_and_digest(tmp_path):
    files = FilesPlugin({})
    await files.initialize()
    dispatcher = SimpleNamespace(
        tool_allowlist=None,
        list_tool_entries=lambda: [(tool, None) for tool in files.get_tools()],
        _retains_tool_requests=lambda: True,
    )
    legacy = SubagentsPlugin({"revisioned_line_patches": False})
    current = SubagentsPlugin({})
    for worker in (legacy, current):
        await worker.initialize()
        worker.configure_parent(dispatcher=dispatcher)
    _, legacy_catalog = legacy.worktree_scope()
    _, line_catalog = current.worktree_scope()
    assert legacy_catalog[:-1] == line_catalog[:-1] and legacy_catalog[-1] != line_catalog[-1]
    checkout = WorkerCheckout(SimpleNamespace(check_worker_checkout=lambda _: None), {
        "path": str(tmp_path), "owned_paths": ["assigned.txt"],
    })

    for worker, catalog, expected in ((legacy, line_catalog, True), (current, legacy_catalog, False)):
        for options in ({"admitted": catalog}, {"admitted_digest": contract_digest(catalog)}):
            entries, saved = worker.worktree_scope(**options)
            assert saved == catalog
            mounted = dict((tool.name, tool) for tool, _ in worker._mount_worktree(checkout, entries, saved))
            assert bound_patch(mounted[PATCH_FILES]).line_edits is expected
            darwin = dict((tool.name, tool) for tool, _ in worker._mount_worktree(
                checkout, entries, saved, line_edits=not expected,
            ))
            assert bound_patch(darwin[PATCH_FILES]).line_edits is not expected


def test_refreshed_patch_keeps_every_operand_and_pins_each_revision():
    literal = [{"old": "before", "new": "after"}]
    original = {
        "first.txt": {"path": "first.txt", "expected_revision": "old-first", "edits": literal},
        "second.txt": {"path": "second.txt", "move_to": "moved.txt"},
        "third.txt": {"path": "third.txt", "expected_revision": "same-third", "edits": literal},
    }
    revisions = {"first.txt": "current-first", "second.txt": "current-second"}
    arguments = {"files": [
        {**original["second.txt"], "expected_revision": revisions["second.txt"]},
        {"path": "first.txt", "expected_revision": revisions["first.txt"],
         "line_edits": [{"start_line": 2, "end_line": 2, "lines": ["after"]}]},
        original["third.txt"],
    ]}

    def matches(args):
        return matches_refreshed_patch({"name": PATCH_FILES, "arguments": args}, (original, revisions))

    assert matches(arguments)
    assert not matches({"files": arguments["files"][:2]})
    assert not matches_refreshed_patch({"name": PATCH_FILES, "arguments": arguments}, (original, None))
    for position, changes in (
        (0, {"move_to": "elsewhere.txt"}),
        (1, {"expected_revision": revisions["second.txt"]}),
        (2, {"edits": [{"old": "before", "new": "different"}]}),
        (2, {"path": "first.txt"}),
    ):
        bad = deepcopy(arguments)
        bad["files"][position].update(changes)
        assert not matches(bad)


@pytest.mark.asyncio
async def test_worktree_glob_pages_at_the_admitted_byte_limit(tmp_path):
    paths = [tmp_path / f"{name}.txt" for name in ("alpha", "bravo")]
    for path in paths:
        path.touch()
    limit = len(str(paths[0]).encode("utf-8")) + 3  # quotes and separator
    files = FilesPlugin({"allowed_dirs": [str(tmp_path)], "max_search_match_bytes": limit})
    await files.initialize()
    worker = SubagentsPlugin({})
    await worker.initialize()
    worker._parent_dispatcher = SimpleNamespace(
        tool_allowlist=None,
        list_tool_entries=lambda: [(tool, None) for tool in files.get_tools()],
        _retains_tool_requests=lambda: False,
    )
    entries, catalog = worker.worktree_scope()
    checkout = WorkerCheckout(SimpleNamespace(check_worker_checkout=lambda _: None), {
        "path": str(tmp_path), "owned_paths": ["alpha.txt"],
    })

    assert worker.worktree_scope(admitted_digest=contract_digest(catalog))[1] == catalog
    mounted = dict((tool.name, tool.handler) for tool, _ in worker._mount_worktree(checkout, entries, catalog))
    first = await mounted["glob"]("*.txt", str(tmp_path))
    assert first["matches"] == [str(paths[0])]
    second = await mounted["glob"](**first["next_search"])
    assert second["matches"] == [str(paths[1])] and not second["truncated"]


@pytest.mark.asyncio
async def test_worktree_range_feedback_tracks_the_latest_file_revision(tmp_path):
    root = tmp_path / "assignment"
    root.mkdir()
    source = root / "source.txt"
    source.write_text("before\nretained\n")
    other = root / "other.txt"
    other.write_text("separate file\n")
    checkout = WorkerCheckout(SimpleNamespace(check_worker_checkout=lambda _: None), {
        "path": str(root), "owned_paths": ["source.txt"],
    })
    files = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
    await files.initialize()
    files.worker_checkout = checkout
    ranges = [{"path": "source.txt", "offset": 1, "limit": 1},
              {"path": "other.txt", "offset": 1, "limit": 1},
              {"path": "./source.txt", "offset": 2, "limit": 1}]
    payload = await files.read_file_ranges(ranges)
    calls = [{"name": "read_file_ranges", "arguments": {"ranges": ranges}}]
    results = [{"success": True, "result": payload}]
    verify_worktree_feedback(checkout, calls, results)

    shuffled = {"results": [payload["results"][1], payload["results"][0], payload["results"][2]]}
    with pytest.raises(UnsettledTurn, match="no longer matches its path"):
        verify_worktree_feedback(checkout, calls, [{"success": True, "result": shuffled}])

    source.write_text("after\nretained\n")
    with pytest.raises(UnsettledTurn, match="file changed: source.txt"):
        verify_worktree_feedback(checkout, calls, results)

    calls.append({"name": "patch_file", "arguments": {"path": "source.txt"}})
    results.append({"success": True, "result": {"path": str(source), "revision": file_revision(source)}})
    verify_worktree_feedback(checkout, calls, results)
