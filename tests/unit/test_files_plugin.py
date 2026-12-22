# tests/unit/test_files_plugin.py
"""Tests for the Files built-in plugin (list_dir, glob, grep, read_file_lines, patch_file)."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from wairu.plugins.builtin.files import FilesPlugin


@pytest.fixture
def plugin(tmp_path: Path) -> FilesPlugin:
    p = FilesPlugin(config={"allowed_dirs": [str(tmp_path)]})
    return p


@pytest.fixture
async def initialized_plugin(plugin: FilesPlugin) -> FilesPlugin:
    await plugin.initialize()
    return plugin


async def test_reference_root_opens_native_readers_without_extending_edits(tmp_path):
    from wairu.plugins.workspace import file_reference_dirs

    workspace, extra = tmp_path / "workspace", tmp_path / "extra"
    workspace.mkdir()
    extra.mkdir()
    source, hidden = extra / "source.txt", tmp_path / "outside.txt"
    source.write_text("fixture reference line\n")
    hidden.write_text("outside grant\n")
    (extra / "link.txt").symlink_to(hidden)
    files = FilesPlugin(config={"allowed_dirs": [str(workspace)]})
    await files.initialize()
    assert "outside allowed directories" in (await files.read_file_lines(str(source)))["error"]
    token = file_reference_dirs.set((str(extra),))
    try:
        listed = await files.list_dir(str(extra))
        assert [(entry["name"], entry["type"]) for entry in listed["entries"]] == [
            ("link.txt", "link"), ("source.txt", "file"),
        ]
        assert (await files.glob("*.txt", str(extra)))["matches"] == [str(source)]
        assert (await files.grep("fixture reference", str(extra)))["matches"][0]["file"] == str(source)
        assert "fixture reference line" in "".join((await files.read_file_lines(str(source)))["lines"])
        assert "outside allowed directories" in (await files.read_file_lines(str(extra / "link.txt")))["error"]
        assert "outside allowed directories" in (await files.patch_file(str(source), "fixture", "changed"))["error"]
    finally:
        file_reference_dirs.reset(token)
    assert "outside allowed directories" in (await files.read_file_lines(str(source)))["error"]
    assert source.read_text() == "fixture reference line\n"


async def test_repeated_workspace_prefix_offers_a_path_without_searching_it(tmp_path, monkeypatch):
    from wairu.plugins.builtin.shell import ShellPlugin, bound_whole_file_read
    from wairu.plugins.workspace import read_path_hint_scope

    workspace = tmp_path / "chess"
    engine = workspace / "engine"
    engine.mkdir(parents=True)
    (engine / "main.cpp").write_text("int perft();\n")
    (workspace / "jump").symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.chdir(workspace)
    files = FilesPlugin(config={"allowed_dirs": [str(workspace)]})
    shell = ShellPlugin(config={"allowed_dirs": [str(workspace)]})
    await files.initialize()
    await shell.initialize()

    assert await files.grep("perft", "chess") == {"error": "Path not found: chess"}
    missing = "chess/engine/main.cpp"
    assert await shell.read_file(missing) == {"error": f"File not found: {missing}"}
    with read_path_hint_scope(True):
        blocked = await files.grep("perft", "chess")
        assert blocked["suggested_path"] == "." and blocked["error_code"] == "workspace_path_prefix"
        assert "matches" not in blocked and "files" not in blocked
        assert (await files.grep("perft", path=blocked["suggested_path"]))["count"] == 1
        assert (await files.list_dir("chess/engine"))["suggested_path"] == "engine"
        assert (await files.read_file_lines("chess/engine/main.cpp"))["suggested_path"] == "engine/main.cpp"
        whole = await shell.read_file(missing)
        assert whole["suggested_path"] == "engine/main.cpp" and "content" not in whole
        assert (await shell.read_file(whole["suggested_path"]))["content"] == "int perft();\n"
        binding = bound_whole_file_read.set((workspace / missing, 1024))
        try:
            assert await shell.read_file(missing) == {"error": f"File not found: {missing}"}
        finally:
            bound_whole_file_read.reset(binding)
        assert "suggested_path" not in await files.glob("*.cpp", "chess/engine/main.cpp")
        assert "suggested_path" not in await files.grep("perft", "chess/missing")
        assert "suggested_path" not in await files.grep("perft", "chess/jump")
        assert "suggested_path" not in await files.grep("perft", str(workspace / "chess"))
        (workspace / "chess").mkdir()
        (workspace / "chess/same-name.txt").write_text("perft in the real child\n")
        [match] = (await files.grep("perft", "chess"))["matches"]
        assert match["file"] == str(workspace / "chess/same-name.txt")
        (engine / "ranges.py").write_text("def perft(board):\n    return 0\n")

        # Wrong-path named (symbol) and anchored requests in one batch each hit
        # the repeated-prefix hint with a public source-unavailable code and no lines.
        [named, anchored] = (await files.read_file_ranges([
            {"path": "chess/engine/ranges.py", "symbol": "perft"},
            {"path": "chess/engine/ranges.py", "anchor": "return 0"},
        ]))["results"]
        assert named["code"] == "symbol_source_unavailable"
        assert anchored["code"] == "anchor_source_unavailable"
        for blocked in (named, anchored):
            assert blocked["suggested_path"] == "engine/ranges.py"
            assert blocked["error_code"] == "workspace_path_prefix"
            assert "lines" not in blocked
        # One anchor-only manual retry succeeds with the exact line and text.
        [retried] = (await files.read_file_ranges(
            [{"path": anchored["suggested_path"], "anchor": "return 0"}],
        ))["results"]
        assert retried["anchor_line"] == 2
        assert retried["lines"] == ["2|    return 0"]
        assert "suggested_path" not in retried

    # The disabled hint policy still returns no suggested_path at all.
    [plain] = (await files.read_file_ranges(
        [{"path": "chess/engine/ranges.py", "anchor": "return 0"}],
    ))["results"]
    assert "suggested_path" not in plain and "error_code" not in plain


async def test_repeated_prefix_hint_uses_the_worker_checkout_and_its_grants(tmp_path, monkeypatch):
    from wairu.plugins.workspace import read_path_hint_scope
    from wairu.sessions.swarm_worktrees import WorkerCheckout

    origin, assignment = tmp_path / "origin", tmp_path / "assignment"
    origin.mkdir()
    assignment.mkdir()
    (assignment / "owned.txt").write_text("perft worker source\n")
    monkeypatch.chdir(origin)
    worktrees = SimpleNamespace(check_worker_checkout=lambda binding: None)
    files = FilesPlugin(config={"allowed_dirs": [str(assignment)]})
    files.worker_checkout = WorkerCheckout(worktrees, {"path": str(assignment), "owned_paths": ["owned.txt"]})
    await files.initialize()

    with read_path_hint_scope(True):
        assert (await files.grep("perft", "assignment"))["suggested_path"] == "."
        assert (await files.read_file_lines("assignment/owned.txt"))["suggested_path"] == "owned.txt"
        assert "suggested_path" not in await files.grep("perft", "origin")
        assert "suggested_path" not in await files.grep("perft", "assignment/.git/config")


class TestPluginMetadata:
    def test_name(self):
        assert FilesPlugin().name == "files"

    def test_tags(self):
        assert "filesystem" in FilesPlugin().tags
        assert "builtin" in FilesPlugin().tags

    def test_metadata(self):
        meta = FilesPlugin().get_metadata()
        assert meta.name == "files"

    def test_batched_read_catalog_is_opt_in(self):
        assert "read_file_ranges" not in {tool.name for tool in FilesPlugin().get_tools()}
        assert FilesPlugin(config={"batch_reads": False}).recorded_range_tool() is None
        [batch] = [tool for tool in FilesPlugin(config={"batch_reads": True}).get_tools()
                   if tool.name == "read_file_ranges"]
        schema = batch.parameters["ranges"]
        assert (schema["minItems"], schema["maxItems"]) == (1, 4)
        assert schema["items"]["additionalProperties"] is False
        assert batch.idempotent and not batch.requires_approval


@pytest.mark.parametrize("replay", [False, True], ids=["advertised", "saved-tool"])
async def test_batch_source_ranges_keep_order_limits_revisions_and_grants(tmp_path, replay):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "source.txt"
    source.write_text("x" * 4500 + "\nlast line\n")
    outside = tmp_path / "private.txt"
    outside.write_text("private bytes\n")
    (workspace / "outside").symlink_to(outside)
    config = {"allowed_dirs": [str(workspace)]}
    if not replay:
        config["batch_reads"] = True
    plugin = FilesPlugin(config=config)
    await plugin.initialize()
    reader = plugin.read_file_ranges
    if replay:
        reader = plugin.recorded_range_tool().handler
        assert "read_file_ranges" not in {tool.name for tool in plugin.get_tools()}

    pages = (await reader([
        {"path": str(source), "limit": 1},
        {"path": str(workspace / "outside")},
        {"path": str(source), "tail_lines": 1, "limit": 1},
    ]))["results"]
    assert len(pages[0]["lines"][0]) == 4096
    assert "outside allowed directories" in pages[1]["error"] and "private bytes" not in str(pages)
    assert pages[2]["lines"] == ["2|last line"]
    continuation = pages[0]["next_read"]
    [following] = (await reader([continuation]))["results"]
    assert following["revision"] == pages[0]["revision"] and following["lines"][0].endswith("x" * 100)
    source.write_text("new source bytes\n")
    [stale] = (await reader([continuation]))["results"]
    assert "error" in stale and "new source bytes" not in str(stale)


async def test_tail_read_accepts_redundant_count_and_rejects_conflicting_coordinates(initialized_plugin, tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("first\nsecond\nthird\nfourth\n")
    args = {"path": str(source), "max_chars": 10, "tail_lines": 2}
    original = await initialized_plugin.read_file_lines(**args)
    assert original["lines"] == ["4|fourth"] and original["next_read"]
    pinned = {**args, "expected_revision": original["revision"]}
    assert await initialized_plugin.read_file_lines(**pinned, limit=2) == original
    for coordinates in ({"limit": 1}, {"offset": 2}, {"column_offset": 1}):
        result = await initialized_plugin.read_file_lines(**pinned, **coordinates)
        assert "error" in result and "lines" not in result


async def test_batch_source_ranges_validate_all_items_before_reading(initialized_plugin, monkeypatch):
    async def unexpected_read(**kwargs):
        pytest.fail("Invalid batch started a read")

    monkeypatch.setattr(initialized_plugin, "read_file_lines", unexpected_read)
    result = await initialized_plugin.read_file_ranges([{"path": "valid.py"}, {"path": "other.py", "offset": True}])
    assert result == {"error": "Invalid read arguments at range 2.", "code": "invalid_args"}


async def test_batch_numbered_ranges_share_one_snapshot_and_preserve_continuations(initialized_plugin, tmp_path, monkeypatch):
    source, alias = tmp_path / "source.txt", tmp_path / "alias.txt"
    source.write_bytes(("first\r\n" + "x" * 65_526 + "κ\r\nlast\u2028end").encode())
    alias.symlink_to(source)
    ranges = [
        {"path": str(source), "limit": 3, "max_chars": 35},
        {"path": str(alias), "offset": 2, "limit": 1, "column_offset": 65_524, "max_chars": 20},
        {"path": str(alias), "tail_lines": 2, "max_chars": 20},
        {"path": str(source), "offset": 3, "limit": 1, "expected_revision": "sha256:" + "0" * 64},
    ]
    expected = [await initialized_plugin.read_file_lines(**request) for request in ranges]
    opened = []
    original_open = Path.open

    def count_open(path, mode="r", *args, **kwargs):
        if path == source and mode == "rb":
            opened.append(path)
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", count_open)
    assert (await initialized_plugin.read_file_ranges(ranges))["results"] == expected
    assert opened == [source]


async def test_batch_rejects_mixed_revisions_of_one_file_without_losing_unrelated_pages(
    initialized_plugin, tmp_path, monkeypatch,
):
    source, unrelated = tmp_path / "source.txt", tmp_path / "other.txt"
    source.write_text("needle\nold\n")
    unrelated.write_text("unrelated line\n")
    old = (await initialized_plugin.read_file_ranges([{"path": str(source), "anchor": "needle"}]))["results"][0]
    source.write_text("needle\nnew\n")

    async def located_before_replace(request):
        assert request.anchor == "needle"
        return old

    monkeypatch.setattr(initialized_plugin, "_read_file_range", located_before_replace)
    first, second, third = (await initialized_plugin.read_file_ranges([
        {"path": str(source), "anchor": "needle"},
        {"path": str(unrelated), "offset": 1, "limit": 1},
        {"path": str(source), "offset": 2, "limit": 1},
    ]))["results"]
    assert first["code"] == third["code"] == "range_source_changed"
    assert "lines" not in first and "lines" not in third
    assert second["lines"] == ["1|unrelated line"]


async def test_batch_anchors_use_literal_text_and_numbered_context(initialized_plugin, tmp_path):
    source = tmp_path / "source.js"
    source.write_bytes("above\r\nstate[0].active\u2028duplicate\nend\rduplicate".encode())
    unique, ambiguous, missing = (await initialized_plugin.read_file_ranges([
        {"path": str(source), "anchor": "[0].active", "before": 1, "after": 1},
        {"path": str(source), "anchor": "duplicate"},
        {"path": str(source), "anchor": "absent"},
    ]))["results"]
    assert unique["anchor_line"] == 2 and unique["lines"] == ["1|above", "2|state[0].active", "3|duplicate"]
    assert ambiguous["code"] == "anchor_ambiguous" and ambiguous["lines"] == [3, 5]
    assert ambiguous["revision"] == unique["revision"] and missing["code"] == "anchor_not_found"


async def test_batch_anchors_reject_edits_between_selection_and_page(initialized_plugin, tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_text("first\nneedle\noriginal\n")
    locate = initialized_plugin._locate_file_anchor

    def locate_then_edit(*args):
        position = locate(*args)
        source.write_text("first\nneedle\nnew bytes\n")
        return position

    monkeypatch.setattr(initialized_plugin, "_locate_file_anchor", locate_then_edit)
    [stale] = (await initialized_plugin.read_file_ranges([
        {"path": str(source), "anchor": "needle", "after": 1},
    ]))["results"]
    assert "revision changed" in stale["error"] and "new bytes" not in str(stale)


class TestListDir:
    async def test_list_dir_basic(self, initialized_plugin, tmp_path):
        (tmp_path / "a.py").write_text("print('a')")
        (tmp_path / "b.txt").write_text("hello")
        (tmp_path / "sub").mkdir()

        result = await initialized_plugin.list_dir(path=str(tmp_path))
        assert result["count"] == 3
        names = {e["name"] for e in result["entries"]}
        assert names == {"a.py", "b.txt", "sub"}
        types = {e["name"]: e["type"] for e in result["entries"]}
        assert types["sub"] == "dir"
        assert types["a.py"] == "file"

    async def test_list_dir_hidden_excluded_by_default(self, initialized_plugin, tmp_path):
        (tmp_path / ".hidden").write_text("x")
        (tmp_path / "visible").write_text("y")

        result = await initialized_plugin.list_dir(path=str(tmp_path))
        names = {e["name"] for e in result["entries"]}
        assert "visible" in names
        assert ".hidden" not in names

        result_hidden = await initialized_plugin.list_dir(
            path=str(tmp_path), include_hidden=True
        )
        names_hidden = {e["name"] for e in result_hidden["entries"]}
        assert ".hidden" in names_hidden

    async def test_list_dir_not_found(self, initialized_plugin, tmp_path):
        result = await initialized_plugin.list_dir(path=str(tmp_path / "nope"))
        assert "error" in result

    async def test_list_dir_not_a_directory(self, initialized_plugin, tmp_path):
        f = tmp_path / "f.txt"
        f.write_text("x")
        result = await initialized_plugin.list_dir(path=str(f))
        assert "error" in result


class TestGlob:
    async def test_glob_python_files(self, initialized_plugin, tmp_path):
        (tmp_path / "a.py").write_text("x")
        (tmp_path / "b.py").write_text("y")
        (tmp_path / "c.txt").write_text("z")
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "d.py").write_text("w")

        result = await initialized_plugin.glob(pattern="**/*.py", path=str(tmp_path))
        assert result["count"] == 3
        matches = {Path(m).name for m in result["matches"]}
        assert matches == {"a.py", "b.py", "d.py"}

    async def test_glob_no_matches(self, initialized_plugin, tmp_path):
        result = await initialized_plugin.glob(pattern="**/*.rs", path=str(tmp_path))
        assert result["count"] == 0
        assert result["matches"] == []

    async def test_glob_discovers_directories_and_binds_the_kind_to_its_cursor(self, initialized_plugin, tmp_path):
        root = tmp_path / "apps"
        root.mkdir()
        for name in ("desktop", "web", "ignored"):
            (root / name).mkdir()
        (root / "config.toml").touch()
        (root / "alias").symlink_to(root / "desktop", target_is_directory=True)
        (tmp_path / ".gitignore").write_text("apps/ignored/\n")

        files = await initialized_plugin.glob("apps/*", str(tmp_path))
        assert files["matches"] == [str(root / "config.toml")]
        assert "kind" not in files
        first = await initialized_plugin.glob("apps/*", str(tmp_path), kind="directory", max_results=1,
                                              include_ignored=False)
        assert first["matches"] == [str(root / "desktop")]
        cursor = first["next_search"]
        assert cursor["kind"] == "directory"
        second = await initialized_plugin.glob(**cursor)
        assert second["matches"] == [str(root / "web")] and not second["truncated"]
        assert (await initialized_plugin.glob(**{**cursor, "kind": "any"}))["code"] == "invalid_search_cursor"
        both = await initialized_plugin.glob("apps/*", str(tmp_path), kind="any", include_ignored=False)
        assert both["matches"] == [str(root / name) for name in ("config.toml", "desktop", "web")]

    async def test_glob_prunes_links_and_vcs_directories_and_reports_exact_cap(self, plugin, tmp_path):
        plugin.config["max_glob_results"] = 2
        await plugin.initialize()
        for name in ("src", "src/deep", ".git", "keep.txt"):
            (tmp_path / name).mkdir()
        for name in ("src/a.txt", "src/deep/b.txt", ".git/c.txt"):
            (tmp_path / name).write_text("hit")
        (tmp_path / "src/link.txt").symlink_to(tmp_path / "src/a.txt")
        (tmp_path / "alias").symlink_to(tmp_path / "src", target_is_directory=True)
        result = await plugin.glob("*.txt", str(tmp_path))
        assert result["matches"] == [str(tmp_path / "src/a.txt"), str(tmp_path / "src/deep/b.txt")]
        assert result["truncated"] is False
        assert (await plugin.glob("src/*.txt", str(tmp_path)))["count"] == 1
        assert (await plugin.glob("alias/*.txt", str(tmp_path)))["matches"] == []
        (tmp_path / "later.txt").write_text("hit")
        result = await plugin.glob("*.txt", str(tmp_path))
        assert result["truncated"] is True
        assert result["matches"] == [str(tmp_path / "later.txt"), str(tmp_path / "src/a.txt")]

    async def test_glob_resumes_from_another_instance_and_rejects_a_changed_prefix(self, initialized_plugin, tmp_path):
        for name in ("b.txt", "d.txt", "e.txt"):
            (tmp_path / name).touch()
        first = await initialized_plugin.glob("*.txt", str(tmp_path), max_results=1)
        assert first["matches"] == [str(tmp_path / "b.txt")]
        cursor = first["next_search"]
        reopened = FilesPlugin({"allowed_dirs": [str(tmp_path)]})
        await reopened.initialize()
        (tmp_path / "c.txt").touch()
        second = await reopened.glob(**{**cursor, "max_results": 2})
        assert second["matches"] == [str(tmp_path / "c.txt"), str(tmp_path / "d.txt")]
        assert await reopened.glob(**{**cursor, "max_results": 2}) == second
        last = await reopened.glob(**second["next_search"])
        assert last["matches"] == [str(tmp_path / "e.txt")] and "next_search" not in last
        (tmp_path / "a.txt").touch()
        assert (await reopened.glob(**cursor))["code"] == "search_changed"
        (tmp_path / "other").mkdir()
        assert (await reopened.glob(**{**cursor, "path": str(tmp_path / "other")}))["code"] == "invalid_search_cursor"


class TestGrep:
    async def test_grep_finds_matches(self, initialized_plugin, tmp_path):
        (tmp_path / "a.py").write_text("def foo():\n    return 42\n\ndef bar():\n    pass\n")
        (tmp_path / "b.py").write_text("x = 1\n")

        result = await initialized_plugin.grep(pattern="def ", path=str(tmp_path))
        assert result["count"] == 2
        contents = [m["content"] for m in result["matches"]]
        assert any("def foo" in c for c in contents)
        assert any("def bar" in c for c in contents)

    async def test_grep_respects_include(self, initialized_plugin, tmp_path):
        (tmp_path / "a.py").write_text("target_line\n")
        (tmp_path / "b.txt").write_text("target_line\n")

        result = await initialized_plugin.grep(
            pattern="target_line", path=str(tmp_path), include="*.py"
        )
        assert result["count"] == 1
        assert result["matches"][0]["file"].endswith("a.py")

    async def test_grep_invalid_regex(self, initialized_plugin, tmp_path):
        result = await initialized_plugin.grep(pattern="(unclosed", path=str(tmp_path))
        assert "error" in result

    async def test_a_line_timeout_returns_no_partial_page_and_the_next_search_works(self, initialized_plugin, tmp_path, monkeypatch):
        from wairu.plugins.builtin import files

        target = tmp_path / "mixed.txt"
        target.write_text("hit first\ncheck later\n")
        compile_regex = files.regex.compile
        first = compile_regex("hit")

        class Matcher:
            def search(self, line, *, concurrent, timeout):
                assert concurrent and 0 < timeout <= 0.5
                if line == "check later":
                    raise TimeoutError
                return first.search(line)

        with monkeypatch.context() as patch:
            patch.setattr(files.regex, "compile", lambda pattern, flags: Matcher())
            result = await initialized_plugin.grep("hit", str(target))
        assert result["code"] == "search_timeout" and "matches" not in result and "next_search" not in result
        assert (await initialized_plugin.grep("hit", str(target)))["count"] == 1

    async def test_grep_reports_clamped_caps_binary_and_meaningful_long_line_excerpt(self, plugin, tmp_path):
        plugin.config["max_grep_results"] = 1
        await plugin.initialize()
        (tmp_path / ".blob").write_bytes(b"\x00hit")
        (tmp_path / "a-ignored.txt").write_text("hit")
        (tmp_path / ".gitignore").write_text("a-ignored.txt\n")
        (tmp_path / "b.txt").write_text("hit")
        path = tmp_path / "source.live"
        path.write_bytes(("old\r\n" + "é" * 900 + "hit\u2028last").encode())
        hit, = (await plugin.grep("hit", str(path)))["matches"]
        assert hit["line"] == 2 and hit["column"] == 900 and hit["end_column"] == 903
        assert hit["content"][900 - hit["content_offset"]:] == "hit"
        reread = await plugin.read_file_lines(**hit["next_read"])
        assert reread["revision"] == hit["revision"] and reread["lines"] == [f"2|{hit['content']}"]
        selection = await plugin.grep("hit", str(tmp_path), max_results=2000)
        assert selection["count"] == 1 and selection["truncated"] is True
        assert selection["matches"][0]["file"].endswith("a-ignored.txt")
        assert selection["skipped"] == {"binary": 1}
        exact = await plugin.grep("hit", str(tmp_path), include="source.live")
        assert exact["count"] == 1 and exact["truncated"] is False
        path.write_text("hit changed")
        assert "revision changed" in (await plugin.read_file_lines(**hit["next_read"]))["error"]

    async def test_grep_discards_bytes_if_the_file_changes_during_the_snapshot(self, initialized_plugin, tmp_path, monkeypatch):
        from contextlib import contextmanager

        from wairu.plugins import lexical_search

        target = tmp_path / "live.txt"
        target.write_text("old visible hit")
        open_file = lexical_search.open_canonical_file

        @contextmanager
        def replace_after_open(path):
            with open_file(path) as source:
                class ChangingFile:
                    def fileno(self):
                        return source.fileno()

                    def read(self, limit):
                        old = source.read(limit)
                        target.write_text("new unrelated bytes with a different size")
                        return old

                yield ChangingFile()

        monkeypatch.setattr(lexical_search, "open_canonical_file", replace_after_open)
        result = await initialized_plugin.grep("hit", str(target))
        assert result["matches"] == [] and result["files_searched"] == 0
        assert result["skipped"] == {"changed_during_search": 1}

    async def test_grep_stops_at_the_byte_budget_with_complete_hits(self, initialized_plugin, tmp_path):
        path = tmp_path / "live.txt"
        path.write_text("hit α\nhit β\n")
        first = (await initialized_plugin.grep("hit", str(path)))["matches"][0]
        limit = len(json.dumps(first, ensure_ascii=False, separators=(",", ":")).encode()) + 1
        bounded = FilesPlugin({"allowed_dirs": [str(tmp_path)], "max_search_match_bytes": limit})
        await bounded.initialize()
        result = await bounded.grep("hit", str(path))
        assert result["matches"] == [first] and result["truncated"] is True
        second = await bounded.grep(**result["next_search"])
        assert second["matches"][0]["line"] == 2 and "next_search" not in second

    async def test_grep_revalidates_filter_and_exact_revisions_at_the_cursor(self, initialized_plugin, tmp_path):
        a, b = tmp_path / "a.txt", tmp_path / "b.txt"
        a.write_text("hit a\n")
        b.write_text("hit b\n")
        first = await initialized_plugin.grep("hit", str(tmp_path), "*.txt", max_results=1)
        cursor = first["next_search"]
        assert (await initialized_plugin.grep(**{**cursor, "include": "*"}))["code"] == "invalid_search_cursor"
        assert (await initialized_plugin.grep(**{**cursor, "cursor": "partial"}))["code"] == "invalid_search_cursor"
        assert (await initialized_plugin.glob("hit", str(tmp_path), cursor=cursor["cursor"]))["code"] == "invalid_search_cursor"
        assert (await initialized_plugin.grep(**cursor))["matches"][0]["file"] == str(b)
        a.write_text("hit a\nother bytes changed\n")
        assert (await initialized_plugin.grep(**cursor))["code"] == "search_changed"

        a.unlink()
        b.unlink()
        assert (await initialized_plugin.grep(**cursor))["code"] == "search_changed"

    async def test_grouped_grep_keeps_revision_bound_rows_and_the_original_cursor(self, initialized_plugin, tmp_path):
        first = tmp_path / "a.txt"
        first.write_text("hit a\n" + "é" * 800 + "hit α\n")
        second = tmp_path / "b.txt"
        second.write_text("hit β\nhit γ\n")
        query = {"pattern": "hit", "path": str(tmp_path), "include": "*.txt", "max_results": 3}
        flat = await initialized_plugin.grep(**query)
        grouped = await initialized_plugin.grep(**query, view="grouped")
        assert grouped["count"] == flat["count"] == 3 and grouped["truncated"]
        assert grouped["next_search"] == {**flat["next_search"], "view": "grouped"}
        assert [group["file"] for group in grouped["files"]] == [str(first), str(second)]
        expanded = []
        for group in grouped["files"]:
            for match in group["matches"]:
                read = {
                    **grouped["read_defaults"], "path": group["file"], "expected_revision": group["revision"],
                    "offset": match["line"], "column_offset": match["content_offset"],
                }
                page = await initialized_plugin.read_file_lines(**read)
                assert page["lines"][0].partition("|")[2].startswith(match["content"])
                expanded.append({**match, "file": group["file"], "revision": group["revision"], "next_read": read})
        assert expanded == flat["matches"]
        next_page = await initialized_plugin.grep(**grouped["next_search"])
        assert next_page["files"][0]["matches"][0]["content"] == "hit γ" and "next_search" not in next_page
        first.write_text(first.read_text() + "someone changed the snapshot\n")
        assert (await initialized_plugin.grep(**grouped["next_search"]))["code"] == "search_changed"
        assert (await initialized_plugin.grep(**query, view="invalid"))["code"] == "invalid_args"

    async def test_grep_context_shares_snapshot_and_keeps_the_cursor_exact(self, initialized_plugin, tmp_path):
        source = tmp_path / "source.txt"
        source.write_bytes(("prefix\r\nhit A\r\n" + "é" * 230 + "\u2028hit B\r\nlast\r\nhit C").encode())
        query = {"pattern": "hit", "path": str(source), "before": 1, "after": 2, "max_results": 2}
        flat = await initialized_plugin.grep(**query)
        grouped = await initialized_plugin.grep(**query, view="grouped")
        [page] = grouped["files"]
        assert [row["line"] for row in page["matches"]] == [2, 4]
        assert page["context"] == [
            {"line": 1, "content": "prefix"}, {"line": 3, "content": "é" * 200, "truncated": True},
            {"line": 5, "content": "last"}, {"line": 6, "content": "hit C"},
        ]
        assert [row["line"] for row in flat["matches"][0]["context"]] == [1, 3, 4]
        assert await initialized_plugin.read_file_lines(**flat["matches"][0]["next_read"]) == (
            await initialized_plugin.read_file_lines(query["path"], offset=2, limit=1, max_chars=1024,
                                                    expected_revision=page["revision"])
        )
        cursor = grouped["next_search"]
        assert (cursor["before"], cursor["after"]) == (1, 2)
        assert (await initialized_plugin.grep(**cursor))["files"][0]["context"] == [{"line": 5, "content": "last"}]
        assert (await initialized_plugin.grep(**{**cursor, "after": 1}))["code"] == "invalid_search_cursor"
        source.write_bytes(source.read_bytes().replace(b"prefix", b"change"))
        assert (await initialized_plugin.grep(**cursor))["code"] == "search_changed"
        assert (await initialized_plugin.grep("hit", str(source), after=25))["code"] == "invalid_args"

    async def test_grep_refuses_an_ancestor_replaced_with_a_link_during_open(self, tmp_path, monkeypatch):
        import os

        real_open = os.open
        if real_open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
            pytest.skip("requires directory-relative no-follow opens")
        root = tmp_path / "workspace"
        original = root / "source"
        outside = tmp_path / "other"
        original.mkdir(parents=True)
        outside.mkdir()
        (original / "test.txt").write_text("original hit")
        (outside / "test.txt").write_text("unrelated outside hit")
        tool = FilesPlugin({"allowed_dirs": [str(root)]})
        await tool.initialize()
        swapped = False

        def replace_directory(name, *args, **kwargs):
            nonlocal swapped
            if name == "source" and kwargs.get("dir_fd") is not None and not swapped:
                original.rename(root / "displaced")
                original.symlink_to(outside, target_is_directory=True)
                swapped = True
            return real_open(name, *args, **kwargs)

        monkeypatch.setattr(os, "open", replace_directory)
        monkeypatch.setattr(os, "supports_dir_fd", os.supports_dir_fd | {replace_directory})
        result = await tool.grep("hit", str(original / "test.txt"))
        assert swapped and result["matches"] == []
        assert result["skipped"] == {"unavailable_file": 1}


@pytest.mark.parametrize("cancel", [False, True])
async def test_search_deadline_and_cancellation_release_the_worker(cancel, initialized_plugin, tmp_path, monkeypatch):
    from wairu.plugins.builtin import files

    started, retired = Event(), Event()
    path = tmp_path / "healthy.txt"
    path.write_text("healthy match\n")

    def held_scan(*args, budget, **kwargs):
        started.set()
        try:
            while not budget.stop.wait(0.005):
                budget.check()
            budget.check()
        finally:
            retired.set()

    monkeypatch.setattr(files, "discover_files", held_scan)
    initialized_plugin.search_timeout = 5 if cancel else 0.15
    task = asyncio.create_task(initialized_plugin.glob("*", str(tmp_path)))
    assert await asyncio.to_thread(started.wait, 2)
    assert (await initialized_plugin.grep("healthy", str(path)))["count"] == 1
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        result = await asyncio.wait_for(task, timeout=2)
        assert result["code"] == "search_timeout" and "next_search" not in result
    assert await asyncio.to_thread(retired.wait, 2)


async def test_search_prunes_ignored_trees_and_applies_nested_rules_to_each_page(initialized_plugin, tmp_path, monkeypatch):
    from wairu.plugins import lexical_search

    generated = tmp_path / "generated"
    nested = tmp_path / "src"
    generated.mkdir()
    nested.mkdir()
    git_rules = tmp_path / ".gitignore"
    git_rules.write_text("/generated/\nblocked.txt\nsrc/extra.txt\n")
    (tmp_path / ".rgignore").write_text("!src/extra.txt\n")
    (nested / ".ignore").write_text("*.txt\n!keep.txt\n")
    for name in ("a.txt", "blocked.txt", "generated/result.txt", "src/keep.txt", "src/extra.txt", "src/skipped.txt"):
        (tmp_path / name).write_text("marker\n")
    assert (await initialized_plugin.glob("*.txt", str(tmp_path)))["count"] == 6

    open_directory = lexical_search.open_canonical_directory

    def checked_directory(path):
        if path == generated:
            pytest.fail("An ignored directory must be pruned before opening it")
        return open_directory(path)

    monkeypatch.setattr(lexical_search, "open_canonical_directory", checked_directory)
    glob = await initialized_plugin.glob("*.txt", str(tmp_path), include_ignored=False)
    assert glob["matches"] == [str(tmp_path / name) for name in ("a.txt", "src/extra.txt", "src/keep.txt")]
    scoped = await initialized_plugin.glob("*.txt", str(nested), include_ignored=False)
    assert scoped["matches"] == glob["matches"][1:]
    assert (await initialized_plugin.glob("*.txt", str(generated), include_ignored=False))["matches"] == []
    assert (await initialized_plugin.grep("marker", str(tmp_path / "blocked.txt"), include_ignored=False))["matches"] == []

    first = await initialized_plugin.grep("marker", str(tmp_path), "*.txt", max_results=1, include_ignored=False)
    assert first["matches"][0]["file"] == str(tmp_path / "a.txt")
    cursor = first["next_search"]
    assert cursor["include_ignored"] is False
    assert (await initialized_plugin.grep(**{**cursor, "include_ignored": True}))["code"] == "invalid_search_cursor"
    git_rules.write_text("/generated/\nblocked.txt\nsrc/extra.txt\na.txt\n")
    assert (await initialized_plugin.grep(**cursor))["code"] == "search_changed"


async def test_unreadable_project_rules_do_not_silently_expand_filtered_search(initialized_plugin, tmp_path):
    (tmp_path / ".ignore").write_bytes(b"\xff\xff")
    (tmp_path / "candidate.txt").write_text("content\n")
    filtered = await initialized_plugin.glob("*.txt", str(tmp_path), include_ignored=False)
    assert filtered["code"] == "ignore_rules_unavailable" and "matches" not in filtered
    assert (await initialized_plugin.glob("*.txt", str(tmp_path)))["count"] == 1


async def test_native_search_filters_dependencies_before_entering_them(initialized_plugin, tmp_path, monkeypatch):
    from wairu.plugins import lexical_search

    for name in (".venv", "src/node_modules", "build"):
        directory = tmp_path / name
        directory.mkdir(parents=True)
        (directory / "entry.txt").write_text("marker\n")
    (tmp_path / "top.txt").write_text("marker\n")
    assert (await initialized_plugin.glob("**/*", str(tmp_path)))["count"] == 4

    original_open = lexical_search.open_canonical_directory

    def checked_directory(path):
        assert path.name not in {".venv", "node_modules"}
        return original_open(path)

    monkeypatch.setattr(lexical_search, "open_canonical_directory", checked_directory)
    first = await initialized_plugin.glob("**/*", str(tmp_path), max_results=1, include_dependencies=False)
    assert first["matches"] == [str(tmp_path / "build/entry.txt")]
    assert first["next_search"]["include_dependencies"] is False
    assert (await initialized_plugin.glob(**first["next_search"]))["matches"] == [str(tmp_path / "top.txt")]
    assert (await initialized_plugin.glob(**{**first["next_search"], "include_dependencies": True}))["code"] == (
        "invalid_search_cursor"
    )
    matches = await initialized_plugin.grep("marker", str(tmp_path), view="grouped", include_dependencies=False)
    assert [file["file"] for file in matches["files"]] == [str(tmp_path / name) for name in ("build/entry.txt", "top.txt")]


class TestReadFileLines:
    async def test_read_file_lines_basic(self, initialized_plugin, tmp_path):
        f = tmp_path / "lines.txt"
        f.write_text("line1\nline2\nline3\n")

        result = await initialized_plugin.read_file_lines(path=str(f))
        assert result["total_lines"] == 3
        assert result["lines"][0] == "1|line1"
        assert result["lines"][2] == "3|line3"

    async def test_read_file_lines_offset_limit(self, initialized_plugin, tmp_path):
        f = tmp_path / "lines.txt"
        f.write_text("".join(f"line{i}\n" for i in range(1, 21)))

        result = await initialized_plugin.read_file_lines(
            path=str(f), offset=5, limit=3
        )
        assert result["offset"] == 5
        assert result["limit"] == 3
        assert len(result["lines"]) == 3
        assert result["lines"][0] == "5|line5"
        assert result["lines"][2] == "7|line7"

    async def test_read_file_lines_not_found(self, initialized_plugin, tmp_path):
        result = await initialized_plugin.read_file_lines(path=str(tmp_path / "nope"))
        assert "error" in result

    async def test_long_line_continuations_partition_unicode_and_keep_the_original_range(self, initialized_plugin, tmp_path):
        reader = initialized_plugin
        reader.max_read_size = 7
        path = tmp_path / "long.txt"
        path.write_bytes("outside\r\nα|😀βΩ漢字 and more\r\nz\r\nexcluded".encode())
        arguments = {"path": str(path), "offset": 2, "limit": 2}
        collected = {2: "", 3: ""}
        for _ in range(10):
            page = await reader.read_file_lines(**arguments)
            assert page["lines"] and sum(map(len, page["lines"])) <= 7
            for rendered in page["lines"]:
                number, _, segment = rendered.partition("|")
                collected[int(number)] += segment
            if not page["truncated"]:
                assert "next_read" not in page
                break
            arguments = page["next_read"]
            assert arguments["expected_revision"] == page["revision"]
            assert arguments["offset"] + arguments["limit"] - 1 == 3
        else:
            pytest.fail("Reader did not make progress")
        assert collected == {2: "α|😀βΩ漢字 and more", 3: "z"}

    async def test_changed_revision_and_invalid_columns_return_no_fragments(self, initialized_plugin, tmp_path):
        reader = initialized_plugin
        reader.max_read_size = 6
        path = tmp_path / "changing"
        path.write_text("abcdefg")
        page = await reader.read_file_lines(str(path))
        assert page["lines"] == ["1|abcd"]
        path.write_text("ABCDEFG")
        stale = await reader.read_file_lines(**page["next_read"])
        assert "revision changed" in stale["error"] and "lines" not in stale
        for offset, column in [(1, -1), (1, 8), (2, 1)]:
            assert "error" in await reader.read_file_lines(str(path), offset, column_offset=column)
        assert (await reader.read_file_lines(str(path), offset=2))["lines"] == []
        reader.max_read_size = 2
        assert "budget" in (await reader.read_file_lines(str(path)))["error"]


class TestPatchFile:
    async def test_patch_file_creates_new(self, initialized_plugin, tmp_path):
        target = tmp_path / "new.py"
        result = await initialized_plugin.patch_file(
            path=str(target), old_string="", new_string="print('hi')\n"
        )
        assert result["created"] is True
        assert target.read_text() == "print('hi')\n"

    async def test_patch_file_replaces_unique(self, initialized_plugin, tmp_path):
        f = tmp_path / "code.py"
        f.write_text("old_value = 1\nother = 2\n")
        result = await initialized_plugin.patch_file(
            path=str(f), old_string="old_value = 1", new_string="new_value = 42"
        )
        assert result["replaced"] == 1
        content = f.read_text()
        assert "new_value = 42" in content
        assert "old_value" not in content

    async def test_patch_file_rejects_non_unique(self, initialized_plugin, tmp_path):
        f = tmp_path / "dup.txt"
        f.write_text("dup\ndup\ndup\n")
        result = await initialized_plugin.patch_file(
            path=str(f), old_string="dup", new_string="x"
        )
        assert result["replaced"] == 0
        assert "error" in result
        # File unchanged
        assert f.read_text() == "dup\ndup\ndup\n"

    async def test_patch_file_not_found(self, initialized_plugin, tmp_path):
        result = await initialized_plugin.patch_file(
            path=str(tmp_path / "missing.txt"),
            old_string="something",
            new_string="else",
        )
        assert "error" in result

    async def test_patch_file_old_string_missing(self, initialized_plugin, tmp_path):
        f = tmp_path / "c.txt"
        f.write_text("hello world\n")
        result = await initialized_plugin.patch_file(
            path=str(f), old_string="not present", new_string="x"
        )
        assert "error" in result
        assert result["replaced"] == 0


class TestAllowedDirsEnforcement:
    async def test_outside_allowed_dirs_blocked(self, initialized_plugin, tmp_path, tmp_path_factory):
        elsewhere = tmp_path_factory.mktemp("elsewhere")
        (elsewhere / "secret.txt").write_text("secret\n")
        result = await initialized_plugin.read_file_lines(path=str(elsewhere / "secret.txt"))
        assert "error" in result
        assert "allowed" in result["error"]


class TestEditFile:
    async def test_edit_file_applies_multiple_edits(self, initialized_plugin, tmp_path):
        f = tmp_path / "code.py"
        f.write_text("a = 1\nb = 2\nc = 3\n")
        result = await initialized_plugin.edit_file(
            path=str(f),
            edits=[
                {"old": "a = 1", "new": "a = 10"},
                {"old": "c = 3", "new": "c = 30"},
            ],
        )
        assert result["applied"] == 2
        assert result["failed"] == 0
        content = f.read_text()
        assert "a = 10" in content
        assert "c = 30" in content
        assert "b = 2" in content

    async def test_edit_file_partial_failure_keeps_none(self, initialized_plugin, tmp_path):
        # If one edit fails uniqueness, nothing is written.
        f = tmp_path / "dup.txt"
        f.write_text("x\nx\n")
        result = await initialized_plugin.edit_file(
            path=str(f),
            edits=[{"old": "x", "new": "y"}],
        )
        assert result["applied"] == 0
        assert result["failed"] == 1
        assert "errors" in result
        assert f.read_text() == "x\nx\n"

    async def test_edit_file_distinguishes_a_missing_replacement_from_deletion(self, initialized_plugin, tmp_path):
        target = tmp_path / "quote.py"
        target.write_text("before\nkeep\n")
        malformed = [{"old": "before\n", "new_string": "after\n"}]
        refused = await initialized_plugin.edit_file(str(target), malformed, atomic=True)
        assert refused["applied"] == 0 and refused["failed"] == 1
        assert "supply the replacement as 'new'" in refused["error"]
        assert target.read_text() == "before\nkeep\n"

        deleted = await initialized_plugin.edit_file(str(target), [{"old": "before\n", "new": ""}], atomic=True)
        assert deleted["applied"] == 1
        assert target.read_text() == "keep\n"

    @pytest.mark.parametrize("atomic", [False, True])
    async def test_edit_file_mixed_success_and_ambiguity(self, initialized_plugin, tmp_path, atomic):
        f = tmp_path / "mixed.txt"
        f.write_bytes(b"unique\r\nduplicate\r\nduplicate\r\n")
        result = await initialized_plugin.edit_file(path=str(f), atomic=atomic, edits=[
            {"old": "unique", "new": "changed"},
            {"old": "duplicate", "new": "ambiguous"},
        ])
        assert result["applied"] == (0 if atomic else 1) and result["failed"] == 1
        assert result["errors"] == ["edit 1: old text appears 2 times (not unique)"]
        assert ("revision" in result) is not atomic
        assert f.read_bytes() == (b"unique" if atomic else b"changed") + b"\r\nduplicate\r\nduplicate\r\n"

    async def test_atomic_edit_file_preserves_a_write_after_its_implicit_read(self, initialized_plugin, tmp_path, monkeypatch):
        from wairu.plugins.builtin import files

        target = tmp_path / "concurrent.txt"
        target.write_bytes(b"original\n")
        apply = files.apply_text_edits

        def propose_then_write(content, edits, **kwargs):
            proposal = apply(content, edits, **kwargs)
            target.write_bytes(b"external change\n")
            return proposal

        monkeypatch.setattr(files, "apply_text_edits", propose_then_write)
        result = await initialized_plugin.edit_file(str(target), [{"old": "original", "new": "replacement"}], atomic=True)
        assert "Stale file revision" in result["error"]
        assert target.read_bytes() == b"external change\n"

    async def test_edit_file_missing_old_reports_error(self, initialized_plugin, tmp_path):
        f = tmp_path / "c.txt"
        f.write_text("hello\n")
        result = await initialized_plugin.edit_file(
            path=str(f),
            edits=[{"old": "not there", "new": "z"}],
        )
        assert result["applied"] == 0
        assert result["failed"] == 1

    async def test_edit_file_empty_edits_rejected(self, initialized_plugin, tmp_path):
        f = tmp_path / "c.txt"
        f.write_text("hi\n")
        result = await initialized_plugin.edit_file(path=str(f), edits=[])
        assert "error" in result

    async def test_edit_file_not_found(self, initialized_plugin, tmp_path):
        result = await initialized_plugin.edit_file(
            path=str(tmp_path / "nope.txt"),
            edits=[{"old": "a", "new": "b"}],
        )
        assert "error" in result


async def test_workspace_roots_apply_to_both_file_plugins(tmp_path):
    from wairu.plugins.builtin.shell import ShellPlugin

    root = tmp_path / "workspace"
    root.mkdir()
    sibling = tmp_path / "workspace-copy"
    sibling.mkdir()
    outside = sibling / "example.txt"
    outside.write_text("original")
    (root / "linked").symlink_to(sibling, target_is_directory=True)
    cfg = {"allowed_dirs": [str(root)]}
    files, shell = FilesPlugin(cfg), ShellPlugin(cfg)
    await files.initialize()
    await shell.initialize()
    for path in (str(outside), str(root / "linked" / outside.name)):
        assert "error" in await files.read_file_lines(path)
        assert "error" in await shell.read_file(path)
        assert "error" in await shell.write_file(path, "changed")
    assert outside.read_text() == "original"
    assert "error" in await files.glob("../*/*", str(root))
    assert "error" in await files.grep("original", str(root), include="../*/*")
    assert (await files.glob("linked/*", str(root)))["matches"] == []
    assert (await shell.write_file(str(root / "ok"), "in scope"))["written"]


@pytest.mark.parametrize("tool", ["patch_file", "edit_file"])
async def test_unpinned_replacement_preserves_a_save_after_the_read(initialized_plugin, tmp_path, monkeypatch, tool):
    from wairu.plugins.builtin import files

    target = tmp_path / "source.py"
    target.write_bytes(b"value = 1\n")
    saved = b"value = 1\n# operator save\n"
    read = files.read_editable

    def save_after_read(path, expected):
        snapshot = read(path, expected)
        path.write_bytes(saved)
        return snapshot

    monkeypatch.setattr(files, "read_editable", save_after_read)
    if tool == "patch_file":
        result = await initialized_plugin.patch_file(str(target), "value = 1", "value = 2")
    else:
        result = await initialized_plugin.edit_file(str(target), [{"old": "value = 1", "new": "value = 2"}])
    assert result.get("error_code") == "stale_target"
    assert target.read_bytes() == saved


@pytest.mark.parametrize("name", ["patch_file", "edit_file"])
@pytest.mark.parametrize("pinned", [False, True])
async def test_edit_and_preview_preserve_mixed_newlines_and_bom(initialized_plugin, tmp_path, name, pinned):
    from wairu.sessions.mutation_preview import compute_mutation_preview

    target = tmp_path / "mixed.txt"
    target.write_bytes(b"\xef\xbb\xbftop\nold one\r\nold two\r\nlast")
    target.chmod(0o750)
    old, new = "old one\nold two", "new one\nnew two"
    args = {"path": str(target)}
    if name == "patch_file":
        args.update(old_string=old, new_string=new)
    else:
        args["edits"] = [{"old": old, "new": new}]
    preview = compute_mutation_preview(name, args)
    assert preview.error is None and "+new one\r\n" in preview.diff
    if pinned:
        args["expected_revision"] = preview.revision
    result = await getattr(initialized_plugin, name)(**args)
    assert "error" not in result
    assert target.read_bytes() == b"\xef\xbb\xbftop\nnew one\r\nnew two\r\nlast"
    assert target.stat().st_mode & 0o777 == 0o750


@pytest.mark.parametrize("original", [b"target\xffend", b"target\0end"])
async def test_targeted_edit_refuses_lossy_bytes(initialized_plugin, tmp_path, original):
    target = tmp_path / "binary"
    target.write_bytes(original)
    result = await initialized_plugin.patch_file(str(target), "target", "updated")
    assert result["error"] and target.read_bytes() == original
