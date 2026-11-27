"""Exercise the file grants, literal selection, and quote snapshot."""

import hashlib

import pytest

pytest.importorskip("avui")

from avui.widget import WidgetConfig
from avui.widgets import AgentComposer

from wairu.plugins.lexical_search import SearchBudget
from wairu.tui import file_picker
from wairu.tui.file_picker import DraftFiles, format_mention, mention_at_cursor


def test_path_picker_respects_roots_ignore_rules_and_literal_paths(tmp_path):
    workspace = tmp_path / "project"
    source = workspace / "src"
    source.mkdir(parents=True)
    (workspace / ".gitignore").write_text("src/ignored-*\n")
    (workspace / "notes-secret.txt").write_text("outside the grant")
    (source / "notes v2.md").write_text("actual match")
    (source / "ignored-notes.md").write_text("ignored")
    (source / "notes-link").symlink_to(workspace / "notes-secret.txt")
    (source / ".git").mkdir()
    (source / ".git" / "notes").write_text("metadata")
    files = DraftFiles(workspace, (".",), directory=source)

    assert files.suggestions("NOTES", SearchBudget(2)) == (["notes v2.md"], False)
    with pytest.raises(PermissionError):
        files.quote("../notes-secret.txt 1")
    with pytest.raises(PermissionError):
        files.quote("notes-link 1")
    with pytest.raises(ValueError, match="displayable"):
        files.quote(".git/notes 1")


def test_parent_paths_stay_relative_to_the_launch_directory(tmp_path):
    child = tmp_path / "src"
    child.mkdir()
    target = tmp_path / "README.md"
    original = "intro\r\n  café\r\nexample\r\n".encode()
    target.write_bytes(original)
    files = DraftFiles(tmp_path, (), directory=child)

    assert files.suggestions("../README", SearchBudget(2)) == (["../README.md"], False)
    quote = files.quote("../README.md 2 3")
    assert quote == (
        'Quoted "../README.md" lines 2-3 (sha256:' + hashlib.sha256(original).hexdigest()
        + ")\n```\n2|  café\n3|example\n```\n"
    )


def test_literal_directory_prefix_scans_only_that_directory(tmp_path, monkeypatch):
    subtree = tmp_path / "src" / "parser"
    subtree.mkdir(parents=True)
    (tmp_path / ".gitignore").write_text("src/parser/target-private*\n")
    (subtree / "target.md").touch()
    (subtree / "target-private.md").touch()
    roots = []
    discover = file_picker.discover_files

    def track(root, *args, **kwargs):
        roots.append(root)
        return discover(root, *args, **kwargs)

    monkeypatch.setattr(file_picker, "discover_files", track)
    files = DraftFiles(tmp_path, ("src",))

    assert files.suggestions("src/parser/target", SearchBudget(2)) == (["src/parser/target.md"], False)
    assert roots == [subtree]


def test_mixed_file_selection_uses_scoped_references_and_pins_local_images(tmp_path):
    from base64 import b64decode

    workspace = tmp_path / "workspace"
    (workspace / "docs").mkdir(parents=True)
    notes = workspace / "docs" / "notes v2.md"
    notes.write_text("This file remains a path reference")
    image = tmp_path / "a screenshot.gif"
    encoded = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
    image.write_bytes(b64decode(encoded))
    files = DraftFiles(workspace, ("docs",))

    references, images = files.prepare_attachments((image, notes, notes.parent), ())
    image.unlink()
    assert references == ["docs/notes v2.md", "docs/"]
    assert images == [{"data": encoded, "media_type": "image/gif"}]
    with pytest.raises(ValueError, match="PNG, JPEG"):
        files.prepare_attachments((notes,), (), image_only=True)


@pytest.mark.parametrize(
    ("data", "args", "message"),
    [
        (b"x\n", "2 3", "line count 1"),
        (b"x\n", "0", "numbered from 1"),
        (b"x\n", "1 201", "200 consecutive"),
        (b"bad\x00text", "1", "regular UTF-8"),
        (b"bad\xfftext", "1", "require UTF-8"),
        (b"bad\x1b[31mtext", "1", "terminal control"),
        (b"x" * 13000, "1", "12 KiB"),
    ],
)
def test_file_quote_rejects_partial_or_altered_excerpts(tmp_path, data, args, message):
    (tmp_path / "sample.txt").write_bytes(data)
    with pytest.raises(ValueError, match=message):
        DraftFiles(tmp_path, ()).quote(f"sample.txt {args}")


def test_file_mention_tracks_grapheme_cursor_and_keeps_other_text():
    from dataclasses import replace

    composer = AgentComposer(WidgetConfig("draft"))
    composer.set_text("Current draft\nCafe\u0301 @spe after")
    composer.move_document_edge(True)
    composer.set_cursor(replace(composer.cursor, grapheme=9))
    assert mention_at_cursor(composer) == ("spe", 5, False)
    assert format_mention("spec v2.md") == '@"spec v2.md"'
    assert format_mention("src/main.py") == "@src/main.py"
    composer.set_text('Read @"spec v')
    composer.move_document_edge(True)
    assert mention_at_cursor(composer) == ("spec v", 5, True)
    composer.set_text("/editor user@host")
    composer.move_document_edge(True)
    assert mention_at_cursor(composer) is None
