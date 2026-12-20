"""Feed verified importer context into a repair without widening read grants."""

from types import SimpleNamespace

from wairu.sessions.repair_callers import (
    caller_discovery_admitted,
    caller_sources_current,
    effective_caller_files,
    repair_caller_context,
    valid_caller_revisions,
)


def test_repair_context_uses_the_actual_importers_and_pins_their_bytes(tmp_path):
    (tmp_path / ".gitignore").write_text("ignored.py\n")
    (tmp_path / "revisions.py").write_text("def latest(rows):\n    return list(rows)\n")
    report = tmp_path / "report.py"
    report.write_text(
        "from revisions import latest as select\n"
        "import revisions as rev\n\n"
        "def produce(rows):\n"
        "    rev.latest(list(rows))\n"
        "    return select(\n"
        "        (site, version) for site, version in rows\n"
        "    )\n"
    )
    (tmp_path / "decoy.py").write_text("def latest(rows): pass\nlatest(rows)\n")
    (tmp_path / "ignored.py").write_text("from revisions import latest\nlatest(rows)\n")
    context = repair_caller_context(str(tmp_path), "revisions.py", [str(tmp_path)], 3, clean=lambda text: text)
    assert [row["path"] for row in context] == ["report.py"]
    caller, = context
    assert caller["calls"] == [
        {"start_line": 6, "end_line": 8, "generator_argument": True,
         "excerpt": "select(\n        (site, version) for site, version in rows\n    )"},
        {"start_line": 5, "end_line": 5, "generator_argument": False, "excerpt": "rev.latest(list(rows))"},
    ]
    revisions = [{"path": caller["path"], "revision": caller["revision"]}]
    assert valid_caller_revisions(revisions)
    assert caller_sources_current(str(tmp_path), revisions, [str(tmp_path)])
    report.write_text("from revisions import latest\nlatest(tuple(rows))\n")
    assert not caller_sources_current(str(tmp_path), revisions, [str(tmp_path)])


def test_repair_caller_context_requires_the_preexisting_scope_and_roots(tmp_path):
    readers = {"grep", "read_file_lines"}
    opening = {"headless_approval_policy": {"allowed_tools": list(readers), "permission_mode": "default"}}
    assert caller_discovery_admitted(readers, opening, {})
    assert not caller_discovery_admitted({"read_file_lines"}, opening, {})
    assert not caller_discovery_admitted(readers, {**opening, "headless_review_only": ["grep"]}, {})
    assert not caller_discovery_admitted(readers, {"headless_approval_policy": {"allowed_tools": ["read_file_lines"]}}, {})
    assert not caller_discovery_admitted(readers, opening, {"enabled": False})
    assert not caller_discovery_admitted(readers, opening, effective_caller_files({}, ["read_file_lines"], None))
    assert not caller_discovery_admitted(readers, opening, effective_caller_files(
        {}, None, SimpleNamespace(has_pre_tool=True, has_post_tool=False),
    ))
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (tmp_path / "revisions.py").write_text("def latest(rows):\n    return list(rows)\n")
    (tmp_path / "report.py").write_text("from revisions import latest\nlatest(rows)\n")
    assert repair_caller_context(str(tmp_path), "revisions.py", [str(subdir)], 2, clean=str) == []
