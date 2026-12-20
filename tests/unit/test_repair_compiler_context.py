from wairu.plugins.text_edits import byte_revision
from wairu.sessions.repair_compiler_context import compiler_repair_context, compiler_repair_settings


def test_compiler_repair_settings_allow_per_request_opt_in_and_out():
    assert compiler_repair_settings({}) == (0, 2)
    profile = {"repair_compiler_source_bytes": 4096, "repair_compiler_source_radius": 3}
    assert compiler_repair_settings(profile) == (4096, 3)
    assert compiler_repair_settings(profile, byte_override=0) == (0, 3)
    assert compiler_repair_settings({}, byte_override=2048) == (2048, 2)


def test_compiler_repair_excerpts_keep_exact_lines_and_file_revision(tmp_path):
    source = tmp_path / "main.cpp"
    data = "// référence\r\nint value = missing;\r\n// next\r\n".encode()
    source.write_bytes(data)
    location = {"path": "main.cpp", "line": 2, "column": 13}
    roots = [str(tmp_path)]
    [excerpt] = compiler_repair_context(str(tmp_path), [location], roots, 2048, 1, clean=str)
    assert excerpt["first_line"] == 1
    assert excerpt["lines"] == ["// référence", "int value = missing;", "// next"]
    assert excerpt["revision"] == byte_revision(data)
    assert excerpt["next_read"] == {"path": "main.cpp", "offset": 1, "limit": 3,
                                   "expected_revision": byte_revision(data)}
    assert compiler_repair_context(str(tmp_path), [location], roots, 8, 1, clean=str) == []
    assert compiler_repair_context(str(tmp_path), [{**location, "line": 4}], roots, 2048, 1, clean=str) == []
    assert compiler_repair_context(str(tmp_path), [location], [str(tmp_path / "other")], 2048, 1, clean=str) == []
    assert compiler_repair_context(str(tmp_path), [location], roots, 2048, 1,
                                   clean=lambda text: text.replace("missing", "[redacted]")) == []
