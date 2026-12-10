from functools import partial

import pytest

from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.compiler_feedback import CompilerDiagnosticPrefix, compiler_error_locations, valid_compiler_locations
from wairu.sessions.darwin_source_guidance import correct_workspace_reads
from wairu.sessions.source_read_advice import (
    CAT_ADVICE_VERSION,
    SED_GREP_ADVICE_VERSION,
    shell_workspace_feedback,
    source_read_calls,
)


def test_observed_source_inspection_maps_to_native_reads():
    calls = source_read_calls(
        r"grep -n -B2 -A2 'board: \[\]' static/main.js; echo ---; "
        r"grep -n -B2 -A2 'if (!boardView.active)' static/main.js; echo ---; sed -n '240,260p' static/main.js",
        {"grep", "read_file_lines"},
    )
    assert [call["tool"] for call in calls] == ["grep", "grep", "read_file_lines"]
    assert calls[0]["arguments"] == {
        "pattern": r"board:\ \[\]", "path": "static/main.js", "max_results": 20, "before": 2, "after": 2,
    }
    assert calls[-1]["arguments"] == {"path": "static/main.js", "offset": 240, "limit": 21, "max_chars": 4096}
    [search] = source_read_calls(r"grep -n 'const START\|function parseFen' static/main.js | head", {"grep"})
    assert search["arguments"]["pattern"] == r"const\ START|function\ parseFen"
    assert search["arguments"]["max_results"] == 10


def test_quoted_sed_ranges_use_only_available_readers():
    command = "sed -n '9,12p;162,166p' static/main.js"
    [batch] = source_read_calls(command, {"read_file_ranges"})
    assert batch == {"tool": "read_file_ranges", "arguments": {"ranges": [
        {"path": "static/main.js", "offset": 9, "limit": 4, "max_chars": 4096},
        {"path": "static/main.js", "offset": 162, "limit": 5, "max_chars": 4096},
    ]}}
    assert len(source_read_calls(command, {"read_file_lines"})) == 2
    assert source_read_calls(command, {"grep"}) is None


def test_chess_cat_inspection_suggests_all_five_paths_in_order():
    paths = ["chess-api.json", "README.md", "Makefile", "requirements.txt", "perft-command.json"]
    command = "cat " + " ".join(paths)
    pages = [{"path": path, "offset": 1, "limit": 200, "max_chars": 4096} for path in paths]
    assert source_read_calls(command, {"read_file_ranges", "read_file_lines"}) == [
        {"tool": "read_file_ranges", "arguments": {"ranges": pages[:4]}},
        {"tool": "read_file_lines", "arguments": pages[4]},
    ]
    assert source_read_calls(command, {"read_file_lines"}) == [
        {"tool": "read_file_lines", "arguments": page} for page in pages
    ]
    assert source_read_calls(command, {"read_file_lines"}, version=SED_GREP_ADVICE_VERSION) is None
    assert source_read_calls(command, {"read_file_lines"}, version=CAT_ADVICE_VERSION) == [
        {"tool": "read_file_lines", "arguments": page} for page in pages
    ]
    assert source_read_calls(command, {"grep"}) is None
    assert source_read_calls('cat -- "project notes.txt"', {"read_file_ranges"}) == [{
        "tool": "read_file_ranges",
        "arguments": {"ranges": [{"path": "project notes.txt", "offset": 1, "limit": 200, "max_chars": 4096}]},
    }]


def test_directory_advice_preserves_order_hidden_selection_and_native_read_scope():
    command = '''ls -la -- tests/ 'support files'; echo ---; sed -n '1p' static/main.js; ls'''
    readers = {"list_dir", "read_file_lines"}
    assert source_read_calls(command, readers) == [
        {"tool": "list_dir", "arguments": {"path": "tests", "include_hidden": True}},
        {"tool": "list_dir", "arguments": {"path": "support files", "include_hidden": True}},
        {"tool": "read_file_lines", "arguments": {"path": "static/main.js", "offset": 1, "limit": 1, "max_chars": 4096}},
        {"tool": "list_dir", "arguments": {"path": ".", "include_hidden": False}},
    ]
    assert source_read_calls(command, {"read_file_lines"}) is None
    assert source_read_calls(command, readers, version=CAT_ADVICE_VERSION) is None


@pytest.mark.parametrize("command", [
    "sed -i 's/a/b/' file", "sed -n 1p file >other", "grep > file", "grep x file && echo ---",
    "sed -n 1p file; make", "sed -n 1p file\nmake", "grep x $(cat order)", "grep # file",
    "grep -n 'a.*' file", "grep -rn x dir", "grep -C2 x file | head", "sed -n '1,300p' file",
    "sed -n '1p' ../out", "sed -n '1p' dir/../../out", "sed -n '1p file", "echo ---", "grep x file | 'head -n 4'",
    "cat", "cat -", "cat -n file", "cat /etc/hosts", "cat ../out", "cat dir/",
    "cat *.json", "cat file >copy", "cat file | head", "cat a b c d e f g h; cat i",
    "cat chess-api.json; echo ---; python3 -B /gate/check.py ready",
    "cat chess-api.json README.md Makefile chess_web -r 2>/dev/null; ls -R chess_web engine tests static",
    "ls /judge", "ls /", "ls ../other", "ls -d tests", "ls -R tests", "ls tests/*", "ls tests | head",
    "ls tests > listing", "ls tests; wc -l /judge/*.py 2>/dev/null", "ls a b c d e f g h; ls i",
])
def test_unsupported_shell_syntax_keeps_normal_review(command):
    assert source_read_calls(command, {"grep", "read_file_lines", "read_file_ranges", "list_dir"}) is None


def test_shell_feedback_matches_reported_operands_and_checks_the_workspace(tmp_path):
    workspace = tmp_path / "chess"
    (workspace / "engine").mkdir(parents=True)
    (workspace / "tests with spaces").mkdir()
    (workspace / "hidden-link").symlink_to(tmp_path, target_is_directory=True)
    command = ("grep -rn perft chess/engine --include='*.cpp' | head -30; "
               "ls chess/engine 'chess/tests with spaces' chess/hidden-link chess/missing")
    stderr = ("grep: chess/engine: No such file or directory\n"
              "ls: cannot access 'chess/engine': No such file or directory\n"
              "ls: cannot access 'chess/tests with spaces': No such file or directory\n"
              "ls: cannot access 'chess/hidden-link': No such file or directory\n"
              "ls: cannot access 'chess/missing': No such file or directory\n"
              "ls: cannot access 'chess': No such file or directory\n")
    payload = {"returncode": 2, "stderr": stderr, "stdout": "", "timed_out": False}
    observed = shell_workspace_feedback(command, payload, workspace, [str(workspace)])
    assert observed["error_code"] == "workspace_path_prefix"
    assert observed["workspace_path_hints"] == [
        {"path": "chess/engine", "suggested_path": "engine"},
        {"path": "chess/tests with spaces", "suggested_path": "tests with spaces"},
    ]
    assert {key: observed[key] for key in payload} == payload
    assert shell_workspace_feedback("cd ..; " + command, payload, workspace, [str(workspace)]) is payload
    assert shell_workspace_feedback(command, payload, workspace, [str(workspace / "engine")]) is payload
    (workspace / "chess/engine").mkdir(parents=True)
    observed = shell_workspace_feedback(command, payload, workspace, [str(workspace)])
    assert observed["workspace_path_hints"] == [{"path": "chess/tests with spaces", "suggested_path": "tests with spaces"}]


def test_compiler_feedback_keeps_only_complete_scoped_source_locations(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    (workspace / "engine.cpp").touch()
    outside = tmp_path / "outside.cpp"
    outside.touch()
    (workspace / "link.cpp").symlink_to(outside)
    failed = {"returncode": 1, "stderr": "preview only", "timed_out": False}
    prefix = (f"link.cpp:3: error: outside\n{outside}:3: error: also outside\n"
              "engine.cpp:5: warning: ignore\nengine.cpp:123456789: error: overflow\n"
              "engine.cpp:7:4: error: repair\nengine.cpp:7:4: error: duplicate\n"
              "engine.cpp:8: error: incomplete").encode()
    expected = [{"path": "engine.cpp", "line": 7, "column": 4}]
    retained = {"stderr": prefix}
    command = "g++ -std=c++20 -fsyntax-only engine.cpp"
    assert compiler_error_locations(command, failed, workspace, [str(workspace)], retained_prefixes=retained) == expected
    assert compiler_error_locations(command + " >> output", failed, workspace, [str(workspace)],
                                    retained_prefixes=retained) == []
    assert valid_compiler_locations(expected)
    assert not valid_compiler_locations([{**expected[0], "path": "subdir/./engine.cpp"}])


def test_wrapped_compiler_read_hint_needs_source_echo_and_read_grant(tmp_path):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    for name in ("repair.cpp", "mismatched.cpp", "denied.cpp", "bare.cpp"):
        (workspace / name).touch()
    command = "python -B diagnose.py"
    failed = {"returncode": 1, "stderr": (
        "repair.cpp:4:2: error: valid hint\n  4 | name\t= value;\n"
        "mismatched.cpp:5: error: different line\n  6 | return;\n"
        "denied.cpp:7: error: outside read grant\n  7 | return;\n"
        "bare.cpp:8: error: no echoed line\n"
    )}
    allowed_dirs = [str(workspace)]
    resolve = partial(resolve_workspace_path, allowed_dirs=[str(workspace / "repair.cpp")])
    assert compiler_error_locations(command, failed, workspace, allowed_dirs) == []
    assert [row["path"] for row in compiler_error_locations(
        command, failed, workspace, allowed_dirs, relative_with_source_echo=True,
    )] == ["repair.cpp", "denied.cpp"]
    assert compiler_error_locations(command, failed, workspace, allowed_dirs,
                                    relative_with_source_echo=True, resolve=resolve) == [
        {"path": "repair.cpp", "line": 4, "column": 2},
    ]


def test_compiler_prefix_capture_bounds_each_pipe_without_publishing_raw_bytes():
    capture = CompilerDiagnosticPrefix(8)
    capture.append(2, b"line\nho")
    capture.append(1, b"stdout\nmore progress")
    capture.append(2, b"st noise\n")
    assert capture.publish((True, True)) == {}
    assert capture.take() == {"stdout": "stdout\nm", "stderr": "line\nho" + "s"}
    assert capture.take() == {}


def test_read_prefix_correction_preserves_existing_paths_revisions_and_cursors(tmp_path, monkeypatch):
    workspace = tmp_path / "checkout"
    (workspace / "checkout").mkdir(parents=True)
    monkeypatch.chdir(workspace)
    for name in ("repair.cpp", "ambiguous.cpp", "checkout/ambiguous.cpp"):
        (workspace / name).touch()
    outside = tmp_path / "outside.cpp"
    outside.touch()
    (workspace / "linked.cpp").symlink_to(outside)
    resolve = partial(resolve_workspace_path, allowed_dirs=[str(workspace)])
    request = {"ranges": [
        {"path": "checkout/repair.cpp", "offset": 3, "limit": 1, "expected_revision": "sha256:" + "1" * 64},
        {"path": "checkout/ambiguous.cpp"},
        {"path": "checkout/linked.cpp"},
    ]}
    corrected, proof = correct_workspace_reads("read_file_ranges", request, resolve)
    assert proof == [{"requested_path": "checkout/repair.cpp", "path": "repair.cpp", "range": 1}]
    assert request["ranges"][0]["path"] == "checkout/repair.cpp"
    assert corrected["ranges"] == [{**request["ranges"][0], "path": "repair.cpp"}, *request["ranges"][1:]]
    grep = {"path": "checkout/repair.cpp", "pattern": "needle", "cursor": "opaque-cursor"}
    assert correct_workspace_reads("grep", grep, resolve) == (grep, [])
