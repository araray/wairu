import pytest

from wairu.sessions.source_read_advice import SED_GREP_ADVICE_VERSION, shell_workspace_feedback, source_read_calls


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
    assert source_read_calls(command, {"grep"}) is None
    assert source_read_calls('cat -- "project notes.txt"', {"read_file_ranges"}) == [{
        "tool": "read_file_ranges",
        "arguments": {"ranges": [{"path": "project notes.txt", "offset": 1, "limit": 200, "max_chars": 4096}]},
    }]


@pytest.mark.parametrize("command", [
    "sed -i 's/a/b/' file", "sed -n 1p file >other", "grep > file", "grep x file && echo ---",
    "sed -n 1p file; make", "sed -n 1p file\nmake", "grep x $(cat order)", "grep # file",
    "grep -n 'a.*' file", "grep -rn x dir", "grep -C2 x file | head", "sed -n '1,300p' file",
    "sed -n '1p' ../out", "sed -n '1p' dir/../../out", "sed -n '1p file", "echo ---", "grep x file | 'head -n 4'",
    "cat", "cat -", "cat -n file", "cat /etc/hosts", "cat ../out", "cat dir/",
    "cat *.json", "cat file >copy", "cat file | head", "cat a b c d e f g h; cat i",
    "cat chess-api.json; echo ---; python3 -B /gate/check.py ready",
    "cat chess-api.json README.md Makefile chess_web -r 2>/dev/null; ls -R chess_web engine tests static",
])
def test_unsupported_shell_syntax_keeps_normal_review(command):
    assert source_read_calls(command, {"grep", "read_file_lines", "read_file_ranges"}) is None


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
