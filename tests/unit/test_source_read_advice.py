import pytest

from wairu.sessions.source_read_advice import source_read_calls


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


@pytest.mark.parametrize("command", [
    "sed -i 's/a/b/' file", "sed -n 1p file >other", "grep > file", "grep x file && echo ---",
    "sed -n 1p file; make", "sed -n 1p file\nmake", "grep x $(cat order)", "grep # file",
    "grep -n 'a.*' file", "grep -rn x dir", "grep -C2 x file | head", "sed -n '1,300p' file",
    "sed -n '1p' ../out", "sed -n '1p' dir/../../out", "sed -n '1p file", "echo ---", "grep x file | 'head -n 4'",
])
def test_unsupported_shell_syntax_keeps_normal_review(command):
    assert source_read_calls(command, {"grep", "read_file_lines", "read_file_ranges"}) is None
