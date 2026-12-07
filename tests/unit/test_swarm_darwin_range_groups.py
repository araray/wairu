"""Darwin only groups provider proposals that the built-in reader can express."""

from wairu.sessions.swarm_darwin import combine_range_calls


def test_native_range_groups_keep_the_order_and_the_readers_limit():
    def call(ident, *paths):
        return {"id": ident, "name": "read_file_ranges", "arguments": {
            "ranges": [{"path": path} for path in paths],
        }}

    first = call("read-1", "cli.py")
    second = call("read-2", "README.md", "tests/test_cli.py", "pyproject.toml")
    assert combine_range_calls([first, second]) == call(
        "read-1", "cli.py", "README.md", "tests/test_cli.py", "pyproject.toml",
    )
    assert combine_range_calls([first, second, call("read-3", "LICENSE")]) is None
    assert combine_range_calls([first, first]) is None
    assert combine_range_calls([first, {**second, "name": "patch_file"}]) is None
    assert combine_range_calls([first, call("empty")]) is None
    assert combine_range_calls([first, {**second, "arguments": {"ranges": ["file.txt"]}}]) is None
