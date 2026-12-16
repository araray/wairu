from wairu.plugins.text_edits import byte_revision
from wairu.sessions import swarm_diagnostic_source
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_draft_checks import _profile_diagnostic_streams, _valid_profile_diagnostics
from wairu.sessions.swarm_diagnostic_source import (
    collect_diagnostic_source,
    diagnostic_edit_revisions,
    diagnostic_source_size,
    fit_profile_source_excerpts,
    valid_diagnostic_source,
)
from wairu.sessions.swarm_worktrees import WorkerCheckout
from wairu.sessions.worktree_verifiers import failed_diagnostic_locations, read_profile, validate_profile


def test_profile_receipt_rejects_misattributed_or_oversized_failure_text():
    checks = [
        {"name": "compile", "state": "failed", "exit_code": 1},
        {"name": "test", "state": "failed", "exit_code": 2},
        {"name": "lint", "state": "passed", "exit_code": 0},
    ]
    names = [check["name"] for check in checks]
    primary = {"state": "failed", "exit_code": 1, "checks": checks, "stderr": "a" * 64}
    secondary = {"name": "test", "stderr": "b" * 64}
    assert _valid_profile_diagnostics(primary, "@all", names, 128)
    assert _valid_profile_diagnostics({**primary, "additional_diagnostics": [secondary]}, "@all", names, 128)

    for invalid in (
        [secondary, secondary],
        [{**secondary, "name": "compile"}],
        [{**secondary, "name": "lint"}],
        [{**secondary, "stderr": "é" * 33}],
    ):
        assert not _valid_profile_diagnostics({**primary, "additional_diagnostics": invalid}, "@all", names, 128)


def test_profile_streams_share_a_small_budget_and_respect_tail_only_checks():
    outputs = [
        {"state": "failed", "stderr": "short"},
        *({"state": "failed", "stderr": "start-" + "é" * 100 + f"-end-{i}"} for i in range(7)),
        {"state": "passed", "stdout": "unused"},
    ]
    checks = [{"diagnostic_head_bytes": 0}] * len(outputs)
    previews = _profile_diagnostic_streams(outputs, checks, 128)
    assert previews[0] == {"stderr": "short"} and previews[-1] == {}
    assert sum(len(item.get("stderr", "").encode()) for item in previews) <= 128
    assert all(preview["stderr"].endswith(f"-end-{i}") and preview["stderr_truncated"]
               and "start" not in preview["stderr"] for i, preview in enumerate(previews[1:-1]))


def test_profile_source_budget_keeps_both_focus_lines_before_expanding_context():
    revision = byte_revision(b"first\nsecond\nthird\n")
    first, second = (
        {"path": "source.py", "revision": revision, "line": line, "offset": 1,
         "lines": ["1|first", "2|second", "3|third"]}
        for line in (1, 2)
    )
    focus_first = {**first, "lines": ["1|first"]}
    focus_second = {**second, "offset": 2, "lines": ["2|second"]}
    allowance = diagnostic_source_size([focus_first, focus_second])
    assert fit_profile_source_excerpts([[first], [second]], allowance) == [[focus_first], [focus_second]]

    checks = [{"name": "lint", "state": "failed", "exit_code": 1}, {"name": "test", "state": "failed", "exit_code": 2}]
    output = {**checks[0], "checks": checks, "source_excerpts": [focus_first],
              "additional_diagnostics": [{"name": "test", "source_excerpts": [focus_second]}]}
    assert _valid_profile_diagnostics(output, "@all", ["lint", "test"], 128, allowance)
    assert not _valid_profile_diagnostics(output, "@all", ["lint", "test"], 128, allowance - 1)
    assert not _valid_profile_diagnostics(output, "@all", ["lint", "test"], 128)
    legacy = {key: value for key, value in output.items() if key != "additional_diagnostics"}
    assert _valid_profile_diagnostics(legacy, "@all", ["lint", "test"], 128)


def test_new_profiles_pin_default_source_excerpts_and_keep_legacy_profiles(tmp_path):
    path = tmp_path / "checks.toml"
    original = 'version=1\n[[checks]]\nname="check"\nargv=["/check"]\ntimeout_seconds=10\n'
    legacy = {"version": 1, "checks": [{"name": "check", "argv": ["/check"], "timeout_seconds": 10}]}
    recorded = {**legacy, "sha256": contract_digest(legacy)}
    validate_profile(recorded)
    assert "diagnostic_source_bytes" not in recorded["checks"][0]

    path.write_text(original + "diagnostic_context_lines=3\n")
    profile = read_profile(path)
    validate_profile(profile)
    assert profile["checks"][0] == {
        **legacy["checks"][0], "diagnostic_source_bytes": 1024, "diagnostic_context_lines": 3,
    }
    assert profile["sha256"] != recorded["sha256"]

    path.write_text(original + "diagnostic_source_bytes=0\n")
    validate_profile(disabled := read_profile(path))
    assert disabled["checks"][0]["diagnostic_source_bytes"] == 0


def test_failed_check_quotes_only_exact_checked_post_images(tmp_path):
    writer, checked = tmp_path / "writer", tmp_path / "checked"
    checked.mkdir()
    data = b"first\r\nline two\r\nthird\r\n"
    (checked / "source.py").write_bytes(data)
    (checked / "other.py").write_bytes(data)
    (checked / "link.py").symlink_to(checked / "source.py")
    checkout = WorkerCheckout(None, {"path": str(writer), "owned_paths": ["source.py", "other.py", "link.py"]})
    revision = byte_revision(data)
    images = [({"path": str(writer / name), "after": after}, sequence, None)
              for sequence, (name, after) in enumerate([
                  ("source.py", byte_revision(b"old edit\n")), ("source.py", revision),
                  ("link.py", revision), ("unowned.py", revision),
                  ("other.py", revision), ("other.py", "absent"),
              ], start=1)]
    revisions = diagnostic_edit_revisions(checkout, images)
    assert revisions == {"source.py": revision, "link.py": revision}
    diagnostics = {"state": "failed", "stderr": 'File "/different/checkout/source.py", line 1',
                   "stdout": "other.py:2: not edited\nlink.py:1: failed\nsource.py:2:5: failed\n"}
    profile = {"diagnostic_source_bytes": 512, "diagnostic_context_lines": 1}
    expected = {"path": "source.py", "revision": revision, "line": 2, "offset": 1,
                "lines": ["1|first", "2|line two", "3|third"]}
    assert collect_diagnostic_source(checked, diagnostics, profile, revisions) == [expected]
    assert valid_diagnostic_source([expected])
    assert not valid_diagnostic_source([{**expected, "path": "../source.py"}])
    assert not valid_diagnostic_source([{**expected, "line": 6}])
    assert collect_diagnostic_source(checked, diagnostics, {"diagnostic_source_bytes": 10}, revisions) == []
    (checked / "source.py").write_bytes(b"the verifier edited the snapshot\n")
    assert collect_diagnostic_source(checked, diagnostics, profile, revisions) == []


def test_failed_check_leaves_secret_lines_out_of_exact_source(tmp_path, monkeypatch):
    secret = "sk-test-" + "x" * 42
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    checked = tmp_path / "checked"
    checked.mkdir()
    source = f'key = "{secret}"\nbroken = expression\n'
    (checked / "source.py").write_text(source)
    revisions = {"source.py": byte_revision(source.encode())}
    profile = {"diagnostic_source_bytes": 1024, "diagnostic_context_lines": 2}
    diagnostics = {"state": "failed", "stderr": f'File "{checked / "source.py"}", line 2'}
    [excerpt] = collect_diagnostic_source(checked, diagnostics, profile, revisions)
    assert excerpt["lines"] == ["2|broken = expression"]
    assert collect_diagnostic_source(checked, {**diagnostics, "state": "passed"}, profile, revisions) == []


def test_source_locations_are_distinct_and_share_the_budget_across_files(tmp_path, monkeypatch):
    content = b"first\nsecond\nthird\nfourth\n"
    revision = byte_revision(content)
    revisions = {name: revision for name in ("first.py", "second.py")}
    for name in revisions:
        (tmp_path / name).write_bytes(content)

    opened = []
    open_file = swarm_diagnostic_source.open_canonical_file

    def record_open(path):
        opened.append(path.name)
        return open_file(path)

    monkeypatch.setattr(swarm_diagnostic_source, "open_canonical_file", record_open)
    diagnostics = {"state": "failed", "stderr": (
        f"first.py:999: invalid\nfirst.py:1: first\n{tmp_path / 'first.py'}:1: duplicate\n"
        "first.py:2: second\nfirst.py:3: third\nfirst.py:4: fourth\nsecond.py:2: other file\n"
    )}
    profile = {"diagnostic_source_bytes": 1024, "diagnostic_context_lines": 0}
    excerpts = collect_diagnostic_source(tmp_path, diagnostics, profile, revisions)
    assert [(row["path"], row["line"]) for row in excerpts] == [
        ("second.py", 2), ("first.py", 1), ("first.py", 2), ("first.py", 3),
    ]
    assert opened == ["first.py", "second.py"]


def test_compiler_locations_keep_drive_letters_and_parenthesized_coordinates():
    diagnostics = {"state": "failed", "stderr": (
        "C:\\build root\\piece.cpp:11:3: error: malformed declaration\r\n"
        "D:/sources/rules.cpp(5) : error C2143: invalid declaration\r\n"
        "3>  engine sources\\move.cpp(9,4): warning C4100: unused parameter\r\n"
        "src/piece.cpp:6: error: missing declaration\n"
    )}
    assert failed_diagnostic_locations(diagnostics) == [
        (r"C:\build root\piece.cpp", 11), ("src/piece.cpp", 6),
        ("D:/sources/rules.cpp", 5), (r"engine sources\move.cpp", 9),
    ]


def test_compiler_excerpts_require_paths_bound_to_the_checked_root(tmp_path):
    source = tmp_path / "src" / "file name.cpp"
    source.parent.mkdir()
    content = b"one\ntwo\nthree\nfour\n"
    source.write_bytes(content)
    revision = byte_revision(content)
    revisions = {"src/file name.cpp": revision}
    diagnostics = {"state": "failed", "stderr": (
        "Z:\\foreign\\src\\file name.cpp(3): error: foreign root\n"
        "..\\src\\file name.cpp(4): error: outside checkout\n"
        f"{source}(1): error: absolute source\n"
        "src\\file name.cpp(2,6): error: relative source\n"
    )}
    profile = {"diagnostic_source_bytes": 512, "diagnostic_context_lines": 0}
    excerpts = collect_diagnostic_source(tmp_path, diagnostics, profile, revisions)
    assert [(row["path"], row["line"], row["lines"]) for row in excerpts] == [
        ("src/file name.cpp", 1, ["1|one"]), ("src/file name.cpp", 2, ["2|two"]),
    ]
