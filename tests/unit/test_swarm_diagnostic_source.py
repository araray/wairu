from wairu.plugins.text_edits import byte_revision
from wairu.sessions.journal import contract_digest
from wairu.sessions.swarm_draft_checks import _profile_diagnostic_streams, _valid_profile_diagnostics
from wairu.sessions.swarm_diagnostic_source import (
    collect_diagnostic_source,
    diagnostic_source_size,
    fit_profile_source_excerpts,
    valid_diagnostic_source,
)
from wairu.sessions.swarm_worktrees import WorkerCheckout
from wairu.sessions.worktree_verifiers import read_profile, validate_profile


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
    edits = [
        {"tool_name": "patch_file", "result": {"path": str(writer / "source.py"), "revision": revision}},
        {"tool_name": "patch_files", "result": {"files": [
            {"path": "link.py", "after": revision, "state": "after"},
            {"path": "unowned.py", "after": revision, "state": "after"},
        ]}},
    ]
    diagnostics = {"state": "failed", "stderr": 'File "/different/checkout/source.py", line 1',
                   "stdout": "other.py:2: not edited\nlink.py:1: failed\nsource.py:2:5: failed\n"}
    profile = {"diagnostic_source_bytes": 512, "diagnostic_context_lines": 1}
    expected = {"path": "source.py", "revision": revision, "line": 2, "offset": 1,
                "lines": ["1|first", "2|line two", "3|third"]}
    assert collect_diagnostic_source(checkout, checked, diagnostics, profile, edits) == [expected]
    assert valid_diagnostic_source([expected])
    assert not valid_diagnostic_source([{**expected, "path": "../source.py"}])
    assert not valid_diagnostic_source([{**expected, "line": 6}])
    assert collect_diagnostic_source(checkout, checked, diagnostics, {"diagnostic_source_bytes": 10}, edits) == []
    (checked / "source.py").write_bytes(b"the verifier edited the snapshot\n")
    assert collect_diagnostic_source(checkout, checked, diagnostics, profile, edits) == []


def test_failed_check_leaves_secret_lines_out_of_exact_source(tmp_path, monkeypatch):
    secret = "sk-test-" + "x" * 42
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    checked = tmp_path / "checked"
    checked.mkdir()
    source = f'key = "{secret}"\nbroken = expression\n'
    (checked / "source.py").write_text(source)
    writer = tmp_path / "writer"
    checkout = WorkerCheckout(None, {"path": str(writer), "owned_paths": ["source.py"]})
    edits = [{"tool_name": "patch_file",
              "result": {"path": str(writer / "source.py"), "revision": byte_revision(source.encode())}}]
    profile = {"diagnostic_source_bytes": 1024, "diagnostic_context_lines": 2}
    diagnostics = {"state": "failed", "stderr": f'File "{checked / "source.py"}", line 2'}
    [excerpt] = collect_diagnostic_source(checkout, checked, diagnostics, profile, edits)
    assert excerpt["lines"] == ["2|broken = expression"]
    assert collect_diagnostic_source(checkout, checked, {**diagnostics, "state": "passed"}, profile, edits) == []
