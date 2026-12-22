"""The editable bootstrap can move older checkouts off the retired branch."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from scripts.install_next import check_distribution, check_runtime, checkout


def test_editable_install_rejects_a_conflicting_distribution():
    manifest = '[project]\nname = "namandu-llmcore"'
    assert check_distribution("llmcore", manifest, {"namandu-llmcore"}) == {"llmcore"}
    assert check_distribution("llmcore", '[project]\nname = "llmcore"', set()) == {"namandu-llmcore"}
    with pytest.raises(ValueError, match="llmcore, which shares imports with namandu-llmcore"):
        check_distribution("llmcore", manifest, {"llmcore"})


@pytest.fixture
def legacy_install(tmp_path, monkeypatch):
    executable = shutil.which("git")
    if not executable:
        pytest.skip("Git is required to exercise the editable bootstrap")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Fixture")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "fixture@example.invalid")

    def git(path, *args):
        return subprocess.run(
            [executable, "-C", str(path), *args], check=True, capture_output=True, text=True,
        ).stdout.strip()

    remote = tmp_path / "source"
    remote.mkdir()
    git(remote, "init", "--initial-branch=main")
    git(remote, "commit", "--allow-empty", "-m", "Original main")
    git(remote, "switch", "-c", "feature/wairu-next")
    git(remote, "commit", "--allow-empty", "-m", "The NEXT history")
    working = tmp_path / "editable checkout"
    git(remote, "clone", "--single-branch", "--branch", "feature/wairu-next", str(remote), str(working))
    url = "https://github.com/araray/wairu.git"
    git(working, "remote", "set-url", "origin", url)
    git(working, "config", f"url.{remote.as_uri()}.insteadOf", url)
    git(remote, "switch", "main")
    git(remote, "merge", "--no-ff", "-m", "Merge NEXT", "feature/wairu-next")
    git(remote, "branch", "-d", "feature/wairu-next")
    return [executable], git, working, remote


@pytest.mark.parametrize("already_has_main", [False, True])
def test_editable_bootstrap_moves_a_merged_next_checkout_to_main(legacy_install, already_has_main):
    command, git, working, remote = legacy_install
    legacy_head = git(working, "rev-parse", "HEAD")
    if already_has_main:
        git(working, "branch", "main", "HEAD^")

    checkout(command, "wairu", "main", working)

    assert git(working, "branch", "--show-current") == "main"
    assert git(working, "rev-parse", "HEAD") == git(remote, "rev-parse", "main")
    assert git(working, "rev-parse", "feature/wairu-next") == legacy_head
    git(remote, "commit", "--allow-empty", "-m", "Follow-up work on main")
    checkout(command, "wairu", "main", working)
    assert git(working, "rev-parse", "HEAD") == git(remote, "rev-parse", "main")


@pytest.mark.parametrize("problem", ["dirty", "next_commit", "main_commit"])
def test_editable_bootstrap_preserves_local_work_on_migration(legacy_install, problem):
    command, git, working, _ = legacy_install
    if problem == "dirty":
        (working / "local.txt").write_text("local work")
    elif problem == "next_commit":
        git(working, "commit", "--allow-empty", "-m", "Local NEXT change")
    else:
        git(working, "switch", "-c", "main", "HEAD^")
        git(working, "commit", "--allow-empty", "-m", "Local main change")
        git(working, "switch", "feature/wairu-next")
    previous_head = git(working, "rev-parse", "HEAD")
    previous_status = git(working, "status", "--porcelain")

    with pytest.raises(ValueError, match=r"local changes|commits outside"):
        checkout(command, "wairu", "main", working)

    assert git(working, "branch", "--show-current") == "feature/wairu-next"
    assert git(working, "rev-parse", "HEAD") == previous_head
    assert git(working, "status", "--porcelain") == previous_status


def test_editable_runtime_check_reports_missing_capabilities(monkeypatch):
    def probe(command, **kwargs):
        assert command == [sys.executable, "-I", "-m", "wairu.preview_check", "--editable"]
        report = {
            "ready": False,
            "packages": {"llmcore": "0.53.0"},
            "capabilities": {
                "darwin_act_resume": {"status": "unavailable", "reason": "ImportError"},
                "layered_config": {"status": "available"},
            },
        }
        return subprocess.CompletedProcess(command, 1, json.dumps(report), "")

    monkeypatch.setattr(subprocess, "run", probe)
    with pytest.raises(ValueError, match="required Wairu capabilities \\(darwin_act_resume\\)"):
        check_runtime(Path(sys.executable))


def test_editable_preview_detects_metadata_from_before_a_source_update(monkeypatch, tmp_path):
    from wairu import preview_check

    checkout = tmp_path / "working copy é"
    checkout.mkdir()
    manifest = checkout / "pyproject.toml"
    manifest.write_text('[project]\nname = "wairu"\nversion = "0.5.1"\n', encoding="utf-8")

    class StaleMetadata:
        version = "0.4.0"

        def read_text(self, name):
            assert name == "direct_url.json"
            return json.dumps({"url": checkout.as_uri(), "dir_info": {"editable": True}})

    original = preview_check.distribution
    monkeypatch.setattr(preview_check, "distribution", lambda name: StaleMetadata() if name == "wairu" else original(name))
    monkeypatch.setattr(preview_check, "_probe", lambda _: {"status": "available"})
    report = preview_check.preview_report(editable=True)
    assert report["editable_metadata_issues"] == {"wairu": {
        "reason": "editable_version_drift", "checkout_version": "0.5.1", "installed_version": "0.4.0",
    }}
    assert report["ready"] is False

    manifest.write_text('[project]\nname = "wairu"\nversion = "0.4.0"\n', encoding="utf-8")
    assert preview_check.preview_report(editable=True)["ready"] is True


def test_editable_installer_names_the_stale_source(monkeypatch):
    report = {"ready": False, "packages": {"wairu": "0.4.0"}, "capabilities": {},
              "editable_metadata_issues": {"wairu": {"reason": "editable_version_drift"}}}
    monkeypatch.setattr(subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 1, json.dumps(report)))
    with pytest.raises(ValueError, match="metadata differs from its source for wairu"):
        check_runtime(Path(sys.executable))


def test_launcher_probes_report_a_mismatched_next_entry_point(monkeypatch, tmp_path):
    from wairu import preview_check

    monkeypatch.setattr(preview_check.sysconfig, "get_path", lambda kind: str(tmp_path))

    def invoke(command, **kwargs):
        assert Path(command[0]).parent == tmp_path and command[1:] == ["--version"]
        assert "PYTHONPATH" not in kwargs["env"]
        version = "0.4.0" if Path(command[0]).stem == "wairu-next" else "0.5.1"
        return subprocess.CompletedProcess(command, 0, f"wairu version {version}\n", "")

    monkeypatch.setattr(subprocess, "run", invoke)
    assert preview_check._installed_launcher("wairu", "0.5.1")
    assert not preview_check._installed_launcher("wairu-next", "0.5.1")


def test_editable_preview_excludes_provider_and_interface_extras(monkeypatch):
    from wairu import preview_check

    def optional_dependency():
        pytest.fail("The editable profile must not load optional packages")

    monkeypatch.setattr(preview_check, "_native_sdk", optional_dependency)
    monkeypatch.setattr(preview_check, "_terminal", optional_dependency)
    monkeypatch.setattr(preview_check, "_indexed_evidence", optional_dependency)
    monkeypatch.setattr(preview_check, "_mcp", optional_dependency)
    monkeypatch.setattr(preview_check, "_acp_editor", optional_dependency)
    monkeypatch.setattr(preview_check, "_managed_docker", optional_dependency)

    report = preview_check.preview_report(editable=True)

    assert set(report["packages"]) == {"confy", "grimoire", "llmcore", "wairu"}
    assert "darwin_act_resume" in report["capabilities"]
    assert "published_personas" in report["capabilities"]
    assert report["capabilities"]["recorded_tool_feedback"] == {"status": "available"}


def test_editable_feedback_probe_rejects_a_partial_chat_contract(monkeypatch):
    from llmcore.api import LLMCore

    from wairu.preview_check import _recorded_tool_feedback

    async def old_chat_with_usage(self, message, *, extra_messages=None, **provider_kwargs):
        return None

    monkeypatch.setattr(LLMCore, "chat_with_usage", old_chat_with_usage)
    assert not _recorded_tool_feedback()


def test_editable_research_probe_accepts_unicode_temp_paths(tmp_path, monkeypatch):
    from wairu.preview_check import _host_research

    directory = tmp_path / "setup-\U0001f9ea"
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))

    assert _host_research()


@pytest.mark.parametrize(("arguments", "branch"), [
    ([], None),
    (["--with-avui"], "main"),
    (["--avui-branch", "topic/ui"], "topic/ui"),
])
def test_editable_installer_adds_only_the_requested_terminal(monkeypatch, tmp_path, arguments, branch):
    from scripts import install_next

    commands = []
    checkouts = {}
    probes = []
    python = tmp_path / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    python.with_name("wairu-next.exe" if os.name == "nt" else "wairu-next").touch()

    def clone(git, name, revision, path, **kwargs):
        checkouts[name] = revision
        path.mkdir()
        (path / "pyproject.toml").write_text(f'[project]\nname = "{name}"', encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["install_next.py", str(tmp_path), *arguments])
    monkeypatch.setattr(install_next, "run", lambda command: commands.append(command))
    monkeypatch.setattr(install_next, "checkout", clone)
    monkeypatch.setattr(install_next, "virtualenv_python", lambda _: python)
    monkeypatch.setattr(install_next, "check_runtime", lambda python, *, avui: probes.append(avui))
    assert install_next.main() == 0
    assert checkouts.get("avui") == branch
    install, = (cmd for cmd in commands if "install" in cmd)
    assert (str(tmp_path / "avui" / "python") in install) == bool(branch)
    assert str(tmp_path / "avui") not in install
    assert probes == [bool(branch)]


def test_terminal_editable_probe_checks_the_picker(monkeypatch):
    from wairu import preview_check

    monkeypatch.setattr(preview_check, "_terminal", lambda: True)
    monkeypatch.setattr(preview_check, "_next_views", lambda: False)
    report = preview_check.preview_report(editable=True, avui=True)
    assert "avui" in report["packages"]
    assert "semantiscan" not in report["packages"]
    assert report["capabilities"]["avui_workflow"]["status"] == "available"
    assert report["capabilities"]["avui_next_views"]["status"] == "unavailable"
    assert report["ready"] is False


def test_terminal_install_checks_the_avui_profile(monkeypatch):
    def probe(command, **kwargs):
        assert command[-2:] == ["--editable", "--avui"]
        report = {"ready": True, "packages": {"avui": "0.0.0"},
                  "capabilities": {"avui_next_views": {"status": "available"}}}
        return subprocess.CompletedProcess(command, 0, json.dumps(report), "")

    monkeypatch.setattr(subprocess, "run", probe)
    check_runtime(Path(sys.executable), avui=True)
