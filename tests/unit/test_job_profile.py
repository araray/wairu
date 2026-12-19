from dataclasses import replace
from types import SimpleNamespace

import wairu.config
from wairu.config.resolver import resolve_config
from wairu.sessions.code_index_job import IndexLaunch, prepare_session_index
from wairu.sessions.job_profile import job_profile_stamp, valid_job_profile_stamp


def test_only_identical_bundled_defaults_can_change_identity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    first, second, selected = (tmp_path / name for name in ("original.toml", "reinstall.toml", "selected.toml"))
    first.write_text('[wairu]\nexample="first"\n')
    second.write_bytes(first.read_bytes())
    selected.write_text('[wairu]\nopt_in=true\n')
    monkeypatch.setattr(wairu.config, "get_default_config_path", lambda: first)
    original = resolve_config(selected, scope="runtime")
    portable = job_profile_stamp(original)
    legacy = job_profile_stamp(original, legacy=True)
    assert valid_job_profile_stamp(portable) and valid_job_profile_stamp(legacy)
    assert job_profile_stamp(original, expected=legacy) == legacy
    assert not valid_job_profile_stamp("v9:" + legacy)

    monkeypatch.setattr(wairu.config, "get_default_config_path", lambda: second)
    same = resolve_config(selected, scope="runtime")
    assert job_profile_stamp(same, expected=portable) == portable
    assert job_profile_stamp(same, expected=legacy) != legacy

    second.write_text('[wairu]\nexample="other"\n')
    assert job_profile_stamp(resolve_config(selected, scope="runtime")) != portable
    assert job_profile_stamp(same) == portable
    second.write_bytes(first.read_bytes())
    replacement = tmp_path / "replacement.toml"
    replacement.write_bytes(selected.read_bytes())
    replacement.replace(selected)
    assert job_profile_stamp(resolve_config(selected, scope="runtime")) != portable


def test_saved_index_approval_uses_its_complete_legacy_command(tmp_path, monkeypatch):
    import subprocess

    from wairu.plugins.registry import workspace_semantiscan_config

    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    profile = tmp_path / "profile.toml"
    profile.write_text('[wairu.plugins.semantiscan]\ncollection="review"\n')
    client = SimpleNamespace(get_config_file_path=lambda: str(profile))
    settings = workspace_semantiscan_config({"semantiscan": {"collection": "review"}})
    args = {"keyword_only": True}
    current = prepare_session_index(client, settings, args, scope="runtime")
    legacy_stamp = job_profile_stamp(resolve_config(profile, scope="runtime"), legacy=True)
    legacy = IndexLaunch(replace(current.request, profile_stamp=legacy_stamp), current.timeout_seconds)
    replay = prepare_session_index(client, settings, args, scope="runtime", expected_review=legacy.review)
    assert replay.argv == legacy.argv and replay.review == legacy.review
    other_args = {**args, "timeout_seconds": 111}
    changed = prepare_session_index(client, settings, other_args, scope="runtime", expected_review=legacy.review)
    assert changed.review != legacy.review and changed.request.profile_stamp == current.request.profile_stamp
