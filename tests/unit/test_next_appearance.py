"""The NEXT profile can coexist with classic, including without AVUI installed."""

from types import SimpleNamespace

import pytest

from wairu.repl.appearance import (
    NEXT_VIEWS,
    THEME_NAMES,
    parse_theme_command,
    profile_motion,
    profile_theme,
    save_theme,
)
from wairu.repl.commands import REPLCommandHandler


def test_registry_and_profile_isolation(tmp_path):
    path = tmp_path / "owner.toml"
    assert profile_theme(path) == "terminal"
    assert profile_theme(path, next_profile=True) == "minuano"
    path.write_text('[wairu.interactive]\ntheme = "light" # my palette\n')
    assert profile_theme(path, next_profile=True) == "minuano"
    registry = REPLCommandHandler(SimpleNamespace(next_profile=True)).registry
    classic = REPLCommandHandler(SimpleNamespace()).registry
    for command in ("/help --browse", "/usage view", "/status view"):
        name = command.split()[0][1:]
        assert command in registry.resolve(name).help
        assert command in dict(registry.complete(command[:-1]))
        assert command not in classic.resolve(name).help
        assert command not in dict(classic.complete(command[:-1]))
    for name in NEXT_VIEWS:
        assert "/theme " + name in dict(registry.complete("/theme " + name[:2]))
        assert name not in classic.resolve("theme").options
        with pytest.raises(ValueError):
            save_theme(path, name)
        save_theme(path, name, next_profile=True)
        assert profile_theme(path, next_profile=True) == name
        assert profile_theme(path) == "light"
    assert "# my palette" in path.read_text()
    save_theme(path, "motion off", next_profile=True)
    assert not profile_motion(path)
    for name in THEME_NAMES:
        save_theme(path, name)
        assert profile_theme(path, next_profile=True) == "cais"
    assert parse_theme_command("motion on --save", next_profile=True) == ("motion on", True)
    assert parse_theme_command("auto", next_profile=True) == ("terminal", False)


@pytest.mark.parametrize(
    "text", ("motion", "motion maybe", "motion on save", "farol --save extra", "unknown")
)
def test_no_ambiguous_arguments(text):
    with pytest.raises(ValueError):
        parse_theme_command(text, next_profile=True)
    with pytest.raises(ValueError):
        parse_theme_command(text)


@pytest.mark.parametrize("classic", THEME_NAMES)
def test_classic_preference_never_sets_the_next_default(tmp_path, classic):
    profile = tmp_path / "profile.toml"
    original = f'[wairu.interactive]\ntheme = "{classic}"\nnext_theme = "unknown"\n'
    profile.write_text(original)
    assert profile_theme(profile, next_profile=True) == "minuano"
    assert profile_theme(profile) == classic
    assert profile.read_text() == original
    save_theme(profile, "high-contrast", next_profile=True)
    assert profile_theme(profile, next_profile=True) == "high-contrast"
    assert profile_theme(profile) == classic
