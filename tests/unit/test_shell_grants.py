"""Exact, expiring shell permission keeps one workspace and conversation."""

from types import SimpleNamespace

import pytest

from wairu.sessions import shell_grants as grants
from wairu.sessions.journal import SessionJournal, contract_digest


def test_shell_grants_match_the_workspace_parent_arguments_and_profile(tmp_path, monkeypatch):
    now = 1_000
    monkeypatch.setattr(grants, "time", SimpleNamespace(time=lambda: now))
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path / "A")
    command = "printf ready"
    arguments = {"command": command}
    digest, profile = contract_digest(arguments), contract_digest({"profile": "current"})
    grant = grants.remember_shell_grant(journal, workspace, "owner", command, profile)
    assert grants.read_shell_grants(journal, workspace, "owner") == [grant]
    assert grants.matching_shell_grant(journal, workspace, "owner", digest, profile) == grant

    for other_workspace, parent, args, policy in (
        (str(tmp_path / "B"), "owner", arguments, profile),
        (workspace, "branch", arguments, profile),
        (workspace, "owner", {"command": "printf changed"}, profile),
        (workspace, "owner", {**arguments, "timeout": 5}, profile),
        (workspace, "owner", arguments, contract_digest({"profile": "changed"})),
    ):
        assert grants.matching_shell_grant(journal, other_workspace, parent, contract_digest(args), policy) is None
    now += grants.SHELL_GRANT_SECONDS
    assert not grants.read_shell_grants(journal, workspace, "owner")
    with journal.transaction(write=True) as db, pytest.raises(grants.ShellGrantExpired):
        grants.require_current_shell_grant(db, workspace, "owner", grant)


def test_revocation_invalidates_old_proof_even_after_remembering_again(tmp_path):
    journal = SessionJournal(tmp_path / "journal")
    workspace = str(tmp_path)
    profile = contract_digest({"profile": "local"})
    command = "printf ready"
    first = grants.remember_shell_grant(journal, workspace, "owner", command, profile)
    assert grants.revoke_shell_grant(journal, workspace, "owner", first["id"])
    second = grants.remember_shell_grant(journal, workspace, "owner", command, profile)
    assert first["id"] == second["id"] and first["sequence"] < second["sequence"]
    with journal.transaction(write=True) as db:
        with pytest.raises(grants.ShellGrantExpired):
            grants.require_current_shell_grant(db, workspace, "owner", first)
        grants.require_current_shell_grant(db, workspace, "owner", second)
    assert grants.clear_shell_grants(journal, workspace, "owner") == 1
    assert grants.read_shell_grants(journal, workspace, "owner") == []
