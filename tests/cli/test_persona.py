"""Coordination persona authoring uses the same configured layer as Council and Swarm."""

import json

from typer.testing import CliRunner

from wairu.cli.main import app


def test_persona_catalog_lists_builtin_roles_and_keeps_immutable_user_revisions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    runner = CliRunner()

    def invoke(*args, prefix=(), error=None):
        outcome = runner.invoke(app, [*prefix, *args])
        if error:
            assert outcome.exit_code == 2 and error in outcome.output, outcome.output
            return None
        assert outcome.exit_code == 0, (outcome.output, outcome.exception)
        return json.loads(outcome.stdout)

    baseline = invoke("persona", "list")
    reviewer = next(role for role in baseline["roles"] if role["output"] == "wairu.council.ballot.v1")
    assert not baseline["personas"]
    assert invoke("persona", "show", reviewer["id"])["descriptor"] == reviewer

    repo = tmp_path / "user-roles"
    profile = tmp_path / "profile.toml"
    profile.write_text(f"[wairu.grimoire]\nuser_repo_path={json.dumps(str(repo))}\n")
    flags = ("--config", str(profile))
    draft = tmp_path / "draft.json"
    proposal = {"display_name": "Dependency reviewer", "modes": [
        {"purpose": "council_vote", "role_id": reviewer["id"], "output": reviewer["output"]},
    ]}
    draft.write_text(json.dumps(proposal))

    first = invoke("persona", "publish", str(draft), "--operation", "first", prefix=flags)
    assert invoke("persona", "publish", str(draft), "--operation", "first", prefix=flags) == first
    assert (repo / "personas.sqlite3").is_file()
    current = invoke("persona", "list", prefix=flags)
    assert current["roles"] == baseline["roles"] and current["personas"] == [first]

    pinned = invoke("persona", "preview", str(draft), prefix=flags)
    assert pinned["modes"] == first["draft"]["modes"]
    proposal["display_name"] = "Migration reviewer"
    draft.write_text(json.dumps(proposal))
    identifier = first["persona_id"]
    second = invoke("persona", "publish", str(draft), "--id", identifier, "--expect", first["sha256"], prefix=flags)
    assert second["revision"] == 2 and second["parent_sha256"] == first["sha256"]
    assert invoke("persona", "show", identifier, "--revision", "1", prefix=flags) == first
    assert invoke("persona", "show", second["selector"], prefix=flags) == second
    invoke("persona", "retire", identifier, "--expect", first["sha256"], prefix=flags, error="persona_changed")
    roles = invoke("council", "roles", "--personas", prefix=flags)
    assert any(role["selector"] == second["selector"] for role in roles)
    retired = invoke("persona", "retire", identifier, "--expect", second["sha256"], prefix=flags)
    assert retired["retired"] and retired["revision"] == 3
    assert not invoke("persona", "list", prefix=flags)["personas"]
    assert invoke("persona", "list", "--include-retired", prefix=flags)["personas"] == [retired]
