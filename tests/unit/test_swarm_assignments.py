import hashlib
import json
import subprocess

from typer.testing import CliRunner

from wairu.cli.commands.swarm import app
from wairu.sessions.journal import default_journal
from wairu.sessions.swarm_changes import capture_git_assignments
from wairu.sessions.swarm_receipts import SwarmReceipts
from wairu.sessions.swarm_view import swarm_batch_report


async def test_git_assignment_pages_reopen_the_admitted_patch_after_the_checkout_changes(tmp_path, monkeypatch):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    subprocess.run(["git", "init", "-q"], check=True)
    source = workspace / "a.py"
    sibling = workspace / "other.py"
    for file in (source, sibling):
        file.write_text("original\n")
    subprocess.run(["git", "add", "."], check=True)
    subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "original"], check=True)
    source.write_text("fixture = 1\n" * 500 + "# captured end\x1b[7m\n")
    sibling.write_text("other change\n")
    assignments = list((await capture_git_assignments(workspace, "HEAD")).values())
    batch = SwarmReceipts(default_journal(), str(workspace), "owner")
    await batch.record("open", "batch.opened", {
        "version": 1, "session_id": batch.parent, "description": "Frozen change review", "items": assignments,
    })

    source.write_text("# different checkout\n")
    cli = CliRunner()
    args = ["assignment", batch.id, "1"]
    first = cli.invoke(app, [*args, "--json"])
    assert first.exit_code == 0, first.output
    first_page = json.loads(first.output)
    expected = assignments[0]
    digest = hashlib.sha256(expected.encode()).hexdigest()
    assert first_page["sha256"] == digest and first_page["page_count"] > 1
    pages = [first_page["text"]]
    for number in range(2, first_page["page_count"] + 1):
        result = cli.invoke(app, [*args, "--sha256", digest, "--page", str(number), "--json"])
        assert result.exit_code == 0, result.output
        pages.append(json.loads(result.output)["text"])
    assert "".join(pages) == expected and "different checkout" not in expected
    last = swarm_batch_report("assignment", f"{batch.id} 1 --page {first_page['page_count']}")
    assert "captured end\\x1b[7m" in last and "\x1b" not in last
    wrong = cli.invoke(app, [*args, "--sha256", "0" * 64])
    assert wrong.exit_code == 2 and "does not match" in wrong.output
    monkeypatch.chdir(tmp_path)
    foreign = cli.invoke(app, args)
    assert foreign.exit_code == 2 and "Unknown stream in this workspace" in foreign.output
