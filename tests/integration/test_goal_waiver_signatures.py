"""Sign an exact Wairu waiver and verify it away from the original journal."""

import asyncio
import json
import shutil
import subprocess

import pytest

from tests.integration.test_acp_recorded import EditorClient, _initialize, _prompt, acp
from tests.integration.test_managed_worktrees import write_commit
from tests.integration.test_reviewed_plan import plan_host as plan_host
from tests.integration.test_verified_goal import _track_goal
from tests.integration.test_verified_goal import candidate as candidate
from wairu.sessions import verified_goals
from wairu.sessions.journal import JournalConflict, SessionJournal


@pytest.fixture
def keys(tmp_path):
    if not shutil.which("ssh-keygen"):
        pytest.skip("requires OpenSSH ssh-keygen")
    owner, outsider = tmp_path / "owner", tmp_path / "outsider"
    for key in (owner, outsider):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True, capture_output=True)
    trusted, untrusted = tmp_path / "trust", tmp_path / "other-trust"
    trusted.write_text(f"release {owner.with_suffix('.pub').read_text()}")
    untrusted.write_text(f"release {outsider.with_suffix('.pub').read_text()}")
    recipient = tmp_path / "recipient-trust"
    recipient.write_text("# Independently enrolled in the reviewing workspace.\n" + trusted.read_text())
    return owner, outsider, trusted, untrusted, recipient


async def test_signed_waiver_is_required_at_admission_and_verifies_offline(plan_host, candidate, keys, monkeypatch):
    workspace, connect, _, transport, command, env = plan_host
    cli, assignment, checkout, _, _ = candidate
    owner, outsider, trusted, untrusted, recipient = keys
    session, goal = await _track_goal(plan_host, assignment)
    journal = SessionJournal(workspace / ".local/share/wairu/journal")
    base = assignment["base"]
    head = await asyncio.to_thread(write_commit, checkout, "answer.py", "value = 0\n")
    report = await asyncio.to_thread(cli, "worktree", "verify-profile", assignment["assignment"],
                                     "--base", base, "--head", head, code=1)
    reason = "Exceção autorizada para a revisão exata."

    async def goal_cli(*args, code=0):
        return await asyncio.to_thread(cli, "goal", *args, "--session", session, code=code)

    async def waiver_cli(*args, code=0, **flags):
        options = [part for name, value in flags.items() for part in (f"--{name.replace('_', '-')}", value)]
        return await asyncio.to_thread(cli, "goal-waiver", *args, *options, code=code)

    observed = await goal_cli("complete", goal["at"], base, head, code=1)
    unsigned = await goal_cli("waive", observed["at"], "behavior", "First local approval")
    policy = await waiver_cli("require", session=session, at=unsigned["at"], principal="release", allowed_signers=trusted)
    assert policy["waiver_signing"]["principal"] == "release"
    assert (await goal_cli("complete", policy["at"], base, head, code=1)) == policy
    stream = journal.streams(str(workspace), "verified-goal")[0]
    [enrolled] = journal.events(str(workspace), "verified-goal", stream["id"], after=policy["at"] - 1, limit=1)
    assert enrolled["body"]["version"] == 2

    async with connect(EditorClient(workspace)) as (connection, _):
        await _initialize(connection)
        await connection.load_session(session_id=session, cwd=str(workspace), mcp_servers=[])
        with pytest.raises(acp.RequestError) as rejected:
            await _prompt(connection, session, f"/goal waive {policy['at']} behavior unsigned fallback")
        assert "requires a signed waiver" in (rejected.value.data or {}).get("message", "")
    wrong_key = await waiver_cli(
        "sign", "behavior", reason, session=session, at=policy["at"], principal="release",
        allowed_signers=trusted, key=outsider, code=2,
    )
    assert "did not verify" in wrong_key and await goal_cli("status") == policy
    wrong_trust = await waiver_cli(
        "sign", "behavior", reason, session=session, at=policy["at"], principal="release",
        allowed_signers=recipient, key=owner, code=2,
    )
    assert "exact allowed signers file" in wrong_trust

    real_sign = verified_goals.sign_waiver

    def sign_then_pause(*args):
        attestation = real_sign(*args)
        verified_goals.verified_goal_command(journal, str(workspace), session, f"pause {policy['at']}")
        return attestation

    with monkeypatch.context() as patch:
        patch.setattr(verified_goals, "sign_waiver", sign_then_pause)
        signers = await asyncio.to_thread(trusted.read_bytes)
        with pytest.raises(JournalConflict, match="goal changed while checking verification"):
            await asyncio.to_thread(
                verified_goals.record_signed_waiver, journal, str(workspace), session, policy["at"], "behavior", reason,
                key=owner, principal="release", signers=signers,
            )
    paused = await goal_cli("status")
    assert paused["state"] == "paused" and paused["waivers"] == unsigned["waivers"]
    resumed = await goal_cli("resume", paused["at"])

    async def sign(at):
        return await waiver_cli("sign", "behavior", reason, session=session, at=at,
                                principal="release", allowed_signers=trusted, key=owner)

    signed = await sign(resumed["at"])
    decision = signed["waivers"]["behavior"]
    assert decision["at"] == signed["at"] and decision["basis"]["check"] == report["checks"][1]
    assert {key: decision["attestation"][key] for key in signed["waiver_signing"]} == signed["waiver_signing"]
    proof = await waiver_cli("export", decision["at"], session=session)
    assert proof["waiver"]["reason"] == reason and proof["waiver"]["basis"]["head"] == head
    assert proof["signature"] == decision["attestation"]["signature"]

    review_workspace = workspace.parent / "reviewer"
    await asyncio.to_thread(review_workspace.mkdir)
    proof_file = review_workspace / "waiver.json"
    review_env = {
        **env, "HOME": str(review_workspace),
        "XDG_CONFIG_HOME": str(review_workspace / "config"), "XDG_DATA_HOME": str(review_workspace / "data"),
        "XDG_STATE_HOME": str(review_workspace / "state"), "XDG_CACHE_HOME": str(review_workspace / "cache"),
    }

    def offline(payload, trust=recipient, principal="release"):
        proof_file.write_text(json.dumps(payload, indent=2))
        status, expired, output, errors = transport.invoke(
            command[0],
            ["goal-waiver", "verify", str(proof_file), "--principal", principal, "--allowed-signers", str(trust)],
            review_env, review_workspace, 20,
        )
        assert not expired and status in (0, 2), (output + errors).decode(errors="replace")
        return (status, json.loads(output) if status == 0 else errors.decode())

    status, verdict = await asyncio.to_thread(offline, proof)
    assert status == 0 and verdict["verified"] and verdict["waiver"] == proof["waiver"]

    def native_verify():
        signature = review_workspace / "waiver.sig"
        signature.write_text(proof["signature"], encoding="ascii")
        unsigned = {key: value for key, value in proof.items() if key != "signature"}
        message = json.dumps(unsigned, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        subprocess.run(
            ["ssh-keygen", "-Y", "verify", "-n", "wairu-goal-waiver-v1", "-f", str(recipient),
             "-I", "release", "-s", str(signature)],
            input=message, check=True, capture_output=True, cwd=review_workspace, env=review_env,
        )

    await asyncio.to_thread(native_verify)
    status, errors = await asyncio.to_thread(offline, proof, untrusted)
    assert status == 2 and "did not verify" in errors
    status, errors = await asyncio.to_thread(offline, proof, principal="outsider")
    assert status == 2 and "different principal" in errors
    altered = {**proof, "waiver": {**proof["waiver"], "reason": "Altered approval reason"}}
    status, errors = await asyncio.to_thread(offline, altered)
    assert status == 2 and "did not verify" in errors

    revoked = await goal_cli("revoke-waiver", signed["at"], "behavior")
    assert (await goal_cli("complete", revoked["at"], base, head, code=1))["state"] == "active"
    assert await waiver_cli("export", decision["at"], session=session) == proof
    final = await sign(revoked["at"])
    completed = await goal_cli("complete", final["at"], base, head)
    assert completed["state"] == "completed" and completed["completion"]["criteria"][1]["waiver_at"] == final["at"]
    assert completed["waivers"]["behavior"]["attestation"]["principal"] == "release"
    assert not (review_workspace / ".local/share/wairu/journal").exists()
