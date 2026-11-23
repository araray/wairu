"""Portable goal waiver attestations through OpenSSH's SSHSIG format."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

NAMESPACE = "wairu-goal-waiver-v1"
_MAX_PROOF = 32 * 1024
_MAX_ALLOWED_SIGNERS = 64 * 1024
_MAX_SIGNATURE = 8192
_REASON_LIMIT = 1024
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_PRINCIPAL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@+-]{0,127}")
_ID = re.compile(r"[0-9a-f]{32}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_CHECK = re.compile(r"[a-z][a-z0-9_-]{0,39}")
_KIND = "wairu.goal-waiver"


def validate_waiver_reason(reason):
    if not isinstance(reason, str) or not reason.strip() or len(reason.encode()) > _REASON_LIMIT or _CONTROL.search(reason):
        raise ValueError("Enter a one-line waiver reason of up to 1024 UTF-8 bytes")


def _matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _positive(value):
    return type(value) is int and value > 0


def _bounded(path, limit, label):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if not data.strip() or len(data) > limit:
        raise ValueError(f"Use a nonempty {label} of up to {limit} bytes")
    return data


def read_signers(path):
    return _bounded(path, _MAX_ALLOWED_SIGNERS, "allowed signers file")


def signing_policy(principal, signers):
    if not _matches(_PRINCIPAL, principal):
        raise ValueError("Choose one exact OpenSSH signer principal")
    return {"principal": principal, "allowed_signers_sha256": hashlib.sha256(signers).hexdigest()}


def valid_policy(policy):
    return (
        type(policy) is dict and policy.keys() == {"principal", "allowed_signers_sha256"}
        and _matches(_PRINCIPAL, policy["principal"]) and _matches(_DIGEST, policy["allowed_signers_sha256"])
    )


def _validate_waiver(waiver):
    if (
        type(waiver) is not dict or waiver.keys() != {"at", "reviewed_at", "basis", "operator_uid", "reason"}
        or not _positive(waiver["reviewed_at"]) or not _positive(waiver["at"]) or waiver["at"] != waiver["reviewed_at"] + 1
        or (waiver["operator_uid"] is not None
            and (type(waiver["operator_uid"]) is not int or waiver["operator_uid"] < 0))
    ):
        raise ValueError("Invalid signed waiver decision")
    validate_waiver_reason(waiver["reason"])
    basis = waiver["basis"]
    if (
        type(basis) is not dict
        or basis.keys() != {"goal_id", "plan", "assignment", "profile_sha256", "base", "head", "round", "check"}
        or not _matches(_ID, basis["goal_id"]) or not _matches(_ID, basis["assignment"])
        or not _matches(_DIGEST, basis["profile_sha256"]) or not all(_matches(_OID, basis[key]) for key in ("base", "head"))
        or (basis["round"] is not None and not _matches(_ID, basis["round"]))
    ):
        raise ValueError("Invalid signed waiver scope")
    plan, check = basis["plan"], basis["check"]
    if (
        type(plan) is not dict or plan.keys() != {"id", "at", "revision", "digest"} or not _matches(_ID, plan["id"])
        or not _positive(plan["revision"]) or not _positive(plan["at"]) or plan["revision"] >= plan["at"]
        or not _matches(_DIGEST, plan["digest"])
    ):
        raise ValueError("Invalid signed plan acceptance")
    if (
        type(check) is not dict or not {"name", "state"} <= check.keys() <= {"name", "state", "run", "seq"}
        or not _matches(_CHECK, check["name"])
        or check["state"] not in ("pending", "unconfirmed", "failed", "timed_out", "unavailable", "snapshot_changed")
        or ("run" in check and not _matches(_ID, check["run"]))
        or ("seq" in check and ("run" not in check or not _positive(check["seq"])))
    ):
        raise ValueError("Invalid signed check evidence")


def _message(waiver, policy):
    _validate_waiver(waiver)
    if not valid_policy(policy):
        raise ValueError("Invalid waiver signer metadata")
    return {"kind": _KIND, "version": 1, **policy, "waiver": waiver}


def _canonical(message):
    return json.dumps(message, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _ssh_keygen(args, data, *, timeout):
    try:
        return subprocess.run(["ssh-keygen", *args], input=data, capture_output=True, timeout=timeout, check=False)
    except FileNotFoundError as exc:
        raise ValueError("OpenSSH ssh-keygen is required for waiver signatures") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("OpenSSH did not finish the waiver operation") from exc


def _signature_bytes(signature):
    if (
        not isinstance(signature, str) or not signature.isascii() or len(signature) > _MAX_SIGNATURE
        or not signature.startswith("-----BEGIN SSH SIGNATURE-----\n")
        or not signature.endswith("-----END SSH SIGNATURE-----\n")
    ):
        raise ValueError("Invalid OpenSSH waiver signature")
    return signature.encode("ascii")


def _verify(message, signature, signers, principal):
    if message["principal"] != principal:
        raise ValueError("The waiver is signed for a different principal")
    with tempfile.TemporaryDirectory(prefix="wairu-waiver-") as directory:
        trust_path = Path(directory) / "allowed_signers"
        signature_path = Path(directory) / "waiver.sig"
        trust_path.write_bytes(signers)
        signature_path.write_bytes(_signature_bytes(signature))
        result = _ssh_keygen(
            ["-Y", "verify", "-n", NAMESPACE, "-f", str(trust_path), "-I", principal, "-s", str(signature_path)],
            _canonical(message), timeout=10,
        )
    if result.returncode:
        raise ValueError("The waiver signature did not verify for the trusted principal")


def sign_waiver(waiver, key, signers, principal):
    policy = signing_policy(principal, signers)
    message = _message(waiver, policy)
    result = _ssh_keygen(["-Y", "sign", "-n", NAMESPACE, "-f", str(key.absolute())], _canonical(message), timeout=120)
    if result.returncode:
        raise ValueError("OpenSSH could not sign the waiver with the supplied key or agent")
    signature = result.stdout.decode("ascii")
    _verify(message, signature, signers, principal)
    return {**policy, "signature": signature}


def portable_waiver(decision):
    if not (attestation := decision.get("attestation")):
        raise ValueError("This journal decision has no portable signature")
    waiver = {key: value for key, value in decision.items() if key != "attestation"}
    policy = {key: value for key, value in attestation.items() if key != "signature"}
    _signature_bytes(attestation["signature"])
    return {**_message(waiver, policy), "signature": attestation["signature"]}


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate fields in signed waiver JSON")
    return result


def verify_waiver(path, signers, principal):
    try:
        proof = json.loads(_bounded(path, _MAX_PROOF, "waiver proof"), object_pairs_hook=_unique_fields)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("Invalid signed waiver JSON") from exc
    if (
        type(proof) is not dict
        or proof.keys() != {"kind", "version", "principal", "allowed_signers_sha256", "waiver", "signature"}
        or proof["kind"] != _KIND or type(proof["version"]) is not int or proof["version"] != 1
    ):
        raise ValueError("Unsupported signed waiver proof")
    policy = {key: proof[key] for key in ("principal", "allowed_signers_sha256")}
    message = _message(proof["waiver"], policy)
    _verify(message, proof["signature"], signers, principal)
    return {"verified": True, **message}
