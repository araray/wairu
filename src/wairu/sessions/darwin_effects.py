"""Fly's durable record of a Darwin tool invocation crossing into execution."""

from __future__ import annotations

import json
import os
import re
import uuid
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from wairu.sessions.journal import JournalWriter, SessionJournal, contract_digest
from wairu.sessions.tool_outcomes import shell_result_summary, tool_outcome_ok

EFFECT_STOP_REASONS = frozenset({"effect_outcome_unknown", "effect_checkpoint_failed"})


def claim_fly_checkpoint(state_manager):
    """Serialize writers of the same Fly state file across processes."""
    path = getattr(state_manager, "path", None)
    if not isinstance(path, Path):
        return nullcontext()
    path = path.resolve()
    owner = uuid.uuid5(uuid.NAMESPACE_URL, f"wairu:fly-state:{path}").hex
    return JournalWriter(SessionJournal(path.parent), str(path.parent), path.name, "fly-state", owner).claim()


def save_fly_checkpoint(path: Path, data: dict) -> None:
    """Commit the private checkpoint while the Fly state lease is held."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = None
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=".fly-state-", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        os.fsync(directory)
    finally:
        os.close(directory)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class DarwinEffectCheckpoint:
    """Write the invocation before dispatch, then store bounded effect evidence."""

    def __init__(self, manager: Any, workspace: Path, session_id: str):
        self._manager = manager
        self.workspace = str(workspace.resolve())
        self.session_id = session_id
        self._effect: dict | None = None
        self._recovered: dict[str, dict] = {}

    async def restore(self, extra: dict, skip: str | None = None) -> str:
        recorded = extra.get("darwin_effect")
        recovered = extra.get("darwin_recovered_effects", [])
        if not isinstance(recovered, list):
            raise ValueError("Invalid recovered Darwin effect checkpoint.")
        for receipt in [*recovered, *([recorded] if recorded is not None else [])]:
            self._validate(receipt)
        if any(receipt["state"] in ("started", "unknown") for receipt in recovered):
            raise ValueError("Invalid recovered Darwin effect checkpoint.")
        self._recovered = {receipt["signature"]: receipt for receipt in recovered}
        if recorded is not None and recorded["state"] in ("started", "unknown"):
            if skip != recorded["id"]:
                raise ValueError(self.review_message(recorded))
            recorded = {**recorded, "state": "skipped"}
        elif skip is not None:
            raise ValueError("No unresolved Darwin invocation matches --skip-unknown-effect.")
        if recorded is not None:
            self._recovered[recorded["signature"]] = recorded
            await self._save(None)
        if not self._recovered:
            return ""
        lines = ["Fly recovered the following earlier tool invocations. Continue from their recorded outcomes."]
        for receipt in self._recovered.values():
            evidence = ", ".join(f"{name}={value}" for name, value in receipt.get("evidence", {}).items())
            state = "outcome unknown, skipped during recovery" if receipt["state"] == "skipped" else receipt["state"]
            lines.append(f"- {receipt['tool']} [{receipt['id']}] {state}" + (f" ({evidence})" if evidence else ""))
        return "\n".join(lines)

    async def initialize(self) -> None:
        await self._save(None)

    def _validate(self, receipt) -> None:
        if (not isinstance(receipt, dict) or receipt.get("version") != 1
                or not re.fullmatch(r"[0-9a-f]{32}", str(receipt.get("id", "")))
                or not re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("signature", "")))
                or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", str(receipt.get("tool", "")))
                or receipt.get("state") not in {"started", "unknown", "succeeded", "failed", "detached", "skipped"}):
            raise ValueError("Invalid Darwin effect checkpoint.")
        if (receipt.get("workspace"), receipt.get("session")) != (self.workspace, self.session_id):
            raise ValueError("Resume this Darwin effect checkpoint in its original workspace and session.")
        evidence = receipt.get("evidence", {})
        if not isinstance(evidence, dict) or evidence.keys() - {"exit_code", "timed_out", "job_id", "revision"}:
            raise ValueError("Invalid Darwin effect evidence.")
        if (
            ("exit_code" in evidence and type(evidence["exit_code"]) is not int)
            or ("timed_out" in evidence and type(evidence["timed_out"]) is not bool)
            or ("job_id" in evidence and not re.fullmatch(r"[0-9a-f]{8,64}", str(evidence["job_id"])))
            or ("revision" in evidence and not re.fullmatch(r"sha256:[0-9a-f]{64}", str(evidence["revision"])))
        ):
            raise ValueError("Invalid Darwin effect evidence.")

    @staticmethod
    def review_message(receipt: dict) -> str:
        return (f"Darwin invocation {receipt['id']} ({receipt['tool']}) has an unknown outcome. "
                f"Inspect the workspace, then use --resume --skip-unknown-effect {receipt['id']} to skip it.")

    def check(self, name: str, arguments: dict) -> None:
        if contract_digest({"tool": name, "arguments": arguments}) in self._recovered:
            raise PermissionError("This exact invocation was covered by Darwin recovery.")

    def ensure_resolved(self) -> None:
        from wairu.sessions.darwin_stream import DarwinStop

        if self._effect is not None and self._effect["state"] in ("started", "unknown"):
            raise DarwinStop("effect_outcome_unknown", self.review_message(self._effect))

    async def begin(self, name: str, arguments: dict) -> dict:
        self.ensure_resolved()
        receipt = {
            "version": 1, "id": uuid.uuid4().hex, "workspace": self.workspace, "session": self.session_id,
            "tool": name, "signature": contract_digest({"tool": name, "arguments": arguments}), "state": "started",
        }
        self._validate(receipt)
        await self._save(receipt)
        return receipt

    async def settle(self, receipt: dict, execution: dict) -> None:
        from wairu.sessions.darwin_stream import DarwinStop

        shell = shell_result_summary(receipt["tool"], execution)
        payload = execution.get("result")
        evidence = {key: shell[key] for key in ("exit_code", "timed_out") if key in shell}
        if isinstance(job_id := shell.get("job_id"), str) and re.fullmatch(r"[0-9a-f]{8,64}", job_id):
            evidence["job_id"] = job_id
        if isinstance(payload, dict) and re.fullmatch(r"sha256:[0-9a-f]{64}", str(payload.get("revision", ""))):
            evidence["revision"] = payload["revision"]
        if shell.get("state") == "detached":
            state = "detached"
        elif tool_outcome_ok(receipt["tool"], execution):
            state = "succeeded"
        elif "exit_code" in shell or shell.get("state") == "blocked" or execution.get("error_code") == "invalid_args":
            state = "failed"
        else:
            state = "unknown"
        settled = {**receipt, "state": state, "evidence": evidence}
        await self._save(settled)
        if state == "unknown":
            raise DarwinStop("effect_outcome_unknown", self.review_message(settled))

    async def _save(self, receipt: dict | None) -> None:
        from wairu.sessions.darwin_stream import DarwinStop

        try:
            await self._manager.checkpoint(
                session_id=self.session_id, extra={
                    "execution_engine": "darwin", "darwin_effect": receipt,
                    "darwin_recovered_effects": list(self._recovered.values()),
                },
            )
        except Exception as exc:
            raise DarwinStop("effect_checkpoint_failed", "Could not save the Darwin effect checkpoint.") from exc
        self._effect = receipt
