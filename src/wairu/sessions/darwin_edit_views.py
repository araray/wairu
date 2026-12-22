"""Project recorded Darwin file reviews without reading the working tree."""

from pathlib import Path

from wairu.sessions.batch_patch import PATCH_FILES, valid_patch_manifest
from wairu.sessions.darwin_effects import confirmed_grouped_patch
from wairu.sessions.darwin_shared_review import DARWIN_REVIEW_DECIDED, approval_display_state
from wairu.sessions.file_publication import PUBLICATION_LABELS
from wairu.sessions.journal import JournalWriter, contract_digest
from wairu.sessions.mutation_preview import MUTATING_FILE_TOOLS
from wairu.sessions.patch_undo import PatchUndo

_EDIT_TOOLS = MUTATING_FILE_TOOLS | {PATCH_FILES}
_IMAGE_STATES = {"after": "post-image confirmed", "before": "pre-image observed", "diverged": "diverged"}


def load_darwin_edit_history(db, journal, workspace: str, turn_id: str, stream, *, shared_only=False,
                             include_unretained_proofs=False):
    from wairu.sessions.darwin_recording import DarwinRecording

    recording = DarwinRecording(JournalWriter(journal, workspace, stream["parent"], stream["category"], turn_id))
    sources = {} if shared_only else PatchUndo.darwin_sources(db, workspace)
    history = DarwinEditHistory(Path(workspace), shared_only=shared_only,
                                undo_tokens={token for token, turn in sources.items() if turn == turn_id},
                                include_unretained_proofs=include_unretained_proofs)
    recording.load_in(db, on_receipt=history.observe)
    return recording, history


def _preview_from_review(review, workspace, name, *, shared_only):
    if (retained := review.get("reviewed_edit")) and not shared_only:
        return retained.get("files"), retained.get("diff")
    if shared := review.get("shared_review"):
        if name == PATCH_FILES and (images := shared.get("files")):
            files = [{**image, **{key: str(workspace / image[key]) for key in ("path", "move_to") if key in image}}
                     for image in images]
            return files, shared.get("diff")
        if image := shared.get("file"):
            files = [{"path": str(workspace / image["path"]), "before": image["before"], "after": image["after"]}]
            return files, image.get("diff")
    return review.get("patch_images") or [], None


def _within_workspace(files, workspace):
    return all(isinstance(path, str) and Path(path).is_relative_to(workspace) and ".." not in Path(path).parts
               for image in files for path in (image["path"], image.get("move_to", image["path"])))


class DarwinEditHistory:
    def __init__(self, workspace, *, shared_only, undo_tokens, include_unretained_proofs=False):
        self.workspace = workspace
        self.shared_only = shared_only
        self.undo_tokens = undo_tokens
        self.include_unretained_proofs = include_unretained_proofs
        self.operations = {}
        self.proofs = {}

    def observe(self, event, recording):
        sequence = event["seq"]
        body = event["body"]
        if event["kind"] == DARWIN_REVIEW_DECIDED:
            self._review(sequence, recording.extra["pending_approval"], recording)
        elif event["kind"] == "darwin.checkpoint":
            if review := body.get("pending_approval"):
                self._review(sequence, review, recording)
            if effect := body.get("darwin_effect"):
                self._effect(sequence, effect, recording, recovered=False)
            for effect in body.get("darwin_recovered_effects", ()):
                self._effect(sequence, effect, recording, recovered=True)

    def _review(self, sequence, review, recording):
        link = recording.tool_lineage.pending_review
        if not link or review.get("kind", "file") != "file" or (name := link["tool"]) not in _EDIT_TOOLS:
            return
        if self.shared_only and not review.get("shared_review"):
            return
        opened = link["review_at"]
        if opened not in self.operations:
            files, diff = _preview_from_review(review, self.workspace, name, shared_only=self.shared_only)
            if (not isinstance(files, list) or any(not isinstance(file, dict) or "path" not in file for file in files)
                    or not _within_workspace(files, self.workspace)):
                raise ValueError("Recorded Darwin file review images are outside the workspace or invalid.")
            if name == PATCH_FILES and files and not valid_patch_manifest(files):
                raise ValueError("Invalid grouped file images in the recorded Darwin review.")
            if isinstance(diff, str):
                if not isinstance(files, list) or not files or (name != PATCH_FILES and len(files) != 1):
                    raise ValueError("Saved text has no corresponding Darwin file images.")
                digest = (contract_digest({"files": files, "diff": diff}) if name == PATCH_FILES else
                          contract_digest({**files[0], "diff": diff}))
                if digest != review["preview"]:
                    raise ValueError("Saved text differs from the recorded Darwin file review.")
            self.operations[opened] = ({
                "operation": len(self.operations) + 1, "step": review["act"]["iteration"], "tool": name,
                "state": "awaiting approval", "files": [{**file, "state": "not started"} for file in files],
                "proposal_sequence": link.get("attempt_at"), "review_sequence": opened,
                "approval_sequence": None, "effect_sequence": None, "result_sequence": None,
                "recorded_patch": False, "single_file_undo": False, "has_reviewed_diff": isinstance(diff, str),
            }, diff)
        entry, _ = self.operations[opened]
        state = approval_display_state(review)
        if state in {"approved", "denied"}:
            entry["state"] = state
            if entry["approval_sequence"] is None:
                entry["approval_sequence"] = sequence
        elif state == "stale":
            entry.update(state="stale target", result_sequence=sequence)

    def _effect(self, sequence, effect, recording, *, recovered):
        link = recording.tool_lineage.effects.get(effect["id"])
        if not link or (opened := link["review_at"]) not in self.operations:
            return
        entry, _ = self.operations[opened]
        entry["effect_sequence"] = link["effect_at"]
        if entry["approval_sequence"] is None:
            entry["approval_sequence"] = link["effect_at"]
        patch = effect.get("patch_files")
        if patch and not entry["files"] and valid_patch_manifest(patch.get("files")):
            if not _within_workspace(patch["files"], self.workspace):
                raise ValueError("Recorded grouped patch is outside the workspace.")
            entry["files"] = [{**file, "state": "unknown"} for file in patch["files"]]
        if (entry["result_sequence"] is not None or effect["state"] in {"started", "unknown"}):
            if entry["result_sequence"] is None:
                entry["state"] = "outcome unconfirmed"
                for file in entry["files"]:
                    file["state"] = "unknown"
            return
        entry["result_sequence"] = sequence
        evidence = effect.get("evidence", {})
        if patch and confirmed_grouped_patch(effect):
            states = evidence["patch_states"]
            if not _within_workspace(patch["files"], self.workspace):
                raise ValueError("Recorded grouped patch is outside the workspace.")
            entry["files"] = [{**file, "state": _IMAGE_STATES[state]}
                              for file, state in zip(patch["files"], states, strict=True)]
            entry["state"] = ("patch stopped" if effect["state"] == "failed" else
                              "post-images observed" if recovered else "applied")
            if "after" in states:
                self.proofs[entry["operation"]] = {
                    **patch, "applied_paths": [file["path"] for file, state in zip(patch["files"], states, strict=True)
                                               if state == "after"],
                }
                entry["recorded_patch"] = True
        elif ((image := effect.get("file_edit")) and effect["state"] in {"succeeded", "failed"}
              and evidence.get("revision") == image["after"]):
            file = {key: value for key, value in image.items() if key != "publication"}
            file.update(path=str(self.workspace / image["path"]), state="post-image confirmed")
            entry.update(files=[file], state="partially applied" if effect["state"] == "failed" else
                         "post-image observed" if recovered else "applied")
            retained = effect["id"] in self.undo_tokens
            if (retained or self.include_unretained_proofs) and entry["tool"] == effect["tool"] and _within_workspace([file], self.workspace):
                self.proofs[entry["operation"]] = {"token": effect["id"], "files": [file]}
                entry["single_file_undo"] = retained
        elif observed := PUBLICATION_LABELS.keys() & evidence.keys():
            error, = observed
            entry["state"] = PUBLICATION_LABELS[error]
            for file in entry["files"]:
                file["state"] = entry["state"]
        elif (offer := effect.get("editor_handoff")) and evidence.get("editor_outcome") == "acknowledged":
            if files := offer.get("files"):
                entry["files"] = [{**file, "state": "post-image confirmed"} for file in files]
            else:
                for file in entry["files"]:
                    file["state"] = "post-image confirmed"
            entry["state"] = "editor acknowledged"
        else:
            entry["state"] = "outcome unconfirmed" if effect["state"] == "skipped" else "failed"

    @property
    def rows(self):
        return list(self.operations.values())
