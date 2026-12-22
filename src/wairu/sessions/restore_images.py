"""Compose and review an exact restoration from recorded file images."""

from wairu.plugins.patch_files import MAX_BYTES, MAX_FILES, PreparedFile, inspect_patch_files
from wairu.sessions.batch_patch import PATCH_FILES
from wairu.sessions.mutation_preview import workspace_patch_diff


def compose_inverse(store, edits, resolve):
    """Join adjacent pre- and post-images into one inverse per path."""
    net = {}
    for proof, source in edits:
        try:
            inverse = store.inverse_plan(proof["token"], resolve, approved=proof["files"],
                                         applied_paths=proof.get("applied_paths"))
            if (store.writer_tool(proof["token"]) or PATCH_FILES) != source["tool"]:
                raise ValueError("The retained undo images belong to another tool")
        except ValueError as exc:
            raise ValueError(f"Restore images are unavailable for turn {source['turn']} "
                             f"operation {source['operation']}. {exc}") from exc
        for edit in inverse:
            earlier = net.get(edit.path)
            restored_mode = edit.post_mode if edit.after is not None else None
            if earlier and (edit.after, restored_mode) != (earlier.before, earlier.mode):
                raise ValueError("An intervening write breaks the recorded file history. "
                                 "Inspect the affected edit receipts before restoring.")
            original, mode = (earlier.after, earlier.post_mode) if earlier else (edit.after, restored_mode)
            net[edit.path] = PreparedFile(edit.path, edit.before, original, edit.mode,
                                          installed_mode=mode if mode != edit.mode and original is not None else None)
    plan = tuple(sorted(
        (edit for edit in net.values() if (edit.before, edit.mode) != (edit.after, edit.post_mode)),
        key=lambda edit: (edit.after is None, edit.path),
    ))
    if (len(plan) > MAX_FILES or any(max(len(edit.before or b""), len(edit.after or b"")) > MAX_BYTES for edit in plan)
            or sum(len(edit.before or b"") + len(edit.after or b"") for edit in plan) > MAX_BYTES):
        raise ValueError("The tracked changes exceed the local patch limits.")
    return plan


def recorded_installation(store, token, resolve):
    # A staged restoration can resume even if an earlier source image was pruned.
    inverse = store.inverse_plan(token, resolve)
    return tuple(
        PreparedFile(edit.path, edit.after, edit.before, edit.post_mode if edit.after is not None else None,
                     installed_mode=edit.mode if edit.before is not None and edit.mode != edit.post_mode else None)
        for edit in inverse
    )


def restoration_state(manifest, resolve, *, started):
    observed = inspect_patch_files(manifest, None, resolve)
    states = {row["state"] for row in observed}
    if "diverged" in states or ("after" in states and not started):
        return "conflict", observed
    if states == {"after"}:
        return "applied", observed
    return ("resume" if started else "ready"), observed


def restore_diff(plan, workspace):
    from llmcore.bridge.redact import redact

    from wairu.sessions.session_redaction import redact_known_secrets

    parts = []
    for edit in plan:
        name = edit.path.relative_to(workspace).as_posix()
        if edit.before != edit.after:
            try:
                parts.append(workspace_patch_diff((edit,), workspace))
            except UnicodeDecodeError:
                parts.append(f"{name} · restore a recorded binary image")
        if edit.before is not None and edit.after is not None and edit.mode != edit.post_mode:
            parts.append(f"{name} · mode {edit.mode:04o} → {edit.post_mode:04o}")
    return redact_known_secrets(redact("\n".join(parts)))
