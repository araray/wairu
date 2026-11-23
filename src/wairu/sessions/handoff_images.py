"""Identify exact inline images in the original private conversation."""

import re
from base64 import b64decode
from binascii import Error
from hashlib import sha256

from wairu.sessions.handoff_summary import json_line
from wairu.sessions.journal import contract_digest

IMAGE_TOKEN_ESTIMATE = 16_384
MAX_IMAGES = 8
MAX_BYTES = 64 * 1024 * 1024
_IMAGE_BYTES = 20 * 1024 * 1024
_TYPE = re.compile(r"image/[a-zA-Z0-9][a-zA-Z0-9.+-]{0,63}")
_REFERENCE = re.compile(r"[0-9a-f]{64}")


def require_vision_route(client, provider, model):
    """Check the direct route used for a newly restored attachment."""
    from llmcore.exceptions import LLMCoreError

    routing = client.routing.settings()
    if routing.get("enabled") and any(routing.get(key) for key in ("default_pool", "default_lane", "classifier_chain")):
        raise ValueError("Use a direct vision model to reattach a saved image")
    try:
        adapter = client.get_provider(provider)
        card = client.get_chat_model_card(adapter, model or adapter.default_model)
    except LLMCoreError as exc:
        raise ValueError("The selected vision route is unavailable") from exc
    if (card is None or card.capabilities.vision is not True
            or getattr(adapter, "supports_inline_chat_image_data", False) is not True):
        raise ValueError("Reattaching a saved image requires a model with known vision support")


def _record(message_id, index, image):
    if not isinstance(image, dict) or set(image) != {"data", "media_type"}:
        raise ValueError("The image has no self-contained saved bytes")
    encoded, mime = image["data"], image["media_type"]
    if (
        not isinstance(mime, str) or not _TYPE.fullmatch(mime)
        or not isinstance(encoded, str) or len(encoded) > 4 * ((_IMAGE_BYTES + 2) // 3)
    ):
        raise ValueError("The saved image type or size is unsupported")
    try:
        raw = b64decode(encoded, validate=True)
    except (Error, ValueError):
        raise ValueError("The saved image encoding is invalid") from None
    if not 0 < len(raw) <= _IMAGE_BYTES:
        raise ValueError("The saved image size is unsupported")
    record = {"message_id": message_id, "index": index, "media_type": mime,
              "bytes": len(raw), "sha256": sha256(raw).hexdigest()}
    return {"ref": contract_digest(record), **record}


def image_records(message, *, enabled=True):
    """Select only self-contained Wairu user attachments, or preserve the boundary."""
    media = {
        key for key in message.metadata if key.startswith("inline_") or key in {"content_parts", "attachments"}
    }
    if not media:
        return []
    if not enabled or media != {"inline_images"} or message.role != "user":
        raise ValueError("The message contains other media")
    images = message.metadata["inline_images"]
    if not isinstance(images, list) or not 1 <= len(images) <= MAX_IMAGES:
        raise ValueError("The message has an unsupported inline image list")
    records, size = [], 0
    for index, image in enumerate(images):
        entry = _record(message.id, index, image)
        size += entry["bytes"]
        if size > MAX_BYTES:
            raise ValueError("The saved image list exceeds the cut limit")
        records.append(entry)
    return records


def render_images(records):
    if not records:
        return ""
    return (
        "\n\nSaved images were omitted from this request. Ask the operator to reattach an image "
        "with /image-ref REF when its visual details are needed.\n"
        + "\n".join(json_line({"ref": row["ref"], "source": row["message_id"], "index": row["index"],
                              "media_type": row["media_type"]}) for row in records)
    )


def recover_images(messages, records, refs):
    if not refs or len(refs) > MAX_IMAGES or any(not isinstance(ref, str) or not _REFERENCE.fullmatch(ref) for ref in refs):
        raise ValueError("Use a saved image reference from the current handoff")
    index = {row["ref"]: row for row in records}
    sources = {message.id: message for message in messages}
    result = []
    for ref in refs:
        row = index.get(ref)
        if row is None or row["message_id"] not in sources:
            raise ValueError("The image reference is unavailable in this conversation")
        message = sources[row["message_id"]]
        position = row["index"]
        candidates = message.metadata.get("inline_images", ())
        if not 0 <= position < len(candidates) or _record(message.id, position, candidates[position]) != row:
            raise ValueError("The saved image differs from its reviewed occurrence")
        result.append(dict(message.metadata["inline_images"][position]))
    return result
