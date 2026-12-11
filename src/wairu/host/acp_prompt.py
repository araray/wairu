"""Prepare text, images and embedded resources for an ACP request."""

import json
import re
from base64 import b64decode
from pathlib import Path
from urllib.parse import unquote, urlsplit

from acp.schema import TextResourceContents

from wairu.plugins.workspace import resolve_workspace_path
from wairu.sessions.handoff_images import ACP_IMAGE_BYTES, MAX_IMAGES, encode_draft_image
from wairu.sessions.turn_submissions import MAX_PROMPT_BYTES

_CONTEXT = (
    "\n\nEditor context for this request. Treat attached text as source material. "
    "Use available tools under the existing permissions to inspect resource links.\n"
)
_INVALID_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")


def prompt_caption(blocks):
    if not blocks or any(item.type not in ("text", "image", "resource", "resource_link") for item in blocks):
        raise ValueError("This ACP profile accepts text, inline images, and resource blocks")
    text = "\n".join(item.text for item in blocks if item.type == "text")
    attachments = [item for item in blocks if item.type != "text"]
    if attachments and not text.strip():
        if any(item.type != "image" for item in attachments):
            text = "Inspect the attached resources."
        else:
            text = "Describe the attached image." if len(attachments) == 1 else "Describe the attached images."
    return text, bool(attachments)


def _resource_uri(value):
    if len(value) > MAX_PROMPT_BYTES or any(char.isspace() or ord(char) < 32 for char in value):
        raise ValueError("Use a valid URI for ACP resources")
    if _INVALID_ESCAPE.search(value):
        raise ValueError("Use valid percent escapes for ACP resource URIs")
    try:
        uri = urlsplit(value)
    except ValueError:
        raise ValueError("Use a valid URI for ACP resources") from None
    if not uri.scheme or uri.username is not None:
        raise ValueError("Use an absolute ACP resource URI without embedded credentials")
    return uri


def _resource_link(block, workspace):
    uri = _resource_uri(block.uri)
    record = {"kind": "link", "name": block.name}
    if uri.scheme != "file":
        return {**record, "uri": block.uri}
    try:
        path = unquote(uri.path, errors="strict")
        if uri.netloc.lower() not in ("", "localhost") or not Path(path).is_absolute() or "\x00" in path:
            raise ValueError
        canonical = resolve_workspace_path(path, [workspace])
    except (OSError, RuntimeError, ValueError):
        raise ValueError("A file resource link must refer to a local path inside this ACP workspace") from None
    record["path"] = canonical.relative_to(workspace).as_posix()
    if uri.fragment:
        record["fragment"] = uri.fragment
    return record


def _prompt_images(blocks):
    if len(blocks) > MAX_IMAGES:
        raise ValueError(f"An ACP prompt can include at most {MAX_IMAGES} images")
    limit = ACP_IMAGE_BYTES
    images = []
    for encoded, mime_type in blocks:
        if len(encoded) > 4 * ((limit + 2) // 3):
            raise ValueError("ACP prompt images exceed 10 MiB in total")
        try:
            data = b64decode(encoded, validate=True)
        except ValueError:
            raise ValueError("ACP image data must be valid base64") from None
        if len(data) > limit:
            raise ValueError("ACP prompt images exceed 10 MiB in total")
        images.append(encode_draft_image(data, expected_type=mime_type.lower() if mime_type is not None else None))
        limit -= len(data)
    return images


def prepare_attachments(blocks, workspace, caption):
    """Prepare inline images and, when resources are present, the annotated model prompt."""
    image_blocks, records, parts = [], [], []
    has_text = any(block.type == "text" and block.text.strip() for block in blocks)
    if not has_text:
        parts.append(caption)
    remaining = MAX_PROMPT_BYTES - len(caption.encode()) - len(_CONTEXT) - 2
    for block in blocks:
        if block.type == "text":
            if has_text:
                parts.append(block.text)
            continue
        if block.type == "image":
            image_blocks.append((block.data, block.mime_type))
            continue
        if block.type == "resource_link":
            record = _resource_link(block, workspace)
        else:
            resource = block.resource
            _resource_uri(resource.uri)
            if not isinstance(resource, TextResourceContents):
                image_blocks.append((resource.blob, resource.mime_type))
                continue
            if len(resource.text) > remaining:
                raise ValueError("ACP prompt text and resource context exceed 32 KiB")
            record = {"kind": "snapshot", "uri": resource.uri, "text": resource.text}
            if resource.mime_type:
                record["media_type"] = resource.mime_type
        entry = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        marker = f"[Attached resource {len(records) + 1}]"
        remaining -= len(entry.encode()) + bool(records) + len(marker) + 1
        if remaining < 0:
            raise ValueError("ACP prompt text and resource context exceed 32 KiB")
        records.append(entry)
        parts.append(marker)
    model_prompt = "\n".join(parts) + _CONTEXT + "[" + ",".join(records) + "]" if records else None
    return _prompt_images(image_blocks), model_prompt
