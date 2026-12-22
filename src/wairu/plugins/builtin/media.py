# src/wairu/plugins/builtin/media.py
"""
Multimodal media plugin (F12).

Bridges llmcore's optional media surfaces into Wairu's tool bus:

* **Vision** (read-only): ``read_image`` / ``describe_image`` load a local
  image, send it to the active vision-capable model via the
  ``Message.metadata`` ``inline_images`` convention, and return the model's
  text description.  Gated on the active model card's ``vision`` capability —
  a model that cannot see images reports a typed ``"unsupported"`` result
  instead of crashing.
* **Document / audio intelligence** (read-only): ``ocr`` uses the
  provider's document API. ``transcribe`` uses the selected speech route
  through the provider's legacy method or llmcore's media router.
* **Generation** (write, approval-gated): ``generate_image`` /
  ``generate_speech`` wrap the provider's ``generate_image`` /
  ``generate_speech`` and WRITE the result to ``out_path``.  Both
  ``requires_approval = True`` (risk ``"medium"``); unsupported providers
  return a typed result rather than raising.

**Advertisement strategy.**  Unlike the ``llmcore_sandbox`` opt-in plugin
(which hides its tools until a backend is up), this plugin **advertises all
its tools whenever enabled and returns typed ``"unsupported"`` results at
call time**.  The reason is that the *active* model/provider can change mid
session (a REPL ``/model`` switch, an F5 route), so vision/OCR/TTS support is
a per-call property, not a load-time one; re-deriving the advertised set on
every model change would be churny and race-prone.  The read-only tools are
enabled by default (``[wairu.plugins.media] enabled = true``); the two
generation tools always stay behind HITL approval.

Config (``[wairu.plugins.media]``)::

    enabled   = true     # advertise the media tools (read-only + gen)
    max_bytes = 20971520 # 20 MiB cap on files this plugin reads/encodes
"""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
import os
import sqlite3
import stat
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, ClassVar

from wairu.plugins.base import ToolDefinition, WairuPlugin, tool
from wairu.plugins.workspace import open_canonical_file, write_new_private_file
from wairu.sessions.tool_artifacts import image_output_type, speech_output_type
from wairu.sessions.tool_routes import (
    ToolRoute,
    active_tool_provider,
    current_tool_route,
    provider_tool_chat,
    provider_tool_problem,
    record_media_provider_call,
    tool_model_card,
)

if TYPE_CHECKING:
    from wairu.sessions.journal import JournalWriter

logger = logging.getLogger(__name__)

#: Default cap (bytes) on files the plugin reads / base64-encodes.
_DEFAULT_MAX_BYTES = 20 * 1024 * 1024

#: Fallback prompt used by ``read_image`` and by ``describe_image`` when the
#: caller supplies none.
_DEFAULT_DESCRIBE_PROMPT = "Describe this image in detail, including any visible text."


# ---------------------------------------------------------------------------
# Module-level helpers (shared with the REPL /image command and headless -p)
# ---------------------------------------------------------------------------


def guess_image_media_type(path: str | Path) -> str:
    """Best-effort image media type from a file name (defaults to png)."""
    guessed, _ = mimetypes.guess_type(str(path))
    if guessed and guessed.startswith("image/"):
        return guessed
    return "image/png"


def _validate_readable(path: str | Path, max_bytes: int) -> Path:
    """Return an existing, size-checked file path (sync — safe off-loop).

    Raises ``FileNotFoundError`` when the path is not a file and
    ``ValueError`` when it exceeds ``max_bytes`` (0 disables the cap).
    """
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"file not found: {p}")
    if max_bytes and p.stat().st_size > max_bytes:
        raise ValueError(f"file too large ({p.stat().st_size} bytes > {max_bytes} byte cap): {p}")
    return p


def _read_bytes(path: str | Path, max_bytes: int) -> bytes:
    """Read and size-check a file (sync helper — keeps async bodies clean)."""
    return _validate_readable(path, max_bytes).read_bytes()


def _write_bytes(out_path: str | Path, data: bytes) -> str:
    """Write *data* to ``out_path`` (creating parents); return the final path."""
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.write_bytes(data) != len(data):
        raise OSError("Short media write")
    return str(out)


def _snapshot_dictation(path: Path, max_bytes: int) -> tuple[bytes, str]:
    with open_canonical_file(path) as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Choose a regular workspace audio file")
        if max_bytes and before.st_size > max_bytes:
            raise ValueError(f"The recording exceeds the configured {max_bytes:,}-byte media limit")
        data = stream.read(before.st_size + 1)
        after = os.fstat(stream.fileno())
        if len(data) != before.st_size or (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns,
        ):
            raise ValueError("The recording changed while it was being read")
    suffix = {
        "audio/wav": ".wav", "audio/mpeg": ".mp3", "audio/flac": ".flac", "audio/ogg": ".ogg",
    }.get(speech_output_type(data, "mp3"))
    if suffix is None and path.suffix.casefold() == ".m4a" and data[4:8] == b"ftyp":
        suffix = ".m4a"
    if suffix is None:
        raise ValueError("Choose a WAV, MP3, FLAC, Ogg, or M4A recording")
    return data, suffix


def load_inline_image(
    path: str | Path,
    *,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> dict[str, str]:
    """Load a local image as an ``inline_images`` dict.

    Args:
        path: Path to a local image file.
        max_bytes: Reject files larger than this (0 disables the cap).

    Returns:
        ``{"data": <base64 str>, "media_type": <mime str>}`` — the exact
        shape consumed by the provider ``metadata["inline_images"]``
        convention.

    Raises:
        FileNotFoundError: The path does not exist or is not a file.
        ValueError: The file exceeds ``max_bytes``.
    """
    p = _validate_readable(path, max_bytes)
    return {
        "data": base64.b64encode(p.read_bytes()).decode("ascii"),
        "media_type": guess_image_media_type(p),
    }


def _provider_implements(provider: Any, method_name: str) -> bool:
    """Whether *provider* overrides the base media method ``method_name``.

    The base :class:`~llmcore.providers.base.BaseProvider` ships default
    media methods that raise ``NotImplementedError``; a provider that
    actually supports the capability overrides them.  Comparing the bound
    class attribute against the base lets us report ``"unsupported"`` without
    issuing (and paying for) a doomed API call.
    """
    try:
        from llmcore.providers.base import BaseProvider
    except Exception:
        return False
    base_attr = getattr(BaseProvider, method_name, None)
    prov_attr = getattr(type(provider), method_name, None)
    return prov_attr is not None and prov_attr is not base_attr


# ---------------------------------------------------------------------------
# Plugin
# ---------------------------------------------------------------------------


class MediaPlugin(WairuPlugin):
    """Vision, OCR, transcription, and media generation tools (F12)."""

    name = "media"
    version = "1.0.0"
    description = "Vision (describe/ocr/transcribe) and media generation tools"
    author = "Wairu Team"
    tags: ClassVar[list[str]] = ["media", "vision", "multimodal", "builtin"]

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        self._llmcore: Any = None
        self._enabled = True
        self._max_bytes = _DEFAULT_MAX_BYTES
        self._retain_artifacts = False
        self._artifact_scope: tuple[str, str] | None = None

    async def initialize(self) -> None:
        self._enabled = bool(self.config.get("enabled", True))
        self._retain_artifacts = self.config.get("retain_artifacts") is True
        try:
            self._max_bytes = int(self.config.get("max_bytes", _DEFAULT_MAX_BYTES))
        except (TypeError, ValueError):
            self._max_bytes = _DEFAULT_MAX_BYTES
        self._llmcore = None
        self._initialized = True

    async def shutdown(self) -> None:
        self._llmcore = None
        self._artifact_scope = None

    async def on_session_start(self, session_id: str) -> None:
        if self._retain_artifacts:
            self._artifact_scope = str(Path.cwd().resolve()), session_id

    async def on_session_end(self, session_id: str) -> None:
        if self._artifact_scope is not None and self._artifact_scope[1] == session_id:
            self._artifact_scope = None

    def set_llmcore(self, llmcore: Any) -> None:
        """Inject the shared LLMCore instance (owns providers + model cards)."""
        self._llmcore = llmcore

    def get_tools(self) -> list[ToolDefinition]:
        """Advertise the media tools only when the plugin is enabled."""
        if not self._enabled:
            return []
        return super().get_tools()

    # ------------------------------------------------------------------
    # Provider / model resolution
    # ------------------------------------------------------------------

    def _active_route(self, configured_route: ToolRoute | None = None) -> tuple[Any | None, str | None]:
        if self._llmcore is None:
            return None, None
        try:
            return active_tool_provider(self._llmcore, configured_route=configured_route)
        except Exception as exc:
            logger.debug("media: active provider unavailable: %s", exc)
            return None, None

    @staticmethod
    def _missing_provider() -> dict[str, Any]:
        return {"status": "error", "error": provider_tool_problem() or "no active provider"}

    def _provider_name(self, provider: Any) -> str:
        try:
            return str(provider.get_name())
        except Exception:
            return "unknown"

    def _active_model_card(self, provider: Any, model: str | None) -> Any | None:
        if not model:
            return None
        try:
            return tool_model_card(self._llmcore, provider, model)
        except Exception as exc:
            logger.debug("media: model card lookup failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Vision (read-only)
    # ------------------------------------------------------------------

    @tool(
        description=(
            "Load a local image and have the active vision model describe it. "
            "Returns the model's textual description. Requires a vision-capable "
            "model; reports 'unsupported' cleanly otherwise."
        ),
        risk_level="low",
        idempotent=True,
        permissions=["read_fs"],
        tags=["media", "vision"],
    )
    async def read_image(self, path: str) -> dict[str, Any]:
        """Describe a local image using the active vision model."""
        return await self._describe_image_impl(path, _DEFAULT_DESCRIBE_PROMPT, tool="read_image")

    @tool(
        description=(
            "Load a local image and ask the active vision model about it with a "
            "custom prompt (e.g. 'what error is shown?'). Returns the model's "
            "answer. Requires a vision-capable model; reports 'unsupported' "
            "cleanly otherwise."
        ),
        risk_level="low",
        idempotent=True,
        permissions=["read_fs"],
        tags=["media", "vision"],
    )
    async def describe_image(self, path: str, prompt: str = "") -> dict[str, Any]:
        """Answer a question about a local image via the active vision model."""
        return await self._describe_image_impl(path, prompt or _DEFAULT_DESCRIBE_PROMPT, tool="describe_image")

    async def _describe_image_impl(self, path: str, prompt: str, *, tool: str) -> dict[str, Any]:
        if self._llmcore is None:
            return {"status": "error", "error": "llmcore is not available"}

        provider, model = self._active_route()
        if provider is None:
            return self._missing_provider()
        pname = self._provider_name(provider)
        card = self._active_model_card(provider, model)
        if card is not None:
            vision = bool(getattr(getattr(card, "capabilities", None), "vision", False))
            if not vision:
                return {
                    "status": "unsupported",
                    "reason": (
                        f"model '{model}' (provider '{pname}') does not support "
                        f"image input (vision)"
                    ),
                }

        try:
            image = load_inline_image(path, max_bytes=self._max_bytes)
        except (FileNotFoundError, ValueError) as exc:
            return {"status": "error", "error": str(exc)}

        try:
            from llmcore.models import Message, Role
        except Exception as exc:  # pragma: no cover - llmcore always present
            return {"status": "error", "error": f"llmcore models unavailable: {exc}"}

        image_message = Message(
            role=Role.USER,
            content="",
            metadata={"inline_images": [image]},
        )
        # Isolated, non-persisted session so the vision sub-call never
        # pollutes the caller's conversation history.
        ephemeral_id = f"media-vision-{uuid.uuid4().hex[:12]}"
        try:
            response = await provider_tool_chat(
                self._llmcore, prompt, tool=tool, legacy_session_id=ephemeral_id,
                enable_rag=False,
                extra_messages=[image_message],
            )
        except TypeError as exc:
            # Backend does not accept extra_messages → cannot attach the image.
            logger.debug("media: describe_image extra_messages unsupported: %s", exc)
            return {
                "status": "unsupported",
                "reason": "the active llmcore backend cannot attach inline images",
            }
        except Exception as exc:
            return {"status": "error", "error": f"vision request failed: {exc}"}

        return {
            "status": "success",
            "path": str(path),
            "media_type": image["media_type"],
            "description": str(response) if response is not None else "",
        }

    # ------------------------------------------------------------------
    # OCR / transcription (read-only)
    # ------------------------------------------------------------------

    @tool(
        description=(
            "Run OCR / document intelligence on a local document (image or PDF) "
            "using the active provider's OCR API. Returns the extracted text. "
            "Reports 'unsupported' cleanly when the provider has no OCR."
        ),
        risk_level="low",
        idempotent=True,
        permissions=["read_fs"],
        tags=["media", "ocr"],
    )
    async def ocr(self, path: str) -> dict[str, Any]:
        """Extract text from a local document via the provider OCR API."""
        provider, _ = self._active_route()
        if provider is None:
            return self._missing_provider()
        pname = self._provider_name(provider)
        if not _provider_implements(provider, "ocr"):
            return {"status": "unsupported", "reason": f"OCR not supported by '{pname}'"}

        try:
            document = _read_bytes(path, self._max_bytes)
        except (FileNotFoundError, ValueError) as exc:
            return {"status": "error", "error": str(exc)}

        try:
            result = await provider.ocr(document)
        except NotImplementedError:
            return {"status": "unsupported", "reason": f"OCR not supported by '{pname}'"}
        except Exception as exc:
            return {"status": "error", "error": f"OCR failed: {exc}"}

        record_media_provider_call("ocr", pname, result)
        pages = list(getattr(result, "pages", []) or [])
        text = "\n\n".join(
            str(page.get("markdown", "")) for page in pages if isinstance(page, dict)
        )
        return {
            "status": "success",
            "path": str(path),
            "provider": pname,
            "pages": len(pages),
            "text": text,
        }

    @tool(
        description=(
            "Transcribe a local audio file using the configured speech route "
            "or the active provider. Returns the transcript and any provider "
            "timings or speaker labels."
        ),
        risk_level="low",
        idempotent=True,
        permissions=["read_fs"],
        tags=["media", "audio", "transcription"],
    )
    async def transcribe(self, path: str) -> dict[str, Any]:
        """Transcribe a local audio file via the provider STT API."""
        return await self._transcribe(path)

    def _native_transcription_route(self, provider: Any, configured_route: ToolRoute | None):
        from llmcore.exceptions import ConfigError, MediaCapabilityError
        from llmcore.media import MediaCapability, MediaManager

        try:
            media = getattr(self._llmcore, "media", None)
        except ConfigError:
            return None
        if not isinstance(media, MediaManager):
            return None
        route = configured_route or current_tool_route()
        candidates = (route.instance,) if route else media.who_can(MediaCapability.ASR)
        for instance in candidates:
            try:
                if media.resolve(MediaCapability.ASR, provider=instance) is provider:
                    return media, instance
            except MediaCapabilityError:
                continue
        return None

    async def _transcribe(self, path: str, dictation: JournalWriter | None = None) -> dict[str, Any]:
        from llmcore.media import MediaJob, MediaRef, MediaResult
        from llmcore.models_multimodal import TranscriptionResult

        from wairu.sessions.speech_usage import begin_dictation, finish_dictation

        configured_route = None
        if (value := self.config.get("transcription_route")) is not None:
            instance, _, model = value.partition(":") if isinstance(value, str) else (None, None, None)
            configured_route = ToolRoute.from_receipt({"instance": instance, "model": model})
            if configured_route is None:
                return {"status": "error", "error": "Set media.transcription_route to INSTANCE:MODEL"}
        provider, model = self._active_route(configured_route)
        if provider is None:
            if configured_route is not None and provider_tool_problem() is None:
                return {"status": "error", "error": "The configured transcription provider is unavailable"}
            return self._missing_provider()
        pname = self._provider_name(provider)
        legacy = _provider_implements(provider, "transcribe_audio")
        native_route = None if legacy else self._native_transcription_route(provider, configured_route)
        if native_route is None and not legacy:
            return {
                "status": "unsupported",
                "reason": f"transcription not supported by '{pname}'",
            }

        try:
            audio_path = str(_validate_readable(path, self._max_bytes))
        except (FileNotFoundError, ValueError) as exc:
            return {"status": "error", "error": str(exc)}

        if dictation is not None and configured_route is not None:
            try:
                await begin_dictation(dictation, configured_route)
            except (OSError, sqlite3.Error):
                logger.warning("Could not record the dictation dispatch")
                dictation = None

        try:
            if native_route is None:
                result = await provider.transcribe_audio(
                    audio_path, **({"model": model} if configured_route is not None else {}),
                )
            else:
                media, instance = native_route
                mime = {".wav": "audio/wav", ".wave": "audio/wav", ".m4a": "audio/m4a"}.get(
                    Path(audio_path).suffix.lower()
                )
                result = await media.audio.transcribe(
                    audio=MediaRef.from_path(audio_path, mime_type=mime),
                    provider=instance, model=model if configured_route is not None else None,
                )
                if isinstance(result, MediaJob):
                    result = await media.wait(result)
        except NotImplementedError:
            return {
                "status": "unsupported",
                "reason": f"transcription not supported by '{pname}'",
            }
        except Exception as exc:
            return {"status": "error", "error": f"transcription failed: {exc}"}

        if dictation is not None:
            try:
                await finish_dictation(dictation, getattr(result, "usage", None))
            except (OSError, sqlite3.Error):
                logger.warning("Could not record the dictation completion")
        record_media_provider_call("transcribe", pname, result, configured_route=configured_route)
        if isinstance(result, MediaResult):
            if not result.artifacts:
                return {"status": "error", "error": "provider returned no transcript"}
            result = TranscriptionResult.from_artifact(result.artifact, model=result.model)
        report = {
            "status": "success",
            "path": str(path),
            "provider": pname,
            "text": str(getattr(result, "text", "") or ""),
            "language": getattr(result, "language", None),
        }
        if configured_route is not None:
            report["configured_instance"] = configured_route.instance
        if model_used := getattr(result, "model", None):
            report["model"] = model_used
        if (duration := getattr(result, "duration_seconds", None)) is not None:
            report["duration_seconds"] = duration
        if isinstance(result, TranscriptionResult) and result.segments:
            report["segments"] = [segment.model_dump(mode="json", exclude_none=True) for segment in result.segments]
        return report

    async def transcribe_draft(self, source: Path, *, usage: JournalWriter | None = None) -> str:
        """Send a stable workspace recording through the explicit speech route."""
        if not self._enabled:
            raise ValueError("Enable the Wairu media plugin to transcribe a draft")
        if self.config.get("transcription_route") is None:
            raise ValueError("Set wairu.plugins.media.transcription_route to INSTANCE:MODEL before dictating")
        data, suffix = await asyncio.to_thread(_snapshot_dictation, source, self._max_bytes)
        with TemporaryDirectory(prefix="wairu-dictation-") as temporary:
            recording = Path(temporary) / f"recording{suffix}"
            await asyncio.to_thread(write_new_private_file, recording, data)
            result = await self._transcribe(str(recording), usage)
        if result["status"] == "success":
            return result["text"]
        reason = result.get("reason") or result.get("error") or ""
        if not reason or reason.startswith("transcription failed:"):
            reason = "The configured speech route could not transcribe this recording"
        raise ValueError(reason)

    # ------------------------------------------------------------------
    # Generation (write — approval-gated)
    # ------------------------------------------------------------------

    async def _save_generated_media(
        self, out_path: str, payload: bytes, *, label: str, media_type: str, details: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            written_path = await asyncio.to_thread(_write_bytes, out_path, payload)
        except Exception as exc:
            return {"status": "error", "error": f"could not write {out_path}: {exc}"}

        result = {"status": "success", "path": written_path, "written": True, **details}
        if not self._retain_artifacts:
            return result
        if self._artifact_scope is None:
            return {**result, "artifact_state": "unavailable", "artifact_note": "No active workspace session"}

        from wairu.sessions.journal import default_journal
        from wairu.sessions.produced_artifacts import ProducedArtifact, publish_artifact_batch

        workspace, session_id = self._artifact_scope
        filename = "".join(char for char in Path(written_path).name if char.isprintable())[:90]
        artifact_label = f"{label} · {filename}" if filename else label
        try:
            catalog_id, (record,) = await asyncio.to_thread(
                publish_artifact_batch, default_journal(), workspace, session_id, kind="media",
                outputs=(ProducedArtifact(artifact_label, media_type, payload),),
            )
        except (OSError, ValueError, sqlite3.Error):
            return {**result, "artifact_state": "unavailable", "artifact_note": "Could not retain generated media"}
        return {**result, "artifact": {**record, "kind": "media", "catalog_id": catalog_id}}

    @tool(
        description=(
            "Generate an image from a text prompt using the active provider's "
            "image-generation API and WRITE it to out_path. Approval-gated. "
            "Reports 'unsupported' cleanly when the provider cannot generate images."
        ),
        requires_approval=True,
        risk_level="medium",
        permissions=["write_fs"],
        tags=["media", "generation", "image"],
    )
    async def generate_image(self, prompt: str, out_path: str) -> dict[str, Any]:
        """Generate an image and write it to ``out_path`` (approval-gated)."""
        provider, _ = self._active_route()
        if provider is None:
            return self._missing_provider()
        pname = self._provider_name(provider)
        if not _provider_implements(provider, "generate_image"):
            return {
                "status": "unsupported",
                "reason": f"image generation not supported by '{pname}'",
            }

        try:
            result = await provider.generate_image(prompt)
        except NotImplementedError:
            return {
                "status": "unsupported",
                "reason": f"image generation not supported by '{pname}'",
            }
        except Exception as exc:
            return {"status": "error", "error": f"image generation failed: {exc}"}

        record_media_provider_call("generate_image", pname, result)
        images = list(getattr(result, "images", []) or [])
        if not images:
            return {"status": "error", "error": "provider returned no images"}
        first = images[0]
        data = getattr(first, "data", None)
        if not data:
            url = getattr(first, "url", None)
            if url:
                return {
                    "status": "success",
                    "url": url,
                    "written": False,
                    "provider": pname,
                    "note": "provider returned a URL, not inline bytes; nothing written",
                }
            return {"status": "error", "error": "provider image had no data or url"}

        try:
            payload = base64.b64decode(data)
        except (ValueError, TypeError):
            return {"status": "error", "error": "provider returned invalid inline image data"}
        if not payload:
            return {"status": "error", "error": "provider returned empty inline image data"}
        return await self._save_generated_media(
            out_path, payload, label="Generated image", media_type=image_output_type(payload) or "application/octet-stream",
            details={"provider": pname, "model": getattr(result, "model", None)},
        )

    @tool(
        description=(
            "Synthesize speech audio from text using the active provider's "
            "text-to-speech API and WRITE it to out_path. Approval-gated. "
            "Reports 'unsupported' cleanly when the provider cannot generate speech."
        ),
        requires_approval=True,
        risk_level="medium",
        permissions=["write_fs"],
        tags=["media", "generation", "speech"],
    )
    async def generate_speech(self, text: str, out_path: str) -> dict[str, Any]:
        """Synthesize speech and write it to ``out_path`` (approval-gated)."""
        provider, _ = self._active_route()
        if provider is None:
            return self._missing_provider()
        pname = self._provider_name(provider)
        if not _provider_implements(provider, "generate_speech"):
            return {
                "status": "unsupported",
                "reason": f"speech generation not supported by '{pname}'",
            }

        try:
            result = await provider.generate_speech(text)
        except NotImplementedError:
            return {
                "status": "unsupported",
                "reason": f"speech generation not supported by '{pname}'",
            }
        except Exception as exc:
            return {"status": "error", "error": f"speech generation failed: {exc}"}

        record_media_provider_call("generate_speech", pname, result)
        audio = getattr(result, "audio_data", None)
        if not audio:
            return {"status": "error", "error": "provider returned no audio"}
        if not isinstance(audio, (bytes, bytearray, memoryview)):
            return {"status": "error", "error": "provider returned invalid audio bytes"}
        audio = bytes(audio)
        output_format = getattr(result, "format", None)
        return await self._save_generated_media(
            out_path, audio, label="Generated speech", media_type=speech_output_type(audio, output_format),
            details={"provider": pname, "format": output_format},
        )


__all__ = [
    "MediaPlugin",
    "guess_image_media_type",
    "load_inline_image",
]
