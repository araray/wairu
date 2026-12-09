# tests/unit/test_media_plugin.py
"""
Unit tests for MediaPlugin (F12 multimodal).

Vision, OCR, transcription, and media generation are exercised against
lightweight llmcore/provider doubles — no real model calls, no real media
files beyond tiny byte fixtures written to ``tmp_path``.
"""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from wairu.plugins.builtin.media import (
    MediaPlugin,
    guess_image_media_type,
    load_inline_image,
)

# A minimal (invalid but non-empty) PNG-ish byte payload.
_TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------


def _card(vision: bool) -> Any:
    return SimpleNamespace(capabilities=SimpleNamespace(vision=vision))


class FakeProvider:
    """Plain provider double; media methods are attached per-test.

    ``_provider_implements`` compares the class attribute against
    ``BaseProvider``'s, so simply *defining* a method here marks the
    capability as supported, and omitting it marks it unsupported.
    """

    default_model = "fake-model"

    def get_name(self) -> str:
        return "fakeprov"


class FakeLLMCore:
    """LLMCore double exposing the surfaces MediaPlugin reaches for."""

    def __init__(self, provider: Any, card: Any = None, chat_error: Exception | None = None):
        self._provider = provider
        self._card = card
        self._chat_error = chat_error
        self.chat_calls: list[dict[str, Any]] = []

    def get_provider(self, name: Any = None) -> Any:
        return self._provider

    def get_model_card(self, provider_name: str, model_id: str) -> Any:
        return self._card

    async def chat(
        self,
        message: str = "",
        session_id: str = "",
        enable_rag: bool = False,
        save_session: bool = True,
        extra_messages: Any = None,
        **kwargs: Any,
    ) -> str:
        self.chat_calls.append(
            {
                "message": message,
                "session_id": session_id,
                "save_session": save_session,
                "extra_messages": extra_messages,
            }
        )
        if self._chat_error is not None:
            raise self._chat_error
        return "a cat sitting on a mat"


async def _make_plugin(llmcore: Any = None, config: dict[str, Any] | None = None) -> MediaPlugin:
    plugin = MediaPlugin(config)
    await plugin.initialize()
    if llmcore is not None:
        plugin.set_llmcore(llmcore)
    return plugin


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def test_guess_image_media_type():
    assert guess_image_media_type("x.png") == "image/png"
    assert guess_image_media_type("x.jpg") == "image/jpeg"
    assert guess_image_media_type("x.unknownext") == "image/png"


def test_load_inline_image_roundtrip(tmp_path):
    f = tmp_path / "pic.png"
    f.write_bytes(_TINY_PNG)
    out = load_inline_image(f)
    assert out["media_type"] == "image/png"
    assert base64.b64decode(out["data"]) == _TINY_PNG


def test_load_inline_image_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_inline_image(tmp_path / "nope.png")


def test_load_inline_image_too_big(tmp_path):
    f = tmp_path / "big.png"
    f.write_bytes(_TINY_PNG)
    with pytest.raises(ValueError):
        load_inline_image(f, max_bytes=1)


# ---------------------------------------------------------------------------
# Advertisement / gating
# ---------------------------------------------------------------------------


class TestAdvertisement:
    async def test_enabled_advertises_all_tools(self):
        plugin = await _make_plugin()
        names = {t.name for t in plugin.get_tools()}
        assert names == {
            "read_image",
            "describe_image",
            "ocr",
            "transcribe",
            "generate_image",
            "generate_speech",
        }

    async def test_disabled_advertises_nothing(self):
        plugin = await _make_plugin(config={"enabled": False})
        assert plugin.get_tools() == []

    async def test_generation_tools_are_approval_gated(self):
        plugin = await _make_plugin()
        gen = {t.name: t for t in plugin.get_tools() if t.name.startswith("generate_")}
        for tool in gen.values():
            assert tool.requires_approval is True
            assert tool.risk_level == "medium"

    async def test_readonly_tools_are_low_risk_no_approval(self):
        plugin = await _make_plugin()
        for name in ("read_image", "describe_image", "ocr", "transcribe"):
            tool = next(t for t in plugin.get_tools() if t.name == name)
            assert tool.requires_approval is False
            assert tool.risk_level == "low"


# ---------------------------------------------------------------------------
# Vision (describe_image / read_image)
# ---------------------------------------------------------------------------


class TestVision:
    async def test_describe_image_flows_inline_images_to_chat(self, tmp_path):
        f = tmp_path / "pic.png"
        f.write_bytes(_TINY_PNG)
        llm = FakeLLMCore(FakeProvider(), card=_card(vision=True))
        plugin = await _make_plugin(llm)

        result = await plugin.describe_image(str(f), prompt="what is this?")

        assert result["status"] == "success"
        assert result["description"] == "a cat sitting on a mat"
        assert len(llm.chat_calls) == 1
        call = llm.chat_calls[0]
        assert call["message"] == "what is this?"
        assert call["save_session"] is False
        # The image rides an extra USER message via the inline_images convention.
        extra = call["extra_messages"]
        assert extra is not None and len(extra) == 1
        images = extra[0].metadata["inline_images"]
        assert images[0]["media_type"] == "image/png"
        assert base64.b64decode(images[0]["data"]) == _TINY_PNG

    async def test_read_image_uses_default_prompt(self, tmp_path):
        f = tmp_path / "pic.png"
        f.write_bytes(_TINY_PNG)
        llm = FakeLLMCore(FakeProvider(), card=_card(vision=True))
        plugin = await _make_plugin(llm)

        result = await plugin.read_image(str(f))

        assert result["status"] == "success"
        assert "describe this image" in llm.chat_calls[0]["message"].lower()

    async def test_describe_image_unsupported_when_not_vision(self, tmp_path):
        f = tmp_path / "pic.png"
        f.write_bytes(_TINY_PNG)
        llm = FakeLLMCore(FakeProvider(), card=_card(vision=False))
        plugin = await _make_plugin(llm)

        result = await plugin.describe_image(str(f))

        assert result["status"] == "unsupported"
        assert "vision" in result["reason"]
        # A non-vision model must NOT be sent the image.
        assert llm.chat_calls == []

    async def test_describe_image_unknown_card_attempts_best_effort(self, tmp_path):
        f = tmp_path / "pic.png"
        f.write_bytes(_TINY_PNG)
        llm = FakeLLMCore(FakeProvider(), card=None)
        plugin = await _make_plugin(llm)

        result = await plugin.describe_image(str(f))

        assert result["status"] == "success"
        assert len(llm.chat_calls) == 1

    async def test_describe_image_no_llmcore(self, tmp_path):
        f = tmp_path / "pic.png"
        f.write_bytes(_TINY_PNG)
        plugin = await _make_plugin()  # no set_llmcore
        result = await plugin.describe_image(str(f))
        assert result["status"] == "error"

    async def test_describe_image_missing_file(self, tmp_path):
        llm = FakeLLMCore(FakeProvider(), card=_card(vision=True))
        plugin = await _make_plugin(llm)
        result = await plugin.describe_image(str(tmp_path / "nope.png"))
        assert result["status"] == "error"
        assert llm.chat_calls == []

    async def test_describe_image_extra_messages_unsupported(self, tmp_path):
        f = tmp_path / "pic.png"
        f.write_bytes(_TINY_PNG)
        llm = FakeLLMCore(
            FakeProvider(),
            card=_card(vision=True),
            chat_error=TypeError("unexpected keyword argument 'extra_messages'"),
        )
        plugin = await _make_plugin(llm)
        result = await plugin.describe_image(str(f))
        assert result["status"] == "unsupported"


# ---------------------------------------------------------------------------
# OCR / transcription
# ---------------------------------------------------------------------------


class TestOcrTranscribe:
    async def test_ocr_unsupported_without_provider_method(self, tmp_path):
        f = tmp_path / "doc.png"
        f.write_bytes(_TINY_PNG)
        llm = FakeLLMCore(FakeProvider())  # provider has no .ocr
        plugin = await _make_plugin(llm)
        result = await plugin.ocr(str(f))
        assert result["status"] == "unsupported"
        assert "fakeprov" in result["reason"]

    async def test_ocr_supported_returns_text(self, tmp_path):
        f = tmp_path / "doc.png"
        f.write_bytes(_TINY_PNG)

        captured: dict[str, Any] = {}

        class OcrProvider(FakeProvider):
            async def ocr(self, document: Any, **kwargs: Any) -> Any:
                captured["document"] = document
                return SimpleNamespace(pages=[{"markdown": "hello"}, {"markdown": "world"}])

        llm = FakeLLMCore(OcrProvider())
        plugin = await _make_plugin(llm)
        result = await plugin.ocr(str(f))
        assert result["status"] == "success"
        assert result["text"] == "hello\n\nworld"
        assert result["pages"] == 2
        assert captured["document"] == _TINY_PNG

    async def test_ocr_missing_file(self, tmp_path):
        class OcrProvider(FakeProvider):
            async def ocr(self, document: Any, **kwargs: Any) -> Any:  # pragma: no cover
                raise AssertionError("should not be called")

        llm = FakeLLMCore(OcrProvider())
        plugin = await _make_plugin(llm)
        result = await plugin.ocr(str(tmp_path / "nope.png"))
        assert result["status"] == "error"

    async def test_transcribe_unsupported_without_provider_method(self, tmp_path):
        f = tmp_path / "a.wav"
        f.write_bytes(b"RIFF....")
        llm = FakeLLMCore(FakeProvider())
        plugin = await _make_plugin(llm)
        result = await plugin.transcribe(str(f))
        assert result["status"] == "unsupported"
        assert "fakeprov" in result["reason"]

    async def test_transcribe_supported_returns_text(self, tmp_path):
        f = tmp_path / "a.wav"
        f.write_bytes(b"RIFF....")

        captured: dict[str, Any] = {}

        class SttProvider(FakeProvider):
            async def transcribe_audio(self, audio_data: Any, **kwargs: Any) -> Any:
                captured["audio"] = audio_data
                return SimpleNamespace(text="the transcript", language="en")

        llm = FakeLLMCore(SttProvider())
        plugin = await _make_plugin(llm)
        result = await plugin.transcribe(str(f))
        assert result["status"] == "success"
        assert result["text"] == "the transcript"
        assert result["language"] == "en"
        # A file *path* (str), not bytes, is handed to the provider.
        assert captured["audio"] == str(f)

    async def test_transcribe_uses_configured_speech_route_and_keeps_provider_segments(self, tmp_path):
        from llmcore.models_multimodal import TranscriptionResult, TranscriptionSegment, TranscriptionWord

        from wairu.sessions.tool_routes import ToolRoute, provider_tool_scope

        audio = tmp_path / "fixture.wav"
        audio.write_bytes(b"RIFF....")
        calls, observations = [], []

        class SpeechProvider(FakeProvider):
            async def transcribe_audio(self, path, *, model):
                calls.append((path, model))
                return TranscriptionResult(
                    text="Bay 62", model=model, duration_seconds=2, segments=[TranscriptionSegment(
                        text="Bay 62", start=0, end=2, speaker="speaker-1", words=[TranscriptionWord(
                            word="62", start=1, end=2, probability=0.7,
                        )],
                    )], metadata={"private": "provider data"},
                )

        class Client(FakeLLMCore):
            def get_available_providers(self):
                return ["text", "speech"]

            def get_provider(self, name=None):
                return self._provider if name == "speech" else FakeProvider()

        llm = Client(SpeechProvider())
        plugin = await _make_plugin(llm, {"transcription_route": "speech:owner/whisper"})
        text_route = ToolRoute("text", "chat")
        with provider_tool_scope(text_route, observe_usage=lambda name, usage: observations.append((name, usage))):
            result = await plugin.transcribe(str(audio))
        assert result["status"] == "success" and result["configured_instance"] == "speech"
        assert result["model"] == "owner/whisper" and result["duration_seconds"] == 2
        assert result["segments"][0]["speaker"] == "speaker-1"
        assert result["segments"][0]["words"][0]["probability"] == 0.7
        assert "metadata" not in result
        [(name, usage)] = observations
        assert name == "transcribe" and (usage.configured_instance, usage.model) == ("speech", "owner/whisper")

        with provider_tool_scope(text_route, guarded=True):
            denied = await plugin.transcribe(str(audio))
        assert denied["status"] == "error" and "admission" in denied["error"]
        invalid = await _make_plugin(llm, {"transcription_route": "speech"})
        assert (await invalid.transcribe(str(audio)))["status"] == "error"
        unavailable = await _make_plugin(llm, {"transcription_route": "missing:owner/whisper"})
        assert (await unavailable.transcribe(str(audio)))["status"] == "error"
        assert calls == [(str(audio), "owner/whisper")]

    async def test_dictation_uploads_only_a_private_audio_snapshot(self, tmp_path):
        recording = tmp_path / "spoken note.wav"
        payload = b"RIFF\x10\x00\x00\x00WAVEdata"
        recording.write_bytes(payload)
        sent = []

        class SpeechProvider(FakeProvider):
            async def transcribe_audio(self, path, *, model):
                recording.write_bytes(b"changed after snapshot")
                local = Path(path)
                assert local.name == "recording.wav" and local.read_bytes() == payload
                assert model == "mini"
                sent.append(local)
                return SimpleNamespace(text="Review the build.")

        class Client(FakeLLMCore):
            def get_available_providers(self):
                return ["speech"]

        llm = Client(SpeechProvider())
        unconfigured = await _make_plugin(llm)
        with pytest.raises(ValueError, match="transcription_route"):
            await unconfigured.transcribe_draft(recording)
        limited = await _make_plugin(llm, {"transcription_route": "speech:mini", "max_bytes": 12})
        with pytest.raises(ValueError, match="media limit"):
            await limited.transcribe_draft(recording)
        plugin = await _make_plugin(llm, {"transcription_route": "speech:mini"})
        assert await plugin.transcribe_draft(recording) == "Review the build."
        [snapshot] = sent
        assert not snapshot.parent.exists()
        with pytest.raises(ValueError, match="recording"):
            await plugin.transcribe_draft(recording)
        assert len(sent) == 1

    async def test_dictation_usage_keeps_native_counts_and_unconfirmed_calls(self, monkeypatch, tmp_path):
        import asyncio

        from llmcore.media import MediaUsage

        from wairu.repl.usage_stats import usage_rows
        from wairu.sessions import speech_usage
        from wairu.sessions.journal import JournalWriter, SessionJournal

        recording = tmp_path / "personal recording.wav"
        recording.write_bytes(b"RIFF\x10\x00\x00\x00WAVEdata")
        journal = SessionJournal(tmp_path / "journal")
        monkeypatch.setattr(speech_usage, "default_journal", lambda: journal)
        monkeypatch.chdir(tmp_path)
        parent = "test-dictation"
        scopes = (str(tmp_path.resolve()), parent, speech_usage.DICTATION_USAGE)

        reports = iter((
            MediaUsage("fakeprov", "mini", basis="tokens", input_tokens=58, output_tokens=17,
                       input_audio_tokens=58, input_text_tokens=0, raw={"raw": "PRIVATE"}),
            MediaUsage("fakeprov", "mini", basis="per_second", seconds=1.5),
            None,
        ))

        class SpeechProvider(FakeProvider):
            async def transcribe_audio(self, path, *, model):
                usage = next(reports, False)
                if usage is False:
                    raise asyncio.CancelledError
                return SimpleNamespace(text="PRIVATE", model=model, duration_seconds=0.5, usage=usage)

        class Client(FakeLLMCore):
            def get_available_providers(self):
                return ["speech"]

        plugin = await _make_plugin(Client(SpeechProvider()), {"transcription_route": "speech:mini"})
        for _ in range(3):
            assert await plugin.transcribe_draft(recording, usage=JournalWriter(journal, *scopes)) == "PRIVATE"
        with pytest.raises(asyncio.CancelledError):
            await plugin.transcribe_draft(recording, usage=JournalWriter(journal, *scopes))
        with pytest.raises((ValueError, FileNotFoundError)):
            await plugin.transcribe_draft(tmp_path / "missing.wav", usage=JournalWriter(journal, *scopes))

        reopened = SessionJournal(tmp_path / "journal")
        monkeypatch.setattr(speech_usage, "default_journal", lambda: reopened)
        monkeypatch.setattr("wairu.sessions.journal.default_journal", lambda: reopened)
        report = dict(await usage_rows(SimpleNamespace(get_session_info=lambda: {"session_id": parent}), "recorded"))
        assert report["Dictation speech"] == "speech:mini · 3/4 completed · 2/4 with provider usage"
        assert report["Dictation audio input"] == "58 tokens · 1/4 reports"
        assert report["Dictation text input"] == "0 tokens · 1/4 reports"
        assert report["Dictation output"] == "17 tokens · 1/4 reports"
        assert report["Dictation billed audio"] == "1.5 s · 1/4 reports"
        assert "Dictation total" not in report
        assert not speech_usage.dictation_usage_rows(scopes[0], "another-conversation")
        assert not speech_usage.dictation_usage_rows("/another-workspace", parent)
        streams = reopened.streams(scopes[0], scopes[2])
        assert sorted(stream["tail"] for stream in streams) == [1, 2, 2, 2]
        stored = str([reopened.events(scopes[0], scopes[2], stream["id"]) for stream in streams])
        assert "PRIVATE" not in stored and recording.name not in stored


# ---------------------------------------------------------------------------
# Generation (write, approval-gated)
# ---------------------------------------------------------------------------


class TestGeneration:
    async def test_guarded_media_generation_stops_before_approval(self):
        from unittest.mock import AsyncMock

        from wairu.sessions.tool_dispatch import ToolDispatcher
        from wairu.sessions.tool_routes import ToolRoute, provider_tool_scope

        llmcore = FakeLLMCore(FakeProvider())
        plugin = await _make_plugin(llmcore)
        tool = next(tool for tool in plugin.get_tools() if tool.name == "generate_speech")
        approve = AsyncMock(return_value=True)
        dispatcher = ToolDispatcher(llmcore, "fixture", tools=[tool], approval_callback=approve)
        call = {"id": "fixture", "name": tool.name, "arguments": {"text": "hello", "out_path": "speech.wav"}}
        with provider_tool_scope(ToolRoute("operator", "chat-model"), guarded=True):
            [result] = await dispatcher._execute_tool_round(
                [call], [(tool, None)], advertised_names={tool.name}, tools_executed=[], pending_approvals=[],
            )

        approve.assert_not_awaited()
        assert result["error_code"] == "unavailable" and "budgeted turn" in result["error"]

    @pytest.mark.parametrize("guarded", [False, True])
    async def test_speech_with_unavailable_tool_route_does_not_call_a_default(self, tmp_path, monkeypatch, guarded):
        from wairu.sessions.tool_routes import ToolRoute, provider_tool_scope

        llmcore = FakeLLMCore(FakeProvider())

        def reject_lookup(_name):
            pytest.fail("This tool request must stop before provider lookup")

        monkeypatch.setattr(llmcore, "get_provider", reject_lookup)
        plugin = await _make_plugin(llmcore)
        output = tmp_path / "speech.wav"
        with provider_tool_scope(ToolRoute("operator", "chat-model") if guarded else None, guarded=guarded):
            result = await plugin.generate_speech("hello", str(output))

        assert result["status"] == "error"
        assert ("budgeted turn" if guarded else "could not be confirmed") in result["error"]
        assert not output.exists()

    async def test_generate_image_unsupported(self, tmp_path):
        llm = FakeLLMCore(FakeProvider())
        plugin = await _make_plugin(llm)
        result = await plugin.generate_image("a fox", str(tmp_path / "out.png"))
        assert result["status"] == "unsupported"

    async def test_generate_image_writes_file(self, tmp_path):
        payload = b"generated-image-bytes"

        class ImgProvider(FakeProvider):
            async def generate_image(self, prompt: str, **kwargs: Any) -> Any:
                b64 = base64.b64encode(payload).decode("ascii")
                return SimpleNamespace(
                    images=[SimpleNamespace(data=b64, url=None)],
                    model="img-model",
                )

        out = tmp_path / "sub" / "out.png"
        llm = FakeLLMCore(ImgProvider())
        plugin = await _make_plugin(llm)
        result = await plugin.generate_image("a fox", str(out))
        assert result["status"] == "success"
        assert result["written"] is True
        assert "artifact" not in result
        assert out.read_bytes() == payload

    async def test_generate_image_url_only_not_written(self, tmp_path):
        class ImgProvider(FakeProvider):
            async def generate_image(self, prompt: str, **kwargs: Any) -> Any:
                return SimpleNamespace(
                    images=[SimpleNamespace(data=None, url="https://x/y.png")],
                    model="img-model",
                )

        out = tmp_path / "out.png"
        llm = FakeLLMCore(ImgProvider())
        plugin = await _make_plugin(llm, config={"retain_artifacts": True})
        await plugin.on_session_start("main")
        result = await plugin.generate_image("a fox", str(out))
        assert result["status"] == "success"
        assert result["written"] is False
        assert result["url"] == "https://x/y.png"
        assert "artifact" not in result
        assert not out.exists()

    async def test_generate_speech_unsupported(self, tmp_path):
        llm = FakeLLMCore(FakeProvider())
        plugin = await _make_plugin(llm)
        result = await plugin.generate_speech("hello", str(tmp_path / "out.mp3"))
        assert result["status"] == "unsupported"

    async def test_generate_speech_writes_file(self, tmp_path):
        payload = b"fake-mp3-bytes"

        class TtsProvider(FakeProvider):
            async def generate_speech(self, text: str, **kwargs: Any) -> Any:
                return SimpleNamespace(audio_data=payload, format="mp3")

        out = tmp_path / "out.mp3"
        llm = FakeLLMCore(TtsProvider())
        plugin = await _make_plugin(llm)
        result = await plugin.generate_speech("hello world", str(out))
        assert result["status"] == "success"
        assert result["written"] is True
        assert out.read_bytes() == payload
        assert result["format"] == "mp3"

    async def test_failed_media_retention_reports_that_the_file_was_written(self, tmp_path, monkeypatch):
        from wairu.sessions import tool_artifacts

        class TtsProvider(FakeProvider):
            async def generate_speech(self, text: str, **kwargs: Any) -> Any:
                return SimpleNamespace(audio_data=b"ID3 fixture", format="mp3")

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setattr(tool_artifacts, "WORKSPACE_LIMIT", 1)
        plugin = await _make_plugin(FakeLLMCore(TtsProvider()), config={"retain_artifacts": True})
        await plugin.on_session_start("main")
        out = tmp_path / "speech.mp3"
        result = await plugin.generate_speech("hello", str(out))
        assert result["status"] == "success" and result["written"] is True
        assert result["artifact_state"] == "unavailable" and "artifact" not in result
        assert out.read_bytes() == b"ID3 fixture"
