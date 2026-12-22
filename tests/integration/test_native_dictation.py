"""Exercise Wairu's speech route through the installed Gemini SDK on loopback."""

import base64
import json
import os
import subprocess
import sys
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import pytest

from benchmarks import replacement
from wairu.sessions.journal import SessionJournal
from wairu.sessions.provider_tool_usage import tool_usage_observations
from wairu.sessions.speech_usage import dictation_usage_rows


@pytest.mark.parametrize("surface", ["classic-tool", "classic-draft", "next"])
def test_gemini_transcription_uses_the_named_speech_route(tmp_path, monkeypatch, surface):
    pytest.importorskip("google.genai")
    audio = tmp_path / "note.wav"
    with wave.open(str(audio), "wb") as recording:
        recording.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        recording.writeframes(b"\x00\x00" * 800)
    transcript = "Review the blue build marker."
    if surface == "classic-draft":
        transcript = f"! {transcript}"
    speech_calls, chat_calls = [], []
    release_speech = Event()
    speech_path = "/v1beta/models/gemini-3.5-transcribe:generateContent"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == speech_path:
                speech_calls.append((body, self.headers.get("x-goog-api-key")))
                if surface == "next" and not release_speech.wait(35):
                    self.send_error(503)
                    return
                mime = "application/json"
                reply = json.dumps({
                    "candidates": [{"content": {"role": "model", "parts": [
                        {"audioTranscription": {"text": transcript}},
                    ]}, "finishReason": "STOP"}],
                    "modelVersion": "gemini-3.5-transcribe",
                    "usageMetadata": {
                        "promptTokenCount": 18, "candidatesTokenCount": 7, "totalTokenCount": 25,
                        "promptTokensDetails": [{"modality": "AUDIO", "tokenCount": 18}],
                    },
                })
            elif self.path == "/v1/chat/completions":
                chat_calls.append(body)
                answer = (("speech", "transcribe", {"path": audio.name}) if len(chat_calls) == 1
                          else "The speech tool returned its transcript.")
                mime, reply = replacement.completion(body, answer)
            else:
                self.send_error(404)
                return
            data = reply.encode()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}"
            env, flags = replacement.configure("wairu", tmp_path, endpoint)
            env.update(GOOGLE_GEMINI_BASE_URL=endpoint, TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
                       TIKTOKEN_CACHE_DIR=str(Path(sys.prefix) / "share" / "tiktoken"), TMPDIR=str(tmp_path))
            if pythonpath := os.environ.get("PYTHONPATH"):
                env["PYTHONPATH"] = pythonpath
            profile = Path(flags[1])
            with profile.open("a") as output:
                output.write('\n[providers.speech]\ntype="gemini"\napi_key="fixture-speech-key"\n'
                             '[wairu.plugins.media]\ntranscription_route="speech:gemini-3.5-transcribe"\n')
            if surface == "classic-tool":
                command = [str(Path(sys.executable).with_name("wairu")), *flags[:2], "--engine", "lite",
                           "--record-turn", "--allowed-tools", "transcribe", "--output-format", "json",
                           "-p", "Transcribe note.wav and report the result."]
                run = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
                assert len(chat_calls) == 2, (run.stdout, run.stderr)
                feedback = next(msg for msg in chat_calls[1]["messages"] if msg["role"] == "tool")
                report = json.loads(feedback["content"])
                assert report["status"] == "success", report
                assert report["text"] == transcript and report["configured_instance"] == "speech"
                assert run.returncode == 0
                journal = SessionJournal(Path(env["XDG_DATA_HOME"]) / "wairu/journal")
                [turn] = journal.streams(str(tmp_path), "coding")
                results = [event["body"] for event in journal.events(str(tmp_path), "coding", turn["id"])
                           if event["kind"] == "tool.result"]
                [(tool, usage)] = tool_usage_observations(results)
                assert tool == "transcribe" and usage["configured_instance"] == "speech"
                assert (usage["prompt_tokens"], usage["completion_tokens"]) == (18, 7)
            else:
                next_ui = surface == "next"
                if next_ui:
                    pytest.importorskip("avui")
                monkeypatch.syspath_prepend(str(Path(replacement.__file__).parent))
                from replacement_interactive import Peer

                launcher = "wairu-next" if next_ui else "wairu"
                command = [str(Path(sys.executable).with_name(launcher)), *flags[:2], "run", "--session", "speech-owner"]
                with Peer(command, env, tmp_path, 50, tmp_path / "dictation.log", screen=next_ui,
                          dimensions=(24, 80)) as peer:
                    if next_ui:
                        peer.visible("Enter sends")
                        peer.send(b'\x1b[200~/dictate "note.wav"\nExisting draft.\x1b[201~\r')
                        peer.visible("Transcribing recording into the draft")
                        peer.send(b"\x1bv")
                        peer.visible("FAROL", "Transcribing recording into the draft")
                        release_speech.set()
                        peer.visible("Transcript added to draft", "Existing draft.", transcript)
                    else:
                        peer.terminal(b"wairu [speech-owner]>")
                        (tmp_path / "invalid.wav").write_text("This file is plain text.")
                        peer.send(b"/dictate invalid.wav\r")
                        error = b"Choose a WAV, MP3"
                        assert peer.terminal(error, b"in the owning AVUI terminal") == error
                        assert not speech_calls
                        peer.terminal(b"wairu [speech-owner]>")
                        peer.terminal(b"/dictate invalid.wav")
                        peer.send(b'\x15/dictate "note.wav"\r')
                        success = b"Transcript added to draft"
                        peer.terminal(success)
                        peer.terminal(b"wairu [speech-owner]>")
                        peer.terminal(b"Transcript")
                        peer.terminal(transcript.encode())
                    peer.kill()
                monkeypatch.setenv("XDG_DATA_HOME", env["XDG_DATA_HOME"])
                assert dict(dictation_usage_rows(str(tmp_path), "speech-owner")) == {
                    "Dictation speech": "speech:gemini-3.5-transcribe · 1/1 completed · 1/1 with provider usage",
                    "Dictation input": "18 tokens · 1/1 reports",
                    "Dictation audio input": "18 tokens · 1/1 reports",
                    "Dictation output": "7 tokens · 1/1 reports",
                    "Dictation total": "25 tokens · 1/1 reports",
                }
                assert chat_calls == []
        finally:
            release_speech.set()
            server.shutdown()
            thread.join()

    [(speech_request, key)] = speech_calls
    assert key == "fixture-speech-key"
    [inline] = [part["inlineData"] for item in speech_request["contents"] for part in item["parts"]
                if "inlineData" in part]
    assert inline.get("mimeType", inline.get("mime_type")) == "audio/wav"
    encoded = inline["data"]
    assert base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True) == audio.read_bytes()
