"""The kiosk's talk button: a recording goes to the speech-to-text endpoint and comes back as the visitor's words."""

from __future__ import annotations

import io
import socket
import threading
import time
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from tatbot_mcp.ui.app import create_ui_app
from tatbot_mcp.ui.session import KioskSession
from tatbot_mcp.ui.voice import (
    MAX_AUDIO_BYTES,
    MAX_SPEECH_CHARS,
    Synthesizer,
    Transcriber,
    prepare_speech_text,
)

UNREACHABLE = "http://127.0.0.1:9"  # the discard port: nothing answers there


def _wav(seconds: float = 0.5) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16_000)
        out.writeframes(b"\x00\x00" * int(16_000 * seconds))
    return buf.getvalue()


@contextmanager
def _speech_server(text: str, requests: list[dict[str, Any]]) -> Iterator[str]:
    """An OpenAI-style transcription endpoint that answers ``text`` and records what it was sent."""

    async def transcriptions(request: Request) -> JSONResponse:
        form = await request.form()
        upload = form["file"]
        assert not isinstance(upload, str)
        fields = {key: value for key, value in form.items() if key != "file"}
        requests.append({"path": request.url.path, "fields": fields, "audio": await upload.read()})
        return JSONResponse({"text": text})

    app = Starlette(routes=[Route("/v1/audio/transcriptions", transcriptions, methods=["POST"])])
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@contextmanager
def _synthesis_server(audio: bytes, requests: list[dict[str, Any]], status: int = 200) -> Iterator[str]:
    """An OpenAI-style synthesis endpoint that records requests without writing their text to disk."""

    async def speech(request: Request) -> Response:
        requests.append({"path": request.url.path, "body": await request.json()})
        return Response(audio, status_code=status, media_type="audio/wav")

    app = Starlette(routes=[Route("/v1/audio/speech", speech, methods=["POST"])])
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10.0
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def _kiosk(transcriber: Transcriber | None, synthesizer: Synthesizer | None = None) -> httpx.AsyncClient:
    app = create_ui_app(
        KioskSession(mcp_url=f"{UNREACHABLE}/mcp", model="mock"), transcriber=transcriber, synthesizer=synthesizer
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://kiosk.local")


async def test_the_talk_button_gets_the_spoken_words_and_nothing_else():
    requests: list[dict[str, Any]] = []
    recording = _wav()
    with _speech_server(" [BLANK_AUDIO] Draw a fox (laughs) with a crown. ", requests) as stt_url:
        async with _kiosk(Transcriber(base_url=stt_url)) as kiosk:
            resp = await kiosk.post("/api/transcribe", content=recording, headers={"Content-Type": "audio/wav"})
            assert resp.status_code == 200
            assert resp.json() == {"text": "Draw a fox with a crown.", "stop": False}

    [sent] = requests
    assert sent["path"] == "/v1/audio/transcriptions" and sent["audio"] == recording
    assert sent["fields"]["model"] == "whisper-large-v3-turbo"
    assert sent["fields"]["response_format"] == "json" and sent["fields"]["temperature"] == "0"
    assert "Tatbot" in sent["fields"]["prompt"]  # spelled the way the kiosk spells it


@pytest.mark.parametrize("words", ["Stop!", "Ow, that hurts."])
async def test_spoken_words_that_mean_stop_are_marked_so_the_page_sends_them_at_once(words):
    with _speech_server(words, []) as stt_url:
        async with _kiosk(Transcriber(base_url=stt_url)) as kiosk:
            resp = await kiosk.post("/api/transcribe", content=_wav(), headers={"Content-Type": "audio/wav"})
    assert resp.json() == {"text": words, "stop": True}


async def test_the_kiosk_takes_only_a_recording_and_says_when_voice_is_off_or_down():
    async with _kiosk(None) as kiosk:
        off = await kiosk.post("/api/transcribe", content=_wav())
        assert off.status_code == 404 and "--stt-url" in off.json()["error"]
        assert (await kiosk.get("/api/state")).json()["voice"] is False

    async with _kiosk(Transcriber(base_url=f"{UNREACHABLE}/v1")) as kiosk:
        state = await kiosk.get("/api/state")
        assert state.status_code == 503 and state.json()["voice"] is True  # the button shows with the robot offline
        assert (await kiosk.post("/api/transcribe", content=b"not a recording")).status_code == 400
        assert (await kiosk.post("/api/transcribe", content=b"RIFF" + bytes(MAX_AUDIO_BYTES))).status_code == 413
        down = await kiosk.post("/api/transcribe", content=_wav())
        assert down.status_code == 502 and "did not answer" in down.json()["error"]


def test_prepare_speech_text_removes_markup_and_bounds_the_answer():
    markdown = """# A **bold** answer
Draw `a fox`, not [this link](https://example.com/private).
```python
print('do not read this')
```
Visit https://example.com/source or www.example.com for details.
1. __Ready__ when you are ~~now~~.
"""
    cleaned = prepare_speech_text(markdown)
    assert cleaned == "A bold answer. Draw a fox, not this link."
    assert prepare_speech_text(f"{markdown}Are you __ready__ ~~now~~?") == "A bold answer. Are you ready now?"
    assert len(prepare_speech_text("word " * 500)) <= MAX_SPEECH_CHARS
    assert prepare_speech_text("```hidden``` ** __ https://example.com") == ""


@pytest.mark.parametrize(("reply", "said"), [
    ("Can you release the emergency stop?\n\nThe control box reports it. Twist the button out.",
     "Can you release the emergency stop?"),
    ("The arm is latched because it hit something. Nothing is broken. Shall I explain?",
     "The arm is latched because it hit something. Shall I explain?"),
    ("It takes approx. 2.5 min, e.g. for a sun. Stay clear. Keep still. It lands by itself.",
     "It takes approx. 2.5 min, e.g. for a sun. Stay clear."),
    ("The calibration can't start yet because the emergency stop is pressed \u2014 can you twist the red button out?",
     "Can you twist the red button out?"),
    ("Which calibration would you like \u2014 the pen or the whole rig?",
     "Which calibration would you like \u2014 the pen or the whole rig?"),
    ("I can draw these:\n- a sun\n- a moon", "I can draw these."),
    ("Because " + "very " * 60 + "long. Which calibration would you like?", "Which calibration would you like?"),
], ids=["question-first", "result-then-question", "two-sentences", "long-reason", "choice", "list", "long-opening"])
def test_the_voice_says_the_gist_and_leaves_the_rest_to_the_screen(reply: str, said: str):
    assert prepare_speech_text(reply) == said


async def test_spoken_answers_are_cleaned_and_returned_as_uncached_wav():
    requests: list[dict[str, Any]] = []
    with _synthesis_server(_wav(), requests) as tts_url:
        async with _kiosk(None, Synthesizer(base_url=tts_url)) as kiosk:
            resp = await kiosk.post("/api/voice/speak", json={"text": "**Hello** from `Tatbot`."})
            assert resp.status_code == 200
            assert resp.content == _wav()
            assert resp.headers["Content-Type"] == "audio/wav"
            assert resp.headers["Cache-Control"] == "no-store"
            assert (await kiosk.get("/api/health")).json() == {"ok": True, "voice": False, "tts": True}
            state = await kiosk.get("/api/state")
            assert state.status_code == 503 and state.json()["tts"] is True

    [sent] = requests
    assert sent["path"] == "/v1/audio/speech"
    assert sent["body"] == {
        "model": "darian-clear", "voice": "clear", "input": "Hello from Tatbot.", "response_format": "wav",
    }


async def test_spoken_answers_report_disabled_empty_malformed_and_upstream_errors():
    async with _kiosk(None) as kiosk:
        off = await kiosk.post("/api/voice/speak", json={"text": "Hello"})
        assert off.status_code == 404 and "--tts-url" in off.json()["error"]
        assert (await kiosk.get("/api/health")).json()["tts"] is False
        assert (await kiosk.get("/api/state")).json()["tts"] is False

    async with _kiosk(None, Synthesizer(base_url=f"{UNREACHABLE}/v1")) as kiosk:
        for content in (b"not json", b"[]", b'{"text": 3}'):
            assert (await kiosk.post("/api/voice/speak", content=content)).status_code == 400
        empty = await kiosk.post("/api/voice/speak", json={"text": "```pass``` https://example.com"})
        assert empty.status_code == 400
        down = await kiosk.post("/api/voice/speak", json={"text": "Hello"})
        assert down.status_code == 502 and "did not answer" in down.json()["error"]

    for audio, status, detail in ((b"not audio", 200, "invalid WAV"), (b"failed", 500, "answered 500")):
        with _synthesis_server(audio, [], status=status) as tts_url:
            async with _kiosk(None, Synthesizer(base_url=tts_url)) as kiosk:
                failed = await kiosk.post("/api/voice/speak", json={"text": "Hello"})
                assert failed.status_code == 502 and detail in failed.json()["error"]
