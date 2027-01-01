"""Speech input and output for the kiosk.

While a visitor holds the button, the page records what they say. When they let go it posts the recording
here as a 16 kHz mono WAV. The kiosk passes it to an OpenAI-compatible transcription endpoint (on the
station, whisper.cpp's server on the same machine) and returns the words. The page puts them in the input
box, where the visitor reads them and taps send: a misheard sentence never reaches the agent on its own.
Audio and words live only for the request. Nothing is stored or logged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

# About a minute of 16 kHz 16-bit audio; the page stops recording at 15 s.
MAX_AUDIO_BYTES = 2 * 1024 * 1024
# Read by the recognizer as the conversation so far, so it spells the robot's name the way the kiosk does.
# Whisper spells the words it is shown: without them, "enroll the fiducial constellation" came out "financial".
DEFAULT_PROMPT = ("A visitor talks to Tatbot, the tattoo robot, about a design to draw on their forearm, leg or "
                  "scalp, or an ultrasound scan of the right side of their neck: the fiducial stickers and their constellation, enroll and measure, the depth hold.")
# Whisper writes sounds that are not speech in brackets: [BLANK_AUDIO], (music), [laughs].
_NON_SPEECH = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_CODE_BLOCK = re.compile(r"```[^\n]*\n?.*?```", re.DOTALL)
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MARKDOWN_LINK = re.compile(r"\[([^]]+)]\([^)]*\)")
_DESIGN_NAME = re.compile(r"\b\d{8}-\d{6}-([a-z0-9]+(?:-[a-z0-9]+)*)")   # said as its words, as the page shows it
MAX_SPEECH_CHARS = 200   # one sentence, some 12 s aloud
MAX_PAIR_CHARS = 140     # a second sentence is said only when both are short
LONG_QUESTION_CHARS = 90
_ASK = re.compile(r"(?:can|could|would|will|shall|should|do|does|did|is|are|have|has|may|which|what)\b", re.IGNORECASE)
# Where one sentence ends and the next begins: not inside "2.5", nor after "e.g." or "approx.".
_SENTENCE_END = re.compile(r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bapprox\.)(?<=[.!?])[\"')\u201d]*\s+")


def is_wav(audio: bytes) -> bool:
    """Whether ``audio`` starts like a RIFF WAVE file with at least a header."""
    return len(audio) > 44 and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE"


def clean_transcript(text: str) -> str:
    """The spoken words alone, on one line."""
    return " ".join(_NON_SPEECH.sub(" ", text).split())


def prepare_speech_text(text: str) -> str:
    """What the voice says of a reply the screen shows in full: its first sentence and its last question, or when it
    asks nothing its first two sentences. A reply that opens with its question is that question alone, and a list is
    read on the screen."""
    sentences = _sentences(text)
    if not sentences:
        return ""
    (first, _), rest = sentences[0], sentences[1:]
    if first.endswith("?"):
        return _clip(_asked(first))
    second = rest[0][0] if rest and not rest[0][1] else ""
    then = next((sentence for sentence, _ in reversed(rest) if sentence.endswith("?")), second)
    both = f"{first} {then}".strip()
    if len(both) <= MAX_PAIR_CHARS:
        return both
    return _clip(_asked(then) if then.endswith("?") else first)   # what is asked of the person outranks what happened


def _asked(question: str) -> str:
    """The question alone, of a long sentence that gives its reason first: "It cannot ... \u2014 can you press LAND?"."""
    asked = re.split(r"\s[\u2014\u2013-]\s", question)[-1]
    if len(question) <= LONG_QUESTION_CHARS or not _ASK.match(asked):
        return question
    return asked[:1].upper() + asked[1:]


def _sentences(text: str) -> list[tuple[str, bool]]:
    """The reply's sentences without its markup, each with whether it stands in a list. A line's end ends one too."""
    text = _CODE_BLOCK.sub(" ", text)
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = _DESIGN_NAME.sub(lambda name: name[1].replace("-", " "), text)
    text = _URL.sub(" ", text)
    found = []
    for raw in text.splitlines():
        line = re.sub(r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)", "", raw)
        item = line != raw and not raw.lstrip().startswith("#")
        line = " ".join(re.sub(r"(\*\*|__|~~|\*|`)", "", line).replace("_", " ").split())
        if re.search(r"\w", line):
            line = line if line[-1] in ".!?" else line.rstrip(":;, ") + "."
            found += [(part, item) for part in _SENTENCE_END.split(line) if part]
    return found


def _clip(text: str) -> str:
    if len(text) <= MAX_SPEECH_CHARS:
        return text
    shortened = text[:MAX_SPEECH_CHARS]
    if " " in shortened:
        shortened = shortened.rsplit(" ", 1)[0]
    return shortened[:MAX_SPEECH_CHARS - 1].rstrip(" .") + "."


@dataclass(frozen=True)
class Transcriber:
    """An OpenAI-compatible speech-to-text endpoint: ``POST {base_url}/audio/transcriptions``."""

    base_url: str
    model: str = "whisper-large-v3-turbo"
    prompt: str = DEFAULT_PROMPT
    timeout_s: float = 30.0

    async def transcribe(self, wav: bytes) -> str:
        """The words spoken in ``wav``; an empty string when it holds no speech."""
        url = f"{self.base_url.rstrip('/')}/audio/transcriptions"
        form = {"model": self.model, "response_format": "json", "temperature": "0", "prompt": self.prompt}
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(url, data=form, files={"file": ("speech.wav", wav, "audio/wav")})
        except httpx.HTTPError as exc:
            raise RuntimeError(f"the speech-to-text server did not answer ({type(exc).__name__})") from exc
        if resp.is_error:
            raise RuntimeError(f"the speech-to-text server answered {resp.status_code}: {resp.text[:200]}")
        try:
            text = resp.json().get("text")
        except (ValueError, AttributeError) as exc:
            raise RuntimeError(f"the speech-to-text server sent no JSON text: {resp.text[:200]}") from exc
        return clean_transcript(str(text or ""))


@dataclass(frozen=True)
class Synthesizer:
    """An OpenAI-compatible text-to-speech endpoint: ``POST {base_url}/audio/speech``."""

    base_url: str
    model: str = "kokoro"
    voice: str = "am_onyx"
    timeout_s: float = 30.0

    async def synthesize(self, text: str) -> bytes:
        """The reply as a WAV file, held only in this request's memory."""
        url = f"{self.base_url.rstrip('/')}/audio/speech"
        payload = {
            "model": self.model,
            "voice": self.voice,
            "input": text,
            "response_format": "wav",
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"the text-to-speech server did not answer ({type(exc).__name__})") from exc
        if resp.is_error:
            raise RuntimeError(f"the text-to-speech server answered {resp.status_code}")
        if not is_wav(resp.content):
            raise RuntimeError("the text-to-speech server sent invalid WAV audio")
        return resp.content
