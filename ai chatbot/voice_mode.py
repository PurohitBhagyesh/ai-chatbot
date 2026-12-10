"""Bridge the voice console to the app's existing speech-to-text service."""

import base64
import binascii
from io import BytesIO
from pathlib import Path
import re
import wave

import speech_recognition as sr
import streamlit as st

ASSETS = Path(__file__).with_name("voice")
VOICE_LANGUAGES = {"en-IN", "en-US", "hi-IN"}
MAX_WAV_SECONDS = 18


@st.cache_resource
def voice_console():
    return st.components.v2.component(
        "local_chat_voice_console",
        html=(ASSETS / "console.html").read_text(encoding="utf-8"),
        css=(ASSETS / "console.css").read_text(encoding="utf-8"),
        js=(ASSETS / "console.js").read_text(encoding="utf-8"),
    )


def transcribe_voice_turn(turn):
    """Validate a bounded, mono PCM recording before passing it to the recognizer."""
    clip = turn.get("audio")
    language = turn.get("language")
    if not isinstance(clip, str) or len(clip) > 800_000 or language not in VOICE_LANGUAGES:
        raise ValueError("Invalid voice recording")
    try:
        wav_bytes = base64.b64decode(clip, validate=True)
        with wave.open(BytesIO(wav_bytes), "rb") as wav:
            if (
                wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != 16000
                or not 0 < wav.getnframes() <= 16000 * MAX_WAV_SECONDS
            ):
                raise ValueError("Unsupported recording format")
    except (binascii.Error, wave.Error, EOFError) as error:
        raise ValueError("Invalid voice recording") from error

    recognizer = sr.Recognizer()
    recognizer.operation_timeout = 10
    with sr.AudioFile(BytesIO(wav_bytes)) as source:
        audio = recognizer.record(source)
    transcript = recognizer.recognize_google(audio, language=language).strip()
    if not transcript:
        raise sr.UnknownValueError
    return transcript[:2000]


def spoken_text(reply):
    """Read the prose and link labels without reading code blocks or source URLs."""
    reply = re.sub(r"\n\s*\*\*Web sources\*\*.*", "", reply, flags=re.S)
    reply = re.sub(r"```.*?```", " Code is available in the chat. ", reply, flags=re.S)
    reply = re.sub(r"!?(?:\[([^\]]+)\])\([^)]*\)", r"\1", reply)
    reply = re.sub(r"\[\d+\]|https?://\S+", "", reply)
    return re.sub(r"\s+", " ", re.sub(r"[*`#_]", "", reply)).strip()[:3000]
