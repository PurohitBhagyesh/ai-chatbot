"""Optional local Kokoro speech synthesis for English voice playback."""

import base64
from hashlib import file_digest
from importlib.util import find_spec
from io import BytesIO
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import streamlit as st

PREVIEW_TEXT = "Hey, I'm here. Take your time. What would you like to talk about?"
LOGGER = logging.getLogger(__name__)


ASSETS = {
    "kokoro-v1.0.onnx": (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx",
        "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a",
    ),
    "voices-v1.0.bin": (
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin",
        "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    ),
    "config.json": (
        "https://huggingface.co/hexgrad/Kokoro-82M/resolve/f3ff3571791e39611d31c381e3a41a3af07b4987/config.json",
        "5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f",
    ),
}


def voice_cache():
    return Path(os.environ.get("LOCAL_CHAT_VOICE_CACHE", Path(__file__).with_name(".voice-cache")))


def soft_neural_voice_available():
    return (
        find_spec("pykokoro") is not None
        and find_spec("onnxruntime") is not None
        and find_spec("espeakng_loader") is not None
        and all((voice_cache() / "files" / name).is_file() for name in ASSETS)
    )


@st.cache_resource
def neural_synthesizer():
    import espeakng_loader
    import onnxruntime
    from pykokoro import GenerationConfig, KokoroSynthesizer, SynthesisConfig, TokenizerConfig

    cache = voice_cache()
    files = cache / "files"
    os.environ.setdefault("LEXPHON_DATA_HOME", str(cache / "lexicons"))
    os.environ.setdefault("ESPEAKNG_RUNTIME_LIBRARY", espeakng_loader.get_library_path())
    os.environ.setdefault("ESPEAKNG_RUNTIME_DATA", espeakng_loader.get_data_path())
    onnxruntime.disable_telemetry_events()
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    config = SynthesisConfig(
        cache_dir=cache,
        voice="af_heart",
        model_source="github",
        model_variant="v1.0",
        model_quality="fp32",
        provider="cpu",
        session_options=options,
        generation=GenerationConfig(lang="en-us", speed=0.98),
        tokenizer_config=TokenizerConfig(use_spacy=False, lexicons=("gold",)),
        long_text_split="sentence",
        long_text_use_spacy=False,
        inference_cache_max_bytes=16 * 1024 * 1024,
        model_path=files / "kokoro-v1.0.onnx",
        voices_path=files / "voices-v1.0.bin",
        model_config_path=files / "config.json",
    )
    return KokoroSynthesizer(config), Lock()


def synthesize_soft_voice(text, language):
    if not text or language not in {"en-IN", "en-US"} or not soft_neural_voice_available():
        return None
    try:
        import soundfile

        synthesizer, lock = neural_synthesizer()
        with lock:
            wave = synthesizer.synthesize_text(text[:3000], language="en-us")
        wav_bytes = BytesIO()
        soundfile.write(wav_bytes, wave.audio, wave.sample_rate, format="WAV", subtype="PCM_16")
        return base64.b64encode(wav_bytes.getvalue()).decode("ascii")
    except Exception as error:
        # Local synthesis is optional. A missing asset or runtime falls back to browser playback.
        LOGGER.warning("Local voice synthesis failed (%s)", type(error).__name__)
        return None


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def install_voice_assets():
    import requests

    files = voice_cache() / "files"
    files.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in ASSETS.items():
        destination = files / name
        if destination.is_file() and digest(destination) == expected:
            continue
        print(f"Downloading {name}", flush=True)
        temporary = None
        try:
            with requests.get(url, stream=True, timeout=(8, 30)) as response:
                response.raise_for_status()
                with NamedTemporaryFile(dir=files, delete=False) as file:
                    temporary = Path(file.name)
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        file.write(chunk)
            if digest(temporary) != expected:
                raise RuntimeError(f"Checksum mismatch for {name}")
            temporary.replace(destination)
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    install_voice_assets()
    if not synthesize_soft_voice(PREVIEW_TEXT, "en-US"):
        raise SystemExit("Voice setup could not generate audio. Check the optional requirements.")
    print("Soft neural voice is ready.")
