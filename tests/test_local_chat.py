"""Regression tests that run without an Ollama server or internet access."""

from io import BytesIO
from pathlib import Path
import base64
import json
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import uuid
import wave
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "ai chatbot"
sys.path.insert(0, str(APP))

from live_lookup import weather_request
from search_intent import load_examples, train_search_classifier
from voice_mode import transcribe_voice_turn


class LocalChatTests(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()

    def test_search_intent_on_held_out_prompts(self):
        train, _ = load_examples("train")
        test, labels = load_examples("test")
        self.assertEqual(len(train), 96)
        self.assertEqual(len(test), 20)
        self.assertTrue(set(train).isdisjoint(test))
        predicted = train_search_classifier().predict(test)
        self.assertGreaterEqual(sum(a == b for a, b in zip(predicted, labels)), 18)

    def test_weather_request_extraction(self):
        self.assertEqual(weather_request("What's the weather in Mumbai today?"), ("Mumbai", "today"))
        self.assertEqual(weather_request("Weather tomorrow in Mumbai"), ("Mumbai", "tomorrow"))
        self.assertIsNone(weather_request("Explain how weather forecasts work"))
        self.assertIsNone(weather_request("What's the average weather in Mumbai?"))

    def test_chat_live_weather_local_reply_export_and_clear(self):
        models = SimpleNamespace(models=[SimpleNamespace(model="llama3.2:1b")])
        chunk = SimpleNamespace(message=SimpleNamespace(content="Local reply"))
        weather = "Current weather in Mumbai: 29 °C. [Source](https://open-meteo.com/)"
        with TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"LOCAL_CHAT_DATA_FILE": str(Path(directory) / "history.json")}
        ), patch("ollama.Client.list", return_value=models), patch(
            "ollama.chat", side_effect=lambda **_: iter([chunk])
        ) as chat, patch("live_lookup.weather_answer", return_value=weather):
            app = AppTest.from_file(str(APP / "app.py"), default_timeout=15).run()
            app.chat_input[0].set_value("What's the weather in Mumbai today?").run()
            self.assertFalse(app.exception)
            self.assertTrue(any("29 °C" in item.value for item in app.markdown))
            chat.assert_not_called()

            app.toggle(key="auto_lookup").set_value(False).run()
            app.chat_input[0].set_value("What's the weather in Mumbai today?").run()
            self.assertFalse(app.exception)
            chat.assert_called_once()
            self.assertTrue(chat.call_args.kwargs["stream"])
            self.assertTrue(any(item.proto.label == "Export conversation" for item in app.get("download_button")))
            self.assertTrue((Path(directory) / "history.json").is_file())

            app.chat_input[0].set_value("/clear").run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.chat_message), 0)


    def test_voice_turn_transcribes_only_once_and_produces_a_spoken_reply(self):
        sample = BytesIO()
        with wave.open(sample, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(bytes(3200))
        turn = {
            "id": str(uuid.uuid4()),
            "language": "en-IN",
            "audio": base64.b64encode(sample.getvalue()).decode(),
        }
        with self.assertRaises(ValueError):
            transcribe_voice_turn({**turn, "audio": "not valid WAV data"})

        def component(*, data, **kwargs):
            return SimpleNamespace(turn={**turn, "chat": data["chat"]})

        models = SimpleNamespace(models=[SimpleNamespace(model="llama3.2:1b")])
        chunk = SimpleNamespace(message=SimpleNamespace(content="**Hello**, there."))
        with TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"LOCAL_CHAT_DATA_FILE": str(Path(directory) / "history.json")}
        ), patch("ollama.Client.list", return_value=models), patch(
            "ollama.chat", side_effect=lambda **_: iter([chunk])
        ) as chat, patch("voice_mode.voice_console", return_value=component), patch(
            "speech_recognition.Recognizer.recognize_google", return_value="Tell me a joke."
        ) as recognize:
            app = AppTest.from_file(str(APP / "app.py"), default_timeout=15).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.voice_receipt["reply"], "Hello, there.")
            self.assertIn("warm, conversational tone", chat.call_args.kwargs["messages"][0]["content"])
            self.assertEqual(recognize.call_args.kwargs["language"], "en-IN")
            app.run()
            self.assertFalse(app.exception)
            recognize.assert_called_once()
            chat.assert_called_once()


    def test_arithmetic_bypasses_web_and_model(self):
        with TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"LOCAL_CHAT_DATA_FILE": str(Path(directory) / "history.json")}
        ), patch("ollama.Client.list", side_effect=ConnectionError), patch(
            "ollama.chat"
        ) as chat, patch("live_lookup.search_web") as search:
            app = AppTest.from_file(str(APP / "app.py"), default_timeout=15).run()
            app.chat_input[0].set_value("What is 17 times 23? Give just the number.").run()
            self.assertFalse(app.exception)
            history = app.session_state.chats[app.session_state.current_chat_id]["messages"]
            self.assertEqual(history[-1]["content"], "391")
            chat.assert_not_called()
            search.assert_not_called()

    def test_detailed_model_is_selectable_and_streams_a_reply(self):
        model = "qwen3:4b-instruct-2507-q4_K_M"
        models = SimpleNamespace(models=[SimpleNamespace(model=name) for name in ("llama3.2:1b", model)])
        chunk = SimpleNamespace(message=SimpleNamespace(content="391"))
        with TemporaryDirectory() as directory, patch.dict(
            "os.environ", {"LOCAL_CHAT_DATA_FILE": str(Path(directory) / "history.json")}
        ), patch("ollama.Client.list", return_value=models), patch(
            "ollama.chat", side_effect=lambda **_: iter([chunk])
        ) as chat:
            app = AppTest.from_file(str(APP / "app.py"), default_timeout=15).run()
            picker = next(widget for widget in app.selectbox if widget.label == "Model")
            self.assertIn("Detailed · 4B", picker.options)
            picker.set_value(model).run()
            app.chat_input[0].set_value("Explain why leaves change color.").run()
            self.assertFalse(app.exception)
            self.assertEqual(chat.call_args.kwargs["model"], model)
            self.assertTrue(chat.call_args.kwargs["stream"])
            self.assertEqual(chat.call_args.kwargs["options"]["num_ctx"], 4096)


    def test_microphone_mode_switches_and_persists(self):
        mode = None
        received = []

        def component(*, data, **kwargs):
            received.append(data['mode'])
            return SimpleNamespace(turn=None, mode=mode)

        with TemporaryDirectory() as directory:
            history = Path(directory) / "history.json"
            with patch.dict("os.environ", {"LOCAL_CHAT_DATA_FILE": str(history)}), patch(
                "voice_mode.voice_console", return_value=component
            ), patch("ollama.Client.list", side_effect=ConnectionError):
                app = AppTest.from_file(str(APP / "app.py"), default_timeout=15).run()
                self.assertFalse(app.exception)
                self.assertEqual(received[-1], 'default')

                mode = "chat"
                app.run()
                self.assertFalse(app.exception)
                self.assertEqual(received[-1], 'chat')
                self.assertEqual(json.loads(history.read_text())["mic_mode"], "chat")

                mode = None
                reopened = AppTest.from_file(str(APP / "app.py"), default_timeout=15).run()
                self.assertEqual(received[-1], 'chat')
                mode = "default"
                reopened.run()
                self.assertEqual(received[-1], 'default')


    def test_conversation_list_changes_the_chat_managed_by_sidebar(self):
        with TemporaryDirectory() as directory:
            history = Path(directory) / "history.json"
            history.write_text(json.dumps({"chats": {
                "first": {"name": "First chat", "messages": []},
                "second": {"name": "Second chat", "messages": []},
            }}))
            with patch.dict("os.environ", {"LOCAL_CHAT_DATA_FILE": str(history)}), patch(
                "ollama.Client.list", side_effect=ConnectionError
            ):
                app = AppTest.from_file(str(APP / "app.py"), default_timeout=15).run()
                self.assertEqual(app.session_state.current_chat_id, "first")
                app.button(key="saved_chat_second").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state.current_chat_id, "second")
                self.assertEqual(next(field.value for field in app.text_input if field.label == "Conversation name"), "Second chat")


if __name__ == "__main__":
    unittest.main()
