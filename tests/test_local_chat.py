"""Regression tests that run without an Ollama server or internet access."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "ai chatbot"
sys.path.insert(0, str(APP))

from live_lookup import weather_request
from search_intent import load_examples, train_search_classifier


class LocalChatTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
