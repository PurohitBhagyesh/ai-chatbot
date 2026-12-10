# Local Chat

Local Chat is a Python chat workspace that streams replies from Ollama and fetches fresh information when a question needs it. Its machine-learning component is a small, locally trained classifier that helps decide whether to search the web.

Built with **Python**, **Streamlit**, **Ollama**, and **scikit-learn**.

## What you can do

- Chat with an installed Ollama model. Choose **Fast (Llama 3.2 1B)** for shorter replies or **Detailed (Llama 3.2 3B)** for more involved ones.
- Ask for current weather by city and get a timestamped forecast from Open-Meteo. Other live searches include source links in the reply.
- Attach a PDF, CSV, Python, HTML, Markdown, or text file. You can also paste a web page URL or use voice input.
- Find saved conversations by title or message text, rename them, and export them as Markdown.
- Talk hands-free from the compact composer, preview a playback voice, or have a typed chat reply read aloud.

## Run locally

Use Python 3.14 for the tested setup. Install [Ollama](https://ollama.com/download) and start it before pulling a model. The desktop app can start the server for you. With the CLI, run `ollama serve` in a separate terminal if the server is not already running.

```bash
git clone https://github.com/PurohitBhagyesh/ai-chatbot.git
cd ai-chatbot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

ollama pull llama3.2:1b
# Optional larger model
ollama pull llama3.2

cd "ai chatbot"
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://localhost:8501). Try **“What’s the weather in Mumbai today?”** for a live lookup and **“Explain overfitting with a simple example”** for a local reply.

Use `/search <query>` to explicitly search, or turn off **Automatic live lookup** in Settings to search only when requested. The `/clear` command clears the current conversation.

## Use voice chat

Open Local Chat on localhost in a desktop browser. Choose **Voice chat** beside the model picker and allow microphone access. Speak, then pause briefly to send your turn. The assistant reads its reply aloud and resumes listening.

| Button | What it does |
| --- | --- |
| **+** | Attach files to a message |
| **Model picker** | Switch between installed Ollama models |
| **Microphone** | Record and send one voice message |
| **Voice chat / End voice** | Start or end the hands-free conversation |
| **⋯** | Open voice options, choose English (India), English (US), or Hindi, and select a playback voice |
| **Preview voice** | Hear the selected voice before starting |
| **Read last reply** | Read the latest assistant message aloud, including replies to typed questions |
| **Interrupt reply** | Stop the spoken reply and listen for your next turn |

**Soft voice (auto)** prefers a feminine-sounding voice from those your browser offers for the selected language. Playback is a little slower and higher pitched. To hear an alternative, select a voice from the menu and choose **Preview voice**.

Voice mode pauses the microphone during playback and releases it when you end the session. Each recording goes to Google's speech recognition service for transcription, then Ollama generates the reply locally. The browser provides the playback voice. Voice mode requires microphone permission, browser audio support, and internet access for transcription.

## How lookup works

```text
Prompt → weather or explicit search rule → live lookup
       → search-intent classifier       → web sources → streamed Ollama reply
       → local route                    → streamed Ollama reply
```

Weather replies come directly from Open-Meteo data. For general searches, the app retrieves web snippets, gives them to Ollama as source material, and appends links for verification. On the local route, Ollama generates the reply on your machine.

| Component | Role |
| --- | --- |
| [app.py](ai%20chatbot/app.py) | Interface, model selection, prompt routing, streaming, and history |
| [voice_mode.py](ai%20chatbot/voice_mode.py) | Voice transcription and browser audio controls |
| [live_lookup.py](ai%20chatbot/live_lookup.py) | Weather, web sources, and source links |
| [search_intent.py](ai%20chatbot/search_intent.py) | TF-IDF features, logistic regression, and evaluation |
| [data/](ai%20chatbot/data/) | Labeled training and held-out prompts |

## ML evaluation

The classifier trains on **96 hand-written prompts** and is evaluated on **20 separate synthetic prompts**, with 10 examples per class. It classified **19 of 20 correctly**. It detected all 10 search prompts and flagged one local prompt for search. The result measures the classifier on this small dataset, so it does not establish accuracy on real-world chat traffic.

From the repository root, with the virtual environment active:

```bash
python "ai chatbot/search_intent.py"
python -m unittest discover -s tests
```

The test suite uses mocks for external services and can run offline.

## Data and limitations

Chat history and preferences are saved as unencrypted JSON in `ai chatbot/.chat_data.json`. Git ignores that file. Set `LOCAL_CHAT_DATA_FILE` to override the path. Ollama inference stays local with the default setup. Live lookup sends search terms to external providers, linked pages are requested over the network, and voice transcription sends audio to Google. For PDFs, the app reads embedded text. Image-only scans require OCR before upload.

The interface design was informed by [Unslop by Damir Sokolovsky](https://github.com/heydamir/unslop).
