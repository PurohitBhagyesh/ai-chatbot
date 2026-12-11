# Local Chat

Local Chat is a Python chat workspace that streams replies from Ollama and fetches fresh information when a question needs it. Its machine-learning component is a small, locally trained classifier that helps decide whether to search the web.

Built with **Python**, **Streamlit**, **Ollama**, and **scikit-learn**.

## Contents

- [What you can do](#what-you-can-do)
- [Installation](#installation)
- [Run the app](#run-the-app)
- [Use voice chat](#use-voice-chat)
- [How lookup works](#how-lookup-works)
- [ML evaluation](#ml-evaluation)
- [Data and limitations](#data-and-limitations)

## What you can do

- Stream replies from an installed Ollama model. Choose **Fast (Llama 3.2 1B)** for quick turns or **Detailed (Qwen3 4B)** for coding, explanation, and structured responses.
- Ask for current weather by city and get a timestamped forecast from Open-Meteo. Other live searches include source links in the reply.
- Attach a PDF, CSV, Python, HTML, Markdown, or text file. You can also paste a web page URL or use voice input.
- Find saved conversations by title or message text. Select a chat to rename or delete it with **Manage chat**, or export it as Markdown.
- Talk hands-free from the compact composer, preview a playback voice, or have a typed chat reply read aloud.

## Installation

### 1. Set up Python and Ollama

Install [Python](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download). Python 3.14 is the tested version. Start the Ollama desktop app, or run `ollama serve` in a separate terminal if it is not already running.

Clone the repo and create a virtual environment:

```bash
git clone https://github.com/PurohitBhagyesh/ai-chatbot.git
cd ai-chatbot
python3 -m venv .venv
```

Activate it with the command for your shell, then install the dependencies:

| Shell | Activate the environment |
| --- | --- |
| macOS or Linux (Bash or Zsh) | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

```bash
python -m pip install -r requirements.txt
```

### 2. Download a model

Install the smaller model to get started, and optionally add Qwen3:

```bash
ollama pull llama3.2:1b
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

| Settings → Model | Model | When to use it |
| --- | --- | --- |
| **Fast · 1B** | `llama3.2:1b` | Quick text replies and voice turns |
| **Detailed · 4B** | [Qwen3 4B Instruct](https://ollama.com/library/qwen3:4b-instruct-2507-q4_K_M) | Coding, structured requests, and longer explanations |
| **Llama · 3B** | `llama3.2` | An alternative if you already have the 3B model |

Open **Settings → Model** in the sidebar to switch between installed models. The Detailed option uses the instruction-tuned Qwen3 variant for direct answers. Spoken turns use a shorter response limit on every model.

## Run the app

From the repository root, with the virtual environment active:

```bash
cd "ai chatbot"
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open [localhost:8501](http://localhost:8501). If that port is busy, replace `8501` with `8502` in the command and browser URL. If the app shows **Ollama offline**, start Ollama and choose **Check connection**.

Try **“Explain overfitting with a simple example”** for a local reply or **“What’s the weather in Mumbai today?”** for a live lookup. Use `/search <query>` to search explicitly, or turn off **Automatic live lookup** in Settings to search only when requested. The `/clear` command clears the current conversation.

You can change the **Chatbot name** in Settings. The default is **Local Chat**.

## Use voice chat

Open Local Chat on localhost in a desktop browser and allow microphone access when prompted. Click the label directly beside the microphone to switch modes. Click the microphone itself to use the selected mode.

| Mode | How to use it |
| --- | --- |
| **Default** | Click the microphone to record one message. Click it again to send the recording and get a text reply. |
| **Chat-to-chat** | Click the microphone to start talking. Pause to send a turn. The assistant replies aloud and resumes listening. Click the microphone again to end. |

Open **Voice settings** using the gear beside the microphone to select the recognition language or playback voice, preview the voice, read the last reply aloud, or interrupt a spoken response. The **+** button attaches files.

**Soft neural (local)** uses Kokoro’s `af_heart` voice for English. Enable it from the repository root with your virtual environment active:

```bash
python -m pip install -r requirements-voice.txt
python "ai chatbot/local_voice.py"
```

The setup downloads about 350 MB of model assets into the ignored `ai chatbot/.voice-cache/` directory. Restart Local Chat, then choose **Voice settings → Preview voice**. Hindi and explicitly selected system voices use browser playback. If the neural voice is unavailable, Local Chat uses a browser voice.

Voice mode pauses the microphone during playback and releases it when you end the session. Each recording goes to Google's speech recognition service for transcription. Ollama generates the reply locally, and Kokoro can synthesize the English audio locally. Voice mode requires microphone permission, browser audio support, and internet access for transcription.

## How lookup works

```text
Prompt → basic arithmetic               → local calculator
       → weather or explicit search rule → live lookup
       → search-intent classifier       → web sources → streamed Ollama reply
       → local route                    → streamed Ollama reply
```

Weather replies come directly from Open-Meteo data. For general searches, the app retrieves web snippets, gives them to Ollama as source material, and appends links for verification. On the local route, Ollama generates the reply on your machine.

| Component | Role |
| --- | --- |
| [app.py](ai%20chatbot/app.py) | Interface, model selection, prompt routing, streaming, and history |
| [voice_mode.py](ai%20chatbot/voice_mode.py) | Voice transcription and browser audio controls |
| [local_voice.py](ai%20chatbot/local_voice.py) | Optional local Kokoro speech synthesis |
| [local_calculator.py](ai%20chatbot/local_calculator.py) | Deterministic handling of simple arithmetic |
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
