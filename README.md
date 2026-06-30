# Jarvis Voice Assistant 🎙️🧠

Jarvis is a modular, professional-grade Python voice assistant designed for seamless hybrid cloud/local execution. Built with an agentic tool-calling architecture, Jarvis can control your system, memorize facts across sessions, and autonomously navigate the web using Playwright.

## ✨ Key Features

- **Hybrid Intelligence (Auto-Failover):** By default, Jarvis uses Google's lightning-fast **Gemini 2.5 Flash** API. If you hit an API rate limit or lose internet connection, the system seamlessly and automatically falls back to a fully local **Llama 3.2 (3B)** model via Ollama—without losing conversation context.
- **Persistent Web Automation:** Jarvis uses Playwright to drive a visible Chromium browser. Instead of spinning up isolated tabs, he maintains a persistent session to complete multi-step tasks (e.g., searching, clicking results, and typing into forms).
- **"Set-of-Mark" UI Vision:** Jarvis injects a custom Javascript payload into webpages to label all interactable elements (buttons, links, inputs) with numbered red badges. This allows the LLM to easily "see" the DOM and execute `click_element(id)` and `type_into_element(id)` tools with extreme precision.
- **Voice Confirmation Safety Gate:** Before Jarvis is allowed to execute a consequential action on the web (like clicking a checkout button or typing a message), execution is paused. He will audibly ask for permission and turn on your microphone to listen for an explicit *"Yes"* or *"Proceed"*.
- **Long-Term SQLite Memory:** Anything Jarvis learns about you (name, preferences, routines) is permanently saved into `jarvis_memory.db`. These facts are dynamically injected into his system prompt upon startup so he never forgets them.
- **Fast Local Audio Pipeline:** Uses `faster-whisper` for near-instant Speech-to-Text, and `edge-tts` (isolated in a background thread) for highly natural, non-blocking Text-to-Speech output.

## 📂 Architecture

The codebase recently transitioned from a monolithic script to a clean, highly decoupled architecture:

```text
Jarvis/
├── core/
│   ├── audio.py           # VAD (Voice Activity Detection), silence detection, and recording
│   ├── brain.py           # LLM Orchestration, tool schemas, and Safety Gate logic
│   ├── memory.py          # SQLite connection, save_fact tool, and conversation logger
│   ├── stt.py             # Whisper transcription logic
│   ├── tts.py             # Edge-TTS generation in isolated threading
│   └── browser_session.py # Playwright Singleton Manager
├── tools/
│   ├── browser_tools.py   # Playwright interaction tools (click, type, analyze, search)
│   ├── system_tools.py    # Windows system controls (open apps via pyautogui)
│   └── web_tools.py       # General URL navigation
├── main.py                # Main conversation loop and entry point
└── requirements.txt
```

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally with `llama3.2` pulled (`ollama run llama3.2`).

### 2. Installation
Clone the repository and install the required dependencies:
```bash
git clone https://github.com/omarmagdy000/Jarvis.git
cd Jarvis
pip install -r requirements.txt
playwright install chromium
```

### 3. Environment Variables
Create a `.env` file in the root directory and add your Google Gemini API key:
```env
GEMINI_API_KEY=your_api_key_here
```

### 4. Run Jarvis
Simply run the main entry point:
```bash
python main.py
```
Wait for the wake-word models to load. When you see `Listening for 'hey jarvis'...`, speak the wake word to begin the conversation!

## 🛠️ Upcoming Features Scope
- Native Spotify control via the `spotipy` API.
- Deep Smart Home / IoT Integration.
- Local vector database recall for massive memory storage.
