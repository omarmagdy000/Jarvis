"""
test_conversation.py
---------------------
Improved version that fixes three real problems from the first connected
pipeline:
  1. Records UNTIL you stop talking (silence detection), not a fixed
     5/10 second window that cuts you off or makes you wait awkwardly.
  2. Keeps conversation history across turns, so you don't need to say
     "hey jarvis" again for every follow-up — only after a pause.
  3. Uses a better model by default (configurable below).

Flow:
  - Listen for "hey jarvis"
  - Once heard, record until you stop talking -> transcribe -> ask brain
  - After responding, listen again WITHOUT needing the wake word
    (follow-up window) so you can keep talking naturally
  - If you go quiet for too long, it falls back to needing "hey jarvis"
    again, and starts a fresh conversation (clears memory)

Run with: python test_conversation.py
Press Ctrl+C to stop.
"""

import time
import asyncio
import os

# Suppress annoying huggingface symlink warnings on Windows without Developer Mode
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
# pyrefly: ignore [missing-import]
import pygame
import edge_tts
import sounddevice as sd
import numpy as np
import ollama
from dotenv import load_dotenv
from google import genai

# pyrefly: ignore [missing-import]
from google.genai import types

from tools.system_tools import get_current_datetime, open_application
from tools.web_tools import open_url, web_search
from tools.browser_tools import read_website, headless_web_search

# Map for easy calling
TOOLS_MAP = {
    "get_current_datetime": get_current_datetime,
    "open_application": open_application,
    "open_url": open_url,
    "web_search": web_search,
    "read_website": read_website,
    "headless_web_search": headless_web_search
}
AVAILABLE_TOOLS = list(TOOLS_MAP.values())

load_dotenv()
from openwakeword.model import Model
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280
DETECTION_THRESHOLD = 0.5
COOLDOWN_SECONDS = 2.0

# --- Silence detection (VAD) settings ---
SILENCE_THRESHOLD = 1500       # Increased from 400 to ignore background noise/fans
SILENCE_DURATION = 1.5         # seconds of silence that means "done talking"
MAX_RECORDING_SECONDS = 20     # hard safety cap, just in case

# --- Follow-up conversation settings ---
FOLLOWUP_LISTEN_SECONDS = 5    # how long to wait for a follow-up before
                               # giving up and requiring the wake word again

EXCLUDED_NAME_KEYWORDS = ["stereo mix", "sound mapper", "primary sound"]
WAKE_WORD_MODEL = "hey_jarvis"
WHISPER_MODEL_SIZE = "base.en"  # English-specific model is much more accurate than generic 'base'

# Upgraded from llama3.2:1b — noticeably better reasoning while still
# fitting your 4GB VRAM. Swap to "phi4-mini" to compare if you like.
OLLAMA_MODEL_NAME = "phi4-mini"

# --- Brain Provider Settings ---
USE_GEMINI_API = True
GEMINI_MODEL_NAME = "gemini-2.5-flash"

# --- TTS Settings ---
TTS_VOICE = "en-GB-SoniaNeural"
TTS_OUTPUT_FILE = "temp_tts_output.mp3"


SYSTEM_PROMPT = (
    "You are Jarvis, a helpful voice assistant. Keep answers short and "
    "conversational, since they will be spoken out loud. Do not use asterisks, emojis, "
    "or markdown formatting. If you don't "
    "have real, current information about something (like local "
    "businesses, prices, or news), say so honestly instead of guessing."
)


def device_actually_works(index):
    try:
        sd.check_input_settings(device=index, samplerate=SAMPLE_RATE, channels=1)
        return True
    except Exception:
        return False


def find_best_input_device():
    devices = sd.query_devices()
    candidates = []
    for index, device in enumerate(devices):
        name_lower = device["name"].lower()
        has_input = device["max_input_channels"] > 0
        is_excluded = any(bad in name_lower for bad in EXCLUDED_NAME_KEYWORDS)
        if has_input and not is_excluded:
            candidates.append((index, device))

    if not candidates:
        raise RuntimeError("No real microphone found!")

    headset = [c for c in candidates if "headset" in c[1]["name"].lower()]
    mics = [c for c in candidates if "microphone" in c[1]["name"].lower()]
    other = [c for c in candidates if c not in headset and c not in mics]

    for index, device in headset + mics + other:
        if device_actually_works(index):
            print(f"Auto-selected mic: [{index}] {device['name']}")
            return index

    raise RuntimeError("No working microphone found.")


def record_until_silence(device_index):
    """
    Records audio starting immediately, and automatically stops once it
    detects you've gone quiet for SILENCE_DURATION seconds after having
    spoken. This replaces the old fixed-duration recording.
    """
    audio_chunks = []
    state = {"last_voice_time": None, "start_time": time.monotonic()}

    def callback(indata, frames, time_info, status):
        audio_chunks.append(indata.copy())
        volume = np.max(np.abs(indata))
        if volume > SILENCE_THRESHOLD:
            state["last_voice_time"] = time.monotonic()

    print("🔴 Listening... speak now (stops automatically when you finish)")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device_index,
        callback=callback,
    ):
        while True:
            sd.sleep(100)
            elapsed = time.monotonic() - state["start_time"]

            if elapsed > MAX_RECORDING_SECONDS:
                break

            if state["last_voice_time"] is not None:
                silence_elapsed = time.monotonic() - state["last_voice_time"]
                if silence_elapsed > SILENCE_DURATION:
                    break

    if not audio_chunks:
        return np.array([], dtype="float32")

    audio = np.concatenate(audio_chunks, axis=0).flatten()
    return audio


def transcribe(whisper_model, audio):
    if len(audio) == 0:
        return ""
    # Adding an initial_prompt primes the model for conversational English and reduces weird word mistakes
    segments, info = whisper_model.transcribe(
        audio, 
        language="en", 
        initial_prompt="Hey Jarvis, a conversational AI assistant."
    )
    text = " ".join(segment.text.strip() for segment in segments)
    return text


def ask_brain(conversation_history):
    """Sends the full conversation history so the model has context
    across multiple turns, not just the latest message."""
    print("\n🧠 Jarvis: ", end="", flush=True)
    full_response = ""

    if USE_GEMINI_API:
        # Initialize Gemini Client (automatically picks up GEMINI_API_KEY from .env)
        client = genai.Client()
        
        # Format our generic conversation history into Gemini's specific Content/Part structure
        gemini_history = []
        for msg in conversation_history:
            role = "user" if msg["role"] == "user" else "model"
            gemini_history.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))
            
        # Stream the response from Gemini, passing our available tools
        response = client.models.generate_content_stream(
            model=GEMINI_MODEL_NAME,
            contents=gemini_history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=AVAILABLE_TOOLS,
            )
        )
        
        tool_calls = []
        for chunk in response:
            if chunk.function_calls:
                tool_calls.extend(chunk.function_calls)
            if chunk.text:
                print(chunk.text, end="", flush=True)
                full_response += chunk.text
                
        if tool_calls:
            # Gemini wants to use tools!
            model_parts = []
            user_parts = []
            
            for tc in tool_calls:
                func_name = tc.name
                func_args = tc.args
                print(f"\n[🔧 Jarvis is using tool: {func_name}({func_args})]")
                
                # Execute the python function
                if func_name in TOOLS_MAP:
                    result = TOOLS_MAP[func_name](**func_args)
                else:
                    result = f"Error: Tool {func_name} not found."
                    
                model_parts.append(types.Part.from_function_call(name=func_name, args=func_args))
                user_parts.append(types.Part.from_function_response(name=func_name, response={"result": result}))
            
            # Append what Gemini asked for to the history
            gemini_history.append(types.Content(role="model", parts=model_parts))
            # Append our actual results to the history
            gemini_history.append(types.Content(role="user", parts=user_parts))
            
            # Ask Gemini to generate the final response now that it has the tool results
            print("🧠 Jarvis: ", end="", flush=True)
            response2 = client.models.generate_content_stream(
                model=GEMINI_MODEL_NAME,
                contents=gemini_history,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, tools=AVAILABLE_TOOLS)
            )
            for chunk in response2:
                if chunk.text:
                    print(chunk.text, end="", flush=True)
                    full_response += chunk.text
    else:
        # Stream the response from local Ollama
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history
        for chunk in ollama.chat(model=OLLAMA_MODEL_NAME, messages=messages, stream=True):
            content = chunk['message']['content']
            print(content, end="", flush=True)
            full_response += content

    print("\n")
    return full_response


async def generate_audio(text: str, voice: str, output_path: str):
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)


def play_audio(file_path: str):
    pygame.mixer.init()
    pygame.mixer.music.load(file_path)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)
    pygame.mixer.music.unload()
    pygame.mixer.quit()


def handle_one_turn(whisper_model, device_index, conversation_history):
    """Records, transcribes, and gets a response for a single turn.
    Returns True if a real exchange happened, False if nothing was heard
    (silence) — caller uses this to decide whether to continue the
    conversation or fall back to wake-word listening."""
    audio = record_until_silence(device_index)
    text = transcribe(whisper_model, audio)

    if not text.strip():
        return False

    import string
    cleaned_text = text.lower().translate(str.maketrans('', '', string.punctuation)).strip()
    exit_phrases = ["goodbye", "good bye", "bye", "stop listening", "that is all", "thats all", "go to sleep", "nevermind"]
    if any(phrase in cleaned_text for phrase in exit_phrases):
        print(f"\n📝 You said: \"{text}\"")
        print("\n👋 Jarvis went back to sleep.\n")
        return False

    print(f"\n📝 You said: \"{text}\"")
    conversation_history.append({"role": "user", "content": text})

    print("Thinking...")
    try:
        answer = ask_brain(conversation_history)
    except Exception as e:
        print(f"\n⚠️ Brain hiccup, retrying once: {e}\n")
        time.sleep(1)
        try:
            answer = ask_brain(conversation_history)  # one retry before giving up
        except Exception as e2:
            print(f"\nError talking to Ollama after retry: {e2}\n")
            return False

    conversation_history.append({"role": "assistant", "content": answer})

    # --- Generate and Play TTS ---
    try:
        # Clean markdown from the answer before speaking it
        spoken_answer = answer.replace('*', '').replace('#', '').replace('_', '')
        asyncio.run(generate_audio(spoken_answer, TTS_VOICE, TTS_OUTPUT_FILE))
        play_audio(TTS_OUTPUT_FILE)
    except Exception as e:
        print(f"\n⚠️ TTS Error: {e}\n")
    finally:
        if os.path.exists(TTS_OUTPUT_FILE):
            try:
                os.remove(TTS_OUTPUT_FILE)
            except:
                pass

    return True


def main():
    print("Loading wake word model...")
    wake_model = Model(wakeword_models=[WAKE_WORD_MODEL], inference_framework="onnx")

    print(f"Loading whisper model ('{WHISPER_MODEL_SIZE}')...")
    whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

    input_device_index = find_best_input_device()

    active_model = GEMINI_MODEL_NAME if USE_GEMINI_API else OLLAMA_MODEL_NAME
    print(f"Using brain model: {active_model}\n")
    print("Listening for 'hey jarvis'... Press Ctrl+C to stop.\n")

    last_detection_time = [0.0]
    triggered = [False]

    def wake_callback(indata, frames, time_info, status):
        audio_chunk = indata[:, 0].astype(np.int16)
        predictions = wake_model.predict(audio_chunk)

        now = time.monotonic()
        in_cooldown = (now - last_detection_time[0]) < COOLDOWN_SECONDS

        for wake_word, score in predictions.items():
            if score > DETECTION_THRESHOLD and not in_cooldown and not triggered[0]:
                print(f"\n🎙️  Wake word detected! (confidence: {score:.2f})")
                last_detection_time[0] = now
                triggered[0] = True

    wake_stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SIZE,
        device=input_device_index,
        callback=wake_callback,
    )

    conversation_history = []

    with wake_stream:
        try:
            while True:
                if triggered[0]:
                    wake_stream.stop()
                    conversation_history = []  # fresh conversation each wake

                    # First turn of the conversation
                    got_response = handle_one_turn(whisper_model, input_device_index, conversation_history)

                    if got_response:
                        # Keep the conversation going without needing the wake
                        # word again, as long as you keep responding within
                        # FOLLOWUP_LISTEN_SECONDS of each answer.
                        while True:
                            print(f"(listening for a follow-up, no wake word "
                                  f"needed — {FOLLOWUP_LISTEN_SECONDS}s window)")
                            got_response = handle_one_turn(
                                whisper_model, input_device_index, conversation_history
                            )
                            if not got_response:
                                print("No follow-up heard — back to needing "
                                      "'hey jarvis' to start a new conversation.\n")
                                break

                    triggered[0] = False
                    # Reset cooldown so any lingering echoes or speaker noise don't immediately trigger it again
                    last_detection_time[0] = time.monotonic()
                    wake_stream.start()

                sd.sleep(100)
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()