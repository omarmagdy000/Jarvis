import time
import string
import sounddevice as sd
import numpy as np
from openwakeword.model import Model
from faster_whisper import WhisperModel
from dotenv import load_dotenv

load_dotenv()

from core.audio import find_best_input_device, record_until_silence, SAMPLE_RATE, CHUNK_SIZE, COOLDOWN_SECONDS
from core.stt import transcribe
from core.brain import ask_brain, get_active_model_name
from core.tts import speak
from core.browser_session import browser_session

WAKE_WORD_MODEL = "hey_jarvis"
WHISPER_MODEL_SIZE = "base.en"
DETECTION_THRESHOLD = 0.5
FOLLOWUP_LISTEN_SECONDS = 5

def handle_one_turn(whisper_model, device_index, conversation_history):
    audio = record_until_silence(device_index)
    text = transcribe(whisper_model, audio)

    if not text.strip():
        return False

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
        answer = ask_brain(conversation_history, whisper_model, device_index)
    except Exception as e:
        print(f"\n⚠️ Brain hiccup, retrying once: {e}\n")
        time.sleep(1)
        try:
            answer = ask_brain(conversation_history, whisper_model, device_index)
        except Exception as e2:
            print(f"\nError talking to Brain after retry: {e2}\n")
            return False

    conversation_history.append({"role": "assistant", "content": answer})
    speak(answer)
    
    # Log the interaction silently to the SQLite database
    from core.memory import log_interaction
    log_interaction(text, answer)
    
    return True


def main():
    print("Loading wake word model...")
    wake_model = Model(wakeword_models=[WAKE_WORD_MODEL], inference_framework="onnx")

    print(f"Loading whisper model ('{WHISPER_MODEL_SIZE}')...")
    whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

    input_device_index = find_best_input_device()

    print(f"Using brain model: {get_active_model_name()}\n")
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
                        # Keep the conversation going without needing the wake word again
                        while True:
                            print(f"(listening for a follow-up, no wake word needed — {FOLLOWUP_LISTEN_SECONDS}s window)")
                            got_response = handle_one_turn(whisper_model, input_device_index, conversation_history)
                            if not got_response:
                                print("No follow-up heard — back to needing 'hey jarvis' to start a new conversation.\n")
                                break
                    
                    # Conversation ended: clean up the browser session if it was opened
                    browser_session.close()

                    triggered[0] = False
                    # Reset cooldown so any lingering echoes or speaker noise don't immediately trigger it again
                    last_detection_time[0] = time.monotonic()
                    wake_stream.start()

                sd.sleep(100)
        except KeyboardInterrupt:
            print("\nStopped.")
            browser_session.close()


if __name__ == "__main__":
    main()
