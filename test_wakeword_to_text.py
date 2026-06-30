"""
test_wakeword_to_text.py
-------------------------
Connects two proven pieces together for the first time:
  1. Wake word detection (from test_wakeword.py)
  2. Speech-to-text transcription (new: faster-whisper)

Flow: listen for "hey jarvis" -> once heard, record ~5 seconds of your
speech -> transcribe it -> print the text on screen.

Run with: python test_wakeword_to_text.py

Requires: pip install faster-whisper (already in requirements.txt)
First run downloads the whisper model files (one-time, needs internet).

Press Ctrl+C to stop.
"""

import time
import sounddevice as sd
import numpy as np
from openwakeword.model import Model
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280  # openWakeWord expects 80ms chunks at 16kHz
DETECTION_THRESHOLD = 0.5
COOLDOWN_SECONDS = 2.0
RECORDING_SECONDS = 5  # how long to record after the wake word fires

EXCLUDED_NAME_KEYWORDS = ["stereo mix", "sound mapper", "primary sound"]
WAKE_WORD_MODEL = "hey_jarvis"

# Whisper model size: "tiny" or "base" are fastest, good for testing.
# "small" is more accurate but slower. Given your GPU's 4GB VRAM,
# stick with "tiny" or "base" for now.
WHISPER_MODEL_SIZE = "base"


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

    headset_candidates = [c for c in candidates if "headset" in c[1]["name"].lower()]
    mic_candidates = [c for c in candidates if "microphone" in c[1]["name"].lower()]
    other_candidates = [c for c in candidates if c not in headset_candidates and c not in mic_candidates]

    for index, device in headset_candidates + mic_candidates + other_candidates:
        if device_actually_works(index):
            print(f"Auto-selected mic: [{index}] {device['name']}")
            return index

    raise RuntimeError("No working microphone found.")


def record_audio(device_index, seconds):
    """Records audio and returns it as a numpy array, ready for whisper."""
    print(f"\U0001F534 Recording for {seconds} seconds... speak now!")
    audio = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",  # whisper expects float32, not int16
        device=device_index,
    )
    sd.wait()
    print("Recording finished. Transcribing...")
    return audio.flatten()


def transcribe(whisper_model, audio):
    """Runs faster-whisper on the recorded audio and returns the text."""
    segments, info = whisper_model.transcribe(audio, language="en")
    text = " ".join(segment.text.strip() for segment in segments)
    return text


def main():
    print("Loading wake word model...")
    wake_model = Model(wakeword_models=[WAKE_WORD_MODEL], inference_framework="onnx")

    print(f"Loading whisper model ('{WHISPER_MODEL_SIZE}')... "
          "first run downloads it, may take a minute.")
    whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")

    input_device_index = find_best_input_device()

    print("\nListening for 'hey jarvis'... Press Ctrl+C to stop.\n")

    last_detection_time = [0.0]
    triggered = [False]  # signals the main loop to stop listening and record

    def callback(indata, frames, time_info, status):
        if status:
            print(status, flush=True)

        audio_chunk = indata[:, 0].astype(np.int16)
        predictions = wake_model.predict(audio_chunk)

        now = time.monotonic()
        in_cooldown = (now - last_detection_time[0]) < COOLDOWN_SECONDS

        for wake_word, score in predictions.items():
            if score > DETECTION_THRESHOLD and not in_cooldown and not triggered[0]:
                print(f"\n\U0001F399\uFE0F  Wake word detected! (confidence: {score:.2f})")
                last_detection_time[0] = now
                triggered[0] = True  # signal main loop to take over

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SIZE,
        device=input_device_index,
        callback=callback,
    )

    with stream:
        try:
            while True:
                if triggered[0]:
                    stream.stop()  # pause wake word listening while we record
                    audio = record_audio(input_device_index, RECORDING_SECONDS)
                    text = transcribe(whisper_model, audio)
                    print(f"\n\U0001F4DD You said: \"{text}\"\n")
                    print("Listening for 'hey jarvis' again...\n")
                    triggered[0] = False
                    stream.start()  # resume listening
                sd.sleep(100)
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()