"""
test_wakeword.py
-----------------
Standalone test: confirms the wake word detector actually fires when
you say the trigger phrase. No brain, no TTS — just listens
continuously and prints a message when it hears "hey jarvis".

Run with: python test_wakeword.py

Requires: pip install openwakeword (already in requirements.txt)
First run will auto-download the pretrained "hey jarvis" model files —
this needs an internet connection once, then works fully offline.

Press Ctrl+C to stop.
"""

import time
import sounddevice as sd
import numpy as np
from openwakeword.model import Model

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280  # openWakeWord expects 80ms chunks at 16kHz
DETECTION_THRESHOLD = 0.5  # lower = more sensitive (more false triggers)
COOLDOWN_SECONDS = 2.0  # ignore repeat detections for this long after firing

# Names that indicate a device is NOT a real microphone — loopback/virtual
# devices that capture system audio output rather than your voice.
EXCLUDED_NAME_KEYWORDS = ["stereo mix", "sound mapper", "primary sound"]


def device_actually_works(index):
    """Checks if a device can actually be opened right now, not just
    whether it's listed — Windows keeps paired Bluetooth devices in the
    list even when they're turned off/disconnected."""
    try:
        sd.check_input_settings(device=index, samplerate=SAMPLE_RATE, channels=1)
        return True
    except Exception:
        return False


def find_best_input_device():
    """
    Automatically picks a real, currently-working microphone, whether
    you're using your laptop's built-in mic or a Bluetooth headset —
    no hardcoded index needed. Verifies each candidate actually opens
    before picking it, so a powered-off Bluetooth headset that's still
    listed by Windows won't get incorrectly selected.
    """
    devices = sd.query_devices()
    candidates = []

    for index, device in enumerate(devices):
        name_lower = device["name"].lower()
        has_input = device["max_input_channels"] > 0
        is_excluded = any(bad in name_lower for bad in EXCLUDED_NAME_KEYWORDS)

        if has_input and not is_excluded:
            candidates.append((index, device))

    if not candidates:
        raise RuntimeError("No real microphone found! Check your audio "
                            "devices with sd.query_devices().")

    # Build preference order: headset first, then built-in microphone,
    # then anything else — but only ever pick one that actually works.
    headset_candidates = [c for c in candidates if "headset" in c[1]["name"].lower()]
    mic_candidates = [c for c in candidates if "microphone" in c[1]["name"].lower()]
    other_candidates = [c for c in candidates if c not in headset_candidates and c not in mic_candidates]

    for index, device in headset_candidates + mic_candidates + other_candidates:
        if device_actually_works(index):
            print(f"Auto-selected mic: [{index}] {device['name']}")
            return index

    raise RuntimeError("Found microphone(s) in the device list, but none "
                        "could actually be opened. Check Windows Sound "
                        "Settings to confirm a mic is enabled.")

# "hey_jarvis" is one of openWakeWord's built-in pretrained models —
# no custom training needed to test this.
WAKE_WORD_MODEL = "hey_jarvis"


def main():
    print("Loading wake word model (first run downloads it, ~few seconds)...")
    model = Model(wakeword_models=[WAKE_WORD_MODEL], inference_framework="onnx")

    input_device_index = find_best_input_device()

    print(f"\nListening for the wake word ('hey jarvis')... "
          f"speak into your mic. Press Ctrl+C to stop.\n")

    last_detection_time = [0.0]  # mutable container so the callback can update it

    def callback(indata, frames, time_info, status):
        try:
            if status:
                print(status, flush=True)

            audio_chunk = indata[:, 0].astype(np.int16)
            volume = np.max(np.abs(audio_chunk))
            predictions = model.predict(audio_chunk)

            print(f"mic volume: {volume:5d}", end="\r", flush=True)

            now = time.monotonic()
            in_cooldown = (now - last_detection_time[0]) < COOLDOWN_SECONDS

            for wake_word, score in predictions.items():
                if score > 0.05:
                    print(f"\n  (debug) {wake_word}: {score:.3f}", flush=True)
                if score > DETECTION_THRESHOLD and not in_cooldown:
                    print(f"\n🎙️  WAKE WORD DETECTED! ('{wake_word}', "
                          f"confidence: {score:.2f})", flush=True)
                    last_detection_time[0] = now
                    in_cooldown = True  # also suppress further fires this same callback
        except Exception as e:
            print(f"\n❌ ERROR INSIDE CALLBACK: {e}", flush=True)

    print("Opening audio stream...", flush=True)
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SIZE,
        device=input_device_index,
        callback=callback,
    ):
        print("Stream is open and running. Talk now.\n", flush=True)
        try:
            while True:
                sd.sleep(100)
        except KeyboardInterrupt:
            print("\nStopped listening.")


if __name__ == "__main__":
    main()