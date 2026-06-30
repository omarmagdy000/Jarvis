"""
test_mic.py
-----------
Standalone test: confirms your microphone can actually record audio.
No wake word, no brain, no TTS yet — just raw audio capture.

Run with: python test_mic.py
"""

import sounddevice as sd
import numpy as np
import wave

SAMPLE_RATE = 16000  # 16kHz is what faster-whisper expects later
DURATION_SECONDS = 5
OUTPUT_FILE = "mic_test_output.wav"


def record_audio():
    print(f"Recording for {DURATION_SECONDS} seconds... speak now!")
    audio = sd.rec(
        int(DURATION_SECONDS * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
    )
    sd.wait()  # blocks until recording finishes
    print("Recording finished.")
    return audio


def save_wav(audio, filename):
    with wave.open(filename, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16 = 2 bytes
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())
    print(f"Saved to {filename}")


def check_not_silence(audio):
    max_amplitude = np.max(np.abs(audio))
    print(f"Max amplitude detected: {max_amplitude}")
    if max_amplitude < 500:
        print("⚠️  WARNING: This looks like silence. Check your mic is the "
              "correct input device, and that it's not muted.")
    else:
        print("✅ Audio detected — your mic is working.")


def list_input_devices():
    print("\nAvailable input devices:")
    print(sd.query_devices())


if __name__ == "__main__":
    list_input_devices()
    audio = record_audio()
    check_not_silence(audio)
    save_wav(audio, OUTPUT_FILE)
    print(f"\nDone. Play '{OUTPUT_FILE}' in any media player to confirm "
          "it actually captured your voice clearly.")