import time
import sounddevice as sd
import numpy as np

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280
COOLDOWN_SECONDS = 2.0
EXCLUDED_NAME_KEYWORDS = ["stereo mix", "sound mapper", "primary sound"]

# --- Silence detection (VAD) settings ---
SILENCE_THRESHOLD = 1500       # volume below this counts as silence
SILENCE_DURATION = 1.5         # seconds of silence that means "done talking"
MAX_RECORDING_SECONDS = 20     # hard safety cap, just in case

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
    spoken.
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
