import asyncio
import os
# pyrefly: ignore [missing-import]
import pygame
import edge_tts

TTS_VOICE = "en-GB-SoniaNeural"
TTS_OUTPUT_FILE = "temp_tts_output.mp3"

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

import threading

def _run_tts_async(text, voice, output_path):
    # This runs in a clean thread so it doesn't conflict with Playwright's event loop
    new_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(new_loop)
    new_loop.run_until_complete(generate_audio(text, voice, output_path))
    new_loop.close()

def speak(text: str):
    # Clean markdown from the answer before speaking it
    spoken_answer = text.replace('*', '').replace('#', '').replace('_', '')
    try:
        thread = threading.Thread(target=_run_tts_async, args=(spoken_answer, TTS_VOICE, TTS_OUTPUT_FILE))
        thread.start()
        thread.join()
        play_audio(TTS_OUTPUT_FILE)
    except Exception as e:
        print(f"\n⚠️ TTS Error: {e}\n")
    finally:
        if os.path.exists(TTS_OUTPUT_FILE):
            try:
                os.remove(TTS_OUTPUT_FILE)
            except:
                pass
