"""
test_tts.py
-----------
Standalone test for Text-to-Speech using edge-tts.
This will test generating spoken audio from text and playing it back.

Run with: python test_tts.py

Requires: 
  pip install edge-tts (already in requirements.txt)
  pip install pygame (used for simple and reliable MP3 playback on Windows)
"""

import asyncio
import os
import sys
# pyrefly: ignore [missing-import]
import pygame
import edge_tts

# A good English voice from Edge TTS
# You can see more by running `edge-tts --list-voices` in terminal
#
# Voice Suggestions:
# - en-US-GuyNeural (Male, US, natural and clear - default)
# - en-US-AriaNeural (Female, US, standard assistant voice)
# - en-US-JennyNeural (Female, US, very friendly/casual)
# - en-US-MichelleNeural (Female, US, professional)
# - en-GB-SoniaNeural (Female, UK, British accent)
# - en-AU-NatashaNeural (Female, Australia, Australian accent)
VOICE = "en-GB-SoniaNeural"
OUTPUT_FILE = "temp_tts_output.mp3"


async def generate_audio(text: str, voice: str, output_path: str):
    print(f"Generating audio for: '{text}'...")
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)
    print("Audio generated successfully.")


def play_audio(file_path: str):
    print("Playing audio...")
    # Initialize the pygame mixer
    pygame.mixer.init()
    pygame.mixer.music.load(file_path)
    pygame.mixer.music.play()
    
    # Keep the script running while the audio plays
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)
        
    # Unload the file so we can delete it later
    pygame.mixer.music.unload()
    pygame.mixer.quit()
    print("Playback finished.")


def main():
    # Allow passing custom text from the command line, otherwise use default
    if len(sys.argv) > 1:
        test_phrase = " ".join(sys.argv[1:])
    else:
        test_phrase = "Hello sir! I am Jarvis, your personal AI assistant. All systems are currently online and functioning normally."
    
    # 1. Generate the audio file
    asyncio.run(generate_audio(test_phrase, VOICE, OUTPUT_FILE))
    
    # 2. Play the audio file
    play_audio(OUTPUT_FILE)
    
    # 3. Cleanup the temporary MP3 file
    if os.path.exists(OUTPUT_FILE):
        try:
            os.remove(OUTPUT_FILE)
        except Exception as e:
            print(f"Note: Could not delete temp file: {e}")


if __name__ == "__main__":
    print("Starting TTS test...")
    main()
