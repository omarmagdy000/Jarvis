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
