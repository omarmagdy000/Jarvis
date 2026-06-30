"""
test_brain.py
-------------
Standalone test: confirms Ollama responds correctly when called from
Python code (not just the terminal). No mic, no wake word — just a
hardcoded text input and a printed text output.

Run with: python test_brain.py

Requires: pip install ollama (already in requirements.txt)
Requires: Ollama running in the background (check system tray) and
the model already pulled, e.g. `ollama pull llama3.2:1b`
"""

import ollama

MODEL_NAME = "llama3.2:1b"  # swap to "phi4-mini" or whichever model you're using


def ask_brain(user_text: str) -> str:
    """Sends a message to the local LLM and returns its text response."""
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are Jarvis, a helpful voice assistant. "
                            "Keep answers short and conversational, since "
                            "they will be spoken out loud.",
            },
            {"role": "user", "content": user_text},
        ],
    )
    return response["message"]["content"]


if __name__ == "__main__":
    test_questions = [
        "What's the capital of Egypt?",
        "What's 12 times 7?",
        "Tell me one fun fact about space.",
    ]

    for question in test_questions:
        print(f"\nYou: {question}")
        answer = ask_brain(question)
        print(f"Jarvis: {answer}")

    print("\n✅ If you saw three sensible answers above, your brain.py "
          "foundation is working correctly.")