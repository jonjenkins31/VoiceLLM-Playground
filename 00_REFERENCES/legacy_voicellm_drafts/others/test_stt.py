# test_stt.py

from stt_agent import SpeechToTextAgent

# Create the speech-to-text agent
agent = SpeechToTextAgent(
    whisper_path="whisper.cpp",                      # Path to whisper.cpp folder
    model="models/ggml-tiny.en.bin",                 # Model path relative to whisper.cpp
    duration=5                                       # Duration to record in seconds
)

# Run transcription
text = agent.transcribe()

# Output result
print("\n[STT Result]")
print(text)