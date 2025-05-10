from audio_recorder import record_audio
from stt_whisper import WhisperSTT
from tts_coqui import CoquiTTS

AUDIO_FILE = "temp_audio.wav"

# Initialize agents
stt = WhisperSTT(model_name="base")
tts = CoquiTTS()

print("\n🤖 Mocking Agent Ready! (Say something... or say 'exit' to quit.)")

while True:
    # Record input
    record_audio(filename=AUDIO_FILE, duration=4)
    text = stt.transcribe(AUDIO_FILE)

    if not text:
        print("🤔 Didn't catch that.")
        continue

    print(f"👂 You said: {text}")

    # Exit condition
    if "exit" in text.lower() or "quit" in text.lower():
        print("👋 Exiting. Bye!")
        tts.speak("Alright, I'm done. Goodbye!")
        break

    # Mocking response
    response = f"{text}, huh? That's what you're going with?"
    print(f"🗣️ Responding: {response}")
    tts.speak(response)