from audio_recorder import record_audio
from stt_whisper import WhisperSTT
from tts_coqui import CoquiTTS

# Init
stt = WhisperSTT()
tts = CoquiTTS()

print("\n🤖 Mocking Agent Ready! (say 'exit' to quit)\n")

while True:
    audio_data = record_audio(duration=4)
    text = stt.transcribe(audio_data)

    if not text:
        print("🤔 Didn't catch that.")
        continue

    print(f"👂 You said: {text}")
    if "stop" in text.lower():
        tts.speak("Fine. Be that way.")
        break

    response = f"{text}, huh? That's what you're going with?"
    print(f"🗣️ Responding: {response}")
    tts.speak(response)