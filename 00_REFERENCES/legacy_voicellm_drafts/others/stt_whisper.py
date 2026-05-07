import time
from stt_whisper_realtime import WhisperSTT

# Load Whisper model (you can change "base" to "tiny", "small", etc.)
stt_agent = WhisperSTT(model_name="base", sample_rate=44100)

# Audio file to test
audio_file = "audio.wav"  # Replace with your own .wav file

print(f"[TEST] Transcribing: {audio_file}")
start_time = time.time()

# Transcribe and time it
transcribed_text = stt_agent.transcribe_audio(audio_file)

elapsed_time = time.time() - start_time

# Output result
print("\n[RESULT]")
print("Transcription:", transcribed_text.strip() if transcribed_text else "[Failed]")
print(f"Elapsed Time: {elapsed_time:.2f} seconds")