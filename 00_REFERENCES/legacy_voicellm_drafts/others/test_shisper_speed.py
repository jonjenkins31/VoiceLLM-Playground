import time
from stt_whisper_realtime import WhisperSTT

# Initialize with 'tiny', 'base', 'small', 'medium', or 'large'
stt_agent = WhisperSTT(model_name="base", sample_rate=44100)

# Replace with your own .wav file
audio_file = "audio.wav"

print(f"[TEST] Transcribing: {audio_file}")
start_time = time.time()

transcribed_text = stt_agent.transcribe_audio(audio_file)

elapsed_time = time.time() - start_time

print("\n[RESULT]")
print("Transcription:", transcribed_text.strip() if transcribed_text else "[None]")
print(f"Elapsed Time: {elapsed_time:.2f} seconds")
