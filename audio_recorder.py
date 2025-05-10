import sounddevice as sd
import numpy as np

def record_audio(duration=4, sample_rate=16000):
    print("🎙️ Listening...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
    sd.wait()
    return audio.flatten()