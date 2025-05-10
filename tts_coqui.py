from TTS.api import TTS
import os

class CoquiTTS:
    def __init__(self, model_name="tts_models/en/ljspeech/vits", use_gpu=False):
        print("[TTS] Loading Coqui VITS model...")
        self.tts = TTS(model_name=model_name, progress_bar=False, gpu=use_gpu)
        print("[TTS] Ready.")

    def speak(self, text, output_path="response.wav"):
        self.tts.tts_to_file(text, file_path=output_path)
        os.system(f"afplay {output_path}")  # macOS-only audio playback