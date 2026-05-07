import whisper

class WhisperSTT:
    def __init__(self, model_name="base", sample_rate=44100):
        self.model = whisper.load_model(model_name)
        self.sample_rate = sample_rate

    def transcribe_audio(self, audio_path):
        try:
            result = self.model.transcribe(audio_path, fp16=False)
            return result["text"]
        except Exception as e:
            print(f"[ERROR] Transcription failed: {e}")
            return None