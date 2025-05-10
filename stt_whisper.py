import whisper

class WhisperSTT:
    def __init__(self, model_name="base"):
        print("[STT] Loading Whisper model...")
        self.model = whisper.load_model(model_name)
        print("[STT] Ready.")

    def transcribe(self, audio_path):
        result = self.model.transcribe(audio_path, fp16=False)
        return result["text"].strip()