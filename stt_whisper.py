import whisper
import numpy as np

class WhisperSTT:
    def __init__(self, model_name="base"):
        self.model = whisper.load_model(model_name)

    def transcribe(self, audio, sample_rate=16000):
        if isinstance(audio, np.ndarray):
            audio = whisper.pad_or_trim(audio)
            result = self.model.transcribe(audio, language='en', fp16=False)
            return result.get("text", "").strip()
        return ""