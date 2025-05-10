from TTS.api import TTS
import sounddevice as sd

class CoquiTTS:
    def __init__(self, model_name="tts_models/en/ljspeech/vits"):
        self.tts = TTS(model_name)

    def speak(self, text):
        # Generate audio to a NumPy array directly
        waveform = self.tts.tts(text=text)
        sample_rate = self.tts.synthesizer.output_sample_rate

        # Play audio using sounddevice
        sd.play(waveform, samplerate=sample_rate)
        sd.wait()