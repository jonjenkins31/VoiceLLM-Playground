# tts_agent.py
import os
os.environ["TTS_HOME"] = os.path.join(os.path.dirname(__file__), "models")


from TTS.api import TTS
import os
import tempfile
import subprocess

class TextToSpeechAgent:
    def __init__(self, model_name="tts_models/en/vctk/vits", use_gpu=False, async_playback=False):
        from TTS.api import TTS
        self.tts = TTS(model_name=model_name, progress_bar=False, gpu=use_gpu)
        self.async_playback = async_playback

    def speak_with_male_voice(self, text: str):
        self._speak(text, speaker="p251")

    def speak_with_female_voice(self, text: str):
        self._speak(text, speaker="p225")

    # Add more here later
    # def speak_with_trump_voice(self, text: str):
    #     self._speak(text, speaker="custom_trump_model")

    def _speak(self, text: str, speaker: str = None):
        if self.tts.is_multi_speaker and speaker:
            self.tts.tts_to_file(text=text, speaker=speaker, file_path="output.wav")
        else:
            self.tts.tts_to_file(text=text, file_path="output.wav")

        import sounddevice as sd
        import soundfile as sf
        data, fs = sf.read("output.wav", dtype='float32')
        sd.play(data, fs)
        sd.wait()
        
    def list_available_voices(self):
        if self.tts.is_multi_speaker:
            print("🔊 Available voices:")
            for name in self.tts.speakers:
                print("-", name)
        else:
            print("⚠️ This model does not support multiple speakers.")
            
            
class SpanishTextToSpeechAgent:
    def __init__(self, use_gpu=False):
        from TTS.api import TTS
        self.tts = TTS(
            model_name="tts_models/multilingual/multi-dataset/xtts_v2",
            progress_bar=False,
            gpu=use_gpu
        )

        # Default Spanish speaker names (replace if needed)
        self.male_voice = "es_m_0"
        self.female_voice = "es_f_0"

    def speak_male(self, text: str):
        self._speak(text, speaker=self.male_voice)

    def speak_female(self, text: str):
        self._speak(text, speaker=self.female_voice)

    def _speak(self, text: str, speaker: str):
        self.tts.tts_to_file(text=text, speaker=speaker, language="es", file_path="output.wav")

        import sounddevice as sd
        import soundfile as sf
        data, fs = sf.read("output.wav", dtype='float32')
        sd.play(data, fs)
        sd.wait()

    def list_available_speakers(self):
        print("🔊 Available XTTS speakers:")
        for speaker in self.tts.speakers:
            print("-", speaker)