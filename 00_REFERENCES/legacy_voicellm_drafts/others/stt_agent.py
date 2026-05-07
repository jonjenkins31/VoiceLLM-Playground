import os
import subprocess
import tempfile

class SpeechToTextAgent:
    def __init__(self, whisper_path="whisper.cpp", model="models/ggml-tiny.en.bin", duration=5):
        self.whisper_path = whisper_path
        self.model = model
        self.duration = duration
        self.whisper_exec = os.path.abspath(os.path.join(self.whisper_path, "build", "bin", "whisper-cli"))
        self.model_path = os.path.abspath(os.path.join(self.whisper_path, self.model))

        if not os.path.isfile(self.whisper_exec):
            raise FileNotFoundError(f"[ERROR] whisper-cli not found at: {self.whisper_exec}")
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"[ERROR] Model not found at: {self.model_path}")

    def transcribe(self):
        print("[STT] Listening...")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = tmp.name

        os.system(f"sox -d -c 1 -r 16000 -b 16 {wav_path} trim 0 {self.duration}")

        result = subprocess.run([
            self.whisper_exec,
            "-m", self.model_path,
            "-f", wav_path,
            "--output-txt",
            "--language", "en"
        ], cwd=self.whisper_path, capture_output=True, text=True)

        print("[DEBUG] stdout:", result.stdout.strip())
        print("[DEBUG] stderr:", result.stderr.strip())

        # Get expected output path from Whisper
        txt_path = os.path.splitext(wav_path)[0] + ".txt"

        # Handle relocated file (whisper.cpp may save outside cwd)
        if not os.path.exists(txt_path):
            txt_path = os.path.join(self.whisper_path, os.path.basename(txt_path))

        if os.path.exists(txt_path):
            with open(txt_path, "r") as f:
                transcript = f.read().strip()
            os.remove(txt_path)
        else:
            transcript = "[STT] Transcription failed."

        os.remove(wav_path)
        return transcript