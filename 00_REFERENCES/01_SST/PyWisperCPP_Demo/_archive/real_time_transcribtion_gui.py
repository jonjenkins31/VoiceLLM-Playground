import sys
import queue
import numpy as np
import sounddevice as sd
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget, QTextEdit
from PySide6.QtCore import QTimer
from pywhispercpp.model import Model

# --- Config ---
MODEL_PATH = "medium.en"  # Path to the Whisper model
SAMPLE_RATE = 16000
BLOCK_DURATION = 0.5  # seconds
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)
BUFFER_DURATION = 10  # seconds
BUFFER_SIZE = int(SAMPLE_RATE * BUFFER_DURATION)

# --- Audio Queue and Buffers ---
audio_queue = queue.Queue()
rolling_buffer = np.zeros(BUFFER_SIZE, dtype=np.float32)

# --- Init model ---
model = Model(MODEL_PATH, n_threads=4)

# --- GUI App ---
class TranscriptionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()
        self.final_transcript = ""

        # Start a timer for checking queue updates
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_transcript)
        self.timer.start(1000)  # Every 1 second

    def init_ui(self):
        self.setWindowTitle("Real-Time Transcription (pywhispercpp)")
        layout = QVBoxLayout()

        self.output_text = QTextEdit()
        self.output_text.setReadOnly(True)
        layout.addWidget(QLabel("Transcript:"))
        layout.addWidget(self.output_text)

        self.setLayout(layout)

    def update_transcript(self):
        try:
            while not audio_queue.empty():
                segment_text = audio_queue.get_nowait()
                self.final_transcript += segment_text + "\n"
            self.output_text.setPlainText(self.final_transcript)
        except queue.Empty:
            pass

# --- Audio Callback ---
def audio_callback(indata, frames, time_info, status):
    global rolling_buffer
    if status:
        print(status, file=sys.stderr)

    # Convert int16 input to float32
    audio_float = indata[:, 0].astype(np.float32)

    # Shift and append
    rolling_buffer = np.roll(rolling_buffer, -len(audio_float))
    rolling_buffer[-len(audio_float):] = audio_float

# --- Transcription Loop ---
def transcribe_loop():
    while True:
        sd.sleep(int(BLOCK_DURATION * 1000))  # Wait for audio to fill

        # Clone buffer to avoid mutation while processing
        audio_clone = rolling_buffer.copy()
        try:
            segments = model.transcribe(audio_clone, language="en")
            result = "".join(s.text for s in segments).strip()
            if result:
                audio_queue.put(result)
        except Exception as e:
            print(f"Transcription error: {e}")

# --- Main ---
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TranscriptionApp()
    window.resize(600, 400)
    window.show()

    # Start audio input
    stream = sd.InputStream(
        channels=1,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        callback=audio_callback,
        dtype='int16'
    )
    stream.start()

    # Start transcription in background
    import threading
    transcription_thread = threading.Thread(target=transcribe_loop, daemon=True)
    transcription_thread.start()

    sys.exit(app.exec())