"""PySide GUI for live VAD microphone transcription.

Purpose:
    Provide a graphical live STT experiment with microphone capture,
    WebRTC VAD, volume display, start/stop controls, and a transcript log.

How to use:
    Edit the play-button settings below, then press the IDE play button.

Best for:
    Interactive live transcription experiments where a GUI is easier than
    terminal output.
"""

import sys
import numpy as np
import queue
import threading
import time
import sounddevice as sd
import webrtcvad
from pywhispercpp.model import Model
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton, QTextEdit,
    QLabel, QProgressBar, QHBoxLayout, QFileDialog
)
from PySide6.QtCore import QTimer
from PySide6.QtGui import QTextOption
import difflib


# Play-button settings
MODEL = "medium.en"
N_THREADS = 4
VAD_MODE = 2
WINDOW_TITLE = "Whisper.cpp Live STT"
WINDOW_SIZE = (600, 540)
SAMPLE_RATE = 16000
BLOCK_MS = 30
SILENCE_MS = 700
MIN_SPEECH_MS = 450
MAX_SPEECH_MS = 8000
POST_PADDING_MS = 250
INPUT_DEVICE = None


class RealtimeWhisperApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(*WINDOW_SIZE)

        self.model = Model(MODEL, n_threads=N_THREADS)
        self.running = False
        self.audio_queue = queue.Queue()
        self.transcript_log = []
        self.last_text = ""
        self.current_volume = 0
        self.live_status = "idle"
        self.live_seconds = 0.0

        self.vad = webrtcvad.Vad(VAD_MODE)
        self.block_size = int(SAMPLE_RATE * BLOCK_MS / 1000)
        self.silence_blocks = max(1, SILENCE_MS // BLOCK_MS)
        self.min_speech_blocks = max(1, MIN_SPEECH_MS // BLOCK_MS)
        self.max_speech_blocks = max(self.min_speech_blocks, MAX_SPEECH_MS // BLOCK_MS)

        self.init_ui()
        self.timer = QTimer()
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.update_gui)
        self.timer.start()

    def init_ui(self):
        layout = QVBoxLayout()

        self.status_label = QLabel("🔴 Not Listening")
        self.volume_meter = QProgressBar()
        self.volume_meter.setRange(0, 100)
        self.volume_meter.setTextVisible(False)

        self.partial_label = QLabel("📝 Live:")
        self.partial_label.setStyleSheet("font-style: italic; color: #666;")
        self.partial_label.setWordWrap(True)

        self.transcript_box = QTextEdit()
        self.transcript_box.setReadOnly(True)
        self.transcript_box.setWordWrapMode(QTextOption.WordWrap)
        self.transcript_box.setStyleSheet("font-family: Arial; font-size: 14px;")

        self.button_start = QPushButton("▶️ Start")
        self.button_stop = QPushButton("⏹️ Stop")
        self.button_clear = QPushButton("🧹 Clear")
        self.button_save = QPushButton("💾 Save")

        self.button_start.clicked.connect(self.start)
        self.button_stop.clicked.connect(self.stop)
        self.button_clear.clicked.connect(self.clear)
        self.button_save.clicked.connect(self.save_transcript)

        button_row = QHBoxLayout()
        button_row.addWidget(self.button_start)
        button_row.addWidget(self.button_stop)
        button_row.addWidget(self.button_clear)
        button_row.addWidget(self.button_save)

        layout.addWidget(self.status_label)
        layout.addWidget(self.volume_meter)
        layout.addWidget(self.transcript_box)
        layout.addWidget(self.partial_label)
        layout.addLayout(button_row)
        self.setLayout(layout)

    def update_gui(self):
        self.status_label.setText("🟢 Listening" if self.running else "🔴 Not Listening")
        self.volume_meter.setValue(min(int(self.current_volume * 100), 100))
        if self.running:
            if self.live_status == "capturing":
                self.partial_label.setText(f"📝 Live: capturing speech... {self.live_seconds:.1f}s")
            elif self.live_status == "transcribing":
                self.partial_label.setText("📝 Live: transcribing...")
            elif self.live_status == "waiting":
                self.partial_label.setText("📝 Live: listening for speech...")

    def start(self):
        if self.running:
            return
        self.running = True
        self.transcript_log.clear()
        self.live_status = "waiting"
        self.live_seconds = 0.0
        while not self.audio_queue.empty():
            self.audio_queue.get_nowait()
        threading.Thread(target=self.listen_loop, daemon=True).start()
        threading.Thread(target=self.transcribe_loop, daemon=True).start()

    def stop(self):
        self.running = False
        self.live_status = "idle"
        self.live_seconds = 0.0

    def clear(self):
        self.transcript_box.clear()
        self.partial_label.setText("📝 Live:")
        self.transcript_log.clear()
        self.last_text = ""
        self.live_status = "waiting" if self.running else "idle"
        self.live_seconds = 0.0

    def save_transcript(self):
        if not self.transcript_log:
            return
        filename, _ = QFileDialog.getSaveFileName(self, "Save Transcript", "transcript.txt", "Text Files (*.txt)")
        if filename:
            with open(filename, "w", encoding="utf-8") as f:
                f.write("\n".join(self.transcript_log))

    def vad_check(self, audio):
        pcm_audio = (audio * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        return self.vad.is_speech(pcm_audio, sample_rate=SAMPLE_RATE)

    def listen_loop(self):
        def callback(indata, frames, time_info, status):
            if status:
                print(f"[Audio Status] {status}")
            self.current_volume = min(np.linalg.norm(indata), 1.0)
            if frames == self.block_size:
                self.audio_queue.put(indata.copy())

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='float32',
            blocksize=self.block_size,
            device=INPUT_DEVICE,
            callback=callback,
        ):
            while self.running:
                sd.sleep(100)

    def transcribe_loop(self):
        chunks = []
        speech_blocks = 0
        silence_blocks = 0
        in_speech = False

        while self.running:
            try:
                chunk = self.audio_queue.get(timeout=1)
                frame = chunk[:, 0].astype(np.float32)
                is_speech = self.vad_check(frame)

                if is_speech:
                    in_speech = True
                    chunks.append(chunk)
                    speech_blocks += 1
                    silence_blocks = 0
                    self.live_status = "capturing"
                    self.live_seconds = speech_blocks * BLOCK_MS / 1000
                elif in_speech:
                    chunks.append(chunk)
                    silence_blocks += 1
                    self.live_status = "capturing"
                    self.live_seconds = speech_blocks * BLOCK_MS / 1000
                else:
                    self.live_status = "waiting"
                    self.live_seconds = 0.0

                phrase_ready = (
                    in_speech
                    and speech_blocks >= self.min_speech_blocks
                    and (silence_blocks >= self.silence_blocks or speech_blocks >= self.max_speech_blocks)
                )

                if not phrase_ready:
                    continue

                audio = np.concatenate(chunks, axis=0).astype(np.float32).reshape(-1)
                padding = np.zeros(int(SAMPLE_RATE * POST_PADDING_MS / 1000), dtype=np.float32)
                audio = np.concatenate([audio, padding])

                chunks = []
                speech_blocks = 0
                silence_blocks = 0
                in_speech = False

                if audio.size < int(SAMPLE_RATE * MIN_SPEECH_MS / 1000):
                    continue

                self.live_status = "transcribing"
                segments = self.model.transcribe(audio)
                any_text = False
                for seg in segments:
                    text = seg.text.strip()
                    if text and not self.is_duplicate(text):
                        any_text = True
                        self.transcript_log.append(text)
                        self.last_text = text
                        self.transcript_box.append(text + "\n")
                self.live_status = "waiting"
                self.live_seconds = 0.0
                if any_text:
                    self.partial_label.setText("📝 Live: listening for speech...")
            except Exception as e:
                print(f"[Error] {type(e).__name__}: {e}")
                self.live_status = "waiting"
                self.live_seconds = 0.0

    def is_duplicate(self, new_text):
        if not self.last_text:
            return False
        ratio = difflib.SequenceMatcher(None, self.last_text, new_text).ratio()
        return ratio > 0.95  # Consider duplicate if 95% match


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = RealtimeWhisperApp()
    win.show()
    sys.exit(app.exec())
