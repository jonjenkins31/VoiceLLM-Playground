"""Live continuous microphone transcription example for pywhispercpp.

Purpose:
    Listen to the microphone, detect speech with WebRTC VAD, and transcribe
    each spoken phrase with pywhispercpp. This mirrors the realtime streaming
    idea from whisper.cpp/examples/stream while staying Python-first and
    play-button friendly.

How to use:
    1. Edit the configuration variables below this header.
    2. Set INPUT_DEVICE to a device id if the default microphone is wrong.
    3. Press the IDE play button.
    4. Speak into the mic; each completed phrase is printed and optionally
       appended to OUTPUT_FILE.

Best for:
    Continuous live STT, realtime dictation experiments, latency tuning,
    VAD threshold experiments, and microphone device testing.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pywhispercpp.constants as constants
import sounddevice as sd
import webrtcvad

from pywhispercpp_examples.common import build_model, segments_text


# Edit these settings, then press the IDE play button.
MODEL = "base.en"
LANGUAGE = "en"
THREADS = None
INPUT_DEVICE = None
BLOCK_MS = 30
SILENCE_MS = 700
MIN_SPEECH_MS = 450
MAX_SPEECH_MS = 8000
VAD_MODE = 2
OUTPUT_FILE = Path("outputs/stream_transcript.txt")


class MicStreamer:
    """VAD-driven microphone transcription, similar to whisper.cpp/examples/stream."""

    def __init__(
        self,
        *,
        model_name: str,
        language: str,
        input_device: int | None,
        block_ms: int,
        silence_ms: int,
        min_speech_ms: int,
        max_speech_ms: int,
        vad_mode: int,
        n_threads: int | None,
        output_file: Path | None,
    ) -> None:
        self.sample_rate = constants.WHISPER_SAMPLE_RATE
        self.block_ms = block_ms
        self.block_size = int(self.sample_rate * block_ms / 1000)
        self.silence_blocks = max(1, silence_ms // block_ms)
        self.min_blocks = max(1, min_speech_ms // block_ms)
        self.max_blocks = max(self.min_blocks, max_speech_ms // block_ms)
        self.input_device = input_device
        self.vad = webrtcvad.Vad(vad_mode)
        self.audio_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self.model = build_model(
            model_name,
            language=language,
            n_threads=n_threads,
            single_segment=True,
            no_context=True,
        )
        self.output_file = output_file
        self._stop = threading.Event()

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"audio warning: {status}")
        if frames != self.block_size:
            return
        self.audio_queue.put(indata.copy())

    def _flush_phrase(self, chunks: list[np.ndarray]) -> None:
        if not chunks:
            return
        audio = np.concatenate(chunks, axis=0).astype(np.float32).reshape(-1)
        audio = np.concatenate([audio, np.zeros(self.sample_rate // 4, dtype=np.float32)])
        segments = self.model.transcribe(audio)
        text = segments_text(segments)
        if not text:
            return
        print(text, flush=True)
        if self.output_file:
            self.output_file.parent.mkdir(parents=True, exist_ok=True)
            with self.output_file.open("a", encoding="utf-8") as f:
                f.write(text + "\n")

    def _worker(self) -> None:
        chunks: list[np.ndarray] = []
        speech_blocks = 0
        silence_blocks = 0

        while not self._stop.is_set():
            chunk = self.audio_queue.get()
            if chunk is None:
                break

            pcm = (chunk[:, 0] * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
            is_speech = self.vad.is_speech(pcm, self.sample_rate)

            if is_speech:
                chunks.append(chunk)
                speech_blocks += 1
                silence_blocks = 0
            elif chunks:
                silence_blocks += 1

            should_flush = (
                chunks
                and speech_blocks >= self.min_blocks
                and (silence_blocks >= self.silence_blocks or speech_blocks >= self.max_blocks)
            )
            if should_flush:
                self._flush_phrase(chunks)
                chunks = []
                speech_blocks = 0
                silence_blocks = 0

    def start(self) -> None:
        print("Listening. Press Ctrl+C to stop.")
        worker = threading.Thread(target=self._worker, daemon=True)
        worker.start()
        with sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=1,
            dtype="float32",
            device=self.input_device,
            callback=self._callback,
        ):
            try:
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                self._stop.set()
                self.audio_queue.put(None)
                worker.join(timeout=2)
                print("\nStopped.")


def main() -> None:
    MicStreamer(
        model_name=MODEL,
        language=LANGUAGE,
        input_device=INPUT_DEVICE,
        block_ms=BLOCK_MS,
        silence_ms=SILENCE_MS,
        min_speech_ms=MIN_SPEECH_MS,
        max_speech_ms=MAX_SPEECH_MS,
        vad_mode=VAD_MODE,
        n_threads=THREADS,
        output_file=OUTPUT_FILE,
    ).start()


if __name__ == "__main__":
    main()
