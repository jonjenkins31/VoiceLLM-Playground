#!/usr/bin/env python3
"""Live Faster-Whisper microphone transcription using WebRTC VAD.

Purpose:
    Capture microphone input, detect speech with WebRTC VAD, and transcribe
    completed speech segments with Faster-Whisper.

How to use:
    Edit the play-button settings below, then run this file.

Best for:
    Comparing live microphone buffering and latency against the existing
    pywhispercpp VAD microphone examples.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import sounddevice as sd
import webrtcvad

from faster_whisper_examples.common import build_model, transcribe_text, warm_model


# Play-button settings.
MODEL = "distil-large-v3"       # Use "large-v3" for quality, "base.en" for quick smoke tests.
DEVICE = "auto"
COMPUTE_TYPE = "int8_float16"   # Try "int8" if CTranslate2 rejects this on CPU.
LANGUAGE = "en"
INPUT_DEVICE = None

SAMPLE_RATE = 16000
BLOCK_MS = 30
VAD_MODE = 2
PRE_ROLL_MS = 240
SILENCE_MS = 700
MIN_SPEECH_MS = 400
MAX_SPEECH_MS = 8000
POST_PADDING_MS = 250


class LiveFasterWhisper:
    def __init__(self) -> None:
        self.block_size = SAMPLE_RATE * BLOCK_MS // 1000
        self.silence_blocks = max(1, SILENCE_MS // BLOCK_MS)
        self.min_speech_blocks = max(1, MIN_SPEECH_MS // BLOCK_MS)
        self.max_speech_blocks = max(self.min_speech_blocks, MAX_SPEECH_MS // BLOCK_MS)
        self.pre_roll_blocks = max(0, PRE_ROLL_MS // BLOCK_MS)
        self.post_pad_samples = int(SAMPLE_RATE * POST_PADDING_MS / 1000)

        self.audio_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self.phrase_queue: queue.Queue[list[np.ndarray] | None] = queue.Queue()
        self.stop_event = threading.Event()
        self.vad = webrtcvad.Vad(VAD_MODE)

        print(f"Loading Faster-Whisper model: {MODEL} ({COMPUTE_TYPE})")
        self.model = build_model(MODEL, device=DEVICE, compute_type=COMPUTE_TYPE)
        warm_model(self.model, language=LANGUAGE)

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"audio warning: {status}", file=sys.stderr)
        if frames == self.block_size:
            self.audio_queue.put(indata.copy())

    def _is_speech(self, chunk: np.ndarray) -> bool:
        pcm = (chunk[:, 0] * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        return self.vad.is_speech(pcm, SAMPLE_RATE)

    def _chunks_to_audio(self, chunks: list[np.ndarray]) -> np.ndarray:
        audio = np.concatenate(chunks, axis=0).astype(np.float32).reshape(-1)
        padding = np.zeros(self.post_pad_samples, dtype=np.float32)
        return np.concatenate([audio, padding])

    def _transcribe_phrase(self, chunks: list[np.ndarray]) -> None:
        audio = self._chunks_to_audio(chunks)
        start = time.perf_counter()
        text = transcribe_text(
            self.model,
            audio,
            language=LANGUAGE,
            vad_filter=False,  # WebRTC VAD already did phrase segmentation.
            condition_on_previous_text=False,
        )
        elapsed = time.perf_counter() - start
        if text:
            print(f"transcript: {text} ({elapsed:.2f}s)")

    def _phrase_worker(self) -> None:
        while not self.stop_event.is_set():
            chunks = self.phrase_queue.get()
            if chunks is None:
                break
            self._transcribe_phrase(chunks)

    def _vad_worker(self) -> None:
        pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_blocks)
        speech_chunks: list[np.ndarray] = []
        speech_blocks = 0
        silence_blocks = 0
        in_speech = False

        while not self.stop_event.is_set():
            chunk = self.audio_queue.get()
            if chunk is None:
                break

            is_speech = self._is_speech(chunk)
            if is_speech:
                if not in_speech:
                    speech_chunks = list(pre_roll)
                    in_speech = True
                    speech_blocks = len(speech_chunks)
                    silence_blocks = 0
                speech_chunks.append(chunk)
                speech_blocks += 1
                silence_blocks = 0
            elif in_speech:
                speech_chunks.append(chunk)
                silence_blocks += 1
            else:
                pre_roll.append(chunk)

            phrase_complete = (
                in_speech
                and speech_blocks >= self.min_speech_blocks
                and (silence_blocks >= self.silence_blocks or speech_blocks >= self.max_speech_blocks)
            )
            if phrase_complete:
                self.phrase_queue.put(speech_chunks)
                speech_chunks = []
                speech_blocks = 0
                silence_blocks = 0
                in_speech = False
                pre_roll.clear()

    def start(self) -> None:
        print("Faster-Whisper live transcription is running. Press Ctrl+C to stop.\n")
        vad_thread = threading.Thread(target=self._vad_worker, daemon=True)
        phrase_thread = threading.Thread(target=self._phrase_worker, daemon=True)
        vad_thread.start()
        phrase_thread.start()

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=self.block_size,
            channels=1,
            dtype="float32",
            device=INPUT_DEVICE,
            callback=self._audio_callback,
        ):
            try:
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                self.stop_event.set()
                self.audio_queue.put(None)
                self.phrase_queue.put(None)
                vad_thread.join(timeout=2)
                phrase_thread.join(timeout=2)
                print("\nStopped.")


def main() -> None:
    LiveFasterWhisper().start()


if __name__ == "__main__":
    main()
