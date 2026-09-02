"""Continuous dry-run voice command listener.

Purpose:
    Listen continuously like a local assistant, but stop just before the LLM
    call. The pipeline is intentionally staged:

    1. WebRTC VAD watches the microphone cheaply.
    2. pywhispercpp transcribes completed speech segments.
    3. Wake phrase / directed-command detection decides whether to respond.
    4. The cleaned command is printed and logged instead of sent to an LLM.

How to use:
    1. Edit the settings below.
    2. Press the IDE play button.
    3. Say something like: "okay whisper, summarize what I just said."

Best for:
    Testing wake phrase, segmentation, transcription, and command extraction
    before connecting the pipeline to an LLM.
"""

from __future__ import annotations

import json
import queue
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pywhispercpp.constants as constants
import sounddevice as sd
import webrtcvad

from pywhispercpp_examples.common import build_model, segments_text


# ---------------------------------------------------------------------------
# Play-button settings
# ---------------------------------------------------------------------------

# STT models. Keep MODEL_FAST small for responsiveness.
MODEL_FAST = "base.en"
MODEL_ACCURATE = "medium.en"
USE_SECOND_PASS_FOR_DIRECTED_COMMANDS = True
PRELOAD_ACCURATE_MODEL = True

LANGUAGE = "en"
THREADS = None
INPUT_DEVICE = None

# VAD and segmentation.
BLOCK_MS = 30
VAD_MODE = 2
PRE_ROLL_MS = 240
SILENCE_MS = 700
MIN_SPEECH_MS = 400
MAX_SPEECH_MS = 8000
POST_PADDING_MS = 250

# Directed-command detection.
WAKE_PHRASES = [
    "okay whisper",
    "ok whisper",
    "hey whisper",
    "whisper",
]
ASSISTANT_NAMES = [
    "whisper",
    "assistant",
    "computer",
]
REQUIRE_WAKE_OR_NAME = True
ALLOW_NATURAL_DIRECT_COMMANDS_WITHOUT_WAKE = False
NATURAL_DIRECT_PATTERNS = [
    r"^(can you|could you|would you|please)\b",
    r"^(tell me|show me|explain|summarize|search for)\b",
]

# Dry-run output. This file intentionally does not call an LLM.
OUTPUT_LOG = Path("outputs/dry_run_voice_commands.jsonl")


def clean_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()


def compact_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def remove_wake_phrase(text: str) -> str:
    cleaned = clean_text(text)
    for phrase in sorted(WAKE_PHRASES + ASSISTANT_NAMES, key=len, reverse=True):
        phrase_clean = clean_text(phrase)
        if cleaned.startswith(phrase_clean):
            cleaned = cleaned[len(phrase_clean):].strip(" ,.:;-")
            break
        cleaned = cleaned.replace(f" {phrase_clean} ", " ")
    return compact_spaces(cleaned) or text.strip()


def directed_command_text(transcript: str) -> str | None:
    cleaned = clean_text(transcript)
    if not cleaned:
        return None

    has_wake = any(clean_text(phrase) in cleaned for phrase in WAKE_PHRASES)
    starts_with_name = any(cleaned.startswith(clean_text(name)) for name in ASSISTANT_NAMES)
    natural_direct = any(re.search(pattern, cleaned) for pattern in NATURAL_DIRECT_PATTERNS)

    if has_wake or starts_with_name:
        return remove_wake_phrase(transcript)

    if ALLOW_NATURAL_DIRECT_COMMANDS_WITHOUT_WAKE and natural_direct:
        return transcript.strip()

    if not REQUIRE_WAKE_OR_NAME and natural_direct:
        return transcript.strip()

    return None


class ContinuousCommandListener:
    def __init__(self) -> None:
        self.sample_rate = constants.WHISPER_SAMPLE_RATE
        self.block_size = int(self.sample_rate * BLOCK_MS / 1000)
        self.silence_blocks = max(1, SILENCE_MS // BLOCK_MS)
        self.min_speech_blocks = max(1, MIN_SPEECH_MS // BLOCK_MS)
        self.max_speech_blocks = max(self.min_speech_blocks, MAX_SPEECH_MS // BLOCK_MS)
        self.pre_roll_blocks = max(0, PRE_ROLL_MS // BLOCK_MS)

        self.audio_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self.phrase_queue: queue.Queue[list[np.ndarray] | None] = queue.Queue()
        self.stop_event = threading.Event()
        self.vad = webrtcvad.Vad(VAD_MODE)

        print(f"Loading fast STT model: {MODEL_FAST}")
        self.fast_model = build_model(
            MODEL_FAST,
            language=LANGUAGE,
            n_threads=THREADS,
            single_segment=True,
            no_context=True,
        )

        self.accurate_model = None
        if USE_SECOND_PASS_FOR_DIRECTED_COMMANDS and PRELOAD_ACCURATE_MODEL:
            self.accurate_model = self._load_accurate_model()

    def _load_accurate_model(self):
        if MODEL_ACCURATE == MODEL_FAST:
            return self.fast_model
        print(f"Loading accurate STT model: {MODEL_ACCURATE}")
        return build_model(
            MODEL_ACCURATE,
            language=LANGUAGE,
            n_threads=THREADS,
            single_segment=True,
            no_context=True,
        )

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"audio warning: {status}")
        if frames == self.block_size:
            self.audio_queue.put(indata.copy())

    def _is_speech(self, chunk: np.ndarray) -> bool:
        pcm = (chunk[:, 0] * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        return self.vad.is_speech(pcm, self.sample_rate)

    def _chunks_to_audio(self, chunks: list[np.ndarray]) -> np.ndarray:
        audio = np.concatenate(chunks, axis=0).astype(np.float32).reshape(-1)
        padding = np.zeros(int(self.sample_rate * POST_PADDING_MS / 1000), dtype=np.float32)
        return np.concatenate([audio, padding])

    def _transcribe_fast(self, audio: np.ndarray) -> str:
        return segments_text(self.fast_model.transcribe(audio))

    def _transcribe_accurate(self, audio: np.ndarray) -> str:
        if not USE_SECOND_PASS_FOR_DIRECTED_COMMANDS:
            return self._transcribe_fast(audio)
        if self.accurate_model is None:
            self.accurate_model = self._load_accurate_model()
        return segments_text(self.accurate_model.transcribe(audio))

    def _log_command(self, transcript: str, command: str) -> None:
        if not OUTPUT_LOG:
            return
        OUTPUT_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "transcript": transcript,
            "command": command,
            "submitted_to_llm": False,
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with OUTPUT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    def _handle_phrase(self, chunks: list[np.ndarray]) -> None:
        audio = self._chunks_to_audio(chunks)
        transcript = self._transcribe_fast(audio)
        if not transcript:
            return

        print(f"\nheard: {transcript}")
        command = directed_command_text(transcript)
        if not command:
            print("ignored: not directed at assistant")
            return

        if USE_SECOND_PASS_FOR_DIRECTED_COMMANDS:
            accurate_transcript = self._transcribe_accurate(audio)
            improved_command = directed_command_text(accurate_transcript)
            if improved_command:
                transcript = accurate_transcript
                command = improved_command
            print(f"confirmed command: {command}")

        print(f"command candidate: {command}")
        print("dry run: command detected, not submitted to an LLM")
        self._log_command(transcript, command)

    def _phrase_worker(self) -> None:
        while not self.stop_event.is_set():
            chunks = self.phrase_queue.get()
            if chunks is None:
                break
            self._handle_phrase(chunks)

    def _worker(self) -> None:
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
                    speech_blocks = 0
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
        print("Continuous dry-run command listener is running.")
        print(f"Wake phrases: {', '.join(WAKE_PHRASES)}")
        print("Press Ctrl+C to stop.\n")

        vad_worker = threading.Thread(target=self._worker, daemon=True)
        phrase_worker = threading.Thread(target=self._phrase_worker, daemon=True)
        vad_worker.start()
        phrase_worker.start()

        with sd.InputStream(
            samplerate=self.sample_rate,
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
                vad_worker.join(timeout=2)
                phrase_worker.join(timeout=2)
                print("\nStopped.")


def main() -> None:
    ContinuousCommandListener().start()


if __name__ == "__main__":
    main()
