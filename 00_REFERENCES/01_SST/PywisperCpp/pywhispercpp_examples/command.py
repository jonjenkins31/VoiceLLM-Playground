"""Wake-word command transcription example for pywhispercpp.

Purpose:
    Listen for a wake phrase, then capture a short spoken command and route it
    to simple demo actions. This mirrors the command-assistant shape of
    whisper.cpp/examples/command, but uses pywhispercpp and top-of-file
    settings so it can be launched from the IDE play button.

How to use:
    1. Edit the configuration variables below this header.
    2. Press the IDE play button.
    3. Say the configured WAKE_PHRASE, then say a command.
    4. Extend COMMAND_RULES to add your own command actions.

Best for:
    Wake-word experiments, short command capture, local voice assistant
    prototypes, and testing VAD windows for prompt-then-command flows.
"""

from __future__ import annotations

import difflib
import queue
import re
import sys
from datetime import datetime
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
WAKE_PHRASE = "okay whisper"
WAKE_ALIASES = ["ok whisper", "hey whisper", "whisper"]
WAKE_THRESHOLD = 0.72
PROMPT_MS = 3000
COMMAND_MS = 8000
SILENCE_MS = 650
BLOCK_MS = 30
VAD_MODE = 2
OUTPUT_FILE = Path("outputs/command_transcript.txt")


COMMAND_RULES = [
    (re.compile(r"\b(what time is it|current time|time)\b", re.I), lambda: datetime.now().strftime("%H:%M:%S")),
    (re.compile(r"\b(what date is it|current date|date)\b", re.I), lambda: datetime.now().strftime("%Y-%m-%d")),
    (re.compile(r"\b(hello|hi|hey)\b", re.I), lambda: "Hello."),
    (re.compile(r"\b(status|are you running)\b", re.I), lambda: "Listening and ready."),
]


def clean_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()


def best_wake_score(text: str, aliases: list[str]) -> float:
    cleaned = clean_text(text)
    if not cleaned:
        return 0.0
    scores = []
    for alias in aliases:
        alias = clean_text(alias)
        scores.append(1.0 if alias in cleaned else difflib.SequenceMatcher(None, alias, cleaned).ratio())
    return max(scores, default=0.0)


def route_command(text: str) -> str:
    for pattern, action in COMMAND_RULES:
        if pattern.search(text):
            return action()
    return f"Heard: {text}"


class PhraseRecorder:
    def __init__(
        self,
        *,
        input_device: int | None,
        block_ms: int,
        silence_ms: int,
        vad_mode: int,
    ) -> None:
        self.sample_rate = constants.WHISPER_SAMPLE_RATE
        self.input_device = input_device
        self.block_ms = block_ms
        self.block_size = int(self.sample_rate * block_ms / 1000)
        self.silence_blocks = max(1, silence_ms // block_ms)
        self.vad = webrtcvad.Vad(vad_mode)

    def record(self, *, min_ms: int, max_ms: int) -> np.ndarray:
        audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        max_blocks = max(1, max_ms // self.block_ms)
        min_blocks = max(1, min_ms // self.block_ms)

        def callback(indata, frames, time_info, status) -> None:
            if status:
                print(f"audio warning: {status}")
            audio_queue.put(indata.copy())

        chunks: list[np.ndarray] = []
        speech_started = False
        speech_blocks = 0
        silence_blocks = 0
        total_blocks = 0

        with sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            channels=1,
            dtype="float32",
            device=self.input_device,
            callback=callback,
        ):
            while total_blocks < max_blocks:
                chunk = audio_queue.get()
                total_blocks += 1
                pcm = (chunk[:, 0] * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
                is_speech = self.vad.is_speech(pcm, self.sample_rate)

                if is_speech:
                    speech_started = True
                    speech_blocks += 1
                    silence_blocks = 0
                    chunks.append(chunk)
                elif speech_started:
                    silence_blocks += 1
                    chunks.append(chunk)

                if speech_started and speech_blocks >= min_blocks and silence_blocks >= self.silence_blocks:
                    break

        if not chunks:
            return np.array([], dtype=np.float32)
        audio = np.concatenate(chunks, axis=0).astype(np.float32).reshape(-1)
        return np.concatenate([audio, np.zeros(self.sample_rate // 4, dtype=np.float32)])


def main() -> None:
    aliases = [WAKE_PHRASE, *WAKE_ALIASES]
    model = build_model(
        MODEL,
        language=LANGUAGE,
        n_threads=THREADS,
        single_segment=True,
        no_context=True,
    )
    recorder = PhraseRecorder(
        input_device=INPUT_DEVICE,
        block_ms=BLOCK_MS,
        silence_ms=SILENCE_MS,
        vad_mode=VAD_MODE,
    )

    print(f"Listening for wake phrase: {WAKE_PHRASE!r}. Press Ctrl+C to stop.")
    try:
        while True:
            wake_audio = recorder.record(min_ms=300, max_ms=PROMPT_MS)
            if wake_audio.size == 0:
                continue
            wake_text = segments_text(model.transcribe(wake_audio))
            if not wake_text:
                continue
            score = best_wake_score(wake_text, aliases)
            print(f"heard wake window: {wake_text!r} score={score:.2f}")
            if score < WAKE_THRESHOLD:
                continue

            print("Wake detected. Listening for command...")
            command_audio = recorder.record(min_ms=500, max_ms=COMMAND_MS)
            command_text = segments_text(model.transcribe(command_audio)) if command_audio.size else ""
            command_text = command_text.strip()
            if not command_text:
                print("No command heard.")
                continue

            result = route_command(command_text)
            print(f"command: {command_text}")
            print(f"result: {result}")
            if OUTPUT_FILE:
                OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
                with OUTPUT_FILE.open("a", encoding="utf-8") as f:
                    f.write(command_text + "\n")
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
