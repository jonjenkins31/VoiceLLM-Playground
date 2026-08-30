"""Continuous voice command listener for LM Studio.

Purpose:
    Listen continuously like a local assistant, but only send speech to the LLM
    when it sounds directed at the assistant. The pipeline is intentionally
    staged:

    1. WebRTC VAD watches the microphone cheaply.
    2. pywhispercpp transcribes completed speech segments.
    3. Wake phrase / directed-command detection decides whether to respond.
    4. LM Studio receives only the cleaned command.

How to use:
    1. Start LM Studio with a llama.cpp-backed model loaded.
    2. Confirm the local server is running on LM_STUDIO_API_URL.
    3. Edit the settings below.
    4. Press the IDE play button.
    5. Say something like: "okay whisper, summarize what I just said."

Best for:
    A human-like LLM app that can listen continuously while still avoiding
    sending every background conversation to the model.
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
import requests
import sounddevice as sd
import webrtcvad

from pywhispercpp_examples.common import build_model, segments_text


# ---------------------------------------------------------------------------
# Play-button settings
# ---------------------------------------------------------------------------

# STT models. Keep MODEL_FAST small for responsiveness.
MODEL_FAST = "medium.en"
MODEL_ACCURATE = "large-v3-turbo"
USE_SECOND_PASS_FOR_DIRECTED_COMMANDS = True
PRELOAD_ACCURATE_MODEL = False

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

# LM Studio OpenAI-compatible endpoint.
LM_STUDIO_API_URL = "http://localhost:1234/v1/chat/completions"
LM_STUDIO_MODELS_DIR = Path.home() / ".lmstudio" / "models"
LM_STUDIO_MODEL_FILE = (
    LM_STUDIO_MODELS_DIR
    / "lmstudio-community"
    / "Llama-3.2-3B-Instruct-GGUF"
    / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
)

# LM Studio's server must have a model loaded. This field asks LM Studio to use
# the downloaded model file above. If your LM Studio server rejects path-style
# model ids, set SEND_MODEL_IN_PAYLOAD = False and load the model in LM Studio.
SEND_MODEL_IN_PAYLOAD = False
LM_STUDIO_MODEL = str(LM_STUDIO_MODEL_FILE)
LM_STUDIO_TEMPERATURE = 0.4
LM_STUDIO_MAX_TOKENS = 500
LM_STUDIO_TIMEOUT_SECONDS = 120

SYSTEM_PROMPT = (
    "You are a local voice assistant running through LM Studio. "
    "The user is speaking aloud. Answer naturally, concisely, and directly. "
    "Avoid markdown unless the user asks for structured output."
)

KEEP_CONVERSATION_HISTORY = True
MAX_HISTORY_MESSAGES = 12
OUTPUT_LOG = Path("outputs/lmstudio_voice_commands.jsonl")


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


class LMStudioClient:
    def __init__(self) -> None:
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if SEND_MODEL_IN_PAYLOAD and not LM_STUDIO_MODEL_FILE.exists():
            print(f"Warning: LM Studio model file was not found: {LM_STUDIO_MODEL_FILE}")

    def ask(self, user_text: str) -> str:
        if KEEP_CONVERSATION_HISTORY:
            messages = [*self.messages, {"role": "user", "content": user_text}]
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ]

        payload = {
            "messages": messages,
            "temperature": LM_STUDIO_TEMPERATURE,
            "max_tokens": LM_STUDIO_MAX_TOKENS,
        }
        if SEND_MODEL_IN_PAYLOAD and LM_STUDIO_MODEL:
            payload["model"] = LM_STUDIO_MODEL

        response = requests.post(
            LM_STUDIO_API_URL,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=LM_STUDIO_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        data = response.json()
        answer = data["choices"][0]["message"]["content"].strip()

        if KEEP_CONVERSATION_HISTORY:
            self.messages.extend([
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": answer},
            ])
            if len(self.messages) > MAX_HISTORY_MESSAGES + 1:
                self.messages = [self.messages[0], *self.messages[-MAX_HISTORY_MESSAGES:]]

        return answer


class ContinuousCommandListener:
    def __init__(self) -> None:
        self.sample_rate = constants.WHISPER_SAMPLE_RATE
        self.block_size = int(self.sample_rate * BLOCK_MS / 1000)
        self.silence_blocks = max(1, SILENCE_MS // BLOCK_MS)
        self.min_speech_blocks = max(1, MIN_SPEECH_MS // BLOCK_MS)
        self.max_speech_blocks = max(self.min_speech_blocks, MAX_SPEECH_MS // BLOCK_MS)
        self.pre_roll_blocks = max(0, PRE_ROLL_MS // BLOCK_MS)

        self.audio_queue: queue.Queue[np.ndarray | None] = queue.Queue()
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

        self.llm = LMStudioClient()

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

    def _log_exchange(self, transcript: str, command: str, answer: str) -> None:
        if not OUTPUT_LOG:
            return
        OUTPUT_LOG.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "transcript": transcript,
            "command": command,
            "answer": answer,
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
            print(f"confirmed: {transcript}")

        print(f"user command: {command}")
        try:
            answer = self.llm.ask(command)
        except requests.RequestException as exc:
            print(f"LM Studio request failed: {exc}")
            print("Check that LM Studio's local server is running.")
            return

        print(f"assistant: {answer}")
        self._log_exchange(transcript, command, answer)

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
                self._handle_phrase(speech_chunks)
                speech_chunks = []
                speech_blocks = 0
                silence_blocks = 0
                in_speech = False
                pre_roll.clear()

    def start(self) -> None:
        print("Continuous LM Studio listener is running.")
        print(f"Wake phrases: {', '.join(WAKE_PHRASES)}")
        print("Press Ctrl+C to stop.\n")

        worker = threading.Thread(target=self._worker, daemon=True)
        worker.start()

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
                worker.join(timeout=2)
                print("\nStopped.")


def main() -> None:
    ContinuousCommandListener().start()


if __name__ == "__main__":
    main()
