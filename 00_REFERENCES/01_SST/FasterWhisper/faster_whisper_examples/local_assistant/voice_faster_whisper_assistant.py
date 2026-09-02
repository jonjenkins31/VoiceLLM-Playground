#!/usr/bin/env python3
"""Google-Home-style local assistant using Faster-Whisper STT.

Pipeline:
  mic -> audio queue -> WebRTC VAD worker -> phrase queue
       -> wake/follow-up state machine -> Faster-Whisper STT -> llama.cpp -> Kokoro TTS

This mirrors the root `voice_assistant.py` flow, but swaps pywhispercpp for
Faster-Whisper so realtime assistant behavior can be compared directly.
"""

from __future__ import annotations

import collections
import queue
import re
import sys
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import sounddevice as sd
import webrtcvad

from faster_whisper_examples.common import build_model, transcribe_text, warm_model


# Play-button settings.
LLM_MODEL_PATH = Path(
    "/Users/jonathanjenkins/.lmstudio/models/lmstudio-community/"
    "gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q4_K_M.gguf"
)
STT_FAST = "base.en"
STT_ACCURATE = "distil-large-v3"
STT_DEVICE = "auto"
STT_COMPUTE_TYPE = "int8_float16"
LANGUAGE = "en"

KOKORO_VOICE = "af_heart"
KOKORO_LANG = "a"

_WAKE_PREFIXES = ("ok", "okay", "hey")
_ASSISTANT_NAMES = ("jaeger", "yeager", "yager", "jager")
WAKE_PHRASES = tuple(f"{p} {n}" for p in _WAKE_PREFIXES for n in _ASSISTANT_NAMES)
WAKE_MATCH_THRESHOLD = 0.78
FOLLOWUP_WINDOW_S = 10.0

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
VAD_AGGRESSIVENESS = 2
PRE_ROLL_MS = 240
POST_PADDING_MS = 250
SILENCE_HANGOVER_MS = 700
MIN_SPEECH_MS = 400
MAX_SPEECH_MS = 8000

SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Answer in 1-2 short sentences in plain "
    "conversational English. No markdown, no code blocks, no emojis, no lists. "
    "If you don't know, say so briefly."
)
MAX_HISTORY_TURNS = 8


def make_beep(freq: float = 880.0, duration_ms: int = 110, sr: int = 24000, amp: float = 0.25) -> np.ndarray:
    n = int(sr * duration_ms / 1000)
    t = np.arange(n) / sr
    env = np.minimum(np.minimum(t / 0.01, 1.0), (duration_ms / 1000 - t) / 0.01).clip(0, 1)
    return (amp * env * np.sin(2 * np.pi * freq * t)).astype(np.float32)


BEEP = make_beep()
DOUBLE_BEEP = np.concatenate([
    make_beep(freq=660, duration_ms=80),
    np.zeros(int(24000 * 0.05), dtype=np.float32),
    make_beep(freq=880, duration_ms=80),
])


class MicStream:
    def __init__(self) -> None:
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.paused = False
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            callback=self._cb,
        )

    def _cb(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"[mic] {status}", file=sys.stderr)
        if self.paused or frames != FRAME_SAMPLES:
            return
        self.q.put(indata.copy())

    def __enter__(self) -> "MicStream":
        self._stream.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stream.stop()
        self._stream.close()

    def drain(self) -> None:
        with self.q.mutex:
            self.q.queue.clear()


class VadWorker(threading.Thread):
    def __init__(self, mic: MicStream, fast_model, phrase_queue: queue.Queue, stop_event: threading.Event) -> None:
        super().__init__(daemon=True)
        self.mic = mic
        self.fast_model = fast_model
        self.phrase_queue = phrase_queue
        self.stop_event = stop_event
        self.vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
        self.silence_blocks_to_end = max(1, SILENCE_HANGOVER_MS // FRAME_MS)
        self.min_speech_blocks = max(1, MIN_SPEECH_MS // FRAME_MS)
        self.max_speech_blocks = max(self.min_speech_blocks, MAX_SPEECH_MS // FRAME_MS)
        self.pre_roll_blocks = max(0, PRE_ROLL_MS // FRAME_MS)
        self.post_pad_samples = int(SAMPLE_RATE * POST_PADDING_MS / 1000)
        self.in_speech = False

    def _is_speech(self, chunk: np.ndarray) -> bool:
        pcm = (chunk[:, 0] * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        return self.vad.is_speech(pcm, SAMPLE_RATE)

    def _finalize(self, chunks: list[np.ndarray]) -> None:
        audio = np.concatenate(chunks, axis=0).astype(np.float32).reshape(-1)
        audio = np.concatenate([audio, np.zeros(self.post_pad_samples, dtype=np.float32)])
        try:
            text = transcribe_text(self.fast_model, audio, language=LANGUAGE, vad_filter=False)
        except Exception as exc:
            print(f"[stt-fast] {exc}", file=sys.stderr)
            text = ""
        if text:
            self.phrase_queue.put((audio, text))

    def run(self) -> None:
        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=self.pre_roll_blocks)
        speech: list[np.ndarray] = []
        speech_blocks = 0
        silent_blocks = 0
        in_speech = False

        while not self.stop_event.is_set():
            try:
                chunk = self.mic.q.get(timeout=0.3)
            except queue.Empty:
                continue

            is_speech = self._is_speech(chunk)
            if is_speech:
                if not in_speech:
                    speech = list(pre_roll)
                    speech_blocks = len(speech)
                    silent_blocks = 0
                    in_speech = True
                speech.append(chunk)
                speech_blocks += 1
                silent_blocks = 0
            elif in_speech:
                speech.append(chunk)
                silent_blocks += 1
            else:
                pre_roll.append(chunk)

            self.in_speech = in_speech and speech_blocks >= self.min_speech_blocks
            phrase_done = in_speech and speech_blocks >= self.min_speech_blocks and (
                silent_blocks >= self.silence_blocks_to_end
                or speech_blocks >= self.max_speech_blocks
            )
            if phrase_done:
                self._finalize(speech)
                speech = []
                speech_blocks = 0
                silent_blocks = 0
                in_speech = False
                self.in_speech = False
                pre_roll.clear()


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def find_wake(text: str) -> tuple[bool, str]:
    norm = normalize(text)
    for phrase in WAKE_PHRASES:
        idx = norm.find(phrase)
        if idx != -1:
            return True, norm[idx + len(phrase):].strip()
    tokens = norm.split()
    for phrase in WAKE_PHRASES:
        n = len(phrase.split())
        for i in range(0, max(0, len(tokens) - n + 1)):
            window = " ".join(tokens[i:i + n])
            if SequenceMatcher(None, window, phrase).ratio() >= WAKE_MATCH_THRESHOLD:
                return True, " ".join(tokens[i + n:]).strip()
    return False, ""


def load_llm():
    from llama_cpp import Llama

    print(f"[llm] loading {LLM_MODEL_PATH.name}...", flush=True)
    t0 = time.perf_counter()
    llm = Llama(model_path=str(LLM_MODEL_PATH), n_ctx=4096, n_gpu_layers=-1, verbose=False)
    print(f"[llm] loaded in {time.perf_counter() - t0:.1f}s, warming up...", flush=True)
    llm.create_chat_completion(messages=[{"role": "user", "content": "hi"}], max_tokens=1, temperature=0.0)
    print("[llm] ready", flush=True)
    return llm


def trim_history(history: list[dict], max_turns: int = MAX_HISTORY_TURNS) -> list[dict]:
    if len(history) <= 1 + max_turns * 2:
        return history
    return history[:1] + history[-max_turns * 2:]


def clean_for_tts(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"^[\-\*\d\.\)]+\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def think(llm, history: list[dict], user_text: str) -> str:
    history.append({"role": "user", "content": user_text})
    out = llm.create_chat_completion(messages=history, max_tokens=200, temperature=0.7, top_p=0.95)
    reply = out["choices"][0]["message"]["content"].strip()
    history.append({"role": "assistant", "content": reply})
    return clean_for_tts(reply)


def load_tts():
    from kokoro import KPipeline

    print("[tts] loading Kokoro...", flush=True)
    t0 = time.perf_counter()
    pipe = KPipeline(lang_code=KOKORO_LANG)
    list(pipe("Ready.", voice=KOKORO_VOICE))
    print(f"[tts] ready ({time.perf_counter() - t0:.1f}s)", flush=True)
    return pipe


def drain_phrase_queue(q: queue.Queue) -> None:
    with q.mutex:
        q.queue.clear()


def play_audio_with_mic_paused(mic: MicStream, audio: np.ndarray, sr: int = 24000) -> None:
    mic.paused = True
    try:
        sd.play(audio, samplerate=sr)
        sd.wait()
        time.sleep(0.12)
    finally:
        mic.drain()
        mic.paused = False


def speak(pipe, mic: MicStream, text: str, sr: int = 24000) -> None:
    if not text:
        return
    mic.paused = True
    started = False
    try:
        for r in pipe(text, voice=KOKORO_VOICE):
            if r.audio is None:
                continue
            chunk = np.asarray(r.audio, dtype=np.float32)
            if started:
                sd.wait()
            sd.play(chunk, samplerate=sr)
            started = True
        if started:
            sd.wait()
            time.sleep(0.12)
    finally:
        mic.drain()
        mic.paused = False


def main() -> int:
    print(f"[stt-fast] loading {STT_FAST} ({STT_COMPUTE_TYPE})...", flush=True)
    t0 = time.perf_counter()
    fast_stt = build_model(STT_FAST, device=STT_DEVICE, compute_type=STT_COMPUTE_TYPE)
    warm_model(fast_stt, language=LANGUAGE)
    print(f"[stt-fast] ready ({time.perf_counter() - t0:.1f}s)", flush=True)

    print(f"[stt-accurate] loading {STT_ACCURATE} ({STT_COMPUTE_TYPE})...", flush=True)
    t0 = time.perf_counter()
    accurate_stt = build_model(STT_ACCURATE, device=STT_DEVICE, compute_type=STT_COMPUTE_TYPE)
    warm_model(accurate_stt, language=LANGUAGE)
    print(f"[stt-accurate] ready ({time.perf_counter() - t0:.1f}s)", flush=True)

    def transcribe_accurate(audio: np.ndarray) -> str:
        return transcribe_text(accurate_stt, audio, language=LANGUAGE, vad_filter=False)

    llm = load_llm()
    tts = load_tts()
    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    phrase_queue: queue.Queue[tuple[np.ndarray, str]] = queue.Queue()
    stop_event = threading.Event()

    print(f"\n[ready] say one of: {', '.join(WAKE_PHRASES)} - Ctrl+C to quit.\n")
    state = "WAKE"
    followup_deadline = 0.0

    with MicStream() as mic:
        worker = VadWorker(mic, fast_stt, phrase_queue, stop_event)
        worker.start()
        try:
            while True:
                if state == "FOLLOWUP" and time.time() > followup_deadline and not worker.in_speech:
                    print("[follow-up window expired - say wake word again]")
                    state = "WAKE"

                try:
                    audio, fast_text = phrase_queue.get(timeout=0.3)
                except queue.Empty:
                    continue

                print(f"[heard]  {fast_text!r}")
                if state == "FOLLOWUP":
                    command = transcribe_accurate(audio).strip() or fast_text
                    print(f"[follow-up command]  {command!r}")
                else:
                    matched, remainder = find_wake(fast_text)
                    if not matched:
                        continue

                    accurate_text = transcribe_accurate(audio)
                    a_matched, a_remainder = find_wake(accurate_text)
                    if a_matched and (a_remainder or not remainder):
                        remainder = a_remainder
                        print(f"[heard*] {accurate_text!r}")

                    if remainder:
                        command = remainder
                    else:
                        play_audio_with_mic_paused(mic, BEEP)
                        drain_phrase_queue(phrase_queue)
                        try:
                            cmd_audio, cmd_fast = phrase_queue.get(timeout=6.0)
                        except queue.Empty:
                            print("[no command - back to wake]")
                            continue
                        print(f"[heard]  {cmd_fast!r}")
                        command = transcribe_accurate(cmd_audio).strip() or cmd_fast

                if not command:
                    continue

                print(f"[think]  {command!r}")
                t0 = time.perf_counter()
                reply = think(llm, history, command)
                history = trim_history(history)
                print(f"[reply]  {reply!r}  ({time.perf_counter() - t0:.2f}s)")

                speak(tts, mic, reply)
                drain_phrase_queue(phrase_queue)
                play_audio_with_mic_paused(mic, DOUBLE_BEEP)
                drain_phrase_queue(phrase_queue)
                state = "FOLLOWUP"
                followup_deadline = time.time() + FOLLOWUP_WINDOW_S
                print(f"[follow-up open for {FOLLOWUP_WINDOW_S:.0f}s - keep talking]")

        except KeyboardInterrupt:
            print("\n[bye]")
            return 0
        finally:
            stop_event.set()
            worker.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
