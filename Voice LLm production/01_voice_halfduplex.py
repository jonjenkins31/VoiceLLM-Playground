#!/usr/bin/env python3
"""Half-duplex voice assistant — PLAIN pipeline (the A/B counterpart of
voice_halfduplex_structured.py).

EARS — FAITHFUL BASE (2026-08-31): command_wakeword/
04_turnbased_command_transcript.py — large-v3-turbo whole-turn decode,
Silero opener, 0.055 cap, AGC, system-default mic, 04's wake matcher and
Command/Ignored CLI. No annotator, no HOLDING, no context line: what the
LLM gets is the transcript, nothing else. Re-vendor from 04 to update.

MOUTH/BRAIN — vendored from voice_preview_stream_halfduplex.py: Gemma via
llama.cpp (E4B default, --llm 26b), Kokoro TTS, mic PAUSED while thinking
and speaking (half duplex, DUPLEX.md).

RESPOND POLICY: a wake hit always replies; inside the follow-up window
(15 s after a reply, +12 s if the assistant asked a question) any turn
replies without a wake; "goodbye" / "that's all" closes the window.

    python 01_voice_halfduplex.py                 # run (E4B + Kokoro)
    python 01_voice_halfduplex.py --llm 26b       # stronger answers, slower
    python 01_voice_halfduplex.py --selftest      # policy + wake rules, no models
"""
from __future__ import annotations

import argparse
import datetime
import importlib
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
import sounddevice as sd
import numpy as np
import threading
import re
import sys
import queue
import math
import collections
from contextlib import contextmanager
from pathlib import Path

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

# ═════════════════════════════════════════════════════════════════════════
# section: capture engine — VENDORED from 02_py
#
# A COPY, not an import — one file per app, per the repo convention. The
# duplication is intentional: no other file's edits can change how this
# one hears. If the engine improves, re-vendor; do not import.
# ═════════════════════════════════════════════════════════════════════════

SAMPLE_RATE = 16000

FRAME_MS = 30

FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000

PREFERRED_INPUT_DEVICE = None  # system default — the hardcoded C920 read the room at rms 0.0097 while the OS-default Elgato XLR read 0.083; honor the user's device choice (fixed in 02, propagated here)

STT_MODEL = "large-v3-turbo"  # matrix 2026-08-31: better ceiling on every stream; medium AMI floor 43.7% vs turbo 26.5%

PREVIEW_INTERVAL_S = 0.55

PREVIEW_MIN_SECONDS = 0.35

CALIBRATION_SECONDS = 1.0

NOISE_MULTIPLIER = 1.35

NOISE_MARGIN = 0.008

PRE_ROLL_MS = 300

MIN_SPEECH_MS = 300

SILENCE_HANGOVER_MS = 500

MAX_UTTERANCE_MS = 30_000

ONSET_FRAMES = 2

POST_PADDING_MS = 250

WAKE_NAME_THRESHOLD = 0.78

WAKE_PREFIXES = ("ok", "okay", "hey")

WAKE_NAMES = ("whisper", "jaeger", "yeager", "yager", "jager", "yaeger")

def warm_stt(model) -> None:
    print("[stt] warming up...", flush=True)
    started = time.perf_counter()
    try:
        list(model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                              language="en"))
    except Exception as exc:
        print(f"[stt] warm-up skipped: {exc}", file=sys.stderr, flush=True)
    else:
        print(f"[stt] primed ({time.perf_counter()-started:.1f}s)", flush=True)

def load_stt():
    """Build and prime the one authoritative STT context used by both views."""
    from pywhispercpp.model import Model as STTModel

    print(f"[stt] loading {STT_MODEL}...", flush=True)
    started = time.perf_counter()
    model = STTModel(
        STT_MODEL,
        print_realtime=False,
        print_progress=False,
        single_segment=False,
        no_context=True,
        context_params={"use_gpu": True, "flash_attn": True},
    )
    print(f"[stt] ready ({time.perf_counter()-started:.2f}s)", flush=True)
    warm_stt(model)
    return model

def resolve_input_device(choice=None):
    devices = sd.query_devices()
    if isinstance(choice, str):
        needle = choice.strip().lower()
        matches = [
            (index, info)
            for index, info in enumerate(devices)
            if info["max_input_channels"] > 0 and needle in info["name"].lower()
        ]
        if not matches:
            raise ValueError(f"No input microphone matches {choice!r}")
        choice = matches[0][0]
    if choice is None or choice == -1:
        choice = int(sd.default.device[0])
    index = int(choice)
    info = dict(sd.query_devices(index))
    if info["max_input_channels"] < 1:
        raise ValueError(f"Audio device {index} ({info['name']}) has no input channels")
    sd.check_input_settings(
        device=index, channels=1, samplerate=SAMPLE_RATE, dtype="float32")
    return index, info

def rms_level(samples: np.ndarray) -> float:
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not len(values):
        return 0.0
    return float(np.sqrt(np.mean(np.square(values), dtype=np.float64)))

def calibrate_noise_floor(device: int):
    print("[mic] calibrating for one second; remain quiet...", flush=True)
    audio = sd.rec(
        int(SAMPLE_RATE * CALIBRATION_SECONDS),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device,
        blocking=True,
    )[:, 0]
    noise = rms_level(audio)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    threshold = max(0.012, noise * NOISE_MULTIPLIER, noise + NOISE_MARGIN)
    return noise, threshold, peak

def level_bar(level: float, threshold: float, width: int = 16) -> str:
    ceiling = max(0.05, threshold * 2.0)
    filled = min(width, round(width * level / ceiling))
    return "#" * filled + "-" * (width - filled)

def _agc_gain(peak: float, noise: float,
              target: float = 0.06, mx: float = 12.0) -> float:
    """AGC gain with a noise-floor clamp: never lift idle noise above 0.010
    (the gates it feeds start at 0.012) — 12x on a quiet room opened turns
    on nothing (review 2026-09-01, #3)."""
    g = min(mx, max(1.0, target / max(peak, 1e-4)))
    return max(1.0, min(g, 0.010 / max(noise, 1e-4)))


class MicStream:
    """Named physical microphone -> 30 ms frame queue."""

    def __init__(self, device: int) -> None:
        self.device = device
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.paused = False
        self._stream = sd.InputStream(
            device=device,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            callback=self._callback,
        )

    _AGC_TARGET = 0.06
    _AGC_MAX = 12.0

    def _callback(self, indata, frames, _time_info, status) -> None:
        # AGC propagated from 02: quiet devices sat below the 0.012 floor
        # and the gate never opened (AMI headset audio: 92.8% WER until
        # gain-staged). Peak-tracked, bounded, seconds to adapt.
        if status:
            print(f"[mic] {status}", file=sys.stderr, flush=True)
        if self.paused or frames != FRAME_SAMPLES:
            return
        frame = indata.copy()
        rms = float(np.sqrt(np.mean(frame ** 2)))
        self._agc_peak = max(rms, getattr(self, "_agc_peak", 0.0) * 0.998)
        self._agc_noise = min(max(rms, 1e-4),
                              getattr(self, "_agc_noise", 0.02) * 1.0005)
        self.q.put(frame * _agc_gain(self._agc_peak, self._agc_noise,
                                     self._AGC_TARGET, self._AGC_MAX))

    def __enter__(self):
        self._stream.start()
        return self

    def __exit__(self, *_exc):
        self._stream.stop()
        self._stream.close()

    def drain(self) -> None:
        with self.q.mutex:
            self.q.queue.clear()

class MediumLivePreview(threading.Thread):
    """One medium.en context for both provisional and authoritative STT.

    While audio is arriving, the worker periodically decodes the latest
    snapshot for display only. At the endpoint, ``transcribe_final`` invalidates
    and aborts that speculative pass, takes priority on the same model lock,
    and decodes the complete turn. Only that full-turn result is committed.
    """

    def __init__(self, model, on_update) -> None:
        super().__init__(daemon=True, name="MediumLivePreview")
        self.model = model
        self.on_update = on_update
        self.model_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._generation = 0
        self._active = False
        self._chunks: list[np.ndarray] = []
        self._samples = 0
        self._last_decoded_samples = 0
        self.decodes = 0

    def begin(self, audio: np.ndarray) -> None:
        values = np.asarray(audio, dtype=np.float32).reshape(-1).copy()
        with self._state_lock:
            self._generation += 1
            self._active = True
            self._chunks = [values] if len(values) else []
            self._samples = len(values)
            self._last_decoded_samples = 0

    def feed(self, frame: np.ndarray) -> None:
        values = np.asarray(frame, dtype=np.float32).reshape(-1).copy()
        with self._state_lock:
            if not self._active:
                return
            self._chunks.append(values)
            self._samples += len(values)

    def cancel(self) -> None:
        """Invalidate preview work immediately without waiting for its decode."""
        with self._state_lock:
            self._generation += 1
            self._active = False
            self._chunks = []
            self._samples = 0
            self._last_decoded_samples = 0

    def stop(self) -> None:
        self.cancel()
        self._stop_event.set()

    def _obsolete(self, generation: int) -> bool:
        with self._state_lock:
            return (self._stop_event.is_set()
                    or not self._active
                    or generation != self._generation)

    def transcribe_final(self, turn: "CapturedTurn") -> tuple[str, float]:
        """Preempt provisional work, then commit with the same medium model."""
        self.cancel()
        started = time.perf_counter()
        with self.model_lock:
            text, _decode_ms = transcribe_turn(self.model, turn)
        return text, (time.perf_counter() - started) * 1000

    def run(self) -> None:
        minimum = int(SAMPLE_RATE * PREVIEW_MIN_SECONDS)
        enough_new_audio = int(SAMPLE_RATE * 0.25)
        preview_padding = np.zeros(int(SAMPLE_RATE * 0.12), dtype=np.float32)

        while not self._stop_event.wait(PREVIEW_INTERVAL_S):
            with self._state_lock:
                if (not self._active or self._samples < minimum
                        or self._samples - self._last_decoded_samples
                        < enough_new_audio):
                    continue
                generation = self._generation
                snapshot = np.concatenate(self._chunks)
                self._last_decoded_samples = self._samples

            try:
                with self.model_lock:
                    # Endpointing may have won the lock while this worker was
                    # waiting. Never start stale work ahead of the final pass.
                    if self._obsolete(generation):
                        continue
                    segments = self.model.transcribe(
                        np.concatenate([snapshot, preview_padding]),
                        language="en",
                        abort_callback=lambda: self._obsolete(generation),
                    )
                text = " ".join(
                    segment.text.strip()
                    for segment in segments
                    if getattr(segment, "text", "").strip()
                ).strip()
            except Exception:
                # Preview is feedback, not authority. A failed speculative pass
                # must never affect capture or the final transcription.
                continue

            with self._state_lock:
                publish = (self._active
                           and generation == self._generation
                           and bool(text))
                if publish:
                    self.decodes += 1
            if publish:
                try:
                    self.on_update([], text)
                except Exception:
                    pass

@dataclass(frozen=True)
class CapturedTurn:
    audio: np.ndarray
    started_at: float
    speech_ms: int
    endpoint_wait_ms: int
    peak_rms: float
    reason: str

def _vendored_endpoint_reason(*, speech_frames: int, silent_frames: int,
                    total_frames: int) -> str | None:
    """Pure endpoint rule used by live capture and regression tests."""
    minimum = max(1, math.ceil(MIN_SPEECH_MS / FRAME_MS))
    # Round up: 500 ms on 30 ms frames is 17 frames / 510 ms, never 480 ms.
    hangover = max(1, math.ceil(SILENCE_HANGOVER_MS / FRAME_MS))
    maximum = max(minimum, math.ceil(MAX_UTTERANCE_MS / FRAME_MS))
    if total_frames >= maximum:
        return "hard_cap"
    if silent_frames >= hangover:
        return "silence" if speech_frames >= minimum else "too_short"
    return None


# ── Silero opener (grafted from command_wakeword_demo.py, 2026-08-31) ──────
# Energy alone opens turns on claps, typing, and clicks — measured 100% vs
# Silero's 0% on those. The graft: a turn may only OPEN when Silero also
# calls the frame speech; once open, energy alone ENDS it (a recurrent VAD
# takes ~180 ms to decay after real silence, energy takes one frame). Best
# of both, and the exact combination the JFK benchmark scored at 7%
# mid-sentence cuts. Falls back to energy-only if the ONNX model is absent.
_SILERO_SESS = None

def _silero_speech_p(frame) -> float:
    """Probability this 30 ms frame is speech; 1.0 if Silero unavailable."""
    global _SILERO_SESS
    if _SILERO_SESS is None:
        try:
            import onnxruntime as _ort
            from pathlib import Path as _P
            _m = _P.home() / "models/gemma-audio-adapter/silero_vad_16k_op15.onnx"
            _SILERO_SESS = [_ort.InferenceSession(str(_m),
                            providers=["CPUExecutionProvider"]),
                            np.zeros((2, 1, 128), dtype=np.float32)]
        except Exception:
            _SILERO_SESS = False          # unavailable: open on energy alone
    if _SILERO_SESS is False:
        return 1.0
    sess, state = _SILERO_SESS
    buf = np.zeros(512, dtype=np.float32)
    flat = np.asarray(frame, dtype=np.float32).reshape(-1)[:512]
    buf[:flat.size] = flat
    out, _SILERO_SESS[1] = sess.run(
        None, {"input": buf[None, :], "state": state,
               "sr": np.array(16000, dtype=np.int64)})
    return float(out[0][0])


def capture_turn(mic: MicStream, threshold: float, ui,
                 start_timeout_s: float | None = None,
                 preview: MediumLivePreview | None = None) -> CapturedTurn | None:
    """Wait for one naturally endpointed utterance.

    The timeout applies only before speech starts. A turn that begins before a
    follow-up deadline is always allowed to finish.
    """
    pre_roll_frames = max(1, PRE_ROLL_MS // FRAME_MS)
    pre_roll: collections.deque[np.ndarray] = collections.deque(
        maxlen=pre_roll_frames)
    chunks: list[np.ndarray] = []
    speech_frames = 0
    silent_frames = 0
    onset_frames = 0
    in_speech = False
    started_at = 0.0
    peak_rms = 0.0
    wait_started = time.monotonic()
    last_meter = 0.0

    while True:
        if not in_speech and start_timeout_s is not None:
            remaining = start_timeout_s - (time.monotonic() - wait_started)
            if remaining <= 0:
                return None
            queue_timeout = min(0.25, remaining)
        else:
            queue_timeout = 0.25

        try:
            frame = mic.q.get(timeout=queue_timeout)
        except queue.Empty:
            ui.tick()
            continue

        level = rms_level(frame)
        peak_rms = max(peak_rms, level)
        voiced = level >= threshold
        if not in_speech and voiced:
            # opening a turn needs BOTH ears; staying in one needs only energy
            voiced = _silero_speech_p(frame) >= 0.30

        now = time.monotonic()
        if now - last_meter >= 0.18:
            meter = level_bar(level, threshold)
            label = "voice" if voiced else "quiet"
            ui.status("Microphone", f"[{meter}] {level:.4f} · {label}",
                      "green" if voiced else "cyan")
            last_meter = now

        if not in_speech:
            pre_roll.append(frame)
            onset_frames = onset_frames + 1 if voiced else 0
            if onset_frames < ONSET_FRAMES:
                continue
            chunks = list(pre_roll)
            in_speech = True
            started_at = time.time()
            speech_frames = onset_frames
            silent_frames = 0
            ui.phase("speech detected — listening…")
            if preview is not None:
                preview.begin(np.concatenate(chunks, axis=0))
            continue

        chunks.append(frame)
        if preview is not None:
            preview.feed(frame)
        if voiced:
            speech_frames += 1
            silent_frames = 0
        else:
            silent_frames += 1

        reason = endpoint_reason(
            speech_frames=speech_frames,
            silent_frames=silent_frames,
            total_frames=len(chunks),
        )
        if reason is None:
            continue
        if reason == "too_short":
            # A click or short noise is not a user turn. Re-arm without
            # surfacing an empty STT request.
            pre_roll.clear()
            chunks.clear()
            speech_frames = silent_frames = onset_frames = 0
            in_speech = False
            started_at = 0.0
            peak_rms = 0.0
            wait_started = time.monotonic()
            if preview is not None:
                preview.cancel()
                if hasattr(ui, "provisional"):
                    ui.provisional("")
            ui.phase("brief noise ignored — listening…")
            continue

        audio = np.concatenate(chunks, axis=0).astype(np.float32).reshape(-1)
        if preview is not None:
            # Flip the preview's abort callback without waiting. The final
            # pass takes the shared model lock immediately afterward.
            preview.cancel()
        return CapturedTurn(
            audio=audio,
            started_at=started_at,
            speech_ms=speech_frames * FRAME_MS,
            endpoint_wait_ms=silent_frames * FRAME_MS,
            peak_rms=peak_rms,
            reason=reason,
        )

def transcribe_turn(model, turn: CapturedTurn) -> tuple[str, float]:
    padding = np.zeros(int(SAMPLE_RATE * POST_PADDING_MS / 1000),
                       dtype=np.float32)
    audio = np.concatenate([turn.audio, padding])
    started = time.perf_counter()
    segments = model.transcribe(audio, language="en")
    text = " ".join(
        segment.text.strip()
        for segment in segments
        if getattr(segment, "text", "").strip()
    ).strip()
    return text, (time.perf_counter() - started) * 1000

def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())

def match_wake(text: str) -> tuple[str, str] | None:
    """Return the wake phrase as heard and the command after it."""
    words = normalize(text).split()
    for index in range(len(words) - 1):
        prefix, name = words[index:index + 2]
        if prefix not in WAKE_PREFIXES:
            continue
        best_name_score = max(
            SequenceMatcher(None, name, expected).ratio()
            for expected in WAKE_NAMES
        )
        if name in WAKE_NAMES or best_name_score >= WAKE_NAME_THRESHOLD:
            return " ".join(words[index:index + 2]), \
                " ".join(words[index + 2:]).strip()
    return None

# ═════════════════════════════════════════════════════════════════════════
# end vendored engine
# ═════════════════════════════════════════════════════════════════════════


# ── command-half-duplex source of truth ───────────────────────────────────
# These aliases exist for rendering tests and labels. Capture and decoding call
# command_halfduplex directly below, so the two applications cannot silently
# diverge while merely looking similar.

# ── rendering — pure, so --selftest can hold it to account ─────────────────

# ═══════════════════════════════════════════════════════════════════════════
# section: wake/command layer — the ONLY divergence from the base pipeline
# ═══════════════════════════════════════════════════════════════════════════
from difflib import SequenceMatcher

WAKE_PREFIXES = ("ok", "okay", "hey", "yo", "hi")
WAKE_NAMES = ("whisper", "jaeger", "assistant", "computer", "google",
              "siri", "alexa", "jarvis", "gemini", "claude")
WAKE_MATCH_THRESHOLD = 0.78
WAKE_RESCUES = {"yeager": "jaeger", "yaeger": "jaeger", "yager": "jaeger",
                "jager": "jaeger", "wisper": "whisper"}


def _wnorm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", t.lower()).strip()


def match_wake_span(text: str):
    """(phrase, score, (start, end char span)) or None."""
    toks = re.findall(r"\S+", text)
    norm = [_wnorm(t) for t in toks]
    for i in range(len(norm) - 1):
        a, b = norm[i], WAKE_RESCUES.get(norm[i + 1], norm[i + 1])
        if not a or not b:
            continue
        ps = max(SequenceMatcher(None, a, x).ratio() for x in WAKE_PREFIXES)
        ns = max(SequenceMatcher(None, b, x).ratio() for x in WAKE_NAMES)
        if ps >= WAKE_MATCH_THRESHOLD and ns >= WAKE_MATCH_THRESHOLD:
            pre = max(WAKE_PREFIXES, key=lambda x: SequenceMatcher(None, a, x).ratio())
            nam = max(WAKE_NAMES, key=lambda x: SequenceMatcher(None, b, x).ratio())
            st = text.index(toks[i])
            en = text.index(toks[i + 1], st) + len(toks[i + 1])
            return f"{pre} {nam}", (ps + ns) / 2, (st, en)
    # bare-name address: "Whisper, what are you doing?" — a wake name as
    # the FIRST or LAST word wakes without a prefix (live 2026-09-01: the
    # user addressed it by name and was ignored). Exact membership only —
    # the names list already carries the misheard spellings; fuzzy stays
    # two-token so ordinary words can't false-wake mid-sentence.
    for i in ((0, len(norm) - 1) if norm else ()):
        if norm[i] in WAKE_NAMES:
            st = text.index(toks[i])
            return norm[i], 1.0, (st, st + len(toks[i]))
    return None


def render_followup_line(text: str):
    """Inside the follow-up window a turn needs no wake — say so. Live
    2026-08-31: these printed 'Ignored (no wake)' while the assistant was
    answering them, which reads as a contradiction."""
    line = Text()
    line.append("Follow-up: ", style="bold cyan")
    line.append(text)
    return line


def render_line(text: str):
    """Base line + the wake verdict: dim Ignored, or Command with the split."""
    line = Text()
    hit = match_wake_span(text)
    if hit is None:
        line.append("Ignored (no wake): ", style="dim")
        line.append(text, style="dim")
        return line
    phrase, score, (a, b) = hit
    line.append("Command: ", style="bold green")
    line.append(text[:a])
    line.append("«" + text[a:b] + "»", style="bold yellow")
    line.append(text[b:], style="bold green")
    line.append(f"   ({phrase} {score:.2f})", style="cyan dim")
    return line


def endpoint_reason(*, speech_frames: int, silent_frames: int,
                    total_frames: int) -> str | None:
    return _vendored_endpoint_reason(
        speech_frames=speech_frames,
        silent_frames=silent_frames,
        total_frames=total_frames,
    )


# ── alternate CUI over the shared command-half-duplex engine ──────────────
class TranscriptUI:
    """Status above a growing transcript; no preview or latency panes."""

    def __init__(self, log_path: Path) -> None:
        self.console = Console(highlight=False)
        self._status = {
            "Mode": ("ALL COMMITTED SPEECH · NO WAKE FILTER", "yellow"),
            "Model": (f"{STT_MODEL} authoritative whole-turn final", "green"),
            "Microphone": ("starting", "cyan"),
            "Endpoint": (f"RMS gate · {SILENCE_HANGOVER_MS} ms silence", "green"),
            "Full log": (log_path.name, "cyan"),
        }
        self._lines: list[Text] = []
        self._phase = "starting"
        self._phase_at = time.perf_counter()
        self._live: Live | None = None

    def status(self, key: str, value: str, style: str = "white") -> None:
        self._status[key] = (value, style)
        self._refresh()

    def phase(self, value: str) -> None:
        self._phase = value
        self._phase_at = time.perf_counter()
        self._refresh()

    def append(self, line: Text) -> None:
        # Keep the complete session in memory for this view; the text file is
        # the durable, unbounded record across terminal resizing and restarts.
        self._lines.append(line.copy())
        self._refresh()

    def tick(self) -> None:
        self._refresh()

    def _render(self):
        status = Table.grid(padding=(0, 2))
        for key, (value, style) in self._status.items():
            status.add_row(key, Text(value, style=style))
        elapsed = time.perf_counter() - self._phase_at
        status.add_row(
            "Now",
            Text(f"{self._phase}   {elapsed:4.1f}s",
                 style="bold yellow" if elapsed > 1.5 else "bold green"),
        )

        # Reserve rows for the fixed CUI and let the transcript consume every
        # remaining line. Old entries roll upward but remain in _lines + disk.
        available = max(3, self.console.size.height - 16)
        transcript = Group(*self._lines[-available:]) if self._lines else Text(
            "—  waiting for the first committed utterance", style="dim")

        return Group(
            Panel(status, title="TURN-BASED TRANSCRIPT", border_style="cyan"),
            Panel(
                transcript,
                title=f"TRANSCRIPT LOG · {len(self._lines)} committed",
                border_style="green",
            ),
            Panel(Text("Ctrl-C to quit", style="dim"), border_style="dim"),
        )

    def _refresh(self) -> None:
        if self._live is not None:
            self._live.update(self._render())

    @contextmanager
    def live(self):
        with Live(self._render(), console=self.console,
                  refresh_per_second=8, vertical_overflow="crop") as live:
            self._live = live
            try:
                yield self
            finally:
                self._live = None


# ═══════════════════════════════════════════════════════════════════════════
# section: mouth/brain — VENDORED from voice_preview_stream_halfduplex.py
# (a COPY, not an import — one file per app; re-vendor to update)
# ═══════════════════════════════════════════════════════════════════════════
LMSTUDIO = Path.home() / ".lmstudio/models/lmstudio-community"
LLMS = {
    "e4b": LMSTUDIO / "gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf",
    "26b": LMSTUDIO / "gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf",
}
DEFAULT_LLM = "e4b"     # ~5GB vs ~13GB; stronger answers are one flag away
LLM_MODEL_PATH = LLMS[DEFAULT_LLM]
KOKORO_VOICE = "af_heart"
KOKORO_LANG = "a"
MAX_HISTORY_TURNS = 8

SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Answer in 1–2 short sentences "
    "in plain conversational English. No markdown, no code blocks, no "
    "emojis, no lists. If you don't know, say so briefly."
)


def load_llm():
    from llama_cpp import Llama
    print(f"[llm] loading {LLM_MODEL_PATH.name}...", flush=True)
    t0 = time.perf_counter()
    llm = Llama(
        model_path=str(LLM_MODEL_PATH),
        n_ctx=4096, n_gpu_layers=-1, flash_attn=True, offload_kqv=True,
        verbose=False,
    )
    print(f"[llm] loaded in {time.perf_counter()-t0:.1f}s, warming up...", flush=True)
    llm.create_chat_completion(
        messages=[{"role": "user", "content": "hi"}], max_tokens=1, temperature=0.0,
    )
    print("[llm] ready", flush=True)
    return llm


def trim_history(history: list, max_turns: int = MAX_HISTORY_TURNS) -> list:
    # history[0] is system; slicing from the tail in pairs keeps the
    # boundary on a user message.
    if len(history) <= 1 + max_turns * 2:
        return history
    return history[:1] + history[-max_turns * 2:]


def think(llm, history: list, user_text: str) -> str:
    history.append({"role": "user", "content": user_text})
    out = llm.create_chat_completion(
        messages=history, max_tokens=200, temperature=0.7, top_p=0.95,
    )
    reply = out["choices"][0]["message"]["content"].strip()
    history.append({"role": "assistant", "content": reply})
    return clean_for_tts(reply)


def clean_for_tts(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"^[\-\*\d\.\)]+\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def load_tts():
    from kokoro import KPipeline
    print("[tts] loading Kokoro...", flush=True)
    t0 = time.perf_counter()
    pipe = KPipeline(lang_code=KOKORO_LANG)
    list(pipe("Ready.", voice=KOKORO_VOICE))     # warm-up
    print(f"[tts] ready ({time.perf_counter()-t0:.1f}s)", flush=True)
    return pipe


@contextmanager
def paused_capture(mic: MicStream):
    """Suppress capture for one sequential task, preserving nested state."""
    was_paused = mic.paused
    mic.paused = True
    if not was_paused:
        mic.drain()
    try:
        yield
    finally:
        if not was_paused:
            mic.drain()
        mic.paused = was_paused


def speak(pipe, mic: MicStream, text: str, sr: int = 24000) -> None:
    """Stream Kokoro chunks: play chunk N while chunk N+1 generates.
    Mic stays paused across the stream so we never transcribe ourselves."""
    if not text:
        return
    started = False
    with paused_capture(mic):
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
            time.sleep(0.12)              # let the speaker drain


# ── respond policy — plain: wake or follow-up, per turn ────────────────────
FOLLOWUP_WINDOW_S = 15.0
FOLLOWUP_QUESTION_BONUS_S = 12.0   # we asked something; give them time
_DISMISS = re.compile(
    r"\b(good\s?bye|bye|that'?s all|thank you,? that'?s|stop listening|"
    r"go to sleep|never\s?mind)\b", re.I)


def is_dismissal(text: str) -> bool:
    return bool(_DISMISS.search(text))


def wants_reply(hit, now: float, followup_until: float) -> bool:
    return hit is not None or now < followup_until


def run() -> int:
    device_index, device_info = resolve_input_device(
        PREFERRED_INPUT_DEVICE)
    stt = load_stt()
    llm = load_llm()
    tts = load_tts()
    history: list = [{"role": "system", "content": SYSTEM_PROMPT}]
    followup = {"until": 0.0}
    noise, threshold, peak = calibrate_noise_floor(
        device_index)
    # Loud-room cap, measured twice live: media playing during the
    # calibration second makes the "noise floor" speech-level, and the
    # threshold lands ABOVE the audio itself (0.113 vs speech at 0.22 —
    # total deafness). Cap so a loud room degrades to "hears everything,
    # gates on content" instead of hearing nothing.
    if threshold > 0.055:
        threshold = 0.055


    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"halfduplex_plain_{datetime.date.today()}.txt"
    ui = TranscriptUI(log_path)
    ui.status("Mode", "WAKE — say the wake phrase", "yellow")
    ui.status("Microphone", f"[{device_index}] {device_info['name']} · "
              f"idle {noise:.4f} · gate {threshold:.4f} · peak {peak:.4f}",
              "green")

    n_lines = 0
    with open(log_path, "a", buffering=1, encoding="utf-8") as transcript, \
            ui.live(), MicStream(device_index) as mic:
        try:
            while True:
                ui.phase("listening")
                turn = capture_turn(
                    mic, threshold, ui, preview=None)
                ui.phase("transcribing complete turn…")
                # NO cross-turn prompting. Benchmarked 2026-08-31: a prompt
                # chain scored 92.8% (medium) / 93.4% (turbo) WER on AMI —
                # each turn's errors seeded the next, and a sentence-boundary
                # gate did not stop the cascade. Turns decode independently.
                text, _stt_ms = transcribe_turn(stt, turn)
                if not text:
                    ui.phase("empty transcription ignored — listening")
                    continue

                hit = match_wake_span(text)
                now = time.time()
                line = (render_followup_line(text)
                        if hit is None and now < followup["until"]
                        else render_line(text))
                ui.append(line)
                transcript.write(line.plain + "\n")
                n_lines += 1
                if not wants_reply(hit, now, followup["until"]):
                    if followup["until"]:
                        followup["until"] = 0.0
                        ui.status("Mode", "WAKE — say the wake phrase",
                                  "yellow")
                    ui.phase("committed — listening")
                    continue
                if is_dismissal(text):
                    # say goodbye BACK, then close — closing silently read as
                    # broken in live use (2026-09-01)
                    ui.phase("goodbye…")
                    reply = think(llm, history, text)
                    history[:] = trim_history(history)
                    speak(tts, mic, reply)
                    rline = Text()
                    rline.append("⏵ jaeger: ", style="bold magenta")
                    rline.append(reply)
                    ui.append(rline)
                    transcript.write(f"jaeger: {reply}\n")
                    followup["until"] = 0.0
                    ui.status("Mode", "WAKE — say the wake phrase", "yellow")
                    ui.phase("conversation closed — wake word required")
                    continue
                ui.phase("thinking…")
                t0 = time.perf_counter()
                reply = think(llm, history, text)
                history[:] = trim_history(history)
                ui.phase(f"speaking (think {time.perf_counter()-t0:.1f}s)")
                speak(tts, mic, reply)
                bonus = (FOLLOWUP_QUESTION_BONUS_S
                         if reply.rstrip().endswith("?") else 0.0)
                followup["until"] = time.time() + FOLLOWUP_WINDOW_S + bonus
                ui.status("Mode", f"FOLLOW-UP — open "
                          f"{FOLLOWUP_WINDOW_S + bonus:.0f}s, no wake needed",
                          "green")
                rline = Text()
                rline.append("⏵ jaeger: ", style="bold magenta")
                rline.append(reply)
                ui.append(rline)
                transcript.write(f"jaeger: {reply}\n")
                ui.phase("reply spoken — follow-up open, no wake needed")
        except KeyboardInterrupt:
            pass

    ui.console.print(
        f"[dim]{n_lines} committed lines · saved to {log_path}[/]")
    return 0


# ── selftest — the rendering rules, no mic, no model ───────────────────────
def selftest() -> int:
    checks = []

    def ok(condition, description):
        checks.append((bool(condition), description))

    line = render_line("we should water the plants more often")
    ok(line.plain.startswith("Ignored (no wake): "),
       "ordinary speech -> Ignored, no false wake")
    line2 = render_line("hey yeager what time is it")
    ok(line2.plain.startswith("Command: "), "wake -> Command verdict")
    ok("«hey yeager»" in line2.plain, "wake span split out visibly")
    ok(match_wake_span("hey yeager x")[0] == "hey jaeger",
       "misheard name rescued")

    ok(endpoint_reason(speech_frames=40, silent_frames=17, total_frames=60)
       == "silence", "the shared endpoint rule is reachable and sane")

    # respond policy — the half-duplex divergence
    ok(wants_reply(("hey jaeger", 1.0, (0, 10)), 100.0, 0.0),
       "a wake hit always replies")
    ok(not wants_reply(None, 100.0, 0.0),
       "no wake outside follow-up stays quiet")
    ok(wants_reply(None, 100.0, 110.0),
       "inside the follow-up window any turn replies without a wake")
    ok(is_dismissal("okay goodbye jaeger.") and not is_dismissal("set a timer."),
       "dismissal closes the window; ordinary commands do not")
    ok(clean_for_tts("**bold** and `code`") == "bold and code",
       "markdown never reaches the speaker")

    ok(render_followup_line("what about tomorrow").plain
       .startswith("Follow-up:"),
       "follow-up turns say Follow-up, not Ignored")

    ok(match_wake_span("Whisper, what are you doing?") is not None,
       "bare name in address position wakes (live 2026-09-01)")
    ok(match_wake_span("i think the whisper model is nice") is None,
       "a wake name mid-sentence never wakes")

    ok(_agc_gain(0.002, 0.002) <= 5.01 and _agc_gain(0.01, 0.001) == 6.0
       and _agc_gain(0.5, 0.001) == 1.0,
       "AGC clamp: idle noise can never be lifted past the gates (r#3)")

    for good, what in checks:
        print(f"  {'PASS' if good else 'FAIL'}  {what}")
    bad = sum(1 for g, _ in checks if not g)
    print(f"\n{len(checks)-bad}/{len(checks)} checks passed")
    return 1 if bad else 0


def main() -> int:
    global LLM_MODEL_PATH
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--llm", choices=list(LLMS), default=DEFAULT_LLM,
                    help=f"which local LLM to load (default {DEFAULT_LLM})")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    LLM_MODEL_PATH = LLMS[args.llm]
    if not LLM_MODEL_PATH.exists():
        raise SystemExit(f"missing model: {LLM_MODEL_PATH}")
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
