#!/usr/bin/env python3
"""Half-duplex voice assistant — STRUCTURED pipeline (A/B counterpart of voice_halfduplex.py).

EARS — FAITHFUL BASE (2026-08-31): command_wakeword/
05_turnbased_command_transcript_structured.py (itself base
stt_turnbased/02) — large-v3-turbo whole-turn authoritative decode, Silero
opener, 0.055 cap, AGC, system-default mic, speaker ID, HOLDING state,
prosody/disfluency context, JSONL sidecar, addressed-command block boundary.
Re-vendor from it when the base improves; divergences are marked.

MOUTH/BRAIN — vendored from voice_preview_stream_halfduplex.py: Gemma via
llama.cpp (E4B default, --llm 26b), Kokoro TTS, mic PAUSED while thinking
and speaking (that discipline is what makes this half duplex — DUPLEX.md).

RESPOND POLICY (the divergence from the base, main-thread, no threads):
  · "addressed command" block  -> always reply (wake phrase heard)
  · any COMPLETE block inside the follow-up window -> reply (no wake needed)
  · HOLDING / incomplete       -> never reply — the user is still explaining
  · dismissal ("goodbye", "that's all") -> close the follow-up window

STRUCTURED CONTEXT TO THE LLM (--plain disables): each user message is
prefixed with one bracketed line — speaker, confidence, boundary, question,
wpm, prosody, disfluencies, latched — so the model can judge tone and pace.
The system prompt tells it to use, never mention, that line.

    python 02_voice_halfduplex_structured.py                 # run (E4B + Kokoro)
    python 02_voice_halfduplex_structured.py --llm 26b       # stronger answers, slower
    python 02_voice_halfduplex_structured.py --plain         # transcript only, no context line
    python 02_voice_halfduplex_structured.py --selftest      # policy + structure rules, no models
"""
from __future__ import annotations

import argparse
import datetime
import importlib
import json
import re
import textwrap
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
import sounddevice as sd
import numpy as np
import threading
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

PREFERRED_INPUT_DEVICE = None  # system default. Was hardcoded to the C920 webcam mic, which heard the room at rms 0.0097 while the user's actual mic (Elgato XLR, the OS default) heard 0.083 — the app was deaf on the wrong device. The OS default is the user's choice; honor it.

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

WAKE_PREFIXES = ("ok", "okay", "hey", "yo", "hi")

# the family list (aligned with 04, 2026-08-31): live test said "hey google"
# and nothing fired — this vendored copy had drifted to jaeger-only
WAKE_NAMES = ("whisper", "jaeger", "assistant", "computer", "google",
              "siri", "alexa", "jarvis", "gemini", "claude",
              "yeager", "yager", "jager", "yaeger", "wisper")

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

    # ── AGC (2026-08-31): the deployment condition, finally fixed ──────
    # Measured live: this app's device read speech at rms 0.0097 while the
    # room measured 0.09 elsewhere — below even the 0.012 minimum gate, so
    # capture_turn waited forever and both logs stayed at 0 bytes. Same
    # failure family as AMI headset audio (92.8% WER until gain-staged).
    # Slow-adapting software gain keeps the gate's input in a sane band:
    # peak-tracked, target 0.06, bounded 1–12x, ~seconds to adapt so a
    # cough cannot slam the gain.
    _AGC_TARGET = 0.06
    _AGC_MAX = 12.0

    def _callback(self, indata, frames, _time_info, status) -> None:
        if status:
            print(f"[mic] {status}", file=sys.stderr, flush=True)
        if self.paused or frames != FRAME_SAMPLES:
            return
        frame = indata.copy()
        rms = float(np.sqrt(np.mean(frame ** 2)))
        peak = getattr(self, "_agc_peak", 0.0)
        self._agc_peak = max(rms, peak * 0.998)      # ~15 s decay at 30 ms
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

def endpoint_reason(*, speech_frames: int, silent_frames: int,
                    total_frames: int,
                    hangover_ms: int = SILENCE_HANGOVER_MS) -> str | None:
    """Pure endpoint rule used by live capture and regression tests."""
    minimum = max(1, math.ceil(MIN_SPEECH_MS / FRAME_MS))
    # Round up: 500 ms on 30 ms frames is 17 frames / 510 ms, never 480 ms.
    hangover = max(1, math.ceil(hangover_ms / FRAME_MS))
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


# ── voice-change endpoint (structured pipeline divergence, 2026-08-31) ────
# Latched dialogue never yields a 500 ms gap, so the energy endpoint starves
# and turns ride to the 30 s hard cap with two voices inside (measured live:
# 16 s+ of "listening" during brisk back-and-forth, both speakers merged
# into one S1 block). The fingerprint is STT-independent, so a VOICE CHANGE
# can end a turn the way silence does.
VC_ANCHOR_S = 1.2       # first this-much speech fingerprints the turn's owner
VC_WIN_S = 1.2          # fresh window compared against that anchor
VC_MIN_TURN_S = 2.4     # both windows must exist before judging
VC_CHECK_EVERY_S = 0.6
VC_CONFIRM = 2          # consecutive boundary hits before splitting

_VC_CARRY: list = []    # the new voice's frames, seeding the next capture


class VoiceChangeSentry:
    """Split an open turn where the voice changes, not where silence falls."""

    def __init__(self) -> None:
        self._anchor = None
        self._hits = 0
        self._first_hit_frame: int | None = None
        self._last_check = 0

    def maybe_split(self, chunks: list) -> int | None:
        """-> frame index to split at, or None. Called as the turn grows."""
        n = len(chunks)
        need = int(VC_MIN_TURN_S * 1000 / FRAME_MS)
        step = int(VC_CHECK_EVERY_S * 1000 / FRAME_MS)
        win = int(VC_WIN_S * 1000 / FRAME_MS)
        if n < need or n - self._last_check < step:
            return None
        self._last_check = n
        if self._anchor is None:
            a = int(VC_ANCHOR_S * 1000 / FRAME_MS)
            self._anchor = TurnAnnotator.fingerprint(np.concatenate(chunks[:a]))
        v = TurnAnnotator.fingerprint(np.concatenate(chunks[-win:]))
        if TurnAnnotator._fp_distance(v, self._anchor) > 1.0:
            if self._first_hit_frame is None:
                self._first_hit_frame = n - win
            self._hits += 1
            if self._hits >= VC_CONFIRM:
                return max(1, self._first_hit_frame)
        else:
            self._hits = 0
            self._first_hit_frame = None
        return None


def capture_turn(mic: MicStream, threshold: float, ui,
                 start_timeout_s: float | None = None,
                 preview: MediumLivePreview | None = None,
                 extra_hangover_ms: int = 0) -> CapturedTurn | None:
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
    sentry = VoiceChangeSentry()
    if _VC_CARRY:
        # the previous capture ended on a voice change; this turn starts
        # mid-speech with the new voice's already-recorded audio
        chunks = list(_VC_CARRY)
        _VC_CARRY.clear()
        in_speech = True
        started_at = time.time() - len(chunks) * FRAME_MS / 1000.0
        speech_frames = len(chunks)
        ui.phase("speaker change — listening to the new voice…")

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

        split = sentry.maybe_split(chunks)
        if split is not None:
            _VC_CARRY.extend(chunks[split:])
            if preview is not None:
                preview.cancel()
            ui.phase("voice changed — committing the previous speaker's turn…")
            return CapturedTurn(
                audio=np.concatenate(chunks[:split], axis=0)
                        .astype(np.float32).reshape(-1),
                started_at=started_at,
                speech_ms=min(speech_frames, split) * FRAME_MS,
                endpoint_wait_ms=(len(chunks) - split) * FRAME_MS,
                peak_rms=peak_rms,
                reason="speaker_change",
            )

        reason = endpoint_reason(
            speech_frames=speech_frames,
            silent_frames=silent_frames,
            total_frames=len(chunks),
            hangover_ms=SILENCE_HANGOVER_MS + extra_hangover_ms,
        )
        if reason is None:
            continue
        if reason == "too_short":
            # A click or short noise is not a user turn. Re-arm without
            # surfacing an empty STT request.
            pre_roll.clear()
            chunks.clear()
            speech_frames = silent_frames = onset_frames = 0
            sentry = VoiceChangeSentry()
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
    # bare-name address (first or last word) wakes without a prefix
    for i in ((0, len(words) - 1) if words else ()):
        if words[i] in WAKE_NAMES:
            rest = words[1:] if i == 0 else words[:-1]
            return words[i], " ".join(rest).strip()
    return None

# ═════════════════════════════════════════════════════════════════════════
# end vendored engine
# ═════════════════════════════════════════════════════════════════════════


# ── the exact command-half-duplex source of audio and final text ──────────
BLOCK_GAP_S = 3.0             # measured lull that starts a paragraph
WRAP_COL = 96                 # readable transcript width inside the panel

_QUESTION_BREAK = re.compile(r"(?<=\?)\s+")
_TERMINAL_END = re.compile(r"[.!?][\"')\]]*\s*$")
_REPLY_START = re.compile(
    r"^(?:yes|yeah|yep|no|nope|well|right|true|exactly|absolutely|"
    r"okay|ok|sure|good point|fair enough|makes sense|i think|i agree|"
    r"that's|that is|that sounds|you're right|you are right)\b",
    re.IGNORECASE,
)




# ── the structure rules — pure, selftestable ───────────────────────────────
def clean_join(chunks: list[str]) -> str:
    """Merge decoded chunks into one readable passage.

    Whisper capitalises the first word of every chunk it decodes, so naive
    joining yields ransom-note casing mid-sentence. The rule: a chunk that
    CONTINUES an unfinished sentence (the previous chunk did not end with
    . ! or ?) is joined in lowercase — unless it starts with "I" or looks
    like a proper noun already inside the chunk's own casing.
    """
    out = ""
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        if not out:
            out = chunk
            continue
        if _TERMINAL_END.search(out):
            out += " " + chunk
        else:
            first = chunk.split(" ", 1)
            head = first[0]
            rest = " " + first[1] if len(first) > 1 else ""
            if head != "I" and not head.isupper() and head[:1].isupper() \
                    and (len(head) < 2 or not head[1].isupper()):
                head = head[0].lower() + head[1:]
            out += " " + head + rest
    return out




# ═══════════════════════════════════════════════════════════════════════════
# section: LLM context layer — speaker, hold-state, and per-turn annotations
#
# The point: an LLM should receive more than words. Each committed turn is
# annotated with WHO (speaker fingerprint), WHETHER THE HUMAN IS DONE
# (completeness + resume window — the "do not respond while I am still
# explaining" signal), and derived context (question?, pause-before, rate).
#
# Speaker ID here is a HARD-CODED v1: a 6-number acoustic fingerprint with
# online nearest-centroid clustering. Honest ceiling: same-gender similar
# voices will confuse it. The upgrade seam is one function —
# TurnAnnotator.fingerprint() — designed to be replaced by a trained head
# (the GemmaOmni adapter already has a 4-way speaker_id head; swap it in
# and the rest of this layer is unchanged).
# ═══════════════════════════════════════════════════════════════════════════

_BRACKETED_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*")

_DANGLING = {
    # conjunctions / discourse glue
    "and", "but", "or", "so", "because", "although", "though", "while",
    "if", "unless", "since", "whether", "plus", "then",
    # prepositions
    "to", "of", "in", "on", "at", "for", "with", "from", "by", "about",
    "into", "over", "under", "between", "through", "like", "as",
    # articles / determiners
    "a", "an", "the", "this", "that", "these", "those", "my", "your", "our",
    "his", "her", "their", "its", "some", "any", "every",
    # auxiliaries and pronouns that cannot end a thought
    "is", "are", "was", "were", "be", "been", "am", "do", "does", "did",
    "have", "has", "had", "will", "would", "can", "could", "should", "may",
    "might", "must",
    # NOTE: object pronouns are deliberately ABSENT. "what time is it",
    # "that's it", "I told you" all end on one, and treating them as dangling
    # made the commonest question in the world look unfinished.
    "i",
}

_SHORT_COMPLETE = {
    "yes", "yeah", "yep", "yup", "no", "nope", "nah", "sure", "okay", "ok",
    "thanks", "thank you", "correct", "right", "exactly", "please", "stop",
    "go ahead", "continue", "never mind", "maybe", "perhaps", "done",
}

def looks_complete(text: str) -> bool:
    """Does this transcript read as a finished thought?

    Deliberately conservative: when unsure, say NO and wait. A needless extra
    second of listening is invisible; truncating someone mid-sentence is not.
    """
    t = _BRACKETED_RE.sub("", text or "").strip()
    if not t:
        return False
    if t[-1] in ".!?":
        return True
    words = re.sub(r"[^a-z0-9' ]+", " ", t.lower()).split()
    if not words:
        return False
    if " ".join(words) in _SHORT_COMPLETE:
        return True           # a whole answer, however brief
    if words[-1] in _DANGLING:
        return False          # plainly mid-clause
    # Two words is a real turn once the dangling test has run: "no thanks",
    # "that's it", "sounds good", "got it". The cases a 2-word minimum would
    # wrongly admit — "what about", "and then" — all end on a dangling word
    # and were already rejected above.
    return len(words) >= 2

def agent_asked_question(reply: str) -> bool:
    """Did our own reply end by asking something?

    Cheap and deliberately literal: a trailing question mark, or an opening
    interrogative. Getting this wrong only changes how patient we are.
    """
    r = (reply or "").strip()
    if r.endswith("?"):
        return True
    first = r.lower().split()[:1]
    return bool(first and first[0] in {
        "what", "which", "who", "when", "where", "why", "how",
        "do", "did", "are", "is", "would", "could", "should", "can"})


class TurnAnnotator:
    """Per-turn context: speaker cluster, completeness, derived signals."""

    def __init__(self, max_speakers: int = 4, new_speaker_dist: float = 1.0):
        self.centroids: list[np.ndarray] = []
        self.counts: list[int] = []
        self.max_speakers = max_speakers
        # distance 1.0 ≈ the speaker boundary in _fp_distance units — THE
        # tuning point (v1's cosine 0.985 could never fire: measured
        # 0.990–0.998 between different live voices, 2026-08-31 log)
        self.new_speaker_dist = new_speaker_dist

    @staticmethod
    def fingerprint(audio: np.ndarray) -> np.ndarray:
        """v2 acoustic fingerprint — REPLACE ME with a trained speaker head.

        v1 scored cosine similarity over six bounded all-positive features
        and measured 0.990–0.998 between two clearly different live voices
        (122 Hz vs 219 Hz medians, 2026-08-31 log): vectors sharing
        near-constant components cosine to ~1.0 no matter who talks. v2
        keeps only gain-invariant features (AGC erases level cues) in an
        interpretable space scored by weighted distance, pitch first:
        [log2 pitch, zcr, centroid kHz, rolloff kHz, pitch spread oct].
        """
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        frames = x[: len(x) // 480 * 480].reshape(-1, 480)
        rms = np.sqrt((frames ** 2).mean(axis=1))
        voiced = frames[rms > max(0.01, np.percentile(rms, 60))]
        if len(voiced) < 4:
            voiced = frames
        zcrs, cents, rolls, pitches = [], [], [], []
        for fr in voiced[:100]:
            zcrs.append(float(np.mean(np.abs(np.diff(np.sign(fr))) > 0)))
            spec = np.abs(np.fft.rfft(fr * np.hanning(len(fr))))
            freqs = np.fft.rfftfreq(len(fr), 1 / 16000)
            cents.append(float((spec * freqs).sum() / max(spec.sum(), 1e-9)))
            cum = np.cumsum(spec)
            rolls.append(float(freqs[int(np.searchsorted(cum, 0.85 * cum[-1]))]))
            ac = np.correlate(fr, fr, "full")[len(fr) - 1:]
            lo, hi = 16000 // 400, 16000 // 70          # 70–400 Hz pitch band
            if hi > lo:
                pitches.append(float(16000 / (lo + int(np.argmax(ac[lo:hi])))))
        p = np.asarray(pitches if pitches else [150.0], dtype=np.float32)
        p_med = float(np.median(p))
        p_spread_oct = float(np.log2(max(np.percentile(p, 90), 1.0)
                                     / max(np.percentile(p, 10), 1.0)))
        # prosody intermediates ride along — computed anyway, free to keep
        TurnAnnotator._last_prosody = {
            "pitch_hz": round(p_med, 1),
            "pitch_range_hz": round(float(np.ptp(p)), 1),
            "energy_db": round(20 * float(np.log10(
                np.sqrt((x ** 2).mean()) + 1e-9)), 1),
        }
        return np.asarray([np.log2(max(p_med, 1.0)), float(np.mean(zcrs)),
                           float(np.mean(cents)) / 1000.0,
                           float(np.mean(rolls)) / 1000.0,
                           p_spread_oct], dtype=np.float32)

    # per-axis scale = expected within-speaker spread across turns; weights
    # put pitch first (the one axis the live data proved discriminative)
    _FP_SCALE = np.asarray([0.25, 0.08, 0.40, 0.80, 0.30], dtype=np.float32)
    _FP_W = np.asarray([3.0, 1.0, 1.0, 0.5, 0.5], dtype=np.float32)

    @classmethod
    def _fp_distance(cls, a: np.ndarray, b: np.ndarray) -> float:
        z = (a - b) / cls._FP_SCALE
        return float(np.sqrt(float((cls._FP_W * z * z).sum())
                     / float(cls._FP_W.sum())))

    def speaker(self, audio: np.ndarray) -> tuple[int, float]:
        """-> (speaker index starting at 1, confidence 0..1).

        conf is 1/(1+d): 1.0 on a perfect match, 0.5 AT the new-speaker
        boundary — honest, unlike v1's cosine which pinned every turn ≥0.99.
        """
        v = self.fingerprint(audio)
        self._last_fp = v
        if not self.centroids:
            self.centroids.append(v); self.counts.append(1)
            return 1, 1.0
        dists = [self._fp_distance(v, c) for c in self.centroids]
        best = int(np.argmin(dists))
        d = dists[best]
        if d <= self.new_speaker_dist or len(self.centroids) >= self.max_speakers:
            n = self.counts[best]
            self.centroids[best] = (self.centroids[best] * n + v) / (n + 1)
            self.counts[best] += 1
            return best + 1, round(1.0 / (1.0 + d), 3)
        self.centroids.append(v); self.counts.append(1)
        return len(self.centroids), 1.0

    _DISFLUENCIES = re.compile(
        r"\b(um+|uh+|erm+|hmm+|like|you know|i mean|sort of|kind of)\b", re.I)
    _STUTTER = re.compile(r"\b(\w+)( \1\b)+", re.I)

    def annotate(self, turn, text: str, prev_end_at: float | None) -> dict:
        spk, conf = self.speaker(turn.audio)
        complete = looks_complete(text)
        prosody = getattr(TurnAnnotator, "_last_prosody", {})
        x = np.asarray(turn.audio, dtype=np.float32).reshape(-1)
        clip_pct = round(100 * float(np.mean(np.abs(x) > 0.985)), 2)
        # SNR: speech level vs the quietest decile of the turn's own frames
        fr = x[: len(x) // 480 * 480].reshape(-1, 480)
        rms = np.sqrt((fr ** 2).mean(axis=1)) + 1e-9
        snr_db = round(20 * float(np.log10(
            np.percentile(rms, 80) / max(np.percentile(rms, 10), 1e-6))), 1)
        wake = match_wake(text)
        # per-speaker session ledger — free running aggregates
        led = self.__dict__.setdefault("_ledger", {})
        rec = led.setdefault(spk, {"turns": 0, "speech_ms": 0, "words": 0})
        rec["turns"] += 1
        rec["speech_ms"] += turn.speech_ms
        rec["words"] += len(text.split())
        total_ms = sum(r["speech_ms"] for r in led.values()) or 1
        return {
            "text": text,
            "speaker": spk,
            "speaker_conf": round(conf, 3),
            "complete": complete,
            "holding": not complete,       # the do-not-respond-yet signal
            "question": text.rstrip().endswith("?")
                        or bool(agent_asked_question(text)),
            "t_start": round(turn.started_at, 2),
            "speech_ms": turn.speech_ms,
            "pause_before_ms": (round((turn.started_at - prev_end_at) * 1000)
                                if prev_end_at else None),
            "wpm": round(len(text.split()) / max(turn.speech_ms / 60000.0, 1e-6)),
            # ── zero-cost context tier 2 ──
            "iso_time": datetime.datetime.now().isoformat(timespec="seconds"),
            "prosody": prosody,
            "disfluencies": len(self._DISFLUENCIES.findall(text)),
            "stutter": bool(self._STUTTER.search(text)),
            "addressed": wake[0] if wake else None,
            "latched": (prev_end_at is not None
                        and (turn.started_at - prev_end_at) < 0.15),
            "audio_health": {"clipping_pct": clip_pct, "snr_db": snr_db},
            "voiceprint": [round(float(a), 3)
                           for a in getattr(self, "_last_fp", [])],
            "session": {str(k): {**v, "talk_share": round(
                v["speech_ms"] / total_ms, 2)} for k, v in led.items()},
        }


HOLD_MAX_S = 8.0         # an incomplete turn holds the floor this long for a
                         # continuation; abandoned thoughts still flush after


class BlockBuilder:
    """Exact committed texts in, conversational paragraphs out.

    A ``?`` is treated as a strong dialogue-turn boundary. Nearby statements
    merge into a paragraph. A measured lull or a reply-like opening starts a
    separate block. These are layout hints without invented speaker identity.
    """

    def __init__(self, gap_s: float = BLOCK_GAP_S):
        self.gap_s = gap_s
        self.chunks: list[str] = []
        self.started_at: float | None = None
        self.last_end_at: float | None = None
        self.turns: list[dict] = []          # annotations riding with chunks
        self.holding_until: float | None = None

    def push(self, text: str, started_at: float, ended_at: float | None = None,
             annot: dict | None = None):
        """Return completed ``(paragraph, started_at, boundary, turns)`` records."""
        ended_at = started_at if ended_at is None else ended_at
        done = []
        if annot is not None:
            self.turns.append(annot)
            # HOLDING: an incomplete turn ("I was thinking about…") keeps the
            # floor — the block will not close on an ordinary gap while the
            # continuation window is open. This is the machine-readable
            # "do not respond yet, the human is still explaining".
            self.holding_until = (ended_at + HOLD_MAX_S
                                  if annot.get("holding") else None)
            # command-layer divergence: an instruction to the agent is its
            # own unit — close what preceded it, then flush it immediately.
            if annot.get("addressed"):
                self.turns.pop()               # detach from the open block
                done.extend(self.flush("before command"))
                self.turns.append(annot)
                self.started_at = started_at
                self.chunks.append(text.strip())
                self.last_end_at = ended_at
                done.extend(self.flush("addressed command"))
                return done

        if (self.chunks and self.last_end_at is not None
                and started_at - self.last_end_at >= self.gap_s):
            done.extend(self.flush("long pause"))

        # A reaction/answer after an open statement is a useful turn-change
        # clue in two-person audio. It starts a paragraph but never receives a
        # guessed speaker label.
        if self.chunks and _REPLY_START.match(text.strip()):
            done.extend(self.flush("reply cue"))

        # Split within a single Whisper result when a question is followed by
        # more speech. This is the strongest punctuation-only clue that the
        # dialogue moved to another turn.
        pieces = [piece.strip() for piece in _QUESTION_BREAK.split(text)
                  if piece.strip()]
        for piece in pieces:
            if not self.chunks:
                self.started_at = started_at
            if annot is not None and not self.turns:
                # a question flush cleared the turn list; later pieces of
                # the SAME utterance must carry the annotation too, or they
                # form blocks with zero turns that no reply policy accepts
                # (review 2026-09-01, #6)
                self.turns.append(dict(annot, text=piece))
            self.chunks.append(piece)
            self.last_end_at = ended_at
            if re.search(r"\?[\"')\]]*$", piece):
                done.extend(self.flush("question"))
        return done

    def due(self, now: float) -> bool:
        if not (self.chunks and self.last_end_at is not None):
            return False
        if now - self.last_end_at < self.gap_s:
            return False
        # the hold: an unfinished thought raises the close requirement from
        # gap_s to HOLD_MAX_S — the user gets the whole window to resume
        if self.holding_until is not None and now < self.holding_until:
            return False
        return True

    def holding(self, now: float) -> bool:
        """Is the human likely mid-thought? (LLM consumers: wait.)"""
        return bool(self.holding_until is not None and now < self.holding_until)

    def flush(self, boundary: str = "session end"):
        if not self.chunks:
            return []
        block = [(clean_join(self.chunks), self.started_at, boundary,
                  list(self.turns))]
        self.chunks = []
        self.turns = []
        self.started_at = self.last_end_at = None
        self.holding_until = None
        return block


def render_block(text: str, speaker: int = 0, conf: float = 0.0):
    """Readable paragraph text, with a small speaker tag when one is known.

    The full context record (speaker, confidence, hold-state, timings) goes
    to the JSONL sidecar for LLM consumption; the human view stays clean —
    one dim tag, the paragraph, nothing else."""
    out = Text()
    if speaker:
        out.append(f"S{speaker} · {conf:.0%}\n", style="bold dim")
    for row in textwrap.wrap(text, WRAP_COL) or [""]:
        out.append(row + "\n")
    return out


# ── structured CUI over the shared command-half-duplex engine ─────────────
def context_row(t: dict) -> Text:
    """The structured extras as one dim row UNDER a transcript line —
    speaker is just more context to a transcription, not the headline."""
    bits = []
    if t.get("speaker"):
        bits.append(f"S{t['speaker']} · {t.get('speaker_conf', 0.0):.0%}")
    pro = t.get("prosody") or {}
    if pro.get("pitch_hz"):
        bits.append(f"{pro['pitch_hz']:.0f}Hz")
    if t.get("wpm"):
        bits.append(f"{t['wpm']} wpm")
    for flag in ("question", "holding", "latched", "stutter"):
        if t.get(flag):
            bits.append(flag)
    if t.get("addressed"):
        bits.append(f"wake «{t['addressed']}»")
    return Text("   " + "  ".join(bits), style="dim") if bits else Text("")


WAKE_RESCUES = {"yeager": "jaeger", "yaeger": "jaeger", "yager": "jaeger",
                "jager": "jaeger", "wisper": "whisper"}


def _wnorm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", t.lower()).strip()


def match_wake_span(text: str):
    """(phrase, score, (start, end char span)) or None — 04/05's display matcher."""
    toks = re.findall(r"\S+", text)
    norm = [_wnorm(t) for t in toks]
    for i in range(len(norm) - 1):
        a, b = norm[i], WAKE_RESCUES.get(norm[i + 1], norm[i + 1])
        if not a or not b:
            continue
        ps = max(SequenceMatcher(None, a, x).ratio() for x in WAKE_PREFIXES)
        ns = max(SequenceMatcher(None, b, x).ratio() for x in WAKE_NAMES)
        if ps >= WAKE_NAME_THRESHOLD and ns >= WAKE_NAME_THRESHOLD:
            st = text.index(toks[i])
            en = text.index(toks[i + 1], st) + len(toks[i + 1])
            pre = max(WAKE_PREFIXES,
                      key=lambda x: SequenceMatcher(None, a, x).ratio())
            nam = max(WAKE_NAMES,
                      key=lambda x: SequenceMatcher(None, b, x).ratio())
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


def render_followup_line(text: str):
    """Inside the follow-up window a turn needs no wake — say so instead of
    printing 'Ignored' above a reply."""
    line = Text()
    line.append("Follow-up: ", style="bold cyan")
    line.append(text)
    return line


def tail_blocks(blocks: list, budget_lines: int) -> list:
    """Newest blocks that fit the line budget, oldest-first for display.
    The newest block is always included, even if it alone overflows."""
    tail: list = []
    for block in reversed(blocks):
        lines = block.plain.count("\n") + 1
        if tail and budget_lines - lines < 0:
            break
        budget_lines -= lines
        tail.append(block)
    tail.reverse()
    return tail


class StructuredUI:
    def __init__(self, log_path: Path) -> None:
        self.console = Console(highlight=False)
        self._status = {
            "Mode": ("TURN-BASED STRUCTURED TRANSCRIPT", "yellow"),
            "Model": (f"{STT_MODEL} authoritative whole-turn final", "green"),
            "Microphone": ("starting", "cyan"),
            "Endpoint": (f"RMS gate · {SILENCE_HANGOVER_MS} ms silence · voice-change split", "green"),
            "Structure": (f"question · reply cue · {BLOCK_GAP_S:.0f}s gap", "cyan"),
            "Turns": ("inferred boundaries · speaker identities unknown", "cyan"),
            "Full transcript": (log_path.name, "cyan"),
        }
        self._blocks: list[Text] = []
        self._pending = ""
        self._phase = "starting"
        self._phase_at = time.perf_counter()
        self._live: Live | None = None
        self.on_activity = None

    def status(self, key: str, value: str, style: str = "white") -> None:
        self._status[key] = (value, style)
        if self.on_activity is not None:
            self.on_activity()
        self._refresh()

    def phase(self, value: str) -> None:
        self._phase = value
        self._phase_at = time.perf_counter()
        self._refresh()

    def pending(self, text: str) -> None:
        """The OPEN paragraph, shown dim the moment each turn decodes —
        without this, text waits for a block boundary (up to the 3 s lull)
        and the app feels slower than 04 even though capture is identical."""
        self._pending = textwrap.fill(text, WRAP_COL) if text else ""
        self._refresh()

    def append(self, block: Text) -> None:
        self._blocks.append(block.copy())
        self._refresh()

    def tick(self) -> None:
        if self.on_activity is not None:
            self.on_activity()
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

        # tail view budgeted in LINES, not blocks: a block is ~6 lines, so
        # "height-18 blocks" overflowed several screens and Live's crop cut
        # the BOTTOM — the newest text was exactly what vanished (live
        # 2026-08-31). Newest blocks always win; the .txt holds everything.
        # the open paragraph lives in its OWN window so the committed
        # transcript never jumps while speech is still arriving
        pend = Text()
        if self._pending:
            pend.append("▌ ", style="bold cyan")
            pend.append(self._pending, style="dim italic")
        else:
            pend.append("—  silence", style="dim")
        budget = max(4, self.console.size.height - 21
                     - (pend.plain.count("\n") + 1))
        tail = tail_blocks(self._blocks, budget)
        script = Group(*tail) if tail else Text(
            "—  waiting for the first inferred dialogue turn", style="dim")
        shown = (f" · last {len(tail)} on screen"
                 if len(tail) < len(self._blocks) else "")
        return Group(
            Panel(status, title="STRUCTURED TURN-BASED TRANSCRIPT",
                  border_style="cyan"),
            Panel(script,
                  title=f"DIALOGUE TRANSCRIPT · {len(self._blocks)} paragraphs"
                        + shown,
                  border_style="green"),
            Panel(pend, title="INCOMING AUDIO", border_style="yellow"),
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
CONTEXT_PROMPT_ADDON = (
    " Each user message may begin with one bracketed [context: …] line "
    "describing how it was spoken — speaker, confidence, question, pace, "
    "prosody, disfluencies. Use it to judge tone and intent; never mention "
    "it or read it aloud."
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


# ═══════════════════════════════════════════════════════════════════════════
# section: respond policy — the half-duplex divergence from the base
# ═══════════════════════════════════════════════════════════════════════════
STRUCTURED_CONTEXT = True     # --plain flips this: transcript only to the LLM
FOLLOWUP_WINDOW_S = 20.0
# In conversation (follow-up open) the endpoint gets padded: a thinking
# pause while talking TO the agent shouldn't split the turn. Outside
# conversation nothing changes — plain transcription keeps its cadence.
CONV_PAD_MS = 0    # was 400: the pad cost +400 ms on EVERY conversational
                   # turn and the user chose 01-faithful latency instead
                   # (2026-09-01). HOLDING still absorbs mid-thought splits
                   # at the REPLY level: a split turn is incomplete, draws
                   # no reply, and its continuation joins the same block.
                   # Raise again only if split turns hurt transcript quality.
FOLLOWUP_QUESTION_BONUS_S = 12.0   # we asked something; give them time
_DISMISS = re.compile(
    r"\b(good\s?bye|bye|that'?s all|thank you,? that'?s|stop listening|"
    r"go to sleep|never\s?mind)\b", re.I)


def is_dismissal(text: str) -> bool:
    return bool(_DISMISS.search(text))


def wants_reply(boundary: str, turns: list, now: float,
                followup_until: float) -> bool:
    """Reply to an addressed command always; inside the follow-up window,
    to any COMPLETE block. Incomplete blocks never trigger — the HOLDING
    rule's whole point is that the user is still explaining."""
    if not turns:
        return False
    if boundary == "addressed command":
        return True
    if now < followup_until:
        # the FINAL turn decides: a held thought that was continued and
        # finished deserves an answer (sim 2026-09-01: "So what I want to
        # know is… what is the capital of France?" drew none, because the
        # fragment poisoned all(complete) forever)
        if turns and turns[-1].get("complete"):
            return True
        # still unfinished: only the expired HOLD (long pause) replies
        return boundary == "long pause"
    return False


def context_line(turns: list, boundary: str) -> str:
    """The structured addon, as ONE cheap bracketed line for the LLM."""
    t = turns[-1]
    bits = [f"speaker=S{t['speaker']}", f"conf={t['speaker_conf']:.0%}",
            f"boundary={boundary}"]
    if t.get("question"):
        bits.append("question=yes")
    if t.get("wpm"):
        bits.append(f"wpm={t['wpm']}")
    if t.get("prosody"):
        bits.append(f"prosody={t['prosody']}")
    if t.get("disfluencies"):
        bits.append(f"disfluencies={t['disfluencies']}")
    if t.get("latched"):
        bits.append("latched=yes")
    if t.get("pause_before_ms") is not None:
        bits.append(f"pause_before_ms={t['pause_before_ms']}")
    return "[context: " + " ".join(bits) + "]"


def llm_user_text(text: str, turns: list, boundary: str) -> str:
    if STRUCTURED_CONTEXT and turns:
        return context_line(turns, boundary) + "\n" + text
    return text


_STOCK_HALLUCINATIONS = {"thank you", "thanks", "thank you for watching",
                         "thanks for watching", "you", "bye", "okay",
                         "thank you bye", "good luck"}


def is_echo_garble(text: str, wpm) -> bool:
    """Physically implausible speech density = decode of AEC residue.
    Live 2026-09-01: ghost turns logged 667/800/1053 wpm while real fast
    speech topped out ~455. Residue is spectrally distorted, so the
    self-voice fingerprint alone cannot catch it — density can. Short
    utterances are exempt: wpm inflates on 2–4 word bursts."""
    return (wpm or 0) > 550 and len(text.split()) >= 5


def is_stock_hallucination(text: str, wpm) -> bool:
    """Whisper's silence artifact: near-silent or echo-residue audio decodes
    to stock outro phrases. Live 2026-09-01 (quasi): an open-mic follow-up
    window turned that into a feedback loop — hallucinated "Thank you." ->
    "You're welcome" -> reply tail -> thanks again, for a whole screen.
    The structured layer already measures the tell: those turns logged
    29–56 wpm; a real spoken thank-you is ~150. Drop stock phrases only
    when speech density says the audio could not have carried them."""
    t = re.sub(r"[^a-z ]+", "", text.lower()).strip()
    return t in _STOCK_HALLUCINATIONS and (wpm or 0) < 80


def run() -> int:
    device_index, device_info = resolve_input_device(
        PREFERRED_INPUT_DEVICE)
    stt = load_stt()
    llm = load_llm()
    tts = load_tts()
    sys_prompt = SYSTEM_PROMPT + (CONTEXT_PROMPT_ADDON if STRUCTURED_CONTEXT
                                  else "")
    history: list = [{"role": "system", "content": sys_prompt}]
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
    log_path = log_dir / f"halfduplex_transcript_{datetime.date.today()}.txt"
    ui = StructuredUI(log_path)
    ui.status("Mode", "WAKE — say the wake phrase", "yellow")
    ui.status("Microphone", f"[{device_index}] {device_info['name']} · "
              f"idle {noise:.4f} · gate {threshold:.4f} · peak {peak:.4f}",
              "green")

    builder = BlockBuilder()
    annotator = TurnAnnotator()
    prev_end = {"t": None}
    n_blocks = 0
    jsonl_path = log_dir / f"halfduplex_context_{datetime.date.today()}.jsonl"
    jsonl = open(jsonl_path, "a", buffering=1, encoding="utf-8")

    with open(log_path, "a", buffering=1, encoding="utf-8") as script_file:
        def emit(blocks) -> None:
            nonlocal n_blocks
            for text, started_at, boundary, turns in blocks:
                # 05's CLI, faithfully: one verdict line per committed
                # turn, the structured extras as a dim row beneath each
                for t in (turns or [{"text": text}]):
                    t_text = t.get("text", text)
                    if (match_wake_span(t_text) is None
                            and time.time() < followup["until"]):
                        line = render_followup_line(t_text)
                    else:
                        line = render_line(t_text)
                    ui.append(line)
                    row = context_row(t)
                    if row.plain.strip():
                        ui.append(row)
                    script_file.write(line.plain + "\n")
                # the LLM-facing record: everything the transcript knows
                jsonl.write(json.dumps({
                    "block_start": round(started_at or 0.0, 2),
                    "boundary": boundary,
                    "text": text,
                    "speakers": sorted({t["speaker"] for t in turns}),
                    "complete": all(t["complete"] for t in turns) if turns else True,
                    "turns": turns,
                }) + "\n")
                n_blocks += 1

        followup = {"until": 0.0}

        def consider(blocks) -> None:
            # Main-thread by construction: capture_turn's wait loop drives
            # flush_if_due via ui.tick(), so replies never race capture —
            # while we think and speak, the mic is PAUSED (half duplex).
            for text, _started_at, boundary, turns in blocks:
                now_ = time.time()
                if not wants_reply(boundary, turns, now_, followup["until"]):
                    if followup["until"] and now_ >= followup["until"]:
                        followup["until"] = 0.0
                        ui.status("Mode", "WAKE — say the wake phrase",
                                  "yellow")
                    continue
                if is_dismissal(text):
                    # say goodbye BACK, then close — closing silently read
                    # as broken in live use (2026-09-01)
                    ui.phase("goodbye…")
                    reply = think(llm, history, llm_user_text(text, turns,
                                                              boundary))
                    history[:] = trim_history(history)
                    speak(tts, mic, reply)
                    shown = Text()
                    shown.append("⏵ jaeger: ", style="bold magenta")
                    shown.append(reply)
                    ui.append(shown)
                    script_file.write(f"jaeger: {reply}\n")
                    jsonl.write(json.dumps({
                        "boundary": "assistant farewell", "text": reply,
                    }) + "\n")
                    followup["until"] = 0.0
                    ui.status("Mode", "WAKE — say the wake phrase", "yellow")
                    continue
                ui.phase("thinking…")
                t0 = time.perf_counter()
                reply = think(llm, history, llm_user_text(text, turns, boundary))
                history[:] = trim_history(history)
                think_s = time.perf_counter() - t0
                ui.phase(f"speaking (think {think_s:.1f}s)")
                speak(tts, mic, reply)
                bonus = (FOLLOWUP_QUESTION_BONUS_S
                         if reply.rstrip().endswith("?") else 0.0)
                followup["until"] = time.time() + FOLLOWUP_WINDOW_S + bonus
                ui.status("Mode", f"FOLLOW-UP — open "
                          f"{FOLLOWUP_WINDOW_S + bonus:.0f}s, no wake needed",
                          "green")
                shown = Text()
                shown.append("⏵ jaeger: ", style="bold magenta")
                shown.append(reply)
                ui.append(shown)
                script_file.write(f"jaeger: {reply}\n")
                jsonl.write(json.dumps({
                    "boundary": "assistant reply", "text": reply,
                    "think_s": round(think_s, 2),
                    "followup_until": round(followup["until"], 2),
                }) + "\n")
                ui.status("Mode", f"FOLLOW-UP — open {FOLLOWUP_WINDOW_S + bonus:.0f}s, no wake needed", "green")

        def flush_if_due() -> None:
            if builder.due(time.time()):
                blocks = builder.flush("long pause")
                emit(blocks)
                consider(blocks)
                ui.pending("")

        ui.on_activity = flush_if_due
        with ui.live(), MicStream(device_index) as mic:
            try:
                while True:
                    ui.phase("listening")
                    turn = capture_turn(
                        mic, threshold, ui, preview=None,
                        extra_hangover_ms=(CONV_PAD_MS if time.time()
                                           < followup["until"] else 0))
                    captured_at = time.time()
                    speech_ended_at = (
                        captured_at - turn.endpoint_wait_ms / 1000.0)
                    ui.phase("transcribing complete turn…")
                    text, _stt_ms = transcribe_turn(stt, turn)
                    if not text:
                        ui.phase("empty transcription ignored — listening")
                        continue
                    annot = annotator.annotate(turn, text, prev_end["t"])
                    prev_end["t"] = speech_ended_at
                    if is_stock_hallucination(text, annot.get("wpm")):
                        ui.phase("stock hallucination dropped — listening")
                        continue
                    if is_echo_garble(text, annot.get("wpm")):
                        ui.phase("implausible density dropped — echo garble")
                        continue
                    blocks = builder.push(text, turn.started_at,
                                          speech_ended_at, annot=annot)
                    emit(blocks)
                    consider(blocks)
                    # IN CONVERSATION, turns are actionable the moment they
                    # complete — waiting for the 3 s paragraph lull made the
                    # structured apps feel slower than plain 01 (live
                    # 2026-09-01). Outside the follow-up window the paragraph
                    # grouping (and HOLDING) is untouched: transcripts keep
                    # structure, conversation gets 01's turn-rate.
                    if (time.time() < followup["until"]
                            and builder.chunks
                            and not builder.holding(time.time())
                            and builder.turns
                            and builder.turns[-1].get("complete")):
                        blocks = builder.flush("conversation turn")
                        emit(blocks)
                        consider(blocks)
                    ui.pending(clean_join(builder.chunks)
                               if builder.chunks else "")
                    if builder.holding(time.time()):
                        ui.phase("HOLDING — user mid-thought, block open")
                    else:
                        ui.phase("committed text structured — listening")
            except KeyboardInterrupt:
                emit(builder.flush("session end"))

    ui.console.print(
        f"[dim]{n_blocks} dialogue paragraph(s) · saved to {log_path}[/]")
    return 0


# ── selftest — the structure rules, no mic, no model ───────────────────────
def selftest() -> int:
    checks = []

    def ok(condition, description):
        checks.append((bool(condition), description))

    # casing across merged chunks
    ok(clean_join(["I find exercise", "Really helps me de-stress."])
       == "I find exercise really helps me de-stress.",
       "mid-sentence continuation joins in lowercase")
    ok(clean_join(["What works for you?", "Deep breathing helps."])
       == "What works for you? Deep breathing helps.",
       "a finished sentence keeps the next chunk's capital")
    ok(clean_join(["we should ask", "I think so"])
       == "we should ask I think so", "'I' is never lowercased")

    # block assembly around silence
    builder = BlockBuilder(gap_s=6.0)
    ok(builder.push("first chunk", 100.0, 101.0) == [],
       "first chunk starts a block")
    ok(builder.push("second chunk", 103.0, 104.0) == [],
       "a quick follow-on joins the same block")
    done = builder.push("new thought", 115.0, 116.0)
    ok(len(done) == 1 and done[0][1] == 100.0,
       "a long gap flushes the block, stamped with when it BEGAN")
    tail = builder.flush()
    ok(len(tail) == 1 and "new thought" in tail[0][0],
       "flush drains the tail")

    # The user's two-person example: inferred turn boundaries without IDs.
    sample = (
        "Never tried it.",
        "Let's give it a shot.",
        "Also, what do you think about setting up an emergency fund?",
        "I think that's really important.",
        "How much should we aim to save?",
        "Financial experts usually recommend having three to six months of expenses saved up.",
        "That's quite a bit.",
        "It might take us a while to build that up.",
        "True, but we can start small.",
        "Maybe put aside 10% of our income each month?",
        "That sounds doable.",
        "We might need to cut back on some other things though.",
        "You're right.",
        "Let's go through our expenses and see where we can make cuts.",
    )
    dialogue = BlockBuilder(gap_s=6.0)
    records = []
    for index, utterance in enumerate(sample):
        started = 200.0 + index
        records.extend(dialogue.push(utterance, started, started + 0.5))
    records.extend(dialogue.flush())
    paragraphs = [record[0] for record in records]
    expected = [
        "Never tried it. Let's give it a shot. Also, what do you think about setting up an emergency fund?",
        "I think that's really important. How much should we aim to save?",
        "Financial experts usually recommend having three to six months of expenses saved up.",
        "That's quite a bit. It might take us a while to build that up.",
        "True, but we can start small. Maybe put aside 10% of our income each month?",
        "That sounds doable. We might need to cut back on some other things though.",
        "You're right. Let's go through our expenses and see where we can make cuts.",
    ]
    ok(paragraphs == expected,
       "questions and reply cues reproduce the requested dialogue grouping")

    # The renderer changes layout only: no speaker, boundary, or time metadata.
    block = render_block(expected[0])
    ok("UNIDENTIFIED" not in block.plain and "question" not in block.plain,
       "no speaker identity or heuristic annotation leaks into the transcript")
    rows = [row for row in block.plain.splitlines() if row.strip()]
    ok(all(len(row) <= WRAP_COL for row in rows),
       "paragraph text wraps at the readable column")

    # command-layer divergence: an addressed turn closes the open block and
    # flushes itself immediately, even mid-HOLD.
    b = BlockBuilder(gap_s=3.0)
    b.push("so what I want is", 0.0, 1.0,
           annot={"speaker": 1, "speaker_conf": 0.9, "complete": False,
                  "holding": True, "addressed": None})
    ok(b.holding(1.5), "incomplete turn holds the floor before the command")
    done = b.push("hey jaeger set a timer.", 2.0, 3.0,
                  annot={"speaker": 1, "speaker_conf": 0.9, "complete": True,
                         "holding": False, "addressed": "hey jaeger"})
    ok(len(done) == 2, "command flushes preceding block AND itself, at once")
    ok(done[0][2] == "before command" and done[1][2] == "addressed command",
       "boundaries name the command split")
    ok(done[0][3][0]["addressed"] is None and done[1][3][0]["addressed"],
       "the command turn record travels with the command block only")
    ok(not b.holding(3.1) and not b.chunks,
       "the command ends the hold and leaves the builder empty")
    done = b.push("just talking to myself.", 10.0, 11.0,
                  annot={"speaker": 1, "speaker_conf": 0.9, "complete": True,
                         "holding": False, "addressed": None})
    ok(done == [], "unaddressed speech still accumulates — no false flush")

    # respond policy — the half-duplex divergence
    T_DONE = {"complete": True, "speaker": 1, "speaker_conf": 0.9,
              "question": False, "wpm": 140}
    T_MID = {**T_DONE, "complete": False}
    ok(wants_reply("addressed command", [T_DONE], 100.0, 0.0),
       "addressed command always replies")
    ok(not wants_reply("long pause", [T_DONE], 100.0, 0.0),
       "unaddressed block outside follow-up stays quiet")
    ok(wants_reply("long pause", [T_DONE], 100.0, 110.0),
       "complete block inside the follow-up window replies without a wake")
    ok(not wants_reply("question", [T_MID], 100.0, 110.0),
       "incomplete mid-thought never replies — HOLDING protects the pause")
    ok(wants_reply("question", [T_MID, T_DONE], 100.0, 110.0),
       "a held thought, continued and finished, gets its answer")
    ok(wants_reply("long pause", [T_MID], 100.0, 110.0),
       "a trailed-off thought (hold expired, 8 s silent) finally replies")
    ok(is_dismissal("okay goodbye jaeger.") and not is_dismissal("set a timer."),
       "dismissal closes the window; ordinary commands do not")
    line = context_line([{**T_DONE, "question": True, "prosody": "rising",
                          "disfluencies": 2, "latched": True,
                          "pause_before_ms": 800}], "question")
    ok(line.startswith("[context: speaker=S1") and "question=yes" in line
       and "prosody=rising" in line and line.endswith("]"),
       "structured context rides one bracketed line")
    globals()["STRUCTURED_CONTEXT"] = False
    plain = llm_user_text("hi.", [T_DONE], "long pause")
    globals()["STRUCTURED_CONTEXT"] = True
    ok(plain == "hi." and llm_user_text("hi.", [T_DONE], "long pause")
       .startswith("[context:"), "--plain strips the addon cleanly")
    ok(clean_for_tts("**bold** and `code`") == "bold and code",
       "markdown never reaches the speaker")

    ok(endpoint_reason(speech_frames=20, silent_frames=17,
                       total_frames=40) == "silence",
       "the shared endpoint rule is reachable and sane")

    # speaker clustering v2 — driven by the 2026-08-31 live failure
    def _voice(f0, gain=0.08, secs=1.2):
        t = np.arange(int(16000 * secs)) / 16000
        sig = sum(a * np.sin(2 * np.pi * f0 * k * t)
                  for k, a in [(1, 1.0), (2, 0.5), (3, 0.25)])
        return (gain * sig / 1.75 * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
                ).astype(np.float32)
    ann = TurnAnnotator()
    s1, _ = ann.speaker(_voice(125))
    s2, _ = ann.speaker(_voice(210))
    ok(s1 == 1 and s2 == 2,
       "the live-measured pitch gap (125 vs 210 Hz) splits into two speakers")
    s3, c3 = ann.speaker(_voice(125, gain=0.28))
    ok(s3 == 1 and c3 > 0.5,
       "same voice 3.5x louder stays the same speaker — gain-invariant")
    s4, _ = ann.speaker(_voice(128))
    ok(s4 == 1, "a nearby pitch (128 Hz) merges — no oversegmentation")

    # voice-change endpoint — latched dialogue must split without silence
    def _fchunks(sig):
        return [sig[i:i + 480] for i in range(0, len(sig) // 480 * 480, 480)]
    sen = VoiceChangeSentry()
    ab = np.concatenate([_voice(125, secs=3.0), _voice(210, secs=3.0)])
    grown, vc_split = [], None
    for fr_ in _fchunks(ab):
        grown.append(fr_)
        vc_split = sen.maybe_split(grown)
        if vc_split is not None:
            break
    ok(vc_split is not None and abs(vc_split * 0.03 - 3.0) <= 1.5,
       "back-and-forth with no gap splits near the true voice boundary")
    sen = VoiceChangeSentry()
    same, vc2 = [], None
    for fr_ in _fchunks(_voice(125, secs=6.0)):
        same.append(fr_)
        vc2 = sen.maybe_split(same)
        if vc2 is not None:
            break
    ok(vc2 is None, "six seconds of one voice never false-splits")

    # tail view — the newest block must never scroll out of sight
    _blk = lambda n: Text("x\n" * (n - 1) + "x")
    many = [_blk(6) for _ in range(30)]
    t = tail_blocks(many, 24)
    ok(t and t[-1] is many[-1] and len(t) == 4,
       "line budget keeps exactly the newest blocks that fit")
    ok(tail_blocks([_blk(50)], 10) == [many[0]] or
       len(tail_blocks([_blk(50)], 10)) == 1,
       "a single oversized block still shows rather than blanking the panel")
    ok(tail_blocks([], 24) == [], "empty transcript renders the placeholder")

    ok(match_wake("okay google what time is it") is not None
       and match_wake("hey google what time is it")[0] == "hey google",
       "family wake names fire — the live 'hey google' miss is covered")
    ok(match_wake("aaron do you know the time") is None,
       "a bare name with no wake prefix stays conversation, not command")

    row = context_row({"speaker": 2, "speaker_conf": 0.47, "wpm": 142,
                       "prosody": {"pitch_hz": 203.0}, "question": True})
    ok("S2 · 47%" in row.plain and "203Hz" in row.plain
       and "question" in row.plain,
       "context row carries speaker and prosody under the paragraph")

    ok(endpoint_reason(speech_frames=20, silent_frames=17, total_frames=40,
                       hangover_ms=900) is None
       and endpoint_reason(speech_frames=20, silent_frames=31,
                           total_frames=52, hangover_ms=900) == "silence",
       "conversation pad stretches the endpoint; silence still ends it")

    ok(render_line("hey google what time is it").plain.startswith("Command:"),
       "wake line renders 05's Command format")
    ok(render_line("just chatting").plain.startswith("Ignored (no wake):"),
       "no-wake line renders 05's Ignored format")
    ok(render_followup_line("what about tomorrow").plain
       .startswith("Follow-up:"),
       "follow-up turns say Follow-up, not Ignored")

    ok(is_stock_hallucination("Thank you.", 45)
       and is_stock_hallucination("Okay.", 29),
       "slow stock phrases are the silence artifact — dropped")
    ok(not is_stock_hallucination("Thank you.", 150)
       and not is_stock_hallucination("please check the calendar.", 45),
       "a genuinely spoken thanks, and slow real content, both survive")

    ok(match_wake_span("Whisper, what are you doing?") is not None,
       "bare name in address position wakes (live 2026-09-01)")
    ok(match_wake_span("i think the whisper model is nice") is None,
       "a wake name mid-sentence never wakes")

    ok(_agc_gain(0.002, 0.002) <= 5.01 and _agc_gain(0.01, 0.001) == 6.0
       and _agc_gain(0.5, 0.001) == 1.0,
       "AGC clamp: idle noise can never be lifted past the gates (r#3)")

    b6 = BlockBuilder(gap_s=3.0)
    done6 = b6.push("What time is it? Also set an alarm.", 0.0, 2.0,
                    annot={"speaker": 1, "speaker_conf": 0.9,
                           "complete": True, "holding": False,
                           "addressed": None})
    ok(done6 and all(blk[3] for blk in done6) and b6.turns,
       "question split carries the annotation into every piece (r#6)")

    ok(is_echo_garble("i am going to go to the top of the top.", 1053)
       and not is_echo_garble("hey whisper can you tell me a story?", 400)
       and not is_echo_garble("yes, please.", 700),
       "impossible density drops; fast real speech and short bursts survive")

    ok(wants_reply("conversation turn", [T_DONE], 100.0, 110.0)
       and not wants_reply("conversation turn", [T_MID], 100.0, 110.0),
       "conversation-turn flushes reply at turn rate; holding still waits")

    for good, what in checks:
        print(f"  {'PASS' if good else 'FAIL'}  {what}")
    bad = sum(1 for g, _ in checks if not g)
    print(f"\n{len(checks)-bad}/{len(checks)} checks passed")
    return 1 if bad else 0


def main() -> int:
    global LLM_MODEL_PATH, STRUCTURED_CONTEXT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--llm", choices=list(LLMS), default=DEFAULT_LLM,
                    help=f"which local LLM to load (default {DEFAULT_LLM})")
    ap.add_argument("--plain", action="store_true",
                    help="send the transcript only — no [context:] line")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    LLM_MODEL_PATH = LLMS[args.llm]
    if not LLM_MODEL_PATH.exists():
        raise SystemExit(f"missing model: {LLM_MODEL_PATH}")
    STRUCTURED_CONTEXT = not args.plain
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
