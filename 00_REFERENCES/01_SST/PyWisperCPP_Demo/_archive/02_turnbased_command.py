#!/usr/bin/env python3
"""Turn-based command reference — the STT half of ``voice_halfduplex.py``.

Renamed from ``command_halfduplex``: nothing here speaks (no LLM, no TTS), and
per DUPLEX.md duplex needs two directions — an ears-only app is simplex, so
the old name claimed a rung it never stood on. This file is the turn-based
capture reference the transcript family vendors its ears from.

Just press Run. There are no arguments and no microphone setup helper.

This intentionally stops at committed text:

    physical microphone -> calibrated RMS gate -> natural endpoint
    -> medium.en whole-turn transcription -> wake/command split -> display

There is no language model, response generation, speech synthesis, or
conversation loop. That makes this an input-only/simplex reference despite the
historical ``turnbased_command`` filename. Its purpose is to preserve and
isolate the transcription half of the accurate half-duplex voice application.
"""

from __future__ import annotations

import collections
import datetime
import json
import math
import queue
import re
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import sounddevice as sd
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


# ---------------------------------------------------------------------------
# Zero-argument configuration
# ---------------------------------------------------------------------------

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000

# CoreAudio's default Elgato input currently carries program audio on this Mac.
# Resolve the verified physical voice microphone by name so index changes do
# not break Run-button startup.
PREFERRED_INPUT_DEVICE = "HD Pro Webcam C920"

# This file is the non-streaming A/B baseline. The sibling
# voice_live_preview_halfduplex.py enables the one-model preview path
# before calling the same main(), keeping every other variable identical.
LIVE_STT = False
STT_MODEL = "medium.en"
PREVIEW_INTERVAL_S = 0.55
PREVIEW_MIN_SECONDS = 0.35
PREVIEW_LABEL = "550 ms cumulative snapshots"
MODE_LABEL = "COMMAND TRANSCRIPTION · STT REFERENCE"
CALIBRATION_SECONDS = 1.0
NOISE_MULTIPLIER = 1.35
NOISE_MARGIN = 0.008

PRE_ROLL_MS = 300
MIN_SPEECH_MS = 300
SILENCE_HANGOVER_MS = 500
MAX_UTTERANCE_MS = 30_000
ONSET_FRAMES = 2
POST_PADDING_MS = 250

WAKE_PHRASES = (
    "okay whisper",
    "ok whisper",
    "hey whisper",
)
WAKE_NAME_THRESHOLD = 0.78

# Keep the reference focused on the two wake names used during development.
# A two-word trigger avoids turning ordinary mentions of a name into commands.
WAKE_PREFIXES = ("ok", "okay", "hey")
WAKE_NAMES = ("whisper", "jaeger", "yeager", "yager", "jager", "yaeger")


# ---------------------------------------------------------------------------
# Small local UI — deliberately independent of the Voice LLM production app
# ---------------------------------------------------------------------------

class TranscriptionUI:
    def __init__(self) -> None:
        self.console = Console()
        self._status = {
            "Wake phrase": ("okay whisper / hey jaeger", "cyan"),
            "Mode": ("WAKE — waiting for addressed command", "yellow"),
            "Model": (f"{STT_MODEL} authoritative whole-turn STT", "green"),
            "Microphone": ("starting", "cyan"),
            "Endpoint": (f"RMS gate · {SILENCE_HANGOVER_MS} ms silence", "green"),
        }
        self._latency = {"Endpoint wait": None, "STT": None}
        self._lines: list[tuple[str, str, str | None]] = []
        self._provisional = ""
        self._phase = "starting"
        self._phase_at = time.perf_counter()
        self._note = ""
        self._wake: tuple[str, float] | None = None
        self._live: Live | None = None

    def status(self, key: str, value: str, style: str = "white") -> None:
        self._status[key] = (value, style)
        self._refresh()

    def phase(self, text: str) -> None:
        self._phase = text
        self._phase_at = time.perf_counter()
        self._refresh()

    def provisional(self, text: str) -> None:
        self._provisional = text
        self._refresh()

    def live_transcript(self, _committed: list[str], pending: str) -> None:
        self.provisional(pending)

    def said(self, who: str, text: str, highlight: str | None = None) -> None:
        self._provisional = ""
        self._lines.append((who, text, highlight))
        self._refresh()

    def wake(self, phrase: str) -> None:
        self._wake = (phrase, time.perf_counter())
        self._refresh()

    def latency(self, key: str, ms: float | None) -> None:
        self._latency[key] = ms
        self._refresh()

    def note(self, text: str) -> None:
        self._note = text
        self._refresh()

    def tick(self) -> None:
        self._refresh()

    def _render(self):
        head = Table.grid(padding=(0, 2))
        for key, (value, style) in self._status.items():
            head.add_row(key, Text(value, style=style))
        if self._wake:
            phrase, heard_at = self._wake
            age = time.perf_counter() - heard_at
            style = "bold yellow" if age < 4 else "dim yellow"
            head.add_row("Wake", Text(f'✓ heard "{phrase}"', style=style))
        elapsed = time.perf_counter() - self._phase_at
        head.add_row(
            "Now",
            Text(f"{self._phase}   {elapsed:4.1f}s",
                 style="bold yellow" if elapsed > 1.5 else "bold green"),
        )

        committed = Table.grid(padding=(0, 1))
        for who, text, highlight in self._lines[-8:]:
            dim = who.startswith("Ignored")
            body = Text(text[:500], style="dim" if dim else "")
            if highlight:
                body.highlight_words(
                    [highlight], style="bold yellow on grey15",
                    case_sensitive=False)
            label_style = "dim" if dim else "bold green"
            committed.add_row(Text(f"{who}:", style=label_style), body)
        if not self._lines:
            committed.add_row(Text("—", style="dim"),
                              Text("nothing committed yet", style="dim"))

        latency = Table.grid(padding=(0, 2))
        for key, value in self._latency.items():
            rendered = f"{value:>8.0f} ms" if value is not None else "       — "
            latency.add_row(key, Text(rendered))

        panels = [
            Panel(head, title=MODE_LABEL, border_style="cyan"),
            Panel(latency, title="LATENCY", border_style="white"),
        ]
        if self._note:
            panels.append(Panel(Text(self._note, style="yellow"),
                                border_style="yellow"))
        panels.append(Panel(committed, title="COMMITTED", border_style="white"))
        panels.append(Panel(
            Text("say: okay whisper, followed by a command · Ctrl-C to quit",
                 style="dim"),
            border_style="dim",
        ))
        return Group(*panels)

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


def live_updater(ui: TranscriptionUI):
    def update(committed: list[str], pending: str) -> None:
        ui.live_transcript(committed, pending)
    return update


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


def session_log(app: str):
    """Append transcription decisions without importing the production app."""
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    path = log_dir / f"transcription_{datetime.date.today().isoformat()}.jsonl"
    handle = open(path, "a", buffering=1)
    write_lock = threading.Lock()

    def log(kind: str, text: str = "", **extra) -> None:
        record = {"t": time.time(), "app": app, "kind": kind,
                  "text": text, **extra}
        with write_lock:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path, log


# ---------------------------------------------------------------------------
# Microphone selection and calibration — kept in this app on purpose
# ---------------------------------------------------------------------------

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

    def _callback(self, indata, frames, _time_info, status) -> None:
        if status:
            print(f"[mic] {status}", file=sys.stderr, flush=True)
        if self.paused or frames != FRAME_SAMPLES:
            return
        self.q.put(indata.copy())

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


# ---------------------------------------------------------------------------
# Home-command endpoint
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapturedTurn:
    audio: np.ndarray
    started_at: float
    speech_ms: int
    endpoint_wait_ms: int
    peak_rms: float
    reason: str


def endpoint_reason(*, speech_frames: int, silent_frames: int,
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


# ---------------------------------------------------------------------------
# Wake matching and conversation
# ---------------------------------------------------------------------------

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


def main() -> int:
    # Fixed defaults: Run means run. This reference intentionally has no parser.
    device_index, device_info = resolve_input_device(PREFERRED_INPUT_DEVICE)

    console = Console()
    console.rule("[bold]Command transcription reference")
    console.print(
        f"[dim]Input only: microphone → endpoint → {STT_MODEL} → committed "
        "wake/command text[/dim]"
    )

    stt = load_stt()

    noise_floor, speech_threshold, calibration_peak = calibrate_noise_floor(
        device_index)
    print(
        f"[mic] [{device_index}] {device_info['name']} · "
        f"idle {noise_floor:.4f} · gate {speech_threshold:.4f} · "
        f"peak {calibration_peak:.4f}",
        flush=True,
    )

    ui = TranscriptionUI()
    ui.status("Model", (f"{STT_MODEL} preview + authoritative final"
                        if LIVE_STT else
                        f"{STT_MODEL} authoritative whole-turn final"),
              "green")
    ui.status("Microphone", f"[{device_index}] {device_info['name']}", "green")

    _log_path, log_event = session_log(Path(__file__).stem)
    log_event(
        "startup",
        microphone=device_info["name"],
        device=device_index,
        noise_floor=round(noise_floor, 6),
        speech_threshold=round(speech_threshold, 6),
        stt=STT_MODEL,
        live_stt=LIVE_STT,
        endpoint_ms=SILENCE_HANGOVER_MS,
    )

    preview = (MediumLivePreview(stt, live_updater(ui))
               if LIVE_STT else None)
    if preview is not None:
        preview.start()

    with ui.live(), MicStream(device_index) as mic:
        try:
            while True:
                ui.phase("listening")
                turn = capture_turn(mic, speech_threshold, ui,
                                    preview=preview)

                ui.latency("Endpoint wait", turn.endpoint_wait_ms)
                ui.phase("transcribing complete turn…")
                text, stt_ms = (preview.transcribe_final(turn)
                                if preview is not None
                                else transcribe_turn(stt, turn))
                ui.latency("STT", stt_ms)
                if not text:
                    ui.note("speech detected, but STT returned no text")
                    log_event("stt_empty", speech_ms=turn.speech_ms,
                              endpoint=turn.reason)
                    continue

                log_event(
                    "heard",
                    text=text,
                    speech_ms=turn.speech_ms,
                    endpoint_wait_ms=turn.endpoint_wait_ms,
                    stt_ms=round(stt_ms, 1),
                    peak_rms=round(turn.peak_rms, 6),
                )

                wake_hit = match_wake(text)
                if wake_hit is None:
                    ui.said("Ignored (no wake)", text)
                    ui.phase("heard, not addressed — say okay whisper")
                    log_event("ignored_no_wake", text=text)
                    continue

                heard_wake, command = wake_hit
                ui.wake(heard_wake)
                if command:
                    ui.said("Command", text, highlight=heard_wake)
                    log_event("command", text=text, command=command,
                              wake=heard_wake, stt_ms=round(stt_ms, 1))
                    ui.phase("command committed — waiting for wake phrase")
                    continue

                # Wake-only turns use the same authoritative full-turn STT for
                # the next utterance. Nothing is generated or played.
                ui.said("Wake only", text, highlight=heard_wake)
                ui.phase("wake heard — waiting up to 6s for command")
                command_turn = capture_turn(
                    mic, speech_threshold, ui, start_timeout_s=6.0,
                    preview=preview)
                if command_turn is None:
                    ui.note("no command heard — back to wake")
                    log_event("command_timeout", wake=heard_wake)
                    continue

                ui.latency("Endpoint wait", command_turn.endpoint_wait_ms)
                command, command_stt_ms = (
                    preview.transcribe_final(command_turn)
                    if preview is not None
                    else transcribe_turn(stt, command_turn))
                ui.latency("STT", command_stt_ms)
                if not command:
                    ui.note("command speech produced no transcript")
                    log_event("stt_empty", speech_ms=command_turn.speech_ms)
                    continue

                ui.said("Command", command)
                log_event("command", text=command, command=command,
                          wake=heard_wake,
                          stt_ms=round(command_stt_ms, 1))
                ui.phase("command committed — waiting for wake phrase")

        except KeyboardInterrupt:
            return 0
        finally:
            if preview is not None:
                preview.stop()
                preview.join(timeout=1.0)


if __name__ == "__main__":
    raise SystemExit(main())
