#!/usr/bin/env python3
"""Native speech-to-speech voice chat on MiniCPM-o 4.5 via llama.cpp-omni.

The cascade this replaces:

    mic -> VAD -> whisper -> TEXT -> llama.cpp -> TEXT -> kokoro -> speaker

What runs here:

    mic -> VAD -> [ MiniCPM-o 4.5 ] -> speaker
                    audio in, audio out, one model

Whisper and Kokoro are gone. Speech never round-trips through a text bottleneck,
so prosody, emphasis, and hesitation survive into the model's context — and the
reply voice is cloneable from a few seconds of reference audio (--ref-audio).

The engine runs **in-process** by default: libomni is loaded straight into this
Python process through ctypes (core/omni_native.py), so there is no HTTP server and
no subprocess anywhere in the path. Just run this file.

`--server` still exists for the HTTP path, but it is not the fast option and it
needs llama-omni-server started separately. Measured loopback overhead was only
~0.55ms, so the reason to prefer in-process is one less moving part, not speed.

One thing worth knowing before reading the code: the engine writes generated
speech to WAV files under <output_dir>/round_NNN/tts_wav/wav_N.wav. That is its
own audio path, in-process or not — so the watcher thread that plays them as
they appear is the streaming path, not a workaround.

Run it, say something, Ctrl-C to quit.
"""


import argparse
import collections
import os
import json
import queue
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import requests
import sounddevice as sd
import soundfile as sf
import webrtcvad

# ═══════════════════════════════════════════════════════════════════════════
# VENDORED CORE — this app is deliberately self-contained. Copy this ONE file
# into another project and it runs; no core/ package to carry along. The
# sections below are duplicated across the production apps BY DESIGN — they
# are the proven pieces (validated by jfk_regression.py and run_tests.sh).
# ═══════════════════════════════════════════════════════════════════════════

# ══ section: hardware.py ═════════════════════════════════════════════════════════════════════
"""Hardware and runtime inventory, reported at startup and saved into every session.

The point is that a latency number is meaningless without the machine it was
measured on. This reports what is actually true rather than what the spec
template expects — on Apple Silicon there is no VRAM and no CUDA, and saying
"CUDA: none" is more useful than omitting the field.
"""


import platform
import shutil
import subprocess
from pathlib import Path


def _sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def _torch_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"torch": "not installed", "cuda": "n/a", "mps": "n/a"}
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "none (no CUDA on this machine)",
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(getattr(torch.backends, "mps", None)
                              and torch.backends.mps.is_available()),
    }


def hardware_describe(omni_model: Path | None = None, llm_model: Path | None = None,
             extra: dict | None = None) -> dict:
    """extra: {label: path} for any other model files the app loads."""
    mem_bytes = _sysctl("hw.memsize")
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.mac_ver()[0] or 'n/a'})",
        "arch": platform.machine(),
        "cpu": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cpu_cores": _sysctl("hw.ncpu"),
        "ram_gb": round(int(mem_bytes) / 1024**3, 1) if mem_bytes.isdigit() else "unknown",
        "python": platform.python_version(),
    }
    info.update(_torch_info())

    # Apple Silicon has no discrete VRAM — the GPU shares system RAM. Reporting a
    # VRAM number here would be a fiction; the unified pool is the real limit.
    if info["arch"] == "arm64" and info["os"].startswith("Darwin"):
        info["gpu"] = f"{info['cpu']} integrated GPU (Metal)"
        info["vram"] = f"unified with system RAM ({info['ram_gb']} GB total)"
        info["inference_backend"] = "Metal (ggml/llama.cpp)"
    else:
        info["gpu"] = "unknown"
        info["vram"] = "unknown"
        info["inference_backend"] = "cpu/cuda (see torch fields)"

    info["models"] = {}
    named = [("minicpm_o_45", omni_model), ("legacy_llm", llm_model)]
    named += list((extra or {}).items())
    for label, path in named:
        if path is None:
            continue
        p = Path(path)
        info["models"][label] = {
            "path": str(p),
            "present": p.exists(),
            "size_gb": round(p.stat().st_size / 1024**3, 2) if p.exists() else None,
            "quantization": _quant_from_name(p.name),
            "precision": "int8" if "Q8" in p.name else
                         "int4" if "Q4" in p.name else
                         "fp16" if "F16" in p.name else "unknown",
        }

    info["disk_free_gb"] = round(shutil.disk_usage(Path.home()).free / 1024**3, 1)
    return info


def _quant_from_name(name: str) -> str:
    for tag in ("Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q4_0", "F16", "BF16"):
        if tag in name:
            return tag
    return "unknown"


# Whisper models are fetched automatically by pywhispercpp on first use, so a
# missing one is a slow first run, not a failure. GGUF paths are hand-configured
# and nothing will fetch them — those are fatal.
SELF_DOWNLOADING = ("stt_fast", "stt_accurate")


def hardware_require(info: dict, allow_missing: tuple[str, ...] = SELF_DOWNLOADING) -> None:
    """Abort now if a model that nothing will fetch for us is missing.

    Without this the app loads Whisper, spends a couple of seconds, then dies in
    llama.cpp with a bare ValueError. But refusing to start over a model that
    downloads itself would block the very run that fixes it.
    """
    models_ = info.get("models", {})
    fatal = [(k, m["path"]) for k, m in models_.items()
             if not m["present"] and k not in allow_missing]
    later = [(k, Path(m["path"]).name) for k, m in models_.items()
             if not m["present"] and k in allow_missing]

    if later:
        names = ", ".join(f"{k} ({n})" for k, n in later)
        print(f"\n  note: {names} will be downloaded on first use "
              f"— the first run will be slower.\n")
    if not fatal:
        return
    lines = ["", "Cannot start — model file(s) not found:", ""]
    lines += [f"  {label:<14} {path}" for label, path in fatal]
    lines += ["", "Nothing will fetch these automatically. Fix the path at the "
              "top of this file, or download the model.", ""]
    raise SystemExit("\n".join(lines))


def hardware_render(info: dict) -> str:
    lines = [
        f"OS            {info['os']}  [{info['arch']}]",
        f"CPU           {info['cpu']}  ({info['cpu_cores']} cores)",
        f"RAM           {info['ram_gb']} GB",
        f"GPU           {info['gpu']}",
        f"VRAM          {info['vram']}",
        f"CUDA          {info.get('cuda', 'n/a')}",
        f"PyTorch       {info.get('torch', 'n/a')}  (mps={info.get('mps_available')})",
        f"Inference     {info['inference_backend']}",
        f"Disk free     {info['disk_free_gb']} GB",
    ]
    for label, m in info.get("models", {}).items():
        status = ("OK" if m["present"]
                  else "will download" if label in SELF_DOWNLOADING
                  else "MISSING")
        lines.append(
            f"{label:<13} {status}  {m['quantization']} / {m['precision']}"
            + (f"  {m['size_gb']} GB" if m["size_gb"] else ""))
    return "\n".join(lines)

# ══ section: voice_gate.py ═══════════════════════════════════════════════════════════════════
#!/usr/bin/env python3
"""Shared noise gating and wake-word logic for the voice demos.

voice_sequential_halfduplex.py and voice_sequential_fullduplex.py both need the same answer to one question:
is this segment someone talking to me, or is it the TV, music, or a keyboard?

Three cheap layers, in the order they should run. Anything a layer rejects never
reaches the expensive STT/LLM stages:

  1. speech_level()  - was it loud enough to be someone at the mic? You sit near
                       it; the TV does not. Distance is the cheapest signal there
                       is and it needs no model.
  2. is_non_speech() - did Whisper transcribe an event rather than words?
  3. find_wake()     - was the assistant actually addressed?

Nothing here imports the demos, so either file can use it standalone.
"""


import re
import time
from difflib import SequenceMatcher

import numpy as np


# -- level gating ------------------------------------------------------------
# Admission threshold = measured room floor * NOISE_MARGIN, never below
# MIN_SPEECH_RMS. 2x, not 3x: on a real desk mic normal speech measures only
# ~2-3x the room floor, and 3x rejected genuine speech at 0.06-0.08 rms against
# a 0.029 floor. Raise toward 3 only if a TV is getting through.
NOISE_MARGIN = 2.0
MIN_SPEECH_RMS = 0.012
# Hard ceiling. Without it a noisy calibration window (a fan spinning up, a hot
# XLR preamp, someone talking) multiplies into a threshold near 1.0 that no real
# speech can clear — and every turn is then dropped, silently. Normal speech
# sits around 0.03-0.3 RMS, so anything above this is a failed calibration.
MAX_SPEECH_RMS = 0.10
CALIBRATION_SECONDS = 1.5

# Whisper wraps non-speech events in brackets: [BLANK_AUDIO], (clicking),
# [typing sounds], *sighs*. If nothing survives stripping those, it wasn't speech.
_BRACKETED_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*")


def is_non_speech(text: str) -> bool:
    return not _BRACKETED_RE.sub("", text).strip(" .,!?-\"'")


def speech_level(audio: np.ndarray, frame_samples: int) -> float:
    """Loudness of the loud part of a segment, ignoring its silence.

    Plain RMS over a whole segment is dragged down by pre-roll and hangover
    padding, so a short close-up word can score below long quiet noise. The 90th
    percentile frame tracks how loud the speaker actually was.
    """
    flat = np.asarray(audio, dtype=np.float32).reshape(-1)
    if flat.size == 0:
        return 0.0
    n_frames = flat.size // frame_samples
    if n_frames == 0:
        return float(np.sqrt(np.mean(np.square(flat))))
    frames = flat[: n_frames * frame_samples].reshape(n_frames, frame_samples)
    return float(np.percentile(np.sqrt(np.mean(np.square(frames), axis=1)), 90))


def calibrate_noise_floor(
    get_chunk,
    frame_samples: int,
    seconds: float = CALIBRATION_SECONDS,
    label: str = "gate",
) -> float:
    """Listen to the room for a moment and return the admission threshold.

    get_chunk() should return one audio chunk, or None if none is ready. Run this
    before the assistant starts responding, while the room is doing whatever it
    normally does — the TV can stay on, that is the point.
    """
    levels: list[float] = []
    deadline = time.time() + seconds
    while time.time() < deadline:
        chunk = get_chunk()
        if chunk is None:
            continue
        levels.append(speech_level(chunk, frame_samples))

    # Median, not p90: a floor is the quiet part of the window. Using a high
    # percentile made a single cough during calibration deafen the whole app.
    floor = float(np.median(levels)) if levels else 0.0
    raw = max(floor * NOISE_MARGIN, MIN_SPEECH_RMS)
    threshold = min(raw, MAX_SPEECH_RMS)
    print(f"[{label}] room floor {floor:.4f} -> admit above {threshold:.4f}",
          flush=True)
    if raw > MAX_SPEECH_RMS:
        print(f"[{label}] WARNING: calibration wanted {raw:.4f}, capped to "
              f"{MAX_SPEECH_RMS:.4f}. The room was not quiet, or mic gain is "
              f"high. Run production/mic_check.py if speech is not detected.",
              flush=True)
    return threshold


# -- wake word ---------------------------------------------------------------
# Whisper often mishears "jaeger" — covering common phonetic transcriptions so
# any of yeager/yager/jager/jaeger triggers the wake. Every phrase is two words
# on purpose: a bare name matches far too much TV dialogue.
# Demo-friendly: lots of trigger names so new users can just say something
# natural. Every phrase stays TWO words (prefix + name) — a bare name matches
# far too much TV dialogue.
_WAKE_PREFIXES = ("ok", "okay", "hey")
_ASSISTANT_NAMES = ("jaeger", "yeager", "yager", "jager",
                    "robot", "google", "siri", "jarvis", "computer")
WAKE_PHRASES = tuple(f"{p} {n}" for p in _WAKE_PREFIXES for n in _ASSISTANT_NAMES)
# Raise toward 0.85 if the TV trips the wake; lower toward 0.72 if yours doesn't fire.
WAKE_MATCH_THRESHOLD = 0.78


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def _match_wake(text: str) -> tuple[str, str] | None:
    """Return (phrase_as_heard, remainder) or None.

    phrase_as_heard is what the user actually said — for a fuzzy hit that is the
    misheard form ("hey yeager"), which is the useful thing to show them.
    """
    norm = normalize(text)
    for phrase in WAKE_PHRASES:
        idx = norm.find(phrase)
        if idx != -1:
            return phrase, norm[idx + len(phrase):].strip()
    # Fuzzy pass: the NAME may be misheard, but the PREFIX must be a real
    # prefix word. Whole-phrase fuzz let "the computer" match "hey computer"
    # (ratio ~0.84), which turns ordinary TV dialogue into wake events — a
    # hazard that grows with every name added to the demo list.
    tokens = norm.split()
    for phrase in WAKE_PHRASES:
        parts = phrase.split()
        n = len(parts)
        name = " ".join(parts[1:])
        for i in range(0, max(0, len(tokens) - n + 1)):
            if tokens[i] not in _WAKE_PREFIXES:
                continue
            cand = " ".join(tokens[i + 1:i + n])
            if SequenceMatcher(None, cand, name).ratio() >= WAKE_MATCH_THRESHOLD:
                return " ".join(tokens[i:i + n]), " ".join(tokens[i + n:]).strip()
    return None


def find_wake(text: str) -> tuple[bool, str]:
    """Return (matched, remainder_after_wake_phrase)."""
    hit = _match_wake(text)
    return (True, hit[1]) if hit else (False, "")


def find_wake_phrase(text: str) -> str | None:
    """Which wake phrase was heard, for display. None if no match."""
    hit = _match_wake(text)
    return hit[0] if hit else None

# ══ section: cui.py ══════════════════════════════════════════════════════════════════════════
"""Shared console UI for the voice apps.

One look across every app, and — more importantly — one place that guarantees
the thing you actually need while talking to a machine: **it always shows what
it is doing right now, and how long it has been doing it.**

A voice app that prints nothing between "you stopped talking" and "here is the
reply" is indistinguishable from one that did not hear you. The `Now` row and
its elapsed timer exist so that gap is never ambiguous.

Usage:

    ui = VoiceUI("Jaeger Voice Assistant", ["Wake", "Model", "Microphone"])
    with ui.live():
        ui.status("Model", "READY", "green")
        ui.phase("listening")
        ui.provisional("what time is")     # greyed, still being transcribed
        ui.said("User", "what time is it")
        ui.latency("First audio played", 812)
"""


import time
from contextlib import contextmanager

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


class VoiceUI:
    def __init__(self, title: str, status_rows: list[str],
                 latency_rows: list[str] | None = None,
                 footer: str = "Ctrl-C to quit",
                 history: int = 8, file=None) -> None:
        """file: render here instead of sys.stdout. voice_omni.py redirects
        fd 1 to a log file to silence the engine, and passes the saved console."""
        self.title = title
        self.console = Console(file=file) if file is not None else Console()
        self._status = {k: ("—", "white") for k in status_rows}
        self._status_order = list(status_rows)
        self._latency_order = latency_rows or []
        self._latency = {k: None for k in self._latency_order}
        self.footer = footer
        self.history = history
        self._lines: list[tuple[str, str, str | None]] = []
        self._provisional = ""
        self._phase = "starting"
        self._phase_at = time.perf_counter()
        self._note = ""
        self._wake: tuple[str, float] | None = None
        self._live: Live | None = None

    # -- mutations ---------------------------------------------------------
    def status(self, key: str, value: str, style: str = "white") -> None:
        self._status[key] = (value, style)
        self._refresh()

    def phase(self, text: str) -> None:
        """What it is doing *now*. Resets the elapsed timer."""
        self._phase = text
        self._phase_at = time.perf_counter()
        self._refresh()

    def provisional(self, text: str) -> None:
        """Unstable transcript — shown greyed so it reads as not-yet-committed."""
        self._provisional = text
        self._refresh()

    def said(self, who: str, text: str, highlight: str | None = None) -> None:
        """highlight: substring rendered in yellow — used for the wake phrase so
        you can see it was detected rather than having to guess."""
        self._provisional = ""
        self._lines.append((who, text, highlight))
        self._refresh()

    def wake(self, phrase: str) -> None:
        """Flash that a wake phrase was recognised, and what it heard."""
        self._wake = (phrase, time.perf_counter())
        self._refresh()

    def latency(self, key: str, ms: float | None) -> None:
        self._latency[key] = ms
        self._refresh()

    def reset_latency(self) -> None:
        self._latency = {k: None for k in self._latency_order}
        self._refresh()

    def note(self, text: str) -> None:
        """One-line warning under the transcript (dropped audio, errors)."""
        self._note = text
        self._refresh()

    def clear(self) -> None:
        self._lines.clear()
        self._provisional = ""
        self._refresh()

    # -- rendering ---------------------------------------------------------
    def _render(self):
        # Fit the terminal or Live cannot redraw in place: a frame taller than
        # the screen gets PRINTED each refresh instead of updated, duplicating
        # the panel endlessly. Budget rows, shrink history, and drop the
        # latency panel before ever exceeding the height.
        height = max(self.console.size.height, 10)
        head_rows = len(self._status_order) + 1 + (1 if self._wake else 0) + 2
        live_overhead = (1 if self._provisional else 0) + 2
        footer_rows = 3
        note_rows = 3 if self._note else 0
        lat_rows = (len(self._latency_order) + 2) if self._latency_order else 0

        budget = height - head_rows - live_overhead - footer_rows - 3
        show_note = self._note and budget - note_rows >= 4
        if show_note:
            budget -= note_rows
        show_latency = bool(self._latency_order) and budget - lat_rows >= 3
        if show_latency:
            budget -= lat_rows
        hist = max(1, min(self.history, budget))
        return self._render_panels(hist, show_latency, show_note)

    def _render_panels(self, history_lines: int, show_latency: bool,
                       show_note: bool = True):
        head = Table.grid(padding=(0, 2))
        for k in self._status_order:
            v, style = self._status[k]
            head.add_row(k, Text(v, style=style))
        if self._wake:
            phrase, at = self._wake
            age = time.perf_counter() - at
            head.add_row("Wake", Text(f'✓ heard "{phrase}"',
                                      style="bold yellow" if age < 4 else "dim yellow"))
        held = time.perf_counter() - self._phase_at
        # Amber once a phase has run longer than feels instant, so a stall is
        # visible rather than looking like a frozen app.
        head.add_row("Now", Text(f"{self._phase}   {held:4.1f}s",
                                 style="bold yellow" if held > 1.5 else "bold green"))

        # Two zones, deliberately separate: LIVE holds only the ACTIVE window
        # (text still forming, may change); COMMITTED holds settled lines that
        # will never be revised. Mixing them made commits invisible and the
        # live window unclear about what was final.
        live = Text(self._provisional + " ▌", style="italic") \
            if self._provisional else Text("—  (listening)", style="dim")

        committed = Table.grid(padding=(0, 1))
        for who, what, hl in self._lines[-history_lines:]:
            dim = who.lower().startswith(("ignored", "noise", "dropped", "environment", "heard"))
            body = Text(what[:400], style="dim" if dim else "")
            if hl:
                body.highlight_words([hl], style="bold yellow on grey15")
            style = ("dim" if dim else
                     "bold magenta" if who == "User" else "bold green")
            committed.add_row(Text(f"{who}:", style=style), body)
        if not self._lines:
            committed.add_row(Text("—", style="dim"),
                              Text("nothing committed yet", style="dim"))

        # Messaging-app order: history (COMMITTED) on top, the active window
        # (LIVE) at the bottom like an input field.
        panels = [Panel(head, title=self.title, border_style="cyan"),
                  Panel(committed, title="COMMITTED", border_style="white"),
                  Panel(live, title="LIVE — forming now", border_style="yellow")]

        if self._latency_order and show_latency:
            lat = Table.grid(padding=(0, 2))
            for k in self._latency_order:
                v = self._latency.get(k)
                lat.add_row(k, Text(f"{v:>8.0f} ms" if v is not None else "       — "))
            panels.append(Panel(lat, title="LATENCY", border_style="white"))

        if self._note and show_note:
            panels.append(Panel(Text(self._note, style="yellow"), border_style="yellow"))
        panels.append(Panel(Text(self.footer, style="dim"), border_style="dim"))
        return Group(*panels)

    def _refresh(self) -> None:
        if self._live is not None:
            self._live.update(self._render())

    @contextmanager
    def live(self, refresh_per_second: int = 8):
        """Enter the live display. The elapsed timer ticks on its own."""
        with Live(self._render(), console=self.console,
                  refresh_per_second=refresh_per_second,
                  vertical_overflow="crop") as live:
            self._live = live
            try:
                yield self
            finally:
                self._live = None

    def tick(self) -> None:
        """Call periodically so the elapsed timer advances while idle."""
        self._refresh()

# ══ section: session_log.py ══════════════════════════════════════════════════════════════════
"""Shared append-only session log: everything HEARD, tagged by what became of it.

    context       sent to the LLM (real, addressed speech)
    noise         heard clearly, but not addressed to the agent (no wake phrase)
    environment   non-speech sound — clapping, clinking, typing
    gate_dropped  below the level gate (never transcribed; level recorded)
    turn_sent     omni only — a turn's audio went to the model (no transcript
                  exists, so seconds are logged instead of text)
    reply         what the assistant said back

One jsonl file per day, shared by every app (each line carries the app name),
so a whole day's audio environment can be audited or grouped by kind.
Nothing heard is ever silently discarded.
"""


import datetime
import json
import time
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"


def session_log(app: str):
    """Returns (path, log). log(kind, text="", **extra) appends one line."""
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"voice_{datetime.date.today().isoformat()}.jsonl"
    fh = open(path, "a", buffering=1)

    def log(kind: str, text: str = "", **extra) -> None:
        fh.write(json.dumps({"t": time.time(), "app": app, "kind": kind,
                             "text": text, **extra}) + "\n")
    return path, log

# ══ section: omni_native.py ══════════════════════════════════════════════════════════════════
#!/usr/bin/env python3
"""In-process bindings for llama.cpp-omni. No HTTP server, no subprocess.

Loads libomni_shim.dylib (see core/native/build.sh) and drives the engine's *duplex*
API directly, which is the surface that supports being interrupted:

    begin()                      start the session, optionally clone a voice
    push_frame(wav)              submit ~1s of audio, returns immediately
    wait_frame()                 get that frame's LISTEN/SPEAK decision + text
    stop_speak()                 cut the current utterance short (barge-in)

push and wait are decoupled on purpose: you keep pushing microphone frames while
the model is still deciding and speaking, which is what makes the interaction
full duplex rather than a turn-taking loop.

One thing the engine does NOT let us avoid: generated speech is written to WAV
files under <output_dir>/round_NNN/tts_wav/. That is the engine's own audio
path, in-process or not.
"""


import ctypes
from pathlib import Path

SHIM = Path(__file__).parent / "native" / "libomni_shim.dylib"

MEDIA_AUDIO = 1     # audio only — skips the vision encoder entirely
MEDIA_OMNI = 2      # audio + vision


class OmniResult(ctypes.Structure):
    """Mirrors OmniDuplexFrameResult across the C ABI."""
    _fields_ = [
        ("user_seq", ctypes.c_longlong),
        ("frame_id", ctypes.c_longlong),
        ("ok", ctypes.c_int),
        ("is_speak", ctypes.c_int),
        ("ms_total", ctypes.c_double),
        ("text", ctypes.c_char * 2048),
    ]


def _load() -> ctypes.CDLL:
    if not SHIM.exists():
        raise RuntimeError(
            f"{SHIM.name} not built. Run: bash {SHIM.parent / 'build.sh'}")
    lib = ctypes.CDLL(str(SHIM))
    lib.omni_c_init.restype = ctypes.c_void_p
    lib.omni_c_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_char_p]
    lib.omni_c_duplex_begin.restype = ctypes.c_int
    lib.omni_c_duplex_begin.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.omni_c_push_frame.restype = ctypes.c_longlong
    lib.omni_c_push_frame.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_longlong]
    lib.omni_c_wait_frame.restype = ctypes.c_int
    lib.omni_c_wait_frame.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                      ctypes.POINTER(OmniResult)]
    lib.omni_c_stop_speak.restype = ctypes.c_int
    lib.omni_c_stop_speak.argtypes = [ctypes.c_void_p]
    lib.omni_c_drain_audio.restype = ctypes.c_int
    lib.omni_c_drain_audio.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.omni_c_duplex_end.argtypes = [ctypes.c_void_p]
    lib.omni_c_free.argtypes = [ctypes.c_void_p]
    lib.omni_c_stream_prefill.restype = ctypes.c_int
    lib.omni_c_stream_prefill.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.omni_c_stream_decode.restype = ctypes.c_int
    lib.omni_c_stream_decode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.omni_c_pop_text.restype = ctypes.c_int
    lib.omni_c_pop_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.omni_c_reset_turn.argtypes = [ctypes.c_void_p]
    lib.omni_c_set_language.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    return lib


class OmniNative:
    """The engine, running inside this process."""

    def __init__(
        self,
        llm_path: Path,
        output_dir: Path,
        media_type: int = MEDIA_AUDIO,
        duplex: bool = True,
        n_ctx: int = 4096,
        n_threads: int = 0,
        language: str = "en",
    ) -> None:
        self.lib = _load()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.duplex = duplex
        self._seq = 0
        self._in_session = False

        # n_ctx must be non-zero. At 0 the engine loads, accepts frames, and
        # then generates absolutely nothing, with no error anywhere.
        self.ctx = self.lib.omni_c_init(
            str(llm_path).encode(), media_type, 1, int(duplex),
            n_ctx, n_threads, str(self.output_dir).encode())
        if not self.ctx:
            raise RuntimeError(f"omni_init failed for {llm_path}")

        # The engine ships with CHINESE system prompts as the default, so
        # without this it answers in Chinese regardless of what you say. Must
        # happen before the cnt=0 prefill, which is what installs the prompt.
        self.set_language(language)

    def set_language(self, lang: str = "en") -> None:
        """'en' or 'zh'. Resets the system prompt, so call before prefill(0)."""
        self.lib.omni_c_set_language(self.ctx, lang.encode())

    def begin(self, ref_audio: Path | None = None) -> None:
        """Start a duplex session. ref_audio clones that speaker's voice."""
        voice = str(ref_audio).encode() if ref_audio else None
        if not self.lib.omni_c_duplex_begin(self.ctx, voice, str(self.output_dir).encode()):
            raise RuntimeError("omni_duplex_session_begin failed "
                               "(needs duplex=True and a valid ref audio)")
        self._in_session = True

    def push_frame(self, wav_path: Path) -> int:
        """Submit ~1s of audio. Returns a frame id; does not wait for the LLM."""
        self._seq += 1
        fid = self.lib.omni_c_push_frame(self.ctx, str(wav_path).encode(), self._seq)
        if fid < 0:
            raise RuntimeError("push_frame failed — is the session started?")
        return fid

    def wait_frame(self, timeout_ms: int = -1) -> OmniResult | None:
        """Pop the next frame result in push order. None on timeout."""
        out = OmniResult()
        if not self.lib.omni_c_wait_frame(self.ctx, timeout_ms, ctypes.byref(out)):
            return None
        return out

    def stop_speak(self) -> bool:
        """Cut the current utterance short."""
        return bool(self.lib.omni_c_stop_speak(self.ctx))

    def drain_audio(self, max_wait_ms: int = 120000, idle_ms: int = 1500) -> bool:
        return bool(self.lib.omni_c_drain_audio(self.ctx, max_wait_ms, idle_ms))

    # -- simplex (turn-based) path -----------------------------------------
    # The verified path. Duplex only speaks when the model decides to, and that
    # decision needs wall-clock-paced frames (confirmed 2026-08-20 by the
    # Full Duplex GUI's --selftest); simplex always responds.
    def prefill(self, wav_path: Path, cnt: int) -> None:
        """cnt=0 installs the system prompt and sets the voice-clone reference."""
        if not self.lib.omni_c_stream_prefill(self.ctx, str(wav_path).encode(), cnt):
            raise RuntimeError(f"stream_prefill failed (cnt={cnt})")

    def decode(self, round_idx: int = 0) -> None:
        """Blocking. Speech lands as WAVs under round_dir(round_idx)."""
        if not self.lib.omni_c_stream_decode(
                self.ctx, str(self.output_dir).encode(), round_idx):
            raise RuntimeError("stream_decode failed — was n_ctx set?")

    def pop_text(self) -> str | None:
        buf = ctypes.create_string_buffer(4096)
        if not self.lib.omni_c_pop_text(self.ctx, buf, len(buf)):
            return None
        return buf.value.decode(errors="replace")

    def warmup(self, ref_audio: Path, round_idx: int = 0) -> float:
        """Run one throwaway turn through every stage before the user speaks.

        Loading the weights is not the same as being ready: Metal compiles each
        compute pipeline lazily on first use, and the TTS / Token2Wav threads
        only spawn inside the first decode. Without this, all of that lands on
        the user's first sentence and inflates time-to-first-audio.

        Exercises prefill -> LLM decode -> TTS -> Token2Wav -> wav write, then
        resets so the real conversation starts on a clean turn.

        Uses round 0 and the caller must continue from round 1. The engine's
        round counter only moves forward — warming at a high round and then
        decoding at a lower one silently produces no audio.
        """
        import time
        t0 = time.perf_counter()
        self.prefill(ref_audio, 0)          # system prompt
        self.prefill(ref_audio, 1)          # real speech, so TTS actually runs
        self.decode(round_idx=round_idx)
        while self.pop_text() is not None:  # drain, discard
            pass
        self.drain_audio(max_wait_ms=60000, idle_ms=800)
        # Deliberately NO reset_turn()/prefill(0) here. stream_prefill(index=0)
        # blocks waiting on the previous round's TTS, and issuing it right after
        # a warmup decode deadlocks the next turn. The warmup turn simply
        # becomes turn 0 of the conversation; callers continue from round 1 and
        # keep counting cnt forward.
        self.cnt_after_warmup = 2
        return time.perf_counter() - t0

    def reset_turn(self) -> None:
        self.lib.omni_c_reset_turn(self.ctx)

    def round_dir(self, round_idx: int = 0) -> Path:
        return self.output_dir / f"round_{round_idx:03d}" / "tts_wav"

    def close(self) -> None:
        if self.ctx:
            if self._in_session:
                self.lib.omni_c_duplex_end(self.ctx)
                self._in_session = False
            self.lib.omni_c_free(self.ctx)
            self.ctx = None

    def __enter__(self) -> "OmniNative":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

# ══ section: audio_io.py ═════════════════════════════════════════════════════════════════════
"""Shared microphone and speaker, used identically by both backends.

This is the single most important file for experimental validity: if A and B
captured or played audio differently, every latency number would be comparing
audio stacks rather than architectures. Both backends get the same mic frames
from the same stream and push audio into the same playback queue.

Capture is 16 kHz mono — what both whisper.cpp and MiniCPM's audio encoder want.
Callers hand us 24 kHz audio (what Kokoro and MiniCPM's vocoder emit) and we
resample once, identically for every backend.

**One duplex stream, not two.** Input and output share a single callback, so the
speaker signal is sample-aligned with the microphone signal in the same instant.
That alignment is what makes acoustic echo cancellation possible: Speex (via
pyaec) is handed exactly the audio we just played and subtracts it from what the
mic heard. Two independent streams cannot do this — their clocks drift and there
is no common reference — which is why an energy-ratio guard was previously the
best available and the assistant kept interrupting itself.

The mic callback never blocks on inference or playback: it cancels echo, drops
frames into a queue, and returns.
"""


import queue
import sys
import threading
import time

import numpy as np
import sounddevice as sd

CAPTURE_RATE = 16000
PLAYBACK_RATE = 24000            # what callers hand us; resampled to CAPTURE_RATE
FRAME_MS = 30
FRAME_SAMPLES = CAPTURE_RATE * FRAME_MS // 1000

# Speex AEC works on 10 ms int16 frames. Three of them make one VAD frame.
AEC_FRAME_MS = 10
AEC_FRAME_SAMPLES = CAPTURE_RATE * AEC_FRAME_MS // 1000
AEC_FRAMES_PER_VAD = FRAME_MS // AEC_FRAME_MS
AEC_FILTER_LENGTH = 3200         # ~200 ms tail — covers typical room reflections


class SharedAudio:
    """One mic stream in, one speaker stream out, shared across backends."""

    def __init__(self, on_frame=None, aec: bool = True) -> None:
        self.on_frame = on_frame            # called from the mic thread, must be fast
        self.mic_q: queue.Queue[np.ndarray] = queue.Queue()
        self._play_q: queue.Queue[np.ndarray] = queue.Queue()
        self._current = np.zeros(0, dtype=np.float32)
        self._playing = threading.Event()
        self._lock = threading.Lock()
        self._generation = 0                # bumped on flush; stale audio is dropped
        self.on_playback_start = None
        self.on_playback_stop = None
        self._announced = False
        self.underruns = 0
        self._pending: list[np.ndarray] = []

        self.aec = None
        if aec:
            try:
                import pyaec
                self.aec = pyaec.Aec(frame_size=AEC_FRAME_SAMPLES,
                                     filter_length=AEC_FILTER_LENGTH,
                                     sample_rate=CAPTURE_RATE,
                                     enable_preprocess=True)
            except Exception as exc:      # no pyaec -> degrade, do not crash
                print(f"[audio] AEC unavailable ({exc}); the assistant may hear "
                      f"itself — use headphones", file=sys.stderr)

        self._stream = sd.Stream(
            samplerate=CAPTURE_RATE, channels=(1, 1), dtype="float32",
            blocksize=AEC_FRAME_SAMPLES, callback=self._duplex_cb,
            latency=("low", "low"),
        )

    # -- one callback: play, then cancel that same audio out of the mic ------
    def _duplex_cb(self, indata, outdata, frames, time_info, status) -> None:
        if status:
            self.underruns += 1
        if frames != AEC_FRAME_SAMPLES:
            outdata.fill(0)
            return

        out = outdata[:, 0]
        filled = 0
        while filled < frames:
            if self._current.size == 0:
                try:
                    self._current = self._play_q.get_nowait()
                except queue.Empty:
                    break
            take = min(frames - filled, self._current.size)
            out[filled:filled + take] = self._current[:take]
            self._current = self._current[take:]
            filled += take
        out[filled:] = 0

        playing = filled > 0 or self._current.size > 0 or not self._play_q.empty()
        if playing and not self._announced:
            self._announced = True
            self._playing.set()
            if self.on_playback_start:
                self.on_playback_start()
        elif not playing and self._announced:
            self._announced = False
            self._playing.clear()
            if self.on_playback_stop:
                self.on_playback_stop()

        mic = indata[:, 0]
        if self.aec is not None:
            # `out` is exactly what the speaker is emitting this instant, so it
            # is the correct far-end reference. This is the whole reason the
            # streams are unified.
            pcm_mic = np.clip(mic * 32767, -32768, 32767).astype(np.int16)
            pcm_ref = np.clip(out * 32767, -32768, 32767).astype(np.int16)
            cleaned = self.aec.cancel_echo(pcm_mic.tolist(), pcm_ref.tolist())
            mic = np.asarray(cleaned, dtype=np.float32) / 32767.0
        else:
            mic = mic.copy()

        self._pending.append(mic)
        if len(self._pending) >= AEC_FRAMES_PER_VAD:
            frame = np.concatenate(self._pending[:AEC_FRAMES_PER_VAD])
            self._pending = self._pending[AEC_FRAMES_PER_VAD:]
            self.mic_q.put(frame)
            if self.on_frame is not None:
                self.on_frame(frame)

    def play(self, pcm: np.ndarray, generation: int | None = None,
             rate: int = PLAYBACK_RATE) -> None:
        """Queue float32 audio. Resampled once to the duplex stream's rate so
        every backend gets identical treatment."""
        with self._lock:
            if generation is not None and generation != self._generation:
                return
        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if rate != CAPTURE_RATE and audio.size:
            from scipy.signal import resample_poly
            audio = resample_poly(audio, up=CAPTURE_RATE, down=rate).astype(np.float32)
        with self._lock:
            self._play_q.put(audio)

    def flush_playback(self) -> None:
        """Stop speaking immediately. This is the barge-in primitive."""
        with self._lock:
            self._generation += 1
            while True:
                try:
                    self._play_q.get_nowait()
                except queue.Empty:
                    break
            self._current = np.zeros(0, dtype=np.float32)

    def generation(self) -> int:
        with self._lock:
            return self._generation

    def is_playing(self) -> bool:
        return self._playing.is_set()

    def wait_until_idle(self, timeout: float = 60.0) -> bool:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if not self.is_playing() and self._play_q.empty() and self._current.size == 0:
                return True
            time.sleep(0.01)
        return False

    def drain_mic(self) -> None:
        while True:
            try:
                self.mic_q.get_nowait()
            except queue.Empty:
                return

    def __enter__(self) -> "SharedAudio":
        self._stream.start()
        return self

    def __exit__(self, *exc) -> None:
        try:
            self._stream.stop(); self._stream.close()
        except Exception:
            pass


class TurnDetector:
    """VAD + level gate. Emits speech_start / last_meaningful / speech_end.

    Shared by both backends so endpoint detection is not a variable in the
    comparison. Backend B may additionally let the model decide when to speak;
    that is recorded separately rather than replacing these events.
    """

    def __init__(self, noise_threshold: float, hangover_ms: int = 700,
                 min_speech_ms: int = 400, max_speech_ms: int = 30000,
                 aggressiveness: int = 3, hard_max_speech_ms: int = 45000) -> None:
        import webrtcvad
        self.vad = webrtcvad.Vad(aggressiveness)
        self.noise_threshold = noise_threshold
        self.hangover_blocks = max(1, hangover_ms // FRAME_MS)
        self.min_blocks = max(1, min_speech_ms // FRAME_MS)
        self.max_blocks = max(self.min_blocks, max_speech_ms // FRAME_MS)
        self.hard_max_blocks = max(self.max_blocks, hard_max_speech_ms // FRAME_MS)
        self.reset()

    def reset(self) -> None:
        self.frames: list[np.ndarray] = []
        self.blocks = 0
        self.silent = 0
        self.in_speech = False
        self.last_voiced_block = 0

    def is_voiced(self, frame: np.ndarray) -> bool:
        pcm = (frame * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        return self.vad.is_speech(pcm, CAPTURE_RATE)

    def push(self, frame: np.ndarray) -> str | None:
        """Feed one 30ms frame. Returns 'start', 'end', or None."""
        voiced = self.is_voiced(frame)
        if voiced:
            if not self.in_speech:
                self.in_speech = True
                self.frames = []
                self.blocks = 0
                self.silent = 0
                self.frames.append(frame)
                self.blocks += 1
                self.last_voiced_block = self.blocks
                return "start"
            self.frames.append(frame)
            self.blocks += 1
            self.silent = 0
            self.last_voiced_block = self.blocks
            return None
        if self.in_speech:
            self.frames.append(frame)
            self.blocks += 1
            self.silent += 1
            # Silence ends the turn. Past the soft cap we still wait for a
            # pause; only the hard ceiling cuts mid-word.
            if self.blocks >= self.min_blocks and (
                    self.silent >= self.hangover_blocks
                    or (self.blocks >= self.max_blocks and self.silent >= 1)
                    or self.blocks >= self.hard_max_blocks):
                return "end"
        return None

    def audio(self) -> np.ndarray:
        return (np.concatenate(self.frames).astype(np.float32)
                if self.frames else np.zeros(0, dtype=np.float32))

    def trailing_silence_s(self) -> float:
        """How long we waited after the last voiced frame — the endpoint's cost."""
        return (self.blocks - self.last_voiced_block) * FRAME_MS / 1000.0


# voice_gate lives one level up in production/ — the same room-noise gate the
# cascade uses. A model that listens continuously still must not obey the TV.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# -- config -----------------------------------------------------------------
SERVER_URL = "http://127.0.0.1:8081"

LLM_GGUF = Path.home() / "models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"
OMNI_REPO = Path.home() / "GITHUB/llama.cpp-omni"
# -c is not optional: the server has no default context size, and with n_ctx=0
# prefill silently succeeds while decode generates nothing.
SERVER_CMD = (
    f"cd {OMNI_REPO} && ./build/bin/llama-omni-server -m {LLM_GGUF} "
    f"--port 8081 -c 4096"
)
# The engine's bundled reference is CHINESE speech, and it is prefilled into the
# system prompt as an audio embedding — which outweighs the English text prompt
# and makes the model reply in Chinese to English input. Ours is English.
DEFAULT_REF_AUDIO = Path(__file__).parent / "assets/ref_english.wav"
ENGINE_REF_AUDIO = OMNI_REPO / "tools/omni/assets/default_ref_audio/default_ref_audio.wav"

# Scratch dirs. Input chunks we write; output WAVs the server writes.
WORK_DIR = Path("/tmp/voice_omni")
IN_DIR = WORK_DIR / "in"
OUT_DIR = WORK_DIR / "out"

SAMPLE_RATE = 16000          # APM (whisper encoder) wants 16k
TTS_SAMPLE_RATE = 24000      # Token2Wav emits 24k
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
CHUNK_SECONDS = 1.0          # the engine slices audio into 1s chunks for APM

VAD_AGGRESSIVENESS = 3
SILENCE_HANGOVER_MS = 700    # how long to wait before deciding you're done
MIN_SPEECH_MS = 400
MAX_SPEECH_MS = 15000
PRE_ROLL_MS = 240

# media_type 1 = audio only, 2 = omni (audio + vision). Audio-only skips the
# vision encoder entirely: less memory, less prefill, faster first audio.
MEDIA_TYPE_AUDIO = 1


# -- omni HTTP client --------------------------------------------------------
class OmniClient:
    """Thin wrapper over llama-omni-server's /v1/stream/* endpoints.

    The contract is read from tools/server/server-omni.cpp, not guessed:
      omni_init -> loads models, sets duplex/TTS, fixes output_dir
      prefill   -> {"audio_path_prefix": <full wav path>, "cnt": <int>}
                   despite the name it is a full path, not a prefix; the
                   engine's own CLI does the %04d composition, the API does not.
      decode    -> SSE of {"content", "stop", "is_listen", "end_of_turn"}
    """

    def __init__(self, url: str = SERVER_URL, output_dir: Path = OUT_DIR) -> None:
        self.url = url.rstrip("/")
        self.output_dir = output_dir
        self.cnt = 0
        self.round_idx = 0

    def health(self) -> bool:
        try:
            return requests.get(f"{self.url}/health", timeout=2).json().get("status") == "ok"
        except Exception:
            return False

    def init(self, ref_audio: Path | None = None, duplex: bool = False) -> None:
        body = {
            "msg_type": MEDIA_TYPE_AUDIO,
            "use_tts": True,
            "duplex_mode": duplex,
            "output_dir": str(self.output_dir),
        }
        r = requests.post(f"{self.url}/v1/stream/omni_init", json=body, timeout=600)
        r.raise_for_status()

        # The cnt=0 prefill is what installs the system prompt — omni_init alone
        # does NOT do it over HTTP (the server parses `voice_audio` but never
        # passes it on), and without it decode generates nothing at all.
        # The WAV handed over here also becomes the reference voice the TTS
        # decoder clones; empty falls back to the engine's bundled default.
        self.cnt = 0
        if ref_audio is not None:
            sys.stderr.write(f"[omni] cloning voice from {ref_audio.name}\n")
        self.prefill(ref_audio if ref_audio is not None else DEFAULT_REF_AUDIO)

    def prefill(self, wav_path: Path) -> None:
        body = {"audio_path_prefix": str(wav_path), "cnt": self.cnt}
        r = requests.post(f"{self.url}/v1/stream/prefill", json=body, timeout=120)
        r.raise_for_status()
        self.cnt += 1

    def decode(self):
        """Yield text fragments. Speech is written to disk, not streamed here."""
        body = {"stream": True, "round_idx": self.round_idx}
        with requests.post(
            f"{self.url}/v1/stream/decode", json=body, stream=True, timeout=600
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    return
                ev = json.loads(payload)
                if ev.get("content"):
                    yield ev["content"]
                if ev.get("end_of_turn"):
                    return

    def round_dir(self) -> Path:
        return self.output_dir / f"round_{self.round_idx:03d}" / "tts_wav"


class NativeEngine:
    """In-process engine, exposing the same surface as OmniClient.

    Same call sequence as the HTTP path — the difference is that prefill/decode
    are direct C calls into libomni rather than requests. No server, no port,
    nothing to leave running when this process exits.
    """

    def __init__(self, llm_path: Path, output_dir: Path, duplex: bool = False,
                 n_ctx: int = 4096, language: str = "en",
                 warmup: bool = False) -> None:
        self.language = language
        self.warmup = warmup
        self.warm_s = None
        self.llm_path = Path(llm_path)
        self.output_dir = Path(output_dir)
        self.duplex = duplex
        self.n_ctx = n_ctx
        self.cnt = 0
        self.round_idx = 0
        self.eng: OmniNative | None = None

    def init(self, ref_audio: Path | None = None, duplex: bool = False) -> None:
        self.eng = OmniNative(self.llm_path, output_dir=self.output_dir,
                              media_type=MEDIA_AUDIO, duplex=self.duplex,
                              n_ctx=self.n_ctx, language=self.language)
        ref = ref_audio or DEFAULT_REF_AUDIO
        if ref_audio is not None:
            sys.stderr.write(f"[omni] cloning voice from {ref_audio.name}\n")
        if self.duplex:
            self.eng.begin(ref_audio=ref)
        else:
            if self.warmup:
                # KNOWN ISSUE: priming works (69 Metal pipelines compile here
                # instead of during your first sentence) but the turn that
                # follows deadlocks inside the engine — stream_prefill/decode
                # blocks waiting on the warmup round's TTS. Off by default
                # until that is resolved; the cascade apps prime fine.
                self.warm_s = self.eng.warmup(ref)
                self.cnt = self.eng.cnt_after_warmup
                self.round_idx = 1
            else:
                # cnt=0 installs the system prompt and the voice-clone reference.
                self.eng.prefill(ref, 0)
                self.cnt = 1

    def prefill(self, wav_path: Path) -> None:
        self.eng.prefill(wav_path, self.cnt)
        self.cnt += 1

    def decode(self):
        self.eng.decode(round_idx=self.round_idx)
        while (frag := self.eng.pop_text()) is not None:
            if not frag.startswith("__"):
                yield frag

    def round_dir(self) -> Path:
        return self.eng.round_dir(self.round_idx)

    def close(self) -> None:
        if self.eng:
            self.eng.close()
            self.eng = None


# -- speech playback ---------------------------------------------------------
class PersistentPlayer:
    """One output stream for the whole session.

    sd.play() opens and closes a fresh OutputStream per WAV chunk; doing that
    every second alongside a live InputStream eventually gets CoreAudio's
    PaErrorCode -9986 and kills the playback thread mid-reply.
    """

    def __init__(self, samplerate: int = TTS_SAMPLE_RATE) -> None:
        self._q: queue.Queue[np.ndarray] = queue.Queue()
        self._buf = np.zeros(0, dtype=np.float32)
        self.playing = threading.Event()
        self._stream = sd.OutputStream(samplerate=samplerate, channels=1,
                                       dtype="float32", blocksize=1024,
                                       callback=self._cb)

    def _cb(self, outdata, frames, time_info, status) -> None:
        out = outdata[:, 0]
        filled = 0
        while filled < frames:
            if self._buf.size == 0:
                try:
                    self._buf = self._q.get_nowait()
                except queue.Empty:
                    break
            n = min(frames - filled, self._buf.size)
            out[filled:filled + n] = self._buf[:n]
            self._buf = self._buf[n:]
            filled += n
        out[filled:] = 0
        if filled:
            self.playing.set()
        elif self._q.empty() and self._buf.size == 0:
            self.playing.clear()

    def play(self, audio: np.ndarray) -> None:
        self._q.put(np.asarray(audio, dtype=np.float32).reshape(-1))

    def wait_idle(self, timeout: float = 120.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if (not self.playing.is_set() and self._q.empty()
                    and self._buf.size == 0):
                return True
            time.sleep(0.02)
        return False

    def start(self) -> None:
        self._stream.start()

    def close(self) -> None:
        try:
            self._stream.stop(); self._stream.close()
        except Exception:
            pass


class WavStreamPlayer(threading.Thread):
    """Plays wav_N.wav files in index order as the engine writes them.

    Token2Wav emits one file per ~1s of speech, so watching the directory is how
    you get streaming playback. Files are polled until they're readable — a wav
    that just appeared may still be mid-write.
    """

    def __init__(self, watch_dir: Path, stop_event: threading.Event,
                 sink: "PersistentPlayer | None" = None) -> None:
        super().__init__(daemon=True)
        self.watch_dir = watch_dir
        self.stop_event = stop_event
        self.sink = sink              # None -> sd.play fallback (tests)
        self.first_audio_at: float | None = None

    def run(self) -> None:
        # Discover files rather than counting from wav_0: the engine names them
        # wav_{round*1000 + i}.wav, so turn 2 onward starts at wav_1000 and a
        # fixed counter silently plays nothing at all.
        played: set[Path] = set()
        grace = 0
        while not self.stop_event.is_set():
            pending = sorted(
                (p for p in self.watch_dir.glob("wav_*.wav") if p not in played),
                key=lambda p: int(p.stem.split("_")[1]))
            if not pending:
                # generation_done.flag can land a beat before the last wav is
                # flushed, so keep looking briefly rather than clipping a word.
                if (self.watch_dir / "generation_done.flag").exists():
                    grace += 1
                    if grace > 25:
                        return
                time.sleep(0.02)
                continue
            grace = 0
            for path in pending:
                played.add(path)
                audio = self._read_when_complete(path)
                if audio is None:
                    continue
                if self.first_audio_at is None:
                    self.first_audio_at = time.perf_counter()
                if self.sink is not None:
                    self.sink.play(audio)
                else:
                    sd.play(audio, samplerate=TTS_SAMPLE_RATE)
                    sd.wait()

    def _read_when_complete(self, path: Path, tries: int = 50):
        for _ in range(tries):
            if self.stop_event.is_set():
                return None
            try:
                audio, _sr = sf.read(path, dtype="float32")
                if audio.size:
                    return audio
            except Exception:
                pass
            time.sleep(0.02)
        return None


# -- mic capture and turn detection -----------------------------------------
class TurnRecorder:
    """Captures one user turn, gated the same way as the cascade.

    Level gate first (voice_gate), VAD second. The omni model listens
    continuously by design, but that is exactly why the gate still matters —
    without it a TV drives the conversation.
    """

    def __init__(self, noise_threshold: float, device: int | None = None,
                 say=None) -> None:
        # HALF-DUPLEX: set while the assistant is speaking. Without this the
        # mic heard the assistant's own cloned voice, treated it as a user
        # turn, and replied to itself in an endless loop.
        self.muted = False
        self._room_ema: float | None = None
        # say() must write to the real console: this reports dropped turns, and
        # burying that in the engine log recreates the silent-failure bug.
        self.say = say or (lambda *a, **k: print(*a, flush=True, **k))
        self.noise_threshold = noise_threshold
        self.vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.hangover_blocks = max(1, SILENCE_HANGOVER_MS // FRAME_MS)
        self.min_blocks = max(1, MIN_SPEECH_MS // FRAME_MS)
        self.max_blocks = max(self.min_blocks, MAX_SPEECH_MS // FRAME_MS)
        self.pre_roll_blocks = max(0, PRE_ROLL_MS // FRAME_MS)
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            blocksize=FRAME_SAMPLES, callback=self._cb, device=device,
        )

    def _cb(self, indata, frames, time_info, status) -> None:
        if self.muted:
            return
        if frames == FRAME_SAMPLES:
            self.q.put(indata.copy())

    def _is_speech(self, chunk: np.ndarray) -> bool:
        """VAD *and* level. WebRTC VAD alone calls almost every frame speech in
        a room with any noise floor, so end-of-turn never fires and the turn
        runs to MAX_SPEECH_MS. Requiring the frame to also be louder than the
        measured floor is what makes silence detectable."""
        pcm = (chunk[:, 0] * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        if not self.vad.is_speech(pcm, SAMPLE_RATE):
            return False
        return speech_level(chunk, FRAME_SAMPLES) >= self.noise_threshold * 0.6

    def drain(self) -> None:
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                return

    def next_turn(self, stop_event: threading.Event) -> np.ndarray | None:
        """Block until a turn completes; return it as float32 mono, or None."""
        pre_roll: collections.deque[np.ndarray] = collections.deque(
            maxlen=self.pre_roll_blocks)
        speech: list[np.ndarray] = []
        blocks = silent = 0
        in_speech = False

        while not stop_event.is_set():
            try:
                chunk = self.q.get(timeout=0.3)
            except queue.Empty:
                continue

            if self._is_speech(chunk):
                if not in_speech:
                    speech = list(pre_roll)
                    blocks = len(speech)
                    in_speech = True
                speech.append(chunk)
                blocks += 1
                silent = 0
            elif in_speech:
                speech.append(chunk)
                silent += 1
            else:
                pre_roll.append(chunk)
                # Adaptive gate: track the room on non-speech frames, clamped.
                lvl = float(np.sqrt(np.mean(np.square(chunk[:, 0]))))
                self._room_ema = (lvl if self._room_ema is None
                                  else 0.995 * self._room_ema + 0.005 * lvl)
                self.noise_threshold = min(
                    max(self._room_ema * NOISE_MARGIN, MIN_SPEECH_RMS),
                    MAX_SPEECH_RMS)
                continue

            done = blocks >= self.min_blocks and (
                silent >= self.hangover_blocks or blocks >= self.max_blocks)
            if done:
                audio = np.concatenate(speech, axis=0).reshape(-1)
                # Level gate last: cheapest to run, but it needs the whole turn
                # to judge how loud the speaker actually was.
                level = speech_level(audio, FRAME_SAMPLES)
                if level < self.noise_threshold:
                    # Never drop a turn silently — that is indistinguishable
                    # from a dead microphone from the outside.
                    self.say(f"[gate]   dropped {len(audio)/SAMPLE_RATE:.1f}s "
                             f"(level {level:.5f} < {self.noise_threshold:.5f}) "
                             f"— run tests/mic_check.py, or pass --threshold")
                    pre_roll.clear()
                    speech, blocks, silent, in_speech = [], 0, 0, False
                    continue
                return audio
        return None

    def __enter__(self) -> "TurnRecorder":
        self._stream.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stream.stop()
        self._stream.close()


def write_chunks(audio: np.ndarray, dest: Path, tag: str) -> list[Path]:
    """Split a turn into the ~1s WAV chunks the streaming APM expects."""
    n = int(SAMPLE_RATE * CHUNK_SECONDS)
    paths = []
    for i in range(0, max(len(audio), 1), n):
        piece = audio[i:i + n]
        if piece.size == 0:
            break
        path = dest / f"{tag}_{i // n:04d}.wav"
        sf.write(path, piece, SAMPLE_RATE)
        paths.append(path)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref-audio", type=Path,
                    help="WAV to clone the reply voice from (a few seconds is enough)")
    ap.add_argument("--server", metavar="URL", nargs="?", const=SERVER_URL,
                    help="use the HTTP server instead of running in-process; "
                         "requires llama-omni-server to be started separately")
    ap.add_argument("--duplex", action="store_true",
                    help="FULL-DUPLEX: stream the live mic continuously (AEC-"
                         "cleaned, 1s frames at wall-clock pace) and let the "
                         "MODEL decide when to speak. The outstanding "
                         "experiment — needs wall-clock pacing (proven by the "
                         "burst-fed synthetic audio; this is the real-time test.")
    ap.add_argument("--device", type=int, default=None,
                    help="input device index (see: python ../mic_check.py --list)")
    ap.add_argument("--language", default="en", choices=["en", "zh"],
                    help="system-prompt language. The engine defaults to zh, "
                         "which makes it reply in Chinese to English speech.")
    ap.add_argument("--warmup", action="store_true",
                    help="prime Metal kernels before opening the mic. KNOWN "
                         "ISSUE: the first real turn then deadlocks; off by "
                         "default until fixed.")
    ap.add_argument("--verbose", action="store_true",
                    help="show the engine's llama.cpp/ggml logs instead of "
                         "sending them to /tmp/voice_omni/engine.log")
    ap.add_argument("--threshold", type=float, default=None,
                    help="skip calibration and use this level gate directly. "
                         "Use when a noisy room miscalibrates it; 0 disables the gate.")
    args = ap.parse_args()

    if args.ref_audio and not args.ref_audio.exists():
        print(f"[omni] reference audio not found: {args.ref_audio}", file=sys.stderr)
        return 1

    from rich.console import Console
    console = Console()
    console.rule("[bold]Hardware")
    hw = hardware_describe(omni_model=LLM_GGUF)
    console.print(hardware_render(hw))
    console.print()
    hardware_require(hw)

    shutil.rmtree(WORK_DIR, ignore_errors=True)
    IN_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.server:
        client = OmniClient(args.server)
        if not client.health():
            print(f"[omni] no server at {args.server}. Start it with:\n\n"
                  f"  {SERVER_CMD}\n", file=sys.stderr)
            return 1
        print("[omni] using HTTP server (in-process is the default; "
              "drop --server)", flush=True)
    else:
        if not LLM_GGUF.exists():
            print(f"[omni] model not found: {LLM_GGUF}", file=sys.stderr)
            return 1
        client = NativeEngine(LLM_GGUF, OUT_DIR, duplex=args.duplex,
                              language=args.language, warmup=args.warmup)

    if args.duplex and not args.server:
        engine_log = EngineLog(WORK_DIR / "engine.log", enabled=not args.verbose)
        print("[omni] FULL-DUPLEX experiment — engine logs -> "
              f"{engine_log.path}", flush=True)
        stop_event = threading.Event()
        with engine_log as elog:
            ui = VoiceUI("Jaeger Voice  ·  MiniCPM-o 4.5  ·  NATIVE FULL-DUPLEX",
                         ["Pipeline", "Model", "Decisions"],
                         footer="the model itself decides when to speak · Ctrl-C to quit",
                         file=elog.console if not args.verbose else None)
            _run_duplex(args, ui, elog, stop_event)
        return 0

    engine_log = EngineLog(WORK_DIR / "engine.log", enabled=not args.verbose)
    print("[omni] loading model in-process (~10s cold)..." if not args.server
          else "[omni] loading models into the server...", flush=True)
    if not args.verbose:
        print(f"[omni] engine logs -> {engine_log.path}  (--verbose to see them)",
              flush=True)
    t0 = time.perf_counter()
    with engine_log as elog:
        client.init(ref_audio=args.ref_audio, duplex=args.duplex)
        warm = getattr(client, "warm_s", None)
        elog.say(f"[omni] ready ({time.perf_counter()-t0:.1f}s, "
                 f"{f'warmup {warm:.1f}s, ' if warm else ''}lang={args.language})")

    stop_event = threading.Event()

    with engine_log as elog:
        ui = VoiceUI("Jaeger Voice LLM  ·  MiniCPM-o 4.5 (native speech-to-speech)",
                     ["Pipeline", "Model", "Language", "Voice"],
                     ["Speech detected", "Reply text", "First audio"],
                     footer="audio in, audio out — no Whisper, no Kokoro   ·   Ctrl-C to quit",
                     file=elog.console)
        ui.status("Pipeline", "mic → MiniCPM-o 4.5 → speaker · HALF-DUPLEX "
                              "(mic muted while speaking)", "cyan")
        ui.status("Model", f"{LLM_GGUF.stem}  (in-process, no server)", "green")
        ui.status("Language", args.language, "green")
        ui.status("Voice", (args.ref_audio.name if args.ref_audio
                            else "ref_english.wav (default)"), "green")
        _run(args, client, ui, elog, stop_event)
    return 0


def _run(args, client, ui, elog, stop_event) -> None:
    log_path, log_event = session_log("voice_omni")
    sink = PersistentPlayer()
    try:
        sink.start()
    except Exception as exc:
        print(f"[audio] output stream failed to start: {exc}", file=sys.stderr)
        sink = None
    with ui.live(), TurnRecorder(noise_threshold=0.0, device=args.device,
                                 say=ui.note) as rec:
        if args.threshold is not None:
            rec.noise_threshold = args.threshold
            ui.status("Pipeline", f"gate forced to {args.threshold:.4f}", "yellow")
        else:
            ui.phase("calibrating room noise — stay quiet")
            rec.noise_threshold = calibrate_noise_floor(
                lambda: _try_get(rec.q), FRAME_SAMPLES, label="gate")
            ui.status("Pipeline", f"mic → MiniCPM-o 4.5 → speaker   "
                                  f"(gate {rec.noise_threshold:.4f})", "cyan")

        ui.phase("listening")
        try:
            while True:
                ui.tick()
                audio = rec.next_turn(stop_event)
                if audio is None:
                    break
                # HALF-DUPLEX: mute capture for the whole reply so the model
                # never hears its own voice (the self-conversation loop).
                rec.muted = True
                secs = len(audio) / SAMPLE_RATE
                # No transcript exists (audio goes straight to the model), so
                # the log records the turn's duration rather than text.
                log_event("turn_sent", seconds=round(secs, 1))
                ui.phase("thinking…"); ui.latency("Speech detected", 0)

                turn_start = time.perf_counter()
                for path in write_chunks(audio, IN_DIR, f"turn{client.round_idx:03d}"):
                    client.prefill(path)

                client.round_dir().mkdir(parents=True, exist_ok=True)
                player = WavStreamPlayer(client.round_dir(), stop_event,
                                         sink=sink)
                player.start()

                reply_parts = []
                for frag in client.decode():
                    reply_parts.append(frag)
                log_event("reply", "".join(reply_parts))
                ui.said("Assistant", "".join(reply_parts)); ui.latency("Reply text", (time.perf_counter()-turn_start)*1000); ui.phase("speaking…")

                # Let the tail of the speech finish before listening again.
                player.join(timeout=60)
                if sink is not None:
                    sink.wait_idle()
                time.sleep(0.15)          # speaker decay before unmuting
                rec.drain()
                rec.muted = False
                if player.first_audio_at:
                    ui.latency("First audio", (player.first_audio_at - turn_start)*1000); ui.phase("listening")
                client.round_idx += 1

        except KeyboardInterrupt:
            pass
        finally:
            stop_event.set()
            if sink is not None:
                sink.close()
            if hasattr(client, "close"):
                client.close()


class EngineLog:
    """Send the engine's C-level stdout/stderr to a file, keep ours on screen.

    llama.cpp, ggml and the omni engine all printf directly to fd 1/2, so
    Python-level logging cannot touch them. Duplicating the real console fd
    first and redirecting the originals is the only thing that works.
    """

    def __init__(self, path: Path, enabled: bool = True) -> None:
        self.path = path
        self.enabled = enabled
        self.console = sys.stdout

    def __enter__(self) -> "EngineLog":
        if not self.enabled:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._console_fd = os.dup(1)
        self.console = os.fdopen(self._console_fd, "w", buffering=1)
        self._saved = (os.dup(1), os.dup(2))
        log = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(log, 1)
        os.dup2(log, 2)
        os.close(log)
        return self

    def __exit__(self, *exc) -> None:
        if not self.enabled:
            return
        os.dup2(self._saved[0], 1)
        os.dup2(self._saved[1], 2)
        for fd in self._saved:
            os.close(fd)

    def say(self, *a, **kw) -> None:
        print(*a, file=self.console, flush=True, **kw)


def _run_duplex(args, ui, elog, stop_event) -> None:
    """The native full-duplex experiment: continuous AEC'd mic in, the model's
    own LISTEN/SPEAK decisions out. No turn detector, no gate — the model IS
    the turn-taker here; the UI shows every decision so you can watch it."""

    shutil.rmtree(WORK_DIR, ignore_errors=True)
    IN_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    eng = OmniNative(LLM_GGUF, OUT_DIR, media_type=MEDIA_AUDIO, duplex=True,
                     n_ctx=4096, language=args.language)
    eng.begin(ref_audio=args.ref_audio or DEFAULT_REF_AUDIO)
    ui.status("Pipeline", "mic → MiniCPM-o 4.5 → speaker · FULL-DUPLEX "
                          "(model decides, AEC'd capture)", "cyan")
    ui.status("Model", f"{LLM_GGUF.stem}  duplex session", "green")
    counts = {"frames": 0, "listen": 0, "speak": 0}

    def consume() -> None:
        while not stop_event.is_set():
            r = eng.wait_frame(timeout_ms=500)
            if r is None:
                continue
            text = r.text.decode(errors="replace") if isinstance(r.text, bytes)                 else (r.text or "")
            if r.is_speak:
                counts["speak"] += 1
                ui.phase("MODEL CHOSE TO SPEAK")
                if text:
                    ui.said("Assistant", text)
            else:
                counts["listen"] += 1
            ui.status("Decisions",
                      f"{counts['frames']} frames → {counts['listen']} listen, "
                      f"{counts['speak']} SPEAK", 
                      "green" if counts["speak"] else "yellow")

    def play_new_wavs(audio) -> None:
        played: set = set()
        while not stop_event.is_set():
            for w in sorted(OUT_DIR.rglob("wav_*.wav")):
                if w in played:
                    continue
                played.add(w)
                try:
                    pcm, sr = sf.read(w, dtype="float32")
                    if pcm.size:
                        audio.play(pcm, rate=sr)
                except Exception:
                    pass
            time.sleep(0.05)

    with ui.live(), SharedAudio() as audio:
        threading.Thread(target=consume, daemon=True).start()
        threading.Thread(target=play_new_wavs, args=(audio,), daemon=True).start()
        ui.phase("listening — talk; the model decides when to answer")
        pending = np.zeros(0, dtype=np.float32)
        chunk = SAMPLE_RATE  # 1s, the cadence the engine expects
        seq = 0
        try:
            while not stop_event.is_set():
                try:
                    frame = audio.mic_q.get(timeout=0.2)
                except queue.Empty:
                    ui.tick()
                    continue
                # Real-time pacing is inherent: mic frames arrive at wall
                # clock, so 1s of accumulation IS 1s of wall time — unlike the
                # burst-fed headless tests where the model never spoke.
                pending = np.concatenate([pending, np.asarray(frame).reshape(-1)])
                while pending.size >= chunk:
                    piece, pending = pending[:chunk], pending[chunk:]
                    seq += 1
                    path = IN_DIR / f"live_{seq:05d}.wav"
                    sf.write(path, piece, SAMPLE_RATE)
                    eng.push_frame(path)
                    counts["frames"] += 1
        except KeyboardInterrupt:
            pass
        finally:
            stop_event.set()
            eng.close()


def _try_get(q: queue.Queue):
    try:
        return q.get(timeout=0.1)
    except queue.Empty:
        return None


if __name__ == "__main__":
    raise SystemExit(main())