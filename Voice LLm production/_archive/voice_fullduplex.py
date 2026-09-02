#!/usr/bin/env python3
"""Fully concurrent voice LLM — the same three models, none of them waiting.

FULL DUPLEX, CONCURRENT. It transcribes you while it is still talking.

════════════════════════════════════════════════════════════════════════════
 WHERE THIS FILE SITS — two independent axes, routinely conflated
════════════════════════════════════════════════════════════════════════════

 DUPLEX is one question: is the microphone open while the agent speaks?

   half        closed. Cannot be interrupted; cannot hear itself. There is
               nothing to cancel, so no echo canceller is needed. This is not
               a limitation so much as a different trade: the failure mode it
               gives up (self-conversation) is the expensive one.

   quasi       open, with AEC, and a VAD thread that cuts the speaker the
   (barge-in)  moment you start talking. It DETECTS you mid-sentence but does
               not understand you: the pipeline is still one stage at a time,
               so nothing is transcribed until it stops speaking. It toggles
               states in milliseconds and feels continuous. The industry
               ships a great deal of this and calls it full duplex.

   full        open, with AEC, AND the recogniser running while it speaks, so
   (overlapped)when you stop, only the tail is left to decode rather than the
               whole utterance.

 PIPELINE is a different question: do the stages run in order, or at once?

   sequential  VAD -> STT -> LLM -> TTS in one loop, each blocking the next.
               Latency is the sum. The control flow fits on one screen, which
               is worth more than it sounds — every endpointing bug in this
               folder's history was found by reading a sequential loop.

   concurrent  each stage on its own worker over an event bus, overlapping.
               Lower latency, paid for in ordering problems. Not theoretical:
               this design once carried a complete wake gate that was never
               called, so every television line reached the LLM while the gate
               sat there looking correct.

 The axes are independent, and that is why "sequential full duplex" reads as
 a contradiction and is not one: duplex describes the AUDIO path, sequential
 describes the COMPUTE path. You do not need the whole pipeline running at
 once to be interruptible — knowing that someone started talking is RMS plus
 VAD on one cheap thread. It does not require understanding them.

 NONE of these is native full duplex. A model like Moshi models the user and
 agent audio streams jointly and can emit while receiving — it can say "mhm"
 without stopping. Every app here still stops talking in order to listen.
 What differs is how much work is already done by the time it stops.

 The three in this folder:

   voice_halfduplex.py        half   · turn-based   H0 accuracy reference
   voice_preview_stream_halfduplex.py
                              half   · incremental  H2 experiment/runtime
   voice_quasi_fullduplex.py  quasi  · sequential   AEC + barge-in, one loop
   voice_fullduplex.py        full   · concurrent   5 workers, overlapped STT
════════════════════════════════════════════════════════════════════════════

Pipeline: CONCURRENT   — 7 workers on an event bus; incremental stability-gated
                         ASR while you talk, Kokoro speaks sentence N while the
                         LLM writes N+1
Audio:    CASCADED FULL-DUPLEX — shared duplex stream + Speex AEC; barge-in cancels the
                         in-flight generation by id
Wake:     none — continuous
Benchmark twin: A1

Same pywhispercpp, Gemma via llama.cpp, and Kokoro as the companion app.
The models did not change. What changed is that the stages stopped blocking each
other:

    serial (voice_preview_stream_halfduplex.py) concurrent (this file)

    record                               MIC     ████████████████████████
      wait                               VAD     ████████████████████████
    transcribe                           ASR        ████
      wait                               LLM            ████████████████
    generate whole reply                 Kokoro           ███  ███  ███
      wait                               Speaker             ██████████
    synthesize whole reply
      wait
    play

Seven long-running workers joined by bounded queues and a semantic event bus,
never by one function calling the next and waiting:

    AudioCapture -> RingBuffer -> VAD ──┬─► ASR ─► LLM ─► PhraseChunker
                                        │                      │
                                   barge-in                  Kokoro
                                        │                      │
                                        └──────────────► PlaybackQueue -> Speaker

What genuinely overlaps:

  * Kokoro synthesises phrase N while the LLM is still writing phrase N+1
  * the speaker plays phrase N while Kokoro renders phrase N+1
  * the microphone never closes — not while thinking, not while speaking

What deliberately does not: ASR still completes before the LLM starts on the
same turn. The installed pywhispercpp has no partial-transcript API (verified,
not assumed — it exposes new_segment_callback and abort_callback, nothing else),
and feeding the model text that may still be revised has no correction path.
Provisional segments are shown to you, never sent to Gemma.

Barge-in: talk while it is talking. Playback flushes, queued phrases are
dropped, generation is cancelled by id, and your new turn takes over.

    python voice_fullduplex.py
    python voice_fullduplex.py --llm e4b        # ~5GB, much faster first token
"""


import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
from rich.console import Console
from voice_preview_stream_halfduplex import (
    SileroVad,
    closes_conversation as companion_closes_conversation,
    committed_user_text,
    context_log_fields,
    turn_started_in_followup,
)

# ═══════════════════════════════════════════════════════════════════════════
# VENDORED CORE — this app is deliberately self-contained. Copy this ONE file
# into another project and it runs; no core/ package to carry along. The
# sections below are duplicated across the production apps BY DESIGN — they
# are the proven pieces (validated by jfk_regression.py and run_tests.sh).
# ═══════════════════════════════════════════════════════════════════════════

# ══ section: models.py ═══════════════════════════════════════════════════════════════════════
"""Which local LLMs the voice apps can use.

One registry so every app offers the same choices and reports the same names.
Swapping the LLM is the single biggest lever on time-to-first-token, so it is a
flag rather than an edit.

    python voice_preview_stream_halfduplex.py --llm e4b
"""


import argparse
from dataclasses import dataclass
from pathlib import Path

LMSTUDIO = Path.home() / ".lmstudio/models/lmstudio-community"


@dataclass(frozen=True)
class LLMChoice:
    key: str
    path: Path
    label: str
    note: str

    @property
    def present(self) -> bool:
        return self.path.exists()

    @property
    def size_gb(self) -> float:
        return round(self.path.stat().st_size / 1024**3, 2) if self.present else 0.0


LLMS: dict[str, LLMChoice] = {
    "e4b": LLMChoice(
        "e4b",
        LMSTUDIO / "gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf",
        "gemma-4-E4B-it Q4_K_M",
        "~5GB — fastest to load and to first token; the better default for "
        "conversational latency",
    ),
    "26b": LLMChoice(
        "26b",
        LMSTUDIO / "gemma-4-26B-A4B-it-QAT-GGUF/gemma-4-26B-A4B-it-QAT-Q4_0.gguf",
        "gemma-4-26B-A4B-it QAT Q4_0",
        "~13GB — stronger answers, slower first token",
    ),
}

# E4B by default: ~5GB vs ~13GB. With Base STT (~148MB), Kokoro, and on
# some days the 12GB omni stack resident, the 26B left no headroom on 32GB.
# Stronger answers are one flag away: --llm 26b
DEFAULT_LLM = "e4b"


def available() -> list[LLMChoice]:
    return [c for c in LLMS.values() if c.present]


def resolve(key: str | None) -> LLMChoice:
    choice = LLMS.get(key or DEFAULT_LLM)
    if choice is None:
        raise SystemExit(f"unknown --llm {key!r}; choose from {', '.join(LLMS)}")
    return choice


def add_argument(ap: argparse.ArgumentParser) -> None:
    """Attach --llm to an app's parser, listing what is actually on disk."""
    opts = ", ".join(
        f"{c.key} ({c.size_gb:.1f}GB)" if c.present else f"{c.key} (missing)"
        for c in LLMS.values())
    ap.add_argument("--llm", choices=list(LLMS), default=DEFAULT_LLM,
                    help=f"which local LLM to load — {opts}. Default {DEFAULT_LLM}.")


def parse_llm(description: str = "") -> LLMChoice:
    """Minimal CLI for apps that otherwise take no arguments."""
    ap = argparse.ArgumentParser(description=description)
    add_argument(ap)
    return resolve(ap.parse_args().llm)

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

The sequential half- and full-duplex apps both need the same answer to one question:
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


def _is_event_only(text: str) -> bool:
    """Is this transcript nothing but bracketed non-speech?

    Whisper labels what it hears rather than inventing words: "(clapping)",
    "(applause)", "(people chattering)", "[BLANK_AUDIO]". Those are honest
    outputs and useless as SENTENCES — committing them fills the live buffer
    with noise that only clears when the whole turn flushes, which is what
    made a 90-second turn look like the app was holding on to the room.

    Strip the brackets; if nothing is left, it was never speech.
    """
    return not _BRACKETED_RE.sub("", text or "").strip(" .,!?-\"'")


# ══ section: audio_pipeline.py ═══════════════════════════════════════════════
"""How a person handles a room, in the order a person does it.

    1. HEAR        audio arrives; how loud, and is it voice?
    2. CATEGORISE  what KIND of sound is this?
    3. STATE       how settled is what I heard — still forming, or finished?
    4. CONTEXT     was that addressed to ME?
    5. RESPOND     answer it, or log it and stay quiet.

Every bug in this pipeline was a stage collapsed into another one:

  * proximity folded into HEAR, so a quiet syllable ended a turn
  * addressing folded into CATEGORISE, so the television had to be made
    inaudible instead of merely unanswered
  * STATE skipped entirely, so half a sentence was treated as a whole one

Each function below does exactly one of the five steps and returns something
the next step consumes. If a decision needs data from two stages, it belongs
in the later one — never inside the earlier.
"""


class Sound:
    """Step 2 output: what KIND of sound was that."""
    SILENCE = "silence"          # nothing above the room floor
    ENVIRONMENT = "environment"  # clapping, typing, music, rain
    SELF = "self"                # our own playback, back through the mic
    SPEECH = "speech"            # a human voice — WHOSE is not asked here


class State:
    """Step 3 output: how settled is the transcript."""
    FORMING = "forming"          # still being transcribed; may change
    COMMITTED = "committed"      # settled; safe to act on


class Reply:
    """Step 5 output: what we actually do."""
    ANSWER = "answer"            # the only path to the language model
    LOG_ONLY = "log_only"        # heard, recorded, deliberately not answered


DISPLAY = {
    Sound.SILENCE:     "·  silence",
    Sound.ENVIRONMENT: "~  environment",
    Sound.SELF:        "<  self",
    Sound.SPEECH:      ">  speech",
}


# ── 1. HEAR ──────────────────────────────────────────────────────────────────
def hear(frame, *, is_voiced: bool, level: float) -> dict:
    """Raw perception only. No judgement about who or what.

    `is_voiced` comes from the VAD and answers ONLY 'is this speech'. Level is
    carried along but deliberately NOT used here — proximity is a step-4
    question, and asking it here is what cut people off mid-sentence.
    """
    return {"voiced": bool(is_voiced), "level": float(level)}


# ── 2. CATEGORISE ────────────────────────────────────────────────────────────
def categorise(heard: dict, text: str = "", *, is_self: bool = False,
               event_test=None) -> str:
    """What kind of sound. Never who it was for.

    Whisper is the second opinion here: it labels non-speech honestly as
    "(clapping)", "[MUSIC]", "(sighs)". When the VAD says voice but the words
    are empty brackets, the words win — a transcript of nothing is not speech.
    """
    if is_self:
        return Sound.SELF
    words = (text or "").strip()
    if words and event_test is not None and event_test(words):
        return Sound.ENVIRONMENT
    if words:
        return Sound.SPEECH
    return Sound.SPEECH if heard["voiced"] else Sound.SILENCE


# ── 3. STATE ─────────────────────────────────────────────────────────────────
def state_of(text: str, *, endpointed: bool) -> str:
    """Finished, or still arriving?

    `endpointed` is the turn detector's verdict. Acting on FORMING text is how
    half a question gets answered, so nothing downstream may skip this.
    """
    return State.COMMITTED if (endpointed and (text or "").strip()) else State.FORMING


# ── 4. CONTEXT ───────────────────────────────────────────────────────────────
def addressed_to_me(text: str, *, wake_hit: bool = False,
                    in_conversation: bool = False,
                    near: bool = True) -> bool:
    """Was that for me?

    Three independent ways to be addressed, any of which suffices:
      * the wake phrase was spoken
      * we are already mid-conversation and they simply kept talking
      * (future) the directedness head says the prosody was device-aimed

    `near` is where proximity finally belongs: the television is speech, is
    committed, and is still not for us.
    """
    if not (text or "").strip():
        return False
    if not near:
        return False
    return bool(wake_hit or in_conversation)


# ── 5. RESPOND ───────────────────────────────────────────────────────────────
def decide(sound: str, state: str, addressed: bool) -> str:
    """The one place that says what happens. Everything else only informs it."""
    if sound == Sound.SPEECH and state == State.COMMITTED and addressed:
        return Reply.ANSWER
    return Reply.LOG_ONLY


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
              f"high. Run turntaking_test.py if speech is not detected.",
              flush=True)
    return threshold


# -- wake word ---------------------------------------------------------------
# Whisper often mishears "jaeger" — covering common phonetic transcriptions so
# any of yeager/yager/jager/jaeger triggers the wake. Every phrase is two words
# on purpose: a bare name matches far too much TV dialogue.
# Demo-friendly: lots of trigger names so new users can just say something
# natural. Every phrase stays TWO words (prefix + name) — a bare name matches
# far too much TV dialogue.
_WAKE_PREFIXES = ("ok", "okay", "hey", "yo", "hi")
# Demo roster: whatever a visitor instinctively says should work, so the app is
# judged on the conversation rather than on remembering a magic word. The
# spelling variants exist because Whisper hears "jaeger" a dozen ways.
_ASSISTANT_NAMES = (
    # ours, plus how Whisper actually transcribes it
    "jaeger", "yeager", "yager", "jager", "jaguar", "yaeger",
    # the names people already have muscle memory for
    "google", "siri", "alexa", "cortana", "bixby",
    # generic / sci-fi, which visitors reach for unprompted
    "robot", "computer", "jarvis", "assistant", "agent",
    # current model names, said surprisingly often
    "gemini", "gemma", "claude", "chat", "gpt",
)
WAKE_PHRASES = tuple(f"{p} {n}" for p in _WAKE_PREFIXES for n in _ASSISTANT_NAMES)
# A wider roster means more surface for a false wake, so this threshold
# matters more than it did with one name. Raise toward 0.85 if the TV
# trips it; lower toward 0.72 if yours doesn't fire.
# Only DISTINCTIVE names may be rescued from a garbled prefix. "computer",
# "google", "chat", "agent" and "assistant" are ordinary English words that
# appear constantly in speech and on television — rescuing those turned "the
# computer crashed" into a wake event. A made-up or brand name carries the
# evidence on its own; a common noun never can.
_RESCUABLE_NAMES = tuple(
    n for n in _ASSISTANT_NAMES
    if n not in {"computer", "google", "chat", "agent", "assistant", "robot",
                 "gpt", "claude", "gemma", "gemini"})

WAKE_MATCH_THRESHOLD = 0.78
# A near-exact name may carry a garbled prefix. Deliberately strict: at 0.88
# only a genuine mishearing of the name qualifies, not a different word.
STRONG_NAME_THRESHOLD = 0.88
# Seconds after the assistant stops speaking during which you may reply without
# saying the wake phrase again. Matches the sequential apps so all four behave
# the same in a shared room.
# ── contextual follow-up window ──────────────────────────────────────────────
# A fixed 15 s cutoff is not how conversation works. People pause to think,
# look something up, or get interrupted, and none of that means the exchange is
# over. The window is therefore a SOFT default that stretches with evidence
# that a conversation is genuinely in progress:
#
#   * the agent just asked a question   -> an answer is owed, wait much longer
#   * the exchange has depth            -> two people mid-topic resume slower
#   * the user is mid-sentence          -> never expire while speech is active
#
# It is bounded so an abandoned session eventually closes and the room stops
# being live. The point is that the number is contextual, not that it is big.
FOLLOWUP_WINDOW_S = 15.0        # soft default for a fresh exchange
FOLLOWUP_MAX_S = 45.0           # ceiling; past this, silence means gone
FOLLOWUP_QUESTION_BONUS_S = 12.0   # we asked something; give them time
FOLLOWUP_DEPTH_BONUS_S = 7.0       # per established turn, to a cap


def followup_window(turns: int = 0, agent_asked: bool = False) -> float:
    """How long to keep listening without the wake phrase."""
    depth = min(3, max(0, turns - 1)) * FOLLOWUP_DEPTH_BONUS_S
    asked = FOLLOWUP_QUESTION_BONUS_S if agent_asked else 0.0
    return min(FOLLOWUP_WINDOW_S + depth + asked, FOLLOWUP_MAX_S)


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

# ── conversation is a STATE, and states close ────────────────────────────────
# The follow-up window answers "how long do I stay open", but it is the wrong
# question after "goodbye". A time-based window keeps listening through an
# explicit dismissal, which is the moment a companion feels least like one:
# you ended the conversation and it is still leaning in.
#
# Closure is asymmetric in the same direction as the wake gate. A false close
# costs one wake phrase. A false stay-open leaves a live microphone in a room
# that thinks it is done, which is exactly what we spent the gate avoiding.
# So the test is deliberately eager.
def closes_conversation(text: str) -> bool:
    """Did that utterance end the exchange?

    Matched on the WHOLE utterance, not as a substring: "bye" ends a
    conversation, "by the way" does not, and "thanks for that, now what about
    Tuesday" is gratitude mid-topic rather than a dismissal.
    """
    return companion_closes_conversation(text)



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

    # STRONG NAME, WEAK PREFIX. The loop above discards a PERFECT name match
    # when the prefix was misheard: "hay jaeger" and "a jaeger" both score 1.00
    # on the name and were both thrown away because "hay"/"a" are not prefixes.
    # A small model mangles the unstressed prefix far more often than the
    # stressed name, so requiring both to survive is the wrong bet.
    #
    # The strict-prefix rule still governs ORDINARY matches; this only rescues
    # near-exact names, which is why "the computer" cannot sneak through.
    for name in _RESCUABLE_NAMES:
        for i, tok in enumerate(tokens):
            if SequenceMatcher(None, tok, name).ratio() >= STRONG_NAME_THRESHOLD:
                if i == 0 and len(tokens) > 1:
                    continue        # bare leading name is usually the TV
                return " ".join(tokens[max(0, i - 1):i + 1]), \
                    " ".join(tokens[i + 1:]).strip()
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

# ══ section: sentence_stability.py ═══════════════════════════════════════════════════════════
"""Commit-by-sentence-stability: the middle ground between the two pipelines.

The problem with the existing two:

  phrase_buffer  commits on a 3s silence timer. The sentence was finished long
                 before the timer was, so every turn carries that lag.
  hybrid         commits any 2 new words each pass (~1.2s). It fires mid-
                 sentence, and because Whisper *revises* earlier words as more
                 audio arrives, the word-cursor mis-aligns and text repeats.

Neither asks the only question that matters: **has this sentence stopped
changing?**

A rolling transcript is re-decoded every pass over a growing buffer. Early
sentences settle; the last one keeps churning as more audio arrives. So:

    pass 1   "The capital of France"
    pass 2   "The capital of France is Paris."          <- sentence 1 changed
    pass 3   "The capital of France is Paris. And the"  <- sentence 1 identical
                                                           AND a later sentence
                                                           started -> COMMIT it

A sentence is committed when either:

  * it has been byte-identical for STABLE_PASSES consecutive decodes, or
  * a later sentence has started — the speaker moved past it, and Whisper
    essentially never revises a sentence once that has happened.

The second rule is what removes the lag: no timer, no waiting for silence. The
first rule catches the final sentence of a turn, which has nothing after it.

Committing is strictly in order and each sentence exactly once, which is what
stops the repeats.
"""


import re
from dataclasses import dataclass, field

# Sentence ends. Kept deliberately simple — a full NLP splitter would be slower
# and no more correct on the short, spoken sentences this sees.
# A boundary is terminal punctuation (plus any closing quote/bracket) followed
# by whitespace. The match starts AT the punctuation so the sentence slice
# includes it — getting that off by one made every abbreviation check miss.
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*(?=\s)")
_ABBREV = re.compile(r"\b(mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|fig)\.$", re.I)

STABLE_PASSES = 2          # identical decodes before a trailing sentence commits
MIN_COMMIT_CHARS = 2       # ignore stray punctuation fragments


def split_sentences(text: str) -> list[str]:
    """Split on sentence ends, without breaking decimals or abbreviations."""
    text = " ".join(text.split())
    if not text:
        return []
    out: list[str] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        end = m.end()                     # inclusive of the punctuation
        piece = text[start:end].strip()
        if not piece:
            continue
        # "3.5" — digits either side of a lone period are not a boundary.
        if (m.group().startswith(".")
                and text[m.start() - 1:m.start()].isdigit()
                and text[end + 1:end + 2].isdigit()):
            continue
        if _ABBREV.search(piece):
            continue
        out.append(piece)
        start = end
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


@dataclass
class SentenceCommitter:
    """Feed it each rolling transcript; it yields sentences once, in order."""

    stable_passes: int = STABLE_PASSES
    committed: list[str] = field(default_factory=list)
    _seen: dict[int, tuple[str, int]] = field(default_factory=dict)  # idx -> (text, passes)

    def update(self, transcript: str, allow_tail_commit: bool = True) -> list[str]:
        """Returns sentences that just became final. Call once per decode.

        allow_tail_commit=False withholds STABILITY commits for the last
        sentence. Used when the decode window ends right at that sentence:
        Whisper hallucinates plausible completions at the window edge, and a
        pause makes the hallucination identical across passes — stable, wrong,
        and frozen. Superseded-rule commits are unaffected (a later sentence
        existing proves the tail is not at the edge).
        """
        sentences = split_sentences(transcript)
        ready: list[str] = []
        n_committed = len(self.committed)

        for idx, sentence in enumerate(sentences):
            if idx < n_committed:
                continue                      # already emitted, never revisit

            prev_text, prev_passes = self._seen.get(idx, ("", 0))
            passes = prev_passes + 1 if sentence == prev_text else 1
            self._seen[idx] = (sentence, passes)

            # A later sentence exists -> the speaker moved on -> this one is done.
            superseded = idx < len(sentences) - 1
            settled = passes >= self.stable_passes and (
                superseded or allow_tail_commit)
            if (superseded or settled) and len(sentence) >= MIN_COMMIT_CHARS:
                # Only commit contiguously: never skip a sentence that is still
                # churning, or the transcript would come out reordered.
                if idx == len(self.committed):
                    self.committed.append(sentence)
                    ready.append(sentence)
        return ready

    def force_oldest(self) -> list[str]:
        """Commit the oldest pending sentence regardless of stability.

        For pressure relief only: when unstable audio (applause, crowd noise)
        stops anything from stabilising and the buffer keeps growing, the
        oldest sentence has been re-decoded for many passes — it is as
        confirmed as it will ever get. Committing it one sentence at a time
        preserves order; the old alternative was a 40s cap dump that discarded
        whole clauses (found by jfk_regression --diff on the full speech).
        """
        idx = len(self.committed)
        if idx in self._seen:
            text = self._seen[idx][0]
            if len(text) >= MIN_COMMIT_CHARS:
                self.committed.append(text)
                return [text]
        return []

    def flush(self) -> list[str]:
        """End of turn — emit whatever is left, stable or not."""
        ready = []
        for idx in sorted(self._seen):
            if idx == len(self.committed):
                text = self._seen[idx][0]
                if len(text) >= MIN_COMMIT_CHARS:
                    self.committed.append(text)
                    ready.append(text)
        return ready

    def pending(self, transcript: str) -> str:
        """The uncommitted tail — what to show as provisional."""
        sentences = split_sentences(transcript)
        return " ".join(sentences[len(self.committed):])

    def reset(self) -> None:
        self.committed.clear()
        self._seen.clear()


def _demo() -> None:
    """Runnable check: python sentence_stability.py"""
    assert split_sentences("The value is 3.5 and that is all.") == \
        ["The value is 3.5 and that is all."], "decimals must not split"
    assert split_sentences("Ask Dr. Smith about it. Then leave.") == \
        ["Ask Dr. Smith about it.", "Then leave."], split_sentences(
            "Ask Dr. Smith about it. Then leave.")
    assert split_sentences("") == []

    # The real scenario: a rolling transcript over a growing buffer.
    c = SentenceCommitter(stable_passes=2)
    assert c.update("The capital of France") == [], "unstable tail must not commit"
    assert c.update("The capital of France is Paris.") == [], "changed — not yet"
    # A later sentence began, so sentence 1 is final even though only one pass
    # has confirmed it. This is what removes phrase_buffer's 3s of lag.
    out = c.update("The capital of France is Paris. And the")
    assert out == ["The capital of France is Paris."], out
    # The churning tail stays uncommitted...
    assert c.update("The capital of France is Paris. And the largest") == []
    # ...until it settles across two identical passes.
    t = "The capital of France is Paris. And the largest city is also Paris."
    assert c.update(t) == []
    assert c.update(t) == ["And the largest city is also Paris."]

    # Nothing is ever emitted twice — the failure the hybrid pipeline has.
    for _ in range(5):
        assert c.update(t) == []
    assert len(c.committed) == 2

    # Out-of-order protection: a stable sentence 2 must wait for sentence 1.
    c2 = SentenceCommitter(stable_passes=1)
    c2.update("aaa. bbb.")
    assert c2.committed == ["aaa.", "bbb."], c2.committed

    # flush() releases a final sentence that never settled.
    c3 = SentenceCommitter(stable_passes=3)
    c3.update("Only one thing here.")
    assert c3.committed == []
    assert c3.flush() == ["Only one thing here."]

    c4 = SentenceCommitter()
    c4.update("Done. Still going")
    assert c4.pending("Done. Still going") == "Still going"
    print("sentence_stability: all checks passed")

# ══ section: streaming_stt.py ════════════════════════════════════════════════════════════════
"""Incremental Whisper transcription with sentence-stability commits.

This is the engine validated by the JFK regression harness — 99.3% coverage /
0.7% duplication on 150s of clean speech, 98.0% / 2.2% on the full 17.8-minute
speech including applause, ~2 points behind a whole-file offline decode of the
same model. A flat audio buffer is re-decoded on a cadence, sentences commit
the moment they stop changing, and committed audio is TRIMMED out of the buffer
using Whisper's own segment timestamps. The `untrimmed` ledger tracks committed
words whose audio is still buffered, which makes re-heard-audio vs
genuinely-repeated-speech an exact distinction rather than a heuristic.

Why trim instead of slide: the committer tracks sentences by index in the
transcript. A sliding window shifts every index when audio falls off the front,
which silently drops pending sentences during long speech. Trimming keeps the
buffer a few seconds long no matter how long the speaker goes on, and each
decode stays cheap.

Consumers:
  * always_listening_sentence_pipeline.py — the demo this was proven in
  * core/preview.py                       — live display preview (fast model)
  * core/streaming/workers.py ASRWorker   — incremental ACCURATE transcription,
    so end-of-turn only decodes the tail instead of the whole turn

Thread-safety: feed() may be called from an audio thread while decode_pass()
runs on a worker. The buffer is locked; the model call itself is not (only one
caller may decode at a time).
"""


import re
import threading
from difflib import SequenceMatcher

import numpy as np


SAMPLE_RATE = 16000
T_UNITS = 0.01                    # whisper timestamps are centiseconds
# Whisper stretches the final segment's t1 to the window end and hallucinates
# completions there. Anything within this margin of the edge is not trusted:
# trims stop short of it, and the trailing sentence cannot stability-commit
# while it is edge-hot (jfk_regression --diff found both failure modes).
EDGE_GUARD_S = 1.0


def compact(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class IncrementalTranscriber:
    """feed() audio, decode_pass() on a cadence, flush() at end of turn."""

    def __init__(self, model, language: str = "en", stable_passes: int = 2,
                 sample_rate: int = SAMPLE_RATE, min_seconds: float = 1.0,
                 pad_ms: int = 250, max_seconds: float = 40.0,
                 soft_cap_seconds: float = 25.0) -> None:
        self.model = model
        self.language = language
        self.stable_passes = stable_passes
        self.sample_rate = sample_rate
        self.min_samples = int(sample_rate * min_seconds)
        self.max_samples = int(sample_rate * max_seconds)
        self.soft_cap_s = soft_cap_seconds
        self.pad = np.zeros(int(sample_rate * pad_ms / 1000), dtype=np.float32)

        self._lock = threading.Lock()
        # Geometrically grown contiguous storage. The former concatenate on
        # every 30 ms callback recopied the entire turn O(n²), even though a
        # decode only needs a contiguous snapshot every few seconds.
        self._buf = np.empty(max(self.min_samples, sample_rate * 2),
                             dtype=np.float32)
        self._buf_size = 0
        self._since_decode = 0
        self.committer = SentenceCommitter(stable_passes=stable_passes)
        self.all_committed: list[str] = []    # across trims, whole turn
        self.pending = ""
        # THE LEDGER: committed words whose audio is still in the buffer. Their
        # audio sits at the buffer head in order, so re-decodes re-hear exactly
        # these words. Stripping against this ledger — and nothing else — makes
        # "same audio re-heard" vs "speaker genuinely repeated it" an exact
        # distinction: a genuine repeat's first copy is already trimmed away.
        self.untrimmed: list[str] = []
        self._last_raw = ""              # final-flush punctuation reconciliation
        self.decodes = 0
        self.debug: list[dict] | None = None  # set to [] to record trim/strip decisions

    # -- audio in ------------------------------------------------------------
    def feed(self, frame: np.ndarray) -> None:
        f = np.asarray(frame, dtype=np.float32).reshape(-1)
        with self._lock:
            needed = self._buf_size + f.size
            if needed > self._buf.size:
                capacity = max(needed, self._buf.size * 2)
                grown = np.empty(capacity, dtype=np.float32)
                grown[:self._buf_size] = self._buf[:self._buf_size]
                self._buf = grown
            self._buf[self._buf_size:needed] = f
            self._buf_size = needed
            self._since_decode += f.size

    def _discard_prefix(self, samples: int) -> None:
        """Remove captured audio without shrinking/reallocating capacity."""
        with self._lock:
            cut = min(max(0, int(samples)), self._buf_size)
            remaining = self._buf_size - cut
            if remaining:
                # Explicit copy makes overlapping source/destination behavior
                # independent of NumPy's assignment implementation.
                tail = self._buf[cut:self._buf_size].copy()
                self._buf[:remaining] = tail
            self._buf_size = remaining

    @property
    def buffer_seconds(self) -> float:
        with self._lock:
            return self._buf_size / self.sample_rate

    @property
    def undecoded_seconds(self) -> float:
        with self._lock:
            return self._since_decode / self.sample_rate

    def over_cap(self) -> bool:
        return self.buffer_seconds > self.max_samples / self.sample_rate

    # -- text out ------------------------------------------------------------
    def turn_text(self) -> str:
        return " ".join(self.all_committed)

    def display_text(self) -> str:
        """Committed + churning tail — what a live preview should show."""
        settled = self.turn_text()
        if settled and self.pending:
            return f"{settled} {self.pending}"
        return settled or self.pending

    # -- decode / commit / trim -----------------------------------------------
    @staticmethod
    def _tok_eq(a: str, b: str) -> bool:
        return a == b or (len(a) > 3 and a[:4] == b[:4])

    def _strip_untrimmed(self, text: str, *, include_tracked: bool = False
                         ) -> tuple[str, int, bool]:
        """Drop the re-heard committed words from the transcript head.

        Returns (kept_text, n_ledger_words_matched, aligned). aligned=False
        means the head could not be reconciled with the ledger at all — the
        caller must not run commit decisions on that transcript, or ledger
        words would re-commit as "new" sentences.
        """
        if not self.untrimmed:
            return text, 0, True
        # Words still tracked by this committer must remain in its transcript
        # so sentence indexes do not shift.  This matters when a sentence
        # commits but Whisper exposes no safe segment boundary and _trim()
        # cuts zero audio.  Only strip older ledger residue left by a previous
        # trim/reset; the current committer already de-duplicates its own
        # committed prefix by index.
        tracked = (0 if include_tracked else
                   len(compact(" ".join(self.committer.committed)).split()))
        strip_count = max(0, len(self.untrimmed) - tracked)
        if strip_count == 0:
            return text, 0, True
        limit = strip_count if include_tracked else min(60, strip_count)
        clean_token = lambda token: re.sub(r"[^a-z0-9]+", "", token.lower())
        want = [clean_token(w) for w in self.untrimmed[:limit]]
        head = compact(text).split()
        low = [clean_token(t) for t in head]
        if not low:
            return text, 0, True
        i = j = 0
        misses = 0
        hits = 0
        budget = max(2, len(want) // 3)
        while i < len(want) and j < len(low):
            if self._tok_eq(want[i], low[j]):
                hits += 1
                i += 1; j += 1
                continue
            misses += 1
            if misses > budget:
                break
            if i + 1 < len(want) and self._tok_eq(want[i + 1], low[j]):
                i += 2; j += 1
            elif j + 1 < len(low) and self._tok_eq(want[i], low[j + 1]):
                i += 1; j += 2
            else:
                i += 1; j += 1
        consumed = i
        aligned = hits >= max(1, int(consumed * 0.5)) and consumed >= min(
            len(want), 2)
        if not aligned:
            return text, 0, False
        return " ".join(head[j:]), consumed, True

    def decode_pass(self, abort_cb=None) -> list[str]:
        """One rolling decode. Returns sentences that just became final."""
        with self._lock:
            if self._buf_size < self.min_samples:
                return []
            snapshot = self._buf[:self._buf_size].copy()
            self._since_decode = 0
        if snapshot.size > self.soft_cap_s * self.sample_rate:
            # Stalled: nothing has committed for this long. The drain is the
            # stall handler, so it must run BEFORE the alignment gate below —
            # gating first meant an unaligned decode returned early, the drain
            # never fired, and commits froze permanently (run 9: 78.7%).
            return self._drain_old(snapshot, abort_cb)
        audio = np.concatenate([snapshot, self.pad])
        kwargs = {"language": self.language}
        if abort_cb is not None:
            kwargs["abort_callback"] = abort_cb
        segs = self.model.transcribe(audio, **kwargs)
        raw = compact(" ".join(s.text for s in segs))
        self._last_raw = raw
        text, _, aligned = self._strip_untrimmed(raw)
        self.decodes += 1
        if not aligned:
            # The ledger words are in this audio but the decode re-phrased them
            # beyond reconciliation. Committing now would duplicate them; wait
            # for a cleaner decode (the drain resolves true stalls).
            return []
        if not text:
            return []

        edge = snapshot.size - int(EDGE_GUARD_S * self.sample_rate)
        tail_hot = bool(segs) and int(segs[-1].t1 * T_UNITS * self.sample_rate) >= edge
        newly = self.committer.update(text, allow_tail_commit=not tail_hot)
        # Drop event-only "sentences" before they enter the ledger. They are
        # not speech, they are what a noisy room sounds like, and keeping them
        # means the live view holds the room instead of the conversation.
        newly = [x for x in newly if not _is_event_only(x)]
        self.all_committed.extend(newly)
        for sentence in newly:
            self.untrimmed.extend(sentence.split())
        if newly:
            self._trim(segs, snapshot.size)
        self.pending = self.committer.pending(text)
        return newly

    def _drain_old(self, snapshot, abort_cb=None) -> list[str]:
        span = snapshot[: int(self.soft_cap_s * self.sample_rate)]
        kwargs = {"language": self.language}
        if abort_cb is not None:
            kwargs["abort_callback"] = abort_cb
        segs = self.model.transcribe(np.concatenate([span, self.pad]), **kwargs)
        guard = span.size - int(EDGE_GUARD_S * self.sample_rate)
        keep = []
        cut = 0
        for sg in segs:
            t1 = int(sg.t1 * T_UNITS * self.sample_rate)
            if t1 >= guard:
                break
            piece = compact(sg.text)
            if piece:
                keep.append(piece)
            cut = t1
        edge_words: list[str] = []
        if cut <= 0 or not keep:
            # Dense no-pause speech (podcasts) can decode the whole span as ONE
            # segment whose t1 sits past the guard — then no cut point exists,
            # the drain returns empty forever, commits freeze, and the 40s cap
            # fires with sentences still pending (seen live). Cut at the guard
            # and keep all the text; the few words describing the ~1s of audio
            # left behind go on the ledger so the next decode strips them
            # instead of re-committing them.
            keep = [compact(sg.text) for sg in segs if compact(sg.text)]
            if not keep:
                return []
            cut = guard
            # ponytail: positional — last 4 words ~ 1s of speech; the ledger's
            # skip/sub-tolerant walk absorbs the slack either way
            edge_words = compact(" ".join(keep)).split()[-4:]
        raw = compact(" ".join(keep))
        text, consumed, aligned = self._strip_untrimmed(raw)
        if not aligned and self.untrimmed:
            # The ledger words' audio sits at the buffer FRONT, inside the span
            # being cut — it is gone either way. If the re-decode cannot be
            # aligned word-for-word, drop their re-decode POSITIONALLY instead:
            # roughly the first len(ledger) words of the span correspond to that
            # audio, whatever the model renamed them to. Leaving the ledger
            # populated after the cut froze every later commit (coverage fell
            # to 78.7% in jfk_regression run 9).
            head = raw.split()
            text = " ".join(head[min(len(self.untrimmed), len(head)):])
        self._discard_prefix(cut)
        # Whatever the alignment said, the cut removed the front of the buffer,
        # which is where every ledger word's audio lived. The ledger is settled
        # — except a guard-cut, whose edge words' audio stays behind.
        self.untrimmed = edge_words
        if text and not _is_event_only(text):
            self.all_committed.append(text)
        self.committer = SentenceCommitter(stable_passes=self.stable_passes)
        return [text] if text else []

    def _trim(self, segs, snapshot_size: int) -> None:
        """Cut committed audio at the last segment that verifiably lies inside
        the committed text. feed() only appends, so the snapshot's front is
        still the buffer's front and the cut index stays valid under concurrency.

        Consumption is by WORD COUNT, not verification. A per-segment fuzzy
        verification was tried and made 30% of trims cut nothing under ordinary
        re-phrasing drift — committed audio then piled up un-trimmed and the
        drain re-committed whole passages (17% duplication in jfk_regression).
        The failure the verification guarded against (cutting past the committed
        text on an inflated final t1) is already prevented by the edge guard,
        and boundary fuzz is handled by the untrimmed-words ledger.
        """
        # Everything this window has committed is re-hearable until cut, so it
        # ALL goes on the ledger first; the cut then consumes from the front.
        committed_words = compact(" ".join(self.committer.committed)).split()
        n_total = len(self.untrimmed)
        acc = 0
        cut = 0
        edge = snapshot_size - int(EDGE_GUARD_S * self.sample_rate)
        for sg in segs:
            words = compact(sg.text).lower().split()
            if not words or acc + len(words) > n_total:
                break
            t1_samples = int(sg.t1 * T_UNITS * self.sample_rate)
            if t1_samples >= edge:
                break                    # t1 inflated to the window end — do not
                                         # cut audio we may not have heard yet
            acc += len(words)
            cut = t1_samples
        if self.debug is not None:
            self.debug.append({
                "ev": "trim", "committed": " ".join(committed_words)[-70:],
                "cut_s": round(cut / self.sample_rate, 2),
                "ledger_left": " ".join(self.untrimmed[acc:acc + 8]),
                "segs": [compact(sg.text)[:40] for sg in segs][:6]})
        if cut <= 0:
            return
        cut = min(cut, snapshot_size)
        self._discard_prefix(cut)
        self.untrimmed = self.untrimmed[acc:]
        self.committer = SentenceCommitter(stable_passes=self.stable_passes)

    def flush(self, abort_cb=None) -> list[str]:
        """End of turn: decode whatever remains, then release the tail.

        The edge guard does not apply here — the speaker has stopped, the
        buffer ends in real trailing silence, and committer.flush() releases
        the tail regardless.

        A buffer past the soft cap drains only its front span per pass, so
        flushing after ONE pass would drop everything behind the span. Drain
        until the buffer is under the cap, then decode the remainder.
        """
        newly: list[str] = []
        while self.buffer_seconds > self.soft_cap_s:
            got = self.decode_pass(abort_cb=abort_cb)
            newly += got
            if not got:
                break                       # no progress — do not spin
        final_newly = self.decode_pass(abort_cb=abort_cb)
        newly += final_newly
        # A complete endpoint decode may remove the punctuation present in its
        # previews. Sentence indexes then collapse, so reconcile by the words
        # whose audio is still buffered and keep the authoritative final tail.
        if final_newly:
            left = self.committer.flush()
        else:
            final_tail, _, aligned = self._strip_untrimmed(
                self._last_raw, include_tracked=True)
            left = ([compact(final_tail)] if aligned and compact(final_tail)
                    else self.committer.flush())
        self.all_committed.extend(left)
        self.pending = ""
        return newly + left

    def finalize_cached(self, *, decode_produced_commits: bool = False
                        ) -> list[str]:
        """Finalize a probable-end decode without re-decoding added silence.

        The caller may use this only after endpointing confirms that no voiced
        packet followed the speculative snapshot. Audio captured afterward is
        therefore confirmation silence, not omitted speech. If the snapshot
        was too short to decode, fall back to the ordinary final pass.
        """
        if not self._last_raw:
            return self.flush()
        if decode_produced_commits:
            left = self.committer.flush()
        else:
            final_tail, _, aligned = self._strip_untrimmed(
                self._last_raw, include_tracked=True)
            left = ([compact(final_tail)] if aligned and compact(final_tail)
                    else self.committer.flush())
        self.all_committed.extend(left)
        self.pending = ""
        return left

    def hard_flush(self) -> list[str]:
        """Cap backstop: speech that never finishes a sentence. Never silent."""
        left = self.committer.flush()
        self.all_committed.extend(left)
        self.reset_audio()
        return left

    def reset_audio(self) -> None:
        with self._lock:
            self._buf_size = 0
            self._since_decode = 0
        self.committer = SentenceCommitter(stable_passes=self.stable_passes)
        self.pending = ""
        self.untrimmed = []
        self._last_raw = ""

    def reset(self) -> None:
        """New turn: clear everything including the committed text."""
        self.reset_audio()
        self.all_committed = []
        self.decodes = 0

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
    """Silero VAD. Emits speech_start / last_meaningful / speech_end.

    Shared by both backends so endpoint detection is not a variable in the
    comparison. Backend B may additionally let the model decide when to speak;
    that is recorded separately rather than replacing these events.
    """

    def __init__(self, noise_threshold: float, hangover_ms: int = 1800,
                 min_speech_ms: int = 400, max_speech_ms: int = 30000,
                 aggressiveness: int = 3, hard_max_speech_ms: int = 45000) -> None:
        self.vad = SileroVad()
        self._vad_active = False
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
        self._vad_active = False

    def is_voiced(self, frame: np.ndarray) -> bool:
        probability = self.vad.probability(frame)
        threshold = self.vad.close_p if self._vad_active else self.vad.open_p
        voiced = probability >= threshold
        if voiced:
            self._vad_active = True
        return voiced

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

# ══ section: session_log.py ══════════════════════════════════════════════════════════════════
"""Shared append-only session log: everything HEARD, tagged by what became of it.

    context       sent to the LLM (real, addressed speech)
    context_end   end marker for streamed context spans (contains no repeated text)
    noise         heard clearly, but not addressed to the agent (no wake phrase)
    environment   non-speech sound — clapping, clinking, typing
    gate_dropped  below the level gate (never transcribed; level recorded)
    stt_empty     admitted audio produced no transcript (seconds recorded)
    pipeline_error worker failure, with stage and detail
    audio_overrun bounded live queue dropped old frames (running count recorded)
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

LOG_DIR = Path(__file__).resolve().parent / "logs"


def session_log(app: str):
    """Returns (path, log). log(kind, text="", **extra) appends one line."""
    LOG_DIR.mkdir(exist_ok=True)
    path = LOG_DIR / f"voice_{datetime.date.today().isoformat()}.jsonl"
    fh = open(path, "a", buffering=1)
    write_lock = threading.Lock()

    def log(kind: str, text: str = "", **extra) -> None:
        line = json.dumps({"t": time.time(), "app": app, "kind": kind,
                           "text": text, **extra}, ensure_ascii=False) + "\n"
        with write_lock:
            fh.write(line)
    return path, log


class TranscriptCommitLedger:
    """Accept indexed ASR commits once while preserving genuine repetitions.

    Content-based de-duplication is wrong for speech: a user may intentionally
    repeat the same sentence. The ASR worker therefore publishes the sentence's
    monotonic index. Re-delivery of an old index is ignored; a new index is
    committed even when its text is identical. Out-of-order events wait until
    the missing index arrives.
    """

    def __init__(self) -> None:
        self.reset()

    @property
    def next_index(self) -> int:
        return self._next

    def reset(self) -> None:
        self._next = 0
        self._pending: dict[int, str] = {}
        self._committed: dict[int, str] = {}

    def accept(self, index: int, text: str) -> list[tuple[int, str]]:
        text = " ".join(text.split())
        if not text:
            return []
        if index < self._next:
            previous = self._committed.get(index)
            if previous is not None and previous != text:
                raise ASRError(
                    f"immutable transcript commit {index} changed from "
                    f"{previous!r} to {text!r}"
                )
            return []
        previous = self._pending.get(index)
        if previous is not None and previous != text:
            raise ASRError(
                f"pending transcript commit {index} changed from "
                f"{previous!r} to {text!r}"
            )
        self._pending.setdefault(index, text)
        ready: list[tuple[int, str]] = []
        while self._next in self._pending:
            committed = self._pending.pop(self._next)
            self._committed[self._next] = committed
            ready.append((self._next, committed))
            self._next += 1
        return ready

    def finish(self, sentences: list[str]) -> list[tuple[int, str]]:
        ready: list[tuple[int, str]] = []
        for index, text in enumerate(sentences):
            ready.extend(self.accept(index, text))
        return ready

# ══ section: streaming/config.py ═════════════════════════════════════════════════════════════
"""Tunables for the concurrent pipeline. Every value here is a latency or a
stability trade, so they live in one place rather than scattered as literals.
"""


from dataclasses import dataclass, field, asdict


@dataclass
class VADConfig:
    aggressiveness: int = 3
    # Three-stage endpointing instead of one silence timeout. "Probably ended"
    # fires early so ASR can start speculatively; "confirmed" is what finalizes
    # the turn. The gap is what stops a hesitation from cutting you off.
    probably_ended_ms: int = 280
    confirmed_ended_ms: int = 1800
    min_speech_ms: int = 300
    max_speech_ms: int = 30000
    hard_max_speech_ms: int = 45000
    # A pause longer than probably_ended but followed by more speech is treated
    # as hesitation and the turn continues.
    hesitation_grace_ms: int = 420


@dataclass
class ASRConfig:
    model: str = "base.en"  # 0.98% held-out WER; interactive latency profile
    language: str = "en"
    # pywhispercpp has no partial-transcript API (verified on the installed
    # build). new_segment_callback gives per-segment output inside one call and
    # abort_callback makes the call cancellable — that is what we use.
    emit_provisional_segments: bool = True


@dataclass
class LLMConfig:
    max_tokens: int = 220
    temperature: float = 0.7
    top_p: float = 0.95
    max_history_turns: int = 8
    system_prompt: str = (
        "You are a helpful voice assistant. Answer in 1-3 short sentences of "
        "plain conversational English. No markdown, no lists, no emojis.")


@dataclass
class ChunkerConfig:
    """When to flush accumulated tokens to TTS.

    Small first chunk = earlier speech. Too small = choppy prosody, because
    Kokoro cannot apply sentence intonation to a fragment.
    """
    sentence_punct: str = ".!?"
    clause_punct: str = ",;:"
    min_chars: int = 24            # never flush a fragment shorter than this
    first_chunk_min_chars: int = 8   # except the first, where latency dominates
                                     # (short complete sentences like "Sure thing."
                                     #  should reach the speaker immediately)
    max_chars: int = 220           # flush regardless, to bound TTS latency
    max_wait_s: float = 0.9        # flush on silence from the LLM


@dataclass
class PlaybackConfig:
    # Small enough that a barge-in feels instant, large enough not to underrun.
    # This is the direct trade named in the spec: buffered audio is latency you
    # cannot cancel.
    target_buffer_ms: int = 400
    max_buffer_ms: int = 1200


@dataclass
class QueueConfig:
    """All queues bounded. Unbounded queues turn a slow stage into a memory leak."""
    audio_frames: int = 200        # ~6s at 30ms
    asr_jobs: int = 4
    llm_jobs: int = 4
    tts_jobs: int = 16
    playback_chunks: int = 32


@dataclass
class StreamingConfig:
    vad: VADConfig = field(default_factory=VADConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    chunker: ChunkerConfig = field(default_factory=ChunkerConfig)
    playback: PlaybackConfig = field(default_factory=PlaybackConfig)
    queues: QueueConfig = field(default_factory=QueueConfig)
    # Assistant playback leaks into the mic. Without AEC the level gate alone
    # decides, which is why headphones are the honest early-dev answer.
    use_aec: bool = True
    barge_in_frames: int = 4

    def to_dict(self) -> dict:
        return asdict(self)

# ══ section: streaming/events.py ═════════════════════════════════════════════════════════════
"""Semantic event bus.

Components publish what happened; they never call the next component directly.
That is what makes cancellation tractable — a cancelled generation stops being
referenced rather than having to be unwound through a call chain.

Publishing is safe from any thread (model workers are threads, the manager is
asyncio), so handlers run on the publisher's thread and must be cheap.
"""


import threading
import traceback
from collections import defaultdict
from dataclasses import dataclass, field

# -- user / turn
USER_SPEECH_STARTED = "USER_SPEECH_STARTED"
USER_SPEECH_PROBABLY_ENDED = "USER_SPEECH_PROBABLY_ENDED"
USER_SPEECH_CONFIRMED_ENDED = "USER_SPEECH_CONFIRMED_ENDED"
USER_HESITATION_DETECTED = "USER_HESITATION_DETECTED"
USER_TURN_FINALIZED = "USER_TURN_FINALIZED"
USER_INTERRUPTED = "USER_INTERRUPTED"
USER_COMMAND_ACCEPTED = "USER_COMMAND_ACCEPTED"
CONVERSATION_CLOSED = "CONVERSATION_CLOSED"

# -- asr
ASR_STARTED = "ASR_STARTED"
ASR_PROVISIONAL = "ASR_PROVISIONAL"
ASR_SENTENCE = "ASR_SENTENCE"        # one sentence settled mid-turn — final text
ASR_FINAL = "ASR_FINAL"

# -- llm
LLM_GENERATION_STARTED = "LLM_GENERATION_STARTED"
LLM_FIRST_TOKEN = "LLM_FIRST_TOKEN"
LLM_CHUNK_READY = "LLM_CHUNK_READY"
LLM_GENERATION_COMPLETE = "LLM_GENERATION_COMPLETE"

# -- tts / playback
TTS_STARTED = "TTS_STARTED"
TTS_AUDIO_READY = "TTS_AUDIO_READY"
PLAYBACK_STARTED = "PLAYBACK_STARTED"
PLAYBACK_STOPPED = "PLAYBACK_STOPPED"
PLAYBACK_FLUSHED = "PLAYBACK_FLUSHED"

# -- lifecycle / health
GENERATION_CANCELLED = "GENERATION_CANCELLED"
QUEUE_DEPTH = "QUEUE_DEPTH"
QUEUE_DROP = "QUEUE_DROP"
AUDIO_OVERRUN = "AUDIO_OVERRUN"
GATE_DROPPED = "GATE_DROPPED"
AUDIO_UNDERRUN = "AUDIO_UNDERRUN"
WORKER_ERROR = "WORKER_ERROR"


class PipelineError(Exception):
    """Base for worker failures. Carries the stage so the UI can label it."""
    stage = "PIPELINE"


class ASRError(PipelineError):
    stage = "ASR"


class LLMError(PipelineError):
    stage = "LLM"


class TTSError(PipelineError):
    stage = "TTS"


class AudioError(PipelineError):
    stage = "AUDIO"


@dataclass
class Event:
    name: str
    generation_id: int | None = None
    data: dict = field(default_factory=dict)


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list] = defaultdict(list)
        self._any: list = []
        self._lock = threading.RLock()

    def subscribe(self, name: str, handler) -> None:
        with self._lock:
            self._subs[name].append(handler)

    def subscribe_all(self, handler) -> None:
        with self._lock:
            self._any.append(handler)

    def publish(self, name: str, generation_id: int | None = None, **data) -> Event:
        ev = Event(name=name, generation_id=generation_id, data=data)
        with self._lock:
            handlers = list(self._subs.get(name, ())) + list(self._any)
        for h in handlers:
            try:
                h(ev)
            except Exception:
                # A broken subscriber must never take down the worker that
                # published. Report and keep going.
                traceback.print_exc()
        return ev


class GenerationTracker:
    """Owns response generation ids and which ones are still valid.

    Everything downstream of the LLM carries an id. Cancelling one makes every
    later artifact for it — tokens, TTS jobs, rendered audio — droppable at the
    point it is produced, which is how stale speech is prevented without having
    to reach into each worker.
    """

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._lock = threading.Lock()
        self._current = 0
        self._cancelled: set[int] = set()

    def new_generation(self) -> int:
        with self._lock:
            self._current += 1
            return self._current

    @property
    def current(self) -> int:
        with self._lock:
            return self._current

    def cancel(self, generation_id: int, reason: str = "") -> None:
        with self._lock:
            if generation_id in self._cancelled:
                return
            self._cancelled.add(generation_id)
        self.bus.publish(GENERATION_CANCELLED, generation_id=generation_id, reason=reason)

    def cancel_current(self, reason: str = "") -> int:
        gid = self.current
        if gid:
            self.cancel(gid, reason)
        return gid

    def is_valid(self, generation_id: int | None) -> bool:
        if generation_id is None:
            return True
        with self._lock:
            return generation_id not in self._cancelled and generation_id == self._current

# Vendored flat: the events module's constants live at this file's top
# level, so E (the name the pipeline code uses) reads them from globals().
class _EventsView:
    def __getattr__(self, key):
        return globals()[key]

E = _EventsView()


# ══ section: streaming/ring_buffer.py ════════════════════════════════════════════════════════
"""Bounded audio ring buffer and a bounded work queue with drop accounting.

The microphone must never block. When a downstream stage falls behind, the
choice is to drop or to grow; growing turns a slow ASR into an OOM, so these
drop and count. A silently-dropped frame looks identical to a quiet room, which
is why every drop is counted and surfaced.
"""


import queue
import threading

import numpy as np


class AudioRingBuffer:
    """Fixed-capacity float32 mono ring. Writes never block or allocate."""

    def __init__(self, capacity_samples: int) -> None:
        self.capacity = int(capacity_samples)
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._write = 0
        self._filled = 0
        self._lock = threading.Lock()
        self.overruns = 0          # samples overwritten before being read

    def write(self, frame: np.ndarray) -> None:
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        n = frame.size
        if n == 0:
            return
        with self._lock:
            if n >= self.capacity:
                self._buf[:] = frame[-self.capacity:]
                self._write = 0
                self.overruns += n - self.capacity
                self._filled = self.capacity
                return
            end = self._write + n
            if end <= self.capacity:
                self._buf[self._write:end] = frame
            else:
                first = self.capacity - self._write
                self._buf[self._write:] = frame[:first]
                self._buf[:n - first] = frame[first:]
            self._write = end % self.capacity
            if self._filled + n > self.capacity:
                self.overruns += self._filled + n - self.capacity
                self._filled = self.capacity
            else:
                self._filled += n

    def read_last(self, n_samples: int) -> np.ndarray:
        """Most recent n samples, oldest first. Does not consume."""
        with self._lock:
            n = min(int(n_samples), self._filled)
            if n == 0:
                return np.zeros(0, dtype=np.float32)
            start = (self._write - n) % self.capacity
            if start + n <= self.capacity:
                return self._buf[start:start + n].copy()
            first = self.capacity - start
            return np.concatenate([self._buf[start:], self._buf[:n - first]])

    def available(self) -> int:
        with self._lock:
            return self._filled

    def clear(self) -> None:
        with self._lock:
            self._filled = 0
            self._write = 0


class BoundedQueue:
    """queue.Queue that drops the oldest item instead of blocking a producer."""

    def __init__(self, maxsize: int, name: str = "queue") -> None:
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.name = name
        self.drops = 0
        self.max_depth = 0

    def put(self, item) -> bool:
        """Returns False if something had to be dropped to make room."""
        dropped = False
        while True:
            try:
                self._q.put_nowait(item)
                break
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self.drops += 1
                    dropped = True
                except queue.Empty:
                    pass
        self.max_depth = max(self.max_depth, self._q.qsize())
        return not dropped

    def get(self, timeout: float | None = 0.2):
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear(self) -> int:
        n = 0
        while True:
            try:
                self._q.get_nowait()
                n += 1
            except queue.Empty:
                return n

    def depth(self) -> int:
        return self._q.qsize()

    def stats(self) -> dict:
        return {"name": self.name, "depth": self.depth(),
                "max_depth": self.max_depth, "drops": self.drops}

# ══ section: streaming/chunker.py ════════════════════════════════════════════════════════════
"""Phrase chunker — turns an LLM token stream into TTS-sized units.

Neither extreme works: one token per synthesis is unintelligible, and waiting
for the whole answer is the sequential pipeline we are trying to escape. The
rules below flush at the first point that is both linguistically sensible and
long enough for Kokoro to apply sane intonation.

The first chunk is allowed to be shorter than the rest, because time-to-first-
audio is dominated by it and a slightly clipped opening phrase is a much smaller
cost than an extra half second of silence.
"""


import time



class PhraseChunker:
    def __init__(self, cfg: ChunkerConfig | None = None) -> None:
        self.cfg = cfg or ChunkerConfig()
        self.reset()

    def reset(self) -> None:
        self._buf = ""
        self._emitted = 0
        self._last_token_at = time.perf_counter()

    def push(self, text: str) -> list[str]:
        """Add tokens. Returns any phrases ready to synthesize now."""
        if text:
            self._buf += text
            self._last_token_at = time.perf_counter()
        return self._drain()

    def tick(self) -> list[str]:
        """Call periodically. Flushes on LLM stall so we don't sit on a phrase."""
        if self._buf.strip() and (
                time.perf_counter() - self._last_token_at) >= self.cfg.max_wait_s:
            out = self._buf.strip()
            self._buf = ""
            self._emitted += 1
            return [out]
        return []

    def flush(self) -> list[str]:
        """End of generation — emit whatever is left."""
        out = self._buf.strip()
        self._buf = ""
        if out:
            self._emitted += 1
            return [out]
        return []

    def _min_chars(self) -> int:
        return (self.cfg.first_chunk_min_chars if self._emitted == 0
                else self.cfg.min_chars)

    def _drain(self) -> list[str]:
        out: list[str] = []
        while True:
            idx = self._split_point()
            if idx is None:
                break
            phrase = self._buf[:idx].strip()
            self._buf = self._buf[idx:].lstrip()
            if phrase:
                out.append(phrase)
                self._emitted += 1
        return out

    def _split_point(self) -> int | None:
        buf = self._buf
        min_chars = self._min_chars()

        # Hard cap first: a runaway sentence must not stall speech.
        if len(buf) >= self.cfg.max_chars:
            cut = self._last_index(buf[:self.cfg.max_chars], " ")
            return cut + 1 if cut > 0 else self.cfg.max_chars

        # Sentence end — the natural, best-sounding boundary.
        for i, ch in enumerate(buf):
            if ch in self.cfg.sentence_punct and i + 1 >= min_chars:
                # Don't split "3.5" or "Dr. Smith" mid-number/abbreviation.
                if ch == "." and i + 1 < len(buf) and buf[i + 1].isdigit():
                    continue
                return i + 1

        # Clause boundary, but only once the phrase is comfortably long, so we
        # don't machine-gun short fragments at the synthesizer.
        if len(buf) >= max(min_chars * 2, self.cfg.min_chars):
            for i, ch in enumerate(buf):
                if ch in self.cfg.clause_punct and i + 1 >= min_chars * 2:
                    return i + 1
        return None

    @staticmethod
    def _last_index(s: str, sub: str) -> int:
        try:
            return s.rindex(sub)
        except ValueError:
            return -1

# ══ section: streaming/manager.py ════════════════════════════════════════════════════════════
"""ConversationManager — wires the workers together through the event bus.

State is deliberately a set of independent flags rather than one enum. Real
conversation is not mutually exclusive: during a barge-in the user is speaking
*and* the assistant is still speaking *and* the LLM is still generating, all at
the same instant. An enum would force that moment to be a lie, and it is exactly
the moment we are trying to measure.
"""


import threading
from dataclasses import dataclass, asdict

import numpy as np



@dataclass
class ConversationState:
    user_speaking: bool = False
    assistant_speaking: bool = False
    llm_generating: bool = False
    tts_generating: bool = False
    asr_running: bool = False
    last_error: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class ConversationManager:
    def __init__(self, bus: E.EventBus, cfg: StreamingConfig,
                 tracker: E.GenerationTracker) -> None:
        self.bus = bus
        self.cfg = cfg
        self.tracker = tracker
        self.state = ConversationState()
        self._lock = threading.Lock()
        self.transcript: list[tuple[str, str]] = []
        self.provisional = ""
        self.errors: dict[str, str] = {}
        # 0.0 = closed; set to a monotonic deadline when we finish speaking
        self._followup_deadline = 0.0
        self._turn_started_at = 0.0
        self._generation_started_at: dict[int, float] = {}
        self._conversation_open = False
        # inputs to the contextual follow-up window
        self._exchange_turns = 0
        self._agent_asked = False

        self.asr_jobs = BoundedQueue(cfg.queues.asr_jobs, "asr")
        self.llm_jobs = BoundedQueue(cfg.queues.llm_jobs, "llm")
        self.tts_jobs = BoundedQueue(cfg.queues.tts_jobs, "tts")
        self.playback_jobs = BoundedQueue(cfg.queues.playback_chunks, "playback")

        self.asr_worker = None
        self.llm_worker = None
        self.playback_worker = None

        for name, handler in (
            (E.USER_SPEECH_STARTED, self._on_speech_start),
            (E.USER_TURN_FINALIZED, self._on_turn_finalized),
            (E.USER_INTERRUPTED, self._on_interrupted),
            (E.ASR_STARTED, self._on_asr_started),
            (E.ASR_PROVISIONAL, self._on_asr_provisional),
            (E.ASR_FINAL, self._on_asr_final),
            (E.LLM_GENERATION_STARTED, self._on_llm_started),
            (E.LLM_CHUNK_READY, self._on_llm_chunk),
            (E.LLM_GENERATION_COMPLETE, self._on_llm_complete),
            (E.TTS_STARTED, self._on_tts_started),
            (E.TTS_AUDIO_READY, self._on_tts_audio),
            (E.PLAYBACK_STARTED, self._on_playback_started),
            (E.PLAYBACK_STOPPED, self._on_playback_stopped),
            (E.WORKER_ERROR, self._on_worker_error),
        ):
            bus.subscribe(name, handler)

    # -- state helpers ------------------------------------------------------
    def _set(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(self.state, k, v)

    def snapshot(self) -> dict:
        with self._lock:
            return self.state.as_dict()

    # -- handlers -----------------------------------------------------------
    def _on_speech_start(self, ev) -> None:
        self._set(user_speaking=True)
        self._turn_started_at = float(
            ev.data.get("started_at", time.monotonic()))
        if self.asr_worker is not None and hasattr(self.asr_worker, "start_turn"):
            ev.data["turn_id"] = self.asr_worker.start_turn()

    def _on_turn_finalized(self, ev) -> None:
        self._set(user_speaking=False)
        audio = ev.data.get("audio")
        if audio is None or np.asarray(audio).size == 0:
            return
        gen = self.tracker.new_generation()
        self._generation_started_at[gen] = float(
            ev.data.get("started_at", self._turn_started_at))
        # Atomically rotate the live engine at the acoustic turn boundary.
        # New mic frames can then enter a fresh engine while this sealed one is
        # flushed, without merging a rapid follow-up into the previous text.
        sealed = (self.asr_worker.seal_turn()
                  if self.asr_worker is not None
                  and hasattr(self.asr_worker, "seal_turn") else None)
        if sealed is not None:
            ev.data["turn_id"] = getattr(sealed, "turn_id", 0)
        self.asr_jobs.put((audio, gen, sealed) if sealed is not None else (audio, gen))

    def _on_interrupted(self, ev) -> None:
        """Barge-in. Everything downstream of the current generation dies."""
        gid = self.tracker.cancel_current("user_barge_in")
        self._generation_started_at.pop(gid, None)
        self._set(user_speaking=True)
        if self.asr_worker is not None:
            self.asr_worker.abort()
        self.tts_jobs.clear()
        if self.playback_worker is not None:
            self.playback_worker.flush()
        self._set(assistant_speaking=False, llm_generating=False,
                  tts_generating=False)
        self.bus.publish(E.GENERATION_CANCELLED, generation_id=gid,
                         reason="user_barge_in")

    def _on_asr_started(self, ev) -> None:
        self._set(asr_running=True)
        self.provisional = ""

    def _on_asr_provisional(self, ev) -> None:
        # Provisional text is for the UI only. It never reaches the LLM: an
        # unstable transcript sent as final has no correction path.
        self.provisional = ev.data.get("text", "")

    def _on_asr_final(self, ev) -> None:
        self._set(asr_running=False)
        self.provisional = ""
        text = ev.data.get("text", "").strip()
        if not text or not self.tracker.is_valid(ev.generation_id):
            return
        started_at = self._generation_started_at.pop(
            ev.generation_id, 0.0)
        if is_non_speech(text):
            # Environmental sound: its own category. Recorded in the transcript
            # so it is auditable, never queued for the LLM.
            self.transcript.append(("Environment", text))
            return

        # ADDRESSEE GATE. This app carried find_wake() in its vendored block
        # but never called it, so every transcribed sentence — a TV, a podcast,
        # someone else's conversation — reached the LLM and got a spoken reply.
        # In a shared room that is the difference between an assistant and a
        # nuisance.
        #
        # Two ways in, matching the sequential apps:
        #   * the wake phrase was spoken, or
        #   * we are inside the follow-up window after our own reply, so the
        #     user can just keep talking instead of re-addressing a machine
        #     they are already in conversation with.
        committed_text = text
        wake_hit = _match_wake(committed_text)
        is_followup = turn_started_in_followup(
            started_at, self._followup_deadline)
        if wake_hit is not None:
            wake, command = wake_hit
        elif is_followup:
            wake, command = "", committed_text
        else:
            # Overheard, not ignored: kept in the transcript so a missed wake
            # is visible after the fact rather than silently swallowed.
            self.transcript.append(("Overheard", committed_text))
            return

        self._followup_deadline = 0.0        # consumed; re-armed when we reply
        self.transcript.append(("User", committed_text))
        self.bus.publish(
            E.USER_COMMAND_ACCEPTED, generation_id=ev.generation_id,
            **context_log_fields(
                committed_user_text(committed_text, command), command,
                wake=wake, followup=is_followup))
        if not command:
            # Wake-only utterance: admit one contextual command, but do not
            # waste an LLM generation on the trigger itself.
            self._conversation_open = True
            self._followup_deadline = time.monotonic() + followup_window(
                turns=self._exchange_turns, agent_asked=self._agent_asked)
            return
        if closes_conversation(command):
            self._conversation_open = False
            self._followup_deadline = 0.0
            self._exchange_turns = 0
            self._agent_asked = False
            if self.llm_worker is not None:
                self.llm_worker.reset_history()
            self.transcript.append(("Assistant", "Goodbye."))
            self.tts_jobs.put(("Goodbye.", ev.generation_id))
            self.bus.publish(
                E.CONVERSATION_CLOSED, generation_id=ev.generation_id,
                text=committed_text, command=command)
            return

        self._conversation_open = True
        self._exchange_turns += 1
        self.llm_jobs.put((command, ev.generation_id))

    def _on_llm_started(self, ev) -> None:
        self._set(llm_generating=True)

    def _on_llm_chunk(self, ev) -> None:
        if self.tracker.is_valid(ev.generation_id):
            self.tts_jobs.put((ev.data["text"], ev.generation_id))

    def _on_llm_complete(self, ev) -> None:
        self._set(llm_generating=False)
        text = ev.data.get("text", "").strip()
        if text:
            self.transcript.append(("Assistant", text))
            # an answer is owed when WE asked; the window widens for it
            self._agent_asked = agent_asked_question(text)

    def _on_tts_started(self, ev) -> None:
        self._set(tts_generating=True)

    def _on_tts_audio(self, ev) -> None:
        if self.tracker.is_valid(ev.generation_id):
            self.playback_jobs.put(
                (ev.data["pcm"], ev.generation_id, ev.data.get("rate", 24000)))

    def _on_playback_started(self, ev) -> None:
        self._set(assistant_speaking=True)

    def _on_playback_stopped(self, ev) -> None:
        self._set(assistant_speaking=False, tts_generating=False)
        # The reply just finished, so a follow-up is likely and the wake phrase
        # would be unnatural. Timed from the END of speech, not the start, or a
        # long answer eats its own window.
        if self._conversation_open:
            self._followup_deadline = time.monotonic() + followup_window(
                turns=self._exchange_turns, agent_asked=self._agent_asked)
        else:
            self._followup_deadline = 0.0

    def _on_worker_error(self, ev) -> None:
        stage = ev.data.get("stage", "PIPELINE")
        detail = ev.data.get("detail", "")
        self.errors[stage] = detail
        self._set(last_error=f"{stage}: {detail}")

    def queue_stats(self) -> list[dict]:
        return [q.stats() for q in (self.asr_jobs, self.llm_jobs,
                                    self.tts_jobs, self.playback_jobs)]

# ══ section: streaming/workers.py ════════════════════════════════════════════════════════════
"""The long-running workers.

## Why threads and not processes or pure asyncio

Measured against what each library actually does:

* **AudioCapture / Playback** — sounddevice delivers frames from a PortAudio
  callback on a native thread. That is not negotiable and not asyncio; the
  callback must return in microseconds, so it only ever enqueues.
* **ASR (pywhispercpp)**, **LLM (llama-cpp-python)**, **TTS (Kokoro/torch)** —
  all three are C/C++ or ATen extensions that release the GIL for the duration
  of inference. A Python thread blocked inside them does not stall the event
  loop, so threads give real parallelism with zero IPC.
* **ConversationManager / event bus** — asyncio, because coordination is
  I/O-shaped and cancellation is easier to express there.

Processes were rejected: every audio buffer and token would need pickling across
a pipe, and each worker would load its own copy of a multi-GB model. The GIL is
not the bottleneck here — all three heavy stages release it.

The real contention is the **GPU**, not the GIL: llama.cpp decode and Kokoro
synthesis both want Metal. They overlap in wall-clock but do not run free of
each other, which caps how much the LLM/TTS overlap can actually buy.
"""


import threading
import time

import numpy as np


CAPTURE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = CAPTURE_RATE * FRAME_MS // 1000
KOKORO_RATE = 24000


class Worker(threading.Thread):
    """Base worker: named, daemon, and it reports its own failures."""

    stage = "WORKER"

    def __init__(self, bus: E.EventBus, name: str) -> None:
        super().__init__(name=name, daemon=True)
        self.bus = bus
        # Do not shadow threading.Thread._stop(): join() calls that private
        # method after the run loop exits. An Event under the same name made
        # clean shutdown raise `TypeError: 'Event' object is not callable`.
        self._stop_event = threading.Event()
        self.error: str | None = None

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            self.work()
        except Exception as exc:                      # failure isolation
            self.error = f"{type(exc).__name__}: {exc}"
            self.bus.publish(E.WORKER_ERROR, stage=self.stage, detail=self.error)

    def work(self) -> None:
        raise NotImplementedError


class EchoGuard:
    """Stops the assistant's own voice being heard as a barge-in.

    Second line of defence only. SharedAudio now runs one duplex stream and
    cancels the echo with Speex before frames ever reach here, so this just
    catches whatever residual survives cancellation. The ratio is therefore
    modest — a high one would reject genuine barge-in, which was the previous
    behaviour when this gate was doing the job alone.
    """

    def __init__(self, ratio: float = 1.5) -> None:
        self.ratio = ratio
        self._ref_energy = 0.0
        self._lock = threading.Lock()

    def note_playback(self, pcm: np.ndarray) -> None:
        e = float(np.sqrt(np.mean(np.square(pcm)))) if pcm.size else 0.0
        with self._lock:
            self._ref_energy = max(self._ref_energy * 0.7, e)

    def decay(self) -> None:
        with self._lock:
            self._ref_energy *= 0.85

    def is_probably_user(self, frame: np.ndarray, floor: float) -> bool:
        e = float(np.sqrt(np.mean(np.square(frame))))
        with self._lock:
            ref = self._ref_energy
        return e >= floor and e >= ref * self.ratio


class VADWorker(Worker):
    """Continuous VAD with three-stage endpointing.

    A single silence timeout forces one choice: cut people off, or feel slow.
    Splitting "probably ended" from "confirmed ended" lets downstream stages
    start speculatively on the first while the turn only finalizes on the
    second, and a resumption in between is reported as hesitation.
    """

    stage = "VAD"

    def __init__(self, bus: E.EventBus, cfg: StreamingConfig,
                 frames: BoundedQueue, noise_floor: float,
                 echo: EchoGuard, is_playing) -> None:
        super().__init__(bus, "VADWorker")
        self.cfg = cfg
        self.vad = SileroVad()
        self._vad_active = False
        self.frames = frames
        self.noise_floor = noise_floor
        self.echo = echo
        self.is_playing = is_playing
        self.turn_audio: list[np.ndarray] = []
        self._barge_frames = 0
        self.turn_started_at = 0.0
        # Optional: called with each in-speech frame so ASR can transcribe
        # incrementally during the turn instead of all at once at the end.
        self.live_feed = None

        v = cfg.vad
        self.blocks_probably = max(1, v.probably_ended_ms // FRAME_MS)
        self.blocks_confirmed = max(2, v.confirmed_ended_ms // FRAME_MS)
        self.blocks_min = max(1, v.min_speech_ms // FRAME_MS)
        self.blocks_max = max(self.blocks_min, v.max_speech_ms // FRAME_MS)
        self.blocks_hard_max = max(self.blocks_max, v.hard_max_speech_ms // FRAME_MS)

    def _voiced(self, frame: np.ndarray) -> bool:
        """Stage 1 is Silero voice probability, independent of proximity."""
        probability = self.vad.probability(frame)
        threshold = self.vad.close_p if self._vad_active else self.vad.open_p
        return probability >= threshold

    def work(self) -> None:
        in_speech = False
        probably_fired = False
        blocks = silent = 0

        while not self._stop_event.is_set():
            frame = self.frames.get(timeout=0.1)
            if frame is None:
                self.echo.decay()
                continue
            voiced = self._voiced(frame)

            # Barge-in is evaluated even while speaking — the mic never closes.
            if self.is_playing():
                if voiced and self.echo.is_probably_user(frame, self.noise_floor):
                    self._barge_frames += 1
                    if self._barge_frames == self.cfg.barge_in_frames:
                        self.bus.publish(E.USER_INTERRUPTED)
                else:
                    self._barge_frames = max(0, self._barge_frames - 1)
            else:
                self._barge_frames = 0

            if voiced:
                if not in_speech:
                    in_speech = True
                    self.turn_started_at = time.monotonic()
                    self._vad_active = True
                    probably_fired = False
                    blocks = silent = 0
                    self.turn_audio = []
                    self.bus.publish(
                        E.USER_SPEECH_STARTED,
                        started_at=self.turn_started_at)
                elif probably_fired:
                    # Speech resumed after we thought it ended: a hesitation,
                    # not a turn boundary. Keep the turn open.
                    probably_fired = False
                    self.bus.publish(E.USER_HESITATION_DETECTED,
                                     pause_ms=silent * FRAME_MS)
                self.turn_audio.append(frame)
                blocks += 1
                silent = 0
                if self.live_feed is not None:
                    self.live_feed(frame)
            elif in_speech:
                self.turn_audio.append(frame)
                blocks += 1
                silent += 1
                if self.live_feed is not None:
                    self.live_feed(frame)
                if silent == self.blocks_probably and blocks >= self.blocks_min \
                        and not probably_fired:
                    probably_fired = True
                    self.bus.publish(E.USER_SPEECH_PROBABLY_ENDED)
                if blocks >= self.blocks_min and (
                        silent >= self.blocks_confirmed
                        or (blocks >= self.blocks_max and silent >= 1)
                        or blocks >= self.blocks_hard_max):
                    audio = (np.concatenate(self.turn_audio)
                             if self.turn_audio else np.zeros(0, dtype=np.float32))
                    self.bus.publish(E.USER_SPEECH_CONFIRMED_ENDED,
                                     trailing_silence_ms=silent * FRAME_MS)
                    self.bus.publish(
                        E.USER_TURN_FINALIZED, audio=audio,
                        started_at=self.turn_started_at,
                        trailing_silence_ms=silent * FRAME_MS)
                    in_speech = False
                    self.turn_started_at = 0.0
                    self._vad_active = False
                    probably_fired = False
                    blocks = silent = 0
                    self.turn_audio = []


class ASRWorker(Worker):
    """Accurate Whisper, transcribing INCREMENTALLY during the turn.

    The installed pywhispercpp has no partial-transcript API, so this uses the
    JFK-validated rolling strategy instead (core/streaming_stt.py): the VAD
    worker live-feeds in-speech frames, sentences commit as they stabilise, and
    committed audio is trimmed from the buffer. Two consequences:

      * ASR_SENTENCE fires per settled sentence DURING speech (committed zone);
        ASR_PROVISIONAL carries the still-churning tail (live zone).
      * At end of turn only the unfinished tail needs decoding, so ASR_FINAL
        arrives in roughly constant time instead of scaling with turn length.

    Stability, not haste: text reaches ASR_FINAL only after the stability rule
    or the end-of-turn flush — the LLM still never sees revisable text.
    """

    stage = "ASR"

    def __init__(self, bus: E.EventBus, cfg: StreamingConfig,
                 jobs: BoundedQueue, model,
                 incremental_every_s: float = 2.0) -> None:
        super().__init__(bus, "ASRWorker")
        self.cfg = cfg
        self.jobs = jobs
        self.model = model
        self._engine_lock = threading.Lock()
        self._turn_seq = 0
        self.engine = self._new_engine()
        self.incremental_every_s = incremental_every_s
        self._abort = threading.Event()
        self._last_inc = 0.0

    def _new_engine(self) -> IncrementalTranscriber:
        return IncrementalTranscriber(
            self.model, language=self.cfg.asr.language, stable_passes=2)

    def start_turn(self) -> int:
        """Label the current live buffer before its first frame arrives."""
        with self._engine_lock:
            self._turn_seq += 1
            self.engine.turn_id = self._turn_seq
            return self._turn_seq

    def seal_turn(self) -> IncrementalTranscriber:
        """Detach the completed turn and immediately open a fresh live buffer."""
        with self._engine_lock:
            sealed = self.engine
            self.engine = self._new_engine()
            self._last_inc = 0.0
            return sealed

    def abort(self) -> None:
        self._abort.set()
        with self._engine_lock:
            self.engine.reset()

    def feed_live(self, frame) -> None:
        """Called from the VAD worker with each in-speech frame."""
        self.engine.feed(frame)

    def work(self) -> None:
        while not self._stop_event.is_set():
            job = self.jobs.get(timeout=0.1)
            if job is not None:
                self._finalize(job)
                continue
            # Between turns / mid-turn: run an incremental pass when enough new
            # audio has arrived. During user speech the LLM and TTS are idle,
            # so this uses GPU time that would otherwise be wasted.
            now = time.monotonic()
            # Catch-up skips the interval wait, but only when NEW audio has
            # arrived — re-decoding a stale buffer cannot help and burns the
            # realtime headroom a live stream needs.
            with self._engine_lock:
                engine = self.engine
                # A one-second cadence left large-v3-turbo only 1.02x
                # realtime headroom on the production M1 Max.  Catch-up must
                # not quietly restore that overload after a six-second turn:
                # skip the wall-clock wait only when a full cadence of NEW
                # audio accumulated while the previous decode was running.
                behind = (engine.undecoded_seconds >= self.incremental_every_s
                          and engine.buffer_seconds > 6.0)
                if not (behind or (engine.undecoded_seconds >= 1.0
                                   and now - self._last_inc >= self.incremental_every_s)):
                    continue
                self._last_inc = now
                self._abort.clear()
                try:
                    if engine.over_cap():
                        engine.hard_flush()
                    newly = engine.decode_pass(abort_cb=self._abort.is_set)
                except Exception as exc:
                    self.bus.publish(E.WORKER_ERROR, stage=self.stage, detail=str(exc))
                    continue
                pending = engine.pending
                first_index = len(engine.all_committed) - len(newly)
            if self.cfg.asr.emit_provisional_segments:
                # Two zones: settled sentences graduate to the COMMITTED
                # area one by one; the LIVE area holds only the churning tail.
                for index, s in enumerate(newly, start=first_index):
                    self.bus.publish(E.ASR_SENTENCE, generation_id=None,
                                     turn_id=getattr(engine, "turn_id", 0),
                                     index=index, text=s)
                self.bus.publish(E.ASR_PROVISIONAL, generation_id=None,
                                 turn_id=getattr(engine, "turn_id", 0), text=pending)

    def _finalize(self, job) -> None:
        """End of turn. Most audio is already transcribed — flush the tail."""
        audio, gen, *rest = job
        engine = rest[0] if rest and rest[0] is not None else self.engine
        self._abort.clear()
        self.bus.publish(E.ASR_STARTED, generation_id=gen)
        try:
            if engine.buffer_seconds < 0.2 and not engine.all_committed:
                # Live feed never ran (no VAD wiring): fall back to whole-turn.
                engine.feed(np.asarray(audio, dtype=np.float32).reshape(-1))
            engine.flush(abort_cb=self._abort.is_set)
        except Exception as exc:
            self.bus.publish(E.WORKER_ERROR, stage=self.stage, detail=str(exc))
            engine.reset()
            return
        sentences = list(engine.all_committed)
        text = engine.turn_text()
        engine.reset()
        if self._abort.is_set():
            return
        self.bus.publish(E.ASR_FINAL, generation_id=gen, text=text,
                         sentences=sentences,
                         turn_id=getattr(engine, "turn_id", 0),
                         audio_seconds=np.asarray(audio).size / CAPTURE_RATE)


class LLMWorker(Worker):
    """Streams llama.cpp tokens into the phrase chunker.

    Tokens are checked against the generation tracker as they arrive, so a
    barge-in stops generation at the next token rather than at the next sentence.
    """

    stage = "LLM"

    def __init__(self, bus: E.EventBus, cfg: StreamingConfig, jobs: BoundedQueue,
                 llm, chunker, tracker: E.GenerationTracker) -> None:
        super().__init__(bus, "LLMWorker")
        self.cfg = cfg
        self.jobs = jobs
        self.llm = llm
        self.chunker = chunker
        self.tracker = tracker
        self.history = [{"role": "system", "content": cfg.llm.system_prompt}]

    def reset_history(self) -> None:
        self.history = [{"role": "system", "content": self.cfg.llm.system_prompt}]

    def work(self) -> None:
        while not self._stop_event.is_set():
            job = self.jobs.get(timeout=0.1)
            if job is None:
                continue
            text, gen = job
            if not text or not self.tracker.is_valid(gen):
                continue
            self._generate(text, gen)

    def _generate(self, text: str, gen: int) -> None:
        c = self.cfg.llm
        self.history.append({"role": "user", "content": text})
        self.chunker.reset()
        self.bus.publish(E.LLM_GENERATION_STARTED, generation_id=gen, prompt=text)
        first = False
        spoken: list[str] = []
        try:
            stream = self.llm.create_chat_completion(
                messages=self.history[-(1 + c.max_history_turns * 2):],
                max_tokens=c.max_tokens, temperature=c.temperature,
                top_p=c.top_p, stream=True)
            for part in stream:
                if not self.tracker.is_valid(gen):
                    break
                delta = part["choices"][0].get("delta", {}).get("content")
                if not delta:
                    for ph in self.chunker.tick():
                        spoken.append(ph)
                        self.bus.publish(E.LLM_CHUNK_READY, generation_id=gen, text=ph)
                    continue
                if not first:
                    first = True
                    self.bus.publish(E.LLM_FIRST_TOKEN, generation_id=gen)
                for ph in self.chunker.push(delta):
                    spoken.append(ph)
                    self.bus.publish(E.LLM_CHUNK_READY, generation_id=gen, text=ph)
        except Exception as exc:
            self.bus.publish(E.WORKER_ERROR, stage=self.stage, detail=str(exc))
            return

        if self.tracker.is_valid(gen):
            for ph in self.chunker.flush():
                spoken.append(ph)
                self.bus.publish(E.LLM_CHUNK_READY, generation_id=gen, text=ph)
            reply = " ".join(spoken).strip()
            if reply:
                self.history.append({"role": "assistant", "content": reply})
            self.bus.publish(E.LLM_GENERATION_COMPLETE, generation_id=gen, text=reply)
        else:
            # Keep history coherent: the user said it, we just never answered.
            self.history.append({"role": "assistant",
                                 "content": " ".join(spoken).strip() or "(interrupted)"})


class TTSWorker(Worker):
    """Kokoro, one phrase at a time, while the LLM keeps writing."""

    stage = "TTS"

    def __init__(self, bus: E.EventBus, jobs: BoundedQueue, pipe, voice: str,
                 tracker: E.GenerationTracker) -> None:
        super().__init__(bus, "TTSWorker")
        self.jobs = jobs
        self.pipe = pipe
        self.voice = voice
        self.tracker = tracker

    def work(self) -> None:
        while not self._stop_event.is_set():
            job = self.jobs.get(timeout=0.1)
            if job is None:
                continue
            text, gen = job
            if not self.tracker.is_valid(gen):
                continue
            self.bus.publish(E.TTS_STARTED, generation_id=gen, text=text)
            try:
                for r in self.pipe(text, voice=self.voice):
                    if not self.tracker.is_valid(gen):
                        break
                    if r.audio is None:
                        continue
                    pcm = np.asarray(r.audio, dtype=np.float32).reshape(-1)
                    self.bus.publish(E.TTS_AUDIO_READY, generation_id=gen,
                                     pcm=pcm, rate=KOKORO_RATE)
            except Exception as exc:
                self.bus.publish(E.WORKER_ERROR, stage=self.stage, detail=str(exc))


class PlaybackWorker(Worker):
    """Feeds the speaker, keeping only a small amount of audio buffered.

    Buffered audio is latency you cannot cancel: whatever is already queued must
    either play or be discarded audibly. Holding ~400ms keeps interruption
    crisp while still covering synthesis jitter.
    """

    stage = "AUDIO"

    def __init__(self, bus: E.EventBus, cfg: StreamingConfig, jobs: BoundedQueue,
                 audio, tracker: E.GenerationTracker, echo: EchoGuard,
                 on_played=None) -> None:
        super().__init__(bus, "PlaybackWorker")
        self.cfg = cfg
        self.jobs = jobs
        self.audio = audio
        self.tracker = tracker
        self.echo = echo
        self.on_played = on_played        # host records; it must not re-play
        self.buffered_ms = 0.0

    def flush(self) -> None:
        dropped = self.jobs.clear()
        self.audio.flush_playback()
        self.buffered_ms = 0.0
        self.bus.publish(E.PLAYBACK_FLUSHED, dropped_chunks=dropped)

    def work(self) -> None:
        while not self._stop_event.is_set():
            job = self.jobs.get(timeout=0.1)
            if job is None:
                self.buffered_ms = max(0.0, self.buffered_ms - 100)
                continue
            pcm, gen, rate = job
            if not self.tracker.is_valid(gen):
                continue
            # Backpressure: hold the phrase rather than queueing seconds of
            # speech that a barge-in would then have to throw away.
            while (self.buffered_ms > self.cfg.playback.max_buffer_ms
                   and not self._stop_event.is_set() and self.tracker.is_valid(gen)):
                time.sleep(0.01)
                self.buffered_ms = max(0.0, self.buffered_ms - 10)
            if not self.tracker.is_valid(gen):
                continue
            self.echo.note_playback(pcm)
            self.audio.play(pcm, rate=rate)
            if self.on_played is not None:
                self.on_played(pcm, gen)
            self.buffered_ms += 1000.0 * pcm.size / rate


sys.path.insert(0, str(Path(__file__).resolve().parent))


STT_ACCURATE = "large-v3-turbo"
KOKORO_VOICE = "af_heart"
LLM_MODEL_PATH = LLMS[DEFAULT_LLM].path      # --llm overrides


def _stt_path(name: str) -> Path:
    return (Path.home() / "Library/Application Support/pywhispercpp/models"
            / f"ggml-{name}.bin")


# Phases the UI shows, so a silent gap is never ambiguous.
UI_PHASE = {
    E.USER_SPEECH_STARTED: "hearing you…",
    E.USER_SPEECH_PROBABLY_ENDED: "…finished?",
    E.USER_HESITATION_DETECTED: "hearing you… (paused)",
    E.USER_TURN_FINALIZED: "transcribing…",
    E.ASR_FINAL: "thinking…",
    E.LLM_FIRST_TOKEN: "replying…",
    E.TTS_STARTED: "speaking…",
    E.LLM_GENERATION_COMPLETE: "listening",
    E.PLAYBACK_FLUSHED: "listening",
}


def main() -> int:
    llm_choice = parse_llm(__doc__.splitlines()[0])
    llm_path = llm_choice.path

    console = Console()
    console.rule("[bold]Hardware")
    hw = hardware_describe(
        llm_model=llm_path,
        extra={"stt_accurate": _stt_path(STT_ACCURATE)})
    console.print(hardware_render(hw))
    console.print()
    hardware_require(hw)

    cfg = StreamingConfig()
    cfg.asr.model = STT_ACCURATE

    ui = VoiceUI("Jaeger Voice · CASCADED FULL-DUPLEX [F] · CONCURRENT",
                 ["Pipeline", "Model", "Microphone", "Barge-in", "Gate"],
                 ["You spoke for", "ASR final", "LLM first token",
                  "First audio"],
                 footer="just talk — interrupt any time   ·   Ctrl-C to quit")
    log_path, log_event = session_log(Path(__file__).stem)
    ui.status("Pipeline", "7 workers, bounded queues, event bus", "cyan")
    ui.status("Model", f"{STT_ACCURATE} + {llm_choice.label} + kokoro", "green")
    ui.status("Barge-in", "armed", "green")

    console.print("[yellow]Loading models…")
    from pywhispercpp.model import Model as STTModel
    from llama_cpp import Llama
    from kokoro import KPipeline

    t0 = time.perf_counter()
    stt = STTModel(STT_ACCURATE, print_realtime=False, print_progress=False,
                   single_segment=False, no_context=True,
                   context_params={"use_gpu": True, "flash_attn": True})
    stt.transcribe(np.zeros(CAPTURE_RATE, dtype=np.float32), language="en")
    llm = Llama(model_path=str(llm_path), n_ctx=4096, n_gpu_layers=-1,
                flash_attn=True, offload_kqv=True, verbose=False)
    llm.create_chat_completion(messages=[{"role": "user", "content": "hi"}],
                               max_tokens=1, temperature=0.0)
    tts = KPipeline(lang_code="a")
    list(tts("Ready.", voice=KOKORO_VOICE))
    console.print(f"[green]Ready in {time.perf_counter()-t0:.1f}s "
                  f"(warm — the first turn is not a cold start)\n")

    bus = E.EventBus()
    tracker = E.GenerationTracker(bus)
    manager = ConversationManager(bus, cfg, tracker)
    frames = BoundedQueue(cfg.queues.audio_frames, "frames")
    echo = EchoGuard()
    chunker = PhraseChunker(cfg.chunker)

    # Latencies are measured from END-OF-TURN, not from when you started
    # speaking — otherwise every number silently includes however long you
    # talked, and cannot be compared with the benchmark's response latency.
    turn = {"start": None, "end": None, "id": 0}
    commit_ledgers: dict[int, TranscriptCommitLedger] = {}

    def commit_transcript(turn_id: int, index: int, text: str,
                          turn_final: bool) -> None:
        """Put one final ASR span in the UI and JSONL exactly once."""
        if is_non_speech(text):
            ui.said("Environment", text)
            kind = "environment"
        else:
            wake_hit = _match_wake(text)
            ui.said("Heard", text,
                    highlight=wake_hit[0] if wake_hit else None)
            kind = "heard"
        log_event(kind, text, turn_id=turn_id, sentence_index=index,
                  turn_final=turn_final)

    def on_event(ev) -> None:
        phase = UI_PHASE.get(ev.name)
        if phase:
            ui.phase(phase)
        if ev.name == E.USER_SPEECH_STARTED:
            turn["id"] = int(ev.data.get("turn_id", turn["id"] + 1))
            turn["start"] = time.perf_counter()
            turn["end"] = None
            commit_ledgers[turn["id"]] = TranscriptCommitLedger()
            ui.reset_latency()
        elif ev.name == E.USER_TURN_FINALIZED:
            turn["end"] = time.perf_counter()
            if turn["start"]:
                ui.latency("You spoke for", (turn["end"] - turn["start"]) * 1000)
        elif ev.name == E.ASR_SENTENCE and ev.data.get("text"):
            turn_id = int(ev.data.get("turn_id", turn["id"]))
            ledger = commit_ledgers.setdefault(turn_id, TranscriptCommitLedger())
            index = int(ev.data.get("index", ledger.next_index))
            for ready_index, text in ledger.accept(index, ev.data["text"]):
                commit_transcript(turn_id, ready_index, text, turn_final=False)
        elif ev.name == E.ASR_PROVISIONAL:
            ui.provisional(ev.data.get("text", ""))
        elif ev.name == E.ASR_FINAL:
            turn_id = int(ev.data.get("turn_id", turn["id"]))
            ledger = commit_ledgers.setdefault(turn_id, TranscriptCommitLedger())
            txt = ev.data.get("text", "").strip()
            if not txt:
                seconds = round(ev.data.get("audio_seconds", 0.0), 2)
                ui.note(f"STT returned no text for {seconds:.2f}s of admitted audio")
                log_event("stt_empty", seconds=seconds, turn_id=turn_id)
                commit_ledgers.pop(turn_id, None)
                _mark(ui, turn, "ASR final")
                return
            # ASR_FINAL is the LLM handoff, not a second transcript line. The
            # indexed ledger emits only tail sentences that did not already
            # settle during live speech, so the UI and JSONL contain one copy.
            sentences = ev.data.get("sentences") or split_sentences(txt)
            for ready_index, text in ledger.finish(list(sentences)):
                commit_transcript(turn_id, ready_index, text, turn_final=True)
            log_event("context_end", turn_id=turn_id,
                      sentence_count=ledger.next_index)
            commit_ledgers.pop(turn_id, None)
            _mark(ui, turn, "ASR final")
        elif ev.name == E.USER_COMMAND_ACCEPTED:
            log_event("context", **ev.data)
        elif ev.name == E.CONVERSATION_CLOSED:
            log_event("conversation_closed", ev.data.get("text", ""),
                      command=ev.data.get("command", ""))
            ui.phase("conversation closed — say the wake phrase")
        elif ev.name == E.LLM_FIRST_TOKEN:
            _mark(ui, turn, "LLM first token")
        elif ev.name == E.LLM_GENERATION_COMPLETE and ev.data.get("text"):
            ui.said("Assistant", ev.data["text"])
            log_event("reply", ev.data["text"])
        elif ev.name == E.GATE_DROPPED:
            ui.note(f"gate dropped {ev.data.get('seconds', 0):.1f}s "
                    f"(level {ev.data.get('level', 0):.3f} < "
                    f"{ev.data.get('threshold', 0):.3f})")
            log_event("gate_dropped", seconds=round(ev.data.get("seconds", 0), 1),
                      level=round(ev.data.get("level", 0), 4),
                      threshold=round(ev.data.get("threshold", 0), 4))
        elif ev.name == E.USER_INTERRUPTED:
            ui.note("barge-in — playback flushed, generation cancelled")
        elif ev.name == E.WORKER_ERROR:
            ui.note(f"{ev.data.get('stage','?')} ERROR: {ev.data.get('detail','')}")
            log_event("pipeline_error", stage=ev.data.get("stage", "?"),
                      detail=ev.data.get("detail", ""))

    bus.subscribe_all(on_event)

    with ui.live(), SharedAudio() as audio:
        ui.status("Microphone", "calibrating…", "yellow")
        noise = calibrate_noise_floor(lambda: _try_get(audio.mic_q),
                                      FRAME_SAMPLES, label="echo/barge")
        audio.drain_mic()
        ui.status("Microphone", "ACTIVE — never closes", "green")
        ui.status("Barge-in", f"armed · echo floor {noise:.3f}", "green")
        ui.status("Gate", "Silero 0.300/0.125", "green")
        ui.phase("listening")

        first_audio_seen = {"done": False}

        def on_played(pcm, gen) -> None:
            if not first_audio_seen["done"]:
                first_audio_seen["done"] = True
                _mark(ui, turn, "First audio")

        workers = [
            VADWorker(bus, cfg, frames, noise, echo, audio.is_playing),
            ASRWorker(bus, cfg, manager.asr_jobs, stt),
            LLMWorker(bus, cfg, manager.llm_jobs, llm, chunker, tracker),
            TTSWorker(bus, manager.tts_jobs, tts, KOKORO_VOICE, tracker),
            PlaybackWorker(bus, cfg, manager.playback_jobs, audio, tracker, echo,
                           on_played=on_played),
        ]
        # The accurate model transcribes DURING your turn: the VAD worker
        # live-feeds it, ASR_PROVISIONAL drives the on-screen preview, and at
        # end of turn only the tail is left to decode. No second preview model.
        workers[0].live_feed = workers[1].feed_live
        manager.asr_worker = workers[1]
        manager.llm_worker = workers[2]
        manager.playback_worker = workers[4]
        for w in workers:
            w.start()

        bus.subscribe(E.USER_SPEECH_STARTED,
                      lambda ev: first_audio_seen.__setitem__("done", False))

        try:
            while True:
                # The mic thread fills mic_q; this loop only forwards frames and
                # never blocks on inference, so capture is continuous.
                try:
                    frame = audio.mic_q.get(timeout=0.2)
                except queue.Empty:
                    ui.status("Gate", "Silero 0.300/0.125", "green")
                    ui.tick()
                    continue
                # While you are still talking, show it accumulating — silence on
                # screen during a long turn reads as "it didn't hear me".
                if turn["start"] and not turn["end"]:
                    ui.phase(f"hearing you… {time.perf_counter()-turn['start']:.1f}s")
                if not frames.put(frame):
                    ui.note(f"audio overrun — {frames.drops} frames dropped")
                    if frames.drops == 1 or frames.drops % 10 == 0:
                        log_event("audio_overrun", dropped_frames=frames.drops,
                                  frame_ms=FRAME_MS)
        except KeyboardInterrupt:
            pass
        finally:
            for w in workers:
                w.stop()
            for w in workers:
                w.join(timeout=2)
    return 0


def _mark(ui: VoiceUI, turn: dict, label: str) -> None:
    """Milliseconds since end-of-turn — what the user actually waits."""
    if turn.get("end") is not None:
        ui.latency(label, (time.perf_counter() - turn["end"]) * 1000)


def _try_get(q: queue.Queue):
    try:
        return q.get(timeout=0.1)
    except queue.Empty:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
