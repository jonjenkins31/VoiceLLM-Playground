#!/usr/bin/env python3
"""Full-duplex local voice chat — variant of voice_sequential_fullduplex.

Pipeline: SEQUENTIAL   — main() calls think() then speak(), each to completion,
                         same loop as voice_sequential_fullduplex. The
                         LLMWorker/TTSWorker/ConversationManager classes below
                         are UNWIRED scaffolding — defined, never started. The
                         concurrent design they sketch is fully realised in
                         voice_concurrent_fullduplex.py.
Audio:    FULL-DUPLEX  — AEC + barge-in
Wake:     none — continuous
Benchmark twin: none (redundant with A0-brain + full-duplex audio)

Pipeline:
  mic + speaker -> AudioIO/AEC -> VAD worker -> phrase_queue
                                               |
                                               v
                 continuous chat loop -> 2-pass STT -> local LLM -> streaming TTS

This is intentionally not an advanced agent/tool framework. It is a focused
testbed for the improved voice loop: full-duplex audio, echo cancellation,
barge-in, two-pass STT, and streamed Kokoro TTS, while keeping the simple
llama.cpp conversation brain from voice_companion_sequential_halfduplex.py.

Run it, then just talk. Ctrl-C to quit.
"""


import collections
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyaec
import sounddevice as sd
from rich.console import Console
from scipy.signal import resample_poly
from voice_companion_sequential_halfduplex import (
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

    python voice_companion_sequential_halfduplex.py --llm e4b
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
# Reply without re-waking for this long after the assistant
# stops speaking. Same value as the other three apps.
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

# ══ section: session_log.py ══════════════════════════════════════════════════════════════════
"""Shared append-only session log: everything HEARD, tagged by what became of it.

    context       sent to the LLM (real, addressed speech)
    noise         heard clearly, but not addressed to the agent (no wake phrase)
    environment   non-speech sound — clapping, clinking, typing
    gate_dropped  below the level gate (never transcribed; level recorded)
    stt_empty     admitted audio produced no transcript (seconds recorded)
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


sys.path.insert(0, str(Path(__file__).resolve().parent))


# -- config -----------------------------------------------------------------
LLM_MODEL_PATH = LLMS[DEFAULT_LLM].path   # --llm overrides

# Fast STT runs first so short false positives are cheap. Accurate STT is used
# for the final user text that goes to the model.
STT_FAST = "large-v3-turbo"
STT_ACCURATE = STT_FAST

KOKORO_VOICE = "af_heart"
KOKORO_LANG = "a"

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000

# Speex AEC works on 10ms int16 frames. Three AEC frames become one VAD frame.
AEC_FRAME_MS = 10
AEC_FRAME_SAMPLES = SAMPLE_RATE * AEC_FRAME_MS // 1000
AEC_FRAMES_PER_VAD = FRAME_MS // AEC_FRAME_MS
AEC_FILTER_LENGTH = 3200

TTS_NATIVE_SR = 24000

PRE_ROLL_MS = 240
POST_PADDING_MS = 250
SILENCE_HANGOVER_MS = 1800
MIN_SPEECH_MS = 400
# Soft cap: past this we wait for the next pause rather than cutting mid-word.
# End of turn is decided by silence, never by a stopwatch.
MAX_SPEECH_MS = 30000
HARD_MAX_SPEECH_MS = 45000
BARGE_IN_MS = 200

SYSTEM_PROMPT = (
    "You are a helpful voice chat companion. Answer in 1-2 short sentences "
    "in plain conversational English. No markdown, no code blocks, no emojis, "
    "and no lists unless the user explicitly asks for one."
)

MAX_HISTORY_TURNS = 8


def make_beep(freq: float = 880.0, ms: int = 90,
              amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(SAMPLE_RATE * ms / 1000)) / SAMPLE_RATE
    fade = np.minimum(
        np.minimum(t / 0.01, 1.0),
        (ms / 1000 - t) / 0.01,
    ).clip(0, 1)
    return (amp * fade * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)


BEEP = make_beep()


# -- audio I/O with AEC ------------------------------------------------------
class AudioIO:
    """Full-duplex 16kHz audio with Speex acoustic echo cancellation."""

    def __init__(self) -> None:
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self._play_q: queue.Queue[np.ndarray] = queue.Queue()
        self._current_chunk = np.zeros(0, dtype=np.int16)
        self._mic_pending: list[np.ndarray] = []
        self._aec = pyaec.Aec(
            frame_size=AEC_FRAME_SAMPLES,
            filter_length=AEC_FILTER_LENGTH,
            sample_rate=SAMPLE_RATE,
            enable_preprocess=True,
        )
        self._playing = False
        self._barged = False
        self._stream = sd.Stream(
            samplerate=SAMPLE_RATE,
            channels=(1, 1),
            dtype="int16",
            blocksize=AEC_FRAME_SAMPLES,
            callback=self._cb,
            latency=("low", "low"),
        )

    def _cb(self, indata, outdata, frames, time_info, status) -> None:
        if status:
            print(f"[audio] {status}", file=sys.stderr)
        if frames != AEC_FRAME_SAMPLES:
            outdata.fill(0)
            return

        out = np.zeros(frames, dtype=np.int16)
        n_filled = 0
        while n_filled < frames:
            if len(self._current_chunk) == 0:
                try:
                    self._current_chunk = self._play_q.get_nowait()
                except queue.Empty:
                    break
            take = min(frames - n_filled, len(self._current_chunk))
            out[n_filled : n_filled + take] = self._current_chunk[:take]
            self._current_chunk = self._current_chunk[take:]
            n_filled += take

        outdata[:, 0] = out
        self._playing = (
            n_filled > 0 or len(self._current_chunk) > 0 or not self._play_q.empty()
        )

        mic_frame = indata[:, 0].astype(np.int16).tolist()
        ref_frame = out.tolist()
        cleaned = self._aec.cancel_echo(mic_frame, ref_frame)
        cleaned_arr = np.asarray(cleaned, dtype=np.int16)

        self._mic_pending.append(cleaned_arr)
        if len(self._mic_pending) >= AEC_FRAMES_PER_VAD:
            bundled = np.concatenate(self._mic_pending[:AEC_FRAMES_PER_VAD])
            self._mic_pending = self._mic_pending[AEC_FRAMES_PER_VAD:]
            f32 = (bundled.astype(np.float32) / 32767.0).reshape(-1, 1)
            self.q.put(f32)

    def play_chunk(self, chunk_int16: np.ndarray) -> None:
        self._play_q.put(chunk_int16)

    def wait_until_drained(self, poll_s: float = 0.02, max_s: float = 30.0) -> None:
        deadline = time.time() + max_s
        while time.time() < deadline:
            if self._play_q.empty() and len(self._current_chunk) == 0:
                return
            if self._barged:
                return
            time.sleep(poll_s)

    def is_playing(self) -> bool:
        return self._playing

    def interrupt_playback(self) -> None:
        with self._play_q.mutex:
            self._play_q.queue.clear()
        self._current_chunk = np.zeros(0, dtype=np.int16)
        self._barged = True

    def clear_barge(self) -> None:
        self._barged = False

    def was_barged(self) -> bool:
        return self._barged

    def drain_mic(self) -> None:
        with self.q.mutex:
            self.q.queue.clear()

    def __enter__(self) -> "AudioIO":
        self._stream.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stream.stop()
        self._stream.close()


# -- VAD worker --------------------------------------------------------------
class VadWorker(threading.Thread):
    """Accumulates VAD-detected phrases and supports barge-in during TTS."""

    def __init__(
        self,
        audio_io: AudioIO,
        fast_model,
        phrase_queue: queue.Queue,
        stop_event: threading.Event,
    ) -> None:
        super().__init__(daemon=True)
        self.audio_io = audio_io
        self.fast_model = fast_model
        self.stt_lock = threading.Lock()
        self.phrase_queue = phrase_queue
        self.stop_event = stop_event
        self.vad = SileroVad()
        self._vad_active = False

        self.silence_blocks_to_end = max(1, SILENCE_HANGOVER_MS // FRAME_MS)
        self.min_speech_blocks = max(1, MIN_SPEECH_MS // FRAME_MS)
        self.max_speech_blocks = max(self.min_speech_blocks, MAX_SPEECH_MS // FRAME_MS)
        self.hard_max_blocks = max(self.max_speech_blocks,
                                   HARD_MAX_SPEECH_MS // FRAME_MS)
        self.truncated = False        # set when the hard ceiling actually cut you
        self.pre_roll_blocks = max(0, PRE_ROLL_MS // FRAME_MS)
        self.post_pad_samples = int(SAMPLE_RATE * POST_PADDING_MS / 1000)
        self.on_environment = None
        self.on_untranscribed = None
        self.barge_blocks = max(1, BARGE_IN_MS // FRAME_MS)
        self.in_speech = False
        self.turn_started_at = 0.0

    def _is_speech(self, chunk: np.ndarray) -> bool:
        probability = self.vad.probability(chunk[:, 0])
        threshold = self.vad.close_p if self._vad_active else self.vad.open_p
        return probability >= threshold

    def _finalize(self, chunks: list[np.ndarray],
                  started_at: float = 0.0) -> None:
        audio = np.concatenate(chunks, axis=0).astype(np.float32).reshape(-1)
        audio = np.concatenate([audio, np.zeros(self.post_pad_samples, dtype=np.float32)])
        level = speech_level(audio, FRAME_SAMPLES)
        stt_error = ""
        try:
            with self.stt_lock:
                segments = self.fast_model.transcribe(audio, language="en")
            text = " ".join(s.text for s in segments).strip()
        except Exception as exc:
            print(f"[stt-fast] {exc}", file=sys.stderr)
            stt_error = f"{type(exc).__name__}: {exc}"
            text = ""
        if not text:
            if self.on_untranscribed is not None:
                self.on_untranscribed(len(audio) / SAMPLE_RATE,
                                      stt_error or "empty transcript")
            return
        if is_non_speech(text):
            if self.on_environment is not None:
                self.on_environment(text)
            return
        self.phrase_queue.put((audio, text, level, float(started_at)))

    def run(self) -> None:
        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=self.pre_roll_blocks)
        speech: list[np.ndarray] = []
        speech_blocks = 0
        silent_blocks = 0
        in_speech = False
        turn_started_at = 0.0

        while not self.stop_event.is_set():
            try:
                chunk = self.audio_io.q.get(timeout=0.3)
            except queue.Empty:
                continue

            is_speech = self._is_speech(chunk)

            if is_speech:
                if not in_speech:
                    speech = list(pre_roll)
                    # Pre-roll preserves onset audio but does not satisfy the
                    # minimum-speech requirement.
                    speech_blocks = 0
                    silent_blocks = 0
                    in_speech = True
                    turn_started_at = time.time()
                    self.turn_started_at = turn_started_at
                    self._vad_active = True
                speech.append(chunk)
                speech_blocks += 1
                silent_blocks = 0
            elif in_speech:
                speech.append(chunk)
                silent_blocks += 1
            else:
                pre_roll.append(chunk)

            self.in_speech = in_speech and speech_blocks >= self.min_speech_blocks

            if (
                in_speech
                and speech_blocks >= self.barge_blocks
                and self.audio_io.is_playing()
                and not self.audio_io.was_barged()
            ):
                self.audio_io.interrupt_playback()
                pass  # surfaced in the UI as a note

            over_soft = speech_blocks >= self.max_speech_blocks
            phrase_done = in_speech and speech_blocks >= self.min_speech_blocks and (
                silent_blocks >= self.silence_blocks_to_end
                or (over_soft and silent_blocks >= 1)      # cut at a pause
                or speech_blocks >= self.hard_max_blocks   # absolute ceiling
            )
            if speech_blocks >= self.hard_max_blocks:
                self.truncated = True
            if phrase_done:
                self._finalize(speech, started_at=turn_started_at)
                speech = []
                speech_blocks = 0
                silent_blocks = 0
                in_speech = False
                self.in_speech = False
                turn_started_at = 0.0
                self.turn_started_at = 0.0
                self._vad_active = False
                pre_roll.clear()


# -- local LLM ---------------------------------------------------------------
def load_llm():
    from llama_cpp import Llama

    print(f"[llm] loading {LLM_MODEL_PATH.name}...", flush=True)
    t0 = time.perf_counter()
    llm = Llama(
        model_path=str(LLM_MODEL_PATH),
        n_ctx=4096,
        n_gpu_layers=-1,
        flash_attn=True,
        offload_kqv=True,
        verbose=False,
    )
    print(f"[llm] loaded in {time.perf_counter()-t0:.1f}s, warming up...", flush=True)
    llm.create_chat_completion(
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=1,
        temperature=0.0,
    )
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
    out = llm.create_chat_completion(
        messages=history,
        max_tokens=200,
        temperature=0.7,
        top_p=0.95,
    )
    reply = out["choices"][0]["message"]["content"].strip()
    history.append({"role": "assistant", "content": reply})
    return clean_for_tts(reply)


# -- TTS ---------------------------------------------------------------------
def load_tts():
    from kokoro import KPipeline

    print("[tts] loading Kokoro...", flush=True)
    t0 = time.perf_counter()
    pipe = KPipeline(lang_code=KOKORO_LANG)
    list(pipe("Ready.", voice=KOKORO_VOICE))
    print(f"[tts] ready ({time.perf_counter()-t0:.1f}s)", flush=True)
    return pipe


def _resample_to_mic_rate(audio_f32: np.ndarray) -> np.ndarray:
    if audio_f32.size == 0:
        return np.zeros(0, dtype=np.int16)
    resampled = resample_poly(audio_f32, up=SAMPLE_RATE, down=TTS_NATIVE_SR)
    return np.clip(resampled * 32767.0, -32768, 32767).astype(np.int16)


def speak(pipe, audio_io: AudioIO, text: str) -> bool:
    """Stream TTS into the duplex output queue.

    Returns False when barge-in stopped playback.
    """
    if not text:
        return True
    audio_io.clear_barge()
    for r in pipe(text, voice=KOKORO_VOICE):
        if audio_io.was_barged():
            break
        if r.audio is None:
            continue
        chunk_24k = np.asarray(r.audio, dtype=np.float32)
        audio_io.play_chunk(_resample_to_mic_rate(chunk_24k))
    audio_io.wait_until_drained()
    return not audio_io.was_barged()


# -- utilities ---------------------------------------------------------------
def warm_stt(model, label: str) -> None:
    warm_audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    print(f"[{label}] warming up...", flush=True)
    t0 = time.perf_counter()
    try:
        list(model.transcribe(warm_audio, language="en"))
    except Exception as exc:
        print(f"[{label}] warm-up skipped: {exc}", file=sys.stderr, flush=True)
    else:
        print(f"[{label}] primed ({time.perf_counter()-t0:.1f}s)", flush=True)


def _stt_path(name: str) -> Path:
    """Where pywhispercpp caches its ggml models, for the hardware report."""
    return (Path.home() / "Library/Application Support/pywhispercpp/models"
            / f"ggml-{name}.bin")


def _vq_get(q):
    try:
        return q.get(timeout=0.1)
    except queue.Empty:
        return None


def main() -> int:
    global LLM_MODEL_PATH
    llm_choice = parse_llm(__doc__.splitlines()[0] if __doc__ else "")
    LLM_MODEL_PATH = llm_choice.path

    console = Console()
    console.rule("[bold]Hardware")
    hw = hardware_describe(
        llm_model=LLM_MODEL_PATH,
        extra={"stt_fast": _stt_path(STT_FAST), "stt_accurate": _stt_path(STT_ACCURATE)})
    console.print(hardware_render(hw))
    console.print()
    hardware_require(hw)      # stop here rather than dying inside llama.cpp


    from pywhispercpp.model import Model as STTModel

    print(f"[stt-fast] loading {STT_FAST}...", flush=True)
    t0 = time.perf_counter()
    fast_stt = STTModel(
        STT_FAST,
        print_realtime=False,
        print_progress=False,
        single_segment=False,
        no_context=True,
        context_params={"use_gpu": True, "flash_attn": True},
    )
    print(f"[stt-fast] ready ({time.perf_counter()-t0:.1f}s)", flush=True)
    warm_stt(fast_stt, "stt-fast")

    # One endpoint-finalized Turbo transcript; main() never re-decodes it.
    shared_stt_lock = threading.Lock()

    followup_deadline = 0.0     # closed until we have spoken
    exchange_turns = 0

    llm = load_llm()
    tts = load_tts()
    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    phrase_queue: queue.Queue[
        tuple[np.ndarray, str, float, float]
    ] = queue.Queue()
    stop_event = threading.Event()

    ui = VoiceUI("Jaeger Voice  ·  SEQUENTIAL · FULL-DUPLEX (variant)",
                 ["Mode", "Model", "Barge-in"],
                 ["Speech detected", "End-of-turn", "Reply ready", "First audio"],
                 footer="say hey jaeger · interrupt any time · Ctrl-C to quit")
    ui.status("Mode", "WAKE — say the wake phrase", "yellow")
    ui.status("Model", f"{STT_ACCURATE} + {llm_choice.label} + kokoro", "green")
    ui.status("Barge-in", "armed", "green")

    with ui.live(), AudioIO() as audio_io:
        log_path, log_event = session_log(Path(__file__).stem)
        worker = VadWorker(audio_io, fast_stt, phrase_queue, stop_event)
        worker.stt_lock = shared_stt_lock
        worker.on_environment = lambda t: (ui.said("Environment", t),
                                           log_event("environment", t))
        worker.on_untranscribed = lambda secs, reason: (
            ui.note(f"STT returned no text for {secs:.2f}s ({reason})"),
            log_event("stt_empty", seconds=round(secs, 2), reason=reason))
        worker.start()
        try:
            while True:
                try:
                    (audio, fast_text, level,
                     turn_started_at) = phrase_queue.get(timeout=0.3)
                except queue.Empty:
                    ui.tick()
                    continue
                ui.reset_latency()
                ui.latency("Speech detected", 0)
                ui.latency("End-of-turn", 0)

                ui.provisional(fast_text); ui.phase("routing committed speech…")
                if getattr(worker, "truncated", False):
                    worker.truncated = False
                    ui.note(f"{HARD_MAX_SPEECH_MS/1000:.0f}s with no pause — "
                            f"turn SPLIT here and processing continues; "
                            f"nothing was dropped (the seam may fall mid-word)")
                if not fast_text:
                    continue

                # ADDRESSEE GATE. This variant was written "Wake: none —
                # continuous", which is fine at a desk and wrong in a shared
                # room: a TV or a nearby conversation earns a spoken reply.
                # Addressed OR inside the follow-up window after our own reply,
                # so a real exchange never needs the phrase twice.
                wake_hit = _match_wake(fast_text)
                is_followup = turn_started_in_followup(
                    turn_started_at, followup_deadline)
                if wake_hit is not None:
                    heard_wake, command = wake_hit
                    committed_text = committed_user_text(fast_text, command)
                    exchange_turns = 0
                    ui.wake(heard_wake)
                elif is_followup:
                    heard_wake = None
                    command = fast_text
                    committed_text = command
                else:
                    ui.note(f"overheard (not addressed): {fast_text[:60]}")
                    log_event("noise", fast_text)
                    ui.phase("listening")
                    continue
                followup_deadline = 0.0
                if not command:
                    ui.said("User", fast_text, highlight=heard_wake)
                    log_event("wake", fast_text, phrase=heard_wake or "")
                    audio_io.clear_barge()
                    audio_io.play_chunk(BEEP)
                    followup_deadline = time.time() + followup_window(turns=0)
                    ui.status("Mode", "FOLLOW-UP — command expected", "green")
                    continue
                ui.said("User", committed_text, highlight=heard_wake)
                log_event("context", **context_log_fields(
                    committed_text, command, wake=heard_wake or "",
                    followup=is_followup))
                closing = closes_conversation(command)
                if closing:
                    history = [{"role": "system", "content": SYSTEM_PROMPT}]
                    exchange_turns = 0
                    log_event("conversation_closed", command)

                if closing:
                    ui.phase("closing conversation…")
                    reply = "Goodbye."
                    ready_ms = 0.0
                else:
                    ui.phase("thinking…")
                    t0 = time.perf_counter()
                    reply = think(llm, history, command)
                    history = trim_history(history)
                    ready_ms = (time.perf_counter()-t0)*1000
                ui.said("Assistant", reply)
                ui.latency("Reply ready", ready_ms)
                ui.phase("speaking…")

                spoke_t = time.perf_counter()
                completed = speak(tts, audio_io, reply)
                ui.latency("First audio", (time.perf_counter() - spoke_t) * 1000)
                if not completed:
                    ui.note("barge-in — reply cut short"); ui.phase("listening")
                if closing:
                    followup_deadline = 0.0
                    audio_io.drain_mic()
                    with phrase_queue.mutex:
                        phrase_queue.queue.clear()
                    ui.status("Mode", "WAKE — say the wake phrase", "yellow")
                    ui.phase("conversation closed — say the wake phrase")
                else:
                    exchange_turns += 1
                    followup_deadline = time.time() + followup_window(
                        turns=exchange_turns,
                        agent_asked=agent_asked_question(reply))
                    ui.status("Mode", "FOLLOW-UP — no wake phrase needed", "green")

        except KeyboardInterrupt:
            pass
            return 0
        finally:
            stop_event.set()
            worker.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
