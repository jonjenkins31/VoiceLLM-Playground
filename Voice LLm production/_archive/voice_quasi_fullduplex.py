#!/usr/bin/env python3
"""Full-duplex local voice chat.

QUASI FULL DUPLEX, SEQUENTIAL. Interruptible, but deaf while it thinks.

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

Pipeline: SEQUENTIAL   — same room policy as the companion half-duplex app
                         (transcribe -> think whole reply -> speak whole reply)
Audio:    QUASI FULL-DUPLEX — one duplex stream + Speex AEC keeps the mic live while
                         it speaks; you can talk over it (barge-in)
Wake:     "hey jaeger" + follow-up window
Benchmark twin: A0's brain on the harness's audio stack

Pipeline:
  mic + speaker -> AudioIO/AEC -> VAD worker -> phrase_queue
                                               |
                                               v
                 continuous chat loop -> committed STT -> local LLM -> streamed TTS

This is intentionally not an advanced agent/tool framework. It is a focused
testbed for the improved voice loop: full-duplex audio, echo cancellation,
barge-in, one committed Turbo transcript, and streamed Kokoro TTS, while keeping the simple
llama.cpp conversation brain from voice_preview_stream_halfduplex.py.

Gated by a wake phrase ("hey jaeger") so a TV or a keyboard cannot start a
conversation, then a contextual follow-up window so you only say it once. Noise
layers are shared with voice_preview_stream_halfduplex.py.

Run it, say the wake phrase, then talk. Ctrl-C to quit.
"""


import collections
import queue
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pyaec
import sounddevice as sd
from scipy.signal import resample_poly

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


# ── is the sentence FINISHED, or just paused? ────────────────────────────────
# Silence alone cannot tell those apart. "I was thinking ..." and "I was
# thinking about it." both contain a pause; only one is a finished thought.
# Cutting the first produces a half-question, and the assistant then answers
# something the user never asked — worse than waiting, because the user has to
# notice, interrupt, and start again.
#
# So the acoustic endpoint is modulated by whether the transcript LOOKS
# complete. A tail ending in a conjunction, preposition, article or auxiliary
# is mid-clause by construction: nobody ends a sentence on "and the".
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

# Short utterances that ARE whole turns — usually answers to something the
# agent just asked. Without these, "yes" waits the full incomplete window.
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
        self._stable_preview = ""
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
        self._stable_preview = ""
        self._provisional = text
        self._refresh()

    def live_transcript(self, committed: list[str], pending: str) -> None:
        """Show a stable preview prefix without putting it in the final log."""
        self._stable_preview = " ".join(committed)
        self._provisional = pending
        self._refresh()

    def said(self, who: str, text: str, highlight: str | None = None) -> None:
        """highlight: substring rendered in yellow — used for the wake phrase so
        you can see it was detected rather than having to guess."""
        self._stable_preview = ""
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
        self._stable_preview = ""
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
        live_overhead = (1 if self._stable_preview or self._provisional else 0) + 2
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
        if self._stable_preview or self._provisional:
            live = Text()
            if self._stable_preview:
                live.append(self._stable_preview, style="dim cyan")
            if self._stable_preview and self._provisional:
                live.append(" ")
            if self._provisional:
                live.append(self._provisional + " ▌", style="italic")
            else:
                live.append(" ✓", style="dim green")
        else:
            live = Text("—  (listening)", style="dim")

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
        self._buf = np.zeros(0, dtype=np.float32)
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
            self._buf = np.concatenate([self._buf, f])
            self._since_decode += f.size

    @property
    def buffer_seconds(self) -> float:
        with self._lock:
            return self._buf.size / self.sample_rate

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
            if self._buf.size < self.min_samples:
                return []
            snapshot = self._buf.copy()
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
        with self._lock:
            self._buf = self._buf[cut:]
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
        with self._lock:
            self._buf = self._buf[cut:]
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

        Valid only when endpointing confirms no voiced packet followed the
        speculative snapshot. If no usable snapshot exists, use normal flush.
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
            self._buf = np.zeros(0, dtype=np.float32)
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

# ══ section: preview.py ══════════════════════════════════════════════════════════════════════
"""Live transcript preview while the user is still speaking.

The turn-based apps transcribe once, at end of turn, so there is nothing on
screen while you talk — which reads as "it didn't hear me" and makes people stop
and restart. This runs a *second, cheap* decode over the in-progress buffer every
second and shows what it has so far, using the sentence-stability rule from the
always-listening pipelines: a sentence is settled once a later one has started,
or once it has been identical across consecutive decodes.

Two rules make this safe to bolt onto any app:

  * **It never feeds the LLM.** Preview text is display only. The turn is still
    transcribed properly at the end by the accurate model, and *that* is what
    reaches the model. Preview text may still be revised; acting on it would
    need a correction path that does not exist.
  * **It uses a small model** (base.en by default) on a separate thread, so it
    cannot slow the real pipeline. If it falls behind it drops a decode rather
    than queueing.

    preview = PreviewTranscriber(fast_model, on_update=ui_callback)
    preview.start()
    preview.feed(frame)      # every mic frame, while in speech
    preview.reset()          # at end of turn
"""


import threading
import time


CAPTURE_RATE = 16000


class PreviewTranscriber(threading.Thread):
    """Thin thread around core.streaming_stt.IncrementalTranscriber.

    The engine is the JFK-validated one: committed audio is trimmed out of the
    buffer via segment timestamps, so long turns never slide the window and
    never drop or misalign sentences — and each decode stays cheap because the
    buffer holds only the unfinished tail.
    """

    def __init__(self, model, on_update, every_s: float = 1.0,
                 min_seconds: float = 0.9, language: str = "en",
                 stable_passes: int = 2, max_seconds: float = 30.0) -> None:
        """on_update(committed: list[str], pending: str) — called from this thread."""
        super().__init__(daemon=True, name="PreviewTranscriber")
        self.engine = IncrementalTranscriber(
            model, language=language, stable_passes=stable_passes,
            sample_rate=CAPTURE_RATE, min_seconds=min_seconds,
            max_seconds=max_seconds)
        self.on_update = on_update
        self.every_s = every_s
        self._stop_event = threading.Event()
        self._decode_lock = threading.Lock()
        self.model_lock = threading.Lock()

    @property
    def decodes(self) -> int:
        return self.engine.decodes

    @property
    def committer(self):          # kept for existing tests/callers
        return self.engine.committer

    # -- called from the audio/VAD thread; must be cheap ------------------
    def feed(self, frame: np.ndarray) -> None:
        self.engine.feed(frame)

    def reset(self) -> None:
        """End of turn. The accurate transcript takes over from here."""
        with self._decode_lock:
            self.engine.reset()

    def finalize(self) -> str:
        """Flush the live engine once and return its exactly-once turn text."""
        with self._decode_lock, self.model_lock:
            self.engine.flush()
            text = self.engine.turn_text()
            self.engine.reset()
            return text

    def stop(self) -> None:
        self._stop_event.set()

    # -- worker ------------------------------------------------------------
    def run(self) -> None:
        while not self._stop_event.is_set():
            time.sleep(self.every_s)
            if self.engine.undecoded_seconds < 0.3:
                continue
            try:
                with self._decode_lock, self.model_lock:
                    if self.engine.over_cap():
                        self.engine.hard_flush()
                    self.engine.decode_pass()
            except Exception:
                continue          # a failed preview must never disturb the app
            try:
                self.on_update(list(self.engine.all_committed),
                               self.engine.pending)
            except Exception:
                pass


def live_updater(ui):
    """Show the fast model's stable prefix and churning tail in LIVE.

    "Stable" is model-relative: the accurate final pass may revise it, so this
    callback deliberately never appends to COMMITTED or the session JSONL.
    """
    def update(committed: list[str], pending: str) -> None:
        # These are stable according to the FAST preview model, but the
        # accurate model may still revise them. Keep both zones in LIVE; only
        # the accurate end-of-turn transcript enters COMMITTED/session JSONL.
        if hasattr(ui, "live_transcript"):
            ui.live_transcript(committed, pending)
        else:                           # compatibility with tiny test UIs
            ui.provisional(render(committed, pending))
    return update


def render(committed: list[str], pending: str) -> str:
    """One line for a status display: settled text plus the churning tail."""
    settled = " ".join(committed)
    if settled and pending:
        return f"{settled} {pending}"
    return settled or pending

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
SILENCE_HANGOVER_MS = 1800    # preserve a natural 1.5 s thinking pause
# Once the live preview has SETTLED at least one sentence, the very next
# micro-gap (one unvoiced 30ms frame — nearly every word boundary has one)
# commits the turn. Requiring a longer pause here starved the trigger on
# broadcast audio and let turns ride all the way to the 45s ceiling even
# though completed sentences were sitting in the window.
MIN_SPEECH_MS = 400
# Soft cap: past this we wait for the next pause rather than cutting mid-word.
# End of turn is decided by silence, never by a stopwatch.
MAX_SPEECH_MS = 30000
HARD_MAX_SPEECH_MS = 45000
BARGE_IN_MS = 300
# Barge-in also needs real level, not just a VAD hit, or AEC echo residual and
# keyboard clicks stop the reply. Raise if she still cuts herself off, lower if
# talking over her stops working. Depends on mic gain and speaker volume.
BARGE_IN_RMS = 0.02

SYSTEM_PROMPT = (
    "You are a helpful voice chat companion. Answer in 1-2 short sentences "
    "in plain conversational English. No markdown, no code blocks, no emojis, "
    "and no lists unless the user explicitly asks for one."
)

MAX_HISTORY_TURNS = 8

# Full duplex alone can't tell "talking to me" from "talking near me", so this
# gates on the wake phrase, then stays open for follow-ups. Wake phrases and
# fuzzy matching match the canonical companion half-duplex policy.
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
    """Use the room-tested, sentence-aware companion closure policy."""
    return companion_closes_conversation(text)



def make_beep(freq: float = 880.0, ms: int = 90, amp: float = 0.2) -> np.ndarray:
    """Short chime, already at mic rate so it goes straight into the play queue."""
    t = np.arange(int(SAMPLE_RATE * ms / 1000)) / SAMPLE_RATE
    fade = np.minimum(np.minimum(t / 0.01, 1.0), (ms / 1000 - t) / 0.01).clip(0, 1)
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
        # a finished sentence still needs a breath; one 30 ms frame is a
        # gap between words, not the end of a turn
        self.sentence_end_blocks = max(2, 350 // FRAME_MS)
        self.min_speech_blocks = max(1, MIN_SPEECH_MS // FRAME_MS)
        self.max_speech_blocks = max(self.min_speech_blocks, MAX_SPEECH_MS // FRAME_MS)
        self.hard_max_blocks = max(self.max_speech_blocks,
                                   HARD_MAX_SPEECH_MS // FRAME_MS)
        self.truncated = False        # set when the hard ceiling actually cut you
        self.pre_roll_blocks = max(0, PRE_ROLL_MS // FRAME_MS)
        self.post_pad_samples = int(SAMPLE_RATE * POST_PADDING_MS / 1000)
        self.barge_blocks = max(1, BARGE_IN_MS // FRAME_MS)

        # Optional live preview — display only, never sent to the LLM.
        self.preview = None
        self.on_environment = None  # callback(marker_text) — clapping, typing…
        self.on_untranscribed = None  # callback(seconds, reason)

        # Exposed so the main loop doesn't expire the follow-up window while
        # the user is still mid-sentence.
        self.in_speech = False
        self.turn_started_at = 0.0

    def _is_speech(self, chunk: np.ndarray) -> bool:
        """Stage 1 is voice probability only; proximity is not speech."""
        probability = self.vad.probability(chunk[:, 0])
        threshold = self.vad.close_p if self._vad_active else self.vad.open_p
        return probability >= threshold

    @staticmethod
    def _rms(chunk: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(chunk[:, 0]))))

    def _finalize(self, chunks: list[np.ndarray], fast_text: str = "",
                  started_at: float = 0.0) -> None:
        audio = np.concatenate(chunks, axis=0).astype(np.float32).reshape(-1)
        audio = np.concatenate([audio, np.zeros(self.post_pad_samples, dtype=np.float32)])

        level = speech_level(audio, FRAME_SAMPLES)

        text = fast_text.strip()
        stt_error = ""
        if not text:
            try:
                with self.stt_lock:
                    segments = self.fast_model.transcribe(audio, language="en")
                text = " ".join(s.text for s in segments).strip()
            except Exception as exc:
                print(f"[stt-fast] {exc}", file=sys.stderr)
                stt_error = f"{type(exc).__name__}: {exc}"
        if not text:
            if self.on_untranscribed is not None:
                self.on_untranscribed(len(audio) / SAMPLE_RATE,
                                      stt_error or "empty transcript")
            return
        if is_non_speech(text):
            # Environmental sound — clapping, clinking, typing. Whisper renders
            # these as bracketed markers. Its own category: heard and logged,
            # never sent toward the LLM, never silently discarded.
            if self.on_environment is not None:
                self.on_environment(text)
            return
        self.phrase_queue.put((audio, text, level, float(started_at)))

    def run(self) -> None:
        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=self.pre_roll_blocks)
        speech: list[np.ndarray] = []
        speech_blocks = 0
        loud_blocks = 0
        silent_blocks = 0
        in_speech = False
        barge_eligible = False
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
                    # Pre-roll preserves onset audio but is not proof of
                    # sustained speech; count only Silero-positive frames.
                    speech_blocks = 0
                    loud_blocks = 0
                    silent_blocks = 0
                    in_speech = True
                    turn_started_at = time.time()
                    self.turn_started_at = turn_started_at
                    self._vad_active = True
                    # Only speech that starts *during* playback is a barge-in. A
                    # segment that began while the model was thinking is room
                    # noise, and it used to kill the reply the instant TTS began.
                    barge_eligible = self.audio_io.is_playing()
                    if self.preview is not None and speech:
                        self.preview.feed(np.concatenate(speech)[:, 0])
                speech.append(chunk)
                speech_blocks += 1
                if self._rms(chunk) >= BARGE_IN_RMS:
                    loud_blocks += 1
                silent_blocks = 0
                if self.preview is not None:
                    self.preview.feed(chunk[:, 0])
            elif in_speech:
                speech.append(chunk)
                silent_blocks += 1
                if self.preview is not None:
                    self.preview.feed(chunk[:, 0])
            else:
                pre_roll.append(chunk)

            self.in_speech = in_speech and speech_blocks >= self.min_speech_blocks

            if (
                in_speech
                and barge_eligible
                and loud_blocks >= self.barge_blocks
                and self.audio_io.is_playing()
                and not self.audio_io.was_barged()
            ):
                self.audio_io.interrupt_playback()
                print("[barge-in] user speech detected, stopping TTS")

            over_soft = speech_blocks >= self.max_speech_blocks
            # Sentence-aware endpointing: a settled sentence + a breath ends
            # the turn; only a MID-sentence pause needs the full hangover.
            sentence_ready = (
                self.preview is not None
                and bool(self.preview.engine.all_committed))

            shown = (self.preview.engine.display_text()
                     if self.preview is not None else "")
            complete = looks_complete(shown)

            phrase_done = in_speech and speech_blocks >= self.min_speech_blocks and (
                silent_blocks >= self.silence_blocks_to_end
                or (sentence_ready and complete
                    and silent_blocks >= self.sentence_end_blocks)
                or (over_soft and silent_blocks >= self.sentence_end_blocks)
                or speech_blocks >= self.hard_max_blocks   # absolute ceiling
            )
            if speech_blocks >= self.hard_max_blocks:
                self.truncated = True
            if phrase_done:
                preview_text = self.preview.finalize() if self.preview is not None else ""
                self._finalize(
                    speech, preview_text, started_at=turn_started_at)
                speech = []
                speech_blocks = 0
                loud_blocks = 0
                silent_blocks = 0
                in_speech = False
                barge_eligible = False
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


def _try_get(q: queue.Queue):
    try:
        return q.get(timeout=0.1)
    except queue.Empty:
        return None


def _stt_path(name: str) -> Path:
    """Where pywhispercpp caches its ggml models, for the hardware report."""
    return (Path.home() / "Library/Application Support/pywhispercpp/models"
            / f"ggml-{name}.bin")

def _session_log():
    return session_log(Path(__file__).stem)


def main() -> int:
    global LLM_MODEL_PATH
    llm_choice = parse_llm(__doc__.splitlines()[0] if __doc__ else "")
    LLM_MODEL_PATH = llm_choice.path

    # Same hardware report the benchmark prints: confirms the app is alive and
    # tells you what it is actually running before any model loads.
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

    # One Turbo context serves live preview and the committed endpoint. The
    # endpoint transcript is authoritative; main() never decodes it again.
    shared_stt_lock = threading.Lock()

    llm = load_llm()
    tts = load_tts()
    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    phrase_queue: queue.Queue[
        tuple[np.ndarray, str, float, float]
    ] = queue.Queue()
    stop_event = threading.Event()

    ui = VoiceUI("Jaeger Voice · QUASI FULL-DUPLEX [Q] · AEC + BARGE-IN",
                 ["Wake phrase", "Mode", "Model", "Barge-in", "Gate"],
                 ["Speech detected", "End-of-turn", "Reply ready", "First audio"],
                 footer="talk over it any time   ·   Ctrl-C to quit")
    log_path, log_event = _session_log()
    ui.status("Wake phrase", "hey jaeger", "cyan")
    ui.status("Mode", "WAKE — say the wake phrase", "yellow")
    ui.status("Model", f"{STT_ACCURATE} + {llm_choice.label} + kokoro (AEC)", "green")
    ui.status("Barge-in", "armed", "green")
    ui.status("Gate", "Silero 0.300/0.125", "green")

    state = "WAKE"           # "WAKE" or "FOLLOWUP"
    exchange_turns = 0       # depth of the current exchange
    followup_deadline = 0.0

    with ui.live(), AudioIO() as audio_io:
        worker = VadWorker(audio_io, fast_stt, phrase_queue, stop_event)
        worker.stt_lock = shared_stt_lock
        worker.on_environment = lambda t: (
            ui.said("Environment", t),
            log_event("environment", t))
        worker.on_untranscribed = lambda secs, reason: (
            ui.note(f"STT returned no text for {secs:.2f}s ({reason})"),
            log_event("stt_empty", seconds=round(secs, 2), reason=reason))
        worker.preview = PreviewTranscriber(
            fast_stt, on_update=live_updater(ui))
        worker.preview.model_lock = worker.stt_lock
        worker.preview.start()
        worker.start()
        try:
            while True:
                # Eligibility is fixed when the acoustic turn starts. Speech
                # never renews this deadline, so room audio cannot hold the
                # conversation open indefinitely.
                if (
                    state == "FOLLOWUP"
                    and time.time() > followup_deadline
                    and not (
                        worker.in_speech
                        and turn_started_in_followup(
                            worker.turn_started_at, followup_deadline)
                    )
                ):
                    ui.status("Mode", "WAKE — say the wake phrase", "yellow"); ui.phase("waiting for wake phrase")
                    state = "WAKE"

                try:
                    (audio, fast_text, level,
                     turn_started_at) = phrase_queue.get(timeout=0.3)
                except queue.Empty:
                    ui.status("Gate", "Silero 0.300/0.125", "green")
                    ui.tick()
                    continue
                ui.reset_latency()
                ui.latency("Speech detected", 0)
                ui.latency("End-of-turn", 0)

                phrase_is_followup = turn_started_in_followup(
                    turn_started_at, followup_deadline)
                if phrase_is_followup:
                    state = "FOLLOWUP"
                elif state == "FOLLOWUP":
                    state = "WAKE"
                    exchange_turns = 0

                heard_wake = None
                command = ""
                committed_text = ""
                if state == "WAKE":
                    wake_hit = _match_wake(fast_text)
                    if wake_hit is not None:
                        heard_wake, command = wake_hit
                        exchange_turns = 0
                        ui.wake(heard_wake)
                        ui.phase("wake heard — listening for your command")
                    else:
                        stub = fast_text if len(fast_text) <= 90 else \
                            fast_text[:90] + "…"
                        ui.said("Ignored (no wake)", stub)
                        ui.provisional("")
                        ui.phase("heard, not addressed to me — say the wake phrase")
                        log_event("noise", fast_text)
                        continue
                    committed_text = committed_user_text(fast_text, command)
                    if not command:
                        # Wake word with nothing after it: chime and open the
                        # window so the command arrives as the next phrase.
                        ui.said("User", fast_text, highlight=heard_wake)
                        log_event("wake", fast_text, phrase=heard_wake)
                        audio_io.clear_barge()
                        audio_io.play_chunk(BEEP)
                        state = "FOLLOWUP"
                        followup_deadline = time.time() + followup_window(turns=0)
                        ui.status("Mode", "LISTENING", "green"); ui.phase("listening")
                        continue
                else:
                    command = fast_text
                    committed_text = command
                if getattr(worker, "truncated", False):
                    worker.truncated = False
                    ui.note(f"{HARD_MAX_SPEECH_MS/1000:.0f}s with no pause — "
                            f"turn SPLIT here and processing continues; "
                            f"nothing was dropped (the seam may fall mid-word)")

                if not command:
                    continue
                ui.said("User", committed_text, highlight=heard_wake)
                log_event("context", **context_log_fields(
                    committed_text, command, wake=heard_wake or "",
                    followup=state == "FOLLOWUP"))
                closing = closes_conversation(command)
                if closing:
                    state = "WAKE"
                    exchange_turns = 0
                    followup_deadline = 0.0
                    history = [{"role": "system", "content": SYSTEM_PROMPT}]
                    log_event("conversation_closed", command)

                if closing:
                    ui.phase("closing conversation…")
                    reply = "Goodbye."
                    reply_ready_ms = 0.0
                else:
                    ui.phase("thinking…")
                    t0 = time.perf_counter()
                    reply = think(llm, history, command)
                    history = trim_history(history)
                    reply_ready_ms = (time.perf_counter()-t0)*1000
                ui.said("Assistant", reply)
                ui.latency("Reply ready", reply_ready_ms)
                ui.phase("speaking…")

                spoke_t = time.perf_counter()
                completed = speak(tts, audio_io, reply)
                ui.latency("First audio", (time.perf_counter() - spoke_t) * 1000)
                if not completed:
                    ui.note("barge-in — reply cut short"); ui.phase("listening")

                if closing:
                    audio_io.drain_mic()
                    with phrase_queue.mutex:
                        phrase_queue.queue.clear()
                    ui.status("Mode", "WAKE — say the wake phrase", "yellow")
                    ui.phase("conversation closed — waiting for wake phrase")
                else:
                    # Window starts when speech ends, but its cutoff is fixed.
                    state = "FOLLOWUP"
                    exchange_turns += 1
                    followup_deadline = time.time() + followup_window(
                            turns=exchange_turns,
                            agent_asked=agent_asked_question(reply))

        except KeyboardInterrupt:
            pass
            return 0
        finally:
            stop_event.set()
            worker.join(timeout=2)
            if worker.preview is not None:
                worker.preview.stop()
                worker.preview.join(timeout=2)


if __name__ == "__main__":
    raise SystemExit(main())
