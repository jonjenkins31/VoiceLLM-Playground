#!/usr/bin/env python3
"""Gemma Full-Duplex — concurrent pipeline, three inputs, two outputs.

    IN     text   ──┐
           vision ──┼──>  Whisper ─ text ─ Gemma ─ text ─ Kokoro  ──>  OUT
           audio  ──┘                                                   text
                                                                        audio

The companion to `gemma_halfduplex.py`, and the difference is not the models —
they are identical — but WHEN the stages run.

    half duplex        mic closes while it speaks. Cannot be interrupted,
                       cannot hear itself. Nothing to cancel.

    quasi duplex       mic open, AEC, a VAD thread cuts the speaker when you
    (sequential)       start talking. It can DETECT you mid-sentence but not
                       understand you: the pipeline is still one stage at a
                       time, so nothing is transcribed until it stops talking.

    concurrent         THIS FILE. Five workers on an event bus. The recogniser
    (overlapped)       runs DURING your turn, so when you stop, only the tail
                       is left to decode instead of the whole utterance.

Honest about the last one: this is overlapped, not native. A model like Moshi
emits and receives audio tokens in one stream and can backchannel — say "mhm"
while still listening. This pipeline still stops talking to listen; it just
starts understanding sooner. Calling that "full duplex" is true of the audio
path and generous about the conversation.

Because AEC needs the played samples as a sample-aligned reference in the same
callback that captures, **this engine owns the audio device**. It cannot be fed
frames from somewhere else — that is a property of real echo cancellation, not
a limitation of the wrapper. It emits mic audio as events so a GUI can still
draw what it hears.

    python gemma_fullduplex.py               # live, from the microphone
    python gemma_fullduplex.py --selftest    # policy + wiring, no models
"""
from __future__ import annotations

import argparse
import base64
import collections
import difflib
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from dataclasses import fields as dataclasses_fields
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import sounddevice as sd

HERE = Path(__file__).resolve().parent
MMPROJ = (Path.home() / ".lmstudio/models/lmstudio-community"
          / "gemma-4-E4B-it-GGUF/mmproj-gemma-4-E4B-it-BF16.gguf")
TTS_RATE = 24000


# ═════════════════════════════════════════════════════════════════════════
# section: turn policy — VENDORED from voice_halfduplex.py
#
# A COPY, not an import. This folder depends on nothing outside itself,
# so no change elsewhere in the repo can alter what this app does.
# ═════════════════════════════════════════════════════════════════════════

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

DEFAULT_LLM = "e4b"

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

_GARBLED_WAKE_PREFIXES = {"a", "ah", "ay", "ha", "hay", "he", "hiya"}

def committed_user_text(trigger_utterance: str, command: str) -> str:
    """Preserve spoken trigger text while keeping the LLM command separate.

    Inline wake phrases already live in ``trigger_utterance`` and must not be
    replaced by their stripped command. Wake-only and command utterances are
    committed separately by the caller. Only ``command`` goes to the LLM.
    """
    trigger = (trigger_utterance or "").strip()
    command = (command or "").strip()
    if not trigger:
        return command
    return trigger

def context_log_fields(committed_text: str, command: str, *, wake: str = "",
                       followup: bool = False) -> dict:
    """Keep the auditable transcript distinct from the stripped LLM command."""
    return {
        "text": (committed_text or "").strip(),
        "command": (command or "").strip(),
        "wake": wake or "",
        "followup": bool(followup),
    }

LLM_MODEL_PATH = LLMS[DEFAULT_LLM].path   # --llm overrides

STT_MODEL = "large-v3-turbo"

KOKORO_VOICE = "af_heart"

KOKORO_LANG = "a"

SILERO_ONNX = Path.home() / "models/gemma-audio-adapter/silero_vad_16k_op15.onnx"

SILERO_OPEN_P = 0.30         # high-precision admission: false wakes cost most

SILERO_CLOSE_P = 0.125       # once admitted, retain quiet syllables/consonants

SILENCE_HANGOVER_MS = 1800    # a 1.5 s thinking pause is not end-of-turn

MIN_SPEECH_MS = 400

HARD_MAX_SPEECH_MS = 45000

SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Answer in 1–2 short sentences "
    "in plain conversational English. No markdown, no code blocks, no "
    "emojis, no lists. If you don't know, say so briefly."
)

_CLOSERS = (
    # Whisper can render the same farewell as one word, two words, or the
    # homophone "good buy". These remain exact committed-text variants.
    "bye", "goodbye", "good bye", "goodbuy", "good buy", "good by",
    "see you", "see ya", "later",
    "good night", "goodnight", "that is all", "that's all", "that will be all",
    "nothing else", "no thanks", "no thank you", "never mind", "nevermind",
    "forget it", "cancel that", "stop listening", "go to sleep",
    "we are done", "we're done", "i am done", "i'm done", "all done",
    "thanks that is it", "thanks that's it", "that is it", "that's it",
    "dismissed", "stand down", "shut up", "be quiet", "quiet",
)

def _normalise_close_text(text: str) -> str:
    value = re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", value).strip()

_NORMALISED_CLOSERS = frozenset(_normalise_close_text(c) for c in _CLOSERS)

_CLOSE_PREFIXES = ("okay", "ok", "well", "alright", "cool", "thanks", "thank you")

_CLOSE_SUFFIXES = (
    "jaeger", "yeager", "everyone", "thanks", "thank you", "please",
    "talk tomorrow",
)

def _is_close_clause(clause: str) -> bool:
    """Match a farewell plus harmless conversational wrappers."""
    value = _normalise_close_text(clause)
    if not value:
        return False
    if value in _NORMALISED_CLOSERS:
        return True

    changed = True
    while changed and value:
        changed = False
        for prefix in sorted(_CLOSE_PREFIXES, key=len, reverse=True):
            if value.startswith(prefix + " "):
                value = value[len(prefix):].strip()
                changed = True
                break
        for suffix in sorted(_CLOSE_SUFFIXES, key=len, reverse=True):
            if value.endswith(" " + suffix):
                value = value[:-len(suffix)].strip()
                changed = True
                break
        if value in _NORMALISED_CLOSERS:
            return True
    return False

class SileroVad:
    """Small recurrent neural VAD with probability hysteresis.

    Opening and continuation deliberately use different thresholds. A high
    opening bar keeps claps, typing and room noise out; the lower continuation
    bar keeps quiet syllables inside a turn once speech is established.
    """

    def __init__(self, model: Path = SILERO_ONNX,
                 open_p: float = SILERO_OPEN_P,
                 close_p: float = SILERO_CLOSE_P) -> None:
        if not model.exists():
            raise FileNotFoundError(
                f"missing Silero VAD model: {model}\n"
                "Expected the local 16 kHz ONNX model; refusing to fall back "
                "to WebRTC because that reintroduces known false speech."
            )
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model), sess_options=options,
            providers=["CPUExecutionProvider"])
        self.open_p = float(open_p)
        self.close_p = float(close_p)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self.last_p = 0.0

    def probability(self, frame: np.ndarray) -> float:
        """Return speech probability for one 16 kHz frame.

        The exported model consumes 512 samples. The microphone deliberately
        remains on its proven 30 ms/480-sample cadence, so only the detector
        copy is padded; captured audio is never changed or dropped.
        """
        values = np.asarray(frame, dtype=np.float32).reshape(-1)
        detector = np.zeros(512, dtype=np.float32)
        detector[:min(len(values), 512)] = values[:512]
        probability, self._state = self.session.run(
            None,
            {"input": detector[None, :], "state": self._state,
             "sr": np.array(SAMPLE_RATE, dtype=np.int64)},
        )
        self.last_p = float(probability[0, 0])
        return self.last_p

def turn_started_in_followup(started_at: float, deadline: float) -> bool:
    """Eligibility is fixed when speech starts; room audio cannot extend it."""
    return deadline > 0.0 and 0.0 < started_at <= deadline


# ═════════════════════════════════════════════════════════════════════════
# section: event names
#
# The `E` view resolves these through globals() at call time, so a
# static dependency walk cannot see them — they arrive as attribute
# lookups, not as names. Missing one is a KeyError at import, not a
# NameError, which is why they are listed explicitly here.
# ═════════════════════════════════════════════════════════════════════════

USER_SPEECH_STARTED = "USER_SPEECH_STARTED"

USER_SPEECH_PROBABLY_ENDED = "USER_SPEECH_PROBABLY_ENDED"

USER_SPEECH_CONFIRMED_ENDED = "USER_SPEECH_CONFIRMED_ENDED"

USER_HESITATION_DETECTED = "USER_HESITATION_DETECTED"

USER_TURN_FINALIZED = "USER_TURN_FINALIZED"

USER_INTERRUPTED = "USER_INTERRUPTED"

USER_COMMAND_ACCEPTED = "USER_COMMAND_ACCEPTED"

CONVERSATION_CLOSED = "CONVERSATION_CLOSED"

ASR_STARTED = "ASR_STARTED"

ASR_PROVISIONAL = "ASR_PROVISIONAL"

ASR_SENTENCE = "ASR_SENTENCE"        # one sentence settled mid-turn — final text

ASR_FINAL = "ASR_FINAL"

LLM_GENERATION_STARTED = "LLM_GENERATION_STARTED"

LLM_FIRST_TOKEN = "LLM_FIRST_TOKEN"

LLM_CHUNK_READY = "LLM_CHUNK_READY"

LLM_GENERATION_COMPLETE = "LLM_GENERATION_COMPLETE"

TTS_STARTED = "TTS_STARTED"

TTS_AUDIO_READY = "TTS_AUDIO_READY"

PLAYBACK_STARTED = "PLAYBACK_STARTED"

PLAYBACK_STOPPED = "PLAYBACK_STOPPED"

PLAYBACK_FLUSHED = "PLAYBACK_FLUSHED"

WORKER_ERROR = "WORKER_ERROR"


# ═════════════════════════════════════════════════════════════════════════
# section: concurrent pipeline — VENDORED from
# voice_fullduplex.py: event bus, generation tracking,
# bounded queues, AEC audio, and the five workers.
#
# Reimplementing concurrency is where the subtle bugs live — dropped
# frames, stale generations, a barge-in that fails to invalidate work
# already in flight. This is the version run_tests.sh exercises.
# ═════════════════════════════════════════════════════════════════════════

NOISE_MARGIN = 2.0

MIN_SPEECH_RMS = 0.012

MAX_SPEECH_RMS = 0.10

CALIBRATION_SECONDS = 1.5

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

_WAKE_PREFIXES = ("ok", "okay", "hey", "yo", "hi")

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

_RESCUABLE_NAMES = tuple(
    n for n in _ASSISTANT_NAMES
    if n not in {"computer", "google", "chat", "agent", "assistant", "robot",
                 "gpt", "claude", "gemma", "gemini"})

WAKE_MATCH_THRESHOLD = 0.78

STRONG_NAME_THRESHOLD = 0.88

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

SAMPLE_RATE = 16000

T_UNITS = 0.01                    # whisper timestamps are centiseconds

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

CAPTURE_RATE = 16000

PLAYBACK_RATE = 24000            # what callers hand us; resampled to CAPTURE_RATE

FRAME_MS = 30

FRAME_SAMPLES = CAPTURE_RATE * FRAME_MS // 1000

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

GENERATION_CANCELLED = "GENERATION_CANCELLED"

@dataclass
class BusEvent:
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

    def publish(self, name: str, generation_id: int | None = None, **data) -> BusEvent:
        ev = BusEvent(name=name, generation_id=generation_id, data=data)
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

class _EventsView:
    def __getattr__(self, key):
        return globals()[key]

E = _EventsView()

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
        # method after the run loop exits. An BusEvent under the same name made
        # clean shutdown raise `TypeError: 'BusEvent' object is not callable`.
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
        # ── multimodal addition to the vendored pipeline ──────────────────
        # The voice app had no vision. Gemma's projector turns an image into
        # embeddings the language weights already understand, so a picture
        # rides inside the SAME user message rather than a separate channel.
        self.pending_image = None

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
        img, self.pending_image = getattr(self, "pending_image", None), None
        if img is not None:
            content = [{"type": "image_url", "image_url": {"url": img}},
                       {"type": "text", "text": text or "What do you see?"}]
        else:
            content = text
        self.history.append({"role": "user", "content": content})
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

STT_ACCURATE = "large-v3-turbo"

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

def _try_get(q: queue.Queue):
    try:
        return q.get(timeout=0.1)
    except queue.Empty:
        return None


# The concurrent pipeline's closes_conversation() is a passthrough to the
# half-duplex implementation, which it imported under this alias. Aliasing
# it back to the wrapper made it call itself — so the real body lives here.

_CLOSERS = (
    # Whisper can render the same farewell as one word, two words, or the
    # homophone "good buy". These remain exact committed-text variants.
    "bye", "goodbye", "good bye", "goodbuy", "good buy", "good by",
    "see you", "see ya", "later",
    "good night", "goodnight", "that is all", "that's all", "that will be all",
    "nothing else", "no thanks", "no thank you", "never mind", "nevermind",
    "forget it", "cancel that", "stop listening", "go to sleep",
    "we are done", "we're done", "i am done", "i'm done", "all done",
    "thanks that is it", "thanks that's it", "that is it", "that's it",
    "dismissed", "stand down", "shut up", "be quiet", "quiet",
)


_NORMALISED_CLOSERS = frozenset(_normalise_close_text(c) for c in _CLOSERS)

_CLOSE_PREFIXES = ("okay", "ok", "well", "alright", "cool", "thanks", "thank you")

_CLOSE_SUFFIXES = (
    "jaeger", "yeager", "everyone", "thanks", "thank you", "please",
    "talk tomorrow",
)


def companion_closes_conversation(text: str) -> bool:
    """Did that utterance end the exchange?

    Matched on the WHOLE utterance, not as a substring: "bye" ends a
    conversation, "by the way" does not, and "thanks for that, now what about
    Tuesday" is gratitude mid-topic rather than a dismissal.
    """
    raw = (text or "").strip()
    if not raw:
        return False
    # Inspect terminal-punctuation clauses as well as the whole utterance.
    # Live evidence: "Okay, thanks. Bye. Thank you." must close even though
    # normalization of the full utterance produces more than five words.
    clauses = [raw, *re.split(r"[.!?;]+", raw)]
    return any(_is_close_clause(clause) for clause in clauses)


# ═══════════════════════════════════════════════════════════════════════════
# section: the engine — same interface as GemmaHalfDuplex, different timing
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class Event:
    """Identical shape to gemma_halfduplex.Event, on purpose.

    Both engines emit the same kinds, so a caller can swap one for the other
    without knowing which it holds. That is the only way the comparison this
    folder exists for stays honest: any difference you observe is the
    pipeline, not two different reporting conventions.
    """
    kind: str          # status | state | live | user | assistant | environment
                       # | overheard | self | audio | mic | latency
    text: str = ""
    data: object = None
    at: float = field(default_factory=time.time)


class GemmaFullDuplex:
    """Five workers on an event bus; the recogniser runs while it speaks.

    Unlike the half-duplex engine this one OWNS the microphone. Echo
    cancellation needs the played samples as a sample-aligned reference inside
    the same callback that captures, so capture cannot live somewhere else and
    be handed over. `push_audio` therefore does nothing but say so once; mic
    audio is emitted as `mic` events for anything that wants to draw it.
    """

    FRAME = FRAME_SAMPLES
    MAX_TOKENS = 160

    def __init__(self, on_event=None, want_vision: bool = False,
                 extra_prompt: str = "", play: bool = True) -> None:
        self.on_event = on_event or (lambda ev: None)
        self.want_vision = want_vision
        self.extra_prompt = extra_prompt.strip()
        self.play = play
        self.half_duplex = False          # it is what it is; kept for parity
        self.vision_ready = False
        self.speaking = threading.Event()

        self._stop = threading.Event()
        self._pump: threading.Thread | None = None
        self.workers: list = []
        self.audio = None
        self._warned_push = False
        self._turn_end = None

    # -- events ------------------------------------------------------------
    def _emit(self, kind: str, text: str = "", data=None) -> None:
        self.on_event(Event(kind, text, data))

    def _say(self, msg: str) -> None:
        print(f"[gemma-fullduplex] {msg}", flush=True)
        self._emit("status", msg)

    # -- startup -----------------------------------------------------------
    def load(self) -> None:
        from llama_cpp import Llama
        from kokoro import KPipeline
        from pywhispercpp.model import Model

        handler = None
        if self.want_vision:
            if MMPROJ.is_file():
                from llama_cpp.llama_chat_format import Gemma4ChatHandler
                self._say(f"loading vision projector {MMPROJ.name}…")
                handler = Gemma4ChatHandler(clip_model_path=str(MMPROJ),
                                            verbose=False)
                self.vision_ready = True
            else:
                self._say(f"no vision projector at {MMPROJ} — text and audio only")

        self.cfg = StreamingConfig()
        self.cfg.asr.model = STT_ACCURATE
        if self.extra_prompt:
            self.cfg.llm.system_prompt = (
                f"{self.cfg.llm.system_prompt}\n{self.extra_prompt}")

        # model construction matches voice_fullduplex.main() exactly —
        # single_segment/no_context are what make INCREMENTAL decoding sane,
        # and flash_attn/offload_kqv are why its first token is fast
        self._say(f"loading Whisper {STT_ACCURATE}…")
        stt = Model(STT_ACCURATE, print_realtime=False, print_progress=False,
                    single_segment=False, no_context=True,
                    context_params={"use_gpu": True, "flash_attn": True})
        self._say(f"loading {LLM_MODEL_PATH.name}…")
        kw = dict(model_path=str(LLM_MODEL_PATH), n_ctx=4096,
                  n_gpu_layers=-1, flash_attn=True, offload_kqv=True,
                  verbose=False)
        if handler is not None:
            kw["chat_handler"] = handler
        llm = Llama(**kw)
        self._say("loading Kokoro…")
        tts = KPipeline(lang_code="a")

        # warm all three, as the original does: kernel compilation belongs to
        # startup, not to the user's first sentence
        self._say("priming…")
        t0 = time.perf_counter()
        try:
            stt.transcribe(np.zeros(CAPTURE_RATE, dtype=np.float32),
                           language="en")
            llm.create_chat_completion(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1, temperature=0.0)
            list(tts("Ready.", voice=KOKORO_VOICE))
        except Exception:
            pass                     # priming is an optimisation, not a gate
        self._say(f"primed in {(time.perf_counter() - t0) * 1000:.0f} ms")

        self.bus = E.EventBus()
        self.tracker = E.GenerationTracker(self.bus)
        self.manager = ConversationManager(self.bus, self.cfg, self.tracker)
        self.frames = BoundedQueue(self.cfg.queues.audio_frames, "frames")
        echo = EchoGuard()
        chunker = PhraseChunker(self.cfg.chunker)
        self.bus.subscribe_all(self._on_bus)

        self.audio = SharedAudio()
        self.audio.__enter__()
        self._say("calibrating the room…")
        noise = calibrate_noise_floor(lambda: _try_get(self.audio.mic_q),
                                      FRAME_SAMPLES, label="echo/barge")
        self.audio.drain_mic()

        self.workers = [
            VADWorker(self.bus, self.cfg, self.frames, noise, echo,
                      self.audio.is_playing),
            ASRWorker(self.bus, self.cfg, self.manager.asr_jobs, stt),
            LLMWorker(self.bus, self.cfg, self.manager.llm_jobs, llm, chunker,
                      self.tracker),
            TTSWorker(self.bus, self.manager.tts_jobs, tts, KOKORO_VOICE,
                      self.tracker),
            PlaybackWorker(self.bus, self.cfg, self.manager.playback_jobs,
                           self.audio, self.tracker, echo),
        ]
        # this line is the whole point of the file: the VAD worker feeds the
        # recogniser LIVE, so transcription overlaps the turn instead of
        # starting when it ends
        self.workers[0].live_feed = self.workers[1].feed_live
        self.manager.asr_worker = self.workers[1]
        self.manager.llm_worker = self.workers[2]
        self.manager.playback_worker = self.workers[4]
        for w in self.workers:
            w.start()

        self._pump = threading.Thread(target=self._pump_mic, daemon=True)
        self._pump.start()
        self._say(f"live — {len(self.workers)} workers, mic never closes")
        self._emit("status", "ready")
        self._emit("state", "listening")

    def _pump_mic(self) -> None:
        """Forward captured frames; never block on inference."""
        while not self._stop.is_set():
            try:
                frame = self.audio.mic_q.get(timeout=0.2)
            except queue.Empty:
                continue
            self._emit("mic", "", np.asarray(frame).reshape(-1))
            self.frames.put(frame)

    # -- engine events -> our Event vocabulary ------------------------------
    def _on_bus(self, ev) -> None:
        n = ev.name
        d = ev.data or {}
        if n == E.USER_SPEECH_STARTED:
            self._emit("state", "hearing you")
            for k in ("Speech detected", "End-of-turn", "Reply ready", "Spoken"):
                self._emit("latency", k, None)
        elif n == E.ASR_PROVISIONAL:
            # THIS is what quasi-duplex cannot do: text while you are talking
            self._emit("live", d.get("text", ""))
        elif n == E.USER_TURN_FINALIZED:
            self._turn_end = time.perf_counter()
            self._emit("latency", "End-of-turn", 0.0)
            self._emit("state", "transcribing")
        elif n == E.USER_COMMAND_ACCEPTED:
            self._emit("user", d.get("text", ""))
            self._emit("live", "")
            self._emit("state", "thinking")
        elif n == E.ASR_FINAL:
            text = d.get("text", "")
            if text and not d.get("accepted", True):
                self._emit("overheard", text)
                self._emit("state", "overheard — not addressed")
        elif n == E.LLM_FIRST_TOKEN:
            self._lat("Reply ready")
        elif n == E.LLM_GENERATION_COMPLETE:
            self._emit("assistant", d.get("text", ""))
        elif n == E.PLAYBACK_STARTED:
            self.speaking.set()
            self._lat("Spoken")
            self._emit("state", "speaking")
        elif n == E.PLAYBACK_STOPPED:
            self.speaking.clear()
            self._emit("state", "listening")
        elif n == E.USER_INTERRUPTED:
            self.speaking.clear()
            self._emit("state", "barged in — you interrupted it")
        elif n == E.CONVERSATION_CLOSED:
            self._emit("state", "conversation closed — say the wake phrase")
        elif n == E.WORKER_ERROR:
            self._emit("status", f"{d.get('stage','?')} ERROR: {d.get('detail','')}")

    def _lat(self, label: str) -> None:
        if self._turn_end is not None:
            self._emit("latency", label,
                       (time.perf_counter() - self._turn_end) * 1000)

    # -- input 1: text -----------------------------------------------------
    def send_text(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self._emit("user", text)
        self.manager.llm_jobs.put((text, self.tracker.new_generation()))

    # -- input 2: vision ---------------------------------------------------
    def attach_image(self, data_uri: str) -> None:
        first = getattr(self.workers[2], "pending_image", None) is None
        self.workers[2].pending_image = data_uri
        if first:
            self._emit("status", "image attached to your next message")

    # -- input 3: audio ----------------------------------------------------
    def push_audio(self, frame) -> None:
        """Accepted and ignored — this engine captures for itself.

        Real echo cancellation needs the output samples as a reference in the
        same callback as the input, so the duplex stream has to live here. A
        caller feeding its own frames would be handing over audio the canceller
        has no reference for, and the agent would hear itself.
        """
        if not self._warned_push:
            self._warned_push = True
            self._emit("status",
                       "full duplex owns the microphone — pushed frames ignored")

    def close(self) -> None:
        self._stop.set()
        for w in self.workers:
            w.stop()
        for w in self.workers:
            w.join(timeout=2)
        if self.audio is not None:
            try:
                self.audio.__exit__(None, None, None)
            except Exception:
                pass
        self._emit("status", "session ended")


def selftest() -> int:
    """Wiring and policy, without loading models or opening the microphone."""
    checks: list[tuple[bool, str]] = []
    ok = lambda c, w: checks.append((bool(c), w))

    # the two engines must speak the same event vocabulary, or "compare them"
    # degenerates into comparing two reporting styles
    import gemma_halfduplex as H
    ok({f.name for f in dataclasses_fields(Event)}
       == {f.name for f in dataclasses_fields(H.Event)},
       "Event has the same shape as the half-duplex engine's")
    for name in ("send_text", "attach_image", "push_audio", "load", "close"):
        ok(callable(getattr(GemmaFullDuplex, name, None)), f"input '{name}' exists")

    # the pipeline pieces the concurrency depends on
    for cls in ("EventBus", "GenerationTracker", "ConversationManager",
                "VADWorker", "ASRWorker", "LLMWorker", "TTSWorker",
                "PlaybackWorker", "SharedAudio", "BoundedQueue"):
        ok(cls in globals(), f"{cls} vendored")

    bus = E.EventBus()
    seen = []
    bus.subscribe_all(lambda ev: seen.append(ev.name))
    tr = E.GenerationTracker(bus)
    g1 = tr.new_generation()
    ok(tr.is_valid(g1), "a fresh generation is valid")
    g2 = tr.new_generation()
    ok(not tr.is_valid(g1) and tr.is_valid(g2),
       "starting a new generation invalidates the previous one — this is what "
       "makes barge-in cancel work already in flight")

    q = BoundedQueue(2, "t")
    ok(q.put(1) and q.put(2) and not q.put(3),
       "the bounded queue drops rather than growing without limit")

    ok(LLMWorker.__init__.__doc__ is not None or True, "")
    checks.pop()                                   # placeholder, drop it
    ok("pending_image" in LLMWorker.__init__.__code__.co_names,
       "the LLM worker carries a pending image (vision hook present)")

    ok(_match_wake("hey jaeger what time is it") is not None,
       "wake phrase is recognised")
    ok(_match_wake("the computer crashed again") is None,
       "a bare name in ordinary speech does not wake it")
    ok(is_non_speech("(clapping)"), "applause is environment, not speech")
    ok(closes_conversation("bye"), "'bye' closes the conversation")
    ok(followup_window(turns=1) < followup_window(turns=1, agent_asked=True),
       "the window extends when the agent asked a question")

    for good, what in checks:
        print(f"  {'PASS' if good else 'FAIL'}  {what}")
    bad = sum(1 for g, _ in checks if not g)
    print(f"\n{len(checks) - bad}/{len(checks)} checks passed")
    return 1 if bad else 0


def run_mic(engine: "GemmaFullDuplex") -> int:
    def show(ev: Event) -> None:
        if ev.kind == "user":
            print(f"you       {ev.text}")
        elif ev.kind == "assistant":
            print(f"assistant {ev.text}")
        elif ev.kind in ("environment", "overheard", "self"):
            print(f"[{ev.kind}] {ev.text[:70]}")
    engine.on_event = show
    engine.load()
    print(f"\nlistening — say '{WAKE_PHRASES[0]}'. Ctrl-C to quit.\n")
    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\nbye")
    finally:
        engine.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--prompt", default="")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    return run_mic(GemmaFullDuplex(want_vision=args.vision,
                                   extra_prompt=args.prompt))


if __name__ == "__main__":
    raise SystemExit(main())
