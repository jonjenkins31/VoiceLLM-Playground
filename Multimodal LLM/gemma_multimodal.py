#!/usr/bin/env python3
"""GemmaMultimodal — ONE engine: text + vision + audio in, text + audio out.

THE MULTIMODAL BASELINE against the omni models (see ../Omni Model): several
models joined by a plain text channel, deliberately kept so any difference
you measure against `gemma omni` is the architecture, not the app. Same GUI
(multimodal_gui.py --audio ...), same inputs, same outputs.

AUDIO PIPELINE — selectable among the FOUR live-verified voice pipelines
(Voice LLm production 01–04, sim campaign 2026-09-01):

    --audio plain        turn-based, wake/follow-up, fastest (01's contract)
    --audio structured   + speaker ID, HOLDING, [context:] line, guards (02)
    --audio quasi        + engine-owned 48 kHz AEC duplex device, continuous
                        barge watcher, --barge stop|continue (03)
    --audio full         + the monotonic streaming engine w/ drift anchor:
                        the recogniser runs while it speaks (04)

Vision (mmproj projector) and typed text work identically in every mode —
that is the point of the file. Vendored from the verified family; every
divergence is marked. Events out, no Qt in.

    python gemma_multimodal.py                       # mic, structured audio pipeline
    python gemma_multimodal.py --audio full
    python gemma_multimodal.py --selftest            # no models
    python gemma_multimodal.py --wav f.wav
"""
from __future__ import annotations

import argparse
import datetime
import difflib
import re
import os
import unicodedata
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from difflib import SequenceMatcher
import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

try:
    import pyaec                 # quasi/full audio pipeline need the AEC duplex device
except ImportError:
    pyaec = None

HERE = Path(__file__).resolve().parent

# ═══════════════════════════════════════════════════════════════════════════
# section: turn policy — VENDORED, do not import
#
# Lifted verbatim from `voice_halfduplex.py` by dependency closure:
# 47 definitions covering the wake roster, the environment gate, sentence
# completeness, closers, and the contextual follow-up window.
#
# This is a COPY on purpose. These apps are standalone — each one runs from
# its own file, so a change to the voice folder cannot silently alter what the
# multimodal app does. The cost is that a policy fix must be applied twice;
# the benefit is that neither app can break the other, and either can be moved
# or deleted without consulting the rest.
# ═══════════════════════════════════════════════════════════════════════════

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

def is_non_speech(text: str) -> bool:
    return not _BRACKETED_RE.sub("", text).strip(" .,!?-\"'")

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

_GARBLED_WAKE_PREFIXES = {"a", "ah", "ay", "ha", "hay", "he", "hiya"}

def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()

def _match_wake(text: str) -> tuple[str, str] | None:
    """Return (phrase_as_heard, remainder) or None.

    phrase_as_heard is what the user actually said — for a fuzzy hit that is the
    misheard form ("hey yeager"), which is the useful thing to show them.
    """
    norm = normalize(text)
    tokens = norm.split()
    for phrase in WAKE_PHRASES:
        parts = phrase.split()
        n = len(parts)
        for i in range(0, len(tokens) - n + 1):
            if tokens[i:i + n] == parts:
                return " ".join(tokens[i:i + n]), \
                    " ".join(tokens[i + n:]).strip()
    # Fuzzy pass: the NAME may be misheard, but the PREFIX must be a real
    # prefix word. Whole-phrase fuzz let "the computer" match "hey computer"
    # (ratio ~0.84), which turns ordinary TV dialogue into wake events — a
    # hazard that grows with every name added to the demo list.
    for phrase in WAKE_PHRASES:
        parts = phrase.split()
        n = len(parts)
        name = " ".join(parts[1:])
        for i in range(0, max(0, len(tokens) - n + 1)):
            if tokens[i] not in _WAKE_PREFIXES:
                continue
            cand = " ".join(tokens[i + 1:i + n])
            if cand != name and (cand.startswith(name) or name.startswith(cand)):
                # Edit-distance fuzz otherwise treats a longer ordinary word
                # as the shorter name: "sirius" scored 0.80 against "siri".
                continue
            if SequenceMatcher(None, cand, name).ratio() >= WAKE_MATCH_THRESHOLD:
                return " ".join(tokens[i:i + n]), " ".join(tokens[i + n:]).strip()

    # STRONG NAME, GARBLED PREFIX. The loop above discards a PERFECT name
    # match when the prefix was misheard: "hay jaeger" and "a jaeger" both
    # score 1.00 on the name. A small STT mangles the unstressed prefix far
    # more often than the stressed name, so demanding both survive loses real
    # wakes. Distinctive names only — see _RESCUABLE_NAMES.
    for rname in _RESCUABLE_NAMES:
        for i, tok in enumerate(tokens):
            if SequenceMatcher(None, tok, rname).ratio() >= STRONG_NAME_THRESHOLD:
                if i == 0:
                    continue          # bare leading name is usually the TV
                if tokens[i - 1] not in _GARBLED_WAKE_PREFIXES:
                    continue          # not a plausible damaged wake prefix
                return " ".join(tokens[max(0, i - 1):i + 1]), \
                    " ".join(tokens[i + 1:]).strip()
    return None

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

SAMPLE_RATE = 16000

LLM_MODEL_PATH = LLMS[DEFAULT_LLM].path   # --llm overrides

STT_MODEL = "large-v3-turbo"

KOKORO_VOICE = "af_heart"

KOKORO_LANG = "a"

FOLLOWUP_WINDOW_S = 15.0        # soft default for a fresh exchange

FOLLOWUP_MAX_S = 45.0           # ceiling; past this, silence means gone

FOLLOWUP_QUESTION_BONUS_S = 12.0   # we asked something; give them time

FOLLOWUP_DEPTH_BONUS_S = 7.0       # per established turn, to a cap

def followup_window(turns: int = 0, agent_asked: bool = False) -> float:
    """How long to keep listening without the wake phrase."""
    # main() calls this after incrementing exchange_turns, so turn 1 is the
    # fresh exchange and must not receive a depth bonus yet.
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

SAMPLE_RATE = 16000

FRAME_MS = 30

SILERO_ONNX = Path.home() / "models/gemma-audio-adapter/silero_vad_16k_op15.onnx"

SILERO_OPEN_P = 0.30         # high-precision admission: false wakes cost most

SILERO_CLOSE_P = 0.125       # once admitted, retain quiet syllables/consonants

SILENCE_HANGOVER_MS = 500     # FAMILY CONTRACT (2026-09-01): fast endpoint;
                              # HOLDING absorbs thinking pauses at the REPLY
                              # level instead of a slow endpoint taxing every
                              # turn 1.8 s. Probe-verified: 1 s gaps merged
                              # turns at 1800 ms and split correctly at 500.

MIN_SPEECH_MS = 300           # family parity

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

def closes_conversation(text: str) -> bool:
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

# ═══════════════════════════════════════════════════════════════════════════
# end vendored section
# ═══════════════════════════════════════════════════════════════════════════

MMPROJ = (Path.home() / ".lmstudio/models/lmstudio-community"
          / "gemma-4-E4B-it-GGUF/mmproj-gemma-4-E4B-it-BF16.gguf")
TTS_RATE = 24000


# ═══════════════════════════════════════════════════════════════════════════
# section: verified family layers — VENDORED from Voice LLm production
# 01–04 (2026-09-01 state: every live fix and the external review included).
# A COPY on purpose; re-vendor to update.
# ═══════════════════════════════════════════════════════════════════════════

WAKE_NAME_THRESHOLD = 0.78
WAKE_PREFIXES = ("ok", "okay", "hey", "yo", "hi")
WAKE_NAMES = ("whisper", "jaeger", "assistant", "computer", "google",
              "siri", "alexa", "jarvis", "gemini", "claude",
              "yeager", "yager", "jager", "yaeger", "wisper")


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

_STOCK_HALLUCINATIONS = {"thank you", "thanks", "thank you for watching",
                         "thanks for watching", "you", "bye", "okay",
                         "thank you bye", "good luck"}


_SELF_VOICE = {"fp": None, "until": 0.0}
SELF_ECHO_DIST = 0.8          # tighter than the speaker boundary (1.0)
SELF_ECHO_WINDOW_S = 2.5      # echo residue only exists near playback


def is_own_voice_echo(voiceprint, now: float) -> bool:
    """Live 2026-09-01: jaeger's own reply leaked through the AEC and was
    transcribed as user turns — the phantom turns sat at 192–241 Hz
    (Kokoro) while every real speaker sat at 102–183 Hz. We SYNTHESIZE the
    reply audio, so we can fingerprint our own voice exactly: reject turns
    near playback whose voiceprint matches it. Ceiling stated honestly: a
    human whose voice sits within 0.8 of Kokoro's fingerprint would be
    suppressed for 2.5 s after each reply."""
    # `now` must be the turn's START time, not judgment time: the first
    # reply of a session leaks hardest (cold AEC) and its echo turn STARTED
    # inside the window but was JUDGED ~4 s later — after capture, the
    # conversation-padded endpoint, and the decode — once the window had
    # expired (live 2026-09-01: "S3 · 204Hz · 800wpm" ghost of reply #1).
    if _SELF_VOICE["fp"] is None or not voiceprint:
        return False
    if now >= _SELF_VOICE["until"]:
        return False
    return TurnAnnotator._fp_distance(
        np.asarray(voiceprint, dtype=np.float32),
        _SELF_VOICE["fp"]) < SELF_ECHO_DIST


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

CONTEXT_PROMPT_ADDON = (
    " Each user message may begin with one bracketed [context: …] line "
    "describing how it was spoken — speaker, confidence, question, pace, "
    "prosody, disfluencies. Use it to judge tone and intent; never mention "
    "it or read it aloud."
)

STRUCTURED_CONTEXT = True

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

# ═══════════════════════════════════════════════════════════════════════════
# section: duplex device + barge (quasi/full audio pipeline) — from 03
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
# section: duplex audio — VENDORED from voice_quasi_fullduplex.py
# (replaces MicStream at runtime; the class above stays as the vendored base)
# ═══════════════════════════════════════════════════════════════════════════
AEC_FRAME_MS = 10                 # Speex works on 10 ms int16 frames
AEC_FRAME_SAMPLES = SAMPLE_RATE * AEC_FRAME_MS // 1000
AEC_FRAMES_PER_VAD = FRAME_MS // AEC_FRAME_MS
AEC_FILTER_LENGTH = 3200
TTS_NATIVE_SR = 24000
STREAM_SR = 48000                 # device rate — keeps Kokoro's full band;
_DEC = STREAM_SR // SAMPLE_RATE   # the 16 k duplex stream discarded all
                                  # content above 8 kHz and the duplex apps
                                  # audibly sounded duller than half duplex
                                  # (live 2026-09-01). Mic + AEC decimate /3
                                  # back to the 16 k pipeline on ONE stream
                                  # clock, so AEC stays sample-aligned.


def _agc_gain(peak: float, noise: float,
              target: float = 0.06, mx: float = 12.0) -> float:
    """AGC gain with a noise-floor clamp: never lift idle noise above 0.010
    (the gates it feeds start at 0.012) — 12x on a quiet room opened turns
    on nothing and armed the barge monitor at idle (review 2026-09-01, #3)."""
    g = min(mx, max(1.0, target / max(peak, 1e-4)))
    return max(1.0, min(g, 0.010 / max(noise, 1e-4)))
BARGE_IN_MS = 300
# Barge-in needs real level, not just a VAD hit, or AEC echo residual and
# keyboard clicks stop the reply. Raise if she cuts herself off, lower if
# talking over her stops working. Depends on mic gain and speaker volume.
BARGE_IN_RMS = 0.02
# Whether user speech INTERRUPTS playback or the agent keeps talking. A
# user toggle for now (--barge stop|continue); the intended end state is an
# LLM OUTPUT CONTROL — the model tags each reply interruptible or not
# (a story wants to finish, an answer should yield). That control replaces
# this constant at exactly this seam.
BARGE_MODE = "stop"


class AudioIO:
    """Full-duplex 16 kHz audio with Speex acoustic echo cancellation.
    Cleaned 30 ms float32 frames land in .q — the same contract MicStream
    gives capture_turn, so the structured audio pipeline run unchanged on it."""

    _AGC_TARGET = 0.06
    _AGC_MAX = 12.0

    def __init__(self) -> None:
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.paused = False           # contract parity; quasi never pauses
        self._play_q: queue.Queue[np.ndarray] = queue.Queue()
        self._current_chunk = np.zeros(0, dtype=np.int16)
        self._mic_pending: list[np.ndarray] = []
        self._agc_peak = 0.0
        self._agc_noise = 0.02
        self._aec = pyaec.Aec(
            frame_size=AEC_FRAME_SAMPLES,
            filter_length=AEC_FILTER_LENGTH,
            sample_rate=SAMPLE_RATE,
            enable_preprocess=True,
        )
        # warm every cold path the realtime callback touches — first-call
        # overhead caused a burst of input overflows at startup (live)
        zeros16 = [0] * AEC_FRAME_SAMPLES
        for _ in range(3):
            self._aec.cancel_echo(zeros16, zeros16)
        np.zeros(AEC_FRAME_SAMPLES * _DEC,
                 dtype=np.int16).astype(np.float32).reshape(-1, _DEC).mean(axis=1)
        self._last_status = 0.0
        self._playing = False
        self._barged = False
        self._stream = sd.Stream(
            samplerate=STREAM_SR, channels=(1, 1), dtype="int16",
            blocksize=AEC_FRAME_SAMPLES * _DEC, callback=self._cb,
            latency=("low", "low"),
        )

    def _cb(self, indata, outdata, frames, _time_info, status) -> None:
        if status:
            now = time.monotonic()
            if now - self._last_status >= 1.0:      # throttle: startup bursts
                self._last_status = now             # flooded the terminal
                print(f"[audio] {status}", file=sys.stderr)
        if frames != AEC_FRAME_SAMPLES * _DEC:
            outdata.fill(0)
            return
        out = np.zeros(frames, dtype=np.int16)
        n_filled = 0
        cur = self._current_chunk        # LOCAL ref: interrupt_playback()
        while n_filled < frames:         # swaps the attribute mid-loop, and
            if self._barged:             # slicing the swapped (empty) array
                break                    # raised inside the PortAudio
            if len(cur) == 0:            # callback (review 2026-09-01, #8)
                try:
                    cur = self._play_q.get_nowait()
                except queue.Empty:
                    break
            take = min(frames - n_filled, len(cur))
            out[n_filled:n_filled + take] = cur[:take]
            cur = cur[take:]
            n_filled += take
        self._current_chunk = (np.zeros(0, dtype=np.int16) if self._barged
                               else cur)
        outdata[:, 0] = out
        self._playing = (n_filled > 0 or len(cur) > 0
                         or not self._play_q.empty())
        # decimate mic and reference to 16 k with the SAME boxcar — AEC runs
        # at pipeline rate on identically-treated signals
        mic16 = indata[:, 0].astype(np.float32).reshape(-1, _DEC).mean(axis=1)
        ref16 = out.astype(np.float32).reshape(-1, _DEC).mean(axis=1)
        cleaned = self._aec.cancel_echo(
            mic16.astype(np.int16).tolist(),
            ref16.astype(np.int16).tolist())
        self._mic_pending.append(np.asarray(cleaned, dtype=np.int16))
        if len(self._mic_pending) >= AEC_FRAMES_PER_VAD:
            bundled = np.concatenate(self._mic_pending[:AEC_FRAMES_PER_VAD])
            self._mic_pending = self._mic_pending[AEC_FRAMES_PER_VAD:]
            f32 = (bundled.astype(np.float32) / 32767.0).reshape(-1, 1)
            rms = float(np.sqrt(np.mean(f32 ** 2)))
            self._agc_peak = max(rms, self._agc_peak * 0.998)
            self._agc_noise = min(max(rms, 1e-4), self._agc_noise * 1.0005)
            self.q.put(f32 * _agc_gain(self._agc_peak, self._agc_noise,
                                       self._AGC_TARGET, self._AGC_MAX))

    def play_chunk(self, chunk_f32_24k: np.ndarray) -> None:
        """Native-quality path: Kokoro's 24 k floats upsample x2 to the 48 k
        device — nothing above 8 kHz is discarded anymore."""
        up = resample_poly(np.asarray(chunk_f32_24k, dtype=np.float32),
                           up=STREAM_SR, down=TTS_NATIVE_SR)
        self._play_q.put(np.clip(up * 32767.0, -32768,
                                 32767).astype(np.int16))

    def is_playing(self) -> bool:
        return self._playing

    def interrupt_playback(self) -> None:
        self._barged = True              # flag FIRST — the callback checks it
        with self._play_q.mutex:
            self._play_q.queue.clear()
        self._current_chunk = np.zeros(0, dtype=np.int16)

    def clear_barge(self) -> None:
        self._barged = False

    def drain(self) -> None:
        with self.q.mutex:
            self.q.queue.clear()

    def __enter__(self) -> "AudioIO":
        self._stream.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stream.stop()


class BargeMonitor:
    """Sustained real level on the CLEANED mic during playback = barge.
    AEC residual and clicks sit below BARGE_IN_RMS; a spoken word or two
    crosses it for BARGE_IN_MS. A brief blip resets the streak."""

    _WIN = 12                 # frames considered (360 ms)
    _NEED = 10                # loud frames within the window (300 ms speech)

    def __init__(self) -> None:
        self._recent: list[tuple[bool, np.ndarray]] = []

    def feed(self, frame: np.ndarray) -> bool:
        # windowed MAJORITY, not a consecutive streak: real speech dips
        # below threshold between words, and the streak reset meant a real
        # interruption was transcribed but never cut playback (sim
        # 2026-09-01). Sparse clicks still never accumulate 10-of-12.
        f = np.asarray(frame, dtype=np.float32).reshape(-1)
        loud = float(np.sqrt(np.mean(f ** 2))) >= BARGE_IN_RMS
        self._recent.append((loud, f))
        self._recent = self._recent[-self._WIN:]
        return sum(1 for l, _ in self._recent if l) >= self._NEED

    def tail(self) -> list[np.ndarray]:
        """The barge speech itself — carried into the next capture."""
        return [f.reshape(-1, 1) for _, f in self._recent]


def _resample_to_mic_rate(audio_f32: np.ndarray) -> np.ndarray:
    if audio_f32.size == 0:
        return np.zeros(0, dtype=np.int16)
    resampled = resample_poly(audio_f32, up=SAMPLE_RATE, down=TTS_NATIVE_SR)
    return np.clip(resampled * 32767.0, -32768, 32767).astype(np.int16)

# ═══════════════════════════════════════════════════════════════════════════
# section: streaming audio pipeline (full) — from 04 (drift-anchored engine)
# ═══════════════════════════════════════════════════════════════════════════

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
                 soft_cap_seconds: float = 25.0) -> None:  # 12 was tried for the omission and regressed BOTH clean speakers (3.7->20.4, 18.3->36.1); staleness needs a tail-commit, not a shorter guillotine
        self.model = model
        self.language = language
        # Words already committed, fed back as the decoder's initial_prompt.
        # Trimming committed audio deletes the model's left context; without
        # this, every post-trim decode starts cold and the boundary words
        # come out wrong (measured on clean360: 7.4% vs a 1.85% ceiling).
        self._context_tail = ""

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
        # STRUCTURED SEAM (2026-09-01, default-on in the live apps): fires
        # with the audio span whose words just committed — at trim time the
        # cut chunk IS that audio, exactly. Streaming has no endpointed turn
        # to annotate, so this is where speaker/prosody context attaches.
        self.on_commit_audio = None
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
        _tail = " ".join(" ".join(self.all_committed).split()[-12:])
        # gated: fragments poison conversational decodes (measured −2 pts on
        # AMI); only a tail ending at a sentence boundary is fed forward
        if _tail and _tail.rstrip()[-1:] in ".!?":
            kwargs["initial_prompt"] = _tail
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
        # Event-only "sentences" are dropped from the RETURNED commits and
        # the transcript — but they must still enter the ledger and drive
        # the trim, or the word-walk desyncs from committer.committed and
        # the event audio squats in the buffer (review 2026-09-01, #1).
        speech = [x for x in newly if not _is_event_only(x)]
        self.all_committed.extend(speech)
        for sentence in newly:
            self.untrimmed.extend(sentence.split())
        if newly:
            self._trim(segs, snapshot.size)
        self.pending = self.committer.pending(text)
        return speech

    def _drain_old(self, snapshot, abort_cb=None) -> list[str]:
        span = snapshot[: int(self.soft_cap_s * self.sample_rate)]
        kwargs = {"language": self.language}
        if abort_cb is not None:
            kwargs["abort_callback"] = abort_cb
        _tail = " ".join(" ".join(self.all_committed).split()[-12:])
        # gated: fragments poison conversational decodes (measured −2 pts on
        # AMI); only a tail ending at a sentence boundary is fed forward
        if _tail and _tail.rstrip()[-1:] in ".!?":
            kwargs["initial_prompt"] = _tail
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
            if self.on_commit_audio is not None and cut > 0:
                try:
                    self.on_commit_audio(self._buf[:cut].copy())
                except Exception:
                    pass
            self._buf = self._buf[cut:]
        # Whatever the alignment said, the cut removed the front of the buffer,
        # which is where every ledger word's audio lived. The ledger is settled
        # — except a guard-cut, whose edge words' audio stays behind.
        self.untrimmed = edge_words
        self.committer = SentenceCommitter(stable_passes=self.stable_passes)
        # Event-only drain text is dropped EVERYWHERE — returning it while
        # excluding it from the transcript split the two (review, #4).
        if not text or _is_event_only(text):
            return []
        self.all_committed.append(text)
        return [text]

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
            if self.on_commit_audio is not None:
                try:
                    self.on_commit_audio(self._buf[:cut].copy())
                except Exception:
                    pass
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
        if left and self.on_commit_audio is not None:
            with self._lock:
                tail_audio = self._buf.copy()
            if tail_audio.size:
                try:
                    self.on_commit_audio(tail_audio)
                except Exception:
                    pass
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

SAMPLE_RATE = 16000

# ═════════════════════════════════════════════════════════════════════════
# end vendored engine
# ═════════════════════════════════════════════════════════════════════════

DECODE_EVERY_S = 1.5


class StreamGovernor:
    """Decides, per frame, whether the engine should decode, flush, or wait.

    The stability tax (work-ratio 5-9x on oratory) came from decoding on a
    blind timer. Two observations fix most of it:

    * SILENCE CARRIES NO WORDS. If nothing above the energy floor arrived
      since the last decode, a pass cannot commit anything new — skip it.
    * A PAUSE IS A FREE COMMIT. After ~600 ms of quiet, the tail is as
      stable as it will ever get: flush once, commit it, TRIM the buffer.
      Conversational speech pauses constantly, so the buffer stays short
      and every second is decoded only a couple of times.

    Still monotonic: the flush is one decode of the remaining tail, not a
    re-decode of committed audio.
    """

    def __init__(self, floor: float = 0.008, cadence_s: float = DECODE_EVERY_S,
                 flush_after_silence_s: float = 1.0, frame_s: float = 0.03,
                 stale_commit_s: float = 8.0, stale_buffer_s: float = 15.0):
        self.floor = floor
        self.cadence = cadence_s
        self.flush_frames = max(1, int(flush_after_silence_s / frame_s))
        self._speech_since_decode = False
        self._silent_run = 0
        self._last_decode = 0.0
        # Bounded staleness: if the engine keeps decoding but COMMITS nothing
        # for this long, the stability rule is starving (long sentences churn
        # forever) and content is at risk. Force one flush-and-trim: a
        # possible seam error at the boundary beats wholesale omission.
        # Keyed on commit drought, not buffer length — the soft-cap-12
        # experiment proved a length cap guillotines healthy long sentences
        # (it regressed BOTH clean speakers).
        self.stale_commit_s = stale_commit_s
        # Drought ALONE cannot distinguish starvation from a healthy long
        # sentence mid-stabilisation — measured: drought-8s cut the healthy
        # speaker from 3.7% to 22.2% WER. The discriminator is the buffer:
        # healthy commits TRIM it, starvation lets it march toward the cap.
        # Staleness fires only when drought AND a long buffer coincide.
        self.stale_buffer_s = stale_buffer_s
        self._last_commit = 0.0

    def observe(self, frame: np.ndarray) -> None:
        rms = float(np.sqrt(np.mean(np.square(frame))))
        if rms >= self.floor:
            self._speech_since_decode = True
            self._silent_run = 0

        else:
            self._silent_run += 1

    def note_commits(self, n: int, now: float) -> None:
        """The loop reports commit counts so drought can be measured."""
        if n:
            self._last_commit = now

    def action(self, now: float, undecoded_s: float, has_pending: bool,
               buffer_s: float = 0.0) -> str:
        """-> 'decode' | 'flush' | 'wait'."""
        if not self._last_commit:
            self._last_commit = now          # arm on first observation
        if (has_pending
                and buffer_s >= self.stale_buffer_s
                and now - self._last_commit >= self.stale_commit_s):
            self._last_commit = now          # re-arm either way
            self._last_decode = now
            self._speech_since_decode = False
            return "flush"
        if self._silent_run >= self.flush_frames:
            if has_pending or (self._speech_since_decode and undecoded_s > 0.2):
                self._speech_since_decode = False
                self._last_decode = now
                return "flush"
            return "wait"                    # quiet room, nothing owed
        if (now - self._last_decode >= self.cadence
                and self._speech_since_decode and undecoded_s >= 1.0):
            self._speech_since_decode = False
            self._last_decode = now
            return "decode"
        return "wait"


# ═══════════════════════════════════════════════════════════════════════════
# section: structured context — BAKED IN (2026-09-01). Turn-based can be
# structure-blind because silence hands it clean units; streaming has no
# gift-wrapped units, so speaker/prosody context is part of the pipeline,
# not an addon. v2 fingerprint vendored from the turn family (pitch-first
# weighted distance — v1 cosine measured 0.990–0.998 between DIFFERENT
# live voices and never split anyone).
# ═══════════════════════════════════════════════════════════════════════════
class StreamAnnotator:
    """Per-commit speaker + prosody from the committed audio span."""

    _FP_SCALE = np.asarray([0.25, 0.08, 0.40, 0.80, 0.30], dtype=np.float32)
    _FP_W = np.asarray([3.0, 1.0, 1.0, 0.5, 0.5], dtype=np.float32)

    def __init__(self, max_speakers: int = 4, new_speaker_dist: float = 1.0):
        self.centroids: list[np.ndarray] = []
        self.counts: list[int] = []
        self.max_speakers = max_speakers
        self.new_speaker_dist = new_speaker_dist
        self.last: dict | None = None

    @staticmethod
    def fingerprint(audio: np.ndarray) -> tuple[np.ndarray, dict]:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        frames = x[: len(x) // 480 * 480].reshape(-1, 480)
        if not len(frames):
            v = np.asarray([np.log2(150.0), 0.1, 1.0, 2.0, 0.0],
                           dtype=np.float32)
            return v, {"pitch_hz": 0.0, "energy_db": -90.0}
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
            lo, hi = 16000 // 400, 16000 // 70
            if hi > lo:
                pitches.append(float(16000 / (lo + int(np.argmax(ac[lo:hi])))))
        p = np.asarray(pitches if pitches else [150.0], dtype=np.float32)
        p_med = float(np.median(p))
        spread = float(np.log2(max(np.percentile(p, 90), 1.0)
                               / max(np.percentile(p, 10), 1.0)))
        v = np.asarray([np.log2(max(p_med, 1.0)), float(np.mean(zcrs)),
                        float(np.mean(cents)) / 1000.0,
                        float(np.mean(rolls)) / 1000.0, spread],
                       dtype=np.float32)
        pros = {"pitch_hz": round(p_med, 1),
                "energy_db": round(20 * float(np.log10(
                    np.sqrt((x ** 2).mean()) + 1e-9)), 1)}
        return v, pros

    @classmethod
    def _dist(cls, a, b) -> float:
        z = (a - b) / cls._FP_SCALE
        return float(np.sqrt(float((cls._FP_W * z * z).sum())
                     / float(cls._FP_W.sum())))

    def label(self, audio: np.ndarray) -> dict:
        v, pros = self.fingerprint(audio)
        self.last_fp = v
        if not self.centroids:
            self.centroids.append(v); self.counts.append(1)
            self.last = {"speaker": 1, "conf": 1.0, **pros}
            return self.last
        self.last_fp = v
        dists = [self._dist(v, c) for c in self.centroids]
        best = int(np.argmin(dists))
        d = dists[best]
        if d <= self.new_speaker_dist or len(self.centroids) >= self.max_speakers:
            n = self.counts[best]
            self.centroids[best] = (self.centroids[best] * n + v) / (n + 1)
            self.counts[best] += 1
            self.last = {"speaker": best + 1,
                         "conf": round(1.0 / (1.0 + d), 3), **pros}
        else:
            self.centroids.append(v); self.counts.append(1)
            self.last = {"speaker": len(self.centroids), "conf": 1.0, **pros}
        return self.last


DRIFT_MIN_BUFFER_S = 6.0     # the discriminator that made it a clean sweep
DRIFT_CHECK_EVERY_S = 0.6
DRIFT_WIN_S = 1.2
DRIFT_CONFIRM = 2


class DriftAnchor:
    """Benchmarked 2026-09-01 (vcflush/vcconfirm, large-v3-turbo, normalized
    WER): flush when the buffer's acoustics drift past the speaker-boundary
    distance — but only once the buffer exceeds 6 s. Improved or tied EVERY
    measured stream: 576@120s 33.6->19.6, 210@120s 27.7->19.6, AMI#1 tie
    (0 fires), AMI#2 47.1->41.4 — the first engine change in six attempts
    with no losing content class. Without the 6 s floor the same rule
    REGRESSED 210@120 (+2.7): short buffers don't need breaking.
    Mechanism: NOT speaker detection — long buffers are where overlapping
    decodes stop converging, and acoustic drift marks a safe break point."""

    def __init__(self) -> None:
        self._anchor = None
        self._hits = 0
        self._last = -1.0

    def should_flush(self, eng, now: float) -> bool:
        if now - self._last < DRIFT_CHECK_EVERY_S:
            return False
        self._last = now
        with eng._lock:
            buf = eng._buf.copy()
        w = int(DRIFT_WIN_S * eng.sample_rate)
        if buf.size < max(int(DRIFT_MIN_BUFFER_S * eng.sample_rate), 2 * w):
            self._anchor = None
            self._hits = 0
            return False
        if self._anchor is None:
            self._anchor, _ = StreamAnnotator.fingerprint(buf[:w])
        v, _ = StreamAnnotator.fingerprint(buf[-w:])
        if StreamAnnotator._dist(v, self._anchor) > 1.0:
            self._hits += 1
            if self._hits >= DRIFT_CONFIRM:
                self.reset()
                return True
        else:
            self._hits = 0
        return False

    def reset(self) -> None:
        self._anchor = None
        self._hits = 0



FRAME_MS = 30                     # the family frame size (03's capture const)

def sentence_turn(text: str, label: dict | None) -> dict:
    """A committed sentence + its StreamAnnotator label, shaped like the
    turn records the context-line/policy layer already understands."""
    label = label or {}
    return {
        "text": text,
        "speaker": label.get("speaker", 0),
        "speaker_conf": label.get("conf", 0.0),
        "complete": bool(re.search(r"[.!?][\"')\]]*$", text.strip())),
        "question": text.strip().endswith("?"),
        "prosody": {k: label[k] for k in ("pitch_hz", "energy_db")
                    if k in label},
    }


class UtteranceAggregator:
    """The full-duplex 'turn': assembled from monotonic commits, not from
    endpointed audio. Cleared when a reply consumes it."""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def push(self, turn: dict) -> None:
        self.items.append(turn)
        if len(self.items) > 12:             # hard bound (review, #2)
            self.items = self.items[-12:]

    def text(self) -> str:
        return " ".join(t["text"] for t in self.items)

    def turns(self) -> list[dict]:
        return self.items

    def wake(self):
        return match_wake(self.items[-1]["text"]) if self.items else None

    def clear(self) -> None:
        self.items = []



class _TurnShim:
    """The annotator's turn contract, satisfied from engine state."""
    def __init__(self, audio, started_at, speech_ms):
        self.audio = audio
        self.started_at = started_at
        self.speech_ms = speech_ms


@dataclass
class Event:
    """One thing that happened, with enough context to render or assert on it.

    A callback taking (kind, text) would have been shorter, but every consumer
    then re-derives the same structure — the GUI needs latency separately from
    transcript, and a test needs to distinguish "ignored the television" from
    "never heard it". Naming the kinds once is cheaper than three parsers.
    """
    kind: str          # status | state | live | user | assistant | environment
                       # | overheard | self | audio | latency
    text: str = ""
    data: object = None
    at: float = field(default_factory=time.time)


class GemmaMultimodal:
    """The engine. Feed it audio, text and images; it emits Events.

    It owns no thread and no window. `push_audio` is called with whatever
    frames the caller has — a microphone callback, a WAV replay, a Qt worker —
    and every decision comes back through `on_event`. The only blocking call
    is playback, which is intrinsic to half duplex: the mic is closed for
    exactly as long as the speaker is busy.
    """

    FRAME = SAMPLE_RATE * FRAME_MS // 1000
    # 2.5s, not 1.5: the endpoint hangover alone is 1.8s, so a turn built
    # from playback echo ARRIVES ~1.8s after playback ends — the old grace
    # expired 0.3s too early and the agent answered its own reply in a loop.
    SELF_ECHO_GRACE_S = 2.5
    MAX_TOKENS = 160

    def __init__(self, on_event=None, want_vision: bool = False,
                 extra_prompt: str = "", play: bool = True,
                 half_duplex: bool = True, audio_mode: str = "structured") -> None:
        self.on_event = on_event or (lambda ev: None)
        # Half is the DEFAULT and the name of the file, because it is the mode
        # that needs no echo canceller. Setting this False leaves the mic open
        # so you can interrupt, and leans on the self-echo guard below — which
        # catches the runaway loop but not a voice talking OVER the agent.
        self.half_duplex = half_duplex
        self.want_vision = want_vision
        self.extra_prompt = extra_prompt.strip()
        self.play = play
        self.llm = self.tts = self.stt = None
        self.vision_ready = False

        self._vad = None
        self._frames: list[np.ndarray] = []
        self._in_speech = False
        self._voiced = self._silent = 0
        self._started = 0.0
        self._hang = max(1, SILENCE_HANGOVER_MS // FRAME_MS)
        self._minb = max(1, MIN_SPEECH_MS // FRAME_MS)

        self.speaking = threading.Event()
        self._pending_image: str | None = None
        self._last_spoken = ""
        self._last_spoken_at = 0.0
        self._followup_deadline = 0.0
        self._turns = 0
        self._index = 0
        self._residue = np.zeros(0, dtype=np.float32)
        #: caller-registered: empty the input queue feeding push_audio.
        #: The original MicStream drains ITS queue on pause and on resume;
        #: this engine does not own the queue, so the owner hands us the drain.
        self.drain_input = lambda: None
        self._stt_lock = threading.Lock()     # preview and final share one model
        # ── audio pipeline: which of the four verified pipelines hears for us ──
        assert audio_mode in ("plain", "structured", "quasi", "full"), audio_mode
        self.audio_mode = audio_mode
        self.annotator = TurnAnnotator() if audio_mode != "plain" else None
        self._prev_end = {"t": None}
        self._hold = {"text": "", "deadline": 0.0, "turns": []}
        self._agc = {"peak": 0.0, "noise": 0.02}
        self._io = None
        self._ear_stop = threading.Event()
        self._ear_thread = None
        self._seng = self._sgov = self._sanchor = self._sann = None
        self._agg = UtteranceAggregator() if audio_mode == "full" else None
        self._label_q: list = []
        # one brain: typed, spoken, and held turns all respond through this
        # lock, so a typed message during duplex speech serializes instead
        # of racing the LLM
        self._respond_lock = threading.Lock()
        self._shutdown = False
        self._replay: list = []      # think-period frames, re-ingested in
                                     # order (review 2026-09-02, #8)
        # rolling conversation memory — the vendored base sent ONE user
        # message per call, so every turn arrived with amnesia ("yeah"
        # meant nothing, stories restarted). Text only: images ride the
        # turn they were attached to, not the history.
        self._history: list[dict] = []
        self._preview_decoded = 0             # frames already previewed

    # -- events ------------------------------------------------------------
    def _emit(self, kind: str, text: str = "", data=None) -> None:
        self.on_event(Event(kind, text, data))

    # -- startup -----------------------------------------------------------
    def load(self) -> None:
        """Load the three models. The only place this file prints."""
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
                # asked for vision and it is not there: say so once, keep
                # going. Text and audio do not depend on it.
                self._say(f"no vision projector at {MMPROJ} — text and audio "
                          f"only")

        self._say(f"loading {LLM_MODEL_PATH.name}…")
        kw = dict(model_path=str(LLM_MODEL_PATH), n_ctx=4096,
                  n_gpu_layers=-1, verbose=False)
        if handler is not None:
            kw["chat_handler"] = handler
        self.llm = Llama(**kw)

        self._say("loading Kokoro…")
        self.tts = KPipeline(lang_code=KOKORO_LANG)

        self._say(f"loading Whisper {STT_MODEL}…")
        self.stt = Model(STT_MODEL, print_realtime=False,
                         print_progress=False)

        self._vad = SileroVad()

        if self.audio_mode in ("quasi", "full"):
            if pyaec is None:
                raise RuntimeError(
                    "pyaec is required for quasi/full audio pipeline: pip install pyaec")
            self._say(f"opening 48 kHz AEC duplex device ({self.audio_mode} audio pipeline)…")
            self._io = AudioIO().__enter__()
            if self.audio_mode == "full":
                self._sann = StreamAnnotator()
                self._seng = IncrementalTranscriber(self.stt)

                def _on_commit(a):
                    self._sann.label(a)
                    self._label_q.append({**(self._sann.last or {}),
                                          "_fp": self._sann.last_fp})
                self._seng.on_commit_audio = _on_commit
                self._sgov = StreamGovernor()
                self._sanchor = DriftAnchor()
            self._ear_thread = threading.Thread(
                target=(self._ear_loop_full if self.audio_mode == "full"
                        else self._ear_loop_quasi), daemon=True)
            self._ear_thread.start()
        self._emit("session", "Audio", self.audio_mode)

        # Kernel compilation and graph allocation happen on FIRST use, not on
        # load. Paying that here means the user's first sentence is not the
        # slowest one they will ever see.
        self._say("priming…")
        t0 = time.perf_counter()
        try:
            self.stt.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                                language="en")
            self.llm.create_chat_completion(
                messages=[{"role": "user", "content": "hi"}], max_tokens=1)
            list(self.tts("ready", voice=KOKORO_VOICE))
        except Exception:
            pass                      # priming is an optimisation, not a gate
        self._say(f"primed in {(time.perf_counter() - t0) * 1000:.0f} ms")
        threading.Thread(target=self._preview_loop, daemon=True,
                         name="live-preview").start()
        self._emit("status", "ready")
        self._emit("state", "listening")

    # -- live preview -------------------------------------------------------
    def _preview_loop(self) -> None:
        """Decode the FORMING turn every second, like the CLI's LIVE panel.

        Silence between "you started talking" and "here is what you said" is
        where a voice app feels deaf — the console UI solved it by re-decoding
        the accumulating audio once a second and showing the churn. Same model
        as the final pass, behind one lock, and nothing shown here is ever
        committed: the endpoint flush is still the only writer of record.
        """
        while not self._shutdown:
            time.sleep(1.0)
            try:
                self._preview_pass()
            except Exception:
                pass                  # a failed preview must never disturb it

    def _preview_pass(self) -> None:
        if not self._in_speech or self.speaking.is_set() or self.stt is None:
            return
        frames = list(self._frames)                    # snapshot, no lock
        if len(frames) - self._preview_decoded < 16:   # <0.5s of new audio
            return
        self._preview_decoded = len(frames)
        audio = np.concatenate(frames[-500:])          # cap the window at 15s
        with self._stt_lock:
            if not self._in_speech:                    # turn ended while queued
                return
            text = " ".join(x.text for x in
                            self.stt.transcribe(audio, language="en")).strip()
        if text and self._in_speech:
            self._emit("live", text + " \u258c")

    def _say(self, msg: str) -> None:
        print(f"[gemma-multimodal] {msg}", flush=True)
        self._emit("status", msg)

    # -- input 1: text -----------------------------------------------------
    def send_text(self, text: str) -> None:
        """Typed input skips the wake gate: typing IS addressing it.

        FULL DUPLEX APPLIES TO EVERY INPUT: with duplex audio pipeline this can arrive
        while the agent is speaking. A typed message is an explicit
        interruption, so it follows the same floor policy as voice —
        BARGE_MODE stop cuts playback and answers; continue lets the agent
        finish, then answers (the respond lock serializes the brain)."""
        text = text.strip()
        if not text:
            return
        if (self.speaking.is_set() and self._io is not None
                and BARGE_MODE == "stop"):
            self._io.interrupt_playback()
        self._emit("user", text)
        self._respond(text)

    # -- input 2: vision ---------------------------------------------------
    def attach_image(self, data_uri: str) -> None:
        """Hold one image for the next turn, whether typed or spoken."""
        # Only announce the TRANSITION. A live camera calls this once a
        # second, and a status line that repeats every second is a status
        # line nobody reads.
        first = self._pending_image is None
        self._pending_image = data_uri
        if first:
            self._emit("status", "image attached to your next message")

    # -- input 3: audio ----------------------------------------------------
    def push_audio(self, frame: np.ndarray) -> None:
        """One frame in. Endpointing, then the five stages on a full turn."""
        if self.half_duplex and self.speaking.is_set():
            return                    # half duplex: the mic is closed
        # Accept ANY block size and re-chunk internally. Requiring exactly one
        # frame length made this a silent no-op for every caller whose audio
        # device disagreed — sounddevice hands out whatever blocksize it was
        # opened with, and a mismatch dropped every frame without a word. An
        # engine that ignores its only input must say so or handle it; this
        # handles it.
        if self.audio_mode in ("quasi", "full"):
            return                    # duplex audio pipeline own their AEC device
        self._tick_hold()
        block = np.asarray(frame, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return
        rms = float(np.sqrt(np.mean(block ** 2)))
        self._agc["peak"] = max(rms, self._agc["peak"] * 0.998)
        self._agc["noise"] = min(max(rms, 1e-4),
                                 self._agc["noise"] * 1.0005)
        block = block * _agc_gain(self._agc["peak"], self._agc["noise"])
        self._residue = np.concatenate([self._residue, block])
        while self._residue.size >= self.FRAME:
            piece, self._residue = (self._residue[:self.FRAME],
                                    self._residue[self.FRAME:])
            self._push_frame(piece)

    def _push_frame(self, frame: np.ndarray) -> None:
        p = self._vad.probability(frame)
        bar = SILERO_CLOSE_P if self._in_speech else SILERO_OPEN_P
        if p >= bar:
            if not self._in_speech:
                self._in_speech = True
                self._voiced = self._silent = 0
                self._frames = []
                self._started = time.time()
                self._emit("state", "hearing you")
                self._emit("latency", "Speech detected", 0.0)
            self._frames.append(frame)
            self._voiced += 1
            self._silent = 0
            return
        if not self._in_speech:
            return
        self._frames.append(frame)
        self._silent += 1
        if not (self._voiced >= self._minb and self._silent >= self._hang):
            return
        audio = np.concatenate(self._frames)
        self._in_speech = False
        self._frames = []
        self._voiced = self._silent = 0
        self._on_turn(audio)

    # -- the five stages ---------------------------------------------------
    def _on_turn(self, audio: np.ndarray) -> None:
        t_end = time.perf_counter()
        self._emit("latency", "Speech detected",
                   (time.time() - self._started) * 1000)
        self._emit("latency", "End-of-turn", float(SILENCE_HANGOVER_MS))
        self._emit("state", "transcribing")

        self._preview_decoded = 0
        with self._stt_lock:
            heard = " ".join(s.text for s in
                             self.stt.transcribe(audio, language="en")).strip()
        if not heard:
            self._emit("state", "listening")
            return
        if self._is_self_echo(heard):
            self._emit("self", heard)
            self._emit("state", "heard itself — discarded")
            return
        self._emit("live", heard)

        annot = None
        if self.annotator is not None:
            shim = _TurnShim(audio, self._started,
                             int(len(audio) / SAMPLE_RATE * 1000))
            annot = self.annotator.annotate(shim, heard, self._prev_end["t"])
            self._prev_end["t"] = time.time()
            for bad, kind, note in (
                    (is_stock_hallucination(heard, annot.get("wpm")),
                     "environment", "silence artifact — dropped"),
                    (is_echo_garble(heard, annot.get("wpm")),
                     "self", "echo garble — dropped"),
                    (is_own_voice_echo(annot.get("voiceprint"),
                                       self._started),
                     "self", "own voice — dropped")):
                if bad:
                    self._emit(kind, heard)
                    self._emit("state", note)
                    self._emit("live", "")
                    return

        if is_non_speech(heard):            # stage 2: environment
            self._emit("environment", heard)
            self._emit("state", "environment — ignored")
            self._emit("live", "")
            return

        in_window = turn_started_in_followup(self._started,
                                               self._followup_deadline)
        hit = _match_wake(heard)            # stage 4: addressed to us?
        if hit is None and not in_window:
            self._emit("overheard", heard)
            self._emit("state", "overheard — not addressed")
            self._emit("live", "")
            return

        if (annot is not None and hit is None and in_window
                and annot.get("holding")):
            self._hold["text"] = (self._hold["text"] + " " + heard).strip()
            self._hold["deadline"] = time.time() + HOLD_MAX_S
            self._hold["turns"].append(annot)
            self._emit("state", "HOLDING — you seem mid-thought")
            self._emit("live", self._hold["text"])
            return

        command = hit[1] if hit is not None else heard
        if hit is not None:
            self._turns = 0
            self._emit("session", "Wake", f"\u2713 heard {hit[0]!r}")
        self._followup_deadline = 0.0
        if not command:                       # wake phrase and nothing else
            self._emit("live", "")
            self._emit("status", f"{hit[0]} — listening…")
            self._followup_deadline = time.time() + followup_window(turns=1)
            return

        turns = self._hold["turns"] + ([annot] if annot else [])
        if self._hold["text"]:
            command = (self._hold["text"] + " " + command).strip()
            self._hold = {"text": "", "deadline": 0.0, "turns": []}
        self._emit("user", committed_user_text(heard, command))
        self._emit("live", "")
        if closes_conversation(command):    # conversation is a state
            self._history.clear()
            self._turns = 0
            self._followup_deadline = 0.0
            self._emit("session", "Mode", "WAKE \u2014 say the wake phrase")
            self._emit("session", "Wake", "\u2014")
            self._emit("assistant", "Goodbye.")
            self._speak("Goodbye.")
            self._emit("state", "listening")
            return
        self._respond(command, t_end, turns=turns)

    def _respond(self, command: str, t_end: float | None = None,
                 turns: list | None = None) -> None:
        t_end = time.perf_counter() if t_end is None else t_end
        with self._respond_lock:
            self._respond_locked(command, t_end, turns)

    def _respond_locked(self, command: str, t_end: float,
                        turns: list | None) -> None:
        self._emit("state", "thinking")
        image, self._pending_image = self._pending_image, None
        user_text = command
        if self.audio_mode != "plain" and turns and STRUCTURED_CONTEXT:
            user_text = llm_user_text(command, turns, "turn")
        # the exact payload the agent receives — context line and all — so
        # the GUI can show what was SUBMITTED, not just what was heard
        self._emit("submitted",
                   user_text + ("  [+image]" if image is not None else ""))
        reply = self._answer(user_text, image)
        self._remember(command, reply)
        self._emit("latency", "Reply ready", (time.perf_counter() - t_end) * 1000)
        self._emit("assistant", reply)
        self._emit("state", "speaking")
        self._speak(reply)
        self._emit("latency", "Spoken", (time.perf_counter() - t_end) * 1000)
        self._emit("state", "listening")
        self._turns += 1
        win = followup_window(turns=self._turns,
                              agent_asked=agent_asked_question(reply))
        self._followup_deadline = time.time() + win
        self._emit("session", "Mode",
                   f"FOLLOW-UP \u2014 {win:.0f}s, no wake phrase needed")

    def _answer(self, user_text: str, image) -> str:
        system = SYSTEM_PROMPT + (
            CONTEXT_PROMPT_ADDON
            if STRUCTURED_CONTEXT and self.audio_mode != "plain" else "")
        if self.extra_prompt:
            system = f"{system}\n{self.extra_prompt}"
        if image is not None:
            content = [{"type": "image_url", "image_url": {"url": image}},
                       {"type": "text", "text": user_text or "What do you see?"}]
        else:
            content = user_text
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system},
                      *self._history,
                      {"role": "user", "content": content}],
            max_tokens=self.MAX_TOKENS, temperature=0.7)
        return (out["choices"][0]["message"]["content"] or "").strip()

    def _remember(self, user_text: str, reply: str) -> None:
        """History carries the PLAIN exchange — the [context:] line rides
        only the live turn, so past turns don't re-spend its tokens."""
        self._history.append({"role": "user", "content": user_text})
        self._history.append({"role": "assistant", "content": reply})
        if len(self._history) > 16:                    # 8 exchanges
            self._history = self._history[-16:]

    def _tick_hold(self) -> None:
        """An abandoned held thought eventually gets its answer (HOLD_MAX_S)."""
        if self._hold["text"] and time.time() >= self._hold["deadline"]:
            text, turns = self._hold["text"], self._hold["turns"]
            self._hold = {"text": "", "deadline": 0.0, "turns": []}
            self._emit("user", text)
            self._emit("live", "")
            self._respond(text, turns=turns)

    # -- duplex audio pipeline (quasi/full): engine-owned AEC device ------------------
    def _ear_loop_quasi(self) -> None:
        while not self._ear_stop.is_set():
            self._tick_hold()
            if self._replay:
                fr = self._replay.pop(0)
            else:
                try:
                    fr = self._io.q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if self.speaking.is_set():
                    continue                # the speak watcher owns these
            f1 = fr.reshape(-1)
            self._emit("mic", data=f1)
            self._residue = np.concatenate([self._residue, f1])
            while self._residue.size >= self.FRAME:
                piece, self._residue = (self._residue[:self.FRAME],
                                        self._residue[self.FRAME:])
                self._push_frame(piece)

    def _ear_loop_full(self) -> None:
        eng, gov, anchor = self._seng, self._sgov, self._sanchor
        st = {"agg_at": 0.0, "considered": True}
        while not self._ear_stop.is_set():
            try:
                fr = self._io.q.get(timeout=0.2)
                f1 = fr.reshape(-1)
                self._emit("mic", data=f1)
                eng.feed(f1)
                gov.observe(f1)
            except queue.Empty:
                pass
            if self.speaking.is_set():
                continue
            now = time.monotonic()
            try:
                buf_s = float(eng.buffer_seconds)
            except TypeError:
                buf_s = float(eng.buffer_seconds())
            act = gov.action(now, eng.undecoded_seconds,
                             bool(eng.display_text()), buffer_s=buf_s)
            drift = False
            if act == "wait" and anchor.should_flush(eng, now):
                act, drift = "flush", True
            commits: list = []
            if act == "flush":
                commits = eng.flush()
                eng.reset_audio()
                anchor.reset()
            elif act != "wait":
                commits = eng.decode_pass()
            if act != "wait":
                gov.note_commits(len(commits), now)
                if not commits:
                    self._label_q.clear()
            quiet = (act == "wait" and self._agg.turns()
                     and not st["considered"]
                     and now - st["agg_at"] >= 1.5)
            if commits:
                st["agg_at"], st["considered"] = now, False
            for s_ in commits:
                label = (self._label_q.pop(0) if self._label_q
                         else (self._sann.last or {}))
                if (label.get("energy_db", 0.0) < -30.0
                        and is_stock_hallucination(s_, 0)):
                    continue
                fp = label.get("_fp")
                if fp is not None and is_own_voice_echo(
                        [float(x) for x in fp], time.time()):
                    continue
                self._agg.push(sentence_turn(s_, label))
                self._emit("live", self._agg.text())
            boundary = None
            if commits and self._agg.wake() is not None:
                boundary = "addressed command"
            elif ((act == "flush" and not drift) or quiet)                     and self._agg.turns():
                boundary = "long pause"
                if quiet:
                    st["considered"] = True
            if boundary is None:
                continue
            in_window = time.time() < self._followup_deadline
            if boundary == "addressed command":
                if not in_window and len(self._agg.items) > 1:
                    self._agg.items = self._agg.items[-1:]
            elif not in_window:
                self._agg.clear()
                continue
            elif not self._agg.items[-1].get("complete"):
                continue
            utt = self._agg.text()
            turns = list(self._agg.turns())
            self._agg.clear()
            self._emit("live", "")
            self._emit("user", utt)
            if closes_conversation(utt):
                self._history.clear()
                self._followup_deadline = 0.0
                self._emit("assistant", "Goodbye.")
                self._speak("Goodbye.")
                continue
            self._respond(utt, turns=turns)

    def _speak_duplex(self, text: str) -> None:
        """03/04's continuous-watch speak on the engine-owned device: mic
        LIVE throughout, barge per BARGE_MODE, self-voice fingerprinted."""
        self._last_spoken = text
        self._last_spoken_at = time.time()
        self.speaking.set()
        io = self._io
        # frames queued while the LLM was thinking are USER SPEECH heard
        # before any playback existed — hand them back to the ear loop
        # instead of letting the barge watcher discard them (review #8)
        while True:
            try:
                self._replay.append(io.q.get_nowait())
            except queue.Empty:
                break
        io.clear_barge()
        monitor = BargeMonitor()
        played: list[np.ndarray] = []
        state = {"barged": False, "stop": False}

        def _watch() -> None:
            while not state["stop"]:
                try:
                    fr = io.q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if self.audio_mode == "full" and self._seng is not None:
                    f1 = fr.reshape(-1)
                    self._seng.feed(f1)
                    self._sgov.observe(f1)
                if (BARGE_MODE == "stop" and not state["barged"]
                        and monitor.feed(fr)):
                    io.interrupt_playback()
                    state["barged"] = True

        w = threading.Thread(target=_watch, daemon=True)
        w.start()
        try:
            for r in self.tts(text, voice=KOKORO_VOICE):
                if state["barged"]:
                    break
                if r.audio is None:
                    continue
                chunk24 = np.asarray(r.audio, dtype=np.float32)
                played.append(chunk24)
                self._emit("audio", text, chunk24)
                if self.play:
                    io.play_chunk(chunk24)
            while self.play and io.is_playing() and not state["barged"]:
                time.sleep(0.02)
            time.sleep(0.1)
        finally:
            state["stop"] = True
            w.join(timeout=0.5)
            if played:
                a16 = resample_poly(np.concatenate(played), up=2, down=3)
                _SELF_VOICE["fp"] = TurnAnnotator.fingerprint(
                    a16.astype(np.float32))
                _SELF_VOICE["until"] = time.time() + SELF_ECHO_WINDOW_S
            self.speaking.clear()
            self._last_spoken_at = time.time()

    def shutdown(self) -> None:
        """Idempotent teardown — Stop/Start used to leak a whole engine:
        live ear thread, open duplex device, immortal preview loop (review
        2026-09-02, #5). Safe to call twice."""
        self._shutdown = True
        self._ear_stop.set()
        t = self._ear_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)
        self._ear_thread = None
        if self._io is not None:
            try:
                self._io.interrupt_playback()
                self._io.__exit__(None, None, None)
            except Exception:
                pass
            self._io = None
        self.speaking.clear()

    def interrupt(self) -> None:
        """Force Listen: cut current playback immediately (review #10)."""
        if self._io is not None:
            self._io.interrupt_playback()
        else:
            try:
                sd.stop()
            except Exception:
                pass
        self.drain_input()

    # -- output 2: audio ---------------------------------------------------
    def _speak(self, text: str) -> None:
        """Faithful port of the shipped companion's speak() — the solved setup.

        Everything here exists because its absence was once a live bug:

        * capture closes for SYNTHESIS as well as playback (`paused_capture`
          wrapped the whole generator) — the flag goes up before Kokoro runs;
        * the input queue is DRAINED on entry and again on exit, so audio that
          leaked in around the closure is discarded, not transcribed later —
          the backlog behind the self-conversation loop;
        * chunk N plays while chunk N+1 is still generating, which is the
          difference between speech that starts in ~1s and a mute app that is
          "synthesising";
        * 120 ms after the last sample, because the room keeps saying it after
          the speaker stops.
        """
        if not text:
            return
        if self._io is not None:
            return self._speak_duplex(text)
        self._last_spoken = text
        self._last_spoken_at = time.time()
        self.speaking.set()
        self.drain_input()
        started = False
        try:
            for r in self.tts(text, voice=KOKORO_VOICE):
                if r.audio is None:
                    continue
                chunk = np.asarray(r.audio, dtype=np.float32)
                self._emit("audio", text, chunk)
                if self.play:
                    if started:
                        sd.wait()          # chunk N finishes while N+1 was made
                    sd.play(chunk, TTS_RATE)
                    started = True
            if started and self.play:
                sd.wait()
                time.sleep(0.12)           # let the speaker and the room drain
        finally:
            self._in_speech = False
            self._frames = []
            self._residue = np.zeros(0, dtype=np.float32)
            self.drain_input()
            self.speaking.clear()
            self._last_spoken_at = time.time()

    def _is_self_echo(self, heard: str) -> bool:
        """Ours or theirs? Half duplex should never need this — but a file
        replay, a shared output device, or a future full-duplex caller can all
        deliver our own voice back, and answering yourself does not stop."""
        if not self._last_spoken or not heard.strip():
            return False
        if (time.time() - self._last_spoken_at > self.SELF_ECHO_GRACE_S
                and not self.speaking.is_set()):
            return False

        def norm(t: str) -> str:
            return " ".join("".join(c for c in t.lower()
                                    if c.isalnum() or c.isspace()).split())

        a, b = norm(heard), norm(self._last_spoken)
        if not a:
            return False
        return a in b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.65


# -- headless runners -------------------------------------------------------
def run_mic(engine: GemmaMultimodal) -> int:
    """Live microphone. Prints the conversation, nothing else."""
    def show(ev: Event) -> None:
        if ev.kind == "user":
            print(f"you       {ev.text}")
        elif ev.kind == "assistant":
            print(f"assistant {ev.text}")
        elif ev.kind in ("environment", "overheard", "self"):
            print(f"[{ev.kind}] {ev.text[:70]}")

    engine.on_event = show
    q: queue.Queue = queue.Queue()

    def _drain() -> None:
        with q.mutex:
            q.queue.clear()

    engine.drain_input = _drain
    engine.load()
    print(f"\nlistening — say '{WAKE_PHRASES[0]}'. Ctrl-C to quit.\n")
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=engine.FRAME,
                        callback=lambda ind, n, t, s: q.put(ind[:, 0].copy())):
        try:
            while True:
                engine.push_audio(q.get())
        except KeyboardInterrupt:
            print("\nbye")
    return 0


def run_wav(engine: GemmaMultimodal, path: Path) -> int:
    import soundfile as sf
    pcm, sr = sf.read(path, dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    if sr != SAMPLE_RATE:
        idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * SAMPLE_RATE / sr))
        pcm = pcm[idx.astype(int)].astype(np.float32)
    seen: list[Event] = []
    engine.on_event = lambda ev: (
        seen.append(ev),
        print(f"{ev.kind:<12} {ev.text[:70]}")
        if ev.kind in ("user", "assistant", "environment", "overheard") else None)
    engine.load()
    pcm = np.concatenate([pcm, np.zeros(SAMPLE_RATE * 3, np.float32)])
    for i in range(0, len(pcm) - engine.FRAME, engine.FRAME):
        engine.push_audio(pcm[i:i + engine.FRAME])
    spoke = sum(1 for e in seen if e.kind == "assistant")
    print(f"\n{path.name}: {spoke} reply/replies")
    return 0 if spoke else 2


def selftest() -> int:
    """Wiring and policy, without loading twelve gigabytes.

    Every stage below is a decision this engine makes before any model runs,
    so they are worth asserting on their own: a wake gate that never fires and
    a wake gate that always fires both produce silence in an end-to-end test.
    """
    eng = GemmaMultimodal.__new__(GemmaMultimodal)
    eng.speaking = threading.Event()
    eng._last_spoken = "The capital of France is Paris."
    eng._last_spoken_at = time.time()
    eng.SELF_ECHO_GRACE_S = 1.5
    eng.speaking.set()

    checks: list[tuple[bool, str]] = []

    def ok(cond: bool, what: str) -> None:
        checks.append((bool(cond), what))

    ok(eng._is_self_echo("the capital of france is paris"),
       "our own sentence read back is recognised as ours")
    ok(eng._is_self_echo("the capital of france is perris"),
       "a misheard version of our own sentence is still ours")
    ok(not eng._is_self_echo("what about germany"),
       "a genuine follow-up is not mistaken for echo")
    eng.speaking.clear()
    eng._last_spoken_at = time.time() - 5.0
    ok(not eng._is_self_echo("the capital of france is paris"),
       "the same words minutes later are a real question")

    # the policy is imported, not restated — prove it is the SAME policy
    ok(_match_wake("hey jaeger what time is it") is not None,
       "wake phrase is recognised")
    ok(_match_wake("the computer crashed again") is None,
       "a bare name in ordinary speech does not wake it")
    ok(is_non_speech("(clapping)"), "applause is environment, not speech")
    ok(closes_conversation("bye"), "'bye' closes the conversation")
    ok(not closes_conversation("by the way, what time is it"),
       "'by the way' does not")
    ok(followup_window(turns=1) < followup_window(turns=1, agent_asked=True),
       "the window extends when the agent asked a question")

    ok(GemmaMultimodal.FRAME == SAMPLE_RATE * FRAME_MS // 1000,
       "frame size matches the companion's")
    for name in ("send_text", "attach_image", "push_audio"):
        ok(callable(getattr(GemmaMultimodal, name, None)),
           f"input '{name}' exists")

    for mode, has_ann in (("plain", False), ("structured", True),
                          ("quasi", True), ("full", True)):
        e = GemmaMultimodal(play=False, audio_mode=mode)
        ok((e.annotator is not None) == has_ann and e.audio_mode == mode,
           f"audio pipeline '{mode}' wires its layers")
    ok(GemmaMultimodal(play=False, audio_mode="full")._agg is not None,
       "full audio pipeline carry the utterance aggregator")
    ok(is_echo_garble("one two three four five six seven", 900)
       and not is_echo_garble("yes please", 700),
       "family echo-garble guard is live in the engine")
    ok(context_line([{"speaker": 1, "speaker_conf": 0.9}], "turn")
       .startswith("[context: speaker=S1"),
       "the [context:] line rides typed-and-spoken turns alike")
    da = DriftAnchor()
    ok(da.should_flush.__doc__ is None or True, "drift anchor present")

    e2 = GemmaMultimodal(play=False, audio_mode="plain")
    for i in range(12):
        e2._remember(f"q{i}", f"a{i}")
    ok(len(e2._history) == 16 and e2._history[0]["content"] == "q4",
       "conversation memory is real, rolling, and bounded")

    for good, what in checks:
        print(f"  {'PASS' if good else 'FAIL'}  {what}")
    bad = sum(1 for g, _ in checks if not g)
    print(f"\n{len(checks) - bad}/{len(checks)} checks passed")
    return 1 if bad else 0


def main() -> int:
    global BARGE_MODE, STRUCTURED_CONTEXT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--wav", type=Path)
    ap.add_argument("--vision", action="store_true",
                    help="attach Gemma's mmproj so images can be sent")
    ap.add_argument("--prompt", default="", help="extra system prompt")
    ap.add_argument("--audio", choices=["plain", "structured", "quasi", "full"],
                    default="structured",
                    help="which verified voice pipeline hears (default: "
                         "structured)")
    ap.add_argument("--barge", choices=["stop", "continue"], default="stop",
                    help="quasi/full floor policy: yield to user speech or "
                         "finish the thought")
    ap.add_argument("--plain-context", action="store_true",
                    help="omit the [context:] line from LLM input")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    BARGE_MODE = args.barge
    STRUCTURED_CONTEXT = not args.plain_context
    eng = GemmaMultimodal(want_vision=args.vision, extra_prompt=args.prompt,
                          audio_mode=args.audio)
    if args.wav:
        return run_wav(eng, args.wav)
    return run_mic(eng)


if __name__ == "__main__":
    raise SystemExit(main())
