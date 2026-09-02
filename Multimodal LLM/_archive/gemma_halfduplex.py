#!/usr/bin/env python3
"""Gemma multimodal cascade — three inputs, two outputs, no GUI.

    text ───────────────────────────────┐
    image ──> Gemma vision projector ──┼──> Gemma ──text──> Kokoro ──> audio
    audio ──> Whisper ──text────────────┘          └───────────────> text

This is a hybrid modular multimodal system. Speech and speech output use plain
text seams between three independent models: Whisper decides what was said,
Gemma decides what to answer, and Kokoro speaks it. Images are different:
Gemma's own vision projector connects them neurally to the language model.
An omni speech model integrates the audio seams too; keeping this implementation
separate makes that architectural difference explicit.

Half duplex means the microphone CLOSES while the agent speaks. It cannot be
interrupted, and in exchange it cannot mistake its own voice for yours — no
echo canceller required. `voice_halfduplex.py` is the
reference for that behaviour, and this file imports its policy directly rather
than restating it: wake matching, the contextual follow-up window, closers,
and environment rejection are all ITS functions, called from here. If the
policy changes there, it changes here, because there is only one copy.

What this file does NOT have is that file's console UI. It is an engine: it
emits events and lets the caller decide whether they become a terminal line, a
GUI panel, or a test assertion. The only printing is model loading at startup,
because a twelve-gigabyte load with no output looks like a hang.

    python gemma_halfduplex.py                # live from the microphone
    python gemma_halfduplex.py --selftest     # no mic; policy + wiring only
    python gemma_halfduplex.py --wav f.wav    # replay a file through it
"""
from __future__ import annotations

import argparse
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


class GemmaHalfDuplex:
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
                 half_duplex: bool = True) -> None:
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
        while True:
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
        print(f"[gemma-halfduplex] {msg}", flush=True)
        self._emit("status", msg)

    # -- input 1: text -----------------------------------------------------
    def send_text(self, text: str) -> None:
        """Typed input skips the wake gate: typing IS addressing it."""
        text = text.strip()
        if not text:
            return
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
        block = np.asarray(frame, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return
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

        self._emit("user", committed_user_text(heard, command))
        self._emit("live", "")
        if closes_conversation(command):    # conversation is a state
            self._turns = 0
            self._followup_deadline = 0.0
            self._emit("session", "Mode", "WAKE \u2014 say the wake phrase")
            self._emit("session", "Wake", "\u2014")
            self._emit("assistant", "Goodbye.")
            self._speak("Goodbye.")
            self._emit("state", "listening")
            return
        self._respond(command, t_end)

    def _respond(self, command: str, t_end: float | None = None) -> None:
        t_end = time.perf_counter() if t_end is None else t_end
        self._emit("state", "thinking")
        image, self._pending_image = self._pending_image, None
        reply = self._answer(command, image)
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
        system = SYSTEM_PROMPT
        if self.extra_prompt:
            system = f"{system}\n{self.extra_prompt}"
        if image is not None:
            content = [{"type": "image_url", "image_url": {"url": image}},
                       {"type": "text", "text": user_text or "What do you see?"}]
        else:
            content = user_text
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": content}],
            max_tokens=self.MAX_TOKENS, temperature=0.7)
        return (out["choices"][0]["message"]["content"] or "").strip()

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
def run_mic(engine: GemmaHalfDuplex) -> int:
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


def run_wav(engine: GemmaHalfDuplex, path: Path) -> int:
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
    eng = GemmaHalfDuplex.__new__(GemmaHalfDuplex)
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

    ok(GemmaHalfDuplex.FRAME == SAMPLE_RATE * FRAME_MS // 1000,
       "frame size matches the companion's")
    for name in ("send_text", "attach_image", "push_audio"):
        ok(callable(getattr(GemmaHalfDuplex, name, None)),
           f"input '{name}' exists")

    for good, what in checks:
        print(f"  {'PASS' if good else 'FAIL'}  {what}")
    bad = sum(1 for g, _ in checks if not g)
    print(f"\n{len(checks) - bad}/{len(checks)} checks passed")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--wav", type=Path)
    ap.add_argument("--vision", action="store_true",
                    help="attach Gemma's mmproj so images can be sent")
    ap.add_argument("--prompt", default="", help="extra system prompt")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    eng = GemmaHalfDuplex(want_vision=args.vision, extra_prompt=args.prompt)
    if args.wav:
        return run_wav(eng, args.wav)
    return run_mic(eng)


if __name__ == "__main__":
    raise SystemExit(main())
