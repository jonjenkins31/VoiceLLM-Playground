"""Always-listening pipeline that commits by SENTENCE STABILITY.

The middle ground between the two pipelines beside it:

    phrase_buffer   commits on a 3s silence timer -> lag on every turn.
    hybrid          commits words mid-sentence -> repeats when Whisper revises.
    this file       commits a sentence the moment it stops changing.

Commit rules (core/sentence_stability.py):
  * a later sentence has started -> the speaker moved on -> commit now
  * or the sentence was identical for STABLE_PASSES consecutive decodes

## Why the buffer TRIMS on commit instead of sliding

The committer tracks sentences by their index in the rolling transcript. If old
audio silently falls off the front of a full buffer (how the first version
worked), every index shifts: pending sentences are dropped uncommitted and the
committer stops matching — during long continuous speech, exactly when it
matters. So on every commit the committed audio is cut out of the buffer using
Whisper's own segment timestamps, the way phrase_buffer clears its buffer, but
per sentence rather than per 3s-silence. The buffer therefore stays a few
seconds long no matter how long the speaker goes on, and the cap below is a
backstop that flushes visibly rather than a slide that loses words silently.

Validate against known speech (JFK moon speech + reference transcript):

    python jfk_regression.py

How to use live:
    Run it and talk. Committed sentences are final; the greyed tail is still
    forming.
"""


import queue
import re
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "production"))

import numpy as np
import pywhispercpp.constants as constants
import sounddevice as sd

# ═══════════════════════════════════════════════════════════════════════════
# VENDORED CORE — this app is deliberately self-contained. Copy this ONE file
# into another project and it runs; no core/ package to carry along. The
# sections below are duplicated across the production apps BY DESIGN — they
# are the proven pieces (validated by jfk_regression.py and run_tests.sh).
# ═══════════════════════════════════════════════════════════════════════════

# ══ vendored: pywhispercpp_examples/common.py build_model ══════════════════
from pywhispercpp.model import Model as _WModel


def build_model(model_name, *, language="en", n_threads=None, translate=False,
                single_segment=False, no_context=True, print_timestamps=False):
    params = {
        "language": language, "translate": translate,
        "single_segment": single_segment, "no_context": no_context,
        "print_progress": False, "print_realtime": False,
        "print_timestamps": print_timestamps,
    }
    if n_threads is not None:
        params["n_threads"] = n_threads
    return _WModel(model_name, **params)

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
        if text:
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



# ---------------------------------------------------------------------------
# Play-button settings
# ---------------------------------------------------------------------------
MODEL = "medium.en"
LANGUAGE = "en"
THREADS = None
INPUT_DEVICE = None

BLOCK_MS = 100
TRANSCRIBE_EVERY_SECONDS = 1.0
MIN_TRANSCRIBE_SECONDS = 1.0
POST_PADDING_MS = 250

# Backstop only. Commits trim the buffer, so this is reached only if someone
# speaks for this long without ever finishing a sentence. It flushes visibly —
# it never slides audio off the front silently.
MAX_BUFFER_SECONDS = 40.0

STABLE_PASSES = 2
ENERGY_THRESHOLD = 0.008           # replaced by calibration on start
# A pause IS a commit point. The moment the room goes quiet this long with
# speech in the window, the tail is flushed as committed — no waiting for
# stability passes, no 4s idle timer. Podcast pacing: pauses are short.
PAUSE_FLUSH_SECONDS = 0.8
IDLE_RESET_SECONDS = 4.0
HISTORY_LINES = 14

# Whisper timestamps are centiseconds.
T_UNITS = 0.01


def compact(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class SentenceStabilityListener:
    def __init__(self) -> None:
        self.sample_rate = constants.WHISPER_SAMPLE_RATE
        self.block_size = int(self.sample_rate * BLOCK_MS / 1000)

        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self.committed: deque[str] = deque(maxlen=400)   # display history
        self.ui: VoiceUI | None = None
        self.last_activity = time.monotonic()
        self.energy_threshold = ENERGY_THRESHOLD
        self.idle = False
        self.heard_speech = False          # any above-gate audio this window

        print(f"Loading STT model: {MODEL}")
        self.model = build_model(MODEL, language=LANGUAGE, n_threads=THREADS,
                                 single_segment=False, no_context=True)
        # The buffer/commit/trim engine, shared with the production apps and
        # validated by jfk_regression.py.
        self.engine = IncrementalTranscriber(
            self.model, language=LANGUAGE, stable_passes=STABLE_PASSES,
            sample_rate=self.sample_rate,
            min_seconds=MIN_TRANSCRIBE_SECONDS,
            pad_ms=POST_PADDING_MS, max_seconds=MAX_BUFFER_SECONDS)

    # -- audio ---------------------------------------------------------------
    def audio_callback(self, indata, frames, time_info, status) -> None:
        self.audio_queue.put(indata.copy())

    def drain_audio(self) -> None:
        while not self.audio_queue.empty():
            mono = self.audio_queue.get()[:, 0].astype(np.float32).reshape(-1)
            self.engine.feed(mono)
            # idle clears on ACTIVITY, not on arrival — the mic never stops.
            if float(np.sqrt(np.mean(np.square(mono)))) >= self.energy_threshold:
                self.last_activity = time.monotonic()
                self.idle = False
                self.heard_speech = True

    # -- decode / commit (delegated to core.streaming_stt) --------------------
    def decode_pass(self) -> None:
        if self.idle and not self.engine.pending:
            return
        for sentence in self.engine.decode_pass():
            self.committed.append(sentence)
            self._ui_said(sentence)
        self._ui_state()

    def end_turn(self, idle: bool = True) -> None:
        if self.heard_speech or self.engine.pending:
            for sentence in self.engine.flush():
                self.committed.append(sentence)
                self._ui_said(sentence)
        self.engine.reset()
        self.heard_speech = False
        self.idle = idle
        if self.ui:
            self.ui.provisional("")
            self.ui.phase("idle — waiting for you to speak" if idle
                          else "pause — committed; listening")
            self.ui.status("Buffer", "0.0s (cleared)", "green")

    def cap_rollover(self) -> None:
        """Backstop for speech that never ends a sentence. Loud, not silent."""
        for sentence in self.engine.hard_flush():
            self.committed.append(sentence)
            self._ui_said(sentence)
        if self.ui:
            self.ui.note(f"{MAX_BUFFER_SECONDS:.0f}s without a finished sentence "
                         f"— flushed and restarted the window")

    # -- ui -------------------------------------------------------------------
    def _ui_said(self, sentence: str) -> None:
        if self.ui:
            self.ui.said("Heard", sentence)

    def _ui_state(self) -> None:
        if not self.ui:
            return
        self.ui.provisional(self.engine.pending)
        self.ui.status("Decodes",
                       f"{self.engine.decodes}   ({len(self.committed)} committed)",
                       "green")
        self.ui.status("Buffer", f"{self.engine.buffer_seconds:4.1f}s", "green")
        self.ui.phase("sentence forming…" if self.engine.pending else "listening")

    # -- main loop --------------------------------------------------------------
    def start(self) -> None:
        self.ui = VoiceUI(
            "Always-listening · commit by SENTENCE STABILITY",
            ["Model", "Commit rule", "Decodes", "Buffer"],
            footer="commits on: later sentence started · "
                   f"{STABLE_PASSES} identical decodes · "
                   f"{PAUSE_FLUSH_SECONDS:.1f}s pause   ·   Ctrl-C to quit",
            history=HISTORY_LINES)
        self.ui.status("Model", f"{MODEL}, re-decoded every "
                                f"{TRANSCRIBE_EVERY_SECONDS:.1f}s", "green")
        self.ui.status("Decodes", "0", "green")
        self.ui.status("Buffer", "0.0s", "green")
        self.ui.phase("calibrating room noise — stay quiet")

        with self.ui.live(), sd.InputStream(
                samplerate=self.sample_rate, blocksize=self.block_size,
                channels=1, dtype="float32", device=INPUT_DEVICE,
                callback=self.audio_callback):
            self.energy_threshold = calibrate_noise_floor(
                lambda: _try_get(self.audio_queue), self.block_size, label="gate")
            self.ui.status("Commit rule",
                           f"later sentence, or {STABLE_PASSES} identical decodes "
                           f"· gate {self.energy_threshold:.4f}", "cyan")
            self.engine.reset()
            self.last_activity = time.monotonic()
            self.ui.phase("listening")

            next_decode = time.monotonic() + TRANSCRIBE_EVERY_SECONDS
            try:
                while True:
                    self.drain_audio()
                    now = time.monotonic()
                    # Catch-up cadence: when decodes take longer than the
                    # timer, NEW audio piles up undecoded — decode back-to-back
                    # until caught up. Keyed on undecoded audio, not buffer
                    # length: re-decoding a long buffer with nothing new in it
                    # cannot change the outcome and burns realtime headroom
                    # (0.3x realtime when this keyed on buffer_seconds).
                    if now >= next_decode or (
                            self.engine.undecoded_seconds >= 1.0
                            and self.engine.buffer_seconds > 6.0):
                        self.decode_pass()
                        next_decode = now + TRANSCRIBE_EVERY_SECONDS
                    if self.engine.over_cap():
                        self.cap_rollover()
                    quiet = now - self.last_activity
                    if not self.idle and self.heard_speech \
                            and quiet >= PAUSE_FLUSH_SECONDS:
                        self.end_turn(idle=False)   # a pause is a commit point
                    elif not self.idle and quiet >= IDLE_RESET_SECONDS:
                        self.end_turn()             # long quiet parks it idle
                    self.ui.tick()
                    time.sleep(0.05)
            except KeyboardInterrupt:
                self.end_turn()


def _try_get(q: queue.Queue):
    try:
        return q.get(timeout=0.1)
    except queue.Empty:
        return None


def main() -> None:
    SentenceStabilityListener().start()


if __name__ == "__main__":
    main()
