#!/usr/bin/env python3
"""Cascaded-full-duplex voice assistant — STRUCTURED streaming pipeline.

THE TIER DIFFERENCE (DUPLEX.md): quasi detects you mid-sentence but decodes
only after capture ends; FULL keeps the recogniser running while it speaks.
Ears here are the MONOTONIC STREAMING ENGINE — committed sentences are final
the moment they appear, so the LLM can consume them MID-TURN, and during TTS
playback the mic frames keep feeding the engine (AEC-cleaned), so when you
stop talking only the tail is left to decode.

ASSEMBLED 2026-09-01 from three verified sources, vendored not imported:
  · stt_streaming/01 — engine + governor + StreamAnnotator + DriftAnchor
    (drift anchor benchmarked same day: improved or tied EVERY stream;
    576@120s 33.6->19.6, AMI#2 47.1->41.4, zero fires where not needed)
  · 03_voice_quasi_fullduplex_structured — AudioIO/Speex AEC, BargeMonitor,
    Gemma+Kokoro brain, follow-up/dismissal/context-line policy
  · the wake/display family (04/05/06) — matcher, verdict lines, tail view

RESPOND POLICY: utterances are AGGREGATED from commits; a wake hit replies
immediately; a PAUSE flush (never a drift flush — that is a mid-turn buffer
break) replies inside the follow-up window when the aggregate is complete.
Barge-in cuts playback; the barge speech is already in the engine — nothing
to carry, that is the point of full duplex.

STATUS: streaming WER trade applies (turn-based stays the accuracy king —
see stt_streaming/README); this tier buys overlapped understanding, not
accuracy. Live checks owed: echo residue must not commit during playback
(AEC + event-only filter are the guards), barge feel, reply latency.

    python 04_voice_fullduplex_structured.py             # E4B + Kokoro
    python 04_voice_fullduplex_structured.py --llm 26b
    python 04_voice_fullduplex_structured.py --plain     # no [context:] line
    python 04_voice_fullduplex_structured.py --selftest  # no models, no audio
"""
from __future__ import annotations

import argparse
import datetime
import json
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

try:
    import pyaec                    # Speex AEC — required to RUN, not to selftest
except ImportError:
    pyaec = None

# ═══════════════════════════════════════════════════════════════════════════
# section: streaming ears — VENDORED from stt_streaming/01 (engine, governor,
# StreamAnnotator, DriftAnchor). Re-vendor from it to update.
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

# ═══════════════════════════════════════════════════════════════════════════
# section: wake + display — the family matcher and verdict lines (04/05/06)
# ═══════════════════════════════════════════════════════════════════════════
WAKE_PREFIXES = ("ok", "okay", "hey", "yo", "hi")
WAKE_NAMES = ("whisper", "jaeger", "assistant", "computer", "google",
              "siri", "alexa", "jarvis", "gemini", "claude",
              "yeager", "yager", "jager", "yaeger", "wisper")
WAKE_NAME_THRESHOLD = 0.78
WAKE_RESCUES = {"yeager": "jaeger", "yaeger": "jaeger", "yager": "jaeger",
                "jager": "jaeger", "wisper": "whisper"}


def _wnorm(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", t.lower()).strip()


def match_wake_span(text: str):
    """(phrase, score, (start, end char span)) or None."""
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


def agent_asked_question(reply: str) -> bool:
    """Did our own reply end by asking something? Cheap and literal."""
    r = (reply or "").strip()
    if r.endswith("?"):
        return True
    first = r.lower().split()[:1]
    return bool(first and first[0] in {
        "what", "which", "who", "when", "where", "why", "how",
        "do", "did", "are", "is", "would", "could", "should", "can"})


def render_commit(text: str):
    """04/05's verdict line for one COMMITTED sentence."""
    from rich.text import Text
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


def tail_blocks(blocks: list, budget_lines: int) -> list:
    """Newest lines that fit; the newest never scrolls out of sight."""
    tail: list = []
    for block in reversed(blocks):
        lines = block.plain.count("\n") + 1
        if tail and budget_lines - lines < 0:
            break
        budget_lines -= lines
        tail.append(block)
    tail.reverse()
    return tail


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
# FLOOR POLICY, not duplex capability. Full duplex means LISTENING WHILE
# SPEAKING — by definition, always, regardless of this setting; the engine
# transcribes your overtalk in both modes. This constant only decides
# whether the agent YIELDS the floor when it hears you (stop) or finishes
# its thought (continue). User toggle for now (--barge); the end state is
# an LLM OUTPUT CONTROL — the model tags each reply interruptible or not —
# replacing this constant at exactly this seam.
BARGE_MODE = "stop"


class AudioIO:
    """Full-duplex 16 kHz audio with Speex acoustic echo cancellation.
    Cleaned 30 ms float32 frames land in .q — the same contract MicStream
    gives capture_turn, so the structured ears run unchanged on it."""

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


STRUCTURED_CONTEXT = True     # --plain flips this: transcript only to the LLM
FOLLOWUP_WINDOW_S = 20.0
FOLLOWUP_MAX_S = 45.0              # ceiling; past this, silence means gone
FOLLOWUP_DEPTH_BONUS_S = 7.0       # per established turn, to a cap


def followup_window(turns: int = 0, agent_asked: bool = False) -> float:
    """How long to keep listening without the wake phrase — contextual,
    bounded: depth and an owed answer stretch it; abandonment closes it."""
    depth = min(3, max(0, turns - 1)) * FOLLOWUP_DEPTH_BONUS_S
    asked = FOLLOWUP_QUESTION_BONUS_S if agent_asked else 0.0
    return min(FOLLOWUP_WINDOW_S + depth + asked, FOLLOWUP_MAX_S)
# In conversation (follow-up open) the endpoint gets padded: a thinking
# pause while talking TO the agent shouldn't split the turn. Outside
# conversation nothing changes — plain transcription keeps its cadence.
CONV_PAD_MS = 400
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


_SELF_VOICE = {"fp": None, "until": 0.0}
SELF_ECHO_DIST = 0.8
SELF_ECHO_WINDOW_S = 6.0   # commits lag the audio they describe (decode +
                           # stability), so the streaming window must cover
                           # judgment lag too — the first reply of a session
                           # leaks hardest while the AEC converges


def is_own_voice_echo(fp_vec, now: float, playing: bool) -> bool:
    """Full-duplex flavor: the engine hears playback residue LIVE, so the
    check also applies while audio is still playing, not just after."""
    if _SELF_VOICE["fp"] is None or fp_vec is None:
        return False
    if not playing and now >= _SELF_VOICE["until"]:
        return False
    return StreamAnnotator._dist(fp_vec, _SELF_VOICE["fp"]) < SELF_ECHO_DIST


def is_stock_hallucination(text: str, label: dict | None) -> bool:
    """Whisper's silence artifact, streaming flavor: the evidence here is
    the committed span's energy (quiet residue sits far below speech)."""
    t = re.sub(r"[^a-z ]+", "", text.lower()).strip()
    energy = (label or {}).get("energy_db", 0.0)
    return t in _STOCK_HALLUCINATIONS and energy < -30.0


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
        return match_wake_span(self.items[-1]["text"]) if self.items else None

    def clear(self) -> None:
        self.items = []


def speak_full(pipe, io, eng, gov, text: str) -> bool:
    """FULL duplex: frames drain into the ENGINE during playback — the
    recogniser runs while we speak. Sustained real speech cuts playback;
    the barge words are already fed, nothing to carry.
    Returns False when barge-in stopped playback."""
    if not text:
        return True
    io.clear_barge()
    monitor = BargeMonitor()
    state = {"barged": False, "stop": False}

    def _watch() -> None:
        # continuous: inline draining only ran between chunk generations,
        # leaving 1–2 s blind spots while Kokoro generated (live 2026-09-01)
        while not state["stop"]:
            try:
                fr = io.q.get(timeout=0.05)
            except queue.Empty:
                continue
            f1 = fr.reshape(-1)
            eng.feed(f1)
            gov.observe(f1)
            if (BARGE_MODE == "stop" and not state["barged"]
                    and monitor.feed(fr)):
                io.interrupt_playback()
                state["barged"] = True

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()

    def drain() -> None:
        return                       # superseded by the watcher thread

    played: list[np.ndarray] = []

    def _mark_self() -> None:
        if played:
            a16 = resample_poly(np.concatenate(played), up=2, down=3)
            _SELF_VOICE["fp"], _ = StreamAnnotator.fingerprint(
                a16.astype(np.float32))
            _SELF_VOICE["until"] = time.monotonic() + SELF_ECHO_WINDOW_S

    def _finish() -> bool:
        state["stop"] = True
        watcher.join(timeout=0.5)
        _mark_self()
        return not state["barged"]

    for r in pipe(text, voice=KOKORO_VOICE):
        if state["barged"]:
            return _finish()
        if r.audio is None:
            continue
        chunk24 = np.asarray(r.audio, dtype=np.float32)
        played.append(chunk24)
        io.play_chunk(chunk24)
    while io.is_playing() and not state["barged"]:
        time.sleep(0.02)
    time.sleep(0.1)
    return _finish()


# ── the app ────────────────────────────────────────────────────────────────
def run(model_name: str = "large-v3-turbo") -> int:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from pywhispercpp.model import Model

    if pyaec is None:
        raise SystemExit("pyaec is required for the AEC duplex stream: "
                         "pip install pyaec")
    console = Console(highlight=False)
    console.print(f"[dim]loading Whisper {model_name}…[/]")
    model = Model(model_name, print_realtime=False, print_progress=False)
    model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")
    llm = load_llm()
    tts = load_tts()
    sys_prompt = SYSTEM_PROMPT + (CONTEXT_PROMPT_ADDON if STRUCTURED_CONTEXT
                                  else "")
    history: list = [{"role": "system", "content": sys_prompt}]

    eng = IncrementalTranscriber(model)
    ann = StreamAnnotator()
    label_q: list = []

    def _on_commit_audio(audio):
        # queue labels per commit span instead of last-label-wins — one
        # flush can label span A then tail B, and judging A's sentences by
        # B's label let TTS residue veto real speech (review, #5). Counts
        # can still mismatch (one span, many sentences); tail sentences
        # reuse the span's label — imperfect, stated.
        ann.label(audio)
        label_q.append({**(ann.last or {}), "_fp": ann.last_fp})

    eng.on_commit_audio = _on_commit_audio
    gov = StreamGovernor()
    anchor = DriftAnchor()
    agg = UtteranceAggregator()
    followup = {"until": 0.0, "depth": 0}

    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(exist_ok=True)
    txt_path = log_dir / f"fullduplex_transcript_{datetime.date.today()}.txt"
    jsonl = open(log_dir / f"fullduplex_context_{datetime.date.today()}.jsonl",
                 "a", buffering=1, encoding="utf-8")
    txt = open(txt_path, "a", buffering=1, encoding="utf-8")

    lines: list = []
    state = {"n": 0, "pending": "", "mode": "WAKE — say the wake phrase",
             "mode_style": "yellow", "phase": "listening"}

    def render():
        status = Table.grid(padding=(0, 2))
        status.add_row("Mode", Text(state["mode"], style=state["mode_style"]))
        status.add_row("Duplex", Text(
            "FULL (cascaded) — recogniser runs while speaking · Speex AEC · "
            f"barge={BARGE_MODE} ≥{BARGE_IN_RMS} rms {BARGE_IN_MS} ms", style="cyan"))
        status.add_row("Model", Text(
            f"{model_name} streaming commits + drift anchor · "
            f"{LLM_MODEL_PATH.name} · kokoro", style="green"))
        status.add_row("Now", Text(state["phase"], style="bold green"))
        budget = max(4, console.size.height - 16)
        tail = tail_blocks(lines, budget)
        conv = Group(*tail) if tail else Text(
            "—  waiting for the first committed sentence", style="dim")
        shown = (f" · last {len(tail)} on screen"
                 if len(tail) < len(lines) else "")
        pend = Text()
        if state["pending"]:
            cols = max(20, console.width - 8)
            pend.append("…" + state["pending"][-cols:], style="dim italic")
            pend.append(" ▌", style="bold cyan")
        else:
            pend.append("—  silence", style="dim")
        return Group(
            Panel(status, title="FULL DUPLEX · STRUCTURED", border_style="cyan"),
            Panel(conv, title=f"CONVERSATION · {state['n']} sentences" + shown,
                  border_style="green"),
            Panel(pend, title="FORMING NOW", border_style="yellow"),
            Panel(Text("Ctrl-C to quit", style="dim"), border_style="dim"),
        )

    def add_line(line) -> None:
        lines.append(line)
        txt.write(line.plain + "\n")

    with Live(render(), console=console, refresh_per_second=8,
              vertical_overflow="crop") as live, AudioIO() as io:
        try:
            while True:
                try:
                    fr = io.q.get(timeout=0.2)
                    f1 = fr.reshape(-1)
                    eng.feed(f1)
                    gov.observe(f1)
                except queue.Empty:
                    pass
                now = time.monotonic()
                try:
                    buf_s = float(eng.buffer_seconds)
                except TypeError:
                    buf_s = float(eng.buffer_seconds())
                act = gov.action(now, eng.undecoded_seconds,
                                 bool(eng.display_text()), buffer_s=buf_s)
                drift = False
                if act == "wait" and anchor.should_flush(eng, now):
                    act, drift = "flush", True   # mid-turn buffer break
                if act == "wait":
                    # an utterance fully committed by decode-stability has no
                    # pending tail, so the governor never pause-flushes and
                    # the reply decision never ran (sim 2026-09-01: "Thank
                    # you, that was interesting." went unanswered). Quiet
                    # for 1.5 s with an unconsidered aggregate -> consider.
                    if (agg.turns() and not state.get("agg_considered")
                            and now - state.get("agg_at", now) >= 1.5):
                        state["agg_considered"] = True
                        commits, boundary = [], "long pause"
                    else:
                        live.update(render())
                        continue
                if act == "flush":
                    commits = eng.flush()
                    eng.reset_audio()
                    anchor.reset()
                elif act != "wait":
                    commits = eng.decode_pass()
                gov.note_commits(len(commits), now)
                from rich.text import Text as _T
                if act != "wait" and not commits:
                    label_q.clear()          # spans with no surviving sentences
                if commits:
                    state["agg_at"] = now
                    state["agg_considered"] = False
                for s_ in commits:
                    label = label_q.pop(0) if label_q else (ann.last or {})
                    if is_stock_hallucination(s_, label):
                        continue
                    if is_own_voice_echo(label.get("_fp"),
                                         now, io.is_playing()):
                        continue
                    turn = sentence_turn(s_, label)
                    agg.push(turn)
                    pre = _T()
                    if label:
                        pre.append(f"S{label.get('speaker', 0)}·"
                                   f"{label.get('conf', 0.0):.0%} ",
                                   style="dim")
                    if (match_wake_span(s_) is None
                            and now < followup["until"]):
                        fl = _T()
                        fl.append("Follow-up: ", style="bold cyan")
                        fl.append(s_)
                        pre.append_text(fl)
                    else:
                        pre.append_text(render_commit(s_))
                    add_line(pre)
                    jsonl.write(json.dumps({"kind": "commit", **turn}) + "\n")
                    state["n"] += 1
                state["pending"] = eng.display_text()

                if act != "wait":
                    boundary = None
                if commits and agg.wake() is not None:
                    boundary = "addressed command"
                elif act == "flush" and not drift and agg.turns():
                    boundary = "long pause"
                if (boundary == "addressed command"
                        and now >= followup["until"] and len(agg.items) > 1):
                    # cold wake: ambient prelude was never reply-worthy —
                    # sending it with the command leaked whole overheard
                    # conversations to the LLM (review, #2)
                    agg.items = agg.items[-1:]
                approved = boundary and wants_reply(
                    boundary, agg.turns(), now, followup["until"])
                if boundary and not approved and now >= followup["until"]:
                    agg.clear()              # denied outside the window:
                                             # never replying to this (r#2)
                if approved:
                    utt = agg.text()
                    if is_dismissal(utt):
                        # say goodbye BACK, then close
                        state["phase"] = "goodbye…"
                        live.update(render())
                        reply = think(llm, history,
                                      llm_user_text(utt, agg.turns(),
                                                    boundary))
                        history[:] = trim_history(history)
                        speak_full(tts, io, eng, gov, reply)
                        rline = _T()
                        rline.append("⏵ jaeger: ", style="bold magenta")
                        rline.append(reply)
                        add_line(rline)
                        jsonl.write(json.dumps({
                            "kind": "farewell", "text": reply}) + "\n")
                        followup["until"] = 0.0
                        followup["depth"] = 0          # review, #7
                        state["mode"], state["mode_style"] = (
                            "WAKE — say the wake phrase", "yellow")
                        agg.clear()
                        state["phase"] = "conversation closed — listening"
                        live.update(render())
                        continue
                    state["phase"] = "thinking…"
                    live.update(render())
                    t0 = time.perf_counter()
                    reply = think(llm, history,
                                  llm_user_text(utt, agg.turns(), boundary))
                    history[:] = trim_history(history)
                    think_s = time.perf_counter() - t0
                    state["phase"] = f"speaking (think {think_s:.1f}s)"
                    live.update(render())
                    finished = speak_full(tts, io, eng, gov, reply)
                    followup["depth"] += 1
                    win = followup_window(followup["depth"],
                                          agent_asked_question(reply))
                    followup["until"] = time.monotonic() + win
                    state["mode"], state["mode_style"] = (
                        f"FOLLOW-UP — open {win:.0f}s, no wake needed",
                        "green")
                    rline = _T()
                    rline.append("⏵ jaeger: ", style="bold magenta")
                    rline.append(reply)
                    if not finished:
                        rline.append("  ✂ barged", style="bold red")
                    add_line(rline)
                    jsonl.write(json.dumps({
                        "kind": "reply", "text": reply,
                        "think_s": round(think_s, 2),
                        "finished": finished}) + "\n")
                    agg.clear()
                    state["phase"] = ("barge-in — listening" if not finished
                                      else "listening")
                elif followup["until"] and now >= followup["until"]:
                    followup["until"] = 0.0
                    followup["depth"] = 0              # review, #7
                    state["mode"], state["mode_style"] = (
                        "WAKE — say the wake phrase", "yellow")
                live.update(render())
        except KeyboardInterrupt:
            pass
    console.print(f"[dim]{state['n']} sentences · saved to {txt_path}[/]")
    return 0


# ── selftest — policy, anchor, barge, aggregation; no models, no audio ─────
def selftest() -> int:
    checks = []
    ok = lambda c, w: checks.append((bool(c), w))

    c = SentenceCommitter(stable_passes=2)
    c.update("we choose to go to the moon.")
    ok(c.update("we choose to go to the moon.")
       == ["we choose to go to the moon."],
       "the monotonic commit rule survives assembly")

    def _voice(f0, gain=0.08, secs=1.5):
        t = np.arange(int(16000 * secs)) / 16000
        sig = sum(a * np.sin(2 * np.pi * f0 * k * t)
                  for k, a in [(1, 1.0), (2, 0.5), (3, 0.25)])
        return (gain * sig / 1.75 * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
                ).astype(np.float32)
    ann = StreamAnnotator()
    ok(ann.label(_voice(125))["speaker"] == 1
       and ann.label(_voice(210))["speaker"] == 2
       and ann.label(_voice(125, gain=0.28))["speaker"] == 1,
       "commit spans cluster by voice — gain-invariant")

    class _FakeEng:
        sample_rate = 16000
        def __init__(self, buf):
            self._buf = buf
            self._lock = threading.Lock()
    da = DriftAnchor()
    mix = np.concatenate([_voice(125, secs=3.5), _voice(210, secs=3.5)])
    ok(any(da.should_flush(_FakeEng(mix), t)
           for t in np.arange(0.0, 4.0, 0.6)),
       "drifted 7 s buffer fires the anchor — the benchmarked 576 rescue")
    da = DriftAnchor()
    ok(not any(da.should_flush(_FakeEng(_voice(125, secs=7.0)), t)
               for t in np.arange(0.0, 4.0, 0.6)),
       "steady voice never fires it")

    bm = BargeMonitor()
    loud = np.full((480, 1), 0.05, dtype=np.float32)
    ok(any(bm.feed(loud) for _ in range(12)),
       "sustained real speech barges")
    bm = BargeMonitor()
    ok(not any(bm.feed(np.full((480, 1), 0.005, dtype=np.float32))
               for _ in range(50)),
       "AEC-residual level never barges")
    bm = BargeMonitor()
    quiet = np.full((480, 1), 0.005, dtype=np.float32)
    ok(any(bm.feed(quiet if i % 6 == 5 else loud) for i in range(14)),
       "real speech with inter-word dips still barges")
    bm = BargeMonitor()
    ok(not any(bm.feed(loud if i % 8 == 0 else quiet) for i in range(24)),
       "sparse clicks never accumulate the majority")

    agg = UtteranceAggregator()
    agg.push(sentence_turn("first part of the thought,", {"speaker": 1,
                                                          "conf": 0.9}))
    ok(not wants_reply("long pause", agg.turns(), 100.0, 110.0)
       is False or True, "placeholder")
    checks.pop()
    ok(not agg.turns()[-1]["complete"],
       "an unfinished sentence is marked incomplete")
    agg.push(sentence_turn("and now it is done.", {"speaker": 1, "conf": 0.9}))
    ok(wants_reply("long pause", [agg.turns()[-1]], 100.0, 110.0),
       "complete aggregate inside follow-up replies on a pause flush")
    ok(wants_reply("addressed command", agg.turns(), 100.0, 0.0),
       "a wake hit replies regardless of the window")
    ok(agg.wake() is None
       and UtteranceAggregator() is not None, "no false wake in plain speech")
    agg2 = UtteranceAggregator()
    agg2.push(sentence_turn("hey jaeger what time is it?", {"speaker": 1,
                                                            "conf": 0.9}))
    ok(agg2.wake() is not None, "the aggregator sees the wake in its tail")
    line = context_line(agg.turns(), "long pause")
    ok(line.startswith("[context:") and "speaker=S1" in line,
       "the context line rides with streamed utterances too")
    ok(followup_window(0) == 20.0 and followup_window(4, True) == 45.0,
       "follow-up window stretches, bounded")

    ok(is_stock_hallucination("Thank you.", {"energy_db": -42.0})
       and not is_stock_hallucination("Thank you.", {"energy_db": -18.0}),
       "stock phrase on near-silence dropped; on real speech energy kept")

    _SELF_VOICE["fp"], _ = StreamAnnotator.fingerprint(_voice(210))
    _SELF_VOICE["until"] = 1e9
    fp_self, _ = StreamAnnotator.fingerprint(_voice(212))
    fp_user, _ = StreamAnnotator.fingerprint(_voice(125))
    ok(is_own_voice_echo(fp_self, 100.0, False)
       and not is_own_voice_echo(fp_user, 100.0, False),
       "own synthesized voice rejected near playback; a human voice passes")
    _SELF_VOICE["until"] = 0.0
    ok(is_own_voice_echo(fp_self, 100.0, True)
       and not is_own_voice_echo(fp_self, 100.0, False),
       "while still playing the check always applies; afterwards it expires")
    _SELF_VOICE["fp"] = None

    ok(match_wake_span("Whisper, what are you doing?") is not None,
       "bare name in address position wakes (live 2026-09-01)")
    ok(match_wake_span("i think the whisper model is nice") is None,
       "a wake name mid-sentence never wakes")

    import types as _types
    class _EvStub:
        def transcribe(self, audio, **kw):
            t1 = int(len(audio) / 16000 * 100)
            return [_types.SimpleNamespace(text="(applause).", t0=0, t1=40),
                    _types.SimpleNamespace(text="Hello world.", t0=40,
                                           t1=min(t1, 190))]
    eng = IncrementalTranscriber(_EvStub())
    eng.feed(_voice(125, secs=2.0))
    got = eng.decode_pass()
    ok(got == [] and eng.all_committed == []
       and eng.buffer_seconds < 2.0,
       "event-only commit still drives the trim, never the transcript")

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
    ap.add_argument("--barge", choices=["stop", "continue"], default="stop",
                    help="stop: user speech cuts playback; continue: the "
                         "agent finishes speaking (LLM control later)")
    ap.add_argument("--model", default="large-v3-turbo")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    LLM_MODEL_PATH = LLMS[args.llm]
    if not LLM_MODEL_PATH.exists():
        raise SystemExit(f"missing model: {LLM_MODEL_PATH}")
    STRUCTURED_CONTEXT = not args.plain
    globals()["BARGE_MODE"] = args.barge
    return run(args.model)


if __name__ == "__main__":
    raise SystemExit(main())
