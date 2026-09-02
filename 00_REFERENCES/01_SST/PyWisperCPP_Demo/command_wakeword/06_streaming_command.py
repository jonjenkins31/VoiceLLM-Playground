#!/usr/bin/env python3
"""Streaming command — the monotonic streaming engine + wake labels on commits.

The benchmark that forced this file: every prior "streaming" demo in this
folder either re-decoded its whole accumulating buffer (3.7x the decode work,
thrown away until the last pass) or slid a fixed window (3.2x, with a
stitching problem at every seam), or chunked on a timer (1.0x but 28% of
segments cut mid-sentence). Streaming by re-doing turn-based work in the
background is not streaming — it is turn-based with extra steps.

This one is MONOTONIC: audio is decoded in one growing pass, sentences are
committed permanently the moment they survive the stability rule (identical
across consecutive passes), committed audio is TRIMMED from the buffer so it
is never decoded again, and nothing printed ever changes. The engine is the
production incremental transcriber measured in
`Voice LLm production/tests/results/jfk_2026-08-20` — vendored, not imported.

    [ we choose to go to the moon in this decade ]      <- printed once, final
    …and do the other things ▌                          <- pending tail, dim

STATUS (2026-08-31, final): the SPECIALIST, not the default —
`../stt_turnbased/01_turnbased_transcript.py` beats it on WER everywhere
(clean +0.9, conversational +5.5, long-period prose +29 — that last class
fails architecturally: overlapping decodes never converge, so the stability
rule has nothing to trust; five fixes measured and reverted, see README).
What it alone provides: MONOTONIC MID-TURN COMMITS — stable text while the
speaker is still talking (~0.9–1.7 s word-to-commit, ~2x decode work). That
is the cascaded-full-duplex ingredient (DUPLEX.md), and the intended use:

    from importlib import util  # or copy the classes — one file per app
    eng = IncrementalTranscriber(model)       # feed() 30 ms frames
    gov = StreamGovernor()                    # observe() + action() per frame
    # decode_pass()/flush() return COMMITTED sentences: safe to hand an LLM
    # mid-turn — they will never be rewritten. This is the PoC seam for the
    # full-duplex LLM: consume commits as they arrive, never the pending tail.

COMMAND LAYER (the only divergence from stt_streaming/01, the base — re-vendor
from it when the base improves): every COMMITTED sentence is checked for a
wake phrase and labeled CMD as it prints. Only commits are labeled, never the
pending tail, so a CMD label, once shown, never retracts. That is the point
of building on this engine: a wake hit mid-turn is already safe to act on.

    python 06_streaming_command.py                # live microphone
    python 06_streaming_command.py --wav f.wav    # offline benchmark feed
    python 06_streaming_command.py --selftest     # commit + wake rules, no model
"""
from __future__ import annotations

import argparse
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ═════════════════════════════════════════════════════════════════════════
# section: incremental engine — VENDORED from production
# voice_quasi_fullduplex.py (origin of the jfk_2026-08-20 measurements).
# A COPY, not an import — one file per app; re-vendor to update.
# ═════════════════════════════════════════════════════════════════════════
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
        # STRUCTURED SEAM (2026-09-01, default-on): fires with the audio span
        # whose words just committed — at trim time the cut chunk IS that
        # audio. Streaming has no endpointed turn to annotate; this is where
        # speaker/prosody context attaches.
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
# section: wake/command layer — the ONLY divergence from the base pipeline
# (vendored from 04_turnbased_command_transcript.py — same matcher everywhere)
# ═══════════════════════════════════════════════════════════════════════════
from difflib import SequenceMatcher

WAKE_PREFIXES = ("ok", "okay", "hey", "yo", "hi")
WAKE_NAMES = ("whisper", "jaeger", "assistant", "computer", "google",
              "siri", "alexa", "jarvis", "gemini", "claude")
WAKE_MATCH_THRESHOLD = 0.78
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
        if ps >= WAKE_MATCH_THRESHOLD and ns >= WAKE_MATCH_THRESHOLD:
            pre = max(WAKE_PREFIXES, key=lambda x: SequenceMatcher(None, a, x).ratio())
            nam = max(WAKE_NAMES, key=lambda x: SequenceMatcher(None, b, x).ratio())
            st = text.index(toks[i])
            en = text.index(toks[i + 1], st) + len(toks[i + 1])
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


def label_commit(s_: str) -> str:
    """Label one COMMITTED sentence — commits never rewrite, so labels never do."""
    hit = match_wake_span(s_)
    if hit is None:
        return f"[ {s_} ]"
    phrase, score, _span = hit
    return f"[ CMD {s_} ]  <- {phrase} {score:.2f}"


# ═══════════════════════════════════════════════════════════════════════════
# section: structured context — BAKED IN (2026-09-01). Streaming has no
# gift-wrapped units, so speaker context is part of the pipeline, not an
# addon. v2 fingerprint vendored from the turn family (pitch-first weighted
# distance — v1 cosine never split anyone, measured live).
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
    def fingerprint(audio):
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
        return v, {"pitch_hz": round(p_med, 1),
                   "energy_db": round(20 * float(np.log10(
                       np.sqrt((x ** 2).mean()) + 1e-9)), 1)}

    @classmethod
    def _dist(cls, a, b) -> float:
        z = (a - b) / cls._FP_SCALE
        return float(np.sqrt(float((cls._FP_W * z * z).sum())
                     / float(cls._FP_W.sum())))

    def label(self, audio) -> dict:
        v, pros = self.fingerprint(audio)
        if not self.centroids:
            self.centroids.append(v); self.counts.append(1)
            self.last = {"speaker": 1, "conf": 1.0, **pros}
            return self.last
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


def commit_with_label(s_: str, label: dict | None):
    """The verdict line with the structured prefix — 04/05's context, inline
    because streaming commits arrive too fast for a row per sentence."""
    from rich.text import Text
    line = Text()
    if label:
        line.append(f"S{label['speaker']}·{label['conf']:.0%} "
                    f"{label['pitch_hz']:.0f}Hz ", style="dim")
    line.append_text(render_commit(s_))
    return line


def render_commit(text: str):
    """04/05's verdict line for one COMMITTED sentence — commits never
    rewrite, so neither does the verdict."""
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
    """Newest lines that fit the budget, oldest-first — the newest commit
    must never scroll out of sight (same rule as the turn-based family)."""
    tail: list = []
    for block in reversed(blocks):
        lines = block.plain.count("\n") + 1
        if tail and budget_lines - lines < 0:
            break
        budget_lines -= lines
        tail.append(block)
    tail.reverse()
    return tail


def run_mic(model_name: str) -> int:
    import sounddevice as sd
    from pywhispercpp.model import Model
    from rich.console import Console, Group
    from rich.live import Live
    from rich.panel import Panel
    from rich.text import Text

    console = Console(highlight=False)
    console.print(f"[dim]loading Whisper {model_name}…[/]")
    model = Model(model_name, print_realtime=False, print_progress=False)
    model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")
    eng = IncrementalTranscriber(model)
    ann = StreamAnnotator()
    eng.on_commit_audio = ann.label
    anchor = DriftAnchor()
    q: queue.Queue = queue.Queue()

    lines: list = []
    state = {"n": 0, "pending": ""}

    def render():
        # CLI aligned with the full-duplex app: what is FINAL sits apart
        # from what is still FORMING, and only the final part gets verdicts
        budget = max(4, console.size.height - 12)
        tail = tail_blocks(lines, budget)
        committed = Group(*tail) if tail else Text(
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
        hdr = Text()
        hdr.append("STREAMING COMMAND", style="bold yellow")
        hdr.append(f" · {model_name} · monotonic — committed text never "
                   "rewritten", style="dim")
        return Group(
            Panel(hdr, border_style="cyan"),
            Panel(committed,
                  title=f"COMMITTED · {state['n']} sentences" + shown,
                  border_style="green"),
            Panel(pend, title="FORMING NOW", border_style="yellow"),
            Panel(Text("Ctrl-C to quit", style="dim"), border_style="dim"),
        )

    gov = StreamGovernor()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                        blocksize=SAMPLE_RATE * 30 // 1000,
                        callback=lambda ind, f, t, s: q.put(ind[:, 0].copy())), \
            Live(render(), console=console, refresh_per_second=8,
                 vertical_overflow="crop") as live:
        try:
            while True:
                try:
                    fr = q.get(timeout=0.2)
                    eng.feed(fr)
                    gov.observe(fr)
                except queue.Empty:
                    pass
                _now = time.monotonic()
                try:
                    _buf = float(eng.buffer_seconds)
                except TypeError:
                    _buf = float(eng.buffer_seconds())
                act = gov.action(_now, eng.undecoded_seconds,
                                 bool(eng.display_text()), buffer_s=_buf)
                if act == "wait" and anchor.should_flush(eng, _now):
                    act = "flush"        # drift anchor: break the long buffer
                if act != "wait":
                    if act == "flush":
                        # pause-commit: take the tail, then DROP the buffered
                        # audio. flush() alone was built for end-of-turn with
                        # the caller resetting; without this line the same
                        # audio re-decoded forever (measured: one sentence
                        # committed 631 times at 100x work-ratio)
                        commits = eng.flush()
                        eng.reset_audio()
                        anchor.reset()
                    else:
                        commits = eng.decode_pass()
                    gov.note_commits(len(commits), _now)
                    for s_ in commits:
                        lines.append(commit_with_label(s_, ann.last))
                        state["n"] += 1
                    state["pending"] = eng.display_text()
                    live.update(render())
        except KeyboardInterrupt:
            for s_ in eng.flush():
                lines.append(commit_with_label(s_, ann.last))
                state["n"] += 1
            state["pending"] = ""
            live.update(render())
    console.print(f"\n[dim]{state['n']} sentences committed — none ever "
                  "rewritten.[/]")
    return 0


def run_wav(model_name: str, path: Path, seconds: float) -> int:
    """Offline benchmark: same engine, file-fed, with honest accounting."""
    import soundfile as sf
    from pywhispercpp.model import Model

    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav[:, 0]
    if sr != SAMPLE_RATE:
        idx = np.linspace(0, len(wav) - 1, int(len(wav) * SAMPLE_RATE / sr))
        wav = wav[idx.astype(int)]
    audio = wav[:int(SAMPLE_RATE * seconds)].astype(np.float32)

    model = Model(model_name, print_realtime=False, print_progress=False)
    model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en")

    # count every second the decoder actually chews — the waste metric
    decoded_s = {"n": 0.0}
    real = model.transcribe
    def counting(a, **kw):
        decoded_s["n"] += len(a) / SAMPLE_RATE
        return real(a, **kw)
    model.transcribe = counting

    eng = IncrementalTranscriber(model)
    commits: list[tuple[str, float]] = []      # (sentence, audio-time committed)
    frame = SAMPLE_RATE * 30 // 1000
    gov = StreamGovernor()
    fed = 0
    t0 = time.perf_counter()
    for i in range(0, len(audio) - frame, frame):
        fr = audio[i:i + frame]
        eng.feed(fr)
        gov.observe(fr)
        fed = i + frame
        sim_now = fed / SAMPLE_RATE          # audio clock, not wall clock
        try:
            _buf = float(eng.buffer_seconds)
        except TypeError:
            _buf = float(eng.buffer_seconds())
        act = gov.action(sim_now, eng.undecoded_seconds,
                         bool(eng.display_text()), buffer_s=_buf)
        if act != "wait":
            if act == "flush":
                got = eng.flush()
                eng.reset_audio()          # pause-commit drops the buffer
            else:
                got = eng.decode_pass()
            gov.note_commits(len(got), sim_now)
            commits += [(s, sim_now) for s in got]
    commits += [(s, len(audio) / SAMPLE_RATE) for s in eng.flush()]
    wall = time.perf_counter() - t0

    dur = len(audio) / SAMPLE_RATE
    segs = [s for s, _ in commits]
    mid = sum(1 for s in segs if s and s[-1] not in ".!?…\"'") / max(1, len(segs))
    print(f"sentences={len(segs)} midcut={mid:.0%} "
          f"work-ratio={decoded_s['n']/dur:.2f}x wall={wall:.1f}s "
          f"({wall/dur:.2f}x realtime)")
    print("TRANSCRIPT:", " ".join(segs))
    for s_ in segs:
        hit = match_wake_span(s_)
        if hit:
            print(f"COMMAND: {s_}  ({hit[0]} {hit[1]:.2f})")
    return 0


def selftest() -> int:
    """The commit rules — monotonic by construction, no model needed."""
    checks = []
    ok = lambda c, w: checks.append((bool(c), w))

    c = SentenceCommitter(stable_passes=2)
    ok(c.update("we choose to go") == [],
       "one sighting commits nothing (stability needs two passes)")
    ok(c.update("we choose to go to the moon.") == [],
       "a CHANGED transcript resets stability — no commit from churn")
    ok(c.update("we choose to go to the moon.") == ["we choose to go to the moon."],
       "the same sentence twice in a row commits it")
    ok(c.update("we choose to go to the moon. and do the other") == [],
       "already-committed text never re-commits; the tail stays pending")
    ok(c.pending("we choose to go to the moon. and do the other")
       .strip().startswith("and do"), "pending shows exactly the uncommitted tail")
    tail = c.flush()
    ok(tail and "other" in tail[-1], "flush commits the tail exactly once")
    ok(c.flush() == [], "double flush emits nothing — monotonic")

    ok(compact("a  a b   b") == compact("a a b b"), "compact is whitespace-stable")
    ok(split_sentences("One. Two? Three")[:2] == ["One.", "Two?"],
       "sentences split on terminal punctuation")

    ok(match_wake_span("we choose to go to the moon.") is None,
       "ordinary speech never labels as a command")
    hit = match_wake_span("hey jaeger set a timer for five minutes.")
    ok(hit and hit[0] == "hey jaeger", "wake phrase found in a committed sentence")
    ok(match_wake_span("okay yeager lights on.") is not None,
       "misheard name rescued (yeager -> jaeger)")
    ok(label_commit("hello there.").startswith("[ hello"),
       "unaddressed commit prints plain — no false CMD")
    ok(label_commit("hey jaeger stop.").startswith("[ CMD"),
       "addressed commit prints the CMD label")

    ok(render_commit("hey jaeger stop.").plain.startswith("Command:")
       and render_commit("hello there.").plain.startswith("Ignored (no wake):"),
       "committed sentences render 04/05's verdict lines")
    from rich.text import Text as _T
    many = [_T("x") for _ in range(30)]
    t = tail_blocks(many, 8)
    ok(len(t) == 8 and t[-1] is many[-1],
       "the newest commit never scrolls out of sight")

    # structured-by-default: speaker context on the commit seam
    def _voice(f0, gain=0.08, secs=1.5):
        t = np.arange(int(16000 * secs)) / 16000
        sig = sum(a * np.sin(2 * np.pi * f0 * k * t)
                  for k, a in [(1, 1.0), (2, 0.5), (3, 0.25)])
        return (gain * sig / 1.75 * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
                ).astype(np.float32)
    ann = StreamAnnotator()
    a1 = ann.label(_voice(125))
    a2 = ann.label(_voice(210))
    a3 = ann.label(_voice(125, gain=0.28))
    ok(a1["speaker"] == 1 and a2["speaker"] == 2 and a3["speaker"] == 1,
       "commit spans cluster by voice — gain-invariant, live-gap tested")
    ok(commit_with_label("hey jaeger stop.", a2).plain.startswith("S2·"),
       "verdict lines carry the speaker prefix by default")
    import types as _types
    class _Stub:
        def transcribe(self, audio, **kw):
            t1 = int(len(audio) / 16000 * 100)
            return [_types.SimpleNamespace(text="hello world.", t0=0, t1=t1)]
    eng = IncrementalTranscriber(_Stub())
    got = []
    eng.on_commit_audio = got.append
    eng.feed(_voice(125, secs=2.0))
    ok(eng.flush() == ["hello world."] and len(got) == 1,
       "the commit-audio seam delivers the committed span to the annotator")

    class _FakeEng:
        sample_rate = 16000
        def __init__(self, buf):
            self._buf = buf
            self._lock = threading.Lock()
    da = DriftAnchor()
    fires = [da.should_flush(_FakeEng(_voice(125, secs=7.0)), t)
             for t in np.arange(0.0, 4.0, 0.6)]
    ok(not any(fires), "one steady voice, long buffer — drift never fires")
    da = DriftAnchor()
    mix = np.concatenate([_voice(125, secs=3.5), _voice(210, secs=3.5)])
    fires = [da.should_flush(_FakeEng(mix), t) for t in np.arange(0.0, 4.0, 0.6)]
    ok(any(fires), "a drifted 7 s buffer fires — the measured 576 rescue")
    da = DriftAnchor()
    short = np.concatenate([_voice(125, secs=2.0), _voice(210, secs=2.0)])
    fires = [da.should_flush(_FakeEng(short), t) for t in np.arange(0.0, 4.0, 0.6)]
    ok(not any(fires), "under 6 s the anchor holds — the discriminator")

    ok(match_wake_span("Whisper, what are you doing?") is not None,
       "bare name in address position wakes (live 2026-09-01)")
    ok(match_wake_span("i think the whisper model is nice") is None,
       "a wake name mid-sentence never wakes")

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
    print(f"\n{len(checks)-bad}/{len(checks)} commit-rule checks passed")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--wav", type=Path)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.wav:
        return run_wav(args.model, args.wav, args.seconds)
    return run_mic(args.model)


if __name__ == "__main__":
    raise SystemExit(main())
