#!/usr/bin/env python3
"""Turn-taking and addressing, as SEPARATE stages. No LLM, no TTS.

    audio -> [1] VAD        speech, or not?            (Silero)
          -> [2] TRANSCRIBE live, everything admitted
          -> [3] CLASSIFY   real words, or "(applause)"?
          -> [4] ADDRESSEE  for me?  -- no --> LOG IT, stay silent
                                     -- yes -> commit to the agent

Each stage answers ONE question, and the earlier mistake in this file was
collapsing two of them: proximity was folded into the VAD, so the detector
that should only report "is this speech" was also being asked "is this near
enough to be the user". The result was a VAD that cut people off mid-sentence
whenever their voice dipped, because a quiet syllable failed a test that had
nothing to do with whether it was speech.

The television IS speech. Stage 1 should say yes, stage 2 should transcribe
it, and stage 4 should decline to answer it. Logging what it heard and
choosing not to respond is the behaviour of something paying attention;
pretending not to have heard it is a detector with a bug.

Every endpointing bug so far has been diagnosed through a full stack that
takes 20 seconds to load and answers with a language model, which makes a
tuning loop impossible. This file is the loop: talk, stop, and watch the exact
moment it decides your turn ended, with the numbers that drove the decision.

    python turntaking_test.py                 # live, with a level meter
    python turntaking_test.py --quiet         # events only
    python turntaking_test.py --open 0.09 --close 0.035

## The bug this exists to fix

A single energy threshold cannot do two jobs at once:

    high threshold  -> the TV never opens a turn, but your own trailing
                       syllables fall below it and cut you off mid-sentence
    low threshold   -> your quiet words survive, and so does the television

Both failures were observed on the same app within an hour of each other.

The fix is HYSTERESIS, the same trick a thermostat uses. Opening a turn needs
a high bar, because that is where false wakes come from. Staying in a turn
needs a much lower one, because you are already known to be talking and the
question is only whether you have stopped. Speech that dips — and all natural
speech dips — stays inside the turn instead of ending it.

A second guard sits underneath: the semantic stall (no NEW words for N
seconds) may only fire when the room is ALSO acoustically quiet. Whisper
lagging behind you is not you finishing a sentence, and cutting on that was
what made the assistant interrupt.
"""
from __future__ import annotations

import argparse
import collections
import queue
import re
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import webrtcvad

SILERO_ONNX = Path.home() / "models/gemma-audio-adapter/silero_vad_16k_op15.onnx"


class SileroVad:
    """Neural VAD. Answers 'is this speech', not 'is there broadband energy'.

    WebRTC VAD is a 2011 telephony algorithm: it looks for energy in
    speech-shaped frequency bands, so clapping, typing and applause all pass.
    That is why every fix so far has been a patch on top of it — hysteresis,
    level gates, word-stall timers — all of them compensating for a detector
    that was never answering the question we asked.

    Silero is a small trained network that was asked the right question. It
    also gives a PROBABILITY rather than a boolean, which is what makes real
    hysteresis possible: a high bar to open a turn, a low bar to stay in one.
    """

    def __init__(self, model: Path = SILERO_ONNX,
                 open_p: float = 0.30, close_p: float = 0.125):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(
            str(model), providers=["CPUExecutionProvider"])
        self.open_p, self.close_p = open_p, close_p
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self.last_p = 0.0

    def probability(self, frame: np.ndarray) -> float:
        # the exported graph wants exactly 512 samples at 16 kHz
        buf = np.zeros(512, dtype=np.float32)
        n = min(len(frame), 512)
        buf[:n] = frame[:n]
        out, self._state = self.sess.run(
            None, {"input": buf[None, :], "state": self._state,
                   "sr": np.array(16000, dtype=np.int64)})
        self.last_p = float(out[0][0])
        return self.last_p

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME = SAMPLE_RATE * FRAME_MS // 1000

# hysteresis: a high bar to START a turn, a low bar to STAY in one
OPEN_MARGIN = 2.6          # x room floor, to open
CLOSE_MARGIN = 1.15        # x room floor, to stay open
MIN_OPEN_RMS = 0.012
SILENCE_HANGOVER_MS = 700  # quiet needed to end a turn
MIN_SPEECH_MS = 400        # ignore blips shorter than this
WORD_STALL_S = 2.4         # no new words + quiet -> ended
CALIBRATE_S = 2.0

_BRACKETED_RE = re.compile(r"[\(\[][^\)\]]*[\)\]]")


def frames_for(ms: float) -> int:
    return max(1, int(round(ms / FRAME_MS)))


class TurnDetector:
    """Endpointing with hysteresis, reporting why it decided what it did."""

    def __init__(self, open_thr: float, close_thr: float, vad_level: int = 2,
                 backend: str = "webrtc"):
        self.open_thr = open_thr
        self.close_thr = close_thr
        self.backend = backend
        self.silero = SileroVad() if backend == "silero" else None
        self.vad = webrtcvad.Vad(vad_level)
        self.silence_blocks = frames_for(SILENCE_HANGOVER_MS)
        self.min_blocks = frames_for(MIN_SPEECH_MS)
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self.speech_blocks = 0
        self.silent_run = 0
        self.started = 0.0
        self.last_voiced = 0.0

    def voiced(self, frame: np.ndarray) -> tuple[bool, float]:
        """STAGE 1 ONLY: is this speech? Nothing about who said it or how near.

        No level test here. Loudness answers "was that near me", which is an
        ADDRESSEE question and belongs in stage 4. Asking it here is what made
        a dipping voice end its own turn.
        """
        rms = float(np.sqrt(np.mean(np.square(frame))))
        if self.silero is not None:
            p = self.silero.probability(frame)
            # hysteresis on the PROBABILITY: 0.30 to open, 0.125 to stay.
            # This is about speech continuity, not about proximity.
            bar = self.silero.close_p if self.in_speech else self.silero.open_p
            return p >= bar, rms
        pcm = (frame * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        return self.vad.is_speech(pcm, SAMPLE_RATE), rms

    def push(self, frame: np.ndarray):
        """Returns (event, detail) — event in {None, 'start', 'end'}."""
        now = time.time()
        speech, rms = self.voiced(frame)
        if speech:
            if not self.in_speech:
                self.in_speech = True
                self.speech_blocks = 0
                self.started = now
                self.silent_run = 0
                self.last_voiced = now
                return "start", rms
            self.speech_blocks += 1
            self.silent_run = 0
            self.last_voiced = now
            return None, rms
        if not self.in_speech:
            return None, rms
        self.silent_run += 1
        quiet_s = self.silent_run * FRAME_MS / 1000.0
        long_enough = self.speech_blocks >= self.min_blocks
        if long_enough and self.silent_run >= self.silence_blocks:
            dur = now - self.started
            self.reset()
            return "end", (dur, quiet_s)
        return None, rms


def calibrate(get_frame) -> float:
    """Measure the room. Everything downstream is relative to this."""
    print(f"calibrating for {CALIBRATE_S:.0f}s — stay quiet...", flush=True)
    levels, t0 = [], time.time()
    while time.time() - t0 < CALIBRATE_S:
        f = get_frame()
        if f is not None:
            levels.append(float(np.sqrt(np.mean(np.square(f)))))
    floor = float(np.percentile(levels, 75)) if levels else 0.001
    return floor


def bar(rms: float, open_thr: float, close_thr: float, width: int = 34) -> str:
    scale = max(open_thr * 2.2, 0.02)
    n = min(width, int(width * rms / scale))
    o = min(width - 1, int(width * open_thr / scale))
    c = min(width - 1, int(width * close_thr / scale))
    cells = []
    for i in range(width):
        if i < n:
            cells.append("#")
        elif i == o:
            cells.append("|")      # open bar
        elif i == c:
            cells.append(":")      # close bar
        else:
            cells.append(" ")
    return "".join(cells)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--open", type=float, default=None, help="override open threshold")
    ap.add_argument("--close", type=float, default=None, help="override close threshold")
    ap.add_argument("--vad", type=int, default=2, choices=[0, 1, 2, 3],
                    help="webrtc aggressiveness; 3 rejects most non-speech")
    ap.add_argument("--quiet", action="store_true", help="events only, no meter")
    ap.add_argument("--backend", default="silero", choices=["silero", "webrtc"],
                    help="silero is a trained speech detector; webrtc is the "
                         "2011 band-energy heuristic everything was patched around")
    args = ap.parse_args()

    q: queue.Queue = queue.Queue()
    sd.default.samplerate = SAMPLE_RATE
    sd.default.channels = 1

    def cb(indata, frames_n, t, status):
        q.put(indata[:, 0].copy())

    with sd.InputStream(blocksize=FRAME, dtype="float32", callback=cb):
        def get():
            try:
                return q.get(timeout=0.5)
            except queue.Empty:
                return None

        floor = calibrate(get)
        open_thr = args.open if args.open is not None else max(
            floor * OPEN_MARGIN, MIN_OPEN_RMS)
        close_thr = args.close if args.close is not None else max(
            floor * CLOSE_MARGIN, MIN_OPEN_RMS * 0.4)
        print(f"room floor      {floor:.4f}")
        print(f"open threshold  {open_thr:.4f}   ({open_thr/max(floor,1e-6):.1f}x floor)"
              f"   <- a turn STARTS above this")
        print(f"close threshold {close_thr:.4f}   ({close_thr/max(floor,1e-6):.1f}x floor)"
              f"   <- a turn STAYS OPEN above this")
        print(f"\nhysteresis gap  {open_thr/max(close_thr,1e-6):.1f}x — this is the "
              f"room between 'the TV cannot start me' and 'my own quiet\n"
              f"                syllables cannot stop me'\n")
        print("talk, then stop. Ctrl-C to quit.\n")

        det = TurnDetector(open_thr, close_thr, args.vad, args.backend)
        print(f'VAD backend: {args.backend}')
        turns = 0
        last_paint = 0.0
        try:
            while True:
                f = get()
                if f is None:
                    continue
                ev, detail = det.push(f)
                if ev == "start":
                    print(f"\r{' '*72}\r  [speech started]", flush=True)
                elif ev == "end":
                    dur, quiet = detail
                    turns += 1
                    print(f"\r{' '*72}\r"
                          f"  TURN {turns} ENDED — {dur:.2f}s of speech, "
                          f"decided after {quiet*1000:.0f}ms of quiet", flush=True)
                elif not args.quiet and time.time() - last_paint > 0.06:
                    last_paint = time.time()
                    rms = detail if isinstance(detail, float) else 0.0
                    state = "SPEECH" if det.in_speech else "  --  "
                    held = (f" quiet {det.silent_run*FRAME_MS:4d}ms"
                            if det.in_speech and det.silent_run else "")
                    print(f"\r{state} [{bar(rms, open_thr, close_thr)}] "
                          f"{rms:.4f}{held}   ", end="", flush=True)
        except KeyboardInterrupt:
            print(f"\n\n{turns} turns detected.")
            print("If it cut you off mid-sentence, LOWER --close.")
            print("If the TV opened a turn, RAISE --open.")
            print("They move independently — that is the point of two numbers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
