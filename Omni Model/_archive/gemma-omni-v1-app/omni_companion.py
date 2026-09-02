#!/usr/bin/env python3
"""GemmaOmni companion — always on, addressed on purpose, half or full duplex.

The same product as the Voice-LLM apps, built on an end-to-end neural path
instead of a cascade:

    cascade      mic -> VAD -> Whisper DECODER -> text -> LLM -> TTS
    GemmaOmni    mic -> Whisper ENCODER -> our adapter -> Gemma -> TTS

The turn-taking POLICY is deliberately identical and imported from
`core/turn_policy.py`, which was lifted from the shipped voice companion. That
app has a regression suite and a real-room measurement behind it; reimplementing
its rules here would only reproduce its bugs. What changes is the EVIDENCE
available to those rules.

## What the neural path can do that a cascade cannot

The adapter emits per-frame perception heads alongside the embeddings Gemma
reads, from ONE forward pass over the encoder states:

    overlap        someone is talking over me          F1 81.4% on real AMI
    turn_end       this utterance is completing        F1 43.8%  -- too weak
    speaker_id     which of the voices is this         untrained
    directed       this was aimed at a device          untrained

Only `overlap` is wired to make a decision, because only `overlap` has been
measured on real multi-party audio. The rest are computed and displayed so
their quality can be judged in situ, but the rules decide. A head that has not
earned a decision does not get one.

Barge-in is where this genuinely beats the cascade. The agent knows its own
playback sample-for-sample, so `self_speech` is a lookup rather than an
inference: "someone interrupted me" is separable from "that is my own voice"
WITHOUT acoustic echo cancellation, which is the component the full-duplex
cascade apps depend on and which their own logs show failing in rooms.

## Modes

    --mode half   the microphone is CLOSED while speaking. Echo cannot cause
                  self-interruption because there is nothing to hear. This is
                  the reliable default, matching voice_companion_sequential.
    --mode full   the microphone stays OPEN. Barge-in is possible; the
                  overlap head plus the self-speech flag decide whether the
                  voice in the room is someone else or us.

    python app/omni_companion.py --mode half
    python app/omni_companion.py --mode full
    python app/omni_companion.py --selftest        # no mic, no models
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))

import turn_policy as P  # noqa: E402

SR = 16000
FRAME = SR * P.FRAME_MS // 1000
HEAD_HZ = 25.0                      # perception-head frame rate


# ─────────────────────────────────────────────────────────── turn detection
class TurnDetector:
    """Silero + hysteresis + completeness. Identical policy to the voice apps.

    The `turn_end` head could replace the completeness rule here, and that is
    the intended end state — but at F1 43.8% it is worse than the rule, so it
    is computed for display and not consulted. Wiring it now would trade a
    measured mechanism for an unmeasured one.
    """

    def __init__(self) -> None:
        self.vad = P.SileroVad()
        self.hang = max(1, P.SILENCE_HANGOVER_MS // P.FRAME_MS)
        self.min_blocks = max(1, P.MIN_SPEECH_MS // P.FRAME_MS)
        self.hard_blocks = max(1, P.HARD_MAX_SPEECH_MS // P.FRAME_MS)
        self.sentence_end_blocks = max(2, 350 // P.FRAME_MS)
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self.frames: list[np.ndarray] = []
        self.voiced = self.silent = 0
        self.started_at = 0.0

    def push(self, frame: np.ndarray, transcript: str = ""):
        """Return (event, audio) with event in {None,'start','end'}."""
        p = self.vad.probability(frame)
        bar = P.SILERO_CLOSE_P if self.in_speech else P.SILERO_OPEN_P
        speech = p >= bar
        if speech:
            if not self.in_speech:
                self.in_speech = True
                self.started_at = time.time()
                self.frames, self.voiced, self.silent = [], 0, 0
                self.frames.append(frame)
                self.voiced += 1
                return "start", None
            self.frames.append(frame)
            self.voiced += 1
            self.silent = 0
            return None, None
        if not self.in_speech:
            return None, None
        self.frames.append(frame)
        self.silent += 1
        complete = P.looks_complete(transcript)
        long_enough = self.voiced >= self.min_blocks
        done = long_enough and (
            self.silent >= self.hang
            or (complete and self.silent >= self.sentence_end_blocks)
            or len(self.frames) >= self.hard_blocks)
        if done:
            audio = np.concatenate(self.frames)
            self.reset()
            return "end", audio
        return None, None


# ─────────────────────────────────────────────────────────────── the agent
class OmniCompanion:
    def __init__(self, node_id: str, mode: str, speak: bool = True,
                 bargein_threshold: float = 1.0) -> None:
        from node_registry import discover, load_factory, verify_weights
        node = discover(ROOT / "nodes")[node_id]
        verify_weights(node)
        print(f"loading {node_id} …", flush=True)
        mod = load_factory(node).__globals__
        self.transcriber = mod["build"](model_path=None)
        self.transcriber.prepare_worker()
        self.heads = mod["load_adapter_only"]()
        self.front = self.transcriber.front_end
        self.mode = mode
        self.bargein_threshold = bargein_threshold
        self.detector = TurnDetector()
        self.state = "WAKE"
        self.turns = 0
        self.deadline = 0.0
        self.agent_asked = False
        self.interrupt = threading.Event()
        self.speaking = threading.Event()
        self.speaker = None
        if speak:
            from kokoro import KPipeline
            self.speaker = KPipeline(lang_code="a")

    # -- perception ---------------------------------------------------------
    def perceive(self, pcm: np.ndarray, self_speech=None) -> dict:
        """All four heads from one forward pass the transcript path also needs."""
        import mlx.core as mx
        states = self.front(pcm)
        _, logits = self.heads.perceive(mx.array(np.asarray(states)),
                                        self_speech=self_speech)
        return {k: np.array(v) for k, v in logits.items()}

    def transcribe(self, pcm: np.ndarray, instruction: str) -> str:
        t = self.transcriber
        import mlx_audio_streaming as mas
        rendered = t.tokenizer.apply_chat_template(
            [{"role": "user", "content": mas.AUDIO_MARKER + instruction}],
            tokenize=False, add_generation_prompt=True)
        pre, suf = rendered.split(mas.AUDIO_MARKER, 1)
        t.prefix_ids = t.tokenizer.encode(pre, add_special_tokens=False)
        t.suffix_ids = t.tokenizer.encode(suf, add_special_tokens=False)
        t.max_tokens = max(24, min(256, int(len(pcm) / SR * 12) + 24))
        text, _ = t.transcribe(pcm)
        return text.strip()

    # -- output -------------------------------------------------------------
    def say(self, text: str) -> None:
        if self.speaker is None or not text:
            return
        import sounddevice as sd
        chunks = [np.asarray(r.audio, np.float32)
                  for r in self.speaker(text, voice="af_heart")]
        audio = np.concatenate(chunks)
        self.speaking.set()
        try:
            sd.play(audio, 24000)
            while sd.get_stream().active:
                if self.interrupt.is_set():
                    sd.stop()
                    print("  [barge-in — stopped]", flush=True)
                    break
                time.sleep(0.01)
        finally:
            self.speaking.clear()

    # -- the five stages ----------------------------------------------------
    def handle(self, pcm: np.ndarray, started_at: float) -> None:
        heard = self.transcribe(pcm, "Transcribe the audio exactly. "
                                     "Reply with the transcript only.")
        if not heard:
            return
        # 2. CATEGORISE — Whisper labels non-speech honestly; it is not a turn
        if P.is_non_speech(heard):
            print(f"  environment: {heard[:56]}", flush=True)
            return
        # 4. CONTEXT — wake phrase, or already mid-conversation
        was_followup = P.turn_started_in_followup(started_at, self.deadline)
        hit = P._match_wake(heard)
        if hit is not None:
            wake, command = hit
            self.turns = 0
        elif was_followup:
            wake, command = None, heard
        else:
            print(f"  overheard (not addressed): {heard[:52]}", flush=True)
            return
        self.deadline = 0.0
        if not command:                      # wake with nothing after it
            print(f"  [{wake}] listening…", flush=True)
            self.state = "FOLLOWUP"
            self.turns = 0
            self.deadline = time.time() + P.followup_window(turns=1)
            return
        # 5. RESPOND — closure first, and without spending a generation on it
        print(f"  You: {P.committed_user_text(heard, command)}", flush=True)
        if P.closes_conversation(command):
            self.state = "WAKE"
            self.turns = 0
            self.deadline = 0.0
            self.agent_asked = False
            print("  Agent: Goodbye.", flush=True)
            self.say("Goodbye.")
            return
        t0 = time.perf_counter()
        reply = self.transcribe(pcm, "Answer in one short sentence.")
        print(f"  Agent ({(time.perf_counter()-t0)*1000:.0f} ms): {reply}",
              flush=True)
        self.turns += 1
        self.agent_asked = P.agent_asked_question(reply)
        self.interrupt.clear()
        self.say(reply)
        self.state = "FOLLOWUP"
        self.deadline = time.time() + P.followup_window(
            turns=self.turns, agent_asked=self.agent_asked)

    # -- the loop -----------------------------------------------------------
    def run(self) -> int:
        import sounddevice as sd
        q: queue.Queue = queue.Queue()

        def cb(indata, n, t, status):
            q.put(indata[:, 0].copy())

        print(f"\nlistening — {self.mode} duplex. Ctrl-C to stop.\n", flush=True)
        with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                            blocksize=FRAME, callback=cb):
            while True:
                frame = q.get()
                # HALF DUPLEX: the mic is closed while we speak, so echo
                # cannot be mistaken for a user. Nothing to cancel, nothing
                # to misjudge — the reason this mode is the reliable default.
                if self.mode == "half" and self.speaking.is_set():
                    continue
                if self.mode == "full" and self.speaking.is_set():
                    self._maybe_barge(frame)
                event, audio = self.detector.push(frame)
                if event == "end" and audio is not None:
                    self.handle(audio, self.detector.started_at or time.time())

    def _maybe_barge(self, frame: np.ndarray) -> None:
        """FULL DUPLEX barge-in, without acoustic echo cancellation.

        We know our own playback exactly, so `self_speech` is a lookup, not an
        inference. The overlap head then answers the only question that
        matters — is there a SECOND voice — and it is the one head measured on
        real multi-party audio (F1 81.4% on AMI).
        """
        self._barge_buf = getattr(self, "_barge_buf", [])
        self._barge_buf.append(frame)
        if len(self._barge_buf) < 20:                # ~600 ms of context
            return
        pcm = np.concatenate(self._barge_buf[-20:])
        n = max(1, int(len(pcm) / SR * HEAD_HZ))
        try:
            lg = self.perceive(pcm, self_speech=np.ones(n))
        except Exception:
            return
        ov = lg.get("overlap")
        if ov is not None and float(np.max(ov)) > self.bargein_threshold:
            self.interrupt.set()


def _selftest() -> int:
    """No mic, no models: the policy and the endpoint decision."""
    det_ok = True
    assert P.find_wake("hey jaeger what time is it")[0]
    assert not P.find_wake("the computer crashed")[0]
    assert P.closes_conversation("bye")
    assert not P.closes_conversation("by the way one more thing")
    assert (P.followup_window(1, False), P.followup_window(1, True),
            P.followup_window(4, False), P.followup_window(4, True)) == \
           (15.0, 27.0, 36.0, 45.0)
    assert P.is_non_speech("(clapping)") and not P.is_non_speech("what time is it")
    assert P.looks_complete("what time is it")
    assert not P.looks_complete("I was thinking about")
    print("policy matches the shipped voice app on every case")

    # REAL speech, not synthetic. Gaussian noise is the correct thing for
    # Silero to reject — an earlier version of this test fed it white noise,
    # called it speech, and failed. The VAD was right and the test was wrong.
    import soundfile as sf
    wav = Path.home()/"GITHUB/jaeger_agent_omni/research/cases12/q03.wav"
    if not wav.is_file():
        print("no reference speech available — skipping detector checks")
        print("\nSELFTEST PASS (policy only)")
        return 0
    speech, sr = sf.read(wav, dtype="float32")
    if speech.ndim > 1:
        speech = speech[:, 0]

    d = TurnDetector()
    quiet = lambda: np.zeros(FRAME, np.float32)
    # feed the WHOLE utterance: a turn cannot end before MIN_SPEECH_MS of
    # sustained voice, so stopping at the first "start" leaves the detector
    # below its own minimum and nothing can ever close it.
    started = False
    for i in range(0, len(speech) - FRAME, FRAME):
        ev, _ = d.push(speech[i:i + FRAME])
        started = started or ev == "start"
    assert started, "detector never opened a turn on real speech"
    assert d.in_speech, "turn closed while speech was still playing"
    ended = None
    for i in range(120):
        ev, audio = d.push(quiet(), transcript="I was thinking about")
        if ev == "end":
            ended = (i + 1) * P.FRAME_MS
            break
    assert ended is not None and ended >= P.SILENCE_HANGOVER_MS, \
        f"mid-clause turn ended too early: {ended}ms"
    print(f"mid-clause pause held the turn open for {ended} ms "
          f"(hangover {P.SILENCE_HANGOVER_MS} ms)")
    print("\nSELFTEST PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", default="half", choices=["half", "full"])
    ap.add_argument("--node", default="stock-whisper-medium-stream-bargein-93h")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--bargein-threshold", type=float, default=1.0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    agent = OmniCompanion(args.node, args.mode, speak=not args.no_tts,
                          bargein_threshold=args.bargein_threshold)
    try:
        return agent.run()
    except KeyboardInterrupt:
        print("\nstopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
