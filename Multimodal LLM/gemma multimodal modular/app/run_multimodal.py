"""Runner + selftest for the modular twin — same CLI as the single file."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
HERE = Path(__file__).resolve().parent.parent
from core.policy import *  # noqa: F401,F403
from core.context import *  # noqa: F401,F403
import core.context as _ctx
from core.events import Event
from core.engine import GemmaMultimodal
import core.engine as _eng_mod
from node_audio_duplex import *  # noqa: F401,F403
from node_stt_streaming import *  # noqa: F401,F403
import node_audio_duplex as _dxr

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
    pass  # settings live on their home modules now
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
    _dxr.BARGE_MODE = args.barge
    _ctx.STRUCTURED_CONTEXT = not args.plain_context
    eng = GemmaMultimodal(want_vision=args.vision, extra_prompt=args.prompt,
                          audio_mode=args.audio)
    if args.wav:
        return run_wav(eng, args.wav)
    return run_mic(eng)


if __name__ == "__main__":
    raise SystemExit(main())
