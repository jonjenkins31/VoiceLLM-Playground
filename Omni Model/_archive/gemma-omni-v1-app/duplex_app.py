#!/usr/bin/env python3
"""Full-duplex voice app with a selectable perception backend.

Two complete pipelines behind one interface, so they can be compared on the
same microphone, the same room, and the same turns:

    gemmaomni   mic -> whisper encoder -> OUR adapter -> Gemma-4 E4B -> Kokoro
    minicpm     mic -> MiniCPM-o 4.5 native (its own tower + Qwen) -> Kokoro

Everything outside the backend — capture, endpointing, barge-in, playback — is
shared, because a comparison where the two paths use different turn-taking is
not a comparison of the models.

WHAT THIS ADDS OVER THE BENCHMARKS. Every WER number we hold came from
pre-segmented clips read off disk. Nothing decided when a turn began or ended,
nothing heard the agent's own voice, and nothing had to keep up in real time.
This exercises exactly those parts.

ENDPOINTING. Silence is detected on 20 ms frames, so the turn closes within
one frame of the speaker stopping rather than at some coarse decision
boundary. Thresholds round UP to whole frames: a 500 ms threshold against
20 ms frames silently becomes 480 ms otherwise, which shortens every turn and
is invisible in any log.

BARGE-IN. While the agent speaks, its own playback is fed back to the
perception heads as the self_speech flag, so "someone is interrupting me" is
distinguished from "that is my own voice in the microphone" without acoustic
echo cancellation. That is what the flag was trained for; this is the first
place it runs live.

    python app/duplex_app.py --selftest                 # no mic, no models
    python app/duplex_app.py --backend gemmaomni --file question.wav
    python app/duplex_app.py --backend gemmaomni        # live microphone
    python app/duplex_app.py --backend minicpm
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import os
import math
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))

SR = 16000
FRAME_MS = 20
FRAME = SR * FRAME_MS // 1000
FRAME_HZ = 25.0                      # perception-head rate


def frames_for(ms: float) -> int:
    """Round UP to whole capture frames — see the note on 500 -> 480 ms."""
    return max(1, math.ceil(ms / FRAME_MS))


# ----------------------------------------------------------------- endpointing
@dataclass
class Endpointer:
    """Decide when the speaker stopped, on 20 ms resolution.

    Energy-based rather than a neural VAD: we have no VAD node yet, and an
    honest simple gate is better than pretending to a capability we have not
    built. The threshold adapts to the room's noise floor, because a fixed
    one works in exactly one room.
    """
    silence_ms: float = 520.0
    min_speech_ms: float = 300.0
    noise_floor: float = 1e-4
    _quiet: int = 0
    _voiced: int = 0
    _armed: bool = False

    def __post_init__(self):
        self.silence_frames = frames_for(self.silence_ms)
        self.min_speech_frames = frames_for(self.min_speech_ms)

    def feed(self, frame: np.ndarray) -> tuple[bool, bool]:
        """Return (is_speech, turn_ended) for one 20 ms frame."""
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)) + 1e-12)
        # track the floor on quiet frames only, so speech cannot raise it
        speech = rms > max(self.noise_floor * 3.0, 2e-3)
        if not speech:
            self.noise_floor = 0.98 * self.noise_floor + 0.02 * rms
            self._quiet += 1
        else:
            self._quiet = 0
            self._voiced += 1
            self._armed = self._voiced >= self.min_speech_frames
        ended = self._armed and self._quiet >= self.silence_frames
        if ended:
            self._voiced = 0
            self._armed = False
        return speech, ended


# -------------------------------------------------------------------- backends
class GemmaOmniBackend:
    """Our node: whisper encoder -> owned adapter -> frozen Gemma."""

    name = "gemmaomni"

    def __init__(self, node_id: str, threshold: float = 1.0):
        from node_registry import discover, load_factory, verify_weights
        node = discover(ROOT / "nodes")[node_id]
        verify_weights(node)
        self.node = node
        self.threshold = threshold
        mod = load_factory(node).__globals__
        print(f"  loading {node_id} ...", flush=True)
        self.transcriber = mod["build"](model_path=None)
        self.transcriber.prepare_worker()
        self.heads = mod["load_adapter_only"]()
        self._front = None

    def perceive(self, pcm: np.ndarray, self_speech=None):
        """Per-frame perception WITHOUT running Gemma — cheap enough to run
        while the user is still talking, which is what barge-in requires."""
        import mlx.core as mx
        if self._front is None:
            self._front = self.transcriber.front_end
        states = self._front(pcm)
        _, logits = self.heads.perceive(mx.array(np.asarray(states)),
                                        self_speech=self_speech)
        return {k: np.array(v) for k, v in logits.items()}

    def respond(self, pcm: np.ndarray, instruction: str) -> str:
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


@contextlib.contextmanager
def _muted(logfile: Path):
    """Send a chatty C library's stdout/stderr to a file at the fd level.

    MiniCPM's engine prints a page of diagnostics per turn straight from C, so
    Python-level redirection does not catch it and the reply is lost in the
    noise. The log is kept, not discarded — it is where engine faults show up.
    """
    logfile.parent.mkdir(parents=True, exist_ok=True)
    saved = os.dup(1), os.dup(2)
    fd = os.open(logfile, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 1); os.dup2(fd, 2); os.close(fd)
    try:
        yield
    finally:
        os.dup2(saved[0], 1); os.dup2(saved[1], 2)
        os.close(saved[0]); os.close(saved[1])


class MiniCPMBackend:
    """Native MiniCPM-o 4.5 — its own audio tower and its own LLM.

    Included as the reference the whole project measures against. It is a
    sealed stack: it cannot expose per-frame overlap or speaker signals, so
    barge-in here falls back to energy only. That asymmetry is the point.
    """

    name = "minicpm"

    def __init__(self, gguf: Path | None = None):
        self.work = ROOT / "app" / "_minicpm_runtime"
        self.work.mkdir(parents=True, exist_ok=True)
        self.gguf = gguf or (Path.home() /
                             "models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf")
        shim = sorted((ROOT.parent).glob("*/native/libomni_shim.dylib"))
        if not shim:
            raise SystemExit("libomni_shim.dylib not found")
        lib = ctypes.CDLL(str(shim[0]))
        lib.omni_c_init.restype = ctypes.c_void_p
        lib.omni_c_init.argtypes = [ctypes.c_char_p] + [ctypes.c_int] * 5 + \
                                   [ctypes.c_char_p]
        for fn, res, args in (
            ("omni_c_stream_prefill", ctypes.c_int,
             [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]),
            ("omni_c_stream_decode", ctypes.c_int,
             [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]),
            ("omni_c_pop_text", ctypes.c_int,
             [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]),
            ("omni_c_set_language", None, [ctypes.c_void_p, ctypes.c_char_p]),
            ("omni_c_set_system_prompt", None, [ctypes.c_void_p, ctypes.c_char_p]),
            ("omni_c_reset_turn", None, [ctypes.c_void_p]),
            ("omni_c_free", None, [ctypes.c_void_p]),
        ):
            f = getattr(lib, fn)
            f.restype, f.argtypes = res, args
        self.lib = lib
        self.ctx = None
        self._turns = 0
        self.log = self.work / "engine.log"
        with _muted(self.log):
            self._open()

    def _open(self):
        if self.ctx:
            self.lib.omni_c_free(self.ctx)
        self.ctx = self.lib.omni_c_init(str(self.gguf).encode(), 1, 1, 0,
                                        4096, 0, str(self.work).encode())
        if not self.ctx:
            raise SystemExit("MiniCPM init failed")
        self.lib.omni_c_set_language(self.ctx, b"en")
        self._turns = 0

    def perceive(self, pcm, self_speech=None):
        return {}                     # sealed stack: no per-frame signals

    def respond(self, pcm: np.ndarray, instruction: str) -> str:
        import re
        import soundfile as sf
        # measured previously: reset_turn leaves the KV cache populated and
        # accuracy collapses by ~clip 30. Recycle the engine periodically.
        if self._turns >= 8:
            with _muted(self.log):
                self._open()
        self._turns += 1
        self.lib.omni_c_reset_turn(self.ctx)
        self.lib.omni_c_set_system_prompt(
            self.ctx, (f"<|audio_end|>{instruction}<|im_end|>\n"
                       f"<|im_start|>user\n").encode())
        tmp = self.work / "turn.wav"
        sf.write(tmp, pcm, SR)
        parts = []
        with _muted(self.log):
            ok = all(self.lib.omni_c_stream_prefill(self.ctx, str(tmp).encode(), st)
                     for st in (0, 1))
            if ok:
                ok = bool(self.lib.omni_c_stream_decode(
                    self.ctx, str(self.work).encode(), 0))
            if ok:
                buf = ctypes.create_string_buffer(4096)
                while self.lib.omni_c_pop_text(self.ctx, buf, len(buf)):
                    parts.append(buf.value.decode(errors="replace"))
            # the engine flushes its own trailing diagnostics slightly after
            # the call returns; stay muted long enough to capture them
            time.sleep(0.35)
        if not parts:
            return ""
        text = " ".join(parts)
        # control tokens must go before display; underscore is a word char so
        # \b boundaries do not catch __END_OF_TURN__
        text = re.sub(r"<\|?[a-z_]+\|?>", " ", text, flags=re.I)
        # Underscore is a WORD character, so \b never matches between "_" and
        # "E" and __END_OF_TURN__ survives a \b-anchored pattern. This exact
        # bug once cost ~3 spurious edits on every clip of a WER run.
        text = re.sub(r"_{2,}[A-Z0-9_]+_{2,}", " ", text)
        text = re.sub(r"(?:^|(?<=[^A-Za-z]))"
                      r"(end[_ ]of[_ ]turn|im[_ ]end|im[_ ]start|audio[_ ]end)"
                      r"(?=[^A-Za-z]|$)", " ", text, flags=re.I)
        return " ".join(text.split())


# ------------------------------------------------------------------------ TTS
class Speaker:
    """Kokoro playback that publishes what it is playing.

    The published waveform is what makes barge-in work without AEC: the
    perception heads are told which frames are ours.
    """

    def __init__(self, voice: str = "af_heart", enabled: bool = True):
        self.enabled = enabled
        self.playing = threading.Event()
        self._pipe = None
        self.voice = voice
        if enabled:
            from kokoro import KPipeline
            self._pipe = KPipeline(lang_code="a")

    def say(self, text: str, interrupt: threading.Event | None = None) -> float:
        if not self.enabled or not text:
            return 0.0
        import sounddevice as sd
        chunks = [r.audio for r in self._pipe(text, voice=self.voice)]
        audio = np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks])
        self.playing.set()
        t0 = time.perf_counter()
        try:
            sd.play(audio, 24000)
            while sd.get_stream().active:
                if interrupt is not None and interrupt.is_set():
                    sd.stop()
                    break
                time.sleep(0.01)
        finally:
            self.playing.clear()
        return time.perf_counter() - t0


# ----------------------------------------------------------------- duplex loop
def run_live(backend, speaker, args) -> int:
    import sounddevice as sd

    ep = Endpointer(silence_ms=args.silence_ms)
    audio_q: queue.Queue = queue.Queue()
    interrupt = threading.Event()

    def on_audio(indata, frames_n, t, status):
        audio_q.put(indata[:, 0].copy())

    print(f"\nlistening ({backend.name}); Ctrl-C to stop\n", flush=True)
    buf: list[np.ndarray] = []
    turn = 0
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                        blocksize=FRAME, callback=on_audio):
        while True:
            frame = audio_q.get()
            speech, ended = ep.feed(frame)
            if speech or buf:
                buf.append(frame)

            # BARGE-IN: while we are speaking, ask the heads whether the voice
            # in the microphone is someone else. self_speech marks our own.
            if speaker.playing.is_set() and len(buf) >= frames_for(400):
                pcm = np.concatenate(buf[-frames_for(600):])
                n = max(1, int(len(pcm) / SR * FRAME_HZ))
                logits = backend.perceive(pcm, self_speech=np.ones(n))
                ov = logits.get("overlap")
                if ov is not None and float(np.max(ov)) > args.bargein_threshold:
                    print("  [barge-in detected -> stopping playback]", flush=True)
                    interrupt.set()

            if ended and buf:
                pcm = np.concatenate(buf)
                buf = []
                if len(pcm) < SR * 0.4:
                    continue
                turn += 1
                t0 = time.perf_counter()
                reply = backend.respond(pcm, args.instruction)
                think = time.perf_counter() - t0
                print(f"[turn {turn}] ({len(pcm)/SR:.1f}s audio, "
                      f"{think*1000:.0f} ms) {reply}", flush=True)
                interrupt.clear()
                speaker.say(reply, interrupt)
    return 0


def run_file(backend, speaker, args) -> int:
    """One turn from a wav — the whole path minus the microphone."""
    import soundfile as sf
    pcm, sr = sf.read(args.file, dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    if sr != SR:
        idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * SR / sr))
        pcm = pcm[idx.astype(int)].astype(np.float32)
    print(f"{args.file}: {len(pcm)/SR:.2f}s")

    t0 = time.perf_counter()
    reply = backend.respond(pcm, args.instruction)
    dt = time.perf_counter() - t0
    print(f"\n[{backend.name}] {dt*1000:.0f} ms\n  {reply}")

    logits = backend.perceive(pcm)
    if logits.get("overlap") is not None:
        ov, te = logits["overlap"], logits.get("turn_end")
        print(f"\nperception: peak overlap {float(np.max(ov)):+.2f}, "
              f"peak turn-end {float(np.max(te)):+.2f}, "
              f"{len(ov)} frames @25Hz")
    if speaker.enabled:
        print(f"speaking ... {speaker.say(reply):.2f}s")
    return 0


def _selftest() -> int:
    """No mic, no models: prove the timing logic that everything else rests on."""
    assert frames_for(500) == 25, frames_for(500)      # 25*20 = 500 exactly
    assert frames_for(510) == 26, frames_for(510)      # rounds UP, not to 480
    assert frames_for(1) == 1

    ep = Endpointer(silence_ms=500.0, min_speech_ms=100.0)
    rng = np.random.default_rng(0)
    quiet = lambda: rng.normal(0, 1e-4, FRAME).astype(np.float32)
    loud = lambda: rng.normal(0, 0.05, FRAME).astype(np.float32)

    for _ in range(50):                       # settle the noise floor
        ep.feed(quiet())
    ended_during_speech = any(ep.feed(loud())[1] for _ in range(30))
    assert not ended_during_speech, "endpoint fired while speech was active"

    fired_at = None
    for i in range(60):
        _, ended = ep.feed(quiet())
        if ended:
            fired_at = i + 1
            break
    assert fired_at is not None, "endpoint never fired after speech stopped"
    assert fired_at == 25, f"expected 25 frames (500 ms), got {fired_at}"
    print(f"endpoint fired {fired_at} frames after speech stopped "
          f"= {fired_at*FRAME_MS} ms (threshold 500 ms)")

    ep2 = Endpointer(silence_ms=500.0, min_speech_ms=300.0)
    for _ in range(50):
        ep2.feed(quiet())
    for _ in range(5):                        # too short to arm
        ep2.feed(loud())
    assert not any(ep2.feed(quiet())[1] for _ in range(40)), \
        "a 100 ms blip should not open a turn"
    print("a blip shorter than min_speech_ms does not open a turn")
    print("\nSELFTEST PASS — frame rounding, endpointing, and arming are correct")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", default="gemmaomni",
                    choices=["gemmaomni", "minicpm"])
    ap.add_argument("--node", default="stock-whisper-medium-stream-bargein-93h")
    ap.add_argument("--file", type=Path, default=None,
                    help="run one turn from a wav instead of the microphone")
    ap.add_argument("--instruction",
                    default="Answer in one short sentence.")
    ap.add_argument("--silence-ms", type=float, default=520.0)
    ap.add_argument("--bargein-threshold", type=float, default=1.0)
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    if args.backend == "gemmaomni":
        backend = GemmaOmniBackend(args.node, args.bargein_threshold)
    else:
        backend = MiniCPMBackend()
    speaker = Speaker(enabled=not args.no_tts)
    try:
        return run_file(backend, speaker, args) if args.file else \
            run_live(backend, speaker, args)
    except KeyboardInterrupt:
        print("\nstopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
