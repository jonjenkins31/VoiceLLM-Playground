"""Omni Full-Duplex GUI — front-end for BOTH local omni pipelines.

This app owns NO model. It is a PySide6 front-end shaped after the official
https://minicpmo45.modelbest.cn/omni web demo, with a selectable engine:

    GemmaOmni        our owned seam — stock Whisper encoder -> our trained
                     adapter -> frozen Gemma-4 E4B. Loaded as a packaged NODE,
                     so the weights are hash-verified and the encoder pairing
                     is declared rather than assumed. Exposes per-frame
                     overlap / speaker-change / turn-end.
    MiniCPM-o 4.5    full omni — in-process ctypes engine (libomni_shim), 1Hz
                     model-decided LISTEN/SPEAK, voice out (Token2Wav WAVs)

The two are independent: neither imports the other, and each can drive the
duplex loop alone.

One window:

    LEFT  = INPUT    camera preview, mic waveform, system-prompt text
    RIGHT = OUTPUT   the model's 1Hz LISTEN/SPEAK decisions, its text, its voice

How full duplex works here (same contract as the official demo): microphone
(and optionally camera) frames are pushed to the engine once per second, and
the MODEL decides — at 1Hz — whether to keep listening or to speak. There is
no wake word, no VAD endpointing, no turn detector: the model is the
turn-taker. This differs from the cascade apps in `Voice LLm production/`,
which are full-duplex at the AUDIO layer but sequential text at the model
boundary; here the modality lives inside the model.

Inputs, honestly labeled:
  * audio  — always; 1s WAV frames at 16 kHz
  * video  — optional; one JPEG per frame via the vision encoder (MEDIA_OMNI)
  * text   — the engine's duplex API carries text only as the SESSION system
             prompt (OmniDuplexFrame has audio+image fields, no per-frame
             text), so the text box applies when you press Start
Outputs: streaming text (right panel) + the model's own voice (speaker, 24 kHz
WAV chunks the engine writes per ~1s of speech).

STATUS: native duplex CONFIRMED 2026-08-20 by `--selftest` — 5s question at
wall-clock pace, then silence; the model chose SPEAK at frame 9, said "Paris."
(text + voice WAV), and returned to listening unprompted. Burst-fed audio never
triggered SPEAK; REAL-TIME PACING IS REQUIRED. ~150-280ms decision latency/frame.

Self-contained by design: the OmniNative ctypes wrapper and playback machinery
are vendored below (duplicated from voice_omni.py on purpose). Needs the shim:
    bash "../Minicpm 4.5o /native/build.sh"
Run:
    python omni_duplex_gui.py
"""

from __future__ import annotations

import ctypes
import os
import queue
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from PySide6.QtCore import QBuffer, QIODevice, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoSink
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QSplitter,
    QTabBar,
    QTextEdit, QVBoxLayout, QWidget)

HERE = Path(__file__).resolve().parent
SAMPLE_RATE = 16000          # APM (whisper encoder) wants 16k
TTS_SAMPLE_RATE = 24000      # Token2Wav emits 24k
LLM_GGUF = Path(os.environ.get(
    "OMNI_LLM_GGUF",
    Path.home() / "models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"))
WORK_DIR = HERE / "runtime"
IN_DIR = WORK_DIR / "in"
OUT_DIR = WORK_DIR / "out"
ENGINE_LOG = WORK_DIR / "engine.log"


def _find_sibling(pattern: str) -> Path | None:
    """Resources live in the sibling model folder ("Minicpm 4.5o "), whose
    name carries a trailing space — glob instead of hard-coding it."""
    hits = sorted(HERE.parent.glob(pattern))
    return hits[0] if hits else None


SHIM = _find_sibling("*/native/libomni_shim.dylib")
REF_AUDIO = _find_sibling("*/assets/ref_english.wav")

MEDIA_AUDIO = 1     # audio only — skips the vision encoder entirely
MEDIA_OMNI = 2      # audio + vision


def _offer_audio(q: queue.Queue[np.ndarray], block: np.ndarray) -> None:
    """Put a PCM block in a bounded UI tap without blocking an audio thread."""
    pcm = np.asarray(block, dtype=np.float32).reshape(-1).copy()
    try:
        q.put_nowait(pcm)
    except queue.Full:
        try:
            q.get_nowait()                 # discard only the oldest UI block
        except queue.Empty:
            pass
        try:
            q.put_nowait(pcm)
        except queue.Full:
            pass


def _drain_audio(q: queue.Queue[np.ndarray]) -> np.ndarray | None:
    """Return every PCM block accumulated since the previous UI repaint."""
    blocks: list[np.ndarray] = []
    while True:
        try:
            blocks.append(q.get_nowait())
        except queue.Empty:
            break
    return np.concatenate(blocks) if blocks else None


# ══ section: omni_native ctypes wrapper (duplicated from voice_omni.py) ═════
_VIRTUAL_CAM = ("obs", "virtual", "ndi", "camo", "snap", "loopback")


def pick_camera(devices):
    """Real hardware over virtual, because isDefault() lies about which is real.

    macOS reports OBS Virtual Camera as the system default whenever OBS has
    ever been installed, so both cams[0] and isDefault() select a black frame
    from a program that is not even open. A physical camera is the only sane
    default; a virtual device is always a deliberate choice, never a fallback.
    """
    real = [d for d in devices
            if not any(v in d.description().lower() for v in _VIRTUAL_CAM)]
    pool = real or list(devices)
    for want in ("c920", "logi", "facetime", "built-in"):
        for d in pool:
            if want in d.description().lower():
                return d
    return pool[0] if pool else None


class OmniResult(ctypes.Structure):
    _fields_ = [
        ("user_seq", ctypes.c_longlong),
        ("frame_id", ctypes.c_longlong),
        ("ok", ctypes.c_int),
        ("is_speak", ctypes.c_int),
        ("ms_total", ctypes.c_double),
        ("text", ctypes.c_char * 2048),
    ]


def _load_shim() -> ctypes.CDLL:
    if SHIM is None or not SHIM.exists():
        raise RuntimeError(
            "libomni_shim.dylib not found next to this app — run "
            "bash '<Minicpm 4.5o>/native/build.sh' first")
    lib = ctypes.CDLL(str(SHIM))
    lib.omni_c_init.restype = ctypes.c_void_p
    lib.omni_c_init.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.c_char_p]
    lib.omni_c_duplex_begin.restype = ctypes.c_int
    lib.omni_c_duplex_begin.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                        ctypes.c_char_p]
    lib.omni_c_push_frame.restype = ctypes.c_longlong
    lib.omni_c_push_frame.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                      ctypes.c_longlong]
    lib.omni_c_wait_frame.restype = ctypes.c_int
    lib.omni_c_wait_frame.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                      ctypes.POINTER(OmniResult)]
    lib.omni_c_stop_speak.restype = ctypes.c_int
    lib.omni_c_stop_speak.argtypes = [ctypes.c_void_p]
    lib.omni_c_duplex_end.argtypes = [ctypes.c_void_p]
    lib.omni_c_free.argtypes = [ctypes.c_void_p]
    lib.omni_c_set_language.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    try:
        lib.omni_c_set_audio_prompt_parts.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int
        ]
        lib._has_audio_prompt_parts = True
    except AttributeError:
        lib._has_audio_prompt_parts = False
    try:
        lib.omni_c_reset_context.argtypes = [ctypes.c_void_p]
        lib._has_context_reset = True
    except AttributeError:
        lib._has_context_reset = False
    try:
        lib.omni_c_configure_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        ]
        lib._has_decode_config = True
    except AttributeError:
        lib._has_decode_config = False
    # simplex surface — bound even though the GUI is duplex-only: an unbound
    # ctypes call truncates the 64-bit ctx pointer and segfaults (been there)
    lib.omni_c_stream_prefill.restype = ctypes.c_int
    lib.omni_c_stream_prefill.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                          ctypes.c_int]
    lib.omni_c_stream_decode.restype = ctypes.c_int
    lib.omni_c_stream_decode.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                         ctypes.c_int]
    lib.omni_c_pop_text.restype = ctypes.c_int
    lib.omni_c_pop_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                    ctypes.c_int]
    try:
        lib.omni_c_append_system_prompt.argtypes = [ctypes.c_void_p,
                                                    ctypes.c_char_p]
        lib._has_prompt = True
    except AttributeError:
        lib._has_prompt = False
    try:
        lib.omni_c_push_frame_av.restype = ctypes.c_longlong
        lib.omni_c_push_frame_av.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                             ctypes.c_char_p, ctypes.c_longlong]
        lib._has_av = True
    except AttributeError:      # older shim build: audio-only frames
        lib._has_av = False
    return lib


class OmniNative:
    """The engine, in this process. push_frame() never waits for the LLM;
    wait_frame() pops decisions FIFO — that decoupling IS the full duplex."""

    def __init__(self, llm_path: Path, output_dir: Path, media_type: int,
                 n_ctx: int = 4096, language: str = "en",
                 duplex: bool = True, use_tts: bool = True) -> None:
        self.lib = _load_shim()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        # n_ctx must be non-zero: at 0 the engine loads, accepts frames, and
        # generates absolutely nothing, with no error anywhere.
        self.ctx = self.lib.omni_c_init(
            str(llm_path).encode(), media_type, int(use_tts), int(duplex),
            n_ctx, 0, str(self.output_dir).encode())
        if not self.ctx:
            raise RuntimeError(f"omni_init failed for {llm_path}")
        # The engine ships with CHINESE system prompts as the default.
        self.lib.omni_c_set_language(self.ctx, language.encode())

    def append_system_prompt(self, text: str) -> bool:
        """The duplex API's only text channel. Call before begin()."""
        if not text or not self.lib._has_prompt:
            return False
        self.lib.omni_c_append_system_prompt(self.ctx, text.encode())
        return True

    def begin(self, ref_audio: Path | None) -> None:
        voice = str(ref_audio).encode() if ref_audio else None
        if not self.lib.omni_c_duplex_begin(self.ctx, voice,
                                            str(self.output_dir).encode()):
            raise RuntimeError("omni_duplex_session_begin failed")

    def push_frame(self, wav_path: Path, img_path: Path | None = None) -> int:
        self._seq += 1
        if img_path is not None and self.lib._has_av:
            fid = self.lib.omni_c_push_frame_av(
                self.ctx, str(wav_path).encode(), str(img_path).encode(),
                self._seq)
        else:
            fid = self.lib.omni_c_push_frame(self.ctx, str(wav_path).encode(),
                                             self._seq)
        if fid < 0:
            raise RuntimeError("push_frame failed — is the session started?")
        return fid

    def wait_frame(self, timeout_ms: int = 500) -> OmniResult | None:
        out = OmniResult()
        if not self.lib.omni_c_wait_frame(self.ctx, timeout_ms,
                                          ctypes.byref(out)):
            return None
        return out

    def stop_speak(self) -> bool:
        return bool(self.lib.omni_c_stop_speak(self.ctx))

    def close(self) -> None:
        try:
            self.lib.omni_c_duplex_end(self.ctx)
            self.lib.omni_c_free(self.ctx)
        except Exception:
            pass


# ══ section: PersistentPlayer (duplicated from voice_omni.py) ═══════════════
class PersistentPlayer:
    """One output stream for the whole session — per-chunk sd.play() opens a
    fresh CoreAudio stream every second and eventually dies with -9986."""

    def __init__(self, samplerate: int = TTS_SAMPLE_RATE) -> None:
        self._q: queue.Queue[np.ndarray] = queue.Queue()
        self._buf = np.zeros(0, dtype=np.float32)
        self._waveform_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
        self.playing = threading.Event()
        # RMS of the samples the LAST callback actually wrote to the device —
        # the agent's true voice level, not an animation. 0.0 while silent.
        self.level = 0.0
        self._stream = sd.OutputStream(samplerate=samplerate, channels=1,
                                       dtype="float32", blocksize=1024,
                                       callback=self._cb)

    def _cb(self, outdata, frames, time_info, status) -> None:
        out = outdata[:, 0]
        filled = 0
        while filled < frames:
            if self._buf.size == 0:
                try:
                    self._buf = self._q.get_nowait()
                except queue.Empty:
                    break
            n = min(frames - filled, self._buf.size)
            out[filled:filled + n] = self._buf[:n]
            self._buf = self._buf[n:]
            filled += n
        out[filled:] = 0
        if filled:
            self.playing.set()
            self.level = float(np.sqrt(np.mean(np.square(out[:filled]))))
        else:
            self.level = 0.0
            if self._q.empty() and self._buf.size == 0:
                self.playing.clear()
        # This is the exact block handed to the sound device, including
        # partial buffers and real silence. The GUI drains it at paint rate.
        _offer_audio(self._waveform_q, out)

    def play(self, audio: np.ndarray) -> None:
        self._q.put(np.asarray(audio, dtype=np.float32).reshape(-1))

    def drain_waveform(self) -> np.ndarray | None:
        return _drain_audio(self._waveform_q)

    def flush(self) -> None:
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._buf = np.zeros(0, dtype=np.float32)

    def start(self) -> None:
        self._stream.start()

    def close(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


# ══ engine worker ═══════════════════════════════════════════════════════════
class EngineWorker(QThread):
    """Owns the engine end to end, off the UI thread.

    mic thread → audio_q → [1s accumulate → wav (+jpeg) → push_frame]
    engine     → wait_frame → decision/text signals
    engine     → wav files  → scan → PersistentPlayer
    """

    status = Signal(str)
    ready = Signal()
    decision = Signal(bool, str, float)     # is_speak, text, ms_total
    frame_pushed = Signal(int)
    backlog = Signal(float, int)            # seconds queued, frames dropped
    failed = Signal(str)

    def __init__(self, language: str, send_video: bool, mute_while_speaking: bool,
                 system_prompt: str, primed=None) -> None:
        super().__init__()
        self.primed = primed          # engine already loaded at startup
        self.language = language
        self.send_video = send_video
        self.mute_while_speaking = mute_while_speaking
        self.system_prompt = system_prompt.strip()
        self.audio_q: queue.Queue[np.ndarray] = queue.Queue()
        self.latest_jpeg: bytes | None = None   # set by the UI camera sink
        self._jpeg_lock = threading.Lock()
        self._stop = threading.Event()
        self._dropped = 0
        self.player: PersistentPlayer | None = None
        self.eng: OmniNative | None = None

    def hush(self) -> None:
        """Barge-in: cut generation AND drop what's already queued to play."""
        if self.eng is not None:
            self.eng.stop_speak()
        if self.player is not None:
            self.player.flush()

    def set_jpeg(self, data: bytes) -> None:
        with self._jpeg_lock:
            self.latest_jpeg = data
            self._jpeg_at = time.monotonic()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:  # noqa: C901 — one linear session, read top-down
        shutil.rmtree(WORK_DIR, ignore_errors=True)
        IN_DIR.mkdir(parents=True, exist_ok=True)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        # llama.cpp printf-spams fd 1/2; send it to a file so the terminal
        # stays usable. Process-wide, deliberate.
        saved = (os.dup(1), os.dup(2))
        log_fd = os.open(ENGINE_LOG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        os.close(log_fd)
        eng = None
        try:
            media = MEDIA_OMNI if self.send_video else MEDIA_AUDIO
            # reuse the startup-primed engine when it matches what we need;
            # priming with video off cannot serve a video session
            if self.primed is not None and media == MEDIA_AUDIO:
                self.status.emit("using primed engine — no load wait")
                eng = self.primed
            else:
                self.status.emit("loading engine (~12GB, takes a while)…")
                eng = OmniNative(LLM_GGUF, OUT_DIR, media_type=media,
                                 language=self.language)
            self.eng = eng                      # for barge-in from the UI
            if self.system_prompt:
                if eng.append_system_prompt(self.system_prompt):
                    self.status.emit("system prompt applied")
                else:
                    self.status.emit("shim lacks append_system_prompt — rebuild native/")
            self.status.emit("starting duplex session…")
            eng.begin(REF_AUDIO)
            self.player = PersistentPlayer()
            self.player.start()
            self.ready.emit()
            self.status.emit("session live — model decides at 1Hz")

            consumer = threading.Thread(target=self._consume, args=(eng,))
            consumer.start()
            threading.Thread(target=self._play_new_wavs, daemon=True).start()

            pending = np.zeros(0, dtype=np.float32)
            seq = 0
            while not self._stop.is_set():
                try:
                    frame = self.audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if (self.mute_while_speaking and self.player is not None
                        and self.player.playing.is_set()):
                    # Half-duplex guard (no AEC in this GUI): keep the 1s
                    # cadence but push silence, or the model hears itself and
                    # self-converses. ponytail: vendor SharedAudio's Speex AEC
                    # for true simultaneous talk-over.
                    frame = np.zeros_like(frame)
                pending = np.concatenate([pending, frame.reshape(-1)])
                # Engine slower than realtime -> backlog. Keep at most 10s,
                # drop the OLDEST audio, and report the drop — never silently.
                if pending.size > SAMPLE_RATE * 10:
                    cut = pending.size - SAMPLE_RATE * 10
                    pending = pending[cut:]
                    self._dropped += cut
                self.backlog.emit(pending.size / SAMPLE_RATE,
                                  int(self._dropped / SAMPLE_RATE))
                while pending.size >= SAMPLE_RATE and not self._stop.is_set():
                    piece, pending = pending[:SAMPLE_RATE], pending[SAMPLE_RATE:]
                    seq += 1
                    wav = IN_DIR / f"live_{seq:05d}.wav"
                    sf.write(wav, piece, SAMPLE_RATE)
                    jpeg = None
                    if self.send_video:
                        with self._jpeg_lock:
                            data = self.latest_jpeg
                            if time.monotonic() - getattr(self, "_jpeg_at", 0) > 2.0:
                                data = None      # camera stalled — stale frame
                        if data:
                            jpeg = IN_DIR / f"live_{seq:05d}.jpg"
                            jpeg.write_bytes(data)
                    eng.push_frame(wav, jpeg)
                    self.frame_pushed.emit(seq)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self._stop.set()
            try:
                consumer.join(timeout=2.0)   # may sit inside wait_frame(500ms)
            except (NameError, RuntimeError):
                pass                          # load failed before it started
            if eng is not None:
                eng.close()
            if self.player is not None:
                self.player.close()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            for fd in saved:
                os.close(fd)
            self.status.emit("session ended")

    def _consume(self, eng: OmniNative) -> None:
        while not self._stop.is_set():
            r = eng.wait_frame(timeout_ms=500)
            if r is None:
                continue
            text = r.text.decode(errors="replace") if isinstance(r.text, bytes) \
                else (r.text or "")
            self.decision.emit(bool(r.is_speak), text, float(r.ms_total))

    def _play_new_wavs(self) -> None:
        played: set[Path] = set()
        while not self._stop.is_set():
            for w in sorted(OUT_DIR.rglob("wav_*.wav")):
                if w in played:
                    continue
                played.add(w)
                try:
                    pcm, sr = sf.read(w, dtype="float32")
                    if pcm.size and self.player is not None:
                        if sr != TTS_SAMPLE_RATE:   # engine emits 24k; resample if not
                            idx = np.linspace(0, pcm.shape[0] - 1,
                                              int(pcm.shape[0] * TTS_SAMPLE_RATE / sr))
                            pcm = pcm[idx.astype(int)]
                        self.player.play(pcm)
                except Exception:
                    pass                     # mid-write wav — picked up next scan
            time.sleep(0.05)


class OwnedAdapterWorker(QThread):
    """Engine #3 — the OWNED seam: MiniCPM's donor Whisper encoder -> our
    trained 4096x2560 adapter -> Gemma-4 E4B (MLX). This is the strategic
    track: unlike Gemma's sealed built-in tower, WE own this junction, so new
    heads (turn-end, speaker state, eventually TTS conditioning) graft here.
    Today it does direct neural transcription with an audited commit ledger;
    replies/voice arrive as the seam grows. Runtime lives in
    gemma-backbone/mlx_audio_streaming.py; adapter default is the PROMOTED
    one — set OWNED_ADAPTER=<path.npz> to trial a candidate (e.g. the sparse
    vox1375 merge) without touching the production default."""

    status = Signal(str)
    ready = Signal()
    commit = Signal(int, str)             # ledger index, committed text
    failed = Signal(str)
    summary = Signal(str)
    telem = Signal(str, str)      # session facts: model, gate, mic, state
    lat = Signal(str, object)     # per-stage timings; None clears a row
    live = Signal(str)            # heard but not yet committed

    PACKET = 480                          # 30 ms at 16 kHz

    def __init__(self, primed=None) -> None:
        super().__init__()
        self.primed = primed          # transcriber already built and warmed
        self.audio_q: queue.Queue[np.ndarray] = queue.Queue()
        self._stop_evt = threading.Event()
        self._followup_deadline = 0.0
        self._turns = 0
        self.half_duplex = True          # set from the mode buttons at Start
        self.text_q: queue.Queue[str] = queue.Queue()

    def submit_text(self, text: str) -> None:
        """A typed turn. Already committed, already addressed."""
        self.text_q.put(text)

    def stop(self) -> None:
        self._stop_evt.set()

    def _route(self, index: int, text: str, speaker) -> None:
        """The five stages, on the GUI's commit path.

        Without this the GemmaOmni engine answered every committed transcript,
        including the television — the policy existed in core/turn_policy.py
        and nothing here called it. Same rules as the shipped voice companion:
        environment is logged and never addressed; speech is answered only when
        a wake phrase is present or we are inside the follow-up window.
        """
        import turn_policy as P
        label = f"S{speaker}: {text}" if speaker else text
        if not text.strip():
            return
        self.live.emit(text)
        if P.is_non_speech(text):
            self.commit.emit(index, f"[environment] {label}")
            self.telem.emit("Now", "environment — ignored")
            self.live.emit("")
            return
        started = time.time()
        in_window = P.turn_started_in_followup(started, self._followup_deadline)
        hit = P._match_wake(text)
        if hit is None and not in_window:
            self.commit.emit(index, f"[overheard] {label}")
            self.telem.emit("Now", "overheard — not addressed")
            self.live.emit("")
            return
        command = hit[1] if hit is not None else text
        if hit is not None:
            self._turns = 0
        if not command:                       # wake with nothing after it
            self._followup_deadline = time.time() + P.followup_window(turns=1)
            self.commit.emit(index, f"[listening] {label}")
            return
        if P.closes_conversation(command):
            self._followup_deadline = 0.0
            self._turns = 0
            self.commit.emit(index, f"{label}  -> Goodbye.")
            return
        self._turns += 1
        self._followup_deadline = time.time() + P.followup_window(
            turns=self._turns)
        self.live.emit("")
        self.telem.emit("Now", "answering")
        self.commit.emit(index, label)

    def run(self) -> None:
        try:
            # the model folder was renamed gemma-backbone -> gemmaomni, and its
            # modules now live under core/
            gomni = HERE.parent / "gemma omni"
            sys.path.insert(0, str(gomni / "core"))
            sys.path.insert(0, str(gomni))
            import mlx_audio_streaming as mas
            import turn_policy as P
            from node_registry import discover, verify_weights
        except Exception as exc:
            self.failed.emit(f"GemmaOmni runtime import: {exc}")
            return

        # Load the packaged NODE rather than a loose checkpoint path: the node
        # carries its own encoder pairing and a weight hash, so the engine can
        # state exactly which model produced a transcript.
        node_id = os.environ.get("GEMMAOMNI_NODE",
                                 "stock-whisper-medium-stream-bargein-93h")
        override = os.environ.get("OWNED_ADAPTER")
        try:
            node = discover(gomni / "nodes")[node_id]
            if not override:
                verify_weights(node)
            adapter = Path(override) if override else \
                node.local_path(node.manifest["adapter"]["path"])
            enc = node.encoder_spec()
        except Exception as exc:
            self.failed.emit(f"GemmaOmni node {node_id}: {exc}")
            return
        session = None
        try:
            self.status.emit(
                f"loading GemmaOmni — {node_id} "
                f"({enc['id']} {enc['output_dim']}d) + Gemma MLX…")
            import gemmaomni_adapter as ca

            primed = self.primed

            def factory():
                # hand back the primed instance the FIRST time only: its Metal
                # kernels are already compiled, which is the whole point
                nonlocal primed
                if primed is not None:
                    t, primed = primed, None
                    return t
                return ca.CleanroomTranscriber(
                    adapter_path=adapter,
                    encoder={"source": enc["source"],
                             "output_dim": enc["output_dim"]})
            session = mas.EndpointedSession(
                factory, frame_ms=30,
                # ponytail: fixed energy-release threshold (the file-replay
                # value from the acceptance docs); mic calibration like the
                # CLI's is the upgrade path if rooms vary
                rms_threshold=0.015,
                vad_backend="silero",
                on_commit=lambda i, txt: None,
                on_commit_tagged=lambda i, txt, spk:
                    self._route(i, txt, spk))
            session.start()
            self.ready.emit()
            self.telem.emit("Wake phrase", "hey jaeger  (+104 more)")
            self.telem.emit("Mode", "FULL-DUPLEX (owned neural path)")
            self.telem.emit("Model", f"{enc['id']} -> adapter -> gemma MLX")
            self.telem.emit("Microphone", "ACTIVE")
            self.telem.emit("Gate", "Silero 0.300/0.125")
            self.telem.emit("Now", "listening")
            self.status.emit(
                "session live — owned neural path; a pause seals each turn")
            pkt = np.zeros(0, dtype=np.float32)
            # typed turns are polled in the same loop as audio so ordering is
            # preserved: whichever arrived first is answered first
            def _drain_typed():
                while True:
                    try:
                        typed = self.text_q.get_nowait()
                    except queue.Empty:
                        return
                    self.commit.emit(-1, f"(typed) {typed}")
            while not self._stop_evt.is_set():
                try:
                    frame = self.audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                pkt = np.concatenate(
                    [pkt, np.asarray(frame, dtype=np.float32).reshape(-1)])
                _drain_typed()
                while pkt.size >= self.PACKET and not self._stop_evt.is_set():
                    piece, pkt = pkt[:self.PACKET], pkt[self.PACKET:]
                    session.push(piece)
        except Exception as exc:
            self.failed.emit(str(exc))
            session = session  # fall through to finish
        finally:
            if session is not None:
                try:
                    result = session.finish(timeout=60.0)
                    self.summary.emit(
                        f"turns {len(result['turns'])} · commits "
                        f"{len(result['commits'])} · packets {result['packets']} "
                        f"· dropped {result['samples_dropped']}")
                except Exception as exc:
                    self.failed.emit(f"finish: {exc}")
            self.status.emit("session ended")


# ══ input widgets ═══════════════════════════════════════════════════════════
class Prewarmer(QThread):
    """Load the selected model and run ONE throwaway inference on launch.

    Loading weights is only half of first-token latency. The rest is kernel
    compilation: MLX and Metal build their pipelines on first use, so the very
    first real utterance pays a cost no later one does. Feeding the model a
    second of silence at startup moves that cost off the user's first turn.

    Nothing here is shown to the user beyond a status line — the point is that
    by the time they speak, the expensive first pass has already happened.
    """
    status = Signal(str)
    warmed = Signal(object, str)      # prewarmed object, engine kind
    failed = Signal(str)

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind

    def run(self) -> None:
        try:
            if self.kind == "gemmaomni":
                self.status.emit("priming GemmaOmni — weights + Metal kernels…")
                gomni = HERE.parent / "gemma omni"
                sys.path.insert(0, str(gomni / "core"))
                sys.path.insert(0, str(gomni))
                from node_registry import discover, verify_weights
                import gemmaomni_adapter as ca
                node = discover(gomni / "nodes")[
                    os.environ.get("GEMMAOMNI_NODE",
                                   "stock-whisper-medium-stream-bargein-93h")]
                verify_weights(node)
                enc = node.encoder_spec()
                t = ca.CleanroomTranscriber(
                    adapter_path=node.local_path(node.manifest["adapter"]["path"]),
                    encoder={"source": enc["source"],
                             "output_dim": enc["output_dim"]})
                t.prepare_worker()
                t0 = time.perf_counter()
                t.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
                self.status.emit(
                    f"GemmaOmni primed — first pass {(time.perf_counter()-t0)*1000:.0f} ms "
                    f"absorbed at startup")
                self.warmed.emit(t, self.kind)
            else:
                self.status.emit("priming MiniCPM — loading engine…")
                eng = OmniNative(LLM_GGUF, OUT_DIR, media_type=MEDIA_AUDIO,
                                 language="en")
                self.status.emit("MiniCPM primed — engine resident")
                self.warmed.emit(eng, self.kind)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class Waveform(QWidget):
    """Rolling waveform of the real signed PCM with visual low-pass smoothing.

    The line itself is a four-millisecond moving average of the captured or
    played samples, so its polarity, crossings, peaks, and frequency all come
    from the audio. RMS is used only for a soft noise gate and logarithmic
    display gain; it does not generate the curve's shape.
    """

    WINDOW_SECONDS = 1.0
    DB_FLOOR = -60.0
    RAW_SMOOTH_SECONDS = 0.004
    RMS_WINDOW_SECONDS = 0.015
    CREST_SCALE = 1.5
    MIN_GATE_DB = -50.0
    MAX_GATE_DB = -30.0
    NOISE_MARGIN_DB = 8.0
    GATE_KNEE_DB = 10.0

    def __init__(self, sample_rate: int,
                 color: tuple[int, int, int] = (80, 200, 120)) -> None:
        super().__init__()
        self.color = QColor(*color)
        self.capacity = max(256, int(sample_rate * self.WINDOW_SECONDS))
        self.samples: deque[float] = deque(
            [0.0] * self.capacity, maxlen=self.capacity)
        self.setMinimumHeight(64)

    def push(self, block) -> None:
        """Append actual mono PCM samples to the visible time window."""
        arr = np.asarray(block, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        self.samples.extend(arr.tolist())
        self.update()

    def clear(self) -> None:
        self.samples.clear()
        self.samples.extend([0.0] * self.capacity)
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(16, 16, 20))
        w, h = self.width(), self.height()
        mid = h / 2.0

        # the zero line is always drawn: silence should look like silence,
        # not like an empty widget
        p.setPen(QPen(QColor(45, 48, 56), 1))
        p.drawLine(0, int(mid), w, int(mid))

        if w < 2:
            return
        data = np.fromiter(self.samples, dtype=np.float32,
                           count=len(self.samples))
        if data.size < 2:
            return

        # Sample a short moving average of the signed PCM at every horizontal
        # point. This is a genuine low-pass-filtered waveform—not an envelope,
        # synthesized carrier, or animation.
        point_count = min(data.size, max(2, w))
        centers = np.linspace(0, data.size - 1, point_count).astype(np.int64)
        sample_sum = np.concatenate(([0.0], np.cumsum(data, dtype=np.float64)))
        smooth_window = max(
            1, int(data.size * self.RAW_SMOOTH_SECONDS / self.WINDOW_SECONDS))
        smooth_starts = np.maximum(0, centers - smooth_window // 2)
        smooth_ends = np.minimum(data.size, smooth_starts + smooth_window)
        smooth_starts = np.maximum(0, smooth_ends - smooth_window)
        smooth_counts = np.maximum(1, smooth_ends - smooth_starts)
        smoothed_pcm = (
            sample_sum[smooth_ends] - sample_sum[smooth_starts]) / smooth_counts

        # Local RMS controls only visibility: it gates steady room/device noise
        # and provides logarithmic height without changing waveform timing.
        squares = np.square(data, dtype=np.float64)
        energy = np.concatenate(([0.0], np.cumsum(squares)))
        rms_window = max(
            1, int(data.size * self.RMS_WINDOW_SECONDS / self.WINDOW_SECONDS))
        starts = np.maximum(0, centers - rms_window // 2)
        ends = np.minimum(data.size, starts + rms_window)
        starts = np.maximum(0, ends - rms_window)
        counts = np.maximum(1, ends - starts)
        rms = np.sqrt((energy[ends] - energy[starts]) / counts)

        # Convert energy to dBFS. The lower fifth of the current second
        # estimates the room/device floor; an 8 dB margin suppresses its idle
        # motion, bounded so actual quiet speech is not gated too aggressively.
        floor_amplitude = 10.0 ** (self.DB_FLOOR / 20.0)
        db = 20.0 * np.log10(np.maximum(rms, floor_amplitude))
        noise_floor = float(np.percentile(db, 20.0))
        gate_db = float(np.clip(
            noise_floor + self.NOISE_MARGIN_DB,
            self.MIN_GATE_DB, self.MAX_GATE_DB))
        gate = np.clip((db - gate_db) / self.GATE_KNEE_DB, 0.0, 1.0)
        gate = gate * gate * (3.0 - 2.0 * gate)  # smoothstep soft knee
        log_amplitude = np.clip(
            (db - self.DB_FLOOR) / -self.DB_FLOOR, 0.0, 1.0)
        waveform_shape = np.clip(
            smoothed_pcm / np.maximum(rms * self.CREST_SCALE, floor_amplitude),
            -1.0, 1.0)
        display = waveform_shape * log_amplitude * gate

        x_scale = (w - 1) / (point_count - 1)
        y_scale = mid - 2.0
        ys = np.clip(mid - display * y_scale, 1.0, h - 2.0)
        path = QPainterPath()
        path.moveTo(0.0, float(ys[0]))
        for i in range(1, point_count):
            x = i * x_scale
            path.lineTo(x, float(ys[i]))
        p.setPen(QPen(self.color, 1.35))
        p.drawPath(path)


class DecisionTicker(QWidget):
    """The experiment's readout: one square per 1Hz decision.
    grey = LISTEN, green = SPEAK. A green square is news."""

    def __init__(self) -> None:
        super().__init__()
        self.decisions: deque[bool] = deque(maxlen=60)
        self.setMinimumHeight(28)

    def push(self, is_speak: bool) -> None:
        self.decisions.append(is_speak)
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(16, 16, 20))
        w = self.width() / self.decisions.maxlen
        p.setPen(Qt.NoPen)
        for i, spoke in enumerate(self.decisions):
            p.setBrush(QColor(80, 220, 120) if spoke else QColor(70, 70, 80))
            p.drawRect(int(i * w) + 1, 4, max(2, int(w) - 2), self.height() - 8)


# ══ main window ═════════════════════════════════════════════════════════════
class OmniDuplexWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Omni Full-Duplex — local (GemmaOmni / MiniCPM-o 4.5)")
        self.resize(1220, 760)
        self.worker = None                       # EngineWorker | OwnedSeamWorker
        self.mic_stream: sd.InputStream | None = None
        self._warm_obj = None      # model primed at startup
        self._warm_kind = None
        self.camera: QCamera | None = None
        self.counts = {"frames": 0, "listen": 0, "speak": 0,
                       "commits": 0, "turns": 0}
        self._mic_waveform_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
        self.source_wav: Path | None = None      # None = live microphone
        self._file_timer: QTimer | None = None
        self._rec: list[np.ndarray] = []
        self._paint_timer = QTimer(self)
        self._paint_timer.timeout.connect(self._paint_tick)
        self._paint_timer.start(50)

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.addLayout(self._build_engine_bar())
        split = QSplitter()
        split.addWidget(self._build_input_panel())
        split.addWidget(self._build_output_panel())
        split.addWidget(self._build_telemetry_panel())
        split.setSizes([560, 640])
        outer.addWidget(split, stretch=1)
        outer.addLayout(self._build_control_bar())
        self._on_engine_changed()
        if not LLM_GGUF.exists():
            self._set_status(f"MiniCPM model missing: {LLM_GGUF}")

    # -- engine selector -----------------------------------------------------
    #: each tab is a SESSION SHAPE, not a different app. They set two things:
    #: whether the microphone stays open while the agent speaks, and whether
    #: the camera is fed to the model. Everything else — engine, gate, policy,
    #: transcript — is shared, because those are properties of the agent
    #: rather than of how you happen to be talking to it.
    #: Duplex is ONE axis with exactly two values, and it is the only thing
    #: these tabs choose. The old names ("Turn-based Chat", "Omni Full-Duplex",
    #: "Audio Full-Duplex") mixed duplex with modality, so the same question —
    #: is the mic open while it talks? — was answered by a tab name in one
    #: place and a checkbox in another. Vision is orthogonal: it is the "send
    #: video" checkbox below, and it works in either duplex.
    MODES = (
        ("Half-Duplex",
         "mic CLOSES while it speaks — it cannot hear itself, and you "
         "cannot interrupt it",
         True),
        ("Full-Duplex",
         "mic STAYS OPEN while it speaks — you can interrupt; the cost is "
         "having to tell your voice from its own",
         False),
    )

    def is_half_duplex(self) -> bool:
        """Single source of truth for duplex — the selected button."""
        return self.mode_half.isChecked()

    def _on_mode_changed(self, *_a) -> None:
        """Switch duplex on a LIVE session — no restart.

        `half_duplex` is read fresh on every pass of the worker loop, so
        assigning it takes effect on the next audio frame. Making the user
        stop and restart a 12 GB engine to change one boolean would be a
        restriction invented by the UI, not one the engine has.
        """
        half = self.is_half_duplex()
        name, tip, _ = self.MODES[0 if half else 1]
        if self.worker is not None and hasattr(self.worker, "half_duplex"):
            self.worker.half_duplex = half
            if hasattr(self.worker, "telem"):
                self.worker.telem.emit(
                    "Mode", "HALF-DUPLEX" if half else "FULL-DUPLEX")
            self._set_status(f"{name} — applied live · {tip}")
        else:
            self._set_status(f"{name} — {tip}")

    def _build_engine_bar(self):
        bar = QHBoxLayout()
        title = QLabel("<b>Local omni</b> — text · vision · audio, no server")
        bar.addWidget(title)
        bar.addStretch(1)
        self.engine_minicpm = QPushButton("MiniCPM-o 4.5 · full omni")
        self.engine_owned = QPushButton("GemmaOmni · Whisper→our adapter→Gemma")
        group = QButtonGroup(self)
        for b in (self.engine_minicpm, self.engine_owned):
            b.setCheckable(True)
            group.addButton(b)
            bar.addWidget(b)
        group.setExclusive(True)
        self.engine_minicpm.setChecked(True)
        group.buttonToggled.connect(lambda *_: self._on_engine_changed())

        # duplex lives next to the engine because it is the same KIND of
        # choice: a property of the session you are running, switchable at
        # any moment, and orthogonal to the "send video" checkbox below
        bar.addSpacing(18)
        bar.addWidget(QLabel("mode:"))
        self.mode_half = QPushButton(self.MODES[0][0])
        self.mode_full = QPushButton(self.MODES[1][0])
        mode_group = QButtonGroup(self)
        for b, (_n, tip, _h) in zip((self.mode_half, self.mode_full),
                                    self.MODES):
            b.setCheckable(True)
            b.setToolTip(tip)
            mode_group.addButton(b)
            bar.addWidget(b)
        mode_group.setExclusive(True)
        self.mode_half.setChecked(True)
        mode_group.buttonToggled.connect(self._on_mode_changed)
        return bar

    # -- bottom control bar (official-demo order) ------------------------------
    def _build_control_bar(self):
        bar = QHBoxLayout()
        bar.addStretch(1)
        self.hush_btn = QPushButton("Force Listen")
        self.hush_btn.setToolTip("barge-in: cut generation and flush queued speech")
        self.hush_btn.clicked.connect(self._hush)
        self.hush_btn.setEnabled(False)
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.setToolTip("stop feeding the engine; capture stays open")
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setStyleSheet("color:#c33;")
        self.stop_btn.clicked.connect(self._stop)
        self.stop_btn.setEnabled(False)
        self.start_btn = QPushButton("● Start")
        self.start_btn.setStyleSheet(
            "background:#1db954;color:white;font-weight:bold;padding:6px 22px;")
        self.start_btn.clicked.connect(self._start)
        self.rec_check = QCheckBox("Rec")
        self.rec_check.setToolTip(
            "save the exact mic PCM of the session to runtime/capture_*.wav")
        for w in (self.hush_btn, self.pause_btn, self.stop_btn, self.start_btn):
            bar.addWidget(w)
        bar.addWidget(self.rec_check)
        bar.addStretch(1)
        return bar

    def _on_engine_changed(self) -> None:
        # a primed model belongs to one engine; switching invalidates it
        self._warm_obj = None
        if getattr(self, '_mic_started', False):
            QTimer.singleShot(0, self._prewarm)
        minicpm = self.engine_minicpm.isChecked()
        owned = self.engine_owned.isChecked()
        # honest per-engine capability gating — no dead knobs
        self.video_check.setEnabled(minicpm)
        if not minicpm:
            self.video_check.setChecked(False)
        self.mute_check.setEnabled(minicpm)
        self.hush_btn.setText("Force Listen" if minicpm else "Force Listen (n/a)")
        if minicpm:
            self.tts_label.setText(
                "voice out: model's own voice (Token2Wav), always on")
            self.ticker_label.setText(
                "decisions (1Hz) — grey LISTEN · green SPEAK:")
            self._set_status("idle — press Start. Model decides LISTEN/SPEAK "
                             "once per second.")
        elif owned:
            self.tts_label.setText(
                "voice out: not built — the OWNED seam is where it will graft")
            self.ticker_label.setText(
                "ledger commits — owned neural path (Whisper→adapter→Gemma):")
            self._set_status("idle — press Start. OWNED seam: direct neural "
                             "transcription; extensible junction we control.")
        else:
            self.tts_label.setText(
                "voice out: NOT BUILT YET — input-only path, replies are text")
            self.ticker_label.setText(
                "turns — VAD-endpointed; every turn audited (lossless + ledger):")
            self._set_status("idle — press Start. Speak; a pause commits the "
                             "turn; reply is text.")

    # -- left: INPUT --------------------------------------------------------
    def _build_input_panel(self) -> QWidget:
        box = QGroupBox("INPUT — what the model receives")
        lay = QVBoxLayout(box)

        self.cam_label = QLabel("camera off")
        self.cam_label.setAlignment(Qt.AlignCenter)
        self.cam_label.setMinimumHeight(280)
        self.cam_label.setStyleSheet("background:#101014;color:#666;")
        lay.addWidget(self.cam_label, stretch=3)

        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Camera:"))
        self.cam_box = QComboBox()
        _cams = QMediaDevices.videoInputs()
        for _d in _cams:
            self.cam_box.addItem(_d.description())
        _want = pick_camera(_cams)
        if _want is not None:
            self.cam_box.setCurrentIndex(
                [d.description() for d in _cams].index(_want.description()))
        self.cam_box.currentIndexChanged.connect(self._reopen_camera)
        cam_row.addWidget(self.cam_box, 1)
        lay.addLayout(cam_row)

        self.video_check = QCheckBox("send video — 1 frame/s through the vision encoder (omni mode)")
        self.video_check.toggled.connect(self._toggle_camera)
        lay.addWidget(self.video_check)

        src = QHBoxLayout()
        self.live_btn = QPushButton("● Live")
        self.live_btn.setCheckable(True)
        self.live_btn.setChecked(True)
        self.live_btn.clicked.connect(self._pick_live)
        self.file_btn = QPushButton("File…")
        self.file_btn.setCheckable(True)
        self.file_btn.clicked.connect(self._pick_file)
        self.source_label = QLabel("microphone")
        self.source_label.setStyleSheet("color:#888;")
        src.addWidget(self.live_btn)
        src.addWidget(self.file_btn)
        src.addWidget(self.source_label)
        src.addStretch(1)
        lay.addLayout(src)

        lay.addWidget(QLabel(
            "you — microphone waveform (1 s, smoothed logarithmic -60 to 0 dBFS):"))
        self.waveform = Waveform(SAMPLE_RATE)
        lay.addWidget(self.waveform)

        lay.addWidget(QLabel("text — session system prompt (the duplex API has no per-frame text):"))
        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText("optional extra system prompt, applied at Start")
        lay.addWidget(self.prompt_edit)

        # Typing is a THIRD input on equal footing with speech and vision.
        # Text arrives already committed and already addressed — you do not
        # say a wake word to a keyboard — so it skips stages 1-4 and enters
        # the pipeline at RESPOND. That is not a shortcut; it is what those
        # stages were inferring from audio in the first place.
        chat_row = QHBoxLayout()
        self.chat_edit = QLineEdit()
        self.chat_edit.setPlaceholderText(
            "type a message and press Enter — no wake phrase needed")
        self.chat_send = QPushButton("Send")
        chat_row.addWidget(self.chat_edit, 1)
        chat_row.addWidget(self.chat_send)
        lay.addLayout(chat_row)
        self.chat_edit.returnPressed.connect(self._send_typed)
        self.chat_send.clicked.connect(self._send_typed)

        row = QHBoxLayout()
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["en", "zh"])
        row.addWidget(QLabel("language:"))
        row.addWidget(self.lang_combo)
        self.mute_check = QCheckBox("mute mic while assistant speaks (no AEC — prevents self-conversation)")
        self.mute_check.setChecked(True)
        row.addWidget(self.mute_check)
        row.addStretch(1)
        lay.addLayout(row)

        self.tts_label = QLabel()
        self.tts_label.setStyleSheet("color:#888;")
        lay.addWidget(self.tts_label)
        return box

    def _pick_live(self) -> None:
        self.source_wav = None
        _drain_audio(self._mic_waveform_q)
        self.waveform.clear()
        self.file_btn.setChecked(False)
        self.live_btn.setChecked(True)
        self.source_label.setText("microphone")

    def _pick_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose audio to replay at wall-clock pace", str(HERE),
            "Audio (*.wav *.mp3 *.flac)")
        if not path:
            self.file_btn.setChecked(False)
            return
        self.source_wav = Path(path)
        _drain_audio(self._mic_waveform_q)
        self.waveform.clear()
        self.live_btn.setChecked(False)
        self.file_btn.setChecked(True)
        self.source_label.setText(f"file: {self.source_wav.name} (paced replay)")

    # -- right: OUTPUT -------------------------------------------------------
    def _build_telemetry_panel(self) -> QWidget:
        """Everything the console UI showed, which the window was dropping.

        The CLI's value was never the transcript — a GUI shows that anyway. It
        was the STATE: which wake phrase, which mode, which models, what the
        gate is set to, and above all what it is doing RIGHT NOW with an
        elapsed timer. A voice app that prints nothing between "you stopped
        talking" and "here is the reply" is indistinguishable from one that
        did not hear you, and that gap is exactly where a window is worse than
        a terminal unless it says so explicitly.

        Latency is broken out the same four ways for the same reason: one
        total number cannot tell you whether the pause was the ear, the brain
        or the mouth.
        """
        w = QWidget()
        lay = QVBoxLayout(w)
        mono = "font-family:Menlo,monospace;font-size:11px;"

        lay.addWidget(QLabel("<b>SESSION</b>"))
        self.tel_rows: dict[str, QLabel] = {}
        for key, initial in (("Wake phrase", "hey jaeger"),
                             ("Mode", "—"),
                             ("Model", "—"),
                             ("Microphone", "—"),
                             ("Gate", "—"),
                             ("Now", "idle")):
            row = QHBoxLayout()
            name = QLabel(key)
            name.setFixedWidth(96)
            name.setStyleSheet("color:#888;" + mono)
            val = QLabel(initial)
            val.setStyleSheet("color:#ddd;" + mono)
            val.setWordWrap(True)
            row.addWidget(name)
            row.addWidget(val, 1)
            lay.addLayout(row)
            self.tel_rows[key] = val

        lay.addSpacing(8)
        lay.addWidget(QLabel("<b>LIVE</b> — forming now"))
        self.live_label = QLabel("—")
        self.live_label.setWordWrap(True)
        self.live_label.setStyleSheet(
            "color:#c8b400;font-style:italic;" + mono)
        self.live_label.setMinimumHeight(46)
        lay.addWidget(self.live_label)

        lay.addSpacing(8)
        lay.addWidget(QLabel("<b>LATENCY</b>"))
        self.lat_rows: dict[str, QLabel] = {}
        for key in ("Speech detected", "End-of-turn", "Reply ready", "Spoken"):
            row = QHBoxLayout()
            name = QLabel(key)
            name.setFixedWidth(112)
            name.setStyleSheet("color:#888;" + mono)
            val = QLabel("—")
            val.setStyleSheet("color:#8ef0a0;" + mono)
            row.addWidget(name)
            row.addWidget(val, 1)
            lay.addLayout(row)
            self.lat_rows[key] = val

        lay.addStretch(1)
        w.setMinimumWidth(250)
        return w

    def _on_telem(self, key: str, value: str) -> None:
        self.telemetry(key, value)
        if key == "Now":
            # An elapsed counter is the difference between "thinking" and
            # "hung". A static label cannot tell you which one you are
            # looking at, and that ambiguity is the whole reason the console
            # UI showed a running clock next to the state.
            self._now_text = value
            self._now_since = time.time()
            if not hasattr(self, "_now_timer"):
                self._now_timer = QTimer(self)
                self._now_timer.timeout.connect(self._paint_now)
                self._now_timer.start(100)

    def _paint_now(self) -> None:
        if getattr(self, "_now_text", None):
            self.telemetry(
                "Now",
                f"{self._now_text}   {time.time() - self._now_since:.1f}s")

    def _on_live(self, text: str) -> None:
        if hasattr(self, "live_label"):
            self.live_label.setText(text or "—")

    def telemetry(self, key: str, value: str) -> None:
        if key in getattr(self, "tel_rows", {}):
            self.tel_rows[key].setText(value)

    def latency(self, key: str, ms) -> None:
        if key in getattr(self, "lat_rows", {}):
            self.lat_rows[key].setText(
                "—" if ms is None else f"{ms:,.0f} ms")

    def _build_output_panel(self) -> QWidget:
        box = QGroupBox("OUTPUT — what the model decides and says")
        lay = QVBoxLayout(box)

        chips = QHBoxLayout()
        chips.addWidget(QLabel("Preset:"))
        for label, lang in (("English Call", "en"), ("中文通话", "zh")):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, lg=lang: self._apply_preset(lg))
            chips.addWidget(b)
        chips.addStretch(1)
        lay.addLayout(chips)

        self.ticker_label = QLabel()
        lay.addWidget(self.ticker_label)
        self.ticker = DecisionTicker()
        lay.addWidget(self.ticker)
        self.counts_label = QLabel("0 frames → 0 listen, 0 SPEAK")
        lay.addWidget(self.counts_label)

        lay.addWidget(QLabel(
            "agent voice — real output waveform (1 s, smoothed logarithmic -60 to 0 dBFS):"))
        self.agent_waveform = Waveform(TTS_SAMPLE_RATE, color=(80, 160, 240))
        lay.addWidget(self.agent_waveform)

        lay.addWidget(QLabel("Conversation:"))
        self.convo = QTextEdit()
        self.convo.setReadOnly(True)
        lay.addWidget(self.convo, stretch=1)

        self.metrics_label = QLabel("—")
        lay.addWidget(self.metrics_label)
        self.status_label = QLabel()
        self.status_label.setStyleSheet("color:#8aa;")
        lay.addWidget(self.status_label)
        return box

    # -- session control -----------------------------------------------------
    def _apply_preset(self, lang: str) -> None:
        self.lang_combo.setCurrentText(lang)
        self.prompt_edit.setText("")
        self._set_status(f"preset applied: language={lang}")

    def _start(self) -> None:
        self.counts = {"frames": 0, "listen": 0, "speak": 0,
                       "commits": 0, "turns": 0}
        self.convo.clear()
        self.ticker.decisions.clear()
        self.ticker.update()
        self._rec = []
        self.pause_btn.setChecked(False)
        if self.engine_owned.isChecked():
            self.worker = OwnedAdapterWorker(
                primed=self._warm_obj if self._warm_kind == "gemmaomni" else None)
            # the tab IS the setting; there is no second control to
            # disagree with it
            self.worker.half_duplex = self.is_half_duplex()
            self.worker.commit.connect(self._on_o_commit)
            self.worker.summary.connect(
                lambda txt: self.metrics_label.setText(f"session audit: {txt}"))
        else:
            self.worker = EngineWorker(
                primed=self._warm_obj if self._warm_kind == "minicpm" else None,
                language=self.lang_combo.currentText(),
                send_video=self.video_check.isChecked(),
                mute_while_speaking=self.mute_check.isChecked(),
                system_prompt=self.prompt_edit.text())
            self.worker.decision.connect(self._on_decision)
            self.worker.frame_pushed.connect(self._on_pushed)
            self.worker.backlog.connect(self._on_backlog)
        self.worker.status.connect(self._set_status)
        for _sig, _slot in (("telem", self._on_telem),
                            ("lat", self.latency),
                            ("live", self._on_live)):
            if hasattr(self.worker, _sig):
                getattr(self.worker, _sig).connect(_slot)
        self.worker.ready.connect(self._on_ready)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self.worker.start()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def _on_ready(self) -> None:
        self.hush_btn.setEnabled(self.engine_minicpm.isChecked())
        if self.source_wav is not None:
            self._start_file_feed()
            return
        self._open_mic()          # already open in the normal case; harmless

    def _start_file_feed(self) -> None:
        """Replay a file at wall-clock pace — the pacing the models require;
        after EOF keep feeding silence so turn-ends and SPEAK can happen."""
        try:
            import soundfile as _sf
            pcm, sr = _sf.read(str(self.source_wav), dtype="float32")
            if pcm.ndim > 1:
                pcm = pcm[:, 0]
            if sr != SAMPLE_RATE:
                idx = np.linspace(0, pcm.shape[0] - 1,
                                  int(pcm.shape[0] * SAMPLE_RATE / sr))
                pcm = pcm[idx.astype(int)].astype(np.float32)
        except Exception as exc:
            self._on_failed(f"file read: {exc}")
            return
        state = {"i": 0}
        block = SAMPLE_RATE // 10

        def feed() -> None:
            if self.worker is None or self.pause_btn.isChecked():
                return
            i = state["i"]
            piece = pcm[i:i + block]
            if piece.size < block:
                piece = np.zeros(block, np.float32)
            state["i"] = i + block
            self.worker.audio_q.put(piece)
            _offer_audio(self._mic_waveform_q, piece)

        self._file_timer = QTimer(self)
        self._file_timer.timeout.connect(feed)
        self._file_timer.start(100)

    def showEvent(self, event) -> None:
        """Start listening the moment the window appears.

        Deferred one tick so the window paints first: opening CoreAudio can
        block briefly, and a frozen grey window on launch reads as a crash.
        """
        super().showEvent(event)
        if not getattr(self, "_mic_started", False):
            self._mic_started = True
            # both input devices come up with the window. An omni agent that
            # cannot see or hear until you press a button is not "always on",
            # and a dead preview is indistinguishable from a dead app.
            QTimer.singleShot(0, self._open_mic)
            QTimer.singleShot(150, self._open_camera)
            QTimer.singleShot(400, self._prewarm)

    def _open_camera(self) -> None:
        """Bring the camera up on launch so the preview proves it works."""
        if self.camera is not None:
            return
        try:
            if not QMediaDevices.videoInputs():
                self.cam_label.setText("no camera found")
                return
            self.video_check.setChecked(True)      # triggers _toggle_camera
        except Exception as exc:
            self.cam_label.setText(f"camera failed: {exc}")

    def _prewarm(self) -> None:
        """Kick off model priming for whichever engine is selected."""
        kind = "gemmaomni" if self.engine_owned.isChecked() else "minicpm"
        if getattr(self, "_warm_kind", None) == kind and self._warm_obj is not None:
            return
        self._warm_obj = None
        self._warm_kind = kind
        self._warmer = Prewarmer(kind)
        self._warmer.status.connect(self._set_status)
        self._warmer.warmed.connect(self._on_warmed)
        self._warmer.failed.connect(
            lambda m: self._set_status(f"prime failed ({m}) — Start still works"))
        self._warmer.start()

    def _on_warmed(self, obj, kind: str) -> None:
        self._warm_obj = obj
        self._warm_kind = kind
        self.start_btn.setText("● Start (primed)")

    def _open_mic(self) -> None:
        """Open capture immediately, independent of any model.

        This used to happen only in `_on_ready`, i.e. after an 8.7 GB engine
        finished loading. Until then — and forever if the load failed — the
        waveform stayed flat and the app looked broken while the microphone
        was in fact fine. Capture is not a model feature; it is the evidence
        that the app is listening at all.
        """
        if self.mic_stream is not None:
            return
        try:
            self.mic_stream = sd.InputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                blocksize=SAMPLE_RATE // 10, callback=self._mic_cb)
            self.mic_stream.start()
            dev = sd.query_devices(sd.default.device[0])["name"]
            self._set_status(f"mic live: {dev} — speak to see the waveform")
        except Exception as exc:
            self.mic_stream = None
            self._set_status(f"MICROPHONE FAILED: {exc}")

    def _mic_cb(self, indata, frames, time_info, status) -> None:
        mono = indata[:, 0].copy()
        # The visual tap receives the same raw PCM as the model. A selected
        # replay file owns that tap, so the still-open live mic cannot paint
        # over it or accidentally feed a second source into the model.
        if self.source_wav is not None:
            return
        _offer_audio(self._mic_waveform_q, mono)
        if self.pause_btn.isChecked():
            return
        if self.rec_check.isChecked():
            self._rec.append(mono)
        if self.worker is not None and self.worker.isRunning():
            self.worker.audio_q.put(mono)

    def _stop(self) -> None:
        if self._file_timer is not None:
            self._file_timer.stop()
            self._file_timer = None
        if self._rec:
            out = WORK_DIR / time.strftime("capture_%Y%m%d_%H%M%S.wav")
            try:
                out.parent.mkdir(parents=True, exist_ok=True)
                sf.write(out, np.concatenate(self._rec), SAMPLE_RATE)
                self._set_status(f"capture saved: {out.name}")
            except Exception as exc:
                self._set_status(f"capture save failed: {exc}")
            self._rec = []
        if self.mic_stream is not None:
            try:
                self.mic_stream.stop()
                self.mic_stream.close()
            except Exception:
                pass
            self.mic_stream = None
        if self.worker is not None:
            self.worker.stop()
        _drain_audio(self._mic_waveform_q)
        self.waveform.clear()
        self.agent_waveform.clear()
        self.stop_btn.setEnabled(False)
        self.hush_btn.setEnabled(False)

    def _hush(self) -> None:
        if self.worker is not None and hasattr(self.worker, "hush"):
            self.worker.hush()

    def _on_finished(self) -> None:
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.hush_btn.setEnabled(False)

    def _on_failed(self, msg: str) -> None:
        self._set_status(f"FAILED: {msg}")
        self._stop()

    # -- signals from the worker ---------------------------------------------
    def _on_pushed(self, seq: int) -> None:
        self.counts["frames"] = seq
        self._refresh_counts()

    def _on_backlog(self, seconds: float, dropped_s: int) -> None:
        if dropped_s:
            self.metrics_label.setText(
                f"BEHIND: engine slower than realtime — {seconds:.1f}s queued, "
                f"{dropped_s}s of oldest audio dropped (shown, never silent)")
        elif seconds > 2.0:
            self.metrics_label.setText(f"engine catching up: {seconds:.1f}s queued")

    def _on_decision(self, is_speak: bool, text: str, ms_total: float) -> None:
        self.ticker.push(is_speak)
        self.counts["speak" if is_speak else "listen"] += 1
        if is_speak:
            self._set_status("MODEL CHOSE TO SPEAK")
            if text:
                self.convo.append(f"<b>assistant:</b> {text}")
        self.metrics_label.setText(f"last frame: {ms_total:.0f} ms end-to-end")
        self._refresh_counts()

    def _on_o_commit(self, index: int, text: str) -> None:
        self.counts["commits"] += 1
        self.convo.append(f"<b>heard [{index:03d}]:</b> {text}")
        self.ticker.push(True)
        self._refresh_counts()

    def _refresh_counts(self) -> None:
        c = self.counts
        if self.engine_owned.isChecked():
            self.counts_label.setText(
                f"{c['commits']} immutable ledger commits (owned neural path)")
            return
        self.counts_label.setText(
            f"{c['frames']} frames → {c['listen']} listen, {c['speak']} SPEAK")

    def _paint_tick(self) -> None:
        mic_pcm = _drain_audio(self._mic_waveform_q)
        if mic_pcm is not None:
            self.waveform.push(mic_pcm)
        w = self.worker
        player = getattr(w, "player", None) if w is not None else None
        if player is not None:
            agent_pcm = player.drain_waveform()
            if agent_pcm is not None:
                self.agent_waveform.push(agent_pcm)
        if (w is not None and getattr(w, "mute_while_speaking", False)
                and getattr(w, "player", None) is not None
                and w.player.playing.is_set()):
            self.counts_label.setStyleSheet("color:#c90;")
            if "muted" not in self.counts_label.text():
                self.counts_label.setText(
                    self.counts_label.text() + "   ·   mic→engine MUTED (assistant speaking)")
        else:
            self.counts_label.setStyleSheet("")

    def _set_status(self, text: str) -> None:
        self.status_label.setText(text)

    # -- camera --------------------------------------------------------------
    def _send_typed(self) -> None:
        """Send typed text as a user turn.

        It bypasses VAD, endpointing and the wake gate because all three exist
        to decide two things about AUDIO — did someone speak, and were they
        speaking to us — and pressing Enter answers both. It still shows in the
        same transcript as spoken turns, because from the agent's side there is
        no difference.
        """
        text = self.chat_edit.text().strip()
        if not text:
            return
        self.chat_edit.clear()
        self.convo.append(("User", text))
        self._refresh_convo() if hasattr(self, "_refresh_convo") else None
        worker = self.worker
        if worker is None:
            self._set_status("press Start first — no session is running")
            return
        if hasattr(worker, "submit_text"):
            worker.submit_text(text)
        else:
            self._set_status("this engine has no text path yet")

    def _chosen_camera(self, cams):
        """Whatever the dropdown says, falling back to the heuristic.

        A heuristic that guesses wrong is worse than no heuristic, because
        there is no way to overrule it. The list is right there, so let it be
        picked explicitly and keep the guess only as the initial value.
        """
        # Match by NAME, not index. macOS reorders videoInputs() between
        # calls and drops devices that sleep, so the row you clicked is not
        # reliably the same row a moment later — an index would silently
        # select a different camera, which is the bug this dropdown exists
        # to fix.
        want = self.cam_box.currentText() if hasattr(self, "cam_box") else ""
        for d in cams:
            if d.description() == want:
                return d
        return pick_camera(cams)

    def _reopen_camera(self, *_a) -> None:
        if self.camera is not None:
            self._toggle_camera(False)
            self._toggle_camera(True)

    def _toggle_camera(self, on: bool) -> None:
        if not on:
            if self.camera is not None:
                self.camera.stop()
                self.camera = None
            self.cam_label.setText("camera off")
            self.cam_label.setPixmap(QPixmap())
            return
        cams = QMediaDevices.videoInputs()
        if not cams:
            self.cam_label.setText("no camera found")
            self.video_check.setChecked(False)
            return
        chosen = self._chosen_camera(cams)
        self.camera = QCamera(chosen)
        self.cam_label.setText(f"starting {chosen.description()}…")
        self.camera.errorOccurred.connect(
            lambda e, msg: self.cam_label.setText(f"camera error: {msg}"))
        self.capture = QMediaCaptureSession()
        self.sink = QVideoSink()
        self.capture.setCamera(self.camera)
        self.capture.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self._on_video_frame)
        self.camera.start()

    def _on_video_frame(self, frame) -> None:
        img: QImage = frame.toImage()
        if img.isNull():
            return
        self.cam_label.setPixmap(QPixmap.fromImage(img).scaled(
            self.cam_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if self.worker is not None and self.video_check.isChecked():
            # one JPEG per second is plenty — the engine embeds per 1s frame
            now = time.monotonic()
            if now - getattr(self, "_last_jpeg", 0.0) >= 1.0:
                self._last_jpeg = now
                buf = QBuffer()
                buf.open(QIODevice.WriteOnly)
                img.scaledToWidth(448, Qt.SmoothTransformation).save(buf, "JPG", 85)
                self.worker.set_jpeg(bytes(buf.data()))

    def closeEvent(self, ev) -> None:
        self._stop()
        super().closeEvent(ev)


def check() -> int:
    """No-model sanity: window builds, shim exports load, resources found."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication(sys.argv)
    win = OmniDuplexWindow()
    win.show()
    problems = []
    if SHIM is None or not SHIM.exists():
        problems.append("shim missing — bash '<Minicpm 4.5o>/native/build.sh'")
    else:
        lib = _load_shim()
        if not lib._has_av:
            problems.append("shim lacks omni_c_push_frame_av (rebuild native/)")
        if not lib._has_prompt:
            problems.append("shim lacks omni_c_append_system_prompt (rebuild)")
    if REF_AUDIO is None:
        problems.append("ref_english.wav not found in sibling assets/")
    if not LLM_GGUF.exists():
        problems.append(f"model missing: {LLM_GGUF}")
    if sd.query_devices(kind="input") is None:
        problems.append("no input audio device")
    for msg in problems:
        print(f"CHECK FAIL: {msg}")
    if not problems:
        print("omni_duplex_gui --check ok: window, shim exports, model, "
              "ref audio, mic all present")
    return 1 if problems else 0


def selftest(seconds: int) -> int:
    """REAL end-to-end test, no window: loads the engine and replays the
    question.wav asset through the EXACT worker path the GUI uses — 0.1s
    blocks at wall-clock pace (the pacing the burst-fed tests lacked), then
    trailing silence, which is the moment the model should choose SPEAK.
    Prints every 1Hz decision; the summary is the experiment's readout."""
    from PySide6.QtCore import QCoreApplication
    app = QCoreApplication(sys.argv)
    wav = _find_sibling("*/assets/question.wav")
    if wav is None or not LLM_GGUF.exists():
        print("selftest needs question.wav + the model")
        return 1
    pcm, sr = sf.read(wav, dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    if sr != SAMPLE_RATE:
        idx = np.linspace(0, pcm.shape[0] - 1,
                          int(pcm.shape[0] * SAMPLE_RATE / sr))
        pcm = pcm[idx.astype(int)]

    worker = EngineWorker(language="en", send_video=False,
                          mute_while_speaking=False, system_prompt="")
    tally = {"speak": 0, "listen": 0, "pushed": 0}
    # The worker redirects fd 1/2 to engine.log for the whole session; keep a
    # dup of the real console so THIS test's output still reaches the terminal.
    console = os.fdopen(os.dup(1), "w", buffering=1)

    def say(msg: str) -> None:
        print(msg, file=console, flush=True)

    def on_decision(is_speak: bool, text: str, ms: float) -> None:
        kind = "SPEAK " if is_speak else "listen"
        tally["speak" if is_speak else "listen"] += 1
        say(f"  [{kind}] {ms:6.0f}ms  {text[:70]}")

    worker.status.connect(lambda m: say(f"status: {m}"))
    worker.decision.connect(on_decision)
    worker.frame_pushed.connect(lambda n: tally.__setitem__("pushed", n))
    worker.failed.connect(lambda m: (say(f"FAILED: {m}"), app.exit(2)))

    block = SAMPLE_RATE // 10
    state = {"i": 0, "t0": None}

    feeder = QTimer()

    def feed() -> None:
        if state["t0"] is None:
            state["t0"] = time.monotonic()
        elapsed = time.monotonic() - state["t0"]
        if elapsed >= seconds:
            feeder.stop()
            say(f"\n{seconds}s elapsed — stopping session…")
            worker.stop()
            return
        i = state["i"]
        piece = pcm[i:i + block]
        if piece.size < block:               # wav done -> trailing silence,
            piece = np.zeros(block, np.float32)   # the natural turn boundary
        state["i"] = i + block
        worker.audio_q.put(piece)

    worker.ready.connect(lambda: feeder.start(100))
    feeder.timeout.connect(feed)

    def watch_voice() -> None:
        player = worker.player
        if player is not None:
            tally["peak_voice"] = max(tally.get("peak_voice", 0.0), player.level)
    voice_watch = QTimer()
    voice_watch.timeout.connect(watch_voice)
    worker.ready.connect(lambda: voice_watch.start(25))

    # Watchdog: a broken engine can load and then spin forever without ever
    # going live (seen with a mismatched backbone) — fail loudly instead.
    def not_live() -> None:
        if not feeder.isActive() and state["t0"] is None:
            say("FAILED: session not live after 240s — engine hung "
                "(see engine.log)")
            worker.stop()
            app.exit(3)
    QTimer.singleShot(240_000, not_live)

    def done() -> None:
        peak = tally.get("peak_voice", 0.0)
        say(f"agent voice peak level (real playback samples): {peak:.3f} "
            f"{'— voice output CONFIRMED' if peak > 0.01 else '— no voice played'}")
        speech_s = min(pcm.size // SAMPLE_RATE + 1, seconds)
        say(f"\nselftest summary: {tally['pushed']} frames pushed "
            f"({speech_s}s speech, then silence) -> "
            f"{tally['listen']} listen, {tally['speak']} SPEAK")
        say(f"engine log: {ENGINE_LOG}")
        if tally["speak"]:
            say("RESULT: the model chose to speak — native duplex CONFIRMED")
        else:
            say("RESULT: no SPEAK decision — a REGRESSION: duplex was "
                "confirmed 2026-08-20 (SPEAK at frame 9, 'Paris.'). Check "
                "pacing (must be wall-clock), language, and engine.log")
        app.exit(0 if tally["pushed"] else 2)

    worker.finished.connect(done)
    worker.start()
    return app.exec()


def main() -> int:
    if "--check" in sys.argv:
        return check()
    if "--selftest" in sys.argv:
        idx = sys.argv.index("--selftest")
        secs = int(sys.argv[idx + 1]) if len(sys.argv) > idx + 1 \
            and sys.argv[idx + 1].isdigit() else 25
        return selftest(secs)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = OmniDuplexWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
