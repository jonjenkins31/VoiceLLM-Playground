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
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap
from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoSink
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QSplitter,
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


# ══ section: omni_native ctypes wrapper (duplicated from voice_omni.py) ═════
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

    def play(self, audio: np.ndarray) -> None:
        self._q.put(np.asarray(audio, dtype=np.float32).reshape(-1))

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

    PACKET = 480                          # 30 ms at 16 kHz

    def __init__(self, primed=None) -> None:
        super().__init__()
        self.primed = primed          # transcriber already built and warmed
        self.audio_q: queue.Queue[np.ndarray] = queue.Queue()
        self._stop_evt = threading.Event()
        self._followup_deadline = 0.0
        self._turns = 0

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
        if P.is_non_speech(text):
            self.commit.emit(index, f"[environment] {label}")
            return
        started = time.time()
        in_window = P.turn_started_in_followup(started, self._followup_deadline)
        hit = P._match_wake(text)
        if hit is None and not in_window:
            self.commit.emit(index, f"[overheard] {label}")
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
            self.status.emit(
                "session live — owned neural path; a pause seals each turn")
            pkt = np.zeros(0, dtype=np.float32)
            while not self._stop_evt.is_set():
                try:
                    frame = self.audio_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                pkt = np.concatenate(
                    [pkt, np.asarray(frame, dtype=np.float32).reshape(-1)])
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
    """Rolling REAL level strip. Fed by measured RMS — the mic capture for the
    user, the playback callback for the agent — never by an animation."""

    def __init__(self, color: tuple[int, int, int] = (80, 200, 120)) -> None:
        super().__init__()
        self.color = QColor(*color)
        self.levels: deque[float] = deque(maxlen=120)
        self.setMinimumHeight(64)

    def push(self, level: float) -> None:
        self.levels.append(min(1.0, level * 12.0))
        self.update()

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(16, 16, 20))
        if not self.levels:
            return
        w = self.width() / self.levels.maxlen
        mid = self.height() / 2
        p.setPen(Qt.NoPen)
        p.setBrush(self.color)
        for i, lv in enumerate(self.levels):
            h = max(1.0, lv * mid)
            p.drawRect(int(i * w), int(mid - h), max(1, int(w) - 1), int(h * 2))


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
        self._mic_level = 0.0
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
        split.setSizes([560, 640])
        outer.addWidget(split, stretch=1)
        outer.addLayout(self._build_control_bar())
        self._on_engine_changed()
        if not LLM_GGUF.exists():
            self._set_status(f"MiniCPM model missing: {LLM_GGUF}")

    # -- engine selector -----------------------------------------------------
    def _build_engine_bar(self):
        bar = QHBoxLayout()
        title = QLabel("<b>Omni Full-Duplex</b> — local, no server")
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

        lay.addWidget(QLabel("you — microphone waveform (16 kHz, fed continuously):"))
        self.waveform = Waveform()
        lay.addWidget(self.waveform)

        lay.addWidget(QLabel("text — session system prompt (the duplex API has no per-frame text):"))
        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText("optional extra system prompt, applied at Start")
        lay.addWidget(self.prompt_edit)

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
        self.live_btn.setChecked(False)
        self.file_btn.setChecked(True)
        self.source_label.setText(f"file: {self.source_wav.name} (paced replay)")

    # -- right: OUTPUT -------------------------------------------------------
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

        lay.addWidget(QLabel("agent voice — real output waveform (flat when silent):"))
        self.agent_waveform = Waveform(color=(80, 160, 240))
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
            self._mic_level = float(np.sqrt(np.mean(np.square(piece))))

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
        # level first and unconditionally: the waveform must reflect the room
        # even while paused or between sessions, or a silent app is
        # indistinguishable from a deaf one
        self._mic_level = float(np.sqrt(np.mean(np.square(mono))))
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
        self.waveform.push(self._mic_level)
        w = self.worker
        player = getattr(w, "player", None) if w is not None else None
        self.agent_waveform.push(player.level if player is not None else 0.0)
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
        self.camera = QCamera(cams[0])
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
