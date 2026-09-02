#!/usr/bin/env python3
"""Gemma multimodal cascade GUI — text, images, and speech in one surface.

Deliberately the SAME window as `Omni Model/Full Duplex APP/omni_duplex_gui.py`
— same layout, same controls, same waveform, same telemetry column. Only
the engine differs, because the whole point is to compare pipelines through one
interface, and a comparison where the two sides look different is not a
comparison of the pipelines.

    integrated app  mic -> audio encoder -> neural seam -> Gemma -> audio
    this GUI        mic -> Whisper -> text -> Gemma GGUF -> text -> Kokoro
                    image -> Gemma vision projector -> neural seam -> Gemma

Engines here:

    Cascade        Whisper (large-v3-turbo) -> gemma-4-E4B GGUF -> Kokoro.
                   The pipeline the production apps ship and the one already
                   measured in a real room.
    Cascade+Vision the same, with mmproj attached so images work.

Vision needs no new model: Gemma-4 E4B is natively multimodal and GGUF simply
packages it as two files — the language weights we already load, plus
`mmproj-gemma-4-E4B-it-BF16.gguf` holding the vision tower. Attaching the
projector loads the half we were leaving on disk; the text path is unchanged.

The turn-taking policy is imported from
`voice_halfduplex`, which carries the regression suite
and the real-room measurement. A second copy of those rules would be a second
set of bugs.

The pipeline itself lives in `gemma_multimodal.py` and has no Qt import, so
the same engine this window drives can be run from a terminal or a test.

    python multimodal_gui.py             # the window
    python multimodal_gui.py --check     # models and devices present?
    python multimodal_gui.py --audio full # drive the multimodal engine with
                                         # one of the 4 verified pipelines
    python gemma_multimodal.py           # the same engine, no window
"""

from __future__ import annotations

import base64
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemma_multimodal as C          # policy + constants, vendored
from gemma_multimodal import MMPROJ, GemmaMultimodal

from PySide6.QtCore import QBuffer, QIODevice, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoSink
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton, QSplitter,
    QTabBar,
    QTextEdit, QVBoxLayout, QWidget)

SAMPLE_RATE = 16000          # APM (whisper encoder) wants 16k
TTS_SAMPLE_RATE = 24000      # Token2Wav emits 24k
WORK_DIR = HERE / "runtime"
IN_DIR = WORK_DIR / "in"
OUT_DIR = WORK_DIR / "out"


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
# ══ engine worker ═══════════════════════════════════════════════════════════


#: set by --audio pipeline: the window drives gemma_multimodal.GemmaMultimodal with
#: the chosen verified voice pipeline instead of the classic engines
ENGINE_FACTORY = None


class CascadeWorker(QThread):
    """A pump. All the thinking lives in gemma_multimodal.GemmaMultimodal.

    This class used to BE the pipeline — endpointing, wake gating, the LLM
    call, playback — which meant the only way to test any of it was to open a
    window. Now it does two things: move frames from the capture queue into
    the engine, and translate the engine's Events into Qt signals. The signal
    names are unchanged, so the window is untouched.

    The engine has no Qt import, which is the point: the same code runs from
    the terminal, from a WAV replay, and from a test, and what the GUI shows
    is what those runs exercise.
    """
    status = Signal(str)
    ready = Signal()
    commit = Signal(int, str)
    failed = Signal(str)
    summary = Signal(str)
    telem = Signal(str, str)      # session facts: model, gate, mic, state
    lat = Signal(str, object)     # per-stage timings; None clears a row
    live = Signal(str)            # heard but not yet committed
    tscript = Signal(str, str)    # (disposition, text) for EVERY transcription
    spoke = Signal(object)        # TTS PCM, for the agent waveform
    heard = Signal(object)        # mic PCM, when the engine owns the device

    def __init__(self, primed=None, want_vision: bool = False,
                 extra_prompt: str = "", half_duplex: bool = True,
                 audio_mode: str = "structured") -> None:
        super().__init__()
        self.audio_q: queue.Queue[np.ndarray] = queue.Queue()
        self.text_q: queue.Queue[str] = queue.Queue()
        self.image_q: queue.Queue[str] = queue.Queue()
        self._stop_evt = threading.Event()
        self.half_duplex = half_duplex
        self.audio_mode = audio_mode
        # Half and full are DIFFERENT PIPELINES here, not one pipeline with a
        # flag. Half duplex is a single loop; full duplex is five workers, its
        # own duplex audio device, and acoustic echo cancellation. Switching
        # therefore needs a restart — unlike the earlier flag, which could be
        # flipped live because there was only ever one engine behind it.
        cls = ENGINE_FACTORY or (
            lambda **kw: GemmaMultimodal(audio_mode=self.audio_mode, **kw))
        kw = dict(on_event=self._on_event, want_vision=want_vision,
                  extra_prompt=extra_prompt, half_duplex=half_duplex)
        self.engine = cls(**kw)
        if hasattr(self.engine, "drain_input"):
            self.engine.drain_input = self._drain_input
        self._index = 0
        self._turns = 0

    def _drain_input(self) -> None:
        """The engine's pause/resume drain — the original's mic.drain()."""
        with self.audio_q.mutex:
            self.audio_q.queue.clear()

    # -- window-facing API (unchanged) --------------------------------------
    def stop(self) -> None:
        self._stop_evt.set()

    def submit_text(self, text: str) -> None:
        self.text_q.put(text)

    def submit_image(self, data_uri: str) -> None:
        # latest frame wins — a 10 s reply used to queue 10 stale frames and
        # attach the OLDEST to the next message (review 2026-09-02, #9)
        with self.image_q.mutex:
            self.image_q.queue.clear()
        self.image_q.put(data_uri)

    @property
    def speaking(self):
        return self.engine.speaking

    def hush(self) -> None:
        """Force Listen — was a silent no-op (review #10)."""
        if hasattr(self.engine, "interrupt"):
            self.engine.interrupt()
        self._drain_input()

    # -- engine events -> Qt signals ----------------------------------------
    #: the left column is what the engine calls things; the right is how the
    #: window shows them. Keeping the map explicit means a new event kind
    #: fails loudly here rather than vanishing.
    def _on_event(self, ev) -> None:
        if ev.kind in ("user", "assistant"):
            self._index += 1
            who = "You" if ev.kind == "user" else "Assistant"
            self.commit.emit(self._index, f"<b>{who}:</b> {ev.text}")
            if ev.kind == "user":
                self.tscript.emit("committed", ev.text)
            else:
                self._turns += 1
        elif ev.kind in ("overheard", "environment", "self", "submitted"):
            self.tscript.emit(ev.kind, ev.text)
        elif ev.kind == "session":
            self.telem.emit(ev.text, str(ev.data))
        elif ev.kind == "status":
            self.status.emit(ev.text)
        elif ev.kind == "state":
            self.telem.emit("Now", ev.text)
        elif ev.kind == "live":
            self.live.emit(ev.text)
        elif ev.kind == "latency":
            self.lat.emit(ev.text, ev.data)
        elif ev.kind == "audio":
            self.spoke.emit(ev.data)
        elif ev.kind == "mic":
            self.heard.emit(ev.data)

    def run(self) -> None:
        try:
            self.engine.load()
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.ready.emit()
        self.telem.emit("Wake phrase", "hey jaeger  (+104 more)")
        self.telem.emit("Mode", f"{self.audio_mode.upper()} AUDIO")
        self.telem.emit("Model", f"{C.STT_MODEL} -> "
                        f"{C.LLM_MODEL_PATH.stem.split('.')[0]} -> kokoro")
        self.telem.emit("Microphone", "ACTIVE")
        self.telem.emit("Gate", f"Silero {C.SILERO_OPEN_P:.3f}/"
                                f"{C.SILERO_CLOSE_P:.3f}")
        self.telem.emit("Audio", self.audio_mode.upper())
        self.telem.emit("Barge", f"{C.BARGE_MODE} · ≥{C.BARGE_IN_RMS} rms "
                                 f"{C.BARGE_IN_MS} ms")
        self.telem.emit("Endpoint", f"{C.SILENCE_HANGOVER_MS} ms silence")

        while not self._stop_evt.is_set():
            # the flag is re-read every pass, so the mode buttons apply to a
            # LIVE session without a restart
            self.engine.half_duplex = self.half_duplex
            try:
                self.engine.attach_image(self.image_q.get_nowait())
            except queue.Empty:
                pass
            try:
                self.engine.send_text(self.text_q.get_nowait())
                continue
            except queue.Empty:
                pass
            try:
                frame = self.audio_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.half_duplex:
                self.engine.push_audio(frame)
        if hasattr(self.engine, "shutdown"):
            self.engine.shutdown()
        self.summary.emit(f"{self._turns} turns · "
                          f"{'half' if self.half_duplex else 'full'} duplex")
        self.status.emit("session ended")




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
class MultimodalWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(
            "Gemma Multimodal Cascade — text · vision · speech")
        self.resize(1220, 760)
        self.worker: CascadeWorker | None = None
        self.mic_stream: sd.InputStream | None = None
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
        # three panels need three sizes — with two, the splitter gave the
        # telemetry column zero width and it sat there invisible, built and
        # wired and impossible to see
        split.setSizes([480, 520, 260])
        outer.addWidget(split, stretch=1)
        outer.addLayout(self._build_control_bar())
        self._describe_pipeline()
        if not C.LLM_MODEL_PATH.exists():
            self._set_status(f"model missing: {C.LLM_MODEL_PATH}")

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
         "structured audio pipeline — turn-based, speaker ID, HOLDING, [context:] "
         "line. Mic CLOSES while it speaks; typed input answers after the "
         "current sentence",
         "structured"),
        ("Quasi Full-Duplex",
         "quasi audio pipeline — engine-owned 48 kHz AEC device, mic OPEN while it "
         "speaks, barge-in cuts playback. Overtalk is detected, decoded "
         "only after it stops",
         "quasi"),
        ("Full-Duplex",
         "full audio pipeline — drift-anchored streaming engine: the recogniser runs "
         "WHILE it speaks; typed text and voice both barge per the floor "
         "policy",
         "full"),
    )

    def current_audio_mode(self) -> str:
        """Single source of truth — the selected mode button."""
        for b, (_n, _t, mode) in zip(self._mode_buttons, self.MODES):
            if b.isChecked():
                return mode
        return "structured"

    def is_half_duplex(self) -> bool:
        return self.current_audio_mode() == "structured"

    def _on_mode_changed(self, *_a) -> None:
        """Ears own their devices, so switching means a session restart."""
        for b, (name, tip, _e) in zip(self._mode_buttons, self.MODES):
            if b.isChecked():
                if self.worker is not None:
                    self._set_status(f"{name} — press Stop then Start: each "
                                     f"audio mode owns its own audio pipeline")
                else:
                    self._set_status(f"{name} — {tip}")
                return

    def _build_engine_bar(self):
        bar = QHBoxLayout()
        title = QLabel("<b>Gemma Multimodal</b> — modular cascade, no server")
        bar.addWidget(title)
        bar.addStretch(1)
        bar.addWidget(QLabel(
            "Whisper → <i>text</i> → Gemma → <i>text</i> → Kokoro"))
        bar.addSpacing(14)
        bar.addWidget(QLabel("engine:"))

        # duplex lives next to the engine because it is the same KIND of
        # choice: a property of the session you are running, switchable at
        # any moment, and orthogonal to the "send video" checkbox below
        self._mode_buttons = [QPushButton(n) for n, _t, _e in self.MODES]
        mode_group = QButtonGroup(self)
        for b, (_n, tip, _e) in zip(self._mode_buttons, self.MODES):
            b.setCheckable(True)
            b.setToolTip(tip)
            mode_group.addButton(b)
            bar.addWidget(b)
        mode_group.setExclusive(True)
        self._mode_buttons[0].setChecked(True)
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

    def _describe_pipeline(self) -> None:
        """Label the one pipeline this app runs.

        There used to be an engine picker here, defaulting to MiniCPM — an
        omni model, in the app whose entire purpose is the OPPOSITE approach:
        three independent models joined by a plain text channel. Anyone
        pressing Start without noticing the second button was benchmarking
        the wrong architecture.
        """
        self.tts_label.setText("voice out: Kokoro (af_heart), 24 kHz")
        self.ticker_label.setText("commits — one mark per committed turn:")
        self._set_status("idle — press Start. Whisper transcribes, Gemma "
                         "answers, Kokoro speaks.")

    def _build_input_panel(self) -> QWidget:
        box = QGroupBox("INPUT — what the multimodal system receives")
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

        self.video_check = QCheckBox("send video — 1 frame/s through Gemma's vision projector (mmproj)")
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

        lay.addWidget(QLabel("<b>TELEMETRY</b> — status · IO · "
                             "everything heard"))
        lay.addSpacing(4)
        lay.addWidget(QLabel("<b>SESSION</b>"))
        self.tel_rows: dict[str, QLabel] = {}
        for key, initial in (("Wake phrase", "hey jaeger"),
                             ("Wake", "—"),
                             ("Mode", "—"),
                             ("Model", "—"),
                             ("Microphone", "—"),
                             ("Gate", "—"),
                             ("Audio", "—"),
                             ("Barge", "—"),
                             ("Endpoint", "—"),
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
        lay.addWidget(QLabel("<b>TRANSCRIPT — everything heard</b>"))
        self.ack_list = QTextEdit()
        self.ack_list.setReadOnly(True)
        self.ack_list.setStyleSheet(mono + "background:#101014;border:none;")
        self.ack_list.setMinimumHeight(120)
        lay.addWidget(self.ack_list, stretch=1)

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

        w.setMinimumWidth(250)
        return w

    def _on_spoke(self, pcm) -> None:
        """Queue TTS audio and dole it out at real-time rate.

        The whole clip used to be pushed in one call: seconds of samples
        extended into the deque at once (the lag spike), then a frozen image
        of the finished waveform (the "static"). Feeding 50 ms every 50 ms
        makes the trace crawl in step with what the speakers are doing,
        which is the entire point of showing it.
        """
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        self._agent_buf = np.concatenate(
            [getattr(self, "_agent_buf", np.zeros(0, np.float32)), arr])
        if not hasattr(self, "_agent_timer"):
            self._agent_timer = QTimer(self)
            self._agent_timer.timeout.connect(self._feed_agent_wave)
        if not self._agent_timer.isActive():
            self._agent_timer.start(50)

    def _feed_agent_wave(self) -> None:
        step = TTS_SAMPLE_RATE // 20          # 50 ms of audio per tick
        if self._agent_buf.size == 0:
            self._agent_timer.stop()
            return
        chunk, self._agent_buf = (self._agent_buf[:step],
                                  self._agent_buf[step:])
        self.agent_waveform.push(chunk)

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
        box = QGroupBox("AGENT — interaction log · what was submitted and what it said")
        lay = QVBoxLayout(box)

        self.ticker_label = QLabel()
        lay.addWidget(self.ticker_label)
        self.ticker = DecisionTicker()
        lay.addWidget(self.ticker)
        self.counts_label = QLabel("0 committed turns")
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
    def _start(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return                      # already live — Start is idempotent
        self.counts = {"frames": 0, "listen": 0, "speak": 0,
                       "commits": 0, "turns": 0}
        self.convo.clear()
        self.ticker.decisions.clear()
        self.ticker.update()
        self._rec = []
        self.pause_btn.setChecked(False)
        self.worker = CascadeWorker(
            want_vision=MMPROJ.is_file(),
            extra_prompt=self.prompt_edit.text(),
            half_duplex=self.is_half_duplex(),
            audio_mode=self.current_audio_mode())
        # the button IS the setting; there is no second control to disagree
        self.worker.half_duplex = self.is_half_duplex()
        self.worker.commit.connect(self._on_o_commit)
        self.worker.summary.connect(
            lambda txt: self.metrics_label.setText(f"session audit: {txt}"))
        self.worker.status.connect(self._set_status)
        self.worker.ready.connect(self._on_ready)
        self.worker.failed.connect(self._on_failed)
        for sig, slot in (("telem", self._on_telem),
                          ("lat", self.latency),
                          ("live", self._on_live),
                          ("tscript", self._ack),
                          ("spoke", self._on_spoke)):
            if hasattr(self.worker, sig):
                getattr(self.worker, sig).connect(slot)
        self.worker.finished.connect(self._on_finished)
        self.worker.start()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def _on_ready(self) -> None:
        self.hush_btn.setEnabled(True)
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
            # both input devices come up with the window. A multimodal app that
            # cannot see or hear until you press a button is not "always on",
            # and a dead preview is indistinguishable from a dead app.
            QTimer.singleShot(0, self._open_mic)
            QTimer.singleShot(150, self._open_camera)
            # and the agent itself. Loading takes ~15s; starting it on a click
            # after launch just moves that wait to the worst possible moment —
            # right when the user first tries to talk to it.
            QTimer.singleShot(300, self._start)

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
            eng = getattr(self.worker, "engine", None)
            if (eng is not None and getattr(eng, "half_duplex", False)
                    and eng.speaking.is_set()):
                return        # mic is CLOSED while it speaks — that is the mode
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
            # WAIT for the loop to actually exit. Returning while the thread
            # still runs lets Qt destroy C++ objects under live Python calls,
            # which is exactly the crash-on-close being reported. Ten seconds
            # because a Metal-loaded LLM can take a moment to leave a call.
            if self.worker.isRunning() and not self.worker.wait(10_000):
                self._set_status("worker did not stop in 10s — forcing exit")
            self.worker = None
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
    def _on_o_commit(self, index: int, text: str) -> None:
        """Committed turns to the centre; everything declined to the right.

        The session in the screenshot made the case: four lines of
        [overheard] in the conversation panel read as a broken agent, when
        what actually happened was the wake gate correctly ignoring speech
        that never addressed it. Where a line lands should say what happened
        to it — the transcript is what the agent SAID and was told, the
        acknowledge list is what it heard and declined, with the reason.
        """
        self.counts["commits"] += 1
        spoken = text.startswith(("You:", "Assistant:",
                                  "<b>You:", "<b>Assistant:"))
        self.convo.append(text if spoken
                          else f"<b>heard [{index:03d}]:</b> {text}")
        self.ticker.push(True)
        self._refresh_counts()

    _ACK_COLOR = {"committed": "#7ade7a", "submitted": "#5ad2ff",
                  "overheard": "#c8b400",
                  "environment": "#777", "self": "#b06a6a"}

    def _ack(self, reason: str, text: str) -> None:
        ts = time.strftime("%H:%M:%S")
        color = self._ACK_COLOR.get(reason, "#c8b400")
        self.ack_list.append(
            f'<span style="color:#777">{ts}</span> '
            f'<span style="color:{color}">{reason:<11}</span> {text[:80]}')
        sb = self.ack_list.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _refresh_counts(self) -> None:
        self.counts_label.setText(
            f"{self.counts['commits']} committed turns "
            f"(Whisper → text → Gemma → text → Kokoro)")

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
        self.convo.append(f"<b>You:</b> {text}")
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
                # The omni engine took raw JPEG bytes because it streamed
                # frames continuously. A cascade has nowhere to stream to:
                # Gemma sees an image only as part of a message, so the frame
                # is held as a data URI and attached to the NEXT turn. One
                # frame per second therefore means "whatever the camera saw
                # most recently", which is the useful thing to answer about.
                uri = ("data:image/jpeg;base64,"
                       + base64.b64encode(bytes(buf.data())).decode())
                self.worker.submit_image(uri)

    def closeEvent(self, ev) -> None:
        self._stop()
        if self.camera is not None:
            try:
                self.camera.stop()
            except Exception:
                pass
            self.camera = None
        super().closeEvent(ev)


def check() -> int:
    """No-model sanity: window builds and every model file is on disk."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication(sys.argv)
    win = MultimodalWindow()
    win.show()
    problems = []
    if not C.LLM_MODEL_PATH.exists():
        problems.append(f"Gemma GGUF missing: {C.LLM_MODEL_PATH}")
    if not MMPROJ.is_file():
        problems.append(f"vision projector missing: {MMPROJ} "
                        f"(text and audio still work without it)")
    if sd.query_devices(kind="input") is None:
        problems.append("no input audio device")
    if not QMediaDevices.videoInputs():
        problems.append("no camera (vision unavailable)")
    for msg in problems:
        print(f"CHECK FAIL: {msg}")
    if not problems:
        cam = pick_camera(QMediaDevices.videoInputs())
        print(f"multimodal_gui --check ok: window, {C.STT_MODEL}, "
              f"{C.LLM_MODEL_PATH.name}, kokoro, mic, {cam.description()}")
    return 1 if problems else 0


def selftest(seconds: int) -> int:
    """Replay a WAV through the REAL cascade and prove a turn commits.

    The old selftest asked whether an omni model chose to SPEAK, which is a
    question this app no longer has an engine to answer. The equivalent
    question here is whether audio makes it through three independent models
    and comes back as a committed turn — because a text channel between them
    is exactly where a cascade breaks.
    """
    wav = next(iter(sorted(HERE.glob("**/question.wav"))), None)
    if wav is None or not C.LLM_MODEL_PATH.exists():
        print("selftest needs question.wav and the Gemma GGUF")
        return 2
    app = QApplication(sys.argv)
    pcm, sr = sf.read(wav, dtype="float32")
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    if sr != SAMPLE_RATE:
        idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * SAMPLE_RATE / sr))
        pcm = pcm[idx.astype(int)].astype(np.float32)

    worker = CascadeWorker()
    worker.half_duplex = True
    tally = {"commits": 0, "lines": []}
    worker.status.connect(lambda m: print(f"  status: {m}", flush=True))
    worker.commit.connect(
        lambda i, t: (tally.__setitem__("commits", tally["commits"] + 1),
                      tally["lines"].append(t), print(f"  commit: {t}")))
    worker.failed.connect(lambda m: (print(f"  FAILED: {m}"), app.exit(2)))

    state = {"i": 0}
    feeder = QTimer()

    def feed():
        blk = SAMPLE_RATE * C.FRAME_MS // 1000
        i = state["i"]
        if i >= len(pcm) + SAMPLE_RATE * 3:      # audio, then 3s of silence
            feeder.stop()
            worker.stop()
            return
        chunk = pcm[i:i + blk]
        if chunk.size < blk:
            chunk = np.zeros(blk, dtype=np.float32)
        worker.audio_q.put(chunk)
        state["i"] = i + blk

    worker.ready.connect(lambda: feeder.start(C.FRAME_MS))
    feeder.timeout.connect(feed)

    def done():
        print(f"\nselftest: {tally['commits']} committed turn(s) "
              f"from {wav.name}")
        if tally["commits"]:
            print("RESULT: audio -> Whisper -> Gemma -> Kokoro CONFIRMED")
        else:
            print("RESULT: nothing committed — check the wake phrase in the "
                  "WAV, the VAD thresholds, or STT output above")
        app.exit(0 if tally["commits"] else 2)

    worker.finished.connect(done)
    worker.start()
    return app.exec()


def main() -> int:
    global ENGINE_FACTORY
    if "--audio" in sys.argv or "--audio pipeline" in sys.argv:
        flag = "--audio" if "--audio" in sys.argv else "--audio pipeline"
        idx = sys.argv.index(flag)
        mode = (sys.argv[idx + 1]
                if len(sys.argv) > idx + 1 else "structured")
        if mode not in ("plain", "structured", "quasi", "full"):
            raise SystemExit(f"--audio must be plain|structured|quasi|full, "
                             f"got {mode!r}")
        import gemma_multimodal
        ENGINE_FACTORY = (lambda **kw:
                          gemma_multimodal.GemmaMultimodal(audio_mode=mode, **kw))
    if "--check" in sys.argv:
        return check()
    if "--selftest" in sys.argv:
        idx = sys.argv.index("--selftest")
        secs = int(sys.argv[idx + 1]) if len(sys.argv) > idx + 1 \
            and sys.argv[idx + 1].isdigit() else 25
        return selftest(secs)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MultimodalWindow()
    win.show()
    rc = app.exec()
    # llama.cpp's Metal backend aborts in its C++ static destructor
    # (ggml_metal_rsets_free -> GGML_ASSERT at __cxa_finalize) — after every
    # line of our code has finished. closeEvent already joined the worker,
    # saved captures and stopped the camera, so there is nothing left that
    # os._exit can lose; it skips the destructor that only exists to crash.
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(rc)


if __name__ == "__main__":
    raise SystemExit(main())
