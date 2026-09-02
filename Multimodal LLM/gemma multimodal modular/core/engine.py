"""GemmaMultimodal — the orchestrator. Brain (Gemma+mmproj+history) and mouth (Kokoro)
live here for now; they become nodes when the omni merge replaces them wholesale.

Extracted 2026-09-02 from ../gemma_multimodal.py (the canonical single file).
Keep in sync by re-extraction; behavior must stay byte-equivalent."""
from __future__ import annotations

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
import core.context as ctx
from core.events import Event, _TurnShim
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import importlib.util as _iu
def _load(rel, name):
    p = _P(__file__).resolve().parent.parent / rel
    spec = _iu.spec_from_file_location(name, p)
    m = _iu.module_from_spec(spec)
    _sys.modules[name] = m
    spec.loader.exec_module(m)
    return m
dxr = _load('nodes/audio-duplex-io/runtime.py', 'node_audio_duplex')
strm = _load('nodes/stt-streaming/runtime.py', 'node_stt_streaming')
stt_mod = _load('nodes/stt-whisper/runtime.py', 'node_stt_whisper')
vis_mod = _load('nodes/vision-mmproj/runtime.py', 'node_vision_mmproj')
llm_mod = _load('nodes/llm-gemma/runtime.py', 'node_llm_gemma')
tts_mod = _load('nodes/tts-kokoro/runtime.py', 'node_tts_kokoro')
from node_audio_duplex import *  # noqa: F401,F403
from node_stt_streaming import *  # noqa: F401,F403

class GemmaMultimodal:
    """The engine. Feed it audio, text and images; it emits Events.

    It owns no thread and no window. `push_audio` is called with whatever
    frames the caller has — a microphone callback, a WAV replay, a Qt worker —
    and every decision comes back through `on_event`. The only blocking call
    is playback, which is intrinsic to half duplex: the mic is closed for
    exactly as long as the speaker is busy.
    """

    FRAME = SAMPLE_RATE * FRAME_MS // 1000
    # 2.5s, not 1.5: the endpoint hangover alone is 1.8s, so a turn built
    # from playback echo ARRIVES ~1.8s after playback ends — the old grace
    # expired 0.3s too early and the agent answered its own reply in a loop.
    SELF_ECHO_GRACE_S = 2.5
    MAX_TOKENS = 160

    def __init__(self, on_event=None, want_vision: bool = False,
                 extra_prompt: str = "", play: bool = True,
                 half_duplex: bool = True, audio_mode: str = "structured") -> None:
        self.on_event = on_event or (lambda ev: None)
        # Half is the DEFAULT and the name of the file, because it is the mode
        # that needs no echo canceller. Setting this False leaves the mic open
        # so you can interrupt, and leans on the self-echo guard below — which
        # catches the runaway loop but not a voice talking OVER the agent.
        self.half_duplex = half_duplex
        self.want_vision = want_vision
        self.extra_prompt = extra_prompt.strip()
        self.play = play
        self.llm = self.tts = self.stt = None
        # the agent is COMPOSED of nodes — each capability its own folder
        self.node_stt = stt_mod.build()
        self.node_vision = vis_mod.build()
        self.node_llm = llm_mod.build()
        self.node_tts = tts_mod.build()
        self.vision_ready = False

        self._vad = None
        self._frames: list[np.ndarray] = []
        self._in_speech = False
        self._voiced = self._silent = 0
        self._started = 0.0
        self._hang = max(1, SILENCE_HANGOVER_MS // FRAME_MS)
        self._minb = max(1, MIN_SPEECH_MS // FRAME_MS)

        self.speaking = threading.Event()
        self._pending_image: str | None = None
        self._last_spoken = ""
        self._last_spoken_at = 0.0
        self._followup_deadline = 0.0
        self._turns = 0
        self._index = 0
        self._residue = np.zeros(0, dtype=np.float32)
        #: caller-registered: empty the input queue feeding push_audio.
        #: The original MicStream drains ITS queue on pause and on resume;
        #: this engine does not own the queue, so the owner hands us the drain.
        self.drain_input = lambda: None
        self._stt_lock = threading.Lock()     # preview and final share one model
        # ── audio pipeline: which of the four verified pipelines hears for us ──
        assert audio_mode in ("plain", "structured", "quasi", "full"), audio_mode
        self.audio_mode = audio_mode
        self.annotator = TurnAnnotator() if audio_mode != "plain" else None
        self._prev_end = {"t": None}
        self._hold = {"text": "", "deadline": 0.0, "turns": []}
        self._agc = {"peak": 0.0, "noise": 0.02}
        self._io = None
        self._ear_stop = threading.Event()
        self._ear_thread = None
        self._seng = self._sgov = self._sanchor = self._sann = None
        self._agg = UtteranceAggregator() if audio_mode == "full" else None
        self._label_q: list = []
        # one brain: typed, spoken, and held turns all respond through this
        # lock, so a typed message during duplex speech serializes instead
        # of racing the LLM
        self._respond_lock = threading.Lock()
        self._shutdown = False
        self._replay: list = []      # think-period frames, re-ingested in
                                     # order (review 2026-09-02, #8)

        self._preview_decoded = 0             # frames already previewed

    # -- events ------------------------------------------------------------
    def _emit(self, kind: str, text: str = "", data=None) -> None:
        self.on_event(Event(kind, text, data))

    # -- startup -----------------------------------------------------------
    def load(self) -> None:
        """Load the three models. The only place this file prints."""
        from llama_cpp import Llama
        from kokoro import KPipeline
        from pywhispercpp.model import Model

        handler = self.node_vision.load(self.want_vision, self._say)
        self.vision_ready = self.node_vision.ready
        self.node_llm.load(handler, self._say)
        self.llm = self.node_llm.llm
        self.node_tts.load(self._say)
        self.tts = self.node_tts.tts
        self.node_stt.load(self._say)
        self.stt = self.node_stt.model
        self._stt_lock = self.node_stt._lock   # ONE lock around the model
        self._say("priming…")
        self._vad = SileroVad()

        if self.audio_mode in ("quasi", "full"):
            if pyaec is None:
                raise RuntimeError(
                    "pyaec is required for quasi/full audio pipeline: pip install pyaec")
            self._say(f"opening 48 kHz AEC duplex device ({self.audio_mode} audio_mode)…")
            self._io = AudioIO().__enter__()
            if self.audio_mode == "full":
                self._sann = StreamAnnotator()
                self._seng = IncrementalTranscriber(self.stt)

                def _on_commit(a):
                    self._sann.label(a)
                    self._label_q.append({**(self._sann.last or {}),
                                          "_fp": self._sann.last_fp})
                self._seng.on_commit_audio = _on_commit
                self._sgov = StreamGovernor()
                self._sanchor = DriftAnchor()
            self._ear_thread = threading.Thread(
                target=(self._ear_loop_full if self.audio_mode == "full"
                        else self._ear_loop_quasi), daemon=True)
            self._ear_thread.start()
        self._emit("session", "Audio", self.audio_mode)

        # Kernel compilation and graph allocation happen on FIRST use, not on
        # load. Paying that here means the user's first sentence is not the
        # slowest one they will ever see.
        self._say("priming…")
        t0 = time.perf_counter()
        try:
            self.stt.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                                language="en")
            self.llm.create_chat_completion(
                messages=[{"role": "user", "content": "hi"}], max_tokens=1)
            list(self.tts("ready", voice=KOKORO_VOICE))
        except Exception:
            pass                      # priming is an optimisation, not a gate
        self._say(f"primed in {(time.perf_counter() - t0) * 1000:.0f} ms")
        threading.Thread(target=self._preview_loop, daemon=True,
                         name="live-preview").start()
        self._emit("status", "ready")
        self._emit("state", "listening")

    # -- live preview -------------------------------------------------------
    def _preview_loop(self) -> None:
        """Decode the FORMING turn every second, like the CLI's LIVE panel.

        Silence between "you started talking" and "here is what you said" is
        where a voice app feels deaf — the console UI solved it by re-decoding
        the accumulating audio once a second and showing the churn. Same model
        as the final pass, behind one lock, and nothing shown here is ever
        committed: the endpoint flush is still the only writer of record.
        """
        while not self._shutdown:
            time.sleep(1.0)
            try:
                self._preview_pass()
            except Exception:
                pass                  # a failed preview must never disturb it

    def _preview_pass(self) -> None:
        if not self._in_speech or self.speaking.is_set() or self.stt is None:
            return
        frames = list(self._frames)                    # snapshot, no lock
        if len(frames) - self._preview_decoded < 16:   # <0.5s of new audio
            return
        self._preview_decoded = len(frames)
        audio = np.concatenate(frames[-500:])          # cap the window at 15s
        with self._stt_lock:
            if not self._in_speech:                    # turn ended while queued
                return
            text = " ".join(x.text for x in
                            self.stt.transcribe(audio, language="en")).strip()
        if text and self._in_speech:
            self._emit("live", text + " \u258c")

    def _say(self, msg: str) -> None:
        print(f"[gemma-multimodal] {msg}", flush=True)
        self._emit("status", msg)

    # -- input 1: text -----------------------------------------------------
    def send_text(self, text: str) -> None:
        """Typed input skips the wake gate: typing IS addressing it.

        FULL DUPLEX APPLIES TO EVERY INPUT: with duplex audio pipeline this can arrive
        while the agent is speaking. A typed message is an explicit
        interruption, so it follows the same floor policy as voice —
        dxr.BARGE_MODE stop cuts playback and answers; continue lets the agent
        finish, then answers (the respond lock serializes the brain)."""
        text = text.strip()
        if not text:
            return
        if (self.speaking.is_set() and self._io is not None
                and dxr.BARGE_MODE == "stop"):
            self._io.interrupt_playback()
        self._emit("user", text)
        self._respond(text)

    # -- input 2: vision ---------------------------------------------------
    def attach_image(self, data_uri: str) -> None:
        """Hold one image for the next turn, whether typed or spoken."""
        # Only announce the TRANSITION. A live camera calls this once a
        # second, and a status line that repeats every second is a status
        # line nobody reads.
        first = self._pending_image is None
        self._pending_image = data_uri
        if first:
            self._emit("status", "image attached to your next message")

    # -- input 3: audio ----------------------------------------------------
    def push_audio(self, frame: np.ndarray) -> None:
        """One frame in. Endpointing, then the five stages on a full turn."""
        if self.half_duplex and self.speaking.is_set():
            return                    # half duplex: the mic is closed
        # Accept ANY block size and re-chunk internally. Requiring exactly one
        # frame length made this a silent no-op for every caller whose audio
        # device disagreed — sounddevice hands out whatever blocksize it was
        # opened with, and a mismatch dropped every frame without a word. An
        # engine that ignores its only input must say so or handle it; this
        # handles it.
        if self.audio_mode in ("quasi", "full"):
            return                    # duplex audio pipeline own their AEC device
        self._tick_hold()
        block = np.asarray(frame, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return
        rms = float(np.sqrt(np.mean(block ** 2)))
        self._agc["peak"] = max(rms, self._agc["peak"] * 0.998)
        self._agc["noise"] = min(max(rms, 1e-4),
                                 self._agc["noise"] * 1.0005)
        block = block * _agc_gain(self._agc["peak"], self._agc["noise"])
        self._residue = np.concatenate([self._residue, block])
        while self._residue.size >= self.FRAME:
            piece, self._residue = (self._residue[:self.FRAME],
                                    self._residue[self.FRAME:])
            self._push_frame(piece)

    def _push_frame(self, frame: np.ndarray) -> None:
        p = self._vad.probability(frame)
        bar = SILERO_CLOSE_P if self._in_speech else SILERO_OPEN_P
        if p >= bar:
            if not self._in_speech:
                self._in_speech = True
                self._voiced = self._silent = 0
                self._frames = []
                self._started = time.time()
                self._emit("state", "hearing you")
                self._emit("latency", "Speech detected", 0.0)
            self._frames.append(frame)
            self._voiced += 1
            self._silent = 0
            return
        if not self._in_speech:
            return
        self._frames.append(frame)
        self._silent += 1
        if not (self._voiced >= self._minb and self._silent >= self._hang):
            return
        audio = np.concatenate(self._frames)
        self._in_speech = False
        self._frames = []
        self._voiced = self._silent = 0
        self._on_turn(audio)

    # -- the five stages ---------------------------------------------------
    def _on_turn(self, audio: np.ndarray) -> None:
        t_end = time.perf_counter()
        self._emit("latency", "Speech detected",
                   (time.time() - self._started) * 1000)
        self._emit("latency", "End-of-turn", float(SILENCE_HANGOVER_MS))
        self._emit("state", "transcribing")

        self._preview_decoded = 0
        heard = self.node_stt.transcribe(audio)
        if not heard:
            self._emit("state", "listening")
            return
        if self._is_self_echo(heard):
            self._emit("self", heard)
            self._emit("state", "heard itself — discarded")
            return
        self._emit("live", heard)

        annot = None
        if self.annotator is not None:
            shim = _TurnShim(audio, self._started,
                             int(len(audio) / SAMPLE_RATE * 1000))
            annot = self.annotator.annotate(shim, heard, self._prev_end["t"])
            self._prev_end["t"] = time.time()
            for bad, kind, note in (
                    (is_stock_hallucination(heard, annot.get("wpm")),
                     "environment", "silence artifact — dropped"),
                    (is_echo_garble(heard, annot.get("wpm")),
                     "self", "echo garble — dropped"),
                    (is_own_voice_echo(annot.get("voiceprint"),
                                       self._started),
                     "self", "own voice — dropped")):
                if bad:
                    self._emit(kind, heard)
                    self._emit("state", note)
                    self._emit("live", "")
                    return

        if is_non_speech(heard):            # stage 2: environment
            self._emit("environment", heard)
            self._emit("state", "environment — ignored")
            self._emit("live", "")
            return

        in_window = turn_started_in_followup(self._started,
                                               self._followup_deadline)
        hit = _match_wake(heard)            # stage 4: addressed to us?
        if hit is None and not in_window:
            self._emit("overheard", heard)
            self._emit("state", "overheard — not addressed")
            self._emit("live", "")
            return

        if (annot is not None and hit is None and in_window
                and annot.get("holding")):
            self._hold["text"] = (self._hold["text"] + " " + heard).strip()
            self._hold["deadline"] = time.time() + HOLD_MAX_S
            self._hold["turns"].append(annot)
            self._emit("state", "HOLDING — you seem mid-thought")
            self._emit("live", self._hold["text"])
            return

        command = hit[1] if hit is not None else heard
        if hit is not None:
            self._turns = 0
            self._emit("session", "Wake", f"\u2713 heard {hit[0]!r}")
        self._followup_deadline = 0.0
        if not command:                       # wake phrase and nothing else
            self._emit("live", "")
            self._emit("status", f"{hit[0]} — listening…")
            self._followup_deadline = time.time() + followup_window(turns=1)
            return

        turns = self._hold["turns"] + ([annot] if annot else [])
        if self._hold["text"]:
            command = (self._hold["text"] + " " + command).strip()
            self._hold = {"text": "", "deadline": 0.0, "turns": []}
        self._emit("user", committed_user_text(heard, command))
        self._emit("live", "")
        if closes_conversation(command):    # conversation is a state
            self.node_llm.clear()
            self._turns = 0
            self._followup_deadline = 0.0
            self._emit("session", "Mode", "WAKE \u2014 say the wake phrase")
            self._emit("session", "Wake", "\u2014")
            self._emit("assistant", "Goodbye.")
            self._speak("Goodbye.")
            self._emit("state", "listening")
            return
        self._respond(command, t_end, turns=turns)

    def _respond(self, command: str, t_end: float | None = None,
                 turns: list | None = None) -> None:
        t_end = time.perf_counter() if t_end is None else t_end
        with self._respond_lock:
            self._respond_locked(command, t_end, turns)

    def _respond_locked(self, command: str, t_end: float,
                        turns: list | None) -> None:
        self._emit("state", "thinking")
        image, self._pending_image = self._pending_image, None
        user_text = command
        if self.audio_mode != "plain" and turns and ctx.STRUCTURED_CONTEXT:
            user_text = llm_user_text(command, turns, "turn")
        # the exact payload the agent receives — context line and all — so
        # the GUI can show what was SUBMITTED, not just what was heard
        self._emit("submitted",
                   user_text + ("  [+image]" if image is not None else ""))
        reply = self._answer(user_text, image)
        self._remember(command, reply)
        self._emit("latency", "Reply ready", (time.perf_counter() - t_end) * 1000)
        self._emit("assistant", reply)
        self._emit("state", "speaking")
        self._speak(reply)
        self._emit("latency", "Spoken", (time.perf_counter() - t_end) * 1000)
        self._emit("state", "listening")
        self._turns += 1
        win = followup_window(turns=self._turns,
                              agent_asked=agent_asked_question(reply))
        self._followup_deadline = time.time() + win
        self._emit("session", "Mode",
                   f"FOLLOW-UP \u2014 {win:.0f}s, no wake phrase needed")

    def _answer(self, user_text: str, image) -> str:
        system = SYSTEM_PROMPT + (
            CONTEXT_PROMPT_ADDON
            if ctx.STRUCTURED_CONTEXT and self.audio_mode != "plain" else "")
        if self.extra_prompt:
            system = f"{system}\n{self.extra_prompt}"
        content = self.node_vision.content(user_text, image)
        return self.node_llm.answer(content, system)

    def _remember(self, user_text: str, reply: str) -> None:
        """History carries the PLAIN exchange — the [context:] line rides
        only the live turn. Memory lives on the llm node."""
        self.node_llm.remember(user_text, reply)

    @property
    def _history(self) -> list:
        return self.node_llm.history

    def _tick_hold(self) -> None:
        """An abandoned held thought eventually gets its answer (HOLD_MAX_S)."""
        if self._hold["text"] and time.time() >= self._hold["deadline"]:
            text, turns = self._hold["text"], self._hold["turns"]
            self._hold = {"text": "", "deadline": 0.0, "turns": []}
            self._emit("user", text)
            self._emit("live", "")
            self._respond(text, turns=turns)

    # -- duplex audio pipeline (quasi/full): engine-owned AEC device ------------------
    def _ear_loop_quasi(self) -> None:
        while not self._ear_stop.is_set():
            self._tick_hold()
            if self._replay:
                fr = self._replay.pop(0)
            else:
                try:
                    fr = self._io.q.get(timeout=0.2)
                except queue.Empty:
                    continue
                if self.speaking.is_set():
                    continue                # the speak watcher owns these
            f1 = fr.reshape(-1)
            self._emit("mic", data=f1)
            self._residue = np.concatenate([self._residue, f1])
            while self._residue.size >= self.FRAME:
                piece, self._residue = (self._residue[:self.FRAME],
                                        self._residue[self.FRAME:])
                self._push_frame(piece)

    def _ear_loop_full(self) -> None:
        eng, gov, anchor = self._seng, self._sgov, self._sanchor
        st = {"agg_at": 0.0, "considered": True}
        while not self._ear_stop.is_set():
            try:
                fr = self._io.q.get(timeout=0.2)
                f1 = fr.reshape(-1)
                self._emit("mic", data=f1)
                eng.feed(f1)
                gov.observe(f1)
            except queue.Empty:
                pass
            if self.speaking.is_set():
                continue
            now = time.monotonic()
            try:
                buf_s = float(eng.buffer_seconds)
            except TypeError:
                buf_s = float(eng.buffer_seconds())
            act = gov.action(now, eng.undecoded_seconds,
                             bool(eng.display_text()), buffer_s=buf_s)
            drift = False
            if act == "wait" and anchor.should_flush(eng, now):
                act, drift = "flush", True
            commits: list = []
            if act == "flush":
                commits = eng.flush()
                eng.reset_audio()
                anchor.reset()
            elif act != "wait":
                commits = eng.decode_pass()
            if act != "wait":
                gov.note_commits(len(commits), now)
                if not commits:
                    self._label_q.clear()
            quiet = (act == "wait" and self._agg.turns()
                     and not st["considered"]
                     and now - st["agg_at"] >= 1.5)
            if commits:
                st["agg_at"], st["considered"] = now, False
            for s_ in commits:
                label = (self._label_q.pop(0) if self._label_q
                         else (self._sann.last or {}))
                if (label.get("energy_db", 0.0) < -30.0
                        and is_stock_hallucination(s_, 0)):
                    continue
                fp = label.get("_fp")
                if fp is not None and is_own_voice_echo(
                        [float(x) for x in fp], time.time()):
                    continue
                self._agg.push(sentence_turn(s_, label))
                self._emit("live", self._agg.text())
            boundary = None
            if commits and self._agg.wake() is not None:
                boundary = "addressed command"
            elif ((act == "flush" and not drift) or quiet)                     and self._agg.turns():
                boundary = "long pause"
                if quiet:
                    st["considered"] = True
            if boundary is None:
                continue
            in_window = time.time() < self._followup_deadline
            if boundary == "addressed command":
                if not in_window and len(self._agg.items) > 1:
                    self._agg.items = self._agg.items[-1:]
            elif not in_window:
                self._agg.clear()
                continue
            elif not self._agg.items[-1].get("complete"):
                continue
            utt = self._agg.text()
            turns = list(self._agg.turns())
            self._agg.clear()
            self._emit("live", "")
            self._emit("user", utt)
            if closes_conversation(utt):
                self.node_llm.clear()
                self._followup_deadline = 0.0
                self._emit("assistant", "Goodbye.")
                self._speak("Goodbye.")
                continue
            self._respond(utt, turns=turns)

    def _speak_duplex(self, text: str) -> None:
        """03/04's continuous-watch speak on the engine-owned device: mic
        LIVE throughout, barge per dxr.BARGE_MODE, self-voice fingerprinted."""
        self._last_spoken = text
        self._last_spoken_at = time.time()
        self.speaking.set()
        io = self._io
        # frames queued while the LLM was thinking are USER SPEECH heard
        # before any playback existed — hand them back to the ear loop
        # instead of letting the barge watcher discard them (review #8)
        while True:
            try:
                self._replay.append(io.q.get_nowait())
            except queue.Empty:
                break
        io.clear_barge()
        monitor = BargeMonitor()
        played: list[np.ndarray] = []
        state = {"barged": False, "stop": False}

        def _watch() -> None:
            while not state["stop"]:
                try:
                    fr = io.q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if self.audio_mode == "full" and self._seng is not None:
                    f1 = fr.reshape(-1)
                    self._seng.feed(f1)
                    self._sgov.observe(f1)
                if (dxr.BARGE_MODE == "stop" and not state["barged"]
                        and monitor.feed(fr)):
                    io.interrupt_playback()
                    state["barged"] = True

        w = threading.Thread(target=_watch, daemon=True)
        w.start()
        try:
            for chunk24 in self.node_tts.synth(text):
                if state["barged"]:
                    break
                played.append(chunk24)
                self._emit("audio", text, chunk24)
                if self.play:
                    io.play_chunk(chunk24)
            while self.play and io.is_playing() and not state["barged"]:
                time.sleep(0.02)
            time.sleep(0.1)
        finally:
            state["stop"] = True
            w.join(timeout=0.5)
            if played:
                a16 = resample_poly(np.concatenate(played), up=2, down=3)
                _SELF_VOICE["fp"] = TurnAnnotator.fingerprint(
                    a16.astype(np.float32))
                _SELF_VOICE["until"] = time.time() + SELF_ECHO_WINDOW_S
            self.speaking.clear()
            self._last_spoken_at = time.time()

    def shutdown(self) -> None:
        """Idempotent teardown — Stop/Start used to leak a whole engine:
        live ear thread, open duplex device, immortal preview loop (review
        2026-09-02, #5). Safe to call twice."""
        self._shutdown = True
        self._ear_stop.set()
        t = self._ear_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)
        self._ear_thread = None
        if self._io is not None:
            try:
                self._io.interrupt_playback()
                self._io.__exit__(None, None, None)
            except Exception:
                pass
            self._io = None
        self.speaking.clear()

    def interrupt(self) -> None:
        """Force Listen: cut current playback immediately (review #10)."""
        if self._io is not None:
            self._io.interrupt_playback()
        else:
            try:
                sd.stop()
            except Exception:
                pass
        self.drain_input()

    # -- output 2: audio ---------------------------------------------------
    def _speak(self, text: str) -> None:
        """Faithful port of the shipped companion's speak() — the solved setup.

        Everything here exists because its absence was once a live bug:

        * capture closes for SYNTHESIS as well as playback (`paused_capture`
          wrapped the whole generator) — the flag goes up before Kokoro runs;
        * the input queue is DRAINED on entry and again on exit, so audio that
          leaked in around the closure is discarded, not transcribed later —
          the backlog behind the self-conversation loop;
        * chunk N plays while chunk N+1 is still generating, which is the
          difference between speech that starts in ~1s and a mute app that is
          "synthesising";
        * 120 ms after the last sample, because the room keeps saying it after
          the speaker stops.
        """
        if not text:
            return
        if self._io is not None:
            return self._speak_duplex(text)
        self._last_spoken = text
        self._last_spoken_at = time.time()
        self.speaking.set()
        self.drain_input()
        started = False
        try:
            for chunk in self.node_tts.synth(text):
                self._emit("audio", text, chunk)
                if self.play:
                    if started:
                        sd.wait()          # chunk N finishes while N+1 was made
                    sd.play(chunk, TTS_RATE)
                    started = True
            if started and self.play:
                sd.wait()
                time.sleep(0.12)           # let the speaker and the room drain
        finally:
            self._in_speech = False
            self._frames = []
            self._residue = np.zeros(0, dtype=np.float32)
            self.drain_input()
            self.speaking.clear()
            self._last_spoken_at = time.time()

    def _is_self_echo(self, heard: str) -> bool:
        """Ours or theirs? Half duplex should never need this — but a file
        replay, a shared output device, or a future full-duplex caller can all
        deliver our own voice back, and answering yourself does not stop."""
        if not self._last_spoken or not heard.strip():
            return False
        if (time.time() - self._last_spoken_at > self.SELF_ECHO_GRACE_S
                and not self.speaking.is_set()):
            return False

        def norm(t: str) -> str:
            return " ".join("".join(c for c in t.lower()
                                    if c.isalnum() or c.isspace()).split())

        a, b = norm(heard), norm(self._last_spoken)
        if not a:
            return False
        return a in b or difflib.SequenceMatcher(None, a, b).ratio() >= 0.65

__all__ = ["GemmaMultimodal", "Event"]
