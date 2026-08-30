#!/usr/bin/env python3
"""Jaeger Voice Architecture Test — one app, two selectable backends.

Backend A: pywhispercpp -> llama.cpp -> Kokoro (streamed)
Backend B: MiniCPM-o 4.5 native speech-to-speech (in-process, no server)

Both share this file's microphone, speaker, turn detector, prompts, logging and
scoring, so a difference in the numbers is a difference in architecture rather
than in plumbing.

    python app.py                 # pick the backend yourself
    python app.py --backend B
    python app.py --blind         # backend chosen at random, revealed after rating
    python app.py --duplex        # backend B uses the engine's full-duplex API

Type commands at the prompt: s=start turn-based listening, 1-6=run a scenario,
i=force interrupt, c=clear conversation, e=export, q=quit.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import voice_concurrent_fullduplex as _app          # noqa: E402
import metrics as M                                 # noqa: E402
from voice_concurrent_fullduplex import SharedAudio, TurnDetector, CAPTURE_RATE, PLAYBACK_RATE, FRAME_MS  # noqa: E402
from backends.legacy_streaming import (             # noqa: E402
    LegacySequentialBackend, LegacyStreamingBackend)
from backends.minicpm import MiniCPMOBackend        # noqa: E402
import sysmon                                       # noqa: E402
from scenarios import SCENARIOS, BY_KEY, RATING_DIMENSIONS  # noqa: E402
from voice_concurrent_fullduplex import calibrate_noise_floor, speech_level  # noqa: E402

BACKEND_DESC = {
    "A0": "pywhispercpp + llama.cpp + Kokoro, sequential request/response",
    "A1": "pywhispercpp + llama.cpp + Kokoro, concurrent event-driven",
    "B": "MiniCPM-o 4.5 native speech-to-speech",
}
BACKENDS = ("A0", "A1", "B")

RESULTS = Path(__file__).resolve().parent / "results"
LEGACY_LLM = _app.LLMS[_app.DEFAULT_LLM].path      # --llm overrides
OMNI_LLM = Path.home() / "models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q8_0.gguf"

# Consecutive voiced frames during playback before we call it a barge-in.
# Too low and the assistant's own room echo cancels it; too high and the
# interruption latency we are trying to measure is dominated by this constant.
BARGE_FRAMES = 4


class ABTestApp:
    def __init__(self, args) -> None:
        self.args = args
        self.console = Console()
        self.blind = args.blind
        self.backend_label = args.backend or random.choice(BACKENDS)
        self.session_dir = RESULTS / (
            datetime.now().strftime("%Y-%m-%d_%H%M%S") + f"_session_{self.backend_label if not self.blind else 'blind'}")
        self.log = M.EventLog(self.session_dir, self.backend_label)
        self.transcript: list[tuple[str, str]] = []
        self.user_audio: list[np.ndarray] = []
        self.assistant_audio: list[np.ndarray] = []
        self.latency = {k: None for k in (
            "speech_detected", "end_of_turn", "first_semantic",
            "first_audio_generated", "first_audio_played")}
        self.state = "IDLE"
        self.phase = "idle"
        self.phase_at = time.perf_counter()
        self.provisional = ""
        self.note = ""
        self.listening = False
        self.scenario = None
        self.backend = None
        self.audio = None
        self.turn_det = None
        self._turn_t0 = None
        self._voiced_during_playback = 0
        self._stop = asyncio.Event()
        self._pending_cmds: list[str] = []
        self._cmd_lock = threading.Lock()
        self.hw = _app.hardware_describe(omni_model=OMNI_LLM, llm_model=LEGACY_LLM)
        self.cold_start_s = None      # model load, measured and reported apart
        self.sysmon = sysmon.SystemMonitor()

    # -- lifecycle ---------------------------------------------------------
    def make_backend(self):
        if self.backend_label == "A0":
            return LegacySequentialBackend(LEGACY_LLM)
        if self.backend_label == "A1":
            return LegacyStreamingBackend(LEGACY_LLM, self.audio,
                                          noise_floor=self.noise_threshold)
        return MiniCPMOBackend(OMNI_LLM, work_dir=self.session_dir / "omni_work",
                                   duplex=self.args.duplex)

    async def start(self) -> None:
        self.backend = self.make_backend()
        self.backend.subscribe_events(self.on_backend_event)
        self.backend.subscribe_audio_output(self.on_backend_audio)
        self.state = "LOADING MODELS"
        # Cold start is measured separately so it never contaminates a
        # conversational latency number.
        t0 = time.perf_counter()
        await self.backend.start()
        self.cold_start_s = round(time.perf_counter() - t0, 2)
        self.log.mark("cold_start_complete", seconds=self.cold_start_s)
        self.state = "READY"

    def on_backend_event(self, name: str, **data) -> None:
        if name == "assistant_text":
            self.provisional = ""
            self.transcript.append(("Assistant", data.get("text", "")))
            return
        if name == "user_text":                      # what it actually heard
            self.provisional = ""
            self.transcript.append(("User", data.get("text", "")))
            return
        if name == "ui_provisional":                 # partial, before it commits
            self.provisional = data.get("text", "")
            return
        if name == M.FAILURE:
            self.note = f"{data.get('kind','error')}: {data.get('detail','')}"
        if name == "ui_phase":
            self.phase = data.get("phase", "")
            self.phase_at = time.perf_counter()
            return
        if name == "duplex_frame":
            return
        t = self.log.mark(name, **data)
        if name in (M.LLM_FIRST_TOKEN, M.ASR_FINAL) and self.latency["first_semantic"] is None:
            self.latency["first_semantic"] = self._since_turn(t)
        if name in (M.TTS_FIRST_CHUNK, M.MODEL_AUDIO_FIRST_CHUNK) and \
                self.latency["first_audio_generated"] is None:
            self.latency["first_audio_generated"] = self._since_turn(t)

    def on_backend_audio(self, pcm: np.ndarray, generation: int) -> None:
        self.assistant_audio.append(np.asarray(pcm, dtype=np.float32).reshape(-1))
        if not self.backend.manages_own_playback:
            self.audio.play(pcm, generation=None)

    def _since_turn(self, t: float) -> float | None:
        return None if self._turn_t0 is None else round((t - self._turn_t0) * 1000, 1)

    # -- the concurrent tasks ---------------------------------------------
    async def mic_task(self) -> None:
        """TASK: microphone + VAD + barge-in detection. Never blocks on inference."""
        loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            try:
                frame = await loop.run_in_executor(None, self.audio.mic_q.get, True, 0.2)
            except Exception:
                continue
            if frame is None:
                continue
            self.user_audio.append(frame)
            # Only while listening — otherwise a backend with its own VAD
            # replies while the UI says the microphone is idle.
            if self.listening:
                await self.backend.push_audio(frame)

            # Barge-in: voiced audio arriving while the assistant is speaking.
            if self.audio.is_playing():
                if self.turn_det.is_voiced(frame) and \
                        speech_level(frame.reshape(-1, 1), len(frame)) >= self.noise_threshold:
                    self._voiced_during_playback += 1
                    if self._voiced_during_playback == BARGE_FRAMES:
                        await self.handle_barge_in()
                else:
                    self._voiced_during_playback = 0
                continue
            self._voiced_during_playback = 0

            if not self.listening:
                continue
            ev = self.turn_det.push(frame)
            if ev == "start":
                self.state = "USER SPEAKING"
                self.log.next_turn()
                self._turn_t0 = self.log.mark(M.SPEECH_START)
                self.latency = {k: None for k in self.latency}
                self.latency["speech_detected"] = 0.0
            elif ev == "end":
                audio = self.turn_det.audio()
                trailing = self.turn_det.trailing_silence_s()
                # Stamp when the user actually stopped making sound, separately
                # from when the detector concluded it. The gap is the endpoint's
                # own cost and it is the cascade's single biggest latency.
                self.log.mark(M.LAST_MEANINGFUL_AUDIO,
                              _backdate_s=trailing)
                t_end = self.log.mark(M.SPEECH_END, trailing_silence_ms=trailing * 1000)
                self.latency["end_of_turn"] = self._since_turn(t_end)
                self.turn_det.reset()
                self.state = "THINKING"
                if speech_level(audio.reshape(-1, 1), CAPTURE_RATE // 33) >= self.noise_threshold:
                    asyncio.create_task(self.respond(audio))
                else:
                    self.state = "LISTENING"

    async def respond(self, audio: np.ndarray) -> None:
        try:
            await self.backend.on_turn_end(audio)
        except Exception as exc:
            self.log.fail("model_error", str(exc))
        finally:
            self.state = "LISTENING" if self.listening else "READY"

    async def handle_barge_in(self) -> None:
        self.log.mark(M.BARGE_IN)
        self.state = "INTERRUPTED"
        await self.backend.interrupt()
        self.audio.flush_playback()
        self.log.mark(M.ASSISTANT_AUDIO_STOPPED)

    async def playback_watch_task(self) -> None:
        """TASK: notice when audible speech actually starts and stops."""
        was = False
        while not self._stop.is_set():
            now = self.audio.is_playing()
            if now and not was:
                t = self.log.mark(M.PLAYBACK_STARTED)
                if self.latency["first_audio_played"] is None:
                    self.latency["first_audio_played"] = self._since_turn(t)
                if self.log.first(M.BARGE_IN, self.log.turn) is not None:
                    self.log.mark(M.NEXT_RESPONSE_AUDIO_STARTED)
                self.state = "ASSISTANT SPEAKING"
            elif was and not now:
                self.log.mark(M.PLAYBACK_STOPPED)
                self.state = "LISTENING" if self.listening else "READY"
            was = now
            await asyncio.sleep(0.01)

    async def command_task(self) -> None:
        while not self._stop.is_set():
            with self._cmd_lock:
                cmds, self._pending_cmds = self._pending_cmds, []
            for c in cmds:
                await self.handle_command(c)
            await asyncio.sleep(0.05)

    async def handle_command(self, cmd: str) -> None:
        cmd = cmd.strip().lower()
        if cmd in ("q", "quit"):
            self._stop.set()
        elif cmd in ("s", "start"):
            self.listening = True
            self.state = "LISTENING"
            self.phase, self.phase_at = "listening", time.perf_counter()
            self.turn_det.reset()
        elif cmd in ("x", "stop"):
            self.listening = False
            self.state = "READY"
        elif cmd in ("c", "clear"):
            await self.backend.reset_conversation()
            self.transcript.clear()
        elif cmd in ("i", "interrupt"):
            await self.handle_barge_in()
        elif cmd in ("e", "export"):
            self.export()
        elif cmd in BY_KEY:
            self.scenario = BY_KEY[cmd]
            self.listening = True
            self.state = "LISTENING"
            self.turn_det.reset()

    def stdin_thread(self) -> None:
        for line in sys.stdin:
            with self._cmd_lock:
                self._pending_cmds.append(line)
            if line.strip().lower() in ("q", "quit"):
                return

    # -- UI ----------------------------------------------------------------
    def render(self):
        head = Table.grid(padding=(0, 2))
        shown = "?? (blind)" if self.blind else {
            "A0": "A0 — Whisper + LLM + Kokoro (sequential)",
            "A1": "A1 — Whisper + LLM + Kokoro (concurrent)",
            "B": "B — MiniCPM-o 4.5 (native speech-to-speech)",
        }[self.backend_label]
        head.add_row("Backend", Text(shown, style="bold cyan"))
        head.add_row("Model status", Text(self.backend.status() if self.backend else "…",
                                          style="green" if self.state != "LOADING MODELS" else "yellow"))
        head.add_row("Microphone", Text("ACTIVE" if self.listening else "idle",
                                        style="green" if self.listening else "dim"))
        head.add_row("Full duplex", Text(
            "yes" if (self.backend and self.backend.full_duplex) else "no (turn-based)",
            style="green" if (self.backend and self.backend.full_duplex) else "yellow"))
        head.add_row("State", Text(self.state, style="bold"))
        held = time.perf_counter() - self.phase_at
        head.add_row("Now", Text(f"{self.phase}   {held:4.1f}s",
                                 style="bold yellow" if held > 1.5 else "bold green"))

        live_zone = (Text(self.provisional + " ▌", style="italic")
                     if self.provisional else Text("—  (listening)", style="dim"))
        committed = Table.grid(padding=(0, 1))
        for who, what in self.transcript[-8:]:
            committed.add_row(
                Text(f"{who}:", style="bold magenta" if who == "User" else "bold green"),
                Text(what[:400]))
        if not self.transcript:
            committed.add_row(Text("—", style="dim"),
                              Text("nothing committed yet", style="dim"))

        lat = Table.grid(padding=(0, 2))
        labels = [("Speech detected", "speech_detected"),
                  ("End-of-turn detected", "end_of_turn"),
                  ("First semantic output", "first_semantic"),
                  ("First audio generated", "first_audio_generated"),
                  ("First audio played", "first_audio_played")]
        for label, key in labels:
            v = self.latency[key]
            lat.add_row(label, Text(f"{v:>8.0f} ms" if v is not None else "       — ",
                                    style="bold" if key == "first_audio_played" else ""))

        sysline = self.sysmon.samples[-1] if self.sysmon.samples else {}
        lat.add_row("Process RSS",
                    Text(f"{sysline.get('process_rss_gb', 0):>8.1f} GB"))
        foot = Text("s start   x stop   1-7 scenario   i interrupt   "
                    "c clear   e export   q quit", style="dim")
        note = getattr(self, "note", "")
        panels = [
            Panel(head, title="Jaeger Voice Architecture Test", border_style="cyan"),
            Panel(committed, title="COMMITTED", border_style="white"),
            Panel(live_zone, title="LIVE — forming now", border_style="yellow"),
            Panel(lat, title="LATENCY", border_style="white"),
        ]
        if self.scenario:
            s = self.scenario
            sc = Table.grid(padding=(0, 1))
            sc.add_row(Text("Say:", style="bold"), Text(s.say))
            if s.then:
                sc.add_row(Text("Then:", style="bold"), Text(s.then))
            sc.add_row(Text("Probes:", style="dim"), Text(s.probes, style="dim"))
            panels.append(Panel(sc, title=f"SCENARIO {s.key} — {s.title}",
                                border_style="yellow"))
        if note:
            panels.append(Panel(Text(note, style="yellow"), border_style="yellow"))
        panels.append(Panel(foot, border_style="dim"))
        return Group(*panels)

    async def ui_task(self) -> None:
        with Live(self.render(), console=self.console, refresh_per_second=8) as live:
            while not self._stop.is_set():
                live.update(self.render())
                await asyncio.sleep(0.12)

    # -- results -----------------------------------------------------------
    def export(self) -> dict:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        computed = M.compute(self.log)
        (self.session_dir / "metrics.json").write_text(json.dumps(computed, indent=2))
        (self.session_dir / "metadata.json").write_text(json.dumps({
            "backend": self.backend_label,
            "backend_description": BACKEND_DESC[self.backend_label],
            "blind": self.blind,
            "full_duplex": bool(self.backend and self.backend.full_duplex),
            "duplex_requested": self.args.duplex,
            "started_wall": self.log.wall_start,
            "started_iso": datetime.fromtimestamp(self.log.wall_start).isoformat(),
            "scenario": self.scenario.key if self.scenario else None,
            "cold_start_seconds": self.cold_start_s,
            "legacy_llm": str(LEGACY_LLM),
            "hardware": self.hw,
            "system_during_run": self.sysmon.summary(),
        }, indent=2, default=str))
        if self.user_audio:
            sf.write(self.session_dir / "user_audio.wav",
                     np.concatenate(self.user_audio), CAPTURE_RATE)
        if self.assistant_audio:
            sf.write(self.session_dir / "assistant_audio.wav",
                     np.concatenate(self.assistant_audio), PLAYBACK_RATE)
        (self.session_dir / "transcript.txt").write_text(
            "\n".join(f"{who}: {what}" for who, what in self.transcript))
        return computed

    def rating_screen(self) -> None:
        """Scores first, reveal second — otherwise knowing which system is
        running biases every subjective number."""
        self.console.print()
        self.console.rule("[bold]Rate this conversation (1-10, blank to skip)")
        scores = {}
        for key, label in RATING_DIMENSIONS:
            while True:
                raw = self.console.input(f"  {label:<24} ").strip()
                if raw == "":
                    scores[key] = None
                    break
                if raw.isdigit() and 1 <= int(raw) <= 10:
                    scores[key] = int(raw)
                    break
                self.console.print("    [red]enter 1-10, or blank to skip")
        notes = self.console.input("  Notes                    ").strip()
        (self.session_dir / "ratings.json").write_text(json.dumps({
            "backend": self.backend_label, "blind": self.blind,
            "scores": scores, "notes": notes,
        }, indent=2))

        self.console.rule("[bold green]Reveal")
        self.console.print(
            f"  That was Backend [bold cyan]{self.backend_label}[/] — "
            + BACKEND_DESC[self.backend_label])

    async def run(self) -> None:
        self.console.rule("[bold]Hardware")
        self.console.print(_app.hardware_render(self.hw))
        self.console.print()
        # Only require what this run actually loads — a missing MiniCPM must
        # not block an A0/A1 session, and vice versa.
        needed = {k: v for k, v in self.hw.get("models", {}).items()
                  if (k == "minicpm_o_45") == (self.backend_label == "B")}
        _app.hardware_require({**self.hw, "models": needed})

        with SharedAudio() as audio:
            self.audio = audio
            self.console.print("[yellow]Calibrating room noise, stay quiet…")
            self.noise_threshold = calibrate_noise_floor(
                lambda: _try_get(audio.mic_q), CAPTURE_RATE * FRAME_MS // 1000,
                label="gate")
            self.turn_det = TurnDetector(self.noise_threshold)
            audio.drain_mic()

            self.console.print("[yellow]Loading backend (cold start, timed separately)…")
            self.sysmon.start()
            await self.start()
            self.console.print(f"[green]Cold start: {self.cold_start_s}s "
                               "(excluded from conversation latency)")

            threading.Thread(target=self.stdin_thread, daemon=True).start()
            tasks = [asyncio.create_task(t()) for t in (
                self.mic_task, self.playback_watch_task, self.command_task, self.ui_task)]
            if self.backend.full_duplex:
                tasks.append(asyncio.create_task(self.backend.duplex_pump()))
            await self._stop.wait()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.backend.stop()
            self.sysmon.stop()

        computed = self.export()
        self.log.close()
        self.console.print()
        self.console.rule("[bold]Session metrics")
        for k, v in computed["summary"].items():
            self.console.print(f"  {k:<38} {v}")
        if computed["failure_total"]:
            self.console.print(f"  [red]failures: {computed['failures']}")
        self.console.print(f"\n  raw data → {self.session_dir}")
        if self.transcript and not self.args.no_rating:
            self.rating_screen()


def _try_get(q):
    try:
        return q.get(timeout=0.1)
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["A0", "A1", "B"],
                    help="A0 sequential cascade, A1 concurrent cascade, "
                         "B MiniCPM-o. Omit to be chosen for you.")
    ap.add_argument("--blind", action="store_true",
                    help="hide which backend is running until after you rate it")
    ap.add_argument("--duplex", action="store_true",
                    help="backend B uses the engine's full-duplex API (experimental)")
    _app.add_argument(ap)
    ap.add_argument("--no-rating", action="store_true",
                    help="skip the scoring screen — just have a conversation. "
                         "Metrics are still written to results/.")
    args = ap.parse_args()
    if args.blind and args.backend:
        print("--blind picks the backend itself; drop --backend", file=sys.stderr)
        return 2
    # A0 and A1 must run the SAME model or the comparison measures the model
    # rather than the architecture. One flag drives both.
    global LEGACY_LLM
    LEGACY_LLM = _app.resolve(args.llm).path
    app = ABTestApp(args)
    try:
        asyncio.run(app.run())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
