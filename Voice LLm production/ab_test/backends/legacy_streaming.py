"""LegacyStreamingBackend — the same three models, concurrently.

Same pywhispercpp, same llama.cpp, same Kokoro as LegacySequentialBackend. The
only thing that changed is that they stopped waiting for each other:

    MIC  ────────────────────────────────────────────────►   (never closes)
          ASR ──────────►
                   LLM ─────────────────────────────────►
                        TTS ───►   TTS ───►   TTS ───►
                             PLAY ────────────────────────►

The sequential version is preserved unmodified in legacy.py and re-exported
here as LegacySequentialBackend, so both run behind one interface and the A/B
harness can score them against each other.

What overlaps, and what genuinely cannot:

  * TTS of phrase N overlaps LLM generation of phrase N+1.        (real win)
  * Playback of phrase N overlaps synthesis of phrase N+1.        (real win)
  * Mic capture overlaps everything, always.                      (real win)
  * ASR still cannot overlap the LLM for the same turn — the model needs a
    stable transcript. The installed pywhispercpp has no partial-transcript
    API, so pretending otherwise would mean feeding the LLM text that may be
    revised, with no correction path. Left sequential on purpose.
"""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from .base import VoiceBackend
from .legacy import LegacyVoiceBackend as _Sequential
import metrics as M
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from voice_concurrent_fullduplex import (
    E, StreamingConfig, ConversationManager, PhraseChunker, BoundedQueue,
    ASRWorker, EchoGuard, LLMWorker, PlaybackWorker, TTSWorker, VADWorker,
    FRAME_SAMPLES)


class LegacySequentialBackend(_Sequential):
    """The original request/response pipeline, unchanged. Kept for comparison."""
    label = "A0"


# Event names that map onto the shared A/B metrics vocabulary, so streaming runs
# land in the same results schema as everything else.
_METRIC_MAP = {
    E.ASR_FINAL: M.ASR_FINAL,
    E.ASR_PROVISIONAL: M.ASR_PARTIAL,
    E.LLM_FIRST_TOKEN: M.LLM_FIRST_TOKEN,
    E.LLM_GENERATION_COMPLETE: M.LLM_LAST_TOKEN,
    E.TTS_STARTED: M.TTS_REQUEST_STARTED,
    E.TTS_AUDIO_READY: M.TTS_FIRST_CHUNK,
    E.USER_INTERRUPTED: M.BARGE_IN,
    E.GENERATION_CANCELLED: M.CANCEL_REQUESTED,
    E.PLAYBACK_FLUSHED: M.ASSISTANT_AUDIO_STOPPED,
}

# A cascade can only ever cancel at the application level: llama.cpp did not
# "notice" you talking, we stopped reading its stream. Labelled accordingly so
# the report cannot overstate it.
_APP_LEVEL = {
    E.GENERATION_CANCELLED: M.GENERATED_AUDIO_CANCELLED,
    E.PLAYBACK_FLUSHED: M.SPEAKER_PLAYBACK_CANCELLED,
}


class LegacyStreamingBackend(VoiceBackend):
    label = "A1"
    # The mic genuinely never closes and barge-in is handled mid-utterance, but
    # ASR cannot consume audio while the LLM runs for the same turn. Reporting
    # True here would overstate it.
    full_duplex = False
    manages_own_playback = True

    def __init__(self, llm_path: Path, audio, cfg: StreamingConfig | None = None,
                 noise_floor: float = 0.012, voice: str = "af_heart") -> None:
        super().__init__()
        self.llm_path = Path(llm_path)
        self.audio = audio                       # shared SharedAudio instance
        self.cfg = cfg or StreamingConfig()
        self.noise_floor = noise_floor
        self.voice = voice
        self.bus = E.EventBus()
        self.tracker = E.GenerationTracker(self.bus)
        self.manager = ConversationManager(self.bus, self.cfg, self.tracker)
        self.frames = BoundedQueue(self.cfg.queues.audio_frames, "frames")
        self.echo = EchoGuard()
        self.chunker = PhraseChunker(self.cfg.chunker)
        self._workers: list = []
        self._status = "LOADING"
        self.bus.subscribe_all(self._relay)

    # -- bridge the internal bus to the harness's event log -----------------
    # Events the UI shows so you are never left guessing whether it heard you.
    _UI_PHASE = {
        E.USER_SPEECH_STARTED: "hearing you…",
        E.USER_SPEECH_PROBABLY_ENDED: "…finished?",
        E.USER_HESITATION_DETECTED: "hearing you… (paused)",
        E.USER_TURN_FINALIZED: "transcribing…",
        E.ASR_STARTED: "transcribing…",
        E.ASR_FINAL: "thinking…",
        E.LLM_FIRST_TOKEN: "replying…",
        E.TTS_STARTED: "speaking…",
        E.LLM_GENERATION_COMPLETE: "listening",
        E.PLAYBACK_FLUSHED: "listening",
    }

    def _relay(self, ev) -> None:
        mapped = _METRIC_MAP.get(ev.name)
        if mapped:
            payload = {k: v for k, v in ev.data.items()
                       if k not in ("pcm", "audio")}
            self._emit(mapped, **payload)
        extra = _APP_LEVEL.get(ev.name)
        if extra:
            self._emit(extra, source="application")
        phase = self._UI_PHASE.get(ev.name)
        if phase:
            self._emit("ui_phase", phase=phase)
        if ev.name == E.ASR_PROVISIONAL and ev.data.get("text"):
            self._emit("ui_provisional", text=ev.data["text"])
        if ev.name == E.ASR_FINAL and ev.data.get("text"):
            self._emit("user_text", text=ev.data["text"])
        if ev.name == E.LLM_GENERATION_COMPLETE and ev.data.get("text"):
            self._emit("assistant_text", text=ev.data["text"])
        elif ev.name == E.WORKER_ERROR:
            kind = {"ASR": "asr_error", "LLM": "model_error",
                    "TTS": "tts_failure", "AUDIO": "audio_underrun"}.get(
                        ev.data.get("stage", ""), "model_error")
            self._emit(M.FAILURE, kind=kind, detail=ev.data.get("detail", ""))

    async def start(self) -> None:
        await asyncio.get_running_loop().run_in_executor(None, self._load)
        self._status = "READY"

    def _load(self) -> None:
        from pywhispercpp.model import Model as STTModel
        from llama_cpp import Llama
        from kokoro import KPipeline

        stt = STTModel(self.cfg.asr.model, print_realtime=False,
                       print_progress=False, single_segment=False, no_context=True)
        stt.transcribe(np.zeros(16000, dtype=np.float32), language="en")

        llm = Llama(model_path=str(self.llm_path), n_ctx=4096,
                    n_gpu_layers=-1, verbose=False)
        llm.create_chat_completion(messages=[{"role": "user", "content": "hi"}],
                                   max_tokens=1, temperature=0.0)

        tts = KPipeline(lang_code="a")
        list(tts("Ready.", voice=self.voice))

        vad = VADWorker(self.bus, self.cfg, self.frames, self.noise_floor,
                        self.echo, self.audio.is_playing)
        asr = ASRWorker(self.bus, self.cfg, self.manager.asr_jobs, stt)
        llm_w = LLMWorker(self.bus, self.cfg, self.manager.llm_jobs, llm,
                          self.chunker, self.tracker)
        tts_w = TTSWorker(self.bus, self.manager.tts_jobs, tts, self.voice,
                          self.tracker)
        play = PlaybackWorker(self.bus, self.cfg, self.manager.playback_jobs,
                              self.audio, self.tracker, self.echo,
                              on_played=self._emit_audio)

        # Live-feed in-speech frames to ASR so it transcribes during the turn
        # (accurate-model provisional text + near-constant ASR_FINAL latency).
        vad.live_feed = asr.feed_live
        self.manager.asr_worker = asr
        self.manager.playback_worker = play
        self._llm_worker = llm_w
        self._workers = [vad, asr, llm_w, tts_w, play]
        for w in self._workers:
            w.start()

    async def stop(self) -> None:
        for w in self._workers:
            w.stop()
        for w in self._workers:
            w.join(timeout=2)
        self._status = "STOPPED"

    async def push_audio(self, pcm_chunk: np.ndarray) -> None:
        """Mic frames, always accepted — including while the assistant speaks."""
        if not self.frames.put(np.asarray(pcm_chunk, dtype=np.float32).reshape(-1)):
            self._emit(M.FAILURE, kind="audio_overrun",
                       detail=f"frame queue full, drops={self.frames.drops}")

    async def interrupt(self) -> None:
        self.bus.publish(E.USER_INTERRUPTED)

    async def reset_conversation(self) -> None:
        self.tracker.cancel_current("reset")
        for q in (self.manager.asr_jobs, self.manager.llm_jobs,
                  self.manager.tts_jobs, self.manager.playback_jobs):
            q.clear()
        if hasattr(self, "_llm_worker"):
            self._llm_worker.reset_history()
        self.manager.transcript.clear()

    async def on_turn_end(self, audio: np.ndarray) -> None:
        """No-op: this backend detects its own turns from the frame stream.

        The harness's shared turn detector still runs for measurement, but it
        must not drive this pipeline or turns would be finalized twice.
        """

    def status(self) -> str:
        errs = ", ".join(f"{k} ERROR" for k in self.manager.errors)
        return f"{self._status} ({errs})" if errs else self._status

    def state_flags(self) -> dict:
        return self.manager.snapshot()

    def queue_stats(self) -> list[dict]:
        stats = self.manager.queue_stats()
        stats.append(self.frames.stats())
        return stats

    def buffered_audio_ms(self) -> float:
        return (self.manager.playback_worker.buffered_ms
                if self.manager.playback_worker else 0.0)
