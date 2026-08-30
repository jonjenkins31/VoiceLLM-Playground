"""Backend A0 — the companion half-duplex pipeline, measured. The control.

This does not re-implement the sequential cascade: it imports the app's actual
functions and runs them —

    va.load_llm()        the app's llama.cpp loading + warm-up
    va.load_tts()        the app's Kokoro loading + warm-up
    va.think()           the app's LLM call: create_chat_completion awaited to
                         COMPLETION, then clean_for_tts. Nothing is spoken
                         until the model has finished writing. That serial
                         barrier is the thing A0 exists to measure.
    va.trim_history()    the app's history bounding

so a benchmark result for A0 is a result for the companion app's brain, not
for a copy of it. (An earlier version of this file was a re-implementation and
drifted: it streamed the LLM — A1's contribution — which made the A0->A1
comparison measure almost nothing. Importing the app makes that drift
impossible; a guard test also forbids any LLM streaming flag in this file.)

Two deliberate differences from running the app directly, both required for the
comparison to be about architecture rather than product design:

  * no wake word — every backend hears every turn
  * the harness owns mic and speaker (one shared audio stack for A0/A1/B), so
    the app's MicStream/speak() are not used; TTS audio is emitted to the
    harness playback queue instead
"""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import voice_companion_sequential_halfduplex as va      # the real app  # noqa: E402
from .base import VoiceBackend              # noqa: E402
import metrics as M                         # noqa: E402

CAPTURE_RATE = 16000


class LegacyVoiceBackend(VoiceBackend):
    label = "A0"
    full_duplex = False          # the mic keeps recording, but this pipeline
                                 # cannot consume audio while the LLM/TTS run

    def __init__(self, llm_path: Path, voice: str | None = None) -> None:
        super().__init__()
        # --llm drives the same global the app's own main() sets.
        va.LLM_MODEL_PATH = Path(llm_path)
        self.voice = voice or va.KOKORO_VOICE
        self.history: list[dict] = [
            {"role": "system", "content": va.SYSTEM_PROMPT}]
        self._cancel = threading.Event()
        self._generation = 0
        self._busy = threading.Lock()
        self._status = "LOADING"

    async def start(self) -> None:
        await asyncio.get_running_loop().run_in_executor(None, self._load)
        self._status = "READY"

    def _load(self) -> None:
        from pywhispercpp.model import Model as STTModel

        self.stt = STTModel(va.STT_MODEL, print_realtime=False,
                            print_progress=False, single_segment=True,
                            no_context=True)
        self.stt.transcribe(np.zeros(CAPTURE_RATE, dtype=np.float32),
                            language="en")
        self.llm = va.load_llm()             # the app's loader, warmed
        self.tts = va.load_tts()             # the app's loader, warmed

    async def stop(self) -> None:
        self._cancel.set()
        self._status = "STOPPED"

    async def push_audio(self, pcm_chunk: np.ndarray) -> None:
        # No streaming ingress — the app transcribes complete utterances. The
        # shared TurnDetector accumulates and calls on_turn_end.
        return

    async def interrupt(self) -> None:
        self._emit(M.CANCEL_REQUESTED)
        self._cancel.set()
        self._generation += 1

    async def reset_conversation(self) -> None:
        self.history = [{"role": "system", "content": va.SYSTEM_PROMPT}]

    def status(self) -> str:
        return self._status

    async def on_turn_end(self, audio: np.ndarray) -> None:
        self._cancel.clear()
        gen = self._generation
        await asyncio.get_running_loop().run_in_executor(
            None, self._respond, audio, gen)

    # -- the app's pipeline, stage by stage, on a worker thread --------------
    def _respond(self, audio: np.ndarray, gen: int) -> None:
        with self._busy:
            # 1. ASR — the app's accurate pass. The serial barrier begins.
            try:
                segs = self.stt.transcribe(audio, language="en")
                text = " ".join(s.text for s in segs).strip()
            except Exception as exc:
                self._emit(M.FAILURE, kind="asr_error", detail=str(exc))
                return
            if not text or self._cancel.is_set():
                return
            self._emit(M.ASR_FINAL, text=text)
            self._emit("user_text", text=text)

            # 2. LLM — the app's own think(): awaited to completion, NOT
            #    streamed. First and last token land together because there is
            #    no token stream to observe.
            try:
                reply = va.think(self.llm, self.history, text)
                self.history = va.trim_history(self.history)
            except Exception as exc:
                self._emit(M.FAILURE, kind="model_error", detail=str(exc))
                return
            if self._cancel.is_set() or not reply:
                return
            self._emit(M.LLM_FIRST_TOKEN)
            self._emit(M.LLM_LAST_TOKEN)

            # 3. TTS — only now, on the complete reply, with the app's Kokoro
            #    pipeline. Audio goes to the shared harness playback queue.
            self._emit(M.TTS_REQUEST_STARTED, text=reply)
            try:
                for r in self.tts(reply, voice=self.voice):
                    if self._cancel.is_set() or gen != self._generation:
                        return
                    if r.audio is None:
                        continue
                    self._emit(M.TTS_FIRST_CHUNK)
                    self._emit_audio(np.asarray(r.audio, dtype=np.float32), gen)
            except Exception as exc:
                self._emit(M.FAILURE, kind="tts_failure", detail=str(exc))
                return
            self._emit(M.TTS_COMPLETE)
            self._emit("assistant_text", text=reply)
