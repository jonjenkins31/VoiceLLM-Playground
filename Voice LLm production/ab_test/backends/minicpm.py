"""Backend B — MiniCPM-o 4.5, native speech-to-speech.

No Whisper between mic and model. No Kokoro between model and speaker. Audio
enters through the model's own encoder and leaves through its own vocoder.

Runs the engine **in-process** via ctypes (vendored in omni/voice_omni.py), so
there is no HTTP server and no subprocess in the measured path.

Two modes, and which one is active is reported honestly in the UI:

  simplex (default)  verified working. Turn-based: end-of-turn -> prefill ->
                     decode -> stream the generated WAVs to the speaker.
  duplex  (--duplex) the engine's real full-duplex API. Frames are pushed
                     continuously while it speaks and the model decides at 1Hz
                     whether to listen or speak. Plumbing verified; the model
                     has not yet been observed choosing SPEAK on synthetic
                     input. See production/omni/README.md.

Unavoidable: the engine writes generated speech to WAV files. That is its own
audio path, not something this wrapper adds — so the reader thread below is the
streaming path, not a workaround.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from .base import VoiceBackend
import metrics as M

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Omni Model" / "Minicpm 4.5o "))
from voice_omni import OmniNative, MEDIA_AUDIO         # noqa: E402

CAPTURE_RATE = 16000
CHUNK_SECONDS = 1.0
# English reference: the engine's bundled one is Chinese speech and drags the
# model into replying in Chinese regardless of the text system prompt.
DEFAULT_REF = Path(__file__).resolve().parents[3] / "Omni Model" / "Minicpm 4.5o " / "assets/ref_english.wav"


class MiniCPMOBackend(VoiceBackend):
    label = "B"

    def __init__(self, llm_path: Path, work_dir: Path, duplex: bool = False,
                 ref_audio: Path | None = None, n_ctx: int = 4096,
                 language: str = "en") -> None:
        super().__init__()
        self.language = language
        self.warm_s = None
        self.llm_path = Path(llm_path)
        self.work_dir = Path(work_dir)
        self.in_dir = self.work_dir / "in"
        self.out_dir = self.work_dir / "out"
        self.duplex = duplex
        self.full_duplex = duplex
        self.ref_audio = Path(ref_audio) if ref_audio else (
            DEFAULT_REF if DEFAULT_REF.exists() else None)
        self.n_ctx = n_ctx
        self.round_idx = 0
        self._generation = 0
        self._cancel = threading.Event()
        self._status = "LOADING"
        self._pending = np.zeros(0, dtype=np.float32)
        self._frame_seq = 0
        self._speaking = False
        self._last_speak_text = ""
        self.eng: OmniNative | None = None

    async def start(self) -> None:
        shutil.rmtree(self.work_dir, ignore_errors=True)
        self.in_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        await asyncio.get_running_loop().run_in_executor(None, self._load)
        self._status = "READY"

    def _load(self) -> None:
        # language: the engine defaults to Chinese system prompts and will
        # answer English speech in Chinese without this.
        self.eng = OmniNative(self.llm_path, output_dir=self.out_dir,
                              media_type=MEDIA_AUDIO, duplex=self.duplex,
                              n_ctx=self.n_ctx, language=self.language)
        if self.duplex:
            self.eng.begin(ref_audio=self.ref_audio)
        else:
            # NOTE: warmup would move ~15s of lazy Metal compilation out of the
            # first measured turn, but it currently deadlocks the turn after it
            # (see omni/README.md). Until that is fixed the FIRST turn of a
            # Backend B session carries that cost — discard turn 1 when reading
            # the latency numbers.
            self.eng.prefill(self.ref_audio or DEFAULT_REF, 0)
            self._cnt = 1

    async def stop(self) -> None:
        self._cancel.set()
        if self.eng:
            await asyncio.get_running_loop().run_in_executor(None, self.eng.close)
            self.eng = None
        self._status = "STOPPED"

    def status(self) -> str:
        mode = "duplex" if self.duplex else "simplex"
        return f"{self._status} ({mode})"

    # -- ingress -----------------------------------------------------------
    async def push_audio(self, pcm_chunk: np.ndarray) -> None:
        """In duplex mode this is the real path: 1s frames pushed continuously,
        including while the model is speaking. In simplex it is a no-op and the
        shared turn detector drives on_turn_end instead."""
        if not self.duplex or self.eng is None:
            return
        self._pending = np.concatenate([self._pending, pcm_chunk])
        n = int(CAPTURE_RATE * CHUNK_SECONDS)
        while self._pending.size >= n:
            frame, self._pending = self._pending[:n], self._pending[n:]
            self._frame_seq += 1
            path = self.in_dir / f"live_{self._frame_seq:05d}.wav"
            sf.write(path, frame, CAPTURE_RATE)
            await asyncio.get_running_loop().run_in_executor(
                None, self.eng.push_frame, path)
            # Proof the model kept ingesting audio while it was speaking — the
            # precondition for any model-level barge-in claim.
            if self._speaking:
                self._emit(M.MODEL_CONTINUED_RECEIVING_AUDIO, frame=self._frame_seq)

    async def interrupt(self) -> None:
        """Application-level cancellation. NOT evidence of model barge-in.

        We tell the engine to stop; the model did not decide to. Only the duplex
        path can produce MODEL_DETECTED_INTERRUPTION, and it does so from the
        model's own LISTEN/SPEAK decision — never from here. Reporting these as
        the same thing is exactly the claim this experiment must not make.
        """
        self._emit(M.CANCEL_REQUESTED)
        self._cancel.set()
        self._generation += 1
        if self.eng:
            await asyncio.get_running_loop().run_in_executor(None, self.eng.stop_speak)
            self._emit(M.GENERATED_AUDIO_CANCELLED, source="application")
        self._emit(M.SPEAKER_PLAYBACK_CANCELLED, source="application")

    async def reset_conversation(self) -> None:
        if self.eng is None:
            return
        self.eng.reset_turn()
        if not self.duplex:
            await asyncio.get_running_loop().run_in_executor(
                None, self.eng.prefill, self.ref_audio or DEFAULT_REF, 0)
            self._cnt = 1
        self.round_idx += 1

    # -- turn-based response ----------------------------------------------
    async def on_turn_end(self, audio: np.ndarray) -> None:
        if self.duplex or self.eng is None:
            return                       # duplex decides for itself
        self._cancel.clear()
        gen = self._generation
        await asyncio.get_running_loop().run_in_executor(None, self._respond, audio, gen)

    def _respond(self, audio: np.ndarray, gen: int) -> None:
        eng = self.eng
        if eng is None:
            return
        try:
            n = int(CAPTURE_RATE * CHUNK_SECONDS)
            for i in range(0, max(audio.size, 1), n):
                piece = audio[i:i + n]
                if piece.size == 0:
                    break
                p = self.in_dir / f"t{self.round_idx:03d}_{i // n:04d}.wav"
                sf.write(p, piece, CAPTURE_RATE)
                eng.prefill(p, self._cnt)
                self._cnt += 1
        except Exception as exc:
            self._emit(M.FAILURE, kind="model_error", detail=f"prefill: {exc}")
            return

        watch = eng.round_dir(self.round_idx)
        watch.mkdir(parents=True, exist_ok=True)
        reader = threading.Thread(target=self._stream_wavs, args=(watch, gen), daemon=True)
        reader.start()

        try:
            eng.decode(round_idx=self.round_idx)
        except Exception as exc:
            self._emit(M.FAILURE, kind="model_error", detail=f"decode: {exc}")
            return

        frags = []
        while (f := eng.pop_text()) is not None:
            if not f.startswith("__"):
                frags.append(f)
        if frags:
            self._emit("assistant_text", text="".join(frags))
        self._emit(M.LLM_LAST_TOKEN)

        reader.join(timeout=90)
        self._speaking = False
        self._emit(M.TTS_COMPLETE)
        self.round_idx += 1

    def _stream_wavs(self, watch: Path, gen: int) -> None:
        """Play generated WAVs in index order as the vocoder writes them.

        decode() returning does not mean speech is done — generation_done.flag
        is the engine's real completion signal.
        """
        # Files are named wav_{round*1000 + i}.wav, so a counter starting at 0
        # finds nothing from round 1 onward. Discover instead.
        played: set = set()
        grace, first = 0, False
        deadline = time.perf_counter() + 120
        while time.perf_counter() < deadline:
            if self._cancel.is_set() or gen != self._generation:
                return
            pending = sorted((p for p in watch.glob("wav_*.wav") if p not in played),
                             key=lambda p: int(p.stem.split("_")[1]))
            if not pending:
                if (watch / "generation_done.flag").exists():
                    grace += 1
                    if grace > 30:
                        return
                time.sleep(0.01)
                continue
            grace = 0
            for path in pending:
                played.add(path)
                pcm = self._read_complete(path)
                if pcm is None:
                    continue
                if not first:
                    first = True
                    self._speaking = True
                    self._emit(M.MODEL_AUDIO_FIRST_CHUNK)
                self._emit_audio(pcm, gen)

    def _read_complete(self, path: Path, tries: int = 60):
        for _ in range(tries):
            if self._cancel.is_set():
                return None
            try:
                pcm, _sr = sf.read(path, dtype="float32")
                if pcm.size:
                    return pcm
            except Exception:
                pass
            time.sleep(0.01)
        self._emit(M.FAILURE, kind="audio_underrun", detail=f"unreadable {path.name}")
        return None

    # -- duplex loop -------------------------------------------------------
    async def duplex_pump(self) -> None:
        """Consume per-frame LISTEN/SPEAK decisions. Only meaningful in duplex."""
        if not self.duplex or self.eng is None:
            return
        loop = asyncio.get_running_loop()
        while not self._cancel.is_set():
            r = await loop.run_in_executor(None, self.eng.wait_frame, 500)
            if r is None:
                continue
            text = r.text.decode(errors="replace") if isinstance(r.text, bytes) else r.text
            self._emit("duplex_frame", is_speak=bool(r.is_speak),
                       text=text, ms=r.ms_total)
            # Model-level barge-in, recorded ONLY when the model itself flips
            # out of SPEAK while it was speaking. This is the single event that
            # can justify claiming MiniCPM handled the interruption.
            if self._speaking and not r.is_speak:
                self._emit(M.MODEL_DETECTED_INTERRUPTION, source="model",
                           frame=r.user_seq)
                self._speaking = False
            if r.is_speak:
                self._speaking = True
                if text:
                    if self._last_speak_text and not text.startswith(
                            self._last_speak_text[:12]):
                        self._emit(M.MODEL_CHANGED_SEMANTIC_RESPONSE, source="model")
                    self._last_speak_text = text
                    self._emit("assistant_text", text=text)


# Spec name; the original stays valid so existing imports keep working.
MiniCPMVoiceBackend = MiniCPMOBackend
