"""Real native-Gemma audio runtime.

This is the supported inference boundary. It deliberately loads the full
multimodal ``mlx_vlm`` Gemma-4 model; ``mlx_lm`` sanitizes away the audio and
vision towers and therefore cannot be used for this path.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import GemmaOmniConfig
from .performance_spec import neutral
from .gemma_audio import SAMPLE_RATE, GemmaAudioPrefiller
from .session import StreamingSession

TRANSCRIBE_PROMPT = (
    "Transcribe the spoken audio exactly. Output only the transcript, with no "
    "commentary. Preserve every clause and negation."
)


def _eos_ids(config: dict, tokenizer) -> set[int]:
    value = config.get("eos_token_id", getattr(tokenizer, "eos_token_id", ()))
    if value is None:
        return set()
    if isinstance(value, int):
        return {value}
    return {int(item) for item in value}


def _clean_text(text: str) -> str:
    return " ".join(text.replace("\x00", " ").split()).strip()


@dataclass(frozen=True)
class NativeResult:
    generation_id: str
    text: str
    mode: str
    audio_s: float
    model_load_ms: float
    warmup_ms: float
    stream_compute_ms: float
    wait_ms: float
    hidden_ms: float
    tail_ms: float
    first_token_ms: float
    decode_ms: float
    prefilled_tokens: int
    metal_active_mb: float
    metal_peak_mb: float
    metal_cache_mb: float
    interrupted: bool = False
    cancel_latency_ms: float | None = None
    final_pending_ms: float = 0.0
    transcript_bridge_wait_ms: float = 0.0
    finish_engine_ms: float = 0.0
    post_endpoint_total_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class NativeGemmaEngine:
    """Lazy, serialized access to Gemma-4 E4B's native audio tower."""

    def __init__(self, config: GemmaOmniConfig | dict | None = None):
        self.config = (config if isinstance(config, GemmaOmniConfig)
                       else GemmaOmniConfig.model_validate(config or {}))
        self.model = None
        self.processor = None
        self.model_config: dict[str, Any] = {}
        self.model_load_ms = 0.0
        self.warmup_ms = 0.0
        self._lock = threading.RLock()
        self._stream_session: StreamingSession | None = None
        self._stream_mode = "answer"
        self._stream_samples = 0
        self._stream_compute_ms = 0.0
        self._prepared_answer_session: StreamingSession | None = None
        self._conversation_session: StreamingSession | None = None
        self._stream_preserves_context = False

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        if self.loaded:
            return
        import mlx.core as mx

        if self.config.require_metal and not mx.metal.is_available():
            raise RuntimeError(
                "native Gemma requires the MLX Metal backend; disable "
                "require_metal only for explicit compatibility testing"
            )
        model_path = Path(self.config.model_path)
        config_path = model_path / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"native Gemma config not found: {config_path}")

        cfg = json.loads(config_path.read_text())
        if not cfg.get("audio_config") or cfg.get("audio_token_id") is None:
            raise ValueError(
                f"{model_path} is text-only; use the full multimodal E4B export"
            )

        try:
            from mlx_vlm.utils import load
        except ImportError as exc:
            raise RuntimeError(
                "native Gemma requires mlx-vlm>=0.6.15; install "
                "requirements-native.txt"
            ) from exc

        started = time.monotonic()
        model, processor = load(str(model_path))
        self.model_load_ms = (time.monotonic() - started) * 1000
        if getattr(model, "audio_tower", None) is None:
            raise ValueError(
                f"{model_path} loaded without an audio tower; the common 3.9 GB "
                "text-only MLX conversion is not sufficient"
            )
        self.model, self.processor, self.model_config = model, processor, cfg

        if self.config.warmup:
            # Compile the exact production path before the microphone opens.
            # Warming only the audio tower left open_turn(), close_turn(), and
            # the first autoregressive step to compile behind live capture,
            # producing a measured 4.7 s first-turn coordinator backlog.
            warm = self._new_session(self.config.system_prompt)
            warm_started = time.monotonic()
            warm.warmup()
            warm.open_turn()
            warm.feed_audio(np.zeros(SAMPLE_RATE, dtype=np.float32))
            warm.end_of_turn()
            warm.respond(max_tokens=1, eos_ids=())
            warm.reset()
            # Readiness means the first real microphone turn has its static
            # system/user/audio-open prefix already in a clean KV cache. The
            # prior implementation compiled this path, discarded it, and then
            # rebuilt the identical prefix after speech_start.
            warm.open_turn()
            self._prepared_answer_session = warm
            self.warmup_ms = (time.monotonic() - warm_started) * 1000

    def _new_session(self, system_prompt: str) -> StreamingSession:
        from mlx_vlm.models.cache import KVCache

        prefiller = GemmaAudioPrefiller(self.model, self.processor)
        return StreamingSession(
            self.model,
            self.processor,
            prefiller,
            cache_factory=KVCache,
            config=self.model_config,
            system=system_prompt,
        )

    def infer(self, audio: np.ndarray, *, mode: str = "answer",
              instruction: str | None = None,
              max_new_tokens: int | None = None) -> NativeResult:
        if mode not in {"answer", "transcribe"}:
            raise ValueError("mode must be 'answer' or 'transcribe'")
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not len(audio):
            raise ValueError(f"expected non-empty mono audio, got {audio.shape}")

        with self._lock:
            self.start_stream(mode=mode, instruction=instruction)
            packet_samples = max(
                1, round(SAMPLE_RATE * self.config.packet_ms / 1000)
            )
            try:
                for offset in range(0, len(audio), packet_samples):
                    self.feed_stream(audio[offset:offset + packet_samples])
                return self.finish_stream(max_new_tokens=max_new_tokens)
            except Exception:
                self.abort_stream()
                raise

    def start_stream(self, *, mode: str = "answer",
                     instruction: str | None = None) -> None:
        """Open one live audio turn without waiting for the whole waveform."""
        if mode not in {"answer", "transcribe"}:
            raise ValueError("mode must be 'answer' or 'transcribe'")
        with self._lock:
            if self._stream_session is not None:
                raise RuntimeError("an audio stream is already open")
            self.load()
            prompt = instruction or (
                TRANSCRIBE_PROMPT if mode == "transcribe"
                else self.config.system_prompt
            )
            preserve_context = mode == "answer" and instruction is None
            if preserve_context and self._conversation_session is not None:
                session = self._conversation_session
                self._conversation_session = None
                session.open_followup_turn()
            elif (preserve_context
                  and self._prepared_answer_session is not None):
                session = self._prepared_answer_session
                self._prepared_answer_session = None
            else:
                session = self._new_session(prompt)
                session.open_turn()
            self._stream_session = session
            self._stream_mode = mode
            self._stream_samples = 0
            self._stream_compute_ms = 0.0
            self._stream_preserves_context = preserve_context
            try:
                import mlx.core as mx
                mx.reset_peak_memory()
            except (ImportError, AttributeError):
                pass

    def feed_stream(self, samples: np.ndarray) -> int:
        """Prefill one live PCM packet; safe from a dedicated model worker."""
        packet = np.asarray(samples, dtype=np.float32)
        if packet.ndim != 1 or not len(packet):
            raise ValueError(f"expected non-empty mono packet, got {packet.shape}")
        with self._lock:
            if self._stream_session is None:
                raise RuntimeError("start_stream() must be called first")
            started = time.monotonic()
            chunks = self._stream_session.feed_audio(packet)
            self._stream_compute_ms += (time.monotonic() - started) * 1000
            self._stream_samples += len(packet)
            return chunks

    def finish_stream(self, *, max_new_tokens: int | None = None,
                      transcript_hint: str | None = None) -> NativeResult:
        """Close the current live turn and decode from its already-warm cache."""
        with self._lock:
            session = self._stream_session
            if session is None:
                raise RuntimeError("no audio stream is open")
            if not self._stream_samples:
                raise ValueError("cannot finish an empty audio stream")
            started = time.monotonic()
            supplemental = None
            if transcript_hint and self._stream_mode == "answer":
                clean_hint = _clean_text(transcript_hint)
                supplemental = (
                    "\n<speech_transcript>" + clean_hint
                    + "</speech_transcript>"
                )
            session.end_of_turn(supplemental_text=supplemental)
            text = session.respond(
                max_tokens=max_new_tokens or self.config.max_new_tokens,
                eos_ids=_eos_ids(self.model_config, self.processor.tokenizer),
            )
            interrupted = session._cancelled
            cancel_latency_ms = getattr(session, "cancel_latency_ms", None)
            if interrupted:
                # The human did not hear a completed assistant turn. Remove
                # generated tokens but retain everything they said before it.
                session.interrupt()
                text = ""
            wait_ms = (time.monotonic() - started) * 1000
            try:
                import mlx.core as mx
                metal_active_mb = mx.get_active_memory() / 1024**2
                metal_peak_mb = mx.get_peak_memory() / 1024**2
                metal_cache_mb = mx.get_cache_memory() / 1024**2
            except (ImportError, AttributeError):
                metal_active_mb = metal_peak_mb = metal_cache_mb = 0.0
            result = NativeResult(
                generation_id=uuid.uuid4().hex[:12],
                text=_clean_text(text),
                mode=self._stream_mode,
                audio_s=self._stream_samples / SAMPLE_RATE,
                model_load_ms=self.model_load_ms,
                warmup_ms=self.warmup_ms,
                stream_compute_ms=self._stream_compute_ms,
                wait_ms=wait_ms,
                hidden_ms=session.hidden_ms,
                tail_ms=session.timing.tail_ms,
                first_token_ms=session.timing.first_token_ms,
                decode_ms=session.timing.decode_ms,
                prefilled_tokens=session.n_prefilled,
                metal_active_mb=metal_active_mb,
                metal_peak_mb=metal_peak_mb,
                metal_cache_mb=metal_cache_mb,
                interrupted=interrupted,
                cancel_latency_ms=cancel_latency_ms,
            )
            self._stream_session = None
            self._stream_samples = 0
            self._stream_compute_ms = 0.0
            if self._stream_preserves_context:
                self._conversation_session = session
            self._stream_preserves_context = False
            return result

    def abort_stream(self) -> None:
        """Discard an unfinished turn while retaining the loaded model."""
        with self._lock:
            self._stream_session = None
            self._stream_samples = 0
            self._stream_compute_ms = 0.0
            self._stream_preserves_context = False
            # An exception may leave a partially appended audio/user turn in
            # the reused cache. Discard it rather than silently corrupting the
            # next conversation turn.
            self._conversation_session = None

    def reset_conversation(self) -> None:
        """Start the next answer as an independent conversation."""
        with self._lock:
            if self._stream_session is not None:
                raise RuntimeError("cannot reset conversation during a live turn")
            self._conversation_session = None

    def cancel_generation(self) -> bool:
        """Request token-boundary cancellation without waiting for ``_lock``.

        ``finish_stream`` intentionally owns the engine lock through decode.
        Taking that lock here would make barge-in wait until generation had
        already finished.  ``StreamingSession.cancel`` only flips cancellation
        state, so publishing it directly is safe under CPython and lets the
        decode loop observe it at its next token boundary.
        """
        session = self._stream_session
        if session is None:
            return False
        session.cancel()
        return True

    def do_the_thing(self, payload: Any) -> dict[str, Any]:
        from ..audio_io import read_wav

        request = payload if isinstance(payload, dict) else {"audio": payload}
        audio = request.get("audio")
        if audio is None and request.get("audio_path"):
            audio = read_wav(request["audio_path"])
        result = self.infer(
            audio,
            mode=request.get("mode", "answer"),
            instruction=request.get("instruction"),
            max_new_tokens=request.get("max_new_tokens"),
        )
        spec = neutral(result.text, soul=request.get("soul", "mochi"),
                       generation_id=result.generation_id)
        return {
            "ok": True,
            "generation_id": result.generation_id,
            "text": result.text,
            "transcript": result.text if result.mode == "transcribe" else None,
            "performance_spec": asdict(spec),
            "tool_calls": [],
            "timing": result.as_dict(),
        }

    def shutdown(self) -> None:
        self.abort_stream()
        self.model = None
        self.processor = None
        self.model_config = {}
        self._prepared_answer_session = None
        self._conversation_session = None
        try:
            import mlx.core as mx
            mx.clear_cache()
        except (ImportError, AttributeError):
            pass


__all__ = ["NativeGemmaEngine", "NativeResult", "TRANSCRIBE_PROMPT"]
