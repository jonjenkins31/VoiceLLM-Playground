"""
kokoro_tts_node/node.py

JaegerNode implementation for Kokoro TTS.
"""

from __future__ import annotations

import time
import uuid
from typing import Literal, Optional

import sys

import numpy as np

from .audio import PlaybackResult, play_local, send_pcm_udp
from .config import KokoroTTSConfig, PLUGIN_VERSION
from .engine import KokoroEngine, SynthesisResult, TTSEngine
from .logger import JaegerLogger


BootProfile = Literal["full", "abbreviated", "silent"]


class KokoroTTSNode:
    """Jaeger node for Kokoro TTS."""

    node_type: str = "jaeger.tts.kokoro"

    def __init__(
        self,
        config: KokoroTTSConfig,
        engine: TTSEngine | None = None,
        logger: JaegerLogger | None = None,
        log_path: str | None = None,
    ) -> None:
        self.config = config
        self.node_id: str = config.node_id
        self.node_host: str = config.node_host
        self.status: str = "idle"
        self.log = logger or JaegerLogger(
            node_id=self.node_id,
            no_color=not sys.stdout.isatty(),
            log_path=log_path,
        )

        self.engine: TTSEngine = engine or KokoroEngine(config)
        self._model_loaded: bool = False
        self._running: bool = False
        self._zmq_pull = None
        self._zmq_pub = None

        self._last_utterance_ts: Optional[float] = None
        self._inference_times: list[float] = []
        self._last_audio_error: Optional[str] = None
        self._last_playback: Optional[PlaybackResult] = None
        self._resolved_device: str = self.engine.resolved_device
        self._warmup_latency_ms: Optional[float] = None
        self._boot_profile: BootProfile = "full"

    async def on_start(self, boot_profile: BootProfile = "full") -> None:
        """Load model, warm up, set up sockets, and announce readiness."""
        self._boot_profile = boot_profile
        self.status = "loading"
        self._last_audio_error = None

        if boot_profile in {"full", "abbreviated"}:
            self._log_announce()
        if boot_profile == "full":
            self._log_config()

        if boot_profile == "full":
            self._log_transport()
        elif boot_profile == "silent":
            self._setup_zmq(enable_transport=True)
        else:
            self._setup_zmq(enable_transport=False)

        if boot_profile == "silent":
            self._silent_model_load()
            self._silent_warmup()
        else:
            self._log_model(boot_profile)
            self._log_warmup(boot_profile)

        if boot_profile == "full":
            self._run_self_test()

        self._running = True
        self.status = "idle"

        if self._zmq_pub:
            await self._publish_event(self.config.topic_event_ready, {"status": "ready"})

        if boot_profile == "full":
            self._log_online()

    async def on_stop(self, quiet: bool = False) -> None:
        """Finish current utterance, release model and sockets."""
        if not quiet and self._boot_profile != "silent":
            self.log.info("shutting down...")

        self._running = False
        self.status = "idle"

        if self._zmq_pull:
            self._zmq_pull.close()
        if self._zmq_pub:
            self._zmq_pub.close()

        self._zmq_pull = None
        self._zmq_pub = None
        self.engine.unload()
        self._model_loaded = self.engine.model_loaded

        if not quiet and self._boot_profile != "silent":
            self.log.ok("node stopped")

    async def on_tick(self) -> None:
        """Poll ZMQ PULL for text input."""
        if not self._running or not self._zmq_pull:
            return

        try:
            if self._zmq_pull.poll(timeout=0):
                raw = self._zmq_pull.recv()
                msg = self._unpack(raw)
                text = msg.get("payload", {}).get("text", "")
                if text:
                    await self._speak(text)
        except Exception as e:
            self.log.error(f"zmq error: {e}")

    async def speak(self, text: str, local_playback: bool = False) -> None:
        await self._speak(text, local_playback=local_playback)

    async def _speak(self, text: str, local_playback: bool = False) -> None:
        if not text.strip():
            self._last_audio_error = "empty text"
            self.log.warn("empty text ignored")
            return

        local_playback = local_playback or self.config.playback_local
        self.status = "speaking"
        await self._publish_event(self.config.topic_event_speaking, {"text": text})
        self.log.info(f"speaking: '{text}'")

        # Use streaming inference
        if local_playback:
            await self._speak_local(text)
        else:
            await self._speak_streaming(text, local_playback=False)

        self.status = "idle"
        # Since streaming is done, we can calculate total latency if we tracked it,
        # but the prompt implies showing latency after each utterance.
        # _speak_streaming handles printing the first chunk latency.
        # We'll just emit the done event here.
        
        # Note: _speak_streaming updates _last_utterance_ts and appends to _inference_times
        # We need to make sure we get the latency for the done event.
        # The prompt says: "Show inference latency after each utterance".
        # In streaming, latency usually means time to first chunk, or total time?
        # The prompt says: "first audio chunk plays in ~80ms instead of waiting for full synthesis"
        # and "Show inference latency after each utterance".
        # I'll use the last recorded latency which should be the first chunk latency from _speak_streaming
        
        latency_ms = self._inference_times[-1] if self._inference_times else 0.0

        await self._publish_event(
            self.config.topic_event_done,
            {"text": text, "latency_ms": latency_ms},
        )

    async def _speak_streaming(self, text: str, local_playback: bool = False):
        t0 = time.time()
        first_chunk = True
        
        try:
            for audio in self.engine.stream(text):
                if first_chunk:
                    ttfc = (time.time() - t0) * 1000
                    self.log.ok(f"inference complete — {ttfc:.0f}ms")
                    self._inference_times.append(ttfc)
                    self._last_utterance_ts = time.time()
                    first_chunk = False
                
                await self._send_audio(audio, local_playback)

            if first_chunk:
                self._last_audio_error = "inference returned no audio"
                self.log.error(self._last_audio_error)
                
        except Exception as e:
            self.log.error(f"inference error: {e}")
            self._last_audio_error = str(e)

    async def _speak_local(self, text: str) -> None:
        result = self.synthesize(text)
        latency_ms = 0.0 if result is None else result.latency_ms
        self._inference_times.append(latency_ms)
        self._last_utterance_ts = time.time()

        if result is None:
            self._last_audio_error = "inference returned no audio"
            self._last_playback = None
            self.log.error(self._last_audio_error)
            return

        await self._send_audio(result.pcm, local_playback=True)
        if self._last_playback and self._last_playback.ok:
            stats = self._last_playback.stats
            self.log.ok(
                f"audio sent to {self._last_playback.device} — "
                f"{stats.duration_ms / 1000:.1f}s, peak {stats.peak:.2f}, inference {latency_ms:.0f}ms"
            )

    async def _send_audio(self, pcm, local_playback: bool):
        if local_playback:
            result = play_local(
                pcm,
                sample_rate=self.config.sample_rate,
                tail_silence_ms=self.config.playback_tail_silence_ms,
            )
            self._last_playback = result
            if not result.ok:
                self._last_audio_error = result.error or "local playback failed"
                self.log.warn(f"local playback unavailable — {self._last_audio_error}")
            else:
                self._last_audio_error = None
        else:
            try:
                sent = send_pcm_udp(
                    pcm,
                    host=self.config.udp_audio_host,
                    port=self.config.udp_audio_port,
                    chunk_size=self.config.chunk_size,
                    sample_rate=self.config.sample_rate,
                )
                self.log.debug(f"sent {sent:,} bytes via udp")
                self._last_audio_error = None
                self._last_playback = None
            except OSError as e:
                self._last_audio_error = str(e)
                self._last_playback = None
                self.log.error(f"transport error: {e}")

    def _load_model(self) -> tuple[bool, str]:
        """Load TTS engine. Falls back gracefully if unavailable."""
        ok, detail = self.engine.load()
        self._model_loaded = self.engine.model_loaded
        self._resolved_device = self.engine.resolved_device
        return ok, detail

    def synthesize(self, text: str) -> Optional[SynthesisResult]:
        """Run full-utterance synthesis for app consumers."""
        try:
            result = self.engine.synthesize(text)
            self._resolved_device = self.engine.resolved_device
            return result
        except Exception as e:
            self.log.error(f"inference error: {e}")
            return None

    def _run_inference(self, text: str) -> Optional[np.ndarray]:
        # Kept for tests and CLI compatibility. Prefer synthesize() in app code.
        result = self.synthesize(text)
        return None if result is None else result.pcm

    def _setup_zmq(self, enable_transport: bool = True) -> tuple[bool, str]:
        """Set up ZMQ PULL (input) and PUB (events) sockets."""
        if not enable_transport:
            self._zmq_pull = None
            self._zmq_pub = None
            return False, "transport disabled"

        try:
            import zmq

            ctx = zmq.Context.instance()
            self._zmq_pull = ctx.socket(zmq.PULL)
            self._zmq_pull.setsockopt(zmq.LINGER, 0)
            self._zmq_pull.connect(f"tcp://localhost:{self.config.zmq_pull_port}")

            self._zmq_pub = ctx.socket(zmq.PUB)
            self._zmq_pub.setsockopt(zmq.LINGER, 0)
            self._zmq_pub.connect(f"tcp://localhost:{self.config.zmq_event_port}")
            return True, "zmq ready"
        except ImportError:
            self._zmq_pull = None
            self._zmq_pub = None
            return False, "zmq not available"
        except Exception as e:
            self._zmq_pull = None
            self._zmq_pub = None
            return False, str(e)

    async def _publish_event(self, topic: str, payload: dict) -> None:
        if not self._zmq_pub:
            return
        try:
            msg = self._pack(topic, payload)
            self._zmq_pub.send(msg)
        except Exception as e:
            self.log.error(f"event publish error: {e}")

    def _pack(self, topic: str, payload: dict) -> bytes:
        envelope = {
            "id": str(uuid.uuid4()),
            "topic": topic,
            "timestamp": time.time(),
            "payload": payload,
        }
        try:
            import msgpack

            return msgpack.packb(envelope, use_bin_type=True)
        except ImportError:
            import json

            return json.dumps(envelope).encode()

    def _unpack(self, data: bytes) -> dict:
        try:
            import msgpack

            return msgpack.unpackb(data, raw=False)
        except ImportError:
            import json

            return json.loads(data.decode())

    async def healthcheck(self) -> dict:
        avg_latency = None
        if self._inference_times:
            avg_latency = round(sum(self._inference_times) / len(self._inference_times), 2)
        return {
            "status": self.status,
            "model_loaded": self._model_loaded,
            "voice": self.config.voice,
            "device": self._resolved_device,
            "resolved_device": self._resolved_device,
            "avg_inference_latency_ms": avg_latency,
            "last_utterance_ts": self._last_utterance_ts,
            "zmq_connected": self._zmq_pull is not None,
            "last_audio_error": self._last_audio_error,
            "last_playback": None if self._last_playback is None else {
                "ok": self._last_playback.ok,
                "device": self._last_playback.device,
                "error": self._last_playback.error,
                "frames": self._last_playback.stats.frames,
                "duration_ms": round(self._last_playback.stats.duration_ms, 2),
                "peak": round(self._last_playback.stats.peak, 4),
            },
        }

    def _log_announce(self) -> None:
        self.log.boot("booting jaeger node — kokoro tts")
        self.log.kv("node", self.node_id)
        self.log.kv("host", self.node_host)
        self.log.kv("version", PLUGIN_VERSION)

    def _log_config(self) -> None:
        self.log.section("configuration")
        self.log.kv("model", self.config.model)
        self.log.kv("voice", self.config.voice)
        self.log.kv("sample rate", f"{self.config.sample_rate}hz")
        self.log.kv("device", self.config.device)
        self.log.kv("chunk size", f"{self.config.chunk_size} bytes")

    def _log_transport(self) -> None:
        self.log.section("transport")
        ok, detail = self._setup_zmq(enable_transport=True)
        if ok:
            self.log.ok(f"zmq pull  ← port {self.config.zmq_pull_port}")
            self.log.ok(f"zmq pub   → port {self.config.zmq_event_port}")
        else:
            self.log.warn("zmq not available — running without transport")
            self.log.debug(detail)

    def _log_model(self, boot_profile: BootProfile) -> None:
        if boot_profile == "full":
            self.log.section("model")
        self.log.info("loading kokoro model...")
        ok, detail = self._load_model()
        if ok:
            self.log.ok(detail)
            self.log.kv("device", f"{self.config.device} → {self._resolved_device}")
        elif "stub mode" in detail:
            self.log.warn(detail)
        else:
            self.log.error(f"model load failed — {detail}")

    def _log_warmup(self, boot_profile: BootProfile) -> None:
        self.log.info("running warmup inference...")
        try:
            started = time.time()
            pcm = self._run_inference("warmup")
            self._warmup_latency_ms = (time.time() - started) * 1000
            self._inference_times.append(self._warmup_latency_ms)
            if pcm is None or len(pcm) == 0:
                raise RuntimeError("warmup returned no audio")
            self.log.ok(f"warmup complete — {self._warmup_latency_ms:.0f}ms")
        except Exception as e:
            self.log.error(f"warmup failed — {e}")
            if boot_profile != "silent":
                raise

    def _run_self_test(self) -> None:
        self.log.section("self test")
        pcm = self._run_inference("self test")
        if isinstance(pcm, np.ndarray) and len(pcm) > 0:
            self.log.ok("inference check passed")
        else:
            self.log.error("inference check failed — no samples returned")

        packed = self._pack("test/topic", {"x": 1})
        unpacked = self._unpack(packed)
        if unpacked.get("payload", {}).get("x") == 1:
            self.log.ok("transport check passed")
        else:
            self.log.error("transport check failed — pack roundtrip mismatch")

    def _log_online(self) -> None:
        self.log.section("status")
        self.log.ok("system online")
        self.log.info(f"listening on {self.config.topic_input}")
        latency = "n/a" if self._warmup_latency_ms is None else f"{self._warmup_latency_ms:.0f}ms (warmup)"
        lines = [
            "╔══════════════════════════════════╗",
            "║  kokoro tts node — online        ║",
            f"║  node     : {self.node_id:<19}║",
            f"║  device   : {self._resolved_device:<19}║",
            f"║  voice    : {self.config.voice:<19}║",
            f"║  latency  : {latency:<19}║",
            "╚══════════════════════════════════╝",
        ]
        self.log.box(lines)

    def _silent_model_load(self) -> None:
        self._load_model()

    def _silent_warmup(self) -> None:
        started = time.time()
        pcm = self._run_inference("warmup")
        self._warmup_latency_ms = (time.time() - started) * 1000
        self._inference_times.append(self._warmup_latency_ms)
        if pcm is None or len(pcm) == 0:
            raise RuntimeError("warmup returned no audio")
