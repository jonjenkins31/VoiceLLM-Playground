"""
kokoro_tts_node/plugin.py

JaegerPlugin contract for the Kokoro TTS node.

This is the plugin registration layer — Jaeger core calls load(), unload(),
and healthcheck() on this class. The actual node logic lives in node.py.

When Jaeger core exists:
    from jaeger.core.plugin import JaegerPlugin
    class KokoroTTSPlugin(JaegerPlugin): ...

Until then we define the base contract inline — same interface, drop-in ready.
"""

import time
from typing import Optional
from .config import KokoroTTSConfig, config_from_dict


class KokoroTTSPlugin:
    """
    Jaeger plugin registration for Kokoro TTS.

    Declared in jaeger.yaml as:
        - plugin: jaeger.tts.kokoro
          instances:
            - id: tts_kokoro
              voice: af_heart
              ...
    """

    # ── Jaeger plugin contract ──────────────────────────
    plugin_name: str    = "jaeger.tts.kokoro"
    plugin_version: str = "0.1.0"
    plugin_topics: dict = {
        "input":  ["pipeline/tts/input"],
        "output": [
            "pipeline/tts/output",
            "sensor/audio/speaker_out",
            "event/tts/speaking",
            "event/tts/done",
            "event/tts/ready",
        ],
    }
    # ────────────────────────────────────────────────────

    def __init__(self):
        self.config: Optional[KokoroTTSConfig] = None
        self._node = None
        self._loaded: bool = False
        self._load_time: Optional[float] = None

    async def load(self, config: dict) -> bool:
        """
        Called by Jaeger core when the plugin is instantiated.
        Receives the instance config dict from jaeger.yaml.
        Returns True on success.
        """
        try:
            self.config = config_from_dict(config)

            # lazy import node here — keeps plugin layer lightweight
            from .node import KokoroTTSNode
            self._node = KokoroTTSNode(self.config)
            await self._node.on_start()

            self._loaded = True
            self._load_time = time.time()
            return True

        except Exception as e:
            print(f"[{self.plugin_name}] load failed: {e}")
            self._loaded = False
            return False

    async def unload(self) -> bool:
        """
        Called by Jaeger core on shutdown or plugin hot-reload.
        Returns True on clean shutdown.
        """
        try:
            if self._node:
                await self._node.on_stop()
            self._loaded = False
            return True
        except Exception as e:
            print(f"[{self.plugin_name}] unload error: {e}")
            return False

    async def healthcheck(self) -> dict:
        """
        Called by Jaeger core periodically.
        Returns current plugin status and key metrics.
        """
        base = {
            "plugin": self.plugin_name,
            "version": self.plugin_version,
            "loaded": self._loaded,
            "load_time": self._load_time,
        }

        if self._node:
            node_health = await self._node.healthcheck()
            return {**base, **node_health}

        return {
            **base,
            "status": "unloaded",
            "model_loaded": False,
            "voice": None,
            "avg_inference_latency_ms": None,
            "last_utterance_ts": None,
        }
