"""Kokoro TTS Jaeger node package."""

from .config import KokoroTTSConfig, load_config, config_from_dict, PLUGIN_NAME, PLUGIN_VERSION
from .engine import KokoroEngine, SynthesisResult, TTSEngine
from .logger import JaegerLogger
from .node import KokoroTTSNode
from .plugin import KokoroTTSPlugin

__all__ = [
    "JaegerLogger",
    "KokoroTTSConfig",
    "KokoroEngine",
    "KokoroTTSNode",
    "KokoroTTSPlugin",
    "SynthesisResult",
    "TTSEngine",
    "load_config",
    "config_from_dict",
    "PLUGIN_NAME",
    "PLUGIN_VERSION",
]
