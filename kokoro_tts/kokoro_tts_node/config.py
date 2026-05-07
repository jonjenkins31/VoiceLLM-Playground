"""
kokoro_tts_node/config.py

Config dataclass for the Kokoro TTS node.
Loaded from default.yaml or overridden by jaeger.yaml instance config.
"""

from dataclasses import dataclass
from typing import Optional
import yaml
import os
from urllib.parse import urlparse

# ── Plugin identity (single source of truth) ───────────────────────────────
PLUGIN_NAME: str = "jaeger.tts.kokoro"
PLUGIN_VERSION: str = "0.1.0"
# ───────────────────────────────────────────────────────────────────────────


@dataclass
class KokoroTTSConfig:
    # Node identity
    node_id: str = "tts_kokoro"
    node_host: str = "jetson"

    # Model
    model: str = "kokoro-v1"
    engine: str = "kokoro"
    repo_id: str = "hexgrad/Kokoro-82M"
    hf_cache_dir: Optional[str] = None
    hf_local_files_only: bool = False
    lang_code: str = "a"
    voice: str = "af_heart"
    sample_rate: int = 24000
    device: str = "auto"                 # auto | cpu | mps | cuda
    normalize_text: bool = True

    # Transport
    zmq_pull_port: int = 5600            # listens for text input
    zmq_event_port: int = 5601           # publishes lifecycle events
    udp_audio_host: str = "127.0.0.1"   # where to send PCM (Jetson local or Mac IP)
    udp_audio_port: int = 5700           # sounddevice listener port

    # Audio
    chunk_size: int = 4096               # PCM bytes per UDP packet
    playback_local: bool = False
    playback_tail_silence_ms: int = 300
    poll_timeout_ms: int = 25

    # Topics
    topic_input: str = "pipeline/tts/input"
    topic_output: str = "pipeline/tts/output"
    topic_audio: str = "sensor/audio/speaker_out"
    topic_event_speaking: str = "event/tts/speaking"
    topic_event_done: str = "event/tts/done"
    topic_event_ready: str = "event/tts/ready"


def _port_from_endpoint(endpoint: str) -> Optional[int]:
    parsed = urlparse(endpoint)
    return parsed.port


def _apply_transport(cfg: KokoroTTSConfig, transport: dict) -> None:
    input_transport = transport.get(cfg.topic_input, {})
    if input_transport.get("endpoint"):
        port = _port_from_endpoint(str(input_transport["endpoint"]))
        if port is not None:
            cfg.zmq_pull_port = port

    event_transport = transport.get(cfg.topic_event_ready, {})
    if event_transport.get("endpoint"):
        port = _port_from_endpoint(str(event_transport["endpoint"]))
        if port is not None:
            cfg.zmq_event_port = port

    audio_transport = transport.get(cfg.topic_audio, {})
    if audio_transport.get("host"):
        cfg.udp_audio_host = str(audio_transport["host"])
    if audio_transport.get("port") is not None:
        cfg.udp_audio_port = int(audio_transport["port"])
    elif audio_transport.get("endpoint"):
        port = _port_from_endpoint(str(audio_transport["endpoint"]))
        if port is not None:
            cfg.udp_audio_port = port


def _apply_dict(cfg: KokoroTTSConfig, raw: dict) -> KokoroTTSConfig:
    aliases = {
        "id": "node_id",
        "host": "node_host",
    }
    for key, val in raw.items():
        if key == "transport" and isinstance(val, dict):
            _apply_transport(cfg, val)
            continue
        field_name = aliases.get(key, key)
        if hasattr(cfg, field_name):
            setattr(cfg, field_name, val)
    return cfg


def _extract_instance(raw: dict) -> dict:
    instances = raw.get("instances")
    if isinstance(instances, list) and instances:
        instance = instances[0]
        if isinstance(instance, dict):
            return instance
    return raw


def load_config(path: Optional[str] = None) -> KokoroTTSConfig:
    """
    Load config from yaml file, falling back to defaults.
    Jaeger core will pass instance config dict at plugin load time.
    """
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml")

    if not os.path.exists(path):
        return KokoroTTSConfig()

    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    cfg = KokoroTTSConfig()
    return _apply_dict(cfg, _extract_instance(raw))


def config_from_dict(d: dict) -> KokoroTTSConfig:
    """
    Build config from a dict — used when Jaeger core passes instance config.
    Unknown keys are ignored safely.
    """
    cfg = KokoroTTSConfig()
    return _apply_dict(cfg, _extract_instance(d))
