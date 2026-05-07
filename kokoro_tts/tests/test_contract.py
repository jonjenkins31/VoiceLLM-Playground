"""
tests/test_contract.py

Validates the Jaeger plugin and node contracts.
No kokoro, pyzmq, or sounddevice required — runs in stub mode.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kokoro_tts_node import (
    KokoroTTSPlugin,
    KokoroTTSNode,
    KokoroTTSConfig,
    load_config,
    config_from_dict,
    PLUGIN_NAME,
    PLUGIN_VERSION,
)


# ── Plugin contract ───────────────────────────────────────────────────────────

def test_plugin_name_is_string():
    plugin = KokoroTTSPlugin()
    assert isinstance(plugin.plugin_name, str)
    assert plugin.plugin_name == PLUGIN_NAME


def test_plugin_version_is_semver_string():
    plugin = KokoroTTSPlugin()
    assert isinstance(plugin.plugin_version, str)
    assert plugin.plugin_version == PLUGIN_VERSION
    parts = plugin.plugin_version.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


def test_plugin_topics_has_input_and_output_keys():
    """Keys must be exactly 'input' and 'output' (not 'inputs'/'outputs')."""
    plugin = KokoroTTSPlugin()
    assert "input" in plugin.plugin_topics
    assert "output" in plugin.plugin_topics
    assert isinstance(plugin.plugin_topics["input"], list)
    assert isinstance(plugin.plugin_topics["output"], list)
    assert "pipeline/tts/input" in plugin.plugin_topics["input"]


def test_plugin_healthcheck_before_load_returns_valid_structure():
    async def run():
        plugin = KokoroTTSPlugin()
        health = await plugin.healthcheck()

        assert isinstance(health, dict)
        assert health["loaded"] is False
        # Required node healthcheck keys must still be present when unloaded
        for key in ("status", "model_loaded", "voice", "avg_inference_latency_ms", "last_utterance_ts"):
            assert key in health, f"Missing required healthcheck key: {key!r}"

    asyncio.run(run())


def test_plugin_load_returns_bool():
    async def run():
        plugin = KokoroTTSPlugin()
        result = await plugin.load({})
        assert isinstance(result, bool)
        await plugin.unload()

    asyncio.run(run())


def test_plugin_unload_returns_true():
    async def run():
        plugin = KokoroTTSPlugin()
        await plugin.load({})
        result = await plugin.unload()
        assert result is True

    asyncio.run(run())


# ── Node contract ─────────────────────────────────────────────────────────────

def test_node_has_required_string_attributes():
    config = KokoroTTSConfig()
    node = KokoroTTSNode(config)
    assert isinstance(node.node_id, str)
    assert isinstance(node.node_type, str)
    assert isinstance(node.node_host, str)
    assert isinstance(node.status, str)


def test_node_healthcheck_returns_all_required_keys():
    async def run():
        config = KokoroTTSConfig()
        node = KokoroTTSNode(config)
        await node.on_start()
        health = await node.healthcheck()
        await node.on_stop()

        required_keys = (
            "status",
            "model_loaded",
            "voice",
            "avg_inference_latency_ms",
            "last_utterance_ts",
        )
        for key in required_keys:
            assert key in health, f"Missing required healthcheck key: {key!r}"

    asyncio.run(run())


def test_node_status_starts_idle():
    config = KokoroTTSConfig()
    node = KokoroTTSNode(config)
    assert node.status == "idle"


def test_node_on_start_sets_status_to_idle_after_loading():
    async def run():
        config = KokoroTTSConfig()
        node = KokoroTTSNode(config)
        await node.on_start()
        assert node.status == "idle"
        await node.on_stop()

    asyncio.run(run())


# ── Config contract ───────────────────────────────────────────────────────────

def test_config_default_fields():
    config = KokoroTTSConfig()
    assert config.node_id == "tts_kokoro"
    assert config.node_host == "jetson"
    assert config.voice == "af_heart"
    assert config.sample_rate == 24000


def test_load_config_returns_config_object():
    cfg = load_config()
    assert isinstance(cfg, KokoroTTSConfig)


def test_config_from_dict_overrides_specified_keys():
    cfg = config_from_dict({"voice": "bf_emma", "device": "cuda"})
    assert cfg.voice == "bf_emma"
    assert cfg.device == "cuda"
    # Defaults preserved for unspecified fields
    assert cfg.node_id == "tts_kokoro"
    assert cfg.sample_rate == 24000


def test_config_from_dict_accepts_jaeger_instance_aliases_and_transport():
    cfg = config_from_dict({
        "id": "tts_alt",
        "host": "mac",
        "voice": "bf_emma",
        "transport": {
            "pipeline/tts/input": {"endpoint": "tcp://127.0.0.1:6101"},
            "event/tts/ready": {"endpoint": "tcp://127.0.0.1:6103"},
            "sensor/audio/speaker_out": {"host": "127.0.0.1", "port": 6200},
        },
    })
    assert cfg.node_id == "tts_alt"
    assert cfg.node_host == "mac"
    assert cfg.voice == "bf_emma"
    assert cfg.zmq_pull_port == 6101
    assert cfg.zmq_event_port == 6103
    assert cfg.udp_audio_host == "127.0.0.1"
    assert cfg.udp_audio_port == 6200


def test_config_from_dict_ignores_unknown_keys():
    # Must not raise even with garbage keys
    cfg = config_from_dict({"voice": "af_heart", "totally_unknown_key": "ignored"})
    assert cfg.voice == "af_heart"
    assert not hasattr(cfg, "totally_unknown_key")
