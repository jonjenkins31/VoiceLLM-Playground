"""
tests/test_inference.py

Unit tests for KokoroTTSNode inference and messaging in stub mode.
No kokoro, pyzmq, or sounddevice required.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kokoro_tts_node import KokoroTTSNode, KokoroTTSConfig


# ── _run_inference (stub mode) ────────────────────────────────────────────────

def test_run_inference_stub_returns_float32_array():
    """With no kokoro installed, _run_inference must return a float32 ndarray."""
    config = KokoroTTSConfig()
    node = KokoroTTSNode(config)
    node._pipeline = None  # guarantee stub mode regardless of install state
    result = node._run_inference("hello")
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32


def test_run_inference_stub_returns_nonempty_silence():
    """Stub result must be non-empty and all zeros."""
    config = KokoroTTSConfig()
    node = KokoroTTSNode(config)
    node._pipeline = None
    result = node._run_inference("hello")
    assert len(result) > 0
    assert np.all(result == 0.0)


# ── speak (stub mode) ─────────────────────────────────────────────────────────

def test_speak_stub_does_not_crash():
    """speak() must complete without raising in stub mode."""
    async def run():
        config = KokoroTTSConfig()
        node = KokoroTTSNode(config)
        await node.on_start()
        await node.speak("hello stub mode")
        await node.on_stop()

    asyncio.run(run())


def test_speak_stub_records_inference_time():
    """speak() must append to _inference_times even when kokoro is not installed."""
    async def run():
        config = KokoroTTSConfig()
        node = KokoroTTSNode(config)
        await node.on_start()
        assert len(node._inference_times) >= 1  # warmup on_start
        before = len(node._inference_times)

        await node.speak("record me")
        assert len(node._inference_times) == before + 1
        assert node._inference_times[-1] >= 0.0
        await node.on_stop()

    asyncio.run(run())


def test_speak_stub_sets_last_utterance_ts():
    """_last_utterance_ts must be a float after speak() completes."""
    async def run():
        config = KokoroTTSConfig()
        node = KokoroTTSNode(config)
        await node.on_start()
        await node.speak("timestamp test")
        assert isinstance(node._last_utterance_ts, float)
        await node.on_stop()

    asyncio.run(run())


def test_speak_stub_status_returns_to_idle():
    """status must be 'idle' after speak() finishes."""
    async def run():
        config = KokoroTTSConfig()
        node = KokoroTTSNode(config)
        await node.on_start()
        await node.speak("idle status test")
        assert node.status == "idle"
        await node.on_stop()

    asyncio.run(run())


def test_speak_empty_text_is_ignored():
    async def run():
        config = KokoroTTSConfig()
        node = KokoroTTSNode(config)
        await node.speak("   ")
        assert node._last_audio_error == "empty text"
        assert node.status == "idle"

    asyncio.run(run())


# ── healthcheck after speak ───────────────────────────────────────────────────

def test_healthcheck_reflects_stub_inference_metrics():
    """After speaking, healthcheck must show latency and last utterance metrics."""
    async def run():
        config = KokoroTTSConfig()
        node = KokoroTTSNode(config)
        await node.on_start()
        await node.speak("healthcheck test")
        health = await node.healthcheck()
        await node.on_stop()

        assert isinstance(health["model_loaded"], bool)
        assert health["avg_inference_latency_ms"] is not None
        assert health["avg_inference_latency_ms"] >= 0.0
        assert health["last_utterance_ts"] is not None

    asyncio.run(run())


# ── _pack / _unpack roundtrip ─────────────────────────────────────────────────

def test_pack_returns_bytes():
    config = KokoroTTSConfig()
    node = KokoroTTSNode(config)
    packed = node._pack("event/tts/ready", {"status": "ready"})
    assert isinstance(packed, bytes)
    assert len(packed) > 0


def test_pack_unpack_roundtrip_preserves_topic_and_payload():
    config = KokoroTTSConfig()
    node = KokoroTTSNode(config)
    topic = "event/tts/done"
    payload = {"text": "hello i am jaeger", "latency_ms": 42.0}

    packed = node._pack(topic, payload)
    unpacked = node._unpack(packed)

    assert unpacked["topic"] == topic
    assert unpacked["payload"] == payload


def test_pack_unpack_envelope_contains_required_keys():
    config = KokoroTTSConfig()
    node = KokoroTTSNode(config)
    packed = node._pack("event/tts/speaking", {"text": "test"})
    unpacked = node._unpack(packed)

    for key in ("id", "topic", "timestamp", "payload"):
        assert key in unpacked, f"Envelope missing key: {key!r}"
