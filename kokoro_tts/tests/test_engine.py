"""
tests/test_engine.py

Unit tests for the reusable TTS engine boundary.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kokoro_tts_node import KokoroEngine, KokoroTTSConfig, SynthesisResult


def test_engine_stub_stream_returns_silence_chunk():
    config = KokoroTTSConfig()
    engine = KokoroEngine(config)
    engine.pipeline = None

    chunks = list(engine.stream("hello"))

    assert len(chunks) == 1
    assert chunks[0].dtype == np.float32
    assert len(chunks[0]) == int(config.sample_rate * 0.5)
    assert np.all(chunks[0] == 0.0)


def test_engine_stub_synthesize_returns_result_object():
    config = KokoroTTSConfig()
    engine = KokoroEngine(config)
    engine.pipeline = None

    result = engine.synthesize("hello")

    assert isinstance(result, SynthesisResult)
    assert result.sample_rate == config.sample_rate
    assert result.voice == config.voice
    assert result.device == config.device
    assert result.latency_ms >= 0.0
    assert len(result.pcm) == int(config.sample_rate * 0.5)


def test_engine_prepare_text_adds_punctuation_for_short_utterances():
    engine = KokoroEngine(KokoroTTSConfig())
    assert engine.prepare_text(" hello ") == "hello."
    assert engine.prepare_text("hello!") == "hello!"


def test_engine_synthesize_empty_text_returns_none():
    engine = KokoroEngine(KokoroTTSConfig())
    assert engine.synthesize("   ") is None


def test_engine_unload_clears_model_state():
    engine = KokoroEngine(KokoroTTSConfig())
    engine.pipeline = object()
    engine.model_loaded = True

    engine.unload()

    assert engine.pipeline is None
    assert engine.model_loaded is False
