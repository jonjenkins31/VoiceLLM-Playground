"""
tests/test_transport.py

Tests for audio.py transport functions:
  chunk_pcm, send_pcm_udp, pcm_to_wav

No kokoro, pyzmq, or sounddevice required — numpy only.
"""
from __future__ import annotations

import socket
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kokoro_tts_node.audio import (
    audio_stats,
    chunk_pcm,
    normalize_pcm,
    pcm_float_to_int16,
    pcm_to_float32,
    pcm_to_wav,
    with_tail_silence,
    play_local,
    send_pcm_udp,
)


class FakeTensor:
    def __init__(self, data):
        self._data = np.asarray(data, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self._data


# ── chunk_pcm ─────────────────────────────────────────────────────────────────

def test_chunk_pcm_total_bytes_equals_samples_times_two():
    """float32 → int16 → 2 bytes per sample."""
    pcm = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
    chunks = list(chunk_pcm(pcm, chunk_size=4096))
    total = sum(len(c) for c in chunks)
    assert total == len(pcm) * 2  # 5 samples * 2 = 10 bytes


def test_chunk_pcm_all_but_last_chunk_are_full_size():
    """100 samples = 200 bytes; chunk_size=48 → four 48-byte chunks + one 8-byte tail."""
    pcm = np.zeros(100, dtype=np.float32)
    chunks = list(chunk_pcm(pcm, chunk_size=48))
    assert len(chunks) == 5
    for c in chunks[:-1]:
        assert len(c) == 48
    assert len(chunks[-1]) == 8  # 200 - 4*48 = 8


def test_chunk_pcm_single_chunk_when_pcm_fits():
    """Small array that fits in one chunk."""
    pcm = np.zeros(10, dtype=np.float32)
    chunks = list(chunk_pcm(pcm, chunk_size=4096))
    assert len(chunks) == 1
    assert len(chunks[0]) == 20  # 10 samples * 2 bytes


def test_chunk_pcm_float32_clips_and_converts():
    """Values outside [-1, 1] are clipped before int16 conversion."""
    pcm = np.array([2.0, -2.0, 0.0], dtype=np.float32)
    chunks = list(chunk_pcm(pcm, chunk_size=4096))
    data = b"".join(chunks)
    result = np.frombuffer(data, dtype=np.int16)
    assert result[0] == 32767   # clipped to +1.0 * 32767
    assert result[1] == -32767  # clipped to -1.0 * 32767
    assert result[2] == 0


def test_chunk_pcm_int16_input_passthrough():
    """int16 input is not double-converted; byte count is still samples*2."""
    pcm = np.array([0, 100, -100, 200], dtype=np.int16)
    chunks = list(chunk_pcm(pcm, chunk_size=4096))
    total = sum(len(c) for c in chunks)
    assert total == len(pcm) * 2


def test_normalize_pcm_accepts_tensor_like_audio():
    pcm = FakeTensor([[0.0, 0.5, -0.5]])
    result = normalize_pcm(pcm)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    assert result.tolist() == [0.0, 0.5, -0.5]


def test_pcm_float_to_int16_accepts_tensor_like_audio():
    pcm = FakeTensor([0.0, 1.0, -1.0])
    result = pcm_float_to_int16(pcm)
    assert result.dtype == np.int16
    assert result.tolist() == [0, 32767, -32767]


def test_pcm_to_float32_scales_int16_input():
    pcm = np.array([0, 32767, -32767], dtype=np.int16)
    result = pcm_to_float32(pcm)
    assert result.dtype == np.float32
    assert result.tolist() == [0.0, 1.0, -1.0]


def test_audio_stats_reports_duration_and_peak():
    pcm = np.array([0.0, 0.25, -0.5], dtype=np.float32)
    stats = audio_stats(pcm, sample_rate=1000)
    assert stats.frames == 3
    assert stats.duration_ms == 3.0
    assert stats.peak == 0.5


def test_play_local_rejects_empty_audio_without_sounddevice():
    result = play_local(np.array([], dtype=np.float32), sample_rate=24000)
    assert result.ok is False
    assert result.error == "no audio samples generated"


def test_play_local_rejects_silent_audio_without_sounddevice():
    result = play_local(np.zeros(100, dtype=np.float32), sample_rate=24000)
    assert result.ok is False
    assert result.error == "generated audio is silent"


def test_with_tail_silence_appends_expected_frames():
    pcm = np.array([0.1, -0.1], dtype=np.float32)
    result = with_tail_silence(pcm, sample_rate=1000, tail_ms=3)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, np.array([0.1, -0.1, 0.0, 0.0, 0.0], dtype=np.float32))


# ── pcm_to_wav ────────────────────────────────────────────────────────────────

def test_pcm_to_wav_creates_nonempty_file():
    pcm_bytes = bytes(100)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    pcm_to_wav(pcm_bytes, path, sample_rate=24000)
    assert Path(path).stat().st_size > 0


def test_pcm_to_wav_file_is_valid_wav():
    """wave.open must succeed and report correct params."""
    pcm = np.zeros(24000, dtype=np.float32)
    pcm_bytes = (np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16).tobytes()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name

    pcm_to_wav(pcm_bytes, path, sample_rate=24000)

    with wave.open(path, "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2        # int16 = 2 bytes
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 24000


def test_pcm_to_wav_respects_sample_rate():
    pcm_bytes = bytes(48000 * 2)  # 48000 samples of int16
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    pcm_to_wav(pcm_bytes, path, sample_rate=48000)
    with wave.open(path, "rb") as wf:
        assert wf.getframerate() == 48000


# ── send_pcm_udp ──────────────────────────────────────────────────────────────

def test_send_pcm_udp_returns_correct_byte_count():
    """Bytes sent must equal num_samples * 2 (int16 conversion)."""
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        receiver.bind(("127.0.0.1", 0))
    except PermissionError as e:
        receiver.close()
        pytest.skip(f"UDP bind not allowed in this environment: {e}")
    port = receiver.getsockname()[1]
    receiver.settimeout(0.5)

    pcm = np.ones(500, dtype=np.float32) * 0.1
    # chunk_size=1000 → all 1000 bytes in a single chunk; nearly instant
    sent = send_pcm_udp(pcm, host="127.0.0.1", port=port, chunk_size=1000, sample_rate=24000)
    receiver.close()

    assert sent == len(pcm) * 2  # 500 * 2 = 1000 bytes
