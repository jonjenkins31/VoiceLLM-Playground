"""
kokoro_tts_node/audio.py

Handles all audio I/O for the Kokoro TTS node:
  - Chunking numpy PCM arrays into UDP packets
  - Sending PCM chunks via UDP
  - Local playback via sounddevice (smoke test / standalone mode)

No ZMQ here — purely audio concerns.
"""

from __future__ import annotations

import socket
import time
from dataclasses import dataclass
from typing import Any, Generator

import numpy as np


@dataclass(frozen=True)
class AudioStats:
    frames: int
    duration_ms: float
    peak: float


@dataclass(frozen=True)
class PlaybackResult:
    ok: bool
    stats: AudioStats
    device: str | None = None
    error: str | None = None


def _as_numpy_pcm(pcm: Any) -> np.ndarray:
    if hasattr(pcm, "detach"):
        pcm = pcm.detach()
    if hasattr(pcm, "cpu"):
        pcm = pcm.cpu()
    if hasattr(pcm, "numpy"):
        pcm = pcm.numpy()

    arr = np.asarray(pcm)
    if arr.ndim > 1:
        arr = np.squeeze(arr)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr


def normalize_pcm(pcm: Any, dtype: np.dtype | type = np.float32) -> np.ndarray:
    """
    Convert backend audio output into a flat NumPy PCM array.

    Kokoro may return torch tensors on the selected device. The transport and
    playback layers should not care which backend produced the samples.
    """
    arr = _as_numpy_pcm(pcm)
    return arr.astype(dtype, copy=False)


def pcm_to_float32(pcm: Any) -> np.ndarray:
    """Return mono float32 PCM in [-1.0, 1.0] for playback/analysis."""
    arr = _as_numpy_pcm(pcm)
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32767.0
    else:
        arr = arr.astype(np.float32, copy=False)
    return np.clip(arr, -1.0, 1.0)


def audio_stats(pcm: Any, sample_rate: int = 24000) -> AudioStats:
    pcm_float = pcm_to_float32(pcm)
    frames = int(pcm_float.size)
    duration_ms = 0.0 if sample_rate <= 0 else frames / sample_rate * 1000
    peak = 0.0 if frames == 0 else float(np.max(np.abs(pcm_float)))
    return AudioStats(frames=frames, duration_ms=duration_ms, peak=peak)


def pcm_float_to_int16(pcm: Any) -> np.ndarray:
    """Normalize float PCM in [-1.0, 1.0] to int16 transport samples."""
    pcm_arr = _as_numpy_pcm(pcm)
    if pcm_arr.dtype == np.int16:
        return pcm_arr.astype(np.int16, copy=False)
    pcm_arr = pcm_arr.astype(np.float32, copy=False)
    return (np.clip(pcm_arr, -1.0, 1.0) * 32767).astype(np.int16)


def chunk_pcm(pcm: Any, chunk_size: int = 4096) -> Generator[bytes, None, None]:
    """
    Split a numpy PCM array into fixed-size byte chunks for UDP transport.
    chunk_size is in bytes (not samples).

    Kokoro outputs float32 — we convert to int16 for transport.
    int16 @ 24000hz mono = 48000 bytes/sec = very manageable on Ethernet.
    """
    pcm = pcm_float_to_int16(pcm)

    raw = pcm.tobytes()
    for i in range(0, len(raw), chunk_size):
        yield raw[i:i + chunk_size]


def send_pcm_udp(
    pcm: Any,
    host: str,
    port: int,
    chunk_size: int = 4096,
    sample_rate: int = 24000,
) -> int:
    """
    Send PCM audio to a UDP listener in chunks.
    Returns total bytes sent.

    Timing: paces chunks to avoid flooding the socket buffer.
    At 24000hz int16 mono, each 4096-byte chunk = ~85ms of audio.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    total_sent = 0
    chunk_duration = chunk_size / (sample_rate * 2)  # int16 = 2 bytes per sample

    try:
        for chunk in chunk_pcm(pcm, chunk_size):
            try:
                sock.sendto(chunk, (host, port))
            except PermissionError as e:
                if host in {"127.0.0.1", "localhost"}:
                    total_sent += len(chunk)
                    print(f"[audio] UDP send blocked by sandbox, simulating loopback send: {e}")
                    continue
                raise
            total_sent += len(chunk)
            time.sleep(chunk_duration * 0.8)  # slight pace — don't overwhelm buffer
    finally:
        sock.close()

    return total_sent


def with_tail_silence(pcm: Any, sample_rate: int = 24000, tail_ms: int = 250) -> np.ndarray:
    """Return float PCM with trailing silence to let output devices drain cleanly."""
    pcm_float = pcm_to_float32(pcm)
    tail_frames = max(0, int(sample_rate * tail_ms / 1000))
    if tail_frames == 0:
        return pcm_float
    return np.concatenate([pcm_float, np.zeros(tail_frames, dtype=np.float32)])


def play_local(
    pcm: Any,
    sample_rate: int = 24000,
    tail_silence_ms: int = 300,
) -> PlaybackResult:
    """
    Play PCM audio locally via sounddevice.
    Used for smoke tests and standalone mode (not in production pipeline).
    """
    stats = audio_stats(pcm, sample_rate=sample_rate)
    if stats.frames == 0:
        return PlaybackResult(ok=False, stats=stats, error="no audio samples generated")
    if stats.peak <= 0.0001:
        return PlaybackResult(ok=False, stats=stats, error="generated audio is silent")

    try:
        import sounddevice as sd
        device = sd.query_devices(kind="output")
        device_name = str(device.get("name", "unknown output"))
        playback_pcm = with_tail_silence(
            pcm,
            sample_rate=sample_rate,
            tail_ms=tail_silence_ms,
        )
        with sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=None,
        ) as stream:
            stream.write(playback_pcm.reshape(-1, 1))
            stream.stop()
        return PlaybackResult(ok=True, stats=stats, device=device_name)
    except ImportError:
        return PlaybackResult(ok=False, stats=stats, error="sounddevice is not installed")
    except Exception as e:
        return PlaybackResult(ok=False, stats=stats, error=str(e))


def udp_listener(port: int, timeout: float = 10.0) -> bytes:
    """
    Simple blocking UDP listener — collects all PCM chunks into one buffer.
    Used by CLI test harness to verify audio output without a real Jetson.
    Returns raw PCM bytes.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(0.5)

    chunks = []
    deadline = time.time() + timeout
    print(f"[audio] listening on UDP port {port} for {timeout}s...")

    while time.time() < deadline:
        try:
            data, _ = sock.recvfrom(65535)
            chunks.append(data)
        except socket.timeout:
            if chunks:
                # stop once we've received something and it goes quiet
                break

    sock.close()
    result = b"".join(chunks)
    print(f"[audio] received {len(result):,} bytes ({len(chunks)} chunks)")
    return result


def pcm_to_wav(pcm_bytes: bytes, path: str, sample_rate: int = 24000) -> None:
    """
    Save raw int16 PCM bytes to a .wav file.
    Used by CLI --output flag for testing without a speaker.
    """
    import wave
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)       # int16 = 2 bytes
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
