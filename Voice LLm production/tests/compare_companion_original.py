"""Regression guard against the measured frozen half-duplex baseline.

The obsolete executable snapshots were retired after their hashes and results
were recorded in COMPANION_VS_ORIGINAL.md. Baseline numbers remain immutable
data here; current behavior is still exercised against real audio.
"""

import ast
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import webrtcvad

PROD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROD))

import voice_companion_sequential_halfduplex as companion

ORIGINAL_CALLS = {
    "stt_wrappers": 3, "direct_stt": 1, "wake_matches": 4,
    "close_calls": 0, "max_calls": 1,
}
SECOND_ORIGINAL_CALLS = {
    "stt_wrappers": 3, "direct_stt": 1, "wake_matches": 3,
    "close_calls": 0, "max_calls": 1,
}


def main_call_counts(path: Path) -> dict[str, int]:
    tree = ast.parse(path.read_text())
    main = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    names = []
    for node in ast.walk(main):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            names.append(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            names.append(node.func.attr)
    return {
        "stt_wrappers": names.count("transcribe_accurate"),
        "direct_stt": names.count("transcribe"),
        "wake_matches": sum(names.count(name) for name in (
            "find_wake", "find_wake_phrase", "_match_wake")),
        "close_calls": names.count("closes_conversation"),
        "max_calls": names.count("max"),
    }


original_calls = ORIGINAL_CALLS
second_original_calls = SECOND_ORIGINAL_CALLS
companion_calls = main_call_counts(PROD / "voice_companion_sequential_halfduplex.py")
assert original_calls["stt_wrappers"] == 3
assert second_original_calls["stt_wrappers"] == 3
assert companion_calls["stt_wrappers"] == 0
assert companion_calls["direct_stt"] == 0
assert companion_calls["wake_matches"] < original_calls["wake_matches"]
# Both references continuously renew their contextual timer using max(), and
# neither main() calls its closer (the later file merely defines one). The
# candidate must prove these behavioral call-site differences, not the
# existence of helper definitions.
assert original_calls["close_calls"] == 0
assert second_original_calls["close_calls"] == 0
assert companion_calls["close_calls"] == 1
assert original_calls["max_calls"] == 1
assert second_original_calls["max_calls"] == 1
assert companion_calls["max_calls"] == 0


# Precision/recall improvements without loosening the ordinary-speech negatives.
for text in ("hey jaeger what time is it", "hey robot what time is it"):
    assert companion.find_wake(text)[0]
for text in ("hay jaeger what time is it", "a jaeger what time is it"):
    assert companion.find_wake(text)[0]
for text in ("jaeger", "the jaeger moved", "the computer crashed",
             "my computer is slow"):
    assert not companion.find_wake(text)[0]
assert not companion.find_wake("hey sirius is bright")[0]


# Preserve the original's correct contextual timing and add explicit closure.
windows = [(1, False, 15.0), (1, True, 27.0),
           (4, False, 36.0), (4, True, 45.0)]
for turns, asked, expected in windows:
    assert companion.followup_window(turns, asked) == expected
assert companion.closes_conversation("Cool, thanks, bye.")


# The original fragments a 1.5 s incomplete pause; the companion deliberately
# waits through it. This is a correctness/latency tradeoff, not a free speedup.
original_incomplete_frames = 700 // companion.FRAME_MS
companion_incomplete_frames = (
    companion.SILENCE_HANGOVER_MS // companion.FRAME_MS)
assert original_incomplete_frames < 1500 // companion.FRAME_MS
assert companion.endpoint_reason(
    in_speech=True,
    speech_blocks=100,
    silent_blocks=1500 // companion.FRAME_MS,
    min_speech_blocks=13,
    silence_blocks_to_end=companion_incomplete_frames,
    sentence_end_blocks=350 // companion.FRAME_MS,
    sentence_ready=False,
    complete=False,
    over_soft=False,
    at_hard=False,
) is None


speech, sample_rate = sf.read(
    PROD / "tests/results/librispeech_2026-08-20_213921/audio/7976-105575-0005.flac",
    dtype="float32",
)
assert sample_rate == companion.SAMPLE_RATE
rng = np.random.default_rng(7)
hiss = rng.normal(0.0, 0.10, len(speech)).astype(np.float32)
claps = np.zeros(4 * sample_rate, dtype=np.float32)
for center in range(4000, len(claps) - 1600, 8000):
    envelope = np.exp(-np.arange(1600) / 260)
    claps[center:center + 1600] = (
        0.8 * envelope * rng.normal(size=1600)).astype(np.float32)


def frames(samples: np.ndarray) -> list[np.ndarray]:
    size = companion.FRAME_SAMPLES
    return [samples[i:i + size]
            for i in range(0, len(samples) - size + 1, size)]


def webrtc_rate(samples: np.ndarray) -> tuple[float, float, list[bool]]:
    detector = webrtcvad.Vad(3)
    packets = frames(samples)
    started = time.perf_counter_ns()
    decisions = []
    for frame in packets:
        pcm = (frame * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        decisions.append(detector.is_speech(pcm, sample_rate))
    usec = (time.perf_counter_ns() - started) / len(packets) / 1000
    return float(np.mean(decisions)), usec, decisions


def silero_rate(samples: np.ndarray) -> tuple[float, float, list[bool]]:
    detector = companion.SileroVad()
    active = False
    packets = frames(samples)
    started = time.perf_counter_ns()
    decisions = []
    for frame in packets:
        probability = detector.probability(frame)
        threshold = detector.close_p if active else detector.open_p
        voiced = probability >= threshold
        active = active or voiced
        decisions.append(voiced)
    usec = (time.perf_counter_ns() - started) / len(packets) / 1000
    return float(np.mean(decisions)), usec, decisions


rates = {}
for label, samples in (("speech", speech), ("hiss", hiss), ("claps", claps)):
    rates[label] = {"original": webrtc_rate(samples),
                    "companion": silero_rate(samples)}

assert rates["speech"]["companion"][0] >= rates["speech"]["original"][0]
assert rates["hiss"]["original"][0] == 1.0
assert rates["hiss"]["companion"][0] == 0.0
assert rates["claps"]["companion"][0] == 0.0
assert webrtc_rate(speech)[2] == webrtc_rate(speech)[2]
assert silero_rate(speech)[2] == silero_rate(speech)[2]

print("original calls:", original_calls)
print("second original calls:", second_original_calls)
print("companion calls:", companion_calls)
for label in ("speech", "hiss", "claps"):
    old = rates[label]["original"]
    new = rates[label]["companion"]
    print(f"{label}: admitted original={old[0]:.1%}, companion={new[0]:.1%}; "
          f"VAD cost original={old[1]:.1f}us, companion={new[1]:.1f}us/frame")
print("comparison invariants ok")
