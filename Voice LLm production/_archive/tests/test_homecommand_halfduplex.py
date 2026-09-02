"""Regression checks for the zero-argument home-command capture variant."""

import inspect
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

PROD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROD))

import voice_halfduplex as variant
import voice_live_preview_halfduplex as live_variant
import voice_chunked_preview_halfduplex as chunked_variant


# Wake behavior: retain the Home Assistant phrase and the production roster.
assert variant.match_wake("Okay, Whisper!") == ("okay whisper", "")
assert variant.match_wake("Okay whisper turn on the lights") == (
    "okay whisper", "turn on the lights")
assert variant.match_wake("Okay, whispering can you hear me?") == (
    "okay whispering", "can you hear me")
assert variant.match_wake("Hey Jaeger what time is it") is not None
assert variant.match_wake("ordinary room conversation") is None


# Frame rounding never makes a configured silence period shorter.
hangover_frames = -(-variant.SILENCE_HANGOVER_MS // variant.FRAME_MS)
minimum_frames = -(-variant.MIN_SPEECH_MS // variant.FRAME_MS)
assert hangover_frames * variant.FRAME_MS == 510
assert variant.endpoint_reason(
    speech_frames=minimum_frames,
    silent_frames=hangover_frames - 1,
    total_frames=minimum_frames + hangover_frames - 1,
) is None
assert variant.endpoint_reason(
    speech_frames=minimum_frames,
    silent_frames=hangover_frames,
    total_frames=minimum_frames + hangover_frames,
) == "silence"
assert variant.endpoint_reason(
    speech_frames=minimum_frames - 1,
    silent_frames=hangover_frames,
    total_frames=minimum_frames + hangover_frames,
) == "too_short"


class FakeMic:
    def __init__(self, frames):
        self.q = queue.Queue()
        self.paused = False
        for audio_frame in frames:
            self.q.put(audio_frame)

    def drain(self):
        with self.q.mutex:
            self.q.queue.clear()


class FakeUI:
    def status(self, *_args, **_kwargs):
        pass

    def phase(self, *_args, **_kwargs):
        pass

    def tick(self):
        pass

    def provisional(self, *_args, **_kwargs):
        pass


class FakePreview:
    def __init__(self):
        self.begins = 0
        self.feeds = 0
        self.cancels = 0

    def begin(self, _audio):
        self.begins += 1

    def feed(self, _audio):
        self.feeds += 1

    def cancel(self):
        self.cancels += 1


def frame(level):
    return np.full((variant.FRAME_SAMPLES, 1), level, dtype=np.float32)


# A short click is discarded; the following real utterance still emerges.
frames = (
    [frame(0.0)] * 3
    + [frame(0.05)] * 2
    + [frame(0.0)] * hangover_frames
    + [frame(0.0)] * 3
    + [frame(0.05)] * minimum_frames
    + [frame(0.0)] * hangover_frames
)
preview = FakePreview()
turn = variant.capture_turn(
    FakeMic(frames), 0.02, FakeUI(), preview=preview)
assert turn is not None
assert turn.reason == "silence"
assert turn.speech_ms == minimum_frames * variant.FRAME_MS
assert turn.endpoint_wait_ms == 510
assert preview.begins == 2
assert preview.cancels == 2
assert preview.feeds > 0


# Endpoint commitment preempts a running preview pass on the SAME model and
# stale provisional text is never published after the final result.
class Segment:
    def __init__(self, text):
        self.text = text


class PreemptibleModel:
    def __init__(self):
        self.preview_started = threading.Event()
        self.preview_aborted = threading.Event()
        self.final_calls = 0

    def transcribe(self, _audio, language="en", abort_callback=None):
        assert language == "en"
        if abort_callback is not None:
            self.preview_started.set()
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and not abort_callback():
                time.sleep(0.002)
            self.preview_aborted.set()
            return []
        self.final_calls += 1
        return [Segment("accurate final")]


fake_model = PreemptibleModel()
published = []
old_interval = variant.PREVIEW_INTERVAL_S
variant.PREVIEW_INTERVAL_S = 0.01
live = variant.MediumLivePreview(
    fake_model, lambda committed, pending: published.append(
        (committed, pending)))
live.start()
try:
    live.begin(np.ones(variant.SAMPLE_RATE, dtype=np.float32) * 0.05)
    assert fake_model.preview_started.wait(0.5)
    fake_turn = variant.CapturedTurn(
        audio=np.ones(variant.SAMPLE_RATE, dtype=np.float32) * 0.05,
        started_at=time.time(),
        speech_ms=1000,
        endpoint_wait_ms=510,
        peak_rms=0.05,
        reason="silence",
    )
    final_started = time.perf_counter()
    final_text, _final_ms = live.transcribe_final(fake_turn)
    assert time.perf_counter() - final_started < 0.5
    assert final_text == "accurate final"
    assert fake_model.preview_aborted.is_set()
    assert fake_model.final_calls == 1
    assert published == []
finally:
    live.stop()
    live.join(timeout=0.5)
    variant.PREVIEW_INTERVAL_S = old_interval


# Run-button startup has fixed defaults and no parser or setup-module import.
source = Path(variant.__file__).read_text()
assert "parse_args(" not in inspect.getsource(variant.main)
assert "microphone_setup" not in source
assert variant.PREFERRED_INPUT_DEVICE == "HD Pro Webcam C920"
assert variant.STT_MODEL == "medium.en"
assert variant.LIVE_STT is False
assert variant.MODE_LABEL == "TURN-BASED HALF-DUPLEX [H0]"
assert "PREVIEW_STT_MODEL" not in source
assert source.count("STTModel(") == 1

# Separate Run-ready entry points make the live-STT effect directly testable.
live_source = Path(live_variant.__file__).read_text()
assert "app.LIVE_STT = True" in inspect.getsource(live_variant.main)
assert "PREVIEW-STREAMING HALF-DUPLEX [H1]" in inspect.getsource(
    live_variant.main)
assert "parse_args(" not in inspect.getsource(live_variant.main)
assert "microphone_setup" not in live_source

# The two Live_Mic reference demos share one algorithm, represented by one
# controlled two-second-cadence variant rather than duplicate production apps.
chunked_source = Path(chunked_variant.__file__).read_text()
chunked_main = inspect.getsource(chunked_variant.main)
assert "app.LIVE_STT = True" in chunked_main
assert "app.PREVIEW_INTERVAL_S = 2.0" in chunked_main
assert "CHUNKED-PREVIEW HALF-DUPLEX [H1B]" in chunked_main
assert "parse_args(" not in chunked_main
assert "microphone_setup" not in chunked_source

print("home-command half-duplex: all checks passed")
