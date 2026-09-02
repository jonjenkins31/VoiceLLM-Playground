"""Focused checks for the always-on companion's real routing and VAD."""

import json
import inspect
import queue
import sys
import threading
from pathlib import Path

import numpy as np
import soundfile as sf
from rich.text import Text

PROD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROD))

import voice_preview_stream_halfduplex as companion


# The trigger remains part of committed text; only the LLM command is stripped.
spoken = "Hey Jaeger, what time is it?"
assert companion.committed_user_text(spoken, "what time is it") == spoken
assert companion.committed_user_text("", "what time is it") == "what time is it"
fields = companion.context_log_fields(
    spoken, "what time is it", wake="hey jaeger", followup=False)
assert fields == {
    "text": spoken,
    "command": "what time is it",
    "wake": "hey jaeger",
    "followup": False,
}
highlighted = Text(spoken)
assert companion.highlight_trigger(highlighted, "hey jaeger") == 1
assert highlighted.spans


# Sequential efficiency: main consumes the worker's endpoint-finalized text;
# it must never run a second STT inference over the same audio.
assert ".transcribe(" not in inspect.getsource(companion.main)
assert "transcribe_accurate" not in inspect.getsource(companion.main)


class NeverTranscribe:
    def transcribe(self, *_args, **_kwargs):
        raise AssertionError("finalized worker text must not be decoded again")


finalizer = object.__new__(companion.VadWorker)
finalizer.post_pad_samples = 0
finalizer.stt_model = NeverTranscribe()
finalizer.stt_lock = threading.Lock()
finalizer.phrase_queue = queue.Queue()
finalizer.on_environment = None
finalizer.on_untranscribed = None
finalizer._finalize(
    [np.full((companion.FRAME_SAMPLES, 1), 0.05, dtype=np.float32)],
    "Hey Jaeger, what time is it?",
)
queued = finalizer.phrase_queue.get_nowait()
assert queued[1] == "Hey Jaeger, what time is it?"
assert queued[5] == 0.0


class FakeMic:
    def __init__(self):
        self.paused = False
        self.drains = 0

    def drain(self):
        self.drains += 1


fake_mic = FakeMic()
with companion.paused_capture(fake_mic):
    assert fake_mic.paused
    with companion.paused_capture(fake_mic):
        assert fake_mic.paused
    assert fake_mic.paused
assert not fake_mic.paused
assert fake_mic.drains == 2       # nested playback adds no redundant drains
assert "with paused_capture(mic)" in inspect.getsource(companion.main)


# The real log reproduces the reported fragmentation. These were separate
# endpointed turns, not merely revisions inside one streaming transcript.
records = [
    json.loads(line)
    for line in (PROD / "logs/voice_2026-08-29.jsonl").read_text().splitlines()
]
fragments = [
    row for row in records
    if row.get("app") == "voice_sequential_halfduplex(doesnt wait to lisetn)"
    and row.get("text") in {"Googles.", "Go.", "Can you hear me?"}
]
tail = next(
    i for i, row in enumerate(fragments)
    if row["text"] == "Googles."
)
sequence = fragments[tail:tail + 3]
assert [row["text"] for row in sequence] == [
    "Googles.", "Go.", "Can you hear me?"
]
assert sequence[1]["t"] - sequence[0]["t"] < 1.5
assert sequence[2]["t"] - sequence[1]["t"] < 1.5


# A mid-clause thinking pause must survive 1.5 s. A settled complete sentence
# can still close quickly, which preserves responsiveness without fragmenting.
common = dict(
    in_speech=True,
    speech_blocks=100,
    min_speech_blocks=13,
    silence_blocks_to_end=companion.SILENCE_HANGOVER_MS // companion.FRAME_MS,
    sentence_end_blocks=350 // companion.FRAME_MS,
    over_soft=False,
    at_hard=False,
)
assert companion.endpoint_reason(
    **common, silent_blocks=1500 // companion.FRAME_MS,
    sentence_ready=False, complete=False) is None
assert companion.endpoint_reason(
    **common, silent_blocks=companion.SILENCE_HANGOVER_MS // companion.FRAME_MS,
    sentence_ready=False, complete=False) == "incomplete_pause"
assert companion.endpoint_reason(
    **common, silent_blocks=350 // companion.FRAME_MS,
    sentence_ready=True, complete=True) == "complete_pause"
assert companion.endpoint_reason(
    **{**common, "speech_blocks": 1},
    silent_blocks=companion.SILENCE_HANGOVER_MS // companion.FRAME_MS,
    sentence_ready=False, complete=False) == "too_short"


# All five stages are on the callable route that guards the LLM boundary.
audio = np.full(companion.FRAME_SAMPLES * 20, 0.05, dtype=np.float32)
action, sound, state, addressed = companion.route_committed(
    audio, "hey jaeger what time is it", wake_hit=True,
    in_conversation=False)
assert (action, sound, state, addressed) == (
    companion.Reply.ANSWER,
    companion.Sound.SPEECH,
    companion.State.COMMITTED,
    True,
)
assert companion.route_committed(
    audio, "the television is still talking", wake_hit=False,
    in_conversation=False)[0] == companion.Reply.LOG_ONLY
assert companion.route_committed(
    audio, "(clapping)", wake_hit=True,
    in_conversation=False)[0] == companion.Reply.LOG_ONLY
assert companion.state_of("half a question", endpointed=False) == companion.State.FORMING


# Conversation is contextual and explicitly closes on goodbye.
assert companion.route_committed(
    audio, "one more thing", wake_hit=False,
    in_conversation=True)[0] == companion.Reply.ANSWER
assert companion.closes_conversation("Cool, thanks, bye.")
assert companion.closes_conversation("Okay, thanks. Bye. Thank you.")
assert companion.closes_conversation("goodbuy")
assert companion.closes_conversation("Good buy, Jaeger.")
assert not companion.closes_conversation("By the way, one more thing")
assert not companion.closes_conversation("I said goodbye to her")
assert not companion.closes_conversation("That was a good buy for us")
assert companion.turn_started_in_followup(99.9, 100.0)
assert not companion.turn_started_in_followup(100.1, 100.0)
assert not companion.turn_started_in_followup(99.9, 0.0)
# Exact live regression: this farewell failed to close, then ordinary speech
# was accepted roughly 53 seconds later. It is outside even the maximum
# contextual window and must require a fresh wake phrase.
# The app name in a LOG is history, not a reference to the current filename.
# These rows were written when the file was called
# voice_companion_sequential_halfduplex.py; renaming the file does not
# retroactively change what a past session recorded, and rewriting the log to
# match would destroy the evidence this regression test exists to hold.
LOGGED_AS = "voice_companion_sequential_halfduplex"
live_goodbye = next(
    row for row in records
    if row.get("app") == LOGGED_AS
    and row.get("text") == "Okay, thanks. Bye. Thank you."
)
late_room_speech = next(
    row for row in records
    if row.get("app") == LOGGED_AS
    and row.get("text") == "Who are you?"
    and row["t"] > live_goodbye["t"]
)
assert late_room_speech["t"] - live_goodbye["t"] > 50.0
assert companion.closes_conversation(live_goodbye["command"])
assert not companion.turn_started_in_followup(
    late_room_speech["t"], live_goodbye["t"] + companion.FOLLOWUP_MAX_S)
main_source = inspect.getsource(companion.main)
assert "followup_deadline = max" not in main_source
assert 'reply = "Goodbye."' in main_source
assert companion.followup_window(turns=1) == 15.0
assert companion.followup_window(turns=1, agent_asked=True) == 27.0
assert companion.followup_window(turns=4) == 36.0
assert companion.followup_window(turns=4, agent_asked=True) == 45.0


# Exercise the actual ONNX detector on checked-in real speech and deterministic
# broadband/impulse noise. This catches a silent fallback to WebRTC or energy.
speech_path = (PROD / "tests/results/librispeech_2026-08-20_213921/audio"
               / "7976-105575-0005.flac")
speech, sample_rate = sf.read(speech_path, dtype="float32")
assert sample_rate == companion.SAMPLE_RATE


def probabilities(samples: np.ndarray) -> np.ndarray:
    detector = companion.SileroVad()
    return np.asarray([
        detector.probability(samples[i:i + companion.FRAME_SAMPLES])
        for i in range(0, len(samples) - companion.FRAME_SAMPLES + 1,
                       companion.FRAME_SAMPLES)
    ])


speech_p = probabilities(speech)
speech_rate = float(np.mean(speech_p >= companion.SILERO_OPEN_P))
assert speech_rate > 0.75

rng = np.random.default_rng(7)
hiss = rng.normal(0.0, 0.10, len(speech)).astype(np.float32)
hiss_rate = float(np.mean(probabilities(hiss) >= companion.SILERO_OPEN_P))
assert hiss_rate == 0.0

claps = np.zeros(4 * companion.SAMPLE_RATE, dtype=np.float32)
for center in range(4000, len(claps) - 1600, 8000):
    envelope = np.exp(-np.arange(1600) / 260)
    claps[center:center + 1600] = (
        0.8 * envelope * rng.normal(size=1600)).astype(np.float32)
clap_rate = float(np.mean(probabilities(claps) >= companion.SILERO_OPEN_P))
assert clap_rate == 0.0


# The worker uses probability hysteresis only; amplitude is not secretly folded
# back into stage 1. A zero-energy frame follows the supplied probability.
class FakeVad:
    open_p = companion.SILERO_OPEN_P
    close_p = companion.SILERO_CLOSE_P

    def __init__(self, value: float):
        self.value = value

    def probability(self, _frame: np.ndarray) -> float:
        return self.value


worker = object.__new__(companion.VadWorker)
worker.vad = FakeVad(0.20)
worker._vad_active = False
zero_frame = np.zeros((companion.FRAME_SAMPLES, 1), dtype=np.float32)
assert not worker._is_speech(zero_frame)       # below opening threshold
worker._vad_active = True
assert worker._is_speech(zero_frame)           # above continuation threshold


# The production source itself must not retain the discarded compensators.
source = (PROD / "voice_preview_stream_halfduplex.py").read_text()
assert "import webrtcvad" not in source
assert "WORD_STALL" not in source
assert "calibrate_noise_floor" not in source
assert "noise_threshold" not in source
assert companion.STT_MODEL == "large-v3-turbo"

print(f"Silero open-frame rates: speech={speech_rate:.1%}, "
      f"hiss={hiss_rate:.1%}, claps={clap_rate:.1%}")
print("Sequential efficiency: one STT context, zero main-loop re-decodes")
print("companion routing, endpointing, closure, and Silero VAD ok")
