"""Checks for the A/B harness. Run: python test_ab_test.py

Covers the parts that must be right or the experiment is invalid: the derived
latency maths, the endpoint-cost split, failure counting, and both backends
actually satisfying the interface the UI talks to. Does not need a microphone
or a loaded model.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import sys
from pathlib import Path
PROD = Path(__file__).resolve().parents[1]          # production/
sys.path.insert(0, str(PROD))
sys.path.insert(0, str(PROD / "ab_test"))

import metrics as M
import voice_concurrent_fullduplex as _app
from scenarios import SCENARIOS, BY_KEY, RATING_DIMENSIONS
from backends.base import VoiceBackend

TMP = Path(tempfile.mkdtemp(prefix="abtest_"))


# -- metrics: the numbers the whole experiment rests on ---------------------
log = M.EventLog(TMP / "s1", "A")
log.next_turn()
t_start = log.mark(M.SPEECH_START)
log.mark(M.LAST_MEANINGFUL_AUDIO)
import time
time.sleep(0.05)
log.mark(M.SPEECH_END)                 # detector concluded 50ms after last sound
time.sleep(0.02)
log.mark(M.LLM_FIRST_TOKEN)
time.sleep(0.02)
log.mark(M.TTS_FIRST_CHUNK)
time.sleep(0.01)
log.mark(M.PLAYBACK_STARTED)

r = M.compute(log)
turn = r["turns"][0]
assert turn["response_latency_ms"] is not None
assert turn["perceived_latency_ms"] > turn["response_latency_ms"], \
    "perceived latency must include the endpoint's wait, so it is the larger number"
assert turn["endpoint_cost_ms"] >= 40, \
    f"endpoint cost should capture the ~50ms detector delay, got {turn['endpoint_cost_ms']}"
assert turn["first_semantic_ms"] is not None
assert turn["first_audio_generated_ms"] is not None

# Interruption + recovery only appear when a barge-in happened.
assert "interruption_latency_ms" not in turn
log.mark(M.BARGE_IN)
time.sleep(0.01)
log.mark(M.ASSISTANT_AUDIO_STOPPED)
time.sleep(0.01)
log.mark(M.NEXT_RESPONSE_AUDIO_STARTED)
turn = M.compute(log)["turns"][0]
assert turn["interruption_latency_ms"] is not None
assert turn["recovery_latency_ms"] >= turn["interruption_latency_ms"]

# A turn with no audio produced must not fabricate a latency.
log.next_turn()
log.mark(M.SPEECH_END)
rows = M.compute(log)["turns"]
assert rows[1]["response_latency_ms"] is None, "missing playback must stay None, not 0"

# Failures are counted by kind and validated.
log.fail("asr_error", "boom")
log.fail("asr_error", "boom again")
log.fail("audio_underrun")
out = M.compute(log)
assert out["failures"]["asr_error"] == 2 and out["failure_total"] == 3
try:
    log.fail("not_a_real_kind")
    raise SystemExit("unknown failure kinds must be rejected")
except AssertionError:
    pass

# Conversation gap: assistant stops -> user starts again.
log2 = M.EventLog(TMP / "s2", "B")
log2.next_turn()
log2.mark(M.PLAYBACK_STOPPED)
time.sleep(0.03)
log2.mark(M.SPEECH_START)
gap = M.compute(log2)["summary"]["median_conversation_gap_ms"]
assert gap is not None and gap >= 25, gap

assert M._median([]) is None
assert M._median([1.0, 3.0]) == 2.0
assert M._median([5.0, 1.0, 3.0]) == 3.0
log.close(); log2.close()
# Attribution: an application flush must never read as model barge-in.
log3 = M.EventLog(TMP / "s3", "B")
log3.next_turn()
log3.mark(M.SPEAKER_PLAYBACK_CANCELLED, source="application")
log3.mark(M.GENERATED_AUDIO_CANCELLED, source="application")
attr = M.compute(log3)["interruption_attribution"]
assert attr["app_playback_cancellations"] >= 1
assert attr["model_detected_interruptions"] == 0
assert attr["model_level_barge_in_demonstrated"] is False, \
    "app-level cancellation must never be reported as model barge-in"
log3.mark(M.MODEL_DETECTED_INTERRUPTION, source="model")
assert M.compute(log3)["interruption_attribution"]["model_level_barge_in_demonstrated"] is True
log3.close()

# Events carry a monotonic ns stamp and a generation id.
log4 = M.EventLog(TMP / "s4", "A1")
log4.mark(M.LLM_FIRST_TOKEN, generation_id=42)
e = log4.events()[0]
assert e.timestamp_ns > 0 and e.generation_id == 42
log4.close()
print("metrics ok")


# -- scenarios --------------------------------------------------------------
assert len(SCENARIOS) == 7 and len(BY_KEY) == 7
assert sum(1 for s in SCENARIOS if s.expect_interruption) == 3
assert len(RATING_DIMENSIONS) == 8
assert all(s.say for s in SCENARIOS)
print("scenarios ok")


# -- hardware ---------------------------------------------------------------
hw = _app.hardware_describe()
for key in ("os", "cpu", "ram_gb", "gpu", "vram", "inference_backend", "torch"):
    assert key in hw, f"missing hardware field: {key}"
assert _app.hardware_render(hw).count("\n") >= 8
# A model that fetches itself must not block startup; one that does not, must.
from pathlib import Path as _P
_hw = _app.hardware_describe(extra={"stt_accurate": _P("/nope/ggml-x.bin")})
_app.hardware_require(_hw)          # whisper self-downloads -> no raise
_hw = _app.hardware_describe(llm_model=_P("/nope/model.gguf"))
try:
    _app.hardware_require(_hw)
    raise SystemExit("a missing GGUF must abort — nothing downloads it")
except SystemExit as e:
    assert "Cannot start" in str(e), e
print("preflight ok")

print("hardware ok")


# -- both backends satisfy the interface the UI talks to --------------------
from backends.legacy_streaming import LegacySequentialBackend as LegacyVoiceBackend
from backends.minicpm import MiniCPMOBackend as MiniCPMVoiceBackend

for cls in (LegacyVoiceBackend, MiniCPMVoiceBackend):
    assert issubclass(cls, VoiceBackend)
    for method in ("start", "stop", "push_audio", "interrupt", "reset_conversation"):
        assert callable(getattr(cls, method)), f"{cls.__name__}.{method}"
    assert not getattr(cls, "__abstractmethods__", None), \
        f"{cls.__name__} has unimplemented abstract methods"

# The UI must be able to ask any backend whether it is genuinely full duplex.
a = LegacyVoiceBackend(Path("/nonexistent.gguf"))
b = MiniCPMVoiceBackend(Path("/nonexistent.gguf"), work_dir=TMP / "w", duplex=False)
bd = MiniCPMVoiceBackend(Path("/nonexistent.gguf"), work_dir=TMP / "w2", duplex=True)
assert a.full_duplex is False
assert b.full_duplex is False and bd.full_duplex is True, \
    "full_duplex must reflect the mode actually requested"
assert a.label == "A0" and b.label == "B"

# Event/audio subscription plumbing works without a model.
seen = []
b.subscribe_events(lambda name, **d: seen.append(name))
b._emit("test_event")
assert seen == ["test_event"]
# A0 must stay SEQUENTIAL and A1 STREAMED, or the A0->A1 measurement is
# meaningless. This regressed once already: A0 was relabelled from an
# earlier "stream as hard as practical" backend and kept the streaming.
a0_src = (PROD / "ab_test/backends/legacy.py").read_text()
assert "stream=True" not in a0_src, \
    "A0 must NOT stream the LLM — it is the sequential control"
assert "_SENTENCE" not in a0_src, \
    "A0 must NOT chunk sentences for early TTS — that is A1's contribution"
_vcf = (PROD / "voice_concurrent_fullduplex.py").read_text()
_i = _vcf.index("# \u2550\u2550 section: streaming/workers.py")
_j = _vcf.find("# \u2550\u2550 section: ", _i + 1)
a1_src = _vcf[_i:_j if _j != -1 else len(_vcf)]
assert "stream=True" in a1_src, "A1 must stream the LLM"
print("A0 sequential / A1 streamed ok")

print("backends ok")

shutil.rmtree(TMP, ignore_errors=True)
print("\nall ab_test checks passed")
