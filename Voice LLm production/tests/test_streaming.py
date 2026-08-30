"""Checks for the concurrent pipeline. Run: python test_streaming.py

No microphone and no models needed. Covers the parts that are easy to get
subtly wrong and impossible to eyeball at runtime: chunk boundaries, generation
cancellation, ring-buffer wraparound, bounded-queue drops, and that a barge-in
actually invalidates in-flight work.
"""
import sys
import time
from pathlib import Path

import numpy as np

PROD = Path(__file__).resolve().parents[1]          # production/
sys.path.insert(0, str(PROD))
sys.path.insert(0, str(PROD / "ab_test"))

from voice_concurrent_fullduplex import (
    E, PhraseChunker, ChunkerConfig, StreamingConfig, ConversationManager,
    ASRError, AudioRingBuffer, BoundedQueue, TranscriptCommitLedger, Worker,
    ASRWorker, IncrementalTranscriber as ConcurrentIncrementalTranscriber)

# -- phrase chunker ---------------------------------------------------------
c = PhraseChunker(ChunkerConfig(min_chars=24, first_chunk_min_chars=8,
                                max_chars=80, max_wait_s=0.05))
out = []
for tok in ["The ", "temperature ", "is ", "currently ", "322 ", "degrees", "."]:
    out += c.push(tok)
assert out == ["The temperature is currently 322 degrees."], out

# The first chunk may be short — time-to-first-audio dominates there.
c.reset()
assert c.push("Sure thing.") == ["Sure thing."], "short first phrase must flush"

# A decimal must not split the sentence.
c.reset()
got = c.push("The value is 3.5 and that is the final answer here.")
assert got == ["The value is 3.5 and that is the final answer here."], got

# Runaway text with no punctuation still flushes at the cap, on a word boundary.
c.reset()
got = c.push("word " * 40)
assert got and all(len(g) <= 85 for g in got), [len(g) for g in got]
assert not got[0].endswith("wor"), "must break on whitespace, not mid-word"

# Stall flush: the LLM went quiet holding a fragment.
c.reset()
assert c.push("no punctuation yet") == []
time.sleep(0.06)
assert c.tick() == ["no punctuation yet"]
assert c.tick() == [] and c.flush() == []
print("chunker ok")

# -- generation tracking / cancellation -------------------------------------
bus = E.EventBus()
tr = E.GenerationTracker(bus)
g1 = tr.new_generation()
assert tr.is_valid(g1)
tr.cancel(g1, "test")
assert not tr.is_valid(g1), "cancelled generation must be invalid"
g2 = tr.new_generation()
assert tr.is_valid(g2) and not tr.is_valid(g1)
# A superseded-but-uncancelled generation is also invalid — otherwise stale
# audio from the previous turn could still reach the speaker.
g3 = tr.new_generation()
assert not tr.is_valid(g2), "only the newest generation is valid"
seen = []
bus.subscribe(E.GENERATION_CANCELLED, lambda ev: seen.append(ev.generation_id))
tr.cancel(g3, "again")
tr.cancel(g3, "duplicate")
assert seen == [g3], f"cancel must be idempotent, got {seen}"

# A throwing subscriber must not break publishing for anyone else.
print("  (the ZeroDivisionError traceback below is this test working as intended)")
bus.subscribe("boom", lambda ev: 1 / 0)
reached = []
bus.subscribe("boom", lambda ev: reached.append(True))
bus.publish("boom")
assert reached == [True], "one bad handler must not stop the rest"
print("generation tracking ok")

# -- ring buffer ------------------------------------------------------------
rb = AudioRingBuffer(100)
rb.write(np.arange(60, dtype=np.float32))
assert rb.available() == 60
assert np.array_equal(rb.read_last(10), np.arange(50, 60, dtype=np.float32))
rb.write(np.arange(60, 120, dtype=np.float32))       # wraps
assert rb.available() == 100
assert rb.overruns == 20, rb.overruns
assert np.array_equal(rb.read_last(5), np.arange(115, 120, dtype=np.float32)), \
    "wraparound must still return the newest samples in order"
rb.write(np.arange(500, dtype=np.float32))           # bigger than capacity
assert np.array_equal(rb.read_last(3), np.arange(497, 500, dtype=np.float32))
print("ring buffer ok")

# -- bounded queue drops instead of growing ---------------------------------
q = BoundedQueue(3, "t")
assert all(q.put(i) for i in range(3))
assert not q.put(3), "putting into a full queue must report a drop"
assert q.drops == 1 and q.depth() == 3
assert q.get() == 1, "oldest item is the one dropped"
assert q.clear() == 2 and q.depth() == 0
print("bounded queue ok")

# -- indexed transcript commits: at-most-once without erasing real repeats --
ledger = TranscriptCommitLedger()
assert ledger.accept(0, "First sentence.") == [(0, "First sentence.")]
assert ledger.accept(0, "First sentence.") == [], "redelivery must not duplicate"
assert ledger.accept(2, "Same words.") == [], "out-of-order commit must wait"
assert ledger.accept(1, "Same words.") == [
    (1, "Same words."), (2, "Same words.")
], "identical text at different indices is a genuine repetition"
assert ledger.finish(["First sentence.", "Same words.", "Same words."]) == []
try:
    ledger.accept(1, "Revised after publication.")
except ASRError as exc:
    assert "immutable transcript commit 1 changed" in str(exc)
else:
    raise AssertionError("a published transcript sentence must never change")
ledger.reset()
assert ledger.finish(["One.", "Two."]) == [(0, "One."), (1, "Two.")]
print("indexed transcript ledger ok")

# Thread subclasses must not shadow Thread._stop; clean shutdown calls it.
class _IdleWorker(Worker):
    def work(self):
        while not self._stop_event.wait(0.01):
            pass

idle = _IdleWorker(E.EventBus(), "idle")
idle.start(); idle.stop(); idle.join(timeout=1)
assert not idle.is_alive(), "worker did not join cleanly"
print("worker shutdown ok")

# Sealing a turn must detach its audio before a rapid follow-up is live-fed.
class _NoopSTT:
    def transcribe(self, audio, **kwargs):
        return []

rot = ASRWorker(E.EventBus(), StreamingConfig(), BoundedQueue(2), _NoopSTT())
assert rot.incremental_every_s == 2.0, "production cadence must retain realtime headroom"
assert rot.start_turn() == 1
rot.feed_live(np.ones(1600, dtype=np.float32))
sealed = rot.seal_turn()
assert sealed.turn_id == 1
assert rot.start_turn() == 2
rot.feed_live(np.zeros(800, dtype=np.float32))
assert sealed is not rot.engine
assert abs(sealed.buffer_seconds - 0.1) < 1e-6
assert abs(rot.engine.buffer_seconds - 0.05) < 1e-6
print("ASR turn rotation ok")

# -- manager: barge-in invalidates in-flight work ---------------------------
bus = E.EventBus()
tr = E.GenerationTracker(bus)
mgr = ConversationManager(bus, StreamingConfig(), tr)


class FakePlayback:
    flushed = False
    def flush(self):
        FakePlayback.flushed = True


class FakeASR:
    aborted = False
    def abort(self):
        FakeASR.aborted = True


mgr.playback_worker, mgr.asr_worker = FakePlayback(), FakeASR()

bus.publish(E.USER_SPEECH_STARTED)
assert mgr.snapshot()["user_speaking"] is True
bus.publish(E.USER_TURN_FINALIZED, audio=np.ones(1600, dtype=np.float32))
job = mgr.asr_jobs.get(timeout=0.1)
assert job is not None
_, gen = job
bus.publish(E.ASR_FINAL, generation_id=gen,
            text="hey jaeger explain saturn")
assert mgr.llm_jobs.get(timeout=0.1)[0] == "explain saturn"
bus.publish(E.LLM_GENERATION_STARTED, generation_id=gen)
bus.publish(E.LLM_CHUNK_READY, generation_id=gen, text="Saturn is the sixth planet")
bus.publish(E.TTS_AUDIO_READY, generation_id=gen,
            pcm=np.ones(2400, dtype=np.float32), rate=24000)
assert mgr.playback_jobs.depth() == 1

# Independent flags: several are true at once during generation.
bus.publish(E.PLAYBACK_STARTED)
snap = mgr.snapshot()
assert snap["assistant_speaking"] and snap["llm_generating"], snap

# The interruption.
bus.publish(E.USER_INTERRUPTED)
assert not tr.is_valid(gen), "barge-in must invalidate the generation"
assert FakeASR.aborted, "in-flight ASR must be aborted"
assert FakePlayback.flushed, "speaker queue must be flushed"
assert mgr.tts_jobs.depth() == 0

# Anything still arriving for the dead generation is discarded, not spoken.
before = mgr.playback_jobs.depth()
bus.publish(E.TTS_AUDIO_READY, generation_id=gen,
            pcm=np.ones(2400, dtype=np.float32), rate=24000)
bus.publish(E.LLM_CHUNK_READY, generation_id=gen, text="stale text")
assert mgr.playback_jobs.depth() == before, "stale audio must not be queued"
assert mgr.tts_jobs.depth() == 0, "stale LLM chunk must not reach TTS"
# Environmental sound is its own category: auditable in the transcript,
# never routed to the LLM.
bus_env = E.EventBus(); tr_env = E.GenerationTracker(bus_env)
mgr_env = ConversationManager(bus_env, StreamingConfig(), tr_env)
g_env = tr_env.new_generation()
bus_env.publish(E.ASR_FINAL, generation_id=g_env, text="(clapping)")
assert mgr_env.llm_jobs.depth() == 0, "environment must not reach the LLM"
assert mgr_env.transcript == [("Environment", "(clapping)")], mgr_env.transcript
bus_env.publish(E.ASR_FINAL, generation_id=g_env,
                text="hey jaeger hello there")
assert mgr_env.llm_jobs.depth() == 1, "real speech must still reach the LLM"

# Trigger text remains committed/auditable while only the stripped command is
# sent to the LLM. Goodbye bypasses the LLM, clears contextual eligibility,
# and queues a deterministic acknowledgement directly to TTS.
bus_close = E.EventBus(); tr_close = E.GenerationTracker(bus_close)
mgr_close = ConversationManager(bus_close, StreamingConfig(), tr_close)
g_close = tr_close.new_generation()
accepted = []
bus_close.subscribe(E.USER_COMMAND_ACCEPTED, lambda ev: accepted.append(ev.data))
bus_close.publish(
    E.ASR_FINAL, generation_id=g_close,
    text="Hey Jaeger, okay, thanks. Bye. Thank you.")
assert mgr_close.llm_jobs.depth() == 0
assert mgr_close.tts_jobs.get(timeout=0.1)[0] == "Goodbye."
assert mgr_close._followup_deadline == 0.0
assert mgr_close.transcript[0] == (
    "User", "Hey Jaeger, okay, thanks. Bye. Thank you.")
assert accepted and accepted[0]["wake"]
assert accepted[0]["text"].startswith("Hey Jaeger")
assert "Hey Jaeger" not in accepted[0]["command"]

# A turn that starts inside the fixed window qualifies even if finalized
# later; one that starts after it is merely overheard and cannot extend it.
bus_time = E.EventBus(); tr_time = E.GenerationTracker(bus_time)
mgr_time = ConversationManager(bus_time, StreamingConfig(), tr_time)
mgr_time._followup_deadline = 100.0
g_inside = tr_time.new_generation()
mgr_time._generation_started_at[g_inside] = 99.9
bus_time.publish(E.ASR_FINAL, generation_id=g_inside, text="inside window")
assert mgr_time.llm_jobs.get(timeout=0.1)[0] == "inside window"
mgr_time._followup_deadline = 100.0
g_late = tr_time.new_generation()
mgr_time._generation_started_at[g_late] = 100.1
bus_time.publish(E.ASR_FINAL, generation_id=g_late, text="too late")
assert mgr_time.llm_jobs.depth() == 0
assert mgr_time.transcript[-1] == ("Overheard", "too late")
print("environment category ok")
print("manager / barge-in ok")

# -- provisional transcript never reaches the LLM ---------------------------
bus2 = E.EventBus()
tr2 = E.GenerationTracker(bus2)
mgr2 = ConversationManager(bus2, StreamingConfig(), tr2)
g = tr2.new_generation()
bus2.publish(E.ASR_PROVISIONAL, generation_id=g, text="explain sat")
assert mgr2.provisional == "explain sat"
assert mgr2.llm_jobs.depth() == 0, "provisional text must never be sent to the LLM"
print("provisional isolation ok")

# -- both legacy backends satisfy the interface -----------------------------
from backends.base import VoiceBackend
from backends.legacy_streaming import LegacySequentialBackend, LegacyStreamingBackend

for cls in (LegacySequentialBackend, LegacyStreamingBackend):
    assert issubclass(cls, VoiceBackend)
    assert not getattr(cls, "__abstractmethods__", None), cls.__name__
assert LegacySequentialBackend.label == "A0"
assert LegacyStreamingBackend.label == "A1"
print("backends ok")

# -- the standalone concurrent app wires the same pipeline -----------------
import importlib.util
spec = importlib.util.spec_from_file_location("voice_concurrent_fullduplex", PROD / "voice_concurrent_fullduplex.py")
vs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vs)
assert hasattr(vs, "main") and hasattr(vs, "UI_PHASE")
# Every phase the UI can show must correspond to a real event name.
for name in vs.UI_PHASE:
    assert isinstance(name, str) and name.isupper(), name
    assert hasattr(E, name), f"UI_PHASE references unknown event {name}"
assert vs.LLM_MODEL_PATH.name.endswith(".gguf")
print("voice_concurrent_fullduplex ok")

# -- AEC contract ----------------------------------------------------------
# The assistant hearing itself is a real failure mode. It is only preventable
# when capture and playback share ONE stream, so the audio being emitted is a
# sample-aligned reference for cancellation.
# The apps are standalone: the audio stack lives as a vendored section inside
# the concurrent app. Guard THAT text — the code that actually runs.
def _vendored_section(path, name):
    src = path.read_text()
    i = src.index(f"# \u2550\u2550 section: {name}")
    j = src.find("# \u2550\u2550 section: ", i + 1)
    return src[i:j if j != -1 else len(src)]

audio_src = _vendored_section(PROD / "voice_concurrent_fullduplex.py", "audio_io.py")
assert "sd.Stream(" in audio_src, "capture+playback must share one duplex stream"
assert "sd.InputStream(" not in audio_src and "sd.OutputStream(" not in audio_src, \
    "split streams cannot be echo-cancelled — the reference is not aligned"
assert "cancel_echo" in audio_src, "Speex AEC must run on the mic signal"
from voice_concurrent_fullduplex import AEC_FRAME_SAMPLES, AEC_FRAMES_PER_VAD, FRAME_SAMPLES
assert AEC_FRAME_SAMPLES * AEC_FRAMES_PER_VAD == FRAME_SAMPLES, \
    "AEC frames must tile exactly into one VAD frame"
print("AEC contract ok")

# -- preview must never reach the LLM --------------------------------------
from voice_companion_sequential_halfduplex import PreviewTranscriber
import numpy as _np, time as _t

class _Seg:
    # Real whisper segments carry centisecond timestamps; the engine's trim
    # reads t1, so the fake must provide them too.
    def __init__(self, t, t0=0, t1=100):
        self.text, self.t0, self.t1 = t, t0, t1
class _FakeSTT:
    out = ["one two", "one two three.", "one two three. four", "one two three. four five."]
    def __init__(self): self.i = 0
    def transcribe(self, a, language="en", abort_callback=None):
        t = self.out[min(self.i, len(self.out)-1)]; self.i += 1
        return [_Seg(t, 0, 50)]

seen = []
pv = PreviewTranscriber(_FakeSTT(), on_update=lambda c, p: seen.append((list(c), p)),
                        every_s=0.03, min_seconds=0.05)
pv.start()
# 0.4s per feed: clears the engine's 0.3s undecoded gate on every pass, so the
# script's four decodes all happen within the window.
for _ in range(8):
    pv.feed(_np.zeros(6400, dtype=_np.float32)); _t.sleep(0.06)
pv.stop(); pv.join(timeout=1)
assert seen, "preview produced nothing"
assert any(c for c, _ in seen), "preview never committed a settled sentence"
# reset() must clear state so the next turn does not inherit the last one
pv.reset()
assert pv.committer.committed == [] and pv.decodes == 0

# Endpoint finalization reuses the rolling engine and atomically clears it.
pv_final = PreviewTranscriber(_FakeSTT(), on_update=lambda c, p: None,
                              every_s=10, min_seconds=0.05)
pv_final.feed(_np.zeros(6400, dtype=_np.float32))
final_preview = pv_final.finalize()
assert final_preview, "finalize must preserve the live-decoded turn"
assert pv_final.engine.turn_text() == "" and pv_final.engine.buffer_seconds == 0

# A broken preview model must not raise into the app.
class _Boom:
    def transcribe(self, a, language="en", abort_callback=None):
        raise RuntimeError("boom")
pv2 = PreviewTranscriber(_Boom(), on_update=lambda c, p: None,
                         every_s=0.03, min_seconds=0.05)
pv2.start(); pv2.feed(_np.zeros(1600, dtype=_np.float32)); _t.sleep(0.1)
pv2.stop(); pv2.join(timeout=1)
assert not pv2.is_alive()       # survived and shut down; no exception escaped

# Audio that passed the level gate but yielded no words must be observable.
from voice_companion_sequential_halfduplex import VadWorker as _SequentialVAD
empty_events = []
empty_vad = _SequentialVAD(None, _Boom(), __import__("queue").Queue(),
                           __import__("threading").Event())
empty_vad.noise_threshold = 0.0
empty_vad.on_untranscribed = lambda seconds, reason: empty_events.append(
    (seconds, reason))
empty_vad._finalize([_np.full((1600, 1), 0.1, dtype=_np.float32)])
assert empty_events and empty_events[0][0] > 0, "empty STT audio vanished silently"
print("empty STT accounting ok")

# Assistant/chat keep the fast-model preview; voice_concurrent_fullduplex previews from the
# incremental ACCURATE transcriber via ASR_PROVISIONAL events.
for app in ("voice_companion_sequential_halfduplex.py",
            "voice_sequential_fullduplex.py"):
    src = (PROD / app).read_text()
    assert "PreviewTranscriber" in src, f"{app} has no live preview"
    assert "live_updater(ui)" in src, \
        f"{app} must graduate settled sentences via live_updater — a single " \
        f"growing provisional blob hides sentence commits"
    assert "sentence_end_blocks" in src, \
        f"{app} must distinguish a settled-sentence pause from the full " \
        f"mid-sentence hangover"
    assert "single_segment=False" in src, \
        f"{app} must preserve Whisper segment timestamps for incremental trim"
    assert "preview.finalize()" in src, \
        f"{app} must reuse the live decode instead of re-decoding fast STT"
full_src = (PROD / "voice_sequential_fullduplex.py").read_text()
assert "transcribe_accurate" not in full_src, \
    "full-duplex must consume its endpoint-finalized Turbo transcript once"
assert "followup_deadline = max" not in full_src, \
    "detected room speech must never renew the contextual deadline"
for full_app in ("voice_sequential_fullduplex.py",
                 "voice_sequential_fullduplex_variant.py",
                 "voice_concurrent_fullduplex.py"):
    full_app_src = (PROD / full_app).read_text()
    assert "import webrtcvad" not in full_app_src, full_app
    assert "SileroVad()" in full_app_src, \
        f"{full_app} defines/imports Silero but never instantiates it"
    assert "context_log_fields(" in full_app_src, \
        f"{full_app} does not call structured committed-trigger logging"
    if "sequential" in full_app:
        main_src = full_app_src[full_app_src.rindex("def main()") :]
        assert "closing = closes_conversation(command)" in main_src, \
            f"{full_app} closure helper is not called by main"
        assert "transcribe_accurate" not in main_src, \
            f"{full_app} re-decodes committed endpoint audio"
        assert "followup_deadline = max" not in main_src, \
            f"{full_app} lets speech renew the contextual deadline"
    else:
        manager_src = full_app_src[
            full_app_src.index("class ConversationManager"):
            full_app_src.index("# ══ section: streaming/workers.py")]
        assert "if closes_conversation(command):" in manager_src, \
            "concurrent closure helper is not called by the ASR route"
        assert "turn_started_in_followup(" in manager_src, \
            "concurrent follow-up route ignores the acoustic start time"

# Every app must prove the same contextual values, not merely call a helper
# named followup_window. The stale full-duplex formula once produced
# 18/30/24/36 while the report incorrectly claimed 15/27/36/45.
window_cases = ((1, False, 15.0), (1, True, 27.0),
                (4, False, 36.0), (4, True, 45.0))
for module_name in (
    "voice_companion_sequential_halfduplex",
    "voice_sequential_fullduplex",
    "voice_sequential_fullduplex_variant",
    "voice_concurrent_fullduplex",
):
    policy_module = __import__(module_name)
    for turns, asked, expected in window_cases:
        assert policy_module.followup_window(turns, asked) == expected, \
            (module_name, turns, asked,
             policy_module.followup_window(turns, asked), expected)
vs = (PROD / "voice_concurrent_fullduplex.py").read_text()
assert "live_feed = workers[1].feed_live" in vs.replace("workers[0].", ""), \
    "voice_concurrent_fullduplex must live-feed the ASR worker"
assert "ASR_PROVISIONAL" in vs, "voice_concurrent_fullduplex must display provisional ASR text"
assert "PreviewTranscriber" not in vs, \
    "voice_concurrent_fullduplex should not load a second preview model — the accurate " \
    "incremental transcriber provides the preview"

# -- the incremental engine itself (fake model with timestamps) -------------
from voice_companion_sequential_halfduplex import IncrementalTranscriber
import numpy as _np2


class _TSeg:
    def __init__(self, text, t0, t1):
        self.text, self.t0, self.t1 = text, t0, t1


class _ScriptSTT:
    """Rolling decodes with timestamps, like whisper over a growing buffer."""
    def __init__(self):
        self.calls = 0
    def transcribe(self, audio, language="en", abort_callback=None):
        self.calls += 1
        if self.calls == 1:
            return [_TSeg(" The sky is blue.", 0, 200)]
        if self.calls == 2:
            return [_TSeg(" The sky is blue.", 0, 200), _TSeg(" And the", 200, 300)]
        # after the trim the buffer starts at the old 2s mark
        return [_TSeg(" And the grass is green.", 0, 250)]


eng = IncrementalTranscriber(_ScriptSTT(), min_seconds=0.5)
eng.feed(_np2.zeros(16000 * 5, dtype=_np2.float32))
assert eng.decode_pass() == []                       # single unstable sentence
newly = eng.decode_pass()                            # later sentence started
assert newly == ["The sky is blue."], newly
# Trim cut at the committed segment's t1 (2.0s), edge guard permitting: 5s - 2s.
assert eng.buffer_seconds < 3.5, \
    f"committed audio must be trimmed out, buffer={eng.buffer_seconds:.1f}s"
eng.feed(_np2.zeros(16000, dtype=_np2.float32))
eng.decode_pass()
got = eng.flush()
assert "And the grass is green." in got, got
assert eng.turn_text() == "The sky is blue. And the grass is green."
eng.reset()
assert eng.turn_text() == "" and eng.buffer_seconds == 0.0

# A probable-end snapshot can become authoritative after VAD confirms that
# every later packet was silence. Reusing it must not invoke the model again.
class _NoDecodeSTT:
    def transcribe(self, *_a, **_k):
        raise AssertionError("cached finalization must not re-decode silence")

for _engine_type in (IncrementalTranscriber, ConcurrentIncrementalTranscriber):
    cached = _engine_type(_NoDecodeSTT(), min_seconds=0.5)
    cached._last_raw = "What is two plus two?"
    cached.committer.update(cached._last_raw, allow_tail_commit=False)
    cached.pending = cached._last_raw
    assert cached.finalize_cached() == ["What is two plus two?"]
    assert cached.turn_text() == "What is two plus two?"
    assert cached.pending == ""
print("speculative endpoint finalization ok")

# A commit with no safe timestamp cut must keep the committed prefix in later
# decode text.  Stripping it while the committer still counted it shifted every
# following sentence index and dropped the end of a real LibriSpeech clip.
class _ZeroCutSTT:
    def __init__(self): self.calls = 0
    def transcribe(self, a, language="en", abort_callback=None):
        self.calls += 1
        n_cs = int(len(a) / 16000 * 100)
        if self.calls == 1:
            text = '"How do you know?" asked their father.'
        elif self.calls == 2:
            text = ('"How do you know?" asked their father. '
                    'I am older and wiser than you are.')
        else:
            # Real large-v3-turbo endpoint: every word is present but all
            # punctuation disappears, collapsing three sentence indexes to one.
            text = ('how do you know asked their father '
                    'i am older and wiser than you are')
        # One segment contains both the committed question and its unstable
        # tail, so word-count-safe trimming correctly has no cut point.
        return [_TSeg(text, 0, n_cs)]

zero_cut = IncrementalTranscriber(_ZeroCutSTT(), min_seconds=0.5)
zero_cut.feed(_np2.zeros(16000 * 2, dtype=_np2.float32))
assert zero_cut.decode_pass() == ['"How do you know?"']
assert zero_cut.buffer_seconds == 2.0, "fixture must exercise cut=0"
zero_cut.feed(_np2.zeros(16000 * 2, dtype=_np2.float32))
zero_cut.decode_pass()
zero_cut.flush()
assert zero_cut.turn_text() == (
    '"How do you know?" asked their father. '
    'i am older and wiser than you are'
), zero_cut.turn_text()
print("zero-cut sentence indexing ok")
# Edge guard: a sentence whose audio ends at the window edge must not commit
# by stability — whisper hallucinates completions there. Superseded commits
# and end-of-turn flushes are unaffected.
from voice_companion_sequential_halfduplex import SentenceCommitter as _SC
sc = _SC(stable_passes=2)
sc.update("the tail sentence.", allow_tail_commit=False)
sc.update("the tail sentence.", allow_tail_commit=False)
assert sc.committed == [], "edge-hot tail must not stability-commit"
out = sc.update("the tail sentence. and more", allow_tail_commit=False)
assert out == ["the tail sentence."], "superseded commit must still fire"
# Soft-cap drain: when nothing stabilises and the buffer keeps growing, the
# oldest pending sentence is force-committed one per pass — never a cap dump.
sc2 = _SC(stable_passes=2)
# A true stall: the one pending sentence never stabilises (churn), nothing
# supersedes it. force_oldest commits the latest snapshot of it.
sc2.update("we shall continue the path", allow_tail_commit=False)
sc2.update("we shall continue on the path", allow_tail_commit=False)
forced = sc2.force_oldest()
assert forced == ["we shall continue on the path"], forced
assert sc2.force_oldest() == [], "nothing left to force"

class _StallSTT:
    """Transcript that never stabilises — applause-style churn. The drain's
    mini file-decode must commit what it read and cut the audio it read."""
    def __init__(self): self.i = 0
    def transcribe(self, a, language="en", abort_callback=None):
        self.i += 1
        n_cs = int(len(a) / 16000 * 100)          # audio length in centiseconds
        return [_TSeg(f" We shall continue{' on' * (self.i % 2)} the path,", 0,
                      min(150, max(50, n_cs - 120))),
                _TSeg(f" noise {self.i} noise", 150, n_cs)]

stall = IncrementalTranscriber(_StallSTT(), min_seconds=0.5,
                               soft_cap_seconds=3.0, max_seconds=40.0)
stall.feed(_np2.zeros(16000 * 6, dtype=_np2.float32))
got = stall.decode_pass()
assert got and "We shall continue" in got[0], got
assert stall.buffer_seconds < 6.0, "drain must cut the audio it decoded"
assert stall.turn_text(), "drained text must be kept, never dumped"
# The drain must never re-commit words still on the ledger.
class _RepeatSTT:
    def transcribe(self, a, language="en", abort_callback=None):
        n_cs = int(len(a) / 16000 * 100)
        return [_TSeg(" the eyes of the world now look into space.", 0,
                      min(200, max(50, n_cs - 120)))]

rep = IncrementalTranscriber(_RepeatSTT(), min_seconds=0.5,
                             soft_cap_seconds=3.0)
rep.all_committed = ["and the eyes of the world now look into space."]
rep.untrimmed = "the eyes of the world now look into space.".split()
rep.feed(_np2.zeros(16000 * 6, dtype=_np2.float32))
rep.decode_pass()
joined = rep.turn_text()
assert joined.lower().count("eyes of the world") == 1, \
    f"drain re-committed ledger words: {joined!r}"
# One segment spanning the whole drain window (dense no-pause speech): there
# is no segment boundary before the guard, and v1 returned [] forever — commits
# froze until the 40s cap fired with sentences still pending (seen live on
# podcast audio). The drain must cut at the guard and keep the text.
class _OneSegSTT:
    def transcribe(self, a, language="en", abort_callback=None):
        n_cs = int(len(a) / 16000 * 100)
        return [_TSeg(" one endless run on sentence that never pauses at all", 0, n_cs)]

mono = IncrementalTranscriber(_OneSegSTT(), min_seconds=0.5,
                              soft_cap_seconds=3.0)
mono.feed(_np2.zeros(16000 * 6, dtype=_np2.float32))
got = mono.decode_pass()
assert got and "endless run on sentence" in got[0], got
assert mono.buffer_seconds < 5.0, "guard-cut drain must still cut audio"
assert mono.untrimmed, "edge words must go on the ledger, their audio remains"
print("drain single-segment fallback ok")

# flush() on a buffer far past the soft cap must decode ALL of it, not just
# the front drain span — audio behind the span was silently dropped before.
class _CountSTT:
    def __init__(self): self.calls = 0
    def transcribe(self, a, language="en", abort_callback=None):
        self.calls += 1
        n_cs = int(len(a) / 16000 * 100)
        return [_TSeg(f" span number {self.calls} text.", 0, n_cs)]

deep = IncrementalTranscriber(_CountSTT(), min_seconds=0.5,
                              soft_cap_seconds=3.0)
deep.feed(_np2.zeros(16000 * 8, dtype=_np2.float32))
deep.flush()
assert deep.buffer_seconds <= 3.0,     f"flush left {deep.buffer_seconds:.1f}s undecoded — heard audio dropped"
print("deep-buffer flush ok")

print("drain de-overlap ok")

# Ledger strip: re-heard committed words drop; one changed token tolerated...
r1 = IncrementalTranscriber(_RepeatSTT(), min_seconds=0.5)
r1.untrimmed = "and we stand in need of all three.".split()
out, n, ok = r1._strip_untrimmed("and we stood in need of all three. For we meet today")
assert ok and out == "For we meet today", (out, n, ok)
# ...it stays armed across passes until the audio is trimmed...
out2, _, _ = r1._strip_untrimmed("and we stand in need of all three. For we meet in an hour")
assert out2 == "For we meet in an hour", out2
# ...and a genuine repeat is exact bookkeeping: its first copy was already
# trimmed, so the ledger is empty and nothing is stripped.
r2 = IncrementalTranscriber(_RepeatSTT(), min_seconds=0.5)
assert r2._strip_untrimmed("we choose to go to the moon in this decade")[0] == \
    "we choose to go to the moon in this decade"
# An unalignable decode must refuse to commit rather than duplicate.
r3 = IncrementalTranscriber(_RepeatSTT(), min_seconds=0.5)
r3.untrimmed = "completely different words here entirely.".split()
_, _, ok3 = r3._strip_untrimmed("nothing in common with the ledger at all")
assert not ok3, "misaligned decode must be flagged"
# After ANY drain cut the ledger must be empty — its audio was at the buffer
# front and is gone. A populated ledger with no audio froze all later commits.
r4 = IncrementalTranscriber(_RepeatSTT(), min_seconds=0.5, soft_cap_seconds=4.0)
r4.untrimmed = "words that will never align with anything.".split()
r4.feed(_np2.zeros(16000 * 6, dtype=_np2.float32))
r4.decode_pass()
assert r4.untrimmed == [], \
    f"drain left stale ledger words with no audio: {r4.untrimmed}"
# live_updater: each settled sentence becomes its own transcript line the
# moment it lands; the provisional holds only the churning tail. One growing
# blob made sentence commits invisible ("it waits for whole paragraphs").
from voice_companion_sequential_halfduplex import live_updater

class _UIRec:
    def __init__(self): self.lines = []; self.prov = None; self.stable = None
    def said(self, who, text, **k): self.lines.append((who, text))
    def provisional(self, text): self.prov = text
    def live_transcript(self, committed, pending):
        self.stable, self.prov = list(committed), pending

uirec = _UIRec()
upd = live_updater(uirec)
upd(["First sentence."], "and the tail")
upd(["First sentence.", "Second one."], "new tail")
assert uirec.lines == [], "fast preview must not enter the final transcript"
assert uirec.stable == ["First sentence.", "Second one."]
assert uirec.prov == "new tail", uirec.prov
upd([], "")          # committer reset (new turn) must not crash or re-emit
upd(["Third."], "")
assert uirec.lines == [] and uirec.stable == ["Third."]
print("live updater ok")
print("ledger settles ok")
print("ledger strip ok")

print("soft-cap drain ok")
print("edge guard ok")
print("incremental engine ok")
print("preview ok")

print("\nall streaming checks passed")
