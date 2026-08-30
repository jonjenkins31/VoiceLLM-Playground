"""Event log and derived latency metrics.

Everything is stamped with time.perf_counter() — monotonic, not wall clock, so
NTP adjustments can never produce a negative latency. Wall clock is recorded once
per session so events can still be located in time.

The derived metrics deliberately separate two numbers the UI shows side by side:

  response_latency    end-of-turn detected  -> first audible assistant speech
  perceived_latency   last meaningful user audio -> first audible speech

The gap between them is the endpoint detector's own cost. For the cascade that is
SILENCE_HANGOVER_MS (700ms of pure waiting); a native duplex model should show a
much smaller gap. Reporting only the first number would hide the thing most worth
measuring.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

# Event names. Not every one applies to both backends; absent stages are simply
# missing from the log rather than faked.
MIC_AUDIO_RECEIVED = "microphone_audio_received"
SPEECH_START = "speech_start"
SPEECH_END = "speech_end"
LAST_MEANINGFUL_AUDIO = "last_meaningful_user_audio"
ASR_PARTIAL = "asr_partial_available"
ASR_FINAL = "asr_final_available"
LLM_FIRST_TOKEN = "llm_first_token"
LLM_LAST_TOKEN = "llm_last_token"
TTS_REQUEST_STARTED = "tts_request_started"
TTS_FIRST_CHUNK = "tts_first_chunk"
TTS_COMPLETE = "tts_complete"
MODEL_AUDIO_FIRST_CHUNK = "model_audio_first_chunk"
PLAYBACK_STARTED = "speaker_playback_started"
PLAYBACK_STOPPED = "speaker_playback_stopped"
BARGE_IN = "user_barge_in"
# --- interruption attribution (spec section 5) -----------------------------
# The application can always stop playback. That is NOT evidence the model
# noticed. These are recorded separately so a report can never claim model-level
# barge-in on the strength of an application-level flush.
MODEL_CONTINUED_RECEIVING_AUDIO = "model_continued_receiving_audio"
MODEL_DETECTED_INTERRUPTION = "model_detected_interruption"
MODEL_CHANGED_SEMANTIC_RESPONSE = "model_changed_semantic_response"
GENERATED_AUDIO_CANCELLED = "generated_audio_cancelled"
SPEAKER_PLAYBACK_CANCELLED = "speaker_playback_cancelled"
CANCEL_REQUESTED = "assistant_cancel_requested"
ASSISTANT_AUDIO_STOPPED = "assistant_audio_stopped"
NEXT_RESPONSE_AUDIO_STARTED = "next_response_audio_started"
FAILURE = "failure"

FAILURE_KINDS = (
    "asr_error", "model_error", "audio_underrun", "audio_overrun",
    "tts_failure", "model_crash", "missed_interruption", "false_interruption",
)


@dataclass
class Event:
    t: float                 # perf_counter seconds since session start
    timestamp_ns: int        # perf_counter_ns, monotonic, for exact ordering
    name: str
    turn: int
    generation_id: int | None = None
    data: dict = field(default_factory=dict)


class EventLog:
    """Thread-safe append-only event log. Every task writes here."""

    def __init__(self, session_dir: Path, backend_label: str) -> None:
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.backend_label = backend_label
        self._lock = threading.Lock()
        self._events: list[Event] = []
        self._t0 = time.perf_counter()
        self.wall_start = time.time()
        self.turn = 0
        self._fh = open(self.session_dir / "events.jsonl", "a", buffering=1)

    def now(self) -> float:
        return time.perf_counter() - self._t0

    def mark(self, name: str, generation_id: int | None = None, **data) -> float:
        t = self.now()
        ev = Event(t=t, timestamp_ns=time.perf_counter_ns(), name=name,
                   turn=self.turn, generation_id=generation_id, data=data)
        with self._lock:
            self._events.append(ev)
            self._fh.write(json.dumps(asdict(ev)) + "\n")
        return t

    def fail(self, kind: str, detail: str = "") -> None:
        assert kind in FAILURE_KINDS, f"unknown failure kind: {kind}"
        self.mark(FAILURE, kind=kind, detail=detail)

    def next_turn(self) -> int:
        with self._lock:
            self.turn += 1
        return self.turn

    def events(self) -> list[Event]:
        with self._lock:
            return list(self._events)

    def first(self, name: str, turn: int | None = None) -> float | None:
        for e in self.events():
            if e.name == name and (turn is None or e.turn == turn):
                return e.t
        return None

    def close(self) -> None:
        with self._lock:
            self._fh.close()


def _delta(a: float | None, b: float | None) -> float | None:
    """Milliseconds from a to b, or None if either endpoint is missing."""
    if a is None or b is None:
        return None
    return round((b - a) * 1000, 1)


def compute(log: EventLog) -> dict:
    """Derive the primary metrics, per turn and aggregated."""
    events = log.events()
    turns = sorted({e.turn for e in events if e.turn > 0})
    per_turn = []

    for t in turns:
        speech_end = log.first(SPEECH_END, t)
        last_meaningful = log.first(LAST_MEANINGFUL_AUDIO, t) or speech_end
        first_audio = log.first(PLAYBACK_STARTED, t)
        row = {
            "turn": t,
            "response_latency_ms": _delta(speech_end, first_audio),
            "perceived_latency_ms": _delta(last_meaningful, first_audio),
            "endpoint_cost_ms": _delta(last_meaningful, speech_end),
            "first_semantic_ms": _delta(
                speech_end, log.first(LLM_FIRST_TOKEN, t) or log.first(ASR_FINAL, t)),
            "first_audio_generated_ms": _delta(
                speech_end,
                log.first(TTS_FIRST_CHUNK, t) or log.first(MODEL_AUDIO_FIRST_CHUNK, t)),
        }
        barge = log.first(BARGE_IN, t)
        if barge is not None:
            row["interruption_latency_ms"] = _delta(
                barge, log.first(ASSISTANT_AUDIO_STOPPED, t))
            row["recovery_latency_ms"] = _delta(
                barge, log.first(NEXT_RESPONSE_AUDIO_STARTED, t))
        per_turn.append(row)

    # Conversation gap: assistant stops, user starts. Measured across turns.
    gaps = []
    stops = [e.t for e in events if e.name == PLAYBACK_STOPPED]
    starts = [e.t for e in events if e.name == SPEECH_START]
    for s in stops:
        nxt = [x for x in starts if x > s]
        if nxt:
            gaps.append(round((nxt[0] - s) * 1000, 1))

    failures: dict[str, int] = {k: 0 for k in FAILURE_KINDS}
    for e in events:
        if e.name == FAILURE:
            failures[e.data.get("kind", "model_error")] += 1

    # Conversational dead air: neither party audible between turns.
    dead_air = []
    for i, s_stop in enumerate([e.t for e in events if e.name == PLAYBACK_STOPPED]):
        nxt = [x for x in [e.t for e in events if e.name == SPEECH_START] if x > s_stop]
        if nxt:
            dead_air.append(round((nxt[0] - s_stop) * 1000, 1))

    # Was any interruption handled by the model, or only by us stopping the
    # speaker? Reported as counts so the two can never be conflated.
    attribution = {
        "app_playback_cancellations": sum(
            1 for e in events if e.name in (SPEAKER_PLAYBACK_CANCELLED,
                                            ASSISTANT_AUDIO_STOPPED)),
        "model_detected_interruptions": sum(
            1 for e in events if e.name == MODEL_DETECTED_INTERRUPTION),
        "model_semantic_changes": sum(
            1 for e in events if e.name == MODEL_CHANGED_SEMANTIC_RESPONSE),
        "model_kept_receiving_audio": sum(
            1 for e in events if e.name == MODEL_CONTINUED_RECEIVING_AUDIO),
    }
    attribution["model_level_barge_in_demonstrated"] = (
        attribution["model_detected_interruptions"] > 0)

    return {
        "backend": log.backend_label,
        "dead_air_ms": dead_air,
        "interruption_attribution": attribution,
        "turns": per_turn,
        "summary": {
            "median_response_latency_ms": _median(
                [r["response_latency_ms"] for r in per_turn]),
            "median_perceived_latency_ms": _median(
                [r["perceived_latency_ms"] for r in per_turn]),
            "median_endpoint_cost_ms": _median(
                [r["endpoint_cost_ms"] for r in per_turn]),
            "median_interruption_latency_ms": _median(
                [r.get("interruption_latency_ms") for r in per_turn]),
            "median_recovery_latency_ms": _median(
                [r.get("recovery_latency_ms") for r in per_turn]),
            "median_conversation_gap_ms": _median(gaps),
            "median_dead_air_ms": _median(dead_air),
            "n_turns": len(per_turn),
            "n_interruptions": sum(1 for r in per_turn if "interruption_latency_ms" in r),
        },
        "failures": {k: v for k, v in failures.items() if v},
        "failure_total": sum(failures.values()),
    }


def _median(xs) -> float | None:
    vals = sorted(x for x in xs if x is not None)
    if not vals:
        return None
    n = len(vals)
    return vals[n // 2] if n % 2 else round((vals[n // 2 - 1] + vals[n // 2]) / 2, 1)
