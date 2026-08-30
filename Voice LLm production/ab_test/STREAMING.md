# LegacyStreamingBackend — the same stack, concurrently

Same pywhispercpp. Same llama.cpp. Same Kokoro. **No model was replaced.** The
only change is that the stages stopped waiting for each other.

```
before (A0)   record → wait → transcribe → wait → generate → wait → synthesize → wait → play

after  (A1)   MIC  ─────────────────────────────────────────────────►  never closes
                    ASR ──────────►
                             LLM ────────────────────────────────────►
                                  TTS ───►  TTS ───►  TTS ───►
                                       PLAY ─────────────────────────►
```

The sequential pipeline is preserved unmodified as `LegacySequentialBackend`
(re-exported from the untouched `backends/legacy.py`). Both run behind the same
`VoiceBackend` interface, so the A/B harness scores them against each other:

```bash
./run.sh --backend A0     # sequential — companion half-duplex pipeline
./run.sh --backend A1     # concurrent — voice_concurrent_fullduplex.py's pipeline
./run.sh --backend B      # native s2s — omni/voice_omni.py's pipeline
./run.sh --blind          # one of the three, revealed after you rate it
```

## Why threads, not processes or pure asyncio

The spec asked for the reasoning, and it comes from what each library actually
does rather than from a preference:

| Stage | Mechanism | Why |
| --- | --- | --- |
| Audio capture / playback | PortAudio native callback thread | Not negotiable. The callback must return in microseconds, so it only enqueues. |
| ASR, LLM, TTS | Python threads | pywhispercpp, llama-cpp-python and Kokoro/torch are C/C++/ATen extensions that **release the GIL** during inference. A thread blocked inside them does not stall anything else. |
| ConversationManager, event bus | asyncio | Coordination is I/O-shaped and cancellation is cleaner to express. |

**Processes were rejected.** Every audio buffer and token would need pickling
across a pipe, and each worker would load its own copy of a multi-GB model. The
GIL is not the bottleneck — all three heavy stages release it.

**The honest caveat:** the real contention is the **GPU**, not the GIL. llama.cpp
decode and Kokoro synthesis both want Metal. They overlap in wall-clock but do
not run free of each other, which caps how much the LLM/TTS overlap actually
buys on one machine.

## What genuinely overlaps

| | |
| --- | --- |
| TTS of phrase N ‖ LLM generating phrase N+1 | real win |
| Playback of phrase N ‖ synthesis of phrase N+1 | real win |
| Mic capture ‖ everything, always | real win |
| ASR ‖ user still speaking (same turn) | done — incremental, stability-gated |

That last row is the one worth defending. The installed pywhispercpp was
inspected rather than assumed:

```python
transcribe(media, n_processors, new_segment_callback, abort_callback,
           extract_probability, **params)
```

There is **no partial-transcript API**, so incremental ASR is built as a
rolling strategy instead (`core/streaming_stt.py`): the accurate model
re-decodes a trimmed buffer on a cadence, sentences commit once STABLE (a later
sentence started, or identical across passes), and only stability-committed or
end-of-turn-flushed text reaches the LLM — revisable text still never does.
Validated against the JFK recording by `jfk_regression.py`.

## Components

| File | Role |
| --- | --- |
| `streaming/events.py` | event bus, semantic events, `GenerationTracker` |
| `streaming/ring_buffer.py` | `AudioRingBuffer`, `BoundedQueue` with drop accounting |
| `streaming/chunker.py` | `PhraseChunker` — token stream → TTS-sized phrases |
| `streaming/workers.py` | VAD / ASR / LLM / TTS / Playback workers, `EchoGuard` |
| `streaming/manager.py` | `ConversationManager` — independent state flags |
| `streaming/config.py` | every tunable in one place |
| `backends/legacy_streaming.py` | `LegacySequentialBackend` + `LegacyStreamingBackend` |
| `test_streaming.py` | no mic, no models needed |

## Generation IDs

Every response gets an id. It rides on LLM chunks, TTS requests, rendered audio
and playback chunks. A barge-in calls `cancel_current()`, and every stage checks
validity at the point it produces something — so stale speech is dropped where
it is made rather than unwound through a call chain.

Note `is_valid()` returns False for a *superseded* generation too, not only an
explicitly cancelled one. Without that, audio from turn N could still reach the
speaker after turn N+1 began.

## Three-stage endpointing

One silence timeout forces a single bad choice: cut people off, or feel slow.

```
speech_started
speech_probably_ended     280ms   → speculative, turn stays open
speech_confirmed_ended    700ms   → turn finalizes
user_hesitation_detected          → speech resumed in between; turn continues
```

Scenario 4 ("Can you... uh... tell me...") is the test that matters here.

## Acoustic echo

**Done.** `SharedAudio` now runs ONE duplex `sd.Stream`: each callback plays a
frame and hands that exact frame to Speex (`pyaec`) as the far-end reference, so
cancellation is sample-aligned — the approach `voice_sequential_fullduplex.py` pioneered,
promoted into the shared stack. `EchoGuard` remains as a second line of defence
for whatever residual survives (ratio 1.5). Speex needs a few hundred ms to
converge, so the very start of a reply can still leak on loud speakers.

## Backpressure

Every queue is bounded; a full queue drops its oldest item and counts the drop.
Unbounded queues turn a slow stage into a memory leak, and a silently-dropped
frame looks exactly like a quiet room — so drops are counted and surfaced.

| Pressure | Behaviour |
| --- | --- |
| Capture faster than ASR | frame queue drops oldest, `audio_overrun` logged |
| LLM faster than TTS | TTS queue bounded at 16 phrases |
| TTS faster than playback | PlaybackWorker holds above `max_buffer_ms` |

Playback deliberately keeps only ~400 ms buffered. **Buffered audio is latency
you cannot cancel** — anything already queued must either play or be discarded
audibly, so pre-generating several seconds makes interruption feel sluggish.

## Independent state, not one enum

```python
user_speaking = True
assistant_speaking = True
llm_generating = True
tts_generating = True     # all at once, during a barge-in
```

A single `IDLE/LISTENING/THINKING/SPEAKING` variable would force the exact
moment we are trying to measure to be a lie.

## Phase status

| Phase | | |
| --- | --- | --- |
| 1 | Continuous capture | done |
| 2 | ASR through worker architecture | done |
| 3 | Streaming llama.cpp tokens | done |
| 4 | Phrase-level Kokoro pipelining | done |
| 5 | Concurrent synthesis + playback | done |
| 6 | Generation cancellation | done, unit-tested |
| 7 | Barge-in | done; **live latency not yet measured** |
| 8 | AEC | done — single duplex stream + Speex, sample-aligned |
| 9 | Incremental Whisper | done — rolling decode + sentence-stability commits + trim (`core/streaming_stt.py`), validated by `jfk_regression.py` (99.3%/0.7% clean, 98.0%/2.2% full speech) |

## Acceptance test

Scenario 2 or 6 in the harness drives it:

> "Explain Saturn." → "Saturn is the sixth planet from the Sun and—" →
> "Wait. Tell me about its rings." → audio stops, queued response discarded,
> new turn processed.

`events.jsonl` proves the microphone stayed open: `microphone_audio_received`
timestamps continue uninterrupted across `PLAYBACK_STARTED`, `USER_INTERRUPTED`
and `PLAYBACK_FLUSHED`.

**Not yet run live.** Everything above is verified by `test_streaming.py` at the
unit level — cancellation, stale-drop, ring wraparound, queue drops, chunk
boundaries. The end-to-end conversational numbers need a microphone and a person,
which is what the harness is for.
