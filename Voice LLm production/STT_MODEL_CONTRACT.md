# STT model contract

## Decision

Final transcript accuracy is the invariant. A live display is useful feedback,
but it is never allowed to lower the quality of the text sent to the LLM.

Whisper is an utterance/batch transcription model. It accepts a fixed audio
buffer; it cannot extend that inference with microphone samples recorded after
the call began. Re-running it over newer snapshots can create a convincing live
preview, but the words and segment boundaries may change on every pass. That is
normal provisional behavior, not a dependable commit signal.

The production contract therefore follows the model we actually have instead
of pretending Whisper is a native streaming recognizer.

## Current production contract

```text
microphone -> preserve complete raw turn audio -> endpoint
       |                                      |
       +-> optional Whisper snapshots         +-> full-turn Whisper decode
           PROVISIONAL UI ONLY                    AUTHORITATIVE TEXT
                                                        |
                                           wake / log / Gemma / history
```

These rules are mandatory:

1. Raw audio for the whole turn remains intact until final transcription.
2. Preview hypotheses may be replaced completely at any time.
3. Preview text cannot enter committed history, logs, wake decisions, or Gemma.
4. Endpointing preempts speculative inference; preview cannot hold up final STT.
5. The endpointed complete-turn decode is the sole textual authority.
6. Disabling or crashing preview must leave the final transcript unchanged.
7. One model allocation may serve both paths, but final inference has priority.

## Current applications

| Application | Purpose | Authority |
|---|---|---|
| `voice_halfduplex.py` | H0 turn-based half duplex (plain) | Complete-turn `large-v3-turbo` |
| `voice_halfduplex_structured.py` | H0S turn-based half duplex (structured) | Complete-turn `large-v3-turbo`, structured context layer |
| `voice_live_preview_halfduplex.py` | H1 preview-streaming half duplex | Same complete-turn `medium.en`; snapshots are display-only |
| `voice_chunked_preview_halfduplex.py` | H1B chunked-preview half duplex | Same complete-turn `medium.en`; chunks are display-only |
| `voice_preview_stream_halfduplex.py` | H2 preview-stream/incremental-ASR half duplex (experimental) | Rolling assembly; not the production accuracy reference |

The two Home-command applications share the named C920 microphone, calibrated
RMS gate, 510 ms silence endpoint, one medium.en model, Gemma, and Kokoro. Their
only A/B variable is live preview. This makes any final-text or latency change
observable rather than hidden among unrelated pipeline differences.

## What the future custom streaming system should do

A future recognizer may commit during speech only if streaming is part of its
model and decoding contract rather than inferred from changing batch outputs.
It should provide:

- a persistent online encoder state that consumes each audio frame once;
- provisional tokens with explicit revision boundaries;
- monotonic committed token IDs that can never be overwritten;
- acoustic timestamps and confidence/stability evidence for each commitment;
- an explicit endpoint/finalize operation that emits the remaining tail;
- cancellation and turn IDs so late output cannot enter a newer turn;
- optional speaker embeddings as a separate, testable signal;
- deterministic delivery semantics so repeated phrases remain repeated rather
  than being removed as accidental duplicates.

The downstream interface should distinguish events rather than passing an
undifferentiated text string:

```text
ASR_PREVIEW(turn_id, revision, replace_from, text)
ASR_COMMIT(turn_id, token_ids, text, timestamps)
ASR_FINAL(turn_id)
```

Only `ASR_COMMIT` and the final tail may feed conversation state. The UI may
render both preview and committed events.

## Replacement acceptance gates

A custom/native streaming recognizer does not replace the current complete-turn
path until recorded-speech evaluation demonstrates all of the following:

- final word accuracy meets or exceeds the Home-command medium.en baseline;
- no committed word is overwritten, dropped, or duplicated;
- disabling preview produces the same final transcript;
- stale output after cancellation is zero;
- preview work adds no meaningful endpoint-to-final blocking;
- long speech, pauses, repeated phrases, noise, and rapid consecutive turns all
  pass regression recordings;
- live microphone trials confirm the measurements outside synthetic tests.

Until then, the correct compromise is provisional streaming for human feedback
plus authoritative full-turn transcription for machine action.
