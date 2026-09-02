# GemmaOmni to MiniCPM-o parity roadmap

Status: planning baseline, 2026-08-30

## Goal

Make GemmaOmni on this M1 Max functionally equivalent to MiniCPM-o 4.5 for
text, audio, and visual understanding, native speech generation, and both
half-duplex and full-duplex conversations.

Functional equivalence does not mean copying MiniCPM's Qwen architecture.
Gemma remains the language backbone. Equivalence means that a user can give
GemmaOmni the same combinations of text, live audio, images, and camera frames
and receive responses of comparable quality, speed, and conversational
behavior.

The final system must support both interaction modes. Full duplex does not
replace half duplex.

## Terminology

### Half duplex

Only one participant speaks at a time:

```text
LISTEN -> detect turn end -> THINK -> SPEAK -> LISTEN
```

The system captures the user's complete turn, generates a response, plays the
response, and then returns to listening. This is simpler, more predictable,
uses fewer resources, and avoids most echo problems.

Turn-taking is required in half duplex. The system must reliably decide when
the user has finished before it starts responding.

### Interruptible half duplex

The system normally behaves as half duplex but monitors for an interruption
while the assistant speaks:

```text
SPEAK -> detect human interruption -> stop output -> LISTEN
```

It does not need to semantically understand two simultaneous audio streams.
It only needs to recognize a valid interruption, cancel generation and
playback, and switch back to listening quickly. This is the transition between
strict half duplex and full duplex.

### Full duplex

The system continues listening and understanding while it is speaking:

```text
LISTEN + SEE + THINK + SPEAK concurrently
```

This requires acoustic echo cancellation, self-speech awareness, overlap
detection, continuous LISTEN/SPEAK decisions, generation cancellation, and
careful conversation-cache management.

Barge-in is primarily a full-duplex feature, although interruptible half
duplex can provide useful barge-in behavior without complete simultaneous
understanding. Turn-taking exists in both half-duplex and full-duplex modes;
the difference is whether listening and speaking may occur simultaneously.

## Product-level target

```text
typed text -------------------------------+
                                             |
16 kHz microphone -> semantic audio path ----+--> Gemma E4B shared context
                       |                     |         |
                       +-> perception heads  |         +-> streamed text
                                             |         |
camera/images -> Gemma vision path ----------+         +-> Gemma hidden states
                                                               |
                                                     speech-condition adapter
                                                               |
                                                           Talker/decoder
                                                               |
                                                       Token2Wav -> speakers
```

Text, audio, and visual embeddings must enter one Gemma conversation context.
The speech-output path must consume Gemma hidden states directly. Decoded text
may be displayed or logged, but the production native voice must not wait for
or consume a completed text string.

The perception heads run alongside semantic audio understanding. They provide
speaker-change, overlap, turn-end, and self-speech signals to the duplex
controller; they are not a replacement for Gemma's semantic audio input.

## Current position

### Text

Native Gemma text understanding and generation are available. The streaming
session can insert text embeddings into the same KV cache used by other
modalities, but typed per-turn text and arbitrary interleaving are not yet
finished as a production application interface.

Status: strong foundation, incomplete product integration.

### Audio input

Two audio paths currently exist and need to be reconciled:

1. The full Gemma E4B MLX export contains Gemma's built-in audio tower.
2. The owned audio node uses a frozen stock Whisper-medium encoder and a
   trained, Qwen-free adapter that produces Gemma-width embeddings.

The owned node currently reports:

- 3.136% matched instructed WER
- 1.903% MiniCPM native WER on the same matched set
- 0.81 overlap-detection F1
- 0.374 speaker-change F1
- 0.438 turn-end F1
- approximately 77.5 ms median encode-plus-adapt time
- 320 ms streaming chunks with approximately 54.4 ms median work per chunk

The clean-speech result is promising, and the input path has substantial
real-time headroom. It is not yet a complete audio-understanding result.
Held-out lockbox, room-meeting, long-session, prosody, emotion,
environmental-sound, and audio-question-answering results remain missing.

Status: promising speech input and overlap detection; broader semantic audio
understanding and reliable turn-taking remain unproven.

### Vision

The local full Gemma export declares a native vision tower and image token.
The streaming session has a `feed_image()` path that places approximately 280
vision soft tokens per image into the same Gemma cache as text and audio.

This proves that the architectural connection exists. It does not yet prove
visual quality. The current production comparison application does not expose
the path, and there is no locked MiniCPM-versus-Gemma visual benchmark.

Status: connected prototype, not validated or productized.

### Native speech output

The current comparison application sends generated text to Kokoro. That is a
cascaded text-to-speech path and does not provide native GemmaOmni speech
parity.

The selected v1 native path is:

```text
Gemma normalized hidden states (2560)
    -> causal speech-condition adapter
    -> MiniCPM Talker, initially frozen
    -> semantic audio tokens
    -> Token2Wav on Metal
    -> cancellable 24 kHz PCM chunks
```

Status: architecture and acceptance plan exist; production implementation and
trained adapter are still missing.

### Duplex runtime

The native session contains persistent prefill, token-boundary cancellation,
interruption rewind, follow-up cache reuse, and audio/text/image feed methods.
The currently released app still uses energy endpointing, Kokoro output, and
an older audio path. It has no signal-level acoustic echo cancellation.

The causal audio trunk also recomputes over the full prefix, making long audio
sessions approximately O(n^2) and currently unproven.

Status: useful runtime mechanisms exist, but they are not assembled into one
complete half-duplex or full-duplex GemmaOmni product path.

## Parity evaluation contract

MiniCPM-o and GemmaOmni must receive the same media, prompts, timing, and
device conditions. The evaluation corpus must be frozen before adapter tuning
and must contain a private lockbox that is not used for checkpoint selection.

The comparison suite must cover:

- typed text reasoning and multi-turn memory;
- speech transcription and spoken question answering;
- accents, noisy rooms, far-field microphones, and real meetings;
- negation, emphasis, emotion, pace, speaker identity, and speaker changes;
- non-speech events such as knocking, alarms, laughter, music, and silence;
- image OCR, objects, counting, charts, and spatial relationships;
- camera/video temporal changes;
- combined audio-visual grounding;
- synthesized-speech intelligibility, identity, and prosody;
- turn-end, interruption, overlap, and LISTEN/SPEAK behavior;
- first-token, first-audio, RTF, peak-memory, and long-session stability.

Results must distinguish audio-only understanding from runs that receive a
decoded transcript hint. The native-parity result must not require a transcript
bridge.

Before significant output-adapter training, run a one-process memory proof
that loads Gemma, the selected input path, vision, Talker, and Token2Wav at the
same time. The complete production system must fit this device, not merely
each component in isolation.

## Implementation plan

### Phase 0: Freeze the baseline and prove device feasibility

1. Create the matched MiniCPM-o/GemmaOmni parity harness.
2. Freeze public development sets and a private lockbox.
3. Record quality, latency, RTF, and memory for both models.
4. Run the full one-process memory proof on the M1 Max.
5. Store results with model hashes and complete runtime settings.

Exit gate: repeatable baselines exist for every available modality, and the
planned resident model stack fits below the Metal memory limit or has a
documented quantization/offload solution.

### Phase 1: Build one canonical GemmaOmni engine

1. Compare Gemma's built-in audio tower with the owned Whisper-to-Gemma seam
   on the same audio-only understanding suite.
2. Select one canonical semantic audio path based on quality and latency.
3. Keep the owned perception heads available for duplex control even if the
   built-in semantic tower wins.
4. Replace the audio-specific turn scaffold with ordered multimodal content
   segments supporting text, audio, and images.
5. Expose typed text, microphone audio, image files, and camera frames through
   one engine API.
6. Preserve one conversation KV cache across turns and modality changes.
7. Disable transcript bridging by default in native mode; retain it only as an
   explicit diagnostic or accessibility option.
8. Move the GUI onto this canonical engine rather than maintaining separate
   prototype backends.

Exit gate: one session correctly handles typed text, an image, a spoken
question, and a follow-up turn without resetting or moving through a decoded
text seam between input modalities.

### Phase 2: Complete semantic audio understanding

1. Run the untouched speech lockbox and matched MiniCPM comparison.
2. Add noisy, far-field, accented, multilingual, and room-meeting material.
3. Train audio-semantic question answering rather than only transcript
   reconstruction.
4. Add objectives for prosody, emotion, speaker identity, and non-speech
   acoustic events.
5. Improve speaker-change and turn-end heads using balanced real and synthetic
   mixtures.
6. Add neural VAD while retaining raw timing information for the model.
7. Prove at least five-minute streaming stability before longer soak tests.

Initial target gates:

- clean WER within 0.5 absolute points of MiniCPM;
- audio-question-answering accuracy within 5 points of MiniCPM;
- overlap F1 at least 0.85;
- turn-end F1 at least 0.85;
- speaker-change F1 at least 0.75;
- no transcript hint required for the measured native result.

### Phase 3: Validate and productize vision

1. Benchmark Gemma's native vision path against MiniCPM on identical images.
2. Cover OCR, objects, counting, charts, screens, and spatial relationships.
3. Add image and camera controls to the canonical GemmaOmni application.
4. Submit frames on meaningful scene changes plus a bounded fallback interval.
5. Add visual-token eviction, selection, or summarization so one frame per
   second does not grow the context indefinitely.
6. Add temporal video tests and combined audio-visual questions.
7. Warm the vision graph before live capture.

Exit gate: GemmaOmni is within 5 accuracy points of MiniCPM on the frozen
image/video suite and can process camera plus microphone input in real time.

### Phase 4: Produce native Gemma speech

1. Capture MiniCPM's exact 768-wide Talker conditions as teacher targets.
2. Teacher-force matching sentences through Gemma and align tokenizations by
   character spans.
3. Train the Gemma-hidden-state-to-speech-condition adapter with cosine and
   Huber reconstruction losses.
4. Validate through actual Talker and Token2Wav synthesis, scoring waveform
   WER and speaker similarity rather than tensor loss alone.
5. Tune against teacher audio-token sequences and unfreeze only the smallest
   required Talker input block if the frozen decoder plateaus.
6. Add reusable voice/Soul embeddings and independent controls for emotion,
   intensity, pace, energy, and delivery.
7. Stream each safe generated Gemma state into the output adapter immediately.
8. Key generation, queued PCM, and active playback by generation ID so all
   three can be cancelled together.

Output gates:

- first playable PCM no later than 500 ms after the first safe hidden chunk;
- steady-state output RTF at most 0.70 on the M1 Max;
- clean held-out synthesized-speech WER at most 5%;
- speaker similarity no worse than the MiniCPM donor;
- zero duplicated, dropped, or underrun chunks;
- cancellation-to-silence no later than 150 ms;
- requested emotion/style direction accuracy at least 80%;
- no more than one absolute WER point loss while changing style;
- complete input, Gemma, and output stack below 26.8 GB resident Metal memory.

Using MiniCPM Talker and Token2Wav is the fastest functional-parity path, but
it leaves donor weights in the speech decoder. If complete MiniCPM independence
is required, a later phase must train or adopt a separately licensed decoder
conditioned natively from Gemma.

### Phase 5: Deliver dependable half duplex

```text
LISTEN -> TURN_END -> GENERATE -> SPEAK -> LISTEN
```

1. Use the canonical multimodal Gemma engine and native speech output.
2. Reliably detect speech start and turn end.
3. Mute or suspend semantic microphone processing during assistant playback.
4. Keep typed-text and visual input available as product requirements permit.
5. Preserve conversation context between completed turns.
6. Expose Half Duplex as a permanent user-selectable mode.

Exit gate: GemmaOmni matches the MiniCPM half-duplex path on the frozen quality
suite, completes repeated conversations without context loss, and meets the
native speech-output latency and memory gates.

This is the first production milestone. It validates every understanding and
generation component without simultaneous-speaker complexity.

### Phase 6: Add interruptible half duplex

1. Monitor the microphone with a lightweight interruption detector while the
   assistant speaks.
2. Distinguish a human interruption from speaker leakage and incidental noise.
3. Cancel language generation, queued audio, and active playback together.
4. Rewind unspoken assistant tokens from the conversation cache.
5. Switch immediately to a new user turn while retaining earlier context.
6. Expose this behavior as an option or transitional runtime profile.

Exit gate: a valid interruption stops audible output within 150 ms, the next
utterance is captured intact, and Gemma correctly answers contextual
follow-ups.

### Phase 7: Deliver full duplex

1. Keep semantic microphone processing active while Gemma speaks.
2. Add signal-level acoustic echo cancellation.
3. Feed self-speech state into the perception policy.
4. Separate human speech, assistant leakage, overlap, and background audio.
5. Run continuous LISTEN/SPEAK decisions rather than waiting for completed
   turns.
6. Continue camera-frame processing during listening and speaking.
7. Support speech that begins before the assistant finishes and preserve it
   through cancellation.
8. Compare the resulting behavior directly with MiniCPM's native full-duplex
   mode using real-time paced input.
9. Expose Full Duplex as a permanent user-selectable mode alongside Half
   Duplex.

Exit gate: GemmaOmni can speak, continue hearing and seeing, detect a human
interruption, stop, listen, and answer the follow-up without losing context or
mistaking its own voice for the user.

### Phase 8: Optimize and harden the M1 Max runtime

1. Replace full-prefix audio recomputation with a bounded cached strategy.
2. Compact old audio and visual embeddings into durable conversation memory.
3. Warm audio, vision, text-generation, and speech-output graphs before
   opening live devices.
4. Schedule Metal work so the vision tower, Gemma, and vocoder do not compete
   destructively for memory or execution time.
5. Quantize adapters and speech components where measured quality permits.
6. Add model hashes, node manifests, crash recovery, and reproducible settings.
7. Run 5-, 30-, and 60-minute half-duplex and full-duplex soak tests.

Exit gate: no unbounded context growth, memory failure, audio corruption, or
progressive latency increase during the one-hour on-device test.

## Final user-facing modes

Both modes remain supported:

```text
Mode: Half Duplex
Mode: Full Duplex
```

An optional interruptible-half-duplex profile may also be exposed if testing
shows that it provides a useful balance between reliability and natural
interaction.

Half duplex is the default first release because it is deterministic and
validates the complete model pipeline. Full duplex is added after the same
understanding, context, and native-output components pass their individual
gates.

## Definition of done

GemmaOmni reaches MiniCPM-o functional parity on this device only when it can:

- accept interleaved typed text, live audio, images, and camera frames;
- understand speech without requiring a decoded transcript bridge;
- preserve spoken meaning, tone, speaker information, and relevant acoustic
  events;
- reason jointly across modalities in one Gemma conversation context;
- generate streamed text and native speech from Gemma hidden states;
- preserve voice identity while independently controlling delivery and
  emotion;
- run a dependable half-duplex conversation mode;
- run a true full-duplex mode that continues hearing and seeing while speaking;
- handle barge-in without losing the prior conversation or retaining unspoken
  assistant text;
- meet the locked MiniCPM-relative quality gates;
- remain inside the M1 Max real-time latency and resident-memory limits.

Until these gates pass, the project should describe individual capabilities
as experimental, validated, or production-ready rather than using a single
unqualified parity claim.

