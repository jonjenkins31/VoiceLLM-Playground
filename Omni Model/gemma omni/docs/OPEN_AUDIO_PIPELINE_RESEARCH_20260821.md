# Open audio-pipeline research and transfer plan — 2026-08-21

## Scope and non-negotiable architecture

The production input path remains one neural path:

`PCM -> MiniCPM-tuned Whisper encoder -> one adapter -> Gemma 4 E4B`

There is no ASR transcript passed into Gemma. Text after Gemma is allowed for
display, immutable logging, and evaluation. The encoder and Gemma stay frozen
while the adapter is aligned. Audio output, voice cloning, and video do not
enter the critical path until audio input passes its release gates.

## What transfers directly

### 1. Stateful, single-owner inference sessions

MiniCPM-o's duplex implementation exclusively assigns a worker for the entire
session. Every roughly one-second unit appends encoded audio to the LLM KV cache,
then generates a listen/speak decision. Its deferred finalization is protected
by a barrier before the next prefill. This supports our existing decision that
one worker thread owns both MPS Whisper and MLX Gemma and that capture only
enqueues numbered PCM.

Transfer next: retain a per-session Gemma KV cache and append audio units rather
than rebuilding the full Gemma prompt for every provisional decode. A cache
optimization is valid only after equivalence tests prove the same token output;
the current Whisper encoder itself is bidirectional and still re-encodes a
growing turn.

Source: [MiniCPM-o duplex architecture](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/main/docs/en/architecture/duplex.md)

### 2. Frozen backbone, trained projector, much broader training

Ultravox uses the same family of idea: a projector sends audio directly into an
open LLM's embedding space, while both the audio encoder and LLM remain frozen.
Its published training instructions report 14,000 steps for v0.4 and explicitly
support weighted dataset mixes and audio augmentations. Our 1,000-step adapter
is directionally correct, but 17.37 hours of LibriSpeech is far too narrow to
claim general production speech.

Transfer next: keep the exact encoder/backbone frozen; add licensed multi-domain
speech, accents, microphones, rooms, noise, gain, and bandwidth variation.
Select checkpoints with free-running multi-domain WER and stability metrics,
never training loss alone.

Source: [Ultravox repository and training design](https://github.com/fixie-ai/ultravox)

### 3. Train and infer with chunks, not only complete utterances

Freeze-Omni uses chunk-wise streaming input and a three-stage training strategy,
then adds chunk-level state prediction to decide whether the system should
listen or respond. This is more relevant to barge-in and turn behavior than an
RMS threshold by itself.

Transfer next: add a streaming curriculum after full-utterance alignment. Train
on boundary-safe chunks with explicit continue/final state supervision, while
keeping the transcript objective. Word-aligned or segment-aligned labels are
required; randomly truncating audio while retaining a complete transcript would
teach false targets and is prohibited.

Source: [Freeze-Omni repository](https://github.com/VITA-MLLM/Freeze-Omni)

### 4. Local agreement for clean immutable output

Whisper-Streaming confirms the longest agreed prefix across successive decodes
and separates confirmed text from a revisable hypothesis. It also recommends a
voice-activity controller and buffer trimming. Our `StableCommitter` implements
the same production principle after Gemma, with the stricter rule that an
unpunctuated tail cannot commit merely because two passes matched. That extra
rule is retained because the JFK replay later revised seven apparently stable
tails.

Transfer next: add word timestamps or a learned boundary signal so commits can
be based on source-time ownership as well as punctuation. Never edit or re-emit
an already committed prefix.

Source: [Whisper-Streaming](https://github.com/ufal/whisper_streaming)

Gemma-specific stability finding: the tokenizer's reasoning schema opens with
`<|channel>thought\n`; `<|think|>` is a different token. Transcription mode now
suppresses both control tokens at the logits. This prevented one ambiguous
four-word clip from producing 128 tokens of visible reasoning. A mild 1.05
repetition penalty plus that constraint reduced mixed step-1250 live clean WER
to 7.01% with zero loops/EOS failures, but paced JFK remained 14.49%; decoding
constraints therefore help stability but do not hide adapter regressions.

### 5. Replace fixed energy admission with a production VAD layer

The current calibrated RMS endpoint is deterministic and performed well on JFK,
but room noise, music, keyboard sounds, and echo can defeat energy alone.
Silero VAD is streaming, small, supports 16 kHz, and reports sub-millisecond
30-ms CPU chunks. whisper.cpp exposes the production controls we need around a
VAD: minimum speech, minimum silence, maximum speech, speech padding, and sample
overlap.

Implemented: `mlx_audio_streaming.py` now defaults to a locally packaged,
MIT-licensed Silero ONNX model on CPU. Silero is a high-precision admission
gate; calibrated energy retains release/endpoint ownership after speech opens.
A 0.30 open threshold, four positive frames within 180 ms, 750 ms pre-roll, and
450 ms energy endpoint preserve paced JFK at 10.14% WER. Exact hardware PCM can
be retained for audit. Silero rejects retained keyboard and music failures at
0.054 and 0.141 maximum probability, while JFK peaks at 0.989. A final 19.86 s
XLR soak inspected 317,760 samples with zero drops, false turns, or transcript.

WebRTC remains available as an explicit fallback. A four-mode JFK sweep found
mode 1 matched 10.14% WER, but physical testing later showed that it admits
keyboard noise, so it is not the production default. Energy-only similarly
remains a deterministic fallback, not the default admission signal.

Sources: [Silero VAD](https://github.com/snakers4/silero-vad),
[whisper.cpp VAD controls](https://github.com/ggml-org/whisper.cpp)

### 6. Keep low-rate causal audio tokens for the output phase

Moshi's MLX implementation shows that a causal 12.5 Hz codec can stream on Apple
Silicon with an 80 ms frame. This is useful evidence for the later owned audio
output/voice-cloning phase, but Mimi or a second speech model should not be added
to the input critical path now.

Source: [Moshi MLX](https://github.com/kyutai-labs/moshi/blob/main/moshi_mlx/README.md)

## What does not transfer yet

- MiniCPM's TTS/Token2Wav, Moshi's Mimi audio generation, and Qwen-style
  Thinker/Talker output are deferred until input acceptance.
- A text ASR fallback inserted between Whisper and Gemma would violate the
  architecture. It may run only as a shadow evaluator, never as runtime input.
- Switching the Whisper weights, Gemma weights, quantization, pooling, or audio
  token rate invalidates adapter assumptions and requires a measured retarget.
- Random partial-audio/full-transcript training is invalid. Streaming examples
  need aligned partial targets or a loss that does not lie about unheard words.
- Matched LibriSpeech WER is not a promotion criterion. The long-17h step-1250
  checkpoint scored 6.32% there but regressed JFK to 15.94%.

## Prioritized production plan

1. **P0 — multi-domain acceptance set:** add clean read speech, conversational
   speech, accents, far-field/noisy audio, gain/bandwidth variants, JFK, and
   long-form samples. Record WER, repeat loops, EOS failures, first stable
   commit, endpoint-to-commit, real-time factor, dropped samples, and queue high
   watermarks for every checkpoint.
2. **P0 — VAD/state hardening:** CPU neural VAD with hysteresis, pre-roll,
   minimum speech, minimum silence, maximum turn, overlap, and observable
   fallback behavior. Test music, keyboard, cross-talk, echo, and silence.

   Implemented for silence, keyboard, and background music with Silero
   admission plus energy release. Cross-talk/echo and controlled live speech
   remain part of the spoken microphone gate.
3. **P1 — generalizing adapter curriculum:** mix licensed domains and acoustic
   augmentation, balance by duration/domain, use learning-rate warmup/decay,
   keep numbered checkpoints, and run free-generation gates periodically.

Implemented data foundation: 18,766 training examples / 46.317 hours are now
cached with provenance across LibriSpeech clean and Other, MINDS-14, FLEURS,
and VoxPopuli. Every new raw pool has a deterministic disjoint validation view.
Two plain-CE continuations were rejected by the live gate, demonstrating that
the next optimizer should add an explicit stability/retention objective rather
than merely increasing data or replay weight.

Subsequent evidence sharpened that result. Early-token CE, a training-only
Gemma-token CTC auxiliary, dense adapter interpolation, and another low-rate
balanced continuation were all rejected by free generation. A per-output
top-delta merge was effective: retaining the strongest 22% of the VoxPopuli
adapter delta and the robust bias remains one affine adapter while improving
every broad held-out WER set. This suggests useful speech alignment updates are
sparse and dense continuation carries substantial interfering changes.
4. **P1 — incremental Gemma session cache:** append only new audio embeddings
   to a persistent cache where mathematically valid; clone/trim speculative
   generation state. Prove output equivalence and lower latency before enabling
   it by default.
5. **P1 — streaming supervision:** obtain aligned chunks and train explicit
   continue/final state behavior. This supplies a neural turn signal for
   barge-in instead of asking energy alone to infer intent.
6. **P2 — physical-device soak:** microphone permission/device selection,
   sample-rate conversion, hour-long continuity, sleep/wake and disconnect,
   bounded queues/backpressure, cancellation, and multi-turn barge-in.
7. **Only then — audio output:** evaluate causal codec/vocoder approaches,
   streaming synthesis, reference-voice cloning, and independently adjustable
   voice controls without weakening the accepted input path.

## Current release gates

The robust default remains `adapter_trained_1k.npz`:

- live held-out LibriSpeech: 7.94% WER, no known loops;
- paced JFK: 10.14% WER, 7/69 edits;
- zero dropped samples, duplicate commits, or non-contiguous commit indices;
- paced JFK endpoint-to-commit 0.461 s median / 0.989 s maximum.

No candidate is promoted unless it improves or preserves all of those measures
and also passes the new multi-domain/noise suite. A sub-3% matched-corpus WER is
not a substitute for production robustness.

The current sparse release candidate scores 9.09% on physical conversation,
7.59% live clean, and improves MINDS/FLEURS/VoxPopuli/LibriSpeech-other, with
zero loops under the optional word-level logits veto. It remains unpromoted
because paced JFK is 8/69 = 11.59%, one strict edit above the robust gate.
