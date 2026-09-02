# MLX direct-audio input status — 2026-08-21

## Verdict

The owned direct-neural audio-input path is usable in paced WAV simulation:

`PCM -> MiniCPM-tuned Whisper embeddings -> one 4096x2560 adapter -> Gemma 4 E4B MLX -> displayed text`

There is no transcript handoff between Whisper and Gemma. Text exists only
after Gemma for live display, the immutable commit ledger, and scoring.

The runtime is released as audio-input v1 after the sparse adapter reproduced
9.09% approximate WER on the retained natural 44.85-second physical capture.
Automatic microphone calibration, raw-capture audit, negative-room soaks, and
live multi-turn continuity pass. The alignment is not accuracy-complete:
MiniCPM remains better on matched short turns (4.65% versus about 9.3%), and the
broader noisy/accented sets remain the continuing training track. See
`MICROPHONE_ACCEPTANCE_20260822.md` for the promotion decision and exact waiver.

## Promoted state

- Backbone: `~/models/gemma-4-E4B-it-4bit-mlx`
- Adapter: `~/models/gemma-audio-adapter/adapter_sparse_vox1375_k022_b000.npz`
  (SHA-256 `8393460562cfd97f9d705aaccbc91171ea733e62fd1b876631c7d1cdd47ef250`)
- Runtime: `mlx_audio_streaming.py`
- Long-turn defaults proven on JFK: Silero speech admission at 0.30, four
  positive 30 ms frames within 180 ms, 750 ms pre-roll, calibrated-energy
  release, 450 ms endpoint confirmation, pause-midpoint cut, and a 9.5 s hard
  turn guard. The RMS threshold used in file replay was 0.015; a microphone run
  calibrates it from the active device.
- Transcript decoding: 1.05 repetition penalty, targeted no-repeat 4-token
  n-grams, and normalized-word 4-gram candidate veto. Both operate on logits
  before emission; neither post-processes transcript text or creates a
  transcript handoff.
- VAD: CPU Silero ONNX admission plus calibrated-energy release is the default.
  Energy-only and WebRTC remain explicit fallbacks. The detector emits no text
  and never enters the Metal inference stream.

The newer step-3000 checkpoint is **not promoted**. It is retained for research
because it improves matched LibriSpeech but regresses the out-of-domain JFK
gate.

The newer mixed-domain step-1250 checkpoint is also **not promoted**. With
Gemma reasoning-channel suppression and repetition penalty 1.05 it improves
live clean LibriSpeech to 7.01% WER with zero loops/EOS failures, and improves
four unseen-domain probes, but paced JFK regresses to 14.49% WER. Ordinary CE
continuations from both this checkpoint and the robust checkpoint were also
rejected at 15.53% and 12.44% live WER respectively.

The later VoxPopuli step-1375 checkpoint is also **not promoted**. On the new
physical microphone capture it improves 17.05% to 11.36% approximate WER and
correctly recovers the difficult short `Do you fertilize your plants?` turn.
It regresses paced JFK from 10.14% to 23.19%. Robust/Vox adapter interpolation,
low-rate balanced continuation, early-token weighting, and 70/30 replay were
all tested and rejected; no single candidate passes both live and JFK gates.

A deterministic per-output sparse merge is the promoted v1 release:
`adapter_sparse_vox1375_k022_b000.npz` keeps only the largest-magnitude 22% of
the Vox step-1375 delta per output row and keeps the robust bias. It remains a
single affine adapter. It scores 9.09% on the physical conversation, 7.59% on
128 live-front-end clean files, 36.22% MINDS, 24.17% FLEURS, 18.62% VoxPopuli,
and 16.83% LibriSpeech-other. This improves every broad WER gate. Paced JFK is
11.59%; its one-edit regression versus the robust checkpoint is explicitly
waived in the microphone acceptance record rather than hidden.

A training-only Gemma-token CTC auxiliary was implemented with a native
Metal-compatible forward dynamic program and verified numerically against
PyTorch CTC. Its step-5/15 checkpoints held physical WER at 17.05% and step 25
regressed to 18.18%, so that training direction was rejected. Standard low-rate
balanced CE, early-token CE, dense blends, and weighted replay were also
rejected rather than extended on training loss alone.

## Accuracy and latency evidence

| Checkpoint / path | Held-out live LibriSpeech | Repeated 4-grams | EOS failures | Paced JFK |
|---|---:|---:|---:|---:|
| promoted `adapter_trained_1k`, targeted loop block | **7.94% WER** | 0 | 0 | **10.14% WER** |
| prior promoted decoding | 8.13% WER | 0 | 0 | **10.14% WER** |
| mixed-domain step 1250, constrained + rep 1.05 | **7.01% WER** | 0 | 0 | 14.49% WER — rejected |
| long-17h step 1250, greedy | **6.32% WER** | 0 | 0 | 15.94% WER — rejected |
| `adapter_jaeger` step 3000, repetition 1.05 | **6.52% WER** | 0 | 0 | 18.84% WER — rejected |
| fresh step 250 | 21.12% WER | 15 | 1 | not run |
| fresh step 500 | 20.38% WER | 117 | 2 | not run |
| fresh step 750 | 14.26% WER | 0 | 1 | not run |
| fresh step 1000 | 12.44% WER | 2 | 1 | not run |

The promoted paced JFK run processed 27.089 seconds as seven neural audio turns:

- 7 edits / 69 reference words = 10.14% WER.
- 433,424 samples published and inspected by endpointing; zero dropped.
- 2,384 explicitly classified silence samples not sent to the model.
- Commit indices contiguous; terminal output exactly matched the ledger.
- Pause-to-commit completion: 0.461 s median, 0.989 s maximum.
- End-of-file drain: 0.505 s.
- Turn inference queue high-watermark: 2; hard duration splits: 0.

The promoted decoder was also run free-generation on fixed 64-utterance
cross-domain subsets: MINDS-14 37.95% WER / zero excess 4-grams, FLEURS 26.01%
/ zero, VoxPopuli 21.30% / two bounded word-level repeats, and LibriSpeech
Other 21.45% / three bounded repeats. Every one of the 256 generations reached
EOS. The no-repeat rule operates on Gemma tokens; the remaining normalized-word
counts are not exact token loops.

An additional paced CPU WebRTC-VAD mode-1 run also scored 10.14% JFK WER with
zero drops/duplicate commits and a queue high-watermark of 2. It formed five
longer turns rather than seven: completion was 0.697 s median / 0.974 s maximum.
Because the median is slower than calibrated energy's 0.461 s and only one
clean recording has been tested, it is an opt-in noisy-room candidate rather
than the default.

The prior one-turn JFK decode was 65.22% WER. Cutting after the complete 450 ms
silence was 26.09%. Assigning the first half of the confirmed pause to the prior
turn and the second half to the next turn reduced it to 10.14%; that midpoint
ownership is therefore a measured requirement, not a heuristic preference.

## Runtime fixes landed

- Model loading and inference now occur on the same worker thread. MLX streams
  are thread-local; loading on the main thread and generating on a worker failed
  with `There is no Stream(gpu, 1) in current thread`.
- The capture-facing path only copies numbered PCM packets. A single inference
  worker owns Whisper/MPS and Gemma/MLX calls, preventing competing Metal work.
- Queue and endpoint health expose all published, inspected, modelled, and
  deliberately excluded non-speech samples.
- Stable rolling commits are immutable and contiguous. An unpunctuated live tail
  can no longer commit merely because it was identical twice; JFK showed such a
  tail revising seven times as more audio arrived.
- Adapter checkpoint writes are atomic and future training retains numbered
  step snapshots.
- Free-running evaluation now reports excess repeated four-grams, EOS failures,
  adapter SHA-256, and optional MLX repetition penalties.
- Endpointing supports Silero admission with energy release, energy-only, or
  CPU WebRTC VAD. All expose speech/non-speech frame counts and avoid Metal.
- Physical negative-soak testing exposed energy and WebRTC false triggers on
  keyboard clicks and background music. Exact microphone PCM can now be saved
  with `--capture-wav`. Evaluation-only legacy Whisper labeled the retained
  failures `(keyboard clicking)` and `(dramatic music)`. Silero rejected both
  captures before Gemma (max probabilities 0.054 and 0.141), and a final 19.86 s
  XLR soak inspected 317,760 samples with zero turns, drops, or transcript.
- Endpointed runs can optionally save the exact bounded PCM submitted to each
  neural turn with `--turn-wav-dir`. The audit write is disabled by default and
  therefore adds no production-path disk latency.
- Silero uses high-confidence admission and calibrated energy only after a turn
  opens. Using Silero for both admission and release was rejected: it fragmented
  JFK to nine turns and 149.28% WER. A 750 ms pre-roll restores word onsets after
  neural confirmation and preserves the accepted seven-turn 10.14% JFK result.
- Transcription decoding suppresses Gemma's actual reasoning-channel opener
  (`<|channel>`) and legacy think token. This stopped a four-word clip from
  expanding into 128 reasoning tokens. The constraint is applied at logits,
  before output, rather than deleting text afterward.
- A targeted token 4-gram blocker prevents free-generation echo loops without
  globally penalizing legitimate reused words. On corrected MINDS-14 it reduced
  WER from 38.56% to 37.95% and excess repeated 4-grams from 64 to zero while
  preserving clean and paced-JFK gates. A global 1.10 penalty reached 36.31%
  MINDS WER but was rejected because JFK regressed to 11.59%.
- An opt-in normalized-word 4-gram logits veto checks only the top eight token
  candidates before sampling. On the sparse candidate it reduced MINDS repeat
  counts 13→0 while improving WER 36.66→36.22%, and LibriSpeech-other repeats
  4→0 with a small 16.69→16.83% WER tradeoff. It never edits emitted text.
- Multi-dataset manifests carry source/config/split/license provenance; cached
  pools can be partitioned into deterministic zero-copy train/validation views.
- The admitted pool now contains 18,766 training examples / 46.317 hours across
  LibriSpeech clean/other, MINDS-14, FLEURS, and VoxPopuli.

## Latest long-duration run

The cache now contains 7,450 examples / 17.37 hours, including 2,084 examples /
8.20 hours longer than the old 10-second cutoff. A conservative continuation
from the promoted adapter to step 1250 lowered held-out live LibriSpeech from
8.13% to 6.32% WER with zero loops or EOS failures. It nevertheless regressed
paced JFK from 10.14% to 15.94%, so it was rejected. This demonstrates that
more same-corpus duration alone does not supply production generalization.

The next candidate must add domain/acoustic diversity and must pass both gates:

1. live LibriSpeech WER below 8.13%, zero repeated four-grams, zero EOS failures;
2. paced endpointed JFK no worse than 10.14% WER, zero duplicate commits, zero
   dropped samples.

No checkpoint is promoted on validation CE or matched-corpus WER alone.

Three retention-oriented mixed-domain continuations were rejected under the
corrected decoder: embedding anchoring (best tested MINDS 53.99%), frozen-
teacher logit KL (46.01%), and a zero-initialized residual bottleneck (48.53%
at its earliest checkpoint, 58.06% at completion). A 12.5% affine blend of the
robust and mixed step-1250 adapters improved live clean to 7.84% and preserved
JFK, but regressed MINDS to 46.36%, so it was also rejected. The robust adapter
file remains unchanged.

See `OPEN_AUDIO_PIPELINE_RESEARCH_20260821.md` for the open-project comparison
and prioritized production design.
See `SILERO_VAD_PROVENANCE_20260822.md` for the admission model, hashes,
license, and hardware evidence.
