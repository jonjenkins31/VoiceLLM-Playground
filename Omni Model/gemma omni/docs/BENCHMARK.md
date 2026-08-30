# Qwen MiniCPM-o vs Gemma hybrid benchmark

Run date: 2026-08-20. This is a capability-gated smoke benchmark, not yet a
quality benchmark: the Gemma hybrid must first produce a correct answer and a
valid waveform before its faster load time can count as a performance win.

Both cases used the same `question.wav` ("What is the capital of France?") and
English reference voice. Each model ran in a fresh process so peak memory and
model-load timing did not contaminate the other case.

## Results

| Forced-response simplex | Original Qwen Q8 | Gemma E4B Q4 hybrid |
|---|---:|---:|
| Correct answer | yes | no |
| Readable voice waveform | yes, 2.76 s across 3 chunks | no |
| End-to-end usable | yes | no |
| Model load | 18.35 s | 6.08 s |
| Identical audio prefill | 0.88 s | 0.99 s |
| Text decode | 0.35 s | 89.94 s |
| First WAV after decode start | 3.59 s | none |
| Peak process RSS | 4,893 MB | 7,589 MB |
| 4-gram repetition | 0.00 | 0.99 |
| Output | `The capital of France is Paris.` | repeating Qwen/omni control tokens |

| Native full-duplex, 15 paced frames | Original Qwen Q8 | Gemma E4B Q4 hybrid |
|---|---:|---:|
| LISTEN / SPEAK decisions | 12 / 3 | 3 / 11 |
| Correct answer | yes | no |
| Median decision latency | 250 ms | 737 ms |
| p95 decision latency | 458 ms | 1,514 ms |
| SPEAK text | `The capital of France is Paris.` | corrupted `<unit>` output |

The original's 50.29 s duplex process wall time includes successful queued
vocoder work. The hybrid's 32.66 s process wall time is not a speed win: its
semantic output failed and its model root could not initialize Token2Wav.
Likewise, Q8 versus Q4 is not a precision-matched speed comparison.

Raw results and isolated logs:

- Corrected original simplex: `benchmark-results/20260820-204205/`
- Hybrid simplex: `benchmark-results/20260820-203541/`
- Full duplex: `benchmark-results/20260820-203752/`

Reproduce with:

```bash
.venv/bin/python 'Omni Model/gemma-backbone/benchmark_backbones.py' --check
.venv/bin/python 'Omni Model/gemma-backbone/benchmark_backbones.py' \
  --phases simplex
.venv/bin/python 'Omni Model/gemma-backbone/benchmark_backbones.py' \
  --phases duplex --duplex-seconds 15
```

## What is actually shared

- Vision resolves to the exact same MiniCPM-o F16 GGUF.
- Audio starts with the same Whisper/APM tower, but the hybrid's final
  projector was replaced by the trained 4096→2560 audio-to-Gemma adapter.
- The TTS network is derived from the same MiniCPM-o stack, but it is not a
  drop-in shared interface: MiniCPM-o emits 4096-wide, Qwen-aligned hidden
  states while Gemma emits 2560-wide, Gemma-aligned hidden states.
- The hybrid root currently lacks the original `token2wav-gguf` vocoder
  directory. It must be linked or copied for a fair voice-output test.

So this is not only an LLM file swap. Every boundary that consumed Qwen hidden
states or Qwen control tokens is part of the backbone contract.

## Work required to close the gap

1. Scale the audio adapter from the 32-clip pilot to at least 1,000 diverse
   LibriSpeech examples and roughly 1,000 training steps, validating direct
   Gemma transcription on held-out speakers before another native splice.
2. Replace hardcoded Qwen chat/audio/TTS fragments with a backbone-specific
   prompt and control-token layer. Direct MLX probes can hear the transcript;
   native decoding reverting to Qwen tokens localizes a separate engine
   template mismatch.
3. Make the TTS loaders read dimensions from the GGUF instead of assuming
   4096, train a Gemma-hidden-state→TTS semantic adapter, adapt the standalone
   projector, and link the Token2Wav assets. A dimensional projection alone is
   unlikely to preserve voice quality or prosody.
4. Train or adapt the vision projector for Gemma. Sharing the F16 vision file
   does not align its Qwen-shaped output with Gemma's 2560-wide language space.
5. Align full-duplex LISTEN/SPEAK and audio-unit control tokens. The 11/15
   spurious SPEAK decisions show that turn-taking behavior did not survive the
   backbone swap.
6. After all correctness gates pass, run a real evaluation: LibriSpeech WER,
   multi-question spoken QA accuracy, synthesized-speech intelligibility via
   ASR/WER, speaker similarity, duplex false-interrupt/response latency, and a
   precision-matched Q4-vs-Q4 or Q8-vs-Q8 throughput/memory comparison.
