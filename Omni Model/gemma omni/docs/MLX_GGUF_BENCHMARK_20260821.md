# MLX 4-bit versus GGUF Q4_K_M audio benchmark

## Method

- Same 128 held-out LibriSpeech validation utterances (640.14 seconds).
- Same MiniCPM-tuned Whisper encoder, MiniCPM `linear1`, AvgPool5 boundary,
  and canonical `adapter_trained_1k.npz`.
- Same Gemma 4 E4B source model and native Gemma chat-template ordering.
- Greedy decoding, maximum 128 generated tokens.
- No transcript is passed between the audio encoder and Gemma.
- Runs were sequential; only one Metal/GPU job was active.

MLX was measured twice: once from the cached pre-`linear2` boundary and once
from live WAV files through the shared audio encoder. GGUF was measured from
the same live WAV files through llama.cpp-omni.

## Accuracy

| Metric | MLX 4-bit | GGUF Q4_K_M |
|---|---:|---:|
| Word edits / 2,041 reference words | 166 | 311 |
| WER | **8.1333%** | **15.2376%** |
| Word retention | 91.8667% | 84.7624% |
| Exact utterances / 128 | 51 | 35 |

Paired by utterance, GGUF was better on 22, tied on 50, and worse on 56.
The GGUF deployment gap is +145 word edits, or +7.1043 WER points.

## Live-audio speed and latency

| Metric | MLX 4-bit | GGUF Q4_K_M | Result |
|---|---:|---:|---|
| Combined cold model + audio-front-end load | 11.158 s | **2.811 s** | GGUF loads 3.97x faster |
| Median audio-to-complete-text | **0.546 s** | 0.893 s | MLX 1.64x faster |
| Mean audio-to-complete-text | **0.595 s** | 1.118 s | MLX 1.88x faster |
| p95 audio-to-complete-text | **0.969 s** | 2.969 s | MLX 3.07x faster |
| Warm median audio-to-first-visible-text | 0.176 s | not validly measured | rerun requires a free GPU slot |
| Text generation throughput | **41.3 tokens/s** | 23.9 tokens/s | MLX 1.73x faster |

The attempted native first-visible-text run overlapped with another agent's
Metal training process, violating the one-GPU measurement rule. It is excluded
entirely. Completed-decode latency and throughput come from the earlier clean,
non-overlapping run.

MLX model files total 4.23 GB. The Q4_K_M GGUF is 5.34 GB; its mixed
quantization keeps some tensors (including the embedding table) above four
bits. GGUF's faster cold load is primarily an mmap/loading advantage rather
than a smaller artifact.

## Interpretation

The earlier observation that MLX and GGUF were nearly equivalent on ordinary
text can still be true, but this test shows that it does not carry over to the
learned continuous audio-embedding boundary. Small numerical changes throughout
the quantized transformer alter the model's interpretation of off-token-manifold
audio vectors. Comparing only token embedding rows was therefore insufficient.

Table-only retargeting was tested and rejected by free-running WER:

- coordinate affine calibration: 15.2376% WER (all 128 transcripts identical)
- 25 GGUF-table CE steps: 18.7653% WER
- 100 GGUF-table CE steps: 31.7491% WER with repetition loops

Closing the GGUF-to-MLX gap requires training through a differentiable replica
of the full deployed quantized backbone, or quantization-aware/noise-robust
training that models all transformer layers. Regressing only to the GGUF token
table is not enough.

Reaching below 3% WER is a separate target. The present MLX ceiling is 8.13%,
so it requires both quantization robustness and substantially more shared audio
training. The current 5,366 cached training utterances are useful for the next
stage, but a sub-3% claim must be demonstrated on a fixed held-out benchmark;
it cannot be inferred from validation CE.
