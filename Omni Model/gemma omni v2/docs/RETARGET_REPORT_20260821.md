# Gemma audio adapter: MLX 4-bit to GGUF Q4_K_M

Deployment backbone:

`~/.lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf`

## 1. Embedding comparison

All 262,144 rows of `token_embd.weight` were dequantized and compared at
width 2,560.

- cosine: mean 0.99548173, median 0.99559242, min 0.98881525, max 0.99639672
- fraction above 0.999: 0.0
- MLX/GGUF norm ratio: mean 1.0009623, median 1.0009372
- relative L2: mean 0.0950071, median 0.0939501

The requested 0.999 stop threshold was not met.

Per-row arrays and full percentiles are in
`embedding_quantization_comparison_20260821.{json,npz}`.

## 2. Cache boundary

The cached LibriSpeech feature is exactly:

`AvgPool5(ReLU(audio_projector.linear1(MiniCPM-tuned Whisper(audio))))`

It is upstream of `audio_projector.linear2` and of Gemma. It contains no MLX
or GGUF tensor, so the cache is reusable without conversion. The completed
cache currently contains 5,366 `train.100` rows and 136 validation rows.

The Q4_K_M token-space initialization was regenerated as:

`~/models/gemma-audio-adapter/adapter_init_q4_k_m_20260821.npz`

The original `W_fwd.npy` already targeted the same Q4_K_M GGUF table.

## 3. Retarget experiments

The proven checkpoint was trained through the full frozen MLX transformer with
next-token cross-entropy. It was not trained by regressing frames to individual
embedding rows. Two safe retarget approaches were evaluated without replacing
the source checkpoint:

| adapter | native edits / 2,041 words | native WER | exact / 128 | verdict |
|---|---:|---:|---:|---|
| canonical `adapter_trained_1k.npz` | 311 | 15.2376% | 35 | deployed |
| coordinate-affine MLX→GGUF table calibration | 311 | 15.2376% | 35 | exact transcript tie; rejected |
| GGUF tied-table CE, +25 steps | 383 | 18.7653% | 38 | repetition regression; rejected |
| GGUF tied-table CE, +100 steps | 648 | 31.7491% | 36 | severe repetition; rejected |

The affine candidate produced the same hypothesis on all 128 utterances. The
GGUF-table CE candidates improved validation CE and some individual clips, but
free-running decoding exposed repetition loops; they are retained as research
artifacts and are not deployed.

The original MLX free-running result was 166 edits / 2,041 words = 8.1333% WER.
The measured deployment switch cost is therefore +7.1043 WER points. This is
an end-to-end quantized-backbone effect, not solely an embedding-table effect.

## 4. Native landed state

The deployed audio GGUF is:

`~/models/gemma-omni-yolo/audio/MiniCPM-o-4_5-audio-F16.gguf`

It contains the canonical checkpoint's `linear2` tensors byte-for-byte after
dequantization:

- weight `(2560, 4096)`: max absolute difference 0.0
- bias `(2560,)`: max absolute difference 0.0
- audio GGUF SHA-256: `df9ffcea4b5611f34a6a11428972269ec934ae94043239f5cc1665dce431823c`
- adapter SHA-256: `7e42e919e5a10c6183c20286aa0a41e1f50f9da23ad54d0d4ac40f3ba8e4c52e`

The native llama.cpp-omni path was corrected to use the prompt ordering used
during adapter training:

`Gemma user prefix -> raw audio embeddings -> Gemma model suffix`

It no longer injects literal Qwen `<|audio_start|>` / `<|audio_end|>` text or a
Qwen assistant prompt into Gemma. Before this correction the first probe
returned only `<|im_end|>` (100% WER); afterward it retained 19/23 words.

Full native result:

- 128 held-out utterances, 640.14 seconds of audio
- 15.2376% free-running WER; 84.7624% word retention
- audio prefill median 0.1864 s, p95 0.2405 s
- total audio-prefill real-time factor 0.03845
- full evaluation elapsed 142.7 s; wall-clock real-time factor 0.2229

The final landed one-utterance probe reproduced the restored canonical result.
`jaeger_agent_omni` is clean and was not modified by the landed implementation.
