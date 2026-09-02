# Gemma multimodal comparison benchmark

This is the handoff benchmark for comparing another multimodal agent with the
canonical `gemma_multimodal.py` or its behaviorally equivalent modular twin.
Every agent receives the same prompts, generated images, and 12 recorded
spoken questions. Results use `multimodal-agent-result-v1`, so the candidate
does not need to import Gemma's implementation.

## What it measures

| Surface | Cases | Primary metric |
|---|---:|---|
| Text QA and instruction following | 4 | answer accuracy |
| Cross-turn memory | 1 | both stored facts recovered |
| Vision | 2 | all requested image concepts recovered |
| Spoken QA | 12 | answer accuracy and input WER |
| Audio output | all cases | non-empty output coverage |
| Performance | all cases | model load, first-audio, total latency |

Accuracy is primary. Compare latency only when systems differ by no more than
one correct case; a fast wrong response is not a win.

## Included reference run — 2026-09-02

Both implementations completed the full suite on the same Apple M1 Max host:

| Result | Modular | Canonical single file |
|---|---:|---:|
| Correct | 19/19 | 19/19 |
| Spoken-input WER | 2.90% | 2.90% |
| Audio-output coverage | 100% | 100% |
| Model load | 15.70 s | 15.84 s |
| Median spoken first audio after endpoint | 1.843 s | 1.837 s |

The raw modular baseline is
`results/gemma_modular_full_20260902_150308.json`; its short report is the
same filename with `.md`. The canonical result is
`results/gemma_single_full_20260902_150438.json`, and
`results/single_vs_modular_20260902.md` records the parity comparison. This is
one generative run, not a confidence interval; use three repetitions for a
publishable comparison.

## Run the Gemma modular baseline

From the repository root:

```bash
.venv/bin/python "Multimodal LLM/benchmark/benchmark_multimodal.py" validate

.venv/bin/python "Multimodal LLM/benchmark/benchmark_multimodal.py" run \
  --engine modular --suite full \
  --audio-dir "$HOME/GITHUB/jaeger_agent_omni/research/cases12"
```

Use `--engine single` to measure the canonical single-file engine. `quick`
omits the spoken fixtures but still runs text, memory, vision, and TTS.

The runner uses `audio_mode=plain` and `play=False`: it synthesizes all output
but does not send it to speakers. Spoken cases enter immediately after the
fixed WAV endpoint, so measured latency begins at end-of-turn and is not
distorted by real-time playback of the input fixture.

This suite measures semantic multimodal behavior, STT, TTS availability, and
post-endpoint latency. It deliberately bypasses wake/VAD and does **not** grade
live-device AEC, barge-in, duplex overlap, TTS intelligibility, naturalness, or
speaker similarity. The two generated images are deterministic contract
checks, not a broad VQA dataset. Keep those surfaces in a separate live/sim
benchmark instead of blending incomparable metrics into this score.

## Give this to the other agent

Run `prepare` once:

```bash
.venv/bin/python "Multimodal LLM/benchmark/benchmark_multimodal.py" prepare
```

Give the agent this directory. `cases.json` is the test manifest,
`assets/*.png` are the exact vision inputs, and `benchmark_packet.json`
documents the neutral result contract. For each case it must return at least:

```json
{
  "id": "text_math",
  "modality": "text",
  "response": "45",
  "error": null,
  "transcript": null,
  "total_ms": 812.4,
  "first_audio_ms": 604.2,
  "audio_samples": 28800,
  "audio_rate": 24000
}
```

Wrap those records in:

```json
{
  "schema": "multimodal-agent-result-v1",
  "benchmark": "gemma-multimodal-comparison-v1",
  "engine": "candidate-agent-name",
  "load_ms": 1234.5,
  "cases": []
}
```

For spoken cases, `transcript` is the agent's recognized input. The fixed WAVs
are named in `cases.json`; they live in the `cases12` directory passed above.
Timing begins when a text/image request is submitted or when a complete spoken
fixture has reached its endpoint. `first_audio_ms` is when the first playable
output samples become available, not when synthesis finishes.

Score or compare without trusting candidate-provided pass/fail fields:

```bash
.venv/bin/python "Multimodal LLM/benchmark/benchmark_multimodal.py" score candidate.json

.venv/bin/python "Multimodal LLM/benchmark/benchmark_multimodal.py" compare \
  benchmark/results/gemma_modular_full_YYYYMMDD_HHMMSS.json candidate.json \
  --output comparison.md
```

The scorer recomputes correctness from the raw responses and records per-case
differences. Keep temperature and sampling defaults documented in each result;
for a stable estimate, run each generative system three times and report both
the median and the worst run.
