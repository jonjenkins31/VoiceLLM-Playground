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
