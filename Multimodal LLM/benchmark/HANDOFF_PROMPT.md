# Prompt for the comparison agent

Use the exact benchmark in this directory to compare your multimodal agent
against Gemma Multimodal. Do not change `cases.json`, generated assets, answer
aliases, or timing boundaries.

1. Read `README.md`, `cases.json`, and `benchmark_packet.json`.
2. Run every case your agent supports using the exact text, PNG, and WAV input.
3. Start `total_ms` and `first_audio_ms` when the request is submitted. For a
   spoken case, start at the fixture's completed endpoint—not at WAV playback
   start. `first_audio_ms` ends when the first playable output samples exist.
4. Put unsupported or failed cases in the result with a non-null `error`; do
   not omit them.
5. Store the raw recognized input in `transcript` for spoken cases.
6. Produce one `multimodal-agent-result-v1` JSON file following the contract in
   `README.md`. Do not supply your own correctness score; the shared scorer
   computes it from raw responses.
7. Compare your file with the supplied Gemma modular baseline:

```bash
.venv/bin/python "Multimodal LLM/benchmark/benchmark_multimodal.py" compare \
  "Multimodal LLM/benchmark/results/gemma_modular_full_20260902_150308.json" \
  /path/to/your_candidate.json --output /path/to/comparison.md
```

Report accuracy first. Use latency as a tie-breaker only when the two systems
differ by no more than one correct case. Also report runtime errors, spoken
WER, audio-output coverage, model-load time, and every per-case disagreement.
Document model precision, sampling settings, hardware, and whether output audio
was synthesized or merely declared. If possible, run three repetitions and
report median plus worst-run accuracy.
