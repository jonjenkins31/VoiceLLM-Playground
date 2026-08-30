# MiniCPM-o Qwen vs Gemma backbone benchmark

Generated: 2026-08-20T20:39:15-07:00
Identical input: `/Users/jonathanjenkins/GITHUB/VoiceLLM-Playground/Omni Model/Minicpm 4.5o /assets/question.wav`; expected answer keyword: `Paris`.

A speed number is not a win unless the capability columns also pass.
The original is Q8 (~8.1 GB); the Gemma hybrid is Q4 (~5 GB), so raw
latency is not a precision-matched architecture comparison.

## Forced-response simplex

| Model | Usable | Paris | Voice | Load s | Audio prefill s | Decode s | First WAV s | Peak MB | Rep. | Output |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|

## Native full-duplex selftest

| Model | SPEAK | Paris | Frames | Median decision ms | p95 ms | Wall s | Output |
|---|---:|---:|---:|---:|---:|---:|---|
| original | yes | yes | 15 | 250 | 458 | 50.29 | The capital of France is Paris. [listen] 440ms |
| hybrid | yes | no | 15 | 736 | 1514 | 32.66 | �� <unit>� ��� � � <unit> � �� � <unit>� � �� � <unit>� �� � <unit> � �… |

## Component interpretation

- Vision resolves to the same MiniCPM-o F16 file in both roots.
- Audio uses the same Whisper tower, but the hybrid GGUF has a trained 4096→2560 final projector.
- TTS uses the same MiniCPM-o stack, but hybrid hidden states are not yet semantically aligned and its native loader still has 4096 assumptions.
- Therefore text correctness and speech validity must be closed before comparing conversational quality.

Raw JSON and per-run engine logs: `/Users/jonathanjenkins/GITHUB/VoiceLLM-Playground/Omni Model/gemma-backbone/benchmark-results/20260820-203752`
