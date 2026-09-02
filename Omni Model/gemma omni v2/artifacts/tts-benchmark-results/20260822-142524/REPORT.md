# MiniCPM-o Qwen vs Gemma backbone benchmark

Generated: 2026-08-22T14:25:33-07:00
Identical input: `/Users/jonathanjenkins/GITHUB/VoiceLLM-Playground/Omni Model/Minicpm 4.5o /assets/question.wav`; expected answer keyword: `Paris`.

A speed number is not a win unless the capability columns also pass.
The original is Q8 (~8.1 GB); the Gemma hybrid is Q4 (~5 GB), so raw
latency is not a precision-matched architecture comparison.

## Forced-response simplex

| Model | Usable | Paris | Voice | Load s | Audio prefill s | Decode s | First WAV s | Peak MB | Rep. | Output |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| original | yes | yes | yes | 3.48 | 0.81 | 0.34 | 2.07 | 12490 | 0.00 | The capital of France is Paris. |

## Component interpretation

- Vision resolves to the same MiniCPM-o F16 file in both roots.
- Audio uses the same Whisper tower, but the hybrid GGUF has a trained 4096→2560 final projector.
- TTS uses the same MiniCPM-o stack, but hybrid hidden states are not yet semantically aligned and its native loader still has 4096 assumptions.
- The hybrid model root also lacks the original `token2wav-gguf` vocoder directory; link/copy it before scoring synthesized voice.
- Therefore text correctness and speech validity must be closed before comparing conversational quality.

Raw JSON and per-run engine logs: `/Users/jonathanjenkins/GITHUB/VoiceLLM-Playground/Omni Model/gemma-backbone/tts-benchmark-results/20260822-142524`
