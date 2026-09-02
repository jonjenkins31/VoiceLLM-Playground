# Jaeger native speech-output plan

## Decision

Build the first owned Gemma speech output against MiniCPM-o 4.5's already
working Talker + Token2Wav stack.  Kokoro remains a perceptual/latency baseline,
not a runtime dependency.  Qwen3-TTS-12Hz remains the leading second-generation
codec candidate, but it does not displace the native Metal path until its
decoder is measured on this M1 Max.

The invariant is no text handoff:

```
Gemma normalized hidden states (2560)
    -> one causal speech-condition adapter (voice + performance controls)
    -> MiniCPM Talker (frozen initially)
    -> semantic audio tokens
    -> Token2Wav (Metal)
    -> cancellable 24 kHz PCM chunks
```

Text tokens may still be decoded for the terminal/log, but audio generation
does not wait for or consume that string.

## Why the earlier width surgery was insufficient

The native MiniCPM condition is:

```
emb_text(qwen_token_id) + normalize(projector(qwen_hidden_state))
```

Gemma and Qwen do not share token ids or hidden-state geometry.  A 2560->4096
matrix only addresses shape.  The new adapter predicts the complete 768-wide
condition and therefore replaces both Qwen-specific branches at one seam.

## Training sequence

1. Teacher distillation: run diverse sentences through working MiniCPM and save
   its exact 768-wide condition dumps. Teacher-force the same sentence through
   Gemma, normalize the 2560-wide final states, align tokenizations by character
   overlap, and train cosine + Huber reconstruction loss.
2. Frozen-decoder validation: inject predicted conditions into the unchanged
   Talker/Token2Wav path. Score synthesized-speech WER and speaker similarity;
   never use teacher-forced text logits as the quality result.
3. Audio-token tuning: with Talker frozen, optimize the adapter against the
   teacher audio-token sequence. Then unfreeze only the smallest necessary
   Talker input block if reconstruction plateaus.
4. Control: condition the same adapter with a continuous Soul vector plus
   emotion, intensity, pace, energy, and delivery controls. Contrastive pairs
   must change requested prosody while preserving words and speaker identity.
5. Duplex integration: feed each generated Gemma state into the adapter as it
   appears; begin vocoding on the first safe chunk; cancellation is keyed by
   generation id and must stop queued and playing PCM.

## Voice design and cloning

- Clone: encode a short reference into a reusable Soul embedding. No reference
  audio is reprocessed on every utterance.
- Design: expose continuous interpretable controls (pitch center/range,
  resonance/formant scale, breathiness, roughness, speaking rate, energy, age
  tendency, accent/style embeddings). Presets are vectors, not hard-coded
  speakers, so interpolation creates new voices without impersonating a source.
- Performance: emotion and delivery are independent of identity. Changing
  happy->sad must not cause speaker drift.
- Qwen3-TTS VoiceDesign can author training references and evaluation cases,
  but the deployed agent remains Gemma -> owned adapter -> audio decoder.

## Measured starting point on this machine

On 2026-08-22 the native MiniCPM Q8 reference answered the Paris prompt and
generated three readable 24 kHz chunks (2.64 s total). Load was 3.48 s, audio
prefill 0.81 s, LLM decode 0.34 s, first WAV 2.07 s, and full inference 4.43 s.
Metal Whisper base.en transcribed the synthesized waveform exactly as
"The capital of France is Paris." (0 WER for this smoke case). This proves the
donor path is intelligible, not that it meets the eventual latency gate.

The Gemma MLX production export exposes one normalized 2560-wide state per
generated token without another backbone pass. On the same sentence, Gemma and
Qwen each produced seven visible tokens, giving the first exact distillation
pair. General collection still aligns by character spans rather than assuming
token counts match.

## Acceptance gates

| Gate | v1 target | Stretch |
|---|---:|---:|
| First playable PCM after first safe text/hidden chunk | <= 500 ms | <= 250 ms |
| Steady-state output RTF on M1 Max | <= 0.70 | <= 0.40 |
| Synthesized-speech WER, clean held-out English | <= 5% | <= 3% |
| Speaker similarity vs reference | no worse than MiniCPM donor | improve |
| Underruns / duplicated chunks / dropped chunks | 0 | 0 |
| Barge-in: cancellation to silence | <= 150 ms | <= 80 ms |
| Emotion/style direction accuracy | >= 80% | >= 90% |
| Content preservation while changing style | <= 1 absolute WER point loss | none |
| Resident memory with input + Gemma + output | < 26.8 GB Metal budget | < 22 GB |

## Candidate disposition

- MiniCPM Talker + Token2Wav: selected v1 donor. It already implements the
  hidden-state seam and has a functioning Metal runtime locally.
- Qwen3-TTS-12Hz: preferred research target for a later decoder swap. Apache-2,
  low-rate codec, cloning, and VoiceDesign are attractive; the official Python
  API currently describes its non-streaming input path as simulated rather
  than true incremental generation, and official examples target CUDA.
- CosyVoice3: useful Apache-2 teacher/control reference, but no stronger local
  Apple deployment path than the CosyVoice2-derived stack already present.
- Fish Speech S2: rejected as the production base because of its research
  license, 4B+400M footprint, and H200-oriented latency claims.

Primary references:

- https://github.com/OpenBMB/MiniCPM-o
- https://github.com/OpenBMB/MiniCPM-o-Demo
- https://github.com/QwenLM/Qwen3-TTS
- https://github.com/FunAudioLLM/CosyVoice
- https://github.com/fishaudio/fish-speech
