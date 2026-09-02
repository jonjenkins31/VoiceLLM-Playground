# Silero VAD admission model provenance — 2026-08-22

The owned audio-input runtime uses Silero VAD only to decide whether PCM is
speech before enqueueing a Whisper→adapter→Gemma turn. It emits no text and is
not a transcript handoff.

- Upstream: `snakers4/silero-vad`
- License: MIT, copyright Silero Team
- Runtime format: ONNX opset-15, 16 kHz
- Local model: `~/models/gemma-audio-adapter/silero_vad_16k_op15.onnx`
- SHA-256: `b6875a49bacf6d57826a7e0a549d5a05d769ee34405cadcc9ff8b4442544b1f9`
- Local license: `~/models/gemma-audio-adapter/SILERO_VAD_LICENSE.txt`
- License SHA-256: `2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b`

Release settings are a 0.30 speech-opening probability, four positive 30 ms
frames within 180 ms, 750 ms PCM pre-roll, calibrated energy release, and a
450 ms endpoint confirmation. ONNX Runtime executes on CPU with one intra-op
and one inter-op thread, leaving Metal serialized for the audio encoder and
Gemma.

Negative hardware evidence:

- 9.81 s keyboard capture: max probability 0.0537, zero neural turns.
- 19.86 s background-music capture: max probability 0.1407, zero neural turns.
- final 19.86 s XLR soak: max probability 0.0335, 317,760 samples inspected,
  zero neural turns and zero dropped samples.

Positive file evidence:

- paced JFK: max probability 0.9890, seven turns, 10.14% WER, zero drops.
- all 128 native LibriSpeech acceptance WAVs have sufficient sustained
  speech-quality frames to open admission.

