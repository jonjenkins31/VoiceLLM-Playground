# FasterWhisper

Faster-Whisper mirrors for the current `PywisperCpp/pywhispercpp_examples` experiments. The goal is to compare realtime behavior without changing the rest of the assistant pipeline.

## Setup

Install the shared project requirements, or just this folder's requirements:

```bash
python -m pip install -r requirements.txt
python -m pip install -r FasterWhisper/requirements.txt
```

On Mac M-series, the examples default to:

- `compute_type="int8_float16"`
- `vad_filter=True` for file/batch transcription
- `distil-large-v3` for the accurate pass
- `base.en` for the fast realtime wake/listener pass

If CTranslate2 rejects `int8_float16` on your machine, the shared helper automatically falls back to `"int8"` and then `"float32"`. You can still change the script's `COMPUTE_TYPE` or `STT_COMPUTE_TYPE` setting to force a specific mode.

## Examples

Live microphone transcription:

```bash
python FasterWhisper/faster_whisper_examples/live_transcription/live_faster_whisper_vad_microphone.py
```

Dry-run LLM listener that detects directed commands but does not call an LLM:

```bash
python FasterWhisper/faster_whisper_examples/llm_listener/continuous_faster_whisper_command_listener.py
```

Local voice assistant with Faster-Whisper STT, local llama.cpp LLM, and Kokoro TTS:

```bash
python FasterWhisper/faster_whisper_examples/local_assistant/voice_faster_whisper_assistant.py
```

Benchmark Faster-Whisper against pywhispercpp on the JFK sample:

```bash
python FasterWhisper/faster_whisper_examples/benchmarks/compare_pywhispercpp_faster_whisper.py
```

Benchmark the voice pipeline, using sample audio with Faster-Whisper STT and llama.cpp response generation:

```bash
python FasterWhisper/faster_whisper_examples/benchmarks/bench_faster_whisper_llamacpp_pipeline.py
```

Benchmark realtime-ish STT chunks between pywhispercpp and Faster-Whisper:

```bash
python FasterWhisper/faster_whisper_examples/benchmarks/compare_realtime_stt_chunks.py
```

The benchmark writes transcripts under `FasterWhisper/outputs/benchmarks/` and reports:

- elapsed seconds
- realtime factor
- approximate transcript tokens per second
- WER when the reference transcript exists

## Notes

`BatchedInferencePipeline` is used by default in the benchmark because it is the better Faster-Whisper path for offline batch work. The live examples intentionally avoid `vad_filter=True` inside model transcription because WebRTC VAD has already produced short phrase clips.
