# MockingAgent Voice Examples

MockingAgent is a local voice AI playground. The repository collects speech to
text, text to speech, and local LLM examples, then ties the strongest pieces
together into two runnable voice applications:

- `voice_assistant.py`: wake-word, half-duplex assistant flow.
- `voice_chat.py`: continuous, full-duplex voice chat flow with echo
  cancellation and barge-in.

The code is intended for experimentation on a local machine with a microphone,
speakers, and local model files. It is not packaged as a production service yet.

## Objectives

- Compare local STT backends and microphone/VAD strategies.
- Test Kokoro TTS streaming behavior in small local demos and larger voice apps.
- Test local LLM chat backends through `llama-cpp-python` and Apple MLX demos.
- Keep reference code organized so working ideas can graduate into the two main
  voice applications.
- Preserve two different interaction models:
  - `voice_assistant.py` for command-style assistant use.
  - `voice_chat.py` for continuous conversational voice chat.

## Repository Map

| Path | Purpose |
| --- | --- |
| `voice_assistant.py` | Main wake-word assistant. Uses VAD, two-pass STT, local LLM chat, and Kokoro TTS. The mic is paused while TTS plays. |
| `voice_chat.py` | Main continuous voice chat testbed. Uses full-duplex audio, Speex AEC through `pyaec`, VAD, two-pass STT, local LLM chat, streamed Kokoro TTS, and barge-in. |
| `PywisperCpp/` | PyWhisperCpp STT examples, live microphone demos, command listeners, and local assistant experiments. |
| `FasterWhisper/` | Faster Whisper examples and comparison benchmarks. |
| `kokoro_tts/` | Kokoro TTS node/demo code and its test suite. |
| `ollamacpp/` | Local LLM chat examples for llama.cpp and MLX. |
| `00_REFERENCES/` | Imported and historical reference material for STT, TTS, and voice LLM experiments. |

## Main Apps

### `voice_assistant.py`

This is the simpler assistant-style app:

- Listens for wake phrases such as `ok jaeger`, `hey yeager`, and variants.
- Uses fast STT for wake detection and accurate STT for the actual command.
- Sends the command to a local llama.cpp model.
- Speaks the reply with Kokoro.
- Pauses microphone capture during TTS to avoid hearing itself.
- Opens a short follow-up window after each reply.

Run:

```bash
./.venv/bin/python voice_assistant.py
```

### `voice_chat.py`

This is the continuous full-duplex chat testbed:

- No wake word. It listens continuously.
- Uses fast STT to finalize phrases and accurate STT before sending text to the
  LLM.
- Keeps the same simple local conversation loop as `voice_assistant.py`.
- Uses `sounddevice.Stream` in full duplex mode.
- Uses `pyaec` Speex acoustic echo cancellation so the mic can stay live while
  TTS is playing.
- Streams Kokoro TTS through the same audio callback.
- Supports barge-in: if the user speaks while TTS is playing, playback is cut.

Run:

```bash
./.venv/bin/python voice_chat.py
```

## Setup

Create and activate a virtual environment, then install the root requirements:

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

The main apps expect the local LLM path configured in the source files:

```text
/Users/jonathanjenkins/.lmstudio/models/lmstudio-community/gemma-4-26B-A4B-it-GGUF/gemma-4-26B-A4B-it-Q4_K_M.gguf
```

If your model is elsewhere, update `LLM_MODEL_PATH` in the app you are running.

## Key Tests

Run these checks before testing live microphone behavior:

```bash
./.venv/bin/python -m py_compile voice_assistant.py voice_chat.py
./.venv/bin/python -c "import voice_assistant, voice_chat; print('voice modules import ok')"
./.venv/bin/python -m pip check
./.venv/bin/python -m pytest kokoro_tts/tests
```

For live system validation:

1. Run `voice_assistant.py`.
2. Confirm wake phrases are detected.
3. Confirm the command is re-transcribed by the accurate STT model.
4. Confirm the LLM reply is spoken by Kokoro.
5. Confirm TTS does not feed back into the mic while the assistant speaks.
6. Run `voice_chat.py`.
7. Speak without a wake word and confirm continuous phrase detection.
8. Speak during TTS playback and confirm barge-in stops the reply.
9. Confirm the next utterance is processed as a new conversational turn.

## Current Validation Status

The following checks have been run successfully in the project venv:

```bash
./.venv/bin/python -m py_compile voice_assistant.py voice_chat.py ollamacpp/chat_llama.py ollamacpp/chat_mlx.py kokoro_tts/minimal_demo.py kokoro_tts/cli.py
./.venv/bin/python -c "import voice_assistant, voice_chat; print('voice modules import ok')"
./.venv/bin/python -m pip check
./.venv/bin/python -m pytest kokoro_tts/tests
./.venv/bin/python -c "import sounddevice as sd; print(sd.query_devices())"
./.venv/bin/python -c "import time, voice_chat; a=voice_chat.AudioIO(); a.__enter__(); time.sleep(0.3); a.__exit__(None, None, None); print('AudioIO smoke ok')"
```

Observed test result: `kokoro_tts/tests` passed with 46 tests, 1 skipped test,
and 2 warnings.

The live apps still need end-to-end spoken validation with real microphone
input, speaker output, STT models, TTS generation, and LLM runtime loaded
together.

## Notes

- `voice_chat.py` intentionally avoids the advanced agent/tool layer so STT,
  TTS, AEC, and full-duplex behavior can be tested in isolation.
- `voice_chat.py` depends on a full-duplex audio device that supports 16 kHz
  `int16` input and output with low-latency callbacks.
- `pyaec` is currently required for the full-duplex echo cancellation path.
