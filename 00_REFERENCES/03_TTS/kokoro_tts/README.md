# kokoro_tts_node

`kokoro_tts_node` is a reusable Kokoro TTS package with a Jaeger-compatible node wrapper. Apps can import the engine directly for synthesis, import the node for lifecycle/transport behavior, or use `cli.py` for diagnostics.

## Layout

```text
kokoro_tts_node/
├── kokoro_tts_node/
│   ├── __init__.py
│   ├── engine.py
│   ├── plugin.py
│   ├── node.py
│   ├── audio.py
│   └── config.py
├── config/
│   └── default.yaml
├── tests/
│   ├── test_contract.py
│   ├── test_engine.py
│   ├── test_inference.py
│   └── test_transport.py
├── cli.py
├── pyproject.toml
└── README.md
```

## Public API

Use `KokoroEngine` when an app only needs speech synthesis:

```python
from kokoro_tts_node import KokoroEngine, KokoroTTSConfig
from kokoro_tts_node.audio import pcm_float_to_int16, pcm_to_wav

config = KokoroTTSConfig(device="auto", voice="af_heart")
engine = KokoroEngine(config)
ok, detail = engine.load()
if not ok:
    raise RuntimeError(detail)

result = engine.synthesize("hello from kokoro")
if result is None:
    raise RuntimeError("no audio generated")

pcm = pcm_float_to_int16(result.pcm)
pcm_to_wav(pcm.tobytes(), "hello.wav", result.sample_rate)
```

Use `KokoroTTSNode` when an app wants node lifecycle, events, UDP output, local playback diagnostics, and healthchecks:

```python
from kokoro_tts_node import KokoroTTSConfig, KokoroTTSNode

node = KokoroTTSNode(KokoroTTSConfig(device="auto"))
await node.on_start(boot_profile="abbreviated")
result = node.synthesize("hello from a host app")
health = await node.healthcheck()
await node.on_stop()
```

The package deliberately keeps the CLI outside the core package. Treat `cli.py` as a consumer of the public API, not as the API itself.

## CLI

```bash
python cli.py contract
python cli.py speak "hello i am jaeger"
python cli.py speak "hello" --output test.wav
python cli.py speak "hello" --local
python cli.py speak "hello" --local --playback-tail-ms 600
python cli.py devices
python cli.py healthcheck
python cli.py run
python cli.py test
```

## What each command exercises

- `contract`: plugin and node metadata only, no model load
- `speak`: local Kokoro inference without ZMQ/UDP transport
- `speak --output`: writes a WAV file; best proof that synthesis works
- `speak --local`: sends generated audio to the default `sounddevice` output
- `devices`: lists local audio devices and the default input/output indexes
- `healthcheck`: model load and health snapshot without network transport
- `run`: full Jaeger node loop with ZMQ + UDP
- `test`: local pytest suite

## Install

```bash
./setup_venv.sh
source .venv/bin/activate
```

Manual setup is also fine:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
```

## Verifying Audio

Start with a WAV file so speaker configuration is not part of the test:

```bash
.venv/bin/python cli.py speak "kokoro synthesis check" --output test.wav
```

If the WAV exists and contains speech, the model path is working. Then test the local speaker:

```bash
.venv/bin/python cli.py devices
.venv/bin/python cli.py speak "kokoro speaker check" --local
```

If the end of an utterance is clipped on macOS, increase the output drain tail:

```bash
.venv/bin/python cli.py speak "kokoro speaker check" --local --playback-tail-ms 600
```

The local speaker path reports that audio was generated and sent to the selected output device. It cannot prove your speakers were audible, because mute state, hardware volume, headphones, and OS routing are outside Python's visibility.

If `devices` reports `default input/output: [-1, -1]` or no default output device, local playback will fail until macOS/PortAudio exposes an output. WAV output can still work in that state.

## Config

The default runtime config lives in [`config/default.yaml`](./config/default.yaml). It matches the Jaeger instance shape and is parsed directly by the CLI:

```yaml
plugin: jaeger.tts.kokoro
instances:
  - id: tts_kokoro
    host: jetson
    model: kokoro-v1
    engine: kokoro
    repo_id: hexgrad/Kokoro-82M
    hf_local_files_only: false
    voice: af_heart
    sample_rate: 24000
    device: auto
    normalize_text: true
    chunk_size: 4096
    playback_tail_silence_ms: 300
```

## Notes

- The default backend uses `kokoro.KPipeline`.
- `device=auto` prefers MPS, then CUDA, then CPU when PyTorch reports availability.
- `repo_id` defaults to `hexgrad/Kokoro-82M` to avoid Kokoro's implicit repo warning.
- Model files are cached by Hugging Face under `~/.cache/huggingface/hub` by default. Each new CLI process reloads the model into memory, but it should not redownload files once cached.
- Set `HF_TOKEN` in your shell to avoid anonymous Hugging Face rate-limit warnings:

  ```bash
  export HF_TOKEN="your_huggingface_token"
  ```

- After the model is cached, set `hf_local_files_only: true` in config if you want startup to use only local files and fail rather than contacting Hugging Face.
- `playback_local` controls `sounddevice` playback when the node is running from config.
- Local playback uses full-utterance synthesis before opening the output device. UDP node output still streams chunks.
- Local playback appends `playback_tail_silence_ms` of silence before closing the output stream. Increase this if CoreAudio clips the end of an utterance.
- `normalize_text` trims repeated whitespace and adds terminal punctuation to short/plain utterances like `hello`, which makes Kokoro's G2P path more consistent.
