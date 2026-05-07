# PyWisperCpp

Python demos for local speech-to-text with `pywhispercpp`, realtime microphone input, VAD, GUI transcription, and a few local assistant/TTS experiments.

## Requirements

- Python 3.11
- `pip`
- A working microphone for realtime scripts
- macOS

Install the macOS system tools used by this project:

```bash
xcode-select --install
brew install portaudio ffmpeg cmake ninja
```

- `portaudio` is used by microphone/audio packages like `sounddevice` and `PyAudio`.
- `ffmpeg` is used for MP3 and other non-WAV audio formats.
- `cmake` and `ninja` are included for general native build support, but the normal setup uses the prebuilt `pywhispercpp` package.

## macOS Performance Notes

`portaudio` and `ffmpeg` are important, but they are not the main speed boost for transcription. They handle audio input and audio decoding.

This project uses the normal `pywhispercpp` package from `requirements.txt`; no custom wheel or source build is required:

```bash
python -m pip install -r requirements.txt
```

On Apple Silicon, smaller quantized models such as `base.en`, `small.en`, or `medium.en-q5_0` are usually the best realtime choices. Larger models are more accurate but slower.

## Create a Python 3.11 Virtual Environment

From the project root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Check that Python 3.11 is active:

```bash
python --version
which python
```

You should see a Python 3.11.x version and a path ending in `.venv/bin/python`.

When running scripts, use the venv interpreter:

```bash
python pywhispercpp_examples/live_transcription/live_speechrecognition_pywhispercpp.py
```

or:

```bash
.venv/bin/python pywhispercpp_examples/live_transcription/live_speechrecognition_pywhispercpp.py
```

Do not run scripts with `/opt/homebrew/bin/python3` after activating the venv. That explicitly bypasses `.venv`, so packages like `numpy` will not be found unless they are also installed globally.

## Run Examples

Transcribe the JFK sample with `pywhispercpp`:

```bash
python pywhispercpp_examples/file_transcription/simple_file_transcription_demo.py
```

Run the file transcription GUI:

```bash
python pywhispercpp_examples/gui/gui_file_transcriber.py
```

Run realtime microphone transcription:

```bash
python pywhispercpp_examples/live_transcription/live_pywhispercpp_vad_microphone.py
```

If you need to pick a microphone device, list devices with:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

Then pass the device id:

```bash
python pywhispercpp_examples/live_transcription/live_pywhispercpp_vad_microphone.py
```

Run the PySide live transcription demo:

```bash
python pywhispercpp_examples/live_transcription/gui_live_vad_transcription.py
```

## pywhispercpp Example Mirrors

The `pywhispercpp_examples/` folder contains Python mirrors of useful `whisper.cpp` examples. These use the normal `pywhispercpp` package from `requirements.txt`; they do not require a custom wheel or source build.

These files are designed for the IDE play button. Change the variables at the top of the file, then run the file directly.

List microphone devices:

```bash
python pywhispercpp_examples/devices.py
```

CLI file transcription, similar to `whisper.cpp/examples/cli`:

```bash
python pywhispercpp_examples/cli.py
```

Realtime microphone stream, similar to `whisper.cpp/examples/stream`:

```bash
python pywhispercpp_examples/stream.py
```

Wake-word command loop, similar to `whisper.cpp/examples/command`:

```bash
python pywhispercpp_examples/command.py
```

Continuous voice listener for LM Studio:

```bash
python pywhispercpp_examples/llm_listener/continuous_lmstudio_command_listener.py
```

Benchmark a file against a reference transcript:

```bash
python pywhispercpp_examples/benchmark.py
```

## Models

`pywhispercpp` accepts model names such as:

- `tiny.en`
- `base.en`
- `small.en`
- `medium.en`
- `large-v3-turbo`

The first run may download the selected model. Smaller models are faster; larger models are more accurate.

## Optional Local Assistant Scripts

The scripts in `pywhispercpp_examples/local_assistant/` use extra local services:

- `pywhispercpp_examples/local_assistant/assistant_ollama_kokoro_tts.py` expects Ollama running at `http://localhost:11434`.
- `pywhispercpp_examples/local_assistant/assistant_lmstudio_kokoro_tts.py` expects LM Studio or a compatible local API.
- Kokoro TTS scripts use `kokoro`, `sounddevice`, `scipy`, and PySide6.

If Apple Silicon/MPS causes TTS issues, try:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python pywhispercpp_examples/local_assistant/assistant_ollama_kokoro_tts.py
```

## Project Layout

- `pywhispercpp_examples/`: clean Python mirrors of useful `whisper.cpp` examples.
- `pywhispercpp_examples/file_transcription/`: older file transcription experiments.
- `pywhispercpp_examples/live_transcription/`: live continuous, segmented, GUI, and windowed STT experiments.
- `pywhispercpp_examples/command_stt/`: command-style STT experiments.
- `pywhispercpp_examples/llm_listener/`: continuous listener that sends directed commands to LM Studio.
- `pywhispercpp_examples/gui/`: GUI file transcription experiments.
- `pywhispercpp_examples/benchmarks/`: benchmark and transcript comparison experiments.
- `pywhispercpp_examples/local_assistant/`: Ollama, LM Studio, and Kokoro local assistant demos.
- `pywhispercpp_examples/archived_duplicates/`: exact duplicate or empty placeholder files kept for history.
- `docs/`: notes and longer demo documentation.
- `samples/`: shared sample audio and reference transcripts.

## Troubleshooting

- If `sounddevice` or `pyaudio` fails to install, install PortAudio first.
- On macOS, allow Terminal or your IDE to access the microphone in System Settings > Privacy & Security > Microphone.
- If MP3 files do not load, install `ffmpeg`.
- If realtime transcription is slow, try a smaller model like `base.en` or `tiny.en`.
- If a model download fails, check your internet connection and rerun the script.
