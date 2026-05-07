# PyWhisperCpp CLI

This is a Python CLI implementation for pywhispercpp, providing a comprehensive interface for audio transcription with multiple output formats.

## Features

- **Multiple Output Formats**: Plain text, WebVTT, SubRip, CSV, JSON, LRC karaoke, and segment analysis
- **Real-time Progress**: Shows transcription progress during processing
- **Flexible Model Selection**: Support for all Whisper model sizes
- **Language Detection**: Auto-detect or specify language
- **Translation**: Translate to English (if model supports it)
- **Batch Processing**: Process multiple audio files at once

## Installation

```bash
pip install pywhispercpp soundfile numpy
```

## Usage

### Basic Usage

```bash
# Default: print transcript with timestamps to stdout
python cli.py samples/jfk_moon.wav

# Process multiple files
python cli.py file1.wav file2.wav file3.wav
```

### Output Formats

```bash
# 1. Plain-text transcript (.txt)
python cli.py --output-txt samples/jfk_moon.wav
# → generates samples/jfk_moon.txt

# 2. WebVTT captions (.vtt)
python cli.py --output-vtt samples/jfk_moon.wav
# → generates samples/jfk_moon.vtt

# 3. SubRip subtitles (.srt)
python cli.py --output-srt samples/jfk_moon.wav
# → generates samples/jfk_moon.srt

# 4. Timestamp CSV (.csv)
python cli.py --output-csv samples/jfk_moon.wav
# → generates samples/jfk_moon.csv

# 5. JSON dump (.json)
python cli.py --output-json samples/jfk_moon.wav
# → generates samples/jfk_moon.json

# 6. Karaoke LRC (.lrc)
python cli.py --output-lrc samples/jfk_moon.wav
# → generates samples/jfk_moon.lrc

# 7. Segment analysis report (.score.txt)
python cli.py --output-score samples/jfk_moon.wav
# → generates samples/jfk_moon.score.txt

# 8. All outputs at once
python cli.py \
  --output-txt \
  --output-vtt \
  --output-srt \
  --output-csv \
  --output-json \
  --output-lrc \
  --output-score \
  samples/jfk_moon.wav
```

### Advanced Options

```bash
# Translate to English (if model supports it) and suppress timestamps
python cli.py --translate --no-timestamps samples/jfk_moon.wav

# Use different model
python cli.py --model medium.en samples/jfk_moon.wav

# Specify language
python cli.py --language es samples/spanish_audio.wav

# Use more threads for faster processing
python cli.py --threads 8 samples/jfk_moon.wav

# Disable temperature fallback
python cli.py --no-fallback samples/jfk_moon.wav

# Output to specific directory
python cli.py --output-dir /path/to/output samples/jfk_moon.wav
```

## Command Line Options

```
usage: cli.py [options] file1.wav file2.wav ...

options:
  -h,        --help              show this help message and exit
  -t N,      --threads N         [4      ] number of compute threads (default: 4)
  -l LANG,   --language LANG     [en     ] language code or "auto" (default: en)
  -tr,       --translate         [false  ] translate to English
  --no-fallback                  [false  ] disable temperature fallback
  --no-timestamps                [false  ] suppress timestamps in output
  --diarize                      [false  ] enable stereo diarization (requires stereo input)
  -m MODEL,  --model MODEL       [tiny.en] model name or path (default: tiny.en)
  --output-txt                   [false  ] save .txt transcript
  --output-vtt                   [false  ] save .vtt captions
  --output-srt                   [false  ] save .srt subtitles
  --output-csv                   [false  ] save .csv with timestamps
  --output-json                  [false  ] save .json dump
  --output-lrc                   [false  ] save .lrc karaoke
  --output-score                 [false  ] save segment analysis report
  --output-dir DIR               [       ] directory to save output files
  files                          audio files (wav, flac, mp3, ogg)
```

## Supported Audio Formats

- WAV (.wav)
- FLAC (.flac)
- MP3 (.mp3)
- OGG (.ogg)

## Model Options

Available Whisper models (automatically downloaded if not present):
- `tiny.en` - Fastest, English only
- `base.en` - Small, English only
- `small.en` - Medium, English only
- `medium.en` - Large, English only
- `large` - Largest, multilingual
- And many more variants (multilingual, quantized versions, etc.)

## Output Format Examples

### Plain Text (.txt)
```
We choose to go to the moon in this decade and do the other things, not because they
are easy, but because they are hard.
Because that goal will serve to organize and measure the best of our energies and skills.
```

### WebVTT (.vtt)
```
WEBVTT

00:00:00.000 --> 00:00:00.548
We choose to go to the moon in this decade and do the other things, not because they

00:00:00.548 --> 00:00:00.902
are easy, but because they are hard.
```

### SubRip (.srt)
```
1
00:00:00.000 --> 00:00:00.548
We choose to go to the moon in this decade and do the other things, not because they

2
00:00:00.548 --> 00:00:00.902
are easy, but because they are hard.
```

### CSV (.csv)
```csv
start,end,text
0,548,"We choose to go to the moon in this decade and do the other things, not because they"
548,902,"are easy, but because they are hard."
```

### JSON (.json)
```json
[
  {
    "t0": 0,
    "t1": 548,
    "text": "We choose to go to the moon in this decade and do the other things, not because they"
  },
  {
    "t0": 548,
    "t1": 902,
    "text": "are easy, but because they are hard."
  }
]
```

### LRC Karaoke (.lrc)
```
[by:pywhispercpp]
[00:00.00]We choose to go to the moon in this decade and do the other things, not because they
[00:00.55]are easy, but because they are hard.
```

### Segment Analysis (.score.txt)
```
# Token-level scores not available in current pywhispercpp version
# Segment-level information available:
# Segment 1: [0ms - 548ms] We choose to go to the moon in this decade and do the other things, not because they
# Segment 2: [548ms - 902ms] are easy, but because they are hard.
```

## Performance Tips

1. **Use appropriate model size**: `tiny.en` for speed, `medium.en` for accuracy
2. **Adjust thread count**: More threads = faster processing (up to CPU core count)
3. **Batch processing**: Process multiple files at once for efficiency
4. **Output directory**: Use `--output-dir` to organize outputs

## Error Handling

The CLI provides informative error messages for:
- Invalid audio files
- Unsupported formats
- Model loading issues
- Transcription failures

## Dependencies

- `pywhispercpp` - Core transcription library
- `soundfile` - Audio file reading
- `numpy` - Numerical operations
