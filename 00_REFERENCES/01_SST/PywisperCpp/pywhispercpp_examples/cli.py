"""File transcription example for pywhispercpp.

Purpose:
    Transcribe one or more existing audio/video files from disk using the
    standard pywhispercpp package. This mirrors the useful parts of the
    whisper.cpp CLI example, but it is designed to be launched with the IDE
    play button instead of command-line arguments.

How to use:
    1. Edit the configuration variables below this header.
    2. Press the IDE play button, or run: python pywhispercpp_examples/cli.py
    3. Read the transcript in the terminal and optional files in OUTPUT_DIR.

Best for:
    One-shot file transcription, generating TXT/SRT/VTT/CSV transcript files,
    and quick smoke tests against sample audio.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pywhispercpp_examples.common import build_model, segments_text, write_outputs


# Edit these settings, then press the IDE play button.
MEDIA_FILES = [
    Path("samples/jfk_moon.wav"),
]
MODEL = "base.en"
LANGUAGE = "en"
THREADS = None
TRANSLATE = False
PRINT_TIMESTAMPS = False

# Choose any of: "txt", "srt", "vtt", "csv". Leave empty to only print text.
OUTPUT_FORMATS = ["txt"]
OUTPUT_DIR = Path("outputs")


def main() -> None:
    model = build_model(
        MODEL,
        language=LANGUAGE,
        n_threads=THREADS,
        translate=TRANSLATE,
        print_timestamps=PRINT_TIMESTAMPS,
    )

    for media in MEDIA_FILES:
        media_path = Path(media)
        print(f"\n==> {media_path}")
        segments = model.transcribe(str(media_path))
        print(segments_text(segments))

        if OUTPUT_FORMATS:
            output_base = OUTPUT_DIR / media_path.stem
            for path in write_outputs(segments, output_base, OUTPUT_FORMATS):
                print(f"wrote {path}")


if __name__ == "__main__":
    main()
