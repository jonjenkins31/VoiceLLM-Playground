"""
File Transcription Example using pywhispercpp

This script demonstrates how to transcribe an audio file using the pywhispercpp library.
It supports command-line arguments for input and output files, and prints timing information.

Usage Example:
    python file_transcribe.py --input samples/jfk_moon.wav --model medium.en --output transcript.txt

- The --input argument is required and should point to your audio file (e.g., WAV format).
- The --model argument is optional (default: medium.en).
- The --output argument is optional; if provided, the transcript will be saved to this file.
"""
import os
import time
import argparse
from pywhispercpp.model import Model

# === Default Paths Section ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = "medium.en"

def _find_default_sample() -> str:
    """This folder has no samples/ of its own — the wavs live in the sibling
    demo trees. Search the known homes so the no-argument run just works, and
    if none exist, say WHERE we looked instead of tracebacking on a path the
    user never chose."""
    candidates = [
        os.path.join(BASE_DIR, "samples", "jfk_moon.wav"),
        os.path.join(BASE_DIR, "..", "..", "PywisperCpp", "samples", "jfk_moon.wav"),
        os.path.join(BASE_DIR, "..", "..", "PywisperCpp", "samples", "jfk_moon_full.wav"),
        os.path.join(BASE_DIR, "..", "samples", "jfk_moon_full.wav"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    raise SystemExit(
        "no sample audio found — pass one with --input. Looked in:\n  "
        + "\n  ".join(os.path.abspath(c) for c in candidates))

DEFAULT_AUDIO_FILE = None   # resolved lazily so --input never triggers the search

def transcribe_file(model_path: str, audio_path: str) -> str:
    """
    Transcribe an audio file using the specified Whisper model.

    Args:
        model_path (str): The name or path of the Whisper model to use (e.g., 'medium.en').
        audio_path (str): Path to the audio file to transcribe.

    Returns:
        str: The transcription as a string.
    """
    model = Model(model_path)
    result = model.transcribe(audio_path)
    if isinstance(result, str):
        return result.strip()
    else:
        return " ".join(seg.text.strip() for seg in result)

def main():
    parser = argparse.ArgumentParser(description="Transcribe an audio file using pywhispercpp.")
    parser.add_argument(
        "-m", "--model", default=DEFAULT_MODEL, help=f"Whisper model to use (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "-i", "--input", default=None,
        help="Path to input audio file (default: first JFK sample found in the demo tree)"
    )
    parser.add_argument(
        "-o", "--output", default=None, help="Optional path to save the transcript as a text file"
    )
    args = parser.parse_args()

    audio_path = os.path.abspath(args.input) if args.input else _find_default_sample()
    model_path = args.model
    output_path = args.output if args.output else None

    print(f"\nTranscribing file: {audio_path}")
    print(f"Using model: {model_path}\n")
    start_time = time.time()
    transcript = transcribe_file(model_path, audio_path)
    elapsed = time.time() - start_time

    print(f"Transcription completed in {elapsed:.2f} seconds\n")
    print("Transcript:\n")
    print(transcript)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(transcript)
        print(f"\nTranscript saved to: {output_path}")

if __name__ == "__main__":
    main() 