"""JFK sample benchmark using pywhispercpp.

Purpose:
    Transcribe a known JFK speech sample with pywhispercpp, measure elapsed
    time, compute word error rate against a reference transcript, and save a
    transcript report.

How to use:
    Edit MODEL_NAME, AUDIO_FILE, REFERENCE_FILE, or OUTPUT_FILE below, then
    press the IDE play button.

Best for:
    Comparing pywhispercpp model quality and speed on a repeatable sample.
"""

import os
import time
from datetime import timedelta
from pathlib import Path

from pywhispercpp.model import Model
from jiwer import wer
import re

# === Utilities ===
def format_time(seconds: float) -> str:
    return str(timedelta(seconds=int(seconds)))

def clean_transcript(text: str) -> str:
    # Remove tags like [applause], (laughter), etc.
    text = re.sub(r"\[.*?\]|\(.*?\)", "", text)
    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)
    return text.lower().strip()

# === Paths ===
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_ROOT / "samples"
AUDIO_FILE = SAMPLES_DIR / "jfk_moon_full.wav"
REFERENCE_FILE = SAMPLES_DIR / "jfk_moon_full.txt"
MODEL_NAME = "medium.en" # Change to "large-v3" or "medium.en
OUTPUT_FILE = SAMPLES_DIR / f"jfk_moon_full__{MODEL_NAME.replace('.', '')}_transcript.txt"

# === Check Files ===
if not os.path.exists(AUDIO_FILE):
    raise FileNotFoundError(f"Audio file not found: {AUDIO_FILE}")
if not os.path.exists(REFERENCE_FILE):
    raise FileNotFoundError(f"Reference transcript not found: {REFERENCE_FILE}")

# === Load Reference Transcript ===
with open(REFERENCE_FILE, encoding="utf-8") as f:
    reference_text = f.read().strip()

# === Load Model ===
print(f"🔧 Loading Whisper.cpp model: {MODEL_NAME}")
model = Model(MODEL_NAME)

# === Transcribe ===
print(f"🎧 Transcribing: {AUDIO_FILE}")
start_time = time.time()
result = model.transcribe(str(AUDIO_FILE))
elapsed = time.time() - start_time

# === Extract and Format Transcript ===
if isinstance(result, str):
    raw_generated = result.strip()
    formatted_text = raw_generated
elif isinstance(result, list):
    raw_generated = " ".join(seg.text.strip() for seg in result)
    formatted_text = "\n".join(seg.text.strip() for seg in result if seg.text.strip())
else:
    raise TypeError("Unexpected transcription result format")

# === Compute WER (cleaned comparison) ===
cleaned_ref = clean_transcript(reference_text)
cleaned_gen = clean_transcript(raw_generated)
error = wer(cleaned_ref, cleaned_gen) * 100

# === Save Output ===
with open(OUTPUT_FILE, "w", encoding="utf-8", newline="\n") as f:
    f.write(formatted_text)
    f.write("\n\n--- Benchmark Results ---\n")
    f.write(f"Elapsed Time: {elapsed:.2f} seconds\n")
    f.write(f"Word Error Rate: {error:.2f}%\n")

print(f"Transcript saved to: {OUTPUT_FILE}")

# === Print Summary ===
print("\nBenchmark Results")
print(f"  • Time Elapsed     : {elapsed:.2f} seconds")
print(f"  • Word Error Rate  : {error:.2f}%")
