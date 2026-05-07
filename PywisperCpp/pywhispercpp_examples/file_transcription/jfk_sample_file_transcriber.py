"""Simple JFK sample file transcription.

Purpose:
    Transcribe the JFK moon speech sample with pywhispercpp and print elapsed
    time plus the transcript.

How to use:
    Edit MODEL or AUDIO_FILE below, then press the IDE play button.

Best for:
    Quick sample-file transcription timing without WER or export logic.
"""

import os
import time
from pathlib import Path

from pywhispercpp.model import Model


# Play-button settings
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL = "medium.en"
AUDIO_FILE = PROJECT_ROOT / "samples" / "JFKwechoosemoonspeech.wav"


# Load model (tiny, base.en, medium.en, etc.)
model = Model(MODEL)

# Path to audio file
wav_path = os.path.abspath(AUDIO_FILE)

# Start timer
start_time = time.time()

# Transcribe
result = model.transcribe(wav_path)

# End timer
elapsed = time.time() - start_time

# Output
print(f"\nTranscription completed in {elapsed:.2f} seconds\n")
print("Transcript:")

# Handle both str and list-of-Segment return types
if isinstance(result, str):
    print(result.strip())
else:
    print(" ".join(seg.text.strip() for seg in result))
