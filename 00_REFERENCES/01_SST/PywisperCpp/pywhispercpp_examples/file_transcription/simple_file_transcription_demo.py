"""Minimal file transcription demo.

Purpose:
    Load a pywhispercpp model and transcribe one sample audio file. This is the
    smallest useful file-transcription experiment in the project.

How to use:
    Edit AUDIO_FILE or MODEL below, then press the IDE play button.

Best for:
    Confirming the environment, model download/cache, and basic pywhispercpp
    file transcription all work.
"""

import os
from pathlib import Path

from pywhispercpp.model import Model


# Play-button settings
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL = "base.en"
AUDIO_FILE = PROJECT_ROOT / "samples" / "JFKwechoosemoonspeech.wav"


def main():
    print("Loading the whisper model...")
    model = Model(MODEL)
    
    # Path to the sample audio file
    wav_path = os.path.abspath(AUDIO_FILE)
    
    print(f"Transcribing audio file: {wav_path}")
    print("Transcription output:")
    print("-" * 40)
    
    # Transcribe the file
    result = model.transcribe(wav_path)
    
    # Print the result
    if isinstance(result, str):
        print(result.strip())
    else:
        # Result is a list of segments
        for segment in result:
            print(segment.text.strip())
            
    print("-" * 40)
    print("Transcription complete!")

if __name__ == "__main__":
    main()
