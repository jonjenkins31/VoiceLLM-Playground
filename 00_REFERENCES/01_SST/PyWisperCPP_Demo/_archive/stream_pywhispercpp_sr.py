#!/usr/bin/env python3
"""
Stream SR Simple - Real-time speech recognition using pywhispercpp with speech_recognition library
================================================================================================

A simple, lightweight streaming transcription script that uses the speech_recognition library
for audio capture and Voice Activity Detection (VAD), combined with pywhispercpp for
high-performance transcription.

Key Features:
- Uses speech_recognition library for audio capture and VAD
- Leverages pywhispercpp for fast, accurate transcription
- Phrase-based processing with silence detection
- Cross-platform support with Linux-specific device handling
- Simple, lightweight implementation (172 lines)
- No artificial audio length limits

Audio Processing:
- speech_recognition handles microphone input and VAD
- Audio is buffered and processed when phrases are complete
- Uses temporary WAV files for pywhispercpp transcription
- Supports Linux PulseAudio device selection
- No minimum audio length restrictions

Usage:
    python stream_pywhispercpp_sr.py
    python stream_pywhispercpp_sr.py --model medium.en --energy_threshold 1000
    python stream_pywhispercpp_sr.py --default_microphone list  # Linux only

Dependencies:
- speech_recognition (for audio capture and VAD)
- pywhispercpp (for transcription)
- numpy, wave, tempfile

This is the SIMPLE version - for advanced features see stream_pywhispercpp_sr_plus.py
"""

#https://github.com/ggml-org/whisper.cpp/blob/master/examples/stream/stream.cpp

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import os
import tempfile
import wave
import numpy as np
import speech_recognition as sr
from datetime import datetime, timedelta
from queue import Queue
from time import sleep
from sys import platform

from pywhispercpp.model import Model  # Whisper.cpp Python binding


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def save_temp_wav(data_bytes):
    """Save PCM audio data to a temporary 16kHz mono WAV file."""
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with wave.open(temp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)      # 16-bit PCM
        wf.setframerate(16000)
        wf.writeframes(data_bytes)
    return temp.name


# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main():
    # =========================================================================
    # ARGUMENT PARSING
    # =========================================================================
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="medium.en", help="Model name or path to use (e.g. tiny.en, base.en, medium.en)")
    parser.add_argument("--energy_threshold", default=1000, help="Mic energy level threshold.", type=int)
    parser.add_argument("--record_timeout", default=2, help="Recording chunk size in seconds.", type=float)
    parser.add_argument("--phrase_timeout", default=3, help="Silence gap (seconds) between phrases.", type=float)
    if 'linux' in platform:
        parser.add_argument("--default_microphone", default='pulse',
                            help="Default mic for Linux. Use 'list' to view devices.", type=str)
    args = parser.parse_args()

    # =========================================================================
    # INITIALIZATION
    # =========================================================================
    phrase_time = None
    data_queue = Queue()
    phrase_bytes = bytes()
    transcription = ['']

    # Initialize speech recognition
    recorder = sr.Recognizer()
    recorder.energy_threshold = args.energy_threshold
    recorder.dynamic_energy_threshold = False

    # =========================================================================
    # MICROPHONE SETUP
    # =========================================================================
    if 'linux' in platform:
        mic_name = args.default_microphone
        if mic_name == 'list':
            print("Available microphone devices:")
            for index, name in enumerate(sr.Microphone.list_microphone_names()):
                print(f"• {name}")
            return
        else:
            for index, name in enumerate(sr.Microphone.list_microphone_names()):
                if mic_name in name:
                    source = sr.Microphone(sample_rate=16000, device_index=index)
                    break
    else:
        source = sr.Microphone(sample_rate=16000)

    # =========================================================================
    # MODEL LOADING
    # =========================================================================
    print(f"🔧 Loading Whisper.cpp model: {args.model}")
    model = Model(args.model)

    record_timeout = args.record_timeout
    phrase_timeout = args.phrase_timeout

    # =========================================================================
    # AUDIO STREAM SETUP
    # =========================================================================
    with source:
        recorder.adjust_for_ambient_noise(source)

    def record_callback(_, audio: sr.AudioData) -> None:
        """Callback function for speech_recognition background listening."""
        data = audio.get_raw_data()
        data_queue.put(data)

    recorder.listen_in_background(source, record_callback, phrase_time_limit=record_timeout)

    print("🎙️ Ready. Start speaking... (Ctrl+C to stop)\n")

    # =========================================================================
    # MAIN TRANSCRIPTION LOOP
    # =========================================================================
    while True:
        try:
            now = datetime.utcnow()
            
            if not data_queue.empty():
                # =============================================================
                # PHRASE COMPLETION DETECTION
                # =============================================================
                phrase_complete = False
                if phrase_time and now - phrase_time > timedelta(seconds=phrase_timeout):
                    phrase_bytes = bytes()
                    phrase_complete = True
                phrase_time = now

                # =============================================================
                # AUDIO PROCESSING
                # =============================================================
                # Combine all audio chunks currently in queue
                audio_data = b''.join(data_queue.queue)
                data_queue.queue.clear()

                phrase_bytes += audio_data

                # =============================================================
                # TRANSCRIPTION
                # =============================================================
                # Save to temp WAV file
                temp_path = save_temp_wav(phrase_bytes)

                # Transcribe with pywhispercpp
                result = model.transcribe(temp_path)

                # Extract text
                if isinstance(result, str):
                    text = result.strip()
                elif isinstance(result, list):
                    text = " ".join(seg.text.strip() for seg in result if seg.text)
                else:
                    text = ""

                # =============================================================
                # DISPLAY UPDATE
                # =============================================================
                # Append or update last line
                if phrase_complete:
                    transcription.append(text)
                else:
                    transcription[-1] = text

                # Display updated transcription
                os.system('cls' if os.name == 'nt' else 'clear')
                for line in transcription:
                    print(line)
                print('', end='', flush=True)

                # Clean up temp file
                os.remove(temp_path)

            else:
                sleep(0.25)
                
        except KeyboardInterrupt:
            break

    # =========================================================================
    # FINAL OUTPUT
    # =========================================================================
    print("\n📝 Final Transcription:")
    for line in transcription:
        print(line)


if __name__ == "__main__":
    main()