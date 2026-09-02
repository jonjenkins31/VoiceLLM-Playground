#! python3
"""Live segmented transcription using SpeechRecognition temp WAV files.

Purpose:
    Capture phrases with SpeechRecognition, write the accumulated phrase audio
    to a temporary WAV file, then transcribe that file with pywhispercpp.

How to use:
    Edit the settings below, then press the IDE play button.

Best for:
    Testing file-based pywhispercpp transcription inside a realtime loop and
    comparing temp-WAV behavior against direct NumPy audio transcription. This
    is useful as a SpeechRecognition experiment, but it is not the strongest
    choice for continuous TV/background audio because phrase detection can miss
    quiet or uninterrupted speech.
"""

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


# Play-button settings
MODEL = "medium.en"
ENERGY_THRESHOLD = 250
DYNAMIC_ENERGY_THRESHOLD = False
CALIBRATE_AMBIENT_NOISE = False
AMBIENT_NOISE_DURATION = 0.5
PAUSE_THRESHOLD = 0.6
PHRASE_THRESHOLD = 0.15
NON_SPEAKING_DURATION = 0.3
RECORD_TIMEOUT = 1.25
PHRASE_TIMEOUT = 1.4
DEFAULT_MICROPHONE = "pulse"


def save_temp_wav(data_bytes):
    """Save PCM audio data to a temporary 16kHz mono WAV file."""
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with wave.open(temp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)      # 16-bit PCM
        wf.setframerate(16000)
        wf.writeframes(data_bytes)
    return temp.name


def main():
    phrase_time = None
    data_queue = Queue()
    phrase_bytes = bytes()
    transcription = ['']

    recorder = sr.Recognizer()
    recorder.energy_threshold = ENERGY_THRESHOLD
    recorder.dynamic_energy_threshold = DYNAMIC_ENERGY_THRESHOLD
    recorder.pause_threshold = PAUSE_THRESHOLD
    recorder.phrase_threshold = PHRASE_THRESHOLD
    recorder.non_speaking_duration = NON_SPEAKING_DURATION

    if 'linux' in platform:
        mic_name = DEFAULT_MICROPHONE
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

    # Load Whisper.cpp model
    print(f"🔧 Loading Whisper.cpp model: {MODEL}")
    model = Model(MODEL)

    record_timeout = RECORD_TIMEOUT
    phrase_timeout = PHRASE_TIMEOUT

    if CALIBRATE_AMBIENT_NOISE:
        with source:
            recorder.adjust_for_ambient_noise(source, duration=AMBIENT_NOISE_DURATION)

    def record_callback(_, audio: sr.AudioData) -> None:
        data = audio.get_raw_data()
        data_queue.put(data)

    recorder.listen_in_background(source, record_callback, phrase_time_limit=record_timeout)

    print("🎙️ Ready. Start speaking... (Ctrl+C to stop)\n")

    while True:
        try:
            now = datetime.utcnow()
            if not data_queue.empty():
                phrase_complete = False
                if phrase_time and now - phrase_time > timedelta(seconds=phrase_timeout):
                    phrase_bytes = bytes()
                    phrase_complete = True
                phrase_time = now

                # Combine all audio chunks currently in queue
                audio_data = b''.join(data_queue.queue)
                data_queue.queue.clear()

                phrase_bytes += audio_data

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

                # Optionally delete temp file
                os.remove(temp_path)

            else:
                sleep(0.25)
        except KeyboardInterrupt:
            break

    print("\n📝 Final Transcription:")
    for line in transcription:
        print(line)


if __name__ == "__main__":
    main()
