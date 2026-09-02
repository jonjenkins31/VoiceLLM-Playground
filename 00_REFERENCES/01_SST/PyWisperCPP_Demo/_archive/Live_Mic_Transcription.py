"""
Live Microphone Transcription Demo using pywhispercpp

This script performs real-time speech-to-text transcription from the microphone using the pywhispercpp library.
It is optimized for performance and efficiency, with clear modular code and best practices.

Usage Example:
    python Live_Mic_Transcription.py --model medium.en --energy-threshold 1000 --record-timeout 2 --phrase-timeout 3

- The --model argument selects the Whisper model (default: medium.en).
- The --energy-threshold argument sets the mic energy threshold for speech detection.
- The --record-timeout argument controls the chunk size for real-time processing.
- The --phrase-timeout argument sets the pause duration to split phrases.
"""
import argparse
import os
import numpy as np
import speech_recognition as sr
from datetime import datetime, timedelta
from queue import Queue
from time import sleep
from sys import platform
from pywhispercpp.model import Model

def main():
    parser = argparse.ArgumentParser(description="Live microphone transcription using pywhispercpp.")
    parser.add_argument("--model", default="medium.en", help="Model to use (e.g., tiny, base.en, small, medium.en, large)")
    parser.add_argument("--energy-threshold", default=1000, type=int, help="Mic energy threshold for speech detection.")
    parser.add_argument("--record-timeout", default=2, type=float, help="Real-time chunk size in seconds.")
    parser.add_argument("--phrase-timeout", default=3, type=float, help="Pause duration to split phrases.")
    if 'linux' in platform:
        parser.add_argument("--default-microphone", default='pulse', help="Default microphone name for SpeechRecognition.")
    args = parser.parse_args()

    # The last time a recording was retrieved from the queue.
    phrase_time = None
    # Thread safe Queue for passing data from the threaded recording callback.
    data_queue = Queue()
    # Bytes object which holds audio data for the current phrase
    phrase_bytes = bytes()
    # We use SpeechRecognizer to record our audio because it has a nice feature where it can detect when speech ends.
    recorder = sr.Recognizer()
    recorder.energy_threshold = args.energy_threshold
    # Definitely do this, dynamic energy compensation lowers the energy threshold dramatically to a point where the SpeechRecognizer never stops recording.
    recorder.dynamic_energy_threshold = False

    # Microphone selection
    if 'linux' in platform:
        mic_name = args.default_microphone
        if not mic_name or mic_name == 'list':
            print("Available microphone devices are: ")
            for index, name in enumerate(sr.Microphone.list_microphone_names()):
                print(f"Microphone with name \"{name}\" found")
            return
        else:
            for index, name in enumerate(sr.Microphone.list_microphone_names()):
                if mic_name in name:
                    source = sr.Microphone(sample_rate=16000, device_index=index)
                    break
    else:
        source = sr.Microphone(sample_rate=16000)

    # Load pywhispercpp model
    model_name = args.model
    print(f"Loading pywhispercpp model: {model_name}")
    audio_model = Model(model_name)

    record_timeout = args.record_timeout
    phrase_timeout = args.phrase_timeout

    transcription = ['']

    with source:
        recorder.adjust_for_ambient_noise(source)

    def record_callback(_, audio:sr.AudioData) -> None:
        """
        Threaded callback function to receive audio data when recordings finish.
        audio: An AudioData containing the recorded bytes.
        """
        # Grab the raw bytes and push it into the thread safe queue.
        data = audio.get_raw_data()
        data_queue.put(data)

    # Create a background thread that will pass us raw audio bytes.
    # We could do this manually but SpeechRecognizer provides a nice helper.
    recorder.listen_in_background(source, record_callback, phrase_time_limit=record_timeout)

    # Cue the user that we're ready to go.
    print("Model loaded.\n")

    while True:
        try:
            now = datetime.utcnow()
            # Pull raw recorded audio from the queue.
            if not data_queue.empty():
                phrase_complete = False
                # If enough time has passed between recordings, consider the phrase complete.
                # Clear the current working audio buffer to start over with the new data.
                if phrase_time and now - phrase_time > timedelta(seconds=phrase_timeout):
                    phrase_bytes = bytes()
                    phrase_complete = True
                # This is the last time we received new audio data from the queue.
                phrase_time = now
                
                # Combine audio data from queue
                audio_data = b''.join(data_queue.queue)
                data_queue.queue.clear()

                # Add the new audio data to the accumulated data for this phrase
                phrase_bytes += audio_data

                # Convert in-ram buffer to something the model can use directly without needing a temp file.
                # Convert data from 16 bit wide integers to floating point with a width of 32 bits.
                # Clamp the audio stream frequency to a PCM wavelength compatible default of 32768hz max.
                audio_np = np.frombuffer(phrase_bytes, dtype=np.int16).astype(np.float32) / 32768.0

                # Read the transcription using pywhispercpp
                result = audio_model.transcribe(audio_np)
                if isinstance(result, str):
                    text = result.strip()
                elif isinstance(result, list):
                    text = " ".join(seg.text.strip() for seg in result if seg.text)
                else:
                    text = ""

                # If we detected a pause between recordings, add a new item to our transcription.
                # Otherwise edit the existing one.
                if phrase_complete:
                    transcription.append(text)
                else:
                    transcription[-1] = text

                # Clear the console to reprint the updated transcription.
                os.system('cls' if os.name=='nt' else 'clear')
                for line in transcription:
                    print(line)
                # Flush stdout.
                print('', end='', flush=True)
            else:
                # Infinite loops are bad for processors, must sleep.
                sleep(0.25)
        except KeyboardInterrupt:
            break

    print("\n\nTranscription:")
    for line in transcription:
        print(line)

if __name__ == "__main__":
    main()
