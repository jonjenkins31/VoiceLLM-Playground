#! python3
"""Live continuous transcription using SpeechRecognition plus pywhispercpp.

Purpose:
    Use SpeechRecognition for microphone phrase capture, convert the current
    phrase buffer to float audio, and transcribe it directly with pywhispercpp.
    This preserves an older realtime STT experiment while avoiding OpenAI
    Whisper's model downloader.

How to use:
    Edit the settings below, then press the IDE play button.

Best for:
    Comparing SpeechRecognition's phrase detection against sounddevice/WebRTC
    VAD-based live transcription. This is useful as a comparison point, but
    SpeechRecognition is less reliable for continuous TV/background audio
    because it waits for phrase starts and pauses instead of processing every
    short audio frame.
"""

import os
import numpy as np
import speech_recognition as sr
from pywhispercpp.model import Model

from datetime import datetime, timedelta
from queue import Queue
from time import sleep
from sys import platform


# Play-button settings
MODEL = "base"
NON_ENGLISH = False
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


def normalize_model_name(model: str, non_english: bool) -> str:
    if model in {"tiny", "base", "small", "medium"} and not non_english:
        return f"{model}.en"
    return model


def transcription_text(result) -> str:
    if isinstance(result, str):
        return result.strip()
    return " ".join(seg.text.strip() for seg in result if getattr(seg, "text", "").strip()).strip()


def main():
    # The last time a recording was retrieved from the queue.
    phrase_time = None
    # Thread safe Queue for passing data from the threaded recording callback.
    data_queue = Queue()
    # Bytes object which holds audio data for the current phrase
    phrase_bytes = bytes()
    # We use SpeechRecognizer to record our audio because it has a nice feature where it can detect when speech ends.
    recorder = sr.Recognizer()
    recorder.energy_threshold = ENERGY_THRESHOLD
    recorder.dynamic_energy_threshold = DYNAMIC_ENERGY_THRESHOLD
    recorder.pause_threshold = PAUSE_THRESHOLD
    recorder.phrase_threshold = PHRASE_THRESHOLD
    recorder.non_speaking_duration = NON_SPEAKING_DURATION

    # Important for linux users.
    # Prevents permanent application hang and crash by using the wrong Microphone
    if 'linux' in platform:
        mic_name = DEFAULT_MICROPHONE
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

    # Load / download pywhispercpp model. This intentionally avoids OpenAI
    # Whisper's downloader, which can fail on macOS certificate setups.
    model_name = normalize_model_name(MODEL, NON_ENGLISH)
    print(f"Loading pywhispercpp model: {model_name}")
    audio_model = Model(
        model_name,
        print_progress=False,
        print_realtime=False,
        print_timestamps=False,
        single_segment=True,
        no_context=True,
    )

    record_timeout = RECORD_TIMEOUT
    phrase_timeout = PHRASE_TIMEOUT

    transcription = ['']

    if CALIBRATE_AMBIENT_NOISE:
        with source:
            recorder.adjust_for_ambient_noise(source, duration=AMBIENT_NOISE_DURATION)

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

                # Read the transcription.
                result = audio_model.transcribe(audio_np)
                text = transcription_text(result)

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
