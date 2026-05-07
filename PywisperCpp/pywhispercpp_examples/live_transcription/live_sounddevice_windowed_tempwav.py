"""Recommended high-catch live transcription using sounddevice temp WAVs.

Purpose:
    Capture microphone audio with sounddevice, use a simple RMS energy check
    to decide when speech is active, repeatedly transcribe the current rolling
    phrase, then save completed phrases to temporary WAV files for pywhispercpp.

How to use:
    Edit the settings below, then press the IDE play button.

Best for:
    Highest-catch live transcription experiments, especially TV/background
    audio where SpeechRecognition misses phrase starts. This is more expensive
    than VAD-only segmentation because it transcribes the active buffer often.
"""

import os
import tempfile
import wave
import numpy as np
import sounddevice as sd
from datetime import datetime, timedelta
from queue import Queue
from time import sleep
import sys

from pywhispercpp.model import Model

# Constants
WHISPER_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1
AUDIO_DTYPE = 'float32' # Sounddevice often provides float32, whisper.cpp expects float32
PCM_SAMPLER_WIDTH = 2 # 16-bit PCM (for WAV file saving)

# Global queue for audio data from sounddevice callback
audio_queue = Queue()


# Play-button settings
MODEL = "medium.en"
ENERGY_THRESHOLD = 80
RECORD_INTERVAL = 0.1
PHRASE_TIMEOUT = 3.0
INPUT_DEVICE = None
SAVE_FULL_AUDIO = False

def audio_callback(indata, frames, time_info, status):
    """This is called (from a separate thread) for each audio block."""
    if status:
        print(f"Sounddevice callback status: {status}", file=sys.stderr)
    audio_queue.put(indata.copy())

def save_temp_wav(data_bytes, filename=None):
    """Save PCM audio data to a temporary 16kHz mono WAV file."""
    if filename is None:
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        filename = temp_file.name
        temp_file.close() # Close the file handle created by NamedTemporaryFile

    with wave.open(filename, "wb") as wf:
        wf.setnchannels(AUDIO_CHANNELS)
        wf.setsampwidth(PCM_SAMPLER_WIDTH)
        wf.setframerate(WHISPER_SAMPLE_RATE)
        wf.writeframes(data_bytes)
    return filename

def rms_vad(audio_chunk, threshold, sr=WHISPER_SAMPLE_RATE, frame_size_ms=30):
    """
    A simple RMS-based Voice Activity Detection.
    Returns True if speech is detected in the chunk, False otherwise.
    """
    frame_size_samples = int(sr * frame_size_ms / 1000)
    if len(audio_chunk) < frame_size_samples:
        return False # Not enough audio for a frame

    # Calculate RMS for each frame and check if any frame exceeds threshold
    for i in range(0, len(audio_chunk) - frame_size_samples + 1, frame_size_samples):
        frame = audio_chunk[i : i + frame_size_samples]
        rms = np.sqrt(np.mean(np.square(frame)))
        if rms * 1000 > threshold: # Multiply by 1000 to scale threshold closer to speech_recognition's typical range
            return True
    return False

def main():
    # --- Audio buffer management ---
    full_audio_buffer = np.array([], dtype=np.float32) # Accumulates all audio
    current_phrase_buffer = np.array([], dtype=np.float32) # Accumulates audio for the current phrase
    last_speech_time = datetime.utcnow()
    transcriptions = [''] # Stores completed phrases, last element is current phrase in progress

    print(f"🔧 Loading Whisper.cpp model: {MODEL}")
    try:
        model = Model(MODEL)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        print("Please ensure the model file is correctly specified and accessible.")
        return 1

    # --- Sounddevice setup ---
    try:
        print("🎙️ Initializing microphone...")
        stream = sd.InputStream(
            samplerate=WHISPER_SAMPLE_RATE,
            channels=AUDIO_CHANNELS,
            dtype=AUDIO_DTYPE,
            callback=audio_callback,
            device=INPUT_DEVICE
        )
        stream.start()

        if INPUT_DEVICE is None:
            print(f"Using default audio input device: {sd.query_devices(stream.device)['name']}")
        else:
            try:
                device_info = sd.query_devices(INPUT_DEVICE)
                print(f"Using audio input device {INPUT_DEVICE}: {device_info['name']}")
            except sd.PortAudioError:
                print(f"Error: Invalid capture device ID {INPUT_DEVICE}. Listing available devices:")
                print(sd.query_devices())
                stream.stop()
                return 1

        print("\n👂 Ready. Start speaking... (Ctrl+C to stop)\n")

        while True:
            current_time = datetime.utcnow()

            # Process audio from queue
            while not audio_queue.empty():
                chunk = audio_queue.get()
                chunk_flat = chunk.flatten()
                full_audio_buffer = np.concatenate((full_audio_buffer, chunk_flat))
                current_phrase_buffer = np.concatenate((current_phrase_buffer, chunk_flat))

                # If speech is detected in the *newly added* chunk, reset last_speech_time
                if rms_vad(chunk, ENERGY_THRESHOLD):
                    last_speech_time = current_time

            # --- Phrase completion logic (silence detection) ---
            # Check if silence threshold has passed since last speech
            silence_duration = current_time - last_speech_time
            if silence_duration > timedelta(seconds=PHRASE_TIMEOUT) and len(current_phrase_buffer) > 0:
                # Phrase complete, transcribe the accumulated buffer
                print(f"\n--- Phrase Complete (Silence Detected) ---")
                
                # Convert float32 numpy array to 16-bit PCM bytes for temp WAV
                # Scale float32 to int16 range, then convert to bytes
                audio_for_transcription_bytes = (current_phrase_buffer * 32767).astype(np.int16).tobytes()

                temp_wav_path = save_temp_wav(audio_for_transcription_bytes)
                result = model.transcribe(temp_wav_path)
                os.remove(temp_wav_path)

                text = ""
                if isinstance(result, list): # pywhispercpp returns list of segments
                    text = " ".join(seg.text.strip() for seg in result if seg.text)
                elif isinstance(result, str): # Fallback if it somehow returns raw string
                     text = result.strip()

                if text:
                    transcriptions[-1] = text # Finalize the last incomplete transcription
                    transcriptions.append("") # Start a new line for the next phrase

                current_phrase_buffer = np.array([], dtype=np.float32) # Clear buffer for next phrase
                last_speech_time = current_time # Reset for new phrase
                
                # Print updated transcription
                os.system('cls' if os.name == 'nt' else 'clear')
                for line in transcriptions:
                    print(line)
                print('', end='', flush=True)

            # --- Live transcription update for the current phrase ---
            # Don't transcribe empty buffer
            if len(current_phrase_buffer) > 0:
                # Transcribe the current buffer, even if phrase not complete
                # Convert float32 numpy array to 16-bit PCM bytes for temp WAV
                audio_for_transcription_bytes = (current_phrase_buffer * 32767).astype(np.int16).tobytes()

                temp_wav_path = save_temp_wav(audio_for_transcription_bytes)
                result = model.transcribe(temp_wav_path)
                os.remove(temp_wav_path)

                text = ""
                if isinstance(result, list):
                    text = " ".join(seg.text.strip() for seg in result if seg.text)
                elif isinstance(result, str):
                     text = result.strip()

                if text:
                    transcriptions[-1] = text

                # Display updated transcription (clears console for live update)
                os.system('cls' if os.name == 'nt' else 'clear')
                for line in transcriptions:
                    print(line)
                print('', end='', flush=True)

            sleep(RECORD_INTERVAL) # Sleep to prevent busy-waiting

    except KeyboardInterrupt:
        print("\n\nStopping transcription.")
    except Exception as e:
        print(f"\nAn error occurred: {e}", file=sys.stderr)
    finally:
        if stream.active:
            stream.stop()
        if stream:
            stream.close()

        if SAVE_FULL_AUDIO and len(full_audio_buffer) > 0:
            print("\nSaving full recorded audio...")
            output_filename = f"full_recording_{datetime.now().strftime('%Y%m%d%H%M%S')}.wav"
            full_audio_bytes = (full_audio_buffer * 32767).astype(np.int16).tobytes()
            save_temp_wav(full_audio_bytes, filename=output_filename)
            print(f"Full audio saved to {output_filename}")

        print("\n📝 Final Transcription:")
        for line in transcriptions:
            print(line)

if __name__ == "__main__":
    main()
