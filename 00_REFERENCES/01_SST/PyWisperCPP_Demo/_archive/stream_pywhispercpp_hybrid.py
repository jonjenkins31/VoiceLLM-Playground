#!/usr/bin/env python3
"""
Stream SR Hybrid - Real-time speech recognition using pywhispercpp with custom VAD
================================================================================

A hybrid streaming transcription script that combines the best features from both
speech_recognition-based and sounddevice-based approaches. Uses the text reconstruction
logic from stream_pywhispercpp_sr.py with the efficient custom VAD and audio processing
from stream-5.py.

Key Features:
- Uses sounddevice for efficient audio capture (faster than speech_recognition)
- Custom RMS-based VAD for better performance
- Improved text reconstruction logic from speech_recognition version
- Phrase-based processing with silence detection
- Cross-platform support with device selection
- No artificial audio length limits

Audio Processing:
- sounddevice handles microphone input (faster than speech_recognition)
- Custom RMS-based VAD for efficient voice activity detection
- Audio is buffered and processed when phrases are complete
- Uses temporary WAV files for pywhispercpp transcription
- Supports device selection and management

Usage:
    python stream_pywhispercpp_sr_hybrid.py
    python stream_pywhispercpp_sr_hybrid.py --model medium.en --energy_threshold 80
    python stream_pywhispercpp_sr_hybrid.py --device 0

Dependencies:
- sounddevice (for audio capture)
- pywhispercpp (for transcription)
- numpy, wave, tempfile

This combines the best of both approaches: efficient audio processing + good text reconstruction
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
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
from pywhispercpp.constants import WHISPER_SAMPLE_RATE

# =============================================================================
# CONSTANTS
# =============================================================================
AUDIO_CHANNELS = 1
AUDIO_DTYPE = 'float32'
PCM_SAMPLER_WIDTH = 2  # bytes for 16-bit PCM

# Global queue for audio blocks
audio_queue = Queue()

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def audio_callback(indata, frames, time_info, status):
    """Callback from sounddevice for each audio block."""
    if status:
        print(f"Sounddevice callback status: {status}", file=sys.stderr)
    audio_queue.put(indata.copy())


def save_temp_wav(data_bytes: bytes, filename=None) -> str:
    """Save PCM 16kHz mono audio to a temporary WAV file."""
    if filename is None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        filename = tmp.name
        tmp.close()
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(AUDIO_CHANNELS)
        wf.setsampwidth(PCM_SAMPLER_WIDTH)
        wf.setframerate(WHISPER_SAMPLE_RATE)
        wf.writeframes(data_bytes)
    return filename


def rms_vad(audio_chunk: np.ndarray, threshold: float, sr=WHISPER_SAMPLE_RATE, frame_ms=30) -> bool:
    """Simple RMS-based VAD: returns True if energy exceeds threshold."""
    frame_len = int(sr * frame_ms / 1000)
    if audio_chunk.size < frame_len:
        return False
    for i in range(0, len(audio_chunk) - frame_len + 1, frame_len):
        frame = audio_chunk[i:i+frame_len]
        rms = np.sqrt(np.mean(frame**2))
        if rms * 1000 > threshold:
            return True
    return False


# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main():
    # =========================================================================
    # ARGUMENT PARSING
    # =========================================================================
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="medium.en", help="Model name or path to use (e.g. tiny.en, base.en, medium.en)")
    parser.add_argument("--energy_threshold", default=80, help="RMS energy level threshold for VAD (adjust as needed).", type=int)
    parser.add_argument("--record_interval", default=0.1, help="Interval to check for new audio and process (seconds).", type=float)
    parser.add_argument("--phrase_timeout", default=3, help="Silence gap (seconds) to consider a phrase complete.", type=float)
    parser.add_argument("--device", default=None, help="Microphone device ID. Use sounddevice.query_devices() to list.", type=int)
    parser.add_argument("--save_full_audio", action="store_true", help="Save the entire recording to a WAV file upon exit.")
    args = parser.parse_args()

    # =========================================================================
    # INITIALIZATION
    # =========================================================================
    phrase_time = None
    full_audio_buffer = np.array([], dtype=np.float32)
    phrase_buffer = np.array([], dtype=np.float32)
    transcriptions = ['']  # List to store completed phrases
    current_text = ''      # Current phrase being built

    # =========================================================================
    # MODEL LOADING
    # =========================================================================
    print(f"🔧 Loading Whisper.cpp model: {args.model}")
    model = Model(args.model)

    # =========================================================================
    # AUDIO STREAM SETUP
    # =========================================================================
    try:
        print("🎙️ Initializing microphone...")
        stream = sd.InputStream(
            samplerate=WHISPER_SAMPLE_RATE,
            channels=AUDIO_CHANNELS,
            dtype=AUDIO_DTYPE,
            callback=audio_callback,
            device=args.device
        )
        stream.start()

        if args.device is None:
            print(f"Using default audio input device: {sd.query_devices(stream.device)['name']}")
        else:
            try:
                device_info = sd.query_devices(args.device)
                print(f"Using audio input device {args.device}: {device_info['name']}")
            except sd.PortAudioError:
                print(f"Error: Invalid capture device ID {args.device}. Listing available devices:")
                print(sd.query_devices())
                stream.stop()
                return 1

        print("\n👂 Ready. Start speaking... (Ctrl+C to stop)\n")

        # =========================================================================
        # MAIN TRANSCRIPTION LOOP
        # =========================================================================
        while True:
            current_time = datetime.utcnow()
            
            # =============================================================
            # AUDIO PROCESSING
            # =============================================================
            # Process audio from queue
            while not audio_queue.empty():
                chunk = audio_queue.get()
                chunk_flat = chunk.flatten()
                full_audio_buffer = np.concatenate((full_audio_buffer, chunk_flat))
                phrase_buffer = np.concatenate((phrase_buffer, chunk_flat))

                # If speech is detected in the newly added chunk, reset phrase time
                if rms_vad(chunk_flat, args.energy_threshold):
                    phrase_time = current_time

            # =============================================================
            # PHRASE COMPLETION DETECTION
            # =============================================================
            phrase_complete = False
            if phrase_time and current_time - phrase_time > timedelta(seconds=args.phrase_timeout):
                phrase_complete = True

            # =============================================================
            # TRANSCRIPTION PROCESSING
            # =============================================================
            if len(phrase_buffer) > 0:
                # Convert float32 numpy array to 16-bit PCM bytes for temp WAV
                audio_for_transcription_bytes = (phrase_buffer * 32767).astype(np.int16).tobytes()

                temp_wav_path = save_temp_wav(audio_for_transcription_bytes)
                result = model.transcribe(temp_wav_path)
                os.remove(temp_wav_path)

                # Extract text
                if isinstance(result, str):
                    text = result.strip()
                elif isinstance(result, list):
                    text = " ".join(seg.text.strip() for seg in result if seg.text)
                else:
                    text = ""

                # =============================================================
                # TEXT RECONSTRUCTION LOGIC (from stream_pywhispercpp_sr.py)
                # =============================================================
                if text:
                    if phrase_complete:
                        # Add completed phrase to transcriptions
                        transcriptions.append(text)
                        current_text = ''  # Reset current text
                        phrase_buffer = np.array([], dtype=np.float32)  # Clear buffer
                        phrase_time = None  # Reset phrase time
                    else:
                        # Update current text without adding to transcriptions
                        current_text = text

                # =============================================================
                # DISPLAY UPDATE
                # =============================================================
                # Display updated transcription
                os.system('cls' if os.name == 'nt' else 'clear')
                for line in transcriptions:
                    print(line)
                if current_text:
                    print(current_text, end='', flush=True)
                print('', end='', flush=True)

            sleep(args.record_interval)

    except KeyboardInterrupt:
        print("\n🛑 Stopping...")
    except Exception as e:
        print(f"\nAn error occurred: {e}", file=sys.stderr)
    finally:
        if stream.active:
            stream.stop()
        if stream:
            stream.close()

        # =========================================================================
        # FINAL OUTPUT
        # =========================================================================
        if args.save_full_audio and len(full_audio_buffer) > 0:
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