#!/usr/bin/env python3
"""
Stream 5 Improved - Real-time phrase-based speech recognition using pywhispercpp
================================================================================

An improved version of the original stream-5.py with enhanced performance, readability,
and text formatting. This script follows the ggml whisper.cpp stream example structure,
with callback-driven audio capture, RMS-based VAD, and phrase timeout transcription.

Key Features:
- Uses sounddevice for efficient audio capture
- Custom RMS-based VAD for better performance
- Enhanced text reconstruction logic for better flow
- Paragraph formatting instead of long lines
- Improved error handling and device management
- Cross-platform support with device selection
- No artificial audio length limits

Audio Processing:
- sounddevice handles microphone input efficiently
- Custom RMS-based VAD for voice activity detection
- Audio is buffered and processed when phrases are complete
- Uses temporary WAV files for pywhispercpp transcription
- Supports device selection and management

Performance Improvements:
- Optimized audio processing pipeline
- Better memory management with numpy arrays
- Reduced transcription frequency for better performance
- Enhanced VAD algorithm for more accurate detection

Usage:
    python stream-5.py
    python stream-5.py --model medium.en --energy_threshold 80
    python stream-5.py --device 0 --phrase_timeout 2.0

Dependencies:
- sounddevice (for audio capture)
- pywhispercpp (for transcription)
- numpy, wave, tempfile

This is an improved version with better performance, readability, and text formatting.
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
from pywhispercpp.utils import to_timestamp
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


def format_paragraph(text: str, max_line_length: int = 80) -> str:
    """Format text into paragraphs with proper line breaks."""
    if not text:
        return ""
    
    # Split into sentences for better paragraph formatting
    sentences = text.split('. ')
    formatted_lines = []
    current_line = ""
    
    for sentence in sentences:
        if not sentence.strip():
            continue
            
        # Add period if it was removed by split
        if not sentence.endswith('.'):
            sentence += '.'
            
        # If adding this sentence would exceed line length, start new line
        if current_line and len(current_line + " " + sentence) > max_line_length:
            if current_line:
                formatted_lines.append(current_line.strip())
            current_line = sentence
        else:
            if current_line:
                current_line += " " + sentence
            else:
                current_line = sentence
    
    # Add the last line
    if current_line:
        formatted_lines.append(current_line.strip())
    
    return '\n'.join(formatted_lines)


def parse_args():
    """Parse command line arguments with improved help text."""
    p = argparse.ArgumentParser(description='Improved phrase-based real-time transcription')
    p.add_argument('--model', default='medium.en', 
                   help='Model name or path (e.g., tiny.en, base.en, medium.en)')
    p.add_argument('--energy_threshold', type=float, default=80.0,
                   help='RMS energy threshold for VAD (higher = less sensitive)')
    p.add_argument('--record_interval', type=float, default=0.1,
                   help='Loop sleep interval in seconds (lower = more responsive)')
    p.add_argument('--phrase_timeout', type=float, default=3.0,
                   help='Silence duration in seconds to end phrase')
    p.add_argument('--device', type=int, default=None,
                   help='Sounddevice input device ID (use sounddevice.query_devices() to list)')
    p.add_argument('--save_full_audio', action='store_true',
                   help='Save entire session to WAV file upon exit')
    p.add_argument('--max_line_length', type=int, default=80,
                   help='Maximum characters per line in paragraph formatting')
    p.add_argument('--verbose', action='store_true',
                   help='Show verbose output including progress messages')
    return p.parse_args()


# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main():
    # =========================================================================
    # ARGUMENT PARSING
    # =========================================================================
    args = parse_args()

    # =========================================================================
    # INITIALIZATION
    # =========================================================================
    # Buffers and state
    full_buffer = np.empty((0,), dtype=np.float32)
    phrase_buffer = np.empty((0,), dtype=np.float32)
    last_speech = datetime.utcnow()
    transcriptions = ['']  # List to store completed phrases
    current_text = ''      # Current phrase being built

    # =========================================================================
    # MODEL LOADING
    # =========================================================================
    if args.verbose:
        print(f"🔧 Loading model: {args.model}")
    try:
        model = Model(args.model)
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        print("Please ensure the model file is correctly specified and accessible.")
        return 1

    # =========================================================================
    # AUDIO STREAM SETUP
    # =========================================================================
    try:
        if args.verbose:
            print("🎙️ Initializing microphone...")
        stream = sd.InputStream(samplerate=WHISPER_SAMPLE_RATE,
                                channels=AUDIO_CHANNELS,
                                dtype=AUDIO_DTYPE,
                                callback=audio_callback,
                                device=args.device)
        stream.start()
        dev = args.device or stream.device
        if args.verbose:
            print(f"🎙️ Using device {dev}: {sd.query_devices(dev)['name']}")
        print("\n👂 Ready. Start speaking... (Ctrl+C to stop)\n")

        # =========================================================================
        # MAIN TRANSCRIPTION LOOP
        # =========================================================================
        while True:
            current_time = datetime.utcnow()
            
            # =============================================================
            # AUDIO PROCESSING
            # =============================================================
            # Drain queue and process audio chunks
            while not audio_queue.empty():
                block = audio_queue.get()
                flat = block.flatten()
                full_buffer = np.concatenate((full_buffer, flat))
                phrase_buffer = np.concatenate((phrase_buffer, flat))
                
                # Update speech detection
                if rms_vad(flat, args.energy_threshold):
                    last_speech = current_time

            # =============================================================
            # PHRASE COMPLETION DETECTION
            # =============================================================
            phrase_complete = False
            if (current_time - last_speech).total_seconds() > args.phrase_timeout and phrase_buffer.size:
                phrase_complete = True
                if args.verbose:
                    print("\n--- Phrase complete: transcribing... ---")

            # =============================================================
            # TRANSCRIPTION PROCESSING
            # =============================================================
            if len(phrase_buffer) > 0:
                # Convert to int16 bytes for WAV file
                pcm_bytes = (phrase_buffer * 32767).astype(np.int16).tobytes()
                tmp_wav = save_temp_wav(pcm_bytes)
                segments = model.transcribe(tmp_wav)
                os.remove(tmp_wav)

                # Extract text
                if isinstance(segments, str):
                    text = segments.strip()
                elif isinstance(segments, list):
                    text = ' '.join(seg.text.strip() for seg in segments if seg.text)
                else:
                    text = ""

                # =============================================================
                # ENHANCED TEXT RECONSTRUCTION LOGIC (from hybrid file)
                # =============================================================
                if text:
                    if phrase_complete:
                        # Add completed phrase to transcriptions
                        formatted_text = format_paragraph(text, args.max_line_length)
                        transcriptions.append(formatted_text)
                        current_text = ''  # Reset current text
                        phrase_buffer = np.empty((0,), dtype=np.float32)  # Clear buffer
                        last_speech = current_time  # Reset for new phrase
                    else:
                        # Update current text without adding to transcriptions
                        current_text = format_paragraph(text, args.max_line_length)

                # =============================================================
                # DISPLAY UPDATE
                # =============================================================
                # Display all completed phrases + current text
                os.system('cls' if os.name=='nt' else 'clear')
                for line in transcriptions:
                    print(line)
                if current_text:
                    print(current_text, end='', flush=True)
                print('', end='', flush=True)

            sleep(args.record_interval)

    except KeyboardInterrupt:
        if args.verbose:
            print("\n🛑 Stopping...")
    except Exception as e:
        print(f"\nAn error occurred: {e}", file=sys.stderr)
    finally:
        # =========================================================================
        # CLEANUP
        # =========================================================================
        stream.stop()
        stream.close()
        
        # Save full audio if requested
        if args.save_full_audio and full_buffer.size:
            if args.verbose:
                print("\nSaving full recorded audio...")
            fname = f"full_recording_{datetime.now():%Y%m%d%H%M%S}.wav"
            pcm_bytes = (full_buffer * 32767).astype(np.int16).tobytes()
            save_temp_wav(pcm_bytes, filename=fname)
            if args.verbose:
                print(f"Saved full audio to {fname}")
        
        # =========================================================================
        # FINAL OUTPUT
        # =========================================================================
        print("\n📝 Final Transcript:")
        for line in transcriptions:
            print(line)


if __name__ == '__main__':
    main()
