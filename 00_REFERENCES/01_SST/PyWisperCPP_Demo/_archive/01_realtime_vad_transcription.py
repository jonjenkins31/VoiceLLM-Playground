#!/usr/bin/env python3
"""
Real-time Speech Recognition with Voice Activity Detection

This script listens to your microphone and transcribes speech in real-time.
It uses voice activity detection (VAD) to automatically detect when you're speaking
and only transcribes complete speech segments.

Features:
- Automatic speech detection and transcription
- Performance statistics and timing
- Session tracking and summaries
"""

import queue
import time
import numpy as np
import sounddevice as sd
import webrtcvad
from pywhispercpp.model import Model
from pywhispercpp.constants import WHISPER_SAMPLE_RATE


# =============================================================================
# CONFIGURATION
# =============================================================================

# Voice Activity Detection settings
VAD_AGGRESSIVENESS = 2          # How strict VAD is (0=permissive, 3=strict)
SILENCE_FRAMES = 10             # How many silent frames before processing
MIN_QUEUE_SIZE = 10             # Minimum audio chunks before transcription

# Audio processing settings
BLOCK_MS = 30                   # Duration of each audio chunk in milliseconds
BLOCK_SIZE = int(WHISPER_SAMPLE_RATE * BLOCK_MS / 1000)

# Model settings
MODEL_NAME = "medium.en"        # Whisper model to use

# Output settings
SHOW_TRANSCRIBING_MESSAGE = False  # Show "Transcribing..." message
SHOW_PROGRESS = False              # Show progress updates (if available)
VERBOSE_OUTPUT = False             # Show detailed debug information


# =============================================================================
# GLOBAL VARIABLES
# =============================================================================

# Audio processing
audio_queue = queue.Queue()
silence_counter = 0

# Speech recognition components
vad_detector = webrtcvad.Vad(VAD_AGGRESSIVENESS)
whisper_model = Model(MODEL_NAME, print_realtime=False, single_segment=True)

# Performance tracking
total_transcriptions = 0
total_audio_duration = 0.0
total_processing_time = 0.0
session_start_time = time.time()


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def convert_audio_for_vad(audio_block):
    """
    Convert audio from float32 format to 16-bit PCM for VAD processing.
    
    Args:
        audio_block: Audio data in float32 format [-1, 1]
    
    Returns:
        bytes: Audio data in 16-bit PCM format
    """
    # Convert float32 to int16 and then to bytes
    int16_audio = (audio_block.flatten() * 32767).astype(np.int16)
    return int16_audio.tobytes()


def format_duration(seconds):
    """
    Format duration in a human-readable way.
    
    Args:
        seconds: Duration in seconds
    
    Returns:
        str: Formatted duration (e.g., "1.23s", "2m 15.3s", "500ms")
    """
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.1f}s"


def calculate_text_statistics(text):
    """
    Calculate word and character counts for the given text.
    
    Args:
        text: Input text to analyze
    
    Returns:
        tuple: (word_count, character_count)
    """
    if not text.strip():
        return 0, 0
    
    words = text.split()
    word_count = len(words)
    character_count = len(text)
    
    return word_count, character_count


def print_transcription_results(audio_duration, processing_time, text, segments_count):
    """
    Print formatted transcription results and statistics.
    
    Args:
        audio_duration: Duration of the audio in seconds
        processing_time: Time taken to process the audio in seconds
        text: Transcribed text
        segments_count: Number of segments in the transcription
    """
    global total_transcriptions, total_audio_duration, total_processing_time
    
    # Update global statistics
    total_transcriptions += 1
    total_audio_duration += audio_duration
    total_processing_time += processing_time
    
    # Calculate text statistics
    word_count, char_count = calculate_text_statistics(text)
    
    # Calculate real-time factor (how fast processing is compared to audio)
    real_time_factor = processing_time / audio_duration if audio_duration > 0 else 0
    
    # Print compact transcription results
    print(f"--- TRANSCRIPTION #{total_transcriptions} ---")
    print(f"Text: {text}")
    print(f"Words: {word_count}, Characters: {char_count}")
    print(f"Audio: {format_duration(audio_duration)}, Processing: {format_duration(processing_time)}")
    print(f"RTF: {real_time_factor:.2f}x, Segments: {segments_count}")
    print("-" * 50)


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def process_audio_buffer():
    """
    Process the accumulated audio buffer and transcribe it.
    
    This function:
    1. Collects all audio chunks from the queue
    2. Combines them into a single audio stream
    3. Transcribes the audio using Whisper
    4. Displays the results
    """
    global audio_queue

    # Step 1: Collect all audio chunks from the queue
    audio_chunks = []
    while not audio_queue.empty():
        chunk = audio_queue.get().flatten()
        audio_chunks.append(chunk)

    # If no audio was collected, exit early
    if not audio_chunks:
        return

    # Step 2: Combine all chunks into a single audio stream
    combined_audio = np.concatenate(audio_chunks)
    audio_duration = len(combined_audio) / WHISPER_SAMPLE_RATE
    
    # Add padding for better transcription quality
    padded_audio = np.concatenate([combined_audio, np.zeros(WHISPER_SAMPLE_RATE)])

    # Step 3: Transcribe the audio
    if SHOW_TRANSCRIBING_MESSAGE:
        print("Transcribing...", end="", flush=True)
    start_time = time.time()
    
    # Collect segments as they're processed
    segments = []
    def segment_callback(segment):
        segments.append(segment)
    
    def progress_callback(progress):
        """Handle progress updates from pywhispercpp"""
        if SHOW_PROGRESS:
            # Cap progress at 100% to handle cases where it goes over
            capped_progress = min(progress, 100)
            print(f"\rProgress: {capped_progress}%", end="", flush=True)
        # If SHOW_PROGRESS is False, do nothing (suppresses output)
    
    # Perform transcription
    whisper_model.transcribe(padded_audio, new_segment_callback=segment_callback, progress_callback=progress_callback)
    processing_time = time.time() - start_time
    if SHOW_TRANSCRIBING_MESSAGE:
        print()  # New line after transcribing

    # Step 4: Combine all segments into final text
    full_text = " ".join([segment.text.strip() for segment in segments]).strip()
    
    # Step 5: Display results
    if full_text:
        print_transcription_results(audio_duration, processing_time, full_text, len(segments))
    else:
        print("\n[No text was transcribed - possibly silence or unclear audio]")
        print("-" * 50)


def handle_audio_input(indata, frames, time_info, status):
    """
    Handle incoming audio blocks and manage voice activity detection.
    
    This function is called by sounddevice for each audio block and:
    1. Checks if the audio contains speech
    2. Buffers speech audio for transcription
    3. Triggers transcription when silence is detected
    
    Args:
        indata: Input audio data
        frames: Number of frames
        time_info: Timing information
        status: Audio status (None if no issues)
    """
    global silence_counter

    # Report any audio issues
    if status:
        print(f"Audio warning: {status}")

    # Convert audio to format suitable for VAD
    pcm_audio = convert_audio_for_vad(indata)
    
    # Check if this audio block contains speech
    if vad_detector.is_speech(pcm_audio, WHISPER_SAMPLE_RATE):
        # Speech detected - add to buffer and reset silence counter
        # every-block cap: the silence-branch check never runs during
        # continuous speech, which kept these deaf even with a cap there
        if audio_queue.qsize() >= 333:
            process_audio_buffer()
        audio_queue.put(indata.copy())
        silence_counter = 0
    else:
        # Silence detected - increment counter
        silence_counter += 1
        
        # If we've had enough silence and have enough audio, process it
        if (silence_counter >= SILENCE_FRAMES and audio_queue.qsize() >= MIN_QUEUE_SIZE) \
                or audio_queue.qsize() >= 333:  # HARD CAP: continuous speech never yields consecutive silence, so without this the queue grew forever and nothing ever decoded
            process_audio_buffer()
            silence_counter = 0


def print_session_summary():
    """Print final session statistics when the program ends."""
    session_duration = time.time() - session_start_time
    
    if total_transcriptions > 0:
        average_rtf = total_processing_time / total_audio_duration
        
        print(f"\n📊 FINAL SESSION STATISTICS:")
        print(f"  Total Transcriptions: {total_transcriptions}")
        print(f"  Total Audio Duration: {format_duration(total_audio_duration)}")
        print(f"  Total Processing Time: {format_duration(total_processing_time)}")
        print(f"  Average Real-time Factor: {average_rtf:.2f}x")
        print(f"  Session Duration: {format_duration(session_duration)}")
    else:
        print("\nNo transcriptions were performed during this session.")


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """
    Main application function.
    
    Sets up the audio stream and runs the main processing loop.
    """
    # Display startup information
    print("🎤 Real-time Speech Recognition")
    print("=" * 50)
    print(f"Model: {MODEL_NAME}")
    print(f"VAD Aggressiveness: {VAD_AGGRESSIVENESS}")
    print(f"Audio Block Size: {BLOCK_MS}ms")
    print(f"Output Settings:")
    print(f"  Transcribing Message: {'ON' if SHOW_TRANSCRIBING_MESSAGE else 'OFF'}")
    print(f"  Progress Updates: {'ON' if SHOW_PROGRESS else 'OFF'}")
    print(f"  Verbose Output: {'ON' if VERBOSE_OUTPUT else 'OFF'}")
    print("=" * 50)
    print("Listening for speech... (Press Ctrl+C to stop)")
    print()
    
    try:
        # Set up audio input stream
        with sd.InputStream(
            samplerate=WHISPER_SAMPLE_RATE,
            channels=1,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            callback=handle_audio_input
        ):
            # Main processing loop
            while True:
                time.sleep(0.1)
                
    except KeyboardInterrupt:
        # Handle graceful shutdown
        print("\n🛑 Stopped by user")
        print_session_summary()


if __name__ == "__main__":
    main()