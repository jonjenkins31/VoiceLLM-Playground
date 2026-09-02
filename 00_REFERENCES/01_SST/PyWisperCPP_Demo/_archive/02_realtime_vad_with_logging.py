#!/usr/bin/env python3
"""
Real-time Speech Recognition with Logging

This script provides real-time speech transcription with comprehensive logging.
It uses voice activity detection (VAD) and logs all state transitions and performance metrics.

Features:
- Real-time speech detection and transcription
- Comprehensive logging with timestamps
- Performance tracking and statistics
- Configurable output levels
"""

import logging
import time
import queue
import numpy as np
import sounddevice as sd
import webrtcvad
from datetime import datetime
from pywhispercpp.model import Model
from pywhispercpp.constants import WHISPER_SAMPLE_RATE


# =============================================================================
# CONFIGURATION
# =============================================================================

# Voice Activity Detection settings
VAD_MODE = 2                    # VAD aggressiveness (0=permissive, 3=strict)
BLOCK_MS = 30                   # Audio block size in milliseconds
BLOCK_SIZE = int(WHISPER_SAMPLE_RATE * BLOCK_MS / 1000)
SILENCE_FRAMES = 10             # Silent frames before processing
MIN_QUEUE_SIZE = 10             # Minimum audio chunks before transcription

# Model settings
MODEL_NAME = "medium.en"          # Whisper model to use

# Logging settings
LOG_LEVEL = logging.INFO         # Set to logging.DEBUG for verbose output
SHOW_PROGRESS = False           # Show transcription progress updates


# =============================================================================
# LOGGING SETUP
# =============================================================================

# Configure logger
logger = logging.getLogger("kokorostt")
logger.setLevel(LOG_LEVEL)

# Custom formatter with precise timestamps
class CustomFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        # Format: HH:MM:SS.mmm
        return datetime.fromtimestamp(record.created).strftime('%H:%M:%S.%f')[:-3]

formatter = CustomFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console = logging.StreamHandler()
console.setFormatter(formatter)
logger.addHandler(console)


# =============================================================================
# GLOBAL VARIABLES
# =============================================================================

# Audio processing
audio_queue = queue.Queue()
silence_counter = 0
current_state = "listening"

# Speech recognition components
vad_detector = webrtcvad.Vad(VAD_MODE)
whisper_model = Model(MODEL_NAME, print_realtime=False, single_segment=True)

# Performance tracking
total_transcriptions = 0
total_audio_duration = 0.0
total_processing_time = 0.0
session_start_time = time.time()

# Recording tracking
recording_start_time = None
recording_progress_interval = 0.5


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def update_state(new_state):
    """Update the current state and log the transition."""
    global current_state
    if new_state != current_state:
        logger.warning(f"State changed from '{current_state}' to '{new_state}'")
        current_state = new_state


def convert_audio_for_vad(audio_block):
    """Convert float32 audio to 16-bit PCM for VAD processing."""
    int16_audio = (audio_block.flatten() * 32767).astype(np.int16)
    return int16_audio.tobytes()


def format_duration(seconds):
    """Format duration in a human-readable way."""
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        remaining_seconds = seconds % 60
        return f"{minutes}m {remaining_seconds:.1f}s"


def calculate_text_statistics(text):
    """Calculate word and character counts for the given text."""
    if not text.strip():
        return 0, 0
    
    words = text.split()
    word_count = len(words)
    character_count = len(text)
    
    return word_count, character_count


def print_transcription_results(audio_duration, processing_time, text, segments_count):
    """Print compact transcription results with statistics."""
    global total_transcriptions, total_audio_duration, total_processing_time
    
    # Update global statistics
    total_transcriptions += 1
    total_audio_duration += audio_duration
    total_processing_time += processing_time
    
    # Calculate text statistics
    word_count, char_count = calculate_text_statistics(text)
    
    # Calculate real-time factor
    real_time_factor = processing_time / audio_duration if audio_duration > 0 else 0
    
    # Print compact results
    logger.info(f"TRANSCRIPTION #{total_transcriptions} COMPLETED")
    logger.info(f"Text: {text}")
    logger.info(f"Words: {word_count}, Characters: {char_count}")
    logger.info(f"Audio: {format_duration(audio_duration)}, Processing: {format_duration(processing_time)}")
    logger.info(f"RTF: {real_time_factor:.2f}x, Segments: {segments_count}")
    
    # Session statistics
    session_duration = time.time() - session_start_time
    avg_rtf = total_processing_time / total_audio_duration if total_audio_duration > 0 else 0
    logger.info(f"SESSION - Total: {total_transcriptions}, Audio: {format_duration(total_audio_duration)}")
    logger.info(f"SESSION - Avg RTF: {avg_rtf:.2f}x, Duration: {format_duration(session_duration)}")


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def process_audio_buffer():
    """Process accumulated audio buffer and transcribe it."""
    update_state("transcribing")
    logger.debug("Starting transcription")
    start_time = time.time()

    # Collect audio chunks
    audio_chunks = []
    while not audio_queue.empty():
        chunk = audio_queue.get().flatten()
        audio_chunks.append(chunk)
    
    if not audio_chunks:
        logger.debug("No audio to transcribe")
        return

    # Prepare audio for transcription
    combined_audio = np.concatenate(audio_chunks)
    audio_duration = len(combined_audio) / WHISPER_SAMPLE_RATE
    logger.debug(f"Audio length: {len(combined_audio)} samples ({audio_duration:.2f}s)")

    # Add padding for better transcription
    padded_audio = np.concatenate([combined_audio, np.zeros(WHISPER_SAMPLE_RATE)])
    segments = []
    
    def segment_callback(segment):
        segments.append(segment)
    
    def progress_callback(progress):
        """Handle transcription progress updates."""
        if SHOW_PROGRESS:
            capped_progress = min(progress, 100)
            logger.debug(f"Progress: {capped_progress}%")
    
    # Perform transcription
    whisper_model.transcribe(padded_audio, new_segment_callback=segment_callback, progress_callback=progress_callback)
    processing_time = time.time() - start_time
    logger.debug(f"Transcription completed in {processing_time:.2f}s")
    
    # Combine segments and display results
    full_text = " ".join([segment.text.strip() for segment in segments]).strip()
    
    if full_text:
        print_transcription_results(audio_duration, processing_time, full_text, len(segments))
    else:
        logger.warning("No text transcribed (silence or unclear audio)")

    logger.debug("Returning to listening state")
    update_state("listening")


def handle_audio_input(indata, frames, time_info, status):
    """Handle incoming audio blocks and manage VAD state."""
    global silence_counter, recording_start_time

    # Report audio issues
    if status:
        logger.warning(f"Audio status: {status}")

    # Convert audio for VAD processing
    pcm_audio = convert_audio_for_vad(indata)
    
    # Check for speech activity
    if vad_detector.is_speech(pcm_audio, WHISPER_SAMPLE_RATE):
        if current_state != "recording":
            logger.warning("Voice activity detected - Recording started")
            recording_start_time = time.time()
            update_state("recording")
            logger.debug("Waiting for recording to stop")

        # every-block cap: the silence-branch check never runs during
        # continuous speech, which kept these deaf even with a cap there
        if audio_queue.qsize() >= 333:
            process_audio_buffer()
        audio_queue.put(indata.copy())
        silence_counter = 0
        
        # Show recording progress periodically
        if recording_start_time and (time.time() - recording_start_time) % recording_progress_interval < 0.1:
            recording_duration = time.time() - recording_start_time
            queue_size = audio_queue.qsize()
            logger.debug(f"Recording: {format_duration(recording_duration)} ({queue_size} chunks)")
    else:
        silence_counter += 1
        if (silence_counter >= SILENCE_FRAMES and audio_queue.qsize() >= MIN_QUEUE_SIZE) \
                or audio_queue.qsize() >= 333:  # HARD CAP: continuous speech never yields consecutive silence, so without this the queue grew forever and nothing ever decoded
            recording_duration = time.time() - recording_start_time if recording_start_time else 0
            logger.warning(f"Recording stopped - Processing audio (Duration: {format_duration(recording_duration)})")
            logger.debug(f"Audio queue size: {audio_queue.qsize()} chunks")
            update_state("inactive")
            process_audio_buffer()
            silence_counter = 0
            recording_start_time = None


def print_session_summary():
    """Print final session statistics."""
    session_duration = time.time() - session_start_time
    
    if total_transcriptions > 0:
        avg_rtf = total_processing_time / total_audio_duration
        
        logger.info("FINAL SESSION STATISTICS:")
        logger.info(f"Total Transcriptions: {total_transcriptions}")
        logger.info(f"Total Audio Duration: {format_duration(total_audio_duration)}")
        logger.info(f"Total Processing Time: {format_duration(total_processing_time)}")
        logger.info(f"Average RTF: {avg_rtf:.2f}x")
        logger.info(f"Session Duration: {format_duration(session_duration)}")
    else:
        logger.info("No transcriptions performed during this session.")


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application function."""
    logger.info("KokoroSTT - Real-time Speech Recognition with Logging")
    logger.info("Listening for speech (CTRL+C to stop)...")
    logger.debug(f"Model: {MODEL_NAME}, VAD Mode: {VAD_MODE}, Block Size: {BLOCK_MS}ms")
    update_state("listening")
    
    try:
        with sd.InputStream(
            samplerate=WHISPER_SAMPLE_RATE,
            channels=1,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            callback=handle_audio_input
        ):
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        logger.warning("Stopped by user")
        print_session_summary()


if __name__ == "__main__":
    main()