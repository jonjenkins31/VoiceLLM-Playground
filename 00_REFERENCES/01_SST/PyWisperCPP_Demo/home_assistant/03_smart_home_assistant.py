#!/usr/bin/env python3
"""
Smart Home Assistant with Wake Word Detection

This script implements a smart home assistant that:
1. Listens for a wake word (e.g., "Hey Assistant")
2. Transcribes user commands after wake word detection
3. Returns to standby after a period of inactivity
4. Provides clean command output for LLM processing

Features:
- Wake word detection with configurable phrases
- Command transcription with timing
- Standby mode with automatic timeout
- Clean logging and command output
- Performance tracking and statistics
- Debug mode to see all transcribed audio
"""

import argparse
import sys
import logging
import time
import queue
import numpy as np
import sounddevice as sd
import webrtcvad
from datetime import datetime
from difflib import SequenceMatcher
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
VAD_BUFFER_SECONDS = 1        # Extra seconds to wait after VAD silence before processing

# Model settings
MODEL_NAME = "medium.en"          # Whisper model to use

# Assistant settings
WAKE_WORDS = ["hey assistant", "ok assistant"]  # Wake word phrases (case insensitive)
WAKE_WORD_SIMILARITY = 0.7     # Minimum similarity for wake word detection
COMMAND_TIMEOUT = 60.0          # Seconds of silence before returning to standby (1 minute)
WAKE_WINDOW_MS = 3000          # Window to listen for wake word (ms)
COMMAND_WINDOW_MS = 8000        # Window to listen for command (ms)
STOP_PHRASES = ["hey assistant stop", "stop", "goodbye", "exit", "quit"]  # Phrases to end conversation

# Logging settings
LOG_LEVEL = logging.INFO         # Set to logging.DEBUG for verbose output
SHOW_PROGRESS = False           # Show transcription progress updates
DEBUG_ALL_AUDIO = True          # Show all transcribed audio (even non-commands)
SHOW_WARNINGS = True            # Show warning messages (state changes, etc.)
SHOW_DEBUG = False              # Show detailed scrolling debug messages
SHOW_REALTIME_STATUS = True     # Show a single-line, real-time status bar


# =============================================================================
# LOGGING SETUP
# =============================================================================

# Configure logger
logger = logging.getLogger("assistant")

# Set log level based on debug settings
if SHOW_DEBUG:
    logger.setLevel(logging.DEBUG)
elif SHOW_WARNINGS:
    logger.setLevel(logging.WARNING)
else:
    logger.setLevel(logging.INFO)  # Always show INFO messages (wake word, commands)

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
current_state = "standby"  # standby, listening, processing, command_listening, conversation

# Speech recognition components
vad_detector = webrtcvad.Vad(VAD_MODE)
whisper_model = Model(MODEL_NAME, print_realtime=False, single_segment=True)

# Performance tracking
total_commands = 0
total_audio_duration = 0.0
total_processing_time = 0.0
session_start_time = time.time()

# Assistant state tracking
wake_word_detected_time = None
last_command_time = None
current_command_text = ""
conversation_start_time = None
conversation_command_count = 0
last_speech_time = None
last_vad_debug_time = None


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def update_state(new_state):
    """Update the current state and log the transition."""
    global current_state
    if SHOW_REALTIME_STATUS:
        sys.stdout.write("\n")
        sys.stdout.flush()
    if new_state != current_state:
        if SHOW_WARNINGS:
            logger.warning(f"State changed from '{current_state}' to '{new_state}'")
        current_state = new_state
        if SHOW_DEBUG:
            logger.debug(f"Current state: {current_state}, Queue size: {audio_queue.qsize()}, Silence: {silence_counter}")


def convert_audio_for_vad(audio_block):
    """Convert float32 audio to 16-bit PCM for VAD processing."""
    int16_audio = (audio_block.flatten() * 32767).astype(np.int16)
    return int16_audio.tobytes()


def rms_to_bar(rms, max_rms=0.1, bar_width=20):
    """Create a text-based bar graph for RMS energy."""
    # Clamp RMS to avoid overly long bars for loud noises
    rms = min(rms, max_rms)
    bar_level = int((rms / max_rms) * bar_width)
    # Use a block character for the bar
    bar = '▋' * bar_level + ' ' * (bar_width - bar_level)
    return f"[{bar}]"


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


def check_wake_word(text):
    """Check if the transcribed text contains any of the wake words."""
    text_lower = text.lower().strip()
    
    best_similarity = 0.0
    wake_word_found = False
    detected_wake_word = None
    
    # Check each wake word
    for wake_word in WAKE_WORDS:
        wake_lower = wake_word.lower().strip()
        
        # Calculate similarity
        similarity = SequenceMatcher(None, text_lower, wake_lower).ratio()
        
        # Check if wake word is contained in the text
        if wake_lower in text_lower:
            wake_word_found = True
            detected_wake_word = wake_word
            best_similarity = max(best_similarity, similarity)
    
    return wake_word_found, best_similarity, detected_wake_word


def check_stop_phrase(text):
    """Check if the text contains a stop phrase to end conversation."""
    text_lower = text.lower().strip()
    
    for phrase in STOP_PHRASES:
        if phrase.lower() in text_lower:
            return True
    
    return False


def transcribe_audio_debug(audio_chunks):
    """Transcribe audio for debugging purposes (shows all audio)."""
    if not audio_chunks:
        return None
    
    # Prepare audio for transcription
    combined_audio = np.concatenate(audio_chunks)
    audio_duration = len(combined_audio) / WHISPER_SAMPLE_RATE
    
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
    start_time = time.time()
    whisper_model.transcribe(padded_audio, new_segment_callback=segment_callback, progress_callback=progress_callback)
    processing_time = time.time() - start_time
    
    # Combine segments
    full_text = " ".join([segment.text.strip() for segment in segments]).strip()
    
    if full_text:
        if SHOW_REALTIME_STATUS:
            sys.stdout.write("\n")
            sys.stdout.flush()
        print(f"🎤 HEARD: '{full_text}' ({format_duration(audio_duration)}, {format_duration(processing_time)})")
    
    return full_text


def print_command_results(audio_duration, processing_time, text, segments_count):
    """Print command results and statistics."""
    global total_commands, total_audio_duration, total_processing_time
    
    if SHOW_REALTIME_STATUS:
        sys.stdout.write("\n")
        sys.stdout.flush()

    # Update global statistics
    total_commands += 1
    total_audio_duration += audio_duration
    total_processing_time += processing_time
    
    # Calculate text statistics
    word_count, char_count = calculate_text_statistics(text)
    
    # Calculate real-time factor
    real_time_factor = processing_time / audio_duration if audio_duration > 0 else 0
    
    # Print command results
    logger.info(f"COMMAND #{total_commands} DETECTED")
    logger.info(f"Command: {text}")
    logger.info(f"Words: {word_count}, Characters: {char_count}")
    logger.info(f"Audio: {format_duration(audio_duration)}, Processing: {format_duration(processing_time)}")
    logger.info(f"RTF: {real_time_factor:.2f}x, Segments: {segments_count}")
    
    # Print clean command for LLM processing
    print(f"\n🤖 COMMAND OUTPUT: {text}")
    print("-" * 50)
    
    # Session statistics
    session_duration = time.time() - session_start_time
    avg_rtf = total_processing_time / total_audio_duration if total_audio_duration > 0 else 0
    logger.info(f"SESSION - Commands: {total_commands}, Audio: {format_duration(total_audio_duration)}")
    logger.info(f"SESSION - Avg RTF: {avg_rtf:.2f}x, Duration: {format_duration(session_duration)}")


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def process_wake_word_detection():
    """Process audio to detect wake word and potentially extract command."""
    global wake_word_detected_time, current_command_text, last_command_time, conversation_start_time, conversation_command_count
    
    # Collect audio chunks
    audio_chunks = []
    while not audio_queue.empty():
        chunk = audio_queue.get().flatten()
        audio_chunks.append(chunk)
    
    if not audio_chunks:
        return False

    # Prepare audio for transcription
    combined_audio = np.concatenate(audio_chunks)
    audio_duration = len(combined_audio) / WHISPER_SAMPLE_RATE
    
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
    start_time = time.time()
    whisper_model.transcribe(padded_audio, new_segment_callback=segment_callback, progress_callback=progress_callback)
    processing_time = time.time() - start_time
    
    # Combine segments
    full_text = " ".join([segment.text.strip() for segment in segments]).strip()
    
    if full_text:
        # Check for wake word
        wake_word_found, similarity, detected_wake_word = check_wake_word(full_text)
        
        logger.debug(f"Wake word check: '{full_text}' (similarity: {similarity:.2f})")
        
        if wake_word_found and similarity >= WAKE_WORD_SIMILARITY:
            wake_word_detected_time = time.time()
            if SHOW_REALTIME_STATUS:
                sys.stdout.write("\n")
                sys.stdout.flush()
            print(f"🔔 Wake word detected: '{detected_wake_word}' (similarity: {similarity:.2f})")
            
            # Check if there's a command after the wake word
            text_lower = full_text.lower().strip()
            
            # Try to extract command after wake word
            if detected_wake_word and detected_wake_word.lower() in text_lower:
                wake_index = text_lower.find(detected_wake_word.lower())
                command_start = wake_index + len(detected_wake_word)
                command_text = full_text[command_start:].strip()
                
                # Remove common separators and extra whitespace
                command_text = command_text.strip('.,!?').strip()
                
                if command_text:
                    # We have a wake word + command in one utterance
                    current_command_text = command_text
                    last_command_time = time.time()
                    
                    # Start conversation mode
                    if conversation_start_time is None:
                        conversation_start_time = time.time()
                        conversation_command_count = 0
                        logger.info("Starting conversation mode...")
                    
                    conversation_command_count += 1
                    if SHOW_REALTIME_STATUS:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                    print(f"🔔 Wake word + command detected: '{command_text}' (conversation command #{conversation_command_count})")
                    print_command_results(audio_duration, processing_time, command_text, len(segments))
                    return True
                else:
                    # Just wake word, wait for command
                    if SHOW_REALTIME_STATUS:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                    print("🔔 Wake word detected, waiting for command...")
                    return True
            else:
                print("🔔 Wake word detected, waiting for command...")
                return True
        else:
            logger.debug(f"Wake word not detected (similarity: {similarity:.2f})")
    
    return False


def process_command():
    """Process audio to transcribe user command."""
    global last_command_time, current_command_text, conversation_command_count
    
    # Collect audio chunks
    audio_chunks = []
    while not audio_queue.empty():
        chunk = audio_queue.get().flatten()
        audio_chunks.append(chunk)
    
    if not audio_chunks:
        return

    # Prepare audio for transcription
    combined_audio = np.concatenate(audio_chunks)
    audio_duration = len(combined_audio) / WHISPER_SAMPLE_RATE
    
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
    start_time = time.time()
    whisper_model.transcribe(padded_audio, new_segment_callback=segment_callback, progress_callback=progress_callback)
    processing_time = time.time() - start_time
    
    # Combine segments
    full_text = " ".join([segment.text.strip() for segment in segments]).strip()
    
    if full_text:
        # Check for stop phrases
        if check_stop_phrase(full_text):
            print(f"🛑 Stop phrase detected: '{full_text}' - ending conversation")
            print_command_results(audio_duration, processing_time, full_text, len(segments))
            return "stop"
        
        current_command_text = full_text
        last_command_time = time.time()
        
        # Update conversation tracking
        if conversation_start_time is not None:
            conversation_command_count += 1
            print(f"💬 Follow-up command: '{full_text}' (conversation command #{conversation_command_count})")
        else:
            print(f"💬 Command: '{full_text}'")
        
        print_command_results(audio_duration, processing_time, full_text, len(segments))
    else:
        if SHOW_WARNINGS:
            logger.warning("No command transcribed (silence or unclear audio)")
    
    return "continue"


def handle_audio_input(indata, frames, time_info, status):
    """Handle incoming audio blocks and manage assistant state."""
    global silence_counter, last_speech_time, last_vad_debug_time

    # Report audio issues
    if status and SHOW_WARNINGS:
        logger.warning(f"Audio status: {status}")

    # Calculate audio energy to help debug microphone issues
    rms = np.sqrt(np.mean(indata**2))

    # Convert audio for VAD processing
    pcm_audio = convert_audio_for_vad(indata)
    
    # Check for speech activity using VAD
    is_speech = vad_detector.is_speech(pcm_audio, WHISPER_SAMPLE_RATE)
    
    if SHOW_DEBUG:
        logger.debug(f"Audio chunk | RMS: {rms:.4f} | VAD Speech: {is_speech}")

    if is_speech:
        audio_queue.put(indata.copy())
        silence_counter = 0
        last_speech_time = time.time()
        last_vad_debug_time = None  # Reset VAD debug timer when speech is detected
        
        # Update state based on current mode
        if current_state == "standby":
            update_state("listening")
        elif current_state == "listening":
            # Already listening, continue
            pass
        elif current_state == "command_listening":
            # Continue listening for command
            pass
        elif current_state == "conversation":
            # Continue listening for follow-up commands
            pass
        elif current_state == "processing":
            update_state("conversation")
    else:
        silence_counter += 1
        
        # Check if enough time has passed since last speech (VAD buffer)
        current_time = time.time()
        should_process = False
        
        if last_speech_time is not None:
            time_since_speech = current_time - last_speech_time
            should_process = time_since_speech >= VAD_BUFFER_SECONDS
            if not should_process and SHOW_DEBUG:
                # Only show VAD buffer message every 0.5 seconds to reduce spam
                if last_vad_debug_time is None or (current_time - last_vad_debug_time) >= 0.5:
                    logger.debug(f"VAD buffer: waiting {VAD_BUFFER_SECONDS - time_since_speech:.1f}s more")
                    last_vad_debug_time = current_time
        else:
            should_process = True  # No speech detected yet
        
        # Handle silence based on current state
        if current_state == "listening":
            # Check if we have enough audio to process and enough silence
            if audio_queue.qsize() >= MIN_QUEUE_SIZE and should_process:
                update_state("processing")
                
                # Debug: Show all audio in listening mode
                if DEBUG_ALL_AUDIO:
                    audio_chunks = []
                    temp_queue = queue.Queue()
                    while not audio_queue.empty():
                        chunk = audio_queue.get()
                        audio_chunks.append(chunk.flatten())
                        temp_queue.put(chunk)
                    # Put chunks back in queue
                    while not temp_queue.empty():
                        audio_queue.put(temp_queue.get())
                    
                    if audio_chunks:
                        transcribe_audio_debug(audio_chunks)
                
                wake_detected = process_wake_word_detection()
                
                if wake_detected:
                    # Wake word detected, transition to command listening
                    update_state("command_listening")
                else:
                    # No wake word, return to standby
                    update_state("standby")
                    
        elif current_state == "command_listening":
            # We're listening for a command after wake word
            if audio_queue.qsize() >= MIN_QUEUE_SIZE and should_process:
                update_state("processing")
                
                # Debug: Show all audio in command listening mode
                if DEBUG_ALL_AUDIO:
                    audio_chunks = []
                    temp_queue = queue.Queue()
                    while not audio_queue.empty():
                        chunk = audio_queue.get()
                        audio_chunks.append(chunk.flatten())
                        temp_queue.put(chunk)
                    # Put chunks back in queue
                    while not temp_queue.empty():
                        audio_queue.put(temp_queue.get())
                    
                    if audio_chunks:
                        transcribe_audio_debug(audio_chunks)
                
                result = process_command()
                if result == "stop":
                    # Stop phrase detected, end conversation
                    end_conversation()
                    update_state("standby")
                    if SHOW_WARNINGS:
                        logger.info("Conversation ended by stop phrase")
                else:
                    # Continue conversation
                    update_state("conversation")
                    if SHOW_WARNINGS:
                        logger.info("Entering conversation mode")
                
        elif current_state == "conversation":
            # We're in conversation mode, listening for follow-up commands
            if audio_queue.qsize() >= MIN_QUEUE_SIZE and should_process:
                update_state("processing")
                
                # Debug: Show all audio in conversation mode
                if DEBUG_ALL_AUDIO:
                    audio_chunks = []
                    temp_queue = queue.Queue()
                    while not audio_queue.empty():
                        chunk = audio_queue.get()
                        audio_chunks.append(chunk.flatten())
                        temp_queue.put(chunk)
                    # Put chunks back in queue
                    while not temp_queue.empty():
                        audio_queue.put(temp_queue.get())
                    
                    if audio_chunks:
                        transcribe_audio_debug(audio_chunks)
                
                result = process_command()
                if result == "stop":
                    # Stop phrase detected, end conversation
                    end_conversation()
                    update_state("standby")
                    if SHOW_WARNINGS:
                        logger.info("Conversation ended by stop phrase")
                else:
                    # Continue conversation
                    update_state("conversation")
                    if SHOW_WARNINGS:
                        logger.info("Continuing conversation mode")
                
        elif current_state == "processing":
            # We're processing a command after wake word
            if audio_queue.qsize() >= MIN_QUEUE_SIZE and should_process:
                
                # Debug: Show all audio in processing mode
                if DEBUG_ALL_AUDIO:
                    audio_chunks = []
                    temp_queue = queue.Queue()
                    while not audio_queue.empty():
                        chunk = audio_queue.get()
                        audio_chunks.append(chunk.flatten())
                        temp_queue.put(chunk)
                    # Put chunks back in queue
                    while not temp_queue.empty():
                        audio_queue.put(temp_queue.get())
                    
                    if audio_chunks:
                        transcribe_audio_debug(audio_chunks)
                
                result = process_command()
                if result == "stop":
                    # Stop phrase detected, end conversation
                    end_conversation()
                    update_state("standby")
                    if SHOW_WARNINGS:
                        logger.info("Conversation ended by stop phrase")
                else:
                    # Continue conversation
                    update_state("conversation")
                    if SHOW_WARNINGS:
                        logger.info("Entering conversation mode")


def check_timeout():
    """Check if we should return to standby due to timeout."""
    global wake_word_detected_time, last_command_time, conversation_start_time, conversation_command_count
    
    current_time = time.time()
    
    # Check wake word timeout (when waiting for command)
    if (current_state == "command_listening" and 
        wake_word_detected_time and 
        (current_time - wake_word_detected_time) > COMMAND_TIMEOUT):
        logger.info("Command timeout - returning to standby")
        wake_word_detected_time = None
        update_state("standby")
        return True
    
    # Check conversation timeout (when in conversation mode)
    if (current_state == "conversation" and 
        last_command_time and 
        (current_time - last_command_time) > COMMAND_TIMEOUT):
        logger.info("Conversation timeout - returning to standby")
        end_conversation()
        last_command_time = None
        update_state("standby")
        return True
    
    # Check command timeout
    if last_command_time and (current_time - last_command_time) > COMMAND_TIMEOUT:
        logger.info("Command timeout - returning to standby")
        last_command_time = None
        update_state("standby")
        return True
    
    return False


def end_conversation():
    """End the current conversation and reset conversation state."""
    global conversation_start_time, conversation_command_count
    
    if conversation_start_time is not None:
        conversation_duration = time.time() - conversation_start_time
        logger.info(f"Conversation ended - Duration: {format_duration(conversation_duration)}, Commands: {conversation_command_count}")
        conversation_start_time = None
        conversation_command_count = 0


def print_session_summary():
    """Print final session statistics."""
    session_duration = time.time() - session_start_time
    
    if total_commands > 0:
        avg_rtf = total_processing_time / total_audio_duration
        
        logger.info("FINAL SESSION STATISTICS:")
        logger.info(f"Total Commands: {total_commands}")
        logger.info(f"Total Audio Duration: {format_duration(total_audio_duration)}")
        logger.info(f"Total Processing Time: {format_duration(total_processing_time)}")
        logger.info(f"Average RTF: {avg_rtf:.2f}x")
        logger.info(f"Session Duration: {format_duration(session_duration)}")
    else:
        logger.info("No commands were processed during this session.")


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application function."""
    parser = argparse.ArgumentParser(description="Smart Home Assistant with Wake Word Detection")
    parser.add_argument(
        "--list-devices", action="store_true",
        help="List available audio devices and exit."
    )
    parser.add_argument(
        "--device", type=int, default=None,
        help="Input device ID (use --list-devices to see available devices)."
    )
    args = parser.parse_args()

    if args.list_devices:
        print("Available audio devices:")
        print(sd.query_devices())
        return

    logger.info("Smart Home Assistant - Wake Word Detection System")
    logger.info(f"Wake words: {', '.join(WAKE_WORDS)} (similarity threshold: {WAKE_WORD_SIMILARITY})")
    logger.info(f"Command timeout: {COMMAND_TIMEOUT}s")
    logger.info(f"VAD buffer: {VAD_BUFFER_SECONDS}s (prevents mid-sentence cuts)")
    logger.info(f"Stop phrases: {', '.join(STOP_PHRASES)}")
    logger.info(f"Debug all audio: {'ON' if DEBUG_ALL_AUDIO else 'OFF'}")
    logger.info(f"Show warnings: {'ON' if SHOW_WARNINGS else 'OFF'}")
    logger.info(f"Show debug: {'ON' if SHOW_DEBUG else 'OFF'}")
    logger.info("Listening for wake words... (Press Ctrl+C to stop)")
    logger.info("Conversation mode: Say 'hey assistant' or 'ok assistant' then continue with follow-up commands")
    logger.info("End conversation: Say 'hey assistant stop' or wait 1 minute of silence")
    logger.debug(f"Model: {MODEL_NAME}, VAD Mode: {VAD_MODE}, Block Size: {BLOCK_MS}ms")
    update_state("standby")
    
    try:
        with sd.InputStream(
            device=args.device,
            samplerate=WHISPER_SAMPLE_RATE,
            channels=1,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            callback=handle_audio_input
        ):
            while True:
                # Check for timeouts
                check_timeout()
                time.sleep(0.1)
    except KeyboardInterrupt:
        logger.warning("Stopped by user")
        print_session_summary()


if __name__ == "__main__":
    main() 