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
import collections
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
# Terminal palette + meter, ported from 01_Home_Assistant_Command.py — the
# console this file now mirrors. Presentation only; no logic below changed.
BOLD = "\033[1m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"


def level_bar(level, threshold, width=18):
    ceiling = max(0.05, threshold * 2.0)
    filled = min(width, round(width * level / ceiling))
    return "#" * filled + "-" * (width - filled)


VAD_MODE = 2                    # VAD aggressiveness (0=permissive, 3=strict)
BLOCK_MS = 30                   # Audio block size in milliseconds
BLOCK_SIZE = int(WHISPER_SAMPLE_RATE * BLOCK_MS / 1000)
SILENCE_FRAMES = 10             # Silent frames before processing
MIN_QUEUE_SIZE = 10             # Minimum audio chunks before transcription
VAD_BUFFER_SECONDS = 0.5      # 01's value. A full second of quiet almost never occurs
                              # in continuous speech, so utterances piled up unheard.
# The CoreAudio default currently carries program audio on this Mac. Resolve
# the verified physical voice microphone by name; no command-line flag needed.
DEFAULT_INPUT_DEVICE = "HD Pro Webcam C920"
# 1.35/+0.008 are 01's calibration constants — the app that works first try.
# 2.25/+0.015 set the bar almost twice as high from the same room: with any
# audio playing during the calibration second, threshold landed at 0.113,
# a level normal speech never reaches. Deaf by arithmetic.
VAD_NOISE_MULTIPLIER = 1.35
VAD_NOISE_MARGIN = 0.008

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
DEBUG_ALL_AUDIO = False         # Avoid transcribing every utterance twice.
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
else:
    # INFO includes the startup/listening instructions as well as warnings.
    # The old WARNING level hid every indication that the mic was ready.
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
current_state = "standby"  # standby, listening, processing, command_listening, conversation

# Speech recognition components
vad_detector = webrtcvad.Vad(VAD_MODE)
# 01's decode levers: temperature_inc=0.0 disables the low-confidence retry
# ladder (the single biggest per-utterance cost) and max_tokens caps a
# runaway decode. This is why 01's commits feel immediate.
whisper_model = Model(MODEL_NAME, print_realtime=False, n_threads=4,
                      max_tokens=32, temperature_inc=0.0)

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
vad_energy_threshold = 0.012


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def resolve_input_device(choice=None):
    """Resolve the configured mic by name, falling back to CoreAudio default."""
    devices = sd.query_devices()
    if isinstance(choice, str):
        needle = choice.strip().lower()
        matches = [
            (index, info)
            for index, info in enumerate(devices)
            if info["max_input_channels"] > 0 and needle in info["name"].lower()
        ]
        if not matches:
            raise ValueError(f"No input microphone matches {choice!r}")
        choice = matches[0][0]
    if choice is None or choice == -1:
        choice = int(sd.default.device[0])
    index = int(choice)
    info = dict(sd.query_devices(index))
    if info["max_input_channels"] < 1:
        raise ValueError(f"Audio device {index} ({info['name']}) has no input channels")
    sd.check_input_settings(
        device=index, channels=1, samplerate=WHISPER_SAMPLE_RATE,
        dtype="float32")
    return index, info


def calibrate_noise_floor(device, seconds=1.0, multiplier=1.35, margin=0.008):
    """Return normalized ``(idle_rms, speech_threshold, peak)``."""
    audio = sd.rec(
        int(WHISPER_SAMPLE_RATE * seconds),
        samplerate=WHISPER_SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device,
        blocking=True,
    )[:, 0]
    noise_rms = float(np.sqrt(np.mean(np.square(audio), dtype=np.float64)))
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    threshold = max(0.012, noise_rms * multiplier, noise_rms + margin)
    return noise_rms, threshold, peak

def update_state(new_state):
    """Update the current state and log the transition."""
    global current_state
    if SHOW_REALTIME_STATUS:
        _clear_meter()
    if new_state != current_state:
        if SHOW_DEBUG:
            logger.debug(f"State changed from '{current_state}' to '{new_state}'")
        current_state = new_state
        # 01's prompts at the moments that matter — the reset back to wake
        # listening is the one the operator actually needs to see
        if new_state == "standby":
            # Throttled: continuous room audio re-arms standby every few
            # seconds, and printing the prompt each time flooded the log —
            # 160 stranded meter rows in a 40 s test. Remind at most once
            # per 15 s; the operator has not forgotten the wake word since.
            global _last_prompt_time
            if time.time() - _last_prompt_time > 15.0:
                _last_prompt_time = time.time()
                print(f"{CYAN}Say the following phrase: {BOLD}{YELLOW}"
                      f"{WAKE_WORDS[0]}{RESET}")
                print(f"{CYAN}Waiting for activation...{RESET}")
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
            _clear_meter()
        print(f"Heard: '{BOLD}{full_text}{RESET}' [decode: {processing_time:.2f}s]")
    
    return full_text


def print_command_results(audio_duration, processing_time, text, segments_count):
    """Print command results and statistics."""
    global total_commands, total_audio_duration, total_processing_time
    
    if SHOW_REALTIME_STATUS:
        _clear_meter()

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
    print(f"\n{BOLD}{GREEN}COMMAND OUTPUT: {text}{RESET}")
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
        if SHOW_REALTIME_STATUS:
            _clear_meter()
        print(f"Prompt heard: '{BOLD}{full_text}{RESET}' [decode: {processing_time:.2f}s]")

        # Check for wake word
        wake_word_found, similarity, detected_wake_word = check_wake_word(full_text)
        
        logger.debug(f"Wake word check: '{full_text}' (similarity: {similarity:.2f})")
        
        if wake_word_found and similarity >= WAKE_WORD_SIMILARITY:
            wake_word_detected_time = time.time()
            if SHOW_REALTIME_STATUS:
                sys.stdout.write("\n")
                sys.stdout.flush()
            print(f"{GREEN}Wake word recognized: '{detected_wake_word}' (sim={similarity:.2f}){RESET}")
            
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
                    print(f"{GREEN}Wake word + command detected: '{command_text}'{RESET}")
                    print_command_results(audio_duration, processing_time, command_text, len(segments))
                    return True
                else:
                    # Just wake word, wait for command
                    if SHOW_REALTIME_STATUS:
                        sys.stdout.write("\n")
                        sys.stdout.flush()
                    print(f"\n{CYAN}Wake word recognized! Listening for command...{RESET}\n")
                    return True
            else:
                print(f"\n{CYAN}Wake word recognized! Listening for command...{RESET}\n")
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
            print(f"{RED}Stop phrase detected. Ending conversation.{RESET}")
            print_command_results(audio_duration, processing_time, full_text, len(segments))
            return "stop"
        
        current_command_text = full_text
        last_command_time = time.time()
        
        # Update conversation tracking
        if conversation_start_time is not None:
            conversation_command_count += 1
            print(f"{BOLD}COMMAND: {full_text}{RESET}")
        else:
            print(f"{BOLD}COMMAND: {full_text}{RESET}")
        
        print_command_results(audio_duration, processing_time, full_text, len(segments))
    else:
        if SHOW_WARNINGS:
            logger.warning("No command transcribed (silence or unclear audio)")
    
    return "continue"


_last_meter_time = 0.0
_meter_active = False
_last_prompt_time = 0.0


def _meter(text):
    """One meter line, overwritten in place."""
    global _meter_active
    sys.stdout.write("\r" + text)
    sys.stdout.flush()
    _meter_active = True


def _clear_meter():
    """Erase the meter before any event print. The old code wrote a NEWLINE
    instead, which promoted every stale meter line into scrollback — the
    duplicate 'Mic [...]' rows. Overwrite with spaces; print on a clean line."""
    global _meter_active
    if _meter_active:
        sys.stdout.write("\r" + " " * 70 + "\r")
        sys.stdout.flush()
        _meter_active = False


_pre_roll = collections.deque(maxlen=10)     # 300 ms of standby audio
_voiced_blocks = 0                           # VOICED count, for the min-size
                                             # checks that qsize can no longer
                                             # serve now silence is captured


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
    # WebRTC alone marks the idle XLR signal as speech on this machine. The
    # calibrated energy gate prevents that false-positive stream from keeping
    # the utterance open forever.
    is_speech = (
        rms >= vad_energy_threshold
        and vad_detector.is_speech(pcm_audio, WHISPER_SAMPLE_RATE)
    )
    
    if SHOW_DEBUG:
        logger.debug(f"Audio chunk | RMS: {rms:.4f} | VAD Speech: {is_speech}")

    # 01's live meter: the single most useful line it printed. Throttled the
    # same 0.18 s; silenced while decoding so result lines stay clean.
    global _last_meter_time
    if SHOW_REALTIME_STATUS and current_state != "processing":
        now_m = time.time()
        if now_m - _last_meter_time >= 0.18:
            _last_meter_time = now_m
            meter = level_bar(rms, vad_energy_threshold)
            flag = "voice" if is_speech else "quiet"
            _meter(f"Mic [{meter}] {rms:.4f} {flag}   ")

    # ── capture, FIXED. The old gate queued only blocks that individually
    # passed energy+WebRTC, so every quiet phoneme — consonants, soft
    # onsets, inter-word gaps — was DELETED from what Whisper heard: 53% of
    # a clean test utterance. 01 works "right off the bat" because it
    # queues everything. Now: VAD drives the state machine only; once
    # awake, every block is captured; in standby a 300 ms pre-roll ring
    # keeps the syllable that wakes us from being clipped.
    global _voiced_blocks
    if current_state == "standby":
        _pre_roll.append(indata.copy())
        if is_speech:
            while _pre_roll:
                audio_queue.put(_pre_roll.popleft())
    else:
        audio_queue.put(indata.copy())

    if is_speech:
        _voiced_blocks += 1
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
            if _voiced_blocks >= MIN_QUEUE_SIZE and should_process:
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
                _voiced_blocks = 0
                
                if wake_detected:
                    # Wake word detected, transition to command listening
                    update_state("command_listening")
                else:
                    # No wake word, return to standby
                    update_state("standby")
            elif should_process:
                # A click or brief VAD false positive used to leave the state
                # stuck in "listening" forever because the queue never reached
                # MIN_QUEUE_SIZE. Discard that fragment and re-arm the wake
                # listener for the next real utterance.
                while not audio_queue.empty():
                    audio_queue.get_nowait()
                _voiced_blocks = 0
                last_speech_time = None
                silence_counter = 0
                update_state("standby")
                    
        elif current_state == "command_listening":
            # We're listening for a command after wake word
            if _voiced_blocks >= MIN_QUEUE_SIZE and should_process:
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
                _voiced_blocks = 0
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
            if _voiced_blocks >= MIN_QUEUE_SIZE and should_process:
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
                _voiced_blocks = 0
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
            if _voiced_blocks >= MIN_QUEUE_SIZE and should_process:
                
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
                _voiced_blocks = 0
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
    global vad_energy_threshold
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

    requested_device = args.device if args.device is not None else DEFAULT_INPUT_DEVICE
    device_index, device_info = resolve_input_device(requested_device)
    print(f"Calibrating {device_info['name']} for one second; remain quiet...")
    noise_floor, vad_energy_threshold, input_peak = calibrate_noise_floor(
        device_index,
        multiplier=VAD_NOISE_MULTIPLIER,
        margin=VAD_NOISE_MARGIN,
    )
    # Calibration assumes the calibration second is NOISE. When media is
    # playing, the "floor" IS speech-level audio (measured live: 0.22 rms ->
    # threshold 0.30, above the audio itself — total deafness). Cap the
    # threshold at the top of the conversational-speech range so a loud
    # room degrades to "hears everything, gates on the wake word" instead
    # of hearing nothing. 01 shares this formula and this failure.
    VAD_THRESHOLD_CAP = 0.055
    if vad_energy_threshold > VAD_THRESHOLD_CAP:
        print(f"{YELLOW}calibrated threshold "
              f"{vad_energy_threshold:.3f} is speech-level — the room was "
              f"not quiet. Capping at {VAD_THRESHOLD_CAP}.{RESET}")
        vad_energy_threshold = VAD_THRESHOLD_CAP


    # 01's boxed banner in place of the logger dump — every number the
    # operator might tune, then the ready block and the instructions
    print(f"\n{BOLD}Smart Home Assistant — Wake Word Detection{RESET}")
    print(f"Model: {CYAN}{MODEL_NAME}{RESET} | VAD mode: {VAD_MODE} | Block: {BLOCK_MS} ms")
    print(f"Wake words: {YELLOW}{', '.join(repr(w) for w in WAKE_WORDS)}{RESET} "
          f"(sim >= {WAKE_WORD_SIMILARITY})")
    print(f"Stop phrases: {', '.join(STOP_PHRASES)}")
    print(f"Wake window: {WAKE_WINDOW_MS} ms | Command window: {COMMAND_WINDOW_MS} ms | "
          f"VAD buffer: {VAD_BUFFER_SECONDS}s | Timeout: {COMMAND_TIMEOUT:.0f}s")
    print(f"{GREEN}Conversation mode: ENABLED{RESET}")
    print(f"\n{GREEN}Microphone: [{device_index}] {device_info['name']}{RESET}")
    print(f"Idle RMS: {noise_floor:.4f} | speech threshold: {vad_energy_threshold:.4f}\n")
    print("==============================")
    print(" Voice Command System Ready! ")
    print("==============================")
    print(f"Say the wake word: '{BOLD}{WAKE_WORDS[0]}{RESET}' to begin.")
    print("Conversation mode: Continue speaking after wake word, say 'stop' to end.")
    print("Press Ctrl+C to exit at any time.\n")
    update_state("standby")
    
    try:
        with sd.InputStream(
            device=device_index,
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
