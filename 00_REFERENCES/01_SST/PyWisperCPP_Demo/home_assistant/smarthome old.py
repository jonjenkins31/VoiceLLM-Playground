#!/usr/bin/env python3
"""
Smart Home Assistant with Wake Word Detection

Streamlined version with two main classes:
1. AssistantLogger - Clean logging system
2. STTProcessor - Speech-to-text processing
"""

import time
import queue
import numpy as np
import sounddevice as sd
import webrtcvad
from datetime import datetime
from difflib import SequenceMatcher
from pywhispercpp.model import Model
from pywhispercpp.constants import WHISPER_SAMPLE_RATE
from enum import Enum
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
import re
import os

# === Shared helpers from command.py ===

BOLD = '\033[1m'
RESET = '\033[0m'
GREEN = '\033[32m'
YELLOW = '\033[33m'
CYAN = '\033[36m'
RED = '\033[31m'

# Color mapping for console log types
LOG_COLORS = {
    "HEARD_RAW": CYAN,
    "HEARD_CLEAN": GREEN,
    "COMMAND": GREEN,
    "RESULTS": YELLOW,
    "ACTION": YELLOW,
    "ERROR": RED,
    "DEBUG": CYAN,
    "STATES": YELLOW,
    "AUDIO": CYAN,
    "WAKE_WORD": GREEN,
}

def fmt_ts():
    """Return formatted timestamp if enabled in CONFIG."""
    if CONFIG["PRINT"].get("TIMESTAMPS", True):
        return time.strftime(CONFIG["PRINT"].get("TIME_FORMAT", "%H:%M:%S"))
    return ""

def print_tag(tag, message):
    """Unified colored console output based on tag."""
    color = LOG_COLORS.get(tag, RESET)
    ts = fmt_ts()
    prefix = f"{ts} " if ts else ""
    print(f"{prefix}{color}[{tag}]{RESET} {message}")

def clean_text(text: str) -> str:
    """Remove bracketed/parenthetical content for cleaner logic."""
    return re.sub(r'\[[^\]]*\]|\([^)]*\)', '', text).strip()

def simple_vad_energy(pcmf32: np.ndarray, frame_length_ms: int = 200) -> bool:
    """Lightweight energy-based VAD used for early-stop decisions."""
    if pcmf32 is None or len(pcmf32) < int(WHISPER_SAMPLE_RATE * frame_length_ms / 1000):
        return False
    frame = pcmf32[-int(WHISPER_SAMPLE_RATE * frame_length_ms / 1000):]
    rms = np.sqrt(np.mean(np.square(frame)))
    return rms > 0.02

def _normalize_tokens(s: str):
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split() if s else []

def _regex_from_tokens(tokens):
    if not tokens:
        return None
    return re.compile(r"\b" + r"\W+".join(map(re.escape, tokens)) + r"\b", re.IGNORECASE)

def find_wake_in_text(text: str, wake: str, aliases=None, min_score: float = 0.7, require_start=False, max_tokens: int = 10):
    """Token-window scan for wake phrase with punctuation tolerance.
    Returns (found, start, end, score).
    """
    aliases = [wake] + (aliases or [])
    text_tokens = _normalize_tokens(text)
    if not text_tokens:
        return False, 0, 0, 0.0
    search_tokens = text_tokens[: (max_tokens or 10)]
    best = (False, 0, 0, 0.0)
    for alias in aliases:
        alias_tokens = _normalize_tokens(alias)
        if not alias_tokens:
            continue
        win_len = len(alias_tokens)
        # exact regex on original text first
        pat = _regex_from_tokens(alias_tokens)
        m = pat.search(text) if pat else None
        if m:
            if not (require_start and m.start() > 4):
                return True, m.start(), m.end(), 1.0
        # fuzzy sliding window over tokens
        for i in range(0, max(1, len(search_tokens) - win_len + 1)):
            if require_start and i != 0:
                continue
            window_tokens = search_tokens[i : i + win_len]
            window_str = " ".join(window_tokens)
            alias_str = " ".join(alias_tokens)
            sc = SequenceMatcher(None, window_str, alias_str).ratio()
            if sc > best[3]:
                pat_w = _regex_from_tokens(window_tokens)
                m2 = pat_w.search(text) if pat_w else None
                if m2:
                    best = (sc >= min_score, m2.start(), m2.end(), sc)
                else:
                    # fall back to approximate char span
                    low = text.lower()
                    idx = low.find(window_tokens[0]) if window_tokens else -1
                    end_idx = idx + len(window_str) if idx != -1 else 0
                    best = (sc >= min_score, max(0, idx), max(0, end_idx), sc)
    return best


# =============================================================================
# CONFIGURATION (inline, no CLI args)
# =============================================================================
CONFIG = {
    # --- Model & Performance ---
    "MODEL_NAME": "medium.en",              # whisper model id
    "N_THREADS": min(4, os.cpu_count() or 1), # CPU threads for pywhispercpp

    # --- Audio Capture ---
    "CAPTURE_ID": -1,           # -1 for default device, else device index
    "BLOCK_MS": 30,             # frame size for audio callback
    "MIN_QUEUE_SIZE": 10,       # min buffered blocks before transcribing
    "VAD_BUFFER_SECONDS": 0.5,  # silence needed before processing a chunk

    # --- Transcription (stored for future use) ---
    "LANGUAGE": "en",
    "TEMPERATURE": 0.4,

    # --- VAD (webrtcvad) ---
    "VAD_MODE": 2,              # 0..3 (3 = most aggressive)
    "VAD_FRAME_MS": 200,        # additional RMS-VAD frame for early-stop logic

    # --- Early-stop windows (compat with command.py; not all used yet) ---
    "PROMPT_MIN_MS": 400,
    "PROMPT_MAX_MS": 3000,
    "PROMPT_SILENCE_MS": 400,
    "CMD_MIN_MS": 700,
    "CMD_MAX_MS": 8000,
    "CMD_SILENCE_MS": 700,

    # --- Wake & conversation ---
    "WAKE_WORD": "hey assistant",
    "WAKE_ALIASES": ["hey assistant", "ok assistant", "okay assistant"],
    "WAKE_WORD_SIMILARITY": 0.7,
    "WAKE_REQUIRE_AT_START": False,
    "WAKE_MAX_TOKENS": 10,
    "STOP_PHRASES": ["hey assistant stop", "stop", "goodbye", "exit", "quit"],
    "COMMAND_TIMEOUT": 60.0,    # seconds

    # --- Output & logging toggles ---
    "PRINT": {
        "HEARD_RAW": True,
        "HEARD_CLEAN": True,
        "COMMAND": True,
        "RESULTS": True,
        "ACTION": True,
        "STATES": True,
        "AUDIO": False,
        "DEBUG": False,
        "TIMESTAMPS": True,
        "TIME_FORMAT": "%H:%M:%S.%f",
    },
}

# Derived constants
BLOCK_SIZE = int(WHISPER_SAMPLE_RATE * CONFIG["BLOCK_MS"] / 1000)


# =============================================================================
# LOGGING SYSTEM
# =============================================================================

class LogEventType(Enum):
    """Event types for the logging system."""
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"
    COMMAND = "command"
    STATE = "state"
    AUDIO = "audio"
    DEBUG = "debug"
    PERFORMANCE = "performance"
    WAKE_WORD = "wake_word"


@dataclass
class LogEvent:
    """Represents a single log event."""
    timestamp: float
    event_type: LogEventType
    message: str
    source: str
    data: Optional[Dict[str, Any]] = None


class AssistantLogger:
    """Clean logging system for the assistant."""
    
    def __init__(self):
        self.events: List[LogEvent] = []
        self.session_start_time = time.time()
        
        # Console filters (driven by CONFIG["PRINT"])
        self.console_filters = {
            LogEventType.ERROR: True,
            LogEventType.WARNING: True,
            LogEventType.INFO: CONFIG["PRINT"].get("RESULTS", True),
            LogEventType.COMMAND: CONFIG["PRINT"].get("COMMAND", True),
            LogEventType.STATE: CONFIG["PRINT"].get("STATES", True),
            LogEventType.WAKE_WORD: CONFIG["PRINT"].get("RESULTS", True),
            LogEventType.AUDIO: CONFIG["PRINT"].get("AUDIO", False),
            LogEventType.DEBUG: CONFIG["PRINT"].get("DEBUG", False),
            LogEventType.PERFORMANCE: CONFIG["PRINT"].get("RESULTS", True),
        }
    
    def log(self, event_type: LogEventType, message: str, source: str = "system", data: Optional[Dict[str, Any]] = None):
        """Log an event."""
        event = LogEvent(
            timestamp=time.time(),
            event_type=event_type,
            message=message,
            source=source,
            data=data
        )
        
        self.events.append(event)
        
        # Console output
        if self.console_filters.get(event_type, False):
            timestamp = datetime.fromtimestamp(event.timestamp).strftime('%H:%M:%S.%f')[:-3]
            print(f"{timestamp} {event.message}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get logging statistics."""
        stats = {
            "total_events": len(self.events),
            "session_duration": time.time() - self.session_start_time,
            "events_by_type": {},
            "events_by_source": {}
        }
        
        for event in self.events:
            event_type = event.event_type.value
            stats["events_by_type"][event_type] = stats["events_by_type"].get(event_type, 0) + 1
            stats["events_by_source"][event.source] = stats["events_by_source"].get(event.source, 0) + 1
        
        return stats


# Convenience functions
def log_error(logger: AssistantLogger, message: str, source: str = "system", data: Dict = None):
    logger.log(LogEventType.ERROR, message, source, data)

def log_warning(logger: AssistantLogger, message: str, source: str = "system", data: Dict = None):
    logger.log(LogEventType.WARNING, message, source, data)

def log_info(logger: AssistantLogger, message: str, source: str = "system", data: Dict = None):
    logger.log(LogEventType.INFO, message, source, data)

def log_command(logger: AssistantLogger, message: str, source: str = "command_processor", data: Dict = None):
    logger.log(LogEventType.COMMAND, message, source, data)

def log_state(logger: AssistantLogger, message: str, source: str = "state_manager", data: Dict = None):
    logger.log(LogEventType.STATE, message, source, data)

def log_wake_word(logger: AssistantLogger, message: str, source: str = "wake_word_detector", data: Dict = None):
    logger.log(LogEventType.WAKE_WORD, message, source, data)

def log_audio(logger: AssistantLogger, message: str, source: str = "audio_processor", data: Dict = None):
    logger.log(LogEventType.AUDIO, message, source, data)

def log_debug(logger: AssistantLogger, message: str, source: str = "debug", data: Dict = None):
    logger.log(LogEventType.DEBUG, message, source, data)

def log_performance(logger: AssistantLogger, message: str, source: str = "performance", data: Dict = None):
    logger.log(LogEventType.PERFORMANCE, message, source, data)


# =============================================================================
# STT PROCESSOR
# =============================================================================

class STTProcessor:
    """Speech-to-text processing with wake word detection."""
    
    def __init__(self, logger: AssistantLogger):
        self.logger = logger
        self.vad_detector = webrtcvad.Vad(CONFIG["VAD_MODE"])
        self.whisper_model = Model(
            CONFIG["MODEL_NAME"],
            n_threads=CONFIG.get("N_THREADS", 4),
            print_realtime=False,
            single_segment=True,
        )
        
        # State tracking
        self.current_state = "standby"  # standby, listening, processing, command_listening, conversation
        self.audio_queue = queue.Queue()
        self.silence_counter = 0
        self.last_speech_time = None
        self.last_vad_debug_time = None
        
        # Wake word tracking
        self.wake_word_detected_time = None
        self.last_command_time = None
        self.conversation_start_time = None
        self.conversation_command_count = 0
        
        # Performance tracking
        self.total_commands = 0
        self.total_audio_duration = 0.0
        self.total_processing_time = 0.0
        self.session_start_time = time.time()
    
    def update_state(self, new_state: str):
        """Update the current state and log the transition."""
        if new_state != self.current_state:
            if CONFIG["PRINT"].get("STATES", True):
                timestamp = datetime.now().strftime(CONFIG["PRINT"]["TIME_FORMAT"])[:-3] if CONFIG["PRINT"].get("TIMESTAMPS", True) else ""
                print(f"{timestamp} [STATE] {self.current_state} → {new_state}")
            self.current_state = new_state
    
    def convert_audio_for_vad(self, audio_block):
        """Convert float32 audio to 16-bit PCM for VAD processing."""
        int16_audio = (audio_block.flatten() * 32767).astype(np.int16)
        return int16_audio.tobytes()
    
    def format_duration(self, seconds):
        """Format duration in a human-readable way."""
        if seconds < 1:
            return f"{seconds*1000:.0f}ms"
        elif seconds < 60:
            return f"{seconds:.2f}s"
        else:
            minutes = int(seconds // 60)
            remaining_seconds = seconds % 60
            return f"{minutes}m {remaining_seconds:.1f}s"

    def check_wake_word(self, text: str):
        """Token-window wake detector with punctuation tolerance.
        Returns: (wake_found: bool, score: float, detected_phrase: str, span: tuple)
        """
        cleaned = clean_text(text)
        found, s, e, score = find_wake_in_text(
            cleaned,
            CONFIG["WAKE_WORD"],
            aliases=CONFIG.get("WAKE_ALIASES", []),
            min_score=CONFIG.get("WAKE_WORD_SIMILARITY", 0.7),
            require_start=CONFIG.get("WAKE_REQUIRE_AT_START", False),
            max_tokens=CONFIG.get("WAKE_MAX_TOKENS", 10),
        )
        phrase = CONFIG["WAKE_WORD"]
        return found, score, phrase, (s, e), cleaned
    
    def check_stop_phrase(self, text: str):
        """Check if the text contains a stop phrase to end conversation."""
        text_lower = text.lower().strip()
        for phrase in CONFIG["STOP_PHRASES"]:
            if phrase.lower() in text_lower:
                return True
        return False
    
    def transcribe_audio(self, audio_chunks):
        """Transcribe audio chunks."""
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
        # Perform transcription
        start_time = time.time()
        self.whisper_model.transcribe(padded_audio, new_segment_callback=segment_callback)
        processing_time = time.time() - start_time
        # Combine segments
        full_text = " ".join([segment.text.strip() for segment in segments]).strip()
        return full_text, audio_duration, processing_time, len(segments)

    # === Conversational methods (were accidentally outside the class) ===
    def process_wake_word_detection(self):
        """Transcribe buffered audio and detect wake; optionally extract command in same utterance.
        On wake only: enter command_listening (conversation) state.
        """
        audio_chunks = []
        while not self.audio_queue.empty():
            audio_chunks.append(self.audio_queue.get().flatten())
        if not audio_chunks:
            return False

        result = self.transcribe_audio(audio_chunks)
        if not result:
            return False
        full_text, audio_duration, processing_time, segments_count = result
        if not full_text:
            return False

        cleaned = clean_text(full_text)
        # Console prints like command.py
        if CONFIG["PRINT"]["HEARD_RAW"]:
            print_tag("HEARD_RAW", full_text)
        if CONFIG["PRINT"]["HEARD_CLEAN"]:
            print_tag("HEARD_CLEAN", cleaned)

        wake_found, score, phrase, span, cleaned_text = self.check_wake_word(full_text)
        if not wake_found or score < CONFIG["WAKE_WORD_SIMILARITY"]:
            if CONFIG["PRINT"]["RESULTS"]:
                print_tag("RESULTS", f"Wake word not recognized (score={score:.2f}).")
            return False

        # Wake recognized
        if CONFIG["PRINT"]["RESULTS"]:
            print_tag("WAKE_WORD", f"'{phrase}' detected (score={score:.2f})")

        s, e = span
        tail = cleaned_text[e:].strip(" .,!?:;-")
        if tail:
            # Wake + inline command in one utterance
            if CONFIG["PRINT"]["COMMAND"]:
                print_tag("COMMAND", tail)
            matched = handle_command_text(tail)
            if CONFIG["PRINT"]["RESULTS"]:
                print_tag("RESULTS", f"{'Action executed' if matched else 'Command extracted (no action)'}")
            # Enter conversation mode for follow-ups
            self.wake_word_detected_time = time.time()
            self.conversation_start_time = self.conversation_start_time or time.time()
            self.conversation_command_count = getattr(self, 'conversation_command_count', 0) + 1
            self.update_state("conversation")
            return True
        else:
            # Just wake word → enter conversation mode and wait for next utterance
            self.wake_word_detected_time = time.time()
            self.conversation_start_time = self.conversation_start_time or time.time()
            self.update_state("command_listening")
            if CONFIG["PRINT"]["RESULTS"]:
                print_tag("RESULTS", "Wake acknowledged. Listening for your command...")
            return True
    
    def process_command(self):
        audio_chunks = []
        while not self.audio_queue.empty():
            audio_chunks.append(self.audio_queue.get().flatten())
        if not audio_chunks:
            return "continue"

        result = self.transcribe_audio(audio_chunks)
        if not result:
            return "continue"
        full_text, audio_duration, processing_time, segments_count = result
        if not full_text:
            return "continue"

        cleaned = clean_text(full_text)
        # Standard prints
        if CONFIG["PRINT"]["HEARD_RAW"]:
            print_tag("HEARD_RAW", full_text)
        if CONFIG["PRINT"]["HEARD_CLEAN"]:
            print_tag("HEARD_CLEAN", cleaned)

        # Stop phrase?
        low = cleaned.lower()
        for phrase in CONFIG["STOP_PHRASES"]:
            if phrase in low:
                if CONFIG["PRINT"]["RESULTS"]:
                    print_tag("RESULTS", "Stop phrase detected → exiting conversation")
                return "stop"

        # In conversation, any utterance is a command
        cmd_text = cleaned
        if CONFIG["PRINT"]["COMMAND"]:
            print_tag("COMMAND", cmd_text)

        matched = handle_command_text(cmd_text)
        if CONFIG["PRINT"]["RESULTS"]:
            print_tag("RESULTS", f"{'Action executed' if matched else 'Command extracted (no action)'}")

        # maintain original metrics output
        self.print_command_results(audio_duration, processing_time, cmd_text, segments_count)
        self.last_command_time = time.time()
        self.conversation_command_count += 1
        return "continue"
    
    def print_command_results(self, audio_duration, processing_time, text, segments_count):
        """Print command results and statistics."""
        # Update global statistics
        self.total_commands += 1
        self.total_audio_duration += audio_duration
        self.total_processing_time += processing_time
        
        # Calculate text statistics
        words = text.split()
        word_count = len(words)
        char_count = len(text)
        
        # Calculate real-time factor
        real_time_factor = processing_time / audio_duration if audio_duration > 0 else 0
        
        # Log command results
        log_command(self.logger, f"COMMAND #{self.total_commands} DETECTED", "command_processor", 
                   {"command_number": self.total_commands, "text": text, "words": word_count, "characters": char_count})
        log_command(self.logger, f"Command: {text}", "command_processor", {"text": text})
        log_performance(self.logger, f"Audio: {self.format_duration(audio_duration)}, Processing: {self.format_duration(processing_time)}", "performance", 
                       {"audio_duration": audio_duration, "processing_time": processing_time})
        log_performance(self.logger, f"RTF: {real_time_factor:.2f}x, Segments: {segments_count}", "performance", 
                       {"rtf": real_time_factor, "segments": segments_count})
        
        # Print clean command for LLM processing
        print(f"\nCOMMAND OUTPUT: {text}")
        print("-" * 50)
        
        # Session statistics
        session_duration = time.time() - self.session_start_time
        avg_rtf = self.total_processing_time / self.total_audio_duration if self.total_audio_duration > 0 else 0
        log_performance(self.logger, f"SESSION - Commands: {self.total_commands}, Audio: {self.format_duration(self.total_audio_duration)}", "performance", 
                       {"total_commands": self.total_commands, "total_audio_duration": self.total_audio_duration})
        log_performance(self.logger, f"SESSION - Avg RTF: {avg_rtf:.2f}x, Duration: {self.format_duration(session_duration)}", "performance", 
                       {"avg_rtf": avg_rtf, "session_duration": session_duration})
    
    def end_conversation(self):
        """End the current conversation and reset conversation state."""
        if self.conversation_start_time is not None:
            conversation_duration = time.time() - self.conversation_start_time
            log_info(self.logger, f"Conversation ended - Duration: {self.format_duration(conversation_duration)}, Commands: {self.conversation_command_count}", 
                    "conversation_manager", {"duration": conversation_duration, "commands": self.conversation_command_count})
            self.conversation_start_time = None
            self.conversation_command_count = 0
    
    def check_timeout(self):
        """Check if we should return to standby due to timeout."""
        current_time = time.time()
        
        # Check wake word timeout (when waiting for command)
        if (self.current_state == "command_listening" and 
            self.wake_word_detected_time and 
            (current_time - self.wake_word_detected_time) > CONFIG["COMMAND_TIMEOUT"]):
            log_info(self.logger, "Command timeout - returning to standby", "timeout_manager")
            self.wake_word_detected_time = None
            self.update_state("standby")
            return True
        
        # Check conversation timeout (when in conversation mode)
        if (self.current_state == "conversation" and 
            self.last_command_time and 
            (current_time - self.last_command_time) > CONFIG["COMMAND_TIMEOUT"]):
            log_info(self.logger, "Conversation timeout - returning to standby", "timeout_manager")
            self.end_conversation()
            self.last_command_time = None
            self.update_state("standby")
            return True
        
        # Check command timeout
        if self.last_command_time and (current_time - self.last_command_time) > CONFIG["COMMAND_TIMEOUT"]:
            log_info(self.logger, "Command timeout - returning to standby", "timeout_manager")
            self.last_command_time = None
            self.update_state("standby")
            return True
        
        return False
    
    def handle_audio_input(self, indata, frames, time_info, status):
        """Handle incoming audio blocks and manage assistant state."""
        # Report audio issues
        if status and CONFIG["PRINT"].get("RESULTS", True):
            print_tag("AUDIO", f"status: {status}")

        # Convert audio for VAD processing
        pcm_audio = self.convert_audio_for_vad(indata)

        # Check for speech activity using VAD
        is_speech = self.vad_detector.is_speech(pcm_audio, WHISPER_SAMPLE_RATE)

        if is_speech:
            self.audio_queue.put(indata.copy())
            self.silence_counter = 0
            self.last_speech_time = time.time()
            self.last_vad_debug_time = None  # Reset VAD debug timer when speech is detected

            # Update state based on current mode
            if self.current_state == "standby":
                self.update_state("listening")
            elif self.current_state == "listening":
                pass
            elif self.current_state == "command_listening":
                pass
            elif self.current_state == "conversation":
                pass
            elif self.current_state == "processing":
                self.update_state("conversation")
        else:
            self.silence_counter += 1
            # Check if enough time has passed since last speech (VAD buffer)
            current_time = time.time()
            should_process = False

            if self.last_speech_time is not None:
                time_since_speech = current_time - self.last_speech_time
                should_process = time_since_speech >= CONFIG["VAD_BUFFER_SECONDS"]
            else:
                should_process = True  # No speech detected yet

            # Handle silence based on current state
            if self.current_state == "listening":
                if self.audio_queue.qsize() >= CONFIG["MIN_QUEUE_SIZE"] and should_process:
                    self.update_state("processing")
                    wake_detected = self.process_wake_word_detection()
                    if wake_detected:
                        self.update_state("command_listening")
                    else:
                        self.update_state("standby")
            elif self.current_state == "command_listening":
                if self.audio_queue.qsize() >= CONFIG["MIN_QUEUE_SIZE"] and should_process:
                    self.update_state("processing")
                    result = self.process_command()
                    if result == "stop":
                        self.end_conversation()
                        self.update_state("standby")
                        if CONFIG["PRINT"]["RESULTS"]:
                            print_tag("RESULTS", "Conversation ended by stop phrase")
                    else:
                        self.update_state("conversation")
                        if CONFIG["PRINT"]["RESULTS"]:
                            print_tag("RESULTS", "Entering conversation mode")
            elif self.current_state == "conversation":
                if self.audio_queue.qsize() >= CONFIG["MIN_QUEUE_SIZE"] and should_process:
                    self.update_state("processing")
                    result = self.process_command()
                    if result == "stop":
                        self.end_conversation()
                        self.update_state("standby")
                        if CONFIG["PRINT"]["RESULTS"]:
                            print_tag("RESULTS", "Conversation ended by stop phrase")
                    else:
                        self.update_state("conversation")
                        if CONFIG["PRINT"]["RESULTS"]:
                            print_tag("RESULTS", "Continuing conversation mode")
            elif self.current_state == "processing":
                if self.audio_queue.qsize() >= CONFIG["MIN_QUEUE_SIZE"] and should_process:
                    result = self.process_command()
                    if result == "stop":
                        self.end_conversation()
                        self.update_state("standby")
                        if CONFIG["PRINT"]["RESULTS"]:
                            print_tag("RESULTS", "Conversation ended by stop phrase")
                    else:
                        self.update_state("conversation")
                        if CONFIG["PRINT"]["RESULTS"]:
                            print_tag("RESULTS", "Entering conversation mode")
    
    def print_session_summary(self):
        """Print final session statistics."""
        session_duration = time.time() - self.session_start_time
        
        if self.total_commands > 0:
            avg_rtf = self.total_processing_time / self.total_audio_duration
            
            log_info(self.logger, "FINAL SESSION STATISTICS:", "session_manager")
            log_performance(self.logger, f"Total Commands: {self.total_commands}", "session_manager", {"total_commands": self.total_commands})
            log_performance(self.logger, f"Total Audio Duration: {self.format_duration(self.total_audio_duration)}", "session_manager", {"total_audio_duration": self.total_audio_duration})
            log_performance(self.logger, f"Total Processing Time: {self.format_duration(self.total_processing_time)}", "session_manager", {"total_processing_time": self.total_processing_time})
            log_performance(self.logger, f"Average RTF: {avg_rtf:.2f}x", "session_manager", {"avg_rtf": avg_rtf})
            log_performance(self.logger, f"Session Duration: {self.format_duration(session_duration)}", "session_manager", {"session_duration": session_duration})
        else:
            log_info(self.logger, "No commands were processed during this session.", "session_manager")


# =============================================================================
# SIMPLE COMMAND ACTIONS (demo)
# =============================================================================

COMMAND_RULES = [
    (re.compile(r"\b(what time is it|what's the time|current time)\b", re.IGNORECASE),
     lambda: datetime.now().strftime("%H:%M:%S")),
    (re.compile(r"\b(what('s| is) the date|current date|what day is it)\b", re.IGNORECASE),
     lambda: datetime.now().strftime("%Y-%m-%d")),
    (re.compile(r"\b(say )?hello\b", re.IGNORECASE),
     lambda: "Hello!"),
    (re.compile(r"\b(battery|status)\b", re.IGNORECASE),
     lambda: "Status: nominal (demo)."),
]

def handle_command_text(text: str) -> bool:
    """Try to match and execute a simple action; return True if executed."""
    for pat, fn in COMMAND_RULES:
        if pat.search(text):
            try:
                result = fn()
            except Exception as e:
                result = f"Action error: {e}"
            if CONFIG["PRINT"]["ACTION"]:
                print_tag("ACTION", result)
            return True
    return False


# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application function."""
    # Initialize logger and STT processor
    logger = AssistantLogger()
    stt_processor = STTProcessor(logger)

    # Log startup information
    log_info(logger, "Smart Home Assistant - Wake Word Detection System", "main")
    log_info(logger, f"Wake word: '{CONFIG['WAKE_WORD']}' | Aliases: {', '.join(CONFIG['WAKE_ALIASES'])} | threshold: {CONFIG['WAKE_WORD_SIMILARITY']}", "main")
    log_info(logger, f"Command timeout: {CONFIG['COMMAND_TIMEOUT']}s", "main", {"command_timeout": CONFIG["COMMAND_TIMEOUT"]})
    log_info(logger, f"VAD buffer: {CONFIG['VAD_BUFFER_SECONDS']}s (prevents mid-sentence cuts)", "main", {"vad_buffer": CONFIG["VAD_BUFFER_SECONDS"]})
    log_info(logger, f"Stop phrases: {', '.join(CONFIG['STOP_PHRASES'])}", "main", {"stop_phrases": CONFIG["STOP_PHRASES"]})
    log_info(logger, "Listening for wake words... (Press Ctrl+C to stop)", "main")
    if CONFIG["PRINT"].get("RESULTS", True):
        log_info(logger, "Conversation mode: Say your wake word, then continue with follow-up commands", "main")
        log_info(logger, "End conversation: Say a stop phrase or wait for silence timeout", "main")

    stt_processor.update_state("standby")

    try:
        with sd.InputStream(
            samplerate=WHISPER_SAMPLE_RATE,
            channels=1,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            device=(None if CONFIG["CAPTURE_ID"] == -1 else CONFIG["CAPTURE_ID"]),
            callback=stt_processor.handle_audio_input,
        ):
            while True:
                # Check for timeouts
                stt_processor.check_timeout()
                time.sleep(0.1)
    except KeyboardInterrupt:
        print_tag("ERROR", "Stopped by user")
        stt_processor.print_session_summary()


if __name__ == "__main__":
    main()