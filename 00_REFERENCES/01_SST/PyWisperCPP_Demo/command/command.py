#!/usr/bin/env python3
"""
Simplified voice command script using pywhispercpp.

- Two-step flow: (1) listen for wake word, (2) capture command.
- Robust wake detection via a token-window scan that tolerates punctuation and spacing.
- Toggleable, timestamped logs: [HEARD], [HEARD CLEAN], [COMMAND], [RESULT].
- Simple command actions: regex-matched responses printed as [ACTION].
"""

import os
import sys
import re
import threading
import time
import collections
import numpy as np
import sounddevice as sd
import difflib
from datetime import datetime

from pywhispercpp.model import Model

# --- Constants ---
WHISPER_SAMPLE_RATE = 16000

# ANSI color codes for emphasis
BOLD = '\033[1m'
RESET = '\033[0m'
GREEN = '\033[32m'
YELLOW = '\033[33m'
CYAN = '\033[36m'
RED = '\033[31m'

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    # --- Model & Performance ---
    "MODEL_NAME": "medium.en",
    "N_THREADS": min(4, os.cpu_count() or 1),

    # --- Audio Capture ---
    "CAPTURE_ID": -1,  # -1 for default device
    "PROMPT_MS": 5000,   # How long to listen for the wake word
    "COMMAND_MS": 8000,  # How long to listen for the command after the wake word

    # --- Transcription ---
    "LANGUAGE": "en",
    "TEMPERATURE": 0.4,

    # --- VAD/Early Stop Controls ---
    "VAD_FRAME_MS": 200,          # analysis window for VAD checks during capture
    "COMMAND_MIN_MS": 700,        # don't cut off before this (lets short words finish)
    "COMMAND_MAX_MS": 8000,       # hard cap (fallback if silence never happens)
    "COMMAND_SILENCE_MS": 700,    # stop when we've had this much trailing silence

    # --- Wake Window Early Stop Controls ---
    "PROMPT_MIN_MS": 400,        # minimal wake capture to avoid truncation
    "PROMPT_MAX_MS": 3000,       # cap wake listening if silence never detected
    "PROMPT_SILENCE_MS": 400,    # end wake capture after this trailing silence

    # --- Wake Word ---
    "WAKE_WORD": "Okay Whisper",
    "WAKE_WORD_SIMILARITY": 0.7, # Minimum similarity score to accept the wake word

    # Wake parsing controls (windowed token scan)
    "WAKE_ALIASES": ["okay whisper", "ok whisper", "hey whisper", "whisper"],  # alternate wake phrases to detect
    "WAKE_REQUIRE_AT_START": False,   # only accept if wake appears at start window
    "WAKE_MAX_TOKENS": 10,           # scan only the first N tokens of the utterance

    # --- Output & Logging ---
    "PRINT": {
        "HEARD_RAW": True,      # [HEARD]     raw STT including () []
        "HEARD_CLEAN": True,    # [HEARD CLEAN] cleaned text
        "COMMAND": True,        # [COMMAND]   extracted command
        "RESULTS": True,        # [RESULT]    decisions & summaries
        "DEBUG": False,         # extra diagnostics
        "TIMESTAMPS": True,     # prepend timestamps
        "TIME_FORMAT": "%H:%M:%S.%f"  # datetime format
    },
}

def clean_text(text):
    """Removes bracketed/parenthetical content for cleaner logic."""
    return re.sub(r'\[[^\]]*\]|\([^)]*\)', '', text).strip()

def simple_vad(pcmf32, frame_length_ms=1000):
    """Energy-based VAD. Used for start detection and early-stop (trailing silence)."""
    if len(pcmf32) < int(WHISPER_SAMPLE_RATE * frame_length_ms / 1000):
        return False

    frame_size = int(WHISPER_SAMPLE_RATE * frame_length_ms / 1000)
    chunk = pcmf32[-frame_size:]
    rms = np.sqrt(np.mean(np.square(chunk)))
    vad_thold = 0.02 # Adjusted for sensitivity

    return rms > vad_thold

# --- Robust wake parsing helpers (token-window scan) ---
def _normalize_tokens(s: str):
    # lower, remove non-alnum, collapse spaces -> tokens
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split() if s else []

def _regex_from_tokens(tokens):
    # build a punctuation-tolerant pattern for a sequence of tokens
    if not tokens:
        return None
    return re.compile(r"\b" + r"\W+".join(map(re.escape, tokens)) + r"\b", re.IGNORECASE)

def find_wake_in_text(text: str, wake: str):
    """Scan the first WAKE_MAX_TOKENS of `text` to find a span that best matches the wake phrase.
    Returns (found: bool, start: int, end: int, score: float).
    `score` is difflib similarity between token-joined window and alias; exact regex hit yields 1.0.
    """
    aliases = [wake] + CONFIG.get("WAKE_ALIASES", [])
    max_tokens = CONFIG.get("WAKE_MAX_TOKENS", 10) or 10
    require_start = CONFIG.get("WAKE_REQUIRE_AT_START", False)

    # Tokenize text and also keep original for span mapping
    text_tokens = _normalize_tokens(text)
    if not text_tokens:
        return False, 0, 0, 0.0

    # Limit search window to first N tokens (performance + avoid late false positives)
    search_tokens = text_tokens[:max_tokens]

    best = (False, 0, 0, 0.0)  # (found, start_char, end_char, score)

    # Try each alias; for each, scan sliding windows with same length as alias tokens
    for alias in aliases:
        alias_tokens = _normalize_tokens(alias)
        if not alias_tokens:
            continue
        win_len = len(alias_tokens)
        if win_len == 0:
            continue

        # quick exact pattern search on original text (punctuation-tolerant)
        pat = _regex_from_tokens(alias_tokens)
        m = pat.search(text) if pat else None
        if m:
            if require_start and m.start() > 4:
                pass  # reject; keep scanning
            else:
                return True, m.start(), m.end(), 1.0

        # fuzzy: slide a window over first max_tokens
        for i in range(0, max(1, len(search_tokens) - win_len + 1)):
            window_tokens = search_tokens[i:i+win_len]
            if require_start and i != 0:
                # if must start, only accept window starting at 0
                continue

            window_str = " ".join(window_tokens)
            alias_str = " ".join(alias_tokens)
            sc = difflib.SequenceMatcher(None, window_str, alias_str).ratio()

            if sc > best[3]:
                # Map back to a char span in original text using a regex built from the window tokens
                pat_w = _regex_from_tokens(window_tokens)
                m2 = pat_w.search(text) if pat_w else None
                if m2:
                    best = (sc >= CONFIG["WAKE_WORD_SIMILARITY"], m2.start(), m2.end(), sc)
                else:
                    # fallback if regex fails; approximate span by searching raw substring
                    idx = text.lower().find(window_tokens[0]) if window_tokens else -1
                    end_idx = idx + len(window_str) if idx != -1 else 0
                    best = (sc >= CONFIG["WAKE_WORD_SIMILARITY"], max(0, idx), max(0, end_idx), sc)

    return best

class AudioCapture:
    """A class to handle audio capture and buffering."""
    def __init__(self, duration_ms=30000):
        self.buffer = collections.deque(
            maxlen=int(WHISPER_SAMPLE_RATE * duration_ms / 1000)
        )
        self.lock = threading.Lock()
        self.stream = None

    def _audio_callback(self, indata, frames, time, status):
        if status:
            print(f"{RED}[ERROR] Audio stream status: {status}{RESET}", file=sys.stderr)
        with self.lock:
            self.buffer.extend(indata[:, 0])

    def start(self, capture_id):
        try:
            device = None if capture_id == -1 else capture_id
            self.stream = sd.InputStream(
                samplerate=WHISPER_SAMPLE_RATE,
                channels=1,
                dtype='float32',
                callback=self._audio_callback,
                device=device
            )
            self.stream.start()
            return True
        except Exception as e:
            print(f"{RED}[ERROR] Could not initialize audio stream: {e}{RESET}", file=sys.stderr)
            return False

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def get_all(self):
        with self.lock:
            return np.array(self.buffer, dtype=np.float32)

    def clear(self):
        with self.lock:
            self.buffer.clear()

def get_text_from_segments(segments):
    return "".join(s.text for s in segments).strip()

# =============================================================================
# SIMPLE COMMAND ACTIONS (DEMO)
# -----------------------------------------------------------------------------
# Add regex -> action mappings here. If the extracted command matches a pattern,
# the associated function is executed and its return text is printed as [ACTION].
# Keep these actions simple (print-only) for the demo.
# =============================================================================
COMMAND_RULES = [
    # Time queries
    (re.compile(r"\b(what time is it|what's the time|current time)\b", re.IGNORECASE),
     lambda: datetime.now().strftime("%H:%M:%S")),

    # Date queries
    (re.compile(r"\b(what('s| is) the date|current date|what day is it)\b", re.IGNORECASE),
     lambda: datetime.now().strftime("%Y-%m-%d")),

    # Greeting
    (re.compile(r"\b(say )?hello\b", re.IGNORECASE),
     lambda: "Hello!"),

    # Battery/status placeholder
    (re.compile(r"\b(battery|status)\b", re.IGNORECASE),
     lambda: "Status: nominal (demo)."),
]

def handle_command(cmd_text: str) -> bool:
    """Try to match and execute a simple action for the given command text.
    Returns True if an action ran, else False.
    """
    text = cmd_text.strip()
    if not text:
        return False
    for pattern, func in COMMAND_RULES:
        if pattern.search(text):
            try:
                result = func()
            except Exception as e:
                result = f"Action error: {e}"
            log("ACTION", f"{result}", CYAN)
            return True
    return False

def run_assistant(ctx, audio):
    """The main loop for the voice assistant."""
    k_prompt = CONFIG["WAKE_WORD"]
    have_prompt = False
    pcmf32_prompt = np.array([], dtype=np.float32)

    # --- Transcription options dictionary ---
    transcription_options = {
        "language": CONFIG["LANGUAGE"],
        "temperature": CONFIG["TEMPERATURE"],
    }

    # --- Initial Startup Message ---
    log("INIT", "Voice Command System Initialized")
    log("MODEL", f"{CONFIG['MODEL_NAME']}", CYAN)
    log("WAKE", f"'{k_prompt}'", YELLOW)
    log("LISTENING", "Say the wake word to begin...", GREEN)
    print("-----------------------------------------")

    try:
        while True:
            time.sleep(0.1)
            pcmf32_cur = audio.get_all()

            if simple_vad(pcmf32_cur):
                log("INFO", "Speech detected, processing...", CYAN)

                if not have_prompt:
                    # --- Wake Word Detection Stage (early stop on silence) ---
                    w_start_t = time.time()
                    w_last_speech_t = w_start_t
                    w_min = CONFIG.get("PROMPT_MIN_MS", 400)
                    w_max = CONFIG.get("PROMPT_MAX_MS", CONFIG.get("PROMPT_MS", 5000))
                    w_hang = CONFIG.get("PROMPT_SILENCE_MS", 400)
                    vad_ms = CONFIG.get("VAD_FRAME_MS", 200)

                    while True:
                        time.sleep(0.1)
                        now = time.time()
                        pcmf32_cur = audio.get_all()
                        if simple_vad(pcmf32_cur, frame_length_ms=vad_ms):
                            w_last_speech_t = now

                        w_elapsed = (now - w_start_t) * 1000.0
                        w_silence = (now - w_last_speech_t) * 1000.0

                        if w_elapsed >= w_min and w_silence >= w_hang:
                            if CONFIG["PRINT"]["DEBUG"]:
                                log("DEBUG", f"Wake stop on silence after {w_silence:.0f} ms idle")
                            break
                        if w_elapsed >= w_max:
                            if CONFIG["PRINT"]["DEBUG"]:
                                log("DEBUG", f"Wake max window reached ({w_elapsed:.0f} ms)")
                            break

                    # Small padding helps at edges
                    w_pad = np.zeros(int(0.15 * WHISPER_SAMPLE_RATE), dtype=np.float32)
                    pcmf32_cur = np.concatenate([w_pad, pcmf32_cur])

                    t_stt_start = time.time()
                    segments = ctx.transcribe(pcmf32_cur, **transcription_options)
                    t_stt_dur = (time.time() - t_stt_start) * 1000.0
                    raw_text = get_text_from_segments(segments)
                    cleaned_text = clean_text(raw_text)

                    # Clear the processing line
                    print(" " * 80, end='\r')

                    if CONFIG["PRINT"]["HEARD_RAW"]:
                        log("HEARD", f"'{raw_text}'", BOLD)
                    if CONFIG["PRINT"]["HEARD_CLEAN"]:
                        log("HEARD CLEAN", f"'{cleaned_text}'")

                    found, s, e, score = find_wake_in_text(cleaned_text, k_prompt)
                    if not found:
                        if CONFIG["PRINT"]["RESULTS"]:
                            log("RESULT", f"Wake word not recognized (score={score:.2f}).", RED)
                    else:
                        if CONFIG["PRINT"]["RESULTS"]:
                            log("WAKE WORD", f"'{k_prompt}' detected (score={score:.2f}, stt={t_stt_dur:.0f} ms)", GREEN)
                        log("LISTENING", "For your command...", GREEN)
                        pcmf32_prompt = pcmf32_cur.copy()
                        have_prompt = True
                else:
                    # --- Command Transcription Stage (early stop on silence) ---
                    start_t = time.time()
                    last_speech_t = start_t
                    min_ms = CONFIG.get("COMMAND_MIN_MS", 700)
                    max_ms = CONFIG.get("COMMAND_MAX_MS", CONFIG.get("COMMAND_MS", 8000))
                    hang_ms = CONFIG.get("COMMAND_SILENCE_MS", 700)
                    vad_ms = CONFIG.get("VAD_FRAME_MS", 200)

                    # Poll until sustained trailing silence or max cap
                    while True:
                        time.sleep(0.1)
                        now = time.time()
                        pcmf32_command = audio.get_all()

                        if simple_vad(pcmf32_command, frame_length_ms=vad_ms):
                            last_speech_t = now

                        elapsed_ms = (now - start_t) * 1000.0
                        silence_ms = (now - last_speech_t) * 1000.0

                        if elapsed_ms >= min_ms and silence_ms >= hang_ms:
                            if CONFIG["PRINT"]["DEBUG"]:
                                log("DEBUG", f"Early stop on silence after {silence_ms:.0f} ms idle")
                            break
                        if elapsed_ms >= max_ms:
                            if CONFIG["PRINT"]["DEBUG"]:
                                log("DEBUG", f"Max capture reached ({elapsed_ms:.0f} ms)")
                            break

                    # Small padding helps transcription at edges
                    pad = np.zeros(int(0.2 * WHISPER_SAMPLE_RATE), dtype=np.float32)
                    pcmf32_full = np.concatenate([pcmf32_prompt, pad, pcmf32_command])

                    t_stt_start = time.time()
                    segments = ctx.transcribe(pcmf32_full, **transcription_options)
                    t_stt_dur = (time.time() - t_stt_start) * 1000.0
                    raw_text = get_text_from_segments(segments)
                    cleaned_text = clean_text(raw_text)

                    # Clear the processing line
                    print(" " * 80, end='\r')

                    if CONFIG["PRINT"]["HEARD_RAW"]:
                        log("HEARD", f"'{raw_text}'", BOLD)
                    if CONFIG["PRINT"]["HEARD_CLEAN"]:
                        log("HEARD CLEAN", f"'{cleaned_text}'")

                    # Extract command using fuzzy wake position
                    found, s, e, score = find_wake_in_text(cleaned_text, k_prompt)
                    if not found:
                        if CONFIG["PRINT"]["RESULTS"]:
                            log("RESULT", f"Could not isolate command (wake score={score:.2f}).", RED)
                    else:
                        command = cleaned_text[e:].strip()
                        if CONFIG["PRINT"]["COMMAND"]:
                            log("COMMAND", f"'{command}'", GREEN)

                        # Try simple action mapping for the extracted command
                        matched = handle_command(command)
                        if CONFIG["PRINT"]["RESULTS"]:
                            if matched:
                                log("RESULT", f"Action executed (stt={t_stt_dur:.0f} ms)")
                            else:
                                log("RESULT", f"Command extracted (no action) (stt={t_stt_dur:.0f} ms)")

                    have_prompt = False

                audio.clear()
                if not have_prompt:
                    print("-----------------------------------------")
                    log("LISTENING", "Say the wake word to begin...", GREEN)

    except KeyboardInterrupt:
        log("STOP", "Stopping...")

def log(label, message, color=None):
    """Unified logger with optional color and timestamps."""
    t = timestamp()
    prefix = f"{t} [{label}]" if t else f"[{label}]"
    if color:
        print(f"{color}{prefix} {message}{RESET}")
    else:
        print(f"{prefix} {message}")

def timestamp():
    """Return a formatted timestamp or empty string if disabled."""
    if CONFIG["PRINT"]["TIMESTAMPS"]:
        # Trim microseconds to milliseconds for readability
        return datetime.now().strftime(CONFIG["PRINT"]["TIME_FORMAT"])[:-3]
    return ""

def main():
    # --- Model Initialization ---
    try:
        ctx = Model(CONFIG["MODEL_NAME"], n_threads=CONFIG["N_THREADS"])
    except Exception as e:
        print(f"{RED}[ERROR] Failed to initialize Whisper model: {e}{RESET}", file=sys.stderr)
        return 1

    # --- Audio Initialization ---
    audio = AudioCapture(duration_ms=30 * 1000)
    if not audio.start(CONFIG["CAPTURE_ID"]):
        return 1

    log("INFO", "Audio stream is open. Waiting for audio to stabilize...", CYAN)
    time.sleep(1)
    audio.clear()
    log("INFO", "Audio stabilized. Ready.", GREEN)

    try:
        run_assistant(ctx, audio)
    finally:
        audio.stop()

    return 0

if __name__ == '__main__':
    sys.exit(main())