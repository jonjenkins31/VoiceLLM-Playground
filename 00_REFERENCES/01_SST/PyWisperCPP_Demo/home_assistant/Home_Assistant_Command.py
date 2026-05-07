#!/usr/bin/env python3
"""
Voice-assistant using pywhispercpp, modeled after whisper.cpp example (command.cpp).

This is a merged and improved version, removing CLI arguments in favor of a
centralized configuration. It features a robust conversation mode, VAD,
and wake-word detection.

Modes:
 1. Command-list mode: guide recognition to a fixed set of commands
 2. General mode: free transcription
 3. Conversation mode: continuous interaction until stop phrase

Dependencies:
  pip install pywhispercpp sounddevice numpy
"""
import sys
import os
import time
import numpy as np
import sounddevice as sd
from queue import Queue
from time import sleep
from difflib import SequenceMatcher
from collections import deque

from pywhispercpp.model import Model
from pywhispercpp.utils import to_timestamp
from pywhispercpp.constants import WHISPER_SAMPLE_RATE

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    # --- Model & Performance ---\
    "model_name": "tiny.en",
    "threads": 4,
    "language": "en",
    "max_tokens": 32,
    "audio_ctx": 0,
    "suppress_regex": None, # e.g., "(a|b|c)"

    # --- Audio Capture ---\
    "capture_device": None,  # None for default, or specify index (int)
    "prompt_ms": 5000,
    "command_ms": 8000,

    # --- VAD (Voice Activity Detection) ---\
    "vad_threshold": 0.6,       # VAD RMS threshold
    "vad_buffer_seconds": 0.5,  # Extra seconds to wait after VAD silence
    "min_audio_duration": 0.3,  # Minimum audio duration to process (seconds)
    "silence_frames": 10,       # Number of silent frames before processing

    # --- Interaction ---\
    "wake_word": "Okay Whisper",
    "commands_file": None,      # Path to a file with one command per line, e.g., "commands.txt"
    "context": None,            # Text to prepend as context
    "conversation_mode": True,
    "command_timeout": 60.0,    # Seconds of silence before returning to standby
    "stop_phrases": ["stop", "goodbye", "exit", "quit", "end conversation"],

    # --- Display ---\
    "print_energy": False,
    "no_timestamps": False,
}

# =============================================================================
# GLOBAL STATE & UTILITIES
# =============================================================================

# Audio constants
CHANNELS = 1
DTYPE = 'int16'

# Queue for audio blocks
audio_queue = Queue()

# State machine states
WAIT_FOR_PROMPT = 0
WAIT_FOR_COMMAND = 1
CONVERSATION_MODE = 2

# ANSI color codes for emphasis
BOLD = '\033[1m'
RESET = '\033[0m'
GREEN = '\033[32m'
YELLOW = '\033[33m'
CYAN = '\033[36m'
RED = '\033[31m'

def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"Sounddevice status: {status}", file=sys.stderr)
    audio_queue.put(indata.copy())

def rms_vad(chunk: np.ndarray, threshold: float, sr=WHISPER_SAMPLE_RATE, frame_ms=30) -> bool:
    """Enhanced VAD with balanced sensitivity."""
    frame_len = int(sr * frame_ms / 1000)
    if chunk.size < frame_len:
        return False
    
    vad_threshold = threshold * 0.9
    
    for i in range(0, len(chunk) - frame_len + 1, frame_len):
        frame = chunk[i:i+frame_len].astype(np.float32) / 32768
        energy = np.sqrt((frame**2).mean()) * 1000
        if energy > vad_threshold:
            return True
    return False

def read_commands(fname: str):
    if not fname:
        return []
    cmds = []
    try:
        with open(fname, 'r', encoding='utf-8') as f:
            for line in f:
                cmd = line.strip().lower()
                if cmd:
                    cmds.append(cmd)
    except Exception:
        print(f"Failed to read commands from {fname}", file=sys.stderr)
    return cmds

def best_match(text: str, choices: list[str]) -> tuple[str, float]:
    text = text.lower().strip()
    best, score = '', 0.0
    for c in choices:
        sm = SequenceMatcher(None, text, c).ratio()
        if sm > score:
            best, score = c, sm
    return best, score

def check_stop_phrase(text: str) -> bool:
    """Check if the text contains a stop phrase to end conversation."""
    text_lower = text.lower().strip()
    for phrase in CONFIG["stop_phrases"]:
        if phrase.lower() in text_lower:
            return True
    return False

def extract_command_after_wake_word(full_text: str, wake_word: str) -> tuple[str, str]:
    """Extract command that comes after the wake word in the same utterance."""
    text_lower = full_text.lower().strip()
    wake_lower = wake_word.lower().strip()
    
    if wake_lower in text_lower:
        wake_index = text_lower.find(wake_lower)
        command_start = wake_index + len(wake_lower)
        command_text = full_text[command_start:].strip()
        command_text = command_text.strip('.,!?').strip()
        return command_text, full_text
    return "", full_text

def print_startup(cfg, cmd_list):
    print(f"\n{BOLD}whisper.cpp/pywhispercpp Voice Assistant Demo{RESET}")
    print(f"Model: {CYAN}{cfg['model_name']}{RESET} | Threads: {cfg['threads']} | Language: {cfg['language']}")
    if cfg['wake_word']:
        print(f"Prompt phrase: {YELLOW}'{cfg['wake_word']}'{RESET}")
    if cmd_list:
        print(f"Allowed commands:")
        max_len = max(len(cmd) for cmd in cmd_list)
        for cmd in cmd_list:
            print(f"  - {BOLD}{cmd.ljust(max_len)}{RESET}")
    print(f"Prompt window: {cfg['prompt_ms']} ms | Command window: {cfg['command_ms']} ms | VAD threshold: {cfg['vad_threshold']}")
    print(f"VAD buffer: {cfg['vad_buffer_seconds']}s | Command timeout: {cfg['command_timeout']}s")
    print(f"Min audio duration: {cfg['min_audio_duration']}s | Silence frames: {cfg['silence_frames']}")
    if cfg['conversation_mode']:
        print(f"{GREEN}Conversation mode: ENABLED{RESET}")
        print(f"Stop phrases: {', '.join(cfg['stop_phrases'])}")
    print(f"\n{GREEN}Listening on device {cfg['capture_device'] if cfg['capture_device'] is not None else '[default]'}...{RESET}\n")
    print("==============================")
    print(" Voice Command System Ready! ")
    print("==============================")
    print(f"Say the wake word: '{BOLD}{cfg['wake_word']}{RESET}' to begin.")
    if cfg['conversation_mode']:
        print("Conversation mode: Continue speaking after wake word, say 'stop' to end.")
    print("Press Ctrl+C to exit at any time.\n")

def main():
    cfg = CONFIG
    
    t0_model = time.time()
    print(f"Loading model: {CYAN}{cfg['model_name']}{RESET} ...")
    model = Model(
        cfg['model_name'],
        n_threads=cfg['threads'],
        print_special=False,
        print_realtime=False,
        print_timestamps=not cfg['no_timestamps'],
        max_tokens=cfg['max_tokens'],
        language=cfg['language'],
        audio_ctx=cfg['audio_ctx'],
        temperature_inc=0.0,
        redirect_whispercpp_logs_to=None
    )
    print(f"Model loaded in {time.time()-t0_model:.2f} seconds.")

    cmd_list = read_commands(cfg['commands_file'])

    print_startup(cfg, cmd_list)

    stream = sd.InputStream(
        samplerate=WHISPER_SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
        callback=audio_callback,
        device=cfg['capture_device']
    )
    stream.start()

    max_prompt_samples = int(cfg['prompt_ms']/1000*WHISPER_SAMPLE_RATE)
    max_cmd_samples = int(cfg['command_ms']/1000*WHISPER_SAMPLE_RATE)
    prompt_buf = deque(maxlen=max_prompt_samples)
    cmd_buf = deque(maxlen=max_cmd_samples)

    state = WAIT_FOR_PROMPT if cfg['wake_word'] else WAIT_FOR_COMMAND
    last_state = None
    
    conversation_start_time = None
    conversation_command_count = 0
    last_command_time = None
    last_speech_time = None
    
    silence_frames = 0
    is_speaking = False

    try:
        while True:
            if state != last_state:
                if state == WAIT_FOR_PROMPT:
                    print(f"\n{CYAN}Say the following phrase: {BOLD}{YELLOW}{cfg['wake_word']}{RESET}")
                    print(f"{CYAN}Waiting for activation...{RESET}\n")
                elif state == WAIT_FOR_COMMAND:
                    print(f"\n{CYAN}Wake word recognized! Listening for command...{RESET}\n")
                elif state == CONVERSATION_MODE:
                    print(f"\n{CYAN}Conversation mode active! Continue speaking...{RESET}\n")
                last_state = state

            while not audio_queue.empty():
                block = audio_queue.get()
                flat = block.flatten()
                
                is_speech = rms_vad(block, cfg['vad_threshold'])
                
                if is_speech:
                    silence_frames = 0
                    is_speaking = True
                    last_speech_time = time.time()
                    if state == WAIT_FOR_PROMPT:
                        prompt_buf.extend(flat)
                    else:
                        cmd_buf.extend(flat)
                else:
                    silence_frames += 1
                    if state == WAIT_FOR_PROMPT:
                        prompt_buf.extend(flat)
                    else:
                        cmd_buf.extend(flat)
                
                if cfg['print_energy']:
                    energy = np.sqrt((flat.astype(np.float32)/32768)**2 .mean())*1000
                    print(f"Energy: {energy:.1f} | Speech: {is_speech} | Silence frames: {silence_frames} | State: {state}")

            current_time = time.time()
            should_process = False
            
            if last_speech_time is not None:
                time_since_speech = current_time - last_speech_time
                should_process = (time_since_speech >= cfg['vad_buffer_seconds'] and 
                               silence_frames >= cfg['silence_frames'] and 
                               is_speaking)
            else:
                should_process = (len(prompt_buf) >= max_prompt_samples or len(cmd_buf) >= max_cmd_samples)

            if state == WAIT_FOR_PROMPT:
                if len(prompt_buf) >= max_prompt_samples and should_process:
                    print(f"{YELLOW}Checking activation prompt...{RESET}")
                    audio_float = np.array(prompt_buf, dtype=np.float32) / 32768.0
                    audio_duration = len(audio_float) / WHISPER_SAMPLE_RATE
                    
                    if audio_duration < cfg['min_audio_duration']:
                        prompt_buf.clear()
                        is_speaking = False
                        continue
                    
                    t0 = time.time()
                    segs = model.transcribe(audio_float)
                    t1 = time.time()
                    heard = " ".join(s.text for s in segs).strip()
                    sim = SequenceMatcher(None, heard.lower(), cfg['wake_word'].lower()).ratio() if cfg['wake_word'] else 0.0
                    print(f"Prompt heard: '{BOLD}{heard}{RESET}' (sim={sim:.2f}) [decode: {t1-t0:.2f}s]")
                    
                    if sim > 0.8:
                        command_text, _ = extract_command_after_wake_word(heard, cfg['wake_word'])
                        
                        if command_text and cfg['conversation_mode']:
                            print(f"{GREEN}Wake word + command detected: '{command_text}'{RESET}")
                            if conversation_start_time is None:
                                conversation_start_time = time.time()
                                conversation_command_count = 0
                            
                            conversation_command_count += 1
                            last_command_time = time.time()
                            print(f"{BOLD}COMMAND: {command_text}{RESET}")
                            
                            if check_stop_phrase(command_text):
                                print(f"{RED}Stop phrase detected. Ending conversation.{RESET}")
                                conversation_start_time = None
                                state = WAIT_FOR_PROMPT
                            else:
                                state = CONVERSATION_MODE
                        else:
                            state = WAIT_FOR_COMMAND
                    
                    prompt_buf.clear()
                    cmd_buf.clear()

            elif state in [WAIT_FOR_COMMAND, CONVERSATION_MODE]:
                if len(cmd_buf) >= max_cmd_samples and should_process:
                    audio_float = np.array(cmd_buf, dtype=np.float32) / 32768.0
                    audio_duration = len(audio_float) / WHISPER_SAMPLE_RATE
                    
                    if audio_duration < cfg['min_audio_duration']:
                        cmd_buf.clear()
                        is_speaking = False
                        silence_frames = 0
                        continue
                    
                    print(f"{CYAN}Recognizing command...{RESET}")
                    t0 = time.time()
                    segs = model.transcribe(audio_float)
                    t1 = time.time()
                    text = " ".join(s.text for s in segs).strip()
                    
                    if check_stop_phrase(text):
                        print(f"{RED}Stop phrase detected: '{text}' - ending conversation{RESET}")
                        conversation_start_time = None
                        state = WAIT_FOR_PROMPT
                        cmd_buf.clear()
                        prompt_buf.clear()
                        continue
                    
                    if cmd_list:
                        best, score = best_match(text, cmd_list)
                        print(f"Heard: '{BOLD}{text}{RESET}' -> Command: {BOLD}{GREEN}{best}{RESET} (score={score:.2f}) [decode: {t1-t0:.2f}s]")
                    else:
                        for s in segs:
                            prefix = '' if cfg['no_timestamps'] else f"[{to_timestamp(s.t0)}-->{to_timestamp(s.t1)}] "
                            print(f"{BOLD}{prefix}{s.text}{RESET}")
                        print(f"[decode: {t1-t0:.2f}s]")
                    
                    if cfg['conversation_mode']:
                        if conversation_start_time is None:
                            conversation_start_time = time.time()
                        conversation_command_count += 1
                        last_command_time = time.time()
                        state = CONVERSATION_MODE
                    else:
                        state = WAIT_FOR_PROMPT
                    
                    cmd_buf.clear()
                    is_speaking = False
                    silence_frames = 0

            if state == CONVERSATION_MODE and last_command_time and (current_time - last_command_time) > cfg['command_timeout']:
                print(f"{YELLOW}Conversation timeout - returning to wake word detection{RESET}")
                conversation_start_time = None
                state = WAIT_FOR_PROMPT
                cmd_buf.clear()
                prompt_buf.clear()

            sleep(0.01)
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Exiting...{RESET}")
    finally:
        stream.stop()
        stream.close()

if __name__ == '__main__':
    main()