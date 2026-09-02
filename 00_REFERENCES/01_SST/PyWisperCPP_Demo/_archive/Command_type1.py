#!/usr/bin/env python3

import os
import sys
import threading
import time
import collections
import numpy as np
import sounddevice as sd
import difflib

from pywhispercpp.model import Model, Segment
from pywhispercpp.utils import output_txt, output_vtt

# --- Constants ---
WHISPER_SAMPLE_RATE = 16000

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    # --- Performance ---
    "MODEL_NAME": "medium.en",
    "N_THREADS": min(4, os.cpu_count() or 1),

    # --- Audio Capture ---
    "CAPTURE_ID": -1,  # -1 for default device
    "PROMPT_MS": 5000,
    "COMMAND_MS": 8000,

    # --- Transcription ---
    "LANGUAGE": "en",
    "TRANSLATE": False,
    "MAX_TOKENS": 32,
    "AUDIO_CTX": 0,
    "TEMPERATURE": 0.4,
    "BEAM_SIZE": 5,

    # --- Mode-specific ---
    "COMMANDS_FILE": "",  # Path to a text file with one command per line
    "PROMPT": "",         # Activation phrase for prompt-based modes

    # --- Grammar (GBNF) ---
    "GRAMMAR": "",
    "GRAMMAR_PENALTY": 100.0,
}

def simple_vad(pcmf32, threshold=0.6, frame_length_ms=1000):
    if len(pcmf32) < int(WHISPER_SAMPLE_RATE * frame_length_ms / 1000):
        return False

    frame_size = int(WHISPER_SAMPLE_RATE * frame_length_ms / 1000)
    chunk = pcmf32[-frame_size:]
    rms = np.sqrt(np.mean(np.square(chunk)))
    vad_thold = 0.02

    if rms > vad_thold:
        return True
    return False

def get_words(text):
    return text.strip().split()

def similarity(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()

class AudioCapture:
    def __init__(self, duration_ms=30000):
        self.duration_ms = duration_ms
        self.buffer = collections.deque(
            maxlen=int(WHISPER_SAMPLE_RATE * duration_ms / 1000)
        )
        self.lock = threading.Lock()
        self.stream = None
        self.is_running = False

    def _audio_callback(self, indata, frames, time, status):
        if status:
            print(status, file=sys.stderr)
        with self.lock:
            self.buffer.extend(indata[:, 0])

    def init(self, capture_id):
        try:
            device = None if capture_id == -1 else capture_id
            self.stream = sd.InputStream(
                samplerate=WHISPER_SAMPLE_RATE,
                channels=1,
                dtype='float32',
                callback=self._audio_callback,
                device=device
            )
            return True
        except Exception as e:
            print(f"Error initializing audio stream: {e}", file=sys.stderr)
            return False

    def resume(self):
        if self.stream and not self.is_running:
            self.stream.start()
            self.is_running = True

    def pause(self):
        if self.stream and self.is_running:
            self.stream.stop()
            self.is_running = False

    def close(self):
        if self.stream:
            self.stream.close()
            self.stream = None
            self.is_running = False

    def get(self, duration_ms):
        with self.lock:
            num_samples = int(WHISPER_SAMPLE_RATE * duration_ms / 1000)
            if len(self.buffer) < num_samples:
                return np.array(self.buffer, dtype=np.float32)
            return np.array(list(self.buffer)[-num_samples:], dtype=np.float32)

    def get_all(self):
        with self.lock:
            return np.array(self.buffer, dtype=np.float32)

    def clear(self):
        with self.lock:
            self.buffer.clear()

def get_text_from_segments(segments):
    return "".join(s.text for s in segments).strip()

# --- Processing Modes ---

# CHANGED: All processing functions now accept 'transcription_options'
def process_command_list(ctx, audio, transcription_options):
    print("\nGuided mode")

    try:
        with open(CONFIG["COMMANDS_FILE"], 'r') as f:
            allowed_commands = [line.strip().lower() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: Command file not found at '{CONFIG['COMMANDS_FILE']}'", file=sys.stderr)
        return 2

    if not allowed_commands:
        print(f"Error: No commands found in '{CONFIG['COMMANDS_FILE']}'", file=sys.stderr)
        return 2

    # Modify the options dictionary directly
    grammar = 'root ::= ' + ' | '.join(f'"{cmd}"' for cmd in allowed_commands)
    transcription_options['grammar'] = grammar
    print(f"Using GBNF grammar:\n---\n{grammar}\n---")

    print("\nListening for a command ...\n")
    try:
        while True:
            time.sleep(0.1)
            pcmf32_cur = audio.get_all()

            if simple_vad(pcmf32_cur):
                print("Speech detected! Processing ...")
                t_start = time.time()

                # Use the dedicated options dictionary for transcription
                segments = ctx.transcribe(pcmf32_cur, **transcription_options)
                text = get_text_from_segments(segments)

                t_end = time.time()

                if text and text in allowed_commands:
                    print(f"Command: \033[1m{text}\033[0m (t = {int((t_end - t_start) * 1000)} ms)\n")
                else:
                    print(f"No valid command detected. (Heard: '{text}')\n")

                audio.clear()

    except KeyboardInterrupt:
        print("\nStopping...")

    return 0

def always_prompt_transcription(ctx, audio, transcription_options):
    print("\nAlways-prompt mode")

    k_prompt = CONFIG["PROMPT"]
    k_prompt_length = len(get_words(k_prompt))

    try:
        while True:
            print(f"\nThe prompt is: '\033[1m{k_prompt}\033[0m'\n")
            time.sleep(0.1)
            pcmf32_cur = audio.get_all()

            if simple_vad(pcmf32_cur):
                print("Speech detected! Processing ...")
                t_start = time.time()

                audio.get(CONFIG["COMMAND_MS"])
                pcmf32_full = audio.get_all()

                # Use the dedicated options dictionary for transcription
                segments = ctx.transcribe(pcmf32_full, **transcription_options)
                txt = get_text_from_segments(segments)

                t_end = time.time()

                words = get_words(txt)
                prompt_heard = " ".join(words[:k_prompt_length])
                command_heard = " ".join(words[k_prompt_length:])

                sim = similarity(prompt_heard, k_prompt)

                if sim > 0.7 and command_heard:
                    print(f"Command: \033[1m{command_heard}\033[0m (t = {int((t_end - t_start) * 1000)} ms)\n")

                audio.clear()

    except KeyboardInterrupt:
        print("\nStopping...")

    return 0

def process_general_transcription(ctx, audio, transcription_options):
    print("\nGeneral-purpose mode")

    have_prompt = False
    pcmf32_prompt = np.array([], dtype=np.float32) # type: ignore
    k_prompt = CONFIG["PROMPT"] if CONFIG["PROMPT"] else "Okay Whisper, start listening for commands."

    # Print the prompt only once
    print(f"\nSay the following phrase: '\033[1m{k_prompt}\033[0m'\n")

    # Only keep valid keys for transcribe
    valid_keys = ["language", "n_threads", "translate", "max_tokens", "audio_ctx", "temperature"]
    filtered_options = {k: v for k, v in transcription_options.items() if k in valid_keys}

    try:
        while True:
            time.sleep(0.1)
            pcmf32_cur = audio.get_all()

            if simple_vad(pcmf32_cur):
                print("Speech detected! Processing ...")
                t_start = time.time()

                if not have_prompt:
                    time.sleep(CONFIG["PROMPT_MS"] / 1000.0)
                    pcmf32_cur = audio.get_all()

                    segments = ctx.transcribe(pcmf32_cur, **filtered_options)
                    txt = get_text_from_segments(segments)

                    t_end = time.time()
                    print(f"Heard: '\033[1m{txt}\033[0m' (t = {int((t_end - t_start) * 1000)} ms)")

                    sim = similarity(txt.lower(), k_prompt.lower())

                    if len(txt) < 0.8 * len(k_prompt) or len(txt) > 1.2 * len(k_prompt) or sim < 0.8:
                        print("WARNING: Prompt not recognized, try again.\n")
                    else:
                        print("\nPrompt recognized! Waiting for voice commands ...\n")
                        pcmf32_prompt = pcmf32_cur.copy()
                        have_prompt = True
                else:
                    time.sleep(CONFIG["COMMAND_MS"] / 1000.0)
                    pcmf32_command = audio.get_all()

                    silence = np.zeros(int(3.0 * WHISPER_SAMPLE_RATE), dtype=np.float32)
                    pcmf32_full = np.concatenate([pcmf32_prompt, silence, pcmf32_command])

                    segments = ctx.transcribe(pcmf32_full, **filtered_options)
                    txt = get_text_from_segments(segments)

                    t_end = time.time()

                    match = difflib.SequenceMatcher(None, txt.lower(), k_prompt.lower()).find_longest_match(0, len(txt), 0, len(k_prompt))

                    print(f"  DEBUG: Full text = '{txt}'")
                    if match.size < len(k_prompt) * 0.7:
                         print("WARNING: Command not recognized, try again\n")
                    else:
                        command = txt[match.a + match.size:].strip()
                        print(f"Command: \033[1m{command}\033[0m (t = {int((t_end - t_start) * 1000)} ms)\n")

                audio.clear()

    except KeyboardInterrupt:
        print("\nStopping...")

    return 0

# --- Main Execution ---

def main():
    # --- Model Initialization ---
    try:
        ctx = Model(CONFIG["MODEL_NAME"], n_threads=CONFIG["N_THREADS"])
    except Exception as e:
        print(f"Error initializing Whisper model: {e}", file=sys.stderr)
        return 1

    # --- Audio Initialization ---
    audio = AudioCapture(duration_ms=30 * 1000)
    if not audio.init(CONFIG["CAPTURE_ID"]):
        print("Failed to initialize audio capture.", file=sys.stderr)
        return 1

    audio.resume()
    print("Waiting for audio to stabilize...")
    time.sleep(1)
    audio.clear()
    print("Audio stabilized. Ready.")

    # Create a dictionary with the valid transcription options from CONFIG.
    transcription_options = {
        "language": CONFIG["LANGUAGE"],
        "translate": CONFIG["TRANSLATE"],
        "max_tokens": CONFIG["MAX_TOKENS"],
        "audio_ctx": CONFIG["AUDIO_CTX"],
        "prompt": CONFIG["PROMPT"],
        "grammar": CONFIG["GRAMMAR"],
        "grammar_penalty": CONFIG["GRAMMAR_PENALTY"],
        "temperature": CONFIG["TEMPERATURE"],
        "beam_size": CONFIG["BEAM_SIZE"],
    }

    ret_val = 0
    try:
        # Determine mode based on CONFIG settings
        if CONFIG["COMMANDS_FILE"]:
            ret_val = process_command_list(ctx, audio, transcription_options)
        elif CONFIG["PROMPT"]:
            ret_val = always_prompt_transcription(ctx, audio, transcription_options)
        else:
            ret_val = process_general_transcription(ctx, audio, transcription_options)
    finally:
        audio.pause()
        audio.close()

    return ret_val

if __name__ == '__main__':
    sys.exit(main())