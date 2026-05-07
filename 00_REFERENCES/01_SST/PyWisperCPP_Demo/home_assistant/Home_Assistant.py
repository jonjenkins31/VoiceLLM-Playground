#!/usr/bin/env python3
"""
Advanced Smart Home Assistant with Wake Word Detection, VAD, and State Management.

This script combines the best features of home_assistant.py and the original
03_smart_home_assistant.py to create a more robust and configurable voice assistant.

Features:
- Centralized configuration (no CLI arguments needed).
- Persistent transcription worker process for better performance.
- Voice Activity Detection (VAD) to reduce unnecessary transcriptions.
- State management (IDLE, AWAITING_COMMAND) for clear logic.
- Detailed logging for diagnostics and debugging.
- Wake word detection to activate the assistant.
- Command handling after wake word detection.
"""

import logging
import re
import time
import queue
from multiprocessing import Process, Queue as MpQueue
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import sounddevice as sd
import webrtcvad
from pywhispercpp.constants import WHISPER_SAMPLE_RATE
from pywhispercpp.model import Model
from difflib import SequenceMatcher

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    # --- Audio ---
    "SAMPLE_RATE": WHISPER_SAMPLE_RATE,
    "CHANNELS": 1,
    "BLOCK_MS": 30,  # Audio block size in milliseconds for VAD
    "INPUT_DEVICE": None,  # None for default, or specify index (int) or name (str)
    "PRINT_DEVICE_LIST": True,
    "MIN_AUDIO_SECONDS": 1.0, # Minimum audio length in seconds to be transcribed

    # --- VAD (Voice Activity Detection) ---
    "VAD_MODE": 3,  # Aggressiveness (0=permissive, 3=strict)
    "VAD_SILENCE_FRAMES": 50,  # Frames of silence before stopping recording (50 frames * 30ms/frame = 1.5 seconds)
    "VAD_BUFFER_SECONDS": 1.0, # Seconds of audio to keep before VAD speech detection

    # --- Wake Word ---
    "WAKE_WORDS": ["hey assistant", "ok assistant"],
    "WAKE_WORD_SIMILARITY": 0.7,

    # --- Command Handling ---
    "COMMAND_TIMEOUT_S": 10.0,  # Seconds to wait for a command after wake word

    # --- Whisper Model ---
    "MODEL_NAME": "medium.en",
    "N_THREADS": 4,

    # --- Logging ---
    "LOG_LEVEL": logging.INFO,
}

# =============================================================================
# LOGGING SETUP
# =============================================================================
logging.basicConfig(level=CONFIG["LOG_LEVEL"], format='%(asctime)s - %(levelname)s - %(message)s')

# =============================================================================
# GLOBAL STATE & UTILITIES
# =============================================================================

@dataclass
class AppState:
    mode: str = "IDLE"  # IDLE -> AWAITING_COMMAND
    last_wake_ts: float = 0.0

def list_input_devices(pretty: bool = True):
    """Lists available audio input devices."""
    devices = sd.query_devices()
    inputs = [(i, d) for i, d in enumerate(devices) if d.get('max_input_channels', 0) > 0]
    if pretty:
        print("\n=== Input Devices (index : name | in/out | default_sr) ===")
        for i, d in inputs:
            print(f"[{i:02d}] {d['name']} | in={d['max_input_channels']} out={d['max_output_channels']} | sr={int(d['default_samplerate'])}")
        print("========================================================\n")
    return inputs

def resolve_input_device(choice: Optional[Union[int, str]]):
    """Resolves the input device choice to a device index."""
    if choice is None:
        return None
    if isinstance(choice, int):
        return choice
    try:
        return int(str(choice))
    except ValueError:
        pass
    name = str(choice).lower()
    for idx, d in list_input_devices(pretty=False):
        if name in d['name'].lower():
            logging.info(f"Found matching device: '{d['name']}' with index {idx}")
            return idx
    logging.warning(f"Could not find a device matching '{choice}'. Using default.")
    return None

def check_wake_word(text: str):
    """Checks for the wake word in the transcribed text."""
    text_lower = text.lower().strip()
    best_similarity = 0.0
    for wake_word in CONFIG["WAKE_WORDS"]:
        similarity = SequenceMatcher(None, text_lower, wake_word.lower()).ratio()
        if similarity > best_similarity:
            best_similarity = similarity
    return best_similarity >= CONFIG["WAKE_WORD_SIMILARITY"], best_similarity

def handle_command(text: str) -> str:
    """Placeholder for your command handling logic (e.g., LLM call)."""
    t = (text or "").strip().lower()
    if not t:
        return "I didn’t catch that."
    # Simple rule-based replies for demonstration
    if "turn on" in t and "light" in t:
        return "Okay, turning the lights on."
    if "turn off" in t and "light" in t:
        return "Okay, turning the lights off."
    if "what time" in t or "time is it" in t:
        return time.strftime("It’s %I:%M %p.")
    return f"Command received: “{text}”"

# =============================================================================
# TRANSCRIPTION WORKER
# =============================================================================

_SENTINEL = "__STOP__"

def _transcribe_worker(req_q: MpQueue, res_q: MpQueue, model_name: str, n_threads: int):
    """A long-lived worker process that holds the Whisper model."""
    try:
        logging.info("[worker] Loading model: %s", model_name)
        model = Model(model_name, n_threads=n_threads, print_realtime=False, single_segment=True)
        logging.info("[worker] Model loaded. Ready for transcription.")
        while True:
            item = req_q.get()
            if item is None or (isinstance(item, str) and item == _SENTINEL):
                break
            try:
                audio_f32 = item
                result = model.transcribe(audio_f32)
                text = " ".join([s.text.strip() for s in result if getattr(s, "text", "").strip()])
                res_q.put({"ok": True, "text": text})
            except Exception as e:
                logging.error(f"[worker] Transcription error: {e}")
                res_q.put({"ok": False, "error": str(e)})
    except Exception as e:
        logging.error(f"[worker] Initialization failed: {e}")
        res_q.put({"ok": False, "error": f"worker init failed: {e}"})
    finally:
        logging.info("[worker] Shutting down.")

# =============================================================================
# MAIN APPLICATION
# =============================================================================

class SmartHomeAssistant:
    def __init__(self):
        self.cfg = CONFIG
        self.state = AppState()
        self.device_index = resolve_input_device(self.cfg["INPUT_DEVICE"])
        self.block_size = int(self.cfg["SAMPLE_RATE"] * self.cfg["BLOCK_MS"] / 1000)
        self.vad = webrtcvad.Vad(self.cfg["VAD_MODE"])
        self.audio_buffer = queue.Queue()
        self.pre_buffer = []
        self.silence_counter = 0
        self.is_speaking = False

        # Transcription worker setup
        self.req_q: MpQueue = MpQueue(maxsize=8)
        self.res_q: MpQueue = MpQueue(maxsize=8)
        self.worker = Process(
            target=_transcribe_worker,
            args=(self.req_q, self.res_q, self.cfg["MODEL_NAME"], self.cfg["N_THREADS"]),
            daemon=True,
        )
        self.worker.start()

    def _submit_for_transcription(self):
        """Submits the recorded audio buffer for transcription."""
        if self.audio_buffer.empty():
            return
        
        audio_chunks = []
        while not self.audio_buffer.empty():
            audio_chunks.append(self.audio_buffer.get())
        
        combined_audio = np.concatenate(audio_chunks)
        audio_duration_seconds = len(combined_audio) / self.cfg['SAMPLE_RATE']

        if audio_duration_seconds < self.cfg["MIN_AUDIO_SECONDS"]:
            logging.info(f"Skipping transcription for audio chunk shorter than {self.cfg['MIN_AUDIO_SECONDS']}s ({audio_duration_seconds:.2f}s)")
            return

        logging.info(f"Submitting audio chunk of {audio_duration_seconds:.2f}s for transcription.")
        try:
            self.req_q.put_nowait(combined_audio)
        except MpQueue.full:
            logging.warning("Transcription queue is full; dropping audio chunk.")

    def _process_transcription_results(self):
        """Processes results from the transcription worker."""
        try:
            while True:
                msg = self.res_q.get_nowait()
                if not msg or not msg.get("ok"):
                    logging.error("STT error: %s", msg.get("error", "Unknown"))
                    continue

                text = msg.get("text", "").strip()
                if not text:
                    continue
                
                logging.info(f"Transcription result: '{text}'")

                if self.state.mode == "IDLE":
                    is_wake, similarity = check_wake_word(text)
                    if is_wake:
                        self.state.mode = "AWAITING_COMMAND"
                        self.state.last_wake_ts = time.time()
                        logging.info(f"Wake word detected with similarity {similarity:.2f}. Listening for command...")
                        print("\nAssistant: I'm listening...")
                    else:
                        logging.debug(f"No wake word detected (Similarity: {similarity:.2f}). Text: '{text}'")

                elif self.state.mode == "AWAITING_COMMAND":
                    reply = handle_command(text)
                    print(f"Assistant: {reply}\n")
                    self.state.mode = "IDLE"

        except queue.Empty:
            pass # No results in the queue

    def _check_state_timeouts(self):
        """Checks for and handles state timeouts."""
        if self.state.mode == "AWAITING_COMMAND":
            if time.time() - self.state.last_wake_ts > self.cfg["COMMAND_TIMEOUT_S"]:
                logging.info("Command timeout. Returning to IDLE state.")
                print("\nAssistant: Timed out. Say the wake word again when you're ready.\n")
                self.state.mode = "IDLE"

    def _audio_callback(self, indata, frames, time_info, status):
        """The main audio callback function."""
        if status:
            logging.warning(f"Audio stream status: {status}")

        # VAD expects 16-bit PCM, so we convert from float32
        pcm_audio = (indata.flatten() * 32767).astype(np.int16).tobytes()
        
        try:
            is_speech = self.vad.is_speech(pcm_audio, self.cfg["SAMPLE_RATE"])
        except Exception as e:
            logging.error(f"VAD processing error: {e}")
            return

        if is_speech:
            if not self.is_speaking:
                logging.debug("Speech detected.")
                self.is_speaking = True
                # Add pre-buffer to the main buffer to catch the start of speech
                for chunk in self.pre_buffer:
                    self.audio_buffer.put(chunk)
                self.pre_buffer.clear()

            self.audio_buffer.put(indata.copy())
            self.silence_counter = 0
        else:
            if self.is_speaking:
                self.silence_counter += 1
                if self.silence_counter >= self.cfg["VAD_SILENCE_FRAMES"]:
                    logging.debug("Silence detected, processing audio.")
                    self.is_speaking = False
                    self._submit_for_transcription()
                    self.pre_buffer.clear()
            else:
                # Keep a rolling buffer of audio before speech is detected
                self.pre_buffer.append(indata.copy())
                max_pre_buffer_size = int(self.cfg["VAD_BUFFER_SECONDS"] * self.cfg["SAMPLE_RATE"] / self.block_size)
                if len(self.pre_buffer) > max_pre_buffer_size:
                    self.pre_buffer.pop(0)

    def start(self):
        """Starts the assistant."""
        if self.cfg["PRINT_DEVICE_LIST"]:
            list_input_devices()

        logging.info("Starting Smart Home Assistant...")
        logging.info(f"Wake words: {', '.join(self.cfg['WAKE_WORDS'])}")
        logging.info(f"Using device: {self.device_index if self.device_index is not None else 'Default'}")

        try:
            with sd.InputStream(
                device=self.device_index,
                samplerate=self.cfg["SAMPLE_RATE"],
                channels=self.cfg["CHANNELS"],
                blocksize=self.block_size,
                dtype="float32",
                callback=self._audio_callback,
            ):
                print("\nAssistant is running. Say a wake word to begin. Press Ctrl+C to stop.")
                while True:
                    self._process_transcription_results()
                    self._check_state_timeouts()
                    time.sleep(0.1)

        except KeyboardInterrupt:
            logging.info("User interrupted. Shutting down.")
        except Exception as e:
            logging.error(f"An unexpected error occurred: {e}")
        finally:
            self.shutdown()

    def shutdown(self):
        """Shuts down the worker process."""
        logging.info("Sending shutdown signal to worker...")
        try:
            self.req_q.put(_SENTINEL)
        except Exception as e:
            logging.error(f"Error sending sentinel to worker: {e}")
        
        if self.worker.is_alive():
            self.worker.join(timeout=5)
            if self.worker.is_alive():
                logging.warning("Worker process did not terminate gracefully. Forcing termination.")
                self.worker.terminate()
        logging.info("Shutdown complete.")

# =============================================================================
# ENTRYPOINT
# =============================================================================
if __name__ == "__main__":
    assistant = SmartHomeAssistant()
    assistant.start()