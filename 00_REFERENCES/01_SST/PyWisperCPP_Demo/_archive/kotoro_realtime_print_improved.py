#!/usr/bin/env python3
"""
Kotoro Realtime Print Improved - Real-time speech recognition with robust VAD
================================================================================

A real-time speech recognition script that combines the robust VAD implementation
from microphone3.py with the clean output format from realtime_print.py.

Key Features:
- Uses webrtcvad for robust speech detection (like microphone3.py)
- Clean output format (like realtime_print.py)
- Status indicator on current line
- Transcription lines above status
- Robust audio processing and transcription
- Cross-platform support

Usage:
    python kotoro_realtime_print_improved.py
    python kotoro_realtime_print_improved.py --model medium.en

Dependencies:
- pywhispercpp (for transcription)
- sounddevice (for audio capture)
- webrtcvad (for robust VAD)
- numpy, wave, tempfile
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import importlib.metadata
import queue
import time
import logging
import os
import tempfile
import wave
import numpy as np
import sounddevice as sd
import webrtcvad
from typing import Callable
from datetime import datetime

from pywhispercpp.model import Model
from pywhispercpp.constants import WHISPER_SAMPLE_RATE

# =============================================================================
# CONSTANTS
# =============================================================================
AUDIO_CHANNELS = 1
AUDIO_DTYPE = 'float32'
PCM_SAMPLER_WIDTH = 2  # bytes for 16-bit PCM

__version__ = importlib.metadata.version('pywhispercpp')

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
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


def parse_args():
    """Parse command line arguments."""
    p = argparse.ArgumentParser(description='Kotoro real-time speech recognition with robust VAD')
    p.add_argument('--model', default='medium.en', 
                   help='Model name or path (e.g., tiny.en, base.en, medium.en)')
    p.add_argument('--input_device', type=int, default=None,
                   help='Input device ID (microphone)')
    p.add_argument('--silence_threshold', default=16, type=int,
                   help='Duration of silence after which inference will run')
    p.add_argument('--block_duration', default=30, type=int,
                   help='Minimum time audio updates in ms')
    p.add_argument('--q_threshold', default=16, type=int,
                   help='Minimum queue size before transcription')
    p.add_argument('--debug', action='store_true',
                   help='Show debug information')
    return p.parse_args()


# =============================================================================
# MAIN ASSISTANT CLASS
# =============================================================================
class KotoroAssistant:
    """
    Kotoro Assistant class with robust VAD and clean output format
    """

    def __init__(self,
                 model='medium.en',
                 input_device: int = None,
                 silence_threshold: int = 16,
                 q_threshold: int = 16,
                 block_duration: int = 30,
                 debug: bool = False,
                 **model_params):

        self.input_device = input_device
        self.sample_rate = WHISPER_SAMPLE_RATE
        self.channels = 1
        self.block_duration = block_duration
        self.block_size = int(self.sample_rate * self.block_duration / 1000)
        self.q = queue.Queue()

        # VAD setup
        self.vad = webrtcvad.Vad()
        self.silence_threshold = silence_threshold
        self.q_threshold = q_threshold
        self._silence_counter = 0
        self.debug = debug

        # State management
        self.is_recording = False
        self.is_transcribing = False

        # Model setup
        self.pwccp_model = Model(model,
                                 print_realtime=False,
                                 print_progress=False,
                                 print_timestamps=False,
                                 single_segment=True,
                                 no_context=True,
                                 **model_params)

    def _audio_callback(self, indata, frames, time, status):
        """
        Audio callback with clean output format
        """
        if status:
            logging.warning(f"Underlying audio stack warning: {status}")

        assert frames == self.block_size
        
        # WebRTC VAD wants 16-bit PCM bytes; indata is 2-D (frames, 1).
        # The old float16-[0,1] map crashed on the rows and was the wrong
        # format anyway — same bug fixed in simple Microphone VAD.py.
        mono = indata[:, 0] if indata.ndim > 1 else indata
        audio_data = (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        
        # VAD detection
        detection = self.vad.is_speech(audio_data, self.sample_rate)
        
        if detection:
            # Speech detected
            self.q.put(indata.copy())
            self._silence_counter = 0
            
            # Show recording status if not already recording
            if not self.is_recording:
                print("\r🎤 recording...", end='', flush=True)
                self.is_recording = True
                self.is_transcribing = False
                
        else:
            # Silence detected
            if self._silence_counter >= self.silence_threshold:
                if self.q.qsize() > self.q_threshold:
                    # Show transcribing status
                    print("\r🔄 transcribing...", end='', flush=True)
                    self.is_transcribing = True
                    self.is_recording = False
                    self._transcribe_speech()
                    self._silence_counter = 0
            else:
                self._silence_counter += 1

    def _transcribe_speech(self):
        """Transcribe the collected speech with clean output format"""
        if self.debug:
            logging.info("Speech detected, transcribing...")
        
        # Collect all audio data
        audio_data = np.array([])
        while self.q.qsize() > 0:
            audio_data = np.append(audio_data, self.q.get())
        
        # Add padding for small audio packets (workaround from microphone3.py)
        audio_data = np.concatenate([audio_data, np.zeros((int(self.sample_rate) + 10))])
        
        # Run transcription
        self.pwccp_model.transcribe(audio_data,
                                    new_segment_callback=self._new_segment_callback)

    def _new_segment_callback(self, seg):
        """Callback for new transcription segments - clean output like realtime_print.py"""
        if seg.text.strip():
            # Clear the transcribing status and print transcription
            print(f"\r{seg.text.strip()}")
            print("⠴ speak now", end='', flush=True)

    def start(self) -> None:
        """
        Start the assistant with clean output format
        """
        print("Wait until it says 'speak now'")
        
        with sd.InputStream(
                device=self.input_device,
                channels=self.channels,
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                callback=self._audio_callback):

            try:
                print("⠴ speak now", end='', flush=True)
                
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("\nStopping...")


# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main():
    # =========================================================================
    # ARGUMENT PARSING
    # =========================================================================
    args = parse_args()

    # =========================================================================
    # CREATE AND START ASSISTANT
    # =========================================================================
    my_assistant = KotoroAssistant(
        model=args.model,
        input_device=args.input_device,
        silence_threshold=args.silence_threshold,
        q_threshold=args.q_threshold,
        block_duration=args.block_duration,
        debug=args.debug
    )
    
    my_assistant.start()


if __name__ == '__main__':
    main() 