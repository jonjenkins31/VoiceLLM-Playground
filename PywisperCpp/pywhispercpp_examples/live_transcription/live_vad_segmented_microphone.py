#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Live segmented microphone transcription using pywhispercpp and WebRTC VAD.

Purpose:
    Capture microphone audio in short blocks, use WebRTC VAD to detect speech,
    buffer speech chunks, and transcribe each completed segment with
    pywhispercpp.

How to use:
    Edit the settings below, then press the IDE play button.

Best for:
    The strongest foundation for an always-listening LLM assistant. It is more
    efficient than speculative windowed transcription because it waits for VAD
    segment boundaries, while still forcing transcription when speech runs long.
"""

import importlib.metadata
import logging
import queue
import threading
import time

import numpy as np
import sounddevice as sd
import webrtcvad

from pywhispercpp import constants
from pywhispercpp.model import Model

# Set base log level to WARNING to silence INFO logs globally
logging.basicConfig(level=logging.WARNING)

# Explicitly mute pywhispercpp internal logs
logging.getLogger("pywhispercpp").setLevel(logging.ERROR)
logging.getLogger("pywhispercpp.model").setLevel(logging.ERROR)

__version__ = importlib.metadata.version('pywhispercpp')


# Play-button settings
MODEL = "medium.en"
INPUT_DEVICE = None
BLOCK_DURATION_MS = 30
VAD_MODE = 2
SILENCE_THRESHOLD = 8
QUEUE_THRESHOLD = 16
MAX_BUFFER_MS = 3000

__header__ = f"""
========================================================
PyWhisperCpp 🎙️ Microphone Live Transcription (VAD-based)
Version: {__version__}
========================================================
"""


class LiveMicWhisper:
    def __init__(self,
                 model='base.en',
                 input_device=None,
                 block_duration_ms=30,
                 vad_mode=2,
                 silence_threshold=8,
                 q_threshold=16,
                 max_buffer_ms=3000,  # NEW: Transcribe after max buffer duration
                 commands_callback=None,
                 **model_params):

        self.sample_rate = constants.WHISPER_SAMPLE_RATE
        self.channels = 1
        self.block_duration = block_duration_ms
        self.block_size = int(self.sample_rate * self.block_duration / 1000)
        self.q = queue.Queue()
        self.input_device = input_device

        self.silence_threshold = silence_threshold
        self.q_threshold = q_threshold
        self._silence_counter = 0

        self.vad = webrtcvad.Vad(vad_mode)
        self.model = Model(model,
                           print_realtime=False,
                           print_progress=False,
                           print_timestamps=False,
                           single_segment=True,
                           no_context=True,
                           **model_params)

        self.commands_callback = commands_callback or self.on_transcript

        # NEW: Transcription timeout
        self.max_buffer_blocks = max_buffer_ms // self.block_duration
        self._block_counter = 0

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            logging.warning(f"Audio status: {status}")
        assert frames == self.block_size

        # Convert float32 [-1, 1] → int16 PCM for webrtcvad
        pcm_audio = (indata[:, 0] * 32768).astype(np.int16).tobytes()

        try:
            is_speech = self.vad.is_speech(pcm_audio, self.sample_rate)
        except webrtcvad.VadError as e:
            logging.error(f"VAD error: {e}")
            return

        if is_speech:
            self.q.put(indata.copy())
            self._silence_counter = 0
            self._block_counter += 1
        else:
            self._silence_counter += 1
            self._block_counter += 1

        # Trigger transcription on silence or max buffer timeout
        if (self._silence_counter >= self.silence_threshold and self.q.qsize() >= self.q_threshold) or \
           (self._block_counter >= self.max_buffer_blocks and self.q.qsize() > 0):
            threading.Thread(target=self._run_transcription, daemon=True).start()
            self._silence_counter = 0
            self._block_counter = 0

    def _run_transcription(self):
        audio_data = np.concatenate(list(self._drain_queue()), axis=0).astype(np.float32)
        padding = np.zeros((self.sample_rate // 2, 1), dtype=np.float32)
        audio_data = np.concatenate([audio_data, padding])
        self.model.transcribe(audio_data, new_segment_callback=self.commands_callback)

    def _drain_queue(self):
        while not self.q.empty():
            yield self.q.get()

    def on_transcript(self, segment):
        if segment.text.strip():
            print(segment.text.strip())

    def start(self):
        print("🎙️ Listening... Speak clearly. Ctrl+C to stop.")
        with sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                dtype='float32',
                channels=self.channels,
                device=self.input_device,
                callback=self._audio_callback):
            try:
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                print("👋 Exiting...")
                return

    @staticmethod
    def available_devices():
        return sd.query_devices()


def _main():
    print(__header__)
    transcriber = LiveMicWhisper(
        model=MODEL,
        input_device=INPUT_DEVICE,
        block_duration_ms=BLOCK_DURATION_MS,
        vad_mode=VAD_MODE,
        silence_threshold=SILENCE_THRESHOLD,
        q_threshold=QUEUE_THRESHOLD,
        max_buffer_ms=MAX_BUFFER_MS,
    )
    transcriber.start()


if __name__ == '__main__':
    _main()
