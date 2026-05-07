#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Live microphone transcription using pywhispercpp and webrtcvad.

- Uses VAD to detect speech and segment input
- Buffers chunks of speech audio
- Sends them to Whisper.cpp for transcription
"""

import argparse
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

__header__ = f"""
========================================================
PyWhisperCpp 🎙️ Microphone Live Transcription (VAD-based)
Version: {__version__}
========================================================
"""


class LiveMicWhisper:
    def __init__(self,
                 model='medium.en',
                 input_device=None,
                 block_duration_ms=30,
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

        self.vad = webrtcvad.Vad(2)  # Aggressiveness: 0–3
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
            print("📝", segment.text.strip())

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
    parser = argparse.ArgumentParser(description="Live mic transcription with Whisper.cpp + VAD")
    parser.add_argument('-m', '--model', default='medium.en', help="Model name or path (default: %(default)s)")
    parser.add_argument('-ind', '--input_device', type=int, default=None,
                        help=f"Microphone device ID (see available devices)")
    parser.add_argument('-bd', '--block_duration', type=int, default=30,
                        help="Block size in ms (10, 20, or 30 ms allowed for VAD)")
    parser.add_argument('-st', '--silence_threshold', type=int, default=8,
                        help="Silence frames before triggering transcription")
    parser.add_argument('-qt', '--q_threshold', type=int, default=16,
                        help="Minimum buffered chunks before transcription")
    parser.add_argument('-mt', '--max_buffer_ms', type=int, default=3000,
                        help="Force transcription if buffer exceeds this many ms")
    args = parser.parse_args()

    transcriber = LiveMicWhisper(
        model=args.model,
        input_device=args.input_device,
        block_duration_ms=args.block_duration,
        silence_threshold=args.silence_threshold,
        q_threshold=args.q_threshold,
        max_buffer_ms=args.max_buffer_ms,
    )
    transcriber.start()


if __name__ == '__main__':
    _main()