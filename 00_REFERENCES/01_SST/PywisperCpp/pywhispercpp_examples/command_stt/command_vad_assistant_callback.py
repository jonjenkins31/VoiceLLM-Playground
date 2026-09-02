#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Command-style VAD assistant callback example.

Purpose:
    Use WebRTC VAD to detect speech, transcribe the captured audio with
    pywhispercpp, and send the recognized command text to a callback.

How to use:
    Edit the settings below, then press the IDE play button.

Best for:
    Short command STT experiments where another function should receive the
    recognized text.
"""
import importlib.metadata
import queue
import time
from typing import Callable
import numpy as np
import sounddevice as sd
import pywhispercpp.constants as constants
import webrtcvad
import logging
from pywhispercpp.model import Model

__version__ = importlib.metadata.version('pywhispercpp')


# Play-button settings
MODEL = "medium.en"
INPUT_DEVICE = None
SILENCE_THRESHOLD = 16
QUEUE_THRESHOLD = 16
BLOCK_DURATION_MS = 30
VAD_MODE = 2
PADDING_MS = 500

__header__ = f"""
=====================================
PyWhisperCpp
A simple assistant using Whisper.cpp
Version: {__version__}               
=====================================
"""


class Assistant:
    """
    Assistant class

    Example usage
    ```python
    from pywhispercpp.examples.assistant import Assistant

    my_assistant = Assistant(commands_callback=print, n_threads=8)
    my_assistant.start()
    ```
    """

    def __init__(self,
                 model='medium.en',
                 input_device: int = None,
                 silence_threshold: int = 8,
                 q_threshold: int = 16,
                 block_duration: int = 30,
                 commands_callback: Callable[[str], None] = None,
                 **model_params):

        """
        :param model: whisper.cpp model name or a direct path to a`ggml` model
        :param input_device: The input device (aka microphone), keep it None to take the default
        :param silence_threshold: The duration of silence after which the inference will be running
        :param q_threshold: The inference won't be running until the data queue is having at least `q_threshold` elements
        :param block_duration: minimum time audio updates in ms
        :param commands_callback: The callback to run when a command is received
        :param model_log_level: Logging level
        :param model_params: any other parameter to pass to the whsiper.cpp model see ::: pywhispercpp.constants.PARAMS_SCHEMA
        """

        self.input_device = input_device
        self.sample_rate = constants.WHISPER_SAMPLE_RATE  # same as whisper.cpp
        self.channels = 1  # same as whisper.cpp
        self.block_duration = block_duration
        self.block_size = int(self.sample_rate * self.block_duration / 1000)
        self.q = queue.Queue()

        self.vad = webrtcvad.Vad(VAD_MODE)
        self.silence_threshold = silence_threshold
        self.q_threshold = q_threshold
        self._silence_counter = 0

        self.pwccp_model = Model(model,
                                 print_realtime=False,
                                 print_progress=False,
                                 print_timestamps=False,
                                 single_segment=True,
                                 no_context=True,
                                 **model_params)
        self.commands_callback = commands_callback

    def _audio_callback(self, indata, frames, time, status):
        """
        This is called (from a separate thread) for each audio block.
        """
        if status:
            logging.warning(F"underlying audio stack warning:{status}")

        assert frames == self.block_size
        pcm_audio = (indata[:, 0] * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
        try:
            detection = self.vad.is_speech(pcm_audio, self.sample_rate)
        except webrtcvad.VadError as exc:
            logging.warning(f"VAD error: {exc}")
            return
        if detection:
            self.q.put(indata.copy())
            self._silence_counter = 0
        else:
            if self._silence_counter >= self.silence_threshold:
                if self.q.qsize() > self.q_threshold:
                    self._transcribe_speech()
                    self._silence_counter = 0
            else:
                self._silence_counter += 1

    def _transcribe_speech(self):
        logging.info(f"Speech detected ...")
        chunks = []
        while not self.q.empty():
            chunks.append(self.q.get())
        if not chunks:
            return
        audio_data = np.concatenate(chunks, axis=0).astype(np.float32).reshape(-1)
        # Appending zeros to the audio data as a workaround for small audio packets (small commands)
        padding = np.zeros(int(self.sample_rate * PADDING_MS / 1000), dtype=np.float32)
        audio_data = np.concatenate([audio_data, padding])
        # running the inference
        self.pwccp_model.transcribe(audio_data,
                                    new_segment_callback=self._new_segment_callback)

    def _new_segment_callback(self, seg):
        if self.commands_callback:
            self.commands_callback(seg.text)

    def start(self) -> None:
        """
        Use this function to start the assistant
        :return: None
        """
        logging.info(f"Starting Assistant ...")
        with sd.InputStream(
                device=self.input_device,  # the default input device
                channels=self.channels,
                samplerate=constants.WHISPER_SAMPLE_RATE,
                blocksize=self.block_size,
                callback=self._audio_callback):

            try:
                logging.info(f"Assistant is listening ... (CTRL+C to stop)")
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                logging.info("Assistant stopped")

    @staticmethod
    def available_devices():
        return sd.query_devices()


def _main():
    print(__header__)
    my_assistant = Assistant(model=MODEL,
                             input_device=INPUT_DEVICE,
                             silence_threshold=SILENCE_THRESHOLD,
                             q_threshold=QUEUE_THRESHOLD,
                             block_duration=BLOCK_DURATION_MS,
                             redirect_whispercpp_logs_to=False,
                             commands_callback=print)
    my_assistant.start()


if __name__ == '__main__':
    _main()
