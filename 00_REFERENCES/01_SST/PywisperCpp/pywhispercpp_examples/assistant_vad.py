#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
===============================================================================
    assistant.py: Voice Activity Detection Assistant
    ---------------------------------------------------------------------------
    Author: Jonathan
    Project: STT testing
    Version: 1.0
    Date: March 2026

    Python Version: 3.11+
    Dependencies: pywhispercpp, sounddevice, webrtcvad, numpy

    Description:
    - A simple example showcasing the use of `pywhispercpp` as an always-listening assistant.
    - Instead of needing a "wake word", this script simply uses Voice Activity Detection (VAD)
      to detect ANY continuous human speech.
===============================================================================
"""
import argparse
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
        Initializes the Assistant.

        :param model: Whisper model name (e.g., 'tiny.en', 'medium') or direct path to a `.bin` ggml model.
        :param input_device: System ID for the microphone. Leave None for the default system mic.
        :param silence_threshold: Number of audio blocks of silence needed before we consider the sentence "done" and start parsing.
        :param q_threshold: Minimum number of audio blocks in the queue required before we bother transcribing (ignores very short noises).
        :param block_duration: Duration of each audio block pulled from the microphone in milliseconds.
        :param commands_callback: The function to execute whenever text is successfully transcribed (defaults to None, handled later).
        :param model_params: Extra configuration settings passed directly to the pywhispercpp Model class.
        """

        self.input_device = input_device
        self.sample_rate = constants.WHISPER_SAMPLE_RATE  # same as whisper.cpp
        self.channels = 1  # same as whisper.cpp
        self.block_duration = block_duration
        self.block_size = int(self.sample_rate * self.block_duration / 1000)
        self.q = queue.Queue()

        self.vad = webrtcvad.Vad()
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
        This is fired continuously (from a separate background thread) for each block of audio 
        captured by the microphone. We check each block for speech using VAD.
        """
        if status:
            logging.warning(F"underlying audio stack warning:{status}")

        assert frames == self.block_size
        
        # --- Pre-process the audio data ---
        audio_data = np.squeeze(indata)  # remove channel dimension
        audio_data = (audio_data + 1.0) / 2.0  # normalize from [-1,+1] to [0,1]
        audio_data = audio_data.astype(np.float16)
        audio_bytes = audio_data.tobytes()
        
        # --- Voice Activity Detection ---
        # Ask WebRTC VAD if this specific block of audio contains human speech
        detection = self.vad.is_speech(audio_bytes, self.sample_rate)
        
        if detection:
            # If we detect speech, add the raw microphone data to our queue and reset the silence counter
            self.q.put(indata.copy())
            self._silence_counter = 0
        else:
            # If NO speech was detected...
            if self._silence_counter >= self.silence_threshold:
                # We've hit the silence threshold (meaning the user finished speaking).
                # Check if we captured enough audio in the queue to bother transcribing it.
                if self.q.qsize() > self.q_threshold:
                    self._transcribe_speech()
                    self._silence_counter = 0
            else:
                # Still waiting to reach the silence threshold (could just be a brief pause in a sentence)
                self._silence_counter += 1

    def _transcribe_speech(self):
        """
        Gathers all the queued-up audio we just recorded and sends it through Whisper.
        """
        logging.info(f"Speech detected ...")
        audio_data = np.array([])
        
        # Drain the queue, assembling the continuous audio array
        while self.q.qsize() > 0:
            audio_data = np.append(audio_data, self.q.get())
            
        # Appending zeros to the audio data as a workaround for small audio packets (small commands)
        audio_data = np.concatenate([audio_data, np.zeros((int(self.sample_rate) + 10))])
        
        # running the Whisper inference
        self.pwccp_model.transcribe(audio_data,
                                    new_segment_callback=self._new_segment_callback)

    def _new_segment_callback(self, seg):
        if self.commands_callback:
            self.commands_callback(seg.text)

    def start(self) -> None:
        """
        Use this function to kick off the background listening feed. 
        It hooks the microphone stream up to the `_audio_callback` which continuously analyzes it.
        """
        logging.info(f"Starting Assistant ...")
        
        # Open a continuous microphone input stream using sounddevice
        with sd.InputStream(
                device=self.input_device,  # the default input device unless specified
                channels=self.channels,
                samplerate=constants.WHISPER_SAMPLE_RATE,
                blocksize=self.block_size,
                callback=self._audio_callback):

            try:
                logging.info(f"Assistant is listening ... (CTRL+C to stop)")
                # Main thread simply sleeps to keep the program alive while the background audio thread works.
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                logging.info("Assistant stopped")

    @staticmethod
    def available_devices():
        return sd.query_devices()


def _main():
    parser = argparse.ArgumentParser(description="", allow_abbrev=True)
    # Positional args
    parser.add_argument('-m', '--model', default='medium.en', type=str, help="Whisper.cpp model, default to %(default)s")
    parser.add_argument('-ind', '--input_device', type=int, default=None,
                        help=f'Id of The input device (aka microphone)\n'
                             f'available devices {Assistant.available_devices()}')
    parser.add_argument('-st', '--silence_threshold', default=16, type=int,
                        help=f"he duration of silence after which the inference will be running, default to %(default)s")
    parser.add_argument('-bd', '--block_duration', default=30,
                        help=f"minimum time audio updates in ms, default to %(default)s")

    args = parser.parse_args()

    my_assistant = Assistant(model=args.model,
                             input_device=args.input_device,
                             silence_threshold=args.silence_threshold,
                             block_duration=args.block_duration,
                             commands_callback=print)
    my_assistant.start()


if __name__ == '__main__':
    _main()