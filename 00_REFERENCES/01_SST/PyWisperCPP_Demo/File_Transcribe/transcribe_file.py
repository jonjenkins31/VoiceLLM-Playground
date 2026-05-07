#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
A simple script to transcribe media files using pywhispercpp.
"""

import importlib.metadata
import logging
from datetime import datetime
import pywhispercpp.constants as constants
from pywhispercpp.model import Model
import pywhispercpp.utils as utils

# ----------------------------------------------------------------------------------
# --- Configuration Section ---
# ----------------------------------------------------------------------------------

class Configuration:
    """
    Configuration settings for the transcription process.
    """
    # --- Media Files ---
    # List of media files to be transcribed.
    # Example: ["/path/to/audio1.wav", "/path/to/audio2.mp3"]
    media_files = ["samples/jfk_moon.wav"]

    # --- Model ---
    # Path to the `ggml` model, or just the model name.
    model_name = "medium.en"

    # --- Processing ---
    # Number of processors to use during computation.
    # Set to None to let the system decide.
    processors = None

    # --- Output Files ---
    # Set to True to generate the corresponding output file.
    output_txt = False
    output_vtt = False
    output_srt = False
    output_csv = False

    # --- Whisper Parameters ---
    # These parameters correspond to the transcription options.
    # Refer to pywhispercpp documentation for more details.
    # Example:
    # whisper_params = {
    #     "n_threads": 4,
    #     "translate": "true",
    # }
    whisper_params = {}


# ----------------------------------------------------------------------------------
# --- End of Configuration Section ---
# ----------------------------------------------------------------------------------


__version__ = importlib.metadata.version('pywhispercpp')

__header__ = f"""
PyWhisperCpp
A simple script to transcribe media files.
Version: {__version__}
====================================================
"""


def format_time(milliseconds):
    """Converts milliseconds to HH:MM:SS.ms format."""
    seconds_total = milliseconds / 1000
    minutes, seconds = divmod(seconds_total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{seconds:06.3f}"


def run(config: Configuration):
    """
    Executes the transcription process based on the provided configuration.
    """
    logging.basicConfig(level=logging.INFO)
    logging.info(f"Running with model `{config.model_name}`")

    # Separate model initialization parameters from transcription parameters
    model_init_params = {}
    transcribe_params = config.whisper_params.copy()

    # Handle n_threads as a model init parameter
    if 'n_threads' in transcribe_params and transcribe_params['n_threads'] is not None:
        model_init_params['n_threads'] = transcribe_params['n_threads']
        del transcribe_params['n_threads']

    # Remove None values to use pywhispercpp defaults where applicable
    transcribe_params = {k: v for k, v in transcribe_params.items() if v is not None}

    logging.info(f"Model init params: {model_init_params}")
    logging.info(f"Transcribe params: {transcribe_params}")

    m = Model(config.model_name, **model_init_params)
    logging.info(f"System info: n_threads = {m.get_params()['n_threads']} | Processors = {config.processors} "
                 f"| {m.system_info()}")

    for file in config.media_files:
        logging.info(f"Processing file {file} ...")

        segments = []

        def new_segment_callback(segment):
            """Callback for new segments as they're processed"""
            segments.append(segment)
            start_time_str = format_time(segment.t0)
            end_time_str = format_time(segment.t1)
            print(f"[{start_time_str} - {end_time_str}] {segment.text.strip()}")

        def progress_callback(progress):
            """Callback for progress updates"""
            capped_progress = min(progress, 100)
            if progress > 100:
                print(f"\rProgress: {capped_progress}% (raw: {progress:.1f}%)", end="", flush=True)
            else:
                print(f"\rProgress: {capped_progress}%", end="", flush=True)

        try:
            import time
            transcription_start_time = time.time()

            segs = m.transcribe(
                file,
                new_segment_callback=new_segment_callback,
                progress_callback=progress_callback,
                n_processors=config.processors,
                **transcribe_params
            )

            transcription_end_time = time.time()
            pure_transcription_time = transcription_end_time - transcription_start_time

            print()  # New line after progress

            print("\n--- TRANSCRIPTION SUMMARY ---")
            print(f"Total segments: {len(segs)}")
            print(f"Pure transcription time: {pure_transcription_time:.3f} seconds")

            if segs:
                audio_duration = segs[-1].t1 / 1000.0
                print(f"Audio duration: {audio_duration:.3f} seconds")
                print(f"Real-time factor: {pure_transcription_time / audio_duration:.2f}x")

                total_text_length = sum(len(seg.text.strip()) for seg in segs)
                print(f"Total text length: {total_text_length} characters")
                print(f"Average segment length: {total_text_length / len(segs):.1f} characters")

                model_params = m.get_params()
                print(f"Model threads used: {model_params.get('n_threads', 'N/A')}")
                print(f"Model context size: {model_params.get('audio_ctx', 'N/A')}")

            print("\n--- COMPLETE TRANSCRIPTION ---")
            for seg in segs:
                start_time_str = format_time(seg.t0)
                end_time_str = format_time(seg.t1)
                print(f"[{start_time_str} - {end_time_str}] {seg.text.strip()}")

            print("\n--- TIMINGS ---")
            m.print_timings()
            print("\n--- END ---\n")

            if config.output_txt:
                logging.info("Saving result as a txt file ...")
                txt_file = utils.output_txt(segs, file)
                logging.info(f"txt file saved to {txt_file}")
            if config.output_vtt:
                logging.info("Saving results as a vtt file ...")
                vtt_file = utils.output_vtt(segs, file)
                logging.info(f"vtt file saved to {vtt_file}")
            if config.output_srt:
                logging.info("Saving results as a srt file ...")
                srt_file = utils.output_srt(segs, file)
                logging.info(f"srt file saved to {srt_file}")
            if config.output_csv:
                logging.info("Saving results as a csv file ...")
                csv_file = utils.output_csv(segs, file)
                logging.info(f"csv file saved to {csv_file}")

        except Exception as e:
            logging.error(f"Error processing file {file}: {str(e)}")
            print(f"Error: {str(e)}")
            continue


if __name__ == '__main__':
    print(__header__)
    configuration = Configuration()
    if not configuration.media_files:
        print("Error: No media files specified in the Configuration section.")
    else:
        run(configuration)
