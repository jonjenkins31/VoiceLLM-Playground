#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Simple Microphone Transcription with pywhispercpp

A clean, readable example that shows exactly what's happening during transcription.
Easy to understand and modify for your needs.

Just change the settings below and run the script!
"""

import time
import sounddevice as sd
import numpy as np
from pywhispercpp.model import Model
from pywhispercpp.constants import WHISPER_SAMPLE_RATE


# =============================================================================
# CONFIGURATION - Change these settings as needed
# =============================================================================

# Recording settings
RECORDING_DURATION = 5              # Recording time in seconds
SAMPLE_RATE = WHISPER_SAMPLE_RATE   # Audio sample rate (16000 Hz for Whisper)
CHANNELS = 1                        # Number of audio channels (1 = mono, 2 = stereo)

# Model settings
MODEL_NAME = "medium.en"              # Whisper model to use

# Display settings
SHOW_TIMINGS = False                # Show detailed timing information
SHOW_TIMESTAMPS = False             # Show timestamps for each segment
SHOW_PROGRESS = True                # Show progress during transcription
SHOW_STATISTICS = True              # Show word/character counts


# =============================================================================
# FUNCTIONS
# =============================================================================

def print_header():
    """Print a clean header with program info."""
    print("=" * 60)
    print("Simple Microphone Transcription")
    print("=" * 60)
    print("This program will:")
    print("1. Record audio from your microphone")
    print("2. Transcribe the audio using Whisper")
    print("3. Display the results")
    print("=" * 60)


def print_configuration():
    """Show current configuration settings."""
    print(f"\nConfiguration:")
    print(f"   Duration: {RECORDING_DURATION} seconds")
    print(f"   Model: {MODEL_NAME}")
    print(f"   Sample rate: {SAMPLE_RATE} Hz")
    print(f"   Channels: {CHANNELS}")
    print(f"   Show timings: {SHOW_TIMINGS}")
    print(f"   Show timestamps: {SHOW_TIMESTAMPS}")
    print(f"   Show progress: {SHOW_PROGRESS}")
    print(f"   Show statistics: {SHOW_STATISTICS}")


def record_audio():
    """
    Record audio from microphone.
    
    Returns:
        numpy array of recorded audio
    """
    print(f"\nRecording {RECORDING_DURATION} seconds of audio...")
    print("   Speak now! (Press Ctrl+C to stop early)")
    
    # Record audio
    recording = sd.rec(
        int(RECORDING_DURATION * SAMPLE_RATE), 
        samplerate=SAMPLE_RATE, 
        channels=CHANNELS,
        dtype=np.float32
    )
    
    # Wait for recording to complete
    sd.wait()
    
    print("Recording complete!")
    return recording


def transcribe_audio(audio):
    """
    Transcribe audio using Whisper model.
    
    Args:
        audio: numpy array of audio data
    
    Returns:
        tuple: (segments, timing_info)
            - segments: List of transcription segments
            - timing_info: dict with timing details
    """
    # Initialize the model
    model = Model(
        MODEL_NAME,
        print_realtime=SHOW_PROGRESS,  # Show progress during transcription
        single_segment=True            # Get one continuous segment
    )
    
    # Transcribe the audio
    segments = model.transcribe(audio)
    
    # Calculate timing information
    audio_duration = len(audio) / SAMPLE_RATE
    
    timing_info = {
        'model_name': MODEL_NAME,
        'audio_duration': audio_duration,
        'segments_count': len(segments),
        'model': model  # Keep model reference for detailed timings if needed
    }
    
    return segments, timing_info


def display_results(segments, timing_info):
    """
    Display transcription results and timing information in a clean format.
    
    Args:
        segments: List of transcription segments
        timing_info: dict with timing details
    """
    print(f"\nModel: {timing_info['model_name']}")
    print(f"Transcribing {timing_info['audio_duration']:.1f} seconds of audio...")
    
    print(f"\nTRANSCRIPTION RESULTS:")
    print("-" * 40)
    
    if not segments:
        print("No transcription results")
        return
    
    # Combine all segments into one text
    full_text = " ".join([segment.text.strip() for segment in segments]).strip()
    
    if SHOW_TIMESTAMPS:
        # Show each segment with timestamps
        for i, segment in enumerate(segments, 1):
            start_time = segment.t0
            end_time = segment.t1
            text = segment.text.strip()
            
            print(f"Segment {i}: [{start_time:.1f}s - {end_time:.1f}s]")
            print(f"  {text}")
            print()
    else:
        # Show just the full text
        print(full_text)
    
    print("-" * 40)
    
    # Display timing information
    print(f"\nTIMING INFORMATION:")
    print(f"   Model: {timing_info['model_name']}")
    print(f"   Audio duration: {timing_info['audio_duration']:.1f} seconds")
    print(f"   Segments: {timing_info['segments_count']}")
    
    if SHOW_TIMINGS:
        print(f"\nDetailed Timing Details:")
        timing_info['model'].print_timings()
    
    if SHOW_STATISTICS:
        print(f"\nSTATISTICS:")
        print(f"   Total words: {len(full_text.split())}")
        print(f"   Total characters: {len(full_text)}")


def main():
    """Main function - orchestrates the entire process."""
    # Print header
    print_header()
    
    # Show configuration
    print_configuration()
    
    try:
        # Step 1: Record audio
        audio = record_audio()
        
        # Step 2: Transcribe audio
        segments, timing_info = transcribe_audio(audio)
        
        # Step 3: Display results
        display_results(segments, timing_info)
        
        print(f"\nTranscription complete!")
        
    except KeyboardInterrupt:
        print(f"\nRecording stopped by user")
    except Exception as e:
        print(f"\nError: {e}")
        print("   Make sure your microphone is working and not being used by another application")


if __name__ == '__main__':
    main()