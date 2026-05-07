#!/usr/bin/env python3
"""
Enhanced transcription script with detailed segmentation and timing statistics.
Based on cli.py but focused on terminal output of detailed statistics.
"""

import sys
import time
import numpy as np
import soundfile as sf
from pywhispercpp.model import Model
from pywhispercpp.constants import WHISPER_SAMPLE_RATE

# ----------------------------------------------------------------------------------
# --- Configuration Section ---
# ----------------------------------------------------------------------------------

class Configuration:
    """
    Configuration settings for the transcription process.
    """
    # --- Audio File ---
    # Path to the audio file to be transcribed.
    audio_file = "samples/jfk_moon.wav"

    # --- Model ---
    # Model name or path.
    model_name = "medium.en"

    # --- Processing ---
    # Number of compute threads.
    threads = 4

    # --- Language ---
    # Language code or "auto" for automatic detection.
    language = "auto"

    # --- Transcription Options ---
    # Set to True to translate the output to English.
    translate = False
    # Disable temperature fallback.
    no_fallback = False

# ----------------------------------------------------------------------------------
# --- End of Configuration Section ---
# ----------------------------------------------------------------------------------

def load_audio(path: str) -> np.ndarray:
    data, sr = sf.read(path, dtype='float32')
    if sr != WHISPER_SAMPLE_RATE:
        raise RuntimeError(f"Unsupported sample rate {sr}, expected {WHISPER_SAMPLE_RATE}")
    # mono
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data


def format_time(milliseconds):
    """Converts milliseconds to HH:MM:SS.ms format."""
    seconds_total = milliseconds / 1000
    minutes, seconds = divmod(seconds_total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{seconds:06.3f}"


def print_segmentation_analysis(segs):
    """Print detailed segmentation analysis to terminal."""
    print("\n" + "="*60)
    print("SEGMENTATION ANALYSIS")
    print("="*60)
    
    if not segs:
        print("No segments found!")
        return
    
    # Basic statistics
    total_segments = len(segs)
    total_duration = segs[-1].t1 - segs[0].t0
    total_text_length = sum(len(seg.text.strip()) for seg in segs)
    
    print(f"Total Segments: {total_segments}")
    print(f"Total Duration: {format_time(total_duration)} ({total_duration:.1f}ms)")
    print(f"Total Text Length: {total_text_length} characters")
    print(f"Average Segment Duration: {total_duration/total_segments:.1f}ms")
    print(f"Average Text Length: {total_text_length/total_segments:.1f} characters")
    
    # Segment-by-segment analysis
    print(f"\n{'Segment':<8} {'Start':<12} {'End':<12} {'Duration':<10} {'Chars':<6} {'Text'}")
    print("-" * 80)
    
    for i, seg in enumerate(segs, 1):
        duration = seg.t1 - seg.t0
        text_length = len(seg.text.strip())
        start_time = format_time(seg.t0)
        end_time = format_time(seg.t1)
        
        # Truncate text if too long for display
        display_text = seg.text.strip()
        if len(display_text) > 50:
            display_text = display_text[:47] + "..."
        
        print(f"{i:<8} {start_time:<12} {end_time:<12} {duration:<10.0f} {text_length:<6} {display_text}")
    
    # Timing distribution analysis
    print(f"\nTIMING DISTRIBUTION:")
    print("-" * 40)
    
    durations = [seg.t1 - seg.t0 for seg in segs]
    durations.sort()
    
    if len(durations) > 0:
        print(f"Shortest segment: {durations[0]:.1f}ms")
        print(f"Longest segment: {durations[-1]:.1f}ms")
        print(f"Median segment: {durations[len(durations)//2]:.1f}ms")
        
        # Quartiles
        q1_idx = len(durations) // 4
        q3_idx = 3 * len(durations) // 4
        print(f"Q1 (25th percentile): {durations[q1_idx]:.1f}ms")
        print(f"Q3 (75th percentile): {durations[q3_idx]:.1f}ms")
    
    # Text analysis
    print(f"\nTEXT ANALYSIS:")
    print("-" * 40)
    
    word_counts = [len(seg.text.strip().split()) for seg in segs]
    total_words = sum(word_counts)
    
    print(f"Total Words: {total_words}")
    print(f"Average Words per Segment: {total_words/total_segments:.1f}")
    print(f"Words per Second: {total_words/(total_duration/1000):.1f}")
    
    # Character density
    print(f"Character Density: {total_text_length/(total_duration/1000):.1f} chars/sec")


def print_timing_analysis(model, transcription_time, audio_duration, segs):
    """Print detailed timing analysis to terminal."""
    print("\n" + "="*60)
    print("TIMING ANALYSIS")
    print("="*60)
    
    # Calculate transcription coverage
    if segs:
        transcription_coverage = segs[-1].t1 / 1000.0  # Convert from ms to seconds
        coverage_percentage = (transcription_coverage / audio_duration) * 100
    else:
        transcription_coverage = 0
        coverage_percentage = 0
    
    print(f"Raw Audio Duration: {format_time(audio_duration*1000)} ({audio_duration:.3f}s)")
    print(f"Transcription Coverage: {format_time(transcription_coverage*1000)} ({transcription_coverage:.3f}s)")
    print(f"Coverage Percentage: {coverage_percentage:.1f}%")
    print(f"Transcription Time: {transcription_time:.3f}s")
    
    # Calculate real-time factor based on transcription coverage
    if transcription_coverage > 0:
        rtf_coverage = transcription_time / transcription_coverage
        print(f"Real-time Factor (vs coverage): {rtf_coverage:.2f}x")
    
    rtf_total = transcription_time / audio_duration
    print(f"Real-time Factor (vs total audio): {rtf_total:.2f}x")
    
    if transcription_time < audio_duration:
        print("✓ Faster than real-time")
    else:
        print("✗ Slower than real-time")
    
    # Model information
    try:
        model_params = model.get_params()
        print(f"\nModel Configuration:")
        print(f"  Threads: {model_params.get('n_threads', 'N/A')}")
        print(f"  Context Size: {model_params.get('audio_ctx', 'N/A')}")
    except:
        print("Model parameters not available")
    
    # Performance metrics
    print(f"\nPerformance Metrics:")
    print(f"  Processing Speed: {audio_duration/transcription_time:.2f}x real-time")
    print(f"  Efficiency: {audio_duration/transcription_time:.1f} seconds of audio per second of processing")


def run(config: Configuration):
    """
    Executes the transcription and analysis based on the provided configuration.
    """
    print("Enhanced Transcription with Detailed Statistics")
    print("=" * 60)
    print(f"Audio File: {config.audio_file}")
    print(f"Model: {config.model_name}")
    print(f"Threads: {config.threads}")
    print(f"Language: {config.language}")
    print(f"Translate: {config.translate}")
    print("=" * 60)

    # Initialize model
    try:
        model_init_params = {
            'n_threads': config.threads
        }
        
        model_init_params = {k: v for k, v in model_init_params.items() if v is not None}
        
        print(f"\nLoading model: {config.model_name}...")
        model = Model(config.model_name, **model_init_params)
        print("✓ Model loaded successfully")
        
    except Exception as e:
        print(f"✗ [ERROR] Failed to load model: {e}", file=sys.stderr)
        sys.exit(1)

    # Load and process audio
    try:
        print(f"\nLoading audio: {config.audio_file}...")
        audio = load_audio(config.audio_file)
        print("✓ Audio loaded successfully")
        
        # Calculate audio duration
        audio_duration = len(audio) / WHISPER_SAMPLE_RATE
        print(f"Audio duration: {audio_duration:.3f} seconds")
        
    except Exception as e:
        print(f"✗ [ERROR] Failed to load audio: {e}", file=sys.stderr)
        sys.exit(1)

    # Transcribe with timing
    try:
        print(f"\nStarting transcription...")
        
        # Prepare transcription parameters
        transcribe_params = {}
        if config.language and config.language != 'auto':
            transcribe_params['language'] = config.language
        if config.translate:
            transcribe_params['translate'] = True
        if config.no_fallback:
            transcribe_params['temperature'] = 0.0
        
        # Time the transcription
        start_time = time.time()
        segs = model.transcribe(audio, **transcribe_params)
        end_time = time.time()
        
        transcription_time = end_time - start_time
        print("✓ Transcription completed")
        
    except Exception as e:
        print(f"✗ [ERROR] Transcription failed: {e}", file=sys.stderr)
        sys.exit(1)

    # Print detailed analysis
    print_segmentation_analysis(segs)
    print_timing_analysis(model, transcription_time, audio_duration, segs)
    
    # Print raw transcription
    print("\n" + "="*60)
    print("RAW TRANSCRIPTION")
    print("="*60)
    
    for i, seg in enumerate(segs, 1):
        start_time_str = format_time(seg.t0)
        end_time_str = format_time(seg.t1)
        print(f"[{start_time_str} --> {end_time_str}] {seg.text.strip()}")
    
    # Print model timings
    print("\n" + "="*60)
    print("MODEL TIMINGS")
    print("="*60)
    model.print_timings()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)


if __name__ == '__main__':
    configuration = Configuration()
    run(configuration)