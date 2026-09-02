#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Improved Real-time speech recognition using pywhispercpp
# Combines best features from stream-3.py, stream-5.py, and transcribe_with_stats.py

import argparse
import os
import sys
import time
import threading
import queue
import tempfile
import wave
from datetime import datetime
from collections import deque

import numpy as np
import sounddevice as sd
from pywhispercpp.model import Model
from pywhispercpp.constants import WHISPER_SAMPLE_RATE

# Whisper C++ default sample rate
WHISPER_SAMPLE_RATE = 16000

def save_temp_wav(data_bytes: bytes, filename=None) -> str:
    """Save PCM 16kHz mono audio to a temporary WAV file (from stream-5)."""
    if filename is None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        filename = tmp.name
        tmp.close()
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)  # Mono
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(WHISPER_SAMPLE_RATE)
        wf.writeframes(data_bytes)
    return filename

def rms_vad(audio_chunk: np.ndarray, threshold: float, sr=WHISPER_SAMPLE_RATE, frame_ms=30) -> bool:
    """RMS-based VAD: returns True if energy exceeds threshold (from stream-5)."""
    frame_len = int(sr * frame_ms / 1000)
    if audio_chunk.size < frame_len:
        return False
    for i in range(0, len(audio_chunk) - frame_len + 1, frame_len):
        frame = audio_chunk[i:i+frame_len]
        rms = np.sqrt(np.mean(frame**2))
        if rms * 1000 > threshold:
            return True
    return False

def vad_simple(pcmf32, threshold=0.6, freq_thold=100.0):
    """
    A simple voice activity detection function.
    It checks if the energy of the audio chunk is above a threshold.
    """
    # Simple energy-based VAD.
    energy = np.sqrt(np.mean(np.square(pcmf32)))
    # A very basic high-pass filter to remove DC offset and low-freq noise
    # This is a rough approximation of the C++ version's freq_thold.
    if np.mean(np.abs(np.fft.rfft(pcmf32)[:int(freq_thold * len(pcmf32) / WHISPER_SAMPLE_RATE)])) < energy / 10:
        return False
    return energy > threshold

def format_time(milliseconds):
    """Convert milliseconds to HH:MM:SS.ms format."""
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

class ImprovedStreamingTranscriber:
    """Improved real-time streaming transcription with enhanced statistics."""
    
    def __init__(self, model_name="medium.en", n_threads=8):
        self.model_name = model_name
        self.n_threads = n_threads
        self.model = None
        self.stats = {
            'total_segments': 0,
            'total_duration': 0,
            'total_text_length': 0,
            'start_time': None,
            'segments': deque(maxlen=1000)
        }
        
    def initialize_model(self):
        """Initialize the Whisper model."""
        try:
            print(f"🔧 Loading model: {self.model_name}")
            self.model = Model(self.model_name, n_threads=self.n_threads)
            print("✓ Model loaded successfully")
            return True
        except Exception as e:
            print(f"✗ [ERROR] Failed to load model: {e}")
            return False
    
    def update_stats(self, segs):
        """Update statistics with new segments."""
        for seg in segs:
            self.stats['segments'].append(seg)
            self.stats['total_segments'] += 1
    
    def print_stats(self):
        """Print current statistics."""
        if not self.stats['segments']:
            return
        
        print("\n" + "="*60)
        print("CURRENT STATISTICS")
        print("="*60)
        
        total_segments = len(self.stats['segments'])
        total_duration = sum(seg.t1 - seg.t0 for seg in self.stats['segments'])
        total_text_length = sum(len(seg.text.strip()) for seg in self.stats['segments'])
        
        print(f"Total Segments: {total_segments}")
        print(f"Total Duration: {format_time(total_duration)} ({total_duration:.1f}ms)")
        print(f"Total Text Length: {total_text_length} characters")
        
        if total_segments > 0:
            avg_duration = total_duration / total_segments
            avg_text_length = total_text_length / total_segments
            print(f"Average Segment Duration: {avg_duration:.1f}ms")
            print(f"Average Text Length: {avg_text_length:.1f} characters")
        
        # Real-time factor calculation
        if self.stats['start_time']:
            elapsed_time = time.time() - self.stats['start_time']
            if total_duration > 0:
                rtf = elapsed_time / (total_duration / 1000)
                print(f"Real-time Factor: {rtf:.2f}x")
        
        print("="*60)

def main():
    """Main function for the improved real-time transcription script."""
    parser = argparse.ArgumentParser(description="Improved Real-time mic transcription using pywhispercpp")
    
    # Core parameters (pywhispercpp supported) - Optimized defaults
    parser.add_argument('-t', '--threads', type=int, default=min(8, os.cpu_count()), help="Number of threads to use during computation")
    parser.add_argument('--step', type=int, default=0, help="Audio step size in milliseconds (0 for VAD mode)")
    parser.add_argument('--length', type=int, default=10000, help="Audio length in milliseconds (minimum 1000ms)")
    parser.add_argument('--keep', type=int, default=200, help="Audio to keep from previous step in ms")
    parser.add_argument('-c', '--capture', type=int, default=-1, help="Capture device ID (-1 for default)")
    parser.add_argument('-vth', '--vad-thold', type=float, default=80.0, help="RMS VAD threshold (from stream-5)")
    parser.add_argument('-fth', '--freq-thold', type=float, default=100.0, help="High-pass frequency cutoff")
    parser.add_argument('--phrase-timeout', type=float, default=3.0, help="Silence duration to end phrase (from stream-5)")
    parser.add_argument('--record-interval', type=float, default=0.1, help="Loop sleep interval (from stream-5)")
    parser.add_argument('-tr', '--translate', action='store_true', default=False, help="Translate from source language to English")
    parser.add_argument('-kc', '--keep-context', action='store_true', default=False, help="Keep context between audio chunks")
    parser.add_argument('-l', '--language', type=str, default="en", help="Spoken language")
    parser.add_argument('-m', '--model', type=str, default='medium.en', help='Model name or path')
    parser.add_argument('-f', '--file', type=str, default="", help="Text output file name")
    parser.add_argument('-sa', '--save-audio', action='store_true', default=False, help="Save the recorded audio to a file")
    
    # Enhanced features from transcribe_with_stats
    parser.add_argument('--stats', action='store_true', help='show detailed statistics')
    parser.add_argument('--detailed-analysis', action='store_true', help='show detailed segmentation analysis')
    parser.add_argument('--timing-analysis', action='store_true', help='show detailed timing analysis')
    
    # Display options
    parser.add_argument('--clear-screen', action='store_true', default=True, help='clear screen for better display')
    parser.add_argument('--live-updates', action='store_true', default=True, help='show live transcription updates')

    args = parser.parse_args()
    
    # --- Parameter Sanity Checks and Setup ---
    args.keep = min(args.keep, args.step)
    args.length = max(args.length, args.step)
    
    n_samples_step = int(1e-3 * args.step * WHISPER_SAMPLE_RATE)
    n_samples_len = int(1e-3 * args.length * WHISPER_SAMPLE_RATE)
    n_samples_keep = int(1e-3 * args.keep * WHISPER_SAMPLE_RATE)
    
    use_vad = n_samples_step <= 0  # Sliding window mode uses VAD

    # --- Initialize Model (optimized from stream-5) ---
    print(f"🔧 Loading model: {args.model}")
    model = Model(args.model, n_threads=args.threads)
    print("✓ Model loaded successfully")
    
    # Initialize transcriber only if stats are needed
    transcriber = None
    if args.stats or args.detailed_analysis or args.timing_analysis:
        transcriber = ImprovedStreamingTranscriber(args.model, args.threads)
        transcriber.model = model  # Use the same model instance
        transcriber.stats['start_time'] = time.time()

    # --- Audio Input Setup (optimized from stream-5) ---
    audio_queue = queue.Queue()

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"Sounddevice callback status: {status}", file=sys.stderr)
        audio_queue.put(indata.copy())

    try:
        stream = sd.InputStream(
            samplerate=WHISPER_SAMPLE_RATE,
            channels=1,
            dtype='float32',
            callback=audio_callback,
            device=args.capture if args.capture != -1 else None
        )
    except Exception as e:
        print(f"Error initializing audio stream: {e}", file=sys.stderr)
        sys.exit(1)

    # --- Main Loop (optimized from stream-5) ---
    stream.start()
    dev = args.capture if args.capture != -1 else stream.device
    print(f"🎙️ Using device {dev}: {sd.query_devices(dev)['name']}")
    print("\n👂 Ready. Speak now... Ctrl+C to stop.\n")

    fout = None
    if args.file:
        fout = open(args.file, "w", encoding="utf-8")
    
    # Buffers and state (optimized from stream-5)
    full_buffer = np.empty((0,), dtype=np.float32)
    phrase_buffer = np.empty((0,), dtype=np.float32)
    last_speech = datetime.utcnow()
    transcriptions = ['']
    
    try:
        with stream:
            while True:
                now = datetime.utcnow()
                
                # Drain queue (optimized from stream-5)
                while not audio_queue.empty():
                    block = audio_queue.get()
                    flat = block.flatten()
                    full_buffer = np.concatenate((full_buffer, flat))
                    phrase_buffer = np.concatenate((phrase_buffer, flat))
                    if rms_vad(flat, args.vad_thold):
                        last_speech = now

                # Check for phrase completion (optimized from stream-5)
                if (now - last_speech).total_seconds() > args.phrase_timeout and phrase_buffer.size:
                    print("\n--- Phrase complete: transcribing... ---")
                    
                    # Convert to int16 bytes (optimized from stream-5)
                    pcm_bytes = (phrase_buffer * 32767).astype(np.int16).tobytes()
                    tmp_wav = save_temp_wav(pcm_bytes)
                    segments = model.transcribe(tmp_wav)
                    os.remove(tmp_wav)

                    text = ' '.join(seg.text.strip() for seg in segments if seg.text)
                    if text:
                        transcriptions[-1] = text
                        transcriptions.append('')

                    phrase_buffer = np.empty((0,), dtype=np.float32)
                    last_speech = now
                    
                    # Display all (optimized)
                    if args.clear_screen:
                        os.system('cls' if os.name=='nt' else 'clear')
                    for line in transcriptions:
                        print(line)
                    print('', end='', flush=True)

                    # Optional statistics (only when requested)
                    if args.stats and transcriber:
                        transcriber.update_stats(segments)
                        transcriber.print_stats()

                # Live update (optimized from stream-5)
                if phrase_buffer.size:
                    pcm_bytes = (phrase_buffer * 32767).astype(np.int16).tobytes()
                    tmp_wav = save_temp_wav(pcm_bytes)
                    segments = model.transcribe(tmp_wav)
                    os.remove(tmp_wav)
                    text = ' '.join(seg.text.strip() for seg in segments if seg.text)
                    if text:
                        transcriptions[-1] = text
                    if args.clear_screen:
                        os.system('cls' if os.name=='nt' else 'clear')
                    for line in transcriptions:
                        print(line)
                    print('', end='', flush=True)

                    # Optional statistics (only when requested)
                    if args.stats and transcriber:
                        transcriber.update_stats(segments)
                        transcriber.print_stats()

                time.sleep(args.record_interval)
                
                # Optional statistics (only when requested)
                if args.stats and phrase_buffer.size > 0 and transcriber:
                    # Update stats with current segments
                    transcriber.update_stats(segments)
                    transcriber.print_stats()

    except KeyboardInterrupt:
        print("\n🛑 Stopping...")
    finally:
        stream.stop()
        stream.close()
        
        if fout:
            fout.close()
            
        # Save full audio if requested (optimized from stream-5)
        if args.save_audio and full_buffer.size:
            fname = f"full_recording_{datetime.now():%Y%m%d%H%M%S}.wav"
            pcm_bytes = (full_buffer * 32767).astype(np.int16).tobytes()
            save_temp_wav(pcm_bytes, filename=fname)
            print(f"Saved full audio to {fname}")
        
        # Final transcript (optimized from stream-5)
        print("\n📝 Final Transcript:")
        for line in transcriptions:
            print(line)



if __name__ == '__main__':
    main() 