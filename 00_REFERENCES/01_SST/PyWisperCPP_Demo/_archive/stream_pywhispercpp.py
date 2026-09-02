#!/usr/bin/env python3
"""
Real-time speech recognition using pywhispercpp with microphone input.
Based on stream.cpp but adapted for pywhispercpp with enhanced statistics.
"""

import argparse
import sys
import time
import threading
import numpy as np
import soundfile as sf
from collections import deque
from pywhispercpp.model import Model
from pywhispercpp.utils import to_timestamp
from pywhispercpp.constants import WHISPER_SAMPLE_RATE
import pyaudio
import queue


class AudioStream:
    """Real-time audio streaming from microphone."""
    
    def __init__(self, sample_rate=WHISPER_SAMPLE_RATE, chunk_size=1024, channels=1):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.channels = channels
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.audio_queue = queue.Queue()
        self.is_recording = False
        
    def start(self, device_id=None):
        """Start audio recording."""
        try:
            self.stream = self.audio.open(
                format=pyaudio.paFloat32,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=device_id,
                frames_per_buffer=self.chunk_size,
                stream_callback=self._audio_callback
            )
            self.is_recording = True
            self.stream.start_stream()
            return True
        except Exception as e:
            print(f"Error starting audio stream: {e}")
            return False
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback for audio data."""
        if self.is_recording:
            audio_data = np.frombuffer(in_data, dtype=np.float32)
            self.audio_queue.put(audio_data)
        return (None, pyaudio.paContinue)
    
    def get_audio(self, duration_ms):
        """Get audio data for specified duration."""
        samples_needed = int(self.sample_rate * duration_ms / 1000)
        audio_data = []
        
        while len(audio_data) < samples_needed and self.is_recording:
            try:
                chunk = self.audio_queue.get(timeout=0.1)
                audio_data.extend(chunk)
            except queue.Empty:
                break
        
        return np.array(audio_data[:samples_needed], dtype=np.float32)
    
    def clear(self):
        """Clear audio buffer."""
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
    
    def stop(self):
        """Stop audio recording."""
        self.is_recording = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.audio.terminate()


class VAD:
    """Simple Voice Activity Detection."""
    
    @staticmethod
    def simple_vad(audio, sample_rate, window_ms=1000, vad_threshold=0.6, freq_threshold=100.0):
        """Simple VAD implementation."""
        if len(audio) == 0:
            return False
        
        # Calculate RMS energy
        rms = np.sqrt(np.mean(audio**2))
        
        # Simple energy-based VAD
        return rms > vad_threshold


class StreamingTranscriber:
    """Real-time streaming transcription with statistics."""
    
    def __init__(self, model_name="medium.en", n_threads=4, **kwargs):
        self.model_name = model_name
        self.n_threads = n_threads
        self.model = None
        self.audio_stream = None
        self.stats = {
            'total_segments': 0,
            'total_duration': 0,
            'total_text_length': 0,
            'start_time': None,
            'segments': deque(maxlen=1000)  # Keep last 1000 segments
        }
        
    def initialize_model(self):
        """Initialize the Whisper model."""
        try:
            print(f"Loading model: {self.model_name}...")
            self.model = Model(self.model_name, n_threads=self.n_threads)
            print("✓ Model loaded successfully")
            return True
        except Exception as e:
            print(f"✗ [ERROR] Failed to load model: {e}")
            return False
    
    def initialize_audio(self, device_id=None):
        """Initialize audio stream."""
        try:
            self.audio_stream = AudioStream()
            if self.audio_stream.start(device_id):
                print("✓ Audio stream initialized")
                return True
            else:
                print("✗ Failed to initialize audio stream")
                return False
        except Exception as e:
            print(f"✗ [ERROR] Audio initialization failed: {e}")
            return False
    
    def format_time(self, milliseconds):
        """Convert milliseconds to HH:MM:SS.ms format."""
        seconds_total = milliseconds / 1000
        minutes, seconds = divmod(seconds_total, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{int(hours):02d}:{int(minutes):02d}:{seconds:06.3f}"
    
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
        print(f"Total Duration: {self.format_time(total_duration)} ({total_duration:.1f}ms)")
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
    
    def update_stats(self, segs):
        """Update statistics with new segments."""
        for seg in segs:
            self.stats['segments'].append(seg)
            self.stats['total_segments'] += 1
    
    def run_streaming(self, step_ms=3000, length_ms=10000, keep_ms=200, 
                     use_vad=False, vad_threshold=0.6, language="en", 
                     translate=False, no_context=True, show_stats=False):
        """Run streaming transcription."""
        
        # Initialize
        if not self.initialize_model() or not self.initialize_audio():
            return False
        
        self.stats['start_time'] = time.time()
        self._use_vad = use_vad  # Set flag for callback
        
        # Calculate sample counts
        n_samples_step = int(self.audio_stream.sample_rate * step_ms / 1000)
        n_samples_len = int(self.audio_stream.sample_rate * length_ms / 1000)
        n_samples_keep = int(self.audio_stream.sample_rate * keep_ms / 1000)
        
        print(f"\nStreaming Configuration:")
        print(f"  Step: {step_ms}ms ({n_samples_step} samples)")
        print(f"  Length: {length_ms}ms ({n_samples_len} samples)")
        print(f"  Keep: {keep_ms}ms ({n_samples_keep} samples)")
        print(f"  VAD: {'Enabled' if use_vad else 'Disabled'}")
        print(f"  Language: {language}")
        print(f"  Translate: {translate}")
        print("="*60)
        
        print("\n[Start speaking... Press Ctrl+C to stop]")
        
        # Audio buffers
        pcmf32_old = np.array([], dtype=np.float32)
        n_iter = 0
        prompt_tokens = []  # For maintaining context
        
        try:
            while True:
                # Get new audio
                if not use_vad:
                    # Fixed step mode - collect enough audio (like C++ version)
                    pcmf32_new = np.array([], dtype=np.float32)
                    
                    # Collect audio in chunks until we have enough (like C++ while loop)
                    while len(pcmf32_new) < n_samples_step:
                        chunk = self.audio_stream.get_audio(100)  # Get small chunks
                        if len(chunk) == 0:
                            time.sleep(0.001)
                            continue
                        pcmf32_new = np.concatenate([pcmf32_new, chunk])
                    
                    # Combine with previous audio for context (exactly like C++ version)
                    n_samples_new = len(pcmf32_new)
                    n_samples_take = min(len(pcmf32_old), max(0, n_samples_keep + n_samples_len - n_samples_new))
                    
                    # Resize pcmf32 to accommodate both old and new audio
                    pcmf32 = np.zeros(n_samples_new + n_samples_take, dtype=np.float32)
                    
                    # Copy old audio (like C++ memcpy)
                    if n_samples_take > 0:
                        pcmf32[:n_samples_take] = pcmf32_old[-n_samples_take:]
                    
                    # Copy new audio (like C++ memcpy)
                    pcmf32[n_samples_take:] = pcmf32_new
                    
                    # Keep current audio for next iteration
                    pcmf32_old = pcmf32.copy()
                    
                else:
                    # VAD mode
                    pcmf32_new = self.audio_stream.get_audio(2000)
                    
                    if not VAD.simple_vad(pcmf32_new, self.audio_stream.sample_rate, 
                                        vad_threshold=vad_threshold):
                        time.sleep(0.1)
                        continue
                    
                    pcmf32 = self.audio_stream.get_audio(length_ms)
                
                # Transcribe with context (like C++ whisper_full)
                try:
                    transcribe_params = {
                        'language': language if language != 'auto' else None,
                        'translate': translate,
                        'no_context': no_context,
                        'single_segment': not use_vad,  # Like C++ single_segment
                        'print_timestamps': use_vad,     # Like C++ print_timestamps
                    }
                    
                    # Remove None values
                    transcribe_params = {k: v for k, v in transcribe_params.items() if v is not None}
                    
                    # Use prompt tokens for context if enabled
                    if not no_context and prompt_tokens:
                        transcribe_params['prompt_tokens'] = prompt_tokens
                    
                    # Process audio (like C++ whisper_full)
                    segs = self.model.transcribe(pcmf32, **transcribe_params)
                    
                    # Update statistics
                    self.update_stats(segs)
                    
                    # Print results (like C++ version)
                    if not use_vad:
                        # Fixed step mode - clear line and print continuous output
                        print("\33[2K\r", end="")  # Clear line
                        
                        # Print long empty line to clear the previous line (like C++)
                        print(" " * 100, end="")
                        print("\33[2K\r", end="")
                        
                        # Print all segments WITHOUT timestamps (like C++ params.no_timestamps)
                        for seg in segs:
                            print(seg.text.strip(), end="")
                            sys.stdout.flush()  # Like C++ fflush(stdout)
                        
                        # Print newline periodically (like C++ version)
                        if n_iter % 3 == 0:  # Every 3 iterations
                            print()
                    else:
                        # VAD mode - print with timestamps
                        for seg in segs:
                            start_time = self.format_time(seg.t0)
                            end_time = self.format_time(seg.t1)
                            print(f"[{start_time} --> {end_time}] {seg.text.strip()}")
                            sys.stdout.flush()
                    
                    # Update prompt tokens for next iteration (maintain context)
                    if not no_context and segs:
                        prompt_tokens = []
                        for seg in segs:
                            # Get tokens for this segment (if available)
                            # Note: pywhispercpp may not expose tokens directly
                            # This is a simplified approach
                            pass
                    
                    n_iter += 1
                    
                    # Print statistics periodically
                    if show_stats and n_iter % 10 == 0:
                        self.print_stats()
                    
                except Exception as e:
                    print(f"\n[ERROR] Transcription failed: {e}")
                    continue
                
        except KeyboardInterrupt:
            print("\n\nStopping transcription...")
        
        finally:
            self.audio_stream.stop()
            
            # Print final statistics
            if show_stats:
                self.print_stats()
            
            # Print model timings
            print("\n" + "="*60)
            print("MODEL TIMINGS")
            print("="*60)
            self.model.print_timings()
            
            print("\n" + "="*60)
            print("TRANSCRIPTION COMPLETE")
            print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Real-time streaming transcription with pywhispercpp')
    parser.add_argument('-m', '--model', default='medium.en', help='model name or path (default: medium.en)')
    parser.add_argument('-t', '--threads', type=int, default=4, help='number of compute threads (default: 4)')
    parser.add_argument('-l', '--language', default='en', help='language code (default: en)')
    parser.add_argument('-tr', '--translate', action='store_true', help='translate to English')
    parser.add_argument('--no-context', action='store_true', default=True, help='disable context between chunks')
    parser.add_argument('--step', type=int, default=3000, help='audio step size in milliseconds (default: 3000)')
    parser.add_argument('--length', type=int, default=10000, help='audio length in milliseconds (default: 10000)')
    parser.add_argument('--keep', type=int, default=200, help='audio to keep from previous step in ms (default: 200)')
    parser.add_argument('--vad', action='store_true', default=False, help='use voice activity detection (default: disabled)')
    parser.add_argument('--vad-threshold', type=float, default=0.6, help='VAD threshold (default: 0.6)')
    parser.add_argument('--device', type=int, default=None, help='audio device ID')
    parser.add_argument('--stats', action='store_true', help='show detailed statistics')
    
    args = parser.parse_args()
    
    print("Real-time Streaming Transcription with pywhispercpp")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Threads: {args.threads}")
    print(f"Language: {args.language}")
    print(f"Translate: {args.translate}")
    print(f"VAD: {'Enabled' if args.vad else 'Disabled'}")
    print("="*60)
    
    # Create transcriber
    transcriber = StreamingTranscriber(
        model_name=args.model,
        n_threads=args.threads
    )
    
    # Run streaming transcription
    transcriber.run_streaming(
        step_ms=args.step,
        length_ms=args.length,
        keep_ms=args.keep,
        use_vad=args.vad,
        vad_threshold=args.vad_threshold,
        language=args.language,
        translate=args.translate,
        no_context=args.no_context,
        show_stats=args.stats
    )


if __name__ == '__main__':
    main() 