#!/usr/bin/env python3
"""
Stream SR Plus - Advanced real-time speech recognition using pywhispercpp with speech_recognition library
========================================================================================================

An enhanced streaming transcription script that uses the speech_recognition library for audio capture
and Voice Activity Detection (VAD), combined with pywhispercpp for high-performance transcription.
Includes advanced features like statistics, multi-language support, and comprehensive error handling.

Key Features:
- Uses speech_recognition library for audio capture and VAD
- Leverages pywhispercpp for fast, accurate transcription
- Class-based architecture for better organization
- Advanced statistics and performance analytics
- Multi-language support and translation capabilities
- Comprehensive error handling and debugging
- Device management and selection
- Memory-efficient audio processing with smart limits
- Single word detection (800 bytes minimum)

Audio Processing:
- speech_recognition handles microphone input and VAD
- Smart minimum audio length detection (800 bytes = 0.05s)
- Short phrase timeout for single word detection
- Optimized timeouts (1s record, 2s phrase)
- Queue-based audio buffering with memory limits
- Temporary WAV files for pywhispercpp transcription

Advanced Features:
- Real-time statistics and performance metrics
- Debug mode for troubleshooting
- Device listing and selection
- Language detection and translation
- Context control for transcription
- Memory management with deque limits

Usage:
    python stream_pywhispercpp_sr_plus.py
    python stream_pywhispercpp_sr_plus.py --stats --debug
    python stream_pywhispercpp_sr_plus.py --language es --translate
    python stream_pywhispercpp_sr_plus.py --list-devices

Dependencies:
- speech_recognition (for audio capture and VAD)
- pywhispercpp (for transcription)
- numpy, wave, tempfile, collections

This is the ADVANCED version - for simple usage see stream_pywhispercpp_sr.py
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import sys
import time
import os
import tempfile
import wave
import numpy as np
import speech_recognition as sr
from datetime import datetime, timedelta
from queue import Queue
from collections import deque
from pywhispercpp.model import Model
from pywhispercpp.constants import WHISPER_SAMPLE_RATE


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def save_temp_wav(audio_data, sample_rate=WHISPER_SAMPLE_RATE):
    """Save audio data to a temporary WAV file."""
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    with wave.open(temp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)
        wf.writeframes(audio_data)
    return temp.name


# =============================================================================
# MAIN TRANSCRIBER CLASS
# =============================================================================
class ImprovedStreamingTranscriber:
    """Improved real-time streaming transcription combining best practices."""
    
    def __init__(self, model_name="medium.en", n_threads=4):
        """Initialize the transcriber with model and thread settings."""
        self.model_name = model_name
        self.n_threads = n_threads
        self.model = None
        self.recorder = None
        self.source = None
        self.data_queue = Queue()
        self.transcription = ['']
        self.phrase_time = None
        self.phrase_bytes = bytes()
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
            print(f"🔧 Loading Whisper.cpp model: {self.model_name}")
            self.model = Model(self.model_name, n_threads=self.n_threads)
            print("✓ Model loaded successfully")
            return True
        except Exception as e:
            print(f"✗ [ERROR] Failed to load model: {e}")
            return False
    
    def initialize_audio(self, energy_threshold=1000, record_timeout=2, phrase_timeout=3, device_name=None):
        """Initialize audio recording using speech_recognition."""
        try:
            # =============================================================
            # SPEECH RECOGNITION SETUP
            # =============================================================
            self.recorder = sr.Recognizer()
            self.recorder.energy_threshold = energy_threshold
            self.recorder.dynamic_energy_threshold = False
            
            # =============================================================
            # MICROPHONE SETUP
            # =============================================================
            if device_name and device_name != 'list':
                # Find specific device
                for index, name in enumerate(sr.Microphone.list_microphone_names()):
                    if device_name in name:
                        self.source = sr.Microphone(sample_rate=WHISPER_SAMPLE_RATE, device_index=index)
                        break
                else:
                    print(f"⚠️ Device '{device_name}' not found, using default")
                    self.source = sr.Microphone(sample_rate=WHISPER_SAMPLE_RATE)
            else:
                self.source = sr.Microphone(sample_rate=WHISPER_SAMPLE_RATE)
            
            # =============================================================
            # AUDIO STREAM SETUP
            # =============================================================
            # Adjust for ambient noise
            with self.source:
                self.recorder.adjust_for_ambient_noise(self.source)
            
            # Set up background listening
            def record_callback(_, audio: sr.AudioData) -> None:
                """Callback function for speech_recognition background listening."""
                data = audio.get_raw_data()
                self.data_queue.put(data)
            
            self.recorder.listen_in_background(
                self.source, 
                record_callback, 
                phrase_time_limit=record_timeout
            )
            
            print("✓ Audio stream initialized")
            return True
            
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
    
    def run_streaming(self, energy_threshold=1000, record_timeout=2, phrase_timeout=3, 
                     language="en", translate=False, no_context=True, show_stats=False,
                     device_name=None, debug=False):
        """Run improved streaming transcription."""
        
        # =========================================================================
        # INITIALIZATION
        # =========================================================================
        if not self.initialize_model() or not self.initialize_audio(energy_threshold, record_timeout, phrase_timeout, device_name):
            return False
        
        self.stats['start_time'] = time.time()
        
        # =========================================================================
        # CONFIGURATION DISPLAY
        # =========================================================================
        print(f"\nStreaming Configuration:")
        print(f"  Energy Threshold: {energy_threshold}")
        print(f"  Record Timeout: {record_timeout}s")
        print(f"  Phrase Timeout: {phrase_timeout}s")
        print(f"  Language: {language}")
        print(f"  Translate: {translate}")
        print(f"  Device: {device_name or 'Default'}")
        print("="*60)
        
        print("\n🎙️ Ready. Start speaking... (Ctrl+C to stop)\n")
        
        # =========================================================================
        # MAIN TRANSCRIPTION LOOP
        # =========================================================================
        try:
            while True:
                now = datetime.utcnow()
                
                if not self.data_queue.empty():
                    # =============================================================
                    # PHRASE COMPLETION DETECTION
                    # =============================================================
                    phrase_complete = False
                    
                    # Check if phrase is complete (silence timeout)
                    if self.phrase_time and now - self.phrase_time > timedelta(seconds=phrase_timeout):
                        self.phrase_bytes = bytes()
                        phrase_complete = True
                    
                    self.phrase_time = now
                    
                    # Also check for short phrases (single words) that might be missed
                    if len(self.phrase_bytes) > 0 and not phrase_complete:
                        # If we have some audio but no new data for a while, process it
                        time_since_last_audio = now - self.phrase_time
                        if time_since_last_audio > timedelta(seconds=1.0):  # 1 second timeout for short phrases
                            phrase_complete = True
                            if show_stats and debug:
                                print(f"\n[DEBUG] Short phrase timeout triggered after {time_since_last_audio.total_seconds():.1f}s")
                    
                    # =============================================================
                    # AUDIO PROCESSING
                    # =============================================================
                    # Combine all audio chunks currently in queue
                    audio_data = b''.join(self.data_queue.queue)
                    self.data_queue.queue.clear()
                    
                    self.phrase_bytes += audio_data
                    
                    # Only process if we have enough audio (reduced minimum for single words)
                    if len(self.phrase_bytes) < 800:  # Minimum 0.05s at 16kHz (was 0.1s)
                        if show_stats and debug:
                            print(f"\r[DEBUG] Audio length: {len(self.phrase_bytes)} bytes (need 800)", end='', flush=True)
                        time.sleep(0.05)  # Faster check for short audio
                        continue
                    
                    # =============================================================
                    # TRANSCRIPTION
                    # =============================================================
                    # Save to temp WAV file
                    temp_path = save_temp_wav(self.phrase_bytes)
                    
                    try:
                        # Transcribe with pywhispercpp
                        transcribe_params = {
                            'language': language if language != 'auto' else None,
                            'translate': translate,
                            'no_context': no_context,
                        }
                        
                        # Remove None values
                        transcribe_params = {k: v for k, v in transcribe_params.items() if v is not None}
                        
                        result = self.model.transcribe(temp_path, **transcribe_params)
                        
                        # Extract text
                        if isinstance(result, str):
                            text = result.strip()
                        elif isinstance(result, list):
                            text = " ".join(seg.text.strip() for seg in result if seg.text)
                            # Update statistics
                            self.update_stats(result)
                        else:
                            text = ""
                        
                        # =============================================================
                        # DISPLAY UPDATE
                        # =============================================================
                        # Update transcription display
                        if phrase_complete:
                            self.transcription.append(text)
                        else:
                            self.transcription[-1] = text
                        
                        # Clear screen and display updated transcription
                        os.system('cls' if os.name == 'nt' else 'clear')
                        for line in self.transcription:
                            print(line)
                        print('', end='', flush=True)
                        
                        # Print statistics periodically
                        if show_stats and len(self.stats['segments']) % 5 == 0:
                            self.print_stats()
                        
                    except Exception as e:
                        print(f"\n[ERROR] Transcription failed: {e}")
                    
                    finally:
                        # Clean up temp file
                        try:
                            os.remove(temp_path)
                        except:
                            pass
                
                else:
                    time.sleep(0.1)
                    
        except KeyboardInterrupt:
            print("\n\nStopping transcription...")
        
        finally:
            # =========================================================================
            # FINAL OUTPUT
            # =========================================================================
            # Print final statistics
            if show_stats:
                self.print_stats()
            
            # Print model timings
            print("\n" + "="*60)
            print("MODEL TIMINGS")
            print("="*60)
            self.model.print_timings()
            
            print("\n" + "="*60)
            print("FINAL TRANSCRIPTION")
            print("="*60)
            for line in self.transcription:
                print(line)
            print("\n" + "="*60)
            print("TRANSCRIPTION COMPLETE")
            print("="*60)


# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main():
    # =========================================================================
    # ARGUMENT PARSING
    # =========================================================================
    parser = argparse.ArgumentParser(description='Advanced Real-time Streaming Transcription with pywhispercpp')
    parser.add_argument('-m', '--model', default='medium.en', help='model name or path (default: medium.en)')
    parser.add_argument('-t', '--threads', type=int, default=4, help='number of compute threads (default: 4)')
    parser.add_argument('-l', '--language', default='en', help='language code (default: en)')
    parser.add_argument('-tr', '--translate', action='store_true', help='translate to English')
    parser.add_argument('--no-context', action='store_true', default=True, help='disable context between chunks')
    parser.add_argument('--energy-threshold', type=int, default=1000, help='microphone energy threshold (default: 1000)')
    parser.add_argument('--record-timeout', type=float, default=1, help='recording chunk size in seconds (default: 1)')
    parser.add_argument('--phrase-timeout', type=float, default=2, help='silence gap between phrases in seconds (default: 2)')
    parser.add_argument('--device', type=str, default=None, help='microphone device name')
    parser.add_argument('--list-devices', action='store_true', help='list available microphone devices')
    parser.add_argument('--stats', action='store_true', help='show detailed statistics')
    parser.add_argument('--debug', action='store_true', help='show debug information for short word detection')
    
    args = parser.parse_args()
    
    # =========================================================================
    # DEVICE LISTING
    # =========================================================================
    # List devices if requested
    if args.list_devices:
        print("Available microphone devices:")
        for index, name in enumerate(sr.Microphone.list_microphone_names()):
            print(f"• {name}")
        return
    
    # =========================================================================
    # CONFIGURATION DISPLAY
    # =========================================================================
    print("Advanced Real-time Streaming Transcription with pywhispercpp")
    print("="*60)
    print(f"Model: {args.model}")
    print(f"Threads: {args.threads}")
    print(f"Language: {args.language}")
    print(f"Translate: {args.translate}")
    print(f"Device: {args.device or 'Default'}")
    print("="*60)
    
    # =========================================================================
    # TRANSCRIBER INITIALIZATION AND EXECUTION
    # =========================================================================
    # Create transcriber
    transcriber = ImprovedStreamingTranscriber(
        model_name=args.model,
        n_threads=args.threads
    )
    
    # Run streaming transcription
    transcriber.run_streaming(
        energy_threshold=args.energy_threshold,
        record_timeout=args.record_timeout,
        phrase_timeout=args.phrase_timeout,
        language=args.language,
        translate=args.translate,
        no_context=args.no_context,
        show_stats=args.stats,
        device_name=args.device,
        debug=args.debug
    )


if __name__ == '__main__':
    main() 