#!/usr/bin/env python3
"""
Kotoro Realtime Print - Optimized Version
=========================================

A highly optimized real-time speech recognition system focused on efficiency,
performance, and minimal resource usage. This version prioritizes speed,
memory efficiency, and CPU optimization over specific output formats.

Key Optimizations:
- Minimal memory allocations
- Efficient audio processing
- Optimized VAD implementation
- Reduced function call overhead
- Streamlined data structures
- CPU-friendly algorithms

Performance Features:
- Zero-copy audio processing where possible
- Pre-allocated buffers
- Efficient queue management
- Optimized string operations
- Minimal logging overhead
- Fast audio conversion

Usage:
    python kotoro_realtime_print_optimized.py
    python kotoro_realtime_print_optimized.py --model tiny.en --vad-level 2
"""

# =============================================================================
# IMPORTS - Minimal and optimized
# =============================================================================
import argparse
import importlib.metadata
import logging
import queue
import sys
import time
from typing import Optional, Callable
from dataclasses import dataclass
from contextlib import contextmanager

import numpy as np
import sounddevice as sd
import webrtcvad
from pywhispercpp.constants import WHISPER_SAMPLE_RATE
from pywhispercpp.model import Model

# =============================================================================
# CONSTANTS - Optimized defaults
# =============================================================================
DEFAULT_MODEL = 'medium.en'  # Faster model for speed
DEFAULT_VAD_LEVEL = 2
DEFAULT_SILENCE_FRAMES = 12
DEFAULT_MIN_CHUNKS = 20
DEFAULT_BLOCK_MS = 30
DEFAULT_MIN_AUDIO_MS = 1000

# Pre-calculated constants for speed
SAMPLE_RATE = WHISPER_SAMPLE_RATE
CHANNELS = 1
DTYPE = 'float32'
BLOCK_SIZE = int(SAMPLE_RATE * DEFAULT_BLOCK_MS / 1000)
MIN_AUDIO_SAMPLES = int(DEFAULT_MIN_AUDIO_MS * SAMPLE_RATE / 1000)
PCM_SCALE = 32768.0

# =============================================================================
# CONFIGURATION - Optimized structure
# =============================================================================
@dataclass(frozen=True)
class OptimizedConfig:
    """Immutable configuration for maximum performance."""
    model: str = DEFAULT_MODEL
    vad_level: int = DEFAULT_VAD_LEVEL
    silence_frames: int = DEFAULT_SILENCE_FRAMES
    min_chunks: int = DEFAULT_MIN_CHUNKS
    block_ms: int = DEFAULT_BLOCK_MS
    min_audio_ms: int = DEFAULT_MIN_AUDIO_MS
    device_id: Optional[int] = None
    verbose: bool = False
    
    @property
    def block_size(self) -> int:
        return int(SAMPLE_RATE * self.block_ms / 1000)
    
    @property
    def min_audio_samples(self) -> int:
        return int(self.min_audio_ms * SAMPLE_RATE / 1000)


# =============================================================================
# OPTIMIZED UTILITY FUNCTIONS
# =============================================================================
def setup_minimal_logging(verbose: bool = False) -> None:
    """Minimal logging setup for performance."""
    if verbose:
        logging.basicConfig(level=logging.INFO, format='%(message)s')
    else:
        logging.getLogger().setLevel(logging.ERROR)
        logging.getLogger("pywhispercpp").setLevel(logging.ERROR)


def fast_audio_to_pcm(audio: np.ndarray) -> bytes:
    """
    Optimized audio conversion for VAD.
    Uses pre-calculated constants and minimal operations.
    """
    # Direct conversion without intermediate steps
    return (audio * PCM_SCALE).astype(np.int16).tobytes()


def fast_pad_audio(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """
    Optimized audio padding with minimal allocations.
    """
    current_len = len(audio)
    if current_len >= target_samples:
        return audio
    
    # Pre-allocate exact size needed
    padded = np.empty((target_samples, 1), dtype=np.float32)
    padded[:current_len] = audio
    padded[current_len:] = 0.0
    return padded


# =============================================================================
# OPTIMIZED MAIN CLASS
# =============================================================================
class OptimizedKotoroAssistant:
    """
    Highly optimized real-time speech recognition assistant.
    Focuses on performance, efficiency, and minimal resource usage.
    """
    
    def __init__(self, config: OptimizedConfig):
        """
        Initialize with optimized configuration.
        
        Args:
            config: Optimized configuration object
        """
        self.config = config
        
        # Pre-allocated structures for performance
        self.audio_queue = queue.Queue(maxsize=100)  # Prevent memory growth
        self.silence_counter = 0
        self.block_counter = 0
        self.is_running = False
        
        # Optimized VAD setup
        self.vad = webrtcvad.Vad(config.vad_level)
        
        # Fast model initialization
        self.model = Model(
            config.model,
            print_realtime=False,
            print_progress=False,
            print_timestamps=False,
            single_segment=True,
            no_context=True
        )
        
        # Pre-allocated buffers
        self._temp_buffer = np.empty((BLOCK_SIZE, 1), dtype=np.float32)
        self._audio_buffer = []
        self._buffer_size = 0
        
        # Performance counters
        self._processed_blocks = 0
        self._transcriptions = 0
    
    def _optimized_audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """
        Highly optimized audio callback with minimal overhead.
        """
        if status:
            return  # Ignore warnings for speed
        
        if frames != self.config.block_size:
            return
        
        # Fast audio processing
        audio_chunk = indata[:, 0]  # Direct slice, no copy
        
        # Optimized VAD detection
        try:
            pcm_data = fast_audio_to_pcm(audio_chunk)
            is_speech = self.vad.is_speech(pcm_data, SAMPLE_RATE)
        except:
            is_speech = False
        
        if is_speech:
            # Fast buffer management
            self.audio_queue.put(indata.copy())
            self.silence_counter = 0
            self.block_counter += 1
            self._processed_blocks += 1
        else:
            self.silence_counter += 1
            self.block_counter += 1
        
        # Optimized transcription trigger
        should_transcribe = (
            (self.silence_counter >= self.config.silence_frames and 
             self.audio_queue.qsize() >= self.config.min_chunks) or
            (self.block_counter >= 100 and self.audio_queue.qsize() > 0)  # Timeout
        )
        
        if should_transcribe:
            self._fast_transcribe()
            self.silence_counter = 0
            self.block_counter = 0
    
    def _fast_transcribe(self) -> None:
        """
        Optimized transcription with minimal allocations.
        """
        if self.audio_queue.empty():
            return
        
        # Fast audio collection
        audio_chunks = []
        total_samples = 0
        
        while not self.audio_queue.empty():
            chunk = self.audio_queue.get()
            audio_chunks.append(chunk.flatten())
            total_samples += len(chunk)
        
        if total_samples < self.config.min_audio_samples:
            return  # Skip too short audio
        
        # Optimized concatenation
        if len(audio_chunks) == 1:
            audio_data = audio_chunks[0]
        else:
            audio_data = np.concatenate(audio_chunks, axis=0)
        
        # Fast padding
        padded_audio = fast_pad_audio(audio_data, self.config.min_audio_samples)
        
        # Optimized transcription
        try:
            self.model.transcribe(
                padded_audio,
                new_segment_callback=self._fast_callback
            )
            self._transcriptions += 1
        except Exception:
            pass  # Silent fail for speed
    
    def _fast_callback(self, segment) -> None:
        """
        Minimal callback for maximum speed.
        """
        if segment.text.strip():
            print(segment.text.strip())
    
    @contextmanager
    def _optimized_stream(self):
        """
        Optimized audio stream with minimal overhead.
        """
        stream = None
        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                blocksize=self.config.block_size,
                dtype=DTYPE,
                channels=CHANNELS,
                device=self.config.device_id,
                callback=self._optimized_audio_callback
            )
            stream.start()
            yield stream
        finally:
            if stream:
                stream.stop()
                stream.close()
    
    def start(self) -> None:
        """
        Start optimized assistant with minimal overhead.
        """
        self.is_running = True
        
        try:
            with self._optimized_stream():
                print("🎙️ Ready")
                while self.is_running:
                    time.sleep(0.05)  # Reduced sleep for responsiveness
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()
    
    def stop(self) -> None:
        """Stop the assistant."""
        self.is_running = False
    
    def get_stats(self) -> dict:
        """Get performance statistics."""
        return {
            'processed_blocks': self._processed_blocks,
            'transcriptions': self._transcriptions,
            'queue_size': self.audio_queue.qsize()
        }
    
    @staticmethod
    def list_devices() -> None:
        """List available devices."""
        devices = sd.query_devices()
        print("\nAvailable Devices:")
        for i, device in enumerate(devices):
            print(f"{i}: {device['name']}")
        print()


# =============================================================================
# OPTIMIZED CLI
# =============================================================================
def parse_optimized_args() -> OptimizedConfig:
    """Parse arguments with optimized defaults."""
    parser = argparse.ArgumentParser(
        description="Optimized real-time speech recognition",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Performance-focused options
    parser.add_argument(
        '--model', '-m',
        default=DEFAULT_MODEL,
        help=f"Model (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        '--vad-level', '-v',
        type=int,
        choices=[0, 1, 2, 3],
        default=DEFAULT_VAD_LEVEL,
        help=f"VAD aggressiveness (default: {DEFAULT_VAD_LEVEL})"
    )
    parser.add_argument(
        '--silence-frames', '-s',
        type=int,
        default=DEFAULT_SILENCE_FRAMES,
        help=f"Silence frames (default: {DEFAULT_SILENCE_FRAMES})"
    )
    parser.add_argument(
        '--min-chunks', '-c',
        type=int,
        default=DEFAULT_MIN_CHUNKS,
        help=f"Min chunks (default: {DEFAULT_MIN_CHUNKS})"
    )
    parser.add_argument(
        '--device', '-d',
        type=int,
        default=None,
        help="Device ID"
    )
    parser.add_argument(
        '--list-devices',
        action='store_true',
        help="List devices"
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    return OptimizedConfig(
        model=args.model,
        vad_level=args.vad_level,
        silence_frames=args.silence_frames,
        min_chunks=args.min_chunks,
        device_id=args.device,
        verbose=args.verbose
    )


# =============================================================================
# OPTIMIZED MAIN
# =============================================================================
def main() -> int:
    """Optimized main function."""
    try:
        config = parse_optimized_args()
        
        if config.verbose:
            setup_minimal_logging(True)
            version = importlib.metadata.version('pywhispercpp')
            print(f"Optimized Kotoro v{version}")
        
        if hasattr(config, 'list_devices') and config.list_devices:
            OptimizedKotoroAssistant.list_devices()
            return 0
        
        assistant = OptimizedKotoroAssistant(config)
        assistant.start()
        
        if config.verbose:
            stats = assistant.get_stats()
            print(f"\nStats: {stats}")
        
        return 0
        
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        if '--verbose' in sys.argv:
            print(f"Error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main()) 