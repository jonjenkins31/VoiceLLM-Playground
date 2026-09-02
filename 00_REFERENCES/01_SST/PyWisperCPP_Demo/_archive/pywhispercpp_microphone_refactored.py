#!/usr/bin/env python3
"""
PyWhisperCpp Microphone - Refactored Version
============================================

A modern, optimized real-time speech recognition system using pywhispercpp and webrtcvad.
This refactored version features improved code organization, comprehensive error handling,
enhanced performance, and modern Python practices.

Key Features:
- Real-time speech detection using webrtcvad
- Asynchronous transcription processing
- Smart buffer management with timeout protection
- Clean, modular code structure
- Comprehensive error handling and logging
- Performance optimizations
- Cross-platform compatibility

Usage:
    python pywhispercpp_microphone_refactored.py
    python pywhispercpp_microphone_refactored.py --model medium.en --silence-threshold 8

Dependencies:
- pywhispercpp (for transcription)
- sounddevice (for audio capture)
- webrtcvad (for VAD)
- numpy (for audio processing)
"""

# =============================================================================
# IMPORTS
# =============================================================================
import argparse
import importlib.metadata
import logging
import queue
import sys
import threading
import time
from typing import Callable, Optional, Generator
from dataclasses import dataclass
from contextlib import contextmanager

import numpy as np
import sounddevice as sd
import webrtcvad
from pywhispercpp.constants import WHISPER_SAMPLE_RATE
from pywhispercpp.model import Model

# =============================================================================
# CONSTANTS
# =============================================================================
DEFAULT_MODEL = 'medium.en'
DEFAULT_SILENCE_THRESHOLD = 8
DEFAULT_QUEUE_THRESHOLD = 16
DEFAULT_BLOCK_DURATION_MS = 30
DEFAULT_MAX_BUFFER_MS = 3000
DEFAULT_VAD_AGGRESSIVENESS = 2

# Audio configuration
AUDIO_CHANNELS = 1
AUDIO_DTYPE = 'float32'
AUDIO_PADDING_SAMPLES = WHISPER_SAMPLE_RATE  # Increased to 1 second minimum
MIN_AUDIO_LENGTH_MS = 1000  # Minimum 1 second for Whisper

# =============================================================================
# CONFIGURATION
# =============================================================================
@dataclass
class AudioConfig:
    """Configuration for audio processing."""
    sample_rate: int = WHISPER_SAMPLE_RATE
    channels: int = AUDIO_CHANNELS
    dtype: str = AUDIO_DTYPE
    block_duration_ms: int = DEFAULT_BLOCK_DURATION_MS
    padding_samples: int = AUDIO_PADDING_SAMPLES
    min_audio_length_ms: int = MIN_AUDIO_LENGTH_MS
    
    @property
    def block_size(self) -> int:
        """Calculate block size in samples."""
        return int(self.sample_rate * self.block_duration_ms / 1000)


@dataclass
class VADConfig:
    """Configuration for Voice Activity Detection."""
    aggressiveness: int = DEFAULT_VAD_AGGRESSIVENESS
    silence_threshold: int = DEFAULT_SILENCE_THRESHOLD
    queue_threshold: int = DEFAULT_QUEUE_THRESHOLD
    max_buffer_ms: int = DEFAULT_MAX_BUFFER_MS
    
    @property
    def max_buffer_blocks(self) -> int:
        """Calculate maximum buffer size in blocks."""
        return self.max_buffer_ms // DEFAULT_BLOCK_DURATION_MS


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def setup_logging(verbose: bool = False) -> None:
    """Configure logging with appropriate level."""
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('pywhispercpp_microphone.log')
        ]
    )
    
    # Suppress verbose pywhispercpp logs unless in debug mode
    if not verbose:
        logging.getLogger("pywhispercpp").setLevel(logging.ERROR)
        logging.getLogger("pywhispercpp.model").setLevel(logging.ERROR)


def convert_audio_for_vad(audio_data: np.ndarray) -> bytes:
    """
    Convert audio data to format suitable for webrtcvad.
    
    Args:
        audio_data: Input audio array in float32 format [-1, 1]
        
    Returns:
        Audio data as int16 PCM bytes for VAD processing
    """
    # Convert float32 [-1, 1] → int16 PCM for webrtcvad
    pcm_audio = (audio_data * 32768).astype(np.int16)
    return pcm_audio.tobytes()


def pad_audio_data(audio_data: np.ndarray, padding_samples: int) -> np.ndarray:
    """
    Pad audio data with silence to ensure minimum length for Whisper.
    
    Args:
        audio_data: Input audio array
        padding_samples: Number of silence samples to add
        
    Returns:
        Padded audio array with minimum 1000ms length
    """
    if len(audio_data) == 0:
        return np.zeros((padding_samples, 1), dtype=np.float32)
    
    # Calculate current length in milliseconds
    current_length_ms = len(audio_data) * 1000 / WHISPER_SAMPLE_RATE
    
    # If already long enough, just add minimal padding
    if current_length_ms >= MIN_AUDIO_LENGTH_MS:
        silence = np.zeros((padding_samples // 4, 1), dtype=np.float32)  # Reduced padding
        return np.concatenate([audio_data, silence], axis=0)
    
    # Calculate how much silence to add to reach minimum length
    samples_needed = int(MIN_AUDIO_LENGTH_MS * WHISPER_SAMPLE_RATE / 1000) - len(audio_data)
    silence = np.zeros((samples_needed, 1), dtype=np.float32)
    
    return np.concatenate([audio_data, silence], axis=0)


# =============================================================================
# MAIN TRANSCRIBER CLASS
# =============================================================================
class LiveMicWhisper:
    """
    Optimized live microphone transcriber with VAD-based speech recognition.
    
    This class provides real-time speech detection and transcription using
    webrtcvad for voice activity detection and pywhispercpp for transcription.
    Features asynchronous processing and smart buffer management.
    """
    
    def __init__(self,
                 model: str = DEFAULT_MODEL,
                 input_device: Optional[int] = None,
                 audio_config: Optional[AudioConfig] = None,
                 vad_config: Optional[VADConfig] = None,
                 callback: Optional[Callable[[str], None]] = None,
                 verbose: bool = False,
                 **model_params):
        """
        Initialize the live microphone transcriber.
        
        Args:
            model: Whisper model name or path
            input_device: Audio input device ID
            audio_config: Audio processing configuration
            vad_config: VAD configuration
            callback: Callback function for transcriptions
            verbose: Enable verbose logging
            **model_params: Additional model parameters
        """
        # Configuration
        self.audio_config = audio_config or AudioConfig()
        self.vad_config = vad_config or VADConfig()
        self.input_device = input_device
        self.verbose = verbose
        
        # Audio processing
        self.block_size = self.audio_config.block_size
        self.audio_queue = queue.Queue()
        
        # VAD setup
        self.vad = webrtcvad.Vad(self.vad_config.aggressiveness)
        self.silence_counter = 0
        self.block_counter = 0
        
        # Model setup
        self.model = Model(
            model,
            print_realtime=False,
            print_progress=False,
            print_timestamps=False,
            single_segment=True,
            no_context=True,
            **model_params
        )
        
        # Callback
        self.callback = callback or self._default_callback
        
        # State
        self.is_running = False
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """Setup logging for this instance."""
        self.logger = logging.getLogger(__name__)
        if self.verbose:
            self.logger.setLevel(logging.DEBUG)
    
    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """
        Audio callback for processing incoming audio blocks.
        
        Args:
            indata: Input audio data
            frames: Number of frames
            time_info: Time information
            status: Status information
        """
        if status:
            self.logger.warning(f"Audio status: {status}")
        
        if frames != self.block_size:
            self.logger.error(f"Frame mismatch: expected {self.block_size}, got {frames}")
            return
        
        try:
            # Convert audio for VAD processing
            pcm_audio = convert_audio_for_vad(indata[:, 0])
            
            # Detect speech using VAD
            is_speech = self.vad.is_speech(pcm_audio, self.audio_config.sample_rate)
            
            if is_speech:
                # Speech detected - add to queue and reset counters
                self.audio_queue.put(indata.copy())
                self.silence_counter = 0
                self.block_counter += 1
                if self.verbose:
                    self.logger.debug("Speech detected")
            else:
                # Silence detected - increment counters
                self.silence_counter += 1
                self.block_counter += 1
            
            # Check if transcription should be triggered
            should_transcribe = (
                (self.silence_counter >= self.vad_config.silence_threshold and 
                 self.audio_queue.qsize() >= self.vad_config.queue_threshold) or
                (self.block_counter >= self.vad_config.max_buffer_blocks and 
                 self.audio_queue.qsize() > 0)
            )
            
            if should_transcribe:
                # Start asynchronous transcription
                threading.Thread(target=self._run_transcription, daemon=True).start()
                self.silence_counter = 0
                self.block_counter = 0
                
        except webrtcvad.VadError as e:
            self.logger.error(f"VAD error: {e}")
        except Exception as e:
            self.logger.error(f"Error in audio callback: {e}")
    
    def _run_transcription(self) -> None:
        """Run transcription on accumulated audio data."""
        try:
            # Collect all audio data from queue
            audio_chunks = list(self._drain_queue())
            
            if not audio_chunks:
                return
            
            # Concatenate all chunks
            audio_data = np.concatenate(audio_chunks, axis=0).astype(np.float32)
            
            # Check audio length before processing
            audio_length_ms = len(audio_data) * 1000 / self.audio_config.sample_rate
            
            if audio_length_ms < MIN_AUDIO_LENGTH_MS:
                self.logger.warning(f"Audio too short ({audio_length_ms:.0f}ms < {MIN_AUDIO_LENGTH_MS}ms), skipping transcription")
                return
            
            # Pad audio to ensure minimum length
            padded_audio = pad_audio_data(audio_data, self.audio_config.padding_samples)
            
            # Verify final length
            final_length_ms = len(padded_audio) * 1000 / self.audio_config.sample_rate
            self.logger.debug(f"Transcribing {final_length_ms:.0f}ms of audio")
            
            # Run transcription
            self.model.transcribe(
                padded_audio,
                new_segment_callback=self.callback
            )
            
        except Exception as e:
            self.logger.error(f"Error in transcription: {e}")
    
    def _drain_queue(self) -> Generator[np.ndarray, None, None]:
        """
        Drain the audio queue and yield chunks.
        
        Yields:
            Audio chunks from the queue
        """
        while not self.audio_queue.empty():
            yield self.audio_queue.get()
    
    def _default_callback(self, segment) -> None:
        """
        Default callback for transcription segments.
        
        Args:
            segment: Transcription segment from pywhispercpp
        """
        if segment.text.strip():
            print( segment.text.strip())
    
    @contextmanager
    def _audio_stream(self):
        """Context manager for audio stream setup and cleanup."""
        stream = None
        try:
            stream = sd.InputStream(
                samplerate=self.audio_config.sample_rate,
                blocksize=self.block_size,
                dtype=self.audio_config.dtype,
                channels=self.audio_config.channels,
                device=self.input_device,
                callback=self._audio_callback
            )
            stream.start()
            yield stream
        finally:
            if stream:
                stream.stop()
                stream.close()
    
    def start(self) -> None:
        """Start the live microphone transcriber."""
        self.logger.info("Starting live microphone transcriber...")
        self.is_running = True
        
        try:
            with self._audio_stream():
                print("🎙️ Listening... Speak clearly. Ctrl+C to stop.")
                while self.is_running:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            print("👋 Exiting...")
        except Exception as e:
            self.logger.error(f"Error in main loop: {e}")
        finally:
            self.stop()
    
    def stop(self) -> None:
        """Stop the live microphone transcriber."""
        self.logger.info("Stopping live microphone transcriber...")
        self.is_running = False
    
    @staticmethod
    def list_devices() -> None:
        """List available audio devices."""
        devices = sd.query_devices()
        print("\nAvailable Audio Devices:")
        print("=" * 50)
        for i, device in enumerate(devices):
            print(f"{i}: {device['name']} (inputs: {device['max_inputs']}, outputs: {device['max_outputs']})")
        print()


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================
def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Live microphone transcription with Whisper.cpp + VAD",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pywhispercpp_microphone_refactored.py
  python pywhispercpp_microphone_refactored.py --model medium.en --silence-threshold 8
  python pywhispercpp_microphone_refactored.py --list-devices
  python pywhispercpp_microphone_refactored.py --input-device 1 --verbose
  python pywhispercpp_microphone_refactored.py --max-buffer-ms 5000 --vad-aggressiveness 3
        """
    )
    
    # Model options
    parser.add_argument(
        '-m', '--model',
        default=DEFAULT_MODEL,
        help=f"Model name or path (default: {DEFAULT_MODEL})"
    )
    
    # Audio device options
    parser.add_argument(
        '-ind', '--input-device',
        type=int,
        default=None,
        help="Microphone device ID (use --list-devices to see available devices)"
    )
    parser.add_argument(
        '--list-devices',
        action='store_true',
        help="List available audio devices and exit"
    )
    
    # Audio processing options
    parser.add_argument(
        '-bd', '--block-duration',
        type=int,
        default=DEFAULT_BLOCK_DURATION_MS,
        help=f"Block size in ms (10, 20, or 30 ms allowed for VAD) (default: {DEFAULT_BLOCK_DURATION_MS})"
    )
    
    # VAD options
    parser.add_argument(
        '-st', '--silence-threshold',
        type=int,
        default=DEFAULT_SILENCE_THRESHOLD,
        help=f"Silence frames before triggering transcription (default: {DEFAULT_SILENCE_THRESHOLD})"
    )
    parser.add_argument(
        '-qt', '--q-threshold',
        type=int,
        default=DEFAULT_QUEUE_THRESHOLD,
        help=f"Minimum buffered chunks before transcription (default: {DEFAULT_QUEUE_THRESHOLD})"
    )
    parser.add_argument(
        '-mt', '--max-buffer-ms',
        type=int,
        default=DEFAULT_MAX_BUFFER_MS,
        help=f"Force transcription if buffer exceeds this many ms (default: {DEFAULT_MAX_BUFFER_MS})"
    )
    parser.add_argument(
        '--vad-aggressiveness',
        type=int,
        choices=[0, 1, 2, 3],
        default=DEFAULT_VAD_AGGRESSIVENESS,
        help=f"VAD aggressiveness level 0-3 (default: {DEFAULT_VAD_AGGRESSIVENESS})"
    )
    
    # Other options
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help="Enable verbose logging"
    )
    
    return parser.parse_args()


# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main() -> int:
    """Main entry point."""
    try:
        # Parse arguments
        args = parse_arguments()
        
        # Setup logging
        setup_logging(args.verbose)
        logger = logging.getLogger(__name__)
        
        # Show version and header
        version = importlib.metadata.version('pywhispercpp')
        print(f"""
========================================================
PyWhisperCpp 🎙️ Microphone Live Transcription (VAD-based)
Version: {version}
========================================================
        """)
        
        # List devices if requested
        if args.list_devices:
            LiveMicWhisper.list_devices()
            return 0
        
        # Create configurations
        audio_config = AudioConfig(
            block_duration_ms=args.block_duration
        )
        
        vad_config = VADConfig(
            aggressiveness=args.vad_aggressiveness,
            silence_threshold=args.silence_threshold,
            queue_threshold=args.q_threshold,
            max_buffer_ms=args.max_buffer_ms
        )
        
        # Create and start transcriber
        transcriber = LiveMicWhisper(
            model=args.model,
            input_device=args.input_device,
            audio_config=audio_config,
            vad_config=vad_config,
            verbose=args.verbose
        )
        
        transcriber.start()
        return 0
        
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 0
    except Exception as e:
        logging.error(f"Fatal error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main()) 