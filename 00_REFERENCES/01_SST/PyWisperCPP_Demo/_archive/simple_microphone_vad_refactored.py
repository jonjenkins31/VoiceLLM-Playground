#!/usr/bin/env python3
"""
Simple Microphone VAD - Refactored Version
==========================================

A clean, optimized real-time speech recognition system using pywhispercpp and webrtcvad.
This refactored version features improved code organization, better error handling,
enhanced performance, and modern Python practices.

Key Features:
- Real-time speech detection using webrtcvad
- Efficient audio buffering and processing
- Clean, modular code structure
- Comprehensive error handling
- Performance optimizations
- Cross-platform compatibility

Usage:
    python simple_microphone_vad_refactored.py
    python simple_microphone_vad_refactored.py --model medium.en --silence-threshold 12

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
import time
from typing import Callable, Optional, Union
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
DEFAULT_VAD_AGGRESSIVENESS = 1

# Audio configuration
AUDIO_CHANNELS = 1
AUDIO_DTYPE = 'float32'
AUDIO_PADDING_SAMPLES = int(WHISPER_SAMPLE_RATE) + 10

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


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def setup_logging(verbose: bool = False) -> None:
    """Configure logging with appropriate level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('microphone_vad.log')
        ]
    )
    
    # Suppress verbose pywhispercpp logs unless in debug mode
    if not verbose:
        logging.getLogger("pywhispercpp").setLevel(logging.WARNING)
        logging.getLogger("pywhispercpp.model").setLevel(logging.WARNING)


def normalize_audio(audio_data: np.ndarray) -> bytes:
    """
    Normalize audio data for webrtcvad.
    
    Args:
        audio_data: Input audio array in float32 format
        
    Returns:
        Normalized audio as bytes for VAD processing
    """
    # Normalize from [-1, +1] to [0, 1] range
    normalized = (audio_data + 1) / 2
    # Convert to int16 PCM format
    pcm_data = (normalized * 32767).astype(np.int16)
    return pcm_data.tobytes()


def pad_audio(audio_data: np.ndarray, padding_samples: int) -> np.ndarray:
    """
    Pad audio data with silence to ensure minimum length.
    
    Args:
        audio_data: Input audio array
        padding_samples: Number of silence samples to add
        
    Returns:
        Padded audio array
    """
    if len(audio_data) == 0:
        return np.zeros(padding_samples, dtype=np.float32)
    
    silence = np.zeros(padding_samples, dtype=np.float32)
    return np.concatenate([audio_data, silence])


# =============================================================================
# MAIN ASSISTANT CLASS
# =============================================================================
class MicrophoneAssistant:
    """
    Optimized microphone assistant with VAD-based speech recognition.
    
    This class provides real-time speech detection and transcription using
    webrtcvad for voice activity detection and pywhispercpp for transcription.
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
        Initialize the microphone assistant.
        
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
            self.logger.warning(f"Audio callback status: {status}")
        
        if frames != self.block_size:
            self.logger.error(f"Frame mismatch: expected {self.block_size}, got {frames}")
            return
        
        try:
            # Normalize audio for VAD
            normalized_audio = normalize_audio(indata.flatten())
            
            # Detect speech
            is_speech = self.vad.is_speech(normalized_audio, self.audio_config.sample_rate)
            
            if is_speech:
                # Speech detected - add to queue and reset silence counter
                self.audio_queue.put(indata.copy())
                self.silence_counter = 0
                if self.verbose:
                    self.logger.debug("Speech detected")
            else:
                # Silence detected - increment counter and check for transcription
                self.silence_counter += 1
                if self.audio_queue.qsize() >= 333 \
                        or (self.silence_counter >= self.vad_config.silence_threshold and 
                    self.audio_queue.qsize() >= self.vad_config.queue_threshold):
                    self._process_speech()
                    self.silence_counter = 0
                    
        except Exception as e:
            self.logger.error(f"Error in audio callback: {e}")
    
    def _process_speech(self) -> None:
        """Process accumulated speech data for transcription."""
        if self.audio_queue.empty():
            return
        
        self.logger.info("Processing speech for transcription...")
        
        try:
            # Collect all audio data from queue
            audio_chunks = []
            while not self.audio_queue.empty():
                chunk = self.audio_queue.get()
                audio_chunks.append(chunk.flatten())
            
            if not audio_chunks:
                return
            
            # Concatenate all chunks
            audio_data = np.concatenate(audio_chunks)
            
            # Pad audio to ensure minimum length
            padded_audio = pad_audio(audio_data, self.audio_config.padding_samples)
            
            # Transcribe
            self.model.transcribe(
                padded_audio,
                new_segment_callback=self._transcription_callback
            )
            
        except Exception as e:
            self.logger.error(f"Error processing speech: {e}")
    
    def _transcription_callback(self, segment) -> None:
        """
        Callback for new transcription segments.
        
        Args:
            segment: Transcription segment from pywhispercpp
        """
        if segment.text.strip():
            self.callback(segment.text.strip())
    
    def _default_callback(self, text: str) -> None:
        """Default callback that prints transcription text."""
        print(text)
    
    @contextmanager
    def _audio_stream(self):
        """Context manager for audio stream setup and cleanup."""
        stream = None
        try:
            stream = sd.InputStream(
                device=self.input_device,
                channels=self.audio_config.channels,
                samplerate=self.audio_config.sample_rate,
                blocksize=self.block_size,
                dtype=self.audio_config.dtype,
                callback=self._audio_callback
            )
            stream.start()
            yield stream
        finally:
            if stream:
                stream.stop()
                stream.close()
    
    def start(self) -> None:
        """Start the microphone assistant."""
        self.logger.info("Starting microphone assistant...")
        self.is_running = True
        
        try:
            with self._audio_stream():
                self.logger.info("Assistant is listening... (Ctrl+C to stop)")
                while self.is_running:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            self.logger.info("Received interrupt signal")
        except Exception as e:
            self.logger.error(f"Error in main loop: {e}")
        finally:
            self.stop()
    
    def stop(self) -> None:
        """Stop the microphone assistant."""
        self.logger.info("Stopping microphone assistant...")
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
        description="Real-time speech recognition with VAD",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python simple_microphone_vad_refactored.py
  python simple_microphone_vad_refactored.py --model medium.en --silence-threshold 12
  python simple_microphone_vad_refactored.py --list-devices
  python simple_microphone_vad_refactored.py --input-device 1 --verbose
        """
    )
    
    # Model options
    parser.add_argument(
        '--model', '-m',
        default=DEFAULT_MODEL,
        help=f"Whisper model name or path (default: {DEFAULT_MODEL})"
    )
    
    # Audio device options
    parser.add_argument(
        '--input-device', '-d',
        type=int,
        default=None,
        help="Input device ID (use --list-devices to see available devices)"
    )
    parser.add_argument(
        '--list-devices',
        action='store_true',
        help="List available audio devices and exit"
    )
    
    # VAD options
    parser.add_argument(
        '--silence-threshold', '-st',
        type=int,
        default=DEFAULT_SILENCE_THRESHOLD,
        help=f"Silence frames before transcription (default: {DEFAULT_SILENCE_THRESHOLD})"
    )
    parser.add_argument(
        '--queue-threshold', '-qt',
        type=int,
        default=DEFAULT_QUEUE_THRESHOLD,
        help=f"Minimum audio chunks before transcription (default: {DEFAULT_QUEUE_THRESHOLD})"
    )
    parser.add_argument(
        '--block-duration', '-bd',
        type=int,
        default=DEFAULT_BLOCK_DURATION_MS,
        help=f"Audio block duration in ms (default: {DEFAULT_BLOCK_DURATION_MS})"
    )
    parser.add_argument(
        '--vad-aggressiveness', '-va',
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
        
        # Show version
        version = importlib.metadata.version('pywhispercpp')
        logger.info(f"PyWhisperCpp Microphone VAD v{version}")
        
        # List devices if requested
        if args.list_devices:
            MicrophoneAssistant.list_devices()
            return 0
        
        # Create configurations
        audio_config = AudioConfig(
            block_duration_ms=args.block_duration
        )
        
        vad_config = VADConfig(
            aggressiveness=args.vad_aggressiveness,
            silence_threshold=args.silence_threshold,
            queue_threshold=args.queue_threshold
        )
        
        # Create and start assistant
        assistant = MicrophoneAssistant(
            model=args.model,
            input_device=args.input_device,
            audio_config=audio_config,
            vad_config=vad_config,
            verbose=args.verbose
        )
        
        assistant.start()
        return 0
        
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 0
    except Exception as e:
        logging.error(f"Fatal error: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main()) 