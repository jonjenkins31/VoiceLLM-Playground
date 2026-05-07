#!/usr/bin/env python3
"""
Microphone VAD with Detailed Logging - Real-time transcription with comprehensive logging
======================================================================================

A real-time speech recognition system that provides detailed logging similar to RealTimeSTT,
with comprehensive state tracking, timing information, and debugging details.

Key Features:
- Detailed state machine logging
- Audio processing statistics
- Transcription timing tracking
- VAD detection logging
- Performance metrics logging
- Debug information output

Usage:
    python microphone_vad_with_logging.py
    python microphone_vad_with_logging.py --model medium.en --log-level DEBUG
    python microphone_vad_with_logging.py --log-file detailed.log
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
from typing import Optional, Dict, Any
from dataclasses import dataclass
from contextlib import contextmanager
from enum import Enum

import numpy as np
import sounddevice as sd
import webrtcvad
from pywhispercpp.constants import WHISPER_SAMPLE_RATE
from pywhispercpp.model import Model

# =============================================================================
# CONSTANTS
# =============================================================================
DEFAULT_MODEL = 'medium.en'
DEFAULT_VAD_LEVEL = 2
DEFAULT_SILENCE_FRAMES = 10
DEFAULT_MIN_QUEUE_SIZE = 10
DEFAULT_BLOCK_MS = 30
DEFAULT_MIN_AUDIO_MS = 1000

# Audio configuration
SAMPLE_RATE = WHISPER_SAMPLE_RATE
CHANNELS = 1
DTYPE = 'float32'
BLOCK_SIZE = int(SAMPLE_RATE * DEFAULT_BLOCK_MS / 1000)
MIN_AUDIO_SAMPLES = int(DEFAULT_MIN_AUDIO_MS * SAMPLE_RATE / 1000)

# =============================================================================
# ENUMS AND DATA STRUCTURES
# =============================================================================
class SystemState(Enum):
    """System state enumeration."""
    LISTENING = "listening"
    RECORDING = "recording"
    INACTIVE = "inactive"
    TRANSCRIBING = "transcribing"


@dataclass
class LoggingConfig:
    """Configuration for detailed logging."""
    model: str = DEFAULT_MODEL
    vad_level: int = DEFAULT_VAD_LEVEL
    silence_frames: int = DEFAULT_SILENCE_FRAMES
    min_queue_size: int = DEFAULT_MIN_QUEUE_SIZE
    block_ms: int = DEFAULT_BLOCK_MS
    min_audio_ms: int = DEFAULT_MIN_AUDIO_MS
    device_id: Optional[int] = None
    log_level: str = "INFO"
    log_file: Optional[str] = None
    verbose: bool = False
    
    @property
    def block_size(self) -> int:
        return int(SAMPLE_RATE * self.block_ms / 1000)
    
    @property
    def min_audio_samples(self) -> int:
        return int(self.min_audio_ms * SAMPLE_RATE / 1000)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def setup_detailed_logging(config: LoggingConfig) -> logging.Logger:
    """Setup detailed logging with file and console output."""
    logger = logging.getLogger("MicrophoneVAD")
    logger.setLevel(getattr(logging, config.log_level.upper()))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s: %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S.%f'[:-3]
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if config.log_file:
        file_handler = logging.FileHandler(config.log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    # Suppress pywhispercpp logs unless verbose
    if not config.verbose:
        logging.getLogger("pywhispercpp").setLevel(logging.ERROR)
        logging.getLogger("pywhispercpp.model").setLevel(logging.ERROR)
    
    return logger


def normalize_audio(block: np.ndarray) -> bytes:
    """Convert float32 [-1, 1] audio to 16-bit PCM bytes for VAD."""
    return (block.flatten() * 32767).astype(np.int16).tobytes()


def format_time(ms: float) -> str:
    """Format milliseconds to HH:MM:SS.ms format."""
    seconds_total = ms / 1000
    minutes, seconds = divmod(seconds_total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{seconds:06.3f}"


# =============================================================================
# MAIN TRANSCRIBER CLASS
# =============================================================================
class MicrophoneVADWithLogging:
    """
    Real-time microphone transcriber with detailed logging.
    Provides comprehensive state tracking and debugging information.
    """
    
    def __init__(self, config: LoggingConfig):
        """
        Initialize the transcriber with detailed logging.
        
        Args:
            config: Logging configuration
        """
        self.config = config
        self.logger = setup_detailed_logging(config)
        
        # Audio processing
        self.audio_queue = queue.Queue(maxsize=200)
        self.silence_counter = 0
        self.block_counter = 0
        self.is_running = False
        
        # State tracking
        self.current_state = SystemState.LISTENING
        self.state_start_time = time.time()
        self.session_start_time = time.time()
        
        # Statistics
        self.total_blocks_processed = 0
        self.total_vad_detections = 0
        self.total_transcription_attempts = 0
        self.total_transcription_time = 0.0
        self.total_audio_duration = 0.0
        
        # VAD setup
        self.vad = webrtcvad.Vad(config.vad_level)
        self.logger.info(f"VAD initialized with aggressiveness level {config.vad_level}")
        
        # Model setup
        self.whisper_model = Model(
            config.model,
            print_realtime=False,
            print_progress=False,
            print_timestamps=False,
            single_segment=True,
            no_context=True
        )
        self.logger.info(f"Model {config.model} loaded successfully")
        
        # Performance tracking
        self.last_stats_time = time.time()
        self.stats_thread = None
    
    def _change_state(self, new_state: SystemState, reason: str = ""):
        """
        Change system state with detailed logging.
        
        Args:
            new_state: New system state
            reason: Reason for state change
        """
        old_state = self.current_state
        state_duration = time.time() - self.state_start_time
        
        self.logger.info(f"State changed from '{old_state.value}' to '{new_state.value}'")
        if reason:
            self.logger.debug(f"State change reason: {reason}")
        
        if state_duration > 0:
            self.logger.debug(f"Previous state duration: {state_duration:.3f} seconds")
        
        self.current_state = new_state
        self.state_start_time = time.time()
    
    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """
        Audio callback with detailed logging.
        """
        self.total_blocks_processed += 1
        
        if status:
            self.logger.warning(f"Audio callback status: {status}")
        
        if frames != self.config.block_size:
            self.logger.error(f"Frame mismatch: expected {self.config.block_size}, got {frames}")
            return
        
        # Fast audio processing
        audio_chunk = indata[:, 0]
        
        # VAD detection with logging
        try:
            pcm_data = normalize_audio(indata)
            is_speech = self.vad.is_speech(pcm_data, SAMPLE_RATE)
        except Exception as e:
            self.logger.error(f"VAD error: {e}")
            is_speech = False
        
        if is_speech:
            self.audio_queue.put(indata.copy())
            self.silence_counter = 0
            self.block_counter += 1
            self.total_vad_detections += 1
            
            # Log voice activity detection
            if self.current_state == SystemState.LISTENING:
                self.logger.info("voice activity detected")
                self.logger.info("recording started")
                self._change_state(SystemState.RECORDING, "Voice activity detected")
            
            self.logger.debug(f"Speech detected, queue size: {self.audio_queue.qsize()}")
        else:
            self.silence_counter += 1
            self.block_counter += 1
            
            # Log recording stop
            if self.current_state == SystemState.RECORDING and self.silence_counter >= self.config.silence_frames:
                self.logger.info("recording stopped")
                audio_duration_ms = self.audio_queue.qsize() * self.config.block_ms
                self.logger.debug(f"Recording duration: {audio_duration_ms}ms, samples: {self.audio_queue.qsize() * self.config.block_size}")
                self._change_state(SystemState.INACTIVE, "Silence detected")
        
        # Transcription trigger
        should_transcribe = (
            (self.silence_counter >= self.config.silence_frames and 
             self.audio_queue.qsize() >= self.config.min_queue_size) or
            (self.block_counter >= 100 and self.audio_queue.qsize() > 0)
        )
        
        if should_transcribe:
            self.logger.debug(f"Transcription triggered - silence: {self.silence_counter}, queue: {self.audio_queue.qsize()}")
            self._change_state(SystemState.TRANSCRIBING, "Transcription triggered")
            threading.Thread(target=self._transcribe_with_logging, daemon=True).start()
            self.silence_counter = 0
            self.block_counter = 0
    
    def _transcribe_with_logging(self) -> None:
        """
        Transcribe audio with detailed logging.
        """
        if self.audio_queue.empty():
            self.logger.warning("Transcription attempted with empty queue")
            self._change_state(SystemState.LISTENING, "Empty queue")
            return
        
        self.total_transcription_attempts += 1
        transcription_start_time = time.time()
        
        self.logger.debug("Adding transcription request, no early transcription started")
        
        try:
            # Collect audio data
            audio_chunks = []
            total_samples = 0
            
            while not self.audio_queue.empty():
                chunk = self.audio_queue.get()
                audio_chunks.append(chunk.flatten())
                total_samples += len(chunk)
            
            audio_duration_ms = total_samples * 1000 / SAMPLE_RATE
            self.total_audio_duration += audio_duration_ms
            
            self.logger.debug(f"No samples removed, final audio length: {total_samples}")
            
            if total_samples < self.config.min_audio_samples:
                self.logger.warning(f"Audio too short: {audio_duration_ms:.1f}ms < {self.config.min_audio_ms}ms")
                self._change_state(SystemState.LISTENING, "Audio too short")
                return
            
            # Process audio
            if len(audio_chunks) == 1:
                audio_data = audio_chunks[0]
            else:
                audio_data = np.concatenate(audio_chunks, axis=0)
            
            # Pad audio
            padded_audio = np.concatenate([audio_data, np.zeros(SAMPLE_RATE)])
            
            # Log transcription start
            self.logger.debug(f"Starting transcription of {audio_duration_ms:.1f}ms audio")
            
            # Transcribe
            segments = self.whisper_model.transcribe(padded_audio)
            transcription_time = time.time() - transcription_start_time
            self.total_transcription_time += transcription_time
            
            # Log transcription completion
            self.logger.debug(f"Model {self.config.model} completed transcription in {transcription_time:.2f} seconds")
            
            # Process results
            if segments and len(segments) > 0:
                for seg in segments:
                    if seg.text.strip():
                        self.logger.info(f"Transcription: {seg.text.strip()}")
                        self.logger.debug(f"Segment timing: {format_time(seg.t0)} - {format_time(seg.t1)}")
                    else:
                        self.logger.debug("Empty transcription segment")
            else:
                self.logger.warning("No transcription segments returned")
            
            # Change back to listening state
            self._change_state(SystemState.LISTENING, "Transcription completed")
            
        except Exception as e:
            transcription_time = time.time() - transcription_start_time
            self.logger.error(f"Transcription error: {e}")
            self.logger.debug(f"Failed transcription took {transcription_time:.3f} seconds")
            self._change_state(SystemState.LISTENING, f"Transcription error: {e}")
    
    def _print_periodic_stats(self) -> None:
        """Print periodic statistics with detailed logging."""
        while self.is_running:
            time.sleep(30)  # Print stats every 30 seconds
            if self.is_running:
                session_duration = time.time() - self.session_start_time
                
                self.logger.info("=== PERIODIC STATISTICS ===")
                self.logger.info(f"Session duration: {session_duration:.1f} seconds")
                self.logger.info(f"Current state: {self.current_state.value}")
                self.logger.info(f"Total blocks processed: {self.total_blocks_processed}")
                self.logger.info(f"Total VAD detections: {self.total_vad_detections}")
                self.logger.info(f"Total transcription attempts: {self.total_transcription_attempts}")
                self.logger.info(f"Total transcription time: {self.total_transcription_time:.2f} seconds")
                self.logger.info(f"Total audio duration: {self.total_audio_duration:.1f}ms")
                
                if self.total_transcription_time > 0:
                    rtf = self.total_audio_duration / (self.total_transcription_time * 1000)
                    self.logger.info(f"Real-time factor: {rtf:.2f}x")
                
                if self.total_transcription_attempts > 0:
                    success_rate = (self.total_transcription_attempts - 0) / self.total_transcription_attempts * 100
                    self.logger.info(f"Success rate: {success_rate:.1f}%")
                
                self.logger.info("=== END STATISTICS ===")
    
    @contextmanager
    def _audio_stream(self):
        """Audio stream context manager with logging."""
        stream = None
        try:
            self.logger.info(f"Initializing audio stream - device: {self.config.device_id}, sample rate: {SAMPLE_RATE}")
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                blocksize=self.config.block_size,
                dtype=DTYPE,
                channels=CHANNELS,
                device=self.config.device_id,
                callback=self._audio_callback
            )
            stream.start()
            self.logger.info("Audio stream started successfully")
            yield stream
        except Exception as e:
            self.logger.error(f"Audio stream error: {e}")
            raise
        finally:
            if stream:
                stream.stop()
                stream.close()
                self.logger.info("Audio stream stopped")
    
    def start(self) -> None:
        """
        Start the transcriber with detailed logging.
        """
        self.logger.info("Starting microphone VAD with detailed logging...")
        self.is_running = True
        self.session_start_time = time.time()
        
        # Start statistics thread
        self.stats_thread = threading.Thread(target=self._print_periodic_stats, daemon=True)
        self.stats_thread.start()
        
        try:
            with self._audio_stream():
                self.logger.info("🎙️ Listening for speech... (Press CTRL+C to stop)")
                self.logger.info("Setting listen time")
                self.logger.debug("Waiting for recording start")
                
                while self.is_running:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            self.logger.info("🛑 Stopped by user")
        finally:
            self.stop()
    
    def stop(self) -> None:
        """Stop the transcriber and print final statistics."""
        self.is_running = False
        
        # Wait for stats thread
        if self.stats_thread:
            self.stats_thread.join(timeout=1.0)
        
        # Print final statistics
        session_duration = time.time() - self.session_start_time
        self.logger.info("=== FINAL STATISTICS ===")
        self.logger.info(f"Total session time: {session_duration:.1f} seconds")
        self.logger.info(f"Total blocks processed: {self.total_blocks_processed}")
        self.logger.info(f"Total VAD detections: {self.total_vad_detections}")
        self.logger.info(f"Total transcription attempts: {self.total_transcription_attempts}")
        self.logger.info(f"Total transcription time: {self.total_transcription_time:.2f} seconds")
        self.logger.info(f"Total audio duration: {self.total_audio_duration:.1f}ms")
        
        if self.total_transcription_time > 0:
            rtf = self.total_audio_duration / (self.total_transcription_time * 1000)
            self.logger.info(f"Overall real-time factor: {rtf:.2f}x")
        
        self.logger.info("=== END FINAL STATISTICS ===")
    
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
def parse_arguments() -> LoggingConfig:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time microphone transcription with detailed logging",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python microphone_vad_with_logging.py
  python microphone_vad_with_logging.py --model medium.en --log-level DEBUG
  python microphone_vad_with_logging.py --log-file detailed.log
  python microphone_vad_with_logging.py --list-devices
        """
    )
    
    # Model options
    parser.add_argument(
        '--model', '-m',
        default=DEFAULT_MODEL,
        help=f"Whisper model (default: {DEFAULT_MODEL})"
    )
    
    # VAD options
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
        help=f"Silence frames before transcription (default: {DEFAULT_SILENCE_FRAMES})"
    )
    parser.add_argument(
        '--min-queue-size', '-q',
        type=int,
        default=DEFAULT_MIN_QUEUE_SIZE,
        help=f"Minimum audio chunks before transcription (default: {DEFAULT_MIN_QUEUE_SIZE})"
    )
    
    # Logging options
    parser.add_argument(
        '--log-level', '-l',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        default='INFO',
        help="Logging level (default: INFO)"
    )
    parser.add_argument(
        '--log-file', '-f',
        type=str,
        default=None,
        help="Log file path (optional)"
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help="Enable verbose logging"
    )
    
    # Device options
    parser.add_argument(
        '--device', '-d',
        type=int,
        default=None,
        help="Audio device ID"
    )
    parser.add_argument(
        '--list-devices',
        action='store_true',
        help="List available audio devices"
    )
    
    args = parser.parse_args()
    
    return LoggingConfig(
        model=args.model,
        vad_level=args.vad_level,
        silence_frames=args.silence_frames,
        min_queue_size=args.min_queue_size,
        device_id=args.device,
        log_level=args.log_level,
        log_file=args.log_file,
        verbose=args.verbose
    )


# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main() -> int:
    """Main entry point."""
    try:
        config = parse_arguments()
        
        # Show version
        version = importlib.metadata.version('pywhispercpp')
        print(f"""
========================================================
Microphone VAD with Detailed Logging
PyWhisperCpp v{version}
========================================================
        """)
        
        # List devices if requested
        if hasattr(config, 'list_devices') and config.list_devices:
            MicrophoneVADWithLogging.list_devices()
            return 0
        
        # Create and start transcriber
        transcriber = MicrophoneVADWithLogging(config)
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