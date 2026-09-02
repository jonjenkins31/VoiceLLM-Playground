#!/usr/bin/env python3
"""
Microphone VAD with Statistics - Real-time transcription with detailed performance analysis
=======================================================================================

A real-time speech recognition system that provides comprehensive statistics and analysis
of live transcription performance, combining VAD-based microphone input with detailed
timing, segmentation, and performance metrics.

Key Features:
- Real-time speech detection using webrtcvad
- Detailed segmentation analysis
- Performance timing statistics
- Audio processing metrics
- Transcription efficiency analysis
- Live performance monitoring

Usage:
    python microphone_vad_with_stats.py
    python microphone_vad_with_stats.py --model medium.en --verbose
    python microphone_vad_with_stats.py --stats-interval 10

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
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, field
from contextlib import contextmanager
from collections import deque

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
DEFAULT_SILENCE_FRAMES = 12
DEFAULT_MIN_CHUNKS = 20
DEFAULT_BLOCK_MS = 30
DEFAULT_MIN_AUDIO_MS = 1000
DEFAULT_STATS_INTERVAL = 30  # Print stats every 30 seconds

# Audio configuration
SAMPLE_RATE = WHISPER_SAMPLE_RATE
CHANNELS = 1
DTYPE = 'float32'
BLOCK_SIZE = int(SAMPLE_RATE * DEFAULT_BLOCK_MS / 1000)
MIN_AUDIO_SAMPLES = int(DEFAULT_MIN_AUDIO_MS * SAMPLE_RATE / 1000)

# =============================================================================
# DATA STRUCTURES
# =============================================================================
@dataclass
class TranscriptionSegment:
    """Represents a single transcription segment with timing."""
    start_time: float
    end_time: float
    text: str
    duration_ms: float
    char_count: int
    word_count: int
    
    @property
    def duration_seconds(self) -> float:
        return self.duration_ms / 1000.0


@dataclass
class PerformanceStats:
    """Comprehensive performance statistics."""
    total_segments: int = 0
    total_duration_ms: float = 0.0
    total_characters: int = 0
    total_words: int = 0
    transcription_time_total: float = 0.0
    audio_processed_ms: float = 0.0
    vad_detections: int = 0
    transcription_attempts: int = 0
    successful_transcriptions: int = 0
    failed_transcriptions: int = 0
    segments: List[TranscriptionSegment] = field(default_factory=list)
    
    def add_segment(self, segment: TranscriptionSegment, transcription_time: float):
        """Add a new segment to statistics."""
        self.segments.append(segment)
        self.total_segments += 1
        self.total_duration_ms += segment.duration_ms
        self.total_characters += segment.char_count
        self.total_words += segment.word_count
        self.transcription_time_total += transcription_time
    
    def get_averages(self) -> Dict[str, float]:
        """Calculate average metrics."""
        if self.total_segments == 0:
            return {}
        
        return {
            'avg_segment_duration_ms': self.total_duration_ms / self.total_segments,
            'avg_characters_per_segment': self.total_characters / self.total_segments,
            'avg_words_per_segment': self.total_words / self.total_segments,
            'avg_transcription_time': self.transcription_time_total / self.total_segments,
            'words_per_second': self.total_words / (self.total_duration_ms / 1000) if self.total_duration_ms > 0 else 0,
            'characters_per_second': self.total_characters / (self.total_duration_ms / 1000) if self.total_duration_ms > 0 else 0
        }
    
    def get_efficiency_metrics(self) -> Dict[str, float]:
        """Calculate efficiency metrics."""
        if self.transcription_time_total == 0:
            return {}
        
        return {
            'real_time_factor': self.total_duration_ms / (self.transcription_time_total * 1000),
            'processing_speed': self.total_duration_ms / (self.transcription_time_total * 1000),
            'success_rate': self.successful_transcriptions / max(self.transcription_attempts, 1) * 100
        }


@dataclass
class VADConfig:
    """Configuration for Voice Activity Detection."""
    level: int = DEFAULT_VAD_LEVEL
    silence_frames: int = DEFAULT_SILENCE_FRAMES
    min_chunks: int = DEFAULT_MIN_CHUNKS
    block_ms: int = DEFAULT_BLOCK_MS
    min_audio_ms: int = DEFAULT_MIN_AUDIO_MS
    device_id: Optional[int] = None
    verbose: bool = False
    stats_interval: int = DEFAULT_STATS_INTERVAL
    
    @property
    def block_size(self) -> int:
        return int(SAMPLE_RATE * self.block_ms / 1000)
    
    @property
    def min_audio_samples(self) -> int:
        return int(self.min_audio_ms * SAMPLE_RATE / 1000)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
def setup_logging(verbose: bool = False) -> None:
    """Setup logging with appropriate level."""
    if verbose:
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    else:
        logging.getLogger().setLevel(logging.ERROR)
        logging.getLogger("pywhispercpp").setLevel(logging.ERROR)


def format_time(milliseconds: float) -> str:
    """Format milliseconds to HH:MM:SS.ms format."""
    seconds_total = milliseconds / 1000
    minutes, seconds = divmod(seconds_total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{seconds:06.3f}"


def fast_audio_to_pcm(audio: np.ndarray) -> bytes:
    """Convert audio to PCM format for VAD."""
    return (audio * 32768.0).astype(np.int16).tobytes()


def fast_pad_audio(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """Pad audio to minimum length efficiently."""
    current_len = len(audio)
    if current_len >= target_samples:
        return audio
    
    padded = np.empty((target_samples, 1), dtype=np.float32)
    padded[:current_len] = audio
    padded[current_len:] = 0.0
    return padded


def print_segmentation_analysis(segments: List[TranscriptionSegment]) -> None:
    """Print detailed segmentation analysis."""
    if not segments:
        print("No segments available for analysis")
        return
    
    print("\n" + "="*60)
    print("SEGMENTATION ANALYSIS")
    print("="*60)
    
    total_segments = len(segments)
    total_duration = sum(seg.duration_ms for seg in segments)
    total_text_length = sum(seg.char_count for seg in segments)
    
    print(f"Total Segments: {total_segments}")
    print(f"Total Duration: {format_time(total_duration)} ({total_duration:.1f}ms)")
    print(f"Total Text Length: {total_text_length} characters")
    print(f"Average Segment Duration: {total_duration/total_segments:.1f}ms")
    print(f"Average Text Length: {total_text_length/total_segments:.1f} characters")
    
    # Segment-by-segment analysis
    print(f"\n{'Segment':<8} {'Start':<12} {'End':<12} {'Duration':<10} {'Chars':<6} {'Words':<6} {'Text'}")
    print("-" * 90)
    
    for i, seg in enumerate(segments[-10:], max(1, len(segments)-9)):  # Show last 10 segments
        start_time = format_time(seg.start_time)
        end_time = format_time(seg.end_time)
        
        # Truncate text if too long for display
        display_text = seg.text
        if len(display_text) > 40:
            display_text = display_text[:37] + "..."
        
        print(f"{i:<8} {start_time:<12} {end_time:<12} {seg.duration_ms:<10.0f} {seg.char_count:<6} {seg.word_count:<6} {display_text}")


def print_performance_stats(stats: PerformanceStats, session_duration: float) -> None:
    """Print comprehensive performance statistics."""
    print("\n" + "="*60)
    print("PERFORMANCE STATISTICS")
    print("="*60)
    
    print(f"Session Duration: {format_time(session_duration * 1000)} ({session_duration:.1f}s)")
    print(f"Total Segments: {stats.total_segments}")
    print(f"Total Audio Processed: {format_time(stats.audio_processed_ms)} ({stats.audio_processed_ms:.1f}ms)")
    print(f"Total Characters: {stats.total_characters}")
    print(f"Total Words: {stats.total_words}")
    print(f"VAD Detections: {stats.vad_detections}")
    print(f"Transcription Attempts: {stats.transcription_attempts}")
    print(f"Successful Transcriptions: {stats.successful_transcriptions}")
    print(f"Failed Transcriptions: {stats.failed_transcriptions}")
    
    if stats.total_segments > 0:
        averages = stats.get_averages()
        efficiency = stats.get_efficiency_metrics()
        
        print(f"\nAVERAGE METRICS:")
        print(f"  Average Segment Duration: {averages.get('avg_segment_duration_ms', 0):.1f}ms")
        print(f"  Average Characters per Segment: {averages.get('avg_characters_per_segment', 0):.1f}")
        print(f"  Average Words per Segment: {averages.get('avg_words_per_segment', 0):.1f}")
        print(f"  Average Transcription Time: {averages.get('avg_transcription_time', 0):.3f}s")
        print(f"  Words per Second: {averages.get('words_per_second', 0):.1f}")
        print(f"  Characters per Second: {averages.get('characters_per_second', 0):.1f}")
        
        print(f"\nEFFICIENCY METRICS:")
        print(f"  Real-time Factor: {efficiency.get('real_time_factor', 0):.2f}x")
        print(f"  Processing Speed: {efficiency.get('processing_speed', 0):.2f}x real-time")
        print(f"  Success Rate: {efficiency.get('success_rate', 0):.1f}%")
        
        if efficiency.get('real_time_factor', 0) > 1.0:
            print("✓ Faster than real-time")
        else:
            print("✗ Slower than real-time")


# =============================================================================
# MAIN TRANSCRIBER CLASS
# =============================================================================
class MicrophoneVADWithStats:
    """
    Real-time microphone transcriber with comprehensive statistics.
    Provides detailed analysis of transcription performance and efficiency.
    """
    
    def __init__(self, config: VADConfig, model: str = DEFAULT_MODEL):
        """
        Initialize the transcriber with statistics tracking.
        
        Args:
            config: VAD configuration
            model: Whisper model name
        """
        self.config = config
        self.model = model
        
        # Audio processing
        self.audio_queue = queue.Queue(maxsize=200)
        self.silence_counter = 0
        self.block_counter = 0
        self.is_running = False
        
        # VAD setup
        self.vad = webrtcvad.Vad(config.level)
        
        # Model setup
        self.whisper_model = Model(
            model,
            print_realtime=False,
            print_progress=False,
            print_timestamps=False,
            single_segment=True,
            no_context=True
        )
        
        # Statistics tracking
        self.stats = PerformanceStats()
        self.session_start_time = time.time()
        self.last_stats_time = time.time()
        
        # Threading for stats
        self.stats_thread = None
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """Setup logging for this instance."""
        self.logger = logging.getLogger(__name__)
        if self.config.verbose:
            self.logger.setLevel(logging.DEBUG)
    
    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """
        Audio callback with statistics tracking.
        """
        if status:
            self.logger.warning(f"Audio status: {status}")
        
        if frames != self.config.block_size:
            return
        
        # Fast audio processing
        audio_chunk = indata[:, 0]
        
        # VAD detection with statistics
        try:
            pcm_data = fast_audio_to_pcm(audio_chunk)
            is_speech = self.vad.is_speech(pcm_data, SAMPLE_RATE)
        except Exception as e:
            self.logger.error(f"VAD error: {e}")
            is_speech = False
        
        if is_speech:
            self.audio_queue.put(indata.copy())
            self.silence_counter = 0
            self.block_counter += 1
            self.stats.vad_detections += 1
        else:
            self.silence_counter += 1
            self.block_counter += 1
        
        # Transcription trigger
        should_transcribe = (
            (self.silence_counter >= self.config.silence_frames and 
             self.audio_queue.qsize() >= self.config.min_chunks) or
            (self.block_counter >= 100 and self.audio_queue.qsize() > 0)
        )
        
        if should_transcribe:
            threading.Thread(target=self._transcribe_with_stats, daemon=True).start()
            self.silence_counter = 0
            self.block_counter = 0
    
    def _transcribe_with_stats(self) -> None:
        """
        Transcribe audio with comprehensive statistics tracking.
        """
        if self.audio_queue.empty():
            return
        
        self.stats.transcription_attempts += 1
        transcription_start_time = time.time()
        
        try:
            # Collect audio data
            audio_chunks = []
            total_samples = 0
            
            while not self.audio_queue.empty():
                chunk = self.audio_queue.get()
                audio_chunks.append(chunk.flatten())
                total_samples += len(chunk)
            
            if total_samples < self.config.min_audio_samples:
                return
            
            # Process audio
            if len(audio_chunks) == 1:
                audio_data = audio_chunks[0]
            else:
                audio_data = np.concatenate(audio_chunks, axis=0)
            
            # Update audio processed statistics
            audio_duration_ms = len(audio_data) * 1000 / SAMPLE_RATE
            self.stats.audio_processed_ms += audio_duration_ms
            
            # Pad audio
            padded_audio = fast_pad_audio(audio_data, self.config.min_audio_samples)
            
            # Transcribe
            segments = self.whisper_model.transcribe(padded_audio)
            transcription_time = time.time() - transcription_start_time
            
            # Process results
            if segments and len(segments) > 0:
                for seg in segments:
                    if seg.text.strip():
                        # Create segment with statistics
                        segment = TranscriptionSegment(
                            start_time=seg.t0,
                            end_time=seg.t1,
                            text=seg.text.strip(),
                            duration_ms=seg.t1 - seg.t0,
                            char_count=len(seg.text.strip()),
                            word_count=len(seg.text.strip().split())
                        )
                        
                        # Add to statistics
                        self.stats.add_segment(segment, transcription_time)
                        self.stats.successful_transcriptions += 1
                        
                        # Print transcription
                        print(f"📝 {segment.text}")
            
        except Exception as e:
            self.logger.error(f"Transcription error: {e}")
            self.stats.failed_transcriptions += 1
    
    def _print_periodic_stats(self) -> None:
        """Print periodic statistics."""
        while self.is_running:
            time.sleep(self.config.stats_interval)
            if self.is_running:
                session_duration = time.time() - self.session_start_time
                print_performance_stats(self.stats, session_duration)
                print_segmentation_analysis(self.stats.segments)
    
    @contextmanager
    def _audio_stream(self):
        """Audio stream context manager."""
        stream = None
        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                blocksize=self.config.block_size,
                dtype=DTYPE,
                channels=CHANNELS,
                device=self.config.device_id,
                callback=self._audio_callback
            )
            stream.start()
            yield stream
        finally:
            if stream:
                stream.stop()
                stream.close()
    
    def start(self) -> None:
        """
        Start the transcriber with statistics tracking.
        """
        self.logger.info("Starting microphone VAD with statistics...")
        self.is_running = True
        self.session_start_time = time.time()
        
        # Start statistics thread
        self.stats_thread = threading.Thread(target=self._print_periodic_stats, daemon=True)
        self.stats_thread.start()
        
        try:
            with self._audio_stream():
                print("🎙️ Listening with statistics... (Ctrl+C to stop)")
                print(f"📊 Statistics will be printed every {self.config.stats_interval} seconds")
                print("=" * 60)
                
                while self.is_running:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n🛑 Stopping...")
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
        print("\n" + "="*60)
        print("FINAL STATISTICS")
        print("="*60)
        print_performance_stats(self.stats, session_duration)
        print_segmentation_analysis(self.stats.segments)
    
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
def parse_arguments() -> VADConfig:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time microphone transcription with comprehensive statistics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python microphone_vad_with_stats.py
  python microphone_vad_with_stats.py --model medium.en --verbose
  python microphone_vad_with_stats.py --stats-interval 15 --vad-level 2
  python microphone_vad_with_stats.py --list-devices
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
        '--min-chunks', '-c',
        type=int,
        default=DEFAULT_MIN_CHUNKS,
        help=f"Minimum audio chunks before transcription (default: {DEFAULT_MIN_CHUNKS})"
    )
    
    # Statistics options
    parser.add_argument(
        '--stats-interval', '-i',
        type=int,
        default=DEFAULT_STATS_INTERVAL,
        help=f"Statistics print interval in seconds (default: {DEFAULT_STATS_INTERVAL})"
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
    
    # Other options
    parser.add_argument(
        '--verbose',
        action='store_true',
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    return VADConfig(
        level=args.vad_level,
        silence_frames=args.silence_frames,
        min_chunks=args.min_chunks,
        device_id=args.device,
        verbose=args.verbose,
        stats_interval=args.stats_interval
    )


# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main() -> int:
    """Main entry point."""
    try:
        config = parse_arguments()
        
        # Setup logging
        setup_logging(config.verbose)
        logger = logging.getLogger(__name__)
        
        # Show version
        version = importlib.metadata.version('pywhispercpp')
        print(f"""
========================================================
Microphone VAD with Statistics
PyWhisperCpp v{version}
========================================================
        """)
        
        # List devices if requested
        if hasattr(config, 'list_devices') and config.list_devices:
            MicrophoneVADWithStats.list_devices()
            return 0
        
        # Create and start transcriber
        transcriber = MicrophoneVADWithStats(config)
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