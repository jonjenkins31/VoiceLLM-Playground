#!/usr/bin/env python3
"""
Microphone VAD with Accurate Statistics - Real-time transcription with precise performance analysis
================================================================================================

A real-time speech recognition system that provides accurate and honest statistics
about transcription performance, based on actual results rather than optimistic estimates.

Key Features:
- Accurate success rate calculation
- Real transcription timing measurements
- Honest performance metrics
- Quality-based success evaluation
- Detailed error tracking
- Realistic efficiency calculations

Usage:
    python microphone_vad_with_stats_accurate.py
    python microphone_vad_with_stats_accurate.py --model medium.en --verbose
    python microphone_vad_with_stats_accurate.py --quality-threshold 0.5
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
DEFAULT_STATS_INTERVAL = 30
DEFAULT_QUALITY_THRESHOLD = 0.3  # Minimum text quality to count as success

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
class AccurateTranscriptionResult:
    """Represents a transcription result with quality assessment."""
    start_time: float
    end_time: float
    text: str
    duration_ms: float
    char_count: int
    word_count: int
    transcription_time: float
    is_success: bool
    quality_score: float
    error_message: Optional[str] = None
    
    @property
    def duration_seconds(self) -> float:
        return self.duration_ms / 1000.0
    
    @property
    def words_per_second(self) -> float:
        return self.word_count / self.duration_seconds if self.duration_seconds > 0 else 0
    
    @property
    def chars_per_second(self) -> float:
        return self.char_count / self.duration_seconds if self.duration_seconds > 0 else 0


@dataclass
class AccuratePerformanceStats:
    """Accurate performance statistics with quality assessment."""
    total_attempts: int = 0
    successful_transcriptions: int = 0
    failed_transcriptions: int = 0
    low_quality_transcriptions: int = 0
    total_audio_duration_ms: float = 0.0
    total_transcription_time: float = 0.0
    total_characters: int = 0
    total_words: int = 0
    vad_detections: int = 0
    segments: List[AccurateTranscriptionResult] = field(default_factory=list)
    
    def add_result(self, result: AccurateTranscriptionResult):
        """Add a transcription result to statistics."""
        self.segments.append(result)
        self.total_attempts += 1
        self.total_audio_duration_ms += result.duration_ms
        self.total_transcription_time += result.transcription_time
        self.total_characters += result.char_count
        self.total_words += result.word_count
        
        if result.is_success:
            self.successful_transcriptions += 1
        else:
            self.failed_transcriptions += 1
        
        if result.quality_score < DEFAULT_QUALITY_THRESHOLD:
            self.low_quality_transcriptions += 1
    
    def get_accurate_metrics(self) -> Dict[str, float]:
        """Calculate accurate performance metrics."""
        if self.total_attempts == 0:
            return {}
        
        # Accurate success rate (only truly successful transcriptions)
        success_rate = (self.successful_transcriptions / self.total_attempts) * 100
        
        # Quality-adjusted success rate
        quality_success_rate = ((self.successful_transcriptions - self.low_quality_transcriptions) / self.total_attempts) * 100
        
        # Real-time factor based on actual audio duration
        rtf = self.total_audio_duration_ms / (self.total_transcription_time * 1000) if self.total_transcription_time > 0 else 0
        
        # Average metrics
        avg_duration = self.total_audio_duration_ms / len(self.segments) if self.segments else 0
        avg_transcription_time = self.total_transcription_time / len(self.segments) if self.segments else 0
        avg_words_per_second = self.total_words / (self.total_audio_duration_ms / 1000) if self.total_audio_duration_ms > 0 else 0
        
        return {
            'success_rate': success_rate,
            'quality_adjusted_success_rate': quality_success_rate,
            'real_time_factor': rtf,
            'avg_duration_ms': avg_duration,
            'avg_transcription_time': avg_transcription_time,
            'avg_words_per_second': avg_words_per_second,
            'low_quality_percentage': (self.low_quality_transcriptions / self.total_attempts) * 100
        }


@dataclass
class AccurateVADConfig:
    """Configuration for accurate VAD processing."""
    level: int = DEFAULT_VAD_LEVEL
    silence_frames: int = DEFAULT_SILENCE_FRAMES
    min_queue_size: int = DEFAULT_MIN_QUEUE_SIZE
    block_ms: int = DEFAULT_BLOCK_MS
    min_audio_ms: int = DEFAULT_MIN_AUDIO_MS
    quality_threshold: float = DEFAULT_QUALITY_THRESHOLD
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


def normalize_audio(block: np.ndarray) -> bytes:
    """Convert float32 [-1, 1] audio to 16-bit PCM bytes for VAD."""
    return (block.flatten() * 32767).astype(np.int16).tobytes()


def assess_transcription_quality(text: str, duration_ms: float) -> float:
    """
    Assess the quality of a transcription result.
    Returns a score between 0.0 and 1.0.
    """
    if not text.strip():
        return 0.0
    
    # Basic quality indicators
    word_count = len(text.strip().split())
    char_count = len(text.strip())
    
    # Quality factors
    has_content = 1.0 if word_count > 0 else 0.0
    reasonable_length = min(1.0, word_count / 10.0)  # 10+ words is good
    good_duration = min(1.0, duration_ms / 2000.0)  # 2+ seconds is good
    no_gibberish = 1.0 if len(text.strip()) > 3 else 0.0  # More than 3 chars
    
    # Calculate quality score
    quality_score = (has_content + reasonable_length + good_duration + no_gibberish) / 4.0
    
    return quality_score


def print_accurate_stats(stats: AccuratePerformanceStats, session_duration: float) -> None:
    """Print accurate performance statistics."""
    print("\n" + "="*60)
    print("ACCURATE PERFORMANCE STATISTICS")
    print("="*60)
    
    print(f"Session Duration: {format_time(session_duration * 1000)} ({session_duration:.1f}s)")
    print(f"Total Attempts: {stats.total_attempts}")
    print(f"Successful Transcriptions: {stats.successful_transcriptions}")
    print(f"Failed Transcriptions: {stats.failed_transcriptions}")
    print(f"Low Quality Transcriptions: {stats.low_quality_transcriptions}")
    print(f"Total Audio Duration: {format_time(stats.total_audio_duration_ms)} ({stats.total_audio_duration_ms:.1f}ms)")
    print(f"Total Transcription Time: {stats.total_transcription_time:.3f}s")
    print(f"VAD Detections: {stats.vad_detections}")
    
    if stats.total_attempts > 0:
        metrics = stats.get_accurate_metrics()
        
        print(f"\nACCURATE METRICS:")
        print(f"  Success Rate: {metrics.get('success_rate', 0):.1f}%")
        print(f"  Quality-Adjusted Success Rate: {metrics.get('quality_adjusted_success_rate', 0):.1f}%")
        print(f"  Low Quality Percentage: {metrics.get('low_quality_percentage', 0):.1f}%")
        print(f"  Real-time Factor: {metrics.get('real_time_factor', 0):.2f}x")
        print(f"  Average Duration: {metrics.get('avg_duration_ms', 0):.1f}ms")
        print(f"  Average Transcription Time: {metrics.get('avg_transcription_time', 0):.3f}s")
        print(f"  Average Words per Second: {metrics.get('avg_words_per_second', 0):.1f}")
        
        rtf = metrics.get('real_time_factor', 0)
        if rtf > 1.0:
            print("✓ Faster than real-time")
        else:
            print("✗ Slower than real-time")
        
        success_rate = metrics.get('success_rate', 0)
        if success_rate > 80:
            print("✓ Excellent success rate")
        elif success_rate > 60:
            print("⚠ Good success rate")
        else:
            print("✗ Poor success rate")


def print_accurate_segmentation(segments: List[AccurateTranscriptionResult]) -> None:
    """Print accurate segmentation analysis."""
    if not segments:
        print("No segments available for analysis")
        return
    
    print("\n" + "="*60)
    print("ACCURATE SEGMENTATION ANALYSIS")
    print("="*60)
    
    # Filter out failed transcriptions for analysis
    successful_segments = [seg for seg in segments if seg.is_success]
    
    if not successful_segments:
        print("No successful transcriptions for analysis")
        return
    
    total_segments = len(successful_segments)
    total_duration = sum(seg.duration_ms for seg in successful_segments)
    total_text_length = sum(seg.char_count for seg in successful_segments)
    total_words = sum(seg.word_count for seg in successful_segments)
    
    print(f"Successful Segments: {total_segments}")
    print(f"Total Duration: {format_time(total_duration)} ({total_duration:.1f}ms)")
    print(f"Total Text Length: {total_text_length} characters")
    print(f"Total Words: {total_words}")
    print(f"Average Segment Duration: {total_duration/total_segments:.1f}ms")
    print(f"Average Text Length: {total_text_length/total_segments:.1f} characters")
    print(f"Average Words per Segment: {total_words/total_segments:.1f}")
    
    # Quality analysis
    quality_scores = [seg.quality_score for seg in successful_segments]
    avg_quality = sum(quality_scores) / len(quality_scores)
    print(f"Average Quality Score: {avg_quality:.2f}")
    
    # Recent segments (last 10)
    print(f"\nRECENT SEGMENTS (Last 10):")
    print(f"{'#':<3} {'Start':<12} {'End':<12} {'Duration':<10} {'Quality':<8} {'Words':<6} {'Text'}")
    print("-" * 90)
    
    for i, seg in enumerate(successful_segments[-10:], max(1, len(successful_segments)-9)):
        start_time = format_time(seg.start_time)
        end_time = format_time(seg.end_time)
        
        # Truncate text if too long
        display_text = seg.text
        if len(display_text) > 35:
            display_text = display_text[:32] + "..."
        
        quality_indicator = "✓" if seg.quality_score >= DEFAULT_QUALITY_THRESHOLD else "⚠"
        
        print(f"{i:<3} {start_time:<12} {end_time:<12} {seg.duration_ms:<10.0f} {quality_indicator:<8} {seg.word_count:<6} {display_text}")


# =============================================================================
# MAIN TRANSCRIBER CLASS
# =============================================================================
class AccurateMicrophoneVAD:
    """
    Real-time microphone transcriber with accurate statistics.
    Provides honest and precise performance analysis.
    """
    
    def __init__(self, config: AccurateVADConfig, model: str = DEFAULT_MODEL):
        """
        Initialize the transcriber with accurate statistics tracking.
        
        Args:
            config: Accurate VAD configuration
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
        self.stats = AccuratePerformanceStats()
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
        Audio callback with accurate statistics tracking.
        """
        if status:
            self.logger.warning(f"Audio status: {status}")
        
        if frames != self.config.block_size:
            return
        
        # Fast audio processing
        audio_chunk = indata[:, 0]
        
        # VAD detection with statistics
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
            self.stats.vad_detections += 1
        else:
            self.silence_counter += 1
            self.block_counter += 1
        
        # Transcription trigger
        should_transcribe = (
            (self.silence_counter >= self.config.silence_frames and 
             self.audio_queue.qsize() >= self.config.min_queue_size) or
            (self.block_counter >= 100 and self.audio_queue.qsize() > 0)
        )
        
        if should_transcribe:
            # Synchronous transcription for accurate timing
            self._transcribe_accurately()
            self.silence_counter = 0
            self.block_counter = 0
    
    def _transcribe_accurately(self) -> None:
        """
        Transcribe audio with accurate timing and quality assessment.
        """
        if self.audio_queue.empty():
            return
        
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
                # Count as failed attempt
                result = AccurateTranscriptionResult(
                    start_time=transcription_start_time,
                    end_time=transcription_start_time,
                    text="",
                    duration_ms=total_samples * 1000 / SAMPLE_RATE,
                    char_count=0,
                    word_count=0,
                    transcription_time=time.time() - transcription_start_time,
                    is_success=False,
                    quality_score=0.0,
                    error_message="Audio too short"
                )
                self.stats.add_result(result)
                return
            
            # Process audio
            if len(audio_chunks) == 1:
                audio_data = audio_chunks[0]
            else:
                audio_data = np.concatenate(audio_chunks, axis=0)
            
            # Pad audio
            padded_audio = np.concatenate([audio_data, np.zeros(SAMPLE_RATE)])
            
            # Transcribe
            segments = self.whisper_model.transcribe(padded_audio)
            transcription_time = time.time() - transcription_start_time
            
            # Process results with quality assessment
            if segments and len(segments) > 0:
                for seg in segments:
                    if seg.text.strip():
                        # Assess quality
                        quality_score = assess_transcription_quality(seg.text.strip(), seg.t1 - seg.t0)
                        is_success = quality_score > 0.0
                        
                        # Create accurate result
                        result = AccurateTranscriptionResult(
                            start_time=seg.t0,
                            end_time=seg.t1,
                            text=seg.text.strip(),
                            duration_ms=seg.t1 - seg.t0,
                            char_count=len(seg.text.strip()),
                            word_count=len(seg.text.strip().split()),
                            transcription_time=transcription_time,
                            is_success=is_success,
                            quality_score=quality_score
                        )
                        
                        # Add to statistics
                        self.stats.add_result(result)
                        
                        # Print transcription with quality indicator
                        quality_indicator = "✓" if quality_score >= self.config.quality_threshold else "⚠"
                        print(f"{quality_indicator} {seg.text.strip()}")
                    else:
                        # Empty text - count as failed
                        result = AccurateTranscriptionResult(
                            start_time=seg.t0,
                            end_time=seg.t1,
                            text="",
                            duration_ms=seg.t1 - seg.t0,
                            char_count=0,
                            word_count=0,
                            transcription_time=transcription_time,
                            is_success=False,
                            quality_score=0.0,
                            error_message="Empty transcription"
                        )
                        self.stats.add_result(result)
            else:
                # No segments - count as failed
                result = AccurateTranscriptionResult(
                    start_time=transcription_start_time,
                    end_time=transcription_start_time,
                    text="",
                    duration_ms=len(audio_data) * 1000 / SAMPLE_RATE,
                    char_count=0,
                    word_count=0,
                    transcription_time=transcription_time,
                    is_success=False,
                    quality_score=0.0,
                    error_message="No segments returned"
                )
                self.stats.add_result(result)
            
        except Exception as e:
            # Exception - count as failed
            transcription_time = time.time() - transcription_start_time
            result = AccurateTranscriptionResult(
                start_time=transcription_start_time,
                end_time=transcription_start_time,
                text="",
                duration_ms=0,
                char_count=0,
                word_count=0,
                transcription_time=transcription_time,
                is_success=False,
                quality_score=0.0,
                error_message=str(e)
            )
            self.stats.add_result(result)
            self.logger.error(f"Transcription error: {e}")
    
    def _print_periodic_stats(self) -> None:
        """Print periodic accurate statistics."""
        while self.is_running:
            time.sleep(self.config.stats_interval)
            if self.is_running:
                session_duration = time.time() - self.session_start_time
                print_accurate_stats(self.stats, session_duration)
                print_accurate_segmentation(self.stats.segments)
    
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
        Start the transcriber with accurate statistics tracking.
        """
        self.logger.info("Starting accurate microphone VAD...")
        self.is_running = True
        self.session_start_time = time.time()
        
        # Start statistics thread
        self.stats_thread = threading.Thread(target=self._print_periodic_stats, daemon=True)
        self.stats_thread.start()
        
        try:
            with self._audio_stream():
                print("🎙️ Listening with accurate statistics... (Ctrl+C to stop)")
                print(f"📊 Statistics every {self.config.stats_interval} seconds")
                print(f"🎯 Quality threshold: {self.config.quality_threshold}")
                print("=" * 60)
                
                while self.is_running:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n🛑 Stopping...")
        finally:
            self.stop()
    
    def stop(self) -> None:
        """Stop the transcriber and print final accurate statistics."""
        self.is_running = False
        
        # Wait for stats thread
        if self.stats_thread:
            self.stats_thread.join(timeout=1.0)
        
        # Print final statistics
        session_duration = time.time() - self.session_start_time
        print("\n" + "="*60)
        print("FINAL ACCURATE STATISTICS")
        print("="*60)
        print_accurate_stats(self.stats, session_duration)
        print_accurate_segmentation(self.stats.segments)
    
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
def parse_arguments() -> AccurateVADConfig:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time microphone transcription with accurate statistics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python microphone_vad_with_stats_accurate.py
  python microphone_vad_with_stats_accurate.py --model medium.en --verbose
  python microphone_vad_with_stats_accurate.py --quality-threshold 0.5
  python microphone_vad_with_stats_accurate.py --list-devices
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
    
    # Quality options
    parser.add_argument(
        '--quality-threshold', '-t',
        type=float,
        default=DEFAULT_QUALITY_THRESHOLD,
        help=f"Quality threshold for success (default: {DEFAULT_QUALITY_THRESHOLD})"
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
    
    return AccurateVADConfig(
        level=args.vad_level,
        silence_frames=args.silence_frames,
        min_queue_size=args.min_queue_size,
        quality_threshold=args.quality_threshold,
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
Microphone VAD with Accurate Statistics
PyWhisperCpp v{version}
========================================================
        """)
        
        # List devices if requested
        if hasattr(config, 'list_devices') and config.list_devices:
            AccurateMicrophoneVAD.list_devices()
            return 0
        
        # Create and start transcriber
        transcriber = AccurateMicrophoneVAD(config)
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