# Real-time Streaming Transcription with pywhispercpp

This directory contains a Python implementation of real-time streaming transcription using pywhispercpp, based on the original C++ `stream.cpp` but with enhanced features and statistics.

## Files

- `stream_pywhispercpp.py` - Main streaming transcription script
- `stream.cpp` - Original C++ implementation (reference)
- `README_streaming.md` - This documentation

## Features

### Core Functionality
- **Real-time microphone input** using PyAudio
- **Voice Activity Detection (VAD)** for efficient processing
- **Configurable audio parameters** (step size, length, keep duration)
- **Multiple transcription modes** (fixed step vs VAD-based)
- **Live segment display** with timestamps
- **Progress tracking** during transcription

### Enhanced Statistics (from transcribe_with_stats.py)
- **Real-time statistics** display
- **Segment analysis** (duration, text length, averages)
- **Performance metrics** (real-time factor, processing speed)
- **Model timing information**
- **Comprehensive error handling**

### Performance Optimizations
- **Audio buffering** to maintain context between chunks
- **Efficient memory management** with deque for segment history
- **Configurable threading** for optimal CPU utilization
- **Minimal latency** audio processing

## Installation Requirements

```bash
pip install pywhispercpp pyaudio numpy soundfile
```

## Usage

### Basic Usage

```bash
# Start streaming transcription with default settings
python stream_pywhispercpp.py

# Use a different model
python stream_pywhispercpp.py -m large.en

# Enable statistics display
python stream_pywhispercpp.py --stats
```

### Advanced Usage

```bash
# VAD mode with custom threshold
python stream_pywhispercpp.py --vad --vad-threshold 0.8

# Fixed step mode with custom parameters
python stream_pywhispercpp.py --step 2000 --length 8000 --keep 100

# Multi-language support
python stream_pywhispercpp.py -l es --translate

# High-performance settings
python stream_pywhispercpp.py -t 8 -m large.en --no-context
```

## Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `-m, --model` | Model name or path | `medium.en` |
| `-t, --threads` | Number of compute threads | `4` |
| `-l, --language` | Language code | `en` |
| `-tr, --translate` | Translate to English | `False` |
| `--no-context` | Disable context between chunks | `True` |
| `--step` | Audio step size in milliseconds | `3000` |
| `--length` | Audio length in milliseconds | `10000` |
| `--keep` | Audio to keep from previous step in ms | `200` |
| `--vad` | Use voice activity detection | `False` |
| `--vad-threshold` | VAD threshold | `0.6` |
| `--device` | Audio device ID | `None` |
| `--stats` | Show detailed statistics | `False` |

## Audio Processing Modes

### Fixed Step Mode (Default)
- Processes audio in fixed time chunks
- Good for continuous speech
- Predictable processing intervals
- Example: `--step 3000 --length 10000`

### VAD Mode
- Only processes audio when speech is detected
- More efficient for intermittent speech
- Reduces processing load during silence
- Enable with: `--vad`

## Performance Considerations

### Model Selection
- **tiny.en**: Fastest, lowest accuracy
- **base.en**: Good balance of speed/accuracy
- **small.en**: Better accuracy, moderate speed
- **medium.en**: High accuracy, slower
- **large.en**: Best accuracy, slowest

### Threading
- Use `-t` to match your CPU cores
- More threads = faster processing but higher CPU usage
- Recommended: 4-8 threads for most systems

### Audio Parameters
- **Step size**: Smaller = lower latency, higher CPU usage
- **Length**: Longer = better context, higher memory usage
- **Keep**: Maintains context between chunks

## Example Output

```
Real-time Streaming Transcription with pywhispercpp
============================================================
Model: medium.en
Threads: 4
Language: en
Translate: False
VAD: Disabled
============================================================

Loading model: medium.en...
✓ Model loaded successfully
✓ Audio stream initialized

Streaming Configuration:
  Step: 3000ms (48000 samples)
  Length: 10000ms (160000 samples)
  Keep: 200ms (3200 samples)
  VAD: Disabled
  Language: en
  Translate: False
============================================================

[Start speaking... Press Ctrl+C to stop]

[00:00:00.000 --> 00:00:02.500] Hello, this is a test of the streaming transcription.

[00:00:02.500 --> 00:00:05.200] The system is working well and processing audio in real time.

============================================================
CURRENT STATISTICS
============================================================
Total Segments: 2
Total Duration: 00:00:05.200 (5200.0ms)
Total Text Length: 89 characters
Average Segment Duration: 2600.0ms
Average Text Length: 44.5 characters
Real-time Factor: 0.85x
============================================================
```

## Troubleshooting

### Audio Issues
```bash
# List available audio devices
python -c "import pyaudio; p = pyaudio.PyAudio(); [print(f'{i}: {p.get_device_info_by_index(i)['name']}') for i in range(p.get_device_count())]"

# Use specific device
python stream_pywhispercpp.py --device 1
```

### Performance Issues
```bash
# Reduce model size
python stream_pywhispercpp.py -m tiny.en

# Increase step size for less frequent processing
python stream_pywhispercpp.py --step 5000

# Use VAD to process only speech
python stream_pywhispercpp.py --vad
```

### Memory Issues
```bash
# Reduce audio length
python stream_pywhispercpp.py --length 5000

# Disable context to reduce memory usage
python stream_pywhispercpp.py --no-context
```

## Comparison with Original C++ Version

### Similarities
- Same audio processing approach
- Similar parameter structure
- VAD and fixed-step modes
- Real-time segment output

### Enhancements
- **Python integration** with pywhispercpp
- **Enhanced statistics** and monitoring
- **Better error handling** and recovery
- **Configurable callbacks** for custom processing
- **Comprehensive documentation**

### Performance Notes
- Python overhead may be slightly higher than C++
- pywhispercpp provides similar performance to original
- Audio processing is optimized for real-time use
- Statistics display has minimal impact on performance

## Dependencies

- **pywhispercpp**: Core transcription engine
- **pyaudio**: Real-time audio capture
- **numpy**: Audio data processing
- **soundfile**: Audio file I/O (for reference)

## License

This implementation follows the same license as the original whisper.cpp project. 