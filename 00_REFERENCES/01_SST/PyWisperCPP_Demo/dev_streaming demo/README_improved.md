# Improved Real-time Streaming Transcription with pywhispercpp

This is an improved version that combines the best features from:
- **stream.cpp** (original C++ reference)
- **stream_pywhispercpp.py** (Python implementation)
- **realtime_pywhispercpp_SR.py** (speech recognition approach)

## 🚀 Key Improvements

### **1. Better Audio Handling**
- **Speech Recognition Library**: Uses `speech_recognition` for robust audio capture
- **Background Listening**: Non-blocking audio capture with callbacks
- **Energy Threshold**: Automatic voice activity detection
- **Device Selection**: Support for specific microphone devices

### **2. Improved Real-time Performance**
- **Phrase-based Processing**: Processes complete phrases instead of fixed chunks
- **Silence Detection**: Automatically detects speech boundaries
- **Continuous Display**: Updates transcription in real-time with screen clearing
- **Efficient Buffering**: Better memory management for audio data

### **3. Enhanced User Experience**
- **Clear Display**: Screen clearing for clean transcription output
- **Device Listing**: Easy microphone device selection
- **Configurable Timeouts**: Adjustable recording and phrase timeouts
- **Better Error Handling**: Robust error recovery and cleanup

## 📋 Features

### **Core Functionality**
- ✅ Real-time microphone input with speech recognition
- ✅ Automatic voice activity detection
- ✅ Phrase-based transcription processing
- ✅ Continuous transcription display
- ✅ Multiple language support
- ✅ Translation capabilities
- ✅ Device selection and listing
- ✅ Configurable energy thresholds
- ✅ Statistics and performance metrics

### **Performance Optimizations**
- ✅ Background audio capture (non-blocking)
- ✅ Efficient audio buffering
- ✅ Temporary file management
- ✅ Memory-efficient processing
- ✅ Configurable threading

## 🛠️ Installation

```bash
pip install pywhispercpp speech_recognition pyaudio numpy
```

## 📖 Usage

### **Basic Usage**
```bash
# Start with default settings
python stream_pywhispercpp_improved.py

# Use a different model
python stream_pywhispercpp_improved.py -m large.en

# Enable statistics
python stream_pywhispercpp_improved.py --stats
```

### **Advanced Usage**
```bash
# List available devices
python stream_pywhispercpp_improved.py --list-devices

# Use specific device
python stream_pywhispercpp_improved.py --device "USB Microphone"

# Adjust sensitivity
python stream_pywhispercpp_improved.py --energy-threshold 800

# Custom timeouts
python stream_pywhispercpp_improved.py --record-timeout 1.5 --phrase-timeout 2.5

# Multi-language
python stream_pywhispercpp_improved.py -l es --translate
```

## ⚙️ Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `-m, --model` | Model name or path | `medium.en` |
| `-t, --threads` | Number of compute threads | `4` |
| `-l, --language` | Language code | `en` |
| `-tr, --translate` | Translate to English | `False` |
| `--no-context` | Disable context between chunks | `True` |
| `--energy-threshold` | Microphone energy threshold | `1000` |
| `--record-timeout` | Recording chunk size in seconds | `2` |
| `--phrase-timeout` | Silence gap between phrases | `3` |
| `--device` | Microphone device name | `None` |
| `--list-devices` | List available devices | `False` |
| `--stats` | Show detailed statistics | `False` |

## 🎯 Performance Comparison

### **vs stream.cpp (C++)**
- ✅ **Similar Performance**: Python overhead minimized
- ✅ **Better Audio Handling**: More robust microphone support
- ✅ **Enhanced Features**: Statistics, device selection, etc.

### **vs stream_pywhispercpp.py**
- ✅ **Faster Response**: Phrase-based vs fixed-chunk processing
- ✅ **Better UX**: Cleaner display with screen clearing
- ✅ **More Robust**: Better error handling and recovery

### **vs realtime_pywhispercpp_SR.py**
- ✅ **Enhanced Statistics**: Detailed performance metrics
- ✅ **Better Configuration**: More command-line options
- ✅ **Improved Display**: Real-time updates with statistics

## 📊 Example Output

```
Improved Real-time Streaming Transcription with pywhispercpp
============================================================
Model: medium.en
Threads: 4
Language: en
Translate: False
Device: Default
============================================================

🔧 Loading Whisper.cpp model: medium.en
✓ Model loaded successfully
✓ Audio stream initialized

Streaming Configuration:
  Energy Threshold: 1000
  Record Timeout: 2s
  Phrase Timeout: 3s
  Language: en
  Translate: False
  Device: Default
============================================================

🎙️ Ready. Start speaking... (Ctrl+C to stop)

We choose to go to the moon in this decade and do the other things, not because they are easy, but because they are hard. Because that goal will serve to organize and measure the best of our energies and skills.

============================================================
CURRENT STATISTICS
============================================================
Total Segments: 3
Total Duration: 00:00:08.500 (8500.0ms)
Total Text Length: 156 characters
Average Segment Duration: 2833.3ms
Average Text Length: 52.0 characters
Real-time Factor: 0.95x
============================================================
```

## 🔧 Troubleshooting

### **Audio Issues**
```bash
# List devices
python stream_pywhispercpp_improved.py --list-devices

# Use specific device
python stream_pywhispercpp_improved.py --device "Your Microphone Name"

# Adjust sensitivity
python stream_pywhispercpp_improved.py --energy-threshold 500
```

### **Performance Issues**
```bash
# Use smaller model
python stream_pywhispercpp_improved.py -m tiny.en

# Increase threads
python stream_pywhispercpp_improved.py -t 8

# Adjust timeouts
python stream_pywhispercpp_improved.py --record-timeout 1 --phrase-timeout 2
```

## 🎯 Key Advantages

1. **Better Real-time Performance**: Phrase-based processing is more responsive
2. **Cleaner Display**: Screen clearing provides better UX
3. **Robust Audio**: Speech recognition library handles audio better
4. **Device Flexibility**: Easy device selection and listing
5. **Enhanced Statistics**: Detailed performance metrics
6. **Better Error Handling**: More robust error recovery
7. **Configurable**: More command-line options for fine-tuning

## 📝 Dependencies

- **pywhispercpp**: Core transcription engine
- **speech_recognition**: Audio capture and processing
- **pyaudio**: Audio backend for speech recognition
- **numpy**: Audio data processing
- **wave**: WAV file handling

This improved version provides the best combination of performance, features, and user experience from all three reference implementations! 