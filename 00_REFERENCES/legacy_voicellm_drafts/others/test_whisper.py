# test_whisper.py
import sounddevice as sd
import soundfile as sf

def record_audio(filename="audio.wav", duration=5, sample_rate=44100, channels=1):
    """Records audio from the microphone and saves it to a file.

    Args:
        filename (str, optional): The name of the audio file to save. Defaults to "audio.wav".
        duration (int, optional): The recording duration in seconds. Defaults to 5.
        sample_rate (int, optional): The audio sample rate. Defaults to 44100.
        channels (int, optional): The number of audio channels. Defaults to 1.
    """
    print(f"Recording audio for {duration} seconds...")
    try:
        recording = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=channels, dtype='int16')
        sd.wait()  # Wait until recording is finished
        print("Recording finished. Saving to", filename)
        sf.write(filename, recording, sample_rate)
    except Exception as e:
        print(f"Error during recording: {e}")

if __name__ == '__main__':
    record_audio(duration=5) # Records a 5-second audio clip to 'audio.wav'
    print("Audio recorded. Now you can use the stt_whisper.py script to transcribe it.")