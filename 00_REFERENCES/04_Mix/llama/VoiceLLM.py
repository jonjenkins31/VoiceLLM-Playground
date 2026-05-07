import threading
import queue
import time
import requests
import numpy as np
import pyaudio
import webrtcvad
from pywhispercpp.model import Model
import ollama
import sys

# --- Configuration ---
WHISPER_MODEL_PATH = "medium.en"  # Model name, pywhispercpp will handle download if not found
OLLAMA_MODEL = "gemma3:12b"
KOKORO_TTS_ENDPOINT = "http://localhost:8080/tts"
MIC_DEVICE_INDEX = None  # Use None for the default microphone

# VAD (Voice Activity Detection) configuration
VAD_AGGRESSIVENESS = 1  # 0 (least aggressive) to 3 (most aggressive). 1 is a good balance.
VAD_FRAME_MS = 30  # Duration of a frame in milliseconds
VAD_SILENCE_TIMEOUT_S = 1.0  # Seconds of silence to consider an utterance ended
AUDIO_RATE = 16000
AUDIO_CHUNK_SIZE = int(AUDIO_RATE * VAD_FRAME_MS / 1000)  # 480 frames

# --- Queues for Inter-thread Communication ---
stt_to_llm_queue = queue.Queue()
llm_to_tts_queue = queue.Queue()

# --- STT (Speech-to-Text) Thread ---
def stt_thread():
    """
    Captures audio from the microphone, transcribes it using pywhispercpp,
    and puts the transcribed text into a queue.
    """
    vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
    whisper_model = Model(WHISPER_MODEL_PATH)

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16,
                    channels=1,
                    rate=AUDIO_RATE,
                    input=True,
                    frames_per_buffer=AUDIO_CHUNK_SIZE,
                    input_device_index=MIC_DEVICE_INDEX)

    print("STT thread started.")

    recorded_frames = []
    is_speaking = False
    silence_frames_needed = int(VAD_SILENCE_TIMEOUT_S * AUDIO_RATE / AUDIO_CHUNK_SIZE)
    silent_frames_count = 0

    sys.stdout.write("Listening... ")
    sys.stdout.flush()

    while True:
        try:
            audio_chunk = stream.read(AUDIO_CHUNK_SIZE, exception_on_overflow=False)
            is_speech = vad.is_speech(audio_chunk, AUDIO_RATE)

            if is_speech:
                if not is_speaking:
                    sys.stdout.write("\rSpeaking detected... ")
                    is_speaking = True
                sys.stdout.write("█")
                sys.stdout.flush()
                recorded_frames.append(audio_chunk)
                silent_frames_count = 0
            elif is_speaking:  # Silence after speech has been detected
                silent_frames_count += 1
                recorded_frames.append(audio_chunk)  # Include some trailing silence
                if silent_frames_count > silence_frames_needed:
                    sys.stdout.write("\nSilence detected, processing audio...\n")
                    sys.stdout.flush()
                    is_speaking = False
                    silent_frames_count = 0

                    # Combine frames and transcribe
                    audio_data_bytes = b''.join(recorded_frames)

                    # Convert to float array for Whisper
                    audio_data_np = np.frombuffer(audio_data_bytes, dtype=np.int16)
                    audio_data_float = audio_data_np.astype(np.float32) / 32768.0

                    segments = whisper_model.transcribe(audio_data_float, new_segment_callback=None)
                    transcribed_text = "".join(s.text for s in segments)

                    if transcribed_text.strip():
                        print(f"You said: {transcribed_text.strip()}")
                        stt_to_llm_queue.put(transcribed_text.strip())

                    # Reset for next utterance
                    recorded_frames = []
                    sys.stdout.write("Listening... ")
                    sys.stdout.flush()

        except Exception as e:
            print(f"Error in STT thread: {e}")
            break

    stream.stop_stream()
    stream.close()
    p.terminate()

# --- LLM (Large Language Model) Thread ---
def llm_thread():
    """
    Gets transcribed text from a queue, sends it to ollama,
    and puts the LLM's response into another queue.
    """
    print("LLM thread started.")
    while True:
        try:
            transcribed_text = stt_to_llm_queue.get()
            print("Sending to LLM...")

            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{'role': 'user', 'content': transcribed_text}],
                stream=False  # For simplicity, we'll get the full response at once
            )

            llm_response = response['message']['content']
            print(f"LLM responded: {llm_response}")
            llm_to_tts_queue.put(llm_response)

        except Exception as e:
            print(f"Error in LLM thread: {e}")
            break

# --- TTS (Text-to-Speech) Thread ---
def tts_thread():
    """
    Gets LLM responses from a queue, sends them to Kokoro TTS for synthesis,
    and plays the resulting audio.
    """
    print("TTS thread started.")
    p = pyaudio.PyAudio()
    # Open the stream once and keep it open
    stream = p.open(format=p.get_format_from_width(2),  # 16-bit audio
                    channels=1,
                    rate=22050,  # Adjust to your Kokoro's output sample rate
                    output=True)

    while True:
        try:
            llm_response = llm_to_tts_queue.get()
            print("Synthesizing speech with Kokoro...")

            response = requests.post(KOKORO_TTS_ENDPOINT, json={"text": llm_response}, stream=True)

            if response.status_code == 200:
                for chunk in response.iter_content(chunk_size=1024):
                    if chunk:
                        stream.write(chunk)
            else:
                print(f"Error from Kokoro TTS: {response.status_code} - {response.text}")

        except Exception as e:
            print(f"Error in TTS thread: {e}")
            break

    stream.stop_stream()
    stream.close()
    p.terminate()


if __name__ == "__main__":
    # Create and start the threads
    stt = threading.Thread(target=stt_thread)
    llm = threading.Thread(target=llm_thread)
    tts = threading.Thread(target=tts_thread)

    stt.start()
    llm.start()
    tts.start()

    # Wait for the threads to finish (they won't in this continuous loop)
    stt.join()
    llm.join()
    tts.join()