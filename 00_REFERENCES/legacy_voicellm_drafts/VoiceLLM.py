import threading
import queue
import time
import requests
import pyaudio
from pywhispercpp.model import Model
import ollama

# --- Configuration ---
WHISPER_MODEL_PATH = "path/to/your/ggml-base.en.bin"  # Download a model and provide the path
OLLAMA_MODEL = "gems-3:12b"
KOKORO_TTS_ENDPOINT = "http://localhost:8080/tts"
MIC_DEVICE_INDEX = None  # Use None for the default microphone

# --- Queues for Inter-thread Communication ---
stt_to_llm_queue = queue.Queue()
llm_to_tts_queue = queue.Queue()

# --- STT (Speech-to-Text) Thread ---
def stt_thread():
    """
    Captures audio from the microphone, transcribes it using pywhispercpp,
    and puts the transcribed text into a queue.
    """
    whisper_model = Model(WHISPER_MODEL_PATH)

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16,
                    channels=1,
                    rate=16000,
                    input=True,
                    frames_per_buffer=1024,
                    input_device_index=MIC_DEVICE_INDEX)

    print("STT thread started. Speak into the microphone.")

    while True:
        try:
            audio_data = stream.read(4096)  # Read a chunk of audio
            segments = whisper_model.transcribe(audio_data, new_segment_callback=None)
            for segment in segments:
                transcribed_text = segment.text
                if transcribed_text.strip():
                    print(f"You said: {transcribed_text}")
                    stt_to_llm_queue.put(transcribed_text)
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

    while True:
        try:
            llm_response = llm_to_tts_queue.get()
            print("Synthesizing speech with Kokoro...")

            response = requests.post(KOKORO_TTS_ENDPOINT, json={"text": llm_response})

            if response.status_code == 200:
                audio_content = response.content
                stream = p.open(format=p.get_format_from_width(2),
                                channels=1,
                                rate=22050,  # Adjust to your Kokoro's output format
                                output=True)
                stream.write(audio_content)
                stream.stop_stream()
                stream.close()
            else:
                print(f"Error from Kokoro TTS: {response.status_code}")

        except Exception as e:
            print(f"Error in TTS thread: {e}")
            break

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