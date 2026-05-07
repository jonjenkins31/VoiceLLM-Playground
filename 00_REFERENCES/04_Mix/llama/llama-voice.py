#!/usr/bin/env python3
"""
Talk with AI: voice assistant using pywhispercpp and llama_cpp.

Modes:
 - Uses a wake-word (optional) to activate listening
 - Transcribes speech via Whisper
 - Generates responses via Llama
 - Speaks replies via external TTS command

Dependencies:
 pip install pywhispercpp llama-cpp-python sounddevice numpy
"""
import argparse
import os
import sys
import tempfile
import wave
import subprocess
from queue import Queue
from time import sleep

import numpy as np
import sounddevice as sd
from llama_cpp import Llama
from pywhispercpp.model import Model
from pywhispercpp.utils import to_timestamp
from pywhispercpp.constants import WHISPER_SAMPLE_RATE

# Audio constants
CHANNELS = 1
DTYPE = 'int16'
SAMPLE_WIDTH = 2  # bytes per sample (16-bit)

# Shared queue for audio blocks
audio_queue = Queue()

def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"Audio callback status: {status}", file=sys.stderr)
    audio_queue.put(indata.copy())


def rms_vad(chunk: np.ndarray, threshold: float, sr=WHISPER_SAMPLE_RATE, frame_ms=30) -> bool:
    """RMS-based VAD: returns True if energy > threshold."""
    frame_len = int(sr * frame_ms / 1000)
    if chunk.size < frame_len:
        return False
    # convert to float32 in [-1,1]
    frames = chunk.astype(np.float32) / 32768
    for i in range(0, len(frames) - frame_len + 1, frame_len):
        rms = np.sqrt((frames[i:i+frame_len]**2).mean())
        if rms * 1000 > threshold:
            return True
    return False


def save_wav(buffer: np.ndarray) -> str:
    """Write int16 buffer to temp WAV file and return its path."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
    tmp.close()
    with wave.open(tmp.name, 'wb') as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(WHISPER_SAMPLE_RATE)
        wf.writeframes(buffer.tobytes())
    return tmp.name


def speak_with_file(cmd: str, text: str, filename: str):
    """Write text to filename and invoke external TTS command."""
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(text)
    subprocess.run([cmd, filename], check=False)


def parse_args():
    p = argparse.ArgumentParser("Talk with AI: voice assistant using Whisper+Llama")
    # Whisper args
    p.add_argument('-t','--threads',   type=int,   default=4,    help='Whisper threads')
    p.add_argument('-vms','--voice-ms',type=int,   default=10000,help='capture length (ms)')
    p.add_argument('-c','--capture',   type=int,   default=None, help='audio device ID')
    p.add_argument('-mt','--max-tokens',type=int,  default=32,   help='Whisper max tokens')
    p.add_argument('-ac','--audio-ctx', type=int,   default=0,    help='Whisper audio context')
    p.add_argument('-vth','--vad-thold',type=float, default=0.6,  help='VAD energy threshold')
    # Llama args
    p.add_argument('-ml','--model-llama', type=str, default='models/ggml-llama-7B.bin', help='Llama model path')
    p.add_argument('-ngl','--n-gpu-layers', type=int, default=999, help='Llama GPU layers')
    # Wake and TTS
    p.add_argument('-w','--wake-command', type=str, default='', help='Wake word to activate')
    p.add_argument('-ho','--heard-ok',    type=str, default='', help='TTS feedback text')
    p.add_argument('-s','--speak-cmd',    type=str, default='./examples/talk-llama/speak', help='TTS command')
    p.add_argument('-sf','--speak-file',  type=str, default='./examples/talk-llama/to_speak.txt', help='TTS input file')
    # Session and prompt
    p.add_argument('--prompt-file',      type=str, help='Initial Llama prompt file')
    p.add_argument('--bot-name',         type=str, default='LLaMA', help='Assistant name')
    p.add_argument('--person',           type=str, default='User',  help='Your name')
    p.add_argument('--no-timestamps',    action='store_true', help='Suppress Whisper timestamps')
    return p.parse_args()


def main():
    args = parse_args()

    # Init Whisper model
    wsp = Model(
        args.model_whisper if hasattr(args, 'model_whisper') else 'models/ggml-base.en.bin',
        n_threads=args.threads,
        print_timestamps=not args.no_timestamps,
        single_segment=True,
        max_tokens=args.max_tokens,
        audio_ctx=args.audio_ctx,
        redirect_whispercpp_logs_to=None
    )

    # Init Llama model
    llm = Llama(
        model_path=args.model_llama,
        n_ctx=2048,
        n_gpu_layers=args.n_gpu_layers,
        n_threads=args.threads,
        seed=0
    )

    # Load initial prompt
    if args.prompt_file and os.path.isfile(args.prompt_file):
        with open(args.prompt_file, 'r', encoding='utf-8') as f:
            prompt_llama = f.read().strip()
    else:
        prompt_llama = f"Text conversation between {args.person} and AI assistant {args.bot_name}. {args.person}: Hello, {args.bot_name}!"

    # Set up audio stream
    stream = sd.InputStream(
        samplerate=WHISPER_SAMPLE_RATE,
        channels=CHANNELS,
        dtype=DTYPE,
        callback=audio_callback,
        device=args.capture
    )
    stream.start()
    print(f"Listening on device {args.capture or stream.device}...")

    wake_words = args.wake_command.lower().split() if args.wake_command else []
    in_conversation = not bool(wake_words)
    session_history = prompt_llama + "\n"

    pcm_buffer = np.empty((0,), dtype=np.int16)
    try:
        while True:
            # Drain audio queue
            while not audio_queue.empty():
                block = audio_queue.get()
                pcm_buffer = np.concatenate((pcm_buffer, block.flatten()))

            # VAD detection
            if rms_vad(pcm_buffer, args.vad_thold):
                # Capture fixed window
                samples = int(args.voice_ms/1000 * WHISPER_SAMPLE_RATE)
                # ensure enough samples
                data = pcm_buffer[-samples:]
                pcm_buffer = np.empty((0,), dtype=np.int16)

                # Whisper transcription
                wav = save_wav(data)
                segs = wsp.transcribe(wav)
                os.remove(wav)
                heard = ' '.join(s.text for s in segs).strip()
                print(f"Heard: '{heard}'")

                # Check wake-word if needed
                if not in_conversation and wake_words:
                    words = heard.lower().split()
                    if words[:len(wake_words)] == wake_words:
                        in_conversation = True
                        print("Wake word detected. Starting conversation...")
                    continue

                if in_conversation:
                    # TTS feedback
                    if args.heard_ok:
                        speak_with_file(args.speak_cmd, args.heard_ok, args.speak_file)

                    # Clean heard text
                    # (strip brackets/punctuation)
                    import re
                    heard_clean = re.sub(r"\[.*?\]|\(.*?\)", '', heard)
                    heard_clean = re.sub(r"[^\w\s\.,\?!'-]", '', heard_clean).strip()
                    if not heard_clean:
                        continue

                    # Append to conversation history
                    session_history += f"{args.person}: {heard_clean}\n"
                    prompt = session_history + f"{args.bot_name}:"

                    # Llama response
                    resp = llm(prompt=prompt, max_tokens=128, stop=[f"{args.person}:"])
                    reply = resp['choices'][0]['text'].strip()
                    print(f"{args.bot_name}: {reply}")

                    # Speak reply
                    speak_with_file(args.speak_cmd, reply, args.speak_file)

                    # Update history
                    session_history += f"{args.bot_name}: {reply}\n"

            sleep(0.1)
    except KeyboardInterrupt:
        print("Exiting...")
    finally:
        stream.stop()
        stream.close()

if __name__ == '__main__':
    main()
