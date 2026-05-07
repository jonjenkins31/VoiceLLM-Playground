# kokoro_demo.py

import torch
from kokoro import KPipeline
import sounddevice as sd
import soundfile as sf

def main():
    # 1. Pick your device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"[+] Using device: {device}")

    # 2. Initialize Kokoro (American English by default)
    pipeline = KPipeline(lang_code="a", device=device)

    # 3. Text to synthesize
    text = (
        "Hello! This is a demonstration of the Kokoro Text-to-Speech pipeline. "
        "It runs fully offline, supports streaming token output, and can leverage your GPU."
    )

    # 4. Synthesize (returns a generator that yields audio chunks)
    # Using a default voice 'af_heart'
    generator = pipeline(text, voice='af_heart')
    audio_chunks = []
    for _, _, audio_chunk in generator:
        audio_chunks.append(audio_chunk)
    audio = torch.cat(audio_chunks).cpu().numpy()

    # 5. Playback & saving
    sample_rate = 24000  # Kokoro’s fixed sample rate
    print("▶ Playing audio…")
    sd.play(audio, samplerate=sample_rate)
    sd.wait()

    out_path = "kokoro_demo.wav"
    sf.write(out_path, audio, sample_rate)
    print(f"✔ Saved WAV to {out_path}")

if __name__ == "__main__":
    main()