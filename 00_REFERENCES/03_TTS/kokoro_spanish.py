# 1. Install necessary libraries
# You may also need to install espeak-ng depending on your system
# On Debian/Ubuntu: sudo apt-get install espeak-ng
# On Mac: brew install espeak-ng
# !pip install kokoro-tts soundfile torch

from kokoro import KPipeline
import soundfile as sf
import torch

# 2. Initialize the TTS Pipeline for Spanish
# The language code for Spanish is 'e'
try:
    pipeline = KPipeline(lang_code='e', device='cpu') # Use 'cuda' if you have a compatible GPU
except Exception as e:
    print(f"Error initializing pipeline. Ensure you have the required system dependencies like espeak-ng.")
    print(f"Original error: {e}")
    exit()


def speak_male_kokoro(text: str, filename: str = "output_male.wav"):
    """
    Generates male speech using Kokoro TTS and saves it to a file.
    The Spanish male voice is 'em_alex'.
    """
    print(f"Generating male voice: '{text}'")
    # The generator yields audio chunks; we'll concatenate them
    male_chunks = []
    generator = pipeline(text, voice='em_alex')
    for audio in generator:
        male_chunks.append(audio)
    
    # Concatenate chunks and save to a .wav file
    full_audio = torch.cat(male_chunks).numpy()
    sf.write(filename, full_audio, pipeline.rate)
    print(f"Male audio saved to {filename}")


def speak_female_kokoro(text: str, filename: str = "output_female.wav"):
    """
    Generates female speech using Kokoro TTS and saves it to a file.
    The Spanish female voice is 'ef_dora'.
    """
    print(f"Generating female voice: '{text}'")
    # The generator yields audio chunks; we'll concatenate them
    female_chunks = []
    generator = pipeline(text, voice='ef_dora')
    for audio in generator:
        female_chunks.append(audio)

    # Concatenate chunks and save to a .wav file
    full_audio = torch.cat(female_chunks).numpy()
    sf.write(filename, full_audio, pipeline.rate)
    print(f"Female audio saved to {filename}")


# 3. Generate the speech
male_text = "Hola, mi amor. Bienvenida a casa. Extrañé tus pasos en el pasillo."
female_text = "Ay, qué romántico. Eres el robot más encantador del mundo."

speak_male_kokoro(male_text)
speak_female_kokoro(female_text)