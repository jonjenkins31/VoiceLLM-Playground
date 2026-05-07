import time
import sounddevice as sd
import numpy as np
from kokoro import KPipeline
# === Kokoro TTS Voice Codes (with Descriptions) ===
# Format: [region][gender]_[name]
# Regions: a=American, b=British, c=Chinese, j=Japanese, k=Korean, f=French, g=German, i=Italian, s=Spanish, m=Mexican
# Gender: f=Female, m=Male

# American
# af_heart     - American Female (calm, neutral, soft tone)
# af_nicole    - American Female (warm, slightly upbeat)
# am_adam      - American Male (strong, neutral authority)

# British
# bf_emma      - British Female (friendly, smooth)
# bf_sophie    - British Female (elegant, clear)
# bm_george    - British Male (calm and dignified)
# bm_oliver    - British Male (younger, sharper tone)

# Chinese
# cf_li        - Chinese Female (Beijing accent, gentle)
# cm_jun       - Chinese Male (Mandarin, neutral)

# Japanese
# jf_hana      - Japanese Female (soft, polite)
# jm_ryo       - Japanese Male (energetic, anime-style)

# Korean
# kf_jiwoo     - Korean Female (soft, neutral)
# km_dongha    - Korean Male (natural tone)

# French
# ff_claire    - French Female (soft, elegant)
# fm_lucas     - French Male (smooth, deep tone)

# German
# gf_lena      - German Female (clear, sharp diction)
# gm_fritz     - German Male (firm, slightly robotic)

# Italian
# if_giulia    - Italian Female (expressive, musical tone)
# im_luca      - Italian Male (warm, romantic)

# Spanish (Spain)
# sf_ana       - Spanish Female (upbeat, clear)
# sm_diego     - Spanish Male (strong, warm)

# Spanish (Mexico)
# mf_laila     - Mexican Female (expressive, melodic)
# mm_carlos    - Mexican Male (casual and confident)

class TextToSpeechAgent:
    def __init__(self, lang_code="a"):
        self.pipeline = KPipeline(lang_code=lang_code)
        self.default_sample_rate = 24000

        # You can customize this list or load from voices.json
        self.male_voice = "am_adam"
        self.female_voice = "af_heart"

    def list_available_voices(self):
        # Static voice list — update if needed
        voices = [
            "af_heart", "af_nicole", "am_adam",
            "bf_emma", "bm_george", "bf_sophie", "bm_oliver"
        ]
        print("Available voices:")
        for v in voices:
            print(f"- {v}")

    def speak(self, text, voice):
        start = time.time()
        results = list(self.pipeline(text, voice=voice))
        audio = np.concatenate([r.audio for r in results])
        elapsed = time.time() - start

        print(f"[{voice}] ⏱️ Synthesized in {elapsed:.2f} seconds")
        sd.play(audio, self.default_sample_rate)
        sd.wait()

    def speak_with_male_voice(self, text):
        self.speak(text, self.male_voice)

    def speak_with_female_voice(self, text):
        self.speak(text, self.female_voice)


# === Demo ===

if __name__ == "__main__":
    agent = TextToSpeechAgent()

    agent.list_available_voices()

    agent.speak_with_male_voice("Hello. I am Agent One. I specialize in logic and strength.")
    agent.speak_with_female_voice("And I am Agent Two. I'm programmed for diplomacy and charm.")
    agent.speak_with_male_voice("Together, we make the perfect team.")
    agent.speak_with_female_voice("Let's begin our mission.")