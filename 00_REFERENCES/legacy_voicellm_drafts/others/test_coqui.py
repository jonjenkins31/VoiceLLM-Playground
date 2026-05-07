from tts_agent import TextToSpeechAgent

# Use a multi-speaker model (VCTK has both male & female voices)
# Initialize with a multi-speaker model
agent = TextToSpeechAgent(model_name="tts_models/en/vctk/vits")

# Optional: see what voices are available
agent.list_available_voices()

# Speak with male voice
agent.speak_with_male_voice("Hello. I am Agent One. I specialize in logic and strength.")

# Speak with female voice
agent.speak_with_female_voice("And I am Agent Two. I'm programmed for diplomacy and charm.")

# Repeat back and forth
agent.speak_with_male_voice("Together, we make the perfect team.")
agent.speak_with_female_voice("Let's begin our mission.")